"""NemoChonk's ungated ``clamped_relu2`` on the GPU, and the ungated FITQ 2.0 routed oracle.

Validates on BOTH SM120 (RTX PRO 6000 / RTX 5090) and SM121 (GB10 Spark):
1. Exhaustive 65,536-value BF16 bit-exact equivalence of ``clamped_relu2_value``
   against NemoChonk's exact PyTorch formula ``relu(bf16(L * tanh(bf16(x) / L)))^2``.
2. ``reference_ungated_fitq_routed_moe``: the independent A16 oracle of ungated FITQ 2.0
   layers that the slot tests compare with.
3. MUL1 ``clamped_relu2`` against ``relu2`` in the cooperative A16 decode.
"""

from __future__ import annotations

from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Float32, Int32
import numpy as np
import pytest
import torch

from b12x._lib.activation import clamped_relu2_value
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.trellis_codebooks import MUL1, trellis_tile_u32
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")


# ---------------------------------------------------------------------------
# 1. Exhaustive all-65,536 BF16 bit-exact check for clamped_relu2_value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("limit", [16.0, 8.0, 32.0])
def test_clamped_relu2_value_exhaustive_all_bf16_bit_exact(limit: float) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16)
    x_bf16 = bits.view(torch.bfloat16)
    x_f32 = x_bf16.float().contiguous()
    out_f32 = torch.empty_like(x_f32)

    @cute.kernel
    def _eval(src: cute.Tensor, dst: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = Int32(bid) * Int32(256) + Int32(tid)
        if idx < Int32(65536):
            dst[idx] = clamped_relu2_value(Float32(src[idx]), limit_value=limit)

    @cute.jit
    def _launch(src: cute.Tensor, dst: cute.Tensor, stream: cuda.CUstream):
        _eval(src, dst).launch(grid=(256, 1, 1), block=(256, 1, 1), stream=stream)

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(_launch, from_dlpack(x_f32), from_dlpack(out_f32), stream)
    compiled(from_dlpack(x_f32), from_dlpack(out_f32), stream)
    torch.cuda.synchronize(device)

    clamped = (float(limit) * torch.tanh(x_f32 / float(limit))).to(torch.bfloat16).float()
    want = torch.square(torch.relu(clamped))

    nan_mask = torch.isnan(want)
    assert torch.equal(torch.isnan(out_f32), nan_mask), "NaN propagation mismatch"
    valid = ~nan_mask
    assert torch.equal(
        out_f32[valid].view(torch.int32),
        want[valid].view(torch.int32),
    ), f"Bit mismatch on non-NaN BF16 inputs for limit={limit}"


# ---------------------------------------------------------------------------
# 2. Independent PyTorch oracle of ungated FITQ 2.0 layers (used by the slot tests)
# ---------------------------------------------------------------------------


def _ungated_activation_torch(x_f32: torch.Tensor, *, activation: str, swiglu_limit: float | None) -> torch.Tensor:
    if activation == CLAMPED_RELU2:
        lim = 16.0 if swiglu_limit is None else float(swiglu_limit)
        x_bf16 = x_f32.to(torch.bfloat16).float()
        clamped = (lim * torch.tanh(x_bf16 / lim)).to(torch.bfloat16).float()
        return torch.square(torch.relu(clamped))
    if activation == "relu2":
        r = torch.relu(x_f32.to(torch.bfloat16).float())
        return (r * r).to(torch.bfloat16).float()
    raise ValueError(f"unexpected ungated activation {activation!r}")


def _run_exact_inter_rot_ungated_f16(
    up_f16: torch.Tensor,
    inter_rot: torch.Tensor,
    *,
    activation: str,
    swiglu_limit: float | None,
) -> torch.Tensor:
    inter = up_f16.shape[1]
    svu = inter_rot[:inter].float()
    sd = inter_rot[inter : 2 * inter].float()
    uh = base._run_exact_had128_f32(up_f16.float())
    act = _ungated_activation_torch(uh * svu[None, :], activation=activation, swiglu_limit=swiglu_limit)
    return base._run_exact_had128_f32(act * sd[None, :]).half()


def reference_ungated_fitq_routed_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    up: list[base.FitqProjection],
    down: list[base.FitqProjection],
    rotations: MixedTrellisRotations,
    *,
    activation: str,
    swiglu_limit: float | None,
    output_dtype: torch.dtype,
    tile_k: int,
    broadcast_suh: bool = False,
) -> torch.Tensor:
    """Bitwise-exact oracle for ungated FITQ routed MoE (A16 decode & WS A16)."""
    m, hidden = x.shape
    top_k = topk_ids.shape[1]
    routes = torch.zeros((m, top_k, hidden), dtype=torch.float32, device=x.device)
    ids = topk_ids.cpu().numpy()
    for expert in sorted({int(e) for e in ids.reshape(-1) if int(e) >= 0}):
        where = np.argwhere(ids == expert)
        token = torch.from_numpy(where[:, 0]).to(x.device, torch.long)
        slot = torch.from_numpy(where[:, 1]).to(x.device, torch.long)
        x_e = x.index_select(0, token).to(torch.float16)
        suh_e = rotations.up_suh[0] if broadcast_suh else rotations.up_suh[expert]
        rot_u = base._run_exact_had128_f32((x_e * suh_e[None, :]).float()).half()
        fc1 = base._fitq_gemm(rot_u, up[expert], tile_k)
        act = _run_exact_inter_rot_ungated_f16(
            fc1, rotations.intermediate[expert], activation=activation, swiglu_limit=swiglu_limit
        )
        fc2 = base._fitq_gemm(act, down[expert], tile_k)
        routes[token, slot] = base._run_exact_fc2_rot_f32(fc2, rotations.down_svh[expert])
    acc = torch.zeros((m, hidden), dtype=torch.float32, device=x.device)
    for s in range(top_k):
        acc = torch.addcmul(acc, routes[:, s], topk_weights[:, s : s + 1].float())
    return acc.to(output_dtype)


# ---------------------------------------------------------------------------
# 3. MUL1 clamped_relu2
# ---------------------------------------------------------------------------


def test_ungated_fitq_empty_tier_header_only_and_mul1_clamped_relu2() -> None:
    """MUL1 ungated ``clamped_relu2`` decode is finite and differs from ``relu2`` on large inputs."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, inter, experts, top_k, cap, block_m = 512, 512, 4, 2, 16, 8
    tile = (64, 256, 64, 256)

    rng = torch.Generator(device="cpu").manual_seed(993_960)
    up_tiers_m = (0, 1, 0, 1)
    dn_tiers_m = (1, 0, 1, 0)
    g2c_m, desc_m = build_projection_tiered_maps(
        None, up_tiers_m, dn_tiers_m, tier_slots=(2, 2), device=device
    )
    dummy_u8 = torch.zeros(4, dtype=torch.uint8, device=device)
    tiers_m = []
    for b in (4, 5):
        tile_u32 = trellis_tile_u32(b)
        n_u32 = 2 * (hidden // 16) * (inter // 16) * tile_u32
        tiers_m.append(
            SimpleNamespace(
                num_experts=2,
                trellis_codebook=MUL1,
                w13=torch.randint(-2**31, 2**31 - 1, (n_u32,), generator=rng, dtype=torch.int32).to(device),
                w2=torch.randint(-2**31, 2**31 - 1, (n_u32,), generator=rng, dtype=torch.int32).to(device),
                w13_scale=dummy_u8,
                w2_scale=dummy_u8,
                w13_global_scale=torch.full((2,), 0.4, dtype=torch.float32, device=device),
                w2_global_scale=torch.full((2,), 0.05, dtype=torch.float32, device=device),
            )
        )
    rot_m = MixedTrellisRotations(
        intermediate=torch.where(torch.rand((4, 2 * inter), generator=rng) > 0.5, 1.0, -1.0)
        .to(device=device, dtype=torch.float16)
        .contiguous(),
        gate_suh=None,
        up_suh=torch.where(torch.rand((4, hidden), generator=rng) > 0.5, 1.0, -1.0)
        .to(device=device, dtype=torch.float16)
        .contiguous(),
        down_svh=torch.where(torch.rand((4, hidden), generator=rng) > 0.5, 1.0, -1.0)
        .to(device=device, dtype=torch.float16)
        .contiguous(),
    )
    x_hi = (torch.randn((cap, hidden), generator=rng) * 0.6).to(device=device, dtype=torch.bfloat16)
    ids_m = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    weights_m = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)
    outs = {}
    for act in (CLAMPED_RELU2, "relu2"):
        sl = max_packed_route_slots(cap * top_k, block_m, experts)
        ln = compile_mixed_trellis(
            size_m=cap,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=2,
            tier1_num_experts=2,
            route_num_experts=experts,
            top_k=top_k,
            max_m_blocks=(sl + block_m - 1) // block_m,
            sms=sms,
            max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=tile,
            tier0_bits=4,
            tier1_bits=5,
            trellis_codebook=MUL1,
            activation=act,
            moe_block_size=block_m,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16",
        )
        bd = bind_mixed_trellis(
            tiers_m[0], tiers_m[1], g2c_m, desc_m, rot_m, ln,
            gate_experts=(0, 0), up_experts=(2, 2),
        )
        buf = make_mixed_trellis_buffers(ln, device=device, sms=sms)
        outs[act] = run_bound_mixed_trellis(x_hi, weights_m, ids_m, bd, buf).clone()
        assert torch.isfinite(outs[act]).all()
    assert not torch.equal(outs[CLAMPED_RELU2], outs["relu2"]), "clamped_relu2 must differ from unclamped relu2"
    assert float(outs[CLAMPED_RELU2].float().norm().item()) < float(outs["relu2"].float().norm().item())
