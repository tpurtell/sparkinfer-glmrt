"""GPU correctness, oracle, invariance, and CUDA-graph suite for NemoChonk ungated FITQ 2.0.

Validates on BOTH SM120 (RTX PRO 6000 / RTX 5090) and SM121 (GB10 Spark):
1. Exhaustive 65,536-value BF16 bit-exact equivalence of ``clamped_relu2_value``
   against NemoChonk's exact PyTorch formula ``relu(bf16(L * tanh(bf16(x) / L)))^2``.
2. Independent PyTorch exact & dense F64 oracles for ungated ``clamped_relu2``
   (default limit=16.0 and non-default limit=8.0) and ungated ``relu2`` at BOTH
   ``fitq_srow_bytes=2`` (FP16) and ``fitq_srow_bytes=4`` (FP32, non-FP16-representable):
   - FITQ 2.0 2.5+3.5 (``[10325, 10235]``) mixed-width per-projection routing,
     uniform ``(10325, 10325)`` / ``(10235, 10235)``, FITQ 2.0 ``(2020, 2030)``,
     ``(2030, 4)``, ``(4, 4)``, ``(4, 1046)``, plus MUL1 ``clamped_relu2``.
   - Cooperative A16 decode (``warp_specialized=False``) and warp-specialized A16
     prefill (``warp_specialized=True, activations="a16"``) on BOTH SM120 and SM121.
   - Fused FITQ WS A8 prefill (mixed ``(10325, 10235)``, flat ``(10325, 10325)`` /
     ``(10235, 10235)``, ``(2020, 2030)``, ``(4, 4)``, ``(4, 1046)``) with both
     ``broadcast_suh=False`` and ``broadcast_suh=True`` on BOTH SM120 and SM121.
3. Real NemoChonk geometries with wide input rotation:
   - Flash ``(H=1536, I=7168, E=512, top_k=10)`` with wide rotation ``512``.
   - Nano ``(H=768, I=4096, E=512, top_k=10)`` with wide rotation ``256``.
4. Boundary/invariance/serving invariants:
   - Empty tier (header-only tier with ``up_experts=0``), 0-token experts, partial routes,
     strict ``m=1, 16, 64`` bitwise row invariance on decode and A16,
     frozen-callable reuse across multiple live token counts (``kernel_resolution_guard``),
     and CUDA graph capture/replay with zero replay allocation.
"""

from __future__ import annotations

from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Float32, Int32
import numpy as np
import pytest
import torch

from b12x._lib.activation import clamped_relu2_value
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_mix_aot
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    fitq_row_scale_table,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.trellis_codebooks import FITQ, MUL1, trellis_tile_u32
from tests._reference import fitq_trellis as ref
from tests._reference import wide_rotation as wide
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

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
# Helpers: ungated FITQ 2.0 fixtures & independent PyTorch oracles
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


def _dense_f64_ungated_layer(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    up: list[base.FitqProjection],
    down: list[base.FitqProjection],
    suh_table: torch.Tensor,
    *,
    activation: str,
    swiglu_limit: float | None,
    input_rotation: int = 128,
    broadcast_suh: bool = False,
) -> torch.Tensor:
    """Independent pure-PyTorch F64 oracle (dense Hadamard matrices & plain matmuls)."""
    out = torch.zeros_like(x, dtype=torch.float64)
    num_experts = len(up)
    if input_rotation > 128:
        rotated_all = wide.rotate(x, suh_table, input_rotation)
    else:
        rotated_all = None

    def _w64(proj: base.FitqProjection) -> torch.Tensor:
        return proj.fragments.to(x.device).double() * proj.scale.double()[None, :]

    for e in range(num_experts):
        token, slot = (ids == e).nonzero(as_tuple=True)
        if not len(token):
            continue
        if rotated_all is not None:
            x_rot = rotated_all[token]
        else:
            suh_e = suh_table[0] if broadcast_suh else suh_table[e]
            x_rot = wide.rotate(x[token], suh_e, 128)
        u_pre = wide.rotate(x_rot @ _w64(up[e]), None, 128) * up[e].svh.double()[None, :]
        u_act = _ungated_activation_torch(u_pre.float(), activation=activation, swiglu_limit=swiglu_limit).double()
        h_rot = wide.rotate(u_act, down[e].suh, 128)
        y = wide.rotate(h_rot @ _w64(down[e]), None, 128) * down[e].svh.double()[None, :]
        out.index_add_(0, token, y * weights[token, slot].double()[:, None])
    return out


def _make_ungated_fitq_fixture(
    hidden: int,
    intermediate: int,
    bits: tuple[int, int],
    device: torch.device,
    *,
    seed: int,
    num_experts: int = 4,
    up_tiers: tuple[int, ...] | None = None,
    down_tiers: tuple[int, ...] | None = None,
    broadcast_suh: bool = False,
    ones_suh: bool = False,
    down_srow_scale: float = 1.0,
    srow_dtype: torch.dtype = torch.float16,
    empty_w2_header_only: bool = False,
):
    if up_tiers is None:
        up_tiers = tuple(i % 2 for i in range(num_experts))
    if down_tiers is None:
        down_tiers = tuple((i + 1) % 2 for i in range(num_experts))
    assert len(up_tiers) == num_experts and len(down_tiers) == num_experts

    up = [
        base.FitqProjection(hidden, intermediate, bits[up_tiers[e]], seed + 100 + e, device, srow_dtype=srow_dtype)
        for e in range(num_experts)
    ]
    down = [
        base.FitqProjection(intermediate, hidden, bits[down_tiers[e]], seed + 200 + e, device, srow_dtype=srow_dtype)
        for e in range(num_experts)
    ]
    if down_srow_scale != 1.0:
        for e, p in enumerate(down):
            p.srow = (p.srow.float() * down_srow_scale).to(srow_dtype)
            p.scale = ref.engine_scale(p.srow.cpu(), base.CODES[bits[down_tiers[e]]]).to(device)
    if srow_dtype == torch.float32:
        # Ensure FP32 row scales genuinely exercise precision beyond FP16!
        assert not torch.equal(up[0].srow, up[0].srow.half().float())
        assert not torch.equal(down[0].srow, down[0].srow.half().float())
    if ones_suh:
        for p in up:
            p.suh = torch.ones_like(p.suh)

    up_counts = (sum(1 for t in up_tiers if t == 0), sum(1 for t in up_tiers if t == 1))
    tier_slots = (max(up_counts[0], 1), max(up_counts[1], 1))
    total_slots = sum(tier_slots)

    g2c, desc = build_projection_tiered_maps(
        None, up_tiers, down_tiers, tier_slots=tier_slots, device=device
    )

    dummy_u8 = torch.zeros(4, dtype=torch.uint8, device=device)
    tiers = []
    for tid in (0, 1):
        b = bits[tid]
        tile_u32 = trellis_tile_u32(b)
        up_list = [up[e] for e in range(num_experts) if up_tiers[e] == tid]
        dn_list = [down[e] for e in range(num_experts) if down_tiers[e] == tid]
        if up_list:
            w13 = torch.stack([p.trellis for p in up_list]).contiguous().view(torch.int32).reshape(-1)
            w13_srow = fitq_row_scale_table([p.srow for p in up_list], device=device, dtype=srow_dtype)
        else:
            w13 = torch.zeros(
                (hidden // 16) * (intermediate // 16) * tile_u32,
                dtype=torch.int32,
                device=device,
            )
            w13_srow = fitq_row_scale_table([], device=device, dtype=srow_dtype)
        if dn_list:
            w2 = torch.stack([p.trellis for p in dn_list]).contiguous().view(torch.int32).reshape(-1)
            w2_srow = fitq_row_scale_table([p.srow for p in dn_list], device=device, dtype=srow_dtype)
        elif empty_w2_header_only:
            w2 = torch.zeros(4, dtype=torch.int32, device=device)
            w2_srow = fitq_row_scale_table([], device=device, dtype=srow_dtype)
        else:
            w2 = torch.zeros(
                (intermediate // 16) * (hidden // 16) * tile_u32,
                dtype=torch.int32,
                device=device,
            )
            w2_srow = fitq_row_scale_table(
                [torch.ones(hidden, dtype=srow_dtype, device=device)], device=device, dtype=srow_dtype
            )
        tiers.append(
            SimpleNamespace(
                num_experts=tier_slots[tid],
                trellis_codebook=FITQ,
                w13=w13,
                w2=w2,
                w13_scale=dummy_u8,
                w2_scale=dummy_u8,
                w13_global_scale=w13_srow,
                w2_global_scale=w2_srow,
            )
        )

    inter_rot = torch.ones((total_slots, 2 * intermediate), dtype=torch.float16, device=device)
    down_svh = torch.ones((total_slots, hidden), dtype=torch.float16, device=device)
    for e in range(num_experts):
        inter_rot[e, :intermediate] = up[e].svh
        inter_rot[e, intermediate:] = down[e].suh
        down_svh[e] = down[e].svh
    if broadcast_suh:
        up_suh = up[0].suh.unsqueeze(0).contiguous()
        for e in range(num_experts):
            up[e].suh = up[0].suh.clone()
    else:
        up_suh = torch.ones((total_slots, hidden), dtype=torch.float16, device=device)
        for e in range(num_experts):
            up_suh[e] = up[e].suh
    rotations = MixedTrellisRotations(
        intermediate=inter_rot.contiguous(),
        gate_suh=None,
        up_suh=up_suh.contiguous(),
        down_svh=down_svh.contiguous(),
    )
    return tuple(tiers), g2c, desc, rotations, up, down, tier_slots, up_counts


def _assert_a8_oracle(got: torch.Tensor, ref_f64: torch.Tensor, *, label: str) -> None:
    assert torch.isfinite(got).all(), f"{label}: non-finite output"
    got64 = got.double()
    ref_norm = float(ref_f64.norm().item())
    assert ref_norm > 0.0, f"{label}: zero reference"
    assert float(got64.norm().item()) > 0.0, f"{label}: zero output"
    rel_l2 = float((got64 - ref_f64).norm().item() / ref_norm)
    cos = float(
        torch.nn.functional.cosine_similarity(
            got64.reshape(1, -1), ref_f64.reshape(1, -1)
        ).item()
    )
    assert cos > 0.999 and rel_l2 < 2.5e-2, f"{label}: cos={cos:.6f}, rel_l2={rel_l2:.5f}"


# ---------------------------------------------------------------------------
# 2. A16 Decode & WS A16 Prefill (SM120 + SM121): bitwise-exact vs oracle
#    at BOTH FP16 (2B) and FP32 (4B) fitq_srow + strict m=1,16,64 invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bits", "activation", "limit", "broadcast_suh", "srow_dtype"),
    [
        ((10325, 10235), CLAMPED_RELU2, None, False, torch.float16),
        ((10325, 10235), CLAMPED_RELU2, None, False, torch.float32),
        ((10325, 10235), CLAMPED_RELU2, 8.0, False, torch.float32),
        ((10325, 10235), CLAMPED_RELU2, None, True, torch.float32),
        ((10325, 10235), "relu2", None, False, torch.float32),
        ((10325, 10325), CLAMPED_RELU2, None, False, torch.float32),
        ((10235, 10235), CLAMPED_RELU2, None, False, torch.float32),
        ((2020, 2030), CLAMPED_RELU2, None, False, torch.float16),
        ((2020, 2030), CLAMPED_RELU2, None, False, torch.float32),
        ((2030, 4), CLAMPED_RELU2, None, False, torch.float32),
        ((4, 4), CLAMPED_RELU2, None, False, torch.float32),
        ((4, 1046), CLAMPED_RELU2, None, False, torch.float16),
        ((4, 1046), CLAMPED_RELU2, None, False, torch.float32),
    ],
    ids=[
        "2p5+3p5-clamped16-fp16",
        "2p5+3p5-clamped16-fp32",
        "2p5+3p5-clamped8-fp32",
        "2p5+3p5-clamped16-bcast-fp32",
        "2p5+3p5-relu2-fp32",
        "2p5-flat-clamped16-fp32",
        "3p5-flat-clamped16-fp32",
        "fq2+fq3-clamped16-fp16",
        "fq2+fq3-clamped16-fp32",
        "fq3+t4-clamped16-fp32",
        "t4-flat-clamped16-fp32",
        "t4+q4k6-clamped16-fp16",
        "t4+q4k6-clamped16-fp32",
    ],
)
def test_ungated_fitq_a16_decode_bitwise_exact(
    bits: tuple[int, int],
    activation: str,
    limit: float | None,
    broadcast_suh: bool,
    srow_dtype: torch.dtype,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, inter, experts, top_k, cap, block_m = 512, 512, 4, 2, 64, 8
    tile = (64, 256, 64, 256)
    tiers, g2c, desc, rotations, up, down, tier_slots, up_counts = _make_ungated_fitq_fixture(
        hidden,
        inter,
        bits,
        device,
        seed=993_000 + bits[0] + bits[1] + srow_dtype.itemsize,
        broadcast_suh=broadcast_suh,
        srow_dtype=srow_dtype,
    )
    slots = max_packed_route_slots(cap * top_k, block_m, experts)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=tier_slots[0],
        tier1_num_experts=tier_slots[1],
        route_num_experts=experts,
        top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=sms,
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile,
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        trellis_codebook=FITQ,
        fitq_srow_bytes=srow_dtype.itemsize,
        activation=activation,
        swiglu_limit=limit,
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        broadcast_suh=broadcast_suh,
    )
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], g2c, desc, rotations, launch,
        gate_experts=(0, 0), up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)

    rng = torch.Generator(device="cpu").manual_seed(993_100 + bits[0] + srow_dtype.itemsize)
    x_scale = 0.025 if activation == "relu2" else 0.4
    x = (torch.randn((cap, hidden), generator=rng) * x_scale).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)

    # Strict spec == decode bitwise invariance across m=1, 16, 64 under frozen callable resolution.
    first_row = None
    with kernel_resolution_guard():
        for rows in (1, 16, 64):
            buffers.output.fill_(float("nan"))
            got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
            expected = reference_ungated_fitq_routed_moe(
                x[:rows], ids[:rows], weights[:rows], up, down, rotations,
                activation=activation, swiglu_limit=limit, output_dtype=torch.bfloat16,
                tile_k=tile[0], broadcast_suh=broadcast_suh,
            )
            assert_bitwise_equal(got, expected, f"decode {bits} {activation} srow={srow_dtype} rows={rows}")
            if first_row is None:
                first_row = got[0].clone()
            else:
                assert torch.equal(got[0], first_row), f"decode row-0 invariance failed at rows={rows}"


@pytest.mark.parametrize(
    ("bits", "activation", "limit", "ws_prerotate", "srow_dtype", "cap"),
    [
        ((10325, 10235), CLAMPED_RELU2, None, False, torch.float16, 256),
        ((10325, 10235), CLAMPED_RELU2, None, True, torch.float16, 256),
        ((10325, 10235), CLAMPED_RELU2, None, False, torch.float32, 256),
        ((10325, 10235), CLAMPED_RELU2, None, True, torch.float32, 1024),
        ((10325, 10235), CLAMPED_RELU2, 8.0, False, torch.float32, 256),
        ((10325, 10235), "relu2", None, False, torch.float32, 256),
        ((2020, 2030), CLAMPED_RELU2, None, False, torch.float32, 256),
        ((4, 1046), CLAMPED_RELU2, None, False, torch.float32, 256),
    ],
    ids=[
        "2p5+3p5-clamped16-intile-fp16-m256",
        "2p5+3p5-clamped16-prerot-fp16-m256",
        "2p5+3p5-clamped16-intile-fp32-m256",
        "2p5+3p5-clamped16-prerot-fp32-m1024",
        "2p5+3p5-clamped8-intile-fp32-m256",
        "2p5+3p5-relu2-intile-fp32-m256",
        "fq2+fq3-clamped16-intile-fp32-m256",
        "t4+q4k6-clamped16-intile-fp32-m256",
    ],
)
def test_ungated_fitq_ws_a16_prefill_bitwise_exact(
    bits: tuple[int, int],
    activation: str,
    limit: float | None,
    ws_prerotate: bool,
    srow_dtype: torch.dtype,
    cap: int,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, inter, experts, top_k, block_m = 512, 512, 4, 2, 64
    tile = (64, 256, 64, 256)
    tiers, g2c, desc, rotations, up, down, tier_slots, up_counts = _make_ungated_fitq_fixture(
        hidden,
        inter,
        bits,
        device,
        seed=993_200 + bits[0] + int(ws_prerotate) + srow_dtype.itemsize,
        srow_dtype=srow_dtype,
    )
    slots = max_packed_route_slots(cap * top_k, block_m, experts)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=tier_slots[0],
        tier1_num_experts=tier_slots[1],
        route_num_experts=experts,
        top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=sms,
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile,
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        trellis_codebook=FITQ,
        fitq_srow_bytes=srow_dtype.itemsize,
        activation=activation,
        swiglu_limit=limit,
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        warp_specialized=True,
        ws_dynamic_tiles=True,
        ws_prerotate=ws_prerotate,
        activations="a16",
    )
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], g2c, desc, rotations, launch,
        gate_experts=(0, 0), up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)

    rng = torch.Generator(device="cpu").manual_seed(993_300 + bits[0] + cap)
    x_scale = 0.025 if activation == "relu2" else 0.4
    x = (torch.randn((cap, hidden), generator=rng) * x_scale).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)

    live_counts = (1, 17, 256, 1024) if cap == 1024 else (1, 17, 129, cap)
    first_row = None
    with kernel_resolution_guard():
        for rows in live_counts:
            buffers.output.fill_(float("nan"))
            got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
            expected = reference_ungated_fitq_routed_moe(
                x[:rows], ids[:rows], weights[:rows], up, down, rotations,
                activation=activation, swiglu_limit=limit, output_dtype=torch.bfloat16,
                tile_k=tile[0],
            )
            assert_bitwise_equal(
                got, expected, f"ws_a16 {bits} {activation} srow={srow_dtype} prerot={ws_prerotate} rows={rows}"
            )
            if first_row is None:
                first_row = got[0].clone()
            else:
                assert torch.equal(got[0], first_row), f"WS A16 row-0 invariance failed at rows={rows}"


# ---------------------------------------------------------------------------
# 3. Fused FITQ 2.0 WS A8 Prefill (SM120 + SM121, mixed & flat, FP16 + FP32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bits", "activation", "limit", "broadcast_suh", "tile_n", "srow_dtype", "cap"),
    [
        ((10325, 10235), CLAMPED_RELU2, None, False, 256, torch.float16, 256),
        ((10325, 10235), CLAMPED_RELU2, None, True, 256, torch.float16, 256),
        ((10325, 10235), CLAMPED_RELU2, None, False, 256, torch.float32, 256),
        ((10325, 10235), CLAMPED_RELU2, None, True, 256, torch.float32, 1024),
        ((10325, 10325), CLAMPED_RELU2, None, False, 256, torch.float16, 256),
        ((10325, 10325), CLAMPED_RELU2, None, True, 256, torch.float32, 256),
        ((10325, 10325), CLAMPED_RELU2, 8.0, True, 128, torch.float32, 256),
        ((10235, 10235), CLAMPED_RELU2, None, False, 256, torch.float32, 256),
        ((10235, 10235), "relu2", None, True, 256, torch.float32, 256),
        ((2020, 2030), CLAMPED_RELU2, None, False, 256, torch.float32, 256),
        ((2020, 2030), CLAMPED_RELU2, None, True, 256, torch.float32, 256),
        ((4, 4), CLAMPED_RELU2, None, True, 256, torch.float32, 256),
        ((4, 1046), CLAMPED_RELU2, None, False, 256, torch.float32, 256),
    ],
    ids=[
        "2p5+3p5-perexp-fp16-m256",
        "2p5+3p5-bcast-fp16-m256",
        "2p5+3p5-perexp-fp32-m256",
        "2p5+3p5-bcast-fp32-m1024",
        "2p5-flat-perexp-fp16-m256",
        "2p5-flat-bcast-fp32-m256",
        "2p5-flat-limit8-n128-fp32",
        "3p5-flat-perexp-fp32-m256",
        "3p5-flat-relu2-bcast-fp32",
        "fq2+fq3-perexp-fp32",
        "fq2+fq3-bcast-fp32",
        "t4-flat-bcast-fp32",
        "t4+q4k6-perexp-fp32",
    ],
)
def test_ungated_fitq_ws_a8_prefill_oracle(
    bits: tuple[int, int],
    activation: str,
    limit: float | None,
    broadcast_suh: bool,
    tile_n: int,
    srow_dtype: torch.dtype,
    cap: int,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, inter, experts, top_k, block_m = 512, 512, 4, 2, 64
    tile = (64, tile_n, 64, tile_n)
    tiers, g2c, desc, rotations, up, down, tier_slots, up_counts = _make_ungated_fitq_fixture(
        hidden,
        inter,
        bits,
        device,
        seed=993_400 + bits[0] + bits[1] + tile_n + srow_dtype.itemsize,
        broadcast_suh=broadcast_suh,
        srow_dtype=srow_dtype,
    )
    slots = max_packed_route_slots(cap * top_k, block_m, experts)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=tier_slots[0],
        tier1_num_experts=tier_slots[1],
        route_num_experts=experts,
        top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=sms,
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile,
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        trellis_codebook=FITQ,
        fitq_srow_bytes=srow_dtype.itemsize,
        activation=activation,
        swiglu_limit=limit,
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        broadcast_suh=broadcast_suh,
        warp_specialized=True,
        ws_dynamic_tiles=True,
        activations="a8",
    )
    assert launch.fitq_ws_a8_fused_reduce is True
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], g2c, desc, rotations, launch,
        gate_experts=(0, 0), up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)

    rng = torch.Generator(device="cpu").manual_seed(993_500 + bits[0] + cap)
    x = (torch.randn((cap, hidden), generator=rng) * 0.25).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)

    live_counts = (1, 256, 1024) if cap == 1024 else (1, 33, cap)
    with kernel_resolution_guard():
        for rows in live_counts:
            buffers.output.fill_(float("nan"))
            got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
            dense = _dense_f64_ungated_layer(
                x[:rows], ids[:rows], weights[:rows], up, down, rotations.up_suh,
                activation=activation, swiglu_limit=limit, broadcast_suh=broadcast_suh,
            )
            _assert_a8_oracle(
                got,
                dense,
                label=f"ws_a8 {bits} {activation} srow={srow_dtype} bcast={broadcast_suh} rows={rows}",
            )


# ---------------------------------------------------------------------------
# 4. Real NemoChonk Flash (1536, 7168, E=512, k=10, rot=512) &
#    Nano (768, 4096, E=512, k=10, rot=256) with wide rotation, FP16 & FP32 srow,
#    m=1/16/64 decode invariance, and CUDA graph zero-allocation replay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "hidden", "inter", "wide_rot"),
    [
        ("flash", 1536, 7168, 512),
        ("nano", 768, 4096, 256),
    ],
    ids=["flash_1536x7168_rot512", "nano_768x4096_rot256"],
)
@pytest.mark.parametrize(
    ("mode", "cap", "block_m", "bits"),
    [
        ("decode", 64, 8, (10325, 10235)),
        ("ws_a16", 256, 64, (10325, 10235)),
        ("ws_a8_mixed", 256, 64, (10325, 10235)),
        ("ws_a8_flat_2p5", 256, 64, (10325, 10325)),
    ],
)
@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32], ids=["fp16_srow", "fp32_srow"])
def test_nemochonk_real_geometry_wide_rotation_and_cuda_graph(
    name: str,
    hidden: int,
    inter: int,
    wide_rot: int,
    mode: str,
    cap: int,
    block_m: int,
    bits: tuple[int, int],
    srow_dtype: torch.dtype,
) -> None:
    # Keep total GPU runtime lean while covering BOTH FP16 and FP32 on every mode for Flash,
    # and FP32 (NemoChonk Format 3) + decode/ws_a16 FP16 on Nano.
    if name == "nano" and srow_dtype == torch.float16 and mode.startswith("ws_a8"):
        pytest.skip("Nano WS A8 covered at FP32 srow; Flash covers both FP16 and FP32")

    is_a8 = mode.startswith("ws_a8")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)

    # Full NemoChonk routing table E=512, top_k=10; populate 16 active combined experts
    # (8 in tier0, 8 in tier1) and route into 14 of them so 2 experts remain 0-token.
    route_experts, active_experts, top_k = 512, 16, 10
    tile = (64, 256, 64, 256)
    seed = 993_700 + hidden + cap + bits[0] + srow_dtype.itemsize
    tiers, _g2c_small, desc, rotations, up, down, tier_slots, up_counts = _make_ungated_fitq_fixture(
        hidden,
        inter,
        bits,
        device,
        seed=seed,
        num_experts=active_experts,
        broadcast_suh=is_a8,
        ones_suh=True,
        down_srow_scale=0.015,
        srow_dtype=srow_dtype,
    )
    g2c = torch.full((route_experts,), -1, dtype=torch.int32, device=device)
    for e in range(active_experts):
        g2c[e * 31] = e

    rng = torch.Generator(device="cpu").manual_seed(seed + 1)
    layer_suh = torch.where(
        torch.rand((hidden,), generator=rng) > 0.5, 1.0, -1.0
    ).to(device=device, dtype=torch.float16)

    slots = max_packed_route_slots(cap * top_k, block_m, route_experts)
    options: dict = {}
    if mode != "decode":
        options["warp_specialized"] = True
        options["ws_dynamic_tiles"] = True
        options["activations"] = "a8" if is_a8 else "a16"
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=tier_slots[0],
        tier1_num_experts=tier_slots[1],
        route_num_experts=route_experts,
        top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=sms,
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile,
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        trellis_codebook=FITQ,
        fitq_srow_bytes=srow_dtype.itemsize,
        activation=CLAMPED_RELU2,
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        broadcast_suh=is_a8,
        **options,
    )
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], g2c, desc, rotations, launch,
        gate_experts=(0, 0), up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)
    premix = compile_trellis_input_mix_aot(features=hidden, rotation=wide_rot, max_rows=4096)

    x = (torch.randn((cap, hidden), generator=rng) * 0.25).to(device=device, dtype=torch.bfloat16)
    mapped_globals = torch.tensor([e * 31 for e in range(active_experts)], dtype=torch.int32)
    local_ids = torch.stack(
        [torch.randperm(active_experts - 2, generator=rng)[:top_k] for _ in range(cap)]
    ).to(dtype=torch.int32)
    global_ids = mapped_globals[local_ids.long()].to(device=device, dtype=torch.int32)
    local_ids_dev = local_ids.to(device=device)
    weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)
    mixed = torch.empty_like(x)

    def run(rows: int) -> torch.Tensor:
        premix.launch(x, layer_suh, mixed, scalars=(rows, sms * 4))
        return run_bound_mixed_trellis(mixed[:rows], weights[:rows], global_ids[:rows], binding, buffers)

    # Multi-live-count frozen callable reuse + oracle verification + strict m=1,16,64 invariance.
    first_row = None
    live_counts = (1, 16, 64) if mode == "decode" else (1, 37, cap)
    with kernel_resolution_guard():
        for rows in live_counts:
            buffers.output.fill_(float("nan"))
            got = run(rows).clone()
            if rows <= 16:
                dense = _dense_f64_ungated_layer(
                    x[:rows], local_ids_dev[:rows], weights[:rows], up, down, layer_suh,
                    activation=CLAMPED_RELU2, swiglu_limit=16.0, input_rotation=wide_rot,
                )
                if is_a8:
                    _assert_a8_oracle(got, dense, label=f"{name}-{mode}-{srow_dtype} rows={rows}")
                else:
                    rel_l2 = float((got.double() - dense).norm().item() / dense.norm().item())
                    cos = float(
                        torch.nn.functional.cosine_similarity(
                            got.double().reshape(1, -1), dense.reshape(1, -1)
                        ).item()
                    )
                    assert cos > 0.9999 and rel_l2 < 1.0e-2, (
                        f"{name}-{mode}-{srow_dtype} rows={rows}: cos={cos}, rel={rel_l2}"
                    )
                    exact = reference_ungated_fitq_routed_moe(
                        mixed[:rows], local_ids_dev[:rows], weights[:rows], up, down, rotations,
                        activation=CLAMPED_RELU2, swiglu_limit=16.0, output_dtype=torch.bfloat16,
                        tile_k=tile[0],
                    )
                    assert_bitwise_equal(got, exact, f"{name}-{mode}-{srow_dtype} exact rows={rows}")
            assert torch.isfinite(got).all()
            if not is_a8:
                if first_row is None:
                    first_row = got[0].clone()
                else:
                    assert torch.equal(got[0], first_row), (
                        f"{name}-{mode}-{srow_dtype} row-0 invariance failed at rows={rows}"
                    )

    # CUDA graph capture/replay with zero replay allocation & bitwise-identical output.
    want = run(cap).clone()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard():
        with torch.cuda.graph(graph):
            run(cap)
    torch.cuda.synchronize(device)
    mem_before = torch.cuda.memory_allocated(device)
    buffers.output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    mem_after = torch.cuda.memory_allocated(device)
    assert mem_after == mem_before, f"{name}-{mode}-{srow_dtype}: replay allocated {mem_after - mem_before} bytes"
    assert torch.equal(buffers.output[:cap], want), f"{name}-{mode}-{srow_dtype}: CUDA graph replay mismatch"


# ---------------------------------------------------------------------------
# 5. Empty-tier (header-only) at FP16 & FP32 srow + MUL1 clamped_relu2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32], ids=["fp16_srow", "fp32_srow"])
def test_ungated_fitq_empty_tier_header_only_and_mul1_clamped_relu2(srow_dtype: torch.dtype) -> None:
    """Verify header-only empty tier (up_experts=(4, 0) and (0, 4)) across A16/WS/A8 + MUL1."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, inter, experts, top_k, cap, block_m = 512, 512, 4, 2, 16, 8
    tile = (64, 256, 64, 256)

    for up_tiers, down_tiers in (
        ((0, 0, 0, 0), (0, 0, 0, 0)),
        ((1, 1, 1, 1), (1, 1, 1, 1)),
        ((0, 0, 0, 0), (1, 1, 1, 1)),
    ):
        tiers, g2c, desc, rotations, up, down, tier_slots, up_counts = _make_ungated_fitq_fixture(
            hidden,
            inter,
            (10325, 10235),
            device,
            seed=993_900 + up_tiers[0] + 2 * down_tiers[0] + srow_dtype.itemsize,
            up_tiers=up_tiers,
            down_tiers=down_tiers,
            srow_dtype=srow_dtype,
        )
        for ws, act_mode in ((False, "a16"), (True, "a16"), (True, "a8")):
            bm = 64 if ws else block_m
            sl = max_packed_route_slots(cap * top_k, bm, experts)
            launch = compile_mixed_trellis(
                size_m=cap,
                hidden_size=hidden,
                intermediate_size=inter,
                tier0_num_experts=tier_slots[0],
                tier1_num_experts=tier_slots[1],
                route_num_experts=experts,
                top_k=top_k,
                max_m_blocks=(sl + bm - 1) // bm,
                sms=sms,
                max_shared_mem=int(props.shared_memory_per_block_optin),
                force_tile_config=tile,
                tier0_bits=10325,
                tier1_bits=10235,
                trellis_codebook=FITQ,
                fitq_srow_bytes=srow_dtype.itemsize,
                activation=CLAMPED_RELU2,
                moe_block_size=bm,
                rotation_input_dtype="bf16",
                full_rotation_output_dtype="bf16",
                warp_specialized=ws,
                ws_dynamic_tiles=ws,
                activations=act_mode,
            )
            fitq_units = (
                (
                    float(ref._f32(ref.UNIT_BITS["fitq_q3k2p5"])),
                    float(ref._f32(ref.UNIT_BITS["fitq_q2k3p5"])),
                )
                if ws and act_mode == "a16"
                else None
            )
            binding = bind_mixed_trellis(
                tiers[0], tiers[1], g2c, desc, rotations, launch,
                gate_experts=(0, 0), up_experts=up_counts, fitq_units=fitq_units,
            )
            expected_fc2 = (
                max(sum(1 for t in down_tiers if t == 0), 1),
                max(sum(1 for t in down_tiers if t == 1), 1),
            )
            assert binding.fc2_counts == expected_fc2
            buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)
            rng = torch.Generator(device="cpu").manual_seed(993_950)
            x = (torch.randn((cap, hidden), generator=rng) * 0.3).to(device=device, dtype=torch.bfloat16)
            ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
                device=device, dtype=torch.int32
            )
            weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)
            got = run_bound_mixed_trellis(x, weights, ids, binding, buffers).clone()
            if act_mode == "a8":
                dense = _dense_f64_ungated_layer(
                    x, ids, weights, up, down, rotations.up_suh,
                    activation=CLAMPED_RELU2, swiglu_limit=16.0,
                )
                _assert_a8_oracle(got, dense, label=f"empty_tier_a8 up={up_tiers} dn={down_tiers} {srow_dtype}")
            else:
                expected = reference_ungated_fitq_routed_moe(
                    x, ids, weights, up, down, rotations,
                    activation=CLAMPED_RELU2, swiglu_limit=16.0, output_dtype=torch.bfloat16,
                    tile_k=tile[0],
                )
                assert_bitwise_equal(got, expected, f"empty_tier up={up_tiers} dn={down_tiers} ws={ws} {srow_dtype}")

    if srow_dtype == torch.float32:
        # MUL1 ungated clamped_relu2 vs relu2 (codebook-independent srow check, run once).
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


def _make_gated_fitq_uneven_fixture(
    hidden: int,
    intermediate: int,
    bits: tuple[int, int],
    device: torch.device,
    *,
    seed: int,
    gate_tiers: tuple[int, ...],
    up_tiers: tuple[int, ...],
    down_tiers: tuple[int, ...],
    srow_dtype: torch.dtype,
    empty_w2_header_only: bool = True,
):
    num_experts = len(up_tiers)
    gate = [
        base.FitqProjection(hidden, intermediate, bits[gate_tiers[e]], seed + 50 + e, device, srow_dtype=srow_dtype)
        for e in range(num_experts)
    ]
    up = [
        base.FitqProjection(hidden, intermediate, bits[up_tiers[e]], seed + 100 + e, device, srow_dtype=srow_dtype)
        for e in range(num_experts)
    ]
    down = [
        base.FitqProjection(intermediate, hidden, bits[down_tiers[e]], seed + 200 + e, device, srow_dtype=srow_dtype)
        for e in range(num_experts)
    ]
    gate_counts = (sum(t == 0 for t in gate_tiers), sum(t == 1 for t in gate_tiers))
    up_counts = (sum(t == 0 for t in up_tiers), sum(t == 1 for t in up_tiers))
    tier_slots = (max(gate_counts[0], up_counts[0], 1), max(gate_counts[1], up_counts[1], 1))
    total_slots = sum(tier_slots)
    g2c, desc = build_projection_tiered_maps(
        gate_tiers, up_tiers, down_tiers, tier_slots=tier_slots, device=device
    )
    dummy_u8 = torch.zeros(4, dtype=torch.uint8, device=device)
    tiers = []
    for tid in (0, 1):
        tile_u32 = trellis_tile_u32(bits[tid])
        g_list = [gate[e] for e in range(num_experts) if gate_tiers[e] == tid]
        u_list = [up[e] for e in range(num_experts) if up_tiers[e] == tid]
        d_list = [down[e] for e in range(num_experts) if down_tiers[e] == tid]
        planes = [p.trellis for p in g_list] + [p.trellis for p in u_list]
        if planes:
            w13 = torch.stack(planes).contiguous().view(torch.int32).reshape(-1)
            w13_srow = fitq_row_scale_table(
                [p.srow for p in g_list] + [p.srow for p in u_list], device=device, dtype=srow_dtype
            )
        else:
            w13 = torch.zeros((hidden // 16) * (intermediate // 16) * tile_u32, dtype=torch.int32, device=device)
            w13_srow = fitq_row_scale_table([], device=device, dtype=srow_dtype)
        if d_list:
            w2 = torch.stack([p.trellis for p in d_list]).contiguous().view(torch.int32).reshape(-1)
            w2_srow = fitq_row_scale_table([p.srow for p in d_list], device=device, dtype=srow_dtype)
        elif empty_w2_header_only:
            w2 = torch.zeros(4, dtype=torch.int32, device=device)
            w2_srow = fitq_row_scale_table([], device=device, dtype=srow_dtype)
        else:
            w2 = torch.zeros((intermediate // 16) * (hidden // 16) * tile_u32, dtype=torch.int32, device=device)
            w2_srow = fitq_row_scale_table(
                [torch.ones(hidden, dtype=srow_dtype, device=device)], device=device, dtype=srow_dtype
            )
        tiers.append(
            SimpleNamespace(
                num_experts=tier_slots[tid],
                trellis_codebook=FITQ,
                w13=w13,
                w2=w2,
                w13_scale=dummy_u8,
                w2_scale=dummy_u8,
                w13_global_scale=w13_srow,
                w2_global_scale=w2_srow,
            )
        )
    inter_rot = torch.ones((total_slots, 3 * intermediate), dtype=torch.float16, device=device)
    gate_suh = torch.ones((total_slots, hidden), dtype=torch.float16, device=device)
    up_suh = torch.ones((total_slots, hidden), dtype=torch.float16, device=device)
    down_svh = torch.ones((total_slots, hidden), dtype=torch.float16, device=device)
    for e in range(num_experts):
        inter_rot[e, :intermediate] = gate[e].svh
        inter_rot[e, intermediate : 2 * intermediate] = up[e].svh
        inter_rot[e, 2 * intermediate :] = down[e].suh
        gate_suh[e] = gate[e].suh
        up_suh[e] = up[e].suh
        down_svh[e] = down[e].svh
    rotations = MixedTrellisRotations(
        intermediate=inter_rot.contiguous(),
        gate_suh=gate_suh.contiguous(),
        up_suh=up_suh.contiguous(),
        down_svh=down_svh.contiguous(),
    )
    return tuple(tiers), g2c, desc, rotations, gate, up, down, tier_slots, gate_counts, up_counts


@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated"])
@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32], ids=["fp16_srow", "fp32_srow"])
def test_fitq_uneven_and_empty_down_tiers_gated_and_ungated(
    gated: bool, srow_dtype: torch.dtype
) -> None:
    """Live GPU verification for uneven W2 counts (3,1) and header-only empty W2 tiers (4,0)/(0,4)
    across A16 decode, WS A16 prefill, and WS A8 prefill, plus fail-closed out-of-range down locals."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, inter, experts, top_k, cap, block_m = 512, 512, 4, 2, 16, 8
    tile = (64, 256, 64, 256)
    bits = (10325, 10235)
    act = "silu" if gated else CLAMPED_RELU2

    rng = torch.Generator(device="cpu").manual_seed(993_980 + int(gated) * 17 + srow_dtype.itemsize)
    x = (torch.randn((cap, hidden), generator=rng) * 0.25).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)

    for case_idx, (down_tiers, expected_fc2) in enumerate(
        (
            ((0, 0, 0, 1), (3, 1)),  # uneven: tier0 W2 count (3) > FC1 slots (2)
            ((0, 0, 0, 0), (4, 0)),  # empty tier1 W2 (header-only, 0 down experts)
            ((1, 1, 1, 1), (0, 4)),  # empty tier0 W2 (header-only, 0 down experts)
        )
    ):
        fc1_tiers = (0, 1, 0, 1)
        seed = 993_990 + case_idx * 100 + int(gated) * 1000 + srow_dtype.itemsize
        if gated:
            tiers, g2c, desc, rotations, gate, up, down, tier_slots, g_cnt, u_cnt = (
                _make_gated_fitq_uneven_fixture(
                    hidden,
                    inter,
                    bits,
                    device,
                    seed=seed,
                    gate_tiers=fc1_tiers,
                    up_tiers=fc1_tiers,
                    down_tiers=down_tiers,
                    srow_dtype=srow_dtype,
                    empty_w2_header_only=True,
                )
            )
        else:
            tiers, g2c, desc, rotations, up, down, tier_slots, u_cnt = _make_ungated_fitq_fixture(
                hidden,
                inter,
                bits,
                device,
                seed=seed,
                up_tiers=fc1_tiers,
                down_tiers=down_tiers,
                srow_dtype=srow_dtype,
                empty_w2_header_only=True,
            )
            gate = None
            g_cnt = (0, 0)

        a16_ref = None
        for ws, act_mode in ((False, "a16"), (True, "a16"), (True, "a8")):
            bm = 64 if ws else block_m
            sl = max_packed_route_slots(cap * top_k, bm, experts)
            launch = compile_mixed_trellis(
                size_m=cap,
                hidden_size=hidden,
                intermediate_size=inter,
                tier0_num_experts=tier_slots[0],
                tier1_num_experts=tier_slots[1],
                route_num_experts=experts,
                top_k=top_k,
                max_m_blocks=(sl + bm - 1) // bm,
                sms=sms,
                max_shared_mem=int(props.shared_memory_per_block_optin),
                force_tile_config=tile,
                tier0_bits=bits[0],
                tier1_bits=bits[1],
                trellis_codebook=FITQ,
                fitq_srow_bytes=srow_dtype.itemsize,
                activation=act,
                moe_block_size=bm,
                rotation_input_dtype="bf16",
                full_rotation_output_dtype="bf16",
                warp_specialized=ws,
                ws_dynamic_tiles=ws,
                activations=act_mode,
            )
            binding = bind_mixed_trellis(
                tiers[0], tiers[1], g2c, desc, rotations, launch,
                gate_experts=g_cnt, up_experts=u_cnt,
            )
            assert binding.fc2_counts == expected_fc2

            # Out-of-range down local in either tier fails closed at bind time on CUDA.
            bad_desc = desc.clone().view(3, -1)
            bad_tier = 1 if expected_fc2[1] == 0 else 0
            bad_desc[2, 0] = (bad_tier << 9) | expected_fc2[bad_tier]
            with pytest.raises(ValueError, match="down-projection descriptor locals"):
                bind_mixed_trellis(
                    tiers[0], tiers[1], g2c, bad_desc.reshape(-1), rotations, launch,
                    gate_experts=g_cnt, up_experts=u_cnt,
                )

            buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)
            got = run_bound_mixed_trellis(x, weights, ids, binding, buffers).clone()
            torch.cuda.synchronize(device)
            label = f"gated={gated} dn={down_tiers} ws={ws} mode={act_mode} {srow_dtype}"
            if act_mode == "a16":
                if gated:
                    expected = base.reference_fitq_routed_moe(
                        x, ids, weights, gate, up, down, rotations,
                        activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16,
                        tile_k=tile[0],
                    )
                else:
                    expected = reference_ungated_fitq_routed_moe(
                        x, ids, weights, up, down, rotations,
                        activation=CLAMPED_RELU2, swiglu_limit=16.0, output_dtype=torch.bfloat16,
                        tile_k=tile[0],
                    )
                assert_bitwise_equal(got, expected, label)
                if a16_ref is None:
                    a16_ref = expected.double()
            else:
                assert a16_ref is not None
                _assert_a8_oracle(got, a16_ref, label=label)
