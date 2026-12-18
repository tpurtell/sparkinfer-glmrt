"""GPU correctness, oracle, invariance, and CUDA-graph suite for NemoChonk ungated FITQ.

Validates on BOTH SM120 (RTX PRO 6000 / RTX 5090) and SM121 (GB10 Spark):
1. Exhaustive 65,536-value BF16 bit-exact equivalence of ``clamped_relu2_value``
   against NemoChonk's exact PyTorch formula ``relu(bf16(L * tanh(bf16(x) / L)))^2``.
2. Independent PyTorch exact & dense F64 oracles for ungated ``clamped_relu2``
   (default limit=16.0 and non-default limit=8.0) and ungated ``relu2``:
   - FITQ 2.5+3.5 (``[10325, 10235]``) mixed-width per-projection routing,
     uniform ``(10325, 10325)`` / ``(10235, 10235)``, legacy Q ``(1032, 1033)``,
     ``(1033, 4)``, ``(4, 4)``, ``(4, 6)``, plus MUL1 ``clamped_relu2``.
   - Cooperative A16 decode (``warp_specialized=False``) and warp-specialized A16
     prefill (``warp_specialized=True, activations="a16"``) on BOTH SM120 and SM121.
   - SM120 flat native WS A8 (``(10325, 10325)``, ``(10235, 10235)``, ``(1032, 1033)``,
     ``(4, 4)``, ``(4, 6)``) with both ``broadcast_suh=False`` and ``broadcast_suh=True``,
     and SM121 fail-closed check for flat native A8 plus SM121 legacy Q A8.
3. Real NemoChonk geometries with wide input rotation:
   - Flash ``(H=1536, I=7168, E=512, top_k=10)`` with wide rotation ``512``.
   - Nano ``(H=768, I=4096, E=512, top_k=10)`` with wide rotation ``256``.
4. Boundary/invariance/serving invariants:
   - Empty tier (header-only tier with ``up_experts=0``), 0-token experts, partial routes,
     saturating/negative inputs, strict ``m1 == m_live`` bitwise row invariance on A16,
     frozen-callable reuse across multiple live token counts (``kernel_resolution_guard``),
     and CUDA graph capture/replay with zero replay allocation.
"""

from __future__ import annotations

import json
import math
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


def _device_cc() -> tuple[int, int]:
    return tuple(torch.cuda.get_device_capability(torch.cuda.current_device()))


@pytest.fixture(autouse=True)
def _codes_json(monkeypatch, tmp_path):
    from b12x.gemm.trellis_linear._fitq import FITQ_Q_SPECS

    codes = []
    for name, (marker, q3, k, delta, centre2) in FITQ_Q_SPECS.items():
        codes.append(
            {
                "name": name,
                "code_id": marker,
                "value": "q3" if q3 else "q2",
                "K": k,
                "delta": delta,
                "centre": centre2 / 2,
                "unit": float(ref._f32(ref.UNIT_BITS[name])),
            }
        )
    path = tmp_path / "codes.json"
    path.write_text(json.dumps({"codes": codes}))
    monkeypatch.setenv("B12X_FITQ_CODES_JSON", str(path))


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

    # Independent PyTorch oracle matching NemoChonk ops.clamped_relu2(round_before_relu=True, out_dtype=f32)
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
# Helpers: ungated FITQ fixtures & independent PyTorch oracles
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
        # Kernel uses half2_mul(cvt_bf16x2_to_f16x2(x), suh_up) then H128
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
        # Wide rotation applies a single layer suh across all experts before routed H128.
        rotated_all = wide.rotate(x, suh_table, input_rotation)
    else:
        rotated_all = None

    def _w64(proj: base.FitqProjection) -> torch.Tensor:
        frags = proj.fragments.to(x.device).double()
        if proj.zero_point is not None:
            frags = frags + proj.zero_point
        return frags * proj.scale.double()[None, :]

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
):
    if up_tiers is None:
        up_tiers = tuple(i % 2 for i in range(num_experts))
    if down_tiers is None:
        down_tiers = tuple((i + 1) % 2 for i in range(num_experts))
    assert len(up_tiers) == num_experts and len(down_tiers) == num_experts

    up = [
        base.FitqProjection(hidden, intermediate, bits[up_tiers[e]], seed + 100 + e, device)
        for e in range(num_experts)
    ]
    down = [
        base.FitqProjection(intermediate, hidden, bits[down_tiers[e]], seed + 200 + e, device)
        for e in range(num_experts)
    ]
    if down_srow_scale != 1.0:
        for e, p in enumerate(down):
            p.srow = (p.srow.float() * down_srow_scale).to(torch.float16)
            p.scale = ref.engine_scale(p.srow.cpu(), base.CODES[bits[down_tiers[e]]]).to(device)
    if ones_suh:
        for p in up:
            p.suh = torch.ones_like(p.suh)

    up_counts = (sum(1 for t in up_tiers if t == 0), sum(1 for t in up_tiers if t == 1))
    down_counts = (sum(1 for t in down_tiers if t == 0), sum(1 for t in down_tiers if t == 1))
    tier_slots = (max(up_counts[0], down_counts[0], 1), max(up_counts[1], down_counts[1], 1))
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
            w13_srow = fitq_row_scale_table([p.srow for p in up_list], device=device)
        else:
            w13 = torch.zeros(
                (hidden // 16) * (intermediate // 16) * tile_u32,
                dtype=torch.int32,
                device=device,
            )
            w13_srow = fitq_row_scale_table([], device=device)
        if dn_list:
            w2 = torch.stack([p.trellis for p in dn_list]).contiguous().view(torch.int32).reshape(-1)
            w2_srow = fitq_row_scale_table([p.srow for p in dn_list], device=device)
        else:
            w2 = torch.zeros(
                (intermediate // 16) * (hidden // 16) * tile_u32,
                dtype=torch.int32,
                device=device,
            )
            w2_srow = fitq_row_scale_table(
                [torch.ones(hidden, dtype=torch.float16, device=device)], device=device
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
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bits", "activation", "limit", "broadcast_suh"),
    [
        ((10325, 10235), CLAMPED_RELU2, None, False),
        ((10325, 10235), CLAMPED_RELU2, 8.0, False),
        ((10325, 10235), CLAMPED_RELU2, None, True),
        ((10325, 10235), "relu2", None, False),
        ((10325, 10325), CLAMPED_RELU2, None, False),
        ((10235, 10235), CLAMPED_RELU2, None, False),
        ((1032, 1033), CLAMPED_RELU2, None, False),
        ((1033, 4), CLAMPED_RELU2, None, False),
        ((4, 4), CLAMPED_RELU2, None, False),
        ((4, 6), CLAMPED_RELU2, None, False),
    ],
    ids=[
        "2p5+3p5-clamped16",
        "2p5+3p5-clamped8",
        "2p5+3p5-clamped16-bcast",
        "2p5+3p5-relu2",
        "2p5-flat-clamped16",
        "3p5-flat-clamped16",
        "q3k2+q3k3-clamped16",
        "q3k3+t4-clamped16",
        "t4-flat-clamped16",
        "t4+t6-clamped16",
    ],
)
def test_ungated_fitq_a16_decode_bitwise_exact(
    bits: tuple[int, int],
    activation: str,
    limit: float | None,
    broadcast_suh: bool,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, inter, experts, top_k, cap, block_m = 512, 512, 4, 2, 16, 8
    tile = (64, 256, 64, 256)
    tiers, g2c, desc, rotations, up, down, tier_slots, up_counts = _make_ungated_fitq_fixture(
        hidden, inter, bits, device, seed=993_000 + bits[0] + bits[1], broadcast_suh=broadcast_suh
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
        activation=activation,
        swiglu_limit=limit,
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        broadcast_suh=broadcast_suh,
        direct_topk_routes=False,
    )
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], g2c, desc, rotations, launch,
        gate_experts=(0, 0), up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)

    rng = torch.Generator(device="cpu").manual_seed(993_100 + bits[0])
    # Include both moderate and large values so clamped_relu2 exercises tanh saturation & negatives;
    # keep unclamped relu2 within FP16 intermediate range.
    x_scale = 0.025 if activation == "relu2" else 0.4
    x = (torch.randn((cap, hidden), generator=rng) * x_scale).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)

    first_row = None
    with kernel_resolution_guard():
        for rows in (1, 3, 9, cap):
            buffers.output.fill_(float("nan"))
            got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
            expected = reference_ungated_fitq_routed_moe(
                x[:rows], ids[:rows], weights[:rows], up, down, rotations,
                activation=activation, swiglu_limit=limit, output_dtype=torch.bfloat16,
                tile_k=tile[0], broadcast_suh=broadcast_suh,
            )
            assert_bitwise_equal(got, expected, f"decode {bits} {activation} limit={limit} rows={rows}")
            dense = _dense_f64_ungated_layer(
                x[:rows], ids[:rows], weights[:rows], up, down, rotations.up_suh,
                activation=activation, swiglu_limit=limit, broadcast_suh=broadcast_suh,
            )
            rel_l2 = float((got.double() - dense).norm().item() / dense.norm().item())
            assert rel_l2 < 1.5e-2, f"decode dense rel_l2={rel_l2}"
            if first_row is None:
                first_row = got[0].clone()
            else:
                assert torch.equal(got[0], first_row), f"row-0 invariance failed at rows={rows}"


@pytest.mark.parametrize(
    ("bits", "activation", "limit", "ws_prerotate"),
    [
        ((10325, 10235), CLAMPED_RELU2, None, True),
        ((10325, 10235), CLAMPED_RELU2, None, False),
        ((10325, 10235), CLAMPED_RELU2, 8.0, True),
        ((10325, 10235), "relu2", None, True),
        ((10325, 10325), CLAMPED_RELU2, None, True),
        ((10235, 10235), CLAMPED_RELU2, None, True),
        ((1032, 1033), CLAMPED_RELU2, None, True),
        ((4, 6), CLAMPED_RELU2, None, True),
    ],
    ids=[
        "2p5+3p5-clamped16-prerot",
        "2p5+3p5-clamped16-intile",
        "2p5+3p5-clamped8-prerot",
        "2p5+3p5-relu2-prerot",
        "2p5-flat-clamped16",
        "3p5-flat-clamped16",
        "q3k2+q3k3-clamped16",
        "t4+t6-clamped16",
    ],
)
def test_ungated_fitq_ws_a16_prefill_bitwise_exact(
    bits: tuple[int, int],
    activation: str,
    limit: float | None,
    ws_prerotate: bool,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, inter, experts, top_k, cap, block_m = 512, 512, 4, 2, 256, 64
    tile = (64, 256, 64, 256)
    tiers, g2c, desc, rotations, up, down, tier_slots, up_counts = _make_ungated_fitq_fixture(
        hidden, inter, bits, device, seed=993_200 + bits[0] + bits[1]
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

    rng = torch.Generator(device="cpu").manual_seed(993_300 + bits[0])
    x_scale = 0.025 if activation == "relu2" else 0.4
    x = (torch.randn((cap, hidden), generator=rng) * x_scale).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)

    first_row = None
    with kernel_resolution_guard():
        for rows in (1, 17, 129, cap):
            buffers.output.fill_(float("nan"))
            got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
            expected = reference_ungated_fitq_routed_moe(
                x[:rows], ids[:rows], weights[:rows], up, down, rotations,
                activation=activation, swiglu_limit=limit, output_dtype=torch.bfloat16,
                tile_k=tile[0],
            )
            assert_bitwise_equal(got, expected, f"ws_a16 {bits} {activation} prerot={ws_prerotate} rows={rows}")
            if first_row is None:
                first_row = got[0].clone()
            else:
                assert torch.equal(got[0], first_row), f"WS A16 row-0 invariance failed at rows={rows}"


# ---------------------------------------------------------------------------
# 3. Fused FITQ WS A8 Prefill (SM120 flat native + legacy Q/T4+T6; SM121 legacy Q/T4+T6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bits", "activation", "limit", "broadcast_suh", "tile_n", "sm120_only"),
    [
        ((10325, 10325), CLAMPED_RELU2, None, False, 256, True),
        ((10325, 10325), CLAMPED_RELU2, None, True, 256, True),
        ((10325, 10325), CLAMPED_RELU2, 8.0, True, 128, True),
        ((10235, 10235), CLAMPED_RELU2, None, False, 256, True),
        ((10235, 10235), CLAMPED_RELU2, None, True, 256, True),
        ((10235, 10235), "relu2", None, True, 256, True),
        ((4, 4), CLAMPED_RELU2, None, True, 256, True),
        ((1032, 1033), CLAMPED_RELU2, None, False, 256, False),
        ((1032, 1033), CLAMPED_RELU2, None, True, 256, False),
        ((4, 6), CLAMPED_RELU2, None, False, 256, False),
    ],
    ids=[
        "sm120-2p5-flat-perexp",
        "sm120-2p5-flat-bcast",
        "sm120-2p5-flat-limit8-n128",
        "sm120-3p5-flat-perexp",
        "sm120-3p5-flat-bcast",
        "sm120-3p5-flat-relu2",
        "sm120-t4-flat-bcast",
        "q3k2+q3k3-perexp",
        "q3k2+q3k3-bcast",
        "t4+t6-perexp",
    ],
)
def test_ungated_fitq_ws_a8_prefill_oracle(
    bits: tuple[int, int],
    activation: str,
    limit: float | None,
    broadcast_suh: bool,
    tile_n: int,
    sm120_only: bool,
) -> None:
    cc = _device_cc()
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, inter, experts, top_k, cap, block_m = 512, 512, 4, 2, 256, 64
    tile = (64, tile_n, 64, tile_n)
    tiers, g2c, desc, rotations, up, down, tier_slots, up_counts = _make_ungated_fitq_fixture(
        hidden, inter, bits, device, seed=993_400 + bits[0] + tile_n, broadcast_suh=broadcast_suh
    )
    slots = max_packed_route_slots(cap * top_k, block_m, experts)
    compile_kwargs = dict(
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
    if sm120_only and cc != (12, 0):
        with pytest.raises(ValueError, match="SM120"):
            compile_mixed_trellis(**compile_kwargs)
        return

    launch = compile_mixed_trellis(**compile_kwargs)
    assert launch.fitq_ws_a8_fused_reduce is True
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], g2c, desc, rotations, launch,
        gate_experts=(0, 0), up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)

    rng = torch.Generator(device="cpu").manual_seed(993_500 + bits[0])
    x = (torch.randn((cap, hidden), generator=rng) * 0.25).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)

    with kernel_resolution_guard():
        for rows in (1, 33, cap):
            buffers.output.fill_(float("nan"))
            got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
            dense = _dense_f64_ungated_layer(
                x[:rows], ids[:rows], weights[:rows], up, down, rotations.up_suh,
                activation=activation, swiglu_limit=limit, broadcast_suh=broadcast_suh,
            )
            _assert_a8_oracle(got, dense, label=f"ws_a8 {bits} {activation} bcast={broadcast_suh} rows={rows}")


# ---------------------------------------------------------------------------
# 4. Real NemoChonk Flash (1536, 7168, E=512, k=10, rot=512) & Nano (768, 4096, E=512, k=10, rot=256)
#    plus edge cases (empty tier, 0-token experts, CUDA graph zero-alloc replay)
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
        ("decode", 16, 8, (10325, 10235)),
        ("ws_a16", 256, 64, (10325, 10235)),
        ("ws_a8_flat_2p5", 256, 64, (10325, 10325)),
        ("ws_a8_flat_3p5", 256, 64, (10235, 10235)),
    ],
)
def test_nemochonk_real_geometry_wide_rotation_and_cuda_graph(
    name: str,
    hidden: int,
    inter: int,
    wide_rot: int,
    mode: str,
    cap: int,
    block_m: int,
    bits: tuple[int, int],
) -> None:
    cc = _device_cc()
    is_a8 = mode.startswith("ws_a8")
    if is_a8 and cc != (12, 0):
        pytest.skip("flat native A8 is SM120-only; SM121 runs A16 whole-pair")

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)

    # Full NemoChonk routing table E=512, top_k=10; populate 16 active combined experts
    # (8 in tier0, 8 in tier1) and route into them while leaving other experts 0-token!
    route_experts, active_experts, top_k = 512, 16, 10
    tile = (64, 256, 64, 256)
    seed = 993_700 + hidden + cap + bits[0]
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
    )
    # Map the 512 global experts sparsely onto the 16 populated experts (and leave some unmapped=-1
    # to test route bounds safely, while routing tokens to mapped + 0-token experts).
    g2c = torch.full((route_experts,), -1, dtype=torch.int32, device=device)
    for e in range(active_experts):
        g2c[e * 31] = e  # spread across 0..465 inside E=512 namespace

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
        activation=CLAMPED_RELU2,
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        broadcast_suh=is_a8,
        direct_topk_routes=False,
        **options,
    )
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], g2c, desc, rotations, launch,
        gate_experts=(0, 0), up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)
    premix = compile_trellis_input_mix_aot(features=hidden, rotation=wide_rot, max_rows=max(cap, 256))

    # Leave experts 14 & 15 strictly 0-token (route only among 0..13 mapped global IDs)
    mapped_globals = torch.tensor([e * 31 for e in range(active_experts - 2)], dtype=torch.int32)
    x = (torch.randn((cap, hidden), generator=rng) * 0.15).to(device=device, dtype=torch.bfloat16)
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

    # Multi-live-count frozen callable reuse + oracle verification
    first_row = None
    live_counts = (1, 5, cap) if mode == "decode" else (1, 37, cap)
    with kernel_resolution_guard():
        for rows in live_counts:
            buffers.output.fill_(float("nan"))
            got = run(rows).clone()
            if rows <= 5:
                dense = _dense_f64_ungated_layer(
                    x[:rows], local_ids_dev[:rows], weights[:rows], up, down, layer_suh,
                    activation=CLAMPED_RELU2, swiglu_limit=16.0, input_rotation=wide_rot,
                )
                if is_a8:
                    _assert_a8_oracle(got, dense, label=f"{name}-{mode} rows={rows}")
                else:
                    rel_l2 = float((got.double() - dense).norm().item() / dense.norm().item())
                    cos = float(
                        torch.nn.functional.cosine_similarity(
                            got.double().reshape(1, -1), dense.reshape(1, -1)
                        ).item()
                    )
                    assert cos > 0.9999 and rel_l2 < 1.0e-2, f"{name}-{mode} rows={rows}: cos={cos}, rel={rel_l2}"
                    exact = reference_ungated_fitq_routed_moe(
                        mixed[:rows], local_ids_dev[:rows], weights[:rows], up, down, rotations,
                        activation=CLAMPED_RELU2, swiglu_limit=16.0, output_dtype=torch.bfloat16,
                        tile_k=tile[0],
                    )
                    assert_bitwise_equal(got, exact, f"{name}-{mode} exact rows={rows}")
            assert torch.isfinite(got).all()
            if not is_a8:
                if first_row is None:
                    first_row = got[0].clone()
                else:
                    assert torch.equal(got[0], first_row), f"{name}-{mode} row-0 invariance at rows={rows}"

    # CUDA graph capture/replay with zero replay allocation & bitwise-identical output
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
    assert mem_after == mem_before, f"{name}-{mode}: replay allocated {mem_after - mem_before} bytes"
    assert torch.equal(buffers.output[:cap], want), f"{name}-{mode}: CUDA graph replay mismatch"


def test_ungated_fitq_empty_tier_header_only_and_mul1_clamped_relu2() -> None:
    """Verify header-only empty tier (up_experts=(4, 0) and (0, 4)) + MUL1 clamped_relu2."""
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
            hidden, inter, (10325, 10235), device, seed=993_900 + up_tiers[0] + 2 * down_tiers[0],
            up_tiers=up_tiers, down_tiers=down_tiers,
        )
        slots = max_packed_route_slots(cap * top_k, block_m, experts)
        for ws in (False, True):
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
                activation=CLAMPED_RELU2,
                moe_block_size=bm,
                rotation_input_dtype="bf16",
                full_rotation_output_dtype="bf16",
                warp_specialized=ws,
                ws_dynamic_tiles=ws,
            )
            fitq_units = (
                (
                    float(ref._f32(ref.UNIT_BITS["fitq_q3k2p5"])),
                    float(ref._f32(ref.UNIT_BITS["fitq_q2k3p5"])),
                )
                if ws
                else None
            )
            binding = bind_mixed_trellis(
                tiers[0], tiers[1], g2c, desc, rotations, launch,
                gate_experts=(0, 0), up_experts=up_counts, fitq_units=fitq_units,
            )
            buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)
            rng = torch.Generator(device="cpu").manual_seed(993_950)
            x = (torch.randn((cap, hidden), generator=rng) * 0.3).to(device=device, dtype=torch.bfloat16)
            ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
                device=device, dtype=torch.int32
            )
            weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)
            got = run_bound_mixed_trellis(x, weights, ids, binding, buffers).clone()
            expected = reference_ungated_fitq_routed_moe(
                x, ids, weights, up, down, rotations,
                activation=CLAMPED_RELU2, swiglu_limit=16.0, output_dtype=torch.bfloat16,
                tile_k=tile[0],
            )
            assert_bitwise_equal(got, expected, f"empty_tier up={up_tiers} dn={down_tiers} ws={ws}")

    # MUL1 ungated clamped_relu2 vs relu2: verify clamped_relu2 compiles, runs, is finite,
    # and clamps saturated activations strictly below unclamped relu2.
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
