"""MC-FITQ routed experts in the cooperative mixed Trellis kernel, bitwise.

The oracle decodes every expert projection on the CPU with the independent
FITQ reference (``tests._reference.fitq_trellis``: the exact integer
fragments ``2q - 2*centre`` and the FP32 row factor ``fp32(fitq_srow) *
unit / 2``). Its GEMMs accumulate those fragments in the kernel's MMA order,
multiply each FP32 column by its row factor and round to FP16, then run the
same intermediate and output rotations as the MCG/MUL1 oracle.
"""

from __future__ import annotations

from dataclasses import replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Float32, Int32
import numpy as np
import pytest
import torch

from b12x._lib.intrinsics import f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32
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
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from tests._reference import fitq_trellis as ref
from tests.moe.test_mul1_routed_experts import (
    _pack_half2_u32,
    _run_exact_fc2_rot_f32,
    _run_exact_had128_f32,
    _run_exact_inter_rot_act_f16,
    _sm12x_available,
    assert_bitwise_equal,
)

CODES = {4: "fitq_t4", 6: "fitq_t6"}
pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")


class FitqProjection:
    """One MC-FITQ projection as GPTQModel stores it, plus its CPU decode."""

    def __init__(self, k: int, n: int, bits: int, seed: int, device: torch.device):
        rng = np.random.default_rng(seed)
        raw = rng.integers(-32768, 32768, size=(k // 16, n // 16, 16 * bits), dtype=np.int16)
        self.trellis = torch.from_numpy(raw).to(device)
        self.suh = torch.from_numpy(rng.choice([-1.0, 1.0], k).astype(np.float16)).to(device)
        self.svh = torch.from_numpy(rng.choice([-1.0, 1.0], n).astype(np.float16)).to(device)
        self.srow = torch.from_numpy(rng.uniform(0.25, 4.0, n).astype(np.float16)).to(device)
        code = CODES[bits]
        tiles = ref.tile_matrix(ref.engine_fragments(raw.tobytes(), code))
        self.fragments = (
            tiles.reshape(k // 16, n // 16, 16, 16).permute(0, 2, 1, 3).reshape(k, n).to(torch.float16)
        )
        self.scale = ref.engine_scale(self.srow.cpu(), code).to(device)


_GEMM_CACHE: dict[tuple[int, int, int, int], object] = {}


def _exact_gemm_f32(a_f16: torch.Tensor, b_f16: torch.Tensor, *, tile_k: int = 64) -> torch.Tensor:
    """The MCG/MUL1 oracle's ``m16n8k16`` chain GEMM, returning its FP32 sums."""
    m, k = a_f16.shape
    _, n = b_f16.shape
    chains = tile_k // 32
    rows = ((max(m, 1) + 7) // 8) * 8
    a_work = torch.zeros((rows, k), dtype=torch.float16, device=a_f16.device)
    a_work[:m].copy_(a_f16)
    b_work = b_f16.contiguous()
    c_work = torch.empty((rows, n), dtype=torch.float32, device=a_f16.device)
    a_flat, b_flat, c_flat = a_work.reshape(-1), b_work.reshape(-1), c_work.reshape(-1)
    key = (k, n, chains, rows)
    if key not in _GEMM_CACHE:
        k_iters = k // tile_k

        @cute.kernel
        def _gemm(a_t: cute.Tensor, b_t: cute.Tensor, c_t: cute.Tensor):
            lane, _, _ = cute.arch.thread_idx()
            m_blk, n_tile, _ = cute.arch.block_idx()
            r = Int32(2) * (lane % Int32(4))
            c = lane // Int32(4)
            m_row = m_blk * Int32(8) + c
            n_col0 = n_tile * Int32(16) + c
            n_col1 = n_col0 + Int32(8)
            acc = cute.make_rmem_tensor((chains, 4), Float32)
            for ch in cutlass.range_constexpr(chains):
                for j in cutlass.range_constexpr(4):
                    acc[ch, j] = Float32(0.0)
            for kt in range(k_iters):
                for ch in cutlass.range_constexpr(chains):
                    for sub in cutlass.range_constexpr(2):
                        k0 = Int32((kt * tile_k) + (ch * 32) + (sub * 16)) + r
                        k1, k2, k3 = k0 + Int32(1), k0 + Int32(8), k0 + Int32(9)
                        a0 = _pack_half2_u32(a_t, m_row * Int32(k) + k0, m_row * Int32(k) + k1)
                        a1 = _pack_half2_u32(a_t, m_row * Int32(k) + k2, m_row * Int32(k) + k3)
                        o0 = _pack_half2_u32(b_t, k0 * Int32(n) + n_col0, k1 * Int32(n) + n_col0)
                        o1 = _pack_half2_u32(b_t, k2 * Int32(n) + n_col0, k3 * Int32(n) + n_col0)
                        o2 = _pack_half2_u32(b_t, k0 * Int32(n) + n_col1, k1 * Int32(n) + n_col1)
                        o3 = _pack_half2_u32(b_t, k2 * Int32(n) + n_col1, k3 * Int32(n) + n_col1)
                        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                            acc[ch, 0], acc[ch, 1], acc[ch, 2], acc[ch, 3], o0, o2, o1, o3, a0, a1)
                        acc[ch, 0] = d0
                        acc[ch, 1] = d1
                        acc[ch, 2] = d2
                        acc[ch, 3] = d3
            if cutlass.const_expr(chains == 4):
                s = [acc[0, j] + ((acc[1, j] + acc[3, j]) + acc[2, j]) for j in range(4)]
            else:
                s = [acc[0, j] + acc[1, j] for j in range(4)]
            out_r0 = m_blk * Int32(8) + Int32(2) * (lane % Int32(4))
            out_r1 = out_r0 + Int32(1)
            c_t[out_r0 * Int32(n) + n_col0] = s[0]
            c_t[out_r1 * Int32(n) + n_col0] = s[1]
            c_t[out_r0 * Int32(n) + n_col1] = s[2]
            c_t[out_r1 * Int32(n) + n_col1] = s[3]

        @cute.jit
        def _launch(a_t: cute.Tensor, b_t: cute.Tensor, c_t: cute.Tensor, stream):
            _gemm(a_t, b_t, c_t).launch(grid=(rows // 8, n // 16, 1), block=(32, 1, 1), stream=stream)

        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        _GEMM_CACHE[key] = cute.compile(
            _launch, from_dlpack(a_flat), from_dlpack(b_flat), from_dlpack(c_flat), stream)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    _GEMM_CACHE[key](from_dlpack(a_flat), from_dlpack(b_flat), from_dlpack(c_flat), stream)
    return c_work[:m]


def _fitq_gemm(a_f16: torch.Tensor, proj: FitqProjection, tile_k: int) -> torch.Tensor:
    """FP16(acc * row factor): the kernel's FITQ store before the output Hadamard."""
    acc = _exact_gemm_f32(a_f16, proj.fragments.to(a_f16.device), tile_k=tile_k)
    return (acc * proj.scale[None, :]).to(torch.float16)


def reference_fitq_routed_moe(x, topk_ids, topk_weights, gate, up, down, rotations, *,
                              activation, swiglu_limit, output_dtype, tile_k):
    m, hidden = x.shape
    top_k = topk_ids.shape[1]
    routes = torch.zeros((m, top_k, hidden), dtype=torch.float32, device=x.device)
    ids = topk_ids.cpu().numpy()
    for expert in sorted({int(e) for e in ids.reshape(-1) if int(e) >= 0}):
        where = np.argwhere(ids == expert)
        token = torch.from_numpy(where[:, 0]).to(x.device, torch.long)
        slot = torch.from_numpy(where[:, 1]).to(x.device, torch.long)
        x_e = x.index_select(0, token).to(torch.float16).to(torch.float32)
        rot_g = _run_exact_had128_f32(
            (x_e * rotations.gate_suh[expert].float()).half().float()).half()
        rot_u = _run_exact_had128_f32(
            (x_e * rotations.up_suh[expert].float()).half().float()).half()
        act = _run_exact_inter_rot_act_f16(
            _fitq_gemm(rot_g, gate[expert], tile_k), _fitq_gemm(rot_u, up[expert], tile_k),
            rotations.intermediate[expert], activation=activation, swiglu_limit=swiglu_limit)
        fc2 = _fitq_gemm(act, down[expert], tile_k)
        routes[token, slot] = _run_exact_fc2_rot_f32(fc2, rotations.down_svh[expert])
    acc = torch.zeros((m, hidden), dtype=torch.float32, device=x.device)
    for s in range(top_k):
        acc = torch.addcmul(acc, routes[:, s], topk_weights[:, s : s + 1].float())
    return acc.to(output_dtype)


GATE_TIERS, UP_TIERS, DOWN_TIERS = (0, 1, 0, 1), (1, 0, 0, 1), (0, 1, 1, 0)


def _fixture(hidden, intermediate, tile_config, activation, device, seed):
    """Four experts over t4/t6 tiers; gate, up and down of one expert may sit in different tiers."""
    bits = (4, 6)
    experts = len(GATE_TIERS)
    gate = [FitqProjection(hidden, intermediate, bits[GATE_TIERS[e]], seed + 7 * e, device) for e in range(experts)]
    up = [FitqProjection(hidden, intermediate, bits[UP_TIERS[e]], seed + 7 * e + 1, device) for e in range(experts)]
    down = [FitqProjection(intermediate, hidden, bits[DOWN_TIERS[e]], seed + 7 * e + 2, device) for e in range(experts)]
    rotations = MixedTrellisRotations(
        intermediate=torch.cat((torch.stack([p.svh for p in gate]), torch.stack([p.svh for p in up]),
                                torch.stack([p.suh for p in down])), dim=1).contiguous(),
        gate_suh=torch.stack([p.suh for p in gate]).contiguous(),
        up_suh=torch.stack([p.suh for p in up]).contiguous(),
        down_svh=torch.stack([p.svh for p in down]).contiguous(),
    )
    tiers = []
    for tier, tier_bits in enumerate(bits):
        g = [gate[e] for e in range(experts) if GATE_TIERS[e] == tier]
        u = [up[e] for e in range(experts) if UP_TIERS[e] == tier]
        d = [down[e] for e in range(experts) if DOWN_TIERS[e] == tier]
        w13 = torch.stack((torch.stack([p.trellis for p in g]), torch.stack([p.trellis for p in u]))).contiguous()
        w2 = torch.stack([p.trellis for p in d]).contiguous()
        slots = len(g)
        # Preparation only wraps the native tiles; the codebook id then becomes FITQ.
        prepared = prepare_trellis256_moe_weights(
            w13, w2, hidden_size=hidden, intermediate_size=intermediate, num_experts=slots,
            activation=activation, fc1_tile_n=tile_config[1], fc2_tile_n=tile_config[3],
            params_dtype=torch.float16, w13_layout="trellis_t256_proj", trellis_bits=tier_bits,
            codebook="mul1", gate_suh=rotations.gate_suh[:slots].contiguous(),
            up_suh=rotations.up_suh[:slots].contiguous(),
            intermediate_rotations=rotations.intermediate[:slots].contiguous(),
            down_svh=rotations.down_svh[:slots].contiguous(), tile_config=tile_config)
        tiers.append(replace(
            prepared, trellis=replace(prepared.trellis, codebook="fitq"),
            w13_global_scale=fitq_row_scale_table([p.srow for p in g] + [p.srow for p in u], device=device),
            w2_global_scale=fitq_row_scale_table([p.srow for p in d], device=device)))
    mapping, descriptor = build_projection_tiered_maps(
        GATE_TIERS, UP_TIERS, DOWN_TIERS, tier_slots=(2, 2), device=device)
    return tiers, mapping, descriptor, rotations, gate, up, down


@pytest.mark.parametrize(
    ("capacity", "block_m", "direct", "ws", "shape"),
    [
        (8, 8, False, None, (256, 256, (64, 128, 64, 128))),     # decode, M8 store
        (16, 8, True, None, (256, 256, (64, 128, 64, 128))),     # direct decode routes
        (80, 8, False, None, (512, 512, (64, 256, 64, 256))),    # 256-wide N tiles
        (256, 8, False, None, (256, 256, (64, 128, 64, 128))),   # prefill, M8 blocks
        (256, 16, False, None, (256, 256, (64, 128, 64, 128))),  # prefill, large-M store
        (512, 64, False, None, (512, 256, (64, 256, 64, 256))),  # prefill, 64-row blocks
        (256, 64, False, "static", (256, 256, (64, 128, 64, 128))),   # WS prefill
        (512, 64, False, "dynamic", (512, 512, (64, 256, 64, 256))),  # WS, dynamic claims
        (256, 32, False, "static", (512, 256, (64, 128, 64, 128))),   # WS, 32-row blocks
    ],
)
def test_fitq_mixed_trellis_bitwise_matches_oracle(capacity, block_m, direct, ws, shape):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    experts, top_k = 4, 2
    tiers, mapping, descriptor, rotations, gate, up, down = _fixture(
        hidden, intermediate, tile_config, "silu", device, seed=463_000 + capacity + block_m)
    slots = capacity * top_k if direct else max_packed_route_slots(capacity * top_k, block_m, experts)
    launch = compile_mixed_trellis(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
        max_m_blocks=slots if direct else (slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=4, tier1_bits=6, trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=direct, warp_specialized=ws is not None,
        ws_dynamic_tiles=ws == "dynamic")
    assert launch.trellis_codebook == "fitq"
    assert bool(launch.warp_specialized) == (ws is not None)
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                 gate_experts=(2, 2), up_experts=(2, 2))
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    rng = torch.Generator(device="cpu").manual_seed(463 + capacity)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)])
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    ids = ids.to(device=device, dtype=torch.int32)
    for rows in sorted({1, 3, capacity // 2 + 1, capacity}):
        buffers.output.fill_(float("nan"))
        actual = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
        torch.cuda.synchronize(device)
        expected = reference_fitq_routed_moe(
            x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
            activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=tile_config[0])
        assert_bitwise_equal(actual, expected, f"fitq m{capacity} b{block_m} rows{rows}")


def test_fitq_row_scale_table_is_the_raw_srow_planes():
    device = torch.device("cuda", torch.cuda.current_device())
    srow = torch.tensor([0.25, 1.0, 3.5, 2.0**-14], dtype=torch.float16)
    table = fitq_row_scale_table([srow, srow[:2]], device=device)
    assert table.dtype == torch.float16 and table.device == device
    assert torch.equal(table.cpu(), torch.cat([srow, srow[:2]]))
    assert fitq_row_scale_table([], device=device).numel() == 0
    with pytest.raises(ValueError, match="FP16"):
        fitq_row_scale_table([srow.float()], device=device)


_BASE = dict(size_m=64, hidden_size=512, intermediate_size=256, tier0_num_experts=2,
             tier1_num_experts=2, top_k=2, max_m_blocks=4, sms=48, max_shared_mem=101376,
             force_tile_config=(64, 128, 64, 128), tier0_bits=4, tier1_bits=6,
             trellis_codebook="fitq", moe_block_size=64)


@pytest.mark.parametrize("option", [
    {"compact_weights": True},
    {"paired_boundary": "last"},
    {"warp_specialized": False, "activations": "a8"},
    {"warp_specialized": True, "row_addresses": True},
    {"warp_specialized": True, "input_format": "e4m3_k32"},
])
def test_fitq_refuses_unsupported_mixed_variants(option):
    with pytest.raises(ValueError, match="fitq|warp-specialized"):
        compile_mixed_trellis(**{**_BASE, **option})


def test_fitq_routed_experts_are_k4_and_k6_only():
    with pytest.raises(ValueError, match="K4"):
        compile_mixed_trellis(**{**_BASE, "tier0_bits": 3, "tier1_bits": 4})


@pytest.mark.parametrize(
    ("ws_dynamic", "shape"),
    [
        (False, (256, 256, (64, 128, 64, 128))),
        (True, (512, 512, (64, 256, 64, 256))),
    ],
)
def test_fitq_mixed_trellis_ws_a8_accuracy_and_graph_replay(ws_dynamic, shape):
    """Opt-in FITQ WS A8 (mixed t4 + t6 tiers) matches Exact A16 within A8 noise floor and graph-replays."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    capacity, block_m, experts, top_k = 256, 64, 4, 2
    tiers, mapping, descriptor, rotations, gate, up, down = _fixture(
        hidden, intermediate, tile_config, "silu", device, seed=447_800 + hidden + int(ws_dynamic)
    )
    slots = max_packed_route_slots(capacity * top_k, block_m, experts)
    common = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=4, tier1_bits=6, trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=ws_dynamic,
    )
    launch_a16 = compile_mixed_trellis(**common, activations="a16")
    launch_a8 = compile_mixed_trellis(**common, activations="a8")
    binding_a16 = bind_mixed_trellis(
        tiers[0], tiers[1], mapping, descriptor, rotations, launch_a16, gate_experts=(2, 2), up_experts=(2, 2)
    )
    binding_a8 = bind_mixed_trellis(
        tiers[0], tiers[1], mapping, descriptor, rotations, launch_a8, gate_experts=(2, 2), up_experts=(2, 2)
    )
    buf_a16 = make_mixed_trellis_buffers(launch_a16, device=device, sms=int(props.multi_processor_count))
    buf_a8 = make_mixed_trellis_buffers(launch_a8, device=device, sms=int(props.multi_processor_count))

    rng = torch.Generator(device="cpu").manual_seed(4479 + hidden)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)

    for rows in (17, 130, capacity):
        buf_a16.output.fill_(float("nan"))
        buf_a8.output.fill_(float("nan"))
        ref_out = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding_a16, buf_a16).clone()
        got_out = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding_a8, buf_a8).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(got_out).all()
        ref_f = ref_out.float().cpu()
        got_f = got_out.float().cpu()
        rel_l2 = float(torch.linalg.norm(got_f - ref_f) / torch.linalg.norm(ref_f))
        cos = float(torch.nn.functional.cosine_similarity(got_f.flatten(), ref_f.flatten(), dim=0))
        scale_t = float(ref_f.std().clamp_min(1e-6))
        p = torch.softmax(ref_f / scale_t, dim=-1)
        q = torch.softmax(got_f / scale_t, dim=-1)
        kl = float((p * (torch.log(p.clamp_min(1e-12)) - torch.log(q.clamp_min(1e-12)))).sum(dim=-1).mean())
        assert rel_l2 < 2.5e-2, f"ws_a8 dyn={ws_dynamic} rows={rows}: rel_l2={rel_l2}"
        assert cos > 0.9995, f"ws_a8 dyn={ws_dynamic} rows={rows}: cos={cos}"
        assert kl < 5e-3, f"ws_a8 dyn={ws_dynamic} rows={rows}: kl={kl}"

    # Zero-allocation CUDA graph capture and replay
    expected_full = got_out.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_bound_mixed_trellis(x, weights, ids, binding_a8, buf_a8)
    buf_a8.output.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(buf_a8.output[:capacity], expected_full)



# ---------------------------------------------------------------------------
# Fused FITQ A8 schedule (packed-FP16 rotate + quantize, fused FC1 + activation,
# compact FC2 rows with a selectable precision)
# ---------------------------------------------------------------------------


class _RawFitqProjection:
    """A FITQ projection's stored tensors only (the A8 tests' oracle is the exact A16 kernel)."""

    def __init__(self, k: int, n: int, bits: int, seed: int, device: torch.device):
        rng = np.random.default_rng(seed)
        raw = rng.integers(-32768, 32768, size=(k // 16, n // 16, 16 * bits), dtype=np.int16)
        self.trellis = torch.from_numpy(raw).to(device)
        self.suh = torch.from_numpy(rng.choice([-1.0, 1.0], k).astype(np.float16)).to(device)
        self.svh = torch.from_numpy(rng.choice([-1.0, 1.0], n).astype(np.float16)).to(device)
        self.srow = torch.from_numpy(rng.uniform(0.25, 4.0, n).astype(np.float16)).to(device)


def _a8_fixture(hidden, intermediate, tile_config, device, seed):
    bits = (4, 6)
    experts = len(GATE_TIERS)
    gate = [_RawFitqProjection(hidden, intermediate, bits[GATE_TIERS[e]], seed + 7 * e, device) for e in range(experts)]
    up = [_RawFitqProjection(hidden, intermediate, bits[UP_TIERS[e]], seed + 7 * e + 1, device) for e in range(experts)]
    down = [_RawFitqProjection(intermediate, hidden, bits[DOWN_TIERS[e]], seed + 7 * e + 2, device) for e in range(experts)]
    rotations = MixedTrellisRotations(
        intermediate=torch.cat((torch.stack([p.svh for p in gate]), torch.stack([p.svh for p in up]),
                                torch.stack([p.suh for p in down])), dim=1).contiguous(),
        gate_suh=torch.stack([p.suh for p in gate]).contiguous(),
        up_suh=torch.stack([p.suh for p in up]).contiguous(),
        down_svh=torch.stack([p.svh for p in down]).contiguous(),
    )
    tiers = []
    for tier, tier_bits in enumerate(bits):
        g = [gate[e] for e in range(experts) if GATE_TIERS[e] == tier]
        u = [up[e] for e in range(experts) if UP_TIERS[e] == tier]
        d = [down[e] for e in range(experts) if DOWN_TIERS[e] == tier]
        w13 = torch.stack((torch.stack([p.trellis for p in g]), torch.stack([p.trellis for p in u]))).contiguous()
        w2 = torch.stack([p.trellis for p in d]).contiguous()
        prepared = prepare_trellis256_moe_weights(
            w13, w2, hidden_size=hidden, intermediate_size=intermediate, num_experts=len(g),
            activation="silu", fc1_tile_n=tile_config[1], fc2_tile_n=tile_config[3],
            params_dtype=torch.float16, w13_layout="trellis_t256_proj", trellis_bits=tier_bits,
            codebook="mul1", gate_suh=rotations.gate_suh[:len(g)].contiguous(),
            up_suh=rotations.up_suh[:len(g)].contiguous(),
            intermediate_rotations=rotations.intermediate[:len(g)].contiguous(),
            down_svh=rotations.down_svh[:len(g)].contiguous(), tile_config=tile_config)
        tiers.append(replace(
            prepared, trellis=replace(prepared.trellis, codebook="fitq"),
            w13_global_scale=fitq_row_scale_table([p.srow for p in g] + [p.srow for p in u], device=device),
            w2_global_scale=fitq_row_scale_table([p.srow for p in d], device=device)))
    mapping, descriptor = build_projection_tiered_maps(
        GATE_TIERS, UP_TIERS, DOWN_TIERS, tier_slots=(2, 2), device=device)
    return tiers, mapping, descriptor, rotations


def _a8_arm(tiers, mapping, descriptor, rotations, common, device, sms, **kw):
    launch = compile_mixed_trellis(**common, **kw)
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], mapping, descriptor, rotations, launch, gate_experts=(2, 2), up_experts=(2, 2))
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import warmup_mixed_trellis_route_pack
    warmup_mixed_trellis_route_pack(launch, buffers, expert_map=mapping)
    return launch, binding, buffers


def _a8_error(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    g, r = got.double().cpu(), ref.double().cpu()
    rel = float(torch.linalg.norm(g - r) / torch.linalg.norm(r).clamp_min(1e-30))
    cos = float(torch.nn.functional.cosine_similarity(g.flatten(), r.flatten(), dim=0))
    return rel, cos


def _a8_common(capacity, hidden, intermediate, tile_config, block_m, top_k, props, ws_dynamic):
    slots = max_packed_route_slots(capacity * top_k, block_m, len(GATE_TIERS))
    return dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=len(GATE_TIERS), top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=4, tier1_bits=6, trellis_codebook="fitq",
        moe_block_size=block_m, activation="silu", swiglu_limit=10.0,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=ws_dynamic,
    )


def test_fitq_a8_options_are_fitq_ws_a8_only():
    for option in ({"a8_schedule": "fused"}, {"a8_fc2_bits": 9}, {"a8_fc2_group": 16}, {"a8_gate_bits": 10},
                   {"a8_srow_exact": True}, {"a8_rot_f16": True}, {"a8_wide_scales": True},
                   {"a8_fc2_srow_exact": True}):
        with pytest.raises(ValueError, match="require warp-specialized FITQ"):
            compile_mixed_trellis(**{**_BASE, "warp_specialized": True, **option})
    with pytest.raises(ValueError, match="unsupported a8_schedule"):
        compile_mixed_trellis(**{**_BASE, "warp_specialized": True, "activations": "a8", "a8_schedule": "fast"})


_A8_LEADER_R1 = {"a8_fc2_bits": 8, "a8_fc2_group": 32, "a8_srow_exact": False, "a8_gate_bits": 8, "a8_rot_f16": False,
                 "a8_wide_scales": False}


@pytest.mark.parametrize(
    ("prerotate", "ws_dynamic", "block_m", "top_k", "shape", "options", "slack"),
    [
        (False, False, 64, 2, (256, 256, (64, 128, 64, 128)), {}, 1.15),
        (True, False, 64, 2, (256, 256, (64, 128, 64, 128)), {}, 1.15),
        (False, True, 64, 8, (512, 512, (64, 256, 64, 256)), {}, 1.15),
        (True, True, 64, 8, (512, 512, (64, 256, 64, 256)), {}, 1.15),
        (False, True, 32, 4, (512, 256, (64, 128, 64, 128)), {}, 1.15),
        (True, True, 32, 4, (512, 256, (64, 128, 64, 128)), {}, 1.15),
        (False, True, 16, 8, (512, 384, (64, 128, 64, 128)), {}, 1.15),
        (False, True, 64, 8, (512, 512, (64, 256, 64, 256)), {"a8_fc2_bits": 10, "a8_fc2_group": 8}, 1.1),
        (True, True, 64, 8, (512, 512, (64, 256, 64, 256)), {"a8_fc2_bits": 10, "a8_fc2_group": 16}, 1.1),
        (False, True, 64, 8, (512, 512, (64, 256, 64, 256)), {"a8_fc2_bits": 8}, 1.3),
        (True, True, 64, 8, (512, 512, (64, 256, 64, 256)), {"a8_fc2_bits": 8}, 1.3),
        (False, True, 64, 8, (512, 512, (64, 256, 64, 256)), {"a8_fc2_bits": 8, "a8_fc2_group": 16, "a8_fc2_srow_exact": True}, 1.25),
        (True, False, 64, 2, (256, 256, (64, 128, 64, 128)), {"a8_fc2_bits": 8, "a8_fc2_group": 8, "a8_fc2_srow_exact": True}, 1.25),
        (False, True, 32, 4, (512, 256, (64, 128, 64, 128)), {"a8_fc2_bits": 9, "a8_fc2_group": 16, "a8_fc2_srow_exact": True}, 1.15),
        (True, True, 64, 8, (512, 512, (64, 256, 64, 256)), {"a8_fc2_bits": 10, "a8_fc2_srow_exact": True}, 1.1),
        (False, True, 16, 8, (512, 384, (64, 128, 64, 128)), {"a8_fc2_srow_exact": True}, 1.15),
        (False, True, 64, 8, (512, 512, (64, 256, 64, 256)), {"a8_gate_bits": 8}, 1.35),
        (False, True, 64, 8, (512, 512, (64, 256, 64, 256)), {"a8_rot_f16": False}, 1.15),
        (True, True, 64, 8, (512, 512, (64, 256, 64, 256)), {"a8_rot_f16": False}, 1.15),
        (False, True, 64, 8, (512, 512, (64, 256, 64, 256)), _A8_LEADER_R1, 1.6),
        (True, True, 64, 8, (512, 512, (64, 256, 64, 256)), _A8_LEADER_R1, 1.6),
    ],
)
def test_fitq_ws_a8_fused_accuracy_frozen_graph_replay(prerotate, ws_dynamic, block_m, top_k, shape, options, slack):
    """The fused A8 schedule (in-tile and hoisted packed-FP16 rotate + quantize, 10-bit staged
    gate, compact FC2 rows at 8/9/10 bits, optionally quantized ahead of the row scale) tracks exact A16 within
    ``slack`` of the 52f7efb5 schedule's error over mixed t4/t6 tiers, uniform and one-hot-expert
    routing, non-unit row scales and input magnitudes from 5e-5 to 10; multiple live (T, R) counts
    capture and replay bit-identically under frozen kernel resolution without allocating."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, intermediate, tile_config = shape
    capacity, experts = 256, len(GATE_TIERS)
    fixture = _a8_fixture(hidden, intermediate, tile_config, device, seed=490_100 + hidden + block_m)
    common = _a8_common(capacity, hidden, intermediate, tile_config, block_m, top_k, props, ws_dynamic)
    _, b_a16, buf_a16 = _a8_arm(*fixture, common, device, sms, activations="a16")
    _, b_old, buf_old = _a8_arm(*fixture, common, device, sms, activations="a8", a8_schedule="retrofit")
    launch, b_new, buf_new = _a8_arm(
        *fixture, common, device, sms, activations="a8", ws_prerotate=prerotate, **options)
    assert launch.activations == "a8"

    rng = torch.Generator(device="cpu").manual_seed(4900 + hidden + top_k)
    x_unit = torch.randn((capacity, hidden), generator=rng)
    perms = torch.stack([torch.randperm(experts, generator=rng)[: min(top_k, experts)] for _ in range(capacity)])
    ids = torch.full((capacity, top_k), -1, dtype=torch.int32)
    ids[:, : perms.shape[1]] = perms.to(torch.int32)
    hot = ids.clone()
    hot[:, 0] = 1
    hot[:, 1:] = -1
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)

    def run(binding, buffers, x, w, i):
        buffers.output.fill_(float("nan"))
        return run_bound_mixed_trellis(x, w, i, binding, buffers).clone()

    live_counts = (1, 17, 130, capacity)
    with kernel_resolution_guard("fitq a8 fused: every live count reuses the compiled programs"):
        # At magnitude 10 the pre-activations sit on the SwiGLU clamp, where either schedule's
        # int8 error is several times larger; at 5e-5 the inputs are FP16 subnormals after the
        # packed rotation's 2^-3 prescale, which costs it a few percent. One row is a small sample.
        for magnitude, bound, extra in ((0.05, 2.5e-2, 0.0), (1e-3, 2.5e-2, 0.0), (5e-5, 3e-2, 0.2), (10.0, 0.12, 0.2)):
            x = (x_unit * magnitude).to(device=device, dtype=torch.bfloat16)
            for route_ids in (ids.to(device), hot.to(device)):
                for rows in live_counts:
                    args = (x[:rows], weights[:rows], route_ids[:rows])
                    ref = run(b_a16, buf_a16, *args)
                    old = run(b_old, buf_old, *args)
                    new = run(b_new, buf_new, *args)
                    torch.cuda.synchronize(device)
                    assert torch.isfinite(new).all() and float(new.float().abs().max()) > 0.0
                    rel_new, cos_new = _a8_error(new, ref)
                    rel_old, _ = _a8_error(old, ref)
                    label = f"pre={prerotate} {options} mag={magnitude} rows={rows}: new={rel_new:.4f} old={rel_old:.4f}"
                    assert rel_new < bound and cos_new > 1.0 - bound * bound, label
                    assert rel_new < (slack + extra + (0.25 if rows == 1 else 0.0)) * rel_old + 1e-3, label

        x = (x_unit * 0.05).to(device=device, dtype=torch.bfloat16)
        route_ids = ids.to(device)
        for rows in live_counts:
            args = (x[:rows], weights[:rows], route_ids[:rows])
            expected = run(b_new, buf_new, *args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_mixed_trellis(*args, b_new, buf_new)
            torch.cuda.synchronize(device)
            buf_new.output.fill_(float("nan"))
            allocated, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            assert torch.cuda.memory_reserved(device) == reserved
            assert torch.equal(buf_new.output[:rows], expected), f"graph replay rows={rows}"
            del graph


@pytest.mark.parametrize("prerotate", [False, True])
def test_fitq_ws_a8_fused_rows_past_2gib(prerotate):
    """Live routes whose hoisted int8 FC1 rows and compact FC2 rows (data, block scales, residual
    plane and row-scale address) sit past the 2^31-byte line of their buffers (route * 8192 B >
    2^31 from route 262144): every row offset is 64-bit."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    free, _total = torch.cuda.mem_get_info(device)
    if free < 24 << 30:
        pytest.skip("needs 24 GiB of free device memory")
    sms = int(props.multi_processor_count)
    hidden, intermediate, tile_config, block_m, top_k = 4096, 256, (64, 256, 64, 256), 64, 8
    capacity = 40_000
    assert capacity * top_k * 2 * hidden > 2**31 + 2**28
    fixture = _a8_fixture(hidden, intermediate, tile_config, device, seed=490_231)
    common = _a8_common(capacity, hidden, intermediate, tile_config, block_m, top_k, props, True)
    _, b_a16, buf_a16 = _a8_arm(*fixture, common, device, sms, activations="a16")
    ref_buf = buf_a16.output
    rng = torch.Generator(device="cpu").manual_seed(490_2311)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.full((capacity, top_k), -1, dtype=torch.int32)
    ids[:, :4] = torch.stack([torch.randperm(4, generator=rng) for _ in range(capacity)]).to(torch.int32)
    ids = ids.to(device)
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    ref_buf.fill_(float("nan"))
    ref = run_bound_mixed_trellis(x, weights, ids, b_a16, buf_a16).clone()
    del b_a16, buf_a16, ref_buf
    torch.cuda.empty_cache()
    _, b_new, buf_new = _a8_arm(*fixture, common, device, sms, activations="a8", ws_prerotate=prerotate)
    assert buf_new.fc2.numel() * buf_new.fc2.element_size() > 2**31
    buf_new.output.fill_(float("nan"))
    new = run_bound_mixed_trellis(x, weights, ids, b_new, buf_new)
    torch.cuda.synchronize(device)
    assert torch.isfinite(new).all()
    first_high_token = 2**31 // (2 * hidden * top_k) + 1
    for lo, hi in ((0, 4096), (first_high_token, capacity), (capacity - 4096, capacity)):
        rel, cos = _a8_error(new[lo:hi], ref[lo:hi])
        assert rel < 2.5e-2 and cos > 0.9995, f"tokens {lo}:{hi} rel_l2={rel} cos={cos}"


def test_fitq_a8_direct_reduction_is_invariant_to_slot_order():
    """Integer FC2 reductions must also agree across different packed rows and CTA claims."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, inter, capacity, top_k = 1024, 512, 64, 4
    tile = (64, 128, 64, 128)
    fixture = _a8_fixture(hidden, inter, tile, device, seed=490_303)
    common = _a8_common(capacity, hidden, inter, tile, 64, top_k, props, True)
    sms = int(props.multi_processor_count)
    _, exact, exact_buffers = _a8_arm(*fixture, common, device, sms, activations="a16")
    _, direct, buffers = _a8_arm(
        *fixture, common, device, sms, activations="a8", a8_schedule="direct")
    rng = torch.Generator().manual_seed(490_304)
    input_rows = torch.randn((capacity, hidden), generator=rng)
    ids = torch.stack([torch.randperm(4, generator=rng) for _ in range(capacity)]).to(device, torch.int32)
    ids[::4, 3] = -1
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=1).to(device)

    with kernel_resolution_guard("direct FITQ FC2"):
        for mag in (5e-5, 0.05, 0.25):
            x = (input_rows * mag).to(device, torch.bfloat16)
            ref = run_bound_mixed_trellis(x, weights, ids, exact, exact_buffers).clone()
            expected = run_bound_mixed_trellis(x, weights, ids, direct, buffers).clone()
            rel, cos = _a8_error(expected, ref)
            assert rel <= 0.0125 and cos >= 0.99992, (mag, rel, cos)
            ids_reversed = ids.flip(1)
            weights_reversed = weights.flip(1)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_mixed_trellis(x, weights_reversed, ids_reversed, direct, buffers)
            for _ in range(5):
                buffers.output.fill_(float("nan"))
                before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize(device)
                assert before == torch.cuda.memory_stats(device)["allocation.all.allocated"]
                assert torch.equal(buffers.output, expected)
