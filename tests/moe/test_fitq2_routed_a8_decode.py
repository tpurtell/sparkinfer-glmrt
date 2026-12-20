"""Routed INT8 FITQ 2.0 decode (#1052, shared with #1057 part B) on the GPU, bitwise.

The oracle is the A16 routed oracle (``test_fitq_routed_experts.reference_fitq_routed_moe``: exact GPU rotation,
activation and output-rotation helpers, FP32 top-k combine) with its two GEMMs replaced by the bit-exact CPU
INT8 GEMM ``tests/_reference/fitq2_routed_a8_decode.py`` over the CPU-decoded fragments (``fitq2_lowbit`` /
``fitq2_trellis``). Fixed case set: the 8 low duel pairs, one fq2 + fq3 pair, uniform fq4; decode row counts at
capacity 8 (rows 1, 2, 5, 8) and 64 (rows 1, 2, 8, 33, 64); CUDA graph replay under frozen kernel resolution.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.fitq2_routed_a8_decode import a8r_route_override
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    bind_mixed_trellis,
    compile_mixed_trellis,
    fitq_q_default_unit,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from tests._reference import fitq2_routed_a8_decode as a8ref
from tests.moe import test_fitq_q_routed_experts as q
from tests.moe import test_fitq_routed_experts as base
from tests.moe import test_nemochonk_ungated_fitq as ungated_fix
from tests.moe.test_mul1_routed_experts import (
    _run_exact_fc2_rot_f32,
    _run_exact_had128_f32,
    _run_exact_inter_rot_act_f16,
    _sm12x_available,
    assert_bitwise_equal,
)

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

CASES = [(20050, 2020), (20075, 2030), (20100, 10325), (20125, 2030), (20150, 2020), (20175, 2020),
         (20175, 10325), (20150, 4), (2020, 2030), (4, 4), (20150, 1046), (1046, 20075),
         (20075, 20075), (20150, 20150), (20050, 20100), (20075, 20125), (20100, 20150), (20125, 20175)]
IDS = ["fq0p5+fq2", "fq0p75+fq3", "fq1+fq2p5", "fq1p25+fq3", "fq1p5+fq2", "fq1p75+fq2", "fq1p75+fq2p5",
       "fq1p5+fq4", "fq2+fq3", "fq4", "fq1p5+fq6", "fq6+fq0p75", "fq0p75-same", "fq1p5-same",
       "fq0p5+fq1", "fq0p75+fq1p25", "fq1+fq1p5", "fq1p25+fq1p75"]
QWEN = (2048, 512, (64, 256, 64, 256))
DECODE = [(8, (256, 256, (64, 128, 64, 128)), [1, 2, 5, 8]), (64, QWEN, [1, 2, 8, 33, 64])]


def _units(bits):
    return tuple(None if b in (4, 1046) else fitq_q_default_unit(base.CODES[b]) for b in bits)


def _a8_gemm(a16: torch.Tensor, proj) -> torch.Tensor:
    return torch.from_numpy(a8ref.gemm(a16, proj.fragments, proj.scale)).to(a16.device)


def reference_a8_routed_moe(x, topk_ids, topk_weights, gate, up, down, rotations,
                            *, activation: str = "silu", swiglu_limit: float | None = None):
    """``base.reference_fitq_routed_moe`` (gated or ungated, BF16 output) with the INT8 GEMM."""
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
    return acc.to(torch.bfloat16)


def _setup(capacity, shape, bits, seed_salt, *, live_rows: bool = False,
           activation: str = "silu", swiglu_limit: float | None = None, assign=None):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    experts, top_k = 4, 2
    is_gated = activation not in ("relu2", CLAMPED_RELU2)
    units = _units(bits)
    if is_gated:
        if assign is None:
            assign = base.UNIFORM_TIERS if bits[0] == bits[1] else None
        tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
            hidden, intermediate, tile_config, activation, device, seed=1_052_800 + capacity + seed_salt, bits=bits,
            assign=assign)
        tier_slots = (counts[0][0], counts[1][0])
        gate_counts = (counts[0][1], counts[1][1])
        up_counts = (counts[0][2], counts[1][2])
        tier_assign = assign or (base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS)
    else:
        up_tiers = tuple(i % 2 for i in range(experts)) if bits[0] != bits[1] else (0,) * experts
        down_tiers = tuple((i + 1) % 2 for i in range(experts)) if bits[0] != bits[1] else (0,) * experts
        tiers, mapping, descriptor, rotations, up, down, tier_slots, up_counts = ungated_fix._make_ungated_fitq_fixture(
            hidden, intermediate, bits, device, seed=1_052_800 + capacity + seed_salt,
            num_experts=experts, up_tiers=up_tiers, down_tiers=down_tiers,
        )
        gate = None
        gate_counts = None
        tier_assign = (None, up_tiers, down_tiers)
    slots = max_packed_route_slots(capacity * top_k, 8, experts)
    launch = compile_mixed_trellis(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=tier_slots[0], tier1_num_experts=tier_slots[1], route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + 7) // 8, sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile_config,
        tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=8,
        activation=activation, swiglu_limit=swiglu_limit,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", direct_topk_routes=False,
        activations="a8", a8_decode=True, live_rows=live_rows)
    assert launch.fitq_a8_decode and launch.activations == "a8"
    for projections, tier_ids in zip((gate, up, down), tier_assign):
        if projections is None:
            continue
        for proj, tier in zip(projections, tier_ids):
            if units[tier] is not None:
                proj.scale = q._scale(proj, bits[tier], units[tier])
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], mapping, descriptor, rotations, launch,
        gate_experts=gate_counts,
        up_experts=up_counts,
        fitq_units=units if any(u is not None for u in units) else None,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    rng = torch.Generator(device="cpu").manual_seed(1052 + capacity + seed_salt)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)])
    ids = ids.to(device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    return launch, binding, buffers, (x, ids, weights), (gate, up, down, rotations)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().flatten(), b.float().flatten()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


def _poison(buffers):
    """0xff bytes in every scratch the INT8 decode reads (NaN FP16/FP32 words, -1 INT8): a read of a row this
    launch did not write turns a stored output into NaN or a wrong value."""
    for name in ("rotation_gate", "rotation_up", "fc1", "activated"):
        getattr(buffers, name).view(torch.uint8).fill_(0xFF)


def _check_rows(capacity, shape, bits, rows_list, *, seed_salt, invalid=(), poison=False):
    """Run every live row count of one compiled program under frozen kernel resolution and compare bitwise with
    the oracle. ``invalid`` lists ``(token, slot)`` routes set to -1 (vLLM's padded / unmapped route)."""
    launch, binding, buffers, (x, ids, weights), (gate, up, down, rotations) = _setup(capacity, shape, bits,
                                                                                      seed_salt)
    for token, slot in invalid:
        ids[token, slot] = -1
    # Warm the route packer at every live count, then freeze: all live counts reuse the one compiled program.
    for rows in rows_list:
        run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers)
    actuals = {}
    with kernel_resolution_guard("routed INT8 decode: live rows reuse one compiled program"):
        for rows in rows_list:
            if poison:
                _poison(buffers)
            buffers.output.fill_(float("nan"))
            actuals[rows] = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
        torch.cuda.synchronize()
    for rows, actual in actuals.items():
        expected = reference_a8_routed_moe(x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations)
        label = f"a8 decode {bits} H{shape[0]} I{shape[1]} m{capacity} rows{rows} invalid={invalid}"
        assert torch.isfinite(actual).all(), label
        assert_bitwise_equal(actual, expected, label)
        assert torch.equal(actual[0], actuals[rows_list[0]][0]), f"{label}: row 0 differs across row counts"
    return actuals[rows_list[-1]], (x, ids, weights), (gate, up, down, rotations)


@pytest.mark.parametrize("bits", CASES, ids=IDS)
@pytest.mark.parametrize(("capacity", "shape", "rows_list"), DECODE, ids=["m8", "m64"])
def test_a8_decode_bitwise(capacity, shape, rows_list, bits):
    actual, (x, ids, weights), (gate, up, down, rotations) = _check_rows(capacity, shape, bits, rows_list,
                                                                        seed_salt=3)
    rows = rows_list[-1]
    # Sanity of the INT8 contract against the exact A16 oracle (not a bitwise gate).
    a16 = base.reference_fitq_routed_moe(
        x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations, activation="silu", swiglu_limit=None,
        output_dtype=torch.bfloat16, tile_k=shape[2][0])
    assert _cos(actual, a16) > 0.999, f"a8 decode {bits}: cos vs A16 {_cos(actual, a16)}"


@pytest.mark.parametrize("bits", [(20175, 2020), (20150, 4), (4, 4)], ids=["fq1p75+fq2", "fq1p5+fq4", "fq4"])
def test_a8_decode_invalid_route0_partial_blocks_poisoned(bits):
    """Route 0 (and another route) invalid while later routes fill partial expert blocks; all scratch poisoned
    before each run. The block's padding rows take the first valid route of the block (never route 0, which no
    quantiser writes here); stored outputs stay bitwise. A padding row's own output is never stored, so a stale
    padding read is visible to ``compute-sanitizer --tool initcheck`` rather than to this comparison; any read of a
    wrong row for a stored output shows here as NaN or a mismatch."""
    _check_rows(8, (256, 256, (64, 128, 64, 128)), bits, [1, 2, 5, 8], seed_salt=5, invalid=((0, 0), (3, 1)),
                poison=True)


@pytest.mark.parametrize("bits", [(20175, 2020), (4, 4)], ids=["fq1p75+fq2", "fq4"])
def test_a8_decode_hidden_equals_intermediate(bits):
    """H == I (128): each GEMM tiles its own N16 count (SM121 picks FC2 nt=8 over its 8 tiles at 48 rows)."""
    _check_rows(48, (128, 128, (64, 128, 64, 128)), bits, [1, 2, 8, 25, 48], seed_salt=7, poison=True)


@pytest.mark.parametrize("bits", [(20175, 2020), (4, 4)], ids=["fq1p75+fq2", "fq4"])
def test_a8_decode_graph_replay(bits):
    """Capture at 33 live rows of capacity 64, mutate the inputs in place, replay: bitwise equal to eager and to
    the oracle, no allocation, no recompilation."""
    launch, binding, buffers, (x, ids, weights), (gate, up, down, rotations) = _setup(64, QWEN, bits, 11)
    rows = 33
    xs, ws, ids_s = x[:rows].clone(), weights[:rows].clone(), ids[:rows].clone()
    run_bound_mixed_trellis(xs, ws, ids_s, binding, buffers)
    torch.cuda.synchronize()
    with kernel_resolution_guard("routed INT8 decode graph replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_bound_mixed_trellis(xs, ws, ids_s, binding, buffers)
        gen = torch.Generator(device="cpu").manual_seed(77)
        xs.copy_((torch.randn(xs.shape, generator=gen) * 0.05).to(xs.dtype))
        ids_s.copy_(torch.stack([torch.randperm(4, generator=gen)[:2] for _ in range(rows)]).to(ids_s.dtype))
        buffers.output.fill_(float("nan"))
        before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
        replayed = buffers.output[:rows].clone()
        eager = run_bound_mixed_trellis(xs, ws, ids_s, binding, buffers).clone()
        torch.cuda.synchronize()
    assert torch.equal(replayed, eager)
    assert_bitwise_equal(replayed, reference_a8_routed_moe(xs, ids_s, ws, gate, up, down, rotations),
                         f"a8 decode replay {bits}")


@pytest.mark.parametrize("bits", [(20050, 2020), (20175, 2020), (2020, 2030), (4, 4)],
                         ids=["fq0p5+fq2", "fq1p75+fq2", "fq2+fq3", "fq4"])
def test_a8_decode_live_rows_graph_replay(bits):
    """Capacity-64 CUDA graph with ``live_rows=True`` replays across live counts 1..64 with zero allocation,
    zero recompilation, bitwise match to CPU oracle and single-row output, and untouched tail."""
    launch, binding, buffers, (x, ids, weights), (gate, up, down, rotations) = _setup(
        64, QWEN, bits, 19, live_rows=True)
    live_rows = torch.tensor([1], dtype=torch.int32, device=x.device)
    run_bound_mixed_trellis(x, weights, ids, binding, buffers, live_rows_ptr=live_rows)
    torch.cuda.synchronize()
    with kernel_resolution_guard("routed INT8 decode live_rows graph replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_bound_mixed_trellis(x, weights, ids, binding, buffers, live_rows_ptr=live_rows)
        first_row = None
        for rows in (1, 2, 5, 8, 17, 33, 64):
            _poison(buffers)
            buffers.output.fill_(float("nan"))
            live_rows.fill_(rows)
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            got = buffers.output[:rows].clone()
            expected = reference_a8_routed_moe(x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations)
            assert_bitwise_equal(got, expected, f"live_rows {bits} rows={rows}")
            if first_row is None:
                first_row = got[0].clone()
            else:
                assert torch.equal(got[0], first_row), f"live_rows {bits} rows={rows}: row 0 drifted"
            if rows < 64:
                assert torch.isnan(buffers.output[rows:]).all(), f"live_rows {bits} rows={rows}: tail clobbered"


@pytest.mark.parametrize(
    "routes",
    [
        ((64, (2, 0), (2, 0)),),
        ((64, (4, 0), (4, 0)),),
        ((64, (8, 0), (8, 0)),),
        ((64, (1, 4), (1, 4)),),
        ((64, (2, 2), (2, 2)),),
        ((64, (4, 1), (4, 1)),),
    ],
    ids=["coop-n32", "coop-n64", "coop-n128", "split-1x4", "split-2x2", "split-4x1"],
)
def test_a8_decode_route_modes_bitwise_identical(routes):
    """Every cooperative (b_sub=0) and split-K (b_sub>=1) route produces bit-identical outputs."""
    bits = (20075, 2030)  # fq0p75 (W=6, odd half-quad) + fq3 (W=24)
    with a8r_route_override(routes):
        _check_rows(16, QWEN, bits, [1, 4, 8, 16], seed_salt=23, poison=True)


@pytest.mark.parametrize("activation,swiglu_limit", [(CLAMPED_RELU2, 16.0), (CLAMPED_RELU2, 8.0), ("relu2", None)])
@pytest.mark.parametrize("bits", [(20050, 2020), (10325, 10235), (2020, 2030)],
                         ids=["fq0p5+fq2", "fq2p5+fq3p5", "fq2+fq3"])
def test_a8_decode_ungated_bitwise(activation, swiglu_limit, bits):
    """Ungated NemoChonk clamped_relu2 / relu2 matches the exact CPU INT8 GEMM reference bit for bit."""
    shape = (256, 256, (64, 128, 64, 128))
    _, binding, buffers, (x, ids, weights), (gate, up, down, rotations) = _setup(
        32, shape, bits, 31, activation=activation, swiglu_limit=swiglu_limit)
    for rows in (1, 8, 32):
        _poison(buffers)
        buffers.output.fill_(float("nan"))
        got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
        torch.cuda.synchronize()
        expected = reference_a8_routed_moe(
            x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
            activation=activation, swiglu_limit=swiglu_limit)
        assert_bitwise_equal(got, expected, f"ungated {activation} lim={swiglu_limit} {bits} rows={rows}")


@pytest.mark.parametrize("empty_tier", [0, 1])
def test_a8_decode_empty_tier_bitwise(empty_tier):
    """Mixed pair with one tier empty (all experts assigned to the other tier) stays bitwise."""
    assign = ([1 - empty_tier] * 4,) * 3
    _, binding, buffers, (x, ids, weights), (gate, up, down, rotations) = _setup(
        16, (256, 256, (64, 128, 64, 128)), (20050, 2030), 41 + empty_tier, assign=assign)
    for rows in (1, 5, 16):
        _poison(buffers)
        got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
        torch.cuda.synchronize()
        expected = reference_a8_routed_moe(x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations)
        assert_bitwise_equal(got, expected, f"empty_tier={empty_tier} rows={rows}")
