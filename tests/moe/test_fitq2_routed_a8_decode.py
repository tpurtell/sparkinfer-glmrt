"""Routed INT8 FITQ 2.0 decode (#1052, shared with #1057 part B) on the GPU, bitwise.

The oracle is the A16 routed oracle (``test_fitq_routed_experts.reference_fitq_routed_moe``: exact GPU rotation,
activation and output-rotation helpers, FP32 top-k combine) with its two GEMMs replaced by the bit-exact CPU
INT8 GEMM ``tests/_reference/fitq2_routed_a8_decode.py`` over the CPU-decoded fragments (``fitq2_lowbit`` /
``fitq2_trellis``). Fixed case set: the 8 low duel pairs, one fq2 + fq3 pair, uniform fq4; decode row counts at
capacity 8 (rows 1, 2, 5, 8) and 64 (rows 1, 2, 8, 33, 64); CUDA graph replay under frozen kernel resolution.
"""
from __future__ import annotations

from dataclasses import is_dataclass, replace
from types import SimpleNamespace

import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import from_dlpack
import numpy as np
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
    FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
    FITQ2_ROUTED_LAYOUT_N64_MAJOR,
    FITQ2_TILE_ORDER_INPUT_MAJOR,
    FITQ2_TILE_ORDER_N64_MAJOR,
    restage_fitq2_expert_n64_major,
)
from b12x.moe._shared.kernels.w4a16.fitq2_routed_a8_decode import (
    A8R_COOP_BSUB,
    a8r_route_override,
    a8r_routes,
)
from b12x.moe._shared.trellis_codebooks import trellis_tile_u32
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
GLMF = (4096, 2048, (64, 256, 64, 256))
GRAPH_CAPACITIES = (1, 4, 8, 16, 24, 32, 64)
DECODE = [(8, (256, 256, (64, 128, 64, 128)), [1, 2, 5, 8]), (64, QWEN, [1, 2, 8, 33, 64])]


def _units(bits):
    return tuple(None if b in (4, 1046) else fitq_q_default_unit(base.CODES[b]) for b in bits)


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


def _setup_fixture(shape, bits, seed, *, activation: str = "silu", assign=None):
    device = torch.device("cuda", torch.cuda.current_device())
    hidden, intermediate, tile_config = shape
    experts, top_k = 4, 2
    is_gated = activation not in ("relu2", CLAMPED_RELU2)
    units = _units(bits)
    if is_gated:
        if assign is None:
            assign = base.UNIFORM_TIERS if bits[0] == bits[1] else None
        tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
            hidden, intermediate, tile_config, activation, device, seed=seed, bits=bits,
            assign=assign)
        tier_slots = (counts[0][0], counts[1][0])
        gate_counts = (counts[0][1], counts[1][1])
        up_counts = (counts[0][2], counts[1][2])
        tier_assign = assign or (base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS)
    else:
        up_tiers = tuple(i % 2 for i in range(experts)) if bits[0] != bits[1] else (0,) * experts
        down_tiers = tuple((i + 1) % 2 for i in range(experts)) if bits[0] != bits[1] else (0,) * experts
        tiers, mapping, descriptor, rotations, up, down, tier_slots, up_counts = ungated_fix._make_ungated_fitq_fixture(
            hidden, intermediate, bits, device, seed=seed,
            num_experts=experts, up_tiers=up_tiers, down_tiers=down_tiers,
        )
        gate = None
        gate_counts = None
        tier_assign = (None, up_tiers, down_tiers)
    for projections, tier_ids in zip((gate, up, down), tier_assign):
        if projections is None:
            continue
        for proj, tier in zip(projections, tier_ids):
            if units[tier] is not None:
                proj.scale = q._scale(proj, bits[tier], units[tier])
    return (device, experts, top_k, tiers, mapping, descriptor, rotations,
            tier_slots, gate_counts, up_counts, units, (gate, up, down, rotations))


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


def _compile_for_capacity(fixture, capacity, shape, bits, *, live_rows: bool = False,
                          activation: str = "silu", swiglu_limit: float | None = None,
                          tile_order: str = FITQ2_ROUTED_LAYOUT_INPUT_MAJOR):
    (device, experts, top_k, tiers, mapping, descriptor, rotations,
     tier_slots, gate_counts, up_counts, units, _) = fixture
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    slots = max_packed_route_slots(capacity * top_k, 8, experts)
    launch = compile_mixed_trellis(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=tier_slots[0], tier1_num_experts=tier_slots[1], route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + 7) // 8, sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile_config,
        tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=8,
        activation=activation, swiglu_limit=swiglu_limit,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", direct_topk_routes=False,
        activations="a8", a8_decode=True, live_rows=live_rows, tile_order=tile_order)
    assert launch.fitq_a8_decode and launch.activations == "a8"
    is_n64 = "n64" in tile_order.lower()
    assert launch.tile_order == (FITQ2_TILE_ORDER_N64_MAJOR if is_n64 else FITQ2_TILE_ORDER_INPUT_MAJOR)
    assert launch.fitq2_routed_layout == (
        FITQ2_ROUTED_LAYOUT_N64_MAJOR if is_n64 else FITQ2_ROUTED_LAYOUT_INPUT_MAJOR
    )
    bound_tiers = (
        (_restage_tier_n64(tiers[0], hidden, intermediate, bits[0]),
         _restage_tier_n64(tiers[1], hidden, intermediate, bits[1]))
        if is_n64
        else tiers
    )
    binding = bind_mixed_trellis(
        bound_tiers[0], bound_tiers[1], mapping, descriptor, rotations, launch,
        gate_experts=gate_counts,
        up_experts=up_counts,
        fitq_units=units if any(u is not None for u in units) else None,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    return launch, binding, buffers


def _setup(capacity, shape, bits, seed_salt, *, live_rows: bool = False,
           activation: str = "silu", swiglu_limit: float | None = None, assign=None):
    fixture = _setup_fixture(shape, bits, 1_052_800 + capacity + seed_salt, activation=activation, assign=assign)
    device, experts, top_k = fixture[0], fixture[1], fixture[2]
    hidden = shape[0]
    launch, binding, buffers = _compile_for_capacity(
        fixture, capacity, shape, bits, live_rows=live_rows, activation=activation, swiglu_limit=swiglu_limit)
    rng = torch.Generator(device="cpu").manual_seed(1052 + capacity + seed_salt)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)])
    ids = ids.to(device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    return launch, binding, buffers, (x, ids, weights), fixture[-1]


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


def test_a8_decode_quant_div127_exact():
    """Review #3839: device exactness proof for BOTH ``a8_inv127`` and ``_a8r_div_by_127`` vs hardware
    ``div.rn.f32`` on SM120 and SM121 over every reachable ``amax`` (all 31,744 finite non-negative FP16 values,
    ``0.0``, ``A8D_AMAX_FLOOR`` (``1e-8``), sub-floor floats, ``+inf``, ``NaN``, ``2^-100``/``2^+100`` scaling
    thresholds, ``FLT_MAX``) plus an exhaustive on-device sweep of 8 full FP32 binades (all 2^23 mantissas each,
    including all 2^23 - 1 positive subnormals for ``a8_inv127``)."""
    from b12x._lib.intrinsics import atomic_add_global_i32, get_ptr_as_int64, u32_as_f32
    from b12x.gemm.trellis_linear._fitq_a8 import _fmax_f32
    from b12x.gemm.trellis_linear._fitq_a8_decode import A8D_AMAX_FLOOR, _div_rn_f32, _f32_bits
    from b12x.moe._shared.kernels.w4a16.fitq2_routed_a8_decode import _a8r_div_by_127
    from b12x.moe._shared.kernels.w4a16.ws_a8 import a8_inv127

    @cute.kernel
    def vec_probe_k(amax_in: cute.Tensor, out: cute.Tensor, n: Int32, apply_floor: Int32):
        i = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(cute.arch.thread_idx()[0])
        if i < n:
            a = amax_in[i]
            if apply_floor != Int32(0):
                a = _fmax_f32(a, Float32(A8D_AMAX_FLOOR))
            out[i * Int32(4)] = a8_inv127(a)
            out[i * Int32(4) + Int32(1)] = _a8r_div_by_127(a)
            out[i * Int32(4) + Int32(2)] = _div_rn_f32(Float32(127.0), a)
            out[i * Int32(4) + Int32(3)] = _div_rn_f32(a, Float32(127.0))

    @cute.jit
    def vec_probe(amax_in: cute.Tensor, out: cute.Tensor, n: Int32, apply_floor: Int32, stream):
        vec_probe_k(amax_in, out, n, apply_floor).launch(
            grid=((n + Int32(255)) // Int32(256), 1, 1), block=(256, 1, 1), stream=stream,
        )

    @cute.kernel
    def binade_probe_k(exp_bits: Int32, check_div: Int32, bad: cute.Tensor):
        idx = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(cute.arch.thread_idx()[0])
        if exp_bits != Int32(0) or idx != Int32(0):
            x = u32_as_f32(Uint32(exp_bits | idx))
            if _f32_bits(a8_inv127(x)) != _f32_bits(_div_rn_f32(Float32(127.0), x)):
                atomic_add_global_i32(get_ptr_as_int64(bad, Int64(0)), Int32(1))
            if check_div != Int32(0):
                if _f32_bits(_a8r_div_by_127(x)) != _f32_bits(_div_rn_f32(x, Float32(127.0))):
                    atomic_add_global_i32(get_ptr_as_int64(bad, Int64(1)), Int32(1))

    @cute.jit
    def binade_probe(exp_bits: Int32, check_div: Int32, bad: cute.Tensor, stream):
        binade_probe_k(exp_bits, check_div, bad).launch(grid=(32768, 1, 1), block=(256, 1, 1), stream=stream)

    # Build exhaustive reachable FP16 + boundary FP32 vector.
    fp16_all = np.arange(0x7C00, dtype=np.uint16).view(np.float16).astype(np.float32)  # 31,744 finite non-neg FP16
    fp16_nan = np.uint16(0x7E00).view(np.float16).astype(np.float32).view(np.uint32)
    nans_u32 = np.array([0x7FC00000, 0x7FC12345, 0x7FA00001, int(fp16_nan)], dtype=np.uint32)
    floor_bits = int(np.float32(A8D_AMAX_FLOOR).view(np.uint32))
    boundary_u32 = np.array(
        [
            0x00000001, 0x00400000, 0x007FFFFF, 0x00800000,        # FP32 subnormals + FLT_MIN
            floor_bits - 1, floor_bits, floor_bits + 1,            # A8D_AMAX_FLOOR neighbours
            (27 << 23) - 1, (27 << 23), (27 << 23) + 1,            # a8_inv127 lo scaling threshold (2^-100)
            (227 << 23) - 1, (227 << 23), (227 << 23) + 1,         # a8_inv127 hi scaling threshold (2^+100)
            0x42FE0000, 0x43000000, 0x7F7FFFFF, 0x7F800000,        # 127.0, 128.0, FLT_MAX, +inf
        ],
        dtype=np.uint32,
    )
    rng = np.random.default_rng(3839)
    mid_fp32 = np.exp(rng.uniform(np.log(1e-8), np.log(1e30), size=4096)).astype(np.float32)
    floored_in = np.concatenate([fp16_all, boundary_u32.view(np.float32), mid_fp32, nans_u32.view(np.float32)])
    direct_pos = np.concatenate([fp16_all[1:], boundary_u32[4:].view(np.float32), mid_fp32])  # all >= 1e-8 (or +inf)
    direct_in = np.concatenate([direct_pos, np.array([0.0], dtype=np.float32), nans_u32.view(np.float32)])

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    max_n = max(floored_in.size, direct_in.size)
    amax_t = torch.zeros(max_n, dtype=torch.float32, device="cuda")
    out_t = torch.empty(max_n * 4, dtype=torch.float32, device="cuda")
    compiled_vec = cute.compile(vec_probe, from_dlpack(amax_t), from_dlpack(out_t), Int32(max_n), Int32(1), stream)

    # 1. Quantizer path (after _fmax_f32(amax, A8D_AMAX_FLOOR)): exact uint32 equality on every entry.
    amax_t[:floored_in.size].copy_(torch.from_numpy(floored_in.view(np.int32).copy()).view(torch.float32))
    compiled_vec(from_dlpack(amax_t), from_dlpack(out_t), Int32(floored_in.size), Int32(1), stream)
    torch.cuda.synchronize()
    got = out_t[:floored_in.size * 4].cpu().view(torch.int32).reshape(-1, 4)
    assert torch.equal(got[:, 0], got[:, 2]), f"floored a8_inv127 mismatches: {int((got[:, 0] != got[:, 2]).sum())}"
    assert torch.equal(got[:, 1], got[:, 3]), f"floored _a8r_div_by_127 mismatches: {int((got[:, 1] != got[:, 3]).sum())}"

    # 2. Direct unfloored path: positive FP16 + normal FP32 + +inf are bitwise identical; 0.0 and NaN follow contract.
    n_pos = direct_pos.size
    amax_t[:direct_in.size].copy_(torch.from_numpy(direct_in.view(np.int32).copy()).view(torch.float32))
    compiled_vec(from_dlpack(amax_t), from_dlpack(out_t), Int32(direct_in.size), Int32(0), stream)
    torch.cuda.synchronize()
    got_d_f32 = out_t[:direct_in.size * 4].cpu().reshape(-1, 4)
    got_d = got_d_f32.view(torch.int32)
    assert torch.equal(got_d[:n_pos, 0], got_d[:n_pos, 2]), (
        f"direct a8_inv127 mismatches: {int((got_d[:n_pos, 0] != got_d[:n_pos, 2]).sum())}"
    )
    assert torch.equal(got_d[:n_pos, 1], got_d[:n_pos, 3]), (
        f"direct _a8r_div_by_127 mismatches: {int((got_d[:n_pos, 1] != got_d[:n_pos, 3]).sum())}"
    )
    # +0.0: a8_inv127(0) == 0.0 by contract; _a8r_div_by_127(0) == div.rn(0, 127) == 0.0.
    assert int(got_d[n_pos, 0]) == 0 and int(got_d[n_pos, 1]) == int(got_d[n_pos, 3]) == 0
    # NaN: a8_inv127(NaN) == 0.0 by selp contract; _a8r_div_by_127(NaN) preserves NaN bits and matches div.rn NaN.
    nan_rows = got_d[n_pos + 1:]
    nan_f32 = got_d_f32[n_pos + 1:]
    assert (nan_rows[:, 0] == 0).all()
    assert torch.isnan(nan_f32[:, 1]).all() and torch.isnan(nan_f32[:, 3]).all()
    assert np.array_equal(nan_rows[:, 1].numpy().view(np.uint32), nans_u32)

    # 3. Exhaustive full-binade on-device sweep (8 full binades = 67,108,863 FP32 values, all 2^23 mantissas).
    bad = torch.zeros(2, dtype=torch.int32, device="cuda")
    compiled_binade = cute.compile(binade_probe, Int32(0), Int32(0), from_dlpack(bad), stream)
    for exp, check_div in ((0, 0), (26, 1), (27, 1), (100, 1), (127, 1), (134, 1), (227, 1), (254, 1)):
        bad.zero_()
        compiled_binade(Int32(exp << 23), Int32(check_div), from_dlpack(bad), stream)
        torch.cuda.synchronize()
        inv_bad, div_bad = int(bad[0].item()), int(bad[1].item())
        assert (inv_bad, div_bad) == (0, 0), f"exp={exp}: a8_inv127 bad={inv_bad}, _a8r_div_by_127 bad={div_bad}"


@pytest.mark.parametrize(
    ("shape", "bits"),
    [
        (QWEN, (20050, 2020)),
        (QWEN, (20175, 2020)),
        (QWEN, (4, 4)),
        (GLMF, (20100, 10325)),
        (GLMF, (2020, 2030)),
    ],
    ids=["qwen-fq0p5+fq2", "qwen-fq1p75+fq2", "qwen-fq4", "glmf-fq1+fq2p5", "glmf-fq2+fq3"],
)
def test_a8_decode_live_rows_graph_replay(shape, bits):
    """#1053 §5.2 / Review #3839: capture CUDA graphs across decode & verify capacities ``{1, 4, 8, 16, 24, 32, 64}``
    and replay EVERY live row count ``1..capacity`` under frozen kernel resolution with zero replay allocation,
    poisoned scratch, untouched tail, and bitwise equality to the single-row eager run (and CPU INT8 oracle).
    Covers SM120 split-K (cap=1), SM120/SM121 N64 (cap=1,4,8,16), and N128 (cap=16,24,32,64) routes inside graphs."""
    is_sm121 = torch.cuda.get_device_capability() == (12, 1)
    max_cap = max(GRAPH_CAPACITIES)
    hidden, intermediate, _ = shape
    fixture = _setup_fixture(shape, bits, 1_052_819 + hidden + intermediate + bits[0])
    device, experts, top_k = fixture[0], fixture[1], fixture[2]
    gate, up, down, rotations = fixture[-1]

    # Verify the capacity ladder exercises split-K (SM120 cap=1) and N64 vs N128 transitions on QWEN low+fq2.
    if shape == QWEN and bits == (20050, 2020):
        r1 = a8r_routes(hidden, intermediate, max_rows=1, sm121=is_sm121, tile_words=16)[-1]
        r8 = a8r_routes(hidden, intermediate, max_rows=8, sm121=is_sm121, tile_words=16)[-1]
        r64 = a8r_routes(hidden, intermediate, max_rows=64, sm121=is_sm121, tile_words=16)[-1]
        if is_sm121:
            assert r1[1] == (4, A8R_COOP_BSUB) and r8[1] == (4, A8R_COOP_BSUB) and r64[1] == (8, A8R_COOP_BSUB)
        else:
            assert r1[1][1] > A8R_COOP_BSUB and r8[1] == (4, A8R_COOP_BSUB) and r64[1] == (8, A8R_COOP_BSUB)

    rng = torch.Generator(device="cpu").manual_seed(1052 + 19 + hidden + bits[0])
    x = (torch.randn((max_cap, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(max_cap)])
    ids = ids.to(device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((max_cap, top_k), generator=rng), dim=-1).to(device)

    # Precompute the single-row eager reference for all 64 rows once and verify it bitwise against the CPU oracle.
    _, bind1, buf1 = _compile_for_capacity(fixture, 1, shape, bits, live_rows=False)
    single_rows = []
    for r in range(max_cap):
        _poison(buf1)
        buf1.output.fill_(float("nan"))
        single_rows.append(run_bound_mixed_trellis(
            x[r:r + 1].contiguous(), weights[r:r + 1].contiguous(), ids[r:r + 1].contiguous(), bind1, buf1,
        ).clone())
    torch.cuda.synchronize()
    single_row_ref = torch.cat(single_rows, dim=0)
    cpu_ref = reference_a8_routed_moe(x, ids, weights, gate, up, down, rotations)
    assert_bitwise_equal(single_row_ref, cpu_ref, f"live_rows single-row ref {shape[:2]} {bits}")

    live_rows = torch.tensor([1], dtype=torch.int32, device=device)
    for cap in GRAPH_CAPACITIES:
        _, binding, buffers = _compile_for_capacity(fixture, cap, shape, bits, live_rows=True)
        x_cap = x[:cap].contiguous()
        w_cap = weights[:cap].contiguous()
        ids_cap = ids[:cap].contiguous()
        live_rows.fill_(1)
        run_bound_mixed_trellis(x_cap, w_cap, ids_cap, binding, buffers, live_rows_ptr=live_rows)
        torch.cuda.synchronize()
        with kernel_resolution_guard(f"routed INT8 decode live_rows graph replay cap={cap}"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_mixed_trellis(x_cap, w_cap, ids_cap, binding, buffers, live_rows_ptr=live_rows)
            for rows in range(1, cap + 1):
                _poison(buffers)
                buffers.output.fill_(float("nan"))
                live_rows.fill_(rows)
                before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
                got = buffers.output[:rows]
                assert torch.equal(got, single_row_ref[:rows]), (
                    f"live_rows {shape[:2]} {bits} cap={cap} rows={rows}: differs from single-row eager run"
                )
                if rows < cap:
                    assert torch.isnan(buffers.output[rows:]).all(), (
                        f"live_rows {shape[:2]} {bits} cap={cap} rows={rows}: tail clobbered"
                    )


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


# ------------------------------------------------------------------------------------------------- #1053(n) N64-major GPU tests
N64_ALL_13_PAIRS = [
    (20050, 20075),   # fq0p5 + fq0p75
    (20100, 20125),   # fq1 + fq1p25
    (20150, 20175),   # fq1p5 + fq1p75
    (2020, 10325),    # fq2 + fq2p5
    (2030, 10235),    # fq3 + fq3p5
    (4, 10345),       # fq4 + fq4p5
    (20175, 1046),    # fq1p75 + fq6
]
N64_ALL_13_IDS = [
    "fq0p5+fq0p75", "fq1+fq1p25", "fq1p5+fq1p75", "fq2+fq2p5", "fq3+fq3p5", "fq4+fq4p5", "fq1p75+fq6",
]


@pytest.mark.parametrize("bits", N64_ALL_13_PAIRS, ids=N64_ALL_13_IDS)
def test_a8_decode_n64_major_all_13_codes_bitwise(bits):
    """#1053(n): all 13 INT8 decode codes on ``option_c_n64_major`` match ``option_c_input_major`` AND
    the exact CPU INT8 oracle bitwise across decode row counts covering split-K, nt=4, and nt=8."""
    shape = QWEN
    fixture = _setup_fixture(shape, bits, 1_053_000 + bits[0] + bits[1])
    device, experts, top_k = fixture[0], fixture[1], fixture[2]
    gate, up, down, rotations = fixture[-1]
    _, bind_in, buf_in = _compile_for_capacity(fixture, 64, shape, bits, tile_order=FITQ2_ROUTED_LAYOUT_INPUT_MAJOR)
    _, bind_n64, buf_n64 = _compile_for_capacity(fixture, 64, shape, bits, tile_order=FITQ2_ROUTED_LAYOUT_N64_MAJOR)

    rng = torch.Generator(device="cpu").manual_seed(1053 + bits[0])
    x = (torch.randn((64, shape[0]), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(64)]).to(device, torch.int32)
    weights = torch.softmax(torch.randn((64, top_k), generator=rng), dim=-1).to(device)

    for rows in (1, 4, 8, 33, 64):
        _poison(buf_in)
        _poison(buf_n64)
        buf_in.output.fill_(float("nan"))
        buf_n64.output.fill_(float("nan"))
        out_in = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bind_in, buf_in).clone()
        out_n64 = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bind_n64, buf_n64).clone()
        torch.cuda.synchronize()
        assert torch.equal(out_n64, out_in), f"n64_major != input_major for {bits} rows={rows}"
        if rows in (1, 64):
            ref_out = reference_a8_routed_moe(x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations)
            assert_bitwise_equal(out_n64, ref_out, f"n64_major {bits} rows={rows}")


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
def test_a8_decode_n64_major_all_routes_bitwise(routes):
    """#1053(n): cooperative (nt=2, 4, 8) and split-K routes on ``option_c_n64_major`` are bitwise identical
    to ``option_c_input_major`` and the CPU oracle."""
    shape = QWEN
    bits = (20175, 10325)  # fq1p75 (W=14, non-64B tile) + fq2p5 (W=20)
    fixture = _setup_fixture(shape, bits, 1_053_200)
    device, experts, top_k = fixture[0], fixture[1], fixture[2]
    gate, up, down, rotations = fixture[-1]
    with a8r_route_override(routes):
        _, bind_in, buf_in = _compile_for_capacity(
            fixture, 16, shape, bits, tile_order=FITQ2_ROUTED_LAYOUT_INPUT_MAJOR
        )
        _, bind_n64, buf_n64 = _compile_for_capacity(
            fixture, 16, shape, bits, tile_order=FITQ2_ROUTED_LAYOUT_N64_MAJOR
        )
    rng = torch.Generator(device="cpu").manual_seed(10532)
    x = (torch.randn((16, shape[0]), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(16)]).to(device, torch.int32)
    weights = torch.softmax(torch.randn((16, top_k), generator=rng), dim=-1).to(device)
    for rows in (1, 5, 16):
        _poison(buf_in)
        _poison(buf_n64)
        out_in = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bind_in, buf_in).clone()
        out_n64 = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bind_n64, buf_n64).clone()
        torch.cuda.synchronize()
        assert torch.equal(out_n64, out_in), f"n64_major route {routes} rows={rows}"
        if rows == 16:
            ref_out = reference_a8_routed_moe(x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations)
            assert_bitwise_equal(out_n64, ref_out, f"n64_major route {routes} rows={rows}")


@pytest.mark.parametrize(
    ("shape", "activation", "swiglu_limit", "bits"),
    [
        ((5120, 1152, (64, 128, 64, 128)), "silu", None, (20175, 10325)),
        ((5120, 1152, (64, 128, 64, 128)), "silu", None, (4, 1046)),
        ((4096, 1536, (64, 256, 64, 256)), CLAMPED_RELU2, 16.0, (20125, 2030)),
        ((4096, 1536, (64, 256, 64, 256)), CLAMPED_RELU2, 8.0, (10325, 10235)),
    ],
    ids=["h5120_i1152-fq1p75+fq2p5", "h5120_i1152-fq4+fq6", "nemo_ungated-fq1p25+fq3", "nemo_ungated-fq2p5+fq3p5"],
)
def test_a8_decode_n64_major_edge_shapes_and_ungated_bitwise(shape, activation, swiglu_limit, bits):
    """#1053(n): non-power-of-two H=5120/I=1152 (80/18 N64 groups) and ungated NemoChonk Nano H=4096/I=1536."""
    fixture = _setup_fixture(shape, bits, 1_053_400 + shape[1] + bits[0], activation=activation)
    device, experts, top_k = fixture[0], fixture[1], fixture[2]
    gate, up, down, rotations = fixture[-1]
    _, bind_in, buf_in = _compile_for_capacity(
        fixture, 32, shape, bits, activation=activation, swiglu_limit=swiglu_limit,
        tile_order=FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
    )
    _, bind_n64, buf_n64 = _compile_for_capacity(
        fixture, 32, shape, bits, activation=activation, swiglu_limit=swiglu_limit,
        tile_order=FITQ2_ROUTED_LAYOUT_N64_MAJOR,
    )
    rng = torch.Generator(device="cpu").manual_seed(10534 + shape[1])
    x = (torch.randn((32, shape[0]), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(32)]).to(device, torch.int32)
    weights = torch.softmax(torch.randn((32, top_k), generator=rng), dim=-1).to(device)
    for rows in (1, 8, 32):
        _poison(buf_in)
        _poison(buf_n64)
        out_in = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bind_in, buf_in).clone()
        out_n64 = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bind_n64, buf_n64).clone()
        torch.cuda.synchronize()
        assert torch.equal(out_n64, out_in), f"n64_major edge {shape[:2]} {activation} {bits} rows={rows}"
        if rows == 32:
            ref_out = reference_a8_routed_moe(
                x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
                activation=activation, swiglu_limit=swiglu_limit,
            )
            assert_bitwise_equal(out_n64, ref_out, f"n64_major edge {shape[:2]} {activation} {bits} rows={rows}")


@pytest.mark.parametrize(
    ("shape", "bits"),
    [(QWEN, (20175, 10325)), (QWEN, (4, 1046))],
    ids=["qwen-fq1p75+fq2p5", "qwen-fq4+fq6"],
)
def test_a8_decode_n64_major_live_rows_graph_replay(shape, bits):
    """#1053(n): CUDA graph replay across capacities {1, 4, 8, 16, 24, 32, 64} with ``live_rows=True`` on
    ``option_c_n64_major``: frozen kernel resolution, zero replay allocations, poisoned scratch, untouched tail,
    bitwise equal to single-row eager ``option_c_input_major`` run."""
    max_cap = max(GRAPH_CAPACITIES)
    hidden = shape[0]
    fixture = _setup_fixture(shape, bits, 1_053_600 + bits[0])
    device, experts, top_k = fixture[0], fixture[1], fixture[2]
    rng = torch.Generator(device="cpu").manual_seed(10536 + bits[0])
    x = (torch.randn((max_cap, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(max_cap)]).to(device, torch.int32)
    weights = torch.softmax(torch.randn((max_cap, top_k), generator=rng), dim=-1).to(device)

    _, bind1_in, buf1_in = _compile_for_capacity(
        fixture, 1, shape, bits, live_rows=False, tile_order=FITQ2_ROUTED_LAYOUT_INPUT_MAJOR
    )
    single_rows = []
    for r in range(max_cap):
        _poison(buf1_in)
        buf1_in.output.fill_(float("nan"))
        single_rows.append(run_bound_mixed_trellis(
            x[r : r + 1].contiguous(), weights[r : r + 1].contiguous(), ids[r : r + 1].contiguous(),
            bind1_in, buf1_in,
        ).clone())
    torch.cuda.synchronize()
    single_row_ref = torch.cat(single_rows, dim=0)

    live_rows = torch.tensor([1], dtype=torch.int32, device=device)
    for cap in GRAPH_CAPACITIES:
        _, binding, buffers = _compile_for_capacity(
            fixture, cap, shape, bits, live_rows=True, tile_order=FITQ2_ROUTED_LAYOUT_N64_MAJOR
        )
        x_cap = x[:cap].contiguous()
        w_cap = weights[:cap].contiguous()
        ids_cap = ids[:cap].contiguous()
        live_rows.fill_(1)
        run_bound_mixed_trellis(x_cap, w_cap, ids_cap, binding, buffers, live_rows_ptr=live_rows)
        torch.cuda.synchronize()
        with kernel_resolution_guard(f"routed INT8 decode n64_major live_rows cap={cap}"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_mixed_trellis(x_cap, w_cap, ids_cap, binding, buffers, live_rows_ptr=live_rows)
            for rows in sorted({1, max(1, cap // 2), cap}):
                _poison(buffers)
                buffers.output.fill_(float("nan"))
                live_rows.fill_(rows)
                before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
                assert torch.equal(buffers.output[:rows], single_row_ref[:rows]), (
                    f"n64_major live_rows {bits} cap={cap} rows={rows} differs from input_major single-row ref"
                )
                if rows < cap:
                    assert torch.isnan(buffers.output[rows:]).all(), (
                        f"n64_major live_rows {bits} cap={cap} rows={rows}: tail clobbered"
                    )
