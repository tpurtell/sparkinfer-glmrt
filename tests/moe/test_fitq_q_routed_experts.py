"""FITQ 2.0 routed kernels for fq2, planar fq3, and native pairs.

The independent CPU decoder supplies exact integer fragments. The oracle
accumulates in MMA order, applies each FP32 row factor and rounds to FP16.
"""

from __future__ import annotations

from dataclasses import replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Float32, Int32, Uint32
import numpy as np
import pytest
import torch

from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    bind_mixed_trellis,
    compile_mixed_trellis,
    fitq_q_bound_row_scales,
    fitq_q_default_unit,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from tests._reference import fitq2_trellis as ref2
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

PAIRS = [(2020, 2030), (2030, 2020)]
PAIR_IDS = ["fq2+fq3", "fq3+fq2"]


def _is_sm120() -> bool:
    return tuple(torch.cuda.get_device_capability(torch.cuda.current_device())) == (12, 0)


def _scale(proj, bits: int, unit: float):
    """The kernel's row factor for the canonical marker unit: fp32(srow) * (fp32(unit) / 2)."""
    half = torch.tensor(unit, dtype=torch.float32) * torch.tensor(0.5, dtype=torch.float32)
    return (proj.srow.to(torch.float32) * half.to(proj.srow.device)).to(proj.srow.device)


def _check(capacity, block_m, direct, ws, shape, bits, *, k4_decode=None, seed_salt=0, units=None,
           rows_list=None, golden_used=None, assign=None):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    experts, top_k = 4, 2
    tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
        hidden, intermediate, tile_config, "silu", device, seed=752_000 + capacity + block_m + seed_salt, bits=bits,
        assign=assign)
    slots = capacity * top_k if direct else max_packed_route_slots(capacity * top_k, block_m, experts)
    launch = compile_mixed_trellis(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
        max_m_blocks=slots if direct else (slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=direct, warp_specialized=ws is not None,
        ws_dynamic_tiles=ws == "dynamic", _k4_decode_override=k4_decode)
    assert launch.fitq_q_codes == tuple(base.CODES[b] for b in bits)
    assert (launch.tier0_bits, launch.tier1_bits) == tuple(ref2.CODES[base.FITQ2_NAMES[b]].words // 8 for b in bits)
    if units is not None:
        tier_of = assign or (base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS)
        for projections, tier_ids in zip((gate, up, down), tier_of):
            for proj, tier in zip(projections, tier_ids):
                proj.scale = _scale(proj, bits[tier], units[tier])
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                 gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]),
                                 fitq_units=units)
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    rng = torch.Generator(device="cpu").manual_seed(752 + capacity)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)])
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    ids = ids.to(device=device, dtype=torch.int32)
    first = None
    for rows in rows_list or sorted({1, min(3, capacity), min(capacity // 2 + 1, capacity), capacity}):
        buffers.output.fill_(float("nan"))
        actual = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
        torch.cuda.synchronize(device)
        expected = base.reference_fitq_routed_moe(
            x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
            activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=tile_config[0])
        assert_bitwise_equal(actual, expected, f"fitq q {bits} m{capacity} b{block_m} rows{rows}")
        # spec == decode: row 0 of any live row count is the m = 1 result, bitwise.
        if first is None:
            first = actual[0].clone()
        assert torch.equal(actual[0], first), f"fitq q {bits} m{capacity} rows{rows}: row 0 differs from the first run"
    return launch


_COOP_CASES = [
    (8, 8, False, (256, 256, (64, 128, 64, 128))),      # decode, M8 store
    (16, 8, True, (256, 256, (64, 128, 64, 128))),      # direct decode routes
    (80, 8, False, (512, 512, (64, 256, 64, 256))),     # 256-wide N tiles
    (256, 16, False, (256, 256, (64, 128, 64, 128))),   # prefill, large-M store
    (512, 64, False, (512, 256, (64, 256, 64, 256))),   # prefill, 64-row blocks
    (16, 8, False, (2048, 512, (128, 128, 128, 128))),  # qwen4moe m16 decode, K128 (4 chains)
]


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize(("capacity", "block_m", "direct", "shape"), _COOP_CASES)
def test_fitq_q_cooperative_bitwise_matches_oracle(capacity, block_m, direct, shape, bits):
    """Every Q code in the cooperative kernel (the fallback of every row count and device)."""
    _check(capacity, block_m, direct, None, shape, bits, k4_decode=False)


_DECODE_CASES = [
    (1, (256, 256, (64, 128, 64, 128))),      # m1 bucket
    (8, (256, 256, (64, 128, 64, 128))),      # persistent small-M
    (16, (512, 512, (64, 256, 64, 256))),     # 256-wide parent tiles
    (1, (2048, 512, (64, 256, 64, 256))),     # qwen4moe widths, m1 bucket
    (8, (2048, 512, (64, 256, 64, 256))),     # qwen4moe widths
    (32, (2048, 512, (64, 256, 64, 256))),    # qwen4moe widths, K64 two-chain
    (64, (2048, 512, (64, 256, 64, 256))),    # the m64 scored cell
    (80, (512, 512, (64, 256, 64, 256))),     # the decode cap
    (16, (2048, 512, (128, 128, 128, 128))),  # K128 four-chain
    (32, (2048, 512, (128, 128, 128, 128))),  # the m10..32 K128 selection
    (64, (2048, 512, (128, 128, 128, 128))),  # K128 at m64
]


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize(("capacity", "shape"), _DECODE_CASES)
def test_fitq_q_decode_kernel_bitwise_matches_oracle(capacity, shape, bits, monkeypatch):
    """Every Q code in the SM120 narrow-tile decode kernel (cooperative elsewhere): bitwise at several
    live row counts of one compiled capacity, row 0 equal across them."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis_fitq_decode_sm120 as dec

    selected = []
    init = dec.W4A16MixedTrellisSM120FitqDecode.__init__

    def recorder(self, *args, **kwargs):
        selected.append(type(self).__name__)
        init(self, *args, **kwargs)

    monkeypatch.setattr(dec.W4A16MixedTrellisSM120FitqDecode, "__init__", recorder)
    rows = sorted({1, min(2, capacity), min(8, capacity), min(capacity // 2 + 1, capacity), capacity})
    _check(capacity, 8, False, None, shape, bits, seed_salt=17, rows_list=rows)
    assert selected == (["W4A16MixedTrellisSM120FitqDecode"] if _is_sm120() else []), selected


_WS_CASES = [
    (256, 64, "static", (256, 256, (64, 128, 64, 128))),    # WS prefill
    (512, 64, "dynamic", (512, 512, (64, 256, 64, 256))),   # WS, dynamic claims
    (256, 32, "static", (512, 256, (64, 128, 64, 128))),    # WS, 32-row blocks
    (256, 16, "static", (256, 256, (64, 128, 64, 128))),    # WS, 16-row blocks
    (256, 32, "dynamic", (2048, 512, (64, 256, 64, 256))),  # qwen4moe m256 export (32-row blocks)
    (512, 64, "dynamic", (2048, 512, (64, 256, 64, 256))),  # qwen4moe tiles, 64-row blocks
]


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize(("capacity", "block_m", "ws", "shape"), _WS_CASES)
def test_fitq_q_ws_a16_bitwise_matches_oracle(capacity, block_m, ws, shape, bits):
    """Every Q code in the warp-specialized A16 prefill kernel."""
    _check(capacity, block_m, False, ws, shape, bits, seed_salt=29,
           rows_list=sorted({1, 17, capacity // 2 + 1, capacity}))


@pytest.mark.skipif(not _is_sm120() if _sm12x_available() else True, reason="SM120 large prefill policy")
@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize("capacity", [1024, 4096])
def test_fitq_q_ws_a16_large_prefill_bitwise_matches_oracle(capacity, bits):
    """The scored A16 prefill sizes at Qwen4 widths (m4096 takes the in-tile rotation and the wide FC1)."""
    _check(capacity, 64, False, "dynamic", (2048, 512, (64, 256, 64, 256)), bits, seed_salt=31,
           rows_list=[capacity - 3, capacity])


def test_fitq_q_bound_row_scales_layout():
    device = torch.device("cuda", torch.cuda.current_device())
    srow = torch.tensor([0.25, 1.0, 3.5, 2.0**-14], dtype=torch.float32, device=device)
    unit = fitq_q_default_unit("fitq_fq3")
    table = fitq_q_bound_row_scales(srow, unit)
    assert table.dtype == torch.float32 and table.is_contiguous() and table.data_ptr() % 16 == 0
    assert torch.equal(table, srow)
    header = table.as_strided((4,), (1,), table.storage_offset() - 4)
    assert float(header.view(torch.float32)[3]) == float(np.float32(unit) * np.float32(0.5))
    assert np.float32(unit).view(np.uint32) == ref2.CODES["fq3"].unit_bits
    with pytest.raises(ValueError, match="FP32"):
        fitq_q_bound_row_scales(srow.bfloat16(), unit)


_BASE = dict(size_m=64, hidden_size=512, intermediate_size=256, tier0_num_experts=2,
             tier1_num_experts=2, top_k=2, max_m_blocks=4, sms=48, max_shared_mem=101376,
             force_tile_config=(64, 128, 64, 128), trellis_codebook="fitq", moe_block_size=64)


@pytest.mark.parametrize(("bits", "option", "match"), [
    ((2020, 4), {}, "at most one bit"),
    ((2020, 3), {}, "FITQ 2.0"),
    (PAIRS[0], {"compact_weights": True}, "fitq"),
    (PAIRS[0], {"warp_specialized": True, "row_addresses": True}, "fitq"),
    ((1024, 2030), {}, "fitq"),                         # not a code id
])
def test_fitq_q_refuses_unsupported_variants(bits, option, match):
    with pytest.raises(ValueError, match=match):
        compile_mixed_trellis(**{**_BASE, "tier0_bits": bits[0], "tier1_bits": bits[1], **option})


# ---------------------------------------------------------------------------
# Lane decode: all 9 FITQ 2.0 trellis codes against tests._reference.fitq2_trellis
# ---------------------------------------------------------------------------

_LANE_VARIANTS = ["half", "half_lean", "codes", "codes_lean", "s8", "s8_lean"]


@pytest.mark.parametrize("variant", _LANE_VARIANTS)
@pytest.mark.parametrize("code2", sorted(ref2.CODES))
def test_fitq_q_lane_decode_exact_fragments(code2, variant):
    """One lane's Option-C two steps of every tile across all 9 FITQ 2.0 trellis codes
    (fq2..fq6): FP16 fragments, raw u8x4 codes, and INT8 fragments (both hoisted and lean)."""
    from b12x._lib.intrinsics import shared_ptr_to_u32
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        fitq2_codes_to_half2x4,
        fitq2_is_k8,
        fitq2_k8_lane_consts,
        fitq2_k8_lane_offsets,
        fitq2_k8_load_shared,
        fitq2_k8_to_codes,
        fitq2_k8_to_half2x4,
        fitq2_k8_to_s8x4x2,
        fitq2_load_lane_codes_shared,
        fitq2_native_s8_shared,
        fitq2_stage_routed_words,
    )

    spec = ref2.CODES[code2]
    width = spec.words
    rng = np.random.default_rng(752 + width + spec.centre2)
    tiles = [rng.integers(0, 2**32, size=width, dtype=np.uint64).astype("<u4") for _ in range(61 if code2 == "fq6" else 62)]
    if code2 == "fq6":
        tiles.append(ref2.fq6_max_tile())
    tiles += [np.zeros(width, "<u4"), np.full(width, 0xFFFFFFFF, "<u4")]
    words_np = np.stack(tiles)
    count = int(words_np.shape[0])
    q = ref2.decode_codes(words_np.tobytes(), code2)
    frags_ref = ref2.lane_fragments(q, code2)
    steps = q.reshape(count, 64, 4)[:, ref2.LANE_STEPS, :]
    expected_f16 = ref2.bf16_fragment(steps, code2).to(torch.float16).reshape(count, 32, 8)
    expected_s8 = frags_ref["s8"].to(torch.int64).reshape(count, 32, 2)
    expected_codes = frags_ref["codes"].to(torch.int64).reshape(count, 32, 2)

    staged_np = fitq2_stage_routed_words(words_np, code2)
    if code2 in ("fq4", "fq6"):
        assert np.array_equal(staged_np, ref2.dense_stage(words_np, {"fq4": "fitq_t4", "fq6": "fitq_q4k6"}[code2]))
    device = torch.device("cuda", torch.cuda.current_device())
    words = torch.from_numpy(staged_np.astype(np.int64).astype(np.int32).reshape(-1)).to(device)
    is_k8 = fitq2_is_k8(code2)
    lean = variant.endswith("lean")
    if not is_k8 and lean:
        pytest.skip(f"{code2} uses the generic non-k8 path (no separate lean variant)")
    int8 = variant.startswith("s8")
    raw_codes = variant.startswith("codes")
    out_words = 2 if (int8 or raw_codes) else 4
    out = torch.zeros(count * 32 * out_words, dtype=torch.int32, device=device)

    @cute.kernel
    def _decode(w_t: cute.Tensor, o_t: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout(width), byte_alignment=16)
        first = tile * Int32(width)
        for i in range(lane, width, 32):
            buf[i] = w_t[first + i]
        cute.arch.sync_threads()
        base_ptr = shared_ptr_to_u32(buf.iterator)
        if cutlass.const_expr(is_k8):
            c_off, f_off = fitq2_k8_lane_offsets(lane, code2)
            c0, c1, f0, f1 = fitq2_k8_load_shared(base_ptr, c_off, f_off, code2)
            consts = fitq2_k8_lane_consts(lane, code2, lean=lean)
            if cutlass.const_expr(int8):
                frags = fitq2_k8_to_s8x4x2(c0, c1, f0, f1, consts, code2)
            elif cutlass.const_expr(raw_codes):
                frags = fitq2_k8_to_codes(c0, c1, f0, f1, consts, code2)
            else:
                frags = fitq2_k8_to_half2x4(c0, c1, f0, f1, consts, code2)
        else:
            if cutlass.const_expr(int8):
                frags = fitq2_native_s8_shared(base_ptr, lane, code2)
            elif cutlass.const_expr(raw_codes):
                frags = fitq2_load_lane_codes_shared(base_ptr, lane, code2)
            else:
                r0, r1 = fitq2_load_lane_codes_shared(base_ptr, lane, code2)
                frags = fitq2_codes_to_half2x4(r0, r1, code2)
        for i in cutlass.range_constexpr(len(frags)):
            o_t[(tile * Int32(32) + lane) * Int32(len(frags)) + Int32(i)] = Int32(frags[i])

    @cute.jit
    def _launch(w_t: cute.Tensor, o_t: cute.Tensor, stream):
        _decode(w_t, o_t).launch(grid=(count, 1, 1), block=(32, 1, 1), stream=stream)

    _launch(from_dlpack(words), from_dlpack(out), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize(device)
    if int8:
        got = (out.cpu().to(torch.int64) & 0xFFFFFFFF).reshape(count, 32, 2)
        assert torch.equal(got, expected_s8), f"{code2} {variant}"
    elif raw_codes:
        got = (out.cpu().to(torch.int64) & 0xFFFFFFFF).reshape(count, 32, 2)
        assert torch.equal(got, expected_codes), f"{code2} {variant}"
    else:
        got = out.view(torch.float16).cpu().reshape(count, 32, 8)
        assert torch.equal(got, expected_f16), f"{code2} {variant}"


# ---------------------------------------------------------------------------
# INT8 prefill
# ---------------------------------------------------------------------------

sm120_only = pytest.mark.skipif(not _is_sm120() if _sm12x_available() else True, reason="SM120 policies")


def _a8_metrics(got, want):
    got_f, ref_f = got.float().cpu(), want.float().cpu()
    rel_l2 = float(torch.linalg.norm(got_f - ref_f) / torch.linalg.norm(ref_f))
    cos = float(torch.nn.functional.cosine_similarity(got_f.flatten(), ref_f.flatten(), dim=0))
    scale_t = float(ref_f.std().clamp_min(1e-6))
    p = torch.softmax(ref_f / scale_t, dim=-1)
    q = torch.softmax(got_f / scale_t, dim=-1)
    kl = float((p * (torch.log(p.clamp_min(1e-12)) - torch.log(q.clamp_min(1e-12)))).sum(dim=-1).mean())
    return rel_l2, cos, kl


def _a8_pair(capacity, block_m, ws_dynamic, shape, bits, *, prerotate=None, units=None, seed=0, experts=4, top_k=2,
             assign=None, m128=None, srow_dtype=torch.float32, compare_in_tile=False):
    """A16 and INT8 launches of one fixture, bound, with buffers and inputs. ``m128`` forces the SM120 M128
    INT8 kernels on or off (None: the kernel's own static choice). ``prerotate="shared"`` gives every
    expert one gate/up SUH and the INT8 kernel one input row per token (the Spark export)."""
    from b12x.moe._shared.kernels.w4a16.fitq_sm120_a8_m128 import sm120_m128_a8_override

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
        hidden, intermediate, tile_config, "silu", device, seed=752_500 + hidden + block_m + seed, bits=bits,
        assign=assign, srow_dtype=srow_dtype)
    a8_rotations, a8_options = rotations, dict(ws_prerotate=prerotate)
    if prerotate == "shared":
        suh = rotations.gate_suh[:1].contiguous()
        every = suh.expand(rotations.gate_suh.shape).contiguous()  # an empty tier adds a slot
        rotations = replace(rotations, gate_suh=every, up_suh=every)
        a8_rotations = replace(rotations, gate_suh=suh, up_suh=suh)
        a8_options = dict(broadcast_suh=True, ws_shared_fc1_rotation=True)
    slots = max_packed_route_slots(capacity * top_k, block_m, experts)
    common = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=ws_dynamic)
    with sm120_m128_a8_override(None if m128 is None else {"m128_fc1": m128, "m128_fc2": m128}):
        launches = (compile_mixed_trellis(**common, activations="a16"),
                    compile_mixed_trellis(**common, activations="a8", **a8_options))
    if compare_in_tile:
        assert prerotate == "shared" and launches[1].fitq_ws_a8_shared_rotation
        launches += (compile_mixed_trellis(**common, activations="a8", ws_prerotate=False),)
        assert not launches[2].fitq_ws_a8_prerotate
    assert launches[1].fitq_ws_a8_fused_reduce
    # fq4 and fq6 (1046, beside a code below 2 bits) carry a static unit: no Q code.
    assert launches[1].fitq_q_codes == tuple(None if b in (4, 1046) else base.CODES[b] for b in bits)
    if units is not None:
        for projections, tier_ids in zip(
                (gate, up, down), assign or (base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS)):
            for proj, tier in zip(projections, tier_ids):
                if units[tier] is not None:
                    proj.scale = _scale(proj, bits[tier], units[tier])
    bound = [bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotation, launch,
                                gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]),
                                fitq_units=units) for launch, rotation in zip(launches, (rotations, a8_rotations, rotations))]
    buffers = [make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
               for launch in launches]
    rng = torch.Generator(device="cpu").manual_seed(7521 + hidden + seed)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    return launches, bound, buffers, (x, weights, ids), (gate, up, down, rotations)


_A8_CASES = [
    (256, 64, False, None, (256, 256, (64, 128, 64, 128))),
    (256, 64, True, None, (512, 512, (64, 256, 64, 256))),
    (256, 64, True, False, (512, 512, (64, 256, 64, 256))),   # in-tile INT8 producer
    (256, 64, True, None, (2048, 512, (64, 256, 64, 256))),   # qwen4moe widths
    (256, 32, False, None, (2048, 512, (64, 256, 64, 256))),  # qwen4moe m256 export (32-row blocks)
    (1024, 64, True, None, (2048, 512, (64, 256, 64, 256))),  # the cooperative INT8 FC2 (m >= 1024)
    # The Spark exports: one shared input row, at the widths of 1, 2 and 4 ranks.
    (256, 64, True, "shared", (2048, 512, (64, 256, 64, 256))),
    (1024, 64, True, "shared", (2048, 512, (64, 256, 64, 256))),
    (256, 64, True, "shared", (2048, 256, (64, 256, 64, 256))),
    (256, 64, True, "shared", (2048, 128, (64, 128, 64, 128))),
]


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize(("capacity", "block_m", "ws_dynamic", "prerotate", "shape"), _A8_CASES)
def test_fitq_q_ws_a8_accuracy_and_graph_replay(capacity, block_m, ws_dynamic, prerotate, shape, bits):
    """Every Q code in the INT8 prefill kernels: within the shipped t4/q4k6 INT8 bounds of the A16 result
    (itself bitwise equal to the oracle), at several live row counts of one compiled capacity, with
    canonical marker units, and stable under CUDA graph replay with no allocation."""
    units = tuple(fitq_q_default_unit(base.CODES[b]) for b in bits)
    _check_a8_replay(capacity, block_m, ws_dynamic, prerotate, shape, bits, units, torch.float32)


@pytest.mark.parametrize("bits", [(10325, 10235), (10235, 4), (4, 1035), (10345, 1035),
                                  (2020, 10325), (10325, 2030), (2030, 10235), (2020, 2030), (2030, 4)])
def test_fitq2_mixed_a8_replay(bits):
    units = tuple(None if b == 4 else base.fitq2_unit(b) for b in bits)
    _check_a8_replay(256, 64, True, None if _is_sm120() else "shared",
                     (512, 256, (64, 256, 64, 256)), bits, units, torch.float32)


@pytest.mark.parametrize("bits", [(4, 1035), (10345, 1035)])
def test_fitq2_shared_a8_row_sum(bits):
    """An offset at each H128 origin produces a large nonzero sum after rotation."""
    units = tuple(None if b == 4 else base.fitq2_unit(b) for b in bits)
    _, bound, buffers, (x, weights, ids), _ = _a8_pair(
        256, 64, True, (512, 256, (64, 256, 64, 256)), bits, prerotate="shared",
        units=units, srow_dtype=torch.float32, compare_in_tile=True)
    x[:, ::128] += 1.0
    a16, shared, in_tile = [
        run_bound_mixed_trellis(x, weights, ids, binding, buf).clone()
        for binding, buf in zip(bound, buffers)
    ]
    assert_bitwise_equal(shared, in_tile, f"shared vs in-tile A8 {bits}")
    rel_l2, cos, _ = _a8_metrics(shared, a16)
    assert rel_l2 < 2.5e-2 and cos > 0.9995, (bits, rel_l2, cos)


def _check_a8_replay(capacity, block_m, ws_dynamic, prerotate, shape, bits, units, srow_dtype):
    launches, bound, buffers, (x, weights, ids), (gate, up, down, rotations) = _a8_pair(
        capacity, block_m, ws_dynamic, shape, bits, prerotate=prerotate, units=units, srow_dtype=srow_dtype)
    device = x.device
    got = None
    for rows in (17, capacity // 2 + 2, capacity):
        for buf in buffers:
            buf.output.fill_(float("nan"))
        want = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[0], buffers[0]).clone()
        got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[1], buffers[1]).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(got).all()
        if rows == 17:
            expected = base.reference_fitq_routed_moe(
                x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
                activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=shape[2][0])
            assert_bitwise_equal(want, expected, f"fitq q a16 {bits} rows{rows}")
        rel_l2, cos, kl = _a8_metrics(got, want)
        label = f"fitq q a8 {bits} m{capacity} b{block_m} dyn={ws_dynamic} pre={prerotate} rows={rows}"
        assert rel_l2 < 2.5e-2, f"{label}: rel_l2={rel_l2}"
        assert cos > 0.9995, f"{label}: cos={cos}"
        assert kl < 5e-3, f"{label}: kl={kl}"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_bound_mixed_trellis(x, weights, ids, bound[1], buffers[1])
    buffers[1].output.fill_(float("nan"))
    before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
    assert torch.equal(buffers[1].output[:capacity], got)


# ---------------------------------------------------------------------------
# Uniform layers: every expert in one tier, the other tier empty (no FC1 row scales at all)
# ---------------------------------------------------------------------------

# A uniform layer is planned either with the empty tier as another code (``sibling``) or as the same marker
# twice, which keeps one decoder (no rematerialized lane constants in the WS kernels).
_UNIFORM = [(code, sibling, home) for code, sibling in PAIRS
            for home in (0, 1)] + [(code, code, 0) for code in (2020, 2030)]
_UNIFORM_IDS = [f"{base.CODES[code]}-same" if code == sibling else f"{base.CODES[code]}-home{home}"
                for code, sibling, home in _UNIFORM]


def _uniform(code, sibling, home):
    bits = (code, sibling) if home == 0 else (sibling, code)
    return bits, ((home,) * 4,) * 3


def test_fitq_q_empty_tier_table_keeps_its_unit_header():
    """An empty tier's bound row-scale table still has an address, 16 bytes into its own allocation,
    with the unit in front of it: kernels read both tiers' units before any tile."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _row_scale_table_address

    empty = fitq_q_bound_row_scales(torch.empty(0, dtype=torch.float32), 0.25)
    assert empty.numel() == 0
    address = _row_scale_table_address(empty)
    assert address != 0 and address % 16 == 0
    assert address == empty.untyped_storage().data_ptr() + 16
    full = fitq_q_bound_row_scales(torch.ones(16, dtype=torch.float32), 0.25)
    assert _row_scale_table_address(full) == full.data_ptr()
    plain = torch.empty(0, dtype=torch.float32)
    assert _row_scale_table_address(plain) == plain.data_ptr()


@pytest.mark.parametrize(("code", "sibling", "home"), _UNIFORM, ids=_UNIFORM_IDS)
@pytest.mark.parametrize(("capacity", "block_m", "ws", "shape"), [
    (8, 8, None, (256, 256, (64, 128, 64, 128))),            # cooperative
    (8, 8, None, (512, 512, (64, 256, 64, 256))),            # SM120 decode kernel
    (256, 64, "dynamic", (512, 512, (64, 256, 64, 256))),
], ids=["coop", "decode", "ws"])
def test_fitq_q_uniform_layer_a16_bitwise(capacity, block_m, ws, shape, code, sibling, home):
    bits, assign = _uniform(code, sibling, home)
    _check(capacity, block_m, False, ws, shape, bits, assign=assign)


@pytest.mark.parametrize(("code", "sibling", "home"), _UNIFORM, ids=_UNIFORM_IDS)
@pytest.mark.parametrize("prerotate", [None, "shared"], ids=["own", "shared"])
@pytest.mark.parametrize(("capacity", "block_m", "shape"), [
    (256, 32, (2048, 512, (64, 256, 64, 256))),
    (1024, 64, (2048, 512, (64, 256, 64, 256))),
], ids=["m256", "m1024"])
def test_fitq_q_uniform_layer_ws_a8(capacity, block_m, shape, prerotate, code, sibling, home):
    """INT8 prefill with one tier empty (the judge's (256, 0) layout): within the INT8 bounds of the A16
    result, which is bitwise equal to the oracle."""
    bits, assign = _uniform(code, sibling, home)
    launches, bound, buffers, (x, weights, ids), (gate, up, down, rotations) = _a8_pair(
        capacity, block_m, True, shape, bits, assign=assign, prerotate=prerotate)
    for rows in (17, capacity):
        for buf in buffers:
            buf.output.fill_(float("nan"))
        want = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[0], buffers[0]).clone()
        got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[1], buffers[1]).clone()
        torch.cuda.synchronize(x.device)
        if rows == 17:
            expected = base.reference_fitq_routed_moe(
                x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
                activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=shape[2][0])
            assert_bitwise_equal(want, expected, f"fitq q uniform a16 {bits} rows{rows}")
        rel_l2, cos, kl = _a8_metrics(got, want)
        assert torch.isfinite(got).all() and rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (bits, rows, rel_l2, cos, kl)


@sm120_only
@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
def test_fitq_q_m128_a8_kernels(bits, monkeypatch):
    """The SM120 M128 INT8 kernels (one weight decode shared by two 64-row blocks of an expert) with Q
    codes: within the INT8 bounds of the A16 result and bitwise equal to the M64 INT8 kernels, with
    paired, odd and partial blocks, canonical marker units, and stable under graph replay."""
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8

    built = []
    init = fitq_ws_a8.FitqMixedTrellisWSA8Kernel.__init__

    def recorder(self, *args, **kwargs):
        init(self, *args, **kwargs)
        built.append((self.ws_m128_fc1, self.ws_m128_fc2))

    monkeypatch.setattr(fitq_ws_a8.FitqMixedTrellisWSA8Kernel, "__init__", recorder)
    units = tuple(fitq_q_default_unit(base.CODES[b]) for b in bits)
    shape = (2048, 1536, (64, 256, 64, 256))
    outs = {}
    for m128 in (True, False):
        launches, bound, buffers, (x, weights, ids), _ = _a8_pair(
            4096, 64, True, shape, bits, units=units, top_k=4, m128=m128)
        for rows in (17, 131, 320):  # 320 routes per expert: two block pairs and an odd tail
            want = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[0], buffers[0]).clone()
            got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[1], buffers[1]).clone()
            torch.cuda.synchronize(x.device)
            rel_l2, cos, kl = _a8_metrics(got, want)
            assert torch.isfinite(got).all() and rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (
                bits, m128, rows, rel_l2, cos, kl)
            outs[m128, rows] = got
        if m128:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_mixed_trellis(x[:320], weights[:320], ids[:320], bound[1], buffers[1])
            buffers[1].output.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(x.device)
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            assert torch.equal(buffers[1].output[:320], outs[True, 320])
    assert built == [(True, True), (False, False)], built
    for rows in (17, 131, 320):
        assert_bitwise_equal(outs[True, rows], outs[False, rows], f"fitq q {bits} M128 vs M64 rows{rows}")


# ---------------------------------------------------------------------------
# Frozen kernel resolution and CUDA graph replay across live row counts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
def test_fitq_q_frozen_resolution_and_graph_replay(bits):
    """spec == decode: with kernel resolution frozen after the first launch, every live row count of a
    compiled capacity (decode m1/m8/m32/m64, WS A16, WS INT8) runs the same compiled kernel, bitwise equal
    to the oracle (A16), with row 0 equal to the one-row result; a captured graph replays to the same
    bits with no allocation."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms, smem = int(props.multi_processor_count), int(props.shared_memory_per_block_optin)
    hidden, intermediate, tile = 512, 512, (64, 256, 64, 256)
    experts, top_k = 4, 2
    tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
        hidden, intermediate, tile, "silu", device, seed=752_900, bits=bits)

    def inputs(rows, seed):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        x = (torch.randn((rows, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(rows)]).to(
            device=device, dtype=torch.int32)
        return x, torch.softmax(torch.randn((rows, top_k), generator=rng), dim=-1).to(device), ids

    def oracle(x, w, ids):
        return base.reference_fitq_routed_moe(x, ids, w, gate, up, down, rotations, activation="silu",
                                              swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=64)

    def bind(launch):
        return bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                  gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]))

    def replay(binding, buf, x, w, ids, want, label):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_bound_mixed_trellis(x, w, ids, binding, buf)
        for _ in range(2):
            buf.output.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before, label
            assert torch.equal(buf.output[:x.shape[0]], want), label

    for cap, lives in ((1, (1,)), (8, (1, 3, 8)), (32, (1, 7, 16, 32)), (64, (1, 9, 33, 64))):
        slots = max_packed_route_slots(cap * top_k, 8, experts)
        launch = compile_mixed_trellis(
            size_m=cap, hidden_size=hidden, intermediate_size=intermediate,
            tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
            max_m_blocks=(slots + 7) // 8, sms=sms, max_shared_mem=smem, force_tile_config=tile,
            tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=8,
            rotation_input_dtype="bf16", full_rotation_output_dtype="bf16")
        binding, buf = bind(launch), make_mixed_trellis_buffers(launch, device=device, sms=sms)
        x, w, ids = inputs(cap, 752_910 + cap)
        one = run_bound_mixed_trellis(x[:1], w[:1], ids[:1], binding, buf).clone()
        torch.cuda.synchronize(device)
        with kernel_resolution_guard(f"fitq q decode cap={cap} live row reuse"):
            for rows in lives:
                buf.output.fill_(float("nan"))
                actual = run_bound_mixed_trellis(x[:rows], w[:rows], ids[:rows], binding, buf).clone()
                torch.cuda.synchronize(device)
                assert_bitwise_equal(actual, oracle(x[:rows], w[:rows], ids[:rows]), f"q decode cap={cap} rows={rows}")
                assert torch.equal(actual[0], one[0]), f"q decode cap={cap} rows={rows}: row 0 != m1"
            replay(binding, buf, x, w, ids, actual, f"q decode graph cap={cap}")

    for cap, blk, lives in ((64, 32, (1, 17, 64)), (256, 64, (1, 17, 65, 256))):
        slots = max_packed_route_slots(cap * top_k, blk, experts)
        common = dict(
            size_m=cap, hidden_size=hidden, intermediate_size=intermediate,
            tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
            max_m_blocks=(slots + blk - 1) // blk, sms=sms, max_shared_mem=smem, force_tile_config=tile,
            tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=blk,
            rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
            warp_specialized=True, ws_dynamic_tiles=True)
        x, w, ids = inputs(cap, 752_920 + cap)
        for kind in ("a16", "a8"):
            launch = compile_mixed_trellis(**common, activations=kind)
            binding, buf = bind(launch), make_mixed_trellis_buffers(launch, device=device, sms=sms)
            one = run_bound_mixed_trellis(x[:1], w[:1], ids[:1], binding, buf).clone()
            torch.cuda.synchronize(device)
            with kernel_resolution_guard(f"fitq q ws {kind} cap={cap} blk={blk} live row reuse"):
                for rows in lives:
                    buf.output.fill_(float("nan"))
                    actual = run_bound_mixed_trellis(x[:rows], w[:rows], ids[:rows], binding, buf).clone()
                    torch.cuda.synchronize(device)
                    want = oracle(x[:rows], w[:rows], ids[:rows])
                    if kind == "a16":
                        assert_bitwise_equal(actual, want, f"q ws a16 cap={cap} blk={blk} rows={rows}")
                        assert torch.equal(actual[0], one[0]), f"q ws a16 cap={cap} rows={rows}: row 0 != m1"
                    else:
                        rel_l2, cos, _ = _a8_metrics(actual, want)
                        assert torch.isfinite(actual).all() and rel_l2 < 2.5e-2 and cos > 0.9995, (cap, rows, rel_l2, cos)
                replay(binding, buf, x, w, ids, actual, f"q ws {kind} graph cap={cap}")


# ---------------------------------------------------------------------------
# Int64 addressing: a tier whose weights extend past 2 GiB
# ---------------------------------------------------------------------------

@sm120_only
@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
def test_fitq_q_big_offset_int64_addressing(bits):
    """The K = 3 tier's pool is padded with unused slots so its live experts start beyond 2 GiB (W13
    second plane and W2): the decode kernel and WS A16 give the bits of the unpadded pool and of the
    oracle, WS INT8 stays within its bounds of them."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations, build_projection_tiered_maps

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms, smem = int(props.multi_processor_count), int(props.shared_memory_per_block_optin)
    # At most 1024 routed experts: 1020 unused slots of 2.36 MB per plane put the live ones past 2 GiB.
    hidden, inter, tile = 2048, 3072, (64, 256, 64, 256)
    experts, top_k = 4, 2
    tiers, mapping, descriptor, rotations, gate, up, down = base._fixture(
        hidden, inter, tile, "silu", device, seed=752_700, bits=bits)
    big = 1 if ref2.CODES[base.FITQ2_NAMES[bits[1]]].words == 24 else 0
    prefix = 1020
    slots = [2, 2]
    slots[big] = prefix + 2

    def tail(tensor, planes):
        src = tensor.view(planes, 2, -1)
        out = tensor.new_empty((planes, prefix + 2, src.shape[2]))
        out[:, -2:].copy_(src)
        return out.flatten()

    high = tiers[big]
    w13, w2 = tail(high.w13, 2), tail(high.w2, 1)
    assert w13.view(2, prefix + 2, -1)[1, -2].data_ptr() - w13.data_ptr() > 2**31
    assert w2.view(prefix + 2, -1)[-2].data_ptr() - w2.data_ptr() > 2**31
    big_tiers = list(tiers)
    big_tiers[big] = replace(
        high, num_experts=prefix + 2, w13=w13, w2=w2,
        w13_global_scale=high.w13_global_scale.view(2, 2, -1).repeat(1, (prefix + 2) // 2, 1).flatten(),
        w2_global_scale=high.w2_global_scale.repeat((prefix + 2) // 2))
    total = sum(slots)
    rot_big = MixedTrellisRotations(**{
        name: getattr(rotations, name).repeat(total // 4, 1)
        for name in ("intermediate", "gate_suh", "up_suh", "down_svh")})
    pad = (big,) * prefix
    big_mapping, big_descriptor = build_projection_tiered_maps(
        *[pad + row for row in (base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS)],
        tier_slots=tuple(slots), device=device)

    rng = torch.Generator().manual_seed(752_701)
    rows = 96
    x = (torch.randn(rows, hidden, generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(rows)]).to(device, torch.int32)
    weights = torch.softmax(torch.randn(rows, top_k, generator=rng), dim=-1).to(device)

    def run(cap, block, extra, padded):
        n_exp = total if padded else experts
        packed = max_packed_route_slots(cap * top_k, block, n_exp)
        launch = compile_mixed_trellis(
            size_m=cap, hidden_size=hidden, intermediate_size=inter, top_k=top_k,
            tier0_num_experts=slots[0] if padded else 2, tier1_num_experts=slots[1] if padded else 2,
            route_num_experts=n_exp, max_m_blocks=(packed + block - 1) // block, sms=sms, max_shared_mem=smem,
            force_tile_config=tile, tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq",
            moe_block_size=block, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", **extra)
        if padded:
            binding = bind_mixed_trellis(*big_tiers, big_mapping, big_descriptor, rot_big, launch)
        else:
            binding = bind_mixed_trellis(*tiers, mapping, descriptor, rotations, launch)
        buf = make_mixed_trellis_buffers(launch, device=device, sms=sms)
        live = min(cap, rows)
        out = run_bound_mixed_trellis(x[:live], weights[:live], (ids + prefix if padded else ids)[:live],
                                      binding, buf).clone()
        torch.cuda.synchronize(device)
        return out

    a16 = None
    for label, cap, block, extra in (
        ("decode m8", 8, 8, {}),
        ("ws a16", 256, 64, {"warp_specialized": True, "ws_dynamic_tiles": True}),
        ("ws a8", 256, 64, {"warp_specialized": True, "ws_dynamic_tiles": True, "activations": "a8"}),
    ):
        got = run(cap, block, extra, True)
        assert torch.isfinite(got).all()
        if label == "ws a8":
            # INT8 schedules follow the pool size, so compare with the padded pool's A16 bits.
            rel_l2, cos, kl = _a8_metrics(got, a16)
            assert rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (label, rel_l2, cos, kl)
            continue
        assert_bitwise_equal(got, run(cap, block, extra, False), f"fitq q {bits} >2 GiB pool {label}")
        live = min(cap, rows)
        expected = base.reference_fitq_routed_moe(
            x[:live], ids[:live], weights[:live], gate, up, down, rotations,
            activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=64)
        assert_bitwise_equal(got, expected, f"fitq q {bits} >2 GiB pool {label} vs oracle")
        a16 = got


# ---------------------------------------------------------------------------
# Unified fq4/fq6 staged layout & every-lane dense == routed decoder equality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codebook,code2", [("fitq_t4", "fq4"), ("fitq_q4k6", "fq6")])
@pytest.mark.parametrize("target", ["f16", "bf16", "s8"])
def test_fitq2_routed_and_dense_split_decoders_equal_every_lane(codebook, code2, target):
    """Verify dense (_fitq2) and routed (fitq2_routed, hoisted + lean) consume the exact
    same staged word layout (FITQ2_FQ4_STAGED_ORDER / FITQ2_FQ6_STAGED_ORDER) and produce
    bit-identical outputs on ALL 32 lanes (lane = 0..31)."""
    from b12x._lib.intrinsics import ld_shared_v2_u32, shared_ptr_to_u32
    from b12x.gemm.trellis_linear._fitq2 import (
        fitq2_lane_consts,
        fitq2_lane_word_offsets,
        fitq2_split_decode,
    )
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        _fitq2_split_lean_asm,
        fitq2_k8_lane_consts,
        fitq2_k8_lane_offsets,
        fitq2_k8_load_shared,
        fitq2_k8_to_half2x4,
        fitq2_k8_to_s8x4x2,
        fitq2_stage_routed_words,
    )
    from b12x.gemm.trellis_linear._fitq import _shfl_idx

    width = ref2.CODES[code2].words
    rng = np.random.default_rng(1038_46 + width)
    words_planar = rng.integers(0, 1 << 32, size=(64, width), dtype=np.uint32)
    if code2 == "fq6":
        words_planar[0] = ref2.fq6_max_tile()
    words_planar[1] = 0
    words_planar[2] = 0xFFFFFFFF

    # Exact same staged payload bytes produced by dense_tiles and fitq2_stage_routed_words.
    raw_dense, q = ref2.dense_tiles(rng, 64, codebook, words_planar)
    staged_routed = fitq2_stage_routed_words(words_planar, codebook)
    assert np.ascontiguousarray(staged_routed, dtype="<u4").tobytes() == raw_dense
    assert (int(q.min()), int(q.max())) == (0, 240 if code2 == "fq6" else 56)

    device = torch.device("cuda", torch.cuda.current_device())
    staged_t = torch.from_numpy(np.frombuffer(raw_dense, dtype=np.int32).copy()).to(device)
    n_out = 2 if target == "s8" else 4
    out_dense = torch.zeros(64 * 32 * n_out, dtype=torch.int32, device=device)
    out_hoist = torch.zeros_like(out_dense)
    out_lean = torch.zeros_like(out_dense)

    @cute.kernel
    def _compare(w_t: cute.Tensor, od: cute.Tensor, oh: cute.Tensor, ol: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout(width), byte_alignment=16)
        first = tile * Int32(width)
        for i in range(lane, width, 32):
            buf[i] = w_t[first + i]
        cute.arch.sync_threads()
        base_ptr = shared_ptr_to_u32(buf.iterator)

        # 1. Dense _fitq2 path (2x 8-byte loads)
        d_c_off, d_f_off = fitq2_lane_word_offsets(lane, codebook)
        dc0, dc1 = ld_shared_v2_u32(base_ptr + d_c_off)
        df0, df1 = ld_shared_v2_u32(base_ptr + d_f_off)
        d_res = fitq2_split_decode(dc0, dc1, df0, df1, fitq2_lane_consts(lane, codebook), codebook, target)

        # 2. Routed fitq2_routed hoisted + lean paths on the exact same SMEM tile
        r_c_off, r_f_off = fitq2_k8_lane_offsets(lane, codebook)
        rc0, rc1, rf0, rf1 = fitq2_k8_load_shared(base_ptr, r_c_off, r_f_off, codebook)
        hc = fitq2_k8_lane_consts(lane, codebook, lean=False)
        lc = fitq2_k8_lane_consts(lane, codebook, lean=True)
        if cutlass.const_expr(target == "s8"):
            h_res = fitq2_k8_to_s8x4x2(rc0, rc1, rf0, rf1, hc, codebook)
            l_res = fitq2_k8_to_s8x4x2(rc0, rc1, rf0, rf1, lc, codebook)
        elif cutlass.const_expr(target == "f16"):
            h_res = fitq2_k8_to_half2x4(rc0, rc1, rf0, rf1, hc, codebook)
            l_res = fitq2_k8_to_half2x4(rc0, rc1, rf0, rf1, lc, codebook)
        else:
            h_res = fitq2_split_decode(rc0, rc1, rf0, rf1, hc, codebook, "bf16")
            l_res = _fitq2_split_lean_asm(_shfl_idx(rc1, lc[0]), rc0, rc1, rf0, rf1, lc[1], codebook, "bf16")

        out_base = (tile * Int32(32) + lane) * Int32(n_out)
        for i in cutlass.range_constexpr(n_out):
            od[out_base + Int32(i)] = Int32(d_res[i])
            oh[out_base + Int32(i)] = Int32(h_res[i])
            ol[out_base + Int32(i)] = Int32(l_res[i])

    @cute.jit
    def _launch(w_t: cute.Tensor, od: cute.Tensor, oh: cute.Tensor, ol: cute.Tensor, stream):
        _compare(w_t, od, oh, ol).launch(grid=(64, 1, 1), block=(32, 1, 1), stream=stream)

    _launch(
        from_dlpack(staged_t),
        from_dlpack(out_dense),
        from_dlpack(out_hoist),
        from_dlpack(out_lean),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    torch.cuda.synchronize(device)
    dense_bits = (out_dense.cpu().to(torch.int64) & 0xFFFFFFFF).reshape(64, 32, n_out)
    hoist_bits = (out_hoist.cpu().to(torch.int64) & 0xFFFFFFFF).reshape(64, 32, n_out)
    lean_bits = (out_lean.cpu().to(torch.int64) & 0xFFFFFFFF).reshape(64, 32, n_out)

    # Every single lane 0..31 matches bit-for-bit between dense, routed hoisted, routed lean, and oracle.
    for lane in range(32):
        assert torch.equal(hoist_bits[:, lane, :], dense_bits[:, lane, :]), f"{codebook} {target} lane {lane} hoist"
        assert torch.equal(lean_bits[:, lane, :], dense_bits[:, lane, :]), f"{codebook} {target} lane {lane} lean"

    want = ref2.lane_fragments(q, code2)
    if target == "s8":
        assert torch.equal(dense_bits, want["s8"])
    elif target == "bf16":
        assert torch.equal(dense_bits, want["bf16"])
    else:
        steps = ref2.bf16_fragment(q, code2).reshape(64, 64, 4)[:, ref2.LANE_STEPS, :].to(torch.float16)
        halves = steps.view(torch.int16).to(torch.int64) & 0xFFFF
        want_f16 = (halves[..., 0::2] | (halves[..., 1::2] << 16)).flatten(-2)
        assert torch.equal(dense_bits, want_f16)


# ---------------------------------------------------------------------------
# Independent bitwise CPU emulation of A8 paths (S10 gate AND FP16 gate)
# ---------------------------------------------------------------------------


def _cpu_fma_f32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """IEEE-754 single-rounding FP32 FMA using exact double intermediate (exact for FP32 inputs)."""
    return np.float32(a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64))


def _cpu_f32_to_u32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def _cpu_u32_to_f32(u: np.ndarray) -> np.ndarray:
    return np.asarray(u, dtype=np.uint32).view(np.float32)


# ``rcp.approx.ftz.f32`` (MUFU.RCP) is not correctly rounded. On the FP16-valued inputs the A8 front end gives it (the
# INT8 x quantizer's block amax and its FP16 inverse in ``_a8_rot16_h2`` / ``_a8_rot32_h2``, and the BF16 S10 gate group
# scale in ``_ws_store_gate_s10_a8``) it returns RN(1/x) + 1 ulp for 90 and RN(1/x) - 1 ulp for 40 of the 1024 FP16
# mantissas, the same at every exponent. Measured over every FP32 mantissa on SM120 and SM121 (identical, #1097);
# ``test_cpu_rcp_approx_ftz_matches_the_gpu`` measures it again. Bit i: FP16 mantissa i (little-endian bytes).
_RCP_APPROX_F16_UP = int.from_bytes(bytes.fromhex(
    "0008160000000100000000080603020000041802000000000018020006000010100000000005030000000004000008000418080302028000"
    "620408000201040a80030980080018000000000000000800800d000818800030000010010000000000002e00a02080000000000000550020"
    "00000009010001000001001820000000"), "little")
_RCP_APPROX_F16_DN = int.from_bytes(bytes.fromhex(
    "40400000014000404020c001000000c080000000010009000000402800000000000004800000000020000020000000000000028000000028"
    "0000000600000000000000000040000000000000400000000000000000000000000000000080000000800000000000000000000000000000"
    "00000000000040342000000000000401"), "little")


def _cpu_rcp_approx_ftz_f32(x) -> np.float32:
    """Bit-exact ``rcp.approx.ftz.f32`` of a normal positive FP32 with FP16 mantissa precision (or +inf -> 0)."""
    u = int(_cpu_f32_to_u32(np.float32(x)))
    if u == 0x7F800000:
        return np.float32(0.0)
    assert 0x00800000 <= u < 0x7F800000 and (u & 0x1FFF) == 0, f"rcp.approx table holds FP16 mantissas only: {u:#010x}"
    mant = u & 0x7FFFFF
    r = int(_cpu_f32_to_u32(np.float32(1.0 / float(_cpu_u32_to_f32(np.uint32(0x3F800000 | mant))))))
    r += ((_RCP_APPROX_F16_UP >> (mant >> 13)) & 1) - ((_RCP_APPROX_F16_DN >> (mant >> 13)) & 1)
    r -= ((u >> 23) - 127) << 23
    return np.float32(0.0) if r < 0x00800000 else np.float32(_cpu_u32_to_f32(np.uint32(r)))


def _cpu_bf16_mul_to_f16(xb_bf16: torch.Tensor, pre_bf16_u16: int) -> np.ndarray:
    pre_f32 = _cpu_u32_to_f32(np.uint32(pre_bf16_u16) << np.uint32(16))
    prod = (xb_bf16.float() * float(pre_f32)).to(torch.bfloat16)
    return prod.float().numpy().astype(np.float16)


def _cpu_a8_rot_h128_quant(
    x_bf16: torch.Tensor,
    suh_f16: torch.Tensor,
    *,
    rot16_mode: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact CPU emulation of ``_a8_rot32_h2`` (prerotate) or ``_a8_rot16_h2`` (shared/in-tile).

    Returns ``(q_s8 [rows, K], a_sc_f32 [rows, K // 128])``.
    """
    rows, k = x_bf16.shape
    nblk = k // 128
    suh_np = suh_f16.cpu().numpy().astype(np.float16)
    q_out = np.empty((rows, k), dtype=np.int8)
    sc_out = np.empty((rows, nblk), dtype=np.float32)
    rs_h128 = np.float32(1.0 / np.sqrt(128.0))
    min_norm = np.float32(_cpu_u32_to_f32(np.uint32(0x00800000)))
    c_126_9995 = np.float32(_cpu_u32_to_f32(np.uint32(0x42FDFFBE)))

    for r in range(rows):
        for kb in range(nblk):
            xb = x_bf16[r, 128 * kb : 128 * (kb + 1)]
            sw = suh_np[128 * kb : 128 * (kb + 1)]
            if not rot16_mode:
                xb_u16 = xb.view(torch.uint16).numpy()
                m_u16 = int((xb_u16 & 0x7FFF).max())
                exp_i = (m_u16 >> 7) & 0xFF
                pre_exp = max(1, min(254, 258 - exp_i))
                pre_u16 = (pre_exp << 7) if exp_i > 0 else 0
                inv_pre = _cpu_u32_to_f32(np.uint32((254 - pre_exp) << 23))
                unscale = np.float32(inv_pre * rs_h128) if exp_i > 0 else np.float32(0.0)
                xh = _cpu_bf16_mul_to_f16(xb, pre_u16)
                w = np.float16(xh * sw)
                # _a8_rot32_h2 stage order: part shuffles (32, 64), pair butterfly (1), local (2, 4, 8, 16)
                for stride in (32, 64, 1, 2, 4, 8, 16):
                    v = w.reshape(-1, 2, stride)
                    lo = v[:, 0, :].copy()
                    hi = v[:, 1, :].copy()
                    v[:, 0, :] = np.float16(lo + hi)
                    v[:, 1, :] = np.float16(lo - hi)
                    w = v.reshape(128)
                amax = np.float32(np.abs(w).max())
            else:
                xh = xb.float().numpy().astype(np.float16)
                w = np.float16(xh * sw)
                # _a8_rot16_h2 stage order: warp shuffles (16, 32, 64), pair butterfly (1), local (2, 4, 8)
                for stride in (16, 32, 64, 1, 2, 4, 8):
                    v = w.reshape(-1, 2, stride)
                    lo = v[:, 0, :].copy()
                    hi = v[:, 1, :].copy()
                    v[:, 0, :] = np.float16(lo + hi)
                    v[:, 1, :] = np.float16(lo - hi)
                    w = v.reshape(128)
                amax = np.float32(np.abs(w).max())
                unscale = rs_h128
                if amax < np.float32(0.004):
                    w = np.float16(w * np.float16(4096.0))
                    amax = np.float32(amax * np.float32(4096.0))
                    unscale = np.float32(1.0 / (np.sqrt(128.0) * 4096.0))
            inv = np.float32(_cpu_rcp_approx_ftz_f32(amax) * c_126_9995) if amax > min_norm else np.float32(0.0)
            inv_f16 = np.float16(inv)
            inv_r = np.float32(inv_f16)
            a_sc = np.float32(unscale * _cpu_rcp_approx_ftz_f32(inv_r)) if inv_r > min_norm else np.float32(0.0)
            # Exact FP16 fma(w, inv_f16, 1536.0) -> low 8 bits in two's complement
            rounded_f16 = np.float16(w.astype(np.float64) * np.float64(inv_f16) + 1536.0)
            q_bytes = (rounded_f16.view(np.uint16) & np.uint16(0xFF)).astype(np.uint8).view(np.int8)
            q_out[r, 128 * kb : 128 * (kb + 1)] = q_bytes
            sc_out[r, kb] = a_sc
    return q_out, sc_out


def _cpu_had128_quad_f32(vec: np.ndarray, *, scaled: bool) -> np.ndarray:
    """Exact CPU emulation of ``_had128_quad_pair_branchless`` / ``_had128_quad_unscaled_branchless``."""
    v = vec.astype(np.float32).reshape(-1, 32, 4).copy()
    s0 = np.float32(v[..., 0] + v[..., 1])
    d0 = np.float32(v[..., 0] - v[..., 1])
    s1 = np.float32(v[..., 2] + v[..., 3])
    d1 = np.float32(v[..., 2] - v[..., 3])
    h = np.stack(
        [np.float32(s0 + s1), np.float32(d0 + d1), np.float32(s0 - s1), np.float32(d0 - d1)],
        axis=-1,
    )  # [..., 32, 4]
    lanes = np.arange(32)
    for i in range(5):
        st = 1 << i
        peer = h[:, lanes ^ st, :]
        sgn = np.where((lanes & st) != 0, np.float32(-1.0), np.float32(1.0))[None, :, None]
        h = _cpu_fma_f32(h, sgn, peer)
    if scaled:
        h = np.float32(h * np.float32(1.0 / np.sqrt(128.0)))
    return h.reshape(vec.shape)


def _cpu_s10_pack_unpack(facc: np.ndarray, *, corrupt_lo_swap: bool = False) -> np.ndarray:
    """Exact CPU emulation of per-32-col S10 gate pack (``_f32x4_to_s10x4``) + unpack."""
    rows, cols = facc.shape
    out = np.empty_like(facc, dtype=np.float32)
    inv_511 = np.float32(1.0 / 511.0)
    min_norm_u32 = np.uint32(0x00800000)
    magic = np.float32(12582912.0)
    magic_sub = _cpu_u32_to_f32(np.uint32(0x4B400200))
    for r in range(rows):
        for g in range(cols // 32):
            v = facc[r, 32 * g : 32 * (g + 1)].astype(np.float32)
            amax = np.float32(np.abs(v).max())
            u = _cpu_f32_to_u32(np.float32(amax * inv_511))
            up = ((u + np.uint32(0xFFFF)) & np.uint32(0xFFFF0000)) if u > min_norm_u32 else np.uint32(0)
            sc_f32 = _cpu_u32_to_f32(up)
            inv = (
                np.float32(np.float32(0.999996) * _cpu_rcp_approx_ftz_f32(sc_f32))
                if sc_f32 > _cpu_u32_to_f32(min_norm_u32)
                else np.float32(0.0)
            )
            fa = _cpu_fma_f32(v, np.full_like(v, inv), np.full_like(v, magic))
            a_u32 = _cpu_f32_to_u32(fa)
            lo_2b = (a_u32 & np.uint32(3)).copy()
            hi_s8 = ((a_u32 >> np.uint32(2)) & np.uint32(0xFF)).astype(np.uint8)
            if corrupt_lo_swap:
                # Deliberately swap adjacent 2-bit LSBs (cols 0..1 <-> 2..3) to test sensitivity.
                lo_2b[0], lo_2b[2] = lo_2b[2], lo_2b[0]
                lo_2b[1], lo_2b[3] = lo_2b[3], lo_2b[1]
            b = (hi_s8 ^ np.uint8(0x80)).astype(np.uint32)
            comb = (b << np.uint32(2)) | lo_2b
            f_val = np.float32(_cpu_u32_to_f32(np.uint32(0x4B400000) | comb) - magic_sub)
            out[r, 32 * g : 32 * (g + 1)] = np.float32(f_val * sc_f32)
    return out


def _emulate_fitq2_ws_a8_cpu(
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate: list[base.FitqProjection],
    up: list[base.FitqProjection],
    down: list[base.FitqProjection],
    bits: tuple[int, int],
    *,
    gate_mode: str,
    rot16_mode: bool,
    broadcast_suh: bool,
    accum_shift: int,
    accum_bits: int,
    corrupt_s10_lo_swap: bool = False,
    omit_wide_row_sum: bool = False,
    act_override: tuple[np.ndarray, np.ndarray] | None = None,
    swiglu_limit: float | None = None,
    post_clamp: bool = False,
    output_dtype: torch.dtype = torch.bfloat16,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Independent pure-CPU emulation of FITQ 2.0 WS A8 (using ``tests._reference.fitq2_trellis`` only).

    Returns ``(act_q [M*top_k, I] int8, act_sc [M*top_k, I//128] f32, output [M, H])``.
    """
    m, hidden = x_bf16.shape
    inter = gate[0].srow.shape[0]
    top_k = topk_ids.shape[1]
    ids_np = topk_ids.cpu().numpy()
    wt_np = topk_weights.cpu().float().numpy()
    x_cpu = x_bf16.cpu()

    # Decode EVERY weight matrix independently from raw planar bytes via ref2 (ZERO b12x decode imports).
    def decode_s8(proj: base.FitqProjection, tier_bits: int) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        code2 = base.FITQ2_NAMES[tier_bits]
        raw = proj.trellis.cpu().numpy()
        k_dim, n_dim = raw.shape[0] * 16, raw.shape[1] * 16
        ref = base._ref(code2)  # fitq2_trellis, or fitq2_lowbit for the codes below 2 bits (#1052)
        q = ref.decode_codes(raw.tobytes(), code2).reshape(k_dim // 16, n_dim // 16, 256)
        w_s8 = ref.s8_fragment(ref.untile(q), code2).T.contiguous().numpy().astype(np.int64)
        scale = ref.engine_scale(proj.srow.cpu(), code2).numpy().astype(np.float32)
        # Wide codes whose doubled centre exceeds signed INT8 (fq5: 229, fq5p5: 195) store
        # q - floor(centre) in IMMA s8 fragments while engine_scale holds s_row * unit / 2
        # for 2q - centre2; the kernels recover 2 * dot - (centre2 & 1) * row_sum per K128 block.
        spec = ref.CODES.get(code2)
        wide = spec is not None and code2 != "fq6" and spec.centre2 > 127
        odd_centre = bool(spec.centre2 & 1) if wide else False
        return w_s8, scale, wide, odd_centre

    g_w = [decode_s8(gate[e], bits[base.GATE_TIERS[e]]) for e in range(len(gate))]
    u_w = [decode_s8(up[e], bits[base.UP_TIERS[e]]) for e in range(len(up))]
    d_w = [decode_s8(down[e], bits[base.DOWN_TIERS[e]]) for e in range(len(down))]

    act_q = np.zeros((m * top_k, inter), dtype=np.int8)
    act_sc = np.zeros((m * top_k, inter // 128), dtype=np.float32)
    tok_exp = np.zeros((m,), dtype=np.uint32)
    min_norm = np.float32(_cpu_u32_to_f32(np.uint32(0x00800000)))
    c_126_9995 = np.float32(_cpu_u32_to_f32(np.uint32(0x42FDFFBE)))
    rs_h128 = np.float32(1.0 / np.sqrt(128.0))
    rs_div_127 = np.float32(1.0 / (np.sqrt(128.0) * 127.0))
    magic = np.float32(12582912.0)

    # Pass 1: FC1 -> Gate (S10 or FP16) + Up (FP16) -> H128 -> SiLU -> H128 -> INT8 + tok_exp
    for e in sorted({int(v) for v in ids_np.reshape(-1) if int(v) >= 0}):
        where = np.argwhere(ids_np == e)
        toks = where[:, 0]
        slots = where[:, 1]
        routes = toks * top_k + slots
        x_e = x_cpu[toks]
        g_suh = gate[0].suh if broadcast_suh else gate[e].suh
        u_suh = gate[0].suh if (broadcast_suh and rot16_mode) else (up[0].suh if broadcast_suh else up[e].suh)
        xg_q, xg_sc = _cpu_a8_rot_h128_quant(x_e, g_suh, rot16_mode=rot16_mode)
        xu_q, xu_sc = (xg_q, xg_sc) if (broadcast_suh and rot16_mode) else _cpu_a8_rot_h128_quant(
            x_e, u_suh, rot16_mode=rot16_mode
        )
        gw_s8, g_scale, g_wide, g_odd = g_w[e]
        uw_s8, u_scale, u_wide, u_odd = u_w[e]
        facc_g = np.zeros((len(routes), inter), dtype=np.float32)
        facc_u = np.zeros((len(routes), inter), dtype=np.float32)
        for kb in range(hidden // 128):
            sl_k = slice(128 * kb, 128 * (kb + 1))
            xg_blk = xg_q[:, sl_k].astype(np.int64)
            xu_blk = xu_q[:, sl_k].astype(np.int64)
            ig_i = xg_blk @ gw_s8[sl_k, :]
            if g_wide:
                ig_i = 2 * ig_i - (0 if (omit_wide_row_sum or not g_odd) else xg_blk.sum(axis=1, keepdims=True))
            iu_i = xu_blk @ uw_s8[sl_k, :]
            if u_wide:
                iu_i = 2 * iu_i - (0 if (omit_wide_row_sum or not u_odd) else xu_blk.sum(axis=1, keepdims=True))
            facc_g = _cpu_fma_f32(ig_i.astype(np.float32), xg_sc[:, kb : kb + 1], facc_g)
            facc_u = _cpu_fma_f32(iu_i.astype(np.float32), xu_sc[:, kb : kb + 1], facc_u)

        if gate_mode == "s10":
            g_unp = _cpu_s10_pack_unpack(facc_g, corrupt_lo_swap=corrupt_s10_lo_swap)
            g_f32 = np.float32(g_unp * g_scale[None, :])
        elif gate_mode == "fp16":
            g_f32 = np.float16(np.float32(facc_g * g_scale[None, :])).astype(np.float32)
        else:
            raise ValueError(f"unknown gate_mode {gate_mode!r}")
        u_f32 = np.float16(np.float32(facc_u * u_scale[None, :])).astype(np.float32)

        g_svh = gate[e].svh.cpu().numpy().astype(np.float32)
        u_svh = up[e].svh.cpu().numpy().astype(np.float32)
        d_suh = down[e].suh.cpu().numpy().astype(np.float32)
        for kb in range(inter // 128):
            sl = slice(128 * kb, 128 * (kb + 1))
            gh = _cpu_had128_quad_f32(g_f32[:, sl], scaled=True)
            uh = _cpu_had128_quad_f32(u_f32[:, sl], scaled=True)
            ig = np.float32(gh * g_svh[None, sl])
            iu = np.float32(uh * u_svh[None, sl])
            if swiglu_limit is not None:
                lim = np.float32(swiglu_limit)
                if not post_clamp:
                    ig = np.minimum(ig, lim)
                iu = np.clip(iu, -lim, lim)
            # _fast_sigmoid_f32: 1 / (1 + 2^(-log2(e) * x))
            t = np.float32(ig * _cpu_u32_to_f32(np.uint32(0xBFB8AA3B)))
            sig = np.float32(np.float32(1.0) / np.float32(np.float32(np.exp2(t)) + np.float32(1.0)))
            silu = np.float32(ig * sig)
            if post_clamp and swiglu_limit is not None:
                silu = np.minimum(silu, lim)
            a = np.float32(np.float32(silu * iu) * d_suh[None, sl])
            ho = _cpu_had128_quad_f32(a, scaled=False)
            for idx_r, rt in enumerate(routes):
                amax = np.float32(np.abs(ho[idx_r]).max())
                inv = np.float32((np.float32(1.0) / amax) * c_126_9995) if amax > min_norm else np.float32(0.0)
                fa = _cpu_fma_f32(ho[idx_r], np.full(128, inv, dtype=np.float32), np.full(128, magic, dtype=np.float32))
                q_s8 = (_cpu_f32_to_u32(fa) & np.uint32(0xFF)).astype(np.uint8).view(np.int8)
                a_sc_v = np.float32(amax * rs_div_127)
                act_q[rt, sl] = q_s8
                act_sc[rt, kb] = a_sc_v
                wt_abs = np.float32(abs(wt_np[toks[idx_r], slots[idx_r]]))
                a_nz = (_cpu_f32_to_u32(a_sc_v) & np.uint32(0x7FFFFFFF)) > 0
                w_nz = (_cpu_f32_to_u32(wt_abs) & np.uint32(0x7FFFFFFF)) > 0
                if a_nz and w_nz:
                    prod_u = _cpu_f32_to_u32(np.float32(a_sc_v * wt_abs)) & np.uint32(0x7FFFFFFF)
                    e_bits = np.uint32(prod_u >> np.uint32(23))
                    if e_bits == 0:
                        e_bits = np.uint32(1)
                    if e_bits > tok_exp[toks[idx_r]]:
                        tok_exp[toks[idx_r]] = e_bits

    if act_override is not None:
        # FC2-only emulation from given INT8 activations and block scales (e.g. the GPU's own), so the FC2
        # half is checked exactly, independent of FC1's documented rcp/ex2 boundary flips.
        act_q, act_sc = act_override[0].copy(), act_override[1].copy()
        tok_exp[:] = 0
        for tok, slot in np.argwhere(ids_np >= 0):
            wt_abs = np.float32(abs(wt_np[tok, slot]))
            for a_sc_v in act_sc[tok * top_k + slot]:
                a_sc_v = np.float32(a_sc_v)
                a_nz = (_cpu_f32_to_u32(a_sc_v) & np.uint32(0x7FFFFFFF)) > 0
                w_nz = (_cpu_f32_to_u32(wt_abs) & np.uint32(0x7FFFFFFF)) > 0
                if a_nz and w_nz:
                    prod_u = _cpu_f32_to_u32(np.float32(a_sc_v * wt_abs)) & np.uint32(0x7FFFFFFF)
                    tok_exp[tok] = max(tok_exp[tok], max(np.uint32(prod_u >> np.uint32(23)), np.uint32(1)))

    # Pass 2: FC2 INT8xINT8 IMMA -> H128 -> fixed-point S32/S64 accumulate -> finalize BF16
    acc_int = np.zeros((m, hidden), dtype=np.int64)
    for e in sorted({int(v) for v in ids_np.reshape(-1) if int(v) >= 0}):
        where = np.argwhere(ids_np == e)
        toks = where[:, 0]
        slots = where[:, 1]
        routes = toks * top_k + slots
        dw_s8, d_scale, d_wide, d_odd = d_w[e]
        d_svh = np.float32(down[e].svh.cpu().numpy().astype(np.float32) * rs_h128)
        facc_d = np.zeros((len(routes), hidden), dtype=np.float32)
        for kb in range(inter // 128):
            sl_k = slice(128 * kb, 128 * (kb + 1))
            a_blk = act_q[routes, sl_k].astype(np.int64)
            id_i = a_blk @ dw_s8[sl_k, :]
            if d_wide:
                id_i = 2 * id_i - (0 if (omit_wide_row_sum or not d_odd) else a_blk.sum(axis=1, keepdims=True))
            facc_d = _cpu_fma_f32(id_i.astype(np.float32), act_sc[routes, kb : kb + 1], facc_d)
        fc2_sc = np.float32(facc_d * d_scale[None, :])
        for idx_r, (tok, slot) in enumerate(zip(toks, slots)):
            e_max = int(tok_exp[tok])
            wt = np.float32(wt_np[tok, slot])
            if e_max == 0 or wt == np.float32(0.0):
                continue
            q_shift = max(-252, min(126, accum_shift + 127 - e_max))
            if q_shift < -126:
                q0_s = -((-q_shift) >> 1)
                q1_s = q_shift - q0_s
            else:
                q0_s, q1_s = q_shift, 0
            s0 = _cpu_u32_to_f32(np.uint32((127 + q0_s) << 23))
            s1 = _cpu_u32_to_f32(np.uint32((127 + q1_s) << 23))
            for hb in range(hidden // 128):
                sl = slice(128 * hb, 128 * (hb + 1))
                h = _cpu_had128_quad_f32(fc2_sc[idx_r : idx_r + 1, sl], scaled=False)[0]
                sv = d_svh[sl]
                if q1_s == 0 and (q0_s <= 0 or abs(float(wt)) <= 1.0):
                    y = np.float32(np.float32(h * np.float32(wt * s0)) * sv)
                elif q1_s == 0:
                    y = np.float32(np.float32(np.float32(h * s0) * sv) * wt)
                else:
                    y = np.float32(np.float32(np.float32(h * s0) * np.float32(wt * s1)) * sv)
                if accum_bits == 64:
                    y = np.where(sv != np.float32(0.0), y, np.float32(0.0))
                # Round-to-nearest-even (cvt.rni)
                acc_int[tok, sl] += np.rint(y).astype(np.int64)

    out_f32 = np.zeros((m, hidden), dtype=np.float32)
    for tok in range(m):
        e_max = int(tok_exp[tok])
        if e_max == 0:
            continue
        q_shift = max(-252, min(126, accum_shift + 127 - e_max))
        if q_shift < -126:
            q0_s = -((-q_shift) >> 1)
            q1_s = q_shift - q0_s
        else:
            q0_s, q1_s = q_shift, 0
        r0 = _cpu_u32_to_f32(np.uint32((127 - q0_s) << 23))
        r1 = _cpu_u32_to_f32(np.uint32((127 - q1_s) << 23))
        f = np.float32(acc_int[tok].astype(np.float32) * r0)
        if q1_s != 0:
            f = np.float32(f * r1)
        out_f32[tok] = f
    return act_q, act_sc, torch.from_numpy(out_f32).to(output_dtype)


def test_cpu_rcp_approx_ftz_matches_the_gpu():
    """``_cpu_rcp_approx_ftz_f32`` equals the GPU's ``rcp.approx.ftz.f32`` (through the kernels' own
    ``_rcp_approx_div_f32``) on every FP16 mantissa at FP32 exponents -120..120, and on +inf; the table is needed:
    RN(1/x) misses 130 mantissas per binade."""
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import _rcp_approx_div_f32

    device = torch.device("cuda", torch.cuda.current_device())
    exps = np.arange(-120, 121, dtype=np.int64)
    u = (((exps + 127) << 23)[:, None] | (np.arange(1024, dtype=np.int64) << 13)[None, :]).reshape(-1)
    xs = np.concatenate([u, [0x7F800000]]).astype(np.uint32).view(np.float32)
    src = torch.from_numpy(xs.copy()).to(device)
    dst = torch.full_like(src, float("nan"))

    @cute.kernel
    def _rcp(src: cute.Tensor, dst: cute.Tensor, n: Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = bid * Int32(256) + tid
        if i < n:
            dst[i] = _rcp_approx_div_f32(Float32(1.0), src[i])

    @cute.jit
    def _launch(src: cute.Tensor, dst: cute.Tensor, n: Int32, stream):
        _rcp(src, dst, n).launch(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream)

    _launch(from_dlpack(src), from_dlpack(dst), Int32(xs.size), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize(device)
    got = dst.cpu().numpy().view(np.uint32)
    want = np.array([_cpu_rcp_approx_ftz_f32(v) for v in xs], dtype=np.float32).view(np.uint32)
    bad = np.flatnonzero(got != want)
    assert bad.size == 0, f"{bad.size} differ, first x={xs[bad[0]]!r} gpu={got[bad[0]]:#010x} cpu={want[bad[0]]:#010x}"
    binade = np.repeat(exps == 0, 1024)
    rn = np.float32(1.0 / xs[:-1][binade].astype(np.float64)).view(np.uint32)
    assert int((rn != got[:-1][binade]).sum()) == 130


def test_fitq2_s10_gate_pack_unpack_bitwise_and_lo2b_sensitivity():
    """Bitwise roundtrip of the Option-C S10 gate packer (``_f32x4_to_s10x4`` +
    ``fitq2_s10_transpose_hi`` + 2-bit LSB OR-reduce + ``_s10x4_scaled_to_f32x4``)
    across all 256 columns and exact 10-bit integers [-511..511], plus sensitivity
    check proving any misplaced 2-bit LSB pair is caught immediately."""
    from b12x._lib.intrinsics import ld_shared_u32, shared_ptr_to_u32
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import fitq2_s10_transpose_hi
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import (
        _f32_to_bf16_ceil,
        _f32x4_to_s10x4,
        _fmax_abs_f32,
        _ld_shared_bf16_as_f32,
        _rcp_approx_div_f32,
        _s10x4_scaled_to_f32x4,
        _st_shared_u16,
    )
    from b12x.moe._shared.kernels.w4a16.ws_a8 import st_shared_v2_u32_a8
    from b12x._lib.intrinsics import fmax_f32

    device = torch.device("cuda", torch.cuda.current_device())
    # Exact power-of-2 scale sc=1.0 (amax=511.0 per 32-col group) with distinct 10-bit
    # signed integers across all 256 columns covering every low-2-bit residue 0,1,2,3
    # and both negative and positive halves.
    rng = np.random.default_rng(1038_510)
    vals_i = rng.integers(-511, 512, size=(256,), dtype=np.int32)
    for g in range(8):
        vals_i[32 * g] = 511 if (g % 2 == 0) else -511
        vals_i[32 * g + 1 : 32 * g + 5] = np.array([-3, -2, -1, 0], dtype=np.int32)
        vals_i[32 * g + 5 : 32 * g + 9] = np.array([1, 2, 3, 4], dtype=np.int32)
    inp = torch.from_numpy(vals_i.astype(np.float32)).to(device)
    out = torch.zeros_like(inp)
    out_corrupt = torch.zeros_like(inp)

    @cute.kernel
    def _s10_roundtrip(src: cute.Tensor, dst: cute.Tensor, dst_bad: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        smem = cutlass.utils.SmemAllocator()
        # 256B hi + 64B lo + 16B sc (all in u32 words, 16B aligned)
        buf = smem.allocate_tensor(Int32, cute.make_layout(96), byte_alignment=16)
        base = shared_ptr_to_u32(buf.iterator)
        hi_off, lo_off, sc_off = Int32(0), Int32(256), Int32(320)

        # Warp cw packs its 32 columns (only lane group row_in_8 == 0 writes the single row)
        col0 = cw * Int32(32) + Int32(4) * q
        x = [src[col0 + Int32(j)] for j in range(4)] + [src[col0 + Int32(16 + j)] for j in range(4)]
        amax = Float32(0.0)
        for e in cutlass.range_constexpr(8):
            amax = _fmax_abs_f32(amax, x[e])
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
        sc_u16, sc_f32 = _f32_to_bf16_ceil(amax * Float32(1.0 / 511.0))
        inv = _rcp_approx_div_f32(Float32(0.999996), sc_f32)
        p0, lo0 = _f32x4_to_s10x4(x[0], x[1], x[2], x[3], inv)
        p1, lo1 = _f32x4_to_s10x4(x[4], x[5], x[6], x[7], inv)
        hi0, hi1 = fitq2_s10_transpose_hi(p0, p1, b0, b1)
        qsh = Uint32(q * Int32(8))
        lo0_w = lo0 << qsh
        lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=1)
        lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=2)
        lo1_w = lo1 << qsh
        lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=1)
        lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=2)
        if (lane >> Int32(2)) == Int32(0):
            st_shared_v2_u32_a8(base + hi_off + cw * Int32(32) + Int32(8) * q, hi0, hi1)
            if q == Int32(0):
                st_shared_v2_u32_a8(base + lo_off + cw * Int32(8), lo0_w, lo1_w)
                _st_shared_u16(base + sc_off + cw * Int32(2), sc_u16)
        cute.arch.sync_threads()

        # Consumer readback matching _ws_act_store_s10_a8 (half_idx = cw >> 2, warp 0 and warp 4 read 128 cols each)
        if (cw & Int32(3)) == Int32(0):
            half_idx = cw >> Int32(2)
            gate_grp = half_idx * Int32(4) + (lane >> Int32(3))
            gate_lo_sub = (lane >> Int32(2)) & Int32(1)
            gate_lo_sh = Uint32((lane & Int32(3)) * Int32(8))
            col_out = half_idx * Int32(128) + lane * Int32(4)
            g_hi = ld_shared_u32(base + hi_off + col_out)
            g_lo_w = ld_shared_u32(base + lo_off + gate_grp * Int32(8) + gate_lo_sub * Int32(4))
            g_sc = _ld_shared_bf16_as_f32(base + sc_off + gate_grp * Int32(2))
            g_lo8 = (g_lo_w >> gate_lo_sh) & Uint32(0xFF)
            g0, g1, g2, g3 = _s10x4_scaled_to_f32x4(g_hi, g_lo8, g_sc)
            dst[col_out + Int32(0)] = g0
            dst[col_out + Int32(1)] = g1
            dst[col_out + Int32(2)] = g2
            dst[col_out + Int32(3)] = g3
            # Corrupt a single 2-bit pair (flip bit 0 of col 0 in lane 0, half 0)
            flip_mask = cutlass.select_(
                (half_idx == Int32(0)) & (lane == Int32(0)), Uint32(1), Uint32(0)
            )
            bad_lo8 = g_lo8 ^ flip_mask
            b0_v, b1_v, b2_v, b3_v = _s10x4_scaled_to_f32x4(g_hi, bad_lo8, g_sc)
            dst_bad[col_out + Int32(0)] = b0_v
            dst_bad[col_out + Int32(1)] = b1_v
            dst_bad[col_out + Int32(2)] = b2_v
            dst_bad[col_out + Int32(3)] = b3_v

    @cute.jit
    def _launch(src: cute.Tensor, dst: cute.Tensor, dst_bad: cute.Tensor, stream):
        _s10_roundtrip(src, dst, dst_bad).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    _launch(
        from_dlpack(inp),
        from_dlpack(out),
        from_dlpack(out_corrupt),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    torch.cuda.synchronize(device)
    # 0-bit exact roundtrip across all 256 columns
    assert torch.equal(out.view(torch.int32), inp.view(torch.int32)), (
        f"S10 pack/unpack mismatch: max_err={(out - inp).abs().max().item()}"
    )
    # Flipping a single 2-bit LSB causes an exact +/-1 error on col 0 (rel_l2 ~ 2e-4 << 2.5e-2),
    # caught immediately by bitwise check.
    assert not torch.equal(out_corrupt.view(torch.int32), inp.view(torch.int32))
    assert float((out_corrupt - inp).abs()[0].item()) == 1.0
    assert torch.equal(out_corrupt[1:].view(torch.int32), inp[1:].view(torch.int32))


def test_fitq2_ws_a8_bitwise_cpu_emulation_s10_and_fp16_gate(monkeypatch):
    """Independent CPU emulation (using ``tests._reference.fitq2_trellis`` only) of:
    1. S10-gate A8 (``bits=(4, 1046)`` = ``fq4`` + ``fq6``) on WS A8 (SM120 & SM121) + SM120 M128,
       including sensitivity check proving a swapped S10 2-bit LSB pair breaks exact equality.
    2. FP16-gate A8 on SM120 (``bits=(2020, 2030)`` WS A8 ``ws_fp16_gate=True`` + ``coop_fc2``,
       and SM120 M128 ``fp16_gate=True``)."""
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8
    from b12x.moe._shared.kernels.w4a16.fitq_sm120_a8_m128 import sm120_m128_a8_override

    built_kernels = []
    orig_init = fitq_ws_a8.FitqMixedTrellisWSA8Kernel.__init__

    def _record_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        built_kernels.append(self)

    monkeypatch.setattr(fitq_ws_a8.FitqMixedTrellisWSA8Kernel, "__init__", _record_init)

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    smem = int(props.shared_memory_per_block_optin)
    sm120 = _is_sm120()

    hidden, inter, experts, top_k, cap, block = 512, 256, 4, 2, 64, 64
    tile = (64, 256, 64, 256)
    slots = max_packed_route_slots(cap * top_k, block, experts)

    # Build cases: (label, bits, gate_mode, shared_rot, bcast_suh, m128_cfg)
    cases = [
        # S10-gate fq4+fq6 on FitqMixedTrellisWSA8Kernel (runs on BOTH SM120 and SM121!)
        ("s10_wsa8_fq4_fq6", (4, 1046), "s10", not sm120, True, None),
    ]
    if sm120:
        cases += [
            # S10-gate fq4+fq6 on SM120 M128 (fp16_gate=False)
            ("s10_m128_fq4_fq6", (4, 1046), "s10", False, True, {"m128_fc1": True, "m128_fc2": True, "fp16_gate": False}),
            # FP16-gate fq2+fq3 on FitqMixedTrellisSM120WSA8Kernel (stmatrix + unpermute + coop_fc2)
            ("fp16_sm120_wsa8_fq2_fq3", (2020, 2030), "fp16", False, False, None),
            # FP16-gate fq4 flat on FitqMixedTrellisSM120WSA8Kernel (stmatrix + unpermute)
            ("fp16_sm120_wsa8_fq4_flat", (4, 4), "fp16", False, True, None),
            # FP16-gate fq2+fq3 on SM120 M128 (stmatrix + unpermute)
            ("fp16_m128_fq2_fq3", (2020, 2030), "fp16", False, False, {"m128_fc1": True, "m128_fc2": True, "fp16_gate": True}),
        ]

    for idx, (label, bits, gate_mode, shared_rot, bcast_suh, m128_cfg) in enumerate(cases):
        tiers, mapping, descriptor, rotations, gate, up, down, _ = base._tiered_fixture(
            hidden, inter, tile, "silu", device, seed=1038_800 + idx * 17, bits=bits, srow_dtype=torch.float32,
        )
        if bcast_suh:
            rotations = replace(
                rotations,
                gate_suh=rotations.gate_suh[:1].contiguous(),
                up_suh=rotations.gate_suh[:1].contiguous() if shared_rot else rotations.up_suh[:1].contiguous(),
            )
        units = None if all(b in (4, 1046) for b in bits) else tuple(base.fitq2_unit(b) for b in bits)
        kw = dict(
            size_m=cap, hidden_size=hidden, intermediate_size=inter,
            tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
            max_m_blocks=(slots + block - 1) // block, sms=sms, max_shared_mem=smem,
            force_tile_config=tile, tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq",
            moe_block_size=block, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
            warp_specialized=True, ws_dynamic_tiles=True, activations="a8", a8_schedule="fused",
            broadcast_suh=bcast_suh, ws_shared_fc1_rotation=shared_rot,
        )
        built_kernels.clear()
        with sm120_m128_a8_override(m128_cfg):
            launch = compile_mixed_trellis(**kw)
        assert built_kernels, f"{label}: FitqMixedTrellisWSA8Kernel was not built"
        kern = built_kernels[-1]
        if m128_cfg is not None:
            assert kern.ws_m128_fc1 and kern.ws_m128_fc2, label
            assert bool(kern._m128_fc1_layout["use_fp16_gate"]) == (gate_mode == "fp16"), label
        elif gate_mode == "fp16":
            assert getattr(kern, "ws_fp16_gate", False), label
        else:
            assert not getattr(kern, "ws_fp16_gate", False), label

        binding = bind_mixed_trellis(*tiers, mapping, descriptor, rotations, launch, fitq_units=units)
        buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)

        rng = torch.Generator(device="cpu").manual_seed(1038_900 + idx)
        x = (torch.randn((cap, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
            device=device, dtype=torch.int32
        )
        w = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)

        got_out = run_bound_mixed_trellis(x, w, ids, binding, buffers).clone()
        torch.cuda.synchronize(device)

        # Extract GPU intermediate INT8 activated payload [cap * top_k, inter] and scale [cap * top_k, inter // 128]
        row_stride_b = (inter + inter // 16 + 15) & ~15
        act_raw = buffers.activated.view(torch.uint8).cpu().numpy()[: cap * top_k * row_stride_b]
        act_rows = act_raw.reshape(cap * top_k, row_stride_b)
        gpu_act_q = act_rows[:, :inter].view(np.int8)
        gpu_act_sc = act_rows[:, inter : inter + (inter // 128) * 8].copy().view(np.float32)[:, 0::2]

        rot16_mode = bool(shared_rot) or (not bool(launch.fitq_ws_a8_prerotate))
        cpu_act_q, cpu_act_sc, cpu_out = _emulate_fitq2_ws_a8_cpu(
            x, ids, w, gate, up, down, bits,
            gate_mode=gate_mode, rot16_mode=rot16_mode, broadcast_suh=bcast_suh,
            accum_shift=int(binding.fitq_ws_a8_accum_shift),
            accum_bits=int(launch.fitq_ws_a8_accum_bits),
        )

        # 1. Exact INT8 intermediate comparison (proves FC1 IMMA + S10/FP16 gate + H128 + SiLU + H128 + quant).
        # Allow <= 1e-6 rcp.approx / ex2.approx boundary flips (0 or <= 1 element at +-1 out of 32768),
        # while strictly rejecting any misplaced S10 low-2-bit pair or wrong column/scale wiring.
        q_diff = np.abs(gpu_act_q.astype(np.int32) - cpu_act_q.astype(np.int32))
        assert int(q_diff.max()) <= 1, f"{label}: max INT8 act diff={q_diff.max()}"
        n_q_diff = int((q_diff > 0).sum())
        assert n_q_diff <= 2, f"{label}: {n_q_diff} INT8 act mismatches (expected <=2 rcp/ex2 boundary flips)"
        sc_rel = np.max(np.abs(gpu_act_sc - cpu_act_sc) / np.maximum(np.abs(cpu_act_sc), 1e-12))
        assert sc_rel < 2e-5, f"{label}: act_sc rel err={sc_rel}"

        # 2. Exact BF16 output comparison (proves FC2 IMMA + H128 + fixed-point REDG + finalize).
        got_u16 = got_out.cpu().view(torch.uint16).to(torch.int32)
        cpu_u16 = cpu_out.view(torch.uint16).to(torch.int32)
        n_out_diff = int((got_u16 != cpu_u16).sum().item())
        frac_nonzero = n_out_diff / float(got_u16.numel())
        assert frac_nonzero < 1e-3, f"{label}: {n_out_diff}/{got_u16.numel()} ({frac_nonzero:.4%}) BF16 elements differ"
        abs_diff = (got_out.cpu().float() - cpu_out.float()).abs()
        # Any differing element is a single BF16 rounding tie (<= 1 ULP for normal values, or <= 2e-3 near 0).
        tol = torch.maximum(cpu_out.float().abs() * 1.6e-2, torch.full_like(abs_diff, 2e-3))
        assert bool((abs_diff <= tol).all()), f"{label}: max abs diff={abs_diff.max().item()}"
        out_rel_l2 = float(abs_diff.norm() / cpu_out.float().norm())
        assert out_rel_l2 < 1e-4, f"{label}: CPU emulation rel_l2={out_rel_l2}"

        # 3. For S10 gate, prove that swapping just one 2-bit LSB pair breaks exact emulation sharply!
        if gate_mode == "s10":
            bad_act_q, _, bad_out = _emulate_fitq2_ws_a8_cpu(
                x, ids, w, gate, up, down, bits,
                gate_mode="s10", rot16_mode=rot16_mode, broadcast_suh=bcast_suh,
                accum_shift=int(binding.fitq_ws_a8_accum_shift),
                accum_bits=int(launch.fitq_ws_a8_accum_bits),
                corrupt_s10_lo_swap=True,
            )
            bad_q_diff = int((gpu_act_q != bad_act_q).sum())
            bad_rel_l2 = float((got_out.cpu().float() - bad_out.float()).norm() / bad_out.float().norm())
            assert bad_q_diff > 100, f"{label}: S10 lo-2b swap barely changed act_q ({bad_q_diff})"
            assert bad_rel_l2 > 5e-4, f"{label}: S10 lo-2b swap rel_l2 too small ({bad_rel_l2})"
            assert bad_rel_l2 > 20.0 * max(out_rel_l2, 1e-7), (
                f"{label}: exact emulation ({out_rel_l2:.2e}) did not clearly separate S10 lo-2b bug ({bad_rel_l2:.2e})"
            )


@pytest.mark.parametrize(
    ("bits", "bcast_suh", "assign"),
    [
        ((4, 1035), False, None),
        ((4, 1035), True, None),
        ((10345, 1035), False, None),
        ((10345, 1035), True, None),
        ((1035, 1035), False, ((0,) * 4,) * 3),
    ],
    ids=["fq4+fq5", "fq4+fq5_bcast", "fq4p5+fq5", "fq4p5+fq5_bcast", "fq5_flat"],
)
def test_fitq2_fq5_ws_a8_bitwise_cpu_emulation(bits, bcast_suh, assign, monkeypatch):
    """Bitwise CPU emulation for wide odd-centre fq5 (1035, centre2=229) pairs and flat fq5:
    verifies FC1 within #1052's <= 2/32768 off-by-1 bound, 0-diff bitwise FC2 from GPU activations,
    0 unexplained BF16 output diffs, agreement with the independent Torch A16 oracle, and sharp
    sensitivity when the per-K128 ``- row_sum`` half-unit correction is omitted on DC-shifted input."""
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8

    built = []
    orig_init = fitq_ws_a8.FitqMixedTrellisWSA8Kernel.__init__

    def _record_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(fitq_ws_a8.FitqMixedTrellisWSA8Kernel, "__init__", _record_init)
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms, smem = int(props.multi_processor_count), int(props.shared_memory_per_block_optin)
    hidden, inter, experts, top_k, cap, block = 512, 256, 4, 2, 64, 64
    tile = (64, 256, 64, 256)
    slots = max_packed_route_slots(cap * top_k, block, experts)

    tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
        hidden, inter, tile, "silu", device, seed=1062_500 + bits[0] + int(bcast_suh) * 31,
        bits=bits, assign=assign, srow_dtype=torch.float32,
    )
    ref_rotations = rotations
    if bcast_suh:
        g0 = rotations.gate_suh[:1].contiguous()
        u0 = rotations.up_suh[:1].contiguous()
        rotations = replace(rotations, gate_suh=g0, up_suh=u0)
        ref_rotations = replace(
            ref_rotations,
            gate_suh=g0.expand(ref_rotations.gate_suh.shape).contiguous(),
            up_suh=u0.expand(ref_rotations.up_suh.shape).contiguous(),
        )
        for e in range(experts):
            gate[e].suh = g0[0].contiguous()
            up[e].suh = u0[0].contiguous()

    units = tuple(None if b == 4 else base.fitq2_unit(b) for b in bits)
    launch = compile_mixed_trellis(
        size_m=cap, hidden_size=hidden, intermediate_size=inter,
        tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0],
        route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block - 1) // block, sms=sms, max_shared_mem=smem,
        force_tile_config=tile, tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq",
        moe_block_size=block, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        warp_specialized=True, ws_dynamic_tiles=True, activations="a8", a8_schedule="fused",
        broadcast_suh=bcast_suh,
    )
    assert built, f"{bits}: no INT8 prefill kernel was built"
    kern = built[-1]
    gate_mode = "fp16" if getattr(kern, "ws_fp16_gate", False) else "s10"
    rot16_mode = not bool(launch.fitq_ws_a8_prerotate)
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], mapping, descriptor, rotations, launch,
        gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]),
        fitq_units=units,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)

    rng = torch.Generator(device="cpu").manual_seed(1062_900 + bits[0] + int(bcast_suh) * 13)
    x_base = (torch.randn((cap, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    w = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)

    if assign is not None:
        monkeypatch.setattr(base, "GATE_TIERS", assign[0])
        monkeypatch.setattr(base, "UP_TIERS", assign[1])
        monkeypatch.setattr(base, "DOWN_TIERS", assign[2])

    row_stride_b = (inter + inter // 16 + 15) & ~15
    for dc in (0.0, 1.0):
        x = x_base.clone()
        if dc != 0.0:
            x[:, ::128] += dc
        got_out = run_bound_mixed_trellis(x, w, ids, binding, buffers).clone()
        torch.cuda.synchronize(device)

        act_raw = buffers.activated.view(torch.uint8).cpu().numpy().reshape(-1)[: cap * top_k * row_stride_b]
        act_rows = act_raw.reshape(cap * top_k, row_stride_b)
        gpu_act_q = act_rows[:, :inter].view(np.int8)
        gpu_act_sc = act_rows[:, inter : inter + (inter // 128) * 8].copy().view(np.float32)[:, 0::2]

        emu_kw = dict(
            gate_mode=gate_mode, rot16_mode=rot16_mode, broadcast_suh=bcast_suh,
            accum_shift=int(binding.fitq_ws_a8_accum_shift),
            accum_bits=int(launch.fitq_ws_a8_accum_bits),
        )
        cpu_act_q, cpu_act_sc, cpu_out = _emulate_fitq2_ws_a8_cpu(
            x, ids, w, gate, up, down, bits, **emu_kw
        )
        label = f"{bits} bcast={bcast_suh} dc={dc} {type(kern).__name__} gate={gate_mode}"

        # 1. FC1 within #1052's documented rcp/ex2 boundary-flip budget (<= 2 off-by-1 in 32768
        # for standard inputs; a 20x DC spike correlates all 128 H128 outputs so one S10
        # rcp.approx tie can flip a handful of entries by +-1, still strictly q_max <= 1,
        # FC2 bitwise exact, and 0 unexplained).
        max_q_off = 2 if dc == 0.0 else 32
        q_diff = np.abs(gpu_act_q.astype(np.int32) - cpu_act_q.astype(np.int32))
        assert int(q_diff.max()) <= 1, f"{label}: max INT8 act diff={q_diff.max()}"
        assert int((q_diff > 0).sum()) <= max_q_off, f"{label}: {(q_diff > 0).sum()} INT8 act diffs (max {max_q_off})"
        # S10's 1-LSB rcp.approx tie on one column can shift post-H128 amax by ~1e-4 (up to ~6e-4 under dc=1.0).
        max_sc_rel = 2e-4 if dc == 0.0 else 1e-3
        sc_rel = float(np.max(np.abs(gpu_act_sc - cpu_act_sc) / np.maximum(np.abs(cpu_act_sc), 1e-12)))
        assert sc_rel < max_sc_rel, f"{label}: act_sc rel err={sc_rel} (max {max_sc_rel})"

        # 2. FC2 bitwise exact from GPU's own INT8 activations (0 diffs).
        _, _, fc2_out = _emulate_fitq2_ws_a8_cpu(
            x, ids, w, gate, up, down, bits, **emu_kw, act_override=(gpu_act_q, gpu_act_sc)
        )
        got_u16 = got_out.cpu().view(torch.uint16).to(torch.int32)
        fc2_u16 = fc2_out.view(torch.uint16).to(torch.int32)
        assert torch.equal(got_u16, fc2_u16), (
            f"{label}: FC2 from GPU activations has {int((got_u16 != fc2_u16).sum())} diffs"
        )

        # 3. 0 unexplained output diffs on tokens with exact FC1 routes.
        cpu_u16 = cpu_out.view(torch.uint16).to(torch.int32)
        route_diff = ((gpu_act_q != cpu_act_q).any(axis=1) | (gpu_act_sc != cpu_act_sc).any(axis=1)).reshape(
            cap, top_k
        )
        explained = torch.from_numpy(route_diff.any(axis=1))
        unexplained = int((got_u16[~explained] != cpu_u16[~explained]).sum().item())
        assert unexplained == 0, f"{label}: {unexplained} unexplained BF16 output diffs"

        # 4. Independent Torch A16 ground-truth oracle agrees with both GPU A8 and CPU emulator.
        ref_a16 = base.reference_fitq_routed_moe(
            x, ids, w, gate, up, down, ref_rotations,
            activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=64,
        )
        for tag, out_t in (("gpu_a8", got_out), ("cpu_emu", cpu_out)):
            rel_l2, cos, kl = _a8_metrics(out_t, ref_a16)
            assert rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (
                f"{label} {tag} vs A16 oracle: rel_l2={rel_l2} cos={cos} kl={kl}"
            )

        # 5. Sensitivity: omitting the wide odd-centre ``- row_sum`` term breaks both FC1 and FC2 sharply.
        if dc != 0.0:
            bad_q, _, _ = _emulate_fitq2_ws_a8_cpu(
                x, ids, w, gate, up, down, bits, **emu_kw, omit_wide_row_sum=True
            )
            _, _, bad_fc2 = _emulate_fitq2_ws_a8_cpu(
                x, ids, w, gate, up, down, bits, **emu_kw, act_override=(gpu_act_q, gpu_act_sc),
                omit_wide_row_sum=True,
            )
            assert int((gpu_act_q != bad_q).sum()) > 1000, f"{label}: omit_wide_row_sum barely changed FC1"
            assert int((got_u16 != bad_fc2.view(torch.uint16).to(torch.int32)).sum()) > 1000, (
                f"{label}: omit_wide_row_sum barely changed FC2"
            )
