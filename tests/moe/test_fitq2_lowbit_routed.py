"""FITQ 2.0 codes below 2 bits in the routed kernels (#1052): lane decode and paired layers, on the GPU.

Bitwise against the independent bit-serial CPU oracle ``tests/_reference/fitq2_lowbit.py`` (high codes:
``fitq2_trellis``). Tiles are random and edge streams (any U32 stream is a valid tile), not encoder output.
The pair set is the fixed duel set (#1052 design section 6); never a sweep of all combinations.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Int32
import numpy as np
import pytest
import torch

from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    bind_mixed_trellis,
    compile_mixed_trellis,
    fitq_q_default_unit,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from tests._reference import fitq2_lowbit as lowref
from tests.moe import test_fitq_q_routed_experts as q
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_fitq2_lowbit_cpu import DUEL_IDS, DUEL_PAIRS, HIGH_MARKERS, LOW_LOW_IDS, LOW_LOW_PAIRS, MARKERS
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

BITS = [(MARKERS[lo], HIGH_MARKERS[hi]) for lo, hi in DUEL_PAIRS]
LOW_LOW = [(MARKERS[lo], MARKERS[hi]) for lo, hi in LOW_LOW_PAIRS]
# fq4 and fq6 (1046) carry a static unit, every other code a runtime unit header.
STATIC_UNIT = (4, 1046)
# A low code with fq6, in both tier orders (review #3786 finding 5). prepare_trellis256_moe_weights stages the fq6
# tiles as the CuteAFD loader does (fitq2_stage_dense_words); the kernels never stage.
FQ6_PAIRS = [(MARKERS["fq1p5"], 1046), (1046, MARKERS["fq0p75"])]
FQ6_IDS = ["fq1p5+fq6", "fq6+fq0p75"]
QWEN = (2048, 512, (64, 256, 64, 256))


def _units(bits):
    return tuple(None if b in STATIC_UNIT else fitq_q_default_unit(base.CODES[b]) for b in bits)


def _check(capacity, block_m, ws, shape, bits, *, seed_salt, rows_list=None, assign=None, top_k=2,
           swiglu_limit=None):
    """Compile one paired layer at ``capacity``, run it at several live row counts and compare bitwise with the
    oracle (row 0 equal across row counts). As ``test_fitq_q_routed_experts._check``, with the tier widths taken
    from the native tile words and fq4's static unit."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    experts = len(assign[0]) if assign else 4
    tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
        hidden, intermediate, tile_config, "silu", device, seed=1_052_000 + capacity + block_m + seed_salt,
        bits=bits, assign=assign)
    units = _units(bits)
    slots = max_packed_route_slots(capacity * top_k, block_m, experts)
    launch = compile_mixed_trellis(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m, sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile_config,
        tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=block_m,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", direct_topk_routes=False,
        warp_specialized=ws is not None, ws_dynamic_tiles=ws == "dynamic", swiglu_limit=swiglu_limit)
    assert launch.fitq_q_codes == tuple(None if b in STATIC_UNIT else base.CODES[b] for b in bits)
    for projections, tier_ids in zip((gate, up, down), assign or (base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS)):
        for proj, tier in zip(projections, tier_ids):
            if units[tier] is not None:
                proj.scale = q._scale(proj, bits[tier], units[tier])
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                 gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]),
                                 fitq_units=units)
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    rng = torch.Generator(device="cpu").manual_seed(1052 + capacity + seed_salt)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)])
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    ids = ids.to(device=device, dtype=torch.int32)
    first = None
    for rows in rows_list or sorted({1, min(3, capacity), capacity // 2 + 1, capacity}):
        buffers.output.fill_(float("nan"))
        actual = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
        torch.cuda.synchronize(device)
        expected = base.reference_fitq_routed_moe(
            x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
            activation="silu", swiglu_limit=swiglu_limit, output_dtype=torch.bfloat16, tile_k=tile_config[0])
        assert_bitwise_equal(actual, expected, f"fitq low {bits} m{capacity} b{block_m} ws={ws} rows{rows}")
        if first is None:
            first = actual[0].clone()
        assert torch.equal(actual[0], first), f"fitq low {bits} m{capacity} rows{rows}: row 0 differs"
    return launch


# ------------------------------------------------------------------------------------------------- lane decode
_TARGETS = ["codes", "f16", "s8", "f16_fused", "s8_fused"]


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("name", list(MARKERS))
def test_low_lane_decode_exact(name, target):
    """Option C registers of every lane for random and edge tiles: through the routed helpers the kernels call
    (``fitq2_load_lane_codes_shared`` / ``fitq2_codes_to_half2x4`` / ``fitq2_native_s8_shared``) and through the
    fused decode with hoisted lane constants."""
    from b12x._lib.intrinsics import shared_ptr_to_u32
    from b12x.moe._shared.kernels.w4a16.fitq2_lowbit import fitq2_low_decode, fitq2_low_lane_consts
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        fitq2_codes_to_half2x4,
        fitq2_load_lane_codes_shared,
        fitq2_native_s8_shared,
    )

    code = f"fitq_{name}"
    width = lowref.CODES[name].words
    gen = torch.Generator().manual_seed(1052 + width)
    tiles = torch.cat([lowref.edge_tiles(name), lowref.random_tiles(gen, 56, name)])
    count = int(tiles.shape[0])
    frags = lowref.lane_fragments(lowref.decode_codes(tiles, name), name)
    device = torch.device("cuda", torch.cuda.current_device())
    words = tiles.to(torch.int64).to(torch.int32).reshape(-1).to(device)  # wraps to the U32 bit pattern
    n_out = 4 if target.startswith("f16") else 2
    out = torch.zeros(count * 32 * n_out, dtype=torch.int32, device=device)

    @cute.kernel
    def _decode(w_t: cute.Tensor, o_t: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout(16), byte_alignment=16)
        first = tile * Int32(width)
        if lane < Int32(width):
            buf[lane] = w_t[first + lane]
        cute.arch.sync_threads()
        tb = shared_ptr_to_u32(buf.iterator)
        if cutlass.const_expr(target == "codes"):
            regs = fitq2_load_lane_codes_shared(tb, lane, code)
        elif cutlass.const_expr(target == "f16"):
            r0, r1 = fitq2_load_lane_codes_shared(tb, lane, code)
            regs = fitq2_codes_to_half2x4(r0, r1, code)
        elif cutlass.const_expr(target == "s8"):
            regs = fitq2_native_s8_shared(tb, lane, code)
        else:
            consts = fitq2_low_lane_consts(lane, code)
            regs = fitq2_low_decode(tb, lane, consts, code, target.removesuffix("_fused"))
        for i in cutlass.range_constexpr(len(regs)):
            o_t[(tile * Int32(32) + lane) * Int32(len(regs)) + Int32(i)] = Int32(regs[i])

    @cute.jit
    def _launch(w_t: cute.Tensor, o_t: cute.Tensor, stream):
        _decode(w_t, o_t).launch(grid=(count, 1, 1), block=(32, 1, 1), stream=stream)

    _launch(from_dlpack(words), from_dlpack(out), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize(device)
    got = (out.cpu().to(torch.int64) & 0xFFFFFFFF).reshape(count, 32, n_out)
    want = frags["f16" if target.startswith("f16") else ("codes" if target == "codes" else "s8")]
    assert torch.equal(got, want.reshape(count, 32, n_out)), f"{name} {target}"


# ------------------------------------------------------------------------------------------- paired MoE layers
# Decode: the engine row counts 1..64 (capacity 64: rows 1, 2, 8, 33, 64; capacity 8: 1, 2, 5, 8).
_DECODE = [(8, (256, 256, (64, 128, 64, 128))), (64, QWEN)]


def _record_init(monkeypatch, cls):
    """Record the class names whose ``__init__`` runs (the SM120 dedicated subclass selection)."""
    selected = []
    init = cls.__init__

    def recorder(self, *args, **kwargs):
        selected.append(type(self).__name__)
        init(self, *args, **kwargs)

    monkeypatch.setattr(cls, "__init__", recorder)
    return selected


def _check_decode(monkeypatch, capacity, shape, bits, seed_salt, dedicated=True):
    from b12x.moe._shared.kernels.w4a16.fitq2_lowbit_sm120 import W4A16MixedTrellisSM120FitqLowDecode

    selected = _record_init(monkeypatch, W4A16MixedTrellisSM120FitqLowDecode)
    rows = sorted({1, min(2, capacity), min(8, capacity), capacity // 2 + 1, capacity})
    _check(capacity, 8, None, shape, bits, seed_salt=seed_salt, rows_list=rows)
    assert selected == (["W4A16MixedTrellisSM120FitqLowDecode"] if dedicated and q._is_sm120() else []), selected


@pytest.mark.parametrize("bits", BITS, ids=DUEL_IDS)
@pytest.mark.parametrize(("capacity", "shape"), _DECODE)
def test_low_pair_decode_bitwise(capacity, shape, bits, monkeypatch):
    _check_decode(monkeypatch, capacity, shape, bits, 29)


# The decode cap (m80, K64 N256 parents) and K128 four-chain, for two pairs only (xchg fq0p75 with fq3; the
# 56-byte fq1p75 tile with native fq2p5).
_EDGE_PAIRS = [(MARKERS["fq0p75"], HIGH_MARKERS["fq3"]), (MARKERS["fq1p75"], HIGH_MARKERS["fq2p5"])]
_DECODE_EDGES = [(80, (512, 512, (64, 256, 64, 256))), (32, (2048, 512, (128, 128, 128, 128)))]


@pytest.mark.parametrize("bits", _EDGE_PAIRS, ids=["fq0p75+fq3", "fq1p75+fq2p5"])
@pytest.mark.parametrize(("capacity", "shape"), _DECODE_EDGES, ids=["m80_k64", "m32_k128"])
def test_low_pair_decode_edges_bitwise(capacity, shape, bits, monkeypatch):
    _check_decode(monkeypatch, capacity, shape, bits, 41)


@pytest.mark.parametrize("bits", BITS, ids=DUEL_IDS)
def test_low_pair_ws_a16_prefill_bitwise(bits):
    _check(256, 64, "static", QWEN, bits, seed_salt=31)


@pytest.mark.parametrize("bits", BITS, ids=DUEL_IDS)
def test_low_pair_each_code_alone_decode_bitwise(bits):
    """Every expert in one tier at a time (all-low, all-high): the paired kernel serves a uniform layer of
    either code."""
    for home in (0, 1):
        tier = (home,) * 4
        _check(16, 8, None, QWEN, bits, seed_salt=37 + home, assign=(tier, tier, tier), rows_list=[1, 9, 16])


@pytest.mark.parametrize("bits", BITS, ids=DUEL_IDS)
def test_low_pair_ws_a8_prefill(bits, monkeypatch):
    """INT8 prefill: A16 bitwise vs the oracle; INT8 within the shipped bounds of it, live rows, graph replay."""
    from b12x.moe._shared.kernels.w4a16.fitq2_lowbit_sm120 import FitqMixedTrellisSM120LowWSA8Kernel

    selected = _record_init(monkeypatch, FitqMixedTrellisSM120LowWSA8Kernel)
    q._check_a8_replay(256, 64, True, None, QWEN, bits, _units(bits), torch.float16)
    assert ("FitqMixedTrellisSM120LowWSA8Kernel" in selected) == q._is_sm120(), selected


@pytest.mark.parametrize("bits", [(MARKERS["fq0p5"], 2020), (MARKERS["fq1p5"], 4)], ids=["fq0p5+fq2", "fq1p5+fq4"])
@pytest.mark.parametrize("ws_dynamic", [True, False], ids=["dynamic", "static"])
def test_low_pair_ws_a8_prefill_block32(bits, ws_dynamic, monkeypatch):
    """The 32-row route blocks of the Qwen4 m256 packages: on SM120 the subclass takes C6's non-pingpong FC2
    store there, whose super() call recursed on a subclass instance until it named its class."""
    from b12x.moe._shared.kernels.w4a16.fitq2_lowbit_sm120 import FitqMixedTrellisSM120LowWSA8Kernel

    selected = _record_init(monkeypatch, FitqMixedTrellisSM120LowWSA8Kernel)
    q._check_a8_replay(256, 32, ws_dynamic, None, QWEN, bits, _units(bits), torch.float16)
    assert ("FitqMixedTrellisSM120LowWSA8Kernel" in selected) == q._is_sm120(), selected


@pytest.mark.parametrize("bits", FQ6_PAIRS, ids=FQ6_IDS)
@pytest.mark.parametrize(("capacity", "shape"), _DECODE)
def test_low_fq6_pair_decode_bitwise(capacity, shape, bits, monkeypatch):
    _check_decode(monkeypatch, capacity, shape, bits, 43)


@pytest.mark.parametrize("bits", FQ6_PAIRS, ids=FQ6_IDS)
def test_low_fq6_pair_ws_a16_prefill_bitwise(bits):
    _check(256, 64, "static", QWEN, bits, seed_salt=47)


@pytest.mark.parametrize("bits", FQ6_PAIRS, ids=FQ6_IDS)
def test_low_fq6_pair_ws_a8_prefill(bits, monkeypatch):
    """The INT8 launch is a WS A8 kernel in both tier orders (review #3805): the SM120 low subclass, SM121's generic
    FitqMixedTrellisWSA8Kernel; recorded at the base __init__, which every WS A8 kernel runs."""
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import FitqMixedTrellisWSA8Kernel

    selected = _record_init(monkeypatch, FitqMixedTrellisWSA8Kernel)
    q._check_a8_replay(256, 64, True, None, QWEN, bits, _units(bits), torch.float16)
    want = "FitqMixedTrellisSM120LowWSA8Kernel" if q._is_sm120() else "FitqMixedTrellisWSA8Kernel"
    assert selected and set(selected) == {want}, selected


# ------------------------------------------------------------------- low+low neighbour pairs (generic kernels)
@pytest.mark.parametrize("bits", LOW_LOW, ids=LOW_LOW_IDS)
@pytest.mark.parametrize(("capacity", "shape"), _DECODE)
def test_low_low_pair_decode_bitwise(capacity, shape, bits, monkeypatch):
    _check_decode(monkeypatch, capacity, shape, bits, 53, dedicated=False)


@pytest.mark.parametrize("bits", LOW_LOW, ids=LOW_LOW_IDS)
def test_low_low_pair_ws_a16_prefill_bitwise(bits):
    _check(256, 64, "static", QWEN, bits, seed_salt=59)


@pytest.mark.parametrize("bits", LOW_LOW, ids=LOW_LOW_IDS)
def test_low_low_pair_ws_a8_prefill(bits, monkeypatch):
    """Generic WS A8 on both arches (no SM120 low+low subclass): A16 bitwise, INT8 within bounds, replay."""
    from b12x.moe._shared.kernels.w4a16.fitq2_lowbit_sm120 import FitqMixedTrellisSM120LowWSA8Kernel

    selected = _record_init(monkeypatch, FitqMixedTrellisSM120LowWSA8Kernel)
    q._check_a8_replay(256, 64, True, None, QWEN, bits, _units(bits), torch.float16)
    assert selected == [], selected


# ------------------------------------------------------------------------- flat low layers (uniform "same" form)
# C6's uniform form: the same marker in both tiers, every expert in tier 0, tier 1 one dummy slot. Two lows:
# fq0p75 (xchg mapping) and fq1p5 (split mapping).
FLAT_LOWS = [(MARKERS["fq0p75"],) * 2, (MARKERS["fq1p5"],) * 2]
FLAT_IDS = ["fq0p75-same", "fq1p5-same"]
UNIFORM = ((0,) * 4,) * 3


@pytest.mark.parametrize("bits", FLAT_LOWS, ids=FLAT_IDS)
def test_flat_low_decode_bitwise(bits, monkeypatch):
    """The SM120 decode shape of C6's uniform test (capacity 8, 512/512, N256 parents): the dedicated decode
    subclass on SM120, the cooperative kernel on SM121; bitwise vs the oracle."""
    from b12x.moe._shared.kernels.w4a16.fitq2_lowbit_sm120 import W4A16MixedTrellisSM120FitqLowDecode

    selected = _record_init(monkeypatch, W4A16MixedTrellisSM120FitqLowDecode)
    _check(8, 8, None, (512, 512, (64, 256, 64, 256)), bits, seed_salt=53, assign=UNIFORM, rows_list=[1, 2, 5, 8])
    assert selected == (["W4A16MixedTrellisSM120FitqLowDecode"] if q._is_sm120() else []), selected


@pytest.mark.parametrize("bits", FLAT_LOWS, ids=FLAT_IDS)
def test_flat_low_ws_a16_prefill_bitwise(bits):
    _check(256, 64, "dynamic", (512, 512, (64, 256, 64, 256)), bits, seed_salt=59, assign=UNIFORM)


def _check_uniform_a8(bits, capacity, block_m, shape):
    """C6's test_fitq_q_uniform_layer_ws_a8 body: INT8 within the shipped bounds of the A16 result, which is
    bitwise equal to the oracle."""
    launches, bound, buffers, (x, weights, ids), (gate, up, down, rotations) = q._a8_pair(
        capacity, block_m, True, shape, bits, assign=UNIFORM, units=_units(bits))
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
            assert_bitwise_equal(want, expected, f"flat low a16 {bits} rows{rows}")
        rel_l2, cos, kl = q._a8_metrics(got, want)
        assert torch.isfinite(got).all() and rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (bits, rows, rel_l2, cos, kl)


_FLAT_A8 = [(256, 32, (2048, 512, (64, 256, 64, 256))), (1024, 64, (2048, 512, (64, 256, 64, 256)))]


@pytest.mark.parametrize("bits", FLAT_LOWS, ids=FLAT_IDS)
@pytest.mark.parametrize(("capacity", "block_m", "shape"), _FLAT_A8, ids=["m256", "m1024"])
def test_flat_low_ws_a8(bits, capacity, block_m, shape, monkeypatch):
    from b12x.moe._shared.kernels.w4a16.fitq2_lowbit_sm120 import FitqMixedTrellisSM120LowWSA8Kernel

    selected = _record_init(monkeypatch, FitqMixedTrellisSM120LowWSA8Kernel)
    _check_uniform_a8(bits, capacity, block_m, shape)
    assert ("FitqMixedTrellisSM120LowWSA8Kernel" in selected) == q._is_sm120(), selected


@pytest.mark.parametrize("bits", FLAT_LOWS, ids=FLAT_IDS)
def test_flat_low_on_c6_base_sm120_ws_a8(bits, monkeypatch):
    """Diagnostic: C6's own FitqMixedTrellisSM120WSA8Kernel (what a flat low planned onto before the dedicated
    subclass took it) on a flat low layer, forced by hiding the low-pair rule from the planner."""
    if not q._is_sm120():
        pytest.skip("C6's base SM120 INT8 prefill kernel is SM120 only")
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8_sm120
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt

    monkeypatch.setattr(mt, "_fitq_sm120_low_pair", lambda bits: False)
    monkeypatch.setattr(mt, "_CACHE", {})
    selected = _record_init(monkeypatch, fitq_ws_a8_sm120.FitqMixedTrellisSM120WSA8Kernel)
    _check_uniform_a8(bits, 256, 32, (2048, 512, (64, 256, 64, 256)))
    assert selected == ["FitqMixedTrellisSM120WSA8Kernel"], selected


# --------------------------------------------------------------------------------- INT8 prefill, CPU emulation
@pytest.mark.parametrize("bits", [(20100, 10325), (20050, 2020)], ids=["fq1+fq2p5", "fq0p5+fq2"])
def test_low_pair_ws_a8_bitwise_cpu_emulation(bits, monkeypatch):
    """Full-layer INT8 prefill against the independent CPU emulation of C6's S10 test (low codes decoded by
    ``fitq2_lowbit``): exact INT8 intermediate (up to the documented <= 2 rcp/ex2 boundary flips) and BF16
    output equal to < 1e-3 of elements, for a V=8 and a V=16 low code, on the kernel the planner selects."""
    from dataclasses import replace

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
        hidden, inter, tile, "silu", device, seed=1_052_800 + bits[0], bits=bits, srow_dtype=torch.float32)
    units = _units(bits)
    launch = compile_mixed_trellis(
        size_m=cap, hidden_size=hidden, intermediate_size=inter, tier0_num_experts=counts[0][0],
        tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block - 1) // block, sms=sms, max_shared_mem=smem, force_tile_config=tile,
        tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=block,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", warp_specialized=True,
        ws_dynamic_tiles=True, activations="a8", a8_schedule="fused", fitq_srow_bytes=4)
    assert built, "no INT8 prefill kernel was built"
    gate_mode = "fp16" if getattr(built[-1], "ws_fp16_gate", False) else "s10"
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                 gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]),
                                 fitq_units=units)
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)
    rng = torch.Generator(device="cpu").manual_seed(1_052_900 + bits[0])
    x = (torch.randn((cap, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32)
    w = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)
    got_out = run_bound_mixed_trellis(x, w, ids, binding, buffers).clone()
    torch.cuda.synchronize(device)

    row_stride_b = (inter + inter // 16 + 15) & ~15
    act_raw = buffers.activated.view(torch.uint8).cpu().numpy()[: cap * top_k * row_stride_b]
    act_rows = act_raw.reshape(cap * top_k, row_stride_b)
    gpu_act_q = act_rows[:, :inter].view(np.int8)
    gpu_act_sc = act_rows[:, inter: inter + (inter // 128) * 8].copy().view(np.float32)[:, 0::2]
    cpu_act_q, cpu_act_sc, cpu_out = q._emulate_fitq2_ws_a8_cpu(
        x, ids, w, gate, up, down, bits, gate_mode=gate_mode, rot16_mode=not bool(launch.fitq_ws_a8_prerotate),
        broadcast_suh=False, accum_shift=int(binding.fitq_ws_a8_accum_shift),
        accum_bits=int(launch.fitq_ws_a8_accum_bits))
    label = f"{bits} {type(built[-1]).__name__} gate={gate_mode}"
    q_diff = np.abs(gpu_act_q.astype(np.int32) - cpu_act_q.astype(np.int32))
    assert int(q_diff.max()) <= 1 and int((q_diff > 0).sum()) <= 2, f"{label}: INT8 act diff {q_diff.max()}"
    sc_rel = np.max(np.abs(gpu_act_sc - cpu_act_sc) / np.maximum(np.abs(cpu_act_sc), 1e-12))
    assert sc_rel < 2e-5, f"{label}: act_sc rel err={sc_rel}"
    # FC2 exactly: the emulation's FC2 from the GPU's own INT8 activations must equal the output bitwise.
    _, _, fc2_out = q._emulate_fitq2_ws_a8_cpu(
        x, ids, w, gate, up, down, bits, gate_mode=gate_mode, rot16_mode=not bool(launch.fitq_ws_a8_prerotate),
        broadcast_suh=False, accum_shift=int(binding.fitq_ws_a8_accum_shift),
        accum_bits=int(launch.fitq_ws_a8_accum_bits), act_override=(gpu_act_q, gpu_act_sc))
    fc2_u16 = fc2_out.view(torch.uint16).to(torch.int32)
    got_u16 = got_out.cpu().view(torch.uint16).to(torch.int32)
    assert torch.equal(got_u16, fc2_u16), f"{label}: FC2 from the GPU activations: {int((got_u16 != fc2_u16).sum())} differ"
    # Full layer, split at its only FC1 -> FC2 interface (the INT8 activations + block scales): FC1 is checked
    # above within C6's documented rcp/ex2 tolerance, FC2 bitwise from the GPU's activations. No output may differ
    # without an activation difference on one of its token's routes: at the fixed-point step 2^-accum_shift
    # (accum_shift 7 here) a scale difference below 2e-5 can move outputs by a few BF16 ulps, which the former
    # whole-layer "< 1e-3 elements" bound does not survive for fq0p5's tokens.
    cpu_u16 = cpu_out.view(torch.uint16).to(torch.int32)
    route_diff = ((gpu_act_q != cpu_act_q).any(axis=1) | (gpu_act_sc != cpu_act_sc).any(axis=1)).reshape(cap, top_k)
    explained = torch.from_numpy(route_diff.any(axis=1))
    unexplained = int((got_u16[~explained] != cpu_u16[~explained]).sum().item())
    assert unexplained == 0, f"{label}: {unexplained} BF16 outputs differ on tokens whose FC1 routes are exact"
