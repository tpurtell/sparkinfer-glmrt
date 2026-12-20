"""CPU checks of the routed INT8 FITQ 2.0 decode (#1052): its reference, route table, scratch plan, refusals and
default-off planning. The GPU half is tests/moe/test_fitq2_routed_a8_decode.py."""
from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from b12x.gemm.trellis_linear._fitq_a8_decode import A8D_SMEM_LIMIT
from b12x.moe._shared.kernels.w4a16 import fitq2_routed_a8_decode as a8r
from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis
from tests._reference import fitq2_a8_decode as a8d
from tests._reference import fitq2_lowbit as lowref
from tests._reference import fitq2_routed_a8_decode as ref
from tests._reference import fitq2_trellis as ref2

LOW = ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75")
MARKERS = {"fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175,
           "fq2": 2020, "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235, "fq4": 4, "fq4p5": 10345, "fq5": 1035,
           "fq6": 1046}
# The GPU test's fixed set: the 8 low duel pairs, one fq2 + fq3 pair, uniform fq4.
CASES = [("fq0p5", "fq2"), ("fq0p75", "fq3"), ("fq1", "fq2p5"), ("fq1p25", "fq3"), ("fq1p5", "fq2"),
         ("fq1p75", "fq2"), ("fq1p75", "fq2p5"), ("fq1p5", "fq4"), ("fq2", "fq3"), ("fq4", "fq4")]
SHAPES = [(128, 128), (256, 256), (2048, 512), (4096, 1536), (4096, 2048), (7168, 2048)]


def _frag(rng, kind: str, k: int, n: int) -> np.ndarray:
    """Random exact fragments over the code's whole q range."""
    mul, off = a8r.a8r_fragment(kind)
    qmax = (a8r.a8r_fragment_bound(kind) + off) // mul
    return (mul * rng.integers(0, qmax + 1, size=(k, n)) - off).astype(np.int64)


# ------------------------------------------------------------------------------------------------- reference
@pytest.mark.parametrize("kind", ["fq0p5", "fq1p75", "fq2", "fq4", "fq6"])
@pytest.mark.parametrize("k", [128, 512, 1152, 2048])
def test_reference_matches_dense_part_a_and_fp64(kind, k):
    """The routed reference equals dense part A's (centre 0, unit folded into the row factor) bit for bit and the
    FP64 product of its own quantised operands to FP32 rounding."""
    rng = np.random.default_rng(1052 + k)
    rows, n = 9, 48
    x = (rng.standard_normal((rows, k)) * rng.uniform(0.01, 3.0, (rows, 1))).astype(np.float16).astype(np.float32)
    x[1, :128] = 0.0          # an all-zero block: the 1e-8 floor
    x[2, 5] = 65504.0         # FP16 extremes
    frag = _frag(rng, kind, k, n)
    factor = rng.uniform(1e-6, 1e-4, n).astype(np.float32)
    got = ref.gemm(x, frag, factor)
    want = a8d.forward(x, torch.from_numpy(frag), factor, ref2.PLAIN8).astype(np.float16)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))
    a, s = ref.quantize(x)
    exact = np.einsum("rbk,bkn->rbn", a.reshape(rows, k // 128, 128).astype(np.float64),
                      frag.reshape(k // 128, 128, n).astype(np.float64))
    exact = (exact * s.astype(np.float64)[:, :, None]).sum(axis=1)
    v = ref.accumulate(a, s, frag).astype(np.float64)
    assert np.allclose(v, exact, rtol=1e-5, atol=1e-5 * np.abs(exact).max())


def test_reference_quantizer_is_round_to_nearest_even():
    x = np.zeros((1, 128), dtype=np.float32)
    x[0, :4] = [127.0, 0.5, 1.5, -2.5]  # amax 127: inv 1, ties to even
    a, s = ref.quantize(x)
    assert a[0, :4].tolist() == [127, 0, 2, -2] and s[0, 0] == np.float32(1.0)


@pytest.mark.parametrize("kind", a8r.A8R_CODES)
def test_fragments_fit_int8_and_the_magic_range(kind):
    mul, off = a8r.a8r_fragment(kind)
    bound = a8r.a8r_fragment_bound(kind)
    assert bound <= 127 and 128 * 127 * bound < 2 ** 22
    if kind in LOW:
        assert (mul, off) == (2, lowref.CODES[kind].centre2)
    elif kind == "fq6":
        assert (mul, off) == (1, 120)
    else:
        assert (mul, off) == (2, ref2.CODES[kind].centre2)


# ------------------------------------------------------------------------------------------------- host contract
def test_kinds_and_refusals():
    for kind in a8r.A8R_CODES:
        assert a8r.a8r_kind(kind) == kind
    assert a8r.a8r_kind("fitq_t4") == "fq4" and a8r.a8r_kind("fitq_q4k6") == "fq6"
    assert a8r.a8r_kind("fitq_fq0p75") == "fq0p75" and a8r.a8r_kind("fitq_q3k2p5") == "fq2p5"
    for wide in ("fq5", "fitq_q3k5", "fq5p5"):
        with pytest.raises(ValueError, match="half-unit"):
            a8r.a8r_kind(wide)
    with pytest.raises(ValueError):
        a8r.a8r_kind("plain8")
    assert a8r.a8r_tier_kinds((20050, 2020)) == ("fq0p5", "fq2")
    with pytest.raises(ValueError, match="half-unit"):
        a8r.a8r_tier_kinds((1035, 4))


@pytest.mark.parametrize("routes", [1, 2, 8, 64, 512])
@pytest.mark.parametrize(("hidden", "intermediate"), SHAPES)
def test_scratch_fits_the_a16_buffers(routes, hidden, intermediate):
    layout = a8r.a8r_scratch_layout(routes, hidden, intermediate)
    sizes = a8r.a8r_buffer_bytes(routes, hidden, intermediate)
    for name, (buf, off, nbytes) in layout.items():
        assert off + nbytes <= sizes[buf], name
        assert off % 4 == 0
    # 16-byte INT8 row loads: rows and the up plane start on 16-byte boundaries.
    assert layout["aq_up"][1] % 16 == 0 and hidden % 16 == 0 and intermediate % 16 == 0
    # FC1 inputs share no bytes with the FC1 output; the FC2 output only overwrites dead FC1 inputs.
    assert layout["fc1"][0] == "fc1"
    assert {layout[n][0] for n in ("aq_gate", "aq_up", "fc2")} == {"rotation_gate"}


@pytest.mark.parametrize("sm121", [False, True])
@pytest.mark.parametrize("capacity", [1, 8, 33, 64])
@pytest.mark.parametrize(("hidden", "intermediate"), SHAPES)
@pytest.mark.parametrize("words", [4, 14, 32, 48])
def test_route_table(sm121, capacity, hidden, intermediate, words):
    routes = a8r.a8r_routes(hidden, intermediate, max_rows=capacity, sm121=sm121, tile_words=words)
    bounds = [r[0] for r in routes]
    assert bounds == sorted(set(bounds)) and bounds[-1] >= capacity and bounds[-1] in a8r.A8R_BUCKETS
    for _, fc1, fc2 in routes:
        for k, n16, (nt, b_sub) in ((hidden, intermediate // 16, fc1), (intermediate, hidden // 16, fc2)):
            splits = (k + 1023) // 1024
            assert nt in (1, 2, 4, 8) and n16 % nt == 0
            assert b_sub in (1, 2, 4, 8) and b_sub <= min(8, k // 128)
            assert nt * splits * b_sub <= 32
            assert a8r.a8r_gemm_smem_bytes(k, nt, b_sub, words) <= A8D_SMEM_LIMIT
    # The kernel's own validation accepts every heuristic route.
    a8r.a8r_check_routes(hidden, intermediate, routes, words)


def test_routes_tile_each_gemm_by_its_own_n16_when_hidden_equals_intermediate():
    """Review #3786: with H == I, FC2 tiles its own H/16 count (never half of it, as FC1's per-projection count)."""
    routes = a8r.a8r_routes(128, 128, max_rows=48, sm121=True, tile_words=14)
    assert routes[-1][2][0] == 8  # FC2 nt = 8 over its 8 N16 tiles
    a8r.a8r_check_routes(128, 128, routes, 14)
    a8r.a8r_check_routes(128, 128, ((64, (8, 1), (8, 1)),), 32)
    with pytest.raises(ValueError, match="FC2 route"):
        a8r.a8r_check_routes(128, 128, ((64, (1, 1), (16, 1)),), 32)
    with pytest.raises(ValueError, match="FC1 route"):
        a8r.a8r_check_routes(128, 128, ((64, (16, 1), (1, 1)),), 32)


def test_timed_shape_routes_are_unchanged():
    """The per-projection FC1 count is only a validation change: the timed shapes keep their routes."""
    assert a8r.a8r_routes(2048, 512, max_rows=64, sm121=False, tile_words=32) == (
        (8, (1, 4), (1, 4)), (32, (2, 2), (2, 4)), (64, (4, 1), (4, 2)))
    assert a8r.a8r_routes(2048, 512, max_rows=64, sm121=True, tile_words=32) == (
        (8, (2, 2), (2, 4)), (32, (4, 1), (4, 2)), (64, (4, 1), (8, 1)))


def test_route_table_refuses_capacity_above_the_decode_cap():
    with pytest.raises(ValueError, match="1..64"):
        a8r.a8r_routes(2048, 512, max_rows=65)


# ------------------------------------------------------------------------------------------------- planner
_PLAN = dict(size_m=64, hidden_size=2048, intermediate_size=512, tier0_num_experts=128, tier1_num_experts=128,
             route_num_experts=256, top_k=8, max_m_blocks=128, sms=188, max_shared_mem=101376,
             force_tile_config=(64, 256, 64, 256), tier0_bits=20050, tier1_bits=2020, trellis_codebook="fitq",
             rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", moe_block_size=8)


def test_a8_decode_is_default_off():
    assert inspect.signature(compile_mixed_trellis).parameters["a8_decode"].default is False
    # Without the opt-in, INT8 on a decode plan keeps today's refusal.
    with pytest.raises(ValueError, match="warp-specialized"):
        compile_mixed_trellis(**_PLAN, activations="a8")


@pytest.mark.parametrize(("override", "match"), [
    (dict(activations="a16"), "activations='a8'"),
    (dict(warp_specialized=True), "warp_specialized"),
    (dict(size_m=65), "1..64"),
    (dict(moe_block_size=16), "moe_block_size"),
    (dict(activation="relu2"), "gated"),
    (dict(tier0_bits=1035, tier1_bits=4), "half-unit"),
    (dict(trellis_codebook="mcg", tier0_bits=3, tier1_bits=4), "FITQ"),
    (dict(direct_topk_routes=True), "direct_topk_routes"),
    (dict(broadcast_suh=True), "broadcast_suh"),
    (dict(fused_input_rotation=True), "fused_input_rotation"),
    (dict(live_rows=True), "live_rows"),
    (dict(decode_schedule="evict_first"), "decode_schedule"),
    (dict(hidden_size=2000), "multiples of 128"),
])
def test_a8_decode_refusals(override, match):
    """Every refusal fires in the planner before any kernel or device work (this runs without a GPU)."""
    plan = {**_PLAN, "activations": "a8", **override}
    with pytest.raises(ValueError, match=match):
        compile_mixed_trellis(**plan, a8_decode=True)


@pytest.mark.parametrize(("lo", "hi"), CASES)
def test_case_set_is_accepted(lo, hi):
    assert a8r.a8r_tier_kinds((MARKERS[lo], MARKERS[hi])) == (lo, hi)
