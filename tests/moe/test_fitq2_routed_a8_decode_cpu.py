"""CPU checks of the routed INT8 FITQ 2.0 decode (#1052): its reference, route table, scratch plan, refusals and
default-off planning. The GPU half is tests/moe/test_fitq2_routed_a8_decode.py."""
from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from b12x.gemm.trellis_linear._fitq_a8_decode import A8D_AMAX_FLOOR, A8D_SMEM_LIMIT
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
    # Stored-width form (fitq_stored_width) and planner markers resolve identically.
    assert a8r.a8r_tier_kinds((20050, 2)) == ("fq0p5", "fq2")
    assert a8r.a8r_tier_kinds((20150, 1046)) == ("fq1p5", "fq6")
    assert a8r.a8r_tier_kinds((20150, 6)) == ("fq1p5", "fq6")
    assert a8r.a8r_tier_kinds((2, 3)) == ("fq2", "fq3")
    assert a8r.a8r_tier_kinds((3, 4)) == ("fq3", "fq4")
    with pytest.raises(ValueError, match="half-unit"):
        a8r.a8r_tier_kinds((1035, 4))
    with pytest.raises(ValueError, match="not a FITQ 2.0 code"):
        a8r.a8r_tier_kinds((5, 4))


def test_div_by_127_ptx_emulation_exact():
    """Review #3839: CPU emulation of ``_a8r_div_by_127``'s exact PTX FMA sequence matches FP32 ``div.rn`` bit for
    bit over all 31,744 finite non-negative FP16 values, ``A8D_AMAX_FLOOR``, ``0.0``, ``+inf``, ``NaN``, and 5 full
    FP32 binades (41.9M normal floats)."""
    src = inspect.getsource(a8r._a8r_div_by_127)
    assert "0f3C010204" in src and "0fC2FE0000" in src, "emulation constants drifted from _a8r_div_by_127 PTX"
    c = np.uint32(0x3C010204).view(np.float32)
    neg127 = np.uint32(0xC2FE0000).view(np.float32)

    def emulate(x: np.ndarray) -> np.ndarray:
        q = (x * c).astype(np.float32)
        r = a8d.fma32(q, neg127, x)
        res = a8d.fma32(r, c, q)
        exp = (x.view(np.uint32) >> np.uint32(23)) & np.uint32(0xFF)
        return np.where(exp == np.uint32(255), x, res)

    # 1. All 31,744 finite non-negative FP16 values (0.0 + 1,023 subnormals + 30,720 normals up to 65504.0).
    fp16 = np.arange(0x7C00, dtype=np.uint16).view(np.float16).astype(np.float32)
    assert fp16.size == 31744
    got_fp16 = emulate(fp16)
    want_fp16 = (fp16 / np.float32(127.0)).astype(np.float32)
    assert np.array_equal(got_fp16.view(np.uint32), want_fp16.view(np.uint32))

    # 2. Special values: A8D_AMAX_FLOOR (1e-8), 0.0, +inf, and NaN payloads.
    with np.errstate(invalid="ignore"):
        specials = np.array([0.0, A8D_AMAX_FLOOR, np.inf], dtype=np.float32)
        got_sp = emulate(specials)
        want_sp = (specials / np.float32(127.0)).astype(np.float32)
        assert np.array_equal(got_sp.view(np.uint32), want_sp.view(np.uint32))

        fp16_nan = np.uint16(0x7E00).view(np.float16).astype(np.float32).view(np.uint32)
        nans = np.array([0x7FC00000, 0x7FC12345, 0x7FA00001, int(fp16_nan)], dtype=np.uint32).view(np.float32)
        got_nan = emulate(nans)
        want_nan = (nans / np.float32(127.0)).astype(np.float32)
    assert np.isnan(got_nan).all() and np.isnan(want_nan).all()
    assert np.array_equal(got_nan.view(np.uint32), nans.view(np.uint32))

    # 3. 5 full FP32 binades (all 2^23 = 8,388,608 mantissas each): 2^-101, 1e-8 floor binade, [1,2), [128,256), FLT_MAX.
    step = 1 << 19
    for exp in (26, 100, 127, 134, 254):
        base = np.uint32(exp) << np.uint32(23)
        for start in range(0, 1 << 23, step):
            x = (base | np.arange(start, start + step, dtype=np.uint32)).view(np.float32)
            got = emulate(x)
            want = (x / np.float32(127.0)).astype(np.float32)
            bad = got.view(np.uint32) != want.view(np.uint32)
            assert not bad.any(), f"exp={exp} start={start}: {int(bad.sum())} mismatches"


@pytest.mark.parametrize("is_gated", [True, False])
@pytest.mark.parametrize("routes", [1, 2, 8, 64, 512])
@pytest.mark.parametrize(("hidden", "intermediate"), SHAPES)
def test_scratch_fits_the_a16_buffers(is_gated, routes, hidden, intermediate):
    layout = a8r.a8r_scratch_layout(routes, hidden, intermediate, is_gated=is_gated)
    sizes = a8r.a8r_buffer_bytes(routes, hidden, intermediate, is_gated=is_gated)
    for name, (buf, off, nbytes) in layout.items():
        assert off + nbytes <= sizes[buf], name
        assert off % 4 == 0
    # 16-byte INT8 row loads: rows and the up plane start on 16-byte boundaries.
    assert layout["aq_up"][1] % 16 == 0 and hidden % 16 == 0 and intermediate % 16 == 0
    # FC1 inputs share no bytes with the FC1 output; the FC2 output only overwrites dead FC1 inputs.
    assert layout["fc1"][0] == "fc1"
    if is_gated:
        assert {layout[n][0] for n in ("aq_gate", "aq_up", "fc2")} == {"rotation_gate"}
    else:
        assert {layout[n][0] for n in ("aq_up", "asc_up", "fc2")} == {"rotation_gate"}
        assert {layout[n][0] for n in ("aq_act", "asc_act")} == {"activated"}
        # Ungated asc_act lives in activated (never overwritten by FC2's rotation_gate output).
        assert layout["aq_act"][1] + layout["aq_act"][2] <= layout["asc_act"][1]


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
            if b_sub == a8r.A8R_COOP_BSUB:
                assert nt in (2, 4, 8) and n16 % nt == 0
            else:
                assert nt in (1, 2, 4, 8) and n16 % nt == 0
                assert b_sub in (1, 2, 4, 8) and b_sub <= min(8, k // 128)
                assert nt * splits * b_sub <= 32
            assert a8r.a8r_gemm_smem_bytes(k, nt, b_sub, words) <= A8D_SMEM_LIMIT
    # The kernel's own validation accepts every route.
    a8r.a8r_check_routes(hidden, intermediate, routes, words)


def test_routes_tile_each_gemm_by_its_own_n16_when_hidden_equals_intermediate():
    """Review #3786: with H == I, FC2 tiles its own H/16 count (never half of it, as FC1's per-projection count)."""
    routes = a8r.a8r_routes(128, 128, max_rows=48, sm121=True, tile_words=14)
    assert routes[-1][2][0] == 8  # FC2 nt = 8 over its 8 N16 tiles
    a8r.a8r_check_routes(128, 128, routes, 14)
    a8r.a8r_check_routes(128, 128, ((64, (8, 0), (8, 0)),), 32)
    a8r.a8r_check_routes(128, 128, ((64, (8, 1), (8, 1)),), 32)
    with pytest.raises(ValueError, match="FC2 route"):
        a8r.a8r_check_routes(128, 128, ((64, (1, 1), (16, 1)),), 32)
    with pytest.raises(ValueError, match="FC1 route"):
        a8r.a8r_check_routes(128, 128, ((64, (16, 1), (1, 1)),), 32)
    with pytest.raises(ValueError, match="FC1 route"):
        a8r.a8r_check_routes(128, 128, ((64, (1, 0), (4, 0)),), 32)


def test_coop_smem_bounds_all_codes_and_widths():
    """Cooperative contiguous-N routes fit cleanly inside SMEM for every code fq0p5..fq6."""
    for nt in (2, 4, 8):
        for words in (4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 48):
            a_off, asc_off, b_off, stages, total = a8r.a8r_coop_smem_layout(nt, words)
            assert a_off == 128 and stages in (2, 3, 4)
            assert asc_off >= a_off + stages * 8 * a8r.A8R_STAGE_STRIDE
            assert b_off % 128 == 0 and b_off >= asc_off + stages * 32
            assert total <= A8D_SMEM_LIMIT
            assert (nt * words) % 4 == 0  # 16-byte aligned K16 slab for every even tile width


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
    (dict(activation="swigluoai_uninterleave"), "a8_decode supports"),
    (dict(tier0_bits=1035, tier1_bits=4), "half-unit"),
    (dict(trellis_codebook="mcg", tier0_bits=3, tier1_bits=4), "FITQ"),
    (dict(direct_topk_routes=True), "direct_topk_routes"),
    (dict(broadcast_suh=True), "broadcast_suh"),
    (dict(fused_input_rotation=True), "fused_input_rotation"),
    (dict(decode_schedule="evict_first"), "decode_schedule"),
    (dict(hidden_size=2000), "multiples of 128"),
])
def test_a8_decode_refusals(override, match):
    """Every refusal fires in the planner before any kernel or device work (this runs without a GPU)."""
    plan = {**_PLAN, "activations": "a8", **override}
    with pytest.raises(ValueError, match=match):
        compile_mixed_trellis(**plan, a8_decode=True)


@pytest.mark.parametrize("activation", ["silu", "silu_post_clamp", "situ", "relu2", "clamped_relu2"])
@pytest.mark.parametrize("live_rows", [False, True])
def test_a8_decode_validate_plan_accepts_live_rows_and_ungated(activation, live_rows):
    kinds = a8r.a8r_validate_plan(
        size_m=64, hidden_size=2048, intermediate_size=512, moe_block_size=8,
        activation=activation, activations="a8", warp_specialized=False,
        trellis_codebook="fitq", tier_bits=(20050, 2020),
        options=dict(live_rows=live_rows, direct_topk_routes=False),
    )
    assert kinds == ("fq0p5", "fq2")


@pytest.mark.parametrize(("lo", "hi"), CASES)
def test_case_set_is_accepted(lo, hi):
    assert a8r.a8r_tier_kinds((MARKERS[lo], MARKERS[hi])) == (lo, hi)
