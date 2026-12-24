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


@pytest.mark.parametrize("sm121", [False, True])
def test_coop_smem_bounds_all_codes_and_widths(sm121):
    """Cooperative contiguous-N routes (including 4w x 2 N16 + K256) fit cleanly inside SMEM for every code fq0p5..fq6."""
    for nt in (2, 4, 8):
        for words in (4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 48):
            npw, n_warps, k_step, cfg_stages = a8r.a8r_coop_config(nt, words, sm121=sm121)
            a_off, asc_off, b_off, stages, total = a8r.a8r_coop_smem_layout(nt, words, sm121=sm121)
            assert n_warps == nt // npw and stages == cfg_stages and stages in (2, 3, 4)
            assert a_off == (640 if npw == 2 else 128)
            assert asc_off >= a_off + stages * k_step * 8 * a8r.A8R_STAGE_STRIDE
            assert b_off % 128 == 0 and b_off >= asc_off + stages * k_step * 64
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


# ------------------------------------------------------------------------------------------------- #1053(n) N64-major & launch bounds
def test_a8_decode_route_min_blocks_per_mp_targets():
    """Pinned ``min_blocks_per_mp`` matches SM120/SM121 hardware occupancy targets across all 13 codes & routes."""
    from b12x.moe._shared.trellis_codebooks import trellis_tile_u32

    for c in a8r.A8R_CODES:
        tw = trellis_tile_u32(MARKERS[c])
        # Coop nt=8 (256 threads): always 3 CTAs/SM (REG <= 80).
        mb8 = a8r.a8r_route_min_blocks_per_mp(2048, 8, a8r.A8R_COOP_BSUB, (tw, tw))
        assert mb8 == 3 and a8r.a8r_route_reg_cap(mb8, 256) == 80
        # Coop nt=4 (128 threads): 7 CTAs/SM for <= fq2 (REG <= 72), 6 for fq2p5 (<= 80),
        # 5 for fq3/fq3p5/fq4p5 (<= 96), 4 for fq4/fq6 (<= 128).
        mb4 = a8r.a8r_route_min_blocks_per_mp(2048, 4, a8r.A8R_COOP_BSUB, (tw, tw))
        if tw <= 16:
            assert mb4 == 7 and a8r.a8r_route_reg_cap(mb4, 128) == 72, (c, tw, mb4)
        elif tw == 20:
            assert mb4 == 6 and a8r.a8r_route_reg_cap(mb4, 128) == 80, (c, tw, mb4)
        elif tw in (24, 28, 36):
            assert mb4 == 5 and a8r.a8r_route_reg_cap(mb4, 128) == 96, (c, tw, mb4)
        else:
            assert mb4 == 4 and a8r.a8r_route_reg_cap(mb4, 128) == 128, (c, tw, mb4)
        # Split-K q4 FC1@1 (nt=2, splits=2, b_sub=2 -> 256 threads): 3 CTAs/SM when smem fits, else 2.
        mb_sp = a8r.a8r_route_min_blocks_per_mp(2048, 2, 2, (tw, tw))
        assert mb_sp in (2, 3)
        assert a8r.a8r_route_reg_cap(mb_sp, 256) >= 80

    # Mixed pairs: max SMEM across both tiers governs residency.
    assert a8r.a8r_route_min_blocks_per_mp(2048, 4, a8r.A8R_COOP_BSUB, (4, 8)) == 7     # fq0p5 + fq1
    assert a8r.a8r_route_min_blocks_per_mp(2048, 4, a8r.A8R_COOP_BSUB, (14, 16)) == 7   # fq1p75 + fq2
    assert a8r.a8r_route_min_blocks_per_mp(2048, 4, a8r.A8R_COOP_BSUB, (14, 20)) == 6   # fq1p75 + fq2p5
    assert a8r.a8r_route_min_blocks_per_mp(2048, 4, a8r.A8R_COOP_BSUB, (32, 36)) == 4   # fq4 + fq4p5
    assert a8r.a8r_route_min_blocks_per_mp(2048, 8, a8r.A8R_COOP_BSUB, (32, 48)) == 3
    assert a8r.a8r_route_min_blocks_per_mp(2048, 2, 2, (32, 48)) == 2


@pytest.mark.parametrize(
    ("hidden", "inter", "activation", "tile_n"),
    [
        (2048, 512, "silu", 256),
        (4096, 1536, "clamped_relu2", 256),
        (5120, 1152, "silu", 128),
    ],
    ids=["qwen4", "nemo_nano_ungated", "non_pow2_h5120_i1152"],
)
@pytest.mark.parametrize("live_rows", [False, True])
def test_a8_decode_kernel_tile_order_axis_and_cache_keys(hidden, inter, activation, tile_n, live_rows):
    """W4A16MixedTrellisFitqA8Decode wires tile_order / fitq_n64_major / fitq2_routed_layout cleanly across
    gated, ungated, non-pow2, and live_rows=True shapes with zero input_major cache-key drift."""
    from b12x.moe._shared.kernels.w4a16.kernel import W4A16FusedMoeKernel

    def _mk(n_exp, bits, **kw):
        return W4A16FusedMoeKernel(
            size_m=64, hidden_size=hidden, intermediate_size=inter, num_experts=n_exp, top_k=8,
            activation=activation, apply_router_weight_on_input=False, zero_fc2_output=False,
            fc1_tile_n=tile_n, fc1_tile_k=64, fc2_tile_n=tile_n, fc2_tile_k=64,
            moe_block_size=8, max_m_blocks=64, element_dtype="fp16", weight_layout="trellis_t256",
            scale_format="e4m3_k32", w13_layout="trellis_t256_proj", trellis_bits=bits,
            trellis_codebook="fitq", mixed_fitq_row_scales=True, intermediate_rotation=True,
            full_rotation=True, rotation_input_dtype="bf16", schedule_whole_tiles=True, **kw,
        )

    k_def = a8r.W4A16MixedTrellisFitqA8Decode(
        driver=_mk(8, 20175), tier0=_mk(4, 20175), tier1=_mk(4, 10325), live_rows=live_rows,
    )
    k_in = a8r.W4A16MixedTrellisFitqA8Decode(
        driver=_mk(8, 20175, tile_order="option_c_input_major"),
        tier0=_mk(4, 20175, tile_order="input_major"),
        tier1=_mk(4, 10325, fitq_n64_major=False),
        live_rows=live_rows,
        tile_order="option_c_input_major",
        fitq_n64_major=False,
    )
    k_n64 = a8r.W4A16MixedTrellisFitqA8Decode(
        driver=_mk(8, 20175, tile_order="option_c_n64_major"),
        tier0=_mk(4, 20175, tile_order="n64_major"),
        tier1=_mk(4, 10325, fitq_n64_major=True),
        live_rows=live_rows,
        tile_order="option_c_n64_major",
        fitq_n64_major=True,
    )
    assert not k_def.fitq_n64_major and k_def.tile_order == "input_major"
    assert k_def.fitq2_routed_layout == "option_c_input_major"
    assert k_def.__cache_key__ == k_in.__cache_key__
    assert k_n64.fitq_n64_major and k_n64.tile_order == "n64_major"
    assert k_n64.fitq2_routed_layout == "option_c_n64_major"
    assert k_n64.__cache_key__ != k_in.__cache_key__
    with pytest.raises(ValueError, match="conflicting"):
        a8r.W4A16MixedTrellisFitqA8Decode(
            driver=_mk(8, 20175, tile_order="option_c_n64_major"),
            tier0=_mk(4, 20175, tile_order="option_c_n64_major"),
            tier1=_mk(4, 10325, tile_order="option_c_n64_major"),
            tile_order="option_c_n64_major",
            fitq_n64_major=False,
        )
    # Its bodies read (scale, row sum) pairs: the 4B entries are the slot classes' alone.
    assert k_def._factored_asc
    with pytest.raises(ValueError, match="row_sums=False"):
        a8r.W4A16MixedTrellisFitqA8Decode(
            driver=_mk(8, 20175), tier0=_mk(4, 20175), tier1=_mk(4, 10325), live_rows=live_rows, row_sums=False,
        )
    with pytest.raises(ValueError, match="disagrees with driver tile_order"):
        a8r.W4A16MixedTrellisFitqA8Decode(
            driver=_mk(8, 20175, tile_order="option_c_n64_major"),
            tier0=_mk(4, 20175, tile_order="option_c_n64_major"),
            tier1=_mk(4, 10325, tile_order="option_c_n64_major"),
            tile_order="option_c_input_major",
        )


@pytest.mark.parametrize("code", a8r.A8R_CODES)
@pytest.mark.parametrize(("k", "n"), [(256, 128), (512, 1152), (128, 320)])
def test_a8_decode_n64_major_coop_and_split_slab_indexing_exact(code, k, n):
    """Exact CPU byte-level proof of ``_coop_tier_tile`` (nt=2/4/8) and ``_split_tier_tile`` N64-major
    staging & consumer SMEM indexing against ``restage_fitq2_expert_n64_major`` across all 13 INT8 codes."""
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        fitq2_n64_major_tile_offset,
        restage_fitq2_expert_n64_major,
    )
    from b12x.moe._shared.trellis_codebooks import trellis_tile_u32

    tw = trellis_tile_u32(MARKERS[code])
    tb = 4 * tw
    k_tiles, n_tiles = k // 16, n // 16
    raw = np.arange(k_tiles * n_tiles * tw, dtype=np.uint32).reshape(k_tiles, n_tiles, tw)
    staged_bytes = np.ascontiguousarray(restage_fitq2_expert_n64_major(raw)).view(np.uint8).reshape(-1)
    raw_bytes = raw.view(np.uint8).reshape(k_tiles, n_tiles, tb)

    # 1. Cooperative nt=2, 4, 8 (testing every nt that divides n_tiles).
    for nt in (2, 4, 8):
        if n_tiles % nt != 0:
            continue
        cta_threads = 32 * nt
        b_slab_bytes = 8 * nt * tb
        for group in (0, n_tiles // nt - 1):
            for kb in (0, k // 128 - 1):
                smem = np.zeros(b_slab_bytes, dtype=np.uint8)
                if nt in (4, 8):
                    group_slab_bytes = 8 * 4 * tb
                    group_chunks = group_slab_bytes // 16
                    group_passes = (group_chunks + 127) // 128
                    g0_base = fitq2_n64_major_tile_offset(0, group * nt, k_tiles, n_tiles, tb)
                    ng_stride = k_tiles * 4 * tb
                    for tid in range(cta_threads):
                        g_idx = tid >> 7 if nt == 8 else 0
                        g_tid = tid & 127 if nt == 8 else tid
                        b_group_kb = g0_base + g_idx * ng_stride + g_tid * 16 + kb * group_slab_bytes
                        smem_g = g_idx * group_slab_bytes + g_tid * 16
                        for p in range(group_passes):
                            if p * 128 + g_tid < group_chunks:
                                off = p * 128 * 16
                                smem[smem_g + off : smem_g + off + 16] = staged_bytes[
                                    b_group_kb + off : b_group_kb + off + 16
                                ]
                    row_stride = 4 * tb
                    for warp in range(nt):
                        warp_off = ((warp >> 2) * group_slab_bytes + (warp & 3) * tb) if nt == 8 else warp * tb
                        for t in range(8):
                            got = smem[warp_off + t * row_stride : warp_off + t * row_stride + tb]
                            want = raw_bytes[8 * kb + t, group * nt + warp]
                            assert np.array_equal(got, want), (code, nt, group, kb, warp, t)
                else:
                    # nt == 2: single N64 group, k16 stride = 4 * tb.
                    k16_chunks = (2 * tb) // 16
                    b_total_chunks = 8 * k16_chunks
                    b_passes = (b_total_chunks + cta_threads - 1) // cta_threads
                    b_base = fitq2_n64_major_tile_offset(0, group * 2, k_tiles, n_tiles, tb) + kb * (8 * 4 * tb)
                    for tid in range(cta_threads):
                        for p in range(b_passes):
                            ch = tid + p * cta_threads
                            if ch < b_total_chunks:
                                t_row = ch // k16_chunks
                                col_ch = ch - t_row * k16_chunks
                                src = b_base + t_row * (4 * tb) + col_ch * 16
                                dst = ch * 16
                                smem[dst : dst + 16] = staged_bytes[src : src + 16]
                    for warp in range(2):
                        for t in range(8):
                            off = warp * tb + t * (2 * tb)
                            assert np.array_equal(smem[off : off + tb], raw_bytes[8 * kb + t, group * 2 + warp])

    # 1b. Cooperative nt=8 4w x 2 N16 (128 threads, 64 threads/N64-group) with K128 (k_step=1) and K256 (k_step=2).
    if n_tiles % 8 == 0:
        for k_step in (1, 2):
            if (k // 128) % k_step != 0:
                continue
            k16_rows = 8 * k_step
            group_slab_bytes = k16_rows * 4 * tb
            group_chunks = group_slab_bytes // 16
            group_passes = (group_chunks + 63) // 64
            ng_stride = k_tiles * 4 * tb
            for group in (0, n_tiles // 8 - 1):
                g0_base = fitq2_n64_major_tile_offset(0, group * 8, k_tiles, n_tiles, tb)
                for step in (0, (k // 128) // k_step - 1):
                    smem = np.zeros(2 * group_slab_bytes, dtype=np.uint8)
                    for tid in range(128):
                        g_idx = tid >> 6
                        g_tid = tid & 63
                        b_group_s = g0_base + g_idx * ng_stride + g_tid * 16 + step * group_slab_bytes
                        smem_g = g_idx * group_slab_bytes + g_tid * 16
                        for p in range(group_passes):
                            if p * 64 + g_tid < group_chunks:
                                off = p * 64 * 16
                                smem[smem_g + off : smem_g + off + 16] = staged_bytes[
                                    b_group_s + off : b_group_s + off + 16
                                ]
                    row_stride = 4 * tb
                    for warp in range(4):
                        b_warp_off = (warp >> 1) * group_slab_bytes + (warp & 1) * (2 * tb)
                        for sub_k in range(k_step):
                            for t in range(8):
                                base_off = b_warp_off + (sub_k * 8 + t) * row_stride
                                k16_idx = (step * k_step + sub_k) * 8 + t
                                assert np.array_equal(
                                    smem[base_off : base_off + tb],
                                    raw_bytes[k16_idx, group * 8 + warp * 2],
                                )
                                assert np.array_equal(
                                    smem[base_off + tb : base_off + 2 * tb],
                                    raw_bytes[k16_idx, group * 8 + warp * 2 + 1],
                                )

    # 2. Split-K per-warp N16 staging (_stage_block_split_n64).
    for n16 in (0, 3, 4, n_tiles - 1):
        n16_base = fitq2_n64_major_tile_offset(0, n16, k_tiles, n_tiles, tb)
        for kb in (0, k // 128 - 1):
            slot = np.zeros(8 * tb, dtype=np.uint8)
            blk_base = n16_base + kb * (8 * 4 * tb)
            chunk_b = 16 if tw % 4 == 0 else 8
            per_t = tb // chunk_b
            n_ch = 8 * per_t
            for lane in range(32):
                for it in range((n_ch + 31) // 32):
                    ch = lane + 32 * it
                    if ch < n_ch:
                        t_row = ch // per_t
                        w = ch - t_row * per_t
                        dst = t_row * tb + w * chunk_b
                        src = blk_base + t_row * (4 * tb) + w * chunk_b
                        slot[dst : dst + chunk_b] = staged_bytes[src : src + chunk_b]
            for t in range(8):
                assert np.array_equal(slot[t * tb : (t + 1) * tb], raw_bytes[8 * kb + t, n16])


# ------------------------------------------------------------------------------------------------- Review #4301 CPU guards
def _make_cpu_kernel_fixture(hidden: int = 2048, inter: int = 512, activation: str = "silu"):
    from b12x.moe._shared.kernels.w4a16.kernel import W4A16FusedMoeKernel

    def _mk(n_exp: int, bits: int):
        return W4A16FusedMoeKernel(
            size_m=64, hidden_size=hidden, intermediate_size=inter, num_experts=n_exp, top_k=8,
            activation=activation, apply_router_weight_on_input=False, zero_fc2_output=False,
            fc1_tile_n=256, fc1_tile_k=64, fc2_tile_n=256, fc2_tile_k=64,
            moe_block_size=8, max_m_blocks=64, element_dtype="fp16", weight_layout="trellis_t256",
            scale_format="e4m3_k32", w13_layout="trellis_t256_proj", trellis_bits=bits,
            trellis_codebook="fitq", mixed_fitq_row_scales=True, intermediate_rotation=True,
            full_rotation=True, rotation_input_dtype="bf16", schedule_whole_tiles=True,
        )

    return _mk


def test_paired_launch_shape_splitk_and_n128_bounds():
    """Review #4301 + #1054 landing regression guard (a): pins split-K launch bounds (min_blocks_per_mp=1
    for max_tw in (12, 14) i.e. fq1p5/fq1p75 and pairs capped by them; a8r_route_min_blocks_per_mp elsewhere,
    preserving 3 CTAs/SM on fq0p5/fq0p75/fq2p5/fq3/fq3p5 and unaffected pairs) and N128's 99 KiB // smem_bytes bound."""
    from b12x.moe._shared.trellis_codebooks import trellis_tile_u32

    tw = {c: int(trellis_tile_u32(MARKERS[c])) for c in a8r.A8R_CODES}
    pairs = [
        ("fq0p5", "fq1"), ("fq0p75", "fq1p25"), ("fq1", "fq1p5"), ("fq1p25", "fq1p75"),
        ("fq1p5", "fq2"), ("fq1p75", "fq2"), ("fq1p75", "fq2p5"), ("fq2", "fq3"),
        ("fq3", "fq4"), ("fq3p5", "fq4p5"), ("fq0p5", "fq2"), ("fq0p75", "fq3"),
        ("fq1", "fq2p5"), ("fq1p25", "fq3"), ("fq1p5", "fq4"), ("fq4", "fq6"),
    ]
    combos = [(c, c) for c in a8r.A8R_CODES] + pairs
    shapes = [(2048, 512), (2048, 256), (4096, 1024), (1536, 384), (6144, 1024), (4096, 1408), (4096, 2048), (768, 4096)]

    # 1. Every split-K route uses mb=1 for max_tw in (12, 14) and a8r_route_min_blocks_per_mp elsewhere.
    for sm121 in (False, True):
        for h, inter in shapes:
            for c0, c1 in combos:
                tws = (tw[c0], tw[c1])
                max_tw = max(tws)
                routes = a8r.a8r_routes(h, inter, max_rows=64, sm121=sm121, tile_words=max_tw)
                for is_fc1, idx in ((True, 1), (False, 2)):
                    k = h if is_fc1 else inter
                    for _, (nt, b_sub) in a8r.W4A16MixedTrellisFitqA8Decode._dedup_gemm_routes(routes, idx=idx):
                        thr, mb, smem = a8r.a8r_paired_launch_shape(k, nt, b_sub, tws, sm121=sm121)
                        if b_sub > 0:
                            want = 1 if max_tw in (12, 14) else a8r.a8r_route_min_blocks_per_mp(k, nt, b_sub, tws)
                            assert mb == want, (sm121, h, inter, is_fc1, c0, c1, nt, b_sub, mb, want)
                            assert thr == 32 * nt * ((k + 1023) // 1024) * b_sub
                            if not sm121 and is_fc1 and (h, inter) in ((2048, 512), (2048, 256)):
                                exp_qwen = 1 if max_tw in (12, 14) else (3 if max_tw <= 28 else 2)
                                assert mb == exp_qwen, (h, inter, c0, c1, mb, exp_qwen)
                            if not sm121 and is_fc1 and (h, inter) == (4096, 1024):
                                exp_glmf2 = 1 if max_tw in (12, 14) else (3 if max_tw <= 36 else 2)
                                assert mb == exp_glmf2, (c0, c1, mb, exp_glmf2)
                            if not sm121 and is_fc1 and (h, inter) == (6144, 1024):
                                exp_6k = 1 if max_tw in (12, 14) else (2 if max_tw <= 36 else 3)
                                assert mb == exp_6k, (c0, c1, mb, exp_6k)

    # 2a. #1054 landing split-K fix: fq1p5, fq1p75, fq1+fq1p5, fq1p25+fq1p75 get mb=1 on qwen/qwen2/glmf2.
    for k, nt, b_sub in ((2048, 2, 2), (4096, 2, 1)):
        for c0, c1 in (
            ("fq1p5", "fq1p5"), ("fq1p75", "fq1p75"), ("fq1", "fq1p5"), ("fq1p25", "fq1p75"),
        ):
            thr, mb, _ = a8r.a8r_paired_launch_shape(k, nt, b_sub, (tw[c0], tw[c1]), sm121=False)
            assert (thr, mb) == (256, 1), (k, c0, c1, thr, mb)

    # 2b. Preserved split-K bound=3 on fq0p5, fq0p75 (+7.5% gain), fq1, fq1p25, fq2, fq2p5/fq3/fq3p5,
    # and all unaffected pairs (including fq1p5+fq2, fq1p75+fq2, fq1p75+fq2p5, fq2+fq3, etc.).
    for c0, c1 in (
        ("fq0p5", "fq0p5"), ("fq0p75", "fq0p75"), ("fq1", "fq1"), ("fq1p25", "fq1p25"),
        ("fq2", "fq2"), ("fq2p5", "fq2p5"), ("fq3", "fq3"), ("fq3p5", "fq3p5"),
        ("fq0p5", "fq1"), ("fq0p75", "fq1p25"), ("fq1p5", "fq2"), ("fq1p75", "fq2"),
        ("fq1p75", "fq2p5"), ("fq2", "fq3"), ("fq0p75", "fq3"), ("fq1", "fq2p5"), ("fq1p25", "fq3"),
    ):
        _, mb, _ = a8r.a8r_paired_launch_shape(2048, 2, 2, (tw[c0], tw[c1]), sm121=False)
        assert mb == 3, (c0, c1, mb)
        # Slots helper a8r_route_min_blocks_per_mp itself stays untouched (3 for max_tw <= 28).
        assert a8r.a8r_route_min_blocks_per_mp(2048, 2, 2, (tw[c0], tw[c1])) == 3

    # Slots helper stays 3 even on fq1p5/fq1p75/fq1+fq1p5/fq1p25+fq1p75 (only paired launch shape uses mb=1).
    for c0, c1 in (("fq1p5", "fq1p5"), ("fq1p75", "fq1p75"), ("fq1", "fq1p5"), ("fq1p25", "fq1p75")):
        assert a8r.a8r_route_min_blocks_per_mp(2048, 2, 2, (tw[c0], tw[c1])) == 3

    # Spark (sm121=True) never routes qwen/qwen2/glmf/glmf2 to split-K.
    for h, inter in ((2048, 512), (2048, 256), (4096, 2048), (4096, 1024)):
        for c0, c1 in combos:
            routes = a8r.a8r_routes(h, inter, max_rows=64, sm121=True, tile_words=max(tw[c0], tw[c1]))
            assert all(f1[1] == a8r.A8R_COOP_BSUB and f2[1] == a8r.A8R_COOP_BSUB for _, f1, f2 in routes)

    # 3. N128 coop restores Round 1's 99 KiB // smem_bytes bound (5 CTAs/SM -> 96-reg cap on fq1, fq1p75, etc.).
    for c0, c1 in (("fq1", "fq1"), ("fq1p75", "fq1p75"), ("fq0p5", "fq1"), ("fq1", "fq1p5")):
        thr, mb, smem = a8r.a8r_paired_launch_shape(2048, 8, a8r.A8R_COOP_BSUB, (tw[c0], tw[c1]), sm121=False)
        assert (thr, mb) == (128, 5) and a8r.a8r_route_reg_cap(mb, thr) == 96, (c0, c1, thr, mb, smem)
    for c0, c1 in (("fq1", "fq1"), ("fq0p5", "fq1")):
        thr, mb, smem = a8r.a8r_paired_launch_shape(2048, 8, a8r.A8R_COOP_BSUB, (tw[c0], tw[c1]), sm121=True)
        assert (thr, mb) == (128, 5) and a8r.a8r_route_reg_cap(mb, thr) == 96, (c0, c1, thr, mb, smem)
    # Odd-nkb FC2 (I=384, nkb=3 -> k_step=1) for fq1p25+fq1p75 restores 5 CTAs/SM too.
    thr, mb, _ = a8r.a8r_paired_launch_shape(384, 8, a8r.A8R_COOP_BSUB, (tw["fq1p25"], tw["fq1p75"]), sm121=False)
    assert (thr, mb) == (128, 5)

    # 4. _launch_one_gemm wires a8r_paired_launch_shape for both coop and split-K (never hardcodes min_blocks=1).
    launch_src = inspect.getsource(a8r.W4A16MixedTrellisFitqA8Decode._launch_one_gemm)
    assert "a8r_paired_launch_shape" in launch_src
    assert "min_blocks_per_mp=min_blocks" in launch_src
    assert "min_blocks_per_mp=1" not in launch_src


def test_slot_bounds_stay_isolated_from_paired_layout():
    """Review #4301 regression guard (b): slot bounds & SMEM layouts come strictly from the 1-warp-per-N16
    slot model, never from the paired 4w x 2 N16 layout. Classes L, M and H keep 4 B per block; class X has the row
    sum of fq5 and fq5p5 beside the scale, 8 B."""
    from b12x.moe._shared.kernels.w4a16 import fitq2_slots_a8_decode as a8s
    from b12x.moe._shared.trellis_codebooks import trellis_tile_u32

    _mk = _make_cpu_kernel_fixture(2048, 512)
    paired = a8r.W4A16MixedTrellisFitqA8Decode(driver=_mk(8, 20050), tier0=_mk(4, 20050), tier1=_mk(4, 20100))
    assert paired._factored_asc is True
    assert paired.layout["asc_up"] - paired.layout["asc_gate"] == paired.capacity_routes * paired.nkb_h * 8

    for cls in a8s.A8S_CLASS_ORDER:
        menu_tiers = tuple(_mk(4, m) for m in a8s.a8s_class_menu(cls))
        slots = a8s.W4A16MixedTrellisFitqA8DecodeSlots(
            driver=_mk(8, a8s.a8s_class_menu(cls)[-1]),
            menu_tiers=menu_tiers,
            slot_class=cls,
            sm121=False,
        )
        assert slots._factored_asc is (cls == "X")
        entry = 8 if cls == "X" else 4
        assert slots.layout["asc_up"] - slots.layout["asc_gate"] == slots.capacity_routes * slots.nkb_h * entry
        # Every cooperative slot route uses 32 * nt threads (1 warp/N16) and the 1-warp-per-N16 launch bound.
        for (is_fc1, nt, b_sub), plan in slots.route_plans.items():
            if b_sub == a8r.A8R_COOP_BSUB:
                assert plan.threads == 32 * nt
            expected_ctas = a8s.a8s_route_ctas(
                cls, 2048 if is_fc1 else 512, nt, b_sub, sm121=False, gated=True, is_fc1=is_fc1
            )
            assert plan.ctas == expected_ctas

    # Exact equality between a8s_coop_layout and _a8r_legacy_coop_smem_bytes, and divergence from paired layout.
    for c in a8r.A8R_CODES:
        tw = int(trellis_tile_u32(MARKERS[c]))
        for nt in (2, 4, 8):
            st = a8r.a8r_coop_stages(nt, tw)
            assert a8s.a8s_coop_layout(nt, tw, st)[4] == a8r._a8r_legacy_coop_smem_bytes(nt, tw)
        # Paired coop nt=8 uses 128 threads (4w x 2 N16) & mb in (3, 4, 5), while slots stays at 256 thr & mb=3.
        p_thr, p_mb, p_smem = a8r.a8r_paired_launch_shape(2048, 8, a8r.A8R_COOP_BSUB, (tw, tw), sm121=False)
        s_mb = a8r.a8r_route_min_blocks_per_mp(2048, 8, a8r.A8R_COOP_BSUB, (tw, tw))
        assert p_thr == 128 and s_mb == 3 and p_smem != a8r._a8r_legacy_coop_smem_bytes(8, tw)
        # On <= fq2 coop nt=4, slots keeps the 7-CTA (72-reg) bound while paired keeps R1's 6-CTA bound.
        if tw <= 16:
            assert a8r.a8r_route_min_blocks_per_mp(2048, 4, a8r.A8R_COOP_BSUB, (tw, tw)) == 7
            assert a8r.a8r_paired_launch_shape(2048, 4, a8r.A8R_COOP_BSUB, (tw, tw), sm121=False)[1] == 6


def test_cache_key_includes_code_constants(monkeypatch):
    """Review #4301 regression guard (c): mutating FITQ_K0, FITQ_K1, FITQ2_LOW_CODES, or FITQ2_CODES
    changes __cache_key__ on both paired and slot decode kernels."""
    from b12x.gemm.trellis_linear import _fitq as fitq_mod
    from b12x.gemm.trellis_linear import _fitq2 as fitq2_mod
    from b12x.moe._shared.kernels.w4a16 import fitq2_lowbit as lb
    from b12x.moe._shared.kernels.w4a16 import fitq2_slots_a8_decode as a8s

    _mk = _make_cpu_kernel_fixture(2048, 512)

    def _paired_key(b0: int, b1: int):
        return a8r.W4A16MixedTrellisFitqA8Decode(
            driver=_mk(8, b0), tier0=_mk(4, b0), tier1=_mk(4, b1)
        ).__cache_key__

    def _slot_key():
        tiers = tuple(_mk(4, MARKERS[k]) for k in a8s.A8S_CLASSES["L"])
        return a8s.W4A16MixedTrellisFitqA8DecodeSlots(
            driver=_mk(8, MARKERS["fq2p5"]), menu_tiers=tiers, slot_class="L", sm121=False
        ).__cache_key__

    base_low = _paired_key(20050, 20100)  # fq0p5 + fq1
    base_hi = _paired_key(2020, 2030)     # fq2 + fq3
    base_slot = _slot_key()

    # 1. Mutate _fitq.FITQ_K0 -> key changes for paired (low & high) and slots.
    monkeypatch.setattr(fitq_mod, "FITQ_K0", tuple(v ^ 1 for v in fitq_mod.FITQ_K0))
    assert _paired_key(20050, 20100) != base_low
    assert _paired_key(2020, 2030) != base_hi
    assert _slot_key() != base_slot
    monkeypatch.undo()

    # 2. Mutate _fitq.FITQ_K1 -> key changes for paired and slots.
    monkeypatch.setattr(fitq_mod, "FITQ_K1", tuple(v ^ 1 for v in fitq_mod.FITQ_K1))
    assert _paired_key(20050, 20100) != base_low
    assert _paired_key(2020, 2030) != base_hi
    assert _slot_key() != base_slot
    monkeypatch.undo()

    # 3. Mutate FITQ2_LOW_CODES[kind] (centre2 and unit_bits) -> key changes for affected code.
    orig_fq0p5 = lb.FITQ2_LOW_CODES["fq0p5"]
    monkeypatch.setitem(lb.FITQ2_LOW_CODES, "fq0p5", orig_fq0p5._replace(centre2=orig_fq0p5.centre2 + 1))
    assert _paired_key(20050, 20100) != base_low
    assert _slot_key() != base_slot
    monkeypatch.setitem(lb.FITQ2_LOW_CODES, "fq0p5", orig_fq0p5._replace(unit_bits=orig_fq0p5.unit_bits ^ 1))
    assert _paired_key(20050, 20100) != base_low
    assert _slot_key() != base_slot
    monkeypatch.undo()

    # 4. Mutate FITQ2_CODES["fq2"] centre2 -> key changes via a8r_fragment.
    orig_fq2 = fitq2_mod.FITQ2_CODES["fq2"]
    monkeypatch.setitem(
        fitq2_mod.FITQ2_CODES,
        "fq2",
        type(orig_fq2)(*(orig_fq2._asdict() | {"centre2": orig_fq2.centre2 + 2}).values()),
    )
    assert _paired_key(2020, 2030) != base_hi
    monkeypatch.undo()

    # 5. _lane_consts_a8r reads _fitq_mod.FITQ_K0/K1 dynamically even on the low_std fallback (fq0p5, fq1).
    lane_src = inspect.getsource(a8r._lane_consts_a8r)
    assert "_fitq_mod.FITQ_K0" in lane_src and "_fitq_mod.FITQ_K1" in lane_src
    assert 'return ("low_std", fitq2_low_lane_consts' not in lane_src


def test_guard_page_illegal_address_matcher_rejects_generic_cuda_traceback():
    """Review #4301 I3 CPU guard: negative guard-page matcher accepts real CUDA illegal-memory-access
    diagnostics and rejects generic Python tracebacks that merely mention 'cuda'."""
    from tests.test_fitq2_routed_a8_decode_guard_pages import _is_cuda_illegal_address_fault

    for real_fault in (
        "torch.AcceleratorError: CUDA error: an illegal memory access was encountered\n",
        "RuntimeError: CUDA error: an illegal memory access was encountered",
        "RuntimeError: CUDA driver call failed: CUresult.CUDA_ERROR_ILLEGAL_ADDRESS",
        "cudaErrorIllegalAddress: illegal memory access",
    ):
        assert _is_cuda_illegal_address_fault(real_fault), real_fault

    for non_fault in (
        'Traceback (most recent call last):\n  File "/usr/lib/python/torch/cuda/__init__.py", line 10\nValueError: bad',
        "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
        "ModuleNotFoundError: No module named 'cuda.bindings'",
        "RuntimeError: cuda runtime failure unrelated to addressing",
        "",
    ):
        assert not _is_cuda_illegal_address_fault(non_fault), non_fault
