"""FITQ 2.0 codes below 2 bits (#1052), CPU-only: oracle, registry, lane mapping model and paired planning.

The paired duel set (#1052 design section 6) is fixed: never a sweep of all combinations.
"""

from __future__ import annotations

import struct

import pytest
import torch

pytest.importorskip("cutlass")

from b12x.moe._shared.kernels.w4a16.fitq2_lowbit import FITQ2_LOW_CODES, FITQ2_LOW_ROUTED  # noqa: E402
from b12x.moe._shared.trellis_codebooks import (  # noqa: E402
    FITQ_CODES,
    FITQ_LOW_LAYOUTS,
    trellis_tile_u32,
)
from tests._reference import fitq2_lowbit as lowref  # noqa: E402
from tests._reference import fitq2_trellis as ref2  # noqa: E402

MARKERS = {"fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175}
HIGH_MARKERS = {"fq2": 2020, "fq2p5": 10325, "fq3": 2030, "fq4": 4}
# The 8 duel pairs (low, high).
DUEL_PAIRS = [("fq0p5", "fq2"), ("fq0p75", "fq3"), ("fq1", "fq2p5"), ("fq1p25", "fq3"),
              ("fq1p5", "fq2"), ("fq1p75", "fq2"), ("fq1p75", "fq2p5"), ("fq1p5", "fq4")]
DUEL_IDS = [f"{lo}+{hi}" for lo, hi in DUEL_PAIRS]
# Half-bit low+low neighbour pairs (the run-2 0.75 bpw package is fq0p5+fq1): generic kernels on both arches.
LOW_LOW_PAIRS = [("fq0p5", "fq1"), ("fq0p75", "fq1p25"), ("fq1", "fq1p5"), ("fq1p25", "fq1p75")]
LOW_LOW_IDS = [f"{lo}+{hi}" for lo, hi in LOW_LOW_PAIRS]


def test_registry_matches_oracle():
    assert set(MARKERS) == set(lowref.CODES) == set(FITQ2_LOW_CODES)
    for name, marker in MARKERS.items():
        ref, kern, layout = lowref.CODES[name], FITQ2_LOW_CODES[name], FITQ_LOW_LAYOUTS[marker]
        assert (kern.v, kern.ks, kern.family, kern.centre2, kern.unit_bits, kern.words) == (
            ref.v, ref.ks, ref.family, ref.centre2, ref.unit_bits, ref.words)
        assert layout.code == f"fitq_{name}" and FITQ_CODES[marker] == layout.code
        assert FITQ2_LOW_ROUTED[layout.code] == name
        assert (layout.v, layout.step, layout.fine, layout.centre2) == (ref.v, ref.ks, 0, ref.centre2)
        assert layout.words == trellis_tile_u32(marker) == ref.words
    assert kern.mapping == "c" and {FITQ2_LOW_CODES[n].mapping for n in ("fq1", "fq1p25", "fq1p5", "fq0p5")} == {
        "split"} and FITQ2_LOW_CODES["fq0p75"].mapping == "xchg"


def test_existing_layout_words_unchanged():
    # The v field defaults to 4, so the V=4 native layouts keep 2 * step + 8 * fine words.
    for marker, words in ((10325, 20), (10235, 28), (10345, 36), (1035, 40), (2020, 16), (2030, 24), (4, 32)):
        assert trellis_tile_u32(marker) == words


def test_default_units_match_markers():
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import fitq_q_default_unit

    for name in MARKERS:
        want = struct.unpack("<f", struct.pack("<I", lowref.CODES[name].unit_bits))[0]
        assert fitq_q_default_unit(f"fitq_{name}") == want


def _bigint_decode(words: list[int], code: lowref.LowCode) -> list[int]:
    """A second, independent decode: the ring as one big integer, states by shifts and masks."""
    nbits = code.steps * code.ks
    stream = 0
    for w in words:
        stream = (stream << 32) | (w & 0xFFFFFFFF)
    doubled = (stream << nbits) | stream  # the circular stream twice, MSB first
    q = []
    for t in range(code.steps):
        end = (t + 1) * code.ks - 32 + nbits  # bit index (MSB-first) of the state's first bit in `doubled`
        x = (doubled >> (2 * nbits - end - 32)) & 0xFFFFFFFF
        a = (x * lowref.K0[t & 3]) & 0xFFFFFFFF
        b = (x * lowref.K1[t & 3]) & 0xFFFFFFFF
        vals = []
        for y_shift in range(code.v):
            e, quad = y_shift % 4, y_shift // 4
            if code.family == "V16_LIN":
                vals.append((a >> (8 * e + 2 * quad)) & 3)
            elif code.family == "V16_TERN":
                s = (a - ((a >> 1) & 0x55555555)) & 0xFFFFFFFF
                vals.append((s >> (8 * e + 2 * quad)) & 3)
            elif code.family == "U4_V8":
                vals.append((a >> (8 * e + 4 * quad)) & 15)
            else:
                y = (a, b)[quad]
                byte = (y >> (8 * e)) & 255
                vals.append((byte & 15) + (byte >> 4))
        q += vals
    return q


@pytest.mark.parametrize("name", list(MARKERS))
def test_oracle_matches_bigint_decode(name):
    code = lowref.CODES[name]
    gen = torch.Generator().manual_seed(1052)
    tiles = torch.cat([lowref.edge_tiles(name), lowref.random_tiles(gen, 6, name)])
    q = lowref.decode_codes(tiles, name)
    assert q.shape == (tiles.shape[0], 256)
    for i in range(tiles.shape[0]):
        assert q[i].tolist() == _bigint_decode(tiles[i].tolist(), code), (name, i)
    assert int(q.max()) <= code.qmax
    assert torch.equal(lowref.decode_codes(lowref.edge_tiles(name)[:1], name), torch.zeros(1, 256, dtype=torch.int64))


def _lane_cover(name: str, lane: int) -> list[list[tuple[int, int]]]:
    """The kernel's mapping (fitq2_lowbit) modelled on the host: (output, input) of r0/r1 bytes for one lane."""
    code = FITQ2_LOW_CODES[name]
    g, c = lane >> 2, lane & 3

    def quad(t, qd):
        first = t * code.v
        return [(first // 16, first % 16 + 4 * qd + e) for e in range(4)]

    if code.mapping == "c":
        return [quad(8 * g + c, 0), quad(8 * g + 4 + c, 0)]
    if code.mapping == "split":
        if code.v == 8:
            return [quad(4 * g + (c >> 1), c & 1), quad(4 * g + 2 + (c >> 1), c & 1)]
        return [quad(2 * g, c), quad(2 * g + 1, c)]
    raise AssertionError


def _xchg_cover(name: str) -> list[list[list[tuple[int, int]]]]:
    code = FITQ2_LOW_CODES[name]
    assert code.v == 16

    def quad(t, qd):
        return [(t * 16 // 16, (t * 16) % 16 + 4 * qd + e) for e in range(4)]

    keep, send = {}, {}
    for lane in range(32):
        g, c = lane >> 2, lane & 3
        t = 2 * g + (c & 1)
        keep[lane], send[lane] = quad(t, c), quad(t, c ^ 1)
    return [[send[lane ^ 1], keep[lane]] if lane & 1 else [keep[lane], send[lane ^ 1]] for lane in range(32)]


@pytest.mark.parametrize("name", list(MARKERS))
def test_lane_mapping_lands_option_c(name):
    covers = _xchg_cover(name) if FITQ2_LOW_CODES[name].mapping == "xchg" else [
        _lane_cover(name, lane) for lane in range(32)]
    for lane in range(32):
        g, c = lane >> 2, lane & 3
        for h in range(2):
            assert covers[lane][h] == [(2 * g + h, 4 * c + v) for v in range(4)], (name, lane, h)
    # The oracle's lane registers name the same values.
    idx = lowref.LANE_INDEX
    for lane in range(32):
        for h in range(2):
            assert [(int(p) >> 4, int(p) & 15) for p in idx[lane, h]] == covers[lane][h]


def test_kernel_ring_offsets_share_words_at_ks8():
    """The kS = 8 split codes read both states from C[w], C[w+1]: the second shift never exceeds 32."""
    for name in ("fq0p5", "fq1"):
        code = FITQ2_LOW_CODES[name]
        nbits = code.steps * code.ks
        for lane in range(32):
            g, c = lane >> 2, lane & 3
            steps = (2 * g, 2 * g + 1) if code.v == 16 else (4 * g + (c >> 1), 4 * g + 2 + (c >> 1))
            a = [(code.ks * (t + 1) + nbits - 32) % nbits for t in steps]
            w0, w1 = a[0] >> 5, a[1] >> 5
            assert w1 in (w0, (w0 + 1) % code.words)
            assert (a[1] & 31) + (0 if w1 == w0 else 32) <= 32


def test_fragments_fit_int8_and_fp16():
    for name, code in lowref.CODES.items():
        q = torch.arange(code.qmax + 1)
        f = lowref.bf16_fragment(q, name)
        assert int(f.abs().max()) <= 30
        assert torch.equal(f.to(torch.float16).to(torch.int64), f)


@pytest.mark.parametrize(("lo", "hi"), DUEL_PAIRS, ids=DUEL_IDS)
def test_paired_layers_plan(monkeypatch, lo, hi):
    """Every duel pair plans on both arches (decode and prefill capacities) with the low code as tier 0."""
    from b12x._lib import aot_target
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    for target in ("sm120", "sm121"):
        for capacity in (1, 16, 64):
            kernel, _ = dispatch(aot_target.TARGETS[target], size_m=capacity,
                                 tier0_bits=MARKERS[lo], tier1_bits=HIGH_MARKERS[hi])
            assert kernel.fitq_code_of(MARKERS[lo]) == f"fitq_{lo}"
        for activations in ("a16", "a8"):
            kernel, _ = dispatch(aot_target.TARGETS[target], size_m=1024, moe_block_size=64, warp_specialized=True,
                                 activations=activations, tier0_bits=MARKERS[lo], tier1_bits=HIGH_MARKERS[hi])
            assert f"fitq_{lo}" in tuple(getattr(kernel, "ws_codes", ()))


_DECODE_GEOMS = ((1, (64, 256, 64, 256)), (64, (64, 256, 64, 256)), (80, (64, 256, 64, 256)),
                 (16, (128, 128, 128, 128)))


@pytest.mark.parametrize(("lo", "hi"), DUEL_PAIRS, ids=DUEL_IDS)
def test_sm120_low_pairs_select_dedicated_subclasses(monkeypatch, lo, hi):
    """SM120: decode (m <= 80, block 8, K64/K128) on C6's decode at native widths, INT8 prefill on C6's WS A8 at
    native widths; SM121 keeps the generic kernels. Low rings keep the base's resident CTAs per SM."""
    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16.fitq2_lowbit_sm120 import (
        FitqMixedTrellisSM120LowWSA8Kernel,
        W4A16MixedTrellisSM120FitqLowDecode,
    )
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import FitqMixedTrellisWSA8Kernel
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import W4A16MixedTrellisKernel
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    bits = dict(tier0_bits=MARKERS[lo], tier1_bits=HIGH_MARKERS[hi])
    a8 = dict(size_m=1024, moe_block_size=64, warp_specialized=True, activations="a8")
    for capacity, tiles in _DECODE_GEOMS:
        kernel, _ = dispatch(aot_target.TARGETS["sm120"], size_m=capacity, force_tile_config=tiles, **bits)
        assert type(kernel) is W4A16MixedTrellisSM120FitqLowDecode
        assert kernel.chains == tiles[0] // 32
        low, high = kernel.ring0, kernel.ring1
        slab = 32 * (kernel.persistent_tile_n // 16)
        assert low[1] == slab * trellis_tile_u32(MARKERS[lo]) and high[1] == slab * trellis_tile_u32(HIGH_MARKERS[hi])
        assert 4 <= low[0] <= 8 and high[0] == (3 if hi == "fq4" and kernel.persistent_tile_n == 64 else 4)
        assert kernel.persistent_ctas_per_sm == 4
        assert kernel.persistent_layout[-1] * 4 + 1024 <= 102400 // 4
        sm121, _ = dispatch(aot_target.TARGETS["sm121"], size_m=capacity, force_tile_config=tiles, **bits)
        assert type(sm121) is W4A16MixedTrellisKernel
    beyond, _ = dispatch(aot_target.TARGETS["sm120"], size_m=128, **bits)
    assert not isinstance(beyond, W4A16MixedTrellisSM120FitqLowDecode)
    kernel, _ = dispatch(aot_target.TARGETS["sm120"], **a8, **bits)
    assert type(kernel) is FitqMixedTrellisSM120LowWSA8Kernel and not kernel.ws_coop_fc2
    assert kernel.ws_tile_words == (trellis_tile_u32(MARKERS[lo]), trellis_tile_u32(HIGH_MARKERS[hi]))
    kernel, _ = dispatch(aot_target.TARGETS["sm121"], **a8, **bits)
    assert type(kernel) is FitqMixedTrellisWSA8Kernel


def test_sm120_low_ring_targets_8k_in_flight(monkeypatch):
    """At m1 (small A slab) a low ring reaches its 8 KiB target; at m64 it shrinks to keep four CTAs per SM."""
    from b12x._lib import aot_target
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    m1, _ = dispatch(aot_target.TARGETS["sm120"], size_m=1, tier0_bits=20050, tier1_bits=2020)
    assert m1.ring0 == (8, 512) and m1.ring1 == (4, 2048)
    m64, _ = dispatch(aot_target.TARGETS["sm120"], size_m=64, tier0_bits=20050, tier1_bits=2020)
    assert m64.ring0 == (6, 512) and m64.ring1 == (4, 2048)


_PATHS = {
    "decode_m8": dict(size_m=8), "decode_m64": dict(size_m=64),
    "ws_a16": dict(size_m=1024, moe_block_size=64, warp_specialized=True),
    "ws_a8": dict(size_m=1024, moe_block_size=64, warp_specialized=True, activations="a8"),
    "a8_decode": dict(size_m=64, activations="a8", a8_decode=True),
}


def _expected_kernels(target: str, sm120_dedicated: bool) -> dict[str, str]:
    dedicated = sm120_dedicated and target == "sm120"
    return {
        "decode_m8": "W4A16MixedTrellisSM120FitqLowDecode" if dedicated else "W4A16MixedTrellisKernel",
        "decode_m64": "W4A16MixedTrellisSM120FitqLowDecode" if dedicated else "W4A16MixedTrellisKernel",
        "ws_a16": "W4A16MixedTrellisWSKernel",
        "ws_a8": "FitqMixedTrellisSM120LowWSA8Kernel" if dedicated else "FitqMixedTrellisWSA8Kernel",
        "a8_decode": "W4A16MixedTrellisFitqA8Decode",
    }


@pytest.mark.parametrize("bits", [(20150, 1046), (1046, 20075)], ids=["fq1p5+fq6", "fq6+fq0p75"])
def test_low_fq6_pairs_plan_every_path(monkeypatch, bits):
    """Review #3786 finding 5: a low code pairs with fq6 (marker 1046) in either tier order. fq6 normalizes to
    width 6 with the q4k6 codebook and its static unit (as C6 treats it); every path plans it."""
    from b12x._lib import aot_target
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    for target in ("sm120", "sm121"):
        want = _expected_kernels(target, True)
        for path, kw in _PATHS.items():
            kernel, _ = dispatch(aot_target.TARGETS[target], tier0_bits=bits[0], tier1_bits=bits[1], **kw)
            assert type(kernel).__name__ == want[path], (target, path, type(kernel).__name__)
            fq6 = (kernel.tier0, kernel.tier1)[bits.index(1046)]
            assert (fq6.trellis_bits, fq6.fc1.fitq_code, fq6.trellis_tile_u32) == (6, "fitq_q4k6", 48)
            assert not fq6.fc1.fitq_q and fq6.fc1.fitq_output_unit is not None


@pytest.mark.parametrize(("lo", "hi"), LOW_LOW_PAIRS, ids=LOW_LOW_IDS)
def test_low_low_pairs_plan_every_path(monkeypatch, lo, hi):
    """Two planar low codes (low in the high tier too) plan on every path of both arches; SM120 has no dedicated
    low+low kernel, so it takes the generic decode and WS A8 kernels as SM121 does."""
    from b12x._lib import aot_target
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    bits = (MARKERS[lo], MARKERS[hi])
    for target in ("sm120", "sm121"):
        want = _expected_kernels(target, False)
        for path, kw in _PATHS.items():
            kernel, _ = dispatch(aot_target.TARGETS[target], tier0_bits=bits[0], tier1_bits=bits[1], **kw)
            assert type(kernel).__name__ == want[path], (target, path, type(kernel).__name__)
            assert (kernel.tier0.trellis_tile_u32, kernel.tier1.trellis_tile_u32) == tuple(
                trellis_tile_u32(b) for b in bits)
            assert (kernel.tier0.fc1.fitq_code, kernel.tier1.fc1.fitq_code) == (f"fitq_{lo}", f"fitq_{hi}")


@pytest.mark.parametrize("bits", [(20150, 1046), (1046, 20075), (20150, 6), (6, 20075)],
                         ids=["fq1p5+fq6-marker", "fq6+fq0p75-marker", "fq1p5+fq6-width", "fq6+fq0p75-width"])
def test_ws_a8_eligibility_takes_fq6_marker_or_width(bits):
    """Review #3805: WS A8 eligibility normalizes its tier keys to stored widths, so fq6 is eligible as the low code's
    partner whether it arrives as the planner marker 1046 or as width 6; without a low code it stays refused."""
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import fitq_ws_a8_fused_eligibility
    from b12x.moe._shared.trellis_codebooks import fitq_stored_width

    common = dict(trellis_codebook="fitq", activations="a8", warp_specialized=True, hidden_size=2048,
                  intermediate_size=512, native_pair=True)
    ok, reason = fitq_ws_a8_fused_eligibility(tier0_bits=bits[0], tier1_bits=bits[1], **common)
    assert ok, reason
    assert [fitq_stored_width(b) for b in (1046, 6, 2020, 2030, 4, 10325, 20150)] == [6, 6, 2, 3, 4, 10325, 20150]
    ok, reason = fitq_ws_a8_fused_eligibility(tier0_bits=10325, tier1_bits=bits[1] if bits[0] == 20150 else bits[0],
                                              **common)
    assert not ok and "native pair" in reason, reason


def test_fq6_pairs_only_with_a_low_code_and_fq5_refusals(monkeypatch):
    """fq6 still pairs only with a code below 2 bits (or t4); fq5 with a low code plans everywhere except the
    INT8 decode, which refuses it by design."""
    from b12x._lib import aot_target
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    sm120 = aot_target.TARGETS["sm120"]
    for bits in ((2020, 1046), (1046, 2030)):
        with pytest.raises(ValueError, match="fitq Q code tiers"):
            dispatch(sm120, tier0_bits=bits[0], tier1_bits=bits[1])
    for path, kw in _PATHS.items():
        if path == "a8_decode":
            with pytest.raises(ValueError, match="half-unit"):
                dispatch(sm120, tier0_bits=20150, tier1_bits=1035, **kw)
        else:
            dispatch(sm120, tier0_bits=20150, tier1_bits=1035, **kw)


@pytest.mark.parametrize("lo", list(MARKERS))
def test_flat_low_layers_select_dedicated_on_sm120(monkeypatch, lo):
    """A flat low layer (C6's uniform "same" form (X, X)) runs the SM120 dedicated subclasses; SM121 keeps the
    generic kernels."""
    from b12x._lib import aot_target
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    marker = MARKERS[lo]
    for target in ("sm120", "sm121"):
        want = _expected_kernels(target, True)
        for path, kw in _PATHS.items():
            kernel, _ = dispatch(aot_target.TARGETS[target], tier0_bits=marker, tier1_bits=marker, **kw)
            assert type(kernel).__name__ == want[path], (target, path, type(kernel).__name__)
            assert kernel.tier0.fc1.fitq_code == kernel.tier1.fc1.fitq_code == f"fitq_{lo}"


def test_flat_and_duel_selections_unchanged(monkeypatch):
    """The fq2/fq2p5/fq3/fq4 flat layers keep C6's selections (fq2p5 flat decode stays cooperative)."""
    from b12x._lib import aot_target
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    sm120 = aot_target.TARGETS["sm120"]
    for marker, decode in ((2020, "W4A16MixedTrellisSM120FitqDecode"), (2030, "W4A16MixedTrellisSM120FitqDecode"),
                           (4, "W4A16MixedTrellisSM120FitqDecode"), (10325, "W4A16MixedTrellisKernel")):
        kernel, _ = dispatch(sm120, size_m=64, tier0_bits=marker, tier1_bits=marker)
        assert type(kernel).__name__ == decode
        kernel, _ = dispatch(sm120, **_PATHS["ws_a8"], tier0_bits=marker, tier1_bits=marker)
        assert type(kernel).__name__ == "FitqMixedTrellisSM120WSA8Kernel"


def test_low_pair_refuses_unknown_high_marker(monkeypatch):
    from b12x._lib import aot_target
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    with pytest.raises(ValueError):
        dispatch(aot_target.TARGETS["sm120"], size_m=16, tier0_bits=20050, tier1_bits=777)


def test_oracle_c3_agrees_on_shared_helpers():
    # The low oracle's untile / tile order is the C3 oracle's.
    q = torch.arange(2 * 3 * 256).reshape(2, 3, 256)
    assert torch.equal(lowref.untile(q), ref2.untile(q))
