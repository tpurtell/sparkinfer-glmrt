"""FITQ 2.0 codes below 2 bits (#1052), CPU-only: oracle, registry and lane mapping model."""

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


def test_oracle_c3_agrees_on_shared_helpers():
    # The low oracle's untile / tile order is the C3 oracle's.
    q = torch.arange(2 * 3 * 256).reshape(2, 3, 256)
    assert torch.equal(lowref.untile(q), ref2.untile(q))
