"""CPU-only verification of R2 FITQ 2.0 WS A8 prefill decoders, layouts, swizzles, claim scan, and planning."""

from __future__ import annotations

import numpy as np
import pytest

from b12x._lib import aot_target
from b12x.gemm.trellis_linear._fitq import FITQ_K0, FITQ_K1
from b12x.gemm.trellis_linear._fitq2 import FITQ2_CODES, fitq2_s8_fragment
from b12x.moe._shared.kernels.w4a16.fitq2_a8_r2_ws import fitq2_r2_override
from b12x.moe._shared.kernels.w4a16.fitq2_lowbit import FITQ2_LOW_CODES, fitq2_low_kind
from b12x.moe._shared.kernels.w4a16.fitq2_routed import fitq2_kind
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8_decoders import (
    _low_span_info,
    _s8_conv_ptx,
    _v4_ring_span_info,
    fitq_a8_decoder_override,
    fitq_a8_mode,
)
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8_sm120 import sm120_q_a8_override
from tests._reference import fitq2_lowbit as ref_low
from tests._reference import fitq2_trellis as ref_v4
from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

M32 = 0xFFFFFFFF


def _shf_l_clamp(lo: int, hi: int, sh: int) -> int:
    s = min(sh & 0xFFFFFFFF, 32)
    return ((((hi & M32) << 32) | (lo & M32)) << s >> 32) & M32


def _shf_r_wrap(lo: int, hi: int, sh: int) -> int:
    s = sh & 31
    return ((((hi & M32) << 32) | (lo & M32)) >> s) & M32


def _shf_l_wrap(lo: int, hi: int, sh: int) -> int:
    s = sh & 31
    return ((((hi & M32) << 32) | (lo & M32)) << s >> 32) & M32


def _nib_mad(x: int, k0: int) -> int:
    a = (x * k0) & M32
    t = (a >> 4) & 0x0F0F0F0F
    return (a + ((t * 0xFFFFFFF1) & M32)) & M32


def _q3_coarse(x: int, k0: int, k1: int) -> int:
    return (_nib_mad(x, k0) + ((x * k1) & 0x0F0F0F0F)) & M32


def _s8_conv(r: int, mul: int, offset: int) -> int:
    bias = ((128 - offset) * 0x01010101) & M32
    return (((r * mul + bias) & M32) ^ 0x80808080) & M32


def _emulate_decoder_tile(tile_u32: list[int], code: str, *, lean: bool) -> list[tuple[int, int]]:
    """Exact CPU emulation of ``fitq_a8_tier_consts`` + ``fitq_a8_load_tile`` + ``fitq_a8_decode_tile_s8``."""
    mode = fitq_a8_mode(code)
    out = [(0, 0)] * 32

    if mode == "low_xchg":
        spec = FITQ2_LOW_CODES[fitq2_low_kind(code)]
        bits = spec.steps * spec.ks
        keeps, sends = [0] * 32, [0] * 32
        for lane in range(32):
            g, c = lane >> 2, lane & 3
            t0 = 2 * g + (c & 1)
            a = (spec.ks * (t0 + 1) + bits - 32) % bits
            w0, n0, o0 = a >> 5, ((a >> 5) + 1) % spec.words, a & 31
            k0 = FITQ_K0[t0 & 3]
            s0, s1 = c * 2, (c ^ 1) * 2
            odd = lane & 1
            if lean:
                pk = o0 | (s0 << 5) | (s1 << 8) | (odd << 11) | (w0 << 15) | (n0 << 18)
                c0, c1 = tile_u32[(pk >> 15) & 7], tile_u32[(pk >> 18) & 7]
            else:
                c0, c1 = tile_u32[w0], tile_u32[n0]
            x0 = _shf_l_clamp(c1, c0, o0)
            A = (x0 * k0) & M32
            S = (A - ((A >> 1) & 0x55555555)) & M32 if spec.family == "V16_TERN" else A
            keeps[lane] = _s8_conv((S >> s0) & 0x03030303, 2, spec.centre2)
            sends[lane] = _s8_conv((S >> s1) & 0x03030303, 2, spec.centre2)
        for lane in range(32):
            recv = sends[lane ^ 1]
            out[lane] = (recv, keeps[lane]) if (lane & 1) else (keeps[lane], recv)
        return out

    if mode == "low_ks8":
        spec = FITQ2_LOW_CODES[fitq2_low_kind(code)]
        bits = spec.steps * spec.ks
        for lane in range(32):
            g, c = lane >> 2, lane & 3
            ts = (4 * g + (c >> 1), 4 * g + 2 + (c >> 1)) if spec.v == 8 else (2 * g, 2 * g + 1)
            a0 = (spec.ks * (ts[0] + 1) + bits - 32) % bits
            a1 = (spec.ks * (ts[1] + 1) + bits - 32) % bits
            w0, n0, o0 = a0 >> 5, ((a0 >> 5) + 1) % spec.words, a0 & 31
            w1, o1 = a1 >> 5, a1 & 31
            sh1 = o1 + (0 if w1 == w0 else 32)
            qsh = (c & 1) * 4 if spec.family == "U4_V8" else c * 2
            k0, k1 = FITQ_K0[ts[0] & 3], FITQ_K0[ts[1] & 3]
            c0, c1 = tile_u32[w0], tile_u32[n0]
            x0, x1 = _shf_l_clamp(c1, c0, o0), _shf_l_clamp(c1, c0, sh1)
            mask = 0x0F0F0F0F if spec.family == "U4_V8" else 0x03030303
            r0 = (((x0 * k0) & M32) >> qsh) & mask
            r1 = (((x1 * k1) & M32) >> qsh) & mask
            out[lane] = (_s8_conv(r0, 2, spec.centre2), _s8_conv(r1, 2, spec.centre2))
        return out

    if mode == "low_shfl":
        spec = FITQ2_LOW_CODES[fitq2_low_kind(code)]
        _, has_d0 = _low_span_info(spec)
        bits = spec.steps * spec.ks
        cw = spec.words
        raw = [tile_u32[lane % cw] for lane in range(32)]
        for lane in range(32):
            g, c = lane >> 2, lane & 3
            t0, t1 = (8 * g + c, 8 * g + 4 + c) if spec.mapping == "c" else (4 * g + (c >> 1), 4 * g + 2 + (c >> 1))
            a0 = (spec.ks * (t0 + 1) + bits - 32) % bits
            a1 = (spec.ks * (t1 + 1) + bits - 32) % bits
            w0, n0, o0 = a0 >> 5, ((a0 >> 5) + 1) % cw, a0 & 31
            w1, n1, o1 = a1 >> 5, ((a1 >> 5) + 1) % cw, a1 & 31
            u0, u1, u2, u3 = raw[w0], raw[n0], (raw[w1] if has_d0 else raw[n0]), raw[n1]
            x0, x1 = _shf_l_clamp(u1, u0, o0), _shf_l_clamp(u3, u2, o1)
            qsel = (c & 1) if spec.v == 8 else 0
            k0 = FITQ_K1[t0 & 3] if qsel else FITQ_K0[t0 & 3]
            k1 = FITQ_K1[t1 & 3] if qsel else FITQ_K0[t1 & 3]
            out[lane] = (_s8_conv(_nib_mad(x0, k0), 2, spec.centre2), _s8_conv(_nib_mad(x1, k1), 2, spec.centre2))
        return out

    if mode == "low_coal3":
        spec = FITQ2_LOW_CODES[fitq2_low_kind(code)]
        _, has_d0 = _low_span_info(spec)
        bits = spec.steps * spec.ks
        for lane in range(32):
            g, c = lane >> 2, lane & 3
            t0, t1 = (8 * g + c, 8 * g + 4 + c) if spec.mapping == "c" else (4 * g + (c >> 1), 4 * g + 2 + (c >> 1))
            a0 = (spec.ks * (t0 + 1) + bits - 32) % bits
            a1 = (spec.ks * (t1 + 1) + bits - 32) % bits
            w0, n0, o0 = a0 >> 5, ((a0 >> 5) + 1) % spec.words, a0 & 31
            w1, o1 = a1 >> 5, a1 & 31
            is_odd = w0 & 1
            is_d0 = int(w1 == w0)
            pair_w = n0 if is_odd else w0
            sing_w = w0 if is_odd else (w0 + 2) % spec.words
            assert (pair_w * 4) % 8 == 0
            p0, p1, s = tile_u32[pair_w], tile_u32[pair_w + 1], tile_u32[sing_w]
            c0, c1, c2 = (s, p0, p1) if is_odd else (p0, p1, s)
            x0 = _shf_l_clamp(c1, c0, o0)
            d0, d1 = ((c0, c1) if is_d0 else (c1, c2)) if has_d0 else (c1, c2)
            x1 = _shf_l_clamp(d1, d0, o1)
            qsel = (c & 1) if spec.v == 8 else 0
            k0 = FITQ_K1[t0 & 3] if qsel else FITQ_K0[t0 & 3]
            k1 = FITQ_K1[t1 & 3] if qsel else FITQ_K0[t1 & 3]
            out[lane] = (_s8_conv(_nib_mad(x0, k0), 2, spec.centre2), _s8_conv(_nib_mad(x1, k1), 2, spec.centre2))
        return out

    if mode in ("v4_shfl", "v4_coal3", "v4_coal4", "v4_lds3p"):
        spec = FITQ2_CODES[code]
        mul, offset = fitq2_s8_fragment(code)
        cw = spec.coarse_words
        cbits = 64 * spec.ks
        raw = [tile_u32[lane % cw] for lane in range(32)]
        for lane in range(32):
            g, c = lane >> 2, lane & 3
            t0 = 8 * g + c
            a0 = (spec.ks * (t0 + 1) + cbits - 32) % cbits
            a1 = (spec.ks * (t0 + 5) + cbits - 32) % cbits
            w0, n0, o0 = a0 >> 5, ((a0 >> 5) + 1) % cw, a0 & 31
            w1, n1, o1 = a1 >> 5, ((a1 >> 5) + 1) % cw, a1 & 31
            if mode == "v4_shfl":
                if lean:
                    pk = w0 | (n0 << 5) | (w1 << 10) | (n1 << 15) | (o0 << 20) | (o1 << 25) | (c << 30)
                    u0, u1 = raw[pk & 31], raw[(pk >> 5) & 31]
                    u2, u3 = raw[(pk >> 10) & 31], raw[(pk >> 15) & 31]
                    o0_e, o1_e, c_eff = (pk >> 20) & 31, (pk >> 25) & 31, (pk >> 30) & 3
                else:
                    u0, u1, u2, u3 = raw[w0], raw[n0], raw[w1], raw[n1]
                    o0_e, o1_e, c_eff = o0, o1, c
            elif mode == "v4_lds3p":
                is_d2 = int(((w1 - w0) % cw) == 2)
                u0, u1, u3 = tile_u32[w0], tile_u32[n0], tile_u32[n1]
                u2 = tile_u32[w1] if is_d2 else u1
                o0_e, o1_e, c_eff = o0, o1, c
            elif mode == "v4_coal3":
                is_d0 = int(w1 == w0)
                u0, u1, u3 = tile_u32[w0], tile_u32[n0], tile_u32[n1]
                u2 = u0 if is_d0 else u1
                o0_e, o1_e, c_eff = o0, o1, c
            else:
                u0, u1, u2, u3 = tile_u32[w0], tile_u32[n0], tile_u32[w1], tile_u32[n1]
                o0_e, o1_e, c_eff = o0, o1, c
            x0, x1 = _shf_l_clamp(u1, u0, o0_e), _shf_l_clamp(u3, u2, o1_e)
            if spec.window < 32:
                wm = (1 << spec.window) - 1
                x0 &= wm
                x1 &= wm
            k0, k1 = FITQ_K0[c_eff], FITQ_K1[c_eff]
            r0 = _nib_mad(x0, k0) if spec.coarse == 2 else _q3_coarse(x0, k0, k1)
            r1 = _nib_mad(x1, k0) if spec.coarse == 2 else _q3_coarse(x1, k0, k1)
            if spec.fine == 2:
                f_w = cw + 2 * g
                f0w, f1w = tile_u32[f_w], tile_u32[f_w + 1]
                fsh = (2 - 2 * c_eff) & 31
                r0 = (r0 + (_shf_l_wrap(f0w, f0w, fsh) & 0x0C0C0C0C)) & M32
                r1 = (r1 + (_shf_l_wrap(f1w, f1w, fsh) & 0x0C0C0C0C)) & M32
            out[lane] = (_s8_conv(r0, mul, offset), _s8_conv(r1, mul, offset))
        return out

    if mode == "v4_fq5":
        spec = FITQ2_CODES[code]
        mul, offset = fitq2_s8_fragment(code)
        cw = spec.coarse_words
        c1s = [tile_u32[2 * (lane >> 2) + 1] for lane in range(32)]
        for lane in range(32):
            g, c = lane >> 2, lane & 3
            prev = c1s[(lane + 28) & 31]
            c0, c1 = tile_u32[2 * g], tile_u32[2 * g + 1]
            start = cw + 3 * g
            fa, fb = tile_u32[start + (c >> 1)], tile_u32[start + (0 if c == 2 else 2)]
            sh = 24 - 8 * c
            x0, x1 = _shf_r_wrap(c0, prev, sh), _shf_r_wrap(c1, c0, sh)
            k0, k1 = FITQ_K0[c], FITQ_K1[c]
            q0, q1 = _q3_coarse(x0, k0, k1), _q3_coarse(x1, k0, k1)
            f0 = (fa >> ((c & 1) * 3)) & 0x07070707
            f1 = ((fb >> (0, 3, 6, 5)[c]) & (0x07070707, 0x07070707, 0x03030303, 0x06060606)[c]) | (
                (fa >> (0, 0, 4, 7)[c]) & (0, 0, 0x04040404, 0x01010101)[c]
            )
            bias = ((128 - offset) * 0x01010101) & M32
            r0 = (((q0 * spec.scale + bias + f0 * spec.delta) & M32) ^ 0x80808080) & M32
            r1 = (((q1 * spec.scale + bias + f1 * spec.delta) & M32) ^ 0x80808080) & M32
            out[lane] = (r0, r1)
        return out

    raise AssertionError(f"unexpected mode {mode} for {code}")


def _unpack_s8_lanes(lane_pairs: list[tuple[int, int]]) -> np.ndarray:
    mat = np.zeros((16, 16), dtype=np.int32)
    for lane, (h0, h1) in enumerate(lane_pairs):
        g, c = lane >> 2, lane & 3
        for h, word in ((0, h0), (1, h1)):
            for v in range(4):
                b = (word >> (8 * v)) & 0xFF
                mat[2 * g + h, 4 * c + v] = b - 256 if b >= 128 else b
    return mat


@pytest.mark.parametrize("code", ["fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75"])
@pytest.mark.parametrize("lean", [False, True])
@pytest.mark.parametrize("low_mode", ["coal3", "shfl"])
def test_low_decoders_bit_exact_vs_reference(code, lean, low_mode):
    rng = np.random.default_rng(106200 + hash((code, lean, low_mode)) % 9973)
    w = ref_low.CODES[code].words
    tiles = rng.integers(0, 1 << 32, size=(32, w), dtype=np.uint64)
    q_ref = ref_low.decode_codes(tiles, code)
    s8_ref = ref_low.s8_fragment(q_ref, code).reshape(32, 16, 16).numpy()
    with fitq_a8_decoder_override({"low_coal3_mode": low_mode}):
        for t in range(32):
            got = _unpack_s8_lanes(_emulate_decoder_tile([int(x) for x in tiles[t]], f"fitq_{code}", lean=lean))
            np.testing.assert_array_equal(got, s8_ref[t])


@pytest.mark.parametrize("fq2p5_mode", ["shfl", "lds4", "lds3p"])
@pytest.mark.parametrize("lean", [False, True])
def test_fq2p5_all_loader_variants_bit_exact(fq2p5_mode, lean):
    rng = np.random.default_rng(206200 + hash((fq2p5_mode, lean)) % 9973)
    w = ref_v4.CODES["fq2p5"].words
    tiles = rng.integers(0, 1 << 32, size=(64, w), dtype=np.uint64)
    q_ref = ref_v4.decode_codes(tiles, "fq2p5").reshape(64, 16, 16).numpy().astype(np.int32)
    mul, offset = fitq2_s8_fragment("fq2p5")
    s8_ref = q_ref * mul - offset
    with fitq_a8_decoder_override({"fq2p5_mode": fq2p5_mode}):
        for t in range(64):
            got = _unpack_s8_lanes(_emulate_decoder_tile([int(x) for x in tiles[t]], "fq2p5", lean=lean))
            np.testing.assert_array_equal(got, s8_ref[t])


@pytest.mark.parametrize(
    ("code", "fitq_name", "ovr"),
    [
        ("fq3p5", "fitq_q2k3p5", {"fq3p5_mode": "lds3"}),
        ("fq3p5", "fitq_q2k3p5", {"fq3p5_mode": "shfl"}),
        ("fq4p5", "fitq_q3k4p5", {"fq4p5_mode": "lds4"}),
        ("fq4p5", "fitq_q3k4p5", {"fq4p5_mode": "shfl"}),
        ("fq5", "fitq_q3k5", {}),
    ],
)
@pytest.mark.parametrize("lean", [False, True])
def test_v4_non_k8_decoders_bit_exact_vs_reference(code, fitq_name, ovr, lean):
    rng = np.random.default_rng(106300 + hash((code, lean, tuple(ovr.items()))) % 9973)
    w = ref_v4.CODES[code].words
    tiles = rng.integers(0, 1 << 32, size=(32, w), dtype=np.uint64)
    q_ref = ref_v4.decode_codes(tiles, code).reshape(32, 16, 16).numpy().astype(np.int32)
    kind2 = fitq2_kind(fitq_name)
    mul, offset = fitq2_s8_fragment(kind2)
    s8_ref = q_ref * mul - offset
    with fitq_a8_decoder_override(ovr):
        for t in range(32):
            got = _unpack_s8_lanes(_emulate_decoder_tile([int(x) for x in tiles[t]], kind2, lean=lean))
            np.testing.assert_array_equal(got, s8_ref[t])


def test_warp_ballot_backward_scan_matches_serial_and_respects_bounds():
    """Verify 32-lane ballot backward scan matches serial pos_in_run and never reads < zone_lo."""
    rng = np.random.default_rng(106224)
    for run_lens in ([1, 2, 3, 31, 32, 33, 64, 65, 97], list(rng.integers(1, 50, size=12))):
        arr = []
        for eid, ln in enumerate(run_lens):
            arr.extend([eid] * int(ln))
        n = len(arr)
        for zone_lo in (0, min(5, n - 1), min(37, n - 1)):
            for rb_try in range(zone_lo, n):
                comb = arr[rb_try]
                # Serial oracle
                p = rb_try
                while p > zone_lo and arr[p - 1] == comb:
                    p -= 1
                exp = rb_try - p
                # 32-lane ballot scan
                pos = 0
                base_rb = rb_try
                while True:
                    m = 0
                    for plane in range(32):
                        idx = base_rb - 1 - plane
                        if idx >= zone_lo:
                            assert zone_lo <= idx < rb_try
                            diff = int(arr[idx] != comb)
                        else:
                            diff = 1
                        if diff:
                            m |= 1 << plane
                    if m != 0:
                        pos += (m & -m).bit_length() - 1
                        break
                    pos += 32
                    base_rb -= 32
                assert pos == exp, (zone_lo, rb_try, exp, pos)


def test_one_source_table_mutation_propagates_to_ptx(monkeypatch):
    orig = FITQ2_LOW_CODES["fq1p5"]
    alt = orig._replace(centre2=orig.centre2 - 2)
    monkeypatch.setitem(FITQ2_LOW_CODES, "fq1p5", alt)
    assert fitq_a8_mode("fitq_fq1p5") == "low_coal3"
    ptx_orig = "\n".join(_s8_conv_ptx(2, orig.centre2, ["r0", "r1"]))
    ptx_alt = "\n".join(_s8_conv_ptx(2, FITQ2_LOW_CODES["fq1p5"].centre2, ["r0", "r1"]))
    assert ptx_orig != ptx_alt


def test_r2_sm120_and_sm121_planning_and_isolation(monkeypatch):
    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    scored = [
        (20050, 20100), (20075, 20125), (20100, 20150), (20125, 20175),
        (20150, 2020), (20175, 2020), (20175, 10325),
        (2020, 2030), (2030, 4), (10235, 10345), (4, 1035),
    ]
    kw_1k = dict(
        size_m=1024, moe_block_size=64, warp_specialized=True, activations="a8",
        broadcast_suh=True, ws_dynamic_tiles=True,
    )
    kw_2k = dict(kw_1k, size_m=2048)
    for b0, b1 in scored:
        k120_1k, _ = dispatch(aot_target.TARGETS["sm120"], tier0_bits=b0, tier1_bits=b1, **kw_1k)
        assert k120_1k._fitq2_r2_a8 and k120_1k.ws_fp16_gate and not k120_1k.ws_m128_fc1
        k120_2k, _ = dispatch(aot_target.TARGETS["sm120"], tier0_bits=b0, tier1_bits=b1, **kw_2k)
        assert k120_2k._fitq2_r2_a8 and k120_2k.ws_m128_fc1 and k120_2k.ws_m128_fc2
        k121_2k, _ = dispatch(
            aot_target.TARGETS["sm121"], tier0_bits=b0, tier1_bits=b1,
            ws_shared_fc1_rotation=True, **kw_2k,
        )
        assert k121_2k._fitq2_r2_a8 and k121_2k.ws_m128_fc1 and k121_2k.ws_m128_ws_fc2

    # GLM Flash cap=2048 (shared_suh_routes = 56): SM120 uses M=128 for max_tw>=36 (3.5+4.5, 4+5),
    # SM121 uses M=128 for max_tw>=20 (1.75+2.5 .. 4+5); cap=2752 (76 >= 64) always uses M=128.
    k_glmf_2k, _ = dispatch(
        aot_target.TARGETS["sm120"], tier0_bits=20175, tier1_bits=10325,
        hidden_size=4096, intermediate_size=2048,
        tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288,
        top_k=8, **kw_2k,
    )
    assert k_glmf_2k._fitq2_r2_a8 and not k_glmf_2k.ws_m128_fc1 and not k_glmf_2k.ws_m128_fc2
    k_glmf_2k_45, _ = dispatch(
        aot_target.TARGETS["sm120"], tier0_bits=4, tier1_bits=1035,
        hidden_size=4096, intermediate_size=2048,
        tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288,
        top_k=8, **kw_2k,
    )
    assert k_glmf_2k_45._fitq2_r2_a8 and k_glmf_2k_45.ws_m128_fc1 and k_glmf_2k_45.ws_m128_ws_fc2
    k_glmf2_2k_175, _ = dispatch(
        aot_target.TARGETS["sm121"], tier0_bits=20175, tier1_bits=10325,
        hidden_size=4096, intermediate_size=1024,
        tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288,
        top_k=8, ws_shared_fc1_rotation=True, **kw_2k,
    )
    assert (
        k_glmf2_2k_175._fitq2_r2_a8
        and k_glmf2_2k_175.ws_m128_fc1
        and k_glmf2_2k_175.ws_m128_ws_fc2
        and k_glmf2_2k_175._m128_fc1_layout["use_fp16_gate"] == 0
    )
    kw_2752 = dict(kw_1k, size_m=2752)
    k_glmf_2752, _ = dispatch(
        aot_target.TARGETS["sm120"], tier0_bits=20175, tier1_bits=10325,
        hidden_size=4096, intermediate_size=2048,
        tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288,
        top_k=8, **kw_2752,
    )
    assert (
        k_glmf_2752._fitq2_r2_a8
        and k_glmf_2752.ws_m128_fc1
        and k_glmf_2752.ws_m128_ws_fc2
    )
    k_glmf2_2752, _ = dispatch(
        aot_target.TARGETS["sm121"], tier0_bits=20175, tier1_bits=10325,
        hidden_size=4096, intermediate_size=1024,
        tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288,
        top_k=8, ws_shared_fc1_rotation=True, **kw_2752,
    )
    assert (
        k_glmf2_2752._fitq2_r2_a8
        and k_glmf2_2752.ws_m128_fc1
        and k_glmf2_2752.ws_m128_ws_fc2
        and k_glmf2_2752._m128_fc1_layout["use_fp16_gate"] == 1
    )

    # FITQ 1.0 (4, 1046) and all 13 single-code flat programs stay strictly off _fitq2_r2_a8!
    k46, _ = dispatch(aot_target.TARGETS["sm121"], tier0_bits=4, tier1_bits=1046, **kw_2k)
    assert not k46._fitq2_r2_a8 and not k46.ws_m128_fc1
    for flat_b in (20050, 20075, 20100, 20125, 20150, 20175, 2020, 10325, 2030, 10235, 4, 10345, 1035):
        k120_f, _ = dispatch(aot_target.TARGETS["sm120"], tier0_bits=flat_b, tier1_bits=flat_b, **kw_2k)
        k121_f, _ = dispatch(
            aot_target.TARGETS["sm121"], tier0_bits=flat_b, tier1_bits=flat_b,
            ws_shared_fc1_rotation=True, **kw_2k,
        )
        assert not k120_f._fitq2_r2_a8 and not k121_f._fitq2_r2_a8

    # Overrides produce distinct cache keys
    k_def, _ = dispatch(aot_target.TARGETS["sm120"], tier0_bits=20175, tier1_bits=10325, **kw_1k)
    with fitq_a8_decoder_override({"fq2p5_mode": "lds4"}):
        k_lds4, _ = dispatch(aot_target.TARGETS["sm120"], tier0_bits=20175, tier1_bits=10325, **kw_1k)
    with fitq2_r2_override({"m64_up_tmp": False}):
        k_nouptmp, _ = dispatch(aot_target.TARGETS["sm120"], tier0_bits=20175, tier1_bits=10325, **kw_1k)
    assert len({k_def.__cache_key__, k_lds4.__cache_key__, k_nouptmp.__cache_key__}) == 3
