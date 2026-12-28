"""#1537: FC2 row scales of 2^-126 (FORMAT-3b: the row scale of an all-zero row) and the WS INT8 prefill's fixed-point
shift, on the CPU.

The prefill derives ONE shift per layer and rank from the largest ``row scale x SVH`` product of any H128 block of any
down expert (``compute_fitq_w2_scale_bound_slots`` -> ``compute_fitq_ws_a8_accum_shift``). Shown here, with exact
rational arithmetic as the reference:

- tiny rows inside a block, a tiny block and a tiny expert beside normal ones leave the bound and the shift of the
  normal rows as they were (the bound is a maximum; a tiny row can only lower it when nothing else is left);
- a layer whose down experts are all tiny gets a shift that is still certified for the exact products, also where the
  library's FP32 product of the bound is not exact (subnormal) or rounds to 0;
- in the device arithmetic (the emulator's FC2 lines: row scale, H128, token scale, SVH, round to integer): tiny rows
  change no integer of their block, a tiny expert under a normal layer's shift adds exactly 0, and an all-tiny layer
  stays inside the accumulator.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8_host as host
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8 import WS8S_CLASSES
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import (
    FITQ_WS_A8_MAX_ACCUM_SHIFT,
    compute_fitq_ws_a8_accum_shift,
)
from tests.moe import test_fitq_q_routed_experts as q
from tests.moe.test_fitq2_slots_ws_a8_bound_cpu import library_magnitude

TINY = 2.0 ** -126
HIDDEN = 512
EXPERTS = 6
MAGS = sorted({library_magnitude(c) for c in WS8S_CLASSES["X"]})


def _tables(seed: int):
    gen = torch.Generator().manual_seed(seed)
    srow = torch.exp(torch.randn((EXPERTS, HIDDEN), generator=gen) * 2.0 - 4.0).float()
    svh = (torch.exp(torch.randn((EXPERTS, HIDDEN), generator=gen) * 0.3)
           * torch.where(torch.rand((EXPERTS, HIDDEN), generator=gen) < 0.5, -1.0, 1.0)).half()
    return srow, svh


def _bound(srow, svh, mag):
    desc = torch.cat([torch.zeros(2 * EXPERTS, dtype=torch.int32), torch.arange(EXPERTS, dtype=torch.int32)])
    return host.compute_fitq_w2_scale_bound_slots(
        w2_srows=[srow.reshape(-1)], code_max_mag=[mag], down_svh=svh.reshape(-1), hidden_size=HIDDEN,
        broadcast_svh=False, descriptor_map=desc, descriptor_bits=9, total_experts=EXPERTS)


def _exact_bound(srow, svh) -> Fraction:
    """Largest exact ``max|srow| x max|svh|`` over experts and H128 blocks."""
    s = srow.double().abs().reshape(EXPERTS, -1, 128).amax(-1)
    v = svh.double().abs().reshape(EXPERTS, -1, 128).amax(-1)
    return max(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(s.reshape(-1).tolist(), v.reshape(-1).tolist()))


def _exact_worst(inter: int, top_k: int, b_eff: Fraction) -> Fraction:
    """The certified bound of ``sum_r |v_r|`` before the shift (compute_fitq_ws_a8_accum_shift), sqrt(128) rounded up."""
    one = 1 << 120
    root = Fraction(math.isqrt(128 * one * one) + 1, one)
    rho = max(Fraction(1001, 1000), 1 + Fraction(4 * (inter + 64), 1 << 24))
    return top_k * 2 * inter * 127 * b_eff * rho * root


def _limit(bits: int) -> int:
    return (1 << (bits - 1)) - 1


@pytest.mark.parametrize("where", ["rows", "block", "expert"])
@pytest.mark.parametrize("seed", range(4))
def test_tiny_rows_beside_normal_rows_keep_the_bound_and_the_shift(seed, where):
    srow, svh = _tables(1537 + seed)
    # The largest product sits in expert 0, block 0; the tiny rows go elsewhere.
    srow[0, :128] *= 64.0
    plain = srow.clone()
    gen = torch.Generator().manual_seed(seed)
    if where == "rows":
        for e in range(EXPERTS):
            for b in range(HIDDEN // 128):
                rows = torch.randperm(128, generator=gen)[: 1 + (e + b) % 5]
                keep = srow[e, 128 * b: 128 * (b + 1)].argmax()
                srow[e, 128 * b + rows[rows != keep]] = TINY
    elif where == "block":
        srow[2, 128:256] = TINY
    else:
        srow[3] = TINY
    assert bool((srow == TINY).any())
    for mag in MAGS:
        assert _bound(srow, svh, mag) == _bound(plain, svh, mag)
        b_eff = _bound(srow, svh, mag)[1]
        for inter, top_k, bits in ((512, 8, 32), (7168, 8, 32), (7168, 10, 64), (65536, 16, 32)):
            shift = compute_fitq_ws_a8_accum_shift(intermediate_size=inter, top_k=top_k, accum_bits=bits,
                                                   effective_weight_bound=b_eff)
            exact = _exact_worst(inter, top_k, Fraction(mag) * _exact_bound(srow, svh))
            # FP32 rounding of the bound product (2^-24 relative) is inside the 1.001 the shift's rho carries.
            assert exact / Fraction(1001, 1000) * Fraction(2) ** shift + top_k <= _limit(bits)


@pytest.mark.parametrize("svh_value", [1.0, 0.75, 2.0 ** -13, 2.0 ** -14 * 1.5, 2.0 ** -20 * 1.25, 2.0 ** -24])
def test_all_tiny_layer_shift_is_certified_for_the_exact_products(svh_value):
    """Every down row 2^-126: the library's FP32 bound product is subnormal (not exact below |svh| = 2^-13, and 0 at
    the smallest FP16 value). The shift it gives still keeps the exact worst case inside the accumulator."""
    srow = torch.full((EXPERTS, HIDDEN), TINY)
    svh = torch.full((EXPERTS, HIDDEN), svh_value).half()
    assert float(svh[0, 0]) == svh_value
    exact_b = _exact_bound(srow, svh)
    for mag in MAGS:
        b_w2, b_eff = _bound(srow, svh, mag)
        assert b_w2 == float(np.float32(float(exact_b)))          # the FP32 product, rounded to nearest
        for inter, top_k, bits in ((128, 1, 32), (512, 8, 32), (7168, 8, 32), (7168, 10, 64), (65536, 16, 32),
                                   (65536, 64, 64)):
            shift = compute_fitq_ws_a8_accum_shift(intermediate_size=inter, top_k=top_k, accum_bits=bits,
                                                   effective_weight_bound=b_eff)
            assert 0 <= shift <= FITQ_WS_A8_MAX_ACCUM_SHIFT
            exact = _exact_worst(inter, top_k, Fraction(mag) * exact_b)
            assert exact * Fraction(2) ** shift + top_k <= _limit(bits)
            if b_w2 != float(exact_b):
                # Where the FP32 product is not exact the shift is at its cap (or 0 for a bound of 0) and the exact
                # worst case uses less than 2^20 of the 2^31 counts: the rounding cannot matter.
                assert shift == (0 if b_eff == 0.0 else FITQ_WS_A8_MAX_ACCUM_SHIFT)
                assert exact * Fraction(2) ** shift < 1 << 20


# ------------------------------------------------------------------------------------- device arithmetic (emulator)
def _fc2_ints(facc, d_scale, sv, wt, e_max, shift, bits=32):
    """The emulator's FC2 epilogue of one route and one H128 block (``q._emulate_fitq2_ws_a8_cpu``, pass 2)."""
    x = np.float32(facc * d_scale)
    h = q._cpu_had128_quad_f32(x[None, :], scaled=False)[0]
    q_shift = max(-252, min(126, shift + 127 - e_max))
    if q_shift < -126:
        q0 = -((-q_shift) >> 1)
        q1 = q_shift - q0
    else:
        q0, q1 = q_shift, 0
    s0 = q._cpu_u32_to_f32(np.uint32((127 + q0) << 23))
    s1 = q._cpu_u32_to_f32(np.uint32((127 + q1) << 23))
    wt = np.float32(wt)
    if q1 == 0 and (q0 <= 0 or abs(float(wt)) <= 1.0):
        y = np.float32(np.float32(h * np.float32(wt * s0)) * sv)
    elif q1 == 0:
        y = np.float32(np.float32(np.float32(h * s0) * sv) * wt)
    else:
        y = np.float32(np.float32(np.float32(h * s0) * np.float32(wt * s1)) * sv)
    if bits == 64:
        y = np.where(sv != np.float32(0.0), y, np.float32(0.0))
    assert np.isfinite(y).all()
    return np.rint(y).astype(np.int64)


def _route(rng, inter, mag, a_sc):
    """One route's FC2 K sums at up to the certified extreme: ``|facc| <= I * 127 * a_sc`` times the code magnitude
    (folded into the row scale below), and its token exponent for weight ``wt`` (subnormal products lifted to 1)."""
    facc = np.float32(rng.uniform(-1.0, 1.0, 128) * inter * 127.0 * a_sc)
    facc[rng.integers(0, 128, 4)] = np.float32(inter * 127.0 * a_sc)       # some at the extreme
    wt = np.float32(rng.uniform(0.01, 1.0))
    e_max = max(int(np.float32(np.float32(a_sc) * wt).view(np.uint32) >> 23) & 0xFF, 1)
    return facc, wt, e_max


@pytest.mark.parametrize("unit", [1.0, 2.0 ** -3, 2.0 ** -9, 2.0 ** -23, 2.0 ** -24])
@pytest.mark.parametrize("a_sc", [1e-6, 1e-2, 3.0, 2.0 ** 40, 2.0 ** -100])
def test_device_arithmetic_tiny_rows_change_nothing_around_them(unit, a_sc):
    """Tiny rows in a block of normal rows: every integer of the block equals the one with those rows at exactly 0;
    a block (expert) of only tiny rows under the layer's shift adds exactly 0."""
    rng = np.random.default_rng(1537)
    inter, top_k, mag = 7168, 8, MAGS[-1]
    for trial in range(200):
        srow = np.float32(np.exp(rng.normal(-4.0, 2.0, 128)))
        sv = np.float32(rng.choice([-1.0, 1.0], 128) * np.exp(rng.normal(0.0, 0.3, 128)) / np.sqrt(128.0))
        b_eff = float(mag * np.float32(srow.max() * np.abs(sv).max() * np.sqrt(128.0)))
        shift = compute_fitq_ws_a8_accum_shift(intermediate_size=inter, top_k=top_k, accum_bits=32,
                                               effective_weight_bound=b_eff)
        facc, wt, e_max = _route(rng, inter, mag, a_sc)
        tiny = rng.permutation(128)[: 1 + trial % 100]
        d_scale = np.float32(srow * np.float32(mag))
        with_tiny = d_scale.copy()
        with_tiny[tiny] = np.float32(np.float32(TINY) * np.float32(unit))       # FP32 product of the kernel
        zeroed = d_scale.copy()
        zeroed[tiny] = np.float32(0.0)
        got = _fc2_ints(facc, with_tiny, sv, wt, e_max, shift)
        assert np.array_equal(got, _fc2_ints(facc, zeroed, sv, wt, e_max, shift))
        assert int(np.abs(got).max()) * top_k <= _limit(32)
        # A whole tiny block under the same (normal) shift: nothing.
        all_tiny = np.full(128, np.float32(np.float32(TINY) * np.float32(unit)), dtype=np.float32)
        assert not _fc2_ints(facc, all_tiny, sv, wt, e_max, shift).any()


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("a_sc", [2.0 ** -140, 2.0 ** -100, 1e-6, 1.0, 2.0 ** 60, 2.0 ** 100])
def test_device_arithmetic_all_tiny_layer_stays_inside_the_accumulator(a_sc, bits):
    """Every down row 2^-126, shift 126: the integers are finite, small, and their top-k sum fits."""
    rng = np.random.default_rng(15370)
    inter, top_k = 7168, 8
    for mag in (MAGS[0], MAGS[-1]):
        sv = np.float32(rng.choice([-1.0, 1.0], 128) / np.sqrt(128.0))
        b_eff = mag * float(np.float32(TINY))
        shift = compute_fitq_ws_a8_accum_shift(intermediate_size=inter, top_k=top_k, accum_bits=bits,
                                               effective_weight_bound=b_eff)
        assert shift == FITQ_WS_A8_MAX_ACCUM_SHIFT
        d_scale = np.full(128, np.float32(np.float32(TINY) * np.float32(mag)), dtype=np.float32)
        for _ in range(50):
            facc, wt, e_max = _route(rng, inter, 1.0, a_sc)
            got = _fc2_ints(facc, d_scale, sv, wt, e_max, shift, bits)
            assert int(np.abs(got).max()) * top_k <= _limit(32)
