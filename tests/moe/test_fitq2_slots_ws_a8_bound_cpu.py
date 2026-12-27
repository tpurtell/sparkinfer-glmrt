"""WS INT8 prefill slots, host side (CPU only): the weight-scale bound, the code magnitudes and the fused-reduce shift
against references that share no code with the library: exact rational arithmetic and the code tables of
``tests/_reference``."""
from __future__ import annotations

import math
from dataclasses import MISSING, fields
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8_host as host
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8 import WS8S_CLASSES, WS8S_MARKERS
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import (
    FITQ_WS_A8_CODE_MAX_MAG,
    FITQ_WS_A8_MAX_ACCUM_SHIFT,
    FITQ_WS_A8_MIN_ACCUM_SHIFT,
    compute_fitq_ws_a8_accum_shift,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    _descriptor_bits,
    _fitq_q_code_max_mag,
    fitq_q_default_unit,
)
from b12x.moe._shared.trellis_codebooks import FITQ_Q_WIDTHS, trellis_tile_u32
from tests._reference import fitq2_lowbit as lowref
from tests._reference import fitq2_trellis as ref2

HIDDEN = 256


def _ref(code: str):
    return lowref if code in lowref.CODES else ref2


def _unit(code: str) -> Fraction:
    """The code's FP32 unit, from the reference table."""
    return Fraction(float(np.array([_ref(code).CODES[code].unit_bits], dtype="<u4").view("<f4")[0]))


def reference_magnitude(code: str) -> Fraction:
    """Largest ``|q - centre| * unit``: ``q`` lies in ``[0, 2 * centre]``."""
    return Fraction(_ref(code).CODES[code].centre2, 2) * _unit(code)


def library_magnitude(code: str) -> float:
    marker = WS8S_MARKERS[code]
    q_code = FITQ_Q_WIDTHS.get(marker)
    if q_code is None:
        return float(FITQ_WS_A8_CODE_MAX_MAG[marker])
    return _fitq_q_code_max_mag(q_code, fitq_q_default_unit(q_code))


def reference_bound(srows, magnitudes, svh, hidden, broadcast_svh, row2, descriptor_bits):
    """``(B_w2, B_eff)`` by plain loops over down experts and H128 blocks. A product of two FP32 values is exact in
    FP64, and rounding is monotone, so the largest FP32 product is the rounded largest exact product."""
    blocks = hidden // 128
    svh = svh.float().numpy().reshape(-1, blocks, 128)
    mask = (1 << descriptor_bits) - 1
    bounds = []
    for s, table in enumerate(srows):
        table = table.float().numpy().reshape(-1, blocks, 128)
        experts = [(e, d & mask) for e, d in enumerate(row2) if d >= 0 and d >> descriptor_bits == s
                   and (d & mask) < table.shape[0]]
        every_row = not broadcast_svh and experts and max(e for e, _ in experts) >= svh.shape[0]
        best = 0.0
        for e, local in experts:
            for b in range(blocks):
                rows = svh[0:1] if broadcast_svh else svh if every_row else svh[e:e + 1]
                best = max(best, float(np.abs(table[local, b]).max()) * float(np.abs(rows[:, b]).max()))
        bounds.append(float(np.float32(best)))
    return max(bounds), float(max(Fraction(m) * Fraction(b) for m, b in zip(magnitudes, bounds)))


def reference_shift(inter: int, top_k: int, bits: int, b_eff: float) -> int:
    """Largest shift up to 126 with ``top_k * 2 * sqrt(128) * inter * 127 * b_eff * rho * 2^shift + top_k`` within the
    signed accumulator, in exact rationals (``sqrt(128)`` rounded up at 2^-120)."""
    if b_eff == 0.0:
        return 0
    one = 1 << 120
    root = Fraction(math.isqrt(128 * one * one) + 1, one)
    rho = max(Fraction(1001, 1000), 1 + Fraction(4 * (inter + 64), 1 << 24))
    worst = top_k * 2 * inter * 127 * Fraction(b_eff) * rho * root
    budget = (1 << (bits - 1)) - 1 - top_k
    shift = FITQ_WS_A8_MAX_ACCUM_SHIFT
    while worst * Fraction(2) ** shift > budget:
        shift -= 1
    return shift


# ------------------------------------------------------------------------------------------------ code magnitudes
@pytest.mark.parametrize("code", WS8S_CLASSES["X"])
def test_code_magnitude_is_centre_times_unit_of_the_reference_table(code):
    assert Fraction(library_magnitude(code)) == reference_magnitude(code)


@pytest.mark.parametrize("code", WS8S_CLASSES["X"])
def test_no_decodable_tile_exceeds_the_code_magnitude(code):
    """Every bit pattern is a legal tile: random, all-zero and all-one tiles decode into ``[0, 2 * centre]``."""
    ref = _ref(code)
    spec = ref.CODES[code]
    rng = np.random.default_rng(1477 + WS8S_MARKERS[code])
    raw = rng.integers(-32768, 32768, size=(258, 2 * spec.words), dtype=np.int16)
    raw[256], raw[257] = 0, -1
    q = ref.decode_codes(raw.tobytes(), code)
    assert int(q.min()) >= 0 and int(q.max()) <= spec.centre2
    largest = max(abs(Fraction(int(v)) - Fraction(spec.centre2, 2)) for v in (q.min(), q.max())) * _unit(code)
    assert largest <= Fraction(library_magnitude(code))


# ------------------------------------------------------------------------------------------------ weight-scale bound
def _bound_case(seed, k, experts, *, svh_rows=None, holes=False):
    g = torch.Generator().manual_seed(seed)
    bits = 9
    slots = torch.randint(0, k, (experts,), generator=g).tolist()
    slots[:k] = range(k)
    seen, row2 = [0] * k, []
    for s in slots:
        row2.append((s << bits) | seen[s])
        seen[s] += 1
    if holes:
        row2[experts - 1] = -1                         # an expert without a down projection
        row2[experts - 2] = (0 << bits) | 500          # a local index past slot 0's table
    srows = [(torch.rand(seen[s] * HIDDEN, generator=g) * 8 - 4).to(torch.float32) for s in range(k)]
    rows = experts if svh_rows is None else svh_rows
    svh = (torch.rand(rows * HIDDEN, generator=g) * 3 - 1.5).to(torch.float16)
    desc = torch.tensor([0] * (2 * experts) + row2, dtype=torch.int32)
    return bits, row2, desc, srows, svh


@pytest.mark.parametrize("form", ["per_expert", "broadcast", "short_table", "holes"])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_slot_bound_equals_the_exact_reference(seed, k, form):
    experts = 12
    bits, row2, desc, srows, svh = _bound_case(
        100 * seed + k, k, experts, svh_rows={"broadcast": 1, "short_table": 3}.get(form), holes=form == "holes")
    mags = [57.0, 120.0, 31.5, 9.25][:k]
    got = host.compute_fitq_w2_scale_bound_slots(
        w2_srows=srows, code_max_mag=mags, down_svh=svh, hidden_size=HIDDEN, broadcast_svh=form == "broadcast",
        descriptor_map=desc, descriptor_bits=bits, total_experts=experts)
    assert got == reference_bound(srows, mags, svh, HIDDEN, form == "broadcast", row2, bits)
    assert got[0] > 0.0


def test_slot_without_down_experts_adds_nothing():
    bits, row2, desc, srows, svh = _bound_case(9, 2, 8)
    row2 = [d & ((1 << bits) - 1) | (1 << bits) for d in range(8)]           # every expert in slot 1
    desc = torch.tensor([0] * 16 + row2, dtype=torch.int32)
    srows = [srows[0], (torch.arange(8 * HIDDEN) % 7 + 1).to(torch.float32)]
    got = host.compute_fitq_w2_scale_bound_slots(
        w2_srows=srows, code_max_mag=[1e6, 2.0], down_svh=svh, hidden_size=HIDDEN, broadcast_svh=False,
        descriptor_map=desc, descriptor_bits=bits, total_experts=8)
    assert got == reference_bound(srows, [1e6, 2.0], svh, HIDDEN, False, row2, bits)
    assert got[1] == 2.0 * got[0]


# ------------------------------------------------------------------------------------------------ fused-reduce shift
_INTERS = (128, 256, 512, 768, 1024, 1536, 2048, 3584, 4096, 7168, 65536)
_BOUNDS = (1e-45, 1e-30, 1e-6, 2.0 ** -10, 0.37, 1.0, 57.0 * 0.12, 120.0 * 4.0, 1000.0, 65504.0, 65504.0 * 65504.0, 1e20)


@pytest.mark.parametrize("bits", [32, 64])
def test_accum_shift_is_the_largest_safe_shift(bits):
    seen = set()
    for inter in _INTERS:
        for top_k in (1, 2, 8, 10, 16):
            for b_eff in _BOUNDS:
                want = reference_shift(inter, top_k, bits, b_eff)
                if want < FITQ_WS_A8_MIN_ACCUM_SHIFT:
                    with pytest.raises(ValueError, match="split range"):
                        compute_fitq_ws_a8_accum_shift(intermediate_size=inter, top_k=top_k, accum_bits=bits,
                                                       effective_weight_bound=b_eff)
                    continue
                got = compute_fitq_ws_a8_accum_shift(intermediate_size=inter, top_k=top_k, accum_bits=bits,
                                                     effective_weight_bound=b_eff)
                assert got == want, (inter, top_k, b_eff)
                seen.add(got)
    assert FITQ_WS_A8_MAX_ACCUM_SHIFT in seen and min(seen) < 0


def test_accum_shift_random_bounds_and_edges():
    rng = np.random.default_rng(1477)
    for _ in range(4000):
        inter = int(rng.choice(_INTERS))
        top_k = int(rng.integers(1, 33))
        bits = int(rng.choice((32, 64)))
        b_eff = float(np.float32(10.0 ** rng.uniform(-12, 12)))
        want = reference_shift(inter, top_k, bits, b_eff)
        assert want >= FITQ_WS_A8_MIN_ACCUM_SHIFT
        assert compute_fitq_ws_a8_accum_shift(intermediate_size=inter, top_k=top_k, accum_bits=bits,
                                              effective_weight_bound=b_eff) == want, (inter, top_k, bits, b_eff)
    assert compute_fitq_ws_a8_accum_shift(intermediate_size=512, top_k=8, accum_bits=32,
                                          effective_weight_bound=0.0) == 0
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="finite non-negative"):
            compute_fitq_ws_a8_accum_shift(intermediate_size=512, top_k=8, accum_bits=32, effective_weight_bound=bad)
    with pytest.raises(ValueError, match="K-envelope"):
        compute_fitq_ws_a8_accum_shift(intermediate_size=65537, top_k=8, accum_bits=32, effective_weight_bound=1.0)
    with pytest.raises(ValueError, match="accum_bits"):
        compute_fitq_ws_a8_accum_shift(intermediate_size=512, top_k=8, accum_bits=16, effective_weight_bound=1.0)


# ------------------------------------------------------------------------------------------------ the binding
_LAYERS = [("fq2",), ("fq4", "fq5"), ("fq0p5", "fq1p25", "fq2", "fq3"), ("fq1p75", "fq3", "fq6"), ("fq3p5", "fq4p5"),
           ("fq5p5", "fq6", "fq0p75", "fq1"), ("fq1p5", "fq2p5")]


def _launch(experts, top_k, accum_bits, broadcast_svh):
    values = dict(hidden_size=HIDDEN, intermediate_size=HIDDEN, top_k=top_k, total_experts=experts,
                  route_num_experts=experts, trellis_codebook="fitq", tile_order="input_major", activation="silu",
                  slot_class="X", code_menu=host.ws8s_class_menu("X"), broadcast_suh=True,
                  broadcast_svh=broadcast_svh, fitq_ws_a8_accum_bits=accum_bits, fitq_ws_a8_shared_rotation=False,
                  path="a8_prefill")
    return host.FitqSlotsWsA8CompileResult(**{
        f.name: values.get(f.name) for f in fields(host.FitqSlotsWsA8CompileResult)
        if f.default is MISSING and f.default_factory is MISSING})


@pytest.mark.parametrize("broadcast_svh", [False, True], ids=["svh_per_expert", "svh_one_row"])
@pytest.mark.parametrize("accum_bits", [32, 64])
@pytest.mark.parametrize("codes", _LAYERS, ids=["+".join(c) for c in _LAYERS])
def test_binding_certifies_the_reference_bound_and_shift(codes, accum_bits, broadcast_svh):
    """One layer bound on the CPU: its weight-scale bound and shift are those of the exact references, with the code
    magnitudes of the reference tables. All 15 codes occur."""
    experts, top_k, k = 12, 8, len(codes)
    g = torch.Generator().manual_seed(sum(WS8S_MARKERS[c] for c in codes) + accum_bits)
    bits = _descriptor_bits(experts)
    fc1 = [e % k for e in range(experts)]
    fc2 = [(e * 5 + 1) % k for e in range(experts)]
    rows, counts, srows, tiers = [], [], [], []
    for slots in (fc1, fc1, fc2):
        seen, row = [0] * k, []
        for s in slots:
            row.append((s << bits) | seen[s])
            seen[s] += 1
        rows.append(row)
        counts.append(seen)
    for s, code in enumerate(codes):
        marker = WS8S_MARKERS[code]
        gate, down = counts[0][s], counts[2][s]
        plane = (HIDDEN // 16) * (HIDDEN // 16) * trellis_tile_u32(marker)
        srows.append((10.0 ** (torch.rand(down * HIDDEN, generator=g) * 6 - 3)).to(torch.float32))
        tiers.append(SimpleNamespace(
            trellis_codebook="fitq", tile_order="input_major", num_experts=gate,
            w13=torch.zeros(2 * gate * plane, dtype=torch.int32), w2=torch.zeros(down * plane, dtype=torch.int32),
            w13_scale=torch.zeros(4, dtype=torch.uint8), w2_scale=torch.zeros(4, dtype=torch.uint8),
            w13_global_scale=torch.ones(2 * gate * HIDDEN, dtype=torch.float32), w2_global_scale=srows[-1]))
    svh = (torch.rand((1 if broadcast_svh else experts) * HIDDEN, generator=g) * 3 - 1.5).to(torch.float16)
    suh = torch.ones(HIDDEN, dtype=torch.float16)
    rotations = MixedTrellisRotations(intermediate=torch.ones(experts, 3 * HIDDEN, dtype=torch.float16),
                                      gate_suh=suh, up_suh=suh.clone(), down_svh=svh)
    binding = host.bind_fitq2_slots_ws_a8(
        tiers, [WS8S_MARKERS[c] for c in codes], torch.arange(experts, dtype=torch.int32),
        torch.tensor(rows, dtype=torch.int32).reshape(-1), rotations, _launch(experts, top_k, accum_bits, broadcast_svh),
        counts=tuple((counts[0][s], counts[1][s], counts[2][s]) for s in range(k)))
    mags = [float(reference_magnitude(c)) for c in codes]
    b_w2, b_eff = reference_bound(srows, mags, svh, HIDDEN, broadcast_svh, rows[2], bits)
    assert binding.w2_fitq_scale_bound == b_w2
    assert binding.fitq_ws_a8_accum_shift == reference_shift(HIDDEN, top_k, accum_bits, b_eff)
    assert binding.fitq_ws_a8_certified is True
