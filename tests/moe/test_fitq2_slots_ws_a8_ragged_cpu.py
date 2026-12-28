"""#1537: ragged expert width on the WS INT8 prefill slots, host side (CPU only).

The binding of a ragged layer: its storage contract, its ragged map, and the fixed-point FC2 shift. The shift is
certified for the launch's ``intermediate_size`` (the largest width) from the row scales of the experts that have a
block. Shown with exact rational arithmetic:

- at full width the ragged binding's bound and shift are the numbers of today's binding of the same layer;
- for any widths the shift keeps every token's worst case inside the accumulator (each expert's K sum is bounded by
  its own width, which is at most the largest), and it is never lower than the shift today's kernel gets for the same
  layer expanded to the full width (no precision is given away); it differs from it only when an expert without a
  block held the layer's largest row scale;
- the row scales of an expert without a block may hold anything (NaN here) without entering the bound.
"""
from __future__ import annotations

import math
from dataclasses import MISSING, fields
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8_host as host
from b12x.moe._shared.kernels.w4a16.fitq2_slots import ragged_map_words
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8 import WS8S_MARKERS
from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations, _descriptor_bits
from b12x.moe._shared.trellis_codebooks import trellis_tile_u32
from tests.moe.test_fitq2_slots_ws_a8_bound_cpu import reference_bound, reference_magnitude, reference_shift

HIDDEN = 256
EXPERTS, TOP_K = 12, 8
LAYERS = [("fq2",), ("fq4", "fq5"), ("fq0p5", "fq1p25", "fq2", "fq3"), ("fq1p75", "fq3", "fq6"),
          ("fq5p5", "fq6", "fq0p75", "fq1")]


def _launch(max_blocks: int, accum_bits: int, ragged: bool):
    values = dict(hidden_size=HIDDEN, intermediate_size=128 * max_blocks, top_k=TOP_K, total_experts=EXPERTS,
                  route_num_experts=EXPERTS, trellis_codebook="fitq", tile_order="input_major", activation="silu",
                  slot_class="X", code_menu=host.ws8s_class_menu("X"), broadcast_suh=True, broadcast_svh=False,
                  fitq_ws_a8_accum_bits=accum_bits, fitq_ws_a8_shared_rotation=False, path="a8_prefill")
    launch = host.FitqSlotsWsA8CompileResult(**{
        f.name: values.get(f.name) for f in fields(host.FitqSlotsWsA8CompileResult)
        if f.default is MISSING and f.default_factory is MISSING})
    object.__setattr__(launch, "ragged", ragged)
    return launch


def _layer(codes, n_blocks, max_blocks, seed, *, nan_empty=False):
    """A ragged layer's host-side form (zero weights; only sizes and row scales matter to the binding)."""
    g = torch.Generator().manual_seed(seed)
    k, bits = len(codes), _descriptor_bits(EXPERTS)
    fc1 = [e % k for e in range(EXPERTS)]
    fc2 = [(e * 5 + 1) % k for e in range(EXPERTS)]
    rows, counts = [], []
    for slots in (fc1, fc1, fc2):
        seen, row = [0] * k, []
        for s in slots:
            row.append((s << bits) | seen[s])
            seen[s] += 1
        rows.append(row)
        counts.append(seen)
    counts = tuple((counts[0][s], counts[1][s], counts[2][s]) for s in range(k))
    srow = (10.0 ** (torch.rand((EXPERTS, HIDDEN), generator=g) * 6 - 3)).to(torch.float32)
    tiers, srows = [], []
    for s, code in enumerate(codes):
        block = 8 * (HIDDEN // 16) * trellis_tile_u32(WS8S_MARKERS[code])
        f1 = [e for e in range(EXPERTS) if fc1[e] == s]
        f2 = [e for e in range(EXPERTS) if fc2[e] == s]
        b13, b2 = 2 * sum(n_blocks[e] for e in f1), sum(n_blocks[e] for e in f2)
        table = torch.stack([torch.full((HIDDEN,), float("nan")) if nan_empty and not n_blocks[e] else srow[e]
                             for e in f2]).reshape(-1) if f2 else torch.zeros(0)
        srows.append(table)
        tiers.append(SimpleNamespace(
            trellis_codebook="fitq", tile_order="input_major", num_experts=max(len(f1), 1),
            w13=torch.zeros(max(b13 * block, 4), dtype=torch.int32), w2=torch.zeros(max(b2 * block, 4), dtype=torch.int32),
            w13_scale=torch.zeros(4, dtype=torch.uint8), w2_scale=torch.zeros(4, dtype=torch.uint8),
            w13_global_scale=torch.ones(b13 * 128, dtype=torch.float32), w2_global_scale=table))
    svh = (torch.rand(EXPERTS * HIDDEN, generator=g) * 3 - 1.5).to(torch.float16)
    suh = torch.ones(HIDDEN, dtype=torch.float16)
    rotations = MixedTrellisRotations(intermediate=torch.ones(EXPERTS, 3 * 128 * max_blocks, dtype=torch.float16),
                                      gate_suh=suh, up_suh=suh.clone(), down_svh=svh)
    return SimpleNamespace(tiers=tiers, codes=[WS8S_MARKERS[c] for c in codes], counts=counts, rows=rows, bits=bits,
                           descriptor=torch.tensor(rows, dtype=torch.int32).reshape(-1), rotations=rotations,
                           srow=srow, srows=srows, svh=svh, fc2=fc2,
                           mags=[float(reference_magnitude(c)) for c in codes])


def _bind(layer, launch, n_blocks=None, matrix=False):
    descriptor = layer.descriptor.view(3, EXPERTS) if matrix else layer.descriptor
    return host.bind_fitq2_slots_ws_a8(layer.tiers, layer.codes, torch.arange(EXPERTS, dtype=torch.int32),
                                       descriptor, layer.rotations, launch, counts=layer.counts,
                                       **({} if n_blocks is None else {"n_blocks": n_blocks}))


def _exact_worst(inter: int, b_eff: Fraction) -> Fraction:
    one = 1 << 120
    root = Fraction(math.isqrt(128 * one * one) + 1, one)
    rho = max(Fraction(1001, 1000), 1 + Fraction(4 * (inter + 64), 1 << 24))
    return TOP_K * 2 * inter * 127 * b_eff * rho * root


def _random_blocks(max_blocks, seed):
    g = torch.Generator().manual_seed(seed)
    n = torch.randint(0, max_blocks + 1, (EXPERTS,), generator=g).tolist()
    for i, v in zip(torch.randperm(EXPERTS, generator=g)[:3].tolist(), (0, 1, max_blocks)):
        n[i] = v
    return n


@pytest.mark.parametrize("accum_bits", [32, 64])
@pytest.mark.parametrize("codes", LAYERS, ids=["+".join(c) for c in LAYERS])
def test_full_width_shift_is_todays_number(codes, accum_bits):
    max_blocks = HIDDEN // 128      # the uniform storage check of today's binding wants I = the layer's width
    full = [max_blocks] * EXPERTS
    layer = _layer(codes, full, max_blocks, 1537)
    today = _bind(layer, _launch(max_blocks, accum_bits, False))
    ragged = _bind(layer, _launch(max_blocks, accum_bits, True), full)
    assert ragged.fitq_ws_a8_accum_shift == today.fitq_ws_a8_accum_shift
    assert ragged.w2_fitq_scale_bound == today.w2_fitq_scale_bound
    assert today.ragged_map is None and ragged.ragged_map is not None


@pytest.mark.parametrize("accum_bits", [32, 64])
@pytest.mark.parametrize("max_blocks", [2, 7, 56])
@pytest.mark.parametrize("codes", LAYERS, ids=["+".join(c) for c in LAYERS])
def test_ragged_shift_is_safe_and_gives_no_precision_away(codes, max_blocks, accum_bits):
    inter = 128 * max_blocks
    for seed in range(6):
        n = _random_blocks(max_blocks, 100 * seed + max_blocks)
        layer = _layer(codes, n, max_blocks, 1537 + seed, nan_empty=True)
        b = _bind(layer, _launch(max_blocks, accum_bits, True), n)
        shift = b.fitq_ws_a8_accum_shift
        words, _ = ragged_map_words(layer.rows, layer.counts, n, gated=True, descriptor_bits=layer.bits,
                                    max_blocks=max_blocks)
        assert b.ragged_map.tolist() == words
        # The reference bound over the experts that have a block (an empty one is taken out of the descriptor).
        live_row = [d if n[e] else -1 for e, d in enumerate(layer.rows[2])]
        clean = [torch.nan_to_num(t, nan=0.0) for t in layer.srows]
        b_w2, b_eff = reference_bound(clean, layer.mags, layer.svh, HIDDEN, False, live_row, layer.bits)
        assert b.w2_fitq_scale_bound == b_w2
        assert shift == reference_shift(inter, TOP_K, accum_bits, b_eff)
        # Safe: any top-k experts, each with its own width, stay inside the accumulator at this shift.
        limit = (1 << (accum_bits - 1)) - 1
        per_expert = []
        for e in range(EXPERTS):
            if n[e]:
                _, eff_e = reference_bound(clean, layer.mags, layer.svh, HIDDEN, False,
                                           [d if i == e else -1 for i, d in enumerate(layer.rows[2])], layer.bits)
                per_expert.append(_exact_worst(128 * n[e], Fraction(eff_e)) / TOP_K)
        worst_token = sum(sorted(per_expert, reverse=True)[:TOP_K])
        assert worst_token * Fraction(2) ** shift + TOP_K <= limit
        # No precision given away: today's kernel on the same layer expanded to the full width (every expert in the
        # bound, also the empty ones) gets this shift or a lower one, and the same one when the largest product is
        # not an empty expert's.
        srow_all = [torch.stack([layer.srow[e] for e in range(EXPERTS) if layer.fc2[e] == s]).reshape(-1)
                    if any(layer.fc2[e] == s for e in range(EXPERTS)) else torch.zeros(0)
                    for s in range(len(codes))]
        _, eff_all = reference_bound(srow_all, layer.mags, layer.svh, HIDDEN, False, layer.rows[2], layer.bits)
        expanded = reference_shift(inter, TOP_K, accum_bits, eff_all)
        assert shift >= expanded
        if eff_all == b_eff:
            assert shift == expanded


def test_ragged_binding_refusals():
    n = _random_blocks(4, 7)
    layer = _layer(("fq2", "fq4"), n, 4, 1)
    with pytest.raises(ValueError, match="binds with n_blocks"):
        _bind(layer, _launch(4, 32, True))
    with pytest.raises(ValueError, match="binds with n_blocks"):
        _bind(layer, _launch(4, 32, False), n)
    with pytest.raises(ValueError, match="must hold E="):
        _bind(layer, _launch(4, 32, True), n[:-1])
    bad = list(n)
    bad[0] = 5
    with pytest.raises(ValueError, match="blocks"):
        _bind(layer, _launch(4, 32, True), bad)
    wrong = list(n)
    live = next(e for e in range(EXPERTS) if 0 < n[e] < 4)
    wrong[live] += 1
    with pytest.raises(ValueError, match="slot ABI \\(ragged\\)"):
        _bind(layer, _launch(4, 32, True), wrong)
    # Without the exclusion a NaN row scale of an empty expert would refuse the layer.
    layer = _layer(("fq2", "fq4"), n, 4, 1, nan_empty=True)
    _bind(layer, _launch(4, 32, True), n)


# ------------------------------------------------------------------------------- the padded emulator (GPU oracle)
@pytest.mark.parametrize("gate_mode", ["s10", "fp16"])
@pytest.mark.parametrize("codes", [("fq2", "fq5"), ("fq1p25", "fq4"), ("fq3p5", "fq6")], ids="+".join)
def test_padding_an_expert_with_zero_blocks_changes_no_bit_of_the_emulator(codes, gate_mode, monkeypatch):
    """The GPU test's oracle for tokens that mix widths is the prefill emulator on experts padded to the largest
    width with blocks that are exactly zero. Shown here: for tokens on experts of one width, the padded emulation
    gives the bits of the emulation of a uniform layer of that width (activations, block scales, output); the padded
    blocks are 0 with a scale of 0."""
    import numpy as np

    from tests.moe import test_fitq2_slots_ws_a8_ragged as gpu
    from tests.moe import test_fitq_q_routed_experts as q
    from tests.moe import test_fitq_routed_experts as base

    hidden, imax, top_k = 256, 384, 2
    widths = [1, 1, 2, 2, 3]                             # blocks per expert; expert 5 has none
    fc1, fc2 = (0, 1, 0, 1, 0, 1), (1, 0, 1, 0, 1, 0)
    markers = tuple(gpu.MARKERS[c] for c in codes)
    cpu = torch.device("cpu")
    g = torch.Generator().manual_seed(1537)
    g_row = (torch.randint(0, 2, (hidden,), generator=g) * 2 - 1).to(torch.float16)
    u_row = (torch.randint(0, 2, (hidden,), generator=g) * 2 - 1).to(torch.float16)

    def proj(kk, nn, slot, role, e):
        p = base.FitqProjection(kk, nn, markers[slot], 1_537_000 + 31 * e + role, cpu)
        return SimpleNamespace(trellis=p.trellis, srow=p.srow, suh=p.suh, svh=p.svh)

    gate = {e: proj(hidden, 128 * n, fc1[e], 0, e) for e, n in enumerate(widths)}
    up = {e: proj(hidden, 128 * n, fc1[e], 1, e) for e, n in enumerate(widths)}
    down = {e: proj(128 * n, hidden, fc2[e], 2, e) for e, n in enumerate(widths)}
    for name, tiers in (("GATE_TIERS", fc1), ("UP_TIERS", fc1), ("DOWN_TIERS", fc2)):
        monkeypatch.setattr(base, name, tiers)
    x = (torch.randn((8, hidden), generator=g) * 0.05).to(torch.bfloat16)
    w = torch.softmax(torch.randn((8, top_k), generator=g), dim=-1)
    ids = torch.tensor([[0, 1], [1, 0], [0, -1], [2, 3], [3, 2], [4, 5], [0, 2], [5, 5]], dtype=torch.int32)
    kw = dict(gate_mode=gate_mode, rot16_mode=True, broadcast_suh=True, accum_shift=18, accum_bits=32)

    def pad(d, role, slots, suh):
        return [SimpleNamespace(**gpu._padded(d.get(e), role, codes[slots[e]], hidden, imax, suh)) for e in range(6)]

    with np.errstate(all="ignore"):
        pq, psc, pout = q._emulate_fitq2_ws_a8_cpu(x, ids, w, pad(gate, 0, fc1, g_row), pad(up, 1, fc1, u_row),
                                                   pad(down, 2, fc2, g_row), markers, **kw)
    assert not pout[7].view(torch.int16).any(), "a token of experts without a block is not +0.0"
    assert not pq[14:16].any() and not psc[14:16].any()
    for blocks, rows in ((1, [0, 1, 2]), (2, [3, 4])):
        members = [e for e, n in enumerate(widths) if n == blocks]

        def uni(d, suh):
            # Every list entry needs this width; only the members are routed.
            out = []
            for e in range(6):
                p = d[e] if e in members else d[members[0]]
                out.append(SimpleNamespace(trellis=p.trellis, srow=p.srow, suh=suh if suh is not None else p.suh,
                                           svh=p.svh))
            return out

        monkeypatch.setattr(base, "GATE_TIERS", tuple(fc1[e] if e in members else fc1[members[0]] for e in range(6)))
        monkeypatch.setattr(base, "UP_TIERS", base.GATE_TIERS)
        monkeypatch.setattr(base, "DOWN_TIERS", tuple(fc2[e] if e in members else fc2[members[0]] for e in range(6)))
        with np.errstate(all="ignore"):
            uq, usc, uout = q._emulate_fitq2_ws_a8_cpu(x[rows], ids[rows], w[rows], uni(gate, g_row), uni(up, u_row),
                                                       uni(down, None), markers, **kw)
        for name, tiers in (("GATE_TIERS", fc1), ("UP_TIERS", fc1), ("DOWN_TIERS", fc2)):
            monkeypatch.setattr(base, name, tiers)
        routes = [r * top_k + s for r in rows for s in range(top_k)]
        live = [i for i, r in enumerate(routes) if int(ids.reshape(-1)[r]) >= 0]
        sel = [routes[i] for i in live]
        assert uq[live].any()
        assert np.array_equal(pq[sel, : 128 * blocks], uq[live]), f"{blocks} blocks: INT8 activations"
        assert np.array_equal(psc[sel, :blocks].view(np.uint32), usc[live].view(np.uint32)), f"{blocks} blocks: scales"
        assert not pq[sel, 128 * blocks:].any() and not psc[sel, blocks:].any(), f"{blocks} blocks: padded blocks"
        assert torch.equal(pout[rows].view(torch.int16), uout.view(torch.int16)), f"{blocks} blocks: output bits"
        assert uout.view(torch.int16).any()


@pytest.mark.parametrize("matrix", [False, True], ids=["flat_descriptor", "matrix_descriptor"])
def test_an_expert_without_a_block_binds_with_a_flat_and_a_matrix_descriptor(matrix):
    """The binding accepts the descriptor as ``[3 * E]`` or ``[3, E]``; an expert without a block (NaN row scales)
    is left out of the bound either way, with the same bound, shift and map (review #50344)."""
    n = _random_blocks(4, 11)
    assert n.count(0) >= 1
    layer = _layer(("fq2", "fq4", "fq5"), n, 4, 3, nan_empty=True)
    got = _bind(layer, _launch(4, 32, True), n, matrix=matrix)
    flat = _bind(layer, _launch(4, 32, True), n)
    assert got.fitq_ws_a8_accum_shift == flat.fitq_ws_a8_accum_shift
    assert got.w2_fitq_scale_bound == flat.w2_fitq_scale_bound and math.isfinite(got.w2_fitq_scale_bound)
    assert got.ragged_map.tolist() == flat.ragged_map.tolist()
    assert layer.descriptor.tolist() == torch.tensor(layer.rows, dtype=torch.int32).reshape(-1).tolist(), \
        "the caller's descriptor was changed"
