"""Duel-kernel ready checklist for the paired low-bit routed kernels (#1052): engine row counts and stress.

Run by the checklist jobs (plain, and under compute-sanitizer synccheck / memcheck), not by the default suite:
- prefill at the engine's row counts (2048, 2752, 4096) on the real exporter geometries (Qwen4-35B-A3B H2048/I512,
  GLM-5.3-Flash H4096/I2048): A16 bitwise against the oracle, INT8 within C6's bounds of the A16 result;
- repeated launches (``B12X_LOWBIT_STRESS`` times, default 2000) with a second stream running another expert layer
  on the same card, every output compared bit for bit with the first, for decode A16, decode INT8 and both prefills.
Pairs: fq0p5+fq2 (V=16 split), fq0p75+fq3 (xchg, fine-bit high code), fq1p5+fq4 (fq4 high side).

#1053 (general multi-code kernel, ticket f): the same checklist for layers of three and four codes, the fixed sets
T1-T6 of ``benchmarks/bench_fitq2_general.py``, through the general slot backend
(``B12X_FITQ2_GENERAL``: ``auto`` = the tree's ``fitq2_slots.bench_backend()``, skipped while no tree has one;
``paired-proxy`` runs the pair set P:fq1p5+fq2 on today's paired kernels to check this machinery):
- decode (A16 at capacities 1 and 80, routed INT8 at 1 and 64) and WS A16 prefill at the engine rows, bitwise
  against the per-expert oracle (it takes any number of codes), every row equal to its single-row run;
- the slot order permuted gives the same bits; per-unit mixing (an expert's FC1 and FC2 in different slots);
- ``B12X_LOWBIT_STRESS`` repeats under a second stream, bit for bit, on every route.
"""

from __future__ import annotations

import os

import pytest
import torch

from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    bind_mixed_trellis,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from tests.moe import test_fitq_q_routed_experts as q
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_fitq2_lowbit_routed import _check, _units
from tests.moe.test_mul1_routed_experts import _sm12x_available

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

PAIRS = [(20050, 2020), (20075, 2030), (20150, 4), (20050, 20100)]
PAIR_IDS = ["fq0p5+fq2", "fq0p75+fq3", "fq1p5+fq4", "fq0p5+fq1"]
QWEN = (2048, 512, (64, 256, 64, 256))
GLMF = (4096, 2048, (64, 256, 64, 256))
ENGINE_ROWS = [2048, 2752, 4096]


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize("shape", [QWEN, GLMF], ids=["q4", "glmf"])
def test_checklist_ws_a16_engine_rows_bitwise(shape, bits):
    _check(4096, 64, "static", shape, bits, seed_salt=41, rows_list=ENGINE_ROWS)


# The FITQ 2.0 pairs next to each other in the shipped mixes, plus one with fq6 (static unit).
ROTATION_PAIRS = PAIRS + [(20075, 20125), (20125, 20175), (20175, 10325), (2020, 2030), (2030, 4), (10235, 10345),
                          (4, 1035), (20175, 1046)]


@pytest.mark.parametrize("bits", ROTATION_PAIRS, ids=lambda b: f"{b[0]}+{b[1]}")
@pytest.mark.parametrize("shape,capacity,limit", [(QWEN, 2048, None), (GLMF, 2048, 10.0), (GLMF, 4096, 10.0)],
                         ids=["q4-m2048", "glmf-m2048", "glmf-m4096"])
def test_checklist_ws_a16_rotation_rule_bitwise(shape, capacity, limit, bits):
    """The top-8 capacities where the paired programs' FC1 rotation follows the flat rule on SM120 (#1099): Qwen4
    2048 rotates in the FC1 tiles, GLM Flash TP1 in the separate launch."""
    rows = [1, capacity // 2 + 1, capacity] + ([2752] if capacity > 2752 else [])
    launch = _check(capacity, 64, "dynamic", shape, bits, seed_salt=47, rows_list=rows, top_k=8, swiglu_limit=limit,
                    assign=tuple(t * 4 for t in (base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS)))
    sm120 = torch.cuda.get_device_capability() == (12, 0)
    assert launch.ws_prerotate == (sm120 and shape is GLMF)


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
def test_checklist_ws_a8_engine_rows(bits):
    launches, bound, buffers, (x, weights, ids), _ = q._a8_pair(4096, 64, True, QWEN, bits, units=_units(bits))
    for rows in ENGINE_ROWS:
        for buf in buffers:
            buf.output.fill_(float("nan"))
        want = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[0], buffers[0]).clone()
        got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[1], buffers[1]).clone()
        torch.cuda.synchronize()
        assert torch.isfinite(got).all()
        rel_l2, cos, kl = q._a8_metrics(got, want)
        assert rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, f"{bits} rows={rows}: {rel_l2} {cos} {kl}"


def _bound(bits, capacity, block, shape, **kwargs):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, inter, tile = shape
    experts, top_k = 4, 2
    tiers, mapping, descriptor, rotations, *_, counts = base._tiered_fixture(
        hidden, inter, tile, "silu", device, seed=1_052_600 + capacity + bits[0], bits=bits)
    slots = max_packed_route_slots(capacity * top_k, block, experts)
    launch = compile_mixed_trellis(
        size_m=capacity, hidden_size=hidden, intermediate_size=inter, tier0_num_experts=counts[0][0],
        tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block - 1) // block, sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile, tier0_bits=bits[0],
        tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=block, rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16", direct_topk_routes=False, **kwargs)
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                 gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]),
                                 fitq_units=_units(bits))
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    gen = torch.Generator(device="cpu").manual_seed(capacity + bits[0])
    x = (torch.randn((capacity, hidden), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=gen)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((capacity, top_k), generator=gen), dim=-1).to(device)
    keep = (tiers, mapping, descriptor, rotations, binding, buffers, x, ids, weights)
    return (lambda: run_bound_mixed_trellis(x, weights, ids, binding, buffers)), buffers, keep


_STRESS = {
    "a16-decode": (64, 8, {}),
    "a8-decode": (64, 8, {"activations": "a8", "a8_decode": True}),
    "a16-prefill": (1024, 64, {"warp_specialized": True}),
    "a8-prefill": (1024, 64, {"warp_specialized": True, "activations": "a8"}),
}


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize("route", list(_STRESS))
def test_checklist_repeat_under_load_bitwise(route, bits):
    """Every launch of N equals the first, bit for bit, while a second stream runs another expert layer."""
    capacity, block, kwargs = _STRESS[route]
    n = int(os.environ.get("B12X_LOWBIT_STRESS", "2000"))
    run, buffers, keep = _bound(bits, capacity, block, QWEN, **kwargs)
    load, _, keep_load = _bound((2020, 2030), 1024, 64, QWEN, warp_specialized=True)
    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(main):
        first = run().clone()
    torch.cuda.synchronize()
    assert torch.isfinite(first).all()
    bad = torch.zeros((), dtype=torch.int64, device=first.device)
    for _ in range(n):
        with torch.cuda.stream(side):
            load()
        with torch.cuda.stream(main):
            out = run()
            bad += (out.view(torch.int16) != first.view(torch.int16)).any().to(torch.int64)
    torch.cuda.synchronize()
    assert int(bad) == 0, f"{route} {bits}: {int(bad)} of {n} launches differ from the first"
    del keep, keep_load


# ---------------------------------------------------------------------------------------------- #1053 triples
from benchmarks import bench_fitq2_general as general_bench  # noqa: E402
from tests.moe.test_fitq2_routed_a8_decode import reference_a8_routed_moe  # noqa: E402

GENERAL = general_bench.load_general(os.environ.get("B12X_FITQ2_GENERAL", "auto"))
GENERAL_SETS = list(general_bench.TRIPLES) + ["P:fq1p5+fq2"]
_GENERAL_ROUTES = {
    "a16-decode": ((1, 80), 8, {}),
    "a8-decode": ((1, 64), 8, {"activations": "a8", "a8_decode": True}),
    "a16-prefill": ((4096,), 64, {"warp_specialized": True}),
}


def _general_layer(set_name, pattern, experts=8):
    """A small layer of the set: every code in some slot, FC1 and FC2 slots drawn separately (per-unit mixing)."""
    codes = general_bench.by_bytes(general_bench.SETS[set_name])
    k = len(codes)
    fc1 = tuple(e % k for e in range(experts))
    fc2 = tuple(min(e // 2, k - 1) for e in range(experts))       # different FC1 and FC2 counts per code (MCQ layers)
    layer = general_bench.LayerSpec(codes, fc1, fc2)
    if pattern == "perm":
        layer = layer.permuted(tuple(reversed(range(k))))
    return layer


def _general_fixture(layer, shape, seed):
    """The slot ABI form (``general_bench.SlotLayer``) of ``layer`` from oracle projections, and the projections."""
    from dataclasses import replace

    from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations, fitq_row_scale_table
    from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights

    device = torch.device("cuda", torch.cuda.current_device())
    hidden, inter, tile = shape
    E = layer.experts
    bits = [general_bench.MARKERS[c] for c in layer.codes]

    def code(e, which):
        return general_bench.MARKERS[layer.code_of(e)[which]]

    gate = [base.FitqProjection(hidden, inter, code(e, 0), seed + 7 * e, device) for e in range(E)]
    up = [base.FitqProjection(hidden, inter, code(e, 0), seed + 7 * e + 1, device) for e in range(E)]
    down = [base.FitqProjection(inter, hidden, code(e, 1), seed + 7 * e + 2, device) for e in range(E)]
    for projections, which in ((gate, 0), (up, 0), (down, 1)):
        for e, proj in enumerate(projections):
            unit = _units((code(e, which),))[0]
            if unit is not None:
                proj.scale = q._scale(proj, code(e, which), unit)
    rotations = MixedTrellisRotations(
        intermediate=torch.cat((torch.stack([p.svh for p in gate]), torch.stack([p.svh for p in up]),
                                torch.stack([p.suh for p in down])), dim=1).contiguous(),
        gate_suh=torch.stack([p.suh for p in gate]).contiguous(), up_suh=torch.stack([p.suh for p in up]).contiguous(),
        down_svh=torch.stack([p.svh for p in down]).contiguous())
    tiers = []
    for s, marker in enumerate(bits):
        f1 = [e for e in range(E) if layer.fc1[e] == s]
        f2 = [e for e in range(E) if layer.fc2[e] == s]
        dummy = base.FitqProjection(hidden, inter, marker, seed + 997 * (s + 1), device)
        dummy2 = base.FitqProjection(inter, hidden, marker, seed + 991 * (s + 1), device)
        n = max(len(f1), len(f2), 1)      # prepare takes one leading count; tight_payload trims to g and d
        pad = lambda xs, d: xs + [d] * (n - len(xs))  # noqa: E731
        w13 = torch.stack((torch.stack(pad([gate[e].trellis for e in f1], dummy.trellis)),
                           torch.stack(pad([up[e].trellis for e in f1], dummy.trellis)))).contiguous()
        w2 = torch.stack(pad([down[e].trellis for e in f2], dummy2.trellis)).contiguous()
        rows = (f1 + [0] * n)[:n]
        prepared = prepare_trellis256_moe_weights(
            w13, w2, hidden_size=hidden, intermediate_size=inter, num_experts=n, activation="silu",
            fc1_tile_n=tile[1], fc2_tile_n=tile[3], params_dtype=torch.float16, w13_layout="trellis_t256_proj",
            trellis_bits=marker, codebook="fitq", gate_suh=rotations.gate_suh[rows].contiguous(),
            up_suh=rotations.up_suh[rows].contiguous(), intermediate_rotations=rotations.intermediate[rows].contiguous(),
            down_svh=rotations.down_svh[rows].contiguous(), tile_config=tile)
        t13, t2 = general_bench.tight_payload(prepared.w13, prepared.w2, 2, len(f1), len(f2))
        tiers.append(replace(prepared, w13=t13, w2=t2, num_experts=max(len(f1), 1), w13_global_scale=fitq_row_scale_table(
            [gate[e].srow for e in f1] + [up[e].srow for e in f1], device=device, dtype=torch.float32),
            w2_global_scale=fitq_row_scale_table([down[e].srow for e in f2], device=device, dtype=torch.float32)))
    slot = general_bench.SlotLayer(
        layer, tuple(bits), tuple(tiers), layer.counts(),
        torch.tensor(layer.slot_descriptor(), dtype=torch.int32, device=device),
        torch.arange(E, dtype=torch.int32, device=device), rotations, E,
        torch.zeros(16, dtype=torch.int32, device=device))
    return slot, (gate, up, down, rotations)


def _general_bound(set_name, pattern, capacity, block, shape, seed, **kwargs):
    """(run(rows), oracle(rows), buffers, keep) of one general layer at ``capacity`` (live rows exact)."""
    layer = _general_layer(set_name, pattern)
    if GENERAL is None:
        pytest.skip("no general slot kernel on this tree (#1053 tickets b-e)")
    path = "a8d" if kwargs.get("a8_decode") else ("a16p" if kwargs.get("warp_specialized") else "a16d")
    why = GENERAL.refuse(path, [general_bench.MARKERS[c] for c in layer.codes])
    if why:
        pytest.skip(f"{GENERAL.name}: {why}")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, inter, tile = shape
    E, top_k = layer.experts, 2
    slot, (gate, up, down, rotations) = _general_fixture(layer, shape, seed)
    routes = max_packed_route_slots(capacity * top_k, block, E)
    options = dict(size_m=capacity, hidden_size=hidden, intermediate_size=inter, route_num_experts=E, top_k=top_k,
                   max_m_blocks=(routes + block - 1) // block, sms=int(props.multi_processor_count),
                   max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile,
                   trellis_codebook="fitq", moe_block_size=block, rotation_input_dtype="bf16",
                   full_rotation_output_dtype="bf16", direct_topk_routes=False, **kwargs)
    launch = GENERAL.compile(options, list(slot.markers))
    binding = GENERAL.bind(launch, slot)
    buffers = GENERAL.buffers(launch, device, int(props.multi_processor_count))
    gen = torch.Generator(device="cpu").manual_seed(seed + capacity)
    x = (torch.randn((capacity, hidden), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=gen)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((capacity, top_k), generator=gen), dim=-1).to(device)

    def run(rows):
        return GENERAL.run(x[:rows], weights[:rows], ids[:rows], binding, buffers)

    def oracle(rows):
        if kwargs.get("a8_decode"):
            return reference_a8_routed_moe(x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations)
        return base.reference_fitq_routed_moe(x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
                                              activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16,
                                              tile_k=tile[0])

    return run, oracle, buffers, (slot, binding, buffers, x, ids, weights)


@pytest.mark.parametrize("pattern", ["mixed", "perm"])
@pytest.mark.parametrize("set_name", GENERAL_SETS)
@pytest.mark.parametrize("route", list(_GENERAL_ROUTES))
def test_checklist_general_rows_bitwise(route, set_name, pattern):
    """Every admitted capacity, first and last rows plus the engine rows (prefill): bitwise vs the oracle, row 0
    equal across row counts; the permuted slot order must give the same bits (same seed, same experts)."""
    caps, block, kwargs = _GENERAL_ROUTES[route]
    shape = QWEN
    for cap in caps:
        run, oracle, buffers, keep = _general_bound(set_name, pattern, cap, block, shape, 1_053_600 + cap, **kwargs)
        first = None
        rows_list = ENGINE_ROWS if cap > 128 else sorted({1, min(3, cap), cap})
        for rows in rows_list:
            buffers.output.fill_(float("nan"))
            got = run(rows).clone()
            torch.cuda.synchronize()
            want = oracle(rows)
            if kwargs.get("activations") == "a8" and not kwargs.get("a8_decode"):
                rel_l2, cos, kl = q._a8_metrics(got, want)
                assert rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (route, set_name, rows)
            else:
                assert torch.equal(got.view(torch.int16), want.view(torch.int16)), \
                    f"{route} {set_name} {pattern} cap={cap} rows={rows}: differs from the oracle"
            first = got[0].clone() if first is None else first
            assert torch.equal(got[0], first), f"{route} {set_name} cap={cap} rows={rows}: row 0 differs"
        del keep


@pytest.mark.parametrize("set_name", GENERAL_SETS)
@pytest.mark.parametrize("route", list(_STRESS))
def test_checklist_general_repeat_under_load_bitwise(route, set_name):
    """As test_checklist_repeat_under_load_bitwise, for the general kernel on the fixed sets."""
    capacity, block, kwargs = _STRESS[route]
    n = int(os.environ.get("B12X_LOWBIT_STRESS", "2000"))
    run, _, _, keep = _general_bound(set_name, "mixed", capacity, block, QWEN, 1_053_700, **kwargs)
    load, _, keep_load = _bound((2020, 2030), 1024, 64, QWEN, warp_specialized=True)
    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(main):
        first = run(capacity).clone()
    torch.cuda.synchronize()
    assert torch.isfinite(first).all()
    bad = torch.zeros((), dtype=torch.int64, device=first.device)
    for _ in range(n):
        with torch.cuda.stream(side):
            load()
        with torch.cuda.stream(main):
            out = run(capacity)
            bad += (out.view(torch.int16) != first.view(torch.int16)).any().to(torch.int64)
    torch.cuda.synchronize()
    assert int(bad) == 0, f"{route} {set_name}: {int(bad)} of {n} launches differ from the first"
    del keep, keep_load
