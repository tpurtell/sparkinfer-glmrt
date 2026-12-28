"""#1053 ticket (b): the FITQ 2.0 slot ABI on the routed INT8 decode, bitwise on the GPU.

Oracle: ``fitq2_slots_helpers.reference_a8_routed_moe`` (the A16 routed oracle with the bit-exact CPU INT8
GEMM), per expert, so it takes any number of codes. Every layer of the fixed set (DESIGN-1053 section 5.1: T1-T6,
the INT8 pairs of P, every code alone for F) and every pattern runs through the class binary of its codes:

- every row of 64 equals its single-row run on a capacity-1 program, and both equal the oracle;
- for each capacity in {1, 4, 8, 16, 24, 32, 64}, one captured live-rows graph replays every live count, bitwise,
  with poisoned scratch, the tail untouched and no allocation, under frozen kernel resolution;
- the permuted slot order gives the same bits; two layers with different code subsets replay in one graph on one
  binary; a layer gives the same bits on every class binary that holds its codes;
- both tile orders (input-major and N64-major).
Engine geometry Qwen4-35B-A3B (H2048 I512, top-8 of 16 experts here); GLM Flash and NemoChonk (ungated) spot sets.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.fitq2_routed import fitq2_stage_routed_words
from b12x.moe._shared.kernels.w4a16.fitq2_slots import (
    bind_mixed_trellis_slots,
    compile_fitq2_slots,
    make_slot_buffers,
    run_bound_mixed_trellis_slots,
)
from b12x.moe._shared.kernels.w4a16.fitq2_slots_a8_decode import A8S_CLASSES, a8s_class_for, a8s_class_menu
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    compile_mixed_trellis,
    fitq_q_default_unit,
    fitq_row_scale_table,
)
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from b12x.moe._shared.trellis_codebooks import FITQ, trellis_tile_u32
from tests.moe import test_fitq_q_routed_experts as q
from tests.moe import test_fitq_routed_experts as base
from tests.moe.fitq2_slots_helpers import _restage_tier_n64, reference_a8_routed_moe
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

MARKERS = {"fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175,
           "fq2": 2020, "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235, "fq4": 4, "fq4p5": 10345, "fq6": 1046}
TRIPLES = {"T1": ("fq1p25", "fq1p75", "fq2"), "T2": ("fq1", "fq1p5", "fq2p5"), "T3": ("fq1p5", "fq1p75", "fq2p5"),
           "T4": ("fq0p75", "fq2", "fq4"), "T5": ("fq0p5", "fq1p25", "fq2", "fq3"), "T6": ("fq1p75", "fq3", "fq6")}
# #1054's scored pairs the INT8 decode runs (fq4+fq5 is class X's, tested in test_fitq2_slots_fq5p5.py).
PAIRS = [("fq0p5", "fq1"), ("fq0p75", "fq1p25"), ("fq1", "fq1p5"), ("fq1p25", "fq1p75"), ("fq1p5", "fq2"),
         ("fq1p75", "fq2"), ("fq1p75", "fq2p5"), ("fq2", "fq3"), ("fq3", "fq4"), ("fq3p5", "fq4p5")]
SETS = {**TRIPLES, **{f"P:{a}+{b}": (a, b) for a, b in PAIRS}}
CAPACITIES = (1, 4, 8, 16, 24, 32, 64)
ORDERS = ("input_major", "n64_major")
QWEN = (2048, 512, (64, 256, 64, 256))
GLMF = (4096, 2048, (64, 256, 64, 256))
NEMO = (768, 4096, (64, 256, 64, 256))
EXPERTS, TOP_K, ROWS = 16, 8, 64
RUN2 = {2: (0.75, 0.25), 3: (0.55, 0.35, 0.10), 4: (0.40, 0.30, 0.20, 0.10)}


def _tile_words(code: str) -> int:
    return int(trellis_tile_u32(MARKERS[code]))


def by_bytes(codes):
    """CuteAFD's slot order: ascending tile bytes."""
    order = list(MARKERS)
    return tuple(sorted(set(codes), key=lambda c: (_tile_words(c), order.index(c))))


def _split(n: int, shares) -> list[int]:
    raw = [n * s / sum(shares) for s in shares]
    out = [int(math.floor(r)) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: -(raw[i] - out[i]))[: n - sum(out)]:
        out[i] += 1
    return out


def _assign(n: int, shares, seed: int) -> tuple[int, ...]:
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    out, i = [0] * n, 0
    for s, cnt in enumerate(_split(n, shares)):
        for e in perm[i:i + cnt]:
            out[e] = s
        i += cnt
    return tuple(out)


def patterns(set_name: str) -> list[str]:
    codes = SETS[set_name]
    out = ["hi25", "hi75"] if len(codes) == 2 else ["run2", "equal", "subset"]
    return out + ["split", "aligned", "perm"] + [f"one:{c}" for c in by_bytes(codes)]


def make_layer(set_name: str, pattern: str, experts: int = EXPERTS, seed: int = 1053):
    """``(codes in slot order, fc1 slot per expert, fc2 slot per expert)``; FC1 and FC2 drawn separately."""
    codes = by_bytes(SETS[set_name])
    salt = seed + 7919 * sum(MARKERS[c] for c in codes)
    if pattern.startswith("one:"):
        return (pattern[4:],), (0,) * experts, (0,) * experts
    if pattern.startswith("hi"):
        hi = int(pattern[2:]) / 100
        shares = (1 - hi, hi)
    elif pattern == "subset":
        codes, shares = (codes[0], codes[-1]), (0.5, 0.5)
    elif pattern == "equal":
        shares = (1 / len(codes),) * len(codes)
    else:
        shares = RUN2[len(codes)]
    fc1 = _assign(experts, shares, salt + 1)
    fc2 = fc1 if pattern == "aligned" else _assign(experts, shares[::-1] if pattern == "split" else shares, salt + 2)
    if pattern == "perm":
        order = tuple(reversed(range(len(codes))))
        inv = {old: new for new, old in enumerate(order)}
        codes = tuple(codes[o] for o in order)
        fc1, fc2 = tuple(inv[s] for s in fc1), tuple(inv[s] for s in fc2)
    # Drop codes no projection uses (a resident slot holds at least one expert), keeping the slot order.
    used = [s for s in range(len(codes)) if s in fc1 or s in fc2]
    remap = {s: i for i, s in enumerate(used)}
    return tuple(codes[s] for s in used), tuple(remap[s] for s in fc1), tuple(remap[s] for s in fc2)


def slot_descriptor(k: int, fc1, fc2, gated: bool) -> list[int]:
    rows = []
    for proj, slots in (("gate", fc1), ("up", fc1), ("down", fc2)):
        if proj == "gate" and not gated:
            rows += [-1] * len(fc1)
            continue
        seen = [0] * k
        for s in slots:
            rows.append((s << 9) | seen[s])
            seen[s] += 1
    return rows


_PROJ: dict = {}


def _proj(k: int, n: int, code: str, role: int, expert: int, srow_dtype) -> base.FitqProjection:
    """One oracle projection, cached: an expert's (role, code) projection is the same object in every layer, so a
    permuted layer holds exactly the same experts."""
    key = (k, n, code, role, expert, srow_dtype)
    if key not in _PROJ:
        device = torch.device("cuda", torch.cuda.current_device())
        marker = MARKERS[code]
        p = base.FitqProjection(k, n, marker, 1_053_000 + 131 * expert + 17 * role + marker % 9973, device,
                                srow_dtype=srow_dtype)
        if marker not in (4, 1046):
            p.scale = q._scale(p, marker, fitq_q_default_unit(base.CODES[marker]))
        _PROJ[key] = p
    return _PROJ[key]


def build_layer(shape, codes, fc1, fc2, *, gated=True, order="input_major", srow_dtype=torch.float32):
    """The slot ABI form of one layer plus its oracle projections."""
    device = torch.device("cuda", torch.cuda.current_device())
    hidden, inter, tile = shape
    E, k = len(fc1), len(codes)
    gate = [_proj(hidden, inter, codes[fc1[e]], 0, e, srow_dtype) for e in range(E)] if gated else None
    up = [_proj(hidden, inter, codes[fc1[e]], 1, e, srow_dtype) for e in range(E)]
    down = [_proj(inter, hidden, codes[fc2[e]], 2, e, srow_dtype) for e in range(E)]
    inter_rot = ([torch.stack([p.svh for p in gate])] if gated else []) + [
        torch.stack([p.svh for p in up]), torch.stack([p.suh for p in down])]
    rotations = MixedTrellisRotations(
        intermediate=torch.cat(inter_rot, dim=1).contiguous(),
        gate_suh=torch.stack([p.suh for p in gate]).contiguous() if gated else None,
        up_suh=torch.stack([p.suh for p in up]).contiguous(), down_svh=torch.stack([p.svh for p in down]).contiguous())
    planes = 2 if gated else 1
    tiers, counts = [], []
    for s, code in enumerate(codes):
        marker = MARKERS[code]
        f1 = [e for e in range(E) if fc1[e] == s]
        f2 = [e for e in range(E) if fc2[e] == s]
        n = max(len(f1), len(f2), 1)
        dummy13 = _proj(hidden, inter, code, 3, 0, srow_dtype).trellis
        dummy2 = _proj(inter, hidden, code, 4, 0, srow_dtype).trellis
        pad = lambda xs, d: xs + [d] * (n - len(xs))  # noqa: E731
        w13_planes = ([torch.stack(pad([gate[e].trellis for e in f1], dummy13))] if gated else []) + [
            torch.stack(pad([up[e].trellis for e in f1], dummy13))]
        w13 = torch.stack(w13_planes).contiguous() if gated else w13_planes[0].contiguous()
        w2 = torch.stack(pad([down[e].trellis for e in f2], dummy2)).contiguous()
        if not gated:
            tiers.append(_ungated_tier(hidden, inter, code, [up[e] for e in f1], [down[e] for e in f2], order,
                                       srow_dtype, device))
            counts.append((0, len(f1), len(f2)))
            continue
        rows = (f1 + [0] * n)[:n]
        prepared = prepare_trellis256_moe_weights(
            w13, w2, hidden_size=hidden, intermediate_size=inter, num_experts=n,
            activation="silu" if gated else "relu2", fc1_tile_n=tile[1], fc2_tile_n=tile[3],
            params_dtype=torch.float16, w13_layout="trellis_t256_proj", trellis_bits=marker, codebook="fitq",
            gate_suh=rotations.gate_suh[rows].contiguous() if gated else None,
            up_suh=rotations.up_suh[rows].contiguous(), intermediate_rotations=rotations.intermediate[rows].contiguous(),
            down_svh=rotations.down_svh[rows].contiguous(), tile_config=tile)
        v13 = prepared.w13.reshape(planes, n, -1)
        t13 = (v13[0, :1] if not f1 else v13[:, :len(f1)]).reshape(-1).contiguous()
        t2 = prepared.w2.reshape(n, -1)[: max(len(f2), 1)].reshape(-1).contiguous()
        srows13 = ([gate[e].srow for e in f1] if gated else []) + [up[e].srow for e in f1]
        tier = replace(prepared, w13=t13, w2=t2, num_experts=max(len(f1), 1),
                       w13_global_scale=fitq_row_scale_table(srows13, device=device, dtype=srow_dtype),
                       w2_global_scale=fitq_row_scale_table([down[e].srow for e in f2], device=device, dtype=srow_dtype))
        if order == "n64_major":
            tier = _restage_tier_n64(tier, hidden, inter, marker)
        tiers.append(tier)
        counts.append((len(f1) if gated else 0, len(f1), len(f2)))
    descriptor = torch.tensor(slot_descriptor(k, fc1, fc2, gated), dtype=torch.int32, device=device)
    mapping = torch.arange(E, dtype=torch.int32, device=device)
    layer = SimpleNamespace(tiers=tuple(tiers), codes=tuple(MARKERS[c] for c in codes), counts=tuple(counts),
                            descriptor=descriptor, mapping=mapping, rotations=rotations)
    return layer, (gate, up, down, rotations)


def _ungated_tier(hidden, inter, code, ups, downs, order, srow_dtype, device):
    """One ungated slot staged as the NemoChonk fixture stages it (``test_nemochonk_ungated_fitq``):
    ``prepare_trellis256_moe_weights`` takes gated ``trellis_t256_proj`` payloads only. An empty FC1 / FC2 keeps one
    zero plane (CuteAFD's resident-empty projections)."""
    marker = MARKERS[code]
    plane = (hidden // 16) * (inter // 16) * int(trellis_tile_u32(marker))

    def stage(projs):
        if not projs:
            return torch.zeros(plane, dtype=torch.int32, device=device)
        tiles = torch.stack([p.trellis for p in projs]).contiguous().view(torch.int32)
        return fitq2_stage_routed_words(tiles, base.CODES[marker]).contiguous().reshape(-1)

    dummy = torch.zeros(4, dtype=torch.uint8, device=device)
    tier = SimpleNamespace(
        num_experts=max(len(ups), 1), trellis_codebook=FITQ, tile_order="input_major", w13=stage(ups), w2=stage(downs),
        w13_scale=dummy, w2_scale=dummy,
        w13_global_scale=fitq_row_scale_table([p.srow for p in ups], device=device, dtype=srow_dtype),
        w2_global_scale=fitq_row_scale_table([p.srow for p in downs], device=device, dtype=srow_dtype))
    return _restage_tier_n64(tier, hidden, inter, marker) if order == "n64_major" else tier


_LAUNCH: dict = {}


def launch_for(slot_class, capacity, shape, *, order="input_major", live_rows=True, gated=True, experts=EXPERTS,
               top_k=TOP_K, output_dtype="bf16"):
    key = (slot_class, capacity, shape[:2], order, live_rows, gated, experts, top_k, output_dtype)
    if key not in _LAUNCH:
        device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        hidden, inter, tile = shape
        slots = max_packed_route_slots(capacity * top_k, 8, experts)
        kw = dict(size_m=capacity, hidden_size=hidden, intermediate_size=inter, route_num_experts=experts,
                  top_k=top_k, max_m_blocks=(slots + 7) // 8, sms=int(props.multi_processor_count),
                  max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile,
                  trellis_codebook="fitq", moe_block_size=8, rotation_input_dtype="bf16",
                  full_rotation_output_dtype=output_dtype, direct_topk_routes=False, activations="a8", a8_decode=True,
                  live_rows=live_rows, tile_order=order,
                  activation="silu" if gated else CLAMPED_RELU2, swiglu_limit=None if gated else 16.0)
        launch = compile_fitq2_slots(slot_class=slot_class, **kw)
        assert launch.slot_class == slot_class and launch.tile_order == order
        _LAUNCH[key] = (launch, make_slot_buffers(launch, device=device, sms=int(props.multi_processor_count)))
    return _LAUNCH[key]


def inputs(hidden, seed, experts=EXPERTS, top_k=TOP_K, rows=ROWS):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((rows, hidden), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=gen)[:top_k] for _ in range(rows)]).to(device, torch.int32)
    w = torch.softmax(torch.randn((rows, top_k), generator=gen), dim=-1).to(device)
    return x, ids, w


def group_routes(ids, w, experts=EXPERTS, seed=7):
    """Routes of the middle one of three expert groups, as a host passes them after subtracting the group's first
    expert: numbers below 0 and from ``experts`` on belong to other groups; row 1 has no local route. Also the same
    rows with a local expert of weight 0 in place of every foreign route, which add nothing."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shift = (torch.randint(-1, 2, tuple(ids.shape), generator=gen) * experts).to(ids)
    shift[1] = torch.where(torch.arange(ids.shape[1], device=ids.device) % 2 == 0, -experts, experts).to(ids)
    routes, local = ids + shift, shift == 0
    assert bool((routes < 0).any()) and bool((routes >= experts).any()) and bool(local.any())
    return routes, torch.where(local, w, torch.zeros_like(w))


def poison(buffers):
    for name in ("rotation_gate", "rotation_up", "fc1", "activated"):
        getattr(buffers, name).view(torch.uint8).fill_(0xFF)


def bind(layer, launch):
    return bind_mixed_trellis_slots(layer.tiers, layer.codes, layer.mapping, layer.descriptor, layer.rotations,
                                    launch, counts=layer.counts)


def single_rows(layer, slot_class, shape, x, ids, w, *, order, gated=True):
    """Every row alone on the capacity-1 program."""
    launch, buffers = launch_for(slot_class, 1, shape, order=order, live_rows=False, gated=gated)
    b = bind(layer, launch)
    out = []
    for r in range(x.shape[0]):
        poison(buffers)
        buffers.output.fill_(float("nan"))
        out.append(run_bound_mixed_trellis_slots(x[r:r + 1].contiguous(), w[r:r + 1].contiguous(),
                                                 ids[r:r + 1].contiguous(), b, buffers).clone())
    torch.cuda.synchronize()
    return torch.cat(out)


def live_rows_ladder(layer, slot_class, shape, x, ids, w, want, label, *, order, gated=True, caps=CAPACITIES,
                     output_dtype="bf16"):
    """One captured live-rows graph per capacity; every live count replayed bitwise against ``want``."""
    bits = {"bf16": torch.int16, "fp32": torch.int32}[output_dtype]
    live = torch.ones(1, dtype=torch.int32, device=x.device)
    for cap in caps:
        launch, buffers = launch_for(slot_class, cap, shape, order=order, live_rows=True, gated=gated,
                                     output_dtype=output_dtype)
        b = bind(layer, launch)
        xc, wc, ic = x[:cap].contiguous(), w[:cap].contiguous(), ids[:cap].contiguous()
        live.fill_(cap)
        run_bound_mixed_trellis_slots(xc, wc, ic, b, buffers, live_rows_ptr=live)
        torch.cuda.synchronize()
        with kernel_resolution_guard(f"slot a8 decode live rows cap={cap}"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_mixed_trellis_slots(xc, wc, ic, b, buffers, live_rows_ptr=live)
            for rows in range(1, cap + 1):
                poison(buffers)
                buffers.output.fill_(float("nan"))
                live.fill_(rows)
                before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
                got = buffers.output[:rows]
                assert got.dtype == want.dtype and torch.equal(got.view(bits), want[:rows].view(bits)), \
                    f"{label} cap={cap} rows={rows}: differs from the single-row runs"
                if rows < cap:
                    assert torch.isnan(buffers.output[rows:cap]).all(), f"{label} cap={cap} rows={rows}: tail"
        del graph


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", list(SETS))
def test_slots_fixed_set_bitwise_and_live_rows(set_name, order):
    hidden = QWEN[0]
    x, ids, w = inputs(hidden, 1_053_100 + sum(MARKERS[c] for c in SETS[set_name]))
    results = {}
    for pattern in patterns(set_name):
        codes, fc1, fc2 = make_layer(set_name, pattern)
        slot_class = a8s_class_for([MARKERS[c] for c in codes])
        layer, (gate, up, down, rotations) = build_layer(QWEN, codes, fc1, fc2, order=order)
        label = f"{set_name} {pattern} {order} class {slot_class} codes {codes}"
        want = reference_a8_routed_moe(x, ids, w, gate, up, down, rotations)
        alone = single_rows(layer, slot_class, QWEN, x, ids, w, order=order)
        assert_bitwise_equal(alone, want, f"{label}: single-row runs vs the CPU INT8 oracle")
        live_rows_ladder(layer, slot_class, QWEN, x, ids, w, want, label, order=order)
        results[pattern] = want
    # "perm" is the run2 draw (hi25 for pairs: the same 0.75/0.25 shares) with the slot order reversed: same experts,
    # same projections, so the same bits.
    base_pattern = "run2" if "run2" in results else "hi25"
    codes, fc1, fc2 = make_layer(set_name, base_pattern)
    pc, p1, p2 = make_layer(set_name, "perm")
    assert pc != codes and all(pc[p1[e]] == codes[fc1[e]] and pc[p2[e]] == codes[fc2[e]] for e in range(EXPERTS))
    assert torch.equal(results["perm"].view(torch.int16), results[base_pattern].view(torch.int16)), \
        f"{set_name}: permuted slot order changed the bits"


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", ["T1", "T5", "T6"])
def test_slots_permuted_order_same_bits_on_device(set_name, order):
    """Same experts, slot order reversed, on the same binary: the device output is bit-identical."""
    codes, fc1, fc2 = make_layer(set_name, "run2")
    k = len(codes)
    inv = {old: new for new, old in enumerate(reversed(range(k)))}
    pcodes = tuple(reversed(codes))
    p1, p2 = tuple(inv[s] for s in fc1), tuple(inv[s] for s in fc2)
    slot_class = a8s_class_for([MARKERS[c] for c in codes])
    x, ids, w = inputs(QWEN[0], 1_053_200)
    outs = []
    for c, f1, f2 in ((codes, fc1, fc2), (pcodes, p1, p2)):
        layer, oracle = build_layer(QWEN, c, f1, f2, order=order)
        launch, buffers = launch_for(slot_class, 64, QWEN, order=order, live_rows=False)
        b = bind(layer, launch)
        buffers.output.fill_(float("nan"))
        outs.append(run_bound_mixed_trellis_slots(x, w, ids, b, buffers).clone())
    torch.cuda.synchronize()
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
    assert_bitwise_equal(outs[0], reference_a8_routed_moe(x, ids, w, *oracle), f"{set_name} perm oracle")


@pytest.mark.parametrize("order", ORDERS)
def test_slots_layers_with_different_subsets_share_one_binary_in_one_graph(order):
    """Three layers of T5's class (four codes; its first two codes; one code) bound to one binary, replayed in one
    captured graph with their own buffers: each bitwise."""
    x, ids, w = inputs(QWEN[0], 1_053_300)
    specs = [make_layer("T5", "run2"), make_layer("T5", "subset"), make_layer("T5", "one:fq1p25")]
    slot_class = "M"
    assert all(set(c) <= set(A8S_CLASSES[slot_class]) for c, _, _ in specs)
    launch, _ = launch_for(slot_class, 64, QWEN, order=order, live_rows=False)
    device = x.device
    props = torch.cuda.get_device_properties(device)
    runs, wants = [], []
    for codes, fc1, fc2 in specs:
        layer, oracle = build_layer(QWEN, codes, fc1, fc2, order=order)
        b = bind(layer, launch)
        buffers = make_slot_buffers(launch, device=device, sms=int(props.multi_processor_count))
        runs.append((b, buffers, layer))
        wants.append(reference_a8_routed_moe(x, ids, w, *oracle))
    for b, buffers, _ in runs:
        run_bound_mixed_trellis_slots(x, w, ids, b, buffers)
    torch.cuda.synchronize()
    with kernel_resolution_guard("slot layers in one graph"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for b, buffers, _ in runs:
                run_bound_mixed_trellis_slots(x, w, ids, b, buffers)
        for _, buffers, _ in runs:
            poison(buffers)
            buffers.output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
    for (b, buffers, _), want in zip(runs, wants):
        assert_bitwise_equal(buffers.output, want, f"layer {b.codes} in a shared graph")


@pytest.mark.parametrize("set_name", ["T4", "T6"])
def test_slots_class_x_one_route_for_1_8_9_and_64_rows_bitwise(set_name):
    """Class X at Qwen4's geometry: the programs of 1, 8, 9 and 64 rows take the same route (on SM121 the choice is
    by geometry only), and every live count of each replays bitwise against the CPU INT8 oracle."""
    from b12x.moe._shared.kernels.w4a16.fitq2_slots_a8_decode import a8s_routes

    caps = (1, 8, 9, 64)
    if torch.cuda.get_device_capability() == (12, 1):
        routes = {cap: a8s_routes(QWEN[0], QWEN[1], "X", max_rows=cap, sm121=True) for cap in caps}
        assert all(len(r) == 1 for r in routes.values()) and len({r[0][1:] for r in routes.values()}) == 1, routes
    codes, fc1, fc2 = make_layer(set_name, "run2")
    x, ids, w = inputs(QWEN[0], 1_477_200 + sum(MARKERS[c] for c in codes))
    layer, oracle = build_layer(QWEN, codes, fc1, fc2)
    want = reference_a8_routed_moe(x, ids, w, *oracle)
    live_rows_ladder(layer, "X", QWEN, x, ids, w, want, f"{set_name} class X", order="input_major", caps=caps)


@pytest.mark.parametrize("set_name", ["T1", "P:fq1p5+fq2", "T4"])
def test_slots_same_bits_on_every_class_holding_the_codes(set_name):
    """A layer's output does not depend on the class binary that runs it (routes and ring depths never change the
    bits)."""
    codes, fc1, fc2 = make_layer(set_name, "run2" if len(SETS[set_name]) > 2 else "hi75")
    own = a8s_class_for([MARKERS[c] for c in codes])
    x, ids, w = inputs(QWEN[0], 1_053_400)
    layer, oracle = build_layer(QWEN, codes, fc1, fc2)
    want = reference_a8_routed_moe(x, ids, w, *oracle)
    for slot_class in ("L", "M", "H")[("L", "M", "H").index(own):]:
        for cap in (1, 16, 64):
            launch, buffers = launch_for(slot_class, cap, QWEN, live_rows=False)
            b = bind(layer, launch)
            buffers.output.fill_(float("nan"))
            got = run_bound_mixed_trellis_slots(x[:cap].contiguous(), w[:cap].contiguous(), ids[:cap].contiguous(),
                                                b, buffers).clone()
            torch.cuda.synchronize()
            assert_bitwise_equal(got, want[:cap], f"{set_name} on class {slot_class} cap={cap}")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize(("shape", "set_name"), [(GLMF, "T1"), (GLMF, "T6"), (GLMF, "P:fq3p5+fq4p5")],
                         ids=["glmf-T1", "glmf-T6", "glmf-fq3p5+fq4p5"])
def test_slots_glmf_bitwise(shape, set_name, order):
    codes, fc1, fc2 = make_layer(set_name, "split")
    slot_class = a8s_class_for([MARKERS[c] for c in codes])
    x, ids, w = inputs(shape[0], 1_053_500)
    layer, oracle = build_layer(shape, codes, fc1, fc2, order=order)
    want = reference_a8_routed_moe(x, ids, w, *oracle)
    live_rows_ladder(layer, slot_class, shape, x, ids, w, want, f"glmf {set_name} {order}", order=order,
                     caps=(1, 8, 64))


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", ["T2", "T5", "T6"])
def test_slots_ungated_nemochonk_bitwise(set_name, order):
    """Ungated clamped_relu2 (NemoChonk latent geometry): the gate row is -1, counts gate 0."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    slot_class = a8s_class_for([MARKERS[c] for c in codes])
    x, ids, w = inputs(NEMO[0], 1_053_600)
    layer, (_, up, down, rotations) = build_layer(NEMO, codes, fc1, fc2, gated=False, order=order)
    want = reference_a8_routed_moe(x, ids, w, None, up, down, rotations, activation=CLAMPED_RELU2,
                                   swiglu_limit=16.0)
    alone = single_rows(layer, slot_class, NEMO, x, ids, w, order=order, gated=False)
    assert_bitwise_equal(alone, want, f"nemo {set_name} {order} single rows")
    live_rows_ladder(layer, slot_class, NEMO, x, ids, w, want, f"nemo {set_name} {order}", order=order,
                     gated=False, caps=(1, 16, 64))


def test_slots_compile_mixed_trellis_tier_bits_entry():
    """``compile_mixed_trellis(tier_bits=[...])`` is the slot planner: smallest class of the codes."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    slots = max_packed_route_slots(16 * TOP_K, 8, EXPERTS)
    common = dict(size_m=16, hidden_size=QWEN[0], intermediate_size=QWEN[1], route_num_experts=EXPERTS, top_k=TOP_K,
                  max_m_blocks=(slots + 7) // 8, sms=int(props.multi_processor_count),
                  max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=QWEN[2],
                  trellis_codebook="fitq", moe_block_size=8, activations="a8", a8_decode=True)
    for codes, cls in ((("fq1p25", "fq1p75", "fq2"), "L"), (("fq0p5", "fq1p25", "fq2", "fq3"), "M"),
                       (("fq1p75", "fq3", "fq6"), "H"), (("fq2p5",), "L"), (("fq2", "fq5"), "X")):
        launch = compile_mixed_trellis(tier_bits=[{**MARKERS, "fq5": 1035}[c] for c in codes], **common)
        assert launch.slot_class == cls and launch.slot_count == 4
        assert launch.code_menu == a8s_class_menu(cls)
    with pytest.raises(ValueError, match="1..4"):
        compile_mixed_trellis(tier_bits=[20050, 20075, 20100, 20125, 20150], **common)


_TRAP_CHILD = r"""
import sys, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from tests.moe import test_fitq2_slots_a8_decode as t
codes, fc1, fc2 = t.make_layer("T1", "run2")
layer, _ = t.build_layer(t.QWEN, codes, fc1, fc2)
launch, buffers = t.launch_for("L", 8, t.QWEN, live_rows=False)
b = t.bind(layer, launch)
x, ids, w = t.inputs(t.QWEN[0], 7, rows=8)
torch.cuda.synchronize()
bad = replace(b, codes=(9999,) + b.codes[1:])
try:
    t.run_bound_mixed_trellis_slots(x, w, ids, bad, buffers)
    torch.cuda.synchronize()
except Exception as e:
    print("TRAPPED", type(e).__name__, str(e)[:200])
    sys.exit(0)
print("NO TRAP")
sys.exit(1)
"""


def test_slots_dispatch_default_leaf_traps():
    """A slot code outside the class menu (bypassing bind validation) hits the dispatch tree's trap leaf: the launch
    fails instead of skipping the work silently. Runs in a child process (the trap poisons the CUDA context)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run([sys.executable, "-c", _TRAP_CHILD, root], capture_output=True, text=True, timeout=900,
                          env=dict(os.environ, PYTHONPATH=root))
    assert proc.returncode == 0 and "TRAPPED" in proc.stdout, proc.stdout[-2000:] + proc.stderr[-3000:]


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("cap", [1, 8, 64])
@pytest.mark.parametrize("set_name", ["T1", "T5", "T6"])
def test_slots_repeat_under_load_bitwise(set_name, cap, order):
    """Duel-kernel checklist item 4: ``B12X_LOWBIT_STRESS`` launches (default 2000) with hot L2 while a second stream
    runs another expert layer on the same card; every output equals the first, bit for bit."""
    n = int(os.environ.get("B12X_LOWBIT_STRESS", "2000"))
    codes, fc1, fc2 = make_layer(set_name, "split")
    cls = a8s_class_for([MARKERS[c] for c in codes])
    layer, oracle = build_layer(QWEN, codes, fc1, fc2, order=order)
    launch, buffers = launch_for(cls, cap, QWEN, order=order, live_rows=False)
    b = bind(layer, launch)
    x, ids, w = inputs(QWEN[0], 1_053_800 + cap)
    x, ids, w = x[:cap].contiguous(), ids[:cap].contiguous(), w[:cap].contiguous()
    lcodes, l1, l2 = make_layer("T6", "run2")
    load_layer, _ = build_layer(QWEN, lcodes, l1, l2, order=order)
    load_launch, _ = launch_for("H", 64, QWEN, order=order, live_rows=False)
    props = torch.cuda.get_device_properties(x.device)
    load_buffers = make_slot_buffers(load_launch, device=x.device, sms=int(props.multi_processor_count))
    lb = bind(load_layer, load_launch)
    lx, lids, lw = inputs(QWEN[0], 1_053_900)
    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(main):
        first = run_bound_mixed_trellis_slots(x, w, ids, b, buffers).clone()
    torch.cuda.synchronize()
    assert_bitwise_equal(first, reference_a8_routed_moe(x, ids, w, *oracle), f"{set_name} cap={cap} first launch")
    bad = torch.zeros((), dtype=torch.int64, device=x.device)
    for _ in range(n):
        with torch.cuda.stream(side):
            run_bound_mixed_trellis_slots(lx, lw, lids, lb, load_buffers)
        with torch.cuda.stream(main):
            out = run_bound_mixed_trellis_slots(x, w, ids, b, buffers)
            bad += (out.view(torch.int16) != first.view(torch.int16)).any().to(torch.int64)
    torch.cuda.synchronize()
    assert int(bad) == 0, f"{set_name} cap={cap} {order}: {int(bad)} of {n} launches differ from the first"


@pytest.mark.parametrize("cap", [16, 64])
@pytest.mark.parametrize("set_name", ["T1", "T4"])
def test_slots_skip_routes_outside_the_group(set_name, cap):
    """Routes below 0 and at or above the group's expert count add nothing; a token, and a whole batch, without a local
    route gives zeros."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    layer, _ = build_layer(QWEN, codes, fc1, fc2)
    launch, buffers = launch_for(a8s_class_for([MARKERS[c] for c in codes]), cap, QWEN, live_rows=False)
    b = bind(layer, launch)
    x, ids, w = inputs(QWEN[0], 1_397_100, rows=cap)
    routes, local_w = group_routes(ids, w)

    def run(ids, w):
        poison(buffers)
        buffers.output.fill_(float("nan"))
        out = run_bound_mixed_trellis_slots(x, w, ids, b, buffers).clone()
        torch.cuda.synchronize()
        return out

    for _ in range(2):
        got = run(routes, w)
        assert not bool(got[1].any()) and bool(got[0].any())
        assert torch.equal(got.view(torch.int16), run(ids, local_w).view(torch.int16)), f"{set_name} cap={cap}"
        for foreign in (ids - EXPERTS, ids + EXPERTS):
            assert not bool(run(foreign, w).any()), f"{set_name} cap={cap}: a batch without a local route"


def test_slots_refuse_workspace_smaller_than_the_compiled_capacity():
    """Review #3997 BLOCKER: a gated capacity-64 launch run with one row must refuse one-row (capacity-1) buffers,
    whose rotation scratch is shorter than the capacity-64 layout the kernel addresses (aq_up starts at
    64 * top_k * hidden bytes); refused before any packing or launch, and the right buffers still run."""
    codes, fc1, fc2 = make_layer("T1", "run2")
    cls = a8s_class_for([MARKERS[c] for c in codes])
    layer, _ = build_layer(QWEN, codes, fc1, fc2)
    x, ids, w = inputs(QWEN[0], 41, rows=1)
    launch64, buffers64 = launch_for(cls, 64, QWEN, live_rows=False)
    _, buffers1 = launch_for(cls, 1, QWEN, live_rows=False)
    b = bind(layer, launch64)
    with pytest.raises(ValueError, match="compiled capacity"):
        run_bound_mixed_trellis_slots(x, w, ids, b, buffers1)
    out = run_bound_mixed_trellis_slots(x, w, ids, b, buffers64)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(out[:1]).all())
