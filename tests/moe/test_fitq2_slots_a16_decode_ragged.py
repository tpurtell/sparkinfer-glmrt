"""#1537: ragged expert width on the generic A16 decode slots, on the GPU (correctness only).

The checks are those of ``test_fitq2_slots_ws_a16_ragged`` (the WS A16 prefill), run on the generic A16 decode: the
per-expert A16 oracle at every expert's own width on every token; today's (``ragged=False``) generic decode program
per width on every route (FC1 result, activation, FC2 row); FC1 columns beyond a width untouched; FC2 rows of experts
without a block exactly +0.0. Ragged programs use 128-neuron FC1 N tiles and K64 tiles; today's programs run their
usual N tile at the same K (an expert's bits depend on K only).

Covered: all widths at the maximum; random widths with 0, 1 and the maximum; every code of M and X with every weight
region and row-scale table ending at an unmapped page; gated and ungated; uneven TP shares; one expert in every row
at the capacity; single rows; captured graphs replayed with new routes; tokens whose experts all have no block.
Input-major tiles only (the ragged decode refuses N64-major).
"""
from __future__ import annotations

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.fitq2_slots import (
    bind_mixed_trellis_slots,
    compile_fitq2_slots,
    make_slot_buffers,
    run_bound_mixed_trellis_slots,
)
from b12x.moe._shared.kernels.w4a16.fitq2_slots_a16_decode import A16G_CLASSES, a16g_class_for
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from tests.moe import test_fitq2_slots_ws_a8 as t
from tests.moe import test_fitq2_slots_ws_a16_ragged as p
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

MARKERS, EXPERTS, TOP_K = p.MARKERS, p.EXPERTS, p.TOP_K
SMALL, NANO, NANO_WIDTHS = p.SMALL, p.NANO, p.NANO_WIDTHS
CAP = 80
STATS = p.STATS
_LAUNCH: dict = {}


def launch_for(cls, shape, *, ragged=True, order="input_major", gated=True, cap=CAP, tile=None):
    hidden, inter = shape[:2]
    if tile is None:                                     # ragged: 128-neuron tiles; today's: its usual N tile, K64
        n = 128 if ragged or inter % 256 or hidden % 256 else 256
        tile = (64, n, 64, n)
    key = (cls, hidden, inter, ragged, order, gated, cap, tuple(tile))
    if key not in _LAUNCH:
        device = p._device()
        props = torch.cuda.get_device_properties(device)
        sms = int(props.multi_processor_count)
        slots = max_packed_route_slots(cap * TOP_K, 8, EXPERTS)
        launch = compile_fitq2_slots(
            slot_class=cls, slot_kernel="generic", activations="a16", a8_decode=False, warp_specialized=False,
            size_m=cap, hidden_size=hidden, intermediate_size=inter, route_num_experts=EXPERTS, top_k=TOP_K,
            max_m_blocks=(slots + 7) // 8, sms=sms, workspace_sms=sms,
            max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tuple(tile),
            trellis_codebook="fitq", moe_block_size=8, rotation_input_dtype="bf16",
            full_rotation_output_dtype="fp32" if p._out_dtype() == torch.float32 else "bf16", tile_order=order,
            activation="silu" if gated else CLAMPED_RELU2, swiglu_limit=None if gated else 16.0,
            **({"ragged": True} if ragged else {}))
        assert launch.path == "a16_decode" and launch.slot_kernel == "generic" and bool(launch.ragged) == ragged
        _LAUNCH[key] = (launch, make_slot_buffers(launch, device=device, sms=sms))
    return _LAUNCH[key]


def bind(layer, launch):
    kw = {"n_blocks": layer.n_blocks} if launch.ragged else {}
    b = bind_mixed_trellis_slots(layer.tiers, layer.codes, layer.mapping, layer.descriptor, layer.rotations, launch,
                                 counts=layer.counts, **kw)
    return p.r8.guard_bound_tables(b, layer.guarded) if layer.guarded is not None else b


def run(x, w, ids, b, buffers):
    p.poison(buffers)
    return run_bound_mixed_trellis_slots(x, w, ids, b, buffers).clone()


@pytest.fixture(autouse=True)
def _decode_path(monkeypatch):
    """The shared checks of the prefill test module on this file's programs."""
    for name, fn in (("launch_for", launch_for), ("bind", bind), ("run", run)):
        monkeypatch.setattr(p, name, fn)


def cls_of(codes) -> str:
    return a16g_class_for([MARKERS[c] for c in codes])


def inputs(hidden, seed, rows=CAP):
    return t.inputs(hidden, seed, rows=rows)


# ------------------------------------------------------------------------------------------------------ tests
@pytest.mark.parametrize(("shape", "gated"), [(SMALL, True), (NANO, False)], ids=["qwen4_gated", "nano_ungated"])
def test_full_width_gives_todays_bits(shape, gated):
    codes, fc1, fc2 = t.make_layer("T5", "run2") if gated else p.nano_layer()
    layer, parts = p.build(shape, codes, fc1, fc2, [shape[1] // 128] * EXPERTS, gated=gated)
    x, ids, w = inputs(shape[0], 1_537_100)
    for rows in (CAP, 1, 17):
        p.check(layer, parts, cls_of(codes), x[:rows].contiguous(), ids[:rows].contiguous(), w[:rows].contiguous(),
                f"decode full width rows={rows}")
        STATS["decode: full-width runs"] += 1


@pytest.mark.parametrize("set_name", ["T5", "T6", "P:fq4+fq5"])
def test_random_widths(set_name):
    codes, fc1, fc2 = t.make_layer(set_name, "split")
    cls = cls_of(codes)
    n = p.random_blocks(SMALL[1] // 128, 1_537_200 + len(codes))
    layer, parts = p.build(SMALL, codes, fc1, fc2, n)
    x, ids, w = inputs(SMALL[0], 1_537_201)
    label = f"decode {set_name} class {cls} widths {n}"
    r = p.check(layer, parts, cls, x, ids, w, label)
    for rows in (1, 17, CAP):
        xr, idr, wr = x[:rows].contiguous(), ids[:rows].contiguous(), w[:rows].contiguous()
        with kernel_resolution_guard(f"ragged a16 decode rows={rows}"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_mixed_trellis_slots(xr, wr, idr, r.b, r.buffers)
            p.poison(r.buffers)
            graph.replay()
            torch.cuda.synchronize()
        assert_bitwise_equal(r.buffers.output[:rows], r.want[:rows], f"{label} rows={rows} graph")
        assert torch.isnan(r.buffers.output[rows:CAP]).all(), f"{label} rows={rows}: tail written"
        del graph
        STATS["decode: graph replays"] += 1
    for row in (0, 33, 79):
        one = run(x[row:row + 1].contiguous(), w[row:row + 1].contiguous(), ids[row:row + 1].contiguous(), r.b,
                  r.buffers)
        assert_bitwise_equal(one, r.got[row:row + 1], f"{label} row {row} alone")


@pytest.mark.parametrize("blocks", ["random", "odd"])
def test_wide_ungated_layer(blocks):
    codes, fc1, fc2 = p.nano_layer()
    mb = NANO[1] // 128
    n = {"random": p.random_blocks(mb, 1_537_300, NANO_WIDTHS), "odd": [(1, 5)[e % 2] for e in range(EXPERTS)]}[blocks]
    layer, parts = p.build(NANO, codes, fc1, fc2, n, gated=False)
    x, ids, w = inputs(NANO[0], 1_537_301, rows=64)
    p.check(layer, parts, cls_of(codes), x, ids, w, f"decode nano {blocks}")


def _code_groups(slot_class):
    codes = A16G_CLASSES[slot_class] if slot_class == "M" else tuple(
        c for c in A16G_CLASSES["X"] if c not in A16G_CLASSES["M"])
    return [codes[i:i + 4] for i in range(0, len(codes), 4)]


@pytest.mark.parametrize("slot_class", ["M", "X"])
def test_every_code_with_regions_that_end_at_an_unmapped_page(slot_class):
    from tests.test_fitq2_routed_a8_decode_guard_pages import VmmGuardArena

    mb = SMALL[1] // 128
    for g, codes in enumerate(_code_groups(slot_class)):
        codes = t.by_bytes(codes)
        k = len(codes)
        fc1 = tuple(e % k for e in range(EXPERTS))
        fc2 = tuple((e // 2 + 1) % k for e in range(EXPERTS))
        for tail in (1, mb, 0):
            n = p.random_blocks(mb, 1_537_400 + 10 * g + tail)
            n[-8:] = [tail] * 8
            n[0], n[1], n[2] = mb, 3, 1
            arena = VmmGuardArena()
            try:
                layer, parts = p.build(SMALL, codes, fc1, fc2, n, arena=arena)
                x, ids, w = inputs(SMALL[0], 1_537_401 + g)
                p.check(layer, parts, slot_class, x, ids, w, f"decode {codes} on {slot_class} tail={tail}",
                        uniform=tail == 1)
                STATS["decode: guarded layers"] += 1
            finally:
                torch.cuda.synchronize()
                arena.close()


def test_one_expert_in_every_row_at_the_capacity():
    codes, fc1, fc2 = t.make_layer("T1", "run2")
    n = p.random_blocks(SMALL[1] // 128, 1_537_500)
    n[3] = 3
    layer, parts = p.build(SMALL, codes, fc1, fc2, n)
    x, ids, w = inputs(SMALL[0], 1_537_501)
    for r_ in range(ids.shape[0]):
        others = [e for e in torch.randperm(EXPERTS, generator=torch.Generator().manual_seed(r_)).tolist() if e != 3]
        ids[r_] = torch.tensor([3] + others[:TOP_K - 1], device=ids.device, dtype=ids.dtype)
    p.check(layer, parts, cls_of(codes), x, ids, w, "decode one expert everywhere")
    STATS["decode: rows at the capacity on one expert"] += int(x.shape[0])


@pytest.mark.parametrize("tp", [2, 3, 4, 8])
def test_tp_shares_with_zero_and_uneven_counts(tp):
    codes, fc1, fc2 = t.make_layer("T2", "split")
    gen = torch.Generator().manual_seed(1_537_600 + tp)
    total = torch.randint(1, 4 * tp + 1, (EXPERTS,), generator=gen).tolist()
    total[0], total[1] = 1, tp + 1
    local = [[p.tp_local_blocks(n, e, r, tp) for e, n in enumerate(total)] for r in range(tp)]
    ran = 0
    for r in range(tp):
        if max(local[r]) > SMALL[1] // 128:
            continue
        layer, parts = p.build(SMALL, codes, fc1, fc2, local[r], seed=r + 1)
        x, ids, w = inputs(SMALL[0], 1_537_601, rows=64)
        p.check(layer, parts, cls_of(codes), x, ids, w, f"decode TP{tp} rank {r} counts {local[r]}", uniform=r < 2)
        ran += 1
    assert ran >= 2
    STATS["decode: TP ranks"] += ran


def test_one_graph_replays_changing_routes():
    codes, fc1, fc2 = t.make_layer("T5", "split")
    cls = cls_of(codes)
    n = p.random_blocks(SMALL[1] // 128, 1_537_700)
    layer, parts = p.build(SMALL, codes, fc1, fc2, n)
    launch, buffers = launch_for(cls, SMALL)
    b = bind(layer, launch)
    rows = CAP
    x, ids, w = inputs(SMALL[0], 1_537_701)
    empty = [e for e in range(EXPERTS) if not n[e]]
    live = [e for e in range(EXPERTS) if n[e]]
    run(x, w, ids, b, buffers)
    steps = []                                           # the oracle compiles its own kernels: before the guard
    for step in range(6):
        xn, idn, wn = inputs(SMALL[0], 1_537_710 + step)
        if step == 2:
            for r_ in range(rows):
                others = [e for e in idn[r_].tolist() if e != live[0]]
                idn[r_] = torch.tensor([live[0]] + others[:TOP_K - 1], dtype=idn.dtype)
        if step == 4:
            first = empty[:TOP_K - 1]
            for r_ in range(rows):
                others = [e for e in idn[r_].tolist() if e not in first]
                idn[r_] = torch.tensor(first + others[:TOP_K - len(first)], dtype=idn.dtype)
        steps.append((xn, idn, wn, p.oracle(layer, parts, xn, idn, wn)))
    with kernel_resolution_guard("ragged a16 decode slots replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_bound_mixed_trellis_slots(x, w, ids, b, buffers)
        for step, (xn, idn, wn, want) in enumerate(steps):
            x.copy_(xn), ids.copy_(idn), w.copy_(wn)
            p.poison(buffers)
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            assert_bitwise_equal(buffers.output[:rows], want, f"decode replay {step}")
            p.assert_dead_regions_untouched(layer, launch, p.route_rows(buffers, launch, rows), ids,
                                            f"decode replay {step}")
            STATS["decode: graph replays with new routes"] += 1
        del graph


@pytest.mark.parametrize(("shape", "gated"), [(SMALL, True), (NANO, False)], ids=["qwen4_gated", "nano_ungated"])
def test_experts_without_a_block(shape, gated):
    codes, fc1, fc2 = t.make_layer("T5", "split") if gated else p.nano_layer()
    cls = cls_of(codes)
    n = p.random_blocks(shape[1] // 128, 1_538_000, None if gated else NANO_WIDTHS)
    empty = list(range(0, EXPERTS, 2))[:TOP_K] + [1]
    for e in range(EXPERTS):
        if e in empty:
            n[e] = 0
        elif n[e] == 0:
            n[e] = 2
    layer, parts = p.build(shape, codes, fc1, fc2, n, gated=gated)
    rows = 64
    x, ids_m, w = inputs(shape[0], 1_538_001, rows=rows)
    w = -w.abs()
    gen = torch.Generator().manual_seed(1_538_002)
    ids = torch.stack([torch.tensor(empty)[torch.randperm(len(empty), generator=gen)[:TOP_K]]
                       for _ in range(rows)]).to(x.device, torch.int32)
    label = f"decode experts without a block gated={gated}"
    r = p.check(layer, parts, cls, x, ids, w, f"{label}: all routes", uniform=False)
    assert not r.got.contiguous().view(-1).view(torch.int16).any(), f"{label}: a token of such experts is not +0.0"
    assert bool((r.rows.fc1 == p.POISON16).all()), f"{label}: FC1 values were written for experts without a block"
    STATS["decode: tokens of experts without a block that are +0.0"] += rows
    ids_m[5] = ids[5]
    rm = p.check(layer, parts, cls, x, ids_m, w, f"{label}: mixed")
    assert not rm.got[5].contiguous().view(-1).view(torch.int16).any()


def test_zz_every_check_ran(capsys):
    with capsys.disabled():
        print("\n#1537 ragged generic A16 decode (with the prefill file's counters if it ran too):")
        for name, count in sorted(STATS.items()):
            print(f"  {count:8d}  {name}")
        for key, why in sorted(p.NO_UNIFORM.items(), key=str):
            print(f"  no uniform program today for {key}: {why}")
    if not STATS:
        pytest.skip("no other test of this file ran in this session")
    need = ["decode: full-width runs", "decode: guarded layers", "decode: graph replays with new routes",
            "routes with today's FC1, activation and FC2 bits", "FC2 rows of experts without a block that are +0.0"]
    missing = [name for name in need if not STATS[name]]
    assert not missing, f"checks that never ran: {missing}"
