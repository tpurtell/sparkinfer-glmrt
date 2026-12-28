"""#1537: ragged expert width on the WS A16 prefill slots, on the GPU (correctness only).

Every expert has its own intermediate width ``128 * n_blocks[e]`` (0 = no neuron on this rank). The rule under test:
an expert computes exactly what today's kernel computes for a layer of uniform width ``128 * n_blocks[e]``. Three
checks carry it:

- **the independent A16 oracle, bit for bit, on every token** (:func:`oracle`): the per-expert oracle of
  ``test_fitq2_slots_ws_a16`` with every expert's projections at the expert's own width (an expert without a block
  adds nothing). It covers tokens that mix widths, which no uniform program can run.
- **today's program, bit for bit, on every route** (:func:`compare_uniform`): for every width that occurs, today's
  (``ragged=False``) program at that width runs the same batch on a uniform layer holding the same experts. Every
  route of those experts must have the same FC1 result, the same activation and the same FC2 row.
- **nothing is stored beyond a width** (:func:`assert_dead_regions_untouched`): the FC1 rows are filled with 0x5A
  before a run; the columns of every block an expert does not have, and whole rows of experts without a block, must
  still hold 0x5A. The FC2 rows of experts without a block must be exactly +0.0 (they were NaN before the run).

The intermediate rotation rows are bound at the full width with NaN beyond an expert's width, so a use of one of
those columns would show in the output.

Covered: all widths at the maximum; random widths with 0, 1 and the maximum; every code of M and X with every weight
region and row-scale table ending at an unmapped page (memcheck does not see ``cp.async`` reads, #1131); both tile
orders; gated and ungated; FC1 tiles of 256 neurons (half tiles for odd counts) and of 128; uneven TP shares; one
expert in every row at the capacity; captured graphs replayed with new routes; tokens whose experts all have no
block (exactly +0.0).

``STATS`` counts what each check compared; the last test prints it and fails if a check never ran.
"""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2, is_gated_moe_activation
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16 import WS16S_CLASSES, ws16s_class_for
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16_host import (
    bind_ws_a16_slots,
    compile_fitq2_slots_ws_a16,
    make_ws_a16_slot_buffers,
    run_bound_ws_a16_slots,
)
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations
from b12x.moe.fused_moe._impl import _projection_mixed_tile_config
from tests.moe import test_fitq2_slots_ws_a8 as t
from tests.moe import test_fitq2_slots_ws_a8_ragged as r8
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal
from tests.moe.test_nemochonk_ungated_fitq import reference_ungated_fitq_routed_moe

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

r8.MARKERS.setdefault("fq5", 1035)           # the WS A16 prefill also decodes fq5
MARKERS = r8.MARKERS
EXPERTS, TOP_K, CAP, BLOCK = r8.EXPERTS, r8.TOP_K, r8.CAP, 64
SMALL, NANO, NANO_CODES, NANO_WIDTHS = r8.SMALL, r8.NANO, r8.NANO_CODES, r8.NANO_WIDTHS
ROWS = 256
POISON16 = 0x5A5A                            # the FC1 rows before a run (a finite FP16 value)
STATS: Counter = Counter()
NO_UNIFORM: dict = {}
random_blocks, tp_local_blocks, nano_layer = r8.random_blocks, r8.tp_local_blocks, r8.nano_layer


def _device():
    return torch.device("cuda", torch.cuda.current_device())


def _out_dtype():
    return torch.float32 if torch.cuda.get_device_capability(torch.cuda.current_device()) == (12, 0) else torch.bfloat16


def build(shape, codes, fc1, fc2, n_blocks, *, gated=True, order="input_major", arena=None, real=None,
          uniform_stubs=False, seed=0):
    """``r8.build_ragged_layer`` (the ragged storage and the experts' projections) with the WS A16 rotations: one
    SUH row per expert, the same for every width of a layer."""
    layer, parts = r8.build_ragged_layer(shape, codes, fc1, fc2, n_blocks, gated=gated, order=order, arena=arena,
                                         real=real, uniform_stubs=uniform_stubs, seed=seed)
    hidden = shape[0]
    gen = torch.Generator().manual_seed(1_537_160 + hidden + 7 * seed)
    suh = (torch.randint(0, 2, (2, len(fc1), hidden), generator=gen) * 2 - 1).to(torch.float16).to(_device())
    layer.rotations = MixedTrellisRotations(
        intermediate=layer.rotations.intermediate, gate_suh=suh[0].contiguous() if gated else None,
        up_suh=suh[1].contiguous(), down_svh=layer.rotations.down_svh)
    return layer, parts


_LAUNCH: dict = {}


def launch_for(cls, shape, *, ragged=True, order="input_major", gated=True, cap=CAP, tile=None):
    hidden, inter = shape[:2]
    if tile is None:
        tile = _projection_mixed_tile_config(None, hidden_size=hidden, intermediate_size=inter, token_count=cap,
                                             direct_topk_routes=False)
    key = (cls, hidden, inter, ragged, order, gated, cap, tuple(tile))
    if key not in _LAUNCH:
        props = torch.cuda.get_device_properties(_device())
        sms = int(props.multi_processor_count)
        slots = max_packed_route_slots(cap * TOP_K, BLOCK, EXPERTS)
        launch = compile_fitq2_slots_ws_a16(
            slot_class=cls, size_m=cap, hidden_size=hidden, intermediate_size=inter, route_num_experts=EXPERTS,
            top_k=TOP_K, max_m_blocks=(slots + BLOCK - 1) // BLOCK, sms=sms, workspace_sms=sms,
            max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tuple(tile),
            trellis_codebook="fitq", moe_block_size=BLOCK, rotation_input_dtype="bf16",
            full_rotation_output_dtype="fp32" if _out_dtype() == torch.float32 else "bf16", tile_order=order,
            activation="silu" if gated else CLAMPED_RELU2, swiglu_limit=None if gated else 16.0,
            ws_dynamic_tiles=True, **({"ragged": True} if ragged else {}))
        assert launch.slot_class == cls and launch.path == "a16_prefill" and bool(launch.ragged) == ragged
        _LAUNCH[key] = (launch, make_ws_a16_slot_buffers(launch, device=_device(), sms=sms))
    return _LAUNCH[key]


def bind(layer, launch):
    kw = {"n_blocks": layer.n_blocks} if launch.ragged else {}
    b = bind_ws_a16_slots(layer.tiers, layer.codes, layer.mapping, layer.descriptor, layer.rotations, launch,
                          counts=layer.counts, **kw)
    return r8.guard_bound_tables(b, layer.guarded) if layer.guarded is not None else b


def poison(buffers):
    """Scratch and FC2 rows NaN, FC1 rows :data:`POISON16`, output NaN."""
    t.poison(buffers)
    buffers.fc2.view(torch.uint8).fill_(0xFF)
    buffers.fc1.view(torch.uint8).fill_(POISON16 & 0xFF)
    buffers.output.fill_(float("nan"))


def run(x, w, ids, b, buffers):
    poison(buffers)
    return run_bound_ws_a16_slots(x, w, ids, b, buffers).clone()


def route_rows(buffers, launch, m: int):
    """Per route (``token * top_k + k``): the FC1 result, the activation and the FC2 row, as FP16 bits."""
    routes = m * launch.top_k
    inter, hidden = launch.intermediate_size, launch.hidden_size
    cols = (2 if is_gated_moe_activation(launch.activation) else 1) * inter
    bits = lambda buf, n: buf.view(-1).view(torch.int16)[: routes * n].reshape(routes, n).clone()  # noqa: E731
    return SimpleNamespace(fc1=bits(buffers.fc1, cols), act=bits(buffers.activated, inter),
                           fc2=bits(buffers.fc2, hidden))


def route_blocks(layer, ids) -> torch.Tensor:
    return torch.tensor(layer.n_blocks, device=ids.device)[ids.reshape(-1).long()]


def assert_dead_regions_untouched(layer, launch, rows, ids, label):
    imax = launch.intermediate_size
    rn = route_blocks(layer, ids)
    dead = (torch.arange(imax, device=ids.device) // 128)[None, :] >= rn[:, None]
    poison16 = torch.tensor(POISON16, dtype=torch.int16, device=ids.device)
    for p in range(2 if layer.gated else 1):
        bad = int((rows.fc1[:, p * imax:(p + 1) * imax][dead] != poison16).sum())
        assert bad == 0, f"{label}: {bad} FC1 values of projection {p} written beyond an expert's width"
    empty = rn == 0
    if bool(empty.any()):
        assert not rows.fc2[empty].any(), f"{label}: FC2 rows of experts without a block are not +0.0"
        STATS["FC2 rows of experts without a block that are +0.0"] += int(empty.sum())
    live = int((~empty).sum())
    assert not bool((rows.fc2[~empty] == -1).all(dim=1).any()), f"{label}: an FC2 row of a live route was not stored"
    STATS["blocks beyond a width found untouched"] += int(dead.sum()) // 128
    STATS["live routes whose FC2 row was stored"] += live


def oracle(layer, parts, x, ids, w):
    """The A16 routed oracle on every expert's own width; an expert without a block adds nothing."""
    gate, up, down = parts
    imax = layer.shape[1]
    cols = 3 if layer.gated else 2
    rot = layer.rotations
    inter = {e: torch.cat([rot.intermediate[e, c * imax: c * imax + 128 * n] for c in range(cols)]).contiguous()
             for e, n in enumerate(layer.n_blocks) if n}
    o_rot = SimpleNamespace(intermediate=inter, gate_suh=rot.gate_suh, up_suh=rot.up_suh, down_svh=rot.down_svh)
    live = torch.tensor([n > 0 for n in layer.n_blocks], device=ids.device)[ids.long()]
    ids_o = torch.where(live, ids, torch.full_like(ids, -1))
    if layer.gated:
        return base.reference_fitq_routed_moe(x, ids_o, w, gate, up, down, o_rot, activation="silu",
                                              swiglu_limit=None, output_dtype=_out_dtype(), tile_k=64)
    return reference_ungated_fitq_routed_moe(x, ids_o, w, up, down, o_rot, activation=CLAMPED_RELU2,
                                             swiglu_limit=16.0, output_dtype=_out_dtype(), tile_k=64)


def compare_uniform(layer, cls, x, ids, w, got, rows, label):
    """Today's program at each width that occurs, on a uniform layer with the same experts."""
    hidden, imax = layer.shape
    m, route_e = int(x.shape[0]), ids.reshape(-1)
    for c in sorted(set(layer.n_blocks) - {0}):
        members = [e for e in range(EXPERTS) if layer.n_blocks[e] == c]
        routes = torch.isin(route_e, torch.tensor(members, device=ids.device, dtype=ids.dtype))
        if not bool(routes.any()):
            continue
        shape_c = (hidden, 128 * c)
        key = (cls, shape_c, layer.gated)
        if key not in NO_UNIFORM:
            try:
                launch_for(cls, shape_c, ragged=False, gated=layer.gated)
            except (ValueError, NotImplementedError) as exc:
                NO_UNIFORM[key] = f"{type(exc).__name__}: {str(exc)[:300]}"
        if key in NO_UNIFORM:
            STATS[f"widths without a uniform program today ({c} blocks)"] += 1
            continue
        uni, _ = build(shape_c, layer.code_names, layer.fc1, layer.fc2, [c] * EXPERTS, gated=layer.gated,
                       real=set(members), uniform_stubs=True, seed=layer.seed)
        launch_u, buffers_u = launch_for(cls, shape_c, ragged=False, gated=layer.gated)
        got_u = run(x, w, ids, bind(uni, launch_u), buffers_u)
        rows_u = route_rows(buffers_u, launch_u, m)
        ic = 128 * c
        for p in range(2 if layer.gated else 1):
            diff = int((rows.fc1[routes, p * imax: p * imax + ic] != rows_u.fc1[routes, p * ic:(p + 1) * ic]).sum())
            assert diff == 0, f"{label}: {diff} FC1 values (projection {p}) of {c}-block experts differ from today's"
        diff = int((rows.act[routes, :ic] != rows_u.act[routes]).sum())
        assert diff == 0, f"{label}: {diff} activations of {c}-block experts differ from today's program"
        diff = int((rows.fc2[routes] != rows_u.fc2[routes]).sum())
        assert diff == 0, f"{label}: {diff} FC2 values of {c}-block experts differ from today's program"
        STATS["routes with today's FC1, activation and FC2 bits"] += int(routes.sum())
        if len(members) == EXPERTS:
            assert_bitwise_equal(got, got_u, f"{label}: every expert {c} blocks: output vs today's program")
            STATS["tokens with today's output bits (one width for all)"] += m


def check(layer, parts, cls, x, ids, w, label, *, uniform=True, tile=None, want=None):
    launch, buffers = launch_for(cls, layer.shape, order=layer.order, gated=layer.gated, tile=tile)
    b = bind(layer, launch)
    got = run(x, w, ids, b, buffers)
    torch.cuda.synchronize()
    rows = route_rows(buffers, launch, int(x.shape[0]))
    assert_dead_regions_untouched(layer, launch, rows, ids, label)
    if want is None:
        want = oracle(layer, parts, x, ids, w)
    if bool(want.count_nonzero()):
        assert_bitwise_equal(got, want, f"{label}: oracle")
    else:                                                # (assert_bitwise_equal refuses an all-zero reference)
        bits = lambda v: v.contiguous().view(-1).view(torch.int16)  # noqa: E731
        assert torch.equal(bits(got), bits(want)), f"{label}: oracle (all +0.0)"
    STATS["tokens with the oracle's output bits"] += int(x.shape[0])
    if uniform:
        compare_uniform(layer, cls, x, ids, w, got, rows, label)
    return SimpleNamespace(got=got, rows=rows, b=b, launch=launch, buffers=buffers, want=want)


def cls_of(codes) -> str:
    return ws16s_class_for([MARKERS[c] for c in codes])


# ------------------------------------------------------------------------------------------------------ tests
@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize(("shape", "gated"), [(SMALL, True), (NANO, False)], ids=["qwen4_gated", "nano_ungated"])
def test_full_width_gives_todays_bits(shape, gated, order):
    """Every width at the maximum: the oracle, and the bits of today's program for the output and for every route's
    FC1 result, activation and FC2 row, at several row counts."""
    codes, fc1, fc2 = t.make_layer("T5", "run2") if gated else nano_layer()
    layer, parts = build(shape, codes, fc1, fc2, [shape[1] // 128] * EXPERTS, gated=gated, order=order)
    x, ids, w = t.inputs(shape[0], 1_537_100)
    for rows in (CAP, 1, 17, 300) if gated else (128, 1):
        check(layer, parts, cls_of(codes), x[:rows].contiguous(), ids[:rows].contiguous(), w[:rows].contiguous(),
              f"full width {order} rows={rows}", uniform=order == "input_major")
        STATS["full-width runs"] += 1


@pytest.mark.parametrize("set_name", ["T5", "T6", "P:fq4+fq5"])
def test_random_widths_both_orders(set_name):
    """Random widths with 0, 1 and the maximum: the oracle, today's program per width, three row counts replayed from
    captured graphs, and N64-major with the input-major bits."""
    codes, fc1, fc2 = t.make_layer(set_name, "split")
    cls = cls_of(codes)
    n = random_blocks(SMALL[1] // 128, 1_537_200 + len(codes))
    layer, parts = build(SMALL, codes, fc1, fc2, n)
    x, ids, w = t.inputs(SMALL[0], 1_537_201, rows=ROWS)
    label = f"{set_name} class {cls} widths {n}"
    r = check(layer, parts, cls, x, ids, w, label)
    for rows in (17, ROWS // 2 + 2, ROWS):
        xr, idr, wr = x[:rows].contiguous(), ids[:rows].contiguous(), w[:rows].contiguous()
        with kernel_resolution_guard(f"ragged ws a16 rows={rows}"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_ws_a16_slots(xr, wr, idr, r.b, r.buffers)
            poison(r.buffers)
            graph.replay()
            torch.cuda.synchronize()
        assert_bitwise_equal(r.buffers.output[:rows], r.want[:rows], f"{label} rows={rows} graph")
        assert torch.isnan(r.buffers.output[rows:CAP]).all(), f"{label} rows={rows}: tail written"
        del graph
        STATS["graph replays"] += 1
    layer64, parts64 = build(SMALL, codes, fc1, fc2, n, order="n64_major")
    r64 = check(layer64, parts64, cls, x, ids, w, f"{label} n64_major", uniform=False, want=r.want)
    assert torch.equal(r64.rows.fc1, r.rows.fc1), f"{label}: n64_major FC1 results"
    assert torch.equal(r64.rows.fc2, r.rows.fc2), f"{label}: n64_major FC2 rows"
    STATS["n64_major batches with the input_major bits"] += 1


@pytest.mark.parametrize("blocks", ["random", "equal_5", "odd"])
def test_wide_ungated_layer(blocks):
    """NemoChonk Nano (ungated, up to 16 blocks): the oracle and today's program per width, both tile orders."""
    codes, fc1, fc2 = nano_layer()
    mb = NANO[1] // 128
    n = {"random": random_blocks(mb, 1_537_300, NANO_WIDTHS), "equal_5": [5] * EXPERTS,
         "odd": [(1, 5)[e % 2] for e in range(EXPERTS)]}[blocks]
    layer, parts = build(NANO, codes, fc1, fc2, n, gated=False)
    x, ids, w = t.inputs(NANO[0], 1_537_301, rows=64)
    r = check(layer, parts, "M", x, ids, w, f"nano {blocks}")
    layer64, parts64 = build(NANO, codes, fc1, fc2, n, gated=False, order="n64_major")
    r64 = check(layer64, parts64, "M", x, ids, w, f"nano {blocks} n64_major", uniform=False, want=r.want)
    assert torch.equal(r64.rows.fc2, r.rows.fc2), f"nano {blocks}: n64_major FC2 rows"
    STATS["n64_major batches with the input_major bits"] += 1


@pytest.mark.parametrize("gated", [True, False], ids=["gated", "ungated"])
def test_fc1_tiles_of_128_neurons(gated):
    """The same layers on programs with 128-neuron tiles (no half tile): same bits as with 256-neuron tiles."""
    shape = SMALL if gated else NANO
    codes, fc1, fc2 = t.make_layer("T5", "split") if gated else nano_layer()
    n = random_blocks(shape[1] // 128, 1_537_350, None if gated else NANO_WIDTHS)
    layer, parts = build(shape, codes, fc1, fc2, n, gated=gated)
    x, ids, w = t.inputs(shape[0], 1_537_351, rows=128)
    r = check(layer, parts, cls_of(codes), x, ids, w, f"128-neuron tiles gated={gated}", uniform=False,
              tile=(64, 128, 64, 128))
    assert r.launch.fc1_tile_n == 128              # (the WS policy may widen the FC2 tile)
    r256 = check(layer, parts, cls_of(codes), x, ids, w, f"256-neuron tiles gated={gated}", uniform=False, want=r.want)
    assert r256.launch.fc1_tile_n == 256
    assert torch.equal(r.rows.fc1, r256.rows.fc1) and torch.equal(r.rows.fc2, r256.rows.fc2)
    STATS["batches on 128-neuron tiles"] += 1


def _code_groups(slot_class):
    codes = WS16S_CLASSES[slot_class] if slot_class == "M" else tuple(
        c for c in WS16S_CLASSES["X"] if c not in WS16S_CLASSES["M"])
    return [codes[i:i + 4] for i in range(0, len(codes), 4)]


@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize("slot_class", ["M", "X"])
def test_every_code_with_regions_that_end_at_an_unmapped_page(slot_class, order):
    """Every code of the class (four per layer, on both projections), every weight region and every row-scale table
    ending at an unmapped page; the last experts of every region once have one block, once the maximum, once none."""
    from tests.test_fitq2_routed_a8_decode_guard_pages import VmmGuardArena

    mb = SMALL[1] // 128
    for g, codes in enumerate(_code_groups(slot_class)):
        codes = t.by_bytes(codes)
        k = len(codes)
        fc1 = tuple(e % k for e in range(EXPERTS))
        fc2 = tuple((e // 2 + 1) % k for e in range(EXPERTS))
        for tail in (1, mb, 0):
            n = random_blocks(mb, 1_537_400 + 10 * g + tail)
            n[-8:] = [tail] * 8                          # the last experts of every slot's regions, FC1 and FC2
            n[0], n[1], n[2] = mb, 3, 1
            arena = VmmGuardArena()
            try:
                layer, parts = build(SMALL, codes, fc1, fc2, n, order=order, arena=arena)
                x, ids, w = t.inputs(SMALL[0], 1_537_401 + g, rows=128)
                check(layer, parts, slot_class, x, ids, w, f"{codes} on {slot_class} {order} tail={tail}",
                      uniform=order == "input_major" and tail == 1)
                STATS[f"guarded layers ({order})"] += 1
            finally:
                torch.cuda.synchronize()
                arena.close()


@pytest.mark.parametrize("order", t.ORDERS)
def test_one_expert_in_every_row_at_the_capacity(order):
    """One 3-block expert routed by all 1024 rows (16 route blocks, its last FC1 tile a half tile): the oracle and
    today's program on all of them; rows alone."""
    codes, fc1, fc2 = t.make_layer("T1", "run2")
    cls = cls_of(codes)
    n = random_blocks(SMALL[1] // 128, 1_537_500)
    n[3] = 3
    layer, parts = build(SMALL, codes, fc1, fc2, n, order=order)
    x, ids, w = t.inputs(SMALL[0], 1_537_501)
    for r_ in range(ids.shape[0]):                      # expert 3 first, the other routes of a row off expert 3
        others = [e for e in torch.randperm(EXPERTS, generator=torch.Generator().manual_seed(r_)).tolist() if e != 3]
        ids[r_] = torch.tensor([3] + others[:TOP_K - 1], device=ids.device, dtype=ids.dtype)
    label = f"one expert everywhere {order}"
    r = check(layer, parts, cls, x, ids, w, label, uniform=order == "input_major")
    for row in range(0, CAP, 97):
        one = run(x[row:row + 1].contiguous(), w[row:row + 1].contiguous(), ids[row:row + 1].contiguous(), r.b,
                  r.buffers)
        assert_bitwise_equal(one, r.got[row:row + 1], f"{label} row {row} alone")
    STATS["rows at the capacity on one expert"] += int(x.shape[0])


@pytest.mark.parametrize("tp", [2, 3, 4, 8])
def test_tp_shares_with_zero_and_uneven_counts(tp):
    """Each rank of an uneven split, every rank a layer of its own: local counts of 0 and counts of one expert that
    differ between ranks."""
    codes, fc1, fc2 = t.make_layer("T2", "split")
    cls = cls_of(codes)
    gen = torch.Generator().manual_seed(1_537_600 + tp)
    total = torch.randint(1, 4 * tp + 1, (EXPERTS,), generator=gen).tolist()
    total[0], total[1] = 1, tp + 1                       # ranks with 0, and ranks that differ by one
    local = [[tp_local_blocks(n, e, r, tp) for e, n in enumerate(total)] for r in range(tp)]
    assert all(sum(local[r][e] for r in range(tp)) == total[e] for e in range(EXPERTS))
    assert any(0 in row for row in local) and len({local[r][1] for r in range(tp)}) == 2
    ran = 0
    for r in range(tp):
        if max(local[r]) > SMALL[1] // 128:
            continue
        layer, parts = build(SMALL, codes, fc1, fc2, local[r], seed=r + 1)
        x, ids, w = t.inputs(SMALL[0], 1_537_601, rows=64)
        check(layer, parts, cls, x, ids, w, f"TP{tp} rank {r} counts {local[r]}", uniform=r < 2)
        ran += 1
    assert ran >= 2
    STATS["TP ranks"] += ran


@pytest.mark.parametrize("order", t.ORDERS)
def test_one_graph_replays_changing_routes(order):
    """One captured graph; routes, inputs and weights change in place between replays (the graph does not keep its
    inputs alive: they stay referenced here). Every replay equals the oracle on the new inputs."""
    codes, fc1, fc2 = t.make_layer("T5", "split")
    cls = cls_of(codes)
    n = random_blocks(SMALL[1] // 128, 1_537_700)
    layer, parts = build(SMALL, codes, fc1, fc2, n, order=order)
    launch, buffers = launch_for(cls, SMALL, order=order)
    b = bind(layer, launch)
    rows = ROWS
    x, ids, w = t.inputs(SMALL[0], 1_537_701, rows=rows)
    empty = [e for e in range(EXPERTS) if not n[e]]
    live = [e for e in range(EXPERTS) if n[e]]
    run(x, w, ids, b, buffers)
    steps = []                                           # the oracle compiles its own kernels: before the guard
    for step in range(6):
        xn, idn, wn = t.inputs(SMALL[0], 1_537_710 + step, rows=rows)
        if step == 2:                                    # one expert in every row
            for r_ in range(rows):
                others = [e for e in idn[r_].tolist() if e != live[0]]
                idn[r_] = torch.tensor([live[0]] + others[:TOP_K - 1], dtype=idn.dtype)
        if step == 4:                                    # the experts without a block in every row
            first = empty[:TOP_K - 1]
            for r_ in range(rows):
                others = [e for e in idn[r_].tolist() if e not in first]
                idn[r_] = torch.tensor(first + others[:TOP_K - len(first)], dtype=idn.dtype)
        steps.append((xn, idn, wn, oracle(layer, parts, xn, idn, wn)))
    with kernel_resolution_guard("ragged ws a16 slots replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_bound_ws_a16_slots(x, w, ids, b, buffers)
        for step, (xn, idn, wn, want) in enumerate(steps):
            x.copy_(xn), ids.copy_(idn), w.copy_(wn)
            poison(buffers)
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            assert_bitwise_equal(buffers.output[:rows], want, f"replay {step} {order}")
            assert torch.isnan(buffers.output[rows:]).all(), f"replay {step} {order}: tail written"
            assert_dead_regions_untouched(layer, launch, route_rows(buffers, launch, rows), ids,
                                          f"replay {step} {order}")
            STATS["graph replays with new routes"] += 1
        del graph


@pytest.mark.parametrize(("shape", "gated", "order"), [(SMALL, True, "input_major"), (SMALL, True, "n64_major"),
                                                      (NANO, False, "input_major")],
                         ids=["qwen4_gated", "qwen4_gated_n64", "nano_ungated"])
def test_experts_without_a_block(shape, gated, order):
    """A token whose experts all have no block is exactly +0.0 (negative route weights: a -0.0 would show) and
    nothing of FC1 is written for it; tokens that mix such experts with live ones equal the oracle, in which those
    routes do not exist."""
    codes, fc1, fc2 = t.make_layer("T5", "split") if gated else nano_layer()
    cls = cls_of(codes)
    n = random_blocks(shape[1] // 128, 1_538_000, None if gated else NANO_WIDTHS)
    empty = list(range(0, EXPERTS, 2))[:TOP_K] + [1]
    for e in range(EXPERTS):
        if e in empty:
            n[e] = 0
        elif n[e] == 0:
            n[e] = 2
    layer, parts = build(shape, codes, fc1, fc2, n, gated=gated, order=order)
    rows = 128
    x, ids_m, w = t.inputs(shape[0], 1_538_001, rows=rows)
    w = -w.abs()
    gen = torch.Generator().manual_seed(1_538_002)
    ids = torch.stack([torch.tensor(empty)[torch.randperm(len(empty), generator=gen)[:TOP_K]]
                       for _ in range(rows)]).to(x.device, torch.int32)
    label = f"experts without a block gated={gated} {order}"
    r = check(layer, parts, cls, x, ids, w, f"{label}: all routes", uniform=False)
    assert not r.got.contiguous().view(-1).view(torch.int16).any(), f"{label}: a token of such experts is not +0.0"
    assert bool((r.rows.fc1 == POISON16).all()), f"{label}: FC1 values were written for experts without a block"
    STATS["tokens of experts without a block that are +0.0"] += rows
    ids_m[5] = ids[5]
    is_empty = torch.isin(ids_m, torch.tensor(empty, device=ids_m.device, dtype=ids_m.dtype))
    mixed = is_empty.any(dim=1) & (~is_empty).any(dim=1)
    assert int(mixed.sum()) > rows // 2
    rm = check(layer, parts, cls, x, ids_m, w, f"{label}: mixed", uniform=order == "input_major")
    assert not rm.got[5].contiguous().view(-1).view(torch.int16).any()
    STATS["mixed tokens with the oracle's bits"] += int(mixed.sum())


def test_zz_every_check_ran(capsys):
    """Prints what the checks of this run compared. Run with the whole file: a check that never ran fails here."""
    with capsys.disabled():
        print("\n#1537 ragged WS A16 prefill, checks of this run:")
        for name, count in sorted(STATS.items()):
            print(f"  {count:8d}  {name}")
        for key, why in sorted(NO_UNIFORM.items(), key=str):
            print(f"  no uniform program today for {key}: {why}")
    if not STATS:
        pytest.skip("no other test of this file ran in this session")
    need = ["tokens with the oracle's output bits", "routes with today's FC1, activation and FC2 bits",
            "blocks beyond a width found untouched", "FC2 rows of experts without a block that are +0.0"]
    missing = [name for name in need if not STATS[name]]
    assert not missing, f"checks that never ran: {missing}"
