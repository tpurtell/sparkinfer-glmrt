"""#1537: ragged expert width on the routed INT8 decode slots, bitwise on the GPU.

Every expert has its own intermediate width ``128 * n_blocks[e]`` (0 = no neuron on this rank). The rule under test:
an expert computes exactly what today's kernel computes for a layer of uniform width ``128 * n_blocks[e]``.

Oracle: ``fitq2_slots_helpers.reference_a8_routed_moe`` (bit-exact CPU INT8 GEMM per expert) on each expert's own
projections; an expert without a block contributes +0.0. Covered:

- every width equal to the maximum: the ragged program gives the bits of today's (``ragged=False``) program, and the
  ragged storage is byte for byte today's;
- random widths with 0, 1 and the maximum; all widths equal; one expert in every row; every row count of every
  capacity in one captured live-rows graph; every code of M and X; both tile orders; gated and ungated;
- an expert's result does not depend on the experts that run with it, nor on the row count;
- TP shares (FORMAT-3b: rank ``r`` holds one block more if ``(r - e) mod TP < n_e mod TP``), with local counts of 0
  and different counts of one expert on different ranks;
- one captured graph replayed with new routes, inputs and row counts (no host sync between replays);
- weight regions that end at an unmapped page (memcheck does not see ``cp.async`` reads, #1131);
- single rows with a row scale of 2^-126 between normal rows (FORMAT-3b);
- the FP16 bits of every route before the output rotation and the top-k sum (which can turn a -0.0 into +0.0),
  including a batch whose selected experts all have a local count of 0.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.fitq2_routed import fitq2_stage_routed_words, restage_fitq2_expert_n64_major
from b12x.moe._shared.kernels.w4a16.fitq2_slots import (
    bind_mixed_trellis_slots,
    compile_fitq2_slots,
    make_slot_buffers,
    run_bound_mixed_trellis_slots,
)
from b12x.moe._shared.kernels.w4a16.fitq2_slots_a8_decode import A8S_CLASSES, a8s_class_for
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations, fitq_row_scale_table
from b12x.moe._shared.trellis_codebooks import FITQ, trellis_tile_u32
from tests.moe import test_fitq2_slots_a8_decode as t
from tests.moe import test_fitq_routed_experts as base
from tests.moe import fitq2_slots_helpers as helpers
from tests.moe.fitq2_slots_helpers import reference_a8_routed_moe
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

t.MARKERS.update(fq5=1035, fq5p5=10355)      # the INT8 decode test table lacks the two row-sum codes of class X
MARKERS = t.MARKERS
SMALL = (2048, 512, (64, 256, 64, 256))      # Qwen4 MoE: FC2 K = 4 blocks, one K1024 split
WIDE = (768, 4096, (64, 256, 64, 256))       # NemoChonk Nano: FC2 K = 32 blocks, four K1024 splits
EXPERTS, TOP_K = t.EXPERTS, t.TOP_K
TINY = 2.0 ** -126


def tp_local_blocks(n_e: int, e: int, r: int, tp: int) -> int:
    """FORMAT-3b section 4: whole blocks, rank ``r`` holds one more if ``(r - e) mod TP < n_e mod TP``."""
    return n_e // tp + (1 if (r - e) % tp < n_e % tp else 0)


def random_blocks(max_blocks: int, seed: int, experts: int = EXPERTS) -> list[int]:
    """Random counts that always contain 0, 1 and the maximum."""
    gen = torch.Generator().manual_seed(seed)
    n = torch.randint(0, max_blocks + 1, (experts,), generator=gen).tolist()
    for i, v in zip(torch.randperm(experts, generator=gen)[:3].tolist(), (0, 1, max_blocks)):
        n[i] = v
    return n


def _stage(p, marker: int, order: str) -> torch.Tensor:
    """One projection's tiles as the kernels read them: staged words, then the tile order."""
    words = fitq2_stage_routed_words(p.trellis.contiguous().view(torch.int32)[None], base.CODES[marker]).contiguous()
    if order == "n64_major":
        words = restage_fitq2_expert_n64_major(words)
    return words.reshape(-1)


def build_ragged_layer(shape, codes, fc1, fc2, n_blocks, *, gated=True, order="input_major", arena=None,
                       tiny_rows=0, seed=0):
    """The ragged slot form of one layer plus its oracle. ``arena``: a ``VmmGuardArena``; every weight region and
    every row-scale table then ends at an unmapped page. ``tiny_rows``: that many rows of every projection get a
    row scale of 2^-126."""
    device = torch.device("cuda", torch.cuda.current_device())
    hidden, imax, _ = shape
    E, k = len(fc1), len(codes)
    width = [128 * int(n) for n in n_blocks]
    ones_h = torch.ones(hidden, dtype=torch.float16, device=device)

    def proj(kk, nn, code, role, e):
        p = t._proj(kk, nn, code, role + 10 * seed, e, torch.float32)
        if tiny_rows:
            gen = torch.Generator().manual_seed(977 * e + role + 31 * nn)
            rows = torch.randperm(nn, generator=gen)[:tiny_rows].to(device)
            q = SimpleNamespace(**vars(p))
            q.srow = p.srow.clone()
            q.srow[rows] = TINY
            marker = MARKERS[code]
            from tests.moe import test_fitq_q_routed_experts as qmod
            from b12x.moe._shared.kernels.w4a16.mixed_trellis import fitq_q_default_unit

            if marker in (4, 1046):
                q.scale = base._ref(base.FITQ2_NAMES[marker]).engine_scale(q.srow.cpu(), base.FITQ2_NAMES[marker]).to(device)
            else:
                q.scale = qmod._scale(q, marker, fitq_q_default_unit(base.CODES[marker]))
            return q
        return p

    live = [e for e in range(E) if width[e]]
    gate = {e: proj(hidden, width[e], codes[fc1[e]], 0, e) for e in live} if gated else None
    up = {e: proj(hidden, width[e], codes[fc1[e]], 1, e) for e in live}
    down = {e: proj(width[e], hidden, codes[fc2[e]], 2, e) for e in live}
    # Kernel tables at stride I_max; entries beyond an expert's width are NaN (a read of one would show).
    cols = 3 if gated else 2
    inter = torch.full((E, cols * imax), float("nan"), dtype=torch.float16, device=device)
    up_suh = ones_h.repeat(E, 1)
    gate_suh = ones_h.repeat(E, 1) if gated else None
    down_svh = ones_h.repeat(E, 1)
    o_inter, o_gate_suh, o_up_suh, o_down_svh = {}, {}, {}, {}
    for e in live:
        parts = ([gate[e].svh] if gated else []) + [up[e].svh, down[e].suh]
        for c, part in enumerate(parts):
            inter[e, c * imax: c * imax + width[e]] = part
        o_inter[e] = torch.cat(parts)
        up_suh[e] = up[e].suh
        down_svh[e] = down[e].svh
        o_up_suh[e], o_down_svh[e] = up[e].suh, down[e].svh
        if gated:
            gate_suh[e] = gate[e].suh
            o_gate_suh[e] = gate[e].suh
    rotations = MixedTrellisRotations(intermediate=inter.contiguous(), gate_suh=gate_suh, up_suh=up_suh.contiguous(),
                                      down_svh=down_svh.contiguous())
    oracle_rot = SimpleNamespace(intermediate=o_inter, gate_suh=o_gate_suh, up_suh=o_up_suh, down_svh=o_down_svh)

    def region(parts, dtype):
        if not parts:
            data = torch.zeros(4, dtype=dtype, device=device)
        else:
            data = torch.cat(parts).contiguous()
        if arena is not None and parts:
            data, _ = arena.wrap_tensor(data, align=16)
        return data

    dummy = torch.zeros(4, dtype=torch.uint8, device=device)
    tiers, counts = [], []
    for s, code in enumerate(codes):
        marker = MARKERS[code]
        f1 = [e for e in range(E) if fc1[e] == s]
        f2 = [e for e in range(E) if fc2[e] == s]
        w13 = ([_stage(gate[e], marker, order) for e in f1 if width[e]] if gated else []) + [
            _stage(up[e], marker, order) for e in f1 if width[e]]
        w2 = [_stage(down[e], marker, order) for e in f2 if width[e]]
        s13 = ([gate[e].srow for e in f1 if width[e]] if gated else []) + [up[e].srow for e in f1 if width[e]]
        # FC2 row scales: H per down expert, also for an expert without a block (never read then).
        s2 = [down[e].srow if width[e] else torch.full((hidden,), float("nan"), device=device) for e in f2]
        g13 = fitq_row_scale_table(s13, device=device)
        g2 = fitq_row_scale_table(s2, device=device)
        if arena is not None and marker in (4, 1046):      # Q codes are copied behind a unit header at bind
            g13 = arena.wrap_tensor(g13, align=16)[0] if g13.numel() else g13
            g2 = arena.wrap_tensor(g2, align=16)[0] if g2.numel() else g2
        tiers.append(SimpleNamespace(
            num_experts=max(len(f1), 1), trellis_codebook=FITQ, tile_order=order, w13=region(w13, torch.int32),
            w2=region(w2, torch.int32), w13_scale=dummy, w2_scale=dummy, w13_global_scale=g13, w2_global_scale=g2))
        counts.append((len(f1) if gated else 0, len(f1), len(f2)))
    layer = SimpleNamespace(
        tiers=tuple(tiers), codes=tuple(MARKERS[c] for c in codes), counts=tuple(counts),
        descriptor=torch.tensor(t.slot_descriptor(k, fc1, fc2, gated), dtype=torch.int32, device=device),
        mapping=torch.arange(E, dtype=torch.int32, device=device), rotations=rotations,
        n_blocks=[int(n) for n in n_blocks])
    return layer, (gate, up, down, oracle_rot)


def oracle(x, ids, w, parts, *, gated=True, output_dtype=torch.bfloat16):
    """The CPU INT8 oracle; routes to an expert without a block add +0.0."""
    gate, up, down, rot = parts
    ids = torch.where(torch.isin(ids, torch.tensor(sorted(up), device=ids.device, dtype=ids.dtype)), ids,
                      torch.full_like(ids, -1))
    kw = {} if gated else dict(activation=CLAMPED_RELU2, swiglu_limit=16.0)
    return reference_a8_routed_moe(x, ids, w, gate, up, down, rot, output_dtype=output_dtype, **kw)


def oracle_routes(x, ids, parts, *, gated=True):
    """FP16 bits of every route's FC2 result as the kernel stores it, before the output rotation and the top-k sum
    (``int16 [M * top_k, H]``, row = ``token * top_k + slot``): the CPU INT8 oracle of ``reference_a8_routed_moe``
    stopped after FC2. A route to an expert without a block is +0.0 (all bits 0). The reduction that follows can
    turn a -0.0 into +0.0, so the sign of a zero is only visible here (review #50100)."""
    gate, up, down, rot = parts
    m, hidden = x.shape
    top_k = ids.shape[1]
    kw = {} if gated else dict(activation=CLAMPED_RELU2, swiglu_limit=16.0)
    want = torch.zeros((m * top_k, hidden), dtype=torch.float16, device=x.device)
    for expert in sorted(set(ids.reshape(-1).tolist()) & set(up)):
        where = (ids == expert).nonzero()
        token, slot = where[:, 0], where[:, 1]
        x_e = x.index_select(0, token).to(torch.float16).to(torch.float32)
        rot_u = helpers._run_exact_had128_f32((x_e * rot.up_suh[expert].float()).half().float()).half()
        if gated:
            rot_g = helpers._run_exact_had128_f32((x_e * rot.gate_suh[expert].float()).half().float()).half()
            act = helpers._run_exact_inter_rot_act_f16(
                helpers._a8_gemm(rot_g, gate[expert]), helpers._a8_gemm(rot_u, up[expert]), rot.intermediate[expert],
                activation="silu", swiglu_limit=None)
        else:
            act = helpers.ungated_fix._run_exact_inter_rot_ungated_f16(
                helpers._a8_gemm(rot_u, up[expert]), rot.intermediate[expert], **kw)
        want[token * top_k + slot] = helpers._a8_gemm(act, down[expert]).to(torch.float16)
    return want.view(torch.int16)


def assert_route_bits(buffers, want_routes, rows, label):
    """The kernel's per-route FC2 FP16 bits of the first ``rows`` tokens against :func:`oracle_routes`."""
    n = rows * TOP_K
    got = buffers.fc2.reshape(-1).view(torch.int16)[: n * want_routes.shape[1]].reshape(n, -1)
    if not torch.equal(got, want_routes[:n]):
        bad = got != want_routes[:n]
        neg_zero = int(((got == -32768) & bad).sum())
        raise AssertionError(f"{label}: {int(bad.sum())} route FP16 values differ before the reduction "
                             f"({neg_zero} of them are -0.0 in the kernel)")


_LAUNCH: dict = {}


def launch_for(slot_class, capacity, shape, *, order="input_major", live_rows=True, gated=True, ragged=True):
    key = (slot_class, capacity, shape[:2], order, live_rows, gated, ragged)
    if key not in _LAUNCH:
        device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        hidden, inter, tile = shape
        slots = max_packed_route_slots(capacity * TOP_K, 8, EXPERTS)
        launch = compile_fitq2_slots(
            slot_class=slot_class, size_m=capacity, hidden_size=hidden, intermediate_size=inter,
            route_num_experts=EXPERTS, top_k=TOP_K, max_m_blocks=(slots + 7) // 8,
            sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=tile, trellis_codebook="fitq", moe_block_size=8, rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16", direct_topk_routes=False, activations="a8", a8_decode=True,
            live_rows=live_rows, tile_order=order, activation="silu" if gated else CLAMPED_RELU2,
            swiglu_limit=None if gated else 16.0, ragged=ragged)
        assert launch.ragged == ragged
        _LAUNCH[key] = (launch, make_slot_buffers(launch, device=device, sms=int(props.multi_processor_count)))
    return _LAUNCH[key]


def bind(layer, launch):
    return bind_mixed_trellis_slots(layer.tiers, layer.codes, layer.mapping, layer.descriptor, layer.rotations,
                                    launch, counts=layer.counts, n_blocks=layer.n_blocks if launch.ragged else None)


def run(layer, slot_class, shape, x, ids, w, *, capacity=None, order="input_major", gated=True, ragged=True,
        want_routes=None, label=""):
    """One exact-rows launch with poisoned scratch. ``want_routes``: also check the per-route FC2 bits."""
    launch, buffers = launch_for(slot_class, capacity or x.shape[0], shape, order=order, live_rows=False, gated=gated,
                                 ragged=ragged)
    b = bind(layer, launch)
    t.poison(buffers)
    buffers.output.fill_(float("nan"))
    out = run_bound_mixed_trellis_slots(x.contiguous(), w.contiguous(), ids.contiguous(), b, buffers).clone()
    torch.cuda.synchronize()
    if want_routes is not None:
        assert_route_bits(buffers, want_routes, x.shape[0], label)
    return out


def check(layer, parts, slot_class, shape, x, ids, w, label, *, order="input_major", gated=True, caps=(1, 16, 64)):
    """Oracle bits; every row alone on the capacity-1 program; every live count of ``caps`` in one graph each."""
    want = oracle(x, ids, w, parts, gated=gated)
    assert torch.isfinite(want).all(), f"{label}: the oracle is not finite"
    want_routes = oracle_routes(x, ids, parts, gated=gated)
    alone = torch.cat([run(layer, slot_class, shape, x[r:r + 1], ids[r:r + 1], w[r:r + 1], order=order, gated=gated,
                           want_routes=want_routes[r * TOP_K:(r + 1) * TOP_K], label=f"{label} row {r} alone")
                       for r in range(x.shape[0])])
    if want.view(torch.int16).any():
        assert_bitwise_equal(alone, want, f"{label}: single-row runs vs the CPU INT8 oracle")
    else:       # an all-empty batch: the helper refuses an all-zero output, and here it is the expected one
        assert not alone.view(torch.int16).any(), f"{label}: single-row runs are not +0.0 everywhere"
    live = torch.ones(1, dtype=torch.int32, device=x.device)
    for cap in caps:
        launch, buffers = launch_for(slot_class, cap, shape, order=order, live_rows=True, gated=gated)
        b = bind(layer, launch)
        xc, wc, ic = x[:cap].contiguous(), w[:cap].contiguous(), ids[:cap].contiguous()
        live.fill_(cap)
        run_bound_mixed_trellis_slots(xc, wc, ic, b, buffers, live_rows_ptr=live)
        torch.cuda.synchronize()
        with kernel_resolution_guard(f"ragged slot a8 decode cap={cap}"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_mixed_trellis_slots(xc, wc, ic, b, buffers, live_rows_ptr=live)
            for rows in range(1, cap + 1):
                t.poison(buffers)
                buffers.output.fill_(float("nan"))
                live.fill_(rows)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(buffers.output[:rows].view(torch.int16), want[:rows].view(torch.int16)), \
                    f"{label} cap={cap} rows={rows}: differs from the oracle"
                assert_route_bits(buffers, want_routes, rows, f"{label} cap={cap} rows={rows}")
                assert rows == cap or torch.isnan(buffers.output[rows:cap]).all(), f"{label} cap={cap} rows={rows}: tail"
        del graph
    return want


# ------------------------------------------------------------------------------------------------------ tests
@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize(("shape", "gated"), [(SMALL, True), (WIDE, False)], ids=["qwen4_gated", "nemo_ungated"])
def test_full_width_gives_todays_bits_and_bytes(shape, gated, order):
    """Every width at the maximum: today's storage bytes, and today's program's output bits."""
    codes, fc1, fc2 = t.make_layer("T5", "run2")
    cls = a8s_class_for([MARKERS[c] for c in codes])
    old, parts_old = t.build_layer(shape, codes, fc1, fc2, gated=gated, order=order)
    new, parts = build_ragged_layer(shape, codes, fc1, fc2, [shape[1] // 128] * EXPERTS, gated=gated, order=order)
    for s, (a, b) in enumerate(zip(old.tiers, new.tiers)):
        for name in ("w13", "w2", "w13_global_scale", "w2_global_scale"):
            ta, tb = getattr(a, name), getattr(b, name)
            if old.counts[s][1 if name.startswith("w13") else 2]:
                assert torch.equal(ta.reshape(-1), tb.reshape(-1)), f"slot {s} {name}: ragged storage differs"
    x, ids, w = t.inputs(shape[0], 1_537_100)
    kw = dict(order=order, gated=gated)
    got_old = run(old, cls, shape, x, ids, w, ragged=False, **kw)
    got_new = run(new, cls, shape, x, ids, w, **kw)
    assert_bitwise_equal(got_new, got_old, f"full width {order}: ragged program vs today's program")
    assert_bitwise_equal(got_new, oracle(x, ids, w, parts, gated=gated), f"full width {order}: oracle")
    for rows in (1, 4, 8, 16, 32):
        assert_bitwise_equal(run(new, cls, shape, x[:rows], ids[:rows], w[:rows], **kw),
                             run(old, cls, shape, x[:rows], ids[:rows], w[:rows], ragged=False, **kw),
                             f"full width {order} rows={rows}")


@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize("set_name", ["T1", "T5", "P:fq2+fq3"])
def test_random_widths_bitwise_and_every_row_count(set_name, order):
    codes, fc1, fc2 = t.make_layer(set_name, "split")
    cls = a8s_class_for([MARKERS[c] for c in codes])
    n = random_blocks(SMALL[1] // 128, 1_537_200 + len(codes))
    layer, parts = build_ragged_layer(SMALL, codes, fc1, fc2, n, order=order)
    x, ids, w = t.inputs(SMALL[0], 1_537_201)
    check(layer, parts, cls, SMALL, x, ids, w, f"{set_name} {order} widths {n}", order=order)


@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize(("shape", "gated"), [(SMALL, True), (WIDE, False)], ids=["qwen4_gated", "nemo_ungated"])
def test_low_and_top_codes_in_one_layer_with_different_widths(shape, gated, order):
    """One class X layer that mixes fq2p5 with the three widest codes (fq5 and fq5p5: the ``u8`` multiply with the
    row-sum correction; fq6: 48-word tiles), every code on both projections and at several widths, against the CPU
    INT8 oracle: every row alone, and every live count of a 1-, 16- and 64-row graph."""
    codes = t.by_bytes(("fq2p5", "fq5", "fq5p5", "fq6"))
    assert len(codes) == 4
    fc1 = tuple(e % 4 for e in range(EXPERTS))
    fc2 = tuple((e // 2 + 1) % 4 for e in range(EXPERTS))
    mb = shape[1] // 128
    n = random_blocks(mb, 1_539_000)
    for c in range(4):                                   # every code: the maximum, one block and one more width
        mine = [e for e in range(EXPERTS) if fc1[e] == c]
        n[mine[0]], n[mine[1]], n[mine[2]] = mb, 1, 3
    layer, parts = build_ragged_layer(shape, codes, fc1, fc2, n, gated=gated, order=order)
    x, ids, w = t.inputs(shape[0], 1_539_001)
    check(layer, parts, "X", shape, x, ids, w, f"fq2p5+fq5+fq5p5+fq6 gated={gated} {order} widths {n}", order=order,
          gated=gated)


@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize("blocks", ["random", "equal_5", "equal_1", "odd"])
def test_wide_ungated_layer_split_k_orders(blocks, order):
    """NemoChonk Nano geometry (FC2 of up to four K1024 splits): the order of sums at ragged K, odd counts too."""
    codes, fc1, fc2 = ("fq2p5", "fq3p5"), tuple(e % 2 for e in range(EXPERTS)), tuple((e // 2) % 2 for e in range(EXPERTS))
    mb = WIDE[1] // 128
    n = {"random": random_blocks(mb, 1_537_300), "equal_5": [5] * EXPERTS, "equal_1": [1] * EXPERTS,
         "odd": [1 + 2 * (e % (mb // 2)) for e in range(EXPERTS)]}[blocks]
    layer, parts = build_ragged_layer(WIDE, codes, fc1, fc2, n, gated=False, order=order)
    x, ids, w = t.inputs(WIDE[0], 1_537_301)
    check(layer, parts, "M", WIDE, x, ids, w, f"nemo {blocks} {order}", order=order, gated=False, caps=(1, 8, 64))


@pytest.mark.parametrize("slot_class", ["M", "X"])
def test_every_code_of_the_class(slot_class):
    """Each code alone on its class binary, random widths, both projections on that code."""
    x, ids, w = t.inputs(SMALL[0], 1_537_400)
    codes = A8S_CLASSES[slot_class] if slot_class == "M" else tuple(c for c in A8S_CLASSES["X"]
                                                                   if c not in A8S_CLASSES["M"])
    for i, code in enumerate(codes):
        n = random_blocks(SMALL[1] // 128, 1_537_401 + i)
        layer, parts = build_ragged_layer(SMALL, (code,), (0,) * EXPERTS, (0,) * EXPERTS, n,
                                          order=t.ORDERS[i % 2])
        check(layer, parts, slot_class, SMALL, x, ids, w, f"{code} on {slot_class}", order=t.ORDERS[i % 2],
              caps=(1, 64))


@pytest.mark.parametrize("order", t.ORDERS)
def test_one_expert_in_every_row_and_independence(order):
    """One expert routed by every row (several route blocks), and its result with different co-running experts:
    with a weight of 1 on it and 0 on the others the output is that expert's alone, bit for bit, whoever runs
    beside it and however many rows there are."""
    codes, fc1, fc2 = t.make_layer("T1", "run2")
    cls = a8s_class_for([MARKERS[c] for c in codes])
    n = random_blocks(SMALL[1] // 128, 1_537_500)
    n[3] = 3
    layer, parts = build_ragged_layer(SMALL, codes, fc1, fc2, n, order=order)
    x, ids, w = t.inputs(SMALL[0], 1_537_501)
    ids[:, 0] = 3
    for r in range(ids.shape[0]):                       # keep the other routes of a row off expert 3
        others = [e for e in torch.randperm(EXPERTS, generator=torch.Generator().manual_seed(r)).tolist() if e != 3]
        ids[r, 1:] = torch.tensor(others[:TOP_K - 1], device=ids.device, dtype=ids.dtype)
    check(layer, parts, cls, SMALL, x, ids, w, f"one expert everywhere {order}", order=order, caps=(64,))
    w1 = torch.zeros_like(w)
    w1[:, 0] = 1.0
    ref = run(layer, cls, SMALL, x, ids, w1, order=order)
    ids2 = ids.clone()
    ids2[:, 1:] = torch.roll(ids[:, 1:], 5, dims=0)     # other experts beside expert 3
    assert_bitwise_equal(run(layer, cls, SMALL, x, ids2, w1, order=order), ref, "other co-running experts")
    for rows in (1, 7, 33):
        assert_bitwise_equal(run(layer, cls, SMALL, x[:rows], ids2[:rows], w1[:rows], order=order), ref[:rows],
                             f"rows={rows}")


@pytest.mark.parametrize("tp", [2, 3, 4, 8])
def test_tp_shares_with_zero_and_uneven_counts(tp):
    """Each rank of an uneven split, every rank a layer of its own: local counts of 0 and counts of one expert that
    differ between ranks."""
    codes, fc1, fc2 = t.make_layer("T2", "split")
    cls = a8s_class_for([MARKERS[c] for c in codes])
    gen = torch.Generator().manual_seed(1_537_600 + tp)
    total = torch.randint(1, 4 * tp + 1, (EXPERTS,), generator=gen).tolist()
    total[0], total[1] = 1, tp + 1                       # ranks with 0, and ranks that differ by one
    local = [[tp_local_blocks(n, e, r, tp) for e, n in enumerate(total)] for r in range(tp)]
    assert all(sum(local[r][e] for r in range(tp)) == total[e] for e in range(EXPERTS))
    assert any(0 in row for row in local) and len({local[r][1] for r in range(tp)}) == 2
    x, ids, w = t.inputs(SMALL[0], 1_537_601)
    for r in range(tp):
        if max(local[r]) > SMALL[1] // 128:
            continue
        layer, parts = build_ragged_layer(SMALL, codes, fc1, fc2, local[r], seed=r + 1)
        check(layer, parts, cls, SMALL, x, ids, w, f"TP{tp} rank {r} counts {local[r]}", caps=(16,))


@pytest.mark.parametrize("order", t.ORDERS)
def test_one_graph_replays_changing_routes(order):
    """One captured graph; routes, inputs, weights and the live row count change in place between replays."""
    codes, fc1, fc2 = t.make_layer("T5", "split")
    cls = a8s_class_for([MARKERS[c] for c in codes])
    layer, parts = build_ragged_layer(SMALL, codes, fc1, fc2, random_blocks(SMALL[1] // 128, 1_537_700), order=order)
    cap = 64
    launch, buffers = launch_for(cls, cap, SMALL, order=order, live_rows=True)
    b = bind(layer, launch)
    x, ids, w = t.inputs(SMALL[0], 1_537_701)
    live = torch.full((1,), cap, dtype=torch.int32, device=x.device)
    run_bound_mixed_trellis_slots(x, w, ids, b, buffers, live_rows_ptr=live)
    torch.cuda.synchronize()
    with kernel_resolution_guard("ragged slot a8 decode replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_bound_mixed_trellis_slots(x, w, ids, b, buffers, live_rows_ptr=live)
        for step, rows in enumerate((64, 1, 17, 64, 3, 40, 8, 64)):
            xn, idn, wn = t.inputs(SMALL[0], 1_537_710 + step)
            if step % 3 == 2:
                idn[:, 0] = idn[0, 0]                    # one expert in every row
            x.copy_(xn), ids.copy_(idn), w.copy_(wn)
            want = oracle(x[:rows], ids[:rows], w[:rows], parts)
            t.poison(buffers)
            buffers.output.fill_(float("nan"))
            live.fill_(rows)
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            assert torch.equal(buffers.output[:rows].view(torch.int16), want.view(torch.int16)), \
                f"replay {step} rows={rows} {order}"
            assert rows == cap or torch.isnan(buffers.output[rows:cap]).all()


@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize("gated", [True, False])
def test_every_selected_expert_without_a_block_gives_plus_zero(gated, order):
    """A batch whose routes all go to experts with a local count of 0: every route's FP16 value and every output is
    +0.0, bit for bit (checked before the reduction, where a -0.0 would still show), beside the same batch with one
    live expert per row."""
    shape = SMALL if gated else WIDE
    codes, fc1, fc2 = t.make_layer("T5", "split")
    if not gated:
        codes, fc1, fc2 = ("fq2p5", "fq3p5"), tuple(e % 2 for e in range(EXPERTS)), tuple((e // 2) % 2 for e in range(EXPERTS))
    cls = a8s_class_for([MARKERS[c] for c in codes])
    n = random_blocks(shape[1] // 128, 1_538_000)
    empty = list(range(0, EXPERTS, 2))[:TOP_K] + [1]
    assert len(empty) > TOP_K
    for e in empty:
        n[e] = 0
    layer, parts = build_ragged_layer(shape, codes, fc1, fc2, n, gated=gated, order=order)
    x, _, w = t.inputs(shape[0], 1_538_001)
    gen = torch.Generator().manual_seed(1_538_002)
    ids = torch.stack([torch.tensor(empty)[torch.randperm(len(empty), generator=gen)[:TOP_K]]
                       for _ in range(x.shape[0])]).to(x.device, torch.int32)
    w = -w.abs()                                         # negative weights: a -0.0 route would also flip the sum
    want = check(layer, parts, cls, shape, x, ids, w, f"all routes empty gated={gated} {order}", order=order,
                 gated=gated, caps=(1, 64))
    assert not want.view(torch.int16).any(), "the oracle of an all-empty batch is not +0.0"
    assert not oracle_routes(x, ids, parts, gated=gated).any()
    live = next(e for e in range(EXPERTS) if n[e])
    ids[:, 0] = live
    check(layer, parts, cls, shape, x, ids, w, f"one live route gated={gated} {order}", order=order, gated=gated,
          caps=(64,))


@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize(("shape", "gated", "codes"), [(SMALL, True, ("fq2", "fq4")), (WIDE, False, ("fq2p5", "fq4"))],
                         ids=["qwen4_gated", "nemo_ungated"])
def test_regions_end_at_an_unmapped_page(shape, gated, codes, order):
    """Every weight region (and the row scales of fq4, which bind in place) ends at an unmapped page; the last
    expert of every region once has the maximum width, once one block and once none."""
    from tests.test_fitq2_routed_a8_decode_guard_pages import VmmGuardArena

    fc1 = tuple(e % 2 for e in range(EXPERTS))
    fc2 = tuple((e // 3) % 2 for e in range(EXPERTS))
    cls = a8s_class_for([MARKERS[c] for c in codes])
    mb = shape[1] // 128
    x, ids, w = t.inputs(shape[0], 1_537_800)
    for tail in (mb, 1, 0):
        n = random_blocks(mb, 1_537_801 + tail)
        n[-1] = n[-2] = n[-3] = n[-4] = tail             # the last experts of every slot's regions
        arena = VmmGuardArena()
        try:
            layer, parts = build_ragged_layer(shape, codes, fc1, fc2, n, gated=gated, order=order, arena=arena)
            check(layer, parts, cls, shape, x, ids, w, f"guard pages tail={tail} {order}", order=order, gated=gated,
                  caps=(1, 64))
        finally:
            torch.cuda.synchronize()
            arena.close()


@pytest.mark.parametrize("gated", [True, False])
def test_single_rows_with_a_row_scale_of_2_pow_minus_126(gated):
    """FORMAT-3b: single rows of any projection can have a row scale of 2^-126, between normal rows."""
    shape = SMALL if gated else WIDE
    codes, fc1, fc2 = t.make_layer("T5", "split")
    if not gated:
        codes, fc1, fc2 = ("fq2p5", "fq3p5"), tuple(e % 2 for e in range(EXPERTS)), tuple((e // 2) % 2 for e in range(EXPERTS))
    cls = a8s_class_for([MARKERS[c] for c in codes])
    n = random_blocks(shape[1] // 128, 1_537_900)
    layer, parts = build_ragged_layer(shape, codes, fc1, fc2, n, gated=gated, tiny_rows=5)
    x, ids, w = t.inputs(shape[0], 1_537_901)
    want = check(layer, parts, cls, shape, x, ids, w, f"2^-126 rows gated={gated}", gated=gated, caps=(1, 64))
    normal, normal_parts = build_ragged_layer(shape, codes, fc1, fc2, n, gated=gated)
    assert not torch.equal(want, oracle(x, ids, w, normal_parts, gated=gated)), "the tiny rows changed nothing"
