"""#1537: row scales of 2^-126 (FORMAT-3b: the row scale of an all-zero row) in today's WS INT8 prefill, on the GPU.

The prefill certifies one fixed-point FC2 shift per layer from the down row scales. With tiny rows placed singly in
every H128 block, as a whole block, as a whole expert and in every expert (and, for FC1, singly and as a whole
128-neuron block of gate and up), the kernel must still meet the emulator standard of ``test_fitq2_slots_ws_a8``
(FC2 bitwise from the GPU's own INT8 activations), stay finite, and leave everything around the tiny rows alone:

- tiny down rows contribute exactly nothing: 2^-120 in their place gives the same output bits;
- tokens that do not route the tiny expert have the bits of the layer without tiny rows, run with the tiny layer's
  shift (so the comparison runs in every case);
- a 128-neuron FC1 block of tiny rows gives INT8 activations and a block scale of exactly 0;
- the FC1 quantiser with a block maximum between 2^-126 and 126.9995 / FLT_MAX (about 3.7e-37), where its
  reciprocal is past FP32 (``test_fc1_block_maximum_below_the_reciprocal_range``).
The ``gate_block`` case is not compared with the emulator: its activations are where the INT8 quantiser's
reciprocal is past FP32, so it only checks that the output is finite and that 2^-120 gives the same bits.
``CHECKS`` counts what ran; the last test prints it and fails if a comparison was skipped.
The CPU side (bound, shift, the arithmetic) is ``test_fitq2_slots_ws_a8_tiny_scale_cpu``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8 import ws8s_class_for
from b12x.moe._shared.kernels.w4a16.mixed_trellis import fitq_q_default_unit
from tests.moe import test_fitq2_slots_ws_a8 as t
from tests.moe import test_fitq_q_routed_experts as q
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

TINY = 2.0 ** -126
CHECKS: Counter = Counter()
# The INT8 quantiser's ``126.9995 / amax`` is infinite for a block maximum up to this (and 0 up to 2^-126).
RCP_INF_BELOW = 126.9995 / 3.4028234663852886e38
A_SC_FACTOR = 1.0 / (128.0 ** 0.5 * 127.0)
ROWS = 256
VICTIM = 5          # the expert that gets the tiny block / is tiny as a whole
WHERE = ("down_rows", "down_block", "down_expert", "down_all", "fc1_rows", "fc1_block", "gate_block")


def _with_srow(p, marker, rows, value):
    out = SimpleNamespace(**vars(p))
    out.srow = p.srow.clone()
    out.srow[rows] = value
    name = base.FITQ2_NAMES[marker]
    if marker in (4, 1046):
        out.scale = base._ref(name).engine_scale(out.srow.cpu(), name).to(p.srow.device)
    else:
        out.scale = q._scale(out, marker, fitq_q_default_unit(base.CODES[marker]))
    return out


def tiny_layer(codes, fc1, fc2, where, value=TINY):
    """``t.build_layer`` with tiny row scales swapped into the projection cache for the build."""
    hidden, inter = t.QWEN
    swapped = {}

    def swap(k, n, slot_of, role, e, rows):
        code = codes[slot_of[e]]
        key = (k, n, code, role, e, torch.float32)
        p = t._proj(*key)
        swapped[key] = p
        t._PROJ[key] = _with_srow(p, t.MARKERS[code], rows, value)

    gen = torch.Generator().manual_seed(1537)
    try:
        for e in range(t.EXPERTS):
            if where == "down_rows":
                rows = torch.cat([128 * b + torch.randperm(128, generator=gen)[: 1 + (e + b) % 4]
                                  for b in range(hidden // 128)])
                swap(inter, hidden, fc2, 2, e, rows)
            elif where == "down_block" and e == VICTIM:
                swap(inter, hidden, fc2, 2, e, torch.arange(256, 384))
            elif (where == "down_expert" and e == VICTIM) or where == "down_all":
                swap(inter, hidden, fc2, 2, e, torch.arange(hidden))
            elif where == "fc1_rows":
                for role in (0, 1):
                    rows = torch.cat([128 * b + torch.randperm(128, generator=gen)[: 1 + (e + b + role) % 4]
                                      for b in range(inter // 128)])
                    swap(hidden, inter, fc1, role, e, rows)
            elif where == "fc1_block" and e == VICTIM:
                for role in (0, 1):
                    swap(hidden, inter, fc1, role, e, torch.arange(128, 256))
            elif where == "gate_block" and e == VICTIM:
                swap(hidden, inter, fc1, 0, e, torch.arange(128, 256))
        return t.build_layer(t.QWEN, codes, fc1, fc2)
    finally:
        t._PROJ.update(swapped)


def _run(layer, cls, x, ids, w):
    launch, buffers = t.launch_for(cls, t.CAP, t.QWEN, out="bf16", **t.layer_kw(layer))
    b = t.bind(layer, launch)
    got = t.run(x, w, ids, b, buffers)
    return launch, buffers, b, got


@pytest.mark.parametrize("where", WHERE)
@pytest.mark.parametrize("set_name", ["T1", "T6", "P:fq4+fq5"])
def test_tiny_row_scales_in_todays_prefill(set_name, where, monkeypatch):
    codes, fc1, fc2 = t.make_layer(set_name, "split")
    cls = ws8s_class_for([t.MARKERS[c] for c in codes])
    x, ids, w = t.inputs(t.QWEN[0], 1_537_300, rows=ROWS)
    plain, _ = t.build_layer(t.QWEN, codes, fc1, fc2)
    _, _, b_plain, got_plain = _run(plain, cls, x, ids, w)
    layer, (gate, up, down) = tiny_layer(codes, fc1, fc2, where)
    launch, buffers, b, got = _run(layer, cls, x, ids, w)
    label = f"tiny {where} {set_name} shift {b.fitq_ws_a8_accum_shift} (plain {b_plain.fitq_ws_a8_accum_shift})"
    assert torch.isfinite(got.float()).all(), f"{label}: not finite"
    assert b.fitq_ws_a8_accum_shift >= b_plain.fitq_ws_a8_accum_shift, label
    if where == "fc1_block":
        inter, top_k = launch.intermediate_size, launch.top_k
        row_bytes = (inter + inter // 16 + 15) & ~15
        act = buffers.activated.view(torch.uint8).reshape(-1)[: ROWS * top_k * row_bytes].reshape(ROWS * top_k, -1)
        routes = (ids == VICTIM).reshape(-1)
        assert int(routes.sum()) > 0
        assert not act[routes, 128:256].any(), f"{label}: INT8 activations of the tiny block are not 0"
        assert not act[routes, inter + 8: inter + 16].any(), f"{label}: the tiny block's scale is not 0"
    if where == "gate_block":
        # A tiny gate block under normal up rows: with the S10 gate the block's activations are of the order 1e-37,
        # where the INT8 quantiser's reciprocal (126.9995 / amax) is past FP32 (KERNEL-DESIGN.md section 3b). What
        # must hold: the block adds nothing visible, whatever the tiny value is.
        other, _ = tiny_layer(codes, fc1, fc2, where, value=2.0 ** -120)
        t.assert_same_bits(_run(other, cls, x, ids, w)[3], got, f"{label}: 2^-120 in place of 2^-126")
        return
    t.emulator_check(layer, launch, buffers, b, gate, up, down, x, ids, w, got, label, monkeypatch)
    if where.startswith("down") and where != "down_all":
        other, _ = tiny_layer(codes, fc1, fc2, where, value=2.0 ** -120)
        _, _, b_other, got_other = _run(other, cls, x, ids, w)
        assert b_other.fitq_ws_a8_accum_shift == b.fitq_ws_a8_accum_shift, label
        t.assert_same_bits(got_other, got, f"{label}: 2^-120 in place of 2^-126")
    if where in ("down_block", "down_expert"):
        # The layer without tiny rows, run with this layer's shift: every other token must have the same bits.
        away = ~(ids == VICTIM).any(dim=1)
        assert int(away.sum()) > 8
        launch_p, buffers_p = t.launch_for(cls, t.CAP, t.QWEN, out="bf16", **t.layer_kw(plain))
        same = replace(t.bind(plain, launch_p), fitq_ws_a8_accum_shift=b.fitq_ws_a8_accum_shift)
        t.assert_same_bits(got[away], t.run(x, w, ids, same, buffers_p)[away],
                           f"{label}: tokens that do not route expert {VICTIM}")
        CHECKS[f"{where}: tokens away from the tiny expert with the plain layer's bits"] += int(away.sum())
        CHECKS[f"{where}: cases where the tiny rows changed the shift"] += int(
            b.fitq_ws_a8_accum_shift != b_plain.fitq_ws_a8_accum_shift)
    if where == "down_all":
        assert b.fitq_ws_a8_accum_shift == 126, label
        assert float(got.float().abs().max()) < 1e-20, f"{label}: an all-tiny layer gave a visible output"


def _victim_block(buffers, launch, ids, rows):
    """INT8 activations and the scale bits of block 1 of every route of the victim expert, and the other blocks."""
    inter, top_k = launch.intermediate_size, launch.top_k
    row_bytes = (inter + inter // 16 + 15) & ~15
    act = buffers.activated.view(torch.uint8).reshape(-1)[: rows * top_k * row_bytes].reshape(rows * top_k, -1)
    act = act[(ids == VICTIM).reshape(-1)].clone()
    q8 = act[:, 128:256]
    sc = act[:, inter + 8: inter + 12].contiguous().view(torch.float32).reshape(-1)
    others = torch.cat([act[:, :128], act[:, 256:inter], act[:, inter: inter + 8], act[:, inter + 16: inter + 32]], 1)
    return q8, sc, others


def test_fc1_block_maximum_below_the_reciprocal_range(capsys):
    """Today's kernel with one gate block of an expert at a row scale of 2^-126 under normal up rows, the input scaled
    down in steps of 2 until the block's maximum before the INT8 quantiser (``amax``) passes through
    (2^-126, 3.7e-37]. There the quantiser multiplies by ``126.9995 / amax = inf``: a nonzero element becomes +-inf
    (low byte 0), an element that is exactly 0 becomes 0 * inf = NaN (low byte of the GPU's NaN).

    (With the test's normal input the maximum is far above the range: 2^-126 times the gate sum times the up value
    times the H128 sum is of the order 1e-33. The range needs a 2^-126 gate block and a small input together.)

    Asserted at every input scale: the output stays finite; nothing outside the block changes (the other blocks of
    the same routes, and every token that does not route the expert, have the bits of the layer whose block has a
    row scale of 0); every INT8 value of a block in the range is 0 or the NaN byte; and the whole output has the
    bits of the layer whose block is exactly 0. Counted and printed: how many routes had ``amax`` in the range (from
    the stored block scale) and what INT8 values they got.

    Measured on a Spark (S10 gate, job #40361): 305 route blocks in the range over three input scales, all of their
    39040 INT8 values 0, no output bit different. No element was exactly 0, so 0 * inf did not occur; by the
    arithmetic above it stores -1 beside a block scale of ``amax / (127 * sqrt(128))``, one step of a block whose
    own values are dropped. With the FP16 gate (SM120) the tiny gate values underflow to 0 before the quantiser."""
    codes, fc1, fc2 = t.make_layer("T5", "split")
    cls = ws8s_class_for([t.MARKERS[c] for c in codes])
    rows = 256
    x1, ids, w = t.inputs(t.QWEN[0], 1_537_350, rows=rows)
    zero, _ = tiny_layer(codes, fc1, fc2, "gate_block", value=0.0)
    layer, _ = tiny_layer(codes, fc1, fc2, "gate_block", value=TINY)
    away = ~(ids == VICTIM).any(dim=1)
    lines = []
    for step in range(0, 17):
        x = (x1.float() * 2.0 ** -step).to(x1.dtype)
        launch, buffers, b0, got0 = _run(zero, cls, x, ids, w)
        q0, sc0, others0 = _victim_block(buffers, launch, ids, rows)
        assert not q0.any() and not sc0.view(torch.int32).any(), "a block with a row scale of 0 is not 0"
        launch, buffers, b, got = _run(layer, cls, x, ids, w)
        q8, sc, others = _victim_block(buffers, launch, ids, rows)
        label = f"input x 2^-{step}"
        assert b.fitq_ws_a8_accum_shift == b0.fitq_ws_a8_accum_shift
        assert torch.isfinite(got.float()).all(), f"{label}: the output is not finite"
        assert torch.isfinite(sc).all(), f"{label}: a block scale is not finite"
        assert torch.equal(others, others0), f"{label}: other blocks of the expert's routes changed"
        t.assert_same_bits(got[away], got0[away], f"{label}: tokens that do not route expert {VICTIM}")
        amax = sc.double().abs() / A_SC_FACTOR
        crit = (amax > TINY * (1 + 1e-3)) & (amax <= RCP_INF_BELOW * (1 - 1e-3))
        below = (amax > 0) & (amax <= TINY * (1 - 1e-3))
        above = amax > RCP_INF_BELOW * (1 + 1e-3)
        qc = q8[crit]
        assert not ((qc != 0) & (qc != 0xFF)).any(), f"{label}: an INT8 value in the range is neither 0 nor the NaN byte"
        t.assert_same_bits(got, got0, f"{label}: the layer whose block is exactly 0")
        diff = got.view(torch.int16) != got0.view(torch.int16)
        worst = float((got.float() - got0.float()).abs().max())
        lines.append(
            f"{label}: amax {float(amax.min()):.2e}..{float(amax.max()):.2e}; routes with amax 0: "
            f"{int((amax == 0).sum())}, up to 2^-126: {int(below.sum())}, in the range: {int(crit.sum())}, above: "
            f"{int(above.sum())}; INT8 of the routes in the range: {int((qc == 0).sum())} zero, "
            f"{int((qc == 0xFF).sum())} minus one, {int(((qc != 0) & (qc != 0xFF)).sum())} other; nonzero INT8 at or "
            f"below 2^-126: {int((q8[below | (amax == 0)] != 0).sum())}; outputs that differ from the block-is-0 "
            f"layer: {int(diff.sum())} of {diff.numel()} (largest difference {worst:.3e}, largest output "
            f"{float(got0.float().abs().max()):.3e})")
        CHECKS["fc1 quantiser: routes with a block maximum in (2^-126, 3.7e-37]"] += int(crit.sum())
        CHECKS["fc1 quantiser: INT8 values of minus one from 0 * inf"] += int((qc == 0xFF).sum())
        CHECKS["fc1 quantiser: INT8 values that are neither 0 nor minus one in the range"] += int(
            ((qc != 0) & (qc != 0xFF)).sum())
        CHECKS["fc1 quantiser: output values that differ from the block-is-0 layer"] += int(diff.sum())
        if getattr(launch.kernel, "ws_fp16_gate", False):
            CHECKS["fc1 quantiser: FP16 gate (the tiny gate block underflows before the quantiser)"] += 1
    with capsys.disabled():
        print("\n#1537 FC1 quantiser, " + str(int((ids == VICTIM).sum())) + f" routes of expert {VICTIM}:")
        for line in lines:
            print("  " + line)


def test_zz_every_check_ran(capsys):
    """Prints the counters. With the whole file run, a comparison that never ran fails here."""
    with capsys.disabled():
        print("\n#1537 tiny row scales, checks of this run:")
        for name, count in sorted(CHECKS.items()):
            print(f"  {count:8d}  {name}")
    if not CHECKS:
        pytest.skip("no other test of this file ran in this session")
    need = [f"{where}: tokens away from the tiny expert with the plain layer's bits"
            for where in ("down_block", "down_expert")]
    if not CHECKS["fc1 quantiser: FP16 gate (the tiny gate block underflows before the quantiser)"]:
        need.append("fc1 quantiser: routes with a block maximum in (2^-126, 3.7e-37]")
    missing = [name for name in need if not CHECKS[name]]
    assert not missing, f"checks that never ran: {missing}"
