"""#1537: row scales of 2^-126 (FORMAT-3b: the row scale of an all-zero row) in today's WS INT8 prefill, on the GPU.

The prefill certifies one fixed-point FC2 shift per layer from the down row scales. With tiny rows placed singly in
every H128 block, as a whole block, as a whole expert and in every expert (and, for FC1, singly and as a whole
128-neuron block of gate and up), the kernel must still meet the emulator standard of ``test_fitq2_slots_ws_a8``
(FC2 bitwise from the GPU's own INT8 activations), stay finite, and leave everything around the tiny rows alone:

- tiny down rows contribute exactly nothing: 2^-120 in their place gives the same output bits;
- tokens that do not route the tiny expert have the bits of the layer without tiny rows (same shift);
- a 128-neuron FC1 block of tiny rows gives INT8 activations and a block scale of exactly 0.
The CPU side (bound, shift, the arithmetic) is ``test_fitq2_slots_ws_a8_tiny_scale_cpu``.
"""
from __future__ import annotations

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
    if where in ("down_block", "down_expert") and b.fitq_ws_a8_accum_shift == b_plain.fitq_ws_a8_accum_shift:
        away = ~(ids == VICTIM).any(dim=1)
        assert int(away.sum()) > 8
        t.assert_same_bits(got[away], got_plain[away], f"{label}: tokens that do not route expert {VICTIM}")
    if where == "down_all":
        assert b.fitq_ws_a8_accum_shift == 126, label
        assert float(got.float().abs().max()) < 1e-20, f"{label}: an all-tiny layer gave a visible output"
