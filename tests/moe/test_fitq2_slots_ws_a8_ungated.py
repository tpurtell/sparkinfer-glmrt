"""WS INT8 prefill slots on ungated layers (gate row -1, gate counts 0), on the GPU: NemoChonk's ``clamped_relu2`` at
its Nano geometry and plain ``relu2``.

The reference is a dense FP64 calculation from the reference decoder's weights (``tests/_reference``), with no stored
outputs and no other kernel. INT8 activations are a quantization, so the output is compared by direction and
relative error; the properties that do not depend on the quantization (a row alone, the class binary, replay) are
compared bitwise."""
from __future__ import annotations

import pytest
import torch

from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8 import WS8S_CLASS_ORDER, ws8s_class_for
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8_host import (
    compile_fitq2_slots_ws_a8,
    make_fitq2_slots_ws_a8_buffers,
)
from tests._reference import hadamard_rotation as hadamard_ref
from tests.moe import test_fitq2_slots_ws_a8 as t
from tests.moe.test_mul1_routed_experts import _sm12x_available
from tests.moe.test_nemochonk_ungated_fitq import _ungated_activation_torch

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

SETS = ["P:fq2+fq3", "P:fq1p5+fq2", "P:fq4+fq5", "T5", "T6"]
NANO = (768, 2048)          # NemoChonk Nano: hidden, expert width (RTX TP2, Spark TP1)
FLASH = (1536, 3584)        # NemoChonk Flash (RTX TP2, Spark TP1)
NANO_CODES = ("fq2p5", "fq3p5")
# Twice the worst row measured on 8dc676d7 over all cases: 0.01500 on RTX (jobs #40056, #40065), 0.01505 on a Spark
# (#40057).
ROW_REL_L2_LIMIT = 3.0e-2


def dense_f64_ungated(x, ids, w, up, down, *, activation="relu2", limit=None, broadcast=False):
    """``sum_r w_r * H(H(act(H(H(x * suh) W_up) * svh_up) * suh_down) W_down) * svh_down`` per token, in FP64 with
    dense Hadamard matrices; the activation rounds through BF16 as the kernels do. ``broadcast``: expert 0's input
    signs for every expert."""
    out = torch.zeros_like(x, dtype=torch.float64)

    def weights(p):
        return p.fragments.to(x.device).double() * p.scale.double()[None, :]

    for e in range(len(up)):
        token, slot = (ids == e).nonzero(as_tuple=True)
        if not len(token):
            continue
        suh = up[0].suh if broadcast else up[e].suh
        pre = hadamard_ref.rotate(hadamard_ref.rotate(x[token], suh) @ weights(up[e]), None)
        act = _ungated_activation_torch((pre * up[e].svh.double()[None, :]).float(), activation=activation,
                                        swiglu_limit=limit).double()
        y = hadamard_ref.rotate(hadamard_ref.rotate(act, down[e].suh) @ weights(down[e]), None)
        out.index_add_(0, token, y * down[e].svh.double()[None, :] * w[token, slot].double()[:, None])
    return out


def assert_close_to_dense(got, want, label):
    assert torch.isfinite(got).all(), f"{label}: non-finite output"
    got = got.double()
    norm = float(want.norm())
    assert norm > 0.0 and float(got.norm()) > 0.0, f"{label}: zero output or reference"
    rel_l2 = float((got - want).norm()) / norm
    cos = float(torch.nn.functional.cosine_similarity(got.reshape(1, -1), want.reshape(1, -1)))
    # Per row too: one bad token must not hide in the batch. Rows are compared where the reference is not tiny.
    rows_want = want.reshape(want.shape[0], -1).norm(dim=1)
    rows_err = (got - want).reshape(want.shape[0], -1).norm(dim=1)
    live = rows_want > 1e-3 * rows_want.max()
    row_rel = float((rows_err[live] / rows_want[live]).max()) if bool(live.any()) else 0.0
    print(f"{label}: cos={cos:.6f} rel_l2={rel_l2:.5f} worst_row_rel_l2={row_rel:.5f} rows={int(live.sum())}")
    assert cos > 0.999 and rel_l2 < 2.5e-2, f"{label}: cos={cos:.6f}, rel_l2={rel_l2:.5f}"
    assert row_rel < ROW_REL_L2_LIMIT, f"{label}: worst row rel_l2={row_rel:.5f}"


def check_layer(layer, up, down, x, ids, w, classes, launch_for, label, **dense):
    """Every class binary against the dense reference; on the first also single rows, shorter batches and replay;
    the others give the first one's bits."""
    want = dense_f64_ungated(x, ids, w, up, down, **dense)
    first = None
    for cls in classes:
        launch, buffers = launch_for(cls)
        b = t.bind(layer, launch)
        got = t.run(x, w, ids, b, buffers)
        assert_close_to_dense(got, want, f"{label} class {cls}")
        if first is None:
            first = got
            for r, one in t.single_rows(x, ids, w, b, buffers, range(0, t.CAP, 37)).items():
                t.assert_same_bits(one, got[r:r + 1], f"{label} class {cls} row {r} alone")
            for rows in (1, 17, t.CAP // 2 + 2):
                short = t.run(x[:rows].contiguous(), w[:rows].contiguous(), ids[:rows].contiguous(), b, buffers)
                assert_close_to_dense(short, want[:rows], f"{label} class {cls} rows={rows}")
            t.replay_rows(x, ids, w, b, buffers, got, f"{label} class {cls}", (17, t.CAP // 2 + 2, t.CAP))
        t.assert_same_bits(got, first, f"{label} class {cls} vs class {classes[0]}")


@pytest.mark.parametrize(("shape", "broadcast", "clamp"),
                         [(NANO, True, 16.0), (FLASH, True, 16.0), (NANO, False, 16.0), (NANO, True, 2.0)],
                         ids=["nano_one_suh_row", "flash_one_suh_row", "nano_suh_per_expert", "nano_clamp_2"])
def test_ws8s_nemochonk_clamped_relu2_dense_reference(shape, broadcast, clamp):
    """NemoChonk's geometries and codes with ``clamped_relu2`` at 16, on class X; Nano with one SUH row also on the
    codes' own class, and once with a clamp of 2 that must change the reference."""
    fc1 = tuple(e % 2 for e in range(t.EXPERTS))
    fc2 = tuple((e // 2) % 2 for e in range(t.EXPERTS))
    layer, (gate, up, down) = t.build_layer(shape, NANO_CODES, fc1, fc2, gated=False, bcast=broadcast, shared=False)
    assert gate is None and all(c[0] == 0 for c in layer.counts)
    x, ids, w = t.inputs(shape[0], 1_477_700)
    device = x.device
    opt = dict(t.ws_options(shape, t.CAP, gated=False, bcast=broadcast, shared=False), activation=CLAMPED_RELU2,
               swiglu_limit=clamp)

    def launch_for(cls):
        launch = compile_fitq2_slots_ws_a8(slot_class=cls, **opt)
        assert launch.slot_class == cls and launch.path == "a8_prefill" and launch.activation == CLAMPED_RELU2
        return launch, make_fitq2_slots_ws_a8_buffers(launch, device=device, sms=opt["sms"])

    own = ws8s_class_for(layer.codes)
    dense = dict(activation=CLAMPED_RELU2, broadcast=broadcast)
    if clamp != 16.0:
        assert not torch.equal(dense_f64_ungated(x, ids, w, up, down, limit=clamp, **dense),
                               dense_f64_ungated(x, ids, w, up, down, limit=16.0, **dense)), "the clamp does not bite"
    check_layer(layer, up, down, x, ids, w, ("X", own) if broadcast and shape == NANO and clamp == 16.0 else ("X",),
                launch_for, f"nemochonk {shape[0]}x{shape[1]} clamped_relu2 at {clamp:g} broadcast={broadcast}",
                limit=clamp, **dense)


@pytest.mark.parametrize("set_name", SETS)
def test_ws8s_ungated_relu2_dense_reference(set_name):
    codes, fc1, fc2 = t.make_layer(set_name, "split")
    layer, (gate, up, down) = t.build_layer(t.QWEN, codes, fc1, fc2, gated=False, bcast=False, shared=False)
    assert gate is None and all(c[0] == 0 for c in layer.counts)
    x, ids, w = t.inputs(t.QWEN[0], 1_477_750)
    own = ws8s_class_for(layer.codes)
    check_layer(layer, up, down, x, ids, w, WS8S_CLASS_ORDER[WS8S_CLASS_ORDER.index(own):],
                lambda cls: t.launch_for(cls, t.CAP, t.QWEN, **t.layer_kw(layer)), f"ungated {set_name}")


def test_ws8s_ungated_skips_routes_outside_the_group():
    """Routes below 0 and at or above the expert count add nothing; a row without a local route is zero."""
    codes, fc1, fc2 = t.make_layer("P:fq2+fq3", "split")
    layer, (_, up, down) = t.build_layer(t.QWEN, codes, fc1, fc2, gated=False, bcast=False, shared=False)
    launch, buffers = t.launch_for(ws8s_class_for(layer.codes), t.CAP, t.QWEN, **t.layer_kw(layer))
    b = t.bind(layer, launch)
    x, ids, w = t.inputs(t.QWEN[0], 1_477_760)
    routes, local_w = t.group_routes(ids, w)
    got = t.run(x, w, routes, b, buffers)
    local = (routes >= 0) & (routes < t.EXPERTS)
    want = dense_f64_ungated(x, torch.where(local, routes, torch.full_like(routes, -1)), local_w, up, down)
    assert not bool(got[1].float().abs().any())
    keep = local.any(dim=1)
    assert_close_to_dense(got[keep], want[keep], "ungated foreign routes")
