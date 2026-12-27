"""WS INT8 prefill slots on an ungated layer (relu2: gate row -1, gate counts 0, per-expert SUH), on the GPU.

The reference is a dense FP64 calculation from the reference decoder's weights (``tests/_reference``), with no stored
outputs and no other kernel. INT8 activations are a quantization, so the output is compared by direction and
relative error; the properties that do not depend on the quantization (a row alone, the class binary, replay) are
compared bitwise."""
from __future__ import annotations

import pytest
import torch

from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8 import WS8S_CLASS_ORDER, ws8s_class_for
from tests._reference import hadamard_rotation as hadamard_ref
from tests.moe import test_fitq2_slots_ws_a8 as t
from tests.moe.test_mul1_routed_experts import _sm12x_available
from tests.moe.test_nemochonk_ungated_fitq import _ungated_activation_torch

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

SETS = ["P:fq2+fq3", "P:fq1p5+fq2", "P:fq4+fq5", "T5", "T6"]


def dense_f64_ungated(x, ids, w, up, down):
    """``sum_r w_r * H(H(relu2(H(H(x * suh) W_up) * svh_up) * suh_down) W_down) * svh_down`` per token, in FP64 with
    dense Hadamard matrices; the activation rounds through BF16 as the kernels do."""
    out = torch.zeros_like(x, dtype=torch.float64)

    def weights(p):
        return p.fragments.to(x.device).double() * p.scale.double()[None, :]

    for e in range(len(up)):
        token, slot = (ids == e).nonzero(as_tuple=True)
        if not len(token):
            continue
        pre = hadamard_ref.rotate(hadamard_ref.rotate(x[token], up[e].suh) @ weights(up[e]), None)
        act = _ungated_activation_torch((pre * up[e].svh.double()[None, :]).float(), activation="relu2",
                                        swiglu_limit=None).double()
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
    assert cos > 0.999 and rel_l2 < 2.5e-2, f"{label}: cos={cos:.6f}, rel_l2={rel_l2:.5f}"


@pytest.mark.parametrize("set_name", SETS)
def test_ws8s_ungated_dense_reference(set_name):
    codes, fc1, fc2 = t.make_layer(set_name, "split")
    own = ws8s_class_for([t.MARKERS[c] for c in codes])
    layer, (gate, up, down) = t.build_layer(t.QWEN, codes, fc1, fc2, gated=False, bcast=False, shared=False)
    assert gate is None and all(c[0] == 0 for c in layer.counts)
    x, ids, w = t.inputs(t.QWEN[0], 1_477_750)
    want = dense_f64_ungated(x, ids, w, up, down)
    first = None
    for cls in WS8S_CLASS_ORDER[WS8S_CLASS_ORDER.index(own):]:
        label = f"ungated {set_name} class {cls}"
        launch, buffers = t.launch_for(cls, t.CAP, t.QWEN, **t.layer_kw(layer))
        b = t.bind(layer, launch)
        got = t.run(x, w, ids, b, buffers)
        assert_close_to_dense(got, want, label)
        if first is None:
            first = got
            for r, one in t.single_rows(x, ids, w, b, buffers, range(0, t.CAP, 37)).items():
                t.assert_same_bits(one, got[r:r + 1], f"{label} row {r} alone")
            for rows in (1, 17, t.CAP // 2 + 2):
                assert_close_to_dense(t.run(x[:rows].contiguous(), w[:rows].contiguous(), ids[:rows].contiguous(),
                                            b, buffers), want[:rows], f"{label} rows={rows}")
            t.replay_rows(x, ids, w, b, buffers, got, label, (17, t.CAP // 2 + 2, t.CAP))
        t.assert_same_bits(got, first, f"{label} vs class {own}")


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
