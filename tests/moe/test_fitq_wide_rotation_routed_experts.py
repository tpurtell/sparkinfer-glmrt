"""Routed experts whose gate / up inputs rotate in blocks wider than 128.

One ``trellis_input_mix`` launch per layer applies the signs and the cross-block factor; the unchanged routed kernels
then rotate its BF16 rows with H128 and signs of one. Two oracles: the bitwise one of ``test_fitq_routed_experts`` on
the mixed rows, and a dense F64 forward of the whole layer from the unmixed inputs (``tests._reference.wide_rotation``)
that knows nothing of the split into two steps.
"""
from __future__ import annotations

from dataclasses import replace
import json

import pytest
import torch

from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    bind_mixed_trellis, compile_mixed_trellis, make_mixed_trellis_buffers, run_bound_mixed_trellis)
from tests._reference import fitq_trellis as ref
from tests._reference import wide_rotation as wide
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

PAIRS = [(4, 6), (2, 3), (1022, 1023), (1032, 1033)]
IDS = ["t4+t6", "t2+t3", "q2k2+q2k3", "q3k2+q3k3"]
EXPERTS, TOP_K = 4, 2
# The routed cells of Qwen4-35B-A3B (hidden 2048, intermediate 512): decode, then warp-specialized prefill.
CASES = [
    (1, 8, None, (2048, 512, (64, 256, 64, 256))),
    (8, 8, None, (2048, 512, (64, 256, 64, 256))),
    (16, 8, None, (2048, 512, (128, 128, 128, 128))),
    (64, 8, None, (2048, 512, (64, 256, 64, 256))),
    (256, 32, "a16", (2048, 512, (64, 256, 64, 256))),
    (1024, 64, "a16", (2048, 512, (64, 256, 64, 256))),
    (4096, 64, "a16", (2048, 512, (64, 256, 64, 256))),
    (256, 64, "a8", (2048, 512, (64, 256, 64, 256))),
    (1024, 64, "a8", (2048, 512, (64, 256, 64, 256))),
    (4096, 64, "a8", (2048, 512, (64, 256, 64, 256))),
    (512, 64, "a8_shared", (2048, 512, (64, 256, 64, 256))),
]


@pytest.fixture(autouse=True)
def _codes_json(monkeypatch, tmp_path):
    path = tmp_path / "codes.json"
    path.write_text(json.dumps(ref.q_codes_json()))
    monkeypatch.setenv("B12X_FITQ_CODES_JSON", str(path))


def _weight(projection):
    """F64 weight of the rotated space, row scales applied."""
    fragments = projection.fragments.double()
    if projection.zero_point is not None:
        fragments = fragments + projection.zero_point
    return fragments * projection.scale.double()[None, :]


def _dense_layer(x, ids, weights, gate, up, down, suh, rotation):
    """F64 layer output: ``sum_s w_s * down(silu(gate(x)) * up(x))`` with every rotation a dense product."""
    out = torch.zeros_like(x, dtype=torch.float64)
    rotated = wide.rotate(x, suh, rotation)
    for e in range(EXPERTS):
        token, slot = (ids == e).nonzero(as_tuple=True)
        if not len(token):
            continue
        g, u = (wide.rotate(rotated[token] @ _weight(p[e]), None, 128) * p[e].svh.double() for p in (gate, up))
        hidden = wide.rotate(torch.nn.functional.silu(g) * u, down[e].suh, 128)
        y = wide.rotate(hidden @ _weight(down[e]), None, 128) * down[e].svh.double()
        out.index_add_(0, token, y * weights[token, slot].double()[:, None])
    return out


@pytest.mark.parametrize("bits", PAIRS, ids=IDS)
@pytest.mark.parametrize(("capacity", "block_m", "prefill", "shape"), CASES,
                         ids=[f"m{c[0]}-{c[2] or 'decode'}-k{c[3][2][0]}" for c in CASES])
def test_mixed_rows_through_routed_kernels(capacity, block_m, prefill, shape, bits):
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_mix_aot

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms, hidden, intermediate, tile = int(props.multi_processor_count), *shape
    tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
        hidden, intermediate, tile, "silu", device, seed=843_000 + capacity + bits[0], bits=bits)
    layer_suh = rotations.gate_suh[0].clone()
    ones = torch.ones_like(rotations.gate_suh)
    rotations = replace(rotations, gate_suh=ones, up_suh=ones)
    options = {}
    if prefill is not None:
        options = dict(warp_specialized=True, ws_dynamic_tiles=True)
        if prefill != "a16":
            options["activations"] = "a8"
        if prefill == "a8_shared":
            options.update(broadcast_suh=True, ws_shared_fc1_rotation=True)
    bound_rotations = rotations
    if prefill == "a8_shared":
        bound_rotations = replace(rotations, gate_suh=ones[:1].contiguous(), up_suh=ones[:1].contiguous())
    slots = max_packed_route_slots(capacity * TOP_K, block_m, EXPERTS)
    launch = compile_mixed_trellis(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate, tier0_num_experts=counts[0][0],
        tier1_num_experts=counts[1][0], route_num_experts=EXPERTS, top_k=TOP_K,
        max_m_blocks=(slots + block_m - 1) // block_m, sms=sms,
        max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile, tier0_bits=bits[0],
        tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=block_m, rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16", direct_topk_routes=False, **options)
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, bound_rotations, launch,
                                 gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]))
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)
    premix = compile_trellis_input_mix_aot(features=hidden, rotation=hidden, max_rows=4096)

    rng = torch.Generator(device="cpu").manual_seed(843 + capacity)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(EXPERTS, generator=rng)[:TOP_K] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((capacity, TOP_K), generator=rng), dim=-1).to(device)
    mixed, first = torch.empty_like(x), None

    def run(rows):
        premix.launch(x, layer_suh, mixed, scalars=(rows, sms * 4))
        return run_bound_mixed_trellis(mixed[:rows], weights[:rows], ids[:rows], binding, buffers)

    exact = prefill in (None, "a16")
    for rows in sorted({1, min(3, capacity), capacity // 2 + 1, capacity}):
        buffers.output.fill_(float("nan"))
        got = run(rows).clone()
        dense = _dense_layer(x[:rows], ids[:rows], weights[:rows], gate, up, down, layer_suh, hidden)
        assert torch.isfinite(got).all()
        error = float((got.double() - dense).norm() / dense.norm())
        # BF16 input and output and FP16 intermediates; INT8 adds its activation rounding (bound of the A8 tests).
        assert error < (8e-3 if exact else 2.5e-2), (rows, error)
        if exact:
            expected = base.reference_fitq_routed_moe(
                wide.mix(x[:rows], layer_suh, hidden).float().bfloat16(), ids[:rows], weights[:rows], gate, up, down,
                rotations, activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=tile[0])
            # The oracle rounds the F64 mix; the kernel rounds its F32 mix. Compare where they agree on every input.
            same = (mixed[:rows] == wide.mix(x[:rows], layer_suh, hidden).float().bfloat16()).all(-1)
            assert same.double().mean() > 0.5, float(same.double().mean())
            assert_bitwise_equal(got[same], expected[same], f"wide {bits} m{capacity} rows{rows}")
            first = got[0].clone() if first is None else first
            assert torch.equal(got[0], first), f"rows{rows}: row 0 depends on the row count"
    want = got.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(capacity)
    buffers.output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(buffers.output[:capacity], want)
