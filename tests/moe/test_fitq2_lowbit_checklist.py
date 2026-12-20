"""Duel-kernel ready checklist for the paired low-bit routed kernels (#1052): engine row counts and stress.

Run by the checklist jobs (plain, and under compute-sanitizer synccheck / memcheck), not by the default suite:
- prefill at the engine's row counts (2048, 2752, 4096) on the real exporter geometries (Qwen4-35B-A3B H2048/I512,
  GLM-5.3-Flash H4096/I2048): A16 bitwise against the oracle, INT8 within C6's bounds of the A16 result;
- repeated launches (``B12X_LOWBIT_STRESS`` times, default 2000) with a second stream running another expert layer
  on the same card, every output compared bit for bit with the first, for decode A16, decode INT8 and both prefills.
Pairs: fq0p5+fq2 (V=16 split), fq0p75+fq3 (xchg, fine-bit high code), fq1p5+fq4 (fq4 high side).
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
