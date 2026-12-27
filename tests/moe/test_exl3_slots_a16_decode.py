"""EXL3 on the generic four-slot A16 driver (#1479)."""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16 import fitq2_slots as slots
from b12x.moe._shared.kernels.w4a16.fitq2_slots_a16_decode import a16g_class_menu
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    compile_mixed_trellis,
    warmup_mixed_trellis_route_pack,
)
from b12x.moe._shared.trellis_codebooks import MCG_MULTIPLIER, MUL1_MULTIPLIER, trellis_tile_u32
from tests.moe import test_mul1_routed_experts as ref
from tests.moe.test_fitq2_slots_cpu import _cpu_tier, _fake_launch, _rows


@pytest.mark.parametrize(("codebook", "sentinel", "menu", "words"), [
    ("mcg", MCG_MULTIPLIER, (2, 3, 4, 5, 6), (16, 24, 32, 40, 48)),
    ("mul1", MUL1_MULTIPLIER, (2, 25, 3, 4, 5, 6), (16, 20, 24, 32, 40, 48)),
])
def test_every_subset_uses_one_full_menu(codebook, sentinel, menu, words):
    assert a16g_class_menu(codebook) == menu
    assert tuple(map(trellis_tile_u32, menu)) == words
    for n in range(1, 5):
        for codes in combinations(menu, n):
            assert slots.a16s_plan(codes, trellis_codebook=sentinel) == ("generic", codebook)
    with pytest.raises(ValueError, match="generic"):
        slots.a16s_plan((4,), trellis_codebook=codebook, slot_kernel="c6")
    with pytest.raises(ValueError, match="generic"):
        slots.a16s_plan((4,), trellis_codebook=codebook, slot_class="H")


@pytest.mark.parametrize(("codebook", "codes"), [
    ("mcg", (25,)), ("mul1", (2.5,)), ("mul1", (10325,)), ("mul1", (2, 2)),
    ("mcg", (2, 3, 4, 5, 6)), ("mul1", ()), ("sqg_fp16", (5,)),
])
def test_refuse_foreign_or_invalid_codes(codebook, codes):
    with pytest.raises(ValueError):
        slots.a16s_plan(codes, trellis_codebook=codebook)


def test_bind_exl3_scalar_scales_and_independent_projection_counts():
    # No gate in slot 1, no down in slot 0. Slot 1's last up expert uses scalar 2.
    codes = (25, 4)
    gate, up, down = (0, 0, 0, 0), (1, 0, 1, 1), (1, 1, 1, 1)
    counts = tuple((gate.count(s), up.count(s), down.count(s)) for s in range(2))
    rows = _rows(2, gate, down)
    rows[1] = _rows(2, up, down)[1]
    launch = replace(_fake_launch(E=4), trellis_codebook="mul1", slot_class="mul1", fitq_code_menu=0,
                     fitq2_routed_layout=None, code_menu=a16g_class_menu("mul1"), path="a16_decode",
                     activations="a16", slot_kernel="generic", fitq_a8_decode=False)
    tiers = []
    for code, (g, u, d) in zip(codes, counts, strict=True):
        tier = _cpu_tier(code, max(g, u), d)
        tier.trellis_codebook = MUL1_MULTIPLIER
        tier.trellis_bits = code
        tier.w13 = tier.w13[:(g + u) * 8 * 8 * trellis_tile_u32(code)]
        tier.w13_global_scale = tier.w13_global_scale[:max(g, u)]
        tier.w2_global_scale = torch.ones(max(1, d))
        tiers.append(tier)
    h = torch.ones((4, 128), dtype=torch.float16)
    rot = MixedTrellisRotations(intermediate=h.repeat(1, 3), gate_suh=h, up_suh=h, down_svh=h)

    def bind(**kw):
        return slots.bind_mixed_trellis_slots(tiers, codes, torch.arange(4, dtype=torch.int32),
                                              torch.tensor(rows, dtype=torch.int32).flatten(), rot, launch,
                                              counts=counts, **kw)

    binding = bind()
    assert binding.codes == (25, 4, 0, 0)
    assert binding.tiers[1] is tiers[1]
    with pytest.raises(ValueError, match="fitq_units"):
        bind(fitq_units=(1., 1.))
    tiers[1].trellis_codebook = "fitq"
    with pytest.raises(ValueError, match="expected 'mul1'"):
        bind()
    tiers[1].trellis_codebook = "mul1"
    tiers[1].w13_global_scale = tiers[1].w13_global_scale[:2]
    with pytest.raises(ValueError, match="w13_global_scale"):
        bind()


@pytest.mark.skipif(not ref._sm12x_available(), reason="requires SM120 or SM121")
@pytest.mark.parametrize("codebook", ["mul1", "mcg"])
def test_exl3_slots_bitwise_and_graph_replay(codebook):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    cap, experts, top_k, hidden, inter = 8, 8, 4, 256, 256
    tiles = (64, 128, 64, 128)
    args = dict(size_m=cap, hidden_size=hidden, intermediate_size=inter, top_k=top_k,
                route_num_experts=experts, max_m_blocks=(max_packed_route_slots(cap * top_k, 8, experts) + 7) // 8,
                sms=sms, max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tiles,
                trellis_codebook=codebook, full_rotation_output_dtype="bf16")
    launch = compile_mixed_trellis(**args, tier_bits=(4,))
    assert launch.fitq2_routed_layout is None and launch.fitq_code_menu == 0
    assert launch.kernel.menu == a16g_class_menu(codebook)
    buffers = slots.make_slot_buffers(launch, device=device, sms=sms)
    x = (torch.randn((cap, hidden), generator=torch.Generator().manual_seed(1479)) * 0.05).to(device, torch.bfloat16)
    ids, weights = ref._make_balanced_routes(cap, top_k, experts, seed=1479, device=device)
    assert ids.unique().numel() == experts
    for codes in ((6, 2, 4, 5), (25, 3) if codebook == "mul1" else (3,)):
        assert compile_mixed_trellis(**args, tier_bits=codes).compiled is launch.compiled
        n = experts // len(codes)
        gate = tuple(range(len(codes))) * n
        tiers, mapping, desc, rot, *oracle = ref._build_projection_tiered_fixture(
            hidden=hidden, intermediate=inter, tier_bits=codes, gate_tiers=gate, up_tiers=gate[1:] + gate[:1],
            down_tiers=gate[::-1], codebook=codebook, seed_base=14790, tile_config=tiles,
            activation="silu", device=device)
        binding = slots.bind_mixed_trellis_slots(tiers, codes, mapping, desc, rot, launch,
                                                 counts=[(n, n, n)] * len(codes))
        warmup_mixed_trellis_route_pack(launch, buffers, expert_map=mapping)
        want = ref.reference_exl3_routed_moe_bitwise(x, ids, weights, *oracle, output_dtype=torch.bfloat16)
        got = slots.run_bound_mixed_trellis_slots(x, weights, ids, binding, buffers)
        ref.assert_bitwise_equal(got, want, f"{codebook} {codes}")
        with kernel_resolution_guard("EXL3 slot decode"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                slots.run_bound_mixed_trellis_slots(x, weights, ids, binding, buffers)
            buffers.output.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            ref.assert_bitwise_equal(buffers.output, want, f"{codebook} {codes} replay")
            buffers.output.fill_(float("nan"))
            short = slots.run_bound_mixed_trellis_slots(x[:1], weights[:1], ids[:1], binding, buffers)
            ref.assert_bitwise_equal(short, want[:1], f"{codebook} {codes} row 0")
            assert torch.isnan(buffers.output[1:]).all()
