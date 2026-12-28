"""EXL3 on the four-slot A16 and INT8 decode drivers."""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16 import fitq2_slots as slots, fitq2_slots_a8_decode as a8s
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
        slots.a16s_plan((4,), trellis_codebook=codebook, slot_class="X")


@pytest.mark.parametrize(("codebook", "codes"), [
    ("mcg", (25,)), ("mul1", (2.5,)), ("mul1", (10325,)), ("mul1", (2, 2)),
    ("mcg", (2, 3, 4, 5, 6)), ("mul1", ()), ("sqg_fp16", (5,)),
])
def test_refuse_foreign_or_invalid_codes(codebook, codes):
    with pytest.raises(ValueError):
        slots.a16s_plan(codes, trellis_codebook=codebook)


def test_exl3_slot_validation_normalizes_codebook_and_requires_integer_codes():
    args = dict(counts=[(1, 1, 1)], descriptor_rows=[[0], [0], [0]], menu=a16g_class_menu("mul1"),
                gated=True, descriptor_bits=9, experts=1)
    for codebook in (MUL1_MULTIPLIER, " MUL1 "):
        slots.validate_slot_layer([25], **args, path="a16_decode", trellis_codebook=codebook)
        slots.validate_slot_layer([25], **args, path="a8_decode", trellis_codebook=codebook)
    with pytest.raises(ValueError, match="a8_decode has no menu for 'mcg'"):
        slots.validate_slot_layer([4], **args, path="a8_decode", trellis_codebook="mcg")
    with pytest.raises(ValueError, match="integer slot code"):
        slots.validate_slot_layer([0.5], **args, path="a16_decode", trellis_codebook="mul1")
    with pytest.raises(ValueError, match="absent code 0"):
        slots.validate_slot_layer([0], **args, path="a16_decode", trellis_codebook="mul1")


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
    tiers[0].trellis_bits = 2
    with pytest.raises(ValueError, match="slot 0 width 2 disagrees with code 25"):
        bind()
    tiers[0].trellis_bits = 25
    dummy_w2, dummy_scale = tiers[0].w2, tiers[0].w2_global_scale
    tiers[0].w2, tiers[0].w2_global_scale = dummy_w2.repeat(2), dummy_scale.repeat(2)
    with pytest.raises(ValueError, match="slot 0 W2 holds 2 down experts, counts say 0"):
        bind()
    tiers[0].w2, tiers[0].w2_global_scale = dummy_w2, dummy_scale
    tiers[1].trellis_codebook = "fitq"
    with pytest.raises(ValueError, match="expected 'mul1'"):
        bind()
    tiers[1].trellis_codebook = "mul1"
    tiers[1].w13_global_scale = tiers[1].w13_global_scale[:2]
    with pytest.raises(ValueError, match="w13_global_scale"):
        bind()


def _split_projections(experts, **kwargs):
    # The reference generator prepares balanced gate/up pairs. Give it a complementary second half, then
    # keep only the first E experts and their exact planes. Slot 0 owns gate, slot 1 owns up and down.
    gate = (0,) * experts + (1,) * experts
    (g, u), mapping, desc, _, *oracle = ref._build_projection_tiered_fixture(
        **kwargs, gate_tiers=gate, up_tiers=gate[::-1], down_tiers=gate[::-1])
    oracle = tuple(t[:experts] for t in oracle)
    _, _, _, gate_suh, up_suh, inter, down_svh = oracle
    rot = MixedTrellisRotations(intermediate=inter, gate_suh=gate_suh, up_suh=up_suh, down_svh=down_svh)
    desc = desc.view(3, 2 * experts)[:, :experts].contiguous().flatten()
    local = torch.arange(experts, device=mapping.device, dtype=torch.float32)
    scales = (0.5 + local / 32, 0.75 + local / 32, 1.125 + local / 32)
    tiers = (
        replace(g, w13=g.w13.chunk(2)[0].clone(), w13_global_scale=scales[0],
                w2=g.w2.view(experts, -1)[0].clone(), w2_global_scale=scales[2].new_full((1,), float("nan"))),
        replace(u, w13=u.w13.chunk(2)[1].clone(), w13_global_scale=scales[1], w2_global_scale=scales[2]),
    )
    counts = ((experts, 0, 0), (0, experts, experts))
    return tiers, mapping[:experts], desc, rot, oracle, counts, scales


def _poison(buffers):
    # Poison both route metadata and floating-point scratch. Keep the cooperative barrier/lock state intact.
    for name in slots.SLOT_BUFFER_FIELDS:
        if name != "workspace":
            getattr(buffers, name).view(torch.uint8).fill_(0xFF)
    buffers.output.fill_(float("nan"))


@pytest.mark.parametrize("sm121", [False, True])
@pytest.mark.parametrize("inter", [2304, 1152, 768, 512])
def test_mul1_int8_routes(sm121, inter):
    assert a8s.a8s_class_menu("mul1") == (2, 25, 3, 4, 5, 6)
    routes = {a8s.a8s_routes(5120, inter, "mul1", max_rows=m, sm121=sm121) for m in range(1, 65)}
    assert len(routes) == 1
    ((_, fc1, fc2),) = routes.pop()
    for first, k, n, (nt, b_sub) in ((True, 5120, inter, fc1), (False, inter, 5120, fc2)):
        plan = a8s.a8s_plan_route("mul1", a8s._menu_kinds("mul1"), k=k, n16=n // 16, nt=nt, b_sub=b_sub,
                                  sm121=sm121, gated=True, is_fc1=first)
        assert len(plan.stages) == 6 and min(plan.stages) >= 2 and plan.smem <= plan.budget


def test_mul1_int8_refuses_ragged():
    with pytest.raises(ValueError, match="ragged INT8 slots require FITQ row scales"):
        slots.compile_fitq2_slots(
            size_m=16, hidden_size=2048, intermediate_size=1152, top_k=4, route_num_experts=4,
            max_m_blocks=8, sms=48, max_shared_mem=101376, force_tile_config=(64, 128, 64, 128),
            tier_bits=(4,), trellis_codebook="mul1", activations="a8", a8_decode=True, ragged=True,
        )


def _mul1_a8_reference(x, ids, weights, oracle, scales, rot):
    from tests.moe.fitq2_slots_helpers import reference_a8_routed_moe

    # The fixture independently decodes each native EXL3 projection on CPU.
    projections = []
    for role, matrices in enumerate(oracle[:3]):
        group = []
        for expert, matrix in enumerate(matrices):
            scale = 1.0 if scales is None else float(scales[role][expert])
            group.append(SimpleNamespace(fragments=(32 * matrix.float()).round().to(torch.int8),
                                         scale=torch.full((matrix.shape[1],), scale / 32)))
        projections.append(group)
    return reference_a8_routed_moe(x, ids, weights, *projections, rot)


@pytest.mark.skipif(not ref._sm12x_available(), reason="requires SM120 or SM121")
@pytest.mark.parametrize(("codebook", "int8"), [("mul1", False), ("mcg", False), ("mul1", True)])
def test_exl3_slots_bitwise_and_graph_replay(codebook, int8):
    cases = [(6, 2, 4, 5), (25, 3) if codebook == "mul1" else (3,)]
    if codebook == "mul1":
        cases.append((25, 4))
    _check_slots_replay(codebook, int8, cases, cap=8, experts=8, hidden=256, inter=256)


@pytest.mark.skipif(not ref._sm12x_available(), reason="requires SM120 or SM121")
def test_mul1_int8_cooperative_graph_replay():
    # Both K dimensions exceed 1024. Routing every token to all four experts
    # gives two full blocks per expert and a partial second block at live=9.
    _check_slots_replay("mul1", True, [(6, 25, 4, 5)], cap=16, experts=4, hidden=2048, inter=1152,
                        cooperative=True)


def _check_slots_replay(codebook, int8, cases, *, cap, experts, hidden, inter, cooperative=False):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    top_k = 4
    tiles = (64, 128, 64, 128)
    args = dict(size_m=cap, hidden_size=hidden, intermediate_size=inter, top_k=top_k,
                route_num_experts=experts, max_m_blocks=(max_packed_route_slots(cap * top_k, 8, experts) + 7) // 8,
                sms=sms, max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tiles,
                trellis_codebook=codebook, full_rotation_output_dtype="bf16")
    if int8:
        args.update(activations="a8", a8_decode=True, live_rows=True)
    launch = compile_mixed_trellis(**args, tier_bits=(4,))
    assert launch.fitq2_routed_layout is None and launch.fitq_code_menu == 0
    assert launch.kernel.menu == a16g_class_menu(codebook)
    buffers = slots.make_slot_buffers(launch, device=device, sms=sms)
    x = (torch.randn((cap, hidden), generator=torch.Generator().manual_seed(1479)) * 0.05).to(device, torch.bfloat16)
    ids, weights = ref._make_balanced_routes(cap, top_k, experts, seed=1479, device=device)
    assert ids.unique().numel() == experts
    if cooperative:
        route = (8 if props.minor == 1 else 4, 0)
        ((_, fc1, fc2),) = launch.kernel.routes
        assert fc1 == fc2 == route
        assert (ids[:9] == 0).sum().item() == 9
    for codes in cases:
        assert compile_mixed_trellis(**args, tier_bits=codes).compiled is launch.compiled
        fixture = dict(hidden=hidden, intermediate=inter, tier_bits=codes, codebook=codebook, seed_base=14790,
                       tile_config=tiles, activation="silu", device=device)
        if codes == (25, 4):
            tiers, mapping, desc, rot, oracle, counts, scales = _split_projections(experts, **fixture)
        else:
            n = experts // len(codes)
            gate = tuple(range(len(codes))) * n
            tiers, mapping, desc, rot, *oracle = ref._build_projection_tiered_fixture(
                **fixture, gate_tiers=gate, up_tiers=gate[1:] + gate[:1], down_tiers=gate[::-1])
            counts, scales = [(n, n, n)] * len(codes), None
        binding = slots.bind_mixed_trellis_slots(tiers, codes, mapping, desc, rot, launch, counts=counts)
        warmup_mixed_trellis_route_pack(launch, buffers, expert_map=mapping)
        if int8:
            want = _mul1_a8_reference(x, ids, weights, oracle, scales, rot)
        else:
            want = ref.reference_exl3_routed_moe_bitwise(x, ids, weights, *oracle, output_dtype=torch.bfloat16,
                                                       projection_scales=scales)
        live = torch.full((1,), cap, device=device, dtype=torch.int32) if int8 else None
        _poison(buffers)
        got = slots.run_bound_mixed_trellis_slots(x, weights, ids, binding, buffers)
        ref.assert_bitwise_equal(got, want, f"{codebook} {codes}")
        with kernel_resolution_guard("EXL3 slot decode"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                slots.run_bound_mixed_trellis_slots(x, weights, ids, binding, buffers, live_rows_ptr=live)
            _poison(buffers)
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            ref.assert_bitwise_equal(buffers.output, want, f"{codebook} {codes} replay")
            if int8:
                for rows in ((1, 5, 8, 9, cap) if cooperative else (1, 5, cap)):
                    _poison(buffers)
                    live.fill_(rows)
                    graph.replay()
                    ref.assert_bitwise_equal(buffers.output[:rows], want[:rows], f"MUL1 {codes} live={rows}")
                    assert torch.isnan(buffers.output[rows:]).all()
            _poison(buffers)
            short = slots.run_bound_mixed_trellis_slots(x[:1], weights[:1], ids[:1], binding, buffers)
            ref.assert_bitwise_equal(short, want[:1], f"{codebook} {codes} row 0")
            assert torch.isnan(buffers.output[1:]).all()
