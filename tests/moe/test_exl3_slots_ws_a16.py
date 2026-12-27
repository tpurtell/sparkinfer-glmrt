"""EXL3 native width menus on the four-slot WS A16 prefill (#1479)."""
from __future__ import annotations

from itertools import combinations

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16 import fitq2_slots as slots
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a16_host as ws
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16 import ws16s_class_menu
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    compile_mixed_trellis,
    warmup_mixed_trellis_route_pack,
)
from b12x.moe._shared.trellis_codebooks import MCG_MULTIPLIER, MUL1_MULTIPLIER, trellis_tile_u32
from tests.moe import test_mul1_routed_experts as ref
from tests.moe.test_exl3_slots_a16_decode import _poison, _split_projections
from tests.moe.test_fitq2_slots_cpu import _cpu_tier, _fake_launch, _rows


@pytest.mark.parametrize(("codebook", "sentinel", "menu"), [
    ("mul1", MUL1_MULTIPLIER, (2, 25, 3, 4, 5, 6)),
    ("mcg", MCG_MULTIPLIER, (2, 3, 4, 5, 6)),
])
def test_ws_native_menus_and_asymmetric_binding(codebook, sentinel, menu):
    assert ws16s_class_menu(codebook) == menu
    for k in range(1, 5):
        for codes in combinations(menu, k):
            slots.validate_slot_layer(codes, [(1, 1, 1)] * k, _rows(k, range(k), range(k)), menu=menu,
                                      gated=True, descriptor_bits=9, experts=k, path=ws.PATH,
                                      trellis_codebook=sentinel)

    # Tight gate/up planes sharing max(gate, up) scalars, two empty W2 tiers and one down-only tier.
    codes = (menu[1], 4, 6)
    counts = ((3, 1, 0), (1, 3, 0), (0, 0, 4))
    gate, up, down = (0, 0, 0, 1), (1, 0, 1, 1), (2, 2, 2, 2)
    rows = _rows(3, gate, down)
    rows[1] = _rows(3, up, down)[1]
    desc = torch.tensor(rows, dtype=torch.int32).flatten()
    mapping = torch.arange(3, -1, -1, dtype=torch.int32)
    launch = ws.FitqWsA16SlotsCompileResult(**dict(
        vars(_fake_launch(E=4)), path=ws.PATH, activations="a16", warp_specialized=True, moe_block_size=64,
        trellis_codebook=codebook, slot_class=codebook, code_menu=menu, fitq_code_menu=0, fitq2_routed_layout=None,
        slot_kernel="generic", fitq_a8_decode=False))
    tiers = []
    for code, (g, u, d) in zip(codes, counts, strict=True):
        tier = _cpu_tier(code, max(g, u), d)
        tier.trellis_codebook, tier.trellis_bits = sentinel, code
        tier.w13 = tier.w13[:max(1, g + u) * 8 * 8 * trellis_tile_u32(code)]
        tier.w13_global_scale = torch.ones(max(1, g, u))
        tier.w2_global_scale = torch.ones(max(1, d))
        tiers.append(tier)
    h = torch.ones((4, 128), dtype=torch.float16)
    rot = MixedTrellisRotations(intermediate=h.repeat(1, 3), gate_suh=h, up_suh=h, down_svh=h)

    def bind(route=mapping, descriptors=desc, **opts):
        return ws.bind_ws_a16_slots(tiers, codes, route, descriptors, rot, launch, counts=counts, **opts)

    bound = bind()
    assert bound.codes == (*codes, 0) and bound.counts == (*counts, (0, 0, 0))
    with pytest.raises(ValueError, match="permutation"):
        bind(route=mapping.clamp_max(2))
    bad = desc.clone()
    bad[0] = 3 << 9
    with pytest.raises(ValueError, match="names slot 3"):
        bind(descriptors=bad)
    bad = desc.clone()
    bad[5] = 1  # local 1 is valid for gate but outside slot 0's up projection
    with pytest.raises(ValueError, match="up descriptor.*local 1"):
        bind(descriptors=bad)
    with pytest.raises(ValueError, match="fitq_units"):
        bind(fitq_units=(1., 1., 1.))
    tiers[1].w13_global_scale = tiers[1].w13_global_scale[:1]
    with pytest.raises(ValueError, match="w13_global_scale"):
        bind()


@pytest.mark.parametrize(("codebook", "opts", "message"), [
    ("mcg", dict(tier_bits=[25]), "width key 25"),
    ("mul1", dict(tier_bits=[2.5]), "integer slot code"),
    ("mul1", dict(tier_bits=[10325]), "width key 10325"),
    ("mul1", dict(tier_bits=[2, 2]), "distinct"),
    ("mcg", dict(tier_bits=[2, 3, 4, 5, 6]), "1..4"),
    ("mcg", dict(tier_bits=[]), "1..4"),
    ("mul1", dict(tier_bits=[4], tile_order="n64_major"), "input_major"),
    ("mcg", dict(tier_bits=[4], slot_class="mul1"), "generic class"),
    ("fitq", dict(slot_class="mul1"), "unknown FITQ class"),
    ("sqg_fp16", dict(tier_bits=[5]), "no menu"),
])
def test_ws_refuses_foreign_or_malformed_plans(codebook, opts, message):
    with pytest.raises(ValueError, match=message):
        slots.compile_fitq2_slots(size_m=128, hidden_size=256, intermediate_size=256, top_k=4,
                                  route_num_experts=8, max_m_blocks=16, sms=48, max_shared_mem=101376,
                                  force_tile_config=(64, 128, 64, 128), trellis_codebook=codebook,
                                  activations="a16", warp_specialized=True, **opts)


@pytest.mark.skipif(not ref._sm12x_available(), reason="requires SM120 or SM121")
@pytest.mark.parametrize(("codebook", "prerotate"), [("mul1", False), ("mcg", True)])
def test_ws_exl3_bitwise_and_graph_replay(codebook, prerotate):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    cap, experts, top_k, block, hidden, inter = 137, 8, 4, 64, 256, 256
    tiles = (64, 128, 64, 128)
    args = dict(size_m=cap, hidden_size=hidden, intermediate_size=inter, top_k=top_k, route_num_experts=experts,
                max_m_blocks=(max_packed_route_slots(cap * top_k, block, experts) + block - 1) // block,
                sms=sms, max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tiles,
                trellis_codebook=codebook, full_rotation_output_dtype="bf16", warp_specialized=True,
                ws_dynamic_tiles=not prerotate, ws_prerotate=prerotate)
    launch = compile_mixed_trellis(**args, tier_bits=(4,))
    assert launch.path == ws.PATH and launch.ws_prerotate == prerotate
    assert launch.fitq_code_menu == 0 and launch.fitq2_routed_layout is None and not launch.ws_gather_scales
    assert launch.code_menu == ws16s_class_menu(codebook)
    assert launch.kernel.ws_tile_words == tuple(map(trellis_tile_u32, launch.code_menu))
    buffers = ws.make_ws_a16_slot_buffers(launch, device=device, sms=sms)
    x = (torch.randn((cap, hidden), generator=torch.Generator().manual_seed(1479)) * 0.05).to(device, torch.bfloat16)
    ids, weights = ref._make_balanced_routes(cap, top_k, experts, seed=1479, device=device)
    # Include invalid routes with nonzero weights, and a fully masked row, alongside normal routes.
    ids[1, 0], ids[2, 2] = -1, experts
    ids[3].fill_(-1)
    for codes in ((6, 2, 4, 5), (25, 3) if codebook == "mul1" else (3, 4)):
        assert compile_mixed_trellis(**args, tier_bits=codes).compiled is launch.compiled
        fixture = dict(hidden=hidden, intermediate=inter, tier_bits=codes, codebook=codebook, seed_base=14790,
                       tile_config=tiles, activation="silu", device=device)
        if len(codes) == 2:
            tiers, mapping, desc, rot, oracle, counts, scales = _split_projections(experts, **fixture)
        else:
            n = experts // len(codes)
            gate = tuple(range(len(codes))) * n
            tiers, mapping, desc, rot, *oracle = ref._build_projection_tiered_fixture(
                **fixture, gate_tiers=gate, up_tiers=gate[1:] + gate[:1], down_tiers=gate[::-1])
            counts, scales = [(n, n, n)] * len(codes), None
        mapping = mapping.flip(0)
        combined = mapping[ids.clamp(0, experts - 1).long()].masked_fill((ids < 0) | (ids >= experts), -1)
        assert combined.unique().numel() == experts + 1
        binding = ws.bind_ws_a16_slots(tiers, codes, mapping, desc, rot, launch, counts=counts)
        warmup_mixed_trellis_route_pack(launch, buffers, expert_map=mapping)
        want = ref.reference_exl3_routed_moe_bitwise(x, combined, weights, *oracle, output_dtype=torch.bfloat16,
                                                    projection_scales=scales)
        with kernel_resolution_guard("EXL3 WS A16 slots"):
            for rows in (1, 61, 95, cap):
                _poison(buffers)
                got = ws.run_bound_ws_a16_slots(x[:rows], weights[:rows], ids[:rows], binding, buffers)
                ref.assert_bitwise_equal(got, want[:rows], f"{codebook} {codes} rows={rows}")
                assert torch.isnan(buffers.output[rows:]).all()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                ws.run_bound_ws_a16_slots(x, weights, ids, binding, buffers)
            for tensor in (x, weights, ids):
                tensor.copy_(tensor.roll(5, dims=0))
            _poison(buffers)
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            ref.assert_bitwise_equal(buffers.output, want.roll(5, dims=0), f"{codebook} {codes} graph")
