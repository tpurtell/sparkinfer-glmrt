"""Exercise every prefix of a single frozen SM120 K4 plan."""
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    bind_mixed_trellis, compile_mixed_trellis, make_mixed_trellis_buffers,
    run_bound_mixed_trellis, warmup_mixed_trellis_route_pack,
)
from tests.moe.test_fitq_routed_experts import (
    _tiered_fixture, max_packed_route_slots, reference_fitq_routed_moe,
)
from tests.moe.test_mul1_routed_experts import (
    _build_disjoint_2tier_fixture, assert_bitwise_equal, reference_exl3_routed_moe_bitwise,
)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="requires SM120")
@pytest.mark.parametrize("codebook", ["fitq", "mul1", "mcg"])
def test_k4_prefix(codebook):
    dev = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(dev)
    tile = (64, 128, 64, 128)
    bits = (4, 6) if codebook == "fitq" else (4, 5)
    if codebook == "fitq":
        tiers, mapping, descriptor, rot, gate, up, down, _ = _tiered_fixture(
            2048, 512, tile, "silu", dev, 716, bits)
        oracle, args = reference_fitq_routed_moe, (gate, up, down, rot)
    else:
        tiers, mapping, descriptor, rot, *args = _build_disjoint_2tier_fixture(
            hidden=2048, intermediate=512, bits=bits, codebook=codebook,
            seed_base=716, tile_config=tile, activation="silu", device=dev)
        oracle = reference_exl3_routed_moe_bitwise

    gen = torch.Generator().manual_seed(716)
    x = (torch.randn((64, 2048), generator=gen) * 0.05).to(dev, torch.bfloat16)
    ids = torch.randint(4, (64, 8), generator=gen, dtype=torch.int32).to(dev)
    # A single token can occupy multiple lanes of a packed expert block.
    ids[0] = torch.tensor([0, 2, 1, 3, 0, 3, -1, -1], device=dev)
    ids[1] = -1
    ids[2] = 0
    ids[3, 1] = -1
    weights = torch.softmax(torch.randn((64, 8), generator=gen), dim=1).to(dev)
    weights[4] = 0
    limit = 0.03125
    expected = oracle(x, ids, weights, *args, activation="silu", swiglu_limit=limit,
                      output_dtype=torch.bfloat16, tile_k=64)
    assert expected.isfinite().all() and expected[0].count_nonzero()

    def plan(capacity):
        launch = compile_mixed_trellis(
            size_m=capacity, hidden_size=2048, intermediate_size=512, tier0_num_experts=2,
            tier1_num_experts=2, route_num_experts=4, top_k=8,
            max_m_blocks=(max_packed_route_slots(capacity * 8, 8, 4) + 7) // 8,
            sms=props.multi_processor_count, max_shared_mem=props.shared_memory_per_block_optin,
            force_tile_config=tile, tier0_bits=bits[0], tier1_bits=bits[1],
            trellis_codebook=codebook, moe_block_size=8, rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16", swiglu_limit=limit)
        binding = bind_mixed_trellis(*tiers, mapping, descriptor, rot, launch)
        buffers = make_mixed_trellis_buffers(launch, device=dev, sms=props.multi_processor_count)
        warmup_mixed_trellis_route_pack(launch, buffers, expert_map=mapping)
        return binding, buffers

    single, single_buffers = plan(1)
    binding, buffers = plan(64)
    with kernel_resolution_guard("frozen K4 prefix"):
        decoded = run_bound_mixed_trellis(x[:1], weights[:1], ids[:1], single, single_buffers).clone()
        assert_bitwise_equal(decoded, expected[:1], f"{codebook} decode")
        for rows in range(1, 65):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers)
            buffers.output.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert_bitwise_equal(buffers.output[:rows], expected[:rows], f"{codebook} prefix {rows}")
            assert_bitwise_equal(buffers.output[:1], decoded, f"{codebook} row zero {rows}")

        ids.fill_(-1)
        buffers.output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert not buffers.output.count_nonzero()
