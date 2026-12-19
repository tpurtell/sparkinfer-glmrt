"""Compare one FITQ segment program with the corresponding independent launches.

Run after the FITQ oracle tests, e.g. python -m benchmarks.benchmark_fitq_segments.
CUDA event times include route packing and reduction, exclude address table setup.
Weights and routes are seeded timing fixtures, not checkpoint fidelity evidence.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import statistics

import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mix
from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from tests.moe.test_mul1_routed_experts import assert_bitwise_equal
from tests.moe.test_w4a16_mixed_trellis import _prepared

SHAPES = {"spark": (4096, 1024, 288, 8), "flash": (2048, 1536, 64, 4), "qwen": (2048, 512, 256, 8)}
TILE = (64, 256, 64, 256)


def curve(shape, precision, distribution, repeats, device):
    h, i, e, k = SHAPES[shape]
    props = torch.cuda.get_device_properties(device)
    rng = torch.Generator(device=device).manual_seed(623)
    counts = {"t4": (e, 1), "t6": (1, e), "mixed": (e // 2, e // 2)}[distribution]
    tiers = []
    for bits, slots in zip((4, 6), counts):
        tier = _prepared(experts=slots, hidden=h, intermediate=i, bits=bits,
                         seed=623 + bits, device=device, tile_config=TILE, codebook="mul1")
        scales = (torch.rand(slots * (2 * i + h), device=device, generator=rng) * 3.75 + 0.25).half()
        tiers.append(replace(tier, trellis=replace(tier.trellis, codebook="fitq", bits=1046 if bits == 6 else bits),
                             w13_global_scale=scales[:slots * 2 * i], w2_global_scale=scales[slots * 2 * i:]))
    mapping, descriptor = mix.build_ordered_maps(*counts, device=device)
    rotations = mix.combine_trellis_rotations(*tiers)
    shared = precision == "a8"
    if shared:
        rotations = replace(rotations, gate_suh=rotations.gate_suh[:1], up_suh=rotations.gate_suh[:1])
    sms = props.multi_processor_count

    def plan(capacity, addressed):
        _, _, blocks = route_pack_capacity(capacity * k, 64, sum(counts), topk=k)
        launch = mix.compile_mixed_trellis(
            size_m=capacity, hidden_size=h, intermediate_size=i, top_k=k, route_num_experts=sum(counts),
            tier0_num_experts=counts[0], tier1_num_experts=counts[1], tier0_bits=4, tier1_bits=1046,
            trellis_codebook="fitq", moe_block_size=64, max_m_blocks=blocks, force_tile_config=TILE,
            sms=sms, max_shared_mem=props.shared_memory_per_block_optin, warp_specialized=True,
            ws_dynamic_tiles=True, row_addresses=addressed, rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16", activations=precision,
            broadcast_suh=shared, ws_shared_fc1_rotation=shared)
        return mix.bind_mixed_trellis(*tiers, mapping, descriptor, rotations, launch,
                                      gate_experts=counts, up_experts=counts)

    flat, merged = plan(4096, False), plan(8192, True)
    single = [mix.make_mixed_trellis_buffers(flat.launch, device=device, sms=sms) for _ in range(2)]
    arena = mix.make_mixed_trellis_segment_buffers(merged.launch, rows=8192, device=device, sms=sms)
    flush = torch.empty(128 << 20, device=device, dtype=torch.uint8)
    for rows in (2752, 4096, 5504, 8192):
        units = 1 if rows <= 4096 else 2
        width = rows // units
        x = [torch.randn((width, h), device=device, generator=rng).mul_(0.05).bfloat16() for _ in range(units)]
        y = [torch.empty_like(src) for src in x]
        ids = torch.rand((rows, e), device=device, generator=rng).topk(k).indices.int()
        if distribution == "t6":
            ids.add_(1)
        weights = torch.randn((rows, k), device=device, generator=rng).softmax(-1)
        offsets = torch.arange(width, device=device) * (2 * h)
        inputs = torch.cat([src.data_ptr() + offsets for src in x])
        arena.output[:rows].copy_(torch.cat([dst.data_ptr() + offsets for dst in y]))

        def run(seg):
            if seg:
                mix.run_bound_mixed_trellis(inputs, weights, ids, merged, arena)
            else:
                for j in range(units):
                    s = slice(j * width, (j + 1) * width)
                    mix.run_bound_mixed_trellis(x[j], weights[s], ids[s], flat, single[j])

        graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        for seg, graph in enumerate(graphs):
            run(seg)
            with kernel_resolution_guard("FITQ segment timing capture"), torch.cuda.graph(graph):
                run(seg)
        # The eager warmups already wrote the expected rows: poison both outputs with
        # different bit patterns, so only the replays' own stores can make them agree.
        for j in range(units):
            y[j].view(torch.int16).fill_(0x7FC1)
            single[j].output[:width].view(torch.int16).fill_(0x7FC2)
        for graph in graphs:
            graph.replay()
        torch.cuda.synchronize()
        for j in range(units):
            assert_bitwise_equal(y[j], single[j].output[:width], f"{shape} {precision} {rows} member {j}")
        samples = [[], []]
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for repeat in range(repeats):
            for idx in (repeat % 2, 1 - repeat % 2):
                flush.zero_()
                start.record()
                graphs[idx].replay()
                stop.record()
                stop.synchronize()
                samples[idx].append(start.elapsed_time(stop))
        a, b = map(statistics.median, samples)
        print(json.dumps(dict(shape=shape, precision=precision, experts=distribution, rows=rows, units=units,
                              exact=True, flat_ms=a, segment_ms=b, speedup=a / b,
                              tok_s=1e3 * rows / b, samples_ms=samples)), flush=True)
        for graph in graphs:
            graph.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", choices=SHAPES, default=list(SHAPES))
    parser.add_argument("--precisions", nargs="+", choices=("a8", "a16"), default=["a8", "a16"])
    parser.add_argument("--tiers", nargs="+", choices=("t4", "t6", "mixed"))
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    for name in args.shapes:
        for precision in args.precisions:
            for tiers in args.tiers or (["t4"] if name == "spark" else ["mixed"]):
                curve(name, precision, tiers, args.repeats, torch.device("cuda", torch.cuda.current_device()))
