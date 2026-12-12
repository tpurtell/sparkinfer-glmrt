#!/usr/bin/env python3
"""Warmed CUDA-graph time of one routed MoE layer at Qwen4-35B-A3B geometry
(H2048, I512, E256, top-8) for FITQ SyAv K2/K2.5/K3 against MCG K2/K3 and FITQ K4/K6.
``fitq-k2p5`` is the 2.5 bpw t2p5 tier (key 25) of a [25, 3] package; it runs the
cooperative kernel at every row count (no specialized decode, WS or A8 kernel).

A "uniform" arm puts 255 experts in its tier and the last one in the other
(each tier of the two-tier kernel holds at least one expert). Tiles are random int16 (every SyAv bit pattern is a
legal stream); timing does not depend on the values.

An arm name may carry a kernel suffix: ``@ws`` (warp-specialized A16 prefill) or
``@a8`` (fused FITQ WS A8 prefill, FITQ arms only), both with static tile claims
and ``--ws-blocks`` route blocks (64; the Qwen4 MoE coordinator packages export
32 at m256); ``@ws-dyn`` / ``@a8-dyn`` claim tiles dynamically. Without a suffix
the arm runs the cooperative kernel.

    python3 benchmarks/bench_fitq_syav_routed.py --rows 1,8,32,80,256,1024,4096
    python3 benchmarks/bench_fitq_syav_routed.py --arms fitq-k2,fitq-k2@ws,fitq-k2@a8 --rows 1024,4096
"""
from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace

import torch

from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    fitq_row_scale_table,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from b12x.moe.fused_moe._impl import _projection_mixed_tile_config

HIDDEN, INTERMEDIATE, EXPERTS, TOPK = 2048, 512, 256, 8
ARMS = {
    "fitq-k2": ("fitq", (2, 3), 0),
    "fitq-k2p5": ("fitq", (25, 3), 0),
    "fitq-k3": ("fitq", (2, 3), 1),
    "mcg-k2": ("mcg", (2, 3), 0),
    "mcg-k3": ("mcg", (2, 3), 1),
    "fitq-k4": ("fitq", (4, 6), 0),
    "mcg-k4": ("mcg", (4, 5), 0),
}


def _tier(bits, experts, codebook, tile, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)

    def scales(shape):
        return (0.875 + 0.25 * torch.rand(shape, generator=gen, device=device)).to(torch.float16)

    prepared = prepare_trellis256_moe_weights(
        hidden_size=HIDDEN, intermediate_size=INTERMEDIATE, num_experts=experts, activation="silu",
        fc1_tile_n=tile[1], fc2_tile_n=tile[3], device=device, seed=seed, params_dtype=torch.float16,
        w13_layout="trellis_t256_proj", trellis_bits=bits, codebook=codebook,
        gate_suh=scales((experts, HIDDEN)), up_suh=scales((experts, HIDDEN)),
        intermediate_rotations=scales((experts, 3 * INTERMEDIATE)), down_svh=scales((experts, HIDDEN)),
        tile_config=tile)
    if codebook == "fitq":
        prepared = replace(
            prepared,
            w13_global_scale=fitq_row_scale_table([scales((INTERMEDIATE,)) for _ in range(2 * experts)],
                                                  device=device),
            w2_global_scale=fitq_row_scale_table([scales((HIDDEN,)) for _ in range(experts)], device=device))
    return prepared


def _time(fn, warmup, replays):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    for start, end in zip(starts, ends):
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))


KERNELS = {
    "coop": {},
    "ws": {"warp_specialized": True},
    "ws-dyn": {"warp_specialized": True, "ws_dynamic_tiles": True},
    "a8": {"warp_specialized": True, "activations": "a8"},
    "a8-dyn": {"warp_specialized": True, "ws_dynamic_tiles": True, "activations": "a8"},
}


def split_arm(name):
    base, _, kernel = name.partition("@")
    return base, kernel or "coop"


def _compile_arm(kernel, **kwargs):
    if kernel == "a8":
        # SM120 SyAv otherwise switches to dynamic claims at 512 rows.
        from b12x.moe._shared.kernels.w4a16.fitq_ws_a8_syav_sm120 import sm120_syav_a8_override

        with sm120_syav_a8_override({"dynamic_tiles": False}):
            return compile_mixed_trellis(**kwargs, **KERNELS[kernel])
    return compile_mixed_trellis(**kwargs, **KERNELS[kernel])


def run_arm(name, rows, block, device, props, replays):
    base, kernel = split_arm(name)
    codebook, bits, uniform_tier = ARMS[base]
    tile = _projection_mixed_tile_config(None, hidden_size=HIDDEN, intermediate_size=INTERMEDIATE,
                                         token_count=rows, direct_topk_routes=False)
    if kernel != "coop":
        tile = (64, 256, 64, 256)  # the warp-specialized kernels reproduce K64 tiles only
    counts = [1, 1]
    counts[uniform_tier] = EXPERTS - 1
    tiers = [_tier(bits[t], counts[t], codebook, tile, 619 + t, device) for t in range(2)]
    home, other = tiers[uniform_tier], tiers[1 - uniform_tier]
    rotations = MixedTrellisRotations(**{
        name: torch.cat((getattr(home, source)[:EXPERTS - 1], getattr(other, source)[:1])).contiguous()
        for name, source in (("intermediate", "intermediate_rotations"), ("gate_suh", "gate_suh"),
                             ("up_suh", "up_suh"), ("down_svh", "down_svh"))})
    assignment = [uniform_tier] * (EXPERTS - 1) + [1 - uniform_tier]
    mapping, descriptor = build_projection_tiered_maps(assignment, assignment, assignment,
                                                      tier_slots=tuple(counts), device=device)
    slots = max_packed_route_slots(rows * TOPK, block, EXPERTS)
    launch = _compile_arm(kernel,
        size_m=rows, hidden_size=HIDDEN, intermediate_size=INTERMEDIATE, tier0_num_experts=counts[0],
        tier1_num_experts=counts[1], route_num_experts=EXPERTS, top_k=TOPK,
        max_m_blocks=(slots + block - 1) // block, sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile,
        tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook=codebook, moe_block_size=block,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16")
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch)
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    gen = torch.Generator(device="cpu").manual_seed(rows)
    x = (torch.randn((rows, HIDDEN), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(EXPERTS, generator=gen)[:TOPK] for _ in range(rows)])
    ids = ids.to(device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((rows, TOPK), generator=gen), dim=-1).to(device)
    us = _time(lambda: run_bound_mixed_trellis(x, weights, ids, binding, buffers), 5, replays)
    return {"arm": name, "rows": rows, "block": block, "tile": list(tile), "us": round(us, 2),
            "kernel": kernel, "fused_a8": bool(getattr(launch, "fitq_ws_a8_fused_reduce", False))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--rows", default="1,8,32,80,256,1024,4096")
    parser.add_argument("--prefill-blocks", default="8,64",
                        help="route blocks tried above 80 rows (decode rows use 8)")
    parser.add_argument("--ws-blocks", default="64",
                        help="route blocks of the warp-specialized (@ws, @a8) arms")
    parser.add_argument("--replays", type=int, default=50)
    args = parser.parse_args()
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print(json.dumps({"device": props.name, "sms": props.multi_processor_count}), flush=True)
    for rows in (int(v) for v in args.rows.split(",")):
        coop_blocks = [8] if rows <= 80 else [int(v) for v in args.prefill_blocks.split(",")]
        for arm in args.arms.split(","):
            ws_blocks = [int(v) for v in args.ws_blocks.split(",")]
            for block in (coop_blocks if split_arm(arm)[1] == "coop" else ws_blocks):
                print(json.dumps(run_arm(arm, rows, block, device, props, args.replays)), flush=True)


if __name__ == "__main__":
    main()
