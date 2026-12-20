#!/usr/bin/env python3
"""Paired low-bit FITQ 2.0 routed MoE layers (#1052) against the same-shape fq2 layer, per pair and per route.

Arms per cell (model, route, rows): ``fq2`` (E - 1 experts fq2 and one fq3, as bench_fitq_routed's uniform arm:
the baseline) and one paired layer per duel pair
(experts alternate low / high, 50/50). Routes: ``a16-decode`` (rows <= 80, 8-row route blocks; the planner's
decode kernel), ``a16-prefill`` (warp-specialized A16, 64-row blocks), ``a8-prefill`` (fused WS INT8, 64-row
blocks) and ``a8-decode`` (the routed INT8 decode, opt-in kwargs given by ``--a8-decode-kwargs``).

Timing: one CUDA graph per arm; per replay the L2 is flushed (a 256 MiB write, outside the timed events), arms
of a cell are interleaved replay by replay, ``--replays`` replays per run, median per run, median of ``--runs``
runs. The weights are synthetic (prepare's seeded random tiles: any U32 stream is a valid tile); timings do not
depend on the values. Print one JSON line per (cell, arm) plus the ratio to the cell's fq2 arm.

    python3 benchmarks/bench_fitq2_lowbit_pairs.py --models q4,glmf --routes a16-decode --rows 1,8,64
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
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

MODELS = {
    "q4": {"hidden": 2048, "inter": 512, "experts": 256, "topk": 8},     # Qwen4-35B-A3B, TP1
    "glmf": {"hidden": 4096, "inter": 2048, "experts": 288, "topk": 8},  # GLM-5.3-Flash, TP1
}
MARKERS = {"fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175,
           "fq2": 2020, "fq2p5": 10325, "fq3": 2030, "fq4": 4}
PAIRS = ["fq0p5+fq2", "fq0p75+fq3", "fq1+fq2p5", "fq1p25+fq3", "fq1p5+fq2", "fq1p75+fq2", "fq1p75+fq2p5",
         "fq1p5+fq4"]
ROUTES = {
    "a16-decode": ({}, 8),
    "a16-prefill": ({"warp_specialized": True}, 64),
    "a8-prefill": ({"warp_specialized": True, "activations": "a8"}, 64),
    "a8-decode": (None, 8),  # kwargs from --a8-decode-kwargs
}


def _tier(model, bits, experts, tile, seed, device):
    m = MODELS[model]
    gen = torch.Generator(device=device).manual_seed(seed)

    def scales(shape):
        return (0.875 + 0.25 * torch.rand(shape, generator=gen, device=device)).to(torch.float16)

    prepared = prepare_trellis256_moe_weights(
        hidden_size=m["hidden"], intermediate_size=m["inter"], num_experts=experts, activation="silu",
        fc1_tile_n=tile[1], fc2_tile_n=tile[3], device=device, seed=seed, params_dtype=torch.float16,
        w13_layout="trellis_t256_proj", trellis_bits=bits, codebook="fitq",
        gate_suh=scales((experts, m["hidden"])), up_suh=scales((experts, m["hidden"])),
        intermediate_rotations=scales((experts, 3 * m["inter"])), down_svh=scales((experts, m["hidden"])),
        tile_config=tile)
    return replace(
        prepared,
        w13_global_scale=fitq_row_scale_table([scales((m["inter"],)) for _ in range(2 * experts)], device=device),
        w2_global_scale=fitq_row_scale_table([scales((m["hidden"],)) for _ in range(experts)], device=device))


def build_arm(model, arm, route, rows, device, props, a8_decode_kwargs):
    """Compile, bind and return a zero-argument launcher for one arm (``fq2`` or ``lo+hi``)."""
    m = MODELS[model]
    experts, topk = m["experts"], m["topk"]
    kwargs, block = ROUTES[route]
    kwargs = dict(a8_decode_kwargs if kwargs is None else kwargs)
    if route.endswith("decode"):
        tile = _projection_mixed_tile_config(None, hidden_size=m["hidden"], intermediate_size=m["inter"],
                                             token_count=rows, direct_topk_routes=False)
    else:
        tile = (64, 256, 64, 256)
    if arm == "fq2":
        # The fq2 layer as bench_fitq_routed's uniform arm: E - 1 experts fq2 and one fq3 (planned like fq2).
        bits, counts = (2020, 2030), (experts - 1, 1)
        assignment = [0] * (experts - 1) + [1]
    else:
        lo, hi = arm.split("+")
        bits, counts = (MARKERS[lo], MARKERS[hi]), (experts // 2, experts - experts // 2)
        assignment = [e & 1 for e in range(experts)]
    tiers = [_tier(model, bits[t], counts[t], tile, 1052 + 7 * t, device) for t in range(2)]
    # Combined expert namespace: tier 0 slots then tier 1 slots; rotations follow the assignment order.
    local = [0, 0]
    order = []
    for e in range(experts):
        order.append((assignment[e], local[assignment[e]]))
        local[assignment[e]] += 1
    rotations = MixedTrellisRotations(**{
        name: torch.stack([getattr(tiers[t], source)[i] for t, i in order]).contiguous()
        for name, source in (("intermediate", "intermediate_rotations"), ("gate_suh", "gate_suh"),
                             ("up_suh", "up_suh"), ("down_svh", "down_svh"))})
    mapping, descriptor = build_projection_tiered_maps(assignment, assignment, assignment, tier_slots=counts,
                                                      device=device)
    slots = max_packed_route_slots(rows * topk, block, experts)
    launch = compile_mixed_trellis(
        size_m=rows, hidden_size=m["hidden"], intermediate_size=m["inter"], tier0_num_experts=counts[0],
        tier1_num_experts=counts[1], route_num_experts=experts, top_k=topk,
        max_m_blocks=(slots + block - 1) // block, sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile, tier0_bits=bits[0],
        tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=block, rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16", direct_topk_routes=False, **kwargs)
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch)
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    gen = torch.Generator(device="cpu").manual_seed(rows)
    x = (torch.randn((rows, m["hidden"]), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=gen)[:topk] for _ in range(rows)])
    ids = ids.to(device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((rows, topk), generator=gen), dim=-1).to(device)
    fn = lambda: run_bound_mixed_trellis(x, weights, ids, binding, buffers)  # noqa: E731
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    # Eager cross-check of the graph timing (one launch, events on the current stream).
    eager = []
    for _ in range(3):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        eager.append(start.elapsed_time(end) * 1000.0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    kernel = type(getattr(launch, "kernel", None) or getattr(launch, "compiled", None) or launch).__name__
    # The graph holds raw device pointers: keep every tensor it reads alive as long as the graph is replayed.
    keep = (tiers, rotations, mapping, descriptor, binding, buffers, x, weights, ids, fn)
    return graph, {"tile": list(tile), "block": block, "kernel": kernel, "launch": launch, "keep": keep,
                   "eager_us": round(min(eager), 2)}


def time_cell(graphs, replays, runs, flush):
    """Median of per-run medians (us) per arm; arms interleaved replay by replay, L2 flushed before each."""
    per_arm = {name: [] for name in graphs}
    for _ in range(runs):
        samples = {name: [] for name in graphs}
        for _ in range(replays):
            for name, graph in graphs.items():
                flush.zero_()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end) * 1000.0)
        for name in graphs:
            per_arm[name].append(statistics.median(samples[name]))
    return {name: statistics.median(v) for name, v in per_arm.items()}, per_arm


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", default="q4,glmf")
    parser.add_argument("--routes", default="a16-decode,a16-prefill,a8-prefill")
    parser.add_argument("--rows", default="", help="override the route's rows (decode 1,8,64; prefill 1024,8192)")
    parser.add_argument("--pairs", default=",".join(PAIRS))
    parser.add_argument("--arms", default="", help="explicit arm list (default: fq2 plus --pairs)")
    parser.add_argument("--replays", type=int, default=21)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--a8-decode-kwargs", default="{}", help="JSON compile kwargs of the routed INT8 decode")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    a8d = json.loads(args.a8_decode_kwargs)
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=device)
    head = {"device": props.name, "cc": list(torch.cuda.get_device_capability(device)),
            "sms": props.multi_processor_count}
    print(json.dumps(head), flush=True)
    results = [head]
    for model in args.models.split(","):
        for route in args.routes.split(","):
            rows_list = [int(v) for v in args.rows.split(",")] if args.rows else (
                [1, 8, 64] if route.endswith("decode") else [1024, 8192])
            for rows in rows_list:
                graphs, meta = {}, {}
                arms = args.arms.split(",") if args.arms else ["fq2"] + args.pairs.split(",")
                for arm in arms:
                    t0 = time.time()
                    print(f"# build {model} {route} rows={rows} {arm}", file=sys.stderr, flush=True)
                    try:
                        graphs[arm], meta[arm] = build_arm(model, arm, route, rows, device, props, a8d)
                        print(f"# built {arm} in {time.time() - t0:.1f}s eager_us={meta[arm]['eager_us']}",
                              file=sys.stderr, flush=True)
                    except Exception as exc:  # report and keep the cell's other arms
                        rec = {"model": model, "route": route, "rows": rows, "arm": arm,
                               "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                        print(json.dumps(rec), flush=True)
                        results.append(rec)
                if not graphs:
                    continue
                print(f"# timing {model} {route} rows={rows} ({len(graphs)} arms)", file=sys.stderr, flush=True)
                med, runs = time_cell(graphs, args.replays, args.runs, flush)
                for arm in graphs:
                    rec = {"model": model, "route": route, "rows": rows, "arm": arm, "us": round(med[arm], 2),
                           "runs_us": [round(v, 2) for v in runs[arm]],
                           "vs_fq2": round(med[arm] / med["fq2"] - 1.0, 4) if "fq2" in med else None,
                           **{k: v for k, v in meta[arm].items() if k not in ("launch", "keep")}}
                    print(json.dumps(rec), flush=True)
                    results.append(rec)
                del graphs, meta
                torch.cuda.empty_cache()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
