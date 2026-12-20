#!/usr/bin/env python3
"""Paired low-bit FITQ 2.0 routed MoE layers (#1052) against the mix of their codes' flat layers, per route.

Arms per cell (model, route, rows): one flat single-code layer per code of the duel pairs (``flat:X``: every
expert X in tier 0, tier 1 empty, as C6's uniform layers; the same marker twice, or the code's sibling in the
empty tier where the planner refuses that) and one paired layer per duel pair (experts alternate low / high).
A pair's expected time is its two flat times weighted by the cell's actual active-expert split
(``frac_low_active``); ``vs_mix`` is measured / expected - 1, ``vs_fq2`` the ratio to ``flat:fq2`` (context).
Each record carries the planner's dispatch (kernel class, SM120 decode persistent / fallback path, WS options).
Routes: ``a16-decode`` (rows <= 80, 8-row route blocks; the planner's decode kernel), ``a16-prefill``
(warp-specialized A16, 64-row blocks), ``a8-prefill`` (fused WS INT8, 64-row blocks) and ``a8-decode`` (the
routed INT8 decode, opt-in kwargs given by ``--a8-decode-kwargs``). ``--plan-only sm120|sm121`` prints every
cell's dispatch offline.

Timing: one CUDA graph per arm; per replay the L2 is flushed (a 256 MiB write, outside the timed events), arms
of a cell are interleaved replay by replay, ``--replays`` replays per run, median per run, median of ``--runs``
runs. The weights are synthetic (prepare's seeded random tiles: any U32 stream is a valid tile); timings do not
depend on the values. Print one JSON line per (cell, arm).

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
           "fq2": 2020, "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235, "fq4": 4}
FLAT_CODES = ["fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq4"]
# Empty-tier code of a flat layer when the planner refuses the same marker twice (C6's ``sibling`` form).
SIBLING = {**{code: "fq2" for code in FLAT_CODES[:6]}, "fq2": "fq3", "fq2p5": "fq3", "fq3": "fq2", "fq4": "fq3p5"}
PAIRS = ["fq0p5+fq2", "fq0p75+fq3", "fq1+fq2p5", "fq1p25+fq3", "fq1p5+fq2", "fq1p75+fq2", "fq1p75+fq2p5",
         "fq1p5+fq4", "fq0p5+fq1", "fq0p75+fq1p25", "fq1+fq1p5", "fq1p25+fq1p75"]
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


def flat_forms(arm):
    """Empty-tier codes to try for ``flat:X``: the same marker twice (one decoder), then the sibling."""
    code = arm.split(":", 1)[1]
    return [code, SIBLING[code]]


def arm_plan(model, arm, route, rows, sms, smem, a8_decode_kwargs, empty=None):
    """Planner inputs of one arm: ``(compile_kwargs, bits, counts, assignment, tile, block)``.

    ``flat:X`` is a single-code layer as C6's uniform layers: every expert in tier 0 with code X, tier 1
    empty (one unreferenced dummy slot) with code ``empty`` (X itself, or its sibling). ``lo+hi`` is a paired
    layer, experts alternating low / high."""
    m = MODELS[model]
    experts, topk = m["experts"], m["topk"]
    kwargs, block = ROUTES[route]
    kwargs = dict(a8_decode_kwargs if kwargs is None else kwargs)
    if route.endswith("decode"):
        tile = _projection_mixed_tile_config(None, hidden_size=m["hidden"], intermediate_size=m["inter"],
                                             token_count=rows, direct_topk_routes=False)
    else:
        tile = (64, 256, 64, 256)
    if arm.startswith("flat:"):
        code = arm.split(":", 1)[1]
        bits, counts = (MARKERS[code], MARKERS[empty or code]), (experts, 1)
        assignment = [0] * experts
    else:
        lo, hi = arm.split("+")
        bits, counts = (MARKERS[lo], MARKERS[hi]), (experts // 2, experts - experts // 2)
        assignment = [e & 1 for e in range(experts)]
    slots = max_packed_route_slots(rows * topk, block, experts)
    compile_kwargs = dict(
        size_m=rows, hidden_size=m["hidden"], intermediate_size=m["inter"], tier0_num_experts=counts[0],
        tier1_num_experts=counts[1], route_num_experts=experts, top_k=topk,
        max_m_blocks=(slots + block - 1) // block, sms=int(sms), max_shared_mem=int(smem), force_tile_config=tile,
        tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=block,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", direct_topk_routes=False, **kwargs)
    return compile_kwargs, bits, counts, assignment, tile, block


def kernel_dispatch(kernel, compile_kwargs) -> dict:
    """What the planner selected: the kernel class and, where the class has one, its run-time path."""
    info = {"kernel": type(kernel).__name__, "activations": compile_kwargs.get("activations", "a16"),
            "warp_specialized": bool(compile_kwargs.get("warp_specialized", False)),
            "a8_decode": bool(compile_kwargs.get("a8_decode", False))}
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis_fitq_decode_sm120 as dec

    if isinstance(kernel, dec.W4A16MixedTrellisSM120FitqDecode):
        # Persistent single launch unless the route-block workspace exceeds 4 CTAs per SM (multi-kernel fallback).
        persistent = dec._WS_HEADER + compile_kwargs["max_m_blocks"] <= 4 * compile_kwargs["sms"]
        info["sm120_decode_path"] = "persistent" if persistent else "fallback"
    for name in ("ws_coop_fc2", "ws_m128_fc1", "ws_m128_fc2", "ws_fp16_gate", "ws_dynamic_tiles"):
        if hasattr(kernel, name):
            info[name] = bool(getattr(kernel, name))
    return info


def cell_routes(model, rows):
    """The cell's routed inputs (identical for every arm of a cell)."""
    m = MODELS[model]
    gen = torch.Generator(device="cpu").manual_seed(rows)
    x = torch.randn((rows, m["hidden"]), generator=gen) * 0.05
    ids = torch.stack([torch.randperm(m["experts"], generator=gen)[:m["topk"]] for _ in range(rows)])
    weights = torch.softmax(torch.randn((rows, m["topk"]), generator=gen), dim=-1)
    return x, ids, weights


def low_fraction(assignment, ids):
    """Tier-0 share of the cell's actual routing: of its active (routed) experts, and of its routed slots."""
    tier = torch.tensor(assignment)[ids.flatten()]
    active = torch.unique(ids.flatten())
    return (round(float((torch.tensor(assignment)[active] == 0).float().mean()), 4),
            round(float((tier == 0).float().mean()), 4))


def build_arm(model, arm, route, rows, device, props, a8_decode_kwargs):
    """Compile, bind and return a CUDA graph of one arm (``flat:X`` or ``lo+hi``) and its dispatch."""
    if not arm.startswith("flat:"):
        return _build_arm(model, arm, route, rows, device, props, a8_decode_kwargs, None)
    refused = []
    for empty in flat_forms(arm):
        try:
            graph, meta = _build_arm(model, arm, route, rows, device, props, a8_decode_kwargs, empty)
        except ValueError as exc:  # the planner refuses this flat form: try the next one
            refused.append(f"{empty}: {str(exc)[:160]}")
            continue
        code = arm.split(":", 1)[1]
        meta["flat_form"] = "same" if empty == code else f"sibling:{empty}"
        if refused:
            meta["flat_refused"] = refused
        return graph, meta
    raise ValueError("no flat form plans: " + " | ".join(refused))


def _build_arm(model, arm, route, rows, device, props, a8_decode_kwargs, empty):
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt

    m = MODELS[model]
    experts, topk = m["experts"], m["topk"]
    compile_kwargs, bits, counts, assignment, tile, block = arm_plan(
        model, arm, route, rows, props.multi_processor_count, props.shared_memory_per_block_optin, a8_decode_kwargs,
        empty)
    flat = arm.startswith("flat:")
    tiers = [_tier(model, bits[t], counts[t], tile, 1052 + 7 * t, device) for t in range(2)]
    if flat:
        # C6's empty tier: one dummy W13 plane, no FC1 row scales, one FC2 row-scale vector.
        empty_tier = tiers[1]
        tiers[1] = replace(empty_tier, w13=empty_tier.w13[: empty_tier.w13.numel() // 2],
                           w13_global_scale=fitq_row_scale_table([], device=device))
    # Combined expert namespace: tier 0 slots then tier 1 slots; rotations follow the assignment order.
    local = [0, 0]
    order = []
    for e in range(experts):
        order.append((assignment[e], local[assignment[e]]))
        local[assignment[e]] += 1
    if flat:
        order.append((1, 0))  # the empty tier's unreferenced slot pads the rotation tables
    rotations = MixedTrellisRotations(**{
        name: torch.stack([getattr(tiers[t], source)[i] for t, i in order]).contiguous()
        for name, source in (("intermediate", "intermediate_rotations"), ("gate_suh", "gate_suh"),
                             ("up_suh", "up_suh"), ("down_svh", "down_svh"))})
    mapping, descriptor = build_projection_tiered_maps(assignment, assignment, assignment, tier_slots=counts,
                                                      device=device)
    # Record the kernel objects the planner compiles (a fresh plan: the in-process cache would skip the record).
    seen, real_compile = [], mt.b12x_compile

    def recording(kernel, *args, **kw):
        seen.append(kernel)
        return real_compile(kernel, *args, **kw)

    mt._CACHE.clear()
    mt.b12x_compile = recording
    try:
        launch = compile_mixed_trellis(**compile_kwargs)
    finally:
        mt.b12x_compile = real_compile
    if not seen:
        raise RuntimeError("the planner compiled no kernel: dispatch unknown")
    dispatch = kernel_dispatch(seen[0], compile_kwargs)
    live = (counts[0], 0) if flat else (None, None)
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                 **({"gate_experts": live, "up_experts": live} if flat else {}))
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    x, ids_cpu, weights = cell_routes(model, rows)
    frac_active, frac_slots = low_fraction(assignment, ids_cpu)
    x = x.to(device=device, dtype=torch.bfloat16)
    ids = ids_cpu.to(device=device, dtype=torch.int32)
    weights = weights.to(device)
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
    # The graph holds raw device pointers: keep every tensor it reads alive as long as the graph is replayed.
    keep = (tiers, rotations, mapping, descriptor, binding, buffers, x, weights, ids, fn)
    fractions = {} if flat else {"frac_low_active": frac_active, "frac_low_slots": frac_slots}
    return graph, {"tile": list(tile), "block": block, "bits": list(bits), **fractions, **dispatch,
                   "launch": launch, "keep": keep,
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
    parser.add_argument("--arms", default="", help="explicit arm list (default: flat:<code> per FLAT_CODES plus --pairs)")
    parser.add_argument("--replays", type=int, default=21)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--a8-decode-kwargs", default="{}", help="JSON compile kwargs of the routed INT8 decode")
    parser.add_argument("--out", default="")
    parser.add_argument("--plan-only", default="", help="sm120|sm121: print each arm's dispatch offline (no GPU)")
    args = parser.parse_args()
    if args.replays <= 0 or args.runs <= 0:
        parser.error("--replays and --runs must be positive")
    if args.plan_only:
        return plan_only(args)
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
                arms = default_arms(args)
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
                           "vs_fq2": round(med[arm] / med["flat:fq2"] - 1.0, 4) if "flat:fq2" in med else None,
                           **{k: v for k, v in meta[arm].items() if k not in ("launch", "keep")}}
                    if "+" in arm:
                        lo, hi = (f"flat:{c}" for c in arm.split("+"))
                        if lo in med and hi in med:
                            # Expected pair time: its codes' flat-layer times, weighted by the actual active-expert split.
                            f = meta[arm]["frac_low_active"]
                            rec["expected_us"] = round(f * med[lo] + (1.0 - f) * med[hi], 2)
                            rec["vs_mix"] = round(med[arm] / rec["expected_us"] - 1.0, 4)
                    print(json.dumps(rec), flush=True)
                    results.append(rec)
                del graphs, meta
                torch.cuda.empty_cache()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


def default_arms(args):
    return args.arms.split(",") if args.arms else [f"flat:{c}" for c in FLAT_CODES] + args.pairs.split(",")


def plan_only(args):
    """Every cell's dispatch for an offline target, through C6's CPU AOT dispatcher (no compile, no GPU)."""
    import pytest

    from b12x._lib import aot_target
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    mp = pytest.MonkeyPatch()
    dispatch, _, _ = _aot_dispatcher(mp)
    target = aot_target.TARGETS[args.plan_only]
    a8d = json.loads(args.a8_decode_kwargs)
    for model in args.models.split(","):
        for route in args.routes.split(","):
            rows_list = [int(v) for v in args.rows.split(",")] if args.rows else (
                [1, 8, 64] if route.endswith("decode") else [1024, 8192])
            for rows in rows_list:
                for arm in default_arms(args):
                    rec = {"target": args.plan_only, "model": model, "route": route, "rows": rows, "arm": arm}
                    refused = []
                    for empty in (flat_forms(arm) if arm.startswith("flat:") else [None]):
                        kw = arm_plan(model, arm, route, rows, target.multi_processor_count,
                                      target.shared_memory_per_block_optin, a8d, empty)[0]
                        try:
                            kernel, _ = dispatch(target, **kw)
                        except ValueError as exc:
                            refused.append(f"{empty}: {str(exc)[:160]}")
                            continue
                        if empty is not None:
                            rec["flat_form"] = "same" if empty == arm.split(":", 1)[1] else f"sibling:{empty}"
                        rec.update(bits=[kw["tier0_bits"], kw["tier1_bits"]], **kernel_dispatch(kernel, kw))
                        break
                    if refused:
                        rec["refused"] = refused
                    print(json.dumps(rec), flush=True)
    mp.undo()


if __name__ == "__main__":
    main()
