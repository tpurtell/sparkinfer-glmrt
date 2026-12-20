#!/usr/bin/env python3
"""FITQ 2.0 lane-mapping microbench (#1036, design #1030 section 3): option C vs option A vs today's MC order.

Every cell compiles one arm per variant (see ``benchmarks/fitq2_lanes``), checks each arm bit for bit against the
CPU oracles (C3 ``tests/_reference/fitq2_trellis.py`` for the 2.0 arms, ``fitq_trellis.py`` for MC) and only then
times the arms in one interleaved CUDA-graph run (L2 evicted before every replay, median of ``--repeats``). A cell
whose variant lands within ``--borderline`` of MC is re-timed to ``--borderline-pairs`` runs (median of medians).

Paths: ``dense`` (A16 decode GEMV, rows 1/8/64), ``routed`` (A16 routed decode, 8-row route blocks), ``prefill``
(routed warp-specialized A16 prefill consumer, FC1 and FC2), ``a8`` (the INT8 ``m16n8k32`` prefill consumer).
Shapes: Qwen4-35B-A3B and GLM-5.3-Flash (#1031 census), TP1.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_fitq_decode import L2Flusher, query_gpu_telemetry, time_interleaved_graphs  # noqa: E402
from benchmarks.fitq2_lanes import cases  # noqa: E402

# [N, K] (outputs, inputs), #1031 census.
DENSE_SHAPES = {
    "q4.linear_attn.in_proj_qkv": (8192, 2048),
    "q4.o_proj": (2048, 4096),
    "glmf.kda.q_proj": (8192, 4096),
    "glmf.kda.o_proj": (4096, 8192),
}
MODELS = {
    "q4": {"experts": 256, "topk": 8, "fc1": (1024, 2048), "fc2": (2048, 512)},
    "glmf": {"experts": 288, "topk": 8, "fc1": (4096, 4096), "fc2": (4096, 2048)},
}
VARIANTS = {"dense": ("mc", "c", "c_il", "a"), "routed": ("mc", "c_i", "c_ii", "a"), "prefill": ("mc", "c_i", "c_ii", "a"),
            "a8": ("mc", "c", "a")}
KINDS = {"dense": ("fq4", "fq6", "plain8"), "routed": ("fq3", "fq4"), "prefill": ("fq3", "fq4", "fq6"),
         "a8": ("fq3", "fq4", "fq6")}


def _arm_label(variant: str, pad: int) -> str:
    return variant if pad == 1 else f"{variant}_pad{pad}"


def copies_for(case, args) -> int:
    """Launches per timed graph: enough weight copies for ``--copy-bytes`` of cold stream (``--max-copies`` cap)."""
    wbytes = case.weight[1].numel() * case.weight[1].element_size()
    return max(1, min(args.max_copies, -(-args.copy_bytes // wbytes)))


def time_cell(arms: dict, flusher, repeats: int, borderline: float, pairs: int, copies: int = 1) -> dict:
    graphs = {name: case.graph(copies) for name, case in arms.items()}

    def timed():
        r = time_interleaved_graphs(graphs, flusher, repeats=repeats)
        for v in r.values():
            for key in ("median_us", "p10_us", "p90_us", "min_us"):
                v[key] /= copies
        return r

    runs = [timed()]
    base = "mc"

    def ratios(rs):
        meds = {n: statistics.median([r[n]["median_us"] for r in rs]) for n in graphs}
        return meds, {n: meds[n] / meds[base] for n in graphs}

    meds, rat = ratios(runs)
    near = [n for n in graphs if n != base and abs(rat[n] - 1.0) <= borderline]
    while near and len(runs) < pairs:
        runs.append(timed())
        meds, rat = ratios(runs)
    out = {}
    for n in graphs:
        out[n] = {"median_us": meds[n], "vs_mc": rat[n], "runs": len(runs), "copies": copies,
                  "run_medians_us": [r[n]["median_us"] for r in runs],
                  "p10_us": runs[0][n]["p10_us"], "p90_us": runs[0][n]["p90_us"]}
    return out


def run_cell(label: dict, check_builders: dict, time_builders: dict, flusher, args, records: list):
    t0 = time.perf_counter()
    rec = dict(label)
    checks, arms = {}, {}
    ok = True
    for name, build in check_builders.items():
        case = build()
        res = case.check()
        res["compile_s"] = round(case.compile_s, 2)
        checks[name] = res
        ok &= res["bitwise"]
        arms[name] = case
    rec["check"] = checks
    if not ok:
        rec["status"] = "check_failed"
        print(f"CHECK FAILED {label}: {checks}", flush=True)
        records.append(rec)
        return
    if args.check_only:
        rec["status"] = "checked"
        records.append(rec)
        print(f"checked {label}", flush=True)
        return
    timed = {name: (time_builders[name](arms[name]) if name in time_builders else arms[name]) for name in arms}
    rec["meta"] = {name: getattr(case, "meta", {}) for name, case in timed.items()}
    copies = copies_for(next(iter(timed.values())), args) if label["path"] in ("dense", "routed") else 1
    rec["timing"] = time_cell(timed, flusher, args.repeats, args.borderline, args.borderline_pairs, copies)
    rec["status"] = "timed"
    rec["wall_s"] = round(time.perf_counter() - t0, 1)
    row = " ".join(f"{n}={v['median_us']:.1f}us({v['vs_mc']:.3f}x{'*' + str(v['runs']) if v['runs'] > 1 else ''})"
                   for n, v in rec["timing"].items())
    print(f"{label} | x{copies} | {row}", flush=True)
    records.append(rec)
    del timed, arms
    torch.cuda.empty_cache()


def dense_cells(args, flusher, records):
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for shape in args.dense_shapes:
        n, k = DENSE_SHAPES[shape]
        for kind in args.kinds or KINDS["dense"]:
            for rows in args.dense_rows:
                builders = {}
                for variant in args.variants or VARIANTS["dense"]:
                    if variant == "c_il" and kind == "plain8":
                        continue  # plain8 lane-order tiles already are one 8-byte load per lane
                    pads = (1, 4) if (variant == "c" and rows > 8) else (1,)
                    for pad in pads:
                        builders[_arm_label(variant, pad)] = (
                            lambda variant=variant, pad=pad: cases.build_dense(
                                kind, variant, n, k, rows, smem_pad=pad, sms=sms, check=True))
                run_cell({"path": "dense", "shape": shape, "n": n, "k": k, "kind": kind, "rows": rows},
                         builders, {}, flusher, args, records)


def routed_cells(args, flusher, records):
    for model in args.models:
        m = MODELS[model]
        for proj in ("fc1", "fc2"):
            n, k = m[proj]
            for kind in args.kinds or KINDS["routed"]:
                for tokens in args.routed_tokens:
                    blocks = min(tokens * m["topk"], m["experts"])
                    chk, tim = {}, {}
                    for variant in args.variants or VARIANTS["routed"]:
                        chk[variant] = (lambda variant=variant: cases.build_routed(
                            kind, variant, min(n, 512), min(k, 1024), 3, 3, check=True))
                        tim[variant] = (lambda c, variant=variant: cases.build_routed(
                            kind, variant, n, k, blocks, 1, check=False, compiled=c.compiled))
                    run_cell({"path": "routed", "model": model, "proj": proj, "n": n, "k": k, "kind": kind,
                              "tokens": tokens, "blocks": blocks}, chk, tim, flusher, args, records)


def prefill_cells(args, flusher, records, a8: bool):
    path = "a8" if a8 else "prefill"
    for model in args.models:
        m = MODELS[model]
        for proj in ("fc1", "fc2"):
            n, k = m[proj]
            for kind in args.kinds or KINDS[path]:
                for tokens in args.prefill_tokens:
                    rows_e, bpe, active = cases.prefill_geometry(tokens, m["experts"], m["topk"])
                    chk, tim = {}, {}
                    for variant in args.variants or VARIANTS[path]:
                        c_rows = 16 * active if bpe == 1 else 64 + 16 * active - 8
                        c_bpe = 1 if bpe == 1 else 2
                        chk[variant] = (lambda variant=variant, c_rows=c_rows, c_bpe=c_bpe: cases.build_prefill(
                            kind, variant, 512, min(k, 1024), 2, c_rows, c_bpe, active, a8=a8, check=True))
                        tim[variant] = (lambda c, variant=variant: cases.build_prefill(
                            kind, variant, n, k, m["experts"], rows_e, bpe, active, a8=a8, check=False,
                            compiled=c.compiled))
                    run_cell({"path": path, "model": model, "proj": proj, "n": n, "k": k, "kind": kind,
                              "tokens": tokens, "rows_per_expert": rows_e, "blocks_per_expert": bpe,
                              "active": active}, chk, tim, flusher, args, records)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paths", default="dense,routed,prefill,a8")
    p.add_argument("--kinds", default="")
    p.add_argument("--variants", default="")
    p.add_argument("--dense-shapes", default=",".join(DENSE_SHAPES))
    p.add_argument("--dense-rows", default="1,8,64")
    p.add_argument("--models", default="q4,glmf")
    p.add_argument("--routed-tokens", default="1,8")
    p.add_argument("--prefill-tokens", default="1024,8192")
    p.add_argument("--repeats", type=int, default=21)
    p.add_argument("--borderline", type=float, default=0.02)
    p.add_argument("--borderline-pairs", type=int, default=3)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--copy-bytes", type=int, default=0,
                   help="dense/routed: launches per timed graph cover this many cold weight bytes (0: one launch)")
    p.add_argument("--max-copies", type=int, default=16)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    split = lambda s: [x for x in s.split(",") if x]
    args.kinds, args.variants = split(args.kinds), split(args.variants)
    args.dense_shapes, args.models = split(args.dense_shapes), split(args.models)
    args.dense_rows = [int(x) for x in split(args.dense_rows)]
    args.routed_tokens = [int(x) for x in split(args.routed_tokens)]
    args.prefill_tokens = [int(x) for x in split(args.prefill_tokens)]

    flusher = L2Flusher()
    flusher.wake_clocks()
    result = {"telemetry_before": query_gpu_telemetry(), "args": vars(args), "cells": []}
    records = result["cells"]
    out = Path(args.out)
    for path in split(args.paths):
        if path == "dense":
            dense_cells(args, flusher, records)
        elif path == "routed":
            routed_cells(args, flusher, records)
        elif path in ("prefill", "a8"):
            prefill_cells(args, flusher, records, path == "a8")
        else:
            raise SystemExit(f"unknown path {path}")
        result["telemetry_after"] = query_gpu_telemetry()
        out.write_text(json.dumps(result, indent=1) + "\n")
    failed = [r for r in records if r["status"] == "check_failed"]
    print(f"cells={len(records)} check_failed={len(failed)} -> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
