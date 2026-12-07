#!/usr/bin/env python3
"""Real-checkpoint SM120 qualification of the Ergo EXL3-K4 coordinator kernels (#237).

Reuses qualify_ergo_exl3_sm121.py (checkpoint access, Reference-anchored decode,
F64 oracles, rank/gather/scatter/expert_partial oracle) and adds the SM120-only
programs: device-grouped ``ergo_exl3_grouped_{2048,4096}`` (TP2/TP1 RTX ranks)
and the coordinator ``ergo_tp_combine_{bf16,fp8,nvfp4}`` (per-expert RMS with
expert_output_norm.scale + route weights).

Modes: oracle | sanitizer | bench (same artifacts as the SM121 harness).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import qualify_ergo_exl3_sm121 as q  # noqa: E402
from qualify_ergo_sm121 import oracle_ergo_tp_combine_canonical  # noqa: E402
from b12x.integration.cuteafd import ergo_exl3_grouped as eg  # noqa: E402
from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot  # noqa: E402

HIDDEN, TOPK, EXPERTS, UNIT, CAP = q.HIDDEN, q.TOPK, q.EXPERTS, q.UNIT, q.CAP
LOCAL = (2048, 4096)
LAYER = q.PIPE_LAYER
GROUPED_T = (1, 17, 64, 512, 2752, 4096)
COMBINE_T = (1, 17, 64, 512)
check, log, metrics, bits_equal = q.check, q.log, q.metrics, q.bits_equal


class Local:
    """Packed TP1/TP2 local ranks for every expert of one layer + grouped programs."""

    def __init__(self, ck, dev, experts_t):
        self.dev = dev
        t0 = time.time()
        self.grouped = {w: eg.compile_ergo_exl3_grouped_aot(width=w, max_rows=CAP) for w in LOCAL}
        self.combine = {f: compile_ergo_tp_combine_aot(format=f) for f in q.FORMATS}
        log(f"compiled grouped+combine in {time.time() - t0:.1f}s")
        self.packs, self.tables = {}, {}
        for world in (1, 2):
            for rank in range(world):
                ps = []
                tab = torch.empty((EXPERTS, 6), dtype=torch.int64)
                for e in range(EXPERTS):
                    P = q.pack_rank(experts_t[e], q.rank_units(world, rank, LAYER, e), dev)
                    for i, k in enumerate(("up_trellis", "up_suh", "up_svh", "down_trellis", "down_suh", "down_svh")):
                        tab[e, i] = P[k].data_ptr()
                    ps.append(P)
                self.packs[(world, rank)] = ps
                self.tables[(world, rank)] = tab.to(dev)
        self.scratch = {}

    def scratch_for(self, w=None, rows=CAP):
        """One grouped scratch set sized for the larger (TP1, 4096) local width."""
        if not self.scratch:
            ext = eg.scratch_extents(4096, CAP)
            self.scratch["all"] = (
                torch.empty(ext["meta"] // 4, dtype=torch.int32, device=self.dev),
                torch.empty(ext["pair_indices"] // 4, dtype=torch.int32, device=self.dev),
                torch.empty(ext["pair_pos"] // 4, dtype=torch.int32, device=self.dev),
                torch.empty(ext["rotated"] // 2, dtype=torch.float16, device=self.dev),
                torch.empty(ext["partial"] // 4, dtype=torch.float32, device=self.dev),
                torch.empty(ext["accum"] // 4, dtype=torch.float32, device=self.dev),
                torch.empty(ext["activation"] // 2, dtype=torch.bfloat16, device=self.dev))
        return self.scratch["all"]

    def run(self, world, rank, x, ids, cta, out=None):
        w = 4096 // world
        T = x.shape[0]
        if out is None:
            out = torch.full((T, TOPK, HIDDEN), float("nan"), dtype=torch.bfloat16, device=self.dev)
        self.grouped[w].launch(x, ids, self.tables[(world, rank)], *self.scratch_for(w, CAP), out,
                               scalars=(T, cta))
        return out


def host_grouped(progs, x, ids, packs, sc, dev):
    """Spark-style gather->rank->scatter for the same packed planes (F32 restored partials)."""
    T = x.shape[0]
    fc2 = torch.full((T, TOPK, HIDDEN), -17.5, dtype=torch.float32, device=dev)
    gathered = torch.empty((T * TOPK, HIDDEN), dtype=torch.bfloat16, device=dev)
    restored = torch.empty((T * TOPK, HIDDEN), dtype=torch.float32, device=dev)
    flat = ids.reshape(-1).cpu()
    for e in torch.unique(flat).tolist():
        if not 0 <= e < EXPERTS:
            continue
        slots = torch.nonzero(flat == e).reshape(-1).to(torch.int32).to(dev)
        P = packs[e]
        width = P["up_trellis"].numel() * 2 // HIDDEN
        n = slots.numel()
        progs.gather.launch(x, slots, gathered, scalars=(n, T, progs.cta))
        q.launch_rank(progs.rank[width], gathered, P, sc, restored, n, progs.cta)
        progs.scatter.launch(restored, slots, fc2, scalars=(n, T, progs.cta))
    return fc2


def ideal_routes(ck, experts_t, x, ids, dev):
    ideal = torch.zeros((x.shape[0], TOPK, HIDDEN), dtype=torch.float64, device=dev)
    idc = ids.cpu()
    for e in sorted(set(idc.reshape(-1).tolist())):
        t = experts_t[e]
        W = q.dense_weights(t, dev)
        s = {k: t[k].to(dev) for k in ("up_suh", "up_svh", "down_suh", "down_svh")}
        rr, kk = torch.nonzero(idc == e, as_tuple=True)
        for a in range(0, rr.numel(), 4096):
            r, k = rr[a:a + 4096].to(dev), kk[a:a + 4096].to(dev)
            ideal[r, k] = q.ideal_f64(x[r], W, s)
        del W
    return ideal


def combine_ref_f64(p, ids, w, out_norm):
    idd = ids.long()
    n = p * torch.rsqrt(p.pow(2).mean(-1, keepdim=True) + q.EPS) * out_norm[idd].double()
    return (n * w.double().unsqueeze(-1)).sum(1)


def run_combine(loc, fmt, regions, ids, w, out_norm, T, region_rows=None, row_map=None):
    dev = loc.dev
    region_rows = T if region_rows is None else region_rows
    if row_map is None:
        row_map = torch.arange(T, dtype=torch.int32, device=dev)
    table = torch.tensor([r.data_ptr() for r in regions], dtype=torch.int64, device=dev)
    out = torch.full((T, HIDDEN), -3.0, dtype=torch.bfloat16, device=dev)
    loc.combine[fmt].launch(table, row_map, ids.to(torch.int32), w, out_norm, out,
                            scalars=(len(regions), region_rows, T))
    return out


def run_oracle(ck, out_dir):
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    # 1) Shared ergo_exl3 family (rank/gather/scatter/expert_partial) via the SM121 harness.
    res = q.run_oracle(ck, out_dir)
    progs = q.Programs()
    res["sm120"] = {"grouped": {}, "combine": {}}
    x, d = q.real_inputs(ck, LAYER)
    x = x.to(dev)
    ids_full, w_full = q.route(x.float().cpu(), d)
    ids_full, w_full = ids_full.to(dev), w_full.to(dev)
    out_norm = d["out_norm"].to(dev)
    log("loading all 256 experts of layer", LAYER)
    experts_t = q.load_layer_experts(ck, LAYER, range(EXPERTS), dev)
    loc = Local(ck, dev, experts_t)
    sc = q.SharedScratch(progs, CAP, dev)
    tmax = max(GROUPED_T)
    ideal = ideal_routes(ck, experts_t, x[:tmax], ids_full[:tmax], dev)
    token0 = {}
    for T in GROUPED_T:
        ids = ids_full[:T]
        entry = {}
        for world in (1, 2):
            total = torch.zeros((T, TOPK, HIDDEN), dtype=torch.float64, device=dev)
            for rank in range(world):
                g = loc.run(world, rank, x[:T], ids, progs.cta)
                torch.cuda.synchronize()
                check(torch.isfinite(g.float()).all(), f"grouped TP{world} r{rank} T={T} non-finite/unwritten")
                g2 = loc.run(world, rank, x[:T], ids, progs.cta)
                torch.cuda.synchronize()
                check(bits_equal(g, g2), f"grouped TP{world} r{rank} T={T} not deterministic")
                hg = host_grouped(progs, x[:T], ids, loc.packs[(world, rank)], sc, dev)
                check(bits_equal(g, hg.bfloat16()), f"grouped TP{world} r{rank} T={T} != host gather/rank/scatter")
                token0.setdefault((world, rank), []).append(g[0].clone())
                total += g.double()
            m = metrics(total, ideal[:T])
            check(m["cos_min"] > 0.999, f"grouped TP{world} T={T} vs F64 ideal {m}")
            entry[f"tp{world}"] = m
            entry[f"tp{world}_layer"] = metrics(combine_ref_f64(total, ids, w_full[:T], out_norm),
                                                combine_ref_f64(ideal[:T], ids, w_full[:T], out_norm))
        res["sm120"]["grouped"][T] = entry
        log(f"grouped T={T}: TP1 cos_min={entry['tp1']['cos_min']} TP2 cos_min={entry['tp2']['cos_min']} "
            f"layer TP2 cos={entry['tp2_layer']['cos']}")
    for key, outs in token0.items():
        for o in outs[1:]:
            check(bits_equal(o, outs[0]), f"grouped {key} token0 changes with T")
    res["sm120"]["grouped_token0_bitwise_across_T"] = list(GROUPED_T)
    # Masked slots and CTA invariance at T=64.
    T = 64
    ids = ids_full[:T].clone()
    ref = {w: loc.run(4096 // w, 0, x[:T], ids, progs.cta) for w in LOCAL}
    masked = ids.clone()
    masked[0, 0], masked[5, 3], masked[9, 7] = -1, EXPERTS, 999
    for w in LOCAL:
        for cta in (37, progs.cta):
            o = loc.run(4096 // w, 0, x[:T], masked, cta)
            torch.cuda.synchronize()
            bad = (masked < 0) | (masked >= EXPERTS)
            check((o[bad].float() == 0).all(), f"grouped w{w} masked slot not zero")
            check(bits_equal(o[~bad], ref[w][~bad]), f"grouped w{w} cta={cta} valid slots changed")
    res["sm120"]["grouped_masked_and_cta"] = "bitwise"
    # 2) ergo_tp_combine: TP2 grouped BF16 regions, and TP6 Spark expert_partial wire regions.
    for T in COMBINE_T:
        ids, w = ids_full[:T], w_full[:T]
        ref_layer = combine_ref_f64(ideal[:T], ids, w, out_norm)
        entry = {}
        grouped_regions = [loc.run(2, r, x[:T], ids, progs.cta) for r in range(2)]
        spark = {f: [] for f in q.FORMATS}
        packs = {}
        svh_dummy = torch.zeros((EXPERTS, HIDDEN), dtype=torch.float16, device=dev)
        emap = torch.arange(EXPERTS, dtype=torch.int32, device=dev)
        for rank in range(6):
            fc2, gathered, restored, calls = q.pipeline_rank(progs, x[:T], ids, experts_t, 6, rank, LAYER,
                                                             packs, sc, T, dev)
            q.run_calls(progs, x[:T], fc2, gathered, restored, calls, sc, T)
            for f in q.FORMATS:
                spark[f].append(q.run_partial(progs, f, fc2, ids, T, dev, svh_dummy, emap))
        del packs
        cases = [("tp2_grouped_bf16", "bf16", grouped_regions)] + [(f"tp6_spark_{f}", f, spark[f]) for f in q.FORMATS]
        for name, f, regions in cases:
            out = run_combine(loc, f, regions, ids, w, out_norm, T)
            torch.cuda.synchronize()
            decoded = [q.decode_wire_torch(r, f, HIDDEN).float() for r in regions]
            tree, _ = oracle_ergo_tp_combine_canonical(decoded, out_norm, ids.long(), w)
            check(bits_equal(out, tree), f"combine {name} T={T} != canonical tree")
            entry[name] = metrics(out, ref_layer)
        # Discontiguous region map (reversed, one 0xFFFFFFFF sentinel) on the TP2 BF16 case.
        if T >= 17:
            rmap = torch.arange(T - 1, -1, -1, dtype=torch.int32, device=dev)
            rmap[3] = -1
            regions = [r.flip(0).contiguous() for r in grouped_regions]
            out = run_combine(loc, "bf16", regions, ids, w, out_norm, T, row_map=rmap)
            full = run_combine(loc, "bf16", grouped_regions, ids, w, out_norm, T)
            torch.cuda.synchronize()
            skipped = T - 1 - 3
            keep = torch.ones(T, dtype=torch.bool, device=dev)
            keep[skipped] = False
            check(bits_equal(out[keep], full[keep]) and (out[skipped].float() == -3.0).all(),
                  f"combine T={T} reversed/sentinel region map")
        res["sm120"]["combine"][T] = entry
        log(f"combine T={T}: " + " ".join(f"{k} cos={v['cos']}" for k, v in entry.items()))
    run_graph(loc, x, ids_full, w_full, out_norm, progs, res, dev)
    (out_dir / "oracle_sm120.json").write_text(json.dumps(res, indent=1, default=str))
    log("SM120 ORACLE PASS")


def run_graph(loc, x, ids_full, w_full, out_norm, progs, res, dev):
    from b12x._lib.runtime_control import kernel_resolution_guard
    T = 64
    xin = x[:T].clone()
    ids, w = ids_full[:T].clone(), w_full[:T].clone()
    regions = [torch.empty((T, TOPK, HIDDEN), dtype=torch.bfloat16, device=dev) for _ in range(2)]
    table = torch.tensor([r.data_ptr() for r in regions], dtype=torch.int64, device=dev)
    row_map = torch.arange(T, dtype=torch.int32, device=dev)
    out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    loc.scratch_for()
    stream = torch.cuda.Stream()

    def body():
        for r in range(2):
            loc.grouped[2048].launch(xin, ids, loc.tables[(2, r)], *loc.scratch_for(2048, CAP), regions[r],
                                     scalars=(T, progs.cta))
        loc.combine["bf16"].launch(table, row_map, ids, w, out_norm, out, scalars=(2, T, T))
    with torch.cuda.stream(stream):
        body()
    stream.synchronize()
    with kernel_resolution_guard("ergo237_exl3_sm120_graph"):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            body()
        stream.synchronize()
        for step in range(4):
            xin.copy_(x[T * (step + 1):T * (step + 2)])
            ids.copy_(ids_full[T * (step + 1):T * (step + 2)])
            w.copy_(w_full[T * (step + 1):T * (step + 2)])
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats().get("allocation.all.allocated", 0)
            with torch.cuda.stream(stream):
                g.replay()
            stream.synchronize()
            check(torch.cuda.memory_stats().get("allocation.all.allocated", 0) == before, "graph replay allocated")
            go = out.clone()
            with torch.cuda.stream(stream):
                body()
            stream.synchronize()
            check(bits_equal(go, out), f"graph != eager step {step}")
    res["sm120"]["graph"] = dict(T=T, programs="grouped_2048 x2 + ergo_tp_combine_bf16", replays=4,
                                 bitwise_graph_eq_eager=True, replay_allocs=0, routing_changes_per_replay=True)
    log("graph: grouped x2 + combine, 4 replays with new x/ids/weights bitwise == eager, 0 allocs")


def run_sanitizer(ck, tool):
    dev = torch.device("cuda")
    q.run_sanitizer(ck, tool)
    progs = q.Programs()
    x, d = q.real_inputs(ck, LAYER, 64)
    x = x.to(dev)
    ids_full, w_full = q.route(x.float().cpu(), d)
    ids_full, w_full = ids_full.to(dev), w_full.to(dev)
    out_norm = d["out_norm"].to(dev)
    experts_t = q.load_layer_experts(ck, LAYER, range(EXPERTS), dev)
    loc = Local(ck, dev, experts_t)
    n = 0
    for T in (1, 17, 64):
        ids = ids_full[:T].clone()
        if T >= 17:
            ids[0, 0], ids[5, 3], ids[9, 7] = -1, EXPERTS, 999
        for world in (1, 2):
            for rank in range(world):
                for cta in (37, progs.cta):
                    loc.run(world, rank, x[:T], ids, cta)
                    n += 1
        regions = [loc.run(2, r, x[:T], ids, progs.cta) for r in range(2)]
        rmap = torch.arange(T, dtype=torch.int32, device=dev)
        if T >= 17:
            rmap[2] = -1
        run_combine(loc, "bf16", regions, ids, w_full[:T], out_norm, T, row_map=rmap)
        for f in ("fp8", "nvfp4"):
            stride = q.partial_row_bytes(HIDDEN, f)
            wire = [q.encode_wire_exact(r.float(), f) for r in regions]
            check(wire[0].shape[-1] == stride, "wire stride")
            run_combine(loc, f, wire, ids, w_full[:T], out_norm, T, row_map=rmap)
        n += 4
    torch.cuda.synchronize()
    log(f"SM120 SANITIZER WORKLOAD DONE tool={tool} launches={n} (+ shared ergo_exl3 workload)")


def run_bench(ck, out_dir):
    dev = torch.device("cuda")
    progs = q.Programs()
    x, d = q.real_inputs(ck, LAYER)
    x = x.to(dev)
    ids_full, w_full = q.route(x.float().cpu(), d)
    ids_full, w_full = ids_full.to(dev), w_full.to(dev)
    out_norm = d["out_norm"].to(dev)
    experts_t = q.load_layer_experts(ck, LAYER, range(EXPERTS), dev)
    loc = Local(ck, dev, experts_t)
    res = dict(meta=dict(gpu_start=q.query_gpu_telemetry(), cta_limit=progs.cta,
                         note="standalone timing on maxq (RTX PRO 6000 Max-Q); not a perf A/B"),
               grouped={}, combine={}, rank={})
    for T in q.LAYER_TOKENS:
        ids = ids_full[:T]
        row = {}
        for w in LOCAL:
            o = torch.empty((T, TOPK, HIDDEN), dtype=torch.bfloat16, device=dev)
            r = q.timed(lambda: loc.run(4096 // w, 0, x[:T], ids, progs.cta, out=o))
            tel = q.query_gpu_telemetry()
            row[w] = dict(us=round(r["median_us"], 1), us_per_token=round(r["median_us"] / T, 2),
                          p10=round(r["p10_us"], 1), p90=round(r["p90_us"], 1),
                          sm_mhz=tel.get("clocks.current.sm"), temp=tel.get("temperature.gpu"),
                          power=tel.get("power.draw"), throttle=tel.get("clocks_event_reasons.active"))
        res["grouped"][T] = row
        log(f"grouped T={T}: w2048 {row[2048]['us']} us, w4096 {row[4096]['us']} us thr={row[4096]['throttle']}")
        if T <= 4096:
            regions = {2: [loc.run(2, r, x[:T], ids, progs.cta) for r in range(2)]}
            crow = {}
            for f, ranks in (("bf16", 2), ("fp8", 6), ("nvfp4", 6)):
                enc = regions[2] if f == "bf16" else [q.encode_wire_exact(g.float(), f) for g in regions[2]]
                base = [enc[r % 2] for r in range(ranks)]
                table = torch.tensor([b.data_ptr() for b in base], dtype=torch.int64, device=dev)
                rmap = torch.arange(T, dtype=torch.int32, device=dev)
                out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
                fn = lambda: loc.combine[f].launch(table, rmap, ids, w_full[:T], out_norm, out,
                                                   scalars=(ranks, T, T))
                r = q.timed(fn)
                crow[f"{f}_r{ranks}"] = round(r["median_us"], 1)
            res["combine"][T] = crow
            log(f"combine T={T}: {crow}")
    # Per-expert rank curves for the shared programs (one rotating set of 16 experts).
    sc = q.SharedScratch(progs, CAP, dev)
    out = torch.empty((CAP, HIDDEN), dtype=torch.float32, device=dev)
    for w in q.WIDTHS:
        packs = [q.pack_rank(experts_t[e], tuple(range(w // UNIT)), dev) for e in range(0, 256, 16)]
        curve = []
        for m in (1, 8, 64, 256, 1024, 2752, 4096):
            k = len(packs) if m <= 512 else 4
            r = q.timed(lambda: [q.launch_rank(progs.rank[w], x, P, sc, out, m, progs.cta) for P in packs[:k]])
            curve.append(dict(rows=m, us=round(r["median_us"] / k, 2)))
        res["rank"][w] = curve
        log(f"rank w={w}: " + " ".join(f"{c['rows']}:{c['us']}" for c in curve))
        del packs
    res["meta"]["gpu_end"] = q.query_gpu_telemetry()
    (out_dir / "bench_sm120.json").write_text(json.dumps(res, indent=1, default=str))
    log("SM120 BENCH DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("oracle", "sanitizer", "bench"))
    ap.add_argument("--snap", default=os.environ.get("ERGO_EXL3_CHECKPOINT", q.SNAP))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sanitizer-tag", default="memcheck")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    check(torch.cuda.get_device_capability() == (12, 0), "requires SM120")
    ck = q.Ckpt(a.snap)
    if a.mode == "oracle":
        run_oracle(ck, out)
    elif a.mode == "sanitizer":
        run_sanitizer(ck, a.sanitizer_tag)
    else:
        run_bench(ck, out)


if __name__ == "__main__":
    main()
