#!/usr/bin/env python3
"""Time the LFM3 dense NVFP4 W4A4 FFN: exact program (``rows``) vs ``*d_live_rows`` program.

One CUDA graph per arm and row count chains ``--layers`` launches, each over its own
weight copy (a decode step's FFN layers, so weights stream from DRAM, not L2). Arms
are replayed interleaved (ABBA order); the reported time is the median graph time
divided by the layer count. ``live`` runs the live program at bucket = live = rows.
Correctness (bitwise live vs exact rows) is checked before timing.
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot


def _weights(g, device, gen, layers: int):
    h, i, e = g.hidden, g.slice, g.experts

    def operand(rows: int, k: int, in_scale: float):
        w = torch.randint(0, 256, (e, rows, k // 2), device=device, generator=gen, dtype=torch.int32).to(torch.uint8)
        exp = torch.randint(4, 11, (e, rows, k // 16), device=device, generator=gen, dtype=torch.int32)
        man = torch.randint(0, 8, (e, rows, k // 16), device=device, generator=gen, dtype=torch.int32)
        sf = (exp * 8 + man).to(torch.uint8)
        alpha = (torch.rand(e, device=device, generator=gen) * 4e-3 + 1e-3).float()
        inscale = torch.full((e,), in_scale, device=device, dtype=torch.float32)
        return w.contiguous(), torch.cat([sf.flatten(), alpha.view(torch.uint8), inscale.view(torch.uint8)]).contiguous()

    out = []
    for _ in range(layers):
        w1, s1 = operand(i, h, 5.0 / (6.0 * 448.0))
        w3, s3 = operand(i, h, 5.0 / (6.0 * 448.0))
        w2, s2 = operand(h, i, 40.0 / (6.0 * 448.0))
        out.append((w1, s1, w3, s3, w2, s2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--rows", default="1,16,32,64")
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--reps", type=int, default=41)
    ap.add_argument("--max-rows", type=int, default=64)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(322)
    g = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(args.world)
    exact = compile_fp8_moe_aot(g=g, route="stream", max_rows=args.max_rows, wire=False, live_rows=False)
    live = compile_fp8_moe_aot(g=g, route="stream", max_rows=args.max_rows, wire=False, live_rows=True)
    layers = _weights(g, device, gen, args.layers)
    rows_list = [int(r) for r in args.rows.split(",")]
    top = max(rows_list)
    x = (torch.randn(top, g.hidden, generator=gen, device=device) * 0.9).bfloat16()
    ids = torch.zeros((top, 1), dtype=torch.int32, device=device)
    wts = torch.ones((top, 1), dtype=torch.float32, device=device)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    results = {"tag": args.tag, "world": args.world, "layers": args.layers, "reps": args.reps,
               "device": torch.cuda.get_device_name(), "sms": torch.cuda.get_device_properties(0).multi_processor_count,
               "rows": {}}
    stream = torch.cuda.Stream(device=device)
    for rows in rows_list:
        out_e = torch.empty((rows, g.hidden), dtype=torch.bfloat16, device=device)
        out_l = torch.empty_like(out_e)
        sc_e = torch.empty(int(exact.scratch_bytes(rows)["scratch"]), dtype=torch.uint8, device=device)
        sc_l = torch.empty(int(live.scratch_bytes(rows)["scratch"]), dtype=torch.uint8, device=device)
        xr, ir, wr = x[:rows].contiguous(), ids[:rows].contiguous(), wts[:rows].contiguous()
        d_live.fill_(rows)

        def run_exact():
            for w in layers:
                exact.launch(xr, ir, wr, *w, out_e, sc_e, scalars=(rows,))

        def run_live():
            for w in layers:
                live.launch(xr, ir, wr, *w, out_l, sc_l, d_live, scalars=(rows,))

        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run_exact()
            run_live()
        stream.synchronize()
        bitwise = bool(torch.equal(out_e.view(torch.uint16), out_l.view(torch.uint16)))
        graphs = {}
        with kernel_resolution_guard("lfm3 live ffn bench"):
            for name, fn in (("exact", run_exact), ("live", run_live)):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    fn()
                graphs[name] = graph
        stream.synchronize()
        times = {name: [] for name in graphs}
        for name in graphs:
            for _ in range(3):
                graphs[name].replay()
        torch.cuda.synchronize()
        for rep in range(args.reps):
            order = ["exact", "live"] if rep % 2 == 0 else ["live", "exact"]
            for name in order:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graphs[name].replay()
                end.record()
                end.synchronize()
                times[name].append(start.elapsed_time(end) * 1000.0 / args.layers)
        med = {name: statistics.median(v) for name, v in times.items()}
        results["rows"][rows] = {
            "bitwise_live_eq_exact": bitwise,
            "exact_us_per_layer": round(med["exact"], 3),
            "live_us_per_layer": round(med["live"], 3),
            "live_over_exact": round(med["live"] / med["exact"], 4),
            "exact_p10_p90": [round(sorted(times["exact"])[len(times["exact"]) // 10], 3),
                              round(sorted(times["exact"])[-1 - len(times["exact"]) // 10], 3)],
            "live_p10_p90": [round(sorted(times["live"])[len(times["live"]) // 10], 3),
                             round(sorted(times["live"])[-1 - len(times["live"]) // 10], 3)],
        }
        print(json.dumps({rows: results["rows"][rows]}), flush=True)
    print("RESULT " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
