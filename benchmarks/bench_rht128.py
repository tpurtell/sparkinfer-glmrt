#!/usr/bin/env python3
"""RHT_128 standalone transform latency versus a same-kernel copy baseline.

Each case times a CUDA graph of ``--launches`` back-to-back launches (warm
L2) for the transform and for ``mode="identity"`` (the same kernel with the
butterfly removed), after checking the output bit-exactly against the FP32
emulation. The delta is the transform's own cost; the identity time is the
launch-plus-traffic floor a fused caller already pays.

    python3 benchmarks/bench_rht128.py [--launches 200] [--samples 9] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import statistics

import torch

from b12x.attention._shared.rht128 import (
    compile_rht128_transform,
    rht128_fp32_emulate,
    rht128_seed,
    rht128_sign_words,
    rht128_signs,
    rht128_transform,
)

# (label, head_dim, heads, in dtype, out dtype, mode)
OPS = (
    ("q fwd", 128, 32, torch.bfloat16, torch.bfloat16, "forward"),
    ("kv fwd", 128, 16, torch.bfloat16, torch.bfloat16, "forward"),
    ("o inv f32", 128, 32, torch.float32, torch.bfloat16, "inverse"),
    ("q fwd", 256, 24, torch.bfloat16, torch.bfloat16, "forward"),
    ("kv fwd", 256, 8, torch.bfloat16, torch.bfloat16, "forward"),
    ("o inv f32", 256, 24, torch.float32, torch.bfloat16, "inverse"),
)
TOKENS = (1, 64, 8192)


def time_graph(fn, launches: int, samples: int) -> float:
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(launches):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 1000.0 / launches)
    del graph
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--launches", type=int, default=200)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    props = torch.cuda.get_device_properties(0)
    print(f"device {props.name} sm_{props.major}{props.minor} SMs={props.multi_processor_count} "
          f"torch {torch.__version__}")
    rows = []
    print(f"{'op':<10} {'D':>4} {'H':>3} {'tokens':>6} {'rht us':>9} {'copy us':>9} {'delta us':>9} {'GB/s':>7}")
    for label, dim, heads, in_dtype, out_dtype, mode in OPS:
        signs = rht128_signs(dim, rht128_seed(0, "k" if mode == "forward" else "v"))
        words = rht128_sign_words(signs).cuda()
        for tokens in TOKENS:
            gen = torch.Generator().manual_seed(tokens + dim)
            x = torch.randn(tokens, heads, dim, generator=gen).to(in_dtype).cuda()
            out = torch.empty(tokens, heads, dim, dtype=out_dtype, device="cuda")
            for m in (mode, "identity"):
                compile_rht128_transform(x, out, words, mode=m)
            rht128_transform(x, out, words, mode=mode)
            torch.cuda.synchronize()
            expected = rht128_fp32_emulate(x.cpu(), signs, inverse=mode == "inverse").to(out_dtype)
            exact = torch.equal(out.cpu().view(torch.int16), expected.view(torch.int16))
            if not exact:
                raise SystemExit(f"output mismatch for {label} D={dim} tokens={tokens}")
            rht = time_graph(lambda: rht128_transform(x, out, words, mode=mode), args.launches, args.samples)
            copy = time_graph(lambda: rht128_transform(x, out, words, mode="identity"),
                              args.launches, args.samples)
            moved = x.numel() * x.element_size() + out.numel() * out.element_size()
            row = dict(op=label, head_dim=dim, heads=heads, tokens=tokens, mode=mode,
                       in_dtype=str(in_dtype), out_dtype=str(out_dtype), exact=exact,
                       rht_us=round(rht, 3), copy_us=round(copy, 3), delta_us=round(rht - copy, 3),
                       rht_gbps=round(moved / rht / 1e3, 1))
            rows.append(row)
            print(f"{label:<10} {dim:>4} {heads:>3} {tokens:>6} {rht:>9.2f} {copy:>9.2f} "
                  f"{rht - copy:>9.2f} {row['rht_gbps']:>7.1f}")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(dict(device=props.name, sm=f"{props.major}{props.minor}", rows=rows), handle, indent=1)


if __name__ == "__main__":
    main()
