"""SM120 timing of the Ergo TP6 coordinator combines per grouped prefill wave (CuteAFD #804).

Times ``ergo_tp_combine`` for i8 (the production 8-CTA cluster reader) against the i6
combine, over the same rows: ``region_rows`` rows of 8 routes from 6 Spark ranks. Records
are arbitrary bytes with sane scales (the timing does not depend on the values).
"""
from __future__ import annotations

import argparse
import json
import statistics

import torch

WIDTH, TOPK, EXPERTS, RANKS = 8192, 8, 256, 6


def _time(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) for s, e in zip(starts, ends)]


def _records(fmt, region_rows, stride, gen):
    raw = torch.randint(0, 256, (RANKS, region_rows, TOPK, stride), dtype=torch.uint8, generator=gen)
    if fmt == "i6":
        scales = slice(WIDTH * 6 // 8, WIDTH * 6 // 8 + WIDTH // 32)
        raw[..., scales] = torch.randint(64, 128, raw[..., scales].shape, dtype=torch.uint8, generator=gen)
        trailer = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).view(torch.uint8)
        raw[..., -16:] = trailer
    else:  # i8: FP16 scales of 2^-7
        scales = raw[..., WIDTH:WIDTH + WIDTH // 32].view(torch.float16)
        scales.fill_(2.0 ** -7)
    return raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--region-rows", type=int, nargs="+", default=[2752])
    p.add_argument("--formats", nargs="+", default=["i8", "i6"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot

    dev = torch.device("cuda")
    print("device", torch.cuda.get_device_name(), "sms", torch.cuda.get_device_properties(dev).multi_processor_count)
    gen = torch.Generator().manual_seed(804)
    scale = (torch.rand(EXPERTS, WIDTH, generator=gen) + 0.5).to(dev)
    # The same routes and weights for every format (scale reads depend on them).
    routes = {}
    for region_rows in args.region_rows:
        routes[region_rows] = (torch.randint(0, EXPERTS, (region_rows, TOPK), dtype=torch.int32, generator=gen).to(dev),
                               torch.rand(region_rows, TOPK, generator=gen).to(dev))
    for fmt in args.formats:
        program = compile_ergo_tp_combine_aot(format=fmt)
        stride = {"i8": WIDTH + WIDTH // 32 + WIDTH // 64, "i6": 6416}[fmt]
        for region_rows in args.region_rows:
            records = _records(fmt, region_rows, stride, gen).to(dev)
            regions = torch.tensor([records[r].data_ptr() for r in range(RANKS)], dtype=torch.int64, device=dev)
            row_map = torch.arange(region_rows, dtype=torch.int32, device=dev).view(torch.uint32)
            ids, weights = routes[region_rows]
            out = torch.empty(region_rows, WIDTH, dtype=torch.bfloat16, device=dev)

            def call():
                program.launch(regions, row_map, ids.view(torch.uint32), weights, scale, out,
                               scalars=[RANKS, region_rows, region_rows])

            times = _time(call, args.warmup, args.iters)
            med = statistics.median(times)
            moved = records.numel() + out.numel() * 2
            print(json.dumps(dict(format=fmt, region_rows=region_rows, median_ms=round(med, 4),
                                  min_ms=round(min(times), 4), gbps=round(moved / med / 1e6, 1))), flush=True)


if __name__ == "__main__":
    main()
