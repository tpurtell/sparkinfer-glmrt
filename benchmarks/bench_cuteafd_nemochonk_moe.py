"""L2-cold warmed row curves for NemoChonk (Mistral Large 5) MXFP4 W4A8 clamped_relu2 MoE.

Measures real CuteAFD AOT ``stream`` programs (``compile_fp8_moe_aot``) for Nano-95B
(``H=768, I=4096, E=512, top_k=10``) and Flash-422B (``H=1536, I=7168, E=512, top_k=10``),
with guaranteed L2-cold DRAM timing:
- Flushes L2 with a 256 MiB device tensor before every timed sample.
- Rotates disjoint expert-ID sets across samples (e.g. 51 disjoint top-10 sets at ``m1``)
  so consecutive samples never reuse L2-resident expert weights.
- Runs an oracle correctness check (finite, nonzero, cosine >= 0.9999) before timing.
- Records command, commit, GPU name/SM/clocks/power/throttle state, raw p10/median/p90 us,
  weight GB/s, and effective TFLOP/s.

Example:
    python benchmarks/bench_cuteafd_nemochonk_moe.py --family nemochonk_nano --tp 1 --rows 1,16,64,128,4096
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import json
import platform
import subprocess
import sys
import time

import torch


def _with_slice(g, width: int):
    @dataclass(frozen=True)
    class ExactSlice(type(g)):
        width: int = 0

        @property
        def slice(self):
            return self.width

    return ExactSlice(**{f.name: getattr(g, f.name) for f in fields(g)}, width=width)


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _gpu_telemetry() -> dict[str, str]:
    fields_q = [
        "name",
        "uuid",
        "pstate",
        "clocks.sm",
        "clocks.mem",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "clocks_event_reasons.active",
    ]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + ",".join(fields_q), "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return dict(zip(fields_q, parts))
    except Exception:
        return {}


def _make_weights(g, seed: int):
    from b12x.integration.cuteafd._mxfp4_down_a8_plan import mxfp4_scale_row_bytes

    gen = torch.Generator(device="cuda").manual_seed(seed)
    h, i, e = g.hidden, g.slice, g.experts
    w3 = torch.randint(0, 256, (e, i, h // 2), device="cuda", generator=gen, dtype=torch.int32).to(torch.uint8)
    s3 = torch.randint(121, 126, (e, i, mxfp4_scale_row_bytes(h)), device="cuda", generator=gen, dtype=torch.int32).to(
        torch.uint8
    )
    w2 = torch.randint(0, 256, (e, h, i // 2), device="cuda", generator=gen, dtype=torch.int32).to(torch.uint8)
    s2 = torch.randint(121, 126, (e, h, mxfp4_scale_row_bytes(i)), device="cuda", generator=gen, dtype=torch.int32).to(
        torch.uint8
    )
    unused = torch.empty(0, device="cuda", dtype=torch.uint8)
    return unused, unused, w3.contiguous(), s3.contiguous(), w2.contiguous(), s2.contiguous()


def _make_wire(x_bf16: torch.Tensor) -> torch.Tensor:
    y = x_bf16.float().reshape(x_bf16.shape[0], x_bf16.shape[1] // 32, 32)
    amax_div = y.abs().amax(dim=-1) * (1.0 / 448.0)
    bits = amax_div.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    e8m0 = torch.clamp(exp + ((mant != 0) & ((exp != 0) | (mant > 0x400000))).to(torch.int32), max=254)
    inv = torch.where(e8m0 == 0, torch.zeros_like(amax_div), ((254 - e8m0) << 23).view(torch.float32))
    q = (y * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(x_bf16.shape)
    return torch.cat([q.view(torch.uint8), e8m0.to(torch.uint8)], dim=1).contiguous()


def _rotating_routes(rows: int, g, rotations: int, seed: int) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Build ``rotations`` route-ID tensors using disjoint expert slices when ``rows * k < E``."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    e, k = g.experts, g.top_k
    ids_bank: list[torch.Tensor] = []
    pairs = rows * k
    if pairs <= e:
        stride = pairs
        for r in range(rotations):
            base = (r * stride) % e
            seq = (torch.arange(pairs, device="cuda", dtype=torch.int32) + base) % e
            ids_bank.append(seq.view(rows, k).contiguous())
    else:
        for r in range(rotations):
            g_r = torch.Generator(device="cuda").manual_seed(seed + 997 * r)
            scores = torch.rand((rows, e), device="cuda", generator=g_r)
            ids_bank.append(scores.topk(k, dim=-1).indices.int().contiguous())
    w = torch.rand((rows, k), device="cuda", generator=gen) + 0.05
    w = (w / w.sum(dim=-1, keepdim=True) * 3.16).float().contiguous()
    return ids_bank, w


def _verify_correctness(g, weights, wire: bool) -> dict[str, float]:
    """Gate timing on finite, nonzero, oracle-accurate execution."""
    from b12x.integration.cuteafd.fp8_moe import compile_fp8_moe_aot, fp8_moe_scratch_bytes

    torch.backends.cuda.matmul.allow_tf32 = False
    rows = 8
    gen = torch.Generator(device="cuda").manual_seed(42)
    x_bf16 = (torch.randn((rows, g.hidden), device="cuda", generator=gen) * 0.5).bfloat16()
    src = _make_wire(x_bf16) if wire else x_bf16
    ids = torch.rand((rows, g.experts), device="cuda", generator=gen).topk(g.top_k, dim=-1).indices.int().contiguous()
    rw = torch.full((rows, g.top_k), 3.16 / g.top_k, device="cuda", dtype=torch.float32)

    prog = compile_fp8_moe_aot(g, route="auto", max_rows=16, wire=wire)
    out = torch.full((rows, g.hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
    scratch = torch.full((fp8_moe_scratch_bytes(g, "auto", 16, wire, max_rows=16),), 0xFF, device="cuda", dtype=torch.uint8)
    prog.launch(src, ids, rw, *weights, out, scratch, scalars=(rows,))
    torch.cuda.synchronize()

    assert torch.isfinite(out).all(), "non-finite MoE output during pre-benchmark gate"
    assert out.count_nonzero() > 0, "all-zero MoE output during pre-benchmark gate"

    # Independent Torch reference parity on the exact same inputs.
    from tests.integration.test_cuteafd_nemochonk_moe import (
        ref_dequantize_mxfp8_activations,
        ref_dequantize_mxfp8_wire,
        ref_nemochonk_moe_w4a8,
    )

    _, _, w3, s3, w2, s2 = weights
    x_eff = ref_dequantize_mxfp8_wire(src, g.hidden) if wire else ref_dequantize_mxfp8_activations(x_bf16)
    expected = ref_nemochonk_moe_w4a8(x_eff, ids, rw, w3, s3, w2, s2, clamp_scale=16.0)
    a, b = out.float(), expected.float()
    cos = float((a * b).sum() / (a.norm() * b.norm()))
    assert cos >= 0.9999, f"pre-benchmark oracle gate failed: cos={cos:.6f}"
    return {"gate_cos": cos, "gate_rows": rows}


def _bench_row_count(g, weights, rows: int, capacity: int, wire: bool, samples: int, use_graph: bool, flush: torch.Tensor):
    from b12x.integration.cuteafd.fp8_moe import compile_fp8_moe_aot, fp8_moe_scratch_bytes

    prog = compile_fp8_moe_aot(g, route="auto", max_rows=capacity, wire=wire)
    gen = torch.Generator(device="cuda").manual_seed(1000 + rows)
    x_bf16 = (torch.randn((rows, g.hidden), device="cuda", generator=gen) * 0.5).bfloat16()
    src = _make_wire(x_bf16) if wire else x_bf16
    rotations = max(samples, 16)
    ids_bank, rw = _rotating_routes(rows, g, rotations, seed=2000 + rows)
    ids_live = ids_bank[0].clone()
    out = torch.empty((rows, g.hidden), device="cuda", dtype=torch.bfloat16)
    scratch = torch.empty(
        fp8_moe_scratch_bytes(g, "auto", capacity, wire, max_rows=capacity), device="cuda", dtype=torch.uint8
    )

    # Untimed warmup.
    prog.launch(src, ids_live, rw, *weights, out, scratch, scalars=(rows,))
    torch.cuda.synchronize()

    graph = None
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog.launch(src, ids_live, rw, *weights, out, scratch, scalars=(rows,))
        torch.cuda.synchronize()

    raw_us: list[float] = []
    touched_counts: list[int] = []
    for s in range(samples):
        ids_cur = ids_bank[s % len(ids_bank)]
        touched_counts.append(int(ids_cur.unique().numel()))
        if graph is not None:
            ids_live.copy_(ids_cur)
        flush.max()
        torch.cuda._sleep(3_000_000)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        if graph is not None:
            graph.replay()
        else:
            prog.launch(src, ids_cur, rw, *weights, out, scratch, scalars=(rows,))
        end.record()
        end.synchronize()
        raw_us.append(start.elapsed_time(end) * 1000.0)

    raw_sorted = sorted(raw_us)
    med = raw_sorted[len(raw_sorted) // 2]
    p10 = raw_sorted[max(0, int(0.1 * (len(raw_sorted) - 1)))]
    p90 = raw_sorted[min(len(raw_sorted) - 1, int(0.9 * (len(raw_sorted) - 1)))]
    touched_med = sorted(touched_counts)[len(touched_counts) // 2]

    _, _, w3, s3, w2, s2 = weights
    bytes_per_expert = sum(int(t.numel() * t.element_size()) for t in (w3, s3, w2, s2)) / g.experts
    weight_bytes = bytes_per_expert * touched_med
    weight_gbps = weight_bytes / (med * 1e-6) / 1e9
    # Two ungated projections (FC1: H->I, FC2: I->H): 4 * H * I FLOPs per routed pair.
    flops = 4.0 * rows * g.top_k * g.hidden * g.slice
    tflops = flops / (med * 1e-6) / 1e12
    return {
        "rows": rows,
        "capacity": capacity,
        "touched_experts": touched_med,
        "bytes_per_expert": int(bytes_per_expert),
        "weight_bytes": int(weight_bytes),
        "median_us": med,
        "p10_us": p10,
        "p90_us": p90,
        "us_per_row": med / rows,
        "weight_gbps": weight_gbps,
        "tflops": tflops,
        "samples_us": raw_us,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=("nemochonk_nano", "nemochonk_flash"), default="nemochonk_nano")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--exact-slice", type=int, default=None)
    p.add_argument("--rows", default="1,16,64,128,4096")
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--no-wire", action="store_true")
    p.add_argument("--graph", action="store_true", help="Time CUDA-graph replay with L2 flush & rotating IDs")
    p.add_argument("--json", default=None)
    args = p.parse_args()

    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES

    g = GEOMETRIES[args.family].with_tp(args.tp)
    if args.exact_slice is not None:
        g = _with_slice(g, args.exact_slice)
    wire = not args.no_wire

    dev = torch.cuda.get_device_properties(0)
    tele_before = _gpu_telemetry()
    commit = _git_head()
    print(f"cmd    : {' '.join(sys.argv)}")
    print(f"commit : {commit}")
    print(f"device : {dev.name} sm_{dev.major}{dev.minor} ({dev.multi_processor_count} SMs) @ {platform.node()}")
    if tele_before:
        print(f"before : {tele_before}")
    print(
        f"config : {args.family} tp{args.tp} H={g.hidden} I_slice={g.slice} E={g.experts} k={g.top_k} "
        f"wire={wire} graph={args.graph} L2_flush=256MiB+rotating_ids"
    )

    weights = _make_weights(g, seed=7)
    gate = _verify_correctness(g, weights, wire=wire)
    print(f"oracle : PASS (rows={gate['gate_rows']} cos={gate['gate_cos']:.6f})")

    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    row_list = [int(r) for r in args.rows.split(",")]

    print(
        f"{'rows':>6} {'cap':>6} {'exp':>5} {'W MB':>8} {'med us':>10} {'p10':>9} {'p90':>9} "
        f"{'us/row':>8} {'W GB/s':>8} {'TF/s':>7}"
    )
    results = []
    for rows in row_list:
        cap = 1 if rows == 1 else 16 if rows <= 16 else 64 if rows <= 64 else 128 if rows <= 128 else rows
        res = _bench_row_count(g, weights, rows, cap, wire, args.samples, args.graph, flush)
        results.append(res)
        print(
            f"{res['rows']:>6} {res['capacity']:>6} {res['touched_experts']:>5} "
            f"{res['weight_bytes'] / 1e6:>8.2f} {res['median_us']:>10.1f} {res['p10_us']:>9.1f} "
            f"{res['p90_us']:>9.1f} {res['us_per_row']:>8.3f} {res['weight_gbps']:>8.1f} {res['tflops']:>7.2f}"
        )

    tele_after = _gpu_telemetry()
    if tele_after:
        print(f"after  : {tele_after}")

    if args.json:
        report = {
            "cmd": sys.argv,
            "commit": commit,
            "host": platform.node(),
            "device": dev.name,
            "sm": f"{dev.major}{dev.minor}",
            "sm_count": dev.multi_processor_count,
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "telemetry_before": tele_before,
            "telemetry_after": tele_after,
            "family": args.family,
            "tp": args.tp,
            "slice": g.slice,
            "wire": wire,
            "graph": args.graph,
            "oracle_gate": gate,
            "rows": results,
        }
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
