"""L2-cold DRAM benchmarks for NemoChonk M2-C (Sparse MQA, DSA FP8 Indexer 8K/128K/1M, 3-Stream Wide Residual).

Measures truly L2-cold DRAM performance (explicit >= max(512 MiB, 4 * L2) flush
between every timed launch, with disjoint per-request KV/index pages) for:
1. NoPE DSA Sparse MQA: BF16 (1024 B/tok) vs native FP8 (528 B/tok) at H=16
   (Nano) and H=32 (Flash), topk=2048, C in {1, 16, 64, 128}, reporting raw
   samples, effective GB/s, %spec (1792.0 GB/s), %clk (active loaded memory
   clock peak), and FP8/BF16 speedup ratio vs the 1.94x (1024/528) DRAM ceiling.
2. DSA FP8 Indexer (H=4 Nano / 8 DSA layers, H=8 Flash / 12 DSA layers) at exact
   context lengths 8,192 (8K), 131,072 (128K), and 1,048,576 (1M) for C=1 and
   C=16 disjoint sequences, explicitly reporting per-layer ms AND total per-step
   ms (8L Nano / 12L Flash) as input to RFC §4.1 / S6 M5-F.
3. 3-Stream Wide Residual (write, read_norm dual, write_read_norm dual, and
   write_read_norm + MXFP8 quant) for Nano (D=3072) and Flash (D=5632) at
   C in {1, 16, 64, 128, 2048}.

Correctness note:
- Verifies finite / nonzero outputs before timing each configuration. Full
  numerical parity against authoritative ``families.nemochonk.ops`` is gated by
  ``tests/norm/test_wide_residual.py``, ``tests/attention/test_sparse_mqa.py``,
  and ``tests/attention/test_dsa_indexer_nemochonk.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
from pathlib import Path

import cuda.bindings.driver as cuda
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b12x.attention import dsa_indexer, sparse_mqa
from b12x.norm import wide_residual
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

DEFAULT_SPEC_PEAK_GBPS = 1792.0  # RTX PRO 6000 Blackwell nominal spec GDDR7 peak
INDEX_PAGE_SIZE = dsa_indexer.PAGED_INDEX_PAGE_SIZE  # 64
INDEX_ROW_BYTES = dsa_indexer.INDEX_HEAD_DIM + 4  # 132 B
INDEX_PAGE_BYTES = INDEX_PAGE_SIZE * INDEX_ROW_BYTES  # 8448 B


def _git_info() -> tuple[str, str]:
    env_sha = os.environ.get("BENCH_GIT_SHA", "").strip()
    env_state = os.environ.get("BENCH_GIT_STATE", "").strip()
    if env_sha:
        return env_sha, (env_state or "clean")
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return sha, ("dirty" if dirty else "clean")
    except Exception:
        return "unknown", "unknown"


def _bus_width_bits(dev: int) -> int:
    err, width = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev
    )
    if err != cuda.CUresult.CUDA_SUCCESS or width <= 0:
        return 512
    return int(width)


def _l2_cache_bytes(dev: int) -> int:
    err, l2 = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev
    )
    if err != cuda.CUresult.CUDA_SUCCESS or l2 <= 0:
        return 128 * 1024 * 1024
    return int(l2)


def _query_smi(gpu_index: int = 0) -> dict[str, object]:
    fields = [
        "uuid",
        "pstate",
        "clocks.sm",
        "clocks.mem",
        "clocks.max.mem",
        "power.limit",
        "temperature.gpu",
    ]
    try:
        lines = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()
        raw = lines[min(gpu_index, len(lines) - 1)]
        parts = [p.strip() for p in raw.split(",")]
        return {
            "uuid": parts[0],
            "pstate": parts[1],
            "sm_mhz": float(parts[2]),
            "mem_mhz": float(parts[3]),
            "max_mem_mhz": float(parts[4]),
            "power_limit_w": float(parts[5]),
            "temp_c": float(parts[6]),
        }
    except Exception:
        return {
            "uuid": "n/a",
            "pstate": "n/a",
            "sm_mhz": 0.0,
            "mem_mhz": 0.0,
            "max_mem_mhz": 0.0,
            "power_limit_w": 0.0,
            "temp_c": 0.0,
        }


def _clock_peak_gbps(smi: dict[str, object], bus_width_bits: int, spec_peak_gbps: float) -> float:
    mem_mhz = float(smi.get("mem_mhz", 0.0) or 0.0)
    if mem_mhz > 0.0 and bus_width_bits > 0:
        return mem_mhz * 2.0 * (bus_width_bits / 8.0) / 1000.0
    return spec_peak_gbps


def _sample_loaded_smi(flush_buf: torch.Tensor, gpu_index: int = 0) -> dict[str, object]:
    """Wake GPU clocks with a short memory sweep and sample active loaded nvidia-smi clocks."""
    for _ in range(4):
        flush_buf.max()
    smi = _query_smi(gpu_index)
    torch.cuda.synchronize()
    return smi


def _time_l2_cold_us(
    fn,
    *,
    flush_buf: torch.Tensor,
    warmup: int = 2,
    iters: int = 7,
    sleep_cycles: int = 2_000_000,
) -> list[float]:
    """Time ``fn()`` strictly L2-cold by sweeping ``>= 512 MiB`` between EVERY launch."""
    for _ in range(warmup):
        flush_buf.max()
        fn()
    torch.cuda.synchronize()
    samples_us: list[float] = []
    for _ in range(iters):
        flush_buf.max()
        if sleep_cycles > 0:
            torch.cuda._sleep(sleep_cycles)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        samples_us.append(s.elapsed_time(e) * 1000.0)
    return samples_us


def _time_l2_warm_us(
    fn,
    *,
    warmup: int = 5,
    iters: int = 15,
    sleep_cycles: int = 2_000_000,
) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples_us: list[float] = []
    for _ in range(iters):
        if sleep_cycles > 0:
            torch.cuda._sleep(sleep_cycles)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        samples_us.append(s.elapsed_time(e) * 1000.0)
    return samples_us


def _time_rotating_stream_us(
    launch_step,
    *,
    flush_buf: torch.Tensor,
    warmup: int,
    iters: int,
    sleep_cycles: int = 2_000_000,
) -> list[float]:
    """Stream through ``warmup + iters`` distinct rotating layers back-to-back.

    Starts from a clean ``flush_buf.max()`` baseline, warms through enough
    distinct layers to saturate L2 with dirty writes (steady-state serving),
    then records per-layer CUDA events for ``iters`` fresh cold layers so EVERY
    timed launch pays BOTH cold DRAM reads AND dirty L2 writeback evictions.
    """
    flush_buf.max()
    torch.cuda.synchronize()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for w in range(warmup):
        launch_step(w)
    if sleep_cycles > 0:
        torch.cuda._sleep(sleep_cycles)
    for it in range(iters):
        s, e = events[it]
        s.record()
        launch_step(warmup + it)
        e.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) * 1000.0 for s, e in events]


def _stats(samples_us: list[float]) -> dict[str, object]:
    ordered = sorted(samples_us)
    p90_idx = min(len(ordered) - 1, int(0.9 * len(ordered)))
    return {
        "median_us": statistics.median(samples_us),
        "min_us": ordered[0],
        "p90_us": ordered[p90_idx],
        "max_us": ordered[-1],
        "mean_us": statistics.mean(samples_us),
        "raw_us": [round(x, 2) for x in samples_us],
    }


def _fmt_raw(raw_vals: list[float], decimals: int = 1) -> str:
    fmt = f"{{:.{decimals}f}}"
    return "[" + ", ".join(fmt.format(x) for x in raw_vals) + "]"


# ---------------------------------------------------------------------------
# 1. Sparse MQA BF16 (1024B) vs FP8 (528B) L2-Cold DRAM Curve
# ---------------------------------------------------------------------------

def bench_sparse_mqa(
    *,
    flush_buf: torch.Tensor,
    spec_peak_gbps: float,
    clk_peak_gbps: float,
    iters: int,
    also_warm: bool,
) -> list[dict[str, object]]:
    print("\n" + "=" * 108)
    print("1. NoPE DSA Sparse MQA (topk=2048, disjoint KV per seq, STRICT L2-COLD DRAM via 512 MiB flush)")
    print("   Theoretical DRAM ceiling (BF16 1024 B/tok vs FP8 528 B/tok): 1.939x")
    print("=" * 108)

    page_size = 64
    topk = 2048
    pages_per_req = topk // page_size  # 32 pages = 2048 tokens
    max_c = 128
    total_pages = max_c * pages_per_req  # 4096 pages (256 MiB BF16 / 132 MiB FP8)

    results: list[dict[str, object]] = []
    gen = torch.Generator(device="cuda").manual_seed(1234)

    for model_label, num_q_heads in (("Nano (H=16)", 16), ("Flash (H=32)", 32)):
        print(f"\n--- {model_label} ---")
        print(
            f"{'C':>4} | {'BF16 us':>9} {'GB/s':>7} {'%spec':>6} {'%clk':>6} | "
            f"{'FP8 us':>9} {'GB/s':>7} {'%spec':>6} {'%clk':>6} | {'FP8/BF16':>8}"
        )
        print("-" * 96)

        caches = {}
        for kv_fmt in ("bf16", "fp8"):
            if kv_fmt == "bf16":
                c = torch.randn((total_pages, page_size, 512), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
            else:
                k_tmp = torch.randn((total_pages * page_size, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
                v_tmp = torch.randn((total_pages * page_size, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
                c = torch.empty((total_pages, page_size, 528), dtype=torch.uint8, device="cuda")
                slots = torch.arange(total_pages * page_size, dtype=torch.int32, device="cuda")
                sparse_mqa.write_fp8_kv_cache(k_tmp, v_tmp, c, slots)
                del k_tmp, v_tmp
            caches[kv_fmt] = c

        block_table = torch.arange(total_pages, dtype=torch.int32, device="cuda").reshape(max_c, pages_per_req).contiguous()
        q_all = torch.randn((max_c, num_q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.0
        request_ids_all = torch.arange(max_c, dtype=torch.int32, device="cuda")
        cache_seqlens_all = torch.full((max_c,), topk, dtype=torch.int32, device="cuda")
        topk_all = torch.arange(topk, dtype=torch.int32, device="cuda").unsqueeze(0).repeat(max_c, 1).contiguous()
        out_all = torch.empty_like(q_all)

        plans = {}
        scratches = {}
        noop = lambda _s: PreparedCall(run=lambda: None)
        with PreparationSession(device="cuda", autotune=False) as session:
            for kv_fmt in ("bf16", "fp8"):
                caps = sparse_mqa.Caps(
                    device="cuda",
                    num_q_heads=num_q_heads,
                    max_q_rows=max_c,
                    kv_format=kv_fmt,
                    mode="decode",
                    selection_mode="sparse",
                    topk=topk,
                )
                plans[kv_fmt] = sparse_mqa.plan(caps)
            session.prepare(tuple(p.request(name=f"mqa_{k}", prepare_call=noop) for k, p in plans.items()))
            for kv_fmt in ("bf16", "fp8"):
                specs = sparse_mqa.scratch_specs(plans[kv_fmt])
                scratches[kv_fmt] = torch.empty(specs[0].shape, dtype=torch.uint8, device="cuda")

            for c_rows in (1, 16, 64, 128):
                row_res: dict[str, dict[str, object]] = {}
                for kv_fmt, row_bytes in (("bf16", 1024), ("fp8", 528)):
                    out_c = out_all[:c_rows]
                    binding = sparse_mqa.bind(
                        plans[kv_fmt],
                        q=q_all[:c_rows],
                        kv_cache=caches[kv_fmt],
                        block_table=block_table,
                        request_ids=request_ids_all[:c_rows],
                        topk_indices=topk_all[:c_rows],
                        cache_seqlens=cache_seqlens_all[:c_rows],
                        scratch=scratches[kv_fmt],
                        output=out_c,
                    )
                    # Correctness sanity before timing.
                    out_c.zero_()
                    sparse_mqa.run(binding)
                    torch.cuda.synchronize()
                    assert torch.isfinite(out_c).all() and torch.count_nonzero(out_c).item() > 0

                    samples = _time_l2_cold_us(
                        lambda b=binding: sparse_mqa.run(b),
                        flush_buf=flush_buf,
                        iters=iters,
                    )
                    st = _stats(samples)
                    logical_bytes = c_rows * topk * row_bytes + c_rows * num_q_heads * 256 * 4
                    gbps = logical_bytes / (st["median_us"] * 1e-6) / 1e9
                    st["logical_bytes"] = logical_bytes
                    st["gbps"] = gbps
                    st["pct_spec"] = 100.0 * gbps / spec_peak_gbps
                    st["pct_clk"] = 100.0 * gbps / clk_peak_gbps
                    if also_warm:
                        st["warm_median_us"] = statistics.median(
                            _time_l2_warm_us(lambda b=binding: sparse_mqa.run(b))
                        )
                    row_res[kv_fmt] = st

                bf = row_res["bf16"]
                fp = row_res["fp8"]
                speedup = float(bf["median_us"]) / float(fp["median_us"])
                print(
                    f"{c_rows:>4} | {bf['median_us']:>9.1f} {bf['gbps']:>7.1f} {bf['pct_spec']:>5.1f}% {bf['pct_clk']:>5.1f}% | "
                    f"{fp['median_us']:>9.1f} {fp['gbps']:>7.1f} {fp['pct_spec']:>5.1f}% {fp['pct_clk']:>5.1f}% | "
                    f"{speedup:>7.2f}x"
                )
                print(f"       raw_us BF16={_fmt_raw(bf['raw_us'])}  FP8={_fmt_raw(fp['raw_us'])}")
                if also_warm:
                    print(
                        f"       [L2-warm NOT DRAM] BF16={bf['warm_median_us']:.1f} us  "
                        f"FP8={fp['warm_median_us']:.1f} us  ratio={bf['warm_median_us']/fp['warm_median_us']:.2f}x"
                    )
                results.append(
                    {
                        "model": model_label,
                        "num_q_heads": num_q_heads,
                        "c": c_rows,
                        "bf16": bf,
                        "fp8": fp,
                        "fp8_speedup_vs_bf16": speedup,
                    }
                )
        del caches, block_table, q_all, out_all
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# 2. DSA FP8 Indexer 8K / 128K / 1M Curves (C=1 and C=16 disjoint sequences)
# ---------------------------------------------------------------------------

def bench_dsa_indexer(
    *,
    flush_buf: torch.Tensor,
    spec_peak_gbps: float,
    clk_peak_gbps: float,
    iters: int,
    route: str,
) -> list[dict[str, object]]:
    print("\n" + "=" * 116)
    print(f"2. DSA FP8 Indexer L2-Cold DRAM Curves (route={route}, 132 B/tok, disjoint per-seq pages, 512 MiB flush)")
    print("   Exact token counts: 8K = 8,192 | 128K = 131,072 | 1M = 1,048,576")
    print("   Per-step totals: Nano = 8 DSA layers (H=4) | Flash = 12 DSA layers (H=8) -> RFC §4.1 / S6 M5-F input")
    print("=" * 116)

    max_tokens = 1_048_576  # exact 2^20
    max_pages_per_seq = max_tokens // INDEX_PAGE_SIZE  # 16,384 pages
    max_c = 16
    total_pages = max_c * max_pages_per_seq  # 262,144 pages = 2.2146 GB

    # Fill 2.21 GB paged index cache with valid non-zero FP8 E4M3 data + 1.0 FP32 scales.
    cache = torch.empty((total_pages, INDEX_PAGE_BYTES), dtype=torch.uint8, device="cuda")
    # Use deterministic non-zero FP8 code (0x38 = 1.0 in E4M3) with varied sign bit per lane, and scale=1.0 (0x3F800000).
    pattern_page = torch.empty((INDEX_PAGE_BYTES,), dtype=torch.uint8, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(4321)
    k_page = torch.randn((INDEX_PAGE_SIZE, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
    kn_w = torch.ones((128,), dtype=torch.bfloat16, device="cuda")
    kn_b = torch.zeros((128,), dtype=torch.bfloat16, device="cuda")
    tmp_1p = torch.empty((1, INDEX_PAGE_BYTES), dtype=torch.uint8, device="cuda")
    dsa_indexer.layernorm_quantize_write_index_k_fp8(
        k_page, kn_w, kn_b, index_k_cache=tmp_1p, slot_mapping=torch.arange(INDEX_PAGE_SIZE, dtype=torch.int32, device="cuda")
    )
    pattern_page.copy_(tmp_1p[0])
    cache.copy_(pattern_page.unsqueeze(0).expand(total_pages, INDEX_PAGE_BYTES))
    del k_page, tmp_1p, pattern_page

    results: list[dict[str, object]] = []
    for model_label, num_heads, n_dsa_layers in (("Nano (H=4, 8L)", 4, 8), ("Flash (H=8, 12L)", 8, 12)):
        print(f"\n--- {model_label} [route={route}] ---")
        print(
            f"{'Ctx (exact toks)':>18} {'C':>3} | {'Bytes (MB)':>10} | "
            f"{'1-Layer ms':>10} {'Step ms':>9} | {'GB/s':>7} {'%spec':>6} {'%clk':>6}"
        )
        print("-" * 92)

        q_raw = torch.randn((max_c, num_heads, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
        w_raw = torch.randn((max_c, num_heads), generator=gen, device="cuda", dtype=torch.bfloat16)
        q_fp8_all, q_w_all = dsa_indexer.quantize_nope_q_fp8(q_raw, w_raw)
        out_all = torch.empty((max_c, 2048), dtype=torch.int32, device="cuda")

        for ctx_label, tokens in (("8K (8,192)", 8192), ("128K (131,072)", 131072), ("1M (1,048,576)", 1048576)):
            width_pages = tokens // INDEX_PAGE_SIZE
            pt_16 = (
                torch.arange(max_c * width_pages, dtype=torch.int32, device="cuda")
                .reshape(max_c, width_pages)
                .contiguous()
            )
            active_width = torch.tensor([tokens], dtype=torch.int32, device="cuda")
            for c_rows in (1, 16):
                q_c = q_fp8_all[:c_rows]
                w_c = q_w_all[:c_rows]
                pt_c = pt_16[:c_rows].contiguous()
                cl_c = torch.full((c_rows,), tokens, dtype=torch.int32, device="cuda")
                out_c = out_all[:c_rows]

                caps = dsa_indexer.Caps(
                    device="cuda",
                    num_q_heads=num_heads,
                    max_q_rows=c_rows,
                    max_page_table_width=width_pages,
                    topk=2048,
                    mode="decode",
                    route=route,
                )
                inv = dsa_indexer.invocation_from_tensors(
                    caps,
                    q_fp8=q_c,
                    query_weights=w_c,
                    index_k_cache=cache,
                    page_table=pt_c,
                    cache_lengths=cl_c,
                    active_width=active_width,
                    output_indices=out_c,
                )
                plan = dsa_indexer.plan(caps, invocation=inv)
                with PreparationSession(device="cuda", autotune=False) as session:
                    session.prepare((plan.request(name="idx", prepare_call=lambda _s: PreparedCall(run=lambda: None)),))
                    specs = dsa_indexer.scratch_specs(plan, device=q_c.device)
                    scratch = torch.empty(specs[0].shape, dtype=specs[0].dtype, device="cuda")
                    binding = dsa_indexer.bind(
                        plan,
                        scratch=scratch,
                        q_fp8=q_c,
                        query_weights=w_c,
                        index_k_cache=cache,
                        page_table=pt_c,
                        cache_lengths=cl_c,
                        active_width=active_width,
                        output_indices=out_c,
                    )
                    # Sanity check before timing.
                    out_c.fill_(-99)
                    dsa_indexer.run(binding)
                    torch.cuda.synchronize()
                    assert (out_c >= 0).all() and (out_c < tokens).all()

                    # Use 5 timed iters for 1M C16 so runtime stays brisk while recording full raw samples.
                    n_it = min(iters, 5) if (tokens >= 1048576 and c_rows >= 16) else iters
                    samples = _time_l2_cold_us(
                        lambda b=binding: dsa_indexer.run(b),
                        flush_buf=flush_buf,
                        warmup=1 if tokens >= 1048576 else 2,
                        iters=n_it,
                    )
                    st = _stats(samples)
                    logical_bytes = c_rows * tokens * INDEX_ROW_BYTES
                    per_layer_ms = float(st["median_us"]) / 1000.0
                    step_ms = per_layer_ms * n_dsa_layers
                    gbps = logical_bytes / (float(st["median_us"]) * 1e-6) / 1e9
                    pct_spec = 100.0 * gbps / spec_peak_gbps
                    pct_clk = 100.0 * gbps / clk_peak_gbps
                    print(
                        f"{ctx_label:>18} {c_rows:>3} | {logical_bytes / 1e6:>10.2f} | "
                        f"{per_layer_ms:>10.3f} {step_ms:>9.2f} | {gbps:>7.1f} {pct_spec:>5.1f}% {pct_clk:>5.1f}%"
                    )
                    print(f"       raw_ms={_fmt_raw([x / 1000.0 for x in st['raw_us']], decimals=3)}")
                    results.append(
                        {
                            "model": model_label,
                            "num_heads": num_heads,
                            "dsa_layers": n_dsa_layers,
                            "route": route,
                            "tokens": tokens,
                            "c": c_rows,
                            "logical_bytes": logical_bytes,
                            "per_layer_ms": per_layer_ms,
                            "total_step_ms": step_ms,
                            "gbps": gbps,
                            "pct_spec": pct_spec,
                            "pct_clk": pct_clk,
                            "stats": st,
                        }
                    )
                    del scratch
    del cache
    torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# 3. 3-Stream Wide Residual L2-Cold DRAM Curves
# ---------------------------------------------------------------------------

def bench_wide_residual(
    *,
    flush_buf: torch.Tensor,
    spec_peak_gbps: float,
    clk_peak_gbps: float,
    iters: int,
) -> list[dict[str, object]]:
    print("\n" + "=" * 108)
    print(
        "3. 3-Stream Wide Residual Steady-State L2-Cold DRAM Curves "
        "(rotating multi-layer banks >= 512 MiB so BOTH reads AND dirty writebacks hit DRAM)"
    )
    print("=" * 108)

    results: list[dict[str, object]] = []
    gen = torch.Generator(device="cuda").manual_seed(9876)
    max_rows = 2048

    for model_label, hidden in (("Nano (D=3072)", 3072), ("Flash (D=5632)", 5632)):
        print(f"\n--- {model_label} ---")
        print(
            f"{'Op':>24} {'C':>5} | {'Bytes (MB)':>10} | {'Med us':>8} | {'GB/s':>7} {'%spec':>6} {'%clk':>6}"
        )
        print("-" * 82)

        # Allocate rotating banks (12 distinct layers for C=2048 -> >1.2 GiB Nano / >2.2 GiB Flash,
        # >> 4x 128 MiB L2 so consecutive distinct layers pay full cold DRAM read + dirty writeback!).
        n_banks = 12
        warmup_banks = max(4, n_banks - iters)
        bank_iters = min(iters, n_banks - warmup_banks)
        if bank_iters < iters:
            n_banks = warmup_banks + iters
            bank_iters = iters

        x_bank = torch.randn((n_banks, max_rows, 3 * hidden), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
        u_bank = torch.randn((n_banks, max_rows, hidden), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
        e_bank = torch.randn((n_banks, max_rows, hidden), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.25
        out_s_bank = torch.empty_like(x_bank)
        o1_bank = torch.empty((n_banks, max_rows, hidden), dtype=torch.bfloat16, device="cuda")
        o2_bank = torch.empty((n_banks, max_rows, hidden), dtype=torch.bfloat16, device="cuda")
        q1_bank = torch.empty((n_banks, max_rows, hidden), dtype=torch.float8_e4m3fn, device="cuda")
        sr1_bank = torch.empty((n_banks, max_rows, hidden // 32), dtype=torch.uint8, device="cuda")
        smma_max_bytes = ((max_rows + 127) // 128) * (((hidden // 32) + 3) // 4) * 512
        smma1_bank = torch.empty((n_banks, smma_max_bytes), dtype=torch.uint8, device="cuda")
        rl1 = torch.randn((3,), generator=gen, device="cuda", dtype=torch.float32)
        rl2 = torch.randn((3,), generator=gen, device="cuda", dtype=torch.float32)
        wl = torch.randn((3,), generator=gen, device="cuda", dtype=torch.float32)
        retl = torch.randn((3,), generator=gen, device="cuda", dtype=torch.float32)
        w1 = torch.randn((hidden,), generator=gen, device="cuda", dtype=torch.bfloat16) + 1.0
        w2 = torch.randn((hidden,), generator=gen, device="cuda", dtype=torch.bfloat16) + 1.0

        caps = wide_residual.Caps(device="cuda", hidden_size=hidden, streams=3)
        p_write = wide_residual.plan(caps, invocation=FrozenMapping({"operation": "write", "has_extra_update": True}))
        p_read = wide_residual.plan(caps, invocation=FrozenMapping({"operation": "read_norm", "dual_read": True}))
        p_wr = wide_residual.plan(
            caps,
            invocation=FrozenMapping({"operation": "write_read_norm", "dual_read": True, "has_extra_update": True}),
        )
        p_wr_q = wide_residual.plan(
            caps,
            invocation=FrozenMapping(
                {
                    "operation": "write_read_norm",
                    "dual_read": True,
                    "has_extra_update": True,
                    "quantize": True,
                    "store_scale_rows": True,
                    "store_scale_mma": True,
                }
            ),
        )
        noop = lambda _s: PreparedCall(run=lambda: None)
        with PreparationSession(device="cuda", autotune=False) as session:
            session.prepare(
                (
                    p_write.request(name="w", prepare_call=noop),
                    p_read.request(name="r", prepare_call=noop),
                    p_wr.request(name="wr", prepare_call=noop),
                    p_wr_q.request(name="wrq", prepare_call=noop),
                )
            )
            for op_name in ("write_extra", "read_norm_dual", "write_read_norm_dual", "wr_dual_mxfp8"):
                for c_rows in (1, 16, 64, 128, 2048):
                    smma_bytes = ((c_rows + 127) // 128) * (((hidden // 32) + 3) // 4) * 512

                    if op_name == "write_extra":
                        logical_bytes = c_rows * 8 * hidden * 2
                        def launch(idx, c=c_rows):
                            wide_residual.write(
                                x_bank[idx, :c], u_bank[idx, :c], wl, retl,
                                extra_update=e_bank[idx, :c], out_streams=out_s_bank[idx, :c], plan=p_write,
                            )
                    elif op_name == "read_norm_dual":
                        logical_bytes = (c_rows * 5 + 2) * hidden * 2
                        def launch(idx, c=c_rows):
                            wide_residual.read_norm(
                                x_bank[idx, :c], rl1, w1, out=o1_bank[idx, :c],
                                read_logit2=rl2, norm_weight2=w2, out2=o2_bank[idx, :c], plan=p_read,
                            )
                    elif op_name == "write_read_norm_dual":
                        logical_bytes = (c_rows * 10 + 2) * hidden * 2
                        def launch(idx, c=c_rows):
                            wide_residual.write_read_norm(
                                x_bank[idx, :c], u_bank[idx, :c], wl, retl, rl1, w1,
                                extra_update=e_bank[idx, :c], out_streams=out_s_bank[idx, :c], out=o1_bank[idx, :c],
                                read_logit2=rl2, norm_weight2=w2, out2=o2_bank[idx, :c], plan=p_wr,
                            )
                    else:
                        logical_bytes = (
                            (c_rows * 10 + 2) * hidden * 2
                            + c_rows * hidden
                            + c_rows * (hidden // 32)
                            + smma_bytes
                        )
                        def launch(idx, c=c_rows, sb=smma_bytes):
                            wide_residual.write_read_norm(
                                x_bank[idx, :c], u_bank[idx, :c], wl, retl, rl1, w1,
                                extra_update=e_bank[idx, :c], out_streams=out_s_bank[idx, :c], out=o1_bank[idx, :c],
                                q=q1_bank[idx, :c], scale_rows=sr1_bank[idx, :c], scale_mma=smma1_bank[idx, :sb],
                                read_logit2=rl2, norm_weight2=w2, out2=o2_bank[idx, :c], plan=p_wr_q,
                            )

                    # Sanity check
                    launch(0)
                    torch.cuda.synchronize()
                    assert torch.isfinite(out_s_bank[0, :c_rows] if op_name != "read_norm_dual" else o1_bank[0, :c_rows]).all()

                    if c_rows >= 2048:
                        # Steady-state rotating multi-layer stream: fills L2 with dirty writes during warmup,
                        # then measures fresh cold layers paying BOTH DRAM reads AND DRAM dirty writebacks.
                        samples = _time_rotating_stream_us(
                            launch, flush_buf=flush_buf, warmup=warmup_banks, iters=bank_iters
                        )
                    else:
                        samples = _time_l2_cold_us(
                            lambda: launch(0), flush_buf=flush_buf, iters=iters
                        )
                    st = _stats(samples)
                    gbps = logical_bytes / (float(st["median_us"]) * 1e-6) / 1e9
                    pct_spec = 100.0 * gbps / spec_peak_gbps
                    pct_clk = 100.0 * gbps / clk_peak_gbps
                    print(
                        f"{op_name:>24} {c_rows:>5} | {logical_bytes / 1e6:>10.2f} | {st['median_us']:>8.1f} | "
                        f"{gbps:>7.1f} {pct_spec:>5.1f}% {pct_clk:>5.1f}%"
                    )
                    print(f"       raw_us={_fmt_raw(st['raw_us'])}")
                    results.append(
                        {
                            "model": model_label,
                            "hidden": hidden,
                            "op": op_name,
                            "c": c_rows,
                            "logical_bytes": logical_bytes,
                            "gbps": gbps,
                            "pct_spec": pct_spec,
                            "pct_clk": pct_clk,
                            "stats": st,
                        }
                    )
        del x_bank, u_bank, e_bank, out_s_bank, o1_bank, o2_bank, q1_bank, sr1_bank, smma1_bank
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="NemoChonk M2-C L2-cold DRAM benchmark suite")
    parser.add_argument("--iters", type=int, default=7, help="Timed L2-cold iterations per shape")
    parser.add_argument("--spec-peak-gbps", type=float, default=DEFAULT_SPEC_PEAK_GBPS)
    parser.add_argument("--indexer-route", type=str, default="paged_tiled", choices=("paged_tiled", "paged_fused"))
    parser.add_argument("--also-warm", action="store_true", help="Also print L2-warm Sparse MQA reference (NOT DRAM)")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write full JSON results")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    sha, dirty = _git_info()
    bus_bits = _bus_width_bits(dev)
    l2_bytes = _l2_cache_bytes(dev)
    flush_bytes = max(512 * 1024 * 1024, 4 * l2_bytes)
    flush_buf = torch.ones((flush_bytes // 4,), dtype=torch.float32, device="cuda")

    smi = _sample_loaded_smi(flush_buf, dev)
    clk_peak_gbps = _clock_peak_gbps(smi, bus_bits, args.spec_peak_gbps)

    host = os.environ.get("BENCH_HOST", "").strip() or socket.gethostname()
    print("=" * 108)
    print("NemoChonk M2-C L2-Cold DRAM Benchmark")
    print(f"Host         : {host}")
    print(f"Command      : {' '.join(sys.argv)}")
    print(f"Git HEAD     : {sha} ({dirty})")
    print(f"GPU          : {props.name} (cc={props.major}.{props.minor}, SMs={props.multi_processor_count}, uuid={smi['uuid']})")
    print(
        f"Clocks/Power : pstate={smi['pstate']} SM={smi['sm_mhz']:.0f} MHz "
        f"Mem={smi['mem_mhz']:.0f}/{smi['max_mem_mhz']:.0f} MHz "
        f"Bus={bus_bits}b PowerLim={smi['power_limit_w']:.0f}W Temp={smi['temp_c']:.0f}C"
    )
    print(
        f"Peaks / Flush: spec={args.spec_peak_gbps:.1f} GB/s | active_clk={clk_peak_gbps:.1f} GB/s | "
        f"L2={l2_bytes / (1024 * 1024):.0f} MiB | flush={flush_bytes / (1024 * 1024):.0f} MiB"
    )
    print("=" * 108)

    with torch.inference_mode():
        mqa_res = bench_sparse_mqa(
            flush_buf=flush_buf,
            spec_peak_gbps=args.spec_peak_gbps,
            clk_peak_gbps=clk_peak_gbps,
            iters=args.iters,
            also_warm=args.also_warm,
        )
        idx_res = bench_dsa_indexer(
            flush_buf=flush_buf,
            spec_peak_gbps=args.spec_peak_gbps,
            clk_peak_gbps=clk_peak_gbps,
            iters=args.iters,
            route=args.indexer_route,
        )
        wr_res = bench_wide_residual(
            flush_buf=flush_buf,
            spec_peak_gbps=args.spec_peak_gbps,
            clk_peak_gbps=clk_peak_gbps,
            iters=args.iters,
        )

    if args.json_out:
        payload = {
            "host": host,
            "command": " ".join(sys.argv),
            "git_sha": sha,
            "git_state": dirty,
            "gpu": props.name,
            "smi": smi,
            "spec_peak_gbps": args.spec_peak_gbps,
            "clk_peak_gbps": clk_peak_gbps,
            "l2_bytes": l2_bytes,
            "flush_bytes": flush_bytes,
            "sparse_mqa": mqa_res,
            "dsa_indexer": idx_res,
            "wide_residual": wr_res,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2))
        print(f"\nWrote JSON results to {args.json_out}")


if __name__ == "__main__":
    main()
