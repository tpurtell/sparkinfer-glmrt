#!/usr/bin/env python3
"""Duel #4 baseline + R1 invariant & performance benchmark harness.

Covers the 4 v8 i8-default families across decode Q=1 and speculative verify Q=2,4,8:
  1. Muse Spark TP1 (128 Q / 16 KV, GQA=8, D=64, page=64, SWA=2048 ring=2112)
  2. Inkling 2 Small TP1 (48 Q / 8 KV, GQA=6, D=128, page=64, SWA=1024 ring=1088, rel=1024 + sinks)
  3. Inkling 2 Mini TP1 (24 Q / 8 KV, GQA=3, D=128, page=64, SWA=1024 ring=1088, rel=1024 + sinks)
  4. Dense Qwen 3.8 (24 Q / 4 KV, GQA=6, D=256, page=64, full causal)

Also benchmarks public ``b12x.attention.paged`` routes (BF16/FP8 baseline vs native K1 i8)
including general SWA bursts (window 512 / 4096) and verifies all 4 mandatory invariants:
  - exact GPU oracle
  - Int64 big-pid addressing past 2^31 / stride
  - strict lossless spec==decode bitwise invariance
  - CUDA graph capture/replay + kernel_resolution_guard + zero allocation delta
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import make_l2_flush_fn, nvidia_smi_gpu_mode_snapshot


@dataclass(frozen=True)
class FamilySpec:
    name: str
    q_heads: int
    kv_heads: int
    head_dim: int
    page_size: int
    swa_window: int | None
    ring_rows: int | None
    has_rel_sink: bool


FAMILIES: dict[str, FamilySpec] = {
    "muse": FamilySpec("muse", 128, 16, 64, 64, 2048, 2112, False),
    "inkling_small": FamilySpec("inkling_small", 48, 8, 128, 64, 1024, 1088, True),
    "inkling_mini": FamilySpec("inkling_mini", 24, 8, 128, 64, 1024, 1088, True),
    "qwen38": FamilySpec("qwen38", 24, 4, 256, 64, None, None, False),
}


def _time_graph_replay(
    fn: Callable[[], None],
    *,
    warmup: int = 3,
    repeats: int = 1,
    samples: int = 11,
    l2_flush: Callable[[], None] | None = None,
) -> tuple[float, list[float]]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()

    times_us: list[float] = []
    for _ in range(samples):
        if l2_flush is not None:
            l2_flush()
            torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        times_us.append(start.elapsed_time(end) * 1000.0 / repeats)
    sorted_times = sorted(times_us)
    return sorted_times[len(sorted_times) // 2], times_us


def _pack_random_k1_i8_pages(
    num_pages: int,
    page_size: int,
    kv_heads: int,
    head_dim: int,
    *,
    seed: int = 1234,
) -> torch.Tensor:
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch

    layout = integer_record_layout(kv_heads, head_dim, head_dim, "i8")
    # Allocate one quantized page pattern and tile it fast for large memory pools,
    # keeping random variation across the active slots without multi-second CPU/GPU quant loops.
    gen = torch.Generator(device="cuda").manual_seed(seed)
    sample_rows = min(num_pages * page_size, 4096)
    k = torch.randn((sample_rows, kv_heads, head_dim), generator=gen, device="cuda").bfloat16()
    v = torch.randn((sample_rows, kv_heads, head_dim), generator=gen, device="cuda").bfloat16()
    sample_packed = pack_gqa_record_torch(k, v, layout)
    total_rows = num_pages * page_size
    if total_rows <= sample_rows:
        return sample_packed[:total_rows].contiguous()
    reps = (total_rows + sample_rows - 1) // sample_rows
    pool = sample_packed.repeat(reps, 1)[:total_rows].contiguous()
    return pool


def _q_rows_meta(batch: int, q_len: int, context: int, seq_Stride: int | None = None):
    positions_list = []
    firsts_list = []
    indices_list = []
    row0 = 0
    start_pos = context - q_len
    for b in range(batch):
        for off in range(q_len):
            positions_list.append(start_pos + off)
            firsts_list.append(row0)
            indices_list.append(b)
        row0 += q_len
    positions = torch.tensor(positions_list, dtype=torch.int64, device="cuda")
    firsts = torch.tensor(firsts_list, dtype=torch.int32, device="cuda")
    indices = torch.tensor(indices_list, dtype=torch.int32, device="cuda")
    tile_rows = torch.arange(batch * q_len, dtype=torch.int32, device="cuda")
    return positions, firsts, indices, tile_rows


def verify_cuteafd_invariants(results_out: list[dict]) -> None:
    """Verify exact oracle, big-pid Int64, spec==decode bitwise, and graph replay invariance."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    from b12x.integration.cuteafd._common import QWEN38_27B
    from b12x.integration.cuteafd._muse_attention import compile_attention_aot, compile_swa_commit_aot
    from b12x.integration.cuteafd.inkling2_attention import (
        attention_scratch_bytes as inkling_scratch_bytes,
        compile_inkling2_attention_aot,
    )
    from b12x.integration.cuteafd.qwen_dense import (
        compile_qwen_dense_full_gqa_aot,
        full_attention_scratch_bytes as qwen_scratch_bytes,
    )

    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(20401)
    torch.backends.cuda.matmul.allow_tf32 = False

    # 1. Muse Spark full + swa (GQA=8, D=64, i8)
    for kind in ("full", "swa"):
        heads, kv_heads, dim, page_rows, ring_rows, window = 128, 16, 64, 64, 2112, 2048
        layout = integer_record_layout(kv_heads, dim, dim, "i8", swa=(kind == "swa"))
        width = layout.record_bytes
        q_len = 8
        history = 2060
        total = history + q_len
        q = torch.randn((q_len, heads, dim), generator=gen, device=device).bfloat16()
        k = torch.randn((total, kv_heads, dim), generator=gen, device=device).bfloat16()
        v = torch.randn((total, kv_heads, dim), generator=gen, device=device).bfloat16()
        packed = pack_gqa_record_torch(k, v, layout)
        kd, vd = unpack_gqa_record_torch(packed, layout)
        positions = torch.arange(history, total, dtype=torch.int64, device=device)
        scratch = torch.empty(1024, dtype=torch.uint8, device=device)
        prog = compile_attention_aot(
            heads=heads, kind=kind, route="decode", max_rows=4096, ring_rows=ring_rows, window=window, kv_cache="i8"
        )
        out = torch.empty_like(q)
        solo = torch.empty_like(q)
        if kind == "full":
            high_page = (1 << 31) // (page_rows * width) + 3
            pages = (total + page_rows - 1) // page_rows
            pool = torch.empty(((high_page + pages) * page_rows, width), dtype=torch.uint8, device=device)
            pool[high_page * page_rows : high_page * page_rows + total] = packed
            table = (torch.arange(high_page, high_page + pages, dtype=torch.int32, device=device))
            table_2d = table.unsqueeze(0).expand(q_len, -1).contiguous()
            run_fn = lambda: prog.launch(q, pool, positions, table_2d, out, scratch, scalars=[q_len, pages, 1])
            solo_fn = lambda r: prog.launch(
                q[r : r + 1], pool, positions[r : r + 1], table_2d[r : r + 1], solo[r : r + 1], scratch,
                scalars=[1, pages, 1],
            )
        else:
            high_ring = (1 << 31) // (ring_rows * width) + 2
            pool = torch.empty(((high_ring + 1) * ring_rows, width), dtype=torch.uint8, device=device)
            prior = torch.arange(history - window, history, device=device)
            pool[high_ring * ring_rows + (prior % ring_rows)] = packed[prior]
            slots = high_ring * ring_rows + (positions % ring_rows)
            first = torch.zeros(q_len, dtype=torch.int32, device=device)
            step = packed[history:].contiguous()
            commit_prog = compile_swa_commit_aot(heads=heads, ring_rows=ring_rows, kv_cache="i8")
            run_fn = lambda: prog.launch(q, step, pool, positions, slots, first, out, scratch, scalars=[q_len])
            def solo_fn(r):
                prog.launch(
                    q[r : r + 1], step[r : r + 1], pool, positions[r : r + 1], slots[r : r + 1], first[:1],
                    solo[r : r + 1], scratch, scalars=[1],
                )
                commit_prog.launch(step[r : r + 1], pool, slots[r : r + 1], first[:1], scalars=[1])

        with kernel_resolution_guard(f"Muse {kind} verify invariants"):
            run_fn()
            torch.cuda.synchronize()
            for r in range(q_len):
                solo_fn(r)
            torch.cuda.synchronize()
            # Strict spec == decode bitwise check
            spec_bitwise = torch.equal(out, solo)
            max_diff = float((out.float() - solo.float()).abs().max())

            # Oracle check vs unpacked K1 i8
            min_cos = 1.0
            for r in range(q_len):
                p = int(positions[r])
                lo = max(0, p - window + 1) if kind == "swa" else 0
                kr = kd[lo : p + 1].float().repeat_interleave(8, dim=1)
                vr = vd[lo : p + 1].float().repeat_interleave(8, dim=1)
                scores = torch.einsum("hd,thd->ht", q[r].float(), kr) * 0.125
                probs = scores.softmax(dim=-1)
                ref = torch.einsum("ht,thd->hd", probs, vr)
                cos = torch.nn.functional.cosine_similarity(out[r].float(), ref, dim=-1).min().item()
                min_cos = min(min_cos, cos)

            # Graph capture & replay zero alloc
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_fn()
            saved = out.clone()
            out.fill_(float("nan"))
            alloc0 = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            alloc1 = torch.cuda.memory_allocated()
            graph_ok = (alloc0 == alloc1) and torch.equal(out, saved) and bool(torch.isfinite(out).all())

        results_out.append({
            "family": "muse", "kind": kind, "q_len": q_len, "big_pid": True,
            "oracle_min_cos": min_cos, "spec_decode_bitwise": spec_bitwise,
            "spec_max_abs_diff": max_diff, "graph_replay_ok": graph_ok,
        })

    # 2 & 3. Inkling 2 Small & Mini global + local verify invariants
    for fname, g in (("inkling_small", INKLING2_SMALL), ("inkling_mini", INKLING2_MINI)):
        for kind in ("global", "local"):
            layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, "i8", swa=(kind == "local"))
            width = layout.record_bytes
            unit = g.page_rows if kind == "global" else g.ring_rows
            q_len = 8
            history = 2200 if kind == "global" else 1100
            total = history + q_len
            high_unit = (1 << 31) // (unit * width) + 2
            units = (total + unit - 1) // unit if kind == "global" else 1
            pool = torch.empty(((high_unit + units) * unit, width), dtype=torch.uint8, device=device)
            k = torch.randn((total, g.kv_heads, g.head_dim), generator=gen, device=device).bfloat16()
            v = torch.randn((total, g.kv_heads, g.head_dim), generator=gen, device=device).bfloat16()
            packed = pack_gqa_record_torch(k, v, layout)
            kd, vd = unpack_gqa_record_torch(packed, layout)
            q = torch.randn((q_len, g.heads, g.head_dim), generator=gen, device=device).bfloat16()
            rel = (torch.randn((q_len, g.heads, g.extent(kind)), generator=gen, device=device) * 0.5).bfloat16()
            sinks = (torch.randn((q_len, g.heads), generator=gen, device=device) + 4.0).float()
            positions = torch.arange(history, total, dtype=torch.int64, device=device)
            first = torch.zeros(q_len, dtype=torch.int32, device=device)
            indices = torch.zeros(q_len, dtype=torch.int32, device=device)
            tile_rows = torch.arange(q_len, dtype=torch.int32, device=device)
            prog = compile_inkling2_attention_aot(g, kind=kind, route="decode", max_rows=128, kv_format="i8")
            scratch = torch.empty(inkling_scratch_bytes(g, kind, "decode", 128), dtype=torch.uint8, device=device)
            out = torch.empty_like(q)
            solo = torch.empty_like(q)
            if kind == "global":
                pages = units
                table = torch.arange(high_unit, high_unit + pages, dtype=torch.int32, device=device).unsqueeze(0)
                pool[high_unit * unit : high_unit * unit + total] = packed
                run_fn = lambda: prog.launch(
                    q, pool, positions, table, indices, first, tile_rows, rel, sinks, out, scratch,
                    scalars=(q_len, pages, q_len),
                )
                solo_fn = lambda r: prog.launch(
                    q[r : r + 1], pool, positions[r : r + 1], table, indices[:1], first[:1], tile_rows[:1],
                    rel[r : r + 1], sinks[r : r + 1], solo[r : r + 1], scratch, scalars=(1, pages, 1),
                )
            else:
                prior = torch.arange(history - g.window, history, device=device)
                pool[high_unit * unit + (prior % unit)] = packed[prior]
                slots = high_unit * unit + (positions % unit)
                step = packed[history:].contiguous()
                run_fn = lambda: prog.launch(
                    q, step, pool, positions, slots, first, tile_rows, rel, sinks, out, scratch,
                    scalars=(q_len, q_len),
                )
                # Note local launch executes ring commit inside the AOT wrapper; reset ring slots before solo!
                def solo_fn(r):
                    pool[high_unit * unit + (prior % unit)] = packed[prior]
                    prog.launch(
                        q[r : r + 1], step[r : r + 1], pool, positions[r : r + 1], slots[r : r + 1],
                        first[:1], tile_rows[:1], rel[r : r + 1], sinks[r : r + 1], solo[r : r + 1], scratch,
                        scalars=(1, 1),
                    )
                solo_step_reset = True

            with kernel_resolution_guard(f"{fname} {kind} verify invariants"):
                run_fn()
                torch.cuda.synchronize()
                for r in range(q_len):
                    if kind == "local":
                        # Reset history + prior committed verify tokens [history..history+r)
                        prior_r = torch.arange(history - g.window, history + r, device=device)
                        pool[high_unit * unit + (prior_r % unit)] = packed[prior_r]
                        prog.launch(
                            q[r : r + 1], step[r : r + 1], pool, positions[r : r + 1], slots[r : r + 1],
                            first[:1], tile_rows[:1], rel[r : r + 1], sinks[r : r + 1], solo[r : r + 1], scratch,
                            scalars=(1, 1),
                        )
                    else:
                        solo_fn(r)
                torch.cuda.synchronize()
                spec_bitwise = torch.equal(out, solo)
                max_diff = float((out.float() - solo.float()).abs().max())

                min_cos = 1.0
                group = g.heads // g.kv_heads
                for r in range(q_len):
                    p = int(positions[r])
                    lo = max(0, p - g.window + 1) if kind == "local" else 0
                    kr = kd[lo : p + 1].float().repeat_interleave(group, dim=1)
                    vr = vd[lo : p + 1].float().repeat_interleave(group, dim=1)
                    sc = torch.einsum("hd,thd->ht", q[r].float(), kr) * g.softmax_scale
                    dist = torch.arange(p - lo, -1, -1, device=device)
                    in_ext = dist < g.extent(kind)
                    sc += torch.where(in_ext[None], rel[r].float()[:, dist.clamp_max(g.extent(kind) - 1)], 0.0)
                    probs = torch.cat((sc, sinks[r, :, None]), dim=1).softmax(dim=1)[:, :-1]
                    ref = torch.einsum("ht,thd->hd", probs, vr)
                    cos = torch.nn.functional.cosine_similarity(out[r].float(), ref, dim=-1).min().item()
                    min_cos = min(min_cos, cos)

                if kind == "local":
                    pool[high_unit * unit + (prior % unit)] = packed[prior]
                run_fn()
                torch.cuda.synchronize()
                saved = out.clone()
                if kind == "local":
                    pool[high_unit * unit + (prior % unit)] = packed[prior]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run_fn()
                out.fill_(float("nan"))
                if kind == "local":
                    pool[high_unit * unit + (prior % unit)] = packed[prior]
                alloc0 = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                alloc1 = torch.cuda.memory_allocated()
                graph_ok = (alloc0 == alloc1) and torch.equal(out, saved) and bool(torch.isfinite(out).all())

            results_out.append({
                "family": fname, "kind": kind, "q_len": q_len, "big_pid": True,
                "oracle_min_cos": min_cos, "spec_decode_bitwise": spec_bitwise,
                "spec_max_abs_diff": max_diff, "graph_replay_ok": graph_ok,
            })

    # 4. Dense Qwen 3.8 full causal (GQA=6, D=256, i8, max_splits=1 and 32)
    g = QWEN38_27B
    layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, "i8")
    width = layout.record_bytes
    q_len = 8
    history = 2200
    total = history + q_len
    pages = (total + g.page_rows - 1) // g.page_rows
    high_page = (1 << 31) // (g.page_rows * width) + 3
    pool = torch.empty(((high_page + pages) * g.page_rows, width), dtype=torch.uint8, device=device)
    k = torch.randn((total, g.kv_heads, g.head_dim), generator=gen, device=device).bfloat16()
    v = torch.randn((total, g.kv_heads, g.head_dim), generator=gen, device=device).bfloat16()
    packed = pack_gqa_record_torch(k, v, layout)
    kd, vd = unpack_gqa_record_torch(packed, layout)
    pool[high_page * g.page_rows : high_page * g.page_rows + total] = packed
    table = torch.arange(high_page, high_page + pages, dtype=torch.int32, device=device)
    table_2d = table.unsqueeze(0).expand(q_len, -1).contiguous()
    positions = torch.arange(history, total, dtype=torch.int64, device=device)
    q = torch.randn((q_len, g.heads, g.head_dim), generator=gen, device=device).bfloat16()
    prog = compile_qwen_dense_full_gqa_aot(g, max_rows=64, max_splits=1, kv_format="i8")
    scratch = torch.empty(qwen_scratch_bytes(g, 64, 1), dtype=torch.uint8, device=device)
    out = torch.empty_like(q)
    solo = torch.empty_like(q)
    with kernel_resolution_guard("Qwen38 i8 verify invariants"):
        prog.launch(q, pool, positions, table_2d, out, scratch, scalars=[q_len, pages, 1])
        torch.cuda.synchronize()
        for r in range(q_len):
            prog.launch(q[r : r + 1], pool, positions[r : r + 1], table_2d[r : r + 1], solo[r : r + 1], scratch,
                        scalars=[1, pages, 1])
        torch.cuda.synchronize()
        spec_bitwise = torch.equal(out, solo)
        max_diff = float((out.float() - solo.float()).abs().max())

        min_cos = 1.0
        group = g.heads // g.kv_heads
        for r in range(q_len):
            p = int(positions[r])
            kr = kd[: p + 1].float().repeat_interleave(group, dim=1)
            vr = vd[: p + 1].float().repeat_interleave(group, dim=1)
            sc = torch.einsum("hd,thd->ht", q[r].float(), kr) * g.softmax_scale
            ref = torch.einsum("ht,thd->hd", sc.softmax(dim=-1), vr)
            cos = torch.nn.functional.cosine_similarity(out[r].float(), ref, dim=-1).min().item()
            min_cos = min(min_cos, cos)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog.launch(q, pool, positions, table_2d, out, scratch, scalars=[q_len, pages, 1])
        saved = out.clone()
        out.fill_(float("nan"))
        alloc0 = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        alloc1 = torch.cuda.memory_allocated()
        graph_ok = (alloc0 == alloc1) and torch.equal(out, saved) and bool(torch.isfinite(out).all())

    results_out.append({
        "family": "qwen38", "kind": "full", "q_len": q_len, "big_pid": True,
        "oracle_min_cos": min_cos, "spec_decode_bitwise": spec_bitwise,
        "spec_max_abs_diff": max_diff, "graph_replay_ok": graph_ok,
    })


def bench_cuteafd_matrix(
    *,
    families: list[str],
    concurrencies: list[int],
    q_lens: list[int],
    contexts: list[int],
    swa_windows: list[int],
    samples: int,
    l2_flush,
) -> list[dict]:
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    from b12x.integration.cuteafd._common import QWEN38_27B
    from b12x.integration.cuteafd._muse_attention import compile_attention_aot, compile_swa_commit_aot
    from b12x.integration.cuteafd.inkling2_attention import (
        attention_scratch_bytes as inkling_scratch_bytes,
        compile_inkling2_attention_aot,
    )
    from b12x.integration.cuteafd.qwen_dense import (
        compile_qwen_dense_full_gqa_aot,
        full_attention_scratch_bytes as qwen_scratch_bytes,
    )

    device = "cuda"
    rows_out: list[dict] = []

    if "muse" in families:
        f = FAMILIES["muse"]
        # Full contexts
        max_ctx = max(contexts)
        max_c = max(concurrencies)
        max_pages = (max_ctx + max(q_lens) + 63) // 64
        prog_full = compile_attention_aot(
            heads=f.q_heads, kind="full", route="decode", max_rows=4096, ring_rows=f.ring_rows,
            window=f.swa_window, kv_cache="i8",
        )
        # Allocate pool large enough so distinct requests read distinct pages (misses L2).
        max_req_pages = min(max_c * max_pages, (4_000_000_000) // (64 * 2144))
        pool = _pack_random_k1_i8_pages(max_req_pages, 64, f.kv_heads, f.head_dim)
        scratch = torch.empty(1024, dtype=torch.uint8, device=device)

        for ctx in contexts:
            for c in concurrencies:
                for q_len in q_lens:
                    rows = c * q_len
                    pages = (ctx + q_len + 63) // 64
                    q = torch.randn((rows, f.q_heads, f.head_dim), dtype=torch.bfloat16, device=device)
                    out = torch.empty_like(q)
                    positions, firsts, _, _ = _q_rows_meta(c, q_len, ctx)
                    # Distribute across distinct pages modulo pool size.
                    tbl = torch.empty((rows, pages), dtype=torch.int32, device=device)
                    for b in range(c):
                        base_p = (b * pages) % max(1, max_req_pages - pages)
                        p_vec = torch.arange(base_p, base_p + pages, dtype=torch.int32, device=device)
                        tbl[b * q_len : (b + 1) * q_len] = p_vec
                    repeats = 10 if ctx <= 16384 else (3 if ctx <= 65536 else 1)
                    med_us, raw_us = _time_graph_replay(
                        lambda: prog_full.launch(q, pool, positions, tbl, out, scratch, scalars=[rows, pages, 1]),
                        repeats=repeats, samples=samples, l2_flush=l2_flush,
                    )
                    bytes_ideal = c * ctx * 2144
                    gbps = bytes_ideal / (med_us * 1e-6) / 1e9
                    rows_out.append({
                        "track": "cuteafd", "family": "muse", "kind": "full",
                        "c": c, "q": q_len, "ctx": ctx, "window": 0,
                        "median_us": med_us, "gbps_unique_kv": gbps, "raw_us": raw_us,
                    })
                    print(f"[cuteafd] muse_full C={c:2d} Q={q_len} ctx={ctx:6d}: {med_us:8.2f} us ({gbps:6.1f} GB/s unique)", flush=True)

        del pool
        torch.cuda.empty_cache()

        # Muse SWA window (default 2048) and burst windows (512, 4096) if tested
        for w in swa_windows:
            if w != 2048:
                continue  # Muse native export window is 2048 (ring_rows=2112); 512/4096 benchmarked in paged
            ring_rows = f.ring_rows
            prog_swa = compile_attention_aot(
                heads=f.q_heads, kind="swa", route="decode", max_rows=4096, ring_rows=ring_rows,
                window=w, kv_cache="i8",
            )
            ring = _pack_random_k1_i8_pages(max_c * (ring_rows // 64), 64, f.kv_heads, f.head_dim)
            step = ring[: max_c * max(q_lens)].contiguous()
            for c in concurrencies:
                for q_len in q_lens:
                    rows = c * q_len
                    q = torch.randn((rows, f.q_heads, f.head_dim), dtype=torch.bfloat16, device=device)
                    out = torch.empty_like(q)
                    ctx = max(w + q_len, 4096)
                    positions, firsts, _, _ = _q_rows_meta(c, q_len, ctx)
                    ring_ids = torch.repeat_interleave(torch.arange(c, device=device), q_len)
                    slots = ring_ids * ring_rows + (positions % ring_rows)
                    med_us, raw_us = _time_graph_replay(
                        lambda: prog_swa.launch(q, step[:rows], ring, positions, slots, firsts, out, scratch, scalars=[rows]),
                        repeats=10, samples=samples, l2_flush=l2_flush,
                    )
                    bytes_ideal = c * w * 2144
                    gbps = bytes_ideal / (med_us * 1e-6) / 1e9
                    rows_out.append({
                        "track": "cuteafd", "family": "muse", "kind": "swa",
                        "c": c, "q": q_len, "ctx": ctx, "window": w,
                        "median_us": med_us, "gbps_unique_kv": gbps, "raw_us": raw_us,
                    })
                    print(f"[cuteafd] muse_swa  C={c:2d} Q={q_len} W={w:4d}: {med_us:8.2f} us ({gbps:6.1f} GB/s unique)", flush=True)
            del ring, step
            torch.cuda.empty_cache()

    for fname, g in (("inkling_small", INKLING2_SMALL), ("inkling_mini", INKLING2_MINI)):
        if fname not in families:
            continue
        max_ctx = max(contexts)
        max_c = max(concurrencies)
        max_pages = (max_ctx + max(q_lens) + 63) // 64
        max_req_pages = min(max_c * max_pages, (4_000_000_000) // (64 * 2144))
        pool = _pack_random_k1_i8_pages(max_req_pages, 64, g.kv_heads, g.head_dim)
        prog_glob = compile_inkling2_attention_aot(g, kind="global", route="decode", max_rows=128, kv_format="i8")
        scratch_glob = torch.empty(inkling_scratch_bytes(g, "global", "decode", 128), dtype=torch.uint8, device=device)

        for ctx in contexts:
            for c in concurrencies:
                for q_len in q_lens:
                    rows = c * q_len
                    if rows > 128:
                        continue
                    pages = (ctx + q_len + 63) // 64
                    q = torch.randn((rows, g.heads, g.head_dim), dtype=torch.bfloat16, device=device)
                    rel = torch.randn((rows, g.heads, g.extent("global")), dtype=torch.bfloat16, device=device)
                    sinks = torch.randn((rows, g.heads), dtype=torch.float32, device=device)
                    out = torch.empty_like(q)
                    positions, firsts, indices, tile_rows = _q_rows_meta(c, q_len, ctx)
                    tbl = torch.empty((c, pages), dtype=torch.int32, device=device)
                    for b in range(c):
                        base_p = (b * pages) % max(1, max_req_pages - pages)
                        tbl[b] = torch.arange(base_p, base_p + pages, dtype=torch.int32, device=device)
                    repeats = 10 if ctx <= 16384 else (3 if ctx <= 65536 else 1)
                    med_us, raw_us = _time_graph_replay(
                        lambda: prog_glob.launch(
                            q, pool, positions, tbl, indices, firsts, tile_rows, rel, sinks, out, scratch_glob,
                            scalars=(rows, pages, rows),
                        ),
                        repeats=repeats, samples=samples, l2_flush=l2_flush,
                    )
                    bytes_ideal = c * (ctx * 2144 + q_len * g.heads * g.extent("global") * 2)
                    gbps = bytes_ideal / (med_us * 1e-6) / 1e9
                    rows_out.append({
                        "track": "cuteafd", "family": fname, "kind": "global",
                        "c": c, "q": q_len, "ctx": ctx, "window": 0,
                        "median_us": med_us, "gbps_unique_kv": gbps, "raw_us": raw_us,
                    })
                    print(f"[cuteafd] {fname}_glob C={c:2d} Q={q_len} ctx={ctx:6d}: {med_us:8.2f} us ({gbps:6.1f} GB/s unique)", flush=True)

        del pool
        torch.cuda.empty_cache()

        # Local SWA ring=1088, W=1024
        if 1024 in swa_windows or any(w for w in swa_windows):
            w = g.window
            ring_rows = g.ring_rows
            prog_loc = compile_inkling2_attention_aot(g, kind="local", route="decode", max_rows=128, kv_format="i8")
            scratch_loc = torch.empty(inkling_scratch_bytes(g, "local", "decode", 128), dtype=torch.uint8, device=device)
            ring = _pack_random_k1_i8_pages(max_c * (ring_rows // 64), 64, g.kv_heads, g.head_dim)
            step = ring[: max_c * max(q_lens)].contiguous()
            for c in concurrencies:
                for q_len in q_lens:
                    rows = c * q_len
                    if rows > 128:
                        continue
                    q = torch.randn((rows, g.heads, g.head_dim), dtype=torch.bfloat16, device=device)
                    rel = torch.randn((rows, g.heads, g.extent("local")), dtype=torch.bfloat16, device=device)
                    sinks = torch.randn((rows, g.heads), dtype=torch.float32, device=device)
                    out = torch.empty_like(q)
                    ctx = max(w + q_len, 4096)
                    positions, firsts, _, tile_rows = _q_rows_meta(c, q_len, ctx)
                    ring_ids = torch.repeat_interleave(torch.arange(c, device=device), q_len)
                    slots = ring_ids * ring_rows + (positions % ring_rows)
                    med_us, raw_us = _time_graph_replay(
                        lambda: prog_loc.launch(
                            q, step[:rows], ring, positions, slots, firsts, tile_rows, rel, sinks, out, scratch_loc,
                            scalars=(rows, rows),
                        ),
                        repeats=10, samples=samples, l2_flush=l2_flush,
                    )
                    bytes_ideal = c * (w * 2144 + q_len * g.heads * g.extent("local") * 2)
                    gbps = bytes_ideal / (med_us * 1e-6) / 1e9
                    rows_out.append({
                        "track": "cuteafd", "family": fname, "kind": "local",
                        "c": c, "q": q_len, "ctx": ctx, "window": w,
                        "median_us": med_us, "gbps_unique_kv": gbps, "raw_us": raw_us,
                    })
                    print(f"[cuteafd] {fname}_loc  C={c:2d} Q={q_len} W={w:4d}: {med_us:8.2f} us ({gbps:6.1f} GB/s unique)", flush=True)
            del ring, step
            torch.cuda.empty_cache()

    if "qwen38" in families:
        g = QWEN38_27B
        max_ctx = max(contexts)
        max_c = max(concurrencies)
        max_pages = (max_ctx + max(q_lens) + 63) // 64
        max_req_pages = min(max_c * max_pages, (4_000_000_000) // (64 * 2144))
        pool = _pack_random_k1_i8_pages(max_req_pages, 64, g.kv_heads, g.head_dim)
        prog_s1 = compile_qwen_dense_full_gqa_aot(g, max_rows=64, max_splits=1, kv_format="i8")
        scratch_s1 = torch.empty(qwen_scratch_bytes(g, 64, 1), dtype=torch.uint8, device=device)
        for ctx in contexts:
            for c in concurrencies:
                for q_len in q_lens:
                    rows = c * q_len
                    if rows > 64:
                        continue
                    pages = (ctx + q_len + 63) // 64
                    q = torch.randn((rows, g.heads, g.head_dim), dtype=torch.bfloat16, device=device)
                    out = torch.empty_like(q)
                    positions, _, _, _ = _q_rows_meta(c, q_len, ctx)
                    tbl = torch.empty((rows, pages), dtype=torch.int32, device=device)
                    for b in range(c):
                        base_p = (b * pages) % max(1, max_req_pages - pages)
                        p_vec = torch.arange(base_p, base_p + pages, dtype=torch.int32, device=device)
                        tbl[b * q_len : (b + 1) * q_len] = p_vec
                    repeats = 5 if ctx <= 32768 else 1
                    med_us, raw_us = _time_graph_replay(
                        lambda: prog_s1.launch(q, pool, positions, tbl, out, scratch_s1, scalars=[rows, pages, 1]),
                        repeats=repeats, samples=samples, l2_flush=l2_flush,
                    )
                    bytes_ideal = c * ctx * 2144
                    gbps = bytes_ideal / (med_us * 1e-6) / 1e9
                    rows_out.append({
                        "track": "cuteafd", "family": "qwen38", "kind": "full_s1",
                        "c": c, "q": q_len, "ctx": ctx, "window": 0,
                        "median_us": med_us, "gbps_unique_kv": gbps, "raw_us": raw_us,
                    })
                    print(f"[cuteafd] qwen38_s1   C={c:2d} Q={q_len} ctx={ctx:6d}: {med_us:8.2f} us ({gbps:6.1f} GB/s unique)", flush=True)
        del pool
        torch.cuda.empty_cache()

    return rows_out


def bench_paged_matrix(
    *,
    families: list[str],
    concurrencies: list[int],
    q_lens: list[int],
    contexts: list[int],
    swa_windows: list[int],
    samples: int,
    l2_flush,
    kv_format: str = "bf16",
) -> list[dict]:
    """Benchmark public b12x.attention.paged on the 4 family geometries (BF16/FP8 baseline vs K1 i8)."""
    from b12x.attention import paged
    from b12x.preparation import PreparationSession, PreparedCall

    device = "cuda"
    rows_out: list[dict] = []
    for fname in families:
        f = FAMILIES[fname]
        kv_dtype = torch.bfloat16 if kv_format == "bf16" else torch.float8_e4m3fn
        if f.head_dim == 64:
            rows_out.append({
                "track": "paged", "family": fname, "kv_format": kv_format,
                "status": "unsupported_head_dim_64",
            })
            print(f"[paged] {fname} ({kv_format}): unsupported head_dim=64 in baseline", flush=True)
            continue

        max_ctx = max(contexts)
        max_c = max(concurrencies)
        width = (max_ctx + max(q_lens) + 63) // 64
        num_pages = min(max_c * width, (4_000_000_000) // (2 * 64 * f.kv_heads * f.head_dim * kv_dtype.itemsize))
        k_cache = torch.randn((num_pages, 64, f.kv_heads, f.head_dim), dtype=torch.bfloat16, device=device).to(kv_dtype)
        v_cache = torch.randn((num_pages, 64, f.kv_heads, f.head_dim), dtype=torch.bfloat16, device=device).to(kv_dtype)

        cases = [(-1, ctx) for ctx in contexts]
        for w in swa_windows:
            if w in (512, 1024, 4096):
                cases.append((w - 1, max(w + max(q_lens), 4096)))

        for window_left, ctx in cases:
            if ctx > 32768 and kv_format == "bf16":
                continue
            for c in concurrencies:
                for q_len in q_lens:
                    mode = "decode" if q_len == 1 else "verify"
                    total_q = c * q_len
                    q = torch.randn((total_q, f.q_heads, f.head_dim), dtype=torch.bfloat16, device=device)
                    out = torch.empty_like(q)
                    pages_per_req = (ctx + q_len + 63) // 64
                    pt = torch.empty((c, width), dtype=torch.int32, device=device)
                    for b in range(c):
                        base_p = (b * pages_per_req) % max(1, num_pages - pages_per_req)
                        pt[b, :pages_per_req] = torch.arange(base_p, base_p + pages_per_req, dtype=torch.int32, device=device)
                        pt[b, pages_per_req:] = int(pt[b, pages_per_req - 1])
                    cache_seqlens = torch.full((c,), ctx, dtype=torch.int32, device=device)
                    cu_q = torch.arange(0, total_q + 1, q_len, dtype=torch.int32, device=device)
                    kd_sc = torch.ones((c, f.kv_heads), dtype=torch.float32, device=device) if kv_format == "fp8" else None
                    vd_sc = torch.ones((c, f.kv_heads), dtype=torch.float32, device=device) if kv_format == "fp8" else None
                    try:
                        caps = paged.Caps(
                            device=device, mode=mode, dtype=torch.bfloat16, kv_dtype=kv_dtype,
                            num_q_heads=f.q_heads, num_kv_heads=f.kv_heads,
                            head_dim_qk=f.head_dim, head_dim_vo=f.head_dim, page_size=64,
                            max_total_q=total_q, max_batch=c, max_page_table_width=width,
                            max_work_items=max(2048, c * 64), max_partial_rows=max(16384, total_q * 64),
                            num_cache_pages=num_pages, use_cuda_graph=True,
                        )
                        decl = paged.plan(
                            caps,
                            invocation={
                                **dict(paged.invocation_from_tensors(
                                    caps, q=q, k_cache=k_cache, v_cache=v_cache, output=out,
                                    page_table=pt, cache_seqlens=cache_seqlens, cu_seqlens_q=cu_q,
                                    k_descale=kd_sc, v_descale=vd_sc,
                                )),
                                "window_left": window_left,
                            },
                        )
                        holder = {}
                        def prepare_call(state):
                            spec = state.scratch_plan.scratch_specs()[0]
                            sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
                            binding = state.bind(
                                scratch=sc, q=q, k_cache=k_cache, v_cache=v_cache, output=out,
                                page_table=pt, cache_seqlens=cache_seqlens, cu_seqlens_q=cu_q,
                                active_total_q=total_q, window_left=window_left,
                                k_descale=kd_sc, v_descale=vd_sc,
                            )
                            holder["binding"] = binding
                            return PreparedCall(run=lambda: state.run(binding), output=out)
                        with PreparationSession(device=device, autotune=False) as session:
                            res = session.prepare((decl.request(name="paged", prepare_call=prepare_call),))
                            p = res.plans["paged"]
                            b = holder["binding"]
                            med_us, raw_us = _time_graph_replay(
                                lambda: paged.run(binding=b, plan=p),
                                repeats=5 if ctx <= 32768 else 1, samples=samples, l2_flush=l2_flush,
                            )
                            res.close()
                        rows_out.append({
                            "track": "paged", "family": fname, "kv_format": kv_format,
                            "c": c, "q": q_len, "ctx": ctx, "window": window_left,
                            "median_us": med_us, "raw_us": raw_us, "status": "ok",
                        })
                        print(f"[paged:{kv_format}] {fname:13s} C={c:2d} Q={q_len} ctx={ctx:6d} W={window_left:4d}: {med_us:8.2f} us", flush=True)
                    except Exception as exc:
                        rows_out.append({
                            "track": "paged", "family": fname, "kv_format": kv_format,
                            "c": c, "q": q_len, "ctx": ctx, "window": window_left,
                            "status": f"err:{type(exc).__name__}:{exc}",
                        })
                        print(f"[paged:{kv_format}] {fname:13s} C={c:2d} Q={q_len} ctx={ctx:6d} W={window_left:4d}: {type(exc).__name__}: {exc}", flush=True)
        del k_cache, v_cache
        torch.cuda.empty_cache()
    return rows_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", default="muse,inkling_small,inkling_mini,qwen38")
    parser.add_argument("--c", dest="concurrencies", default="1,4,8,16")
    parser.add_argument("--q", dest="q_lens", default="1,2,4,8")
    parser.add_argument("--ctx", dest="contexts", default="8192,32768,65536,131072")
    parser.add_argument("--swa", dest="swa_windows", default="512,1024,2048,4096")
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--skip-invariants", action="store_true")
    parser.add_argument("--skip-cuteafd", action="store_true")
    parser.add_argument("--skip-paged", action="store_true")
    parser.add_argument("--paged-kv", default="fp8")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.cuda.init()
    hw_before = nvidia_smi_gpu_mode_snapshot()
    l2_flush = make_l2_flush_fn(True)

    families = [x.strip() for x in args.families.split(",") if x.strip()]
    concurrencies = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    q_lens = [int(x) for x in args.q_lens.split(",") if x.strip()]
    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    swa_windows = [int(x) for x in args.swa_windows.split(",") if x.strip()]

    invariants: list[dict] = []
    if not args.skip_invariants:
        verify_cuteafd_invariants(invariants)
        print("INVARIANTS:", json.dumps(invariants, indent=2), flush=True)

    timings: list[dict] = []
    if not args.skip_cuteafd:
        timings.extend(bench_cuteafd_matrix(
            families=families, concurrencies=concurrencies, q_lens=q_lens,
            contexts=contexts, swa_windows=swa_windows, samples=args.samples, l2_flush=l2_flush,
        ))
    if not args.skip_paged:
        for fmt in args.paged_kv.split(","):
            fmt = fmt.strip()
            if fmt:
                timings.extend(bench_paged_matrix(
                    families=families, concurrencies=concurrencies, q_lens=q_lens,
                    contexts=contexts, swa_windows=swa_windows, samples=args.samples,
                    l2_flush=l2_flush, kv_format=fmt,
                ))

    hw_after = nvidia_smi_gpu_mode_snapshot()
    payload = {
        "device": torch.cuda.get_device_name(),
        "hw_before": hw_before,
        "hw_after": hw_after,
        "invariants": invariants,
        "timings": timings,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
