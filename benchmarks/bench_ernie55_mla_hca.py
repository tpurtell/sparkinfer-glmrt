"""ERNIE 5.5 Flash MLA-DSA + HCA Attention benchmark & PTXAS resource audit.

Benchmarks the shipped ERNIE 5.5 Flash AOT kernels on realistic k8-compact
serving geometry across concurrency C in {1, 4, 8, 16}, speculative verify
widths Q in {1, 2, 4, 8}, and context lengths {2K, 8K, 32K, 64K, 128K}:
  - ernie55_mla_attention (fp8, i8, i8:i8, plus optional bf16/i4/i4:i8)
  - ernie55_hca (heads=64 TP1, heads=32 TP2)
  - ernie55_mla_rank_pack (fp8, i8, i8:i8; strides 576 & 640)

Uses CUDA graph replay with optional L2 flush between replays (default ON to
match inter-layer HBM-cold serving conditions while preserving intra-kernel
L2 reuse across heads and speculative verify tokens).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from b12x.attention._shared.kv_int_quant import pack_mla_record_torch, parse_mla_kv_cache
from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference
from b12x.attention.dsv4_compressor._cute import main_page_bytes
from b12x.integration.cuteafd._common import exportable_compilation
from b12x.integration.cuteafd.ernie55_compressor import compile_ernie55_compressor_pool_aot
from b12x.integration.cuteafd.ernie55_hca import compile_ernie55_hca_aot
from b12x.integration.cuteafd.ernie55_mla_dsa import (
    HEADS,
    PAGE,
    TOPK,
    UNION,
    WINDOW,
    compile_ernie55_mla_attention_aot,
    compile_ernie55_mla_rank_pack_aot,
)

SM120_SMEM_LIMIT = 101_376
HBM_PEAK_GBS_PRO6000 = 1792.0


def _covering_pages(context: int, page_tokens: int) -> int:
    """Include the final partially occupied logical page."""
    return (context + page_tokens - 1) // page_tokens


def _gpu_telemetry(commit_override: str | None = None) -> dict[str, str]:
    props = torch.cuda.get_device_properties(0)
    commit = commit_override or "unknown"
    dirty = "unknown"
    repo_root = str(Path(__file__).resolve().parents[1])
    try:
        if commit_override is None:
            commit = subprocess.check_output(
                ["git", "-C", repo_root, "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        status = subprocess.check_output(
            ["git", "-C", repo_root, "status", "--short"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = "dirty" if status else "clean"
    except Exception:
        pass
    smi = "unavailable"
    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,pstate,clocks_event_reasons.active",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass
    return {
        "device": f"{props.name} (sm_{props.major}{props.minor}, SMs={props.multi_processor_count}, total_mem_gb={props.total_memory / 1e9:.2f})",
        "commit": commit,
        "worktree": dirty,
        "smi": smi,
    }


def _print_header(tag: str, commit_override: str | None = None) -> dict[str, str]:
    info = _gpu_telemetry(commit_override)
    print("=" * 104, flush=True)
    print(f"ERNIE 5.5 Flash MLA-DSA + HCA Benchmark ({tag})", flush=True)
    print(f"Command  : {' '.join(sys.argv)}", flush=True)
    print(f"Commit   : {info['commit']} ({info['worktree']})", flush=True)
    print(f"Device   : {info['device']}", flush=True)
    print(f"SMI      : {info['smi']}", flush=True)
    print("=" * 104, flush=True)
    return info


def _extract_embedded_cubins(blob: bytes) -> list[bytes]:
    import struct

    images: list[bytes] = []
    pos = 0
    magic = b"\x7fELF"
    while True:
        idx = blob.find(magic, pos)
        if idx < 0 or idx + 64 > len(blob):
            break
        ei_class = blob[idx + 4]
        ei_data = blob[idx + 5]
        if ei_class == 2 and ei_data == 1:
            e_machine = struct.unpack_from("<H", blob, idx + 18)[0]
            if e_machine == 190:
                e_phoff, e_shoff = struct.unpack_from("<QQ", blob, idx + 32)
                e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from("<HHHH", blob, idx + 54)
                end = max(64, e_phoff + e_phentsize * e_phnum, e_shoff + e_shentsize * e_shnum)
                for s in range(e_shnum):
                    sh_off = idx + e_shoff + s * e_shentsize
                    if sh_off + 40 <= len(blob):
                        sh_type = struct.unpack_from("<I", blob, sh_off + 4)[0]
                        s_offset, s_size = struct.unpack_from("<QQ", blob, sh_off + 24)
                        if sh_type != 8:
                            end = max(end, s_offset + s_size)
                if idx + end <= len(blob):
                    images.append(blob[idx : idx + end])
                    pos = idx + end
                    continue
        pos = idx + 4
    return images


def _dump_resources(compile_fn, label: str) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    with exportable_compilation():
        prog = compile_fn()
        with tempfile.TemporaryDirectory() as td:
            prog.export_to_c(td, label, "audit_" + label)
            objs = sorted(Path(td).glob("*.o"))
            if not objs:
                return results
            for ci, cbytes in enumerate(_extract_embedded_cubins(objs[0].read_bytes())):
                cpath = Path(td) / f"{label}_{ci}.cubin"
                cpath.write_bytes(cbytes)
                out = subprocess.check_output(
                    ["cuobjdump", "--dump-resource-usage", str(cpath)],
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                cur_fn = None
                for line in out.splitlines():
                    m_fn = re.search(r"Function\s+(\S+):", line)
                    if m_fn:
                        cur_fn = m_fn.group(1)
                    m_res = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", line)
                    if m_res:
                        results.append(
                            {
                                "program": label,
                                "function": cur_fn or f"cubin_{ci}",
                                "reg": int(m_res.group(1)),
                                "stack": int(m_res.group(2)),
                                "shared": int(m_res.group(3)),
                                "local": int(m_res.group(4)),
                            }
                        )
    return results


def run_resource_audit(mla_formats: tuple[str, ...]) -> list[dict[str, object]]:
    print("\n### PTXAS Kernel Resource Usage Audit (cuobjdump)", flush=True)
    print(f"{'Program':<34} {'REG':>5} {'STACK':>6} {'SHARED':>8} {'LOCAL':>6} {'Function'}", flush=True)
    print("-" * 100, flush=True)
    rows: list[dict[str, object]] = []
    targets = [
        (f"ernie55_mla_attention_{k.replace(':', '_')}", lambda kind=k: compile_ernie55_mla_attention_aot(kind=kind))
        for k in mla_formats
    ] + [
        (f"ernie55_mla_rank_pack_{k.replace(':', '_')}", lambda kind=k: compile_ernie55_mla_rank_pack_aot(kind=kind, kv_a_stride=640))
        for k in mla_formats
    ] + [
        ("ernie55_hca_h32", lambda: compile_ernie55_hca_aot(heads=32)),
        ("ernie55_hca_h64", lambda: compile_ernie55_hca_aot(heads=64)),
        ("ernie55_compressor_pool", lambda: compile_ernie55_compressor_pool_aot()),
    ]
    for label, fn in targets:
        for res in _dump_resources(fn, label):
            rows.append(res)
            print(
                f"{res['program']:<34} {res['reg']:>5} {res['stack']:>6} {res['shared']:>8,} {res['local']:>6} {res['function']}",
                flush=True,
            )
    return rows


def _time_graph_us(
    fn,
    *,
    flush_buf: torch.Tensor | None,
    warmup: int = 8,
    iters: int = 32,
) -> tuple[float, float, float]:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for w in range(warmup):
        if flush_buf is not None:
            flush_buf.fill_(w)
        g.replay()
    torch.cuda.synchronize()
    samples: list[float] = []
    for it in range(iters):
        if flush_buf is not None:
            flush_buf.fill_(it + 100)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        g.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    del g
    return statistics.median(samples), min(samples), statistics.mean(samples)


def _make_mla_cache(total_slots: int, kind: str, device: torch.device) -> torch.Tensor:
    lay = parse_mla_kv_cache(kind)
    # Use deterministic non-trivial patterns to avoid zero-scale edge behavior without allocating giant BF16 buffers.
    base_slots = min(total_slots, 4096)
    lat = torch.randn((base_slots, 512), dtype=torch.bfloat16, device=device) * 0.4
    rope = torch.randn((base_slots, 64), dtype=torch.bfloat16, device=device) * 0.4
    if kind == "bf16":
        tile = torch.cat([lat, rope], dim=-1).contiguous()
    elif kind == "fp8":
        tile = pack_mla_kv_cache_reference(lat, rope).reshape(base_slots, -1).contiguous()
    else:
        tile = pack_mla_record_torch(lat, rope, lay).reshape(base_slots, -1).contiguous()
    reps = (total_slots + base_slots - 1) // base_slots
    return tile.repeat(reps, 1)[:total_slots].contiguous()


def bench_mla_attention(
    formats: tuple[str, ...],
    concurrencies: tuple[int, ...],
    q_widths: tuple[int, ...],
    contexts: tuple[int, ...],
    *,
    flush_buf: torch.Tensor | None,
    warmup: int,
    iters: int,
) -> list[dict[str, object]]:
    dev = torch.device("cuda")
    results: list[dict[str, object]] = []
    max_c = max(concurrencies)
    max_q = max(q_widths)
    max_rows = max_c * max_q
    max_ctx = max(contexts)

    # Scatter physical pages across max_c sequences * max_ctx tokens (permuted pages).
    pages_per_seq = _covering_pages(max_ctx, PAGE)
    total_pages = max_c * pages_per_seq
    pool_tokens = total_pages * PAGE

    # Build deterministic sequence page tables & sparse+window selected indices per (ctx, C, Q).
    g_cpu = torch.Generator().manual_seed(203)
    perm_pages = torch.randperm(total_pages, generator=g_cpu, dtype=torch.int32).to(dev)
    seq_pages = perm_pages.view(max_c, pages_per_seq)

    # Pre-sample realistic per-sequence sorted prefix picks for ctx > 2048 so Q verify rows overlap >90%
    # on prefix and shift by 1 on SWA window, matching real spec-verify locality.
    base_prefix_picks = torch.randint(0, max_ctx - WINDOW, (max_c, TOPK), generator=g_cpu, dtype=torch.int32).to(dev)

    query_all = torch.randn((max_rows, HEADS, 576), dtype=torch.bfloat16, device=dev) * 0.25
    sink = torch.randn((HEADS,), dtype=torch.bfloat16, device=dev) * 0.3
    latent_all = torch.empty((max_rows, HEADS, 512), dtype=torch.bfloat16, device=dev)
    lse_all = torch.empty((max_rows, HEADS), dtype=torch.float32, device=dev)
    prog_ref = compile_ernie55_mla_attention_aot(kind=formats[0])
    mla_scratch = (
        torch.empty((prog_ref.scratch_bytes(max_rows)["scratch"],), dtype=torch.uint8, device=dev)
        if "scratch" in prog_ref.scratch
        else None
    )

    print("\n### ERNIE 5.5 Flash MLA-DSA Attention (`ernie55_mla_attention_*`)", flush=True)
    print(
        f"{'Format':<8} {'RecB':>4} {'C':>3} {'Q':>2} {'Rows':>4} {'Ctx':>6} {'Len':>5} "
        f"{'Med_us':>8} {'Min_us':>8} {'us/row':>7} {'Uniq_MB':>7} {'Eff_GB/s':>8} {'%Peak':>6}",
        flush=True,
    )
    print("-" * 98, flush=True)

    for kind in formats:
        lay = parse_mla_kv_cache(kind)
        cache = _make_mla_cache(pool_tokens, kind, dev)
        prog = compile_ernie55_mla_attention_aot(kind=kind)
        for ctx in contexts:
            eff_len = min(ctx, UNION)
            for c in concurrencies:
                for q_w in q_widths:
                    rows = c * q_w
                    # Build [rows, UNION] selected & [rows] lengths on device.
                    selected = torch.full((rows, UNION), -1, dtype=torch.int32, device=dev)
                    lengths = torch.full((rows,), eff_len, dtype=torch.int32, device=dev)
                    for ci in range(c):
                        for qi in range(q_w):
                            r = ci * q_w + qi
                            pos = ctx - q_w + qi
                            length = pos + 1
                            if length <= UNION:
                                logical = torch.arange(length, dtype=torch.int32, device=dev)
                                lengths[r] = length
                            else:
                                prefix = length - WINDOW
                                picks = ((base_prefix_picks[ci].to(torch.int64) * prefix) // max_ctx).to(torch.int32)
                                swa = torch.arange(prefix, length, dtype=torch.int32, device=dev)
                                logical = torch.cat([picks, swa], dim=0)
                                lengths[r] = UNION
                            ln = int(lengths[r].item())
                            phys = seq_pages[ci, (logical // PAGE).long()] * PAGE + (logical % PAGE)
                            selected[r, :ln] = phys.to(torch.int32)

                    active_len = int(lengths[0].item())
                    # Unique KV slots touched across this batch gives true HBM footprint.
                    valid_slots = selected[selected >= 0]
                    uniq_slots = int(torch.unique(valid_slots).numel())
                    bytes_kv_uniq = uniq_slots * lay.record_bytes
                    bytes_q_o = rows * HEADS * (576 + 512) * 2 + rows * UNION * 4
                    uniq_bytes = bytes_kv_uniq + bytes_q_o

                    q_sub = query_all[:rows]
                    lat_sub = latent_all[:rows]
                    lse_sub = lse_all[:rows]
                    if "scratch" in prog.scratch:
                        sc_bytes = prog.scratch_bytes(rows)["scratch"]
                        sc_sub = mla_scratch[:sc_bytes] if mla_scratch is not None and mla_scratch.numel() >= sc_bytes else torch.empty((sc_bytes,), dtype=torch.uint8, device=dev)
                        fn = lambda qs=q_sub, sel=selected, lens=lengths, lo=lat_sub, ls=lse_sub, sc=sc_sub, r=rows: prog.launch(
                            qs, cache, sel, lens, sink, lo, ls, sc, scalars=(r,)
                        )
                    else:
                        fn = lambda qs=q_sub, sel=selected, lens=lengths, lo=lat_sub, ls=lse_sub, r=rows: prog.launch(
                            qs, cache, sel, lens, sink, lo, ls, scalars=(r,)
                        )
                    med_us, min_us, mean_us = _time_graph_us(
                        fn, flush_buf=flush_buf, warmup=warmup, iters=iters
                    )
                    ok = bool(torch.isfinite(lat_sub).all().item() and lat_sub.float().abs().max().item() > 1e-4)
                    if not ok:
                        raise RuntimeError(f"Non-finite/zero output for mla_attention {kind} C={c} Q={q_w} ctx={ctx}")
                    eff_gbs = uniq_bytes / (med_us * 1e3)
                    pct = 100.0 * eff_gbs / HBM_PEAK_GBS_PRO6000
                    print(
                        f"{kind:<8} {lay.record_bytes:>4} {c:>3} {q_w:>2} {rows:>4} {ctx:>6} {active_len:>5} "
                        f"{med_us:>8.2f} {min_us:>8.2f} {med_us / rows:>7.3f} {uniq_bytes / 1e6:>7.2f} {eff_gbs:>8.1f} {pct:>5.1f}%",
                        flush=True,
                    )
                    results.append(
                        {
                            "op": "mla_attention",
                            "kind": kind,
                            "record_bytes": lay.record_bytes,
                            "c": c,
                            "q": q_w,
                            "rows": rows,
                            "ctx": ctx,
                            "eff_len": active_len,
                            "med_us": round(med_us, 4),
                            "min_us": round(min_us, 4),
                            "mean_us": round(mean_us, 4),
                            "uniq_slots": uniq_slots,
                            "uniq_bytes": uniq_bytes,
                            "eff_gbs": round(eff_gbs, 2),
                        }
                    )
        del cache
        torch.cuda.empty_cache()
    return results


def bench_hca(
    heads_list: tuple[int, ...],
    concurrencies: tuple[int, ...],
    q_widths: tuple[int, ...],
    contexts: tuple[int, ...],
    *,
    flush_buf: torch.Tensor | None,
    warmup: int,
    iters: int,
) -> list[dict[str, object]]:
    dev = torch.device("cuda")
    results: list[dict[str, object]] = []
    max_c = max(concurrencies)
    max_q = max(q_widths)
    max_rows = max_c * max_q
    max_ctx = max(contexts)

    comp_page_bytes = main_page_bytes(128)  # 1728 B (2 records/page)
    table_stride = _covering_pages(max_ctx, 256)   # 2 compressed records per page
    total_comp_pages = max_c * table_stride
    total_swa_slots = max_c * (WINDOW + max_q)

    g_cpu = torch.Generator().manual_seed(307)
    perm_pages = torch.randperm(total_comp_pages, generator=g_cpu, dtype=torch.int32).to(dev)
    comp_pages = perm_pages.view(max_c, table_stride).contiguous()

    # Valid non-NaN E4M3 + BF16 RoPE + UE8M0 bytes (exponent bytes around 120..127).
    comp_cache = torch.empty((total_comp_pages, comp_page_bytes), dtype=torch.uint8, device=dev)
    fp8_sample = (torch.randn((total_comp_pages, 2, 448), dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    rope_sample = (torch.randn((total_comp_pages, 2, 64), dtype=torch.bfloat16, device=dev) * 0.5).view(torch.uint8)
    for slot in range(2):
        comp_cache[:, slot * 576 : slot * 576 + 448] = fp8_sample[:, slot]
        comp_cache[:, slot * 576 + 448 : (slot + 1) * 576] = rope_sample[:, slot]
    comp_cache[:, 1152:].fill_(123)

    swa_cache = torch.empty((total_swa_slots, 584), dtype=torch.uint8, device=dev)
    swa_fp8 = (torch.randn((total_swa_slots, 448), dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    swa_rope = (torch.randn((total_swa_slots, 64), dtype=torch.bfloat16, device=dev) * 0.5).view(torch.uint8)
    swa_cache[:, :448] = swa_fp8
    swa_cache[:, 448:576] = swa_rope
    swa_cache[:, 576:584].fill_(123)

    for heads in heads_list:
        prog = compile_ernie55_hca_aot(heads=heads)
        hca_scratch = (
            torch.empty((prog.scratch_bytes(max_rows)["scratch"],), dtype=torch.uint8, device=dev)
            if "scratch" in prog.scratch
            else None
        )
        q_all = torch.randn((max_rows, heads, 512), dtype=torch.bfloat16, device=dev) * 0.25
        sink = torch.randn((heads,), dtype=torch.float32, device=dev) * 0.3
        out_all = torch.empty((max_rows, heads, 512), dtype=torch.bfloat16, device=dev)
        lse_all = torch.empty((max_rows, heads), dtype=torch.float32, device=dev)

        print(f"\n### ERNIE 5.5 Flash HCA (`ernie55_hca_h{heads}`, heads={heads})", flush=True)
        print(
            f"{'Heads':>5} {'C':>3} {'Q':>2} {'Rows':>4} {'Ctx':>6} {'Keys':>5} "
            f"{'Med_us':>8} {'Min_us':>8} {'us/row':>7} {'Uniq_MB':>7} {'Eff_GB/s':>8} {'%Peak':>6}",
            flush=True,
        )
        print("-" * 88, flush=True)

        for ctx in contexts:
            for c in concurrencies:
                for q_w in q_widths:
                    rows = c * q_w
                    positions = torch.empty((rows,), dtype=torch.int32, device=dev)
                    seq_ids = torch.empty((rows,), dtype=torch.int32, device=dev)
                    swa_slots = torch.empty((rows, WINDOW), dtype=torch.int32, device=dev)
                    for ci in range(c):
                        swa_base = ci * (WINDOW + max_q)
                        for qi in range(q_w):
                            r = ci * q_w + qi
                            pos = ctx - q_w + qi
                            positions[r] = pos
                            seq_ids[r] = ci
                            swa_slots[r] = torch.arange(
                                swa_base + qi, swa_base + qi + WINDOW, dtype=torch.int32, device=dev
                            )
                    pos0 = int(positions[0].item())
                    ncomp = (pos0 + 1) // 128
                    nkeys = ncomp + min(pos0 + 1, WINDOW)
                    # Physical unique records across concurrency C and Q verify tokens:
                    uniq_comp = c * ((ctx + 127) // 128)
                    uniq_swa = c * (WINDOW + q_w - 1)
                    bytes_kv_uniq = uniq_comp * 584 + uniq_swa * 584
                    bytes_q_o = rows * heads * (512 + 512) * 2
                    uniq_bytes = bytes_kv_uniq + bytes_q_o

                    q_sub = q_all[:rows]
                    out_sub = out_all[:rows]
                    lse_sub = lse_all[:rows]
                    if "scratch" in prog.scratch:
                        sc_bytes = prog.scratch_bytes(rows)["scratch"]
                        sc_sub = hca_scratch[:sc_bytes]
                        fn = lambda qs=q_sub, ps=positions, sids=seq_ids, sw=swa_slots, oo=out_sub, ls=lse_sub, sc=sc_sub, r=rows: prog.launch(
                            qs, ps, sids, comp_pages, comp_cache, sw, swa_cache, sink, oo, ls, sc, scalars=(r, table_stride)
                        )
                    else:
                        fn = lambda qs=q_sub, ps=positions, sids=seq_ids, sw=swa_slots, oo=out_sub, ls=lse_sub, r=rows: prog.launch(
                            qs, ps, sids, comp_pages, comp_cache, sw, swa_cache, sink, oo, ls, scalars=(r, table_stride)
                        )
                    med_us, min_us, mean_us = _time_graph_us(
                        fn, flush_buf=flush_buf, warmup=warmup, iters=iters
                    )
                    ok = bool(torch.isfinite(out_sub).all().item() and out_sub.float().abs().max().item() > 1e-4)
                    if not ok:
                        raise RuntimeError(f"Non-finite/zero output for hca_h{heads} C={c} Q={q_w} ctx={ctx}")
                    eff_gbs = uniq_bytes / (med_us * 1e3)
                    pct = 100.0 * eff_gbs / HBM_PEAK_GBS_PRO6000
                    print(
                        f"{heads:>5} {c:>3} {q_w:>2} {rows:>4} {ctx:>6} {nkeys:>5} "
                        f"{med_us:>8.2f} {min_us:>8.2f} {med_us / rows:>7.3f} {uniq_bytes / 1e6:>7.2f} {eff_gbs:>8.1f} {pct:>5.1f}%",
                        flush=True,
                    )
                    results.append(
                        {
                            "op": f"hca_h{heads}",
                            "heads": heads,
                            "c": c,
                            "q": q_w,
                            "rows": rows,
                            "ctx": ctx,
                            "keys": nkeys,
                            "med_us": round(med_us, 4),
                            "min_us": round(min_us, 4),
                            "mean_us": round(mean_us, 4),
                            "uniq_bytes": uniq_bytes,
                            "eff_gbs": round(eff_gbs, 2),
                        }
                    )
    del comp_cache, swa_cache
    torch.cuda.empty_cache()
    return results


def bench_rank_pack(
    formats: tuple[str, ...],
    rows_list: tuple[int, ...],
    strides: tuple[int, ...],
    *,
    flush_buf: torch.Tensor | None,
    warmup: int,
    iters: int,
) -> list[dict[str, object]]:
    dev = torch.device("cuda")
    results: list[dict[str, object]] = []
    max_r = max(rows_list)
    pool_tokens = max(256, max_r * 2)

    q_a = torch.randn((max_r, 1024), dtype=torch.bfloat16, device=dev) * 0.4
    kv_a_base = torch.randn((max_r, 640), dtype=torch.bfloat16, device=dev) * 0.4
    q_w = torch.randn((1024,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    kv_w = torch.randn((512,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    phase = torch.randn((4096, 64), dtype=torch.float32, device=dev)
    positions = torch.arange(max_r, dtype=torch.int32, device=dev)
    slots = (torch.randperm(pool_tokens, dtype=torch.int32, device=dev)[:max_r]).contiguous()
    q_c = torch.empty((max_r, 1024), dtype=torch.bfloat16, device=dev)

    print("\n### ERNIE 5.5 Flash MLA RankPack (`ernie55_mla_rank_pack_*`)", flush=True)
    print(f"{'Format':<8} {'Stride':>6} {'Rows':>5} {'Med_us':>8} {'Min_us':>8} {'Eff_GB/s':>9}", flush=True)
    print("-" * 54, flush=True)

    for kind in formats:
        lay = parse_mla_kv_cache(kind)
        cache = (
            torch.empty((pool_tokens, 576), dtype=torch.bfloat16, device=dev)
            if kind == "bf16"
            else torch.empty((pool_tokens, lay.record_bytes), dtype=torch.uint8, device=dev)
        )
        for stride in strides:
            kv_a = kv_a_base[:, :576].contiguous() if stride == 576 else kv_a_base
            prog = compile_ernie55_mla_rank_pack_aot(kind=kind, kv_a_stride=stride)
            for rows in rows_list:
                fn = lambda r=rows, ka=kv_a: prog.launch(
                    q_a[:r], ka[:r], q_w, kv_w, positions[:r], slots[:r], phase, q_c[:r], cache, scalars=(r,)
                )
                med_us, min_us, mean_us = _time_graph_us(
                    fn, flush_buf=flush_buf, warmup=warmup, iters=iters
                )
                bytes_moved = rows * (1024 * 2 + 576 * 2 + 1024 * 2 + lay.record_bytes) + 1024 * 2 + 512 * 2
                eff_gbs = bytes_moved / (med_us * 1e3)
                print(
                    f"{kind:<8} {stride:>6} {rows:>5} {med_us:>8.2f} {min_us:>8.2f} {eff_gbs:>9.1f}",
                    flush=True,
                )
                results.append(
                    {
                        "op": f"rank_pack_s{stride}",
                        "kind": kind,
                        "stride": stride,
                        "rows": rows,
                        "med_us": round(med_us, 4),
                        "min_us": round(min_us, 4),
                        "mean_us": round(mean_us, 4),
                        "eff_gbs": round(eff_gbs, 2),
                    }
                )
    return results


def bench_hca_pool(
    concurrencies: tuple[int, ...],
    q_widths: tuple[int, ...],
    contexts: tuple[int, ...],
    *,
    flush_buf: torch.Tensor | None,
    warmup: int,
    iters: int,
) -> list[dict[str, object]]:
    dev = torch.device("cuda")
    results: list[dict[str, object]] = []
    max_c = max(concurrencies)
    max_q = max(q_widths)
    max_rows = max_c * max_q
    comp_page_bytes = main_page_bytes(128)

    prog = compile_ernie55_compressor_pool_aot()
    kv = torch.randn((max_rows, 512), dtype=torch.bfloat16, device=dev) * 0.4
    gate = torch.randn((max_rows, 512), dtype=torch.bfloat16, device=dev) * 0.4
    ape = torch.randn((128, 512), dtype=torch.float32, device=dev) * 0.2
    norm = torch.randn((512,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    phase = torch.randn((max(contexts) + 128, 64), dtype=torch.float32, device=dev)
    kv_state = torch.randn((max_c, 256, 512), dtype=torch.float32, device=dev) * 0.3
    sc_state = torch.randn((max_c, 256, 512), dtype=torch.float32, device=dev) * 0.3
    comp_cache = torch.empty((max_c * 4, comp_page_bytes), dtype=torch.uint8, device=dev)

    print("\n### ERNIE 5.5 Flash HCA Compressor Pool (`ernie55_compressor_pool`)", flush=True)
    print(f"{'C':>3} {'Q':>2} {'Rows':>4} {'Ctx':>6} {'Med_us':>8} {'Min_us':>8}", flush=True)
    print("-" * 40, flush=True)

    for ctx in contexts:
        base_pos = ctx - 128 + 127
        for c in concurrencies:
            for q_w in q_widths:
                rows = c * q_w
                meta = torch.empty((rows, 5), dtype=torch.int32, device=dev)
                for ci in range(c):
                    r0 = ci * q_w
                    r1 = r0 + q_w
                    for qi in range(q_w):
                        r = r0 + qi
                        meta[r, 0] = base_pos - (q_w - 1 - qi)
                        meta[r, 1] = ci
                        meta[r, 2] = r0
                        meta[r, 3] = r1
                        meta[r, 4] = ci * 2 if qi == (q_w - 1) else -1
                fn = lambda r=rows, m=meta: prog.launch(
                    kv[:r], gate[:r], ape, norm, phase, m, kv_state, sc_state, comp_cache, scalars=(r,)
                )
                med_us, min_us, mean_us = _time_graph_us(
                    fn, flush_buf=flush_buf, warmup=warmup, iters=iters
                )
                print(f"{c:>3} {q_w:>2} {rows:>4} {ctx:>6} {med_us:>8.2f} {min_us:>8.2f}", flush=True)
                results.append(
                    {
                        "op": "hca_pool",
                        "c": c,
                        "q": q_w,
                        "rows": rows,
                        "ctx": ctx,
                        "med_us": round(med_us, 4),
                        "min_us": round(min_us, 4),
                        "mean_us": round(mean_us, 4),
                    }
                )
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="run")
    p.add_argument("--commit", default=None)
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--sections", default="all", help="Comma list: audit,mla,hca,hca_pool,rank_pack or all")
    p.add_argument("--mla-formats", default="fp8,i8,i8:i8")
    p.add_argument("--hca-heads", default="64,32")
    p.add_argument("--concurrencies", default="1,4,8,16")
    p.add_argument("--q-widths", default="1,2,4,8")
    p.add_argument("--contexts", default="2048,8192,32768,65536,131072")
    p.add_argument("--rank-pack-rows", default="1,2,4,8,16,32,64,128")
    p.add_argument("--rank-pack-strides", default="576,640")
    p.add_argument("--no-l2-flush", action="store_true")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()

    sections = (
        {"audit", "mla", "hca", "hca_pool", "rank_pack"}
        if args.sections == "all"
        else {s.strip() for s in args.sections.split(",") if s.strip()}
    )
    mla_formats = tuple(s.strip() for s in args.mla_formats.split(",") if s.strip())
    hca_heads = tuple(int(s.strip()) for s in args.hca_heads.split(",") if s.strip())
    concurrencies = tuple(int(s.strip()) for s in args.concurrencies.split(",") if s.strip())
    q_widths = tuple(int(s.strip()) for s in args.q_widths.split(",") if s.strip())
    contexts = tuple(int(s.strip()) for s in args.contexts.split(",") if s.strip())
    rp_rows = tuple(int(s.strip()) for s in args.rank_pack_rows.split(",") if s.strip())
    rp_strides = tuple(int(s.strip()) for s in args.rank_pack_strides.split(",") if s.strip())

    torch.manual_seed(42)
    header_info = _print_header(args.label, args.commit)

    # Flush buffer > 128 MB L2 (RTX PRO 6000 L2 = 128 MB) to match cold inter-layer HBM conditions.
    flush_buf = None if args.no_l2_flush else torch.empty((192 * 1024 * 1024 // 4,), dtype=torch.int32, device="cuda")

    payload: dict[str, object] = {
        "label": args.label,
        "l2_flush": not args.no_l2_flush,
        "header": header_info,
        "resources": [],
        "timings": [],
    }

    if "audit" in sections:
        payload["resources"] = run_resource_audit(mla_formats)
    if "mla" in sections:
        payload["timings"].extend(
            bench_mla_attention(
                mla_formats, concurrencies, q_widths, contexts,
                flush_buf=flush_buf, warmup=args.warmup, iters=args.iters,
            )
        )
    if "hca" in sections:
        payload["timings"].extend(
            bench_hca(
                hca_heads, concurrencies, q_widths, contexts,
                flush_buf=flush_buf, warmup=args.warmup, iters=args.iters,
            )
        )
    if "hca_pool" in sections:
        payload["timings"].extend(
            bench_hca_pool(
                concurrencies, q_widths, contexts,
                flush_buf=flush_buf, warmup=args.warmup, iters=args.iters,
            )
        )
    if "rank_pack" in sections:
        payload["timings"].extend(
            bench_rank_pack(
                mla_formats, rp_rows, rp_strides,
                flush_buf=flush_buf, warmup=args.warmup, iters=args.iters,
            )
        )

    footer_info = _gpu_telemetry()
    payload["footer"] = footer_info
    print("\n### Post-run Telemetry", flush=True)
    print(f"SMI: {footer_info['smi']}", flush=True)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote JSON report to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
