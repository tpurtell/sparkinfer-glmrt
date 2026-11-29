"""Measure-First #3 SM120 row curves + SM120/SM121 PTXAS SMEM audit for #2942 K2 MLA kernels.

Usage:
    # SMEM audit only (SM120 or SM121):
    python3 benchmarks/bench_mla_k2_row_curves.py --smem-only

    # Full Measure-First #3 SM120 row curves (run on raptor gpu1/gpu0, never maxq):
    python3 benchmarks/bench_mla_k2_row_curves.py
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from b12x.attention._shared.kv_int_quant import (
    pack_mla_record_torch,
    parse_mla_kv_cache,
    unpack_mla_record_torch,
)
from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference
from b12x.integration.cuteafd._common import GLM53, GLM53_FLASH, exportable_compilation
from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
from b12x.integration.cuteafd.hy4_mla import (
    Hy4MlaGeometry,
    _Hy4Fp8MlaForward,
    _Hy4Swa2WgForward,
    compile_hy4_mla_attention_aot,
    hy4_attention_layout,
)
from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_dense_mla_aot
from b12x.integration.cuteafd.mistral_large4 import Ml4DraftGeometry, compile_draft_attention_aot

SM120_SMEM_LIMIT = 101_376
HBM_PEAK_GBS_PRO6000 = 1792.0


def _print_env_header() -> None:
    props = torch.cuda.get_device_properties(0)
    cc = f"sm_{props.major}{props.minor}"
    commit = "unknown"
    try:
        commit = (
            subprocess.check_output(
                ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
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
    print("=" * 100)
    print(f"K2 Measure-First #3 Benchmark & SMEM Audit")
    print(f"Command : {' '.join(sys.argv)}")
    print(f"Commit  : {commit}")
    print(f"Device  : {props.name} ({cc}, SMs={props.multi_processor_count}, total_mem={props.total_memory / 1e9:.2f} GB)")
    print(f"SMI     : {smi}")
    print("=" * 100, flush=True)


def _extract_embedded_cubins(blob: bytes) -> list[bytes]:
    """Carve embedded CUDA ELF64 cubin images (e_machine == EM_CUDA = 190) from a CuTe AOT .o file."""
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
        if ei_class == 2 and ei_data == 1:  # ELF64 little-endian
            e_machine = struct.unpack_from("<H", blob, idx + 18)[0]
            if e_machine == 190:  # EM_CUDA
                e_phoff, e_shoff = struct.unpack_from("<QQ", blob, idx + 32)
                e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from("<HHHH", blob, idx + 54)
                end = max(
                    64,
                    e_phoff + e_phentsize * e_phnum,
                    e_shoff + e_shentsize * e_shnum,
                )
                for s in range(e_shnum):
                    sh_off = idx + e_shoff + s * e_shentsize
                    if sh_off + 40 <= len(blob):
                        sh_type = struct.unpack_from("<I", blob, sh_off + 4)[0]
                        s_offset, s_size = struct.unpack_from("<QQ", blob, sh_off + 24)
                        if sh_type != 8:  # != SHT_NOBITS
                            end = max(end, s_offset + s_size)
                if idx + end <= len(blob):
                    images.append(blob[idx : idx + end])
                    pos = idx + end
                    continue
        pos = idx + 4
    return images


def _dump_cubin_resources(prog, label: str) -> list[dict[str, object]]:
    """Export an AotProgram compiled under exportable_compilation() and parse cuobjdump resource usage."""
    results: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as td:
        prog.export_to_c(td, label, "audit_" + label)
        obj_files = sorted(Path(td).glob("*.o"))
        if not obj_files:
            return results
        cubins = _extract_embedded_cubins(obj_files[0].read_bytes())
        for ci, cbytes in enumerate(cubins):
            cpath = Path(td) / f"{label}_{ci}.cubin"
            cpath.write_bytes(cbytes)
            try:
                out = subprocess.check_output(
                    ["cuobjdump", "--dump-resource-usage", str(cpath)],
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            except Exception as exc:
                results.append({"function": f"cuobjdump_err:{exc}", "reg": -1, "stack": -1, "smem": -1, "lmem": -1})
                continue
            cur_fn = None
            for line in out.splitlines():
                m_fn = re.search(r"Function\s+(\S+):", line)
                if m_fn:
                    cur_fn = m_fn.group(1)
                m_res = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", line)
                if m_res:
                    results.append(
                        {
                            "function": cur_fn or f"cubin_{ci}",
                            "reg": int(m_res.group(1)),
                            "stack": int(m_res.group(2)),
                            "smem": int(m_res.group(3)),
                            "lmem": int(m_res.group(4)),
                        }
                    )
    return results


def run_smem_audit() -> None:
    print("\n### Hy4 SMEM Compile Gate Audit (CuTe Storage + PTXAS cuobjdump Resource Usage)")
    print(f"Limit: {SM120_SMEM_LIMIT:,} bytes")
    print(
        f"{'Kernel':<34} {'Fmt':<8} {'RecB':>5} {'CuTe_SMEM':>10} {'PTXAS_SMEM':>11} "
        f"{'REG':>5} {'LMEM':>6} {'Margin':>9} {'Status':>7}"
    )
    print("-" * 104)
    formats = ("fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8")
    all_ok = True
    for kv_cache in formats:
        lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
        cases = [
            (
                "_Hy4Fp8MlaForward(hpb=32,DSA)",
                _Hy4Fp8MlaForward(
                    num_heads=32, hpb=32, bi=32, page_size=1, window_size=None, max_splits=16, kv_layout=lay
                ),
                lambda kc=kv_cache: compile_hy4_mla_attention_aot(
                    Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kc),
                    max_rows=16,
                    max_context=2048,
                    mode="decode",
                    page_size=1,
                ),
            ),
            (
                "_Hy4Fp8MlaForward(hpb=16,DSA-TP2)",
                _Hy4Fp8MlaForward(
                    num_heads=16, hpb=16, bi=32, page_size=1, window_size=None, max_splits=16, kv_layout=lay
                ),
                lambda kc=kv_cache: compile_hy4_mla_attention_aot(
                    Hy4MlaGeometry(heads=16, window_size=None, kv_cache=kc),
                    max_rows=16,
                    max_context=2048,
                    mode="decode",
                    page_size=1,
                ),
            ),
            (
                "_Hy4Swa2WgForward(hpb=8,SWA512)",
                _Hy4Swa2WgForward(num_heads=64, page_size=64, window_size=512, kv_layout=lay),
                lambda kc=kv_cache: compile_hy4_mla_attention_aot(
                    Hy4MlaGeometry(heads=64, window_size=512, kv_cache=kc),
                    max_rows=16,
                    max_context=2048,
                    mode="extend",
                    page_size=64,
                ),
            ),
        ]
        for label, kernel_obj, compile_fn in cases:
            cute_smem = kernel_obj._storage().size_in_bytes()
            with exportable_compilation():
                prog = compile_fn()
            res_list = _dump_cubin_resources(prog, re.sub(r"[^a-zA-Z0-9_]", "_", f"{label}_{kv_cache}"))
            # Pick the forward kernel (largest REG or SHARED, excluding tiny merge kernel)
            fwd_res = max(res_list, key=lambda r: (int(r["smem"]), int(r["reg"]))) if res_list else {"smem": -1, "reg": -1, "lmem": -1}
            # Note: dynamic SMEM in CuTe DSL is requested at launch (cute_smem) while static PTXAS SHARED is small/0;
            # total SMEM = max(cute_smem, static_smem) or static + dynamic.
            ptx_static_smem = int(fwd_res["smem"])
            lmem_bytes = int(fwd_res["lmem"])
            total_smem = cute_smem + ptx_static_smem
            margin = SM120_SMEM_LIMIT - total_smem
            ok = ptx_static_smem >= 0 and total_smem <= SM120_SMEM_LIMIT and lmem_bytes == 0
            all_ok = all_ok and ok
            print(
                f"{label:<34} {kv_cache:<8} {lay.record_bytes:>5} {cute_smem:>10,} "
                f"{ptx_static_smem:>11,} {int(fwd_res['reg']):>5} {lmem_bytes:>6} "
                f"{margin:>+9,} {'PASS' if ok else 'FAIL':>7}",
                flush=True,
            )
    if not all_ok:
        raise RuntimeError("Hy4 SMEM/LMEM compile gate FAILED (SMEM > 101,376 B or LMEM != 0)!")


def _time_graph_us(fn, *, warmup: int = 8, iters: int = 40) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        g.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(samples), statistics.mean(samples)


def _make_cache_rows(total_slots: int, kv_cache: str, rope_dim: int, device: torch.device) -> torch.Tensor:
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    lat = torch.randn((total_slots, 512), dtype=torch.bfloat16, device=device) * 0.5
    rope = torch.randn((total_slots, rope_dim), dtype=torch.bfloat16, device=device) * 0.5 if rope_dim > 0 else None
    if lay.content_fmt == "bf16":
        t = torch.cat([lat, rope], dim=-1) if rope is not None else lat
        return t.contiguous()
    if lay.content_fmt == "fp8":
        if rope is not None:
            return pack_mla_kv_cache_reference(lat, rope).contiguous()
        # NoPE FP8 (528 B = 512 FP8 + 16 B scales)
        lat_f = lat.float().view(total_slots, 4, 128)
        amax = lat_f.abs().amax(-1).clamp(min=1e-12)
        sc = amax / 448.0
        q8 = (lat_f / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).reshape(total_slots, 512)
        out = torch.empty((total_slots, 528), dtype=torch.uint8, device=device)
        out[:, :512] = q8
        out[:, 512:] = sc.to(torch.float32).contiguous().view(torch.uint8).reshape(total_slots, 16)
        return out
    return pack_mla_record_torch(lat, rope, lay).contiguous()


def bench_glm_sparse(name: str, geom, rope_dim: int, formats: tuple[str, ...], decode_rows: tuple[int, ...], prefill_rows: tuple[int, ...]) -> None:
    topk = int(getattr(geom, "sparse_topk", geom.index_topk))
    print(f"\n### {name} Sparse MLA (heads={geom.heads}, topk={topk}, rope_dim={rope_dim})")
    dev = torch.device("cuda")
    num_pages = 128
    total_slots = num_pages * geom.page_rows

    for route, row_list in (("decode", decode_rows), ("prefill", prefill_rows)):
        max_r = max(row_list)
        print(f"\n  Route: {route}")
        print(f"  {'Format':<10} {'RecB':>5} {'Rows':>5} {'Med_us':>9} {'us/row':>8} {'Eff_GB/s':>9} {'vs_fp8':>8} {'Valid':>6}")
        fp8_med: dict[int, float] = {}
        for kv_cache in formats:
            lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
            raw = _make_cache_rows(total_slots, kv_cache, rope_dim, dev)
            cache = raw.view(torch.uint8).view(num_pages, geom.page_rows * lay.record_bytes).contiguous()
            prog = compile_glm_sparse_mla_aot(geom, route=route, max_rows=max_r, kv_cache=kv_cache)
            scratch = torch.empty((max(1024, prog.scratch_bytes(max_r)["scratch"]),), dtype=torch.uint8, device=dev)
            q_all = torch.randn((max_r, geom.heads, 512 + rope_dim), dtype=torch.bfloat16, device=dev) * 0.3
            idx_all = torch.randint(0, total_slots, (max_r, topk), dtype=torch.int32, device=dev)
            len_all = torch.full((max_r,), topk, dtype=torch.int32, device=dev)
            out_all = torch.empty((max_r, geom.heads, 512), dtype=torch.bfloat16, device=dev)
            for rows in row_list:
                q = q_all[:rows]
                idx = idx_all[:rows]
                lens = len_all[:rows]
                out = out_all[:rows]
                if route == "decode":
                    fn = lambda: prog.launch(q, cache, idx, lens, out, scratch, scalars=(rows, max_r))
                else:
                    fn = lambda: prog.launch(q, cache, idx, lens, out, scratch, scalars=(rows,))
                med_us, _ = _time_graph_us(fn)
                ok = bool(torch.isfinite(out).all().item() and out.float().abs().max().item() > 1e-4)
                if kv_cache == "fp8":
                    fp8_med[rows] = med_us
                ratio = med_us / fp8_med[rows] if rows in fp8_med and fp8_med[rows] > 0 else float("nan")
                # Effective KV traffic (upper bound ignoring cross-row sharing): rows * topk * rec_bytes + Q + O
                bytes_moved = rows * (topk * lay.record_bytes + geom.heads * (512 + rope_dim + 512) * 2)
                gbs = bytes_moved / (med_us * 1e3)
                print(
                    f"  {kv_cache:<10} {lay.record_bytes:>5} {rows:>5} {med_us:>9.2f} {med_us / rows:>8.3f} "
                    f"{gbs:>9.1f} {ratio:>7.3f}x {'OK' if ok else 'BAD':>6}",
                    flush=True,
                )


def bench_hy4() -> None:
    dev = torch.device("cuda")
    formats = ("fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8", "bf16")

    # 1. Hy4 DSA (h=32, topk=2048, page_size=1 — selected-token gather always uses mode="decode")
    print("\n### Hy4 DSA MLA (heads=32, topk=2048, page_size=1)")
    for mode, row_list in (("decode", (1, 4, 16, 64, 256, 1024, 2048)),):
        max_r = max(row_list)
        print(f"\n  Mode: {mode}")
        print(f"  {'Format':<10} {'RecB':>5} {'Rows':>5} {'Med_us':>9} {'us/row':>8} {'Eff_GB/s':>9} {'vs_fp8':>8} {'Valid':>6}")
        fp8_med: dict[int, float] = {}
        seq_len = 2048
        num_pages = 4096
        for kv_cache in formats:
            lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
            g = Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv_cache)
            prog = compile_hy4_mla_attention_aot(g, max_rows=max_r, max_context=2048, mode=mode, page_size=1)
            layout = hy4_attention_layout(g, max_r, max_context=2048, mode=mode)
            raw = _make_cache_rows(num_pages, kv_cache, 64, dev)
            cache = raw.view(num_pages, 1, 576) if kv_cache == "bf16" else raw.view(num_pages, 1, lay.record_bytes)
            scratch = torch.empty((max(1024, layout["scratch_bytes"]),), dtype=torch.uint8, device=dev)
            q_all = torch.randn((max_r, 32, 576), dtype=torch.bfloat16, device=dev) * 0.3
            out_all = torch.empty((max_r, 32, 512), dtype=torch.bfloat16, device=dev)
            lse_all = torch.empty((max_r, 32), dtype=torch.float32, device=dev)
            for rows in row_list:
                batch = rows if mode == "decode" else 1
                pt = torch.randint(0, num_pages, (batch, seq_len), dtype=torch.int32, device=dev)
                seqlens = torch.full((batch,), seq_len, dtype=torch.int32, device=dev)
                cu = torch.arange(batch + 1, dtype=torch.int32, device=dev) if mode == "decode" else torch.tensor([0, rows], dtype=torch.int32, device=dev)
                q = q_all[:rows]
                out = out_all[:rows]
                lse = lse_all[:rows]
                splits = layout["num_splits"]
                fn = lambda: prog.launch(q, cache, pt, seqlens, cu, out, lse, scratch, scalars=(rows, batch, seq_len, splits))
                med_us, _ = _time_graph_us(fn)
                ok = bool(torch.isfinite(out).all().item() and out.float().abs().max().item() > 1e-4)
                if kv_cache == "fp8":
                    fp8_med[rows] = med_us
                ratio = med_us / fp8_med[rows] if rows in fp8_med else float("nan")
                # In extend mode batch=1 shares the 2048 KV rows across all q rows; in decode batch=rows reads per row.
                kv_reads = (rows if mode == "decode" else 1) * seq_len * lay.record_bytes
                bytes_moved = kv_reads + rows * 32 * (576 + 512) * 2
                gbs = bytes_moved / (med_us * 1e3)
                print(
                    f"  {kv_cache:<10} {lay.record_bytes:>5} {rows:>5} {med_us:>9.2f} {med_us / rows:>8.3f} "
                    f"{gbs:>9.1f} {ratio:>7.3f}x {'OK' if ok else 'BAD':>6}",
                    flush=True,
                )

    # 2. Hy4 SWA-512 (h=64, window=512, page_size=64)
    print("\n### Hy4 SWA-512 MLA (heads=64, window=512, page_size=64)")
    for mode, row_list in (("decode", (1, 8, 32)), ("extend", (256, 1024, 2048, 2730, 4096))):
        max_r = max(row_list)
        print(f"\n  Mode: {mode}")
        print(f"  {'Format':<10} {'RecB':>5} {'Rows':>5} {'Med_us':>9} {'us/row':>8} {'Eff_GB/s':>9} {'vs_fp8':>8} {'Valid':>6}")
        fp8_med: dict[int, float] = {}
        num_pages = 128
        for kv_cache in formats:
            lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
            g = Hy4MlaGeometry(heads=64, window_size=512, kv_cache=kv_cache)
            prog = compile_hy4_mla_attention_aot(g, max_rows=max_r, max_context=8192, mode=mode, page_size=64)
            layout = hy4_attention_layout(g, max_r, max_context=8192, mode=mode)
            raw = _make_cache_rows(num_pages * 64, kv_cache, 64, dev)
            cache = raw.view(num_pages, 64, 576) if kv_cache == "bf16" else raw.view(num_pages, 64, lay.record_bytes)
            scratch = torch.empty((max(1024, layout["scratch_bytes"]),), dtype=torch.uint8, device=dev)
            q_all = torch.randn((max_r, 64, 576), dtype=torch.bfloat16, device=dev) * 0.3
            out_all = torch.empty((max_r, 64, 512), dtype=torch.bfloat16, device=dev)
            lse_all = torch.empty((max_r, 64), dtype=torch.float32, device=dev)
            for rows in row_list:
                batch = rows if mode == "decode" else 1
                seq_len = 512 if mode == "decode" else rows
                width = (seq_len + 63) // 64
                pt = torch.randint(0, num_pages, (batch, width), dtype=torch.int32, device=dev)
                seqlens = torch.full((batch,), seq_len, dtype=torch.int32, device=dev)
                cu = torch.arange(batch + 1, dtype=torch.int32, device=dev) if mode == "decode" else torch.tensor([0, rows], dtype=torch.int32, device=dev)
                q = q_all[:rows]
                out = out_all[:rows]
                lse = lse_all[:rows]
                splits = layout["num_splits"]
                fn = lambda: prog.launch(q, cache, pt, seqlens, cu, out, lse, scratch, scalars=(rows, batch, width, splits))
                med_us, _ = _time_graph_us(fn)
                ok = bool(torch.isfinite(out).all().item() and out.float().abs().max().item() > 1e-4)
                if kv_cache == "fp8":
                    fp8_med[rows] = med_us
                ratio = med_us / fp8_med[rows] if rows in fp8_med else float("nan")
                kv_reads = (rows * 512 if mode == "decode" else seq_len) * lay.record_bytes
                bytes_moved = kv_reads + rows * 64 * (576 + 512) * 2
                gbs = bytes_moved / (med_us * 1e3)
                print(
                    f"  {kv_cache:<10} {lay.record_bytes:>5} {rows:>5} {med_us:>9.2f} {med_us / rows:>8.3f} "
                    f"{gbs:>9.1f} {ratio:>7.3f}x {'OK' if ok else 'BAD':>6}",
                    flush=True,
                )


def bench_dense_mla() -> None:
    dev = torch.device("cuda")
    formats = ("fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8", "bf16")

    # 1. Kimi K3 Dense MLA (h=96, ctx=2048)
    print("\n### Kimi K3 Dense MLA (heads=96, ctx=2048, page_size=64)")
    for mode, row_list in (("decode", (1, 8, 32)), ("extend", (256, 1024, 2048))):
        max_r = max(row_list)
        print(f"\n  Mode: {mode}")
        print(f"  {'Format':<10} {'RecB':>5} {'Rows':>5} {'Med_us':>9} {'us/row':>8} {'Eff_GB/s':>9} {'vs_fp8':>8} {'Valid':>6}")
        fp8_med: dict[int, float] = {}
        num_pages = 128
        ctx = 2048
        width = ctx // 64
        for kv_cache in formats:
            lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
            g = KimiMlaGeometry(heads=96, kv_cache=kv_cache)
            prog = compile_kimi_dense_mla_aot(g, max_rows=max_r, max_context=ctx, mode=mode)
            raw = _make_cache_rows(num_pages * 64, kv_cache, 64, dev)
            cache = raw.view(num_pages, 64, 576) if kv_cache == "bf16" else raw.view(num_pages, 64, lay.record_bytes)
            scratch = torch.empty((max(1024, prog.scratch_bytes(max_r)["scratch"]),), dtype=torch.uint8, device=dev)
            q_all = torch.randn((max_r, 96, 576), dtype=torch.bfloat16, device=dev) * 0.3
            out_all = torch.empty((max_r, 96, 512), dtype=torch.bfloat16, device=dev)
            lse_all = torch.empty((max_r, 96), dtype=torch.float32, device=dev)
            splits = prog.geometry["num_splits"] if mode == "decode" else 1
            for rows in row_list:
                batch = rows if mode == "decode" else 1
                pt = torch.randint(0, num_pages, (batch, width), dtype=torch.int32, device=dev)
                seqlens = torch.full((batch,), ctx, dtype=torch.int32, device=dev)
                cu = torch.arange(batch + 1, dtype=torch.int32, device=dev) if mode == "decode" else torch.tensor([0, rows], dtype=torch.int32, device=dev)
                q = q_all[:rows]
                out = out_all[:rows]
                lse = lse_all[:rows]
                fn = lambda: prog.launch(q, cache, pt, seqlens, cu, out, lse, scratch, scalars=(rows, batch, width, splits))
                med_us, _ = _time_graph_us(fn)
                ok = bool(torch.isfinite(out).all().item() and out.float().abs().max().item() > 1e-4)
                if kv_cache == "fp8":
                    fp8_med[rows] = med_us
                ratio = med_us / fp8_med[rows] if rows in fp8_med else float("nan")
                kv_reads = (rows if mode == "decode" else 1) * ctx * lay.record_bytes
                bytes_moved = kv_reads + rows * 96 * (576 + 512) * 2
                gbs = bytes_moved / (med_us * 1e3)
                print(
                    f"  {kv_cache:<10} {lay.record_bytes:>5} {rows:>5} {med_us:>9.2f} {med_us / rows:>8.3f} "
                    f"{gbs:>9.1f} {ratio:>7.3f}x {'OK' if ok else 'BAD':>6}",
                    flush=True,
                )

    # 2. ML4 Draft Dense MLA (h=64, window=2048, block=4)
    print("\n### ML4 Draft Dense MLA (heads=64, window=2048, block=4, page_size=64)")
    print(f"  {'Format':<10} {'RecB':>5} {'Rows':>5} {'Med_us':>9} {'us/row':>8} {'Eff_GB/s':>9} {'vs_fp8':>8} {'Valid':>6}")
    fp8_med = {}
    num_pages = 128
    ctx = 2048
    width = ctx // 64
    batches = (1, 4, 16)
    max_r = max(batches) * 4
    for kv_cache in formats:
        lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
        g = Ml4DraftGeometry(heads=64, kv_cache=kv_cache)
        prog = compile_draft_attention_aot(g, max_rows=max_r, max_context=ctx)
        raw = _make_cache_rows(num_pages * 64, kv_cache, 64, dev)
        cache = raw.view(num_pages, 64, 576) if kv_cache == "bf16" else raw.view(num_pages, 64, lay.record_bytes)
        scratch = torch.empty((max(1024, prog.scratch_bytes(max_r)["scratch"]),), dtype=torch.uint8, device=dev)
        q_all = torch.randn((max_r, 64, 576), dtype=torch.bfloat16, device=dev) * 0.3
        out_all = torch.empty((max_r, 64, 512), dtype=torch.bfloat16, device=dev)
        lse_all = torch.empty((max_r, 64), dtype=torch.float32, device=dev)
        splits = prog.geometry["num_splits"]
        for batch in batches:
            rows = batch * 4
            pt = torch.randint(0, num_pages, (batch, width), dtype=torch.int32, device=dev)
            seqlens = torch.full((batch,), ctx, dtype=torch.int32, device=dev)
            cu = torch.arange(0, rows + 1, 4, dtype=torch.int32, device=dev)
            q = q_all[:rows]
            out = out_all[:rows]
            lse = lse_all[:rows]
            fn = lambda: prog.launch(q, cache, pt, seqlens, cu, out, lse, scratch, scalars=(rows, batch, width, splits, g.softmax_scale))
            med_us, _ = _time_graph_us(fn)
            ok = bool(torch.isfinite(out).all().item() and out.float().abs().max().item() > 1e-4)
            if kv_cache == "fp8":
                fp8_med[rows] = med_us
            ratio = med_us / fp8_med[rows] if rows in fp8_med else float("nan")
            kv_reads = batch * ctx * lay.record_bytes
            bytes_moved = kv_reads + rows * 64 * (576 + 512) * 2
            gbs = bytes_moved / (med_us * 1e3)
            print(
                f"  {kv_cache:<10} {lay.record_bytes:>5} {rows:>5} {med_us:>9.2f} {med_us / rows:>8.3f} "
                f"{gbs:>9.1f} {ratio:>7.3f}x {'OK' if ok else 'BAD':>6}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smem-only", action="store_true")
    parser.add_argument("--sections", default="all", help="Comma list: smem,glm53,glmf,hy4,dense or all")
    args = parser.parse_args()
    sections = set(args.sections.split(",")) if args.sections != "all" else {"smem", "glm53", "glmf", "hy4", "dense"}
    torch.manual_seed(42)
    _print_env_header()
    if "smem" in sections or args.smem_only:
        run_smem_audit()
    if args.smem_only:
        return
    if "glm53" in sections:
        bench_glm_sparse(
            "GLM 5.3",
            GLM53,
            rope_dim=64,
            formats=("fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8", "bf16"),
            decode_rows=(1, 4, 8, 16, 32, 64),
            prefill_rows=(256, 1024, 2048, 2730, 4096),
        )
    if "glmf" in sections:
        bench_glm_sparse(
            "GLM 5.3 Flash (NoPE)",
            GLM53_FLASH,
            rope_dim=0,
            formats=("fp8", "i8", "i4", "bf16"),
            decode_rows=(1, 8, 32),
            prefill_rows=(1024, 2048, 2730, 4096),
        )
    if "hy4" in sections:
        bench_hy4()
    if "dense" in sections:
        bench_dense_mla()
    print("\n### Post-run GPU Telemetry")
    _print_env_header()


if __name__ == "__main__":
    main()
