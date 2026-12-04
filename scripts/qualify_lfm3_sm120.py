#!/usr/bin/env python3
"""Standalone SM120 GPU sanitizer workload and matched warmed row-curve benchmarker for LFM3."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch

from b12x.integration.cuteafd import lfm3, media, pointwise, rope
from b12x.integration.cuteafd.fp8_moe import (
    GEOMETRIES,
    compile_fp8_moe_aot,
    fp8_moe_scratch_bytes,
)

CHECKPOINT_DIR = Path(
    os.environ.get(
        "LFM3_CHECKPOINT_DIR",
        "/mnt/sparknest/hf-home/hub/models--LiquidAI--LFM3-1.7B-NVFP4/"
        "snapshots/cfe4b5eabe33e828256f760f72c0af600ceff0ad",
    )
)
CONTROL_DIR = Path(
    os.environ.get(
        "LFM3_CONTROL_DIR",
        str(
            Path.home()
            / ".cache/cuteafd/fidelity/private/lfm3/controls/"
            "43617342f55ae0557654e080100519476d08e31d77233c223c5d55abe64e99ab"
        ),
    )
)

FULL_KV_FORMATS = ("bf16", "fp8", "i8", "i8:i4", "i4")
SWA_KV_FORMATS = ("bf16", "fp8", "i8")
BENCH_ROWS = (1, 4, 8, 16, 32, 64, 256, 1024, 2048, 4096)


def _gpu_snapshot() -> dict[str, str]:
    fields = [
        "uuid",
        "name",
        "clocks.sm",
        "clocks.mem",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "pstate",
        "clocks_throttle_reasons.active",
    ]
    out = subprocess.check_output(
        ["nvidia-smi", "-i", "0", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return dict(zip(fields, parts))


def _load_ckpt_tensors(names: list[str]) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    res: dict[str, torch.Tensor] = {}
    with safe_open(str(CHECKPOINT_DIR / "model.safetensors"), framework="pt", device="cpu") as f:
        for n in names:
            res[n] = f.get_tensor(n).clone()
    return res


def _real_hidden(rows: int) -> torch.Tensor:
    meta = json.loads((CONTROL_DIR / "reference.json").read_text())
    ctrl_in = torch.frombuffer(bytearray((CONTROL_DIR / "input.bf16").read_bytes()), dtype=torch.bfloat16).reshape(
        meta["rows"], meta["width"]
    )
    if rows <= ctrl_in.shape[0]:
        return ctrl_in[:rows].cuda().contiguous()
    embed = _load_ckpt_tensors(["model.embed_tokens.weight"])["model.embed_tokens.weight"]
    toks = meta["token_ids"]
    vocab = embed.shape[0]
    ids = torch.tensor(
        [(toks[i % len(toks)] + (i // len(toks)) * 997) % vocab for i in range(rows)],
        dtype=torch.long,
    )
    x = embed.index_select(0, ids).clone()
    x[: ctrl_in.shape[0]].copy_(ctrl_in)
    return x.cuda().contiguous()


def _pack_ffn(layer: int, world: int, rank: int = 0):
    pref = f"model.layers.{layer}.feed_forward"
    names = []
    for w in ("w1", "w3", "w2"):
        names += [f"{pref}.{w}.weight", f"{pref}.{w}.weight_scale", f"{pref}.{w}.weight_scale_2", f"{pref}.{w}.input_scale"]
    t = _load_ckpt_tensors(names)
    inter = t[f"{pref}.w1.weight"].shape[0]
    sl = inter // world
    r0, r1 = rank * sl, (rank + 1) * sl

    def pack_s(ws, a, ins):
        return torch.cat([ws.view(torch.uint8).flatten(), a.reshape(1).float().view(torch.uint8), ins.reshape(1).float().view(torch.uint8)]).cuda().contiguous()

    w1 = t[f"{pref}.w1.weight"][r0:r1].unsqueeze(0).cuda().contiguous()
    s1 = pack_s(t[f"{pref}.w1.weight_scale"][r0:r1].unsqueeze(0), t[f"{pref}.w1.weight_scale_2"], t[f"{pref}.w1.input_scale"])
    w3 = t[f"{pref}.w3.weight"][r0:r1].unsqueeze(0).cuda().contiguous()
    s3 = pack_s(t[f"{pref}.w3.weight_scale"][r0:r1].unsqueeze(0), t[f"{pref}.w3.weight_scale_2"], t[f"{pref}.w3.input_scale"])
    w2 = t[f"{pref}.w2.weight"][:, r0 // 2 : r1 // 2].unsqueeze(0).cuda().contiguous()
    s2 = pack_s(t[f"{pref}.w2.weight_scale"][:, r0 // 16 : r1 // 16].unsqueeze(0), t[f"{pref}.w2.weight_scale_2"], t[f"{pref}.w2.input_scale"])
    return w1, s1, w3, s3, w2, s2


def _load_attn(layer: int, world: int, rank: int = 0):
    pref = f"model.layers.{layer}.self_attn"
    kv_heads, heads = 4 // world, 16 // world
    names = [
        f"{pref}.q_proj.weight", f"{pref}.k_proj.weight", f"{pref}.v_proj.weight",
        f"{pref}.gate_proj.weight", f"{pref}.o_proj.weight",
        f"{pref}.q_norm.weight", f"{pref}.k_norm.weight",
        f"model.layers.{layer}.operator_norm.weight",
        f"model.layers.{layer}.post_operator_norm.weight",
        f"model.layers.{layer}.ffn_norm.weight",
        f"model.layers.{layer}.post_ffn_norm.weight",
    ]
    t = _load_ckpt_tensors(names)
    q_w = t[f"{pref}.q_proj.weight"][rank * heads * 128 : (rank + 1) * heads * 128].cuda().contiguous()
    k_w = t[f"{pref}.k_proj.weight"][rank * kv_heads * 128 : (rank + 1) * kv_heads * 128].cuda().contiguous()
    v_w = t[f"{pref}.v_proj.weight"][rank * kv_heads * 128 : (rank + 1) * kv_heads * 128].cuda().contiguous()
    g_w = t[f"{pref}.gate_proj.weight"][rank * heads : (rank + 1) * heads].cuda().contiguous()
    o_w = t[f"{pref}.o_proj.weight"][:, rank * heads * 128 : (rank + 1) * heads * 128].cuda().contiguous()
    return dict(
        q_w=q_w, k_w=k_w, v_w=v_w, g_w=g_w, o_w=o_w,
        qkvg_w=torch.cat([q_w, k_w, v_w, g_w], dim=0).contiguous(),
        q_norm=t[f"{pref}.q_norm.weight"].cuda().contiguous(),
        k_norm=t[f"{pref}.k_norm.weight"].cuda().contiguous(),
        op_norm=t[f"model.layers.{layer}.operator_norm.weight"].cuda().contiguous(),
        post_op_norm=t[f"model.layers.{layer}.post_operator_norm.weight"].cuda().contiguous(),
        ffn_norm=t[f"model.layers.{layer}.ffn_norm.weight"].cuda().contiguous(),
        post_ffn_norm=t[f"model.layers.{layer}.post_ffn_norm.weight"].cuda().contiguous(),
    )


# ---------------------------------------------------------------------------
# Compute-Sanitizer Workload
# ---------------------------------------------------------------------------


def run_sanitizer(scope: str = "all") -> None:
    """Exercise every LFM3 kernel across decode/prefill/boundary shapes under compute-sanitizer."""
    torch.backends.cuda.matmul.allow_tf32 = False
    x4096 = _real_hidden(4096)
    branch4096 = (x4096.float() * 0.6 - 0.05).bfloat16().contiguous()
    w_full = _load_attn(2, 1, 0)
    w_swa = _load_attn(4, 1, 0)

    # RoPE tables
    p_rope = rope.compile_rope_tables_aot(rotary_span=128)
    cos_full = torch.empty((512, 64), dtype=torch.bfloat16, device="cuda")
    sin_full = torch.empty((512, 64), dtype=torch.bfloat16, device="cuda")
    p_rope.launch(cos_full, sin_full, scalars=(512, 1_000_000.0, 1.0, 1.0, 1.0, 1.0))
    cos_swa = torch.empty((512, 64), dtype=torch.bfloat16, device="cuda")
    sin_swa = torch.empty((512, 64), dtype=torch.bfloat16, device="cuda")
    p_rope.launch(cos_swa, sin_swa, scalars=(512, 10_000.0, 1.0, 1.0, 1.0, 1.0))

    shapes = (0, 1, 17, 64, 256, 2048, 4096)

    if scope in ("all", "core"):
        print("[sanitizer] 1/4: Fused norms + aliasing + M=0..4096", flush=True)
        p_rms = lfm3.compile_rms_norm(width=2048, eps=1e-5)
        p_post = lfm3.compile_post_norm_residual(width=2048, eps=1e-5)
        p_sand = lfm3.compile_post_norm_residual_pre_norm(width=2048, eps=1e-5)
        h_out = torch.empty_like(x4096)
        n_out = torch.empty_like(x4096)
        for m in shapes:
            p_rms.launch(x4096, w_full["op_norm"], n_out, scalars=(m,))
            p_rms.launch(n_out, w_full["op_norm"], n_out, scalars=(m,))  # in-place alias
            p_post.launch(x4096, branch4096, w_full["post_op_norm"], h_out, scalars=(m,))
            p_post.launch(h_out, branch4096, w_full["post_op_norm"], h_out, scalars=(m,))  # alias
            p_sand.launch(x4096, branch4096, w_full["post_op_norm"], w_full["ffn_norm"], h_out, n_out, scalars=(m,))
            p_sand.launch(h_out, branch4096, w_full["post_op_norm"], w_full["ffn_norm"], h_out, n_out, scalars=(m,))
        torch.cuda.synchronize()

        print("[sanitizer] 2/4: W4A4 FFN (TP1 & TP2, cap=64 & cap=4096, empty-route) + ShortConv + Embed", flush=True)
        for world in (1, 2):
            ops = _pack_ffn(0, world, 0)
            g = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(world)
            p_dec = compile_fp8_moe_aot(g, route="stream", max_rows=64, wire=False)
            p_pre = compile_fp8_moe_aot(g, route="stream", max_rows=4096, wire=False)
            sc_pre = torch.empty(fp8_moe_scratch_bytes(g, "stream", 4096, False), dtype=torch.uint8, device="cuda")
            ids_zero = torch.zeros((4096, 1), dtype=torch.int32, device="cuda")
            ids_empty = torch.full((64, 1), -1, dtype=torch.int32, device="cuda")
            wts_one = torch.ones((4096, 1), dtype=torch.float32, device="cuda")
            out_ffn = torch.empty_like(x4096)
            for m in (1, 17, 64):
                p_dec.launch(x4096, ids_zero, wts_one, *ops, out_ffn, sc_pre, scalars=(m,))
            p_dec.launch(x4096, ids_empty, wts_one, *ops, out_ffn, sc_pre, scalars=(17,))  # empty route
            for m in (256, 2048, 4096):
                p_pre.launch(x4096, ids_zero, wts_one, *ops, out_ffn, sc_pre, scalars=(m,))
            torch.cuda.synchronize()

            # ShortConv TP1 & TP2
            ch = 2048 // world
            p_conv = lfm3.compile_short_conv(channels=ch, max_rows=4096)
            cw = _load_ckpt_tensors(["model.layers.0.conv.conv.weight"])["model.layers.0.conv.conv.weight"].squeeze(1)[:ch].cuda().contiguous()
            proj = torch.empty((4096, 3 * ch), dtype=torch.bfloat16, device="cuda")
            proj.copy_(x4096[:, :ch].repeat(1, 3))
            hist = torch.zeros((64, 7, ch), dtype=torch.bfloat16, device="cuda")
            conv_out = torch.empty((4096, ch), dtype=torch.bfloat16, device="cuda")
            for m in (1, 17, 64, 256, 2048, 4096):
                # Pack segments of length <= 64 + trailing slot=-1 row when m > 1
                first = torch.tensor([(r // 64) * 64 for r in range(m)], dtype=torch.int32, device="cuda")
                slots = torch.tensor([r // 64 for r in range(m)], dtype=torch.int32, device="cuda")
                if m > 1:
                    slots[-1] = -1
                p_conv.launch(proj, cw, hist, first, slots, conv_out, scalars=(m, 7 * ch))
            torch.cuda.synchronize()

            # Embedding TP1 & TP2
            vocab = 128000 // world
            p_emb = lfm3.compile_embedding(vocab=vocab)
            tbl = _load_ckpt_tensors(["model.embed_tokens.weight"])["model.embed_tokens.weight"][:vocab].cuda().contiguous()
            toks = torch.arange(64, dtype=torch.int32, device="cuda")
            emb_out = torch.empty((64, 2048), dtype=torch.bfloat16, device="cuda")
            p_emb.launch(tbl, toks, emb_out, scalars=(64, 0))
            torch.cuda.synchronize()

    if scope in ("all", "gqa"):
        print("[sanitizer] 3/4: Fused Full GQA (all 5 KV formats, TP1 & TP2, M=0..4096)", flush=True)
        for world in (1, 2):
            kv_heads, heads = 4 // world, 16 // world
            w_l2 = _load_attn(2, world, 0)
            qkvg_w = (heads + 2 * kv_heads) * 128 + heads
            p_qkvg_lin = pointwise.compile_bf16_projection_aot(width=2048, outputs=qkvg_w)
            qkvg_buf = torch.empty((4096, qkvg_w), dtype=torch.bfloat16, device="cuda")
            q_buf = torch.empty((4096, heads, 128), dtype=torch.bfloat16, device="cuda")
            g_buf = torch.empty((4096, heads), dtype=torch.bfloat16, device="cuda")
            o_buf = torch.empty_like(q_buf)

            # Use 32 sequences of 128 tokens (2 pages per seq -> 64 pages total = 4096 slots).
            for fmt in FULL_KV_FORMATS:
                rec = lfm3._gqa_record(kv_heads, fmt)
                dt = torch.bfloat16 if fmt == "bf16" else torch.uint8
                cols = 2 * kv_heads * 128 if fmt == "bf16" else rec
                cache = torch.zeros((64 * 64, cols), dtype=dt, device="cuda")
                p_post_g = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=32, with_gate=True)
                p_post_ng = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=32, with_gate=False)
                p_gqa = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=4096, sliding=False)
                sc = torch.empty(p_gqa.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device="cuda")

                for m in shapes:
                    if m > 0:
                        p_qkvg_lin.launch(x4096, w_l2["qkvg_w"], qkvg_buf, scalars=(m,))
                    alloc_m = max(m, 1)
                    pos = torch.tensor([r % 128 for r in range(alloc_m)], dtype=torch.int64, device="cuda")
                    slots = torch.tensor([r for r in range(alloc_m)], dtype=torch.int64, device="cuda")
                    pages = torch.tensor(
                        [[(r // 128) * 2, (r // 128) * 2 + 1] for r in range(alloc_m)],
                        dtype=torch.int32,
                        device="cuda",
                    )
                    if m >= 17:
                        pos[-1] = -1
                        slots[-1] = -1
                    p_post_g.launch(qkvg_buf, w_l2["q_norm"], w_l2["k_norm"], cos_full, sin_full, pos, slots, q_buf, cache, g_buf, scalars=(m,))
                    if m in (0, 17):
                        p_post_ng.launch(qkvg_buf[:, :-heads].contiguous(), w_l2["q_norm"], w_l2["k_norm"], cos_full, sin_full, pos, slots, q_buf, cache, scalars=(m,))
                    splits = 4 if m <= 64 else 1
                    p_gqa.launch(q_buf, cache, pos, pages, g_buf, o_buf, sc, scalars=(m, 2, splits))
                torch.cuda.synchronize()

    if scope in ("all", "swa"):
        print("[sanitizer] 4/4: Fused SWA (all 3 KV formats, TP1 & TP2, M=0..4096, rows>ring_rows)", flush=True)
        ring_rows = 320
        for world in (1, 2):
            kv_heads, heads = 4 // world, 16 // world
            w_l4 = _load_attn(4, world, 0)
            qkvg_w = (heads + 2 * kv_heads) * 128 + heads
            p_qkvg_lin = pointwise.compile_bf16_projection_aot(width=2048, outputs=qkvg_w)
            qkvg_buf = torch.empty((4096, qkvg_w), dtype=torch.bfloat16, device="cuda")
            q_buf = torch.empty((4096, heads, 128), dtype=torch.bfloat16, device="cuda")
            g_buf = torch.empty((4096, heads), dtype=torch.bfloat16, device="cuda")
            o_buf = torch.empty_like(q_buf)

            for fmt in SWA_KV_FORMATS:
                rec = lfm3._gqa_record(kv_heads, fmt)
                dt = torch.bfloat16 if fmt == "bf16" else torch.uint8
                cols = 2 * kv_heads * 128 if fmt == "bf16" else rec
                ring = torch.zeros((16 * ring_rows, cols), dtype=dt, device="cuda")
                step = torch.zeros((4096, cols), dtype=dt, device="cuda")
                p_post_g = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=64, with_gate=True)
                p_swa = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=4096, sliding=True)

                for m in shapes:
                    if m > 0:
                        p_qkvg_lin.launch(x4096, w_l4["qkvg_w"], qkvg_buf, scalars=(m,))
                    alloc_m = max(m, 1)
                    # Pack segments of 384 rows (> ring_rows=320!) so overwrite-suppression executes cleanly.
                    seg = 384
                    pos = torch.tensor([r % seg for r in range(alloc_m)], dtype=torch.int64, device="cuda")
                    step_slots = torch.arange(alloc_m, dtype=torch.int64, device="cuda")
                    first = torch.tensor([(r // seg) * seg for r in range(alloc_m)], dtype=torch.int32, device="cuda")
                    ring_slots = torch.tensor([(r // seg) * ring_rows + (r % seg) % ring_rows for r in range(alloc_m)], dtype=torch.int64, device="cuda")
                    if m >= 17:
                        ring_slots[-1] = -1
                    p_post_g.launch(qkvg_buf, w_l4["q_norm"], w_l4["k_norm"], cos_swa, sin_swa, pos, step_slots, q_buf, step, g_buf, scalars=(m,))
                    p_swa.launch(q_buf, step, ring, pos, ring_slots, first, g_buf, o_buf, scalars=(m, ring_rows))
                torch.cuda.synchronize()
    print("[sanitizer] ALL LFM3 KERNELS COMPLETED CLEANLY", flush=True)


# ---------------------------------------------------------------------------
# Matched Warmed Row-Curve Benchmarker
# ---------------------------------------------------------------------------


def _time_fn(fn, warmup: int, iters: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_us = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times_us.append(s.elapsed_time(e) * 1000.0)
    times_us.sort()
    n = len(times_us)
    return {
        "median_us": round(statistics.median(times_us), 3),
        "p10_us": round(times_us[int(0.1 * n)], 3),
        "p90_us": round(times_us[int(0.9 * n)], 3),
        "min_us": round(times_us[0], 3),
    }


def _time_interleaved(fn_a, fn_b, warmup: int, iters: int) -> tuple[dict[str, float], dict[str, float]]:
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()
    ta, tb = [], []
    for i in range(iters):
        order = ((fn_a, ta), (fn_b, tb)) if (i % 2 == 0) else ((fn_b, tb), (fn_a, ta))
        for fn, bucket in order:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            bucket.append(s.elapsed_time(e) * 1000.0)
    def summarize(vals):
        s = sorted(vals)
        n = len(s)
        return {
            "median_us": round(statistics.median(s), 3),
            "p10_us": round(s[int(0.1 * n)], 3),
            "p90_us": round(s[int(0.9 * n)], 3),
        }
    paired_ratios = [a / max(b, 1e-6) for a, b in zip(ta, tb)]
    return summarize(ta), summarize(tb), round(statistics.median(paired_ratios), 3)


def _capture_graph(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def run_bench(out_path: Path) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    results: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_before": _gpu_snapshot(),
        "rows": list(BENCH_ROWS),
        "ffn": {},
        "short_conv": {},
        "conv_norms": {},
        "full_gqa_layer": {},
        "swa_layer": {},
    }
    print(f"[bench] GPU before: {results['gpu_before']}", flush=True)

    x4096 = _real_hidden(4096)
    branch4096 = (x4096.float() * 0.6 - 0.05).bfloat16().contiguous()

    # 1. W4A4 FFN (TP1 & TP2)
    print("[bench] 1/5: W4A4 FFN (TP1 & TP2)...", flush=True)
    for world in (1, 2):
        ops = _pack_ffn(0, world, 0)
        g = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(world)
        p_dec = compile_fp8_moe_aot(g, route="stream", max_rows=64, wire=False)
        p_pre = compile_fp8_moe_aot(g, route="stream", max_rows=4096, wire=False)
        sc = torch.empty(fp8_moe_scratch_bytes(g, "stream", 4096, False), dtype=torch.uint8, device="cuda")
        ids = torch.zeros((4096, 1), dtype=torch.int32, device="cuda")
        wts = torch.ones((4096, 1), dtype=torch.float32, device="cuda")
        out = torch.empty_like(x4096)
        table = {}
        for m in BENCH_ROWS:
            prog = p_dec if m <= 64 else p_pre
            wu, it = (20, 80) if m <= 64 else (10, 30)
            fn = lambda p=prog, r=m: p.launch(x4096, ids, wts, *ops, out, sc, scalars=(r,))
            eager = _time_fn(fn, wu, it)
            entry = {"eager": eager}
            if m <= 64:
                gr = _capture_graph(fn)
                entry["graph"] = _time_fn(gr.replay, wu, it)
            table[str(m)] = entry
        results["ffn"][f"tp{world}"] = table
    results["gpu_active_after_ffn"] = _gpu_snapshot()
    print(f"[bench] GPU active (after FFN): {results['gpu_active_after_ffn']}", flush=True)

    # 2. Width-7 ShortConv (TP1 & TP2, kernel-only and full conv op)
    print("[bench] 2/5: ShortConv width-7 (TP1 & TP2)...", flush=True)
    conv_raw = _load_ckpt_tensors(["model.layers.0.conv.in_proj.weight", "model.layers.0.conv.conv.weight", "model.layers.0.conv.out_proj.weight"])
    for world in (1, 2):
        ch = 2048 // world
        p_in = pointwise.compile_bf16_projection_aot(width=2048, outputs=3 * ch)
        p_conv = lfm3.compile_short_conv(channels=ch, max_rows=4096)
        p_out = pointwise.compile_bf16_projection_aot(width=ch, outputs=2048)
        in_w = conv_raw["model.layers.0.conv.in_proj.weight"]
        w_in_r = torch.cat([in_w[:ch], in_w[2048 : 2048 + ch], in_w[4096 : 4096 + ch]], dim=0).cuda().contiguous()
        cw_r = conv_raw["model.layers.0.conv.conv.weight"].squeeze(1)[:ch].cuda().contiguous()
        w_out_r = conv_raw["model.layers.0.conv.out_proj.weight"][:, :ch].cuda().contiguous()
        proj_buf = torch.empty((4096, 3 * ch), dtype=torch.bfloat16, device="cuda")
        conv_buf = torch.empty((4096, ch), dtype=torch.bfloat16, device="cuda")
        y_buf = torch.empty_like(x4096)
        hist = torch.zeros((64, 7, ch), dtype=torch.bfloat16, device="cuda")
        table = {}
        for m in BENCH_ROWS:
            wu, it = (20, 80) if m <= 64 else (10, 30)
            if m <= 64:
                first = torch.arange(m, dtype=torch.int32, device="cuda")
                slots = torch.arange(m, dtype=torch.int32, device="cuda")
            else:
                first = torch.zeros((m,), dtype=torch.int32, device="cuda")
                slots = torch.zeros((m,), dtype=torch.int32, device="cuda")
            p_in.launch(x4096, w_in_r, proj_buf, scalars=(m,))
            fn_kern = lambda r=m, f=first, s=slots: p_conv.launch(proj_buf, cw_r, hist, f, s, conv_buf, scalars=(r, 7 * ch))
            def fn_op(r=m, f=first, s=slots):
                p_in.launch(x4096, w_in_r, proj_buf, scalars=(r,))
                p_conv.launch(proj_buf, cw_r, hist, f, s, conv_buf, scalars=(r, 7 * ch))
                p_out.launch(conv_buf, w_out_r, y_buf, scalars=(r,))
            entry = {
                "conv_kernel_eager": _time_fn(fn_kern, wu, it),
                "conv_block_eager": _time_fn(fn_op, wu, it),
            }
            if m <= 64:
                gr = _capture_graph(fn_op)
                entry["conv_block_graph"] = _time_fn(gr.replay, wu, it)
            table[str(m)] = entry
        results["short_conv"][f"tp{world}"] = table

    # 3. Fused vs Unfused Conv Norm/Residual transitions (6 -> 2 launches)
    print("[bench] 3/5: Conv Norm/Residual Fused (2 launches) vs Unfused (6 launches)...", flush=True)
    w_l2 = _load_attn(2, 1, 0)
    p_leg_rms = pointwise.compile_affine_norm_aot(
        width=2048, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16,
        round_normalized_before_weight=True,
    )
    p_res = media.compile_bf16_residual_add_aot(width=2048)
    p_sand = lfm3.compile_post_norm_residual_pre_norm(width=2048, eps=1e-5)
    dummy_pos = torch.zeros((4096,), dtype=torch.int64, device="cuda")
    tmp1 = torch.empty_like(x4096)
    tmp2 = torch.empty_like(x4096)
    h_buf = x4096.clone()
    norm_table = {}
    for m in BENCH_ROWS:
        wu, it = (20, 100) if m <= 64 else (10, 40)
        def unfused_norms(r=m):
            # 6 launches per layer: post_op_norm + res + ffn_pre_norm + post_ffn_norm + res + next_pre_norm
            p_leg_rms.launch(branch4096, w_l2["post_op_norm"], w_l2["post_op_norm"], w_l2["post_op_norm"], w_l2["post_op_norm"], dummy_pos, tmp1, scalars=(r,))
            p_res.launch(h_buf, tmp1, tmp2, scalars=(r,))
            p_leg_rms.launch(tmp2, w_l2["ffn_norm"], w_l2["ffn_norm"], w_l2["ffn_norm"], w_l2["ffn_norm"], dummy_pos, tmp1, scalars=(r,))
            p_leg_rms.launch(branch4096, w_l2["post_ffn_norm"], w_l2["post_ffn_norm"], w_l2["post_ffn_norm"], w_l2["post_ffn_norm"], dummy_pos, tmp1, scalars=(r,))
            p_res.launch(tmp2, tmp1, h_buf, scalars=(r,))
            p_leg_rms.launch(h_buf, w_l2["op_norm"], w_l2["op_norm"], w_l2["op_norm"], w_l2["op_norm"], dummy_pos, tmp1, scalars=(r,))

        def fused_norms(r=m):
            # 2 launches per layer: 2x sandwich transitions
            p_sand.launch(h_buf, branch4096, w_l2["post_op_norm"], w_l2["ffn_norm"], tmp2, tmp1, scalars=(r,))
            p_sand.launch(tmp2, branch4096, w_l2["post_ffn_norm"], w_l2["op_norm"], h_buf, tmp1, scalars=(r,))

        u_e, f_e, pair_e = _time_interleaved(unfused_norms, fused_norms, wu, it)
        entry = {
            "unfused_eager": u_e,
            "fused_eager": f_e,
            "eager_speedup_x": round(u_e["median_us"] / max(f_e["median_us"], 1e-6), 3),
            "paired_eager_speedup_x": pair_e,
        }
        if m <= 64:
            gu = _capture_graph(unfused_norms)
            gf = _capture_graph(fused_norms)
            u_g, f_g, pair_g = _time_interleaved(gu.replay, gf.replay, wu, it)
            entry["unfused_graph"] = u_g
            entry["fused_graph"] = f_g
            entry["graph_speedup_x"] = round(u_g["median_us"] / max(f_g["median_us"], 1e-6), 3)
            entry["paired_graph_speedup_x"] = pair_g
        norm_table[str(m)] = entry
    results["conv_norms"] = norm_table

    # 4. Fused (6 host / 7 GPU) vs Unfused (17 host / 18 GPU) Full GQA Layer (excl. FFN) across ALL 5 KV formats!
    print("[bench] 4/5: Full GQA Layer Fused (6 launches) vs Unfused (17 launches) across all 5 KV formats...", flush=True)
    p_rope = rope.compile_rope_tables_aot(rotary_span=128)
    cos_full = torch.empty((4096, 64), dtype=torch.bfloat16, device="cuda")
    sin_full = torch.empty((4096, 64), dtype=torch.bfloat16, device="cuda")
    p_rope.launch(cos_full, sin_full, scalars=(4096, 1_000_000.0, 1.0, 1.0, 1.0, 1.0))

    p_q = pointwise.compile_bf16_projection_aot(width=2048, outputs=2048)
    p_kv = pointwise.compile_bf16_projection_aot(width=2048, outputs=512)
    p_g = pointwise.compile_bf16_projection_aot(width=2048, outputs=16)
    p_qkvg = pointwise.compile_bf16_projection_aot(width=2048, outputs=3088)
    p_o = pointwise.compile_bf16_projection_aot(width=2048, outputs=2048)
    p_qnorm = pointwise.compile_affine_norm_aot(width=128, heads=16, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, round_normalized_before_weight=True)
    p_knorm = pointwise.compile_affine_norm_aot(width=128, heads=4, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, round_normalized_before_weight=True)
    p_qrot = lfm3.compile_rotary(heads=16, active_pairs=32)
    p_krot = lfm3.compile_rotary(heads=4, active_pairs=32)
    p_hgate = pointwise.compile_head_gate_aot(heads=16, dim=128)

    q_buf = torch.empty((4096, 16, 128), dtype=torch.bfloat16, device="cuda")
    k_buf = torch.empty((4096, 4, 128), dtype=torch.bfloat16, device="cuda")
    v_buf = torch.empty((4096, 4, 128), dtype=torch.bfloat16, device="cuda")
    g_buf = torch.empty((4096, 16), dtype=torch.bfloat16, device="cuda")
    qn_buf = torch.empty_like(q_buf)
    kn_buf = torch.empty_like(k_buf)
    qr_buf = torch.empty_like(q_buf)
    kr_buf = torch.empty_like(k_buf)
    qkvg_buf = torch.empty((4096, 3088), dtype=torch.bfloat16, device="cuda")
    attn_buf = torch.empty_like(q_buf)
    gated_buf = torch.empty_like(q_buf)
    o_out = torch.empty_like(x4096)

    # Decode context: 2048 tokens (32 pages), Prefill: causal M tokens.
    ctx_decode = 2048
    max_pages = 64  # 4096 slots
    for fmt in FULL_KV_FORMATS:
        rec = lfm3._gqa_record(4, fmt)
        dt = torch.bfloat16 if fmt == "bf16" else torch.uint8
        cols = 2 * 4 * 128 if fmt == "bf16" else rec
        cache = torch.zeros((max_pages * 64, cols), dtype=dt, device="cuda")
        p_pack = lfm3.compile_kv_pack(kv_heads=4, fmt=fmt)
        p_gqa_u_dec = lfm3.compile_gqa(kv_heads=4, fmt=fmt, max_rows=64, sliding=False)
        p_gqa_u_pre = lfm3.compile_gqa(kv_heads=4, fmt=fmt, max_rows=4096, sliding=False)
        p_post_f = lfm3.compile_qkv_post(kv_heads=4, fmt=fmt, active_pairs=32, with_gate=True)
        p_gqa_f_dec = lfm3.compile_gqa_gated(kv_heads=4, fmt=fmt, max_rows=64, sliding=False)
        p_gqa_f_pre = lfm3.compile_gqa_gated(kv_heads=4, fmt=fmt, max_rows=4096, sliding=False)
        sc_gqa = torch.empty(p_gqa_f_pre.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device="cuda")

        # Populate realistic cache contents
        p_qkvg.launch(x4096, w_l2["qkvg_w"], qkvg_buf, scalars=(4096,))
        init_pos = torch.arange(4096, dtype=torch.int64, device="cuda")
        init_slots = torch.arange(4096, dtype=torch.int64, device="cuda")
        p_post_f.launch(qkvg_buf, w_l2["q_norm"], w_l2["k_norm"], cos_full, sin_full, init_pos, init_slots, q_buf, cache, g_buf, scalars=(4096,))
        torch.cuda.synchronize()

        fmt_table = {}
        for m in BENCH_ROWS:
            wu, it = (20, 80) if m <= 64 else (8, 25)
            is_dec = m <= 64
            if is_dec:
                # M decode rows each attending ctx_decode=2048 keys (32 pages), splits=4
                pos = torch.full((m,), ctx_decode - 1, dtype=torch.int64, device="cuda")
                slots = torch.arange(ctx_decode, ctx_decode + m, dtype=torch.int64, device="cuda")
                pages = torch.arange(32, dtype=torch.int32, device="cuda").unsqueeze(0).expand(m, -1).contiguous()
                stride, splits = 32, 4
                gqa_u, gqa_f = p_gqa_u_dec, p_gqa_f_dec
            else:
                # Causal prefill of M tokens across M//64 pages, splits=1
                pos = torch.arange(m, dtype=torch.int64, device="cuda")
                slots = torch.arange(m, dtype=torch.int64, device="cuda")
                n_pg = (m + 63) // 64
                pages = torch.arange(n_pg, dtype=torch.int32, device="cuda").unsqueeze(0).expand(m, -1).contiguous()
                stride, splits = n_pg, 1
                gqa_u, gqa_f = p_gqa_u_pre, p_gqa_f_pre

            # Unfused steady-state GQA layer (17 host calls excl. FFN):
            # 1: pre_norm, 2-5: q/k/v/g proj, 6-7: q/k norm, 8-9: q/k rope, 10: kv_pack,
            # 11: gqa, 12: head_gate, 13: o_proj, 14-16: post_op + res + ffn_pre, 17-18(post_ffn+res):
            # Note: steady-state post_ffn+res+next_pre is 18->6 when counting next_pre; here we time
            # exact steady-state layer excl. FFN: 17 host calls unfused vs 6 host calls fused!
            def run_unfused(r=m, po=pos, sl=slots, pg=pages, st=stride, sp=splits, gu=gqa_u):
                p_leg_rms.launch(h_buf, w_l2["op_norm"], w_l2["op_norm"], w_l2["op_norm"], w_l2["op_norm"], dummy_pos, tmp1, scalars=(r,))
                p_q.launch(tmp1, w_l2["q_w"], q_buf, scalars=(r,))
                p_kv.launch(tmp1, w_l2["k_w"], k_buf, scalars=(r,))
                p_kv.launch(tmp1, w_l2["v_w"], v_buf, scalars=(r,))
                p_g.launch(tmp1, w_l2["g_w"], g_buf, scalars=(r,))
                p_qnorm.launch(q_buf, w_l2["q_norm"], w_l2["q_norm"], cos_full, sin_full, po, qn_buf, scalars=(r,))
                p_knorm.launch(k_buf, w_l2["k_norm"], w_l2["k_norm"], cos_full, sin_full, po, kn_buf, scalars=(r,))
                p_qrot.launch(qn_buf, cos_full, sin_full, po, qr_buf, scalars=(r,))
                p_krot.launch(kn_buf, cos_full, sin_full, po, kr_buf, scalars=(r,))
                p_pack.launch(kr_buf, v_buf, sl, cache, scalars=(r,))
                gu.launch(qr_buf, cache, po, pg, attn_buf, sc_gqa, scalars=(r, st, sp))
                p_hgate.launch(attn_buf, g_buf, gated_buf, scalars=(r,))
                p_o.launch(gated_buf, w_l2["o_w"], o_out, scalars=(r,))
                p_leg_rms.launch(o_out, w_l2["post_op_norm"], w_l2["post_op_norm"], w_l2["post_op_norm"], w_l2["post_op_norm"], dummy_pos, tmp1, scalars=(r,))
                p_res.launch(h_buf, tmp1, tmp2, scalars=(r,))
                p_leg_rms.launch(tmp2, w_l2["ffn_norm"], w_l2["ffn_norm"], w_l2["ffn_norm"], w_l2["ffn_norm"], dummy_pos, tmp1, scalars=(r,))
                p_leg_rms.launch(branch4096, w_l2["post_ffn_norm"], w_l2["post_ffn_norm"], w_l2["post_ffn_norm"], w_l2["post_ffn_norm"], dummy_pos, tmp1, scalars=(r,))
                p_res.launch(tmp2, tmp1, h_buf, scalars=(r,))

            # Fused steady-state GQA layer (6 host calls excl. FFN: pre_norm folded into prior sandwich!):
            # 1: qkvg_proj, 2: qkvg_post, 3: gqa_gated, 4: o_proj, 5: post_op+res+ffn_pre, 6: post_ffn+res+next_pre
            def run_fused(r=m, po=pos, sl=slots, pg=pages, st=stride, sp=splits, gf=gqa_f):
                p_qkvg.launch(tmp1, w_l2["qkvg_w"], qkvg_buf, scalars=(r,))
                p_post_f.launch(qkvg_buf, w_l2["q_norm"], w_l2["k_norm"], cos_full, sin_full, po, sl, q_buf, cache, g_buf, scalars=(r,))
                gf.launch(q_buf, cache, po, pg, g_buf, gated_buf, sc_gqa, scalars=(r, st, sp))
                p_o.launch(gated_buf, w_l2["o_w"], o_out, scalars=(r,))
                p_sand.launch(h_buf, o_out, w_l2["post_op_norm"], w_l2["ffn_norm"], tmp2, tmp1, scalars=(r,))
                p_sand.launch(tmp2, branch4096, w_l2["post_ffn_norm"], w_l2["op_norm"], h_buf, tmp1, scalars=(r,))

            u_e, f_e, pair_e = _time_interleaved(run_unfused, run_fused, wu, it)
            entry = {
                "ctx": ctx_decode if is_dec else m,
                "splits": splits,
                "unfused_eager": u_e,
                "fused_eager": f_e,
                "eager_speedup_x": round(u_e["median_us"] / max(f_e["median_us"], 1e-6), 3),
                "paired_eager_speedup_x": pair_e,
            }
            if is_dec:
                gr_u = _capture_graph(run_unfused)
                gr_f = _capture_graph(run_fused)
                u_g, f_g, pair_g = _time_interleaved(gr_u.replay, gr_f.replay, wu, it)
                entry["unfused_graph"] = u_g
                entry["fused_graph"] = f_g
                entry["graph_speedup_x"] = round(u_g["median_us"] / max(f_g["median_us"], 1e-6), 3)
                entry["paired_graph_speedup_x"] = pair_g
            fmt_table[str(m)] = entry
        results["full_gqa_layer"][fmt] = fmt_table
        print(
            f"  full_gqa {fmt}: M=1 eager {fmt_table['1']['unfused_eager']['median_us']}->{fmt_table['1']['fused_eager']['median_us']}us "
            f"({fmt_table['1']['eager_speedup_x']}x), graph {fmt_table['1']['unfused_graph']['median_us']}->{fmt_table['1']['fused_graph']['median_us']}us "
            f"({fmt_table['1']['graph_speedup_x']}x); M=4096 {fmt_table['4096']['unfused_eager']['median_us']}->{fmt_table['4096']['fused_eager']['median_us']}us "
            f"({fmt_table['4096']['eager_speedup_x']}x)",
            flush=True,
        )
    results["gpu_active_after_gqa"] = _gpu_snapshot()
    print(f"[bench] GPU active (after GQA): {results['gpu_active_after_gqa']}", flush=True)

    # 5. Fused vs Unfused SWA Layer (all 3 KV formats)
    print("[bench] 5/5: SWA Layer Fused vs Unfused across all 3 KV formats...", flush=True)
    w_l4 = _load_attn(4, 1, 0)
    cos_swa = torch.empty((4096, 64), dtype=torch.bfloat16, device="cuda")
    sin_swa = torch.empty((4096, 64), dtype=torch.bfloat16, device="cuda")
    p_rope.launch(cos_swa, sin_swa, scalars=(4096, 10_000.0, 1.0, 1.0, 1.0, 1.0))
    p_qrot64 = lfm3.compile_rotary(heads=16, active_pairs=64)
    p_krot64 = lfm3.compile_rotary(heads=4, active_pairs=64)
    ring_rows = 320

    for fmt in SWA_KV_FORMATS:
        rec = lfm3._gqa_record(4, fmt)
        dt = torch.bfloat16 if fmt == "bf16" else torch.uint8
        cols = 2 * 4 * 128 if fmt == "bf16" else rec
        ring = torch.zeros((64 * ring_rows, cols), dtype=dt, device="cuda")
        step = torch.zeros((4096, cols), dtype=dt, device="cuda")
        p_pack = lfm3.compile_kv_pack(kv_heads=4, fmt=fmt)
        p_swa_u_dec = lfm3.compile_gqa(kv_heads=4, fmt=fmt, max_rows=64, sliding=True)
        p_swa_u_pre = lfm3.compile_gqa(kv_heads=4, fmt=fmt, max_rows=4096, sliding=True)
        p_post_f = lfm3.compile_qkv_post(kv_heads=4, fmt=fmt, active_pairs=64, with_gate=True)
        p_swa_f_dec = lfm3.compile_gqa_gated(kv_heads=4, fmt=fmt, max_rows=64, sliding=True)
        p_swa_f_pre = lfm3.compile_gqa_gated(kv_heads=4, fmt=fmt, max_rows=4096, sliding=True)

        fmt_table = {}
        for m in BENCH_ROWS:
            wu, it = (20, 80) if m <= 64 else (8, 25)
            is_dec = m <= 64
            if is_dec:
                # M decode seqs each at pos=260 (full 256-token window!)
                pos = torch.full((m,), 260, dtype=torch.int64, device="cuda")
                step_slots = torch.arange(m, dtype=torch.int64, device="cuda")
                first = torch.arange(m, dtype=torch.int32, device="cuda")
                rslots = torch.tensor([i * ring_rows + (260 % ring_rows) for i in range(m)], dtype=torch.int64, device="cuda")
                swa_u, swa_f = p_swa_u_dec, p_swa_f_dec
                rr = ring_rows
            else:
                # Causal prefill of M tokens with non-overlapping ring slots (ring_rows=4352 for baseline parity)
                pos = torch.arange(m, dtype=torch.int64, device="cuda")
                step_slots = torch.arange(m, dtype=torch.int64, device="cuda")
                first = torch.zeros((m,), dtype=torch.int32, device="cuda")
                rslots = torch.arange(m, dtype=torch.int64, device="cuda")
                swa_u, swa_f = p_swa_u_pre, p_swa_f_pre
                rr = max(ring_rows, m)

            def run_unfused(r=m, po=pos, sl=step_slots, rs=rslots, fi=first, su=swa_u, rrows=rr):
                p_leg_rms.launch(h_buf, w_l4["op_norm"], w_l4["op_norm"], w_l4["op_norm"], w_l4["op_norm"], dummy_pos, tmp1, scalars=(r,))
                p_q.launch(tmp1, w_l4["q_w"], q_buf, scalars=(r,))
                p_kv.launch(tmp1, w_l4["k_w"], k_buf, scalars=(r,))
                p_kv.launch(tmp1, w_l4["v_w"], v_buf, scalars=(r,))
                p_g.launch(tmp1, w_l4["g_w"], g_buf, scalars=(r,))
                p_qnorm.launch(q_buf, w_l4["q_norm"], w_l4["q_norm"], cos_swa, sin_swa, po, qn_buf, scalars=(r,))
                p_knorm.launch(k_buf, w_l4["k_norm"], w_l4["k_norm"], cos_swa, sin_swa, po, kn_buf, scalars=(r,))
                p_qrot64.launch(qn_buf, cos_swa, sin_swa, po, qr_buf, scalars=(r,))
                p_krot64.launch(kn_buf, cos_swa, sin_swa, po, kr_buf, scalars=(r,))
                p_pack.launch(kr_buf, v_buf, sl, step, scalars=(r,))
                su.launch(qr_buf, step, ring, po, rs, fi, attn_buf, scalars=(r, rrows))
                p_hgate.launch(attn_buf, g_buf, gated_buf, scalars=(r,))
                p_o.launch(gated_buf, w_l4["o_w"], o_out, scalars=(r,))
                p_leg_rms.launch(o_out, w_l4["post_op_norm"], w_l4["post_op_norm"], w_l4["post_op_norm"], w_l4["post_op_norm"], dummy_pos, tmp1, scalars=(r,))
                p_res.launch(h_buf, tmp1, tmp2, scalars=(r,))
                p_leg_rms.launch(tmp2, w_l4["ffn_norm"], w_l4["ffn_norm"], w_l4["ffn_norm"], w_l4["ffn_norm"], dummy_pos, tmp1, scalars=(r,))
                p_leg_rms.launch(branch4096, w_l4["post_ffn_norm"], w_l4["post_ffn_norm"], w_l4["post_ffn_norm"], w_l4["post_ffn_norm"], dummy_pos, tmp1, scalars=(r,))
                p_res.launch(tmp2, tmp1, h_buf, scalars=(r,))

            def run_fused(r=m, po=pos, sl=step_slots, rs=rslots, fi=first, sf=swa_f, rrows=rr):
                p_qkvg.launch(tmp1, w_l4["qkvg_w"], qkvg_buf, scalars=(r,))
                p_post_f.launch(qkvg_buf, w_l4["q_norm"], w_l4["k_norm"], cos_swa, sin_swa, po, sl, q_buf, step, g_buf, scalars=(r,))
                sf.launch(q_buf, step, ring, po, rs, fi, g_buf, gated_buf, scalars=(r, rrows))
                p_o.launch(gated_buf, w_l4["o_w"], o_out, scalars=(r,))
                p_sand.launch(h_buf, o_out, w_l4["post_op_norm"], w_l4["ffn_norm"], tmp2, tmp1, scalars=(r,))
                p_sand.launch(tmp2, branch4096, w_l4["post_ffn_norm"], w_l4["op_norm"], h_buf, tmp1, scalars=(r,))

            u_e, f_e, pair_e = _time_interleaved(run_unfused, run_fused, wu, it)
            entry = {
                "unfused_eager": u_e,
                "fused_eager": f_e,
                "eager_speedup_x": round(u_e["median_us"] / max(f_e["median_us"], 1e-6), 3),
                "paired_eager_speedup_x": pair_e,
            }
            if is_dec:
                gr_u = _capture_graph(run_unfused)
                gr_f = _capture_graph(run_fused)
                u_g, f_g, pair_g = _time_interleaved(gr_u.replay, gr_f.replay, wu, it)
                entry["unfused_graph"] = u_g
                entry["fused_graph"] = f_g
                entry["graph_speedup_x"] = round(u_g["median_us"] / max(f_g["median_us"], 1e-6), 3)
                entry["paired_graph_speedup_x"] = pair_g
            fmt_table[str(m)] = entry
        results["swa_layer"][fmt] = fmt_table
        print(
            f"  swa {fmt}: M=1 eager {fmt_table['1']['unfused_eager']['median_us']}->{fmt_table['1']['fused_eager']['median_us']}us "
            f"({fmt_table['1']['paired_eager_speedup_x']}x), graph {fmt_table['1']['unfused_graph']['median_us']}->{fmt_table['1']['fused_graph']['median_us']}us "
            f"({fmt_table['1']['paired_graph_speedup_x']}x); M=4096 {fmt_table['4096']['unfused_eager']['median_us']}->{fmt_table['4096']['fused_eager']['median_us']}us "
            f"({fmt_table['4096']['paired_eager_speedup_x']}x)",
            flush=True,
        )
    results["gpu_active_after_swa"] = _gpu_snapshot()
    print(f"[bench] GPU active (after SWA): {results['gpu_active_after_swa']}", flush=True)

    results["gpu_after"] = _gpu_snapshot()
    print(f"[bench] GPU after: {results['gpu_after']}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[bench] wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sanitizer", "bench"), required=True)
    parser.add_argument("--scope", choices=("all", "core", "gqa", "swa"), default="all")
    parser.add_argument("--out", type=Path, default=Path("/tmp/lfm3_sm120_bench.json"))
    args = parser.parse_args()
    if args.mode == "sanitizer":
        run_sanitizer(args.scope)
    else:
        run_bench(args.out)


if __name__ == "__main__":
    main()
