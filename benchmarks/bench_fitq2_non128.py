"""Matched GPU benchmark & VRAM report for native packed non-128x128 FITQ 2.0 kernels (#1405).

Compares our native packed CuTe DSL kernels (A16 and A8) against cuBLAS BF16 GEMM
(the ``Bf16Rows`` load-time decode baseline from #1404) on:

1. Ling-3.3-flash ``kv_a_proj_with_mqa`` ``[N=576, K=4096]`` (``plain8``, ``rot_in=128, rot_out=64``):
   - Decode ``m = 1, 8, 64`` (standalone AND ``prerotated=True`` shared with ``q_a_proj``)
   - Prefill ``m = 512, 2048``
2. Ling-3.3-flash ``qwen3_moe_vit`` + ``linear_proj`` vision linears (``fq6``, ``rot_in=16|128, rot_out=1``):
   - ``qkv [3456, 1152]``, ``proj [1152, 1152]``, ``linear_fc1 [4304, 1152]``,
     ``linear_fc2 [1152, 4304]`` (``rot_in=16``), ``linear_proj.0 [4096, 4608]``,
     ``linear_proj.2 [4096, 4096]`` at ``m = 256, 1024, 4096`` (``linear_proj`` at ``64, 256, 1024``).

Measures **strict L2-cold** CUDA graph replay where BOTH the BF16 and packed weight rings
independently exceed ``max(2 * device_L2_cache_size, 96 MiB)`` (``>= 256 MiB`` on SM120 with
128 MiB L2; ``>= 96 MiB`` on SM121 with 24 MiB L2), ensuring apples-to-apples DRAM-cold
streaming without any small payload-count cap. Also reports exact ring slot counts, ring
footprints (MiB), independent FP64 oracle accuracy (cosine, rel L2), a linear-only ViT
GEMM sum estimate, and Ling-3.3-flash VRAM savings.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from b12x.gemm.trellis_linear._fitq2_non128 import (
    fq6_vision_payload_bytes,
    fq6_vision_scratch_bytes,
    plain8_rot64_decode_scratch_bytes,
    plain8_rot64_payload_bytes,
    plain8_rot64_prefill_scratch_bytes,
    stage_fq6_input_major_payload,
    stage_plain8_n64_payload,
)
from b12x.integration.cuteafd.fitq2_non128 import (
    compile_fitq2_fq6_vision_aot,
    compile_fitq2_plain8_rot64_decode_aot,
    compile_fitq2_plain8_rot64_prefill_aot,
)
from tests._reference import fitq2_trellis as ref
from tests._reference import hadamard_rotation as hrot

# Minimum floor for L2-cold rings (actual target is dynamically max(2 * device_L2, 96 MiB)).
_MIN_COLD_RING_BYTES = 96 * 1024 * 1024


def _cold_ring_target_bytes() -> tuple[int, int]:
    """Return ``(l2_cache_bytes, target_ring_bytes)`` ensuring ``target >= max(2 * L2, 96 MiB)``."""
    props = torch.cuda.get_device_properties(0)
    l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
    target = max(2 * l2_bytes, _MIN_COLD_RING_BYTES)
    return l2_bytes, target


def _ring_slots(entry_bytes: int, target_ring_bytes: int) -> int:
    """Compute exact slot count so ``slots * entry_bytes >= target_ring_bytes`` (no small cap)."""
    slots = max(8, (target_ring_bytes + entry_bytes - 1) // entry_bytes)
    assert slots * entry_bytes >= target_ring_bytes, (slots, entry_bytes, target_ring_bytes)
    return slots


def _time_graph_ring(make_calls, *, warmup: int = 4, repeats: int = 7) -> float:
    """Measure median per-call latency (us) via CUDA graph replay over a ring of independent calls."""
    calls = make_calls()
    n_calls = len(calls)
    for _ in range(warmup):
        for fn in calls:
            fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for fn in calls:
            fn()
    torch.cuda.synchronize()
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / n_calls)
    return float(np.median(samples))


def _metrics(got: torch.Tensor, want: torch.Tensor) -> dict:
    g = got.detach().cpu().double()
    w = want.detach().cpu().double()
    delta = g - w
    rel = float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(w))
    cos = float(torch.nn.functional.cosine_similarity(g.flatten(), w.flatten(), dim=0))
    return dict(cosine=cos, rel_l2=rel, max_abs=float(delta.abs().max()), finite=bool(torch.isfinite(g).all()))


def _decode_plain8_bf16_weight(u8_nk: np.ndarray, s_row: np.ndarray, suh: torch.Tensor, svh: torch.Tensor):
    n, k = u8_nk.shape
    wr = ref.rotated(u8_nk, torch.from_numpy(s_row), ref.PLAIN8, (n, k)).double()
    h128 = hrot.hadamard(128)
    h64 = hrot.hadamard(64)
    w = (wr.reshape(n, k // 128, 128) @ h128).reshape(n, k) * suh.cpu().double()[None, :]
    w = (h64 @ w.reshape(n // 64, 64, k)).reshape(n, k) * svh.cpu().double()[:, None]
    return w, w.to(torch.bfloat16).cuda().contiguous()


def _decode_fq6_bf16_weight(streams: np.ndarray, s_row: np.ndarray, suh: torch.Tensor, rot_in: int):
    k16, n16, _ = streams.shape
    k, n = k16 * 16, n16 * 16
    wr = ref.rotated(streams, torch.from_numpy(s_row), "fq6", (n, k)).double()
    hr = hrot.hadamard(rot_in)
    w = (wr.reshape(n, k // rot_in, rot_in) @ hr).reshape(n, k) * suh.cpu().double()[None, :]
    return w, w.to(torch.bfloat16).cuda().contiguous()


def _gpu_info(l2_bytes: int, target_ring_bytes: int) -> dict:
    props = torch.cuda.get_device_properties(0)
    info = dict(
        name=props.name,
        cc=f"{props.major}.{props.minor}",
        sms=props.multi_processor_count,
        vram_gib=round(props.total_memory / (1024**3), 2),
        l2_cache_mib=round(l2_bytes / (1024**2), 2),
        cold_ring_target_mib=round(target_ring_bytes / (1024**2), 2),
    )
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,clocks.sm,clocks.mem,power.draw,clocks_event_reasons.active",
             "--format=csv,noheader", "-i", "0"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
        info["nvidia_smi"] = smi
    except Exception:
        pass
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass
    return info


def bench_kv_a(limit: int, rows_list: tuple[int, ...], target_ring_bytes: int) -> list[dict]:
    k, n = 4096, 576
    max_m = max(rows_list)
    rng = np.random.default_rng(140501)
    u8 = rng.integers(0, 256, (n, k), dtype=np.uint8)
    s_row = rng.uniform(0.002, 0.02, n).astype(np.float32)
    suh = torch.tensor(np.where(rng.random(k) < 0.5, -1.0, 1.0), device="cuda", dtype=torch.float16)
    svh = torch.tensor(np.where(rng.random(n) < 0.5, -1.0, 1.0), device="cuda", dtype=torch.float16)
    x_all = torch.tensor(rng.normal(0.0, 0.05, (max_m, k)), device="cuda", dtype=torch.bfloat16)
    w_f64, w_bf16 = _decode_plain8_bf16_weight(u8, s_row, suh, svh)
    payload = torch.frombuffer(bytearray(stage_plain8_n64_payload(u8, s_row)), dtype=torch.uint8).cuda()

    # Build strict L2-cold rings (>= max(2 * L2, 96 MiB)) for BOTH BF16 and packed arms (no caps).
    bf16_bytes = n * k * 2
    payload_bytes = int(payload.numel())
    packed_bytes = plain8_rot64_payload_bytes(k, n) + n * 2
    n_bf16_slots = _ring_slots(bf16_bytes, target_ring_bytes)
    n_pack_slots = _ring_slots(payload_bytes, target_ring_bytes)
    bf16_ring_mib = round(n_bf16_slots * bf16_bytes / (1024**2), 2)
    packed_ring_mib = round(n_pack_slots * payload_bytes / (1024**2), 2)
    w_bf16_ring = [w_bf16.clone() for _ in range(n_bf16_slots)]
    pay_ring = [payload.clone() for _ in range(n_pack_slots)]

    dec_a16 = compile_fitq2_plain8_rot64_decode_aot(input_features=k, output_features=n, max_rows=64, precision="a16")
    dec_a16_pre = compile_fitq2_plain8_rot64_decode_aot(
        input_features=k, output_features=n, max_rows=64, precision="a16", prerotated=True)
    dec_a8 = compile_fitq2_plain8_rot64_decode_aot(input_features=k, output_features=n, max_rows=64, precision="a8")
    pre_a16 = compile_fitq2_plain8_rot64_prefill_aot(input_features=k, output_features=n, max_rows=max_m, precision="a16")
    pre_a8 = compile_fitq2_plain8_rot64_prefill_aot(input_features=k, output_features=n, max_rows=max_m, precision="a8")

    sc_da16 = torch.empty(plain8_rot64_decode_scratch_bytes(64, k, n, precision="a16"), device="cuda", dtype=torch.uint8)
    sc_da16p = torch.empty(plain8_rot64_decode_scratch_bytes(64, k, n, precision="a16", prerotated=True),
                           device="cuda", dtype=torch.uint8)
    sc_da8 = torch.empty(plain8_rot64_decode_scratch_bytes(64, k, n, precision="a8"), device="cuda", dtype=torch.uint8)
    sc_pa16 = torch.empty(plain8_rot64_prefill_scratch_bytes(max_m, k, n, precision="a16"), device="cuda", dtype=torch.uint8)
    sc_pa8 = torch.empty(plain8_rot64_prefill_scratch_bytes(max_m, k, n, precision="a8"), device="cuda", dtype=torch.uint8)
    rot_in = torch.empty((64, k), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((max_m, n), device="cuda", dtype=torch.bfloat16)

    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot
    inp_rot = compile_trellis_input_aot(features=k, input_dtype="bf16", max_rows=64, output_dtype="bf16", fitq2_order=True)
    blks = torch.empty(k // 128, device="cuda", dtype=torch.float16)
    inp_rot.launch(x_all[:64], suh, rot_in, blks, scalars=(64, limit))
    torch.cuda.synchronize()

    results = []
    for m in rows_list:
        xm = x_all[:m].contiguous()
        want = xm.cpu().double() @ w_f64.T
        out_ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        t_bf16_cold = _time_graph_ring(lambda: [lambda w=w: torch.matmul(xm, w.T, out=out_ref) for w in w_bf16_ring])
        m_bf16 = _metrics(out_ref, want)

        row = dict(
            name="kv_a_proj_with_mqa", kind="plain8", rot_in=128, rot_out=64, n=n, k=k, m=m,
            bf16_bytes=bf16_bytes, packed_bytes=packed_bytes,
            bf16_ring_slots=n_bf16_slots, bf16_ring_mib=bf16_ring_mib,
            packed_ring_slots=n_pack_slots, packed_ring_mib=packed_ring_mib,
            bf16_us=round(t_bf16_cold, 2), bf16_rel_l2=round(m_bf16["rel_l2"], 6),
        )
        if m <= 64:
            t_a16 = _time_graph_ring(
                lambda: [lambda p=p: dec_a16.launch(xm, p, suh, svh, sc_da16, out, scalars=(m, limit)) for p in pay_ring])
            m_a16 = _metrics(out[:m], want)
            t_a16p = _time_graph_ring(
                lambda: [lambda p=p: dec_a16_pre.launch(rot_in, p, svh, sc_da16p, out, scalars=(m, limit)) for p in pay_ring])
            t_a8 = _time_graph_ring(
                lambda: [lambda p=p: dec_a8.launch(xm, p, suh, svh, sc_da8, out, scalars=(m, limit)) for p in pay_ring])
            m_a8 = _metrics(out[:m], want)
            row.update(
                a16_us=round(t_a16, 2), a16_vs_bf16=round(t_bf16_cold / t_a16, 3), a16_rel_l2=round(m_a16["rel_l2"], 6),
                a16_prerot_us=round(t_a16p, 2), a16_prerot_vs_bf16=round(t_bf16_cold / t_a16p, 3),
                a8_us=round(t_a8, 2), a8_vs_bf16=round(t_bf16_cold / t_a8, 3), a8_rel_l2=round(m_a8["rel_l2"], 6),
                a8_cos=round(m_a8["cosine"], 6),
            )
        else:
            t_a16 = _time_graph_ring(
                lambda: [lambda p=p: pre_a16.launch(xm, p, suh, svh, sc_pa16, out, scalars=(m, limit)) for p in pay_ring])
            m_a16 = _metrics(out[:m], want)
            t_a8 = _time_graph_ring(
                lambda: [lambda p=p: pre_a8.launch(xm, p, suh, svh, sc_pa8, out, scalars=(m, limit)) for p in pay_ring])
            m_a8 = _metrics(out[:m], want)
            row.update(
                a16_us=round(t_a16, 2), a16_vs_bf16=round(t_bf16_cold / t_a16, 3), a16_rel_l2=round(m_a16["rel_l2"], 6),
                a8_us=round(t_a8, 2), a8_vs_bf16=round(t_bf16_cold / t_a8, 3), a8_rel_l2=round(m_a8["rel_l2"], 6),
                a8_cos=round(m_a8["cosine"], 6),
            )
        results.append(row)
    del w_bf16_ring, pay_ring
    torch.cuda.empty_cache()
    return results


def bench_vision(limit: int, target_ring_bytes: int) -> list[dict]:
    specs = (
        ("vit.attn.qkv", 3456, 1152, 128, (256, 1024, 4096)),
        ("vit.attn.proj", 1152, 1152, 128, (256, 1024, 4096)),
        ("vit.mlp.linear_fc1", 4304, 1152, 128, (256, 1024, 4096)),
        ("vit.mlp.linear_fc2", 1152, 4304, 16, (256, 1024, 4096)),
        ("linear_proj.0", 4096, 4608, 128, (64, 256, 1024)),
        ("linear_proj.2", 4096, 4096, 128, (64, 256, 1024)),
    )
    results = []
    for idx, (name, n, k, rot_in, m_list) in enumerate(specs):
        max_m = max(m_list)
        rng = np.random.default_rng(140510 + idx)
        streams = rng.integers(0, 1 << 32, (k // 16, n // 16, 48), dtype=np.uint32)
        s_row = rng.uniform(0.005, 0.05, n).astype(np.float32)
        suh = torch.tensor(np.where(rng.random(k) < 0.5, -1.0, 1.0), device="cuda", dtype=torch.float16)
        bias = torch.tensor(rng.normal(0.0, 0.1, n), device="cuda", dtype=torch.bfloat16)
        x_all = torch.tensor(rng.normal(0.0, 0.05, (max_m, k)), device="cuda", dtype=torch.bfloat16)
        w_f64, w_bf16 = _decode_fq6_bf16_weight(streams, s_row, suh, rot_in)
        payload = torch.frombuffer(bytearray(stage_fq6_input_major_payload(streams, s_row)), dtype=torch.uint8).cuda()

        bf16_bytes = n * k * 2
        payload_bytes = int(payload.numel())
        packed_bytes = fq6_vision_payload_bytes(k, n) + k * 2
        # Strictly size BOTH rings >= max(2 * L2, 96 MiB) with zero slot caps.
        n_bf16_slots = _ring_slots(bf16_bytes, target_ring_bytes)
        n_pack_slots = _ring_slots(payload_bytes, target_ring_bytes)
        bf16_ring_mib = round(n_bf16_slots * bf16_bytes / (1024**2), 2)
        packed_ring_mib = round(n_pack_slots * payload_bytes / (1024**2), 2)
        w_bf16_ring = [w_bf16.clone() for _ in range(n_bf16_slots)]
        pay_ring = [payload.clone() for _ in range(n_pack_slots)]

        prog_a16 = compile_fitq2_fq6_vision_aot(
            input_features=k, output_features=n, rot_in=rot_in, max_rows=max_m,
            precision="a16", output_dtype="bf16", has_bias=True,
        )
        prog_a8 = compile_fitq2_fq6_vision_aot(
            input_features=k, output_features=n, rot_in=rot_in, max_rows=max_m,
            precision="a8", output_dtype="bf16", has_bias=True,
        )
        sc_a16 = torch.empty(fq6_vision_scratch_bytes(max_m, k, n, precision="a16"), device="cuda", dtype=torch.uint8)
        sc_a8 = torch.empty(fq6_vision_scratch_bytes(max_m, k, n, precision="a8"), device="cuda", dtype=torch.uint8)
        out = torch.empty((max_m, n), device="cuda", dtype=torch.bfloat16)

        for m in m_list:
            xm = x_all[:m].contiguous()
            cm = min(m, 256)
            want = xm[:cm].cpu().double() @ w_f64.T + bias.cpu().double()[None, :]
            t_bf16 = _time_graph_ring(
                lambda: [lambda w=w: torch.nn.functional.linear(xm, w, bias) for w in w_bf16_ring])
            ref_out = torch.nn.functional.linear(xm[:cm], w_bf16, bias)
            m_bf16 = _metrics(ref_out, want)

            t_a16 = _time_graph_ring(
                lambda: [lambda p=p: prog_a16.launch(xm, suh, p, bias, sc_a16, out, scalars=(m, limit)) for p in pay_ring])
            m_a16 = _metrics(out[:cm], want)

            t_a8 = _time_graph_ring(
                lambda: [lambda p=p: prog_a8.launch(xm, suh, p, bias, sc_a8, out, scalars=(m, limit)) for p in pay_ring])
            m_a8 = _metrics(out[:cm], want)

            results.append(dict(
                name=name, kind="fq6", rot_in=rot_in, rot_out=1, n=n, k=k, m=m,
                bf16_bytes=bf16_bytes, packed_bytes=packed_bytes,
                bf16_ring_slots=n_bf16_slots, bf16_ring_mib=bf16_ring_mib,
                packed_ring_slots=n_pack_slots, packed_ring_mib=packed_ring_mib,
                bf16_us=round(t_bf16, 2), bf16_rel_l2=round(m_bf16["rel_l2"], 6),
                a16_us=round(t_a16, 2), a16_vs_bf16=round(t_bf16 / t_a16, 3), a16_rel_l2=round(m_a16["rel_l2"], 6),
                a8_us=round(t_a8, 2), a8_vs_bf16=round(t_bf16 / t_a8, 3), a8_rel_l2=round(m_a8["rel_l2"], 6),
                a8_cos=round(m_a8["cosine"], 6),
            ))
        del w_bf16_ring, pay_ring
        torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    l2_bytes, target_ring_bytes = _cold_ring_target_bytes()
    info = _gpu_info(l2_bytes, target_ring_bytes)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    print(f"GPU: {info}", flush=True)

    kv_a_rows = bench_kv_a(limit, (1, 8, 64, 512, 2048), target_ring_bytes)
    vision_rows = bench_vision(limit, target_ring_bytes)

    print(
        f"\n=== Class A (strict L2-cold >= {info['cold_ring_target_mib']:.0f} MiB): "
        "kv_a_proj_with_mqa [576, 4096] plain8 (rot_in=128, rot_out=64) ===",
        flush=True,
    )
    print(f"{'m':>5} | {'BF16 ring':>14} | {'Pack ring':>14} | {'BF16 us':>8} | "
          f"{'A16 us':>8} {'xBF16':>6} | {'A16-pre':>8} {'xBF16':>6} | "
          f"{'A8 us':>8} {'xBF16':>6} | {'A16 L2':>8} {'A8 L2':>8}", flush=True)
    for r in kv_a_rows:
        pre_s = f"{r['a16_prerot_us']:8.2f} {r['a16_prerot_vs_bf16']:5.2f}x" if "a16_prerot_us" in r else f"{'--':>8} {'--':>6}"
        b_ring = f"{r['bf16_ring_slots']:3d}x/{r['bf16_ring_mib']:6.1f}M"
        p_ring = f"{r['packed_ring_slots']:3d}x/{r['packed_ring_mib']:6.1f}M"
        print(f"{r['m']:5d} | {b_ring:>14} | {p_ring:>14} | {r['bf16_us']:8.2f} | "
              f"{r['a16_us']:8.2f} {r['a16_vs_bf16']:5.2f}x | {pre_s} | "
              f"{r['a8_us']:8.2f} {r['a8_vs_bf16']:5.2f}x | {r['a16_rel_l2']:8.5f} {r['a8_rel_l2']:8.5f}",
              flush=True)

    print(
        f"\n=== Class B (strict L2-cold >= {info['cold_ring_target_mib']:.0f} MiB): "
        "Vision tower fq6 (rot_in=16|128, rot_out=1, +bias) ===",
        flush=True,
    )
    print(f"{'matrix':<20} {'rot':>3} {'m':>5} | {'BF16 ring':>14} | {'Pack ring':>14} | {'BF16 us':>8} | "
          f"{'A16 us':>8} {'xBF16':>6} | {'A8 us':>8} {'xBF16':>6} | {'A16 L2':>8} {'A8 L2':>8}", flush=True)
    for r in vision_rows:
        b_ring = f"{r['bf16_ring_slots']:3d}x/{r['bf16_ring_mib']:6.1f}M"
        p_ring = f"{r['packed_ring_slots']:3d}x/{r['packed_ring_mib']:6.1f}M"
        print(f"{r['name']:<20} {r['rot_in']:3d} {r['m']:5d} | {b_ring:>14} | {p_ring:>14} | {r['bf16_us']:8.2f} | "
              f"{r['a16_us']:8.2f} {r['a16_vs_bf16']:5.2f}x | {r['a8_us']:8.2f} {r['a8_vs_bf16']:5.2f}x | "
              f"{r['a16_rel_l2']:8.5f} {r['a8_rel_l2']:8.5f}", flush=True)

    # Linear-only estimate: sum of independent L2-cold GEMM latencies (27*4 ViT + 2 linear_proj;
    # excludes attention, norms, RoPE, GELU, and patch/merger ops — not a full ViT end-to-end timing).
    by_key = {(r["name"], r["m"]): r for r in vision_rows}
    vit_linear_only_estimate = {
        "scope": "linear-only estimate (sum of 27*4 ViT + 2 linear_proj independent L2-cold GEMMs; excludes attention, norms, GELU, and patch/merger ops)",
    }
    for m_vit, m_proj in ((256, 64), (1024, 256), (4096, 1024)):
        bf = (27 * sum(by_key[(nm, m_vit)]["bf16_us"] for nm in ("vit.attn.qkv", "vit.attn.proj", "vit.mlp.linear_fc1", "vit.mlp.linear_fc2"))
              + by_key[("linear_proj.0", m_proj)]["bf16_us"] + by_key[("linear_proj.2", m_proj)]["bf16_us"]) / 1000.0
        a16 = (27 * sum(by_key[(nm, m_vit)]["a16_us"] for nm in ("vit.attn.qkv", "vit.attn.proj", "vit.mlp.linear_fc1", "vit.mlp.linear_fc2"))
               + by_key[("linear_proj.0", m_proj)]["a16_us"] + by_key[("linear_proj.2", m_proj)]["a16_us"]) / 1000.0
        a8 = (27 * sum(by_key[(nm, m_vit)]["a8_us"] for nm in ("vit.attn.qkv", "vit.attn.proj", "vit.mlp.linear_fc1", "vit.mlp.linear_fc2"))
              + by_key[("linear_proj.0", m_proj)]["a8_us"] + by_key[("linear_proj.2", m_proj)]["a8_us"]) / 1000.0
        vit_linear_only_estimate[f"patches_{m_vit}"] = dict(
            bf16_ms=round(bf, 2), a16_ms=round(a16, 2), a16_vs_bf16=round(bf / a16, 3),
            a8_ms=round(a8, 2), a8_vs_bf16=round(bf / a8, 3),
        )

    kva_bf16_mib = 9 * 576 * 4096 * 2 / (1024**2)
    kva_pack_mib = 9 * (plain8_rot64_payload_bytes(4096, 576) + 576 * 2) / (1024**2)
    vis_bf16_mib = (27 * (3456*1152 + 1152*1152 + 4304*1152 + 1152*4304) + 4096*4608 + 4096*4096) * 2 / (1024**2)
    vis_pack_mib = (
        27 * (
            fq6_vision_payload_bytes(1152, 3456) + 1152*2
            + fq6_vision_payload_bytes(1152, 1152) + 1152*2
            + fq6_vision_payload_bytes(1152, 4304) + 1152*2
            + fq6_vision_payload_bytes(4304, 1152) + 4304*2
        )
        + fq6_vision_payload_bytes(4608, 4096) + 4608*2
        + fq6_vision_payload_bytes(4096, 4096) + 4096*2
    ) / (1024**2)
    vram = dict(
        kv_a_9layers_bf16_mib=round(kva_bf16_mib, 2),
        kv_a_9layers_packed_mib=round(kva_pack_mib, 2),
        kv_a_saved_mib=round(kva_bf16_mib - kva_pack_mib, 2),
        vision_110gemm_bf16_mib=round(vis_bf16_mib, 2),
        vision_110gemm_packed_mib=round(vis_pack_mib, 2),
        vision_saved_mib=round(vis_bf16_mib - vis_pack_mib, 2),
        total_saved_mib=round((kva_bf16_mib - kva_pack_mib) + (vis_bf16_mib - vis_pack_mib), 2),
    )
    print(
        "\n=== Vision Tower Linear-Only Estimate (sum of 27*4 ViT + 2 linear_proj GEMMs; excludes attention/norms/GELU) ===\n"
        f"{json.dumps(vit_linear_only_estimate, indent=2)}",
        flush=True,
    )
    print(f"\n=== Ling-3.3-flash VRAM Summary ===\n{json.dumps(vram, indent=2)}", flush=True)

    payload_out = dict(
        gpu=info,
        vram=vram,
        vit_linear_only_estimate=vit_linear_only_estimate,
        kv_a=kv_a_rows,
        vision=vision_rows,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload_out, indent=2) + "\n")


if __name__ == "__main__":
    main()
