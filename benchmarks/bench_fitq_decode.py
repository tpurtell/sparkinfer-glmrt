#!/usr/bin/env python3
"""Reproducible FITQ vs MUL1 vs MCG decode/prefill benchmark, resource census, and cubin hash audit.

Shared lockstep duel harness for PeerSwarm #447 covering all three FITQ surfaces on GLM-5.3-Flash:
  1. Dense ``trellis_linear`` (``fitq_t4``, ``fitq_q4k6``, ``fitq_plain8`` vs ``mul1`` & ``mcg`` K4/K6/K8)
  2. Fused K8 ``FusedK8TrellisDecode`` (``fitq_plain8`` vs ``mul1`` & ``mcg`` K8, ``bf16`` & ``raw_f32``)
  3. Routed MoE ``compile_mixed_trellis`` (``fitq`` K4/K6 vs ``mul1`` & ``mcg`` K4/K6 on GLMF TP2/TP1,
     routed rows 1..2048)

Methodology:
  - CUDA-graph replay of the real launch path with poisoned-output finite/nonzero verification.
  - L2 evicted outside the timed CUDA-event window before every replay.
  - Arms alternated across rounds (4 warm-ups, median of 21 by default).
  - Records GPU telemetry before/after and empirical streaming DRAM bandwidth ceiling.
  - ``--mode hashes`` exports and hashes MCG/MUL1 compiled objects to verify byte-identical non-regression.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Telemetry & DRAM ceiling
# ---------------------------------------------------------------------------


def query_gpu_telemetry() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    info: dict[str, Any] = {
        "device_name": props.name,
        "cc": [props.major, props.minor],
        "sms": props.multi_processor_count,
        "l2_bytes": getattr(props, "L2_cache_size", 0),
        "optin_smem": props.shared_memory_per_block_optin,
        "total_mem_bytes": props.total_memory,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,pstate,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,clocks_event_reasons.active,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        fields = [f.strip() for f in out.split(",")]
        keys = [
            "uuid", "pstate", "sm_clock_mhz", "mem_clock_mhz",
            "power_draw_w", "power_limit_w", "temp_c", "throttle_mask", "driver",
        ]
        for k, v in zip(keys, fields):
            info[k] = v
    except Exception as exc:
        info["nvidia_smi_error"] = str(exc)
    return info


def measure_dram_ceiling_gbs(samples: int = 15) -> dict[str, Any]:
    """Measure empirical DRAM streaming read bandwidth using a 512 MiB buffer."""
    num_bytes = 512 * 1024 * 1024
    buf = torch.ones(num_bytes // 4, dtype=torch.float32, device="cuda")
    out = torch.empty((), dtype=torch.float32, device="cuda")
    for _ in range(5):
        torch.sum(buf, dim=0, out=out)
    torch.cuda.synchronize()
    times_us = []
    for _ in range(samples):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        torch.sum(buf, dim=0, out=out)
        e1.record()
        e1.synchronize()
        times_us.append(e0.elapsed_time(e1) * 1000.0)
    med_us = statistics.median(times_us)
    gbs = num_bytes / (med_us * 1e3)
    assert abs(float(out.item()) - (num_bytes // 4)) < 1e3
    del buf, out
    torch.cuda.empty_cache()
    return {"bytes": num_bytes, "median_us": med_us, "gbs": gbs}


class L2Flusher:
    """Evict L2 between timed CUDA graph replays (outside timed events)."""

    def __init__(self, bytes_to_flush: int = 256 * 1024 * 1024):
        self.buf = torch.empty(bytes_to_flush // 4, dtype=torch.int32, device="cuda")
        self.val = 1

    def flush(self) -> None:
        self.val = (self.val + 1) & 0xFF
        self.buf.fill_(self.val)

    def wake_clocks(self, min_ms: float = 80.0) -> None:
        """Spin GPU out of idle P8 (180 MHz) into active P0/P1 clocks before timing."""
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) * 1000.0 < min_ms:
            self.flush()
            torch.cuda.synchronize()


def time_interleaved_graphs(
    graphs: dict[str, torch.cuda.CUDAGraph],
    flusher: L2Flusher,
    *,
    warmup: int = 4,
    repeats: int = 21,
) -> dict[str, dict[str, Any]]:
    names = list(graphs.keys())
    for _ in range(warmup):
        for name in names:
            flusher.flush()
            graphs[name].replay()
    torch.cuda.synchronize()

    samples: dict[str, list[float]] = {name: [] for name in names}
    n_arms = len(names)
    for r in range(repeats):
        # Cyclic + alternating order balances arm position across 2 or 3 arms.
        rot = r % n_arms
        order = names[rot:] + names[:rot]
        if (r // n_arms) % 2 == 1:
            order = list(reversed(order))
        for name in order:
            flusher.flush()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            graphs[name].replay()
            e1.record()
            e1.synchronize()
            samples[name].append(e0.elapsed_time(e1) * 1000.0)

    out: dict[str, dict[str, Any]] = {}
    for name in names:
        xs = sorted(samples[name])
        out[name] = {
            "median_us": statistics.median(xs),
            "p10_us": xs[max(0, len(xs) // 10)],
            "p90_us": xs[min(len(xs) - 1, (9 * len(xs)) // 10)],
            "min_us": xs[0],
            "samples_us": samples[name],
        }
    return out


# ---------------------------------------------------------------------------
# Cubin resource parsing & hash auditing
# ---------------------------------------------------------------------------


def extract_embedded_cubins(blob: bytes) -> list[bytes]:
    """Extract embedded EM_CUDA (190) cubins from an AOT-exported host ``.o`` object."""
    images: list[bytes] = []
    pos = 0
    while True:
        idx = blob.find(b"\x7fELF", pos)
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


def parse_cuobjdump_resources(obj_path: Path, dump_sass: bool = False) -> tuple[list[dict[str, Any]], list[str], str]:
    cubins = extract_embedded_cubins(obj_path.read_bytes())
    if not cubins:
        raise RuntimeError(f"no embedded cubins found in {obj_path}")
    cubin_hashes = [hashlib.sha256(b).hexdigest() for b in cubins]
    entries: list[dict[str, Any]] = []
    sass_parts: list[str] = []
    for ci, cbytes in enumerate(cubins):
        cpath = obj_path.with_suffix(f".cubin{ci}")
        cpath.write_bytes(cbytes)
        try:
            out = subprocess.check_output(
                ["cuobjdump", "--dump-resource-usage", str(cpath)],
                text=True,
                stderr=subprocess.STDOUT,
            )
            cur_func = None
            for line in out.splitlines():
                m_fn = re.search(r"Function\s+([^:]+):", line)
                if m_fn:
                    cur_func = m_fn.group(1).strip()
                    continue
                if "REG:" in line and cur_func is not None:
                    rec: dict[str, Any] = {"function": cur_func, "cubin_index": ci}
                    for key in ("REG", "STACK", "SHARED", "LOCAL", "CONSTANT", "TEXTURE", "SURFACE", "SAMPLER"):
                        m = re.search(rf"{key}:(\d+)", line)
                        if m:
                            rec[key] = int(m.group(1))
                    entries.append(rec)
                    cur_func = None
            if dump_sass:
                sass_parts.append(
                    subprocess.check_output(
                        ["cuobjdump", "--dump-sass", str(cpath)],
                        text=True,
                        stderr=subprocess.STDOUT,
                    )
                )
        finally:
            cpath.unlink(missing_ok=True)
    return entries, cubin_hashes, "\n".join(sass_parts)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_hashes_mode(out_path: Path | None) -> dict[str, Any]:
    """Export representative MCG/MUL1 programs & hash their compiled .o artifacts."""
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_linear_aot,
        compile_trellis_linear_fused_aot,
    )
    from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis

    props = torch.cuda.get_device_properties(0)
    cc = [props.major, props.minor]
    sms = int(props.multi_processor_count)
    optin = int(props.shared_memory_per_block_optin)

    results: dict[str, Any] = {"cc": cc, "programs": {}}
    with tempfile.TemporaryDirectory(prefix="fitq_hashes_") as td:
        tdir = Path(td)
        idx = 0

        dense_specs = [
            ("dense_k4_mul1_4096x4096_s1", dict(input_features=4096, output_features=4096, bits=4, codebook="mul1", sharded_side=1, rotation_count=1, max_rows=128, input_dtype="bf16")),
            ("dense_k4_mcg_1152x256_s1", dict(input_features=1152, output_features=256, bits=4, codebook="mcg", sharded_side=1, rotation_count=2, max_rows=256, input_dtype="bf16")),
            ("dense_k6_mul1_4096x4096_s1", dict(input_features=4096, output_features=4096, bits=6, codebook="mul1", sharded_side=1, rotation_count=1, max_rows=128, input_dtype="bf16")),
            ("dense_k6_mcg_4096x1536_s1", dict(input_features=4096, output_features=1536, bits=6, codebook="mcg", sharded_side=1, rotation_count=1, max_rows=128, input_dtype="bf16")),
            ("dense_k8_mul1_glmf_4096x4096_s1", dict(input_features=4096, output_features=4096, bits=8, codebook="mul1", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")),
            ("dense_k8_mcg_glmf_4096x512_s1", dict(input_features=4096, output_features=512, bits=8, codebook="mcg", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")),
            ("dense_k8_mul1_glmf_6144x4096_s2", dict(input_features=6144, output_features=4096, bits=8, codebook="mul1", sharded_side=2, rotation_count=1, max_rows=64, input_dtype="bf16")),
        ]
        for label, kw in dense_specs:
            with exportable_compilation():
                prog = compile_trellis_linear_aot(**kw)
            stem = f"p{idx}"
            idx += 1
            prog.export_to_c(str(tdir), stem, f"sym_{stem}")
            obj = tdir / f"{stem}.o"
            res, cubin_hashes, _ = parse_cuobjdump_resources(obj)
            results["programs"][label] = {
                "sha256": sha256_file(obj),
                "cubin_sha256": cubin_hashes,
                "bytes": obj.stat().st_size,
                "resources": res,
            }
            print(f"[hash] {label}: obj={results['programs'][label]['sha256'][:16]} cubins={len(cubin_hashes)} ({obj.stat().st_size} B)")

        fused_specs = [
            ("fused_k8_mul1_4096x4096_s1_bf16", dict(input_features=4096, output_features=4096, bits=8, codebook="mul1", sharded_side=1, max_rows=64, input_dtype="bf16", output_dtype="bf16")),
            ("fused_k8_mcg_4096x512_s1_bf16", dict(input_features=4096, output_features=512, bits=8, codebook="mcg", sharded_side=1, max_rows=64, input_dtype="bf16", output_dtype="bf16")),
            ("fused_k8_mul1_1024x4096_s2_rawf32", dict(input_features=1024, output_features=4096, bits=8, codebook="mul1", sharded_side=2, max_rows=64, input_dtype="bf16", output_dtype="raw_f32")),
        ]
        for label, kw in fused_specs:
            with exportable_compilation():
                prog = compile_trellis_linear_fused_aot(**kw)
            stem = f"p{idx}"
            idx += 1
            prog.export_to_c(str(tdir), stem, f"sym_{stem}")
            obj = tdir / f"{stem}.o"
            res, cubin_hashes, _ = parse_cuobjdump_resources(obj)
            results["programs"][label] = {
                "sha256": sha256_file(obj),
                "cubin_sha256": cubin_hashes,
                "bytes": obj.stat().st_size,
                "resources": res,
            }
            print(f"[hash] {label}: obj={results['programs'][label]['sha256'][:16]} cubins={len(cubin_hashes)} ({obj.stat().st_size} B)")

        moe_specs = [
            ("moe_mul1_k34_glmf_tp2_cap16_b8", dict(size_m=16, hidden_size=4096, intermediate_size=1024, tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288, top_k=8, moe_block_size=8, tier0_bits=3, tier1_bits=4, trellis_codebook="mul1", activation="silu", swiglu_limit=10.0, force_tile_config=(64, 128, 64, 128), warp_specialized=False)),
            ("moe_mul1_k46_glmf_tp2_cap16_b8", dict(size_m=16, hidden_size=4096, intermediate_size=1024, tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288, top_k=8, moe_block_size=8, tier0_bits=4, tier1_bits=6, trellis_codebook="mul1", activation="silu", swiglu_limit=10.0, force_tile_config=(64, 128, 64, 128), warp_specialized=False)),
            ("moe_mcg_k46_glmf_tp2_cap16_b8", dict(size_m=16, hidden_size=4096, intermediate_size=1024, tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288, top_k=8, moe_block_size=8, tier0_bits=4, tier1_bits=6, trellis_codebook="mcg", activation="silu", swiglu_limit=10.0, force_tile_config=(64, 128, 64, 128), warp_specialized=False)),
            ("moe_mul1_k46_glmf_tp2_cap256_b64_ws", dict(size_m=256, hidden_size=4096, intermediate_size=1024, tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288, top_k=8, moe_block_size=64, tier0_bits=4, tier1_bits=6, trellis_codebook="mul1", activation="silu", swiglu_limit=10.0, force_tile_config=(64, 128, 64, 128), warp_specialized=True)),
        ]
        for label, kw in moe_specs:
            slots = max_packed_route_slots(kw["size_m"] * kw["top_k"], kw["moe_block_size"], kw["route_num_experts"])
            max_m_blocks = (slots + kw["moe_block_size"] - 1) // kw["moe_block_size"]
            with exportable_compilation():
                launch = compile_mixed_trellis(
                    **kw,
                    max_m_blocks=max_m_blocks,
                    sms=sms,
                    max_shared_mem=optin,
                    rotation_input_dtype="bf16",
                    full_rotation_output_dtype="bf16",
                )
            stem = f"p{idx}"
            idx += 1
            launch.compiled.export_to_c(str(tdir), stem, f"sym_{stem}")
            obj = tdir / f"{stem}.o"
            res, cubin_hashes, _ = parse_cuobjdump_resources(obj)
            results["programs"][label] = {
                "sha256": sha256_file(obj),
                "cubin_sha256": cubin_hashes,
                "bytes": obj.stat().st_size,
                "resources": res,
            }
            print(f"[hash] {label}: obj={results['programs'][label]['sha256'][:16]} cubins={len(cubin_hashes)} ({obj.stat().st_size} B)")

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def run_resources_mode(out_path: Path | None, sass_dir: Path | None) -> dict[str, Any]:
    """Export FITQ dense/fused/MoE cubins, audit REG/SHARED/STACK/LOCAL, optionally dump SASS."""
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_linear_aot,
        compile_trellis_linear_fused_aot,
    )
    from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis

    props = torch.cuda.get_device_properties(0)
    sms = int(props.multi_processor_count)
    optin = int(props.shared_memory_per_block_optin)

    results: dict[str, Any] = {"cc": [props.major, props.minor], "programs": {}}
    if sass_dir is not None:
        sass_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fitq_res_") as td:
        tdir = Path(td)
        idx = 0

        def inspect_obj(label: str, obj: Path) -> None:
            res, cubin_hashes, sass = parse_cuobjdump_resources(obj, dump_sass=(sass_dir is not None))
            max_stack = max((e.get("STACK", 0) for e in res), default=0)
            max_local = max((e.get("LOCAL", 0) for e in res), default=0)
            max_reg = max((e.get("REG", 0) for e in res), default=0)
            results["programs"][label] = {
                "bytes": obj.stat().st_size,
                "cubin_sha256": cubin_hashes,
                "max_reg": max_reg,
                "max_stack": max_stack,
                "max_local": max_local,
                "entries": res,
            }
            print(f"[res] {label}: cubins={len(cubin_hashes)} entries={len(res)} maxREG={max_reg} STACK={max_stack} LOCAL={max_local}")
            for e in res:
                print(
                    f"      {e['function']}: REG={e.get('REG',0)} SHARED={e.get('SHARED',0)} "
                    f"STACK={e.get('STACK',0)} LOCAL={e.get('LOCAL',0)}"
                )
            if sass_dir is not None:
                (sass_dir / f"{label}.sass").write_text(sass)

        dense_specs = [
            ("fitq_t4_dense_4096x4096_s1", dict(input_features=4096, output_features=4096, bits=4, codebook="fitq_t4", sharded_side=1, rotation_count=1, max_rows=128, input_dtype="bf16")),
            ("fitq_q4k6_dense_4096x4096_s1", dict(input_features=4096, output_features=4096, bits=6, codebook="fitq_q4k6", sharded_side=1, rotation_count=1, max_rows=128, input_dtype="bf16")),
            ("fitq_q4k6_dense_4096x1536_s1", dict(input_features=4096, output_features=1536, bits=6, codebook="fitq_q4k6", sharded_side=1, rotation_count=1, max_rows=128, input_dtype="bf16")),
            ("fitq_plain8_glmf_4096x4096_s1", dict(input_features=4096, output_features=4096, bits=8, codebook="fitq_plain8", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")),
            ("fitq_plain8_glmf_4096x512_s1", dict(input_features=4096, output_features=512, bits=8, codebook="fitq_plain8", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")),
        ]
        for label, kw in dense_specs:
            with exportable_compilation():
                prog = compile_trellis_linear_aot(**kw)
            stem = f"r{idx}"
            idx += 1
            prog.export_to_c(str(tdir), stem, f"sym_{stem}")
            inspect_obj(label, tdir / f"{stem}.o")

        fused_specs = [
            ("fitq_plain8_fused_4096x4096_s1_bf16", dict(input_features=4096, output_features=4096, bits=8, codebook="fitq_plain8", sharded_side=1, max_rows=64, input_dtype="bf16", output_dtype="bf16")),
            ("fitq_plain8_fused_4096x512_s1_bf16", dict(input_features=4096, output_features=512, bits=8, codebook="fitq_plain8", sharded_side=1, max_rows=64, input_dtype="bf16", output_dtype="bf16")),
            ("fitq_plain8_fused_1024x4096_s2_rawf32", dict(input_features=1024, output_features=4096, bits=8, codebook="fitq_plain8", sharded_side=2, max_rows=64, input_dtype="bf16", output_dtype="raw_f32")),
        ]
        for label, kw in fused_specs:
            with exportable_compilation():
                prog = compile_trellis_linear_fused_aot(**kw)
            stem = f"r{idx}"
            idx += 1
            prog.export_to_c(str(tdir), stem, f"sym_{stem}")
            inspect_obj(label, tdir / f"{stem}.o")

        moe_specs = [
            ("fitq_moe_glmf_tp2_cap1_b8", dict(size_m=1, hidden_size=4096, intermediate_size=1024, tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288, top_k=8, moe_block_size=8, tier0_bits=4, tier1_bits=1046, trellis_codebook="fitq", activation="silu", swiglu_limit=10.0, force_tile_config=(64, 128, 64, 128), warp_specialized=False)),
            ("fitq_moe_glmf_tp2_cap16_b8", dict(size_m=16, hidden_size=4096, intermediate_size=1024, tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288, top_k=8, moe_block_size=8, tier0_bits=4, tier1_bits=1046, trellis_codebook="fitq", activation="silu", swiglu_limit=10.0, force_tile_config=(64, 128, 64, 128), warp_specialized=False)),
            ("fitq_moe_glmf_tp2_cap80_b8", dict(size_m=80, hidden_size=4096, intermediate_size=1024, tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288, top_k=8, moe_block_size=8, tier0_bits=4, tier1_bits=1046, trellis_codebook="fitq", activation="silu", swiglu_limit=10.0, force_tile_config=(64, 128, 64, 128), warp_specialized=False)),
            ("fitq_moe_glmf_tp2_cap256_b64_ws", dict(size_m=256, hidden_size=4096, intermediate_size=1024, tier0_num_experts=144, tier1_num_experts=144, route_num_experts=288, top_k=8, moe_block_size=64, tier0_bits=4, tier1_bits=1046, trellis_codebook="fitq", activation="silu", swiglu_limit=10.0, force_tile_config=(64, 128, 64, 128), warp_specialized=True)),
        ]
        for label, kw in moe_specs:
            slots = max_packed_route_slots(kw["size_m"] * kw["top_k"], kw["moe_block_size"], kw["route_num_experts"])
            max_m_blocks = (slots + kw["moe_block_size"] - 1) // kw["moe_block_size"]
            with exportable_compilation():
                launch = compile_mixed_trellis(
                    **kw,
                    max_m_blocks=max_m_blocks,
                    sms=sms,
                    max_shared_mem=optin,
                    rotation_input_dtype="bf16",
                    full_rotation_output_dtype="bf16",
                )
            stem = f"r{idx}"
            idx += 1
            launch.compiled.export_to_c(str(tdir), stem, f"sym_{stem}")
            inspect_obj(label, tdir / f"{stem}.o")

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


def _make_dense_payload(k: int, n: int, bits: int, is_fitq: bool, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, k * n * bits // 8, dtype=np.uint8)
    if is_fitq:
        srow = torch.tensor(rng.uniform(0.25, 4.0, n), dtype=torch.float32)
        tail = np.frombuffer(srow.numpy().tobytes(), dtype=np.uint8)
        raw = np.concatenate([raw, tail])
    return torch.tensor(raw, dtype=torch.uint8, device="cuda")


def bench_dense_surface(
    flusher: L2Flusher,
    dram_gbs: float,
    row_counts: list[int],
    arms: list[str],
    repeats: int,
) -> list[dict[str, Any]]:
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    cta_limit = sms * 4
    max_rows = max(row_counts)
    has_mcg = "mcg" in arms

    cases = [
        # (bits, fitq_cb, shape_name, k, n, side)
        (4, "fitq_t4", "kda_qkv_4096x4096_s1", 4096, 4096, 1),
        (4, "fitq_t4", "shared_gu_4096x1024_s1", 4096, 1024, 1),
        (4, "fitq_t4", "shared_dn_1024x4096_s2", 1024, 4096, 2),
        (6, "fitq_q4k6", "kda_qkv_4096x4096_s1", 4096, 4096, 1),
        (6, "fitq_q4k6", "q_a_4096x1536_s1", 4096, 1536, 1),
        (6, "fitq_q4k6", "kv_a_4096x512_s1", 4096, 512, 1),
        (6, "fitq_q4k6", "q_b_1536x8192_s1", 1536, 8192, 1),
        (6, "fitq_q4k6", "o_tp2_8192x4096_s2", 8192, 4096, 2),
        (6, "fitq_q4k6", "dense_gu_4096x6144_s1", 4096, 6144, 1),
        (6, "fitq_q4k6", "dense_dn_6144x4096_s2", 6144, 4096, 2),
        (6, "fitq_q4k6", "shared_dn_1024x4096_s2", 1024, 4096, 2),
        (8, "fitq_plain8", "kda_qkv_4096x4096_s1", 4096, 4096, 1),
        (8, "fitq_plain8", "q_a_4096x1536_s1", 4096, 1536, 1),
        (8, "fitq_plain8", "kv_a_4096x512_s1", 4096, 512, 1),
        (8, "fitq_plain8", "q_b_1536x8192_s1", 1536, 8192, 1),
        (8, "fitq_plain8", "o_tp2_8192x4096_s2", 8192, 4096, 2),
        (8, "fitq_plain8", "dense_gu_4096x6144_s1", 4096, 6144, 1),
        (8, "fitq_plain8", "dense_dn_6144x4096_s2", 6144, 4096, 2),
        (8, "fitq_plain8", "shared_dn_1024x4096_s2", 1024, 4096, 2),
    ]

    records: list[dict[str, Any]] = []
    hdr_mcg = f" {'mcg_us':>8} {'f/mcg':>7}" if has_mcg else ""
    print("\n=== DENSE TRELLIS LINEAR (FITQ vs MUL1" + (" vs MCG" if has_mcg else "") + ") ===")
    print(f"{'bits':>4} {'shape':<24} {'m':>4} | {'fitq_us':>8} {'mul1_us':>8} {'f/mul1':>7}{hdr_mcg} | {'fitq_GBs':>8} {'%ceil':>6}")
    for bits, fitq_cb, name, k, n, side in cases:
        splits = (k + 1023) // 1024
        progs: dict[str, Any] = {}
        weights: dict[str, torch.Tensor] = {}
        outs: dict[str, torch.Tensor] = {}
        for arm_idx, arm in enumerate(arms):
            cb = fitq_cb if arm == "fitq" else arm
            progs[arm] = compile_trellis_linear_aot(
                input_features=k, output_features=n, bits=bits, codebook=cb,
                sharded_side=side, rotation_count=1, max_rows=max_rows, input_dtype="bf16",
            )
            weights[arm] = _make_dense_payload(k, n, bits, arm == "fitq", seed=100 * (arm_idx + 1) + bits)
            outs[arm] = torch.empty((max_rows, n), dtype=torch.float32, device="cuda")

        x = torch.randn((max_rows, k), device="cuda", dtype=torch.bfloat16) * 0.05
        inputs = torch.tensor([x.data_ptr()], dtype=torch.int64, device="cuda")
        scales = torch.ones(k // 128, dtype=torch.float16, device="cuda")
        partial = torch.empty((max_rows, splits, n), dtype=torch.float32, device="cuda")

        weight_bytes = k * n * bits // 8
        flusher.wake_clocks()
        for m in row_counts:
            def _capture(prog, w, out):
                out.fill_(float("nan"))
                prog.launch(inputs, w, scales, partial.flatten(), out.flatten(), scalars=(m, 0, cta_limit))
                torch.cuda.synchronize()
                assert torch.isfinite(out[:m]).all() and (out[:m].abs().max() > 0)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    prog.launch(inputs, w, scales, partial.flatten(), out.flatten(), scalars=(m, 0, cta_limit))
                out.fill_(float("nan"))
                g.replay()
                torch.cuda.synchronize()
                assert torch.isfinite(out[:m]).all() and (out[:m].abs().max() > 0)
                return g

            graphs = {arm: _capture(progs[arm], weights[arm], outs[arm]) for arm in arms}
            res = time_interleaved_graphs(graphs, flusher, repeats=repeats)
            f_us = res["fitq"]["median_us"]
            m_us = res["mul1"]["median_us"]
            total_bytes = weight_bytes + m * k * 2 + m * n * 4 + (4 * n)
            f_gbs = total_bytes / (f_us * 1e3)
            pct = 100.0 * f_gbs / dram_gbs
            ratio_mul1 = f_us / m_us
            rec: dict[str, Any] = {
                "surface": "dense",
                "bits": bits,
                "codebook": fitq_cb,
                "shape": name,
                "k": k, "n": n, "side": side, "m": m,
                "fitq_us": f_us, "mul1_us": m_us,
                "ratio_fitq_over_mul1": ratio_mul1,
                "fitq_gbs": f_gbs, "pct_dram_ceiling": pct,
                "fitq_stats": res["fitq"], "mul1_stats": res["mul1"],
            }
            mcg_str = ""
            if has_mcg:
                g_us = res["mcg"]["median_us"]
                ratio_mcg = f_us / g_us
                rec["mcg_us"] = g_us
                rec["ratio_fitq_over_mcg"] = ratio_mcg
                rec["mcg_stats"] = res["mcg"]
                mcg_str = f" {g_us:8.2f} {ratio_mcg:6.3f}x"
            print(f"  K{bits} {name:<24} {m:>4} | {f_us:8.2f} {m_us:8.2f} {ratio_mul1:6.3f}x{mcg_str} | {f_gbs:8.1f} {pct:5.1f}%")
            records.append(rec)
        del x, inputs, scales, weights, partial, outs, progs
        torch.cuda.empty_cache()
    return records


def bench_fused_k8_surface(
    flusher: L2Flusher,
    dram_gbs: float,
    row_counts: list[int],
    arms: list[str],
    repeats: int,
) -> list[dict[str, Any]]:
    from b12x.gemm.trellis_linear._fused_k8 import fused_scratch_bytes
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    cta_limit = sms * 4
    fused_rows = [m for m in row_counts if m <= 129]
    if not fused_rows:
        return []
    max_rows = max(fused_rows)
    has_mcg = "mcg" in arms

    cases = [
        ("kda_qkv_4096x4096_s1_bf16", 4096, 4096, 1, "bf16"),
        ("kv_a_4096x512_s1_bf16", 4096, 512, 1, "bf16"),
        ("q_a_4096x1536_s1_bf16", 4096, 1536, 1, "bf16"),
        ("q_b_1536x8192_s1_bf16", 1536, 8192, 1, "bf16"),
        ("o_tp2_8192x4096_s2_rawf32", 8192, 4096, 2, "raw_f32"),
        ("dense_gu_4096x6144_s1_bf16", 4096, 6144, 1, "bf16"),
        ("dense_dn_6144x4096_s2_rawf32", 6144, 4096, 2, "raw_f32"),
        ("shared_dn_1024x4096_s2_rawf32", 1024, 4096, 2, "raw_f32"),
    ]

    records: list[dict[str, Any]] = []
    hdr_mcg = f" {'mcg_us':>8} {'f/mcg':>7}" if has_mcg else ""
    print("\n=== FUSED K8 DECODE (fitq_plain8 vs mul1" + (" vs mcg" if has_mcg else "") + " K8) ===")
    print(f"{'shape':<30} {'m':>4} | {'fitq_us':>8} {'mul1_us':>8} {'f/mul1':>7}{hdr_mcg} | {'fitq_GBs':>8} {'%ceil':>6}")
    for name, k, n, side, odt in cases:
        progs: dict[str, Any] = {}
        weights: dict[str, torch.Tensor] = {}
        outs: dict[str, torch.Tensor] = {}
        out_dt = torch.bfloat16 if odt == "bf16" else torch.float32
        for arm_idx, arm in enumerate(arms):
            cb = "fitq_plain8" if arm == "fitq" else arm
            progs[arm] = compile_trellis_linear_fused_aot(
                input_features=k, output_features=n, bits=8, codebook=cb,
                sharded_side=side, max_rows=max_rows, input_dtype="bf16", output_dtype=odt,
            )
            weights[arm] = _make_dense_payload(k, n, 8, arm == "fitq", seed=300 + arm_idx)
            outs[arm] = torch.empty((max_rows, n), device="cuda", dtype=out_dt)

        x = torch.randn((max_rows, k), device="cuda", dtype=torch.bfloat16) * 0.05
        suh = torch.ones(k, device="cuda", dtype=torch.float16)
        svh = torch.ones(n, device="cuda", dtype=torch.float16)
        scratch = torch.empty(fused_scratch_bytes(max_rows, k, n), device="cuda", dtype=torch.uint8)
        svh_args = () if odt == "raw_f32" else (svh,)

        weight_bytes = k * n
        flusher.wake_clocks()
        for m in fused_rows:
            def _capture(prog, w, out):
                out.fill_(float("nan"))
                prog.launch(x, w, suh, *svh_args, scratch, out.flatten(), scalars=(m, cta_limit))
                torch.cuda.synchronize()
                assert torch.isfinite(out[:m]).all() and (out[:m].abs().max() > 0)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    prog.launch(x, w, suh, *svh_args, scratch, out.flatten(), scalars=(m, cta_limit))
                out.fill_(float("nan"))
                g.replay()
                torch.cuda.synchronize()
                assert torch.isfinite(out[:m]).all() and (out[:m].abs().max() > 0)
                return g

            graphs = {arm: _capture(progs[arm], weights[arm], outs[arm]) for arm in arms}
            res = time_interleaved_graphs(graphs, flusher, repeats=repeats)
            f_us = res["fitq"]["median_us"]
            m_us = res["mul1"]["median_us"]
            out_elem_bytes = 2 if odt == "bf16" else 4
            total_bytes = weight_bytes + m * k * 2 + m * n * out_elem_bytes + 4 * n
            f_gbs = total_bytes / (f_us * 1e3)
            pct = 100.0 * f_gbs / dram_gbs
            ratio_mul1 = f_us / m_us
            rec: dict[str, Any] = {
                "surface": "fused_k8",
                "codebook": "fitq_plain8",
                "shape": name,
                "k": k, "n": n, "side": side, "output_dtype": odt, "m": m,
                "fitq_us": f_us, "mul1_us": m_us,
                "ratio_fitq_over_mul1": ratio_mul1,
                "fitq_gbs": f_gbs, "pct_dram_ceiling": pct,
                "fitq_stats": res["fitq"], "mul1_stats": res["mul1"],
            }
            mcg_str = ""
            if has_mcg:
                g_us = res["mcg"]["median_us"]
                ratio_mcg = f_us / g_us
                rec["mcg_us"] = g_us
                rec["ratio_fitq_over_mcg"] = ratio_mcg
                rec["mcg_stats"] = res["mcg"]
                mcg_str = f" {g_us:8.2f} {ratio_mcg:6.3f}x"
            print(f"  {name:<28} {m:>4} | {f_us:8.2f} {m_us:8.2f} {ratio_mul1:6.3f}x{mcg_str} | {f_gbs:8.1f} {pct:5.1f}%")
            records.append(rec)
        del x, suh, svh, weights, scratch, outs, progs
        torch.cuda.empty_cache()
    return records


def _build_moe_fixture(
    hidden: int,
    inter: int,
    num_experts: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    tile_config: tuple[int, int, int, int],
    device: torch.device,
    seed: int,
):
    """Build synthetic E-expert mixed-tier fixture (first half tier0, second half tier1)."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
        MixedTrellisRotations,
        build_projection_tiered_maps,
        fitq_row_scale_table,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights

    half = num_experts // 2
    g_gen = torch.Generator(device="cpu").manual_seed(seed)
    gate_suh = torch.where(torch.rand((num_experts, hidden), generator=g_gen) < 0.5, -1.0, 1.0).to(device=device, dtype=torch.float16)
    up_suh = torch.where(torch.rand((num_experts, hidden), generator=g_gen) < 0.5, -1.0, 1.0).to(device=device, dtype=torch.float16)
    down_svh = torch.where(torch.rand((num_experts, hidden), generator=g_gen) < 0.5, -1.0, 1.0).to(device=device, dtype=torch.float16)
    inter_rot = torch.where(torch.rand((num_experts, 3 * inter), generator=g_gen) < 0.5, -1.0, 1.0).to(device=device, dtype=torch.float16)
    rotations = MixedTrellisRotations(
        intermediate=inter_rot.contiguous(),
        gate_suh=gate_suh.contiguous(),
        up_suh=up_suh.contiguous(),
        down_svh=down_svh.contiguous(),
    )

    tiers = []
    for bits, count in ((tier0_bits, half), (tier1_bits, num_experts - half)):
        w13 = torch.randint(-32768, 32768, (2, count, hidden // 16, inter // 16, 16 * bits), dtype=torch.int16, device=device)
        w2 = torch.randint(-32768, 32768, (count, inter // 16, hidden // 16, 16 * bits), dtype=torch.int16, device=device)
        prep_cb = "mul1" if codebook == "fitq" else codebook
        prepared = prepare_trellis256_moe_weights(
            w13, w2, hidden_size=hidden, intermediate_size=inter, num_experts=count,
            activation="silu", fc1_tile_n=tile_config[1], fc2_tile_n=tile_config[3],
            params_dtype=torch.float16, w13_layout="trellis_t256_proj", trellis_bits=bits,
            codebook=prep_cb,
            gate_suh=gate_suh[:count].contiguous(),
            up_suh=up_suh[:count].contiguous(),
            intermediate_rotations=inter_rot[:count].contiguous(),
            down_svh=down_svh[:count].contiguous(),
            tile_config=tile_config,
        )
        if codebook == "fitq":
            srow_fc1 = [torch.empty(inter, dtype=torch.float32, device=device).uniform_(0.5, 2.0) for _ in range(2 * count)]
            srow_fc2 = [torch.empty(hidden, dtype=torch.float32, device=device).uniform_(0.5, 2.0) for _ in range(count)]
            prepared = replace(
                prepared,
                trellis=replace(prepared.trellis, codebook="fitq", bits=1046 if bits == 6 else bits),
                w13_global_scale=fitq_row_scale_table(srow_fc1, device=device),
                w2_global_scale=fitq_row_scale_table(srow_fc2, device=device),
            )
        tiers.append(prepared)

    tier_ids = [0] * half + [1] * (num_experts - half)
    mapping, descriptor = build_projection_tiered_maps(
        tier_ids, tier_ids, tier_ids, tier_slots=(half, num_experts - half), device=device,
    )
    return tiers, mapping, descriptor, rotations


def bench_moe_surface(
    flusher: L2Flusher,
    dram_gbs: float,
    arms: list[str],
    repeats: int,
    max_routed_rows: int = 2048,
) -> list[dict[str, Any]]:
    from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
        bind_mixed_trellis,
        compile_mixed_trellis,
        make_mixed_trellis_buffers,
        run_bound_mixed_trellis,
        warmup_mixed_trellis_route_pack,
    )

    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    optin = int(props.shared_memory_per_block_optin)
    has_mcg = "mcg" in arms

    hidden = 4096
    num_experts = 288
    top_k = 8

    # Scenarios cover routed rows R in {1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048}.
    ws_points = [(32, 8), (128, 8)] + ([(256, 8)] if max_routed_rows >= 2048 else [])
    scenarios = [
        ("glmf_tp2_cap1_b8", 1024, 1, 8, False, [(1, 1), (1, 4), (1, 8)]),
        ("glmf_tp2_cap16_b8", 1024, 16, 8, False, [(1, 8), (2, 8), (4, 8), (8, 8), (16, 8)]),
        ("glmf_tp2_cap80_b8", 1024, 80, 8, False, [(8, 8), (16, 8), (32, 8), (64, 8)]),
        ("glmf_tp2_cap256_b64_ws", 1024, 256, 64, True, ws_points),
        ("glmf_tp1_cap16_b8", 2048, 16, 8, False, [(1, 8), (4, 8), (16, 8)]),
    ]

    records: list[dict[str, Any]] = []
    hdr_mcg = f" {'mcg_us':>8} {'f/mcg':>7}" if has_mcg else ""
    print("\n=== ROUTED MoE MIXED TRELLIS (FITQ vs MUL1" + (" vs MCG" if has_mcg else "") + " K4/K6) ===")
    print(f"{'scenario':<24} {'tier':<4} {'m':>3} {'R':>4} | {'fitq_us':>8} {'mul1_us':>8} {'f/mul1':>7}{hdr_mcg} | {'fitq_GBs':>8} {'%ceil':>6}")

    fixtures: dict[tuple[int, str], Any] = {}
    for inter in sorted({s[1] for s in scenarios}):
        tc = (64, 128, 64, 128)
        for arm_idx, arm in enumerate(arms):
            fixtures[(inter, arm)] = _build_moe_fixture(
                hidden, inter, num_experts, 4, 6, arm, tc, device, seed=500 + 100 * arm_idx + inter,
            )

    for label, inter, cap, block_m, ws, points in scenarios:
        tc = (64, 128, 64, 128)
        slots = max_packed_route_slots(cap * top_k, block_m, num_experts)
        max_m_blocks = (slots + block_m - 1) // block_m
        common = dict(
            size_m=cap, hidden_size=hidden, intermediate_size=inter,
            tier0_num_experts=num_experts // 2, tier1_num_experts=num_experts // 2,
            route_num_experts=num_experts, top_k=top_k, max_m_blocks=max_m_blocks,
            sms=sms, max_shared_mem=optin, force_tile_config=tc,
            tier0_bits=4, moe_block_size=block_m,
            activation="silu", swiglu_limit=10.0,
            rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
            warp_specialized=ws,
        )
        launches = {
            arm: compile_mixed_trellis(**common, trellis_codebook=arm, tier1_bits=1046 if arm == "fitq" else 6)
            for arm in arms
        }

        bindings = {}
        buffers = {}
        for arm in arms:
            tiers, mapping, desc, rot = fixtures[(inter, arm)]
            bindings[arm] = bind_mixed_trellis(
                tiers[0], tiers[1], mapping, desc, rot, launches[arm],
                gate_experts=(144, 144), up_experts=(144, 144),
            )
            buffers[arm] = make_mixed_trellis_buffers(launches[arm], device=device, sms=sms)
            warmup_mixed_trellis_route_pack(launches[arm], buffers[arm], expert_map=mapping)

        rng = torch.Generator(device="cpu").manual_seed(447 + cap)
        x_full = (torch.randn((cap, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
        w_full = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device=device, dtype=torch.float32)

        flusher.wake_clocks()
        for tier_mode, active_bits, e_lo, e_hi in (("t4", 4, 0, 144), ("t6", 6, 144, 288)):
            for m, active_k in points:
                routed_rows = m * active_k
                ids = torch.full((m, top_k), -1, dtype=torch.int32, device="cpu")
                for row in range(m):
                    picks = torch.randperm(e_hi - e_lo, generator=rng)[:active_k] + e_lo
                    ids[row, :active_k] = picks.to(torch.int32)
                ids_cuda = ids.to(device=device)
                distinct_experts = len({int(v) for v in ids.reshape(-1).tolist() if v >= 0})

                def _capture(binding, buf):
                    buf.output.fill_(float("nan"))
                    out = run_bound_mixed_trellis(x_full[:m], w_full[:m], ids_cuda, binding, buf)
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all() and (out.abs().max() > 0)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        run_bound_mixed_trellis(x_full[:m], w_full[:m], ids_cuda, binding, buf)
                    buf.output.fill_(float("nan"))
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(buf.output[:m]).all() and (buf.output[:m].abs().max() > 0)
                    return g

                graphs = {arm: _capture(bindings[arm], buffers[arm]) for arm in arms}
                res = time_interleaved_graphs(graphs, flusher, repeats=repeats)
                f_us = res["fitq"]["median_us"]
                m_us = res["mul1"]["median_us"]
                weight_bytes = distinct_experts * 3 * hidden * inter * active_bits // 8
                f_gbs = weight_bytes / (f_us * 1e3)
                pct = 100.0 * f_gbs / dram_gbs
                ratio_mul1 = f_us / m_us
                rec: dict[str, Any] = {
                    "surface": "moe",
                    "scenario": label,
                    "tier": tier_mode,
                    "bits": active_bits,
                    "hidden": hidden,
                    "inter": inter,
                    "cap": cap,
                    "block_m": block_m,
                    "ws": ws,
                    "m": m,
                    "active_k": active_k,
                    "routed_rows": routed_rows,
                    "distinct_experts": distinct_experts,
                    "fitq_us": f_us,
                    "mul1_us": m_us,
                    "ratio_fitq_over_mul1": ratio_mul1,
                    "fitq_gbs": f_gbs,
                    "pct_dram_ceiling": pct,
                    "fitq_stats": res["fitq"],
                    "mul1_stats": res["mul1"],
                }
                mcg_str = ""
                if has_mcg:
                    g_us = res["mcg"]["median_us"]
                    ratio_mcg = f_us / g_us
                    rec["mcg_us"] = g_us
                    rec["ratio_fitq_over_mcg"] = ratio_mcg
                    rec["mcg_stats"] = res["mcg"]
                    mcg_str = f" {g_us:8.2f} {ratio_mcg:6.3f}x"
                print(
                    f"  {label:<22} {tier_mode:<4} {m:>3} {routed_rows:>4} | "
                    f"{f_us:8.2f} {m_us:8.2f} {ratio_mul1:6.3f}x{mcg_str} | {f_gbs:8.1f} {pct:5.1f}%"
                )
                records.append(rec)
        del buffers, bindings, launches, x_full, w_full
        torch.cuda.empty_cache()

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="FITQ vs MUL1 vs MCG decode/prefill benchmark & audit")
    parser.add_argument("--mode", choices=["bench", "hashes", "resources"], default="bench")
    parser.add_argument("--subset", choices=["all", "dense", "fused", "moe"], default="all")
    parser.add_argument("--rows", default="1,2,4,8,16,32,64,128",
                        help="Comma-separated dense/fused row counts (e.g. 1,2,4,8,16,32,64,128,512,2048)")
    parser.add_argument("--arms", default="fitq,mul1,mcg",
                        help="Comma-separated arms to race (fitq,mul1,mcg or fitq,mul1)")
    parser.add_argument("--max-routed-rows", type=int, default=2048,
                        help="Maximum routed rows for MoE WS surface (1024 or 2048)")
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--sass-dir", type=Path, default=None)
    parser.add_argument("--offline-arch", choices=["sm120", "sm121"], default=None,
                        help="CPU-only AOT export target (for --mode hashes/resources without GPU)")
    args = parser.parse_args()

    if args.offline_arch is not None:
        from b12x._lib.aot_target import describe_target
        describe_target(args.offline_arch)

    if args.mode == "hashes":
        run_hashes_mode(args.json_out)
        return
    if args.mode == "resources":
        run_resources_mode(args.json_out, args.sass_dir)
        return

    arms = [a.strip().lower() for a in args.arms.split(",") if a.strip()]
    if "fitq" not in arms or "mul1" not in arms:
        raise ValueError("--arms must include at least fitq,mul1")

    flusher = L2Flusher()
    flusher.wake_clocks(150.0)
    telem_before = query_gpu_telemetry()
    dram = measure_dram_ceiling_gbs()
    print(
        f"GPU: {telem_before['device_name']} cc={telem_before['cc']} SMs={telem_before['sms']} "
        f"UUID={telem_before.get('uuid')} SMclk={telem_before.get('sm_clock_mhz')}MHz "
        f"MEMclk={telem_before.get('mem_clock_mhz')}MHz Pstate={telem_before.get('pstate')} "
        f"Throttle={telem_before.get('throttle_mask')}"
    )
    print(f"Empirical DRAM streaming ceiling: {dram['gbs']:.1f} GB/s ({dram['median_us']:.1f} us for {dram['bytes'] // (1<<20)} MiB)")

    row_counts = [int(x) for x in args.rows.split(",") if x.strip()]
    records: list[dict[str, Any]] = []
    if args.subset in ("all", "dense"):
        records.extend(bench_dense_surface(flusher, dram["gbs"], row_counts, arms, args.repeats))
    if args.subset in ("all", "fused"):
        records.extend(bench_fused_k8_surface(flusher, dram["gbs"], row_counts, arms, args.repeats))
    if args.subset in ("all", "moe"):
        records.extend(bench_moe_surface(flusher, dram["gbs"], arms, args.repeats, args.max_routed_rows))

    telem_after = query_gpu_telemetry()
    print(
        f"\nTelemetry after: SMclk={telem_after.get('sm_clock_mhz')}MHz "
        f"MEMclk={telem_after.get('mem_clock_mhz')}MHz Pstate={telem_after.get('pstate')} "
        f"Temp={telem_after.get('temp_c')}C Power={telem_after.get('power_draw_w')}/{telem_after.get('power_limit_w')}W "
        f"Throttle={telem_after.get('throttle_mask')}"
    )

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": arms,
        "rows": row_counts,
        "repeats": args.repeats,
        "telemetry_before": telem_before,
        "telemetry_after": telem_after,
        "dram_ceiling": dram,
        "records": records,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote JSON to {args.json_out}")


if __name__ == "__main__":
    main()
