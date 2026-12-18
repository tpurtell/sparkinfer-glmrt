"""L2-cold DRAM row curves & memory-bandwidth ceiling analysis for NemoChonk GDP AOT programs.

Measures BOTH Nano (H=24, D=3072, lower_bound=None) and Flash (H=40, D=5632,
lower_bound=-20.0) on:
- Decode row curve: C = 1, 4, 8, 16, 32, 64, 128 independent 1-token sequences
  (pure GDP core AND full BF16-projected GDP layer)
- Speculative verify (4-tok windows, spec=1) + 1-layer commit latencies
- Baseline serial prefill token curve: T = 1024, 2048, 4096, 8192 single sequence
  (pure GDP core AND full GDP layer)

Timing methodology (steady-state multi-layer L2-cold DRAM):
- Allocates rotating per-layer state/conv pools (``40`` distinct 128-slot layers =
  ``4.55 GiB`` Nano / ``7.58 GiB`` Flash, ``>> 4x`` the 128 MiB L2) and rotating
  per-layer BF16 projection weight banks (``>= 1.9 GiB`` Nano / ``3.0 GiB`` Flash).
- Before each row point, flushes the L2 cache with a ``>= max(512 MiB, 4 * L2)``
  sweep so all rotating pools start cold in DRAM, warms through enough distinct
  layers to fill L2 with dirty state writes (matching real 32/40-layer serving),
  and then times ``iters`` consecutive distinct cold layers back-to-back so EVERY
  timed layer pays BOTH cold DRAM reads AND DRAM dirty-writeback evictions (unlike
  a single post-flush launch, which can hide ``< 128 MiB`` of writes inside L2).
- Reports effective bandwidth against BOTH nominal spec GDDR7 peak (``1792 GB/s``
  on RTX PRO 6000) AND the measured active memory-clock peak sampled under load.
- Records and prints raw timing samples (not only medians) in run order.
- Optional ``--also-warm`` prints a separate L2-warm (single pool, no flush) table
  explicitly labeled as NOT DRAM bandwidth (no ``%DRAM`` columns).

Correctness note:
- Verifies finite and nonzero output sanity before timing each shape. Full
  numerical oracle parity against ``families.nemochonk.ops`` is gated by
  ``tests/integration/test_cuteafd_nemochonk_gdp.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import cuda.bindings.driver as cuda
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b12x.integration.cuteafd import NEMOCHONK_FLASH, NEMOCHONK_NANO
from b12x.integration.cuteafd import nemochonk_gdp as gdp

# RTX PRO 6000 Blackwell Workstation nominal spec peak GDDR7 bandwidth (14001 MHz * 2 * 64 B).
DEFAULT_SPEC_PEAK_GBPS = 1792.0


def _git_info() -> tuple[str, str]:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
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


def _query_smi() -> dict[str, object]:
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
        raw = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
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
        # GDDR/HBM effective transfer rate = 2 * mem_clock * (bus_width_bits / 8) bytes/s.
        return mem_mhz * 2.0 * (bus_width_bits / 8.0) / 1000.0
    return spec_peak_gbps


def _time_rotating_stream_us(
    launch_step,
    *,
    flush_buf: torch.Tensor,
    warmup: int,
    iters: int,
    sleep_cycles: int = 4_000_000,
) -> list[float]:
    """Stream through ``warmup + iters`` distinct rotating layers back-to-back.

    Starts from a clean ``flush_buf.max()`` cold baseline, primes L2 into steady-state
    multi-layer dirty writeback across ``warmup`` distinct layers, then records
    per-layer CUDA events back-to-back for ``iters`` fresh cold layers with zero
    inter-layer host stalls.
    """
    flush_buf.max()
    torch.cuda.synchronize()

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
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


def _time_warm_single_us(
    fn,
    *,
    warmup: int = 10,
    iters: int = 20,
    sleep_cycles: int = 3_000_000,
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


def _time_flushed_single_us(
    fn,
    *,
    flush_buf: torch.Tensor,
    warmup: int = 3,
    iters: int = 8,
    sleep_cycles: int = 3_000_000,
) -> list[float]:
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


def _core_min_bytes(g, seqs: int, tokens: int) -> int:
    """Minimum logical DRAM bytes for GDP core (state R/W + conv_state R/W + weights + I/O)."""
    state_rw = 2 * seqs * g.gdp_state_bytes
    conv_st_rw = 2 * seqs * g.gdp_conv_state_bytes
    weights = g.gdp_conv_width * 4 * 4 + g.gdp_heads * 8 + g.gdp_value_width * 2
    io_bytes = tokens * (g.gdp_in_width + g.gdp_value_width) * 2
    return state_rw + conv_st_rw + weights + io_bytes


def _core_working_set_bytes(g, seqs: int, tokens: int) -> int:
    """Unique resident footprint per layer (state + conv_state + weights + I/O)."""
    return (
        seqs * (g.gdp_state_bytes + g.gdp_conv_state_bytes)
        + g.gdp_conv_width * 4 * 4
        + g.gdp_heads * 8
        + g.gdp_value_width * 2
        + tokens * (g.gdp_in_width + g.gdp_value_width) * 2
    )


def _full_min_bytes(g, seqs: int, tokens: int) -> int:
    """Minimum logical DRAM bytes for full GDP layer (adds BF16 w_in + w_out + x/out)."""
    state_rw = 2 * seqs * g.gdp_state_bytes
    conv_st_rw = 2 * seqs * g.gdp_conv_state_bytes
    proj_weights = (g.gdp_in_width * g.hidden + g.hidden * g.gdp_value_width) * 2
    core_weights = g.gdp_conv_width * 4 * 4 + g.gdp_heads * 8 + g.gdp_value_width * 2
    io_bytes = tokens * 2 * g.hidden * 2
    return state_rw + conv_st_rw + proj_weights + core_weights + io_bytes


def _fmt_raw(raw_us: list[float]) -> str:
    return "[" + ", ".join(f"{v:.1f}" for v in raw_us) + "]"


def bench_family(
    name: str,
    g,
    *,
    flush_buf: torch.Tensor,
    l2_bytes: int,
    spec_peak_gbps: float,
    bus_width_bits: int,
    iters: int,
    prefill_iters: int,
    also_warm: bool,
    print_raw: bool,
) -> dict[str, object]:
    print(f"\n=== {name} (H={g.gdp_heads}, D={g.hidden}, dk=128, dv=64, R=3, lb={g.decay_lower_bound}) ===")
    gen = torch.Generator(device="cuda").manual_seed(42)

    # Rotating multi-layer banks:
    # - 40 layers x 128 slots = 5120 distinct slots (Nano: 4.55 GiB, Flash: 7.58 GiB >> 128 MiB L2)
    # - Distinct weight sets totaling >= 2.0 GiB (Nano: 16 sets = 1.97 GiB; Flash: 8 sets = 3.01 GiB)
    max_c = 128
    rot_layers_128 = 40
    total_slots = rot_layers_128 * max_c
    n_weight_sets = 16 if g.hidden <= 3072 else 8

    w_in_bank = [
        (torch.randn((g.gdp_in_width, g.hidden), generator=gen, device="cuda") * (g.hidden ** -0.5)).bfloat16().contiguous()
        for _ in range(n_weight_sets)
    ]
    w_out_bank = [
        (torch.randn((g.hidden, g.gdp_value_width), generator=gen, device="cuda") * (g.gdp_value_width ** -0.5)).bfloat16().contiguous()
        for _ in range(n_weight_sets)
    ]
    conv_w_bank = [
        (torch.randn((g.gdp_conv_width, 4), generator=gen, device="cuda") * 0.3).float().contiguous()
        for _ in range(n_weight_sets)
    ]
    a_log_bank = [
        (torch.randn((g.gdp_heads,), generator=gen, device="cuda") * 0.5).float().contiguous()
        for _ in range(n_weight_sets)
    ]
    dt_bias_bank = [
        (torch.randn((g.gdp_heads,), generator=gen, device="cuda") * 0.5).float().contiguous()
        for _ in range(n_weight_sets)
    ]
    norm_w_bank = [
        (1.0 + 0.1 * torch.randn((g.gdp_value_width,), generator=gen, device="cuda")).bfloat16().contiguous()
        for _ in range(n_weight_sets)
    ]

    # Allocate contiguous rotating state/conv banks initialized with non-trivial finite data.
    state_tile = torch.randn((max_c, g.gdp_heads, 64, 128), generator=gen, device="cuda") * 0.05
    conv_tile = (torch.randn((max_c, 3, g.gdp_conv_width), generator=gen, device="cuda") * 0.2).bfloat16()
    state_bank = state_tile.repeat(rot_layers_128, 1, 1, 1).contiguous()
    conv_bank = conv_tile.repeat(rot_layers_128, 1, 1).contiguous()
    del state_tile, conv_tile

    state_bank_gb = (state_bank.numel() * 4 + conv_bank.numel() * 2) / (1 << 30)
    weight_bank_gb = (
        n_weight_sets * (g.gdp_in_width * g.hidden + g.hidden * g.gdp_value_width) * 2
    ) / (1 << 30)

    p_core_dec = gdp.compile_nemochonk_gdp_core_aot(g, max_rows=128, decode=True, replay_rows=128)
    p_full_dec = gdp.compile_nemochonk_gdp_aot(g, max_rows=128, decode=True, replay_rows=128)
    p_core_pre = gdp.compile_nemochonk_gdp_core_aot(g, max_rows=8192)
    p_full_pre = gdp.compile_nemochonk_gdp_aot(g, max_rows=8192)
    p_commit = gdp.compile_nemochonk_gdp_commit_for(p_full_dec, g)
    gdp.validate_nemochonk_gdp_commit_pairing(p_core_dec, p_commit)

    mixed_all = (torch.randn((max_c, g.gdp_conv_width), generator=gen, device="cuda") * 0.4).bfloat16()
    gate_all = (torch.randn((max_c, g.gdp_value_width), generator=gen, device="cuda") * 0.5).bfloat16()
    decay_all = (torch.randn((max_c, g.gdp_heads), generator=gen, device="cuda") * 1.0).bfloat16()
    beta_all = (torch.randn((max_c, g.gdp_beta_width), generator=gen, device="cuda") * 1.0).bfloat16()
    x_all = (torch.randn((max_c, g.hidden), generator=gen, device="cuda") * 0.4).bfloat16()
    core_out_all = torch.empty((max_c, g.gdp_value_width), dtype=torch.bfloat16, device="cuda")
    full_out_all = torch.empty((max_c, g.hidden), dtype=torch.bfloat16, device="cuda")
    replay_bank_layers = 8
    replay_bank = torch.zeros(
        (replay_bank_layers, p_core_dec.geometry["replay_bytes"] // 4), dtype=torch.float32, device="cuda"
    )
    core_scratch = torch.empty(p_core_dec.scratch_bytes(max_c)["scratch"], dtype=torch.uint8, device="cuda")
    full_scratch = torch.empty(p_full_dec.scratch_bytes(max_c)["scratch"], dtype=torch.uint8, device="cuda")

    # Warm GPU into active P-state by streaming full layers, then sample active telemetry.
    sl_warm = torch.arange(64, dtype=torch.int32, device="cuda")
    for w_i in range(n_weight_sets):
        p_full_dec.launch(
            x_all[:64], w_in_bank[w_i], conv_w_bank[w_i], a_log_bank[w_i], dt_bias_bank[w_i],
            norm_w_bank[w_i], w_out_bank[w_i], conv_bank, state_bank,
            sl_warm + w_i * 64, sl_warm, full_out_all[:64], None, full_scratch,
            scalars=(64, 0),
        )
    active_smi = _query_smi()
    torch.cuda.synchronize()
    clk_peak_gbps = _clock_peak_gbps(active_smi, bus_width_bits, spec_peak_gbps)
    print(
        f"rotating_pools: {total_slots} state/conv slots ({state_bank_gb:.2f} GiB), "
        f"{n_weight_sets} weight sets ({weight_bank_gb:.2f} GiB)"
    )
    print(
        f"active_telemetry: pstate={active_smi['pstate']} sm={active_smi['sm_mhz']:.0f} MHz "
        f"mem={active_smi['mem_mhz']:.0f}/{active_smi['max_mem_mhz']:.0f} MHz "
        f"power_limit={active_smi['power_limit_w']:.0f} W temp={active_smi['temp_c']:.0f} C | "
        f"spec_peak={spec_peak_gbps:.1f} GB/s clk_peak={clk_peak_gbps:.1f} GB/s"
    )

    records: dict[str, object] = {
        "family": name,
        "rotating_state_conv_gib": round(state_bank_gb, 3),
        "rotating_weights_gib": round(weight_bank_gb, 3),
        "active_smi": active_smi,
        "spec_peak_gbps": spec_peak_gbps,
        "clk_peak_gbps": round(clk_peak_gbps, 2),
        "decode_cold": [],
        "decode_warm": [],
        "verify_commit_cold": [],
        "prefill_cold": [],
    }

    print(
        f"\nDecode row curve — L2-COLD STEADY-STATE STREAMING DRAM "
        f"(1 tok/seq, spec=0, rotating {state_bank_gb:.2f} GiB state + {weight_bank_gb:.2f} GiB weights):"
    )
    print(
        f"{'rows':>5} {'wsMB':>6} | {'core_med':>8} {'min':>7} {'us/r':>6} {'cMB':>7} {'GB/s':>7} {'%spec':>6} {'%clk':>6} | "
        f"{'full_med':>8} {'min':>7} {'us/r':>6} {'fMB':>7} {'GB/s':>7} {'%spec':>6} {'%clk':>6}"
    )
    warm_rows = []
    for rows in (1, 4, 8, 16, 32, 64, 128):
        n_groups = total_slots // rows
        sf = torch.arange(rows, dtype=torch.int32, device="cuda")
        slot_groups = [
            torch.arange(i * rows, (i + 1) * rows, dtype=torch.int32, device="cuda")
            for i in range(n_groups)
        ]
        m_qkv = mixed_all[:rows].contiguous()
        gt = gate_all[:rows].contiguous()
        dc = decay_all[:rows].contiguous()
        bt = beta_all[:rows].contiguous()
        co = core_out_all[:rows]
        x = x_all[:rows].contiguous()
        fo = full_out_all[:rows]

        def step_core(idx: int):
            sg = slot_groups[idx % n_groups]
            wi = idx % n_weight_sets
            p_core_dec.launch(
                m_qkv, gt, dc, bt, conv_w_bank[wi], a_log_bank[wi], dt_bias_bank[wi], norm_w_bank[wi],
                conv_bank, state_bank, sg, sf, co, None, core_scratch,
                scalars=(rows, 0),
            )

        def step_full(idx: int):
            sg = slot_groups[idx % n_groups]
            wi = idx % n_weight_sets
            p_full_dec.launch(
                x, w_in_bank[wi], conv_w_bank[wi], a_log_bank[wi], dt_bias_bank[wi],
                norm_w_bank[wi], w_out_bank[wi], conv_bank, state_bank, sg, sf, fo, None, full_scratch,
                scalars=(rows, 0),
            )

        # Finite/nonzero output sanity before timing
        step_core(0)
        step_full(0)
        torch.cuda.synchronize()
        assert torch.isfinite(co).all() and torch.count_nonzero(co) > 0
        assert torch.isfinite(fo).all() and torch.count_nonzero(fo) > 0

        # Choose warmup count so >= 1.5x L2 of dirty state/weight traffic is already in L2
        # before the timed iterations start, while keeping every timed iteration on a cold pool.
        core_ws = _core_working_set_bytes(g, rows, rows)
        full_ws = core_ws + (g.gdp_in_width * g.hidden + g.hidden * g.gdp_value_width) * 2
        core_warm = min(max(8, int(math.ceil(1.5 * l2_bytes / max(core_ws, 1)))), max(n_groups - iters, 8))
        full_warm = min(max(6, int(math.ceil(1.5 * l2_bytes / max(full_ws, 1)))), max(n_groups - iters, 6))

        c_samples = _time_rotating_stream_us(step_core, flush_buf=flush_buf, warmup=core_warm, iters=iters)
        f_samples = _time_rotating_stream_us(step_full, flush_buf=flush_buf, warmup=full_warm, iters=iters)
        c_st = _stats(c_samples)
        f_st = _stats(f_samples)
        c_us = float(c_st["median_us"])
        f_us = float(f_st["median_us"])
        c_bytes = _core_min_bytes(g, rows, rows)
        f_bytes = _full_min_bytes(g, rows, rows)
        ws_mb = core_ws / 1e6
        c_gbps = c_bytes / (c_us * 1e3)
        f_gbps = f_bytes / (f_us * 1e3)
        print(
            f"{rows:5d} {ws_mb:6.1f} | {c_us:8.1f} {float(c_st['min_us']):7.1f} {c_us/rows:6.2f} "
            f"{c_bytes/1e6:7.2f} {c_gbps:7.1f} {100*c_gbps/spec_peak_gbps:5.1f}% {100*c_gbps/clk_peak_gbps:5.1f}% | "
            f"{f_us:8.1f} {float(f_st['min_us']):7.1f} {f_us/rows:6.2f} "
            f"{f_bytes/1e6:7.2f} {f_gbps:7.1f} {100*f_gbps/spec_peak_gbps:5.1f}% {100*f_gbps/clk_peak_gbps:5.1f}%"
        )
        if print_raw:
            print(f"  raw_cold[rows={rows}] core_us={_fmt_raw(c_st['raw_us'])}")
            print(f"  raw_cold[rows={rows}] full_us={_fmt_raw(f_st['raw_us'])}")

        records["decode_cold"].append(
            {
                "rows": rows,
                "core_working_set_mb": round(ws_mb, 2),
                "core_bytes": c_bytes,
                "core_gbps": round(c_gbps, 2),
                "core_pct_spec": round(100.0 * c_gbps / spec_peak_gbps, 2),
                "core_pct_clk": round(100.0 * c_gbps / clk_peak_gbps, 2),
                "core": c_st,
                "full_bytes": f_bytes,
                "full_gbps": round(f_gbps, 2),
                "full_pct_spec": round(100.0 * f_gbps / spec_peak_gbps, 2),
                "full_pct_clk": round(100.0 * f_gbps / clk_peak_gbps, 2),
                "full": f_st,
            }
        )

        if also_warm:
            cw_st = _stats(_time_warm_single_us(lambda: step_core(0), iters=iters))
            fw_st = _stats(_time_warm_single_us(lambda: step_full(0), iters=iters))
            warm_rows.append((rows, c_bytes, f_bytes, cw_st, fw_st))

    if also_warm:
        print("\nDecode row curve — L2-WARM reference (single pool, NO flush; NOT DRAM bandwidth):")
        print(f"{'rows':>5} | {'core_med':>8} {'min':>7} {'us/r':>6} {'L2_GB/s':>8} | {'full_med':>8} {'min':>7} {'us/r':>6} {'L2_GB/s':>8}")
        for rows, c_bytes, f_bytes, cw_st, fw_st in warm_rows:
            cu = float(cw_st["median_us"])
            fu = float(fw_st["median_us"])
            print(
                f"{rows:5d} | {cu:8.1f} {float(cw_st['min_us']):7.1f} {cu/rows:6.2f} {c_bytes/(cu*1e3):8.1f} | "
                f"{fu:8.1f} {float(fw_st['min_us']):7.1f} {fu/rows:6.2f} {f_bytes/(fu*1e3):8.1f}"
            )
            records["decode_warm"].append({"rows": rows, "core": cw_st, "full": fw_st})

    # Verify (4-tok windows, spec=1) + commit (1 layer), L2-cold rotating pools
    print("\nSpeculative verify (4 tok/seq, spec=1) + commit (1 layer, keep=3) — L2-COLD ROTATING:")
    print(f"{'seqs':>5} {'rows':>5} | {'core_ver_med':>12} {'min':>7} | {'full_ver_med':>12} {'min':>7} | {'commit1L_med':>12} {'min':>7}")
    for seqs in (1, 4, 16, 32):
        rows = seqs * 4
        n_groups = total_slots // seqs
        sf = torch.tensor([s * 4 for s in range(seqs) for _ in range(4)], dtype=torch.int32, device="cuda")
        slot_groups = [
            torch.tensor([i * seqs + s for s in range(seqs) for _ in range(4)], dtype=torch.int32, device="cuda")
            for i in range(n_groups)
        ]
        table_groups = [
            torch.tensor(
                [[i * seqs + s for s in range(seqs)], [s * 4 for s in range(seqs)], [3] * seqs],
                dtype=torch.int32, device="cuda",
            )
            for i in range(n_groups)
        ]
        m_qkv = mixed_all[:rows].contiguous()
        gt = gate_all[:rows].contiguous()
        dc = decay_all[:rows].contiguous()
        bt = beta_all[:rows].contiguous()
        co = core_out_all[:rows]
        x = x_all[:rows].contiguous()
        fo = full_out_all[:rows]

        def step_cver(idx: int):
            wi = idx % n_weight_sets
            ri = idx % replay_bank_layers
            p_core_dec.launch(
                m_qkv, gt, dc, bt, conv_w_bank[wi], a_log_bank[wi], dt_bias_bank[wi], norm_w_bank[wi],
                conv_bank, state_bank, slot_groups[idx % n_groups], sf, co, replay_bank[ri], core_scratch,
                scalars=(rows, 1),
            )

        def step_fver(idx: int):
            wi = idx % n_weight_sets
            ri = idx % replay_bank_layers
            p_full_dec.launch(
                x, w_in_bank[wi], conv_w_bank[wi], a_log_bank[wi], dt_bias_bank[wi],
                norm_w_bank[wi], w_out_bank[wi], conv_bank, state_bank, slot_groups[idx % n_groups], sf,
                fo, replay_bank[ri], full_scratch,
                scalars=(rows, 1),
            )

        def step_commit(idx: int):
            ri = idx % replay_bank_layers
            p_commit.launch(
                state_bank.unsqueeze(0), conv_bank.unsqueeze(0), replay_bank[ri : ri + 1],
                table_groups[idx % n_groups],
                scalars=(seqs, 1, total_slots),
            )

        # Populate replay bank cleanly before timing commit
        for ri in range(replay_bank_layers):
            step_cver(ri)
        torch.cuda.synchronize()

        ver_ws = _core_working_set_bytes(g, seqs, rows)
        ver_warm = min(max(8, int(math.ceil(1.5 * l2_bytes / max(ver_ws, 1)))), max(n_groups - iters, 8))
        cv_st = _stats(_time_rotating_stream_us(step_cver, flush_buf=flush_buf, warmup=ver_warm, iters=iters))
        fv_st = _stats(_time_rotating_stream_us(step_fver, flush_buf=flush_buf, warmup=8, iters=iters))
        cm_st = _stats(_time_rotating_stream_us(step_commit, flush_buf=flush_buf, warmup=ver_warm, iters=iters))
        print(
            f"{seqs:5d} {rows:5d} | {float(cv_st['median_us']):12.1f} {float(cv_st['min_us']):7.1f} | "
            f"{float(fv_st['median_us']):12.1f} {float(fv_st['min_us']):7.1f} | "
            f"{float(cm_st['median_us']):12.1f} {float(cm_st['min_us']):7.1f}"
        )
        if print_raw:
            print(
                f"  raw_cold[ver seqs={seqs}] core={_fmt_raw(cv_st['raw_us'])} "
                f"full={_fmt_raw(fv_st['raw_us'])} commit1L={_fmt_raw(cm_st['raw_us'])}"
            )
        records["verify_commit_cold"].append(
            {"seqs": seqs, "rows": rows, "core_ver": cv_st, "full_ver": fv_st, "commit_1L": cm_st}
        )

    # Baseline serial prefill token curve: T = 1024, 2048, 4096, 8192 (single sequence), L2-cold
    max_t = 8192
    conv_1 = torch.zeros((1, 3, g.gdp_conv_width), dtype=torch.bfloat16, device="cuda")
    state_1 = torch.zeros((1, g.gdp_heads, 64, 128), dtype=torch.float32, device="cuda")
    mixed_pre = (torch.randn((max_t, g.gdp_conv_width), generator=gen, device="cuda") * 0.4).bfloat16()
    gate_pre = (torch.randn((max_t, g.gdp_value_width), generator=gen, device="cuda") * 0.5).bfloat16()
    decay_pre = (torch.randn((max_t, g.gdp_heads), generator=gen, device="cuda") * 1.0).bfloat16()
    beta_pre = (torch.randn((max_t, g.gdp_beta_width), generator=gen, device="cuda") * 1.0).bfloat16()
    x_pre = (torch.randn((max_t, g.hidden), generator=gen, device="cuda") * 0.4).bfloat16()
    co_pre = torch.empty((max_t, g.gdp_value_width), dtype=torch.bfloat16, device="cuda")
    fo_pre = torch.empty((max_t, g.hidden), dtype=torch.bfloat16, device="cuda")
    cs_pre = torch.empty(p_core_pre.scratch_bytes(max_t)["scratch"], dtype=torch.uint8, device="cuda")
    fs_pre = torch.empty(p_full_pre.scratch_bytes(max_t)["scratch"], dtype=torch.uint8, device="cuda")
    z_pre = torch.zeros((max_t,), dtype=torch.int32, device="cuda")

    print("\nBaseline serial prefill token curve (1 sequence) — L2-COLD (512 MiB flush before each launch):")
    print(f"{'tokens':>6} | {'core ms':>9} {'min ms':>8} {'us/tok':>8} {'tok/s':>10} | {'full ms':>9} {'min ms':>8} {'us/tok':>8} {'tok/s':>10}")
    for t_len in (1024, 2048, 4096, 8192):
        def run_cp():
            p_core_pre.launch(
                mixed_pre[:t_len], gate_pre[:t_len], decay_pre[:t_len], beta_pre[:t_len],
                conv_w_bank[0], a_log_bank[0], dt_bias_bank[0], norm_w_bank[0],
                conv_1, state_1, z_pre[:t_len], z_pre[:t_len],
                co_pre[:t_len], cs_pre, scalars=(t_len,),
            )

        def run_fp():
            p_full_pre.launch(
                x_pre[:t_len], w_in_bank[0], conv_w_bank[0], a_log_bank[0], dt_bias_bank[0],
                norm_w_bank[0], w_out_bank[0], conv_1, state_1, z_pre[:t_len], z_pre[:t_len],
                fo_pre[:t_len], fs_pre, scalars=(t_len,),
            )

        run_cp()
        run_fp()
        torch.cuda.synchronize()
        assert torch.isfinite(co_pre[:t_len]).all() and torch.count_nonzero(co_pre[:t_len]) > 0
        assert torch.isfinite(fo_pre[:t_len]).all() and torch.count_nonzero(fo_pre[:t_len]) > 0

        cp_st = _stats(_time_flushed_single_us(run_cp, flush_buf=flush_buf, warmup=3, iters=prefill_iters))
        fp_st = _stats(_time_flushed_single_us(run_fp, flush_buf=flush_buf, warmup=3, iters=prefill_iters))
        c_ms = float(cp_st["median_us"]) / 1000.0
        f_ms = float(fp_st["median_us"]) / 1000.0
        print(
            f"{t_len:6d} | {c_ms:9.3f} {float(cp_st['min_us'])/1000.0:8.3f} {1e3*c_ms/t_len:8.2f} {t_len/(c_ms*1e-3):10.0f} | "
            f"{f_ms:9.3f} {float(fp_st['min_us'])/1000.0:8.3f} {1e3*f_ms/t_len:8.2f} {t_len/(f_ms*1e-3):10.0f}"
        )
        if print_raw:
            print(f"  raw_cold[pre T={t_len}] core_us={_fmt_raw(cp_st['raw_us'])} full_us={_fmt_raw(fp_st['raw_us'])}")
        records["prefill_cold"].append({"tokens": t_len, "core": cp_st, "full": fp_st})

    del state_bank, conv_bank, w_in_bank, w_out_bank
    torch.cuda.empty_cache()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--peak-gbps", type=float, default=DEFAULT_SPEC_PEAK_GBPS, help="Nominal spec GDDR/HBM peak GB/s")
    parser.add_argument("--families", nargs="+", default=["nano", "flash"], choices=["nano", "flash"])
    parser.add_argument("--flush-mb", type=int, default=512, help="Minimum L2 eviction buffer size in MiB (actual >= 4x L2)")
    parser.add_argument("--iters", type=int, default=25, help="Timed rotating iterations per decode/verify point")
    parser.add_argument("--prefill-iters", type=int, default=10, help="Timed flushed iterations per prefill point")
    parser.add_argument("--also-warm", action="store_true", help="Also print separate L2-warm (no flush) reference table")
    parser.add_argument("--no-raw", action="store_true", help="Suppress raw sample lines on stdout (still written to --json)")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path with full raw timings")
    args = parser.parse_args()

    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    l2_bytes = int(getattr(props, "L2_cache_size", 128 << 20))
    bus_width_bits = _bus_width_bits(dev)
    flush_bytes = max(int(args.flush_mb) * (1 << 20), 4 * l2_bytes)
    flush_buf = torch.zeros(flush_bytes // 4, dtype=torch.int32, device="cuda")

    sha, wt_state = _git_info()
    smi_init = _query_smi()
    print(f"command={' '.join(sys.argv)}")
    print(f"commit={sha} ({wt_state})")
    print(
        f"gpu={props.name} cc={props.major}.{props.minor} sms={props.multi_processor_count} "
        f"l2={l2_bytes / (1 << 20):.1f} MiB bus={bus_width_bits}-bit uuid={smi_init['uuid']} "
        f"flush={flush_bytes / (1 << 20):.0f} MiB + rotating multi-layer pools"
    )

    payload = {
        "command": sys.argv,
        "commit": sha,
        "worktree": wt_state,
        "gpu": {
            "name": props.name,
            "cc": f"{props.major}.{props.minor}",
            "sms": props.multi_processor_count,
            "l2_bytes": l2_bytes,
            "bus_width_bits": bus_width_bits,
            "smi_init": smi_init,
        },
        "flush_bytes": flush_bytes,
        "spec_peak_gbps": args.peak_gbps,
        "families": [],
    }
    for fam in args.families:
        rec = bench_family(
            "Nano" if fam == "nano" else "Flash",
            NEMOCHONK_NANO if fam == "nano" else NEMOCHONK_FLASH,
            flush_buf=flush_buf,
            l2_bytes=l2_bytes,
            spec_peak_gbps=args.peak_gbps,
            bus_width_bits=bus_width_bits,
            iters=args.iters,
            prefill_iters=args.prefill_iters,
            also_warm=args.also_warm,
            print_raw=not args.no_raw,
        )
        payload["families"].append(rec)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nWrote JSON report: {args.json}")


if __name__ == "__main__":
    main()
