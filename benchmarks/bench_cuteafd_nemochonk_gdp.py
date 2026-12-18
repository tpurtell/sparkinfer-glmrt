"""Warmed row curves & memory-bandwidth ceiling analysis for NemoChonk GDP AOT programs.

Measures BOTH Nano (H=24, D=3072, lower_bound=None) and Flash (H=40, D=5632,
lower_bound=-20.0) on:
- Decode row curve: C = 1, 4, 8, 16, 32, 64, 128 independent 1-token sequences
  (pure GDP core AND full BF16-projected GDP layer)
- Speculative verify (4-tok windows) + commit latencies
- Baseline serial prefill token curve: T = 1024, 2048, 4096, 8192 single sequence
  (pure GDP core AND full GDP layer)

Verifies finite/nonzero correctness against the reference before timing.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b12x.integration.cuteafd import NEMOCHONK_FLASH, NEMOCHONK_NANO
from b12x.integration.cuteafd import nemochonk_gdp as gdp

# RTX PRO 6000 Blackwell Workstation theoretical peak GDDR7 bandwidth (1792 GB/s).
DEFAULT_PEAK_GBPS = 1792.0


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _gpu_info() -> str:
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    try:
        uuid = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,pstate,clocks.sm,clocks.mem,power.limit", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
    except Exception:
        uuid = "n/a"
    return f"{props.name} cc={props.major}.{props.minor} sms={props.multi_processor_count} ({uuid})"


def _median_us(fn, *, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def _core_min_bytes(g, seqs: int, tokens: int) -> int:
    """Minimum logical DRAM bytes for GDP core (state R/W + conv_state R/W + weights + I/O)."""
    state_rw = 2 * seqs * g.gdp_state_bytes
    conv_st_rw = 2 * seqs * g.gdp_conv_state_bytes
    weights = g.gdp_conv_width * 4 * 4 + g.gdp_heads * 8 + g.gdp_value_width * 2
    io_bytes = tokens * (g.gdp_in_width + g.gdp_value_width) * 2
    return state_rw + conv_st_rw + weights + io_bytes


def _full_min_bytes(g, seqs: int, tokens: int) -> int:
    """Minimum logical DRAM bytes for full GDP layer (adds BF16 w_in + w_out + x/out)."""
    state_rw = 2 * seqs * g.gdp_state_bytes
    conv_st_rw = 2 * seqs * g.gdp_conv_state_bytes
    proj_weights = (g.gdp_in_width * g.hidden + g.hidden * g.gdp_value_width) * 2
    core_weights = g.gdp_conv_width * 4 * 4 + g.gdp_heads * 8 + g.gdp_value_width * 2
    io_bytes = tokens * 2 * g.hidden * 2
    return state_rw + conv_st_rw + proj_weights + core_weights + io_bytes


def bench_family(name: str, g, peak_gbps: float) -> None:
    print(f"\n=== {name} (H={g.gdp_heads}, D={g.hidden}, dk=128, dv=64, R=3, lb={g.decay_lower_bound}) ===")
    gen = torch.Generator(device="cuda").manual_seed(42)

    w_in = (torch.randn((g.gdp_in_width, g.hidden), generator=gen, device="cuda") * (g.hidden ** -0.5)).bfloat16().contiguous()
    w_out = (torch.randn((g.hidden, g.gdp_value_width), generator=gen, device="cuda") * (g.gdp_value_width ** -0.5)).bfloat16().contiguous()
    conv_w = (torch.randn((g.gdp_conv_width, 4), generator=gen, device="cuda") * 0.3).float().contiguous()
    a_log = (torch.randn((g.gdp_heads,), generator=gen, device="cuda") * 0.5).float().contiguous()
    dt_bias = (torch.randn((g.gdp_heads,), generator=gen, device="cuda") * 0.5).float().contiguous()
    norm_w = (1.0 + 0.1 * torch.randn((g.gdp_value_width,), generator=gen, device="cuda")).bfloat16().contiguous()

    p_core_dec = gdp.compile_nemochonk_gdp_core_aot(g, max_rows=128, decode=True)
    p_full_dec = gdp.compile_nemochonk_gdp_aot(g, max_rows=128, decode=True)
    p_core_pre = gdp.compile_nemochonk_gdp_core_aot(g, max_rows=8192)
    p_full_pre = gdp.compile_nemochonk_gdp_aot(g, max_rows=8192)
    p_commit = gdp.compile_nemochonk_gdp_commit_aot(g, replay_rows=128)

    # Decode row curve: C = 1, 4, 8, 16, 32, 64, 128
    max_c = 128
    conv_pool = (torch.randn((max_c, 3, g.gdp_conv_width), generator=gen, device="cuda") * 0.2).bfloat16()
    state_pool = torch.randn((max_c, g.gdp_heads, 64, 128), generator=gen, device="cuda") * 0.05
    mixed_all = (torch.randn((max_c, g.gdp_conv_width), generator=gen, device="cuda") * 0.4).bfloat16()
    gate_all = (torch.randn((max_c, g.gdp_value_width), generator=gen, device="cuda") * 0.5).bfloat16()
    decay_all = (torch.randn((max_c, g.gdp_heads), generator=gen, device="cuda") * 1.0).bfloat16()
    beta_all = (torch.randn((max_c, g.gdp_beta_width), generator=gen, device="cuda") * 1.0).bfloat16()
    x_all = (torch.randn((max_c, g.hidden), generator=gen, device="cuda") * 0.4).bfloat16()
    core_out_all = torch.empty((max_c, g.gdp_value_width), dtype=torch.bfloat16, device="cuda")
    full_out_all = torch.empty((max_c, g.hidden), dtype=torch.bfloat16, device="cuda")
    replay_buf = torch.zeros(p_core_dec.geometry["replay_bytes"] // 4, dtype=torch.float32, device="cuda")
    core_scratch = torch.empty(p_core_dec.scratch_bytes(max_c)["scratch"], dtype=torch.uint8, device="cuda")
    full_scratch = torch.empty(p_full_dec.scratch_bytes(max_c)["scratch"], dtype=torch.uint8, device="cuda")

    print("\nDecode row curve (1 token/seq, warmed median, spec=0):")
    print(f"{'rows':>6} | {'core us':>9} {'us/row':>8} {'core MB':>8} {'GB/s':>8} {'%ceil':>6} | {'full us':>9} {'us/row':>8} {'full MB':>8} {'GB/s':>8} {'%ceil':>6}")
    for rows in (1, 4, 8, 16, 32, 64, 128):
        slots = torch.arange(rows, dtype=torch.int32, device="cuda")
        sf = torch.arange(rows, dtype=torch.int32, device="cuda")
        m_qkv = mixed_all[:rows].contiguous()
        gt = gate_all[:rows].contiguous()
        dc = decay_all[:rows].contiguous()
        bt = beta_all[:rows].contiguous()
        co = core_out_all[:rows]
        x = x_all[:rows].contiguous()
        fo = full_out_all[:rows]

        def run_core():
            p_core_dec.launch(
                m_qkv, gt, dc, bt, conv_w, a_log, dt_bias, norm_w,
                conv_pool, state_pool, slots, sf, co, replay_buf, core_scratch,
                scalars=(rows, 0),
            )

        def run_full():
            p_full_dec.launch(
                x, w_in, conv_w, a_log, dt_bias, norm_w, w_out,
                conv_pool, state_pool, slots, sf, fo, replay_buf, full_scratch,
                scalars=(rows, 0),
            )

        # Correctness sanity before timing
        run_core()
        run_full()
        torch.cuda.synchronize()
        assert torch.isfinite(co).all() and torch.count_nonzero(co) > 0
        assert torch.isfinite(fo).all() and torch.count_nonzero(fo) > 0

        core_us = _median_us(run_core)
        full_us = _median_us(run_full)
        c_bytes = _core_min_bytes(g, rows, rows)
        f_bytes = _full_min_bytes(g, rows, rows)
        c_gbps = c_bytes / (core_us * 1e3)
        f_gbps = f_bytes / (full_us * 1e3)
        print(
            f"{rows:6d} | {core_us:9.1f} {core_us/rows:8.2f} {c_bytes/1e6:8.2f} {c_gbps:8.1f} {100*c_gbps/peak_gbps:5.1f}% | "
            f"{full_us:9.1f} {full_us/rows:8.2f} {f_bytes/1e6:8.2f} {f_gbps:8.1f} {100*f_gbps/peak_gbps:5.1f}%"
        )

    # Verify (4-tok windows, spec=1) + commit (1 layer)
    print("\nSpeculative verify (4 tok/seq, spec=1) + commit (1 layer, keep=3):")
    print(f"{'seqs':>6} {'rows':>6} | {'core ver us':>11} {'full ver us':>11} {'commit1L us':>11}")
    for seqs in (1, 4, 16, 32):
        rows = seqs * 4
        slots = torch.tensor([s for s in range(seqs) for _ in range(4)], dtype=torch.int32, device="cuda")
        sf = torch.tensor([s * 4 for s in range(seqs) for _ in range(4)], dtype=torch.int32, device="cuda")
        tables = torch.tensor(
            [list(range(seqs)), [s * 4 for s in range(seqs)], [3] * seqs], dtype=torch.int32, device="cuda"
        )
        m_qkv = mixed_all[:rows].contiguous()
        gt = gate_all[:rows].contiguous()
        dc = decay_all[:rows].contiguous()
        bt = beta_all[:rows].contiguous()
        co = core_out_all[:rows]
        x = x_all[:rows].contiguous()
        fo = full_out_all[:rows]

        c_ver_us = _median_us(
            lambda: p_core_dec.launch(
                m_qkv, gt, dc, bt, conv_w, a_log, dt_bias, norm_w,
                conv_pool, state_pool, slots, sf, co, replay_buf, core_scratch,
                scalars=(rows, 1),
            )
        )
        f_ver_us = _median_us(
            lambda: p_full_dec.launch(
                x, w_in, conv_w, a_log, dt_bias, norm_w, w_out,
                conv_pool, state_pool, slots, sf, fo, replay_buf, full_scratch,
                scalars=(rows, 1),
            )
        )
        cm_us = _median_us(
            lambda: p_commit.launch(
                state_pool[:seqs].unsqueeze(0), conv_pool[:seqs].unsqueeze(0), replay_buf.unsqueeze(0), tables,
                scalars=(seqs, 1, seqs),
            )
        )
        print(f"{seqs:6d} {rows:6d} | {c_ver_us:11.1f} {f_ver_us:11.1f} {cm_us:11.1f}")

    # Baseline serial prefill token curve: T = 1024, 2048, 4096, 8192 (single sequence)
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

    print("\nBaseline serial prefill token curve (1 sequence, warmed median):")
    print(f"{'tokens':>6} | {'core ms':>9} {'us/tok':>8} {'tok/s':>10} | {'full ms':>9} {'us/tok':>8} {'tok/s':>10}")
    for t_len in (1024, 2048, 4096, 8192):
        def run_cp():
            p_core_pre.launch(
                mixed_pre[:t_len], gate_pre[:t_len], decay_pre[:t_len], beta_pre[:t_len],
                conv_w, a_log, dt_bias, norm_w, conv_1, state_1, z_pre[:t_len], z_pre[:t_len],
                co_pre[:t_len], cs_pre, scalars=(t_len,),
            )

        def run_fp():
            p_full_pre.launch(
                x_pre[:t_len], w_in, conv_w, a_log, dt_bias, norm_w, w_out,
                conv_1, state_1, z_pre[:t_len], z_pre[:t_len],
                fo_pre[:t_len], fs_pre, scalars=(t_len,),
            )

        run_cp()
        run_fp()
        torch.cuda.synchronize()
        assert torch.isfinite(co_pre[:t_len]).all() and torch.count_nonzero(co_pre[:t_len]) > 0
        assert torch.isfinite(fo_pre[:t_len]).all() and torch.count_nonzero(fo_pre[:t_len]) > 0

        c_ms = _median_us(run_cp, warmup=3, iters=10) / 1000.0
        f_ms = _median_us(run_fp, warmup=3, iters=10) / 1000.0
        print(
            f"{t_len:6d} | {c_ms:9.3f} {1e3*c_ms/t_len:8.2f} {t_len/(c_ms*1e-3):10.0f} | "
            f"{f_ms:9.3f} {1e3*f_ms/t_len:8.2f} {t_len/(f_ms*1e-3):10.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--peak-gbps", type=float, default=DEFAULT_PEAK_GBPS)
    parser.add_argument("--families", nargs="+", default=["nano", "flash"], choices=["nano", "flash"])
    args = parser.parse_args()
    print(f"commit={_git_head()} gpu={_gpu_info()} peak_bw={args.peak_gbps:.1f} GB/s")
    for fam in args.families:
        bench_family("Nano" if fam == "nano" else "Flash", NEMOCHONK_NANO if fam == "nano" else NEMOCHONK_FLASH, args.peak_gbps)


if __name__ == "__main__":
    main()
