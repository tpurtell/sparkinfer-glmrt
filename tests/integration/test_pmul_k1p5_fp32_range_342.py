"""Targeted real Layer-001 dynamic-range overflow & near-underflow GPU witness
for Kimi EXLR8-v4 PMUL1x-F16 K1.5 (Review #919 [I2] / Duel #342).

Proves that ``fc2`` expert partials retain full IEEE FP32 range & precision
between FC2 and Reduce under the frozen ``pmul_contract.py`` contract:
1. Positive & negative overflow witness (``|partial| >= 65536`` in both signs)
   multiplied by fractional ``route_weights = 1/16`` -> finite weighted output
   matching independent pure-FP32 oracle (``allow_tf32=False``, zero Inf/NaN).
2. Near-underflow subnormal witness (``0 < |partial| < 6e-5``) scaled by large
   ``route_weights`` -> preserves FP32 mantissa without FP16 subnormal loss.
3. Flush-to-zero witness (``0 < |partial| < 2.98e-8`` strictly below FP16 min
   subnormal ``2^-24``) scaled by ``route_weights`` -> non-zero output matching
   independent FP32 oracle without FP16 flush-to-zero.
4. Strict ``BITWISE_EXACT`` ``spec == decode`` invariance across decode
   (``M in {1, 8, 64}``) and prefill (``M = 256``), plus ``cta_limit``
   invariance, on BOTH ``Role.RTX`` (``coordinator``, F32) and ``Role.SPARK``
   (``spark``, BF16).

Uses authenticated real Layer-001 Kimi K1.5 weights (SHA256 + per-unit XXH64)
with adjusted power-of-2 down scales (keeping ``intermediate`` and
``down.sv_block`` strictly inside valid finite FP16 range so the witness
isolates ``fc2`` partial precision).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from b12x.integration.cuteafd.pmul import compile_pmul_a16_aot
from b12x.integration.cuteafd.pmul_contract import (
    CTAS_PER_SM,
    EXPERTS,
    HIDDEN,
    K_BLOCKS,
    SITU_BETA,
    SITU_LINEAR_BETA,
    TOP_K,
    UNIT_BYTES,
    UNITS,
    Role,
    Schedule,
)
from b12x.integration.cuteafd.pmul_glue import compile_pmul_group_aot
from scripts.qualify_kimi_pmul_k1p5_sm121 import (
    DEFAULT_SNAPSHOT,
    LaneWorkspace,
    SafeFile,
    authenticate_layer001,
    cosine_sim,
    fp8_k32_decode,
    fp8_k32_encode,
    hadamard128_np,
    launch_pair,
    oracle_decode_k1p5_tiles,
    oracle_reconstruct_unit,
    rel_l2,
    xxhash64_py,
)

WITNESS_EXPERTS = (0, 256, 512, 895)
WITNESS_UNITS = {
    0: [0, 1, 2, 3],
    256: [0, 5, 12, 23],
    512: [1, 2, 3, 4],
    895: [0, 11, 22, 23],
}


def _snapshot_path() -> Path:
    return Path(os.environ.get("KIMI_K1P5_SNAPSHOT", DEFAULT_SNAPSHOT))


class ScaledRealLayerWitness:
    """Authenticated real Layer-001 K1.5 subset with controlled FP16-safe down-scale
    overrides and an independent pure-FP32 oracle that also reports exact raw
    pre-weight, pre-H128 ``fc2`` partial and ``intermediate`` range statistics."""

    def __init__(
        self,
        snapshot: Path,
        expert_units: dict[int, list[int]],
        *,
        down_suh_scale: float,
        down_sv_mode: str,
        down_sv_val: float,
        device: str = "cuda",
    ):
        self.device = device
        idx = SafeFile(snapshot / "experts/exlr8-layer-001.index.safetensors")
        k1p5_path = snapshot / "experts/exlr8-layer-001.k1p5.safetensors"
        index_arr = idx.array("k1p5.index")
        ck_arr = idx.array("k1p5.checksum")
        self.signs_in_np = idx.array("signs.in")
        self.signs_out_np = idx.array("signs.out")
        self.signs_in = torch.from_numpy(self.signs_in_np).to(device)
        self.signs_out = torch.from_numpy(self.signs_out_np).to(device)

        ch_arrays = {
            0: idx.array("k1p5.gate.svh"),
            1: idx.array("k1p5.up.svh"),
            2: idx.array("k1p5.down.suh"),
        }
        blk_arrays = {
            0: idx.array("k1p5.gate.su_block"),
            1: idx.array("k1p5.up.su_block"),
            2: idx.array("k1p5.down.sv_block"),
        }

        align = 256
        cursor = 0
        placements = []
        raw_blobs: list[tuple[int, bytes]] = []
        self.oracle_gate_up: dict[tuple[int, int, int], np.ndarray] = {}
        self.oracle_down_suh: dict[tuple[int, int], np.ndarray] = {}
        self.oracle_down_trellis_h0: dict[tuple[int, int], np.ndarray] = {}
        self.oracle_down_sv_blk: dict[int, np.ndarray] = {}
        self.oracle_down_full: dict[tuple[int, int], np.ndarray] = {}
        self.verified_units = 0

        sv_abs_max = 0.0
        sv_abs_min_nz = float("inf")

        with k1p5_path.open("rb") as f:
            for e, units in sorted(expert_units.items()):
                blk_offsets = {}
                for p in range(3):
                    raw_blk = blk_arrays[p][e].copy()
                    if p == 2:
                        raw_f32 = raw_blk.astype(np.float32)
                        signs = np.where(raw_f32 < 0.0, -1.0, 1.0).astype(np.float32)
                        if down_sv_mode == "scale":
                            scaled = raw_f32 * np.float32(down_sv_val)
                            adj_blk = np.clip(scaled, -32768.0, 32768.0).astype(np.float16)
                        elif down_sv_mode == "const_signed":
                            adj_blk = (signs * np.float32(down_sv_val)).astype(np.float16)
                        else:
                            raise ValueError(f"unknown down_sv_mode={down_sv_mode!r}")
                        if not np.isfinite(adj_blk).all():
                            raise RuntimeError(f"non-finite adjusted down.sv_block for e={e}")
                        nz = np.abs(adj_blk.astype(np.float32))
                        sv_abs_max = max(sv_abs_max, float(nz.max()))
                        if (nz > 0).any():
                            sv_abs_min_nz = min(sv_abs_min_nz, float(nz[nz > 0].min()))
                        self.oracle_down_sv_blk[e] = adj_blk.astype(np.float32)
                        blk_to_store = adj_blk
                    else:
                        blk_to_store = raw_blk
                    blk_bytes = blk_to_store.tobytes()
                    blk_offsets[p] = cursor
                    raw_blobs.append((cursor, blk_bytes))
                    cursor = ((cursor + len(blk_bytes) + align - 1) // align) * align

                for u in units:
                    for p, pname in enumerate(("gate", "up", "down")):
                        off, length = map(int, index_arr[e, p, u])
                        if length != UNIT_BYTES:
                            raise RuntimeError(f"unexpected unit length {length} != {UNIT_BYTES}")
                        f.seek(off)
                        payload = f.read(length)
                        raw_ch = ch_arrays[p][e, 128 * u : 128 * (u + 1)].copy()
                        raw_blk = blk_arrays[p][e]
                        got_ck = xxhash64_py(payload + raw_ch.tobytes() + raw_blk.tobytes())
                        want_ck = int(ck_arr[e, p, u])
                        if got_ck != want_ck:
                            raise RuntimeError(f"XXH64 mismatch e={e} p={pname} u={u}")
                        self.verified_units += 1

                        if p == 2:
                            adj_ch = (raw_ch.astype(np.float32) * np.float32(down_suh_scale)).astype(
                                np.float16
                            )
                            if not np.isfinite(adj_ch).all():
                                raise RuntimeError(f"non-finite adjusted down.suh for e={e} u={u}")
                            ch_to_store = adj_ch
                            blk_for_oracle = self.oracle_down_sv_blk[e].astype(np.float16)
                        else:
                            ch_to_store = raw_ch
                            blk_for_oracle = raw_blk

                        p_off = cursor
                        raw_blobs.append((p_off, payload))
                        cursor = ((cursor + len(payload) + align - 1) // align) * align

                        c_off = cursor
                        ch_bytes = ch_to_store.tobytes()
                        raw_blobs.append((c_off, ch_bytes))
                        cursor = ((cursor + len(ch_bytes) + align - 1) // align) * align

                        placements.append((e, u, p, p_off, c_off, blk_offsets[p]))
                        if p in (0, 1):
                            self.oracle_gate_up[(e, u, p)] = oracle_reconstruct_unit(
                                payload, pname, ch_to_store, blk_for_oracle, self.signs_in_np
                            )
                        else:
                            tiles = oracle_decode_k1p5_tiles(payload)
                            trellis = (
                                tiles.reshape(HIDDEN // 128, 8, 8, 16, 16)
                                .transpose(1, 3, 0, 2, 4)
                                .reshape(128, HIDDEN)
                            )
                            self.oracle_down_suh[(e, u)] = ch_to_store.astype(np.float32)
                            # H128 along input axis (axis 0) only -> maps act * suh directly
                            # into the exact pre-H128 fc2 partial space!
                            self.oracle_down_trellis_h0[(e, u)] = hadamard128_np(trellis, 0)
                            self.oracle_down_full[(e, u)] = oracle_reconstruct_unit(
                                payload, pname, ch_to_store, blk_for_oracle, self.signs_out_np
                            )

        self.arena = torch.empty(cursor, dtype=torch.uint8, device=device)
        arena_base = int(self.arena.data_ptr())
        for off, blob in raw_blobs:
            t_cpu = torch.frombuffer(bytearray(blob), dtype=torch.uint8)
            self.arena[off : off + len(blob)].copy_(t_cpu, non_blocking=False)

        ptrs = np.zeros((EXPERTS, UNITS, 3, 3), dtype=np.int64)
        for e, u, p, p_off, c_off, b_off in placements:
            ptrs[e, u, p, 0] = arena_base + p_off
            ptrs[e, u, p, 1] = arena_base + c_off
            ptrs[e, u, p, 2] = arena_base + b_off
        self.pointers = torch.from_numpy(ptrs).to(device)
        self.sv_abs_max = sv_abs_max
        self.sv_abs_min_nz = sv_abs_min_nz

        uc = np.zeros((EXPERTS,), dtype=np.int32)
        um = np.zeros((EXPERTS, UNITS), dtype=np.int32)
        for e, units in expert_units.items():
            s_units = sorted(units)
            uc[e] = len(s_units)
            for idx_u, u in enumerate(s_units):
                um[e, idx_u] = u
        self.unit_count = torch.from_numpy(uc).to(device)
        self.unit_map = torch.from_numpy(um).to(device)
        self.unit_limit = max((len(u) for u in expert_units.values()), default=1)
        self.expert_units = {e: sorted(u) for e, u in expert_units.items()}

    def oracle_forward_with_fc2_stats(
        self,
        wire_u8: np.ndarray,
        ids_i32: np.ndarray,
        weights_f32: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Independent pure-FP32 oracle (``allow_tf32=False``) returning both
        final output and exact pre-weight, pre-H128 ``fc2`` partial statistics."""
        x = torch.from_numpy(fp8_k32_decode(wire_u8)).to(dtype=torch.float32)
        rows = x.shape[0]
        out = torch.zeros((rows, HIDDEN), dtype=torch.float32)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

        fc2_min = float("inf")
        fc2_max = float("-inf")
        fc2_abs_max = 0.0
        fc2_abs_min_nz = float("inf")
        count_ge_65536 = 0
        count_le_neg65536 = 0
        count_subnormal_lt_6e5 = 0
        count_ftz_lt_2p98e8 = 0
        count_total = 0
        inter_abs_max = 0.0
        inter_sq_sum = 0.0
        inter_count = 0

        try:
            w_gu_cache: dict[tuple[int, int, int], torch.Tensor] = {}
            w_d_full_cache: dict[tuple[int, int], torch.Tensor] = {}
            w_d_pre_cache: dict[tuple[int, int], torch.Tensor] = {}
            suh_cache: dict[tuple[int, int], torch.Tensor] = {}
            sv_rep_cache: dict[int, torch.Tensor] = {}

            for (e, u, p), arr in self.oracle_gate_up.items():
                w_gu_cache[(e, u, p)] = torch.from_numpy(arr)
            for (e, u), arr in self.oracle_down_full.items():
                w_d_full_cache[(e, u)] = torch.from_numpy(arr)
            for (e, u), arr in self.oracle_down_trellis_h0.items():
                w_d_pre_cache[(e, u)] = torch.from_numpy(arr)
            for (e, u), arr in self.oracle_down_suh.items():
                suh_cache[(e, u)] = torch.from_numpy(arr)
            for e, arr in self.oracle_down_sv_blk.items():
                sv_rep_cache[e] = torch.from_numpy(np.repeat(arr, 128))

            # Precompute per-(row, expert) partials once across unique pairs for speed.
            unique_pairs = set()
            for r in range(rows):
                for k in range(TOP_K):
                    unique_pairs.add((r, int(ids_i32[r, k])))

            pair_out: dict[tuple[int, int], torch.Tensor] = {}
            for r, e in sorted(unique_pairs):
                xr = x[r : r + 1]
                units = self.expert_units.get(e, [])
                if not units:
                    pair_out[(r, e)] = torch.zeros((1, HIDDEN), dtype=torch.float32)
                    continue
                exp_sum_out = torch.zeros((1, HIDDEN), dtype=torch.float32)
                exp_sum_pre = torch.zeros((1, HIDDEN), dtype=torch.float32)
                for u in units:
                    g = xr @ w_gu_cache[(e, u, 0)]
                    up = xr @ w_gu_cache[(e, u, 1)]
                    sig = 1.0 / (1.0 + torch.exp(-g))
                    act = (
                        (SITU_BETA * torch.tanh(g / SITU_BETA) * sig)
                        * (SITU_LINEAR_BETA * torch.tanh(up / SITU_LINEAR_BETA))
                    )
                    act_suh = act * suh_cache[(e, u)][None, :]
                    inter_h = hadamard128_np(act_suh.numpy(), -1)
                    i_abs = np.abs(inter_h)
                    inter_abs_max = max(inter_abs_max, float(i_abs.max()))
                    inter_sq_sum += float(np.sum(inter_h.astype(np.float64) ** 2))
                    inter_count += int(inter_h.size)
                    exp_sum_pre += act_suh @ w_d_pre_cache[(e, u)]
                    exp_sum_out += act @ w_d_full_cache[(e, u)]
                # Exact pre-H128 fc2 partial written to fc2 scratch:
                fc2_pre = (exp_sum_pre * sv_rep_cache[e][None, :]).numpy().ravel()
                fc2_min = min(fc2_min, float(fc2_pre.min()))
                fc2_max = max(fc2_max, float(fc2_pre.max()))
                ab = np.abs(fc2_pre)
                fc2_abs_max = max(fc2_abs_max, float(ab.max()))
                if (ab > 0).any():
                    fc2_abs_min_nz = min(fc2_abs_min_nz, float(ab[ab > 0].min()))
                count_ge_65536 += int((fc2_pre >= 65536.0).sum())
                count_le_neg65536 += int((fc2_pre <= -65536.0).sum())
                count_subnormal_lt_6e5 += int(((ab > 0.0) & (ab < 6.0e-5)).sum())
                count_ftz_lt_2p98e8 += int(((ab > 0.0) & (ab < 2.9802322387695312e-8)).sum())
                count_total += int(fc2_pre.size)
                pair_out[(r, e)] = exp_sum_out

            for r in range(rows):
                acc = torch.zeros((1, HIDDEN), dtype=torch.float32)
                for k in range(TOP_K):
                    acc += float(weights_f32[r, k]) * pair_out[(r, int(ids_i32[r, k]))]
                out[r] = acc[0]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        stats = {
            "fc2_min": fc2_min,
            "fc2_max": fc2_max,
            "fc2_abs_max": fc2_abs_max,
            "fc2_abs_min_nz": fc2_abs_min_nz,
            "frac_ge_pos65536": count_ge_65536 / max(count_total, 1),
            "frac_le_neg65536": count_le_neg65536 / max(count_total, 1),
            "frac_subnormal_lt_6e5": count_subnormal_lt_6e5 / max(count_total, 1),
            "frac_ftz_lt_2p98e8": count_ftz_lt_2p98e8 / max(count_total, 1),
            "inter_abs_max": inter_abs_max,
            "inter_rms": float(np.sqrt(inter_sq_sum / max(inter_count, 1))),
            "sv_abs_max": self.sv_abs_max,
            "sv_abs_min_nz": self.sv_abs_min_nz,
        }
        return out.numpy(), stats


# Three real-L1 scenarios adjusting ONLY down.sv_block (exact FP16 powers of 2
# preserving authentic Layer-001 signs) while keeping gate/up/down.suh and FP16
# intermediate 100% unmodified at their authentic Layer-001 magnitudes!
SCENARIOS = {
    "overflow_pos_neg": {
        "down_suh_scale": 1.0,
        "down_sv_mode": "const_signed",
        "down_sv_val": 32768.0,
        "route_weight": 1.0 / 16.0,
        "description": "Real-L1 partials >= +65536 and <= -65536 (down.sv_block=+/-32768) with fractional route_weight=1/16",
    },
    "near_underflow_subnormal": {
        "down_suh_scale": 1.0,
        "down_sv_mode": "const_signed",
        "down_sv_val": 2.0 ** -22,
        "route_weight": float(2 ** 22),
        "description": "Real-L1 partials in (0, 6e-5) deep FP16 subnormal band (down.sv_block=+/-2^-22) scaled by route_weight=2^22",
    },
    "flush_to_zero": {
        "down_suh_scale": 2.0 ** -4,
        "down_sv_mode": "const_signed",
        "down_sv_val": 2.0 ** -24,
        "route_weight": float(2 ** 28),
        "description": "Real-L1 partials strictly below FP16 min subnormal (<2.98e-8, down.suh*2^-4, down.sv_block=+/-2^-24) scaled by route_weight=2^28",
    },
}


def run_range_witness_suite(
    snapshot: Path,
    *,
    scenarios: tuple[str, ...] = ("overflow_pos_neg", "near_underflow_subnormal", "flush_to_zero"),
    strict: bool = True,
) -> dict[str, object]:
    """Execute the real-L1 FP32 dynamic-range witness suite on GPU.

    When ``strict=True``, raises ``AssertionError`` on any oracle, finite, or
    bitwise-invariance failure. When ``strict=False`` (used for positive-control
    runs against the unfixed FP16 commit), records exact failure metrics cleanly.
    """
    auth = authenticate_layer001(snapshot)
    props = torch.cuda.get_device_properties(0)
    sm_count = int(props.multi_processor_count)
    l2_bytes = int(getattr(props, "L2_cache_size", 24 << 20))
    cta_limit = sm_count * CTAS_PER_SM

    progs = {
        (r, s): (compile_pmul_group_aot(r, s), compile_pmul_a16_aot(r, s))
        for r in (Role.RTX, Role.SPARK)
        for s in (Schedule.DECODE, Schedule.PREFILL)
    }

    rng = np.random.default_rng(2026120601)
    x_raw = rng.standard_normal((256, HIDDEN)).astype(np.float32) * 1.5
    wire256_np = fp8_k32_encode(x_raw)
    wire256 = torch.from_numpy(wire256_np).cuda()
    ids256_np = rng.choice(WITNESS_EXPERTS, size=(256, TOP_K)).astype(np.int32)
    ids256 = torch.from_numpy(ids256_np).cuda()

    report: dict[str, object] = {
        "gpu": {
            "name": props.name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "sm_count": sm_count,
            "l2_bytes": l2_bytes,
            "cta_limit": cta_limit,
        },
        "layer001_auth": auth,
        "scenarios": {},
    }

    for sc_name in scenarios:
        cfg = SCENARIOS[sc_name]
        witness = ScaledRealLayerWitness(
            snapshot,
            WITNESS_UNITS,
            down_suh_scale=cfg["down_suh_scale"],
            down_sv_mode=cfg["down_sv_mode"],
            down_sv_val=cfg["down_sv_val"],
        )
        w256_np = np.full((256, TOP_K), cfg["route_weight"], dtype=np.float32)
        w256 = torch.from_numpy(w256_np).cuda()

        # Oracle on first 16 rows (all 4 experts, 256 routes -> strong range statistics)
        oracle_16, stats = witness.oracle_forward_with_fc2_stats(
            wire256_np[:16], ids256_np[:16], w256_np[:16]
        )

        # Verify witness preconditions (independent of kernel under test!)
        assert np.isfinite(oracle_16).all() and np.linalg.norm(oracle_16) > 0.0, (
            f"{sc_name}: oracle output must be finite and nonzero"
        )
        assert stats["inter_abs_max"] < 16384.0, (
            f"{sc_name}: intermediate overflowed safe FP16 range ({stats['inter_abs_max']})"
        )
        if sc_name == "overflow_pos_neg":
            assert stats["fc2_max"] >= 65536.0 and stats["fc2_min"] <= -65536.0, (
                f"overflow witness failed to exceed +/-65536: min={stats['fc2_min']} max={stats['fc2_max']}"
            )
            assert stats["frac_ge_pos65536"] > 0.01 and stats["frac_le_neg65536"] > 0.01, (
                f"overflow witness has too few +/-65536 partials: {stats}"
            )
        elif sc_name == "near_underflow_subnormal":
            assert stats["fc2_abs_max"] < 6.0e-5 and stats["frac_subnormal_lt_6e5"] > 0.99, (
                f"near-underflow witness did not stay in (0, 6e-5): {stats}"
            )
            assert stats["inter_rms"] > 1e-3, (
                f"intermediate unexpectedly small: {stats}"
            )
        elif sc_name == "flush_to_zero":
            assert stats["fc2_abs_max"] < 2.9802322387695312e-8 and stats["frac_ftz_lt_2p98e8"] > 0.99, (
                f"flush-to-zero witness did not stay below 2.98e-8: {stats}"
            )
            assert stats["inter_rms"] > 1e-3, (
                f"intermediate unexpectedly small: {stats}"
            )

        sc_rec: dict[str, object] = {
            "description": cfg["description"],
            "verified_units": witness.verified_units,
            "oracle_fc2_stats": stats,
            "oracle_out_abs_max": float(np.abs(oracle_16).max()),
            "oracle_out_abs_mean": float(np.abs(oracle_16).mean()),
            "roles": {},
        }

        for role in (Role.RTX, Role.SPARK):
            view_dt = torch.int32 if role is Role.RTX else torch.int16
            ws_dec = LaneWorkspace(role, Schedule.DECODE, witness.unit_limit)
            ws_pre = LaneWorkspace(role, Schedule.PREFILL, witness.unit_limit)
            g_dec, a_dec = progs[(role, Schedule.DECODE)]
            g_pre, a_pre = progs[(role, Schedule.PREFILL)]

            # M=1 single-row reference across rows 0..63
            single_rows = []
            for r in range(64):
                o1 = launch_pair(
                    g_dec, a_dec, ws_dec,
                    wire256[r : r + 1], ids256[r : r + 1], w256[r : r + 1],
                    witness, 1, cta_limit, l2_bytes,
                )
                torch.cuda.synchronize()
                single_rows.append(o1[0].clone())
            ref_m1 = torch.stack(single_rows, dim=0)

            role_rec: dict[str, object] = {}
            all_passed = True

            # Evaluate M=1, M=8, M=64 (decode) and M=256 (prefill)
            for label, sched, m in (
                ("decode_m1", Schedule.DECODE, 1),
                ("decode_m8", Schedule.DECODE, 8),
                ("decode_m64", Schedule.DECODE, 64),
                ("prefill_m256", Schedule.PREFILL, 256),
            ):
                ws = ws_dec if sched is Schedule.DECODE else ws_pre
                gp, ap = progs[(role, sched)]
                out_t = launch_pair(
                    gp, ap, ws, wire256[:m], ids256[:m], w256[:m],
                    witness, m, cta_limit, l2_bytes,
                )
                torch.cuda.synchronize()
                got_m = out_t[:m]
                got_f32 = got_m.float().cpu().numpy()
                n_nonfinite = int((~np.isfinite(got_f32)).sum())
                n_inf = int(np.isinf(got_f32).sum())
                n_nan = int(np.isnan(got_f32).sum())
                got_abs_max = (
                    float(np.nanmax(np.abs(got_f32)))
                    if (got_f32.size and np.isfinite(got_f32).any())
                    else float("nan")
                )

                cmp_rows = min(m, 16)
                ref_cmp = oracle_16[:cmp_rows]
                got_cmp = got_f32[:cmp_rows]
                if n_nonfinite == 0:
                    rl2 = rel_l2(got_cmp, ref_cmp)
                    cos = cosine_sim(got_cmp, ref_cmp)
                    max_abs = float(np.max(np.abs(got_cmp - ref_cmp)))
                else:
                    rl2 = float("inf")
                    cos = float("nan")
                    max_abs = float("inf")

                bw_rows = min(m, 64)
                bitwise_eq = bool(
                    torch.equal(got_m[:bw_rows].view(view_dt), ref_m1[:bw_rows].view(view_dt))
                )

                tol = 5e-3 if role is Role.RTX else 1.2e-2
                ok = (
                    n_nonfinite == 0
                    and got_abs_max > 0.0
                    and rl2 < tol
                    and cos > 0.9999
                    and bitwise_eq
                )
                all_passed = all_passed and ok
                role_rec[label] = {
                    "M": m,
                    "schedule": sched.value,
                    "nonfinite_count": n_nonfinite,
                    "inf_count": n_inf,
                    "nan_count": n_nan,
                    "got_abs_max": got_abs_max if np.isfinite(got_abs_max) else "nan",
                    "rel_l2": rl2 if np.isfinite(rl2) else "inf",
                    "cosine": cos if np.isfinite(cos) else "nan",
                    "max_abs": max_abs if np.isfinite(max_abs) else "inf",
                    "bitwise_eq_m1": bitwise_eq,
                    "pass": ok,
                }
                if strict:
                    assert n_nonfinite == 0, (
                        f"{sc_name} {role.value} {label}: found {n_nonfinite} non-finite values "
                        f"(inf={n_inf}, nan={n_nan})"
                    )
                    assert got_abs_max > 0.0, f"{sc_name} {role.value} {label}: output flushed to zero!"
                    assert rl2 < tol and cos > 0.9999, (
                        f"{sc_name} {role.value} {label}: oracle mismatch rel_l2={rl2:.6e} cos={cos:.8f}"
                    )
                    assert bitwise_eq, f"{sc_name} {role.value} {label}: bitwise mismatch vs M=1"

            # CTA-limit invariance on prefill M=256 (proves static/interleaved fc2_ws determinism)
            out_cta48 = launch_pair(
                g_pre, a_pre, ws_pre, wire256, ids256, w256,
                witness, 256, 48, l2_bytes,
            )
            torch.cuda.synchronize()
            out_cta192 = launch_pair(
                g_pre, a_pre, ws_pre, wire256, ids256, w256,
                witness, 256, 192, l2_bytes,
            )
            torch.cuda.synchronize()
            cta_bw = bool(
                torch.equal(out_cta48[:256].view(view_dt), out_cta192[:256].view(view_dt))
            )
            role_rec["prefill_m256_cta48_vs_cta192_bitwise"] = cta_bw
            role_rec["all_passed"] = all_passed and cta_bw
            if strict:
                assert cta_bw, f"{sc_name} {role.value}: prefill M=256 cta_limit=48 vs 192 bitwise mismatch"

            sc_rec["roles"][role.value] = role_rec
            del ws_dec, ws_pre

        report["scenarios"][sc_name] = sc_rec
        del witness
        torch.cuda.empty_cache()

    return report


@pytest.mark.parametrize("scenario", tuple(SCENARIOS.keys()))
def test_pmul_k1p5_fp32_dynamic_range_real_l1(scenario: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA SM12x GPU required for Kimi PMUL1x K1.5 FP32 dynamic-range witness")
    major, minor = torch.cuda.get_device_capability(0)
    if major != 12 or minor not in (0, 1):
        pytest.skip(f"SM120/SM121 GPU required, found sm_{major}{minor}")
    snap = _snapshot_path()
    if not (snap / "experts/exlr8-layer-001.index.safetensors").is_file():
        pytest.skip(f"real Layer-001 Kimi K1.5 snapshot not mounted at {snap}")
    res = run_range_witness_suite(snap, scenarios=(scenario,), strict=True)
    for role_name, rdata in res["scenarios"][scenario]["roles"].items():
        assert rdata["all_passed"], f"{scenario} {role_name} failed: {rdata}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=_snapshot_path())
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument(
        "--positive-control",
        action="store_true",
        help="Do not raise on kernel failure; report exact failure metrics for unfixed FP16 baseline.",
    )
    args = parser.parse_args()
    res = run_range_witness_suite(args.snapshot, strict=not args.positive_control)
    text = json.dumps(res, indent=2)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
