"""Targeted real Layer-001 dynamic-range, negative-sigmoid-tail, and cta_limit=1
GPU witness for Kimi EXLR8-v4 PMUL1x-F16 K1.5 (Review #919 [I2] & Review #943 R2).

Proves under the frozen ``pmul_contract.py`` contract:
1. Positive & negative overflow witness (``|partial| >= 65536`` in both signs)
   multiplied by fractional ``route_weights = 1/16`` -> finite weighted output
   matching independent pure-FP32 oracle (``allow_tf32=False``, zero Inf/NaN).
2. Near-underflow subnormal witness (``0 < |partial| < 6e-5``) scaled by large
   ``route_weights`` -> preserves FP32 mantissa without FP16 subnormal loss.
3. Flush-to-zero witness (``0 < |partial| < 2.98e-8`` strictly below FP16 min
   subnormal ``2^-24``) scaled by ``route_weights`` -> non-zero output matching
   independent FP32 oracle without FP16 flush-to-zero.
4. Negative sigmoid tail witnesses (``gate ~ -20`` with saturated ``up``, where
   FP32 ``0.5 * tanh(gate/2) + 0.5 == 0.0`` identically, yet ``sigmoid(gate) ~
   2.06e-9`` and ``|situ4_25| ~ 2.06e-7``): both scaled (tight FP32 oracle) and
   unscaled raw FP16 subnormal survival (``down.suh = +/-1.0``).
5. Strict ``BITWISE_EXACT`` ``spec == decode`` invariance across decode
   (``M in {1, 8, 64}``) and prefill (``M = 256``), plus ``cta_limit``
   invariance and explicit ``cta_limit = 1`` CUDA-graph ``gridDimX == 1``
   verification, on BOTH ``Role.RTX`` (``coordinator``, F32) and ``Role.SPARK``
   (``spark``, BF16).

Uses authenticated real Layer-001 Kimi K1.5 weights (SHA256 + per-unit XXH64)
with controlled FP16-safe scale overrides so each witness isolates the exact
numerical or launch-grid invariant.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from cuda.bindings import driver as cuda
import numpy as np
import pytest
import torch

from b12x.integration.cuteafd.pmul import compile_pmul_a16_aot
from b12x.integration.cuteafd.pmul_contract import (
    CTAS_PER_SM,
    EXPERTS,
    HIDDEN,
    INPUT_ROW_BYTES,
    K_BLOCKS,
    SITU_BETA,
    SITU_LINEAR_BETA,
    TOP_K,
    UNIT_BYTES,
    UNITS,
    Role,
    Schedule,
    output_row_bytes,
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
        down_suh_mode: str = "scale",
        gate_target_x0: np.ndarray | None = None,
        gate_target_val: float | None = None,
        up_target_val: float | None = None,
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
                            if down_suh_mode == "scale":
                                adj_ch = (raw_ch.astype(np.float32) * np.float32(down_suh_scale)).astype(
                                    np.float16
                                )
                            elif down_suh_mode == "const_signed":
                                ch_signs = np.where(raw_ch.astype(np.float32) < 0.0, -1.0, 1.0).astype(
                                    np.float32
                                )
                                adj_ch = (ch_signs * np.float32(down_suh_scale)).astype(np.float16)
                            else:
                                raise ValueError(f"unknown down_suh_mode={down_suh_mode!r}")
                            if not np.isfinite(adj_ch).all():
                                raise RuntimeError(f"non-finite adjusted down.suh for e={e} u={u}")
                            ch_to_store = adj_ch
                            blk_for_oracle = self.oracle_down_sv_blk[e].astype(np.float16)
                        elif p == 0 and gate_target_x0 is not None and gate_target_val is not None:
                            w_nosvh = oracle_reconstruct_unit(
                                payload, pname, np.ones(128, dtype=np.float16), raw_blk, self.signs_in_np
                            )
                            proj_raw = (gate_target_x0 @ w_nosvh)[0]
                            thresh = max(0.25, 0.5 * float(np.median(np.abs(proj_raw))))
                            active = np.abs(proj_raw) >= thresh
                            safe_proj = np.where(active, proj_raw, 1.0)
                            adj_ch = np.where(
                                active, np.float32(gate_target_val) / safe_proj, 0.0
                            ).astype(np.float16)
                            if not np.isfinite(adj_ch).all() or int((adj_ch != 0).sum()) < 64:
                                raise RuntimeError(
                                    f"invalid gate tail calibration for e={e} u={u}: active={int((adj_ch != 0).sum())}"
                                )
                            ch_to_store = adj_ch
                            blk_for_oracle = raw_blk
                        elif p == 1 and gate_target_x0 is not None and up_target_val is not None:
                            w_nosvh = oracle_reconstruct_unit(
                                payload, pname, np.ones(128, dtype=np.float16), raw_blk, self.signs_in_np
                            )
                            proj_raw = (gate_target_x0 @ w_nosvh)[0]
                            thresh = max(0.25, 0.5 * float(np.median(np.abs(proj_raw))))
                            active = np.abs(proj_raw) >= thresh
                            safe_proj = np.where(active, proj_raw, 1.0)
                            alt_sign = np.where((np.arange(128) & 1) == 0, 1.0, -1.0).astype(np.float32)
                            adj_ch = np.where(
                                active, (alt_sign * np.float32(up_target_val)) / safe_proj, 0.0
                            ).astype(np.float16)
                            if not np.isfinite(adj_ch).all() or int((adj_ch != 0).sum()) < 64:
                                raise RuntimeError(
                                    f"invalid up tail calibration for e={e} u={u}: active={int((adj_ch != 0).sum())}"
                                )
                            ch_to_store = adj_ch
                            blk_for_oracle = raw_blk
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
        gate_active_min = float("inf")
        gate_active_max = float("-inf")
        gate_active_count = 0
        tanh_identity_nonzero = 0
        situ_active_abs_chunks: list[np.ndarray] = []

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
                    sig = torch.where(
                        g >= 0.0,
                        1.0 / (1.0 + torch.exp(-g)),
                        torch.exp(g) / (1.0 + torch.exp(g)),
                    )
                    act = (
                        (SITU_BETA * torch.tanh(g / SITU_BETA) * sig)
                        * (SITU_LINEAR_BETA * torch.tanh(up / SITU_LINEAR_BETA))
                    )
                    g_np = g.numpy().ravel()
                    act_np = act.numpy().ravel()
                    nz_g = g_np != 0.0
                    if nz_g.any():
                        ga = g_np[nz_g]
                        gate_active_min = min(gate_active_min, float(ga.min()))
                        gate_active_max = max(gate_active_max, float(ga.max()))
                        gate_active_count += int(ga.size)
                        tanh_sig = (
                            np.float32(0.5) * np.tanh(ga.astype(np.float32) * np.float32(0.5))
                            + np.float32(0.5)
                        )
                        tanh_identity_nonzero += int((tanh_sig != 0.0).sum())
                        situ_active_abs_chunks.append(np.abs(act_np[nz_g]))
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

        situ_active_abs_median = (
            float(np.median(np.concatenate(situ_active_abs_chunks)))
            if situ_active_abs_chunks
            else 0.0
        )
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
            "gate_active_min": gate_active_min,
            "gate_active_max": gate_active_max,
            "gate_active_count": gate_active_count,
            "tanh_identity_nonzero_count": tanh_identity_nonzero,
            "situ_active_abs_median": situ_active_abs_median,
        }
        return out.numpy(), stats


# Real-L1 scenarios isolating FP32 fc2 partials and exp-based negative sigmoid tail.
SCENARIOS = {
    "overflow_pos_neg": {
        "down_suh_mode": "scale",
        "down_suh_scale": 1.0,
        "down_sv_mode": "const_signed",
        "down_sv_val": 32768.0,
        "route_weight": 1.0 / 16.0,
        "description": "Real-L1 partials >= +65536 and <= -65536 (down.sv_block=+/-32768) with fractional route_weight=1/16",
    },
    "near_underflow_subnormal": {
        "down_suh_mode": "scale",
        "down_suh_scale": 1.0,
        "down_sv_mode": "const_signed",
        "down_sv_val": 2.0 ** -22,
        "route_weight": float(2 ** 22),
        "description": "Real-L1 partials in (0, 6e-5) deep FP16 subnormal band (down.sv_block=+/-2^-22) scaled by route_weight=2^22",
    },
    "flush_to_zero": {
        "down_suh_mode": "scale",
        "down_suh_scale": 2.0 ** -4,
        "down_sv_mode": "const_signed",
        "down_sv_val": 2.0 ** -24,
        "route_weight": float(2 ** 28),
        "description": "Real-L1 partials strictly below FP16 min subnormal (<2.98e-8, down.suh*2^-4, down.sv_block=+/-2^-24) scaled by route_weight=2^28",
    },
    "negative_sigmoid_tail": {
        "down_suh_mode": "const_signed",
        "down_suh_scale": 2048.0,
        "down_sv_mode": "const_signed",
        "down_sv_val": 1.0,
        "route_weight": 1.0,
        "gate_target_val": -20.25,
        "up_target_val": 200.0,
        # At gate=-20.25, d(ln(sigmoid(g)))/dg ~ 1 amplifies the ~3.5e-4 FP16-activation
        # FC1 GEMM rounding error by |gate|~20x (~7e-3..1.5e-2); broken tanh returns 0.0 (rel_l2=1.0).
        "tol_rtx": 2.0e-2,
        "tol_spark": 2.5e-2,
        "tol_cos": 0.9995,
        "description": "Real-L1 gate=-20.25 negative sigmoid tail (sigmoid~1.61e-9, |situ|~1.61e-7; FP32 tanh(g/2)==-1) with scaled normal FP16 intermediate",
    },
    "negative_sigmoid_tail_raw_fp16": {
        "down_suh_mode": "const_signed",
        "down_suh_scale": 1.0,
        "down_sv_mode": "const_signed",
        "down_sv_val": 1.0,
        "route_weight": 1.0,
        "gate_target_val": -20.25,
        "up_target_val": 200.0,
        "tol_rtx": 0.25,
        "tol_spark": 0.25,
        "tol_cos": 0.96,
        "description": "Real-L1 gate=-20.25 negative sigmoid tail with ZERO downstream scaling (down.suh=+/-1.0), proving |situ|~1.61e-7 survives raw FP16 conversion",
    },
}


def run_range_witness_suite(
    snapshot: Path,
    *,
    scenarios: tuple[str, ...] = tuple(SCENARIOS.keys()),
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
        gate_target_val = cfg.get("gate_target_val")
        up_target_val = cfg.get("up_target_val")
        if gate_target_val is not None:
            wire_sc_np = np.repeat(wire256_np[0:1], 256, axis=0)
            wire_sc = torch.from_numpy(wire_sc_np).cuda()
            x0_dec = fp8_k32_decode(wire256_np[0:1])
        else:
            wire_sc_np = wire256_np
            wire_sc = wire256
            x0_dec = None

        witness = ScaledRealLayerWitness(
            snapshot,
            WITNESS_UNITS,
            down_suh_mode=cfg["down_suh_mode"],
            down_suh_scale=cfg["down_suh_scale"],
            down_sv_mode=cfg["down_sv_mode"],
            down_sv_val=cfg["down_sv_val"],
            gate_target_x0=x0_dec,
            gate_target_val=gate_target_val,
            up_target_val=up_target_val,
        )
        w256_np = np.full((256, TOP_K), cfg["route_weight"], dtype=np.float32)
        w256 = torch.from_numpy(w256_np).cuda()

        # Oracle on first 16 rows (all 4 experts, 256 routes -> strong range statistics)
        oracle_16, stats = witness.oracle_forward_with_fc2_stats(
            wire_sc_np[:16], ids256_np[:16], w256_np[:16]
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
        elif sc_name in ("negative_sigmoid_tail", "negative_sigmoid_tail_raw_fp16"):
            assert stats["gate_active_max"] <= -20.05 and stats["gate_active_min"] >= -22.0, (
                f"{sc_name}: active gates outside [-22, -20.05]: {stats}"
            )
            assert stats["tanh_identity_nonzero_count"] == 0, (
                f"{sc_name}: tanh(gate/2) did not round to -1 on all active channels: {stats}"
            )
            assert stats["situ_active_abs_median"] >= 1.4e-7, (
                f"{sc_name}: raw |situ4_25| unexpectedly small: {stats}"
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
                    wire_sc[r : r + 1], ids256[r : r + 1], w256[r : r + 1],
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
                    gp, ap, ws, wire_sc[:m], ids256[:m], w256[:m],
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
                if n_nonfinite == 0 and got_abs_max > 0.0:
                    rl2 = rel_l2(got_cmp, ref_cmp)
                    cos = cosine_sim(got_cmp, ref_cmp)
                    max_abs = float(np.max(np.abs(got_cmp - ref_cmp)))
                else:
                    rl2 = float("inf") if n_nonfinite > 0 else 1.0
                    cos = float("nan")
                    max_abs = float("inf") if n_nonfinite > 0 else float(np.max(np.abs(ref_cmp)))

                bw_rows = min(m, 64)
                bitwise_eq = bool(
                    torch.equal(got_m[:bw_rows].view(view_dt), ref_m1[:bw_rows].view(view_dt))
                )

                tol = float(cfg.get("tol_rtx", 5e-3)) if role is Role.RTX else float(cfg.get("tol_spark", 1.2e-2))
                tol_cos = float(cfg.get("tol_cos", 0.9999))
                ok = (
                    n_nonfinite == 0
                    and got_abs_max > 0.0
                    and rl2 < tol
                    and cos > tol_cos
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
                    assert rl2 < tol and cos > tol_cos, (
                        f"{sc_name} {role.value} {label}: oracle mismatch rel_l2={rl2:.6e} cos={cos:.8f}"
                    )
                    assert bitwise_eq, f"{sc_name} {role.value} {label}: bitwise mismatch vs M=1"

            # CTA-limit invariance on prefill M=256 (proves static/interleaved fc2_ws determinism)
            out_cta48 = launch_pair(
                g_pre, a_pre, ws_pre, wire_sc, ids256, w256,
                witness, 256, 48, l2_bytes,
            )
            torch.cuda.synchronize()
            out_cta192 = launch_pair(
                g_pre, a_pre, ws_pre, wire_sc, ids256, w256,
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


def _capture_kernel_grids(launch_fn) -> list[tuple[int, int, int]]:
    """Capture ``launch_fn(raw_stream)`` on a dedicated stream and return
    ``(gridDimX, gridDimY, gridDimZ)`` of every launched CUDA kernel node via
    the CUDA driver graph API."""
    cap_stream = torch.cuda.Stream()
    raw_stream = cuda.CUstream(int(cap_stream.cuda_stream))
    torch.cuda.synchronize()

    err, = cuda.cuStreamBeginCapture(
        raw_stream, cuda.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
    )
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuStreamBeginCapture failed: {err}")
    try:
        launch_fn(raw_stream)
    finally:
        err_end, graph = cuda.cuStreamEndCapture(raw_stream)
    if err_end != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuStreamEndCapture failed: {err_end}")

    grids: list[tuple[int, int, int]] = []
    try:
        err, _, num_nodes = cuda.cuGraphGetNodes(graph, 0)
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuGraphGetNodes(count) failed: {err}")
        err, nodes, num_nodes = cuda.cuGraphGetNodes(graph, num_nodes)
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuGraphGetNodes(list) failed: {err}")
        for node in nodes[:num_nodes]:
            err, ntype = cuda.cuGraphNodeGetType(node)
            if err != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuGraphNodeGetType failed: {err}")
            if ntype == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
                err, params = cuda.cuGraphKernelNodeGetParams(node)
                if err != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cuGraphKernelNodeGetParams failed: {err}")
                grids.append((int(params.gridDimX), int(params.gridDimY), int(params.gridDimZ)))
    finally:
        cuda.cuGraphDestroy(graph)
    return grids


def _capture_group_kernel_grids(
    g_prog,
    ws: LaneWorkspace,
    ids: torch.Tensor,
    x_or_rows: torch.Tensor,
    subset,
    rows: int,
    cta_limit: int,
) -> list[tuple[int, int, int]]:
    """Capture ``g_prog`` on a dedicated stream and return kernel node grids."""
    return _capture_kernel_grids(
        lambda raw_stream: g_prog.launch(
            ids,
            x_or_rows,
            subset.signs_in,
            ws.group_expert,
            ws.route_slots,
            ws.group_count,
            ws.activation,
            scalars=(int(rows), int(cta_limit)),
            stream=raw_stream,
        )
    )


def _capture_a16_kernel_grids(
    a_prog,
    ws: LaneWorkspace,
    weights: torch.Tensor,
    subset,
    rows: int,
    cta_limit: int,
    l2_bytes: int,
    *,
    out_or_rows: torch.Tensor | None = None,
) -> list[tuple[int, int, int]]:
    """Capture ``a_prog`` on a dedicated stream and return kernel node grids."""
    out = ws.output if out_or_rows is None else out_or_rows
    return _capture_kernel_grids(
        lambda raw_stream: a_prog.launch(
            ws.activation,
            subset.pointers,
            ws.group_expert,
            ws.route_slots,
            ws.group_count,
            subset.unit_count,
            subset.unit_map,
            weights,
            ws.intermediate,
            ws.fc2,
            subset.signs_out,
            out,
            scalars=(int(rows), int(cta_limit), int(subset.unit_limit), int(l2_bytes)),
            stream=raw_stream,
        )
    )


def run_cta_limit_1_witness(snapshot: Path, *, strict: bool = True) -> dict[str, object]:
    """Prove ``cta_limit=1`` caps EVERY ``group`` (``_PmulGroup`` +
    ``_PmulGroupSegments``) AND ``a16`` kernel grid to ``gridDimX == 1``, runs
    single-CTA pack + ingress with bit-identical grouping/activations, and
    matches full ``cta_limit`` bitwise on real Layer-001 weights."""
    auth = authenticate_layer001(snapshot)
    props = torch.cuda.get_device_properties(0)
    sm_count = int(props.multi_processor_count)
    l2_bytes = int(getattr(props, "L2_cache_size", 24 << 20))
    full_cta_limit = sm_count * CTAS_PER_SM

    witness = ScaledRealLayerWitness(
        snapshot,
        WITNESS_UNITS,
        down_suh_mode="scale",
        down_suh_scale=1.0,
        down_sv_mode="scale",
        down_sv_val=1.0,
    )
    rng = np.random.default_rng(2026120602)
    wire256_np = fp8_k32_encode(rng.standard_normal((256, HIDDEN)).astype(np.float32))
    wire256 = torch.from_numpy(wire256_np).cuda()
    ids256_np = rng.choice(WITNESS_EXPERTS, size=(256, TOP_K)).astype(np.int32)
    ids256 = torch.from_numpy(ids256_np).cuda()
    w256 = torch.full((256, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device="cuda")

    report: dict[str, object] = {
        "layer001_auth": auth,
        "full_cta_limit": full_cta_limit,
        "cases": {},
    }
    cases = (
        (Schedule.DECODE, 1),
        (Schedule.DECODE, 64),
        (Schedule.PREFILL, 256),
        (Schedule.SEGMENTS, 1),
        (Schedule.SEGMENTS, 73),
    )
    for role in (Role.RTX, Role.SPARK):
        view_dt = torch.int32 if role is Role.RTX else torch.int16
        out_dt = torch.float32 if role is Role.RTX else torch.bfloat16
        for sched, m in cases:
            g_prog = compile_pmul_group_aot(role, sched)
            a_prog = compile_pmul_a16_aot(role, sched)
            ws = LaneWorkspace(role, sched, witness.unit_limit)

            in_pool = None
            out_pool = None
            out_arg = None
            if sched is Schedule.SEGMENTS:
                in_pool = torch.full((m * 2, INPUT_ROW_BYTES), 0xFF, dtype=torch.uint8, device="cuda")
                out_pool = torch.zeros((m * 2, HIDDEN), dtype=out_dt, device="cuda")
                in_ptrs = []
                out_ptrs = []
                for i in range(m):
                    slot = 2 * i + 1
                    in_pool[slot].copy_(wire256[i])
                    in_ptrs.append(int(in_pool.data_ptr()) + slot * INPUT_ROW_BYTES)
                    out_ptrs.append(int(out_pool.data_ptr()) + slot * output_row_bytes(role))
                x_arg = torch.tensor(in_ptrs, dtype=torch.int64, device="cuda")
                out_arg = torch.tensor(out_ptrs, dtype=torch.int64, device="cuda")
            else:
                x_arg = wire256[:m]

            def _read_out() -> torch.Tensor:
                if sched is Schedule.SEGMENTS:
                    assert out_pool is not None
                    return torch.stack([out_pool[2 * i + 1] for i in range(m)], dim=0).clone()
                return ws.output[:m].clone()

            # Warmup + full cta_limit reference (capture grouping, activation, and output).
            launch_pair(
                g_prog, a_prog, ws, x_arg, ids256[:m], w256[:m],
                witness, m, full_cta_limit, l2_bytes, out_or_rows=out_arg,
            )
            torch.cuda.synchronize()
            out_full = _read_out()
            gc_full = int(ws.group_count.item())
            ge_full = ws.group_expert[:gc_full].clone()
            rs_full = ws.route_slots[:gc_full].clone()
            act_full = ws.activation[:m].clone()

            # Inspect actual CUDA driver kernel grid dimensions for cta_limit=1 on
            # BOTH group and a16 (individually and as a captured end-to-end pair).
            group_grids_cta1 = _capture_group_kernel_grids(
                g_prog, ws, ids256[:m], x_arg, witness, m, 1
            )
            a16_grids_cta1 = _capture_a16_kernel_grids(
                a_prog, ws, w256[:m], witness, m, 1, l2_bytes, out_or_rows=out_arg
            )
            pair_grids_cta1 = _capture_kernel_grids(
                lambda raw_stream: launch_pair(
                    g_prog, a_prog, ws, x_arg, ids256[:m], w256[:m],
                    witness, m, 1, l2_bytes, out_or_rows=out_arg, stream=raw_stream,
                )
            )

            # Poison workspace and output before cta_limit=1 run so stale full-grid
            # activation/group buffers cannot mask a skipped ingress or pack phase.
            ws.group_count.fill_(-999)
            ws.group_expert.fill_(-999)
            ws.route_slots.fill_(-999)
            ws.activation.zero_()
            ws.intermediate.zero_()
            ws.fc2.zero_()
            if sched is Schedule.SEGMENTS:
                assert out_pool is not None
                out_pool.zero_()
            else:
                ws.output.zero_()

            # Execute end-to-end with cta_limit=1 and compare bitwise vs full_cta_limit.
            launch_pair(
                g_prog, a_prog, ws, x_arg, ids256[:m], w256[:m],
                witness, m, 1, l2_bytes, out_or_rows=out_arg,
            )
            torch.cuda.synchronize()
            out_cta1 = _read_out()

            gc_cta1 = int(ws.group_count.item())
            group_bw = (
                gc_cta1 == gc_full
                and gc_full > 0
                and bool(torch.equal(ws.group_expert[:gc_full], ge_full))
                and bool(torch.equal(ws.route_slots[:gc_full], rs_full))
            )
            act_bw = bool(torch.equal(ws.activation[:m].view(torch.int16), act_full.view(torch.int16)))
            seg_even_untouched = True
            if sched is Schedule.SEGMENTS:
                assert out_pool is not None
                even_rows = torch.stack([out_pool[2 * i] for i in range(m)], dim=0)
                seg_even_untouched = bool((even_rows == 0).all().item())

            group_grid_1 = len(group_grids_cta1) == 1 and group_grids_cta1[0] == (1, 1, 1)
            a16_grid_1 = len(a16_grids_cta1) >= 3 and all(g == (1, 1, 1) for g in a16_grids_cta1)
            pair_grid_1 = (
                len(pair_grids_cta1) == len(group_grids_cta1) + len(a16_grids_cta1)
                and all(g == (1, 1, 1) for g in pair_grids_cta1)
            )
            max_group_grid_x = max((g[0] for g in group_grids_cta1), default=0)
            max_a16_grid_x = max((g[0] for g in a16_grids_cta1), default=0)
            max_grid_x = max((g[0] for g in pair_grids_cta1), default=0)
            finite_nz = bool(torch.isfinite(out_cta1).all() and out_cta1.abs().max().item() > 0.0)
            bw_eq = bool(torch.equal(out_cta1.view(view_dt), out_full.view(view_dt)))
            ok = (
                group_grid_1
                and a16_grid_1
                and pair_grid_1
                and group_bw
                and act_bw
                and seg_even_untouched
                and finite_nz
                and bw_eq
            )

            key = f"{role.value}_{sched.value}_m{m}"
            report["cases"][key] = {
                "group_grids_cta_limit_1": group_grids_cta1,
                "a16_grids_cta_limit_1": a16_grids_cta1,
                "pair_grids_cta_limit_1": pair_grids_cta1,
                "max_group_grid_x": max_group_grid_x,
                "max_a16_grid_x": max_a16_grid_x,
                "max_grid_x": max_grid_x,
                "group_all_grid_1": group_grid_1,
                "a16_all_grid_1": a16_grid_1,
                "all_grid_1": pair_grid_1,
                "group_bitwise_eq": group_bw,
                "activation_bitwise_eq": act_bw,
                "segments_even_untouched": seg_even_untouched,
                "finite_nonzero": finite_nz,
                "bitwise_eq_full_cta_limit": bw_eq,
                "pass": ok,
            }
            if strict:
                assert group_grid_1, f"{key}: group cta_limit=1 expected [(1, 1, 1)], got {group_grids_cta1}"
                assert a16_grid_1, f"{key}: a16 cta_limit=1 launched grid > 1 or <3 nodes: {a16_grids_cta1}"
                assert pair_grid_1, f"{key}: pair cta_limit=1 launched grid > 1: {pair_grids_cta1}"
                assert group_bw, f"{key}: cta_limit=1 grouping output mismatch vs cta_limit={full_cta_limit}"
                assert act_bw, f"{key}: cta_limit=1 ingress activation mismatch vs cta_limit={full_cta_limit}"
                assert seg_even_untouched, f"{key}: segments clobbered untouched even slots"
                assert finite_nz, f"{key}: cta_limit=1 output non-finite or zero"
                assert bw_eq, f"{key}: cta_limit=1 bitwise mismatch vs cta_limit={full_cta_limit}"
            del ws, in_pool, out_pool
            torch.cuda.empty_cache()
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


def test_pmul_k1p5_cta_limit_1_grid_and_bitwise_real_l1() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA SM12x GPU required for Kimi PMUL1x K1.5 cta_limit=1 witness")
    major, minor = torch.cuda.get_device_capability(0)
    if major != 12 or minor not in (0, 1):
        pytest.skip(f"SM120/SM121 GPU required, found sm_{major}{minor}")
    snap = _snapshot_path()
    if not (snap / "experts/exlr8-layer-001.index.safetensors").is_file():
        pytest.skip(f"real Layer-001 Kimi K1.5 snapshot not mounted at {snap}")
    res = run_cta_limit_1_witness(snap, strict=True)
    for key, cdata in res["cases"].items():
        assert cdata["pass"], f"cta_limit=1 {key} failed: {cdata}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=_snapshot_path())
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(SCENARIOS.keys()),
        choices=list(SCENARIOS.keys()),
    )
    parser.add_argument("--skip-cta-limit-1", action="store_true")
    parser.add_argument("--only-cta-limit-1", action="store_true")
    parser.add_argument(
        "--positive-control",
        action="store_true",
        help="Do not raise on kernel failure; report exact failure metrics for unfixed baseline.",
    )
    args = parser.parse_args()
    if args.only_cta_limit_1:
        res: dict[str, object] = {
            "cta_limit_1": run_cta_limit_1_witness(
                args.snapshot, strict=not args.positive_control
            )
        }
    else:
        res = run_range_witness_suite(
            args.snapshot, scenarios=tuple(args.scenarios), strict=not args.positive_control
        )
        if not args.skip_cta_limit_1:
            res["cta_limit_1"] = run_cta_limit_1_witness(
                args.snapshot, strict=not args.positive_control
            )
    text = json.dumps(res, indent=2)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
