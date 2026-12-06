#!/usr/bin/env python3
"""End-to-end SM121 (and SM120) GPU qualification, independent FP32 oracle,
strict bitwise spec==decode, >4 GiB 64-bit addressing, frozen CUDA graph,
compute-sanitizer, and warmed row-curve harness for Kimi EXLR8-v4 PMUL1x-F16 K1.5.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np
import torch

from b12x._lib.runtime_control import KernelResolutionFrozenError, kernel_resolution_guard
from b12x.integration.cuteafd.pmul import compile_pmul_a16_aot
from b12x.integration.cuteafd.pmul_contract import (
    CTAS_PER_SM,
    EXPERTS,
    HIDDEN,
    INPUT_ROW_BYTES,
    INTERMEDIATE,
    K_BLOCKS,
    PMUL_MUL_A,
    PMUL_MUL_B,
    PMUL_SCALE,
    PMUL_SCALE_F16_BITS,
    PMUL_TABLE_SHA256,
    SITU_BETA,
    SITU_LINEAR_BETA,
    TILE_BYTES,
    TOP_K,
    UNIT_BYTES,
    UNITS,
    Role,
    Schedule,
    decode_chunks,
    geometry as contract_geometry,
    output_row_bytes,
    scratch_bytes,
)
from b12x.integration.cuteafd.pmul_glue import compile_pmul_group_aot

DEFAULT_SNAPSHOT = (
    "/mnt/sparknest/hf-home/hub/models--kindlingai--Kimi-K3.1-Pro-exlr8-k1p5/"
    "snapshots/84b2e312cd722750104c1730ec89d468ef56760b"
)


def _require(cond: object, msg: str) -> None:
    """Fail-closed qualification check immune to ``python -O`` / ``PYTHONOPTIMIZE``."""
    if not cond:
        raise RuntimeError(msg)


def _require_non_optimized() -> None:
    """Fail closed when invoked under ``python -O`` or ``PYTHONOPTIMIZE``."""
    _require(
        __debug__,
        "qualify_kimi_pmul_k1p5_sm121.py refuses to run under python -O / PYTHONOPTIMIZE",
    )


def _measure_pytorch_cuda_allocator(fn) -> dict[str, int]:
    """Measure PyTorch CUDA caching-allocator activity across ``fn()`` (PyTorch-only)."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_stats()
    fn()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()
    return {
        "alloc_count_delta": (
            int(after["allocation.all.allocated"])
            - int(before["allocation.all.allocated"])
        ),
        "alloc_bytes_delta": (
            int(after["allocated_bytes.all.allocated"])
            - int(before["allocated_bytes.all.allocated"])
        ),
        "net_live_bytes_delta": (
            int(after["allocated_bytes.all.current"])
            - int(before["allocated_bytes.all.current"])
        ),
        "active_bytes_peak": int(after["active_bytes.all.peak"]),
        "active_bytes_peak_delta": (
            int(after["active_bytes.all.peak"])
            - int(before["active_bytes.all.current"])
        ),
    }


# ---------------------------------------------------------------------------
# Independent Pure-FP32 Oracle (FORMAT.md 94f7b9e; zero shared kernel math)
# ---------------------------------------------------------------------------

def xxhash64_py(data: bytes, seed: int = 0) -> int:
    mask = (1 << 64) - 1
    p1, p2, p3, p4, p5 = (
        11400714785074694791,
        14029467366897019727,
        1609587929392839161,
        9650029242287828579,
        2870177450012600261,
    )

    def rol(x: int, n: int) -> int:
        return ((x << n) | (x >> (64 - n))) & mask

    def lane(a: int, value: int) -> int:
        return (rol((a + value * p2) & mask, 31) * p1) & mask

    at = 0
    if len(data) >= 32:
        lanes = [
            (seed + p1 + p2) & mask,
            (seed + p2) & mask,
            seed & mask,
            (seed - p1) & mask,
        ]
        while at + 32 <= len(data):
            lanes = [
                lane(a, v)
                for a, v in zip(lanes, struct.unpack_from("<4Q", data, at))
            ]
            at += 32
        h = sum(rol(a, n) for a, n in zip(lanes, (1, 7, 12, 18))) & mask
        for a in lanes:
            h = ((h ^ lane(0, a)) * p1 + p4) & mask
    else:
        h = (seed + p5) & mask
    h = (h + len(data)) & mask
    while at + 8 <= len(data):
        h = (rol(h ^ lane(0, struct.unpack_from("<Q", data, at)[0]), 27) * p1 + p4) & mask
        at += 8
    if at + 4 <= len(data):
        h = (rol(h ^ (struct.unpack_from("<I", data, at)[0] * p1 & mask), 23) * p2 + p3) & mask
        at += 4
    for value in data[at:]:
        h = rol(h ^ (value * p5 & mask), 11) * p1 & mask
    h ^= h >> 33
    h = h * p2 & mask
    h ^= h >> 29
    h = h * p3 & mask
    return h ^ (h >> 32)


def verify_pmul1x_table() -> tuple[np.ndarray, np.ndarray]:
    """Build exhaustive 2^20 PMUL1x-F16 centered integer table and verify SHA256."""
    states = np.arange(1 << 20, dtype=np.uint32)
    a = states * np.uint32(PMUL_MUL_A)
    b = states * np.uint32(PMUL_MUL_B)
    even = (
        (a & 0xFF).astype(np.int32)
        + ((a >> 8) & 0xFF).astype(np.int32)
        + ((b >> 16) & 0xFF).astype(np.int32)
        + ((b >> 24) & 0xFF).astype(np.int32)
        - 510
    )
    odd = (
        (b & 0xFF).astype(np.int32)
        + ((b >> 8) & 0xFF).astype(np.int32)
        + ((a >> 16) & 0xFF).astype(np.int32)
        + ((a >> 24) & 0xFF).astype(np.int32)
        - 510
    )
    _require((int(even.min()), int(even.max())) == (-510, 502), "unexpected PMUL1x even table range")
    _require((int(odd.min()), int(odd.max())) == (-510, 492), "unexpected PMUL1x odd table range")
    packed = np.stack([even, odd], axis=1).astype("<i2")
    digest = hashlib.sha256(packed.tobytes()).hexdigest()
    _require(digest == PMUL_TABLE_SHA256, f"table digest mismatch: {digest}")
    c_val = struct.unpack("<e", struct.pack("<H", PMUL_SCALE_F16_BITS))[0]
    _require(c_val == PMUL_SCALE, f"PMUL scale mismatch: {c_val} != {PMUL_SCALE}")
    return even, odd


_TABLE_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _get_table() -> tuple[np.ndarray, np.ndarray]:
    global _TABLE_CACHE
    if _TABLE_CACHE is None:
        _TABLE_CACHE = verify_pmul1x_table()
    return _TABLE_CACHE


def oracle_decode_k1p5_tiles(data: bytes) -> np.ndarray:
    """Bit-by-bit independent K1.5 tile decoder per FORMAT.md 94f7b9e -> FP32 [T, 16, 16]."""
    _require(len(data) % TILE_BYTES == 0, f"tile data length {len(data)} not divisible by {TILE_BYTES}")
    even_tbl, odd_tbl = _get_table()
    u32 = np.frombuffer(data, dtype="<u4").reshape(-1, 12)
    bits = ((u32[:, :, None] >> np.arange(31, -1, -1, dtype=np.uint32)) & 1).reshape(-1, 384)
    ends = np.arange(1, 129) * 3 - 1
    states = np.zeros((len(u32), 128), dtype=np.uint32)
    for shift in range(20):
        states |= bits[:, (ends - shift) % 384].astype(np.uint32) << shift
    ev = even_tbl[states].astype(np.float32) * np.float32(PMUL_SCALE)
    od = odd_tbl[states].astype(np.float32) * np.float32(PMUL_SCALE)
    out = np.empty((len(u32), 16, 16), dtype=np.float32)
    for p in range(128):
        r = 2 * ((p // 4) % 4) + 8 * (p % 2)
        c = (p // 16) + 8 * ((p // 2) % 2)
        out[:, r, c] = ev[:, p]
        out[:, r + 1, c] = od[:, p]
    return out


def hadamard128_np(values: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.moveaxis(np.asarray(values, dtype=np.float32), axis, -1)
    _require(x.shape[-1] % 128 == 0, f"hadamard128 last dim {x.shape[-1]} not divisible by 128")
    shape = x.shape
    x = x.copy().reshape(-1, 128)
    w = 1
    while w < 128:
        v = x.reshape(-1, 128 // (2 * w), 2, w)
        a, b = v[:, :, 0].copy(), v[:, :, 1].copy()
        v[:, :, 0], v[:, :, 1] = a + b, a - b
        w *= 2
    return np.moveaxis((x / np.sqrt(np.float32(128.0))).reshape(shape), -1, axis)


def oracle_reconstruct_unit(
    data: bytes,
    proj: str,
    channel_f16: np.ndarray,
    block_f16: np.ndarray,
    signs_i8: np.ndarray,
) -> np.ndarray:
    """Reconstruct dense FP32 weight matrix [in, out] for one K1.5 unit."""
    tiles = oracle_decode_k1p5_tiles(data)
    if proj in ("gate", "up"):
        trellis = tiles.reshape(HIDDEN // 16, 8, 16, 16).transpose(0, 2, 1, 3).reshape(HIDDEN, 128)
        su = signs_i8.astype(np.float32) * np.repeat(block_f16.astype(np.float32), 128)
        sv = channel_f16.astype(np.float32)
    else:
        trellis = tiles.reshape(HIDDEN // 128, 8, 8, 16, 16).transpose(1, 3, 0, 2, 4).reshape(128, HIDDEN)
        su = channel_f16.astype(np.float32)
        sv = signs_i8.astype(np.float32) * np.repeat(block_f16.astype(np.float32), 128)
    return hadamard128_np(hadamard128_np(trellis, 0), 1) * su[:, None] * sv[None, :]


def fp8_k32_encode(values_f32: np.ndarray) -> np.ndarray:
    x = np.asarray(values_f32, dtype=np.float32)
    _require(x.ndim == 2 and x.shape[1] % 32 == 0, f"fp8_k32_encode invalid shape {x.shape}")
    blocks = x.reshape(x.shape[0], -1, 32)
    maximum = np.maximum(np.max(np.abs(blocks), axis=-1), np.float32(1e-4))
    scale_bits = (maximum * np.float32(1.0 / 448.0)).view(np.uint32)
    rounded_bits = np.where(
        scale_bits & np.uint32(0x007FFFFF),
        (scale_bits + np.uint32(0x00800000)) & np.uint32(0x7F800000),
        scale_bits,
    )
    scales = ((rounded_bits >> 23) & 255).astype(np.uint8)
    inv = np.ldexp(np.ones(scales.shape, dtype=np.float32), 127 - scales.astype(np.int32))
    scaled = blocks * inv[..., None]
    mag = np.minimum(np.abs(scaled), np.float32(448.0))
    exp = np.floor(np.log2(np.maximum(mag, np.float32(2.0 ** -6))))
    step = np.exp2(exp - 3)
    rounded = np.copysign(np.minimum(np.rint(mag / step) * step, np.float32(448.0)), scaled)
    rmag = np.abs(rounded)
    bits = rmag.view(np.uint32)
    normal = (((bits >> 23).astype(np.int32) - 120) << 3) | ((bits >> 20) & 7).astype(np.int32)
    payload = np.where(
        rmag < np.float32(2.0 ** -6), np.rint(rmag * np.float32(512.0)), normal
    ).astype(np.uint8)
    payload |= np.signbit(rounded).astype(np.uint8) << 7
    return np.concatenate((payload.reshape(x.shape), scales), axis=1)


def fp8_k32_decode(wire: np.ndarray) -> np.ndarray:
    hidden = wire.shape[1] // 33 * 32
    payload = wire[:, :hidden].reshape(wire.shape[0], -1, 32)
    exp = ((payload >> 3) & 15).astype(np.int32)
    man = (payload & 7).astype(np.float32)
    vals = np.where(
        exp == 0, man * np.float32(2.0 ** -9), np.ldexp(1.0 + man / np.float32(8.0), exp - 7)
    )
    vals = np.copysign(vals, np.where(payload & 128, np.float32(-1.0), np.float32(1.0)))
    scales = np.ldexp(
        np.ones((wire.shape[0], hidden // 32), dtype=np.float32),
        wire[:, hidden:].astype(np.int32) - 127,
    )
    return (vals * scales[..., None]).reshape(wire.shape[0], hidden)


# ---------------------------------------------------------------------------
# Safetensors reader for real Kindling K1.5 layer files
# ---------------------------------------------------------------------------

class SafeFile:
    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
            self.start = 8 + n

    def raw(self, name: str, offset: int = 0, length: int | None = None) -> bytes:
        b, e = self.header[name]["data_offsets"]
        length = (e - b - offset) if length is None else length
        with self.path.open("rb") as f:
            f.seek(self.start + b + offset)
            return f.read(length)

    def array(self, name: str) -> np.ndarray:
        desc = self.header[name]
        dt = {"F16": "<f2", "I8": "i1", "U8": "u1", "I64": "<i8", "U64": "<u8"}[desc["dtype"]]
        return np.frombuffer(self.raw(name), dtype=dt).reshape(desc["shape"]).copy()


def authenticate_layer001(snapshot: Path) -> dict[str, object]:
    """Authenticate layer-001 index & k1p5 files against SHA256SUMS / hashes."""
    sums = {}
    for line in (snapshot / "SHA256SUMS").read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            sums[parts[1]] = parts[0]
    info = {}
    for rel in (
        "experts/exlr8-layer-001.index.safetensors",
        "experts/exlr8-layer-001.k1p5.safetensors",
    ):
        p = snapshot / rel
        _require(p.exists(), f"missing {p}")
        expected = sums[rel]
        # Verify blob symlink name AND sidecar hash file agree, plus compute SHA256 of index.
        sidecar_parts = (snapshot / "hashes" / (Path(rel).name + ".sha256")).read_text().strip().split()
        sidecar = sidecar_parts[0]
        _require(sidecar == expected, f"hash file disagrees with SHA256SUMS for {rel}")
        if len(sidecar_parts) >= 2:
            _require(p.stat().st_size == int(sidecar_parts[1]), f"size mismatch for {rel}")
        if rel.endswith(".index.safetensors"):
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            _require(actual == expected, f"index SHA256 mismatch: {actual} != {expected}")
        else:
            _require(p.stat().st_size == 65536 + 3 * 1849688064, f"unexpected k1p5 size: {p.stat().st_size}")
            if p.is_symlink():
                _require(p.readlink().name == expected, f"HF blob OID mismatch: {p.readlink().name} != {expected}")
        info[rel] = {"sha256": expected, "bytes": p.stat().st_size}
    return info


class RealLayerSubset:
    """Loads a verified subset of real Layer-001 K1.5 experts into quantized
    device arenas (zero dense caches!) and builds an independent FP32 oracle."""

    def __init__(
        self,
        snapshot: Path,
        expert_units: dict[int, list[int]],
        *,
        high_offset_arena: bool = False,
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
        self.neg_su_block_count = int((blk_arrays[0] < 0).sum() + (blk_arrays[1] < 0).sum())
        _require(self.neg_su_block_count > 0, "expected real negative su_block scales")

        # Compute exact quantized arena size (all payloads + channel + block scales).
        # Optional >4 GiB base padding for 64-bit addressing qualification.
        align = 256
        base_offset = (4_500_000_000 // align) * align if high_offset_arena else 0
        cursor = base_offset
        placements = []
        raw_blobs: list[tuple[int, bytes]] = []
        self.oracle_weights: dict[tuple[int, int, int], np.ndarray] = {}
        self.verified_units = 0
        self.max_file_offset = 0

        with k1p5_path.open("rb") as f:
            for e, units in sorted(expert_units.items()):
                # Place block scales once per (e, p)
                blk_offsets = {}
                for p in range(3):
                    blk_bytes = blk_arrays[p][e].tobytes()
                    blk_offsets[p] = cursor
                    raw_blobs.append((cursor, blk_bytes))
                    cursor = ((cursor + len(blk_bytes) + align - 1) // align) * align
                for u in units:
                    for p, pname in enumerate(("gate", "up", "down")):
                        off, length = map(int, index_arr[e, p, u])
                        _require(length == UNIT_BYTES, f"unexpected unit length {length} != {UNIT_BYTES}")
                        self.max_file_offset = max(self.max_file_offset, off + length)
                        f.seek(off)
                        payload = f.read(length)
                        ch = ch_arrays[p][e, 128 * u : 128 * (u + 1)]
                        blk = blk_arrays[p][e]
                        got_ck = xxhash64_py(payload + ch.tobytes() + blk.tobytes())
                        want_ck = int(ck_arr[e, p, u])
                        _require(got_ck == want_ck, f"XXH64 mismatch e={e} p={pname} u={u}")
                        self.verified_units += 1

                        p_off = cursor
                        raw_blobs.append((p_off, payload))
                        cursor = ((cursor + len(payload) + align - 1) // align) * align

                        c_off = cursor
                        ch_bytes = ch.tobytes()
                        raw_blobs.append((c_off, ch_bytes))
                        cursor = ((cursor + len(ch_bytes) + align - 1) // align) * align

                        placements.append((e, u, p, p_off, c_off, blk_offsets[p]))
                        self.oracle_weights[(e, u, p)] = oracle_reconstruct_unit(
                            payload,
                            pname,
                            ch,
                            blk,
                            self.signs_out_np if p == 2 else self.signs_in_np,
                        )

        # Allocate exact single quantized uint8 arena (no dense weight storage!).
        # End right at the last payload+scale byte (or tail boundary for memcheck).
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
        self.arena_bytes = cursor
        self.base_offset = base_offset

        # Build default unit_count / unit_map for all loaded units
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

    def make_rank_tables(self, unit_subset_fn) -> tuple[torch.Tensor, torch.Tensor, int]:
        uc = np.zeros((EXPERTS,), dtype=np.int32)
        um = np.zeros((EXPERTS, UNITS), dtype=np.int32)
        ulim = 1
        for e, units in self.expert_units.items():
            owned = [u for u in units if unit_subset_fn(e, u)]
            uc[e] = len(owned)
            ulim = max(ulim, len(owned))
            for i, u in enumerate(owned):
                um[e, i] = u
        return torch.from_numpy(uc).to(self.device), torch.from_numpy(um).to(self.device), ulim

    def oracle_forward_f32(
        self,
        wire_u8: np.ndarray,
        ids_i32: np.ndarray,
        weights_f32: np.ndarray,
        unit_subset_fn=None,
    ) -> np.ndarray:
        """Pure-FP32 exact reference (allow_tf32=False) on decoded FP8 K32 input."""
        x = torch.from_numpy(fp8_k32_decode(wire_u8)).to(dtype=torch.float32)
        rows = x.shape[0]
        out = torch.zeros((rows, HIDDEN), dtype=torch.float32)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            # Group by expert for fast exact FP32 matmul on CPU/GPU
            weight_cache: dict[tuple[int, int, int], torch.Tensor] = {}

            def get_w(e: int, u: int, p: int) -> torch.Tensor:
                key = (e, u, p)
                if key not in weight_cache:
                    weight_cache[key] = torch.from_numpy(self.oracle_weights[key])
                return weight_cache[key]

            for r in range(rows):
                xr = x[r : r + 1]
                acc_row = torch.zeros((1, HIDDEN), dtype=torch.float32)
                for k in range(TOP_K):
                    e = int(ids_i32[r, k])
                    w = float(weights_f32[r, k])
                    units = self.expert_units.get(e, [])
                    if unit_subset_fn is not None:
                        units = [u for u in units if unit_subset_fn(e, u)]
                    if not units:
                        continue
                    exp_sum = torch.zeros((1, HIDDEN), dtype=torch.float32)
                    for u in units:
                        g = xr @ get_w(e, u, 0)
                        up = xr @ get_w(e, u, 1)
                        sig = 1.0 / (1.0 + torch.exp(-g))
                        act = (
                            (SITU_BETA * torch.tanh(g / SITU_BETA) * sig)
                            * (SITU_LINEAR_BETA * torch.tanh(up / SITU_LINEAR_BETA))
                        )
                        exp_sum += act @ get_w(e, u, 2)
                    acc_row += w * exp_sum
                out[r] = acc_row[0]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return out.numpy()


# ---------------------------------------------------------------------------
# Lane workspace helper matching pmul_contract.py verbatim
# ---------------------------------------------------------------------------

class LaneWorkspace:
    def __init__(self, role: Role, schedule: Schedule, unit_limit: int, device: str = "cuda"):
        self.role = role
        self.schedule = schedule
        self.unit_limit = unit_limit
        g = contract_geometry(role, schedule)
        self.max_rows = int(g["max_rows"])
        self.max_groups = int(g["max_groups"])
        self.group_rows = int(g["group_rows"])
        sb = scratch_bytes(schedule, unit_limit)
        self.group_expert = torch.empty(self.max_groups, dtype=torch.int32, device=device)
        self.route_slots = torch.empty((self.max_groups, self.group_rows), dtype=torch.int32, device=device)
        self.group_count = torch.empty(1, dtype=torch.int32, device=device)
        self.activation = torch.empty((self.max_rows, HIDDEN), dtype=torch.float16, device=device)
        self.intermediate = torch.empty(
            (self.max_rows * TOP_K, unit_limit, 128), dtype=torch.float16, device=device
        )
        self.fc2 = torch.empty((self.max_rows * TOP_K, HIDDEN), dtype=torch.float32, device=device)
        _require(self.group_expert.nbytes == sb["group_expert"], "group_expert buffer size mismatch")
        _require(self.route_slots.nbytes == sb["route_slots"], "route_slots buffer size mismatch")
        _require(self.group_count.nbytes == sb["group_count"], "group_count buffer size mismatch")
        _require(self.activation.nbytes == sb["activation"], "activation buffer size mismatch")
        _require(self.intermediate.nbytes == sb["intermediate"], "intermediate buffer size mismatch")
        _require(self.fc2.nbytes == sb["fc2"], "fc2 buffer size mismatch")
        out_dt = torch.float32 if role is Role.RTX else torch.bfloat16
        self.output = torch.empty((self.max_rows, HIDDEN), dtype=out_dt, device=device)

    def poison_scratch(self) -> None:
        self.group_expert.fill_(-1)
        self.route_slots.fill_(-1)
        self.group_count.fill_(-999)
        self.activation.fill_(float("nan"))
        self.intermediate.fill_(float("nan"))
        self.fc2.fill_(float("nan"))


def launch_pair(
    grp_prog,
    a16_prog,
    ws: LaneWorkspace,
    x_or_rows: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    subset: RealLayerSubset,
    rows: int,
    cta_limit: int,
    l2_bytes: int,
    *,
    unit_count: torch.Tensor | None = None,
    unit_map: torch.Tensor | None = None,
    unit_limit: int | None = None,
    out_or_rows: torch.Tensor | None = None,
    stream=None,
) -> torch.Tensor:
    uc = subset.unit_count if unit_count is None else unit_count
    um = subset.unit_map if unit_map is None else unit_map
    ul = ws.unit_limit if unit_limit is None else unit_limit
    out = ws.output if out_or_rows is None else out_or_rows
    grp_prog.launch(
        ids,
        x_or_rows,
        subset.signs_in,
        ws.group_expert,
        ws.route_slots,
        ws.group_count,
        ws.activation,
        scalars=(rows, cta_limit),
        stream=stream,
    )
    a16_prog.launch(
        ws.activation,
        subset.pointers,
        ws.group_expert,
        ws.route_slots,
        ws.group_count,
        uc,
        um,
        weights,
        ws.intermediate,
        ws.fc2,
        subset.signs_out,
        out,
        scalars=(rows, cta_limit, ul, l2_bytes),
        stream=stream,
    )
    return out


def rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref.astype(np.float64)))
    diff = float(np.linalg.norm((got.astype(np.float64) - ref.astype(np.float64))))
    return diff / max(denom, 1e-12)


def cosine_sim(got: np.ndarray, ref: np.ndarray) -> float:
    a = got.astype(np.float64).ravel()
    b = ref.astype(np.float64).ravel()
    return float(np.dot(a, b) / (max(np.linalg.norm(a), 1e-12) * max(np.linalg.norm(b), 1e-12)))


# ---------------------------------------------------------------------------
# Qualification suites
# ---------------------------------------------------------------------------

def run_sanitizer_suite(snapshot: Path, sm_count: int, l2_bytes: int) -> dict:
    """Bounded high-coverage suite designed for compute-sanitizer memcheck/synccheck/racecheck."""
    _require_non_optimized()
    print("[SAN] Compiling decode, prefill, segments programs for RTX + Spark ...", flush=True)
    progs = {
        (r, s): (compile_pmul_group_aot(r, s), compile_pmul_a16_aot(r, s))
        for r in (Role.RTX, Role.SPARK)
        for s in (Schedule.DECODE, Schedule.PREFILL, Schedule.SEGMENTS)
    }
    # Load 4 real experts spanning 0..895 (including e=895 past 5.1 GiB in file) into a >4.5 GiB arena!
    expert_units = {0: [0, 1, 2, 3], 256: [0, 5, 12, 23], 512: [1, 2, 3, 4], 895: [0, 11, 22, 23]}
    subset = RealLayerSubset(snapshot, expert_units, high_offset_arena=True)
    print(
        f"[SAN] Loaded {subset.verified_units} verified real units into "
        f"{subset.arena_bytes / 2**30:.3f} GiB arena (base_off={subset.base_offset / 2**30:.3f} GiB)",
        flush=True,
    )
    rng = np.random.default_rng(1234)
    cta_limit = sm_count * CTAS_PER_SM

    for role in (Role.RTX, Role.SPARK):
        # 1. Decode rows = 1, 16, 64 + chunked 65 + invalid eid sentinel + full E=896 spread
        ws = LaneWorkspace(role, Schedule.DECODE, subset.unit_limit)
        g_prog, a_prog = progs[(role, Schedule.DECODE)]
        for rows in (1, 16, 64):
            wire = torch.from_numpy(fp8_k32_encode(rng.standard_normal((rows, HIDDEN)).astype(np.float32))).cuda()
            ids_np = rng.choice([0, 256, 512, 895], size=(rows, TOP_K)).astype(np.int32)
            ids = torch.from_numpy(ids_np).cuda()
            w = torch.from_numpy(rng.uniform(0.01, 0.2, size=(rows, TOP_K)).astype(np.float32)).cuda()
            out = launch_pair(g_prog, a_prog, ws, wire, ids, w, subset, rows, cta_limit, l2_bytes)
            torch.cuda.synchronize()
            _require(torch.isfinite(out[:rows]).all(), f"non-finite decode output for {role} rows={rows}")

        # Max skew on e=895 (all 1024 routes -> e=895)
        ids_skew = torch.full((64, TOP_K), 895, dtype=torch.int32, device="cuda")
        wire64 = torch.from_numpy(fp8_k32_encode(rng.standard_normal((64, HIDDEN)).astype(np.float32))).cuda()
        w64 = torch.full((64, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device="cuda")
        launch_pair(g_prog, a_prog, ws, wire64, ids_skew, w64, subset, 64, cta_limit, l2_bytes)
        torch.cuda.synchronize()
        _require(int(ws.group_count.item()) == 64, f"skew group_count={int(ws.group_count.item())} != 64")

        # Full 896-expert spread (every e in 0..895 active simultaneously!)
        ids_spread = torch.arange(64 * TOP_K, dtype=torch.int32, device="cuda").remainder(EXPERTS).view(64, TOP_K)
        launch_pair(g_prog, a_prog, ws, wire64, ids_spread, w64, subset, 64, cta_limit, l2_bytes)
        torch.cuda.synchronize()
        _require(int(ws.group_count.item()) == 896, f"spread group_count={int(ws.group_count.item())} != 896")
        _require(torch.isfinite(ws.output[:64]).all(), f"non-finite spread output for {role}")

        # Invalid expert ID sentinel (eid=896) -> group_count == -1, output == 0
        ids_bad = ids_skew.clone()
        ids_bad[3, 7] = 896
        launch_pair(g_prog, a_prog, ws, wire64, ids_bad, w64, subset, 64, cta_limit, l2_bytes)
        torch.cuda.synchronize()
        _require(int(ws.group_count.item()) == -1, f"invalid sentinel group_count={int(ws.group_count.item())} != -1")
        _require((ws.output[:64] == 0).all(), f"invalid sentinel did not zero output for {role}")

        # 2. Prefill rows = 73 (crosses M64 tile boundary!)
        ws_pre = LaneWorkspace(role, Schedule.PREFILL, subset.unit_limit)
        g_pre, a_pre = progs[(role, Schedule.PREFILL)]
        rows = 73
        wire73 = torch.from_numpy(fp8_k32_encode(rng.standard_normal((rows, HIDDEN)).astype(np.float32))).cuda()
        ids73 = torch.from_numpy(rng.choice([0, 256, 512, 895], size=(rows, TOP_K)).astype(np.int32)).cuda()
        w73 = torch.from_numpy(rng.uniform(0.01, 0.2, size=(rows, TOP_K)).astype(np.float32)).cuda()
        launch_pair(g_pre, a_pre, ws_pre, wire73, ids73, w73, subset, rows, cta_limit, l2_bytes)
        torch.cuda.synchronize()
        _require(torch.isfinite(ws_pre.output[:rows]).all(), f"non-finite prefill output for {role}")

        # 3. Segments rows = 73 with scattered non-contiguous row pointers
        ws_seg = LaneWorkspace(role, Schedule.SEGMENTS, subset.unit_limit)
        g_seg, a_seg = progs[(role, Schedule.SEGMENTS)]
        in_pool = torch.empty((rows * 2, INPUT_ROW_BYTES), dtype=torch.uint8, device="cuda")
        out_dt = torch.float32 if role is Role.RTX else torch.bfloat16
        out_pool = torch.empty((rows * 2, HIDDEN), dtype=out_dt, device="cuda")
        in_ptrs = []
        out_ptrs = []
        for i in range(rows):
            slot = 2 * i + 1
            in_pool[slot].copy_(wire73[i])
            in_ptrs.append(int(in_pool.data_ptr()) + slot * INPUT_ROW_BYTES)
            out_ptrs.append(int(out_pool.data_ptr()) + slot * output_row_bytes(role))
        in_rows_t = torch.tensor(in_ptrs, dtype=torch.int64, device="cuda")
        out_rows_t = torch.tensor(out_ptrs, dtype=torch.int64, device="cuda")
        launch_pair(
            g_seg, a_seg, ws_seg, in_rows_t, ids73, w73, subset, rows, cta_limit, l2_bytes,
            out_or_rows=out_rows_t,
        )
        torch.cuda.synchronize()
        seg_out = torch.stack([out_pool[2 * i + 1] for i in range(rows)], dim=0)
        view_dt = torch.int32 if role is Role.RTX else torch.int16
        _require(
            torch.equal(seg_out.view(view_dt), ws_pre.output[:rows].view(view_dt)),
            f"segments vs prefill bitwise mismatch for {role}",
        )

        # 4. Single-CTA (cta_limit=1) coverage on BOTH _PmulGroup (decode M=1 small-warp,
        # decode M=64 8-warp, decode invalid sentinel, prefill M=73) and _PmulGroupSegments
        # (segments M=1 small-warp and M=73 8-warp) + a16.
        for c1_rows in (1, 64):
            wire_c1 = wire64[:c1_rows]
            ids_c1 = ids_skew[:c1_rows] if c1_rows == 64 else torch.from_numpy(
                rng.choice([0, 256, 512, 895], size=(c1_rows, TOP_K)).astype(np.int32)
            ).cuda()
            w_c1 = w64[:c1_rows]
            out_full_c1 = launch_pair(g_prog, a_prog, ws, wire_c1, ids_c1, w_c1, subset, c1_rows, cta_limit, l2_bytes)[:c1_rows].clone()
            torch.cuda.synchronize()
            ws.poison_scratch()
            ws.output.fill_(float("nan"))
            out_c1 = launch_pair(g_prog, a_prog, ws, wire_c1, ids_c1, w_c1, subset, c1_rows, 1, l2_bytes)[:c1_rows].clone()
            torch.cuda.synchronize()
            _require(
                torch.equal(out_c1.view(view_dt), out_full_c1.view(view_dt)),
                f"cta_limit=1 decode M={c1_rows} mismatch for {role}",
            )
        # Invalid sentinel under cta_limit=1
        ws.poison_scratch()
        ws.output.fill_(1.0)
        launch_pair(g_prog, a_prog, ws, wire64[:16], ids_bad[:16], w64[:16], subset, 16, 1, l2_bytes)
        torch.cuda.synchronize()
        _require(int(ws.group_count.item()) == -1, f"cta_limit=1 invalid sentinel group_count != -1 for {role}")
        _require((ws.output[:16] == 0).all(), f"cta_limit=1 invalid sentinel did not zero output for {role}")

        # Prefill M=73 under cta_limit=1
        pre_full_73 = ws_pre.output[:rows].clone()
        ws_pre.poison_scratch()
        ws_pre.output.fill_(float("nan"))
        launch_pair(g_pre, a_pre, ws_pre, wire73, ids73, w73, subset, rows, 1, l2_bytes)
        torch.cuda.synchronize()
        _require(
            torch.equal(ws_pre.output[:rows].view(view_dt), pre_full_73.view(view_dt)),
            f"cta_limit=1 prefill M={rows} mismatch for {role}",
        )

        # Segments M=1 (small-warp) and M=73 (8-warp) under cta_limit=1
        for seg_m in (1, rows):
            out_pool.fill_(float("nan"))
            ws_seg.poison_scratch()
            launch_pair(
                g_seg, a_seg, ws_seg, in_rows_t[:seg_m], ids73[:seg_m], w73[:seg_m],
                subset, seg_m, 1, l2_bytes, out_or_rows=out_rows_t[:seg_m],
            )
            torch.cuda.synchronize()
            seg_c1_out = torch.stack([out_pool[2 * i + 1] for i in range(seg_m)], dim=0)
            _require(
                torch.equal(seg_c1_out.view(view_dt), pre_full_73[:seg_m].view(view_dt)),
                f"cta_limit=1 segments M={seg_m} mismatch for {role}",
            )

    print("[SAN] ALL sanitizer test cases PASSED cleanly!", flush=True)
    return {"status": "PASS", "verified_units": subset.verified_units, "arena_bytes": subset.arena_bytes}


def run_full_qualification(snapshot: Path, sm_count: int, l2_bytes: int, report_json: Path | None) -> dict:
    _require_non_optimized()
    t0 = time.time()
    print("=== 1. Verifying exhaustive 2^20 PMUL1x-F16 table & Layer-001 hashes ===", flush=True)
    verify_pmul1x_table()
    auth = authenticate_layer001(snapshot)
    print(f"  Table SHA256 verified: {PMUL_TABLE_SHA256}", flush=True)
    print(f"  Layer-001 authenticated: {auth}", flush=True)

    cta_limit = sm_count * CTAS_PER_SM
    props = torch.cuda.get_device_properties(0)
    results: dict[str, object] = {
        "gpu": {
            "name": props.name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "sm_count": sm_count,
            "l2_bytes": l2_bytes,
            "cta_limit": cta_limit,
        },
        "table_sha256": PMUL_TABLE_SHA256,
        "layer001_auth": auth,
    }

    print("=== 2. Compiling all 6 SM121-executable programs (RTX F32 + Spark BF16 x Decode/Prefill/Segments) ===", flush=True)
    progs = {
        (r, s): (compile_pmul_group_aot(r, s), compile_pmul_a16_aot(r, s))
        for r in (Role.RTX, Role.SPARK)
        for s in (Schedule.DECODE, Schedule.PREFILL, Schedule.SEGMENTS)
    }

    print("=== 3. Loading real Layer-001 K1.5 experts (full U=24 on 8 experts spanning e=0..895) ===", flush=True)
    real_experts = [0, 1, 127, 255, 256, 512, 894, 895]
    subset = RealLayerSubset(snapshot, {e: list(range(UNITS)) for e in real_experts}, high_offset_arena=False)
    print(
        f"  Loaded {subset.verified_units} real verified units (max_file_off={subset.max_file_offset / 2**30:.3f} GiB, "
        f"neg_su_block={subset.neg_su_block_count})",
        flush=True,
    )

    rng = np.random.default_rng(20261206)
    # Realistic hidden activations with moderate + heavy tail rows
    x_raw = rng.standard_normal((128, HIDDEN)).astype(np.float32) * 1.5
    x_raw[0] *= 4.0  # heavy tail row
    x_raw[7] *= 0.1  # small magnitude row
    wire128_np = fp8_k32_encode(x_raw)
    wire128 = torch.from_numpy(wire128_np).cuda()

    # Routes mixing real loaded experts (including duplicate experts inside one token's top-16) + some unowned experts
    ids128_np = rng.choice(real_experts, size=(128, TOP_K)).astype(np.int32)
    ids128_np[0, 0] = 895
    ids128_np[0, 1] = 895  # explicit duplicate expert within same token
    ids128_np[1, 0] = 0
    ids128_np[1, 15] = 895
    ids128_np[2, 5] = 777  # unowned expert (unit_count[777] == 0)
    w128_np = rng.uniform(0.02, 0.15, size=(128, TOP_K)).astype(np.float32)
    w128_np /= w128_np.sum(axis=1, keepdims=True)
    ids128 = torch.from_numpy(ids128_np).cuda()
    w128 = torch.from_numpy(w128_np).cuda()

    print("=== 4. Independent FP32 Oracle (whole U=24, TP2 U=12, TP6 U=4, RTX F32 + Spark BF16) ===", flush=True)
    oracle_16 = subset.oracle_forward_f32(wire128_np[:16], ids128_np[:16], w128_np[:16])
    _require(np.isfinite(oracle_16).all() and np.linalg.norm(oracle_16) > 0, "oracle_16 non-finite or zero")

    oracle_report = {}
    for role in (Role.RTX, Role.SPARK):
        ws = LaneWorkspace(role, Schedule.DECODE, UNITS)
        g_prog, a_prog = progs[(role, Schedule.DECODE)]
        out_whole = launch_pair(g_prog, a_prog, ws, wire128[:16], ids128[:16], w128[:16], subset, 16, cta_limit, l2_bytes)
        torch.cuda.synchronize()
        got = out_whole[:16].float().cpu().numpy()
        rl2 = rel_l2(got, oracle_16)
        cos = cosine_sim(got, oracle_16)
        max_abs = float(np.max(np.abs(got - oracle_16)))
        tol = 5e-3 if role is Role.RTX else 1e-2
        print(
            f"  Whole U=24 ({role.value}, {ws.output.dtype}): rel_l2={rl2:.6e} cos={cos:.8f} max_abs={max_abs:.6e}",
            flush=True,
        )
        _require(np.isfinite(got).all() and np.linalg.norm(got) > 0, f"whole output non-finite or zero for {role}")
        _require(rl2 < tol and cos > 0.9999, f"oracle failed for {role}: rel_l2={rl2} cos={cos}")
        oracle_report[f"whole_{role.value}"] = {"rel_l2": rl2, "cosine": cos, "max_abs": max_abs}

    # TP2 split on RTX F32 (sum of 2 ranks == whole) + TP6 split on Spark BF16 (sum of 6 ranks vs oracle)
    for world, role in ((2, Role.RTX), (6, Role.SPARK), (6, Role.RTX)):
        g_prog, a_prog = progs[(role, Schedule.DECODE)]
        rank_sum = np.zeros((16, HIDDEN), dtype=np.float32)
        for rank in range(world):
            uc_r, um_r, ul_r = subset.make_rank_tables(lambda e, u, rk=rank, wld=world: (24 * e + u + 1) % wld == rk)
            ws_r = LaneWorkspace(role, Schedule.DECODE, ul_r)
            out_r = launch_pair(
                g_prog, a_prog, ws_r, wire128[:16], ids128[:16], w128[:16], subset, 16, cta_limit, l2_bytes,
                unit_count=uc_r, unit_map=um_r, unit_limit=ul_r,
            )
            torch.cuda.synchronize()
            got_r = out_r[:16].float().cpu().numpy()
            # Also verify single rank against single-rank oracle!
            if rank == 0:
                ref_r0 = subset.oracle_forward_f32(
                    wire128_np[:16], ids128_np[:16], w128_np[:16],
                    unit_subset_fn=lambda e, u, wld=world: (24 * e + u + 1) % wld == 0,
                )
                rl2_r0 = rel_l2(got_r, ref_r0)
                cos_r0 = cosine_sim(got_r, ref_r0)
                _require(
                    rl2_r0 < (5e-3 if role is Role.RTX else 1.2e-2) and cos_r0 > 0.9998,
                    f"tp{world} rank0 oracle failed for {role}: rel_l2={rl2_r0} cos={cos_r0}",
                )
                oracle_report[f"tp{world}_rank0_{role.value}"] = {"rel_l2": rl2_r0, "cosine": cos_r0}
            rank_sum += got_r
        rl2_sum = rel_l2(rank_sum, oracle_16)
        cos_sum = cosine_sim(rank_sum, oracle_16)
        print(
            f"  TP{world} sum ({role.value}): rel_l2={rl2_sum:.6e} cos={cos_sum:.8f}",
            flush=True,
        )
        _require(
            rl2_sum < (5e-3 if role is Role.RTX else 1.2e-2) and cos_sum > 0.9999,
            f"tp{world} sum oracle failed for {role}: rel_l2={rl2_sum} cos={cos_sum}",
        )
        oracle_report[f"tp{world}_sum_{role.value}"] = {"rel_l2": rl2_sum, "cosine": cos_sum}

    # Synthetic stress: mixed positive & negative su_block / sv_block / svh / suh + random 48B tiles
    syn_rng = np.random.default_rng(98765)
    syn_e, syn_u = 895, 23
    syn_signs_in = syn_rng.choice([-1, 1], size=(HIDDEN,)).astype(np.int8)
    syn_signs_out = syn_rng.choice([-1, 1], size=(HIDDEN,)).astype(np.int8)
    syn_payloads = [syn_rng.integers(0, 256, size=(UNIT_BYTES,), dtype=np.uint8).tobytes() for _ in range(3)]
    syn_ch = [syn_rng.uniform(-2.0, 2.0, size=(128,)).astype(np.float16) for _ in range(3)]
    syn_blk = [syn_rng.uniform(-0.5, 0.5, size=(K_BLOCKS,)).astype(np.float16) for _ in range(3)]
    # Force explicit alternating negative/positive and -0.0 in block scales
    syn_blk[0][::2] = -np.abs(syn_blk[0][::2]) - np.float16(0.05)
    syn_blk[0][1::2] = np.abs(syn_blk[0][1::2]) + np.float16(0.05)
    syn_blk[1][0] = np.float16(-0.0)
    syn_blk[2][::2] = -np.abs(syn_blk[2][::2]) - np.float16(0.1)
    syn_w = [
        oracle_reconstruct_unit(
            syn_payloads[p], ("gate", "up", "down")[p], syn_ch[p], syn_blk[p],
            syn_signs_out if p == 2 else syn_signs_in,
        )
        for p in range(3)
    ]
    syn_wire_np = fp8_k32_encode(syn_rng.standard_normal((8, HIDDEN)).astype(np.float32) * 0.8)
    syn_x_dec = torch.from_numpy(fp8_k32_decode(syn_wire_np)).float()
    syn_g = syn_x_dec @ torch.from_numpy(syn_w[0])
    syn_up = syn_x_dec @ torch.from_numpy(syn_w[1])
    syn_act = (SITU_BETA * torch.tanh(syn_g / SITU_BETA) * torch.sigmoid(syn_g)) * (
        SITU_LINEAR_BETA * torch.tanh(syn_up / SITU_LINEAR_BETA)
    )
    syn_ref = (syn_act @ torch.from_numpy(syn_w[2])).numpy()
    # Pack onto GPU
    syn_p_t = [torch.frombuffer(bytearray(b), dtype=torch.uint8).cuda() for b in syn_payloads]
    syn_c_t = [torch.from_numpy(c).cuda() for c in syn_ch]
    syn_b_t = [torch.from_numpy(b).cuda() for b in syn_blk]
    syn_ptrs = np.zeros((EXPERTS, UNITS, 3, 3), dtype=np.int64)
    for p in range(3):
        syn_ptrs[syn_e, syn_u, p, 0] = int(syn_p_t[p].data_ptr())
        syn_ptrs[syn_e, syn_u, p, 1] = int(syn_c_t[p].data_ptr())
        syn_ptrs[syn_e, syn_u, p, 2] = int(syn_b_t[p].data_ptr())
    syn_uc = np.zeros((EXPERTS,), dtype=np.int32)
    syn_uc[syn_e] = 1
    syn_um = np.zeros((EXPERTS, UNITS), dtype=np.int32)
    syn_um[syn_e, 0] = syn_u
    ws_syn = LaneWorkspace(Role.RTX, Schedule.DECODE, 1)
    syn_ids = torch.full((8, TOP_K), syn_e, dtype=torch.int32, device="cuda")
    syn_rw = torch.zeros((8, TOP_K), dtype=torch.float32, device="cuda")
    syn_rw[:, 0] = 1.0  # weight 1.0 on slot 0, 0.0 on rest -> tests single-expert exactness
    g_dec_rtx, a_dec_rtx = progs[(Role.RTX, Schedule.DECODE)]
    g_dec_rtx.launch(
        syn_ids, torch.from_numpy(syn_wire_np).cuda(), torch.from_numpy(syn_signs_in).cuda(),
        ws_syn.group_expert, ws_syn.route_slots, ws_syn.group_count, ws_syn.activation,
        scalars=(8, cta_limit),
    )
    a_dec_rtx.launch(
        ws_syn.activation, torch.from_numpy(syn_ptrs).cuda(),
        ws_syn.group_expert, ws_syn.route_slots, ws_syn.group_count,
        torch.from_numpy(syn_uc).cuda(), torch.from_numpy(syn_um).cuda(),
        syn_rw, ws_syn.intermediate, ws_syn.fc2, torch.from_numpy(syn_signs_out).cuda(), ws_syn.output,
        scalars=(8, cta_limit, 1, l2_bytes),
    )
    torch.cuda.synchronize()
    syn_got = ws_syn.output[:8].cpu().numpy()
    syn_rl2 = rel_l2(syn_got, syn_ref)
    syn_cos = cosine_sim(syn_got, syn_ref)
    print(f"  Synthetic mixed +/- scales stress (e=895, u=23): rel_l2={syn_rl2:.6e} cos={syn_cos:.8f}", flush=True)
    _require(syn_rl2 < 5e-3 and syn_cos > 0.9999, f"synthetic signed stress failed: rel_l2={syn_rl2} cos={syn_cos}")
    oracle_report["synthetic_signed_stress"] = {"rel_l2": syn_rl2, "cosine": syn_cos}

    results["oracle"] = oracle_report

    print("=== 5. >4 GiB (64-bit byte offset) Real-Tile Qualification ===", flush=True)
    subset_hi = RealLayerSubset(snapshot, {0: [0, 1, 2, 3], 895: [20, 21, 22, 23]}, high_offset_arena=True)
    _require(subset_hi.base_offset > (1 << 32), f"high_offset_arena base_offset={subset_hi.base_offset} <= 4 GiB")
    ids_hi_np = rng.choice([0, 895], size=(8, TOP_K)).astype(np.int32)
    ids_hi = torch.from_numpy(ids_hi_np).cuda()
    ref_hi = subset_hi.oracle_forward_f32(wire128_np[:8], ids_hi_np, w128_np[:8])
    ws_hi = LaneWorkspace(Role.RTX, Schedule.DECODE, subset_hi.unit_limit)
    out_hi = launch_pair(
        *progs[(Role.RTX, Schedule.DECODE)], ws_hi, wire128[:8], ids_hi, w128[:8], subset_hi, 8, cta_limit, l2_bytes
    )
    torch.cuda.synchronize()
    got_hi = out_hi[:8].cpu().numpy()
    rl2_hi = rel_l2(got_hi, ref_hi)
    cos_hi = cosine_sim(got_hi, ref_hi)
    print(
        f"  >4 GiB arena ({subset_hi.arena_bytes / 2**30:.3f} GiB, base_off={subset_hi.base_offset / 2**30:.3f} GiB): "
        f"rel_l2={rl2_hi:.6e} cos={cos_hi:.8f}",
        flush=True,
    )
    _require(rl2_hi < 5e-3 and cos_hi > 0.9999, f">4 GiB offset oracle failed: rel_l2={rl2_hi} cos={cos_hi}")
    results["over_4gib_offset"] = {
        "arena_bytes": subset_hi.arena_bytes,
        "base_offset": subset_hi.base_offset,
        "rel_l2": rl2_hi,
        "cosine": cos_hi,
    }
    del subset_hi
    torch.cuda.empty_cache()

    print("=== 6. Strict Bitwise spec == decode Across M in {0,1,7,8,15,16,63,64} + Chunked {65,127,128} + Prefill + Segments ===", flush=True)
    bitwise_report = {}
    for role in (Role.RTX, Role.SPARK):
        view_dt = torch.int32 if role is Role.RTX else torch.int16
        out_dt = torch.float32 if role is Role.RTX else torch.bfloat16
        ws_dec = LaneWorkspace(role, Schedule.DECODE, UNITS)
        g_dec, a_dec = progs[(role, Schedule.DECODE)]

        # Compute single-row reference M=1 for every row 0..127!
        single_rows = []
        for r in range(128):
            out1 = launch_pair(
                g_dec, a_dec, ws_dec, wire128[r : r + 1], ids128[r : r + 1], w128[r : r + 1],
                subset, 1, cta_limit, l2_bytes,
            )
            torch.cuda.synchronize()
            single_rows.append(out1[0].clone())
        ref_m1 = torch.stack(single_rows, dim=0)

        # M = 0 must leave sentinel untouched
        ws_dec.output.fill_(float("inf"))
        launch_pair(g_dec, a_dec, ws_dec, wire128[:1], ids128[:1], w128[:1], subset, 0, cta_limit, l2_bytes)
        torch.cuda.synchronize()
        _require(torch.isposinf(ws_dec.output).all(), "M=0 modified output!")

        # Exact bitwise equality for M in {1, 7, 8, 15, 16, 63, 64}
        for m in (1, 7, 8, 15, 16, 63, 64):
            ws_dec.output.fill_(float("inf"))
            out_m = launch_pair(
                g_dec, a_dec, ws_dec, wire128[:m], ids128[:m], w128[:m], subset, m, cta_limit, l2_bytes
            )
            torch.cuda.synchronize()
            _require(torch.equal(out_m[:m].view(view_dt), ref_m1[:m].view(view_dt)), f"bitwise mismatch {role} M={m}")
            if m < 64:
                _require(torch.isposinf(out_m[m:]).all(), f"wrote past live rows at M={m}")

        # CTA-limit invariance (48, 96, 192, 752)
        for test_cta in (48, 96, 192, 752):
            out_c = launch_pair(g_dec, a_dec, ws_dec, wire128[:16], ids128[:16], w128[:16], subset, 16, test_cta, l2_bytes)
            torch.cuda.synchronize()
            _require(torch.equal(out_c[:16].view(view_dt), ref_m1[:16].view(view_dt)), f"cta_limit={test_cta} broke bitwise invariance")

        # Poison row 0 with NaN (UE8M0=255) on reversed batch M=17 -> rows 1..16 MUST stay bitwise identical!
        wire_rev = wire128[:17].flip(0).clone()
        wire_rev[0, HIDDEN:] = 255  # UE8M0 NaN
        ids_rev = ids128[:17].flip(0).contiguous()
        w_rev = w128[:17].flip(0).contiguous()
        out_rev = launch_pair(g_dec, a_dec, ws_dec, wire_rev, ids_rev, w_rev, subset, 17, cta_limit, l2_bytes)
        torch.cuda.synchronize()
        _require(torch.isnan(out_rev[0]).all(), "NaN poison did not propagate on row 0!")
        _require(torch.equal(out_rev[1:17].view(view_dt), ref_m1[:17].flip(0)[1:17].view(view_dt)), "cross-row NaN bleed!")

        # Chunked 65, 127, 128 on the SAME retained decode workspace via pmul_contract.decode_chunks
        for m in (65, 127, 128):
            chunk_dest = torch.empty((m, HIDDEN), dtype=out_dt, device="cuda")
            for start, length in decode_chunks(m):
                out_ch = launch_pair(
                    g_dec, a_dec, ws_dec,
                    wire128[start : start + length].contiguous(),
                    ids128[start : start + length].contiguous(),
                    w128[start : start + length].contiguous(),
                    subset, length, cta_limit, l2_bytes,
                )
                chunk_dest[start : start + length].copy_(out_ch[:length])
            torch.cuda.synchronize()
            _require(torch.equal(chunk_dest.view(view_dt), ref_m1[:m].view(view_dt)), f"chunked M={m} mismatch!")

        # Prefill schedule (group_rows=64) bitwise identical to M=1 decode!
        ws_pre = LaneWorkspace(role, Schedule.PREFILL, UNITS)
        g_pre, a_pre = progs[(role, Schedule.PREFILL)]
        out_pre = launch_pair(g_pre, a_pre, ws_pre, wire128, ids128, w128, subset, 128, cta_limit, l2_bytes)
        torch.cuda.synchronize()
        _require(torch.equal(out_pre[:128].view(view_dt), ref_m1[:128].view(view_dt)), f"prefill vs decode mismatch {role}")

        # Segments schedule (row-addressed input_rows/output_rows) bitwise identical to M=1 decode!
        ws_seg = LaneWorkspace(role, Schedule.SEGMENTS, UNITS)
        g_seg, a_seg = progs[(role, Schedule.SEGMENTS)]
        in_pool = torch.empty((256, INPUT_ROW_BYTES), dtype=torch.uint8, device="cuda")
        out_pool = torch.empty((256, HIDDEN), dtype=out_dt, device="cuda")
        in_ptrs, out_ptrs = [], []
        for i in range(128):
            slot = 2 * i + (i % 2)
            in_pool[slot].copy_(wire128[i])
            in_ptrs.append(int(in_pool.data_ptr()) + slot * INPUT_ROW_BYTES)
            out_ptrs.append(int(out_pool.data_ptr()) + slot * output_row_bytes(role))
        launch_pair(
            g_seg, a_seg, ws_seg,
            torch.tensor(in_ptrs, dtype=torch.int64, device="cuda"),
            ids128, w128, subset, 128, cta_limit, l2_bytes,
            out_or_rows=torch.tensor(out_ptrs, dtype=torch.int64, device="cuda"),
        )
        torch.cuda.synchronize()
        seg_got = torch.stack([out_pool[2 * i + (i % 2)] for i in range(128)], dim=0)
        _require(torch.equal(seg_got.view(view_dt), ref_m1[:128].view(view_dt)), f"segments vs decode mismatch {role}")

        # E=896 extreme spread & invalid sentinel checks
        ids_spread = torch.arange(64 * TOP_K, dtype=torch.int32, device="cuda").remainder(EXPERTS).view(64, TOP_K)
        launch_pair(g_dec, a_dec, ws_dec, wire128[:64], ids_spread, w128[:64], subset, 64, cta_limit, l2_bytes)
        torch.cuda.synchronize()
        _require(int(ws_dec.group_count.item()) == 896, f"spread group_count={int(ws_dec.group_count.item())} != 896")
        ids_bad = ids128[:16].clone()
        ids_bad[5, 11] = -1
        launch_pair(g_dec, a_dec, ws_dec, wire128[:16], ids_bad, w128[:16], subset, 16, cta_limit, l2_bytes)
        torch.cuda.synchronize()
        _require(
            int(ws_dec.group_count.item()) == -1 and (ws_dec.output[:16] == 0).all(),
            f"negative expert sentinel failed for {role}",
        )

        bitwise_report[role.value] = "BITWISE_EXACT (M=0,1,7,8,15,16,63,64,chunked 65/127/128,prefill,segments,cta_inv,nan_iso)"
        print(f"  {role.value}: {bitwise_report[role.value]}", flush=True)
    results["bitwise_invariance"] = bitwise_report

    print("=== 7. Frozen CUDA Graph Capture & Replay (0 recompiles, 0 replay PyTorch CUDA allocs, graph == eager) ===", flush=True)
    graph_report = {}
    with kernel_resolution_guard("pmul323_graph_qualification"):
        # Prove compiling a new program while frozen fails closed:
        try:
            compile_pmul_a16_aot(Role.SPARK, Schedule.DECODE)
        except KernelResolutionFrozenError:
            pass
        else:
            raise RuntimeError("expected KernelResolutionFrozenError inside frozen guard")
        for role in (Role.RTX, Role.SPARK):
            view_dt = torch.int32 if role is Role.RTX else torch.int16
            ws_g = LaneWorkspace(role, Schedule.DECODE, UNITS)
            g_dec, a_dec = progs[(role, Schedule.DECODE)]
            for m in (1, 16, 64):
                w_in = wire128[:m].contiguous()
                i_in = ids128[:m].contiguous()
                rw_in = w128[:m].contiguous()
                eager_out = launch_pair(g_dec, a_dec, ws_g, w_in, i_in, rw_in, subset, m, cta_limit, l2_bytes)[:m].clone()
                torch.cuda.synchronize()

                # Warmup on capture stream
                cap_stream = torch.cuda.Stream()
                with torch.cuda.stream(cap_stream):
                    launch_pair(g_dec, a_dec, ws_g, w_in, i_in, rw_in, subset, m, cta_limit, l2_bytes)
                cap_stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                ws_g.output.zero_()

                def _capture() -> None:
                    with torch.cuda.graph(graph, stream=cap_stream):
                        launch_pair(g_dec, a_dec, ws_g, w_in, i_in, rw_in, subset, m, cta_limit, l2_bytes)

                cap_alloc = _measure_pytorch_cuda_allocator(_capture)

                def _replay() -> None:
                    for _ in range(3):
                        graph.replay()

                rep_alloc = _measure_pytorch_cuda_allocator(_replay)

                _require(
                    rep_alloc["alloc_count_delta"] == 0
                    and rep_alloc["alloc_bytes_delta"] == 0
                    and rep_alloc["net_live_bytes_delta"] == 0
                    and rep_alloc["active_bytes_peak_delta"] == 0,
                    (
                        f"PyTorch CUDA allocator activity during graph replay ({role.value} M={m}): "
                        f"alloc_count_delta={rep_alloc['alloc_count_delta']}, "
                        f"alloc_bytes_delta={rep_alloc['alloc_bytes_delta']}, "
                        f"net_live_bytes_delta={rep_alloc['net_live_bytes_delta']}, "
                        f"active_bytes_peak_delta={rep_alloc['active_bytes_peak_delta']}"
                    ),
                )
                _require(
                    torch.equal(ws_g.output[:m].view(view_dt), eager_out.view(view_dt)),
                    f"graph != eager {role} M={m}",
                )
                graph_report[f"{role.value}_m{m}"] = {
                    "allocator_scope": "pytorch_cuda_allocator_only",
                    "allocator_note": (
                        "PyTorch CUDA caching allocator counters only; "
                        "allocations outside torch.cuda are not traced."
                    ),
                    "pytorch_cuda_allocator_capture_alloc_count_delta": cap_alloc["alloc_count_delta"],
                    "pytorch_cuda_allocator_capture_alloc_bytes_delta": cap_alloc["alloc_bytes_delta"],
                    "pytorch_cuda_allocator_capture_net_live_bytes_delta": cap_alloc["net_live_bytes_delta"],
                    "pytorch_cuda_allocator_capture_active_bytes_peak": cap_alloc["active_bytes_peak"],
                    "pytorch_cuda_allocator_capture_active_bytes_peak_delta": cap_alloc["active_bytes_peak_delta"],
                    "pytorch_cuda_allocator_replay_alloc_count_delta": rep_alloc["alloc_count_delta"],
                    "pytorch_cuda_allocator_replay_alloc_bytes_delta": rep_alloc["alloc_bytes_delta"],
                    "pytorch_cuda_allocator_replay_net_live_bytes_delta": rep_alloc["net_live_bytes_delta"],
                    "pytorch_cuda_allocator_replay_active_bytes_peak": rep_alloc["active_bytes_peak"],
                    "pytorch_cuda_allocator_replay_active_bytes_peak_delta": rep_alloc["active_bytes_peak_delta"],
                    "bitwise_match": True,
                }
    print(f"  Frozen graph capture/replay PASS: {graph_report}", flush=True)
    results["cuda_graph"] = graph_report

    print("=== 8. Warmed SM121 Row Curves (Spark BF16 TP6 U=4 & RTX F32 TP2 U=12) ===", flush=True)
    del subset
    torch.cuda.empty_cache()

    # Build a fast realistic 896-expert resident rank arena for TP6 (U=4, ~300 MiB/layer)
    # and TP2 (U=12, ~900 MiB/layer) using real Layer-001 K1.5 bytes!
    idx = SafeFile(snapshot / "experts/exlr8-layer-001.index.safetensors")
    k1p5_path = snapshot / "experts/exlr8-layer-001.k1p5.safetensors"
    signs_in_t = torch.from_numpy(idx.array("signs.in")).cuda()
    signs_out_t = torch.from_numpy(idx.array("signs.out")).cuda()
    ch_all = [
        torch.from_numpy(idx.array("k1p5.gate.svh")).cuda(),
        torch.from_numpy(idx.array("k1p5.up.svh")).cuda(),
        torch.from_numpy(idx.array("k1p5.down.suh")).cuda(),
    ]
    blk_all = [
        torch.from_numpy(idx.array("k1p5.gate.su_block")).cuda(),
        torch.from_numpy(idx.array("k1p5.up.su_block")).cuda(),
        torch.from_numpy(idx.array("k1p5.down.sv_block")).cuda(),
    ]

    # Load all 896 experts' TP6 rank-0 units (4 units/expert x 3 projs x 86016 B = ~924 MiB)
    # from real Layer-001 file (contiguous per-expert real slices)!
    index_arr = idx.array("k1p5.index")
    bench_curves = {}
    for label, role, world, ul_target in (
        ("spark_tp6_u4", Role.SPARK, 6, 4),
        ("rtx_tp2_u12", Role.RTX, 2, 12),
    ):
        # Allocate exact rank payload buffer [896, ul_target, 3, 86016] u8
        # Populate with real Layer-001 K1.5 bytes (read 64 real experts and tile across 896
        # in distinct device memory so EVERY expert has distinct DRAM addresses -> honest DRAM traffic!).
        sample_e = 64
        sample_buf = np.empty((sample_e, ul_target, 3, UNIT_BYTES), dtype=np.uint8)
        with k1p5_path.open("rb") as f:
            for e in range(sample_e):
                owned = [u for u in range(UNITS) if (24 * e + u + 1) % world == 0]
                _require(len(owned) == ul_target, f"expected {ul_target} owned units for e={e}, got {len(owned)}")
                for ui, u in enumerate(owned):
                    for p in range(3):
                        off, length = map(int, index_arr[e, p, u])
                        f.seek(off)
                        sample_buf[e, ui, p] = np.frombuffer(f.read(length), dtype=np.uint8)
        # Replicate into 896 distinct DRAM experts (each expert has its own distinct physical address!)
        full_payload = torch.empty((EXPERTS, ul_target, 3, UNIT_BYTES), dtype=torch.uint8, device="cuda")
        sample_t = torch.from_numpy(sample_buf).cuda()
        for base_e in range(0, EXPERTS, sample_e):
            n_e = min(sample_e, EXPERTS - base_e)
            full_payload[base_e : base_e + n_e].copy_(sample_t[:n_e])
        del sample_t, sample_buf

        p_base = int(full_payload.data_ptr())
        c_bases = [int(t.data_ptr()) for t in ch_all]
        b_bases = [int(t.data_ptr()) for t in blk_all]
        ptrs = np.zeros((EXPERTS, UNITS, 3, 3), dtype=np.int64)
        uc = np.full((EXPERTS,), ul_target, dtype=np.int32)
        um = np.zeros((EXPERTS, UNITS), dtype=np.int32)
        for e in range(EXPERTS):
            owned = [u for u in range(UNITS) if (24 * e + u + 1) % world == 0]
            for ui, u in enumerate(owned):
                um[e, ui] = u
                for p in range(3):
                    ptrs[e, u, p, 0] = p_base + ((e * ul_target + ui) * 3 + p) * UNIT_BYTES
                    ptrs[e, u, p, 1] = c_bases[p] + (e * INTERMEDIATE + u * 128) * 2
                    ptrs[e, u, p, 2] = b_bases[p] + (e * K_BLOCKS) * 2

        ptrs_t = torch.from_numpy(ptrs).cuda()
        uc_t = torch.from_numpy(uc).cuda()
        um_t = torch.from_numpy(um).cuda()

        ws_dec = LaneWorkspace(role, Schedule.DECODE, ul_target)
        ws_pre = LaneWorkspace(role, Schedule.PREFILL, ul_target)
        g_dec, a_dec = progs[(role, Schedule.DECODE)]
        g_pre, a_pre = progs[(role, Schedule.PREFILL)]

        # Prebuild 4096 rows of FP8 K32 input + uniform random routes over 0..895
        wire4096 = torch.from_numpy(fp8_k32_encode(rng.standard_normal((4096, HIDDEN)).astype(np.float32))).cuda()
        # Generate distinct top-16 experts per token (no repeats within a row, uniform over 896)
        ids4096_np = np.empty((4096, TOP_K), dtype=np.int32)
        for r in range(4096):
            ids4096_np[r] = rng.choice(EXPERTS, size=TOP_K, replace=False)
        ids4096 = torch.from_numpy(ids4096_np).cuda()
        w4096 = torch.full((4096, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device="cuda")

        curve_rows = []
        for m in (1, 8, 64, 256, 2048, 2752, 4096):
            is_dec = m <= 64
            ws = ws_dec if is_dec else ws_pre
            gp, ap = (g_dec, a_dec) if is_dec else (g_pre, a_pre)
            x_m, ids_m, w_m = wire4096[:m], ids4096[:m], w4096[:m]
            uniq_e = int(len(np.unique(ids4096_np[:m])))
            weight_bytes_floor = uniq_e * ul_target * 3 * UNIT_BYTES

            def run_group():
                gp.launch(
                    ids_m, x_m, signs_in_t, ws.group_expert, ws.route_slots,
                    ws.group_count, ws.activation, scalars=(m, cta_limit),
                )

            def run_a16():
                ap.launch(
                    ws.activation, ptrs_t, ws.group_expert, ws.route_slots, ws.group_count,
                    uc_t, um_t, w_m, ws.intermediate, ws.fc2, signs_out_t, ws.output,
                    scalars=(m, cta_limit, ul_target, l2_bytes),
                )

            # Warmup (excluded)
            for _ in range(5):
                run_group()
                run_a16()
            torch.cuda.synchronize()

            reps = 20 if m <= 256 else 7
            t_grp, t_a16, t_tot = [], [], []
            for _ in range(reps):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                e0.record()
                run_group()
                e1.record()
                run_a16()
                e2.record()
                torch.cuda.synchronize()
                t_grp.append(e0.elapsed_time(e1) * 1000.0)
                t_a16.append(e1.elapsed_time(e2) * 1000.0)
                t_tot.append(e0.elapsed_time(e2) * 1000.0)

            med_grp = float(np.median(t_grp))
            med_a16 = float(np.median(t_a16))
            med_tot = float(np.median(t_tot))
            # GB10 LPDDR5x empirical ceiling ~273 GB/s
            floor_us_273gbs = (weight_bytes_floor / 273e9) * 1e6
            eff_gbs = (weight_bytes_floor / (med_a16 * 1e-6)) / 1e9
            us_per_routed_row = med_tot / (m * TOP_K)
            rec = {
                "M": m,
                "schedule": "decode" if is_dec else "prefill",
                "unique_experts": uniq_e,
                "groups": int(ws.group_count.item()),
                "group_us": round(med_grp, 2),
                "a16_us": round(med_a16, 2),
                "total_us": round(med_tot, 2),
                "us_per_routed_row": round(us_per_routed_row, 4),
                "weight_read_mib": round(weight_bytes_floor / (1024 * 1024), 2),
                "eff_weight_gbs": round(eff_gbs, 2),
                "dram_floor_us_273gbs": round(floor_us_273gbs, 2),
            }
            curve_rows.append(rec)
            print(
                f"  [{label}] M={m:4d} ({rec['schedule']:7s}) uniqE={uniq_e:3d} grp={rec['groups']:4d}: "
                f"group={med_grp:7.1f}us  a16={med_a16:8.1f}us  tot={med_tot:8.1f}us  "
                f"({us_per_routed_row:.3f} us/route, eff={eff_gbs:5.1f} GB/s, 273GB/s floor={floor_us_273gbs:6.1f}us)",
                flush=True,
            )
        bench_curves[label] = curve_rows
        del full_payload, ptrs_t, uc_t, um_t, ws_dec, ws_pre
        torch.cuda.empty_cache()

    results["row_curves"] = bench_curves
    results["elapsed_s"] = round(time.time() - t0, 2)
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"=== ALL QUALIFICATION CHECKS PASSED in {results['elapsed_s']}s ===", flush=True)
    return results


def main() -> None:
    _require_non_optimized()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path(DEFAULT_SNAPSHOT))
    parser.add_argument("--sanitizer", action="store_true")
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args()

    _require(torch.cuda.is_available(), "CUDA GPU required")
    props = torch.cuda.get_device_properties(0)
    sm_count = int(props.multi_processor_count)
    l2_bytes = int(getattr(props, "L2_cache_size", 24 << 20))
    print(f"GPU: {props.name} cc={torch.cuda.get_device_capability(0)} SMs={sm_count} L2={l2_bytes // (1024*1024)} MiB", flush=True)

    if args.sanitizer:
        run_sanitizer_suite(args.snapshot, sm_count, l2_bytes)
    else:
        run_full_qualification(args.snapshot, sm_count, l2_bytes, args.report_json)


if __name__ == "__main__":
    main()
