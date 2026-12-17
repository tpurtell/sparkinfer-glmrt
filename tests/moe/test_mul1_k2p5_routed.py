"""Oracle, graph-replay, Int64-offset, and spill tests for EXL3 half-rate MUL1 K=2.5 (bits=25).

Verifies cooperative A16 native ``KA=2, MASK=0xAAAA`` (40 int16 = 20 u32 = 80 B/tile,
640-bit ring, ``0x83DCD12D`` MUL1 formula) against a kernel-independent Torch implementation
matching GPTQModel's ``reconstruct_frac_torch(packed, ka=2, mask=0xAAAA)`` bit-for-bit, across:
  - All 32 ring lanes including wrap-around boundaries (lane 0 word 19 -> word 0, lane 31 s2=0)
  - Real Mia DS4.1 checkpoint bytes (when snapshot shard 00001 is present on disk)
  - Clean separation of ``(MUL1, 25)`` vs ``(FITQ, 25)`` and native V4.1 WS/A8 admission
  - Single-tier uniform MUL1 K=2.5 (``run_w4a16_moe``) and mixed-tier ``[25, 3]`` (both mixed
    K2.5/K3 and empty-tier K2.5-only matching Mia MAX)
  - DeepSeek V4.1 routed geometry (``H=5120, I=2304`` TP1 and ``I=1152`` TP2, ``E=384, k=6``,
    ``swiglu_limit=10.0``) across decode (``m=1,4,16,64``) and prefill (``m=256,1024``)
  - Frozen CUDA graph capture/replay with zero recompile, zero replay allocation, and bitwise
    decode batch invariance
  - Big-offset ``> 2 GiB`` Int64 weight addressing and ``cuobjdump`` zero-spill verification
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import types

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Int32, Uint32
import numpy as np
import pytest
import torch

from b12x._lib.intrinsics import (
    packed_dequant_trellis_mul1_k2p5_to_half2x4,
    trellis_k2p5_windows_u32x2,
)
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16.host import (
    make_w4a16_packed_buffers,
    max_packed_route_slots,
)
from b12x.moe._shared.kernels.w4a16.kernel import (
    W4A16FusedMoeKernel,
    W4A16GemmKernel,
    run_w4a16_moe,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    W4A16MixedTrellisKernel,
    _compact_trellis_layout,
    _normalize_mixed_trellis_format,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
    warmup_mixed_trellis_route_pack,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import W4A16MixedTrellisWSKernel
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from b12x.moe._shared.trellis_codebooks import (
    FITQ,
    FITQ_T2P5_BITS,
    MCG,
    MUL1,
    MUL1_K2P5_BITS,
    MUL1_MULTIPLIER,
    SQG_E4M3,
    SQG_FP16,
    trellis_tile_bytes,
    trellis_tile_u32,
    validate_codebook_bits,
)
from tests._reference.native_trellis import Reference


_MIA_SHARD01 = Path(
    "/mnt/sparknest/hf-home/hub/"
    "models--Mia-AiLab--DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000/"
    "snapshots/49a6c3634382ef9d707419d9491aefce83f7256e/"
    "model-00001-of-00041.safetensors"
)


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    return major == 12 and minor in (0, 1)


def _require_sm12x() -> torch.device:
    if not _sm12x_available():
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


# ---------------------------------------------------------------------------
# Independent Torch oracle verbatim matching GPTQModel reconstruct_frac_torch
# ---------------------------------------------------------------------------


def _unpack_trellis_frac_torch(
    packed: torch.Tensor,
    ka: int = 2,
    mask: int = 0xAAAA,
) -> torch.Tensor:
    assert ka == 2 and mask == 0xAAAA
    assert packed.ndim == 3 and packed.dtype == torch.int16 and packed.shape[2] == 40
    device = packed.device
    nw = 20
    ring_bits = 640
    pair_bits = 5
    idx = torch.arange(256, device=device, dtype=torch.int64)
    s_end = (idx >> 1) * pair_bits + torch.where((idx & 1) == 0, ka, pair_bits)
    rows, cols, _ = packed.shape
    words16 = packed.to(torch.int64) & 0xFFFF
    pairs = words16.reshape(rows, cols, nw, 2)
    u32 = (pairs[..., 1] << 16) | pairs[..., 0]
    starts = (s_end - 16) % ring_bits
    wi = starts >> 5
    wn = (wi + 1) % nw
    o = starts & 31
    a = u32[..., wi]
    b = u32[..., wn]
    in_one = (a >> (16 - o).clamp_min(0)) & 0xFFFF
    split_shift = (o - 16).clamp_min(0)
    hi_bits = (a & ((1 << (32 - o).clamp(1, 31)) - 1)) << split_shift
    lo_bits = b >> (48 - o).clamp_max(31)
    codes = torch.where(o <= 16, in_one, (hi_bits | lo_bits) & 0xFFFF)
    return codes.to(torch.uint16).view(torch.int16).contiguous()


def _decode_mul1_lut_torch(device: torch.device) -> torch.Tensor:
    states = torch.arange(65536, dtype=torch.int64, device=device)
    raw = (states * 0x83DCD12D) & 0xFFFFFFFF
    byte_sum = (
        (raw & 0xFF)
        + ((raw >> 8) & 0xFF)
        + ((raw >> 16) & 0xFF)
        + ((raw >> 24) & 0xFF)
    )
    acc = (byte_sum + 0x6400).to(torch.uint16).view(torch.float16).to(torch.float64)
    scale = struct.unpack("<e", struct.pack("<H", 0x1EEE))[0]
    bias = struct.unpack("<e", struct.pack("<H", 0xC931))[0]
    return (acc * scale + bias).to(torch.float16).contiguous()


def reconstruct_frac_torch(
    packed: torch.Tensor,
    ka: int = 2,
    mask: int = 0xAAAA,
) -> torch.Tensor:
    """Exact copy of GPTQModel ``reconstruct_frac_torch(packed, ka=2, mask=0xAAAA)``."""
    codes = _unpack_trellis_frac_torch(packed, ka=ka, mask=mask).to(torch.int64) & 0xFFFF
    lut = _decode_mul1_lut_torch(packed.device)
    decoded = lut[codes]  # [rows, cols, 256], float16
    rows, cols, _ = decoded.shape
    return (
        decoded.reshape(rows, cols, 8, 4, 2, 2, 2)
        .permute(0, 5, 3, 6, 1, 4, 2)
        .reshape(rows * 16, cols * 16)
        .contiguous()
    )


def _had128_matrix_f64() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(7):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return h * (1.0 / (128.0 ** 0.5))


_H128_F64 = _had128_matrix_f64()


def _had128_apply_f64(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    return (x.reshape(-1, 128) @ _H128_F64).reshape(orig)


def _reconstruct_projection_f16(trellis_i16: torch.Tensor, bits: int) -> torch.Tensor:
    """Decode ``[K/16, N/16, 2*tile_u32]`` int16 trellis tensor to FP16 ``[K, N]`` on CPU."""
    cpu = trellis_i16.detach().cpu().contiguous()
    if bits == MUL1_K2P5_BITS:
        return reconstruct_frac_torch(cpu, ka=2, mask=0xAAAA)
    k16, n16, words = cpu.shape
    assert words == 2 * trellis_tile_u32(bits)
    tiles = Reference("mul1").decode_tiles(cpu.numpy().tobytes(), bits)
    dense = (
        tiles.astype(np.float16)
        .reshape(k16, n16, 16, 16)
        .transpose(0, 2, 1, 3)
        .reshape(k16 * 16, n16 * 16)
        .copy()
    )
    return torch.from_numpy(dense)


def _reference_moe_f64(
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_w_f16: list[torch.Tensor],
    up_w_f16: list[torch.Tensor],
    down_w_f16: list[torch.Tensor],
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    inter_rot: torch.Tensor,
    down_svh: torch.Tensor,
    *,
    swiglu_limit: float | None = 10.0,
) -> torch.Tensor:
    """Independent FP64 MoE reference (vectorized by expert) over reconstructed EXL3 MUL1 projections."""
    m, hidden = x_bf16.shape
    inter = gate_w_f16[0].shape[1]
    x_f64 = x_bf16.detach().cpu().to(torch.float64)
    ids_cpu = topk_ids.detach().cpu()
    wts_cpu = topk_weights.detach().cpu().to(torch.float64)
    g_suh = gate_suh.detach().cpu().to(torch.float64)
    u_suh = up_suh.detach().cpu().to(torch.float64)
    irot = inter_rot.detach().cpu().to(torch.float64)
    d_svh = down_svh.detach().cpu().to(torch.float64)

    out = torch.zeros((m, hidden), dtype=torch.float64)
    for e in range(len(gate_w_f16)):
        mask = ids_cpu == e
        if not bool(mask.any()):
            continue
        rows_idx, slots_idx = mask.nonzero(as_tuple=True)
        xr = x_f64[rows_idx]
        xg = _had128_apply_f64(xr * g_suh[e])
        xu = _had128_apply_f64(xr * u_suh[e])
        g_pre = xg @ gate_w_f16[e].to(torch.float64)
        u_pre = xu @ up_w_f16[e].to(torch.float64)
        g_rot = _had128_apply_f64(g_pre) * irot[e, :inter]
        u_rot = _had128_apply_f64(u_pre) * irot[e, inter : 2 * inter]
        if swiglu_limit is not None:
            lim = float(swiglu_limit)
            g_rot = torch.clamp(g_rot, max=lim)
            u_rot = torch.clamp(u_rot, min=-lim, max=lim)
        act = g_rot * torch.sigmoid(g_rot) * u_rot
        act_in = _had128_apply_f64(act * irot[e, 2 * inter : 3 * inter])
        d_pre = act_in @ down_w_f16[e].to(torch.float64)
        d_out = _had128_apply_f64(d_pre) * d_svh[e]
        out.index_add_(0, rows_idx, d_out * wts_cpu[rows_idx, slots_idx].unsqueeze(1))
    return out.to(torch.float32)


def _make_projection_bundle(
    k: int,
    n: int,
    bits: int,
    *,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tile_i16 = 2 * trellis_tile_u32(bits)
    trellis_np = rng.integers(
        -32768, 32768, size=(k // 16, n // 16, tile_i16), dtype=np.int16
    )
    suh_np = (0.75 + 0.5 * rng.random(k)) * rng.choice(np.array([-1.0, 1.0]), size=k)
    svh_np = (0.75 + 0.5 * rng.random(n)) * rng.choice(np.array([-1.0, 1.0]), size=n)
    return (
        torch.from_numpy(trellis_np).to(device=device),
        torch.from_numpy(suh_np.astype(np.float16)).to(device=device),
        torch.from_numpy(svh_np.astype(np.float16)).to(device=device),
    )


def _build_mixed_fixture(
    *,
    hidden: int,
    intermediate: int,
    num_experts: int,
    tier_bits: tuple[int, int],
    gate_tiers: tuple[int, ...],
    up_tiers: tuple[int, ...],
    down_tiers: tuple[int, ...],
    tile_config: tuple[int, int, int, int],
    device: torch.device,
    seed: int,
    route_num_experts: int | None = None,
    decode_dense: bool = True,
):
    """Build two-tier MUL1 fixture supporting both mixed and empty-tier layouts."""
    rng = np.random.default_rng(seed)
    t0_bits, t1_bits = tier_bits
    gate_t = []
    up_t = []
    down_t = []
    g_suhs = []
    u_suhs = []
    g_svhs = []
    u_svhs = []
    d_suhs = []
    d_svhs = []
    gate_dense: list[torch.Tensor] = []
    up_dense: list[torch.Tensor] = []
    down_dense: list[torch.Tensor] = []

    for e in range(num_experts):
        gb = tier_bits[gate_tiers[e]]
        ub = tier_bits[up_tiers[e]]
        db = tier_bits[down_tiers[e]]
        gt, gsuh, gsvh = _make_projection_bundle(hidden, intermediate, gb, rng=rng, device=device)
        ut, usuh, usvh = _make_projection_bundle(hidden, intermediate, ub, rng=rng, device=device)
        dt, dsuh, dsvh = _make_projection_bundle(intermediate, hidden, db, rng=rng, device=device)
        gate_t.append(gt)
        up_t.append(ut)
        down_t.append(dt)
        g_suhs.append(gsuh)
        u_suhs.append(usuh)
        g_svhs.append(gsvh)
        u_svhs.append(usvh)
        d_suhs.append(dsuh)
        d_svhs.append(dsvh)
        if decode_dense:
            gate_dense.append(_reconstruct_projection_f16(gt, gb))
            up_dense.append(_reconstruct_projection_f16(ut, ub))
            down_dense.append(_reconstruct_projection_f16(dt, db))

    tier_objs = []
    tier_slot_counts = []
    gate_counts = []
    up_counts = []
    for tid, b in enumerate((t0_bits, t1_bits)):
        g_idx = [e for e in range(num_experts) if gate_tiers[e] == tid]
        u_idx = [e for e in range(num_experts) if up_tiers[e] == tid]
        d_idx = [e for e in range(num_experts) if down_tiers[e] == tid]
        slots = max(len(g_idx), len(u_idx), len(d_idx), 1)
        tier_slot_counts.append(slots)
        gate_counts.append(len(g_idx))
        up_counts.append(len(u_idx))
        tile_i16 = 2 * trellis_tile_u32(b)
        if g_idx or u_idx:
            planes = [gate_t[e] for e in g_idx] + [up_t[e] for e in u_idx]
            w13_flat = torch.stack(planes, dim=0).contiguous().view(torch.int32).reshape(-1)
        else:
            w13_flat = torch.zeros(
                (1, hidden // 16, intermediate // 16, tile_i16),
                dtype=torch.int16,
                device=device,
            ).view(torch.int32).reshape(-1)
        if d_idx:
            w2_i16 = torch.stack([down_t[e] for e in d_idx], dim=0).contiguous()
        else:
            w2_i16 = torch.zeros(
                (1, intermediate // 16, hidden // 16, tile_i16),
                dtype=torch.int16,
                device=device,
            )
        shell = prepare_trellis256_moe_weights(
            hidden_size=hidden,
            intermediate_size=intermediate,
            num_experts=slots,
            activation="silu",
            fc1_tile_n=tile_config[1],
            fc2_tile_n=tile_config[3],
            device=device,
            seed=seed + tid,
            params_dtype=torch.float16,
            w13_layout="trellis_t256_proj",
            trellis_bits=b,
            mul1=MUL1_MULTIPLIER,
            tile_config=tile_config,
        )
        prepared = replace(
            shell,
            w13=w13_flat,
            w2=w2_i16.view(torch.int32).reshape(-1),
            w2_global_scale=torch.ones(
                (max(len(d_idx), 1),), dtype=torch.float32, device=device
            ),
        )
        tier_objs.append(prepared)

    total_slots = sum(tier_slot_counts)

    def _pad_rows(rows: list[torch.Tensor]) -> torch.Tensor:
        t = torch.stack(rows, dim=0).contiguous()
        if t.shape[0] < total_slots:
            pad = torch.ones(
                (total_slots - t.shape[0], *t.shape[1:]),
                dtype=t.dtype,
                device=t.device,
            )
            t = torch.cat((t, pad), dim=0).contiguous()
        return t

    gate_suh_t = _pad_rows(g_suhs)
    up_suh_t = _pad_rows(u_suhs)
    down_svh_t = _pad_rows(d_svhs)
    inter_t = torch.cat(
        (
            _pad_rows(g_svhs),
            _pad_rows(u_svhs),
            _pad_rows(d_suhs),
        ),
        dim=1,
    ).contiguous()
    rotations = MixedTrellisRotations(
        intermediate=inter_t,
        gate_suh=gate_suh_t,
        up_suh=up_suh_t,
        down_svh=down_svh_t,
    )
    mapping, descriptor = build_projection_tiered_maps(
        gate_tiers,
        up_tiers,
        down_tiers,
        tier_slots=(tier_slot_counts[0], tier_slot_counts[1]),
        device=device,
    )
    if route_num_experts is not None and route_num_experts > num_experts:
        padded_map = torch.full(
            (route_num_experts,), -1, dtype=torch.int32, device=device
        )
        padded_map[:num_experts].copy_(mapping)
        mapping = padded_map
    return (
        tuple(tier_objs),
        mapping,
        descriptor,
        rotations,
        tuple(tier_slot_counts),
        tuple(gate_counts),
        tuple(up_counts),
        gate_dense,
        up_dense,
        down_dense,
    )


# ---------------------------------------------------------------------------
# 1. CPU contract, registry separation, resident WS/A8 admission
# ---------------------------------------------------------------------------


def test_mul1_k2p5_registry_and_resident_contract_on_cpu() -> None:
    """MUL1 supports resident V4.1 WS in both precisions, FITQ stays cooperative."""
    assert MUL1_K2P5_BITS == 25
    assert FITQ_T2P5_BITS == 25
    assert trellis_tile_u32(MUL1_K2P5_BITS) == 20
    assert trellis_tile_bytes(MUL1_K2P5_BITS) == 80

    validate_codebook_bits(MUL1, MUL1_K2P5_BITS)
    validate_codebook_bits(FITQ, FITQ_T2P5_BITS)
    for other_cb in (MCG, SQG_E4M3, SQG_FP16):
        with pytest.raises(ValueError):
            validate_codebook_bits(other_cb, 25)

    assert _normalize_mixed_trellis_format("mul1", (25, 3)) == ("mul1", (25, 3))
    assert _normalize_mixed_trellis_format(MUL1_MULTIPLIER, (3, 25)) == ("mul1", (3, 25))
    assert _normalize_mixed_trellis_format("fitq", (25, 3)) == ("fitq", (25, 3))
    with pytest.raises(ValueError):
        _normalize_mixed_trellis_format("mcg", (25, 3))

    def make_moe(num_experts: int, bits: int, codebook: str, block_m: int = 8):
        return W4A16FusedMoeKernel(
            size_m=64,
            hidden_size=5120,
            intermediate_size=1152,
            num_experts=num_experts,
            top_k=6,
            activation="silu",
            swiglu_limit=10.0,
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            fc1_tile_n=128,
            fc1_tile_k=64,
            fc2_tile_n=128,
            fc2_tile_k=64,
            moe_block_size=block_m,
            max_m_blocks=16,
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=bits,
            trellis_codebook=codebook,
            mixed_fitq_row_scales=(codebook == FITQ),
            intermediate_rotation=True,
            full_rotation=True,
            rotation_input_dtype="bf16",
            workspace_sms=48,
            schedule_whole_tiles=True,
        )

    mul1_coop = W4A16MixedTrellisKernel(
        driver=make_moe(4, 25, "mul1", block_m=8),
        tier0=make_moe(2, 25, "mul1", block_m=8),
        tier1=make_moe(2, 3, "mul1", block_m=8),
    )
    fitq_coop = W4A16MixedTrellisKernel(
        driver=make_moe(4, 25, "fitq", block_m=8),
        tier0=make_moe(2, 25, "fitq", block_m=8),
        tier1=make_moe(2, 3, "fitq", block_m=8),
    )
    assert mul1_coop.tier0.trellis_tile_u32 == 20
    assert mul1_coop.tier1.trellis_tile_u32 == 24
    assert mul1_coop.__cache_key__ != fitq_coop.__cache_key__

    for precision in ("a16", "a8"):
        ws = W4A16MixedTrellisWSKernel(
            driver=make_moe(4, 25, "mul1", block_m=32),
            tier0=make_moe(2, 25, "mul1", block_m=32),
            tier1=make_moe(2, 3, "mul1", block_m=32),
            max_shared_mem=101376,
            prerotate=False,
            ws_tile_n=(192, 256),
            activations=precision,
        )
        assert ws.ws_bits == (25, 3)
        assert ws.ws_max_tile_bytes == 96
        assert ws.ws_bc_slot == 4 * (256 // 16) * 96
        assert ws.__cache_key__ != mul1_coop.__cache_key__
    with pytest.raises(ValueError, match="fitq t2p5"):
        W4A16MixedTrellisWSKernel(
            driver=make_moe(4, 25, "fitq", block_m=64),
            tier0=make_moe(2, 25, "fitq", block_m=64),
            tier1=make_moe(2, 3, "fitq", block_m=64),
            max_shared_mem=101376,
            prerotate=False,
        )

    # Reject non-resident payloads, reversed widths and other families before CUDA.
    base_kwargs = dict(
        size_m=256,
        hidden_size=5120,
        intermediate_size=1152,
        tier0_num_experts=2,
        tier1_num_experts=2,
        top_k=6,
        max_m_blocks=16,
        sms=48,
        max_shared_mem=101376,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=25,
        tier1_bits=3,
        trellis_codebook="mul1",
        moe_block_size=64,
    )
    for precision in ("a16", "a8"):
        for invalid in (
            dict(hidden_size=4096), dict(top_k=8), dict(intermediate_size=1024),
            dict(tier0_bits=3, tier1_bits=25), dict(compact_weights=True),
        ):
            with pytest.raises(ValueError, match="mul1 k2p5|compact"):
                compile_mixed_trellis(
                    **(base_kwargs | invalid), warp_specialized=True, activations=precision
                )
        with pytest.raises(ValueError, match="fitq t2p5"):
            compile_mixed_trellis(
                **(base_kwargs | dict(trellis_codebook="fitq")),
                warp_specialized=True, activations=precision,
            )

    # MCG still rejects key 25 in W4A16GemmKernel.
    with pytest.raises(ValueError, match="trellis_t256 bits must be one of"):
        W4A16GemmKernel(
            size_m=8,
            size_n=128,
            size_k=128,
            num_experts=1,
            top_k=1,
            mul_topk_weights=False,
            tile_n=128,
            tile_k=64,
            moe_block_size=8,
            max_m_blocks=1,
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="packed",
            trellis_bits=25,
            trellis_codebook="mcg",
        )


class _CpuInt32(int):
    """Scalar int32 shim so ``W4A16GemmKernel._trellis256_lane_geom_k2p5`` executes verbatim on CPU."""

    def __new__(cls, value: int) -> "_CpuInt32":
        return super().__new__(cls, int(value))

    def to(self, _dtype) -> "_CpuInt32":
        return self

    def __add__(self, other: int) -> "_CpuInt32":
        return _CpuInt32(int(self) + int(other))

    def __radd__(self, other: int) -> "_CpuInt32":
        return _CpuInt32(int(other) + int(self))

    def __sub__(self, other: int) -> "_CpuInt32":
        return _CpuInt32(int(self) - int(other))

    def __rsub__(self, other: int) -> "_CpuInt32":
        return _CpuInt32(int(other) - int(self))

    def __mul__(self, other: int) -> "_CpuInt32":
        return _CpuInt32(int(self) * int(other))

    def __rmul__(self, other: int) -> "_CpuInt32":
        return _CpuInt32(int(other) * int(self))

    def __rshift__(self, other: int) -> "_CpuInt32":
        return _CpuInt32(int(self) >> int(other))

    def __ge__(self, other: int) -> "_CpuInt32":
        return _CpuInt32(1 if int(self) >= int(other) else 0)


def _eval_kernel_lane_geom_k2p5_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[int, int, int]]:
    """Execute the actual ``W4A16GemmKernel._trellis256_lane_geom_k2p5`` body on CPU for lanes 0..31."""
    from b12x.moe._shared.kernels.w4a16 import kernel as kernel_mod

    monkeypatch.setattr(kernel_mod, "Int32", _CpuInt32)
    fn = W4A16GemmKernel._trellis256_lane_geom_k2p5.__wrapped__
    return [tuple(int(v) for v in fn(None, _CpuInt32(lane))) for lane in range(32)]


def _capture_k2p5_emitted_ptx(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """Invoke the real K=2.5 intrinsics on CPU and capture the exact PTX strings passed to LLVM."""
    import b12x._lib.intrinsics as intr

    captured: list[tuple[str, str]] = []

    class _DummyScalar:
        def __init__(self, val):
            self.val = val

        def ir_value(self, *, loc=None, ip=None):
            return self.val

    class _DummyStructType:
        @staticmethod
        def get_literal(items):
            return ("struct", len(items))

    class _DummyAsmDialect:
        AD_ATT = "AD_ATT"

    def _inline_asm(_ret_ty, _args, asm_str, constraints, **_kwargs):
        captured.append((str(asm_str), str(constraints)))
        return ("asm_result", len(captured) - 1)

    def _extractvalue(_ty, val, idx, **_kwargs):
        return (val, tuple(idx))

    fake_llvm = types.SimpleNamespace(
        StructType=_DummyStructType,
        AsmDialect=_DummyAsmDialect,
        inline_asm=_inline_asm,
        extractvalue=_extractvalue,
    )
    fake_t = types.SimpleNamespace(i32=lambda: "i32")

    monkeypatch.setattr(intr, "llvm", fake_llvm)
    monkeypatch.setattr(intr, "T", fake_t)
    monkeypatch.setattr(intr, "Uint32", _DummyScalar)

    intr.trellis_k2p5_windows_u32x2.__wrapped__(0, 0, 0)
    intr.packed_dequant_trellis_mul1_k2p5_to_half2x4.__wrapped__(0, 0)
    assert len(captured) == 2
    assert captured[0][1] == "=r,=r,r,r,r"
    assert captured[1][1] == "=r,=r,=r,=r,r,r"
    return captured[0][0], captured[1][0]


def _ptx_prmt(a: np.ndarray, b: np.ndarray, sel: int) -> np.ndarray:
    by = [(a >> np.uint64(8 * i)) & np.uint64(0xFF) for i in range(4)] + [
        (b >> np.uint64(8 * i)) & np.uint64(0xFF) for i in range(4)
    ]
    out = np.zeros_like(a, dtype=np.uint64)
    for i in range(4):
        idx = (sel >> (4 * i)) & 0xF
        assert idx < 8, f"Unsupported prmt nibble {idx}"
        out |= by[idx] << np.uint64(8 * i)
    return out


def _emulate_ptx_u32(asm: str, env: dict[str, np.ndarray | np.uint64]) -> dict[str, np.ndarray]:
    """Emulate the emitted PTX text for K=2.5 window extraction and MUL1 decode."""
    mask32 = np.uint64(0xFFFFFFFF)
    state: dict[str, np.ndarray] = {k: np.asarray(v, dtype=np.uint64) for k, v in env.items()}
    clean = re.sub(r"//.*", "", asm).replace("{", "").replace("}", "")
    for stmt in clean.split(";"):
        stmt = stmt.strip()
        if not stmt or stmt.startswith(".reg"):
            continue
        op, rest = stmt.split(None, 1)
        args = [tok.strip() for tok in rest.split(",")]

        def _val(tok: str) -> np.ndarray:
            if tok in state:
                return state[tok]
            return np.asarray(np.uint64(int(tok, 0)), dtype=np.uint64)

        if op == "mov.b32":
            res = _val(args[1]) & mask32
        elif op == "and.b32":
            res = (_val(args[1]) & _val(args[2])) & mask32
        elif op == "shr.u32":
            res = (_val(args[1]) >> np.minimum(_val(args[2]), np.uint64(63))) & mask32
        elif op == "shf.r.wrap.b32":
            # PTX shf.r.wrap.b32 d, a, b, c forms concat(b:a) >> (c & 31)
            lo = _val(args[1]) & mask32
            hi = _val(args[2]) & mask32
            sh = _val(args[3]) & np.uint64(31)
            res = (((hi << np.uint64(32)) | lo) >> sh) & mask32
        elif op == "mul.lo.u32":
            res = (_val(args[1]) * _val(args[2])) & mask32
        elif op == "dp4a.u32.u32":
            a_v, b_v, c_v = _val(args[1]), _val(args[2]), _val(args[3])
            acc = c_v.copy()
            for byte_i in range(4):
                sh = np.uint64(8 * byte_i)
                acc = acc + ((a_v >> sh) & np.uint64(0xFF)) * ((b_v >> sh) & np.uint64(0xFF))
            res = acc & mask32
        elif op == "prmt.b32":
            a_v = _val(args[1])
            b_v = np.broadcast_to(_val(args[2]), a_v.shape)
            res = _ptx_prmt(a_v, b_v, int(args[3], 0)) & mask32
        elif op == "fma.rn.f16x2":
            a_v = _val(args[1])
            b_v = np.broadcast_to(_val(args[2]), a_v.shape)
            c_v = np.broadcast_to(_val(args[3]), a_v.shape)
            parts = []
            for sh in (0, 16):
                a_h = ((a_v >> np.uint64(sh)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                b_h = ((b_v >> np.uint64(sh)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                c_h = ((c_v >> np.uint64(sh)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                out_h = (a_h * b_h + c_h).astype(np.float16).view(np.uint16).astype(np.uint64)
                parts.append(out_h << np.uint64(sh))
            res = (parts[0] | parts[1]) & mask32
        else:
            raise AssertionError(f"Unsupported PTX instruction in emulator: {op}")
        state[args[0]] = res
    return state


def _encode_k2p5_from_definition(
    rng: np.random.Generator, num_tiles: int
) -> tuple[np.ndarray, np.ndarray]:
    """Encode ``num_tiles`` directly from the tail-biting K=2.5 trellis definition (2b even, 3b odd)."""
    sym = np.where(
        np.arange(256) % 2 == 0,
        rng.integers(0, 4, (num_tiles, 256)),
        rng.integers(0, 8, (num_tiles, 256)),
    ).astype(np.uint64)
    widths = np.where(np.arange(256) % 2 == 0, 2, 3)
    st = np.zeros(num_tiles, dtype=np.uint64)
    for i in range(240, 256):
        st = ((st << np.uint64(widths[i])) | sym[:, i]) & np.uint64(0xFFFF)
    states = np.zeros((num_tiles, 256), dtype=np.uint64)
    for i in range(256):
        st = ((st << np.uint64(widths[i])) | sym[:, i]) & np.uint64(0xFFFF)
        states[:, i] = st
    bits = np.concatenate(
        [
            (sym[:, i, None] >> np.arange(widths[i] - 1, -1, -1, dtype=np.uint64))
            & np.uint64(1)
            for i in range(256)
        ],
        axis=1,
    )
    assert bits.shape == (num_tiles, 640)
    words = (
        bits.reshape(num_tiles, 20, 32)
        << np.arange(31, -1, -1, dtype=np.uint64)
    ).sum(axis=2).astype(np.uint32)
    return words, states


def _emulate_tiles_with_kernel_ptx(
    words_u32: np.ndarray,
    lane_geom: list[tuple[int, int, int]],
    win_ptx: str,
    dec_ptx: str,
) -> np.ndarray:
    """Decode ``[T, 20] uint32`` tiles into ``[T, 256] uint16`` FP16 bits via real kernel geometry + PTX."""
    w64 = words_u32.astype(np.uint64)
    out = np.zeros((w64.shape[0], 256), dtype=np.uint16)
    for lane, (ia, ib, s2) in enumerate(lane_geom):
        w_env = _emulate_ptx_u32(
            win_ptx,
            {"$2": w64[:, ia], "$3": w64[:, ib], "$4": np.uint64(s2)},
        )
        d_env = _emulate_ptx_u32(dec_ptx, {"$4": w_env["$0"], "$5": w_env["$1"]})
        for pair in range(4):
            packed_h2 = d_env[f"${pair}"]
            out[:, 8 * lane + 2 * pair] = (packed_h2 & np.uint64(0xFFFF)).astype(np.uint16)
            out[:, 8 * lane + 2 * pair + 1] = (packed_h2 >> np.uint64(16)).astype(np.uint16)
    return out


def test_mul1_k2p5_ring_geometry_and_compact_layout_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real ``_trellis256_lane_geom_k2p5`` + real emitted PTX on CPU across all 65,536 states."""
    lane_geom = _eval_kernel_lane_geom_k2p5_on_cpu(monkeypatch)
    win_ptx, dec_ptx = _capture_k2p5_emitted_ptx(monkeypatch)

    assert lane_geom[0] == (19, 0, 12)  # wrap-around word 19 -> word 0
    assert lane_geom[31] == (18, 19, 0)  # s2 == 0 boundary
    for ia, ib, s2 in lane_geom:
        assert 0 <= ia < 20 and ib == (ia + 1) % 20
        assert 0 <= s2 <= 30 and s2 % 2 == 0

    # 1. Fixed deterministic packed tiles (independent of RNG version)
    fixed_words = np.array(
        [
            [(0x13579BDF * (w + 1) + 0x2468ACE0) & 0xFFFFFFFF for w in range(20)],
            [(0xCAFEBABE ^ ((w * 0x9E3779B1) & 0xFFFFFFFF)) for w in range(20)],
            [0x00000000 if w % 2 == 0 else 0xFFFFFFFF for w in range(20)],
            [0xAAAA5555 for _ in range(20)],
        ],
        dtype=np.uint32,
    )
    fixed_packed = torch.from_numpy(fixed_words.view(np.int16).reshape(2, 2, 40).copy())
    fixed_codes = _unpack_trellis_frac_torch(fixed_packed, ka=2, mask=0xAAAA).to(torch.int64).reshape(4, 256) & 0xFFFF
    lut_u16 = _decode_mul1_lut_torch(torch.device("cpu")).view(torch.uint16).numpy()
    fixed_emulated = _emulate_tiles_with_kernel_ptx(fixed_words, lane_geom, win_ptx, dec_ptx)
    assert np.array_equal(fixed_emulated, lut_u16[fixed_codes.numpy()])

    # 2. First-principles tail-biting trellis definition across 4,096 tiles (all 65,536 states)
    words_def, states_def = _encode_k2p5_from_definition(np.random.default_rng(31582), 4096)
    assert int(np.unique(states_def).size) == 65536
    packed_def = torch.from_numpy(words_def.view(np.int16).reshape(64, 64, 40).copy())
    gptq_codes = _unpack_trellis_frac_torch(packed_def, ka=2, mask=0xAAAA).to(torch.int64).numpy().reshape(4096, 256) & 0xFFFF
    assert np.array_equal(gptq_codes, states_def.astype(np.int64))
    assert np.array_equal(Reference.codewords(words_def.tobytes(), 25), states_def.astype(np.uint32))
    emulated_def = _emulate_tiles_with_kernel_ptx(words_def, lane_geom, win_ptx, dec_ptx)
    assert np.array_equal(emulated_def, lut_u16[states_def.astype(np.int64)])

    # Verify tile-to-dense 16x16 coordinate mapping agrees with reconstruct_frac_torch and Reference
    ref_dense = reconstruct_frac_torch(fixed_packed, ka=2, mask=0xAAAA)
    ref_tiles = Reference("mul1").decode_tiles(fixed_words.tobytes(), 25)
    ref_dense2 = torch.from_numpy(
        ref_tiles.astype(np.float16).reshape(2, 2, 16, 16).transpose(0, 2, 1, 3).reshape(32, 32).copy()
    )
    assert torch.equal(ref_dense.view(torch.uint16), ref_dense2.view(torch.uint16))

    # 3. Negative mutation checks: breaking any of window shift, weight shift, lane word, or wrap MUST fail
    expected_fixed = lut_u16[fixed_codes.numpy()]
    broken_win_shift = win_ptx.replace("shf.r.wrap.b32 $1, lo, hi, 10;", "shf.r.wrap.b32 $1, lo, hi, 11;", 1)
    assert broken_win_shift != win_ptx
    assert not np.array_equal(
        _emulate_tiles_with_kernel_ptx(fixed_words, lane_geom, broken_win_shift, dec_ptx),
        expected_fixed,
    )
    broken_weight_shift = dec_ptx.replace("shr.u32 w5, $4, 5;", "shr.u32 w5, $4, 6;", 1)
    assert broken_weight_shift != dec_ptx
    assert not np.array_equal(
        _emulate_tiles_with_kernel_ptx(fixed_words, lane_geom, win_ptx, broken_weight_shift),
        expected_fixed,
    )
    broken_word_off = [((ia + 1) % 20, (ib + 1) % 20, s2) for ia, ib, s2 in lane_geom]
    assert not np.array_equal(
        _emulate_tiles_with_kernel_ptx(fixed_words, broken_word_off, win_ptx, dec_ptx),
        expected_fixed,
    )
    broken_no_wrap = [(0, ib, s2) if lane == 0 else (ia, ib, s2) for lane, (ia, ib, s2) in enumerate(lane_geom)]
    assert not np.array_equal(
        _emulate_tiles_with_kernel_ptx(fixed_words, broken_no_wrap, win_ptx, dec_ptx),
        expected_fixed,
    )

    # 4. Compact layout sizing uses trellis_tile_u32(25) == 20
    rows = [
        [0, (1 << 9) | 0],
        [0, (1 << 9) | 0],
        [0, (1 << 9) | 0],
        [1152, 1152],
    ]
    _, payloads, _ = _compact_trellis_layout(
        rows, hidden_size=5120, intermediate_size=2304, bits=(25, 3), descriptor_bits=9
    )
    expected_t0_proj = (5120 // 16) * (1152 // 16) * 20
    expected_t1_proj = (5120 // 16) * (1152 // 16) * 24
    assert payloads == (
        (2 * expected_t0_proj, expected_t0_proj),
        (2 * expected_t1_proj, expected_t1_proj),
    )


def test_exl3_source_and_projection_tier_bits_mul1_k2p5_on_cpu() -> None:
    from b12x.moe.fused_moe.source import Exl3TrellisSource
    from b12x.moe.fused_moe.trellis import _projection_tier_bits

    src = Exl3TrellisSource(bits=25, codebook="mul1")
    assert src.bits == 25
    with pytest.raises(ValueError):
        Exl3TrellisSource(bits=25, codebook="mcg")

    class _DummyTier:
        def __init__(self, bits: int):
            self.bits = bits

    assert _projection_tier_bits((_DummyTier(25), _DummyTier(3)), codebook="mul1") == (25, 3)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _projection_tier_bits((_DummyTier(25), _DummyTier(3)), codebook="mcg")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. GPU bit-exact lane decode vs GPTQModel reconstruct_frac_torch + Mia shard
# ---------------------------------------------------------------------------


def _run_gpu_k2p5_lane_decode(packed_i16: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Decode ``[rows16, cols16, 40] int16`` on GPU using real ``W4A16GemmKernel._trellis256_lane_geom_k2p5``."""
    rows16, cols16, words = packed_i16.shape
    assert words == 40
    num_tiles = rows16 * cols16
    geom_kernel = W4A16GemmKernel(
        size_m=8,
        size_n=128,
        size_k=128,
        num_experts=1,
        top_k=1,
        mul_topk_weights=False,
        tile_n=128,
        tile_k=64,
        moe_block_size=8,
        max_m_blocks=1,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=25,
        trellis_codebook="mul1",
    )

    @cute.kernel
    def _decode_k2p5(payload: cute.Tensor, output: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        ia, ib, s2 = geom_kernel._trellis256_lane_geom_k2p5(lane)
        base = tile * Int32(20)
        aw = Uint32(payload[base + ia])
        bw = Uint32(payload[base + ib])
        wa, wb = trellis_k2p5_windows_u32x2(aw, bw, s2)
        h0, h1, h2, h3 = packed_dequant_trellis_mul1_k2p5_to_half2x4(wa, wb)
        out_base = tile * Int32(128) + lane * Int32(4)
        output[out_base + Int32(0)] = h0
        output[out_base + Int32(1)] = h1
        output[out_base + Int32(2)] = h2
        output[out_base + Int32(3)] = h3

    @cute.jit
    def _launch(payload: cute.Tensor, output: cute.Tensor, n_tiles: Int32, stream):
        _decode_k2p5(payload, output).launch(
            grid=(n_tiles, 1, 1), block=(32, 1, 1), stream=stream
        )

    p_u32 = packed_i16.contiguous().view(torch.uint32).reshape(-1).to(device=device)
    out_u32 = torch.empty((num_tiles * 128,), dtype=torch.uint32, device=device)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(
        _launch, from_dlpack(p_u32), from_dlpack(out_u32), Int32(num_tiles), stream
    )
    compiled(from_dlpack(p_u32), from_dlpack(out_u32), Int32(num_tiles), stream)
    torch.cuda.synchronize()

    got = out_u32.view(torch.float16).cpu().reshape(rows16, cols16, 32, 8)
    got_tiles = torch.empty((rows16, cols16, 16, 16), dtype=torch.float16)
    for lane in range(32):
        r, c = 2 * (lane % 4), lane // 4
        coords = (
            (r, c), (r + 1, c), (r + 8, c), (r + 9, c),
            (r, c + 8), (r + 1, c + 8), (r + 8, c + 8), (r + 9, c + 8),
        )
        for j, (rr, cc) in enumerate(coords):
            got_tiles[:, :, rr, cc] = got[:, :, lane, j]
    return got_tiles.permute(0, 2, 1, 3).reshape(rows16 * 16, cols16 * 16).contiguous()


def test_mul1_k2p5_lane_decode_exact_vs_gptqmodel_oracle() -> None:
    """GPU PTX decode + real ``_trellis256_lane_geom_k2p5`` matches oracle across all 65,536 states."""
    device = _require_sm12x()
    rng = np.random.default_rng(887_25)
    packed_i16 = torch.from_numpy(
        rng.integers(-32768, 32768, size=(64, 64, 40), dtype=np.int16)
    )
    codes = _unpack_trellis_frac_torch(packed_i16, ka=2, mask=0xAAAA).to(torch.int64) & 0xFFFF
    assert int(torch.unique(codes).numel()) == 65536

    ref_dense = reconstruct_frac_torch(packed_i16, ka=2, mask=0xAAAA)
    got_dense = _run_gpu_k2p5_lane_decode(packed_i16, device)
    assert torch.equal(got_dense.view(torch.uint16), ref_dense.view(torch.uint16))


def test_mul1_k2p5_real_mia_shard_exact_vs_gptqmodel_oracle() -> None:
    """Bit-exact GPU decode of real Mia DS4.1 shard 00001 K=2.5 routed weights (skips if absent)."""
    device = _require_sm12x()
    if not _MIA_SHARD01.is_file():
        pytest.skip(f"Mia DS4.1 checkpoint shard not present: {_MIA_SHARD01}")
    from safetensors import safe_open

    with safe_open(str(_MIA_SHARD01), framework="pt", device="cpu") as f:
        real_t = f.get_tensor("layers.0.ffn.experts.10.w1.trellis")[:32, :32, :].contiguous()
    real_ref = reconstruct_frac_torch(real_t, ka=2, mask=0xAAAA)
    real_got = _run_gpu_k2p5_lane_decode(real_t, device)
    assert torch.equal(real_got.view(torch.uint16), real_ref.view(torch.uint16))


# ---------------------------------------------------------------------------
# 3. Single-tier uniform MUL1 K=2.5 (run_w4a16_moe) vs Torch oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 4, 16, 64])
def test_mul1_k2p5_single_tier_run_w4a16_moe_oracle(m: int) -> None:
    """Single-tier uniform MUL1 K=2.5 through prepare_trellis256_moe_weights + run_w4a16_moe."""
    device = _require_sm12x()
    hidden, inter, num_experts, top_k = 512, 256, 8, 2
    rng = np.random.default_rng(887_10 + m)
    g_list, u_list, d_list = [], [], []
    g_suh_l, u_suh_l, g_svh_l, u_svh_l, d_suh_l, d_svh_l = [], [], [], [], [], []
    g_dense, u_dense, d_dense = [], [], []
    for _ in range(num_experts):
        gt, gsuh, gsvh = _make_projection_bundle(hidden, inter, 25, rng=rng, device=device)
        ut, usuh, usvh = _make_projection_bundle(hidden, inter, 25, rng=rng, device=device)
        dt, dsuh, dsvh = _make_projection_bundle(inter, hidden, 25, rng=rng, device=device)
        g_list.append(gt)
        u_list.append(ut)
        d_list.append(dt)
        g_suh_l.append(gsuh)
        u_suh_l.append(usuh)
        g_svh_l.append(gsvh)
        u_svh_l.append(usvh)
        d_suh_l.append(dsuh)
        d_svh_l.append(dsvh)
        g_dense.append(_reconstruct_projection_f16(gt, 25))
        u_dense.append(_reconstruct_projection_f16(ut, 25))
        d_dense.append(_reconstruct_projection_f16(dt, 25))

    w13_i16 = torch.stack((torch.stack(g_list, dim=0), torch.stack(u_list, dim=0)), dim=0).contiguous()
    w2_i16 = torch.stack(d_list, dim=0).contiguous()
    gate_suh = torch.stack(g_suh_l, dim=0).contiguous()
    up_suh = torch.stack(u_suh_l, dim=0).contiguous()
    inter_rot = torch.cat(
        (
            torch.stack(g_svh_l, dim=0),
            torch.stack(u_svh_l, dim=0),
            torch.stack(d_suh_l, dim=0),
        ),
        dim=1,
    ).contiguous()
    down_svh = torch.stack(d_svh_l, dim=0).contiguous()

    prepared = prepare_trellis256_moe_weights(
        w13=w13_i16,
        w2=w2_i16,
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=num_experts,
        activation="silu",
        fc1_tile_n=128,
        fc2_tile_n=128,
        device=device,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        mul1=MUL1_MULTIPLIER,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=inter_rot,
        down_svh=down_svh,
        tile_config=(64, 128, 64, 128),
    )
    assert prepared.trellis_bits == 25
    assert prepared.trellis_codebook == "mul1"

    x = torch.from_numpy((rng.normal(0.0, 0.05, size=(m, hidden))).astype(np.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.tensor(
        [[(r * 3 + k) % num_experts for k in range(top_k)] for r in range(m)],
        dtype=torch.int32,
        device=device,
    )
    topk_weights = torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    bufs = make_w4a16_packed_buffers(
        prepared, m=m, topk=top_k, dtype=torch.float16, device=device
    )
    out = torch.empty((m, hidden), dtype=torch.float32, device=device)
    rot_g = torch.empty((m * top_k, hidden), dtype=torch.float16, device=device)
    rot_u = torch.empty((m * top_k, hidden), dtype=torch.float16, device=device)

    run_w4a16_moe(
        x,
        prepared,
        topk_weights,
        topk_ids,
        activation="silu",
        intermediate_cache13=bufs.intermediate_cache13,
        intermediate_cache2=bufs.intermediate_cache2,
        output=out,
        fc1_c_tmp=bufs.fc1_c_tmp,
        fc2_c_tmp=bufs.fc2_c_tmp,
        packed_route_indices=bufs.packed_route_indices,
        block_expert_ids=bufs.block_expert_ids,
        packed_route_count=bufs.packed_route_count,
        expert_offsets=bufs.expert_offsets,
        expert_counts=bufs.expert_counts,
        swiglu_limit=10.0,
        intermediate_rotation_scales=inter_rot,
        full_rotation=True,
        suh_gate_table=gate_suh,
        suh_up_table=up_suh,
        svh_table=down_svh,
        rotation_a_gate=rot_g,
        rotation_a_up=rot_u,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all() and float(out.abs().max().item()) > 0.0
    ref = _reference_moe_f64(
        x, topk_ids, topk_weights, g_dense, u_dense, d_dense,
        gate_suh, up_suh, inter_rot, down_svh, swiglu_limit=10.0,
    )
    got_cpu = out.cpu()
    rel = float(torch.linalg.vector_norm(got_cpu - ref) / torch.linalg.vector_norm(ref))
    cos = float(torch.nn.functional.cosine_similarity(got_cpu.flatten(), ref.flatten(), dim=0))
    assert cos > 0.9999 and rel < 3e-3, f"m={m}: cos={cos:.6f}, rel={rel:.6e}"


# ---------------------------------------------------------------------------
# 4. Mixed-tier [25, 3] (mixed & K2.5-only empty-tier) Cooperative A16 oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("assign", ["mixed", "k2p5_only"])
@pytest.mark.parametrize(
    ("hidden", "inter", "tile_cfg", "cap", "block_m", "direct"),
    [
        # Small fast decode + direct + prefill shapes
        (512, 256, (64, 128, 64, 128), 16, 8, False),
        (512, 256, (64, 128, 64, 128), 16, 8, True),
        (512, 256, (64, 128, 64, 128), 256, 16, False),
        (512, 256, (64, 128, 64, 128), 256, 64, False),
        # Exact V4.1 TP2 (I=1152) and TP1 (I=2304) geometries, swiglu_limit=10.0
        (5120, 1152, (64, 128, 64, 128), 64, 8, False),
        (5120, 1152, (64, 128, 64, 128), 256, 64, False),
        (5120, 2304, (64, 256, 64, 256), 64, 8, False),
        (5120, 2304, (64, 256, 64, 256), 256, 64, False),
    ],
)
def test_mul1_k2p5_mixed_tier_cooperative_vs_oracle(
    assign: str,
    hidden: int,
    inter: int,
    tile_cfg: tuple[int, int, int, int],
    cap: int,
    block_m: int,
    direct: bool,
) -> None:
    """Mixed [25, 3] (both K2.5+K3 and K2.5-only empty K3 tier) on cooperative A16."""
    device = _require_sm12x()
    props = torch.cuda.get_device_properties(device)
    num_experts = 6
    top_k = 6 if hidden == 5120 else 2
    route_num_experts = 384 if hidden == 5120 else num_experts

    if assign == "k2p5_only":
        g_tiers = (0,) * num_experts
        u_tiers = (0,) * num_experts
        d_tiers = (0,) * num_experts
    else:
        g_tiers = (0, 1, 0, 0, 1, 0)
        u_tiers = (0, 0, 1, 0, 1, 0)
        d_tiers = (1, 0, 0, 1, 0, 0)

    (
        tiers,
        mapping,
        descriptor,
        rotations,
        slot_counts,
        gate_counts,
        up_counts,
        g_dense,
        u_dense,
        d_dense,
    ) = _build_mixed_fixture(
        hidden=hidden,
        intermediate=inter,
        num_experts=num_experts,
        tier_bits=(25, 3),
        gate_tiers=g_tiers,
        up_tiers=u_tiers,
        down_tiers=d_tiers,
        tile_config=tile_cfg,
        device=device,
        seed=887_100 + hidden + inter + cap + (1 if direct else 0),
        route_num_experts=route_num_experts,
        decode_dense=True,
    )

    slots = (
        cap * top_k
        if direct
        else max_packed_route_slots(cap * top_k, block_m, route_num_experts)
    )
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=slot_counts[0],
        tier1_num_experts=slot_counts[1],
        route_num_experts=route_num_experts,
        top_k=top_k,
        max_m_blocks=slots if direct else (slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_cfg,
        tier0_bits=25,
        tier1_bits=3,
        trellis_codebook="mul1",
        swiglu_limit=10.0,
        activation="silu",
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="fp32",
        direct_topk_routes=direct,
        warp_specialized=False,
    )
    assert launch.trellis_codebook == "mul1"
    assert (launch.tier0_bits, launch.tier1_bits) == (25, 3)
    assert not launch.warp_specialized

    binding = bind_mixed_trellis(
        tiers[0],
        tiers[1],
        mapping,
        descriptor,
        rotations,
        launch,
        gate_experts=gate_counts,
        up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(
        launch, device=device, sms=int(props.multi_processor_count)
    )
    rng = np.random.default_rng(887_200 + cap)
    live_m = min(cap, 16) if hidden == 5120 else min(cap, 32)
    x = torch.from_numpy(rng.normal(0.0, 0.05, size=(live_m, hidden)).astype(np.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.tensor(
        [[(r + k) % num_experts for k in range(top_k)] for r in range(live_m)],
        dtype=torch.int32,
        device=device,
    )
    topk_weights = torch.tensor(
        [[0.1 + 0.05 * ((r + k) % 5) for k in range(top_k)] for r in range(live_m)],
        dtype=torch.float32,
        device=device,
    )
    topk_weights = topk_weights / topk_weights.sum(dim=1, keepdim=True)
    out = run_bound_mixed_trellis(x, topk_weights, topk_ids, binding, buffers)
    torch.cuda.synchronize()

    assert torch.isfinite(out).all() and float(out.abs().max().item()) > 0.0
    ref = _reference_moe_f64(
        x, topk_ids, topk_weights, g_dense, u_dense, d_dense,
        rotations.gate_suh, rotations.up_suh, rotations.intermediate, rotations.down_svh,
        swiglu_limit=10.0,
    )
    got_cpu = out.cpu()
    rel = float(torch.linalg.vector_norm(got_cpu - ref) / torch.linalg.vector_norm(ref))
    cos = float(torch.nn.functional.cosine_similarity(got_cpu.flatten(), ref.flatten(), dim=0))
    assert cos > 0.9999 and rel < 3e-3, (
        f"assign={assign} H={hidden} I={inter} direct={direct}: cos={cos:.6f} rel={rel:.6e}"
    )


# ---------------------------------------------------------------------------
# 5. V4.1 cooperative prefill capacities (256, 1024, 4096)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cap", [256, 1024, 4096])
def test_mul1_k2p5_v41_prefill_cooperative_capacities(cap: int) -> None:
    """Verify V4.1 TP2 (H=5120, I=1152, E=384, k=6, swiglu=10) cooperative prefill up to m=4096."""
    device = _require_sm12x()
    props = torch.cuda.get_device_properties(device)
    hidden, inter, num_experts, top_k, route_num_experts = 5120, 1152, 8, 6, 384
    tile_cfg = (64, 128, 64, 128)
    block_m = 64
    tiers, mapping, descriptor, rotations, slot_counts, gate_counts, up_counts, g_dense, u_dense, d_dense = (
        _build_mixed_fixture(
            hidden=hidden,
            intermediate=inter,
            num_experts=num_experts,
            tier_bits=(25, 3),
            gate_tiers=(0, 0, 0, 0, 0, 0, 1, 0),
            up_tiers=(0, 0, 0, 0, 0, 1, 0, 0),
            down_tiers=(0, 0, 0, 0, 1, 0, 0, 0),
            tile_config=tile_cfg,
            device=device,
            seed=887_400 + cap,
            route_num_experts=route_num_experts,
            decode_dense=True,
        )
    )
    slots = max_packed_route_slots(cap * top_k, block_m, route_num_experts)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=slot_counts[0],
        tier1_num_experts=slot_counts[1],
        route_num_experts=route_num_experts,
        top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_cfg,
        tier0_bits=25,
        tier1_bits=3,
        trellis_codebook="mul1",
        swiglu_limit=10.0,
        activation="silu",
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="fp32",
        warp_specialized=False,
    )
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], mapping, descriptor, rotations, launch,
        gate_experts=gate_counts, up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    rng = np.random.default_rng(887_401 + cap)
    x = torch.from_numpy(rng.normal(0.0, 0.05, size=(cap, hidden)).astype(np.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.tensor(
        [[(r + k) % num_experts for k in range(top_k)] for r in range(cap)],
        dtype=torch.int32,
        device=device,
    )
    wts = torch.full((cap, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    out = run_bound_mixed_trellis(x, wts, ids, binding, buffers).clone()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all() and float(out.abs().max().item()) > 0.0

    # Check EVERY row 0..cap-1 against the independent FP64 oracle (global + worst per-row)
    ref_all = _reference_moe_f64(
        x, ids, wts, g_dense, u_dense, d_dense,
        rotations.gate_suh, rotations.up_suh, rotations.intermediate, rotations.down_svh,
        swiglu_limit=10.0,
    )
    out_cpu = out.cpu()
    rel = float(torch.linalg.vector_norm(out_cpu - ref_all) / torch.linalg.vector_norm(ref_all))
    cos = float(torch.nn.functional.cosine_similarity(out_cpu.flatten(), ref_all.flatten(), dim=0))
    row_rel = (
        torch.linalg.vector_norm(out_cpu - ref_all, dim=1)
        / torch.linalg.vector_norm(ref_all, dim=1)
    )
    row_cos = torch.nn.functional.cosine_similarity(out_cpu, ref_all, dim=1)
    max_row_rel = float(row_rel.max().item())
    min_row_cos = float(row_cos.min().item())
    assert cos > 0.9999 and rel < 3e-3, f"cap={cap}: cos={cos:.6f} rel={rel:.6e}"
    assert min_row_cos > 0.9998 and max_row_rel < 5e-3, (
        f"cap={cap} worst row: min_cos={min_row_cos:.6f} max_rel={max_row_rel:.6e}"
    )

    # Also cross-check prefill rows (all 256 rows at cap=256, plus full boundary set at 1024/4096)
    # against single-row m=1 launches of the same compiled program (note: cooperative block_m=64
    # uses the same MMA K-order per row, so verify exact bitwise match on single-row runs!).
    check_rows = (
        list(range(cap))
        if cap == 256
        else sorted({0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 255, cap // 2, cap - 2, cap - 1})
    )
    for r in check_rows:
        single_r = run_bound_mixed_trellis(
            x[r : r + 1], wts[r : r + 1], ids[r : r + 1], binding, buffers
        )
        torch.cuda.synchronize()
        assert torch.equal(out[r].view(torch.int32), single_r[0].view(torch.int32)), (
            f"Prefill cap={cap} row={r} diverged from single-row launch"
        )


# ---------------------------------------------------------------------------
# 6. Frozen CUDA Graph + zero replay alloc + bitwise decode batch invariance
# ---------------------------------------------------------------------------


def test_mul1_k2p5_cuda_graph_frozen_and_bitwise_decode_invariance() -> None:
    """Frozen kernel resolution, zero replay allocation, and bitwise invariance across m=1,4,16,64."""
    device = _require_sm12x()
    props = torch.cuda.get_device_properties(device)
    hidden, inter, num_experts, top_k, route_num_experts = 5120, 1152, 6, 6, 384
    tile_cfg = (64, 128, 64, 128)
    cap, block_m = 64, 8
    tiers, mapping, descriptor, rotations, slot_counts, gate_counts, up_counts, _, _, _ = (
        _build_mixed_fixture(
            hidden=hidden,
            intermediate=inter,
            num_experts=num_experts,
            tier_bits=(25, 3),
            gate_tiers=(0, 1, 0, 0, 1, 0),
            up_tiers=(0, 0, 1, 0, 1, 0),
            down_tiers=(1, 0, 0, 1, 0, 0),
            tile_config=tile_cfg,
            device=device,
            seed=887_500,
            route_num_experts=route_num_experts,
            decode_dense=False,
        )
    )
    slots = max_packed_route_slots(cap * top_k, block_m, route_num_experts)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=slot_counts[0],
        tier1_num_experts=slot_counts[1],
        route_num_experts=route_num_experts,
        top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_cfg,
        tier0_bits=25,
        tier1_bits=3,
        trellis_codebook="mul1",
        swiglu_limit=10.0,
        activation="silu",
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="fp32",
        warp_specialized=False,
    )
    binding = bind_mixed_trellis(
        tiers[0], tiers[1], mapping, descriptor, rotations, launch,
        gate_experts=gate_counts, up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    warmup_mixed_trellis_route_pack(
        launch,
        buffers,
        expert_map=mapping,
    )

    rng = np.random.default_rng(887_501)
    x_all = torch.from_numpy(rng.normal(0.0, 0.05, size=(cap, hidden)).astype(np.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    ids_all = torch.tensor(
        [[(r + k) % num_experts for k in range(top_k)] for r in range(cap)],
        dtype=torch.int32,
        device=device,
    )
    wts_all = torch.full((cap, top_k), 1.0 / top_k, dtype=torch.float32, device=device)

    # Compute single-row (m=1) reference for EVERY row 0..cap-1 before checking batched & graph runs.
    single_refs = torch.empty((cap, hidden), dtype=torch.float32, device=device)
    for r in range(cap):
        single_refs[r].copy_(
            run_bound_mixed_trellis(
                x_all[r : r + 1], wts_all[r : r + 1], ids_all[r : r + 1], binding, buffers
            )[0]
        )
    torch.cuda.synchronize()

    edge_batch_sizes = (1, 4, 7, 8, 9, 15, 16, 17, 63, 64)
    with kernel_resolution_guard("mul1_k2p5_graph_replay"):
        for m in edge_batch_sizes:
            out_m = run_bound_mixed_trellis(
                x_all[:m], wts_all[:m], ids_all[:m], binding, buffers
            ).clone()
            torch.cuda.synchronize()
            assert torch.equal(
                out_m.view(torch.int32), single_refs[:m].view(torch.int32)
            ), f"Decode batch invariance failed across all rows at m={m}"

        for graph_m in (16, 17, 63):
            static_x = x_all[:graph_m].clone()
            static_wts = wts_all[:graph_m].clone()
            static_ids = ids_all[:graph_m].clone()
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                g_out = run_bound_mixed_trellis(
                    static_x, static_wts, static_ids, binding, buffers
                )
            torch.cuda.synchronize()
            assert g_out.data_ptr() == buffers.output.data_ptr()
            mem_before_replay = torch.cuda.memory_allocated(device)

            g_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(device) == mem_before_replay
            assert torch.equal(
                g_out.view(torch.int32), single_refs[:graph_m].view(torch.int32)
            ), f"Graph replay mismatch across all rows at graph_m={graph_m}"

            # Mutate input in place (reversed slice) and verify all graph_m rows match eager bit-for-bit.
            static_x.copy_(x_all[cap - graph_m : cap])
            g_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(device) == mem_before_replay
            replayed_mut = g_out.clone()
            eager_mut = run_bound_mixed_trellis(
                static_x, static_wts, static_ids, binding, buffers
            ).clone()
            torch.cuda.synchronize()
            assert torch.equal(
                replayed_mut.view(torch.int32), eager_mut.view(torch.int32)
            ), f"Mutated graph replay mismatch at graph_m={graph_m}"


# ---------------------------------------------------------------------------
# 7. Big-offset (> 2 GiB) Int64 addressing check (Cooperative A16)
# ---------------------------------------------------------------------------


def test_mul1_k2p5_big_offset_int64_addressing() -> None:
    """Live K2.5 expert parked past 2^31 bytes matches identical expert at slot 0 bit-for-bit."""
    device = _require_sm12x()
    props = torch.cuda.get_device_properties(device)
    hidden, inter, top_k = 5120, 2304, 2
    tile_cfg = (64, 256, 64, 256)
    n_t0 = 320
    n_w2 = 601
    n_t1 = 1
    route_num_experts = 640
    proj_u32 = (hidden // 16) * (inter // 16) * 20
    assert (n_t0 + (n_t0 - 1)) * proj_u32 * 4 > (1 << 31)
    assert (n_w2 - 1) * proj_u32 * 4 > (1 << 31)

    rng = np.random.default_rng(887_600)
    gt, gsuh, gsvh = _make_projection_bundle(hidden, inter, 25, rng=rng, device=device)
    ut, usuh, usvh = _make_projection_bundle(hidden, inter, 25, rng=rng, device=device)
    dt, dsuh, dsvh = _make_projection_bundle(inter, hidden, 25, rng=rng, device=device)
    gt_i32 = gt.view(torch.int32).reshape(-1)
    ut_i32 = ut.view(torch.int32).reshape(-1)
    dt_i32 = dt.view(torch.int32).reshape(-1)

    w13_pool = torch.empty((2 * n_t0 * proj_u32,), dtype=torch.int32, device=device)
    w13_pool[0:proj_u32].copy_(gt_i32)
    w13_pool[(n_t0 - 1) * proj_u32 : n_t0 * proj_u32].copy_(gt_i32)
    w13_pool[n_t0 * proj_u32 : (n_t0 + 1) * proj_u32].copy_(ut_i32)
    w13_pool[(2 * n_t0 - 1) * proj_u32 : 2 * n_t0 * proj_u32].copy_(ut_i32)

    w2_pool = torch.empty((n_w2 * proj_u32,), dtype=torch.int32, device=device)
    w2_pool[0:proj_u32].copy_(dt_i32)
    w2_pool[(n_w2 - 1) * proj_u32 : n_w2 * proj_u32].copy_(dt_i32)

    dummy_scale = torch.zeros(4, dtype=torch.uint8, device=device)
    shell0 = prepare_trellis256_moe_weights(
        hidden_size=hidden, intermediate_size=inter, num_experts=1,
        activation="silu", fc1_tile_n=256, fc2_tile_n=256, device=device,
        params_dtype=torch.float16, w13_layout="trellis_t256_proj",
        trellis_bits=25, mul1=MUL1_MULTIPLIER, tile_config=tile_cfg,
        dummy_scale=dummy_scale,
    )
    tier0 = replace(
        shell0,
        num_experts=n_t0,
        w13=w13_pool,
        w2=w2_pool,
        w13_global_scale=torch.ones((n_t0,), dtype=torch.float32, device=device),
        w2_global_scale=torch.ones((n_w2,), dtype=torch.float32, device=device),
    )
    tier1_shell = prepare_trellis256_moe_weights(
        hidden_size=hidden, intermediate_size=inter, num_experts=1,
        activation="silu", fc1_tile_n=256, fc2_tile_n=256, device=device,
        params_dtype=torch.float16, w13_layout="trellis_t256_proj",
        trellis_bits=3, mul1=MUL1_MULTIPLIER, tile_config=tile_cfg,
        dummy_scale=dummy_scale, workspace=shell0.workspace,
    )
    tier1 = replace(
        tier1_shell,
        w13=tier1_shell.w13[: tier1_shell.w13.numel() // 2].contiguous(),
    )

    total = n_t0 + n_t1
    g_suh_t = gsuh.unsqueeze(0).expand(total, hidden).contiguous()
    u_suh_t = usuh.unsqueeze(0).expand(total, hidden).contiguous()
    d_svh_t = dsvh.unsqueeze(0).expand(total, hidden).contiguous()
    inter_t = torch.cat(
        (
            gsvh.unsqueeze(0).expand(total, inter),
            usvh.unsqueeze(0).expand(total, inter),
            dsuh.unsqueeze(0).expand(total, inter),
        ),
        dim=1,
    ).contiguous()
    rotations = MixedTrellisRotations(
        intermediate=inter_t, gate_suh=g_suh_t, up_suh=u_suh_t, down_svh=d_svh_t,
    )
    desc = torch.full((3, total), -1, dtype=torch.int32, device=device)
    t0_slots = torch.arange(n_t0, dtype=torch.int32, device=device)
    t0_slots[1] = n_t0 - 1
    t0_slots[n_t0 - 1] = 1
    desc[0, :n_t0] = t0_slots
    desc[1, :n_t0] = t0_slots
    desc[2, 0] = 0
    desc[2, 1] = n_w2 - 1
    mapping = torch.full((route_num_experts,), -1, dtype=torch.int32, device=device)
    mapping[0] = 0
    mapping[1] = 1

    cap, block_m = 16, 8
    slots = max_packed_route_slots(cap * top_k, block_m, route_num_experts)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=n_t0,
        tier1_num_experts=n_t1,
        route_num_experts=route_num_experts,
        top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_cfg,
        tier0_bits=25,
        tier1_bits=3,
        trellis_codebook="mul1",
        swiglu_limit=10.0,
        activation="silu",
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="fp32",
        warp_specialized=False,
    )
    binding = bind_mixed_trellis(
        tier0, tier1, mapping, desc.reshape(-1), rotations, launch,
        gate_experts=(n_t0, 0), up_experts=(n_t0, 0),
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    x = torch.from_numpy(rng.normal(0.0, 0.05, size=(4, hidden)).astype(np.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    wts = torch.tensor([[1.0, 0.0]] * 4, dtype=torch.float32, device=device)
    ids_low = torch.tensor([[0, 0]] * 4, dtype=torch.int32, device=device)
    ids_high = torch.tensor([[1, 1]] * 4, dtype=torch.int32, device=device)

    out_low = run_bound_mixed_trellis(x, wts, ids_low, binding, buffers).clone()
    out_high = run_bound_mixed_trellis(x, wts, ids_high, binding, buffers).clone()
    torch.cuda.synchronize()
    assert torch.isfinite(out_high).all() and float(out_high.abs().max().item()) > 0.0
    assert torch.equal(out_low.view(torch.int32), out_high.view(torch.int32))


# ---------------------------------------------------------------------------
# 8. cuobjdump STACK=0 / LOCAL=0 check for Cooperative MUL1 (25, 3)
# ---------------------------------------------------------------------------


def _extract_cuda_cubins(blob: bytes) -> list[bytes]:
    elf_magic = b"\x7fELF"
    elf64_le = b"\x7fELF\x02\x01"
    images: list[bytes] = []
    offset = 0
    while (offset := blob.find(elf_magic, offset)) != -1:
        start = offset
        offset += 4
        if len(blob) - start < 64:
            continue
        view = memoryview(blob)[start:]
        if bytes(view[:6]) != elf64_le or struct.unpack_from("<H", view, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", view, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", view, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for idx_s in range(shcount):
            entry = shoff + idx_s * shsize
            kind = struct.unpack_from("<I", view, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", view, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for idx_p in range(phcount):
            entry = phoff + idx_p * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        images.append(bytes(view[:end]))
        offset = start + end
    return images


@pytest.mark.parametrize(("cap", "block_m"), [(64, 8), (256, 64)])
def test_mul1_k2p5_cuobjdump_zero_spills(cap: int, block_m: int) -> None:
    """Verify compiled MUL1 (25, 3) cooperative decode and prefill cubins have STACK=0, LOCAL=0."""
    from b12x.integration.cuteafd._common import exportable_compilation
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as _mt

    device = _require_sm12x()
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        pytest.skip("cuobjdump not found on PATH")
    props = torch.cuda.get_device_properties(device)
    slots = max_packed_route_slots(cap * 6, block_m, 384)
    saved_cache = dict(_mt._CACHE)
    try:
        _mt._CACHE.clear()
        with exportable_compilation():
            launch = compile_mixed_trellis(
                size_m=cap,
                hidden_size=5120,
                intermediate_size=1152,
                tier0_num_experts=6,
                tier1_num_experts=2,
                route_num_experts=384,
                top_k=6,
                max_m_blocks=(slots + block_m - 1) // block_m,
                sms=int(props.multi_processor_count),
                max_shared_mem=int(props.shared_memory_per_block_optin),
                force_tile_config=(64, 128, 64, 128),
                tier0_bits=25,
                tier1_bits=3,
                trellis_codebook="mul1",
                swiglu_limit=10.0,
                activation="silu",
                moe_block_size=block_m,
                rotation_input_dtype="bf16",
                full_rotation_output_dtype="fp32",
                warp_specialized=False,
            )
            with tempfile.TemporaryDirectory() as td:
                launch.compiled.export_to_c(td, "kernel", "cuteafd_kernel")
                obj_path = Path(td) / "kernel.o"
                assert obj_path.is_file(), f"No exported object in {sorted(Path(td).iterdir())}"
                cubins = _extract_cuda_cubins(obj_path.read_bytes())
                assert cubins, f"No embedded CUDA cubins in {obj_path}"
                rows: list[tuple[str, int, int, int, int]] = []
                for ci, cubin in enumerate(cubins):
                    cp = Path(td) / f"kernel_{ci}.cubin"
                    cp.write_bytes(cubin)
                    out = subprocess.check_output([cuobjdump, "-res-usage", str(cp)], text=True)
                    cur_fn: str | None = None
                    for line in out.splitlines():
                        s = line.strip()
                        if s.startswith("Function "):
                            cur_fn = s.split()[1].rstrip(":")
                        elif s.startswith("REG:") and cur_fn is not None:
                            vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                            rows.append((
                                cur_fn,
                                int(vals["REG"]),
                                int(vals.get("STACK", "0")),
                                int(vals.get("SHARED", "0")),
                                int(vals.get("LOCAL", "0")),
                            ))
                            cur_fn = None
    finally:
        _mt._CACHE.clear()
        _mt._CACHE.update(saved_cache)

    assert rows, "cuobjdump reported no CUDA functions"
    for fn, regs, stack, shared, local in rows:
        assert stack == 0 and local == 0, (
            f"cap={cap} block_m={block_m} {fn}: REG={regs} STACK={stack} SHARED={shared} LOCAL={local}"
        )
