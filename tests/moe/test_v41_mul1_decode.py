"""CPU and GPU regression tests for production DeepSeek V4.1 MUL1 (25, 3) persistent decode.

Verifies the production dispatch, buffer layout, fail-closed validation, independent FP64
oracle accuracy (mixed / K2.5-only / K3-only / partial-OOB / all-OOB, fp32 & bf16 outputs),
strict decode batch and capacity bitwise invariance (m=1..128, int32 & int64 route ids),
frozen CUDA graph capture/replay with scratch/output poisoning and input mutation, >2 GiB
Int64 weight addressing across both K2.5 and K3 tiers, and zero-spill cuobjdump verification.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8 as _fitq_ws_a8_mod
from b12x.moe._shared.kernels.w4a16 import kernel as w4a16
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as _mt_mod
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisBuffers,
    MixedTrellisCompileResult,
    MixedTrellisRotations,
    W4A16MixedTrellisKernel,
    _make_mixed_trellis_buffers,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from b12x.moe._shared.kernels.w4a16.v41_mul1_decode import (
    W4A16MixedTrellisV41Mul1SM121Decode,
    _compute_v41_fc2_scratch_layout,
)
from b12x.moe._shared.kernels.w4a16.v41_mul1_n128_k64 import (
    W4A16MixedTrellisV41Mul1SM120Decode,
)
from b12x.moe._shared.trellis_codebooks import (
    MUL1_K2P5_BITS,
    MUL1_MULTIPLIER,
    trellis_tile_u32,
)
from tests._reference.native_trellis import Reference


def _sm12x_cc() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    if major == 12 and minor in (0, 1):
        return (major, minor)
    return None


def _require_sm12x() -> tuple[torch.device, tuple[int, int]]:
    cc = _sm12x_cc()
    if cc is None:
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device()), cc


def _admitted_widths_for_cc(cc: tuple[int, int]) -> tuple[int, ...]:
    if cc == (12, 0):
        return (1152, 2304)
    if cc == (12, 1):
        return (384, 768, 1152)
    raise AssertionError(f"Unexpected SM12x cc: {cc}")


def _tile_cfg_for_width(inter: int) -> tuple[int, int, int, int]:
    return (64, 256, 64, 256) if inter == 2304 else (64, 128, 64, 128)


# ---------------------------------------------------------------------------
# Independent FP64 oracle helpers (reusing exact MUL1 K=2.5 + K=3 definitions)
# ---------------------------------------------------------------------------


def _unpack_trellis_frac_torch(packed: torch.Tensor) -> torch.Tensor:
    device = packed.device
    nw = 20
    ring_bits = 640
    pair_bits = 5
    idx = torch.arange(256, device=device, dtype=torch.int64)
    s_end = (idx >> 1) * pair_bits + torch.where((idx & 1) == 0, 2, pair_bits)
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


def _reconstruct_projection_f16(trellis_i16: torch.Tensor, bits: int) -> torch.Tensor:
    cpu = trellis_i16.detach().cpu().contiguous()
    if bits == MUL1_K2P5_BITS:
        codes = _unpack_trellis_frac_torch(cpu).to(torch.int64) & 0xFFFF
        lut = _decode_mul1_lut_torch(cpu.device)
        decoded = lut[codes]
        rows, cols, _ = decoded.shape
        return (
            decoded.reshape(rows, cols, 8, 4, 2, 2, 2)
            .permute(0, 5, 3, 6, 1, 4, 2)
            .reshape(rows * 16, cols * 16)
            .contiguous()
        )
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


def _had128_matrix_f64() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(7):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return h * (1.0 / (128.0 ** 0.5))


_H128_F64 = _had128_matrix_f64()


def _had128_apply_f64(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    return (x.reshape(-1, 128) @ _H128_F64).reshape(orig)


def _reference_moe_f64(
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    mapping: torch.Tensor,
    gate_w_f16: list[torch.Tensor],
    up_w_f16: list[torch.Tensor],
    down_w_f16: list[torch.Tensor],
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    inter_rot: torch.Tensor,
    down_svh: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    m, hidden = x_bf16.shape
    inter = gate_w_f16[0].shape[1]
    x_f64 = x_bf16.detach().cpu().to(torch.float64)
    raw_ids = topk_ids.detach().cpu().to(torch.int64)
    map_cpu = mapping.detach().cpu().to(torch.int64)
    route_num_experts = int(map_cpu.numel())
    in_range = (raw_ids >= 0) & (raw_ids < route_num_experts)
    mapped_ids = torch.full_like(raw_ids, -1)
    mapped_ids[in_range] = map_cpu[raw_ids[in_range]]

    wts_cpu = topk_weights.detach().cpu().to(torch.float64)
    g_suh = gate_suh.detach().cpu().to(torch.float64)
    u_suh = up_suh.detach().cpu().to(torch.float64)
    irot = inter_rot.detach().cpu().to(torch.float64)
    d_svh = down_svh.detach().cpu().to(torch.float64)

    out = torch.zeros((m, hidden), dtype=torch.float64)
    for e in range(len(gate_w_f16)):
        mask = mapped_ids == e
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


def _build_v41_fixture(
    *,
    intermediate: int,
    assign: str,
    device: torch.device,
    seed: int,
    num_experts: int = 8,
    route_num_experts: int = 384,
    decode_dense: bool = True,
):
    hidden = 5120
    tile_cfg = _tile_cfg_for_width(intermediate)
    if assign == "k2p5_only":
        g_tiers = (0,) * num_experts
        u_tiers = (0,) * num_experts
        d_tiers = (0,) * num_experts
    elif assign == "k3_only":
        g_tiers = (1,) * num_experts
        u_tiers = (1,) * num_experts
        d_tiers = (1,) * num_experts
    elif assign == "mixed":
        g_tiers = tuple(i % 2 for i in range(num_experts))
        u_tiers = tuple((i + 1) % 2 for i in range(num_experts))
        d_tiers = tuple(1 if i % 3 == 0 else 0 for i in range(num_experts))
    else:
        raise ValueError(f"Unknown assign mode: {assign}")

    rng = np.random.default_rng(seed)
    tier_bits = (MUL1_K2P5_BITS, 3)
    gate_t, up_t, down_t = [], [], []
    g_suhs, u_suhs, g_svhs, u_svhs, d_suhs, d_svhs = [], [], [], [], [], []
    g_dense, u_dense, d_dense = [], [], []

    for e in range(num_experts):
        gb = tier_bits[g_tiers[e]]
        ub = tier_bits[u_tiers[e]]
        db = tier_bits[d_tiers[e]]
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
            g_dense.append(_reconstruct_projection_f16(gt, gb))
            u_dense.append(_reconstruct_projection_f16(ut, ub))
            d_dense.append(_reconstruct_projection_f16(dt, db))

    tier_objs = []
    tier_slot_counts = []
    gate_counts = []
    up_counts = []
    for tid, b in enumerate(tier_bits):
        g_idx = [e for e in range(num_experts) if g_tiers[e] == tid]
        u_idx = [e for e in range(num_experts) if u_tiers[e] == tid]
        d_idx = [e for e in range(num_experts) if d_tiers[e] == tid]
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
            fc1_tile_n=tile_cfg[1],
            fc2_tile_n=tile_cfg[3],
            device=device,
            seed=seed + tid,
            params_dtype=torch.float16,
            w13_layout="trellis_t256_proj",
            trellis_bits=b,
            mul1=MUL1_MULTIPLIER,
            tile_config=tile_cfg,
        )
        tier_objs.append(
            replace(
                shell,
                w13=w13_flat,
                w2=w2_i16.view(torch.int32).reshape(-1),
                w2_global_scale=torch.ones(
                    (max(len(d_idx), 1),), dtype=torch.float32, device=device
                ),
            )
        )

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

    rotations = MixedTrellisRotations(
        intermediate=torch.cat(
            (_pad_rows(g_svhs), _pad_rows(u_svhs), _pad_rows(d_suhs)), dim=1
        ).contiguous(),
        gate_suh=_pad_rows(g_suhs),
        up_suh=_pad_rows(u_suhs),
        down_svh=_pad_rows(d_svhs),
    )
    mapping, descriptor = build_projection_tiered_maps(
        g_tiers,
        u_tiers,
        d_tiers,
        tier_slots=(tier_slot_counts[0], tier_slot_counts[1]),
        device=device,
    )
    if route_num_experts > num_experts:
        full_map = torch.full((route_num_experts,), -1, dtype=torch.int32, device=device)
        full_map[:num_experts] = mapping
        mapping = full_map
    return (
        tier_objs,
        mapping,
        descriptor,
        rotations,
        tuple(tier_slot_counts),
        tuple(gate_counts),
        tuple(up_counts),
        g_dense,
        u_dense,
        d_dense,
    )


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


# ---------------------------------------------------------------------------
# 1. Pure-CPU layout, buffer sizing, fail-closed validation, and class checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size_m", [1, 16, 64, 80, 128])
@pytest.mark.parametrize("fc1_split_k", [1, 2, 4])
@pytest.mark.parametrize("zero_hfma2", [False, True])
def test_v41_fc2_scratch_layout_alignment_and_bounds_cpu(
    size_m: int, fc1_split_k: int, zero_hfma2: bool
) -> None:
    """Verify fc2_scratch internal sections are 256B-aligned, disjoint, and cover max routes."""
    top_k = 6
    hidden = 5120
    block_m = 16
    (
        ws_state_off,
        bm16_meta_off,
        bm16_routes_off,
        blk_sums_off,
        row_sum_stride,
        min_bytes,
    ) = _compute_v41_fc2_scratch_layout(
        size_m=size_m,
        top_k=top_k,
        hidden_size=hidden,
        block_m=block_m,
        fc1_split_k=fc1_split_k,
        zero_hfma2=zero_hfma2,
    )
    max_routes = size_m * top_k
    assert ws_state_off == 0
    assert bm16_meta_off % 256 == 0
    assert bm16_routes_off % 256 == 0
    assert blk_sums_off % 256 == 0
    assert min_bytes % 256 == 0
    assert bm16_meta_off >= max_routes * 4
    assert bm16_routes_off >= bm16_meta_off + max_routes * 4
    assert blk_sums_off >= bm16_routes_off + max_routes * block_m * 4
    assert row_sum_stride == max_routes
    if zero_hfma2:
        rot_nblk = hidden // 128
        assert min_bytes >= blk_sums_off + row_sum_stride * (2 * fc1_split_k + 1 + 2 * rot_nblk) * 4
    else:
        assert min_bytes == blk_sums_off


@pytest.mark.parametrize(
    ("cls", "inter", "expected_split_k", "expected_ctas"),
    [
        (W4A16MixedTrellisV41Mul1SM120Decode, 1152, 2, 4),
        (W4A16MixedTrellisV41Mul1SM120Decode, 2304, 1, 4),
        (W4A16MixedTrellisV41Mul1SM121Decode, 384, 4, 3),
        (W4A16MixedTrellisV41Mul1SM121Decode, 768, 4, 2),
        (W4A16MixedTrellisV41Mul1SM121Decode, 1152, 4, 2),
    ],
)
def test_v41_kernel_class_invariants_and_cache_keys_cpu(
    cls, inter: int, expected_split_k: int, expected_ctas: int
) -> None:
    """Verify kernel config, shared memory budget, and live-request-free cache keys on CPU."""
    tile_n = 256 if inter == 2304 else 128
    common = dict(
        size_m=80,
        hidden_size=5120,
        intermediate_size=inter,
        top_k=6,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=tile_n,
        fc1_tile_k=64,
        fc2_tile_n=tile_n,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=max_packed_route_slots(80 * 6, 8, 384) // 8,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_codebook="mul1",
        swiglu_limit=10.0,
        intermediate_rotation=True,
        full_rotation=True,
        workspace_sms=188 if cls is W4A16MixedTrellisV41Mul1SM120Decode else 20,
        rotation_input_dtype="bf16",
        schedule_whole_tiles=True,
    )
    driver = w4a16.W4A16FusedMoeKernel(num_experts=16, trellis_bits=25, **common)
    tier0 = w4a16.W4A16FusedMoeKernel(num_experts=8, trellis_bits=25, **common)
    tier1 = w4a16.W4A16FusedMoeKernel(num_experts=8, trellis_bits=3, **common)
    kernel = cls(driver=driver, tier0=tier0, tier1=tier1)

    assert kernel.fc1_split_k == expected_split_k
    assert kernel.persistent_ctas_per_sm == expected_ctas
    assert kernel.blocks_per_sm in (1, 2)
    assert kernel.fc2_scratch_min_bytes > 0
    assert kernel.shared_words * 4 <= 99 * 1024
    assert kernel.shared_words * 4 * expected_ctas <= 100 * 1024
    # Two separate instances with identical static config share exact __cache_key__
    kernel2 = cls(driver=driver, tier0=tier0, tier1=tier1)
    assert kernel.__cache_key__ == kernel2.__cache_key__


def test_v41_buffer_sizing_and_fail_closed_validation_cpu() -> None:
    """Verify V4.1 MUL1 decode buffer sizing and fail-closed validation on undersized buffers."""
    _, _, _, _, _, min_sc = _compute_v41_fc2_scratch_layout(
        size_m=16,
        top_k=6,
        hidden_size=5120,
        block_m=16,
        fc1_split_k=2,
        zero_hfma2=True,
    )
    fake_launch = SimpleNamespace(
        size_m=16,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        is_gated=True,
        activation="silu",
        fc2_dtype="fp16",
        rotation_input_dtype="bf16",
        route_ids_dtype=torch.int32,
        full_rotation_output_dtype="fp32",
        moe_block_size=8,
        route_num_experts=384,
        direct_topk_routes=False,
        row_addresses=False,
        live_rows=False,
        max_m_blocks=16 * 6,
        blocks_per_sm=1,
        workspace_sms=188,
        sms=188,
        tier0_num_experts=8,
        tier1_num_experts=8,
        input_format="bf16",
        warp_specialized=False,
        fitq_ws_a8_fc2_split_rows=0,
        fitq_ws_a8_fc1_scratch_bytes=0,
        fitq_ws_a8_workspace_words=0,
        v41_mul1_fc1_split_k=2,
        v41_mul1_fc2_scratch_bytes=min_sc,
        v41_mul1_inline_route_pack=True,
        topk_sum=SimpleNamespace(
            in_kernel_finalize=False,
            full_rotation_output_dtype="fp32",
            compiled=None,
        ),
        compiled=None,
    )
    bufs = _make_mixed_trellis_buffers(
        fake_launch, device=torch.device("cpu"), sms=188, route_num_experts=384
    )
    assert bufs.fc1.shape == (2 * 16 * 6, 2 * 1152)
    assert bufs.fc1.dtype == torch.float16
    assert bufs.fc1_scratch.shape == (4,)
    assert bufs.fc1_scratch.dtype == torch.float32
    assert bufs.fc2_scratch.dtype == torch.float32
    assert bufs.fc2_scratch.numel() * 4 >= min_sc
    assert bufs.workspace.dtype == torch.int32
    assert bufs.workspace.numel() >= 4

    # Verify fail-closed checks trigger before any CUDA launch when buffers are undersized.
    fake_binding = SimpleNamespace(
        launch=fake_launch,
        device=torch.device("cpu"),
        route_num_experts=384,
    )
    x = torch.empty((4, 5120), dtype=torch.bfloat16)
    wts = torch.empty((4, 6), dtype=torch.float32)
    ids = torch.empty((4, 6), dtype=torch.int32)

    bad_fc1 = replace(bufs, fc1=torch.empty((4, 2 * 1152), dtype=torch.float16))
    with pytest.raises(ValueError, match="fc1 buffer needs"):
        run_bound_mixed_trellis(x, wts, ids, fake_binding, bad_fc1)

    bad_sc = replace(bufs, fc2_scratch=torch.empty((4,), dtype=torch.float32))
    with pytest.raises(ValueError, match="fc2_scratch buffer needs"):
        run_bound_mixed_trellis(x, wts, ids, fake_binding, bad_sc)

    bad_ws = replace(bufs, workspace=torch.zeros((2,), dtype=torch.int32))
    with pytest.raises(ValueError, match="workspace needs"):
        run_bound_mixed_trellis(x, wts, ids, fake_binding, bad_ws)


# ---------------------------------------------------------------------------
# 2. GPU dispatch + non-regression verification
# ---------------------------------------------------------------------------


def test_v41_mul1_decode_dispatch_and_fallbacks_gpu() -> None:
    """Verify exact V4.1 MUL1 decode admission and clean fallback for non-target configs."""
    device, cc = _require_sm12x()
    props = torch.cuda.get_device_properties(device)
    expected_widths = _admitted_widths_for_cc(cc)
    for inter in expected_widths:
        tile_cfg = _tile_cfg_for_width(inter)
        for cap in (1, 16, 80, 128):
            slots = max_packed_route_slots(cap * 6, 8, 384)
            launch = compile_mixed_trellis(
                size_m=cap,
                hidden_size=5120,
                intermediate_size=inter,
                tier0_num_experts=6,
                tier1_num_experts=2,
                route_num_experts=384,
                top_k=6,
                max_m_blocks=(slots + 7) // 8,
                sms=int(props.multi_processor_count),
                max_shared_mem=int(props.shared_memory_per_block_optin),
                force_tile_config=tile_cfg,
                tier0_bits=25,
                tier1_bits=3,
                trellis_codebook="mul1",
                swiglu_limit=10.0,
                activation="silu",
                moe_block_size=8,
                rotation_input_dtype="bf16",
                full_rotation_output_dtype="fp32",
                warp_specialized=False,
            )
            assert launch.v41_mul1_inline_route_pack is True
            assert launch.v41_mul1_fc2_scratch_bytes > 0
            if cc == (12, 0):
                assert launch.v41_mul1_fc1_split_k == (2 if inter <= 1152 else 1)
            else:
                assert launch.v41_mul1_fc1_split_k == 4

    # Non-target configs MUST NOT enter V4.1 persistent decode.
    slots_pf = max_packed_route_slots(256 * 6, 64, 384)
    prefill = compile_mixed_trellis(
        size_m=256,
        hidden_size=5120,
        intermediate_size=1152,
        tier0_num_experts=6,
        tier1_num_experts=2,
        route_num_experts=384,
        top_k=6,
        max_m_blocks=(slots_pf + 63) // 64,
        sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=25,
        tier1_bits=3,
        trellis_codebook="mul1",
        swiglu_limit=10.0,
        activation="silu",
        moe_block_size=64,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="fp32",
        warp_specialized=False,
    )
    assert prefill.v41_mul1_inline_route_pack is False
    assert prefill.v41_mul1_fc2_scratch_bytes == 0

    direct = compile_mixed_trellis(
        size_m=16,
        hidden_size=5120,
        intermediate_size=1152,
        tier0_num_experts=6,
        tier1_num_experts=2,
        route_num_experts=384,
        top_k=6,
        max_m_blocks=16 * 6,
        sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=25,
        tier1_bits=3,
        trellis_codebook="mul1",
        swiglu_limit=10.0,
        activation="silu",
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="fp32",
        direct_topk_routes=True,
        warp_specialized=False,
    )
    assert direct.v41_mul1_inline_route_pack is False


# ---------------------------------------------------------------------------
# 3. Oracle accuracy across admitted widths, tiers, dtypes, and OOB routes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("assign", ["mixed", "k2p5_only", "k3_only"])
@pytest.mark.parametrize("out_dtype", ["fp32", "bf16"])
def test_v41_mul1_decode_oracle_tiers_dtypes_and_oob(
    assign: str, out_dtype: str
) -> None:
    """Verify FP64 oracle accuracy across all admitted widths, tier mixes, output dtypes, and OOB."""
    device, cc = _require_sm12x()
    props = torch.cuda.get_device_properties(device)
    widths = _admitted_widths_for_cc(cc)
    hidden, top_k, route_num_experts, num_experts = 5120, 6, 384, 8

    for wi, inter in enumerate(widths):
        tile_cfg = _tile_cfg_for_width(inter)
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
        ) = _build_v41_fixture(
            intermediate=inter,
            assign=assign,
            device=device,
            seed=898_100 + wi * 31 + (0 if out_dtype == "fp32" else 7),
            num_experts=num_experts,
            route_num_experts=route_num_experts,
            decode_dense=True,
        )
        for cap, live_m in ((1, 1), (16, 11), (80, 37), (128, 83)):
            slots = max_packed_route_slots(cap * top_k, 8, route_num_experts)
            launch = compile_mixed_trellis(
                size_m=cap,
                hidden_size=hidden,
                intermediate_size=inter,
                tier0_num_experts=slot_counts[0],
                tier1_num_experts=slot_counts[1],
                route_num_experts=route_num_experts,
                top_k=top_k,
                max_m_blocks=(slots + 7) // 8,
                sms=int(props.multi_processor_count),
                max_shared_mem=int(props.shared_memory_per_block_optin),
                force_tile_config=tile_cfg,
                tier0_bits=25,
                tier1_bits=3,
                trellis_codebook="mul1",
                swiglu_limit=10.0,
                activation="silu",
                moe_block_size=8,
                rotation_input_dtype="bf16",
                full_rotation_output_dtype=out_dtype,
                warp_specialized=False,
            )
            assert launch.v41_mul1_inline_route_pack is True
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
            rng = np.random.default_rng(898_200 + inter + cap)
            x = torch.from_numpy(
                rng.normal(0.0, 0.05, size=(live_m, hidden)).astype(np.float32)
            ).to(device=device, dtype=torch.bfloat16)

            # Normal + partial-OOB routes (last row has mix of mapped and unmapped expert IDs)
            ids_np = np.array(
                [[(r * 3 + k) % num_experts for k in range(top_k)] for r in range(live_m)],
                dtype=np.int32,
            )
            if live_m >= 4:
                ids_np[-1, 0] = num_experts + 5  # unmapped in global_to_combined (-1)
                ids_np[-1, 2] = -1               # negative OOB
                ids_np[-1, 4] = route_num_experts + 3  # >= route_num_experts OOB
            topk_ids = torch.from_numpy(ids_np).to(device=device)
            topk_weights = torch.tensor(
                [[0.1 + 0.05 * ((r + k) % 5) for k in range(top_k)] for r in range(live_m)],
                dtype=torch.float32,
                device=device,
            )
            topk_weights = topk_weights / topk_weights.sum(dim=1, keepdim=True)

            out = run_bound_mixed_trellis(x, topk_weights, topk_ids, binding, buffers).clone()
            torch.cuda.synchronize()
            expected_dt = torch.bfloat16 if out_dtype == "bf16" else torch.float32
            assert out.dtype == expected_dt
            assert torch.isfinite(out).all() and float(out.abs().max().item()) > 0.0

            ref = _reference_moe_f64(
                x,
                topk_ids,
                topk_weights,
                mapping,
                g_dense,
                u_dense,
                d_dense,
                rotations.gate_suh,
                rotations.up_suh,
                rotations.intermediate,
                rotations.down_svh,
                swiglu_limit=10.0,
            )
            got_cpu = out.float().cpu()
            rel = float(torch.linalg.vector_norm(got_cpu - ref) / torch.linalg.vector_norm(ref))
            cos = float(torch.nn.functional.cosine_similarity(got_cpu.flatten(), ref.flatten(), dim=0))
            cos_bar = 0.9998 if out_dtype == "bf16" else 0.9999
            rel_bar = 6e-3 if out_dtype == "bf16" else 3e-3
            assert cos > cos_bar and rel < rel_bar, (
                f"cc={cc} assign={assign} dtype={out_dtype} I={inter} cap={cap} m={live_m}: "
                f"cos={cos:.6f} rel={rel:.6e}"
            )

            # All-OOB / empty active blocks -> exact zeros even with NaN-poisoned fc2 & output
            if assign == "mixed" and cap in (1, 16, 128):
                buffers.fc2.fill_(float("nan"))
                buffers.output.fill_(float("nan"))
                oob_ids = torch.full((live_m, top_k), num_experts + 1, dtype=torch.int32, device=device)
                out_zero = run_bound_mixed_trellis(
                    x, topk_weights, oob_ids, binding, buffers
                ).clone()
                torch.cuda.synchronize()
                assert torch.equal(out_zero, torch.zeros_like(out_zero)), (
                    f"All-OOB failed to emit exact zeros at I={inter} cap={cap} dtype={out_dtype}"
                )


# ---------------------------------------------------------------------------
# 4. Strict bitwise invariance (m=1..128, cap=1/16/80/128, int32 vs int64 ids)
# ---------------------------------------------------------------------------


def test_v41_mul1_decode_strict_bitwise_invariance_cap_and_id_dtype() -> None:
    """Verify strict bitwise invariance across m=1..128, across cap=1/16/80/128, and int32/int64."""
    device, cc = _require_sm12x()
    props = torch.cuda.get_device_properties(device)
    hidden, inter, top_k, route_num_experts, num_experts = 5120, 1152, 6, 384, 8
    tile_cfg = _tile_cfg_for_width(inter)
    tiers, mapping, descriptor, rotations, slot_counts, gate_counts, up_counts, _, _, _ = (
        _build_v41_fixture(
            intermediate=inter,
            assign="mixed",
            device=device,
            seed=898_300,
            num_experts=num_experts,
            route_num_experts=route_num_experts,
            decode_dense=False,
        )
    )

    def _compile_for(cap: int, ids_dt: torch.dtype):
        slots = max_packed_route_slots(cap * top_k, 8, route_num_experts)
        launch = compile_mixed_trellis(
            size_m=cap,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=slot_counts[0],
            tier1_num_experts=slot_counts[1],
            route_num_experts=route_num_experts,
            top_k=top_k,
            max_m_blocks=(slots + 7) // 8,
            sms=int(props.multi_processor_count),
            max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=tile_cfg,
            tier0_bits=25,
            tier1_bits=3,
            trellis_codebook="mul1",
            swiglu_limit=10.0,
            activation="silu",
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="fp32",
            route_ids_dtype=ids_dt,
            warp_specialized=False,
        )
        assert launch.v41_mul1_inline_route_pack is True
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
        return launch, binding, buffers

    _, bind128, bufs128 = _compile_for(128, torch.int32)
    rng = np.random.default_rng(898_301)
    x_all = torch.from_numpy(
        rng.normal(0.0, 0.05, size=(128, hidden)).astype(np.float32)
    ).to(device=device, dtype=torch.bfloat16)
    ids_all = torch.tensor(
        [[(r * 5 + k) % num_experts for k in range(top_k)] for r in range(128)],
        dtype=torch.int32,
        device=device,
    )
    wts_all = torch.tensor(
        [[0.1 + 0.03 * ((r + k) % 7) for k in range(top_k)] for r in range(128)],
        dtype=torch.float32,
        device=device,
    )
    wts_all = wts_all / wts_all.sum(dim=1, keepdim=True)

    single_refs = torch.empty((128, hidden), dtype=torch.float32, device=device)
    for r in range(128):
        single_refs[r].copy_(
            run_bound_mixed_trellis(
                x_all[r : r + 1], wts_all[r : r + 1], ids_all[r : r + 1], bind128, bufs128
            )[0]
        )
    torch.cuda.synchronize()

    # Every boundary m from 1..128 (crossing 1-warp <=32 routes, register-cached <=384, and >384!)
    for m in (1, 2, 4, 5, 6, 7, 8, 9, 15, 16, 17, 32, 63, 64, 65, 80, 128):
        out_m = run_bound_mixed_trellis(
            x_all[:m], wts_all[:m], ids_all[:m], bind128, bufs128
        ).clone()
        torch.cuda.synchronize()
        assert torch.equal(out_m.view(torch.int32), single_refs[:m].view(torch.int32)), (
            f"Bitwise decode invariance failed at cc={cc} m={m}"
        )

    # Cross-capacity parity: cap=1, 16, 80 match cap=128 bit-for-bit
    for cap in (1, 16, 80):
        _, bind_c, bufs_c = _compile_for(cap, torch.int32)
        out_c = run_bound_mixed_trellis(
            x_all[:cap], wts_all[:cap], ids_all[:cap], bind_c, bufs_c
        ).clone()
        torch.cuda.synchronize()
        assert torch.equal(out_c.view(torch.int32), single_refs[:cap].view(torch.int32)), (
            f"Cross-capacity bitwise parity failed at cc={cc} cap={cap}"
        )

    # int64 route_ids_dtype matches int32 bit-for-bit
    _, bind_i64, bufs_i64 = _compile_for(80, torch.int64)
    out_i64 = run_bound_mixed_trellis(
        x_all[:37], wts_all[:37], ids_all[:37].to(torch.int64), bind_i64, bufs_i64
    ).clone()
    torch.cuda.synchronize()
    assert torch.equal(out_i64.view(torch.int32), single_refs[:37].view(torch.int32)), (
        f"int64 route_ids_dtype diverged from int32 at cc={cc}"
    )


# ---------------------------------------------------------------------------
# 5. Frozen CUDA Graph capture/replay + scratch poisoning + input mutation
# ---------------------------------------------------------------------------


def test_v41_mul1_decode_cuda_graph_poison_and_mutation() -> None:
    """Verify frozen CUDA graphs, zero replay alloc, NaN/0xdeadbeef scratch poisoning, and mutation."""
    device, cc = _require_sm12x()
    props = torch.cuda.get_device_properties(device)
    hidden, inter, top_k, route_num_experts, num_experts = 5120, 1152, 6, 384, 8
    tile_cfg = _tile_cfg_for_width(inter)
    cap = 128
    tiers, mapping, descriptor, rotations, slot_counts, gate_counts, up_counts, _, _, _ = (
        _build_v41_fixture(
            intermediate=inter,
            assign="mixed",
            device=device,
            seed=898_400,
            num_experts=num_experts,
            route_num_experts=route_num_experts,
            decode_dense=False,
        )
    )
    slots = max_packed_route_slots(cap * top_k, 8, route_num_experts)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=slot_counts[0],
        tier1_num_experts=slot_counts[1],
        route_num_experts=route_num_experts,
        top_k=top_k,
        max_m_blocks=(slots + 7) // 8,
        sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_cfg,
        tier0_bits=25,
        tier1_bits=3,
        trellis_codebook="mul1",
        swiglu_limit=10.0,
        activation="silu",
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="fp32",
        warp_specialized=False,
    )
    assert launch.v41_mul1_inline_route_pack is True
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

    rng = np.random.default_rng(898_401)
    x_all = torch.from_numpy(
        rng.normal(0.0, 0.05, size=(cap, hidden)).astype(np.float32)
    ).to(device=device, dtype=torch.bfloat16)
    ids_all = torch.tensor(
        [[(r * 3 + k) % num_experts for k in range(top_k)] for r in range(cap)],
        dtype=torch.int32,
        device=device,
    )
    wts_all = torch.full((cap, top_k), 1.0 / top_k, dtype=torch.float32, device=device)

    # Warmup once before freezing kernel resolution
    _ = run_bound_mixed_trellis(x_all[:1], wts_all[:1], ids_all[:1], binding, buffers)
    torch.cuda.synchronize()

    def _poison_scratches() -> None:
        buffers.fc1.fill_(float("nan"))
        buffers.activated.fill_(float("nan"))
        buffers.fc2.fill_(float("nan"))
        buffers.fc2_scratch.view(torch.int32).fill_(0xDEADBEEF - (1 << 32))
        buffers.output.fill_(float("nan"))

    with kernel_resolution_guard("v41_mul1_decode_graph_replay"):
        for graph_m in (1, 16, 64, 80, 128):
            eager_ref = run_bound_mixed_trellis(
                x_all[:graph_m], wts_all[:graph_m], ids_all[:graph_m], binding, buffers
            ).clone()
            torch.cuda.synchronize()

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
            mem_before = torch.cuda.memory_allocated(device)

            # Replay 1 & 2 with full scratch + output poisoning (proves workspace header reset too)
            for _ in range(2):
                _poison_scratches()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated(device) == mem_before
                assert torch.equal(g_out.view(torch.int32), eager_ref.view(torch.int32)), (
                    f"Graph replay mismatch after poison at cc={cc} graph_m={graph_m}"
                )

            # Mutate inputs AND routes in place, poison scratches, replay, compare to eager
            static_x.copy_(x_all[cap - graph_m : cap])
            static_ids.copy_(ids_all[cap - graph_m : cap])
            _poison_scratches()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(device) == mem_before
            replayed_mut = g_out.clone()
            eager_mut = run_bound_mixed_trellis(
                static_x, static_wts, static_ids, binding, buffers
            ).clone()
            torch.cuda.synchronize()
            assert torch.equal(replayed_mut.view(torch.int32), eager_mut.view(torch.int32)), (
                f"Mutated graph replay mismatch at cc={cc} graph_m={graph_m}"
            )


# ---------------------------------------------------------------------------
# 6. >2 GiB Int64 weight addressing test across BOTH K2.5 (tier0) and K3 (tier1)
# ---------------------------------------------------------------------------


def test_v41_mul1_decode_big_offset_int64_addressing() -> None:
    """Live K2.5 and K3 experts parked past 2^31 bytes match slot 0 bit-for-bit on V4.1 decode."""
    device, cc = _require_sm12x()
    props = torch.cuda.get_device_properties(device)
    hidden, top_k = 5120, 6
    inter = 2304 if cc == (12, 0) else 1152
    tile_cfg = _tile_cfg_for_width(inter)
    # route_num_experts=1024 selects 10-bit local expert descriptors (max 1024 slots/tier).
    route_num_experts = 1024
    desc_bits = 10
    cap, block_m = 16, 8

    proj_u32_t0 = (hidden // 16) * (inter // 16) * trellis_tile_u32(MUL1_K2P5_BITS)
    proj_u32_t1 = (hidden // 16) * (inter // 16) * trellis_tile_u32(3)
    if inter == 2304:
        n_t0_w13, n_t0_w2 = 320, 601
        n_t1_w13, n_t1_w2 = 260, 500
        assert (n_t0_w2 - 1) * proj_u32_t0 * 4 > (1 << 31)
    else:
        n_t0_w13, n_t0_w2 = 600, 1024
        n_t1_w13, n_t1_w2 = 500, 1000
    assert (n_t0_w13 + (n_t0_w13 - 1)) * proj_u32_t0 * 4 > (1 << 31)
    assert (n_t1_w13 + (n_t1_w13 - 1)) * proj_u32_t1 * 4 > (1 << 31)
    assert (n_t1_w2 - 1) * proj_u32_t1 * 4 > (1 << 31)

    rng = np.random.default_rng(898_600)
    gt0, gsuh0, gsvh0 = _make_projection_bundle(hidden, inter, 25, rng=rng, device=device)
    ut0, usuh0, usvh0 = _make_projection_bundle(hidden, inter, 25, rng=rng, device=device)
    dt0, dsuh0, dsvh0 = _make_projection_bundle(inter, hidden, 25, rng=rng, device=device)
    gt1, gsuh1, gsvh1 = _make_projection_bundle(hidden, inter, 3, rng=rng, device=device)
    ut1, usuh1, usvh1 = _make_projection_bundle(hidden, inter, 3, rng=rng, device=device)
    dt1, dsuh1, dsvh1 = _make_projection_bundle(inter, hidden, 3, rng=rng, device=device)

    w13_t0 = torch.empty((2 * n_t0_w13 * proj_u32_t0,), dtype=torch.int32, device=device)
    w13_t0[0:proj_u32_t0].copy_(gt0.view(torch.int32).reshape(-1))
    w13_t0[(n_t0_w13 - 1) * proj_u32_t0 : n_t0_w13 * proj_u32_t0].copy_(gt0.view(torch.int32).reshape(-1))
    w13_t0[n_t0_w13 * proj_u32_t0 : (n_t0_w13 + 1) * proj_u32_t0].copy_(ut0.view(torch.int32).reshape(-1))
    w13_t0[(2 * n_t0_w13 - 1) * proj_u32_t0 : 2 * n_t0_w13 * proj_u32_t0].copy_(ut0.view(torch.int32).reshape(-1))

    w2_t0 = torch.empty((n_t0_w2 * proj_u32_t0,), dtype=torch.int32, device=device)
    w2_t0[0:proj_u32_t0].copy_(dt0.view(torch.int32).reshape(-1))
    w2_t0[(n_t0_w2 - 1) * proj_u32_t0 : n_t0_w2 * proj_u32_t0].copy_(dt0.view(torch.int32).reshape(-1))

    w13_t1 = torch.empty((2 * n_t1_w13 * proj_u32_t1,), dtype=torch.int32, device=device)
    w13_t1[0:proj_u32_t1].copy_(gt1.view(torch.int32).reshape(-1))
    w13_t1[(n_t1_w13 - 1) * proj_u32_t1 : n_t1_w13 * proj_u32_t1].copy_(gt1.view(torch.int32).reshape(-1))
    w13_t1[n_t1_w13 * proj_u32_t1 : (n_t1_w13 + 1) * proj_u32_t1].copy_(ut1.view(torch.int32).reshape(-1))
    w13_t1[(2 * n_t1_w13 - 1) * proj_u32_t1 : 2 * n_t1_w13 * proj_u32_t1].copy_(ut1.view(torch.int32).reshape(-1))

    w2_t1 = torch.empty((n_t1_w2 * proj_u32_t1,), dtype=torch.int32, device=device)
    w2_t1[0:proj_u32_t1].copy_(dt1.view(torch.int32).reshape(-1))
    w2_t1[(n_t1_w2 - 1) * proj_u32_t1 : n_t1_w2 * proj_u32_t1].copy_(dt1.view(torch.int32).reshape(-1))

    dummy_scale = torch.zeros(4, dtype=torch.uint8, device=device)
    shell0 = prepare_trellis256_moe_weights(
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=1,
        activation="silu",
        fc1_tile_n=tile_cfg[1],
        fc2_tile_n=tile_cfg[3],
        device=device,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=25,
        mul1=MUL1_MULTIPLIER,
        tile_config=tile_cfg,
        dummy_scale=dummy_scale,
    )
    tier0 = replace(
        shell0,
        num_experts=n_t0_w13,
        w13=w13_t0,
        w2=w2_t0,
        w13_global_scale=torch.ones((n_t0_w13,), dtype=torch.float32, device=device),
        w2_global_scale=torch.ones((n_t0_w2,), dtype=torch.float32, device=device),
    )
    shell1 = prepare_trellis256_moe_weights(
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=1,
        activation="silu",
        fc1_tile_n=tile_cfg[1],
        fc2_tile_n=tile_cfg[3],
        device=device,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=3,
        mul1=MUL1_MULTIPLIER,
        tile_config=tile_cfg,
        dummy_scale=dummy_scale,
        workspace=shell0.workspace,
    )
    tier1 = replace(
        shell1,
        num_experts=n_t1_w13,
        w13=w13_t1,
        w2=w2_t1,
        w13_global_scale=torch.ones((n_t1_w13,), dtype=torch.float32, device=device),
        w2_global_scale=torch.ones((n_t1_w2,), dtype=torch.float32, device=device),
    )

    total = n_t0_w13 + n_t1_w13
    # Combined experts: 0 (low K2.5), 1 (high K2.5), n_t0_w13 (low K3), n_t0_w13+1 (high K3)
    c_t1_low, c_t1_high = n_t0_w13, n_t0_w13 + 1
    g_suh_t = torch.ones((total, hidden), dtype=torch.float16, device=device)
    u_suh_t = torch.ones((total, hidden), dtype=torch.float16, device=device)
    d_svh_t = torch.ones((total, hidden), dtype=torch.float16, device=device)
    inter_t = torch.ones((total, 3 * inter), dtype=torch.float16, device=device)
    for idx in (0, 1):
        g_suh_t[idx] = gsuh0
        u_suh_t[idx] = usuh0
        d_svh_t[idx] = dsvh0
        inter_t[idx] = torch.cat((gsvh0, usvh0, dsuh0))
    for idx in (c_t1_low, c_t1_high):
        g_suh_t[idx] = gsuh1
        u_suh_t[idx] = usuh1
        d_svh_t[idx] = dsvh1
        inter_t[idx] = torch.cat((gsvh1, usvh1, dsuh1))
    rotations = MixedTrellisRotations(
        intermediate=inter_t, gate_suh=g_suh_t, up_suh=u_suh_t, down_svh=d_svh_t
    )

    # Descriptor bit `desc_bits` selects tier1 (K3); low `desc_bits` bits select tier-local slot.
    # Populate all tier0/tier1 gate+up entries so _check_descriptor_projection_counts matches.
    t1_flag = 1 << desc_bits
    desc = torch.full((3, total), -1, dtype=torch.int32, device=device)
    t0_slots = torch.arange(n_t0_w13, dtype=torch.int32, device=device)
    t0_slots[1] = n_t0_w13 - 1
    t0_slots[n_t0_w13 - 1] = 1
    desc[0, :n_t0_w13] = t0_slots
    desc[1, :n_t0_w13] = t0_slots
    t1_slots = torch.arange(n_t1_w13, dtype=torch.int32, device=device)
    t1_slots[1] = n_t1_w13 - 1
    t1_slots[n_t1_w13 - 1] = 1
    desc[0, n_t0_w13:] = t1_flag | t1_slots
    desc[1, n_t0_w13:] = t1_flag | t1_slots
    desc[2, 0] = 0
    desc[2, 1] = n_t0_w2 - 1
    desc[2, c_t1_low] = t1_flag | 0
    desc[2, c_t1_high] = t1_flag | (n_t1_w2 - 1)

    mapping = torch.full((route_num_experts,), -1, dtype=torch.int32, device=device)
    mapping[0] = 0
    mapping[1] = 1
    mapping[2] = c_t1_low
    mapping[3] = c_t1_high

    slots = max_packed_route_slots(cap * top_k, block_m, route_num_experts)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=n_t0_w13,
        tier1_num_experts=n_t1_w13,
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
    assert launch.v41_mul1_inline_route_pack is True
    binding = bind_mixed_trellis(
        tier0,
        tier1,
        mapping,
        desc.reshape(-1),
        rotations,
        launch,
        gate_experts=(n_t0_w13, n_t1_w13),
        up_experts=(n_t0_w13, n_t1_w13),
    )
    buffers = make_mixed_trellis_buffers(
        launch, device=device, sms=int(props.multi_processor_count)
    )

    x = torch.from_numpy(
        rng.normal(0.0, 0.05, size=(6, hidden)).astype(np.float32)
    ).to(device=device, dtype=torch.bfloat16)
    wts = torch.tensor([[0.25, 0.15, 0.2, 0.15, 0.15, 0.1]] * 6, dtype=torch.float32, device=device)
    ids_low = torch.tensor([[0, 2, 0, 2, 0, 2]] * 6, dtype=torch.int32, device=device)
    ids_high = torch.tensor([[1, 3, 1, 3, 1, 3]] * 6, dtype=torch.int32, device=device)

    out_low = run_bound_mixed_trellis(x, wts, ids_low, binding, buffers).clone()
    out_high = run_bound_mixed_trellis(x, wts, ids_high, binding, buffers).clone()
    torch.cuda.synchronize()
    assert torch.isfinite(out_high).all() and float(out_high.abs().max().item()) > 0.0
    assert torch.equal(out_low.view(torch.int32), out_high.view(torch.int32)), (
        f"Big-offset (>2 GiB) Int64 addressing diverged on cc={cc}"
    )


# ---------------------------------------------------------------------------
# 7. Zero-spill cuobjdump (STACK=0, LOCAL=0, LDL=0, STL=0) for core + sum
# ---------------------------------------------------------------------------


def test_v41_mul1_decode_cuobjdump_zero_spills() -> None:
    """Verify every admitted V4.1 MUL1 decode core + sum cubin has STACK=0, LOCAL=0, LDL=0, STL=0."""
    from b12x.integration.cuteafd._common import exportable_compilation

    device, cc = _require_sm12x()
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        pytest.skip("cuobjdump not found on PATH")
    props = torch.cuda.get_device_properties(device)
    widths = _admitted_widths_for_cc(cc)

    saved_cache = dict(_mt_mod._CACHE)
    try:
        for inter in widths:
            tile_cfg = _tile_cfg_for_width(inter)
            _mt_mod._CACHE.clear()
            with exportable_compilation():
                slots = max_packed_route_slots(80 * 6, 8, 384)
                launch = compile_mixed_trellis(
                    size_m=80,
                    hidden_size=5120,
                    intermediate_size=inter,
                    tier0_num_experts=6,
                    tier1_num_experts=2,
                    route_num_experts=384,
                    top_k=6,
                    max_m_blocks=(slots + 7) // 8,
                    sms=int(props.multi_processor_count),
                    max_shared_mem=int(props.shared_memory_per_block_optin),
                    force_tile_config=tile_cfg,
                    tier0_bits=25,
                    tier1_bits=3,
                    trellis_codebook="mul1",
                    swiglu_limit=10.0,
                    activation="silu",
                    moe_block_size=8,
                    rotation_input_dtype="bf16",
                    full_rotation_output_dtype="fp32",
                    warp_specialized=False,
                )
                assert launch.v41_mul1_inline_route_pack is True
                with tempfile.TemporaryDirectory() as td:
                    for tag, compiled in (
                        ("core", launch.compiled),
                        ("sum", launch.topk_sum.compiled),
                    ):
                        compiled.export_to_c(td, tag, f"cuteafd_{tag}")
                        obj_path = Path(td) / f"{tag}.o"
                        cubins = _extract_cuda_cubins(obj_path.read_bytes())
                        assert cubins, f"No embedded CUDA cubins in {obj_path}"
                        for ci, cubin in enumerate(cubins):
                            cp = Path(td) / f"{tag}_{ci}.cubin"
                            cp.write_bytes(cubin)
                            res = subprocess.check_output(
                                [cuobjdump, "-res-usage", str(cp)], text=True
                            )
                            sass = subprocess.check_output(
                                [cuobjdump, "-sass", str(cp)], text=True
                            )
                            ldl = sum(1 for ln in sass.splitlines() if " LDL" in ln)
                            stl = sum(1 for ln in sass.splitlines() if " STL" in ln)
                            assert ldl == 0 and stl == 0, (
                                f"cc={cc} I={inter} {tag}: LDL={ldl} STL={stl}"
                            )
                            found_reg = False
                            for line in res.splitlines():
                                s = line.strip()
                                if s.startswith("REG:"):
                                    found_reg = True
                                    vals = dict(
                                        tok.split(":", 1) for tok in s.split() if ":" in tok
                                    )
                                    assert int(vals.get("STACK", "0")) == 0, f"{inter} {tag}: {s}"
                                    assert int(vals.get("LOCAL", "0")) == 0, f"{inter} {tag}: {s}"
                            assert found_reg, f"No REG line in cuobjdump output for {inter} {tag}"
    finally:
        _mt_mod._CACHE.clear()
        _mt_mod._CACHE.update(saved_cache)
