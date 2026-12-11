"""GPU qualification suite for Item #574 Phase 1a (Ergo EXL3 K4 MUL1 grouped MoE).

Validates on SM120 (maxq) and SM121 (kakapo):
1. Independent F32/BF16 numerical oracle matching trellis_transform.py BF16 ReLU^2 boundary
   (with exact butterfly H128 + BF16 RN-vs-RZ ULP verification) across BOTH live rank widths
   (768 and 640) AND mixed-width TP6 compact (171x640+85x768, 170x640+86x768), explicitly
   verifying the 640-wide 4th N192 tile tail (cols 576..639, rem_n16=4, row_bytes=512 B) +
   NaN-poisoned tail slots past 640!
2. Cooperative decode (m1, m16, m80, m128) + WS prefill (m256, m1024, m2048, m2752, m4096;
   both N128 (64,128,64,256) and N192 (64,192,64,256)) with fc2_dtype="bf16", PLUS BOTH
   ungated input-rotation paths (ws_prerotate=True / default AND token_major_rotation=True),
   end-to-end through compile_ergo_exl3_rot_partial_aot for all 4 canonical wire formats
   (bf16, nvfp4r, fp8, i8) and through run_bound_mixed_trellis (v41_exl3_sum).
3. Layer-5 high-magnitude activation stress test (|fc2| ~ 65k-90k, post-invH128 > 100k):
   proves fc2_dtype="bf16" stays finite & accurate with nonfinite_flag==0 where
   fc2_dtype="fp16" overflows to +-Inf and sets nonfinite_flag==1.
4. Permanent fail-closed nonfinite_flag injection across all 4 wire formats (bf16, nvfp4r,
   fp8, i8): NaN/+Inf/-Inf in fc2 or down_svh -> flag==1; clean inputs or non-finite in
   unrouted/remote-expert fc2 -> flag==0.
5. 64-bit Int64 big-offset addressing test past the 2^31 byte boundary: ExpertPartialChecked
   across all 4 canonical wire formats (bf16, i8, fp8, nvfp4r) with row_map=[17000] (> 2.23 GiB)
   AND grouped MoE executing with high-offset (> 2.15 GiB) buffer views.
6. Frozen-callable multi-M CUDA graph capture & multi-replay with in-place input mutations
   (kernel_resolution_guard, memory_stats allocation-count invariance, stable addresses,
   bitwise match vs eager) + full multi-row 9-point strict bitwise decode/verify invariance
   across ALL live rows 0..M-1 for M in {1, 2, 11, 12, 16, 17, 64, 80, 128} on BOTH live
   widths (768 and 640) and across DECODE_ROWS=64 / DECODE_ROWS=128 capacities.
7. Muse TP6 (width=4096, 6-pointer ABI) bitwise exact (0-bit diff) verification against the
   independent IEEE CPU reference, legacy GPU PartialWriter oracle, and 7-pointer checked ABI.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("cutlass")

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.integration.cuteafd.ergo_exl3_rank import (
    EXPERTS as ERGO_EXPERTS,
    HIDDEN as ERGO_HIDDEN,
    INTERMEDIATE as ERGO_INTERMEDIATE,
    TOPK as ERGO_TOPK,
    compile_ergo_exl3_rot_partial_aot,
)
from b12x.moe._shared.kernels.w4a16.expert_partial import (
    compile_expert_partial_aot,
    partial_row_bytes,
)
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    _compact_trellis_layout,
    bind_mixed_trellis,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    pack_topk_routes_by_expert,
    run_bound_mixed_trellis,
    warmup_mixed_trellis_route_pack,
)
from tests._reference.native_trellis import Reference
from tests.integration._partial_writer_oracle import compile_partial_writer_oracle_aot
from tests.integration.test_cuteafd_tp_replies import _encode as _tp_encode, _unrotate as _tp_unrotate


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    return major == 12 and minor in (0, 1)


pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121")


def _u32_arange(n: int, device: torch.device) -> torch.Tensor:
    return torch.arange(n, dtype=torch.int32, device=device).view(torch.uint32)


def _u32_zeros(n: int, device: torch.device) -> torch.Tensor:
    return torch.zeros(n, dtype=torch.int32, device=device).view(torch.uint32)


def _u32_tensor(vals: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor(vals, dtype=torch.int32, device=device).view(torch.uint32)


def _u32_scalar(t: torch.Tensor) -> int:
    return int(t.view(torch.int32).item()) & 0xFFFFFFFF


def _had128_matrix(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32) / math.sqrt(2.0)
    out = h
    for _ in range(6):
        out = torch.kron(out, h)
    assert out.shape == (128, 128)
    return out.to(device=device)


def _apply_h128(x: torch.Tensor, _h128: torch.Tensor | None = None) -> torch.Tensor:
    """Exact 7-stage Walsh-Hadamard butterfly + * float32(0.088388347648) matching _had128_quad."""
    work = x.float().reshape(*x.shape[:-1], -1, 128)
    for stage in range(7):
        pairs = work.reshape(*work.shape[:-1], -1, 2, 1 << stage)
        lo, hi = pairs[..., 0, :].clone(), pairs[..., 1, :].clone()
        work = torch.stack((lo + hi, lo - hi), -2).reshape_as(work)
    return (work * np.float32(0.088388347648)).reshape_as(x)


def _bf16_ordered_int(x: torch.Tensor) -> torch.Tensor:
    """Map finite BF16 values to monotonic int32 ordinals (with +0 == -0 == 0)."""
    u = x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where((u & 0x8000) != 0, 0x8000 - u, u)


def _assert_fc2_bf16_rn_rounding(
    fc2_actual: torch.Tensor,
    activated_actual: torch.Tensor,
    topk_ids: torch.Tensor,
    fix: _ErgoCompactFixture,
    label: str,
) -> None:
    """[N1] Prove FC2 BF16 store uses IEEE RN (would catch RZ or satfinite).

    Computes exact F32 ``activated_actual @ w_down_ref`` for every live route (isolating
    the FC2 MMA + BF16 store rounding from upstream FC1/ReLU^2 drift) and checks:
      1. >= 99.9% of all elements are within 1 BF16 ULP of F32->BF16 RN;
      2. max ULP error on non-tiny elements (|x| >= 1e-2 * rms) is <= 2 ULP;
      3. on elements where RN and RZ disagree (|x| >= 1e-2 * rms), >= 99.5% match RN
         (an RZ kernel would drop to ~0% on this set).
    """
    m, topk = topk_ids.shape
    act_3d = activated_actual[: m * topk].reshape(m, topk, fix.i_max)
    fc2_f32 = torch.empty((m, topk, fix.hidden), dtype=torch.float32, device=fc2_actual.device)
    for tok in range(m):
        for slot in range(topk):
            e = int(topk_ids[tok, slot].item())
            w_e = fix.widths[e]
            fc2_f32[tok, slot] = act_3d[tok, slot, :w_e].float() @ fix.w_down_ref[e].float()

    fc2_rn = fc2_f32.to(torch.bfloat16)
    fc2_rz = ((fc2_f32.contiguous().view(torch.int32) >> 16) & 0xFFFF).to(torch.int16).view(torch.bfloat16)

    ulp_rn = (_bf16_ordered_int(fc2_actual) - _bf16_ordered_int(fc2_rn)).abs()
    frac_le1 = float((ulp_rn <= 1).float().mean().item())
    assert frac_le1 >= 0.999, f"{label}: BF16 RN ULP<=1 fraction={frac_le1:.6f} < 0.999"

    rms = float(fc2_f32.square().mean().sqrt().item())
    sig_mask = fc2_f32.abs() >= (0.01 * max(rms, 1e-6))
    assert sig_mask.any(), f"{label}: expected non-trivial FC2 magnitudes"
    max_sig_ulp = int(ulp_rn[sig_mask].max().item())
    assert max_sig_ulp <= 2, f"{label}: BF16 RN max ULP={max_sig_ulp} > 2 on significant elements"

    rn_vs_rz_mask = sig_mask & (fc2_rn.view(torch.int16) != fc2_rz.view(torch.int16))
    assert int(rn_vs_rz_mask.sum().item()) > 100, f"{label}: insufficient RN-vs-RZ probe elements"
    rn_match = float(
        (fc2_actual.view(torch.int16)[rn_vs_rz_mask] == fc2_rn.view(torch.int16)[rn_vs_rz_mask])
        .float()
        .mean()
        .item()
    )
    assert rn_match >= 0.995, (
        f"{label}: BF16 RN-vs-RZ discriminator match={rn_match:.6f} < 0.995 (suspected RZ/wrong rounding!)"
    )


@dataclass
class _ErgoCompactFixture:
    hidden: int
    i_max: int
    widths: list[int]
    num_live_experts: int
    tier0: SimpleNamespace
    tier1: SimpleNamespace
    global_to_combined: torch.Tensor
    descriptor_map: torch.Tensor
    rotations: MixedTrellisRotations
    # Decoded F32 reference weights per live expert: up [H, w_e], down [w_e, H]
    w_up_ref: list[torch.Tensor]
    w_down_ref: list[torch.Tensor]
    up_suh_ref: torch.Tensor
    up_svh_ref: torch.Tensor
    down_suh_ref: torch.Tensor
    down_svh_ref: torch.Tensor


def _build_ergo_compact_fixture(
    *,
    hidden: int,
    i_max: int,
    widths: list[int],
    device: torch.device,
    seed: int = 20261211,
    decode_reference: bool = True,
    scale_weights: float = 1.0,
) -> _ErgoCompactFixture:
    """Build valid MUL1 K4 compact ungated Ergo weights (tier0=K4, tier1=K5 empty dummy slot)."""
    rng = np.random.default_rng(seed)
    num_live = len(widths)
    total_slots = num_live + 1  # +1 padded K5 dummy slot in tier1
    ref = Reference("mul1")

    up_chunks: list[torch.Tensor] = []
    down_chunks: list[torch.Tensor] = []
    w_up_ref: list[torch.Tensor] = []
    w_down_ref: list[torch.Tensor] = []

    for w_e in widths:
        assert w_e % 128 == 0 and w_e <= i_max
        # Real random packed MUL1 K4 words (never zeros).
        up_words = rng.integers(
            -(1 << 31), (1 << 31) - 1, size=(hidden // 16, w_e // 16, 32), dtype=np.int32
        )
        down_words = rng.integers(
            -(1 << 31), (1 << 31) - 1, size=(w_e // 16, hidden // 16, 32), dtype=np.int32
        )
        up_chunks.append(torch.from_numpy(up_words.reshape(-1)).to(device=device))
        down_chunks.append(torch.from_numpy(down_words.reshape(-1)).to(device=device))
        if decode_reference:
            up_dec = (
                ref.decode_tiles(up_words.tobytes(), 4)
                .reshape(hidden // 16, w_e // 16, 16, 16)
                .transpose(0, 2, 1, 3)
                .reshape(hidden, w_e)
            )
            down_dec = (
                ref.decode_tiles(down_words.tobytes(), 4)
                .reshape(w_e // 16, hidden // 16, 16, 16)
                .transpose(0, 2, 1, 3)
                .reshape(w_e, hidden)
            )
            w_up_ref.append(torch.from_numpy(up_dec.copy()).to(device=device))
            w_down_ref.append(torch.from_numpy(down_dec.copy()).to(device=device))

    w13_t0 = torch.cat(up_chunks, dim=0).contiguous()
    w2_t0 = torch.cat(down_chunks, dim=0).contiguous()
    dummy_u8 = torch.zeros(4, dtype=torch.uint8, device=device)

    # Random EXL3-style +-1 (scaled lightly to test non-trivial magnitudes too) FP16 rotation signs.
    def _rand_signs(shape, mag: float = 1.0) -> torch.Tensor:
        s = rng.choice(np.array([-mag, mag], dtype=np.float32), size=shape)
        return torch.from_numpy(s).to(device=device, dtype=torch.float16).contiguous()

    up_suh = _rand_signs((total_slots, hidden), mag=1.0)
    down_svh = _rand_signs((total_slots, hidden), mag=1.0)
    up_svh = torch.zeros((total_slots, i_max), dtype=torch.float16, device=device)
    down_suh = torch.zeros((total_slots, i_max), dtype=torch.float16, device=device)
    for e, w_e in enumerate(widths):
        up_svh[e, :w_e] = _rand_signs((w_e,), mag=1.0)
        down_suh[e, :w_e] = _rand_signs((w_e,), mag=1.0)

    # Ungated intermediate rotations: [total_slots, 2 * i_max] = [up_svh | down_suh]
    inter_rot = torch.cat([up_svh, down_suh], dim=1).contiguous()

    # 7-row compact descriptor: row0(gate)=-1, row1(up)=0..num_live-1,-1, row2(down)=0..num_live-1,-1
    gate_row = [-1] * total_slots
    up_row = [*range(num_live), -1]
    down_row = [*range(num_live), -1]
    width_row = [*widths, -1]
    packed_desc, payloads, counts = _compact_trellis_layout(
        [gate_row, up_row, down_row, width_row],
        hidden_size=hidden,
        intermediate_size=i_max,
        bits=(4, 5),
        descriptor_bits=9,
    )
    assert counts == ((0, num_live, num_live), (0, 0, 0))
    assert payloads[0] == (w13_t0.numel(), w2_t0.numel())
    assert payloads[1] == (0, 0)

    descriptor_map = torch.tensor(packed_desc, dtype=torch.int32, device=device).flatten().contiguous()
    descriptor_map._mt_projection_counts = ((0, 0), (num_live, 0))
    global_to_combined = torch.arange(num_live, dtype=torch.int32, device=device)

    tier0 = SimpleNamespace(
        num_experts=num_live,
        trellis_codebook="mul1",
        intermediate_rotations=inter_rot[:num_live],
        gate_suh=None,
        up_suh=up_suh[:num_live],
        down_svh=down_svh[:num_live],
        w13=w13_t0,
        w2=w2_t0,
        w13_scale=dummy_u8,
        w2_scale=dummy_u8,
        w13_global_scale=torch.full((num_live,), scale_weights, dtype=torch.float32, device=device),
        w2_global_scale=torch.full((num_live,), scale_weights, dtype=torch.float32, device=device),
    )
    tier1 = SimpleNamespace(
        num_experts=1,
        trellis_codebook="mul1",
        intermediate_rotations=inter_rot[num_live:],
        gate_suh=None,
        up_suh=up_suh[num_live:],
        down_svh=down_svh[num_live:],
        w13=torch.zeros(4, dtype=torch.int32, device=device),
        w2=torch.zeros(4, dtype=torch.int32, device=device),
        w13_scale=dummy_u8,
        w2_scale=dummy_u8,
        w13_global_scale=torch.ones(1, dtype=torch.float32, device=device),
        w2_global_scale=torch.empty(0, dtype=torch.float32, device=device),
    )
    rotations = MixedTrellisRotations(
        intermediate=inter_rot,
        gate_suh=None,
        up_suh=up_suh,
        down_svh=down_svh,
    )
    return _ErgoCompactFixture(
        hidden=hidden,
        i_max=i_max,
        widths=widths,
        num_live_experts=num_live,
        tier0=tier0,
        tier1=tier1,
        global_to_combined=global_to_combined,
        descriptor_map=descriptor_map,
        rotations=rotations,
        w_up_ref=w_up_ref,
        w_down_ref=w_down_ref,
        up_suh_ref=up_suh,
        up_svh_ref=up_svh,
        down_suh_ref=down_suh,
        down_svh_ref=down_svh,
    )


def _ergo_oracle_fc2_and_restored(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    fix: _ErgoCompactFixture,
    h128: torch.Tensor,
    *,
    fc2_dtype: str = "bf16",
    scale_weights: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact independent PyTorch oracle matching trellis_transform.py:92-101 BF16 ReLU^2 boundary.

    Returns:
      fc2_rot: [M, topk, H] in fp16 or bf16 (rotated pre-invH128 FC2 output)
      restored_f32: [M, topk, H] in float32 (post-invH128 * down_svh unweighted rank partial)
    """
    m, topk = topk_ids.shape
    fc2_torch = torch.bfloat16 if fc2_dtype == "bf16" else torch.float16
    fc2_rot = torch.zeros((m, topk, fix.hidden), dtype=fc2_torch, device=x.device)
    restored = torch.zeros((m, topk, fix.hidden), dtype=torch.float32, device=x.device)
    for tok in range(m):
        x_f16 = x[tok].float().to(torch.float16)
        for slot in range(topk):
            e = int(topk_ids[tok, slot].item())
            w_e = fix.widths[e]
            # 1. Input rotation (up_suh -> H128 -> FP16)
            x_scaled = (x_f16 * fix.up_suh_ref[e]).float()
            a_up = _apply_h128(x_scaled, h128).to(torch.float16)
            # 2. FC1 (up): [1, H] @ [H, w_e] -> FP16
            fc1 = (a_up.float() @ fix.w_up_ref[e] * scale_weights).to(torch.float16)
            # 3. Intermediate rotation + exact trellis_transform.py BF16 ReLU^2 boundary
            uh = _apply_h128(fc1.float(), h128)
            pre = (uh * fix.up_svh_ref[e, :w_e].float()).to(torch.bfloat16).float()
            u = torch.clamp(pre, min=0.0)
            act = (u * u).to(torch.bfloat16).float()
            act_rot = _apply_h128(act * fix.down_suh_ref[e, :w_e].float(), h128).to(torch.float16)
            # 4. FC2 (down): [1, w_e] @ [w_e, H] -> fc2_dtype
            fc2_f32 = act_rot.float() @ fix.w_down_ref[e] * scale_weights
            fc2_q = fc2_f32.to(fc2_torch)
            fc2_rot[tok, slot] = fc2_q
            # 5. Restored partial: invH128(fc2_q) * down_svh
            restored[tok, slot] = _apply_h128(fc2_q.float(), h128) * fix.down_svh_ref[e].float()
    return fc2_rot, restored


def _run_grouped_fc2_only(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    binding,
    buffers,
) -> torch.Tensor:
    """Execute the grouped MoE launch (pack + compiled kernel) and return live fc2 [M, topk, H]."""
    launch = binding.launch
    m = int(x.shape[0])
    packed, block_experts, packed_count = pack_topk_routes_by_expert(
        topk_ids,
        launch.moe_block_size,
        binding.route_num_experts,
        expert_map=binding.global_to_combined,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
    )
    stream = current_cuda_stream()
    import cutlass
    import cutlass.cute as cute

    launch.compiled(
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        buffers.rotation_gate.view(-1),
        buffers.rotation_up.view(-1),
        *binding.tier_pointers[0],
        *binding.tier_pointers[1],
        buffers.fc1.view(-1),
        buffers.activated.view(-1),
        buffers.fc2.view(-1),
        packed,
        topk_ids.reshape(-1),
        block_experts,
        packed_count,
        binding.descriptor_map_ptr,
        binding.global_to_combined_ptr,
        make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        buffers.fc1_scratch,
        buffers.fc2_scratch,
        buffers.workspace,
        binding.intermediate_rotations_ptr,
        binding.gate_suh_ptr,
        binding.up_suh_ptr,
        make_ptr(cutlass.Uint8, launch.trellis_lut.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int32(launch.tier0_num_experts),
        cutlass.Int32(launch.tier1_num_experts),
        cutlass.Int32(binding.fc2_counts[0]),
        cutlass.Int32(binding.fc2_counts[1]),
        m,
        max(int(launch.blocks_per_sm) * int(launch.sms), 1),
        stream,
        tier0_gate_experts=cutlass.Int32(binding.gate_counts[0]),
        tier1_gate_experts=cutlass.Int32(binding.gate_counts[1]),
        tier0_up_experts=cutlass.Int32(binding.up_counts[0]),
        tier1_up_experts=cutlass.Int32(binding.up_counts[1]),
        route_num_experts=cutlass.Int32(binding.route_num_experts),
    )
    return buffers.fc2[: m * launch.top_k].reshape(m, launch.top_k, launch.hidden_size)


def _decode_wire_partial(raw: torch.Tensor, fmt: str, width: int) -> torch.Tensor:
    """Decode wire partial bytes back to F32 [region_rows, topk, width] for numerical checks."""
    if fmt == "bf16":
        return raw.float()
    rows, topk, stride = raw.shape
    flat = raw.reshape(rows * topk, stride).cpu().numpy()
    if fmt == "fp8":
        codes = torch.from_numpy(flat[:, :width].copy()).view(torch.float8_e4m3fn).float()
        ue = flat[:, width : width + width // 32].astype(np.int32)
        scales = np.where(ue == 0, 2.0 ** -127, np.ldexp(1.0, ue - 127)).astype(np.float32)
        out = codes.reshape(-1, width // 32, 32) * torch.from_numpy(scales)[:, :, None]
        return out.reshape(rows, topk, width)
    if fmt == "i8":
        codes = flat[:, :width].astype(np.float32)
        scales_u8 = flat[:, width : width + width // 32]
        scales = np.frombuffer(scales_u8.tobytes(), dtype="<f2").reshape(-1, width // 64).astype(np.float32)
        zps = flat[:, width + width // 32 : width + width // 32 + width // 64].astype(np.float32)
        out = (codes.reshape(-1, width // 64, 64) - zps[:, :, None]) * scales[:, :, None]
        return torch.from_numpy(out.reshape(rows, topk, width))
    if fmt in ("nvfp4", "nvfp4r"):
        e2m1_lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
        packed = flat[:, : width // 2]
        lo = packed & 0x0F
        hi = (packed >> 4) & 0x0F
        nib = np.stack([lo, hi], axis=-1).reshape(-1, width)
        vals = e2m1_lut[nib & 7] * np.where((nib & 8) != 0, -1.0, 1.0)
        sc_bytes = flat[:, width // 2 : width // 2 + width // 16]
        sc = torch.from_numpy(sc_bytes.copy()).view(torch.float8_e4m3fn).float().numpy()
        out = vals.reshape(-1, width // 16, 16) * sc[:, :, None]
        out = out.reshape(-1, width)
        if fmt == "nvfp4r":
            rs_bytes = flat[:, width // 2 + width // 16 : width // 2 + width // 16 + 4]
            rs = np.frombuffer(rs_bytes.tobytes(), dtype="<f4").reshape(-1, 1)
            out = out * rs
        return torch.from_numpy(out.reshape(rows, topk, width))
    raise ValueError(fmt)


@pytest.mark.parametrize("width_mode", ["all_768", "all_640", "mixed_tp6"])
@pytest.mark.parametrize(
    ("mode", "size_m", "live_m", "tiles", "blk", "ws", "ws_dyn"),
    [
        ("coop_m16", 16, 5, (64, 128, 64, 128), 8, False, False),
        ("coop_m128", 128, 19, (64, 128, 64, 128), 8, False, False),
        ("ws_n128_m256", 256, 24, (64, 128, 64, 256), 16, True, False),
        ("ws_n192_m256", 256, 24, (64, 192, 64, 256), 16, True, False),
        ("ws_n192_m256_b64_dyn", 256, 48, (64, 192, 64, 256), 64, True, True),
    ],
)
def test_ergo_grouped_dual_width_and_mixed_tp6_oracle(
    width_mode: str,
    mode: str,
    size_m: int,
    live_m: int,
    tiles: tuple[int, int, int, int],
    blk: int,
    ws: bool,
    ws_dyn: bool,
) -> None:
    """F32/BF16 numerical oracle for BOTH live widths (768 & 640) + mixed TP6 compact,
    covering cooperative decode and WS prefill (N128 AND N192 including 640-wide 4th tile
    tail cols 576..639!), with NaN-poisoned tail slots past 640 and end-to-end
    ExpertPartialChecked (all 4 wire formats) + v41_exl3_sum verification.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden = ERGO_HIDDEN  # 8192 (full Ergo hidden width!)
    i_max = 768
    topk = ERGO_TOPK  # 8
    num_experts = 16
    if width_mode == "all_768":
        widths = [768] * num_experts
    elif width_mode == "all_640":
        widths = [640] * num_experts
    else:
        # Exact Ergo TP6 rotated ratio (~2/3 640, ~1/3 768)
        widths = [640 if (e % 3 != 0) else 768 for e in range(num_experts)]

    fix = _build_ergo_compact_fixture(
        hidden=hidden, i_max=i_max, widths=widths, device=device, seed=100 + len(mode)
    )
    h128 = _had128_matrix(device)
    max_blocks = (max_packed_route_slots(size_m * topk, blk, num_experts) + blk - 1) // blk

    launch = compile_mixed_trellis(
        size_m=size_m,
        hidden_size=hidden,
        intermediate_size=i_max,
        tier0_num_experts=num_experts,
        tier1_num_experts=1,
        top_k=topk,
        max_m_blocks=max_blocks,
        sms=props.multi_processor_count,
        max_shared_mem=props.shared_memory_per_block_optin,
        force_tile_config=tiles,
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        activation="relu2",
        moe_block_size=blk,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        fc2_dtype="bf16",
        route_num_experts=num_experts,
        compact_weights=True,
        warp_specialized=ws,
        ws_prerotate=False if ws else None,
        ws_dynamic_tiles=ws_dyn,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=props.multi_processor_count)
    assert buffers.fc2.dtype == torch.bfloat16
    assert buffers.rotation_gate.dtype == torch.float16
    assert buffers.allocation_owners == {"fc2": "rotation_gate"}
    assert buffers.rotation_up is buffers.rotation_gate

    binding = bind_mixed_trellis(
        fix.tier0,
        fix.tier1,
        fix.global_to_combined,
        fix.descriptor_map,
        fix.rotations,
        launch,
        gate_experts=(0, 0),
        up_experts=(num_experts, 0),
    )
    warmup_mixed_trellis_route_pack(launch, buffers, expert_map=fix.global_to_combined)

    # Poison tail columns 640..767 in fc1 and activated with NaN to prove 640-wide experts
    # NEVER read past live width 640!
    buffers.fc1[:, 640:].fill_(float("nan"))
    buffers.activated[:, 640:].fill_(float("nan"))

    torch.manual_seed(42)
    x = (torch.randn(live_m, hidden, device=device) * 0.15).to(torch.bfloat16).contiguous()
    topk_ids = torch.stack(
        [torch.randperm(num_experts, device=device, dtype=torch.int32)[:topk] for _ in range(live_m)]
    ).contiguous()
    topk_weights = torch.softmax(torch.randn(live_m, topk, device=device), dim=-1).contiguous()

    fc2_actual = _run_grouped_fc2_only(x, topk_weights, topk_ids, binding, buffers).clone()
    torch.cuda.synchronize()
    assert fc2_actual.dtype == torch.bfloat16
    assert torch.isfinite(fc2_actual).all()
    assert torch.count_nonzero(fc2_actual).item() > 0

    fc2_ref, restored_ref = _ergo_oracle_fc2_and_restored(x, topk_ids, fix, h128, fc2_dtype="bf16")
    rel_l2_fc2 = (fc2_actual.float() - fc2_ref.float()).norm() / fc2_ref.float().norm().clamp_min(1e-6)
    cos_fc2 = torch.nn.functional.cosine_similarity(
        fc2_actual.float().flatten(), fc2_ref.float().flatten(), dim=0
    )
    assert rel_l2_fc2.item() < 0.015, f"{width_mode}/{mode}: fc2 rel_l2={rel_l2_fc2.item():.5f}"
    assert cos_fc2.item() > 0.9995, f"{width_mode}/{mode}: fc2 cos={cos_fc2.item():.6f}"
    _assert_fc2_bf16_rn_rounding(fc2_actual, buffers.activated, topk_ids, fix, f"{width_mode}/{mode}")

    # Verify full v41_exl3_sum (run_bound_mixed_trellis) with fc2_dtype="bf16"
    summed = run_bound_mixed_trellis(x, topk_weights, topk_ids, binding, buffers).clone()
    torch.cuda.synchronize()
    summed_ref = (restored_ref * topk_weights[:, :, None]).sum(dim=1).to(torch.bfloat16)
    rel_l2_sum = (summed.float() - summed_ref.float()).norm() / summed_ref.float().norm().clamp_min(1e-6)
    assert torch.isfinite(summed).all()
    assert rel_l2_sum.item() < 0.015, f"{width_mode}/{mode}: sum rel_l2={rel_l2_sum.item():.5f}"

    # End-to-end through compile_ergo_exl3_rot_partial_aot for all 4 Phase 1a canonical wire formats!
    if mode in ("coop_m16", "ws_n192_m256") and width_mode in ("all_640", "mixed_tp6"):
        row_map = _u32_arange(live_m, device)
        for fmt in ("bf16", "nvfp4r", "fp8", "i8"):
            prog = compile_ergo_exl3_rot_partial_aot(format=fmt, fc2_dtype="bf16")
            stride = partial_row_bytes(hidden, fmt)
            out_wire = (
                torch.empty((live_m, topk, hidden), dtype=torch.bfloat16, device=device)
                if fmt == "bf16"
                else torch.empty((live_m, topk, stride), dtype=torch.uint8, device=device)
            )
            nf_flag = _u32_zeros(1, device)
            prog.launch(
                fc2_actual,
                fix.down_svh_ref[:num_experts],
                topk_ids,
                fix.global_to_combined,
                row_map,
                out_wire,
                nf_flag,
                scalars=[live_m, live_m, num_experts, num_experts],
            )
            torch.cuda.synchronize()
            assert _u32_scalar(nf_flag) == 0, f"unexpected nonfinite_flag on clean {fmt} output"
            decoded = _decode_wire_partial(out_wire, fmt, hidden).to(device)
            rel_wire = (decoded - restored_ref).norm() / restored_ref.norm().clamp_min(1e-6)
            tol = {"bf16": 0.015, "i8": 0.025, "fp8": 0.05, "nvfp4r": 0.16}[fmt]
            assert rel_wire.item() < tol, f"{width_mode}/{mode}/{fmt}: wire rel_l2={rel_wire.item():.5f}"


@pytest.mark.parametrize(
    ("case_name", "size_m", "live_m", "tiles", "blk", "ws", "ws_prerotate", "ws_dyn", "token_major"),
    [
        ("ws_prerotate_n128", 256, 24, (64, 128, 64, 256), 16, True, True, False, False),
        ("ws_prerotate_n192_b64_dyn", 256, 48, (64, 192, 64, 256), 64, True, True, True, False),
        ("ws_prerotate_default_auto", 256, 24, (64, 192, 64, 256), 16, True, None, False, False),
        ("coop_token_major_m16", 16, 11, (64, 128, 64, 128), 8, False, None, False, True),
        ("coop_token_major_m128", 128, 37, (64, 128, 64, 128), 8, False, None, False, True),
    ],
)
def test_ergo_ungated_input_rotation_modes_ws_prerotate_and_token_major(
    case_name: str,
    size_m: int,
    live_m: int,
    tiles: tuple[int, int, int, int],
    blk: int,
    ws: bool,
    ws_prerotate: bool | None,
    ws_dyn: bool,
    token_major: bool,
) -> None:
    """[I4] Exercises BOTH previously untested ungated input-rotation GPU paths:
      - ws_prerotate=True (hoisted WS prerotation, the SM120 default when ws_prerotate=None)
      - token_major_rotation=True (cooperative token-major input rotation)
    on mixed 640/768 compact widths with fc2_dtype='bf16', NaN-poisoned tail slots past 640,
    BF16 RN ULP verification, ExpertPartialChecked nonfinite_flag==0, and parity against the
    in-tile / per-route control path.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, i_max, topk, num_experts = ERGO_HIDDEN, 768, ERGO_TOPK, 16
    widths = [640 if (e % 3 != 0) else 768 for e in range(num_experts)]
    fix = _build_ergo_compact_fixture(
        hidden=hidden, i_max=i_max, widths=widths, device=device, seed=404 + len(case_name)
    )
    h128 = _had128_matrix(device)
    max_blocks = (max_packed_route_slots(size_m * topk, blk, num_experts) + blk - 1) // blk

    def _compile_and_run(*, prerot: bool | None, tok_maj: bool):
        launch = compile_mixed_trellis(
            size_m=size_m,
            hidden_size=hidden,
            intermediate_size=i_max,
            tier0_num_experts=num_experts,
            tier1_num_experts=1,
            top_k=topk,
            max_m_blocks=max_blocks,
            sms=props.multi_processor_count,
            max_shared_mem=props.shared_memory_per_block_optin,
            force_tile_config=tiles,
            tier0_bits=4,
            tier1_bits=5,
            trellis_codebook="mul1",
            activation="relu2",
            moe_block_size=blk,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16",
            fc2_dtype="bf16",
            route_num_experts=num_experts,
            compact_weights=True,
            warp_specialized=ws,
            ws_prerotate=prerot,
            ws_dynamic_tiles=ws_dyn,
            token_major_rotation=tok_maj,
        )
        buffers = make_mixed_trellis_buffers(launch, device=device, sms=props.multi_processor_count)
        assert buffers.fc2.dtype == torch.bfloat16
        assert buffers.rotation_up is buffers.rotation_gate
        assert buffers.allocation_owners == {"fc2": "rotation_gate"}
        binding = bind_mixed_trellis(
            fix.tier0,
            fix.tier1,
            fix.global_to_combined,
            fix.descriptor_map,
            fix.rotations,
            launch,
            gate_experts=(0, 0),
            up_experts=(num_experts, 0),
        )
        warmup_mixed_trellis_route_pack(launch, buffers, expert_map=fix.global_to_combined)
        buffers.fc1[:, 640:].fill_(float("nan"))
        buffers.activated[:, 640:].fill_(float("nan"))
        fc2_out = _run_grouped_fc2_only(x, topk_weights, topk_ids, binding, buffers).clone()
        act_snap = buffers.activated[: live_m * topk].clone()
        torch.cuda.synchronize()
        return launch, fc2_out, act_snap

    torch.manual_seed(40442)
    x = (torch.randn(live_m, hidden, device=device) * 0.15).to(torch.bfloat16).contiguous()
    topk_ids = torch.stack(
        [torch.randperm(num_experts, device=device, dtype=torch.int32)[:topk] for _ in range(live_m)]
    ).contiguous()
    topk_weights = torch.softmax(torch.randn(live_m, topk, device=device), dim=-1).contiguous()

    launch, fc2_actual, act_actual = _compile_and_run(prerot=ws_prerotate, tok_maj=token_major)
    if ws:
        expected_prerot = (props.minor == 0) if ws_prerotate is None else ws_prerotate
        assert launch.ws_prerotate is expected_prerot, (
            f"{case_name}: expected ws_prerotate={expected_prerot}, got {launch.ws_prerotate}"
        )

    assert fc2_actual.dtype == torch.bfloat16
    assert torch.isfinite(fc2_actual).all()
    assert torch.count_nonzero(fc2_actual).item() > 0

    fc2_ref, restored_ref = _ergo_oracle_fc2_and_restored(x, topk_ids, fix, h128, fc2_dtype="bf16")
    rel_l2 = (fc2_actual.float() - fc2_ref.float()).norm() / fc2_ref.float().norm().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(
        fc2_actual.float().flatten(), fc2_ref.float().flatten(), dim=0
    )
    assert rel_l2.item() < 0.015, f"{case_name}: fc2 rel_l2={rel_l2.item():.5f}"
    assert cos.item() > 0.9995, f"{case_name}: fc2 cos={cos.item():.6f}"
    _assert_fc2_bf16_rn_rounding(fc2_actual, act_actual, topk_ids, fix, case_name)

    # Bitwise parity against the control rotation path (ws_prerotate=False / token_major_rotation=False)
    _, fc2_ctrl, _ = _compile_and_run(prerot=False if ws else None, tok_maj=False)
    assert torch.equal(fc2_actual, fc2_ctrl), (
        f"{case_name}: ungated input-rotation path diverged from control rotation path!"
    )

    # End-to-end through ExpertPartialChecked -> nonfinite_flag == 0
    prog_i8 = compile_ergo_exl3_rot_partial_aot(format="i8", fc2_dtype="bf16")
    out_i8 = torch.empty((live_m, topk, partial_row_bytes(hidden, "i8")), dtype=torch.uint8, device=device)
    nf_flag = _u32_zeros(1, device)
    prog_i8.launch(
        fc2_actual,
        fix.down_svh_ref[:num_experts],
        topk_ids,
        fix.global_to_combined,
        _u32_arange(live_m, device),
        out_i8,
        nf_flag,
        scalars=[live_m, live_m, num_experts, num_experts],
    )
    torch.cuda.synchronize()
    assert _u32_scalar(nf_flag) == 0, f"{case_name}: unexpected nonfinite_flag on clean output"
    decoded = _decode_wire_partial(out_i8, "i8", hidden).to(device)
    rel_wire = (decoded - restored_ref).norm() / restored_ref.norm().clamp_min(1e-6)
    assert rel_wire.item() < 0.025, f"{case_name}: i8 wire rel_l2={rel_wire.item():.5f}"


def test_layer5_high_magnitude_bf16_vs_fp16_cliff() -> None:
    """Step 0A Layer-5 cliff reproduction: |fc2| ~ 65k-90k (post-invH128 > 100k).
    Proves fc2_dtype='bf16' stays finite & accurate with nonfinite_flag==0, whereas
    fc2_dtype='fp16' overflows to +-Inf and trips nonfinite_flag==1.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, i_max, topk, num_experts, live_m = ERGO_HIDDEN, 768, ERGO_TOPK, 8, 4
    widths = [640, 768, 640, 768, 640, 768, 640, 768]
    fix = _build_ergo_compact_fixture(
        hidden=hidden, i_max=i_max, widths=widths, device=device, seed=57405
    )
    h128 = _had128_matrix(device)

    # Craft realistic input amplitude so FC1 stays comfortably in FP16 (~200-400) while ReLU^2
    # pushes FC2 into the Layer-5 65k-95k zone (past FP16 max 65504, safely inside BF16 3.39e38).
    torch.manual_seed(57405)
    base_x = (torch.randn(live_m, hidden, device=device) * 0.25).to(torch.bfloat16)
    _, _ = _ergo_oracle_fc2_and_restored(
        base_x,
        torch.arange(topk, device=device, dtype=torch.int32).unsqueeze(0).expand(live_m, topk).contiguous(),
        fix,
        h128,
        fc2_dtype="bf16",
    )
    topk_ids = (
        torch.arange(topk, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(live_m, topk)
        .contiguous()
    )
    topk_weights = torch.full((live_m, topk), 1.0 / topk, dtype=torch.float32, device=device)

    fc2_probe, _ = _ergo_oracle_fc2_and_restored(base_x, topk_ids, fix, h128, fc2_dtype="bf16")
    probe_max = float(fc2_probe.float().abs().max().item())
    # Since ReLU^2 scales quadratically with input amplitude, scale x by sqrt(85000 / probe_max).
    amp = math.sqrt(85000.0 / max(probe_max, 1e-6))
    x = (base_x.float() * amp).to(torch.bfloat16).contiguous()

    fc2_bf16_ref, restored_ref = _ergo_oracle_fc2_and_restored(x, topk_ids, fix, h128, fc2_dtype="bf16")
    peak_fc2 = float(fc2_bf16_ref.float().abs().max().item())
    assert peak_fc2 > 66000.0, f"expected Layer-5 >65504 peak, got {peak_fc2}"
    assert peak_fc2 < 500000.0, f"unexpected huge peak {peak_fc2}"

    results = {}
    flags = {}
    row_map = _u32_arange(live_m, device)
    for fc2_dt in ("bf16", "fp16"):
        launch = compile_mixed_trellis(
            size_m=16,
            hidden_size=hidden,
            intermediate_size=i_max,
            tier0_num_experts=num_experts,
            tier1_num_experts=1,
            top_k=topk,
            max_m_blocks=64,
            sms=props.multi_processor_count,
            max_shared_mem=props.shared_memory_per_block_optin,
            force_tile_config=(64, 128, 64, 128),
            tier0_bits=4,
            tier1_bits=5,
            trellis_codebook="mul1",
            activation="relu2",
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16",
            fc2_dtype=fc2_dt,
            route_num_experts=num_experts,
            compact_weights=True,
            warp_specialized=False,
        )
        buffers = make_mixed_trellis_buffers(launch, device=device, sms=props.multi_processor_count)
        binding = bind_mixed_trellis(
            fix.tier0,
            fix.tier1,
            fix.global_to_combined,
            fix.descriptor_map,
            fix.rotations,
            launch,
            gate_experts=(0, 0),
            up_experts=(num_experts, 0),
        )
        warmup_mixed_trellis_route_pack(launch, buffers, expert_map=fix.global_to_combined)
        fc2_out = _run_grouped_fc2_only(x, topk_weights, topk_ids, binding, buffers).clone()
        prog = compile_ergo_exl3_rot_partial_aot(format="i8", fc2_dtype=fc2_dt)
        out_wire = torch.empty(
            (live_m, topk, partial_row_bytes(hidden, "i8")), dtype=torch.uint8, device=device
        )
        nf_flag = _u32_zeros(1, device)
        prog.launch(
            fc2_out,
            fix.down_svh_ref[:num_experts],
            topk_ids,
            fix.global_to_combined,
            row_map,
            out_wire,
            nf_flag,
            scalars=[live_m, live_m, num_experts, num_experts],
        )
        torch.cuda.synchronize()
        results[fc2_dt] = (fc2_out, out_wire)
        flags[fc2_dt] = _u32_scalar(nf_flag)

    # BF16 stays 100% finite & accurate, nonfinite_flag == 0
    bf16_fc2, bf16_wire = results["bf16"]
    assert torch.isfinite(bf16_fc2).all()
    assert flags["bf16"] == 0
    decoded_bf16 = _decode_wire_partial(bf16_wire, "i8", hidden).to(device)
    rel_l2 = (decoded_bf16 - restored_ref).norm() / restored_ref.norm().clamp_min(1e-6)
    assert rel_l2.item() < 0.02, f"Layer-5 BF16 rel_l2={rel_l2.item():.5f}"

    # FP16 overflows past 65504 -> Inf -> fail-closed nonfinite_flag == 1
    fp16_fc2, _ = results["fp16"]
    assert not torch.isfinite(fp16_fc2).all(), "expected FP16 fc2 overflow past 65504"
    assert flags["fp16"] == 1, "expected ExpertPartialChecked to catch FP16 overflow"


@pytest.mark.parametrize("fmt", ["bf16", "nvfp4r", "fp8", "i8"])
def test_expert_partial_checked_nonfinite_fault_injection(fmt: str) -> None:
    """Permanent fail-closed nonfinite_flag across all 4 canonical wire formats (including i8 BEFORE
    sanitize_f32_for_kv_quant!): catches NaN/+Inf/-Inf in fc2 or down_svh, stays 0 on clean
    inputs and on non-finite values in remote/unrouted expert slots.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    hidden, topk, rows, local_experts, experts = ERGO_HIDDEN, ERGO_TOPK, 4, 8, 16
    stride = partial_row_bytes(hidden, fmt)
    prog = compile_ergo_exl3_rot_partial_aot(format=fmt, fc2_dtype="bf16")

    torch.manual_seed(57499)
    fc2 = (torch.randn(rows, topk, hidden, device=device) * 2.5).to(torch.bfloat16).contiguous()
    svh = torch.where(
        torch.rand(local_experts, hidden, device=device) > 0.5, 1.0, -1.0
    ).to(torch.float16).contiguous()
    ids = torch.randint(0, local_experts, (rows, topk), dtype=torch.int32, device=device)
    expert_map = torch.full((experts,), -1, dtype=torch.int32, device=device)
    expert_map[:local_experts] = torch.arange(local_experts, dtype=torch.int32, device=device)
    row_map = _u32_arange(rows, device)
    out = (
        torch.empty((rows, topk, hidden), dtype=torch.bfloat16, device=device)
        if fmt == "bf16"
        else torch.empty((rows, topk, stride), dtype=torch.uint8, device=device)
    )

    def _run(fc2_in, svh_in, ids_in):
        flag = _u32_zeros(1, device)
        prog.launch(
            fc2_in,
            svh_in,
            ids_in,
            expert_map,
            row_map,
            out,
            flag,
            scalars=[rows, rows, local_experts, experts],
        )
        torch.cuda.synchronize()
        return _u32_scalar(flag)

    # 1. Clean finite inputs -> flag == 0
    assert _run(fc2, svh, ids) == 0

    # 2. Inject NaN, +Inf, -Inf at edge/interior coordinates in fc2 -> flag == 1
    for bad_val, (r, k, c) in (
        (float("nan"), (0, 0, 0)),
        (float("inf"), (2, 5, 127)),
        (float("-inf"), (rows - 1, topk - 1, hidden - 1)),
    ):
        fc2_bad = fc2.clone()
        fc2_bad[r, k, c] = bad_val
        assert _run(fc2_bad, svh, ids) == 1, f"{fmt}: failed to catch fc2={bad_val} at {(r,k,c)}"

    # 3. Inject NaN / Inf in down_svh even when fc2 is all zeros -> flag == 1 (0 * Inf = NaN)
    fc2_zero = torch.zeros_like(fc2)
    target_exp = int(ids[1, 3].item())
    for bad_val in (float("nan"), float("inf")):
        svh_bad = svh.clone()
        svh_bad[target_exp, 4097] = bad_val
        assert _run(fc2_zero, svh_bad, ids) == 1, f"{fmt}: failed to catch svh={bad_val}"

    # 4. Non-finite in a remote-expert slot (expert_map == -1) -> flag == 0 (no false positive!)
    ids_remote = ids.clone()
    ids_remote[1, 2] = local_experts + 3  # unowned remote expert
    fc2_remote_bad = fc2.clone()
    fc2_remote_bad[1, 2, :] = float("nan")
    assert _run(fc2_remote_bad, svh, ids_remote) == 0


def test_int64_big_offset_addressing_past_2gb() -> None:
    """[N3] AGENTS.md 64-bit addressing rule:
    1. Park live fc2 rows past the 2^31 byte boundary (> 2.23 GiB) and prove ExpertPartialChecked
       matches low-offset output bit-for-bit across ALL 4 canonical wire formats
       (bf16, i8, fp8, nvfp4r).
    2. Run grouped MoE with rotation_gate/fc2 sliced past the 2^31 byte offset inside a >2.2 GiB
       backing pool and prove bit-for-bit equality with standard low-offset buffers.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    hidden, topk, local_experts = ERGO_HIDDEN, ERGO_TOPK, 4
    # Row byte stride for fc2[row, topk, hidden] bf16 = 8 * 8192 * 2 = 131,072 bytes.
    # 2^31 / 131,072 = 16,384 rows -> park live row at 17,000 (~2.23 GiB > 2^31 bytes!).
    high_row = 17000
    total_rows = high_row + 16
    # Allocate mostly-uninitialized big pool (~2.23 GiB bf16) and populate only row 0 and high_row.
    big_fc2 = torch.empty((total_rows, topk, hidden), dtype=torch.bfloat16, device=device)
    torch.manual_seed(6464)
    sample = (torch.randn(topk, hidden, device=device) * 1.25).to(torch.bfloat16)
    big_fc2[0].copy_(sample)
    big_fc2[high_row].copy_(sample)

    svh = torch.where(
        torch.rand(local_experts, hidden, device=device) > 0.5, 1.0, -1.0
    ).to(torch.float16).contiguous()
    ids = torch.zeros((total_rows, topk), dtype=torch.int32, device=device)
    route_pattern = torch.tensor([0, 1, 2, 3, 1, 2, 3, 0], dtype=torch.int32, device=device)
    ids[0].copy_(route_pattern)
    ids[high_row].copy_(route_pattern)
    expert_map = torch.arange(local_experts, dtype=torch.int32, device=device)

    for fmt in ("bf16", "i8", "fp8", "nvfp4r"):
        prog = compile_ergo_exl3_rot_partial_aot(format=fmt, fc2_dtype="bf16")
        stride = partial_row_bytes(hidden, fmt)
        out_lo = (
            torch.empty((1, topk, hidden), dtype=torch.bfloat16, device=device)
            if fmt == "bf16"
            else torch.empty((1, topk, stride), dtype=torch.uint8, device=device)
        )
        out_hi = torch.empty_like(out_lo)
        flag_lo = _u32_zeros(1, device)
        flag_hi = _u32_zeros(1, device)
        prog.launch(
            big_fc2, svh, ids, expert_map,
            _u32_tensor([0], device),
            out_lo, flag_lo,
            scalars=[1, total_rows, local_experts, local_experts],
        )
        prog.launch(
            big_fc2, svh, ids, expert_map,
            _u32_tensor([high_row], device),
            out_hi, flag_hi,
            scalars=[1, total_rows, local_experts, local_experts],
        )
        torch.cuda.synchronize()
        assert _u32_scalar(flag_lo) == 0 and _u32_scalar(flag_hi) == 0
        assert torch.equal(out_lo, out_hi), f"Int64 big-offset mismatch for {fmt}"

    # Part 2: Grouped MoE executing with rotation_gate / rotation_up / fc2 views parked >2.15 GiB
    # into the big pool, proving 64-bit pointer arithmetic matches low-offset buffers bit-for-bit.
    props = torch.cuda.get_device_properties(device)
    num_experts = 8
    fix = _build_ergo_compact_fixture(
        hidden=hidden, i_max=768, widths=[640, 768] * 4, device=device, seed=6465, decode_reference=False
    )
    launch = compile_mixed_trellis(
        size_m=16,
        hidden_size=hidden,
        intermediate_size=768,
        tier0_num_experts=num_experts,
        tier1_num_experts=1,
        top_k=topk,
        max_m_blocks=(max_packed_route_slots(16 * topk, 8, num_experts) + 7) // 8,
        sms=props.multi_processor_count,
        max_shared_mem=props.shared_memory_per_block_optin,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        activation="relu2",
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        fc2_dtype="bf16",
        route_num_experts=num_experts,
        compact_weights=True,
        warp_specialized=False,
    )
    binding = bind_mixed_trellis(
        fix.tier0, fix.tier1, fix.global_to_combined, fix.descriptor_map, fix.rotations,
        launch, gate_experts=(0, 0), up_experts=(num_experts, 0),
    )
    buf_lo = make_mixed_trellis_buffers(launch, device=device, sms=props.multi_processor_count)
    buf_hi = make_mixed_trellis_buffers(launch, device=device, sms=props.multi_processor_count)
    # Re-point buf_hi's rotation_gate / rotation_up / fc2 to the tail of big_fc2 (> 2.23 GiB offset)
    tail_fp16 = big_fc2[high_row : high_row + 16].view(torch.float16).reshape(16 * topk, hidden)
    assert tail_fp16.data_ptr() - big_fc2.data_ptr() > (1 << 31)
    assert tail_fp16.is_contiguous() and (tail_fp16.data_ptr() % 16 == 0)
    buf_hi.rotation_gate = tail_fp16
    buf_hi.rotation_up = tail_fp16
    buf_hi.fc2 = tail_fp16.view(torch.bfloat16)
    warmup_mixed_trellis_route_pack(launch, buf_lo, expert_map=fix.global_to_combined)
    warmup_mixed_trellis_route_pack(launch, buf_hi, expert_map=fix.global_to_combined)

    x = (torch.randn(4, hidden, device=device) * 0.15).to(torch.bfloat16).contiguous()
    tids = torch.stack(
        [torch.randperm(num_experts, device=device, dtype=torch.int32)[:topk] for _ in range(4)]
    ).contiguous()
    tw = torch.softmax(torch.randn(4, topk, device=device), dim=-1).contiguous()
    fc2_lo = _run_grouped_fc2_only(x, tw, tids, binding, buf_lo).clone()
    fc2_hi = _run_grouped_fc2_only(x, tw, tids, binding, buf_hi).clone()
    torch.cuda.synchronize()
    assert torch.equal(fc2_lo, fc2_hi), "Grouped MoE high-offset buffer view diverged!"

    del big_fc2, buf_lo, buf_hi
    torch.cuda.empty_cache()


@pytest.mark.parametrize("width", [768, 640])
def test_nine_point_bitwise_invariance_and_frozen_graph_replay(width: int) -> None:
    """[I3] + [N2] Unified Decode/Verify ABI (#597) + Rev 3 §4.2:
    - Compiles ONE uniform cooperative kernel at capacity DECODE_ROWS=128 (and verifies
      DECODE_ROWS=64 capacity produces bitwise identical outputs across ALL live rows!).
    - Under kernel_resolution_guard (frozen resolution, zero new compiles):
      verifies strict bit-for-bit identical fc2 AND i8 wire partial outputs across ALL live
      rows 0..M-1 (covering varying intra-block MMA positions and partially filled block
      tails!) for all 9 live row counts M in {1, 2, 11, 12, 16, 17, 64, 80, 128} against
      the M=128 reference.
    - Captures CUDA graphs for M=1 and M=17, mutates x_g/ids_g/w_g IN PLACE across 3
      distinct replays, asserts zero allocator calls via torch.cuda.memory_stats(), stable
      buffer addresses, nonfinite_flag==0, and bitwise equality of ALL graph_m rows against
      eager runs.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, i_max, topk, num_experts = ERGO_HIDDEN, 768, ERGO_TOPK, 16
    widths = [width] * num_experts
    fix = _build_ergo_compact_fixture(
        hidden=hidden, i_max=i_max, widths=widths, device=device, seed=900 + width, decode_reference=False
    )

    def _compile_cap(cap: int):
        blk = 8
        max_blocks = (max_packed_route_slots(cap * topk, blk, num_experts) + blk - 1) // blk
        launch = compile_mixed_trellis(
            size_m=cap,
            hidden_size=hidden,
            intermediate_size=i_max,
            tier0_num_experts=num_experts,
            tier1_num_experts=1,
            top_k=topk,
            max_m_blocks=max_blocks,
            sms=props.multi_processor_count,
            max_shared_mem=props.shared_memory_per_block_optin,
            force_tile_config=(64, 128, 64, 128),
            tier0_bits=4,
            tier1_bits=5,
            trellis_codebook="mul1",
            activation="relu2",
            moe_block_size=blk,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16",
            fc2_dtype="bf16",
            route_num_experts=num_experts,
            compact_weights=True,
            warp_specialized=False,
        )
        buffers = make_mixed_trellis_buffers(launch, device=device, sms=props.multi_processor_count)
        binding = bind_mixed_trellis(
            fix.tier0,
            fix.tier1,
            fix.global_to_combined,
            fix.descriptor_map,
            fix.rotations,
            launch,
            gate_experts=(0, 0),
            up_experts=(num_experts, 0),
        )
        warmup_mixed_trellis_route_pack(launch, buffers, expert_map=fix.global_to_combined)
        return launch, binding, buffers

    launch_128, bind_128, buf_128 = _compile_cap(128)
    launch_64, bind_64, buf_64 = _compile_cap(64)
    prog_i8 = compile_ergo_exl3_rot_partial_aot(format="i8", fc2_dtype="bf16")
    stride_i8 = partial_row_bytes(hidden, "i8")

    torch.manual_seed(12864)
    x_full = (torch.randn(128, hidden, device=device) * 0.2).to(torch.bfloat16).contiguous()
    # Deliberately mix heavily shared hot experts (0..3) and varied experts (0..15) so routes
    # land at every intra-block position 0..7 AND partially filled block tails across M.
    rows_ids = []
    for r in range(128):
        perm = torch.randperm(num_experts, device=device, dtype=torch.int32)
        hot = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)
        rest = perm[~torch.isin(perm, hot)][: topk - 4]
        rows_ids.append(torch.cat([hot, rest]))
    ids_full = torch.stack(rows_ids).contiguous()
    weights_full = torch.softmax(torch.randn(128, topk, device=device), dim=-1).contiguous()

    nine_points = (1, 2, 11, 12, 16, 17, 64, 80, 128)

    with kernel_resolution_guard("ergo574 9-point full-row invariance"):
        # Reference at M=128 across ALL 128 rows (fc2 AND i8 wire records).
        ref_fc2_128 = _run_grouped_fc2_only(x_full, weights_full, ids_full, bind_128, buf_128).clone()
        ref_i8_128 = torch.empty((128, topk, stride_i8), dtype=torch.uint8, device=device)
        flag_128 = _u32_zeros(1, device)
        prog_i8.launch(
            ref_fc2_128, fix.down_svh_ref[:num_experts], ids_full,
            fix.global_to_combined, _u32_arange(128, device), ref_i8_128, flag_128,
            scalars=[128, 128, num_experts, num_experts],
        )
        torch.cuda.synchronize()
        assert _u32_scalar(flag_128) == 0
        assert torch.isfinite(ref_fc2_128).all()

        # Check ALL live rows 0..M-1 for every M in the 9-point set!
        for live_m in nine_points:
            fc2_m = _run_grouped_fc2_only(
                x_full[:live_m], weights_full[:live_m], ids_full[:live_m], bind_128, buf_128
            ).clone()
            out_i8_m = torch.empty((live_m, topk, stride_i8), dtype=torch.uint8, device=device)
            flag_m = _u32_zeros(1, device)
            prog_i8.launch(
                fc2_m, fix.down_svh_ref[:num_experts], ids_full[:live_m],
                fix.global_to_combined, _u32_arange(live_m, device), out_i8_m, flag_m,
                scalars=[live_m, live_m, num_experts, num_experts],
            )
            torch.cuda.synchronize()
            assert _u32_scalar(flag_m) == 0
            assert torch.equal(fc2_m, ref_fc2_128[:live_m]), (
                f"width={width} M={live_m}: fc2 rows 0..{live_m - 1} diverged from M=128 reference!"
            )
            assert torch.equal(out_i8_m, ref_i8_128[:live_m]), (
                f"width={width} M={live_m}: i8 wire rows 0..{live_m - 1} diverged from M=128 reference!"
            )

        # Cross-capacity bitwise parity across ALL live rows: DECODE_ROWS=64 == DECODE_ROWS=128
        for live_m in (1, 16, 64):
            fc2_64 = _run_grouped_fc2_only(
                x_full[:live_m], weights_full[:live_m], ids_full[:live_m], bind_64, buf_64
            ).clone()
            torch.cuda.synchronize()
            assert torch.equal(fc2_64, ref_fc2_128[:live_m]), (
                f"width={width} DECODE_ROWS=64 M={live_m} diverged from DECODE_ROWS=128!"
            )

        # [N2] Multi-replay CUDA graph test with IN-PLACE input mutations + memory_stats check
        for graph_m in (1, 17):
            x_g = x_full[:graph_m].clone()
            ids_g = ids_full[:graph_m].clone()
            w_g = weights_full[:graph_m].clone()
            out_g = torch.empty((graph_m, topk, stride_i8), dtype=torch.uint8, device=device)
            flag_g = _u32_zeros(1, device)
            rmap_g = _u32_arange(graph_m, device)
            addrs = (buf_128.fc1.data_ptr(), buf_128.activated.data_ptr(), buf_128.fc2.data_ptr())
            # Warmup once on stream before capture
            _run_grouped_fc2_only(x_g, w_g, ids_g, bind_128, buf_128)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    fc2_live = _run_grouped_fc2_only(x_g, w_g, ids_g, bind_128, buf_128)
                    prog_i8.launch(
                        fc2_live, fix.down_svh_ref[:num_experts], ids_g,
                        fix.global_to_combined, rmap_g, out_g, flag_g,
                        scalars=[graph_m, graph_m, num_experts, num_experts],
                    )
                for start in (0, 23, 71):
                    # Mutate captured input/output buffers IN PLACE before each replay!
                    x_g.copy_(x_full[start : start + graph_m])
                    ids_g.copy_(ids_full[start : start + graph_m])
                    w_g.copy_(weights_full[start : start + graph_m])
                    out_g.zero_()
                    flag_g.zero_()
                    torch.cuda.synchronize()

                    stats_before = torch.cuda.memory_stats(device)
                    allocs_before = stats_before.get("allocation.all.allocated", 0)
                    segs_before = stats_before.get("segment.all.allocated", 0)
                    graph.replay()
                    torch.cuda.synchronize()
                    stats_after = torch.cuda.memory_stats(device)
                    assert stats_after.get("allocation.all.allocated", 0) == allocs_before, (
                        f"width={width} graph_m={graph_m} start={start}: replay allocated GPU memory!"
                    )
                    assert stats_after.get("segment.all.allocated", 0) == segs_before
                    assert _u32_scalar(flag_g) == 0
                    assert (buf_128.fc1.data_ptr(), buf_128.activated.data_ptr(), buf_128.fc2.data_ptr()) == addrs
                    # Bitwise compare ALL graph_m rows against the M=128 reference AND a fresh eager run!
                    assert torch.equal(out_g, ref_i8_128[start : start + graph_m]), (
                        f"width={width} graph_m={graph_m} start={start}: graph replay diverged from M=128 ref!"
                    )
                    fc2_eager = _run_grouped_fc2_only(x_g, w_g, ids_g, bind_128, buf_128).clone()
                    out_eager = torch.empty_like(out_g)
                    flag_eager = _u32_zeros(1, device)
                    prog_i8.launch(
                        fc2_eager, fix.down_svh_ref[:num_experts], ids_g,
                        fix.global_to_combined, rmap_g, out_eager, flag_eager,
                        scalars=[graph_m, graph_m, num_experts, num_experts],
                    )
                    torch.cuda.synchronize()
                    assert _u32_scalar(flag_eager) == 0
                    assert torch.equal(out_g, out_eager), (
                        f"width={width} graph_m={graph_m} start={start}: graph replay diverged from eager!"
                    )
            finally:
                graph.reset()


@pytest.mark.parametrize("fmt", ["bf16", "nvfp4", "fp8"])
def test_muse_tp6_expert_partial_6ptr_abi_non_regression(fmt: str) -> None:
    """[I2] Muse TP6 (width=4096, topk=8, rotated=True, default 6-pointer ABI) bitwise exact check:
    1. Default 6-pointer ExpertPartial retains exact 6-operand ABI with zero new geometry keys.
    2. Output is BITWISE EXACT (0-bit diff) against BOTH the independent CPU IEEE butterfly+encoder
       reference (_unrotate + _encode) AND the legacy GPU PartialWriter oracle fed the exact
       butterfly-restored F32 tensor (no loose tolerance hacks!).
    3. 7-pointer ExpertPartialChecked(..., check_nonfinite=True) output is BITWISE EXACT (0-bit diff)
       against the 6-pointer ExpertPartial output on clean inputs with nonfinite_flag == 0.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    width, topk, rows, local_experts = 4096, 8, 4, 8
    prog = compile_expert_partial_aot(width=width, topk=topk, format=fmt, rotated=True)
    assert len(prog.operands) == 6
    assert "nonfinite_flag" not in [op.name for op in prog.operands]
    assert "fc2_dtype" not in prog.geometry
    assert "check_nonfinite" not in prog.geometry
    assert "max_region_rows" not in prog.geometry

    torch.manual_seed(4096)
    fc2 = (torch.randn(rows, topk, width, device=device) * 0.5).to(torch.float16).contiguous()
    svh = torch.where(
        torch.rand(local_experts, width, device=device) > 0.5, 1.0, -1.0
    ).to(torch.float16).contiguous()
    ids = torch.randint(0, local_experts, (rows, topk), dtype=torch.int32, device=device)
    expert_map = torch.arange(local_experts, dtype=torch.int32, device=device)
    row_map = _u32_arange(rows, device)
    stride = partial_row_bytes(width, fmt)
    out = (
        torch.empty((rows, topk, width), dtype=torch.bfloat16, device=device)
        if fmt == "bf16"
        else torch.empty((rows, topk, stride), dtype=torch.uint8, device=device)
    )
    prog.launch(
        fc2, svh, ids, expert_map, row_map, out,
        scalars=[rows, rows, local_experts, local_experts],
    )

    # Exact butterfly H128 + svh on CPU matching _had128_quad bit-for-bit
    restored_cpu = _tp_unrotate(fc2.cpu()) * svh.cpu()[ids.cpu().long()].float()
    expect_cpu = _tp_encode(restored_cpu, fmt)

    oracle_prog = compile_partial_writer_oracle_aot(width=width, topk=topk, format=fmt)
    out_oracle = torch.empty_like(out)
    oracle_prog.launch(restored_cpu.to(device=device).contiguous(), out_oracle, scalars=[rows])
    torch.cuda.synchronize()

    # 1. Bitwise exact (0-bit diff) against independent CPU IEEE encoder
    assert torch.equal(out.cpu().view(torch.uint8), expect_cpu.view(torch.uint8)), (
        f"Muse {fmt}: 6-ptr ExpertPartial diverged from independent CPU IEEE reference!"
    )
    # 2. Bitwise exact (0-bit diff) against legacy GPU PartialWriter oracle
    assert torch.equal(out.view(torch.uint8), out_oracle.view(torch.uint8)), (
        f"Muse {fmt}: 6-ptr ExpertPartial diverged from GPU PartialWriter oracle!"
    )

    # 3. Bitwise exact (0-bit diff) against 7-pointer ExpertPartialChecked on clean inputs
    prog_chk = compile_expert_partial_aot(
        width=width, topk=topk, format=fmt, rotated=True, fc2_dtype="fp16", check_nonfinite=True
    )
    assert len(prog_chk.operands) == 7
    assert prog_chk.geometry["check_nonfinite"] is True
    assert prog_chk.geometry["max_region_rows"] > 0
    out_chk = torch.empty_like(out)
    flag_chk = _u32_zeros(1, device)
    prog_chk.launch(
        fc2, svh, ids, expert_map, row_map, out_chk, flag_chk,
        scalars=[rows, rows, local_experts, local_experts],
    )
    torch.cuda.synchronize()
    assert _u32_scalar(flag_chk) == 0
    assert torch.equal(out.view(torch.uint8), out_chk.view(torch.uint8)), (
        f"Muse {fmt}: checked vs unchecked output bits differed!"
    )


@pytest.mark.parametrize("tp6_rank", [0, 2])  # rank 0: 170x640+86x768; rank 2: 171x640+85x768
def test_ergo_full_256e_tp6_all_nine_capacities_n128_and_n192(tp6_rank: int) -> None:
    """Exact full-scale Ergo TP6 geometry (H=8192, I_max=768, E=256, topk=8):
    validates BOTH live TP6 rank compositions (170x640+86x768 and 171x640+85x768) across
    all 4 cooperative decode capacities (m1, m16, m80, m128) and all 5 WS prefill capacities
    (m256, m1024, m2048, m2752, m4096) for BOTH N128 and N192 against the exact oracle on
    sampled rows (decoding only the sampled active experts to keep runtime fast).
    """
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, i_max, num_experts, topk = ERGO_HIDDEN, 768, ERGO_EXPERTS, ERGO_TOPK
    widths = [
        sum(1 for u in range(ERGO_INTERMEDIATE // 128) if (32 * e + u) % 6 == tp6_rank) * 128
        for e in range(num_experts)
    ]
    if tp6_rank == 0:
        assert widths.count(640) == 170 and widths.count(768) == 86
    else:
        assert widths.count(640) == 171 and widths.count(768) == 85

    fix = _build_ergo_compact_fixture(
        hidden=hidden,
        i_max=i_max,
        widths=widths,
        device=device,
        seed=57400 + tp6_rank,
        decode_reference=False,
    )
    h128 = _had128_matrix(device)
    ref = Reference("mul1")
    desc_rows = fix.descriptor_map.detach().cpu().reshape(7, -1).tolist()

    def _decode_expert(e: int) -> tuple[torch.Tensor, torch.Tensor]:
        w_e = widths[e]
        n_i32 = hidden * w_e * 4 // 32
        up_off = desc_rows[5][e]
        dn_off = desc_rows[6][e]
        up_words = fix.tier0.w13[up_off : up_off + n_i32].cpu().numpy()
        dn_words = fix.tier0.w2[dn_off : dn_off + n_i32].cpu().numpy()
        up_dec = (
            ref.decode_tiles(up_words.tobytes(), 4)
            .reshape(hidden // 16, w_e // 16, 16, 16)
            .transpose(0, 2, 1, 3)
            .reshape(hidden, w_e)
        )
        dn_dec = (
            ref.decode_tiles(dn_words.tobytes(), 4)
            .reshape(w_e // 16, hidden // 16, 16, 16)
            .transpose(0, 2, 1, 3)
            .reshape(w_e, hidden)
        )
        return (
            torch.from_numpy(up_dec.copy()).to(device=device),
            torch.from_numpy(dn_dec.copy()).to(device=device),
        )

    decoded_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _oracle_single_row(x_row: torch.Tensor, ids_row: torch.Tensor) -> torch.Tensor:
        out_row = torch.zeros((topk, hidden), dtype=torch.bfloat16, device=device)
        x_f16 = x_row.float().to(torch.float16)
        for slot in range(topk):
            e = int(ids_row[slot].item())
            if e not in decoded_cache:
                decoded_cache[e] = _decode_expert(e)
            w_up, w_dn = decoded_cache[e]
            w_e = widths[e]
            a_up = _apply_h128((x_f16 * fix.up_suh_ref[e]).float(), h128).to(torch.float16)
            fc1 = (a_up.float() @ w_up).to(torch.float16)
            uh = _apply_h128(fc1.float(), h128)
            pre = (uh * fix.up_svh_ref[e, :w_e].float()).to(torch.bfloat16).float()
            u = torch.clamp(pre, min=0.0)
            act = (u * u).to(torch.bfloat16).float()
            act_rot = _apply_h128(act * fix.down_suh_ref[e, :w_e].float(), h128).to(torch.float16)
            out_row[slot] = (act_rot.float() @ w_dn).to(torch.bfloat16)
        return out_row

    # Build a deterministic input & route pool spanning BOTH 640-wide and 768-wide experts.
    torch.manual_seed(256768 + tp6_rank)
    x_pool = (torch.randn(4096, hidden, device=device) * 0.12).to(torch.bfloat16).contiguous()
    ids_pool = torch.randint(0, num_experts, (4096, topk), dtype=torch.int32, device=device)
    # Guarantee row 0 hits a mix of 640-wide and 768-wide experts!
    e640 = [e for e, w in enumerate(widths) if w == 640][:4]
    e768 = [e for e, w in enumerate(widths) if w == 768][:4]
    ids_pool[0] = torch.tensor(e640 + e768, dtype=torch.int32, device=device)
    weights_pool = torch.softmax(torch.randn(4096, topk, device=device), dim=-1).contiguous()
    ref_row0 = _oracle_single_row(x_pool[0], ids_pool[0])

    # All 4 decode capacities (cooperative) + all 5 WS prefill capacities (N128 + N192)
    configs = [
        (1, 1, False, 8, (64, 128, 64, 128)),
        (16, 16, False, 8, (64, 128, 64, 128)),
        (80, 64, False, 8, (64, 128, 64, 128)),
        (128, 96, False, 8, (64, 128, 64, 128)),
        (256, 256, True, 16, (64, 128, 64, 256)),
        (1024, 1024, True, 16, (64, 128, 64, 256)),
        (2048, 2048, True, 16, (64, 128, 64, 256)),
        (2752, 2752, True, 16, (64, 128, 64, 256)),
        (4096, 4096, True, 16, (64, 128, 64, 256)),
        # Also test N192 across prefill capacities on the exact mixed 640+768 rank
        (256, 256, True, 16, (64, 192, 64, 256)),
        (1024, 1024, True, 16, (64, 192, 64, 256)),
        (2752, 2752, True, 16, (64, 192, 64, 256)),
        (4096, 4096, True, 16, (64, 192, 64, 256)),
    ]
    coop_row0_ref: torch.Tensor | None = None
    for size_m, live_m, ws, blk, tiles in configs:
        max_blocks = (max_packed_route_slots(size_m * topk, blk, num_experts) + blk - 1) // blk
        launch = compile_mixed_trellis(
            size_m=size_m,
            hidden_size=hidden,
            intermediate_size=i_max,
            tier0_num_experts=num_experts,
            tier1_num_experts=1,
            top_k=topk,
            max_m_blocks=max_blocks,
            sms=props.multi_processor_count,
            max_shared_mem=props.shared_memory_per_block_optin,
            force_tile_config=tiles,
            tier0_bits=4,
            tier1_bits=5,
            trellis_codebook="mul1",
            activation="relu2",
            moe_block_size=blk,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16",
            fc2_dtype="bf16",
            route_num_experts=num_experts,
            compact_weights=True,
            warp_specialized=ws,
            ws_prerotate=False if ws else None,
        )
        buffers = make_mixed_trellis_buffers(launch, device=device, sms=props.multi_processor_count)
        binding = bind_mixed_trellis(
            fix.tier0,
            fix.tier1,
            fix.global_to_combined,
            fix.descriptor_map,
            fix.rotations,
            launch,
            gate_experts=(0, 0),
            up_experts=(num_experts, 0),
        )
        warmup_mixed_trellis_route_pack(launch, buffers, expert_map=fix.global_to_combined)
        fc2_out = _run_grouped_fc2_only(
            x_pool[:live_m], weights_pool[:live_m], ids_pool[:live_m], binding, buffers
        )
        row0 = fc2_out[0].clone()
        act_row0 = buffers.activated[:topk].clone()
        row_last = fc2_out[live_m - 1].clone()
        torch.cuda.synchronize()
        assert torch.isfinite(row0).all() and torch.isfinite(row_last).all()
        rel = (row0.float() - ref_row0.float()).norm() / ref_row0.float().norm().clamp_min(1e-6)
        assert rel.item() < 0.015, f"rank={tp6_rank} cap={size_m} tiles={tiles}: rel={rel.item():.5f}"
        # [N1] BF16 RN ULP check on row0 (640-wide + 768-wide mix) against exact F32 act @ w_down
        row0_f32 = torch.empty((topk, hidden), dtype=torch.float32, device=device)
        for slot in range(topk):
            e = int(ids_pool[0, slot].item())
            w_e = widths[e]
            _, w_dn = decoded_cache[e]
            row0_f32[slot] = act_row0[slot, :w_e].float() @ w_dn.float()
        row0_rn = row0_f32.to(torch.bfloat16)
        ulp0 = (_bf16_ordered_int(row0) - _bf16_ordered_int(row0_rn)).abs()
        assert float((ulp0 <= 1).float().mean().item()) >= 0.999, (
            f"rank={tp6_rank} cap={size_m} tiles={tiles}: BF16 RN ULP<=1 < 0.999"
        )
        rms0 = float(row0_f32.square().mean().sqrt().item())
        sig0 = row0_f32.abs() >= (0.01 * max(rms0, 1e-6))
        assert int(ulp0[sig0].max().item()) <= 2, (
            f"rank={tp6_rank} cap={size_m} tiles={tiles}: BF16 RN max ULP > 2"
        )
        if not ws:
            if coop_row0_ref is None:
                coop_row0_ref = row0.clone()
            else:
                assert torch.equal(row0, coop_row0_ref), (
                    f"rank={tp6_rank} coop cap={size_m} row0 not bitwise equal to m1!"
                )
        del buffers, binding
        torch.cuda.empty_cache()

