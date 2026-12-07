"""CPU offline AOT + SM12x GPU verification for Wave E MLA BMS (#418 ERNIE 5.5 Flash + #421 HY4 / HY4-Flash).

Covers:
1. #411 MLA BMS physical layout constants, opt-in inventories (``include_bms=False`` returns ``{}``),
   and fail-closed validation (rotated ``i4mr*``, HY4-Flash SWA-512 BMS refusal, ERNIE fused
   ``rank_pack`` BMS refusal, non-BMS gather/open_write/seal refusals, Option (a) ``validate_scalars``).
2. Offline CPU SM120 (``x86_64``) & SM121 (``aarch64``) AOT export + ``validate_exported_header`` +
   complete manifest geometry check + ``cuobjdump -res-usage`` verifying ``STACK == 0, LOCAL == 0``
   across 100% of exported ERNIE & HY4 BMS kernels.
3. SM120/SM121 GPU E2E tests:
   - ERNIE 5.5 Flash: ``mla_bms_latent`` (stride 576 & 640, ``live_rows``), Option (a) ``open_write``
     / ``seal`` / ``seal_from`` (I1/I2 mixed prefill+decode with 1 staging slot), ``mla_attention``
     (decode split-K + ``live_rows`` + prefill ``_PrefillQuadHG``, nonzero ``sink``), G3 open-page
     K1 parity, FP32 Torch oracle, ContextSplit ``context_partial`` + ``context_combine`` (with sink)
     + ``context_gather`` carrying all 4 x 4 x 272 B BMS headers per 256-token unit.
   - HY4 (64H/32H, ``q_lora=2048``, ``eps=1e-6``) & HY4-Flash (32H/16H, ``q_lora=1024``, ``eps=1e-5``):
     ``mla_bms_latent`` (M-RoPE 3-axis, ``live_rows``), Option (a) ``open_write`` / ``seal`` / ``seal_from``
     -> ``mla_dsa_decode`` -> ``mla_sink_gate_uv`` (nonzero ``sink`` + ``gate`` + ``W_UV``), G3 open-page
     K1 parity, FP32 Torch oracle, ContextSplit ``mla_dsa_partial`` (``h0``/``h32`` & ``h0``/``h16``) ->
     ``lse_combine2(has_sink=True)`` -> ``mla_gate_uv`` + ``paged_staging_gather_kv``, and DFly2 E2E
     (``draft_gather`` over open+sealed target BMS pages -> ``mla_rank_norm_pack`` -> ``draft_attention``
     with ``bms_paged=False`` -> ``mla_sink_gate_uv``).
   - Big-PID ``> 4 GiB`` ``Int64`` addressing across ERNIE & HY4 BMS readers, partials, and gathers.
   - ``spec == decode`` bitwise invariance under ``kernel_resolution_guard`` + CUDA graph replay
     (0 replay allocations).
"""

from __future__ import annotations

import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from b12x.attention._shared import kv_int_quant as k1
from b12x.integration.cuteafd import context_split as csplit
from b12x.integration.cuteafd import ernie55_context as ectx
from b12x.integration.cuteafd import ernie55_mla_dsa as emla
from b12x.integration.cuteafd import hy4_mla as hmla
from b12x.integration.cuteafd.mla_bms import (
    MLA_BMS_CHANNELS,
    validate_launch_rows_stride,
    validate_mla_bms_writer_scalars,
    validate_num_pages,
    validate_staging_slot_stride,
)

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_BMS_GEOM_KEYS = (
    "kv_cache",
    "kv_format",
    "bms_version",
    "kv_bms_page_version",
    "page_rows",
    "record_bytes",
    "header_bytes",
    "page_stride_bytes",
    "rope_fmt",
    "mode",
)


def _run_cpu_py(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONPATH": str(ROOT),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


# =============================================================================
# Independent FP32 Torch Oracles
# =============================================================================


def _torch_rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(torch.bfloat16)


def _torch_ernie_phase(max_pos: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (8_000_000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0))
    angles = pos[:, None] * inv_freq[None, :]
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()


def _torch_ernie_latent_oracle(
    q_a: torch.Tensor,
    kv_a: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    positions: torch.Tensor,
    phase: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_c = _torch_rmsnorm_bf16(q_a, q_weight, emla.EPS)
    latent = _torch_rmsnorm_bf16(kv_a[:, :512], kv_weight, emla.EPS)
    cs = phase[positions.long()].float()
    c, s = cs[:, :32], cs[:, 32:]
    rk = kv_a[:, 512:576].float()
    x0, x1 = rk[:, 0::2], rk[:, 1::2]
    out_r = torch.empty_like(rk, dtype=torch.bfloat16)
    out_r[:, 0::2] = (x0 * c - x1 * s).to(torch.bfloat16)
    out_r[:, 1::2] = (x1 * c + x0 * s).to(torch.bfloat16)
    return q_c, latent, out_r


def _torch_hy4_latent_oracle(
    q_a: torch.Tensor,
    kv_a: torch.Tensor,
    q_norm: torch.Tensor,
    kv_norm: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    eps: float,
    mrope_section: tuple[int, int, int] = (12, 10, 10),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_resid = _torch_rmsnorm_bf16(q_a, q_norm, eps)
    latent = _torch_rmsnorm_bf16(kv_a[:, :512], kv_norm, eps)
    s1, s2 = mrope_section[1], mrope_section[2]
    axis = torch.zeros(32, device=positions.device, dtype=torch.long)
    for p in range(32):
        if p % 3 == 1 and p < 3 * s1:
            axis[p] = 1
        elif p % 3 == 2 and p < 3 * s2:
            axis[p] = 2
    pos_f = positions[:, axis].float()
    angles = pos_f * inv_freq[None, :].float()
    c, s = torch.cos(angles), torch.sin(angles)
    rk = kv_a[:, 512:576].float()
    x0, x1 = rk[:, 0::2], rk[:, 1::2]
    rope = torch.empty_like(rk, dtype=torch.bfloat16)
    rope[:, 0::2] = (x0 * c - x1 * s).to(torch.bfloat16)
    rope[:, 1::2] = (x1 * c + x0 * s).to(torch.bfloat16)
    return q_resid, latent, rope


def _torch_dequant_bms_slots(
    cache_u8: torch.Tensor,
    slots: torch.Tensor,
    layout: k1.MlaRecordLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode arbitrary BMS slots [N] from ``cache_u8 [pages, page_stride_bytes]`` to FP32 latent & RoPE."""
    page_layout = k1.mla_bms_page_layout(layout, page_rows=k1.KV_BMS_SEAL_ROWS)
    page_stride = page_layout.page_stride_bytes
    rec_bytes = layout.record_bytes
    hdr_bytes = page_layout.header_bytes
    flat = cache_u8.reshape(-1)
    n = int(slots.numel())
    lat_out = torch.zeros((n, 512), device=cache_u8.device, dtype=torch.float32)
    rope_out = torch.zeros((n, 64), device=cache_u8.device, dtype=torch.float32)
    for i in range(n):
        slot = int(slots[i].item())
        if slot < 0:
            continue
        pid = slot >> 6
        in_page = slot & 63
        blk = in_page >> 4
        pbase = pid * page_stride
        rec = flat[pbase + in_page * rec_bytes : pbase + (in_page + 1) * rec_bytes]
        hdr_off = pbase + 64 * rec_bytes + blk * hdr_bytes
        hdr = flat[hdr_off : hdr_off + hdr_bytes]

        # 512 residual u4 nibbles + 8 FP16 scales + 4 packed zp bytes
        r_bytes = rec[:256]
        r_lo = (r_bytes & 0xF).to(torch.float32)
        r_hi = ((r_bytes >> 4) & 0xF).to(torch.float32)
        r_codes = torch.stack((r_lo, r_hi), dim=-1).reshape(8, 64)
        sc = rec[layout.latent_scales_offset : layout.latent_scales_offset + 16].view(torch.float16).float()
        zp_b = rec[layout.latent_zps_offset : layout.latent_zps_offset + 4]
        zps = torch.stack((zp_b & 0xF, (zp_b >> 4) & 0xF), dim=-1).reshape(8).float()
        res = (r_codes - zps[:, None]) * sc[:, None]

        # BMS header: 256 packed sealkv_i4 bytes + FP16 scale at byte 256
        ms = hdr[256:258].view(torch.float16).float().item()
        if ms != 0.0:
            m_b = hdr[:256].to(torch.int32)
            m_lo = ((m_b & 0xF) ^ 8) - 8
            m_hi = (((m_b >> 4) & 0xF) ^ 8) - 8
            mu = torch.stack((m_lo, m_hi), dim=-1).reshape(8, 64).float() * ms
            lat_out[i] = (res + mu).reshape(512)
        else:
            lat_out[i] = res.reshape(512)

        if layout.rope_fmt == "bf16":
            rope_out[i] = rec[layout.rope_payload_offset : layout.rope_payload_offset + 128].view(torch.bfloat16).float()
        elif layout.rope_fmt == "i8":
            rm = rec[layout.rope_meta_offset : layout.rope_meta_offset + 8].view(torch.float32)
            r_scale, r_off = rm[0], rm[1]
            rp = rec[layout.rope_payload_offset : layout.rope_payload_offset + 64].to(torch.float32)
            rope_out[i] = rp * r_scale + r_off
    return lat_out, rope_out


def _torch_dequant_flat_k1_slots(
    cache_u8: torch.Tensor,
    slots: torch.Tensor,
    layout: k1.MlaRecordLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode flat K1 ``i4`` / ``i4:i8`` records ``[N_pool, record_bytes]`` to FP32 latent & RoPE."""
    rec_bytes = layout.record_bytes
    flat = cache_u8.reshape(-1)
    n = int(slots.numel())
    lat_out = torch.zeros((n, 512), device=cache_u8.device, dtype=torch.float32)
    rope_out = torch.zeros((n, 64), device=cache_u8.device, dtype=torch.float32)
    for i in range(n):
        slot = int(slots[i].item())
        if slot < 0:
            continue
        rec = flat[slot * rec_bytes : (slot + 1) * rec_bytes]
        r_bytes = rec[:256]
        r_codes = torch.stack((r_bytes & 0xF, (r_bytes >> 4) & 0xF), dim=-1).reshape(8, 64).float()
        sc = rec[layout.latent_scales_offset : layout.latent_scales_offset + 16].view(torch.float16).float()
        zp_b = rec[layout.latent_zps_offset : layout.latent_zps_offset + 4]
        zps = torch.stack((zp_b & 0xF, (zp_b >> 4) & 0xF), dim=-1).reshape(8).float()
        lat_out[i] = ((r_codes - zps[:, None]) * sc[:, None]).reshape(512)
        if layout.rope_fmt == "bf16":
            rope_out[i] = rec[layout.rope_payload_offset : layout.rope_payload_offset + 128].view(torch.bfloat16).float()
        elif layout.rope_fmt == "i8":
            rm = rec[layout.rope_meta_offset : layout.rope_meta_offset + 8].view(torch.float32)
            rp = rec[layout.rope_payload_offset : layout.rope_payload_offset + 64].to(torch.float32)
            rope_out[i] = rp * rm[0] + rm[1]
    return lat_out, rope_out


def _torch_sparse_mla_oracle(
    query: torch.Tensor,
    k_lat: torch.Tensor,
    k_rope: torch.Tensor,
    valid: torch.Tensor,
    *,
    scale: float = 256.0 ** -0.5,
    sink: torch.Tensor | None = None,
    lse_base: str = "e",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-row FP32 MLA attention oracle.

    ``query``: ``[H, 576]``, ``k_lat``: ``[N, 512]``, ``k_rope``: ``[N, 64]``, ``valid``: bool ``[N]``.
    When ``sink`` (``[H]`` natural-log units) is provided, folds exact ``exp(sink)`` into softmax
    denominator (ERNIE convention). When ``sink is None``, emits sink-free output + LSE (HY4 convention).
    """
    h = query.shape[0]
    if not bool(valid.any().item()):
        out = torch.zeros((h, 512), device=query.device, dtype=torch.float32)
        if sink is not None:
            lse = sink.float() / (math.log(2.0) if lse_base == "2" else 1.0)
        else:
            lse = torch.full((h,), float("-inf"), device=query.device, dtype=torch.float32)
        return out, lse
    qf = query.float()
    kv = torch.cat((k_lat.float(), k_rope.float()), dim=-1)  # [N, 576]
    scores = (qf @ kv.T) * scale  # [H, N]
    scores = scores.masked_fill(~valid[None, :], float("-inf"))
    if sink is not None:
        s_col = sink.float()[:, None]
        all_scores = torch.cat((scores, s_col), dim=-1)
        m = all_scores.max(dim=-1, keepdim=True).values
        ex = torch.exp(scores - m)
        ex_s = torch.exp(s_col - m)
        denom = ex.sum(dim=-1, keepdim=True) + ex_s
        probs = ex / denom
        out = probs @ k_lat.float()
        lse_e = (m + torch.log(denom)).squeeze(-1)
    else:
        m = scores.max(dim=-1, keepdim=True).values
        ex = torch.exp(scores - m)
        denom = ex.sum(dim=-1, keepdim=True)
        probs = ex / denom
        out = probs @ k_lat.float()
        lse_e = (m + torch.log(denom)).squeeze(-1)
    lse = lse_e / math.log(2.0) if lse_base == "2" else lse_e
    return out, lse


def _torch_sink_gate_uv_oracle(
    attn: torch.Tensor,
    lse_e: torch.Tensor,
    sink: torch.Tensor,
    gate: torch.Tensor,
    w_uv: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 HY4 sink + gate + W_UV oracle: ``(attn @ W_UV^T) * sigmoid(lse_e - sink) * sigmoid(gate)``."""
    uv = torch.einsum("rhd,hvd->rhv", attn.float(), w_uv.float())
    sink_sc = torch.sigmoid(lse_e.float() - sink.float()[None, :]).unsqueeze(-1)
    gate_sc = torch.sigmoid(gate.float())
    return uv * sink_sc * gate_sc


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


# =============================================================================
# Part 1: CPU-Only Unit, Fail-Closed, Inventory & Offline SM120/SM121 AOT Tests
# =============================================================================


def test_bms_vectors_page_strides_and_default_kv_caches_cpu():
    # Default non-BMS ERNIE MLA_KV_CACHES must remain untouched
    assert set(emla.MLA_KV_CACHES) == {"fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"}
    assert set(emla.MLA_BMS_KV_CACHES) == {"i4m:bf16", "i4m:i8"}
    assert set(hmla.HY4_BMS_KV_CACHES) == {"i4m:bf16", "i4m:i8"}

    for kind, rec_b, stride_b, rope_fmt in (
        ("i4m:bf16", 416, 27712, "bf16"),
        ("i4m:i8", 352, 23616, "i8"),
    ):
        layout = k1.parse_mla_kv_cache(kind)
        page = k1.mla_bms_page_layout(layout, page_rows=64)
        assert layout.record_bytes == rec_b
        assert page.header_bytes == 272
        assert page.page_stride_bytes == stride_b

        ef = emla._bms_geometry_fields(layout, mode="attention")
        for key in REQUIRED_BMS_GEOM_KEYS:
            assert key in ef, (kind, key)
        assert ef["kv_cache"] == kind and ef["kv_format"] == kind
        assert ef["bms_version"] == 1 and ef["kv_bms_page_version"] == 1
        assert ef["page_rows"] == 64 and ef["record_bytes"] == rec_b
        assert ef["header_bytes"] == 272 and ef["page_stride_bytes"] == stride_b
        assert ef["rope_fmt"] == rope_fmt and ef["mode"] == "attention"

        hg = hmla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kind)
        assert hg.is_bms and hg.is_int_kv
        assert hg.record_bytes == rec_b and hg.page_stride_bytes == stride_b
        hf = hg.bms_manifest_geometry(mode="decode")
        for key in REQUIRED_BMS_GEOM_KEYS:
            assert key in hf, (kind, key)
        assert hf["page_stride_bytes"] == stride_b and hf["rope_fmt"] == rope_fmt


def test_fail_closed_invalid_configs_and_scalars_cpu():
    # Rotated i4mr* refused everywhere
    for bad in ("i4mr", "i4mr:bf16", "i4mr:i8"):
        with pytest.raises(ValueError, match="rotated|unsupported|must be"):
            emla._cache_kind(bad)
        with pytest.raises(ValueError, match="rotated|unsupported|must be"):
            hmla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache=bad)

    # HY4-Flash SWA-512 rings refuse BMS (RFC #402 C2)
    for bms_kind in ("i4m", "i4m:bf16", "i4m:i8"):
        with pytest.raises(ValueError, match="SWA-512"):
            hmla.Hy4MlaGeometry(heads=64, window_size=512, kv_cache=bms_kind)

    # ERNIE fused rank_pack refuses BMS (directs to mla_bms_latent + mla_bms_open_write)
    for bms_kind in ("i4m", "i4m:bf16", "i4m:i8"):
        with pytest.raises(ValueError, match="compile_ernie55_mla_bms_latent_aot"):
            emla.compile_ernie55_mla_rank_pack_aot(kind=bms_kind)

    # ERNIE context_gather_bms refuses non-BMS and live_rows=True
    with pytest.raises(ValueError):
        ectx.compile_ernie55_context_gather_bms_aot(kind="i4:bf16")
    with pytest.raises(ValueError, match="live_rows"):
        ectx.compile_ernie55_context_gather_bms_aot(kind="i4m:bf16", live_rows=True)

    # HY4 BMS-only compilers refuse non-BMS geometry
    g_k1 = hmla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i4:bf16")
    with pytest.raises(ValueError):
        hmla.compile_hy4_paged_staging_gather_kv_aot(g_k1)
    with pytest.raises(ValueError):
        hmla.compile_hy4_draft_gather_bms_aot(g_k1)
    with pytest.raises(ValueError):
        hmla.compile_hy4_mla_bms_open_write_aot(g_k1)
    with pytest.raises(ValueError):
        hmla.compile_hy4_mla_bms_seal_aot(g_k1)
    with pytest.raises(ValueError):
        hmla.compile_hy4_mla_bms_seal_from_launch_rows_aot(g_k1)
    with pytest.raises(ValueError):
        hmla.hy4_bms_program_inventory(family="invalid", tp=1, include_bms=True)
    with pytest.raises(ValueError):
        hmla.hy4_bms_program_inventory(family="hy4", tp=4, include_bms=True)

    # Option (a) host scalar validators (exact staging_slot_stride % 8 == 0, launch_rows_stride in (0, 512), num_pages >= 0)
    validate_staging_slot_stride(0)
    validate_staging_slot_stride(64 * MLA_BMS_CHANNELS)
    for bad_s in (-8, 1, 7, 513):
        with pytest.raises(ValueError):
            validate_staging_slot_stride(bad_s)
    validate_launch_rows_stride(0, min_channels=MLA_BMS_CHANNELS)
    validate_launch_rows_stride(MLA_BMS_CHANNELS, min_channels=MLA_BMS_CHANNELS)
    for bad_l in (-512, 8, 256, 520, 1024):
        with pytest.raises(ValueError):
            validate_launch_rows_stride(bad_l, min_channels=MLA_BMS_CHANNELS)
    validate_num_pages(0)
    validate_num_pages(160_000)
    with pytest.raises(ValueError):
        validate_num_pages(-1)
    validate_mla_bms_writer_scalars((64 * 512, 512))
    with pytest.raises(ValueError):
        validate_mla_bms_writer_scalars((64 * 512, 520))


def test_opt_in_inventories_and_cuteafd_symbol_names_cpu():
    # Default include_bms=False MUST return {}
    assert emla.ernie55_bms_program_inventory() == {}
    assert emla.ernie55_bms_program_inventory(include_bms=False) == {}
    for fam in ("hy4", "hy4f"):
        for tp in (1, 2):
            assert hmla.hy4_bms_program_inventory(family=fam, tp=tp) == {}
            assert hmla.hy4_bms_program_inventory(family=fam, tp=tp, include_bms=False) == {}

    # ERNIE #418 inventory
    e_inv = emla.ernie55_bms_program_inventory(include_bms=True)
    expected_ernie = {
        "ernie55_mla_bms_latent",
        "ernie55_mla_bms_latent_live",
        "ernie55_mla_bms_latent_s640",
        "ernie55_mla_bms_latent_s640_live",
        "ernie55_mla_bms_open_write_i4m",
        "ernie55_mla_bms_seal_i4m",
        "ernie55_mla_bms_seal_from_i4m",
        "ernie55_mla_attention_i4m",
        "ernie55_mla_attention_i4m_live",
        "ernie55_context_partial_i4m",
        "ernie55_context_partial_i4m_live",
        "ernie55_context_gather_i4m",
        "ernie55_mla_bms_open_write_i4m_i8",
        "ernie55_mla_bms_seal_i4m_i8",
        "ernie55_mla_bms_seal_from_i4m_i8",
        "ernie55_mla_attention_i4m_i8",
        "ernie55_mla_attention_i4m_i8_live",
        "ernie55_context_partial_i4m_i8",
        "ernie55_context_partial_i4m_i8_live",
        "ernie55_context_gather_i4m_i8",
    }
    assert set(e_inv.keys()) == expected_ernie

    # HY4 & HY4-Flash #421 inventories (TP1 & TP2), zero SWA BMS symbols
    for fam, tp, prefix, half, has_gather in (
        ("hy4", 1, "hy4", 32, True),
        ("hy4", 2, "hy42", 32, False),
        ("hy4f", 1, "hy4f", 16, True),
        ("hy4f", 2, "hy4f2", 16, False),
    ):
        inv = hmla.hy4_bms_program_inventory(family=fam, tp=tp, include_bms=True)
        assert not any("_swa_" in k for k in inv), (fam, tp, inv.keys())
        assert f"{prefix}_mla_bms_latent" in inv
        assert f"{prefix}_mla_bms_latent_live" in inv
        for tag in ("i4m", "i4m_i8"):
            for req in (
                f"{prefix}_mla_bms_open_write_{tag}",
                f"{prefix}_mla_bms_seal_{tag}",
                f"{prefix}_mla_bms_seal_from_{tag}",
                f"{prefix}_mla_dsa_decode_{tag}",
                f"{prefix}_mla_dsa_decode_{tag}_live",
                f"{prefix}_mla_rank_norm_pack_{tag}",
                f"{prefix}_mla_rank_norm_pack_{tag}_live",
                f"{prefix}_draft_attention_{tag}",
                f"{prefix}_draft_attention_{tag}_live",
            ):
                assert req in inv, (fam, tp, req)
            if tp == 2:
                for req in (
                    f"{prefix}_mla_dsa_partial_{tag}_h0",
                    f"{prefix}_mla_dsa_partial_{tag}_h0_live",
                    f"{prefix}_mla_dsa_partial_{tag}_h{half}",
                    f"{prefix}_mla_dsa_partial_{tag}_h{half}_live",
                    f"{prefix}_paged_staging_gather_kv_{tag}",
                ):
                    assert req in inv, (fam, tp, req)
            if has_gather:
                g_pref = "hy4f" if fam == "hy4f" else "hy4"
                assert f"{g_pref}_draft_gather_{tag}" in inv


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_offline_aot_export_header_geometry_and_zero_spill_cpu(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/header/geometry checks, and cuobjdump STACK==0, LOCAL==0."""
    if arch == "sm120" and platform.machine() == "aarch64":
        pytest.skip("aarch64 host LLVM build does not include x86_64 AOT target")
    code = rf"""
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import ernie55_mla_dsa as emla
from b12x.integration.cuteafd import hy4_mla as hmla
from scripts.export_lfm3 import cuda_elf_flags, parse_resource_usage

arch = {arch!r}
arch_num = 120 if arch == "sm120" else 121
host = "x86_64" if arch == "sm120" else "aarch64"
e_machine = 62 if arch == "sm120" else 183
target = describe_target(arch)
assert not torch.cuda.is_initialized()

required_keys = {REQUIRED_BMS_GEOM_KEYS!r}

inv = {{}}
inv.update(emla.ernie55_bms_program_inventory(include_bms=True))
inv.update(hmla.hy4_bms_program_inventory(family="hy4", tp=1, include_bms=True))
inv.update(hmla.hy4_bms_program_inventory(family="hy4", tp=2, include_bms=True))
inv.update(hmla.hy4_bms_program_inventory(family="hy4f", tp=1, include_bms=True))
inv.update(hmla.hy4_bms_program_inventory(family="hy4f", tp=2, include_bms=True))

out_dir = Path({str(tmp_path)!r}) / arch
out_dir.mkdir(parents=True, exist_ok=True)
kernel_count = 0

for sym, (_cap, build) in sorted(inv.items()):
    with exportable_compilation():
        prog = build()
        prog.export_to_c(str(out_dir), sym, sym, host_machine=host)
    h_path = out_dir / f"{{sym}}.h"
    o_path = out_dir / f"{{sym}}.o"
    meta = validate_exported_header(prog, h_path, sym)
    assert meta["argument_count"] == len(prog.operands) + len(prog.scalars) + 1, sym

    geom = prog.geometry
    assert geom["bms_version"] == 1 and geom["kv_bms_page_version"] == 1 and geom["page_rows"] == 64, (sym, geom)
    if "mla_bms_latent" not in sym:
        for k in required_keys:
            assert k in geom, (sym, k, geom)
        assert geom["kv_cache"] == geom["kv_format"] and geom["kv_cache"] in ("i4m:bf16", "i4m:i8"), (sym, geom)
        assert geom["header_bytes"] == 272 and geom["page_stride_bytes"] in (27712, 23616), (sym, geom)
        assert geom["record_bytes"] in (416, 352) and geom["rope_fmt"] in ("bf16", "i8"), (sym, geom)
        if "_i4m_i8" in sym:
            assert geom["page_stride_bytes"] == 23616 and geom["record_bytes"] == 352 and geom["rope_fmt"] == "i8"
        else:
            assert geom["page_stride_bytes"] == 27712 and geom["record_bytes"] == 416 and geom["rope_fmt"] == "bf16"
    else:
        assert geom["mode"] == "latent_prepass", (sym, geom)

    blob = o_path.read_bytes()
    assert int.from_bytes(blob[18:20], "little") == e_machine, f"{{sym}}: bad host ELF"
    flags = cuda_elf_flags(blob)
    assert flags and all(((fl >> 8) & 255) == arch_num for fl in flags), (sym, flags)
    records = parse_resource_usage(o_path)
    assert records, f"{{sym}}: cuobjdump found no kernels"
    for rec in records:
        assert int(rec.get("stack", 0)) == 0, f"{{sym}} ({{arch}}): stack spill {{rec}}"
        assert int(rec.get("local", 0)) == 0, f"{{sym}} ({{arch}}): local spill {{rec}}"
    kernel_count += len(records)

# Non-BMS non-regression spot check
with exportable_compilation():
    e_k1 = emla.compile_ernie55_mla_attention_aot(kind="i4:bf16")
    h_k1 = hmla.compile_hy4_mla_attention_aot(hmla.Hy4MlaGeometry(heads=32, kv_cache="i4:bf16"), max_rows=64, max_context=2048)
    hp_k1 = hmla.compile_hy4_mla_rank_norm_pack_aot(hmla.Hy4MlaGeometry(heads=32, kv_cache="i4:i8"))
for p in (e_k1, h_k1, hp_k1):
    assert "page_stride_bytes" not in p.geometry and "kv_bms_page_version" not in p.geometry, (p.name, p.geometry)

assert not torch.cuda.is_initialized()
print(f"OK arch={{arch}} programs={{len(inv)}} kernels={{kernel_count}}")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert f"OK arch={arch}" in res.stdout


# =============================================================================
# Part 2: SM120 / SM121 GPU E2E Tests
# =============================================================================


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")


def _run(prog, *args):
    n_op = len(prog.operands)
    return prog.launch(*args[:n_op], scalars=args[n_op:])


@pytest.mark.parametrize("kind", ["i4m:bf16", "i4m:i8"])
@pytest.mark.parametrize("kv_a_stride", [576, 640])
def test_ernie55_bms_latent_and_option_a_writer_sealer_gpu(kind: str, kv_a_stride: int):
    """ERNIE mla_bms_latent (stride 576 & 640, live_rows) + Option (a) open_write / seal / seal_from."""
    _require_cuda()
    dev = torch.device("cuda")
    torch.manual_seed(1101 if kind == "i4m:bf16" else 1102)

    layout = k1.parse_mla_kv_cache(kind)
    page_stride = k1.mla_bms_page_layout(layout, page_rows=64).page_stride_bytes
    k1_kind = "i4:bf16" if kind == "i4m:bf16" else "i4:i8"

    p_lat = emla.compile_ernie55_mla_bms_latent_aot(kv_a_stride=kv_a_stride)
    p_lat_live = emla.compile_ernie55_mla_bms_latent_aot(kv_a_stride=kv_a_stride, live_rows=True)
    p_open = emla.compile_ernie55_mla_bms_open_write_aot(kind=kind)
    p_seal = emla.compile_ernie55_mla_bms_seal_aot(kind=kind)
    p_seal_from = emla.compile_ernie55_mla_bms_seal_from_launch_rows_aot(kind=kind)
    p_k1 = emla.compile_ernie55_mla_rank_pack_aot(kind=k1_kind, kv_a_stride=kv_a_stride)

    # 1. Mixed prefill (140 rows = 2 full pages sealed via seal_from + 12 open tail in slot 0)
    rows = 140
    q_a = torch.randn((rows, 1024), device=dev, dtype=torch.bfloat16) * 0.5
    kv_a = torch.randn((rows, kv_a_stride), device=dev, dtype=torch.bfloat16) * 0.5
    q_w = torch.randn((1024,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
    kv_w = torch.randn((512,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
    positions = torch.arange(rows, device=dev, dtype=torch.int32)
    phase = _torch_ernie_phase(512, dev)

    q_c = torch.empty((rows, 1024), device=dev, dtype=torch.bfloat16)
    latent = torch.empty((rows, 512), device=dev, dtype=torch.bfloat16)
    rope = torch.empty((rows, 64), device=dev, dtype=torch.bfloat16)
    _run(p_lat, q_a, kv_a, q_w, kv_w, positions, phase, q_c, latent, rope, rows)

    # Zero-row no-op check
    _run(p_lat, q_a, kv_a, q_w, kv_w, positions, phase, q_c, latent, rope, 0)

    ref_qc, ref_lat, ref_rope = _torch_ernie_latent_oracle(q_a, kv_a, q_w, kv_w, positions, phase)
    assert torch.allclose(q_c.float(), ref_qc.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(latent.float(), ref_lat.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(rope.float(), ref_rope.float(), atol=2e-2, rtol=2e-2)

    # live_rows check: bucket=32, live=11 -> rows 11..31 untouched
    bucket, live_n = 32, 11
    q_c_l = torch.full((bucket, 1024), 7.5, device=dev, dtype=torch.bfloat16)
    lat_l = torch.full((bucket, 512), 7.5, device=dev, dtype=torch.bfloat16)
    rope_l = torch.full((bucket, 64), 7.5, device=dev, dtype=torch.bfloat16)
    live_ptr = torch.tensor([live_n], device=dev, dtype=torch.int32)
    _run(p_lat_live, 
        q_a[:bucket], kv_a[:bucket], q_w, kv_w, positions[:bucket], phase,
        q_c_l, lat_l, rope_l, live_ptr, bucket,
    )
    assert torch.equal(q_c_l[:live_n], q_c[:live_n])
    assert torch.equal(lat_l[:live_n], latent[:live_n])
    assert torch.equal(rope_l[:live_n], rope[:live_n])
    assert (q_c_l[live_n:] == 7.5).all() and (lat_l[live_n:] == 7.5).all() and (rope_l[live_n:] == 7.5).all()

    # 2. Option (a) open_write with strictly 1 persistent staging slot [1, 64, 512]
    num_pages = 4
    cache = torch.full((num_pages, page_stride), 0xAB, device=dev, dtype=torch.uint8)
    staging = torch.zeros((1, 64, 512), device=dev, dtype=torch.bfloat16)
    # Physical pages: 0 (rows 0..63), 1 (rows 64..127), 2 (rows 128..139 open)
    phys_slots = torch.arange(rows, device=dev, dtype=torch.int64)
    # Full pages 0..1 skip staging (-1); tail open page 2 stages into slot 0
    stage_slots = torch.full((rows,), -1, device=dev, dtype=torch.int32)
    stage_slots[128:] = 0
    _run(p_open, latent, rope, cache, staging, phys_slots, stage_slots, 64 * 512, num_pages, rows)

    # G3 bitwise K1 parity on ALL 140 open rows before sealing!
    k1_cache = torch.zeros((rows, layout.record_bytes), device=dev, dtype=torch.uint8)
    q_c_k1 = torch.empty_like(q_c)
    _run(p_k1, q_a, kv_a, q_w, kv_w, positions, phys_slots.to(torch.int32), phase, q_c_k1, k1_cache, rows)
    for pid in range(3):
        n_tok = 64 if pid < 2 else 12
        bms_recs = cache[pid, : n_tok * layout.record_bytes].view(n_tok, layout.record_bytes)
        k1_recs = k1_cache[pid * 64 : pid * 64 + n_tok]
        assert torch.equal(bms_recs, k1_recs), f"G3 bitwise open-page mismatch on page {pid}"
        # Row 0 zeroed all 4 x 272 B headers
        assert (cache[pid, 64 * layout.record_bytes :] == 0).all()

    # Seal pages 0 and 1 directly from linear BmsLaunchRows (`latent`), plus OOB & negative skip entries
    tok_starts = torch.tensor([0, 64, -1, 0], device=dev, dtype=torch.int32)
    page_ids = torch.tensor([0, 1, 2, num_pages], device=dev, dtype=torch.int32)
    _run(p_seal_from, latent, cache, tok_starts, page_ids, num_pages, 4)
    # Page 2 stayed open, page 3 stayed poisoned (OOB page_id == num_pages skipped!)
    assert (cache[2, 64 * layout.record_bytes :] == 0).all()
    assert (cache[3] == 0xAB).all()

    # G2 byte-for-byte parity: seal_from(latent, 0 -> page 0) == seal(staging, 0 -> page 3)
    staging_ref = latent[:64].reshape(1, 64, 512).contiguous()
    cache[3].copy_(cache[0])
    # Reset page 3 to pre-seal open bytes first
    _run(p_open, 
        latent[:64], rope[:64], cache, staging_ref,
        torch.arange(3 * 64, 4 * 64, device=dev, dtype=torch.int64),
        torch.zeros((64,), device=dev, dtype=torch.int32),
        64 * 512, num_pages, 64,
    )
    _run(p_seal, staging_ref, cache, torch.tensor([0], device=dev, dtype=torch.int32), torch.tensor([3], device=dev, dtype=torch.int32), 64 * 512, num_pages, 1)
    assert torch.equal(cache[0], cache[3]), "G2 seal vs seal_from byte mismatch"

    # Zero-count no-op checks
    _run(p_open, latent, rope, cache, staging, phys_slots, stage_slots, 64 * 512, num_pages, 0)
    _run(p_seal, staging, cache, torch.tensor([0], device=dev, dtype=torch.int32), torch.tensor([0], device=dev, dtype=torch.int32), 64 * 512, num_pages, 0)
    _run(p_seal_from, latent, cache, tok_starts, page_ids, num_pages, 0)


@pytest.mark.parametrize("kind", ["i4m:bf16", "i4m:i8"])
def test_ernie55_bms_attention_decode_prefill_sink_and_g3_gpu(kind: str):
    """ERNIE BMS sparse MLA-DSA attention: decode (split-K + live_rows), prefill (_PrefillQuadHG), sink, G3 K1 parity."""
    _require_cuda()
    dev = torch.device("cuda")
    torch.manual_seed(1201 if kind == "i4m:bf16" else 1202)
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count

    layout = k1.parse_mla_kv_cache(kind)
    page_stride = k1.mla_bms_page_layout(layout, page_rows=64).page_stride_bytes
    k1_kind = "i4:bf16" if kind == "i4m:bf16" else "i4:i8"

    p_open = emla.compile_ernie55_mla_bms_open_write_aot(kind=kind)
    p_seal_from = emla.compile_ernie55_mla_bms_seal_from_launch_rows_aot(kind=kind)
    p_attn = emla.compile_ernie55_mla_attention_aot(kind=kind)
    p_attn_live = emla.compile_ernie55_mla_attention_aot(kind=kind, live_rows=True)
    p_k1_attn = emla.compile_ernie55_mla_attention_aot(kind=k1_kind)

    # Populate 6 pages (384 tokens): pages 0..3 will stay OPEN first for G3, then seal pages 0..2 (mixed!)
    num_pages = 6
    n_tok = num_pages * 64
    latent = torch.randn((n_tok, 512), device=dev, dtype=torch.bfloat16) * 0.6 + torch.linspace(-0.4, 0.4, 512, device=dev, dtype=torch.bfloat16)
    rope = torch.randn((n_tok, 64), device=dev, dtype=torch.bfloat16) * 0.5
    cache = torch.zeros((num_pages, page_stride), device=dev, dtype=torch.uint8)
    staging = torch.empty((1, 64, 512), device=dev, dtype=torch.bfloat16)
    _run(p_open, 
        latent, rope, cache, staging,
        torch.arange(n_tok, device=dev, dtype=torch.int64),
        torch.full((n_tok,), -1, device=dev, dtype=torch.int32),
        64 * 512, num_pages, n_tok,
    )
    # Build matching flat K1 cache from the open BMS records
    k1_cache = cache[:, : 64 * layout.record_bytes].reshape(n_tok, layout.record_bytes).contiguous()

    # Test decode (rows=5, including empty row 4 and masked -1 slots) + prefill (rows=70 > 64 -> _PrefillQuadHG)
    for rows in (5, 70):
        query = torch.randn((rows, 64, 576), device=dev, dtype=torch.bfloat16) * 0.4
        sink = torch.randn((64,), device=dev, dtype=torch.bfloat16) * 1.5
        selected = torch.full((rows, emla.UNION), -1, device=dev, dtype=torch.int32)
        lengths = torch.zeros((rows,), device=dev, dtype=torch.int32)
        for r in range(rows):
            if r == rows - 1:
                lengths[r] = 0  # empty row edge case
                continue
            cand_n = 35 + (r * 23) % 300
            perm = torch.randperm(n_tok, device=dev, dtype=torch.int32)[:cand_n]
            if r % 3 == 0:
                perm[cand_n // 2] = -1  # masked slot inside active chunk
            selected[r, :cand_n] = perm
            lengths[r] = cand_n

        out_bms = torch.empty((rows, 64, 512), device=dev, dtype=torch.bfloat16)
        lse_bms = torch.empty((rows, 64), device=dev, dtype=torch.float32)
        scratch = torch.empty((p_attn.scratch["scratch"](rows),), device=dev, dtype=torch.uint8)
        _run(p_attn, query, cache, selected, lengths, sink, out_bms, lse_bms, scratch, rows, sm_count)

        out_k1 = torch.empty_like(out_bms)
        lse_k1 = torch.empty_like(lse_bms)
        _run(p_k1_attn, query, k1_cache, selected, lengths, sink, out_k1, lse_k1, scratch, rows, sm_count)

        # G3 open-page parity vs K1 (PV uses f32-round vs split-f16, so max diff <= 1 BF16 ULP, LSE bitwise/1e-5)
        max_o_diff = (out_bms.float() - out_k1.float()).abs().max().item()
        max_l_diff = (lse_bms - lse_k1).abs().max().item()
        assert max_o_diff <= 1e-2, f"rows={rows} G3 open-page out diff {max_o_diff}"
        assert max_l_diff <= 1e-4, f"rows={rows} G3 open-page lse diff {max_l_diff}"

    # Now SEAL pages 0, 1, 2 (keeping pages 3, 4, 5 open -> mixed open + sealed!)
    _run(p_seal_from, 
        latent, cache,
        torch.tensor([0, 64, 128], device=dev, dtype=torch.int32),
        torch.tensor([0, 1, 2], device=dev, dtype=torch.int32),
        num_pages, 3,
    )

    for rows in (6, 70):
        query = torch.randn((rows, 64, 576), device=dev, dtype=torch.bfloat16) * 0.4
        sink = torch.randn((64,), device=dev, dtype=torch.bfloat16) * 1.5
        selected = torch.full((rows, emla.UNION), -1, device=dev, dtype=torch.int32)
        lengths = torch.zeros((rows,), device=dev, dtype=torch.int32)
        for r in range(rows):
            if r == rows - 1:
                lengths[r] = 0
                continue
            cand_n = 80 + (r * 31) % 280
            perm = torch.randperm(n_tok, device=dev, dtype=torch.int32)[:cand_n]
            if r % 2 == 0:
                perm[5] = -1
            selected[r, :cand_n] = perm
            lengths[r] = cand_n

        out_bms = torch.empty((rows, 64, 512), device=dev, dtype=torch.bfloat16)
        lse_bms = torch.empty((rows, 64), device=dev, dtype=torch.float32)
        scratch = torch.empty((p_attn.scratch["scratch"](rows),), device=dev, dtype=torch.uint8)
        _run(p_attn, query, cache, selected, lengths, sink, out_bms, lse_bms, scratch, rows, sm_count)
        assert torch.isfinite(out_bms).all() and torch.isfinite(lse_bms).all()

        # Verify against independent FP32 Torch oracle (including nonzero sink!)
        check_rows = range(rows) if rows <= 8 else (0, 1, 32, 68, rows - 1)
        for r in check_rows:
            L = int(lengths[r].item())
            sl = selected[r, :L]
            kl, kr = _torch_dequant_bms_slots(cache, sl, layout)
            valid = sl >= 0
            ref_o, ref_lse = _torch_sparse_mla_oracle(query[r], kl, kr, valid, sink=sink.float(), lse_base="e")
            if L == 0:
                assert (out_bms[r] == 0).all()
                assert torch.allclose(lse_bms[r], ref_lse, atol=1e-3, rtol=1e-3)
            else:
                cos = _cosine(out_bms[r], ref_o)
                max_err = (out_bms[r].float() - ref_o).abs().max().item()
                lse_err = (lse_bms[r] - ref_lse).abs().max().item()
                assert cos >= 0.999, f"rows={rows} r={r} cos={cos}"
                assert max_err <= 0.035, f"rows={rows} r={r} max_err={max_err}"
                assert lse_err <= 0.03, f"rows={rows} r={r} lse_err={lse_err}"

        # live_rows check for decode bucket
        if rows <= 64:
            live_n = 3
            out_l = torch.full_like(out_bms, 9.0)
            lse_l = torch.full_like(lse_bms, 9.0)
            live_ptr = torch.tensor([live_n], device=dev, dtype=torch.int32)
            _run(p_attn_live, query, cache, selected, lengths, sink, out_l, lse_l, scratch, live_ptr, rows, sm_count)
            assert torch.equal(out_l[:live_n], out_bms[:live_n])
            assert torch.equal(lse_l[:live_n], lse_bms[:live_n])
            assert (out_l[live_n:] == 9.0).all() and (lse_l[live_n:] == 9.0).all()

    # Zero-row safe no-op
    _run(p_attn, query, cache, selected, lengths, sink, out_bms, lse_bms, scratch, 0, sm_count)


@pytest.mark.parametrize("kind", ["i4m:bf16", "i4m:i8"])
def test_ernie55_bms_context_split_partial_combine_and_gather_gpu(kind: str):
    """ERNIE BMS ContextSplit: context_gather (4x BMS pages + 256 idx keys) + context_partial + context_combine (sink)."""
    _require_cuda()
    dev = torch.device("cuda")
    torch.manual_seed(1301 if kind == "i4m:bf16" else 1302)
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count

    layout = k1.parse_mla_kv_cache(kind)
    page_stride = k1.mla_bms_page_layout(layout, page_rows=64).page_stride_bytes

    p_open = emla.compile_ernie55_mla_bms_open_write_aot(kind=kind)
    p_seal_from = emla.compile_ernie55_mla_bms_seal_from_launch_rows_aot(kind=kind)
    p_attn = emla.compile_ernie55_mla_attention_aot(kind=kind)
    p_part = ectx.compile_ernie55_context_partial_aot(kind=kind)
    p_part_live = ectx.compile_ernie55_context_partial_aot(kind=kind, live_rows=True)
    p_comb = ectx.compile_ernie55_context_combine_aot()
    p_gather = ectx.compile_ernie55_context_gather_bms_aot(kind=kind)

    # 4 logical 256-token units -> unit 0,2 on rank0 (local units 0,1 = 8 BMS pages); unit 1,3 on rank1 (8 BMS pages)
    units_per_rank = 2
    pages_per_rank = units_per_rank * 4
    n_tok_rank = pages_per_rank * 64  # 512 tokens per rank
    mla0 = torch.zeros((pages_per_rank, page_stride), device=dev, dtype=torch.uint8)
    mla1 = torch.zeros((pages_per_rank, page_stride), device=dev, dtype=torch.uint8)
    idx0 = torch.randint(0, 256, (n_tok_rank, 132), device=dev, dtype=torch.uint8)
    idx1 = torch.randint(0, 256, (n_tok_rank, 132), device=dev, dtype=torch.uint8)
    staging = torch.empty((1, 64, 512), device=dev, dtype=torch.bfloat16)

    lat0 = torch.randn((n_tok_rank, 512), device=dev, dtype=torch.bfloat16) * 0.5 + 0.25
    rope0 = torch.randn((n_tok_rank, 64), device=dev, dtype=torch.bfloat16) * 0.5
    lat1 = torch.randn((n_tok_rank, 512), device=dev, dtype=torch.bfloat16) * 0.5 - 0.25
    rope1 = torch.randn((n_tok_rank, 64), device=dev, dtype=torch.bfloat16) * 0.5
    slots_r = torch.arange(n_tok_rank, device=dev, dtype=torch.int64)
    no_st = torch.full((n_tok_rank,), -1, device=dev, dtype=torch.int32)
    _run(p_open, lat0, rope0, mla0, staging, slots_r, no_st, 64 * 512, pages_per_rank, n_tok_rank)
    _run(p_open, lat1, rope1, mla1, staging, slots_r, no_st, 64 * 512, pages_per_rank, n_tok_rank)
    # Seal pages 0..4 on rank 0 and 0..3 on rank 1 (mixed open + sealed across units!)
    _run(p_seal_from, lat0, mla0, torch.tensor([0, 64, 128, 192, 256], device=dev, dtype=torch.int32),
                torch.tensor([0, 1, 2, 3, 4], device=dev, dtype=torch.int32), pages_per_rank, 5)
    _run(p_seal_from, lat1, mla1, torch.tensor([0, 64, 128, 192], device=dev, dtype=torch.int32),
                torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.int32), pages_per_rank, 4)

    # 1. Test ernie55_context_gather_{tag} (physical units [0, 1, 2, 3, -1])
    pages = torch.tensor([0, 1, 2, 3, -1], device=dev, dtype=torch.int32)
    staged_mla = torch.full((5, 4, page_stride), 0xCC, device=dev, dtype=torch.uint8)
    staged_idx = torch.full((5, 256, 132), 0xDD, device=dev, dtype=torch.uint8)
    _run(p_gather, mla0, mla1, idx0, idx1, pages, staged_mla, staged_idx, 5)
    assert torch.equal(staged_mla[0], mla0[0:4]) and torch.equal(staged_idx[0], idx0[0:256])
    assert torch.equal(staged_mla[1], mla1[0:4]) and torch.equal(staged_idx[1], idx1[0:256])
    assert torch.equal(staged_mla[2], mla0[4:8]) and torch.equal(staged_idx[2], idx0[256:512])
    assert torch.equal(staged_mla[3], mla1[4:8]) and torch.equal(staged_idx[3], idx1[256:512])
    assert (staged_mla[4] == 0xCC).all() and (staged_idx[4] == 0xDD).all()
    _run(p_gather, mla0, mla1, idx0, idx1, pages, staged_mla, staged_idx, 0)  # zero no-op

    # 2. Test ernie55_context_partial_{tag} + context_combine(sink) vs single-GPU attention over staged_mla[:4]
    rows = 4
    query = torch.randn((rows, 64, 576), device=dev, dtype=torch.bfloat16) * 0.4
    sink_f32 = torch.randn((64,), device=dev, dtype=torch.float32) * 1.5
    sink_bf16 = sink_f32.to(torch.bfloat16)
    sel0 = torch.full((rows, emla.UNION), -1, device=dev, dtype=torch.int32)
    sel1 = torch.full((rows, emla.UNION), -1, device=dev, dtype=torch.int32)
    len0 = torch.tensor([180, 95, 0, 0], device=dev, dtype=torch.int32)
    len1 = torch.tensor([140, 0, 110, 0], device=dev, dtype=torch.int32)
    sel_all = torch.full((rows, emla.UNION), -1, device=dev, dtype=torch.int32)
    len_all = len0 + len1
    for r in range(rows):
        n0, n1 = int(len0[r]), int(len1[r])
        s0 = torch.randperm(n_tok_rank, device=dev, dtype=torch.int32)[:n0]
        s1 = torch.randperm(n_tok_rank, device=dev, dtype=torch.int32)[:n1]
        sel0[r, :n0] = s0
        sel1[r, :n1] = s1
        # Map local slots to global slots in staged_mla (unit 0->even0, 1->odd0, 2->even1, 3->odd1)
        g0 = (s0 // 256) * 512 + (s0 % 256)
        g1 = (s1 // 256) * 512 + 256 + (s1 % 256)
        sel_all[r, : n0 + n1] = torch.cat((g0, g1))

    o0 = torch.empty((rows, 64, 512), device=dev, dtype=torch.bfloat16)
    l0 = torch.empty((rows, 64), device=dev, dtype=torch.float32)
    o1 = torch.empty_like(o0)
    l1 = torch.empty_like(l0)
    sc_p = torch.empty((p_part.scratch["scratch"](rows),), device=dev, dtype=torch.uint8)
    _run(p_part, query, mla0, sel0, len0, o0, l0, sc_p, rows, sm_count)
    _run(p_part, query, mla1, sel1, len1, o1, l1, sc_p, rows, sm_count)
    out_cs = torch.empty_like(o0)
    _run(p_comb, o0, l0, o1, l1, sink_bf16.float(), out_cs, rows)

    # Compare against single-GPU full BMS attention on staged_mla[:4]
    flat_staged = staged_mla[:4].reshape(16, page_stride).contiguous()
    out_full = torch.empty_like(o0)
    lse_full = torch.empty_like(l0)
    sc_a = torch.empty((p_attn.scratch["scratch"](rows),), device=dev, dtype=torch.uint8)
    _run(p_attn, query, flat_staged, sel_all, len_all, sink_bf16, out_full, lse_full, sc_a, rows, sm_count)

    assert (out_cs[3] == 0).all()
    for r in range(3):
        cos = _cosine(out_cs[r], out_full[r])
        max_diff = (out_cs[r].float() - out_full[r].float()).abs().max().item()
        assert cos >= 0.9999 and max_diff <= 0.02, f"r={r} cos={cos} max_diff={max_diff}"

    # live_rows & zero-row check on context_partial
    live_ptr = torch.tensor([2], device=dev, dtype=torch.int32)
    o0_l = torch.full_like(o0, 5.0)
    l0_l = torch.full_like(l0, 5.0)
    _run(p_part_live, query, mla0, sel0, len0, o0_l, l0_l, sc_p, live_ptr, rows, sm_count)
    assert torch.equal(o0_l[:2], o0[:2]) and torch.equal(l0_l[:2], l0[:2])
    assert (o0_l[2:] == 5.0).all() and (l0_l[2:] == 5.0).all()
    _run(p_part, query, mla0, sel0, len0, o0, l0, sc_p, 0, sm_count)


@pytest.mark.parametrize("family,tp", [("hy4", 1), ("hy4", 2), ("hy4f", 1), ("hy4f", 2)])
@pytest.mark.parametrize("kv_cache", ["i4m:bf16", "i4m:i8"])
def test_hy4_and_hy4f_bms_option_a_e2e_sink_gate_gpu(family: str, tp: int, kv_cache: str):
    """HY4 & HY4-Flash BMS E2E: latent pre-pass -> Option (a) open_write+seal_from+seal -> DSA decode -> sink_gate_uv."""
    _require_cuda()
    dev = torch.device("cuda")
    torch.manual_seed(2000 + hash((family, tp, kv_cache)) % 1000)

    flash = (family == "hy4f")
    heads = (32 if tp == 1 else 16) if flash else (64 if tp == 1 else 32)
    dims = {"q_lora_rank": 1024, "norm_eps": 1e-5} if flash else {"q_lora_rank": 2048, "norm_eps": 1e-6}
    g = hmla.Hy4MlaGeometry(heads=heads, window_size=None, kv_cache=kv_cache, **dims)
    k1_kv = "i4:bf16" if kv_cache == "i4m:bf16" else "i4:i8"
    g_k1 = hmla.Hy4MlaGeometry(heads=heads, window_size=None, kv_cache=k1_kv, **dims)

    p_lat = hmla.compile_hy4_mla_bms_latent_aot(g)
    p_lat_live = hmla.compile_hy4_mla_bms_latent_aot(g, live_rows=True)
    p_open = hmla.compile_hy4_mla_bms_open_write_aot(g)
    p_seal = hmla.compile_hy4_mla_bms_seal_aot(g)
    p_seal_from = hmla.compile_hy4_mla_bms_seal_from_launch_rows_aot(g)
    p_dec = hmla.compile_hy4_mla_attention_aot(g, max_rows=64, max_context=2048, mode="decode", page_size=1)
    p_dec_live = hmla.compile_hy4_mla_attention_aot(g, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)
    p_dec_k1 = hmla.compile_hy4_mla_attention_aot(g_k1, max_rows=64, max_context=2048, mode="decode", page_size=1)
    p_sguv = hmla.compile_hy4_mla_sink_gate_uv_aot(g)

    # 1. Latent pre-pass (140 prefill tokens + 60 decode tokens = 200 total -> 3 full sealed pages + 8 open tail)
    prefill_n, decode_n = 140, 60
    total_n = prefill_n + decode_n
    q_a = torch.randn((total_n, g.q_lora_rank), device=dev, dtype=torch.bfloat16) * 0.5
    kv_a = torch.randn((total_n, 576), device=dev, dtype=torch.bfloat16) * 0.5 + 0.15
    q_norm = torch.randn((g.q_lora_rank,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
    kv_norm = torch.randn((512,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
    # 3-axis M-RoPE positions (distinct T, H, W on multimodal rows)
    pos_t = torch.arange(total_n, device=dev, dtype=torch.int64)
    positions = torch.stack((pos_t, pos_t + 3, pos_t * 2), dim=-1).contiguous()
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 64, 2, device=dev, dtype=torch.float32) / 64.0))

    q_resid = torch.empty((total_n, g.q_lora_rank), device=dev, dtype=torch.bfloat16)
    latent = torch.empty((total_n, 512), device=dev, dtype=torch.bfloat16)
    rope = torch.empty((total_n, 64), device=dev, dtype=torch.bfloat16)
    _run(p_lat, q_a, kv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope, total_n)
    _run(p_lat, q_a, kv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope, 0)

    ref_qr, ref_lat, ref_rope = _torch_hy4_latent_oracle(
        q_a, kv_a, q_norm, kv_norm, positions, inv_freq, g.norm_eps, g.mrope_section
    )
    assert torch.allclose(q_resid.float(), ref_qr.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(latent.float(), ref_lat.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(rope.float(), ref_rope.float(), atol=2e-2, rtol=2e-2)

    # live_rows latent check
    q_rl = torch.full((16, g.q_lora_rank), 6.0, device=dev, dtype=torch.bfloat16)
    lat_l = torch.full((16, 512), 6.0, device=dev, dtype=torch.bfloat16)
    rope_l = torch.full((16, 64), 6.0, device=dev, dtype=torch.bfloat16)
    _run(p_lat_live, q_a[:16], kv_a[:16], q_norm, kv_norm, positions[:16], inv_freq, q_rl, lat_l, rope_l,
               torch.tensor([7], device=dev, dtype=torch.int32), 16)
    assert torch.equal(q_rl[:7], q_resid[:7]) and torch.equal(lat_l[:7], latent[:7]) and torch.equal(rope_l[:7], rope[:7])
    assert (q_rl[7:] == 6.0).all() and (lat_l[7:] == 6.0).all() and (rope_l[7:] == 6.0).all()

    # 2. Option (a) I1/I2 mixed prefill + decode with strictly 1 persistent staging slot!
    num_pages = 4
    cache = torch.zeros((num_pages, g.page_stride_bytes), device=dev, dtype=torch.uint8)
    staging = torch.zeros((1, 64, 512), device=dev, dtype=torch.bfloat16)

    # First check G3 bitwise K1 open-page parity on all 200 open rows before sealing
    _run(p_open, 
        latent, rope, cache, staging,
        torch.arange(total_n, device=dev, dtype=torch.int64),
        torch.full((total_n,), -1, device=dev, dtype=torch.int32),
        64 * 512, num_pages, total_n,
    )
    k1_flat = cache[:, : 64 * g.record_bytes].reshape(num_pages * 64, g.record_bytes)[:total_n].contiguous()

    rows = 5
    query = torch.randn((rows, heads, 576), device=dev, dtype=torch.bfloat16) * 0.4
    pt_width = 256
    page_table = torch.full((rows, pt_width), -1, device=dev, dtype=torch.int32)
    cache_seqlens = torch.tensor([195, 130, 64, 200, 0], device=dev, dtype=torch.int32)
    cu_seqlens = torch.arange(rows + 1, device=dev, dtype=torch.int32)
    for r in range(rows - 1):
        L = int(cache_seqlens[r].item())
        page_table[r, :L] = torch.randperm(total_n, device=dev, dtype=torch.int32)[:L]
    attn_bms = torch.empty((rows, heads, 512), device=dev, dtype=torch.bfloat16)
    lse_bms = torch.empty((rows, heads), device=dev, dtype=torch.float32)
    scratch = torch.empty((p_dec.scratch["scratch"](rows),), device=dev, dtype=torch.uint8)
    _run(p_dec, query, cache, page_table, cache_seqlens, cu_seqlens, attn_bms, lse_bms, scratch, rows, rows, pt_width, 16)

    attn_k1 = torch.empty_like(attn_bms)
    lse_k1 = torch.empty_like(lse_bms)
    _run(p_dec_k1, query, k1_flat, page_table, cache_seqlens, cu_seqlens, attn_k1, lse_k1, scratch, rows, rows, pt_width, 16)
    assert torch.equal(attn_bms[:4], attn_k1[:4]), f"G3 open-page bitwise attn diff: {(attn_bms[:4].float()-attn_k1[:4].float()).abs().max()}"
    assert torch.equal(lse_bms[:4], lse_k1[:4]), f"G3 open-page bitwise lse diff: {(lse_bms[:4]-lse_k1[:4]).abs().max()}"

    # Now run actual Option (a) lifecycle:
    # Prefill 140 rows (pages 0,1 full -> seal_from; page 2 rows 0..11 -> staging slot 0)
    cache.zero_()
    st_pref = torch.full((prefill_n,), -1, device=dev, dtype=torch.int32)
    st_pref[128:] = 0
    _run(p_open, latent[:prefill_n], rope[:prefill_n], cache, staging,
           torch.arange(prefill_n, device=dev, dtype=torch.int64), st_pref, 64 * 512, num_pages, prefill_n)
    _run(p_seal_from, latent[:prefill_n], cache,
                torch.tensor([0, 64], device=dev, dtype=torch.int32),
                torch.tensor([0, 1], device=dev, dtype=torch.int32), num_pages, 2)
    # Decode chunk A: rows 140..191 complete page 2 in staging slot 0 -> seal page 2 via staging!
    _run(p_open, latent[140:192], rope[140:192], cache, staging,
           torch.arange(140, 192, device=dev, dtype=torch.int64),
           torch.zeros((52,), device=dev, dtype=torch.int32), 64 * 512, num_pages, 52)
    _run(p_seal, staging, cache, torch.tensor([0], device=dev, dtype=torch.int32),
           torch.tensor([2], device=dev, dtype=torch.int32), 64 * 512, num_pages, 1)
    # Decode chunk B: rows 192..199 open page 3 in reused staging slot 0!
    _run(p_open, latent[192:200], rope[192:200], cache, staging,
           torch.arange(192, 200, device=dev, dtype=torch.int64),
           torch.zeros((8,), device=dev, dtype=torch.int32), 64 * 512, num_pages, 8)

    # Pages 0,1,2 are sealed; page 3 is open (mixed!) -> attend + fold sink + gate + W_UV!
    # Run active_splits=16 last so attn_bms/lse_bms match p_dec_live(..., 16) below bit-for-bit.
    for active_splits in (1, 16):
        _run(p_dec, query, cache, page_table, cache_seqlens, cu_seqlens, attn_bms, lse_bms, scratch,
              rows, rows, pt_width, active_splits)
        w_uv = torch.randn((heads, 256, 512), device=dev, dtype=torch.bfloat16) * 0.1
        gate = torch.randn((rows, heads, 256), device=dev, dtype=torch.bfloat16) * 0.7
        sink = torch.randn((heads,), device=dev, dtype=torch.float32) * 1.5
        out_sguv = torch.empty((rows, heads, 256), device=dev, dtype=torch.bfloat16)
        _run(p_sguv, attn_bms, w_uv, gate, lse_bms, sink, out_sguv, rows)

        ref_attn = torch.empty((rows, heads, 512), device=dev, dtype=torch.float32)
        ref_lse = torch.empty((rows, heads), device=dev, dtype=torch.float32)
        for r in range(rows):
            L = int(cache_seqlens[r].item())
            sl = page_table[r, :L]
            kl, kr = _torch_dequant_bms_slots(cache, sl, g.kv_layout)
            ref_attn[r], ref_lse[r] = _torch_sparse_mla_oracle(query[r], kl, kr, sl >= 0, sink=None, lse_base="e")
        assert (attn_bms[4] == 0).all() and torch.isneginf(lse_bms[4]).all()
        for r in range(4):
            assert _cosine(attn_bms[r], ref_attn[r]) >= 0.999
            assert (attn_bms[r].float() - ref_attn[r]).abs().max().item() <= 0.035
            assert (lse_bms[r] - ref_lse[r]).abs().max().item() <= 0.03
        ref_sguv = _torch_sink_gate_uv_oracle(ref_attn[:4], ref_lse[:4], sink, gate[:4], w_uv)
        assert _cosine(out_sguv[:4], ref_sguv) >= 0.998

    # live_rows check
    live_n = 2
    attn_l = torch.full_like(attn_bms, 4.0)
    lse_l = torch.full_like(lse_bms, 4.0)
    _run(p_dec_live, query, cache, page_table, cache_seqlens, cu_seqlens, attn_l, lse_l, scratch,
               torch.tensor([live_n], device=dev, dtype=torch.int32), rows, rows, pt_width, 16)
    assert torch.equal(attn_l[:live_n], attn_bms[:live_n]) and torch.equal(lse_l[:live_n], lse_bms[:live_n])
    assert (attn_l[live_n:] == 4.0).all() and (lse_l[live_n:] == 4.0).all()


@pytest.mark.parametrize("family", ["hy4", "hy4f"])
@pytest.mark.parametrize("kv_cache", ["i4m:bf16", "i4m:i8"])
def test_hy4_and_hy4f_bms_context_split_partial_and_gather_gpu(family: str, kv_cache: str):
    """HY4 & HY4-Flash ContextSplit: paged_staging_gather_kv + mla_dsa_partial(h0, h_half) -> lse_combine2(sink) -> gate_uv."""
    _require_cuda()
    dev = torch.device("cuda")
    torch.manual_seed(2200 + hash((family, kv_cache)) % 1000)

    flash = (family == "hy4f")
    full_heads = 32 if flash else 64
    half = full_heads // 2
    dims = {"q_lora_rank": 1024, "norm_eps": 1e-5} if flash else {"q_lora_rank": 2048, "norm_eps": 1e-6}
    g_full = hmla.Hy4MlaGeometry(heads=full_heads, window_size=None, kv_cache=kv_cache, **dims)
    g_half = hmla.Hy4MlaGeometry(heads=half, window_size=None, kv_cache=kv_cache, **dims)

    p_open = hmla.compile_hy4_mla_bms_open_write_aot(g_full)
    p_seal_from = hmla.compile_hy4_mla_bms_seal_from_launch_rows_aot(g_full)
    p_gather = hmla.compile_hy4_paged_staging_gather_kv_aot(g_full)
    p_p0 = hmla.compile_hy4_mla_dsa_partial_aot(g_full, max_rows=128, head_begin=0, head_count=half, num_splits=16, row_chunk_size=64)
    p_p1 = hmla.compile_hy4_mla_dsa_partial_aot(g_full, max_rows=128, head_begin=half, head_count=half, num_splits=16, row_chunk_size=64)
    p_p0_live = hmla.compile_hy4_mla_dsa_partial_aot(g_full, max_rows=128, head_begin=0, head_count=half, num_splits=16, row_chunk_size=64, live_rows=True)
    p_comb = csplit.compile_lse_combine2_aot(heads=half, has_sink=True)
    p_guv = hmla.compile_hy4_mla_gate_uv_aot(g_half)
    p_full_dec = hmla.compile_hy4_mla_attention_aot(g_full, max_rows=64, max_context=2048, mode="decode", page_size=1)
    p_full_sguv = hmla.compile_hy4_mla_sink_gate_uv_aot(g_full)

    # 3 BMS pages per rank (2 sealed + 1 open)
    pages_r = 3
    n_tok_r = pages_r * 64
    pool0 = torch.zeros((pages_r, g_full.page_stride_bytes), device=dev, dtype=torch.uint8)
    pool1 = torch.zeros((pages_r, g_full.page_stride_bytes), device=dev, dtype=torch.uint8)
    staging = torch.empty((1, 64, 512), device=dev, dtype=torch.bfloat16)
    lat0 = torch.randn((n_tok_r, 512), device=dev, dtype=torch.bfloat16) * 0.5 + 0.2
    rope0 = torch.randn((n_tok_r, 64), device=dev, dtype=torch.bfloat16) * 0.5
    lat1 = torch.randn((n_tok_r, 512), device=dev, dtype=torch.bfloat16) * 0.5 - 0.2
    rope1 = torch.randn((n_tok_r, 64), device=dev, dtype=torch.bfloat16) * 0.5
    sl_r = torch.arange(n_tok_r, device=dev, dtype=torch.int64)
    no_st = torch.full((n_tok_r,), -1, device=dev, dtype=torch.int32)
    _run(p_open, lat0, rope0, pool0, staging, sl_r, no_st, 64 * 512, pages_r, n_tok_r)
    _run(p_open, lat1, rope1, pool1, staging, sl_r, no_st, 64 * 512, pages_r, n_tok_r)
    _run(p_seal_from, lat0, pool0, torch.tensor([0, 64], device=dev, dtype=torch.int32),
                torch.tensor([0, 1], device=dev, dtype=torch.int32), pages_r, 2)
    _run(p_seal_from, lat1, pool1, torch.tensor([0, 64], device=dev, dtype=torch.int32),
                torch.tensor([0, 1], device=dev, dtype=torch.int32), pages_r, 2)

    # 1. Test paged_staging_gather_kv interleaving rank0 -> even logical pages, rank1 -> odd logical pages
    staged = torch.full((6, g_full.page_stride_bytes), 0xEE, device=dev, dtype=torch.uint8)
    tbl0 = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    tbl1 = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    _run(p_gather, pool0, tbl0, staged, n_tok_r, 2, 0)
    _run(p_gather, pool1, tbl1, staged, n_tok_r, 2, 1)
    assert torch.equal(staged[0], pool0[0]) and torch.equal(staged[2], pool0[1]) and torch.equal(staged[4], pool0[2])
    assert torch.equal(staged[1], pool1[0]) and torch.equal(staged[3], pool1[1]) and torch.equal(staged[5], pool1[2])
    _run(p_gather, pool0, tbl0, staged, 0, 2, 0)  # zero-row safe no-op

    # 2. Run mla_dsa_partial(h0, h_half) on pool0 & pool1 -> lse_combine2(has_sink=True) -> mla_gate_uv
    rows = 4
    query = torch.randn((rows, full_heads, 576), device=dev, dtype=torch.bfloat16) * 0.4
    pt_w = 320
    pt0 = torch.full((rows, pt_w), -1, device=dev, dtype=torch.int32)
    pt1 = torch.full((rows, pt_w), -1, device=dev, dtype=torch.int32)
    len0 = torch.tensor([140, 80, 0, 0], device=dev, dtype=torch.int32)
    len1 = torch.tensor([120, 0, 90, 0], device=dev, dtype=torch.int32)
    pt_all = torch.full((rows, pt_w), -1, device=dev, dtype=torch.int32)
    len_all = len0 + len1
    for r in range(rows):
        n0, n1 = int(len0[r]), int(len1[r])
        s0 = torch.randperm(n_tok_r, device=dev, dtype=torch.int32)[:n0]
        s1 = torch.randperm(n_tok_r, device=dev, dtype=torch.int32)[:n1]
        pt0[r, :n0] = s0
        pt1[r, :n1] = s1
        # Map into interleaved staged pool
        g0 = (s0 // 64) * 128 + (s0 % 64)
        g1 = (s1 // 64) * 128 + 64 + (s1 % 64)
        pt_all[r, : n0 + n1] = torch.cat((g0, g1))
    cu = torch.arange(rows + 1, device=dev, dtype=torch.int32)

    sc_p = torch.empty((p_p0.scratch["scratch"](rows),), device=dev, dtype=torch.uint8)
    o0_h0 = torch.empty((rows, half, 512), device=dev, dtype=torch.bfloat16)
    l0_h0 = torch.empty((rows, half), device=dev, dtype=torch.float32)
    o1_h0 = torch.empty_like(o0_h0)
    l1_h0 = torch.empty_like(l0_h0)
    o0_h1 = torch.empty_like(o0_h0)
    l0_h1 = torch.empty_like(l0_h0)
    o1_h1 = torch.empty_like(o0_h0)
    l1_h1 = torch.empty_like(l0_h0)

    _run(p_p0, query, pool0, pt0, len0, cu, o0_h0, l0_h0, sc_p, rows, pt_w, 16)
    _run(p_p0, query, pool1, pt1, len1, cu, o1_h0, l1_h0, sc_p, rows, pt_w, 16)
    _run(p_p1, query, pool0, pt0, len0, cu, o0_h1, l0_h1, sc_p, rows, pt_w, 16)
    _run(p_p1, query, pool1, pt1, len1, cu, o1_h1, l1_h1, sc_p, rows, pt_w, 16)

    sink = torch.randn((full_heads,), device=dev, dtype=torch.float32) * 1.5
    w_uv = torch.randn((full_heads, 256, 512), device=dev, dtype=torch.bfloat16) * 0.1
    gate = torch.randn((rows, full_heads, 256), device=dev, dtype=torch.bfloat16) * 0.7

    comb_h0 = torch.empty_like(o0_h0)
    comb_h1 = torch.empty_like(o0_h1)
    _run(p_comb, o0_h0, l0_h0, o1_h0, l1_h0, sink[:half], comb_h0, rows)
    _run(p_comb, o0_h1, l0_h1, o1_h1, l1_h1, sink[half:], comb_h1, rows)

    out_h0 = torch.empty((rows, half, 256), device=dev, dtype=torch.bfloat16)
    out_h1 = torch.empty((rows, half, 256), device=dev, dtype=torch.bfloat16)
    _run(p_guv, comb_h0, w_uv[:half].contiguous(), gate[:, :half, :].contiguous(), out_h0, rows)
    _run(p_guv, comb_h1, w_uv[half:].contiguous(), gate[:, half:, :].contiguous(), out_h1, rows)
    out_cs = torch.cat((out_h0, out_h1), dim=1)

    # Full single-GPU decode + sink_gate_uv over staged BMS pool
    attn_full = torch.empty((rows, full_heads, 512), device=dev, dtype=torch.bfloat16)
    lse_full = torch.empty((rows, full_heads), device=dev, dtype=torch.float32)
    sc_d = torch.empty((p_full_dec.scratch["scratch"](rows),), device=dev, dtype=torch.uint8)
    _run(p_full_dec, query, staged, pt_all, len_all, cu, attn_full, lse_full, sc_d, rows, rows, pt_w, 16)
    out_full = torch.empty((rows, full_heads, 256), device=dev, dtype=torch.bfloat16)
    _run(p_full_sguv, attn_full, w_uv, gate, lse_full, sink, out_full, rows)

    assert (comb_h0[3] == 0).all() and (comb_h1[3] == 0).all()
    for r in range(3):
        cos = _cosine(out_cs[r], out_full[r])
        assert cos >= 0.999, f"family={family} r={r} cos={cos}"

    # live_rows check on partial (single chunk)
    o_l = torch.full_like(o0_h0, 3.0)
    l_l = torch.full_like(l0_h0, 3.0)
    _run(p_p0_live, query, pool0, pt0, len0, cu, o_l, l_l, sc_p,
              torch.tensor([2], device=dev, dtype=torch.int32), rows, pt_w, 16)
    assert torch.equal(o_l[:2], o0_h0[:2]) and torch.equal(l_l[:2], l0_h0[:2])
    assert (o_l[2:] == 3.0).all() and (l_l[2:] == 3.0).all()

    # 3. Multi-chunk row_offset > 0 regression (Review #1196):
    #    rows=96 > row_chunk_size=64 (chunk 0 = [0..63], chunk 1 = [64..95] with first=64)
    #    and live_rows=80 > 64 across both h0 and h_half. Proves chunk 1 reads rows [64..79]
    #    and writes [64..79] without corrupting chunk 0 [0..63] or touching padded tail [80..95].
    p_p1_live = hmla.compile_hy4_mla_dsa_partial_aot(
        g_full, max_rows=128, head_begin=half, head_count=half, num_splits=16, row_chunk_size=64, live_rows=True
    )
    mc_rows, mc_live = 96, 80
    mc_q = torch.randn((mc_rows, full_heads, 576), device=dev, dtype=torch.bfloat16) * 0.4
    # Make chunk 1 queries strongly distinct from chunk 0 queries so any mis-indexing fails immediately.
    mc_q[64:] = -mc_q[64:] - 0.35
    mc_pt = torch.full((mc_rows, pt_w), -1, device=dev, dtype=torch.int32)
    mc_len = torch.empty((mc_rows,), device=dev, dtype=torch.int32)
    for r in range(mc_rows):
        L = 24 + ((r * 19) % 150)
        mc_pt[r, :L] = torch.randperm(n_tok_r, device=dev, dtype=torch.int32)[:L]
        mc_len[r] = L
    mc_cu = torch.arange(mc_rows + 1, device=dev, dtype=torch.int32)
    sc_mc = torch.empty((p_p0.scratch["scratch"](mc_rows),), device=dev, dtype=torch.uint8)
    live_80 = torch.tensor([mc_live], device=dev, dtype=torch.int32)

    for hb, p_base, p_live in ((0, p_p0, p_p0_live), (half, p_p1, p_p1_live)):
        mc_o_ref = torch.empty((mc_rows, half, 512), device=dev, dtype=torch.bfloat16)
        mc_l_ref = torch.empty((mc_rows, half), device=dev, dtype=torch.float32)
        _run(p_base, mc_q, pool0, mc_pt, mc_len, mc_cu, mc_o_ref, mc_l_ref, sc_mc, mc_rows, pt_w, 16)

        mc_o_live = torch.full((mc_rows, half, 512), 3.0, device=dev, dtype=torch.bfloat16)
        mc_l_live = torch.full((mc_rows, half), 3.0, device=dev, dtype=torch.float32)
        _run(p_live, mc_q, pool0, mc_pt, mc_len, mc_cu, mc_o_live, mc_l_live, sc_mc, live_80, mc_rows, pt_w, 16)

        # Bitwise equality across ALL 80 live rows (both chunk 0 [0..63] and chunk 1 [64..79])
        assert torch.equal(mc_o_live[:mc_live], mc_o_ref[:mc_live]), f"multichunk live out mismatch hb={hb}"
        assert torch.equal(mc_l_live[:mc_live], mc_l_ref[:mc_live]), f"multichunk live lse mismatch hb={hb}"
        # Padded tail [80..95] strictly untouched
        assert (mc_o_live[mc_live:] == 3.0).all() and (mc_l_live[mc_live:] == 3.0).all()

        # Verify representative rows in BOTH chunk 0 (0, 17, 63) and chunk 1 (64, 71, 79) against FP32 Torch oracle
        for r in (0, 17, 63, 64, 71, 79):
            L = int(mc_len[r].item())
            sl = mc_pt[r, :L]
            kl, kr = _torch_dequant_bms_slots(pool0, sl, g_full.kv_layout)
            ref_a, ref_l = _torch_sparse_mla_oracle(
                mc_q[r, hb : hb + half], kl, kr, sl >= 0, sink=None, lse_base="2"
            )
            cos = _cosine(mc_o_live[r], ref_a)
            lse_err = (mc_l_live[r] - ref_l).abs().max().item()
            assert cos >= 0.999, f"multichunk family={family} hb={hb} r={r} cos={cos}"
            assert lse_err <= 0.04, f"multichunk family={family} hb={hb} r={r} lse_err={lse_err}"


@pytest.mark.parametrize("family", ["hy4", "hy4f"])
@pytest.mark.parametrize("kv_cache", ["i4m:bf16", "i4m:i8"])
def test_hy4_and_hy4f_dfly2_draft_bms_e2e_gpu(family: str, kv_cache: str):
    """DFly2 draft E2E over target BMS pages: draft_gather (open+sealed) -> rank_norm_pack -> draft_attention -> sink_gate_uv."""
    _require_cuda()
    dev = torch.device("cuda")
    torch.manual_seed(2400 + hash((family, kv_cache)) % 1000)

    flash = (family == "hy4f")
    heads = 32 if flash else 64
    width = 6 if flash else 7
    dims = {"q_lora_rank": 1024, "norm_eps": 1e-5} if flash else {"q_lora_rank": 2048, "norm_eps": 1e-6}
    g = hmla.Hy4MlaGeometry(heads=heads, window_size=None, kv_cache=kv_cache, **dims)

    p_open = hmla.compile_hy4_mla_bms_open_write_aot(g)
    p_seal_from = hmla.compile_hy4_mla_bms_seal_from_launch_rows_aot(g)
    p_dgath = hmla.compile_hy4_draft_gather_bms_aot(g)
    p_dpack = hmla.compile_hy4_mla_rank_norm_pack_aot(g)
    p_dattn = hmla.compile_hy4_draft_attention_aot(g, max_rows=width * 8, max_context=2048 + width)
    p_sguv = hmla.compile_hy4_mla_sink_gate_uv_aot(g)

    # Target BMS pool: 4 pages (256 tokens) — seal pages 0 & 1, leave pages 2 & 3 OPEN
    num_pages = 4
    n_tok = num_pages * 64
    target_pool = torch.zeros((num_pages, g.page_stride_bytes), device=dev, dtype=torch.uint8)
    staging_tmp = torch.empty((1, 64, 512), device=dev, dtype=torch.bfloat16)
    t_lat = torch.randn((n_tok, 512), device=dev, dtype=torch.bfloat16) * 0.5 + 0.3
    t_rope = torch.randn((n_tok, 64), device=dev, dtype=torch.bfloat16) * 0.5
    _run(p_open, t_lat, t_rope, target_pool, staging_tmp,
           torch.arange(n_tok, device=dev, dtype=torch.int64),
           torch.full((n_tok,), -1, device=dev, dtype=torch.int32), 64 * 512, num_pages, n_tok)
    _run(p_seal_from, t_lat, target_pool,
                torch.tensor([0, 64], device=dev, dtype=torch.int32),
                torch.tensor([0, 1], device=dev, dtype=torch.int32), num_pages, 2)

    # 1. DFly2 draft_gather: recall 80 mixed slots (40 sealed from pages 0..1 + 40 open from pages 2..3)
    recall_n = 80
    pt_w = recall_n + width
    draft_kv = torch.full((pt_w, g.record_bytes), 0xAA, device=dev, dtype=torch.uint8)
    recall_slots = torch.cat((
        torch.randperm(128, device=dev, dtype=torch.int32)[:40],
        torch.randperm(128, device=dev, dtype=torch.int32)[:40] + 128,
    ))
    _run(p_dgath, target_pool, recall_slots, draft_kv, recall_n, 1, 0)
    _run(p_dgath, target_pool, recall_slots, draft_kv, 0, 1, 0)  # zero no-op

    # Exact G3 bitwise identity on EVERY open-page gathered slot!
    for i in range(40, 80):
        slot = int(recall_slots[i].item())
        pid, in_p = slot >> 6, slot & 63
        expected_rec = target_pool[pid, in_p * g.record_bytes : (in_p + 1) * g.record_bytes]
        assert torch.equal(draft_kv[i], expected_rec), f"open slot {slot} draft_gather not bitwise identical"

    # Exact RoPE + dequant fidelity on EVERY sealed-page gathered slot!
    orig_lat, orig_rope = _torch_dequant_bms_slots(target_pool, recall_slots[:40], g.kv_layout)
    gath_lat, gath_rope = _torch_dequant_flat_k1_slots(draft_kv, torch.arange(40, device=dev, dtype=torch.int32), g.kv_layout)
    assert torch.equal(gath_rope, orig_rope), "sealed slot RoPE bytes altered by draft_gather"
    assert _cosine(gath_lat, orig_lat) >= 0.996, f"sealed slot draft_gather cosine={_cosine(gath_lat, orig_lat)}"

    # Negative slot skip check
    neg_tbl = torch.tensor([-1], device=dev, dtype=torch.int32)
    sentinel = torch.full((1, g.record_bytes), 0x77, device=dev, dtype=torch.uint8)
    _run(p_dgath, target_pool, neg_tbl, sentinel, 1, 1, 0)
    assert (sentinel == 0x77).all()

    # 2. Append `width` new draft tokens into flat draft_kv[recall_n .. recall_n + width] via rank_norm_pack
    q_a = torch.randn((width, g.q_lora_rank), device=dev, dtype=torch.bfloat16) * 0.5
    kv_a = torch.randn((width, 576), device=dev, dtype=torch.bfloat16) * 0.5
    q_norm = torch.randn((g.q_lora_rank,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
    kv_norm = torch.randn((512,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
    write_slots = torch.arange(recall_n, recall_n + width, device=dev, dtype=torch.int64)
    pos = torch.arange(256, 256 + width, device=dev, dtype=torch.int64)[:, None].expand(width, 3).contiguous()
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 64, 2, device=dev, dtype=torch.float32) / 64.0))
    q_resid = torch.empty((width, g.q_lora_rank), device=dev, dtype=torch.bfloat16)
    _run(p_dpack, q_a, kv_a, q_norm, kv_norm, write_slots, pos, inv_freq, q_resid, draft_kv, width)
    _run(p_dpack, q_a, kv_a, q_norm, kv_norm, write_slots, pos, inv_freq, q_resid, draft_kv, 0)

    # 3. Draft attention (`bms_paged=False`) over flat draft_kv -> sink_gate_uv vs FP32 Torch oracle
    query = torch.randn((width, heads, 576), device=dev, dtype=torch.bfloat16) * 0.4
    pt = torch.full((width, pt_w), -1, device=dev, dtype=torch.int32)
    lens = torch.empty((width,), device=dev, dtype=torch.int32)
    for w in range(width):
        L = recall_n + w + 1
        pt[w, :L] = torch.arange(L, device=dev, dtype=torch.int32)
        lens[w] = L
    cu = torch.arange(width + 1, device=dev, dtype=torch.int32)
    attn_d = torch.empty((width, heads, 512), device=dev, dtype=torch.bfloat16)
    lse_d = torch.empty((width, heads), device=dev, dtype=torch.float32)
    sc_d = torch.empty((p_dattn.scratch["scratch"](width),), device=dev, dtype=torch.uint8)
    _run(p_dattn, query, draft_kv, pt, lens, cu, attn_d, lse_d, sc_d, width, width, pt_w, 16)

    w_uv = torch.randn((heads, 256, 512), device=dev, dtype=torch.bfloat16) * 0.1
    gate = torch.randn((width, heads, 256), device=dev, dtype=torch.bfloat16) * 0.7
    sink = torch.randn((heads,), device=dev, dtype=torch.float32) * 1.5
    out_d = torch.empty((width, heads, 256), device=dev, dtype=torch.bfloat16)
    _run(p_sguv, attn_d, w_uv, gate, lse_d, sink, out_d, width)

    all_lat, all_rope = _torch_dequant_flat_k1_slots(draft_kv, torch.arange(pt_w, device=dev, dtype=torch.int32), g.kv_layout)
    ref_a = torch.empty((width, heads, 512), device=dev, dtype=torch.float32)
    ref_l = torch.empty((width, heads), device=dev, dtype=torch.float32)
    for w in range(width):
        L = int(lens[w].item())
        ref_a[w], ref_l[w] = _torch_sparse_mla_oracle(
            query[w], all_lat[:L], all_rope[:L], torch.ones((L,), device=dev, dtype=torch.bool)
        )
    ref_out = _torch_sink_gate_uv_oracle(ref_a, ref_l, sink, gate, w_uv)
    assert _cosine(attn_d, ref_a) >= 0.999
    assert _cosine(out_d, ref_out) >= 0.998


def test_ernie55_and_hy4_bms_big_pid_int64_gpu():
    """Big-PID > 4 GiB Int64 addressing proof across ERNIE & HY4 BMS writers, sealers, readers, partials, gathers."""
    _require_cuda()
    dev = torch.device("cuda")
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    if free_bytes < 6 * (1 << 30):
        pytest.skip(f"need >= 6 GiB free VRAM for > 4 GiB Big-PID pool, have {free_bytes / (1<<30):.1f} GiB")

    torch.manual_seed(3001)
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    kind = "i4m:bf16"
    layout = k1.parse_mla_kv_cache(kind)
    page_stride = k1.mla_bms_page_layout(layout, page_rows=64).page_stride_bytes  # 27,712 B

    # 160,000 pages * 27,712 B = 4,433,920,000 B (> 4.13 GiB > 2^32!)
    # Park 4 contiguous BMS pages (= 1 ERNIE 256-token unit) at pid = 159,996..159,999!
    num_pages = 160_000
    base_pid = 159_996
    assert base_pid * page_stride > (1 << 32)
    big_pool = torch.empty((num_pages, page_stride), device=dev, dtype=torch.uint8)
    # Poison low pages (including 32-bit wrapped offset region)
    wrapped_pid = ((base_pid * page_stride) & 0xFFFFFFFF) // page_stride
    for poison_p in (0, 1, 2, 3, wrapped_pid, wrapped_pid + 1):
        big_pool[poison_p].fill_(0x7F)
    small_pool = torch.zeros((4, page_stride), device=dev, dtype=torch.uint8)

    n_tok = 4 * 64
    latent = torch.randn((n_tok, 512), device=dev, dtype=torch.bfloat16) * 0.5 + 0.25
    rope = torch.randn((n_tok, 64), device=dev, dtype=torch.bfloat16) * 0.5
    staging = torch.empty((1, 64, 512), device=dev, dtype=torch.bfloat16)
    no_st = torch.full((n_tok,), -1, device=dev, dtype=torch.int32)

    p_open = emla.compile_ernie55_mla_bms_open_write_aot(kind=kind)
    p_seal_from = emla.compile_ernie55_mla_bms_seal_from_launch_rows_aot(kind=kind)
    # Write + seal 2 pages (pages 0,1) and leave 2 pages (pages 2,3) open in BOTH small_pool and tail of big_pool
    small_slots = torch.arange(n_tok, device=dev, dtype=torch.int64)
    big_slots = small_slots + base_pid * 64
    _run(p_open, latent, rope, small_pool, staging, small_slots, no_st, 64 * 512, 4, n_tok)
    _run(p_open, latent, rope, big_pool, staging, big_slots, no_st, 64 * 512, num_pages, n_tok)
    _run(p_seal_from, latent, small_pool, torch.tensor([0, 64], device=dev, dtype=torch.int32),
                torch.tensor([0, 1], device=dev, dtype=torch.int32), 4, 2)
    _run(p_seal_from, latent, big_pool, torch.tensor([0, 64], device=dev, dtype=torch.int32),
                torch.tensor([base_pid, base_pid + 1], device=dev, dtype=torch.int32), num_pages, 2)
    assert torch.equal(big_pool[base_pid : base_pid + 4], small_pool)

    # 1. ERNIE attention (decode rows=2 & prefill rows=66) + context_partial + context_gather at > 4 GiB
    p_e_attn = emla.compile_ernie55_mla_attention_aot(kind=kind)
    p_e_part = ectx.compile_ernie55_context_partial_aot(kind=kind)
    p_e_gath = ectx.compile_ernie55_context_gather_bms_aot(kind=kind)
    for rows in (2, 66):
        q = torch.randn((rows, 64, 576), device=dev, dtype=torch.bfloat16) * 0.4
        sink = torch.randn((64,), device=dev, dtype=torch.bfloat16)
        sel_s = torch.full((rows, emla.UNION), -1, device=dev, dtype=torch.int32)
        sel_b = torch.full((rows, emla.UNION), -1, device=dev, dtype=torch.int32)
        lens = torch.full((rows,), 180, device=dev, dtype=torch.int32)
        for r in range(rows):
            perm = torch.randperm(n_tok, device=dev, dtype=torch.int32)[:180]
            sel_s[r, :180] = perm
            sel_b[r, :180] = perm + base_pid * 64
        o_s = torch.empty((rows, 64, 512), device=dev, dtype=torch.bfloat16)
        l_s = torch.empty((rows, 64), device=dev, dtype=torch.float32)
        o_b = torch.empty_like(o_s)
        l_b = torch.empty_like(l_s)
        sc = torch.empty((p_e_attn.scratch["scratch"](rows),), device=dev, dtype=torch.uint8)
        _run(p_e_attn, q, small_pool, sel_s, lens, sink, o_s, l_s, sc, rows, sm_count)
        _run(p_e_attn, q, big_pool, sel_b, lens, sink, o_b, l_b, sc, rows, sm_count)
        assert torch.equal(o_b, o_s) and torch.equal(l_b, l_s)
        if rows == 2:
            po_s, pl_s = torch.empty_like(o_s), torch.empty_like(l_s)
            po_b, pl_b = torch.empty_like(o_s), torch.empty_like(l_s)
            _run(p_e_part, q, small_pool, sel_s, lens, po_s, pl_s, sc, rows, sm_count)
            _run(p_e_part, q, big_pool, sel_b, lens, po_b, pl_b, sc, rows, sm_count)
            assert torch.equal(po_b, po_s) and torch.equal(pl_b, pl_s)

    # ERNIE context_gather with local unit = base_pid // 4 = 39999 -> physical unit = 39999 * 2 = 79998 (even -> bank 0)
    idx_big = torch.zeros((num_pages * 64, 132), device=dev, dtype=torch.uint8)
    idx_big[base_pid * 64 : (base_pid + 4) * 64] = 0x5A
    staged_m = torch.empty((1, 4, page_stride), device=dev, dtype=torch.uint8)
    staged_i = torch.empty((1, 256, 132), device=dev, dtype=torch.uint8)
    phys_unit = torch.tensor([(base_pid // 4) * 2], device=dev, dtype=torch.int32)
    _run(p_e_gath, big_pool, small_pool, idx_big, idx_big[:256], phys_unit, staged_m, staged_i, 1)
    assert torch.equal(staged_m[0], small_pool) and (staged_i[0] == 0x5A).all()
    del idx_big

    # 2. HY4 DSA decode + ContextSplit partial + paged_staging_gather_kv + DFly2 draft_gather at > 4 GiB
    g = hmla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kind)
    p_h_dec = hmla.compile_hy4_mla_attention_aot(g, max_rows=64, max_context=2048, mode="decode", page_size=1)
    p_h_part = hmla.compile_hy4_mla_dsa_partial_aot(g, max_rows=64, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64)
    p_h_gath = hmla.compile_hy4_paged_staging_gather_kv_aot(g)
    p_h_dg = hmla.compile_hy4_draft_gather_bms_aot(g)

    rows = 2
    qh = torch.randn((rows, 32, 576), device=dev, dtype=torch.bfloat16) * 0.4
    pt_s = torch.full((rows, 256), -1, device=dev, dtype=torch.int32)
    pt_b = torch.full((rows, 256), -1, device=dev, dtype=torch.int32)
    for r in range(rows):
        perm = torch.randperm(n_tok, device=dev, dtype=torch.int32)[:180]
        pt_s[r, :180] = perm
        pt_b[r, :180] = perm + base_pid * 64
    lens = torch.full((rows,), 180, device=dev, dtype=torch.int32)
    cu = torch.arange(rows + 1, device=dev, dtype=torch.int32)
    ao_s = torch.empty((rows, 32, 512), device=dev, dtype=torch.bfloat16)
    al_s = torch.empty((rows, 32), device=dev, dtype=torch.float32)
    ao_b, al_b = torch.empty_like(ao_s), torch.empty_like(al_s)
    sc_h = torch.empty((p_h_dec.scratch["scratch"](rows),), device=dev, dtype=torch.uint8)
    _run(p_h_dec, qh, small_pool, pt_s, lens, cu, ao_s, al_s, sc_h, rows, rows, 256, 16)
    _run(p_h_dec, qh, big_pool, pt_b, lens, cu, ao_b, al_b, sc_h, rows, rows, 256, 16)
    assert torch.equal(ao_b, ao_s) and torch.equal(al_b, al_s)

    po_s = torch.empty((rows, 16, 512), device=dev, dtype=torch.bfloat16)
    pl_s = torch.empty((rows, 16), device=dev, dtype=torch.float32)
    po_b, pl_b = torch.empty_like(po_s), torch.empty_like(pl_s)
    sc_hp = torch.empty((p_h_part.scratch["scratch"](rows),), device=dev, dtype=torch.uint8)
    _run(p_h_part, qh, small_pool, pt_s, lens, cu, po_s, pl_s, sc_hp, rows, 256, 16)
    _run(p_h_part, qh, big_pool, pt_b, lens, cu, po_b, pl_b, sc_hp, rows, 256, 16)
    assert torch.equal(po_b, po_s) and torch.equal(pl_b, pl_s)

    h_staged = torch.empty((4, page_stride), device=dev, dtype=torch.uint8)
    _run(p_h_gath, big_pool, torch.arange(base_pid, base_pid + 4, device=dev, dtype=torch.int32), h_staged, n_tok, 1, 0)
    assert torch.equal(h_staged, small_pool)

    dg_s = torch.empty((40, layout.record_bytes), device=dev, dtype=torch.uint8)
    dg_b = torch.empty_like(dg_s)
    pick_s = torch.tensor(list(range(0, 20)) + list(range(128, 148)), device=dev, dtype=torch.int32)
    _run(p_h_dg, small_pool, pick_s, dg_s, 40, 1, 0)
    _run(p_h_dg, big_pool, pick_s + base_pid * 64, dg_b, 40, 1, 0)
    assert torch.equal(dg_b, dg_s)


def test_ernie55_and_hy4_bms_spec_eq_decode_and_cuda_graph_replay_gpu():
    """Bitwise spec == decode under frozen kernel resolution + CUDA graph replay with 0 replay allocations."""
    _require_cuda()
    from b12x._lib.runtime_control import kernel_resolution_guard

    dev = torch.device("cuda")
    torch.manual_seed(4001)
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    kind = "i4m:i8"
    layout = k1.parse_mla_kv_cache(kind)
    page_stride = k1.mla_bms_page_layout(layout, page_rows=64).page_stride_bytes

    # Precompile ALL kernels BEFORE freezing kernel resolution
    p_open = emla.compile_ernie55_mla_bms_open_write_aot(kind=kind)
    p_seal_from = emla.compile_ernie55_mla_bms_seal_from_launch_rows_aot(kind=kind)
    p_e_attn = emla.compile_ernie55_mla_attention_aot(kind=kind)
    p_e_live = emla.compile_ernie55_mla_attention_aot(kind=kind, live_rows=True)
    g = hmla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kind)
    p_h_dec = hmla.compile_hy4_mla_attention_aot(g, max_rows=64, max_context=2048, mode="decode", page_size=1)
    p_h_live = hmla.compile_hy4_mla_attention_aot(g, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)

    num_pages = 4
    n_tok = num_pages * 64
    cache = torch.zeros((num_pages, page_stride), device=dev, dtype=torch.uint8)
    staging = torch.empty((1, 64, 512), device=dev, dtype=torch.bfloat16)
    lat = torch.randn((n_tok, 512), device=dev, dtype=torch.bfloat16) * 0.5 + 0.2
    rope = torch.randn((n_tok, 64), device=dev, dtype=torch.bfloat16) * 0.5
    _run(p_open, lat, rope, cache, staging, torch.arange(n_tok, device=dev, dtype=torch.int64),
           torch.full((n_tok,), -1, device=dev, dtype=torch.int32), 64 * 512, num_pages, n_tok)
    _run(p_seal_from, lat, cache, torch.tensor([0, 64], device=dev, dtype=torch.int32),
                torch.tensor([0, 1], device=dev, dtype=torch.int32), num_pages, 2)

    # Shared row 0 repeated inside widths 1, 2, 7, 16, 64
    qe = torch.randn((64, 64, 576), device=dev, dtype=torch.bfloat16) * 0.4
    sink_e = torch.randn((64,), device=dev, dtype=torch.bfloat16)
    sel_e = torch.full((64, emla.UNION), -1, device=dev, dtype=torch.int32)
    lens_e = torch.full((64,), 190, device=dev, dtype=torch.int32)
    for r in range(64):
        sel_e[r, :190] = torch.randperm(n_tok, device=dev, dtype=torch.int32)[:190]
    sc_e = torch.empty((p_e_attn.scratch["scratch"](64),), device=dev, dtype=torch.uint8)

    qh = torch.randn((64, 32, 576), device=dev, dtype=torch.bfloat16) * 0.4
    pt_h = torch.full((64, 256), -1, device=dev, dtype=torch.int32)
    lens_h = torch.full((64,), 190, device=dev, dtype=torch.int32)
    for r in range(64):
        pt_h[r, :190] = sel_e[r, :190]
    cu_h = torch.arange(65, device=dev, dtype=torch.int32)
    sc_h = torch.empty((p_h_dec.scratch["scratch"](64),), device=dev, dtype=torch.uint8)

    oe_ref = torch.empty((1, 64, 512), device=dev, dtype=torch.bfloat16)
    le_ref = torch.empty((1, 64), device=dev, dtype=torch.float32)
    oh_ref = torch.empty((1, 32, 512), device=dev, dtype=torch.bfloat16)
    lh_ref = torch.empty((1, 32), device=dev, dtype=torch.float32)

    # 1. Bitwise spec == decode under frozen kernel resolution (proves 0 live-row compile keys!)
    with kernel_resolution_guard("ernie_hy4_bms_spec_decode"):
        _run(p_e_attn, qe[:1], cache, sel_e[:1], lens_e[:1], sink_e, oe_ref, le_ref, sc_e, 1, sm_count)
        _run(p_h_dec, qh[:1], cache, pt_h[:1], lens_h[:1], cu_h[:2], oh_ref, lh_ref, sc_h, 1, 1, 256, 16)
        for width in (2, 7, 16, 64):
            oe = torch.empty((width, 64, 512), device=dev, dtype=torch.bfloat16)
            le = torch.empty((width, 64), device=dev, dtype=torch.float32)
            _run(p_e_attn, qe[:width], cache, sel_e[:width], lens_e[:width], sink_e, oe, le, sc_e, width, sm_count)
            assert torch.equal(oe[0], oe_ref[0]) and torch.equal(le[0], le_ref[0]), f"ERNIE spec!=decode width={width}"

            oh = torch.empty((width, 32, 512), device=dev, dtype=torch.bfloat16)
            lh = torch.empty((width, 32), device=dev, dtype=torch.float32)
            _run(p_h_dec, qh[:width], cache, pt_h[:width], lens_h[:width], cu_h[: width + 1], oh, lh, sc_h, width, width, 256, 16)
            assert torch.equal(oh[0], oh_ref[0]) and torch.equal(lh[0], lh_ref[0]), f"HY4 spec!=decode width={width}"

        # Live-rows bucket=64 with live=1 & live=7 matches exact row 0 bitwise
        live_ptr = torch.tensor([1], device=dev, dtype=torch.int32)
        oe_l = torch.empty((64, 64, 512), device=dev, dtype=torch.bfloat16)
        le_l = torch.empty((64, 64), device=dev, dtype=torch.float32)
        oh_l = torch.empty((64, 32, 512), device=dev, dtype=torch.bfloat16)
        lh_l = torch.empty((64, 32), device=dev, dtype=torch.float32)
        _run(p_e_live, qe, cache, sel_e, lens_e, sink_e, oe_l, le_l, sc_e, live_ptr, 64, sm_count)
        _run(p_h_live, qh, cache, pt_h, lens_h, cu_h, oh_l, lh_l, sc_h, live_ptr, 64, 64, 256, 16)
        assert torch.equal(oe_l[0], oe_ref[0]) and torch.equal(le_l[0], le_ref[0])
        assert torch.equal(oh_l[0], oh_ref[0]) and torch.equal(lh_l[0], lh_ref[0])

    # 2. CUDA Graph capture & replay with 0 replay allocations
    torch.cuda.synchronize()
    g_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(g_stream):
        # Warmup on capture stream
        _run(p_e_live, qe, cache, sel_e, lens_e, sink_e, oe_l, le_l, sc_e, live_ptr, 64, sm_count)
        _run(p_h_live, qh, cache, pt_h, lens_h, cu_h, oh_l, lh_l, sc_h, live_ptr, 64, 64, 256, 16)
    g_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=g_stream):
        _run(p_e_live, qe, cache, sel_e, lens_e, sink_e, oe_l, le_l, sc_e, live_ptr, 64, sm_count)
        _run(p_h_live, qh, cache, pt_h, lens_h, cu_h, oh_l, lh_l, sc_h, live_ptr, 64, 64, 256, 16)

    oe_l.zero_()
    oh_l.zero_()
    live_ptr.fill_(7)
    alloc_before = torch.cuda.memory_stats(dev).get("allocation.all.current", 0)
    num_allocs_before = torch.cuda.memory_stats(dev).get("allocation.all.allocated", 0)
    with kernel_resolution_guard("ernie_hy4_bms_graph_replay"):
        graph.replay()
    torch.cuda.synchronize()
    alloc_after = torch.cuda.memory_stats(dev).get("allocation.all.current", 0)
    num_allocs_after = torch.cuda.memory_stats(dev).get("allocation.all.allocated", 0)
    assert alloc_after == alloc_before and num_allocs_after == num_allocs_before, "CUDA graph replay allocated memory!"
    assert torch.equal(oe_l[0], oe_ref[0]) and torch.equal(oh_l[0], oh_ref[0])
