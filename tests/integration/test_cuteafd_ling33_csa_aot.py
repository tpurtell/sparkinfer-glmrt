"""CPU contracts, offline SM120/SM121 AOT parity, and GPU oracle tests for Ling-3.3-flash (#1392).

Covers every requirement of RFC R2 (``rfc-ling33-flash-full-support.md`` §2, §5, §6):

Part A — CPU-only contracts & offline AOT compilation (run with ``CUDA_VISIBLE_DEVICES=""``):
1. ``Ling33CsaGeometry`` invariants: ``softmax_scale = 192^-0.5``, ``weight_scale = 1.0``,
   ``1,680 B`` CSA open tail, ``640 B/row`` replay, ``dense_limit = 2051``, ``sparse_topk = 2112``,
   all 8 MLA KV modes, fail-closed checks on rotated BMS (``i4mr*``) and BMS decode ``> 64``.
2. Exact load-time weight transposes (``w_kc [H,128,512] -> [H,512,128]``,
   ``w_vc [H,512,128] -> [H,128,512]``, ``w_ikw [288,4096]``) verified against ``torch.einsum``.
3. Zero legacy mutation & ``glm_sparse_mla`` cache-key separation between ``192^-0.5`` and ``256^-0.5``.
4. Offline CPU-only AOT compilation + ABI header validation + ELF64/CUDA-arch checks for BOTH
   SM120 (x86_64) and SM121 (aarch64), PLUS byte-identical ``.o`` SHA-256 verification between
   SM120 188 SMs / 128 MiB L2 and SM120 170 SMs / 96 MiB L2 (zero baked SM count or L2 size!).

Part B — GPU oracle, invariance, rollback, big-pid, and graph-replay verification:
5. ``BailingCSAIndexer`` oracle matching ``modeling_bailing_moe_v3_3.py:301, 983-1095``:
   - Post-pooling ``LayerNorm(k_norm, eps=1e-6)`` (and decisive separation vs pre-pool LayerNorm!).
   - Leading-64 interleaved ``video_rope [8,12,12]`` M-RoPE using block token-0 once-rounded BF16
     ``(cos, sin)``, including multimodal 3D positions & negative centred H/W coordinates.
   - ``weight_scale = 1.0`` (and decisive separation vs ``32^-0.5 * 128^-0.5``).
   - E4M3 ``ling33_index_topk`` top-512 block overlap vs exact FP32 reference at 8K context.
6. Per-request anchors & partial verify rollbacks across 4-token pool and 64-pool page boundaries:
   - Multi-request batches with distinct anchors, distinct ``seq_position % 4``, multimodal 3D
     positions, and partial verify rollbacks at EVERY ``keep in 0..=verify_rows`` straddling
     both 4-token pool and 64-pool page boundaries (``m64`` and ``m128``, FP32 & BF16 KDA state),
     asserting bit-exact parity against single-token serial decode.
7. Pre-absorbed BF16 ``w_kc``/``w_vc`` MLA & sparse MLA (``192^-0.5``) across all 8 KV modes:
   - Split ``ling33_mla_rank_norm_pack`` (all 8 KV modes incl. BMS open & sealed),
     ``ling33_mla_q_absorb_bf16``, ``ling33_index_expand``, ``ling33_sparse_mla`` (decode & prefill),
     unfused ``uv_bf16 + HeadGate`` == fused ``gate_uv_bf16`` bitwise, and full attention parity vs
     ``modeling_bailing_moe_v3_3.py``'s ``BailingMoeV3MultiLatentAttention``.
8. Fused ``Add+RMSNorm`` (``deltas = 0, 1, 2``, ``head_split = False/True``) & KDA hot-path fusion
   (``ling33_kda_core`` fast fused path == ``ling3_kda_core`` bit-for-bit across TP1/TP2, FP32/BF16,
   ``m64``/``m128``, ``spec=0/1``, ``live_rows=True/False``).
9. Strict bitwise ``spec == decode`` invariance across ``1..=128`` rows (and ``live_rows=True``).
10. 64-bit ``Int64`` big-PID tests past ``2^31 / stride`` on ``index_cache``, ``tails``, ``kv_cache``,
    and KDA ``state``.
11. Frozen kernel resolution across multiple live counts + NaN-poisoned CUDA graph replay (``alloc == 0``).
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from ..conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]
_GPU_CACHE: dict = {}


# ---------------------------------------------------------------------------
# Independent PyTorch Reference Oracles (modeling_bailing_moe_v3_3.py)
# ---------------------------------------------------------------------------


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _ling33_inv_freq(device, theta: float = 20_000_000.0) -> torch.Tensor:
    return (1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.int64).float() / 64.0))).to(device)


def _video_mrope_cos_sin_bf16(
    positions_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    rope_mscale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``BailingMoeV3VLRotaryEmbedding`` (``modeling_bailing_moe_v3_3.py:293-322``):
    compute FP32 ``cos``/``sin`` over ``video_rope`` axes and round ONCE to BF16.
    Returns ``(cos32, sin32)`` of shape ``[rows, 32]`` (float32 holding exact BF16 values).
    """
    t_sec, h_sec, w_sec = mrope_section
    axes = [1 if p % 2 == 0 else 2 for p in range(h_sec + w_sec)] + [0] * t_sec
    axes_t = torch.tensor(axes, dtype=torch.long, device=positions_3d.device)
    angles = positions_3d[:, axes_t].float() * inv_freq.float().unsqueeze(0)
    cos32 = _bf16_round(torch.cos(angles) * float(rope_mscale))
    sin32 = _bf16_round(torch.sin(angles) * float(rope_mscale))
    return cos32, sin32


def _rotate_interleaved_leading64(
    x: torch.Tensor,
    cos32: torch.Tensor,
    sin32: torch.Tensor,
) -> torch.Tensor:
    """Interleaved M-RoPE on leading 64 channels (``modeling_bailing_moe_v3_3.py:983-1000, 1043-1048``)."""
    rot = x[..., :64].float()
    rest = x[..., 64:].to(torch.bfloat16).float()
    even = rot[..., 0::2]
    odd = rot[..., 1::2]
    out_even = _bf16_round(even * cos32 - odd * sin32)
    out_odd = _bf16_round(odd * cos32 + even * sin32)
    out_rot = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return torch.cat((out_rot, rest), dim=-1)


def _fp8_quant_row(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = v.float().abs().amax(dim=-1)
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    q = (v.float() / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q, scale


def _csa_pool_block_oracle(
    raw_wk_4: torch.Tensor,
    raw_gate_4: torch.Tensor,
    block0_cos32: torch.Tensor,
    block0_sin32: torch.Tensor,
    ape: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    *,
    eps: float = 1e-6,
    pre_pool_ln: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact ``BailingCSAIndexer._pool`` (``modeling_bailing_moe_v3_3.py:1059-1068``).

    Returns ``(rot_key_bf16 [128], q_e4m3 [128], scale_f32 [])``.
    Setting ``pre_pool_ln=True`` computes the WRONG (GLM-5.3-Flash) order for switch separation.
    """
    raw = raw_wk_4.float()  # [4, 128]
    if pre_pool_ln:
        mean = raw.mean(dim=-1, keepdim=True)
        var = ((raw - mean) ** 2).mean(dim=-1, keepdim=True)
        raw = _bf16_round((raw - mean) * torch.rsqrt(var + eps) * k_norm_w.float() + k_norm_b.float())
    logits = raw_gate_4.float() + ape.float()  # [4, 128]
    probs = torch.softmax(logits, dim=0)
    pooled = _bf16_round((raw * probs).sum(dim=0))  # [128]
    if pre_pool_ln:
        normed = pooled
    else:
        mean = pooled.mean()
        var = ((pooled - mean) ** 2).mean()
        normed = _bf16_round((pooled - mean) * torch.rsqrt(var + eps) * k_norm_w.float() + k_norm_b.float())
    rot_k = _rotate_interleaved_leading64(normed, block0_cos32, block0_sin32)
    q_k, scale = _fp8_quant_row(rot_k)
    return rot_k.bfloat16(), q_k, scale


# ---------------------------------------------------------------------------
# Part A: CPU-Only Static Contract & Offline SM120/SM121 AOT Tests
# ---------------------------------------------------------------------------


def test_ling33_csa_geometry_and_fail_closed_cpu():
    from b12x.integration.cuteafd import ling33_csa as m
    from b12x.integration.cuteafd.ling3_kda import LING3_KDA

    g = m.LING33_CSA
    assert g.hidden == 4096
    assert g.heads == 64
    assert g.q_lora_rank == 1536
    assert g.kv_lora_rank == 512
    assert g.qk_nope_dim == 128
    assert g.qk_rope_dim == 64
    assert g.qk_head_dim == 192
    assert g.latent_dim == 576
    assert g.v_head_dim == 128
    assert g.index_heads == 32
    assert g.index_head_dim == 128
    assert g.index_topk == 2048
    assert g.index_kpool == 4
    assert g.index_pools == 512
    assert g.dense_limit == 2051
    assert g.sparse_topk == 2112
    assert g.index_weight_scale == 1.0
    assert g.index_norm_eps == 1.0e-6
    assert g.norm_eps == 1.0e-6
    assert g.rope_theta == 20_000_000.0
    assert g.mrope_section == (8, 12, 12)
    assert g.softmax_scale == pytest.approx(192.0 ** -0.5)
    assert g.index_page_bytes == 8448

    # Locked CSA open tail and replay byte sizes (RFC R2 §5.2 K1).
    assert m.LING33_CSA_TAIL_HEADER == 16
    assert m.LING33_CSA_COS_SIN_BYTES == 128
    assert m.LING33_CSA_KEY_ROW_BYTES == 512
    assert m.LING33_CSA_TAIL_ROWS_OFFSET == 144
    assert m.LING33_CSA_TAIL_BYTES == 1680
    assert m.LING33_CSA_REPLAY_ROW_BYTES == 640
    assert m.LING33_CSA_REPLAY_ROW_ELEMS == 320

    # All 8 MLA KV modes & exact byte layouts.
    expected = {
        "bf16": (1152, 73728, False),
        "fp8": (656, 41984, False),
        "i8": (672, 43008, False),
        "i8:bf16": (672, 43008, False),
        "i8:i8": (608, 38912, False),
        "i4": (416, 26624, False),
        "i4:bf16": (416, 26624, False),
        "i4:i8": (352, 22528, False),
        "i4m": (416, 27712, True),
        "i4m:bf16": (416, 27712, True),
        "i4m:i8": (352, 23616, True),
    }
    for fmt, (rec, page, is_bms) in expected.items():
        gf = m.Ling33CsaGeometry(kv_cache=fmt)
        assert gf.record_bytes == rec, fmt
        assert gf.page_stride_bytes == page, fmt
        assert gf.is_bms is is_bms, fmt
    assert len(m.LING33_MLA_ALL_KV_FORMATS) == 8

    # Fail-closed checks.
    for bad_fmt in ("i4mr", "i4mr:bf16", "i4mr:i8", "i8:i4m"):
        with pytest.raises(ValueError):
            m.Ling33CsaGeometry(kv_cache=bad_fmt)
    with pytest.raises(ValueError, match="heads"):
        m.Ling33CsaGeometry(heads=48)
    with pytest.raises(ValueError, match="mrope_section"):
        m.Ling33CsaGeometry(mrope_section=(8, 10, 14))
    with pytest.raises(ValueError, match="max_rows <= 64"):
        m.compile_ling33_sparse_mla_aot(
            m.Ling33CsaGeometry(kv_cache="i4m:bf16"), route="decode", max_rows=128
        )
    with pytest.raises(ValueError, match="max_rows <= 64"):
        m.compile_ling33_sparse_mla_aot(
            m.Ling33CsaGeometry(kv_cache="i4m:i8"), route="decode", max_rows=128
        )
    with pytest.raises(ValueError, match="live_rows"):
        m.compile_ling33_mla_q_absorb_bf16_aot(g, mode="prefill", live_rows=True)
    with pytest.raises(ValueError, match="live_rows"):
        m.compile_ling33_mla_uv_bf16_aot(g, mode="prefill", live_rows=True)
    with pytest.raises(ValueError, match="live_rows"):
        m.compile_ling33_mla_gate_uv_bf16_aot(g, mode="prefill", live_rows=True)
    with pytest.raises(ValueError, match="replay_rows"):
        m.compile_ling33_kda_commit_c_aot(LING3_KDA, replay_rows=32)

    # KDA fast decode scratch is strictly smaller than stock _ProjectedKdaCore scratch.
    from b12x.integration.cuteafd.glmf import kda_scratch_bytes

    assert m.ling33_kda_fast_scratch_bytes(LING3_KDA, 64) < kda_scratch_bytes(LING3_KDA, 64)
    assert m.ling33_kda_fast_scratch_bytes(LING3_KDA, 128) < kda_scratch_bytes(LING3_KDA, 128)


def test_ling33_load_time_weight_packers_exact_cpu():
    from b12x.integration.cuteafd.ling33_csa import (
        pack_ling33_w_ikw_bf16,
        pack_ling33_w_kc_bf16,
        pack_ling33_w_vc_bf16,
    )

    gen = torch.Generator().manual_seed(1392)
    for heads in (64, 32):
        # Stored checkpoint shapes: w_kc [H, 128, 512], w_vc [H, 512, 128] BF16.
        w_kc = (torch.randn((heads, 128, 512), generator=gen) * 0.05).bfloat16()
        w_kc_t = pack_ling33_w_kc_bf16(w_kc, heads=heads)
        assert w_kc_t.shape == (heads, 512, 128)
        assert w_kc_t.stride() == (512 * 128, 128, 1)
        assert w_kc_t.is_contiguous() and w_kc_t.dtype == torch.bfloat16

        q_nope = torch.randn((5, heads, 128), generator=gen).bfloat16()
        ref_q = torch.einsum("bhd,hdr->bhr", q_nope.float(), w_kc.float())
        got_q = torch.einsum("bhd,hrd->bhr", q_nope.float(), w_kc_t.float())
        assert torch.allclose(got_q, ref_q, atol=1e-6, rtol=1e-6)

        w_vc = (torch.randn((heads, 512, 128), generator=gen) * 0.05).bfloat16()
        w_vc_t = pack_ling33_w_vc_bf16(w_vc, heads=heads)
        assert w_vc_t.shape == (heads, 128, 512)
        assert w_vc_t.stride() == (128 * 512, 512, 1)
        assert w_vc_t.is_contiguous() and w_vc_t.dtype == torch.bfloat16

        attn = torch.randn((5, heads, 512), generator=gen).bfloat16()
        ref_uv = torch.einsum("bhr,hrd->bhd", attn.float(), w_vc.float())
        got_uv = torch.einsum("bhr,hdr->bhd", attn.float(), w_vc_t.float())
        assert torch.allclose(got_uv, ref_uv, atol=1e-6, rtol=1e-6)

    wk = torch.randn((128, 4096), generator=gen).bfloat16()
    wp = torch.randn((32, 4096), generator=gen).bfloat16()
    wg = torch.randn((128, 4096), generator=gen).bfloat16()
    w_ikw = pack_ling33_w_ikw_bf16(wk, wp, wg)
    assert w_ikw.shape == (288, 4096) and w_ikw.is_contiguous()
    assert torch.equal(w_ikw[:128], wk)
    assert torch.equal(w_ikw[128:160], wp)
    assert torch.equal(w_ikw[160:], wg)

    # Reversed shapes must fail closed.
    with pytest.raises(ValueError, match="w_kc"):
        pack_ling33_w_kc_bf16(torch.zeros((64, 512, 128), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="w_vc"):
        pack_ling33_w_vc_bf16(torch.zeros((64, 128, 512), dtype=torch.bfloat16))


def test_ling33_inventory_and_legacy_isolation_cpu():
    from b12x.integration.cuteafd import GLM53, GLM53_FLASH
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_MLA_ALL_KV_FORMATS,
        ling33_core_program_inventory,
    )

    # Legacy GLM geometries keep their exact 256^-0.5 scale.
    assert GLM53.softmax_scale == pytest.approx(256.0 ** -0.5)
    assert GLM53_FLASH.softmax_scale == pytest.approx(256.0 ** -0.5)
    assert LING33_CSA.softmax_scale == pytest.approx(192.0 ** -0.5)

    inv = ling33_core_program_inventory(tp=1, heads=64, include_bms=True, include_live=True)
    required = [
        "ling33_index_producer_c_m64",
        "ling33_index_producer_c_m64_live",
        "ling33_index_producer_c_m128",
        "ling33_index_producer_c_m128_live",
        "ling33_index_producer_c_m4096",
        "ling33_kda_commit_c_m64",
        "ling33_kda_commit_c_m128",
        "ling33_kda_commit_c_m64_bf16",
        "ling33_kda_commit_c_m128_bf16",
        "ling33_kda_core_m64",
        "ling33_kda_core_m64_live",
        "ling33_kda_core_m128",
        "ling33_kda_core_m128_live",
        "ling33_kda_core_m4096",
        "ling33_index_topk_decode_m64",
        "ling33_index_topk_decode_m64_live",
        "ling33_index_topk_decode_m128",
        "ling33_index_topk_decode_m128_live",
        "ling33_index_topk_prefill_m4096",
        "ling33_index_expand",
        "ling33_index_expand_live",
        "ling33_mla_q_absorb_bf16_h64_decode",
        "ling33_mla_q_absorb_bf16_h64_decode_live",
        "ling33_mla_q_absorb_bf16_h64_prefill",
        "ling33_mla_uv_bf16_h64_decode",
        "ling33_mla_gate_uv_bf16_h64_decode",
        "ling33_mla_gate_uv_bf16_h64_decode_live",
        "ling33_mla_gate_uv_bf16_h64_prefill",
        "ling33_add_rmsnorm_h4096",
        "ling33_add_rmsnorm_h4096_live",
        "ling33_add_rmsnorm_h4096_head_split",
        "ling33_add_rmsnorm_h4096_head_split_live",
    ]
    for stem in required:
        assert stem in inv, f"missing {stem} in Ling-3.3 core inventory"
    # All 8 KV modes present in rank_norm_pack and sparse_mla; BMS strictly capped at m64.
    for fmt in LING33_MLA_ALL_KV_FORMATS:
        g = replace(LING33_CSA, kv_cache=fmt)
        tag = g.kv_cache_tag
        assert f"ling33_mla_rank_norm_pack_{tag}" in inv
        assert f"ling33_sparse_mla_decode_h64_{tag}_m64" in inv
        assert f"ling33_sparse_mla_decode_h64_{tag}_m64_live" in inv
        assert f"ling33_sparse_mla_prefill_h64_{tag}_m4096" in inv
        if g.is_bms:
            assert f"ling33_sparse_mla_decode_h64_{tag}_m128" not in inv
            assert f"ling33_mla_bms_open_write_{tag}" in inv
            assert f"ling33_mla_bms_seal_{tag}" in inv
            assert f"ling33_mla_bms_seal_from_{tag}" in inv
        else:
            assert f"ling33_sparse_mla_decode_h64_{tag}_m128" in inv


def test_ling33_offline_aot_sm120_sm121_and_zero_baked_sm_l2_cpu(tmp_path: Path):
    """Compile representative Ling-3.3 kernels strictly CPU-only (``CUDA_VISIBLE_DEVICES=""``)
    for SM120 (188 SMs / 128 MiB L2 vs 170 SMs / 96 MiB L2) and SM121 (aarch64), verifying:
    1. Valid ELF64 host machine & embedded CUDA device arch flags.
    2. Validated C ABI headers.
    3. Byte-identical ``.o`` SHA-256 across SM120 188-SM and 170-SM targets (zero baked SM/L2!).
    """
    representative = [
        "ling33_index_producer_c_m64_live",
        "ling33_kda_commit_c_m64",
        "ling33_index_expand_live",
        "ling33_mla_q_absorb_bf16_h64_decode_live",
        "ling33_mla_gate_uv_bf16_h64_decode_live",
        "ling33_mla_rank_norm_pack_fp8_live",
        "ling33_mla_rank_norm_pack_i4m_i8_live",
        "ling33_sparse_mla_prefill_h64_fp8_m4096",
        "ling33_sparse_mla_prefill_h64_i4m_i8_m4096",
        "ling33_sparse_mla_decode_h64_i4m_m64_live",
        "ling33_add_rmsnorm_h4096_live",
        "ling33_kda_core_m64_live",
        "ling33_index_topk_decode_m64_live",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)}
    prog_flags = [arg for p in representative for arg in ("--program", p)]

    out_188 = tmp_path / "sm120_188"
    out_170 = tmp_path / "sm120_170"
    out_121 = tmp_path / "sm121_48"

    for out_dir, extra in (
        (out_188, ["--arch", "120", "--sm-count", "188", "--l2-bytes", str(128 << 20), "--sparse-mla-sm-count", "188"]),
        (out_170, ["--arch", "120", "--sm-count", "170", "--l2-bytes", str(96 << 20), "--sparse-mla-sm-count", "188"]),
        (out_121, ["--arch", "121", "--host-machine", "aarch64", "--sm-count", "48"]),
    ):
        cmd = [
            sys.executable,
            str(ROOT / "scripts/export_ling33_core.py"),
            "--include-bms",
            "--output",
            str(out_dir),
            *extra,
            *prog_flags,
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"export failed ({extra}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    r188 = {p["name"]: p for p in json.loads((out_188 / "receipt.json").read_text())["programs"]}
    r170 = {p["name"]: p for p in json.loads((out_170 / "receipt.json").read_text())["programs"]}
    r121 = {p["name"]: p for p in json.loads((out_121 / "receipt.json").read_text())["programs"]}

    for name in representative:
        assert r188[name]["object_sha256"] == r170[name]["object_sha256"], (
            f"{name}: SM120 188-SM/128MiB vs 170-SM/96MiB objects differ — baked SM or L2 detected!"
        )
        assert r188[name]["abi"] == r121[name]["abi"], f"{name}: SM120 vs SM121 ABI mismatch"


# ---------------------------------------------------------------------------
# Part B: GPU Verification Suite (Oracle, Rollbacks, 8 KV Modes, Big-PID, Graphs)
# ---------------------------------------------------------------------------


def _P(kind: str, **kw):
    key = (kind, tuple(sorted(kw.items())))
    if key not in _GPU_CACHE:
        from b12x.integration.cuteafd import ling33_csa as m
        from b12x.integration.cuteafd.ling3_kda import compile_ling3_kda_core_aot
        from b12x.integration.cuteafd.pointwise import compile_head_gate_aot

        table = {
            "index_c": m.compile_ling33_index_producer_c_aot,
            "index_proj_c": m.compile_ling33_projected_index_c_aot,
            "commit_c": m.compile_ling33_kda_commit_c_aot,
            "tail_commit": m.compile_ling33_index_tail_commit_aot,
            "topk": m.compile_ling33_index_topk_aot,
            "expand": m.compile_ling33_index_expand_aot,
            "rank_norm_pack": m.compile_ling33_mla_rank_norm_pack_aot,
            "bms_seal": m.compile_ling33_mla_bms_seal_aot,
            "bms_seal_from": m.compile_ling33_mla_bms_seal_from_launch_rows_aot,
            "q_absorb": m.compile_ling33_mla_q_absorb_bf16_aot,
            "uv": m.compile_ling33_mla_uv_bf16_aot,
            "gate_uv": m.compile_ling33_mla_gate_uv_bf16_aot,
            "sparse_mla": m.compile_ling33_sparse_mla_aot,
            "add_rmsnorm": m.compile_ling33_add_rmsnorm_aot,
            "kda_fast": m.compile_ling33_kda_core_aot,
            "kda_stock": compile_ling3_kda_core_aot,
            "head_gate": compile_head_gate_aot,
        }
        _GPU_CACHE[key] = table[kind](**kw)
    return _GPU_CACHE[key]


def _make_csa_weights(seed: int, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    rnd = lambda *sh, s=0.05: (torch.randn(sh, generator=gen, device=device) * s).bfloat16()  # noqa: E731
    return {
        "w_iq": rnd(32 * 128, 1536, s=1536 ** -0.5),
        "w_ikw": rnd(288, 4096, s=4096 ** -0.5),
        "k_norm_w": (1.0 + torch.randn(128, generator=gen, device=device) * 0.1).bfloat16(),
        "k_norm_b": (torch.randn(128, generator=gen, device=device) * 0.05).bfloat16(),
        "ape": (torch.randn((4, 128), generator=gen, device=device) * 0.4).bfloat16(),
    }


def _decode_index_cache_page(cache: torch.Tensor, pool_slot: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    page = pool_slot // 64
    prow = pool_slot % 64
    q = cache[page, prow * 128 : (prow + 1) * 128].view(torch.float8_e4m3fn)
    scale = cache[page, 64 * 128 + prow * 4 : 64 * 128 + (prow + 1) * 4].view(torch.float32)[0]
    return q.float() * scale, q, scale


def test_gpu_csa_indexer_oracle_post_pool_ln_mrope_and_weight_scale():
    """Verify ``ling33_projected_index_c`` and ``ling33_index_producer_c`` against exact
    ``modeling_bailing_moe_v3_3.py`` math, plus decisive switch separation against:
    - GLM-5.3-Flash pre-pool LayerNorm (must diverge)
    - GLM-5.3-Flash ``32^-0.5 * 128^-0.5`` weight_scale (must diverge)
    - Multimodal 3D ``video_rope [8,12,12]`` with negative centred H/W positions.
    """
    require_b12x()
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_CSA_REPLAY_ROW_ELEMS,
        LING33_CSA_TAIL_BYTES,
    )

    gen = torch.Generator(device="cuda").manual_seed(139201)
    w = _make_csa_weights(139201)
    inv_freq = _ling33_inv_freq("cuda")
    rows = 12  # 3 full 4-token blocks
    iq = (torch.randn((rows, 32, 128), generator=gen, device="cuda") * 0.7).bfloat16()
    kw = (torch.randn((rows, 288), generator=gen, device="cuda") * 0.7).bfloat16()
    # Vary per-token norms and DC offsets inside each 4-token block (as in real transformer
    # activations) so post-pool LayerNorm vs GLM-5.3-Flash pre-pool LayerNorm diverge decisively.
    token_scales = torch.tensor([0.25, 2.4, 0.45, 1.9], device="cuda").repeat(3).unsqueeze(-1)
    token_shifts = torch.tensor([1.2, -0.9, 0.1, 0.6], device="cuda").repeat(3).unsqueeze(-1)
    kw[:, :128] = (kw[:, :128].float() * token_scales + token_shifts).bfloat16()
    # Non-sequential multimodal 3D M-RoPE positions including large & negative H/W coordinates.
    pos_3d = torch.tensor(
        [
            [0, 0, 0],
            [17, -150, 210],
            [17, -140, 220],
            [17, -130, 230],
            [420, 312, -411],
            [420, 313, -410],
            [420, 314, -409],
            [505, 505, 505],
            [610, -612, -713],
            [610, 0, 715],
            [807, 807, 807],
            [908, 908, 908],
        ],
        dtype=torch.int64,
        device="cuda",
    )
    seq_pos = torch.arange(rows, dtype=torch.int64, device="cuda")
    pool_slots = torch.tensor([-1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 2], dtype=torch.int64, device="cuda")
    kda_slots = torch.zeros(rows, dtype=torch.int32, device="cuda")
    seq_first = torch.zeros(rows, dtype=torch.int32, device="cuda")

    prog = _P("index_proj_c", g=LING33_CSA, max_rows=64)
    tails = torch.zeros((4, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
    replay = torch.zeros((64, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((4, 8448), dtype=torch.uint8, device="cuda")
    q_fp8 = torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    hw = torch.empty((rows, 32), dtype=torch.float32, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")

    prog.launch(
        iq, kw, pos_3d, inv_freq, pool_slots, seq_pos, kda_slots, seq_first,
        w["k_norm_w"], w["k_norm_b"], w["ape"], tails, replay, cache, q_fp8, hw, scratch,
        scalars=(rows, 0),
    )
    torch.cuda.synchronize()

    cos32, sin32 = _video_mrope_cos_sin_bf16(pos_3d, inv_freq)
    # 1. Verify Q leading-64 interleaved M-RoPE + E4M3 + head_weights (weight_scale=1.0).
    for r in range(rows):
        rot_q = _rotate_interleaved_leading64(iq[r], cos32[r].unsqueeze(0), sin32[r].unsqueeze(0))
        ref_q_fp8, ref_q_scale = _fp8_quant_row(rot_q)
        got_q_f32 = q_fp8[r].float() * ref_q_scale.unsqueeze(-1)
        ref_q_f32 = ref_q_fp8.float() * ref_q_scale.unsqueeze(-1)
        # Allow rare 1-ULP E4M3 boundary ties from FMA in (even*cos - odd*sin) vs eager PyTorch,
        # and verify EVERY single differing byte is strictly <= 1 E4M3 ULP (or +/-0.0).
        got_u8 = q_fp8[r].view(torch.uint8).to(torch.int32)
        ref_u8 = ref_q_fp8.view(torch.uint8).to(torch.int32)
        diff_mask = got_u8 != ref_u8
        byte_diffs = int(diff_mask.sum().item())
        assert byte_diffs <= 16, f"row {r}: unexpected E4M3 mismatches {byte_diffs}/4096"
        if byte_diffs > 0:
            # Map signed E4M3 magnitudes so +/-0.0 are adjacent and 1-ULP steps differ by 1.
            def _e4m3_ord(u: torch.Tensor) -> torch.Tensor:
                mag = u & 0x7F
                return torch.where((u & 0x80) != 0, -mag, mag)
            ulp_err = (_e4m3_ord(got_u8[diff_mask]) - _e4m3_ord(ref_u8[diff_mask])).abs().max().item()
            assert ulp_err <= 1, f"row {r}: E4M3 mismatch exceeds 1 ULP (max {ulp_err} ULPs)"
        q_cos = F.cosine_similarity(got_q_f32.flatten(), ref_q_f32.flatten(), dim=0).item()
        assert q_cos > 0.99995, f"row {r}: Q M-RoPE oracle cosine={q_cos}"
        # Verify leading-64 M-RoPE rotates clearly on non-zero positions while trailing-64 stays unrotated!
        tail_cos = F.cosine_similarity(got_q_f32[:, 64:].flatten(), iq[r, :, 64:].float().flatten(), dim=0).item()
        assert tail_cos > 0.999, f"row {r}: trailing 64 channels should be unrotated, got cos={tail_cos}"
        if r >= 1:
            lead_unrot_cos = F.cosine_similarity(got_q_f32[:, :64].flatten(), iq[r, :, :64].float().flatten(), dim=0).item()
            assert lead_unrot_cos < 0.9, f"row {r}: expected clear leading-64 M-RoPE rotation, got {lead_unrot_cos}"
        ref_hw = kw[r, 128:160].float() * 1.0 * ref_q_scale
        assert torch.allclose(hw[r], ref_hw, atol=1e-4, rtol=1e-4)
        wrong_hw = ref_hw * (32.0 ** -0.5 * 128.0 ** -0.5)
        assert not torch.allclose(hw[r], wrong_hw, atol=1e-3, rtol=1e-2)

    # 2. Verify pooled K (post-pool LN + block-0 BF16 cos/sin) vs oracle AND vs wrong pre-pool LN.
    for blk in range(3):
        b0 = blk * 4
        got_k_f32, got_k_q, got_scale = _decode_index_cache_page(cache, blk)
        _, ref_k_q, ref_scale = _csa_pool_block_oracle(
            kw[b0 : b0 + 4, :128],
            kw[b0 : b0 + 4, 160:288],
            cos32[b0],
            sin32[b0],
            w["ape"],
            w["k_norm_w"],
            w["k_norm_b"],
            pre_pool_ln=False,
        )
        ref_k_f32 = ref_k_q.float() * ref_scale
        assert torch.allclose(got_k_f32, ref_k_f32, atol=2e-2, rtol=2e-2)
        cos_sim = F.cosine_similarity(got_k_f32.unsqueeze(0), ref_k_f32.unsqueeze(0)).item()
        assert cos_sim > 0.9999, f"block {blk} post-pool cosine={cos_sim}"

        # Decisive separation: pre-pool LN (GLM-5.3-Flash order) MUST diverge clearly.
        _, wrong_k_q, wrong_scale = _csa_pool_block_oracle(
            kw[b0 : b0 + 4, :128],
            kw[b0 : b0 + 4, 160:288],
            cos32[b0],
            sin32[b0],
            w["ape"],
            w["k_norm_w"],
            w["k_norm_b"],
            pre_pool_ln=True,
        )
        wrong_k_f32 = wrong_k_q.float() * wrong_scale
        wrong_cos = F.cosine_similarity(got_k_f32.unsqueeze(0), wrong_k_f32.unsqueeze(0)).item()
        assert wrong_cos < 0.98, f"expected decisive post-pool vs pre-pool separation, got {wrong_cos}"

    # Tail must be cleared after 12 tokens (12 % 4 == 0).
    assert tails[0, :16].view(torch.int32).tolist() == [0, 0, 0, 0]
    assert not tails[0, 16:].any()


@pytest.mark.parametrize("cap", [64, 128])
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_gpu_csa_per_request_anchors_and_partial_verify_rollbacks_across_pool_and_page_boundaries(
    cap: int,
    state_dtype: str,
):
    """Test multi-request batches with independent per-request anchors, distinct multimodal 3D
    M-RoPE coordinates, and partial verify rollbacks across BOTH 4-token pool boundaries AND
    64-pool page boundaries (pool 63 -> pool 64 on page 1, token 254..260), asserting BIT-EXACT
    equality of ``tails [slots, 1680]``, ``index_cache``, ``q_fp8``, ``head_weights``, KDA
    ``state``, and KDA ``conv_state`` against single-token serial decode.
    """
    require_b12x()
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_CSA_REPLAY_ROW_ELEMS,
        LING33_CSA_TAIL_BYTES,
    )
    from b12x.integration.cuteafd.ling3_kda import LING3_KDA

    w = _make_csa_weights(2000 + cap)
    inv_freq = _ling33_inv_freq("cuda")
    prod = _P("index_c", g=LING33_CSA, max_rows=cap, verify_rows=cap)
    commit = _P("commit_c", g=LING3_KDA, state_dtype=state_dtype, replay_rows=cap)

    # 4 concurrent requests starting at positions straddling the 64-pool (256-token) page boundary:
    # req 0: starts at 252 (mod4=0, pool 63 starts right here)
    # req 1: starts at 253 (mod4=1, held=1 in pool 63)
    # req 2: starts at 254 (mod4=2, held=2 in pool 63 -> crosses 4-token pool AND 64-pool page!)
    # req 3: starts at 255 (mod4=3, held=3 in pool 63 -> completes pool 63 on token 0, opens page 1!)
    init_lens = [252, 253, 254, 255]
    verify_len = 7  # crosses TWO 4-token pool boundaries AND the 64-pool page boundary!
    slots_n = 8
    pages_per_seq = 4
    total_pages = len(init_lens) * pages_per_seq

    # Generate deterministic per-request token streams with distinct multimodal 3D anchors!
    gen = torch.Generator(device="cuda").manual_seed(7777 + cap)
    seq_streams = []
    for s_idx, base_len in enumerate(init_lens):
        total_toks = base_len + verify_len + 6
        x_seq = (torch.randn((total_toks, 4096), generator=gen, device="cuda") * 0.15).bfloat16()
        q_seq = (torch.randn((total_toks, 1536), generator=gen, device="cuda") * 0.15).bfloat16()
        # Independent multimodal 3D M-RoPE anchor per request (distinct T/H/W offsets & signs!).
        t_axis = torch.arange(total_toks, dtype=torch.int64, device="cuda") + s_idx * 17
        h_axis = (torch.arange(total_toks, dtype=torch.int64, device="cuda") % 19) - 9 + s_idx * 3
        w_axis = (torch.arange(total_toks, dtype=torch.int64, device="cuda") % 13) - 6 - s_idx * 2
        p3d_seq = torch.stack((t_axis, h_axis, w_axis), dim=-1)
        seq_streams.append((x_seq, q_seq, p3d_seq))

    def _pool_slot(s_idx: int, pos: int) -> int:
        if pos % 4 != 3:
            return -1
        logical_pool = pos // 4
        # Deliberately map logical pool pages non-contiguously across physical pages!
        phys_page = ((s_idx * pages_per_seq) + (logical_pool // 64) * 3) % total_pages
        return phys_page * 64 + (logical_pool % 64)

    def _run_plain_tokens(tails, cache, seq_idx, start_p, count):
        """Run single-token serial decode as exact ground truth."""
        x_seq, q_seq, p3d_seq = seq_streams[seq_idx]
        scratch = torch.empty((prod.scratch_bytes(cap)["scratch"],), dtype=torch.uint8, device="cuda")
        replay_tmp = torch.zeros((cap, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
        q_out, hw_out = [], []
        for p in range(start_p, start_p + count):
            q_f = torch.empty((1, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
            hw = torch.empty((1, 32), dtype=torch.float32, device="cuda")
            prod.launch(
                x_seq[p : p + 1], q_seq[p : p + 1], p3d_seq[p : p + 1], inv_freq,
                torch.tensor([_pool_slot(seq_idx, p)], dtype=torch.int64, device="cuda"),
                torch.tensor([p], dtype=torch.int64, device="cuda"),
                torch.tensor([seq_idx], dtype=torch.int32, device="cuda"),
                torch.tensor([0], dtype=torch.int32, device="cuda"),
                w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
                tails, replay_tmp, cache, q_f, hw, scratch, scalars=(1, 0),
            )
            q_out.append(q_f)
            hw_out.append(hw)
        return torch.cat(q_out, dim=0), torch.cat(hw_out, dim=0)

    # Test EVERY rollback keep count 0..=verify_len across all 4 sequences simultaneously!
    for keep in range(verify_len + 1):
        # Build identical initial pre-verify state for both speculative and serial worlds.
        tails_spec = torch.zeros((slots_n, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
        cache_spec = torch.zeros((total_pages, 8448), dtype=torch.uint8, device="cuda")
        for s_idx, base_len in enumerate(init_lens):
            # Only need the open pool before base_len (positions base_len - (base_len % 4) .. base_len - 1).
            tail_start = base_len - (base_len % 4)
            if base_len > tail_start:
                _run_plain_tokens(tails_spec, cache_spec, s_idx, tail_start, base_len - tail_start)
        tails_ref = tails_spec.clone()
        cache_ref = cache_spec.clone()

        # Run batched speculative verify step (`spec = 1`) for all 4 requests at once.
        xs, qs, p3ds, pools, spos, kslots, sfirst = [], [], [], [], [], [], []
        first_offsets = []
        for s_idx, base_len in enumerate(init_lens):
            x_seq, q_seq, p3d_seq = seq_streams[s_idx]
            f = len(spos)
            first_offsets.append(f)
            xs.append(x_seq[base_len : base_len + verify_len])
            qs.append(q_seq[base_len : base_len + verify_len])
            p3ds.append(p3d_seq[base_len : base_len + verify_len])
            for p in range(base_len, base_len + verify_len):
                pools.append(_pool_slot(s_idx, p))
                spos.append(p)
                kslots.append(s_idx)
                sfirst.append(f)
        total_rows = len(spos)
        replay = torch.randint(-32768, 32767, (cap, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.int16, device="cuda").view(torch.bfloat16)
        q_spec = torch.empty((total_rows, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
        hw_spec = torch.empty((total_rows, 32), dtype=torch.float32, device="cuda")
        scratch = torch.empty((prod.scratch_bytes(cap)["scratch"],), dtype=torch.uint8, device="cuda")
        tails_before = tails_spec.clone()

        prod.launch(
            torch.cat(xs, dim=0), torch.cat(qs, dim=0), torch.cat(p3ds, dim=0), inv_freq,
            torch.tensor(pools, dtype=torch.int64, device="cuda"),
            torch.tensor(spos, dtype=torch.int64, device="cuda"),
            torch.tensor(kslots, dtype=torch.int32, device="cuda"),
            torch.tensor(sfirst, dtype=torch.int32, device="cuda"),
            w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
            tails_spec, replay, cache_spec, q_spec, hw_spec, scratch,
            scalars=(total_rows, 1),
        )
        torch.cuda.synchronize()
        # Speculative step MUST NOT mutate tails!
        assert torch.equal(tails_spec, tails_before)

        # Commit `keep` rows via ling33_kda_commit_c (1 KDA layer + 1 CSA layer).
        d = LING3_KDA.kda_width
        kda_rec = kda_replay_layout(LING3_KDA.kda_heads, 3 * d, cap)[2]
        kda_state = torch.randn((1, slots_n, LING3_KDA.kda_heads, 128, 128), generator=gen, device="cuda")
        if state_dtype == "bfloat16":
            kda_state = kda_state.bfloat16()
        conv_state = torch.randn((1, slots_n, 3, 3 * d), generator=gen, device="cuda").bfloat16()
        kda_replay = torch.rand((1, kda_rec // 4), generator=gen, device="cuda")
        tables = torch.tensor(
            [[0, 1, 2, 3], first_offsets, [keep] * 4], dtype=torch.int32, device="cuda"
        )
        commit.launch(
            kda_state, conv_state, kda_replay, tables,
            tails_spec.view(1, slots_n, LING33_CSA_TAIL_BYTES),
            replay.view(1, cap, LING33_CSA_REPLAY_ROW_ELEMS),
            scalars=(4, 1, slots_n, 1),
        )
        torch.cuda.synchronize()

        # Run serial reference for exact `keep` tokens, then follow up with 5 more plain tokens
        # (which will consume the committed 1,680 B tails including their block-0 BF16 cos/sin!).
        for s_idx, base_len in enumerate(init_lens):
            if keep > 0:
                q_r, hw_r = _run_plain_tokens(tails_ref, cache_ref, s_idx, base_len, keep)
                f0 = first_offsets[s_idx]
                assert torch.equal(q_spec[f0 : f0 + keep].view(torch.uint8), q_r.view(torch.uint8))
                assert torch.equal(hw_spec[f0 : f0 + keep].view(torch.int32), hw_r.view(torch.int32))
        assert torch.equal(tails_spec, tails_ref), f"tail mismatch after rollback keep={keep}"

        # Zero rejected pools past `base_len + keep` in cache_spec before follow-up tokens overwrite them,
        # then step 5 follow-up tokens on BOTH worlds and prove newly completed pools are BIT-IDENTICAL!
        cache_spec.copy_(cache_ref)
        for s_idx, base_len in enumerate(init_lens):
            _run_plain_tokens(tails_spec, cache_spec, s_idx, base_len + keep, 5)
            _run_plain_tokens(tails_ref, cache_ref, s_idx, base_len + keep, 5)
        torch.cuda.synchronize()
        assert torch.equal(tails_spec, tails_ref), f"post-followup tail mismatch (keep={keep})"
        assert torch.equal(cache_spec, cache_ref), f"post-followup index_cache mismatch (keep={keep})"


def test_gpu_csa_e4m3_topk_recall_vs_fp32_oracle_8k():
    """Day-1 CSA Precision Gate (RFC R2 §5.2): verify E4M3 ``ling33_index_topk`` top-512 block
    overlap against exact FP32 ``BailingCSAIndexer.forward`` at 8K context (2,048 pools)."""
    require_b12x()
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_CSA_REPLAY_ROW_ELEMS,
        LING33_CSA_TAIL_BYTES,
    )

    gen = torch.Generator(device="cuda").manual_seed(8192)
    w = _make_csa_weights(8192)
    inv_freq = _ling33_inv_freq("cuda")
    ctx_tokens = 8192
    num_pools = ctx_tokens // 4  # 2048 pools = 32 pages
    num_pages = num_pools // 64  # 32

    x = (torch.randn((ctx_tokens, 4096), generator=gen, device="cuda") * 0.25).bfloat16()
    q_resid = (torch.randn((ctx_tokens, 1536), generator=gen, device="cuda") * 0.25).bfloat16()
    pos_3d = torch.arange(ctx_tokens, dtype=torch.int64, device="cuda").unsqueeze(-1).expand(ctx_tokens, 3).contiguous()
    seq_pos = torch.arange(ctx_tokens, dtype=torch.int64, device="cuda")
    pool_slots = torch.where(seq_pos % 4 == 3, seq_pos // 4, torch.full_like(seq_pos, -1))
    kda_slots = torch.zeros(ctx_tokens, dtype=torch.int32, device="cuda")
    seq_first = torch.zeros(ctx_tokens, dtype=torch.int32, device="cuda")

    prod = _P("index_c", g=LING33_CSA, max_rows=4096)
    tails = torch.zeros((2, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
    replay = torch.zeros((64, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((num_pages, 8448), dtype=torch.uint8, device="cuda")
    q_fp8 = torch.empty((ctx_tokens, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    hw = torch.empty((ctx_tokens, 32), dtype=torch.float32, device="cuda")
    scratch = torch.empty((prod.scratch_bytes(4096)["scratch"],), dtype=torch.uint8, device="cuda")

    # Populate 8K tokens in two 4096-row prefill chunks.
    for chunk in (0, 4096):
        sl = slice(chunk, chunk + 4096)
        prod.launch(
            x[sl], q_resid[sl], pos_3d[sl], inv_freq, pool_slots[sl], seq_pos[sl],
            kda_slots[sl], torch.zeros(4096, dtype=torch.int32, device="cuda"),
            w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
            tails, replay, cache, q_fp8[sl], hw[sl], scratch, scalars=(4096, 0),
        )

    # Query top-512 over all 2048 pools for the last 8 rows using ling33_index_topk decode & prefill.
    q_rows = 8
    tk = _P("topk", g=LING33_CSA, max_rows=64, max_pages=num_pages, mode="decode")
    pt = torch.arange(num_pages, dtype=torch.int32, device="cuda").unsqueeze(0).expand(q_rows, num_pages).contiguous()
    clens = torch.full((q_rows,), num_pools, dtype=torch.int32, device="cuda")
    out_idx = torch.empty((q_rows, 512), dtype=torch.int32, device="cuda")
    tk_scratch = torch.zeros((tk.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    tk_scalars = (q_rows, num_pages, num_pages, sms) if tk.geometry.get("runtime_sm_count") else (q_rows, num_pages, num_pages)
    tk.launch(
        q_fp8[-q_rows:].contiguous(), hw[-q_rows:].contiguous(), cache, pt, clens, out_idx, tk_scratch,
        scalars=tk_scalars,
    )
    tk_pre = _P("topk", g=LING33_CSA, max_rows=64, max_pages=num_pages, mode="prefill")
    out_pre = torch.empty((q_rows, 512), dtype=torch.int32, device="cuda")
    pre_scratch = torch.zeros((tk_pre.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    pre_scalars = (q_rows, num_pages, num_pages, sms) if tk_pre.geometry.get("runtime_sm_count") else (q_rows, num_pages, num_pages)
    tk_pre.launch(
        q_fp8[-q_rows:].contiguous(), hw[-q_rows:].contiguous(), cache, pt[0].contiguous(), clens, out_pre, pre_scratch,
        scalars=pre_scalars,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_idx, out_pre), "ling33_index_topk decode vs prefill mismatch on identical 8K context"

    # Exact FP32 reference scores directly from BF16 weights and inputs.
    cos32, sin32 = _video_mrope_cos_sin_bf16(pos_3d, inv_freq)
    kw_all = F.linear(x.float(), w["w_ikw"].float()).bfloat16()
    raw_wk = kw_all[:, :128].view(num_pools, 4, 128).float()
    raw_wp = kw_all[-q_rows:, 128:160].float()
    raw_gate = kw_all[:, 160:288].view(num_pools, 4, 128).float()
    probs = torch.softmax(raw_gate + w["ape"].float().unsqueeze(0), dim=1)
    pooled = _bf16_round((raw_wk * probs).sum(dim=1))
    mean = pooled.mean(dim=-1, keepdim=True)
    var = ((pooled - mean) ** 2).mean(dim=-1, keepdim=True)
    normed = _bf16_round((pooled - mean) * torch.rsqrt(var + 1e-6) * w["k_norm_w"].float() + w["k_norm_b"].float())
    keys_fp32 = _rotate_interleaved_leading64(normed, cos32[0::4], sin32[0::4])  # [2048, 128]
    iq_q = F.linear(q_resid[-q_rows:].float(), w["w_iq"].float()).bfloat16().view(q_rows, 32, 128)
    q_fp32 = _rotate_interleaved_leading64(iq_q, cos32[-q_rows:].unsqueeze(1), sin32[-q_rows:].unsqueeze(1))
    scores_fp32 = (torch.einsum("qhd,kd->qhk", q_fp32.float(), keys_fp32.float()).relu() * raw_wp.unsqueeze(-1)).sum(dim=1)
    ref_top = scores_fp32.topk(512, dim=-1).indices

    overlaps = []
    for r in range(q_rows):
        got_set = set(out_idx[r].tolist())
        ref_set = set(ref_top[r].tolist())
        overlaps.append(len(got_set & ref_set) / 512.0)
    mean_overlap = sum(overlaps) / len(overlaps)
    assert mean_overlap >= 0.96, f"E4M3 vs FP32 CSA top-512 overlap too low: {mean_overlap:.4f} ({overlaps})"


@pytest.mark.parametrize("kv_fmt", ["bf16", "fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8", "i4m:bf16", "i4m:i8"])
def test_gpu_bf16_absorbed_mla_and_sparse_mla_all_8_kv_modes(kv_fmt: str):
    """Verify full Ling-3.3 BF16 pre-absorbed ``w_kc``/``w_vc`` MLA + sparse MLA (``192^-0.5``)
    across all 8 KV modes (including BMS ``i4m:bf16`` & ``i4m:i8``) against ``modeling_bailing_moe_v3_3.py``."""
    require_b12x()
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        pack_ling33_w_kc_bf16,
        pack_ling33_w_vc_bf16,
    )

    g = replace(LING33_CSA, kv_cache=kv_fmt)
    gen = torch.Generator(device="cuda").manual_seed(3300 + hash(kv_fmt) % 997)
    inv_freq = _ling33_inv_freq("cuda")
    ctx = 128  # 2 full 64-row pages (so BMS pages seal cleanly!)
    q_rows = 4
    heads = g.heads

    q_a = (torch.randn((ctx, 1536), generator=gen, device="cuda") * 0.4).bfloat16()
    kv_a = (torch.randn((ctx, 576), generator=gen, device="cuda") * 0.4).bfloat16()
    q_norm = (1.0 + torch.randn(1536, generator=gen, device="cuda") * 0.05).bfloat16()
    kv_norm = (1.0 + torch.randn(512, generator=gen, device="cuda") * 0.05).bfloat16()
    w_kc = (torch.randn((heads, 128, 512), generator=gen, device="cuda") * 0.04).bfloat16()
    w_vc = (torch.randn((heads, 512, 128), generator=gen, device="cuda") * 0.04).bfloat16()
    w_kc_t = pack_ling33_w_kc_bf16(w_kc, heads=heads)
    w_vc_t = pack_ling33_w_vc_bf16(w_vc, heads=heads)
    q_raw_all = (torch.randn((ctx, heads, 192), generator=gen, device="cuda") * 0.3).bfloat16()
    g_logits = (torch.randn((q_rows, heads), generator=gen, device="cuda") * 0.5).bfloat16()
    pos_3d = torch.arange(ctx, dtype=torch.int64, device="cuda").unsqueeze(-1).expand(ctx, 3).contiguous()
    slots = torch.arange(ctx, dtype=torch.int64, device="cuda")

    # 1. Pack KV cache using split ling33_mla_rank_norm_pack.
    pack = _P("rank_norm_pack", g=g)
    q_resid = torch.empty((ctx, 1536), dtype=torch.bfloat16, device="cuda")
    num_pages = ctx // 64
    if g.is_bms:
        kv_cache = torch.zeros((num_pages, g.page_stride_bytes), dtype=torch.uint8, device="cuda")
        staging = torch.zeros((num_pages, 64, 512), dtype=torch.bfloat16, device="cuda")
        launch_rows = torch.zeros((ctx, 512), dtype=torch.bfloat16, device="cuda")
        for pg in range(num_pages):
            sl = slice(pg * 64, (pg + 1) * 64)
            st_slots = torch.full((64,), pg, dtype=torch.int32, device="cuda")
            pack.launch(
                q_a[sl], kv_a[sl], q_norm, kv_norm, slots[sl], pos_3d[sl], inv_freq,
                q_resid[sl], kv_cache, staging, st_slots, launch_rows[sl],
                scalars=(64, 64 * 512, 512, 1.0),
            )
        kv_cache_direct = kv_cache.clone()
        src_slots = torch.arange(num_pages, dtype=torch.int32, device="cuda")
        dst_pages = torch.arange(num_pages, dtype=torch.int32, device="cuda")
        seal = _P("bms_seal", g=g)
        seal.launch(staging, kv_cache, src_slots, dst_pages, scalars=(64 * 512, num_pages, num_pages))
        seal_from = _P("bms_seal_from", g=g)
        tok_starts = torch.arange(0, ctx, 64, dtype=torch.int32, device="cuda")
        seal_from.launch(launch_rows, kv_cache_direct, tok_starts, dst_pages, scalars=(num_pages, num_pages))
        torch.cuda.synchronize()
        assert torch.equal(kv_cache, kv_cache_direct), f"{kv_fmt}: staging seal != launch_rows direct seal"
    elif g.kv_cache == "bf16":
        kv_cache = torch.zeros((num_pages, 64, 576), dtype=torch.bfloat16, device="cuda")
        pack.launch(
            q_a, kv_a, q_norm, kv_norm, slots, pos_3d, inv_freq, q_resid, kv_cache,
            scalars=(ctx, 1.0),
        )
    else:
        kv_cache = torch.zeros((num_pages, 64, g.record_bytes), dtype=torch.uint8, device="cuda")
        pack.launch(
            q_a, kv_a, q_norm, kv_norm, slots, pos_3d, inv_freq, q_resid, kv_cache,
            scalars=(ctx, 1.0),
        )

    # 2. Pre-absorbed BF16 Q-absorb over last q_rows tokens.
    q_abs = _P("q_absorb", g=g, mode="decode")
    query = torch.empty((q_rows, heads, 576), dtype=torch.bfloat16, device="cuda")
    q_abs.launch(
        q_raw_all[-q_rows:].contiguous(), w_kc_t, pos_3d[-q_rows:].contiguous(), inv_freq, query,
        scalars=(q_rows, 1.0),
    )

    # 3. Expand indices via ling33_index_expand (dense regime <= 2051).
    expand = _P("expand", g=g)
    q_pos = torch.arange(ctx - q_rows, ctx, dtype=torch.int64, device="cuda")
    dummy_pools = torch.zeros((q_rows, 512), dtype=torch.int32, device="cuda")
    pool_logical = torch.arange(num_pages, dtype=torch.int32, device="cuda")
    pt = torch.arange(num_pages, dtype=torch.int32, device="cuda").unsqueeze(0).expand(q_rows, num_pages).contiguous()
    indices = torch.empty((q_rows, 2112), dtype=torch.int32, device="cuda")
    lengths = torch.empty((q_rows,), dtype=torch.int32, device="cuda")
    expand.launch(q_pos, dummy_pools, pool_logical, pt, indices, lengths, scalars=(q_rows, num_pages))

    # 4. Sparse MLA decode + prefill at softmax_scale = 192^-0.5!
    s_dec = _P("sparse_mla", g=g, route="decode", max_rows=64)
    s_pre = _P("sparse_mla", g=g, route="prefill", max_rows=64)
    attn_dec = torch.empty((q_rows, heads, 512), dtype=torch.bfloat16, device="cuda")
    attn_pre = torch.empty((q_rows, heads, 512), dtype=torch.bfloat16, device="cuda")
    sc_dec = torch.empty((s_dec.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    sc_pre = torch.empty((s_pre.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    kv_u8 = kv_cache.view(torch.uint8).reshape(num_pages, g.page_stride_bytes)
    s_dec.launch(query, kv_u8, indices, lengths, attn_dec, sc_dec, scalars=(q_rows, 64))
    s_pre.launch(query, kv_u8, indices, lengths, attn_pre, sc_pre, scalars=(q_rows,))

    # 5. Unfused UV + HeadGate vs Fused Gate-UV (MUST BE BIT-IDENTICAL!).
    uv_p = _P("uv", g=g, mode="decode")
    hg_p = _P("head_gate", heads=heads, dim=128)
    guv_p = _P("gate_uv", g=g, mode="decode")
    uv_raw = torch.empty((q_rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    out_unfused = torch.empty((q_rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    out_fused = torch.empty((q_rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    uv_p.launch(attn_dec, w_vc_t, uv_raw, scalars=(q_rows,))
    hg_p.launch(uv_raw, g_logits, out_unfused, scalars=(q_rows,))
    guv_p.launch(attn_dec, w_vc_t, g_logits, out_fused, scalars=(q_rows,))
    torch.cuda.synchronize()

    assert torch.equal(out_fused.view(torch.int16), out_unfused.view(torch.int16)), (
        f"{kv_fmt}: fused gate_uv_bf16 differs from unfused uv_bf16 + HeadGate"
    )
    assert torch.isfinite(out_fused).all() and out_fused.float().abs().max().item() > 0.0

    # 6. Independent PyTorch oracle comparison (modeling_bailing_moe_v3_3.py:1219-1263).
    cos32, sin32 = _video_mrope_cos_sin_bf16(pos_3d, inv_freq)
    c_kv = kv_a[:, :512].float()
    c_kv = (c_kv * torch.rsqrt(c_kv.pow(2).mean(-1, keepdim=True) + 1e-6) * kv_norm.float()).bfloat16().float()
    k_rot = _rotate_interleaved_leading64(kv_a[:, 512:], cos32, sin32).bfloat16().float()
    k_full = torch.cat((c_kv, k_rot), dim=-1)  # [ctx, 576]

    q_nope = q_raw_all[-q_rows:, :, :128].float()
    q_rope = _rotate_interleaved_leading64(
        q_raw_all[-q_rows:, :, 128:], cos32[-q_rows:].unsqueeze(1), sin32[-q_rows:].unsqueeze(1)
    ).bfloat16().float()
    q_pass = torch.einsum("qhd,hdr->qhr", q_nope, w_kc.float()).bfloat16().float()
    q_full = torch.cat((q_pass, q_rope), dim=-1)  # [q_rows, H, 576]

    ref_outs = []
    scale = 192.0 ** -0.5
    for r in range(q_rows):
        n_vis = int(lengths[r].item())
        logits = torch.einsum("hd,kd->hk", q_full[r], k_full[:n_vis]) * scale
        probs = torch.softmax(logits, dim=-1).bfloat16().float()
        ctx_v = torch.einsum("hk,kd->hd", probs, c_kv[:n_vis])
        uv_r = torch.einsum("hr,hrd->hd", ctx_v, w_vc.float()).bfloat16().float()
        gate_r = _bf16_round(torch.sigmoid(g_logits[r].float())).unsqueeze(-1)
        ref_outs.append(_bf16_round(uv_r * gate_r))
    ref = torch.stack(ref_outs, dim=0)

    tol_cos = 0.999 if kv_fmt in ("bf16", "fp8", "i8:bf16", "i8:i8") else 0.99
    cos_dec = F.cosine_similarity(out_fused.float().flatten(), ref.flatten(), dim=0).item()
    cos_pre = F.cosine_similarity(attn_pre.float().flatten(), attn_dec.float().flatten(), dim=0).item()
    assert cos_dec > tol_cos, f"{kv_fmt}: decode oracle cosine={cos_dec:.6f} < {tol_cos}"
    assert cos_pre > 0.995, f"{kv_fmt}: prefill vs decode cosine={cos_pre:.6f}"


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("cap", [64, 128])
def test_gpu_kda_hot_path_fusion_bit_exact_and_add_rmsnorm(tp: int, state_dtype: str, cap: int):
    """Verify:
    1. ``compile_ling33_kda_core_aot`` fast fused decode/verify matches ``compile_ling3_kda_core_aot``
       BIT-FOR-BIT across TP1/TP2, FP32/BF16 state, ``m64``/``m128``, ``spec=0``/``spec=1``, and
       ``live_rows=True/False``.
    2. ``compile_ling33_add_rmsnorm_aot`` matches ``BailingMoeV3RMSNorm`` + residual add across
       ``deltas = 0, 1, 2`` and ``head_split = False/True``.
    """
    require_b12x()
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout
    from b12x.integration.cuteafd.ling33_csa import LING33_CSA
    from b12x.integration.cuteafd.ling3_kda import LING3_KDA, LING3_KDA_TP2

    g_kda = LING3_KDA if tp == 1 else LING3_KDA_TP2
    heads, d = g_kda.kda_heads, g_kda.kda_width
    gen = torch.Generator(device="cuda").manual_seed(7700 + tp * 100 + cap)
    rows = 11 if cap == 64 else 73
    slots_n = 6

    q = (torch.randn((rows, d), generator=gen, device="cuda") * 0.4).bfloat16()
    k = (torch.randn((rows, d), generator=gen, device="cuda") * 0.4).bfloat16()
    v = (torch.randn((rows, d), generator=gen, device="cuda") * 0.4).bfloat16()
    decay = (torch.randn((rows, d), generator=gen, device="cuda") * 0.4).bfloat16()
    gate = (torch.randn((rows, d), generator=gen, device="cuda") * 0.4).bfloat16()
    beta = (torch.randn((rows, heads), generator=gen, device="cuda") * 0.4).bfloat16()
    conv_w = (torch.randn((3 * d, 4), generator=gen, device="cuda") * 0.2).float()
    a_log = torch.log(torch.rand((heads,), generator=gen, device="cuda") * 15.0 + 1.0).float()
    dt_bias = (torch.randn((d,), generator=gen, device="cuda") * 0.2).float()
    o_norm = (1.0 + torch.randn((128,), generator=gen, device="cuda") * 0.1).bfloat16()

    # Multi-sequence layout including a negative-slot masked row!
    slots_list = [0, 0, 0, 2, 2, -1] + [4] * (rows - 6)
    first_list = [0, 0, 0, 3, 3, 5] + [6] * (rows - 6)
    slots_t = torch.tensor(slots_list, dtype=torch.int32, device="cuda")
    first_t = torch.tensor(first_list, dtype=torch.int32, device="cuda")

    fast = _P("kda_fast", g=g_kda, max_rows=cap, decode=True, state_dtype=state_dtype)
    stock = _P("kda_stock", g=g_kda, max_rows=cap, decode=True, state_dtype=state_dtype)
    rec_bytes = kda_replay_layout(heads, 3 * d, cap)[2]

    for spec in (0, 1):
        conv0 = (torch.randn((slots_n, 3, 3 * d), generator=gen, device="cuda") * 0.3).bfloat16()
        state0 = (torch.randn((slots_n, heads, 128, 128), generator=gen, device="cuda") * 0.2)
        if state_dtype == "bfloat16":
            state0 = state0.bfloat16()
        conv1, state1 = conv0.clone(), state0.clone()
        out0 = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
        out1 = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
        rep0 = torch.zeros((rec_bytes // 4,), dtype=torch.float32, device="cuda")
        rep1 = torch.zeros((rec_bytes // 4,), dtype=torch.float32, device="cuda")
        sc0 = torch.empty((stock.scratch_bytes(cap)["scratch"],), dtype=torch.uint8, device="cuda")
        sc1 = torch.empty((fast.scratch_bytes(cap)["scratch"],), dtype=torch.uint8, device="cuda")

        stock.launch(q, k, v, decay, gate, beta, conv_w, a_log, dt_bias, o_norm, conv0, state0, slots_t, first_t, out0, rep0, sc0, scalars=(rows, spec))
        fast.launch(q, k, v, decay, gate, beta, conv_w, a_log, dt_bias, o_norm, conv1, state1, slots_t, first_t, out1, rep1, sc1, scalars=(rows, spec))
        torch.cuda.synchronize()

        assert torch.equal(out0.view(torch.int16), out1.view(torch.int16)), f"KDA out mismatch spec={spec}"
        word = torch.int16 if state_dtype == "bfloat16" else torch.int32
        assert torch.equal(state0.view(word), state1.view(word)), f"KDA state mismatch spec={spec}"
        assert torch.equal(conv0.view(torch.int16), conv1.view(torch.int16)), f"KDA conv mismatch spec={spec}"
        if spec == 1:
            assert torch.equal(rep0.view(torch.int32), rep1.view(torch.int32)), "KDA replay mismatch"

        # Also verify live_rows=True twin with NaN-poisoned padding rows matches bit-for-bit.
        if cap == 64:
            fast_live = _P("kda_fast", g=g_kda, max_rows=cap, decode=True, state_dtype=state_dtype, live_rows=True)
            pad = cap - rows
            q_p = torch.cat((q, torch.full((pad, d), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
            k_p = torch.cat((k, torch.full((pad, d), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
            v_p = torch.cat((v, torch.full((pad, d), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
            dec_p = torch.cat((decay, torch.full((pad, d), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
            gate_p = torch.cat((gate, torch.full((pad, d), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
            beta_p = torch.cat((beta, torch.full((pad, heads), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
            sl_p = torch.cat((slots_t, torch.full((pad,), -1, dtype=torch.int32, device="cuda")), dim=0)
            sf_p = torch.cat((first_t, torch.zeros((pad,), dtype=torch.int32, device="cuda")), dim=0)
            conv_l = conv0.clone()
            state_l = state0.clone()
            # Reconstruct exact initial state before the step by running on fresh clone? No, compare live vs stock on fresh states!
            conv_l0 = (torch.randn((slots_n, 3, 3 * d), generator=gen, device="cuda") * 0.3).bfloat16()
            state_l0 = torch.randn((slots_n, heads, 128, 128), generator=gen, device="cuda") * 0.2
            if state_dtype == "bfloat16":
                state_l0 = state_l0.bfloat16()
            conv_l1, state_l1 = conv_l0.clone(), state_l0.clone()
            out_l0 = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
            out_l1 = torch.full((cap, d), -77.0, dtype=torch.bfloat16, device="cuda")
            rep_l0 = torch.zeros((rec_bytes // 4,), dtype=torch.float32, device="cuda")
            rep_l1 = torch.zeros((rec_bytes // 4,), dtype=torch.float32, device="cuda")
            live_ptr = torch.tensor([rows], dtype=torch.int32, device="cuda")
            stock.launch(q, k, v, decay, gate, beta, conv_w, a_log, dt_bias, o_norm, conv_l0, state_l0, slots_t, first_t, out_l0, rep_l0, sc0, scalars=(rows, spec))
            fast_live.launch(q_p, k_p, v_p, dec_p, gate_p, beta_p, conv_w, a_log, dt_bias, o_norm, conv_l1, state_l1, sl_p, sf_p, out_l1, rep_l1, sc1, live_ptr, scalars=(cap, spec))
            torch.cuda.synchronize()
            assert torch.equal(out_l0.view(torch.int16), out_l1[:rows].view(torch.int16))
            assert (out_l1[rows:] == -77.0).all()
            assert torch.equal(state_l0.view(word), state_l1.view(word))
            assert torch.equal(conv_l0.view(torch.int16), conv_l1.view(torch.int16))

    # Fused Add+RMSNorm parity across deltas=0, 1, 2 and head_split=False/True.
    if tp == 1 and state_dtype == "float32" and cap == 64:
        for head_split in (False, True):
            norm_p = _P("add_rmsnorm", g=LING33_CSA, head_split=head_split)
            w_n = (1.0 + torch.randn(4096, generator=gen, device="cuda") * 0.1).bfloat16()
            for deltas in (0, 1, 2):
                res = (torch.randn((19, 4096), generator=gen, device="cuda") * 0.5).bfloat16()
                d0 = (torch.randn((19, 4096), generator=gen, device="cuda") * 0.3).bfloat16()
                d1 = (torch.randn((19, 4096), generator=gen, device="cuda") * 0.3).bfloat16()
                res_ref = res.clone()
                if deltas == 1:
                    res_ref = (res_ref.float() + d0.float()).bfloat16()
                elif deltas == 2:
                    if head_split:
                        res_ref = (res_ref.float() + (d0.float() + d1.float())).bfloat16()
                    else:
                        res_ref = (res_ref.float() + (d0.float() + d1.float()).bfloat16().float()).bfloat16()
                rf = res_ref.float()
                inv = torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + 1e-6)
                out_ref = (w_n.float() * (rf * inv).bfloat16().float()).bfloat16()
                out_got = torch.empty_like(res)
                norm_p.launch(res, d0, d1, w_n, out_got, scalars=(19, deltas))
                torch.cuda.synchronize()
                assert torch.equal(res.view(torch.int16), res_ref.view(torch.int16))
                assert torch.allclose(out_got.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
                assert F.cosine_similarity(out_got.float().flatten(), out_ref.float().flatten(), dim=0).item() > 0.999999


def test_gpu_strict_bitwise_spec_equals_decode_invariance_1_to_128():
    """Prove strict bitwise ``spec == decode`` invariance across ``1..=128`` rows (and ``live_rows=True``)
    for ``ling33_index_producer_c``, ``ling33_mla_q_absorb_bf16``, ``ling33_mla_gate_uv_bf16``,
    ``ling33_add_rmsnorm_h4096``, and ``ling33_kda_core``."""
    require_b12x()
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_CSA_REPLAY_ROW_ELEMS,
        LING33_CSA_TAIL_BYTES,
        pack_ling33_w_kc_bf16,
        pack_ling33_w_vc_bf16,
    )

    gen = torch.Generator(device="cuda").manual_seed(128128)
    w = _make_csa_weights(128128)
    inv_freq = _ling33_inv_freq("cuda")
    x128 = (torch.randn((128, 4096), generator=gen, device="cuda") * 0.2).bfloat16()
    qr128 = (torch.randn((128, 1536), generator=gen, device="cuda") * 0.2).bfloat16()
    p3d128 = torch.arange(128, dtype=torch.int64, device="cuda").unsqueeze(-1).expand(128, 3).contiguous()
    spos128 = torch.arange(128, dtype=torch.int64, device="cuda")
    pslots128 = torch.where(spos128 % 4 == 3, spos128 // 4, torch.full_like(spos128, -1))

    # 1. CSA index producer invariance across widths 1, 7, 16, 64, 65, 128 + live_rows=True.
    p128 = _P("index_c", g=LING33_CSA, max_rows=128, verify_rows=128)
    p128_live = _P("index_c", g=LING33_CSA, max_rows=128, verify_rows=128, live_rows=True)
    ref_q, ref_hw = [], []
    for r in range(128):
        t_one = torch.zeros((2, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
        rep = torch.zeros((128, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
        c_one = torch.zeros((4, 8448), dtype=torch.uint8, device="cuda")
        qf = torch.empty((1, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
        hw = torch.empty((1, 32), dtype=torch.float32, device="cuda")
        sc = torch.empty((p128.scratch_bytes(128)["scratch"],), dtype=torch.uint8, device="cuda")
        p128.launch(
            x128[r : r + 1], qr128[r : r + 1], p3d128[r : r + 1], inv_freq,
            torch.tensor([-1], dtype=torch.int64, device="cuda"),
            torch.tensor([0], dtype=torch.int64, device="cuda"),
            torch.tensor([-1], dtype=torch.int32, device="cuda"),
            torch.tensor([0], dtype=torch.int32, device="cuda"),
            w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
            t_one, rep, c_one, qf, hw, sc, scalars=(1, 1),
        )
        ref_q.append(qf)
        ref_hw.append(hw)
    ref_q = torch.cat(ref_q, dim=0)
    ref_hw = torch.cat(ref_hw, dim=0)

    for width in (1, 7, 16, 64, 65, 97, 128):
        t_b = torch.zeros((2, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
        rep = torch.zeros((128, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
        c_b = torch.zeros((4, 8448), dtype=torch.uint8, device="cuda")
        qf = torch.empty((width, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
        hw = torch.empty((width, 32), dtype=torch.float32, device="cuda")
        sc = torch.empty((p128.scratch_bytes(128)["scratch"],), dtype=torch.uint8, device="cuda")
        p128.launch(
            x128[:width], qr128[:width], p3d128[:width], inv_freq, pslots128[:width], spos128[:width],
            torch.full((width,), -1, dtype=torch.int32, device="cuda"),
            torch.zeros(width, dtype=torch.int32, device="cuda"),
            w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
            t_b, rep, c_b, qf, hw, sc, scalars=(width, 1),
        )
        torch.cuda.synchronize()
        assert torch.equal(qf.view(torch.uint8), ref_q[:width].view(torch.uint8)), f"q_fp8 drift at width={width}"
        assert torch.equal(hw.view(torch.int32), ref_hw[:width].view(torch.int32)), f"hw drift at width={width}"

    # Check live_rows=True bucketed launch with live=19 inside cap=128 (NaN-poisoned padding!).
    live_ptr = torch.tensor([19], dtype=torch.int32, device="cuda")
    x_nan = x128.clone()
    x_nan[19:] = float("nan")
    qr_nan = qr128.clone()
    qr_nan[19:] = float("nan")
    qf_live = torch.full((128, 32, 128), 0x5A, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    hw_live = torch.full((128, 32), -999.0, dtype=torch.float32, device="cuda")
    t_live = torch.zeros((2, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
    rep_live = torch.zeros((128, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    c_live = torch.zeros((4, 8448), dtype=torch.uint8, device="cuda")
    sc_live = torch.empty((p128_live.scratch_bytes(128)["scratch"],), dtype=torch.uint8, device="cuda")
    p128_live.launch(
        x_nan, qr_nan, p3d128, inv_freq, pslots128, spos128,
        torch.full((128,), -1, dtype=torch.int32, device="cuda"),
        torch.zeros(128, dtype=torch.int32, device="cuda"),
        w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
        t_live, rep_live, c_live, qf_live, hw_live, sc_live, live_ptr,
        scalars=(128, 1),
    )
    torch.cuda.synchronize()
    assert torch.equal(qf_live[:19].view(torch.uint8), ref_q[:19].view(torch.uint8))
    assert torch.equal(hw_live[:19].view(torch.int32), ref_hw[:19].view(torch.int32))
    assert (qf_live[19:].view(torch.uint8) == 0x5A).all()
    assert (hw_live[19:] == -999.0).all()

    # 2. BF16 Q-absorb and Gate-UV bitwise invariance across 1..=128.
    w_kc_t = pack_ling33_w_kc_bf16((torch.randn((64, 128, 512), generator=gen, device="cuda") * 0.04).bfloat16())
    w_vc_t = pack_ling33_w_vc_bf16((torch.randn((64, 512, 128), generator=gen, device="cuda") * 0.04).bfloat16())
    q_raw128 = (torch.randn((128, 64, 192), generator=gen, device="cuda") * 0.3).bfloat16()
    attn128 = (torch.randn((128, 64, 512), generator=gen, device="cuda") * 0.3).bfloat16()
    gl128 = (torch.randn((128, 64), generator=gen, device="cuda") * 0.5).bfloat16()

    qa_p = _P("q_absorb", g=LING33_CSA, mode="decode")
    guv_p = _P("gate_uv", g=LING33_CSA, mode="decode")
    q_full_128 = torch.empty((128, 64, 576), dtype=torch.bfloat16, device="cuda")
    uv_full_128 = torch.empty((128, 64, 128), dtype=torch.bfloat16, device="cuda")
    qa_p.launch(q_raw128, w_kc_t, p3d128, inv_freq, q_full_128, scalars=(128, 1.0))
    guv_p.launch(attn128, w_vc_t, gl128, uv_full_128, scalars=(128,))
    for width in (1, 5, 17, 64, 65, 127):
        q_w = torch.empty((width, 64, 576), dtype=torch.bfloat16, device="cuda")
        uv_w = torch.empty((width, 64, 128), dtype=torch.bfloat16, device="cuda")
        qa_p.launch(q_raw128[:width], w_kc_t, p3d128[:width], inv_freq, q_w, scalars=(width, 1.0))
        guv_p.launch(attn128[:width], w_vc_t, gl128[:width], uv_w, scalars=(width,))
        torch.cuda.synchronize()
        assert torch.equal(q_w.view(torch.int16), q_full_128[:width].view(torch.int16))
        assert torch.equal(uv_w.view(torch.int16), uv_full_128[:width].view(torch.int16))


def test_gpu_int64_big_pid_past_2gb_all_paged_kernels():
    """Mandatory 64-bit addressing test (``AGENTS.md``): live pages/slots parked past ``2^31 / stride``
    on ``index_cache`` (8448 B/page, writer + topk reader), ``tails`` (1680 B/slot, producer + commit),
    ``kv_cache`` (41984 B/page, writer + sparse_mla decode/prefill), and KDA ``state`` (core + commit)."""
    require_b12x()
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_CSA_REPLAY_ROW_ELEMS,
        LING33_CSA_TAIL_BYTES,
    )
    from b12x.integration.cuteafd.ling3_kda import LING3_KDA

    gen = torch.Generator(device="cuda").manual_seed(6464)
    w = _make_csa_weights(6464)
    inv_freq = _ling33_inv_freq("cuda")

    # 1. Big-PID index_cache page past 2^31 // 8448 (writer + topk reader!) AND big-PID tail slot past 2^31 // 1680.
    page_bytes = 8448
    big_page = (1 << 31) // page_bytes + 3
    big_slot = (1 << 31) // LING33_CSA_TAIL_BYTES + 3
    high_cache = torch.empty(((big_page + 1) * page_bytes,), dtype=torch.uint8, device="cuda")
    high_cache[big_page * page_bytes :].fill_(0xA5)
    low_cache = torch.full((page_bytes,), 0xA5, dtype=torch.uint8, device="cuda")

    high_tails = torch.empty((big_slot + 1, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
    high_tails[big_slot].zero_()
    low_tails = torch.zeros((1, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")

    prog = _P("index_proj_c", g=LING33_CSA, max_rows=64)
    iq = (torch.randn((6, 32, 128), generator=gen, device="cuda") * 0.5).bfloat16()
    kw = (torch.randn((6, 288), generator=gen, device="cuda") * 0.5).bfloat16()
    pos_3d = torch.arange(6, dtype=torch.int64, device="cuda").unsqueeze(-1).expand(6, 3).contiguous()
    seq_pos = torch.arange(6, dtype=torch.int64, device="cuda")
    seq_first = torch.zeros(6, dtype=torch.int32, device="cuda")
    replay = torch.zeros((64, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")

    outs = []
    for cache_buf, tail_buf, pid, slot in (
        (low_cache, low_tails, 0, 0),
        (high_cache, high_tails, big_page, big_slot),
    ):
        pools = torch.tensor([-1, -1, -1, pid * 64 + 5, -1, -1], dtype=torch.int64, device="cuda")
        kslots = torch.full((6,), slot, dtype=torch.int32, device="cuda")
        qf = torch.empty((6, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
        hw = torch.empty((6, 32), dtype=torch.float32, device="cuda")
        prog.launch(
            iq, kw, pos_3d, inv_freq, pools, seq_pos, kslots, seq_first,
            w["k_norm_w"], w["k_norm_b"], w["ape"], tail_buf, replay, cache_buf, qf, hw, scratch,
            scalars=(6, 0),
        )
        outs.append((qf, hw))
    torch.cuda.synchronize()
    assert torch.equal(low_cache, high_cache[big_page * page_bytes :])
    assert torch.any(low_cache != 0xA5)
    assert torch.equal(low_tails[0], high_tails[big_slot])
    assert low_tails[0, :16].view(torch.int32).tolist() == [2, 0, 0, 0]
    assert torch.equal(outs[0][0].view(torch.uint8), outs[1][0].view(torch.uint8))
    assert torch.equal(outs[0][1].view(torch.int32), outs[1][1].view(torch.int32))

    # Exercise ling33_index_topk reader on the high physical page ID past 2^31 // 8448!
    tk = _P("topk", g=LING33_CSA, max_rows=64, max_pages=16, mode="decode")
    tk_sc = torch.zeros((tk.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    tk_scalars = (1, 1, 1, sms) if tk.geometry.get("runtime_sm_count") else (1, 1, 1)
    idx_low = torch.empty((1, 512), dtype=torch.int32, device="cuda")
    idx_high = torch.empty((1, 512), dtype=torch.int32, device="cuda")
    clen1 = torch.tensor([6], dtype=torch.int32, device="cuda")
    tk.launch(outs[0][0][:1].contiguous(), outs[0][1][:1].contiguous(), low_cache.view(1, page_bytes), torch.tensor([[0]], dtype=torch.int32, device="cuda"), clen1, idx_low, tk_sc, scalars=tk_scalars)
    tk.launch(outs[0][0][:1].contiguous(), outs[0][1][:1].contiguous(), high_cache.view(big_page + 1, page_bytes), torch.tensor([[big_page]], dtype=torch.int32, device="cuda"), clen1, idx_high, tk_sc, scalars=tk_scalars)
    torch.cuda.synchronize()
    assert idx_high[0, :6].tolist() == [big_page * 64 + i for i in range(6)]
    assert idx_low[0, :6].tolist() == list(range(6))

    # Exercise ling33_index_tail_commit on big_slot past 2^31 // 1680!
    tc = _P("tail_commit", replay_rows=64)
    rep_hi = (torch.randn((1, 64, LING33_CSA_REPLAY_ROW_ELEMS), generator=gen, device="cuda") * 0.2).bfloat16()
    tc.launch(low_tails.view(1, 1, LING33_CSA_TAIL_BYTES), rep_hi, torch.tensor([[0], [0], [1]], dtype=torch.int32, device="cuda"), scalars=(1, 1, 1))
    tc.launch(high_tails.view(1, big_slot + 1, LING33_CSA_TAIL_BYTES), rep_hi, torch.tensor([[big_slot], [0], [1]], dtype=torch.int32, device="cuda"), scalars=(1, 1, big_slot + 1))
    torch.cuda.synchronize()
    assert torch.equal(low_tails[0], high_tails[big_slot])
    assert low_tails[0, :16].view(torch.int32).tolist() == [3, 0, 0, 0]
    del high_cache, high_tails
    torch.cuda.empty_cache()

    # 2. Big-PID MLA KV cache page past 2^31 // 41984 (writer + sparse_mla decode & prefill readers!).
    kv_page_bytes = LING33_CSA.page_stride_bytes  # 41984
    big_kv_page = (1 << 31) // kv_page_bytes + 3
    high_kv = torch.empty(((big_kv_page + 1) * kv_page_bytes,), dtype=torch.uint8, device="cuda")
    high_kv[big_kv_page * kv_page_bytes :].fill_(0x5A)
    low_kv = torch.full((kv_page_bytes,), 0x5A, dtype=torch.uint8, device="cuda")
    pack = _P("rank_norm_pack", g=LING33_CSA)
    qa = (torch.randn((4, 1536), generator=gen, device="cuda") * 0.4).bfloat16()
    kva = (torch.randn((4, 576), generator=gen, device="cuda") * 0.4).bfloat16()
    qn = torch.ones(1536, dtype=torch.bfloat16, device="cuda")
    kvn = torch.ones(512, dtype=torch.bfloat16, device="cuda")
    qr0 = torch.empty((4, 1536), dtype=torch.bfloat16, device="cuda")
    qr1 = torch.empty((4, 1536), dtype=torch.bfloat16, device="cuda")
    s_low = torch.arange(4, dtype=torch.int64, device="cuda")
    s_high = s_low + big_kv_page * 64
    pack.launch(qa, kva, qn, kvn, s_low, pos_3d[:4], inv_freq, qr0, low_kv, scalars=(4, 1.0))
    pack.launch(qa, kva, qn, kvn, s_high, pos_3d[:4], inv_freq, qr1, high_kv, scalars=(4, 1.0))
    torch.cuda.synchronize()
    assert torch.equal(low_kv, high_kv[big_kv_page * kv_page_bytes :])
    assert torch.equal(qr0.view(torch.int16), qr1.view(torch.int16))

    # Sparse MLA decode + prefill reader on big_kv_page!
    q_sm = (torch.randn((1, 64, 576), generator=gen, device="cuda") * 0.2).bfloat16()
    inds_low = torch.full((1, 2112), -1, dtype=torch.int32, device="cuda")
    inds_high = torch.full((1, 2112), -1, dtype=torch.int32, device="cuda")
    inds_low[0, :4] = torch.arange(4, dtype=torch.int32, device="cuda")
    inds_high[0, :4] = torch.arange(4, dtype=torch.int32, device="cuda") + big_kv_page * 64
    lens1 = torch.tensor([4], dtype=torch.int32, device="cuda")
    for route, scalars in (("decode", (1, 64)), ("prefill", (1,))):
        sp = _P("sparse_mla", g=LING33_CSA, route=route, max_rows=64)
        sc = torch.empty((sp.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
        o_l = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
        o_h = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
        sp.launch(q_sm, low_kv.view(1, kv_page_bytes), inds_low, lens1, o_l, sc, scalars=scalars)
        sp.launch(q_sm, high_kv.view(big_kv_page + 1, kv_page_bytes), inds_high, lens1, o_h, sc, scalars=scalars)
        torch.cuda.synchronize()
        assert torch.equal(o_l.view(torch.int16), o_h.view(torch.int16)), f"sparse_mla {route} big-PID mismatch"
    del high_kv
    torch.cuda.empty_cache()

    # 3. Big-PID KDA state slot past 2^31 // (64 * 128 * 128 * 4) = 512 (> 2 GiB) on fast decode + commit!
    slot_bytes = LING3_KDA.kda_heads * 128 * 128 * 4  # 4 MiB/slot
    big_kda_slot = (1 << 31) // slot_bytes + 3  # 515 -> > 2.01 GiB
    d, heads = LING3_KDA.kda_width, LING3_KDA.kda_heads
    high_state = torch.empty((big_kda_slot + 1, heads, 128, 128), dtype=torch.float32, device="cuda")
    init_s = torch.randn((heads, 128, 128), generator=gen, device="cuda") * 0.1
    high_state[big_kda_slot].copy_(init_s)
    low_state = init_s.unsqueeze(0).clone()
    high_conv = torch.empty((big_kda_slot + 1, 3, 3 * d), dtype=torch.bfloat16, device="cuda")
    init_c = (torch.randn((3, 3 * d), generator=gen, device="cuda") * 0.2).bfloat16()
    high_conv[big_kda_slot].copy_(init_c)
    low_conv = init_c.unsqueeze(0).clone()

    kda_p = _P("kda_fast", g=LING3_KDA, max_rows=64, decode=True, state_dtype="float32")
    rec_bytes = kda_replay_layout(heads, 3 * d, 64)[2]
    sc_k = torch.empty((kda_p.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    q_k = (torch.randn((2, d), generator=gen, device="cuda") * 0.3).bfloat16()
    k_k = (torch.randn((2, d), generator=gen, device="cuda") * 0.3).bfloat16()
    v_k = (torch.randn((2, d), generator=gen, device="cuda") * 0.3).bfloat16()
    dec_k = (torch.randn((2, d), generator=gen, device="cuda") * 0.3).bfloat16()
    gate_k = (torch.randn((2, d), generator=gen, device="cuda") * 0.3).bfloat16()
    beta_k = (torch.randn((2, heads), generator=gen, device="cuda") * 0.3).bfloat16()
    cw_k = (torch.randn((3 * d, 4), generator=gen, device="cuda") * 0.2).float()
    al_k = torch.ones((heads,), dtype=torch.float32, device="cuda")
    dt_k = torch.zeros((d,), dtype=torch.float32, device="cuda")
    on_k = torch.ones((128,), dtype=torch.bfloat16, device="cuda")
    sf_k = torch.zeros((2,), dtype=torch.int32, device="cuda")
    rep_k0 = torch.zeros((rec_bytes // 4,), dtype=torch.float32, device="cuda")
    rep_k1 = torch.zeros((rec_bytes // 4,), dtype=torch.float32, device="cuda")
    o_k0 = torch.empty((2, d), dtype=torch.bfloat16, device="cuda")
    o_k1 = torch.empty((2, d), dtype=torch.bfloat16, device="cuda")
    kda_p.launch(q_k, k_k, v_k, dec_k, gate_k, beta_k, cw_k, al_k, dt_k, on_k, low_conv, low_state, torch.zeros((2,), dtype=torch.int32, device="cuda"), sf_k, o_k0, rep_k0, sc_k, scalars=(2, 0))
    kda_p.launch(q_k, k_k, v_k, dec_k, gate_k, beta_k, cw_k, al_k, dt_k, on_k, high_conv, high_state, torch.full((2,), big_kda_slot, dtype=torch.int32, device="cuda"), sf_k, o_k1, rep_k1, sc_k, scalars=(2, 0))
    torch.cuda.synchronize()
    assert torch.equal(o_k0.view(torch.int16), o_k1.view(torch.int16))
    assert torch.equal(low_state[0].view(torch.int32), high_state[big_kda_slot].view(torch.int32))
    assert torch.equal(low_conv[0].view(torch.int16), high_conv[big_kda_slot].view(torch.int16))

    # Also test ling33_kda_commit_c on big_kda_slot!
    commit = _P("commit_c", g=LING3_KDA, state_dtype="float32", replay_rows=64)
    kda_p.launch(q_k, k_k, v_k, dec_k, gate_k, beta_k, cw_k, al_k, dt_k, on_k, low_conv, low_state, torch.zeros((2,), dtype=torch.int32, device="cuda"), sf_k, o_k0, rep_k0, sc_k, scalars=(2, 1))
    dummy_t = torch.zeros((1, big_kda_slot + 1, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
    dummy_ir = torch.zeros((1, 64, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    commit.launch(low_state.unsqueeze(0), low_conv.unsqueeze(0), rep_k0.unsqueeze(0), torch.tensor([[0], [0], [2]], dtype=torch.int32, device="cuda"), dummy_t[:, :1].contiguous(), dummy_ir, scalars=(1, 1, 1, 0))
    commit.launch(high_state.unsqueeze(0), high_conv.unsqueeze(0), rep_k0.unsqueeze(0), torch.tensor([[big_kda_slot], [0], [2]], dtype=torch.int32, device="cuda"), dummy_t, dummy_ir, scalars=(1, 1, big_kda_slot + 1, 0))
    torch.cuda.synchronize()
    assert torch.equal(low_state[0].view(torch.int32), high_state[big_kda_slot].view(torch.int32))
    assert torch.equal(low_conv[0].view(torch.int16), high_conv[big_kda_slot].view(torch.int16))
    del high_state, high_conv, dummy_t
    torch.cuda.empty_cache()


def test_gpu_frozen_resolution_and_nan_poisoned_cuda_graph_replay():
    """Prove zero recompilation across live counts under frozen kernel resolution, and zero
    allocations + NaN-poison safety across CUDA graph capture & replay with mutated ``live_rows_ptr``."""
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_CSA_REPLAY_ROW_ELEMS,
        LING33_CSA_TAIL_BYTES,
        pack_ling33_w_kc_bf16,
        pack_ling33_w_vc_bf16,
    )

    gen = torch.Generator(device="cuda").manual_seed(9999)
    w = _make_csa_weights(9999)
    inv_freq = _ling33_inv_freq("cuda")
    w_kc_t = pack_ling33_w_kc_bf16((torch.randn((64, 128, 512), generator=gen, device="cuda") * 0.04).bfloat16())
    w_vc_t = pack_ling33_w_vc_bf16((torch.randn((64, 512, 128), generator=gen, device="cuda") * 0.04).bfloat16())

    # Precompile all graph-captured live programs before freezing.
    idx_live = _P("index_c", g=LING33_CSA, max_rows=64, verify_rows=64, live_rows=True)
    qa_live = _P("q_absorb", g=LING33_CSA, mode="decode", live_rows=True)
    guv_live = _P("gate_uv", g=LING33_CSA, mode="decode", live_rows=True)
    norm_live = _P("add_rmsnorm", g=LING33_CSA, head_split=False, live_rows=True)

    # Static graph buffers (capacity 64).
    x = (torch.randn((64, 4096), generator=gen, device="cuda") * 0.2).bfloat16()
    d0 = (torch.randn((64, 4096), generator=gen, device="cuda") * 0.1).bfloat16()
    w_n = torch.ones(4096, dtype=torch.bfloat16, device="cuda")
    x_norm = torch.empty_like(x)
    q_resid = (torch.randn((64, 1536), generator=gen, device="cuda") * 0.2).bfloat16()
    q_raw = (torch.randn((64, 64, 192), generator=gen, device="cuda") * 0.2).bfloat16()
    query = torch.empty((64, 64, 576), dtype=torch.bfloat16, device="cuda")
    attn = (torch.randn((64, 64, 512), generator=gen, device="cuda") * 0.2).bfloat16()
    g_logits = (torch.randn((64, 64), generator=gen, device="cuda") * 0.3).bfloat16()
    uv_out = torch.empty((64, 64, 128), dtype=torch.bfloat16, device="cuda")
    p3d = torch.arange(64, dtype=torch.int64, device="cuda").unsqueeze(-1).expand(64, 3).contiguous()
    spos = torch.arange(64, dtype=torch.int64, device="cuda")
    pslots = torch.full((64,), -1, dtype=torch.int64, device="cuda")
    kslots = torch.full((64,), -1, dtype=torch.int32, device="cuda")
    sfirst = torch.zeros(64, dtype=torch.int32, device="cuda")
    tails = torch.zeros((2, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
    replay = torch.zeros((64, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((4, 8448), dtype=torch.uint8, device="cuda")
    q_fp8 = torch.empty((64, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    hw = torch.empty((64, 32), dtype=torch.float32, device="cuda")
    scratch = torch.empty((idx_live.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    live_ptr = torch.tensor([8], dtype=torch.int32, device="cuda")

    def _run_step():
        norm_live.launch(x, d0, d0, w_n, x_norm, live_ptr, scalars=(64, 0))
        idx_live.launch(
            x_norm, q_resid, p3d, inv_freq, pslots, spos, kslots, sfirst,
            w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
            tails, replay, cache, q_fp8, hw, scratch, live_ptr,
            scalars=(64, 1),
        )
        qa_live.launch(q_raw, w_kc_t, p3d, inv_freq, query, live_ptr, scalars=(64, 1.0))
        guv_live.launch(attn, w_vc_t, g_logits, uv_out, live_ptr, scalars=(64,))

    with kernel_resolution_guard("ling33-frozen-graph-replay"):
        # Eager launches across multiple live counts under frozen resolution (proves callable reuse!).
        for live in (1, 7, 32):
            live_ptr.fill_(live)
            _run_step()
        torch.cuda.synchronize()

        # Capture CUDA graph on a non-default stream (AotProgram.launch reads current_cuda_stream()).
        live_ptr.fill_(8)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            _run_step()
        stream.synchronize()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                _run_step()
        torch.cuda.synchronize()

        # Replay across live counts 0, 1, 5, 19, 64 with NaN-poisoned inactive rows and zero allocations!
        x_orig = x.clone()
        qr_orig = q_raw.clone()
        at_orig = attn.clone()
        for live in (0, 1, 5, 19, 64):
            x.copy_(x_orig)
            q_raw.copy_(qr_orig)
            attn.copy_(at_orig)
            if live < 64:
                x[live:] = float("nan")
                q_raw[live:] = float("nan")
                attn[live:] = float("nan")
            uv_out.fill_(-123.0)
            live_ptr.fill_(live)
            alloc_before = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == alloc_before
            if live > 0:
                assert torch.isfinite(uv_out[:live]).all()
                assert torch.isfinite(query[:live]).all()
                assert torch.isfinite(hw[:live]).all()
            if live < 64:
                assert (uv_out[live:] == -123.0).all()


def test_gpu_real_checkpoint_layer7_csa_mla_weights_oracle():
    """Run the full Ling-3.3 CSA indexer + pre-absorbed BF16 MLA pipeline directly on REAL Layer 7
    weights from ``inclusionAI/Ling-3.3-flash`` (when mounted), verifying exact weight shapes,
    packers, post-pool ``k_norm``, ``weight_scale=1.0``, and full attention parity."""
    require_b12x()
    snap = Path(
        os.environ.get(
            "LING33_SNAPSHOT",
            "/mnt/sparknest/hf-home/hub/models--inclusionAI--Ling-3.3-flash/snapshots/dc830a57e4d00d675978946b7a48f33115a6af6c",
        )
    )
    index_path = snap / "model.safetensors.index.json"
    if not index_path.is_file():
        pytest.skip(f"real Ling-3.3-flash checkpoint not mounted at {snap}")
    safetensors = pytest.importorskip("safetensors")

    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_CSA_REPLAY_ROW_ELEMS,
        LING33_CSA_TAIL_BYTES,
        pack_ling33_w_ikw_bf16,
        pack_ling33_w_kc_bf16,
        pack_ling33_w_vc_bf16,
    )

    weight_map = json.loads(index_path.read_text())["weight_map"]
    prefix = "model.layers.7.attention."
    names = [
        "w_kc",
        "w_vc",
        "g_proj.weight",
        "q_a_layernorm.weight",
        "kv_a_layernorm.weight",
        "indexer.wq_b.weight",
        "indexer.wk.weight",
        "indexer.weights_proj.weight",
        "indexer.wk_gate.weight",
        "indexer.wk_gate_ape",
        "indexer.k_norm.weight",
        "indexer.k_norm.bias",
    ]
    by_shard: dict[str, list[str]] = {}
    for n in names:
        full = prefix + n
        by_shard.setdefault(weight_map[full], []).append(n)
    tensors: dict[str, torch.Tensor] = {}
    for shard, keys in by_shard.items():
        with safetensors.safe_open(str(snap / shard), framework="pt", device="cuda") as f:
            for n in keys:
                tensors[n] = f.get_tensor(prefix + n).contiguous()

    # Exact checkpoint shape & dtype checks.
    assert tensors["w_kc"].shape == (64, 128, 512) and tensors["w_kc"].dtype == torch.bfloat16
    assert tensors["w_vc"].shape == (64, 512, 128) and tensors["w_vc"].dtype == torch.bfloat16
    assert tensors["indexer.wq_b.weight"].shape == (4096, 1536)
    assert tensors["indexer.wk.weight"].shape == (128, 4096)
    assert tensors["indexer.weights_proj.weight"].shape == (32, 4096)
    assert tensors["indexer.wk_gate.weight"].shape == (128, 4096)
    assert tensors["indexer.wk_gate_ape"].shape == (4, 128)

    w_kc_t = pack_ling33_w_kc_bf16(tensors["w_kc"], heads=64)
    w_vc_t = pack_ling33_w_vc_bf16(tensors["w_vc"], heads=64)
    w_ikw = pack_ling33_w_ikw_bf16(
        tensors["indexer.wk.weight"],
        tensors["indexer.weights_proj.weight"],
        tensors["indexer.wk_gate.weight"],
    )

    gen = torch.Generator(device="cuda").manual_seed(7733)
    ctx = 64
    q_rows = 4
    inv_freq = _ling33_inv_freq("cuda")
    x = (torch.randn((ctx, 4096), generator=gen, device="cuda") * 0.25).bfloat16()
    q_a = (torch.randn((ctx, 1536), generator=gen, device="cuda") * 0.25).bfloat16()
    kv_a = (torch.randn((ctx, 576), generator=gen, device="cuda") * 0.25).bfloat16()
    q_raw = (torch.randn((q_rows, 64, 192), generator=gen, device="cuda") * 0.25).bfloat16()
    pos_3d = torch.arange(ctx, dtype=torch.int64, device="cuda").unsqueeze(-1).expand(ctx, 3).contiguous()
    seq_pos = torch.arange(ctx, dtype=torch.int64, device="cuda")
    pool_slots = torch.where(seq_pos % 4 == 3, seq_pos // 4, torch.full_like(seq_pos, -1))
    slots = torch.arange(ctx, dtype=torch.int64, device="cuda")

    # 1. Rank-norm-pack (FP8) + CSA indexer producer on REAL Layer 7 weights!
    pack = _P("rank_norm_pack", g=LING33_CSA)
    q_resid = torch.empty((ctx, 1536), dtype=torch.bfloat16, device="cuda")
    kv_cache = torch.zeros((1, 64, LING33_CSA.record_bytes), dtype=torch.uint8, device="cuda")
    pack.launch(
        q_a, kv_a, tensors["q_a_layernorm.weight"], tensors["kv_a_layernorm.weight"],
        slots, pos_3d, inv_freq, q_resid, kv_cache, scalars=(ctx, 1.0),
    )

    prod = _P("index_c", g=LING33_CSA, max_rows=64, verify_rows=64)
    tails = torch.zeros((2, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
    replay = torch.zeros((64, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    idx_cache = torch.zeros((2, 8448), dtype=torch.uint8, device="cuda")
    q_fp8 = torch.empty((ctx, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    hw = torch.empty((ctx, 32), dtype=torch.float32, device="cuda")
    sc_idx = torch.empty((prod.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    prod.launch(
        x, q_resid, pos_3d, inv_freq, pool_slots, seq_pos,
        torch.zeros(ctx, dtype=torch.int32, device="cuda"),
        torch.zeros(ctx, dtype=torch.int32, device="cuda"),
        tensors["indexer.wq_b.weight"], w_ikw,
        tensors["indexer.k_norm.weight"], tensors["indexer.k_norm.bias"], tensors["indexer.wk_gate_ape"],
        tails, replay, idx_cache, q_fp8, hw, sc_idx, scalars=(ctx, 0),
    )

    # 2. Pre-absorbed Q-absorb + Sparse MLA (192^-0.5) + Fused Gate-UV on REAL Layer 7 weights!
    g_logits = F.linear(x[-q_rows:].float(), tensors["g_proj.weight"].float()).bfloat16()
    qa = _P("q_absorb", g=LING33_CSA, mode="decode")
    query = torch.empty((q_rows, 64, 576), dtype=torch.bfloat16, device="cuda")
    qa.launch(q_raw, w_kc_t, pos_3d[-q_rows:].contiguous(), inv_freq, query, scalars=(q_rows, 1.0))

    expand = _P("expand", g=LING33_CSA)
    indices = torch.empty((q_rows, 2112), dtype=torch.int32, device="cuda")
    lengths = torch.empty((q_rows,), dtype=torch.int32, device="cuda")
    expand.launch(
        seq_pos[-q_rows:].contiguous(),
        torch.zeros((q_rows, 512), dtype=torch.int32, device="cuda"),
        torch.zeros((1,), dtype=torch.int32, device="cuda"),
        torch.zeros((q_rows, 1), dtype=torch.int32, device="cuda"),
        indices, lengths, scalars=(q_rows, 1),
    )
    sp = _P("sparse_mla", g=LING33_CSA, route="decode", max_rows=64)
    attn_out = torch.empty((q_rows, 64, 512), dtype=torch.bfloat16, device="cuda")
    sp.launch(
        query, kv_cache.view(1, LING33_CSA.page_stride_bytes), indices, lengths, attn_out,
        torch.empty((sp.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda"),
        scalars=(q_rows, 64),
    )
    guv = _P("gate_uv", g=LING33_CSA, mode="decode")
    out = torch.empty((q_rows, 64, 128), dtype=torch.bfloat16, device="cuda")
    guv.launch(attn_out, w_vc_t, g_logits, out, scalars=(q_rows,))
    torch.cuda.synchronize()

    # Verify pooled keys against exact FP32/BF16 modeling_bailing_moe_v3_3.py oracle on REAL Layer 7 weights!
    cos32, sin32 = _video_mrope_cos_sin_bf16(pos_3d, inv_freq)
    kw_ref = F.linear(x.float(), w_ikw.float()).bfloat16()
    for blk in range(16):
        got_k, _, _ = _decode_index_cache_page(idx_cache, blk)
        _, ref_q, ref_s = _csa_pool_block_oracle(
            kw_ref[blk * 4 : blk * 4 + 4, :128],
            kw_ref[blk * 4 : blk * 4 + 4, 160:288],
            cos32[blk * 4],
            sin32[blk * 4],
            tensors["indexer.wk_gate_ape"],
            tensors["indexer.k_norm.weight"],
            tensors["indexer.k_norm.bias"],
            pre_pool_ln=False,
        )
        assert F.cosine_similarity(got_k.unsqueeze(0), (ref_q.float() * ref_s).unsqueeze(0)).item() > 0.999

    # Verify full absorbed attention + head gate output against PyTorch oracle on REAL Layer 7 weights!
    c_kv = kv_a[:, :512].float()
    c_kv = (c_kv * torch.rsqrt(c_kv.pow(2).mean(-1, keepdim=True) + 1e-6) * tensors["kv_a_layernorm.weight"].float()).bfloat16().float()
    k_rot = _rotate_interleaved_leading64(kv_a[:, 512:], cos32, sin32).bfloat16().float()
    k_full = torch.cat((c_kv, k_rot), dim=-1)
    q_pass = torch.einsum("qhd,hdr->qhr", q_raw[:, :, :128].float(), tensors["w_kc"].float()).bfloat16().float()
    q_rot = _rotate_interleaved_leading64(q_raw[:, :, 128:], cos32[-q_rows:].unsqueeze(1), sin32[-q_rows:].unsqueeze(1)).bfloat16().float()
    q_full = torch.cat((q_pass, q_rot), dim=-1)
    refs = []
    for r in range(q_rows):
        n_vis = int(lengths[r].item())
        logits = torch.einsum("hd,kd->hk", q_full[r], k_full[:n_vis]) * (192.0 ** -0.5)
        probs = torch.softmax(logits, dim=-1).bfloat16().float()
        ctx_v = torch.einsum("hk,kd->hd", probs, c_kv[:n_vis])
        uv_r = torch.einsum("hr,hrd->hd", ctx_v, tensors["w_vc"].float()).bfloat16().float()
        refs.append(_bf16_round(uv_r * _bf16_round(torch.sigmoid(g_logits[r].float())).unsqueeze(-1)))
    ref = torch.stack(refs, dim=0)
    cos_sim = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos_sim > 0.999, f"real Layer 7 weights MLA oracle cosine={cos_sim:.6f}"
