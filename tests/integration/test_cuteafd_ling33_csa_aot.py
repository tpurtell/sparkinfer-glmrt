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
import zlib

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

    # Default verify_rows for compile_ling33_index_producer_c_aot tracks max(64, min(max_rows, 128)).
    captured: dict[int, tuple[dict, tuple]] = {}
    orig_compile = m.compile_program

    def _capture(launch, **kw):
        captured[kw["geometry"]["max_rows"]] = (kw["geometry"], kw["operands"])
        return kw["geometry"]

    m.compile_program = _capture
    try:
        for mr, expect_rr in ((64, 64), (128, 128), (4096, 128)):
            geom = m.compile_ling33_index_producer_c_aot(g, max_rows=mr)
            assert geom["replay_rows"] == expect_rr
            replay_op = next(o for o in captured[mr][1] if o.name == "replay")
            assert replay_op.shape == f"[{expect_rr},320]"
    finally:
        m.compile_program = orig_compile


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
    for SM120 (188 SMs / 128 MiB L2 vs 170 SMs / 96 MiB L2) and SM121 (aarch64), with NO
    ``--sparse-mla-sm-count`` override, verifying:
    1. Valid ELF64 host machine & embedded CUDA device arch flags.
    2. Validated C ABI headers.
    3. Non-BMS ``sparse_mla_decode`` emits explicit SM120 ``_sm170`` and ``_sm188`` card plans
       (matching ``export_b12x_dsv4_aot.py:5076``) rather than baking the build host's SM count.
    4. Byte-identical ``.o`` SHA-256 across SM120 188-SM/128MiB and 170-SM/96MiB build targets
       for EVERY exported object (including both ``fp8`` decode card plans and BMS ``i4m``!).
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
        "ling33_sparse_mla_decode_h64_fp8_m64_live",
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
        (out_188, ["--arch", "120", "--sm-count", "188", "--l2-bytes", str(128 << 20)]),
        (out_170, ["--arch", "120", "--sm-count", "170", "--l2-bytes", str(96 << 20)]),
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

    assert set(r188) == set(r170)
    # Non-BMS fp8 sparse_mla_decode expands into explicit _sm170 and _sm188 card plans on SM120.
    assert "ling33_sparse_mla_decode_h64_fp8_m64_live_sm170" in r188
    assert "ling33_sparse_mla_decode_h64_fp8_m64_live_sm188" in r188
    assert r188["ling33_sparse_mla_decode_h64_fp8_m64_live_sm170"]["geometry"]["decode_buckets"] == [
        [1, 33, 1], [8, 5, 7], [64, 1, 33],
    ]
    assert r188["ling33_sparse_mla_decode_h64_fp8_m64_live_sm188"]["geometry"]["decode_buckets"] == [
        [1, 33, 1], [8, 17, 2], [64, 2, 17],
    ]
    assert (
        r188["ling33_sparse_mla_decode_h64_fp8_m64_live_sm170"]["object_sha256"]
        != r188["ling33_sparse_mla_decode_h64_fp8_m64_live_sm188"]["object_sha256"]
    )
    # Every single SM120 object (both card plans + all card-independent programs incl. BMS i4m)
    # must be 100% byte-identical whether built on a 188-SM/128MiB or 170-SM/96MiB host!
    for label in r188:
        assert r188[label]["object_sha256"] == r170[label]["object_sha256"], (
            f"{label}: SM120 188-SM/128MiB vs 170-SM/96MiB objects differ — baked host SM or L2!"
        )
        base = r188[label]["base_program"]
        assert r188[label]["abi"] == r121[base]["abi"], f"{label}: SM120 vs SM121 ABI mismatch"


# ---------------------------------------------------------------------------
# Part B: GPU Verification Suite (Oracle, Rollbacks, 8 KV Modes, Big-PID, Graphs)
# ---------------------------------------------------------------------------


def _P(kind: str, **kw):
    key = (kind, tuple(sorted(kw.items())))
    if key not in _GPU_CACHE:
        from b12x.integration.cuteafd import ling33_csa as m
        from b12x.integration.cuteafd.glm_ffn import compile_glm_norm_aot
        from b12x.integration.cuteafd.ling3_kda import compile_ling3_kda_core_aot
        from b12x.integration.cuteafd.pointwise import compile_head_gate_aot

        table = {
            "index_c": m.compile_ling33_index_producer_c_aot,
            "commit_c": m.compile_ling33_kda_commit_c_aot,
            "topk": m.compile_ling33_index_topk_aot,
            "expand": m.compile_ling33_index_expand_aot,
            "rank_norm_pack": m.compile_ling33_mla_rank_norm_pack_aot,
            "bms_open_write": m.compile_ling33_mla_bms_open_write_aot,
            "bms_seal": m.compile_ling33_mla_bms_seal_aot,
            "bms_seal_from": m.compile_ling33_mla_bms_seal_from_launch_rows_aot,
            "q_absorb": m.compile_ling33_mla_q_absorb_bf16_aot,
            "uv": m.compile_ling33_mla_uv_bf16_aot,
            "gate_uv": m.compile_ling33_mla_gate_uv_bf16_aot,
            "sparse_mla": m.compile_ling33_sparse_mla_aot,
            "add_rmsnorm": m.compile_ling33_add_rmsnorm_aot,
            "glm_norm": compile_glm_norm_aot,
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
    """Verify exported ``ling33_index_producer_c`` against exact ``modeling_bailing_moe_v3_3.py``
    math, plus decisive switch separation against:
    - GLM-5.3-Flash pre-pool LayerNorm (must diverge)
    - GLM-5.3-Flash ``32^-0.5 * 128^-0.5`` weight_scale (must diverge)
    - Multimodal 3D ``video_rope [8,12,12]`` with large & negative centred H/W positions.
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
    # Vary per-token norms and DC offsets inside each 4-token block (as in real transformer
    # activations) so post-pool LayerNorm vs GLM-5.3-Flash pre-pool LayerNorm diverge decisively.
    token_scales = torch.tensor([0.2, 2.8, 0.4, 2.1], device="cuda").repeat(3).unsqueeze(-1)
    token_shifts = torch.tensor([0.9, -0.7, 0.1, 0.5], device="cuda").repeat(3).unsqueeze(-1)
    x = ((torch.randn((rows, 4096), generator=gen, device="cuda") * 0.4) * token_scales + token_shifts).bfloat16()
    q_resid = (torch.randn((rows, 1536), generator=gen, device="cuda") * 0.7).bfloat16()
    iq = F.linear(q_resid.float(), w["w_iq"].float()).bfloat16().view(rows, 32, 128)
    kw = F.linear(x.float(), w["w_ikw"].float()).bfloat16()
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

    prog = _P("index_c", g=LING33_CSA, max_rows=64)
    tails = torch.zeros((4, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
    replay = torch.zeros((64, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((4, 8448), dtype=torch.uint8, device="cuda")
    q_fp8 = torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    hw = torch.empty((rows, 32), dtype=torch.float32, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")

    prog.launch(
        x, q_resid, pos_3d, inv_freq, pool_slots, seq_pos, kda_slots, seq_first,
        w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
        tails, replay, cache, q_fp8, hw, scratch,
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
        # Allow rare 1-ULP E4M3 boundary ties from BF16 MMA accumulation / FMA vs eager FP32 matmul.
        got_u8 = q_fp8[r].view(torch.uint8).to(torch.int32)
        ref_u8 = ref_q_fp8.view(torch.uint8).to(torch.int32)
        diff_mask = got_u8 != ref_u8
        byte_diffs = int(diff_mask.sum().item())
        assert byte_diffs <= 64, f"row {r}: unexpected E4M3 mismatches {byte_diffs}/4096"
        if byte_diffs > 0:
            def _e4m3_ord(u: torch.Tensor) -> torch.Tensor:
                mag = u & 0x7F
                return torch.where((u & 0x80) != 0, -mag, mag)
            ulp_err = (_e4m3_ord(got_u8[diff_mask]) - _e4m3_ord(ref_u8[diff_mask])).abs().max().item()
            assert ulp_err <= 1, f"row {r}: E4M3 mismatch exceeds 1 ULP (max {ulp_err} ULPs)"
        q_cos = F.cosine_similarity(got_q_f32.flatten(), ref_q_f32.flatten(), dim=0).item()
        assert q_cos > 0.9995, f"row {r}: Q M-RoPE oracle cosine={q_cos}"
        # Verify leading-64 M-RoPE rotates clearly on non-zero positions while trailing-64 stays unrotated!
        tail_cos = F.cosine_similarity(got_q_f32[:, 64:].flatten(), iq[r, :, 64:].float().flatten(), dim=0).item()
        assert tail_cos > 0.999, f"row {r}: trailing 64 channels should be unrotated, got cos={tail_cos}"
        if r >= 1:
            lead_unrot_cos = F.cosine_similarity(got_q_f32[:, :64].flatten(), iq[r, :, :64].float().flatten(), dim=0).item()
            assert lead_unrot_cos < 0.9, f"row {r}: expected clear leading-64 M-RoPE rotation, got {lead_unrot_cos}"
        ref_hw = kw[r, 128:160].float() * 1.0 * ref_q_scale
        assert torch.allclose(hw[r], ref_hw, atol=2e-3, rtol=2e-3)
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
    equality of:
    - CSA ``tails [slots, 1680]``, accepted ``index_cache`` pools (verified BEFORE follow-up,
      with NO ``copy_()`` mask!), follow-up overwritten pools, ``q_fp8``, and ``head_weights``
    - KDA ``state``, ``conv_state``, and outputs via real ``ling33_kda_core (spec=1)`` ->
      ``ling33_kda_commit_c`` vs single-token serial ``ling33_kda_core (spec=0)``.
    """
    require_b12x()
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_CSA_REPLAY_ROW_ELEMS,
        LING33_CSA_TAIL_BYTES,
    )
    from b12x.integration.cuteafd.ling3_kda import LING3_KDA

    inv_freq = _ling33_inv_freq("cuda")
    prod = _P("index_c", g=LING33_CSA, max_rows=cap, verify_rows=cap)
    kda = _P("kda_fast", g=LING3_KDA, max_rows=cap, decode=True, state_dtype=state_dtype)
    commit = _P("commit_c", g=LING3_KDA, state_dtype=state_dtype, replay_rows=cap)

    # 4 concurrent requests starting at positions straddling the 64-pool (256-token) page boundary:
    # req 0: starts at 252 (mod4=0, pool 63 starts right here)
    # req 1: starts at 253 (mod4=1, held=1 in pool 63)
    # req 2: starts at 254 (mod4=2, held=2 in pool 63 -> crosses 4-token pool AND 64-pool page!)
    # req 3: starts at 255 (mod4=3, held=3 in pool 63 -> completes pool 63 on token 0, opens page 1!)
    init_lens = [252, 253, 254, 255]
    verify_len = 7  # crosses TWO 4-token pool boundaries AND the 64-pool page boundary!
    followup_len = verify_len + 4  # guarantees follow-up overwrites every rejected speculative pool!
    slots_n = 8
    pages_per_seq = 4
    total_pages = len(init_lens) * pages_per_seq
    d, kda_heads = LING3_KDA.kda_width, LING3_KDA.kda_heads
    kda_rec = kda_replay_layout(kda_heads, 3 * d, cap)[2]
    state_word = torch.int16 if state_dtype == "bfloat16" else torch.int32

    gen = torch.Generator(device="cuda").manual_seed(7777 + cap)

    # 2 independent KDA layers + 2 independent CSA layers, and mixed per-request `keep` counts
    # across the 4 concurrent requests covering every keep in 0..=verify_len!
    num_layers = 2
    w_layers = [_make_csa_weights(2000 + cap + l * 31) for l in range(num_layers)]
    kda_weights_layers = []
    for l in range(num_layers):
        kda_weights_layers.append(
            (
                (torch.randn((3 * d, 4), generator=gen, device="cuda") * 0.2).float(),
                torch.log(torch.rand((kda_heads,), generator=gen, device="cuda") * 15.0 + 1.0).float(),
                (torch.randn((d,), generator=gen, device="cuda") * 0.2).float(),
                (1.0 + torch.randn((128,), generator=gen, device="cuda") * 0.1).bfloat16(),
            )
        )

    # Generate deterministic per-request CSA + KDA token streams with distinct multimodal 3D anchors!
    seq_streams = []
    kda_streams = []
    for s_idx, base_len in enumerate(init_lens):
        total_toks = base_len + verify_len + followup_len + 4
        x_seq = (torch.randn((total_toks, 4096), generator=gen, device="cuda") * 0.15).bfloat16()
        q_seq = (torch.randn((total_toks, 1536), generator=gen, device="cuda") * 0.15).bfloat16()
        t_axis = torch.arange(total_toks, dtype=torch.int64, device="cuda") + s_idx * 17
        h_axis = (torch.arange(total_toks, dtype=torch.int64, device="cuda") % 19) - 9 + s_idx * 3
        w_axis = (torch.arange(total_toks, dtype=torch.int64, device="cuda") % 13) - 6 - s_idx * 2
        p3d_seq = torch.stack((t_axis, h_axis, w_axis), dim=-1)
        seq_streams.append((x_seq, q_seq, p3d_seq))
        kda_streams.append(
            [
                (
                    (torch.randn((verify_len, d), generator=gen, device="cuda") * 0.3).bfloat16(),
                    (torch.randn((verify_len, d), generator=gen, device="cuda") * 0.3).bfloat16(),
                    (torch.randn((verify_len, d), generator=gen, device="cuda") * 0.3).bfloat16(),
                    (torch.randn((verify_len, d), generator=gen, device="cuda") * 0.3).bfloat16(),
                    (torch.randn((verify_len, d), generator=gen, device="cuda") * 0.3).bfloat16(),
                    (torch.randn((verify_len, kda_heads), generator=gen, device="cuda") * 0.3).bfloat16(),
                )
                for _ in range(num_layers)
            ]
        )

    def _pool_slot(s_idx: int, pos: int) -> int:
        if pos % 4 != 3:
            return -1
        logical_pool = pos // 4
        # Deliberately map logical pool pages non-contiguously across physical pages!
        phys_page = ((s_idx * pages_per_seq) + (logical_pool // 64) * 3) % total_pages
        return phys_page * 64 + (logical_pool % 64)

    def _assert_pool_equal(cache_a: torch.Tensor, cache_b: torch.Tensor, pool_slot: int, msg: str):
        pg, prow = pool_slot // 64, pool_slot % 64
        assert torch.equal(
            cache_a[pg, prow * 128 : (prow + 1) * 128],
            cache_b[pg, prow * 128 : (prow + 1) * 128],
        ), f"{msg}: E4M3 bytes differ at pool_slot={pool_slot}"
        assert torch.equal(
            cache_a[pg, 64 * 128 + prow * 4 : 64 * 128 + (prow + 1) * 4],
            cache_b[pg, 64 * 128 + prow * 4 : 64 * 128 + (prow + 1) * 4],
        ), f"{msg}: FP32 scale differs at pool_slot={pool_slot}"

    prod_scratch = torch.empty((prod.scratch_bytes(cap)["scratch"],), dtype=torch.uint8, device="cuda")
    kda_scratch = torch.empty((kda.scratch_bytes(cap)["scratch"],), dtype=torch.uint8, device="cuda")
    replay_tmp = torch.zeros((cap, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    kda_rep_tmp = torch.zeros((kda_rec // 4,), dtype=torch.float32, device="cuda")

    def _run_plain_tokens(layer_idx, tails, cache, seq_idx, start_p, count):
        """Run single-token serial CSA decode on ``layer_idx`` as exact ground truth."""
        x_seq, q_seq, p3d_seq = seq_streams[seq_idx]
        wl = w_layers[layer_idx]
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
                wl["w_iq"], wl["w_ikw"], wl["k_norm_w"], wl["k_norm_b"], wl["ape"],
                tails, replay_tmp, cache, q_f, hw, prod_scratch, scalars=(1, 0),
            )
            q_out.append(q_f)
            hw_out.append(hw)
        return torch.cat(q_out, dim=0), torch.cat(hw_out, dim=0)

    def _run_plain_kda_tokens(layer_idx, conv_st, rec_st, seq_idx, count):
        """Run single-token serial KDA decode on ``layer_idx`` as exact ground truth."""
        qk, kk, vk, dk, gk, bk = kda_streams[seq_idx][layer_idx]
        cw, al, dtb, on = kda_weights_layers[layer_idx]
        outs = []
        slot1 = torch.tensor([seq_idx], dtype=torch.int32, device="cuda")
        first1 = torch.tensor([0], dtype=torch.int32, device="cuda")
        for i in range(count):
            o = torch.empty((1, d), dtype=torch.bfloat16, device="cuda")
            kda.launch(
                qk[i : i + 1], kk[i : i + 1], vk[i : i + 1], dk[i : i + 1], gk[i : i + 1], bk[i : i + 1],
                cw, al, dtb, on, conv_st, rec_st, slot1, first1, o, kda_rep_tmp, kda_scratch,
                scalars=(1, 0),
            )
            outs.append(o)
        return torch.cat(outs, dim=0) if outs else None

    # Test mixed per-request keeps AND edge-case uniform keeps across 2 KDA + 2 CSA layers!
    keep_schedules = [
        [0, 0, 0, 0],
        [7, 7, 7, 7],
        [0, 1, 4, 7],
        [7, 4, 2, 0],
        [3, 0, 5, 1],
        [2, 6, 3, 5],
        [6, 3, 1, 2],
        [1, 5, 6, 4],
    ]
    for keeps in keep_schedules:
        # Build identical initial pre-verify 2-layer CSA + 2-layer KDA state.
        tails_spec = torch.zeros((num_layers, slots_n, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
        cache_spec = torch.full((num_layers, total_pages, 8448), 0x5A, dtype=torch.uint8, device="cuda")
        for l in range(num_layers):
            for s_idx, base_len in enumerate(init_lens):
                tail_start = base_len - (base_len % 4)
                if base_len > tail_start:
                    _run_plain_tokens(l, tails_spec[l], cache_spec[l], s_idx, tail_start, base_len - tail_start)
        tails_ref = tails_spec.clone()
        cache_ref = cache_spec.clone()

        kda_state_spec = torch.randn((num_layers, slots_n, kda_heads, 128, 128), generator=gen, device="cuda") * 0.2
        if state_dtype == "bfloat16":
            kda_state_spec = kda_state_spec.bfloat16()
        conv_spec = (torch.randn((num_layers, slots_n, 3, 3 * d), generator=gen, device="cuda") * 0.3).bfloat16()
        kda_state_ref = kda_state_spec.clone()
        conv_ref = conv_spec.clone()

        # Run batched speculative verify step (`spec = 1`) for ALL 2 CSA + 2 KDA layers across all 4 requests.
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
        x_cat = torch.cat(xs, dim=0)
        q_cat = torch.cat(qs, dim=0)
        p3d_cat = torch.cat(p3ds, dim=0)
        pools_t = torch.tensor(pools, dtype=torch.int64, device="cuda")
        spos_t = torch.tensor(spos, dtype=torch.int64, device="cuda")
        kslots_t = torch.tensor(kslots, dtype=torch.int32, device="cuda")
        sfirst_t = torch.tensor(sfirst, dtype=torch.int32, device="cuda")

        replay = torch.randint(
            -32768, 32767, (num_layers, cap, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.int16, device="cuda"
        ).view(torch.bfloat16)
        kda_replay = torch.zeros((num_layers, kda_rec // 4), dtype=torch.float32, device="cuda")
        q_spec = torch.empty((num_layers, total_rows, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
        hw_spec = torch.empty((num_layers, total_rows, 32), dtype=torch.float32, device="cuda")
        kda_out_spec = torch.empty((num_layers, total_rows, d), dtype=torch.bfloat16, device="cuda")
        tails_before = tails_spec.clone()

        for l in range(num_layers):
            wl = w_layers[l]
            prod.launch(
                x_cat, q_cat, p3d_cat, inv_freq, pools_t, spos_t, kslots_t, sfirst_t,
                wl["w_iq"], wl["w_ikw"], wl["k_norm_w"], wl["k_norm_b"], wl["ape"],
                tails_spec[l], replay[l], cache_spec[l], q_spec[l], hw_spec[l], prod_scratch,
                scalars=(total_rows, 1),
            )
            cw, al, dtb, on = kda_weights_layers[l]
            kda_q = torch.cat([s[l][0] for s in kda_streams], dim=0)
            kda_k = torch.cat([s[l][1] for s in kda_streams], dim=0)
            kda_v = torch.cat([s[l][2] for s in kda_streams], dim=0)
            kda_d = torch.cat([s[l][3] for s in kda_streams], dim=0)
            kda_g = torch.cat([s[l][4] for s in kda_streams], dim=0)
            kda_b = torch.cat([s[l][5] for s in kda_streams], dim=0)
            kda.launch(
                kda_q, kda_k, kda_v, kda_d, kda_g, kda_b,
                cw, al, dtb, on, conv_spec[l], kda_state_spec[l], kslots_t, sfirst_t,
                kda_out_spec[l], kda_replay[l], kda_scratch, scalars=(total_rows, 1),
            )
        torch.cuda.synchronize()
        # Speculative step MUST NOT mutate tails, KDA state, or KDA conv_state on ANY layer!
        assert torch.equal(tails_spec, tails_before)
        assert torch.equal(kda_state_spec.view(state_word), kda_state_ref.view(state_word))
        assert torch.equal(conv_spec.view(torch.int16), conv_ref.view(torch.int16))

        # Commit heterogeneous `keeps` rows in ONE launch across 2 KDA layers + 2 CSA layers!
        tables = torch.tensor(
            [[0, 1, 2, 3], first_offsets, keeps], dtype=torch.int32, device="cuda"
        )
        commit.launch(
            kda_state_spec, conv_spec, kda_replay, tables, tails_spec, replay,
            scalars=(4, num_layers, slots_n, num_layers),
        )
        torch.cuda.synchronize()

        # Run serial reference for exact per-request `keeps[s_idx]` tokens on BOTH layers of CSA and KDA.
        for l in range(num_layers):
            for s_idx, base_len in enumerate(init_lens):
                keep = keeps[s_idx]
                if keep > 0:
                    q_r, hw_r = _run_plain_tokens(l, tails_ref[l], cache_ref[l], s_idx, base_len, keep)
                    kda_o_r = _run_plain_kda_tokens(l, conv_ref[l], kda_state_ref[l], s_idx, keep)
                    f0 = first_offsets[s_idx]
                    assert torch.equal(q_spec[l, f0 : f0 + keep].view(torch.uint8), q_r.view(torch.uint8))
                    assert torch.equal(hw_spec[l, f0 : f0 + keep].view(torch.int32), hw_r.view(torch.int32))
                    assert torch.equal(kda_out_spec[l, f0 : f0 + keep].view(torch.int16), kda_o_r.view(torch.int16))
        torch.cuda.synchronize()

        # Assert BIT-EXACT 2-layer KDA state + conv_state + CSA tails AND every accepted CSA pool BEFORE follow-up!
        assert torch.equal(kda_state_spec.view(state_word), kda_state_ref.view(state_word)), f"KDA state mismatch keeps={keeps}"
        assert torch.equal(conv_spec.view(torch.int16), conv_ref.view(torch.int16)), f"KDA conv mismatch keeps={keeps}"
        assert torch.equal(tails_spec, tails_ref), f"CSA tail mismatch after rollback keeps={keeps}"
        for l in range(num_layers):
            for s_idx, base_len in enumerate(init_lens):
                for p in range(base_len, base_len + keeps[s_idx]):
                    ps = _pool_slot(s_idx, p)
                    if ps >= 0:
                        _assert_pool_equal(cache_spec[l], cache_ref[l], ps, f"accepted verify pool l={l} keeps={keeps} seq={s_idx} pos={p}")

        # NO cache_spec.copy_(cache_ref)! Run `followup_len` plain tokens on BOTH worlds & BOTH layers so
        # follow-up tokens consume the committed 1,680 B tails AND overwrite every rejected speculative pool!
        for l in range(num_layers):
            for s_idx, base_len in enumerate(init_lens):
                keep = keeps[s_idx]
                _run_plain_tokens(l, tails_spec[l], cache_spec[l], s_idx, base_len + keep, followup_len)
                _run_plain_tokens(l, tails_ref[l], cache_ref[l], s_idx, base_len + keep, followup_len)
        torch.cuda.synchronize()
        assert torch.equal(tails_spec, tails_ref), f"post-followup tail mismatch (keeps={keeps})"
        assert torch.equal(cache_spec, cache_ref), f"post-followup full 2-layer index_cache mismatch (keeps={keeps})"


def test_gpu_csa_e4m3_topk_recall_vs_fp32_oracle_8k():
    """Day-1 CSA Precision Gate (RFC R2 §5.2): verify E4M3 ``ling33_index_topk`` at the EXACT
    exported ``max_pages=16384`` capacity (decode m64, m64_live, m128, m128_live with 32,768
    supertile + distinct per-row page-table permutations, and prefill m4096 with 512-wide scorer)
    against exact FP32 ``BailingCSAIndexer.forward`` at 8K context (2,048 pools) PLUS decisive
    separation against wrong GLM-5.3-Flash pre-pool LayerNorm order."""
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
    exported_max_pages = 16384

    # Structured low-rank + noise activations with block-varying token norms so top-512
    # retrieval is strongly informative and post-pool vs pre-pool LN separates decisively.
    basis = torch.randn((64, 4096), generator=gen, device="cuda") * 0.12
    mix = torch.randn((ctx_tokens // 16, 64), generator=gen, device="cuda").repeat_interleave(16, dim=0)
    blk_scales = torch.tensor([0.2, 2.6, 0.35, 1.8], device="cuda").repeat(num_pools).unsqueeze(-1)
    x = (((mix @ basis) + torch.randn((ctx_tokens, 4096), generator=gen, device="cuda") * 0.25) * blk_scales).bfloat16()
    q_resid = (torch.randn((ctx_tokens, 1536), generator=gen, device="cuda") * 0.3).bfloat16()
    pos_3d = torch.arange(ctx_tokens, dtype=torch.int64, device="cuda").unsqueeze(-1).expand(ctx_tokens, 3).contiguous()
    seq_pos = torch.arange(ctx_tokens, dtype=torch.int64, device="cuda")
    pool_slots = torch.where(seq_pos % 4 == 3, seq_pos // 4, torch.full_like(seq_pos, -1))
    kda_slots = torch.zeros(ctx_tokens, dtype=torch.int32, device="cuda")

    prod = _P("index_c", g=LING33_CSA, max_rows=4096, verify_rows=64)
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

    # Query top-512 over all 2048 pools using ALL exported topk routes at exact max_pages=16384:
    # decode m64, decode m64_live, decode m128, decode m128_live (32,768 supertile!), and prefill m4096 (512-wide)!
    q_rows = 8
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    q_tail = q_fp8[-q_rows:].contiguous()
    hw_tail = hw[-q_rows:].contiguous()
    pt_id = torch.arange(num_pages, dtype=torch.int32, device="cuda").unsqueeze(0).expand(q_rows, num_pages).contiguous()
    clens = torch.full((q_rows,), num_pools, dtype=torch.int32, device="cuda")

    tk64 = _P("topk", g=LING33_CSA, max_rows=64, max_pages=exported_max_pages, mode="decode")
    assert tk64.geometry["supertile_tokens"] == 32768
    out_idx = torch.empty((q_rows, 512), dtype=torch.int32, device="cuda")
    sc64 = torch.zeros((tk64.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    tk64_sc = (q_rows, num_pages, num_pages, sms) if tk64.geometry.get("runtime_sm_count") else (q_rows, num_pages, num_pages)
    tk64.launch(q_tail, hw_tail, cache, pt_id, clens, out_idx, sc64, scalars=tk64_sc)

    tk128 = _P("topk", g=LING33_CSA, max_rows=128, max_pages=exported_max_pages, mode="decode")
    assert tk128.geometry["supertile_tokens"] == 32768
    out128 = torch.empty((q_rows, 512), dtype=torch.int32, device="cuda")
    sc128 = torch.zeros((tk128.scratch_bytes(128)["scratch"],), dtype=torch.uint8, device="cuda")
    tk128_sc = (q_rows, num_pages, num_pages, sms) if tk128.geometry.get("runtime_sm_count") else (q_rows, num_pages, num_pages)
    tk128.launch(q_tail, hw_tail, cache, pt_id, clens, out128, sc128, scalars=tk128_sc)

    tk_pre = _P("topk", g=LING33_CSA, max_rows=4096, max_pages=exported_max_pages, mode="prefill")
    out_pre = torch.empty((q_rows, 512), dtype=torch.int32, device="cuda")
    sc_pre = torch.zeros((tk_pre.scratch_bytes(4096)["scratch"],), dtype=torch.uint8, device="cuda")
    pre_sc = (q_rows, num_pages, num_pages, sms) if tk_pre.geometry.get("runtime_sm_count") else (q_rows, num_pages, num_pages)
    tk_pre.launch(q_tail, hw_tail, cache, pt_id[0].contiguous(), clens, out_pre, sc_pre, scalars=pre_sc)
    torch.cuda.synchronize()
    assert torch.equal(out_idx, out128), "ling33_index_topk m64 vs m128 mismatch"
    assert torch.equal(out_idx, out_pre), "ling33_index_topk decode vs prefill_m4096 mismatch"
    del sc_pre

    # Distinct per-row page-table permutations (Review #4965 N3): reading row 0's page table everywhere fails!
    pt_per_row = torch.stack(
        [torch.randperm(num_pages, generator=gen, device="cuda").to(torch.int32) for _ in range(q_rows)], dim=0
    ).contiguous()
    # Restrict each row to only the first 16 pages of its OWN permutation (1,024 pools) so different rows
    # see genuinely disjoint page subsets and must honor their own page_table[row] row!
    sub_pages = 16
    sub_pools = sub_pages * 64
    clens_sub = torch.full((q_rows,), sub_pools, dtype=torch.int32, device="cuda")
    pt_sub = pt_per_row[:, :sub_pages].contiguous()
    out_perm = torch.empty((q_rows, 512), dtype=torch.int32, device="cuda")
    tk64_sub_sc = (q_rows, sub_pages, sub_pages, sms) if tk64.geometry.get("runtime_sm_count") else (q_rows, sub_pages, sub_pages)
    tk64.launch(q_tail, hw_tail, cache, pt_sub, clens_sub, out_perm, sc64, scalars=tk64_sub_sc)
    torch.cuda.synchronize()
    for r in range(q_rows):
        allowed_pages = set(pt_sub[r].cpu().tolist())
        got_pages = set((out_perm[r] // 64).cpu().tolist())
        assert got_pages <= allowed_pages, f"row {r}: topk returned physical pages outside its own page_table row!"
    # Verify per-row results actually differ from row 0's page subset.
    assert not all(set((out_perm[r] // 64).cpu().tolist()) <= set(pt_sub[0].cpu().tolist()) for r in range(1, q_rows))

    # Also exercise decode _live at BOTH m64 and m128 (max_pages=16384) with distinct per-row page tables + sentinel pad!
    for cap in (64, 128):
        tk_live = _P("topk", g=LING33_CSA, max_rows=cap, max_pages=exported_max_pages, mode="decode", live_rows=True)
        q_pad = torch.zeros((cap, 32, 128), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        q_pad[:q_rows] = q_tail
        hw_pad = torch.full((cap, 32), float("nan"), dtype=torch.float32, device="cuda")
        hw_pad[:q_rows] = hw_tail
        pt_pad = torch.zeros((cap, sub_pages), dtype=torch.int32, device="cuda")
        pt_pad[:q_rows] = pt_sub
        cl_pad = torch.zeros((cap,), dtype=torch.int32, device="cuda")
        cl_pad[:q_rows] = clens_sub
        out_live = torch.full((cap, 512), -777, dtype=torch.int32, device="cuda")
        sc_live = torch.zeros((tk_live.scratch_bytes(cap)["scratch"],), dtype=torch.uint8, device="cuda")
        live_ptr = torch.tensor([q_rows], dtype=torch.int32, device="cuda")
        l_sc = (cap, sub_pages, sub_pages, sms) if tk_live.geometry.get("runtime_sm_count") else (cap, sub_pages, sub_pages)
        tk_live.launch(q_pad, hw_pad, cache, pt_pad, cl_pad, out_live, sc_live, live_ptr, scalars=l_sc)
        torch.cuda.synchronize()
        assert torch.equal(out_live[:q_rows], out_perm), f"topk decode m{cap}_live mismatch on per-row page tables"
        assert (out_live[q_rows:] == -777).all(), f"topk decode m{cap}_live touched inactive rows"

    # Exact FP32 reference scores directly from BF16 weights and inputs (post-pool vs wrong pre-pool LN).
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

    # Wrong pre-pool LN order (GLM-5.3-Flash): must separate decisively on top-512 overlap!
    raw_flat = kw_all[:, :128].float()
    rm = raw_flat.mean(dim=-1, keepdim=True)
    rv = ((raw_flat - rm) ** 2).mean(dim=-1, keepdim=True)
    pre_ln = _bf16_round((raw_flat - rm) * torch.rsqrt(rv + 1e-6) * w["k_norm_w"].float() + w["k_norm_b"].float())
    wrong_pooled = _bf16_round((pre_ln.view(num_pools, 4, 128) * probs).sum(dim=1))
    wrong_keys = _rotate_interleaved_leading64(wrong_pooled, cos32[0::4], sin32[0::4])
    wrong_scores = (torch.einsum("qhd,kd->qhk", q_fp32.float(), wrong_keys.float()).relu() * raw_wp.unsqueeze(-1)).sum(dim=1)
    wrong_top = wrong_scores.topk(512, dim=-1).indices

    overlaps, wrong_overlaps = [], []
    for r in range(q_rows):
        got_set = set(out_idx[r].tolist())
        ref_set = set(ref_top[r].tolist())
        overlaps.append(len(got_set & ref_set) / 512.0)
        wrong_overlaps.append(len(set(wrong_top[r].tolist()) & ref_set) / 512.0)
    mean_overlap = sum(overlaps) / len(overlaps)
    mean_wrong = sum(wrong_overlaps) / len(wrong_overlaps)
    assert mean_overlap >= 0.96, f"E4M3 vs FP32 CSA top-512 overlap too low: {mean_overlap:.4f} ({overlaps})"
    assert mean_wrong < 0.85, f"expected decisive post-pool vs pre-pool top-512 separation, got {mean_wrong:.4f}"


def test_gpu_csa_index_expand_sparse_branch_and_topk_to_attention_8k():
    """End-to-end ``producer -> top-k (max_pages=16384) -> index_expand (dense 2051 + sparse
    2052, 2053, 2055, 8191, 8192 + masked -1, + _live) -> sparse_mla`` over distinct per-row
    shuffled ``page_table`` rows and non-contiguous ``pool_logical``, with query-aligned tail
    keys proving the 1..3 open tail slots (``>= 2048``) materially change attention output."""
    require_b12x()
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_CSA_REPLAY_ROW_ELEMS,
        LING33_CSA_TAIL_BYTES,
    )

    gen = torch.Generator(device="cuda").manual_seed(20528192)
    ctx_tokens = 8192
    kv_pages = ctx_tokens // 64  # 128 KV pages
    pool_pages = (ctx_tokens // 4) // 64  # 32 index pool pages (2048 pools)

    # Shuffled non-contiguous physical index-pool pages + DISTINCT per-row KV page_table permutations!
    pool_perm = torch.randperm(pool_pages, generator=gen, device="cuda").to(torch.int32)
    pool_logical = torch.empty(pool_pages, dtype=torch.int32, device="cuda")
    pool_logical[pool_perm.long()] = torch.arange(pool_pages, dtype=torch.int32, device="cuda")

    # Query positions spanning dense boundary, sparse boundaries (tail=0,1,3), 8K, and masked (-1).
    q_positions = torch.tensor([2050, 2051, 2052, 2054, 8190, 8191, -1], dtype=torch.int64, device="cuda")
    n_rows = len(q_positions)
    page_table = torch.stack(
        [torch.randperm(kv_pages, generator=gen, device="cuda").to(torch.int32) for _ in range(n_rows)], dim=0
    ).contiguous()

    # 1. Populate REAL 8K index_cache into shuffled `pool_perm` pages via ling33_index_producer_c_m4096,
    #    then run REAL ling33_index_topk_decode_m64 (max_pages=16384) to obtain `sel_pools`!
    w = _make_csa_weights(205281)
    inv_freq = _ling33_inv_freq("cuda")
    x_idx = (torch.randn((ctx_tokens, 4096), generator=gen, device="cuda") * 0.25).bfloat16()
    qr_idx = (torch.randn((ctx_tokens, 1536), generator=gen, device="cuda") * 0.25).bfloat16()
    pos_all = torch.arange(ctx_tokens, dtype=torch.int64, device="cuda").unsqueeze(-1).expand(ctx_tokens, 3).contiguous()
    seq_all = torch.arange(ctx_tokens, dtype=torch.int64, device="cuda")
    log_pool_id = seq_all // 4
    phys_pool_id = pool_perm[(log_pool_id // 64).long()].to(torch.int64) * 64 + (log_pool_id % 64)
    pool_slots_all = torch.where(seq_all % 4 == 3, phys_pool_id, torch.full_like(seq_all, -1))

    prod = _P("index_c", g=LING33_CSA, max_rows=4096, verify_rows=64)
    idx_cache = torch.zeros((pool_pages, 8448), dtype=torch.uint8, device="cuda")
    idx_tails = torch.zeros((2, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
    idx_rep = torch.zeros((64, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    idx_q8 = torch.empty((ctx_tokens, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    idx_hw = torch.empty((ctx_tokens, 32), dtype=torch.float32, device="cuda")
    idx_sc = torch.empty((prod.scratch_bytes(4096)["scratch"],), dtype=torch.uint8, device="cuda")
    for ch in (0, 4096):
        sl = slice(ch, ch + 4096)
        prod.launch(
            x_idx[sl], qr_idx[sl], pos_all[sl], inv_freq, pool_slots_all[sl], seq_all[sl],
            torch.zeros(4096, dtype=torch.int32, device="cuda"),
            torch.zeros(4096, dtype=torch.int32, device="cuda"),
            w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
            idx_tails, idx_rep, idx_cache, idx_q8[sl], idx_hw[sl], idx_sc, scalars=(4096, 0),
        )

    # Real top-k selection for each query row's visible pools `(pos + 1) // 4`.
    tk64 = _P("topk", g=LING33_CSA, max_rows=64, max_pages=16384, mode="decode")
    tk_sc = torch.zeros((tk64.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    q_pick = torch.clamp(q_positions, min=0).long()
    idx_pt = pool_perm.unsqueeze(0).expand(n_rows, pool_pages).contiguous()
    clens = torch.tensor([max(0, (int(p) + 1) // 4) for p in q_positions.cpu().tolist()], dtype=torch.int32, device="cuda")
    sel_pools = torch.empty((n_rows, 512), dtype=torch.int32, device="cuda")
    tk_scalars = (n_rows, pool_pages, pool_pages, sms) if tk64.geometry.get("runtime_sm_count") else (n_rows, pool_pages, pool_pages)
    tk64.launch(idx_q8[q_pick].contiguous(), idx_hw[q_pick].contiguous(), idx_cache, idx_pt, clens, sel_pools, tk_sc, scalars=tk_scalars)
    torch.cuda.synchronize()
    sel_pools[4, 510] = -1  # also explicitly exercise masked pool slot `s < 0` in sparse branch!

    # 2. Expand top-k physical pools + open tail tokens via ling33_index_expand AND ling33_index_expand_live.
    expand = _P("expand", g=LING33_CSA)
    expand_live = _P("expand", g=LING33_CSA, live_rows=True)
    indices = torch.empty((n_rows, 2112), dtype=torch.int32, device="cuda")
    lengths = torch.empty((n_rows,), dtype=torch.int32, device="cuda")
    expand.launch(q_positions, sel_pools, pool_logical, page_table, indices, lengths, scalars=(n_rows, kv_pages))

    cap = 16
    pos_pad = torch.full((cap,), 8191, dtype=torch.int64, device="cuda")
    pos_pad[:n_rows] = q_positions
    pools_pad = torch.zeros((cap, 512), dtype=torch.int32, device="cuda")
    pools_pad[:n_rows] = sel_pools
    pt_pad = torch.zeros((cap, kv_pages), dtype=torch.int32, device="cuda")
    pt_pad[:n_rows] = page_table
    idx_live = torch.full((cap, 2112), -999, dtype=torch.int32, device="cuda")
    len_live = torch.full((cap,), -999, dtype=torch.int32, device="cuda")
    live_ptr = torch.tensor([n_rows], dtype=torch.int32, device="cuda")
    expand_live.launch(pos_pad, pools_pad, pool_logical, pt_pad, idx_live, len_live, live_ptr, scalars=(cap, kv_pages))
    torch.cuda.synchronize()

    assert torch.equal(idx_live[:n_rows], indices)
    assert torch.equal(len_live[:n_rows], lengths)
    assert (idx_live[n_rows:] == -999).all()
    assert (len_live[n_rows:] == -999).all()

    # Independent CPU reference verification of EVERY SINGLE ONE of the 7 * 2112 slots
    # using each row's OWN distinct page_table[r] permutation!
    pl_cpu = pool_logical.cpu().tolist()
    pt_cpu = page_table.cpu().tolist()
    sp_cpu = sel_pools.cpu().tolist()
    idx_cpu = indices.cpu().tolist()
    len_cpu = lengths.cpu().tolist()
    expected_lengths = [2051, 2048, 2049, 2051, 2051, 2048, 0]
    assert len_cpu == expected_lengths, f"unexpected expanded lengths: {len_cpu} != {expected_lengths}"

    for r, pos in enumerate(q_positions.cpu().tolist()):
        ref_row = [-1] * 2112
        kp_r = pt_cpu[r]
        count = max(0, pos + 1)
        if count <= 2051:
            for i in range(count):
                ref_row[i] = kp_r[i // 64] * 64 + (i % 64)
        else:
            for j in range(512):
                s = sp_cpu[r][j]
                if s >= 0:
                    log_pool = pl_cpu[s // 64] * 64 + (s % 64)
                    for e in range(4):
                        tok = log_pool * 4 + e
                        ref_row[j * 4 + e] = kp_r[tok // 64] * 64 + (tok % 64)
            tail_start = (count // 4) * 4
            for t in range(count - tail_start):
                tok = tail_start + t
                ref_row[2048 + t] = kp_r[tok // 64] * 64 + (tok % 64)
        assert idx_cpu[r] == ref_row, f"row {r} (pos={pos}) index_expand mismatch vs per-row page_table reference"

    # 3. Populate 8K physical KV cache, build `k_phys` FIRST, then construct queries aligned with
    #    each row's last visible token (`0.35 * k_last_visible`) so dropping the 1..3 open tail slots
    #    (slots >= 2048) causes cosine to collapse (< 0.70)!
    g_fp8 = LING33_CSA
    pack = _P("rank_norm_pack", g=g_fp8)
    kv_cache = torch.zeros((kv_pages, 64, g_fp8.record_bytes), dtype=torch.uint8, device="cuda")
    q_a = (torch.randn((ctx_tokens, 1536), generator=gen, device="cuda") * 0.3).bfloat16()
    kv_a = (torch.randn((ctx_tokens, 576), generator=gen, device="cuda") * 0.3).bfloat16()
    qn = torch.ones(1536, dtype=torch.bfloat16, device="cuda")
    kvn = torch.ones(512, dtype=torch.bfloat16, device="cuda")
    phys_slots = torch.arange(ctx_tokens, dtype=torch.int64, device="cuda")
    q_resid_tmp = torch.empty((ctx_tokens, 1536), dtype=torch.bfloat16, device="cuda")
    for ch in (0, 4096):
        sl = slice(ch, ch + 4096)
        pack.launch(q_a[sl], kv_a[sl], qn, kvn, phys_slots[sl], pos_all[sl], inv_freq, q_resid_tmp[sl], kv_cache, scalars=(4096, 1.0))

    cos32, sin32 = _video_mrope_cos_sin_bf16(pos_all, inv_freq)
    c_kv = kv_a[:, :512].float()
    c_kv = (c_kv * torch.rsqrt(c_kv.pow(2).mean(-1, keepdim=True) + 1e-6) * kvn.float()).bfloat16().float()
    k_rot = _rotate_interleaved_leading64(kv_a[:, 512:], cos32, sin32).bfloat16().float()
    k_phys = torch.cat((c_kv, k_rot), dim=-1)  # [8192, 576] indexed directly by physical KV slot

    active_rows = 6
    query_f32 = torch.randn((active_rows, 64, 576), generator=gen, device="cuda") * 0.15
    for r in range(active_rows):
        n_vis = int(lengths[r].item())
        last_phys = int(indices[r, n_vis - 1].item())
        # Align query with the last visible (open-tail) key so its softmax weight dominates!
        query_f32[r] = query_f32[r] + 0.35 * k_phys[last_phys].unsqueeze(0)
    query = query_f32.bfloat16().contiguous()

    kv_u8 = kv_cache.view(torch.uint8).reshape(kv_pages, g_fp8.page_stride_bytes)
    s_dec = _P("sparse_mla", g=g_fp8, route="decode", max_rows=64)
    s_pre = _P("sparse_mla", g=g_fp8, route="prefill", max_rows=64)
    out_dec = torch.empty((active_rows, 64, 512), dtype=torch.bfloat16, device="cuda")
    out_pre = torch.empty((active_rows, 64, 512), dtype=torch.bfloat16, device="cuda")
    s_dec.launch(query, kv_u8, indices[:active_rows].contiguous(), lengths[:active_rows].contiguous(), out_dec, torch.empty((s_dec.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda"), scalars=(active_rows, 64))
    s_pre.launch(query, kv_u8, indices[:active_rows].contiguous(), lengths[:active_rows].contiguous(), out_pre, torch.empty((s_pre.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda"), scalars=(active_rows,))
    torch.cuda.synchronize()

    for r in range(active_rows):
        n_vis = int(lengths[r].item())
        sel = indices[r, :n_vis]
        sel_valid = sel[sel >= 0].long()
        k_sel = k_phys[sel_valid]
        logits = torch.einsum("hd,kd->hk", query[r].float(), k_sel) * (192.0 ** -0.5)
        probs = torch.softmax(logits, dim=-1).bfloat16().float()
        ref_r = torch.einsum("hk,kd->hd", probs, k_sel[:, :512])
        cos_d = F.cosine_similarity(out_dec[r].float().flatten(), ref_r.flatten(), dim=0).item()
        cos_p = F.cosine_similarity(out_pre[r].float().flatten(), ref_r.flatten(), dim=0).item()
        assert cos_d > 0.999, f"row {r} (pos={q_positions[r].item()}): sparse decode cosine={cos_d:.6f}"
        assert cos_p > 0.999, f"row {r} (pos={q_positions[r].item()}): sparse prefill cosine={cos_p:.6f}"

        # Decisive open-tail sensitivity check (Review #4965 I2): for sparse rows with tail > 0
        # (pos=2052, 2054, 8190 -> lengths 2049, 2051, 2051), dropping the 1..3 tail slots >= 2048
        # MUST drop cosine sharply (< 0.70), proving the open tail genuinely contributes!
        pos_val = int(q_positions[r].item())
        if pos_val >= 2051 and n_vis > 2048:
            sel_no_tail = indices[r, :2048]
            k_nt = k_phys[sel_no_tail[sel_no_tail >= 0].long()]
            logits_nt = torch.einsum("hd,kd->hk", query[r].float(), k_nt) * (192.0 ** -0.5)
            probs_nt = torch.softmax(logits_nt, dim=-1).bfloat16().float()
            ref_no_tail = torch.einsum("hk,kd->hd", probs_nt, k_nt[:, :512])
            cos_without_tail = F.cosine_similarity(out_dec[r].float().flatten(), ref_no_tail.flatten(), dim=0).item()
            assert cos_without_tail < 0.70, (
                f"row {r} (pos={pos_val}, len={n_vis}): dropping open tail barely changed cosine ({cos_without_tail:.4f})"
            )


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
    gen = torch.Generator(device="cuda").manual_seed(3300 + (zlib.crc32(kv_fmt.encode()) % 997))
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
    # Rank RMSNorm keeps single rounding bf16(x * inv * w) (mla_norm_round="f32", matching Ling-3.2 L1b #514):
    # measured on real Ling-3.3 dc830a57 across all 9 CSA layers x 2,048 tokens (37,748,736 values, T1 #1391
    # job #37677 @ 0b48910d91): single rounding = 0.16584% rel L2 vs FP32 vs HF double rounding = 0.23459%.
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

        # Also verify live_rows=True twin with NaN-poisoned padding rows matches bit-for-bit (m64 & m128).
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

    # Exercise TP2 ling332_kda_commit_c (m64 & m128, float32 & bfloat16) and chunked prefill m4096!
    if tp == 2:
        from b12x.integration.cuteafd.ling33_csa import LING33_CSA_REPLAY_ROW_ELEMS, LING33_CSA_TAIL_BYTES

        c_tp2 = _P("commit_c", g=g_kda, state_dtype=state_dtype, replay_rows=cap)
        st_sp = torch.randn((slots_n, heads, 128, 128), generator=gen, device="cuda") * 0.2
        if state_dtype == "bfloat16":
            st_sp = st_sp.bfloat16()
        cv_sp = (torch.randn((slots_n, 3, 3 * d), generator=gen, device="cuda") * 0.3).bfloat16()
        st_rf, cv_rf = st_sp.clone(), cv_sp.clone()
        rep_tp2 = torch.zeros((rec_bytes // 4,), dtype=torch.float32, device="cuda")
        o_sp = torch.empty((3, d), dtype=torch.bfloat16, device="cuda")
        o_rf = torch.empty((3, d), dtype=torch.bfloat16, device="cuda")
        sl3 = torch.zeros((3,), dtype=torch.int32, device="cuda")
        sf3 = torch.zeros((3,), dtype=torch.int32, device="cuda")
        fast.launch(q[:3], k[:3], v[:3], decay[:3], gate[:3], beta[:3], conv_w, a_log, dt_bias, o_norm, cv_sp, st_sp, sl3, sf3, o_sp, rep_tp2, sc1, scalars=(3, 1))
        fast.launch(q[:2], k[:2], v[:2], decay[:2], gate[:2], beta[:2], conv_w, a_log, dt_bias, o_norm, cv_rf, st_rf, sl3[:2], sf3[:2], o_rf[:2], rep_tp2, sc1, scalars=(2, 0))
        dummy_t = torch.zeros((1, slots_n, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
        dummy_ir = torch.zeros((1, cap, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
        c_tp2.launch(st_sp.unsqueeze(0), cv_sp.unsqueeze(0), rep_tp2.unsqueeze(0), torch.tensor([[0], [0], [2]], dtype=torch.int32, device="cuda"), dummy_t, dummy_ir, scalars=(1, 1, slots_n, 0))
        torch.cuda.synchronize()
        assert torch.equal(st_sp.view(word), st_rf.view(word))
        assert torch.equal(cv_sp.view(torch.int16), cv_rf.view(torch.int16))

    if cap == 64:
        # Exercise exported chunked prefill ling33{,2}_kda_core_m4096{,_bf16} (single-sequence prefill call)!
        pre_kda = _P("kda_fast", g=g_kda, max_rows=4096, decode=False, state_dtype=state_dtype, chunked_all_rows=True)
        pre_slots = torch.zeros((rows,), dtype=torch.int32, device="cuda")
        pre_first = torch.zeros((rows,), dtype=torch.int32, device="cuda")
        st_p = torch.randn((slots_n, heads, 128, 128), generator=gen, device="cuda") * 0.2
        if state_dtype == "bfloat16":
            st_p = st_p.bfloat16()
        cv_p = (torch.randn((slots_n, 3, 3 * d), generator=gen, device="cuda") * 0.3).bfloat16()
        st_d, cv_d = st_p.clone(), cv_p.clone()
        o_p = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
        o_d = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
        sc_p = torch.empty((pre_kda.scratch_bytes(4096)["scratch"],), dtype=torch.uint8, device="cuda")
        rep_p = torch.zeros((kda_replay_layout(heads, 3 * d, 64)[2] // 4,), dtype=torch.float32, device="cuda")
        pre_kda.launch(q, k, v, decay, gate, beta, conv_w, a_log, dt_bias, o_norm, cv_p, st_p, pre_slots, pre_first, o_p, rep_p, sc_p, scalars=(rows, 0))
        fast.launch(q, k, v, decay, gate, beta, conv_w, a_log, dt_bias, o_norm, cv_d, st_d, pre_slots, pre_first, o_d, rep_p, sc1, scalars=(rows, 0))
        torch.cuda.synchronize()
        assert torch.equal(cv_p.view(torch.int16), cv_d.view(torch.int16))
        assert F.cosine_similarity(o_p.float().flatten(), o_d.float().flatten(), dim=0).item() > 0.9999

    # Fused Add+RMSNorm parity across deltas=0, 1, 2 and head_split=False/True (+ _live!).
    if tp == 1 and state_dtype == "float32" and cap == 64:
        for head_split in (False, True):
            norm_p = _P("add_rmsnorm", g=LING33_CSA, head_split=head_split)
            norm_live = _P("add_rmsnorm", g=LING33_CSA, head_split=head_split, live_rows=True)
            glm_ref = _P("glm_norm", g=LING33_CSA, head_split=head_split)
            w_n = (1.0 + torch.randn(4096, generator=gen, device="cuda") * 0.1).bfloat16()
            for deltas in (0, 1, 2):
                res0 = (torch.randn((19, 4096), generator=gen, device="cuda") * 0.5).bfloat16()
                d0 = (torch.randn((19, 4096), generator=gen, device="cuda") * 0.3).bfloat16()
                d1 = (torch.randn((19, 4096), generator=gen, device="cuda") * 0.3).bfloat16()
                res, res_glm = res0.clone(), res0.clone()
                out_got = torch.empty_like(res)
                out_glm = torch.empty_like(res)
                norm_p.launch(res, d0, d1, w_n, out_got, scalars=(19, deltas))
                glm_ref.launch(res_glm, d0, d1, w_n, out_glm, scalars=(19, deltas))

                # Also exercise _live twin with NaN-poisoned padding rows!
                res_l = torch.cat((res0, torch.full((13, 4096), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
                d0_l = torch.cat((d0, torch.full((13, 4096), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
                d1_l = torch.cat((d1, torch.full((13, 4096), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
                out_l = torch.full((32, 4096), -55.0, dtype=torch.bfloat16, device="cuda")
                norm_live.launch(res_l, d0_l, d1_l, w_n, out_l, torch.tensor([19], dtype=torch.int32, device="cuda"), scalars=(32, deltas))
                torch.cuda.synchronize()

                # Bit-exact vs GlmAddRmsNorm and _live!
                assert torch.equal(res.view(torch.int16), res_glm.view(torch.int16))
                assert torch.equal(out_got.view(torch.int16), out_glm.view(torch.int16))
                assert torch.equal(res_l[:19].view(torch.int16), res.view(torch.int16))
                assert torch.equal(out_l[:19].view(torch.int16), out_got.view(torch.int16))
                assert (out_l[19:] == -55.0).all()

                # Tight <= 1 BF16 ULP check against PyTorch BailingMoeV3RMSNorm!
                res_ref = res0.clone()
                if deltas == 1:
                    res_ref = (res_ref.float() + d0.float()).bfloat16()
                elif deltas == 2:
                    if head_split:
                        res_ref = (res_ref.float() + (d0.float() + d1.float())).bfloat16()
                    else:
                        res_ref = (res_ref.float() + (d0.float() + d1.float()).bfloat16().float()).bfloat16()
                assert torch.equal(res.view(torch.int16), res_ref.view(torch.int16))
                rf = res_ref.float()
                inv = 1.0 / torch.sqrt(rf.pow(2).mean(-1, keepdim=True) + 1e-6)
                out_ref = (w_n.float() * (rf * inv).bfloat16().float()).bfloat16()
                got_u16 = out_got.view(torch.uint16).to(torch.int32)
                ref_u16 = out_ref.view(torch.uint16).to(torch.int32)
                diff_m = got_u16 != ref_u16
                assert int(diff_m.sum().item()) <= 32, f"unexpected BF16 diffs: {int(diff_m.sum().item())}"
                if diff_m.any():
                    def _bf16_ord(u: torch.Tensor) -> torch.Tensor:
                        mag = u & 0x7FFF
                        return torch.where((u & 0x8000) != 0, -mag, mag)
                    assert (_bf16_ord(got_u16[diff_m]) - _bf16_ord(ref_u16[diff_m])).abs().max().item() <= 1


def test_gpu_strict_bitwise_spec_equals_decode_invariance_1_to_128():
    """Prove strict bitwise ``spec == decode`` invariance across ``1..=128`` rows (and ``live_rows=True``)
    for ``ling33_index_producer_c`` (INCLUDING ``index_cache`` pooled keys & ``tails``!),
    ``ling33_mla_q_absorb_bf16``, and ``ling33_mla_gate_uv_bf16``."""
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

    # 1. CSA index producer invariance across widths 1, 7, 16, 64, 65, 97, 128 + live_rows=True.
    # Build true serial 1-row-at-a-time ground truth for q_fp8, hw, index_cache, AND tails!
    p128 = _P("index_c", g=LING33_CSA, max_rows=128, verify_rows=128)
    p128_live = _P("index_c", g=LING33_CSA, max_rows=128, verify_rows=128, live_rows=True)
    ref_q, ref_hw = [], []
    t_serial = torch.zeros((2, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
    c_serial = torch.full((4, 8448), 0xA5, dtype=torch.uint8, device="cuda")
    rep_s = torch.zeros((128, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
    sc = torch.empty((p128.scratch_bytes(128)["scratch"],), dtype=torch.uint8, device="cuda")
    tail_snapshots: dict[int, torch.Tensor] = {}
    for r in range(128):
        qf = torch.empty((1, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
        hw = torch.empty((1, 32), dtype=torch.float32, device="cuda")
        p128.launch(
            x128[r : r + 1], qr128[r : r + 1], p3d128[r : r + 1], inv_freq,
            pslots128[r : r + 1], spos128[r : r + 1],
            torch.tensor([0], dtype=torch.int32, device="cuda"),
            torch.tensor([0], dtype=torch.int32, device="cuda"),
            w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
            t_serial, rep_s, c_serial, qf, hw, sc, scalars=(1, 0),
        )
        ref_q.append(qf)
        ref_hw.append(hw)
        if (r + 1) in (1, 7, 16, 19, 64, 65, 97, 128):
            tail_snapshots[r + 1] = t_serial[0].clone()
    ref_q = torch.cat(ref_q, dim=0)
    ref_hw = torch.cat(ref_hw, dim=0)
    torch.cuda.synchronize()

    for width in (1, 7, 16, 64, 65, 97, 128):
        for spec in (0, 1):
            t_b = torch.zeros((2, LING33_CSA_TAIL_BYTES), dtype=torch.uint8, device="cuda")
            rep = torch.zeros((128, LING33_CSA_REPLAY_ROW_ELEMS), dtype=torch.bfloat16, device="cuda")
            c_b = torch.full((4, 8448), 0xA5, dtype=torch.uint8, device="cuda")
            qf = torch.empty((width, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
            hw = torch.empty((width, 32), dtype=torch.float32, device="cuda")
            p128.launch(
                x128[:width], qr128[:width], p3d128[:width], inv_freq, pslots128[:width], spos128[:width],
                torch.zeros(width, dtype=torch.int32, device="cuda"),
                torch.zeros(width, dtype=torch.int32, device="cuda"),
                w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
                t_b, rep, c_b, qf, hw, sc, scalars=(width, spec),
            )
            torch.cuda.synchronize()
            assert torch.equal(qf.view(torch.uint8), ref_q[:width].view(torch.uint8)), f"q_fp8 drift width={width} spec={spec}"
            assert torch.equal(hw.view(torch.int32), ref_hw[:width].view(torch.int32)), f"hw drift width={width} spec={spec}"
            # Verify EVERY completed pool in index_cache `c_b` is BIT-IDENTICAL to 1-row serial!
            n_pools = width // 4
            for p_i in range(n_pools):
                assert torch.equal(
                    c_b[0, p_i * 128 : (p_i + 1) * 128],
                    c_serial[0, p_i * 128 : (p_i + 1) * 128],
                ), f"index_cache E4M3 drift width={width} spec={spec} pool={p_i}"
                assert torch.equal(
                    c_b[0, 64 * 128 + p_i * 4 : 64 * 128 + (p_i + 1) * 4],
                    c_serial[0, 64 * 128 + p_i * 4 : 64 * 128 + (p_i + 1) * 4],
                ), f"index_cache scale drift width={width} spec={spec} pool={p_i}"
            # Sentinel pools past n_pools must stay untouched 0xA5!
            assert (c_b[0, n_pools * 128 : 64 * 128] == 0xA5).all()
            if spec == 0:
                assert torch.equal(t_b[0], tail_snapshots[width]), f"tail drift width={width}"
            else:
                assert not t_b.any(), f"spec=1 mutated tails at width={width}"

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
    c_live = torch.full((4, 8448), 0xA5, dtype=torch.uint8, device="cuda")
    sc_live = torch.empty((p128_live.scratch_bytes(128)["scratch"],), dtype=torch.uint8, device="cuda")
    p128_live.launch(
        x_nan, qr_nan, p3d128, inv_freq, pslots128, spos128,
        torch.zeros(128, dtype=torch.int32, device="cuda"),
        torch.zeros(128, dtype=torch.int32, device="cuda"),
        w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
        t_live, rep_live, c_live, qf_live, hw_live, sc_live, live_ptr,
        scalars=(128, 0),
    )
    torch.cuda.synchronize()
    assert torch.equal(qf_live[:19].view(torch.uint8), ref_q[:19].view(torch.uint8))
    assert torch.equal(hw_live[:19].view(torch.int32), ref_hw[:19].view(torch.int32))
    assert torch.equal(t_live[0], tail_snapshots[19])
    assert torch.equal(c_live[0, : 4 * 128], c_serial[0, : 4 * 128])
    assert torch.equal(c_live[0, 64 * 128 : 64 * 128 + 4 * 4], c_serial[0, 64 * 128 : 64 * 128 + 4 * 4])
    assert (c_live[0, 4 * 128 : 64 * 128] == 0xA5).all()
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


def test_gpu_all_exported_mla_variants_live_m128_prefill_and_tp2_h32():
    """Launch EVERY remaining exported MLA program on live GPU (Review #4963 I5):
    - ``q_absorb``, ``uv``, ``gate_uv`` in ``prefill`` AND ``decode_live`` modes for BOTH ``h64`` & ``h32`` (TP2)
    - ``rank_norm_pack_*_live`` across all 8 KV modes (with NaN-poisoned padding rows)
    - ``bms_open_write_{i4m,i4m_i8}``
    - ``sparse_mla`` decode ``_live`` (m64 & m128), non-live ``m128``, ``fp8_bf16`` precision, AND
      every ``h32`` (TP2) sparse MLA route (decode m64/m64_live/m128/m128_live + prefill m4096)!
    """
    require_b12x()
    from b12x.integration.cuteafd.ling33_csa import (
        LING33_CSA,
        LING33_CSA_TP2,
        LING33_MLA_ALL_KV_FORMATS,
        pack_ling33_w_kc_bf16,
        pack_ling33_w_vc_bf16,
    )

    gen = torch.Generator(device="cuda").manual_seed(496305)
    inv_freq = _ling33_inv_freq("cuda")
    ctx = 128  # 2 full 64-row pages
    num_pages = 2
    live_n = 7
    p3d_ctx = torch.arange(ctx, dtype=torch.int64, device="cuda").unsqueeze(-1).expand(ctx, 3).contiguous()
    slots_ctx = torch.arange(ctx, dtype=torch.int64, device="cuda")

    # 1. All 8 KV modes: rank_norm_pack_*_live (NaN-poisoned inactive rows) + bms_open_write.
    q_a = (torch.randn((ctx, 1536), generator=gen, device="cuda") * 0.35).bfloat16()
    kv_a = (torch.randn((ctx, 576), generator=gen, device="cuda") * 0.35).bfloat16()
    qn = (1.0 + torch.randn(1536, generator=gen, device="cuda") * 0.05).bfloat16()
    kvn = (1.0 + torch.randn(512, generator=gen, device="cuda") * 0.05).bfloat16()
    kv_caches_by_fmt: dict[str, torch.Tensor] = {}

    for fmt in LING33_MLA_ALL_KV_FORMATS:
        g = replace(LING33_CSA, kv_cache=fmt)
        pack = _P("rank_norm_pack", g=g)
        pack_live = _P("rank_norm_pack", g=g, live_rows=True)
        cap = 64 if g.is_bms else 128
        pad = cap - live_n
        qa_p = torch.cat((q_a[:live_n], torch.full((pad, 1536), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
        kva_p = torch.cat((kv_a[:live_n], torch.full((pad, 576), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
        sl_p = torch.cat((slots_ctx[:live_n], torch.full((pad,), -1, dtype=torch.int64, device="cuda")), dim=0)
        p3_p = torch.cat((p3d_ctx[:live_n], torch.zeros((pad, 3), dtype=torch.int64, device="cuda")), dim=0)
        qr_ref = torch.empty((live_n, 1536), dtype=torch.bfloat16, device="cuda")
        qr_live = torch.full((cap, 1536), -33.0, dtype=torch.bfloat16, device="cuda")
        live_ptr = torch.tensor([live_n], dtype=torch.int32, device="cuda")

        if g.is_bms:
            kv_ref = torch.zeros((num_pages, g.page_stride_bytes), dtype=torch.uint8, device="cuda")
            kv_live = torch.zeros_like(kv_ref)
            st_ref = torch.zeros((num_pages, 64, 512), dtype=torch.bfloat16, device="cuda")
            st_live = torch.zeros_like(st_ref)
            lr_ref = torch.zeros((live_n, 512), dtype=torch.bfloat16, device="cuda")
            lr_live = torch.full((cap, 512), -44.0, dtype=torch.bfloat16, device="cuda")
            sts_ref = torch.zeros((live_n,), dtype=torch.int32, device="cuda")
            sts_p = torch.cat((sts_ref, torch.full((pad,), -1, dtype=torch.int32, device="cuda")), dim=0)
            pack.launch(q_a[:live_n], kv_a[:live_n], qn, kvn, slots_ctx[:live_n], p3d_ctx[:live_n], inv_freq, qr_ref, kv_ref, st_ref, sts_ref, lr_ref, scalars=(live_n, 64 * 512, 512, 1.0))
            pack_live.launch(qa_p, kva_p, qn, kvn, sl_p, p3_p, inv_freq, qr_live, kv_live, st_live, sts_p, lr_live, live_ptr, scalars=(cap, 64 * 512, 512, 1.0))
            torch.cuda.synchronize()
            assert torch.equal(kv_ref, kv_live), f"{fmt}: rank_norm_pack_live KV mismatch"
            assert torch.equal(st_ref.view(torch.int16), st_live.view(torch.int16))
            assert torch.equal(lr_ref.view(torch.int16), lr_live[:live_n].view(torch.int16))
            assert (lr_live[live_n:] == -44.0).all()

            # Also launch exported ling33_mla_bms_open_write and verify byte-exact match!
            ow = _P("bms_open_write", g=g)
            cos32, sin32 = _video_mrope_cos_sin_bf16(p3d_ctx[:live_n], inv_freq)
            c_lat = (kv_a[:live_n, :512].float() * torch.rsqrt(kv_a[:live_n, :512].float().pow(2).mean(-1, keepdim=True) + 1e-6) * kvn.float()).bfloat16()
            c_rope = _rotate_interleaved_leading64(kv_a[:live_n, 512:], cos32, sin32).bfloat16()
            kv_ow = torch.zeros_like(kv_ref)
            st_ow = torch.zeros_like(st_ref)
            ow.launch(c_lat, c_rope, kv_ow, st_ow, slots_ctx[:live_n], sts_ref, scalars=(64 * 512, num_pages, live_n))
            torch.cuda.synchronize()
            assert torch.equal(st_ow[0, :live_n].view(torch.int16), c_lat.view(torch.int16))
            assert torch.any(kv_ow[0, : live_n * g.record_bytes] != 0)

            # Build full sealed 2-page KV cache for sparse_mla checks below.
            kv_full = torch.zeros((num_pages, g.page_stride_bytes), dtype=torch.uint8, device="cuda")
            st_full = torch.zeros((num_pages, 64, 512), dtype=torch.bfloat16, device="cuda")
            lr_full = torch.zeros((ctx, 512), dtype=torch.bfloat16, device="cuda")
            qr_tmp = torch.empty((ctx, 1536), dtype=torch.bfloat16, device="cuda")
            for pg in range(num_pages):
                sl = slice(pg * 64, (pg + 1) * 64)
                pack.launch(q_a[sl], kv_a[sl], qn, kvn, slots_ctx[sl], p3d_ctx[sl], inv_freq, qr_tmp[sl], kv_full, st_full, torch.full((64,), pg, dtype=torch.int32, device="cuda"), lr_full[sl], scalars=(64, 64 * 512, 512, 1.0))
            _P("bms_seal", g=g).launch(st_full, kv_full, torch.arange(num_pages, dtype=torch.int32, device="cuda"), torch.arange(num_pages, dtype=torch.int32, device="cuda"), scalars=(64 * 512, num_pages, num_pages))
            kv_caches_by_fmt[fmt] = kv_full
        else:
            if fmt == "bf16":
                kv_ref = torch.zeros((num_pages, 64, 576), dtype=torch.bfloat16, device="cuda")
                kv_live = torch.zeros_like(kv_ref)
                kv_full = torch.zeros_like(kv_ref)
            else:
                kv_ref = torch.zeros((num_pages, 64, g.record_bytes), dtype=torch.uint8, device="cuda")
                kv_live = torch.zeros_like(kv_ref)
                kv_full = torch.zeros_like(kv_ref)
            pack.launch(q_a[:live_n], kv_a[:live_n], qn, kvn, slots_ctx[:live_n], p3d_ctx[:live_n], inv_freq, qr_ref, kv_ref, scalars=(live_n, 1.0))
            pack_live.launch(qa_p, kva_p, qn, kvn, sl_p, p3_p, inv_freq, qr_live, kv_live, live_ptr, scalars=(cap, 1.0))
            pack.launch(q_a, kv_a, qn, kvn, slots_ctx, p3d_ctx, inv_freq, torch.empty((ctx, 1536), dtype=torch.bfloat16, device="cuda"), kv_full, scalars=(ctx, 1.0))
            torch.cuda.synchronize()
            assert torch.equal(kv_ref.view(torch.uint8), kv_live.view(torch.uint8)), f"{fmt}: rank_norm_pack_live KV mismatch"
            kv_caches_by_fmt[fmt] = kv_full.view(torch.uint8).reshape(num_pages, g.page_stride_bytes)
        assert torch.equal(qr_ref.view(torch.int16), qr_live[:live_n].view(torch.int16))
        assert (qr_live[live_n:] == -33.0).all()

    # 2. Both h64 (TP1) and h32 (TP2 — directly compared against first 32 heads of h64!):
    #    - q_absorb, uv, gate_uv (decode, decode_live, prefill)
    #    - ALL 8 KV formats (+ fp8/bf16) for sparse_mla (m64, m64_live, m128, m128_live, prefill_m4096)
    #    - Explicit SM120 card plans sm_count=170 (_sm170) AND sm_count=188 (_sm188) across plan_rows=(1, 8, 64)!
    indices_live = torch.full((live_n, 2112), -1, dtype=torch.int32, device="cuda")
    indices_live[:, :ctx] = torch.arange(ctx, dtype=torch.int32, device="cuda").unsqueeze(0)
    lengths_live = torch.full((live_n,), ctx, dtype=torch.int32, device="cuda")

    # Shared 64-head inputs & weights so h32 TP2 outputs are checked directly against h64[:, :32]!
    w_kc_64 = (torch.randn((64, 128, 512), generator=gen, device="cuda") * 0.04).bfloat16()
    w_vc_64 = (torch.randn((64, 512, 128), generator=gen, device="cuda") * 0.04).bfloat16()
    q_raw_64 = (torch.randn((live_n, 64, 192), generator=gen, device="cuda") * 0.25).bfloat16()
    gl_64 = (torch.randn((live_n, 64), generator=gen, device="cuda") * 0.4).bfloat16()
    p3d_q = p3d_ctx[-live_n:].contiguous()
    lptr = torch.tensor([live_n], dtype=torch.int32, device="cuda")

    # All 8 MLA KV formats + fp8/bf16 precision = complete exported matrix!
    test_specs = [
        ("bf16", "fp8"),
        ("fp8", "fp8"),
        ("fp8", "bf16"),
        ("i8:bf16", "fp8"),
        ("i8:i8", "fp8"),
        ("i4:bf16", "fp8"),
        ("i4:i8", "fp8"),
        ("i4m:bf16", "fp8"),
        ("i4m:i8", "fp8"),
    ]
    h64_ref: dict[str, torch.Tensor] = {}

    for g_base in (LING33_CSA, LING33_CSA_TP2):
        H = g_base.heads
        w_kc_t = pack_ling33_w_kc_bf16(w_kc_64[:H].contiguous(), heads=H)
        w_vc_t = pack_ling33_w_vc_bf16(w_vc_64[:H].contiguous(), heads=H)
        q_raw = q_raw_64[:, :H].contiguous()
        gl = gl_64[:, :H].contiguous()

        # Q-absorb: decode == prefill == decode_live, AND h32 == h64[:, :32] BIT-EXACT!
        qa_dec = _P("q_absorb", g=g_base, mode="decode")
        qa_pre = _P("q_absorb", g=g_base, mode="prefill")
        qa_live = _P("q_absorb", g=g_base, mode="decode", live_rows=True)
        q_d = torch.empty((live_n, H, 576), dtype=torch.bfloat16, device="cuda")
        q_p = torch.empty((live_n, H, 576), dtype=torch.bfloat16, device="cuda")
        q_l = torch.full((16, H, 576), -19.0, dtype=torch.bfloat16, device="cuda")
        qr_pad = torch.cat((q_raw, torch.full((16 - live_n, H, 192), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
        p3_pad = torch.cat((p3d_q, torch.zeros((16 - live_n, 3), dtype=torch.int64, device="cuda")), dim=0)
        qa_dec.launch(q_raw, w_kc_t, p3d_q, inv_freq, q_d, scalars=(live_n, 1.0))
        qa_pre.launch(q_raw, w_kc_t, p3d_q, inv_freq, q_p, scalars=(live_n, 1.0))
        qa_live.launch(qr_pad, w_kc_t, p3_pad, inv_freq, q_l, lptr, scalars=(16, 1.0))
        torch.cuda.synchronize()
        assert torch.equal(q_d.view(torch.int16), q_p.view(torch.int16)), f"h{H}: q_absorb prefill != decode"
        assert torch.equal(q_d.view(torch.int16), q_l[:live_n].view(torch.int16)), f"h{H}: q_absorb decode_live != decode"
        assert (q_l[live_n:] == -19.0).all()
        if H == 64:
            h64_ref["q_d"] = q_d
        else:
            assert torch.equal(q_d.view(torch.int16), h64_ref["q_d"][:, :32].view(torch.int16)), (
                "h32 TP2 q_absorb != first 32 heads of h64"
            )

        # Sparse MLA across ALL 8 KV modes (+ fp8/bf16) for m64, m64_live, m128, m128_live, prefill_m4096!
        attn_for_uv = None
        for fmt, prec in test_specs:
            g = replace(g_base, kv_cache=fmt)
            kv_u8 = kv_caches_by_fmt[fmt]
            s64 = _P("sparse_mla", g=g, route="decode", max_rows=64, precision=prec)
            s64_live = _P("sparse_mla", g=g, route="decode", max_rows=64, precision=prec, live_rows=True)
            o64 = torch.empty((live_n, H, 512), dtype=torch.bfloat16, device="cuda")
            o64_l = torch.full((64, H, 512), -29.0, dtype=torch.bfloat16, device="cuda")
            q64_p = torch.cat((q_d, torch.full((64 - live_n, H, 576), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
            i64_p = torch.full((64, 2112), -1, dtype=torch.int32, device="cuda")
            i64_p[:live_n] = indices_live
            l64_p = torch.zeros((64,), dtype=torch.int32, device="cuda")
            l64_p[:live_n] = lengths_live
            s64.launch(q_d, kv_u8, indices_live, lengths_live, o64, torch.empty((s64.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda"), scalars=(live_n, 64))
            s64_live.launch(q64_p, kv_u8, i64_p, l64_p, o64_l, torch.empty((s64_live.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda"), lptr, scalars=(64, 64))
            torch.cuda.synchronize()
            assert torch.equal(o64.view(torch.int16), o64_l[:live_n].view(torch.int16)), f"h{H} {fmt}/{prec}: m64_live mismatch"
            assert (o64_l[live_n:] == -29.0).all()
            if fmt == "fp8" and prec == "fp8":
                attn_for_uv = o64

            # Prefill m4096 (matches decode tightly!).
            s_pre = _P("sparse_mla", g=g, route="prefill", max_rows=4096, precision=prec)
            o_pre = torch.empty((live_n, H, 512), dtype=torch.bfloat16, device="cuda")
            s_pre.launch(q_d, kv_u8, indices_live, lengths_live, o_pre, torch.empty((s_pre.scratch_bytes(4096)["scratch"],), dtype=torch.uint8, device="cuda"), scalars=(live_n,))
            torch.cuda.synchronize()
            assert F.cosine_similarity(o_pre.float().flatten(), o64.float().flatten(), dim=0).item() > 0.995

            if H == 64:
                h64_ref[f"dec:{fmt}:{prec}"] = o64
                h64_ref[f"pre:{fmt}:{prec}"] = o_pre
            else:
                # Direct TP2 h32 vs first 32 heads of h64!
                assert torch.equal(o_pre.view(torch.int16), h64_ref[f"pre:{fmt}:{prec}"][:, :32].view(torch.int16)), (
                    f"h32 TP2 sparse_mla prefill {fmt}/{prec} != first 32 heads of h64"
                )
                cos_tp2 = F.cosine_similarity(
                    o64.float().flatten(), h64_ref[f"dec:{fmt}:{prec}"][:, :32].float().flatten(), dim=0
                ).item()
                assert cos_tp2 > 0.9999, f"h32 TP2 sparse_mla decode {fmt}/{prec} vs h64[:32] cosine={cos_tp2:.6f}"
                if g.is_bms:
                    assert torch.equal(o64.view(torch.int16), h64_ref[f"dec:{fmt}:{prec}"][:, :32].view(torch.int16))

            # Non-BMS m128 and m128_live (plan_capacity_rows=64, matching inventory!).
            if not g.is_bms:
                s128 = _P("sparse_mla", g=g, route="decode", max_rows=128, precision=prec, plan_capacity_rows=64)
                s128_live = _P("sparse_mla", g=g, route="decode", max_rows=128, precision=prec, plan_capacity_rows=64, live_rows=True)
                o128 = torch.empty((live_n, H, 512), dtype=torch.bfloat16, device="cuda")
                o128_l = torch.full((128, H, 512), -31.0, dtype=torch.bfloat16, device="cuda")
                q128_p = torch.cat((q_d, torch.full((128 - live_n, H, 576), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
                i128_p = torch.full((128, 2112), -1, dtype=torch.int32, device="cuda")
                i128_p[:live_n] = indices_live
                l128_p = torch.zeros((128,), dtype=torch.int32, device="cuda")
                l128_p[:live_n] = lengths_live
                s128.launch(q_d, kv_u8, indices_live, lengths_live, o128, torch.empty((s128.scratch_bytes(128)["scratch"],), dtype=torch.uint8, device="cuda"), scalars=(live_n, 64))
                s128_live.launch(q128_p, kv_u8, i128_p, l128_p, o128_l, torch.empty((s128_live.scratch_bytes(128)["scratch"],), dtype=torch.uint8, device="cuda"), lptr, scalars=(128, 64))
                torch.cuda.synchronize()
                assert torch.equal(o128.view(torch.int16), o64.view(torch.int16)), f"h{H} {fmt}/{prec}: m128 != m64"
                assert torch.equal(o128_l[:live_n].view(torch.int16), o64.view(torch.int16)), f"h{H} {fmt}/{prec}: m128_live != m64"
                assert (o128_l[live_n:] == -31.0).all()

        # Explicit SM120 card plans sm_count=170 (_sm170) AND sm_count=188 (_sm188) on fp8 decode
        # across ALL three bucket thresholds plan_rows in (1, 8, 64) (+ _live)!
        g_fp8_h = replace(g_base, kv_cache="fp8")
        kv_fp8_u8 = kv_caches_by_fmt["fp8"]
        card_outs: dict[tuple[int, int], torch.Tensor] = {}
        for card_sm in (170, 188):
            sp_card = _P("sparse_mla", g=g_fp8_h, route="decode", max_rows=64, precision="fp8", sm_count=card_sm)
            sp_card_live = _P("sparse_mla", g=g_fp8_h, route="decode", max_rows=64, precision="fp8", sm_count=card_sm, live_rows=True)
            sc_c = torch.empty((sp_card.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
            sc_cl = torch.empty((sp_card_live.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
            for plan_rows, run_rows in ((1, 1), (8, live_n), (64, live_n)):
                o_c = torch.empty((run_rows, H, 512), dtype=torch.bfloat16, device="cuda")
                o_cl = torch.full((64, H, 512), -47.0, dtype=torch.bfloat16, device="cuda")
                qp_c = torch.cat((q_d[:run_rows], torch.full((64 - run_rows, H, 576), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
                ip_c = torch.full((64, 2112), -1, dtype=torch.int32, device="cuda")
                ip_c[:run_rows] = indices_live[:run_rows]
                lp_c = torch.zeros((64,), dtype=torch.int32, device="cuda")
                lp_c[:run_rows] = lengths_live[:run_rows]
                lp_ptr = torch.tensor([run_rows], dtype=torch.int32, device="cuda")
                sp_card.launch(q_d[:run_rows].contiguous(), kv_fp8_u8, indices_live[:run_rows].contiguous(), lengths_live[:run_rows].contiguous(), o_c, sc_c, scalars=(run_rows, plan_rows))
                sp_card_live.launch(qp_c, kv_fp8_u8, ip_c, lp_c, o_cl, sc_cl, lp_ptr, scalars=(64, plan_rows))
                torch.cuda.synchronize()
                assert torch.equal(o_c.view(torch.int16), o_cl[:run_rows].view(torch.int16)), (
                    f"h{H} sm{card_sm} plan_rows={plan_rows}: _live mismatch"
                )
                assert (o_cl[run_rows:] == -47.0).all()
                assert F.cosine_similarity(o_c.float().flatten(), attn_for_uv[:run_rows].float().flatten(), dim=0).item() > 0.9999
                card_outs[(card_sm, plan_rows)] = o_c
        for plan_rows in (1, 8, 64):
            cos_170_188 = F.cosine_similarity(
                card_outs[(170, plan_rows)].float().flatten(),
                card_outs[(188, plan_rows)].float().flatten(),
                dim=0,
            ).item()
            assert cos_170_188 > 0.9999, f"h{H} plan_rows={plan_rows}: sm170 vs sm188 cosine={cos_170_188:.6f}"

        # UV and Gate-UV: decode == prefill == decode_live, gate_uv == uv + HeadGate, AND h32 == h64[:, :32] BIT-EXACT!
        attn_uv_in = attn_for_uv if H == 64 else h64_ref["attn_uv"][:, :32].contiguous()
        uv_d = _P("uv", g=g_base, mode="decode")
        uv_p = _P("uv", g=g_base, mode="prefill")
        uv_l = _P("uv", g=g_base, mode="decode", live_rows=True)
        guv_d = _P("gate_uv", g=g_base, mode="decode")
        guv_p = _P("gate_uv", g=g_base, mode="prefill")
        guv_l = _P("gate_uv", g=g_base, mode="decode", live_rows=True)
        hg = _P("head_gate", heads=H, dim=128)

        u_d = torch.empty((live_n, H, 128), dtype=torch.bfloat16, device="cuda")
        u_p = torch.empty_like(u_d)
        u_l = torch.full((16, H, 128), -37.0, dtype=torch.bfloat16, device="cuda")
        g_d = torch.empty_like(u_d)
        g_p = torch.empty_like(u_d)
        g_l = torch.full((16, H, 128), -41.0, dtype=torch.bfloat16, device="cuda")
        g_unfused = torch.empty_like(u_d)
        at_pad = torch.cat((attn_uv_in, torch.full((16 - live_n, H, 512), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)
        gl_pad = torch.cat((gl, torch.full((16 - live_n, H), float("nan"), dtype=torch.bfloat16, device="cuda")), dim=0)

        uv_d.launch(attn_uv_in, w_vc_t, u_d, scalars=(live_n,))
        uv_p.launch(attn_uv_in, w_vc_t, u_p, scalars=(live_n,))
        uv_l.launch(at_pad, w_vc_t, u_l, lptr, scalars=(16,))
        hg.launch(u_d, gl, g_unfused, scalars=(live_n,))
        guv_d.launch(attn_uv_in, w_vc_t, gl, g_d, scalars=(live_n,))
        guv_p.launch(attn_uv_in, w_vc_t, gl, g_p, scalars=(live_n,))
        guv_l.launch(at_pad, w_vc_t, gl_pad, g_l, lptr, scalars=(16,))
        torch.cuda.synchronize()
        assert torch.equal(u_d.view(torch.int16), u_p.view(torch.int16)), f"h{H}: uv prefill != decode"
        assert torch.equal(u_d.view(torch.int16), u_l[:live_n].view(torch.int16)), f"h{H}: uv decode_live != decode"
        assert (u_l[live_n:] == -37.0).all()
        assert torch.equal(g_d.view(torch.int16), g_unfused.view(torch.int16)), f"h{H}: gate_uv != uv + HeadGate"
        assert torch.equal(g_d.view(torch.int16), g_p.view(torch.int16)), f"h{H}: gate_uv prefill != decode"
        assert torch.equal(g_d.view(torch.int16), g_l[:live_n].view(torch.int16)), f"h{H}: gate_uv decode_live != decode"
        assert (g_l[live_n:] == -41.0).all()
        if H == 64:
            h64_ref["attn_uv"] = attn_uv_in
            h64_ref["u_d"] = u_d
            h64_ref["g_d"] = g_d
        else:
            assert torch.equal(u_d.view(torch.int16), h64_ref["u_d"][:, :32].view(torch.int16)), "h32 TP2 uv != h64[:32]"
            assert torch.equal(g_d.view(torch.int16), h64_ref["g_d"][:, :32].view(torch.int16)), "h32 TP2 gate_uv != h64[:32]"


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

    prog = _P("index_c", g=LING33_CSA, max_rows=64)
    x = (torch.randn((6, 4096), generator=gen, device="cuda") * 0.3).bfloat16()
    q_resid = (torch.randn((6, 1536), generator=gen, device="cuda") * 0.3).bfloat16()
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
            x, q_resid, pos_3d, inv_freq, pools, seq_pos, kslots, seq_first,
            w["w_iq"], w["w_ikw"], w["k_norm_w"], w["k_norm_b"], w["ape"],
            tail_buf, replay, cache_buf, qf, hw, scratch,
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

    # Exercise ling33_kda_commit_c CSA tail commit on big_slot past 2^31 // 1680!
    commit = _P("commit_c", g=LING3_KDA, state_dtype="float32", replay_rows=64)
    dummy_st = torch.zeros((1, 1, 1, 1, 1), dtype=torch.float32, device="cuda")
    dummy_cv = torch.zeros((1, 1, 1, 1), dtype=torch.bfloat16, device="cuda")
    dummy_kr = torch.zeros((1, 4), dtype=torch.float32, device="cuda")
    rep_hi = (torch.randn((1, 64, LING33_CSA_REPLAY_ROW_ELEMS), generator=gen, device="cuda") * 0.2).bfloat16()
    commit.launch(dummy_st, dummy_cv, dummy_kr, torch.tensor([[0], [0], [1]], dtype=torch.int32, device="cuda"), low_tails.view(1, 1, LING33_CSA_TAIL_BYTES), rep_hi, scalars=(1, 0, 1, 1))
    commit.launch(dummy_st, dummy_cv, dummy_kr, torch.tensor([[big_slot], [0], [1]], dtype=torch.int32, device="cuda"), high_tails.view(1, big_slot + 1, LING33_CSA_TAIL_BYTES), rep_hi, scalars=(1, 0, big_slot + 1, 1))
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
