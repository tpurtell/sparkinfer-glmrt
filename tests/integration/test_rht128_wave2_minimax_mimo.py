"""Wave 2 S2 RHT_128 BMS KV validation: MiniMax-M3 (``i4mr``) and MiMo-V2 (V-only ``i8:i4mr``).

Covers:
  - CPU ABI contracts, exact-row non-live enforcement (``live_rows=False``), geometry
    (``rht_layout_version == 1``, ``rht_block == 128``), zero extra scratch, and fail-closed
    guards (no duplicate rotated sealers, MiMo permanently refuses ``i4mr`` and SWA ``i8:i4mr``).
  - MiniMax-M3 ``i4mr`` (``h64/4`` & TP2 ``h32/2``, ``decode`` & ``extend``):
    - ``minimax_kv_pack`` rotated K+V open records & staging/launch_rows bitwise match
      ``rht128_fp32_emulate(..., layout="strided32").bfloat16()``, reusing unrotated ``i4m`` sealers.
    - Fused read-only forward Q rotation + fused inverse V rotation inside ``PagedForwardKernel``:
      consecutive repeated calls on the exact same ``query`` prove zero input mutation and bitwise
      repeatability; matches independent FP64 Torch oracle (open, sealed, mixed pages) including
      multi-tile full-warp extend (``8``, ``15``, ``19`` token requests across warps ``0..3`` and
      ``packed_tile_start > 0``), proves ``Q @ K^T == (Q H) @ (K H)^T`` across all heads/layers,
      cross-checks unrotated ``i4m`` vs rotated ``i4mr`` end-to-end, and verifies base-2 LSE,
      poisoned tails, ``rows=0``, empty rows.
    - Big-PID ``pid * page_stride > 2^31`` Int64 addressing, strict ``spec == decode`` bitwise
      invariance across widths ``1..=64``, and frozen CUDA graph capture/replay (both decode and
      multi-tile extend with distinct in-place sign vectors) with 0 allocs.
  - MiMo-V2 V-only ``i8:i4mr`` (``mimo`` ``h64/4``, ``mimo2`` ``h32/2``, ``mimop`` ``h128/8``,
    ``mimop2`` ``h64/4``, ``full`` layers only, ``decode`` & ``prefill``):
    - ``mimo_full_qkv_post`` (``v_signs`` only, no ``k_signs``): Q and 192-dim INT8 K are bitwise
      identical to unrotated ``bf16`` / ``i8:i4m``; V open record + staging + ``launch_rows`` match
      rotated V oracle bitwise; reuses unrotated ``i8:i4m`` sealers.
    - Decode (``MimoGqaAttention(direct=False)`` + fused ``_RhtMimoSplitMerge128``, 0 B extra
      scratch) and prefill (fused inverse in ``MimoGqaAttention(direct=True)`` via dead K/V SMEM,
      ``attention_scratch_bytes == 1024 B``) match independent Torch oracle and cross-check
      unrotated ``i8:i4m`` end-to-end on open, sealed, and mixed pages, with poisoned tails,
      ``rows=0``, and empty ``pos=-1`` rows.
    - Big-PID ``pid * page_stride > 2^31`` Int64 addressing (decode + prefill), strict
      ``spec == decode`` bitwise invariance across ``1..=64``, and frozen CUDA graph replay
      (both decode and multi-CTA prefill with distinct in-place sign vectors).
"""
from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention._shared.gqa_int_cache import (
    integer_bms_channels,
    integer_page_layout,
    integer_record_layout,
)
from b12x.attention._shared.kv_int_quant import (
    gqa_bms_page_layout,
    gqa_record_layout,
    pack_gqa_record_torch,
    unpack_gqa_bms_page_torch,
)
from b12x.attention._shared.rht128 import (
    RHT_BLOCK,
    RHT_LAYOUT_VERSION,
    rht128_fp32_emulate,
    rht128_seed,
    rht128_sign_words,
    rht128_signs,
)
from b12x.integration.cuteafd import (
    MIMO_V2_FLASH,
    MIMO_V26_FLASH,
    MIMO_V26_PRO,
    MiMoGeometry,
    mimo_attention as ma,
    minimax,
    minimax_attention,
)
from tests.integration.test_cuteafd_gqa_bms_wave_b import (
    _assert_close_to_oracle,
    _make_biased,
    _make_mimo_cos_sin,
    _unpack_planar_page,
)
from ..conftest import require_b12x


def _mimo_tp2(g: MiMoGeometry, name: str) -> MiMoGeometry:
    return MiMoGeometry(
        name=name,
        hidden=g.hidden,
        heads=g.heads // 2,
        full_kv_heads=g.full_kv_heads // 2,
        swa_kv_heads=g.swa_kv_heads // 2,
        v_scale=g.v_scale,
        full_rope_theta=g.full_rope_theta,
        swa_rope_theta=g.swa_rope_theta,
        norm_eps=g.norm_eps,
        router_fp32=g.router_fp32,
        qkv_k_stride=g.qkv_k_stride,
    )


_MIMO_GEOMS = {
    "mimo": MIMO_V2_FLASH,
    "mimo2": _mimo_tp2(MIMO_V2_FLASH, "mimo_v2_flash_tp2"),
    "mimof": MIMO_V26_FLASH,
    "mimof2": _mimo_tp2(MIMO_V26_FLASH, "mimo_v26_flash_tp2"),
    "mimop": MIMO_V26_PRO,
    "mimop2": _mimo_tp2(MIMO_V26_PRO, "mimo_v26_pro_tp2"),
}


def _capture(launch, **kw):
    return SimpleNamespace(launch=launch, **kw)


def _check_sig(record) -> None:
    assert list(inspect.signature(record.launch.__call__).parameters) == (
        [o.name for o in record.operands] + [s.name for s in record.scalars] + ["stream"]
    )


def _make_signs(layer: int, device: torch.device):
    ks = rht128_signs(128, rht128_seed(layer, "k"))
    vs = rht128_signs(128, rht128_seed(layer, "v"))
    kwds = rht128_sign_words(ks).to(device)
    vwds = rht128_sign_words(vs).to(device)
    return (ks, vs), (kwds, vwds)


def _rot_strided32(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return rht128_fp32_emulate(x.cpu(), signs, layout="strided32").bfloat16()


def _inv_strided32(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return rht128_fp32_emulate(x.cpu(), signs, inverse=True, layout="strided32").bfloat16()


def _torch_minimax_i4mr_oracle(
    q: torch.Tensor,
    kp: torch.Tensor,
    vp: torch.Tensor,
    kl,
    vl,
    n_pages: int,
    selected: torch.Tensor,
    visible: list[int],
    ks: torch.Tensor,
    vs: torch.Tensor,
    *,
    heads: int,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 Torch oracle over unpacked physical rotated MiniMax pages + inverse RHT_128."""
    device = q.device
    qh = heads * 16
    qr_ref = _rot_strided32(q[:rows], ks).to(device)
    kd = torch.cat([_unpack_planar_page(kp[p], kl, True) for p in range(n_pages)], dim=0)
    vd = torch.cat([_unpack_planar_page(vp[p], vl, True) for p in range(n_pages)], dim=0)
    inv_ln2 = 1.0 / math.log(2.0)
    oracle_f32 = torch.zeros((rows, qh, 128), device=device, dtype=torch.float32)
    oracle_lse = torch.full((rows, qh), float("-inf"), device=device, dtype=torch.float32)
    for r in range(rows):
        for h in range(heads):
            hits = selected[h, r][selected[h, r] >= 0].tolist()
            pos_list = [p for b in hits for p in range(b * 128, min((b + 1) * 128, visible[r]))]
            if not pos_list:
                continue
            pos_t = torch.tensor(pos_list, device=device, dtype=torch.int64)
            qr = qr_ref[r, h * 16 : (h + 1) * 16].double()
            kr = kd[pos_t, h].double()
            vr = vd[pos_t, h].double()
            scores = qr @ kr.T * (128 ** -0.5)
            oracle_lse[r, h * 16 : (h + 1) * 16] = (torch.logsumexp(scores, dim=-1) * inv_ln2).float()
            oracle_f32[r, h * 16 : (h + 1) * 16] = (torch.softmax(scores, dim=-1) @ vr).float()
    return _inv_strided32(oracle_f32, vs).to(device), oracle_lse


def _torch_minimax_unrot_bf16_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected: torch.Tensor,
    visible: list[int],
    *,
    heads: int,
    rows: int,
) -> torch.Tensor:
    """Unrotated FP64 attention reference directly on unrotated BF16 Q/K/V (no RHT anywhere)."""
    device = q.device
    qh = heads * 16
    out = torch.zeros((rows, qh, 128), device=device, dtype=torch.bfloat16)
    for r in range(rows):
        for h in range(heads):
            hits = selected[h, r][selected[h, r] >= 0].tolist()
            pos_list = [p for b in hits for p in range(b * 128, min((b + 1) * 128, visible[r]))]
            if not pos_list:
                continue
            pos_t = torch.tensor(pos_list, device=device, dtype=torch.int64)
            qr = q[r, h * 16 : (h + 1) * 16].double()
            kr = k[pos_t, h].double()
            vr = v[pos_t, h].double()
            scores = qr @ kr.T * (128 ** -0.5)
            out[r, h * 16 : (h + 1) * 16] = (torch.softmax(scores, dim=-1) @ vr).bfloat16()
    return out


def _torch_mimo_unrot_bf16_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    *,
    kv_heads: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Unrotated attention reference directly on unrotated BF16 Q/K/V (no RHT anywhere)."""
    rows, heads, _ = q.shape
    group = heads // kv_heads
    outs = []
    for r in range(rows):
        pos = int(positions[r].item())
        if pos < 0:
            outs.append(torch.zeros((heads, 128), dtype=torch.bfloat16, device=q.device))
            continue
        n_keys = pos + 1
        qr = q[r].view(kv_heads, group, 192).double()
        kf = k[:n_keys].permute(1, 0, 2).double()
        vf = v[:n_keys].permute(1, 0, 2).double()
        scores = torch.einsum("hgd,hnd->hgn", qr, kf) * softmax_scale
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.einsum("hgn,hnd->hgd", probs, vf).reshape(heads, 128).bfloat16())
    return torch.stack(outs, dim=0)


# ---------------------------------------------------------------------------
# 1. CPU ABI Contracts, Zero Extra Scratch & Fail-Closed Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_heads,query_heads", [(4, 64), (2, 32)])
def test_minimax_rht128_i4mr_abi_and_fail_closed_cpu(monkeypatch, kv_heads: int, query_heads: int) -> None:
    monkeypatch.setattr(minimax, "compile_program", _capture)
    monkeypatch.setattr(minimax_attention, "compile_program", _capture)

    base_pack = minimax.compile_minimax_kv_pack_aot(heads=kv_heads, kv_format="i4m", live_rows=False)
    rht_pack = minimax.compile_minimax_kv_pack_aot(heads=kv_heads, kv_format="i4mr", live_rows=False)
    _check_sig(rht_pack)
    assert rht_pack.name == base_pack.name == "minimax_kv_pack"
    assert [o.name for o in rht_pack.operands] == [o.name for o in base_pack.operands] + ["k_signs", "v_signs"]
    assert [s.name for s in rht_pack.scalars] == [s.name for s in base_pack.scalars]
    for sign_name in ("k_signs", "v_signs"):
        op = next(o for o in rht_pack.operands if o.name == sign_name)
        assert op.dtype == torch.int32 and op.align == 4 and op.shape == "[4]"
    assert rht_pack.geometry["kv_format"] == "i4mr"
    assert rht_pack.geometry["base_layout"] == "i4m"
    assert rht_pack.geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
    assert rht_pack.geometry["rht_block"] == RHT_BLOCK
    assert "live_rows" not in rht_pack.geometry
    assert rht_pack.key != base_pack.key
    for k in (
        "heads", "head_dim", "page_rows", "record_bytes", "value_record_bytes",
        "key_header_bytes", "value_header_bytes", "key_page_stride_bytes",
        "value_page_stride_bytes", "bms_version", "kv_bms_page_version",
        "staging_channels", "staging_row_bytes",
    ):
        assert rht_pack.geometry[k] == base_pack.geometry[k], k
    c = rht_pack.geometry["staging_channels"]
    rht_pack.validate_scalars([16, 64 * c, 0])
    rht_pack.validate_scalars([16, 64 * c, c])
    with pytest.raises(ValueError):
        rht_pack.validate_scalars([16, 64 * c - 8, 0])

    for mode, max_rows in (("decode", 64), ("extend", 4096)):
        base_attn = minimax_attention.compile_minimax_attention_aot(
            max_rows=max_rows, max_batch=64, mode=mode,
            query_heads=query_heads, kv_heads=kv_heads, kv_format="i4m", live_rows=False,
        )
        rht_attn = minimax_attention.compile_minimax_attention_aot(
            max_rows=max_rows, max_batch=64, mode=mode,
            query_heads=query_heads, kv_heads=kv_heads, kv_format="i4mr", live_rows=False,
        )
        _check_sig(rht_attn)
        assert rht_attn.name == base_attn.name == f"minimax_attention_{mode}"
        assert [o.name for o in rht_attn.operands] == [o.name for o in base_attn.operands] + ["k_signs", "v_signs"]
        assert [s.name for s in rht_attn.scalars] == [s.name for s in base_attn.scalars]
        q_op = next(o for o in rht_attn.operands if o.name == "query")
        assert q_op.role == "in", "query operand must remain strictly read-only"
        for sign_name in ("k_signs", "v_signs"):
            op = next(o for o in rht_attn.operands if o.name == sign_name)
            assert op.dtype == torch.int32 and op.align == 4 and op.shape == "[4]"
        # 0 B extra scratch vs unrotated i4m!
        assert rht_attn.scratch["scratch"](max_rows) == base_attn.scratch["scratch"](max_rows)
        assert rht_attn.geometry["kv_format"] == "i4mr"
        assert rht_attn.geometry["base_layout"] == "i4m"
        assert rht_attn.geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
        assert rht_attn.geometry["rht_block"] == RHT_BLOCK
        assert rht_attn.geometry["q_rotation_fused"] is True
        assert rht_attn.geometry["inverse_fused"] is True
        assert "live_rows" not in rht_attn.geometry
        assert rht_attn.key != base_attn.key

    # Fail-closed checks: live_rows=True refused, i8:i4mr refused, zero duplicate sealers!
    with pytest.raises(ValueError, match="live_rows=False"):
        minimax.compile_minimax_kv_pack_aot(heads=kv_heads, kv_format="i4mr", live_rows=True)
    with pytest.raises(ValueError, match="RHT_128"):
        minimax.compile_minimax_kv_pack_aot(heads=kv_heads, kv_format="i8:i4mr")
    for mode in ("decode", "extend"):
        with pytest.raises(ValueError, match="live_rows=False"):
            minimax_attention.compile_minimax_attention_aot(
                max_rows=64, max_batch=64, mode=mode,
                query_heads=query_heads, kv_heads=kv_heads, kv_format="i4mr", live_rows=True,
            )
        with pytest.raises(ValueError, match="RHT_128"):
            minimax_attention.compile_minimax_attention_aot(
                max_rows=64, max_batch=64, mode=mode,
                query_heads=query_heads, kv_heads=kv_heads, kv_format="i8:i4mr",
            )
    for rot_fmt in ("i4mr", "i8:i4mr"):
        with pytest.raises(ValueError, match="RHT_128"):
            minimax.compile_minimax_bms_seal_aot(heads=kv_heads, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            minimax.compile_minimax_bms_seal_from_aot(heads=kv_heads, kv_format=rot_fmt)
    assert not any("i4mr" in name for name in minimax.minimax_bms_seal_programs(heads=kv_heads))


@pytest.mark.parametrize("fam", sorted(_MIMO_GEOMS))
def test_mimo_rht128_i8_i4mr_abi_and_fail_closed_cpu(monkeypatch, fam: str) -> None:
    monkeypatch.setattr(ma, "compile_program", _capture)
    g = _MIMO_GEOMS[fam]

    base_post = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=4096, kv="i8:i4m", live_rows=False)
    rht_post = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=4096, kv="i8:i4mr", live_rows=False)
    _check_sig(rht_post)
    assert rht_post.name == base_post.name == "mimo_full_qkv_post"
    # V-only i8:i4mr appends v_signs ONLY (no k_signs!).
    assert [o.name for o in rht_post.operands] == [o.name for o in base_post.operands] + ["v_signs"]
    assert "k_signs" not in [o.name for o in rht_post.operands]
    v_op = next(o for o in rht_post.operands if o.name == "v_signs")
    assert v_op.dtype == torch.int32 and v_op.align == 4 and v_op.shape == "[4]"
    assert [s.name for s in rht_post.scalars] == [s.name for s in base_post.scalars]
    assert rht_post.geometry["kv"] == "i8:i4mr"
    assert rht_post.geometry["kv_cache"] == "i8:i4mr"
    assert rht_post.geometry["base_layout"] == "i8:i4m"
    assert rht_post.geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
    assert rht_post.geometry["rht_block"] == RHT_BLOCK
    assert "live_rows" not in rht_post.geometry
    assert rht_post.key != base_post.key
    for k in (
        "kind", "hidden", "heads", "kv_heads", "record_elems", "max_rows", "qkv_width",
        "k_stride", "v_scale", "rope_theta", "page_rows", "record_bytes", "kv_group",
        "kv_layout_version", "k_format", "v_format", "key_scales", "value_scales",
        "bms_version", "kv_bms_page_version", "header_bytes", "page_stride_bytes",
        "staging_channels", "staging_row_bytes",
    ):
        assert rht_post.geometry[k] == base_post.geometry[k], k
    c = rht_post.geometry["staging_channels"]
    rht_post.validate_scalars([16, 64 * c, 0])
    rht_post.validate_scalars([16, 64 * c, c])

    for route, max_rows in (("decode", 64), ("prefill", 4096)):
        base_attn = ma.compile_mimo_attention_aot(
            g, kind="full", route=route, max_rows=max_rows, kv="i8:i4m", live_rows=False,
        )
        rht_attn = ma.compile_mimo_attention_aot(
            g, kind="full", route=route, max_rows=max_rows, kv="i8:i4mr", live_rows=False,
        )
        _check_sig(rht_attn)
        assert rht_attn.name == base_attn.name == "mimo_full_attention"
        assert [o.name for o in rht_attn.operands] == [o.name for o in base_attn.operands] + ["v_signs"]
        assert "k_signs" not in [o.name for o in rht_attn.operands]
        assert [s.name for s in rht_attn.scalars] == [s.name for s in base_attn.scalars]
        # 0 B extra scratch vs unrotated i8:i4m; prefill stays strictly 1024 B!
        assert rht_attn.scratch["scratch"](max_rows) == base_attn.scratch["scratch"](max_rows)
        if route == "prefill":
            assert rht_attn.scratch["scratch"](max_rows) == 1024
            assert ma.attention_scratch_bytes(g, "full", "prefill", max_rows) == 1024
        assert rht_attn.geometry["kv"] == "i8:i4mr"
        assert rht_attn.geometry["kv_cache"] == "i8:i4mr"
        assert rht_attn.geometry["base_layout"] == "i8:i4m"
        assert rht_attn.geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
        assert rht_attn.geometry["rht_block"] == RHT_BLOCK
        assert rht_attn.geometry["inverse_fused"] is True
        assert "live_rows" not in rht_attn.geometry
        assert rht_attn.key != base_attn.key

    # Fail-closed checks: i4mr permanently refused, SWA i8:i4mr refused, live_rows refused,
    # fused producer refused, zero duplicate rotated sealers!
    for kind in ("full", "swa"):
        with pytest.raises(ValueError, match="RHT_128"):
            ma.compile_mimo_qkv_post_aot(g, kind=kind, max_rows=64, kv="i4mr")
        with pytest.raises(ValueError, match="RHT_128"):
            ma.compile_mimo_attention_aot(g, kind=kind, route="decode", max_rows=64, kv="i4mr")
    with pytest.raises(ValueError, match="RHT_128"):
        ma.compile_mimo_qkv_post_aot(g, kind="swa", max_rows=64, kv="i8:i4mr")
    with pytest.raises(ValueError, match="RHT_128"):
        ma.compile_mimo_attention_aot(g, kind="swa", route="decode", max_rows=64, kv="i8:i4mr")
    with pytest.raises(ValueError, match="live_rows=False"):
        ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=64, kv="i8:i4mr", live_rows=True)
    with pytest.raises(ValueError, match="live_rows=False"):
        ma.compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv="i8:i4mr", live_rows=True)
    with pytest.raises(ValueError, match="RHT_128"):
        ma.compile_mimo_producer_aot(g, kind="full", max_rows=64, kv="i8:i4mr")
    for rot_fmt in ("i4mr", "i8:i4mr"):
        with pytest.raises(ValueError, match="RHT_128"):
            ma.compile_mimo_bms_seal_aot(g, kv=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            ma.compile_mimo_bms_seal_from_aot(g, kv=rot_fmt)
    assert not any("i4mr" in name for name in ma.mimo_bms_seal_programs(g))


# ---------------------------------------------------------------------------
# 2. MiniMax-M3 i4mr GPU Oracle, Read-Only Query, Sealer Reuse & Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("heads", [4, 2])
@pytest.mark.parametrize("mode", ["decode", "extend"])
def test_minimax_i4mr_e2e_oracle_readonly_query_and_seal_gpu(heads: int, mode: str) -> None:
    require_b12x()
    device = torch.device("cuda")
    qh = heads * 16
    kl = gqa_record_layout(heads, 128, 0, "i4m")
    vl = gqa_record_layout(heads, 128, 0, "i4m")
    kp_layout = gqa_bms_page_layout(kl, page_rows=64)
    vp_layout = gqa_bms_page_layout(vl, page_rows=64)
    plane_c = heads * 128
    stage_c = 2 * plane_c

    (ks, vs), (kwds, vwds) = _make_signs(layer=11 + heads, device=device)

    # 6 pages (365 tokens): page 0 sealed from staging, pages 1..3 from launch_rows, pages 4..5 open.
    n_pages, n_tokens = 6, 365
    k = _make_biased((n_tokens, heads, 128), device=device, seed=4931 + heads)
    v = _make_biased((n_tokens, heads, 128), device=device, seed=4932 + heads)
    slots = torch.arange(n_tokens, device=device, dtype=torch.int64)

    kp = torch.full((n_pages, kp_layout.page_stride_bytes), 0xEE, device=device, dtype=torch.uint8)
    vp = torch.full((n_pages, vp_layout.page_stride_bytes), 0xEE, device=device, dtype=torch.uint8)
    staging = torch.full((2, 64, stage_c), -91.0, device=device, dtype=torch.bfloat16)
    ss = torch.full((n_tokens,), -1, device=device, dtype=torch.int32)
    ss[:64] = 0
    ss[320:] = 1
    lr = torch.full((n_tokens, stage_c), -91.0, device=device, dtype=torch.bfloat16)

    pack_rht = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format="i4mr", live_rows=False)
    pack_rht.launch(
        k, v, slots, kp, vp, staging, ss, lr, kwds, vwds,
        scalars=[n_tokens, 64 * stage_c, stage_c],
    )
    torch.cuda.synchronize()

    # Exact bitwise verification of rotated K/V open records, staging, launch_rows, and zero headers.
    kr_ref = _rot_strided32(k, ks)
    vr_ref = _rot_strided32(v, vs)
    expected_stage = torch.cat([kr_ref.reshape(n_tokens, plane_c), vr_ref.reshape(n_tokens, plane_c)], dim=1)
    assert torch.equal(lr.cpu(), expected_stage)
    assert torch.equal(staging[0].cpu(), expected_stage[:64])
    assert torch.equal(staging[1, : n_tokens - 320].cpu(), expected_stage[320:])
    assert (staging[1, n_tokens - 320 :] == -91.0).all()

    k_rec_expected = pack_gqa_record_torch(kr_ref, None, kl)
    v_rec_expected = pack_gqa_record_torch(vr_ref, None, vl)
    for p in range(n_pages):
        t0, t1 = p * 64, min((p + 1) * 64, n_tokens)
        assert torch.equal(
            kp[p, : (t1 - t0) * kl.record_bytes].cpu().reshape(t1 - t0, kl.record_bytes),
            k_rec_expected[t0:t1],
        )
        assert torch.equal(
            vp[p, : (t1 - t0) * vl.record_bytes].cpu().reshape(t1 - t0, vl.record_bytes),
            v_rec_expected[t0:t1],
        )
        assert torch.count_nonzero(kp[p, kp_layout.headers_offset :]) == 0
        assert torch.count_nonzero(vp[p, vp_layout.headers_offset :]) == 0

    # Save open-only snapshot before sealing to test open, sealed, and mixed pages!
    kp_open = kp.clone()
    vp_open = vp.clone()

    # Reuse UNROTATED i4m sealers (zero duplicate rotated sealers!).
    seal_s = minimax.compile_minimax_bms_seal_aot(heads=heads, kv_format="i4m")
    seal_lr = minimax.compile_minimax_bms_seal_from_aot(heads=heads, kv_format="i4m")
    s_slots = torch.tensor([0], device=device, dtype=torch.int32)
    s_pids = torch.tensor([0], device=device, dtype=torch.int32)
    lr_starts = torch.tensor([64, 128, 192], device=device, dtype=torch.int32)
    lr_pids = torch.tensor([1, 2, 3], device=device, dtype=torch.int32)
    seal_s.launch(staging, kp, s_slots, s_pids, scalars=[64 * stage_c, n_pages, 1])
    seal_lr.launch(lr, kp, lr_starts, lr_pids, scalars=[n_pages, 3])
    seal_s.launch(staging[:, :, plane_c:], vp, s_slots, s_pids, scalars=[64 * stage_c, n_pages, 1])
    seal_lr.launch(lr[:, plane_c:], vp, lr_starts, lr_pids, scalars=[n_pages, 3])
    torch.cuda.synchronize()

    # Also build unrotated i4m cache from the EXACT SAME unrotated K/V for end-to-end cross-check!
    kp_unrot = torch.full((n_pages, kp_layout.page_stride_bytes), 0xEE, device=device, dtype=torch.uint8)
    vp_unrot = torch.full((n_pages, vp_layout.page_stride_bytes), 0xEE, device=device, dtype=torch.uint8)
    staging_unrot = torch.full((2, 64, stage_c), -91.0, device=device, dtype=torch.bfloat16)
    lr_unrot = torch.full((n_tokens, stage_c), -91.0, device=device, dtype=torch.bfloat16)
    pack_unrot = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format="i4m", live_rows=False)
    pack_unrot.launch(
        k, v, slots, kp_unrot, vp_unrot, staging_unrot, ss, lr_unrot,
        scalars=[n_tokens, 64 * stage_c, stage_c],
    )
    torch.cuda.synchronize()
    kp_unrot_open = kp_unrot.clone()
    vp_unrot_open = vp_unrot.clone()
    seal_s.launch(staging_unrot, kp_unrot, s_slots, s_pids, scalars=[64 * stage_c, n_pages, 1])
    seal_lr.launch(lr_unrot, kp_unrot, lr_starts, lr_pids, scalars=[n_pages, 3])
    seal_s.launch(staging_unrot[:, :, plane_c:], vp_unrot, s_slots, s_pids, scalars=[64 * stage_c, n_pages, 1])
    seal_lr.launch(lr_unrot[:, plane_c:], vp_unrot, lr_starts, lr_pids, scalars=[n_pages, 3])
    torch.cuda.synchronize()

    # Also build sealed-only pages 0..3 for pure-sealed check.
    cap, rows = 16, 8
    gen = torch.Generator(device=device).manual_seed(4933 + heads)
    q = (torch.randn((cap, qh, 128), generator=gen, device=device) * 0.45).bfloat16()
    q_before = q.clone()

    # Verify mathematical orthogonality Q @ K^T == (Q H) @ (K H)^T across ALL rows, ALL Q/KV heads,
    # 64 K tokens, full D=128 head dim, and multiple distinct layer sign seeds!
    q_ortho = q[:rows].view(rows, heads, 16, 128)
    k_ortho = k[:64]
    raw_dots = torch.einsum("rhgd,thd->rthg", q_ortho.double(), k_ortho.double())
    for ortho_layer in (0, 11 + heads, 37):
        (ks_l, _), _ = _make_signs(layer=ortho_layer, device=device)
        qr_f32 = rht128_fp32_emulate(q[:rows].cpu(), ks_l, layout="strided32").to(device).view(rows, heads, 16, 128)
        kr_f32 = rht128_fp32_emulate(k_ortho.cpu(), ks_l, layout="strided32").to(device)
        rot_dots_f32 = torch.einsum("rhgd,thd->rthg", qr_f32.double(), kr_f32.double())
        assert (raw_dots - rot_dots_f32).abs().max().item() < 1e-4, f"FP32 ortho failed at layer={ortho_layer}"
        qr_bf16 = _rot_strided32(q[:rows], ks_l).to(device).view(rows, heads, 16, 128)
        kr_bf16 = _rot_strided32(k_ortho, ks_l).to(device)
        rot_dots_bf16 = torch.einsum("rhgd,thd->rthg", qr_bf16.double(), kr_bf16.double())
        _assert_close_to_oracle(
            rot_dots_bf16.float(), raw_dots.float(),
            label=f"minimax_ortho_bf16_h{heads}_layer{ortho_layer}",
            cos_min=0.9999, rel_l2_max=0.01,
        )

    table = torch.arange(n_pages, device=device, dtype=torch.int32).repeat(cap, 1).contiguous()
    if mode == "extend":
        # 2 requests: req 0 covers sealed+open (365 tokens), req 1 covers sealed-only (195 tokens)
        # + last row has empty selection (-1) to verify 0 output / -inf LSE.
        lengths = torch.tensor([n_tokens, 195], device=device, dtype=torch.int32)
        cu = torch.tensor([0, 4, rows], device=device, dtype=torch.int32)
        visible = [n_tokens - 3, n_tokens - 2, n_tokens - 1, n_tokens, 192, 193, 194, 195]
    else:
        # Rows span sealed-only (1, 31, 64, 129, 256), mixed sealed+open (325, 365), and empty row (7).
        visible = [1, 31, 64, 129, 256, 325, n_tokens, 128]
        lengths = torch.tensor(visible, device=device, dtype=torch.int32)
        cu = torch.arange(rows + 1, device=device, dtype=torch.int32)

    selected = torch.full((heads, cap, 16), -1, device=device, dtype=torch.int32)
    for h in range(heads):
        for r in range(rows - 1):
            n_blk = (visible[r] + 127) // 128
            selected[h, r, :n_blk] = torch.arange(n_blk, device=device, dtype=torch.int32)
        # Row `rows - 1` deliberately has all -1 selections (empty)!

    prog = minimax_attention.compile_minimax_attention_aot(
        max_rows=cap, max_batch=cap, mode=mode,
        query_heads=qh, kv_heads=heads, kv_format="i4mr", live_rows=False,
    )
    prog_unrot = minimax_attention.compile_minimax_attention_aot(
        max_rows=cap, max_batch=cap, mode=mode,
        query_heads=qh, kv_heads=heads, kv_format="i4m", live_rows=False,
    )
    scratch = torch.empty(prog.scratch_bytes(cap)["scratch"], device=device, dtype=torch.uint8)
    unrot_bf16_ref = _torch_minimax_unrot_bf16_oracle(q, k, v, selected, visible, heads=heads, rows=rows)

    for label, kp_cur, vp_cur, kp_u, vp_u in (
        ("open", kp_open, vp_open, kp_unrot_open, vp_unrot_open),
        ("mixed_sealed_open", kp, vp, kp_unrot, vp_unrot),
    ):
        out1 = torch.full_like(q, -91.0)
        lse1 = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
        prog.launch(
            q, kp_cur, vp_cur, table, lengths, cu, selected, out1, lse1, scratch, kwds, vwds,
            scalars=[rows, len(lengths), n_pages, n_pages],
        )
        torch.cuda.synchronize()
        # Verify query is 100% read-only (zero mutation)!
        assert torch.equal(q, q_before), f"minimax {mode} {label}: query input was mutated on call 1!"
        # Verify poisoned tails untouched!
        assert (out1[rows:] == -91.0).all()
        assert (lse1[rows:] == -91.0).all()

        # Second consecutive call on the EXACT SAME query buffer -> must match bitwise!
        out2 = torch.full_like(q, -91.0)
        lse2 = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
        prog.launch(
            q, kp_cur, vp_cur, table, lengths, cu, selected, out2, lse2, scratch, kwds, vwds,
            scalars=[rows, len(lengths), n_pages, n_pages],
        )
        torch.cuda.synchronize()
        assert torch.equal(q, q_before), f"minimax {mode} {label}: query input was mutated on call 2!"
        assert torch.equal(out1, out2), f"minimax {mode} {label}: consecutive calls diverged!"
        assert torch.equal(lse1, lse2), f"minimax {mode} {label}: consecutive LSEs diverged!"

        # Empty-selection last row must produce exact zero output and -inf LSE.
        assert (out1[rows - 1] == 0).all()
        assert torch.isneginf(lse1[rows - 1]).all()

        # Independent FP64 Torch oracle over unpacked physical rotated pages + FP32 inverse RHT_128!
        oracle_bf16, oracle_lse = _torch_minimax_i4mr_oracle(
            q, kp_cur, vp_cur, kl, vl, n_pages, selected, visible, ks, vs, heads=heads, rows=rows,
        )
        _assert_close_to_oracle(
            out1[: rows - 1], oracle_bf16[: rows - 1], label=f"minimax_i4mr_h{heads}_{mode}_{label}"
        )
        assert (lse1[: rows - 1] - oracle_lse[: rows - 1]).abs().max().item() < 0.05

        # End-to-end unrotated i4m vs rotated i4mr cross-check + unrotated exact BF16 reference!
        out_unrot = torch.full_like(q, -91.0)
        lse_unrot = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
        prog_unrot.launch(
            q, kp_u, vp_u, table, lengths, cu, selected, out_unrot, lse_unrot, scratch,
            scalars=[rows, len(lengths), n_pages, n_pages],
        )
        torch.cuda.synchronize()
        _assert_close_to_oracle(
            out1[: rows - 1], out_unrot[: rows - 1],
            label=f"minimax_i4mr_vs_i4m_unrot_h{heads}_{mode}_{label}",
            cos_min=0.985, rel_l2_max=0.18,
        )
        _assert_close_to_oracle(
            out1[: rows - 1], unrot_bf16_ref[: rows - 1],
            label=f"minimax_i4mr_vs_bf16_unrot_h{heads}_{mode}_{label}",
            cos_min=0.985, rel_l2_max=0.18,
        )

    # Negative sign/layer coherence check: mismatched layer signs MUST diverge from unrotated output!
    _, (kwds_bad, vwds_bad) = _make_signs(layer=77 + heads, device=device)
    out_bad = torch.full_like(q, -91.0)
    lse_bad = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
    prog.launch(
        q, kp, vp, table, lengths, cu, selected, out_bad, lse_bad, scratch, kwds_bad, vwds_bad,
        scalars=[rows, len(lengths), n_pages, n_pages],
    )
    torch.cuda.synchronize()
    bad_cos = F.cosine_similarity(
        out_bad[: rows - 1].float().reshape(1, -1),
        unrot_bf16_ref[: rows - 1].float().reshape(1, -1),
    ).item()
    assert bad_cos < 0.5, f"minimax {mode}: mismatched signs unexpectedly close (cos={bad_cos:.4f})"

    # rows=0 leaves poisoned outputs untouched and query untouched.
    out0 = torch.full_like(q, -91.0)
    lse0 = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
    prog.launch(
        q, kp, vp, table, lengths, cu, selected, out0, lse0, scratch, kwds, vwds,
        scalars=[0, len(lengths), n_pages, n_pages],
    )
    torch.cuda.synchronize()
    assert (out0 == -91.0).all() and (lse0 == -91.0).all()
    assert torch.equal(q, q_before)


@pytest.mark.parametrize("heads", [4, 2])
def test_minimax_i4mr_extend_multitile_and_cuda_graph_gpu(heads: int) -> None:
    """Multi-tile & full-warp MiniMax i4mr extend (8, 15, 19 tokens) + frozen CUDA graph replay.

    Explicitly exercises:
      - 8-token full Q tile (all 4 warps 0..3, fused loader rows 64..127, epilogue sQ slices
        for warps 2..3 at forward_extend_generic.py:6392);
      - 15-token (2 Q tiles, packed_tile_start=128, partial warp 3 + empty row inside tile 1)
        and 19-token (3 Q tiles, full warps 0..3 at packed_tile_start=128 + partial tile 2 at
        packed_tile_start=256) requests at both h64/4 and h32/2;
      - Bit-exact read-only query, per-warp & per-tile FP64 Torch oracle checks, unrotated i4m
        end-to-end cross-check, and CUDA graph capture/replay with distinct sign vectors!
    """
    require_b12x()
    device = torch.device("cuda")
    qh = heads * 16
    kl = gqa_record_layout(heads, 128, 0, "i4m")
    vl = gqa_record_layout(heads, 128, 0, "i4m")
    kp_layout = gqa_bms_page_layout(kl, page_rows=64)
    vp_layout = gqa_bms_page_layout(vl, page_rows=64)
    plane_c = heads * 128
    stage_c = 2 * plane_c

    (ks_a, vs_a), (kwds_a, vwds_a) = _make_signs(layer=17 + heads, device=device)
    (ks_b, vs_b), (kwds_b, vwds_b) = _make_signs(layer=73 + heads, device=device)

    n_pages, n_tokens = 6, 365
    k = _make_biased((n_tokens, heads, 128), device=device, seed=4961 + heads)
    v = _make_biased((n_tokens, heads, 128), device=device, seed=4962 + heads)
    slots = torch.arange(n_tokens, device=device, dtype=torch.int64)
    ss = torch.full((n_tokens,), -1, device=device, dtype=torch.int32)
    ss[:64] = 0
    ss[320:] = 1

    pack_rht = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format="i4mr", live_rows=False)
    pack_unrot = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format="i4m", live_rows=False)
    seal_s = minimax.compile_minimax_bms_seal_aot(heads=heads, kv_format="i4m")
    seal_lr = minimax.compile_minimax_bms_seal_from_aot(heads=heads, kv_format="i4m")
    s_slots = torch.tensor([0], device=device, dtype=torch.int32)
    s_pids = torch.tensor([0], device=device, dtype=torch.int32)
    lr_starts = torch.tensor([64, 128, 192], device=device, dtype=torch.int32)
    lr_pids = torch.tensor([1, 2, 3], device=device, dtype=torch.int32)

    staging = torch.full((2, 64, stage_c), -91.0, device=device, dtype=torch.bfloat16)
    lr = torch.full((n_tokens, stage_c), -91.0, device=device, dtype=torch.bfloat16)

    def _pack_and_seal_rht(kp_dst: torch.Tensor, vp_dst: torch.Tensor, kw: torch.Tensor, vw: torch.Tensor):
        kp_dst.fill_(0xEE)
        vp_dst.fill_(0xEE)
        pack_rht.launch(
            k, v, slots, kp_dst, vp_dst, staging, ss, lr, kw, vw,
            scalars=[n_tokens, 64 * stage_c, stage_c],
        )
        torch.cuda.synchronize()
        kp_open_snap = kp_dst.clone()
        vp_open_snap = vp_dst.clone()
        seal_s.launch(staging, kp_dst, s_slots, s_pids, scalars=[64 * stage_c, n_pages, 1])
        seal_lr.launch(lr, kp_dst, lr_starts, lr_pids, scalars=[n_pages, 3])
        seal_s.launch(staging[:, :, plane_c:], vp_dst, s_slots, s_pids, scalars=[64 * stage_c, n_pages, 1])
        seal_lr.launch(lr[:, plane_c:], vp_dst, lr_starts, lr_pids, scalars=[n_pages, 3])
        torch.cuda.synchronize()
        return kp_open_snap, vp_open_snap

    kp = torch.empty((n_pages, kp_layout.page_stride_bytes), device=device, dtype=torch.uint8)
    vp = torch.empty((n_pages, vp_layout.page_stride_bytes), device=device, dtype=torch.uint8)
    kp_open, vp_open = _pack_and_seal_rht(kp, vp, kwds_a, vwds_a)

    # Unrotated i4m cache for multi-tile end-to-end cross-check.
    kp_unrot = torch.full((n_pages, kp_layout.page_stride_bytes), 0xEE, device=device, dtype=torch.uint8)
    vp_unrot = torch.full((n_pages, vp_layout.page_stride_bytes), 0xEE, device=device, dtype=torch.uint8)
    pack_unrot.launch(
        k, v, slots, kp_unrot, vp_unrot, staging, ss, lr,
        scalars=[n_tokens, 64 * stage_c, stage_c],
    )
    seal_s.launch(staging, kp_unrot, s_slots, s_pids, scalars=[64 * stage_c, n_pages, 1])
    seal_lr.launch(lr, kp_unrot, lr_starts, lr_pids, scalars=[n_pages, 3])
    seal_s.launch(staging[:, :, plane_c:], vp_unrot, s_slots, s_pids, scalars=[64 * stage_c, n_pages, 1])
    seal_lr.launch(lr[:, plane_c:], vp_unrot, lr_starts, lr_pids, scalars=[n_pages, 3])
    torch.cuda.synchronize()

    # Batch of 3 extend requests: 8 tokens (full tile 0, warps 0..3), 15 tokens (tiles 0..1,
    # packed_tile_start=128 + empty row 22 in warp 3), 19 tokens (tiles 0..2, packed_tile_start=128/256).
    cap = 64
    req_lens = [8, 15, 19]
    req_cache_lens = [n_tokens, 256, n_tokens]
    rows = sum(req_lens)  # 42
    batch = len(req_lens)
    cu_list = [0, 8, 23, 42]
    cu = torch.tensor(cu_list, device=device, dtype=torch.int32)
    lengths = torch.tensor(req_cache_lens, device=device, dtype=torch.int32)
    visible: list[int] = []
    for req_idx, (q_len, c_len) in enumerate(zip(req_lens, req_cache_lens)):
        for tok in range(q_len):
            visible.append(c_len - q_len + tok + 1)
    assert len(visible) == rows

    empty_row = 22  # last token of 15-token req (tile 1, warp 3, packed_tile_start=128)
    valid_rows = [r for r in range(rows) if r != empty_row]
    selected = torch.full((heads, cap, 16), -1, device=device, dtype=torch.int32)
    for h in range(heads):
        for r in valid_rows:
            n_blk = (visible[r] + 127) // 128
            if n_blk >= 3 and (r + h) % 3 == 0:
                # Non-uniform block subset inside the same 8-token union tile -> exercises union_masks!
                selected[h, r, 0] = 0
                selected[h, r, 1] = n_blk - 1
            else:
                selected[h, r, :n_blk] = torch.arange(n_blk, device=device, dtype=torch.int32)

    gen = torch.Generator(device=device).manual_seed(4963 + heads)
    q = (torch.randn((cap, qh, 128), generator=gen, device=device) * 0.45).bfloat16()
    q_before = q.clone()
    table = torch.arange(n_pages, device=device, dtype=torch.int32).repeat(cap, 1).contiguous()

    ext = minimax_attention.compile_minimax_attention_aot(
        max_rows=cap, max_batch=cap, mode="extend",
        query_heads=qh, kv_heads=heads, kv_format="i4mr", live_rows=False,
    )
    ext_unrot = minimax_attention.compile_minimax_attention_aot(
        max_rows=cap, max_batch=cap, mode="extend",
        query_heads=qh, kv_heads=heads, kv_format="i4m", live_rows=False,
    )
    scratch = torch.empty(ext.scratch_bytes(cap)["scratch"], device=device, dtype=torch.uint8)

    # Slices verifying EVERY warp of the 8-token full tile AND every tile with packed_tile_start > 0!
    check_slices = (
        ("req8_warp0", slice(0, 2)),
        ("req8_warp1", slice(2, 4)),
        ("req8_warp2", slice(4, 6)),
        ("req8_warp3", slice(6, 8)),
        ("req15_tile0", slice(8, 16)),
        ("req15_tile1_p128", slice(16, 22)),
        ("req19_tile0", slice(23, 31)),
        ("req19_tile1_p128_full4w", slice(31, 39)),
        ("req19_tile2_p256", slice(39, 42)),
    )

    eager_a = None
    eager_lse_a = None
    for label, kp_cur, vp_cur in (("open", kp_open, vp_open), ("mixed_sealed_open", kp, vp)):
        out1 = torch.full_like(q, -91.0)
        lse1 = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
        ext.launch(
            q, kp_cur, vp_cur, table, lengths, cu, selected, out1, lse1, scratch, kwds_a, vwds_a,
            scalars=[rows, batch, n_pages, n_pages],
        )
        torch.cuda.synchronize()
        assert torch.equal(q, q_before), f"minimax extend multitile {label}: query mutated!"
        assert (out1[rows:] == -91.0).all() and (lse1[rows:] == -91.0).all()
        assert (out1[empty_row] == 0).all() and torch.isneginf(lse1[empty_row]).all()

        # Consecutive call on the exact same query buffer must be 100% bitwise identical.
        out2 = torch.full_like(q, -91.0)
        lse2 = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
        ext.launch(
            q, kp_cur, vp_cur, table, lengths, cu, selected, out2, lse2, scratch, kwds_a, vwds_a,
            scalars=[rows, batch, n_pages, n_pages],
        )
        torch.cuda.synchronize()
        assert torch.equal(q, q_before)
        assert torch.equal(out1, out2) and torch.equal(lse1, lse2)

        oracle_bf16, oracle_lse = _torch_minimax_i4mr_oracle(
            q, kp_cur, vp_cur, kl, vl, n_pages, selected, visible, ks_a, vs_a, heads=heads, rows=rows,
        )
        for sl_name, sl in check_slices:
            _assert_close_to_oracle(
                out1[sl], oracle_bf16[sl],
                label=f"minimax_i4mr_extend_h{heads}_{label}_{sl_name}",
            )
            assert (lse1[sl] - oracle_lse[sl]).abs().max().item() < 0.05, (
                f"minimax_i4mr_extend_h{heads}_{label}_{sl_name}: LSE drift"
            )
        if label == "mixed_sealed_open":
            eager_a, eager_lse_a = out1, lse1

    assert eager_a is not None and eager_lse_a is not None

    # End-to-end unrotated i4m vs rotated i4mr multi-tile extend cross-check.
    out_unrot = torch.full_like(q, -91.0)
    lse_unrot = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
    ext_unrot.launch(
        q, kp_unrot, vp_unrot, table, lengths, cu, selected, out_unrot, lse_unrot, scratch,
        scalars=[rows, batch, n_pages, n_pages],
    )
    torch.cuda.synchronize()
    _assert_close_to_oracle(
        eager_a[valid_rows], out_unrot[valid_rows],
        label=f"minimax_i4mr_vs_i4m_multitile_extend_h{heads}",
        cos_min=0.985, rel_l2_max=0.18,
    )

    # Frozen CUDA graph capture & replay for multi-tile MiniMax i4mr extend (MTP verify / prefill),
    # verifying stable device addresses, 0 replay allocs, bitwise repeatability, AND distinct sign
    # vectors swapped in-place across replays of the SAME captured graph!
    kp_buf = kp.clone()
    vp_buf = vp.clone()
    kwds_buf = kwds_a.clone()
    vwds_buf = vwds_a.clone()
    g_out = torch.full_like(q, -91.0)
    g_lse = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
    stable_ptrs = (
        q.data_ptr(), kp_buf.data_ptr(), vp_buf.data_ptr(), g_out.data_ptr(),
        g_lse.data_ptr(), scratch.data_ptr(), kwds_buf.data_ptr(), vwds_buf.data_ptr(),
    )

    with kernel_resolution_guard(f"MiniMax i4mr h{heads} multi-tile extend CUDA graph"):
        # Warm up on fixed buffers, then capture.
        ext.launch(
            q, kp_buf, vp_buf, table, lengths, cu, selected, g_out, g_lse, scratch, kwds_buf, vwds_buf,
            scalars=[rows, batch, n_pages, n_pages],
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ext.launch(
                q, kp_buf, vp_buf, table, lengths, cu, selected, g_out, g_lse, scratch, kwds_buf, vwds_buf,
                scalars=[rows, batch, n_pages, n_pages],
            )

        # Replays 1 & 2 (Layer A signs): bitwise identical to eager_a, 0 allocs, stable addresses!
        for _ in range(2):
            g_out.fill_(-91.0)
            g_lse.fill_(-91.0)
            allocated = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated
            assert (
                q.data_ptr(), kp_buf.data_ptr(), vp_buf.data_ptr(), g_out.data_ptr(),
                g_lse.data_ptr(), scratch.data_ptr(), kwds_buf.data_ptr(), vwds_buf.data_ptr(),
            ) == stable_ptrs
            assert torch.equal(g_out, eager_a)
            assert torch.equal(g_lse, eager_lse_a)
            assert torch.equal(q, q_before)

        # Dynamic sign-pointer probe: update vwds_buf in-place without repacking -> output MUST change!
        vwds_buf.copy_(vwds_b)
        g_out.fill_(-91.0)
        graph.replay()
        torch.cuda.synchronize()
        assert not torch.equal(g_out[:rows], eager_a[:rows]), "Captured extend graph ignored live v_signs update!"

        # Replays 3 & 4 (distinct Layer B signs, coherent cache packed in-place -> NO recapture!).
        _pack_and_seal_rht(kp_buf, vp_buf, kwds_b, vwds_b)
        kwds_buf.copy_(kwds_b)
        vwds_buf.copy_(vwds_b)
        eager_b = torch.full_like(q, -91.0)
        eager_lse_b = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
        ext.launch(
            q, kp_buf, vp_buf, table, lengths, cu, selected, eager_b, eager_lse_b, scratch, kwds_buf, vwds_buf,
            scalars=[rows, batch, n_pages, n_pages],
        )
        torch.cuda.synchronize()
        oracle_b, oracle_lse_b = _torch_minimax_i4mr_oracle(
            q, kp_buf, vp_buf, kl, vl, n_pages, selected, visible, ks_b, vs_b, heads=heads, rows=rows,
        )
        for sl_name, sl in check_slices:
            _assert_close_to_oracle(
                eager_b[sl], oracle_b[sl],
                label=f"minimax_i4mr_extend_graph_layerB_h{heads}_{sl_name}",
            )
            assert (eager_lse_b[sl] - oracle_lse_b[sl]).abs().max().item() < 0.05
        assert not torch.equal(eager_b[:rows], eager_a[:rows])

        for _ in range(2):
            g_out.fill_(-91.0)
            g_lse.fill_(-91.0)
            allocated = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated
            assert (
                q.data_ptr(), kp_buf.data_ptr(), vp_buf.data_ptr(), g_out.data_ptr(),
                g_lse.data_ptr(), scratch.data_ptr(), kwds_buf.data_ptr(), vwds_buf.data_ptr(),
            ) == stable_ptrs
            assert torch.equal(g_out, eager_b)
            assert torch.equal(g_lse, eager_lse_b)
            assert torch.equal(q, q_before)
            assert (g_out[rows:] == -91.0).all() and (g_lse[rows:] == -91.0).all()
            assert (g_out[empty_row] == 0).all() and torch.isneginf(g_lse[empty_row]).all()


@pytest.mark.parametrize("heads", [4, 2])
def test_minimax_i4mr_big_pid_spec_invariance_and_cuda_graph_gpu(heads: int) -> None:
    require_b12x()
    device = torch.device("cuda")
    qh = heads * 16
    kl = gqa_record_layout(heads, 128, 0, "i4m")
    vl = gqa_record_layout(heads, 128, 0, "i4m")
    kp_layout = gqa_bms_page_layout(kl, page_rows=64)
    vp_layout = gqa_bms_page_layout(vl, page_rows=64)
    plane_c = heads * 128
    stage_c = 2 * plane_c

    (ks, vs), (kwds, vwds) = _make_signs(layer=29 + heads, device=device)

    # Big-PID > 2^31 bytes per plane!
    high = (1 << 31) // kp_layout.page_stride_bytes + 3
    assert high * kp_layout.page_stride_bytes > (1 << 31)
    n_live_pages = 4  # high+0..high+2 sealed, high+3 open; high+4 OOB sentinel
    total_pages = high + n_live_pages + 1
    sentinel_pid = high + n_live_pages
    kp = torch.empty((total_pages, kp_layout.page_stride_bytes), device=device, dtype=torch.uint8)
    vp = torch.empty((total_pages, vp_layout.page_stride_bytes), device=device, dtype=torch.uint8)
    try:
        kp[0].fill_(0x5A)
        vp[0].fill_(0x5A)
        kp[sentinel_pid].fill_(0xA5)
        vp[sentinel_pid].fill_(0xA5)

        n_tok = 212
        k = _make_biased((n_tok, heads, 128), device=device, seed=4936 + heads)
        v = _make_biased((n_tok, heads, 128), device=device, seed=4937 + heads)
        slots = torch.arange(high * 64, high * 64 + n_tok, device=device, dtype=torch.int64)
        stage1 = torch.zeros((1, 64, stage_c), device=device, dtype=torch.bfloat16)
        lr = torch.empty((128, stage_c), device=device, dtype=torch.bfloat16)
        ss_0 = torch.zeros((64,), device=device, dtype=torch.int32)
        ss_neg1 = torch.full((128,), -1, device=device, dtype=torch.int32)

        pack = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format="i4mr", live_rows=False)
        seal_s = minimax.compile_minimax_bms_seal_aot(heads=heads, kv_format="i4m")
        seal_lr = minimax.compile_minimax_bms_seal_from_aot(heads=heads, kv_format="i4m")

        # Chunk 1+2: page high+0 in staging -> seal with unrotated i4m sealer + OOB sentinel check.
        pack.launch(k[:30], v[:30], slots[:30], kp, vp, stage1, ss_0[:30], None, kwds, vwds,
                    scalars=[30, 64 * stage_c, 0])
        pack.launch(k[30:64], v[30:64], slots[30:64], kp, vp, stage1, ss_0[:34], None, kwds, vwds,
                    scalars=[34, 64 * stage_c, 0])
        seal_s.launch(
            stage1, kp,
            torch.tensor([0, 0, 0], device=device, dtype=torch.int32),
            torch.tensor([high, sentinel_pid, -1], device=device, dtype=torch.int32),
            scalars=[64 * stage_c, sentinel_pid, 3],
        )
        seal_s.launch(
            stage1[:, :, plane_c:], vp,
            torch.tensor([0, 0, 0], device=device, dtype=torch.int32),
            torch.tensor([high, sentinel_pid, -1], device=device, dtype=torch.int32),
            scalars=[64 * stage_c, sentinel_pid, 3],
        )
        # Chunk 3: interior pages high+1, high+2 via launch_rows (staging=None, ss=-1).
        pack.launch(k[64:192], v[64:192], slots[64:192], kp, vp, None, ss_neg1, lr, kwds, vwds,
                    scalars=[128, 64 * stage_c, stage_c])
        seal_lr.launch(
            lr, kp,
            torch.tensor([0, 64, 0], device=device, dtype=torch.int32),
            torch.tensor([high + 1, high + 2, sentinel_pid], device=device, dtype=torch.int32),
            scalars=[sentinel_pid, 3],
        )
        seal_lr.launch(
            lr[:, plane_c:], vp,
            torch.tensor([0, 64, 0], device=device, dtype=torch.int32),
            torch.tensor([high + 1, high + 2, sentinel_pid], device=device, dtype=torch.int32),
            scalars=[sentinel_pid, 3],
        )
        # Chunk 4: trailing open page high+3.
        pack.launch(k[192:], v[192:], slots[192:], kp, vp, stage1, ss_0[: n_tok - 192], None, kwds, vwds,
                    scalars=[n_tok - 192, 64 * stage_c, 0])
        torch.cuda.synchronize()

        assert (kp[0] == 0x5A).all() and (vp[0] == 0x5A).all()
        assert (kp[sentinel_pid] == 0xA5).all() and (vp[sentinel_pid] == 0xA5).all()

        cap = 64
        gen = torch.Generator(device=device).manual_seed(4938 + heads)
        q64 = (torch.randn((cap, qh, 128), generator=gen, device=device) * 0.4).bfloat16()
        q64_before = q64.clone()
        table = (torch.arange(n_live_pages, device=device, dtype=torch.int32) + high).repeat(cap, 1).contiguous()
        lengths = torch.tensor([1 + (i * 3) % n_tok for i in range(cap)], device=device, dtype=torch.int32)
        cu = torch.arange(cap + 1, device=device, dtype=torch.int32)
        selected = torch.full((heads, cap, 16), -1, device=device, dtype=torch.int32)
        for h in range(heads):
            for r in range(cap):
                nb = (int(lengths[r].item()) + 127) // 128
                selected[h, r, :nb] = torch.arange(nb, device=device, dtype=torch.int32)

        dec = minimax_attention.compile_minimax_attention_aot(
            max_rows=cap, max_batch=cap, mode="decode",
            query_heads=qh, kv_heads=heads, kv_format="i4mr", live_rows=False,
        )
        ext = minimax_attention.compile_minimax_attention_aot(
            max_rows=cap, max_batch=cap, mode="extend",
            query_heads=qh, kv_heads=heads, kv_format="i4mr", live_rows=False,
        )
        scratch = torch.empty(dec.scratch_bytes(cap)["scratch"], device=device, dtype=torch.uint8)
        ext_scratch = torch.empty(ext.scratch_bytes(cap)["scratch"], device=device, dtype=torch.uint8)
        out64 = torch.full_like(q64, -91.0)
        lse64 = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)

        with kernel_resolution_guard(f"MiniMax i4mr h{heads} big-pid spec==decode + CUDA graph"):
            dec.launch(
                q64, kp, vp, table, lengths, cu, selected, out64, lse64, scratch, kwds, vwds,
                scalars=[cap, cap, n_live_pages, total_pages],
            )
            torch.cuda.synchronize()
            assert torch.equal(q64, q64_before)

            # Check last row against independent Torch oracle (both decode and extend at big-pid > 2^31!).
            kd = torch.cat([_unpack_planar_page(kp[high + p], kl, True) for p in range(n_live_pages)], dim=0)
            vd = torch.cat([_unpack_planar_page(vp[high + p], vl, True) for p in range(n_live_pages)], dim=0)
            r = cap - 1
            vis = int(lengths[r].item())
            qr_r = _rot_strided32(q64[r : r + 1], ks)[0].to(device)
            oracle_f32 = torch.zeros((qh, 128), device=device, dtype=torch.float32)
            for h in range(heads):
                qr = qr_r[h * 16 : (h + 1) * 16].double()
                kr = kd[:vis, h].double()
                vr = vd[:vis, h].double()
                oracle_f32[h * 16 : (h + 1) * 16] = (
                    torch.softmax(qr @ kr.T * (128 ** -0.5), dim=-1) @ vr
                ).float()
            oracle_r = _inv_strided32(oracle_f32, vs).to(device)
            _assert_close_to_oracle(out64[r], oracle_r, label=f"minimax_i4mr_big_pid_decode_h{heads}")

            ext_out = torch.full_like(q64, -91.0)
            ext_lse = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
            ext.launch(
                q64, kp, vp, table, lengths, cu, selected, ext_out, ext_lse, ext_scratch, kwds, vwds,
                scalars=[cap, cap, n_live_pages, total_pages],
            )
            torch.cuda.synchronize()
            assert torch.equal(q64, q64_before)
            _assert_close_to_oracle(ext_out[r], oracle_r, label=f"minimax_i4mr_big_pid_extend_h{heads}")

            # Strict spec == decode bitwise invariance across rows = 1, 2, 4, 8, 16, 32, 64!
            for sub in (1, 2, 4, 8, 16, 32):
                sub_out = torch.full_like(q64, -91.0)
                sub_lse = torch.full((cap, qh), -91.0, device=device, dtype=torch.float32)
                dec.launch(
                    q64, kp, vp, table, lengths, cu, selected, sub_out, sub_lse, scratch, kwds, vwds,
                    scalars=[sub, sub, n_live_pages, total_pages],
                )
                torch.cuda.synchronize()
                assert torch.equal(sub_out[:sub], out64[:sub]), f"MiniMax i4mr spec!=decode at rows={sub}"
                assert torch.equal(sub_lse[:sub], lse64[:sub]), f"MiniMax i4mr LSE spec!=decode at rows={sub}"
                assert (sub_out[sub:] == -91.0).all() and (sub_lse[sub:] == -91.0).all()
                assert torch.equal(q64, q64_before)

            # Frozen CUDA graph capture & repeated replay (0 allocs, query unmutated!).
            g_out = torch.full_like(q64, -91.0)
            g_lse = torch.full_like(lse64, -91.0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dec.launch(
                    q64, kp, vp, table, lengths, cu, selected, g_out, g_lse, scratch, kwds, vwds,
                    scalars=[cap, cap, n_live_pages, total_pages],
                )
            for _ in range(3):
                g_out.fill_(-91.0)
                g_lse.fill_(-91.0)
                allocated = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == allocated
                assert torch.equal(g_out, out64)
                assert torch.equal(g_lse, lse64)
                assert torch.equal(q64, q64_before)
            assert (kp[0] == 0x5A).all() and (vp[0] == 0x5A).all()
            assert (kp[sentinel_pid] == 0xA5).all() and (vp[sentinel_pid] == 0xA5).all()
    finally:
        del kp, vp
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 3. MiMo-V2 V-only i8:i4mr GPU Oracle, Sealer Reuse, Big-PID & CUDA Graph
# ---------------------------------------------------------------------------


def _torch_mimo_i8_i4mr_oracle(
    q: torch.Tensor,
    cache_pages: torch.Tensor,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    v_signs: torch.Tensor,
    *,
    kv_heads: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Independent Torch oracle for V-only MiMo ``i8:i4mr``: unrotated Q & INT8 K,
    rotated BMS V (open or sealed), FP32 PV accumulation, then FP32 inverse RHT_128 + BF16."""
    layout = integer_record_layout(kv_heads, 192, 128, "i8:i4m")
    rows, heads, _ = q.shape
    group = heads // kv_heads
    unpacked: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_page(pid: int):
        if pid not in unpacked:
            kp, vp = unpack_gqa_bms_page_torch(cache_pages[pid], layout, page_rows=64)
            assert vp is not None
            unpacked[pid] = (kp, vp)
        return unpacked[pid]

    outs = []
    shared_table = page_table.shape[0] == 1
    for r in range(rows):
        pos = int(positions[r].item())
        if pos < 0:
            outs.append(torch.zeros((heads, 128), dtype=torch.float32, device=q.device))
            continue
        n_keys = pos + 1
        n_pages = (n_keys + 63) // 64
        pt_row = page_table[0] if shared_table else page_table[r]
        ks, vs = [], []
        for pi in range(n_pages):
            kp, vp = _get_page(int(pt_row[pi].item()))
            ks.append(kp)
            vs.append(vp)
        k_seq = torch.cat(ks, dim=0)[:n_keys]
        v_seq = torch.cat(vs, dim=0)[:n_keys]
        qr = q[r].view(kv_heads, group, 192).float()
        kf = k_seq.permute(1, 0, 2).float()
        vf = v_seq.permute(1, 0, 2).float()
        scores = torch.einsum("hgd,hnd->hgn", qr, kf) * softmax_scale
        probs = torch.softmax(scores, dim=-1).to(torch.bfloat16).float()
        o = torch.einsum("hgn,hnd->hgd", probs, vf).reshape(heads, 128)
        outs.append(o)
    stacked = torch.stack(outs, dim=0)
    return _inv_strided32(stacked, v_signs).to(q.device)


@pytest.mark.parametrize("fam", ["mimo", "mimo2", "mimop", "mimop2"])
def test_mimo_i8_i4mr_e2e_oracle_and_seal_gpu(fam: str) -> None:
    require_b12x()
    device = torch.device("cuda")
    g = _MIMO_GEOMS[fam]
    kv_heads, heads = g.full_kv_heads, g.heads
    rec = integer_record_layout(kv_heads, 192, 128, "i8:i4m")
    page = integer_page_layout(kv_heads, 192, 128, "i8:i4m", page_rows=64)
    c = integer_bms_channels(rec)
    assert c == kv_heads * 128

    (_, vs), (_, vwds) = _make_signs(layer=41 + kv_heads, device=device)

    n_pages, n_tokens = 4, 212
    qkv = _make_biased((n_tokens, g.qkv_width("full")), device=device, seed=4941 + kv_heads)
    cos_sin = _make_mimo_cos_sin(n_tokens + 8, g.rope_theta("full"), device=device)
    positions = torch.arange(n_tokens, device=device, dtype=torch.int64)
    slots = torch.arange(n_tokens, device=device, dtype=torch.int64)

    # 1. Reference unrotated BF16 and unrotated i8:i4m post writes.
    q_bf16 = torch.empty((n_tokens, heads, 192), device=device, dtype=torch.bfloat16)
    kv_bf16 = torch.empty((n_tokens, g.record_elems("full")), device=device, dtype=torch.bfloat16)
    post_bf16 = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=n_tokens, kv="bf16")
    post_bf16.launch(qkv, positions, cos_sin, slots, q_bf16, kv_bf16, scalars=(n_tokens,))

    q_unrot = torch.empty_like(q_bf16)
    cache_unrot = torch.full((n_pages, page.page_stride_bytes), 0xA5, device=device, dtype=torch.uint8)
    stage_unrot = torch.full((2, 64, c), -91.0, device=device, dtype=torch.bfloat16)
    lr_unrot = torch.full((n_tokens, c), -91.0, device=device, dtype=torch.bfloat16)
    ss = torch.full((n_tokens,), -1, device=device, dtype=torch.int32)
    ss[:64] = 0
    ss[192:] = 1
    post_unrot = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=n_tokens, kv="i8:i4m")
    post_unrot.launch(
        qkv, positions, cos_sin, slots, q_unrot, cache_unrot, stage_unrot, ss, lr_unrot,
        scalars=(n_tokens, 64 * c, c),
    )

    # 2. V-only rotated i8:i4mr post write (v_signs only, NO k_signs!).
    q_rht = torch.full_like(q_bf16, -91.0)
    cache_rht = torch.full((n_pages, page.page_stride_bytes), 0xA5, device=device, dtype=torch.uint8)
    stage_rht = torch.full((2, 64, c), -91.0, device=device, dtype=torch.bfloat16)
    lr_rht = torch.full((n_tokens, c), -91.0, device=device, dtype=torch.bfloat16)
    post_rht = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=n_tokens, kv="i8:i4mr", live_rows=False)
    post_rht.launch(
        qkv, positions, cos_sin, slots, q_rht, cache_rht, stage_rht, ss, lr_rht, vwds,
        scalars=(n_tokens, 64 * c, c),
    )
    torch.cuda.synchronize()

    # Q is 100% untouched!
    assert torch.equal(q_rht, q_bf16)
    assert torch.equal(q_rht, q_unrot)
    # Unrotated K (192-dim INT8) and rotated V (128-dim BMS) match exact bitwise reference!
    k_bf_ref = kv_bf16[:, : kv_heads * 192].reshape(n_tokens, kv_heads, 192)
    v_bf_ref = kv_bf16[:, kv_heads * 192 :].reshape(n_tokens, kv_heads, 128)
    vr_ref = _rot_strided32(v_bf_ref, vs)
    assert torch.equal(lr_rht.cpu(), vr_ref.reshape(n_tokens, c))
    assert torch.equal(stage_rht[0].cpu(), vr_ref[:64].reshape(64, c))
    assert torch.equal(stage_rht[1, : n_tokens - 192].cpu(), vr_ref[192:].reshape(n_tokens - 192, c))
    assert (stage_rht[1, n_tokens - 192 :] == -91.0).all()

    expected_recs = pack_gqa_record_torch(k_bf_ref.cpu(), vr_ref, rec)
    for p in range(n_pages):
        t0, t1 = p * 64, min((p + 1) * 64, n_tokens)
        actual_recs = cache_rht[p, : (t1 - t0) * rec.record_bytes].cpu().reshape(t1 - t0, rec.record_bytes)
        assert torch.equal(actual_recs, expected_recs[t0:t1])
        # Verify INT8 K payload+scales+zps are bitwise identical to unrotated i8:i4m!
        kp_rht, _ = unpack_gqa_bms_page_torch(cache_rht[p], rec, page_rows=64)
        kp_unr, _ = unpack_gqa_bms_page_torch(cache_unrot[p], rec, page_rows=64)
        assert torch.equal(kp_rht[: t1 - t0], kp_unr[: t1 - t0])
        assert torch.count_nonzero(cache_rht[p, page.headers_offset :]) == 0

    # Save open-only snapshots before sealing (both rotated and unrotated!).
    cache_open = cache_rht.clone()
    cache_unrot_open = cache_unrot.clone()

    # Reuse UNROTATED i8:i4m sealers (page 0 from staging, pages 1..2 from launch_rows; page 3 open).
    seal_s = ma.compile_mimo_bms_seal_aot(g, kv="i8:i4m")
    seal_lr = ma.compile_mimo_bms_seal_from_aot(g, kv="i8:i4m")
    s_slots = torch.tensor([0], device=device, dtype=torch.int32)
    s_pids = torch.tensor([0], device=device, dtype=torch.int32)
    lr_starts = torch.tensor([64, 128], device=device, dtype=torch.int32)
    lr_pids = torch.tensor([1, 2], device=device, dtype=torch.int32)
    seal_s.launch(stage_rht, cache_rht, s_slots, s_pids, scalars=(64 * c, n_pages, 1))
    seal_lr.launch(lr_rht, cache_rht, lr_starts, lr_pids, scalars=(n_pages, 2))
    seal_s.launch(stage_unrot, cache_unrot, s_slots, s_pids, scalars=(64 * c, n_pages, 1))
    seal_lr.launch(lr_unrot, cache_unrot, lr_starts, lr_pids, scalars=(n_pages, 2))
    torch.cuda.synchronize()

    # 3. Decode (splits=1, 2, 4) & Prefill (1024 B scratch) readers on BOTH open & mixed sealed+open,
    #    PLUS end-to-end cross-check against unrotated i8:i4m readers & unrotated BF16 reference!
    dec = ma.compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv="i8:i4mr", live_rows=False)
    pre = ma.compile_mimo_attention_aot(g, kind="full", route="prefill", max_rows=4096, kv="i8:i4mr", live_rows=False)
    dec_unrot = ma.compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv="i8:i4m", live_rows=False)
    pre_unrot = ma.compile_mimo_attention_aot(g, kind="full", route="prefill", max_rows=4096, kv="i8:i4m", live_rows=False)
    assert pre.scratch_bytes(4096)["scratch"] == 1024
    dec_scratch = torch.empty(dec.scratch_bytes(64)["scratch"], device=device, dtype=torch.uint8)
    pre_scratch = torch.empty(1024, device=device, dtype=torch.uint8)

    table = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int32)
    eval_pos = torch.tensor([0, 31, 63, 64, 127, 191, 192, n_tokens - 1, -1], device=device, dtype=torch.int64)
    eval_q = torch.cat([q_rht[eval_pos[:-1]], q_rht[:1]], dim=0).contiguous()
    eval_q_before = eval_q.clone()
    prefill_rows = 21  # spans 6 prefill CTAs (4 tokens/CTA -> last CTA partial!)
    pre_pos = torch.arange(n_tokens - prefill_rows, n_tokens, device=device, dtype=torch.int64)
    pre_q = q_rht[n_tokens - prefill_rows :].contiguous()
    pre_q_before = pre_q.clone()

    dec_bf16_unrot = _torch_mimo_unrot_bf16_oracle(
        eval_q, k_bf_ref, v_bf_ref, eval_pos, kv_heads=kv_heads, softmax_scale=g.softmax_scale,
    )
    pre_bf16_unrot = _torch_mimo_unrot_bf16_oracle(
        pre_q, k_bf_ref, v_bf_ref, pre_pos, kv_heads=kv_heads, softmax_scale=g.softmax_scale,
    )

    for label, physical, physical_unrot in (
        ("open", cache_open, cache_unrot_open),
        ("mixed_sealed_open", cache_rht, cache_unrot),
    ):
        # Unrotated i8:i4m decode & prefill outputs on the exact same unrotated Q/K/V inputs.
        out_dec_unrot = torch.full((len(eval_pos) + 3, heads, 128), -91.0, device=device, dtype=torch.bfloat16)
        dec_unrot.launch(
            eval_q, physical_unrot, eval_pos, table, out_dec_unrot, dec_scratch,
            scalars=(len(eval_pos), 0, 2),
        )
        out_pre_unrot = torch.full((prefill_rows + 3, heads, 128), -91.0, device=device, dtype=torch.bfloat16)
        pre_unrot.launch(
            pre_q, physical_unrot, pre_pos, table, out_pre_unrot, pre_scratch,
            scalars=(prefill_rows, 0),
        )
        torch.cuda.synchronize()

        # Decode across splits=1, 2, 4 + poisoned tail + empty pos=-1 -> 0.
        dec_oracle = _torch_mimo_i8_i4mr_oracle(
            eval_q, physical, table, eval_pos, vs, kv_heads=kv_heads, softmax_scale=g.softmax_scale,
        )
        for splits in (1, 2, 4):
            out = torch.full((len(eval_pos) + 3, heads, 128), -91.0, device=device, dtype=torch.bfloat16)
            dec.launch(
                eval_q, physical, eval_pos, table, out, dec_scratch, vwds,
                scalars=(len(eval_pos), 0, splits),
            )
            torch.cuda.synchronize()
            assert torch.equal(eval_q, eval_q_before)
            assert (out[len(eval_pos) :] == -91.0).all()
            assert (out[len(eval_pos) - 1] == 0).all()
            _assert_close_to_oracle(
                out[: len(eval_pos) - 1], dec_oracle[:-1],
                label=f"mimo_{fam}_i8_i4mr_decode_s{splits}_{label}",
            )
            _assert_close_to_oracle(
                out[: len(eval_pos) - 1], out_dec_unrot[: len(eval_pos) - 1],
                label=f"mimo_{fam}_i8_i4mr_vs_unrot_decode_s{splits}_{label}",
                cos_min=0.985, rel_l2_max=0.18,
            )
            _assert_close_to_oracle(
                out[: len(eval_pos) - 1], dec_bf16_unrot[:-1],
                label=f"mimo_{fam}_i8_i4mr_vs_bf16_decode_s{splits}_{label}",
                cos_min=0.985, rel_l2_max=0.18,
            )

        # Prefill (fused inverse via dead K/V SMEM, 1024 B scratch) + poisoned tail.
        pre_oracle = _torch_mimo_i8_i4mr_oracle(
            pre_q, physical, table, pre_pos, vs, kv_heads=kv_heads, softmax_scale=g.softmax_scale,
        )
        out_p = torch.full((prefill_rows + 3, heads, 128), -91.0, device=device, dtype=torch.bfloat16)
        pre.launch(
            pre_q, physical, pre_pos, table, out_p, pre_scratch, vwds,
            scalars=(prefill_rows, 0),
        )
        torch.cuda.synchronize()
        assert torch.equal(pre_q, pre_q_before)
        assert (out_p[prefill_rows:] == -91.0).all()
        _assert_close_to_oracle(
            out_p[:prefill_rows], pre_oracle, label=f"mimo_{fam}_i8_i4mr_prefill_{label}",
        )
        _assert_close_to_oracle(
            out_p[:prefill_rows], out_pre_unrot[:prefill_rows],
            label=f"mimo_{fam}_i8_i4mr_vs_unrot_prefill_{label}",
            cos_min=0.985, rel_l2_max=0.18,
        )
        _assert_close_to_oracle(
            out_p[:prefill_rows], pre_bf16_unrot,
            label=f"mimo_{fam}_i8_i4mr_vs_bf16_prefill_{label}",
            cos_min=0.985, rel_l2_max=0.18,
        )

    # Negative sign/layer coherence check: wrong layer's v_signs MUST fail cross-check!
    _, (_, vwds_bad) = _make_signs(layer=97 + kv_heads, device=device)
    out_dec_bad = torch.full((len(eval_pos) + 3, heads, 128), -91.0, device=device, dtype=torch.bfloat16)
    dec.launch(eval_q, cache_rht, eval_pos, table, out_dec_bad, dec_scratch, vwds_bad, scalars=(len(eval_pos), 0, 2))
    out_pre_bad = torch.full((prefill_rows + 3, heads, 128), -91.0, device=device, dtype=torch.bfloat16)
    pre.launch(pre_q, cache_rht, pre_pos, table, out_pre_bad, pre_scratch, vwds_bad, scalars=(prefill_rows, 0))
    torch.cuda.synchronize()
    bad_dec_cos = F.cosine_similarity(
        out_dec_bad[: len(eval_pos) - 1].float().reshape(1, -1),
        dec_bf16_unrot[:-1].float().reshape(1, -1),
    ).item()
    bad_pre_cos = F.cosine_similarity(
        out_pre_bad[:prefill_rows].float().reshape(1, -1),
        pre_bf16_unrot.float().reshape(1, -1),
    ).item()
    assert bad_dec_cos < 0.5, f"mimo {fam} decode: mismatched v_signs unexpectedly close (cos={bad_dec_cos:.4f})"
    assert bad_pre_cos < 0.5, f"mimo {fam} prefill: mismatched v_signs unexpectedly close (cos={bad_pre_cos:.4f})"

    # rows=0 leaves poisoned outputs untouched on both decode and prefill.
    out0 = torch.full((4, heads, 128), -91.0, device=device, dtype=torch.bfloat16)
    dec.launch(eval_q[:4], cache_rht, eval_pos[:4], table, out0, dec_scratch, vwds, scalars=(0, 0, 2))
    pre.launch(pre_q[:4], cache_rht, pre_pos[:4], table, out0, pre_scratch, vwds, scalars=(0, 0))
    torch.cuda.synchronize()
    assert (out0 == -91.0).all()


@pytest.mark.parametrize("fam", ["mimo", "mimo2", "mimop", "mimop2"])
def test_mimo_i8_i4mr_prefill_cuda_graph_gpu(fam: str) -> None:
    """Frozen CUDA graph capture & replay for MiMo V-only i8:i4mr prefill (multi-CTA, 1024 B scratch).

    Verifies stable device addresses, 0 replay allocations, post-capture page sealing, bitwise-identical
    outputs across multiple replays, AND distinct v_signs swapped in-place across replays of the SAME
    captured graph without recapture.
    """
    require_b12x()
    device = torch.device("cuda")
    g = _MIMO_GEOMS[fam]
    kv_heads, heads = g.full_kv_heads, g.heads
    rec = integer_record_layout(kv_heads, 192, 128, "i8:i4m")
    page = integer_page_layout(kv_heads, 192, 128, "i8:i4m", page_rows=64)
    c = integer_bms_channels(rec)

    (_, vs_a), (_, vwds_a) = _make_signs(layer=47 + kv_heads, device=device)
    (_, vs_b), (_, vwds_b) = _make_signs(layer=89 + kv_heads, device=device)

    n_pages, n_tokens = 4, 212
    qkv = _make_biased((n_tokens, g.qkv_width("full")), device=device, seed=4971 + kv_heads)
    cos_sin = _make_mimo_cos_sin(n_tokens + 8, g.rope_theta("full"), device=device)
    positions = torch.arange(n_tokens, device=device, dtype=torch.int64)
    slots = torch.arange(n_tokens, device=device, dtype=torch.int64)
    ss = torch.full((n_tokens,), -1, device=device, dtype=torch.int32)
    ss[:64] = 0
    ss[192:] = 1

    post_rht = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=n_tokens, kv="i8:i4mr", live_rows=False)
    seal_s = ma.compile_mimo_bms_seal_aot(g, kv="i8:i4m")
    seal_lr = ma.compile_mimo_bms_seal_from_aot(g, kv="i8:i4m")
    pre = ma.compile_mimo_attention_aot(g, kind="full", route="prefill", max_rows=4096, kv="i8:i4mr", live_rows=False)
    assert pre.scratch_bytes(4096)["scratch"] == 1024

    q_all = torch.empty((n_tokens, heads, 192), device=device, dtype=torch.bfloat16)
    cache_buf = torch.full((n_pages, page.page_stride_bytes), 0xA5, device=device, dtype=torch.uint8)
    stage_buf = torch.full((2, 64, c), -91.0, device=device, dtype=torch.bfloat16)
    lr_buf = torch.full((n_tokens, c), -91.0, device=device, dtype=torch.bfloat16)
    s_slots = torch.tensor([0], device=device, dtype=torch.int32)
    s_pids = torch.tensor([0], device=device, dtype=torch.int32)
    lr_starts = torch.tensor([64, 128], device=device, dtype=torch.int32)
    lr_pids = torch.tensor([1, 2], device=device, dtype=torch.int32)

    # Pack Layer A and seal page 0 only; leave pages 1..2 open until after CUDA graph capture!
    post_rht.launch(
        qkv, positions, cos_sin, slots, q_all, cache_buf, stage_buf, ss, lr_buf, vwds_a,
        scalars=(n_tokens, 64 * c, c),
    )
    seal_s.launch(stage_buf, cache_buf, s_slots, s_pids, scalars=(64 * c, n_pages, 1))
    torch.cuda.synchronize()

    prefill_rows = 21  # 6 prefill CTAs (last CTA partial) + 3 poisoned tail rows
    table = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int32)
    pre_pos = torch.arange(n_tokens - prefill_rows, n_tokens, device=device, dtype=torch.int64)
    pre_q = q_all[n_tokens - prefill_rows :].contiguous()
    pre_q_before = pre_q.clone()
    pre_scratch = torch.empty(1024, device=device, dtype=torch.uint8)
    vwds_buf = vwds_a.clone()
    out_g = torch.full((prefill_rows + 3, heads, 128), -91.0, device=device, dtype=torch.bfloat16)
    stable_ptrs = (
        pre_q.data_ptr(), cache_buf.data_ptr(), pre_pos.data_ptr(), table.data_ptr(),
        out_g.data_ptr(), pre_scratch.data_ptr(), vwds_buf.data_ptr(),
    )

    with kernel_resolution_guard(f"MiMo {fam} i8:i4mr prefill CUDA graph"):
        # Warm up & capture graph BEFORE sealing pages 1..2!
        pre.launch(pre_q, cache_buf, pre_pos, table, out_g, pre_scratch, vwds_buf, scalars=(prefill_rows, 0))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pre.launch(pre_q, cache_buf, pre_pos, table, out_g, pre_scratch, vwds_buf, scalars=(prefill_rows, 0))

        # Now seal pages 1..2 from launch_rows and replay SAME graph twice (Layer A signs)!
        seal_lr.launch(lr_buf, cache_buf, lr_starts, lr_pids, scalars=(n_pages, 2))
        torch.cuda.synchronize()

        eager_a = torch.full_like(out_g, -91.0)
        pre.launch(pre_q, cache_buf, pre_pos, table, eager_a, pre_scratch, vwds_buf, scalars=(prefill_rows, 0))
        torch.cuda.synchronize()
        oracle_a = _torch_mimo_i8_i4mr_oracle(
            pre_q, cache_buf, table, pre_pos, vs_a, kv_heads=kv_heads, softmax_scale=g.softmax_scale,
        )
        _assert_close_to_oracle(eager_a[:prefill_rows], oracle_a, label=f"mimo_{fam}_prefill_graph_layerA")

        for _ in range(2):
            out_g.fill_(-91.0)
            allocated = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated
            assert (
                pre_q.data_ptr(), cache_buf.data_ptr(), pre_pos.data_ptr(), table.data_ptr(),
                out_g.data_ptr(), pre_scratch.data_ptr(), vwds_buf.data_ptr(),
            ) == stable_ptrs
            assert torch.equal(out_g, eager_a)
            assert (out_g[prefill_rows:] == -91.0).all()
            assert torch.equal(pre_q, pre_q_before)

        # Dynamic sign-pointer probe: swap vwds_buf in-place without repacking cache -> MUST diverge!
        vwds_buf.copy_(vwds_b)
        out_g.fill_(-91.0)
        graph.replay()
        torch.cuda.synchronize()
        assert not torch.equal(out_g[:prefill_rows], eager_a[:prefill_rows]), (
            f"MiMo {fam} prefill graph ignored live v_signs update!"
        )

        # Re-pack & seal cache_buf in-place with distinct Layer B v_signs -> replay SAME graph twice!
        cache_buf.fill_(0xA5)
        post_rht.launch(
            qkv, positions, cos_sin, slots, q_all, cache_buf, stage_buf, ss, lr_buf, vwds_b,
            scalars=(n_tokens, 64 * c, c),
        )
        seal_s.launch(stage_buf, cache_buf, s_slots, s_pids, scalars=(64 * c, n_pages, 1))
        seal_lr.launch(lr_buf, cache_buf, lr_starts, lr_pids, scalars=(n_pages, 2))
        torch.cuda.synchronize()
        # Q is untouched across different v_signs!
        assert torch.equal(q_all[n_tokens - prefill_rows :], pre_q_before)

        eager_b = torch.full_like(out_g, -91.0)
        pre.launch(pre_q, cache_buf, pre_pos, table, eager_b, pre_scratch, vwds_buf, scalars=(prefill_rows, 0))
        torch.cuda.synchronize()
        oracle_b = _torch_mimo_i8_i4mr_oracle(
            pre_q, cache_buf, table, pre_pos, vs_b, kv_heads=kv_heads, softmax_scale=g.softmax_scale,
        )
        _assert_close_to_oracle(eager_b[:prefill_rows], oracle_b, label=f"mimo_{fam}_prefill_graph_layerB")
        assert not torch.equal(eager_b[:prefill_rows], eager_a[:prefill_rows])

        for _ in range(2):
            out_g.fill_(-91.0)
            allocated = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated
            assert (
                pre_q.data_ptr(), cache_buf.data_ptr(), pre_pos.data_ptr(), table.data_ptr(),
                out_g.data_ptr(), pre_scratch.data_ptr(), vwds_buf.data_ptr(),
            ) == stable_ptrs
            assert torch.equal(out_g, eager_b)
            assert (out_g[prefill_rows:] == -91.0).all()
            assert torch.equal(pre_q, pre_q_before)


@pytest.mark.parametrize("fam", ["mimo", "mimop"])
def test_mimo_i8_i4mr_big_pid_spec_invariance_and_cuda_graph_gpu(fam: str) -> None:
    require_b12x()
    device = torch.device("cuda")
    g = _MIMO_GEOMS[fam]
    kv_heads, heads = g.full_kv_heads, g.heads
    rec = integer_record_layout(kv_heads, 192, 128, "i8:i4m")
    stride = ma.page_stride_bytes(g, "full", "i8:i4mr")
    c = integer_bms_channels(rec)
    (_, vs), (_, vwds) = _make_signs(layer=53 + kv_heads, device=device)

    # Big-PID > 2^31 bytes!
    num_pages = ((1 << 31) // stride) + 6
    p0, p1, p2 = num_pages - 4, num_pages - 3, num_pages - 2
    assert p0 * stride > (1 << 31)

    pool = torch.empty((num_pages, stride), dtype=torch.uint8, device=device)
    try:
        pool[:8].fill_(0x5A)
        pool[p0].fill_(0xA5)
        pool[p1].fill_(0xA5)
        pool[p2].fill_(0xA5)
        low_snapshot = pool[:8].clone()

        total_tokens = 150  # p0, p1 sealed (128 tokens) + p2 open (22 tokens)
        slots = torch.tensor(
            [p0 * 64 + t for t in range(64)]
            + [p1 * 64 + t for t in range(64)]
            + [p2 * 64 + t for t in range(22)],
            dtype=torch.int64,
            device=device,
        )
        ss = torch.tensor([0] * 64 + [-1] * 64 + [1] * 22, dtype=torch.int32, device=device)
        staging = torch.zeros((2, 64, c), dtype=torch.bfloat16, device=device)
        launch_rows = torch.zeros((total_tokens, c), dtype=torch.bfloat16, device=device)

        post = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=total_tokens, kv="i8:i4mr", live_rows=False)
        seal_s = ma.compile_mimo_bms_seal_aot(g, kv="i8:i4m")
        seal_lr = ma.compile_mimo_bms_seal_from_aot(g, kv="i8:i4m")
        dec = ma.compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv="i8:i4mr", live_rows=False)
        pre = ma.compile_mimo_attention_aot(g, kind="full", route="prefill", max_rows=256, kv="i8:i4mr", live_rows=False)

        qkv = _make_biased((total_tokens, g.qkv_width("full")), device=device, seed=4951 + kv_heads)
        cos_sin = _make_mimo_cos_sin(total_tokens + 8, g.rope_theta("full"), device=device)
        pos_all = torch.arange(total_tokens, dtype=torch.int64, device=device)
        q_all = torch.empty((total_tokens, heads, 192), dtype=torch.bfloat16, device=device)

        post.launch(
            qkv, pos_all, cos_sin, slots, q_all, pool, staging, ss, launch_rows, vwds,
            scalars=(total_tokens, 64 * c, c),
        )
        # Seal p0 from staging (unrotated i8:i4m sealer), leave p1 open until mid-graph-replay!
        seal_s.launch(
            staging, pool,
            torch.tensor([0], dtype=torch.int32, device=device),
            torch.tensor([p0], dtype=torch.int32, device=device),
            scalars=(64 * c, num_pages, 1),
        )
        torch.cuda.synchronize()
        assert torch.equal(pool[:8], low_snapshot)

        table = torch.tensor([[p0, p1, p2]], dtype=torch.int32, device=device)
        q64 = q_all[-64:].contiguous()
        pos64 = pos_all[-64:].contiguous()
        dec_scratch = torch.empty(dec.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
        pre_scratch = torch.empty(1024, dtype=torch.uint8, device=device)
        out_g = torch.full((64, heads, 128), -91.0, dtype=torch.bfloat16, device=device)

        with kernel_resolution_guard(f"MiMo {fam} i8:i4mr big-pid spec==decode + graph"):
            # Warm up and capture CUDA graph BEFORE sealing p1!
            dec.launch(q64, pool, pos64, table, out_g, dec_scratch, vwds, scalars=(64, 0, 4))
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dec.launch(q64, pool, pos64, table, out_g, dec_scratch, vwds, scalars=(64, 0, 4))

            # Now seal p1 from launch_rows and replay SAME graph!
            seal_lr.launch(
                launch_rows, pool,
                torch.tensor([64], dtype=torch.int32, device=device),
                torch.tensor([p1], dtype=torch.int32, device=device),
                scalars=(num_pages, 1),
            )
            torch.cuda.synchronize()

            out_g.fill_(-91.0)
            allocated = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated

            out_eager = torch.full_like(out_g, -91.0)
            dec.launch(q64, pool, pos64, table, out_eager, dec_scratch, vwds, scalars=(64, 0, 4))
            torch.cuda.synchronize()
            assert torch.equal(out_g, out_eager), f"MiMo {fam} i8:i4mr graph != eager after seal"

            # Verify big-pid decode AND prefill against independent Torch oracle!
            small_pages = torch.stack([pool[p0], pool[p1], pool[p2]], dim=0)
            small_table = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
            oracle_tail = _torch_mimo_i8_i4mr_oracle(
                q64[-12:], small_pages, small_table, pos64[-12:], vs,
                kv_heads=kv_heads, softmax_scale=g.softmax_scale,
            )
            _assert_close_to_oracle(out_eager[-12:], oracle_tail, label=f"mimo_{fam}_big_pid_decode")

            out_pre = torch.full((12, heads, 128), -91.0, dtype=torch.bfloat16, device=device)
            pre.launch(q64[-12:].contiguous(), pool, pos64[-12:].contiguous(), table, out_pre, pre_scratch, vwds,
                       scalars=(12, 0))
            torch.cuda.synchronize()
            _assert_close_to_oracle(out_pre, oracle_tail, label=f"mimo_{fam}_big_pid_prefill")

            # Strict spec == decode bitwise invariance across rows = 1, 2, 4, 8, 16, 32, 64!
            for sub in (1, 2, 4, 8, 16, 32):
                out_sub = torch.full_like(out_eager, -91.0)
                dec.launch(q64, pool, pos64, table, out_sub, dec_scratch, vwds, scalars=(sub, 0, 4))
                torch.cuda.synchronize()
                assert torch.equal(out_sub[:sub], out_eager[:sub]), (
                    f"MiMo {fam} i8:i4mr spec!=decode at rows={sub}"
                )
                assert (out_sub[sub:] == -91.0).all()

            assert torch.equal(pool[:8], low_snapshot), f"MiMo {fam} i8:i4mr corrupted lower pool!"
    finally:
        del pool
        torch.cuda.empty_cache()
