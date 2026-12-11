"""BMS (``sealkv_i4``, ``i4m`` / ``i8:i4m``) Wave B validation for:
  - ``#417`` Step-5 CSA selected-position attention + ``step5_bms_seal[_from]_kv_*``
  - ``#414`` Muse Spark ``KvRecordNorm`` / ``QkNormRope``, ``MuseGqaAttention`` (decode,
    split-decode, prefill, ``live_rows``), and ``muse[2]_bms_seal[_from]_kv_*``
  - ``#416`` MiniMax-M3 ``minimax_kv_pack`` (Option (a) ``BmsLaunchRows``), ``minimax_attention``
    (decode & extend, ``heads=4/2``, ``live_rows``), and ``minimax[_h2]_bms_seal[_from]_kv_*``
  - ``#416`` MiMo-V2 per-family sealers ``mimo{f,p}[2]_bms_seal[_from]_kv_*``
  - Review ``#1164`` nit: exhaustive GPU bitwise parity of
    ``_u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg`` vs ``u4x8_asym_f16_1024_fma_mu_to_bf16x2x4``.
"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from ..conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_411 = ROOT / "tests/attention/fixtures/bms-sealkv-i4-vectors.json"
BMS_FORMATS = ("i4m", "i8:i4m")


def _make_biased(shape: tuple[int, ...], *, device: torch.device, seed: int) -> torch.Tensor:
    """Create BF16 activations with persistent per-channel bias + 16-token block drift."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    rows = shape[0]
    rest = shape[1:]
    bias = torch.randn((1, *rest), generator=gen, device=device, dtype=torch.float32) * 2.1
    noise = torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * 0.35
    num_blk = (rows + 15) // 16
    drift = torch.randn((num_blk, 1, *rest), generator=gen, device=device, dtype=torch.float32) * 0.65
    drift = drift.expand(num_blk, 16, *rest).reshape(num_blk * 16, *rest)[:rows]
    return (bias + drift + noise).to(torch.bfloat16).contiguous()


def _assert_close_to_oracle(
    actual: torch.Tensor,
    oracle: torch.Tensor,
    *,
    label: str,
    cos_min: float = 0.9999,
    rel_l2_max: float = 0.015,
) -> None:
    assert actual.shape == oracle.shape, f"{label}: shape mismatch {actual.shape} vs {oracle.shape}"
    assert torch.isfinite(actual).all(), f"{label}: non-finite output"
    assert torch.count_nonzero(actual) > 0, f"{label}: all-zero output"
    af = actual.float().reshape(-1)
    of = oracle.float().reshape(-1)
    cos = F.cosine_similarity(af.unsqueeze(0), of.unsqueeze(0)).item()
    max_diff = (af - of).abs().max().item()
    rel_l2 = (af - of).norm().item() / max(of.norm().item(), 1e-6)
    assert cos > cos_min, f"{label}: cos={cos:.6f} max_diff={max_diff:.5f} rel_l2={rel_l2:.5f}"
    assert rel_l2 < rel_l2_max, f"{label}: rel_l2={rel_l2:.5f} cos={cos:.6f} max_diff={max_diff:.5f}"


def _torch_muse_bms_oracle(
    q: torch.Tensor,
    cache_pages: torch.Tensor,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    *,
    kv_heads: int,
    kv_format: str,
) -> torch.Tensor:
    """Independent Muse Torch oracle: unpack BMS pages then apply Muse's exact BF16 score rounding."""
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import unpack_gqa_bms_page_torch

    layout = integer_record_layout(kv_heads, 64, 64, kv_format)
    rows, heads, _ = q.shape
    group = heads // kv_heads
    unpacked: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_page(pid: int) -> tuple[torch.Tensor, torch.Tensor]:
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
            outs.append(torch.zeros((heads, 64), dtype=torch.bfloat16, device=q.device))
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
        qr = q[r].view(kv_heads, group, 64).double()
        kf = k_seq.permute(1, 0, 2).double()
        vf = v_seq.permute(1, 0, 2).double()
        scores = torch.einsum("hgd,hnd->hgn", qr, kf).bfloat16()
        scores = (scores * 0.125).bfloat16().double()
        probs = torch.softmax(scores, dim=-1).bfloat16().double()
        o = torch.einsum("hgn,hnd->hgd", probs, vf).reshape(heads, 64).bfloat16()
        outs.append(o)
    return torch.stack(outs, dim=0)


def _unpack_planar_page(page_bytes: torch.Tensor, layout, is_bms_plane: bool) -> torch.Tensor:
    """Unpack one planar 64-row KV page (either BMS ``sealkv_i4`` or K1 ``i8``)."""
    from b12x.attention._shared.kv_int_quant import (
        unpack_gqa_bms_page_torch,
        unpack_gqa_record_torch,
    )

    if is_bms_plane:
        plane, _ = unpack_gqa_bms_page_torch(page_bytes, layout, page_rows=64)
        return plane
    rows_view = page_bytes[: 64 * layout.record_bytes].reshape(64, layout.record_bytes)
    plane, _ = unpack_gqa_record_torch(rows_view, layout)
    return plane


def _make_mimo_cos_sin(max_pos: int, theta: float, *, device: torch.device) -> torch.Tensor:
    inv = theta ** (-torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0)
    angles = torch.arange(max_pos, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()


# ---------------------------------------------------------------------------
# 1. CPU Contracts, Fail-Closed Guards, Scalar Validation & Offline AOT Export
# ---------------------------------------------------------------------------


def test_wave_b_bms_contracts_fail_closed_and_non_regression_cpu() -> None:
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_page_layout, integer_record_layout
    from b12x.attention._shared.kv_int_quant import gqa_bms_page_layout, gqa_record_layout
    from b12x.integration.cuteafd import (
        MIMO_V26_PRO,
        MIMO_V2_FLASH,
        _muse_attention,
        gqa_bms_seal,
        mimo_attention as ma,
        minimax,
        minimax_attention,
        muse,
        qwen4moe_core,
        region_attention,
    )
    from b12x.integration.cuteafd._mimo_kernels import MimoGqaAttention

    # 1. Exact page-layout byte contracts across Step-5, Muse, MiniMax, and MiMo.
    vectors = json.loads(FIXTURE_411.read_text(encoding="utf-8"))
    pages_by_name = {entry["name"]: entry for entry in vectors["pages"]}

    # Step-5: 4x192 planar K/V
    step5_k_i4m = gqa_record_layout(4, 192, 0, "i4m")
    step5_k_i8 = gqa_record_layout(4, 192, 0, "i8")
    step5_p_i4m = gqa_bms_page_layout(step5_k_i4m, page_rows=64)
    step5_p_i8 = gqa_bms_page_layout(step5_k_i8, page_rows=64)
    assert step5_k_i4m.record_bytes == 416
    assert step5_p_i4m.header_bytes == 400
    assert step5_p_i4m.page_stride_bytes == 64 * 416 + 4 * 400  # 28,224
    assert step5_k_i8.record_bytes == 816
    assert step5_p_i8.header_bytes == 0
    assert step5_p_i8.page_stride_bytes == 64 * 816  # 52,224

    # Muse: 16x64 (whole) and 8x64 (TP2) combined K+V
    for kv_heads in (16, 8):
        for fmt in BMS_FORMATS:
            rec = integer_record_layout(kv_heads, 64, 64, fmt)
            page = integer_page_layout(kv_heads, 64, 64, fmt)
            assert _muse_attention._record_bytes(kv_heads, "full", fmt) == rec.record_bytes
            assert _muse_attention._page_stride_bytes(kv_heads, "full", fmt) == page.page_stride_bytes
            geo = _muse_attention._integer_geometry(kv_heads, "full", fmt)
            assert geo["k_format"] == ("i4m" if fmt == "i4m" else "i8")
            assert geo["v_format"] == "i4m"
            assert geo["bms_version"] == 1
            assert geo["kv_bms_page_version"] == 1
            assert geo["page_rows"] == 64
            assert geo["header_bytes"] == page.header_bytes
            assert geo["page_stride_bytes"] == page.page_stride_bytes
            assert geo["staging_channels"] == integer_bms_channels(rec)

    # MiniMax: 4x128 and 2x128 planar K/V
    for heads in (4, 2):
        k_i4m = gqa_record_layout(heads, 128, 0, "i4m")
        k_i8 = gqa_record_layout(heads, 128, 0, "i8")
        p_i4m = gqa_bms_page_layout(k_i4m, page_rows=64)
        p_i8 = gqa_bms_page_layout(k_i8, page_rows=64)
        assert p_i4m.header_bytes > 0
        assert p_i4m.page_stride_bytes == 64 * k_i4m.record_bytes + 4 * p_i4m.header_bytes
        assert p_i8.header_bytes == 0
        assert p_i8.page_stride_bytes == 64 * k_i8.record_bytes

    # MiMo: 4x(192|128) matches #411 vector
    mimo_vec = pages_by_name["gqa_rows i4m 4x(192|128)"]
    assert ma.record_bytes(MIMO_V2_FLASH, "full", "i4m") == mimo_vec["record_bytes"]
    assert ma.page_stride_bytes(MIMO_V2_FLASH, "full", "i4m") == (
        64 * mimo_vec["record_bytes"] + 4 * mimo_vec["header_bytes"]
    )

    # 2. Canonical per-family opt-in seal program registries.
    assert set(region_attention.step5_bms_seal_programs().keys()) == {
        "step5_bms_seal_kv_i4m",
        "step5_bms_seal_from_kv_i4m",
        "step5_bms_seal_kv_i8_i4m",
        "step5_bms_seal_from_kv_i8_i4m",
    }
    assert set(muse.muse_bms_seal_programs(heads=128).keys()) == {
        "muse_bms_seal_kv_i4m",
        "muse_bms_seal_from_kv_i4m",
        "muse_bms_seal_kv_i8_i4m",
        "muse_bms_seal_from_kv_i8_i4m",
    }
    assert set(muse.muse_bms_seal_programs(heads=64).keys()) == {
        "muse2_bms_seal_kv_i4m",
        "muse2_bms_seal_from_kv_i4m",
        "muse2_bms_seal_kv_i8_i4m",
        "muse2_bms_seal_from_kv_i8_i4m",
    }
    assert set(minimax.minimax_bms_seal_programs(heads=4).keys()) == {
        "minimax_bms_seal_kv_i4m",
        "minimax_bms_seal_from_kv_i4m",
        "minimax_bms_seal_kv_i8_i4m",
        "minimax_bms_seal_from_kv_i8_i4m",
    }
    assert set(minimax.minimax_bms_seal_programs(heads=2).keys()) == {
        "minimax_h2_bms_seal_kv_i4m",
        "minimax_h2_bms_seal_from_kv_i4m",
        "minimax_h2_bms_seal_kv_i8_i4m",
        "minimax_h2_bms_seal_from_kv_i8_i4m",
    }
    from b12x.integration.cuteafd import MiMoGeometry
    flash_tp2 = MiMoGeometry(
        name="mimo_v2_flash_tp2", hidden=MIMO_V2_FLASH.hidden,
        heads=MIMO_V2_FLASH.heads // 2, full_kv_heads=MIMO_V2_FLASH.full_kv_heads // 2,
        swa_kv_heads=MIMO_V2_FLASH.swa_kv_heads // 2,
    )
    pro_tp2 = MiMoGeometry(
        name="mimo_v26_pro_tp2", hidden=MIMO_V26_PRO.hidden,
        heads=MIMO_V26_PRO.heads // 2, full_kv_heads=MIMO_V26_PRO.full_kv_heads // 2,
        swa_kv_heads=MIMO_V26_PRO.swa_kv_heads // 2, qkv_k_stride=MIMO_V26_PRO.qkv_k_stride,
    )
    assert set(ma.mimo_bms_seal_programs(MIMO_V2_FLASH).keys()) == {
        "mimof_bms_seal_kv_i4m",
        "mimof_bms_seal_from_kv_i4m",
        "mimof_bms_seal_kv_i8_i4m",
        "mimof_bms_seal_from_kv_i8_i4m",
    }
    assert set(ma.mimo_bms_seal_programs(flash_tp2).keys()) == {
        "mimof2_bms_seal_kv_i4m",
        "mimof2_bms_seal_from_kv_i4m",
        "mimof2_bms_seal_kv_i8_i4m",
        "mimof2_bms_seal_from_kv_i8_i4m",
    }
    assert set(ma.mimo_bms_seal_programs(MIMO_V26_PRO).keys()) == {
        "mimop_bms_seal_kv_i4m",
        "mimop_bms_seal_from_kv_i4m",
        "mimop_bms_seal_kv_i8_i4m",
        "mimop_bms_seal_from_kv_i8_i4m",
    }
    assert set(ma.mimo_bms_seal_programs(pro_tp2).keys()) == {
        "mimop2_bms_seal_kv_i4m",
        "mimop2_bms_seal_from_kv_i4m",
        "mimop2_bms_seal_kv_i8_i4m",
        "mimop2_bms_seal_from_kv_i8_i4m",
    }

    # 3. Default non-BMS inventory non-regression.
    assert not any("bms" in k or "i4m" in k for k in qwen4moe_core.program_inventory())

    # 4. Fail-closed checks: +RHT_128, SWA BMS, page_rows != 64, sink=True with BMS, bad staging_channels.
    for rot_fmt in ("i4mr", "i8:i4mr"):
        with pytest.raises(ValueError, match="RHT_128"):
            region_attention.compile_selected_gqa_aot(query_heads=64, kv_heads=4, head_dim=192, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            region_attention.compile_step5_bms_seal_aot(kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            _muse_attention._record_bytes(16, "full", rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            muse.compile_qk_norm_rope_aot(heads=128, kind="full", kv_cache=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            muse.compile_muse_bms_seal_aot(heads=128, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            minimax.compile_minimax_bms_seal_aot(heads=4, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            ma.compile_mimo_bms_seal_aot(MIMO_V2_FLASH, kv=rot_fmt)
    with pytest.raises(ValueError, match="RHT_128"):
        minimax.compile_minimax_kv_pack_aot(heads=4, kv_format="i8:i4mr")
    with pytest.raises(ValueError, match="RHT_128"):
        minimax.compile_minimax_kv_pack_aot(heads=4, kv_format="i4mr", live_rows=True)
    with pytest.raises(ValueError, match="RHT_128"):
        minimax_attention.compile_minimax_attention_aot(
            max_rows=16, max_batch=16, mode="decode", kv_format="i8:i4mr"
        )
    with pytest.raises(ValueError, match="RHT_128"):
        minimax_attention.compile_minimax_attention_aot(
            max_rows=16, max_batch=16, mode="decode", kv_format="i4mr", live_rows=True
        )

    for fmt in BMS_FORMATS:
        with pytest.raises(ValueError, match="page_rows == 64"):
            region_attention.compile_selected_gqa_aot(
                query_heads=64, kv_heads=4, head_dim=192, page_rows=32, kv_format=fmt
            )
        with pytest.raises(ValueError):
            muse.compile_qk_norm_rope_aot(heads=128, kind="swa", kv_cache=fmt)
        with pytest.raises(ValueError):
            _muse_attention.compile_attention_aot(heads=128, kind="swa", route="decode", kv_cache=fmt)
        with pytest.raises(ValueError, match="sink"):
            MimoGqaAttention(
                heads=32, kv_heads=4, tokens=1, window=0, paged=True,
                sink=True, direct=True, head=192, v_head=128, softmax_scale=1.0, kv_int=fmt,
            )

    with pytest.raises(ValueError, match="staging_channels"):
        gqa_bms_seal.compile_gqa_bms_seal_aot(kv_heads=4, k_dim=192, v_dim=0, kv_format="i4m", staging_channels=512)
    with pytest.raises(ValueError, match="staging_channels"):
        gqa_bms_seal.compile_gqa_bms_seal_aot(kv_heads=4, k_dim=192, v_dim=0, kv_format="i4m", staging_channels=772)
    with pytest.raises(ValueError, match="staging_channels"):
        gqa_bms_seal.compile_gqa_bms_seal_aot(kv_heads=4, k_dim=192, v_dim=0, kv_format="i4m", staging_channels=True)


def test_wave_b_validate_scalars_and_non_bms_abi_cpu() -> None:
    """Host ``validate_scalars`` negative tests + non-BMS ABI non-regression (CPU-only)."""
    script = r"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import (
    MIMO_V2_FLASH,
    _muse_attention,
    exportable_compilation,
    mimo_attention as ma,
    minimax,
    minimax_attention,
    muse,
    region_attention,
)

describe_target(120)

def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for args={args!r} kwargs={kwargs!r}")

with exportable_compilation():
    # 1. Non-BMS ABI non-regression: no BMS operands, scalars, or geometry keys.
    s5_k1 = region_attention.compile_selected_gqa_aot(query_heads=64, kv_heads=4, head_dim=192, kv_format="i4")
    assert "bms_version" not in s5_k1.geometry and "kv_bms_page_version" not in s5_k1.geometry
    assert s5_k1.geometry["key_strides"] == (64 * 416, 416, 0)

    muse_w_k1 = muse.compile_qk_norm_rope_aot(heads=128, kind="full", kv_cache="i4")
    assert [o.name for o in muse_w_k1.operands] == [
        "q_raw", "k_raw", "v", "positions", "cos", "sin", "kv_slots", "q", "kv_dst"
    ]
    assert [s.name for s in muse_w_k1.scalars] == ["rows"]
    assert muse_w_k1.validate_scalars is None

    muse_a_k1 = _muse_attention.compile_attention_aot(heads=128, kind="full", route="decode", kv_cache="i4")
    assert "bms_version" not in muse_a_k1.geometry and "page_stride_bytes" not in muse_a_k1.geometry

    mm_w_k1 = minimax.compile_minimax_kv_pack_aot(heads=4, kv_format="i4")
    assert [o.name for o in mm_w_k1.operands] == ["k", "v", "slots", "key_cache", "value_cache"]
    assert [s.name for s in mm_w_k1.scalars] == ["rows"]
    assert mm_w_k1.validate_scalars is None

    mm_a_k1 = minimax_attention.compile_minimax_attention_aot(
        max_rows=16, max_batch=16, mode="decode", query_heads=64, kv_heads=4, kv_format="i4"
    )
    assert "bms_version" not in mm_a_k1.geometry and "key_page_stride_bytes" not in mm_a_k1.geometry

    # 2. Writer validate_scalars negative checks (Muse + MiniMax).
    for prog, c in [
        (muse.compile_qk_norm_rope_aot(heads=128, kind="full", kv_cache="i4m"), 2048),
        (muse.compile_qk_norm_rope_aot(heads=64, kind="full", kv_cache="i8:i4m", live_rows=True), 512),
        (minimax.compile_minimax_kv_pack_aot(heads=4, kv_format="i4m"), 1024),
        (minimax.compile_minimax_kv_pack_aot(heads=2, kv_format="i8:i4m", live_rows=True), 256),
    ]:
        assert prog.validate_scalars is not None
        # Valid decode (launch_rows_stride == 0) and prefill (launch_rows_stride == C)
        prog.validate_scalars([16, 64 * c, 0])
        prog.validate_scalars([16, 64 * c, c])
        prog.validate_scalars([16, 64 * c + 8, 0])
        # Bad staging_slot_stride (including 0 and any < 64*c aliasing stride)
        for bad_slot in (-8, 0, 1, 7, 8, 12, 64 * c - 8, True):
            expect_value_error(prog.validate_scalars, [16, bad_slot, 0])
        # Bad launch_rows_stride (including C + 8, C - 8, 8, -C, bool)
        for bad_lr in (-c, 8, c - 8, c + 8, 2 * c, True):
            expect_value_error(prog.validate_scalars, [16, 64 * c, bad_lr])

    # 3. Sealer validate_scalars negative checks across Step-5, Muse, MiniMax, MiMo.
    from b12x.integration.cuteafd import MiMoGeometry
    flash_tp2 = MiMoGeometry(
        name="mimo_v2_flash_tp2", hidden=MIMO_V2_FLASH.hidden,
        heads=MIMO_V2_FLASH.heads // 2, full_kv_heads=MIMO_V2_FLASH.full_kv_heads // 2,
        swa_kv_heads=MIMO_V2_FLASH.swa_kv_heads // 2,
    )
    for prog, c in [
        (region_attention.compile_step5_bms_seal_aot(kv_format="i4m"), 1536),
        (muse.compile_muse_bms_seal_aot(heads=128, kv_format="i4m"), 2048),
        (minimax.compile_minimax_bms_seal_aot(heads=4, kv_format="i4m"), 1024),
        (ma.compile_mimo_bms_seal_aot(MIMO_V2_FLASH, kv="i4m"), 1280),
    ]:
        assert prog.validate_scalars is not None
        prog.validate_scalars([64 * c, 10, 2])
        prog.validate_scalars([64 * c, 0, 0])
        for bad_slot in (-8, 0, 1, 7, 8, 12, 64 * c - 8, True):
            expect_value_error(prog.validate_scalars, [bad_slot, 10, 2])
        for bad_pages in (-1, -64, True):
            expect_value_error(prog.validate_scalars, [64 * c, bad_pages, 2])

    # 4. Review #1198 I1/I2 fail-closed checks: unrecognized MiMo seal geometry and Muse SWA BMS.
    bad_mimo = MiMoGeometry(
        name="mimo_v2_flash_weird", hidden=MIMO_V2_FLASH.hidden,
        heads=MIMO_V2_FLASH.heads, full_kv_heads=8, swa_kv_heads=MIMO_V2_FLASH.swa_kv_heads,
    )
    expect_value_error(ma.compile_mimo_bms_seal_aot, bad_mimo, kv="i4m")
    expect_value_error(ma.mimo_bms_seal_programs, bad_mimo)
    for swa_bms in ("i4m", "i8:i4m"):
        expect_value_error(_muse_attention.compile_attention_aot, heads=128, kind="swa", route="decode", kv_cache=swa_bms)
        expect_value_error(_muse_attention.compile_attention_aot, heads=64, kind="swa", route="prefill", kv_cache=swa_bms)

    for prog in [
        region_attention.compile_step5_bms_seal_from_aot(kv_format="i8:i4m"),
        muse.compile_muse_bms_seal_from_aot(heads=64, kv_format="i8:i4m"),
        minimax.compile_minimax_bms_seal_from_aot(heads=2, kv_format="i8:i4m"),
        ma.compile_mimo_bms_seal_from_aot(flash_tp2, kv="i8:i4m"),
    ]:
        assert prog.validate_scalars is not None
        prog.validate_scalars([10, 2])
        prog.validate_scalars([0, 0])
        for bad_pages in (-1, True):
            expect_value_error(prog.validate_scalars, [bad_pages, 2])

assert not torch.cuda.is_initialized(), "CPU validation initialized CUDA"
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"CPU scalar validation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.parametrize("arch", [120, 121])
def test_wave_b_offline_aot_export_zero_spill_cpu(tmp_path: Path, arch: int) -> None:
    """Offline SM120/SM121 AOT export of every new Wave B BMS program + cuobjdump STACK==0/LOCAL==0."""
    script = r"""
import json, os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import (
    MIMO_V26_PRO,
    MIMO_V2_FLASH,
    _muse_attention,
    exportable_compilation,
    mimo_attention as ma,
    minimax,
    minimax_attention,
    muse,
    region_attention,
    validate_exported_header,
)
from scripts.export_lfm3 import parse_resource_usage

out_dir = Path(sys.argv[1])
arch = int(sys.argv[2])
host = "x86_64" if arch == 120 else "aarch64"
describe_target(arch)
out_dir.mkdir(parents=True, exist_ok=True)
records = {}

with exportable_compilation():
    programs = {}
    # 1. Step-5 CSA selected GQA + 4 sealers
    for fmt in ("i4m", "i8:i4m"):
        tag = fmt.replace(":", "_")
        programs[f"step5_csa_attention_kv_{tag}"] = region_attention.compile_selected_gqa_aot(
            query_heads=64, kv_heads=4, page_rows=64, selection_width=4104,
            selection_groups=4, head_dim=192, kv_format=fmt,
        )
        programs[f"step5_csa_attention_kv_{tag}_live"] = region_attention.compile_selected_gqa_aot(
            query_heads=64, kv_heads=4, page_rows=64, selection_width=4104,
            selection_groups=4, head_dim=192, kv_format=fmt, live_rows=True,
        )
    for stem, builder in region_attention.step5_bms_seal_programs().items():
        programs[stem] = builder()

    # 2. Muse Spark (whole 128 & TP2 64): writers, readers (decode, split-decode, prefill, live), 8 sealers
    for heads, prefix in ((128, "muse"), (64, "muse2")):
        for fmt in ("i4m", "i8:i4m"):
            tag = fmt.replace(":", "_")
            programs[f"{prefix}_qk_norm_nope_full_kv_{tag}"] = muse.compile_qk_norm_rope_aot(
                heads=heads, kind="full", kv_cache=fmt
            )
            programs[f"{prefix}_qk_norm_nope_full_kv_{tag}_live"] = muse.compile_qk_norm_rope_aot(
                heads=heads, kind="full", kv_cache=fmt, live_rows=True
            )
            programs[f"{prefix}_attention_full_decode_kv_{tag}"] = _muse_attention.compile_attention_aot(
                heads=heads, kind="full", route="decode", kv_cache=fmt
            )
            programs[f"{prefix}_attention_full_decode_split_kv_{tag}_live"] = _muse_attention.compile_attention_aot(
                heads=heads, kind="full", route="decode", kv_cache=fmt,
                max_splits=32, split_chunk=1024, live_rows=True,
            )
            programs[f"{prefix}_attention_full_prefill_kv_{tag}"] = _muse_attention.compile_attention_aot(
                heads=heads, kind="full", route="prefill", kv_cache=fmt
            )
        for stem, builder in muse.muse_bms_seal_programs(heads=heads).items():
            programs[stem] = builder()

    # 3. MiniMax-M3 (h4 & h2): writers, readers (decode & extend, live & non-live), 8 sealers
    for heads, prefix in ((4, "minimax"), (2, "minimax_h2")):
        qh = heads * 16
        for fmt in ("i4m", "i8:i4m"):
            tag = fmt.replace(":", "_")
            programs[f"{prefix}_kv_pack_kv_{tag}"] = minimax.compile_minimax_kv_pack_aot(
                heads=heads, kv_format=fmt
            )
            programs[f"{prefix}_kv_pack_kv_{tag}_live"] = minimax.compile_minimax_kv_pack_aot(
                heads=heads, kv_format=fmt, live_rows=True
            )
            programs[f"{prefix}_attn_decode_kv_{tag}_live"] = minimax_attention.compile_minimax_attention_aot(
                max_rows=64, max_batch=64, mode="decode", query_heads=qh, kv_heads=heads,
                kv_format=fmt, live_rows=True,
            )
            programs[f"{prefix}_attn_extend_kv_{tag}"] = minimax_attention.compile_minimax_attention_aot(
                max_rows=512, max_batch=64, mode="extend", query_heads=qh, kv_heads=heads,
                kv_format=fmt,
            )
        for stem, builder in minimax.minimax_bms_seal_programs(heads=heads).items():
            programs[stem] = builder()

    # 4. MiMo per-family sealers (mimof, mimof2, mimop, mimop2 = 16 sealers)
    from b12x.integration.cuteafd import MiMoGeometry
    mimo_geoms = [
        MIMO_V2_FLASH,
        MiMoGeometry(
            name="mimo_v2_flash_tp2", hidden=MIMO_V2_FLASH.hidden,
            heads=MIMO_V2_FLASH.heads // 2, full_kv_heads=MIMO_V2_FLASH.full_kv_heads // 2,
            swa_kv_heads=MIMO_V2_FLASH.swa_kv_heads // 2,
        ),
        MIMO_V26_PRO,
        MiMoGeometry(
            name="mimo_v26_pro_tp2", hidden=MIMO_V26_PRO.hidden,
            heads=MIMO_V26_PRO.heads // 2, full_kv_heads=MIMO_V26_PRO.full_kv_heads // 2,
            swa_kv_heads=MIMO_V26_PRO.swa_kv_heads // 2, qkv_k_stride=MIMO_V26_PRO.qkv_k_stride,
        ),
    ]
    for g in mimo_geoms:
        for stem, builder in ma.mimo_bms_seal_programs(g).items():
            programs[stem] = builder()

    for name, prog in programs.items():
        prog.export_to_c(str(out_dir), name, f"cuteafd_{name}", host_machine=host)
        hdr = validate_exported_header(prog, out_dir / f"{name}.h", f"cuteafd_{name}")
        res = parse_resource_usage(out_dir / f"{name}.o")
        records[name] = {
            "abi": prog.abi,
            "geometry": prog.geometry,
            "header": hdr,
            "resources": res,
        }

assert not torch.cuda.is_initialized(), "offline export initialized CUDA"
(out_dir / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(arch)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Offline export failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    docs = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))

    # Verify Step-5 ABI matching step5/native.rs + shared/bms_kernels.rs
    s5_i4m = docs["step5_csa_attention_kv_i4m"]
    assert s5_i4m["geometry"]["kv_bms_page_version"] == 1
    assert s5_i4m["geometry"]["key_strides"] == [28224, 416, 0]
    assert s5_i4m["geometry"]["value_strides"] == [28224, 416, 0]
    s5_i8 = docs["step5_csa_attention_kv_i8_i4m"]
    assert s5_i8["geometry"]["kv_bms_page_version"] == 1
    assert s5_i8["geometry"]["key_strides"] == [52224, 816, 0]
    assert s5_i8["geometry"]["value_strides"] == [28224, 416, 0]

    s5_seal_i4m = docs["step5_bms_seal_kv_i4m"]
    assert s5_seal_i4m["geometry"]["kv_format"] == "i4m"
    assert s5_seal_i4m["geometry"]["staging_channels"] == 1536
    assert s5_seal_i4m["geometry"]["page_stride_bytes"] == 28224
    assert s5_seal_i4m["abi"]["pointers"] == [
        ["staging", "bfloat16", "[staging_slots,64,1536]", "in"],
        ["kv_cache", "uint8", "[pages,28224]", "inout"],
        ["source_slots", "int32", "[count]", "in"],
        ["page_ids", "int32", "[count]", "in"],
    ]
    assert s5_seal_i4m["abi"]["scalars"] == [
        ["staging_slot_stride", "int64"],
        ["num_pages", "int64"],
        ["count", "int32"],
    ]
    s5_seal_from_i8 = docs["step5_bms_seal_from_kv_i8_i4m"]
    assert s5_seal_from_i8["geometry"]["kv_format"] == "i8:i4m"
    assert s5_seal_from_i8["geometry"]["staging_channels"] == 768
    assert s5_seal_from_i8["abi"]["pointers"] == [
        ["launch_rows", "bfloat16", "[rows,768]", "in"],
        ["kv_cache", "uint8", "[pages,28224]", "inout"],
        ["token_starts", "int32", "[count]", "in"],
        ["page_ids", "int32", "[count]", "in"],
    ]
    assert s5_seal_from_i8["abi"]["scalars"] == [["num_pages", "int64"], ["count", "int32"]]

    # Verify Muse ABI matching muse_spark/programs.rs (Review #1172 B7) + shared/bms_kernels.rs
    muse_w = docs["muse_qk_norm_nope_full_kv_i4m_live"]
    assert muse_w["geometry"]["k_format"] == "i4m"
    assert muse_w["geometry"]["v_format"] == "i4m"
    assert muse_w["geometry"]["kv_cache"] == "i4m"
    assert muse_w["geometry"]["bms_version"] == 1
    assert muse_w["geometry"]["staging_channels"] == 2048
    assert muse_w["abi"]["pointers"][-4:] == [
        ["staging", "bfloat16", "[staging_slots,64,2048]", "inout"],
        ["staging_slots", "int32", "[rows]", "in"],
        ["launch_rows", "bfloat16", "[rows,2048]", "out"],
        ["live_rows_ptr", "int32", "[1]", "in"],
    ]
    assert muse_w["abi"]["scalars"] == [
        ["rows", "int32"],
        ["staging_slot_stride", "int64"],
        ["launch_rows_stride", "int64"],
    ]
    muse_a = docs["muse_attention_full_decode_split_kv_i8_i4m_live"]
    assert muse_a["geometry"]["k_format"] == "i8"
    assert muse_a["geometry"]["v_format"] == "i4m"
    assert muse_a["geometry"]["kv_cache"] == "i8:i4m"
    assert muse_a["geometry"]["kv_bms_page_version"] == 1

    # Verify MiniMax ABI matching minimax_m3.rs + forward.rs
    mm_w = docs["minimax_kv_pack_kv_i4m_live"]
    assert mm_w["geometry"]["kv_format"] == "i4m"
    assert mm_w["geometry"]["bms_version"] == 1
    assert mm_w["geometry"]["staging_channels"] == 1024
    assert mm_w["abi"]["pointers"][-4:] == [
        ["staging", "bfloat16", "[slots,64,1024] (layer open pages)", "out"],
        ["staging_slots", "int32", "[rows] (staging slot; -1 skips staging)", "in"],
        ["launch_rows", "bfloat16", "[rows,1024]", "out"],
        ["live_rows_ptr", "int32", "[1]", "in"],
    ]
    assert mm_w["abi"]["scalars"] == [
        ["rows", "int32"],
        ["staging_slot_stride", "int64"],
        ["launch_rows_stride", "int64"],
    ]
    mm_seal_i8 = docs["minimax_bms_seal_kv_i8_i4m"]
    assert mm_seal_i8["geometry"]["kv_format"] == "i4m"
    assert mm_seal_i8["geometry"]["v_dim"] == 0
    assert mm_seal_i8["geometry"]["staging_channels"] == 512

    # Verify MiMo sealers ABI
    mimo_seal = docs["mimof2_bms_seal_from_kv_i4m"]
    assert mimo_seal["geometry"]["kv_heads"] == 2
    assert mimo_seal["geometry"]["k_dim"] == 192
    assert mimo_seal["geometry"]["v_dim"] == 128
    assert mimo_seal["geometry"]["staging_channels"] == 640
    assert mimo_seal["abi"]["pointers"][0] == ["launch_rows", "bfloat16", "[rows,640]", "in"]

    # Zero-spill invariant across EVERY exported Wave B kernel on SM120 & SM121.
    # Note: MiniMax mode="extend" launches upstream PagedForwardKernel in forward_extend_generic.py
    # (zero-overlap boundary owned by #429 R2), which has a pre-existing K1/BMS union-tile stack frame
    # (baseline K1 i4 has STACK=24, LOCAL=0; BMS i4m=16, i8:i4m=32, LOCAL=0). Every other Wave B
    # kernel (72/76 programs: all Step-5, all Muse, all MiniMax writers/decode/sealers, all MiMo sealers)
    # must have strictly STACK == 0 and LOCAL == 0.
    for name, rec in docs.items():
        assert rec["header"]["argument_count"] == len(rec["abi"]["pointers"]) + len(rec["abi"]["scalars"]) + 1
        assert "_None(" not in (tmp_path / f"{name}.h").read_text(encoding="utf-8")
        assert len(rec["resources"]) > 0, f"{name} produced no cuobjdump kernel entries"
        for r in rec["resources"]:
            assert r.get("local", 0) == 0, f"sm_{arch} {name} ({r['function']}) has LOCAL={r.get('local')}"
            if "_attn_extend_" in name and "PagedForwardKernel" in r["function"]:
                assert r.get("stack", 0) <= 32, f"sm_{arch} {name} ({r['function']}) STACK regressed to {r.get('stack')}"
            else:
                assert r.get("stack", 0) == 0, f"sm_{arch} {name} ({r['function']}) has STACK={r.get('stack')}"


# ---------------------------------------------------------------------------
# 2. Review #1164 Nit: Exhaustive GPU Bitwise Parity of Low-Reg Mean-Fold PTX
# ---------------------------------------------------------------------------


def test_lowreg_mean_fold_ptx_bitwise_parity_gpu() -> None:
    """Pin ``_u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg`` bitwise against the reference helper."""
    require_b12x()
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Uint32
    from b12x._lib.compiler import compile as compile_cute
    from b12x.attention._shared.kv_int_quant import u4x8_asym_f16_1024_fma_mu_to_bf16x2x4
    from b12x.integration.cuteafd._mimo_kernels import _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg

    @cute.kernel
    def _compare_kernel(
        packed_u32: cute.Tensor,
        scale_f32: cute.Tensor,
        bias_f32: cute.Tensor,
        mu_word_u32: cute.Tensor,
        mu_scale_f32: cute.Tensor,
        out_ref: cute.Tensor,
        out_low: cute.Tensor,
        n: Int32,
    ):
        idx = Int32(cute.arch.block_idx()[0]) * Int32(128) + Int32(cute.arch.thread_idx()[0])
        if idx < n:
            w = packed_u32[idx]
            sc = scale_f32[idx]
            bs = bias_f32[idx]
            mw = mu_word_u32[idx]
            ms = mu_scale_f32[idx]
            r0, r1, r2, r3 = u4x8_asym_f16_1024_fma_mu_to_bf16x2x4(w, sc, bs, mw, ms)
            l0, l1, l2, l3 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(w, sc, bs, mw, ms)
            obase = idx * Int32(4)
            out_ref[obase + Int32(0)] = r0
            out_ref[obase + Int32(1)] = r1
            out_ref[obase + Int32(2)] = r2
            out_ref[obase + Int32(3)] = r3
            out_low[obase + Int32(0)] = l0
            out_low[obase + Int32(1)] = l1
            out_low[obase + Int32(2)] = l2
            out_low[obase + Int32(3)] = l3

    @cute.jit
    def _launch(
        packed_u32: cute.Tensor,
        scale_f32: cute.Tensor,
        bias_f32: cute.Tensor,
        mu_word_u32: cute.Tensor,
        mu_scale_f32: cute.Tensor,
        out_ref: cute.Tensor,
        out_low: cute.Tensor,
        n: Int32,
        stream: cuda.CUstream,
    ):
        grid = ((n + Int32(127)) // Int32(128), 1, 1)
        _compare_kernel(packed_u32, scale_f32, bias_f32, mu_word_u32, mu_scale_f32, out_ref, out_low, n).launch(
            grid=grid, block=(128, 1, 1), stream=stream
        )

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(1164)
    # 16k packed words covering every 4-bit residual nibble 0..15 x every 4-bit mu nibble 0..15,
    # plus zero, negative-zero, subnormal, normal, and large FP16->F32 scales & biases.
    n = 16384
    packed = torch.randint(0, 1 << 32, (n,), generator=gen, device=device, dtype=torch.int64).to(torch.uint32)
    mu_word = torch.randint(0, 1 << 32, (n,), generator=gen, device=device, dtype=torch.int64).to(torch.uint32)
    # Exhaustive 16 x 16 cross-product of residual nibble x mu nibble in the first 256 words
    grid_w = torch.arange(256, device=device, dtype=torch.int64)
    r_nib = grid_w & 0xF
    m_nib = (grid_w >> 4) & 0xF
    packed[:256] = sum(r_nib << (4 * i) for i in range(8)).to(torch.uint32)
    mu_word[:256] = sum(m_nib << (4 * i) for i in range(8)).to(torch.uint32)
    special_scales = torch.tensor(
        [0.0, -0.0, 2.0**-24, 2.0**-14, 1e-3, 0.25, 1.0, 7.5, 64.0],
        device=device, dtype=torch.float16,
    ).float()
    scales = torch.cat([
        special_scales.repeat(32)[:256],
        (torch.randn(n - 256, generator=gen, device=device) * 0.5).abs().to(torch.float16).float(),
    ]).contiguous()
    biases = torch.cat([
        (-1024.0 * scales[:256] * torch.tensor([0.0, 7.0, 15.0, 3.5], device=device).repeat(64)),
        (-1024.0 * scales[256:] * torch.randn(n - 256, generator=gen, device=device)),
    ]).contiguous()
    mu_scales = torch.cat([
        special_scales.flip(0).repeat(32)[:256],
        (torch.randn(n - 256, generator=gen, device=device) * 0.5).abs().to(torch.float16).float(),
    ]).contiguous()
    # Explicitly test open-page mu_scale == 0.0 on first 16 entries
    mu_scales[:16] = 0.0
    out_ref = torch.empty(n * 4, device=device, dtype=torch.uint32)
    out_low = torch.empty(n * 4, device=device, dtype=torch.uint32)

    from cutlass.cute.runtime import from_dlpack
    from b12x._lib.utils import current_cuda_stream

    t_args = [from_dlpack(t, assumed_align=16) for t in (packed, scales, biases, mu_word, mu_scales, out_ref, out_low)]
    compiled = cute.compile(_launch, *t_args, Int32(n), current_cuda_stream())
    compiled(*t_args, Int32(n), current_cuda_stream())
    torch.cuda.synchronize()
    assert torch.equal(out_low, out_ref), (
        f"lowreg mean-fold PTX diverged on {(out_low != out_ref).sum().item()} / {out_ref.numel()} bf16x2 pairs"
    )


# ---------------------------------------------------------------------------
# 3. Step-5 CSA BMS (#417): Sealer + Selected GQA E2E, G3 Parity, Big-PID, Spec==Decode, Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_step5_bms_e2e_oracle_g3_parity_oob_big_pid_and_graph_gpu(kv_format: str) -> None:
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.kv_int_quant import gqa_bms_page_layout, gqa_record_layout, is_bms_fmt
    from b12x.integration.cuteafd.pointwise import compile_pack_int_kv_plane_aot
    from b12x.integration.cuteafd.region_attention import (
        compile_selected_gqa_aot,
        compile_step5_bms_seal_aot,
        compile_step5_bms_seal_from_aot,
    )

    device = torch.device("cuda")
    kv_heads, q_heads, d, width = 4, 64, 192, 4104
    kfmt, _, vfmt = kv_format.partition(":")
    vfmt = vfmt or kfmt
    kl = gqa_record_layout(kv_heads, d, 0, kfmt)
    vl = gqa_record_layout(kv_heads, d, 0, vfmt)
    kp_layout = gqa_bms_page_layout(kl, page_rows=64)
    vp_layout = gqa_bms_page_layout(vl, page_rows=64)
    k_is_bms = is_bms_fmt(kl.k_fmt)
    v_is_bms = is_bms_fmt(vl.k_fmt)
    plane_c = kv_heads * d  # 768
    stage_c = (2 * plane_c) if kv_format == "i4m" else plane_c  # 1536 or 768

    # Big-PID pool (> 2 GiB past int32 boundary on BOTH K and V planes)
    high = (1 << 31) // min(kp_layout.page_stride_bytes, vp_layout.page_stride_bytes) + 3
    n_live_pages = 5  # pages 0..2 sealed (0 from staging, 1..2 from launch_rows), 3..4 open!
    total_pages = high + n_live_pages + 1  # +1 sentinel page at the end for OOB check
    sentinel_pid = high + n_live_pages
    kp = torch.empty((total_pages, kp_layout.page_stride_bytes), device=device, dtype=torch.uint8)
    vp = torch.empty((total_pages, vp_layout.page_stride_bytes), device=device, dtype=torch.uint8)
    # Poison page 0 and sentinel page
    kp[0].fill_(0x5A)
    vp[0].fill_(0x5A)
    kp[sentinel_pid].fill_(0xA5)
    vp[sentinel_pid].fill_(0xA5)

    n_tokens = n_live_pages * 64 - 19  # 301 tokens: pages 0..3 full, page 4 has 45 tokens
    k = _make_biased((n_tokens, kv_heads, d), device=device, seed=4171)
    v = _make_biased((n_tokens, kv_heads, d), device=device, seed=4172)

    # Step 1: Write K1 open-page records using Step-5's compact plane packer + zero headers on open pages.
    pack_k = compile_pack_int_kv_plane_aot(kv_heads=kv_heads, head_dim=d, kv_format="i4" if k_is_bms else "i8")
    pack_v = compile_pack_int_kv_plane_aot(kv_heads=kv_heads, head_dim=d, kv_format="i4")
    k_stage_rec = torch.empty((n_tokens, kl.record_bytes), device=device, dtype=torch.uint8)
    v_stage_rec = torch.empty((n_tokens, vl.record_bytes), device=device, dtype=torch.uint8)
    pack_k.launch(k, k_stage_rec, scalars=[n_tokens])
    pack_v.launch(v, v_stage_rec, scalars=[n_tokens])

    # Place open records into high pool pages [high .. high + n_live_pages - 1] and zero BMS headers
    for p in range(n_live_pages):
        pid = high + p
        t0 = p * 64
        t1 = min(t0 + 64, n_tokens)
        kp[pid, : (t1 - t0) * kl.record_bytes].copy_(k_stage_rec[t0:t1].reshape(-1))
        vp[pid, : (t1 - t0) * vl.record_bytes].copy_(v_stage_rec[t0:t1].reshape(-1))
        if k_is_bms:
            kp[pid, kp_layout.headers_offset :].zero_()
        if v_is_bms:
            vp[pid, vp_layout.headers_offset :].zero_()

    # Step 2: G3 bitwise K1 open-page parity check before sealing!
    assert torch.equal(kp[high + 4, : 45 * kl.record_bytes], k_stage_rec[256:301].reshape(-1))
    assert torch.equal(vp[high + 4, : 45 * vl.record_bytes], v_stage_rec[256:301].reshape(-1))

    # Step 3: Stage [K | V] interleaved (1536 ch for i4m, 768 ch for i8:i4m) and seal:
    #   - page high+0 via step5_bms_seal_kv_* (from persistent staging slot 1)
    #   - pages high+1, high+2 via step5_bms_seal_from_kv_* (from launch_rows)
    #   - also pass an OOB page_id == total_pages and negative page_id == -1 to prove OOB guard!
    seal_stage = compile_step5_bms_seal_aot(kv_heads=kv_heads, head_dim=d, kv_format=kv_format)
    seal_from = compile_step5_bms_seal_from_aot(kv_heads=kv_heads, head_dim=d, kv_format=kv_format)

    staging = torch.zeros((2, 64, stage_c), device=device, dtype=torch.bfloat16)
    launch_rows = torch.zeros((n_tokens, stage_c), device=device, dtype=torch.bfloat16)
    if kv_format == "i4m":
        staging[1, :, :plane_c].copy_(k[:64].reshape(64, plane_c))
        staging[1, :, plane_c:].copy_(v[:64].reshape(64, plane_c))
        launch_rows[:, :plane_c].copy_(k.reshape(n_tokens, plane_c))
        launch_rows[:, plane_c:].copy_(v.reshape(n_tokens, plane_c))
    else:
        staging[1].copy_(v[:64].reshape(64, plane_c))
        launch_rows.copy_(v.reshape(n_tokens, plane_c))

    slot_stride = 64 * stage_c
    src_slots = torch.tensor([1, 1, 1], device=device, dtype=torch.int32)
    stage_pids = torch.tensor([high, total_pages, -1], device=device, dtype=torch.int32)
    tok_starts = torch.tensor([64, 128, 64], device=device, dtype=torch.int32)
    lr_pids = torch.tensor([high + 1, high + 2, total_pages], device=device, dtype=torch.int32)

    if k_is_bms:
        seal_stage.launch(staging, kp, src_slots, stage_pids, scalars=[slot_stride, total_pages, 3])
        seal_from.launch(launch_rows, kp, tok_starts, lr_pids, scalars=[total_pages, 3])
    staging_v = staging[:, :, plane_c:] if kv_format == "i4m" else staging
    launch_rows_v = launch_rows[:, plane_c:] if kv_format == "i4m" else launch_rows
    seal_stage.launch(staging_v, vp, src_slots, stage_pids, scalars=[slot_stride, total_pages, 3])
    seal_from.launch(launch_rows_v, vp, tok_starts, lr_pids, scalars=[total_pages, 3])
    torch.cuda.synchronize()

    # Verify OOB guard left sentinel and page 0 completely untouched, and headers on sealed pages are nonzero!
    assert (kp[0] == 0x5A).all() and (vp[0] == 0x5A).all()
    assert (kp[sentinel_pid] == 0xA5).all() and (vp[sentinel_pid] == 0xA5).all()
    assert torch.count_nonzero(vp[high, vp_layout.headers_offset :]) > 0
    assert torch.count_nonzero(vp[high + 1, vp_layout.headers_offset :]) > 0
    assert torch.count_nonzero(vp[high + 2, vp_layout.headers_offset :]) > 0
    assert torch.count_nonzero(vp[high + 3, vp_layout.headers_offset :]) == 0
    assert torch.count_nonzero(vp[high + 4, vp_layout.headers_offset :]) == 0

    # Step 4: Run selected_paged_gqa across mixed sealed (pages 0..2) + open (pages 3..4) tokens!
    rows = 64
    gen = torch.Generator(device=device)
    gen.manual_seed(4173)
    q = (torch.randn((rows, q_heads, d), generator=gen, device=device) * 0.4).bfloat16()
    table = (torch.arange(n_live_pages, device=device, dtype=torch.int32) + high).unsqueeze(0).contiguous()
    requests = torch.zeros((rows,), device=device, dtype=torch.int32)
    q_pos = torch.tensor(
        [15, 63, 64, 127, 191, 255, n_tokens - 1] + [n_tokens - 1 - (i % 40) for i in range(rows - 7)],
        device=device,
        dtype=torch.int64,
    )
    selected = torch.full((rows, kv_heads, width), -1, device=device, dtype=torch.int32)
    for r in range(rows):
        lim = int(q_pos[r].item()) + 1
        for g in range(kv_heads):
            stride_step = 1 if lim <= 64 else (1 + (g % 2))
            picks = torch.arange(0, lim, stride_step, device=device, dtype=torch.int32)
            selected[r, g, : picks.numel()] = picks

    out = torch.empty_like(q)
    prog = compile_selected_gqa_aot(
        query_heads=q_heads, kv_heads=kv_heads, page_rows=64,
        selection_width=width, selection_groups=kv_heads, head_dim=d, kv_format=kv_format,
    )
    prog_live = compile_selected_gqa_aot(
        query_heads=q_heads, kv_heads=kv_heads, page_rows=64,
        selection_width=width, selection_groups=kv_heads, head_dim=d, kv_format=kv_format, live_rows=True,
    )
    scale = d ** -0.5

    # Torch oracle from physical pages (both sealed and open!)
    unpacked_k = torch.cat([_unpack_planar_page(kp[high + p], kl, k_is_bms) for p in range(n_live_pages)], dim=0)
    unpacked_v = torch.cat([_unpack_planar_page(vp[high + p], vl, v_is_bms) for p in range(n_live_pages)], dim=0)
    oracle = torch.zeros_like(q)
    for r in range(7):
        for g in range(kv_heads):
            sel = selected[r, g]
            sel = sel[(sel >= 0) & (sel <= q_pos[r])].long()
            qr = q[r, g * 16 : (g + 1) * 16].double()
            kr = unpacked_k[sel, g].double()
            vr = unpacked_v[sel, g].double()
            probs = torch.softmax(qr @ kr.T * scale, dim=-1)
            oracle[r, g * 16 : (g + 1) * 16] = (probs @ vr).bfloat16()

    with kernel_resolution_guard("Step-5 BMS selected GQA"):
        prog.launch(
            q, kp, vp, None, None, table, requests, selected, q_pos, None, None, out,
            scalars=[total_pages, 1, n_live_pages, scale, rows, 1],
        )
        torch.cuda.synchronize()
        ref_full = out.clone()
        _assert_close_to_oracle(ref_full[:7], oracle[:7], label=f"step5_{kv_format}")

        # Strict spec == decode bitwise invariance across rows = 1, 2, 7, 16, 32, 64
        for sub_rows in (1, 2, 7, 16, 32):
            sub_out = torch.empty_like(q[:sub_rows])
            prog.launch(
                q[:sub_rows], kp, vp, None, None, table, requests[:sub_rows],
                selected[:sub_rows], q_pos[:sub_rows], None, None, sub_out,
                scalars=[total_pages, 1, n_live_pages, scale, sub_rows, 1],
            )
            torch.cuda.synchronize()
            assert torch.equal(sub_out, ref_full[:sub_rows]), f"step5 {kv_format} spec!=decode at rows={sub_rows}"

        # live_rows=True bitwise parity
        live_ptr = torch.tensor([7], device=device, dtype=torch.int32)
        out_live = torch.full_like(q, float("nan"))
        prog_live.launch(
            q, kp, vp, None, None, table, requests, selected, q_pos, None, None, out_live, live_ptr,
            scalars=[total_pages, 1, n_live_pages, scale, rows, 1],
        )
        torch.cuda.synchronize()
        assert torch.equal(out_live[:7], ref_full[:7])

        # CUDA graph capture/replay == eager with 0 replay allocations
        out_graph = torch.empty_like(q)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog.launch(
                q, kp, vp, None, None, table, requests, selected, q_pos, None, None, out_graph,
                scalars=[total_pages, 1, n_live_pages, scale, rows, 1],
            )
        out_graph.zero_()
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(out_graph, ref_full)


# ---------------------------------------------------------------------------
# 4. Muse Spark BMS (#414): Writer, Sealers, Attention (Decode/Split/Prefill/Live), I1/I2, Big-PID
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("heads", [128, 64])
@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_muse_bms_e2e_oracle_g3_parity_split_and_live_gpu(heads: int, kv_format: str) -> None:
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_page_layout, integer_record_layout
    from b12x.integration.cuteafd import _muse_attention, muse

    device = torch.device("cuda")
    kv_heads = heads // 8
    rec = integer_record_layout(kv_heads, 64, 64, kv_format)
    page = integer_page_layout(kv_heads, 64, 64, kv_format)
    c = integer_bms_channels(rec)
    k1_fmt = "i4" if kv_format == "i4m" else "i8:i4"

    # 3 full pages + 1 partial open page (230 tokens total)
    n_pages, n_tokens = 4, 230
    q_raw = _make_biased((n_tokens, heads, 64), device=device, seed=4141)
    k_raw = _make_biased((n_tokens, kv_heads, 64), device=device, seed=4142)
    v = _make_biased((n_tokens, kv_heads, 64), device=device, seed=4143)
    pos = torch.arange(n_tokens, device=device, dtype=torch.int64)
    cos = torch.ones((n_tokens, 32), device=device, dtype=torch.bfloat16)
    sin = torch.zeros((n_tokens, 32), device=device, dtype=torch.bfloat16)
    slots = torch.arange(n_tokens, device=device, dtype=torch.int64)

    q_bms = torch.empty_like(q_raw)
    q_k1 = torch.empty_like(q_raw)
    cache_bms = torch.full((n_pages, page.page_stride_bytes), 0xEE, device=device, dtype=torch.uint8)
    cache_k1 = torch.full((n_pages * 64, rec.record_bytes), 0xEE, device=device, dtype=torch.uint8)
    staging = torch.zeros((2, 64, c), device=device, dtype=torch.bfloat16)
    # Stage pages 0 & 3 in staging slots 0 & 1; mark interior pages 1 & 2 with -1
    staging_slots = torch.full((n_tokens,), -1, device=device, dtype=torch.int32)
    staging_slots[:64] = 0
    staging_slots[192:] = 1
    launch_rows = torch.empty((n_tokens, c), device=device, dtype=torch.bfloat16)

    w_bms = muse.compile_qk_norm_rope_aot(heads=heads, kind="full", kv_cache=kv_format)
    w_k1 = muse.compile_qk_norm_rope_aot(heads=heads, kind="full", kv_cache=k1_fmt)
    w_bms.launch(
        q_raw, k_raw, v, pos, cos, sin, slots, q_bms, cache_bms, staging, staging_slots, launch_rows,
        scalars=[n_tokens, 64 * c, c],
    )
    w_k1.launch(q_raw, k_raw, v, pos, cos, sin, slots, q_k1, cache_k1, scalars=[n_tokens])
    torch.cuda.synchronize()

    # Exact G3 bitwise K1 parity on ALL open pages before sealing + headers zeroed!
    assert torch.equal(q_bms, q_k1)
    for p in range(n_pages):
        t0 = p * 64
        t1 = min(t0 + 64, n_tokens)
        assert torch.equal(
            cache_bms[p, : (t1 - t0) * rec.record_bytes],
            cache_k1[t0:t1].reshape(-1),
        ), f"Muse G3 open-page parity mismatch on page {p}"
        assert torch.count_nonzero(cache_bms[p, page.headers_offset :]) == 0

    # Seal page 0 from staging slot 0, pages 1 & 2 from launch_rows; leave page 3 open.
    seal_s = muse.compile_muse_bms_seal_aot(heads=heads, kv_format=kv_format)
    seal_lr = muse.compile_muse_bms_seal_from_aot(heads=heads, kv_format=kv_format)
    seal_s.launch(
        staging, cache_bms,
        torch.tensor([0], device=device, dtype=torch.int32),
        torch.tensor([0], device=device, dtype=torch.int32),
        scalars=[64 * c, n_pages, 1],
    )
    seal_lr.launch(
        launch_rows, cache_bms,
        torch.tensor([64, 128], device=device, dtype=torch.int32),
        torch.tensor([1, 2], device=device, dtype=torch.int32),
        scalars=[n_pages, 2],
    )
    torch.cuda.synchronize()
    assert torch.count_nonzero(cache_bms[0, page.headers_offset :]) > 0
    assert torch.count_nonzero(cache_bms[1, page.headers_offset :]) > 0
    assert torch.count_nonzero(cache_bms[2, page.headers_offset :]) > 0
    assert torch.count_nonzero(cache_bms[3, page.headers_offset :]) == 0

    # Test ALL Muse readers: decode (splits=1), split-decode (max_splits=32, split_chunk=64), prefill, live_rows!
    pt = torch.arange(n_pages, device=device, dtype=torch.int32).unsqueeze(0).contiguous()
    q_test_idx = torch.tensor([0, 15, 63, 64, 127, 191, 192, n_tokens - 1], device=device, dtype=torch.int64)
    q_sub = q_bms[q_test_idx].contiguous()
    pos_sub = pos[q_test_idx].contiguous()
    oracle_sub = _torch_muse_bms_oracle(q_sub, cache_bms, pt, pos_sub, kv_heads=kv_heads, kv_format=kv_format)

    # Decode (direct, max_splits=1; table_stride=0 for shared [1, n_pages] table)
    dec = _muse_attention.compile_attention_aot(heads=heads, kind="full", route="decode", kv_cache=kv_format)
    out_dec = torch.empty_like(q_sub)
    scratch = torch.empty(max(4096, dec.scratch_bytes(len(q_sub))["scratch"]), device=device, dtype=torch.uint8)
    dec.launch(q_sub, cache_bms, pos_sub, pt, out_dec, scratch, scalars=[len(q_sub), 0, 1])
    torch.cuda.synchronize()
    _assert_close_to_oracle(out_dec, oracle_sub, label=f"muse_h{heads}_{kv_format}_decode")

    # Split-decode (max_splits=32, split_chunk=64, live_rows=True)
    sdec_live = _muse_attention.compile_attention_aot(
        heads=heads, kind="full", route="decode", kv_cache=kv_format,
        max_splits=32, split_chunk=64, live_rows=True,
    )
    out_sdec = torch.full_like(q_sub, float("nan"))
    s_scratch = torch.empty(sdec_live.scratch_bytes(len(q_sub))["scratch"], device=device, dtype=torch.uint8)
    live_n = torch.tensor([len(q_sub)], device=device, dtype=torch.int32)
    sdec_live.launch(
        q_sub, cache_bms, pos_sub, pt, out_sdec, s_scratch, live_n,
        scalars=[len(q_sub), 0, 4],
    )
    torch.cuda.synchronize()
    _assert_close_to_oracle(out_sdec, oracle_sub, label=f"muse_h{heads}_{kv_format}_split_decode_live")

    # Prefill (full sequence; table_stride=0 for shared [1, n_pages] table)
    pre = _muse_attention.compile_attention_aot(heads=heads, kind="full", route="prefill", kv_cache=kv_format)
    out_pre = torch.empty_like(q_bms)
    pre_scratch = torch.empty(max(4096, pre.scratch_bytes(n_tokens)["scratch"]), device=device, dtype=torch.uint8)
    pre.launch(q_bms, cache_bms, pos, pt, out_pre, pre_scratch, scalars=[n_tokens, 0])
    torch.cuda.synchronize()
    _assert_close_to_oracle(out_pre[q_test_idx], oracle_sub, label=f"muse_h{heads}_{kv_format}_prefill")

    # Writer live_rows=True parity
    w_live = muse.compile_qk_norm_rope_aot(heads=heads, kind="full", kv_cache=kv_format, live_rows=True)
    cache_live = torch.full_like(cache_bms, 0xEE)
    staging_live = torch.zeros_like(staging)
    lr_live = torch.zeros_like(launch_rows)
    q_live = torch.zeros_like(q_raw)
    live_cut = torch.tensor([128], device=device, dtype=torch.int32)
    w_live.launch(
        q_raw, k_raw, v, pos, cos, sin, slots, q_live, cache_live, staging_live, staging_slots, lr_live, live_cut,
        scalars=[n_tokens, 64 * c, c],
    )
    torch.cuda.synchronize()
    assert torch.equal(q_live[:128], q_bms[:128])
    assert torch.equal(staging_live[0], staging[0])
    assert torch.equal(lr_live[:128], launch_rows[:128])
    assert (cache_live[2:] == 0xEE).all()


@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_muse_bms_i1_page_crossing_i2_option_a_and_oob_gpu(kv_format: str) -> None:
    """Muse Review #1152 I1 negative clobber vs positive split+seal + I2 Option (a) 1-slot E2E + OOB guard."""
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_page_layout, integer_record_layout
    from b12x.integration.cuteafd import _muse_attention, muse

    device = torch.device("cuda")
    heads, kv_heads = 64, 8
    rec = integer_record_layout(kv_heads, 64, 64, kv_format)
    page = integer_page_layout(kv_heads, 64, 64, kv_format)
    c = integer_bms_channels(rec)

    w = muse.compile_qk_norm_rope_aot(heads=heads, kind="full", kv_cache=kv_format)
    seal_s = muse.compile_muse_bms_seal_aot(heads=heads, kv_format=kv_format)
    seal_lr = muse.compile_muse_bms_seal_from_aot(heads=heads, kv_format=kv_format)
    dec = _muse_attention.compile_attention_aot(heads=heads, kind="full", route="decode", kv_cache=kv_format)

    # --- Part A: Review #1152 I1 page-crossing negative clobber vs positive split+seal ---
    # Sequence already has rows 0..49 on page 0; next 20 tokens span slots 50..69 (page 0 tail + page 1 head).
    n_tot = 70
    q_raw = _make_biased((n_tot, heads, 64), device=device, seed=4144)
    k_raw = _make_biased((n_tot, kv_heads, 64), device=device, seed=4145)
    v = _make_biased((n_tot, kv_heads, 64), device=device, seed=4146)
    pos = torch.arange(n_tot, device=device, dtype=torch.int64)
    cos = torch.ones((n_tot, 32), device=device, dtype=torch.bfloat16)
    sin = torch.zeros((n_tot, 32), device=device, dtype=torch.bfloat16)
    slots = torch.arange(n_tot, device=device, dtype=torch.int64)
    q_out = torch.empty_like(q_raw)

    # Bad (unsplit) launch: writes 0..49, then 50..69 in ONE launch with staging_slot=0 -> slots 64..69 clobber 0..5!
    cache_bad = torch.zeros((2, page.page_stride_bytes), device=device, dtype=torch.uint8)
    stage_bad = torch.zeros((1, 64, c), device=device, dtype=torch.bfloat16)
    ss_all0 = torch.zeros((n_tot,), device=device, dtype=torch.int32)
    w.launch(
        q_raw[:50], k_raw[:50], v[:50], pos[:50], cos, sin, slots[:50], q_out[:50],
        cache_bad, stage_bad, ss_all0[:50], None, scalars=[50, 64 * c, 0],
    )
    stage_row0_before = stage_bad[0, :6].clone()
    w.launch(
        q_raw[50:], k_raw[50:], v[50:], pos[50:], cos, sin, slots[50:], q_out[50:],
        cache_bad, stage_bad, ss_all0[50:], None, scalars=[20, 64 * c, 0],
    )
    torch.cuda.synchronize()
    assert not torch.equal(stage_bad[0, :6], stage_row0_before), "I1 negative test must prove staging clobber"

    # Good (split + seal between chunks) launch using strictly 1 staging slot:
    cache_good = torch.zeros((2, page.page_stride_bytes), device=device, dtype=torch.uint8)
    stage_good = torch.zeros((1, 64, c), device=device, dtype=torch.bfloat16)
    w.launch(
        q_raw[:50], k_raw[:50], v[:50], pos[:50], cos, sin, slots[:50], q_out[:50],
        cache_good, stage_good, ss_all0[:50], None, scalars=[50, 64 * c, 0],
    )
    w.launch(
        q_raw[50:64], k_raw[50:64], v[50:64], pos[50:64], cos, sin, slots[50:64], q_out[50:64],
        cache_good, stage_good, ss_all0[50:64], None, scalars=[14, 64 * c, 0],
    )
    seal_s.launch(
        stage_good, cache_good,
        torch.tensor([0], device=device, dtype=torch.int32),
        torch.tensor([0], device=device, dtype=torch.int32),
        scalars=[64 * c, 2, 1],
    )
    w.launch(
        q_raw[64:], k_raw[64:], v[64:], pos[64:], cos, sin, slots[64:], q_out[64:],
        cache_good, stage_good, ss_all0[64:], None, scalars=[6, 64 * c, 0],
    )
    torch.cuda.synchronize()
    pt2 = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    out_good = torch.empty_like(q_out[-1:])
    scratch = torch.empty(4096, device=device, dtype=torch.uint8)
    dec.launch(q_out[-1:], cache_good, pos[-1:], pt2, out_good, scratch, scalars=[1, 2, 1])
    torch.cuda.synchronize()
    oracle_good = _torch_muse_bms_oracle(q_out[-1:], cache_good, pt2, pos[-1:], kv_heads=kv_heads, kv_format=kv_format)
    _assert_close_to_oracle(out_good, oracle_good, label=f"muse_i1_split_{kv_format}")

    # --- Part B: Review #1152 I2 Option (a) mixed prefill + decode with strictly 1 staging slot + OOB guard ---
    # Prefill 1: tokens 0..29 (partial page 0 in slot 0).
    # Prefill 2: resumed tokens 30..63 (finish page 0 in slot 0) -> seal page 0 from slot 0.
    # Prefill 3: tokens 64..210: pages 1 & 2 interior (staging_slots=-1, staging=None zero-deref!) +
    #   page 3 trailing (tokens 192..210 in slot 0).
    # Decode: token 211 (launch_rows=None, launch_rows_stride=0 zero-deref!).
    n_i2 = 212
    q2 = _make_biased((n_i2, heads, 64), device=device, seed=4147)
    k2 = _make_biased((n_i2, kv_heads, 64), device=device, seed=4148)
    v2 = _make_biased((n_i2, kv_heads, 64), device=device, seed=4149)
    pos2 = torch.arange(n_i2, device=device, dtype=torch.int64)
    slots2 = torch.arange(n_i2, device=device, dtype=torch.int64)
    qo2 = torch.empty_like(q2)
    # 4 live pages + 1 sentinel page (pid=4) for OOB guard
    cache2 = torch.zeros((5, page.page_stride_bytes), device=device, dtype=torch.uint8)
    cache2[4].fill_(0xA5)
    stage1 = torch.zeros((1, 64, c), device=device, dtype=torch.bfloat16)  # STRICTLY 1 staging slot!
    lr2 = torch.empty((128, c), device=device, dtype=torch.bfloat16)
    ss_0 = torch.zeros((64,), device=device, dtype=torch.int32)
    ss_neg1 = torch.full((128,), -1, device=device, dtype=torch.int32)

    # Chunk 1: 0..30 (decode-like / partial page 0)
    w.launch(q2[:30], k2[:30], v2[:30], pos2[:30], cos, sin, slots2[:30], qo2[:30],
             cache2, stage1, ss_0[:30], None, scalars=[30, 64 * c, 0])
    # Chunk 2: resume 30..64 -> complete page 0 -> seal from staging slot 0 (+ OOB pid=4 test with num_pages=4)
    w.launch(q2[30:64], k2[30:64], v2[30:64], pos2[30:64], cos, sin, slots2[30:64], qo2[30:64],
             cache2, stage1, ss_0[:34], None, scalars=[34, 64 * c, 0])
    seal_s.launch(
        stage1, cache2,
        torch.tensor([0, 0, 0], device=device, dtype=torch.int32),
        torch.tensor([0, 4, -1], device=device, dtype=torch.int32),
        scalars=[64 * c, 4, 3],
    )
    # Chunk 3a: interior full pages 1 & 2 (tokens 64..192) with staging=None, staging_slots=-1!
    w.launch(q2[64:192], k2[64:192], v2[64:192], pos2[64:192], cos, sin, slots2[64:192], qo2[64:192],
             cache2, None, ss_neg1, lr2, scalars=[128, 64 * c, c])
    seal_lr.launch(
        lr2, cache2,
        torch.tensor([0, 64, 0], device=device, dtype=torch.int32),
        torch.tensor([1, 2, 4], device=device, dtype=torch.int32),
        scalars=[4, 3],
    )
    # Chunk 3b: trailing partial page 3 (tokens 192..211) into reused staging slot 0
    w.launch(q2[192:211], k2[192:211], v2[192:211], pos2[192:211], cos, sin, slots2[192:211], qo2[192:211],
             cache2, stage1, ss_0[:19], None, scalars=[19, 64 * c, 0])
    # Chunk 4: decode token 211 with launch_rows=None, launch_rows_stride=0
    w.launch(q2[211:212], k2[211:212], v2[211:212], pos2[211:212], cos, sin, slots2[211:212], qo2[211:212],
             cache2, stage1, ss_0[:1], None, scalars=[1, 64 * c, 0])
    torch.cuda.synchronize()

    assert (cache2[4] == 0xA5).all(), "OOB page_id >= num_pages modified sentinel page"
    pt4 = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int32)
    out_i2 = torch.empty_like(qo2[-1:])
    dec.launch(qo2[-1:], cache2, pos2[-1:], pt4, out_i2, scratch, scalars=[1, 4, 1])
    torch.cuda.synchronize()
    oracle_i2 = _torch_muse_bms_oracle(qo2[-1:], cache2, pt4, pos2[-1:], kv_heads=kv_heads, kv_format=kv_format)
    _assert_close_to_oracle(out_i2, oracle_i2, label=f"muse_i2_option_a_{kv_format}")


@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_muse_bms_big_pid_spec_invariance_and_cuda_graph_gpu(kv_format: str) -> None:
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_page_layout, integer_record_layout
    from b12x.integration.cuteafd import _muse_attention, muse

    device = torch.device("cuda")
    heads, kv_heads = 128, 16
    rec = integer_record_layout(kv_heads, 64, 64, kv_format)
    page = integer_page_layout(kv_heads, 64, 64, kv_format)
    c = integer_bms_channels(rec)

    # Pool > 4.2 GiB to force 64-bit addressing past 2^32 bytes!
    high = (1 << 32) // page.page_stride_bytes + 4
    total_pages = high + 3
    cache = torch.empty((total_pages, page.page_stride_bytes), device=device, dtype=torch.uint8)
    cache[0].fill_(0x5A)

    n_tokens = 150  # pages high, high+1 sealed; high+2 open
    q_raw = _make_biased((n_tokens, heads, 64), device=device, seed=4151)
    k_raw = _make_biased((n_tokens, kv_heads, 64), device=device, seed=4152)
    v = _make_biased((n_tokens, kv_heads, 64), device=device, seed=4153)
    pos = torch.arange(n_tokens, device=device, dtype=torch.int64)
    cos = torch.ones((n_tokens, 32), device=device, dtype=torch.bfloat16)
    sin = torch.zeros((n_tokens, 32), device=device, dtype=torch.bfloat16)
    slots = torch.arange(high * 64, high * 64 + n_tokens, device=device, dtype=torch.int64)
    q_out = torch.empty_like(q_raw)
    lr = torch.empty((n_tokens, c), device=device, dtype=torch.bfloat16)
    ss_neg1 = torch.full((n_tokens,), -1, device=device, dtype=torch.int32)

    w = muse.compile_qk_norm_rope_aot(heads=heads, kind="full", kv_cache=kv_format)
    seal_lr = muse.compile_muse_bms_seal_from_aot(heads=heads, kv_format=kv_format)
    dec = _muse_attention.compile_attention_aot(heads=heads, kind="full", route="decode", kv_cache=kv_format)

    w.launch(q_raw, k_raw, v, pos, cos, sin, slots, q_out, cache, None, ss_neg1, lr, scalars=[n_tokens, 64 * c, c])
    seal_lr.launch(
        lr, cache,
        torch.tensor([0, 64], device=device, dtype=torch.int32),
        torch.tensor([high, high + 1], device=device, dtype=torch.int32),
        scalars=[total_pages, 2],
    )
    torch.cuda.synchronize()
    assert (cache[0] == 0x5A).all()

    pt = torch.tensor([[high, high + 1, high + 2]], device=device, dtype=torch.int32)
    q64 = q_out[-64:].contiguous()
    pos64 = pos[-64:].contiguous()
    out64 = torch.empty_like(q64)
    scratch = torch.empty(max(4096, dec.scratch_bytes(64)["scratch"]), device=device, dtype=torch.uint8)

    with kernel_resolution_guard("Muse BMS big-pid spec==decode + CUDA graph"):
        dec.launch(q64, cache, pos64, pt, out64, scratch, scalars=[64, 0, 1])
        torch.cuda.synchronize()
        oracle_last = _torch_muse_bms_oracle(q64[-4:], cache, pt, pos64[-4:], kv_heads=kv_heads, kv_format=kv_format)
        _assert_close_to_oracle(out64[-4:], oracle_last, label=f"muse_big_pid_{kv_format}")

        # Strict spec == decode bitwise invariance across rows = 1, 2, 4, 8, 16, 32, 64
        for sub in (1, 2, 4, 8, 16, 32):
            sub_out = torch.empty_like(q64[:sub])
            dec.launch(q64[:sub], cache, pos64[:sub], pt, sub_out, scratch, scalars=[sub, 0, 1])
            torch.cuda.synchronize()
            assert torch.equal(sub_out, out64[:sub]), f"Muse {kv_format} spec!=decode at rows={sub}"

        # CUDA graph capture/replay == eager with 0 replay allocations
        g_out = torch.empty_like(q64)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dec.launch(q64, cache, pos64, pt, g_out, scratch, scalars=[64, 0, 1])
        g_out.zero_()
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(g_out, out64)
        assert (cache[0] == 0x5A).all()


# ---------------------------------------------------------------------------
# 5. MiniMax-M3 BMS (#416): Writer, Sealers, Decode/Extend Attention, I1/I2, Big-PID, Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("heads", [4, 2])
@pytest.mark.parametrize("kv_format", BMS_FORMATS)
@pytest.mark.parametrize("mode", ["decode", "extend"])
def test_minimax_bms_e2e_oracle_g3_parity_and_live_gpu(heads: int, kv_format: str, mode: str) -> None:
    require_b12x()
    from b12x.attention._shared.kv_int_quant import gqa_bms_page_layout, gqa_record_layout, is_bms_fmt
    from b12x.integration.cuteafd import minimax, minimax_attention

    device = torch.device("cuda")
    qh = heads * 16
    kfmt, _, vfmt = kv_format.partition(":")
    vfmt = vfmt or kfmt
    kl = gqa_record_layout(heads, 128, 0, kfmt)
    vl = gqa_record_layout(heads, 128, 0, vfmt)
    kp_layout = gqa_bms_page_layout(kl, page_rows=64)
    vp_layout = gqa_bms_page_layout(vl, page_rows=64)
    k_is_bms = is_bms_fmt(kl.k_fmt)
    v_is_bms = is_bms_fmt(vl.k_fmt)
    plane_c = heads * 128
    stage_c = (2 * plane_c) if k_is_bms else plane_c
    k1_fmt = "i4" if kv_format == "i4m" else "i8:i4"

    # 6 pages (384 tokens): seal pages 0..3 (0 from staging, 1..3 from launch_rows), leave 4..5 open
    n_pages, n_tokens = 6, 365
    k = _make_biased((n_tokens, heads, 128), device=device, seed=4161)
    v = _make_biased((n_tokens, heads, 128), device=device, seed=4162)
    slots = torch.arange(n_tokens, device=device, dtype=torch.int64)

    kp = torch.full((n_pages, kp_layout.page_stride_bytes), 0xEE, device=device, dtype=torch.uint8)
    vp = torch.full((n_pages, vp_layout.page_stride_bytes), 0xEE, device=device, dtype=torch.uint8)
    kp_k1 = torch.full((n_pages * 64, kl.record_bytes), 0xEE, device=device, dtype=torch.uint8)
    vp_k1 = torch.full((n_pages * 64, vl.record_bytes), 0xEE, device=device, dtype=torch.uint8)
    staging = torch.zeros((2, 64, stage_c), device=device, dtype=torch.bfloat16)
    ss = torch.full((n_tokens,), -1, device=device, dtype=torch.int32)
    ss[:64] = 0
    ss[320:] = 1
    lr = torch.empty((n_tokens, stage_c), device=device, dtype=torch.bfloat16)

    pack_bms = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format=kv_format)
    pack_k1 = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format=k1_fmt)
    pack_bms.launch(k, v, slots, kp, vp, staging, ss, lr, scalars=[n_tokens, 64 * stage_c, stage_c])
    pack_k1.launch(k, v, slots, kp_k1, vp_k1, scalars=[n_tokens])
    torch.cuda.synchronize()

    # Exact G3 bitwise K1 open-page parity on all pages before sealing + zero headers
    for p in range(n_pages):
        t0, t1 = p * 64, min((p + 1) * 64, n_tokens)
        assert torch.equal(kp[p, : (t1 - t0) * kl.record_bytes], kp_k1[t0:t1].reshape(-1))
        assert torch.equal(vp[p, : (t1 - t0) * vl.record_bytes], vp_k1[t0:t1].reshape(-1))
        if k_is_bms:
            assert torch.count_nonzero(kp[p, kp_layout.headers_offset :]) == 0
        assert torch.count_nonzero(vp[p, vp_layout.headers_offset :]) == 0

    # Seal page 0 from staging slot 0, pages 1..3 from launch_rows (K at +0, V at +plane_c for i4m)
    seal_s = minimax.compile_minimax_bms_seal_aot(heads=heads, kv_format=kv_format)
    seal_lr = minimax.compile_minimax_bms_seal_from_aot(heads=heads, kv_format=kv_format)
    s_slots = torch.tensor([0], device=device, dtype=torch.int32)
    s_pids = torch.tensor([0], device=device, dtype=torch.int32)
    lr_starts = torch.tensor([64, 128, 192], device=device, dtype=torch.int32)
    lr_pids = torch.tensor([1, 2, 3], device=device, dtype=torch.int32)
    if k_is_bms:
        seal_s.launch(staging, kp, s_slots, s_pids, scalars=[64 * stage_c, n_pages, 1])
        seal_lr.launch(lr, kp, lr_starts, lr_pids, scalars=[n_pages, 3])
    staging_v = staging[:, :, plane_c:] if k_is_bms else staging
    lr_v = lr[:, plane_c:] if k_is_bms else lr
    seal_s.launch(staging_v, vp, s_slots, s_pids, scalars=[64 * stage_c, n_pages, 1])
    seal_lr.launch(lr_v, vp, lr_starts, lr_pids, scalars=[n_pages, 3])
    torch.cuda.synchronize()

    # Unpack physical K/V pages for independent Torch oracle
    kd = torch.cat([_unpack_planar_page(kp[p], kl, k_is_bms) for p in range(n_pages)], dim=0)
    vd = torch.cat([_unpack_planar_page(vp[p], vl, v_is_bms) for p in range(n_pages)], dim=0)

    cap, rows = 16, 7
    gen = torch.Generator(device=device)
    gen.manual_seed(4163)
    q = (torch.randn((cap, qh, 128), generator=gen, device=device) * 0.45).bfloat16()
    table = torch.arange(n_pages, device=device, dtype=torch.int32).repeat(cap, 1).contiguous()
    if mode == "extend":
        lengths = torch.tensor([n_tokens, 195], device=device, dtype=torch.int32)
        cu = torch.tensor([0, 4, rows], device=device, dtype=torch.int32)
        req = [0, 0, 0, 0, 1, 1, 1]
        visible = [n_tokens - 3, n_tokens - 2, n_tokens - 1, n_tokens, 193, 194, 195]
    else:
        visible = [1, 31, 64, 129, 256, 325, n_tokens]
        lengths = torch.tensor(visible, device=device, dtype=torch.int32)
        cu = torch.arange(rows + 1, device=device, dtype=torch.int32)
        req = list(range(rows))

    selected = torch.full((heads, cap, 16), -1, device=device, dtype=torch.int32)
    for h in range(heads):
        for r in range(rows):
            n_blk = (visible[r] + 127) // 128
            selected[h, r, :n_blk] = torch.arange(n_blk, device=device, dtype=torch.int32)

    out = torch.empty_like(q)
    lse = torch.empty((cap, qh), device=device, dtype=torch.float32)
    prog = minimax_attention.compile_minimax_attention_aot(
        max_rows=cap, max_batch=cap, mode=mode, query_heads=qh, kv_heads=heads, kv_format=kv_format,
    )
    scratch = torch.empty(prog.scratch_bytes(cap)["scratch"], device=device, dtype=torch.uint8)
    prog.launch(q, kp, vp, table, lengths, cu, selected, out, lse, scratch, scalars=[rows, len(lengths), n_pages, n_pages])
    torch.cuda.synchronize()

    # Check values AND base-2 LSE against Torch oracle
    inv_ln2 = 1.0 / math.log(2.0)
    oracle = torch.zeros_like(q[:rows])
    oracle_lse = torch.zeros_like(lse[:rows])
    for r in range(rows):
        for h in range(heads):
            hits = selected[h, r][selected[h, r] >= 0].tolist()
            pos_list = [p for b in hits for p in range(b * 128, min((b + 1) * 128, visible[r]))]
            pos_t = torch.tensor(pos_list, device=device, dtype=torch.int64)
            qr = q[r, h * 16 : (h + 1) * 16].double()
            kr = kd[pos_t, h].double()
            vr = vd[pos_t, h].double()
            scores = qr @ kr.T * (128 ** -0.5)
            oracle_lse[r, h * 16 : (h + 1) * 16] = (torch.logsumexp(scores, dim=-1) * inv_ln2).float()
            oracle[r, h * 16 : (h + 1) * 16] = (torch.softmax(scores, dim=-1) @ vr).bfloat16()
    _assert_close_to_oracle(out[:rows], oracle, label=f"minimax_h{heads}_{kv_format}_{mode}")
    assert (lse[:rows] - oracle_lse).abs().max().item() < 0.05

    # live_rows=True bitwise parity on decode + writer
    if mode == "decode":
        prog_live = minimax_attention.compile_minimax_attention_aot(
            max_rows=cap, max_batch=cap, mode="decode", query_heads=qh, kv_heads=heads,
            kv_format=kv_format, live_rows=True,
        )
        out_live = torch.full_like(q, float("nan"))
        lse_live = torch.full_like(lse, float("nan"))
        live_n = torch.tensor([rows], device=device, dtype=torch.int32)
        prog_live.launch(
            q, kp, vp, table, lengths, cu, selected, out_live, lse_live, scratch, live_n,
            scalars=[cap, cap, n_pages, n_pages],
        )
        torch.cuda.synchronize()
        assert torch.equal(out_live[:rows], out[:rows])
        assert torch.equal(lse_live[:rows], lse[:rows])


@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_minimax_bms_i1_i2_option_a_oob_big_pid_and_graph_gpu(kv_format: str) -> None:
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.kv_int_quant import gqa_bms_page_layout, gqa_record_layout, is_bms_fmt
    from b12x.integration.cuteafd import minimax, minimax_attention

    device = torch.device("cuda")
    heads, qh = 4, 64
    kfmt, _, vfmt = kv_format.partition(":")
    vfmt = vfmt or kfmt
    kl = gqa_record_layout(heads, 128, 0, kfmt)
    vl = gqa_record_layout(heads, 128, 0, vfmt)
    kp_layout = gqa_bms_page_layout(kl, page_rows=64)
    vp_layout = gqa_bms_page_layout(vl, page_rows=64)
    k_is_bms = is_bms_fmt(kl.k_fmt)
    plane_c = heads * 128
    stage_c = (2 * plane_c) if k_is_bms else plane_c

    pack = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format=kv_format)
    seal_s = minimax.compile_minimax_bms_seal_aot(heads=heads, kv_format=kv_format)
    seal_lr = minimax.compile_minimax_bms_seal_from_aot(heads=heads, kv_format=kv_format)

    # --- Part A: I1 negative clobber vs positive split+seal ---
    n_i1 = 70
    k1 = _make_biased((n_i1, heads, 128), device=device, seed=4164)
    v1 = _make_biased((n_i1, heads, 128), device=device, seed=4165)
    slots1 = torch.arange(n_i1, device=device, dtype=torch.int64)
    ss0 = torch.zeros((n_i1,), device=device, dtype=torch.int32)
    kp_bad = torch.zeros((2, kp_layout.page_stride_bytes), device=device, dtype=torch.uint8)
    vp_bad = torch.zeros((2, vp_layout.page_stride_bytes), device=device, dtype=torch.uint8)
    st_bad = torch.zeros((1, 64, stage_c), device=device, dtype=torch.bfloat16)
    pack.launch(k1[:50], v1[:50], slots1[:50], kp_bad, vp_bad, st_bad, ss0[:50], None, scalars=[50, 64 * stage_c, 0])
    before = st_bad[0, :6].clone()
    pack.launch(k1[50:], v1[50:], slots1[50:], kp_bad, vp_bad, st_bad, ss0[50:], None, scalars=[20, 64 * stage_c, 0])
    torch.cuda.synchronize()
    assert not torch.equal(st_bad[0, :6], before), "MiniMax I1 negative test must show staging clobber"

    # --- Part B: Big-PID (> 2 GiB) + I2 Option (a) 1-slot E2E + OOB guard + spec==decode + CUDA graph ---
    high = (1 << 31) // min(kp_layout.page_stride_bytes, vp_layout.page_stride_bytes) + 3
    n_live_pages = 4  # high+0..high+2 sealed, high+3 open; high+4 sentinel for OOB
    total_pages = high + n_live_pages + 1
    sentinel_pid = high + n_live_pages
    kp = torch.empty((total_pages, kp_layout.page_stride_bytes), device=device, dtype=torch.uint8)
    vp = torch.empty((total_pages, vp_layout.page_stride_bytes), device=device, dtype=torch.uint8)
    kp[0].fill_(0x5A)
    vp[0].fill_(0x5A)
    kp[sentinel_pid].fill_(0xA5)
    vp[sentinel_pid].fill_(0xA5)

    n_tok = 212
    k = _make_biased((n_tok, heads, 128), device=device, seed=4166)
    v = _make_biased((n_tok, heads, 128), device=device, seed=4167)
    slots = torch.arange(high * 64, high * 64 + n_tok, device=device, dtype=torch.int64)
    stage1 = torch.zeros((1, 64, stage_c), device=device, dtype=torch.bfloat16)  # STRICTLY 1 staging slot
    lr = torch.empty((128, stage_c), device=device, dtype=torch.bfloat16)
    ss_0 = torch.zeros((64,), device=device, dtype=torch.int32)
    ss_neg1 = torch.full((128,), -1, device=device, dtype=torch.int32)

    # Chunk 1 + 2: partial page high+0 (0..30 then 30..64) -> seal from staging slot 0 (+ OOB sentinel check)
    pack.launch(k[:30], v[:30], slots[:30], kp, vp, stage1, ss_0[:30], None, scalars=[30, 64 * stage_c, 0])
    pack.launch(k[30:64], v[30:64], slots[30:64], kp, vp, stage1, ss_0[:34], None, scalars=[34, 64 * stage_c, 0])
    if k_is_bms:
        seal_s.launch(
            stage1, kp,
            torch.tensor([0, 0, 0], device=device, dtype=torch.int32),
            torch.tensor([high, sentinel_pid, -1], device=device, dtype=torch.int32),
            scalars=[64 * stage_c, sentinel_pid, 3],
        )
    stage1_v = stage1[:, :, plane_c:] if k_is_bms else stage1
    seal_s.launch(
        stage1_v, vp,
        torch.tensor([0, 0, 0], device=device, dtype=torch.int32),
        torch.tensor([high, sentinel_pid, -1], device=device, dtype=torch.int32),
        scalars=[64 * stage_c, sentinel_pid, 3],
    )
    # Chunk 3a: interior pages high+1, high+2 with staging=None, staging_slots=-1 (zero-deref proof!)
    pack.launch(k[64:192], v[64:192], slots[64:192], kp, vp, None, ss_neg1, lr, scalars=[128, 64 * stage_c, stage_c])
    if k_is_bms:
        seal_lr.launch(
            lr, kp,
            torch.tensor([0, 64, 0], device=device, dtype=torch.int32),
            torch.tensor([high + 1, high + 2, sentinel_pid], device=device, dtype=torch.int32),
            scalars=[sentinel_pid, 3],
        )
    lr_v = lr[:, plane_c:] if k_is_bms else lr
    seal_lr.launch(
        lr_v, vp,
        torch.tensor([0, 64, 0], device=device, dtype=torch.int32),
        torch.tensor([high + 1, high + 2, sentinel_pid], device=device, dtype=torch.int32),
        scalars=[sentinel_pid, 3],
    )
    # Chunk 3b + 4: trailing open page high+3 (192..211) + decode token 211 (launch_rows=None, stride=0)
    pack.launch(k[192:211], v[192:211], slots[192:211].clone(), kp, vp, stage1, ss_0[:19], None, scalars=[19, 64 * stage_c, 0])
    pack.launch(k[211:212], v[211:212], slots[211:212].clone(), kp, vp, stage1, ss_0[:1], None, scalars=[1, 64 * stage_c, 0])
    torch.cuda.synchronize()

    assert (kp[0] == 0x5A).all() and (vp[0] == 0x5A).all()
    assert (kp[sentinel_pid] == 0xA5).all() and (vp[sentinel_pid] == 0xA5).all()

    # Decode attention: spec == decode bitwise invariance (rows = 1..64) + CUDA graph replay (0 allocs)
    cap = 64
    gen = torch.Generator(device=device)
    gen.manual_seed(4168)
    q64 = (torch.randn((cap, qh, 128), generator=gen, device=device) * 0.4).bfloat16()
    table = (torch.arange(n_live_pages, device=device, dtype=torch.int32) + high).repeat(cap, 1).contiguous()
    lengths = torch.tensor([1 + (i * 3) % n_tok for i in range(cap)], device=device, dtype=torch.int32)
    cu = torch.arange(cap + 1, device=device, dtype=torch.int32)
    selected = torch.full((heads, cap, 16), -1, device=device, dtype=torch.int32)
    for h in range(heads):
        for r in range(cap):
            nb = (int(lengths[r].item()) + 127) // 128
            selected[h, r, :nb] = torch.arange(nb, device=device, dtype=torch.int32)

    dec = minimax_attention.compile_minimax_attention_aot(
        max_rows=cap, max_batch=cap, mode="decode", query_heads=qh, kv_heads=heads, kv_format=kv_format,
    )
    scratch = torch.empty(dec.scratch_bytes(cap)["scratch"], device=device, dtype=torch.uint8)
    out64 = torch.empty_like(q64)
    lse64 = torch.empty((cap, qh), device=device, dtype=torch.float32)

    with kernel_resolution_guard("MiniMax BMS big-pid spec==decode + CUDA graph"):
        dec.launch(q64, kp, vp, table, lengths, cu, selected, out64, lse64, scratch,
                   scalars=[cap, cap, n_live_pages, total_pages])
        torch.cuda.synchronize()
        # Check last row against Torch oracle
        kd = torch.cat([_unpack_planar_page(kp[high + p], kl, k_is_bms) for p in range(n_live_pages)], dim=0)
        vd = torch.cat([_unpack_planar_page(vp[high + p], vl, True) for p in range(n_live_pages)], dim=0)
        r = cap - 1
        vis = int(lengths[r].item())
        oracle_r = torch.zeros((qh, 128), device=device, dtype=torch.bfloat16)
        for h in range(heads):
            qr = q64[r, h * 16 : (h + 1) * 16].double()
            kr = kd[:vis, h].double()
            vr = vd[:vis, h].double()
            oracle_r[h * 16 : (h + 1) * 16] = (torch.softmax(qr @ kr.T * (128 ** -0.5), dim=-1) @ vr).bfloat16()
        _assert_close_to_oracle(out64[r], oracle_r, label=f"minimax_big_pid_{kv_format}")

        # Strict spec == decode bitwise invariance across rows = 1, 2, 4, 8, 16, 32, 64
        # (q2k_indices keeps fixed [kv_heads, max_rows, 16] ABI stride across all live row counts).
        for sub in (1, 2, 4, 8, 16, 32):
            sub_out = torch.empty_like(q64[:sub])
            sub_lse = torch.empty((sub, qh), device=device, dtype=torch.float32)
            dec.launch(q64[:sub], kp, vp, table[:sub], lengths[:sub], cu[: sub + 1],
                       selected, sub_out, sub_lse, scratch,
                       scalars=[sub, sub, n_live_pages, total_pages])
            torch.cuda.synchronize()
            assert torch.equal(sub_out, out64[:sub]), f"MiniMax {kv_format} spec!=decode at rows={sub}"

        # CUDA graph capture/replay == eager with 0 replay allocations
        g_out = torch.empty_like(q64)
        g_lse = torch.empty_like(lse64)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dec.launch(q64, kp, vp, table, lengths, cu, selected, g_out, g_lse, scratch,
                       scalars=[cap, cap, n_live_pages, total_pages])
        g_out.zero_()
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(g_out, out64)
        assert (kp[0] == 0x5A).all() and (vp[0] == 0x5A).all()


# ---------------------------------------------------------------------------
# 6. MiMo-V2 Per-Family Sealers (#416): mimof / mimof2 / mimop / mimop2 E2E + OOB
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("geom_name,tp", [("flash", 1), ("flash", 2), ("pro", 2)])
@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_mimo_bms_per_family_sealers_e2e_gpu(geom_name: str, tp: int, kv_format: str) -> None:
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_page_layout, integer_record_layout
    from b12x.attention._shared.kv_int_quant import unpack_gqa_bms_page_torch
    from b12x.integration.cuteafd import MIMO_V26_PRO, MIMO_V2_FLASH, MiMoGeometry, mimo_attention as ma

    device = torch.device("cuda")
    base_g = MIMO_V2_FLASH if geom_name == "flash" else MIMO_V26_PRO
    g = (
        base_g
        if tp == 1
        else MiMoGeometry(
            name=f"{base_g.name}_tp{tp}",
            hidden=base_g.hidden,
            heads=base_g.heads // tp,
            full_kv_heads=base_g.full_kv_heads // tp,
            swa_kv_heads=base_g.swa_kv_heads // tp,
            qk_head_dim=base_g.qk_head_dim,
            v_head_dim=base_g.v_head_dim,
            rope_dim=base_g.rope_dim,
            window=base_g.window,
            ring_rows=base_g.ring_rows,
            page_rows=base_g.page_rows,
            v_scale=base_g.v_scale,
            full_rope_theta=base_g.full_rope_theta,
            swa_rope_theta=base_g.swa_rope_theta,
            qkv_k_stride=base_g.qkv_k_stride,
        )
    )
    kv_heads = g.full_kv_heads
    rec = integer_record_layout(kv_heads, 192, 128, kv_format)
    page = integer_page_layout(kv_heads, 192, 128, kv_format)
    c = integer_bms_channels(rec)

    n_pages, n_tokens = 3, 150
    qkv = _make_biased((n_tokens, g.qkv_width("full")), device=device, seed=4169)
    pos = torch.arange(n_tokens, device=device, dtype=torch.int64)
    cos_sin = _make_mimo_cos_sin(n_tokens + 4, g.full_rope_theta, device=device)
    kv_slots = torch.arange(n_tokens, device=device, dtype=torch.int64)
    q = torch.empty((n_tokens, g.heads, 192), device=device, dtype=torch.bfloat16)
    cache = torch.zeros((n_pages + 1, page.page_stride_bytes), device=device, dtype=torch.uint8)
    cache[n_pages].fill_(0xA5)  # sentinel page for OOB check
    staging = torch.zeros((1, 64, c), device=device, dtype=torch.bfloat16)
    ss = torch.full((n_tokens,), -1, device=device, dtype=torch.int32)
    ss[:64] = 0
    lr = torch.empty((n_tokens, c), device=device, dtype=torch.bfloat16)

    post = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=n_tokens, kv=kv_format)
    seal_s = ma.compile_mimo_bms_seal_aot(g, kv=kv_format)
    seal_lr = ma.compile_mimo_bms_seal_from_aot(g, kv=kv_format)
    dec = ma.compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=8, kv=kv_format)

    post.launch(qkv, pos, cos_sin, kv_slots, q, cache, staging, ss, lr, scalars=[n_tokens, 64 * c, c])
    seal_s.launch(
        staging, cache,
        torch.tensor([0, 0], device=device, dtype=torch.int32),
        torch.tensor([0, n_pages], device=device, dtype=torch.int32),
        scalars=[64 * c, n_pages, 2],
    )
    seal_lr.launch(
        lr, cache,
        torch.tensor([64, 0], device=device, dtype=torch.int32),
        torch.tensor([1, n_pages], device=device, dtype=torch.int32),
        scalars=[n_pages, 2],
    )
    torch.cuda.synchronize()
    assert (cache[n_pages] == 0xA5).all()

    pt = torch.tensor([[0, 1, 2]], device=device, dtype=torch.int32)
    q_last = q[-4:].contiguous()
    pos_last = pos[-4:].contiguous()
    out = torch.empty((4, g.heads, 128), device=device, dtype=torch.bfloat16)
    scratch = torch.empty(max(4096, dec.scratch_bytes(4)["scratch"]), device=device, dtype=torch.uint8)
    dec.launch(q_last, cache, pos_last, pt, out, scratch, scalars=[4, 0, 1])
    torch.cuda.synchronize()

    # Torch oracle
    ks, vs = [], []
    for p in range(n_pages):
        kp, vp = unpack_gqa_bms_page_torch(cache[p], rec, page_rows=64)
        ks.append(kp)
        vs.append(vp)
    k_all, v_all = torch.cat(ks, dim=0), torch.cat(vs, dim=0)
    group = g.heads // kv_heads
    oracle = torch.zeros_like(out)
    for r in range(4):
        nk = int(pos_last[r].item()) + 1
        qr = q_last[r].view(kv_heads, group, 192).float()
        kf = k_all[:nk].permute(1, 0, 2).float()
        vf = v_all[:nk].permute(1, 0, 2).float()
        probs = torch.softmax(torch.einsum("hgd,hnd->hgn", qr, kf) * g.softmax_scale, dim=-1).bfloat16().float()
        oracle[r] = torch.einsum("hgn,hnd->hgd", probs, vf).reshape(g.heads, 128).bfloat16()
    _assert_close_to_oracle(out, oracle, label=f"mimo_{geom_name}_tp{tp}_{kv_format}")
