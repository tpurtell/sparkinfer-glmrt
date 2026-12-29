"""CPU and GPU verification for ``qwen4moe2``, one GPU of Qwen4 MoE's two-GPU head split.

CPU tests:
* exact ``QWEN4_MOE_TP2 = qwen4_tp2_half(QWEN4_MOE)`` geometry and 22-stem inventory
  (14 exact + 8 ``*_live`` twins) with whole-width ``qwen4moe`` untouched;
* offline SM120 AOT export of all 22 ``qwen4moe2_*`` programs with header/ELF validation
  and zero local-memory spills via ``cuobjdump``.

GPU tests (SM120):
* independent Torch FP64/BF16 oracle + split-rank equivalence (``rank0_f32 + rank1_f32``)
  against whole-width ``qwen4moe`` for GDN (decode + prefill + spec verify/commit),
  full attention (BF16 and FP8 KV, decode + prefill), and shared expert;
* big-PID 64-bit addressing (``page_id * page_stride_bytes > 2^31``) on
  ``qwen4moe2_attn_post_c*`` and ``qwen4moe2_sparse_gqa*`` for both BF16 and FP8 KV;
* CUDA graph capture/replay of all 8 ``*_live`` twins across ``live_rows in {1, 2, 8, 16, 64}``
  under frozen kernel resolution: 0 recompiles, 0 replay allocations, untouched inactive tail
  rows, and exact bitwise ``M=1`` vs ``M=16`` (and all widths + eager) invariance.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest
import torch

from ..conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]
BF16, F32 = torch.bfloat16, torch.float32
U = 2.0 ** -8  # BF16 unit roundoff

EXPECTED_EXACT_STEMS = (
    "qwen4moe2_gdn_commit",
    "qwen4moe2_gdn_m64",
    "qwen4moe2_gdn_m4096",
    "qwen4moe2_attn_projection_m64",
    "qwen4moe2_attn_projection_m4096",
    "qwen4moe2_attn_post_c",
    "qwen4moe2_attn_post_c_kv_fp8",
    "qwen4moe2_sparse_gqa_m64",
    "qwen4moe2_sparse_gqa_m4096",
    "qwen4moe2_sparse_gqa_kv_fp8_m64",
    "qwen4moe2_sparse_gqa_kv_fp8_m4096",
    "qwen4moe2_attn_o_m64",
    "qwen4moe2_attn_o_m4096",
    "qwen4moe2_shared",
)

EXPECTED_LIVE_STEMS = (
    "qwen4moe2_gdn_m64_live",
    "qwen4moe2_attn_projection_m64_live",
    "qwen4moe2_attn_post_c_live",
    "qwen4moe2_attn_post_c_kv_fp8_live",
    "qwen4moe2_sparse_gqa_m64_live",
    "qwen4moe2_sparse_gqa_kv_fp8_m64_live",
    "qwen4moe2_attn_o_m64_live",
    "qwen4moe2_shared_live",
)

ALL_EXPECTED_STEMS = EXPECTED_EXACT_STEMS + EXPECTED_LIVE_STEMS


# ---------------------------------------------------------------------------
# CPU contract & offline SM120 AOT export tests
# ---------------------------------------------------------------------------


def test_qwen4moe2_geometry_and_inventory():
    from b12x.integration.cuteafd._common import (
        QWEN4_MOE,
        QWEN4_MOE_TP2,
        QWEN4_MOE_TP2_DECODE_TILES,
        Qwen4MoeGeometry,
        qwen4_tp2_half,
        qwen4moe_decode_tiles,
        qwen_core_name,
    )
    from b12x.integration.cuteafd._qwen4_gdn_kernels import gdn_replay_layout
    from b12x.integration.cuteafd.qwen4 import _MtpFeedback, _Shared, _shared_rows, shared_scratch_bytes, _align
    from b12x.integration.cuteafd.qwen4_attention import _AttentionProjection, _AttnO
    from b12x.integration.cuteafd.qwen4_gdn import _Gdn
    from b12x.integration.cuteafd.qwen4moe_core import (
        compile_qwen4moe_core,
        head_split_program_inventory,
        program_inventory,
    )

    h = qwen4_tp2_half(QWEN4_MOE)
    assert h == QWEN4_MOE_TP2
    assert isinstance(h, Qwen4MoeGeometry)
    assert h.name == "qwen4_moe_tp2"
    assert (h.hidden, h.heads, h.kv_heads, h.head_dim) == (2048, 8, 1, 256)
    assert (h.gdn_key_heads, h.gdn_value_heads, h.gdn_head_dim) == (8, 16, 128)
    assert (h.gdn_key_width, h.gdn_value_width, h.gdn_conv_width, h.gdn_in_width) == (1024, 2048, 4096, 6176)
    assert (h.attn_in_width, h.heads * h.head_dim) == (5248, 2048)
    assert (h.shared_inter, _shared_rows(h)) == (256, 513)
    assert (h.kv_record_bytes("bf16"), h.kv_record_bytes("fp8")) == (1024, 528)
    assert (h.kv_page_stride_bytes("bf16"), h.kv_page_stride_bytes("fp8")) == (65536, 33792)
    assert gdn_replay_layout(h.gdn_key_heads, h.gdn_value_heads, h.gdn_conv_width)["bytes"] == 1_318_912
    assert qwen_core_name(QWEN4_MOE, "gdn") == "qwen4moe_gdn"
    assert qwen_core_name(h, "gdn") == "qwen4moe2_gdn"
    for rows in (1, 64, 4096):
        assert shared_scratch_bytes(h, rows, True) == shared_scratch_bytes(h, rows) - _align(rows * h.hidden * 2)

    # Scoped head-split decode tiles: all 5 half shapes tuned, whole-width (2048, 2048) mtp_feedback untouched.
    expected_half_shapes = ((6176, 2048), (5248, 2048), (2048, 2048), (513, 2048), (2048, 256))
    assert set(QWEN4_MOE_TP2_DECODE_TILES) == set(expected_half_shapes)
    for shape in expected_half_shapes:
        assert qwen4moe_decode_tiles(*shape, head_split=True) == QWEN4_MOE_TP2_DECODE_TILES[shape]
        assert qwen4moe_decode_tiles(*shape, head_split=False) == ()
    assert _MtpFeedback(QWEN4_MOE).fc.tiles_by_rows == ()
    gdn_h = _Gdn(h, max_rows=64, decode=True, fp32_out=True)
    assert gdn_h.in_proj.inner.tiles_by_rows == QWEN4_MOE_TP2_DECODE_TILES[(6176, 2048)]
    assert gdn_h.o_proj.fixed_tma and gdn_h.o_proj.inner.tiles_by_rows == QWEN4_MOE_TP2_DECODE_TILES[(2048, 2048)]
    assert _AttentionProjection(h, max_rows=64).proj.inner.tiles_by_rows == QWEN4_MOE_TP2_DECODE_TILES[(5248, 2048)]
    ao_h = _AttnO(h, max_rows=64, fp32_out=True)
    assert ao_h.o_proj.fixed_tma and ao_h.o_proj.inner.tiles_by_rows == QWEN4_MOE_TP2_DECODE_TILES[(2048, 2048)]
    sh_h = _Shared(h, fp32_out=True)
    assert sh_h.gate_up.tiles_by_rows == QWEN4_MOE_TP2_DECODE_TILES[(513, 2048)]
    assert sh_h.down.tiles_by_rows == QWEN4_MOE_TP2_DECODE_TILES[(2048, 256)]

    base = head_split_program_inventory(include_live=False)
    full = head_split_program_inventory(include_live=True)
    assert set(base) == set(EXPECTED_EXACT_STEMS)
    assert set(full) == set(ALL_EXPECTED_STEMS)
    assert len(base) == 14 and len(full) == 22

    # Whole-width default inventory must stay 100% untouched.
    whole_default = program_inventory()
    assert all(name.startswith("qwen4moe_") for name in whole_default)
    whole_plus_split = program_inventory(include_head_split=True)
    assert set(whole_plus_split) == set(whole_default) | set(EXPECTED_EXACT_STEMS)

    with pytest.raises(ValueError, match="eager program"):
        compile_qwen4moe_core("qwen4moe2_gdn_commit", live_rows=True)
    for stem in (
        "qwen4moe2_gdn_m4096",
        "qwen4moe2_attn_projection_m4096",
        "qwen4moe2_sparse_gqa_m4096",
        "qwen4moe2_sparse_gqa_kv_fp8_m4096",
        "qwen4moe2_attn_o_m4096",
    ):
        with pytest.raises(ValueError, match="prefill program.*live_rows"):
            compile_qwen4moe_core(stem, live_rows=True)


def test_qwen4moe2_offline_sm120_export_and_zero_spills(tmp_path):
    """Offline CPU-only export of all 22 ``qwen4moe2_*`` programs for SM120 + zero spill audit."""
    cmd = [
        sys.executable,
        str(ROOT / "scripts/export_qwen4moe_core.py"),
        "--arch",
        "120",
        "--output",
        str(tmp_path),
        *(arg for name in ALL_EXPECTED_STEMS for arg in ("--program", name)),
    ]
    subprocess.run(
        cmd,
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""},
    )

    receipts = {name: json.loads((tmp_path / f"{name}.json").read_text()) for name in ALL_EXPECTED_STEMS}

    # Verify core geometries and FP32 partial ABIs.
    assert receipts["qwen4moe2_gdn_commit"]["geometry"] == {
        "value_heads": 16,
        "key_heads": 8,
        "channels": 4096,
        "replay_rows": 64,
        "replay_bytes": 1_318_912,
    }
    for name in ("qwen4moe2_gdn_m64", "qwen4moe2_gdn_m64_live", "qwen4moe2_gdn_m4096"):
        rec = receipts[name]
        assert rec["geometry"]["hidden"] == 2048
        assert rec["geometry"]["key_heads"] == 8
        assert rec["geometry"]["value_heads"] == 16
        assert rec["geometry"]["in_width"] == 6176
        assert rec["geometry"]["output_dtype"] == "float32"
        ptrs = {p[0]: p for p in rec["abi"]["pointers"]}
        assert ptrs["w_in"] == ["w_in", "bfloat16", "[6176,2048]", "in"]
        assert ptrs["w_out"] == ["w_out", "bfloat16", "[2048,2048]", "in"]
        assert ptrs["out"] == ["out", "float32", "[rows,2048]", "out"]
        assert ("live_rows_ptr" in ptrs) == name.endswith("_live")

    for name in ("qwen4moe2_attn_projection_m64", "qwen4moe2_attn_projection_m64_live", "qwen4moe2_attn_projection_m4096"):
        rec = receipts[name]
        assert rec["geometry"]["hidden"] == 2048
        assert rec["geometry"]["in_width"] == 5248
        ptrs = {p[0]: p for p in rec["abi"]["pointers"]}
        assert ptrs["w_in"] == ["w_in", "bfloat16", "[5248,2048]", "in"]
        assert ("live_rows_ptr" in ptrs) == name.endswith("_live")

    for name, kv, rec_bytes in (
        ("qwen4moe2_attn_post_c", "bf16", 1024),
        ("qwen4moe2_attn_post_c_live", "bf16", 1024),
        ("qwen4moe2_attn_post_c_kv_fp8", "fp8", 528),
        ("qwen4moe2_attn_post_c_kv_fp8_live", "fp8", 528),
    ):
        rec = receipts[name]
        assert (rec["geometry"]["heads"], rec["geometry"]["kv_heads"], rec["geometry"]["record_bytes"]) == (8, 1, rec_bytes)
        assert rec["geometry"]["kv_format"] == kv
        ptrs = {p[0]: p for p in rec["abi"]["pointers"]}
        assert ptrs["proj"] == ["proj", "bfloat16", "[rows,5248]", "in"]
        assert ptrs["query"] == ["query", "bfloat16", "[rows,8,256]", "out"]
        assert ptrs["gate"] == ["gate", "bfloat16", "[rows,2048]", "out"]
        assert ptrs["index_q"] == ["index_q", "bfloat16", "[rows,4,128]", "out"]
        assert ("live_rows_ptr" in ptrs) == name.endswith("_live")

    for name, kv, rec_bytes, route in (
        ("qwen4moe2_sparse_gqa_m64", "bf16", 1024, "decode"),
        ("qwen4moe2_sparse_gqa_m64_live", "bf16", 1024, "decode"),
        ("qwen4moe2_sparse_gqa_m4096", "bf16", 1024, "prefill"),
        ("qwen4moe2_sparse_gqa_kv_fp8_m64", "fp8", 528, "decode"),
        ("qwen4moe2_sparse_gqa_kv_fp8_m64_live", "fp8", 528, "decode"),
        ("qwen4moe2_sparse_gqa_kv_fp8_m4096", "fp8", 528, "prefill"),
    ):
        rec = receipts[name]
        assert (rec["geometry"]["heads"], rec["geometry"]["kv_heads"], rec["geometry"]["record_bytes"]) == (8, 1, rec_bytes)
        assert rec["geometry"]["kv_format"] == kv
        assert rec["geometry"]["route"] == route
        assert rec["geometry"]["reduction"] == "direct"
        ptrs = {p[0]: p for p in rec["abi"]["pointers"]}
        assert ptrs["query"] == ["query", "bfloat16", "[rows,8,256]", "in"]
        assert ptrs["out"] == ["out", "bfloat16", "[rows,2048]", "out"]
        assert ("live_rows_ptr" in ptrs) == name.endswith("_live")

    for name in ("qwen4moe2_attn_o_m64", "qwen4moe2_attn_o_m64_live", "qwen4moe2_attn_o_m4096"):
        rec = receipts[name]
        assert (rec["geometry"]["hidden"], rec["geometry"]["width"]) == (2048, 2048)
        assert rec["geometry"]["output_dtype"] == "float32"
        ptrs = {p[0]: p for p in rec["abi"]["pointers"]}
        assert ptrs["w_o"] == ["w_o", "bfloat16", "[2048,2048]", "in"]
        assert ptrs["out"] == ["out", "float32", "[rows,2048]", "out"]
        assert ("live_rows_ptr" in ptrs) == name.endswith("_live")

    for name in ("qwen4moe2_shared", "qwen4moe2_shared_live"):
        rec = receipts[name]
        assert (rec["geometry"]["hidden"], rec["geometry"]["inter"], rec["geometry"]["rows"]) == (2048, 256, 513)
        assert rec["geometry"]["output_dtype"] == "float32"
        ptrs = {p[0]: p for p in rec["abi"]["pointers"]}
        assert ptrs["w_gate_up"] == ["w_gate_up", "bfloat16", "[513,2048]", "in"]
        assert ptrs["w_down"] == ["w_down", "bfloat16", "[2048,256]", "in"]
        assert ptrs["out"] == ["out", "float32", "[rows,2048]", "out"]
        assert ("live_rows_ptr" in ptrs) == name.endswith("_live")

    # Verify zero stack-frame / local-memory spills in every compiled SM120 cubin.
    from scripts.export_lfm3 import parse_resource_usage

    cuobjdump = shutil.which("cuobjdump")
    assert cuobjdump is not None, "cuobjdump required for SM120 spill audit"
    for name in ALL_EXPECTED_STEMS:
        obj = tmp_path / f"{name}.o"
        records = parse_resource_usage(obj, cuobjdump=cuobjdump)
        assert records, f"{name}: no cubin kernels parsed"
        for rec in records:
            assert rec.get("stack", 0) == 0, f"{name}: nonzero stack frame: {rec}"
            assert rec.get("local", 0) == 0, f"{name}: nonzero local memory spill: {rec}"


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def _assert_bitwise(got: torch.Tensor, want: torch.Tensor, label: str) -> None:
    assert got.dtype == want.dtype and got.shape == want.shape, f"{label}: {got.dtype}/{got.shape} vs {want.dtype}/{want.shape}"
    diff = int((_bits(got) != _bits(want)).sum())
    assert diff == 0, f"{label}: {diff} of {want.numel()} elements differ"


def _scratch(prog, rows: int) -> torch.Tensor:
    size = max(max(prog.scratch_bytes(rows).values(), default=256), 256) + 1024
    return torch.zeros(size, dtype=torch.uint8, device="cuda")


def _align(value: int) -> int:
    return (value + 1023) // 1024 * 1024


def _view_bf16(buf: torch.Tensor, offset: int, rows: int, width: int) -> torch.Tensor:
    return buf[offset:offset + rows * width * 2].view(BF16).view(rows, width)


def _blocks(sizes: tuple[int, ...], rank: int) -> torch.Tensor:
    out, at = [], 0
    for size in sizes:
        whole, size = size < 0, abs(size)
        out.append(torch.arange(at, at + size) if whole else torch.arange(at + rank * size // 2, at + (rank + 1) * size // 2))
        at += size
    return torch.cat(out).cuda()


def _rng(seed: int):
    gen = torch.Generator("cuda").manual_seed(seed)

    def make(*shape, std: float = 1.0, dtype: torch.dtype = BF16) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen, device="cuda") * std).to(dtype).contiguous()

    return gen, make


def _assert_fp32_sum_bound(
    label: str,
    whole: torch.Tensor,
    p0: torch.Tensor,
    p1: torch.Tensor,
    exact: torch.Tensor,
    magnitude: torch.Tensor,
) -> None:
    total = (p0.float() + p1.float()).to(BF16)
    assert torch.isfinite(total).all() and (total != 0).any(), f"{label}: nonfinite or zero"
    err = (total.double() - exact).abs()
    limit = U * exact.abs() * (1.0 + U) + 1e-5 * magnitude
    worst = float((err / limit.clamp_min(1e-30)).max())
    rms_got = float(err.square().mean().sqrt())
    rms_whole = float((whole.double() - exact).square().mean().sqrt().clamp_min(1e-30))
    ratio = rms_got / rms_whole
    cos = float(
        torch.nn.functional.cosine_similarity(
            total.double().reshape(1, -1), exact.reshape(1, -1)
        ).item()
    )
    assert worst <= 1.0, f"{label}: worst/limit={worst:.3f} > 1.0"
    assert ratio <= 1.1, f"{label}: rms ratio={ratio:.3f} > 1.1"
    assert cos > 0.99999, f"{label}: cosine={cos:.6f}"


def _torch_gdn_oracle(
    x: torch.Tensor,
    w_in: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    w_out: torch.Tensor,
    conv_state: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
    seq_first: torch.Tensor,
    *,
    key_heads: int,
    value_heads: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent Torch FP32/FP64 oracle for one Qwen4 MoE GDN layer."""
    rows = x.shape[0]
    k_w, v_w = key_heads * 128, value_heads * 128
    c_w = 2 * k_w + v_w
    ratio = value_heads // key_heads
    proj = (x.float() @ w_in.float().T).to(BF16)
    conv_st = conv_state.clone()
    st = state.clone().float()

    # Causal 4-tap conv + SiLU
    qkv = torch.empty((rows, c_w), dtype=BF16, device=x.device)
    for r in range(rows):
        first = int(seq_first[r].item())
        slot = int(slots[r].item())
        rel = r - first
        acc = torch.zeros(c_w, dtype=F32, device=x.device)
        for j in range(4):
            s = rel - (3 - j)
            if s >= 0:
                xv = proj[first + s, :c_w].float()
            elif slot >= 0:
                xv = conv_st[slot, 3 + s].float()
            else:
                xv = torch.zeros(c_w, dtype=F32, device=x.device)
            acc = acc + conv_w[:, j].float() * xv
        acc = acc.to(BF16).float()
        qkv[r] = torch.nn.functional.silu(acc).to(BF16)

    # Update conv state per sequence
    for r in range(rows):
        is_last = (r == rows - 1) or (int(seq_first[r + 1].item()) != int(seq_first[r].item()))
        slot = int(slots[r].item())
        if is_last and slot >= 0:
            first = int(seq_first[r].item())
            seq_rows = proj[first:r + 1, :c_w]
            comb = torch.cat([conv_st[slot], seq_rows], dim=0)
            conv_st[slot] = comb[-3:]

    # Token-sequential gated delta rule
    o = torch.empty((rows, v_w), dtype=BF16, device=x.device)
    scale = 128.0 ** -0.5
    for r in range(rows):
        slot = int(slots[r].item())
        cur = st[slot] if slot >= 0 else torch.zeros((value_heads, 128, 128), dtype=F32, device=x.device)
        q_raw = qkv[r, :k_w].view(key_heads, 128).float()
        k_raw = qkv[r, k_w:2 * k_w].view(key_heads, 128).float()
        v_raw = qkv[r, 2 * k_w:c_w].view(value_heads, 128).float()
        q_n = q_raw * torch.rsqrt((q_raw * q_raw).sum(-1, keepdim=True) + eps) * scale
        k_n = k_raw * torch.rsqrt((k_raw * k_raw).sum(-1, keepdim=True) + eps)
        b_raw = proj[r, c_w + v_w:c_w + v_w + value_heads].float()
        a_raw = proj[r, c_w + v_w + value_heads:c_w + v_w + 2 * value_heads].float()
        decay = torch.exp(-torch.exp(a_log.float()) * torch.nn.functional.softplus(a_raw + dt_bias.float()))
        beta = torch.sigmoid(b_raw).to(BF16).float()
        q_h = q_n.repeat_interleave(ratio, dim=0)
        k_h = k_n.repeat_interleave(ratio, dim=0)
        cur = cur * decay[:, None, None]
        mem = torch.einsum("hvk,hk->hv", cur, k_h)
        delta = (v_raw - mem) * beta[:, None]
        cur = cur + delta[:, :, None] * k_h[:, None, :]
        o[r] = torch.einsum("hvk,hk->hv", cur, q_h).reshape(v_w).to(BF16)
        if slot >= 0:
            st[slot] = cur

    # Gated RMSNorm (sigmoid) + out_proj
    o_h = o.view(rows, value_heads, 128).float()
    z_h = proj[:, c_w:c_w + v_w].view(rows, value_heads, 128).float()
    normed = (o_h * torch.rsqrt((o_h * o_h).mean(-1, keepdim=True) + eps)).to(BF16).float()
    scaled = (normed * norm_w.float()).to(BF16).float()
    y = (scaled * torch.sigmoid(z_h)).to(BF16).reshape(rows, v_w)
    out = (y.double() @ w_out.double().T).to(BF16)
    return out, conv_st, st


# ---------------------------------------------------------------------------
# GPU Test 1: Split-rank equivalence + independent Torch oracle (GDN)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows,seqs", [(1, 1), (8, 2), (16, 4), (64, 16), (128, 1)])
def test_qwen4moe2_split_rank_oracle_gdn_gpu(rows: int, seqs: int):
    require_b12x()
    from b12x.integration.cuteafd._common import QWEN4_MOE, QWEN4_MOE_TP2
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    g, h = QWEN4_MOE, QWEN4_MOE_TP2
    cap = 64 if rows <= 64 else 4096
    p_whole = compile_qwen4moe_core(f"qwen4moe_gdn_m{cap}")
    p_half = compile_qwen4moe_core(f"qwen4moe2_gdn_m{cap}")

    _, r = _rng(15950 + rows * 17 + seqs)
    k, v, n = g.gdn_key_width, g.gdn_value_width, g.gdn_value_heads
    x = r(rows, g.hidden, std=0.5)
    w_in = r(g.gdn_in_width, g.hidden, std=g.hidden ** -0.5)
    w_out = r(g.hidden, v, std=v ** -0.5)
    conv_w = r(g.gdn_conv_width, 4, std=0.5, dtype=F32)
    a_log = r(n, std=0.5, dtype=F32)
    dt_bias = r(n, std=0.5, dtype=F32)
    norm_w = (1.0 + r(128, std=0.1, dtype=F32)).to(BF16)
    each = rows // seqs
    slots = torch.arange(seqs, device="cuda", dtype=torch.int32).repeat_interleave(each)
    seq_first = slots * each
    conv0 = r(seqs, 3, g.gdn_conv_width, std=0.5)
    state0 = r(seqs, n, 128, 128, std=0.05, dtype=F32)

    # Independent Torch oracle (decode/small rows)
    torch_out, torch_conv, torch_state = _torch_gdn_oracle(
        x, w_in, conv_w, a_log, dt_bias, norm_w, w_out, conv0, state0, slots, seq_first,
        key_heads=g.gdn_key_heads, value_heads=g.gdn_value_heads, eps=g.norm_eps,
    )

    # Whole qwen4moe
    w_conv, w_state = conv0.clone(), state0.clone()
    w_out_buf = torch.empty(rows, g.hidden, dtype=BF16, device="cuda")
    w_scratch = _scratch(p_whole, rows)
    w_replay = torch.zeros(max(int(p_whole.geometry.get("replay_bytes") or 0) // 4, 4), dtype=F32, device="cuda")
    spec = cap <= 64
    p_whole.launch(
        x, w_in, conv_w, a_log, dt_bias, norm_w, w_out, w_conv, w_state, slots, seq_first,
        w_out_buf, *([w_replay] if spec else []), w_scratch,
        scalars=[rows] + ([0] if spec else []),
    )

    # Half rank 0 and rank 1 (qwen4moe2)
    half_outs = []
    for rank in (0, 1):
        rows_in = _blocks((k, k, v, v, n, n), rank)
        chan = _blocks((k, k, v), rank)
        heads = _blocks((n,), rank)
        val = _blocks((v,), rank)
        h_conv = conv0[:, :, chan].contiguous()
        h_state = state0[:, heads].contiguous()
        h_out = torch.empty(rows, g.hidden, dtype=F32, device="cuda")
        h_scratch = _scratch(p_half, rows)
        h_replay = torch.zeros(max(int(p_half.geometry.get("replay_bytes") or 0) // 4, 4), dtype=F32, device="cuda")
        p_half.launch(
            x, w_in[rows_in].contiguous(), conv_w[chan].contiguous(), a_log[heads].contiguous(),
            dt_bias[heads].contiguous(), norm_w, w_out[:, val].contiguous(), h_conv, h_state,
            slots, seq_first, h_out, *([h_replay] if spec else []), h_scratch,
            scalars=[rows] + ([0] if spec else []),
        )
        torch.cuda.synchronize()
        # Verify bitwise equality of in-projection, gated norm, conv state, recurrent state.
        w_proj = _view_bf16(w_scratch, 0, rows, g.gdn_in_width)
        h_proj = _view_bf16(h_scratch, 0, rows, h.gdn_in_width)
        _assert_bitwise(h_proj, w_proj[:, rows_in], f"gdn rows={rows} rank={rank} in_proj")
        w_y_off = _align(rows * g.gdn_in_width * 2) + _align(rows * g.gdn_conv_width * 2) + _align(rows * g.gdn_value_width * 2)
        h_y_off = _align(rows * h.gdn_in_width * 2) + _align(rows * h.gdn_conv_width * 2) + _align(rows * h.gdn_value_width * 2)
        _assert_bitwise(_view_bf16(h_scratch, h_y_off, rows, h.gdn_value_width),
                        _view_bf16(w_scratch, w_y_off, rows, g.gdn_value_width)[:, val],
                        f"gdn rows={rows} rank={rank} gated_norm")
        _assert_bitwise(h_conv, w_conv[:, :, chan], f"gdn rows={rows} rank={rank} conv_state")
        _assert_bitwise(h_state, w_state[:, heads], f"gdn rows={rows} rank={rank} recurrent_state")
        half_outs.append(h_out)

    w_y_off = _align(rows * g.gdn_in_width * 2) + _align(rows * g.gdn_conv_width * 2) + _align(rows * g.gdn_value_width * 2)
    y_whole = _view_bf16(w_scratch, w_y_off, rows, g.gdn_value_width)
    exact = y_whole.double() @ w_out.double().T
    mag = y_whole.double().abs() @ w_out.double().abs().T
    _assert_fp32_sum_bound(f"gdn rows={rows}", w_out_buf, half_outs[0], half_outs[1], exact, mag)

    # Also check end-to-end vs independent Torch oracle.
    summed = (half_outs[0] + half_outs[1]).to(BF16)
    cos = float(torch.nn.functional.cosine_similarity(summed.float().reshape(1, -1), torch_out.float().reshape(1, -1)).item())
    assert cos > 0.9999, f"gdn rows={rows} vs torch oracle cosine={cos:.6f}"
    state_cos = float(torch.nn.functional.cosine_similarity(w_state.reshape(1, -1), torch_state.reshape(1, -1)).item())
    assert state_cos > 0.9999, f"gdn rows={rows} state vs torch oracle cosine={state_cos:.6f}"
    conv_cos = float(torch.nn.functional.cosine_similarity(w_conv.float().reshape(1, -1), torch_conv.float().reshape(1, -1)).item())
    assert conv_cos > 0.99999, f"gdn rows={rows} conv_state vs torch oracle cosine={conv_cos:.6f}"


def test_qwen4moe2_gdn_spec_verify_and_commit_gpu():
    """``qwen4moe2_gdn_m64`` with ``spec=1`` + ``qwen4moe2_gdn_commit`` matches plain 1-row steps bit-for-bit."""
    require_b12x()
    from b12x.integration.cuteafd._common import QWEN4_MOE_TP2 as h
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    p_gdn = compile_qwen4moe_core("qwen4moe2_gdn_m64")
    p_commit = compile_qwen4moe_core("qwen4moe2_gdn_commit")
    rows, seqs, each = 64, 16, 4
    _, r = _rng(15951)
    x = r(rows, h.hidden, std=0.5)
    w_in = r(h.gdn_in_width, h.hidden, std=h.hidden ** -0.5)
    w_out = r(h.hidden, h.gdn_value_width, std=h.gdn_value_width ** -0.5)
    conv_w = r(h.gdn_conv_width, 4, std=0.5, dtype=F32)
    a_log = r(h.gdn_value_heads, std=0.5, dtype=F32)
    dt_bias = r(h.gdn_value_heads, std=0.5, dtype=F32)
    norm_w = (1.0 + r(128, std=0.1, dtype=F32)).to(BF16)
    conv0 = r(seqs, 3, h.gdn_conv_width, std=0.5)
    state0 = r(seqs, h.gdn_value_heads, 128, 128, std=0.05, dtype=F32)
    slots = torch.arange(seqs, device="cuda", dtype=torch.int32).repeat_interleave(each)
    seq_first = slots * each
    scratch = _scratch(p_gdn, rows)
    replay = torch.zeros(int(p_gdn.geometry["replay_bytes"]) // 4, dtype=F32, device="cuda")

    # Plain 1-row reference for every row and prefix state
    plain_conv, plain_state = conv0.clone(), state0.clone()
    plain_outs = []
    for i in range(rows):
        out_i = torch.empty(1, h.hidden, dtype=F32, device="cuda")
        p_gdn.launch(
            x[i:i + 1].contiguous(), w_in, conv_w, a_log, dt_bias, norm_w, w_out,
            plain_conv, plain_state, slots[i:i + 1].contiguous(),
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            out_i, replay, scratch, scalars=[1, 0],
        )
        plain_outs.append(out_i)
    plain_cat = torch.cat(plain_outs, dim=0)

    for n_seqs in (1, 5, seqs):
        kept = [(s % each) + 1 for s in range(n_seqs)]
        skipped = n_seqs - 1 if n_seqs > 1 else -1
        conv, state = conv0.clone(), state0.clone()
        out_spec = torch.empty(n_seqs * each, h.hidden, dtype=F32, device="cuda")
        p_gdn.launch(
            x[:n_seqs * each].contiguous(), w_in, conv_w, a_log, dt_bias, norm_w, w_out,
            conv, state, slots[:n_seqs * each].contiguous(), seq_first[:n_seqs * each].contiguous(),
            out_spec, replay, scratch, scalars=[n_seqs * each, 1],
        )
        torch.cuda.synchronize()
        _assert_bitwise(out_spec, plain_cat[:n_seqs * each], f"gdn_commit n_seqs={n_seqs} spec_out")
        _assert_bitwise(conv, conv0, f"gdn_commit n_seqs={n_seqs} conv untouched")
        _assert_bitwise(state, state0, f"gdn_commit n_seqs={n_seqs} state untouched")

        tables = torch.tensor(
            [[-1 if s == skipped else s for s in range(n_seqs)], [s * each for s in range(n_seqs)], kept],
            dtype=torch.int32,
            device="cuda",
        )
        p_commit.launch(state, conv, replay, tables, scalars=[n_seqs, 1, seqs])
        torch.cuda.synchronize()

        ref_conv, ref_state = conv0.clone(), state0.clone()
        for s in range(n_seqs):
            if s == skipped:
                continue
            for j in range(kept[s]):
                idx = s * each + j
                p_gdn.launch(
                    x[idx:idx + 1].contiguous(), w_in, conv_w, a_log, dt_bias, norm_w, w_out,
                    ref_conv, ref_state, slots[idx:idx + 1].contiguous(),
                    torch.zeros(1, dtype=torch.int32, device="cuda"),
                    torch.empty(1, h.hidden, dtype=F32, device="cuda"),
                    torch.zeros_like(replay), scratch, scalars=[1, 0],
                )
        torch.cuda.synchronize()
        _assert_bitwise(conv, ref_conv, f"gdn_commit n_seqs={n_seqs} committed conv")
        _assert_bitwise(state, ref_state, f"gdn_commit n_seqs={n_seqs} committed state")


# ---------------------------------------------------------------------------
# GPU Test 2: Split-rank equivalence + independent Torch oracle (Attention)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@pytest.mark.parametrize("rows", [1, 16, 64, 128])
def test_qwen4moe2_split_rank_oracle_attention_gpu(kv_format: str, rows: int):
    require_b12x()
    from b12x.integration.cuteafd._common import QWEN4_MOE, QWEN4_MOE_TP2
    from b12x.integration.cuteafd.qwen4_index_tail import index_tail_bytes
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    g, h = QWEN4_MOE, QWEN4_MOE_TP2
    cap = 64 if rows <= 64 else 4096
    tag = "" if kv_format == "bf16" else "_kv_fp8"
    d = g.head_dim

    progs = {}
    for fam in ("qwen4moe", "qwen4moe2"):
        progs[fam] = {
            "in": compile_qwen4moe_core(f"{fam}_attn_projection_m{cap}"),
            "in_pre": compile_qwen4moe_core(f"{fam}_attn_projection_m4096"),
            "post": compile_qwen4moe_core(f"{fam}_attn_post_c{tag}"),
            "gqa": compile_qwen4moe_core(f"{fam}_sparse_gqa{tag}_m{cap}"),
            "o": compile_qwen4moe_core(f"{fam}_attn_o_m{cap}"),
        }
    p_expand = compile_qwen4moe_core("qwen4moe_index_expand")

    gen, r = _rng(15952 + rows * 31 + (1 if kv_format == "fp8" else 0))
    decode = rows <= 64
    history = 128 if decode else 256
    seqs = min(rows, 16) if decode else 1
    each = rows // seqs
    pages = -(-(history + each) // 64)

    x = r(rows, g.hidden, std=0.5)
    w_in = r(g.attn_in_width, g.hidden, std=g.hidden ** -0.5)
    w_o = r(g.hidden, g.heads * d, std=(g.heads * d) ** -0.5)
    norms = [r(w, std=0.1) for w in (d, d, 128, 128)]

    order = torch.randperm(seqs * pages, generator=gen, device="cuda").view(seqs, pages)
    positions = history + (torch.arange(rows, device="cuda") % each)
    seq_of = torch.arange(rows, device="cuda") // each
    table = (order[seq_of] if decode else order).to(torch.int32).contiguous()
    slot_fn = lambda s, p: order[s, p // 64] * 64 + (p % 64)  # noqa: E731
    pool_fn = lambda s, p: torch.where(p % 4 == 3, s * pages * 16 + p // 4, torch.full_like(p, -1))  # noqa: E731
    kv_slots = slot_fn(seq_of, positions)
    pool_slots = pool_fn(seq_of, positions)
    state_slots = seq_of.to(torch.int32).contiguous()
    seq_first = (seq_of * each).to(torch.int32).contiguous()
    rope = positions.to(torch.int32)[:, None].repeat(1, 3).contiguous()
    block_rope = (positions - positions % 4).to(torch.int32)[:, None].repeat(1, 3).contiguous()

    chosen = torch.full((rows, g.index_blocks), -1, dtype=torch.int32, device="cuda")
    indices = torch.empty(rows, g.sparse_topk, dtype=torch.int32, device="cuda")
    p_expand.launch(positions, chosen, indices, torch.empty(rows, dtype=torch.int32, device="cuda"), scalars=[rows])

    hist_seq = torch.arange(seqs, device="cuda").repeat_interleave(history)
    hist_pos = torch.arange(history, device="cuda").repeat(seqs)
    hist_x = r(seqs * history, g.hidden, std=0.5)
    hist_kv = slot_fn(hist_seq, hist_pos)
    hist_pool = pool_fn(hist_seq, hist_pos)
    hist_state = hist_seq.to(torch.int32).contiguous()
    hist_first = (hist_seq * history).to(torch.int32).contiguous()
    hist_rope = hist_pos.to(torch.int32)[:, None].repeat(1, 3).contiguous()
    hist_brope = (hist_pos - hist_pos % 4).to(torch.int32)[:, None].repeat(1, 3).contiguous()

    tail_bytes = index_tail_bytes(g)
    arms = {}
    slices = []
    for arm in ("whole", "half0", "half1"):
        fam = "qwen4moe" if arm == "whole" else "qwen4moe2"
        q = g if arm == "whole" else h
        wi, wo = w_in, w_o
        if arm != "whole":
            rank = int(arm[-1])
            rows_in = _blocks((2 * g.heads * d, g.kv_heads * d, g.kv_heads * d, -(g.index_heads + 1) * 128), rank)
            val = _blocks((g.heads * d,), rank)
            slices.append((rows_in, val))
            wi, wo = w_in[rows_in].contiguous(), w_o[:, val].contiguous()
        st = {
            "g": q,
            "w_in": wi,
            "w_o": wo,
            "kv": torch.zeros(seqs * pages, q.kv_page_stride_bytes(kv_format), dtype=torch.uint8, device="cuda"),
            "tails": torch.zeros(seqs, tail_bytes, dtype=torch.uint8, device="cuda"),
            "replay": torch.zeros(max(rows, history * seqs), 128, dtype=BF16, device="cuda"),
            "index": torch.zeros(seqs * pages * 16 + 16, 128, dtype=BF16, device="cuda"),
            "query": torch.empty(rows, q.heads, d, dtype=BF16, device="cuda"),
            "gate": torch.empty(rows, q.heads * d, dtype=BF16, device="cuda"),
            "index_q": torch.empty(rows, q.index_heads, 128, dtype=BF16, device="cuda"),
            "attn": torch.empty(rows, q.heads * d, dtype=BF16, device="cuda"),
            "out": torch.empty(rows, g.hidden, dtype=BF16 if arm == "whole" else F32, device="cuda"),
            "s_in": _scratch(progs[fam]["in"], rows),
            "s_gqa": _scratch(progs[fam]["gqa"], rows),
            "s_o": _scratch(progs[fam]["o"], rows),
        }
        # Populate history
        hist_n = seqs * history
        h_s_in = _scratch(progs[fam]["in_pre"], hist_n)
        progs[fam]["in_pre"].launch(hist_x, wi, h_s_in, scalars=[hist_n])
        progs[fam]["post"].launch(
            h_s_in, *norms, hist_rope, hist_brope, hist_pos, hist_kv, hist_pool, hist_state, hist_first,
            st["kv"], st["tails"], st["replay"], st["index"],
            torch.empty(hist_n, q.heads, d, dtype=BF16, device="cuda"),
            torch.empty(hist_n, q.heads * d, dtype=BF16, device="cuda"),
            torch.empty(hist_n, q.index_heads, 128, dtype=BF16, device="cuda"),
            scalars=[hist_n, 0],
        )
        # Current step
        progs[fam]["in"].launch(x, wi, st["s_in"], scalars=[rows])
        progs[fam]["post"].launch(
            st["s_in"], *norms, rope, block_rope, positions, kv_slots, pool_slots, state_slots, seq_first,
            st["kv"], st["tails"], st["replay"], st["index"], st["query"], st["gate"], st["index_q"],
            scalars=[rows, 0],
        )
        stride = pages if decode else 0
        progs[fam]["gqa"].launch(
            st["query"], st["kv"], positions, table, indices, st["attn"], st["s_gqa"],
            scalars=[rows, pages, stride, 1],
        )
        progs[fam]["o"].launch(st["attn"], st["gate"], wo, st["out"], st["s_o"], scalars=[rows])
        arms[arm] = st
    torch.cuda.synchronize()

    w = arms["whole"]
    w_proj = _view_bf16(w["s_in"], 0, rows, g.attn_in_width)
    w_gated = _view_bf16(w["s_o"], 0, rows, g.heads * d)
    for rank, (rows_in, val) in enumerate(slices):
        s = arms[f"half{rank}"]
        _assert_bitwise(_view_bf16(s["s_in"], 0, rows, h.attn_in_width), w_proj[:, rows_in],
                        f"attn({kv_format}) rows={rows} rank={rank} in_proj")
        h_slice = slice(rank * h.heads, (rank + 1) * h.heads)
        _assert_bitwise(s["query"], w["query"][:, h_slice], f"attn({kv_format}) rows={rows} rank={rank} query")
        _assert_bitwise(s["gate"], w["gate"][:, val], f"attn({kv_format}) rows={rows} rank={rank} gate")
        _assert_bitwise(s["index_q"], w["index_q"], f"attn({kv_format}) rows={rows} rank={rank} index_q")
        _assert_bitwise(s["index"], w["index"], f"attn({kv_format}) rows={rows} rank={rank} index_cache")
        _assert_bitwise(s["tails"], w["tails"], f"attn({kv_format}) rows={rows} rank={rank} tails")
        _assert_bitwise(s["attn"], w["attn"][:, val], f"attn({kv_format}) rows={rows} rank={rank} sparse_gqa")
        _assert_bitwise(_view_bf16(s["s_o"], 0, rows, h.heads * d), w_gated[:, val],
                        f"attn({kv_format}) rows={rows} rank={rank} gated")
        # KV record check (including zeroed FP8 pad bytes)
        w_rec = w["kv"].view(-1, g.kv_record_bytes(kv_format))
        h_rec = s["kv"].view(-1, h.kv_record_bytes(kv_format))
        if kv_format == "fp8":
            take = torch.cat([
                torch.arange(rank * d, (rank + 1) * d),
                torch.arange(g.kv_heads * d + rank * d, g.kv_heads * d + (rank + 1) * d),
                torch.arange(2 * g.kv_heads * d + rank * 4, 2 * g.kv_heads * d + (rank + 1) * 4),
                torch.arange(2 * g.kv_heads * d + (g.kv_heads + rank) * 4, 2 * g.kv_heads * d + (g.kv_heads + rank + 1) * 4),
            ]).cuda()
            _assert_bitwise(h_rec[:, :len(take)], w_rec[:, take], f"attn(fp8) rows={rows} rank={rank} kv_records")
            assert (h_rec[:, len(take):] == 0).all(), "FP8 single-head KV record pad bytes must be zero"
        else:
            b = d * 2
            take = torch.cat([
                torch.arange(rank * b, (rank + 1) * b),
                torch.arange(g.kv_heads * b + rank * b, g.kv_heads * b + (rank + 1) * b),
            ]).cuda()
            _assert_bitwise(h_rec, w_rec[:, take], f"attn(bf16) rows={rows} rank={rank} kv_records")

    exact = w_gated.double() @ w_o.double().T
    mag = w_gated.double().abs() @ w_o.double().abs().T
    _assert_fp32_sum_bound(f"attn_o({kv_format}) rows={rows}", w["out"], arms["half0"]["out"], arms["half1"]["out"], exact, mag)

    # Independent Torch FP64 GQA oracle on rank 0 for row 0
    s0 = arms["half0"]
    kv_flat = s0["kv"].view(-1, h.kv_record_bytes(kv_format))
    sel0 = indices[0]
    sel0 = sel0[(sel0 >= 0) & (sel0 <= positions[0])]
    p0 = table[0, sel0 // 64].long() * 64 + (sel0 % 64).long()
    recs = kv_flat[p0]
    if kv_format == "bf16":
        k_ref = recs[:, :d * 2].contiguous().view(BF16).float()
        v_ref = recs[:, d * 2:].contiguous().view(BF16).float()
    else:
        k_s = recs[:, 2 * d:2 * d + 4].contiguous().view(F32)
        v_s = recs[:, 2 * d + 4:2 * d + 8].contiguous().view(F32)
        k_ref = recs[:, :d].contiguous().view(torch.float8_e4m3fn).float() * k_s
        v_ref = recs[:, d:2 * d].contiguous().view(torch.float8_e4m3fn).float() * v_s
    q0 = s0["query"][0].double()
    scores = (q0 @ k_ref.double().T) * (d ** -0.5)
    probs = torch.softmax(scores, dim=-1)
    ref_attn0 = (probs @ v_ref.double()).reshape(-1)
    got_attn0 = s0["attn"][0].double()
    cos_gqa = float(torch.nn.functional.cosine_similarity(got_attn0.unsqueeze(0), ref_attn0.unsqueeze(0)).item())
    max_abs = float((got_attn0 - ref_attn0).abs().max().item())
    assert cos_gqa > 0.9999, f"sparse_gqa({kv_format}) vs torch oracle cosine={cos_gqa:.6f}"
    assert max_abs < 0.05, f"sparse_gqa({kv_format}) vs torch oracle max_abs={max_abs:.4f}"


# ---------------------------------------------------------------------------
# GPU Test 3: Split-rank equivalence + independent Torch oracle (Shared)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [1, 16, 64, 128])
def test_qwen4moe2_split_rank_oracle_shared_gpu(rows: int):
    require_b12x()
    from b12x.integration.cuteafd._common import QWEN4_MOE, QWEN4_MOE_TP2
    from b12x.integration.cuteafd.qwen4 import _shared_rows
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    g, h = QWEN4_MOE, QWEN4_MOE_TP2
    p_whole = compile_qwen4moe_core("qwen4moe_shared")
    p_half = compile_qwen4moe_core("qwen4moe2_shared")

    _, r = _rng(15953 + rows * 19)
    i = g.shared_inter
    x = r(rows, g.hidden, std=0.5)
    w_gu = r(_shared_rows(g), g.hidden, std=g.hidden ** -0.5)
    w_down = r(g.hidden, i, std=i ** -0.5)

    out_whole = torch.empty(rows, g.hidden, dtype=BF16, device="cuda")
    p_whole.launch(x, w_gu, w_down, out_whole, _scratch(p_whole, rows), scalars=[rows])

    half_outs, half_hids, half_logits = [], [], []
    half_rows = _shared_rows(h)
    for rank in (0, 1):
        take = _blocks((i, i, -1), rank)
        w_gu_h = w_gu[take].contiguous()
        w_down_h = w_down[:, _blocks((i,), rank)].contiguous()
        out_h = torch.empty(rows, g.hidden, dtype=F32, device="cuda")
        sc_h = _scratch(p_half, rows)
        p_half.launch(x, w_gu_h, w_down_h, out_h, sc_h, scalars=[rows])
        half_outs.append(out_h)
        half_logits.append(_view_bf16(sc_h, 0, rows, half_rows)[:, 2 * h.shared_inter:2 * h.shared_inter + 1].clone())
        half_hids.append(_view_bf16(sc_h, _align(rows * half_rows * 2), rows, h.shared_inter).clone())
    torch.cuda.synchronize()

    # Both ranks compute the exact same shared-gate logit bit-for-bit.
    _assert_bitwise(half_logits[0], half_logits[1], f"shared rows={rows} gate logit rank0 vs rank1")
    hid_cat = torch.cat(half_hids, dim=1)

    # Exact FP64 oracle for the gated down projection from the half kernels' SwiGLU outputs.
    sig_kern = torch.sigmoid(half_logits[0].float()).to(BF16).double()
    exact_down = sig_kern * (hid_cat.double() @ w_down.double().T)
    mag_down = sig_kern * (hid_cat.double().abs() @ w_down.double().abs().T)
    _assert_fp32_sum_bound(f"shared rows={rows} down", out_whole, half_outs[0], half_outs[1], exact_down, mag_down)

    # Independent end-to-end Torch FP64/BF16 oracle (including gate_up + SwiGLU).
    gu_ref = (x.double() @ w_gu.double().T).to(BF16)
    gate_ref = gu_ref[:, :i].float()
    up_ref = gu_ref[:, i:2 * i].float()
    g_logit = gu_ref[:, 2 * i:2 * i + 1].float()
    hid_ref = (torch.nn.functional.silu(gate_ref).to(BF16).float() * up_ref).to(BF16)
    sig_g = torch.sigmoid(g_logit).to(BF16).double()
    exact_e2e = sig_g * (hid_ref.double() @ w_down.double().T)
    summed = (half_outs[0] + half_outs[1]).to(BF16)
    cos_hid = float(torch.nn.functional.cosine_similarity(hid_cat.float().reshape(1, -1), hid_ref.float().reshape(1, -1)).item())
    cos_e2e = float(torch.nn.functional.cosine_similarity(summed.double().reshape(1, -1), exact_e2e.reshape(1, -1)).item())
    rms_sum = float((summed.double() - exact_e2e).square().mean().sqrt())
    rms_whole = float((out_whole.double() - exact_e2e).square().mean().sqrt().clamp_min(1e-30))
    assert cos_hid > 0.99999, f"shared rows={rows} swiglu vs torch oracle cosine={cos_hid:.6f}"
    assert cos_e2e > 0.99999, f"shared rows={rows} e2e vs torch oracle cosine={cos_e2e:.6f}"
    assert rms_sum / rms_whole <= 1.1, f"shared rows={rows} e2e rms ratio={rms_sum / rms_whole:.3f} > 1.1"


# ---------------------------------------------------------------------------
# GPU Test 4: Big-PID 64-bit addressing past 2^31 bytes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
def test_qwen4moe2_big_pid_64bit_addressing_gpu(kv_format: str):
    """Park live KV pages strictly past ``2^31 / page_stride_bytes`` and verify bitwise identity."""
    require_b12x()
    from b12x.integration.cuteafd._common import QWEN4_MOE_TP2 as h
    from b12x.integration.cuteafd.qwen4_index_tail import index_tail_bytes
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    tag = "" if kv_format == "bf16" else "_kv_fp8"
    p_post = compile_qwen4moe_core(f"qwen4moe2_attn_post_c{tag}")
    p_post_live = compile_qwen4moe_core(f"qwen4moe2_attn_post_c{tag}_live")
    p_gqa64 = compile_qwen4moe_core(f"qwen4moe2_sparse_gqa{tag}_m64")
    p_gqa64_live = compile_qwen4moe_core(f"qwen4moe2_sparse_gqa{tag}_m64_live")
    p_gqa4096 = compile_qwen4moe_core(f"qwen4moe2_sparse_gqa{tag}_m4096")
    p_expand = compile_qwen4moe_core("qwen4moe_index_expand")

    page_stride = h.kv_page_stride_bytes(kv_format)
    big_pid = (1 << 31) // page_stride + 512
    assert big_pid * page_stride > (1 << 31), "big_pid must cross the signed 32-bit byte offset line"

    num_tokens = 132  # spans 3 pages (64 + 64 + 4)
    q_rows = 4
    _, r = _rng(15954 + (1 if kv_format == "fp8" else 0))
    proj = r(num_tokens, h.attn_in_width, std=0.5)
    norms = [r(w, std=0.1) for w in (h.head_dim, h.head_dim, 128, 128)]
    positions = torch.arange(num_tokens, dtype=torch.int64, device="cuda")
    rope = positions.to(torch.int32)[:, None].repeat(1, 3).contiguous()
    block_rope = (positions - positions % 4).to(torch.int32)[:, None].repeat(1, 3).contiguous()
    pool_slots = torch.where(positions % 4 == 3, positions // 4, torch.full_like(positions, -1))
    state_slots = torch.zeros(num_tokens, dtype=torch.int32, device="cuda")
    seq_first = torch.zeros(num_tokens, dtype=torch.int32, device="cuda")

    q_pos = positions[-q_rows:].contiguous()
    chosen = torch.full((q_rows, h.index_blocks), -1, dtype=torch.int32, device="cuda")
    indices = torch.empty(q_rows, h.sparse_topk, dtype=torch.int32, device="cuda")
    p_expand.launch(q_pos, chosen, indices, torch.empty(q_rows, dtype=torch.int32, device="cuda"), scalars=[q_rows])

    # Low-PID reference (pages 0, 1, 2)
    low_pages = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    low_kv = torch.zeros((4, page_stride), dtype=torch.uint8, device="cuda")
    low_slots = low_pages[positions // 64].to(torch.int64) * 64 + (positions % 64)
    low_q = torch.empty(num_tokens, h.heads, h.head_dim, dtype=BF16, device="cuda")
    p_post.launch(
        proj, *norms, rope, block_rope, positions, low_slots, pool_slots, state_slots, seq_first,
        low_kv, torch.zeros(1, index_tail_bytes(h), dtype=torch.uint8, device="cuda"),
        torch.zeros(num_tokens, 128, dtype=BF16, device="cuda"),
        torch.zeros(64, 128, dtype=BF16, device="cuda"),
        low_q, torch.empty(num_tokens, h.heads * h.head_dim, dtype=BF16, device="cuda"),
        torch.empty(num_tokens, h.index_heads, 128, dtype=BF16, device="cuda"),
        scalars=[num_tokens, 0],
    )
    low_attn = torch.empty(q_rows, h.heads * h.head_dim, dtype=BF16, device="cuda")
    p_gqa64.launch(
        low_q[-q_rows:].contiguous(), low_kv, q_pos, low_pages.unsqueeze(0), indices, low_attn,
        _scratch(p_gqa64, q_rows), scalars=[q_rows, 3, 0, 1],
    )
    torch.cuda.synchronize()
    assert torch.isfinite(low_attn).all() and (low_attn != 0).any()

    # Big-PID pool (> 2 GiB, mostly uninitialized) with live pages at big_pid, big_pid+1, big_pid+2
    big_kv = torch.empty((big_pid + 4, page_stride), dtype=torch.uint8, device="cuda")
    big_pages = torch.tensor([big_pid, big_pid + 1, big_pid + 2], dtype=torch.int32, device="cuda")
    big_slots = big_pages[positions // 64].to(torch.int64) * 64 + (positions % 64)
    big_q = torch.empty(num_tokens, h.heads, h.head_dim, dtype=BF16, device="cuda")

    # Write prefix via exact post_c, final q_rows via post_c_live!
    pref = num_tokens - q_rows
    tails = torch.zeros(1, index_tail_bytes(h), dtype=torch.uint8, device="cuda")
    index_cache = torch.zeros(64, 128, dtype=BF16, device="cuda")
    replay = torch.zeros(num_tokens, 128, dtype=BF16, device="cuda")
    p_post.launch(
        proj[:pref].contiguous(), *norms, rope[:pref].contiguous(), block_rope[:pref].contiguous(),
        positions[:pref].contiguous(), big_slots[:pref].contiguous(), pool_slots[:pref].contiguous(),
        state_slots[:pref].contiguous(), seq_first[:pref].contiguous(),
        big_kv, tails, replay, index_cache, big_q[:pref].contiguous(),
        torch.empty(pref, h.heads * h.head_dim, dtype=BF16, device="cuda"),
        torch.empty(pref, h.index_heads, 128, dtype=BF16, device="cuda"),
        scalars=[pref, 0],
    )
    live_n = torch.tensor([q_rows], dtype=torch.int32, device="cuda")
    p_post_live.launch(
        proj[pref:].contiguous(), *norms, rope[pref:].contiguous(), block_rope[pref:].contiguous(),
        positions[pref:].contiguous(), big_slots[pref:].contiguous(), pool_slots[pref:].contiguous(),
        state_slots[pref:].contiguous(), torch.zeros(q_rows, dtype=torch.int32, device="cuda"),
        big_kv, tails, replay, index_cache, big_q[pref:].contiguous(),
        torch.empty(q_rows, h.heads * h.head_dim, dtype=BF16, device="cuda"),
        torch.empty(q_rows, h.index_heads, 128, dtype=BF16, device="cuda"),
        live_n, scalars=[q_rows, 0],
    )

    # Read via decode exact, decode live, and prefill exact
    for label, prog, live in (
        ("m64", p_gqa64, ()),
        ("m64_live", p_gqa64_live, (live_n,)),
        ("m4096", p_gqa4096, ()),
    ):
        out = torch.empty_like(low_attn)
        prog.launch(
            big_q[-q_rows:].contiguous(), big_kv, q_pos, big_pages.unsqueeze(0), indices, out,
            _scratch(prog, q_rows), *live, scalars=[q_rows, 3, 0, 1],
        )
        torch.cuda.synchronize()
        _assert_bitwise(out, low_attn, f"big_pid({kv_format}) {label}")
    del big_kv
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# GPU Test 5: CUDA graph capture/replay, frozen resolution, 0 replay allocs,
#             and exact bitwise M=1 vs M=2/8/16/64 invariance
# ---------------------------------------------------------------------------


def test_qwen4moe2_cuda_graph_live_rows_and_bitwise_invariance_gpu():
    """Capture every ``qwen4moe2_*_live`` chain at cap=64 and replay across ``M in {1, 2, 8, 16, 64}``."""
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd._common import QWEN4_MOE_TP2 as h
    from b12x.integration.cuteafd.qwen4 import _shared_rows
    from b12x.integration.cuteafd.qwen4_index_tail import index_tail_bytes
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    cap = 64
    live_widths = (1, 2, 8, 16, 64)

    # Precompile all 8 live twins and their exact counterparts BEFORE freezing!
    p_gdn = compile_qwen4moe_core("qwen4moe2_gdn_m64")
    p_gdn_live = compile_qwen4moe_core("qwen4moe2_gdn_m64_live")
    p_ain = compile_qwen4moe_core("qwen4moe2_attn_projection_m64")
    p_ain_live = compile_qwen4moe_core("qwen4moe2_attn_projection_m64_live")
    p_ao = compile_qwen4moe_core("qwen4moe2_attn_o_m64")
    p_ao_live = compile_qwen4moe_core("qwen4moe2_attn_o_m64_live")
    p_sh = compile_qwen4moe_core("qwen4moe2_shared")
    p_sh_live = compile_qwen4moe_core("qwen4moe2_shared_live")
    p_expand = compile_qwen4moe_core("qwen4moe_index_expand")
    p_attn_kv = {}
    for kv, tag in (("bf16", ""), ("fp8", "_kv_fp8")):
        p_attn_kv[kv] = (
            compile_qwen4moe_core(f"qwen4moe2_attn_post_c{tag}"),
            compile_qwen4moe_core(f"qwen4moe2_attn_post_c{tag}_live"),
            compile_qwen4moe_core(f"qwen4moe2_sparse_gqa{tag}_m64"),
            compile_qwen4moe_core(f"qwen4moe2_sparse_gqa{tag}_m64_live"),
        )

    gen, r = _rng(15955)
    live_ptr = torch.full((1,), cap, dtype=torch.int32, device="cuda")

    # ---- 1. GDN chain ----
    seqs, each = 16, 4
    gdn_x = r(cap, h.hidden, std=0.5)
    gdn_win = r(h.gdn_in_width, h.hidden, std=h.hidden ** -0.5)
    gdn_wout = r(h.hidden, h.gdn_value_width, std=h.gdn_value_width ** -0.5)
    gdn_cw = r(h.gdn_conv_width, 4, std=0.5, dtype=F32)
    gdn_alog = r(h.gdn_value_heads, std=0.5, dtype=F32)
    gdn_dt = r(h.gdn_value_heads, std=0.5, dtype=F32)
    gdn_nw = (1.0 + r(128, std=0.1, dtype=F32)).to(BF16)
    gdn_slots = torch.arange(seqs, device="cuda", dtype=torch.int32).repeat_interleave(each)
    gdn_first = gdn_slots * each
    gdn_conv0 = r(seqs, 3, h.gdn_conv_width, std=0.5)
    gdn_state0 = r(seqs, h.gdn_value_heads, 128, 128, std=0.05, dtype=F32)
    gdn_conv = gdn_conv0.clone()
    gdn_state = gdn_state0.clone()
    gdn_out = torch.empty(cap, h.hidden, dtype=F32, device="cuda")
    gdn_replay = torch.zeros(int(p_gdn.geometry["replay_bytes"]) // 4, dtype=F32, device="cuda")
    gdn_scratch = _scratch(p_gdn_live, cap)

    # Full 64-row eager reference
    gdn_ref_out = torch.empty_like(gdn_out)
    p_gdn.launch(
        gdn_x, gdn_win, gdn_cw, gdn_alog, gdn_dt, gdn_nw, gdn_wout,
        gdn_conv, gdn_state, gdn_slots, gdn_first, gdn_ref_out, gdn_replay, gdn_scratch, scalars=[cap, 0],
    )
    torch.cuda.synchronize()
    assert torch.isfinite(gdn_ref_out).all() and (gdn_ref_out != 0).any()

    # Warmup & capture GDN graph
    gdn_conv.copy_(gdn_conv0)
    gdn_state.copy_(gdn_state0)
    p_gdn_live.launch(
        gdn_x, gdn_win, gdn_cw, gdn_alog, gdn_dt, gdn_nw, gdn_wout,
        gdn_conv, gdn_state, gdn_slots, gdn_first, gdn_out, gdn_replay, gdn_scratch, live_ptr, scalars=[cap, 0],
    )
    torch.cuda.synchronize()
    gdn_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gdn_graph):
        p_gdn_live.launch(
            gdn_x, gdn_win, gdn_cw, gdn_alog, gdn_dt, gdn_nw, gdn_wout,
            gdn_conv, gdn_state, gdn_slots, gdn_first, gdn_out, gdn_replay, gdn_scratch, live_ptr, scalars=[cap, 0],
        )

    # ---- 2. Shared chain ----
    sh_x = r(cap, h.hidden, std=0.5)
    sh_wgu = r(_shared_rows(h), h.hidden, std=h.hidden ** -0.5)
    sh_wd = r(h.hidden, h.shared_inter, std=h.shared_inter ** -0.5)
    sh_out = torch.empty(cap, h.hidden, dtype=F32, device="cuda")
    sh_scratch = _scratch(p_sh_live, cap)
    sh_ref_out = torch.empty_like(sh_out)
    p_sh.launch(sh_x, sh_wgu, sh_wd, sh_ref_out, sh_scratch, scalars=[cap])
    torch.cuda.synchronize()
    assert torch.isfinite(sh_ref_out).all() and (sh_ref_out != 0).any()

    p_sh_live.launch(sh_x, sh_wgu, sh_wd, sh_out, sh_scratch, live_ptr, scalars=[cap])
    torch.cuda.synchronize()
    sh_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(sh_graph):
        p_sh_live.launch(sh_x, sh_wgu, sh_wd, sh_out, sh_scratch, live_ptr, scalars=[cap])

    # ---- 3. Attention chains (BF16 and FP8 KV) ----
    d = h.head_dim
    history = 128
    pages = -(-(history + each) // 64)
    order = torch.randperm(seqs * pages, generator=gen, device="cuda").view(seqs, pages)
    seq_of = torch.arange(cap, device="cuda") // each
    a_pos = history + (torch.arange(cap, device="cuda") % each)
    a_table = order[seq_of].to(torch.int32).contiguous()
    a_kv_slots = order[seq_of, a_pos // 64].to(torch.int64) * 64 + (a_pos % 64)
    a_pool_slots = torch.where(a_pos % 4 == 3, seq_of * pages * 16 + a_pos // 4, torch.full_like(a_pos, -1))
    a_state_slots = seq_of.to(torch.int32).contiguous()
    a_first = (seq_of * each).to(torch.int32).contiguous()
    a_rope = a_pos.to(torch.int32)[:, None].repeat(1, 3).contiguous()
    a_brope = (a_pos - a_pos % 4).to(torch.int32)[:, None].repeat(1, 3).contiguous()
    chosen = torch.full((cap, h.index_blocks), -1, dtype=torch.int32, device="cuda")
    a_indices = torch.empty(cap, h.sparse_topk, dtype=torch.int32, device="cuda")
    p_expand.launch(a_pos, chosen, a_indices, torch.empty(cap, dtype=torch.int32, device="cuda"), scalars=[cap])

    a_x = r(cap, h.hidden, std=0.5)
    a_win = r(h.attn_in_width, h.hidden, std=h.hidden ** -0.5)
    a_wo = r(h.hidden, h.heads * d, std=(h.heads * d) ** -0.5)
    a_norms = [r(w, std=0.1) for w in (d, d, 128, 128)]

    hist_seq = torch.arange(seqs, device="cuda").repeat_interleave(history)
    hist_pos = torch.arange(history, device="cuda").repeat(seqs)
    hist_kv = order[hist_seq, hist_pos // 64].to(torch.int64) * 64 + (hist_pos % 64)
    hist_pool = torch.where(hist_pos % 4 == 3, hist_seq * pages * 16 + hist_pos // 4, torch.full_like(hist_pos, -1))
    hist_proj = r(seqs * history, h.attn_in_width, std=0.5)
    hist_rope = hist_pos.to(torch.int32)[:, None].repeat(1, 3).contiguous()
    hist_brope = (hist_pos - hist_pos % 4).to(torch.int32)[:, None].repeat(1, 3).contiguous()

    attn_graphs = {}
    for kv in ("bf16", "fp8"):
        p_post, p_post_live, p_gqa, p_gqa_live = p_attn_kv[kv]
        kv0 = torch.zeros(seqs * pages, h.kv_page_stride_bytes(kv), dtype=torch.uint8, device="cuda")
        tails0 = torch.zeros(seqs, index_tail_bytes(h), dtype=torch.uint8, device="cuda")
        idx0 = torch.zeros(seqs * pages * 16 + 16, 128, dtype=BF16, device="cuda")
        rep = torch.zeros(max(cap, seqs * history), 128, dtype=BF16, device="cuda")
        p_post.launch(
            hist_proj, *a_norms, hist_rope, hist_brope, hist_pos, hist_kv, hist_pool,
            hist_seq.to(torch.int32).contiguous(), (hist_seq * history).to(torch.int32).contiguous(),
            kv0, tails0, rep, idx0,
            torch.empty(seqs * history, h.heads, d, dtype=BF16, device="cuda"),
            torch.empty(seqs * history, h.heads * d, dtype=BF16, device="cuda"),
            torch.empty(seqs * history, h.index_heads, 128, dtype=BF16, device="cuda"),
            scalars=[seqs * history, 0],
        )
        kv_buf, tails_buf, idx_buf = kv0.clone(), tails0.clone(), idx0.clone()
        q_buf = torch.empty(cap, h.heads, d, dtype=BF16, device="cuda")
        g_buf = torch.empty(cap, h.heads * d, dtype=BF16, device="cuda")
        iq_buf = torch.empty(cap, h.index_heads, 128, dtype=BF16, device="cuda")
        attn_buf = torch.empty(cap, h.heads * d, dtype=BF16, device="cuda")
        out_buf = torch.empty(cap, h.hidden, dtype=F32, device="cuda")
        s_in = _scratch(p_ain_live, cap)
        s_gqa = _scratch(p_gqa_live, cap)
        s_o = _scratch(p_ao_live, cap)

        # Full 64-row eager reference
        ref_out = torch.empty_like(out_buf)
        p_ain.launch(a_x, a_win, s_in, scalars=[cap])
        p_post.launch(
            s_in, *a_norms, a_rope, a_brope, a_pos, a_kv_slots, a_pool_slots, a_state_slots, a_first,
            kv_buf, tails_buf, rep, idx_buf, q_buf, g_buf, iq_buf, scalars=[cap, 0],
        )
        p_gqa.launch(q_buf, kv_buf, a_pos, a_table, a_indices, attn_buf, s_gqa, scalars=[cap, pages, pages, 1])
        p_ao.launch(attn_buf, g_buf, a_wo, ref_out, s_o, scalars=[cap])
        torch.cuda.synchronize()
        assert torch.isfinite(ref_out).all() and (ref_out != 0).any()

        # Warmup & capture live chain
        kv_buf.copy_(kv0)
        tails_buf.copy_(tails0)
        idx_buf.copy_(idx0)
        p_ain_live.launch(a_x, a_win, s_in, live_ptr, scalars=[cap])
        p_post_live.launch(
            s_in, *a_norms, a_rope, a_brope, a_pos, a_kv_slots, a_pool_slots, a_state_slots, a_first,
            kv_buf, tails_buf, rep, idx_buf, q_buf, g_buf, iq_buf, live_ptr, scalars=[cap, 0],
        )
        p_gqa_live.launch(q_buf, kv_buf, a_pos, a_table, a_indices, attn_buf, s_gqa, live_ptr, scalars=[cap, pages, pages, 1])
        p_ao_live.launch(attn_buf, g_buf, a_wo, out_buf, s_o, live_ptr, scalars=[cap])
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            p_ain_live.launch(a_x, a_win, s_in, live_ptr, scalars=[cap])
            p_post_live.launch(
                s_in, *a_norms, a_rope, a_brope, a_pos, a_kv_slots, a_pool_slots, a_state_slots, a_first,
                kv_buf, tails_buf, rep, idx_buf, q_buf, g_buf, iq_buf, live_ptr, scalars=[cap, 0],
            )
            p_gqa_live.launch(q_buf, kv_buf, a_pos, a_table, a_indices, attn_buf, s_gqa, live_ptr, scalars=[cap, pages, pages, 1])
            p_ao_live.launch(attn_buf, g_buf, a_wo, out_buf, s_o, live_ptr, scalars=[cap])
        attn_graphs[kv] = (
            gr, kv0, tails0, idx0, kv_buf, tails_buf, idx_buf, q_buf, g_buf, iq_buf, attn_buf, out_buf, ref_out,
            s_in, s_gqa, s_o, rep,  # keep captured scratch/replay buffers alive across replays!
        )

    # ---- Replay everything under frozen kernel resolution: 0 recompiles, 0 replay allocs, bitwise invariance ----
    torch.cuda.synchronize()
    with kernel_resolution_guard("qwen4moe2_graph_replay"):
        for m in live_widths:
            # GDN replay
            gdn_conv.copy_(gdn_conv0)
            gdn_state.copy_(gdn_state0)
            gdn_out.fill_(float("nan"))
            live_ptr.fill_(m)
            allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
            gdn_graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before, "GDN replay allocated"
            assert torch.isnan(gdn_out[m:]).all(), f"GDN live_rows={m} wrote past active rows"
            _assert_bitwise(gdn_out[:m], gdn_ref_out[:m], f"GDN graph live_rows={m} vs M=64 ref")

            # Shared replay
            sh_out.fill_(float("nan"))
            live_ptr.fill_(m)
            allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
            sh_graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before, "Shared replay allocated"
            assert torch.isnan(sh_out[m:]).all(), f"Shared live_rows={m} wrote past active rows"
            _assert_bitwise(sh_out[:m], sh_ref_out[:m], f"Shared graph live_rows={m} vs M=64 ref")

            # Attention BF16 & FP8 replay
            for kv in ("bf16", "fp8"):
                gr, kv0, tails0, idx0, kv_buf, tails_buf, idx_buf, q_buf, g_buf, iq_buf, attn_buf, out_buf, ref_out, *_ = attn_graphs[kv]
                kv_buf.copy_(kv0)
                tails_buf.copy_(tails0)
                idx_buf.copy_(idx0)
                for buf in (q_buf, g_buf, iq_buf, attn_buf, out_buf):
                    buf.fill_(float("nan"))
                live_ptr.fill_(m)
                allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
                gr.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before, f"Attn({kv}) replay allocated"
                for buf_name, buf in (("query", q_buf), ("gate", g_buf), ("index_q", iq_buf), ("attn", attn_buf), ("out", out_buf)):
                    assert torch.isnan(buf[m:].float()).all(), f"Attn({kv}) {buf_name} live_rows={m} wrote past active rows"
                _assert_bitwise(out_buf[:m], ref_out[:m], f"Attn({kv}) graph live_rows={m} vs M=64 ref")

        # Explicit M=1 vs M=16 eager-vs-graph bitwise cross-check (0 recompiles under guard)
        for m in (1, 16):
            e_conv, e_state = gdn_conv0.clone(), gdn_state0.clone()
            e_out = torch.empty(m, h.hidden, dtype=F32, device="cuda")
            p_gdn.launch(
                gdn_x[:m].contiguous(), gdn_win, gdn_cw, gdn_alog, gdn_dt, gdn_nw, gdn_wout,
                e_conv, e_state, gdn_slots[:m].contiguous(), gdn_first[:m].contiguous(),
                e_out, gdn_replay, gdn_scratch, scalars=[m, 0],
            )
            e_sh = torch.empty(m, h.hidden, dtype=F32, device="cuda")
            p_sh.launch(sh_x[:m].contiguous(), sh_wgu, sh_wd, e_sh, sh_scratch, scalars=[m])
            torch.cuda.synchronize()
            _assert_bitwise(e_out, gdn_ref_out[:m], f"GDN eager M={m} vs M=64")
            _assert_bitwise(e_sh, sh_ref_out[:m], f"Shared eager M={m} vs M=64")
            for kv in ("bf16", "fp8"):
                p_post, _, p_gqa, _ = p_attn_kv[kv]
                _, kv0, tails0, idx0, _, _, _, _, _, _, _, _, ref_out, s_in, s_gqa, s_o, rep = attn_graphs[kv]
                ekv, etails, eidx = kv0.clone(), tails0.clone(), idx0.clone()
                eq = torch.empty(m, h.heads, d, dtype=BF16, device="cuda")
                eg = torch.empty(m, h.heads * d, dtype=BF16, device="cuda")
                eiq = torch.empty(m, h.index_heads, 128, dtype=BF16, device="cuda")
                eattn = torch.empty(m, h.heads * d, dtype=BF16, device="cuda")
                eao = torch.empty(m, h.hidden, dtype=F32, device="cuda")
                p_ain.launch(a_x[:m].contiguous(), a_win, s_in, scalars=[m])
                p_post.launch(
                    s_in, *a_norms, a_rope[:m].contiguous(), a_brope[:m].contiguous(), a_pos[:m].contiguous(),
                    a_kv_slots[:m].contiguous(), a_pool_slots[:m].contiguous(), a_state_slots[:m].contiguous(),
                    a_first[:m].contiguous(), ekv, etails, rep, eidx, eq, eg, eiq, scalars=[m, 0],
                )
                p_gqa.launch(eq, ekv, a_pos[:m].contiguous(), a_table[:m].contiguous(), a_indices[:m].contiguous(),
                             eattn, s_gqa, scalars=[m, pages, pages, 1])
                p_ao.launch(eattn, eg, a_wo, eao, s_o, scalars=[m])
                torch.cuda.synchronize()
                _assert_bitwise(eao, ref_out[:m], f"Attn({kv}) eager M={m} vs M=64")
