"""CPU-only contract, ABI, math oracle, big-pid Int64, and offline AOT tests for Muse-Glimmer D128."""
from __future__ import annotations

import ast
import hashlib
import inspect
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.attention._shared.gqa_bms_rht128 import (
    rotated_bms_base_format,
    rotated_bms_rotates_k,
)
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS,
    GQA_BMS_FORMATS,
    integer_page_layout,
    integer_record_layout,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_SEAL_ROWS,
    pack_gqa_record_torch,
    seal_gqa_bms_page_torch,
    unpack_gqa_bms_page_torch,
    unpack_gqa_record_torch,
)
from b12x.attention._shared.rht128 import (
    rht128_fp32_emulate,
    rht128_reference,
    rht128_seed,
    rht128_signs,
)
from b12x.integration.cuteafd import (
    MUSE_GLIMMER,
    MUSE_GLIMMER_TP2,
    MuseGlimmerGeometry,
    muse_glimmer as mg,
)
from b12x.integration.cuteafd._mimo_kernels import MimoGqaAttention


def _capture_compile_program(monkeypatch):
    """Capture compile_program invocations without triggering device compilation."""
    captured: list[dict[str, object]] = []

    def fake_compile_program(
        launch,
        *,
        name,
        operands,
        scalars,
        key,
        geometry=None,
        scratch=None,
        doc="",
        version=1,
        validate_scalars=None,
    ):
        record = {
            "launch": launch,
            "name": name,
            "operands": tuple(operands),
            "scalars": tuple(scalars),
            "key": tuple(key),
            "geometry": dict(geometry or {}),
            "scratch": dict(scratch or {}),
            "doc": doc,
            "version": version,
            "validate_scalars": validate_scalars,
        }
        captured.append(record)
        return SimpleNamespace(**record)

    monkeypatch.setattr(mg, "compile_program", fake_compile_program)
    return captured


def _assert_call_signature_matches_abi(record: dict[str, object]) -> None:
    """Verify launch.__call__ parameter names match Operand/Scalar names for C header export."""
    sig = inspect.signature(record["launch"].__call__)
    params = [p.name for p in sig.parameters.values() if p.name != "self"]
    expected = (
        [o.name for o in record["operands"]]
        + [s.name for s in record["scalars"]]
        + ["stream"]
    )
    assert params == expected, f"{record['name']}: __call__ params {params} != ABI {expected}"


def _row_split_count_py(position: int, cap: int, split_chunk: int, window: int = 0) -> int:
    keys = position + 1
    if window > 0 and keys > window:
        keys = window
    n = (keys + split_chunk - 1) // split_chunk
    return max(1, min(cap, n))


def _glimmer_qk_norm_rope_ref(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    is_query: bool,
    rotary: bool,
    qk_scale: float = 3.87,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact Muse-Glimmer weightless D128 RMSNorm (+3.87 Q scale, +split-half RoPE on SWA)."""
    xf = x.float()
    inv = 1.0 / torch.sqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = (xf * inv).bfloat16().float()
    if is_query:
        y = (y * qk_scale).bfloat16().float()
    if not rotary:
        return y.bfloat16()
    out = y.clone()
    for r in range(x.shape[0]):
        pos = int(positions[r].item())
        if pos < 0:
            continue
        a = y[r, :, :64]
        b = y[r, :, 64:]
        c = cos[pos].float()[None, :]
        s = sin[pos].float()[None, :]
        out[r, :, :64] = ((a * c).bfloat16().float() + ((-b) * s).bfloat16().float()).bfloat16().float()
        out[r, :, 64:] = ((b * c).bfloat16().float() + (a * s).bfloat16().float()).bfloat16().float()
    return out.bfloat16()


def _pack_fp8_record_glimmer(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pack [kv_heads, 128] BF16 K and V into Muse-Glimmer 16B-padded per-head FP8 record."""
    kv_heads = k.shape[0]
    used = 2 * kv_heads * (128 + 4)
    stride = (used + 15) & ~15
    rec = torch.zeros(stride, dtype=torch.uint8)
    scale_offset = 2 * kv_heads * 128
    for plane, src in enumerate((k, v)):
        for h in range(kv_heads):
            vals = src[h].float()
            amax = float(vals.abs().max().item())
            scale = amax / 448.0 if amax > 0.0 else 1.0
            q = (vals * (1.0 / scale)).to(torch.float8_e4m3fn).view(torch.uint8)
            base = (plane * kv_heads + h) * 128
            rec[base : base + 128] = q
            s_off = scale_offset + (plane * kv_heads + h) * 4
            rec[s_off : s_off + 4] = torch.tensor([scale], dtype=torch.float32).view(torch.uint8)
    return rec


def _unpack_fp8_record_glimmer(rec: torch.Tensor, kv_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    scale_offset = 2 * kv_heads * 128
    scales = rec[scale_offset : scale_offset + 2 * kv_heads * 4].view(torch.float32)
    payload = rec[:scale_offset].view(torch.float8_e4m3fn).float().reshape(2, kv_heads, 128)
    k = (payload[0] * scales[:kv_heads, None]).bfloat16()
    v = (payload[1] * scales[kv_heads:, None]).bfloat16()
    return k, v


# ---------------------------------------------------------------------------
# 1. Exact Muse-Glimmer geometry, record strides, page strides & RoPE parity
# ---------------------------------------------------------------------------


def test_muse_glimmer_geometry_and_byte_layouts():
    """Verify TP1/TP2 geometry constants and exact KV record/page byte strides from text.cu / kv.cuh."""
    assert (MUSE_GLIMMER.heads, MUSE_GLIMMER.kv_heads, MUSE_GLIMMER.head_dim) == (32, 2, 128)
    assert (MUSE_GLIMMER_TP2.heads, MUSE_GLIMMER_TP2.kv_heads, MUSE_GLIMMER_TP2.head_dim) == (16, 1, 128)
    assert MUSE_GLIMMER.gqa_ratio == 16 and MUSE_GLIMMER_TP2.gqa_ratio == 16
    assert MUSE_GLIMMER.page_rows == 64
    assert MUSE_GLIMMER.window == 2048
    assert MUSE_GLIMMER.ring_rows == 2112
    assert MUSE_GLIMMER.qk_scale == pytest.approx(3.87)
    assert MUSE_GLIMMER.rms_norm_eps == pytest.approx(1e-5)
    assert MUSE_GLIMMER.post_norm_eps == pytest.approx(1e-8)
    assert MUSE_GLIMMER.rope_theta == pytest.approx(500_000.0)
    assert MUSE_GLIMMER.softmax_scale == pytest.approx(128**-0.5)
    assert MUSE_GLIMMER.hidden == 6656
    assert MUSE_GLIMMER.intermediate == 19968 and MUSE_GLIMMER_TP2.intermediate == 9984
    assert MUSE_GLIMMER.vocab_size == 202048
    assert MUSE_GLIMMER.num_layers == 52

    # Exact static_assert parity with text.cu & kv.cuh in muse-glimmer-staging.
    expected_records = {
        "bf16": (1024, 512),
        "fp8": (528, 272),
        "i8": (544, 272),
        "i8:i4": (416, 208),
        "i4": (288, 144),
        "i8:i4m": (416, 208),
        "i4m": (288, 144),
        "i8:i4mr": (416, 208),
        "i4mr": (288, 144),
    }
    for fmt, (tp1_b, tp2_b) in expected_records.items():
        assert mg.record_bytes(MUSE_GLIMMER, "full", fmt) == tp1_b
        assert mg.record_bytes(MUSE_GLIMMER_TP2, "full", fmt) == tp2_b
        if fmt in mg.SWA_KV_FORMATS:
            assert mg.record_bytes(MUSE_GLIMMER, "swa", fmt) == tp1_b
            assert mg.record_bytes(MUSE_GLIMMER_TP2, "swa", fmt) == tp2_b

    # Exact BMS page strides (kv.cuh static_asserts):
    # i4m/i4mr: 64*288 + 8*144 = 19584 (TP1), 64*144 + 8*80 = 9856 (TP2)
    # i8:i4m/i8:i4mr: 64*416 + 4*144 = 27200 (TP1), 64*208 + 4*80 = 13632 (TP2)
    for fmt in ("i4m", "i4mr"):
        assert mg.page_stride_bytes(MUSE_GLIMMER, "full", fmt) == 64 * 288 + 8 * 144
        assert mg.page_stride_bytes(MUSE_GLIMMER_TP2, "full", fmt) == 64 * 144 + 8 * 80
    for fmt in ("i8:i4m", "i8:i4mr"):
        assert mg.page_stride_bytes(MUSE_GLIMMER, "full", fmt) == 64 * 416 + 4 * 144
        assert mg.page_stride_bytes(MUSE_GLIMMER_TP2, "full", fmt) == 64 * 208 + 4 * 80

    # Fail-closed geometry validation.
    with pytest.raises(ValueError):
        MuseGlimmerGeometry(head_dim=64)
    with pytest.raises(ValueError):
        MuseGlimmerGeometry(heads=32, kv_heads=4)
    with pytest.raises(ValueError):
        MuseGlimmerGeometry(page_rows=256)
    with pytest.raises(ValueError):
        MuseGlimmerGeometry(ring_rows=2000)
    with pytest.raises(ValueError):
        MuseGlimmerGeometry(ring_rows=2100)


def test_long_rope_tables_match_vendor_sha256():
    """Bit-for-bit parity with MuseGlimmerTextRotaryEmbedding & engine.rs long_rope_matches_vendor_cpu."""
    pair = torch.arange(0, 64, dtype=torch.float32)
    inv_freq = 1.0 / (500_000.0 ** ((2.0 * pair) / 128.0))
    freq_sha = hashlib.sha256(inv_freq.numpy().tobytes()).hexdigest()
    assert freq_sha == "dde15c31724177356ae954d6e11fb337e6fccef56e4520a905cac3f0d9885b34"

    positions = torch.tensor([100000, 131071, 262143, 524287, 1048575], dtype=torch.int64)
    cos, sin = mg.rotary_tables(positions)
    assert cos.dtype is torch.bfloat16 and sin.dtype is torch.bfloat16
    assert cos.shape == (5, 64) and sin.shape == (5, 64)
    interleaved = torch.stack((cos.view(torch.uint16), sin.view(torch.uint16)), dim=-1).contiguous()
    pairs_sha = hashlib.sha256(interleaved.numpy().tobytes()).hexdigest()
    assert pairs_sha == "bf05c47898a0eaddcaaf708202b4bd5ce0200baf13a8cd5f3015af12dc9240eb"


# ---------------------------------------------------------------------------
# 2. ABI, C-signature parity, split clamping, live_rows & fail-closed contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("kv_cache", mg.FULL_KV_FORMATS)
@pytest.mark.parametrize("route,max_splits,split_chunk,live_rows", [
    ("prefill", 1, 0, False),
    ("decode", 1, 0, False),
    ("decode", 1, 0, True),
    ("decode", 32, 1024, False),
    ("decode", 32, 1024, True),
])
def test_full_attention_abi_and_keys(monkeypatch, g, kv_cache, route, max_splits, split_chunk, live_rows):
    captured = _capture_compile_program(monkeypatch)
    max_rows = 4096 if route == "prefill" else 64
    prog = mg.compile_muse_glimmer_attention_aot(
        g, kind="full", route=route, max_rows=max_rows, kv_cache=kv_cache,
        max_splits=max_splits, split_chunk=split_chunk, live_rows=live_rows,
    )
    _assert_call_signature_matches_abi(captured[-1])
    assert prog.name == "muse_glimmer_attention_full"
    assert prog.geometry["heads"] == g.heads
    assert prog.geometry["kv_heads"] == g.kv_heads
    assert prog.geometry["head_dim"] == 128
    assert prog.geometry["page_rows"] == 64
    assert prog.geometry["window"] == 0
    assert prog.geometry["rows_per_cta"] == 1
    assert prog.geometry["max_splits"] == max_splits
    assert prog.geometry["per_row_splits"] is (max_splits > 1)
    assert prog.geometry["tile_n"] == (32 if kv_cache == "fp8" else 64)
    assert prog.geometry["dec_k_row_strided"] is (kv_cache in ("i8", "i8:i4", "i8:i4m", "i8:i4mr"))

    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS
    expected_ops = ["q", "kv_cache", "positions", "page_table", "out", "scratch"]
    if is_rht:
        expected_ops.append("v_signs")
    if live_rows:
        expected_ops.append("live_rows_ptr")
    assert [o.name for o in prog.operands] == expected_ops
    expected_scalars = [("rows", "int32"), ("table_stride", "int32")] + (
        [("splits", "int32")] if route == "decode" else []
    )
    assert [(s.name, s.ctype) for s in prog.scalars] == expected_scalars

    # Scratch sizing matches exact partials + LSE alignment.
    for r in (1, 16, 64):
        assert prog.scratch["scratch"](r) == mg.attention_scratch_bytes(g, r, max_splits)

    # Scalar validator checks bounds.
    valid = (1, 4, 1) if route == "decode" else (1, 4)
    prog.validate_scalars(valid)
    with pytest.raises(ValueError):
        prog.validate_scalars((max_rows + 1, 4, 1) if route == "decode" else (max_rows + 1, 4))
    with pytest.raises(ValueError):
        prog.validate_scalars((1, -1, 1) if route == "decode" else (1, -1))


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("kv_cache", mg.SWA_KV_FORMATS)
@pytest.mark.parametrize("ring_rows", [2112, 2176])
@pytest.mark.parametrize("route,max_splits,split_chunk,live_rows", [
    ("prefill", 1, 0, False),
    ("decode", 1, 0, False),
    ("decode", 32, 1024, False),
    ("decode", 32, 1024, True),
])
def test_swa_attention_and_commit_abi(monkeypatch, g, kv_cache, ring_rows, route, max_splits, split_chunk, live_rows):
    captured = _capture_compile_program(monkeypatch)
    prog = mg.compile_muse_glimmer_attention_aot(
        g, kind="swa", route=route, max_rows=64 if route == "decode" else 4096,
        ring_rows=ring_rows, kv_cache=kv_cache, max_splits=max_splits,
        split_chunk=split_chunk, live_rows=live_rows,
    )
    _assert_call_signature_matches_abi(captured[-1])
    assert prog.name == "muse_glimmer_attention_swa"
    assert prog.geometry["window"] == 2048
    assert prog.geometry["ring_rows"] == ring_rows
    # SWA clamps max_splits to ceil(2048 / 1024) == 2.
    assert prog.geometry["max_splits"] == (2 if max_splits > 1 else 1)
    assert prog.geometry["dec_k_row_strided"] is (kv_cache == "i8")
    expected_ops = ["q", "kv_step", "ring", "positions", "ring_slots", "seq_first", "out", "scratch"]
    if live_rows:
        expected_ops.append("live_rows_ptr")
    assert [o.name for o in prog.operands] == expected_ops
    assert [(s.name, s.ctype) for s in prog.scalars] == [("rows", "int32")]

    commit = mg.compile_muse_glimmer_swa_commit_aot(
        g, max_rows=64, ring_rows=ring_rows, kv_cache=kv_cache, live_rows=live_rows
    )
    _assert_call_signature_matches_abi(captured[-1])
    assert commit.name == "muse_glimmer_swa_commit"
    expected_c_ops = ["kv_step", "ring", "ring_slots", "seq_first"] + (["live_rows_ptr"] if live_rows else [])
    assert [o.name for o in commit.operands] == expected_c_ops


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("kind,kv_cache", [
    ("swa", "bf16"), ("swa", "fp8"), ("swa", "i8"),
    ("full", "bf16"), ("full", "fp8"), ("full", "i8"), ("full", "i8:i4"), ("full", "i4"),
    ("full", "i8:i4m"), ("full", "i4m"), ("full", "i8:i4mr"), ("full", "i4mr"),
])
@pytest.mark.parametrize("live_rows", [False, True])
def test_qk_norm_rope_abi(monkeypatch, g, kind, kv_cache, live_rows):
    captured = _capture_compile_program(monkeypatch)
    prog = mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind=kind, kv_cache=kv_cache, live_rows=live_rows)
    _assert_call_signature_matches_abi(captured[-1])
    assert prog.name == ("muse_glimmer_qk_norm_rope_swa" if kind == "swa" else "muse_glimmer_qk_norm_nope_full")
    base_kv = mg._base_kv(kv_cache)
    is_bms = base_kv in GQA_BMS_FORMATS
    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS
    rotates_k = is_rht and rotated_bms_rotates_k(kv_cache)
    expected = ["q_raw", "k_raw", "v", "positions", "cos", "sin", "kv_slots", "q", "kv_dst"]
    if is_bms:
        expected += ["staging", "staging_slots", "launch_rows"]
    if rotates_k:
        expected.append("k_signs")
    if is_rht:
        expected.append("v_signs")
    if live_rows:
        expected.append("live_rows_ptr")
    assert [o.name for o in prog.operands] == expected
    if is_bms:
        assert [(s.name, s.ctype) for s in prog.scalars] == [
            ("rows", "int32"), ("staging_slot_stride", "int64"), ("launch_rows_stride", "int64"),
        ]
        ch = prog.geometry["staging_channels"]
        prog.validate_scalars((4, 64 * ch, 0))
        prog.validate_scalars((64, 64 * ch, ch))
        with pytest.raises(ValueError):
            prog.validate_scalars((4, 64 * ch - 8, 0))
        with pytest.raises(ValueError):
            prog.validate_scalars((4, 64 * ch, 1))
    else:
        assert [(s.name, s.ctype) for s in prog.scalars] == [("rows", "int32")]


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("live_rows", [False, True])
def test_attn_gate_and_bms_seal_abi(monkeypatch, g, live_rows):
    captured = _capture_compile_program(monkeypatch)
    gate = mg.compile_muse_glimmer_attn_gate_aot(g, live_rows=live_rows)
    _assert_call_signature_matches_abi(captured[-1])
    assert gate.name == "muse_glimmer_attn_gate"
    assert [o.name for o in gate.operands] == ["attn", "gate", "out"] + (["live_rows_ptr"] if live_rows else [])
    assert gate.geometry["width"] == g.q_width

    seals = mg.muse_glimmer_bms_seal_programs(g)
    prefix = "glimmer" if g.kv_heads == 2 else "glimmer2"
    assert sorted(seals) == sorted([
        f"{prefix}_bms_seal_kv_i4m",
        f"{prefix}_bms_seal_from_kv_i4m",
        f"{prefix}_bms_seal_kv_i8_i4m",
        f"{prefix}_bms_seal_from_kv_i8_i4m",
    ])


def test_fail_closed_validation():
    for bad_swa_kv in ("i4", "i8:i4", "i4m", "i8:i4m", "i4mr", "i8:i4mr", "int8"):
        with pytest.raises(ValueError):
            mg.compile_muse_glimmer_attention_aot(MUSE_GLIMMER, kind="swa", route="decode", kv_cache=bad_swa_kv)
        with pytest.raises(ValueError):
            mg.compile_muse_glimmer_qk_norm_rope_aot(MUSE_GLIMMER, kind="swa", kv_cache=bad_swa_kv)
    with pytest.raises(ValueError):
        mg.compile_muse_glimmer_attention_aot(MUSE_GLIMMER, kind="full", route="prefill", live_rows=True)
    with pytest.raises(ValueError):
        mg.compile_muse_glimmer_attention_aot(
            MUSE_GLIMMER, kind="full", route="prefill", max_splits=32, split_chunk=1024
        )
    with pytest.raises(ValueError):
        mg.compile_muse_glimmer_attention_aot(
            MUSE_GLIMMER, kind="full", route="decode", max_splits=32, split_chunk=0
        )
    with pytest.raises(ValueError):
        mg.compile_muse_glimmer_attention_aot(
            MUSE_GLIMMER, kind="swa", route="decode", ring_rows=2000
        )
    with pytest.raises(ValueError):
        mg.compile_muse_glimmer_attention_aot(
            MUSE_GLIMMER, kind="full", route="decode", live_rows=1  # type: ignore[arg-type]
        )
    for rot_fmt in ("i4mr", "i8:i4mr"):
        with pytest.raises(ValueError, match="unrotated"):
            mg.compile_muse_glimmer_bms_seal_aot(MUSE_GLIMMER, kv_format=rot_fmt)


# ---------------------------------------------------------------------------
# 3. Compile-key invariance & zero regressions to base MimoGqaAttention keys
# ---------------------------------------------------------------------------


def test_compile_key_invariance_and_mimo_key_preservation():
    """Compile keys contain zero live request counts; base MimoGqaAttention keys remain untouched."""
    a1 = mg.MuseGlimmerGqaAttention(MUSE_GLIMMER, kind="full", kv_cache="i8", per_row_splits=True, split_chunk=1024, split_cap=32)
    a2 = mg.MuseGlimmerGqaAttention(MUSE_GLIMMER, kind="full", kv_cache="i8", per_row_splits=True, split_chunk=1024, split_cap=32)
    assert a1.key() == a2.key()
    assert a1.dec_k_row_strided is True
    assert "dec_k_row_strided_v1" in a1.key()

    # Different TP rank / format / window / ring_rows produce distinct keys.
    a_tp2 = mg.MuseGlimmerGqaAttention(MUSE_GLIMMER_TP2, kind="full", kv_cache="i8", per_row_splits=True, split_chunk=1024, split_cap=32)
    a_swa_2112 = mg.MuseGlimmerGqaAttention(MUSE_GLIMMER, kind="swa", kv_cache="i8", ring_rows=2112)
    a_swa_2176 = mg.MuseGlimmerGqaAttention(MUSE_GLIMMER, kind="swa", kv_cache="i8", ring_rows=2176)
    assert len({a1.key(), a_tp2.key(), a_swa_2112.key(), a_swa_2176.key()}) == 4

    # Base MimoGqaAttention keeps use_dec_k_row_strided=False -> key() unchanged for MiMo/Ergo/LFM3!
    base = MimoGqaAttention(
        heads=32, kv_heads=4, tokens=1, window=0, paged=True, sink=False, direct=True,
        softmax_scale=128**-0.5, page_rows=64, ring_rows=576, head=128, v_head=128, kv_int="i8",
    )
    assert base.dec_k_row_strided is False
    assert "dec_k_row_strided_v1" not in base.key()


# ---------------------------------------------------------------------------
# 4. CPU Torch Numerical Oracles (QK-norm/RoPE, KV pack, SWA window, split-K, RHT, gate)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
def test_qk_norm_rope_and_attn_gate_torch_oracles(g):
    gen = torch.Generator().manual_seed(1085 + g.heads)
    rows = 8
    q_raw = (torch.randn((rows, g.heads, 128), generator=gen) * 1.5).bfloat16()
    k_raw = (torch.randn((rows, g.kv_heads, 128), generator=gen) * 1.5).bfloat16()
    positions = torch.tensor([0, 1, 63, 2047, 2048, 2111, 2112, -1], dtype=torch.int64)
    cos, sin = mg.rotary_tables(torch.arange(2200, dtype=torch.int64))

    # Full (NoPE) vs FP64 oracle
    q_full = _glimmer_qk_norm_rope_ref(q_raw, positions, cos, sin, is_query=True, rotary=False)
    qd = q_raw.double()
    q_oracle = (qd * torch.rsqrt(qd.square().mean(dim=-1, keepdim=True) + 1e-5)) * 3.87
    assert torch.nn.functional.cosine_similarity(q_full.float().flatten(), q_oracle.float().flatten(), dim=0) > 0.99995

    # SWA (split-half RoPE) preserves norm & leaves negative positions unrotated.
    q_swa = _glimmer_qk_norm_rope_ref(q_raw, positions, cos, sin, is_query=True, rotary=True)
    k_swa = _glimmer_qk_norm_rope_ref(k_raw, positions, cos, sin, is_query=False, rotary=True)
    assert torch.equal(q_swa[-1], q_full[-1])
    q_norms = q_swa[:-1].float().norm(dim=-1)
    assert torch.allclose(q_norms, torch.full_like(q_norms, 3.87 * (128**0.5)), rtol=2e-2)
    k_norms = k_swa[:-1].float().norm(dim=-1)
    assert torch.allclose(k_norms, torch.full_like(k_norms, 128**0.5), rtol=2e-2)

    # Elementwise sigmoid attention output gate vs FP64 oracle.
    attn = (torch.randn((rows, g.q_width), generator=gen) * 0.5).bfloat16()
    gate = (torch.randn((rows, g.q_width), generator=gen) * 2.0).bfloat16()
    out_bf16 = (attn.float() * torch.sigmoid(gate.float()).bfloat16().float()).bfloat16()
    out_fp64 = attn.double() * torch.sigmoid(gate.double())
    assert torch.nn.functional.cosine_similarity(out_bf16.float().flatten(), out_fp64.float().flatten(), dim=0) > 0.9999


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("kv_cache", mg.FULL_KV_FORMATS)
def test_all_kv_formats_pack_unpack_and_split_k_invariance_cpu(g, kv_cache):
    """Validate all 9 Muse-Glimmer KV formats, RHT-128 orthogonality, and per-row split-K invariance."""
    gen = torch.Generator().manual_seed(2085 + g.kv_heads)
    seq_len = 64
    q = (torch.randn((seq_len, g.heads, 128), generator=gen) * 0.5).bfloat16()
    k = (torch.randn((seq_len, g.kv_heads, 128), generator=gen) * 0.5 + 0.3).bfloat16()
    v = (torch.randn((seq_len, g.kv_heads, 128), generator=gen) * 0.5 - 0.2).bfloat16()

    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS
    rotates_k = is_rht and rotated_bms_rotates_k(kv_cache)
    ks = rht128_signs(128, rht128_seed(3, "k"))
    vs = rht128_signs(128, rht128_seed(3, "v"))
    q_in = rht128_fp32_emulate(q, ks, layout="strided32").bfloat16() if rotates_k else q
    k_in = rht128_fp32_emulate(k, ks, layout="strided32").bfloat16() if rotates_k else k
    v_in = rht128_fp32_emulate(v, vs, layout="strided32").bfloat16() if is_rht else v

    base_kv = mg._base_kv(kv_cache)
    if base_kv == "bf16":
        kd, vd = k_in, v_in
    elif base_kv == "fp8":
        recs = torch.stack([_pack_fp8_record_glimmer(k_in[t], v_in[t]) for t in range(seq_len)])
        assert recs.shape == (seq_len, mg.record_bytes(g, "full", "fp8"))
        # Verify TP2 8-byte tail padding is zeroed deterministically.
        used = 2 * g.kv_heads * (128 + 4)
        if recs.shape[1] > used:
            assert (recs[:, used:] == 0).all()
        unpacked = [_unpack_fp8_record_glimmer(recs[t], g.kv_heads) for t in range(seq_len)]
        kd = torch.stack([u[0] for u in unpacked])
        vd = torch.stack([u[1] for u in unpacked])
    elif base_kv in GQA_BMS_FORMATS:
        layout = integer_record_layout(g.kv_heads, 128, 128, base_kv)
        page = seal_gqa_bms_page_torch(k_in, v_in, layout)
        assert page.numel() == mg.page_stride_bytes(g, "full", kv_cache)
        kd, vd = unpack_gqa_bms_page_torch(page, layout)
    else:
        layout = integer_record_layout(g.kv_heads, 128, 128, base_kv)
        packed = pack_gqa_record_torch(k_in, v_in, layout)
        assert packed.shape == (seq_len, mg.record_bytes(g, "full", kv_cache))
        kd, vd = unpack_gqa_record_torch(packed, layout)

    # Compare single-split vs multi-split attention merge at row 63.
    qf = q_in[63].float()
    kf = kd.float().repeat_interleave(g.gqa_ratio, dim=1)
    vf = vd.float().repeat_interleave(g.gqa_ratio, dim=1)
    scores = torch.einsum("hd,shd->hs", qf, kf) * g.softmax_scale
    probs = torch.softmax(scores, dim=-1).bfloat16().float()
    o_single = torch.einsum("hs,shd->hd", probs, vf)

    for splits in (2, 4):
        partials, lses = [], []
        for s in range(splits):
            idx = torch.arange(s, seq_len, splits)
            sc = torch.einsum("hd,shd->hs", qf, kf[idx]) * g.softmax_scale
            lses.append(torch.logsumexp(sc, dim=-1))
            pr = torch.softmax(sc, dim=-1).bfloat16().float()
            partials.append(torch.einsum("hs,shd->hd", pr, vf[idx]))
        top = torch.stack(lses).amax(0)
        tot = torch.zeros_like(top)
        acc = torch.zeros_like(o_single)
        for u, lse in zip(partials, lses):
            w = torch.exp2((lse - top) * 1.4426950408889634)
            tot = tot + w
            acc = acc + w[:, None] * u
        o_split = acc / tot[:, None]
        assert torch.allclose(o_split, o_single, atol=5e-3, rtol=5e-3)

    if is_rht:
        inv_emu = rht128_fp32_emulate(o_single, vs, inverse=True, layout="strided32")
        inv_ref = rht128_reference(o_single, vs, inverse=True)
        norm = o_single.double().abs().sum(-1, keepdim=True)
        assert torch.all((inv_emu.double() - inv_ref).abs() <= 8 * 2.0**-24 * norm)


def test_per_row_split_count_and_swa_window_wrap_math():
    """row_split_count depends only on position (never batch size); SWA window=2048 wraps cleanly."""
    # Full attention split_chunk=1024, cap=32
    assert _row_split_count_py(-1, 32, 1024, 0) == 1
    assert _row_split_count_py(0, 32, 1024, 0) == 1
    assert _row_split_count_py(1023, 32, 1024, 0) == 1
    assert _row_split_count_py(1024, 32, 1024, 0) == 2
    assert _row_split_count_py(32767, 32, 1024, 0) == 32
    assert _row_split_count_py(1_048_575, 32, 1024, 0) == 32

    # SWA window=2048 clamps at 2 splits for split_chunk=1024
    assert _row_split_count_py(1023, 2, 1024, 2048) == 1
    assert _row_split_count_py(1024, 2, 1024, 2048) == 2
    assert _row_split_count_py(100_000, 2, 1024, 2048) == 2

    # SWA ring wrap-around: ring_rows = 2112 (step=64) and 2176 (step=128)
    for step, ring_rows in ((64, 2112), (128, 2176)):
        for start_pos in (0, 2047, 2048, ring_rows - 1, 5 * ring_rows + 17):
            # Step writes positions [start_pos .. start_pos + step - 1]
            step_slots = {(start_pos + d) % ring_rows for d in range(step)}
            assert len(step_slots) == step
            # History needed by the earliest query in the step: [max(0, start_pos - 2047) .. start_pos - 1]
            hist_lo = max(0, start_pos - 2047)
            hist_slots = {p % ring_rows for p in range(hist_lo, start_pos)}
            # Zero collision between step writes and live historical window!
            assert step_slots.isdisjoint(hist_slots)


# ---------------------------------------------------------------------------
# 5. Big-PID Int64 addressing boundary & static AST audit
# ---------------------------------------------------------------------------


def test_big_pid_int64_addressing_boundaries_and_ast_audit():
    """Verify offsets past 2^31 bytes stay strictly Int64 and audit muse_glimmer.py kernel AST."""
    int32_max = (1 << 31) - 1
    # Full BMS i8:i4m TP1 page_stride = 27200 B -> pid 100_000 exceeds 2^31 bytes!
    page_stride = mg.page_stride_bytes(MUSE_GLIMMER, "full", "i8:i4m")
    big_pid = 100_000
    assert big_pid * page_stride == 2_720_000_000 > int32_max
    # Non-BMS i8 TP1 record_bytes = 544 B -> slot 4_500_000 exceeds 2^31 bytes!
    rec_stride = mg.record_bytes(MUSE_GLIMMER, "full", "i8")
    big_slot = 4_500_000
    assert big_slot * rec_stride == 2_448_000_000 > int32_max
    # BF16 TP1 record_bytes = 1024 B -> pid 35_000 (slot 2_240_000) exceeds 2^31 bytes!
    bf16_page = mg.page_stride_bytes(MUSE_GLIMMER, "full", "bf16")
    assert 35_000 * bf16_page == 2_293_760_000 > int32_max

    # Static AST audit: every byte-offset multiplication in muse_glimmer.py kernels uses Int64, never Int32.
    src = Path(mg.__file__).read_text()
    tree = ast.parse(src)
    bad_calls: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            seg = ast.get_source_segment(src, node) or ""
            if any(k in seg for k in ("page_stride_bytes", "record_bytes", "staging_slot_stride", "launch_rows_stride")):
                if "Int32(" in seg:
                    bad_calls.append(seg)
    assert not bad_calls, f"Found Int32 in pool-scaled offset multiply: {bad_calls}"


# ---------------------------------------------------------------------------
# 6. Offline SM120 & SM121 AOT export, C header validation, and 0-spill audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_offline_aot_export_header_and_zero_spills(arch, tmp_path):
    """Compile representative D128 Muse-Glimmer AOT programs offline for SM120 & SM121 with 0 spills."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not Path(cuobjdump).exists():
        pytest.skip("cuobjdump not available in test environment")

    script = f"""
import re, subprocess
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import muse_glimmer as mg

describe_target({arch!r})
out_dir = Path({str(tmp_path)!r})
programs = [
    ("tp1_full_dec_bf16_s32", lambda: mg.compile_muse_glimmer_attention_aot(mg.MUSE_GLIMMER, kind="full", route="decode", max_rows=64, kv_cache="bf16", max_splits=32, split_chunk=1024, live_rows=True)),
    ("tp1_full_dec_fp8_s32", lambda: mg.compile_muse_glimmer_attention_aot(mg.MUSE_GLIMMER, kind="full", route="decode", max_rows=64, kv_cache="fp8", max_splits=32, split_chunk=1024)),
    ("tp1_full_dec_i8_s32", lambda: mg.compile_muse_glimmer_attention_aot(mg.MUSE_GLIMMER, kind="full", route="decode", max_rows=64, kv_cache="i8", max_splits=32, split_chunk=1024, live_rows=True)),
    ("tp1_full_dec_i4mr_s32", lambda: mg.compile_muse_glimmer_attention_aot(mg.MUSE_GLIMMER, kind="full", route="decode", max_rows=64, kv_cache="i4mr", max_splits=32, split_chunk=1024, live_rows=True)),
    ("tp2_full_pre_i8", lambda: mg.compile_muse_glimmer_attention_aot(mg.MUSE_GLIMMER_TP2, kind="full", route="prefill", max_rows=4096, kv_cache="i8")),
    ("tp1_swa_dec_i8_s2", lambda: mg.compile_muse_glimmer_attention_aot(mg.MUSE_GLIMMER, kind="swa", route="decode", max_rows=64, kv_cache="i8", max_splits=32, split_chunk=1024, live_rows=True)),
    ("tp1_qknorm_swa_i8", lambda: mg.compile_muse_glimmer_qk_norm_rope_aot(mg.MUSE_GLIMMER, kind="swa", kv_cache="i8", live_rows=True)),
    ("tp1_qknorm_full_i4mr", lambda: mg.compile_muse_glimmer_qk_norm_rope_aot(mg.MUSE_GLIMMER, kind="full", kv_cache="i4mr", live_rows=True)),
    ("tp1_swa_commit_i8", lambda: mg.compile_muse_glimmer_swa_commit_aot(mg.MUSE_GLIMMER, max_rows=64, kv_cache="i8", live_rows=True)),
    ("tp1_attn_gate", lambda: mg.compile_muse_glimmer_attn_gate_aot(mg.MUSE_GLIMMER, live_rows=True)),
    ("tp1_bms_seal_i4m", lambda: mg.compile_muse_glimmer_bms_seal_aot(mg.MUSE_GLIMMER, kv_format="i4m")),
]
for stem, fn in programs:
    with exportable_compilation():
        prog = fn()
    prog.export_to_c(out_dir, stem, "cuteafd_" + stem)
    validate_exported_header(prog, out_dir / (stem + ".h"), "cuteafd_" + stem)
    raw = (out_dir / (stem + ".o")).read_bytes()
    cubins = []
    pos = 0
    while True:
        idx = raw.find(b"\\x7fELF", pos)
        if idx < 0:
            break
        if idx + 20 <= len(raw) and raw[idx + 18] == 0xBE and raw[idx + 19] == 0x00:
            cubins.append(raw[idx:])
        pos = idx + 4
    assert cubins, f"{{stem}}: missing embedded cubin"
    for ci, cb in enumerate(cubins):
        p = out_dir / f"{{stem}}_{{ci}}.cubin"
        p.write_bytes(cb)
        res = subprocess.check_output([{cuobjdump!r}, "-res-usage", str(p)], text=True)
        funcs = re.findall(r"Function\\s+(\\S+):\\s*\\n\\s*REG:(\\d+)\\s+STACK:(\\d+)\\s+SHARED:(\\d+)\\s+LOCAL:(\\d+)", res)
        assert funcs, f"{{stem}}: no functions in cubin"
        for fname, reg, stack, shared, local in funcs:
            assert int(stack) == 0 and int(local) == 0, f"{{stem}}/{{fname}}: REG={{reg}} STACK={{stack}} LOCAL={{local}}"
print("OK", {arch!r}, len(programs))
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["NVIDIA_VISIBLE_DEVICES"] = "void"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Offline {arch} AOT check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert f"OK {arch}" in proc.stdout


@pytest.mark.parametrize("kv_cache", ["bf16", "i8", "i4mr", "i8:i4mr"])
def test_non_live_split_decode_rejects_max_rows_above_grid_y_limit(kv_cache):
    with pytest.raises(ValueError, match="max_rows <= 65535"):
        mg.compile_muse_glimmer_attention_aot(
            mg.MUSE_GLIMMER,
            kind="full",
            route="decode",
            max_rows=65536,
            kv_cache=kv_cache,
            max_splits=32,
            split_chunk=1024,
            live_rows=False,
        )

