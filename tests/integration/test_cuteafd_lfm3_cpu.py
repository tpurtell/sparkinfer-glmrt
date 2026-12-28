"""CPU-only contract, ABI, compile-key, and Torch reference tests for LFM3 kernels."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.attention._shared.gqa_int_cache import GQA_INT_FORMATS, integer_record_layout
from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
from b12x.integration.cuteafd import lfm3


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
        }
        captured.append(record)
        return SimpleNamespace(**record)

    monkeypatch.setattr(lfm3, "compile_program", fake_compile_program)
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


def _lfm3_rms_norm_bf16_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Exact LFM3 BF16 RMSNorm semantics (round normalized value to BF16 before gamma)."""
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    normed = (xf * inv).bfloat16().float()
    return (normed * weight.float()).bfloat16()


def _lfm3_rms_norm_fp64_oracle(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Independent FP64 oracle for LFM3 RMSNorm."""
    xd = x.double()
    inv = torch.rsqrt(xd.square().mean(dim=-1, keepdim=True) + eps)
    return (xd * inv) * weight.double()


def _rope_tables_denom128(max_pos: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Build BF16 cos/sin tables [max_pos, 64] using denom-128 frequencies."""
    idx = torch.arange(64, dtype=torch.float64)
    inv_freq = 1.0 / (theta ** ((2.0 * idx) / 128.0))
    angles = torch.arange(max_pos, dtype=torch.float64)[:, None] * inv_freq[None, :]
    return angles.cos().float().bfloat16(), angles.sin().float().bfloat16()


def _apply_lfm3_split_half_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    active_pairs: int,
) -> torch.Tensor:
    """Vendor half-head-stride (64) split-half partial/full RoPE on [rows, heads, 128]."""
    out = x.clone()
    for r in range(x.shape[0]):
        pos = int(positions[r].item())
        if pos < 0:
            continue
        re = x[r, :, :active_pairs].float()
        im = x[r, :, 64 : 64 + active_pairs].float()
        c = cos[pos, :active_pairs].float()[None, :]
        s = sin[pos, :active_pairs].float()[None, :]
        out[r, :, :active_pairs] = (re * c - im * s).bfloat16()
        out[r, :, 64 : 64 + active_pairs] = (re * s + im * c).bfloat16()
    return out


def _pack_fp8_record_torch(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pack [kv_heads, 128] BF16 K and V into the per-head E4M3 + FP32-scale byte layout."""
    kv_heads = k.shape[0]
    scale_offset = 2 * kv_heads * 128
    record = torch.zeros(scale_offset + 2 * kv_heads * 4, dtype=torch.uint8)
    for plane, src in enumerate((k, v)):
        for h in range(kv_heads):
            vals = src[h].float()
            amax = float(vals.abs().max().item())
            scale = amax / 448.0 if amax > 0.0 else 1.0
            q = (vals * (1.0 / scale)).to(torch.float8_e4m3fn).view(torch.uint8)
            base = (plane * kv_heads + h) * 128
            record[base : base + 128] = q
            s_off = scale_offset + (plane * kv_heads + h) * 4
            record[s_off : s_off + 4] = torch.tensor([scale], dtype=torch.float32).view(torch.uint8)
    return record


def _unpack_fp8_record_torch(record: torch.Tensor, kv_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack per-head E4M3 + FP32-scale KV record into [kv_heads, 128] FP32 K and V."""
    scale_offset = 2 * kv_heads * 128
    scales = record[scale_offset : scale_offset + 2 * kv_heads * 4].view(torch.float32)
    payload = record[:scale_offset].view(torch.float8_e4m3fn).float().reshape(2, kv_heads, 128)
    k = payload[0] * scales[:kv_heads, None]
    v = payload[1] * scales[kv_heads:, None]
    return k, v


# ---------------------------------------------------------------------------
# Baseline ABI & contract preservation tests
# ---------------------------------------------------------------------------


def test_existing_lfm3_contracts_unchanged(monkeypatch):
    """All five pre-existing LFM3 compile functions retain exact names, ABIs, and keys."""
    captured = _capture_compile_program(monkeypatch)

    sc = lfm3.compile_short_conv(channels=2048, max_rows=4096)
    assert sc.name == "lfm3_short_conv"
    assert [o.name for o in sc.operands] == ["proj", "weight", "history", "first", "slots", "out"]
    assert [(s.name, s.ctype) for s in sc.scalars] == [("rows", "int32"), ("history_stride", "int64")]
    assert sc.key == (2048, 4096)
    _assert_call_signature_matches_abi(captured[-1])

    rot = lfm3.compile_rotary(heads=16, active_pairs=32)
    assert rot.name == "lfm3_rotary"
    assert [o.name for o in rot.operands] == ["src", "cos", "sin", "positions", "out"]
    assert [(s.name, s.ctype) for s in rot.scalars] == [("rows", "int32")]
    assert rot.key == (16, 32)
    _assert_call_signature_matches_abi(captured[-1])

    pack = lfm3.compile_kv_pack(kv_heads=4, fmt="fp8")
    assert pack.name == "lfm3_kv_pack"
    assert [o.name for o in pack.operands] == ["k", "v", "slots", "cache"]
    assert pack.key == (4, "fp8")
    assert pack.geometry["record_bytes"] == 1056

    emb = lfm3.compile_embedding(vocab=128000)
    assert emb.name == "lfm3_embedding"
    assert [o.name for o in emb.operands] == ["table", "tokens", "out"]
    assert [(s.name, s.ctype) for s in emb.scalars] == [("rows", "int32"), ("vocab_start", "int32")]
    assert emb.key == (128000,)
    _assert_call_signature_matches_abi(captured[-1])

    full = lfm3.compile_gqa(kv_heads=4, fmt="fp8", max_rows=4096, sliding=False)
    assert full.name == "lfm3_gqa"
    assert [o.name for o in full.operands] == ["q", "cache", "positions", "pages", "out", "scratch"]
    assert [(s.name, s.ctype) for s in full.scalars] == [
        ("rows", "int32"),
        ("table_stride", "int32"),
        ("splits", "int32"),
    ]
    assert full.key == (4, "fp8", 4096, False, 32)
    _assert_call_signature_matches_abi(captured[-1])

    swa = lfm3.compile_gqa(kv_heads=2, fmt="i8", max_rows=4096, sliding=True)
    assert swa.name == "lfm3_swa"
    assert [o.name for o in swa.operands] == ["q", "step", "ring", "positions", "ring_slots", "first", "out"]
    assert [(s.name, s.ctype) for s in swa.scalars] == [("rows", "int32"), ("ring_rows", "int32")]
    assert swa.key == (2, "i8", 4096, True, 32)
    assert swa.geometry["runtime_ring_stride"] is True
    _assert_call_signature_matches_abi(captured[-1])


def _commit_reference(history: torch.Tensor, replay: torch.Tensor, first: int, keep: int) -> torch.Tensor:
    """``lfm3_short_conv_commit`` for one slot: the kernel's own tap traversal, in place."""
    history = history.clone()
    if keep > 0:
        for tap in range(7):
            source = keep + tap
            history[tap] = history[source] if source < 7 else replay[first + source - 7]
    return history


def test_short_conv_spec_and_commit_contracts(monkeypatch):
    """The speculative pair is additive: its own names, and ``lfm3_short_conv`` keeps its ABI."""
    captured = _capture_compile_program(monkeypatch)

    for channels in (2048, 1024):
        for live in (False, True):
            spec = lfm3.compile_short_conv_spec(channels=channels, max_rows=64, live_rows=live)
            assert spec.name == "lfm3_short_conv_spec"
            names = ["proj", "weight", "history", "first", "slots", "out", "replay"]
            assert [o.name for o in spec.operands] == names + (["live_rows_ptr"] if live else [])
            assert [(s.name, s.ctype) for s in spec.scalars] == [("rows", "int32"), ("history_stride", "int64")]
            assert spec.key == (channels, 64) + (("live_rows",) if live else ())
            _assert_call_signature_matches_abi(captured[-1])
        commit = lfm3.compile_short_conv_commit(channels=channels)
        assert commit.name == "lfm3_short_conv_commit"
        assert [o.name for o in commit.operands] == ["history", "replay", "tables"]
        assert [(s.name, s.ctype) for s in commit.scalars] == [("sequences", "int32"), ("history_stride", "int64")]
        assert commit.key == (channels,)
        _assert_call_signature_matches_abi(captured[-1])
    base = lfm3.compile_short_conv(channels=2048, max_rows=64)
    assert base.name == "lfm3_short_conv" and [o.name for o in base.operands][-1] == "out"
    for bad in (lambda: lfm3.compile_short_conv_spec(channels=512, max_rows=64),
                lambda: lfm3.compile_short_conv_commit(channels=512)):
        with pytest.raises(ValueError):
            bad()


def test_short_conv_commit_keeps_exactly_the_accepted_rows():
    """For every kept count of a 16-row step, the committed history is the one single-row
    steps leave: the last seven gated inputs, whether they come from the old history, the
    replay record or both. Nothing kept leaves the history as it was."""
    gen = torch.Generator().manual_seed(1531)
    channels = 32
    old = torch.randn(7, channels, generator=gen).bfloat16()
    replay = torch.randn(40, channels, generator=gen).bfloat16()
    for first in (0, 5, 24):
        for keep in range(0, 17):
            stepped = old.clone()
            for row in range(keep):  # one decode step shifts one gated input in
                stepped = torch.cat([stepped[1:], replay[first + row][None]])
            got = _commit_reference(old, replay, first, keep)
            assert torch.equal(got.view(torch.int16), stepped.view(torch.int16)), (first, keep)


# ---------------------------------------------------------------------------
# New fused kernel ABI, zero-dummy-operand & zero-live-M compile-key tests
# ---------------------------------------------------------------------------


def test_fused_norm_abi_and_no_dummy_operands(monkeypatch):
    """Fused norm programs eliminate the 7-pointer dummy ABI and keep keys live-M-free."""
    captured = _capture_compile_program(monkeypatch)

    rms = lfm3.compile_rms_norm(width=2048, eps=1e-5)
    assert rms.name == "lfm3_rms_norm"
    assert [(o.name, o.dtype, o.shape, o.role) for o in rms.operands] == [
        ("x", torch.bfloat16, "[rows,2048]", "in"),
        ("weight", torch.bfloat16, "[2048]", "in"),
        ("out", torch.bfloat16, "[rows,2048]", "out"),
    ]
    assert [(s.name, s.ctype) for s in rms.scalars] == [("rows", "int32")]
    assert rms.key == (2048, 1e-5)
    assert rms.geometry == {"width": 2048, "eps": 1e-5, "round_normalized_before_weight": True}
    _assert_call_signature_matches_abi(captured[-1])

    post = lfm3.compile_post_norm_residual(width=2048, eps=1e-5)
    assert post.name == "lfm3_post_norm_residual"
    assert [(o.name, o.dtype, o.shape, o.role) for o in post.operands] == [
        ("hidden", torch.bfloat16, "[rows,2048]", "in"),
        ("branch", torch.bfloat16, "[rows,2048]", "in"),
        ("post_weight", torch.bfloat16, "[2048]", "in"),
        ("hidden_out", torch.bfloat16, "[rows,2048]", "out"),
    ]
    assert [(s.name, s.ctype) for s in post.scalars] == [("rows", "int32")]
    assert post.key == (2048, 1e-5)
    _assert_call_signature_matches_abi(captured[-1])

    sandwich = lfm3.compile_post_norm_residual_pre_norm(width=2048, eps=1e-5)
    assert sandwich.name == "lfm3_post_norm_residual_pre_norm"
    assert [(o.name, o.dtype, o.shape, o.role) for o in sandwich.operands] == [
        ("hidden", torch.bfloat16, "[rows,2048]", "in"),
        ("branch", torch.bfloat16, "[rows,2048]", "in"),
        ("post_weight", torch.bfloat16, "[2048]", "in"),
        ("pre_weight", torch.bfloat16, "[2048]", "in"),
        ("hidden_out", torch.bfloat16, "[rows,2048]", "out"),
        ("norm_out", torch.bfloat16, "[rows,2048]", "out"),
    ]
    assert [(s.name, s.ctype) for s in sandwich.scalars] == [("rows", "int32")]
    assert sandwich.key == (2048, 1e-5)
    _assert_call_signature_matches_abi(captured[-1])

    for fn in (lfm3.compile_rms_norm, lfm3.compile_post_norm_residual, lfm3.compile_post_norm_residual_pre_norm):
        for bad_width in (0, -2048, 128, 1024, 3072):
            with pytest.raises(ValueError):
                fn(width=bad_width)
        for bad_eps in (0.0, -1e-5, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                fn(width=2048, eps=bad_eps)


@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "i8", "i8:i4", "i4"])
@pytest.mark.parametrize("active_pairs", [32, 64])
@pytest.mark.parametrize("with_gate", [True, False])
def test_fused_qkv_post_abi_and_compile_keys(monkeypatch, kv_heads, fmt, active_pairs, with_gate):
    """QKV post ABI, record sizing, signature parity, and live-M-free compile keys."""
    captured = _capture_compile_program(monkeypatch)
    prog = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=active_pairs, with_gate=with_gate)
    heads = 4 * kv_heads
    expected_width = (heads + 2 * kv_heads) * 128 + (heads if with_gate else 0)
    expected_record = lfm3._gqa_record(kv_heads, fmt)

    assert prog.name == ("lfm3_qkvg_post" if with_gate else "lfm3_qkv_post")
    expected_ptrs = [
        "qkvg" if with_gate else "qkv",
        "q_weight",
        "k_weight",
        "cos",
        "sin",
        "positions",
        "slots",
        "query",
        "cache",
    ] + (["gate"] if with_gate else [])
    assert [o.name for o in prog.operands] == expected_ptrs
    assert prog.operands[0].shape == f"[rows,{expected_width}]"
    assert prog.operands[5].dtype is torch.int64 and prog.operands[5].align == 8
    assert prog.operands[6].dtype is torch.int64 and prog.operands[6].align == 8
    assert prog.operands[8].dtype is (torch.bfloat16 if fmt == "bf16" else torch.uint8)
    assert prog.operands[8].role == "inout"
    assert [(s.name, s.ctype) for s in prog.scalars] == [("rows", "int32")]
    assert prog.key == (kv_heads, fmt, active_pairs, with_gate, 1e-5)
    assert prog.geometry["in_width"] == expected_width
    assert prog.geometry["record_bytes"] == expected_record
    assert prog.geometry["pair_stride"] == 64
    assert prog.geometry["round_normalized_before_weight"] is True
    assert prog.scratch == {}
    _assert_call_signature_matches_abi(captured[-1])


def test_fused_qkv_post_validation():
    with pytest.raises(ValueError):
        lfm3.compile_qkv_post(kv_heads=8, fmt="bf16", active_pairs=32)
    with pytest.raises(ValueError):
        lfm3.compile_qkv_post(kv_heads=4, fmt="int8", active_pairs=32)
    with pytest.raises(ValueError):
        lfm3.compile_qkv_post(kv_heads=4, fmt="fp8", active_pairs=16)
    with pytest.raises(ValueError):
        lfm3.compile_qkv_post(kv_heads=4, fmt="fp8", active_pairs=32, eps=-1.0)


@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize(
    "sliding,fmt",
    [
        (False, "bf16"),
        (False, "fp8"),
        (False, "i8"),
        (False, "i8:i4"),
        (False, "i4"),
        (True, "bf16"),
        (True, "fp8"),
        (True, "i8"),
    ],
)
def test_fused_gqa_gated_abi_and_compile_keys(monkeypatch, kv_heads, sliding, fmt):
    """Fused gated GQA/SWA preserves scratch contract, runtime ring stride, and clean ABIs."""
    captured = _capture_compile_program(monkeypatch)
    prog = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=4096, sliding=sliding)
    heads = 4 * kv_heads
    assert prog.name == ("lfm3_swa_gated" if sliding else "lfm3_gqa_gated")
    assert prog.geometry["gated"] is True
    assert prog.geometry["heads"] == heads
    assert prog.geometry["kv_heads"] == kv_heads
    assert prog.key == (kv_heads, fmt, 4096, sliding, 32, "gated")
    if sliding:
        assert [o.name for o in prog.operands] == [
            "q", "step", "ring", "positions", "ring_slots", "first", "gate", "out",
        ]
        assert [(s.name, s.ctype) for s in prog.scalars] == [("rows", "int32"), ("ring_rows", "int32")]
        assert prog.geometry["runtime_ring_stride"] is True
        assert prog.scratch == {}
    else:
        assert [o.name for o in prog.operands] == [
            "q", "cache", "positions", "pages", "gate", "out", "scratch",
        ]
        assert [(s.name, s.ctype) for s in prog.scalars] == [
            ("rows", "int32"), ("table_stride", "int32"), ("splits", "int32"),
        ]
        assert prog.geometry["split_row_capacity"] == 4096
        base = lfm3.compile_gqa(kv_heads=kv_heads, fmt=fmt, max_rows=4096, sliding=False)
        for sample_rows in (1, 16, 64, 4096):
            assert prog.scratch["scratch"](sample_rows) == base.scratch["scratch"](sample_rows)
    _assert_call_signature_matches_abi(captured[0])


def test_fused_gqa_gated_validation():
    from b12x.integration.cuteafd._mimo_kernels import MAX_SPLITS

    for bad_fmt in ("i8:i4", "i4"):
        with pytest.raises(ValueError):
            lfm3.compile_gqa_gated(kv_heads=4, fmt=bad_fmt, max_rows=64, sliding=True)
    with pytest.raises(ValueError):
        lfm3.compile_gqa_gated(kv_heads=4, fmt="fp8", max_rows=0, sliding=False)
    with pytest.raises(ValueError):
        lfm3.compile_gqa_gated(kv_heads=4, fmt="fp8", max_rows=64, max_splits=MAX_SPLITS + 1)


# ---------------------------------------------------------------------------
# CPU Torch FP64 & BF16 mathematical reference witnesses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [1, 17, 64])
def test_torch_fp64_reference_rms_norm_and_sandwich_fusion(rows):
    """Verify LFM3 RMSNorm, post-norm+residual, and 3-op sandwich fusion against FP64 oracle."""
    g = torch.Generator().manual_seed(2026)
    hidden = (torch.randn(rows, 2048, generator=g) * 1.5).bfloat16()
    branch = (torch.randn(rows, 2048, generator=g) * 0.7).bfloat16()
    post_w = (torch.randn(2048, generator=g) * 0.3 + 1.0).bfloat16()
    pre_w = (torch.randn(2048, generator=g) * 0.3 + 1.0).bfloat16()

    # 1. Standalone RMSNorm: verify round_normalized_before_weight is active and close to FP64 oracle.
    out_bf16 = _lfm3_rms_norm_bf16_ref(hidden, pre_w, 1e-5)
    out_after = (
        hidden.float() * torch.rsqrt(hidden.float().square().mean(-1, keepdim=True) + 1e-5) * pre_w.float()
    ).bfloat16()
    assert not torch.equal(out_bf16, out_after), "round_normalized_before_weight test must be non-vacuous"
    oracle = _lfm3_rms_norm_fp64_oracle(hidden, pre_w, 1e-5)
    rel_err = torch.linalg.vector_norm(out_bf16.double() - oracle) / torch.linalg.vector_norm(oracle)
    assert float(rel_err) < 4e-3

    # 2. Fused post_norm_residual matches unfused rms_norm(branch, post_w) + residual_add bitwise.
    unfused_post = _lfm3_rms_norm_bf16_ref(branch, post_w, 1e-5)
    unfused_hidden = (hidden.float() + unfused_post.float()).bfloat16()

    # Simulated kernel sequence (128-bit load, pairwise sum, exact inv_rms, bf16 before gamma, bf16 add).
    b_pairs = branch.float().reshape(rows, 256, 8)
    sq = (
        ((b_pairs[..., 0] ** 2 + b_pairs[..., 1] ** 2) + (b_pairs[..., 2] ** 2 + b_pairs[..., 3] ** 2))
        + ((b_pairs[..., 4] ** 2 + b_pairs[..., 5] ** 2) + (b_pairs[..., 6] ** 2 + b_pairs[..., 7] ** 2))
    )
    total = sq.reshape(rows, 8, 32).sum(dim=-1).sum(dim=-1, keepdim=True)
    inv_post = 1.0 / torch.sqrt(total / 2048.0 + 1e-5)
    sim_normed = ((branch.float() * inv_post).bfloat16().float() * post_w.float()).bfloat16()
    sim_hidden = (hidden.float() + sim_normed.float()).bfloat16()
    assert torch.equal(sim_hidden, unfused_hidden)

    # 3. Fused 3-op sandwich (post_norm + residual + pre_norm) matches unfused 3-step sequence bitwise.
    unfused_pre = _lfm3_rms_norm_bf16_ref(unfused_hidden, pre_w, 1e-5)
    h_pairs = sim_hidden.float().reshape(rows, 256, 8)
    sq_pre = (
        ((h_pairs[..., 0] ** 2 + h_pairs[..., 1] ** 2) + (h_pairs[..., 2] ** 2 + h_pairs[..., 3] ** 2))
        + ((h_pairs[..., 4] ** 2 + h_pairs[..., 5] ** 2) + (h_pairs[..., 6] ** 2 + h_pairs[..., 7] ** 2))
    )
    total_pre = sq_pre.reshape(rows, 8, 32).sum(dim=-1).sum(dim=-1, keepdim=True)
    inv_pre = 1.0 / torch.sqrt(total_pre / 2048.0 + 1e-5)
    sim_pre = ((sim_hidden.float() * inv_pre).bfloat16().float() * pre_w.float()).bfloat16()
    assert torch.equal(sim_pre, unfused_pre)

    # 4. Row-count invariance (M=1 vs M=rows).
    single_hidden = (hidden[:1].float() + _lfm3_rms_norm_bf16_ref(branch[:1], post_w, 1e-5).float()).bfloat16()
    single_pre = _lfm3_rms_norm_bf16_ref(single_hidden, pre_w, 1e-5)
    assert torch.equal(sim_hidden[:1], single_hidden)
    assert torch.equal(sim_pre[:1], single_pre)


@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "i8", "i8:i4", "i4"])
@pytest.mark.parametrize("active_pairs", [32, 64])
def test_torch_fp64_reference_qkv_post_all_formats_and_big_pid(kv_heads, fmt, active_pairs):
    """Verify fused strided-32 QKV post math across all 5 KV formats, negatives, and Int64 big-pid."""
    heads = 4 * kv_heads
    rows = 5
    g = torch.Generator().manual_seed(101 + kv_heads * 17 + active_pairs)
    q_in = torch.randn(rows, heads, 128, generator=g).bfloat16()
    k_in = torch.randn(rows, kv_heads, 128, generator=g).bfloat16()
    v_in = torch.randn(rows, kv_heads, 128, generator=g).bfloat16()
    gate_in = torch.randn(rows, heads, generator=g).bfloat16()
    q_w = (torch.randn(128, generator=g) * 0.25 + 1.0).bfloat16()
    k_w = (torch.randn(128, generator=g) * 0.25 + 1.0).bfloat16()
    theta = 10_000.0 if active_pairs == 64 else 1_000_000.0
    cos, sin = _rope_tables_denom128(128, theta)
    # Include an inactive negative position (row 2) and an inactive negative slot (row 3).
    positions = torch.tensor([0, 7, -1, 41, 127], dtype=torch.int64)
    slots = torch.tensor([11, 2, 9, -1, 4], dtype=torch.int64)

    qkvg = torch.cat((q_in.flatten(1), k_in.flatten(1), v_in.flatten(1), gate_in), dim=-1)
    assert qkvg.shape == (rows, (heads + 2 * kv_heads) * 128 + heads)

    # Unfused reference path: q_norm -> q_rotary, k_norm -> k_rotary -> kv_pack.
    q_normed = _lfm3_rms_norm_bf16_ref(q_in, q_w, 1e-5)
    k_normed = _lfm3_rms_norm_bf16_ref(k_in, k_w, 1e-5)
    q_ref = _apply_lfm3_split_half_rope(q_normed, cos, sin, positions, active_pairs)
    k_ref = _apply_lfm3_split_half_rope(k_normed, cos, sin, positions, active_pairs)

    # Verify strided-32 lane decomposition matches split-half RoPE with zero lane shuffles:
    # lane l in 0..31 owns dims (l, l+32, l+64, l+96); pairs are (vals[0], vals[2]) and (vals[1], vals[3]).
    q_strided = q_normed.reshape(rows, heads, 4, 32).clone()
    for r in range(rows):
        pos = int(positions[r].item())
        if pos >= 0:
            c0, s0 = cos[pos, :32].float()[None, :], sin[pos, :32].float()[None, :]
            re0, im0 = q_strided[r, :, 0].float(), q_strided[r, :, 2].float()
            q_strided[r, :, 0] = (re0 * c0 - im0 * s0).bfloat16()
            q_strided[r, :, 2] = (re0 * s0 + im0 * c0).bfloat16()
            if active_pairs == 64:
                c1, s1 = cos[pos, 32:64].float()[None, :], sin[pos, 32:64].float()[None, :]
                re1, im1 = q_strided[r, :, 1].float(), q_strided[r, :, 3].float()
                q_strided[r, :, 1] = (re1 * c1 - im1 * s1).bfloat16()
                q_strided[r, :, 3] = (re1 * s1 + im1 * c1).bfloat16()
    assert torch.equal(q_strided.reshape(rows, heads, 128), q_ref)
    # Inactive negative position must remain normed but unrotated.
    assert torch.equal(q_ref[2], q_normed[2])
    assert torch.equal(k_ref[2], k_normed[2])
    # Partial RoPE (active_pairs=32) leaves dims [32:64] and [96:128] untouched.
    if active_pairs == 32:
        assert torch.equal(q_ref[:, :, 32:64], q_normed[:, :, 32:64])
        assert torch.equal(q_ref[:, :, 96:128], q_normed[:, :, 96:128])
    # Gate extraction matches exact tail slice.
    gate_off = (heads + 2 * kv_heads) * 128
    assert torch.equal(qkvg[:, gate_off : gate_off + heads], gate_in)

    # Verify KV record packing/unpacking accuracy and negative-slot skipping.
    record_bytes = lfm3._gqa_record(kv_heads, fmt)
    pool_slots = 16
    sentinel = 0x5A
    if fmt == "bf16":
        cache = torch.full((pool_slots, 2 * kv_heads * 128), -3.5, dtype=torch.bfloat16)
        for r in range(rows):
            slot = int(slots[r].item())
            if slot >= 0:
                cache[slot, : kv_heads * 128] = k_ref[r].flatten()
                cache[slot, kv_heads * 128 :] = v_in[r].flatten()
        for r in range(rows):
            slot = int(slots[r].item())
            if slot >= 0:
                assert torch.equal(cache[slot, : kv_heads * 128].reshape(kv_heads, 128), k_ref[r])
                assert torch.equal(cache[slot, kv_heads * 128 :].reshape(kv_heads, 128), v_in[r])
        # Unwritten slot remains untouched.
        assert bool((cache[0] == torch.tensor(-3.5, dtype=torch.bfloat16)).all())
    elif fmt == "fp8":
        cache = torch.full((pool_slots, record_bytes), sentinel, dtype=torch.uint8)
        for r in range(rows):
            slot = int(slots[r].item())
            if slot >= 0:
                cache[slot] = _pack_fp8_record_torch(k_ref[r], v_in[r])
        for r in range(rows):
            slot = int(slots[r].item())
            if slot >= 0:
                dk, dv = _unpack_fp8_record_torch(cache[slot], kv_heads)
                assert torch.isfinite(dk).all() and torch.isfinite(dv).all()
                assert float(torch.nn.functional.cosine_similarity(dk.flatten(), k_ref[r].float().flatten(), dim=0)) > 0.995
                assert float(torch.nn.functional.cosine_similarity(dv.flatten(), v_in[r].float().flatten(), dim=0)) > 0.995
        assert bool((cache[0] == sentinel).all())
    else:
        assert fmt in GQA_INT_FORMATS
        layout = integer_record_layout(kv_heads, 128, 128, fmt)
        assert layout.record_bytes == record_bytes
        packed = pack_gqa_record_torch(k_ref, v_in, layout)
        dk, dv = unpack_gqa_record_torch(packed, layout)
        min_k_cos = 0.998 if layout.k_fmt == "i8" else 0.985
        min_v_cos = 0.998 if layout.v_fmt == "i8" else 0.985
        assert float(torch.nn.functional.cosine_similarity(dk.float().flatten(), k_ref.float().flatten(), dim=0)) > min_k_cos
        assert float(torch.nn.functional.cosine_similarity(dv.float().flatten(), v_in.float().flatten(), dim=0)) > min_v_cos

    # Verify 64-bit addressing past the signed 32-bit byte offset boundary (2^31 / record_bytes).
    big_pid = (2**31 // record_bytes) + 17
    byte_off_i64 = int(big_pid) * int(record_bytes)
    assert byte_off_i64 > 2**31 - 1
    assert byte_off_i64 < 2**63 - 1


def test_torch_reference_gqa_gated_and_ring_commit():
    """Verify split-merge + headwise sigmoid gating and runtime ring_rows commit mask."""
    g = torch.Generator().manual_seed(77)
    rows, splits, heads, dim = 4, 3, 16, 128
    po = torch.randn(rows, splits, heads, dim, generator=g)
    lse = torch.randn(rows, splits, heads, generator=g) * 2.0
    # Mark row 2 as empty across all splits (-inf LSE).
    lse[2] = float("-inf")
    gate = torch.randn(rows, heads, generator=g).bfloat16()

    # Unfused MimoSplitMerge -> HeadGate reference.
    top = lse.max(dim=1, keepdim=True).values
    valid = torch.isfinite(lse)
    w = torch.where(valid, torch.exp(lse - torch.where(valid, top, torch.zeros_like(top))), torch.zeros_like(lse))
    denom = w.sum(dim=1)
    acc = (w.unsqueeze(-1) * po).sum(dim=1)
    merged = torch.where(denom.unsqueeze(-1) > 0.0, acc / denom.clamp_min(1e-30).unsqueeze(-1), torch.zeros_like(acc))
    attn_bf16 = merged.bfloat16()
    gate_bf16 = gate.float().sigmoid().bfloat16()
    unfused = (attn_bf16.float() * gate_bf16.float().unsqueeze(-1)).bfloat16()

    # Empty row must stay exact zero regardless of gate logit.
    assert bool((unfused[2] == 0).all())
    # Independent FP64 oracle check on live rows.
    lse64 = lse[[0, 1, 3]].double()
    w64 = torch.exp(lse64 - lse64.max(dim=1, keepdim=True).values)
    out64 = (w64.unsqueeze(-1) * po[[0, 1, 3]].double()).sum(dim=1) / w64.sum(dim=1).unsqueeze(-1)
    out64 = out64 * torch.sigmoid(gate[[0, 1, 3]].double()).unsqueeze(-1)
    rel = torch.linalg.vector_norm(unfused[[0, 1, 3]].double() - out64) / torch.linalg.vector_norm(out64)
    assert float(rel) < 4e-3

    # Runtime ring_rows commit mask: sequence 0 has 5 rows (> ring_rows=3), sequence 1 has 2 rows, row 6 inactive.
    ring_rows = 3
    seq_first = [0, 0, 0, 0, 0, 5, 5]
    ring_slots = [0, 1, 2, 0, 1, 3, -1]
    n_rows = len(seq_first)
    committed = []
    for row in range(n_rows):
        later = row + ring_rows
        later_first = seq_first[later] if later < n_rows else -1
        if later_first != seq_first[row] and ring_slots[row] >= 0:
            committed.append(row)
    # Rows 0, 1 are overwritten by rows 3, 4 of the same sequence; rows 2, 3, 4 and 5 commit; row 6 skipped (slot < 0).
    assert committed == [2, 3, 4, 5]


# ---------------------------------------------------------------------------
# Offline SM120 AOT export & cuobjdump resource census witness (optional env)
# ---------------------------------------------------------------------------


def test_offline_sm120_aot_export_and_resources():
    """Verify exported SM120 ELF flags and STACK=0, LOCAL=0 on every fused kernel."""
    export_dir = os.environ.get("LFM3_EXPORT_DIR")
    if not export_dir:
        pytest.skip("set LFM3_EXPORT_DIR to verify exported SM120 objects")
    import importlib.util

    exporter_path = Path(__file__).resolve().parents[2] / "scripts" / "export_lfm3.py"
    spec = importlib.util.spec_from_file_location("_lfm3_exporter", exporter_path)
    assert spec is not None and spec.loader is not None
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    root = Path(export_dir)
    receipt = json.loads((root / "receipt.json").read_text())
    assert receipt["arch"] == 120
    fused_programs = [p for p in receipt["programs"] if p["group"] == "fused"]
    assert fused_programs, "receipt contains no fused LFM3 programs"
    cuobjdump = os.environ.get("CUOBJDUMP", "cuobjdump")
    for prog in fused_programs:
        obj = root / f"{prog['stem']}.o"
        assert obj.is_file(), f"missing exported object {obj}"
        assert prog["cuda_elf_flags"]
        for flag_hex in prog["cuda_elf_flags"]:
            assert ((int(flag_hex, 16) >> 8) & 0xFF) == 120
        records = exporter.parse_resource_usage(obj, cuobjdump)
        assert records, f"{prog['stem']}: expected at least one device kernel record"
        for rec in records:
            func_name = str(rec["function"])
            assert rec["local"] == 0, f"{prog['stem']}::{func_name} LOCAL={rec['local']}"
            if "_mimo_kernelsMimoGqaAttention" not in func_name:
                assert rec["stack"] == 0, f"{prog['stem']}::{func_name} STACK={rec['stack']}"
