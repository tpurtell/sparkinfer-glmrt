"""Oracle, invariance, alignment, Int64-offset, frozen-callable, and CUDA-graph tests for 3-stream Wide Residual.

Validates against the authoritative M0-GPU-verified ``families.nemochonk.ops``
oracle (fail-closed if unavailable; zero inline copy fallback).
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.norm import wide_residual
from b12x.norm.wide_residual import reference
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

ROOT = Path(__file__).resolve().parents[2]
_LOGGED_REF_PATH: str | None = None

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not wide_residual.is_supported(),
    reason="requires SM120/SM121 CUDA and CuTe DSL",
)


# ---------------------------------------------------------------------------
# Authoritative reference oracle loader (fail-closed; zero inline fallback)
# ---------------------------------------------------------------------------

def _candidate_ref_dirs() -> list[Path]:
    """Ordered candidate directories that may contain ``families/nemochonk/ops.py``."""
    cands: list[Path] = []
    for env_key in ("NEMOCHONK_REF_ROOT", "CUTEAFD_PYTHON_PATH"):
        raw = os.environ.get(env_key)
        if raw:
            for item in raw.split(os.pathsep):
                if not item:
                    continue
                p = Path(item)
                cands.append(p)
                cands.append(p / "reference")
    if not os.environ.get("NEMOCHONK_REF_ROOT"):
        cands.extend(
            [
                Path("/workspace/cuteafd/python/reference"),
                ROOT.parent / "cuteafd" / "python" / "reference",
                ROOT.parent.parent / "cuteafd" / "python" / "reference",
                ROOT.parent / "main" / "python" / "reference",
                ROOT.parent / "nemochonk-m0gpu-963" / "python" / "reference",
                ROOT.parent / "nemochonk-ref-963" / "python" / "reference",
            ]
        )
    return cands


def _load_nemochonk_ops():
    """Import authoritative ``families.nemochonk.ops``; fail closed if unavailable."""
    global _LOGGED_REF_PATH

    explicit_root = os.environ.get("NEMOCHONK_REF_ROOT")
    if explicit_root:
        matched = None
        for item in explicit_root.split(os.pathsep):
            if not item:
                continue
            for cand in (Path(item), Path(item) / "reference"):
                if (cand / "families" / "nemochonk" / "ops.py").is_file():
                    matched = cand.resolve()
                    break
            if matched is not None:
                break
        if matched is None:
            raise ImportError(
                f"NEMOCHONK_REF_ROOT={explicit_root!r} does not contain families/nemochonk/ops.py "
                "(failing closed; inline fallback is forbidden)"
            )
        if str(matched) not in sys.path:
            sys.path.insert(0, str(matched))
    else:
        for cand in _candidate_ref_dirs():
            if (cand / "families" / "nemochonk" / "ops.py").is_file():
                resolved = str(cand.resolve())
                if resolved not in sys.path:
                    sys.path.insert(0, resolved)
                break

    try:
        ref_ops = importlib.import_module("families.nemochonk.ops")
    except ImportError as exc:
        raise ImportError(
            "Authoritative families.nemochonk.ops could not be imported. "
            "Set NEMOCHONK_REF_ROOT or CUTEAFD_PYTHON_PATH to a directory containing "
            "families/nemochonk/ops.py (or reference/families/nemochonk/ops.py). "
            "Failing closed — silent fallback is forbidden."
        ) from exc

    ref_file = getattr(ref_ops, "__file__", "<unknown>")
    if _LOGGED_REF_PATH != ref_file:
        print(f"\n[wide-residual-oracle] authoritative reference loaded: {ref_file}")
        _LOGGED_REF_PATH = ref_file
    return ref_ops


# ---------------------------------------------------------------------------
# Precision & ULP helpers
# ---------------------------------------------------------------------------

def _bf16_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 BF16 ULP distance between finite BF16 tensors (-0.0 == +0.0)."""
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    ua = a.view(torch.int16).to(torch.int32) & 0xFFFF
    ub = b.view(torch.int16).to(torch.int32) & 0xFFFF
    ma = ua & 0x7FFF
    mb = ub & 0x7FFF
    oa = torch.where((ua & 0x8000) != 0, -ma, ma)
    ob = torch.where((ub & 0x8000) != 0, -mb, mb)
    return (oa - ob).abs()


def _assert_bf16_within_1ulp(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    max_mismatch_frac: float = 0.02,
    min_cos: float = 0.999999,
    label: str = "",
) -> None:
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all(), f"{label}: non-finite actual"
    assert torch.isfinite(expected).all(), f"{label}: non-finite expected"
    ulp = _bf16_ulp_distance(actual, expected)
    max_ulp = int(ulp.max().item()) if ulp.numel() else 0
    mismatch_frac = float((ulp > 0).float().mean().item()) if ulp.numel() else 0.0
    assert max_ulp <= 1, (
        f"{label}: max BF16 ULP diff {max_ulp} > 1 (mismatch_frac={mismatch_frac:.4f})"
    )
    assert mismatch_frac <= max_mismatch_frac, (
        f"{label}: BF16 ULP mismatch fraction {mismatch_frac:.4f} > {max_mismatch_frac}"
    )
    if expected.numel() > 0 and torch.count_nonzero(expected).item() > 0:
        cos = torch.nn.functional.cosine_similarity(
            actual.double().flatten(), expected.double().flatten(), dim=0
        ).item()
        assert cos >= min_cos, f"{label}: cosine similarity {cos:.9f} < {min_cos}"


def _assert_write_matches_ops(
    actual: torch.Tensor,
    expected_ops: torch.Tensor,
    *,
    label: str = "",
) -> None:
    """Assert wide_residual_write matches authoritative families.nemochonk.ops.

    Our kernel uses explicit ``fma.rn.f32(upd, write, x * ret)`` matching Mistral
    vLLM's ``wide_residual.py:179-183``, whereas ``ops.wide_residual_write`` uses
    PyTorch ``x * ret + upd * write``. Because FMA retains full unrounded product
    precision before addition, >99.95% of BF16 elements are bit-exact and any rare
    1-FP32-ULP FMA-vs-mul+add tie is either <= 1 BF16 ULP or (for near-zero
    cancellation of opposite-sign terms) <= 1e-5 absolute, with cos >= 0.9999999.
    BF16-rounded write coefficients or BF16-rounded ``update + extra_update``
    (W-B1 mutants) fail this gate by >200x.
    """
    assert actual.shape == expected_ops.shape
    assert torch.isfinite(actual).all(), f"{label}: non-finite write output"
    assert torch.isfinite(expected_ops).all(), f"{label}: non-finite expected output"
    if not torch.equal(actual, expected_ops):
        ulp = _bf16_ulp_distance(actual, expected_ops)
        abs_diff = (actual.float() - expected_ops.float()).abs()
        bad = (ulp > 1) & (abs_diff > 1e-5)
        diff_frac = float((actual != expected_ops).float().mean().item())
        cos = float(
            torch.nn.functional.cosine_similarity(
                actual.double().flatten(), expected_ops.double().flatten(), dim=0
            ).item()
        )
        assert int(bad.sum().item()) == 0, (
            f"{label}: {int(bad.sum().item())} elements exceeded both 1 BF16 ULP and 1e-5 abs "
            f"(max_ulp={int(ulp.max().item())}, max_abs={float(abs_diff.max().item()):.3e}, diff_frac={diff_frac:.6f})"
        )
        assert diff_frac <= 5e-4, (
            f"{label}: write diff_frac {diff_frac:.6f} > 5e-4 (cos={cos:.9f})"
        )
        assert cos >= 0.9999999, (
            f"{label}: write cosine {cos:.9f} < 0.9999999 (diff_frac={diff_frac:.6f})"
        )


def _make_inputs(
    rows: int,
    hidden_size: int,
    *,
    streams: int = 3,
    logit_dtype: torch.dtype = torch.float32,
    seed: int = 20261218,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x_streams = (
        torch.randn((rows, streams * hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )
    update = (
        torch.randn((rows, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )
    extra_update = (
        torch.randn((rows, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16)
        * 0.25
    )
    read_logit = torch.randn((streams,), generator=gen, device="cuda", dtype=logit_dtype)
    read_logit2 = torch.randn((streams,), generator=gen, device="cuda", dtype=logit_dtype)
    write_logit = torch.randn((streams,), generator=gen, device="cuda", dtype=logit_dtype)
    retention_logit = torch.randn((streams,), generator=gen, device="cuda", dtype=logit_dtype)
    weight = torch.randn((hidden_size,), generator=gen, device="cuda", dtype=torch.bfloat16) + 1.0
    weight2 = torch.randn((hidden_size,), generator=gen, device="cuda", dtype=torch.bfloat16) + 1.0
    return (
        x_streams,
        update,
        extra_update,
        read_logit,
        read_logit2,
        write_logit,
        retention_logit,
        weight,
        weight2,
    )


# ---------------------------------------------------------------------------
# Fail-closed contract tests (CPU-safe / metadata validation)
# ---------------------------------------------------------------------------

def test_wide_residual_reference_loader_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("NEMOCHONK_REF_ROOT", str(tmp_path / "does_not_exist"))
    with pytest.raises(ImportError, match="NEMOCHONK_REF_ROOT"):
        _load_nemochonk_ops()


@requires_cuda
@pytest.mark.parametrize("bad_hidden", [32, 64, 96, 160])
def test_wide_residual_mxfp8_rejects_hidden_not_divisible_by_128(bad_hidden: int):
    """W-I4: MXFP8 quant must fail closed unless hidden_size % 128 == 0 (matches vLLM wide_residual.py:532)."""
    caps = wide_residual.Caps(device="cuda", hidden_size=bad_hidden, streams=3)
    with pytest.raises(ValueError, match="128"):
        wide_residual.plan(
            caps,
            invocation=FrozenMapping({"operation": "read_norm", "quantize": True, "store_scale_mma": True}),
        )
    with pytest.raises(ValueError, match="128"):
        wide_residual.plan(
            caps,
            invocation=FrozenMapping(
                {"operation": "read_norm", "dual_read": True, "quantize2": True, "store_scale_rows2": True}
            ),
        )
    x = torch.zeros((4, 3 * bad_hidden), dtype=torch.bfloat16, device="cuda")
    rl = torch.zeros((3,), dtype=torch.float32, device="cuda")
    w = torch.ones((bad_hidden,), dtype=torch.bfloat16, device="cuda")
    q = torch.empty((4, bad_hidden), dtype=torch.float8_e4m3fn, device="cuda")
    with pytest.raises(ValueError, match="128"):
        wide_residual.read_norm(x, rl, w, q=q)


# ---------------------------------------------------------------------------
# Authoritative oracle parity & negative controls (W-B1, W-I1)
# ---------------------------------------------------------------------------

@requires_cuda
@pytest.mark.parametrize("hidden_size", [3072, 5632])
@pytest.mark.parametrize("rows", [1, 4, 16, 64, 128, 2048])
@pytest.mark.parametrize("logit_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_wide_residual_read_norm_and_write_oracle_vs_nemochonk_ops(
    hidden_size: int, rows: int, logit_dtype: torch.dtype
):
    ref_ops = _load_nemochonk_ops()
    (
        x_streams,
        update,
        extra_update,
        read_logit,
        read_logit2,
        write_logit,
        retention_logit,
        weight,
        weight2,
    ) = _make_inputs(rows, hidden_size, logit_dtype=logit_dtype)

    # 1. Single read_norm vs authoritative ops.wide_residual_read_normed (<= 1 BF16 ULP!)
    out = wide_residual.read_norm(x_streams, read_logit, weight, eps=1e-5)
    ref_out = ref_ops.wide_residual_read_normed(x_streams, read_logit, weight, 1e-5, 3)
    assert torch.count_nonzero(out).item() > 0
    _assert_bf16_within_1ulp(out, ref_out, label=f"read_norm D={hidden_size} R={rows}")

    # 2. Dual read_norm (mixer + shortcut_moe pre-attention read)
    out1, out2 = wide_residual.read_norm(
        x_streams,
        read_logit,
        weight,
        eps=1e-5,
        read_logit2=read_logit2,
        norm_weight2=weight2,
        eps2=1e-5,
    )
    ref_out2 = ref_ops.wide_residual_read_normed(x_streams, read_logit2, weight2, 1e-5, 3)
    assert torch.equal(out1, out)
    _assert_bf16_within_1ulp(out2, ref_out2, label=f"read_norm2 D={hidden_size} R={rows}")

    # 3. Standalone write (out-of-place, in-place, and with FP32 extra_update)
    new_s = wide_residual.write(x_streams, update, write_logit, retention_logit, max_forget=0.1)
    ref_s = ref_ops.wide_residual_write(x_streams, update, write_logit, retention_logit, 0.1, 3)
    assert torch.equal(
        reference.wide_residual_write_ref(x_streams, update, write_logit, retention_logit, 0.1, 3),
        ref_s,
    )
    _assert_write_matches_ops(new_s, ref_s, label=f"write D={hidden_size} R={rows}")

    inplace_s = x_streams.clone()
    wide_residual.write(
        inplace_s, update, write_logit, retention_logit, max_forget=0.1, out_streams=inplace_s
    )
    assert torch.equal(inplace_s, new_s)

    new_s_ext = wide_residual.write(
        x_streams,
        update,
        write_logit,
        retention_logit,
        max_forget=0.1,
        extra_update=extra_update,
    )
    # Match model.py:1014-1017: sum routed + shared in FP32 before wide_residual_write.
    ref_s_ext = ref_ops.wide_residual_write(
        x_streams, update.float() + extra_update.float(), write_logit, retention_logit, 0.1, 3
    )
    assert torch.equal(
        reference.wide_residual_write_ref(
            x_streams, update, write_logit, retention_logit, 0.1, 3, extra_update=extra_update
        ),
        ref_s_ext,
    )
    _assert_write_matches_ops(new_s_ext, ref_s_ext, label=f"write_extra D={hidden_size} R={rows}")

    # 4. Fused write_read_norm (both out-of-place AND in-place out_streams=streams) bit-exact vs write + read_norm!
    fused_s, fused_o1, fused_o2 = wide_residual.write_read_norm(
        x_streams,
        update,
        write_logit,
        retention_logit,
        read_logit,
        weight,
        max_forget=0.1,
        eps=1e-5,
        extra_update=extra_update,
        read_logit2=read_logit2,
        norm_weight2=weight2,
        eps2=1e-5,
    )
    seq_o1, seq_o2 = wide_residual.read_norm(
        new_s_ext,
        read_logit,
        weight,
        eps=1e-5,
        read_logit2=read_logit2,
        norm_weight2=weight2,
        eps2=1e-5,
    )
    assert torch.equal(fused_s, new_s_ext)
    assert torch.equal(fused_o1, seq_o1)
    assert torch.equal(fused_o2, seq_o2)

    # Fused in-place check (W-N3)
    inplace_fused = x_streams.clone()
    _, ip_o1, ip_o2 = wide_residual.write_read_norm(
        inplace_fused,
        update,
        write_logit,
        retention_logit,
        read_logit,
        weight,
        max_forget=0.1,
        eps=1e-5,
        extra_update=extra_update,
        out_streams=inplace_fused,
        read_logit2=read_logit2,
        norm_weight2=weight2,
        eps2=1e-5,
    )
    assert torch.equal(inplace_fused, fused_s)
    assert torch.equal(ip_o1, fused_o1)
    assert torch.equal(ip_o2, fused_o2)


@requires_cuda
@torch.inference_mode()
def test_wide_residual_oracle_gates_catch_b1_and_missing_mix_rounding():
    """W-I1 negative controls: prove our tight gates catch W-B1 BF16 rounding bugs & skipped mix rounding."""
    ref_ops = _load_nemochonk_ops()
    x, u, e, rl, _, wl, retl, w, _ = _make_inputs(32, 3072, seed=2026)

    # Reference outputs from authoritative ops.py
    ref_write = ref_ops.wide_residual_write(x, u.float() + e.float(), wl, retl, 0.1, 3)
    ref_read = ref_ops.wide_residual_read_normed(x, rl, w, 1e-5, 3)

    # Mutant 1 (old W-B1 bug part A): rounding write_s / ret_s to BF16 before FMA
    res = x.unflatten(-1, (3, -1))
    w_bf16 = (2.0 * torch.sigmoid(wl.float())).to(torch.bfloat16).float().view(1, 3, 1)
    r_bf16 = (1.0 - 0.1 * torch.sigmoid(-retl.float())).to(torch.bfloat16).float().view(1, 3, 1)
    mut_coeff = (res.float() * r_bf16 + (u.float() + e.float()).unsqueeze(-2) * w_bf16).to(torch.bfloat16).flatten(-2)
    with pytest.raises(AssertionError):
        _assert_write_matches_ops(mut_coeff, ref_write, label="mutant_bf16_coeff")

    # Mutant 2 (old W-B1 bug part B): rounding update + extra_update to BF16 before FMA
    u_bf16 = (u.float() + e.float()).to(torch.bfloat16)
    mut_upd = ref_ops.wide_residual_write(x, u_bf16, wl, retl, 0.1, 3)
    with pytest.raises(AssertionError):
        _assert_write_matches_ops(mut_upd, ref_write, label="mutant_bf16_update_sum")

    # Mutant 3: skipping the mandatory BF16 round of `mix` before RMSNorm
    factors = torch.sigmoid(rl.float()).to(torch.bfloat16).float()
    mix_fp32 = torch.einsum("s,...sd->...d", factors, res.float())  # NOT cast to BF16!
    mut_no_mix_round = ref_ops.rms_norm(mix_fp32, w, 1e-5)
    with pytest.raises(AssertionError):
        _assert_bf16_within_1ulp(
            mut_no_mix_round, ref_read, max_mismatch_frac=0.02, label="mutant_no_mix_round"
        )


@requires_cuda
@pytest.mark.parametrize("hidden_size", [3072, 5632])
@pytest.mark.parametrize("rows", [1, 17, 64, 128, 129])
@torch.inference_mode()
def test_wide_residual_fused_mxfp8_quant_vs_nemochonk_ops(hidden_size: int, rows: int):
    ref_ops = _load_nemochonk_ops()
    x_streams, update, _, read_logit, read_logit2, write_logit, retention_logit, weight, weight2 = (
        _make_inputs(rows, hidden_size)
    )
    groups = hidden_size // 32
    m_tiles = (rows + 127) // 128
    k_tiles = (groups + 3) // 4
    mma_nbytes = m_tiles * k_tiles * 512

    out1 = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device="cuda")
    q1 = torch.empty((rows, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
    sr1 = torch.empty((rows, groups), dtype=torch.uint8, device="cuda")
    smma1 = torch.full((mma_nbytes,), 0xA5, dtype=torch.uint8, device="cuda")

    out2 = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device="cuda")
    q2 = torch.empty((rows, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
    sr2 = torch.empty((rows, groups), dtype=torch.uint8, device="cuda")
    smma2 = torch.full((mma_nbytes,), 0x5A, dtype=torch.uint8, device="cuda")

    wide_residual.write_read_norm(
        x_streams,
        update,
        write_logit,
        retention_logit,
        read_logit,
        weight,
        max_forget=0.1,
        eps=1e-5,
        out=out1,
        q=q1,
        scale_rows=sr1,
        scale_mma=smma1,
        read_logit2=read_logit2,
        norm_weight2=weight2,
        eps2=1e-5,
        out2=out2,
        q2=q2,
        scale_rows2=sr2,
        scale_mma2=smma2,
    )

    # Compare linear MXFP8 directly against authoritative families.nemochonk.ops.quantize_activations_mxfp8!
    ops_q1, ops_sr1 = ref_ops.quantize_activations_mxfp8(out1)
    ops_q2, ops_sr2 = ref_ops.quantize_activations_mxfp8(out2)
    ref_q1, ref_sr1, ref_smma1 = reference.quantize_activations_mxfp8_ref(out1)
    ref_q2, ref_sr2, ref_smma2 = reference.quantize_activations_mxfp8_ref(out2)

    assert torch.equal(sr1, ops_sr1)
    assert torch.equal(sr1, ref_sr1)
    assert torch.equal(smma1, ref_smma1)
    assert torch.equal(q1.view(torch.uint8), ops_q1.view(torch.uint8))
    assert torch.equal(q1.view(torch.uint8), ref_q1.view(torch.uint8))
    assert torch.equal(sr2, ops_sr2)
    assert torch.equal(sr2, ref_sr2)
    assert torch.equal(smma2, ref_smma2)
    assert torch.equal(q2.view(torch.uint8), ops_q2.view(torch.uint8))
    assert torch.equal(q2.view(torch.uint8), ref_q2.view(torch.uint8))


# ---------------------------------------------------------------------------
# Edge cases: scalar path (hidden % 8 != 0), S != 3, rows=0, overflow inf (W-N1, W-N3)
# ---------------------------------------------------------------------------

@requires_cuda
@pytest.mark.parametrize("hidden_size,streams", [(133, 3), (256, 2), (256, 4), (133, 4)])
@torch.inference_mode()
def test_wide_residual_scalar_non_multiple_of_8_and_general_streams(hidden_size: int, streams: int):
    ref_ops = _load_nemochonk_ops()
    x, u, e, rl1, rl2, wl, retl, w1, w2 = _make_inputs(19, hidden_size, streams=streams, seed=314)

    new_s = wide_residual.write(x, u, wl, retl, max_forget=0.1, extra_update=e)
    ref_s = ref_ops.wide_residual_write(x, u.float() + e.float(), wl, retl, 0.1, streams)
    _assert_write_matches_ops(new_s, ref_s, label=f"scalar_write D={hidden_size} S={streams}")

    o1, o2 = wide_residual.read_norm(x, rl1, w1, eps=1e-5, read_logit2=rl2, norm_weight2=w2, eps2=1e-5)
    _assert_bf16_within_1ulp(
        o1, ref_ops.wide_residual_read_normed(x, rl1, w1, 1e-5, streams), label="scalar_read1"
    )
    _assert_bf16_within_1ulp(
        o2, ref_ops.wide_residual_read_normed(x, rl2, w2, 1e-5, streams), label="scalar_read2"
    )

    fs, fo1, fo2 = wide_residual.write_read_norm(
        x, u, wl, retl, rl1, w1, max_forget=0.1, eps=1e-5, extra_update=e, read_logit2=rl2, norm_weight2=w2, eps2=1e-5
    )
    assert torch.equal(fs, new_s)
    so1, so2 = wide_residual.read_norm(new_s, rl1, w1, eps=1e-5, read_logit2=rl2, norm_weight2=w2, eps2=1e-5)
    assert torch.equal(fo1, so1)
    assert torch.equal(fo2, so2)


@requires_cuda
@torch.inference_mode()
def test_wide_residual_zero_rows_and_overflow_inf_consistency():
    """W-N1 & W-N3: rows=0 early return AND IEEE inf consistency across packed & scalar paths."""
    # 1. Zero rows (eager + planned)
    hidden = 256
    x0 = torch.empty((0, 3 * hidden), dtype=torch.bfloat16, device="cuda")
    u0 = torch.empty((0, hidden), dtype=torch.bfloat16, device="cuda")
    rl = torch.zeros((3,), dtype=torch.float32, device="cuda")
    wl = torch.zeros((3,), dtype=torch.float32, device="cuda")
    retl = torch.zeros((3,), dtype=torch.float32, device="cuda")
    w = torch.ones((hidden,), dtype=torch.bfloat16, device="cuda")

    ws0 = wide_residual.write(x0, u0, wl, retl)
    assert ws0.shape == (0, 3 * hidden)
    rn0 = wide_residual.read_norm(x0, rl, w)
    assert rn0.shape == (0, hidden)
    fs0, fo0 = wide_residual.write_read_norm(x0, u0, wl, retl, rl, w)
    assert fs0.shape == (0, 3 * hidden) and fo0.shape == (0, hidden)

    # 2. Overflow -> IEEE +inf (NOT saturated BF16 max) on BOTH packed (D=256) and scalar (D=133)!
    big = torch.finfo(torch.bfloat16).max
    for d in (256, 133):
        x_ov = torch.full((2, 3 * d), big, dtype=torch.bfloat16, device="cuda")
        u_ov = torch.full((2, d), big, dtype=torch.bfloat16, device="cuda")
        wl_pos = torch.full((3,), 10.0, dtype=torch.float32, device="cuda")
        retl_pos = torch.full((3,), 10.0, dtype=torch.float32, device="cuda")
        out_ov = wide_residual.write(x_ov, u_ov, wl_pos, retl_pos, max_forget=0.1)
        assert torch.isposinf(out_ov).all(), f"D={d}: expected IEEE +inf on BF16 overflow, got {out_ov[0, :4]}"


# ---------------------------------------------------------------------------
# Fail-closed alignment guards (W-I3)
# ---------------------------------------------------------------------------

@requires_cuda
@torch.inference_mode()
def test_wide_residual_alignment_guards_fail_closed():
    """W-I3: misaligned data_ptr or row stride must raise ValueError instead of faulting CUDA."""
    rows, hidden, streams = 4, 128, 3
    x_pad = torch.zeros((rows, streams * hidden + 2), dtype=torch.bfloat16, device="cuda")
    u_pad = torch.zeros((rows, hidden + 2), dtype=torch.bfloat16, device="cuda")
    w_pad = torch.ones((hidden + 2,), dtype=torch.bfloat16, device="cuda")
    q_pad_1d = torch.zeros((rows * hidden + 1,), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    q_bad_ptr = q_pad_1d[1:].view(rows, hidden)

    x_ok = torch.zeros((rows, streams * hidden), dtype=torch.bfloat16, device="cuda")
    u_ok = torch.zeros((rows, hidden), dtype=torch.bfloat16, device="cuda")
    w_ok = torch.ones((hidden,), dtype=torch.bfloat16, device="cuda")
    rl = torch.zeros((streams,), dtype=torch.float32, device="cuda")
    wl = torch.zeros((streams,), dtype=torch.float32, device="cuda")
    retl = torch.zeros((streams,), dtype=torch.float32, device="cuda")

    # Misaligned ptr (offset by 1 bf16 = 2 bytes) and misaligned row stride (stride % 8 != 0)
    x_bad_ptr = x_pad[:, 1 : streams * hidden + 1]
    x_bad_stride = x_pad[:, : streams * hidden]  # stride(0) = 386, % 8 == 2
    u_bad_ptr = u_pad[:, 1 : hidden + 1]
    u_bad_stride = u_pad[:, :hidden]
    w_bad_ptr = w_pad[1 : hidden + 1]

    with pytest.raises(ValueError, match="aligned"):
        wide_residual.write(x_bad_ptr, u_ok, wl, retl)
    with pytest.raises(ValueError, match="aligned"):
        wide_residual.write(x_bad_stride, u_ok, wl, retl)
    with pytest.raises(ValueError, match="aligned"):
        wide_residual.write(x_ok, u_bad_ptr, wl, retl)
    with pytest.raises(ValueError, match="aligned"):
        wide_residual.write(x_ok, u_bad_stride, wl, retl)
    with pytest.raises(ValueError, match="aligned"):
        wide_residual.write(x_ok, u_ok, wl, retl, extra_update=u_bad_ptr)
    with pytest.raises(ValueError, match="aligned"):
        wide_residual.write(x_ok, u_ok, wl, retl, out_streams=x_bad_ptr)
    with pytest.raises(ValueError, match="aligned"):
        wide_residual.read_norm(x_ok, rl, w_bad_ptr)
    with pytest.raises(ValueError, match="aligned"):
        wide_residual.read_norm(x_ok, rl, w_ok, out=u_bad_ptr)
    with pytest.raises(ValueError, match="aligned"):
        wide_residual.read_norm(x_ok, rl, w_ok, out=u_bad_stride)
    with pytest.raises(ValueError, match="aligned"):
        wide_residual.read_norm(
            x_ok, rl, w_ok, read_logit2=rl, norm_weight2=w_bad_ptr
        )
    with pytest.raises(ValueError, match="aligned"):
        wide_residual.read_norm(x_ok, rl, w_ok, q=q_bad_ptr)
    # Verify CUDA context stayed completely healthy after all rejections.
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Big row-offset Int64 addressing past 2^31 bytes (W-N3)
# ---------------------------------------------------------------------------

@requires_cuda
@torch.inference_mode()
def test_wide_residual_big_row_offset_int64_past_2gb():
    """W-N3: row byte offset > 2^31 must use 64-bit Int64 addressing cleanly."""
    ref_ops = _load_nemochonk_ops()
    hidden = 5632
    streams = 3
    width = streams * hidden
    # Stride in bf16 elements: (1 << 30) + 64 -> byte stride = 2^31 + 128 > INT32_MAX, 16B aligned!
    big_stride_elems = (1 << 30) + 64
    total_elems = big_stride_elems + width
    backing = torch.empty((total_elems,), dtype=torch.bfloat16, device="cuda")
    strided_streams = torch.as_strided(backing, size=(2, width), stride=(big_stride_elems, 1))
    assert strided_streams.stride(0) * strided_streams.element_size() > torch.iinfo(torch.int32).max

    x2, u2, e2, rl1, _, wl, retl, w1, _ = _make_inputs(2, hidden, streams=streams, seed=919)
    strided_streams[0].copy_(x2[0])
    strided_streams[1].copy_(x2[1])

    out_backing = torch.empty((total_elems,), dtype=torch.bfloat16, device="cuda")
    out_strided = torch.as_strided(out_backing, size=(2, width), stride=(big_stride_elems, 1))

    _, out_norm = wide_residual.write_read_norm(
        strided_streams,
        u2,
        wl,
        retl,
        rl1,
        w1,
        max_forget=0.1,
        eps=1e-5,
        extra_update=e2,
        out_streams=out_strided,
    )
    torch.cuda.synchronize()

    ref_s = ref_ops.wide_residual_write(x2, u2.float() + e2.float(), wl, retl, 0.1, streams)
    ref_n = ref_ops.wide_residual_read_normed(ref_s, rl1, w1, 1e-5, streams)
    got_s = torch.stack([out_strided[0], out_strided[1]], dim=0)
    _assert_write_matches_ops(got_s, ref_s, label="big_offset_write")
    _assert_bf16_within_1ulp(out_norm, ref_n, label="big_offset_read_norm")
    del backing, out_backing


# ---------------------------------------------------------------------------
# Batch invariance, frozen resolution, and m128 device live_rows CUDA graphs (W-I2, W-N4)
# ---------------------------------------------------------------------------

@requires_cuda
@pytest.mark.parametrize("hidden_size", [3072, 5632])
@torch.inference_mode()
def test_wide_residual_batch_invariance_frozen_callable_and_m128_live_rows_cuda_graph(hidden_size: int):
    x_all, u_all, e_all, rl1, rl2, wl, retl, w1, w2 = _make_inputs(128, hidden_size, seed=77)
    caps = wide_residual.Caps(device="cuda", hidden_size=hidden_size, streams=3)

    p_read = wide_residual.plan(
        caps,
        invocation=FrozenMapping({"operation": "read_norm", "dual_read": True}),
    )
    p_wr = wide_residual.plan(
        caps,
        invocation=FrozenMapping(
            {
                "operation": "write_read_norm",
                "dual_read": True,
                "has_extra_update": True,
                "quantize": True,
                "store_scale_rows": True,
                "store_scale_mma": True,
            }
        ),
    )
    p_write_graph = wide_residual.plan(
        caps,
        invocation=FrozenMapping(
            {"operation": "write", "has_extra_update": True, "has_live_rows": True}
        ),
    )
    p_read_graph = wide_residual.plan(
        caps,
        invocation=FrozenMapping(
            {"operation": "read_norm", "dual_read": True, "has_live_rows": True}
        ),
    )
    p_wr_graph = wide_residual.plan(
        caps,
        invocation=FrozenMapping(
            {
                "operation": "write_read_norm",
                "dual_read": True,
                "has_extra_update": True,
                "quantize": True,
                "store_scale_rows": True,
                "store_scale_mma": True,
                "has_live_rows": True,
            }
        ),
    )
    noop = lambda _state: PreparedCall(run=lambda: None)
    reqs = (
        p_read.request(name="read", prepare_call=noop),
        p_wr.request(name="wr", prepare_call=noop),
        p_write_graph.request(name="w_graph", prepare_call=noop),
        p_read_graph.request(name="r_graph", prepare_call=noop),
        p_wr_graph.request(name="wr_graph", prepare_call=noop),
    )

    groups = hidden_size // 32
    k_tiles = (groups + 3) // 4
    smma_128_bytes = 1 * k_tiles * 512

    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare(reqs)

        # Verify mismatched live_rows presence fails closed.
        dummy_live = torch.tensor([16], dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="live_rows"):
            wide_residual.read_norm(
                x_all[:16], rl1, w1, read_logit2=rl2, norm_weight2=w2, live_rows=dummy_live, plan=p_read
            )
        with pytest.raises(ValueError, match="live_rows"):
            wide_residual.read_norm(
                x_all[:16], rl1, w1, read_logit2=rl2, norm_weight2=w2, plan=p_read_graph
            )

        with kernel_resolution_guard("frozen"):
            ref_s128 = torch.empty_like(x_all)
            ref_o1_128 = torch.empty((128, hidden_size), dtype=torch.bfloat16, device="cuda")
            ref_o2_128 = torch.empty((128, hidden_size), dtype=torch.bfloat16, device="cuda")
            ref_q1_128 = torch.empty((128, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
            ref_sr1_128 = torch.empty((128, groups), dtype=torch.uint8, device="cuda")
            ref_smma1_128 = torch.full((smma_128_bytes,), 0xA5, dtype=torch.uint8, device="cuda")
            wide_residual.write_read_norm(
                x_all, u_all, wl, retl, rl1, w1,
                extra_update=e_all, out_streams=ref_s128, out=ref_o1_128,
                q=ref_q1_128, scale_rows=ref_sr1_128, scale_mma=ref_smma1_128,
                read_logit2=rl2, norm_weight2=w2, out2=ref_o2_128, plan=p_wr,
            )

            # Host live-row invariance loop (including exact ssmma1 verification per W-N4!)
            for live_rows in (1, 4, 16, 64, 128):
                o1, o2 = wide_residual.read_norm(
                    x_all[:live_rows], rl1, w1, read_logit2=rl2, norm_weight2=w2, plan=p_read
                )
                if live_rows == 1:
                    base_r1, base_r2 = o1.clone(), o2.clone()
                assert torch.equal(o1[:1], base_r1)
                assert torch.equal(o2[:1], base_r2)

                ns = torch.empty_like(x_all[:live_rows])
                oo1 = torch.empty((live_rows, hidden_size), dtype=torch.bfloat16, device="cuda")
                oo2 = torch.empty((live_rows, hidden_size), dtype=torch.bfloat16, device="cuda")
                qq1 = torch.empty((live_rows, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
                ssr1 = torch.empty((live_rows, groups), dtype=torch.uint8, device="cuda")
                ssmma1 = torch.full((smma_128_bytes,), 0xA5, dtype=torch.uint8, device="cuda")
                wide_residual.write_read_norm(
                    x_all[:live_rows], u_all[:live_rows], wl, retl, rl1, w1,
                    extra_update=e_all[:live_rows], out_streams=ns, out=oo1,
                    q=qq1, scale_rows=ssr1, scale_mma=ssmma1,
                    read_logit2=rl2, norm_weight2=w2, out2=oo2, plan=p_wr,
                )
                _, _, exp_smma = reference.quantize_activations_mxfp8_ref(oo1)
                assert torch.equal(ns, ref_s128[:live_rows])
                assert torch.equal(oo1, ref_o1_128[:live_rows])
                assert torch.equal(oo2, ref_o2_128[:live_rows])
                assert torch.equal(qq1.view(torch.uint8), ref_q1_128[:live_rows].view(torch.uint8))
                assert torch.equal(ssr1, ref_sr1_128[:live_rows])
                assert torch.equal(ssmma1, exp_smma)

            # W-I2: Capture m128 CUDA graphs with device live_rows and replay across (0, 1, 4, 17, 64, 96, 128)!
            g_live = torch.tensor([16], dtype=torch.int32, device="cuda")
            g_x = x_all.clone()
            g_u = u_all.clone()
            g_e = e_all.clone()
            g_ns = torch.empty_like(g_x)
            g_w_only = torch.empty_like(g_x)
            g_r1_only = torch.empty((128, hidden_size), dtype=torch.bfloat16, device="cuda")
            g_r2_only = torch.empty((128, hidden_size), dtype=torch.bfloat16, device="cuda")
            g_o1 = torch.empty((128, hidden_size), dtype=torch.bfloat16, device="cuda")
            g_o2 = torch.empty((128, hidden_size), dtype=torch.bfloat16, device="cuda")
            g_q1 = torch.empty((128, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
            g_sr1 = torch.empty((128, groups), dtype=torch.uint8, device="cuda")
            g_smma1 = torch.full((smma_128_bytes,), 0xA5, dtype=torch.uint8, device="cuda")

            ref_r1_128, ref_r2_128 = wide_residual.read_norm(
                x_all, rl1, w1, read_logit2=rl2, norm_weight2=w2, plan=p_read
            )

            # Warm prepared graph executables eagerly before capture (loads CUDA libraries outside stream capture).
            wide_residual.write(
                g_x, g_u, wl, retl, extra_update=g_e, out_streams=g_w_only, live_rows=g_live, plan=p_write_graph
            )
            wide_residual.read_norm(
                g_x, rl1, w1, out=g_r1_only, read_logit2=rl2, norm_weight2=w2, out2=g_r2_only,
                live_rows=g_live, plan=p_read_graph,
            )
            wide_residual.write_read_norm(
                g_x, g_u, wl, retl, rl1, w1,
                extra_update=g_e, out_streams=g_ns, out=g_o1,
                q=g_q1, scale_rows=g_sr1, scale_mma=g_smma1,
                read_logit2=rl2, norm_weight2=w2, out2=g_o2,
                live_rows=g_live, plan=p_wr_graph,
            )
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                wide_residual.write(
                    g_x, g_u, wl, retl, extra_update=g_e, out_streams=g_w_only, live_rows=g_live, plan=p_write_graph
                )
                wide_residual.read_norm(
                    g_x, rl1, w1, out=g_r1_only, read_logit2=rl2, norm_weight2=w2, out2=g_r2_only,
                    live_rows=g_live, plan=p_read_graph,
                )
                wide_residual.write_read_norm(
                    g_x, g_u, wl, retl, rl1, w1,
                    extra_update=g_e, out_streams=g_ns, out=g_o1,
                    q=g_q1, scale_rows=g_sr1, scale_mma=g_smma1,
                    read_logit2=rl2, norm_weight2=w2, out2=g_o2,
                    live_rows=g_live, plan=p_wr_graph,
                )
            torch.cuda.synchronize()

            for replay_live in (0, 1, 4, 17, 64, 96, 128):
                # Copy valid prefix and poison OOB input tail with NaNs!
                g_x.fill_(float("nan"))
                g_u.fill_(float("nan"))
                g_e.fill_(float("nan"))
                if replay_live > 0:
                    g_x[:replay_live].copy_(x_all[:replay_live])
                    g_u[:replay_live].copy_(u_all[:replay_live])
                    g_e[:replay_live].copy_(e_all[:replay_live])

                # Fill all outputs with sentinels to verify OOB tails stay untouched!
                g_w_only.fill_(float("nan"))
                g_r1_only.fill_(float("nan"))
                g_r2_only.fill_(float("nan"))
                g_ns.fill_(float("nan"))
                g_o1.fill_(float("nan"))
                g_o2.fill_(float("nan"))
                g_q1.view(torch.uint8).fill_(0x5A)
                g_sr1.fill_(0x5A)
                g_smma1.fill_(0xA5)
                g_live.fill_(replay_live)
                torch.cuda.synchronize()

                alloc_before = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == alloc_before

                if replay_live > 0:
                    assert torch.equal(g_w_only[:replay_live], ref_s128[:replay_live])
                    assert torch.equal(g_r1_only[:replay_live], ref_r1_128[:replay_live])
                    assert torch.equal(g_r2_only[:replay_live], ref_r2_128[:replay_live])
                    assert torch.equal(g_ns[:replay_live], ref_s128[:replay_live])
                    assert torch.equal(g_o1[:replay_live], ref_o1_128[:replay_live])
                    assert torch.equal(g_o2[:replay_live], ref_o2_128[:replay_live])
                    assert torch.equal(
                        g_q1[:replay_live].view(torch.uint8), ref_q1_128[:replay_live].view(torch.uint8)
                    )
                    assert torch.equal(g_sr1[:replay_live], ref_sr1_128[:replay_live])
                    _, _, exp_smma_live = reference.quantize_activations_mxfp8_ref(ref_o1_128[:replay_live])
                    assert torch.equal(g_smma1, exp_smma_live)
                else:
                    # live=0 -> padded_live=0 -> scale_mma untouched!
                    assert (g_smma1 == 0xA5).all()

                if replay_live < 128:
                    assert torch.isnan(g_w_only[replay_live:]).all()
                    assert torch.isnan(g_r1_only[replay_live:]).all()
                    assert torch.isnan(g_r2_only[replay_live:]).all()
                    assert torch.isnan(g_ns[replay_live:]).all()
                    assert torch.isnan(g_o1[replay_live:]).all()
                    assert torch.isnan(g_o2[replay_live:]).all()
                    assert (g_q1[replay_live:].view(torch.uint8) == 0x5A).all()
                    assert (g_sr1[replay_live:] == 0x5A).all()
            del graph
