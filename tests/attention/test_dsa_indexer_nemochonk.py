"""NemoChonk NoPE DSA FP8 Indexer tests (H=4 Nano & H=8 Flash, tie-break, alignment, m64==m128, big-pid Int64)."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer.reference import paged_decode_logits_reference
from b12x.preparation import PreparationSession, PreparedCall

ROOT = Path(__file__).resolve().parents[2]
_LOGGED_REF_PATH: str | None = None

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not dsa_indexer.is_supported(),
    reason="requires SM120/SM121 CUDA and b12x dsa_indexer support",
)

PAGE_SIZE = dsa_indexer.PAGED_INDEX_PAGE_SIZE  # 64
HEAD_DIM = dsa_indexer.INDEX_HEAD_DIM  # 128
PAGE_BYTES = PAGE_SIZE * (HEAD_DIM + 4)  # 8448 B


def _candidate_ref_dirs() -> list[Path]:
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
            "families/nemochonk/ops.py. Failing closed."
        ) from exc
    ref_file = getattr(ref_ops, "__file__", "<unknown>")
    if _LOGGED_REF_PATH != ref_file:
        print(f"\n[dsa-indexer-oracle] authoritative reference loaded: {ref_file}")
        _LOGGED_REF_PATH = ref_file
    return ref_ops


def _bf16_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    ua = a.view(torch.int16).to(torch.int32) & 0xFFFF
    ub = b.view(torch.int16).to(torch.int32) & 0xFFFF
    ma = ua & 0x7FFF
    mb = ub & 0x7FFF
    oa = torch.where((ua & 0x8000) != 0, -ma, ma)
    ob = torch.where((ub & 0x8000) != 0, -mb, mb)
    return (oa - ob).abs()


def _e4m3_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.dtype == torch.float8_e4m3fn and b.dtype == torch.float8_e4m3fn
    ua = a.view(torch.uint8).to(torch.int32)
    ub = b.view(torch.uint8).to(torch.int32)
    ma = ua & 0x7F
    mb = ub & 0x7F
    oa = torch.where((ua & 0x80) != 0, -ma, ma)
    ob = torch.where((ub & 0x80) != 0, -mb, mb)
    return (oa - ob).abs()


def _assert_topk_matches_oracle(
    actual: torch.Tensor,
    logits: torch.Tensor,
    topk: int,
    *,
    ref_ops,
    exact_tie_break: bool = True,
) -> None:
    """Verify actual top-k matches exact (score, -id) oracle with zero floating-point slop."""
    expected = ref_ops.stable_topk_indices(logits, topk)
    rows = int(actual.shape[0])
    for r in range(rows):
        act_row = actual[r]
        exp_row = expected[r]
        act_valid = act_row[act_row >= 0]
        exp_valid = exp_row[exp_row >= 0]
        assert act_valid.numel() == exp_valid.numel(), (
            f"row {r}: valid count {act_valid.numel()} != {exp_valid.numel()}"
        )
        if act_valid.numel() == 0:
            continue
        assert torch.unique(act_valid).numel() == act_valid.numel(), f"row {r}: duplicate indices"
        act_set = set(act_valid.tolist())
        exp_set = set(exp_valid.tolist())
        if exact_tie_break:
            assert act_set == exp_set, (
                f"row {r}: exact (score, -id) top-k mismatch: "
                f"extra={sorted(act_set - exp_set)[:8]}, missing={sorted(exp_set - act_set)[:8]}"
            )
        elif act_set != exp_set:
            # Non-tie-breaking route (paged_fused): allow ONLY exact bit-equal boundary ties (0.0 diff).
            row_logits = logits[r]
            kth_score = row_logits[exp_valid[-1]].item()
            for idx in act_set - exp_set:
                assert row_logits[idx].item() == kth_score, (
                    f"row {r}: picked idx {idx} score {row_logits[idx].item()} != exact kth {kth_score}"
                )
            for idx in exp_set - act_set:
                assert row_logits[idx].item() == kth_score, (
                    f"row {r}: dropped idx {idx} score {row_logits[idx].item()} != exact kth {kth_score}"
                )


def test_dsa_indexer_reference_loader_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("NEMOCHONK_REF_ROOT", str(tmp_path / "does_not_exist"))
    with pytest.raises(ImportError, match="NEMOCHONK_REF_ROOT"):
        _load_nemochonk_ops()


@requires_cuda
@pytest.mark.parametrize("dim", [133, 3072, 3075, 5632])
@torch.inference_mode()
def test_nope_layernorm_bf16_oracle_packed_and_scalar(dim: int):
    """A-N5: test BOTH packed (dim % 8 == 0) AND scalar (dim % 8 != 0) LayerNorm within <= 1 BF16 ULP."""
    ref_ops = _load_nemochonk_ops()
    gen = torch.Generator(device="cuda").manual_seed(11 + dim)
    x = torch.randn((17, dim), generator=gen, device="cuda", dtype=torch.bfloat16) * 1.5
    w = torch.randn((dim,), generator=gen, device="cuda", dtype=torch.bfloat16) + 1.0
    b = torch.randn((dim,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.2
    out = dsa_indexer.layernorm_bf16(x, w, b, eps=1e-6)
    ref = ref_ops.layer_norm(x, w, b, eps=1e-6)
    ulp = _bf16_ulp_distance(out, ref)
    assert int(ulp.max().item()) <= 1, f"dim={dim}: max BF16 ULP diff {int(ulp.max().item())} > 1"
    mismatch_frac = float((ulp > 0).float().mean().item())
    assert mismatch_frac <= 0.02, f"dim={dim}: ULP mismatch frac {mismatch_frac:.4f} > 0.02"


@requires_cuda
@pytest.mark.parametrize("num_heads", [4, 8])
@torch.inference_mode()
def test_nope_q_quant_and_k_cache_write_oracle_and_amax_floor(num_heads: int):
    """A-N3 & A-N5: exact FP8 Q/K quant + default 1e-10 amax_floor parity against families.nemochonk.ops."""
    ref_ops = _load_nemochonk_ops()
    gen = torch.Generator(device="cuda").manual_seed(22 + num_heads)
    rows = 135
    q = torch.randn((rows, num_heads, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16) * 1.2
    w = torch.randn((rows, num_heads), generator=gen, device="cuda", dtype=torch.bfloat16)
    q[3, 0].zero_()
    q[4, 0].fill_(1e-12)

    # Default amax_floor = 1e-10 (vLLM DEFAULT_DSA_FP8_INDEXER_Q_AMAX_FLOOR) AND explicit 0.0!
    for af, kwargs in ((1e-10, {}), (0.0, {"amax_floor": 0.0})):
        q_fp8, w_out = dsa_indexer.quantize_nope_q_fp8(q, w, **kwargs)
        q_s, q_inv = ref_ops.ue8m0_pow2_scale_up(q.float().abs().amax(dim=-1), amax_floor=af)
        ref_q_fp8 = (q.float() * q_inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        ref_w_out = w.float() * q_s * ((HEAD_DIM * num_heads) ** -0.5)
        assert torch.equal(q_fp8.view(torch.uint8), ref_q_fp8.view(torch.uint8))
        torch.testing.assert_close(w_out, ref_w_out, atol=1e-6, rtol=1e-6)

    # K LayerNorm + FP8 quant + paged planar cache write (both default 1e-10 and 0.0 floor).
    k_raw = torch.randn((rows, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    # Row 5: exact zero-mean +/-1 vector so LN reduction order is exact -> proves K FP8 bytes bit-exact!
    k_raw[5] = torch.tensor([1.0, -1.0] * (HEAD_DIM // 2), dtype=torch.bfloat16, device="cuda")
    # Row 6: all-zero vector -> tests k_amax_floor=1e-10 scale behavior!
    k_raw[6].zero_()
    kn_w = torch.randn((HEAD_DIM,), generator=gen, device="cuda", dtype=torch.bfloat16) + 1.0
    kn_b = torch.randn((HEAD_DIM,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1
    slots = torch.arange(rows, device="cuda", dtype=torch.int32)
    slots[9] = -1

    for af, kwargs in ((1e-10, {}), (0.0, {"amax_floor": 0.0})):
        cache = torch.full((4, PAGE_BYTES), 0xEE, dtype=torch.uint8, device="cuda")
        dsa_indexer.layernorm_quantize_write_index_k_fp8(
            k_raw, kn_w, kn_b, index_k_cache=cache, slot_mapping=slots, eps=1e-6, **kwargs
        )
        k_normed = ref_ops.layer_norm(k_raw, kn_w, kn_b, eps=1e-6)
        k_s, k_inv = ref_ops.ue8m0_pow2_scale_up(k_normed.float().abs().amax(dim=-1), amax_floor=af)
        ref_k_fp8 = (k_normed.float() * k_inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        total_elems = 0
        diff_elems = 0
        for t in range(rows):
            s = int(slots[t].item())
            if s < 0:
                continue
            p, o = divmod(s, PAGE_SIZE)
            got_k = cache[p, o * HEAD_DIM : (o + 1) * HEAD_DIM].view(torch.float8_e4m3fn)
            got_s = cache[p, PAGE_SIZE * HEAD_DIM + o * 4 : PAGE_SIZE * HEAD_DIM + (o + 1) * 4].view(
                torch.float32
            )[0]
            assert torch.equal(got_s, k_s[t]), f"row {t}: scale mismatch {got_s.item()} != {k_s[t].item()}"
            if t in (5, 6):
                # Exact rows must be 100% bit-exact in FP8 bytes!
                assert torch.equal(got_k.view(torch.uint8), ref_k_fp8[t].view(torch.uint8)), (
                    f"exact row {t} (af={af}): FP8 bytes not bit-exact"
                )
            else:
                ulp = _e4m3_ulp_distance(got_k, ref_k_fp8[t])
                assert int(ulp.max().item()) <= 1, f"row {t}: max E4M3 ULP diff {int(ulp.max().item())} > 1"
                total_elems += int(ulp.numel())
                diff_elems += int((ulp > 0).sum().item())
        assert diff_elems / max(total_elems, 1) < 0.02, f"E4M3 diff frac too high: {diff_elems}/{total_elems}"
        assert (cache[0, 9 * HEAD_DIM : 10 * HEAD_DIM] == 0xEE).all()

    # Invalid amax_floor fails closed.
    for bad_af in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="amax_floor"):
            dsa_indexer.quantize_nope_q_fp8(q, w, amax_floor=bad_af)
        with pytest.raises(ValueError, match="amax_floor"):
            dsa_indexer.layernorm_quantize_write_index_k_fp8(
                k_raw, kn_w, kn_b, index_k_cache=cache, slot_mapping=slots, amax_floor=bad_af
            )


@requires_cuda
@torch.inference_mode()
def test_nope_prep_alignment_guards_zero_rows_and_warm_frozen():
    """A-I3, A-N6, A-N7: misaligned views raise ValueError; rows=0 is a no-op; warm_nope_prep unlocks frozen calls."""
    # 1. Alignment guards
    x_pad = torch.zeros((4, 130), dtype=torch.bfloat16, device="cuda")
    w_pad = torch.ones((130,), dtype=torch.bfloat16, device="cuda")
    b_pad = torch.zeros((130,), dtype=torch.bfloat16, device="cuda")
    x_ok = torch.zeros((4, 128), dtype=torch.bfloat16, device="cuda")
    w_ok = torch.ones((128,), dtype=torch.bfloat16, device="cuda")
    b_ok = torch.zeros((128,), dtype=torch.bfloat16, device="cuda")

    with pytest.raises(ValueError, match="align"):
        dsa_indexer.layernorm_bf16(x_pad[:, 1:129], w_ok, b_ok)
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.layernorm_bf16(x_pad[:, :128], w_ok, b_ok)
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.layernorm_bf16(x_ok, w_pad[1:129], b_ok)
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.layernorm_bf16(x_ok, w_ok, b_pad[1:129])
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.layernorm_bf16(x_ok, w_ok, b_ok, out=x_pad[:, 1:129])

    q_pad = torch.zeros((4, 4, 130), dtype=torch.bfloat16, device="cuda")
    q_ok = torch.zeros((4, 4, 128), dtype=torch.bfloat16, device="cuda")
    qw_ok = torch.ones((4, 4), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.quantize_nope_q_fp8(q_pad[:, :, 1:129], qw_ok)
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.quantize_nope_q_fp8(q_pad[:, :, :128], qw_ok)

    slots_ok = torch.arange(4, dtype=torch.int32, device="cuda")
    cache_ok = torch.zeros((2, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    cache_pad = torch.zeros((2, PAGE_BYTES + 2), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.layernorm_quantize_write_index_k_fp8(
            x_pad[:, 1:129], w_ok, b_ok, index_k_cache=cache_ok, slot_mapping=slots_ok
        )
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.layernorm_quantize_write_index_k_fp8(
            x_pad[:, :128], w_ok, b_ok, index_k_cache=cache_ok, slot_mapping=slots_ok
        )
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.layernorm_quantize_write_index_k_fp8(
            x_ok, w_pad[1:129], b_ok, index_k_cache=cache_ok, slot_mapping=slots_ok
        )
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.layernorm_quantize_write_index_k_fp8(
            x_ok, w_ok, b_ok, index_k_cache=cache_pad[:, 1 : PAGE_BYTES + 1], slot_mapping=slots_ok
        )
    with pytest.raises(ValueError, match="align"):
        dsa_indexer.layernorm_quantize_write_index_k_fp8(
            x_ok, w_ok, b_ok, index_k_cache=cache_pad[:, :PAGE_BYTES], slot_mapping=slots_ok
        )

    # 2. Zero rows (A-N7)
    assert dsa_indexer.layernorm_bf16(x_ok[:0], w_ok, b_ok).shape == (0, 128)
    qf0, wo0 = dsa_indexer.quantize_nope_q_fp8(q_ok[:0], qw_ok[:0])
    assert qf0.shape == (0, 4, 128) and wo0.shape == (0, 4)
    dsa_indexer.layernorm_quantize_write_index_k_fp8(
        x_ok[:0], w_ok, b_ok, index_k_cache=cache_ok, slot_mapping=slots_ok[:0]
    )

    # 3. A-N6: warm_nope_prep allows all 3 helpers to run cleanly under frozen kernel resolution!
    dsa_indexer.clear_caches()
    dsa_indexer.warm_nope_prep(
        hidden_size=128, num_heads=4, weights_dtype=torch.bfloat16, page_size=PAGE_SIZE, slot_dtype=torch.int32, device="cuda"
    )
    with kernel_resolution_guard("frozen"):
        dsa_indexer.layernorm_bf16(x_ok, w_ok, b_ok)
        dsa_indexer.quantize_nope_q_fp8(q_ok, qw_ok)
        dsa_indexer.layernorm_quantize_write_index_k_fp8(
            x_ok, w_ok, b_ok, index_k_cache=cache_ok, slot_mapping=slots_ok
        )
    torch.cuda.synchronize()


@requires_cuda
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("route", ["auto", "paged_fused", "paged_tiled"])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_decode_oracle(num_heads: int, route: str):
    ref_ops = _load_nemochonk_ops()
    gen = torch.Generator(device="cuda").manual_seed(300 + num_heads)
    rows = 4
    seq_lens = [129, 1024, 2500, 4096]
    max_width_pages = 64
    total_pages = sum((s + PAGE_SIZE - 1) // PAGE_SIZE for s in seq_lens) + 4
    perm = torch.randperm(total_pages, generator=gen, device="cuda", dtype=torch.int32)
    page_table = torch.full((rows, max_width_pages), -1, dtype=torch.int32, device="cuda")
    cache = torch.zeros((total_pages, PAGE_BYTES), dtype=torch.uint8, device="cuda")

    kn_w = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    kn_b = torch.zeros((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    cur = 0
    for r, sl in enumerate(seq_lens):
        npages = (sl + PAGE_SIZE - 1) // PAGE_SIZE
        rpages = perm[cur : cur + npages]
        cur += npages
        page_table[r, :npages] = rpages
        k_raw = torch.randn((sl, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
        pos = torch.arange(sl, device="cuda", dtype=torch.int64)
        slots = rpages[pos // PAGE_SIZE].to(torch.int64) * PAGE_SIZE + (pos % PAGE_SIZE)
        dsa_indexer.layernorm_quantize_write_index_k_fp8(
            k_raw, kn_w, kn_b, index_k_cache=cache, slot_mapping=slots, eps=1e-6
        )

    q_raw = torch.randn((rows, num_heads, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    w_raw = torch.randn((rows, num_heads), generator=gen, device="cuda", dtype=torch.bfloat16)
    q_fp8, q_weights = dsa_indexer.quantize_nope_q_fp8(q_raw, w_raw)
    cache_lengths = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    active_width = torch.tensor([max_width_pages * PAGE_SIZE], dtype=torch.int32, device="cuda")
    out_indices = torch.full((rows, 2048), -99, dtype=torch.int32, device="cuda")

    caps = dsa_indexer.Caps(
        device="cuda",
        num_q_heads=num_heads,
        max_q_rows=rows,
        max_page_table_width=max_width_pages,
        topk=2048,
        mode="decode",
        route=route,
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=q_weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_indices,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan.request(name="idx", prepare_call=lambda _state: PreparedCall(run=lambda: None)),))
        specs = dsa_indexer.scratch_specs(plan, device=q_fp8.device)
        scratch = torch.empty(specs[0].shape, dtype=specs[0].dtype, device="cuda")
        binding = dsa_indexer.bind(
            plan,
            scratch=scratch,
            q_fp8=q_fp8,
            query_weights=q_weights,
            index_k_cache=cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=active_width,
            output_indices=out_indices,
        )
        if route in ("auto", "paged_fused"):
            assert binding.runtime.route == "paged_fused"
        dsa_indexer.run(binding)
        torch.cuda.synchronize()

    logits_ref = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=q_weights,
        index_k_cache=cache,
        real_page_table=page_table,
        query_row_to_batch=torch.arange(rows, dtype=torch.int32, device="cuda"),
        seqlens_per_query=cache_lengths,
        page_size=PAGE_SIZE,
    )
    _assert_topk_matches_oracle(
        out_indices, logits_ref, 2048, ref_ops=ref_ops, exact_tie_break=True
    )


@requires_cuda
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("route", ["paged_fused", "paged_tiled"])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_exact_tie_break_lower_key_id_wins(num_heads: int, route: str):
    """A-I1 & A-N4: exact equal scores must break ties deterministically to lower logical key ID
    across multi-CTA split-K chunks for both paged_fused and paged_tiled (plus AOT)."""
    from b12x.integration.cuteafd.nemochonk_attn import compile_nemochonk_index_topk_aot

    ref_ops = _load_nemochonk_ops()
    seq_len = 12000  # >> topk=2048 & spans multiple 512-token split-K chunks + local trims!
    topk = 2048
    width_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    cache = torch.zeros((width_pages, PAGE_BYTES), dtype=torch.uint8, device="cuda")

    # Build keys with two exact score tiers across split-K boundaries:
    # - Row 0: ALL 12000 keys have identical positive score -> MUST select exact {0..2047} ascending!
    # - Row 1: Keys [11500..11999] (500 keys in tail split-K chunks) score strictly higher, while
    #   keys [0..11499] are bit-equal lower-score ties -> MUST select {0..1547} U {11500..11999} ascending!
    k_pattern_lo = torch.tensor([1.0, -1.0] * (HEAD_DIM // 2), dtype=torch.bfloat16, device="cuda")
    k_pattern_hi = torch.tensor([1.0, 1.0, -1.0, -1.0] * (HEAD_DIM // 4), dtype=torch.bfloat16, device="cuda")
    k_raw = k_pattern_lo.unsqueeze(0).repeat(seq_len, 1).contiguous()
    k_raw[11500:] = k_pattern_hi

    kn_w = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    kn_b = torch.zeros((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    slots = torch.arange(seq_len, dtype=torch.int32, device="cuda")
    dsa_indexer.layernorm_quantize_write_index_k_fp8(
        k_raw, kn_w, kn_b, index_k_cache=cache, slot_mapping=slots, eps=1e-6
    )

    q0_vec = torch.tensor([1.0, 0.0, 0.0, -1.0] * (HEAD_DIM // 4), dtype=torch.bfloat16, device="cuda")
    q1_vec = k_pattern_hi.clone()
    q_raw = torch.stack(
        [
            q0_vec.unsqueeze(0).repeat(num_heads, 1),
            q1_vec.unsqueeze(0).repeat(num_heads, 1),
        ],
        dim=0,
    ).contiguous()
    w_raw = torch.ones((2, num_heads), dtype=torch.bfloat16, device="cuda")
    q_fp8, q_weights = dsa_indexer.quantize_nope_q_fp8(q_raw, w_raw)

    page_table = torch.arange(width_pages, dtype=torch.int32, device="cuda").unsqueeze(0).repeat(2, 1).contiguous()
    cache_lengths = torch.tensor([seq_len, seq_len], dtype=torch.int32, device="cuda")
    active_width = torch.tensor([width_pages * PAGE_SIZE], dtype=torch.int32, device="cuda")
    out_indices = torch.full((2, topk), -99, dtype=torch.int32, device="cuda")

    caps = dsa_indexer.Caps(
        device="cuda",
        num_q_heads=num_heads,
        max_q_rows=2,
        max_page_table_width=width_pages,
        topk=topk,
        mode="decode",
        route=route,
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=q_weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_indices,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan.request(name="tie", prepare_call=lambda _s: PreparedCall(run=lambda: None)),))
        specs = dsa_indexer.scratch_specs(plan, device=q_fp8.device)
        scratch = torch.empty(specs[0].shape, dtype=specs[0].dtype, device="cuda")
        dsa_indexer.run(
            dsa_indexer.bind(
                plan,
                scratch=scratch,
                q_fp8=q_fp8,
                query_weights=q_weights,
                index_k_cache=cache,
                page_table=page_table,
                cache_lengths=cache_lengths,
                active_width=active_width,
                output_indices=out_indices,
            )
        )
        torch.cuda.synchronize()

    logits_ref = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=q_weights,
        index_k_cache=cache,
        real_page_table=page_table,
        query_row_to_batch=torch.arange(2, dtype=torch.int32, device="cuda"),
        seqlens_per_query=cache_lengths,
        page_size=PAGE_SIZE,
    )
    # Confirm our test actually created exact bit-equal ties across all 12000 (row 0) and 11500 (row 1) keys!
    assert (logits_ref[0, :seq_len] == logits_ref[0, 0]).all()
    assert (logits_ref[1, :11500] == logits_ref[1, 0]).all()
    assert (logits_ref[1, 11500:seq_len] > logits_ref[1, 0]).all()

    # Exact deterministic lower-key-id + canonical ascending logical order assertions!
    expected_row0 = torch.arange(topk, dtype=torch.int32, device="cuda")
    expected_row1 = torch.cat(
        [
            torch.arange(topk - 500, dtype=torch.int32, device="cuda"),
            torch.arange(11500, 12000, dtype=torch.int32, device="cuda"),
        ]
    )
    assert torch.equal(out_indices[0], expected_row0)
    assert torch.equal(out_indices[1], expected_row1)
    _assert_topk_matches_oracle(out_indices, logits_ref, topk, ref_ops=ref_ops, exact_tie_break=True)

    # Also verify compile_nemochonk_index_topk_aot (narrow-head paged_fused AOT) matches bit-for-bit!
    if route == "paged_fused":
        prog = compile_nemochonk_index_topk_aot(
            num_heads=num_heads,
            max_rows=64,
            max_pages=width_pages,
            mode="decode",
            topk=topk,
            output_index_space="logical",
            live_rows=True,
        )
        assert prog.geometry["route"] == "paged_fused"
        sc_aot = torch.full((prog.scratch_bytes(64)["scratch"],), 0xA5, dtype=torch.uint8, device="cuda")
        q64 = torch.zeros((64, num_heads, HEAD_DIM), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        w64 = torch.zeros((64, num_heads), dtype=torch.float32, device="cuda")
        pt64 = torch.full((64, width_pages), -1, dtype=torch.int32, device="cuda")
        sl64 = torch.zeros((64,), dtype=torch.int32, device="cuda")
        q64[:2], w64[:2], pt64[:2], sl64[:2] = q_fp8, q_weights, page_table, cache_lengths
        out_aot = torch.full((64, topk), -77, dtype=torch.int32, device="cuda")
        live_t = torch.tensor([2], dtype=torch.int32, device="cuda")
        prog.launch(q64, w64, cache, pt64, sl64, out_aot, sc_aot, live_t, scalars=(64, width_pages, width_pages))
        torch.cuda.synchronize()
        assert torch.equal(out_aot[:2], out_indices)
        assert (out_aot[2:] == -77).all()


@requires_cuda
@pytest.mark.parametrize("num_heads", [4, 8])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_prefill_oracle(num_heads: int):
    ref_ops = _load_nemochonk_ops()
    gen = torch.Generator(device="cuda").manual_seed(400 + num_heads)
    rows = 32
    seq_len = 2500
    width_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    cache = torch.zeros((width_pages + 2, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    page_table = (
        torch.arange(width_pages, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .expand(rows, width_pages)
    )
    k_raw = torch.randn((seq_len, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    kn_w = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    kn_b = torch.zeros((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    slots = torch.arange(seq_len, dtype=torch.int32, device="cuda")
    dsa_indexer.layernorm_quantize_write_index_k_fp8(
        k_raw, kn_w, kn_b, index_k_cache=cache, slot_mapping=slots, eps=1e-6
    )

    q_raw = torch.randn((rows, num_heads, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    w_raw = torch.randn((rows, num_heads), generator=gen, device="cuda", dtype=torch.bfloat16)
    q_fp8, q_weights = dsa_indexer.quantize_nope_q_fp8(q_raw, w_raw)
    cache_lengths = torch.arange(seq_len - rows + 1, seq_len + 1, dtype=torch.int32, device="cuda")
    active_width = torch.tensor([width_pages * PAGE_SIZE], dtype=torch.int32, device="cuda")
    out_indices = torch.full((rows, 2048), -99, dtype=torch.int32, device="cuda")

    caps = dsa_indexer.Caps(
        device="cuda",
        num_q_heads=num_heads,
        max_q_rows=rows,
        max_page_table_width=width_pages,
        topk=2048,
        mode="prefill",
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=q_weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_indices,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan.request(name="pf", prepare_call=lambda _state: PreparedCall(run=lambda: None)),))
        specs = dsa_indexer.scratch_specs(plan, device=q_fp8.device)
        scratch = torch.empty(specs[0].shape, dtype=specs[0].dtype, device="cuda")
        binding = dsa_indexer.bind(
            plan,
            scratch=scratch,
            q_fp8=q_fp8,
            query_weights=q_weights,
            index_k_cache=cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=active_width,
            output_indices=out_indices,
        )
        dsa_indexer.run(binding)
        torch.cuda.synchronize()

    logits_ref = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=q_weights,
        index_k_cache=cache,
        real_page_table=page_table[:1].contiguous(),
        query_row_to_batch=torch.zeros((rows,), dtype=torch.int32, device="cuda"),
        seqlens_per_query=cache_lengths,
        page_size=PAGE_SIZE,
    )
    _assert_topk_matches_oracle(out_indices, logits_ref, 2048, ref_ops=ref_ops, exact_tie_break=True)


@requires_cuda
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("route", ["auto", "paged_tiled"])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_m64_equals_m128_and_cuda_graph(num_heads: int, route: str):
    gen = torch.Generator(device="cuda").manual_seed(500 + num_heads)
    seq_len = 2500
    width_pages = 64
    cache = torch.zeros((width_pages + 4, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    kn_w = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    kn_b = torch.zeros((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    k_raw = torch.randn((seq_len, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    dsa_indexer.layernorm_quantize_write_index_k_fp8(
        k_raw,
        kn_w,
        kn_b,
        index_k_cache=cache,
        slot_mapping=torch.arange(seq_len, dtype=torch.int32, device="cuda"),
        eps=1e-6,
    )

    page_table_128 = torch.arange(width_pages, dtype=torch.int32, device="cuda").unsqueeze(0).repeat(128, 1).contiguous()
    q_raw = torch.randn((128, num_heads, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    w_raw = torch.randn((128, num_heads), generator=gen, device="cuda", dtype=torch.bfloat16)
    q_fp8_128, w_128 = dsa_indexer.quantize_nope_q_fp8(q_raw, w_raw)
    cache_lengths_128 = torch.full((128,), seq_len, dtype=torch.int32, device="cuda")
    active_width = torch.tensor([width_pages * PAGE_SIZE], dtype=torch.int32, device="cuda")
    out_64_cap = torch.empty((64, 2048), dtype=torch.int32, device="cuda")
    out_128_cap = torch.empty((128, 2048), dtype=torch.int32, device="cuda")

    caps64 = dsa_indexer.Caps(
        device="cuda",
        num_q_heads=num_heads,
        max_q_rows=64,
        max_page_table_width=width_pages,
        topk=2048,
        mode="decode",
        route=route,
    )
    caps128 = dsa_indexer.Caps(
        device="cuda",
        num_q_heads=num_heads,
        max_q_rows=128,
        max_page_table_width=width_pages,
        topk=2048,
        mode="decode",
        route=route,
    )
    inv64 = dsa_indexer.invocation_from_tensors(
        caps64,
        q_fp8=q_fp8_128[:64],
        query_weights=w_128[:64],
        index_k_cache=cache,
        page_table=page_table_128[:64],
        cache_lengths=cache_lengths_128[:64],
        active_width=active_width,
        output_indices=out_64_cap,
    )
    inv128 = dsa_indexer.invocation_from_tensors(
        caps128,
        q_fp8=q_fp8_128,
        query_weights=w_128,
        index_k_cache=cache,
        page_table=page_table_128,
        cache_lengths=cache_lengths_128,
        active_width=active_width,
        output_indices=out_128_cap,
    )
    p64 = dsa_indexer.plan(caps64, invocation=inv64)
    p128 = dsa_indexer.plan(caps128, invocation=inv128)
    noop = lambda _state: PreparedCall(run=lambda: None)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare(
            (
                p64.request(name="m64", prepare_call=noop),
                p128.request(name="m128", prepare_call=noop),
            )
        )
        s64 = torch.empty(dsa_indexer.scratch_specs(p64, device=q_fp8_128.device)[0].shape, dtype=torch.uint8, device="cuda")
        s128 = torch.empty(dsa_indexer.scratch_specs(p128, device=q_fp8_128.device)[0].shape, dtype=torch.uint8, device="cuda")

        with kernel_resolution_guard("frozen"):
            b128 = dsa_indexer.bind(
                p128,
                scratch=s128,
                q_fp8=q_fp8_128,
                query_weights=w_128,
                index_k_cache=cache,
                page_table=page_table_128,
                cache_lengths=cache_lengths_128,
                active_width=active_width,
                output_indices=out_128_cap,
            )
            if route == "auto":
                assert b128.runtime.route == "paged_fused"
            dsa_indexer.run(b128)
            for live in (1, 4, 16, 64):
                out_sub = torch.empty((live, 2048), dtype=torch.int32, device="cuda")
                dsa_indexer.run(
                    dsa_indexer.bind(
                        p64,
                        scratch=s64,
                        q_fp8=q_fp8_128[:live],
                        query_weights=w_128[:live],
                        index_k_cache=cache,
                        page_table=page_table_128[:live],
                        cache_lengths=cache_lengths_128[:live],
                        active_width=active_width,
                        output_indices=out_sub,
                    )
                )
                assert torch.equal(out_sub, out_128_cap[:live]), (
                    f"DSA indexer m64({live}) != m128[:{live}] for H={num_heads}"
                )

            # CUDA graph replay check with zero replay allocation.
            g_out = torch.empty((16, 2048), dtype=torch.int32, device="cuda")
            g_bind = dsa_indexer.bind(
                p64,
                scratch=s64,
                q_fp8=q_fp8_128[:16],
                query_weights=w_128[:16],
                index_k_cache=cache,
                page_table=page_table_128[:16],
                cache_lengths=cache_lengths_128[:16],
                active_width=active_width,
                output_indices=g_out,
            )
            # Warm prepared graph executable eagerly before capture.
            dsa_indexer.run(g_bind)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dsa_indexer.run(g_bind)
            torch.cuda.synchronize()
            alloc_before = torch.cuda.memory_allocated()
            g_out.fill_(-99)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == alloc_before
            assert torch.equal(g_out, out_128_cap[:16])
            del graph


@requires_cuda
@pytest.mark.parametrize("route", ["paged_fused", "paged_tiled"])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_big_pid_int64_past_2gb(route: str):
    """Mandatory AGENTS.md big-pid test: live index pages parked past 2^31 / 8448."""
    ref_ops = _load_nemochonk_ops()
    live_pages = 40  # 2560 tokens (> topk=2048 so selection actively runs!)
    high_pid = (torch.iinfo(torch.int32).max // PAGE_BYTES) + 29
    num_pages = high_pid + live_pages

    cache = torch.empty((num_pages, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    assert high_pid * cache.stride(0) > torch.iinfo(torch.int32).max
    cache[:live_pages].zero_()

    gen = torch.Generator(device="cuda").manual_seed(777)
    seq_len = live_pages * PAGE_SIZE - 13
    k_raw = torch.randn((seq_len, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    kn_w = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    kn_b = torch.zeros((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    slots = (high_pid * PAGE_SIZE) + torch.arange(seq_len, dtype=torch.int64, device="cuda")
    dsa_indexer.layernorm_quantize_write_index_k_fp8(
        k_raw, kn_w, kn_b, index_k_cache=cache, slot_mapping=slots, eps=1e-6
    )

    rows = 2
    num_heads = 4
    q_raw = torch.randn((rows, num_heads, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    w_raw = torch.randn((rows, num_heads), generator=gen, device="cuda", dtype=torch.bfloat16)
    q_fp8, q_weights = dsa_indexer.quantize_nope_q_fp8(q_raw, w_raw)
    page_table = torch.arange(high_pid, num_pages, dtype=torch.int32, device="cuda").unsqueeze(0).repeat(rows, 1).contiguous()
    cache_lengths = torch.tensor([seq_len, seq_len - 100], dtype=torch.int32, device="cuda")
    active_width = torch.tensor([live_pages * PAGE_SIZE], dtype=torch.int32, device="cuda")
    out_indices = torch.full((rows, 2048), -99, dtype=torch.int32, device="cuda")

    caps = dsa_indexer.Caps(
        device="cuda",
        num_q_heads=num_heads,
        max_q_rows=rows,
        max_page_table_width=live_pages,
        topk=2048,
        mode="decode",
        route=route,
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=q_weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_indices,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan.request(name="bp", prepare_call=lambda _state: PreparedCall(run=lambda: None)),))
        scratch = torch.empty(dsa_indexer.scratch_specs(plan, device=q_fp8.device)[0].shape, dtype=torch.uint8, device="cuda")
        dsa_indexer.run(
            dsa_indexer.bind(
                plan,
                scratch=scratch,
                q_fp8=q_fp8,
                query_weights=q_weights,
                index_k_cache=cache,
                page_table=page_table,
                cache_lengths=cache_lengths,
                active_width=active_width,
                output_indices=out_indices,
            )
        )
        torch.cuda.synchronize()

    tail_cache = cache[high_pid:].contiguous()
    local_pt = torch.arange(live_pages, dtype=torch.int32, device="cuda").unsqueeze(0).repeat(rows, 1).contiguous()
    logits_ref = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=q_weights,
        index_k_cache=tail_cache,
        real_page_table=local_pt,
        query_row_to_batch=torch.arange(rows, dtype=torch.int32, device="cuda"),
        seqlens_per_query=cache_lengths,
        page_size=PAGE_SIZE,
    )
    _assert_topk_matches_oracle(
        out_indices, logits_ref, 2048, ref_ops=ref_ops, exact_tie_break=True
    )
    del cache


@requires_cuda
@pytest.mark.parametrize("num_heads", [4, 8])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_auto_frozen_callable_reuse_c1_to_c128(num_heads: int):
    """Prove one prepared narrow-head auto (paged_fused) callable is reused under frozen resolution
    across C=1,4,8,16,64,128 and varying contexts (<=2048, 8192, 131072), matching AOT bit-for-bit."""
    from b12x.integration.cuteafd.nemochonk_attn import compile_nemochonk_index_topk_aot

    max_pages = 2048  # 128K
    gen = torch.Generator(device="cuda").manual_seed(900 + num_heads)
    cache = torch.empty((max_pages, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    k_fp8 = (
        torch.randn((max_pages, PAGE_SIZE, HEAD_DIM), generator=gen, device="cuda") * 0.5
    ).clamp(-448, 448).to(torch.float8_e4m3fn)
    s_f32 = torch.rand((max_pages, PAGE_SIZE), generator=gen, device="cuda") * 0.5 + 0.5
    cache[:, : PAGE_SIZE * HEAD_DIM] = k_fp8.view(torch.uint8).reshape(max_pages, -1)
    cache[:, PAGE_SIZE * HEAD_DIM :] = s_f32.view(torch.uint8).reshape(max_pages, -1)

    q128 = (
        torch.randn((128, num_heads, HEAD_DIM), generator=gen, device="cuda") * 0.5
    ).clamp(-448, 448).to(torch.float8_e4m3fn)
    w128 = torch.randn((128, num_heads), generator=gen, device="cuda")
    pt128 = (
        torch.arange(max_pages, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .repeat(128, 1)
        .contiguous()
    )
    sl128 = torch.full((128,), max_pages * PAGE_SIZE, dtype=torch.int32, device="cuda")
    aw128 = torch.tensor([max_pages * PAGE_SIZE], dtype=torch.int32, device="cuda")
    out128 = torch.empty((128, 2048), dtype=torch.int32, device="cuda")

    caps = dsa_indexer.Caps(
        device="cuda",
        num_q_heads=num_heads,
        max_q_rows=128,
        max_page_table_width=max_pages,
        topk=2048,
        mode="decode",
        route="auto",
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q128,
        query_weights=w128,
        index_k_cache=cache,
        page_table=pt128,
        cache_lengths=sl128,
        active_width=aw128,
        output_indices=out128,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    prog_aot = compile_nemochonk_index_topk_aot(
        num_heads=num_heads,
        max_rows=128,
        max_pages=max_pages,
        mode="decode",
        topk=2048,
        output_index_space="logical",
        live_rows=True,
    )
    assert prog_aot.geometry["route"] == "paged_fused"
    assert prog_aot.geometry["deterministic"] is True
    assert prog_aot.geometry["runtime_sm_count"] is False
    sc_aot = torch.full(
        (prog_aot.scratch_bytes(128)["scratch"],), 0x5A, dtype=torch.uint8, device="cuda"
    )
    out_aot = torch.empty((128, 2048), dtype=torch.int32, device="cuda")
    live_t = torch.zeros((1,), dtype=torch.int32, device="cuda")

    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan.request(name="frz", prepare_call=lambda _s: PreparedCall(run=lambda: None)),))
        sc = torch.empty(dsa_indexer.scratch_specs(plan, device=q128.device)[0].shape, dtype=torch.uint8, device="cuda")
        with kernel_resolution_guard("frozen"):
            for pages in (32, 128, 2048):
                toks = pages * PAGE_SIZE
                sl_ctx = torch.full((128,), toks, dtype=torch.int32, device="cuda")
                aw_ctx = torch.tensor([toks], dtype=torch.int32, device="cuda")
                pt_ctx = pt128[:, :pages].contiguous()
                b128 = dsa_indexer.bind(
                    plan,
                    scratch=sc,
                    q_fp8=q128,
                    query_weights=w128,
                    index_k_cache=cache,
                    page_table=pt_ctx,
                    cache_lengths=sl_ctx,
                    active_width=aw_ctx,
                    output_indices=out128,
                )
                assert b128.runtime.route == "paged_fused"
                dsa_indexer.run(b128)
                for C in (1, 4, 8, 16, 64, 128):
                    out_c = torch.empty((C, 2048), dtype=torch.int32, device="cuda")
                    dsa_indexer.run(
                        dsa_indexer.bind(
                            plan,
                            scratch=sc,
                            q_fp8=q128[:C],
                            query_weights=w128[:C],
                            index_k_cache=cache,
                            page_table=pt_ctx[:C].contiguous(),
                            cache_lengths=sl_ctx[:C],
                            active_width=aw_ctx,
                            output_indices=out_c,
                        )
                    )
                    live_t.fill_(C)
                    prog_aot.launch(
                        q128,
                        w128,
                        cache,
                        pt128,
                        sl_ctx,
                        out_aot,
                        sc_aot,
                        live_t,
                        scalars=(128, pages, max_pages),
                    )
                    torch.cuda.synchronize()
                    assert torch.equal(out_c, out128[:C]), (
                        f"frozen reuse invariance mismatch H={num_heads} pages={pages} C={C}"
                    )
                    assert torch.equal(out_aot[:C], out128[:C]), (
                        f"AOT vs dsa_indexer auto mismatch H={num_heads} pages={pages} C={C}"
                    )


@requires_cuda
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("output_index_space", ["logical", "physical"])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_output_scores_toggle_both_directions(
    num_heads: int, output_index_space: str
):
    """Review #3359 BLOCKER regression: toggling output_scores between prepare and bind works
    cleanly in BOTH directions under frozen resolution with zero scratch corruption and exact
    bit-for-bit scores/indices (covering seq_len=0, <topk, single-CTA, and multi-CTA rows)."""
    ref_ops = _load_nemochonk_ops()
    gen = torch.Generator(device="cuda").manual_seed(1100 + num_heads + (1 if output_index_space == "physical" else 0))
    topk = 2048
    seq_lens = [0, 129, 320, 6000]
    rows = len(seq_lens)
    max_width_pages = (max(seq_lens) + PAGE_SIZE - 1) // PAGE_SIZE
    total_pages = sum((s + PAGE_SIZE - 1) // PAGE_SIZE for s in seq_lens) + 8
    perm = torch.randperm(total_pages, generator=gen, device="cuda", dtype=torch.int32)
    page_table = torch.full((rows, max_width_pages), -1, dtype=torch.int32, device="cuda")
    cache = torch.zeros((total_pages, PAGE_BYTES), dtype=torch.uint8, device="cuda")

    kn_w = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    kn_b = torch.zeros((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    cur = 0
    for r, sl in enumerate(seq_lens):
        if sl == 0:
            continue
        npages = (sl + PAGE_SIZE - 1) // PAGE_SIZE
        rpages = perm[cur : cur + npages]
        cur += npages
        page_table[r, :npages] = rpages
        k_raw = torch.randn((sl, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
        pos = torch.arange(sl, device="cuda", dtype=torch.int64)
        slots = rpages[pos // PAGE_SIZE].to(torch.int64) * PAGE_SIZE + (pos % PAGE_SIZE)
        dsa_indexer.layernorm_quantize_write_index_k_fp8(
            k_raw, kn_w, kn_b, index_k_cache=cache, slot_mapping=slots, eps=1e-6
        )

    q_raw = torch.randn((rows, num_heads, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    w_raw = torch.randn((rows, num_heads), generator=gen, device="cuda", dtype=torch.bfloat16)
    q_fp8, q_weights = dsa_indexer.quantize_nope_q_fp8(q_raw, w_raw)
    cache_lengths = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    active_width = torch.tensor([max_width_pages * PAGE_SIZE], dtype=torch.int32, device="cuda")

    logits_ref = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=q_weights,
        index_k_cache=cache,
        real_page_table=page_table,
        query_row_to_batch=torch.arange(rows, dtype=torch.int32, device="cuda"),
        seqlens_per_query=cache_lengths,
        page_size=PAGE_SIZE,
    )
    expected_logical = ref_ops.stable_topk_indices(logits_ref, topk)

    def _assert_indices_and_scores(out_i: torch.Tensor, out_s: torch.Tensor | None):
        for r in range(rows):
            exp_valid = expected_logical[r][expected_logical[r] >= 0]
            exp_sorted = torch.sort(exp_valid).values.to(torch.int32)
            if output_index_space == "physical":
                p_col = exp_sorted >> 6
                p_off = exp_sorted & 63
                exp_idx = page_table[r, p_col.long()] * PAGE_SIZE + p_off
            else:
                exp_idx = exp_sorted
            full_exp = torch.full((topk,), -1, dtype=torch.int32, device="cuda")
            full_exp[: exp_idx.numel()] = exp_idx
            assert torch.equal(out_i[r], full_exp), f"row {r} ({output_index_space}): indices mismatch"
            if out_s is not None:
                assert not torch.isnan(out_s[r]).any(), f"row {r}: NaN sentinel left in output_scores"
                assert not (out_s[r] == -999.0).any(), f"row {r}: -999 sentinel left in output_scores"
                if exp_sorted.numel() > 0:
                    exp_scores = logits_ref[r, exp_sorted.long()]
                    torch.testing.assert_close(
                        out_s[r, : exp_sorted.numel()], exp_scores, atol=1e-5, rtol=1e-5
                    )
                if exp_sorted.numel() < topk:
                    assert torch.isneginf(out_s[r, exp_sorted.numel() :]).all(), (
                        f"row {r}: padding scores not -inf"
                    )

    caps = dsa_indexer.Caps(
        device="cuda",
        num_q_heads=num_heads,
        max_q_rows=rows,
        max_page_table_width=max_width_pages,
        topk=topk,
        mode="decode",
        output_index_space=output_index_space,
        route="auto",
    )
    out_i_decl = torch.empty((rows, topk), dtype=torch.int32, device="cuda")
    out_s_decl = torch.empty((rows, topk), dtype=torch.float32, device="cuda")

    # Plan A: prepared WITH output_scores; Plan B: prepared WITHOUT output_scores.
    inv_with_scores = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=q_weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_i_decl,
        output_scores=out_s_decl,
    )
    inv_without_scores = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=q_weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_i_decl,
    )
    plan_with = dsa_indexer.plan(caps, invocation=inv_with_scores)
    plan_without = dsa_indexer.plan(caps, invocation=inv_without_scores)
    noop = lambda _state: PreparedCall(run=lambda: None)

    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare(
            (
                plan_with.request(name="with_scores", prepare_call=noop),
                plan_without.request(name="without_scores", prepare_call=noop),
            )
        )
        sc_with = torch.empty(
            dsa_indexer.scratch_specs(plan_with, device=q_fp8.device)[0].shape,
            dtype=torch.uint8,
            device="cuda",
        )
        sc_without = torch.empty(
            dsa_indexer.scratch_specs(plan_without, device=q_fp8.device)[0].shape,
            dtype=torch.uint8,
            device="cuda",
        )

        with kernel_resolution_guard("frozen"):
            # Direction 1: prepared WITH output_scores, bound WITHOUT output_scores.
            # First run single-CTA row 2 (seq_len=320 <= 512) with sentinel-filled scratch
            # to prove pack_values is NEVER overwritten through the 1x1 dummy alias!
            sc_with.fill_(0x5A)
            out_i_1 = torch.full((1, topk), -77, dtype=torch.int32, device="cuda")
            b_single = dsa_indexer.bind(
                plan_with,
                scratch=sc_with,
                q_fp8=q_fp8[2:3],
                query_weights=q_weights[2:3],
                index_k_cache=cache,
                page_table=page_table[2:3].contiguous(),
                cache_lengths=cache_lengths[2:3],
                active_width=active_width,
                output_indices=out_i_1,
                output_scores=None,
            )
            assert b_single.runtime.route == "paged_fused"
            pack_v_before = b_single.runtime.scratch.get_fused_indexer_scratch(topk=topk)[0].clone()
            dsa_indexer.run(b_single)
            torch.cuda.synchronize()
            pack_v_after = b_single.runtime.scratch.get_fused_indexer_scratch(topk=topk)[0]
            assert torch.equal(pack_v_after, pack_v_before), (
                "pack_values scratch was corrupted when prepared with output_scores and bound without!"
            )

            # Full 4-row batch (empty, <topk, single-CTA, multi-CTA) with output_scores=None.
            out_i_a = torch.full((rows, topk), -77, dtype=torch.int32, device="cuda")
            dsa_indexer.run(
                dsa_indexer.bind(
                    plan_with,
                    scratch=sc_with,
                    q_fp8=q_fp8,
                    query_weights=q_weights,
                    index_k_cache=cache,
                    page_table=page_table,
                    cache_lengths=cache_lengths,
                    active_width=active_width,
                    output_indices=out_i_a,
                    output_scores=None,
                )
            )
            torch.cuda.synchronize()
            _assert_indices_and_scores(out_i_a, None)

            # Same plan_with bound WITH poisoned output_scores -> must still write exact scores.
            out_i_a2 = torch.full((rows, topk), -77, dtype=torch.int32, device="cuda")
            out_s_a2 = torch.full((rows, topk), float("nan"), dtype=torch.float32, device="cuda")
            dsa_indexer.run(
                dsa_indexer.bind(
                    plan_with,
                    scratch=sc_with,
                    q_fp8=q_fp8,
                    query_weights=q_weights,
                    index_k_cache=cache,
                    page_table=page_table,
                    cache_lengths=cache_lengths,
                    active_width=active_width,
                    output_indices=out_i_a2,
                    output_scores=out_s_a2,
                )
            )
            torch.cuda.synchronize()
            _assert_indices_and_scores(out_i_a2, out_s_a2)

            # Direction 2: prepared WITHOUT output_scores, bound WITH poisoned output_scores!
            out_i_b = torch.full((rows, topk), -77, dtype=torch.int32, device="cuda")
            out_s_b = torch.full((rows, topk), -999.0, dtype=torch.float32, device="cuda")
            out_s_b[:, ::2] = float("nan")
            b_rev = dsa_indexer.bind(
                plan_without,
                scratch=sc_without,
                q_fp8=q_fp8,
                query_weights=q_weights,
                index_k_cache=cache,
                page_table=page_table,
                cache_lengths=cache_lengths,
                active_width=active_width,
                output_indices=out_i_b,
                output_scores=out_s_b,
            )
            assert b_rev.runtime.route == "paged_fused"
            dsa_indexer.run(b_rev)
            torch.cuda.synchronize()
            _assert_indices_and_scores(out_i_b, out_s_b)

            # Same plan_without bound WITHOUT output_scores -> must still match exact indices.
            out_i_b2 = torch.full((rows, topk), -77, dtype=torch.int32, device="cuda")
            dsa_indexer.run(
                dsa_indexer.bind(
                    plan_without,
                    scratch=sc_without,
                    q_fp8=q_fp8,
                    query_weights=q_weights,
                    index_k_cache=cache,
                    page_table=page_table,
                    cache_lengths=cache_lengths,
                    active_width=active_width,
                    output_indices=out_i_b2,
                    output_scores=None,
                )
            )
            torch.cuda.synchronize()
            _assert_indices_and_scores(out_i_b2, None)


@requires_cuda
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("route", ["auto", "paged_fused"])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_offset_views_and_stride_validation(num_heads: int, route: str):
    """Review #3359 IMPORTANT regression: validate runtime pointers and page strides against
    frozen launcher assumptions (+1B Q, +4B K cache, non-16B page stride, mismatched stride),
    and verify scalar-Q (+1B) works cleanly when declared at plan time or called directly."""
    from b12x.attention.dsa_indexer.fused_indexer import run_fused_paged_indexer
    from b12x.attention.dsa_indexer.kernel import _split_index_k_cache_runtime_views

    ref_ops = _load_nemochonk_ops()
    gen = torch.Generator(device="cuda").manual_seed(1200 + num_heads)
    rows = 3
    topk = 2048
    seq_lens = [300, 2600, 4096]
    max_width_pages = 64
    total_pages = max_width_pages + 4

    cache = torch.zeros((total_pages, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    kn_w = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    kn_b = torch.zeros((HEAD_DIM,), dtype=torch.bfloat16, device="cuda")
    k_raw = torch.randn((max_width_pages * PAGE_SIZE, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    dsa_indexer.layernorm_quantize_write_index_k_fp8(
        k_raw,
        kn_w,
        kn_b,
        index_k_cache=cache,
        slot_mapping=torch.arange(max_width_pages * PAGE_SIZE, dtype=torch.int32, device="cuda"),
        eps=1e-6,
    )

    q_raw = torch.randn((rows, num_heads, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    w_raw = torch.randn((rows, num_heads), generator=gen, device="cuda", dtype=torch.bfloat16)
    q_fp8, q_weights = dsa_indexer.quantize_nope_q_fp8(q_raw, w_raw)
    page_table = (
        torch.arange(max_width_pages, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .repeat(rows, 1)
        .contiguous()
    )
    cache_lengths = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    active_width = torch.tensor([max_width_pages * PAGE_SIZE], dtype=torch.int32, device="cuda")
    out_indices = torch.empty((rows, topk), dtype=torch.int32, device="cuda")
    out_scores = torch.empty((rows, topk), dtype=torch.float32, device="cuda")

    logits_ref = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=q_weights,
        index_k_cache=cache,
        real_page_table=page_table,
        query_row_to_batch=torch.arange(rows, dtype=torch.int32, device="cuda"),
        seqlens_per_query=cache_lengths,
        page_size=PAGE_SIZE,
    )

    # Build contiguous offset views (separate backing buffers!): +1B Q, +4B Q, +4B K cache,
    # non-16B K stride (8452), and 16B-aligned but mismatched K stride (8464).
    q_nbytes = q_fp8.numel()
    q_backing_1 = torch.zeros((q_nbytes + 32,), dtype=torch.uint8, device="cuda")
    q_off1 = q_backing_1[1 : 1 + q_nbytes].view(rows, num_heads, HEAD_DIM)
    q_off1.copy_(q_fp8.view(torch.uint8))
    q_off1_fp8 = q_off1.view(torch.float8_e4m3fn)
    assert q_off1_fp8.is_contiguous() and q_off1_fp8.data_ptr() % 4 == 1

    q_backing_4 = torch.zeros((q_nbytes + 32,), dtype=torch.uint8, device="cuda")
    q_off4 = q_backing_4[4 : 4 + q_nbytes].view(rows, num_heads, HEAD_DIM)
    q_off4.copy_(q_fp8.view(torch.uint8))
    q_off4_fp8 = q_off4.view(torch.float8_e4m3fn)
    assert q_off4_fp8.is_contiguous() and q_off4_fp8.data_ptr() % 16 == 4

    k_nbytes = cache.numel()
    k_backing = torch.zeros((k_nbytes + 32,), dtype=torch.uint8, device="cuda")
    k_off4 = k_backing[4 : 4 + k_nbytes].view(total_pages, PAGE_BYTES)
    k_off4.copy_(cache)
    assert k_off4.is_contiguous() and k_off4.data_ptr() % 16 == 4

    k_pad4 = torch.zeros((total_pages, PAGE_BYTES + 4), dtype=torch.uint8, device="cuda")
    k_pad4[:, :PAGE_BYTES].copy_(cache)
    k_stride_8452 = k_pad4[:, :PAGE_BYTES]
    assert k_stride_8452.data_ptr() % 16 == 0 and k_stride_8452.stride(0) == PAGE_BYTES + 4

    k_pad16 = torch.zeros((total_pages, PAGE_BYTES + 16), dtype=torch.uint8, device="cuda")
    k_pad16[:, :PAGE_BYTES].copy_(cache)
    k_stride_8464 = k_pad16[:, :PAGE_BYTES]
    assert k_stride_8464.data_ptr() % 16 == 0 and k_stride_8464.stride(0) == PAGE_BYTES + 16

    caps = dsa_indexer.Caps(
        device="cuda",
        num_q_heads=num_heads,
        max_q_rows=rows,
        max_page_table_width=max_width_pages,
        topk=topk,
        mode="decode",
        route=route,
    )
    noop = lambda _state: PreparedCall(run=lambda: None)

    # 1. Prepared with aligned tensors: must reject +1B Q, +4B K, non-16B K stride, and
    #    mismatched K stride BEFORE launch, while accepting +4B Q (valid 4B u32 alignment).
    inv_aligned = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=q_weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_indices,
    )
    plan_aligned = dsa_indexer.plan(caps, invocation=inv_aligned)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan_aligned.request(name="aligned", prepare_call=noop),))
        sc = torch.empty(
            dsa_indexer.scratch_specs(plan_aligned, device=q_fp8.device)[0].shape,
            dtype=torch.uint8,
            device="cuda",
        )
        with kernel_resolution_guard("frozen"):
            with pytest.raises(ValueError, match="4-byte aligned q_fp8"):
                dsa_indexer.run(
                    dsa_indexer.bind(
                        plan_aligned,
                        scratch=sc,
                        q_fp8=q_off1_fp8,
                        query_weights=q_weights,
                        index_k_cache=cache,
                        page_table=page_table,
                        cache_lengths=cache_lengths,
                        active_width=active_width,
                        output_indices=out_indices,
                    )
                )
            with pytest.raises(ValueError, match="16-byte aligned"):
                dsa_indexer.run(
                    dsa_indexer.bind(
                        plan_aligned,
                        scratch=sc,
                        q_fp8=q_fp8,
                        query_weights=q_weights,
                        index_k_cache=k_off4,
                        page_table=page_table,
                        cache_lengths=cache_lengths,
                        active_width=active_width,
                        output_indices=out_indices,
                    )
                )
            with pytest.raises(ValueError, match="16-byte aligned.*stride"):
                dsa_indexer.run(
                    dsa_indexer.bind(
                        plan_aligned,
                        scratch=sc,
                        q_fp8=q_fp8,
                        query_weights=q_weights,
                        index_k_cache=k_stride_8452,
                        page_table=page_table,
                        cache_lengths=cache_lengths,
                        active_width=active_width,
                        output_indices=out_indices,
                    )
                )
            with pytest.raises(ValueError, match="page stride.*retained launcher stride"):
                dsa_indexer.run(
                    dsa_indexer.bind(
                        plan_aligned,
                        scratch=sc,
                        q_fp8=q_fp8,
                        query_weights=q_weights,
                        index_k_cache=k_stride_8464,
                        page_table=page_table,
                        cache_lengths=cache_lengths,
                        active_width=active_width,
                        output_indices=out_indices,
                    )
                )

            # +4B Q satisfies 4-byte ld.global.nc.u32 alignment -> must succeed cleanly!
            out_i_q4 = torch.full((rows, topk), -77, dtype=torch.int32, device="cuda")
            dsa_indexer.run(
                dsa_indexer.bind(
                    plan_aligned,
                    scratch=sc,
                    q_fp8=q_off4_fp8,
                    query_weights=q_weights,
                    index_k_cache=cache,
                    page_table=page_table,
                    cache_lengths=cache_lengths,
                    active_width=active_width,
                    output_indices=out_i_q4,
                )
            )
            torch.cuda.synchronize()
            _assert_topk_matches_oracle(out_i_q4, logits_ref, topk, ref_ops=ref_ops, exact_tie_break=True)

    # 2. Prepared WITH +1B Q declared in invocation_from_tensors -> compiles scalar-Q
    #    (vectorized_q_load=False, assumed_align=1) and matches oracle bit-for-bit!
    inv_q_off1 = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_off1_fp8,
        query_weights=q_weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_indices,
    )
    assert inv_q_off1["operands"]["q_fp8"]["alignment"] == 1
    plan_q_off1 = dsa_indexer.plan(caps, invocation=inv_q_off1)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan_q_off1.request(name="q_off1", prepare_call=noop),))
        sc_q1 = torch.empty(
            dsa_indexer.scratch_specs(plan_q_off1, device=q_fp8.device)[0].shape,
            dtype=torch.uint8,
            device="cuda",
        )
        with kernel_resolution_guard("frozen"):
            out_i_q1 = torch.full((rows, topk), -77, dtype=torch.int32, device="cuda")
            out_s_q1 = torch.full((rows, topk), float("nan"), dtype=torch.float32, device="cuda")
            dsa_indexer.run(
                dsa_indexer.bind(
                    plan_q_off1,
                    scratch=sc_q1,
                    q_fp8=q_off1_fp8,
                    query_weights=q_weights,
                    index_k_cache=cache,
                    page_table=page_table,
                    cache_lengths=cache_lengths,
                    active_width=active_width,
                    output_indices=out_i_q1,
                    output_scores=out_s_q1,
                )
            )
            torch.cuda.synchronize()
            _assert_topk_matches_oracle(out_i_q1, logits_ref, topk, ref_ops=ref_ops, exact_tie_break=True)
            assert not torch.isnan(out_s_q1).any()

    # 3. Prepared WITH +4B K cache or non-16B K stride -> fails closed at prepare time!
    for bad_cache in (k_off4, k_stride_8452):
        inv_bad_k = dsa_indexer.invocation_from_tensors(
            caps,
            q_fp8=q_fp8,
            query_weights=q_weights,
            index_k_cache=bad_cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=active_width,
            output_indices=out_indices,
        )
        plan_bad_k = dsa_indexer.plan(caps, invocation=inv_bad_k)
        with pytest.raises(ValueError, match="16-byte aligned"):
            with PreparationSession(device="cuda", autotune=False) as session:
                session.prepare((plan_bad_k.request(name="bad_k", prepare_call=noop),))

    # 4. Direct run_fused_paged_indexer (unprepared): +1B Q succeeds; +4B K, non-16B K stride,
    #    and +4B (non-8B) merge_state all fail closed with ValueError before launch!
    k_quant_ok, k_scales_ok = _split_index_k_cache_runtime_views(cache)
    idx_direct, val_direct = run_fused_paged_indexer(
        q_bytes=q_off1,
        weights=q_weights,
        k_quant_bytes=k_quant_ok,
        k_scales=k_scales_ok,
        real_page_table=page_table,
        seqlens=cache_lengths,
        num_heads=num_heads,
        topk=topk,
        return_values=True,
    )
    torch.cuda.synchronize()
    _assert_topk_matches_oracle(idx_direct, logits_ref, topk, ref_ops=ref_ops, exact_tie_break=True)
    assert val_direct is not None and not torch.isnan(val_direct).any()

    k_q_off4, k_s_off4 = _split_index_k_cache_runtime_views(k_off4)
    with pytest.raises(ValueError, match="16-byte aligned k_quant_bytes data_ptr"):
        run_fused_paged_indexer(
            q_bytes=q_fp8.view(torch.uint8),
            weights=q_weights,
            k_quant_bytes=k_q_off4,
            k_scales=k_s_off4,
            real_page_table=page_table,
            seqlens=cache_lengths,
            num_heads=num_heads,
            topk=topk,
            return_values=False,
        )

    k_q_8452, k_s_8452 = _split_index_k_cache_runtime_views(k_stride_8452)
    with pytest.raises(ValueError, match="16-byte aligned k_quant_bytes page stride"):
        run_fused_paged_indexer(
            q_bytes=q_fp8.view(torch.uint8),
            weights=q_weights,
            k_quant_bytes=k_q_8452,
            k_scales=k_s_8452,
            real_page_table=page_table,
            seqlens=cache_lengths,
            num_heads=num_heads,
            topk=topk,
            return_values=False,
        )

    bad_state_backing = torch.zeros((rows * 8 + 4,), dtype=torch.int32, device="cuda")
    bad_state = bad_state_backing[1 : 1 + rows * 8]
    assert bad_state.data_ptr() % 8 == 4
    pack_v_ok = torch.empty((256 * topk,), dtype=torch.float32, device="cuda")
    pack_i_ok = torch.empty((256 * topk,), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="8-byte aligned merge_state"):
        run_fused_paged_indexer(
            q_bytes=q_fp8.view(torch.uint8),
            weights=q_weights,
            k_quant_bytes=k_quant_ok,
            k_scales=k_scales_ok,
            real_page_table=page_table,
            seqlens=cache_lengths,
            num_heads=num_heads,
            topk=topk,
            pack_values=pack_v_ok,
            pack_indices=pack_i_ok,
            merge_state=bad_state,
            return_values=False,
        )
    torch.cuda.synchronize()
