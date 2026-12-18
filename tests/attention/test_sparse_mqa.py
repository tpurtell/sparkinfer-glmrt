"""Oracle, negative-control, alignment, m64==m128, big-pid Int64, frozen-callable, and CUDA-graph tests for Sparse MQA."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import sparse_mqa
from b12x.attention.sparse_mqa import reference
from b12x.preparation import PreparationSession, PreparedCall

ROOT = Path(__file__).resolve().parents[2]
_LOGGED_REF_PATH: str | None = None

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not sparse_mqa.is_supported(),
    reason="requires SM120/SM121 CUDA and CuTe DSL",
)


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
        print(f"\n[sparse-mqa-oracle] authoritative reference loaded: {ref_file}")
        _LOGGED_REF_PATH = ref_file
    return ref_ops


def _assert_mqa_row_parity(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    min_cos: float = 0.9999,
    max_rel_l2: float = 1.5e-2,
    label: str = "",
) -> None:
    """Per-row cosine and relative-L2 gate so long rows cannot hide behind short rows."""
    assert actual.shape == ref.shape
    assert torch.isfinite(actual).all(), f"{label}: non-finite actual"
    assert torch.isfinite(ref).all(), f"{label}: non-finite ref"
    rows = int(actual.shape[0])
    for r in range(rows):
        a = actual[r].float().flatten()
        b = ref[r].float().flatten()
        b_norm = float(b.norm().item())
        if b_norm == 0.0:
            assert (a == 0.0).all(), f"{label} row {r}: expected exact zero output"
            continue
        cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
        rel_l2 = float((a - b).norm().item() / b_norm)
        assert cos >= min_cos, f"{label} row {r}: cosine {cos:.6f} < {min_cos} (rel_l2={rel_l2:.5f})"
        assert rel_l2 <= max_rel_l2, f"{label} row {r}: rel_l2 {rel_l2:.5f} > {max_rel_l2} (cos={cos:.6f})"


def _populate_paged_kv(
    *,
    num_reqs: int,
    seq_lens: list[int],
    kv_format: str,
    page_size: int = 64,
    kv_std: float = 1.0,
    seed: int = 20261218,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    max_blocks = max((s + page_size - 1) // page_size for s in seq_lens)
    total_pages = sum((s + page_size - 1) // page_size for s in seq_lens) + 4
    perm = torch.randperm(total_pages, generator=gen, device="cuda", dtype=torch.int32)
    block_table = torch.full((num_reqs, max_blocks), -1, dtype=torch.int32, device="cuda")

    if kv_format == "bf16":
        kv_cache = torch.zeros((total_pages, page_size, 512), dtype=torch.bfloat16, device="cuda")
    else:
        kv_cache = torch.zeros((total_pages, page_size, 528), dtype=torch.uint8, device="cuda")

    raw_ks: list[torch.Tensor] = []
    raw_vs: list[torch.Tensor] = []
    page_cursor = 0
    for r, sl in enumerate(seq_lens):
        n_pages = (sl + page_size - 1) // page_size
        req_pages = perm[page_cursor : page_cursor + n_pages]
        page_cursor += n_pages
        block_table[r, :n_pages] = req_pages
        k_req = torch.randn((sl, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * kv_std
        v_req = torch.randn((sl, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * kv_std
        raw_ks.append(k_req)
        raw_vs.append(v_req)
        tok_pos = torch.arange(sl, device="cuda", dtype=torch.int64)
        p_ids = req_pages[tok_pos // page_size].to(torch.int64)
        slots = p_ids * page_size + (tok_pos % page_size)
        if kv_format == "bf16":
            sparse_mqa.write_bf16_kv_cache(k_req, v_req, kv_cache, slots)
        else:
            sparse_mqa.write_fp8_kv_cache(k_req, v_req, kv_cache, slots)
    return kv_cache, block_table, raw_ks, raw_vs


def test_sparse_mqa_is_supported_rejects_cpu():
    """A-N2: is_supported must inspect device capability rather than ignoring device."""
    assert not sparse_mqa.is_supported("cpu")


@requires_cuda
@torch.inference_mode()
def test_fp8_kv_writer_matches_nemochonk_ops_bit_exact():
    ref_ops = _load_nemochonk_ops()
    gen = torch.Generator(device="cuda").manual_seed(42)
    num_tokens = 195
    page_size = 64
    num_pages = 8
    k = torch.randn((num_tokens, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.5
    v = torch.randn((num_tokens, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 1.5
    k[7].zero_()
    v[7].zero_()
    slot_mapping = torch.arange(num_tokens, device="cuda", dtype=torch.int32)
    slot_mapping[11] = -1
    slot_mapping[53] = -1

    kv_cache = torch.full((num_pages, page_size, 528), 0xCC, dtype=torch.uint8, device="cuda")
    sparse_mqa.write_fp8_kv_cache(k, v, kv_cache, slot_mapping, scale_floor=0.0)

    ref_rows = ref_ops.quantize_fp8_kv_rows(k, v, scale_floor=0.0)
    assert torch.equal(ref_rows, reference.quantize_fp8_kv_rows_ref(k, v, scale_floor=0.0))
    for t in range(num_tokens):
        s = int(slot_mapping[t].item())
        if s < 0:
            continue
        p, o = divmod(s, page_size)
        assert torch.equal(kv_cache[p, o], ref_rows[t]), f"mismatch at token {t}"
    assert (kv_cache[0, 11] == 0xCC).all()
    assert (kv_cache[0, 53] == 0xCC).all()

    # Non-zero scale_floor matches ops.py bit-for-bit on all-zero row too.
    kv_cache_sf = torch.full((num_pages, page_size, 528), 0xCC, dtype=torch.uint8, device="cuda")
    sparse_mqa.write_fp8_kv_cache(k, v, kv_cache_sf, slot_mapping, scale_floor=1e-6)
    ref_rows_sf = ref_ops.quantize_fp8_kv_rows(k, v, scale_floor=1e-6)
    assert torch.equal(kv_cache_sf[0, 7], ref_rows_sf[7])

    # A-N7: invalid scale_floor must fail closed.
    for bad_sf in (-1e-5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="scale_floor"):
            sparse_mqa.write_fp8_kv_cache(k, v, kv_cache, slot_mapping, scale_floor=bad_sf)


@requires_cuda
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "num_q_heads,mode,num_splits,tile_n",
    [
        (4, "decode", 8, 64),
        (8, "decode", 8, 64),
        (8, "prefill", 1, 64),
        (16, "decode", 8, 64),
        (16, "prefill", 1, 64),
        (16, "decode", 4, 32),
        (24, "decode", 8, 64),
        (32, "decode", 8, 64),
        (32, "prefill", 1, 64),
        (32, "decode", 4, 32),
    ],
)
@torch.inference_mode()
def test_sparse_mqa_oracle_high_signal_padded_and_empty_rows(
    kv_format: str, num_q_heads: int, mode: str, num_splits: int, tile_n: int
):
    """A-I1 & A-N7: high-signal QK logits (std ~ 2.5 nats), per-row cos>=0.9999 + rel_l2, tile_n=32/64, H=4/8/16/24/32."""
    ref_ops = _load_nemochonk_ops()
    seq_lens = [37, 256, 2300, 4096]
    kv_cache, block_table, raw_ks, raw_vs = _populate_paged_kv(
        num_reqs=4, seq_lens=seq_lens, kv_format=kv_format, kv_std=1.0, seed=101
    )
    rows = 6
    topk = 2048
    gen = torch.Generator(device="cuda").manual_seed(202)
    # Scale Q by 2.5 with K std=1.0 -> logit std = sqrt(256) * 2.5 * 1.0 / 16 = 2.5 nats (sharp non-uniform softmax!).
    q = torch.randn((rows, num_q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.5
    request_ids = torch.tensor([0, 1, 2, 3, 2, 0], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([37, 256, 2300, 4096, 1500, 37], dtype=torch.int32, device="cuda")
    topk_indices = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
    topk_indices[0, :37] = torch.arange(37, dtype=torch.int32, device="cuda")
    topk_indices[1, 0:64] = torch.arange(0, 64, dtype=torch.int32, device="cuda")
    topk_indices[1, 512:576] = torch.arange(64, 128, dtype=torch.int32, device="cuda")
    topk_indices[1, 1500:1564] = torch.arange(128, 192, dtype=torch.int32, device="cuda")
    topk_indices[2] = torch.randperm(2300, generator=gen, device="cuda", dtype=torch.int32)[:topk]
    topk_indices[3] = torch.randperm(4096, generator=gen, device="cuda", dtype=torch.int32)[:topk]
    topk_indices[4, :100] = torch.arange(1450, 1550, dtype=torch.int32, device="cuda")
    out = torch.full((rows, num_q_heads, 256), float("nan"), dtype=torch.bfloat16, device="cuda")
    lse = torch.full((rows, num_q_heads), float("nan"), dtype=torch.float32, device="cuda")

    caps = sparse_mqa.Caps(
        device="cuda",
        num_q_heads=num_q_heads,
        max_q_rows=16,
        kv_format=kv_format,
        mode=mode,
        selection_mode="sparse",
        topk=topk,
        num_splits=num_splits,
        tile_n=tile_n,
        store_lse=True,
    )
    plan = sparse_mqa.plan(caps)
    req = plan.request(name="mqa", prepare_call=lambda _state: PreparedCall(run=lambda: None))
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((req,))
        specs = sparse_mqa.scratch_specs(plan, device=q.device)
        scratch = (
            torch.empty(specs[0].shape, dtype=specs[0].dtype, device="cuda")
            if specs
            else None
        )
        binding = sparse_mqa.bind(
            plan,
            q=q,
            kv_cache=kv_cache,
            block_table=block_table,
            request_ids=request_ids,
            topk_indices=topk_indices,
            cache_seqlens=cache_seqlens,
            scratch=scratch,
            output=out,
            lse_out=lse,
            sm_scale=1.0 / 16.0,
        )
        sparse_mqa.run(binding)
        torch.cuda.synchronize()

    ref = reference.paged_sparse_mqa_reference(
        q=q,
        kv_cache=kv_cache,
        block_table=block_table,
        request_ids=request_ids,
        topk_indices=topk_indices,
        cache_seqlens=cache_seqlens,
        kv_format=kv_format,
        selection_mode="sparse",
        sm_scale=1.0 / 16.0,
    )
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[:5]).item() > 0
    assert (out[5] == 0).all()
    assert torch.isposinf(lse[5]).all()
    assert torch.isfinite(lse[:5]).all()
    _assert_mqa_row_parity(
        out,
        ref,
        min_cos=0.9999,
        max_rel_l2=1.5e-2,
        label=f"sparse_{kv_format}_H{num_q_heads}_{mode}_tn{tile_n}",
    )

    # Cross-check row 3 (full N=2048) directly against authoritative families.nemochonk.ops.sparse_mqa_attention!
    if kv_format == "bf16":
        k_ops, v_ops = raw_ks[3], raw_vs[3]
    else:
        k_ops, v_ops = ref_ops.dequantize_fp8_kv_rows(
            ref_ops.quantize_fp8_kv_rows(raw_ks[3], raw_vs[3]), out_dtype=torch.float32
        )
    ref_ops_row3 = ref_ops.sparse_mqa_attention(
        q[3:4], k_ops, v_ops, topk_indices[3:4], sm_scale=1.0 / 16.0
    )
    _assert_mqa_row_parity(
        out[3:4],
        ref_ops_row3,
        min_cos=0.9999,
        max_rel_l2=1.5e-2,
        label=f"sparse_{kv_format}_vs_ops_row3",
    )


@requires_cuda
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@torch.inference_mode()
def test_sparse_mqa_negative_controls_at_production_topk_2048(kv_format: str):
    """A-I1: prove our per-row oracle gate catches uniform-QK, 2x sm_scale, and dropped K1/sk1 bugs at N=2048."""
    seq_lens = [4096]
    kv_cache, block_table, raw_ks, _ = _populate_paged_kv(
        num_reqs=1, seq_lens=seq_lens, kv_format=kv_format, kv_std=1.0, seed=515
    )
    gen = torch.Generator(device="cuda").manual_seed(616)
    rows, num_q_heads, topk = 2, 16, 2048
    q = torch.randn((rows, num_q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.5
    request_ids = torch.zeros((rows,), dtype=torch.int32, device="cuda")
    cache_seqlens = torch.full((rows,), 4096, dtype=torch.int32, device="cuda")
    topk_indices = torch.stack(
        [
            torch.randperm(4096, generator=gen, device="cuda", dtype=torch.int32)[:topk],
            torch.randperm(4096, generator=gen, device="cuda", dtype=torch.int32)[:topk],
        ],
        dim=0,
    )

    # Confirm genuinely sharp, non-flat softmax logits (std >= 2.0 nats).
    sample_logits = torch.matmul(q[0].float(), raw_ks[0][topk_indices[0].long()].float().T) * (1.0 / 16.0)
    assert float(sample_logits.std().item()) >= 2.0
    assert float(torch.softmax(sample_logits, dim=-1).max(dim=-1).values.mean().item()) > 0.05

    ref = reference.paged_sparse_mqa_reference(
        q=q,
        kv_cache=kv_cache,
        block_table=block_table,
        request_ids=request_ids,
        topk_indices=topk_indices,
        cache_seqlens=cache_seqlens,
        kv_format=kv_format,
        selection_mode="sparse",
        sm_scale=1.0 / 16.0,
    )

    # Positive check: real kernel passes.
    out_ok = torch.empty_like(q)
    caps = sparse_mqa.Caps(
        device="cuda", num_q_heads=num_q_heads, max_q_rows=rows, kv_format=kv_format, mode="decode", topk=topk
    )
    plan = sparse_mqa.plan(caps)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan.request(name="neg", prepare_call=lambda _s: PreparedCall(run=lambda: None)),))
        scratch = torch.empty(sparse_mqa.scratch_specs(plan)[0].shape, dtype=torch.uint8, device="cuda")
        sparse_mqa.run(
            sparse_mqa.bind(
                plan, q=q, kv_cache=kv_cache, block_table=block_table, request_ids=request_ids,
                topk_indices=topk_indices, cache_seqlens=cache_seqlens, scratch=scratch, output=out_ok,
                sm_scale=1.0 / 16.0,
            )
        )
        _assert_mqa_row_parity(out_ok, ref, min_cos=0.9999, max_rel_l2=1.5e-2, label=f"pos_{kv_format}")

        # Negative control 1: uniform attention (sm_scale = 0.0 -> ignores QK completely) MUST FAIL!
        out_unif = torch.empty_like(q)
        sparse_mqa.run(
            sparse_mqa.bind(
                plan, q=q, kv_cache=kv_cache, block_table=block_table, request_ids=request_ids,
                topk_indices=topk_indices, cache_seqlens=cache_seqlens, scratch=scratch, output=out_unif,
                sm_scale=0.0,
            )
        )
        with pytest.raises(AssertionError):
            _assert_mqa_row_parity(out_unif, ref, min_cos=0.9999, max_rel_l2=1.5e-2, label="neg_uniform")

        # Negative control 2: wrong sm_scale (2x scale) MUST FAIL!
        out_2x = torch.empty_like(q)
        sparse_mqa.run(
            sparse_mqa.bind(
                plan, q=q, kv_cache=kv_cache, block_table=block_table, request_ids=request_ids,
                topk_indices=topk_indices, cache_seqlens=cache_seqlens, scratch=scratch, output=out_2x,
                sm_scale=2.0 / 16.0,
            )
        )
        with pytest.raises(AssertionError):
            _assert_mqa_row_parity(out_2x, ref, min_cos=0.9999, max_rel_l2=1.5e-2, label="neg_2x_scale")

        # Negative control 3: dropped second K-half (zeroed K1 / sk1=0) MUST FAIL!
        kv_drop_k1 = kv_cache.clone()
        if kv_format == "bf16":
            kv_drop_k1[:, :, 128:256].zero_()
        else:
            # Zero sk1 (bytes 516..520) to simulate a broken second-half scale/offset path!
            kv_drop_k1[:, :, 516:520].zero_()
        out_drop_k1 = torch.empty_like(q)
        sparse_mqa.run(
            sparse_mqa.bind(
                plan, q=q, kv_cache=kv_drop_k1, block_table=block_table, request_ids=request_ids,
                topk_indices=topk_indices, cache_seqlens=cache_seqlens, scratch=scratch, output=out_drop_k1,
                sm_scale=1.0 / 16.0,
            )
        )
        with pytest.raises(AssertionError):
            _assert_mqa_row_parity(out_drop_k1, ref, min_cos=0.9999, max_rel_l2=1.5e-2, label="neg_drop_k1")


@requires_cuda
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@pytest.mark.parametrize("topk", [100, 333])
@torch.inference_mode()
def test_sparse_mqa_non_multiple_of_64_topk_and_zero_rows(kv_format: str, topk: int):
    """A-N7: topk not divisible by 64 AND rows=0 early returns."""
    kv_cache, block_table, _, _ = _populate_paged_kv(
        num_reqs=2, seq_lens=[600, 600], kv_format=kv_format, kv_std=1.0, seed=717
    )
    gen = torch.Generator(device="cuda").manual_seed(818)
    rows, num_q_heads = 2, 16
    q = torch.randn((rows, num_q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.5
    request_ids = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([600, 600], dtype=torch.int32, device="cuda")
    topk_indices = torch.stack(
        [
            torch.randperm(600, generator=gen, device="cuda", dtype=torch.int32)[:topk],
            torch.randperm(600, generator=gen, device="cuda", dtype=torch.int32)[:topk],
        ],
        dim=0,
    )
    out = torch.empty_like(q)

    caps = sparse_mqa.Caps(
        device="cuda", num_q_heads=num_q_heads, max_q_rows=8, kv_format=kv_format, mode="decode", topk=topk, num_splits=4
    )
    plan = sparse_mqa.plan(caps)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan.request(name="odd_k", prepare_call=lambda _s: PreparedCall(run=lambda: None)),))
        scratch = torch.empty(sparse_mqa.scratch_specs(plan)[0].shape, dtype=torch.uint8, device="cuda")
        sparse_mqa.run(
            sparse_mqa.bind(
                plan, q=q, kv_cache=kv_cache, block_table=block_table, request_ids=request_ids,
                topk_indices=topk_indices, cache_seqlens=cache_seqlens, scratch=scratch, output=out,
            )
        )
        # Also test rows=0 bind + run cleanly returns without launching!
        q0 = torch.empty((0, num_q_heads, 256), dtype=torch.bfloat16, device="cuda")
        out0 = torch.empty_like(q0)
        sparse_mqa.run(
            sparse_mqa.bind(
                plan, q=q0, kv_cache=kv_cache, block_table=block_table,
                request_ids=torch.empty((0,), dtype=torch.int32, device="cuda"),
                topk_indices=torch.empty((0, topk), dtype=torch.int32, device="cuda"),
                cache_seqlens=torch.empty((0,), dtype=torch.int32, device="cuda"),
                scratch=scratch, output=out0,
            )
        )
        torch.cuda.synchronize()

    ref = reference.paged_sparse_mqa_reference(
        q=q, kv_cache=kv_cache, block_table=block_table, request_ids=request_ids,
        topk_indices=topk_indices, cache_seqlens=cache_seqlens, kv_format=kv_format, selection_mode="sparse",
    )
    _assert_mqa_row_parity(out, ref, min_cos=0.9999, max_rel_l2=1.5e-2, label=f"odd_topk_{kv_format}_{topk}")

    # Zero-token KV writers
    k0 = torch.empty((0, 256), dtype=torch.bfloat16, device="cuda")
    v0 = torch.empty((0, 256), dtype=torch.bfloat16, device="cuda")
    s0 = torch.empty((0,), dtype=torch.int32, device="cuda")
    if kv_format == "bf16":
        sparse_mqa.write_bf16_kv_cache(k0, v0, kv_cache, s0)
    else:
        sparse_mqa.write_fp8_kv_cache(k0, v0, kv_cache, s0)


@requires_cuda
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@pytest.mark.parametrize("num_q_heads", [8, 16, 32])
@torch.inference_mode()
def test_sparse_mqa_dense_fallback_sharing_off(kv_format: str, num_q_heads: int):
    ref_ops = _load_nemochonk_ops()
    seq_lens = [19, 130, 513, 2048]
    kv_cache, block_table, raw_ks, raw_vs = _populate_paged_kv(
        num_reqs=4, seq_lens=seq_lens, kv_format=kv_format, kv_std=1.0, seed=303
    )
    rows = 4
    gen = torch.Generator(device="cuda").manual_seed(404)
    q = torch.randn((rows, num_q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.5
    request_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)

    caps = sparse_mqa.Caps(
        device="cuda",
        num_q_heads=num_q_heads,
        max_q_rows=16,
        kv_format=kv_format,
        mode="decode",
        selection_mode="dense",
        num_splits=4,
    )
    plan = sparse_mqa.plan(caps)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan.request(name="dense", prepare_call=lambda _state: PreparedCall(run=lambda: None)),))
        specs = sparse_mqa.scratch_specs(plan, device=q.device)
        scratch = torch.empty(specs[0].shape, dtype=specs[0].dtype, device="cuda")
        binding = sparse_mqa.bind(
            plan,
            q=q,
            kv_cache=kv_cache,
            block_table=block_table,
            request_ids=request_ids,
            cache_seqlens=cache_seqlens,
            scratch=scratch,
            output=out,
            sm_scale=1.0 / 16.0,
        )
        sparse_mqa.run(binding)
        torch.cuda.synchronize()

    ref = reference.paged_sparse_mqa_reference(
        q=q,
        kv_cache=kv_cache,
        block_table=block_table,
        request_ids=request_ids,
        cache_seqlens=cache_seqlens,
        kv_format=kv_format,
        selection_mode="dense",
        sm_scale=1.0 / 16.0,
    )
    _assert_mqa_row_parity(out, ref, min_cos=0.9999, max_rel_l2=1.5e-2, label=f"dense_{kv_format}_H{num_q_heads}")

    # Cross-check row 2 (N=513) against authoritative families.nemochonk.ops.dense_mqa_attention!
    if kv_format == "bf16":
        k_ops, v_ops = raw_ks[2], raw_vs[2]
    else:
        k_ops, v_ops = ref_ops.dequantize_fp8_kv_rows(
            ref_ops.quantize_fp8_kv_rows(raw_ks[2], raw_vs[2]), out_dtype=torch.float32
        )
    ref_ops_row2 = ref_ops.dense_mqa_attention(q[2:3], k_ops, v_ops, sm_scale=1.0 / 16.0)
    _assert_mqa_row_parity(
        out[2:3], ref_ops_row2, min_cos=0.9999, max_rel_l2=1.5e-2, label=f"dense_{kv_format}_vs_ops"
    )


@requires_cuda
@torch.inference_mode()
def test_sparse_mqa_alignment_guards_and_warm_kv_writers_frozen():
    """A-I3 & A-N6: misaligned K/V/kv_cache fail closed with ValueError; warm_kv_writers unlocks frozen calls."""
    # 1. Alignment guards for writers
    k_pad = torch.zeros((4, 258), dtype=torch.bfloat16, device="cuda")
    v_pad = torch.zeros((4, 258), dtype=torch.bfloat16, device="cuda")
    k_ok = torch.zeros((4, 256), dtype=torch.bfloat16, device="cuda")
    v_ok = torch.zeros((4, 256), dtype=torch.bfloat16, device="cuda")
    slots = torch.arange(4, dtype=torch.int32, device="cuda")

    bf16_cache_ok = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device="cuda")
    bf16_cache_pad = torch.zeros((2, 64, 514), dtype=torch.bfloat16, device="cuda")
    fp8_cache_ok = torch.zeros((2, 64, 528), dtype=torch.uint8, device="cuda")
    fp8_cache_pad = torch.zeros((2, 64, 530), dtype=torch.uint8, device="cuda")

    with pytest.raises(ValueError, match="aligned"):
        sparse_mqa.write_bf16_kv_cache(k_pad[:, 1:257], v_ok, bf16_cache_ok, slots)
    with pytest.raises(ValueError, match="aligned"):
        sparse_mqa.write_bf16_kv_cache(k_pad[:, :256], v_ok, bf16_cache_ok, slots)
    with pytest.raises(ValueError, match="aligned"):
        sparse_mqa.write_bf16_kv_cache(k_ok, v_pad[:, 1:257], bf16_cache_ok, slots)
    with pytest.raises(ValueError, match="aligned"):
        sparse_mqa.write_bf16_kv_cache(k_ok, v_ok, bf16_cache_pad[:, :, 1:513], slots)
    with pytest.raises(ValueError, match="aligned"):
        sparse_mqa.write_bf16_kv_cache(k_ok, v_ok, bf16_cache_pad[:, :, :512], slots)

    with pytest.raises(ValueError, match="aligned"):
        sparse_mqa.write_fp8_kv_cache(k_pad[:, 1:257], v_ok, fp8_cache_ok, slots)
    with pytest.raises(ValueError, match="aligned"):
        sparse_mqa.write_fp8_kv_cache(k_pad[:, :256], v_ok, fp8_cache_ok, slots)
    with pytest.raises(ValueError, match="aligned"):
        sparse_mqa.write_fp8_kv_cache(k_ok, v_pad[:, 1:257], fp8_cache_ok, slots)
    with pytest.raises(ValueError, match="aligned"):
        sparse_mqa.write_fp8_kv_cache(k_ok, v_ok, fp8_cache_pad[:, :, 1:529], slots)
    with pytest.raises(ValueError, match="aligned"):
        sparse_mqa.write_fp8_kv_cache(k_ok, v_ok, fp8_cache_pad[:, :, :528], slots)

    # 2. Alignment guards in bind() for kv_cache (both BF16 and FP8)
    for kv_fmt, bad_cache_ptr, bad_cache_stride in (
        ("bf16", bf16_cache_pad[:, :, 1:513], bf16_cache_pad[:, :, :512]),
        ("fp8", fp8_cache_pad[:, :, 1:529], fp8_cache_pad[:, :, :528]),
    ):
        caps = sparse_mqa.Caps(device="cuda", num_q_heads=16, max_q_rows=4, kv_format=kv_fmt, mode="decode")
        p = sparse_mqa.plan(caps)
        with PreparationSession(device="cuda", autotune=False) as session:
            session.prepare((p.request(name="aln", prepare_call=lambda _s: PreparedCall(run=lambda: None)),))
            sc = torch.empty(sparse_mqa.scratch_specs(p)[0].shape, dtype=torch.uint8, device="cuda")
            q = torch.zeros((2, 16, 256), dtype=torch.bfloat16, device="cuda")
            bt = torch.zeros((1, 2), dtype=torch.int32, device="cuda")
            rids = torch.zeros((2,), dtype=torch.int32, device="cuda")
            tk = torch.zeros((2, 64), dtype=torch.int32, device="cuda")
            sl = torch.full((2,), 64, dtype=torch.int32, device="cuda")
            out = torch.empty_like(q)
            with pytest.raises(ValueError, match="aligned"):
                sparse_mqa.bind(
                    p, q=q, kv_cache=bad_cache_ptr, block_table=bt, request_ids=rids,
                    topk_indices=tk, cache_seqlens=sl, scratch=sc, output=out,
                )
            with pytest.raises(ValueError, match="aligned"):
                sparse_mqa.bind(
                    p, q=q, kv_cache=bad_cache_stride, block_table=bt, request_ids=rids,
                    topk_indices=tk, cache_seqlens=sl, scratch=sc, output=out,
                )
            good_cache = bf16_cache_ok if kv_fmt == "bf16" else fp8_cache_ok
            q_mis = torch.zeros((2, 16 * 256 + 1), dtype=torch.bfloat16, device="cuda")[:, : 16 * 256].as_strided(
                (2, 16, 256), (16 * 256 + 1, 256, 1)
            )
            with pytest.raises(ValueError, match="aligned"):
                sparse_mqa.bind(
                    p, q=q_mis, kv_cache=good_cache, block_table=bt, request_ids=rids,
                    topk_indices=tk, cache_seqlens=sl, scratch=sc, output=out,
                )
            out_mis = torch.zeros((2, 16 * 256 + 1), dtype=torch.bfloat16, device="cuda")[:, : 16 * 256].as_strided(
                (2, 16, 256), (16 * 256 + 1, 256, 1)
            )
            with pytest.raises(ValueError, match="aligned"):
                sparse_mqa.bind(
                    p, q=q, kv_cache=good_cache, block_table=bt, request_ids=rids,
                    topk_indices=tk, cache_seqlens=sl, scratch=sc, output=out_mis,
                )

    # 3. A-N6: warm_kv_writers allows writer execution inside frozen kernel resolution!
    sparse_mqa.clear_caches()
    sparse_mqa.warm_kv_writers(page_size=64, slot_dtype=torch.int32, device="cuda")
    with kernel_resolution_guard("frozen"):
        sparse_mqa.write_bf16_kv_cache(k_ok, v_ok, bf16_cache_ok, slots)
        sparse_mqa.write_fp8_kv_cache(k_ok, v_ok, fp8_cache_ok, slots)
    torch.cuda.synchronize()


@requires_cuda
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@torch.inference_mode()
def test_sparse_mqa_scratch_alignment_offset8_rejected_and_offset16_oracle(kv_format: str):
    """Review #3362: reject offset-+8 uint8 scratch / FP32 partial_output before launch; verify +16 offset oracle."""
    from b12x.attention.sparse_mqa import _cute
    from b12x.preparation.types import require_prepared

    seq_lens = [128, 320]
    kv_cache, block_table, _, _ = _populate_paged_kv(
        num_reqs=2, seq_lens=seq_lens, kv_format=kv_format, kv_std=1.0, seed=1234
    )
    gen = torch.Generator(device="cuda").manual_seed(5678)
    rows, num_q_heads, topk, num_splits = 2, 16, 256, 8
    q = torch.randn((rows, num_q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.5
    request_ids = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    topk_indices = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
    topk_indices[0, :128] = torch.arange(128, dtype=torch.int32, device="cuda")
    topk_indices[1] = torch.randperm(320, generator=gen, device="cuda", dtype=torch.int32)[:topk]

    caps = sparse_mqa.Caps(
        device="cuda",
        num_q_heads=num_q_heads,
        max_q_rows=rows,
        kv_format=kv_format,
        mode="decode",
        selection_mode="sparse",
        topk=topk,
        num_splits=num_splits,
        store_lse=True,
    )
    plan = sparse_mqa.plan(caps)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan.request(name="sc_aln", prepare_call=lambda _s: PreparedCall(run=lambda: None)),))
        spec = sparse_mqa.scratch_specs(plan, device=q.device)[0]
        nbytes = spec.nbytes
        sc_base = torch.empty((nbytes + 32,), dtype=torch.uint8, device="cuda")
        assert sc_base.data_ptr() % 16 == 0

        out_sentinel = torch.full((rows, num_q_heads, 256), float("nan"), dtype=torch.bfloat16, device="cuda")
        lse_sentinel = torch.full((rows, num_q_heads), float("nan"), dtype=torch.float32, device="cuda")

        # 1. bind() rejects contiguous uint8 scratch at byte offset +8 (plus +4, +1, mapping, sequence) before launch.
        for bad_off in (8, 4, 1):
            sc_bad = sc_base[bad_off : bad_off + nbytes]
            assert sc_bad.is_contiguous()
            assert sc_bad.numel() == nbytes
            assert sc_bad.data_ptr() % 16 == bad_off
            with pytest.raises(ValueError, match="16-byte aligned"):
                sparse_mqa.bind(
                    plan,
                    q=q,
                    kv_cache=kv_cache,
                    block_table=block_table,
                    request_ids=request_ids,
                    topk_indices=topk_indices,
                    cache_seqlens=cache_seqlens,
                    scratch=sc_bad,
                    output=out_sentinel,
                    lse_out=lse_sentinel,
                )

        sc_off8 = sc_base[8 : 8 + nbytes]
        for bad_container in ({spec.name: sc_off8}, [sc_off8]):
            with pytest.raises(ValueError, match="16-byte aligned"):
                sparse_mqa.bind(
                    plan,
                    q=q,
                    kv_cache=kv_cache,
                    block_table=block_table,
                    request_ids=request_ids,
                    topk_indices=topk_indices,
                    cache_seqlens=cache_seqlens,
                    scratch=bad_container,
                    output=out_sentinel,
                    lse_out=lse_sentinel,
                )

        # 2. Direct run() / _cute.run_forward_and_merge() also reject an offset-+8 FP32 partial_output before launch.
        state = require_prepared(plan, "attention.sparse_mqa", q.device)
        pout_nbytes = rows * num_splits * num_q_heads * 256 * 4
        pout_off8 = sc_base[8 : 8 + pout_nbytes].view(torch.float32).view(rows, num_splits, num_q_heads, 256)
        plse_ok = torch.empty((rows, num_splits, num_q_heads), dtype=torch.float32, device="cuda")
        assert pout_off8.is_contiguous()
        assert pout_off8.data_ptr() % 16 == 8

        bad_binding = sparse_mqa.Binding(
            plan=plan,
            query=q,
            kv_cache=kv_cache,
            block_table=block_table,
            request_ids=request_ids,
            topk_indices=topk_indices,
            cache_seqlens=cache_seqlens,
            partial_output=pout_off8,
            partial_lse=plse_ok,
            output=out_sentinel,
            lse_out=lse_sentinel,
            sm_scale=1.0 / 16.0,
        )
        with pytest.raises(ValueError, match="16-byte aligned"):
            sparse_mqa.run(bad_binding)

        with pytest.raises(ValueError, match="16-byte aligned"):
            _cute.run_forward_and_merge(
                forward_compiled=state.forward_compiled,
                merge_compiled=state.merge_compiled,
                query=q,
                kv_cache=kv_cache,
                block_table=block_table,
                request_ids=request_ids,
                topk_indices=topk_indices,
                cache_seqlens=cache_seqlens,
                partial_output=pout_off8,
                partial_lse=plse_ok,
                output=out_sentinel,
                lse_out=lse_sentinel,
                sm_scale=1.0 / 16.0,
                num_splits=num_splits,
            )

        torch.cuda.synchronize()
        assert torch.isnan(out_sentinel).all()
        assert torch.isnan(lse_sentinel).all()

        # 3. Positive control: 16-byte aligned non-zero offset (+16) succeeds, matches oracle & base-aligned bitwise.
        sc_base[:16].fill_(0xA5)
        sc_base[16 + nbytes :].fill_(0xA5)
        sc_off16 = sc_base[16 : 16 + nbytes]
        assert sc_off16.is_contiguous()
        assert sc_off16.data_ptr() % 16 == 0
        assert sc_off16.data_ptr() != sc_base.data_ptr()

        out_off16 = torch.full_like(out_sentinel, float("nan"))
        lse_off16 = torch.full_like(lse_sentinel, float("nan"))
        sparse_mqa.run(
            sparse_mqa.bind(
                plan,
                q=q,
                kv_cache=kv_cache,
                block_table=block_table,
                request_ids=request_ids,
                topk_indices=topk_indices,
                cache_seqlens=cache_seqlens,
                scratch=sc_off16,
                output=out_off16,
                lse_out=lse_off16,
                sm_scale=1.0 / 16.0,
            )
        )

        out_base = torch.full_like(out_sentinel, float("nan"))
        lse_base = torch.full_like(lse_sentinel, float("nan"))
        sc_aligned0 = torch.empty((nbytes,), dtype=torch.uint8, device="cuda")
        sparse_mqa.run(
            sparse_mqa.bind(
                plan,
                q=q,
                kv_cache=kv_cache,
                block_table=block_table,
                request_ids=request_ids,
                topk_indices=topk_indices,
                cache_seqlens=cache_seqlens,
                scratch=sc_aligned0,
                output=out_base,
                lse_out=lse_base,
                sm_scale=1.0 / 16.0,
            )
        )
        torch.cuda.synchronize()

    assert (sc_base[:16] == 0xA5).all()
    assert (sc_base[16 + nbytes :] == 0xA5).all()
    assert torch.equal(out_off16, out_base)
    assert torch.equal(lse_off16, lse_base)

    ref = reference.paged_sparse_mqa_reference(
        q=q,
        kv_cache=kv_cache,
        block_table=block_table,
        request_ids=request_ids,
        topk_indices=topk_indices,
        cache_seqlens=cache_seqlens,
        kv_format=kv_format,
        selection_mode="sparse",
        sm_scale=1.0 / 16.0,
    )
    _assert_mqa_row_parity(
        out_off16,
        ref,
        min_cos=0.9999,
        max_rel_l2=1.5e-2,
        label=f"offset16_scratch_{kv_format}",
    )


@requires_cuda
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@pytest.mark.parametrize("num_q_heads", [8, 16, 32])
@torch.inference_mode()
def test_sparse_mqa_m64_equals_m128_bitwise_invariance_and_cuda_graph(
    kv_format: str, num_q_heads: int
):
    kv_cache, block_table, _, _ = _populate_paged_kv(
        num_reqs=4, seq_lens=[2500, 2500, 2500, 2500], kv_format=kv_format, kv_std=1.0, seed=505
    )
    gen = torch.Generator(device="cuda").manual_seed(606)
    q_all = torch.randn((128, num_q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.5
    request_ids_all = (torch.arange(128, device="cuda", dtype=torch.int32) % 4).contiguous()
    cache_seqlens_all = torch.full((128,), 2500, dtype=torch.int32, device="cuda")
    topk_all = torch.randint(0, 2500, (128, 2048), generator=gen, device="cuda", dtype=torch.int32)
    topk_all[0, 1000:] = -1

    caps64 = sparse_mqa.Caps(
        device="cuda", num_q_heads=num_q_heads, max_q_rows=64, kv_format=kv_format, mode="decode"
    )
    caps128 = sparse_mqa.Caps(
        device="cuda", num_q_heads=num_q_heads, max_q_rows=128, kv_format=kv_format, mode="decode"
    )
    caps_graph = sparse_mqa.Caps(
        device="cuda",
        num_q_heads=num_q_heads,
        max_q_rows=128,
        kv_format=kv_format,
        mode="decode",
        has_live_rows=True,
    )

    p64 = sparse_mqa.plan(caps64)
    p128 = sparse_mqa.plan(caps128)
    p_graph = sparse_mqa.plan(caps_graph)
    noop = lambda _state: PreparedCall(run=lambda: None)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare(
            (
                p64.request(name="m64", prepare_call=noop),
                p128.request(name="m128", prepare_call=noop),
                p_graph.request(name="graph", prepare_call=noop),
            )
        )
        s64 = torch.empty(sparse_mqa.scratch_specs(p64)[0].shape, dtype=torch.uint8, device="cuda")
        s128 = torch.empty(sparse_mqa.scratch_specs(p128)[0].shape, dtype=torch.uint8, device="cuda")
        s_graph = torch.empty(sparse_mqa.scratch_specs(p_graph)[0].shape, dtype=torch.uint8, device="cuda")

        with kernel_resolution_guard("frozen"):
            out128 = torch.empty((128, num_q_heads, 256), dtype=torch.bfloat16, device="cuda")
            sparse_mqa.run(
                sparse_mqa.bind(
                    p128,
                    q=q_all,
                    kv_cache=kv_cache,
                    block_table=block_table,
                    request_ids=request_ids_all,
                    topk_indices=topk_all,
                    cache_seqlens=cache_seqlens_all,
                    scratch=s128,
                    output=out128,
                )
            )
            torch.cuda.synchronize()
            probe_rows = [0, 3, 15, 63, 127]
            ref_probe = reference.paged_sparse_mqa_reference(
                q=q_all[probe_rows],
                kv_cache=kv_cache,
                block_table=block_table,
                request_ids=request_ids_all[probe_rows],
                topk_indices=topk_all[probe_rows],
                cache_seqlens=cache_seqlens_all[probe_rows],
                kv_format=kv_format,
                selection_mode="sparse",
                sm_scale=1.0 / 16.0,
            )
            _assert_mqa_row_parity(
                out128[probe_rows],
                ref_probe,
                min_cos=0.9999,
                max_rel_l2=1.5e-2,
                label=f"c128_oracle_{kv_format}_H{num_q_heads}",
            )
            for live in (1, 4, 16, 64):
                out_m64 = torch.empty((live, num_q_heads, 256), dtype=torch.bfloat16, device="cuda")
                sparse_mqa.run(
                    sparse_mqa.bind(
                        p64,
                        q=q_all[:live],
                        kv_cache=kv_cache,
                        block_table=block_table,
                        request_ids=request_ids_all[:live],
                        topk_indices=topk_all[:live],
                        cache_seqlens=cache_seqlens_all[:live],
                        scratch=s64,
                        output=out_m64,
                    )
                )
                assert torch.equal(out_m64, out128[:live]), (
                    f"m64({live}) != m128[:{live}] for {kv_format} H={num_q_heads}"
                )

                out_m128_sub = torch.empty((live, num_q_heads, 256), dtype=torch.bfloat16, device="cuda")
                sparse_mqa.run(
                    sparse_mqa.bind(
                        p128,
                        q=q_all[:live],
                        kv_cache=kv_cache,
                        block_table=block_table,
                        request_ids=request_ids_all[:live],
                        topk_indices=topk_all[:live],
                        cache_seqlens=cache_seqlens_all[:live],
                        scratch=s128,
                        output=out_m128_sub,
                    )
                )
                assert torch.equal(out_m128_sub, out128[:live])

            # CUDA graph capture + replay with dynamic live_rows & zero replay allocation.
            g_live = torch.tensor([16], dtype=torch.int32, device="cuda")
            g_out = torch.empty((128, num_q_heads, 256), dtype=torch.bfloat16, device="cuda")
            g_binding = sparse_mqa.bind(
                p_graph,
                q=q_all,
                kv_cache=kv_cache,
                block_table=block_table,
                request_ids=request_ids_all,
                topk_indices=topk_all,
                cache_seqlens=cache_seqlens_all,
                scratch=s_graph,
                output=g_out,
                live_rows=g_live,
            )
            # Warm the prepared graph executable eagerly before capture (loads CUDA library outside stream capture).
            sparse_mqa.run(g_binding)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                sparse_mqa.run(g_binding)
            torch.cuda.synchronize()

            alloc_before = torch.cuda.memory_allocated()
            for replay_live in (0, 1, 16, 64, 128):
                g_live.fill_(replay_live)
                g_out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == alloc_before
                if replay_live > 0:
                    assert torch.equal(g_out[:replay_live], out128[:replay_live])
                if replay_live < 128:
                    assert torch.isnan(g_out[replay_live:]).all()
            del graph


@requires_cuda
@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@torch.inference_mode()
def test_sparse_mqa_big_pid_int64_past_2gb(kv_format: str):
    """Mandatory AGENTS.md big-pid test: live pages parked past 2^31 / page_stride_bytes."""
    page_size = 64
    row_bytes = 1024 if kv_format == "bf16" else 528
    page_stride_bytes = page_size * row_bytes
    live_pages = 3
    high_pid = (torch.iinfo(torch.int32).max // page_stride_bytes) + 17
    num_pages = high_pid + live_pages

    if kv_format == "bf16":
        kv_cache = torch.empty((num_pages, page_size, 512), dtype=torch.bfloat16, device="cuda")
    else:
        kv_cache = torch.empty((num_pages, page_size, 528), dtype=torch.uint8, device="cuda")
    assert high_pid * kv_cache.stride(0) * kv_cache.element_size() > torch.iinfo(torch.int32).max

    kv_cache[:live_pages].fill_(0)

    gen = torch.Generator(device="cuda").manual_seed(909)
    seq_len = live_pages * page_size - 7
    k_live = torch.randn((seq_len, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 1.0
    v_live = torch.randn((seq_len, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 1.0

    slots = (high_pid * page_size) + torch.arange(seq_len, device="cuda", dtype=torch.int64)
    if kv_format == "bf16":
        sparse_mqa.write_bf16_kv_cache(k_live, v_live, kv_cache, slots)
    else:
        sparse_mqa.write_fp8_kv_cache(k_live, v_live, kv_cache, slots)

    block_table = torch.arange(high_pid, num_pages, dtype=torch.int32, device="cuda").unsqueeze(0)
    q = torch.randn((2, 16, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.5
    request_ids = torch.zeros((2,), dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([seq_len, seq_len], dtype=torch.int32, device="cuda")
    topk_indices = torch.full((2, 2048), -1, dtype=torch.int32, device="cuda")
    topk_indices[:, :seq_len] = torch.arange(seq_len, dtype=torch.int32, device="cuda").unsqueeze(0)
    out = torch.empty_like(q)

    caps = sparse_mqa.Caps(
        device="cuda",
        num_q_heads=16,
        max_q_rows=8,
        kv_format=kv_format,
        mode="decode",
        selection_mode="sparse",
        num_splits=4,
    )
    plan = sparse_mqa.plan(caps)
    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((plan.request(name="bigpid", prepare_call=lambda _state: PreparedCall(run=lambda: None)),))
        scratch = torch.empty(sparse_mqa.scratch_specs(plan)[0].shape, dtype=torch.uint8, device="cuda")
        sparse_mqa.run(
            sparse_mqa.bind(
                plan,
                q=q,
                kv_cache=kv_cache,
                block_table=block_table,
                request_ids=request_ids,
                topk_indices=topk_indices,
                cache_seqlens=cache_seqlens,
                scratch=scratch,
                output=out,
            )
        )
        torch.cuda.synchronize()

    ref = reference.paged_sparse_mqa_reference(
        q=q,
        kv_cache=kv_cache,
        block_table=block_table,
        request_ids=request_ids,
        topk_indices=topk_indices,
        cache_seqlens=cache_seqlens,
        kv_format=kv_format,
        selection_mode="sparse",
        sm_scale=1.0 / 16.0,
    )
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out).item() > 0
    _assert_mqa_row_parity(out, ref, min_cos=0.9999, max_rel_l2=1.5e-2, label=f"big_pid_{kv_format}")
    del kv_cache
