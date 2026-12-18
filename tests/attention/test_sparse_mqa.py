"""Oracle, m64==m128 invariance, big-pid Int64, frozen-callable, and CUDA-graph tests for Sparse MQA."""

from __future__ import annotations

import math

import pytest
import torch

import b12x
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import sparse_mqa
from b12x.attention.sparse_mqa import reference
from b12x.preparation import PreparationSession, PreparedCall

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not sparse_mqa.is_supported(),
    reason="requires CUDA and CuTe DSL",
)


def _populate_paged_kv(
    *,
    num_reqs: int,
    seq_lens: list[int],
    kv_format: str,
    page_size: int = 64,
    seed: int = 20261218,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    max_blocks = max((s + page_size - 1) // page_size for s in seq_lens)
    total_pages = sum((s + page_size - 1) // page_size for s in seq_lens) + 4
    # Scatter logical pages across non-sequential physical pages.
    perm = torch.randperm(total_pages, generator=gen, device="cuda", dtype=torch.int32)
    block_table = torch.full((num_reqs, max_blocks), -1, dtype=torch.int32, device="cuda")

    if kv_format == "bf16":
        kv_cache = torch.zeros((total_pages, page_size, 512), dtype=torch.bfloat16, device="cuda")
    else:
        kv_cache = torch.zeros((total_pages, page_size, 528), dtype=torch.uint8, device="cuda")

    page_cursor = 0
    for r, sl in enumerate(seq_lens):
        n_pages = (sl + page_size - 1) // page_size
        req_pages = perm[page_cursor : page_cursor + n_pages]
        page_cursor += n_pages
        block_table[r, :n_pages] = req_pages
        k_req = torch.randn((sl, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
        v_req = torch.randn((sl, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
        tok_pos = torch.arange(sl, device="cuda", dtype=torch.int64)
        p_ids = req_pages[tok_pos // page_size].to(torch.int64)
        slots = p_ids * page_size + (tok_pos % page_size)
        if kv_format == "bf16":
            sparse_mqa.write_bf16_kv_cache(k_req, v_req, kv_cache, slots)
        else:
            sparse_mqa.write_fp8_kv_cache(k_req, v_req, kv_cache, slots)
    return kv_cache, block_table


@torch.inference_mode()
def test_fp8_kv_writer_matches_reference_bit_exact():
    gen = torch.Generator(device="cuda").manual_seed(42)
    num_tokens = 195
    page_size = 64
    num_pages = 8
    k = torch.randn((num_tokens, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.5
    v = torch.randn((num_tokens, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 1.5
    # Include an all-zero row and skipped (-1) slots.
    k[7].zero_()
    v[7].zero_()
    slot_mapping = torch.arange(num_tokens, device="cuda", dtype=torch.int32)
    slot_mapping[11] = -1
    slot_mapping[53] = -1

    kv_cache = torch.full((num_pages, page_size, 528), 0xCC, dtype=torch.uint8, device="cuda")
    sparse_mqa.write_fp8_kv_cache(k, v, kv_cache, slot_mapping, scale_floor=0.0)

    ref_rows = reference.quantize_fp8_kv_rows_ref(k, v, scale_floor=0.0)
    for t in range(num_tokens):
        s = int(slot_mapping[t].item())
        if s < 0:
            continue
        p, o = divmod(s, page_size)
        assert torch.equal(kv_cache[p, o], ref_rows[t]), f"mismatch at token {t}"
    # Verify skipped slots were untouched.
    assert (kv_cache[0, 11] == 0xCC).all()
    assert (kv_cache[0, 53] == 0xCC).all()


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@pytest.mark.parametrize("num_q_heads", [8, 16, 32])
@pytest.mark.parametrize("mode,num_splits", [("decode", 8), ("prefill", 1)])
@torch.inference_mode()
def test_sparse_mqa_oracle_padded_and_empty_rows(
    kv_format: str, num_q_heads: int, mode: str, num_splits: int
):
    seq_lens = [37, 256, 2300, 4096]
    kv_cache, block_table = _populate_paged_kv(
        num_reqs=4, seq_lens=seq_lens, kv_format=kv_format, seed=101
    )
    rows = 6
    topk = 2048
    gen = torch.Generator(device="cuda").manual_seed(202)
    q = torch.randn((rows, num_q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    request_ids = torch.tensor([0, 1, 2, 3, 2, 0], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([37, 256, 2300, 4096, 1500, 37], dtype=torch.int32, device="cuda")
    topk_indices = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
    # Row 0: short seqlen (37) packed
    topk_indices[0, :37] = torch.arange(37, dtype=torch.int32, device="cuda")
    # Row 1: scattered valid indices with -1 gaps across splits
    topk_indices[1, 0:64] = torch.arange(0, 64, dtype=torch.int32, device="cuda")
    topk_indices[1, 512:576] = torch.arange(64, 128, dtype=torch.int32, device="cuda")
    topk_indices[1, 1500:1564] = torch.arange(128, 192, dtype=torch.int32, device="cuda")
    # Row 2 & 3: full 2048 sparse selections
    topk_indices[2] = torch.randperm(2300, generator=gen, device="cuda", dtype=torch.int32)[:topk]
    topk_indices[3] = torch.randperm(4096, generator=gen, device="cuda", dtype=torch.int32)[:topk]
    # Row 4: includes out-of-seqlen indices that must be masked
    topk_indices[4, :100] = torch.arange(1450, 1550, dtype=torch.int32, device="cuda")
    # Row 5: completely empty (-1 only) -> output must be exactly 0 and LSE +inf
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
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    cos = torch.nn.functional.cosine_similarity(
        out[:5].float().flatten(), ref[:5].float().flatten(), dim=0
    ).item()
    assert cos > 0.9998, f"low cosine similarity {cos}"


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@pytest.mark.parametrize("num_q_heads", [16, 32])
@torch.inference_mode()
def test_sparse_mqa_dense_fallback_sharing_off(kv_format: str, num_q_heads: int):
    seq_lens = [19, 130, 513]
    kv_cache, block_table = _populate_paged_kv(
        num_reqs=3, seq_lens=seq_lens, kv_format=kv_format, seed=303
    )
    rows = 3
    gen = torch.Generator(device="cuda").manual_seed(404)
    q = torch.randn((rows, num_q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    request_ids = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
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
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@pytest.mark.parametrize("num_q_heads", [16, 32])
@torch.inference_mode()
def test_sparse_mqa_m64_equals_m128_bitwise_invariance_and_cuda_graph(
    kv_format: str, num_q_heads: int
):
    seq_lens = [2500] * 128
    kv_cache, block_table = _populate_paged_kv(
        num_reqs=4, seq_lens=[2500, 2500, 2500, 2500], kv_format=kv_format, seed=505
    )
    gen = torch.Generator(device="cuda").manual_seed(606)
    q_all = torch.randn((128, num_q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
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
        if True:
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
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    sparse_mqa.run(g_binding)
                torch.cuda.synchronize()

                alloc_before = torch.cuda.memory_allocated()
                for replay_live in (1, 16, 64, 128):
                    g_live.fill_(replay_live)
                    g_out.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.cuda.memory_allocated() == alloc_before
                    assert torch.equal(g_out[:replay_live], out128[:replay_live])
                del graph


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

    # Poison low pages so any 32-bit wrap-around produces blatantly wrong results.
    kv_cache[:live_pages].fill_(0)

    gen = torch.Generator(device="cuda").manual_seed(909)
    seq_len = live_pages * page_size - 7
    k_live = torch.randn((seq_len, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    v_live = torch.randn((seq_len, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5

    # Exercise Int64 addressing in BOTH the KV writer AND the attention reader!
    slots = (high_pid * page_size) + torch.arange(seq_len, device="cuda", dtype=torch.int64)
    if kv_format == "bf16":
        sparse_mqa.write_bf16_kv_cache(k_live, v_live, kv_cache, slots)
    else:
        sparse_mqa.write_fp8_kv_cache(k_live, v_live, kv_cache, slots)

    block_table = torch.arange(high_pid, num_pages, dtype=torch.int32, device="cuda").unsqueeze(0)
    q = torch.randn((2, 16, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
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
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    del kv_cache
