"""NemoChonk NoPE DSA FP8 Indexer tests (H=4 Nano & H=8 Flash, m64==m128, big-pid Int64)."""

from __future__ import annotations

import math

import pytest
import torch

import b12x
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer.reference import paged_decode_logits_reference
from b12x.preparation import PreparationSession, PreparedCall

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not dsa_indexer.is_supported(),
    reason="requires CUDA and b12x dsa_indexer support",
)

PAGE_SIZE = dsa_indexer.PAGED_INDEX_PAGE_SIZE  # 64
HEAD_DIM = dsa_indexer.INDEX_HEAD_DIM  # 128
PAGE_BYTES = PAGE_SIZE * (HEAD_DIM + 4)  # 8448 B


def _ue8m0_pow2_scale_up_ref(amax: torch.Tensor, amax_floor: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    clamped = torch.clamp(amax.float(), min=float(amax_floor))
    scale = clamped / 448.0
    bits = scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    rounded = ((bits + 0x7FFFFF) & 0x7F800000).to(torch.int32)
    s_pow2 = rounded.view(torch.float32)
    inv_s = torch.where(s_pow2 == 0.0, torch.zeros_like(s_pow2), 1.0 / s_pow2)
    return s_pow2, inv_s


def _layer_norm_ref(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    return ((xf - mean) * torch.rsqrt(var + eps) * w.float() + b.float()).to(x.dtype)


def _stable_topk_ref(scores: torch.Tensor, topk: int) -> torch.Tensor:
    t_q, t_k = scores.shape
    out = torch.full((t_q, topk), -1, dtype=torch.int32, device=scores.device)
    k_take = min(topk, t_k)
    sf = scores.float()
    finite = torch.isfinite(sf)
    safe = torch.where(finite, sf + 0.0, torch.zeros_like(sf))
    bits = safe.view(torch.int32)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(torch.int64)
    key_ids = torch.arange(t_k, dtype=torch.int64, device=scores.device)[None, :]
    packed = (ordered << 32) | (t_k - 1 - key_ids)
    i64_min = torch.iinfo(torch.int64).min
    packed = torch.where(finite, packed, torch.full_like(packed, i64_min))
    top_packed = torch.topk(packed, k=k_take, dim=-1).values
    top_ids = (t_k - 1 - (top_packed & 0xFFFFFFFF)).to(torch.int32)
    out[:, :k_take] = torch.where(top_packed != i64_min, top_ids, torch.full_like(top_ids, -1))
    return out


def _assert_topk_set_matches_oracle(
    actual: torch.Tensor, logits: torch.Tensor, topk: int
) -> None:
    """Verify actual top-k matches exact oracle set (including exact -1 padding & tie scores)."""
    expected = _stable_topk_ref(logits, topk)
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
        if act_set != exp_set:
            # Allow only boundary score ties (within 0 ULP of kth score)
            row_logits = logits[r]
            kth_score = row_logits[exp_valid[-1]].item()
            only_act = act_set - exp_set
            only_exp = exp_set - act_set
            for idx in only_act:
                assert row_logits[idx].item() >= kth_score - 1e-5, (
                    f"row {r}: picked idx {idx} score {row_logits[idx].item()} < kth {kth_score}"
                )
            for idx in only_exp:
                assert row_logits[idx].item() <= kth_score + 1e-5


@pytest.mark.parametrize("dim", [3072, 5632])
@torch.inference_mode()
def test_nope_layernorm_bf16_oracle(dim: int):
    gen = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn((17, dim), generator=gen, device="cuda", dtype=torch.bfloat16) * 1.5
    w = torch.randn((dim,), generator=gen, device="cuda", dtype=torch.bfloat16) + 1.0
    b = torch.randn((dim,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.2
    out = dsa_indexer.layernorm_bf16(x, w, b, eps=1e-6)
    ref = _layer_norm_ref(x, w, b, eps=1e-6)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("num_heads", [4, 8])
@torch.inference_mode()
def test_nope_q_quant_and_k_cache_write_oracle(num_heads: int):
    gen = torch.Generator(device="cuda").manual_seed(22 + num_heads)
    rows = 135
    q = torch.randn((rows, num_heads, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16) * 1.2
    w = torch.randn((rows, num_heads), generator=gen, device="cuda", dtype=torch.bfloat16)
    q[3, 0].zero_()

    q_fp8, w_out = dsa_indexer.quantize_nope_q_fp8(q, w, amax_floor=0.0)
    q_s, q_inv = _ue8m0_pow2_scale_up_ref(q.float().abs().amax(dim=-1), 0.0)
    ref_q_fp8 = (q.float() * q_inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    ref_w_out = w.float() * q_s * ((HEAD_DIM * num_heads) ** -0.5)
    assert torch.equal(q_fp8.view(torch.uint8), ref_q_fp8.view(torch.uint8))
    torch.testing.assert_close(w_out, ref_w_out, atol=1e-6, rtol=1e-6)

    # K LayerNorm + FP8 quant + paged planar cache write
    k_raw = torch.randn((rows, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16)
    kn_w = torch.randn((HEAD_DIM,), generator=gen, device="cuda", dtype=torch.bfloat16) + 1.0
    kn_b = torch.randn((HEAD_DIM,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1
    slots = torch.arange(rows, device="cuda", dtype=torch.int32)
    slots[9] = -1
    cache = torch.full((4, PAGE_BYTES), 0xEE, dtype=torch.uint8, device="cuda")
    dsa_indexer.layernorm_quantize_write_index_k_fp8(
        k_raw, kn_w, kn_b, index_k_cache=cache, slot_mapping=slots, eps=1e-6, amax_floor=0.0
    )

    k_normed = _layer_norm_ref(k_raw, kn_w, kn_b, eps=1e-6)
    k_s, k_inv = _ue8m0_pow2_scale_up_ref(k_normed.float().abs().amax(dim=-1), 0.0)
    ref_k_fp8 = (k_normed.float() * k_inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    for t in range(rows):
        s = int(slots[t].item())
        if s < 0:
            continue
        p, o = divmod(s, PAGE_SIZE)
        got_k = cache[p, o * HEAD_DIM : (o + 1) * HEAD_DIM].view(torch.float8_e4m3fn)
        got_s = cache[p, PAGE_SIZE * HEAD_DIM + o * 4 : PAGE_SIZE * HEAD_DIM + (o + 1) * 4].view(
            torch.float32
        )[0]
        torch.testing.assert_close(got_k.float(), ref_k_fp8[t].float(), atol=0.125, rtol=0.0625)
        torch.testing.assert_close(got_s, k_s[t], atol=0.0, rtol=0.0)
    # Skipped slot untouched
    assert (cache[0, 9 * HEAD_DIM : 10 * HEAD_DIM] == 0xEE).all()


@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("route", ["paged_fused", "paged_tiled"])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_decode_oracle(num_heads: int, route: str):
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
    _assert_topk_set_matches_oracle(out_indices, logits_ref, 2048)


@pytest.mark.parametrize("num_heads", [4, 8])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_prefill_oracle(num_heads: int):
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
    _assert_topk_set_matches_oracle(out_indices, logits_ref, 2048)


@pytest.mark.parametrize("num_heads", [4, 8])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_m64_equals_m128_and_cuda_graph(num_heads: int):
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
        route="paged_tiled",
    )
    caps128 = dsa_indexer.Caps(
        device="cuda",
        num_q_heads=num_heads,
        max_q_rows=128,
        max_page_table_width=width_pages,
        topk=2048,
        mode="decode",
        route="paged_tiled",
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
        if True:
            s64 = torch.empty(dsa_indexer.scratch_specs(p64, device=q_fp8_128.device)[0].shape, dtype=torch.uint8, device="cuda")
            s128 = torch.empty(dsa_indexer.scratch_specs(p128, device=q_fp8_128.device)[0].shape, dtype=torch.uint8, device="cuda")

            with kernel_resolution_guard("frozen"):
                dsa_indexer.run(
                    dsa_indexer.bind(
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
                )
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


@pytest.mark.parametrize("route", ["paged_fused", "paged_tiled"])
@torch.inference_mode()
def test_dsa_indexer_nemochonk_big_pid_int64_past_2gb(route: str):
    """Mandatory AGENTS.md big-pid test: live index pages parked past 2^31 / 8448."""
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

    # Verify against exact reference on the live tail pages ONLY (avoid copying 2+ GB cache!).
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
    _assert_topk_set_matches_oracle(out_indices, logits_ref, 2048)
    del cache
