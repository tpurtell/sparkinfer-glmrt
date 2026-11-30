"""Kimi K3 native int extend (``compile_kimi_dense_mla_aot(mode="extend")`` over
K1 i8/i4 records): 64-bit page addressing, ragged multi-request batches, and
CUDA graph replay with frozen kernel resolution.  Outputs are checked against
the FP32 oracle over the unpacked records; nothing is compared to stored data.
"""

from __future__ import annotations

import pytest
import torch

from b12x.attention._shared.kv_int_quant import pack_mla_record_torch, parse_mla_kv_cache
from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_dense_mla_aot
from tests.integration.test_cuteafd_mla_k2_int_bf16 import _cosine, _dense_mla_fp32_oracle, _rel_rmse

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

FORMATS = ("i8:bf16", "i8:i8", "i4:bf16", "i4:i8")


def _records(count: int, kv_cache: str, gen: torch.Generator) -> torch.Tensor:
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    lat = (torch.randn((count, 512), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    rope = (torch.randn((count, 64), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    return pack_mla_record_torch(lat, rope, lay)


def _launch(prog, q, cache, page_table, cache_seqlens, cu, rows, batch):
    heads = q.shape[1]
    attn = torch.full((rows, heads, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((rows, heads), dtype=torch.float32, device="cuda")
    scratch = torch.empty((1024,), dtype=torch.uint8, device="cuda")
    prog.launch(q, cache, page_table, cache_seqlens, cu, attn, lse, scratch,
                scalars=(rows, batch, page_table.shape[1], 1))
    torch.cuda.synchronize()
    return attn


def _check(attn, q, cache, page_table, cache_seqlens, cu, g):
    oracle = _dense_mla_fp32_oracle(q, cache, page_table, cache_seqlens, cu, kv_cache=g.kv_cache,
                                    page_rows=64, softmax_scale=g.softmax_scale)
    assert torch.isfinite(attn).all()
    assert _cosine(attn, oracle) > 0.9999
    assert _rel_rmse(attn, oracle) < 0.008


@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i4:i8"])
def test_kimi_int_extend_int64_big_pid(kv_cache):
    """Pages whose byte offset exceeds 2^31: the reader must address them in 64 bits."""
    gen = torch.Generator(device="cuda").manual_seed(303)
    g = KimiMlaGeometry(heads=96, kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    page_bytes = 64 * lay.record_bytes
    min_pages = (1 << 31) // page_bytes + 6
    high = [min_pages - 2, min_pages - 4, min_pages - 3]
    assert min(high) * page_bytes > (1 << 31)
    cache = torch.empty((min_pages, 64, lay.record_bytes), dtype=torch.uint8, device="cuda")
    cache[0].fill_(0xFF)
    for page in high:
        cache[page] = _records(64, kv_cache, gen)

    rows, ctx = 9, 150
    prog = compile_kimi_dense_mla_aot(g, max_rows=16, max_context=256, mode="extend")
    q = (torch.randn((rows, g.heads, 576), generator=gen, device="cuda") * 0.3).to(torch.bfloat16)
    page_table = torch.tensor([high], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([ctx], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    attn = _launch(prog, q, cache, page_table, cache_seqlens, cu, rows, 1)
    _check(attn, q, cache, page_table, cache_seqlens, cu, g)
    del cache
    torch.cuda.empty_cache()


@pytest.mark.parametrize("heads", [96, 48])
@pytest.mark.parametrize("kv_cache", FORMATS)
def test_kimi_int_extend_ragged_multi_request(kv_cache, heads):
    """Several requests of unequal query and context lengths (none a multiple of
    the query tile or the page), sharing pages in different orders.  Records
    past each request's length and every unreferenced page are 0xFF."""
    gen = torch.Generator(device="cuda").manual_seed(304)
    g = KimiMlaGeometry(heads=heads, kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    pages = 12
    cache = _records(pages * 64, kv_cache, gen).view(pages, 64, lay.record_bytes).contiguous()
    row_counts = [6, 9, 1, 5]
    ctx = [130, 77, 1, 201]
    page_table = torch.tensor([[2, 5, 1, 7], [4, 3, 0, 0], [6, 0, 0, 0], [8, 9, 10, 11]],
                              dtype=torch.int32, device="cuda")
    for b, length in enumerate(ctx):
        last = (length - 1) // 64
        if length % 64:
            cache[int(page_table[b, last]), length % 64:].fill_(0xFF)
        for unused in range(last + 1, page_table.shape[1]):
            if int(page_table[b, unused]) == 0:
                continue
            cache[int(page_table[b, unused])].fill_(0xFF)
    cache[0].fill_(0xFF)

    rows = sum(row_counts)
    prog = compile_kimi_dense_mla_aot(g, max_rows=32, max_context=256, mode="extend")
    q = (torch.randn((rows, heads, 576), generator=gen, device="cuda") * 0.3).to(torch.bfloat16)
    cache_seqlens = torch.tensor(ctx, dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 6, 15, 16, 21], dtype=torch.int32, device="cuda")
    attn = _launch(prog, q, cache, page_table, cache_seqlens, cu, rows, len(ctx))
    _check(attn, q, cache, page_table, cache_seqlens, cu, g)


@pytest.mark.parametrize("kv_cache", ["i8:i8", "i4:bf16"])
def test_kimi_int_extend_graph_replay_and_live_count_reuse(kv_cache):
    from b12x._lib.runtime_control import kernel_resolution_guard

    gen = torch.Generator(device="cuda").manual_seed(305)
    g = KimiMlaGeometry(heads=96, kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    pages = 6
    cache = _records(pages * 64, kv_cache, gen).view(pages, 64, lay.record_bytes).contiguous()
    rows = 11
    prog = compile_kimi_dense_mla_aot(g, max_rows=16, max_context=512, mode="extend")
    q = (torch.randn((rows, 96, 576), generator=gen, device="cuda") * 0.3).to(torch.bfloat16)
    page_table = torch.tensor([[3, 1, 4, 0, 5]], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([290], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    attn = torch.empty((rows, 96, 512), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((rows, 96), dtype=torch.float32, device="cuda")
    scratch = torch.empty((1024,), dtype=torch.uint8, device="cuda")
    scalars = (rows, 1, page_table.shape[1], 1)
    prog.launch(q, cache, page_table, cache_seqlens, cu, attn, lse, scratch, scalars=scalars)
    torch.cuda.synchronize()

    again = compile_kimi_dense_mla_aot(g, max_rows=16, max_context=512, mode="extend")
    assert again.compiled is prog.compiled

    with kernel_resolution_guard("kimi_int_extend_frozen_reuse"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog.launch(q, cache, page_table, cache_seqlens, cu, attn, lse, scratch, scalars=scalars)
        torch.cuda.synchronize()

        # New query values, a different page order and a shorter context flow
        # through the captured launch without recompiling or allocating.
        q.normal_(0.0, 0.3, generator=gen)
        page_table.copy_(torch.tensor([[1, 5, 3, 2, 0]], dtype=torch.int32, device="cuda"))
        cache_seqlens.fill_(203)
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        replayed = attn.clone()
        eager = _launch(prog, q, cache, page_table, cache_seqlens, cu, rows, 1)
        assert torch.equal(replayed, eager)
        _check(replayed, q, cache, page_table, cache_seqlens, cu, g)

        for live_rows in (7, 1):
            cu_live = torch.tensor([0, live_rows], dtype=torch.int32, device="cuda")
            sub = _launch(prog, q[:live_rows].contiguous(), cache, page_table, cache_seqlens, cu_live,
                          live_rows, 1)
            _check(sub, q[:live_rows].contiguous(), cache, page_table, cache_seqlens, cu_live, g)
