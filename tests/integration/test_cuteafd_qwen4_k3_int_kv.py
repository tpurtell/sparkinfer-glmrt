"""Qwen4 physical integer target KV: native split writer and selected-position tiles."""
import pytest
import torch

from ..conftest import require_b12x

FORMATS = ("i8", "i8:i4", "i4")


@pytest.mark.parametrize("fmt", FORMATS)
def test_integer_post_bytes(fmt):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch
    from b12x.integration.cuteafd import QWEN38_FLASH_NEXT as g
    from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_attn_post_aot

    torch.manual_seed(51)
    rows = 9
    device = "cuda"
    proj = torch.randn(rows, g.attn_in_width, device=device).bfloat16()
    proj[-1].zero_()
    norms = [(torch.randn(d, device=device) * .1).bfloat16() for d in (256, 256, 128, 128)]
    positions = torch.arange(120, 120+rows, device=device, dtype=torch.int32)[:, None].expand(-1, 3).contiguous()
    block_positions = positions.clone()
    block_positions -= 3
    slots = torch.arange(rows, device=device, dtype=torch.int64)
    slots[4] = -1
    pool_slots = torch.full_like(slots, -1)
    pool_slots[3] = 0
    pool_slots[8] = 1

    def outputs():
        return [torch.empty(rows, 24, 256, device=device, dtype=torch.bfloat16),
                torch.empty(rows, 6144, device=device, dtype=torch.bfloat16),
                torch.empty(rows, 4, 128, device=device, dtype=torch.bfloat16)]

    bf = torch.zeros(64, g.kv_record_bytes("bf16"), device=device, dtype=torch.uint8)
    raw = torch.zeros(64, 128, device=device, dtype=torch.bfloat16)
    idx = torch.zeros(2, 128, device=device, dtype=torch.bfloat16)
    ref = outputs()
    bf16 = compile_qwen4_attn_post_aot(max_rows=rows)
    bf16.launch(proj, *norms, positions, block_positions, slots, pool_slots, bf, raw, idx, *ref, scalars=[rows])
    k, v = bf[:rows].view(torch.bfloat16).reshape(rows, 2, 2, 256).unbind(1)
    layout = integer_record_layout(g.kv_heads, 256, 256, fmt)
    want = pack_gqa_record_torch(k, v, layout)
    width = layout.record_bytes
    high = ((1 << 31) // (64 * width) + 2) * 64
    cache = torch.empty(high + 64, width, device=device, dtype=torch.uint8)
    token_keys = torch.empty(high + 64, 128, device=device, dtype=torch.bfloat16)
    integer_slots = torch.where(slots >= 0, slots + high, slots)
    tail = cache[high:high+rows]
    cache[0].fill_(0x5A)
    result = outputs()
    actual_idx = torch.empty_like(idx)
    post = compile_qwen4_attn_post_aot(max_rows=rows, kv_format=fmt)
    assert post.geometry["record_bytes"] == width

    def run(start=0, end=rows):
        post.launch(proj[start:end], *norms, positions[start:end], block_positions[start:end],
                    integer_slots[start:end], pool_slots[start:end], cache, token_keys, actual_idx,
                    *(x[start:end] for x in result), scalars=[end-start])

    def check():
        torch.cuda.synchronize()
        assert torch.equal(tail[slots >= 0], want[slots >= 0])
        assert (tail[4] == 0xA5).all() and (cache[0] == 0x5A).all()
        for a, b in zip(result, ref):
            assert torch.equal(a, b)
        assert torch.equal(token_keys[high:high+rows][slots >= 0], raw[:rows][slots >= 0])
        assert torch.equal(actual_idx, idx)

    with kernel_resolution_guard("Qwen4 integer post live rows"):
        for n in (1, 3, rows):
            tail.fill_(0xA5)
            token_keys[high:high+rows].zero_()
            for start in range(0, rows, n):
                run(start, min(rows, start+n))
            check()
        # Capture uses stable views/addresses; mutate only existing cache bytes.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        tail.fill_(0xA5)
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        check()


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("route", ("decode", "prefill"))
def test_integer_selected_attention(fmt, route):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
    from b12x.integration.cuteafd import QWEN38_FLASH_NEXT as g
    from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_sparse_gqa_aot, sparse_gqa_scratch_bytes

    torch.manual_seed(321)
    device = "cuda"
    rows = 5
    layout = integer_record_layout(g.kv_heads, 256, 256, fmt)
    width = layout.record_bytes
    high = (1 << 31) // (64 * width) + 2
    cache = torch.empty((high + 4) * 64, width, device=device, dtype=torch.uint8)
    k = torch.randn(256, 2, 256, device=device).bfloat16()
    v = torch.randn_like(k)
    packed = pack_gqa_record_torch(k, v, layout)
    kd, vd = unpack_gqa_record_torch(packed, layout)
    cache[high*64:].copy_(packed)
    cache[0].fill_(0x5A)
    query = torch.randn(rows, 24, 256, device=device).bfloat16()
    # Nonmonotonic physical pages and independently selected/masked positions,
    # including empty rows and a future position.
    table = (torch.tensor([[3,1,0,2], [0,2,1,3], [2,0,3,1], [2,3,0,1], [1,3,2,0]],
                          device=device, dtype=torch.int32) + high)
    positions = torch.tensor([0, 255, 191, 127, 255], device=device, dtype=torch.int64)
    indices = torch.full((rows, g.sparse_topk), -1, device=device, dtype=torch.int32)
    indices[0, :2] = torch.tensor([0,1], device=device)
    indices[1, :131] = torch.randperm(256, device=device)[:131].sort().values
    indices[2, :192] = torch.arange(192, device=device)
    indices[3, :1] = 64
    # Row 4 is empty.
    out = torch.empty(rows, 24*256, device=device, dtype=torch.bfloat16)
    plan_rows = 4
    program = compile_qwen4_sparse_gqa_aot(max_rows=rows, kv_format=fmt, route=route)
    assert program.geometry["record_bytes"] == width
    scratch_bytes = sparse_gqa_scratch_bytes(g, rows, route=route, plan_rows=plan_rows)
    storage = torch.full((scratch_bytes+1024,), 0xA5, device=device, dtype=torch.uint8)
    scratch = storage[:scratch_bytes]

    def run(start=0, end=rows):
        program.launch(query[start:end], cache, positions[start:end], table[start:end], indices[start:end],
                       out[start:end], scratch, scalars=[end-start, 4, 4, plan_rows])

    with kernel_resolution_guard("Qwen4 integer selected live rows"):
        run()
        torch.cuda.synchronize()
        actual = out.clone()
        for r in range(rows):
            selected = indices[r][(indices[r] >= 0) & (indices[r] <= positions[r])].long()
            if not selected.numel():
                assert torch.count_nonzero(actual[r]) == 0
                continue
            physical = (table[r, selected // 64].long() - high) * 64 + selected % 64
            keys = kd[physical].double().repeat_interleave(12, dim=1)
            values = vd[physical].double().repeat_interleave(12, dim=1)
            scores = torch.einsum("hd,thd->ht", query[r].double(), keys) / 16
            expected = torch.einsum("ht,thd->hd", scores.softmax(-1), values).flatten()
            relative = (actual[r].double() - expected).norm() / expected.norm()
            assert relative < .01, (fmt, route, r, relative.item())
            assert torch.isfinite(actual[r]).all() and torch.count_nonzero(actual[r]) > 0
        for r in range(rows):
            run(r, r+1)
        torch.cuda.synchronize()
        assert torch.equal(actual, out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(actual, out)
        indices.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.count_nonzero(out) == 0
        assert (storage[scratch_bytes:] == 0xA5).all()
        assert (cache[0] == 0x5A).all()
        assert torch.equal(cache[high*64:], packed)


def test_checkpoint_selected_projection():
    """Read one layer's Q/K/V/index projection and norms once, not the checkpoint."""
    require_b12x()
    from .test_cuteafd_qwen4_attention import PREFIX, tensor
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
    from b12x.integration.cuteafd import QWEN38_FLASH_NEXT as g
    from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_attn_post_aot, compile_qwen4_sparse_gqa_aot

    prefix = PREFIX + "layers.3.self_attn."
    weights = torch.cat([tensor(prefix + n) for n in
                         ("q_proj.weight", "k_proj.weight", "v_proj.weight", "indexer.index_qk_proj.weight")])
    norms = [tensor(prefix + n) for n in ("q_norm.weight", "k_norm.weight",
                                         "indexer.q_layernorm.weight", "indexer.k_layernorm.weight")]
    torch.manual_seed(812)
    rows = 16
    x = torch.randn(rows, g.hidden, device="cuda").bfloat16()
    proj = torch.nn.functional.linear(x, weights)
    del weights
    positions = torch.arange(rows, device="cuda", dtype=torch.int64)
    rope = positions.int()[:, None].expand(-1, 3).contiguous()
    pool = torch.full_like(positions, -1)
    table = torch.zeros(1, device="cuda", dtype=torch.int32)
    selected = torch.full((rows, g.sparse_topk), -1, device="cuda", dtype=torch.int32)
    selected[:, :rows] = positions.int()
    raw = torch.empty(64, 128, device="cuda", dtype=torch.bfloat16)
    index = torch.empty_like(raw)
    q = torch.empty(rows, g.heads, g.head_dim, device="cuda", dtype=torch.bfloat16)
    gate = torch.empty(rows, g.heads*g.head_dim, device="cuda", dtype=torch.bfloat16)
    iq = torch.empty(rows, g.index_heads, g.index_head_dim, device="cuda", dtype=torch.bfloat16)

    def write(fmt):
        cache = torch.empty(64, g.kv_record_bytes(fmt), device="cuda", dtype=torch.uint8)
        prog = compile_qwen4_attn_post_aot(max_rows=rows, kv_format=fmt)
        prog.launch(proj, *norms, rope, rope, positions, pool, cache, raw, index, q, gate, iq, scalars=[rows])
        return cache

    bf = write("bf16")
    k, v = bf[:rows].view(torch.bfloat16).reshape(rows, 2, g.kv_heads, g.head_dim).unbind(1)
    ref_q = q.clone()
    for fmt in FORMATS:
        cache = write(fmt)
        layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
        want = pack_gqa_record_torch(k, v, layout)
        torch.cuda.synchronize()
        assert torch.equal(cache[:rows], want)
        assert torch.equal(q, ref_q)
        kd, vd = unpack_gqa_record_torch(want, layout)
        keys = kd.double().repeat_interleave(12, dim=1)
        values = vd.double().repeat_interleave(12, dim=1)
        scores = torch.einsum("rhd,thd->rht", q.double(), keys) / 16
        scores.masked_fill_(positions[None, None, :] > positions[:, None, None], -torch.inf)
        expected = torch.einsum("rht,thd->rhd", scores.softmax(-1), values).flatten(1)
        for route in ("decode", "prefill"):
            program = compile_qwen4_sparse_gqa_aot(max_rows=rows, kv_format=fmt, route=route)
            scratch = torch.empty(program.scratch_bytes(rows)["scratch"], device="cuda", dtype=torch.uint8)
            out = torch.empty(rows, g.heads*g.head_dim, device="cuda", dtype=torch.bfloat16)
            program.launch(q, cache, positions, table, selected, out, scratch, scalars=[rows, 1, 0, 4])
            torch.cuda.synchronize()
            cosine = torch.nn.functional.cosine_similarity(out.double(), expected, dim=-1).min().item()
            print(fmt, route, "worst cosine", cosine)
            assert cosine > .9999 and torch.isfinite(out).all() and torch.count_nonzero(out) > 0
