"""K3 physical cache qualification on the native MiMo split-writer/attention ABI."""
from dataclasses import replace

import pytest
import torch

from ..conftest import require_b12x
from ._mimo import cos_sin, cosine


CASES = [("full", "i8"), ("full", "i8:i4"), ("full", "i4"), ("swa", "i8")]


@pytest.mark.parametrize("kind,fmt", CASES)
def test_mimo_integer_record_and_attention(kind, fmt):
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
    from b12x.integration.cuteafd import MIMO_V26_PRO
    from b12x.integration.cuteafd import mimo_attention as a

    require_b12x()
    # Real padded-key geometry, rank-local heads, including odd K group count.
    g = replace(MIMO_V26_PRO, heads=32, full_kv_heads=2, swa_kv_heads=2)
    h, d, dv = g.kv_heads(kind), g.qk_head_dim, g.v_head_dim
    layout = integer_record_layout(h, d, dv, fmt, swa=kind == "swa")
    torch.manual_seed(828)
    # Tail crosses a page/ring boundary. Allocate a mostly-uninitialized high
    # pool and touch only its live tail, testing both writer and reader Int64.
    prefix = 63 if kind == "full" else 255
    rows = 9
    total = prefix + rows
    width = layout.record_bytes
    unit = g.page_rows if kind == "full" else g.ring_rows
    high = (1 << 31) // (unit * width) + 2
    units = (total + unit - 1) // unit if kind == "full" else 1
    pool = torch.empty(((high + units) * unit, width), device="cuda", dtype=torch.uint8)
    tail = pool[high * unit:]
    tail.fill_(0xA5)
    pool[:unit].fill_(0x5A)
    assert high * unit * width > (1 << 31)

    x = (torch.randn(total, g.qkv_width(kind), device="cuda") * 0.4).bfloat16()
    pos = torch.arange(total, dtype=torch.int64, device="cuda")
    cs = cos_sin(total, kind, theta=g.rope_theta(kind))
    slots = torch.arange(total, dtype=torch.int64, device="cuda") + high * unit
    # Independent K1 oracle over the actual native BF16 writer's rounded inputs.
    bf = torch.empty((total, h * (d + dv)), device="cuda", dtype=torch.bfloat16)
    q = torch.empty((total, g.heads, d), device="cuda", dtype=torch.bfloat16)
    qb = torch.empty_like(q)
    bfpost = a.compile_mimo_qkv_post_aot(g, kind=kind, max_rows=total, kv="bf16")
    post = a.compile_mimo_qkv_post_aot(g, kind=kind, max_rows=total, kv=fmt)
    bfpost.launch(x, pos, cs, pos, qb, bf, scalars=(total,))
    k = bf[:, :h*d].reshape(total, h, d).contiguous()
    v = bf[:, h*d:].reshape(total, h, dv).contiguous()
    want = pack_gqa_record_torch(k, v, layout)
    kd, vd = unpack_gqa_record_torch(want, layout)
    if kind == "full":
        dest, dest_slots = pool, slots
    else:
        dest = torch.empty((total, width), device="cuda", dtype=torch.uint8)
        dest_slots = pos
    # Identical BF16 projection rows, serial decode vs verify-sized chunks vs
    # one prefill launch. Poison ensures all bytes, including padding, change.
    with kernel_resolution_guard("K3 writer live counts reuse one capacity"):
        for count in (1, 9, total):
            dest_tail = tail if kind == "full" else dest
            dest_tail.fill_(0xA5)
            for start in range(0, total, count):
                end = min(start + count, total)
                post.launch(x[start:end], pos[start:end], cs, dest_slots[start:end],
                            q[start:end], dest, scalars=(end-start,))
            torch.cuda.synchronize()
            assert torch.equal(dest_tail[:total], want)
            assert torch.equal(q, qb)
        # A negative slot skips the whole record, but not Q.
        skip = torch.full_like(dest_slots[:1], -1)
        post.launch(x[:1], pos[:1], cs, skip, q[:1], dest, scalars=(1,))
        assert torch.equal(dest_tail[:total], want)

    # Compare native reader to mathematical oracle over the *same* decoded
    # bytes, not a comparison which conflates kernel error and quantization.
    assert torch.isfinite(q).all() and torch.isfinite(kd).all() and torch.isfinite(vd).all()
    queries = q[-rows:]
    positions = pos[-rows:]
    kk = kd.repeat_interleave(g.heads // h, dim=1).float()
    vv = vd.repeat_interleave(g.heads // h, dim=1).float()
    score = torch.einsum("rhd,khd->rhk", queries.float(), kk) * g.softmax_scale
    mask = pos[None, :] <= positions[:, None]
    sinks = torch.linspace(-1, 1, g.heads, device="cuda").bfloat16()
    if kind == "swa":
        mask &= pos[None, :] > positions[:, None] - g.window
    score = score.masked_fill(~mask[:, None, :], -torch.inf)
    if kind == "swa":
        score = torch.cat((score, sinks.float()[None, :, None].expand(rows, -1, -1)), -1)
    prob = score.softmax(-1)[..., :total].bfloat16().float()
    ref = torch.einsum("rhk,khv->rhv", prob, vv).bfloat16().contiguous()

    for route in ("decode", "prefill"):
        reader = a.compile_mimo_attention_aot(g, kind=kind, route=route, max_rows=rows, kv=fmt)
        scratch = torch.empty(reader.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
        out = torch.empty_like(ref)
        if kind == "full":
            table = torch.arange(high, high + units, dtype=torch.int32, device="cuda")
            def run(n):
                reader.launch(queries, pool, positions, table, out, scratch,
                              scalars=(n, 0, 3) if route == "decode" else (n, 0))
        else:
            ring_slots = positions % unit + high * unit
            first = torch.zeros(rows, dtype=torch.int32, device="cuda")
            step = dest[-rows:].contiguous()
            def run(n):
                reader.launch(queries, step, pool, positions, ring_slots, first, sinks,
                              out, scratch, scalars=(n,))
        ptrs = tuple(t.data_ptr() for t in (queries, pool, out, scratch))
        def reset():
            out.fill_(float("nan"))
            if kind == "swa":
                tail.fill_(0xA5)
                tail[:prefix].copy_(want[:prefix])
        with kernel_resolution_guard("K3 reader live counts reuse one capacity"):
            for n in (1, rows):
                reset()
                run(n)
                torch.cuda.synchronize()
                assert torch.isfinite(out[:n]).all(), (route, n, "warm", torch.isfinite(out[:n]).all(-1).tolist())
                # Warmed exact callable, stable buffers, replay without allocations.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run(n)
                reset()
                allocated = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == allocated
                assert torch.isfinite(out[:n]).all() and torch.count_nonzero(out[:n]), (
                    route, n, torch.isfinite(out[:n]).all(-1).tolist())
                assert cosine(out[:n], ref[:n]) >= 0.99998
                assert torch.isnan(out[n:]).all()
                assert tuple(t.data_ptr() for t in (queries, pool, out, scratch)) == ptrs
                if kind == "swa":
                    assert torch.equal(pool[ring_slots[:n]], want[prefix:prefix+n])
                else:
                    assert torch.equal(tail[:total], want)
                assert (pool[:unit] == 0x5A).all()


@pytest.mark.parametrize("dim", (64, 128, 192, 256))
@pytest.mark.parametrize("fmt", ("i8", "i8:i4", "i4"))
def test_curated_integer_layout(dim, fmt):
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import gqa_record_layout

    layout = integer_record_layout(3, dim, dim, fmt)
    k, _, v = fmt.partition(":")
    assert layout == gqa_record_layout(3, dim, dim, k, v or k)
    assert layout.record_bytes % 16 == 0
    if fmt != "i8":
        with pytest.raises(ValueError):
            integer_record_layout(3, dim, dim, fmt, swa=True)
