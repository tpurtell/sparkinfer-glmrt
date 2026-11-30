"""K3 qualification through Inkling's actual pack and biased-sink GQA ABI."""
from dataclasses import replace

import pytest
import torch

from ..conftest import require_b12x
from ..attention.test_kv_int_quant import _make_adversarial_groups
from .test_cuteafd_inkling2_attention import COS


@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("fmt", ["i8", "i8:i4", "i4"])
def test_integer_pack_bytes(heads, dtype, fmt):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

    rows = 9
    layout = integer_record_layout(heads, 128, 128, fmt)
    width = layout.record_bytes
    k = _make_adversarial_groups("cuda", rows * heads * 2).reshape(rows, heads, 128).to(dtype)
    v = k.flip(0).contiguous()
    if dtype == torch.float32:
        # Non-BF16 inputs must round just as the native BF16 writer does.
        k = k + k.abs() * 0.0009
        v = v - v.abs() * 0.0007
    want = pack_gqa_record_torch(k.bfloat16(), v.bfloat16(), layout)
    high = (1 << 31) // (64 * width) + 2
    pool = torch.empty(((high + 1) * 64, width), dtype=torch.uint8, device="cuda")
    tail = pool[high*64:high*64+rows]
    pool[0].fill_(0x5A)
    slots = torch.arange(rows, dtype=torch.int64, device="cuda") + high*64
    slots[3] = -1
    pack = compile_inkling2_kv_pack_aot(heads=heads, input_dtype=dtype, kv_format=fmt, max_rows=rows)
    assert pack.geometry["record_bytes"] == width
    with kernel_resolution_guard("Inkling integer pack live row counts"):
        for count in (1, 3, rows):
            tail.fill_(0xA5)
            for start in range(0, rows, count):
                end = min(start + count, rows)
                pack.launch(k[start:end], v[start:end], slots[start:end], pool, scalars=(end-start,))
            torch.cuda.synchronize()
            assert torch.equal(tail[slots >= 0], want[slots >= 0])
            assert (tail[3] == 0xA5).all()
            assert (pool[0] == 0x5A).all()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pack.launch(k, v, slots, pool, scalars=(rows,))
        tail.fill_(0xA5)
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(tail[slots >= 0], want[slots >= 0])
        assert (tail[3] == 0xA5).all()


@pytest.mark.parametrize("family", ["small", "small_tp2", "mini"])
@pytest.mark.parametrize("kind,fmt", [("global", "i8"), ("global", "i8:i4"),
                                     ("global", "i4"), ("local", "i8")])
def test_integer_attention(family, kind, fmt):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
    from b12x.integration.cuteafd import INKLING2_SMALL, INKLING2_MINI
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot, prefill_tokens
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

    g = {"small": INKLING2_SMALL, "small_tp2": replace(INKLING2_SMALL, heads=24, kv_heads=4),
         "mini": INKLING2_MINI}[family]
    h, d = g.kv_heads, g.head_dim
    torch.backends.cuda.matmul.allow_tf32 = False
    layout = integer_record_layout(h, d, d, fmt, swa=kind == "local")
    width = layout.record_bytes
    # Two requests: one short, one with bias overflow / split reduction or
    # ring wrap. Both pools are parked beyond signed 32-bit byte offsets.
    prefix = g.ring_rows - 1
    counts = [1, 9]
    lengths = [1, prefix + counts[1]]
    rows = sum(counts)
    total = sum(lengths)
    unit = g.page_rows if kind == "global" else g.ring_rows
    high = (1 << 31) // (unit * width) + 2
    units = 1 + (lengths[1] + unit - 1)//unit if kind == "global" else 2
    pool = torch.empty(((high+units)*unit, width), dtype=torch.uint8, device="cuda")
    tail = pool[high*unit:]
    pool[0].fill_(0x5A)
    k = torch.randn(total, h, d, device="cuda").bfloat16()
    v = torch.randn_like(k)
    want = pack_gqa_record_torch(k, v, layout)
    kd, vd = unpack_gqa_record_torch(want, layout)
    dtype = lambda x, t: torch.tensor(x, device="cuda", dtype=t)
    positions = dtype([0, *range(prefix, lengths[1])], torch.int64)
    first = dtype([0] + [1]*counts[1], torch.int32)
    indices = first.clone()
    q = torch.randn(rows, g.heads, d, device="cuda").bfloat16()
    rel = torch.randn(rows, g.heads, g.extent(kind), device="cuda").bfloat16()
    sinks = torch.randn(rows, g.heads, device="cuda") + 4
    pack = compile_inkling2_kv_pack_aot(heads=h, input_dtype=torch.bfloat16, kv_format=fmt, max_rows=total)
    step_indices = dtype([0, *range(1+prefix, total)], torch.int64)
    if kind == "global":
        # Non-monotonic physical pages across two separate page tables.
        pages = torch.arange(high, high + units, device="cuda", dtype=torch.int32).flip(0)
        table = torch.zeros(2, units-1, device="cuda", dtype=torch.int32)
        table[0, 0] = pages[0]
        table[1] = pages[1:]
        logical = torch.arange(lengths[1], device="cuda")
        slots = torch.cat((pages[:1].long()*unit, pages[1:][logical//unit].long()*unit + logical%unit))
        def reset_pool():
            tail.fill_(0xA5)
            pack.launch(k, v, slots, pool, scalars=(total,))
        reset_pool()
        assert torch.equal(pool[slots], want)
    else:
        past_slots = torch.arange(prefix, device="cuda") + (high+1)*unit
        slots = torch.cat((dtype([high*unit], torch.int64), (high+1)*unit + positions[1:]%unit))
        step = torch.empty(rows, width, dtype=torch.uint8, device="cuda")
        sk, sv = k[step_indices], v[step_indices]
        pack.launch(sk, sv, torch.arange(rows, device="cuda"), step, scalars=(rows,))
        assert torch.equal(step, want[step_indices])
        def reset_pool():
            tail.fill_(0xA5)
            pack.launch(k[1:1+prefix], v[1:1+prefix], past_slots, pool, scalars=(prefix,))
        reset_pool()
        assert torch.equal(pool[past_slots], want[1:1+prefix])

    # Independent F32 relative-bias / unscaled-sink reference, using the
    # dequantized K1 bytes, not a native BF16 attention implementation.
    ref = torch.empty_like(q)
    for row in range(rows):
        pos = int(positions[row])
        start = 0 if row == 0 else 1
        lo = max(0, pos-g.window+1) if kind == "local" else 0
        keys = kd[start+lo:start+pos+1].float().repeat_interleave(g.heads//h, 1)
        values = vd[start+lo:start+pos+1].float().repeat_interleave(g.heads//h, 1)
        score = torch.einsum("hd,khd->hk", q[row].float(), keys) * g.softmax_scale
        distance = torch.arange(pos-lo, -1, -1, device="cuda")
        score += torch.where(distance[None] < g.extent(kind),
                             rel[row].float()[:, distance.clamp_max(g.extent(kind)-1)], 0)
        p = torch.cat((score, sinks[row,:,None]), 1).softmax(1)[:, :-1]
        ref[row] = torch.einsum("hk,khd->hd", p, values).bfloat16()

    for route in ("decode", "prefill"):
        reader = compile_inkling2_attention_aot(g, kind=kind, route=route, max_rows=rows, kv_format=fmt)
        assert reader.geometry["record_bytes"] == width
        out = torch.empty_like(q)
        scratch = torch.empty(reader.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
        tiles = dtype(list(range(rows)) if route == "decode" else
                      [0, *range(1, rows, prefill_tokens(g))], torch.int32)
        ptrs = tuple(t.data_ptr() for t in (q, pool, out, scratch))
        def run(n):
            nt = n if route == "decode" else (1 if n == 1 else len(tiles))
            if kind == "global":
                reader.launch(q, pool, positions, table, indices, first, tiles, rel, sinks, out, scratch,
                              scalars=(n, units-1, nt))
            else:
                reader.launch(q, step, pool, positions, slots, first, tiles, rel, sinks, out, scratch,
                              scalars=(n, nt))
        with kernel_resolution_guard("Inkling integer reader live counts"):
            single = None
            for n in (1, rows):
                reset_pool()
                out.fill_(float("nan"))
                run(n)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run(n)
                reset_pool()
                out.fill_(float("nan"))
                allocated = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == allocated
                assert tuple(t.data_ptr() for t in (q, pool, out, scratch)) == ptrs
                assert torch.isfinite(out[:n]).all() and torch.count_nonzero(out[:n])
                assert torch.isnan(out[n:]).all()
                cos = torch.nn.functional.cosine_similarity(out[:n].float().flatten(1),
                                                           ref[:n].float().flatten(1), dim=1)
                assert cos.min() >= COS, (route, cos.tolist())
                if n == 1:
                    single = out[:1].clone()
                else:
                    assert torch.equal(single, out[:1])
                if kind == "global":
                    assert torch.equal(pool[slots], want)
                else:
                    expected_ring = torch.full_like(tail, 0xA5)
                    expected_ring[past_slots - high*unit] = want[1:1+prefix]
                    expected_ring[slots[:n] - high*unit] = want[step_indices[:n]]
                    assert torch.equal(tail, expected_ring)
                assert (pool[0] == 0x5A).all()
            if kind == "global" and route == "decode":
                # A long row has a different split count from the short row.
                # Its exact output must not depend on the other request.
                solo = torch.empty_like(out[1:2])
                zero = torch.zeros_like(first[:1])
                reader.launch(q[1:2], pool, positions[1:2], table, indices[1:2],
                              zero, zero, rel[1:2], sinks[1:2], solo, scratch,
                              scalars=(1, units-1, 1))
                assert torch.equal(solo, out[1:2])


def test_mini_checkpoint_projection_records(monkeypatch):
    """Read only two attention weight sets, once; reuse the checkpoint oracle.

    This is a real-weight projection-input gate, not full-model fidelity.
    """
    import json
    import os
    from pathlib import Path

    require_b12x()
    snapshot = os.environ.get("CUTEAFD_INKLING_MINI_SNAPSHOT")
    reference = os.environ.get("CUTEAFD_REFERENCE_SOURCE")
    if not snapshot or not reference:
        pytest.skip("set CUTEAFD_INKLING_MINI_SNAPSHOT and CUTEAFD_REFERENCE_SOURCE")
    monkeypatch.syspath_prepend(reference)
    from families.inkling2_mini import model as mini
    from families.inkling2 import model as small
    from .fixtures.inkling2_reference import relative_attention
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
    from b12x.integration.cuteafd import INKLING2_MINI as g
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot, prefill_tokens
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = mini.Config.from_dict(json.loads((Path(snapshot) / "config.json").read_text()))
    weights = small.Weights(snapshot, "cuda")
    rows = 73
    x = torch.randn(rows, cfg.hidden_size, dtype=torch.bfloat16, device="cuda")
    # Capture the actual reference projection's inputs to relative attention
    # without loading any expert matrices or running an entire model visit.
    captured = []
    def capture(q, k, v, relative, gate, sinks, window):
        captured.append((q.bfloat16(), k.bfloat16(), v.bfloat16(), relative.bfloat16(),
                         sinks.float()))
        return torch.zeros_like(q)
    monkeypatch.setattr(mini, "relative_attention", capture)
    for kind, index in (("local", min(cfg.local_layer_ids)),
                        ("global", min(set(range(cfg.num_hidden_layers)) - set(cfg.local_layer_ids)))):
        prefix = mini.TEXT + f"layers.{index}."
        norm_names = ("attn_norm.weight", "q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight")
        layer = {name.removeprefix(prefix): weights.tensor(name)
                 for name in weights.index if name.startswith(prefix)
                 and (name.removeprefix(prefix).startswith("attn.") or name.removeprefix(prefix) in norm_names)}
        mini.attention((x, x, x), layer, cfg, index)
        del layer
        weights.close()
        q, k, v, rel, sinks = captured.pop()
        assert q.shape == (rows, g.heads, g.head_dim)
        assert k.shape == v.shape == (rows, g.kv_heads, g.head_dim)
        assert all(torch.isfinite(t).all() and torch.count_nonzero(t) for t in (q, k, v, rel, sinks))
        pos = torch.arange(rows, device="cuda")
        first = torch.zeros(rows, dtype=torch.int32, device="cuda")
        for fmt in (("i8",) if kind == "local" else ("i8", "i8:i4", "i4")):
            layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
            width = layout.record_bytes
            unit = g.ring_rows if kind == "local" else g.page_rows
            high = (1 << 31)//(unit*width)+2
            units = (rows+unit-1)//unit
            pool = torch.empty((high*unit+units*unit, width), dtype=torch.uint8, device="cuda")
            tail = pool[high*unit:]
            tail.fill_(0xA5)
            pack = compile_inkling2_kv_pack_aot(heads=g.kv_heads, input_dtype=torch.bfloat16,
                                                kv_format=fmt, max_rows=rows)
            want = pack_gqa_record_torch(k, v, layout)
            kd, vd = unpack_gqa_record_torch(want, layout)
            ref = relative_attention(q.float(), kd.float(), vd.float(), rel.float(),
                                     torch.zeros_like(q, dtype=torch.float32), sinks,
                                     window=g.window if kind == "local" else None) * 2
            dest = pool if kind == "global" else torch.empty_like(want)
            slots = pos + high*unit if kind == "global" else pos
            for count in (1, 9, rows):
                (tail if kind == "global" else dest).fill_(0xA5)
                for start in range(0, rows, count):
                    stop = min(start+count, rows)
                    pack.launch(k[start:stop], v[start:stop], slots[start:stop], dest, scalars=(stop-start,))
                assert torch.equal(dest[slots], want)
            for route in ("decode", "prefill"):
                reader = compile_inkling2_attention_aot(g, kind=kind, route=route,
                                                        max_rows=rows, kv_format=fmt)
                tiles = torch.arange(0, rows, 1 if route == "decode" else prefill_tokens(g),
                                     device="cuda", dtype=torch.int32)
                out = torch.full_like(q, float("nan"))
                scratch = torch.empty(reader.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
                if kind == "global":
                    table = torch.arange(high, high+units, device="cuda", dtype=torch.int32)
                    reader.launch(q, pool, pos, table, first, first, tiles, rel, sinks, out, scratch,
                                  scalars=(rows, units, len(tiles)))
                else:
                    reader.launch(q, dest, pool, pos, pos+high*unit, first, tiles, rel, sinks, out, scratch,
                                  scalars=(rows, len(tiles)))
                    assert torch.equal(tail[:rows], want)
                cosine = torch.nn.functional.cosine_similarity(out.float().flatten(1), ref.flatten(1), 1)
                assert torch.isfinite(out).all() and cosine.min() >= COS, (kind, fmt, route, cosine.min().item())
                print(f"checkpoint layer={index} {kind} {fmt} {route} exact bytes, min cosine={cosine.min().item():.7f}")
    print(f"checkpoint selected tensor reads: {weights.read_bytes} bytes")
