"""SM12x GPU checks for #650 Inkling 2 ``*d_live_rows`` decode twins.

Each twin runs at a bucket with the header naming the live rows. Its live rows must be
bit-identical to the exact-row program at the live count, its padded rows must keep a
poison sentinel (no store), persistent state (FIR history, KV ring) must equal the exact
program's, and one captured graph must replay correctly as the header changes.
"""

from __future__ import annotations

import dataclasses
import zlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cutlass")

from ..conftest import require_b12x  # noqa: E402

BUCKETS = (1, 4, 8, 16, 32, 48, 64)


_INT_VIEW = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(_INT_VIEW[t.dtype]) if t.dtype in _INT_VIEW else t


def _equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(_bits(a), _bits(b))


# Output sentinel: finite and exact in BF16 and F32, so a padded row a twin computed from
# NaN-poisoned inputs (NaN) or from finite garbage cannot pass for "not stored".
_SENTINEL = -1032.0


def _poison(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.int32, torch.int64):
        return t.fill_(-7)
    return t.fill_(_SENTINEL)


def _untouched(t: torch.Tensor) -> bool:
    if t.dtype in (torch.int32, torch.int64):
        return bool((t == -7).all())
    return _equal(t, torch.full_like(t, _SENTINEL))


def _seed(*key) -> int:
    """Stable per-case seed (``hash`` of a string is randomized per process)."""
    return zlib.crc32(repr(key).encode()) & 0xFFFF


def _lives(bucket: int) -> list[int]:
    return sorted({1, max(1, bucket // 2), max(1, bucket - 1), bucket})


@pytest.fixture(scope="module")
def device():
    return require_b12x()


def _rowwise(device, name, base, live, inputs, outputs, scalars_at, pad_inputs=()):
    """Exact at ``L`` vs live at a bucket ``B``; outputs are ``[rows, ...]`` tensors."""
    header = torch.zeros(4, dtype=torch.int32, device=device)
    pristine = {name_in: inputs[name_in].clone() for name_in in pad_inputs}

    def pad(rows, bucket):
        # Every case starts from the finite inputs (in place, so a captured graph sees them);
        # only this case's padded rows [rows, bucket) hold garbage the twin must never read.
        for name_in in pad_inputs:
            inputs[name_in].copy_(pristine[name_in])
            inputs[name_in][rows:bucket] = float("nan")

    for bucket in BUCKETS:
        for rows in _lives(bucket):
            pad(rows, bucket)
            ref = [_poison(o.clone()) for o in outputs]
            got = [_poison(o.clone()) for o in outputs]
            base.launch(*inputs.values(), *ref, scalars=scalars_at(rows))
            header[0] = rows
            header[1] = bucket
            live.launch(*inputs.values(), *got, header, scalars=scalars_at(bucket))
            torch.cuda.synchronize()
            for r, g in zip(ref, got):
                assert _equal(g[:rows], r[:rows]), (name, bucket, rows)
                assert _untouched(g[rows:]), (name, bucket, rows)
    # One capture at the widest bucket replays every live count.
    bucket = BUCKETS[-1]
    got = [_poison(o.clone()) for o in outputs]
    pad(bucket, bucket)
    header[0] = bucket
    header[1] = bucket
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        live.launch(*inputs.values(), *got, header, scalars=scalars_at(bucket))
    for rows in (1, 3, 17, 33, bucket):
        for o in got:
            _poison(o)
        pad(rows, bucket)
        header[0] = rows
        graph.replay()
        ref = [_poison(o.clone()) for o in outputs]
        base.launch(*inputs.values(), *ref, scalars=scalars_at(rows))
        torch.cuda.synchronize()
        for r, g in zip(ref, got):
            assert _equal(g[:rows], r[:rows]), (name, "graph", rows)
            assert _untouched(g[rows:]), (name, "graph", rows)


def test_inkling2_norm_clip_gate_residual_router_live(device):
    from b12x.integration.cuteafd.inkling2_clip import compile_inkling2_clip_aot
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_norm_aot
    from b12x.integration.cuteafd.inkling2_residual import compile_inkling2_residual_aot
    from b12x.integration.cuteafd.inkling2_router import compile_inkling2_gate_aot, compile_inkling2_router_aot

    gen = torch.Generator(device=device).manual_seed(650)
    cap = BUCKETS[-1]

    def randn(*shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(shape, generator=gen, device=device) * scale).to(dtype)

    for width, heads, weighted, out_dtype in ((4608, 1, True, torch.bfloat16), (2304, 1, True, torch.bfloat16),
                                              (128, 8, False, torch.float32), (128, 4, False, torch.float32),
                                              (128, 8, False, torch.bfloat16), (128, 4, False, torch.bfloat16)):
        kw = dict(width=width, heads=heads, weighted=weighted, output_dtype=out_dtype)
        base, live = compile_inkling2_norm_aot(**kw), compile_inkling2_norm_aot(**kw, live_rows=True)
        inputs = {"x": randn(cap, heads, width), "w": randn(heads, width, dtype=torch.bfloat16, scale=0.1)}
        _rowwise(device, f"norm_{width}_{heads}", base, live, inputs,
                 [torch.empty(cap, heads, width, dtype=out_dtype, device=device)], lambda r: (r,), ("x",))

    # Small (48 heads, TP1/TP2) runs the F32 clips; Mini's unfused integer-KV chain (24 heads)
    # runs the BF16 clips.
    for q_heads, kv_heads, dtype in ((48, 8, torch.float32), (24, 8, torch.float32), (24, 4, torch.float32),
                                     (48, 8, torch.bfloat16), (24, 8, torch.bfloat16)):
        for local in (True, False):
            for name, heads, dim, threshold, scaled in (("q", q_heads, 128, 128**.5*2, True),
                                                        ("k", kv_heads, 128, 128**.5*2, False),
                                                        ("r", q_heads, 16, 8., True)):
                if name == "k" and not local:
                    continue
                kw = dict(heads=heads, dim=dim, threshold=threshold, scaled=scaled, dtype=dtype,
                          log_floor=0 if local else 128000, log_alpha=0. if local else 0.1)
                base, live = compile_inkling2_clip_aot(**kw), compile_inkling2_clip_aot(**kw, live_rows=True)
                parts = f"{q_heads}_{kv_heads}_{str(dtype).split('.')[-1]}"
                inputs = {"x": randn(cap, heads, dim, scale=8.0, dtype=dtype),
                          "scale": (randn(heads, dim, scale=0.2) + 1).bfloat16(),
                          "positions": torch.randint(0, 300000, (cap,), generator=gen, device=device)}
                _rowwise(device, f"clip_{local}_{name}_{parts}", base, live, inputs,
                         [torch.empty(cap, heads, dim, dtype=dtype, device=device)], lambda r: (r,), ("x",))

    for width in (6144, 3072):
        base = compile_inkling2_gate_aot(width=width, dtype=torch.float32)
        live = compile_inkling2_gate_aot(width=width, dtype=torch.float32, live_rows=True)
        inputs = {"x": randn(cap, width), "gate": randn(cap, width, scale=3.0), "gamma": randn(cap)}
        _rowwise(device, f"gate_{width}", base, live, inputs, [torch.empty(cap, width, device=device)],
                 lambda r: (r,), ("x", "gate"))

    for hidden, queries, candidates, maximum in ((4608, 1, 6, 9), (4608, 3, 9, 9), (2304, 1, 4, 5)):
        base = compile_inkling2_residual_aot(hidden=hidden, queries=queries, max_candidates=maximum)
        live = compile_inkling2_residual_aot(hidden=hidden, queries=queries, max_candidates=maximum, live_rows=True)
        arena = randn(maximum, cap, hidden)
        inputs = {"arena": arena, "addend": randn(cap, hidden), "query": randn(queries, hidden)}
        out = torch.empty(queries, cap, hidden, device=device)
        header = torch.zeros(4, dtype=torch.int32, device=device)
        for bucket in BUCKETS:
            for rows in _lives(bucket):
                ref, got = _poison(out.clone()), _poison(out.clone())
                base.launch(*inputs.values(), ref, scalars=(rows, cap, candidates))
                header[0] = rows
                live.launch(*inputs.values(), got, header, scalars=(bucket, cap, candidates))
                torch.cuda.synchronize()
                # The query pitch is the launch rows: query q's rows start at q * rows.
                ref_rows = ref.view(-1, hidden)[:queries * rows].view(queries, rows, hidden)
                got_rows = got.view(-1, hidden)[:queries * bucket].view(queries, bucket, hidden)
                assert _equal(got_rows[:, :rows], ref_rows), ("residual", hidden, queries, bucket, rows)
                assert _untouched(got_rows[:, rows:]), ("residual", hidden, queries, bucket, rows)

    for experts in (384, 128):
        base = compile_inkling2_router_aot(experts=experts, route_scale=8.)
        live = compile_inkling2_router_aot(experts=experts, route_scale=8., live_rows=True)
        logits = randn(cap, experts, scale=2.0)
        bias = randn(experts, scale=0.05)
        header = torch.zeros(4, dtype=torch.int32, device=device)
        for bucket in BUCKETS:
            for rows in _lives(bucket):
                ids_r, ids_g = (torch.full((cap, 8), -7, dtype=torch.int32, device=device) for _ in range(2))
                w_r, w_g = (_poison(torch.empty((cap, 8), device=device)) for _ in range(2))
                masked = logits.clone()
                masked[rows:bucket] = float("nan")
                base.launch(logits, bias, ids_r, w_r, scalars=(rows,))
                header[0] = rows
                live.launch(masked, bias, ids_g, w_g, header, scalars=(bucket,))
                torch.cuda.synchronize()
                assert torch.equal(ids_g[:rows], ids_r[:rows]) and _equal(w_g[:rows], w_r[:rows]), (experts, bucket, rows)
                # Padded rows publish masked routes; rows past the bucket stay untouched.
                assert bool((ids_g[rows:bucket] == -1).all()) and bool((w_g[rows:bucket] == 0).all())
                assert bool((ids_g[bucket:] == -7).all()) and _untouched(w_g[bucket:])


@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "i8", "i8:i4", "i4"])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_inkling2_kv_pack_live(device, kv_format, input_dtype):
    """KV record writers: a padded row never writes a record (its slot is a real, distinct slot
    here, so a stray write would show), and live rows write the exact program's bytes."""
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

    gen = torch.Generator(device=device).manual_seed(_seed(kv_format, str(input_dtype)))
    cap = BUCKETS[-1]
    for heads in (8, 4):
        kw = dict(heads=heads, input_dtype=input_dtype, kv_format=kv_format)
        base, live = compile_inkling2_kv_pack_aot(**kw), compile_inkling2_kv_pack_aot(**kw, live_rows=True)
        width = [o for o in base.operands if o.name == "cache"][0].shape.split(",")[1].rstrip("]")
        record = int(width.split()[0])
        cache_dtype = torch.bfloat16 if kv_format == "bf16" else torch.uint8
        k = (torch.randn((cap, heads, 128), generator=gen, device=device) * 2).to(input_dtype)
        v = (torch.randn((cap, heads, 128), generator=gen, device=device) * 2).to(input_dtype)
        slots = torch.randperm(3 * cap, generator=gen, device=device)[:cap].to(torch.int64)
        if cache_dtype == torch.uint8:
            initial = torch.randint(0, 256, (3 * cap, record), generator=gen, device=device, dtype=torch.uint8)
        else:
            initial = torch.randn((3 * cap, record), generator=gen, device=device).bfloat16()
        header = torch.zeros(4, dtype=torch.int32, device=device)
        for bucket in BUCKETS:
            for rows in _lives(bucket):
                ref, got = initial.clone(), initial.clone()
                base.launch(k, v, slots, ref, scalars=(rows,))
                header[0] = rows
                header[1] = bucket
                live.launch(k, v, slots, got, header, scalars=(bucket,))
                torch.cuda.synchronize()
                assert _equal(got, ref), (kv_format, str(input_dtype), heads, bucket, rows)
        graph_cache = initial.clone()
        header[0] = cap
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            live.launch(k, v, slots, graph_cache, header, scalars=(cap,))
        for rows in (1, 3, 17, 33, cap):
            graph_cache.copy_(initial)
            ref = initial.clone()
            header[0] = rows
            graph.replay()
            base.launch(k, v, slots, ref, scalars=(rows,))
            torch.cuda.synchronize()
            assert _equal(graph_cache, ref), (kv_format, str(input_dtype), heads, "graph", rows)


def _fir_case(device, gen, width, heads, dynamic, rows, bucket, slots_total=7):
    """``rows`` live rows over three sequences (each in its own history slot) padded to ``bucket``."""
    cuts = sorted({0, rows} | {min(rows, max(1, rows // 3)), min(rows, max(1, 2 * rows // 3))})
    first = torch.zeros(bucket, dtype=torch.int32, device=device)
    slots = torch.full((bucket,), -1, dtype=torch.int64, device=device)
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        first[a:b] = a
        slots[a:b] = (2 * i + 1) % slots_total
    # Padded metadata the twin must never read (rows past the live count exit first).
    first[rows:] = 123456
    slots[rows:] = 1 << 40
    x = torch.randn((bucket, width), generator=gen, device=device)
    x[rows:] = float("nan")
    weight = (torch.randn((4, width) if dynamic else (width, 4), generator=gen, device=device) * 0.3).bfloat16()
    dyn = torch.randn((bucket, heads, 4), generator=gen, device=device) * 0.2
    history = torch.randn((slots_total, 3, width), generator=gen, device=device)
    return x, weight, dyn, history, first, slots


@pytest.mark.parametrize("width,dynamic", [(4608, False), (2304, False), (1024, False), (1024, True),
                                           (512, False), (512, True)])
def test_inkling2_fir_strided_and_replay_live(device, width, dynamic):
    from b12x.integration.cuteafd.inkling2_convolution_replay import compile_inkling2_convolution_replay_aot
    from b12x.integration.cuteafd.inkling2_convolution_strided import compile_inkling2_convolution_strided_aot

    heads = width // 128 if dynamic else 1
    kw = dict(width=width, heads=heads, dynamic=dynamic)
    strided = (compile_inkling2_convolution_strided_aot(**kw),
               compile_inkling2_convolution_strided_aot(**kw, live_rows=True))
    replay = (compile_inkling2_convolution_replay_aot(**kw), compile_inkling2_convolution_replay_aot(**kw, live_rows=True))
    gen = torch.Generator(device=device).manual_seed(width + dynamic)
    header = torch.zeros(4, dtype=torch.int32, device=device)
    slot_stride, lag_stride = 3 * width, width
    for bucket in BUCKETS:
        for rows in _lives(bucket):
            x, weight, dyn, history, first, slots = _fir_case(device, gen, width, heads, dynamic, rows, bucket)
            header[0] = rows
            for mode, (base, live) in (("strided", strided), ("replay", replay)):
                h_ref, h_got = history.clone(), history.clone()
                out_ref = _poison(torch.empty(bucket, width, device=device))
                out_got = _poison(out_ref.clone())
                extra_ref, extra_got = [], []
                scalars_ref, scalars_got = (rows, slot_stride, lag_stride), (bucket, slot_stride, lag_stride)
                if mode == "replay":
                    tape_ref = _poison(torch.empty(64, width, device=device))
                    tape_got = _poison(tape_ref.clone())
                    extra_ref, extra_got = [tape_ref], [tape_got]
                    scalars_ref += (width,)
                    scalars_got += (width,)
                base.launch(x[:rows].contiguous(), weight, dyn, h_ref, first[:rows].contiguous(),
                            slots[:rows].contiguous(), out_ref, *extra_ref, scalars=scalars_ref)
                live.launch(x, weight, dyn, h_got, first, slots, out_got, *extra_got, header, scalars=scalars_got)
                torch.cuda.synchronize()
                label = (mode, width, dynamic, bucket, rows)
                assert _equal(out_got[:rows], out_ref[:rows]) and _untouched(out_got[rows:]), label
                # Every sequence, the last one included, commits exactly the exact program's history.
                assert _equal(h_got, h_ref), label
                if mode == "replay":
                    assert _equal(tape_got[:rows], tape_ref[:rows]) and _untouched(tape_got[rows:]), label

    # One strided capture at the widest bucket replays every live count with identical history.
    bucket = BUCKETS[-1]
    base, live = strided
    x, weight, dyn, history, first, slots = _fir_case(device, gen, width, heads, dynamic, bucket, bucket)
    work_h, work_out = history.clone(), torch.empty(bucket, width, device=device)
    meta_first, meta_slots, work_x = first.clone(), slots.clone(), x.clone()
    header[0] = bucket
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        live.launch(work_x, weight, dyn, work_h, meta_first, meta_slots, work_out, header,
                    scalars=(bucket, slot_stride, lag_stride))
    for rows in (1, 5, 33, bucket):
        x, weight2, dyn2, history, first, slots = _fir_case(device, gen, width, heads, dynamic, rows, bucket)
        work_x.copy_(x)
        meta_first.copy_(first)
        meta_slots.copy_(slots)
        work_h.copy_(history)
        _poison(work_out)
        header[0] = rows
        graph.replay()
        h_ref, out_ref = history.clone(), _poison(torch.empty(bucket, width, device=device))
        base.launch(x[:rows].contiguous(), weight, dyn, h_ref, first[:rows].contiguous(), slots[:rows].contiguous(),
                    out_ref, scalars=(rows, slot_stride, lag_stride))
        torch.cuda.synchronize()
        assert _equal(work_out[:rows], out_ref[:rows]) and _untouched(work_out[rows:]), ("graph", rows)
        assert _equal(work_h, h_ref), ("graph history", rows)


def _attention_inputs(g, kind, kv_format, rows, bucket, context, device, gen):
    """Decode rows over two sequences at long contexts; padded rows carry poison operands."""
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.integration.cuteafd.inkling2_attention import record_bytes

    extent = g.extent(kind)
    q = (torch.randn((bucket, g.heads, g.head_dim), generator=gen, device=device)).bfloat16()
    rel = (torch.randn((bucket, g.heads, extent), generator=gen, device=device) * 2).bfloat16()
    sinks = torch.randn((bucket, g.heads), generator=gen, device=device) * 1.5 + 4
    q[rows:] = float("nan")
    rel[rows:] = float("nan")
    sinks[rows:] = float("nan")
    half = max(1, rows // 2)
    seq = [0] * half + [1] * (rows - half)
    first = [0] * half + [half] * (rows - half)
    base_pos = [context, context // 3 + 7]
    positions = torch.tensor([base_pos[s] + (r - first[r]) for r, s in enumerate(seq)] + [0] * (bucket - rows),
                             dtype=torch.int64, device=device)
    first_t = torch.tensor(first + list(range(rows, bucket)), dtype=torch.int32, device=device)
    tiles = torch.arange(bucket, dtype=torch.int32, device=device)
    width = record_bytes(g, kv_format)

    def records(n):
        """``n`` cache records: random payload, small finite descales (FP32 tail or K1 FP16 group scales)."""
        if kv_format == "bf16":
            return (torch.randn((n, g.record_elems), generator=gen, device=device)).bfloat16()
        out = torch.randint(0, 120, (n, width), generator=gen, device=device, dtype=torch.uint8)
        if kv_format == "fp8":
            out[:, g.record_elems:] = torch.full((n, (width - g.record_elems) // 4), 0.01,
                                                 device=device).view(torch.uint8)
            return out
        lay = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format)
        for offset, groups in ((lay.k_scales_offset, lay.k_groups_per_head),
                               (lay.v_scales_offset, lay.v_groups_per_head)):
            scales = torch.full((n, g.kv_heads * groups), 0.01, dtype=torch.float16, device=device)
            out[:, offset:offset + 2 * g.kv_heads * groups] = scales.view(torch.uint8)
        return out

    if kind == "global":
        pages_per = -(-(context + 64) // g.page_rows)
        page_table = torch.stack([torch.randperm(2 * pages_per, device=device)[:pages_per] for _ in range(2)]).int()
        cache = records(2 * pages_per * g.page_rows)
        indices = torch.tensor(seq + [0] * (bucket - rows), dtype=torch.int32, device=device)
        return dict(q=q, cache=cache, positions=positions, page_table=page_table, indices=indices, first=first_t,
                    tiles=tiles, rel=rel, sinks=sinks), (pages_per,)
    ring = records(2 * g.ring_rows)
    kv_step = records(bucket)
    if kv_format == "bf16":
        kv_step[rows:] = float("nan")
    else:
        kv_step[rows:] = 0xFF  # an integer record a padded commit would visibly corrupt the ring with
    ring_slots = torch.tensor([s * g.ring_rows + positions[r].item() % g.ring_rows for r, s in enumerate(seq)]
                              + [-1] * (bucket - rows), dtype=torch.int64, device=device)
    return dict(q=q, kv_step=kv_step, ring=ring, positions=positions, ring_slots=ring_slots, first=first_t,
                tiles=tiles, rel=rel, sinks=sinks), ()


@pytest.mark.parametrize("geometry", ["small", "small_tp2", "mini"])
@pytest.mark.parametrize("kind,kv_format", [("local", "bf16"), ("local", "i8"), ("global", "bf16"), ("global", "fp8"),
                                            ("global", "i8"), ("global", "i8:i4"), ("global", "i4")])
def test_inkling2_decode_attention_live(device, geometry, kind, kv_format):
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import attention_scratch_bytes, compile_inkling2_attention_aot

    g = {"small": INKLING2_SMALL, "small_tp2": dataclasses.replace(INKLING2_SMALL, heads=24, kv_heads=4),
         "mini": INKLING2_MINI}[geometry]
    kw = dict(kind=kind, route="decode", max_rows=64, kv_format=kv_format)
    base, live = compile_inkling2_attention_aot(g, **kw), compile_inkling2_attention_aot(g, **kw, live_rows=True)
    gen = torch.Generator(device=device).manual_seed(_seed(geometry, kind, kv_format))
    header = torch.zeros(4, dtype=torch.int32, device=device)
    scratch = torch.empty(max(attention_scratch_bytes(g, kind, "decode", 64, 32), 1024), dtype=torch.uint8,
                          device=device)
    for context in (40, 3000):
        for bucket in BUCKETS:
            for rows in _lives(bucket):
                ops, (extra) = _attention_inputs(g, kind, kv_format, rows, bucket, context, device, gen)
                out_ref = _poison(torch.empty((bucket, g.heads, g.head_dim), dtype=torch.bfloat16, device=device))
                out_got = _poison(out_ref.clone())
                header[0] = rows
                if kind == "global":
                    stride = ops["page_table"].shape[1]
                    args = lambda o, n: (o["q"], o["cache"], o["positions"], o["page_table"], o["indices"], o["first"],
                                         o["tiles"], o["rel"], o["sinks"])
                    base.launch(*args(ops, rows), out_ref, scratch, scalars=(rows, stride, rows))
                    live.launch(*args(ops, bucket), out_got, scratch, header, scalars=(bucket, stride, bucket))
                else:
                    ring_ref, ring_got = ops["ring"].clone(), ops["ring"].clone()
                    base.launch(ops["q"], ops["kv_step"], ring_ref, ops["positions"], ops["ring_slots"], ops["first"],
                                ops["tiles"], ops["rel"], ops["sinks"], out_ref, scratch, scalars=(rows, rows))
                    live.launch(ops["q"], ops["kv_step"], ring_got, ops["positions"], ops["ring_slots"], ops["first"],
                                ops["tiles"], ops["rel"], ops["sinks"], out_got, scratch, header,
                                scalars=(bucket, bucket))
                torch.cuda.synchronize()
                label = (geometry, kind, kv_format, context, bucket, rows)
                assert _equal(out_got[:rows], out_ref[:rows]), label
                assert _untouched(out_got[rows:]), label
                if kind == "local":
                    assert _equal(ring_got, ring_ref), label
