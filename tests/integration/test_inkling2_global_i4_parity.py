"""Global K1 and BMS i4 prefill and verify parity against one-row decode on identical pages."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def replay(g, fmt, programs, n, start, *, open_tail=False, cuts=(),
           high_pages=False, expect_panel=None, reset_positions=False, sm_count=None):
    from benchmarks.bench_cuteafd_inkling2_attention import _inputs
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, seal_gqa_bms_page_torch
    from b12x.integration.cuteafd.inkling2_attention import prefill_tokens

    count = (start + n + 63) // 64
    total = count * 64
    gen = torch.Generator(device="cuda").manual_seed(415)
    q, rel, sinks, records, _ = _inputs(g, total, "global", gen)
    k, v = records.view(total, 2, g.kv_heads, 128).unbind(1)
    layout = integer_record_layout(g.kv_heads, 128, 128, fmt)
    if fmt.endswith("m"):
        pages = torch.stack([seal_gqa_bms_page_torch(k[i:i+64].contiguous(), v[i:i+64].contiguous(), layout)
                             for i in reversed(range(0, total, 64))])
    else:
        packed = pack_gqa_record_torch(k.contiguous(), v.contiguous(), layout)
        pages = packed.view(count, -1).flip(0)
    if open_tail and fmt.endswith("m"):
        # Open pages consist of ordinary K1 records and a cleared header.
        plain = integer_record_layout(g.kv_heads, 128, 128, fmt.removesuffix("m"))
        packed = pack_gqa_record_torch(k[-64:].contiguous(), v[-64:].contiguous(), plain).flatten()
        pages[0, :len(packed)] = packed
        pages[0, len(packed):].zero_()
    table = torch.arange(count-1, -1, -1, dtype=torch.int32, device="cuda").view(1, -1)
    if high_pages:
        # Make both the row payload and the BMS header cross 2 GiB.
        first_page = (1 << 31) // pages.shape[1] + 1
        pool = pages.new_empty((first_page + count, pages.shape[1]))
        pool[first_page:].copy_(pages)
        pages = pool
        table += first_page
    bounds = (0, *cuts, n)
    table = torch.cat([table.roll(index, dims=1) for index in range(len(bounds)-1)])
    first = torch.empty(n, device="cuda", dtype=torch.int32)
    indices = torch.empty_like(first)
    for index, (a, b) in enumerate(zip(bounds, bounds[1:])):
        first[a:b] = a
        indices[a:b] = index
    pos = torch.arange(start, start+n, device="cuda")
    if reset_positions:
        # A page-aligned cut leaves the next request on its own physical
        # page. The rolled second table maps logical page zero to that page.
        assert len(cuts) == 1 and start + cuts[0] == 64 and count == 2
        pos[cuts[0]:] -= 64
    sm = sm_count or torch.cuda.get_device_properties(0).multi_processor_count
    dec = programs["decode"]
    expected = torch.full_like(q[start:start+n], float("nan"))

    def inputs(route, i, live):
        p = programs[route]
        step = 1 if route == "decode" else prefill_tokens(g)
        tiles = torch.arange(0, live, step, dtype=torch.int32, device="cuda")
        if route == "prefill" and cuts:
            tiles = torch.cat([torch.arange(a, b, step, dtype=torch.int32, device="cuda")
                               for a, b in zip(bounds, bounds[1:])])
        sl = slice(start+i, start+i+live)
        args = (q[sl], pages, pos[i:i+live], table, indices[i:i+live], first[:live], tiles, rel[sl], sinks[sl])
        scalars = (live, count, len(tiles)) + ((sm,) if len(p.scalars) == 4 else ())
        return args, scalars

    with kernel_resolution_guard("Inkling global i4 parity"):
        scratch = torch.empty(dec.scratch_bytes(min(64, n))["scratch"], device="cuda", dtype=torch.uint8)
        for i in range(n):
            args, counts = inputs("decode", i, 1)
            dec.launch(*args, expected[i:i+1], scratch, scalars=counts)
        assert torch.isfinite(expected).all() and expected.count_nonzero()
        for route in ("decode", "prefill"):
            p = programs[route]
            live = min(64, n) if route == "decode" else n
            args, counts = inputs(route, 0, live)
            size = p.scratch_bytes(live)["scratch"]
            guarded = torch.full((size+512,), 0xA5, device="cuda", dtype=torch.uint8)
            tmp = guarded[256:-256]
            out = torch.empty_like(expected[:live])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                p.launch(*args, out, tmp, scalars=counts)
            for captured in (False, True):
                tmp.fill_(0xBB if captured else 0xCC)
                out.fill_(float("nan"))
                if captured:
                    graph.replay()
                else:
                    p.launch(*args, out, tmp, scalars=counts)
                assert (guarded[:256] == 0xA5).all() and (guarded[-256:] == 0xA5).all()
                if route == "prefill" and expect_panel is not None:
                    assert p.geometry["split_prefill"] and p.geometry["max_splits"] == 32
                    # At depth 32 the aligned job area occupies the last 9 KiB.
                    state, budget, cursor, end = tmp[-9 * 1024:][:16].view(torch.int32).tolist()
                    assert state == int(expect_panel), (start, n, captured, state)
                    if expect_panel and start == 0 and n % 512 == 0 and sm == 188:
                        m = prefill_tokens(g) * 2
                        assert budget == (2048 // m * g.kv_heads // sm) * sm // g.kv_heads
                        assert cursor == end == ((512 + m - 1) // m) * (n // 512)
                    if not expect_panel or start != 0 or n % 512:
                        assert budget == 0
                assert torch.isfinite(out).all() and out.count_nonzero()
                bad = out.view(torch.int16) != expected[:live].view(torch.int16)
                assert not bad.any(), (g.heads, fmt, route, start, captured, bad.nonzero()[:8].tolist())


def check_pooled_cases(g, fmt, programs):
    # Unaligned page crossing with a partial group, plus the same
    # positions split across sequences with different page tables.
    replay(g, fmt, programs, 37, 61, open_tail=True, high_pages=True)
    replay(g, fmt, programs, 37, 61, open_tail=True, cuts=(3, 33))

    # Still within one split, but the pooled queue must handle 61..63
    # on a sealed page followed by 0..33 on a different, open page.
    replay(g, fmt, programs, 37, 61, open_tail=True, cuts=(3,), high_pages=True, reset_positions=True)


def check_panel_cases(g, fmt, programs):
    # A mixed-depth packed wave and idle terminal launches, above 2 GiB.
    replay(g, fmt, programs, 1536, 0, open_tail=True, high_pages=True, expect_panel=True)
    # A 2-GiB offset, a partial open page and a one-row pooled tile.
    replay(g, fmt, programs, 513, 0, open_tail=True, high_pages=True, expect_panel=True)
    # A split transition inside one tile uses the queue. The subsequent
    # uniform tile reuses the panel, which must still be intact.
    replay(g, fmt, programs, 513, 384, open_tail=True, expect_panel=True)
    # An interior segment change or a single deep row vetoes the entire panel.
    replay(g, fmt, programs, 513, 0, cuts=(257,), expect_panel=False)
    replay(g, fmt, programs, 513, 3584, open_tail=True, expect_panel=False)


def _run(g):
    from ..conftest import require_b12x
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header

    require_b12x()
    for fmt in ("i4m", "i8:i4m", "i4", "i8:i4"):
        with exportable_compilation():
            programs = {
                route: compile_inkling2_attention_aot(g, kind="global", route=route, kv_format=fmt,
                                                      max_rows=n, split_prefill=route == "prefill")
                for route, n in (("prefill", 4096), ("decode", 64))
            }
        prefill = programs["prefill"]
        assert tuple(s.name for s in prefill.scalars) == ("rows", "table_stride", "tiles", "device_sm_count")
        with TemporaryDirectory() as target:
            stem = "inkling_split_prefill"
            prefill.export_to_c(target, stem, stem)
            validate_exported_header(prefill, Path(target) / f"{stem}.h", stem)
        with torch.cuda.stream(torch.cuda.Stream()):
            check_panel_cases(g, fmt, programs)
            check_pooled_cases(g, fmt, programs)
            # One-page runs must not read a successor. At token 513,
            # split zero fetches the partial open page and split one
            # stops on the preceding sealed page.
            replay(g, fmt, programs, 1, 0, open_tail=True)
            replay(g, fmt, programs, 1, 512, open_tail=True)
            replay(g, fmt, programs, 64, 64)
            replay(g, fmt, programs, 64, 448, open_tail=True)
            replay(g, fmt, programs, 64, 480, open_tail=True)
            # Adjacent pooled group starts in both sign bits and across
            # the warp boundary. The split count also changes at row 32.
            replay(g, fmt, programs, 64, 480, cuts=(31, 33, 63))
            replay(g, fmt, programs, 257, 384, cuts=(31, 127, 129, 201))
            # At 96 SMs the cap is 16. Positions 4095 and 4096 (rows
            # 95 and 96) occupy the same request and the first 128-row
            # stripe, so the queue must serve both shallow and deep jobs.
            replay(g, fmt, programs, 513, 4000, open_tail=True, cuts=(31, 127, 129, 256, 511),
                   sm_count=96, expect_panel=False)
            replay(g, fmt, programs, 4096, 0, expect_panel=True)
            # Five packed runs wrap the pooled worker queue.
            replay(g, fmt, programs, 40, 8192, cuts=(8, 16, 24, 32))
            replay(g, fmt, programs, 64, 16352, open_tail=True)


def test_mini_bms_split_parity():
    from b12x.integration.cuteafd.inkling2_attention import INKLING2_MINI
    _run(INKLING2_MINI)


def test_small_bms_split_parity():
    from b12x.integration.cuteafd.inkling2_attention import INKLING2_SMALL
    _run(INKLING2_SMALL)


def test_split_prefill_contract():
    """CPU-only scratch arithmetic and invalid plan checks, before compilation."""
    from b12x.integration.cuteafd import inkling2_attention as a

    from b12x.integration.cuteafd import _inkling2_split_prefill as split

    for group in (9, 16, 24):
        invalid_g = a.Inkling2Geometry(heads=group, kv_heads=1)
        try:
            a.compile_inkling2_attention_aot(invalid_g, kind="global", route="prefill", kv_format="i4",
                                              max_rows=256, split_prefill=True)
        except ValueError as err:
            assert "GQA group" in str(err)
        else:
            raise AssertionError(group)

    assert a.full_pitch_rows(32) == 64
    for depth in range(2, 65):
        rows = a.full_pitch_rows(depth)
        cells = a.stripe_rows(depth) * a.STRIPES * (depth // 4)
        # Even all-singleton packed sequences fit the existing jobs array
        # and the parallel partial slab without using private slots.
        assert rows * depth <= cells < (rows + 1) * depth
        assert rows <= a.WAVE_ROWS and rows * depth < 65536
        if rows:
            assert rows >= 2 * a.STRIPES * split.DEEP_WORKERS

    for g in (a.INKLING2_MINI, a.INKLING2_SMALL):
        group = g.heads // g.kv_heads
        assert split.panel_pages(32, 512, group) == 64
        for depth in range(2, 65):
            width = split.stripe_rows(depth)
            for chunk in (1, 63, 64, 65, 512, 2048):
                pages = split.panel_pages(depth, chunk, group)
                assert pages * 64 <= (depth // 4) * chunk
                assert pages * g.kv_heads * 32768 <= (width // 2) * depth * g.heads * 128 * 4
            job_bytes = 4 * split.STRIPES * (1 + width * max(1, depth // 4))
            assert a._align(job_bytes + 16) == a._align(job_bytes)
        for rows in (1, 64, 127, 128, 129, 257, 511, 512, 513, 4096):
            for depth in (2, 3, 4, 8, 16, 31, 32, 33, 64):
                scratch = a.attention_scratch_bytes(g, "global", "prefill", rows, depth, split_prefill=True)
                width = 128 if depth <= 32 else 64
                slots = width * 2 * (depth // 4) + width // 2 * depth
                planes = [slots * g.heads * dim * 4 for dim in (128, 1)]
                jobs = 2 * (1 + width * max(1, depth // 4)) * 4
                assert scratch <= 4096 * g.heads * 129 * 4 + 17408
                assert scratch == sum(((size + 1023) // 1024) * 1024 for size in (*planes, jobs))
                assert a.attention_scratch_bytes(g, "global", "prefill", rows, depth) == 1024
        opts = dict(kind="global", route="prefill", kv_format="i4m", max_rows=64, split_prefill=True)
        for invalid in (dict(max_splits=1), dict(route="decode"), dict(kind="local", kv_format="i8"),
                        dict(kv_format="fp8"), dict(split_prefill=1)):
            try:
                a.compile_inkling2_attention_aot(g, **(opts | invalid))
            except ValueError as err:
                assert "split_prefill" in str(err)
            else:
                raise AssertionError(invalid)
