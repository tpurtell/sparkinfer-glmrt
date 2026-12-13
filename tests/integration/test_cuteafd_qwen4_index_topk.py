"""QSA block selection against an exact integer oracle, with poisoned scratch."""
import pytest
import torch

from ..conftest import require_b12x


@pytest.mark.parametrize("max_rows, rows", ((64, 1), (64, 64), (4096, 300)))
@pytest.mark.parametrize("shared", (True, False))
def test_index_topk_matches_integer_oracle(max_rows, rows, shared):
    require_b12x()
    from b12x.integration.cuteafd import qwen4_attention as qa
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    context = 1 << 20
    program = qa.compile_qwen4_index_topk_aot(g, max_rows=max_rows, max_context=context)
    gen = torch.Generator(device="cuda").manual_seed(753)
    # Small integers keep every dot product exact in FP32 and make ties common.
    draw = lambda *shape: torch.randint(-2, 3, shape, generator=gen, device="cuda", dtype=torch.float32)  # noqa: E731
    limit = 140_000
    pages = -(-limit // 256)
    keys, query = draw(pages * 64, 128), draw(rows, 4, 128)
    table = torch.stack([torch.randperm(pages, generator=gen, device="cuda") for _ in range(1 if shared else rows)])
    edges = [limit - 1, 2, 2050, 2051, 2302, 2303, 2304, 8191, 8192, 33_023, 131_070, 131_071, 131_072]
    positions = torch.randint(0, limit, (rows,), generator=gen, device="cuda")
    positions[:len(edges)] = torch.tensor(edges[:rows], device="cuda")
    out = torch.full((rows, 512), -7, dtype=torch.int32, device="cuda")
    # 0x7F7F7F7F outranks every real score, so one stale read changes the selection.
    scratch = torch.full((program.scratch_bytes(max_rows)["scratch"],), 0x7F, dtype=torch.uint8, device="cuda")
    program.launch(query.bfloat16(), positions, keys.bfloat16(), table.int().contiguous(), out, scratch,
                   scalars=(rows, 0 if shared else pages))

    _check(out, keys, query, positions, table.expand(rows, -1))


@pytest.mark.parametrize("live_rows", (False, True))
def test_index_topk_graphs_follow_a_growing_page_table(live_rows):
    """Decode keeps one captured graph per table stride; a growing context moves between them."""
    require_b12x()
    from b12x.integration.cuteafd import qwen4_attention as qa
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    rows, pages, page_tokens = 8, 1024, 256
    program = qa.compile_qwen4_index_topk_aot(g, max_rows=64, max_context=1 << 20, live_rows=live_rows)
    gen = torch.Generator(device="cuda").manual_seed(764)
    draw = lambda *shape: torch.randint(-2, 3, shape, generator=gen, device="cuda", dtype=torch.float32)  # noqa: E731
    keys, query = draw(pages * 64, 128), draw(rows, 4, 128)
    owned = torch.stack([torch.randperm(pages, generator=gen, device="cuda") for _ in range(rows)]).int()
    positions = torch.zeros(rows, dtype=torch.int64, device="cuda")
    table = torch.zeros(rows * pages, dtype=torch.int32, device="cuda")
    out = torch.zeros((rows, 512), dtype=torch.int32, device="cuda")
    scratch = torch.empty((program.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device="cuda")
    live = (torch.tensor([rows], dtype=torch.uint32, device="cuda"),) if live_rows else ()
    index_q, index_cache, graphs = query.bfloat16(), keys.bfloat16(), {}

    # Across 32 -> 64 -> ... -> 512 pages, then back once the long request leaves.
    for longest in (8190, 8191, 8192, 8193, 16_383, 16_384, 16_385, 32_767, 32_768, 131_071, 8191, 16_384):
        positions.copy_(longest - torch.arange(rows, device="cuda") * 700)
        stride = 1 << (longest // page_tokens).bit_length()
        table.fill_(0)
        for row in range(rows):
            held = int(positions[row]) // page_tokens + 1
            table[row * stride:row * stride + held] = owned[row, :held]
        if stride not in graphs:
            graphs[stride] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[stride]):
                program.launch(index_q, positions, index_cache, table, out, scratch, *live, scalars=(rows, stride))
        scratch.fill_(0x7F)
        out.fill_(-7)
        graphs[stride].replay()
        _check(out, keys, query, positions, owned)
    assert sorted(graphs) == [32, 64, 128, 256, 512]


def _check(out, keys, query, positions, table):
    for row in range(len(out)):
        count = (int(positions[row]) + 1) // 4
        block = torch.arange(count, device="cuda")
        slots = table[row][block // 64] * 64 + block % 64
        scores = (keys[slots] @ query[row].T).clamp_min(0).sum(1)
        want = scores.sort(descending=True, stable=True).indices[:512].sort().values
        got = out[row]
        assert torch.equal(got[:len(want)].long(), want), (row, int(positions[row]))
        assert (got[len(want):] == -1).all()
