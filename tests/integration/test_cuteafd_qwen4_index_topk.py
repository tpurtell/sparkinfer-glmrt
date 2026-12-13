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
    blocks, pages = limit // 4, -(-limit // 256)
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

    block = torch.arange(blocks, device="cuda")
    for row in range(rows):
        count = (int(positions[row]) + 1) // 4
        slots = table[0 if shared else row][block[:count] // 64] * 64 + block[:count] % 64
        scores = (keys[slots] @ query[row].T).clamp_min(0).sum(1)
        want = scores.sort(descending=True, stable=True).indices[:512].sort().values
        got = out[row]
        assert torch.equal(got[:len(want)].long(), want), (row, int(positions[row]))
        assert (got[len(want):] == -1).all()
