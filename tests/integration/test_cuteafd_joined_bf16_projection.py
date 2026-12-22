"""Two BF16 projections of the same rows in one launch (``compile_bf16_joined_projection_aot``).

``ordered_k16`` returns the bits of two ``compile_bf16_projection_aot`` programs at every row count,
also with ``whole_tile``, which reads 16 rows of ``x`` whatever stands behind the live ones.
``split_k`` sums in another order: its rows do not depend on the batch up to 128 rows, its error is
that of the single programs, and wider batches run those programs.
"""

from __future__ import annotations

import pytest
import torch

from ..conftest import require_b12x

ROWS = (1, 3, 4, 7, 8, 9, 16, 17, 32, 33, 64, 65, 127, 128, 129, 200)
SPLIT_ROWS = 128
CHAIN = [(3072, (512, 768), ("f32", "bf16")), (5632, (512, 1536), ("f32", "bf16"))]
SPLIT = [(3072, (12, 36), ("bf16", "bf16")), (3072, (128, 4), ("bf16", "bf16")),
         (5632, (20, 60), ("bf16", "bf16")), (5632, (40, 120), ("bf16", "bf16")), (5632, (128, 8), ("bf16", "bf16"))]
DTYPE = {"bf16": torch.bfloat16, "f32": torch.float32}


@pytest.fixture(scope="module", autouse=True)
def _b12x():
    require_b12x()


def _case(k, widths, outputs, reduction, whole_tile=False):
    from b12x.integration.cuteafd.native_projection import compile_bf16_joined_projection_aot, compile_bf16_projection_aot

    joined = compile_bf16_joined_projection_aot(input_features=k, output_features=widths, outputs=outputs,
                                                reduction=reduction, whole_tile=whole_tile)
    single = [compile_bf16_projection_aot(input_features=k, output_features=n, output=o) for n, o in zip(widths, outputs)]
    gen = torch.Generator(device="cuda").manual_seed(k + sum(widths))
    x = torch.randn((max(ROWS), k), generator=gen, device="cuda").bfloat16()
    w = [(torch.randn((n, k), generator=gen, device="cuda") / 16).bfloat16() for n in widths]

    def blank():  # one row more than the launch may write
        return [torch.full((max(ROWS) + 1, n), float("nan"), dtype=DTYPE[o], device="cuda") for n, o in zip(widths, outputs)]

    def run_joined(rows, first=0):
        out, source = blank(), x[first:first + max(rows, 16)].clone()
        source[rows:] = float("nan")
        joined.launch(source, *w, *out, scalars=(rows,))
        return _checked(out, rows)

    def run_single(rows):
        out = blank()
        for program, weight, target in zip(single, w, out):
            program.launch(x, weight, target, scalars=(rows,))
        return _checked(out, rows)

    return joined, x, w, run_joined, run_single


def _checked(out, rows):
    torch.cuda.synchronize()
    for o in out:
        assert not torch.isnan(o[:rows]).any() and torch.isnan(o[rows:]).all(), rows
    return [o[:rows] for o in out]


def _same(a, b):
    return all(torch.equal(p.contiguous().view(torch.uint8), q.contiguous().view(torch.uint8)) for p, q in zip(a, b))


@pytest.mark.parametrize("whole_tile", [False, True])
@pytest.mark.parametrize("k,widths,outputs", CHAIN)
def test_chain_pairs_keep_the_single_programs_bits(k, widths, outputs, whole_tile):
    joined, _, _, run_joined, run_single = _case(k, widths, outputs, "ordered_k16", whole_tile)
    assert (joined.geometry["reduction"], joined.geometry["x_rows_min"]) == ("ordered_k16", 16 if whole_tile else 1)
    for rows in ROWS:
        assert _same(run_joined(rows), run_single(rows)), rows


@pytest.mark.parametrize("k,widths,outputs", SPLIT)
def test_split_pairs_are_row_invariant_and_as_exact(k, widths, outputs):
    joined, x, w, run_joined, run_single = _case(k, widths, outputs, "split_k")
    assert (joined.geometry["reduction"], joined.geometry["split_rows"]) == ("split_k", SPLIT_ROWS)
    full = run_joined(SPLIT_ROWS)
    for rows in ROWS:
        got = run_joined(rows)
        if rows <= SPLIT_ROWS:
            assert _same(got, [o[:rows] for o in full]), rows
        else:
            assert _same(got, run_single(rows)), rows
    for first in (1, 5, 60):  # another place in the batch
        assert _same(run_joined(4, first), [o[first:first + 4] for o in full]), first
    for got, single, weight in zip(full, run_single(SPLIT_ROWS), w):
        exact = x[:SPLIT_ROWS].double() @ weight.double().T
        error, base = ((o.double() - exact).pow(2).mean().sqrt() for o in (got, single))
        assert error <= 1.02 * base


def test_unsupported_shapes_are_refused():
    from b12x.integration.cuteafd.native_projection import compile_bf16_joined_projection_aot as compile_pair

    for widths, reduction in (((20, 30), "split_k"), ((20,), "split_k"), ((20, 60), "compensated")):
        with pytest.raises(ValueError):
            compile_pair(input_features=5632, output_features=widths, reduction=reduction)
