"""Two BF16 projections of the same rows in one launch (``compile_bf16_joined_projection_aot``).

``ordered_k16`` returns the bits of two ``compile_bf16_projection_aot`` programs at every row count and
reads whole tiles of ``x`` whatever stands behind the live rows. ``split_k`` sums in another order: its
error is that of the single programs. One kernel serves 1 to 128 rows, so a row's bits do not depend on
the batch. Wider batches, prefill's, run the single programs' kernels in the same program.

Reads past the end: every operand ends at an unmapped page, so a read or write behind it faults. Memcheck of Compute
Sanitizer 2026.1 and 2026.2 did not report such TMA reads of this kernel. A fault ends the CUDA context, hence
processes of their own.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ..conftest import require_b12x

ROWS = (1, 3, 4, 7, 8, 9, 15, 16, 17, 32, 33, 63, 64, 65, 127, 128, 129, 200, 1000, 2752, 4095, 4096)  # prefill units have up to 4096
DECODE_ROWS = 128
CHAIN = [(3072, (512, 768), ("f32", "bf16")), (5632, (512, 1536), ("f32", "bf16"))]
SPLIT = [(3072, (12, 36), ("bf16", "bf16")), (3072, (24, 72), ("bf16", "bf16")), (3072, (128, 4), ("bf16", "bf16")),
         (5632, (20, 60), ("bf16", "bf16")), (5632, (40, 120), ("bf16", "bf16")), (5632, (128, 8), ("bf16", "bf16"))]
DTYPE = {"bf16": torch.bfloat16, "f32": torch.float32}


@pytest.fixture(scope="module", autouse=True)
def _b12x():
    require_b12x()


def _case(k, widths, outputs, reduction):
    from b12x.integration.cuteafd.native_projection import compile_bf16_joined_projection_aot, compile_bf16_projection_aot

    joined = compile_bf16_joined_projection_aot(input_features=k, output_features=widths, outputs=outputs,
                                                reduction=reduction)
    single = [compile_bf16_projection_aot(input_features=k, output_features=n, output=o) for n, o in zip(widths, outputs)]
    gen = torch.Generator(device="cuda").manual_seed(k + sum(widths))
    x = torch.randn((max(ROWS), k), generator=gen, device="cuda").bfloat16()
    w = [(torch.randn((n, k), generator=gen, device="cuda") / 16).bfloat16() for n in widths]

    def blank():  # one row more than the launch may write
        return [torch.full((max(ROWS) + 1, n), float("nan"), dtype=DTYPE[o], device="cuda") for n, o in zip(widths, outputs)]

    def run_joined(rows, first=0):
        out, source = blank(), torch.empty((_x_rows(joined, rows), k), dtype=x.dtype, device=x.device)
        source[:rows] = x[first:first + rows]
        source[rows:] = float("nan")
        joined.launch(source, *w, *out, scalars=(rows,))
        return _checked(out, rows)

    def run_single(rows):
        out = blank()
        for program, weight, target in zip(single, w, out):
            program.launch(x, weight, target, scalars=(rows,))
        return _checked(out, rows)

    return joined, x, w, run_joined, run_single


def _x_rows(program, rows):
    """The rows of ``x`` that the program's geometry asks for."""
    tile = program.geometry["x_tile_rows"]
    return -(-rows // tile) * tile if rows <= program.geometry["decode_rows"] else rows


def _checked(out, rows):
    torch.cuda.synchronize()
    for o in out:
        assert not torch.isnan(o[:rows]).any() and torch.isnan(o[rows:]).all(), rows
    return [o[:rows] for o in out]


def _same(a, b):
    return all(torch.equal(p.contiguous().view(torch.uint8), q.contiguous().view(torch.uint8)) for p, q in zip(a, b))


@pytest.mark.parametrize("k,widths,outputs", CHAIN)
def test_chain_pairs_keep_the_single_programs_bits(k, widths, outputs):
    joined, _, _, run_joined, run_single = _case(k, widths, outputs, "ordered_k16")
    assert (joined.geometry["reduction"], joined.geometry["decode_rows"]) == ("ordered_k16", DECODE_ROWS)
    full = run_joined(DECODE_ROWS)
    for rows in ROWS:
        got = run_joined(rows)
        assert _same(got, run_single(rows)), rows
        assert rows > DECODE_ROWS or _same(got, [o[:rows] for o in full]), rows


@pytest.mark.parametrize("k,widths,outputs", SPLIT)
def test_split_pairs_are_row_invariant_and_as_exact(k, widths, outputs):
    joined, x, w, run_joined, run_single = _case(k, widths, outputs, "split_k")
    assert (joined.geometry["reduction"], joined.geometry["decode_rows"]) == ("split_k", DECODE_ROWS)
    full = run_joined(DECODE_ROWS)
    for rows in ROWS:
        got = run_joined(rows)
        if rows <= DECODE_ROWS:
            assert _same(got, [o[:rows] for o in full]), rows
        else:
            assert _same(got, run_single(rows)), rows
    for first in (1, 5, 60):  # another place in the batch
        assert _same(run_joined(4, first), [o[first:first + 4] for o in full]), first
    for got, single, weight in zip(full, run_single(DECODE_ROWS), w):
        exact = x[:DECODE_ROWS].double() @ weight.double().T
        error, base = ((o.double() - exact).pow(2).mean().sqrt() for o in (got, single))
        assert error <= 1.02 * base


GUARD_ROWS = (1, 4, 15, 16, 17, 33, 63, 64, 65, 128, 129, 200, 2752, 4095, 4096)
GUARDED = [(*shape, "ordered_k16") for shape in CHAIN] + [(5632, (20, 60), ("bf16", "bf16"), "split_k"),
                                                         (5632, (128, 8), ("bf16", "bf16"), "split_k")]


def _guarded(size):
    """``size`` device bytes that end at an unmapped page, up to 15 bytes before it: operands are 16-byte aligned."""
    import cuda.bindings.driver as d

    def ok(result):
        assert result[0] == d.CUresult.CUDA_SUCCESS, result
        return result[1] if len(result) == 2 else None

    prop = d.CUmemAllocationProp()
    prop.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = torch.cuda.current_device()
    page = ok(d.cuMemGetAllocationGranularity(prop, d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
    held = -(-size // page) * page  # a page is a multiple of 16 bytes
    base = ok(d.cuMemAddressReserve(held + page, 0, 0, 0))
    ok(d.cuMemMap(base, held, 0, ok(d.cuMemCreate(held, prop, 0)), 0))
    access = d.CUmemAccessDesc()
    access.location = prop.location
    access.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    ok(d.cuMemSetAccess(base, held, [access], 1))
    address = int(base) + held - -(-size // 16) * 16
    return SimpleNamespace(data_ptr=lambda: address, size=size)


def _copy(target, source, size):
    import cuda.bindings.driver as d

    result = d.cuMemcpyDtoD(target.data_ptr(), source.data_ptr(), size)
    assert result[0] == d.CUresult.CUDA_SUCCESS, result


def _guarded_launch(case, rows, missing):
    """``missing`` rows fewer in ``x`` than the program may read."""
    joined, x, w, run_joined, _ = case
    assert joined.geometry["x_tile_rows"] == {"ordered_k16": 32, "split_k": 1}[joined.geometry["reduction"]]
    want = run_joined(rows)
    source = x[:_x_rows(joined, rows) - missing].clone()
    source[rows:] = float("nan")
    operands = [_guarded(t.nbytes) for t in (source, *w, *want)]
    for target, tensor in zip(operands, (source, *w)):
        _copy(target, tensor, tensor.nbytes)
    print("guarded launch", rows, flush=True)
    joined.launch(*operands, scalars=(rows,))
    torch.cuda.synchronize()
    got = [torch.empty_like(o) for o in want]
    for target, tensor in zip(got, operands[3:]):
        _copy(target, tensor, tensor.size)
    torch.cuda.synchronize()
    assert _same(got, want), rows


def _run_guarded(case, rows, missing=0):
    return subprocess.run([sys.executable, "-m", __name__, *map(str, (case, missing, *rows))], capture_output=True,
                          text=True, timeout=600, cwd=Path(__file__).resolve().parents[2])


@pytest.mark.parametrize("case", range(len(GUARDED)))
def test_nothing_behind_the_operands_is_touched(case):
    done = _run_guarded(case, GUARD_ROWS)
    assert done.returncode == 0 and "guarded ok" in done.stdout, done.stdout[-500:] + done.stderr[-1500:]


@pytest.mark.parametrize("case,rows", [(0, 33), (1, 4), (1, 33), (2, 4), (1, 4096), (2, 4096)])
def test_the_guard_page_catches_one_missing_row(case, rows):
    done = _run_guarded(case, [rows], missing=1)
    assert done.returncode != 0 and "guarded launch" in done.stdout and "guarded ok" not in done.stdout, done.stdout
    assert "CUDA" in done.stderr, done.stderr[-1500:]


def test_unsupported_shapes_are_refused():
    from b12x.integration.cuteafd.native_projection import compile_bf16_joined_projection_aot as compile_pair

    for widths, reduction in (((20, 30), "split_k"), ((20,), "split_k"), ((20, 60), "compensated")):
        with pytest.raises(ValueError):
            compile_pair(input_features=5632, output_features=widths, reduction=reduction)


if __name__ == "__main__":
    shape, short, *counts = map(int, sys.argv[1:])
    programs = _case(*GUARDED[shape])
    for count in counts:
        _guarded_launch(programs, count, short)
    print("guarded ok", flush=True)
