"""uint32 row_map 0xFFFFFFFF sentinels are skipped by expert_partial and Muse TP combine (#237).

``Int64(row_map[i])`` sign-extends a uint32 0xFFFFFFFF to -1, which passed
the old ``row < rows`` guards: expert_partial read up to ``topk*width`` elements
before ``fc2`` and Muse TP combine read ``weights`` and wrote ``out`` before
their bases. Guarded regions must leave their records untouched, valid
regions must stay bitwise identical, and memcheck must stay clean with each
operand in its own allocation.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x
from .._reference.host_stable import randn
from .test_cuteafd_tp_replies import _encode, _rank_regions

ROOT = Path(__file__).resolve().parents[2]
FORMATS = ("bf16", "nvfp4", "fp8")
SENTINEL = 0xFFFFFFFF
TOPK, WIDTH, EXPERTS = 8, 4096, 16


def _guarded(shape, dtype, fill, pad):
    """A view at offset ``pad`` into one allocation whose lead holds ``fill``."""
    count = 1
    for n in shape:
        count *= n
    pool = torch.full((pad + count,), fill, dtype=dtype, device="cuda")
    return pool, pool[pad:].view(*shape)


def _maps(rows):
    """Identity row map and the same map with region 1 set to 0xFFFFFFFF (uint32 views)."""
    valid = torch.arange(rows, dtype=torch.int32)
    sentinel = valid.clone()
    sentinel[1] = -1  # bit pattern 0xFFFFFFFF
    return valid.cuda().view(torch.uint32), sentinel.cuda().view(torch.uint32)


@pytest.mark.parametrize("rotated", (False, True))
@pytest.mark.parametrize("format", FORMATS)
def test_expert_partial_sentinel_rows_skipped(format, rotated):
    require_b12x()
    from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot
    gen = torch.Generator().manual_seed(237)
    rows = 4
    dtype = torch.float16 if rotated else torch.float32
    # The lead pad holds large values a sign-extended row -1 would read.
    _, fc2 = _guarded((rows, TOPK, WIDTH), dtype, 3.0, 2 * TOPK * WIDTH)
    fc2.copy_(randn(rows, TOPK, WIDTH, generator=gen).to(dtype))
    svh = (randn(EXPERTS, WIDTH, generator=gen) * .2 + 1).half().cuda()
    ids = torch.randint(EXPERTS, (rows, TOPK), generator=gen, dtype=torch.int32).cuda()
    expert_map = torch.arange(EXPERTS, dtype=torch.int32, device="cuda")
    program = compile_expert_partial_aot(width=WIDTH, topk=TOPK, format=format, rotated=rotated)
    valid, sentinel = _maps(rows)
    shape = _encode(torch.zeros(1, TOPK, WIDTH), format).shape[1:]
    ref = torch.zeros((rows, *shape), dtype=torch.bfloat16 if format == "bf16" else torch.uint8, device="cuda")
    out = torch.full_like(ref, 0x55 if ref.dtype == torch.uint8 else 7.0)
    program.launch(fc2, svh, ids, expert_map, valid, ref, scalars=[rows, rows, EXPERTS, EXPERTS])
    program.launch(fc2, svh, ids, expert_map, sentinel, out, scalars=[rows, rows, EXPERTS, EXPERTS])
    torch.cuda.synchronize()
    view = (lambda t: t.view(torch.int16)) if out.dtype == torch.bfloat16 else (lambda t: t)
    for region in (0, 2, 3):
        assert torch.equal(view(out[region]), view(ref[region])), region
    # A skipped region is left untouched, exactly like a row >= rows.
    fill = torch.full_like(out[1], 0x55 if out.dtype == torch.uint8 else 7.0)
    assert torch.equal(view(out[1]), view(fill))


@pytest.mark.parametrize("format", FORMATS)
def test_muse_tp_combine_sentinel_rows_skipped(format):
    require_b12x()
    from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
    gen = torch.Generator().manual_seed(2370)
    ranks, rows = 2, 4
    data = _encode(randn(ranks, rows, TOPK, WIDTH, generator=gen), format).cuda()
    w = torch.rand(rows, TOPK, generator=gen)
    w = (w / w.sum(-1, keepdim=True)).cuda()
    _, weights = _guarded((rows, TOPK), torch.float32, 1e4, 4 * TOPK)
    weights.copy_(w)
    norm = (randn(WIDTH, generator=gen) * .1).bfloat16().cuda()
    program = compile_tp_combine_aot(format=format)
    valid, sentinel = _maps(rows)
    ref = torch.empty(rows, WIDTH, dtype=torch.bfloat16, device="cuda")
    program.launch(_rank_regions(data), valid, weights, norm, ref, scalars=[ranks, rows, rows])
    # A sign-extended row -1 would write the WIDTH elements before ``out``.
    pool, out = _guarded((rows, WIDTH), torch.bfloat16, -5.0, 2 * WIDTH)
    program.launch(_rank_regions(data), sentinel, weights, norm, out, scalars=[ranks, rows, rows])
    torch.cuda.synchronize()
    assert (pool[:2 * WIDTH] == -5.0).all(), "guard region before out was written"
    for row in (0, 2, 3):
        assert torch.equal(out[row].view(torch.int16), ref[row].view(torch.int16)), row
    assert (out[1] == -5.0).all(), "row behind a sentinel region was written"


def _sentinel_workload():
    """Each operand in its own cudaMalloc (caching off) so memcheck sees any OOB access."""
    from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot
    from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
    rows, ranks = 4, 2
    valid, sentinel = _maps(rows)
    for format in FORMATS:
        for rotated in (False, True):
            dtype = torch.float16 if rotated else torch.float32
            fc2 = torch.ones(rows, TOPK, WIDTH, dtype=dtype, device="cuda")
            svh = torch.ones(EXPERTS, WIDTH, dtype=torch.float16, device="cuda")
            ids = torch.zeros(rows, TOPK, dtype=torch.int32, device="cuda")
            emap = torch.arange(EXPERTS, dtype=torch.int32, device="cuda")
            shape = _encode(torch.zeros(1, TOPK, WIDTH), format).shape[1:]
            out = torch.zeros((rows, *shape), dtype=torch.bfloat16 if format == "bf16" else torch.uint8,
                              device="cuda")
            program = compile_expert_partial_aot(width=WIDTH, topk=TOPK, format=format, rotated=rotated)
            program.launch(fc2, svh, ids, emap, sentinel, out, scalars=[rows, rows, EXPERTS, EXPERTS])
        data = _encode(torch.ones(ranks, rows, TOPK, WIDTH), format).cuda()
        weights = torch.full((rows, TOPK), 1 / TOPK, device="cuda")
        norm = torch.zeros(WIDTH, dtype=torch.bfloat16, device="cuda")
        out = torch.empty(rows, WIDTH, dtype=torch.bfloat16, device="cuda")
        compile_tp_combine_aot(format=format).launch(
            _rank_regions(data), sentinel, weights, norm, out, scalars=[ranks, rows, rows])
    torch.cuda.synchronize()


def test_row_map_sentinel_memcheck():
    require_b12x()
    tool = shutil.which("compute-sanitizer")
    if tool is None:
        pytest.skip("compute-sanitizer not available")
    code = ("import sys; sys.path.insert(0, %r); "
            "from tests.integration.test_row_map_sentinel_237 import _sentinel_workload; "
            "_sentinel_workload()" % str(ROOT))
    env = {**os.environ, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([tool, "--tool", "memcheck", "--error-exitcode", "91", "--print-limit", "8",
                           sys.executable, "-c", code], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=1800)
    report = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "ERROR SUMMARY: 0 errors" in report, report[-4000:]
