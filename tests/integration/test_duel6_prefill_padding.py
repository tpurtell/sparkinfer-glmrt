"""SWA extend on i8 records: masked padding lanes must not reach the output.

The windowed int prefill kernel pads the tail half chunk of a request. Its padding records are
masked, but their bytes still enter the value product as ``0 * scale``, so they have to come from
a live page: a windowed request has long evicted the page of token 0. The harness maps every
logical page outside the windows to one physical page of 0xFF bytes (NaN scales).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))


@pytest.mark.parametrize("kv", ["i8:bf16", "i8:i8"])
@pytest.mark.parametrize("tp", [1, 2])
def test_extend_tail_padding_reads_a_live_page(kv, tp):
    require_b12x()
    from duel6_hy4f_mla import Work, compare

    # Row tiles that reach the last chunk of the sequence: one request, a late start, a batch.
    for ctx, conc, q in ((700, 1, 64), (1500, 1, 70), (900, 40, 3)):
        work = Work("swa_extend", kv, tp, ctx, conc=conc, q=q)
        assert int(work.table.min()) == 0 and bool((work.pool[0] == 0xFF).all())
        out, lse = work.run(conc, q)
        assert torch.isfinite(out).all() and torch.isfinite(lse).all(), (ctx, conc, q)
        rows = list(range(0, conc * q, 7)) + [conc * q - 1]
        ref_out, ref_lse = work.oracle(conc, q, rows)
        got = compare(out[rows], lse[rows], ref_out, ref_lse)
        print("DUEL6_GATE " + json.dumps(dict(gate="extend-padding", kv=kv, tp=tp, ctx=ctx, conc=conc, q=q, **got)))
        assert got["min_cos"] >= 0.9999 and got["max_abs"] < 0.02 and got["max_lse_err"] < 0.02, got
