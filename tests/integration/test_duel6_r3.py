"""Duel #6 round 3 gates on top of ``test_duel6_hy4f_mla``: query values past the FP16 range
against the float64 oracle, and bitwise row invariance across the CTA-grain choices of the
micro-split SWA kernel."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))

KVS = ("i8:bf16", "i8:i8")
ALL = [(kind, kv, tp) for kv in KVS for tp in (1, 2) for kind in ("swa_decode", "dsa_decode", "swa_extend", "draft")] \
    + [("dsa_partial", kv, 2) for kv in KVS]
COS, ABS, LSE = 0.9999, 0.02, 0.02   # the bars of test_duel6_hy4f_mla, unchanged
Q_GAIN = 2.0 ** 14
LATENT_GAIN = 2.0 ** -7


def _id(case):
    return f"{case[0]}-{case[1].replace(':', '_')}-tp{case[2]}"


def _rescale(work):
    """Query times 2^14, record latent scales times 2^-7 and record RoPE times 2^-14, all exact
    power-of-two edits of the stored bytes: the query leaves the FP16 range while the scores stay
    in an ordinary softmax range. The oracle decodes the edited bytes, so nothing is loosened."""
    lay = work.lay
    work.query.mul_(Q_GAIN)
    rec = work.pool.view(-1, work.rb)
    so = int(lay.latent_scales_offset)
    scales = rec[:, so:so + 16].contiguous().view(torch.float16)
    rec[:, so:so + 16] = (scales.float() * LATENT_GAIN).to(torch.float16).view(torch.uint8)
    if lay.rope_fmt == "i8":
        mo = int(lay.rope_meta_offset)
        meta = rec[:, mo:mo + 8].contiguous().view(torch.float32)
        rec[:, mo:mo + 8] = (meta / Q_GAIN).view(torch.uint8)
    else:
        ro = int(lay.rope_payload_offset)
        rope = rec[:, ro:ro + 128].contiguous().view(torch.bfloat16)
        rec[:, ro:ro + 128] = (rope.float() / Q_GAIN).to(torch.bfloat16).view(torch.uint8)


def _extreme(case):
    # Only swa_decode keeps the query as 2x INT8 planes (15 bits under the per-head peak). The other
    # programs stage the query as scaled FP16; at this score spread they land at about 3x the LSE bar.
    marks = () if case[0] == "swa_decode" else (pytest.mark.xfail(reason="scaled-FP16 query staging", strict=False),)
    return pytest.param(case, id=_id(case), marks=marks)


@pytest.mark.parametrize("case", [_extreme(c) for c in ALL])
def test_oracle_query_past_fp16_range(case):
    """Query values past +-65504 (uniform 2^14 gain) against the float64 oracle at the unchanged bars."""
    require_b12x()
    from duel6_hy4f_mla import Work, compare

    kind, kv, tp = case
    cells = {"swa_extend": [(700, 1, 150), (900, 3, 40)], "draft": [(2054, 5, 1), (97, 3, 1)]}.get(
        kind, [(8221, 3, 8), (513, 2, 6), (37, 2, 8), (2048, 1, 2)])
    for ctx, conc, q in cells:
        work = Work(kind, kv, tp, ctx, conc=conc, q=q, q_std=1.0)
        _rescale(work)
        peak = float(work.query.float().abs().max())
        assert peak > 65504.0, peak
        out, lse = work.run(conc, q)
        assert torch.isfinite(out).all() and torch.isfinite(lse).all()
        ref_out, ref_lse = work.oracle(conc, q)
        got = compare(out, lse, ref_out, ref_lse)
        print("DUEL6_GATE " + json.dumps(dict(gate="oracle-extreme-q", kind=kind, kv=kv, tp=tp, ctx=ctx, conc=conc, q=q,
                                              query_peak=peak, **got)))
        # Outputs carry the 2^-7 latent gain, so the absolute bar is scaled with them.
        assert got["min_cos"] >= COS and got["max_abs"] < ABS * LATENT_GAIN and got["max_lse_err"] < LSE, got
        del work


@pytest.mark.parametrize("case", [(kv, tp) for kv in KVS for tp in (1, 2)], ids=lambda c: f"{c[0].replace(':', '_')}-tp{c[1]}")
def test_swa_rows_bitwise_across_cta_grain(case):
    """Launch widths 1..64 rows select 1, 2 or 4 micro-splits per CTA; a row's bits must not move."""
    require_b12x()
    from duel6_hy4f_mla import Work

    kv, tp = case
    for ctx in (8221, 300, 131072):
        conc, q = 8, 8
        work = Work("swa_decode", kv, tp, ctx, conc=conc, q=q, q_std=4.0)
        full_out, full_lse = work.run(conc, q)
        dev = work.pool.device
        checked = 0
        for members in ((0,), (3,), (0, 1), (1, 2, 3), (0, 1, 2, 3, 4), (2, 3, 4, 5, 6, 7), tuple(range(7))):
            for width in (1, 3, 8):
                n = len(members)
                rows = n * width
                out = torch.full((rows, work.heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
                lse = torch.full((rows, work.heads), float("nan"), dtype=torch.float32, device=dev)
                keep = torch.tensor([m * q + j for m in members for j in range(width)], device=dev)
                table = work.table[list(members)].contiguous()
                lens = torch.full((n,), ctx - q + width, dtype=torch.int32, device=dev)
                cu = torch.arange(0, rows + 1, width, dtype=torch.int32, device=dev)
                work.program.launch(work.query[keep].contiguous(), work.pool, table, lens, cu, out, lse, work.scratch,
                                    scalars=(rows, n, work.ptw, work.splits))
                torch.cuda.synchronize()
                assert torch.equal(out.view(torch.int16), full_out[keep].view(torch.int16)), (ctx, members, width)
                assert torch.equal(lse.view(torch.int32), full_lse[keep].view(torch.int32)), (ctx, members, width)
                checked += rows
        print("DUEL6_GATE " + json.dumps(dict(gate="grain-bitwise", kv=kv, tp=tp, ctx=ctx, rows=checked)))
        del work
