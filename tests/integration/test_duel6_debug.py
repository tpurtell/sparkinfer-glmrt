"""Temporary duel6 debugging probes (not part of the round packet)."""
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))


def test_extend_nan_rows():
    from duel6_hy4f_mla import Work

    for kv in ("i8:bf16",):
        for tp in (1, 2):
            for ctx, conc, q in ((700, 1, 150), (40, 2, 20), (900, 40, 3), (700, 1, 64), (700, 1, 128), (700, 1, 70), (1500, 1, 70)):
                w = Work("swa_extend", kv, tp, ctx, conc=conc, q=q)
                out, lse = w.run(conc, q)
                bad = (~torch.isfinite(out).flatten(1).all(1)).nonzero().flatten().tolist()
                badl = (~torch.isfinite(lse).flatten(1).all(1)).nonzero().flatten().tolist()
                print("DBG " + json.dumps(dict(tp=tp, ctx=ctx, conc=conc, q=q, rows=conc * q, bad_out=bad[:6] + bad[-3:], n_bad=len(bad), n_bad_lse=len(badl))))


def test_replay_flake():
    from duel6_hy4f_mla import Work

    for kind, kv, tp in (("swa_decode", "i8:i8", 1), ("draft", "i8:bf16", 2), ("dsa_decode", "i8:bf16", 2)):
        cells = [(5, 1), (2, 1)] if kind == "draft" else [(1, 1), (3, 2), (2, 8), (8, 8)]
        w = Work(kind, kv, tp, 3000, conc=max(c for c, _ in cells), q=max(q for _, q in cells), q_std=4.0)
        for cell in cells:
            ref = w.run(*cell, natural=False)
            diffs = []
            for i in range(30):
                got = w.run(*cell, natural=False, graph=(i % 2 == 1))
                d = (got[0].view(torch.int16) != ref[0].view(torch.int16))
                dl = (got[1].view(torch.int32) != ref[1].view(torch.int32))
                if d.any() or dl.any():
                    rows = d.flatten(1).any(1).nonzero().flatten().tolist()
                    diffs.append((i, rows[:8], int(d.sum()), int(dl.sum())))
            print("DBG " + json.dumps(dict(kind=kind, kv=kv, tp=tp, cell=cell, n_diff=len(diffs), diffs=diffs[:4])))
