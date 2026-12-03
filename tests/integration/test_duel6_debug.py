"""Temporary duel6 debugging probes (not part of the round packet)."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))


def test_extend_nan_rows():
    from duel6_hy4f_mla import Work, compare

    for kv, tp in (("i8:bf16", 2),):
        for ctx, conc, q in ((700, 1, 64), (1500, 1, 70), (900, 40, 3)):
            for mode in ("poison", "zero", "one_scale"):
                w = Work("swa_extend", kv, tp, ctx, conc=conc, q=q)
                if mode == "zero":
                    w.pool[0].zero_()
                elif mode == "one_scale":
                    w.pool[0] = w.pool[int(w.table.max())]
                out, lse = w.run(conc, q)
                bad = (~torch.isfinite(out).flatten(1).all(1)).nonzero().flatten().tolist()
                rows = [r for r in range(conc * q) if r not in set(bad)][:40] or [0]
                ref_out, ref_lse = w.oracle(conc, q, rows)
                got = compare(out[rows], lse[rows], ref_out, ref_lse)
                print("DBG " + json.dumps(dict(mode=mode, tp=tp, ctx=ctx, conc=conc, q=q, n_bad=len(bad), first_bad=bad[:3],
                                               table_row0=w.table[0].tolist()[:16], **got)))
