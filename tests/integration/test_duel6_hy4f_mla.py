"""Duel #6 gates for Hy4-flash dense MLA (DSA) and SWA-512 attention on i8 KV records.

Every case runs the real exported program on K1 packed records. Timing is only meaningful
after these pass: an independent float64 oracle on records decoded from raw bytes (output and
LSE), bitwise prefix invariance across burst widths and batch compositions, pool offsets past
2^31 bytes, and CUDA graph replay under frozen kernel resolution with no allocation.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))

KVS = ("i8:bf16", "i8:i8")
DECODE = [(kind, kv, tp) for kv in KVS for tp in (1, 2) for kind in ("swa_decode", "dsa_decode")]
ALL = DECODE + [(kind, kv, tp) for kv in KVS for tp in (1, 2) for kind in ("swa_extend", "draft")] \
    + [("dsa_partial", kv, 2) for kv in KVS]
COS, ABS, LSE = 0.9999, 0.02, 0.02
SANITIZER = "/usr/local/cuda/bin/compute-sanitizer"


def _only(group):
    """``B12X_DUEL6_ONLY=gates|bench|sanitize`` restricts a run to one group of tests."""
    only = os.environ.get("B12X_DUEL6_ONLY")
    if only and only != group:
        pytest.skip(f"B12X_DUEL6_ONLY={only}")
    return require_b12x()


def _id(case):
    return f"{case[0]}-{case[1].replace(':', '_')}-tp{case[2]}"


def _work(kind, kv, tp, ctx, **kw):
    from duel6_hy4f_mla import Work

    return Work(kind, kv, tp, ctx, **kw)


def _check(work, conc, q, label, rows=None, **extra):
    from duel6_hy4f_mla import compare

    out, lse = work.run(conc, q)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    assert torch.count_nonzero(out) > 0.9 * out.numel()   # an i8 code equal to its zero point is 0.0
    pick = list(range(conc * q)) if rows is None else rows
    ref_out, ref_lse = work.oracle(conc, q, pick)
    got = compare(out[pick], lse[pick], ref_out, ref_lse)
    print("DUEL6_GATE " + json.dumps(dict(gate=label, kind=work.kind, kv=work.kv, tp=work.tp, ctx=work.ctx,
                                          conc=conc, q=q, **got, **extra)))
    assert got["min_cos"] >= COS and got["max_abs"] < ABS and got["max_lse_err"] < LSE, got
    return out, lse


@pytest.mark.parametrize("case", ALL, ids=_id)
def test_oracle_and_lse(case):
    """float64 oracle over raw-byte decoded records: flat and peaked attention, short contexts,
    window starts that straddle a tile, and contexts at the split cap."""
    _only("gates")
    kind, kv, tp = case
    if kind == "swa_extend":
        cells = [(700, 1, 150, 1.0), (40, 2, 20, 6.0), (5000, 2, 300, 6.0), (900, 40, 3, 6.0)]
    elif kind == "draft":
        cells = [(2054, 5, 1, 1.0), (97, 3, 1, 6.0)]
    else:
        cells = [(8221, 3, 8, 1.0), (8221, 2, 8, 6.0), (131072, 2, 4, 6.0), (37, 2, 8, 6.0), (513, 3, 6, 1.0),
                 (1, 2, 1, 1.0), (2048, 1, 2, 6.0), (777, 40, 1, 6.0)]   # 40 requests: two probe levels
    for ctx, conc, q, q_std in cells:
        work = _work(kind, kv, tp, ctx, conc=conc, q=q, q_std=q_std)
        rows = None if conc * q <= 64 else list(range(0, conc * q, 37)) + [conc * q - 1]
        _check(work, conc, q, "oracle", rows=rows, q_std=q_std)
        del work


@pytest.mark.parametrize("case", DECODE, ids=_id)
def test_prefix_rows_bitwise_invariant(case):
    """A row's output and LSE bits do not depend on the burst width (Q = 1..8), on its position
    in the launch, or on the other requests in the batch."""
    _only("gates")
    kind, kv, tp = case
    for ctx in (8221, 300, 61, 131072):
        conc, qmax = 5, 8
        work = _work(kind, kv, tp, ctx, conc=conc, q=qmax, q_std=4.0)
        full_out, full_lse = work.run(conc, qmax)
        program, dev = work.program, work.pool.device
        checked = 0
        for width in (1, 2, 4, 6, 8):
            # Requests 0..2 (and a lone request 4) re-issued as bursts of `width` rows that end at
            # row `width - 1` of the full burst: the same visible keys for every kept row.
            for members in ((0, 1, 2), (4,)):
                n = len(members)
                rows = n * width
                out = torch.full((rows, work.heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
                lse = torch.full((rows, work.heads), float("nan"), dtype=torch.float32, device=dev)
                keep = torch.tensor([m * qmax + j for m in members for j in range(width)], device=dev)
                query = work.query[keep].contiguous()
                if work.swa:
                    table = work.table[list(members)].contiguous()
                    lens = torch.full((n,), ctx - qmax + width, dtype=torch.int32, device=dev)
                    cu = torch.arange(0, rows + 1, width, dtype=torch.int32, device=dev)
                    scalars = (rows, n, work.ptw, work.splits)
                else:
                    table = work.table[keep].contiguous()
                    lens = torch.tensor([work.key_count(conc, qmax, int(r)) for r in keep], dtype=torch.int32, device=dev)
                    cu = torch.arange(rows + 1, dtype=torch.int32, device=dev)
                    scalars = (rows, rows, work.ptw, work.splits)
                program.launch(query, work.pool, table, lens, cu, out, lse, work.scratch, scalars=scalars)
                torch.cuda.synchronize()
                assert torch.equal(out.view(torch.int16), full_out[keep].view(torch.int16)), (ctx, width, members)
                assert torch.equal(lse.view(torch.int32), full_lse[keep].view(torch.int32)), (ctx, width, members)
                checked += rows
        print("DUEL6_GATE " + json.dumps(dict(gate="prefix-bitwise", kind=kind, kv=kv, tp=tp, ctx=ctx, rows=checked)))
        del work


@pytest.mark.parametrize("case", ALL, ids=_id)
def test_big_pid_past_2g(case):
    """Live records parked past the 2^31-byte line of the pool; the low pages hold NaN scales."""
    _only("gates")
    kind, kv, tp = case
    from b12x.attention._shared.kv_int_quant import parse_mla_kv_cache

    page_bytes = 64 * parse_mla_kv_cache(kv, latent_dim=512, rope_dim=64).record_bytes
    base = (1 << 31) // page_bytes + 3
    conc, q = (1, 70) if kind == "swa_extend" else ((3, 1) if kind == "draft" else (2, 3))
    work = _work(kind, kv, tp, 1500, conc=conc, q=q, page_base=base, q_std=4.0)
    assert base * page_bytes > (1 << 31)
    work.pool.view(-1)[: 4 * page_bytes].fill_(0xFF)
    table = work.table[work.table >= 0]
    low = int(table.min()) * (page_bytes if work.swa else page_bytes // 64)
    assert low > (1 << 31) or work.swa, low   # SWA maps unused logical pages to the poisoned base page
    _check(work, conc, q, "big-pid", first_live_byte=low)


@pytest.mark.parametrize("case", ALL, ids=_id)
def test_graph_replay_frozen_no_alloc(case):
    """Graphs of several live row counts are captured and replayed with kernel resolution frozen:
    one compiled callable, no allocation, the bits of a direct launch."""
    _only("gates")
    kind, kv, tp = case
    from b12x._lib.runtime_control import kernel_resolution_guard

    cells = {"swa_extend": [(1, 70), (2, 33)], "draft": [(5, 1), (2, 1)]}.get(kind, [(1, 1), (3, 2), (2, 8), (8, 8)])
    conc_max, q_max = max(c for c, _ in cells), max(q for _, q in cells)
    work = _work(kind, kv, tp, 3000, conc=conc_max, q=q_max, q_std=4.0)
    direct = {cell: work.run(*cell, natural=False) for cell in cells[:1]}
    gc.collect()    # a pending collection of an earlier case's tensors would move the allocator counters
    with kernel_resolution_guard("duel6: every live row count reuses the compiled program"):
        direct.update({cell: work.run(*cell, natural=False) for cell in cells[1:]})
        graphs = {cell: work.graph(*cell) for cell in cells}
        torch.cuda.synchronize()
        for _ in range(3):
            for cell in cells:
                rows = cell[0] * cell[1]
                work.out.fill_(float("nan"))
                work.lse.fill_(float("nan"))
                before = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
                graphs[cell].replay()
                torch.cuda.synchronize()
                assert (torch.cuda.memory_allocated(), torch.cuda.memory_reserved()) == before, cell
                assert torch.equal(work.out[:rows].view(torch.int16), direct[cell][0].view(torch.int16)), cell
                assert torch.equal(work.lse[:rows].view(torch.int32), direct[cell][1].view(torch.int32)), cell
    print("DUEL6_GATE " + json.dumps(dict(gate="graph-replay", kind=kind, kv=kv, tp=tp, cells=cells)))


def _sanitize(tool, source):
    run = subprocess.run([SANITIZER, "--tool", tool, "--error-exitcode", "1", sys.executable,
                          str(ROOT / "benchmarks" / "duel6_hy4f_mla.py"), "sanitize", "--path", source],
                         capture_output=True, text=True, timeout=6000)
    text = run.stdout + run.stderr
    assert text.count("DUEL6_SANITIZE ") == 18, text[-3000:]
    summary = [line for line in text.splitlines() if "SUMMARY" in line]
    assert summary, text[-3000:]
    return run.returncode, summary, text


@pytest.mark.parametrize("tool", ["memcheck", "synccheck"])
def test_compute_sanitizer(tool):
    _only("sanitize")
    if os.environ.get("B12X_DUEL6_ONLY") != "sanitize":
        pytest.skip("set B12X_DUEL6_ONLY=sanitize to run compute-sanitizer")
    assert os.access(SANITIZER, os.X_OK), SANITIZER
    code, summary, text = _sanitize(tool, str(ROOT))
    print("DUEL6_GATE " + json.dumps(dict(gate="sanitizer", tool=tool, summary=summary)))
    assert code == 0 and all("0 errors" in line for line in summary), text[-3000:]


def test_compute_sanitizer_racecheck():
    """racecheck audit. The forward and prefill kernels hand record stages between an IO warp and
    the math warps through mbarriers, which racecheck does not model, so it reports hazards on
    the staged record buffers in the baseline tree too. The gate: every reported pair lies inside
    one of those kernels, and every pair is printed with its kernel and PCs so it can be mapped
    to the exported SASS. ``B12X_DUEL6_BASELINE_SOURCE`` adds the baseline tree's count."""
    _only("sanitize")
    if os.environ.get("B12X_DUEL6_ONLY") != "sanitize":
        pytest.skip("set B12X_DUEL6_ONLY=sanitize to run compute-sanitizer")
    import re

    def pairs(source):
        _, summary, text = _sanitize("racecheck", source)
        found = re.findall(r"Race reported between (\w+) access at (\S+?)\+(0x[0-9a-f]+)\s+=+\s+and (\w+) access at (\S+?)\+(0x[0-9a-f]+)", text)
        return summary, found

    def kernel(name):
        return next((k for k in ("Hy4I8MlaForward", "Hy4Fp8MlaForward", "Hy4I8MergeKernel", "Hy4MergeKernel",
                                 "DenseMlaIntPrefillKernel") if k in name), name[-60:])

    summary, cand = pairs(str(ROOT))
    table = sorted({(kernel(p[1]), p[0], p[2], kernel(p[4]), p[3], p[5]) for p in cand})
    report = dict(gate="sanitizer", tool="racecheck", summary=summary, pairs=len(cand), distinct=len(table), table=table)
    base = os.environ.get("B12X_DUEL6_BASELINE_SOURCE")
    if base:
        base_summary, base_pairs = pairs(base)
        report.update(base_summary=base_summary, base_pairs=len(base_pairs))
    print("DUEL6_GATE " + json.dumps(report))
    allowed = ("Hy4I8MlaForward", "Hy4Fp8MlaForward", "DenseMlaIntPrefillKernel")
    assert all(row[0] in allowed and row[3] in allowed and row[0] == row[3] for row in table), report


def test_bench_table():
    """Interleaved timing table against ``B12X_DUEL6_BASELINE_SOURCE`` (the reference arm); this
    tree is the candidate. ``B12X_DUEL6_NEON_R1_SOURCE`` and ``B12X_DUEL6_FABLE_R1_SOURCE`` add the Round 1 arms."""
    _only("bench")
    base = os.environ.get("B12X_DUEL6_BASELINE_SOURCE")
    if not base:
        pytest.skip("set B12X_DUEL6_BASELINE_SOURCE to run the timing table")
    from duel6_hy4f_mla import KINDS, drive

    roots = {"base": base}
    for arm, variable in (("neon_r1", "B12X_DUEL6_NEON_R1_SOURCE"), ("fable_r1", "B12X_DUEL6_FABLE_R1_SOURCE")):
        if os.environ.get(variable):
            roots[arm] = os.environ[variable]
    roots["cand"] = str(ROOT)
    for spec in filter(None, os.environ.get("B12X_DUEL6_KNOB_ARMS", "").split(";")):
        arm, knobs = spec.split("=", 1)     # "name=NAME=value@NAME=value": this tree with knobs
        roots[arm] = f"{ROOT}@{knobs}"
    output = Path(os.environ.get("B12X_DUEL6_OUTPUT", "/out/duel6-table.json"))
    kw = dict(pairs=int(os.environ.get("B12X_DUEL6_PAIRS", "7")))
    if os.environ.get("B12X_DUEL6_KINDS"):
        kw["kinds"] = tuple(os.environ["B12X_DUEL6_KINDS"].split(","))
        assert set(kw["kinds"]) <= set(KINDS)
    if os.environ.get("B12X_DUEL6_KVS"):
        kw["kvs"] = tuple(os.environ["B12X_DUEL6_KVS"].split(","))
    if os.environ.get("B12X_DUEL6_QUICK") == "1":
        kw.update(contexts=(128, 8192, 131072), concurrency=(1, 4, 16), verify_rows=(1, 4, 8), pairs=3)
    assert drive(roots, output, **kw)
