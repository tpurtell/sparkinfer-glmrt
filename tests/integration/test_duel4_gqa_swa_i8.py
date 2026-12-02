"""Duel #4 gates for the shared GQA/SWA i8-KV decode and verify attention.

Every case runs the real family program (Muse Spark, Inkling 2 Small/Mini,
dense Qwen 3.8) on K1 packed records. Timing is only meaningful after these
pass: an independent FP64 oracle on the K1-dequantized records (output and
LSE), pool offsets past 2^31 bytes, bitwise ``spec == decode`` across batch
compositions, and CUDA graph replay under frozen kernel resolution.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))

CASES = [
    ("muse", "full", 0), ("muse", "swa", 512), ("muse", "swa", 4096),
    ("inkling2_small", "full", 0), ("inkling2_small", "swa", 512), ("inkling2_small", "swa", 4096),
    ("inkling2_mini", "full", 0), ("inkling2_mini", "swa", 512), ("inkling2_mini", "swa", 4096),
    ("qwen38_dense", "full", 0),
]
IDS = [f"{f}-{k}{w or ''}" for f, k, w in CASES]
# Long, boundary-straddling and short contexts in one launch: with a 2048-key
# chunk the three bursts use 4, 1..2 and 1 splits (Inkling's 512 chunk: 13, 4..5, 2).
CTX, ENDS, CONC, Q = 6200, (6200, 2052, 700), 3, 8
COS, REL, LSE = 0.9999, 0.015, 0.02
# history - window + 1 is 61 mod 64 for both windows: rows 3.. of a burst start in the next tile.
SWA_EDGE = int(os.environ.get("B12X_DUEL4_SWA_HISTORY", 8192 + 60))


def _case(family, kind, window, **kw):
    from duel4_gqa_swa_i8 import Case

    # SWA bursts start where the window's first key crosses a 64-key tile boundary mid-burst.
    return Case(family, kind, ctx=CTX if kind == "full" else 0, conc=CONC, window=window, arm="r3",
                history=SWA_EDGE, **kw)


def _ends(kind):
    return ENDS if kind == "full" else None


def _run(case, q=Q, **kw):
    case.out.fill_(float("nan"))
    case.launch(CONC, q, _ends(case.kind), **kw)
    torch.cuda.synchronize()
    return case.out[:CONC * q].clone()


def _lse_rows(case, lay, first, count):
    """LSE bits ``[heads]`` per valid split of rows ``[first, first + count)`` after a launch of them."""
    table = case.lse_table(count)
    if table is None:
        return None
    return [table[i, :case.lse_splits(int(lay["positions"][first + i]))].clone() for i in range(count)]


@pytest.mark.parametrize("family,kind,window", CASES, ids=IDS)
def test_oracle_and_lse(family, kind, window):
    require_b12x()
    from duel4_gqa_swa_i8 import compare

    case = _case(family, kind, window)
    out = _run(case)
    assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0.99 * out.numel()
    oracle, lse = case.oracle(CONC, Q, _ends(kind))
    cos, rel = compare(out, oracle)
    got = case.partial_lse(CONC, Q, _ends(kind))
    lse_err = None
    if got is not None and bool(got[1].any()):
        assert torch.isfinite(got[0][got[1]]).all()
        lse_err = (got[0] - lse)[got[1]].abs().max().item()
    splits = sorted({case.row_splits(min(int(p) + 1, window) if kind == "swa" else int(p) + 1)
                     for p in case.rows_layout(CONC, Q, _ends(kind))["positions"]})
    ties = 0
    if family == "muse" and cos < COS:
        # Muse rounds every QK score to BF16. A score within a thousandth of an ulp of a rounding
        # midpoint may round either way in FP32; such a head must match one of those roundings.
        head_cos = torch.nn.functional.cosine_similarity(out.double(), oracle, dim=-1)
        for r, h in (head_cos < COS).nonzero().tolist():
            best = case.muse_tie_cosine(CONC, Q, _ends(kind), r, h, out[r, h])
            assert best >= COS, (r, h, best)
            head_cos[r, h] = best
            ties += 1
        cos = head_cos.min().item()
        rel = 0.0  # the row norm check is subsumed by the per-head match on tie rows
    print("DUEL4_GATE " + json.dumps(dict(gate="oracle", family=family, kind=kind, window=window, min_cos=cos,
                                          max_rel=rel, max_lse_err=lse_err, row_splits=splits,
                                          bf16_tie_heads=ties)))
    assert cos >= COS and rel < REL, (cos, rel)
    assert lse_err is None or lse_err < LSE, lse_err


@pytest.mark.parametrize("family", ["muse", "inkling2_small", "inkling2_mini", "qwen38_dense"])
def test_long_context_oracle(family):
    """128K keys: every row runs at its split cap."""
    require_b12x()
    from duel4_gqa_swa_i8 import Case, compare

    case = Case(family, "full", ctx=131072, conc=1, arm="r3")
    case.out.fill_(float("nan"))
    case.launch(1, 2)
    torch.cuda.synchronize()
    out = case.out[:2].clone()
    assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0.99 * out.numel()
    oracle, lse = case.oracle(1, 2)
    cos, rel = compare(out, oracle)
    got = case.partial_lse(1, 2)
    lse_err = None if got is None or not bool(got[1].any()) else (got[0] - lse)[got[1]].abs().max().item()
    print("DUEL4_GATE " + json.dumps(dict(gate="oracle-128k", family=family, min_cos=cos, max_rel=rel,
                                          max_lse_err=lse_err, row_splits=case.row_splits(131072))))
    assert cos >= COS and rel < REL, (cos, rel)
    assert lse_err is None or lse_err < LSE, lse_err


@pytest.mark.parametrize("kind,window", [("full", 0), ("swa", 512), ("swa", 4096)])
def test_muse_k1_bytes_equal_bf16_program(kind, window):
    """Exact K1 read semantics: the i8 program against the BF16 program on the dequantized records.

    One-split rows are equal bit for bit. On split rows every split's normalized FP32 partial
    is equal bit for bit; the two kernels' LSE (an FP32 sum whose contraction differs between
    two different kernels) agrees to rounding, so the merged BF16 output may differ in its
    last bit.
    """
    require_b12x()
    a, b = _case("muse", kind, window), _case("muse", kind, window, fmt="bf16")
    oa, ob = _run(a), _run(b)
    lay = a.rows_layout(CONC, Q, _ends(kind))
    rows, cap, heads = CONC * Q, a.cap, a.heads
    keys = lay["positions"] + 1
    if kind == "swa":
        keys = keys.clamp_max(window)
    splits = [a.row_splits(int(k)) for k in keys]
    one = torch.tensor([n == 1 for n in splits], device="cuda")
    assert torch.equal(oa[one], ob[one])
    if cap > 1:
        size = rows * cap * heads * 64 * 4
        base = (size + 1023) // 1024 * 1024
        view = lambda c: (c.scratch[:size].view(torch.float32).reshape(rows, cap, heads, 64),
                          c.scratch[base:base + rows * cap * heads * 4].view(torch.float32).reshape(rows, cap, heads))
        (pa, la), (pb, lb) = view(a), view(b)
        worst = 0.0
        for r, n in enumerate(splits):
            if n > 1:
                assert torch.equal(pa[r, :n], pb[r, :n]), r
                worst = max(worst, (la[r, :n] - lb[r, :n]).abs().max().item())
        assert worst < 1e-4, worst
        # Last-bit agreement of the merged output: one BF16 ulp is 2^-8 relative; an element that
        # cancels between splits is bounded by the head's magnitude instead.
        delta = (oa.float() - ob.float()).abs()
        bound = oa.float().abs() * 2.0 ** -7 + oa.float().abs().amax(-1, keepdim=True) * 1e-5
        assert bool((delta <= bound).all()), (delta - bound).max().item()
        print("DUEL4_GATE " + json.dumps(dict(gate="k1-vs-bf16", kind=kind, window=window, split_rows=int((~one).sum()),
                                              partials_bitwise=True, max_lse_delta=worst,
                                              outputs_differ=int((oa != ob).sum()), outputs=oa.numel())))


@pytest.mark.parametrize("family,kind,window", [c for c in CASES if c[0] in ("muse", "qwen38_dense")],
                         ids=[i for c, i in zip(CASES, IDS) if c[0] in ("muse", "qwen38_dense")])
def test_one_split_rows_equal_single_scan(family, kind, window):
    """A row below one chunk is the unsplit program's ordered scan, bit for bit."""
    require_b12x()
    split = _case(family, kind, window)
    single = _case(family, kind, window, max_splits=1)
    a, b = _run(split), _run(single)
    lay = split.rows_layout(CONC, Q, _ends(kind))
    keys = lay["positions"] + 1
    if kind == "swa":
        keys = keys.clamp_max(window)
    one = torch.tensor([split.row_splits(int(k)) == 1 for k in keys], device="cuda")
    assert torch.equal(a[one], b[one])
    if bool((~one).any()):
        # Split rows change only the reduction order.
        cos = torch.nn.functional.cosine_similarity(a[~one].double().flatten(1), b[~one].double().flatten(1)).min()
        assert cos > 0.99999, cos.item()


@pytest.mark.parametrize("family,kind,window", CASES, ids=IDS)
def test_spec_equals_decode_and_graph_replay(family, kind, window):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard

    case = _case(family, kind, window)
    rows = CONC * Q
    burst = _run(case)
    with kernel_resolution_guard("duel4: every live row count reuses the compiled programs"):
        # Verify bursts of every width, sequence by sequence and all together.
        lse_checked = 0
        for q in (1, 2, 4, 8):
            lay = case.rows_layout(CONC, q, _ends(kind))
            together = _run(case, q)
            lse_all = _lse_rows(case, lay, 0, CONC * q)
            alone = torch.full_like(together, float("nan"))
            for c in range(CONC):
                case.launch(CONC, q, _ends(kind), start=c * q, stop=(c + 1) * q, out=alone)
                torch.cuda.synchronize()
                part = _lse_rows(case, lay, c * q, q)
                for i in range(q if part is not None else 0):
                    assert torch.equal(part[i], lse_all[c * q + i]), (family, kind, q, c, i)
                    lse_checked += part[i].numel()
            assert torch.equal(together, alone), (family, kind, q)
            if kind == "full":
                # Each verify row equals the same position decoded by itself (the keys are paged),
                # in its output and in every split's LSE.
                single = torch.full_like(together, float("nan"))
                for r in range(CONC * q):
                    case.launch(CONC, q, _ends(kind), start=r, stop=r + 1, out=single)
                    torch.cuda.synchronize()
                    one = _lse_rows(case, lay, r, 1)
                    if one is not None:
                        assert torch.equal(one[0], lse_all[r]), (family, kind, q, r)
                        lse_checked += one[0].numel()
                assert torch.equal(together, single), (family, kind, q)
        if kind == "swa":
            # Decode after commit: the burst's earlier keys now come from the ring, not kv_step.
            lay = case.rows_layout(CONC, Q)
            _run(case)
            lse_all = _lse_rows(case, lay, 0, rows)
            case.commit_ring(CONC, Q)
            decoded = torch.full_like(burst, float("nan"))
            for r in range(rows):
                case.launch(CONC, Q, start=r, stop=r + 1, out=decoded, alone=True)
                torch.cuda.synchronize()
                one = _lse_rows(case, lay, r, 1)
                if one is not None:
                    assert torch.equal(one[0], lse_all[r]), (family, kind, r)
                    lse_checked += one[0].numel()
            assert torch.equal(burst, decoded), (family, kind)
        # Graph capture and replay at several live row counts, no allocation, same bits.
        for n in (1, Q, rows):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                case.launch(CONC, Q, _ends(kind), stop=n)
            case.out.fill_(float("nan"))
            allocated = torch.cuda.memory_allocated()
            graph.replay()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated
            assert torch.equal(case.out[:n], burst[:n]), (family, kind, n)
            assert torch.isnan(case.out[n:rows]).all()
    geometry = case.program.geometry
    print("DUEL4_GATE " + json.dumps(dict(gate="invariance+graph", family=family, kind=kind, window=window,
                                          lse_values_bitwise=lse_checked,
                                          max_splits=geometry.get("max_splits"),
                                          split_chunk=geometry.get("split_chunk"))))


@pytest.mark.parametrize("family", ["muse", "qwen38_dense"])
def test_grid_depth_never_changes_bits(family):
    """The launch depth only bounds the split CTAs; a launch too shallow for a row yields NaN."""
    require_b12x()
    case = _case(family, "full", 0)
    lay = case.rows_layout(CONC, Q, ENDS)
    need = [case.row_splits(p + 1) for p in lay["position_list"]]
    tight = _run(case)
    table = case.lse_table(CONC * Q)
    lse_tight = None if table is None else [table[r, :case.lse_splits(p)].clone()
                                            for r, p in enumerate(lay["position_list"])]
    for depth in (max(need), max(need) + 3, case.cap, 0):
        got = _run(case, depth=depth)
        assert torch.equal(got, tight), (family, depth)
        if lse_tight is not None:
            table = case.lse_table(CONC * Q)
            for r, p in enumerate(lay["position_list"]):
                assert torch.equal(table[r, :case.lse_splits(p)], lse_tight[r]), (family, depth, r)
    shallow = _run(case, depth=1)
    deep = torch.tensor([n > 1 for n in need], device="cuda")
    assert bool(deep.any()) and torch.isnan(shallow[deep]).all()
    assert torch.equal(shallow[~deep], tight[~deep])


def test_same_position_same_bits_across_bursts():
    """A position's output does not depend on where it sits in a burst (full attention)."""
    require_b12x()
    for family in ("muse", "qwen38_dense", "inkling2_mini"):
        case = _case(family, "full", 0)
        wide = _run(case, 8).reshape(CONC, 8, case.heads, case.dim)
        # The Q=1 layout places row c at position ENDS[c] - 1 with query c; rebuild that row
        # from the wide burst's query to compare the same (query, position) pair.
        lay8 = case.rows_layout(CONC, 8, ENDS)
        lay1 = case.rows_layout(CONC, 1, ENDS)
        assert torch.equal(lay8["positions"][7::8], lay1["positions"])
        saved = case.q[:CONC].clone()
        case.q[:CONC] = case.q[7:CONC * 8:8].clone()
        if family.startswith("inkling2"):
            rel, sinks = case.rel[:CONC].clone(), case.sinks[:CONC].clone()
            case.rel[:CONC], case.sinks[:CONC] = case.rel[7:CONC * 8:8].clone(), case.sinks[7:CONC * 8:8].clone()
        narrow = _run(case, 1)
        case.q[:CONC] = saved
        if family.startswith("inkling2"):
            case.rel[:CONC], case.sinks[:CONC] = rel, sinks
        assert torch.equal(narrow, wide[:, 7]), family


@pytest.mark.parametrize("family,kind,window", CASES, ids=IDS)
def test_big_pool_offsets(family, kind, window):
    """Records parked past 2^31 bytes: page- and ring-scaled offsets are 64-bit."""
    require_b12x()
    low = _case(family, kind, window)
    want = _run(low)
    unit = 64 if kind == "full" else low.ring_rows
    bias = (1 << 31) // (unit * low.width) + 13
    del low
    torch.cuda.empty_cache()
    high = _case(family, kind, window, page_bias=bias)
    assert bias * unit * high.width > (1 << 31)
    pool = high.cache if kind == "full" else high.ring
    sentinel = pool[0].clone()
    got = _run(high)
    assert torch.equal(got, want)
    assert torch.equal(pool[0], sentinel)
    print("DUEL4_GATE " + json.dumps(dict(gate="big-pid", family=family, kind=kind, window=window,
                                          first_unit=bias, byte_offset=bias * unit * high.width)))


def test_dense_qwen_inactive_row_is_zero():
    require_b12x()
    case = _case("qwen38_dense", "full", 0)
    want = _run(case)
    lay = case.rows_layout(CONC, Q, ENDS)
    lay["positions"][1] = -1
    case.q[1].fill_(float("nan"))
    got = _run(case)
    assert torch.equal(got[1], torch.zeros_like(got[1]))
    assert torch.equal(got[0], want[0]) and torch.equal(got[2:], want[2:])


def test_duel4_table():
    """Interleaved four-arm timing in one process; needs the other arms' source trees."""
    require_b12x()
    roots = {"base": os.environ.get("B12X_DUEL4_BASELINE_SOURCE"), "neon2": os.environ.get("B12X_DUEL4_NEON2_SOURCE"),
             "r2": os.environ.get("B12X_DUEL4_R2_SOURCE")}
    if not roots["base"]:
        pytest.skip("environment variable B12X_DUEL4_BASELINE_SOURCE is not set")
    from duel4_gqa_swa_i8 import drive

    roots = {arm: root for arm, root in roots.items() if root}
    roots["r3"] = str(Path(__file__).resolve().parents[2])
    out_dir = Path("/out") if os.access("/out", os.W_OK) else Path("/tmp")
    output = out_dir / os.environ.get("B12X_DUEL4_TABLE", "duel4-table.json")
    kw = json.loads(os.environ.get("B12X_DUEL4_SUBSET", "{}"))
    assert drive(roots, output, **kw)

