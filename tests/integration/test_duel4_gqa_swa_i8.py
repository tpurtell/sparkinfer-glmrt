"""Verification gates for shared GQA/SWA i8-KV decode and speculative-verify attention.

Covers Muse Spark, Inkling 2 Small/Mini, and dense Qwen 3.8 on native K1
packed records across full/paged and SWA/ring layouts:
  - Strict independent FP64 oracle (output & LSE) across short, tile-crossing SWA
    (``history=8252``), production windows (Muse SWA 2048, Inkling 2 local 1024),
    and 128K contexts
  - K1 dequantization parity vs native BF16 program on Muse
  - One-split rows bitwise equal single-scan program
  - Strict bitwise ``spec == decode`` across Q=1,2,4,8 and boundary transitions
    (``lo_tile`` SWA transition at ``4158->4159``, split-chunk transitions)
  - Multi-live-count CUDA graph capture/replay under ``kernel_resolution_guard``
  - 64-bit addressing for pool-scaled offsets past ``2^32`` bytes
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
    ("muse", "full", 0), ("muse", "swa", 512), ("muse", "swa", 2048), ("muse", "swa", 4096),
    ("inkling2_small", "full", 0), ("inkling2_small", "swa", 512),
    ("inkling2_small", "swa", 1024), ("inkling2_small", "swa", 4096),
    ("inkling2_mini", "full", 0), ("inkling2_mini", "swa", 512),
    ("inkling2_mini", "swa", 1024), ("inkling2_mini", "swa", 4096),
    ("qwen38_dense", "full", 0),
]
IDS = [f"{f}-{k}{w or ''}" for f, k, w in CASES]
CTX, ENDS, CONC, Q = 6200, (6200, 2052, 400), 3, 8
COS, REL, LSE = 0.9999, 0.015, 0.02
# history - window + 1 == 61 (mod 64) for all power-of-two windows (512, 1024, 2048, 4096):
# rows 0..2 stay in one 64-key lo_tile while rows 3..7 cross into the next 64-key tile.
SWA_EDGE = 8192 + 60


def _case(family, kind, window, **kw):
    from duel4_gqa_swa_i8 import Case

    history = kw.pop("history", SWA_EDGE)
    return Case(family, kind, ctx=CTX if kind == "full" else 0, conc=CONC, window=window,
                arm="split", history=history, **kw)


def _ends(kind):
    return ENDS if kind == "full" else None


def _run(case, q=Q, **kw):
    case.out.fill_(float("nan"))
    case.launch(CONC, q, _ends(case.kind), **kw)
    torch.cuda.synchronize()
    return case.out[:CONC * q].clone()


@pytest.mark.parametrize("family,kind,window", CASES, ids=IDS)
def test_oracle_and_lse(family, kind, window):
    """Strict independent FP64 oracle gate (output cosine/rel-L2 and split LSE).

    ``Case`` seeds its fixture on a CPU generator so SM120 (188 SMs) and SM121
    (48 SMs) run the exact same inputs without widening any threshold. Under
    Muse's discontinuous BF16 QK-score rounding, an SM-count-dependent CUDA
    Philox draw on SM121 placed one dominant key +0.63 FP32 ULP above the 84.25
    BF16 midpoint where hardware BF16 HMMA rounds either way identically across
    split-i8, single-scan-i8, and BF16 programs.
    """
    require_b12x()
    import hashlib
    from duel4_gqa_swa_i8 import compare

    case = _case(family, kind, window)
    fixture_sha = hashlib.sha256(
        case.q[:CONC * Q].contiguous().view(torch.int16).cpu().numpy().tobytes()
    ).hexdigest()[:12]
    out = _run(case)
    assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0.99 * out.numel()
    oracle, lse = case.oracle(CONC, Q, _ends(kind))
    cos, rel = compare(out, oracle)
    got = case.partial_lse(CONC, Q, _ends(kind))
    lse_err = None if got is None else (got - lse).abs().max().item()
    splits = sorted({case.row_splits(min(int(p) + 1, window) if kind == "swa" else int(p) + 1)
                     for p in case.rows_layout(CONC, Q, _ends(kind))["positions"]})
    print("DUEL4_GATE " + json.dumps(dict(gate="oracle", family=family, kind=kind, window=window,
                                          fixture_sha=fixture_sha, min_cos=cos,
                                          max_rel=rel, max_lse_err=lse_err, row_splits=splits)))
    assert cos >= COS and rel < REL, (cos, rel)
    if got is not None:
        assert torch.isfinite(got).all() and lse_err < LSE, lse_err


@pytest.mark.parametrize("family", ["muse", "inkling2_small", "inkling2_mini", "qwen38_dense"])
def test_long_context_oracle(family):
    """128K keys: every row runs at its split cap."""
    require_b12x()
    from duel4_gqa_swa_i8 import Case, compare

    case = Case(family, "full", ctx=131072, conc=1, arm="split")
    case.out.fill_(float("nan"))
    case.launch(1, 2)
    torch.cuda.synchronize()
    out = case.out[:2].clone()
    assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0.99 * out.numel()
    oracle, lse = case.oracle(1, 2)
    cos, rel = compare(out, oracle)
    got = case.partial_lse(1, 2)
    lse_err = None if got is None else (got - lse).abs().max().item()
    print("DUEL4_GATE " + json.dumps(dict(gate="oracle-128k", family=family, min_cos=cos, max_rel=rel,
                                          max_lse_err=lse_err, row_splits=case.row_splits(131072))))
    assert cos >= COS and rel < REL, (cos, rel)
    if got is not None:
        assert lse_err < LSE, lse_err


def test_production_window_contracts():
    """Verify CuteAFD production SWA windows select the exact documented paths.

    - Muse SWA ``window=2048`` (ring 2112): compiles to the 2-split path
      (``max_splits=2, split_chunk=1024``).
    - Inkling 2 local ``window=1024``: intentionally stays on the base tiled
      single-row kernel (``use_verify_i8=False`` because ``window <= 1024``).
    """
    require_b12x()
    from b12x.integration.cuteafd._inkling2_kernels import InklingGqaAttention

    muse_swa = _case("muse", "swa", 2048)
    assert muse_swa.ring_rows == 2112
    assert muse_swa.program.geometry["max_splits"] == 2
    assert muse_swa.program.geometry["split_chunk"] == 1024
    assert muse_swa.program.geometry["per_row_splits"] is True

    for family in ("inkling2_small", "inkling2_mini"):
        ink_local = _case(family, "swa", 1024)
        g = ink_local.g
        attn = InklingGqaAttention(
            heads=g.heads, kv_heads=g.kv_heads, tokens=1, window=1024, paged=False,
            extent=1024, softmax_scale=g.softmax_scale, direct=True,
            page_rows=g.page_rows, ring_rows=ink_local.ring_rows, kv_format="i8",
        )
        assert attn.use_verify_i8 is False, f"{family} local window=1024 should stay on base kernel"
        assert ink_local.program.geometry.get("max_splits", 1) == 1


@pytest.mark.parametrize("kind,window", [("full", 0), ("swa", 512), ("swa", 2048), ("swa", 4096)])
def test_muse_k1_bytes_equal_bf16_program(kind, window):
    """Exact K1 read semantics: i8 program vs BF16 program on K1-dequantized records."""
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
        delta = (oa.float() - ob.float()).abs()
        bound = oa.float().abs() * 2.0 ** -7 + oa.float().abs().amax(-1, keepdim=True) * 1e-5
        assert bool((delta <= bound).all()), (delta - bound).max().item()
        print("DUEL4_GATE " + json.dumps(dict(gate="k1-vs-bf16", kind=kind, window=window, split_rows=int((~one).sum()),
                                              partials_bitwise=True, max_lse_delta=worst,
                                              outputs_differ=int((oa != ob).sum()), outputs=oa.numel())))


@pytest.mark.parametrize("family,kind,window", [c for c in CASES if c[0] in ("muse", "qwen38_dense")],
                         ids=[i for c, i in zip(CASES, IDS) if c[0] in ("muse", "qwen38_dense")])
def test_one_split_rows_equal_single_scan(family, kind, window):
    """A row below one chunk equals the unsplit single-scan program bit for bit."""
    require_b12x()
    split = _case(family, kind, window)
    single = _case(family, kind, window, max_splits=1)
    a, b = _run(split), _run(single)
    lay = split.rows_layout(CONC, Q, _ends(kind))
    keys = lay["positions"] + 1
    if kind == "swa":
        keys = keys.clamp_max(window)
    one = torch.tensor([split.row_splits(int(k)) == 1 for k in keys], device="cuda")
    assert bool(one.any()) or kind == "swa"
    assert torch.equal(a[one], b[one])
    if bool((~one).any()):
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
        for q in (1, 2, 4, 8):
            together = _run(case, q)
            alone = torch.full_like(together, float("nan"))
            for c in range(CONC):
                case.launch(CONC, q, _ends(kind), start=c * q, stop=(c + 1) * q, out=alone)
            torch.cuda.synchronize()
            assert torch.equal(together, alone), (family, kind, q)
            if kind == "full":
                single = torch.full_like(together, float("nan"))
                for r in range(CONC * q):
                    case.launch(CONC, q, _ends(kind), start=r, stop=r + 1, out=single)
                torch.cuda.synchronize()
                assert torch.equal(together, single), (family, kind, q)
        if kind == "swa":
            case.commit_ring(CONC, Q)
            decoded = torch.full_like(burst, float("nan"))
            for r in range(rows):
                case.launch(CONC, Q, start=r, stop=r + 1, out=decoded, alone=True)
            torch.cuda.synchronize()
            assert torch.equal(burst, decoded), (family, kind)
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
                                          max_splits=geometry.get("max_splits"),
                                          split_chunk=geometry.get("split_chunk"))))


@pytest.mark.parametrize("family", ["muse", "qwen38_dense"])
def test_grid_depth_never_changes_bits(family):
    """The launch depth only bounds the split CTAs; a launch too shallow for a row yields NaN."""
    require_b12x()
    case = _case(family, "full", 0)
    lay = case.rows_layout(CONC, Q, ENDS)
    need = [case.row_splits(p + 1) for p in lay["position_list"]]
    # Run the supported too-shallow launch before any full launch has
    # initialized absent split records. Intended for initcheck as well.
    shallow = _run(case, depth=1)
    deep = torch.tensor([n > 1 for n in need], device="cuda")
    assert bool(deep.any()) and torch.isnan(shallow[deep]).all()
    tight = _run(case)
    assert torch.equal(shallow[~deep], tight[~deep])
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


@pytest.mark.parametrize("family", ["muse", "inkling2_small", "inkling2_mini", "qwen38_dense"])
def test_split_boundary_coalescing_spec_decode(family):
    """8-aligned burst straddling a split-count increment matches Q=1 decode bit for bit."""
    require_b12x()
    from duel4_gqa_swa_i8 import Case, split_policy

    chunk = 512 if family.startswith("inkling2") else split_policy(family, "split")[1]
    # [chunk-4 .. chunk+3] has 4 tokens at splits=1 (positions chunk-4..chunk-1)
    # and 4 tokens at splits=2 (positions chunk..chunk+3) in one aligned burst!
    case = Case(family, "full", ctx=chunk * 2 + 4, conc=2, arm="split")
    ends = (chunk + 4, chunk * 2 + 4)
    burst = case.out[:2 * 8]
    burst.fill_(float("nan"))
    case.launch(2, 8, ends)
    torch.cuda.synchronize()
    got_burst = burst.clone()

    decoded = torch.full_like(got_burst, float("nan"))
    for r in range(2 * 8):
        case.launch(2, 8, ends, start=r, stop=r + 1, out=decoded)
    torch.cuda.synchronize()
    assert torch.equal(got_burst, decoded), f"{family} split-boundary mismatch"


@pytest.mark.parametrize("family", ["muse", "inkling2_small", "inkling2_mini"])
def test_swa_lo_tile_boundary_invariance(family):
    """8-aligned SWA burst straddling ``4158->4159`` (``lo // 64: 0->1``) stays bit-identical."""
    require_b12x()
    import duel4_gqa_swa_i8 as d4

    # Window=4096: pos=4152..4158 have lo=57..63 (lo_tile=0), pos=4159 has lo=64 (lo_tile=64).
    case = d4.Case(family, "swa", ctx=0, conc=2, window=4096, arm="split", history=4152)
    case.out.fill_(float("nan"))
    case.launch(2, 8)
    torch.cuda.synchronize()
    burst = case.out[:2 * 8].clone()
    oracle, _ = case.oracle(2, 8)
    cos, rel = d4.compare(burst, oracle)
    assert cos >= COS and rel < REL, (family, cos, rel)

    case.commit_ring(2, 8)
    decoded = torch.full_like(burst, float("nan"))
    for r in range(2 * 8):
        case.launch(2, 8, start=r, stop=r + 1, out=decoded, alone=True)
    torch.cuda.synchronize()
    assert torch.equal(burst, decoded), f"{family} SWA lo_tile boundary mismatch"


def test_same_position_same_bits_across_bursts():
    """A position's output does not depend on where it sits in a burst (full attention)."""
    require_b12x()
    for family in ("muse", "qwen38_dense", "inkling2_mini"):
        case = _case(family, "full", 0)
        wide = _run(case, 8).reshape(CONC, 8, case.heads, case.dim)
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
    """Records parked past 2^32 bytes (+256 MiB margin): catches both Int32 and Uint32 wraps."""
    require_b12x()
    low = _case(family, kind, window)
    want = _run(low)
    unit = 64 if kind == "full" else low.ring_rows
    unit_bytes = unit * low.width
    target_bytes = (1 << 32) + (256 << 20)
    bias = (target_bytes + unit_bytes - 1) // unit_bytes
    del low
    torch.cuda.empty_cache()
    high = _case(family, kind, window, page_bias=bias)
    assert bias * unit * high.width >= target_bytes
    pool = high.cache if kind == "full" else high.ring
    sentinel = pool[0].clone()
    got = _run(high)
    assert torch.equal(got, want)
    assert torch.equal(pool[0], sentinel)
    print("DUEL4_GATE " + json.dumps(dict(gate="big-pid", family=family, kind=kind, window=window,
                                          first_unit=bias, byte_offset=bias * unit * high.width)))
    del high
    torch.cuda.empty_cache()


@pytest.mark.parametrize("family", ["muse", "qwen38_dense"])
def test_multiple_page_mismatches_preserve_rows(family):
    """Warm verify and serial rows agree even when adjacent page tables diverge."""
    require_b12x()

    def run(case):
        lay = case.rows_layout(CONC, Q, ENDS)
        row0, row1 = lay["row_table"][:2]
        assert torch.equal(row0, row1)
        # Preserve first and last page; use two different live interior
        # pages from the real benchmark fixture. Two threads detect a
        # mismatch, including in the previous-row leader test.
        row1[1:3] = row1[1:3].flip(0)
        assert int((row0 != row1).sum()) == 2
        burst = _run(case)
        serial = torch.empty_like(burst)
        for r in range(CONC * Q):
            case.launch(CONC, Q, ENDS, start=r, stop=r + 1, out=serial)
        torch.cuda.synchronize()
        assert torch.isfinite(burst).all()
        assert torch.equal(burst, serial)
        return burst

    low = _case(family, "full", 0)
    assert low.pages >= 4
    want = run(low)
    page_bytes = 64 * low.width
    # Same canonical fixture over a relocated physical pool, past 2^32
    # bytes; independent of the actual page order or GPU architecture.
    bias = ((1 << 32) + (256 << 20) + page_bytes - 1) // page_bytes
    del low
    torch.cuda.empty_cache()
    high = _case(family, "full", 0, page_bias=bias)
    assert bias * 64 * high.width >= (1 << 32) + (256 << 20)
    sentinel = high.cache[0].clone()
    assert torch.equal(run(high), want)
    assert torch.equal(high.cache[0], sentinel)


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
    """Interleaved baseline-versus-candidate timing; needs the baseline tree."""
    require_b12x()
    base = os.environ.get("B12X_DUEL4_BASELINE_SOURCE")
    if not base:
        pytest.skip("environment variable B12X_DUEL4_BASELINE_SOURCE is not set")
    from duel4_gqa_swa_i8 import drive

    out_dir = Path("/out") if os.access("/out", os.W_OK) else Path("/tmp")
    output = out_dir / os.environ.get("B12X_DUEL4_TABLE", "duel4-table.json")
    kw = {}
    if os.environ.get("B12X_DUEL4_SUBSET"):
        kw = json.loads(os.environ["B12X_DUEL4_SUBSET"])
    results = drive(base, str(Path(__file__).resolve().parents[2]), output, **kw)
    assert results
