"""Duel #8 gates for the ERNIE 5.5 Flash mHC programs (pre, post, fused post + pre, head).

Every case launches the real exported programs. Timing is only meaningful after these pass:
a float64 oracle at fixed bars, bitwise independence of a row from the live row count and from
its place in the launch, bitwise equality of the fused program with post followed by pre,
post followed by pre with no host synchronization between them, CUDA graph replay under frozen
kernel resolution with no allocation and an untouched scratch guard, and (with
``B12X_DUEL8_REFERENCE_SOURCES``) bitwise equality with reference trees' programs.
"""
from __future__ import annotations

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

OPS = ("pre", "post", "post_pre", "post_pre_fused", "head")
ALL_ROWS = (1, 2, 4, 8, 16, 32, 64, 80, 128, 256, 512, 1024, 2048, 2752, 4096)
INVARIANT_ROWS = ALL_ROWS[1:]
WIDE = 4096
SANITIZER = "/usr/local/cuda/bin/compute-sanitizer"


def _only(group):
    """``B12X_DUEL8_ONLY=gates|bench|sanitize`` restricts a run to one group of tests."""
    only = os.environ.get("B12X_DUEL8_ONLY")
    if only and only != group:
        pytest.skip(f"B12X_DUEL8_ONLY={only}")
    return require_b12x()


@pytest.fixture(scope="module")
def harness():
    import duel8_ernie_mhc

    return duel8_ernie_mhc


@pytest.fixture(scope="module")
def programs(harness):
    require_b12x()
    return harness.build_programs()


@pytest.fixture(scope="module")
def wide(harness, programs):
    """4096 rows of inputs with this tree's outputs."""
    data = harness.Data(WIDE)
    return harness.Arm(programs, data)


def _gate(**fields):
    print("DUEL8_GATE " + json.dumps(fields))


def test_fused_post_pre_is_exported(programs):
    _only("gates")
    assert "post_pre_fused" in programs
    assert programs["post_pre_fused"].scratch_bytes(2752)["scratch"] == 2752 * 64 * 25 * 4
    fused, post = programs["post_pre_fused"], programs["post"]
    # A call site swaps post + pre for the fused program with the same buffers.
    align = {o.name: o.align for o in fused.operands}
    for operand in post.operands[:4]:
        assert align[operand.name] == operand.align, operand.name


@pytest.mark.parametrize("op", OPS)
def test_float64_oracle(harness, wide, op):
    """Every output of every op against float64, at one BF16 ULP / FP32 reduction error."""
    _only("gates")
    data = wide.data
    for rows in (1, 5, 80, 300, 2752, 4096):
        got = wide.run(op, rows, scratch=True)
        pick = list(range(rows)) if rows <= 300 else list(range(0, rows, 9)) + [rows - 1]
        ref = harness.oracle(data, op, pick, {name: value[pick] for name, value in got.items()})
        report = {}
        for name in harness.RESULTS[op]:
            report[name] = harness.check(got[name][pick], ref[name])
            assert report[name]["ok"], (op, rows, name, report[name])
        if "scratch" in got:
            report["partials"] = harness.check_partials(got["scratch"][pick], ref)
            assert report["partials"]["square_rel"] < 2e-6, report
            assert report["partials"]["mix_err_of_scale"] < 2e-6, report
        _gate(gate="oracle", op=op, rows=rows, checked_rows=len(pick), **report)


def test_sinkhorn_matches_twenty_float64_steps(harness, wide):
    """The mix matrix ends on a column step: columns sum to one, and the rows are as far from
    one as twenty float64 steps leave them."""
    _only("gates")
    for op in ("pre", "post_pre", "post_pre_fused"):
        got = wide.run(op, 300)
        ref = harness.oracle(wide.data, op, list(range(300)), got)["comb"]
        comb = got["comb"].double()
        col_err = float((comb.sum(-2) - 1).abs().max())
        row_err = float((comb.sum(-1) - 1).abs().max())
        ref_row_err = float((ref.sum(-1) - 1).abs().max())
        row_sum_gap = float((comb.sum(-1) - ref.sum(-1)).abs().max())
        _gate(gate="sinkhorn", op=op, rows=300, col_sum_err=col_err, row_sum_err=row_err,
              float64_row_sum_err=ref_row_err, row_sum_gap_to_float64=row_sum_gap)
        assert col_err < 1e-5 and row_sum_gap < 1e-5


@pytest.mark.parametrize("op", OPS)
def test_single_row_bits_equal_row_zero_of_every_width(harness, programs, wide, op):
    """A launch of one row gives the bits of row 0 of launches of 2..4096 rows."""
    _only("gates")
    single = harness.Arm(programs, wide.data.rows([0])).run(op, 1, scratch=True)
    for rows in INVARIANT_ROWS:
        got = wide.run(op, rows, scratch=True)
        for name, value in got.items():
            assert torch.equal(harness.bits(value[:1]), harness.bits(single[name])), (op, rows, name)
    _gate(gate="row0-bitwise", op=op, widths=INVARIANT_ROWS, outputs=list(single))


@pytest.mark.parametrize("op", OPS)
def test_row_bits_do_not_depend_on_position_or_neighbours(harness, programs, wide, op):
    """Rows of a 4096-row launch (several row chunks), re-run alone, in other row slots and
    beside other rows."""
    _only("gates")
    full = wide.run(op, WIDE, scratch=True)
    rows = [0, 1, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 95, 96, 127, 128, 1000, 1023, 1024, 2047, 2048, 2750, 2751,
            2752, 2753, 3000, 3071, 3072, 4064, 4095]
    for row in rows:
        alone = harness.Arm(programs, wide.data.rows([row])).run(op, 1, scratch=True)
        for name, value in alone.items():
            assert torch.equal(harness.bits(value), harness.bits(full[name][row:row + 1])), (op, row, name)
    # The same rows gathered in reverse order, in launches of 30, 9 and 40 rows.
    order = rows[::-1]
    for width in (len(order), 9, 40):
        index = (order * 2)[:width]
        got = harness.Arm(programs, wide.data.rows(index)).run(op, width, scratch=True)
        for name, value in got.items():
            assert torch.equal(harness.bits(value), harness.bits(full[name][index])), (op, width, name)
    _gate(gate="row-position-bitwise", op=op, rows=rows, regrouped_widths=(len(order), 9, 40))


@pytest.mark.parametrize("op", OPS)
def test_graph_replay_frozen_no_alloc(harness, programs, op):
    """Graphs of several live row counts are captured and replayed with kernel resolution frozen:
    one compiled program, no allocation, an untouched scratch guard, the bits of a direct launch."""
    _only("gates")
    from b12x._lib.runtime_control import kernel_resolution_guard

    cells = (1, 3, 16, 33, 80, 128, 1024, 2752, 4096)
    arm = harness.Arm(programs, harness.Data(max(cells), seed=11))
    direct = {cells[0]: arm.run(op, cells[0])}
    with kernel_resolution_guard("duel8: every live row count reuses the compiled program"):
        direct.update({rows: arm.run(op, rows) for rows in cells[1:]})
        graphs = {rows: arm.graph(op, rows) for rows in cells}
        torch.cuda.synchronize()
        for _ in range(3):
            for rows in cells:
                arm.poison()
                before = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
                graphs[rows].replay()
                torch.cuda.synchronize()
                assert (torch.cuda.memory_allocated(), torch.cuda.memory_reserved()) == before, rows
                assert arm.guard_intact(), rows
                for name, value in direct[rows].items():
                    assert torch.equal(harness.bits(getattr(arm, name)[:rows]), harness.bits(value)), (rows, name)
    _gate(gate="graph-replay", op=op, cells=cells, scratch_words_per_row=64 * 25)


def _two_step(harness, arm, rows):
    """Post, a host synchronization, then pre on its output: the reference for the fused program."""
    d, p = arm.data, arm.programs
    arm.poison()
    p["post"].launch(d.x, d.residual, d.prev_post, d.prev_comb, arm.residual_out, scalars=(rows,))
    torch.cuda.synchronize()
    p["pre"].launch(arm.residual_out, d.fn, d.scale, d.base, d.norm, arm.post, arm.comb, arm.y, arm.scratch,
                    scalars=(rows,))
    torch.cuda.synchronize()
    out = {name: getattr(arm, name)[:rows].clone() for name in harness.RESULTS["post_pre"]}
    out["scratch"] = arm.scratch.view(arm.data.max_rows, 64, 25)[:rows].clone()
    return out


def test_fused_bits_equal_post_then_pre(harness, programs, wide):
    """Every output and every partial of the fused program equals post followed by pre, bit for
    bit, at every row count of the timing table, direct and replayed, and at tiny and large
    magnitudes where rounding order shows first."""
    _only("gates")
    compared = 0
    for rows in ALL_ROWS:
        want = _two_step(harness, wide, rows)
        for graph in (False, True):
            got = wide.run("post_pre_fused", rows, graph=graph, scratch=True)
            for name, value in want.items():
                assert torch.equal(harness.bits(value), harness.bits(got[name])), (rows, graph, name)
        compared += want["residual_out"].numel() + want["y"].numel()
        wide.drop_graphs()
    for scale, seed in ((1e-3, 5), (40.0, 6), (0.3, 7), (3.0, 8)):
        arm = harness.Arm(programs, harness.Data(160, seed=seed, scale=scale))
        for rows in (1, 31, 160):
            want = _two_step(harness, arm, rows)
            got = arm.run("post_pre_fused", rows, scratch=True)
            for name, value in want.items():
                assert torch.equal(harness.bits(value), harness.bits(got[name])), (scale, rows, name)
            compared += want["residual_out"].numel() + want["y"].numel()
    _gate(gate="fused-bitwise", rows=ALL_ROWS, scales=(1e-3, 0.3, 3.0, 40.0), bf16_elements_compared=compared)


def test_post_then_pre_without_host_sync(harness, programs, wide):
    """Pre launched right behind post on one stream reads the finished stream.

    Pre is launched under PDL: post must signal its dependents only after its last store, and
    pre must wait before its first read of the stream."""
    _only("gates")
    report = {}
    for rows in (1, 8, 32, 64, 128, 512, 1024, 2752, 4096):
        want = _two_step(harness, wide, rows)
        bad = 0
        for graph in (False, True):
            for _ in range(10):
                got = wide.run("post_pre", rows, graph=graph, scratch=True)
                bad += not harness.same_bits(want, got)
        wide.drop_graphs()
        report[rows] = bad
        assert bad == 0, report
    _gate(gate="post-then-pre-no-sync", trials_per_row_count=20, differing=report)


@pytest.mark.parametrize("family", ("dsv4_flash", "dsv4_pro", "glmf"))
def test_shared_post_then_pre_without_host_sync(family):
    """The other families launch the same vectorized post ahead of their own pre: pre launched
    right behind post, with no host synchronization, reads the finished stream there too."""
    _only("gates")
    import duel8_shared_mhc as shared
    from b12x.integration.cuteafd import FLASH, GLM53_FLASH, PRO, dsv4_mhc, glmf

    geometry = dict(dsv4_flash=FLASH, dsv4_pro=PRO, glmf=glmf.mhc_geometry(GLM53_FLASH))[family]
    cells = (1, 8, 64, 128, 1024, 2752)
    d, o = shared.inputs(geometry.hidden, max(cells)), shared.Outputs(geometry.hidden, max(cells))
    post = dsv4_mhc.compile_dsv4_mhc_post_aot(geometry)
    pre = dsv4_mhc.compile_dsv4_mhc_pre_aot(geometry)
    scratch = torch.empty((pre.scratch_bytes(max(cells))["scratch"] // 4,), dtype=torch.float32, device="cuda")
    names = ("residual_out", "post", "comb", "y")

    def pair(rows, sync):
        post.launch(d["x"], d["residual"], d["prev_post"], d["prev_comb"], o.residual_out, scalars=(rows,))
        if sync:
            torch.cuda.synchronize()
        pre.launch(o.residual_out, d["fn"], d["scale"], d["base"], d["norm"], o.post, o.comb, o.y, scratch,
                   scalars=(rows,))

    report = {}
    for rows in cells:
        o.poison()
        pair(rows, True)
        torch.cuda.synchronize()
        want = [getattr(o, name)[:rows].clone() for name in names]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pair(rows, False)
        bad = 0
        for replay in (False, True):
            for _ in range(10):
                o.poison()
                graph.replay() if replay else pair(rows, False)
                torch.cuda.synchronize()
                bad += not all(torch.equal(shared.bits(w), shared.bits(getattr(o, name)[:rows]))
                               for w, name in zip(want, names))
        graph.reset()
        report[rows] = bad
        assert bad == 0, (family, report)
    _gate(gate="shared-post-then-pre-no-sync", family=family, trials_per_row_count=20, differing=report)


@pytest.mark.parametrize("op", ("pre", "post_pre_fused"))
def test_row_chunking_does_not_change_bits(harness, programs, wide, op):
    """Outputs and partials do not depend on how a launch is cut into row chunks (one launch
    pair, chunks with short and one-row last chunks), on the projection's CTA count, or on
    8-row tiles for short fused launches."""
    _only("gates")
    cells = (9, 12, 16, 17, 41, 81, 130, 1024, 1025, 2049, 2752, 4096)
    forced = {
        "one launch pair": dict(chunk_rows=0),
        "chunks of 1024": dict(chunk_rows=1024),
        "chunks of 40": dict(chunk_rows=40),
        "3 projection tiles": dict(max_m_tiles=3),
    }
    if op == "post_pre_fused":
        forced["16-row tiles only"] = dict(short_rows=0)
        forced["8-row tiles to 64 rows"] = dict(short_rows=64)
    want = {rows: wide.run(op, rows, scratch=True) for rows in cells}
    key = "pre" if op == "pre" else "fused"
    for label, options in forced.items():
        arm = harness.Arm(harness.build_programs((op,), {key: options}), wide.data)
        for rows in cells:
            got = arm.run(op, rows, scratch=True)
            for name, value in want[rows].items():
                assert torch.equal(harness.bits(value), harness.bits(got[name])), (label, rows, name)
    _gate(gate="row-chunking-bitwise", op=op, rows=cells, variants=list(forced))


@pytest.mark.parametrize("op", ("pre", "post", "post_pre", "post_pre_fused", "head"))
def test_bits_equal_reference_trees(harness, op):
    """Outputs against the reference trees named in ``B12X_DUEL8_REFERENCE_SOURCES``
    (``name=root,...``): bitwise where the arithmetic is meant to be the same."""
    _only("gates")
    spec = os.environ.get("B12X_DUEL8_REFERENCE_SOURCES")
    if not spec:
        pytest.skip("set B12X_DUEL8_REFERENCE_SOURCES=base=<root>,neon=<root>")
    require_b12x()
    # post keeps the base bits; pre, head and the fused program keep the Round 2 winner's.
    expect = dict(base=("post",), neon=("post", "pre", "head", "post_pre", "post_pre_fused"))
    cells = (1, 2, 5, 31, 32, 33, 80, 128, 300, 1024, 2752, 4096)
    data = harness.Data(max(cells), seed=23)
    cand = harness.Arm(harness.load_programs("cand", str(ROOT), "/tmp/duel8-cc/cand"), data)
    report = {}
    for entry in spec.split(","):
        name, root = entry.split("=", 1)
        if op not in expect[name]:
            continue
        ref = harness.Arm(harness.load_programs(name, root, f"/tmp/duel8-cc/{name}"), data)
        for rows in cells:
            if op == "post_pre":
                # A reference whose pre does not wait for post is compared on synchronized launches.
                want, got = _two_step(harness, ref, rows), _two_step(harness, cand, rows)
            else:
                want, got = ref.run(op, rows, scratch=True), cand.run(op, rows, scratch=True)
            for output in want:
                assert torch.equal(harness.bits(want[output]), harness.bits(got[output])), (name, op, rows, output)
        report[name] = cells
    _gate(gate="reference-bitwise", op=op, equal_to=report)


_SANITIZE_TARGETS = {
    # script, marker printed once per covered group, groups expected
    "ernie": ("duel8_ernie_mhc.py", "DUEL8_SANITIZE ", 10),
    "shared": ("duel8_shared_mhc.py", "DUEL8_SHARED_SANITIZE ", 5),
}


def _sanitize(tool, target, source):
    script, marker, groups = _SANITIZE_TARGETS[target]
    run = subprocess.run([SANITIZER, "--tool", tool, "--error-exitcode", "1", sys.executable,
                          str(ROOT / "benchmarks" / script), "sanitize", "--path", source],
                         capture_output=True, text=True, timeout=12000)
    text = run.stdout + run.stderr
    assert text.count(marker) == groups, text[-3000:]
    summary = [line for line in text.splitlines() if "SUMMARY" in line]
    assert summary, text[-3000:]
    return run.returncode, summary, text


@pytest.mark.parametrize("target", list(_SANITIZE_TARGETS))
@pytest.mark.parametrize("tool", ["memcheck", "racecheck", "synccheck"])
def test_compute_sanitizer(tool, target):
    """Every ERNIE op (as shipped and with small row chunks), and the shared mHC programs of the
    other families, under compute-sanitizer."""
    _only("sanitize")
    if os.environ.get("B12X_DUEL8_ONLY") != "sanitize":
        pytest.skip("set B12X_DUEL8_ONLY=sanitize to run compute-sanitizer")
    assert os.access(SANITIZER, os.X_OK), SANITIZER
    code, summary, text = _sanitize(tool, target, str(ROOT))
    _gate(gate="sanitizer", tool=tool, target=target, summary=summary)
    assert code == 0 and all("0 errors" in line or "0 hazard" in line for line in summary), text[-3000:]


def test_bench_table(harness):
    """Interleaved timing table against the trees in ``B12X_DUEL8_REFERENCE_SOURCES`` (the first
    is the reference arm)."""
    _only("bench")
    spec = os.environ.get("B12X_DUEL8_REFERENCE_SOURCES")
    if not spec:
        pytest.skip("set B12X_DUEL8_REFERENCE_SOURCES to run the timing table")
    output = Path(os.environ.get("B12X_DUEL8_OUTPUT", "/out/duel8-table.json"))
    kw = dict(pairs=int(os.environ.get("B12X_DUEL8_PAIRS", "5")))
    if os.environ.get("B12X_DUEL8_QUICK") == "1":
        kw.update(row_sets=(1, 16, 128, 2752), pairs=3)
    assert harness.drive(spec.split(",") + [f"cand={ROOT}"], output, **kw)
