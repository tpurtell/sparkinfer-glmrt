"""Duel #8 gates for the ERNIE 5.5 Flash mHC programs (pre, post, fused post + pre, head).

Every case launches the real exported programs. Timing is only meaningful after these pass:
a float64 oracle at fixed bars, bitwise independence of a row from the live row count and from
its place in the launch, CUDA graph replay under frozen kernel resolution with no allocation
and an untouched scratch guard, and (with ``B12X_DUEL8_BASELINE_SOURCE``) bitwise equality
with the base tree's programs.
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
INVARIANT_ROWS = (2, 4, 8, 16, 32, 64, 80, 128, 1024, 2752)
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
    """2752 rows of inputs with this tree's outputs."""
    data = harness.Data(2752)
    return harness.Arm(programs, data)


def _gate(**fields):
    print("DUEL8_GATE " + json.dumps(fields))


def test_fused_post_pre_is_exported(programs):
    _only("gates")
    assert "post_pre_fused" in programs
    assert programs["post_pre_fused"].scratch_bytes(2752)["scratch"] == 2752 * 64 * 25 * 4


@pytest.mark.parametrize("op", OPS)
def test_float64_oracle(harness, wide, op):
    """Every output of every op against float64, at one BF16 ULP / FP32 reduction error."""
    _only("gates")
    data = wide.data
    for rows in (1, 5, 80, 300, 2752):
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
            assert report["partials"]["gram_rel_of_diag"] < 2e-6, report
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
    """A launch of one row gives the bits of row 0 of launches of 2..2752 rows."""
    _only("gates")
    single = harness.Arm(programs, wide.data.rows([0])).run(op, 1, scratch=True)
    for rows in INVARIANT_ROWS:
        got = wide.run(op, rows, scratch=True)
        for name, value in got.items():
            assert torch.equal(harness.bits(value[:1]), harness.bits(single[name])), (op, rows, name)
    _gate(gate="row0-bitwise", op=op, widths=INVARIANT_ROWS, outputs=list(single))


@pytest.mark.parametrize("op", OPS)
def test_row_bits_do_not_depend_on_position_or_neighbours(harness, programs, wide, op):
    """Rows of a 2752-row launch, re-run alone, in other row slots and beside other rows."""
    _only("gates")
    full = wide.run(op, 2752, scratch=True)
    rows = [0, 1, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 95, 96, 127, 128, 1000, 1023, 1024, 2047, 2720, 2750, 2751]
    for row in rows:
        alone = harness.Arm(programs, wide.data.rows([row])).run(op, 1, scratch=True)
        for name, value in alone.items():
            assert torch.equal(harness.bits(value), harness.bits(full[name][row:row + 1])), (op, row, name)
    # The same rows gathered in reverse order, in launches of 23, 9 and 40 rows.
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

    cells = (1, 3, 16, 33, 80, 128, 1024, 2752)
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


@pytest.mark.parametrize("op", OPS)
def test_bits_equal_base_tree(harness, op):
    """Every output and every partial of every op equals the base tree's, bit for bit."""
    _only("gates")
    base = os.environ.get("B12X_DUEL8_BASELINE_SOURCE")
    if not base:
        pytest.skip("set B12X_DUEL8_BASELINE_SOURCE to compare with the base tree")
    require_b12x()
    cells = (1, 2, 5, 31, 32, 33, 80, 128, 300, 1024, 2752, 4096)
    data = harness.Data(max(cells), seed=23)
    arms = {}
    for name, root in (("base", base), ("cand", str(ROOT))):
        arms[name] = harness.Arm(harness.load_programs(name, root, f"/tmp/duel8-cc/{name}"), data)
    assert not arms["base"].fused and arms["cand"].fused
    for rows in cells:
        got = {name: arm.run(op, rows, scratch=True) for name, arm in arms.items()}
        assert set(got["base"]) == set(got["cand"])
        for name in got["base"]:
            assert torch.equal(harness.bits(got["base"][name]), harness.bits(got["cand"][name])), (op, rows, name)
    # Large and tiny magnitudes, where rounding order shows first.
    for scale in (1e-3, 40.0):
        scaled = harness.Data(96, seed=5, scale=scale)
        pair = {name: harness.Arm(arm.programs, scaled).run(op, 96, scratch=True) for name, arm in arms.items()}
        for name in pair["base"]:
            assert torch.equal(harness.bits(pair["base"][name]), harness.bits(pair["cand"][name])), (op, scale, name)
    _gate(gate="base-bitwise", op=op, cells=cells, scales=(1e-3, 40.0))


def _sanitize(tool, source):
    run = subprocess.run([SANITIZER, "--tool", tool, "--error-exitcode", "1", sys.executable,
                          str(ROOT / "benchmarks" / "duel8_ernie_mhc.py"), "sanitize", "--path", source],
                         capture_output=True, text=True, timeout=6000)
    text = run.stdout + run.stderr
    assert text.count("DUEL8_SANITIZE ") == 5, text[-3000:]
    summary = [line for line in text.splitlines() if "SUMMARY" in line]
    assert summary, text[-3000:]
    return run.returncode, summary, text


@pytest.mark.parametrize("tool", ["memcheck", "racecheck", "synccheck"])
def test_compute_sanitizer(tool):
    _only("sanitize")
    if os.environ.get("B12X_DUEL8_ONLY") != "sanitize":
        pytest.skip("set B12X_DUEL8_ONLY=sanitize to run compute-sanitizer")
    assert os.access(SANITIZER, os.X_OK), SANITIZER
    code, summary, text = _sanitize(tool, str(ROOT))
    _gate(gate="sanitizer", tool=tool, summary=summary)
    assert code == 0 and all("0 errors" in line or "0 hazard" in line for line in summary), text[-3000:]


def test_bench_table(harness):
    """Interleaved timing table against ``B12X_DUEL8_BASELINE_SOURCE`` (the reference arm)."""
    _only("bench")
    base = os.environ.get("B12X_DUEL8_BASELINE_SOURCE")
    if not base:
        pytest.skip("set B12X_DUEL8_BASELINE_SOURCE to run the timing table")
    output = Path(os.environ.get("B12X_DUEL8_OUTPUT", "/out/duel8-table.json"))
    kw = dict(pairs=int(os.environ.get("B12X_DUEL8_PAIRS", "7")))
    if os.environ.get("B12X_DUEL8_QUICK") == "1":
        kw.update(row_sets=(1, 16, 128, 2752), pairs=3)
    assert harness.drive({"base": base, "cand": str(ROOT)}, output, **kw)
