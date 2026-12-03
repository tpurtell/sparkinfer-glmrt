"""Duel #10 gates for the shared dense trellis linear core at wide prefill rows.

Every case launches the real exported ``trellis_linear`` program of an ERNIE 5.5 Flash or
shared-family geometry. Timing is only meaningful after these pass: bitwise equality with the
base tree at every row count and CTA budget (``B12X_DUEL10_BASELINE_SOURCE``), bitwise
independence of a row from the live row count, a float64 oracle built from the independent
trellis decoder, and CUDA graph replay under frozen kernel resolution with no allocation.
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
sys.path.insert(0, str(ROOT))

import duel10_k8_dense as harness  # noqa: E402

SANITIZER = "/usr/local/cuda/bin/compute-sanitizer"
ALL = harness.specs("all")
ERNIE = harness.specs("ernie")
# Every decode edge, the route edge at 129/130, and each wide tail class: exact 128 multiples,
# short (<= 64 row) and long tails, the shipping units and the compiled capacity.
WIDE_ROWS = (128, 129, 130, 131, 192, 193, 200, 256, 257, 300, 384, 512, 1000, 1024, 1344, 1408, 2048,
             2088, 2688, 2752, 4056, 4095, 4096)
EQUAL_ROWS = (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 80, 96) + WIDE_ROWS
SANITIZE_SHAPES = "ernie55f_kv_comp,ernie55f_kv_a_stored,ernie55f_hca_gate_tp2,ernie55f_shared_down_tp2," \
                  "ernie55f_latent_out,k6_ernie55f_latent_in"
SANITIZE_ROWS = "1,5,33,80,129,130,200,257,300,640"


def _only(group):
    """``B12X_DUEL10_ONLY=gates|sanitize`` restricts a run to one group of tests."""
    only = os.environ.get("B12X_DUEL10_ONLY")
    if only and only != group:
        pytest.skip(f"B12X_DUEL10_ONLY={only}")
    return require_b12x()


def _gate(**fields):
    print("DUEL10_GATE " + json.dumps(fields))


def _ids(table):
    return [spec["name"] for spec in table]


def _limits():
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    return sms * 4, tuple(dict.fromkeys((sms * 4, 170 * 4, 20 * 4, 48, 4)))


@pytest.mark.parametrize("spec", ALL, ids=_ids(ALL))
def test_bits_equal_base_tree_and_row_invariance(spec):
    """Each output equals the base tree's bit for bit, and every row is independent of the live
    row count: a launch of M rows is the first M rows of the capacity launch."""
    _only("gates")
    base = os.environ.get("B12X_DUEL10_BASELINE_SOURCE")
    if not base:
        pytest.skip("set B12X_DUEL10_BASELINE_SOURCE to compare with the base tree")
    data = harness.Data(spec, seed=23)
    arms = {}
    for name, root in (("base", base), ("cand", str(ROOT))):
        harness.enter_tree(name, root, f"/tmp/duel10-cc/{name}")
        arms[name] = harness.Arm(harness.build_program(spec), data)
    full_limit, limits = _limits()
    full = arms["cand"].run(harness.MAX_ROWS)
    assert torch.isfinite(full).all() and torch.count_nonzero(full) > 0.99 * full.numel()
    one = arms["cand"].run(1)
    for rows in range(1, 65):
        got = arms["cand"].run(rows)
        assert torch.equal(harness.bits(got[:1]), harness.bits(one)), (spec["name"], rows)
        assert torch.equal(harness.bits(got), harness.bits(full[:rows])), (spec["name"], rows)
    for rows in EQUAL_ROWS:
        expected = arms["base"].run(rows)
        got = arms["cand"].run(rows)
        assert torch.equal(harness.bits(got), harness.bits(expected)), (spec["name"], rows)
        assert torch.equal(harness.bits(got), harness.bits(full[:rows])), (spec["name"], rows)
    for rows in (130, 200, 300, 1024, 1408, 2752, 4096):
        for limit in limits[1:]:
            if limit < 80 and rows * spec["k"] * spec["n"] > 3.0e10:
                continue
            got = arms["cand"].run(rows, limit=limit)
            assert torch.equal(harness.bits(got), harness.bits(full[:rows])), (spec["name"], rows, limit)
    _gate(gate="bits-equal-base+row-invariance", shape=spec["name"], rows=len(EQUAL_ROWS) + 64,
          limits=limits, digest=harness.digest(full))


@pytest.mark.parametrize("spec", ALL, ids=_ids(ALL))
def test_float64_oracle(spec):
    """Sampled rows and N128 blocks against float64 on independently decoded weights.

    The reference weight is the independent decoder's F16 value rounded once to BF16 (the
    operand the MMA consumes), times the K128 block scale. The bars are fixed: the shared
    suite's BF16-matmul bar, and an a-priori FP32 accumulation bound per element.
    """
    _only("gates")
    require_b12x()
    harness.enter_tree("cand", str(ROOT), "/tmp/duel10-cc/cand")
    data = harness.Data(spec, seed=31)
    arm = harness.Arm(harness.build_program(spec), data)
    k, n = spec["k"], spec["n"]
    blocks = sorted({0, n // 256, n // 128 - 1})
    cols = torch.tensor([nb * 128 + i for nb in blocks for i in range(128)], device="cuda")
    weight = torch.tensor(harness.reference_weight(spec, data.raw, blocks), device="cuda")
    scale = data.scales.double().repeat_interleave(128)[:, None]
    exact = weight.to(torch.bfloat16).double() * scale
    worst = {}
    for rows in (1, 80, 130, 2752):
        sample = sorted({0, rows // 2, rows - 1, min(rows - 1, 63), min(rows - 1, 129)})
        got = arm.run(rows)[sample][:, cols].double()
        x = data.x[sample].double()
        ref = x @ exact
        magnitude = x.abs() @ exact.abs()
        bound = (k / 16 + 16) * 2.0 ** -22 * magnitude + 1e-30
        ratio = float(((got - ref).abs() / bound).max())
        baseline = (data.x[sample] @ (weight.float() * scale.float()).to(torch.bfloat16)).double()
        error = float(torch.linalg.vector_norm(got - ref))
        loose = float(torch.linalg.vector_norm(baseline - ref))
        worst[rows] = dict(fp32_bound_ratio=round(ratio, 4), error=error, bf16_matmul_error=loose)
        assert ratio <= 1.0, (spec["name"], rows, ratio)
        assert error <= 1.01 * loose, (spec["name"], rows, error, loose)
    _gate(gate="float64-oracle", shape=spec["name"], blocks=blocks, worst=worst)


@pytest.mark.parametrize("spec", ERNIE, ids=_ids(ERNIE))
def test_graph_replay_frozen_no_alloc_mutated_inputs(spec):
    """Graphs of several live row counts are captured and replayed with kernel resolution frozen:
    one compiled program, no allocation, untouched guards, and after the inputs are rewritten
    in place the replay equals a direct launch on the new inputs."""
    _only("gates")
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard

    harness.enter_tree("cand", str(ROOT), "/tmp/duel10-cc/cand")
    cells = (1, 3, 16, 33, 64, 80, 128, 129, 130, 300, 1024, 2752, 4096)
    data = harness.Data(spec, seed=11)
    arm = harness.Arm(harness.build_program(spec), data)
    arm.run(cells[0])
    with kernel_resolution_guard("duel10: every live row count reuses the compiled program"):
        graphs = {rows: arm.graph(rows) for rows in cells}
        torch.cuda.synchronize()
        for seed in (0, 101, 102):
            if seed:
                data.mutate(seed)
            direct = {rows: arm.run(rows) for rows in cells}
            for rows in cells:
                arm.poison(True)
                before = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
                graphs[rows].replay()
                torch.cuda.synchronize()
                assert (torch.cuda.memory_allocated(), torch.cuda.memory_reserved()) == before, rows
                assert arm.guard_intact(), rows
                assert torch.equal(harness.bits(arm.output[:rows]), harness.bits(direct[rows])), (spec["name"], rows)
                assert torch.isnan(arm.output[rows:]).all(), rows
    _gate(gate="graph-replay", shape=spec["name"], cells=cells, mutations=2)


def _sanitize(tool, source):
    run = subprocess.run([SANITIZER, "--tool", tool, "--error-exitcode", "1", sys.executable,
                          str(ROOT / "benchmarks" / "duel10_k8_dense.py"), "sanitize", "--path", source,
                          "--shapes", SANITIZE_SHAPES, "--rows", SANITIZE_ROWS, "--cache", f"/tmp/duel10-cc/san-{tool}"],
                         capture_output=True, text=True, timeout=12000)
    text = run.stdout + run.stderr
    expected = len(SANITIZE_SHAPES.split(",")) * len(SANITIZE_ROWS.split(","))
    assert text.count("DUEL10_SANITIZE ") == expected, text[-3000:]
    assert "finite=False" not in text, text[-3000:]
    summary = [line for line in text.splitlines() if "SUMMARY" in line]
    assert summary, text[-3000:]
    return run.returncode, summary, text


@pytest.mark.parametrize("tool", ["memcheck", "racecheck", "synccheck"])
def test_compute_sanitizer(tool):
    _only("sanitize")
    if os.environ.get("B12X_DUEL10_ONLY") != "sanitize":
        pytest.skip("set B12X_DUEL10_ONLY=sanitize to run compute-sanitizer")
    assert os.access(SANITIZER, os.X_OK), SANITIZER
    code, summary, text = _sanitize(tool, str(ROOT))
    _gate(gate="sanitizer", tool=tool, summary=summary)
    assert code == 0 and all("0 errors" in line or "0 hazard" in line for line in summary), text[-3000:]
