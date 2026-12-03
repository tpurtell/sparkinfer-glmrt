"""compute-sanitizer over the GQA/SWA i8 decode programs: racecheck, memcheck and synccheck.

Opt-in because running all three tools across all 10 programs takes ~15-60 min.
Run with ``B12X_RUN_SANITIZER=1 pytest -m slow tests/integration/test_duel4_sanitizer.py``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ..conftest import require_b12x

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("B12X_RUN_SANITIZER") != "1",
        reason="opt-in compute-sanitizer sweep (set B12X_RUN_SANITIZER=1)",
    ),
]

SANITIZER = shutil.which("compute-sanitizer") or "/usr/local/cuda/bin/compute-sanitizer"
BENCH = Path(__file__).resolve().parents[2] / "benchmarks" / "duel4_gqa_swa_i8.py"


@pytest.mark.parametrize("tool", ["memcheck", "racecheck", "synccheck"])
def test_compute_sanitizer(tool):
    require_b12x()
    if not os.access(SANITIZER, os.X_OK):
        pytest.skip(f"{SANITIZER} is not installed")
    run = subprocess.run([SANITIZER, "--tool", tool, "--error-exitcode", "1", sys.executable, str(BENCH), "sanitize"],
                         capture_output=True, text=True, timeout=5400)
    text = run.stdout + run.stderr
    print(text[-3000:])
    assert run.returncode == 0, tool
    programs = text.count("DUEL4_SANITIZE ")
    assert programs == 10, programs
    summary = [line for line in text.splitlines() if "SUMMARY" in line]
    assert summary and all("0 errors" in line for line in summary), summary
