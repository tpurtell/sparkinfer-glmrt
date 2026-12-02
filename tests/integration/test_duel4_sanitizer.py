"""compute-sanitizer over the duel #4 r2 programs: racecheck, memcheck and synccheck."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ..conftest import require_b12x

SANITIZER = "/usr/local/cuda/bin/compute-sanitizer"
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
