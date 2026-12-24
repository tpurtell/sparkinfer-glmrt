"""Every slot class X program (H + fq5p5) of every family in ``scripts/fitq2_slot_programs.py``, compiled offline for both
chips and audited with ``cuobjdump`` (CPU only): no stack, no local memory, no LDL / STL.

The tightest shape is the INT8 prefill of Hy4-flash at width 384 on Spark: it uses 252 registers, so the next value
that lives across its K loop spills. This test is what notices.

It compiles 164 SM121 and 96 SM120 programs, the INT8 decode's among them; ``B12X_AUDIT_WORKERS`` sets the number of
processes (default: half the CPUs, at most 8; about 3 GB each)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import fitq2_slot_programs as fsp  # noqa: E402


@pytest.mark.parametrize("arch", sorted(fsp.SMS))
def test_no_class_x_program_spills(arch):
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not found in PATH")
    workers = int(os.environ.get("B12X_AUDIT_WORKERS", max(1, min(8, (os.cpu_count() or 2) // 2))))
    records = fsp.audit(arch, ["X"], workers) + fsp.audit(arch, ["X"], workers, r" a8_decode(_live)? ", other=True)
    peak = {}
    for r in records:
        for f in r.get("functions", ()):
            key = (r["family"], r["width"], r["path"])
            peak[key] = max(peak.get(key, 0), f["reg"])
    print(*(f"{arch} {k}: {v} registers" for k, v in sorted(peak.items())), sep="\n")
    bad = fsp.spills(records)
    assert not bad, "\n".join(bad)
    assert all(r["menu"] == 15 and any(f["traps"] for f in r["functions"]) for r in records)


_LIFTED = """
import sys
sys.path.insert(0, "scripts")
import fitq2_slot_programs as fsp
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_a8_decode as a8s
a8s.A8S_X_SPILLS = frozenset()
fsp._worker("sm_120a", ["X"], r"6144x1024 a8_decode(_live)? cap=1 ", True, 0, 1, sys.argv[1])
"""


def test_the_refused_shape_would_spill(tmp_path):
    """With the refusal lifted, the exact and the live-rows program compile and spill: the refusal is still needed."""
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not found in PATH")
    root, out = Path(fsp.__file__).resolve().parents[1], tmp_path / "out.json"
    (tmp_path / "dump").mkdir()
    subprocess.run([sys.executable, "-c", _LIFTED, str(out)], check=True, cwd=root, timeout=900,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTE_DSL_KEEP="cubin", PYTHONPATH=str(root),
                            CUTE_DSL_DUMP_DIR=str(tmp_path / "dump"), B12X_COMPILE_DISK_CACHE="0",
                            B12X_COMPILE_MEMORY_CACHE="0"))
    records = json.loads(out.read_text())
    assert [r["path"] for r in records] == ["a8_decode", "a8_decode_live"]
    assert all(any(f["ldl"] and f["stl"] for f in r["functions"]) for r in records), records


def _program(**changes):
    clean = dict(fn="gemm", reg=200, stack=0, local=0, ldl=0, stl=0, sass="s", cubin="c")
    return dict(family="hy4f", arch="sm_121a", hidden=1536, width=384, path="a8_prefill", cap=1024, cls="X",
                shared_bytes=1, functions=[dict(clean, **changes)])


@pytest.mark.parametrize("field", ["stack", "local", "ldl", "stl"])
def test_the_audit_reports_each_kind_of_spill(field):
    assert fsp.spills([_program()]) == []
    assert len(fsp.spills([_program(**{field: 8})])) == 1


def test_the_audit_reports_failed_compiles_and_different_programs():
    broken = dict(_program(), functions=[], error="ValueError: x")
    assert "ValueError: x" in fsp.spills([broken])[0]
    assert fsp.differences([_program()], [_program()]) == []
    assert fsp.differences([_program()], [_program(sass="t")]) and fsp.differences([_program()], [_program(cubin="d")])
    assert fsp.differences([_program()], []) and fsp.differences([broken], [broken])
