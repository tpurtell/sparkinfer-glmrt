"""Every slot class X program (H + fq5p5) of every family in ``scripts/fitq2_slot_programs.py``, compiled offline for both
chips and audited with ``cuobjdump`` (CPU only): no stack, no local memory, no LDL / STL.

The tightest shape is the INT8 prefill of Hy4-flash at width 384 on Spark: it uses 252 registers, so the next value
that lives across its K loop spills. This test is what notices.

The audit includes exact and live INT8 decode; ``B12X_AUDIT_WORKERS`` sets the number of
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
    if arch == "sm_120a":    # GLM-5.4 on two RTX cards; this shape spilled before #1361
        glm = {(r["path"], r["cap"]) for r in records if (r["hidden"], r["width"]) == (6144, 1024)}
        assert glm >= {(path, cap) for path in ("a8_decode", "a8_decode_live") for cap in (1, 16, 64)}
    peak = {}
    for r in records:
        for f in r.get("functions", ()):
            key = (r["family"], r["experts"], r["width"], r.get("activation", "silu"), r["path"])
            peak[key] = max(peak.get(key, 0), f["reg"])
    print(*(f"{arch} {k}: {v} registers" for k, v in sorted(peak.items())), sep="\n")
    bad = fsp.spills(records)
    assert not bad, "\n".join(bad)
    assert all(r["menu"] == 15 and any(f["traps"] for f in r["functions"]) for r in records)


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
    none = dict(broken, path="c6_decode", error="ValueError: c6 A16 decode slots: unknown class 'X'")
    assert fsp.refused([none], [none]) and fsp.differences([none], [none]) == []
    # Only the C6 decode may lack class X: the same error on another path, or on another class, is a difference.
    for wrong in (dict(none, path="a8_prefill"), dict(none, cls="M")):
        assert not fsp.refused([wrong], [wrong]) and fsp.differences([wrong], [wrong])
    assert fsp.differences([none], [_program()]) and fsp.differences([none], [broken]) and not fsp.refused([broken], [broken])
    # The C6 decode also has no program outside its geometry (ungated layers), in either class; again only there,
    # and only with the same message on both sides.
    geometry = "ValueError: the C6 slot kernel needs SM120 and C6's decode geometry (gated, <= 80 rows, block 8)"
    for cls in ("M", "X"):
        outside = dict(none, cls=cls, error=geometry)
        assert fsp.refused([outside], [outside]) and fsp.differences([outside], [outside]) == []
        assert not fsp.refused([dict(outside, path="a8_prefill")] * 2, [dict(outside, path="a8_prefill")] * 2)
    assert not fsp.refused([none], [dict(none, error=geometry)]) and fsp.differences([none], [dict(none, error=geometry)])


def test_the_helpers_are_compared_apart_from_the_program_that_lists_them():
    """A worker lists each top-k sum helper with the first program that needed it, so tables made with different
    worker counts list the same helpers with different programs. That is no difference; a changed helper is one."""
    def helper(**changes):
        return dict(dict(fn="kernel_W4A16TopKSumKernel_object_at_0123456789abcdef", reg=40, stack=0, local=0, ldl=0,
                         stl=0, sass="hs", cubin="hc"), **changes)

    def table(carriers, **changes):  # four programs; those in ``carriers`` also list the helper
        rows = [dict(_program(), cap=cap) for cap in (256, 1024, 2048, 4096)]
        for i in carriers:
            rows[i]["functions"] = rows[i]["functions"] + [helper(**changes)]
        return rows

    assert fsp.differences(table([0]), table([0])) == []
    assert fsp.differences(table([0, 2]), table([0, 1, 3])) == []  # 2 workers against 3
    for changed in (dict(sass="t"), dict(cubin="d")):
        bad = fsp.differences(table([0, 2]), table([0, 1, 3], **changed))
        assert len(bad) == 2 and all("helper" in line for line in bad)
    assert fsp.differences(table([0]), table([]))  # a helper that is gone
    # A program still differs by its own kernel, with or without a helper beside it.
    new = table([1])
    new[0]["functions"][0] = dict(new[0]["functions"][0], sass="t")
    assert len(fsp.differences(table([0]), new)) == 1
    # A program that lists only helpers has no kernel of its own: that is an error, even on both sides.
    only_helpers = [dict(_program(), functions=[helper()])]
    assert len(fsp.differences(only_helpers, only_helpers)) == 1
