"""Offline Ling-3.3 expert export coverage."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import fitq2_slot_programs as fsp  # noqa: E402


@pytest.mark.parametrize("arch", sorted(fsp.SMS))
def test_ling33_audit(arch):
    records = [p for other in (False, True) for p in fsp.work(arch, ["X"], "ling33", other)
               if p["path"] != "c6_decode"]
    assert len({fsp.name(p) for p in records}) == len(records)
    assert all((p["hidden"], p["top_k"]) == (4096, 8) for p in records)
    shards = {(512, 1280), (512, 640), (512, 256)}
    if arch == "sm_121a":
        shards.add((256, 640))
    assert {(p["experts"], p["width"]) for p in records} == shards
    for experts, width in shards:
        for act, limit in (("silu", None), ("silu_post_clamp", 10.0)):
            cells = {(p["path"], p["cap"]) for p in records
                     if (p["experts"], p["width"], p["activation"], p["swiglu_limit"]) == (experts, width, act, limit)}
            assert {c for c in cells if c[0].startswith("a8_decode")} == {
                (path, cap) for path in ("a8_decode", "a8_decode_live") for cap in (1, 16, 64)}
            assert cells >= {(path, cap) for path in ("a8_prefill", "a16_prefill") for cap in (2048, 2752, 4096)}


@pytest.mark.parametrize("arch", sorted(fsp.SMS))
def test_ling33_slot_exports(arch):
    import export_ling33_experts as exporter

    programs = list(exporter.programs(arch))
    assert len(programs) == len({fsp.name(p) for p in programs})
    assert {p["width"] for p in programs} == {640, 1280}
    assert {p["experts"] for p in programs} == ({512, 256} if arch == "sm_121a" else {512})
    for path, cap in (("a8_decode", 64), ("a8_decode_live", 64), ("a8_prefill", 2752), ("a8_prefill", 4096)):
        assert {p["cls"] for p in programs if p["path"] == path and p["cap"] == cap} == set("LMHX")
