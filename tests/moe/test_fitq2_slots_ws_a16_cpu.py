"""#1053 ticket (e): host side of the WS A16 prefill slot class (CPU only): menus, classes, bind validation, dispatch
and the compile_fitq2_slots delegation."""
from __future__ import annotations

import pytest

from b12x.moe._shared.kernels.w4a16 import fitq2_slots, fitq2_slots_ws_a16_host as host
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16 import (
    WS16S_CLASSES,
    WS16S_MARKERS,
    ws16s_canonical_kind,
    ws16s_class_for,
    ws16s_class_menu,
    ws16s_marker_kind,
)

M = WS16S_MARKERS


def _desc(k, fc1, fc2, gated=True):
    rows = []
    for proj, slots in (("gate", fc1), ("up", fc1), ("down", fc2)):
        if proj == "gate" and not gated:
            rows.append([-1] * len(fc1))
            continue
        seen, row = [0] * k, []
        for s in slots:
            row.append((s << 9) | seen[s])
            seen[s] += 1
        rows.append(row)
    return rows


def _counts(k, fc1, fc2, gated=True):
    return [((fc1.count(s) if gated else 0), fc1.count(s), fc2.count(s)) for s in range(k)]


def _check(codes, fc1, fc2, *, menu_class="H", gated=True, counts=None, rows=None):
    k = len(codes)
    host.validate_ws_a16_slot_layer(
        codes, counts if counts is not None else _counts(k, fc1, fc2, gated),
        rows if rows is not None else _desc(k, fc1, fc2, gated), menu=ws16s_class_menu(menu_class), gated=gated,
        descriptor_bits=9, experts=len(fc1))


def test_ws16s_menus_nested_and_classes():
    assert WS16S_CLASSES["L"] == WS16S_CLASSES["M"][:8] and WS16S_CLASSES["M"] == WS16S_CLASSES["H"][:11]
    assert len(WS16S_CLASSES["H"]) == 14 and "fq5" in WS16S_CLASSES["H"] and "fq5p5" not in WS16S_CLASSES["H"]
    assert ws16s_class_for([M["fq1p25"], M["fq1p75"], M["fq2"]]) == "L"
    assert ws16s_class_for([M["fq1"], M["fq1p5"], M["fq2p5"]]) == "L"
    assert ws16s_class_for([M["fq0p75"], M["fq2"], M["fq4"]]) == "M"
    assert ws16s_class_for([M["fq0p5"], M["fq1p25"], M["fq2"], M["fq3"]]) == "M"
    assert ws16s_class_for([M["fq1p75"], M["fq3"], M["fq6"]]) == "H"
    assert ws16s_class_for([M["fq4"], M["fq5"]]) == "H"
    assert ws16s_marker_kind(2) == "fq2" and ws16s_marker_kind(1046) == "fq6"
    with pytest.raises(ValueError, match="alias"):
        ws16s_canonical_kind(6, "x")
    with pytest.raises(ValueError, match="not the marker"):
        ws16s_marker_kind(1055)


def test_ws16s_code_menu_mask():
    mask = host.fitq2_code_menu_mask_ws_a16(ws16s_class_menu("H"))
    ladder = fitq2_slots.FITQ2_CODE_LADDER
    assert mask == sum(1 << ladder.index(k) for k in WS16S_CLASSES["H"])
    assert not mask & (1 << ladder.index("fq5p5"))


def test_ws16s_validate_accepts_k1_to_k4_and_fq5():
    E = 8
    fc1 = (0, 1, 2, 3, 0, 1, 2, 3)
    fc2 = (3, 2, 1, 0, 1, 1, 0, 0)
    _check([M["fq0p5"], M["fq1p25"], M["fq2"], M["fq3"]], fc1, fc2, menu_class="M")
    _check([M["fq4"], M["fq5"]], tuple(e % 2 for e in range(E)), (1,) * E)
    _check([M["fq2p5"]], (0,) * E, (0,) * E, menu_class="L")
    _check([M["fq1p75"], M["fq3"], M["fq6"]], tuple(e % 3 for e in range(E)), tuple((e + 1) % 3 for e in range(E)),
           gated=False)


@pytest.mark.parametrize(("case", "match"), [
    ("outside_menu", "not in the binary's menu"),
    ("duplicate", "duplicate code"),
    ("alias", "alias"),
    ("absent_code", "absent code 0"),
    ("slot_ge_k", "names slot 2 >= k=2"),
    ("local_ge_count", "local 4 >= slot 0 count"),
    ("ungated_gate_row", "ungated gate row must be -1"),
    ("gate_ne_up", "gate count 3 != up count 4"),
    ("empty_slot", "no expert in any projection"),
    ("count_mismatch", "the descriptor names"),
    ("five_codes", "1..4 codes"),
])
def test_ws16s_validate_refuses(case, match):
    fc1 = (0, 1, 0, 1, 0, 1, 0, 1)
    fc2 = (1, 0, 1, 0, 1, 0, 1, 0)
    codes = [M["fq1p25"], M["fq2"]]
    kw = {}
    if case == "outside_menu":
        codes = [M["fq1p25"], M["fq3"]]
        kw["menu_class"] = "L"
    elif case == "duplicate":
        codes = [M["fq2"], M["fq2"]]
    elif case == "alias":
        codes = [M["fq1p25"], 2]
    elif case == "absent_code":
        codes = [M["fq1p25"], 0]
    elif case == "slot_ge_k":
        rows = _desc(2, fc1, fc2)
        rows[2][3] = (2 << 9) | 0
        kw["rows"] = rows
    elif case == "local_ge_count":
        rows = _desc(2, fc1, fc2)
        rows[1][0] = 4
        kw["rows"] = rows
    elif case == "ungated_gate_row":
        rows = _desc(2, fc1, fc2, gated=False)
        rows[0][5] = 0
        kw.update(rows=rows, gated=False)
    elif case == "gate_ne_up":
        counts = _counts(2, fc1, fc2)
        counts[0] = (3, 4, 4)
        kw["counts"] = counts
    elif case == "empty_slot":
        codes = [M["fq1p25"], M["fq2"], M["fq3"]]
        kw["counts"] = _counts(2, fc1, fc2) + [(0, 0, 0)]
        kw["menu_class"] = "M"
    elif case == "count_mismatch":
        counts = _counts(2, fc1, fc2)
        counts[1] = (5, 5, 4)
        kw["counts"] = counts
    elif case == "five_codes":
        codes = [M["fq0p5"], M["fq0p75"], M["fq1"], M["fq1p25"], M["fq1p5"]]
    with pytest.raises(ValueError, match=match):
        _check(codes, fc1, fc2, **kw)


def test_ws16s_dispatch_defaults_to_general():
    assert host.fitq2_slots_ws_a16_dispatch("sm_120", [M["fq1p25"], M["fq2"]], 2048, 512, 1024) == "general"
    assert host.fitq2_slots_ws_a16_dispatch((12, 1), [M["fq4"]], 4096, 1024, 2048) == "general"
    key = ("sm_120", ("fq2", "fq3"), (2048, 512), 4096)
    host.FITQ2_SLOTS_A16P_BASE_CELLS[key] = "test"
    try:
        assert host.fitq2_slots_ws_a16_dispatch("sm120a", [M["fq3"], M["fq2"]], 2048, 512, 4096) == "paired"
        assert host.fitq2_slots_ws_a16_dispatch("sm120a", [M["fq3"], M["fq2"]], 2048, 512, 2048) == "general"
    finally:
        del host.FITQ2_SLOTS_A16P_BASE_CELLS[key]
    with pytest.raises(ValueError, match="alias"):
        host.fitq2_slots_ws_a16_dispatch("sm_120", [2], 2048, 512, 1024)


def test_ws16s_compile_fitq2_slots_delegates(monkeypatch):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return "launch"

    monkeypatch.setattr(host, "compile_fitq2_slots_ws_a16", fake)
    out = fitq2_slots.compile_fitq2_slots(
        size_m=1024, hidden_size=2048, intermediate_size=512, top_k=8, route_num_experts=256, max_m_blocks=160,
        sms=188, max_shared_mem=101376, force_tile_config=(64, 256, 64, 256), tier_bits=[20125, 2020],
        activations="a16", a8_decode=False, warp_specialized=True, ws_dynamic_tiles=True, moe_block_size=64)
    assert out == "launch" and seen["tier_bits"] == [20125, 2020] and seen["ws_dynamic_tiles"] is True
    assert seen["moe_block_size"] == 64 and seen["live_rows"] is False


def test_ws16s_compile_refuses_unsupported_options():
    common = dict(size_m=1024, hidden_size=2048, intermediate_size=512, top_k=8, route_num_experts=256,
                  max_m_blocks=160, sms=188, max_shared_mem=101376, force_tile_config=(64, 256, 64, 256),
                  tier_bits=[20125, 2020])
    with pytest.raises(ValueError, match="compact_weights"):
        host.compile_fitq2_slots_ws_a16(compact_weights=True, **common)
    with pytest.raises(ValueError, match="live_rows"):
        host.compile_fitq2_slots_ws_a16(live_rows=True, **common)
    with pytest.raises(TypeError, match="unexpected option"):
        host.compile_fitq2_slots_ws_a16(no_such_option=1, **common)
    with pytest.raises(ValueError, match="activations='a16'"):
        host.compile_fitq2_slots_ws_a16(activations="a8", **common)
    with pytest.raises(ValueError, match="distinct"):
        host.compile_fitq2_slots_ws_a16(**dict(common, tier_bits=[2020, 2020]))
    with pytest.raises(ValueError, match="not all in class"):
        host.compile_fitq2_slots_ws_a16(**dict(common, tier_bits=[2030], slot_class="L"))
