"""#1053 ticket (f), CPU only: the fixed test set, layer patterns, CuteAFD layouts, scores and offline plans of
``benchmarks/bench_fitq2_general.py``.

Every set of DESIGN-1053 section 5.1 (T1-T6, P, F) is planned offline on SM120 and SM121 for every path; the only
refusal at this base is the routed INT8 decode's fq5 (P:fq4+fq5), and fq6 alone takes the fallback pair form.
A fake slot backend proves the harness takes three- and four-code general arms without edits.
"""

from __future__ import annotations

import json
import math

import pytest
import torch

pytest.importorskip("cutlass")

from benchmarks import bench_fitq2_general as bench  # noqa: E402


# ------------------------------------------------------------------------------------------------ the fixed set
def test_sets_are_design_section_5_1():
    assert bench.TRIPLES == {
        "T1": ("fq1p25", "fq1p75", "fq2"),
        "T2": ("fq1", "fq1p5", "fq2p5"),
        "T3": ("fq1p5", "fq1p75", "fq2p5"),
        "T4": ("fq0p75", "fq2", "fq4"),
        "T5": ("fq0p5", "fq1p25", "fq2", "fq3"),
        "T6": ("fq1p75", "fq3", "fq6"),
    }
    # #1054 COMMON section 2, the 11 scored pairs.
    assert [f"{lo}+{hi}" for lo, hi in bench.PAIRS] == [
        "fq0p5+fq1", "fq0p75+fq1p25", "fq1+fq1p5", "fq1p25+fq1p75", "fq1p5+fq2", "fq1p75+fq2", "fq1p75+fq2p5",
        "fq2+fq3", "fq3+fq4", "fq3p5+fq4p5", "fq4+fq5"]
    # F: every code of T1-T6 (fq6 included), plus the pairs' codes.
    assert bench.flat_codes(list(bench.TRIPLES)) == (
        "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq4", "fq6")
    assert set(bench.flat_codes(list(bench.SETS))) == set(bench.MARKERS)


def test_slot_order_is_ascending_tile_bytes():
    for codes in bench.SETS.values():
        order = bench.by_bytes(codes)
        words = [bench.tile_words(c) for c in order]
        assert words == sorted(words) and len(set(words)) == len(words), (codes, words)
    assert bench.by_bytes(("fq4", "fq0p75", "fq2")) == ("fq0p75", "fq2", "fq4")
    assert [bench.tile_words(c) for c in bench.TRIPLES["T4"]] == [6, 16, 32]      # widest byte spread
    assert bench.tile_words("fq6") == 48


def test_capacity_ladders():
    assert bench.capacities("q4", "a8d") == (1, 16, 64) and bench.capacities("glmf", "a8d") == (1, 64)
    assert bench.capacities("q4", "a16d") == (1, 16, 80, 128) and bench.capacities("glmf2", "a16d") == (1, 80, 128)
    assert [bench.capacity_of("q4", "a8d", r) for r in (1, 4, 16, 32, 64)] == [1, 16, 16, 64, 64]
    assert [bench.capacity_of("glmf", "a8d", r) for r in (1, 4, 64)] == [1, 64, 64]
    assert [bench.capacity_of("q4", "a8p", r) for r in bench.PREFILL_ROWS] == [1024, 2048, 4096, 4096]


# ------------------------------------------------------------------------------------------------- patterns
ALL_PATTERNS = [(s, p) for s in bench.SETS for p in bench.patterns(s, general=True, correctness=True)]


@pytest.mark.parametrize("E", [256, 288])
@pytest.mark.parametrize(("set_name", "pattern"), ALL_PATTERNS, ids=[f"{s}-{p}" for s, p in ALL_PATTERNS])
def test_pattern_shares(set_name, pattern, E):
    layer = bench.make_layer(set_name, pattern, E)
    assert layer.experts == E and set(layer.codes) <= set(bench.SETS[set_name])
    f = layer.nominal()
    assert math.isclose(sum(f.values()), 1.0, abs_tol=1e-12)
    codes = bench.by_bytes(bench.SETS[set_name])
    want = {
        "hi25": (0.75, 0.25), "hi50": (0.5, 0.5), "hi75": (0.25, 0.75), "equal": (1 / len(codes),) * len(codes),
        "subset": (0.5, 0.5),
        "split": bench.RUN2_SHARES[len(codes)] if len(codes) > 2 else (0.75, 0.25),
    }.get(pattern, bench.RUN2_SHARES[len(codes)] if pattern in ("run2", "aligned", "perm") else (1.0,))
    want2 = want[::-1] if pattern == "split" else want      # split: FC2 takes the shares reversed
    order = (codes[0], codes[-1]) if pattern == "subset" else (pattern.split(":")[1],) if ":" in pattern else codes
    for c, s1, s2 in zip(order, want, want2):
        slot = layer.codes.index(c)
        for slots, s in ((layer.fc1, s1), (layer.fc2, s2)):    # each matrix group holds its share (largest remainder)
            assert abs(slots.count(slot) / E - s) <= 1 / E, (c, s, slots.count(slot))
        assert abs(f[c] - (2 / 3 * s1 + 1 / 3 * s2)) <= 1 / E
    if pattern == "split":
        assert any(n1 != n2 for _, n1, n2 in layer.counts()), "split: FC1 and FC2 counts differ per code"
    mixed = sum(a != b for a, b in zip(layer.fc1, layer.fc2))
    if pattern in ("run2", "equal", "perm", "hi25", "hi50", "hi75", "subset", "split"):
        assert mixed > 0, "per-unit mixing: some expert's FC1 and FC2 sit in different slots"
    if pattern == "aligned" or pattern.startswith("one:"):
        assert mixed == 0
    if pattern.startswith("one:"):
        assert len(layer.codes) == 1


def test_run2_shares_on_t1():
    layer = bench.make_layer("T1", "run2", 256)
    f = layer.nominal()
    assert layer.codes == ("fq1p25", "fq1p75", "fq2")
    assert [round(f[c], 2) for c in layer.codes] == [0.55, 0.35, 0.10]


@pytest.mark.parametrize("set_name", list(bench.TRIPLES))
def test_slot_order_permuted_keeps_every_experts_codes(set_name):
    run2, perm = bench.make_layer(set_name, "run2", 256), bench.make_layer(set_name, "perm", 256)
    assert perm.codes == tuple(reversed(run2.codes))
    assert [perm.code_of(e) for e in range(256)] == [run2.code_of(e) for e in range(256)]
    assert perm.nominal() == pytest.approx(run2.nominal())
    assert perm.slot_descriptor() != run2.slot_descriptor()


def test_patterns_are_deterministic():
    assert bench.make_layer("T5", "run2", 288) == bench.make_layer("T5", "run2", 288)
    assert bench.make_layer("T5", "run2", 288) != bench.make_layer("T5", "equal", 288)


def test_layer_spec_rejects_bad_slots():
    with pytest.raises(ValueError):
        bench.LayerSpec(("fq1", "fq2", "fq3", "fq4", "fq6"), (0,), (0,))
    with pytest.raises(ValueError):
        bench.LayerSpec(("fq1", "fq1"), (0,), (0,))
    with pytest.raises(ValueError):
        bench.LayerSpec(("fq1", "fq2"), (2,), (0,))


# ------------------------------------------------------------------------------------------------- shares
def test_nominal_active_and_work_shares():
    # Four experts, codes a (slot 0) and b (slot 1): FC1 = a a b b, FC2 = a b a b.
    layer = bench.LayerSpec(("fq1", "fq2"), (0, 0, 1, 1), (0, 1, 0, 1))
    assert layer.nominal() == pytest.approx({"fq1": 0.5, "fq2": 0.5})
    ungated = bench.LayerSpec(("fq1", "fq2"), (0, 0, 0, 1), (1, 1, 1, 1), gated=False)
    assert ungated.nominal() == pytest.approx({"fq1": 0.5 * 0.75, "fq2": 0.5 * 0.25 + 0.5})
    # Routes touch experts 0 (9 times) and 3 (once): active = each once; work = route blocks (partial = whole).
    ids = torch.tensor([0] * 9 + [3])
    assert layer.active(ids) == pytest.approx({"fq1": 2 / 3 * 0.5 + 1 / 3 * 0.5, "fq2": 0.5})
    w = layer.work(ids, block=8, fc1_tiles=2, fc2_tiles=1)
    # expert 0: 2 blocks, FC1 a (2 x 2), FC2 a (2 x 1); expert 3: 1 block, FC1 b (2), FC2 b (1).
    assert w == pytest.approx({"fq1": 6 / 9, "fq2": 3 / 9})
    assert layer.active(torch.tensor([[0, -1]])) == pytest.approx({"fq1": 1.0, "fq2": 0.0})


def test_expected_uses_nominal_shares_and_skips_unused_codes():
    layer = bench.flat_layer("fq6", ("fq1p75", "fq6"), 1, 8)      # fallback form: every expert in fq6's tier
    assert layer.codes == ("fq1p75", "fq6") and layer.used == ("fq6",)
    assert bench.expected(layer, {"fq6": 10.0}) == pytest.approx(10.0)
    mix = bench.make_layer("T6", "run2", 288)
    f = mix.nominal()
    times = {"fq1p75": 3.0, "fq3": 5.0, "fq6": 9.0}
    assert bench.expected(mix, times) == pytest.approx(sum(f[c] * times[c] for c in mix.codes))


def test_floor_bytes():
    fc1, fc2 = bench.proj_bytes("q4", "fq2")
    tiles = (2048 // 16) * (512 // 16)
    assert fc1 == 2 * (tiles * 64 + 4 * 512) and fc2 == tiles * 64 + 4 * 2048
    layer = bench.make_layer("P:fq1p5+fq2", "hi50", 256)
    ids = torch.tensor([[0, 1]])
    want = sum(bench.proj_bytes("q4", layer.code_of(e)[0])[0] + bench.proj_bytes("q4", layer.code_of(e)[1])[1]
               for e in (0, 1)) / bench.BANDWIDTH["sm121"] * 1e6
    assert bench.floor_us("q4", layer, ids, "sm121") == pytest.approx(want)


@pytest.mark.parametrize(("g", "d"), [(5, 3), (3, 5), (4, 4), (0, 2), (2, 0), (0, 0)])
def test_tight_payload_with_different_fc1_and_fc2_counts(g, d):
    """Review #3872: prepare needs one leading expert count, the slot holds g FC1 and d FC2 experts."""
    m, plane = max(g, d, 1), 6
    w13 = torch.arange(2 * m * plane, dtype=torch.int32)          # [gate x m | up x m] planes
    w2 = 1000 + torch.arange(m * plane, dtype=torch.int32)
    t13, t2 = bench.tight_payload(w13, w2, 2, g, d)
    assert t13.is_contiguous() and t2.is_contiguous()
    assert t13.data_ptr() % 65536 == 0 and t2.data_ptr() % 65536 == 0      # review #3873: 64 KiB like every payload
    v = w13.view(2, m, plane)
    want13 = v[0, :1].reshape(-1) if g == 0 else torch.cat((v[0, :g].reshape(-1), v[1, :g].reshape(-1)))
    assert torch.equal(t13, want13)                                 # [gate x g | up x g], one dummy plane if empty
    assert torch.equal(t2, w2.view(m, plane)[: max(d, 1)].reshape(-1))


def test_tight_payload_alignment_of_split_slots():
    """Every slot of the split pattern (different FC1/FC2 counts), from 64 KiB-aligned and from misaligned payloads
    (prepare's staging copy for fq4/fq6): both W13 and W2 start on a 64 KiB boundary and hold the selected planes."""
    layer = bench.make_layer("T4", "split", 256)
    plane = 8
    for g, _, d in layer.counts():
        m = max(g, d, 1)
        for offset in (0, 4):
            base13 = bench.aligned((2 * m * plane + offset,), torch.int32, torch.device("cpu"))
            base2 = bench.aligned((m * plane + offset,), torch.int32, torch.device("cpu"))
            base13.copy_(torch.arange(base13.numel(), dtype=torch.int32))
            base2.copy_(torch.arange(base2.numel(), dtype=torch.int32))
            w13, w2 = base13[offset:], base2[offset:]
            t13, t2 = bench.tight_payload(w13, w2, 2, g, d)
            assert t13.data_ptr() % 65536 == 0 and t2.data_ptr() % 65536 == 0, (g, d, offset)
            v = w13.view(2, m, plane)
            assert torch.equal(t13, torch.cat((v[0, :g].reshape(-1), v[1, :g].reshape(-1))) if g else v[0, :1].reshape(-1))
            assert torch.equal(t2, w2.view(m, plane)[: max(d, 1)].reshape(-1))


def test_split_layer_slots_have_different_projection_counts():
    layer = bench.make_layer("T1", "split", 256)
    counts = layer.counts()
    assert [c[1] for c in counts] != [c[2] for c in counts]
    assert sum(c[1] for c in counts) == sum(c[2] for c in counts) == 256


def test_manifest_refuses_missing_hashes(tmp_path, capsys):
    """Review #3872: a program without a machine-code hash can neither write nor pass a frozen-base manifest."""
    common = ["--plan-only", "--arch", "sm120", "--models", "q4", "--paths", "a8d", "--sets", "P:fq1p5+fq2",
              "--rows", "1", "--dists", "uniform", "--general", "none"]
    with pytest.raises(SystemExit, match="no machine-code hash"):
        bench.plan_only(bench.parse(common + ["--write-manifest", str(tmp_path / "m.json")]))
    nulls = tmp_path / "nulls.json"
    nulls.write_text(json.dumps({"q4:a8d:1:base:fq1p5+fq1p5": None}))
    with pytest.raises(SystemExit, match="no machine-code hash"):
        bench.plan_only(bench.parse(common + ["--base-manifest", str(nulls)]))
    with pytest.MonkeyPatch.context() as mp:      # a hash exists, but the manifest's entry is null
        mp.setattr(bench, "code_hash", lambda launch: "abc")
        with pytest.raises(SystemExit, match="manifest has no hash"):
            bench.plan_only(bench.parse(common + ["--base-manifest", str(nulls)]))
    capsys.readouterr()


# ------------------------------------------------------------------------------------------------- layouts
def _cuteafd_descriptor(layer, T):
    """Pass 1 of CuteAFD's staging planner (``LP/formats/fitq2.rs:1243-1300``), ported: stride E x T, -1
    padding, ``descriptor[slot * stride + expert] = tier << bits | counts[tier][slot]++`` in expert order."""
    E = layer.experts
    stride, bits = E * T, 9 if E <= 512 else 10
    d = [-1] * (3 * stride)
    counts = [[0, 0, 0] for _ in range(T)]
    for e in range(E):
        for slot, tier in ((0, layer.fc1[e]), (1, layer.fc1[e]), (2, layer.fc2[e])):
            d[slot * stride + e] = (tier << bits) | counts[tier][slot]
            counts[tier][slot] += 1
    return d, counts


@pytest.mark.parametrize("E", [256, 288])
@pytest.mark.parametrize("which", ["P:fq1p75+fq2-hi25", "T4-subset", "flat-fq2", "fallback-fq6"])
def test_legacy_layout_is_cuteafd_identity(which, E):
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import build_projection_tiered_maps

    if which == "flat-fq2":
        layer = bench.flat_layer("fq2", ("fq2", "fq2"), 0, E)
    elif which == "fallback-fq6":
        layer = bench.flat_layer("fq6", ("fq1p75", "fq6"), 1, E)
    else:
        layer = bench.make_layer(*which.rsplit("-", 1), E)
    (gate, up, down), codes = bench.legacy_layout(layer, E)
    mapping, descriptor = build_projection_tiered_maps(gate, up, down, tier_slots=(E, E), device=torch.device("cpu"))
    want, counts = _cuteafd_descriptor(layer, 2)
    assert mapping.tolist() == list(range(E))                     # identity global_to_combined
    assert descriptor.tolist() == want
    assert [list(c) for c in layer.counts()] + [[0, 0, 0]] * (2 - len(layer.codes)) == counts
    if which == "flat-fq2":
        assert codes == ("fq2", "fq2") and counts[1] == [0, 0, 0]    # canonical flat [x, x], slot 1 resident-empty


def test_slot_descriptor_is_d10_form():
    layer = bench.make_layer("T5", "run2", 288)
    d = layer.slot_descriptor()
    E, k = 288, len(layer.codes)
    assert len(d) == 3 * E
    counts = layer.counts()
    for row in range(3):
        for e in range(E):
            slot, local = d[row * E + e] >> 9, d[row * E + e] & 511
            assert slot < k and local < counts[slot][row]
            assert slot == (layer.fc1 if row < 2 else layer.fc2)[e]
    ungated = bench.LayerSpec(layer.codes, layer.fc1, layer.fc2, gated=False)
    assert ungated.slot_descriptor()[:E] == [-1] * E


def test_slot_layer_binds_all_four_abi_slots():
    layer = bench.make_layer("T1", "run2", 256)
    z = torch.zeros(1)
    sl = bench.SlotLayer(layer, tuple(bench.MARKERS[c] for c in layer.codes), (None,) * 3, layer.counts(),
                         torch.tensor(layer.slot_descriptor(), dtype=torch.int32), torch.arange(256), None, 256, z)
    rows = sl.abi_slots()
    assert len(rows) == bench.S_ABI == 4
    assert [r[0] for r in rows] == [20125, 20175, 2020, 0] and rows[3][1] == (0, 0, 0)
    assert all(sum(c) > 0 for _, c in rows[:3])


# ------------------------------------------------------------------------------------------------- scores
def test_verdict_and_bar():
    assert bench.verdict(0.999, 0.01) == "not slower" and bench.verdict(1.0, 0.0) == "not slower"
    assert bench.verdict(1.005, 0.01) == "within noise" and bench.verdict(1.02, 0.01) == "slower"
    assert bench.verdict(1.0001, 0.0) == "slower"
    assert bench.bar_2_5(104.9, 100.0) and not bench.bar_2_5(105.1, 100.0)
    assert bench.bar_2_5(11.4, 10.0) and not bench.bar_2_5(11.6, 10.0)      # 1.5 us small-cell allowance


def test_score_cell_columns():
    pair = bench.make_layer("P:fq1p5+fq2", "hi50", 256)
    one = bench.make_layer("P:fq1p5+fq2", "one:fq2", 256)
    flat = {"fq1p5": 90.0, "fq2": 100.0}
    us = {"paired:hi50": 99.0, "general:hi50": 99.5, "general:one:fq2": 103.0}
    shares = pair.nominal()
    c = bench.score_cell(pair, us, flat, 0.003, "hi50", shares, shares, 50.0)
    E = 0.5 * 90 + 0.5 * 100
    assert c["E"] == pytest.approx(E) and c["paired_M_over_E"] == pytest.approx(round(99 / E, 4))
    assert c["vs_paired"] == pytest.approx(round(99.5 / 99, 4)) and c["verdict_vs_paired"] == "slower"
    assert c["paired_slower_than_every_flat"] is False and c["E_over_floor"] == pytest.approx(round(E / 50, 4))
    assert bench.needs_confirm(c)
    c1 = bench.score_cell(one, us, flat, 0.05, "one:fq2", one.nominal(), one.nominal(), 50.0)
    assert c1["vs_flat"] == pytest.approx(1.03) and c1["verdict_vs_flat"] == "within noise"
    c2 = bench.score_cell(pair, {"paired:hi50": 101.0}, flat, 0.0, "hi50", shares, shares, 50.0)
    assert c2["paired_slower_than_every_flat"] is True and "verdict_vs_paired" not in c2 and not bench.needs_confirm(c2)


# ------------------------------------------------------------------------------------------------- planning
def test_plan_group_arms():
    g = bench.plan_group("q4", "a8d", "T1", 16, "uniform")
    assert g.capacity == 16 and set(g.cells) == {"run2", "equal", "subset", "split"}
    assert list(g.arms) == ["flat:fq1p25", "flat:fq1p75", "flat:fq2", "flat:fq1p25 again", "paired:subset"]
    assert g.arms["paired:subset"].program == ("fq1p25", "fq2")
    p = bench.plan_group("glmf", "a16p", "P:fq3+fq4", 2752, "zipf")
    assert p.capacity == 4096 and [a for a in p.arms if a.startswith("paired")] == [
        "paired:hi25", "paired:hi50", "paired:hi75", "paired:split"]
    r = bench.plan_group("q4", "a8d", "P:fq4+fq5", 4, "uniform")
    assert not r.arms and r.refused == {"set": "a8d refuses fq5"}


class FakeSlots:
    """A slot backend that only records what the harness hands it (the contract of the bench's docstring)."""

    name = "fake-slots"
    calls: list = []

    def refuse(self, path, markers):
        return None if len(markers) <= 4 else "k > 4"

    def compile(self, options, markers):
        FakeSlots.calls.append((dict(options), list(markers)))

        class Launch:
            fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = options["force_tile_config"]
            moe_block_size = options["moe_block_size"]

        return Launch()

    def route(self, launch, capacity):
        return {"slot_class": "L"}


def fake_backend():
    return FakeSlots()


def test_harness_takes_triple_general_arms_without_edits(capsys):
    FakeSlots.calls.clear()
    args = bench.parse(["--plan-only", "--arch", "sm120", "--models", "q4", "--paths", "a8d", "--sets", "T1,T5",
                        "--rows", "64", "--dists", "uniform",
                        "--general", "tests.moe.test_fitq2_general_bench_cpu:fake_backend"])
    bench.plan_only(args)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    general = {r["key"]: r["route"] for r in rows if r["kind"] == "program" and ":general:" in r["key"]}
    assert "q4:a8d:64:general:fq1p25+fq1p75+fq2" in general
    assert "q4:a8d:64:general:fq0p5+fq1p25+fq2+fq3" in general                 # four codes: the free fourth slot
    assert "q4:a8d:64:general:fq2" in general                                  # S = 1 against the flat program
    assert general["q4:a8d:64:general:fq1p25+fq1p75+fq2"]["slot_class"] == "L"
    opts, markers = next(c for c in FakeSlots.calls if c[1] == [20125, 20175, 2020])
    assert opts["a8_decode"] and opts["live_rows"] and opts["size_m"] == 64
    assert "tier0_num_experts" not in opts and "tier0_bits" not in opts      # the backend owns the slot ABI
    g = bench.plan_group("q4", "a8d", "T5", 64, "uniform", general=FakeSlots())
    assert {"general:run2", "general:equal", "general:subset", "general:one:fq0p5"} <= set(g.arms)
    assert len(g.arms["general:run2"].layer.codes) == 4


def test_load_general():
    assert bench.load_general("none") is None
    assert bench.load_general("paired-proxy").refuse("a8d", [1, 2, 3]) == "paired-proxy: k > 2"
    assert isinstance(bench.load_general("tests.moe.test_fitq2_general_bench_cpu:fake_backend"), FakeSlots)
    try:
        import b12x.moe._shared.kernels.w4a16.fitq2_slots  # noqa: F401
    except ImportError:
        assert bench.load_general("auto") is None      # no slot kernel on this tree yet: base arms only


def _plan(capsys, arch, model):
    args = bench.parse(["--plan-only", "--arch", arch, "--models", model, "--dists", "uniform", "--general", "none",
                        "--rows", ",".join(map(str, sorted({c for p in bench.PATHS
                                                             for c in bench.capacities(model, p)})))])
    bench.plan_only(args)
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


@pytest.mark.parametrize(("arch", "model"), [("sm120", "q4"), ("sm120", "glmf"), ("sm121", "q4"), ("sm121", "glmf2")])
def test_every_set_plans_offline(capsys, arch, model):
    """CPU plan test of the whole fixed set: every base program of every set, path and capacity dispatches
    offline; the only refusal is P:fq4+fq5 on the routed INT8 decode; fq6 alone takes (fq1p75, fq6); the INT8
    decode records a route per capacity."""
    rows = _plan(capsys, arch, model)
    refused = sorted({(r["path"], r["set"], r["arm"], r["error"]) for r in rows if r["kind"] in ("refused", "error")})
    assert refused == [("a8d", "P:fq4+fq5", "set", "a8d refuses fq5")]
    forms = {(r["path"], r["code"]): r["form"] for r in rows if r["kind"] == "form"}
    assert {k: v for k, v in forms.items() if v != "same"} == {(p, "fq6"): "fallback:fq1p75+fq6" for p in bench.PATHS}
    progs = [r for r in rows if r["kind"] == "program"]
    keys = {r["key"] for r in progs}
    for path in bench.PATHS:
        for cap in bench.capacities(model, path):
            for lo, hi in bench.PAIRS:
                if path == "a8d" and "fq5" in (lo, hi):
                    continue
                assert f"{model}:{path}:{cap}:base:{lo}+{hi}" in keys
    for r in progs:
        route = r["route"]
        assert route["kernel"], r["key"]
        if r["key"].split(":")[1] == "a8d":
            assert route["kernel"] == "W4A16MixedTrellisFitqA8Decode" and route["a8_decode"]
            assert route["fc1"] and route["fc2"] and route["routes"][-1][0] >= route["capacity"]
    kernels = {r["route"]["kernel"] for r in progs if r["key"].split(":")[1] == "a8p"}
    assert kernels <= ({"FitqMixedTrellisSM120LowWSA8Kernel", "FitqMixedTrellisSM120WSA8Kernel",
                        "FitqMixedTrellisWSA8Kernel"} if arch == "sm120" else {"FitqMixedTrellisWSA8Kernel"})


def test_report_from_a_results_file(tmp_path):
    rows = [dict(kind="cell", arch="sm120", path="a8d", model="q4", set="P:fq1p5+fq2", pattern="hi50", rows=1,
                 dist="uniform", capacity=1, E=10.0, paired_M_over_E=1.05, E_over_floor=3.0,
                 f_nominal={"fq1p5": 0.5, "fq2": 0.5}, w_work={"fq1p5": 0.4, "fq2": 0.6},
                 paired_slower_than_every_flat=True),
            dict(kind="arm", arch="sm120", path="a8d", model="q4", rows=1, arm="flat:fq2", us=10.5)]
    f = tmp_path / "r.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    text = bench.report(str(f))
    assert "### sm120 a8d q4: 1 cells" in text and "paired M/E geomean 1.0500" in text
    assert "| fq2 | 10.5 |" in text and "('P:fq1p5+fq2', 'hi50')" in text
