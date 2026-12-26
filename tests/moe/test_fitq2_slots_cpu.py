"""#1053 ticket (b): the FITQ 2.0 slot ABI contract on the CPU (no GPU, no compile).

DESIGN-1053 section 1.4(i): k = 1..4 layers validate; corrupted copies fail with the entry named (slot >= k,
local >= count, an ungated gate row not -1, a duplicate marker, a marker outside the menu, an absent slot with a
nonzero count or code, a tile-order mismatch); class choice, menu bitmask, route budgets and the sentinel guard.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_a8_decode as a8s
from b12x.moe._shared.kernels.w4a16.fitq2_routed_a8_decode import (
    A8R_COOP_BSUB,
    a8r_coop_config,
    a8r_coop_smem_layout,
    a8r_paired_launch_shape,
)

M = {"fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175,
     "fq2": 2020, "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235, "fq4": 4, "fq4p5": 10345, "fq5": 1035, "fq6": 1046}
MENU_H = a8s.a8s_class_menu("H")


def _rows(k, fc1, fc2, gated=True, bits=9):
    rows = []
    for name, slots in (("gate", fc1), ("up", fc1), ("down", fc2)):
        if name == "gate" and not gated:
            rows.append([-1] * len(fc1))
            continue
        seen = [0] * k
        row = []
        for s in slots:
            row.append((s << bits) | seen[s])
            seen[s] += 1
        rows.append(row)
    return rows


def _counts(k, fc1, fc2, gated=True):
    return [((fc1.count(s) if gated else 0), fc1.count(s), fc2.count(s)) for s in range(k)]


LAYERS = {
    1: (("fq2",), (0,) * 8, (0,) * 8),
    2: (("fq1p5", "fq4"), (0, 1, 0, 1, 0, 0, 1, 1), (1, 1, 0, 0, 0, 1, 0, 1)),
    3: (("fq1p25", "fq1p75", "fq2"), (0, 1, 2, 0, 1, 2, 0, 0), (2, 2, 1, 0, 0, 1, 1, 0)),
    4: (("fq0p5", "fq1p25", "fq2", "fq3"), (0, 1, 2, 3, 0, 1, 2, 3), (3, 2, 1, 0, 3, 2, 1, 0)),
}


def _check(codes, fc1, fc2, gated=True, rows=None, counts=None, menu=MENU_H):
    k = len(codes)
    fs.validate_slot_layer([M[c] for c in codes], counts or _counts(k, list(fc1), list(fc2), gated),
                           rows or _rows(k, fc1, fc2, gated), menu=menu, gated=gated, descriptor_bits=9,
                           experts=len(fc1))


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("gated", [True, False])
def test_valid_layers_k1_to_k4(k, gated):
    _check(*LAYERS[k], gated=gated)


def test_corrupt_slot_beyond_k_is_named():
    codes, fc1, fc2 = LAYERS[3]
    rows = _rows(3, fc1, fc2)
    rows[2][5] = (3 << 9) | 0
    with pytest.raises(ValueError, match=r"down descriptor of expert 5 names slot 3 >= k=3"):
        _check(codes, fc1, fc2, rows=rows)


def test_corrupt_local_beyond_count_is_named():
    codes, fc1, fc2 = LAYERS[3]
    rows = _rows(3, fc1, fc2)
    rows[1][2] = (2 << 9) | 7
    with pytest.raises(ValueError, match=r"up descriptor of expert 2: local 7 >= slot 2 count"):
        _check(codes, fc1, fc2, rows=rows)


def test_corrupt_repeated_local_and_negative_entry():
    codes, fc1, fc2 = LAYERS[2]
    rows = _rows(2, fc1, fc2)
    rows[0][2] = rows[0][0]
    with pytest.raises(ValueError, match="repeats"):
        _check(codes, fc1, fc2, rows=rows)
    rows = _rows(2, fc1, fc2)
    rows[2][4] = -1
    with pytest.raises(ValueError, match="down descriptor of expert 4 is -1"):
        _check(codes, fc1, fc2, rows=rows)


def test_count_larger_than_the_descriptor_names():
    codes, fc1, fc2 = LAYERS[2]
    counts = _counts(2, list(fc1), list(fc2))
    counts[0] = (counts[0][0], counts[0][1], counts[0][2] + 1)
    with pytest.raises(ValueError, match="slot 0 down count"):
        _check(codes, fc1, fc2, counts=counts)


def test_ungated_gate_row_must_be_minus_one():
    codes, fc1, fc2 = LAYERS[2]
    rows = _rows(2, fc1, fc2, gated=False)
    rows[0][3] = 0
    with pytest.raises(ValueError, match="ungated gate row must be -1, expert 3"):
        _check(codes, fc1, fc2, gated=False, rows=rows)
    counts = _counts(2, list(fc1), list(fc2), gated=False)
    counts[1] = (1, counts[1][1], counts[1][2])
    with pytest.raises(ValueError, match="ungated slot 1 has gate count"):
        _check(codes, fc1, fc2, gated=False, counts=counts)


def test_duplicate_and_foreign_markers():
    _, fc1, fc2 = LAYERS[2]
    with pytest.raises(ValueError, match="duplicate code"):
        _check(("fq2", "fq2"), fc1, fc2)
    with pytest.raises(ValueError, match="not in the binary's menu"):
        _check(("fq1p5", "fq4"), fc1, fc2, menu=a8s.a8s_class_menu("M"))
    with pytest.raises(ValueError, match="not in the binary's menu"):
        _check(("fq2", "fq5"), fc1, fc2)
    _check(("fq2", "fq5"), fc1, fc2, menu=a8s.a8s_class_menu("X"))
    with pytest.raises(ValueError, match="absent code 0"):
        fs.validate_slot_layer([0, 2020], _counts(2, list(fc1), list(fc2)), _rows(2, fc1, fc2), menu=MENU_H,
                               gated=True, descriptor_bits=9, experts=8)


def test_slot_count_and_empty_resident_slot():
    fc1 = fc2 = (0, 1, 2, 3, 4) * 2
    with pytest.raises(ValueError, match="1..4 codes, got 5"):
        _check(("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5"), fc1, fc2)
    codes, fc1, fc2 = LAYERS[2]
    counts = _counts(2, list(fc1), list(fc2)) + [(0, 0, 0)]
    with pytest.raises(ValueError, match="resident slot 2 has no expert"):
        fs.validate_slot_layer([M["fq1p5"], M["fq4"], M["fq6"]], counts, _rows(2, fc1, fc2), menu=MENU_H,
                               gated=True, descriptor_bits=9, experts=8)


def test_absent_slots_must_be_code_zero_and_empty():
    fs.validate_abi_slots((2020, 2030, 0, 0), ((1, 1, 1), (1, 1, 1), (0, 0, 0), (0, 0, 0)), 2)
    with pytest.raises(ValueError, match="absent slot 2 must have code 0"):
        fs.validate_abi_slots((2020, 2030, 4, 0), ((1, 1, 1), (1, 1, 1), (0, 0, 0), (0, 0, 0)), 2)
    with pytest.raises(ValueError, match="absent slot 3 must have code 0 and zero counts"):
        fs.validate_abi_slots((2020, 2030, 0, 0), ((1, 1, 1), (1, 1, 1), (0, 0, 0), (0, 1, 0)), 2)


def test_class_choice_and_menu_mask():
    assert a8s.a8s_class_for([M["fq1p25"], M["fq1p75"], M["fq2"]]) == "L"
    assert a8s.a8s_class_for([M["fq1"], M["fq1p5"], M["fq2p5"]]) == "L"
    assert a8s.a8s_class_for([M["fq0p5"], M["fq1p25"], M["fq2"], M["fq3"]]) == "M"
    assert a8s.a8s_class_for([M["fq3p5"]]) == "M"
    assert a8s.a8s_class_for([M["fq0p75"], M["fq2"], M["fq4"]]) == "H"
    assert a8s.a8s_class_for([M["fq1p75"], M["fq3"], M["fq6"]]) == "H"
    assert a8s.a8s_class_for([2, 3, 6]) == "H"        # stored widths of fq2/fq3/fq6
    assert len(a8s.a8s_class_menu("L")) == 8 and len(a8s.a8s_class_menu("M")) == 10 and len(MENU_H) == 13
    assert fs.fitq2_code_menu_mask(a8s.a8s_class_menu("L")) == 0xFF
    assert fs.fitq2_code_menu_mask(MENU_H) == (0xFFF | (1 << 14))
    assert a8s.a8s_class_for([M["fq5"]]) == a8s.a8s_class_for([M["fq4"], M["fq5"]]) == "X"
    assert a8s.a8s_class_for([M[c] for c in M if c != "fq5"]) == "H"


@pytest.mark.parametrize("sm121", [False, True])
@pytest.mark.parametrize("geom", [(2048, 512, True), (4096, 2048, True), (4096, 1024, True), (4096, 512, True),
                                  (1536, 1536, True), (1536, 768, True), (1536, 384, True), (768, 4096, False)],
                         ids=["q4", "glmf", "glmf-1024", "glmf-512", "hy4f", "hy4f-768", "hy4f-384", "nemo"])
@pytest.mark.parametrize("cls", ["L", "M", "H", "X"])
def test_route_plans_fit_every_menu_code(cls, geom, sm121):
    """Every route of a class binary fits its pinned CTAs for every menu code, rings trimmed only below their own
    depth and never below 2; the class region is the largest trimmed layout."""
    hidden, inter, gated = geom
    kinds = a8s.A8S_CLASSES[cls]
    for _, fc1, fc2 in a8s.a8s_routes(hidden, inter, cls, max_rows=64, sm121=sm121):
        for is_fc1, (nt, b_sub) in ((True, fc1), (False, fc2)):
            k, n16 = (hidden, inter // 16) if is_fc1 else (inter, hidden // 16)
            plan = a8s.a8s_plan_route(cls, kinds, k=k, n16=n16, nt=nt, b_sub=b_sub, sm121=sm121, gated=gated,
                                      is_fc1=is_fc1)
            assert a8s.a8s_ctas(plan.threads, plan.smem, 1) >= plan.ctas, plan
            for kind, stages in zip(kinds, plan.stages):
                tw = a8s._tile_words(kind)
                if b_sub == A8R_COOP_BSUB:
                    shape = (nt, tw, k // 128, sm121, max(map(a8s._tile_words, kinds)))
                    assert 2 <= stages <= a8r_coop_config(*shape)[3]
                    assert a8r_coop_smem_layout(*shape, stages)[4] <= plan.smem
                else:
                    assert 1 <= stages <= 3
                    assert a8s.a8s_split_bytes(k, nt, b_sub, tw, stages) <= plan.smem


def test_route_ctas_follow_the_paired_programs_of_the_class():
    """The pinned CTAs of a route are the best paired residency among the layers the class serves, or as many as its
    shared memory leaves room for."""
    for cls in ("L", "M", "H", "X"):
        for nt, b_sub in ((4, 0), (8, 0), (2, 2)):
            plan = a8s.a8s_plan_route(cls, a8s.A8S_CLASSES[cls], k=2048, n16=32, nt=nt, b_sub=b_sub, sm121=False,
                                      gated=True, is_fc1=True)
            most = 102400 // (plan.smem + 1024)
            for kind in a8s._class_own_codes(cls):
                threads, bound, _ = a8r_paired_launch_shape(2048, nt, b_sub, a8s._tile_words(kind), sm121=False)
                if threads == plan.threads:
                    assert plan.ctas >= min(bound, most)


@pytest.mark.parametrize("sm121", [False, True])
def test_class_x_routes_are_class_hs_with_the_same_blocks_per_sm(sm121):
    """A layer without fq5 and fq5p5 loses no residency on class X: same routes, same CTAs/SM, and its codes keep their
    rings."""
    for hidden, inter in ((4096, 2048), (4096, 1024), (4096, 512), (4096, 256), (1536, 1536), (1536, 768), (1536, 384)):
        routes = {c: a8s.a8s_routes(hidden, inter, c, max_rows=64, sm121=sm121) for c in "HX"}
        assert routes["H"] == routes["X"]
        for _, fc1, fc2 in routes["H"]:
            for is_fc1, (nt, b_sub) in ((True, fc1), (False, fc2)):
                k, n16 = (hidden, inter // 16) if is_fc1 else (inter, hidden // 16)
                h, x = (a8s.a8s_plan_route(c, a8s.A8S_CLASSES[c], k=k, n16=n16, nt=nt, b_sub=b_sub, sm121=sm121,
                                           gated=True, is_fc1=is_fc1) for c in "HX")
                assert (x.ctas, x.threads, x.budget) == (h.ctas, h.threads, h.budget), (hidden, inter, h, x)
                stages = dict(zip(a8s.A8S_CLASSES["X"], x.stages))
                assert tuple(stages[kind] for kind in a8s.A8S_CLASSES["H"]) == h.stages, (hidden, inter, h, x)


def test_sentinel_guard_cpu():
    g = fs.slot_sentinel(torch.device("cpu"))
    assert g.numel() * 4 == fs.SENTINEL_BYTES and g.data_ptr() % 128 == 0
    assert g.view(torch.float32)[3].item() == 0.5 and int(g[:3].abs().sum()) == 0 and int(g[4:].abs().sum()) == 0
    assert fs.slot_sentinel(torch.device("cpu")) is g


def _fake_launch(order="input_major", gated=True, E=8):
    return fs.FitqSlotsCompileResult(
        compiled=None, topk_sum=None, trellis_lut=None, kernel=None, size_m=8, hidden_size=128,
        intermediate_size=128, top_k=2, total_experts=E, route_num_experts=E, trellis_codebook="fitq",
        moe_block_size=8, max_m_blocks=4, sms=1, shared_memory_bytes=0, rotation_input_dtype="bf16",
        route_ids_dtype=torch.int32, tile_order=order,
        fitq2_routed_layout="option_c_input_major" if order == "input_major" else "option_c_n64_major",
        activation="silu" if gated else "relu2", live_rows=False, slot_class="H", code_menu=MENU_H,
        fitq_code_menu=fs.fitq2_code_menu_mask(MENU_H))


def _cpu_tier(marker, g, d, order="input_major", hidden=128, inter=128, gated=True):
    from b12x.moe._shared.trellis_codebooks import trellis_tile_u32

    plane = (hidden // 16) * (inter // 16) * trellis_tile_u32(marker)
    planes = max((2 if gated else 1) * g, 1)
    return SimpleNamespace(
        trellis_codebook="fitq", tile_order=order, num_experts=max(g, 1),
        w13=torch.zeros(planes * plane, dtype=torch.int32), w2=torch.zeros(max(d, 1) * plane, dtype=torch.int32),
        w13_scale=torch.zeros(4, dtype=torch.uint8), w2_scale=torch.zeros(4, dtype=torch.uint8),
        w13_global_scale=torch.ones((2 if gated else 1) * g * inter, dtype=torch.float32),
        w2_global_scale=torch.ones(d * hidden, dtype=torch.float32))


def _cpu_bind(codes, fc1, fc2, *, order="input_major", tier_order=None, w2_extra=0, markers=None):
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations

    E, k = len(fc1), len(codes)
    counts = _counts(k, list(fc1), list(fc2))
    tiers = [_cpu_tier(M[c], counts[s][1], counts[s][2] + (w2_extra if s == 0 else 0), order=tier_order or order)
             for s, c in enumerate(codes)]
    rows = _rows(k, fc1, fc2)
    desc = torch.tensor([v for r in rows for v in r], dtype=torch.int32)
    rot = MixedTrellisRotations(intermediate=torch.ones(E, 3 * 128, dtype=torch.float16),
                                gate_suh=torch.ones(E, 128, dtype=torch.float16),
                                up_suh=torch.ones(E, 128, dtype=torch.float16),
                                down_svh=torch.ones(E, 128, dtype=torch.float16))
    markers = list(markers) if markers is not None else [M[c] for c in codes]
    return fs.bind_mixed_trellis_slots(tiers, markers, torch.arange(E, dtype=torch.int32), desc, rot,
                                       _fake_launch(order, E=E), counts=counts)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_binder_binds_all_four_slots(k):
    codes, fc1, fc2 = LAYERS[k]
    b = _cpu_bind(codes, fc1, fc2)
    assert b.k == k and len(b.tier_pointers) == 4 and b.total_experts == 8
    assert b.codes[:k] == tuple(M[c] for c in codes) and b.codes[k:] == (0,) * (4 - k)
    assert b.counts[k:] == ((0, 0, 0),) * (4 - k)


def test_binder_refuses_tile_order_mismatch_and_wrong_w2():
    codes, fc1, fc2 = LAYERS[2]
    with pytest.raises(ValueError, match="tile_order 'n64_major'"):
        _cpu_bind(codes, fc1, fc2, tier_order="n64_major")
    with pytest.raises(ValueError, match="W2 holds"):
        _cpu_bind(codes, fc1, fc2, w2_extra=1)


def test_planner_entry_refusals_before_any_device_work():
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis

    common = dict(size_m=8, hidden_size=256, intermediate_size=256, top_k=2, max_m_blocks=8, sms=1,
                  max_shared_mem=101376, force_tile_config=(64, 128, 64, 128), trellis_codebook="fitq",
                  activations="a8", a8_decode=True)
    with pytest.raises(ValueError, match="replaces tier0_bits"):
        compile_mixed_trellis(tier_bits=[2020], tier0_bits=2020, route_num_experts=8, **common)
    with pytest.raises(ValueError, match="route_num_experts"):
        compile_mixed_trellis(tier_bits=[2020], **common)
    with pytest.raises(ValueError, match="routed INT8 decode"):
        fs.compile_fitq2_slots(tier_bits=[2020], route_num_experts=8, **dict(common, a8_decode=False))
    with pytest.raises(ValueError, match="distinct"):
        fs.compile_fitq2_slots(tier_bits=[2020, 2020], route_num_experts=8, **common)
    for alias, canonical in ((2, 2020), (3, 2030), (6, 1046)):     # review #3997: stored-width aliases refused
        with pytest.raises(ValueError, match=f"code {alias} is the stored-width alias .*marker {canonical}"):
            fs.compile_fitq2_slots(tier_bits=[alias], route_num_experts=8, **common)
    with pytest.raises(ValueError, match="not all in class L"):
        fs.compile_fitq2_slots(tier_bits=[2020, 4], slot_class="L", route_num_experts=8, **common)


@pytest.mark.parametrize("code,alias,canonical", [("fq2", 2, 2020), ("fq3", 3, 2030), ("fq6", 6, 1046)])
def test_binder_refuses_stored_width_aliases(code, alias, canonical):
    """Review #3997: the device dispatch tree holds canonical markers only, so the host refuses the stored-width
    aliases 2 / 3 / 6 before the storage check, the Q-header lookup and the ABI packing."""
    with pytest.raises(ValueError, match=f"slot 0: code {alias} is the stored-width alias of {code}.*{canonical}"):
        fs.validate_slot_layer([alias], [(8, 8, 8)], _rows(1, (0,) * 8, (0,) * 8), menu=MENU_H, gated=True,
                               descriptor_bits=9, experts=8)
    with pytest.raises(ValueError, match=f"code {alias} is the stored-width alias"):
        _cpu_bind((code, "fq1p5"), LAYERS[2][1], LAYERS[2][2], markers=[alias, M["fq1p5"]])
    assert _cpu_bind((code, "fq1p5"), LAYERS[2][1], LAYERS[2][2]).codes[0] == canonical


def _spec():
    return (("a", torch.float16, 64, "a"), ("b", torch.int32, 16, "b"), ("c", torch.int32, 16, "b"))


def test_workspace_check_refuses_small_wrong_or_overlapping_buffers():
    """Review #3997 BLOCKER: every workspace buffer is checked against the compiled capacity, dtype, device,
    alignment and non-aliasing before packing and launch (CPU tensors stand in for device buffers)."""
    dev = torch.device("cpu")
    ok = SimpleNamespace(a=torch.empty(64, dtype=torch.float16), b=torch.empty(16, dtype=torch.int32))
    ok.c = ok.b                                        # one alias group may share memory
    fs.check_slot_buffers(_spec(), ok, dev, others=(("output", torch.empty(8)),))
    small = SimpleNamespace(a=torch.empty(32, dtype=torch.float16), b=ok.b, c=ok.b)
    with pytest.raises(ValueError, match="buffer a .*at least 64 elements"):
        fs.check_slot_buffers(_spec(), small, dev)
    wrong = SimpleNamespace(a=torch.empty(64, dtype=torch.float32), b=ok.b, c=ok.b)
    with pytest.raises(ValueError, match="buffer a must be contiguous torch.float16"):
        fs.check_slot_buffers(_spec(), wrong, dev)
    base = torch.empty(256, dtype=torch.int32)
    overlap = SimpleNamespace(a=base.view(torch.float16)[:64], b=base[8:24], c=base[8:24])
    with pytest.raises(ValueError, match="buffers a and b overlap"):
        fs.check_slot_buffers(_spec(), overlap, dev)
    with pytest.raises(ValueError, match="buffers a and output overlap"):
        fs.check_slot_buffers(_spec(), ok, dev, others=(("output", ok.a),))
    with pytest.raises(ValueError, match="buffer b must be"):
        fs.check_slot_buffers(_spec(), SimpleNamespace(a=ok.a, b=None, c=ok.b), dev)


def test_buffer_spec_cache_is_per_workspace_geometry(monkeypatch):
    """Review #3998 NIT: the spec cache lives on the compiled result and is shared by its compile-cache replace()
    copies, keyed by (route_num_experts, sms, workspace_sms): it holds one entry per geometry, not one per launch."""
    from dataclasses import replace

    from b12x.moe._shared.kernels.w4a16 import mixed_trellis

    calls = []

    def fake_buffers(launch, *, device, sms, route_num_experts):
        calls.append((sms, route_num_experts))
        t = lambda n, dt=torch.int32: torch.empty(n, dtype=dt, device=device)  # noqa: E731
        return SimpleNamespace(**{name: t(route_num_experts + 4) for name in fs.SLOT_BUFFER_FIELDS})

    monkeypatch.setattr(mixed_trellis, "_make_mixed_trellis_buffers", fake_buffers)
    launch = _fake_launch(E=8)
    spec = fs.slot_buffer_spec(launch, 8, launch.sms)
    for _ in range(5):                                   # compile-cache hits: fresh replace() copies, same geometry
        copy = replace(launch, topk_sum=None)
        assert copy.buffer_specs is launch.buffer_specs
        assert fs.slot_buffer_spec(copy, 8, copy.sms) == spec
    assert len(calls) == 1 and len(launch.buffer_specs) == 1
    other = replace(launch, route_num_experts=16, total_experts=16)
    fs.slot_buffer_spec(other, 16, other.sms)
    assert len(calls) == 2 and len(launch.buffer_specs) == 2
    assert {name for name, *_ in spec} == set(fs.SLOT_BUFFER_FIELDS)


Q4, GLMF = (2048, 512), (4096, 2048)
CAPS = (1, 4, 8, 16, 24, 32, 64)


@pytest.mark.parametrize("arch", ["sm_120", "sm_120a", "sm121", (12, 0), (12, 1)])
def test_dispatch_keeps_the_old_program_for_one_and_two_codes(arch):
    """TJ Ask #336: the slot kernel is not shown to be never slower, so it is the default only where no old program
    exists (3-4 codes)."""
    codes = [c for c in M if M[c] in MENU_H]
    for geom in (Q4, GLMF):
        for cap in CAPS:
            for i, a in enumerate(codes):
                assert fs.fitq2_slots_dispatch(arch, [M[a]], *geom, cap) == "flat"
                for b in codes[i + 1:]:
                    assert fs.fitq2_slots_dispatch(arch, [M[b], M[a], M[b]], *geom, cap) == "paired"
            for k in (3, 4):
                assert fs.fitq2_slots_dispatch(arch, [M[c] for c in LAYERS[k][0]], *geom, cap) == "general"


def test_dispatch_runs_every_layer_of_a_slot_package_on_the_slot_kernel():
    """A slot-class package binds one slot program for all its layers (CuteAFD #1053 (a4))."""
    for k in LAYERS:
        markers = [M[c] for c in LAYERS[k][0]]
        assert fs.fitq2_slots_dispatch("sm_120", markers, *Q4, 1, slot_package=True) == "general"
        assert fs.fitq2_slots_dispatch("sm_120", markers, *Q4, 1, slot_package=True, force="general") == "general"
    with pytest.raises(ValueError, match="cannot serve a slot-class package"):
        fs.fitq2_slots_dispatch("sm_120", [M["fq2"]], *Q4, 1, slot_package=True, force="flat")


def test_dispatch_force_names_the_program_and_refuses_one_that_cannot_serve():
    one, two, three = ([M[c] for c in LAYERS[k][0]] for k in (1, 2, 3))
    for markers, old in ((one, "flat"), (two, "paired")):
        assert fs.fitq2_slots_dispatch("sm_120", markers, *Q4, 1, force="general") == "general"
        assert fs.fitq2_slots_dispatch("sm_120", markers, *Q4, 1, force=old) == old
    for markers, program in ((one, "paired"), (two, "flat"), (three, "flat"), (three, "paired")):
        with pytest.raises(ValueError, match=f"the {program} program cannot serve a layer of"):
            fs.fitq2_slots_dispatch("sm_120", markers, *Q4, 1, force=program)
    with pytest.raises(ValueError, match="unknown program"):
        fs.fitq2_slots_dispatch("sm_120", one, *Q4, 1, force="slots")


def test_dispatch_allowlist_flips_only_its_own_cell(monkeypatch):
    assert fs.FITQ2_SLOTS_FASTER_CELLS == {}               # #1053 (b): no cell is over 2% faster in both runs
    cell = ("a8_decode", "sm_120", ("fq1", "fq1p5"), Q4, 1)
    monkeypatch.setitem(fs.FITQ2_SLOTS_FASTER_CELLS, cell, "main 0.90, swapped 0.91")
    markers = [M["fq1p5"], M["fq1"]]
    assert fs.fitq2_slots_dispatch("sm_120a", markers, *Q4, 1) == "general"
    assert fs.fitq2_slots_dispatch("sm_120a", markers, *Q4, 1, force="paired") == "paired"
    assert fs.fitq2_slots_dispatch("sm_121", markers, *Q4, 1) == "paired"
    assert fs.fitq2_slots_dispatch("sm_120", markers, *GLMF, 1) == "paired"
    assert fs.fitq2_slots_dispatch("sm_120", markers, *Q4, 4) == "paired"
    assert fs.fitq2_slots_dispatch("sm_120", [M["fq1"]], *Q4, 1) == "flat"


def test_dispatch_refusals():
    for path in fs.SLOT_DISPATCH_PATHS:
        for k in LAYERS:
            markers = [M[c] for c in LAYERS[k][0]]
            if path in fs._DISPATCH_KINDS:
                assert fs.fitq2_slots_dispatch("sm_120", markers, *Q4, 8, path=path) in ("flat", "paired", "general")
                continue
            for kw in ({}, {"slot_package": True}, {"force": "general"}):
                with pytest.raises(ValueError, match=f"path '{path}' has no slot kernel in this tree"):
                    fs.fitq2_slots_dispatch("sm_120", markers, *Q4, 8, path=path, **kw)
    with pytest.raises(ValueError, match="unknown path 'a8d'"):
        fs.fitq2_slots_dispatch("sm_120", [M["fq2"]], *Q4, 8, path="a8d")
    with pytest.raises(ValueError, match="stored-width alias"):
        fs.fitq2_slots_dispatch("sm_120", [6], *Q4, 8)
    for kinds in (("fq5",), ("fq4", "fq5")):          # no flat or paired INT8 decode of fq5
        assert fs.fitq2_slots_dispatch("sm_120", [M[c] for c in kinds], *Q4, 8) == "general"
        with pytest.raises(ValueError, match="fq5 .slot kernels only"):
            fs.fitq2_slots_dispatch("sm_120", [M[c] for c in kinds], *Q4, 8, force=("flat", "paired")[len(kinds) - 1])
    for markers in ([], [M[c] for c in ("fq0p5", "fq1", "fq2", "fq3", "fq4")]):
        with pytest.raises(ValueError, match="holds 1..4 distinct codes"):
            fs.fitq2_slots_dispatch("sm_120", markers, *Q4, 8)
