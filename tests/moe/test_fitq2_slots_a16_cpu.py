"""#1053 ticket (d): the A16 decode slot planner, class menus and C6 shared layouts on the CPU (no GPU, no compile).

- C6 classes (L = six low codes + fq2, M = + fq3, fq6, H = + fq4) and the generic classes; which kernel a layer takes;
- every C6 code keeps the ring its own flat program has, every class fits C6's 4 CTAs/SM, and no code's region
  reaches the zero row or the control words;
- the slot ABI host checks on the A16 path (fq5 decodes there, stored-width aliases are refused), the A16 default
  dispatch, the bench backend, and the planner refusals before any device work.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_a16_decode as a16g
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_a8_decode as a8s
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_c6_decode as c6s
from b12x.moe._shared.kernels.w4a16.fitq2_lowbit_sm120 import W4A16MixedTrellisSM120FitqLowDecode
from b12x.moe._shared.trellis_codebooks import FITQ_LOW_LAYOUTS, trellis_tile_u32
from tests.moe.test_fitq2_slots_cpu import _counts, _rows

M = dict(fs.A16_MARKER_OF)
LOWS = ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75")
A_SLAB_M1, A_SLAB_FULL = 256, 2048


def _markers(*kinds):
    return tuple(M[k] for k in kinds)


def test_c6_classes_nested_and_fq4_is_the_top():
    assert c6s.C6S_CLASSES["L"] == LOWS + ("fq2",)
    assert set(c6s.C6S_CLASSES["L"]) < set(c6s.C6S_CLASSES["M"]) < set(c6s.C6S_CLASSES["H"])
    assert set(c6s.C6S_CLASSES["M"]) - set(c6s.C6S_CLASSES["L"]) == {"fq3", "fq6"}
    assert set(c6s.C6S_CLASSES["H"]) - set(c6s.C6S_CLASSES["M"]) == {"fq4"}
    assert c6s.c6s_class_for_kinds(("fq1p25", "fq1p75", "fq2")) == "L"
    assert c6s.c6s_class_for_kinds(("fq1p75", "fq3", "fq6")) == "M"
    assert c6s.c6s_class_for_kinds(("fq0p75", "fq2", "fq4")) == "H"
    for kinds in (("fq2p5",), ("fq1", "fq3p5"), ("fq4p5",), ("fq5",)):
        assert c6s.c6s_class_for_kinds(kinds) is None
    assert c6s.c6s_class_menu("M") == _markers(*LOWS, "fq2", "fq3", "fq6")
    with pytest.raises(ValueError, match="unknown class"):
        c6s.c6s_class_menu("X")


def test_generic_classes_cover_every_a16_code():
    every = set(M)
    top = a16g.A16G_CLASSES[a16g.A16G_CLASS_ORDER[-1]]
    assert set(top) == every
    for a, b in zip(a16g.A16G_CLASS_ORDER, a16g.A16G_CLASS_ORDER[1:], strict=False):
        assert set(a16g.A16G_CLASSES[a]) < set(a16g.A16G_CLASSES[b])
    assert a16g.a16g_class_for(_markers("fq1", "fq1p5", "fq2p5")) == a16g.A16G_CLASS_ORDER[0]
    assert a16g.a16g_class_for(_markers("fq4", "fq5")) == "H"
    assert a16g.a16g_class_for(_markers("fq4", "fq5p5")) == a16g.A16G_CLASS_ORDER[-1] == "X"


def _flat_ring(bits, tile_n, a_slab):
    """The ring of the flat (bits, bits) program: #1052 ``_native_rings`` (low codes, fq6) or C6's ``_b_ring``."""
    if bits in FITQ_LOW_LAYOUTS or bits == 6:
        stub = SimpleNamespace(tier0=SimpleNamespace(trellis_bits=bits), tier1=SimpleNamespace(trellis_bits=bits),
                               _tier_tile_u32=lambda b: trellis_tile_u32(int(b)), persistent_a_slab_bytes=a_slab)
        return W4A16MixedTrellisSM120FitqLowDecode._native_rings(stub, tile_n, {})[bits]
    return (3 if bits == 4 and tile_n == 64 else 4), 32 * (tile_n // 16) * 8 * bits


@pytest.mark.parametrize(("tile_n", "a_slab"), [(64, A_SLAB_M1), (64, A_SLAB_FULL), (32, A_SLAB_FULL)])
def test_every_c6_code_keeps_its_flat_ring(tile_n, a_slab):
    for kind, bits in c6s.C6S_STREAM_BITS.items():
        assert c6s.c6s_code_ring(bits, tile_n, a_slab, 4, {}) == _flat_ring(bits, tile_n, a_slab), kind


@pytest.mark.parametrize("cls", c6s.C6S_CLASS_ORDER)
@pytest.mark.parametrize(("tile_n", "a_slab"), [(64, A_SLAB_M1), (64, A_SLAB_FULL), (32, A_SLAB_FULL)])
def test_c6_class_layout_fits_four_ctas_and_keeps_regions_apart(cls, tile_n, a_slab):
    rings = {c6s.C6S_STREAM_BITS[k]: c6s.c6s_code_ring(c6s.C6S_STREAM_BITS[k], tile_n, a_slab, 4, {})
             for k in c6s.C6S_CLASSES[cls]}
    per, zero16, ctrl, words = c6s.c6s_layout(tile_n, rings, a_slab)
    assert words * 4 + 1024 <= 102400 // 4
    fold = 1024 if tile_n == 32 else 2048
    for bits, (a_off, fold_off) in per.items():
        depth, slab = rings[bits]
        assert a_off == depth * slab and fold_off == a_off + depth * a_slab
        assert fold_off + fold <= zero16
    assert zero16 >= 8 * (tile_n + 8) * 2 and ctrl == zero16 + 16 and words * 4 >= ctrl + 44


def test_slot_kernels_never_reassign_a_device_parameter():
    """A local of a copied kernel body that shares a parameter's name overwrites it for the rest of a persistent CTA
    (C6's ROT action stores ``up0, up1``; as slot parameters those were the up-expert counts, and the CTA's next
    up-projection chunk compared its expert with per-thread garbage and hung)."""
    seen = 0
    for mod in (c6s, a16g, a8s):
        for fn in ast.walk(ast.parse(Path(mod.__file__).read_text())):
            if not isinstance(fn, ast.FunctionDef) or not any(
                    isinstance(d, ast.Attribute) and d.attr in ("kernel", "jit") for d in fn.decorator_list):
                continue
            seen += 1
            params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
            stored = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            assert not stored & params, (mod.__name__, fn.name, sorted(stored & params))
    assert seen >= 3


def test_a16_plan_picks_c6_where_every_code_has_a_body():
    assert fs.a16s_plan(_markers("fq1p25", "fq1p75", "fq2")) == ("c6", "L")
    assert fs.a16s_plan(_markers("fq0p75", "fq1p25")) == ("c6", "L")          # low + low on C6 (was generic)
    assert fs.a16s_plan(_markers("fq0p5", "fq1p25", "fq2", "fq3")) == ("c6", "M")
    assert fs.a16s_plan(_markers("fq1p75", "fq3", "fq6")) == ("c6", "M")
    assert fs.a16s_plan(_markers("fq0p75", "fq2", "fq4")) == ("c6", "H")
    g = a16g.a16g_class_for
    assert fs.a16s_plan(_markers("fq1", "fq1p5", "fq2p5")) == ("generic", g(_markers("fq1", "fq1p5", "fq2p5")))
    assert fs.a16s_plan(_markers("fq4", "fq5")) == ("generic", g(_markers("fq4", "fq5")))
    assert fs.a16s_plan(_markers("fq1p25", "fq1p75", "fq2"), c6_ok=False)[0] == "generic"
    assert fs.a16s_plan(None, slot_class="M", slot_kernel="c6") == ("c6", "M")
    with pytest.raises(ValueError, match="no c6 A16 decode class"):
        fs.a16s_plan(_markers("fq1", "fq2p5"), slot_kernel="c6")
    with pytest.raises(ValueError, match="not all in c6 class L"):
        fs.a16s_plan(_markers("fq1", "fq3"), slot_class="L", slot_kernel="c6")
    with pytest.raises(ValueError, match="needs SM120"):
        fs.a16s_plan(_markers("fq1",), slot_kernel="c6", c6_ok=False)
    with pytest.raises(ValueError, match="1..4 distinct"):
        fs.a16s_plan(_markers("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5"))
    for alias, kind in ((2, "fq2"), (3, "fq3"), (6, "fq6")):
        with pytest.raises(ValueError, match=f"stored-width alias of {kind}"):
            fs.a16s_plan((alias,))


def test_c6_eligibility_is_the_paired_planners():
    ok = dict(arch=(12, 0), activation="silu", size_m=80, moe_block_size=8, hidden_size=2048, intermediate_size=512,
              force_tile_config=(64, 256, 64, 256), rotation_input_dtype="bf16", full_rotation_output_dtype="fp32")
    assert fs.a16s_c6_eligible(**ok)
    for change in (dict(arch=(12, 1)), dict(size_m=128), dict(activation="relu2"), dict(moe_block_size=16),
                   dict(force_tile_config=(64, 256, 128, 256)), dict(intermediate_size=576)):
        assert not fs.a16s_c6_eligible(**{**ok, **change}), change


def test_a16_path_validation_takes_fq5_and_refuses_aliases():
    menu = a16g.a16g_class_menu(a16g.A16G_CLASS_ORDER[-1])
    codes = _markers("fq4", "fq5")
    fc1, fc2 = [0, 1, 0, 1], [1, 1, 0, 0]
    fs.validate_slot_layer(codes, _counts(2, fc1, fc2), _rows(2, fc1, fc2), menu=menu, gated=True,
                           descriptor_bits=9, experts=4, path="a16_decode")
    with pytest.raises(ValueError):
        fs.validate_slot_layer(codes, _counts(2, fc1, fc2), _rows(2, fc1, fc2), menu=fs.a8s_class_menu("H"),
                               gated=True, descriptor_bits=9, experts=4)
    with pytest.raises(ValueError, match="stored-width alias"):
        fs.validate_slot_layer((4, 6), _counts(2, fc1, fc2), _rows(2, fc1, fc2), menu=menu, gated=True,
                               descriptor_bits=9, experts=4, path="a16_decode")
    with pytest.raises(ValueError, match="not in the binary's menu"):
        fs.validate_slot_layer(_markers("fq1", "fq2p5"), _counts(2, fc1, fc2), _rows(2, fc1, fc2),
                               menu=c6s.c6s_class_menu("L"), gated=True, descriptor_bits=9, experts=4,
                               path="a16_decode")
    with pytest.raises(ValueError, match="unknown path"):
        fs.validate_slot_layer(codes, _counts(2, fc1, fc2), _rows(2, fc1, fc2), menu=menu, gated=True,
                               descriptor_bits=9, experts=4, path="a8")


def test_a16_dispatch_follows_the_shared_policy_with_the_a16_codes(monkeypatch):
    def go(*kinds, **kw):
        return fs.fitq2_slots_dispatch("sm_120", _markers(*kinds), 2048, 512, 16, path="a16_decode", **kw)

    assert go("fq2") == "flat" and go("fq1p25", "fq2") == "paired"
    assert go("fq1p25", "fq1p75", "fq2") == "general" and go("fq2", slot_package=True) == "general"
    # fq5 has a paired A16 program but no paired INT8 one: the path picks the program.
    assert go("fq4", "fq5") == "paired" and go("fq3", "fq4", "fq5") == "general"
    assert fs.fitq2_slots_dispatch("sm_120", _markers("fq4", "fq5"), 2048, 512, 16, path="a8_decode") == "general"
    with pytest.raises(ValueError, match="stored-width alias"):
        fs.fitq2_slots_dispatch("sm_120", [2], 2048, 512, 16, path="a16_decode")
    # Every path has a slot kernel now, under the same policy; a path without one is still refused by name.
    assert set(fs._DISPATCH_KINDS) == set(fs.SLOT_DISPATCH_PATHS) and not fs.FITQ2_SLOTS_FASTER_CELLS
    assert fs.fitq2_slots_dispatch("sm_120", _markers("fq2"), 2048, 512, 1024, path="a16_prefill") == "flat"
    kinds = {p: k for p, k in fs._DISPATCH_KINDS.items() if p != "a16_prefill"}
    monkeypatch.setattr(fs, "_DISPATCH_KINDS", kinds)
    with pytest.raises(ValueError, match="no slot kernel in this tree"):
        fs.fitq2_slots_dispatch("sm_120", _markers("fq2"), 2048, 512, 16, path="a16_prefill")


def test_bench_backend_serves_a16_decode():
    be = fs.bench_backend()
    assert be.refuse("a16d", _markers("fq1", "fq1p5", "fq2p5")) is None
    assert be.refuse("a16d", _markers("fq4", "fq5")) is None
    assert be.refuse("a8d", _markers("fq4", "fq5")) is None
    assert be.refuse("a8p", _markers("fq4", "fq5")) is None
    assert be.refuse("a16p", _markers("fq4", "fq5")) is None
    assert "unknown path a32p" in be.refuse("a32p", _markers("fq2",))
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return "launch"

    real = fs.compile_fitq2_slots
    try:
        fs.compile_fitq2_slots = fake
        assert be.compile({"size_m": 1}, _markers("fq2",)) == "launch"
        assert seen["activations"] == "a16" and seen["a8_decode"] is False
        seen.clear()
        be.compile({"size_m": 1, "activations": "a8", "a8_decode": True}, _markers("fq2",))
        assert seen["activations"] == "a8" and seen["a8_decode"] is True
    finally:
        fs.compile_fitq2_slots = real


@pytest.mark.parametrize(("change", "match"), [
    (dict(live_rows=True), "exact rows"),
    (dict(moe_block_size=16), "moe_block_size=8"),
    (dict(direct_topk_routes=True), "direct_topk_routes"),
    (dict(compact_weights=True), "compact_weights"),
    (dict(decode_schedule="evict_first"), "decode_schedule"),
    (dict(trellis_codebook="mcg"), "mcg width key 2020"),
    (dict(trellis_codebook="mul1", tier_bits=(25,), tile_order="n64_major"), "input_major"),
    (dict(tier_bits=(2020, 2)), "stored-width alias"),
])
def test_a16_planner_refusals_before_any_device_work(change, match):
    kw = dict(size_m=16, hidden_size=2048, intermediate_size=512, top_k=8, route_num_experts=16, max_m_blocks=32,
              sms=188, max_shared_mem=101376, force_tile_config=(64, 256, 64, 256), tier_bits=(2020,),
              trellis_codebook="fitq", activations="a16", a8_decode=False)
    kw.update(change)
    with pytest.raises((ValueError, TypeError), match=match):
        fs.compile_fitq2_slots(**kw)


def test_a16_menu_mask_and_markers():
    assert fs.fitq2_code_menu_mask_a16(_markers("fq0p5", "fq5", "fq6")) == (
        1 << fs.FITQ2_CODE_LADDER.index("fq0p5")) | (1 << fs.FITQ2_CODE_LADDER.index("fq5")) | (
        1 << fs.FITQ2_CODE_LADDER.index("fq6"))
    for kind, marker in M.items():
        assert fs.a16s_marker_kind(marker) == kind
        assert fs.a16s_canonical_kind(marker, "t") == kind
