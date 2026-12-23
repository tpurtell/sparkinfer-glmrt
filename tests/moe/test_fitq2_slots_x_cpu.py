"""FITQ 2.0 slot class X (= H + fq5p5) on the CPU: registration, menus, planning, refusals and program identity.

fq5p5 has no flat, paired or INT8 decode program: those paths refuse it by name, and the default dispatch sends a layer
holding it (alone too) to the slot kernels."""
from __future__ import annotations

import ast
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from b12x.gemm.trellis_linear import _fitq, _fitq2
from b12x.moe._shared import trellis_codebooks as tc
from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_a8_decode as a8s
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_a16_decode as a16g
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_c6_decode as c6s
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8 as ws8
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8_host as ws8_host
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a16 as ws16
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a16_host as ws16_host
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
from b12x.moe._shared.kernels.w4a16.fitq2_routed_a8_decode import a8r_kind, a8r_tier_kinds
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import fitq_ws_a8_fused_eligibility
from tests._reference import fitq2_trellis as ref

ROOT = Path(__file__).resolve().parents[2]
M = dict(fs.A16_MARKER_OF)
FQ5P5 = 10355
# (classes, class order, menu of a class, smallest class of the codes) of each path that has class X.
PATHS = {
    "a16_decode": (a16g.A16G_CLASSES, a16g.A16G_CLASS_ORDER, a16g.a16g_class_menu, a16g.a16g_class_for),
    "a16_prefill": (ws16.WS16S_CLASSES, ws16.WS16S_CLASS_ORDER, ws16.ws16s_class_menu, ws16.ws16s_class_for),
    "a8_prefill": (ws8.WS8S_CLASSES, ws8.WS8S_CLASS_ORDER, ws8.ws8s_class_menu, ws8.ws8s_class_for),
}


def test_fq5p5_has_one_marker_and_the_reference_decoders_constants():
    code = ref.CODES["fq5p5"]
    layout = tc.FITQ_A16_LAYOUTS[FQ5P5]
    assert M["fq5p5"] == FQ5P5 == ref.DENSE_BITS["fitq_q3k5p5"] == _fitq.FITQ_BITS["fitq_q3k5p5"]
    assert (layout.code, layout.step, layout.window, layout.fine) == ("fitq_q3k5p5", code.ks, code.window, code.f_bits)
    assert (layout.scale, layout.delta, layout.centre2) == (code.sc, code.delta, code.centre2) == (3, 4, 195)
    assert layout.words == tc.trellis_tile_u32(FQ5P5) == code.words == 44
    assert _fitq.FITQ_A16_CODES["fitq_q3k5p5"] is layout and _fitq.fitq_tile_bytes("fitq_q3k5p5") == 176
    assert struct.pack("<f", mt.fitq_q_default_unit("fitq_q3k5p5")) == struct.pack("<I", code.unit_bits)
    # The dense kernels apply the same unit, halved.
    assert struct.pack("<f", mt.fitq_q_default_unit("fitq_q3k5p5") / 2) == struct.pack(
        "<I", _fitq.FITQ_PLANAR_UNIT_BITS["fitq_q3k5p5"])
    assert _fitq2.FITQ2_CODES["fq5p5"].centre2 == code.centre2


@pytest.mark.parametrize("path", PATHS)
def test_class_x_is_h_plus_fq5p5_and_only_fq5p5_layers_need_it(path):
    classes, order, menu, class_for = PATHS[path]
    assert order == ("L", "M", "H", "X")
    assert set(classes["X"]) == set(classes["H"]) | {"fq5p5"} and len(menu("X")) == 15 and len(menu("H")) == 14
    assert not any(FQ5P5 in menu(c) for c in "LMH")
    assert [k for k in classes["X"] if k != "fq5p5"] == list(classes["H"])
    for kind, marker in M.items():
        assert (class_for([marker]) == "X") == (kind == "fq5p5")
        assert class_for([marker, FQ5P5]) == "X"
    assert class_for([m for k, m in M.items() if k != "fq5p5"]) == "H"


def test_class_tables_are_slices_and_sums_of_the_names_the_exporter_knows():
    """The CuteAFD exporter evaluates the tables from the source text, with these names and no builtins."""
    names = {"A8R_CODES": tuple(a8s.A8R_CODES),
             "A16G_CODES": a16g.A16G_CODES, "_LOW_KINDS": c6s._LOW_KINDS}
    for module, table in ((a16g, "A16G_CLASSES"), (ws16, "WS16S_CLASSES"), (ws8, "WS8S_CLASSES"),
                          (a8s, "A8S_CLASSES"), (c6s, "C6S_CLASSES")):
        value = next(node.value for node in ast.parse(Path(module.__file__).read_text(encoding="utf-8")).body
                     if isinstance(node, (ast.Assign, ast.AnnAssign))
                     and getattr(getattr(node, "target", None) or node.targets[0], "id", None) == table)
        read = eval(compile(ast.Expression(value), module.__file__, "eval"), {"__builtins__": {}}, names)
        assert read == getattr(module, table), table


def test_a16_planner_sends_every_layer_with_fq5p5_to_the_generic_class_x():
    for kinds in (("fq5p5",), ("fq0p5", "fq5p5"), ("fq2", "fq5p5", "fq6"), ("fq0p5", "fq5", "fq5p5", "fq6")):
        for c6_ok in (True, False):
            assert fs.a16s_plan([M[k] for k in kinds], c6_ok=c6_ok) == ("generic", "X")
    assert c6s.c6s_class_for_kinds(("fq5p5",)) is None
    with pytest.raises(ValueError, match="no c6 A16 decode class"):
        fs.a16s_plan([FQ5P5], slot_kernel="c6")
    with pytest.raises(ValueError, match="not all in generic class H"):
        fs.a16s_plan([FQ5P5], slot_class="H", slot_kernel="generic")


def test_a16_planner_respects_the_requested_class_when_it_picks_the_kernel():
    """Codes and class together: C6 takes the layer only when it has the class, and no class still means C6."""
    for kinds in (("fq2",), ("fq0p5", "fq4"), ("fq1p25", "fq2", "fq3", "fq6")):
        markers, smallest = [M[k] for k in kinds], c6s.c6s_class_for_kinds(kinds)
        assert fs.a16s_plan(markers, slot_class="X") == ("generic", "X")
        assert fs.a16s_plan(markers) == ("c6", smallest)
        for name in c6s.C6S_CLASS_ORDER[c6s.C6S_CLASS_ORDER.index(smallest):]:
            assert fs.a16s_plan(markers, slot_class=name) == ("c6", name)
        assert fs.a16s_plan(markers, slot_class="H", c6_ok=False) == ("generic", "H")
        with pytest.raises(ValueError, match="c6 A16 decode slots: unknown class 'X'"):
            fs.a16s_plan(markers, slot_class="X", slot_kernel="c6")
    assert fs.a16s_plan([M["fq2"], M["fq5"]], slot_class="H") == ("generic", "H")
    assert fs.a16s_plan(None, slot_class="X") == ("generic", "X")
    assert fs.a16s_plan(None, slot_class="H") == ("c6", "H")
    with pytest.raises(ValueError, match="not all in c6 class L"):
        fs.a16s_plan([M["fq3"]], slot_class="L")


def test_the_int8_planners_take_a_smaller_layer_on_a_requested_class():
    assert ws8_host.ws8s_plan([M["fq2"]], slot_class="X") == "X"
    assert ws8_host.ws8s_plan([M["fq2"]], slot_class="H") == "H"
    assert ws8_host.ws8s_plan([M["fq2"]]) == "L"
    with pytest.raises(ValueError, match="fq5p5"):      # the INT8 decode has no class X, whatever the codes
        fs.compile_fitq2_slots(
            size_m=16, hidden_size=1536, intermediate_size=768, top_k=8, route_num_experts=16, max_m_blocks=32,
            sms=188, max_shared_mem=101376, force_tile_config=(64, 256, 64, 256), trellis_codebook="fitq",
            tier_bits=(M["fq2"],), slot_class="X")


def test_a_layer_with_fq5p5_does_not_bind_to_a_class_h_program():
    counts, rows = ((2, 2, 2),), [[0, 1]] * 3
    kw = dict(gated=True, descriptor_bits=9, experts=2)
    checks = {
        "a16_decode": lambda menu: fs.validate_slot_layer([FQ5P5], counts, rows, menu=menu, path="a16_decode", **kw),
        "a16_prefill": lambda menu: ws16_host.validate_ws_a16_slot_layer([FQ5P5], counts, rows, menu=menu, **kw),
        "a8_prefill": lambda menu: ws8_host.validate_ws8s_layer([FQ5P5], counts, rows, menu=menu, **kw),
    }
    for path, check in checks.items():
        check(PATHS[path][2]("X"))
        with pytest.raises(ValueError, match="menu"):
            check(PATHS[path][2]("H"))


# --------------------------------------------------------------------------------- refusals of the old programs
_FLAT_OR_PAIRED = dict(size_m=16, hidden_size=1536, intermediate_size=768, tier0_num_experts=16, tier1_num_experts=16,
                       top_k=8, route_num_experts=16, max_m_blocks=32, sms=188, max_shared_mem=101376,
                       force_tile_config=(64, 256, 64, 256), trellis_codebook="fitq", moe_block_size=8)
_FORMS = {
    "a16_decode": {},
    "a16_prefill": dict(warp_specialized=True, moe_block_size=64),
    "a8_prefill": dict(warp_specialized=True, moe_block_size=64, activations="a8", a8_schedule="fused",
                       broadcast_suh=True),
    "a8_decode": dict(activations="a8", a8_decode=True),
}


@pytest.mark.parametrize("bits", [(FQ5P5, FQ5P5), (1035, FQ5P5), (FQ5P5, 1035), (20050, FQ5P5), (FQ5P5, 1046)],
                         ids=lambda b: f"{b[0]}+{b[1]}")
@pytest.mark.parametrize("path", _FORMS)
def test_flat_and_paired_programs_refuse_fq5p5_by_name(path, bits, monkeypatch):
    monkeypatch.setattr(mt, "b12x_compile", lambda *a, **k: pytest.fail("compiled"))
    # The INT8 decode names the first code it refuses, and it refuses fq5 too.
    named = "fq5 " if path == "a8_decode" and bits[0] == 1035 else "fq5p5"
    with pytest.raises(ValueError, match=named):
        mt.compile_mixed_trellis(**{**_FLAT_OR_PAIRED, **_FORMS[path]}, tier0_bits=bits[0], tier1_bits=bits[1])


def test_three_tier_programs_and_the_int8_prefill_eligibility_refuse_fq5p5_by_name():
    with pytest.raises(ValueError, match="fq5p5"):
        mt._normalize_mixed_trellis_format("fitq", (2020, 2030, FQ5P5))
    form = dict(trellis_codebook="fitq", activations="a8", warp_specialized=True, capability=(12, 1), native_pair=True)
    assert fitq_ws_a8_fused_eligibility(**form, tier0_bits=4, tier1_bits=1035)[0]
    for bits in ((FQ5P5, FQ5P5), (1035, FQ5P5)):
        supported, why = fitq_ws_a8_fused_eligibility(**form, tier0_bits=bits[0], tier1_bits=bits[1])
        assert not supported and "fq5p5" in why


@pytest.mark.parametrize("path", ["a16_decode", "a16_prefill", "a8_prefill"])
def test_dispatch_runs_fq5p5_on_the_slot_kernels_only(path):
    def go(*kinds, **kw):
        return fs.fitq2_slots_dispatch("sm_121", [M[k] for k in kinds], 1536, 384, 1024, path=path, **kw)

    assert go("fq5p5") == go("fq5", "fq5p5") == go("fq0p5", "fq5p5", "fq6") == "general"
    assert go("fq5p5", force="general") == "general"
    assert go("fq5") == "flat" and go("fq4", "fq5") == "paired"
    for kinds, program in ((("fq5p5",), "flat"), (("fq5", "fq5p5"), "paired")):
        with pytest.raises(ValueError, match="fq5p5"):
            go(*kinds, force=program)


# ------------------------------------------------------------------------------------------- no INT8 decode
def test_int8_decode_refuses_fq5p5_and_class_x_by_name():
    for refuse in (lambda: a8r_kind("fq5p5"), lambda: a8r_kind("fitq_q3k5p5"), lambda: a8r_tier_kinds((FQ5P5, 4)),
                   lambda: a8s.a8s_class_for([2020, FQ5P5]), lambda: a8s.a8s_class_menu("X"),
                   lambda: fs.canonical_slot_marker(FQ5P5, "t"), lambda: fs.fitq2_code_menu_mask([FQ5P5]),
                   lambda: fs.fitq2_slots_dispatch("sm_120", [FQ5P5], 1536, 768, 16, path="a8_decode")):
        with pytest.raises(ValueError, match="fq5p5"):
            refuse()


@pytest.mark.parametrize("codes", [dict(slot_class="X"), dict(tier_bits=[FQ5P5]), dict(tier_bits=[2020, FQ5P5]),
                                   dict(tier_bits=[2020], slot_class="X")], ids=str)
def test_int8_decode_compile_refuses_class_x_by_name(codes, monkeypatch):
    monkeypatch.setattr(mt, "b12x_compile", lambda *a, **k: pytest.fail("compiled"))
    kw = {k: v for k, v in _FLAT_OR_PAIRED.items() if not k.endswith("num_experts")}
    with pytest.raises(ValueError, match="fq5p5"):
        fs.compile_fitq2_slots(**kw, route_num_experts=16, activations="a8", a8_decode=True, **codes)


# ---------------------------------------------------------------------------------- X and H never share a name
def test_menu_masks_of_x_and_h_differ_by_the_fq5p5_bit_alone():
    bit = 1 << fs.FITQ2_CODE_LADDER.index("fq5p5")
    masks = {"a16_decode": fs.fitq2_code_menu_mask_a16, "a16_prefill": ws16_host.fitq2_code_menu_mask_ws_a16}
    for path, (_, _, menu, _) in PATHS.items():
        mask = masks.get(path, fs.fitq2_code_menu_mask_a16)
        assert mask(menu("X")) == mask(menu("H")) | bit and not mask(menu("H")) & bit


_IDENTITY = r"""
import json, sys
sys.path.insert(0, "scripts")
import fitq2_slot_programs as fsp
from b12x._lib.aot_target import describe_target
arch = sys.argv[1]
target = describe_target(arch)
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
specs = []
mt.b12x_compile = lambda kernel, *a, compile_spec, **k: specs.append(compile_spec)
mt.compile_w4a16_topk_sum = lambda **k: None
out = []
for p in fsp.programs(arch):
    for cls in "LMHX":
        specs.clear()
        launch = fsp.compile_program(p, cls, target)
        assert launch.slot_class == cls and len(specs) == 1
        out.append(dict(program=fsp.name(dict(p, cls="")), cls=cls, hash=specs[0].hash_key, spec=specs[0].json_key,
                        menu=launch.code_menu, mask=launch.fitq_code_menu))
print("RESULT" + json.dumps(out))
"""


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_no_two_classes_share_a_program_fingerprint(arch):
    """The compile fingerprint, the spec it hashes, the code menu and the menu mask of every shape, for all four
    classes: no class can take another's cached program or menu."""
    proc = subprocess.run([sys.executable, "-c", _IDENTITY, arch], capture_output=True, text=True, timeout=900,
                          cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT)))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    records = json.loads(proc.stdout.split("RESULT", 1)[1])
    assert len(records) == 4 * {"sm_120a": 56, "sm_121a": 84}[arch]
    for field in ("hash", "spec"):
        assert len({r[field] for r in records}) == len(records), field
    by_program = {}
    for r in records:
        by_program.setdefault(r["program"], []).append(r)
    for program, rows in by_program.items():
        assert len({tuple(r["menu"]) for r in rows}) == len({r["mask"] for r in rows}) == 4, program
        assert [r["cls"] for r in rows if FQ5P5 in r["menu"]] == ["X"], program
