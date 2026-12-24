"""FITQ 2.0 slot class X on the CPU: registration, menus, planning, refusals and program identity.

X is H + fq5p5, and on the INT8 decode H + fq5 + fq5p5: that path's class H has no fq5, so that its programs stay what
they were (#1193). fq5p5 has no flat or paired program, fq5 none on the INT8 decode: those paths refuse the codes by
name, and the default dispatch sends a layer holding one (alone too) to the slot kernels."""
from __future__ import annotations

import ast
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from b12x.gemm.trellis_linear import _fitq, _fitq2
from b12x.moe._shared import trellis_codebooks as tc
from b12x.moe._shared.kernels.w4a16 import fitq2_routed_a8_decode as a8r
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
# (classes, class order, menu of a class, smallest class of the codes) of each path.
PATHS = {
    "a16_decode": (a16g.A16G_CLASSES, a16g.A16G_CLASS_ORDER, a16g.a16g_class_menu, a16g.a16g_class_for),
    "a16_prefill": (ws16.WS16S_CLASSES, ws16.WS16S_CLASS_ORDER, ws16.ws16s_class_menu, ws16.ws16s_class_for),
    "a8_prefill": (ws8.WS8S_CLASSES, ws8.WS8S_CLASS_ORDER, ws8.ws8s_class_menu, ws8.ws8s_class_for),
    "a8_decode": (a8s.A8S_CLASSES, a8s.A8S_CLASS_ORDER, a8s.a8s_class_menu, a8s.a8s_class_for),
}
# What class X has and class H has not, by path.
ONLY_X = {path: ("fq5", "fq5p5") if path == "a8_decode" else ("fq5p5",) for path in PATHS}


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
def test_class_x_is_h_plus_its_own_codes_and_only_their_layers_need_it(path):
    classes, order, menu, class_for = PATHS[path]
    own = ONLY_X[path]
    assert order == ("L", "M", "H", "X")
    assert set(classes["X"]) == set(classes["H"]) | set(own) and len(menu("X")) == 15 == len(menu("H")) + len(own)
    assert not any(FQ5P5 in menu(c) for c in "LMH")
    assert [k for k in classes["X"] if k not in own] == list(classes["H"])
    for kind, marker in M.items():
        assert (class_for([marker]) == "X") == (kind in own)
        assert class_for([marker, FQ5P5]) == "X"
    assert class_for([m for k, m in M.items() if k not in own]) == "H"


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


def test_a_layer_with_fq5p5_does_not_bind_to_a_class_h_program():
    counts, rows = ((2, 2, 2),), [[0, 1]] * 3
    kw = dict(gated=True, descriptor_bits=9, experts=2)
    checks = {
        "a16_decode": lambda menu: fs.validate_slot_layer([FQ5P5], counts, rows, menu=menu, path="a16_decode", **kw),
        "a8_decode": lambda menu: fs.validate_slot_layer([FQ5P5], counts, rows, menu=menu, path="a8_decode", **kw),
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


@pytest.mark.parametrize("path", PATHS)
def test_dispatch_runs_fq5p5_on_the_slot_kernels_only(path):
    def go(*kinds, **kw):
        return fs.fitq2_slots_dispatch("sm_121", [M[k] for k in kinds], 1536, 384, 1024, path=path, **kw)

    assert go("fq5p5") == go("fq5", "fq5p5") == go("fq0p5", "fq5p5", "fq6") == "general"
    assert go("fq5p5", force="general") == "general"
    old = ("general", "general") if path == "a8_decode" else ("flat", "paired")
    assert (go("fq5"), go("fq4", "fq5")) == old and go("fq4") == "flat"
    for kinds, program in ((("fq5p5",), "flat"), (("fq4", "fq5p5"), "paired")):
        with pytest.raises(ValueError, match="fq5p5"):
            go(*kinds, force=program)


# ------------------------------------------------------------------------------------------- INT8 decode
def test_the_paired_int8_decode_refuses_the_half_unit_codes_by_name():
    for refuse in (lambda: a8r_kind("fq5p5"), lambda: a8r_kind("fitq_q3k5p5"), lambda: a8r_tier_kinds((FQ5P5, 4))):
        with pytest.raises(ValueError, match="fq5p5"):
            refuse()
    with pytest.raises(ValueError, match="fq5 "):
        a8r_tier_kinds((4, 1035))
    assert a8r_tier_kinds((1035, FQ5P5), half_unit=True) == ("fq5", "fq5p5") == a8s.A8S_ROW_SUM_CODES


_A8_PLANS = r"""
import sys
sys.path.insert(0, "scripts")
from b12x._lib.aot_target import describe_target
target = describe_target(sys.argv[1])
from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_a8_decode as a8s
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
seen = []
mt.b12x_compile = lambda kernel, *a, **k: seen.append(kernel)
mt.compile_w4a16_topk_sum = lambda **k: None
kw = dict(size_m=16, hidden_size=1536, intermediate_size=768, top_k=8, route_num_experts=16, max_m_blocks=32, sms=48,
          max_shared_mem=target.shared_memory_per_block_optin, force_tile_config=(64, 256, 64, 256),
          trellis_codebook="fitq", activations="a8", a8_decode=True)
for codes, want in ((dict(tier_bits=[1035]), "X"), (dict(tier_bits=[2020, 10355]), "X"),
                    (dict(tier_bits=[2020], slot_class="X"), "X"), (dict(tier_bits=[2020, 1046]), "H"),
                    (dict(slot_class="L"), "L")):
    fs._CACHE.clear()
    launch = fs.compile_fitq2_slots(**kw, **codes)
    kernel = seen.pop()
    assert launch.slot_class == want == kernel.slot_class and kernel._factored_asc == (want == "X"), codes
    size = 8 if want == "X" else 4        # bytes per route and K128 block, FC1's gate and up tables back to back
    assert kernel.layout["asc_up"] - kernel.layout["asc_gate"] == 16 * 8 * (1536 // 128) * size, codes
try:
    fs.compile_fitq2_slots(**kw, tier_bits=[1035], slot_class="H")
except ValueError as e:
    assert "not all in class H" in str(e), e
else:
    raise AssertionError("class H took fq5")
print("plans ok")
"""


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_the_int8_decode_plans_class_x_and_leaves_class_h_without_row_sums(arch):
    """fq5 and fq5p5 layers reach the compiler as class X; only X stores row sums beside the block scales."""
    assert [a8s.a8s_row_sums(c) for c in "LMHX"] == [False, False, False, True]
    proc = subprocess.run([sys.executable, "-c", _A8_PLANS, arch], capture_output=True, text=True, timeout=600,
                          cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT)))
    assert proc.returncode == 0 and "plans ok" in proc.stdout, proc.stdout[-2000:] + proc.stderr[-4000:]


@pytest.mark.parametrize("kind", ["fq5", "fq5p5"])
def test_raw_codes_with_the_row_sum_are_the_reference_fragments_and_stay_in_range(kind):
    """``2 * dot(a, q) - centre2 * sum(a)`` is the reference's ``dot(a, 2q - centre2)`` for the largest block sums and
    random ones, inside the ``2^22`` of the kernel's FP32 conversion, and no INT32 step on the way overflows. -128 is in
    range as well, though the quantiser never gives it (next test)."""
    code = ref.CODES[kind]
    q_max = code.centre2                       # the codes are symmetric around the centre: 0 .. 2 * centre
    codes = ref.decode_codes(np.random.default_rng(5).bytes(4 * code.words * 256), kind)
    assert 0 <= int(codes.min()) and int(codes.max()) <= q_max <= 255
    rng = np.random.default_rng(1193)
    blocks = [(np.full(128, a), np.full(128, q)) for a in (-128, -127, 127) for q in (0, q_max)]
    blocks += [(np.where(rng.random(128) < 0.5, 127, -128), rng.integers(0, 2, 128) * q_max) for _ in range(50)]
    blocks += [(rng.integers(-128, 128, 128), rng.integers(0, q_max + 1, 128)) for _ in range(50)]
    largest = {}
    for a, q in blocks:
        dot, total = int(a @ q), int(a.sum())
        got = 2 * dot - code.centre2 * total
        assert got == int(a @ (2 * q - code.centre2))
        assert max(abs(2 * dot), abs(code.centre2 * total)) + 0x4B400000 < 2 ** 31
        kernel = np.uint32((0x4B400000 + got) & 0xFFFFFFFF).view(np.float32) - np.float32(12582912.0)
        assert float(kernel) == got            # the magic-number conversion is exact
        largest[bool((a == -128).any())] = max(largest.get(bool((a == -128).any()), 0), abs(got))
    assert largest == {False: 128 * 127 * code.centre2, True: 128 * 128 * code.centre2} and largest[True] < 2 ** 22


def test_the_quantiser_never_gives_minus_128():
    """Every FP16 magnitude as a block's largest, and the smaller ones nearest to it: ``rne(fl(x * fl(127 / amax)))`` is
    at most 127 in magnitude. The activations are FP16 (contract of ``fitq2_routed_a8_decode``)."""
    amax = np.arange(0x7C00, dtype=np.uint16).view(np.float16).astype(np.float32)
    amax = np.maximum(amax, np.float32(1e-8))
    inv = np.float32(127.0) / amax
    assert np.isfinite(inv).all() and np.rint(amax * inv).max() == 127 and np.rint(-amax * inv).min() == -127
    assert float((amax.astype(np.float64) * inv).max()) < 127 * (1 + 2.0 ** -23)


# ---------------------------------------------------------------------------------- X and H never share a name
def test_menu_masks_of_x_and_h_differ_by_the_bits_of_their_codes_alone():
    masks = {"a16_decode": fs.fitq2_code_menu_mask_a16, "a16_prefill": ws16_host.fitq2_code_menu_mask_ws_a16}
    for path, (_, _, menu, _) in PATHS.items():
        bit = sum(1 << fs.FITQ2_CODE_LADDER.index(kind) for kind in ONLY_X[path])
        mask = masks.get(path, fs.fitq2_code_menu_mask_a16)
        assert mask(menu("X")) == mask(menu("H")) | bit and not mask(menu("H")) & bit


@pytest.mark.parametrize("hidden,width", [(1536, 1536), (1536, 768), (1536, 384), (4096, 2048), (4096, 1024),
                                          (4096, 512), (4096, 256), (6144, 2048), (6144, 1024)])
@pytest.mark.parametrize("slot_class", "LMHX")
def test_the_int8_decodes_block_entries_fit_the_reserved_buffers(slot_class, hidden, width):
    """Class X keeps 8 B per block of 128 activations (scale, row sum), the others 4 B, all inside the buffers the
    16-bit decode reserves; what is live at the same time shares no byte."""
    entry = 8 if a8s.a8s_row_sums(slot_class) else 4
    assert entry == (8 if slot_class == "X" else 4)
    for routes in (1, 16, 128, 1024):
        layout = a8r.a8r_scratch_layout(routes, hidden, width, asc_bytes=entry)
        sizes = a8r.a8r_buffer_bytes(routes, hidden, width)
        for name, k in (("asc_gate", hidden), ("asc_up", hidden), ("asc_act", width)):
            assert layout[name][2] == routes * (k // 128) * entry
        for live in (("aq_gate", "aq_up", "asc_gate", "asc_up", "fc1"), ("fc1", "aq_act", "asc_act"),
                     ("aq_act", "asc_act", "fc2")):
            spans = sorted(layout[name] for name in live)
            assert all(start + size <= sizes[buffer] for buffer, start, size in spans)
            assert all(a[0] != b[0] or a[1] + a[2] <= b[1] for a, b in zip(spans, spans[1:])), (live, spans)


_REFUSED = r"""
import sys
sys.path.insert(0, "scripts")
import fitq2_slot_programs as fsp
from b12x._lib.aot_target import describe_target
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
class Compiled(Exception): pass
def compiled(*a, **k): raise Compiled
mt.b12x_compile = compiled
arch, hidden, width, path, slot_class = sys.argv[1:]
p = dict(family="any", arch=arch, hidden=int(hidden), width=int(width), experts=256, top_k=8, swiglu_limit=None,
         path=path, cap=16, cls=slot_class)
try:
    fsp.compile_program(p, slot_class, describe_target(arch))
except Compiled:
    print("RESULT compiled")
except ValueError as e:
    print("RESULT", e)
print("LISTED", not fsp.refused(p))
"""


# Written out here, not read from the kernel's table: the one refused shape, GLM-5.4's experts on two RTX cards.
SPILLING = {("sm_120a", "6144x1024")}


def test_the_table_of_spilling_shapes_and_the_programs_it_takes_off_the_list():
    assert a8s.A8S_X_SPILLS == {(False, 6144, 1024)}
    listed = subprocess.run([sys.executable, "-c", _LISTED], capture_output=True, text=True, timeout=300, cwd=ROOT,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT)))
    assert listed.returncode == 0, listed.stderr[-3000:]
    assert set(listed.stdout.split("LEFT OUT", 1)[1].split("\n")) - {""} == {
        f"sm_120a glm 6144x1024 {path} cap={cap} class X" for path in ("a8_decode", "a8_decode_live")
        for cap in (1, 16, 64)}


_LISTED = r"""
import sys
sys.path.insert(0, "scripts")
import fitq2_slot_programs as fsp
print("LEFT OUT")
for arch in fsp.SMS:
    for other, every in ((False, fsp.programs(arch)), (True, fsp.other_programs(arch))):
        listed = {fsp.name(p) for p in fsp.work(arch, "LMHX", other=other)}
        for name in sorted({fsp.name(dict(p, cls=c)) for p in every for c in "LMHX"} - listed):
            print(name)
"""


@pytest.mark.parametrize("arch,hidden,width,path,slot_class,refused", [
    ("sm_120a", 6144, 1024, "a8_decode", "X", True), ("sm_120a", 6144, 1024, "a8_decode_live", "X", True),
    ("sm_120a", 6144, 1024, "a8_decode", "H", False), ("sm_120a", 6144, 1024, "a8_decode_live", "H", False),
    ("sm_120a", 6144, 1024, "a16_decode", "X", False), ("sm_121a", 6144, 1024, "a8_decode", "X", False),
    ("sm_120a", 6144, 2048, "a8_decode", "X", False), ("sm_120a", 4096, 1024, "a8_decode_live", "X", False)])
def test_class_x_refuses_the_shapes_it_would_spill_at(arch, hidden, width, path, slot_class, refused):
    """By name, before anything is compiled; class H and the 16-bit decode keep the shape."""
    proc = subprocess.run([sys.executable, "-c", _REFUSED, arch, str(hidden), str(width), path, slot_class],
                          capture_output=True, text=True, timeout=300, cwd=ROOT,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT)))
    assert proc.returncode == 0, proc.stderr[-3000:]
    said = proc.stdout.split("RESULT ", 1)[1]
    assert f"LISTED {not refused}" in said
    if refused:
        assert "spill registers" in said and f"hidden size {hidden} and width {width}" in said, said
        assert "a16_decode" in said
    else:
        assert said.startswith("compiled"), said


def test_dispatch_refuses_what_the_compile_entry_refuses():
    def go(*kinds, arch="sm_120", shape=(6144, 1024), path="a8_decode", **kw):
        return fs.fitq2_slots_dispatch(arch, [M[k] for k in kinds], *shape, 16, path=path, **kw)

    for kinds in (("fq5",), ("fq4", "fq5p5"), ("fq3", "fq4", "fq5"), ("fq3", "fq4", "fq5", "fq5p5")):
        for kw in ({}, dict(force="general"), dict(slot_package=True)):
            with pytest.raises(ValueError, match="hidden size 6144 and width 1024.*a16_decode"):
                go(*kinds, **kw)
        assert go(*kinds, arch="sm_121") == go(*kinds, shape=(6144, 2048)) == "general"
    assert go("fq3", "fq5p5", path="a16_decode") == go("fq3", "fq4", "fq4p5") == "general"
    assert go("fq4", slot_package=True) == "general"
    assert (go("fq4"), go("fq3", "fq4")) == ("flat", "paired")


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
for p in fsp.programs(arch) + [p for p in fsp.other_programs(arch) if p["path"] == "a8_decode"]:
    for cls in "LMHX":
        if fsp.refused(dict(p, cls=cls)):
            continue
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
    assert len(records) >= 4 * {"sm_120a": 56 + 12, "sm_121a": 84 + 18}[arch]
    for field in ("hash", "spec"):
        assert len({r[field] for r in records}) == len(records), field
    by_program = {}
    for r in records:
        by_program.setdefault(r["program"], []).append(r)
    for program, rows in by_program.items():
        _, _, shape, path, *_ = program.split()
        classes = "LMH" if path.startswith("a8_decode") and (arch, shape) in SPILLING else "LMHX"
        assert "".join(r["cls"] for r in rows) == classes, program
        assert len({tuple(r["menu"]) for r in rows}) == len({r["mask"] for r in rows}) == len(classes), program
        assert "".join(r["cls"] for r in rows if FQ5P5 in r["menu"]) == classes[3:], program
