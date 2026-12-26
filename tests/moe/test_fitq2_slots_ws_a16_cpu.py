"""#1053 ticket (e): host side of the WS A16 prefill slot class (CPU only): menus, classes, bind validation, dispatch
and the compile_fitq2_slots delegation."""
from __future__ import annotations

import types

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
    fitq2_slots.validate_slot_layer(
        codes, counts if counts is not None else _counts(k, fc1, fc2, gated),
        rows if rows is not None else _desc(k, fc1, fc2, gated), menu=ws16s_class_menu(menu_class), gated=gated,
        descriptor_bits=9, experts=len(fc1), path="a16_prefill")


def test_ws16s_menus_nested_and_classes():
    assert WS16S_CLASSES["L"] == WS16S_CLASSES["M"][:8] and WS16S_CLASSES["M"] == WS16S_CLASSES["H"][:11]
    assert len(WS16S_CLASSES["H"]) == 14 and "fq5" in WS16S_CLASSES["H"] and "fq5p5" not in WS16S_CLASSES["H"]
    assert set(WS16S_CLASSES["X"]) == set(WS16S_CLASSES["H"]) | {"fq5p5"}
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


def test_ws16s_dispatch_keeps_the_old_programs_and_takes_fq5(monkeypatch):
    """The shared policy on this path: old programs for one and two codes, the slot kernel for three or four; fq5 is an
    A16 prefill code (the INT8 decode refuses it)."""
    def go(codes, arch="sm_120", geom=(2048, 512), cap=2048, **kw):
        return fitq2_slots.fitq2_slots_dispatch(arch, [M[c] for c in codes], *geom, cap, path="a16_prefill", **kw)

    for arch in ("sm_120", "sm_121"):
        assert go(["fq5"], arch) == "flat" and go(["fq4", "fq5"], arch) == "paired"
        assert go(["fq1p25", "fq2", "fq5"], arch) == go(["fq0p5", "fq1p25", "fq2", "fq3"], arch) == "general"
    assert go(["fq5"], slot_package=True) == "general" and go(["fq4", "fq5"], force="general") == "general"
    monkeypatch.setitem(fitq2_slots.FITQ2_SLOTS_FASTER_CELLS,
                        ("a16_prefill", "sm_120", ("fq2", "fq3"), (2048, 512), 2048), "test")
    assert go(["fq3", "fq2"]) == "general" and go(["fq3", "fq2"], cap=4096) == "paired"
    assert fitq2_slots.fitq2_slots_dispatch("sm_120", [M["fq2"], M["fq3"]], 2048, 512, 2048) == "paired"   # a8_decode
    with pytest.raises(ValueError, match="alias"):
        fitq2_slots.fitq2_slots_dispatch("sm_120", [2], 2048, 512, 1024, path="a16_prefill")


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



def test_ws16s_shared_entry_refuses_only_combinations_without_a_kernel():
    common = dict(size_m=1024, hidden_size=2048, intermediate_size=512, top_k=8, route_num_experts=256,
                  max_m_blocks=160, sms=188, max_shared_mem=101376, force_tile_config=(64, 256, 64, 256),
                  tier_bits=[2020])
    for kw in (dict(activations="a16", a8_decode=True, warp_specialized=True), dict(activations="a8", a8_decode=False)):
        with pytest.raises(ValueError, match="routed INT8 decode.*A16 decode.*WS prefill.*got activations="):
            fitq2_slots.compile_fitq2_slots(**common, **kw)


def test_ws16s_shared_bench_backend_serves_a16p():
    """``--general auto`` runs the WS A16 prefill through its host's backend, chosen by the launch's path."""
    be, launch = fitq2_slots.bench_backend(), types.SimpleNamespace(path="a16_prefill")
    assert be.refuse("a16p", [M["fq4"], M["fq5"]]) is None and "codes" in be.refuse("a16p", [])
    calls = []

    class Host:
        def __getattr__(self, name):
            return lambda *a, **k: calls.append(name) or name

    be._ws_a16 = Host
    assert be.bind(launch, None) == "bind" and be.buffers(launch, None, 1) == "buffers"
    assert be.run(None, None, None, types.SimpleNamespace(launch=launch), None) == "run"
    assert be.route(launch, 1024) == "route" and calls == ["bind", "buffers", "run", "route"]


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


_FIT_CHILD = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(sys.argv[1], "benchmarks"))
from b12x._lib.aot_target import describe_target
target = describe_target(sys.argv[2])
import bench_fitq2_general as bench
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a16_host as host
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16 import FitqWsA16Slots


class Built(Exception):
    pass


def capture(kernel, *a, **k):
    if isinstance(kernel, FitqWsA16Slots):
        raise Built(kernel)
    return None


mt.b12x_compile = capture
mt.compile_w4a16_topk_sum = lambda *a, **k: None
arch = "sm121" if target.compute_capability == (12, 1) else "sm120"
out = []
for model in (("q4", "glmf2") if arch == "sm121" else ("q4", "glmf")):
    for cap in (1024, 4096):
        for cls in ("L", "M", "H"):
            for order in ("input_major", "n64_major"):
                opt = dict(bench.planner_options(model, "a16p", cap, arch), tile_order=order, slot_class=cls)
                try:
                    host.compile_fitq2_slots_ws_a16(**opt)
                except Built as e:
                    k = e.args[0]
                    out.append(dict(model=model, cap=cap, cls=cls, order=order, smem=int(k.shared_words) * 4,
                                    blocks_per_sm=int(k.blocks_per_sm), max_smem=int(opt["max_shared_mem"])))
print(json.dumps(dict(optin=int(target.shared_memory_per_block_optin),
                      per_sm=int(target.shared_memory_per_multiprocessor),
                      reserve=int(target.reserved_shared_memory_per_block), rows=out)))
"""

# Static shared memory every class cubin carries (cuobjdump -res-usage SHARED:1024 on ws_fc1_kernel / ws_fc2_kernel,
# census1 on both arches); the driver's per-CTA reserve is the target's reserved_shared_memory_per_block. Ticket (d)'s C6 decode hung when its CTA budget left the
# static part out (fewer CTAs resident than its persistent grid assumed).
_STATIC_SMEM = 1024


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_ws16s_shared_memory_fits_the_claimed_ctas_per_sm(arch):
    """Every class binary's layout + static + reserve fits ``blocks_per_sm`` CTAs on one SM, and layout + static
    fits the per-block opt-in (the persistent grid is ``blocks_per_sm * sms``: every CTA must be resident)."""
    import json
    import os
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run([sys.executable, "-c", _FIT_CHILD, root, arch], capture_output=True, text=True,
                          timeout=900, env=dict(os.environ, PYTHONPATH=root, CUDA_VISIBLE_DEVICES=""))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len(got["rows"]) == 24 and got["reserve"] >= 1024
    for r in got["rows"]:
        label = f"{arch} {r}"
        assert r["blocks_per_sm"] >= 1, label
        assert r["smem"] + _STATIC_SMEM <= got["optin"], label
        assert r["blocks_per_sm"] * (r["smem"] + _STATIC_SMEM + got["reserve"]) <= got["per_sm"], label


_PREROTATE_CHILD = _FIT_CHILD[:_FIT_CHILD.index("arch = ")].replace(
    "if isinstance(kernel, FitqWsA16Slots):\n        raise Built(kernel)\n    return None", "raise Built(kernel)") + r"""
arch = "sm121" if target.compute_capability == (12, 1) else "sm120"


def built(compile_, **opt):
    try:
        compile_(**opt)
    except Built as e:
        return bool(e.args[0].ws_prerotate)


out = []
for model in ("q4", "glmf", "glmf2"):
    for cap in (1024, 2048, 4096):
        opt = bench.planner_options(model, "a16p", cap, arch)
        flat = {c: built(mt.compile_mixed_trellis, **dict(opt, tier0_bits=bench.MARKERS[c], tier1_bits=bench.MARKERS[c]))
                for c in ("fq0p5", "fq1p75", "fq2", "fq3", "fq3p5", "fq4", "fq5")}
        slot = {c: built(host.compile_fitq2_slots_ws_a16, **dict(opt, slot_class=c)) for c in "LMH"}
        out.append((model, cap, flat, slot))
print(json.dumps(out))
"""


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_ws16s_rotation_placement_is_the_flat_programs(arch):
    """Every class rotates FC1's input where the flat FITQ Q program of that shape does (the stock policy's measured
    flat-only rule, which the paired programs miss)."""
    import json
    import os
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run([sys.executable, "-c", _PREROTATE_CHILD, root, arch], capture_output=True, text=True,
                          timeout=900, env=dict(os.environ, PYTHONPATH=root, CUDA_VISIBLE_DEVICES=""))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    for model, cap, flat, slot in got:
        assert set(flat.values()) | set(slot.values()) in ({True}, {False}), (arch, model, cap, flat, slot)
    choice = {(model, cap): slot["L"] for model, cap, _, slot in got}
    if arch == "sm_120a":
        assert choice["q4", 1024] and not choice["q4", 2048] and not choice["q4", 4096]
        assert all(choice["glmf", cap] for cap in (1024, 2048, 4096))
    else:
        assert not any(choice.values())


def test_ws16s_no_device_function_overwrites_a_parameter():
    """#1053 (d)'s RTX hang: a copied stock body stored locals under the names of slot-kernel parameters, so later
    tasks of the CTA read garbage. Here every device function the class resolves to is checked, inherited stock bodies
    included: a kernel stores to none of its parameters, and a helper only to a cursor it returns (``step`` / ``blk``,
    ``j`` / ``nclaimed``; the caller assigns it back). One source serves every variant (classes, tile orders, rotation
    placement). The slot table on ``self`` is written once, at the start of each GEMM kernel."""
    import ast
    import inspect
    import sys
    from pathlib import Path

    from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a16 as mod

    cls, trees, found = mod.FitqWsA16Slots, {}, {}
    for owner in reversed(cls.__mro__):
        if not owner.__module__.startswith("b12x."):
            continue
        path = Path(inspect.getsourcefile(sys.modules[owner.__module__]))
        tree = trees.setdefault(path, ast.parse(path.read_text()))
        body = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == owner.__name__).body
        found.update({f.name: f for f in body if isinstance(f, ast.FunctionDef)})
    reached, todo = set(), ["__call__"]
    while todo:
        name = todo.pop()
        if name in found and name not in reached:
            reached.add(name)
            todo += [n.attr for n in ast.walk(found[name]) if isinstance(n, ast.Attribute)
                     and isinstance(n.value, ast.Name) and n.value.id == "self"]
    kernels, cursors = set(), {}
    for name in reached:
        fn = found[name]
        params = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
        stored = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} & params
        if any(isinstance(d, ast.Attribute) and d.attr == "kernel" for d in fn.decorator_list):
            kernels.add(name)
            assert not stored, (name, sorted(stored))
        returned = [{e.id for e in getattr(r.value, "elts", [r.value]) if isinstance(e, ast.Name)}
                    for r in ast.walk(fn) if isinstance(r, ast.Return)]
        assert all(stored <= r for r in returned) and (returned or not stored), (name, sorted(stored))
        if stored:
            cursors[name] = stored
    assert {"ws_fc1_kernel", "ws_fc2_kernel", "ws_act_slots_kernel"} <= kernels and len(reached) > 40
    assert cursors == {"_ws_code_dispatch": {"step", "blk"}, "_ws_kloop": {"step", "blk"},
                       "_ws_kloop_q_pipe": {"step", "blk"}, "_ws_next_claim": {"j", "nclaimed"}}
    writers = [name for name, fn in found.items() if any(
        isinstance(n, ast.Attribute) and n.attr == "_slot" and isinstance(n.ctx, ast.Store) for n in ast.walk(fn))]
    assert writers == ["_slot_bind"]
    for name in ("ws_fc1_kernel", "ws_fc2_kernel"):
        first = next(s for s in found[name].body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)))
        assert "_slot_bind" in ast.unparse(first), name
