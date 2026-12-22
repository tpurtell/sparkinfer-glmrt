"""#1053 ticket (c): host side of the WS INT8 prefill slot ABI (CPU only): class menus and planning, layer
validation, the shared default dispatch on this path, and the per-slot fused-reduce weight-scale bound against the
paired one."""
from __future__ import annotations

import struct

import pytest
import torch

from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8_host as host
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16_host import WS16S_MOE_BLOCK_SIZE
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8 import (
    WS8S_CLASSES,
    WS8S_MARKERS,
    ws8s_canonical_kind,
    ws8s_class_for,
    ws8s_class_menu,
)
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import FITQ_WS_A8_CODE_MAX_MAG, compute_fitq_w2_scale_bound

L, M, H = (WS8S_CLASSES[c] for c in "LMH")


def test_class_menus_nest_and_cover_every_code():
    assert set(L) < set(M) < set(H)
    assert (len(L), len(M), len(H)) == (8, 11, 14)
    assert {ws8s_canonical_kind(m, "t") for m in WS8S_MARKERS.values()} == set(H)
    for cls in "LMH":
        menu = ws8s_class_menu(cls)
        assert len(set(menu)) == len(menu) == len(WS8S_CLASSES[cls])


@pytest.mark.parametrize(("markers", "cls"), [((20125, 20175, 2020), "L"), ((20050, 20125, 2020, 2030), "M"),
                                              ((20175, 2030, 1046), "H"), ((4, 1035), "H"), ((10325,), "L"),
                                              ((10235, 10345), "H"), ((2030, 4), "M")])
def test_smallest_class(markers, cls):
    assert ws8s_class_for(markers) == cls
    assert host.ws8s_plan(markers) == cls


def test_plan_refusals():
    with pytest.raises(ValueError, match="1..4"):
        host.ws8s_plan((20050, 20075, 20100, 20125, 20150))
    with pytest.raises(ValueError, match="distinct"):
        host.ws8s_plan((2020, 2020))
    with pytest.raises(ValueError, match="not all in class"):
        host.ws8s_plan((2020, 1046), slot_class="L")
    with pytest.raises(ValueError):
        host.ws8s_plan((2020, 9999))
    assert host.ws8s_plan(None, slot_class="M") == "M"


def _rows(k, fc1, fc2, gated=True):
    out = []
    for name, slots in (("gate", fc1), ("up", fc1), ("down", fc2)):
        if name == "gate" and not gated:
            out.append([-1] * len(fc1))
            continue
        seen, row = [0] * k, []
        for s in slots:
            row.append((s << 9) | seen[s])
            seen[s] += 1
        out.append(row)
    return out


def test_validate_layer_accepts_fq5_and_refuses_off_menu_codes():
    fc1, fc2 = (0, 1, 0, 1), (1, 0, 0, 1)
    counts = ((2, 2, 2), (2, 2, 2))
    host.validate_ws8s_layer((4, 1035), counts, _rows(2, fc1, fc2), menu=host.ws8s_class_menu("H"), gated=True,
                             descriptor_bits=9, experts=4)
    with pytest.raises(ValueError, match="menu"):
        host.validate_ws8s_layer((4, 1035), counts, _rows(2, fc1, fc2), menu=host.ws8s_class_menu("M"), gated=True,
                                 descriptor_bits=9, experts=4)
    with pytest.raises(ValueError, match="duplicate"):
        host.validate_ws8s_layer((2020, 2020), counts, _rows(2, fc1, fc2), menu=host.ws8s_class_menu("L"),
                                 gated=True, descriptor_bits=9, experts=4)
    with pytest.raises(ValueError):
        host.validate_ws8s_layer((4, 1035), ((2, 2, 1), (2, 2, 2)), _rows(2, fc1, fc2),
                                 menu=host.ws8s_class_menu("H"), gated=True, descriptor_bits=9, experts=4)


def test_shared_dispatch_serves_the_prefill_path():
    """The shared policy on ``a8_prefill``: old programs for one and two codes, slots for 3-4; fq5 has a prefill body
    (and no routed INT8 decode body); stored-width aliases are refused."""
    from b12x.moe._shared.kernels.w4a16.fitq2_slots import fitq2_slots_dispatch

    def d(*markers, **kw):
        return fitq2_slots_dispatch((12, 1), markers, 2048, 512, 4096, path="a8_prefill", **kw)

    assert (d(1035), d(4, 1035), d(2020, 2030, 1035)) == ("flat", "paired", "general")
    assert d(4, 1035, force="general") == d(4, 1035, slot_package=True) == "general"
    with pytest.raises(ValueError, match="stored-width alias"):
        d(6)


def _bound_case(seed, E=8, Hd=256, k=2):
    g = torch.Generator().manual_seed(seed)
    fc2 = torch.randint(0, k, (E,), generator=g).tolist()
    for s in range(k):          # every slot holds a down expert
        fc2[s] = s
    seen = [0] * k
    row2 = []
    for s in fc2:
        row2.append((s << 9) | seen[s])
        seen[s] += 1
    desc = torch.tensor([0] * E + [0] * E + row2, dtype=torch.int32)
    srows = [torch.rand(seen[s] * Hd, generator=g) * 4 for s in range(k)]
    svh = (torch.randint(0, 2, (E * Hd,), generator=g) * 2 - 1).to(torch.float16)
    return fc2, desc, srows, svh


@pytest.mark.parametrize("markers", [(2020, 2030), (4, 1046), (2030, 4), (20050, 2020)])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_slot_bound_equals_paired_for_two_codes(markers, seed):
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _fitq_q_code_max_mag, fitq_q_default_unit
    from b12x.moe._shared.trellis_codebooks import FITQ_Q_WIDTHS

    def mag(m):
        code = FITQ_Q_WIDTHS.get(m)
        if code is None:
            return float(FITQ_WS_A8_CODE_MAX_MAG[m])
        unit = struct.unpack("<f", struct.pack("<f", fitq_q_default_unit(code)))[0]
        return _fitq_q_code_max_mag(code, unit)

    mags = [mag(m) for m in markers]
    E, Hd = 8, 256
    _, desc, srows, svh = _bound_case(seed, E, Hd)
    want = compute_fitq_w2_scale_bound(tier0_w2_srow=srows[0], tier1_w2_srow=srows[1], tier0_bits=markers[0],
                                       tier1_bits=markers[1], down_svh=svh, hidden_size=Hd, broadcast_svh=False,
                                       descriptor_map=desc, descriptor_bits=9, total_experts=E,
                                       code_max_mag=tuple(mags))
    got = host.compute_fitq_w2_scale_bound_slots(w2_srows=srows, code_max_mag=mags, down_svh=svh, hidden_size=Hd,
                                                 broadcast_svh=False, descriptor_map=desc, descriptor_bits=9,
                                                 total_experts=E)
    assert got == want


@pytest.mark.parametrize("k", [3, 4])
def test_slot_bound_independent_of_slot_order(k):
    E, Hd = 12, 256
    _, desc, srows, svh = _bound_case(7 + k, E, Hd, k)
    mags = [57.0, 120.0, 31.5, 9.25][:k]
    want = host.compute_fitq_w2_scale_bound_slots(w2_srows=srows, code_max_mag=mags, down_svh=svh, hidden_size=Hd,
                                                  broadcast_svh=False, descriptor_map=desc, descriptor_bits=9,
                                                  total_experts=E)
    perm = list(reversed(range(k)))
    inv = {old: new for new, old in enumerate(perm)}
    row2 = desc[2 * E:].tolist()
    prow2 = [(inv[v >> 9] << 9) | (v & 511) for v in row2]
    pdesc = torch.tensor(desc[: 2 * E].tolist() + prow2, dtype=torch.int32)
    got = host.compute_fitq_w2_scale_bound_slots(w2_srows=[srows[o] for o in perm], code_max_mag=[mags[o] for o in perm],
                                                 down_svh=svh, hidden_size=Hd, broadcast_svh=False,
                                                 descriptor_map=pdesc, descriptor_bits=9, total_experts=E)
    assert got == want


def test_slot_bound_fails_closed():
    E, Hd = 8, 256
    _, desc, srows, svh = _bound_case(5, E, Hd)
    srows[0][3] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        host.compute_fitq_w2_scale_bound_slots(w2_srows=srows, code_max_mag=[57.0, 57.0], down_svh=svh,
                                               hidden_size=Hd, broadcast_svh=False, descriptor_map=desc,
                                               descriptor_bits=9, total_experts=E)


def test_compile_refuses_unsupported_options():
    common = dict(size_m=64, hidden_size=2048, intermediate_size=512, top_k=8, route_num_experts=16, max_m_blocks=16,
                  sms=188, max_shared_mem=101376, force_tile_config=(64, 256, 64, 256), tier_bits=(2020, 2030))
    with pytest.raises(ValueError, match="a8_decode"):
        host.compile_fitq2_slots_ws_a8(**common, a8_decode=True)
    with pytest.raises(ValueError, match="row_addresses"):
        host.compile_fitq2_slots_ws_a8(**common, row_addresses=True)
    with pytest.raises(TypeError, match="unexpected option"):
        host.compile_fitq2_slots_ws_a8(**common, made_up=1)
    with pytest.raises(ValueError, match="fused"):
        host.compile_fitq2_slots_ws_a8(**common, a8_schedule="split")


_FIT_CHILD = r"""
import json, os, sys
from b12x._lib.aot_target import describe_target
target = describe_target(sys.argv[1])
import types
from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8 as ws
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8_host as host
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16_host import WS16S_MOE_BLOCK_SIZE
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
mt.b12x_compile = lambda kernel, *a, **k: object()
mt._trellis256_execution_lut = lambda *a, **k: None
ws.compile_fitq_topk_sum_a8 = lambda **k: types.SimpleNamespace(**k)
spark = target.compute_capability == (12, 1)
smem = int(target.shared_memory_per_block_optin)
for hidden, inter in ((2048, 512), (4096, 1024 if spark else 2048)):
    for cls in "LMH":
        launch = host.compile_fitq2_slots_ws_a8(
            size_m=1024, hidden_size=hidden, intermediate_size=inter, top_k=8, route_num_experts=256,
            max_m_blocks=160, sms=int(target.multi_processor_count), workspace_sms=int(target.multi_processor_count),
            max_shared_mem=smem, force_tile_config=(64, 256, 64, 256), slot_class=cls, fitq_srow_bytes=4,
            moe_block_size=64, full_rotation_output_dtype="bf16" if spark else "fp32", ws_dynamic_tiles=True,
            a8_schedule="fused", broadcast_suh=True, ws_shared_fc1_rotation=spark)
        k = launch.kernel
        coop = k._coop_fc2_layout if launch.ws_coop_fc2 else None
        print(json.dumps(dict(cls=cls, shape=[hidden, inter], dynamic=k.shared_words * 4, ctas=k.blocks_per_sm,
                              smem=smem, kernel=launch.slot_kernel,
                              coop=None if coop is None else [coop["smem_bytes"], coop["ctas_per_sm"]])))
"""


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_every_class_keeps_its_ctas_resident_with_static_shared_memory(arch):
    """#1053 (d)'s hang: the persistent grid deadlocks unless every CTA is resident, and each cubin carries 1 KiB of
    static shared memory. Every class (offline target, q4 and GLM Flash geometry) fits its CTAs/SM with dynamic +
    static + reserve, the SM120 cooperative FC2 its 3 CTAs/SM, and the budget rule refuses one byte more."""
    import json
    import os
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run([sys.executable, "-c", _FIT_CHILD, arch], capture_output=True, text=True, timeout=600,
                          env=dict(os.environ, PYTHONPATH=root, CUDA_VISIBLE_DEVICES=""))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    assert len(rows) == 6
    assert any(r["coop"] for r in rows) == (arch == "sm_120a")
    for r in rows:
        if r["coop"]:
            dyn, ctas = r["coop"]
            assert ctas == 3 and ctas * (dyn + host.WS8S_STATIC_SMEM + host.WS8S_CTA_RESERVE) <= r["smem"] + 1024, r
        assert r["ctas"] == 1, r
        assert r["ctas"] * (r["dynamic"] + host.WS8S_STATIC_SMEM + host.WS8S_CTA_RESERVE) <= r["smem"] + 1024, r
        assert host.ws8s_ctas_fit(r["dynamic"], r["ctas"], r["smem"]), r
        slack = r["smem"] - host.WS8S_STATIC_SMEM - r["dynamic"]
        assert not host.ws8s_ctas_fit(r["dynamic"] + slack + 1, r["ctas"], r["smem"]), r


_BLOCK_CHILD = r"""
import json, types
from b12x._lib.aot_target import describe_target
target = describe_target("sm_120a")
from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8 as ws
from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a16_host as ws16
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
for mod in (mt, fs):
    mod.b12x_compile = lambda kernel, *a, **k: object()
    mod._trellis256_execution_lut = lambda *a, **k: None
mt.compile_w4a16_topk_sum = lambda **k: types.SimpleNamespace(**k)
ws.compile_fitq_topk_sum_a8 = lambda **k: types.SimpleNamespace(**k)
sms = int(target.multi_processor_count)
paths = {
    "a8_decode": dict(size_m=16, activations="a8", a8_decode=True),
    "a16_decode": dict(size_m=16, activations="a16", a8_decode=False),
    "a8_prefill": dict(size_m=1024, activations="a8", a8_decode=False, warp_specialized=True, a8_schedule="fused",
                       broadcast_suh=True, ws_dynamic_tiles=True),
    "a16_prefill": dict(size_m=1024, activations="a16", a8_decode=False, warp_specialized=True, ws_dynamic_tiles=True),
}
for path, extra in paths.items():
    kw = dict(hidden_size=2048, intermediate_size=512, top_k=8, route_num_experts=256, max_m_blocks=160, sms=sms,
              workspace_sms=sms, max_shared_mem=int(target.shared_memory_per_block_optin), trellis_codebook="fitq",
              force_tile_config=(64, 256, 64, 256), tier_bits=(2020, 2030), fitq_srow_bytes=4, **extra)
    for entry in (fs.compile_fitq2_slots, mt.compile_mixed_trellis):
        for block in (None, 8, 16, 32, 64):
            fs._CACHE.clear()
            ws16._CACHE.clear()
            try:
                launch = entry(**kw, **({} if block is None else {"moe_block_size": block}))
                got = [launch.moe_block_size, repr(launch.kernel.__cache_key__)]
            except ValueError as e:
                got = [None, str(e)]
            print(json.dumps([path, entry.__name__, block, *got]))
"""


def test_an_omitted_route_block_takes_the_paths_own_default():
    """Review #4096: ``compile_fitq2_slots`` handed the decodes' block of 8 to the WS INT8 prefill, which takes 16, 32
    or 64. Through both entry points an omitted ``moe_block_size`` plans the path's default (the decodes 8, the
    prefills 64) and an explicit one is left alone."""
    import json
    import os
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run([sys.executable, "-c", _BLOCK_CHILD], capture_output=True, text=True, timeout=600,
                          env=dict(os.environ, PYTHONPATH=root, CUDA_VISIBLE_DEVICES=""))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("[")]
    got = {(path, entry, block): (used, plan) for path, entry, block, used, plan in rows}
    assert len(got) == 40
    takes = {"a8_decode": (8,), "a16_decode": (8,), "a8_prefill": (16, 32, 64), "a16_prefill": (16, 32, 64)}
    default = {"a8_decode": 8, "a16_decode": 8, "a8_prefill": host.WS8S_MOE_BLOCK_SIZE,
               "a16_prefill": WS16S_MOE_BLOCK_SIZE}
    for (path, entry, block), (used, plan) in got.items():
        want = default[path] if block is None else block if block in takes[path] else None
        assert used == want, (path, entry, block, used, plan[:300])
        if block is None:
            assert plan == got[path, entry, default[path]][1], (path, entry)


def _bind_one_layer(broadcast, *, up_rows, gate_rows, E=8, H=128):
    from dataclasses import MISSING, fields

    from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations
    from tests.moe.test_fitq2_slots_cpu import _cpu_tier

    values = dict(hidden_size=H, intermediate_size=H, top_k=2, total_experts=E, route_num_experts=E,
                  trellis_codebook="fitq", fitq_srow_bytes=2, tile_order="input_major", activation="silu",
                  slot_class="L", code_menu=host.ws8s_class_menu("L"), broadcast_suh=broadcast, broadcast_svh=False,
                  fitq_ws_a8_accum_bits=32, fitq_ws_a8_shared_rotation=False)
    launch = host.FitqSlotsWsA8CompileResult(**{
        f.name: values.get(f.name) for f in fields(host.FitqSlotsWsA8CompileResult)
        if f.default is MISSING and f.default_factory is MISSING})
    rows = [list(range(E))] * 3
    # Rows that differ per expert: what a one-row device view would drop silently.
    suh = lambda n: torch.arange(1, n + 1, dtype=torch.float16).repeat_interleave(H).contiguous()  # noqa: E731
    rotations = MixedTrellisRotations(intermediate=torch.ones(E, 3 * H, dtype=torch.float16), gate_suh=suh(gate_rows),
                                      up_suh=suh(up_rows), down_svh=torch.ones(E, H, dtype=torch.float16))
    return host.bind_fitq2_slots_ws_a8([_cpu_tier(2020, E, E)], [2020], torch.arange(E, dtype=torch.int32),
                                       torch.tensor(rows, dtype=torch.int32).reshape(-1), rotations, launch,
                                       counts=((E, E, E),))


def test_bind_takes_exactly_the_suh_rows_the_kernel_reads():
    """Review #4096: with ``broadcast_suh`` the kernels view one SUH row, so a per-expert table is refused by name
    (it would rotate every expert with row 0); without it, a single row is."""
    assert _bind_one_layer(True, up_rows=1, gate_rows=1).k == 1
    assert _bind_one_layer(False, up_rows=8, gate_rows=8).k == 1
    for broadcast, right, wrong, size in ((True, 1, 8, 128), (False, 8, 1, 1024)):
        with pytest.raises(ValueError, match=f"up SUH must be .* {size} elements"):
            _bind_one_layer(broadcast, up_rows=wrong, gate_rows=right)
        with pytest.raises(ValueError, match=f"gate SUH must be .* {size} elements"):
            _bind_one_layer(broadcast, up_rows=right, gate_rows=wrong)


def test_ws8s_device_parameters_are_reassigned_only_to_be_returned():
    """(d)'s hang (871b5eb2): a copied body's local that shares a kernel parameter's name overwrites it for the rest
    of a persistent CTA. No ``@cute.kernel`` here stores a parameter's name; a device helper may only where it returns
    the value (``_ws_code_dispatch`` threads ``step`` / ``blk`` through, as the stock K loops). ``__call__`` is the
    host launcher."""
    import ast
    from pathlib import Path

    from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8 as mod

    seen = {"kernel": 0, "jit": 0}
    for fn in ast.walk(ast.parse(Path(mod.__file__).read_text())):
        if not isinstance(fn, ast.FunctionDef) or fn.name == "__call__":
            continue
        kind = next((d.attr for d in fn.decorator_list if isinstance(d, ast.Attribute) and d.attr in seen), None)
        if kind is None:
            continue
        seen[kind] += 1
        stored = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        hit = stored & {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        returned = {n.id for r in ast.walk(fn) if isinstance(r, ast.Return) and r.value for n in ast.walk(r.value)
                    if isinstance(n, ast.Name)}
        assert not hit or (kind == "jit" and hit <= returned), (fn.name, sorted(hit))
    assert seen["kernel"] == 3 and seen["jit"] >= 7, seen


def _captured_records(folder, commit, chip, expect):
    """The capture folder's files, refused unless they are exactly ``expect`` records of this commit and chip, each
    under the name of the case it holds (a stale, renamed or missing file fails)."""
    from pathlib import Path

    from tests.moe.test_fitq2_slots_ws_a8 import emu_record_name

    files = sorted(Path(folder).glob("*.pt"))
    assert len(files) == expect, f"{folder}: {len(files)} records, expected {expect}"
    for f in files:
        r = torch.load(f, map_location="cpu", weights_only=False)
        assert (r["commit"], r["chip"]) == (commit, chip), f"{f.name}: {r['commit']} {r['chip']}, want {commit} {chip}"
        assert f.name == emu_record_name(r), f"{f.name} holds {r['case']} {r['label']}"
    return files


def test_captured_records_are_refused_when_stale_renamed_or_missing(tmp_path):
    from tests.moe.test_fitq2_slots_ws_a8 import emu_record_name

    r = dict(commit="a" * 40, chip="sm_121", case="test_x[T1]", label="T1 split")
    path = tmp_path / emu_record_name(r)
    torch.save(r, path)
    assert _captured_records(tmp_path, "a" * 40, "sm_121", 1) == [path]
    for args in (("b" * 40, "sm_121", 1), ("a" * 40, "sm_120", 1), ("a" * 40, "sm_121", 2)):
        with pytest.raises(AssertionError):
            _captured_records(tmp_path, *args)
    path.rename(tmp_path / "other.pt")
    with pytest.raises(AssertionError, match="holds test_x"):
        _captured_records(tmp_path, "a" * 40, "sm_121", 1)


def test_captured_gpu_outputs_match_the_emulator(monkeypatch):
    """The emulator standard on GPU outputs captured earlier (``WS8S_EMU_CAPTURE=DIR`` on the GPU tests), so a card is
    not held for the CPU emulator. ``WS8S_EMU_COMPARE=DIR`` with ``WS8S_EMU_COMMIT``, ``WS8S_EMU_CHIP`` and
    ``WS8S_EMU_EXPECT`` (record count); ``WS8S_EMU_SHARD=i/n`` compares every n-th record."""
    import os

    from tests.moe.test_fitq2_slots_ws_a8 import emu_commit, emulator_compare

    folder = os.environ.get("WS8S_EMU_COMPARE")
    if not folder:
        pytest.skip("no captured GPU outputs (WS8S_EMU_COMPARE)")
    i, n = map(int, os.environ.get("WS8S_EMU_SHARD", "0/1").split("/"))
    files = _captured_records(folder, emu_commit(), os.environ["WS8S_EMU_CHIP"], int(os.environ["WS8S_EMU_EXPECT"]))
    failed = []
    for f in files[i::n]:
        record = torch.load(f, map_location="cpu", weights_only=False)
        try:
            emulator_compare(record, monkeypatch)
            print("PASS", record["commit"][:12], record["chip"], record["case"], record["label"], flush=True)
        except AssertionError as e:
            failed.append(f"{record['case']}: {str(e).splitlines()[0]}")
            print("FAIL", failed[-1], flush=True)
    assert not failed, failed
