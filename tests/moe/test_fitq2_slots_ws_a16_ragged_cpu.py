"""#1537: ragged expert width on the WS A16 prefill slots, host side (CPU only): what the entry points take and
refuse, and what a ragged class kernel changes against the one without (nothing is compiled; the kernel objects are
built in a child process for both chips)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from b12x.moe._shared.kernels.w4a16 import fitq2_slots, fitq2_slots_ws_a16_host as host

COMMON = dict(size_m=1024, hidden_size=2048, intermediate_size=512, top_k=8, route_num_experts=256,
              max_m_blocks=160, sms=188, max_shared_mem=101376, force_tile_config=(64, 256, 64, 256))


def test_shared_entry_passes_ragged_to_the_ws_a16_prefill_only(monkeypatch):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return "launch"

    monkeypatch.setattr(host, "compile_fitq2_slots_ws_a16", fake)
    ws = dict(COMMON, tier_bits=[20125, 2020], activations="a16", a8_decode=False, warp_specialized=True)
    assert fitq2_slots.compile_fitq2_slots(**ws, ragged=True) == "launch" and seen["ragged"] is True
    seen.clear()
    assert fitq2_slots.compile_fitq2_slots(**ws) == "launch" and "ragged" not in seen
    with pytest.raises(ValueError, match="ragged expert width .* exists for"):          # A16 input, INT8 decode
        fitq2_slots.compile_fitq2_slots(**dict(ws, warp_specialized=False, a8_decode=True), ragged=True)


def test_ws_a16_compile_refuses_ragged_without_fitq_or_whole_blocks():
    with pytest.raises(ValueError, match="FITQ 2.0 only"):
        host.compile_fitq2_slots_ws_a16(**COMMON, tier_bits=[4], trellis_codebook="mcg", ragged=True)
    with pytest.raises(ValueError, match="128-blocks"):
        host.compile_fitq2_slots_ws_a16(**dict(COMMON, intermediate_size=448, force_tile_config=(64, 64, 64, 64)),
                                        tier_bits=[2020], ragged=True)


def test_bind_passes_n_blocks_and_a_plain_launch_refuses_them(monkeypatch):
    seen = {}

    def fake(*a, **kw):
        seen.update(kw)
        return "binding"

    monkeypatch.setattr(host, "bind_mixed_trellis_slots", fake)
    launch = object.__new__(host.FitqWsA16SlotsCompileResult)
    assert host.bind_ws_a16_slots((), (), None, None, None, launch, counts=(), n_blocks=[1, 2]) == "binding"
    assert seen["n_blocks"] == [1, 2]
    host.bind_ws_a16_slots((), (), None, None, None, launch, counts=())
    assert seen["n_blocks"] is None


_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from b12x._lib.aot_target import describe_target
target = describe_target(sys.argv[2])
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a16_host as host
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16 import FitqWsA16Slots, WS16S_RAGGED_VERSION


class Built(Exception):
    pass


def capture(kernel, *a, **k):
    if isinstance(kernel, FitqWsA16Slots):
        raise Built(kernel, sorted(k))
    return None


mt.b12x_compile = capture
mt.compile_w4a16_topk_sum = lambda *a, **k: None
host.raise_if_kernel_resolution_frozen = lambda *a, **k: None
spark = target.compute_capability == (12, 1)
out = []
for hidden, inter, act, limit, tile in ((2048, 512, "silu", None, (64, 256, 64, 256)),
                                       (768, 2048, "clamped_relu2", 16.0, (64, 256, 64, 256)),
                                       (2048, 640, "silu", None, (64, 128, 64, 128))):
    for order in ("input_major", "n64_major"):
        row = dict(hidden=hidden, inter=inter, order=order)
        for ragged in (False, True):
            opt = dict(size_m=1024, hidden_size=hidden, intermediate_size=inter, top_k=8, route_num_experts=256,
                       max_m_blocks=160, sms=48 if spark else 188, workspace_sms=48 if spark else 188,
                       max_shared_mem=target.shared_memory_per_block_optin, force_tile_config=tile,
                       slot_class="X", tile_order=order, activation=act, swiglu_limit=limit, ws_dynamic_tiles=True,
                       full_rotation_output_dtype="bf16" if spark else "fp32")
            try:
                host.compile_fitq2_slots_ws_a16(**opt, **({"ragged": True} if ragged else {}))
                raise SystemExit("no kernel was built")
            except Built as e:
                k, kwargs = e.args
            phases = []
            for is_fc1 in (True, False):
                k._ws_set_phase(is_fc1)
                phases.append((int(k.ws_n), bool(k.ws_pair_header_k), bool(k._rag_has_half(is_fc1))))
            own = sorted(n for n in ("_ws_tile_meta", "_ws_weight_row", "_ws_live_k", "_ws_issue_bc")
                         if n in vars(k))
            row["ragged" if ragged else "plain"] = dict(
                key=repr(k.__cache_key__), tail=repr(k.__cache_key__[-1]), phases=phases, own=own, kwargs=kwargs,
                smem=int(k.shared_words) * 4, bps=int(k.blocks_per_sm), threads=int(k.ws_threads))
        row["version"] = WS16S_RAGGED_VERSION
        out.append(row)
print(json.dumps(out))
"""


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_a_ragged_class_kernel_differs_only_where_it_says(arch):
    """Per geometry and tile order: the ragged kernel's cache key is the plain one plus the ragged entry (so a
    ragged=False program keeps its key); only the ragged instance carries the replaced methods and takes
    ``ragged_map_ptr``; shared memory, CTAs per SM and threads are the plain program's (launches do not depend on
    the widths); tile header word 7 is published in FC2 (the expert's K) and in an FC1 with 256-neuron tiles (the
    half-tile flag), and a 128-neuron FC1 has no half tile."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run([sys.executable, "-c", _CHILD, root, arch], capture_output=True, text=True, timeout=900,
                          env=dict(os.environ, PYTHONPATH=root, CUDA_VISIBLE_DEVICES=""))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    rows = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len(rows) == 6
    for r in rows:
        plain, rag, label = r["plain"], r["ragged"], f"{arch} {r['hidden']}x{r['inter']} {r['order']}"
        assert rag["tail"] == repr((("ragged", r["version"]),)[0]), label
        assert rag["key"] != plain["key"] and "ragged" not in plain["key"], label
        assert rag["key"][:-1].startswith(plain["key"][:-1]), label
        assert plain["own"] == [] and rag["own"] == ["_ws_issue_bc", "_ws_live_k", "_ws_tile_meta",
                                                     "_ws_weight_row"], label
        assert "ragged_map_ptr" in rag["kwargs"] and "ragged_map_ptr" not in plain["kwargs"], label
        assert (rag["smem"], rag["bps"], rag["threads"]) == (plain["smem"], plain["bps"], plain["threads"]), label
        (n1, k1, h1), (n2, k2, h2) = rag["phases"]
        assert (k1, h1) == ((True, True) if n1 == 256 else (False, False)) and (k2, h2) == (True, False), label
        assert [p[2] for p in plain["phases"]] == [False, False], label
        assert [p[:1] for p in plain["phases"]] == [p[:1] for p in rag["phases"]], label
