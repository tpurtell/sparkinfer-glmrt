"""#1537: ragged expert width on the generic A16 decode slots, CPU side (no kernel is compiled): what the shared
entry passes and refuses, and what a ragged class kernel changes against the plain one."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from b12x.moe._shared.kernels.w4a16 import fitq2_slots

COMMON = dict(size_m=80, hidden_size=2048, intermediate_size=512, top_k=8, route_num_experts=256,
              max_m_blocks=160, sms=48, max_shared_mem=101376, activations="a16", a8_decode=False,
              tier_bits=[20125, 2020])


def test_shared_entry_passes_ragged_to_the_a16_decode(monkeypatch):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return "launch"

    monkeypatch.setattr(fitq2_slots, "_compile_fitq2_slots_a16", fake)
    opt = dict(COMMON, force_tile_config=(64, 128, 64, 128))
    assert fitq2_slots.compile_fitq2_slots(**opt, ragged=True) == "launch" and seen["ragged"] is True
    seen.clear()
    assert fitq2_slots.compile_fitq2_slots(**opt) == "launch" and "ragged" not in seen


@pytest.mark.parametrize(("change", "message"), [
    (dict(force_tile_config=(64, 256, 64, 256)), "128-neuron FC1 N tiles"),
    (dict(tile_order="n64_major"), "input_major tiles"),
    (dict(slot_kernel="c6"), "generic kernel, not C6"),
    (dict(slot_kernel="genric"), "slot_kernel must be one of"),
    (dict(tier_bits=[4], trellis_codebook="mcg"), "FITQ 2.0"),
    (dict(intermediate_size=448, force_tile_config=(64, 64, 64, 64)), "128-neuron FC1 N tiles"),
])
def test_a16_decode_compile_refuses_ragged_outside_its_scope(change, message):
    opt = dict(COMMON, force_tile_config=(64, 128, 64, 128))
    opt.update(change)
    with pytest.raises(ValueError, match=message):
        fitq2_slots.compile_fitq2_slots(**opt, ragged=True)


_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from b12x._lib.aot_target import describe_target
target = describe_target(sys.argv[2])
from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
from b12x.moe._shared.kernels.w4a16.fitq2_slots_a16_decode import A16G_RAGGED_VERSION, W4A16MixedTrellisSlotsKernel


class Built(Exception):
    pass


def capture(kernel, *a, **k):
    if isinstance(kernel, W4A16MixedTrellisSlotsKernel):
        raise Built(kernel, sorted(k))
    return None


mt.b12x_compile = capture
mt.compile_w4a16_topk_sum = lambda *a, **k: None
fs.raise_if_kernel_resolution_frozen = lambda *a, **k: None
spark = target.compute_capability == (12, 1)
out = []
for hidden, inter, act, limit in ((2048, 512, "silu", None), (768, 2048, "clamped_relu2", 16.0)):
    for cls in ("M", "X"):
        row = dict(hidden=hidden, inter=inter, cls=cls)
        for ragged in (False, True):
            opt = dict(size_m=80, hidden_size=hidden, intermediate_size=inter, top_k=8, route_num_experts=256,
                       max_m_blocks=160, sms=48 if spark else 188, workspace_sms=48 if spark else 188,
                       max_shared_mem=target.shared_memory_per_block_optin, force_tile_config=(64, 128, 64, 128),
                       slot_class=cls, slot_kernel="generic", activation=act, swiglu_limit=limit,
                       activations="a16", a8_decode=False,
                       full_rotation_output_dtype="bf16" if spark else "fp32")
            try:
                fs.compile_fitq2_slots(**opt, **({"ragged": True} if ragged else {}))
                raise SystemExit("no kernel was built")
            except Built as e:
                k, kwargs = e.args
            row["ragged" if ragged else "plain"] = dict(
                key=repr(k.__cache_key__), tail=repr(k.__cache_key__[-1]), kwargs=kwargs,
                own=sorted({n for t in k.menu_tiers for g in (t.fc1, t.fc2) for n in vars(g)
                            if n in ("_fitq_row_scales", "_rag_scale_index")}),
                fc2_own=sorted({n for t in k.menu_tiers for n in vars(t.fc2) if n == "_fitq_row_scales"}),
                smem=int(k.shared_words) * 4, bps=int(k.blocks_per_sm), threads=int(k.cta_threads))
        row["version"] = A16G_RAGGED_VERSION
        out.append(row)
print(json.dumps(out))
"""


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_a_ragged_class_kernel_differs_only_where_it_says(arch):
    """Per geometry and class: the ragged kernel's cache key is the plain one plus the ragged entry (so a
    ragged=False program keeps its key); only the ragged instance's FC1 GEMMs carry the replaced row-scale lookup
    (FC2 GEMMs never) and only the ragged entry takes ``ragged_map_ptr``; shared memory, CTAs per SM and threads are
    the plain program's (launches do not depend on the widths)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run([sys.executable, "-c", _CHILD, root, arch], capture_output=True, text=True, timeout=900,
                          env=dict(os.environ, PYTHONPATH=root, CUDA_VISIBLE_DEVICES=""))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    rows = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len(rows) == 4
    for r in rows:
        plain, rag, label = r["plain"], r["ragged"], f"{arch} {r['hidden']}x{r['inter']} class {r['cls']}"
        assert rag["tail"] == repr(("ragged", r["version"])), label
        assert "ragged" not in plain["key"], label
        assert rag["key"][:-1].startswith(plain["key"][:-1]), label
        assert plain["own"] == [] and rag["own"] == ["_fitq_row_scales", "_rag_scale_index"], label
        assert rag["fc2_own"] == [], label
        assert "ragged_map_ptr" in rag["kwargs"] and "ragged_map_ptr" not in plain["kwargs"], label
        assert (rag["smem"], rag["bps"], rag["threads"]) == (plain["smem"], plain["bps"], plain["threads"]), label
