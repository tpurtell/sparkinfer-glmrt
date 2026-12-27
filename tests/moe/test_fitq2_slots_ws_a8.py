"""#1053 ticket (c): the WS INT8 prefill on the FITQ 2.0 slot ABI, on the GPU.

Oracle: ``test_fitq_q_routed_experts._emulate_fitq2_ws_a8_cpu``, the independent CPU emulation of the fused WS A8
schedule (C6's S10 standard, #1052's low codes), taken per expert so it serves any number of codes. Its standard,
per layer: the INT8 intermediate exact up to the documented rcp/ex2 boundary flips, FC2 bitwise from the GPU's own
INT8 activations, and no output difference on a token whose FC1 routes are exact. The fixed set of DESIGN-1053
section 5.1 (T1-T6, #1054's 11 scored pairs, every code alone) and its patterns run through the class binary of their
codes at the engine prefill capacity, in the engine's options (block 64, dynamic tiles, broadcast SUH; on SM121 the
shared FC1 rotation), and:

- every row equals its single-row run on the same program; active row counts at one capacity, each captured and
  replayed with poisoned scratch and no allocation, equal the eager run; engine capacities 2048 / 2752 / 4096 / 8192;
- the permuted slot order gives the same bits; layers of different code subsets replay in one graph on one binary;
  a layer gives the same bits on every class binary holding its codes; N64-major gives the input-major bits;
- a layer of <= 2 codes equals the paired (or flat) program bitwise where the paired planner picks the same kernel
  family (SM120: C6's base or the low subclass; SM121 and the shared rotation: the generic kernel);
- a code outside the menu traps; 2000 launches under load at the checklist rows equal the first.
Engine geometry Qwen4-35B-A3B (H2048 I512, top-8 of 16 experts here); GLM Flash spot sets; ungated against paired.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import is_dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
from b12x.moe._shared.kernels.w4a16.fitq2_routed import fitq2_stage_routed_words
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8 import WS8S_CLASSES, ws8s_class_for
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8_host import (
    bind_fitq2_slots_ws_a8,
    compile_fitq2_slots_ws_a8,
    make_fitq2_slots_ws_a8_buffers,
    run_fitq2_slots_ws_a8,
)
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots, route_pack_capacity
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    fitq_q_default_unit,
    fitq_row_scale_table,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from b12x.moe._shared.trellis_codebooks import FITQ, trellis_tile_u32
from tests.moe import test_fitq_q_routed_experts as q
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_fitq2_routed_a8_decode import _restage_tier_n64
from tests.moe.test_mul1_routed_experts import _sm12x_available

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

MARKERS = {"fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175,
           "fq2": 2020, "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235, "fq4": 4, "fq4p5": 10345, "fq5": 1035,
           "fq6": 1046}
TRIPLES = {"T1": ("fq1p25", "fq1p75", "fq2"), "T2": ("fq1", "fq1p5", "fq2p5"), "T3": ("fq1p5", "fq1p75", "fq2p5"),
           "T4": ("fq0p75", "fq2", "fq4"), "T5": ("fq0p5", "fq1p25", "fq2", "fq3"), "T6": ("fq1p75", "fq3", "fq6")}
# #1054's 11 scored pairs (the WS INT8 prefill runs fq5: wide, with the row-sum recovery).
PAIRS = [("fq0p5", "fq1"), ("fq0p75", "fq1p25"), ("fq1", "fq1p5"), ("fq1p25", "fq1p75"), ("fq1p5", "fq2"),
         ("fq1p75", "fq2"), ("fq1p75", "fq2p5"), ("fq2", "fq3"), ("fq3", "fq4"), ("fq3p5", "fq4p5"), ("fq4", "fq5")]
SETS = {**TRIPLES, **{f"P:{a}+{b}": (a, b) for a, b in PAIRS}}
# F: every code of T1-T6 and P alone.
FLATS = sorted({c for codes in SETS.values() for c in codes}, key=list(MARKERS).index)
ORDERS = ("input_major", "n64_major")
PREP_TILE = (64, 256, 64, 256)
QWEN = (2048, 512)
GLMF = (4096, 2048)
EXPERTS, TOP_K, CAP = 16, 8, 1024
RUN2 = {2: (0.75, 0.25), 3: (0.55, 0.35, 0.10), 4: (0.40, 0.30, 0.20, 0.10)}


def _spark() -> bool:
    return tuple(torch.cuda.get_device_capability(torch.cuda.current_device())) == (12, 1)


def _tile_words(code: str) -> int:
    return int(trellis_tile_u32(MARKERS[code]))


def by_bytes(codes):
    """CuteAFD's slot order: ascending tile bytes."""
    order = list(MARKERS)
    return tuple(sorted(set(codes), key=lambda c: (_tile_words(c), order.index(c))))


def _split(n: int, shares) -> list[int]:
    raw = [n * s / sum(shares) for s in shares]
    out = [int(math.floor(r)) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: -(raw[i] - out[i]))[: n - sum(out)]:
        out[i] += 1
    return out


def _assign(n: int, shares, seed: int) -> tuple[int, ...]:
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    out, i = [0] * n, 0
    for s, cnt in enumerate(_split(n, shares)):
        for e in perm[i:i + cnt]:
            out[e] = s
        i += cnt
    return tuple(out)


def patterns(set_name: str) -> list[str]:
    codes = SETS[set_name]
    out = ["hi25", "hi75"] if len(codes) == 2 else ["run2", "equal", "subset"]
    return out + ["split", "aligned", "perm"] + [f"one:{c}" for c in by_bytes(codes)]


# make_layer / slot_descriptor / _proj / build_layer / _ungated_tier: copied from test_fitq2_slots_a8_decode (ticket
# (b)) with this file's code table (it holds fq5) and the WS INT8 prefill's broadcast SUH.
def make_layer(set_name: str, pattern: str, experts: int = EXPERTS, seed: int = 1053):
    """``(codes in slot order, fc1 slot per expert, fc2 slot per expert)``; FC1 and FC2 drawn separately."""
    codes = by_bytes(SETS[set_name])
    salt = seed + 7919 * sum(MARKERS[c] for c in codes)
    if pattern.startswith("one:"):
        return (pattern[4:],), (0,) * experts, (0,) * experts
    if pattern.startswith("hi"):
        hi = int(pattern[2:]) / 100
        shares = (1 - hi, hi)
    elif pattern == "subset":
        codes, shares = (codes[0], codes[-1]), (0.5, 0.5)
    elif pattern == "equal":
        shares = (1 / len(codes),) * len(codes)
    else:
        shares = RUN2[len(codes)]
    fc1 = _assign(experts, shares, salt + 1)
    fc2 = fc1 if pattern == "aligned" else _assign(experts, shares[::-1] if pattern == "split" else shares, salt + 2)
    if pattern == "perm":
        order = tuple(reversed(range(len(codes))))
        inv = {old: new for new, old in enumerate(order)}
        codes = tuple(codes[o] for o in order)
        fc1, fc2 = tuple(inv[s] for s in fc1), tuple(inv[s] for s in fc2)
    used = [s for s in range(len(codes)) if s in fc1 or s in fc2]
    remap = {s: i for i, s in enumerate(used)}
    return tuple(codes[s] for s in used), tuple(remap[s] for s in fc1), tuple(remap[s] for s in fc2)


def slot_descriptor(k: int, fc1, fc2, gated: bool) -> list[int]:
    rows = []
    for proj, slots in (("gate", fc1), ("up", fc1), ("down", fc2)):
        if proj == "gate" and not gated:
            rows += [-1] * len(fc1)
            continue
        seen = [0] * k
        for s in slots:
            rows.append((s << 9) | seen[s])
            seen[s] += 1
    return rows


_PROJ: dict = {}


def _proj(k: int, n: int, code: str, role: int, expert: int, srow_dtype) -> base.FitqProjection:
    """One projection, cached: an expert's (role, code) projection is the same object in every layer."""
    key = (k, n, code, role, expert, srow_dtype)
    if key not in _PROJ:
        device = torch.device("cuda", torch.cuda.current_device())
        marker = MARKERS[code]
        p = base.FitqProjection(k, n, marker, 1_053_000 + 131 * expert + 17 * role + marker % 9973, device,
                                srow_dtype=srow_dtype)
        if marker not in (4, 1046):
            p.scale = q._scale(p, marker, fitq_q_default_unit(base.CODES[marker]))
        _PROJ[key] = p
    return _PROJ[key]


def _ungated_tier(hidden, inter, code, ups, downs, order, srow_dtype, device):
    marker = MARKERS[code]
    plane = (hidden // 16) * (inter // 16) * int(trellis_tile_u32(marker))

    def stage(projs):
        if not projs:
            return torch.zeros(plane, dtype=torch.int32, device=device)
        tiles = torch.stack([p.trellis for p in projs]).contiguous().view(torch.int32)
        return fitq2_stage_routed_words(tiles, base.CODES[marker]).contiguous().reshape(-1)

    dummy = torch.zeros(4, dtype=torch.uint8, device=device)
    tier = SimpleNamespace(
        num_experts=max(len(ups), 1), trellis_codebook=FITQ, tile_order="input_major", w13=stage(ups), w2=stage(downs),
        w13_scale=dummy, w2_scale=dummy,
        w13_global_scale=fitq_row_scale_table([p.srow for p in ups], device=device, dtype=srow_dtype),
        w2_global_scale=fitq_row_scale_table([p.srow for p in downs], device=device, dtype=srow_dtype))
    return _restage_tier_n64(tier, hidden, inter, marker) if order == "n64_major" else tier


def build_layer(shape, codes, fc1, fc2, *, gated=True, order="input_major", srow_dtype=torch.float32, bcast=True,
                shared=None):
    """The slot ABI form of one layer plus its per-expert projections. ``bcast``: one SUH row (expert 0's), the
    engine's WS INT8 prefill form; ``shared`` (default: on SM121, as the engine) also rotates up with the gate SUH."""
    device = torch.device("cuda", torch.cuda.current_device())
    hidden, inter = shape[:2]
    shared = _spark() if shared is None else shared
    E, k = len(fc1), len(codes)
    gate = [_proj(hidden, inter, codes[fc1[e]], 0, e, srow_dtype) for e in range(E)] if gated else None
    up = [_proj(hidden, inter, codes[fc1[e]], 1, e, srow_dtype) for e in range(E)]
    down = [_proj(inter, hidden, codes[fc2[e]], 2, e, srow_dtype) for e in range(E)]
    inter_rot = ([torch.stack([p.svh for p in gate])] if gated else []) + [
        torch.stack([p.svh for p in up]), torch.stack([p.suh for p in down])]
    full = MixedTrellisRotations(
        intermediate=torch.cat(inter_rot, dim=1).contiguous(),
        gate_suh=torch.stack([p.suh for p in gate]).contiguous() if gated else None,
        up_suh=torch.stack([p.suh for p in up]).contiguous(), down_svh=torch.stack([p.svh for p in down]).contiguous())
    planes = 2 if gated else 1
    tiers, counts = [], []
    for s, code in enumerate(codes):
        marker = MARKERS[code]
        f1 = [e for e in range(E) if fc1[e] == s]
        f2 = [e for e in range(E) if fc2[e] == s]
        n = max(len(f1), len(f2), 1)
        if not gated:
            tiers.append(_ungated_tier(hidden, inter, code, [up[e] for e in f1], [down[e] for e in f2], order,
                                       srow_dtype, device))
            counts.append((0, len(f1), len(f2)))
            continue
        dummy13 = _proj(hidden, inter, code, 3, 0, srow_dtype).trellis
        dummy2 = _proj(inter, hidden, code, 4, 0, srow_dtype).trellis
        pad = lambda xs, d: xs + [d] * (n - len(xs))  # noqa: E731
        w13 = torch.stack([torch.stack(pad([gate[e].trellis for e in f1], dummy13)),
                           torch.stack(pad([up[e].trellis for e in f1], dummy13))]).contiguous()
        w2 = torch.stack(pad([down[e].trellis for e in f2], dummy2)).contiguous()
        rows = (f1 + [0] * n)[:n]
        prepared = prepare_trellis256_moe_weights(
            w13, w2, hidden_size=hidden, intermediate_size=inter, num_experts=n, activation="silu",
            fc1_tile_n=PREP_TILE[1], fc2_tile_n=PREP_TILE[3], params_dtype=torch.float16,
            w13_layout="trellis_t256_proj", trellis_bits=marker, codebook="fitq",
            gate_suh=full.gate_suh[rows].contiguous(), up_suh=full.up_suh[rows].contiguous(),
            intermediate_rotations=full.intermediate[rows].contiguous(), down_svh=full.down_svh[rows].contiguous(),
            tile_config=PREP_TILE)
        v13 = prepared.w13.reshape(planes, n, -1)
        t13 = (v13[0, :1] if not f1 else v13[:, :len(f1)]).reshape(-1).contiguous()
        t2 = prepared.w2.reshape(n, -1)[: max(len(f2), 1)].reshape(-1).contiguous()
        srows13 = [gate[e].srow for e in f1] + [up[e].srow for e in f1]
        tier = replace(prepared, w13=t13, w2=t2, num_experts=max(len(f1), 1),
                       w13_global_scale=fitq_row_scale_table(srows13, device=device, dtype=srow_dtype),
                       w2_global_scale=fitq_row_scale_table([down[e].srow for e in f2], device=device, dtype=srow_dtype))
        if order == "n64_major":
            tier = _restage_tier_n64(tier, hidden, inter, marker)
        tiers.append(tier)
        counts.append((len(f1), len(f1), len(f2)))
    rotations = full
    if bcast:
        g0 = full.gate_suh[:1].contiguous() if gated else None
        u0 = g0 if (shared and gated) else full.up_suh[:1].contiguous()
        rotations = replace(full, gate_suh=g0, up_suh=u0)
    descriptor = torch.tensor(slot_descriptor(k, fc1, fc2, gated), dtype=torch.int32, device=device)
    mapping = torch.arange(E, dtype=torch.int32, device=device)
    layer = SimpleNamespace(tiers=tuple(tiers), codes=tuple(MARKERS[c] for c in codes), counts=tuple(counts),
                            descriptor=descriptor, mapping=mapping, rotations=rotations, full_rotations=full,
                            fc1=tuple(fc1), fc2=tuple(fc2), gated=gated, bcast=bcast, shared=shared)
    return layer, (gate, up, down)


def ws_options(shape, capacity, *, gated=True, order="input_major", out=None, bcast=True, shared=None,
               experts=EXPERTS, top_k=TOP_K):
    """The engine's WS INT8 prefill options (bench (f) ``planner_options(..., "a8p", ...)``) at this geometry."""
    from b12x.moe.fused_moe._impl import _projection_mixed_tile_config

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    spark = _spark()
    hidden, inter = shape[:2]
    slots = max(max_packed_route_slots(capacity * top_k, 64, experts),
                route_pack_capacity(capacity * top_k, 64, experts, topk=top_k)[1])
    force = _projection_mixed_tile_config(None, hidden_size=hidden, intermediate_size=inter, token_count=capacity,
                                          direct_topk_routes=False)
    return dict(size_m=capacity, hidden_size=hidden, intermediate_size=inter, route_num_experts=experts, top_k=top_k,
                max_m_blocks=(slots + 63) // 64, sms=sms, workspace_sms=sms,
                max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=force,
                trellis_codebook="fitq", moe_block_size=64, rotation_input_dtype="bf16",
                full_rotation_output_dtype=out or ("bf16" if spark else "fp32"),
                tile_order=order, activation="silu" if gated else "relu2", warp_specialized=True,
                ws_dynamic_tiles=True, activations="a8", a8_schedule="fused", broadcast_suh=bcast,
                ws_shared_fc1_rotation=(spark if shared is None else shared) and gated and bcast)


_LAUNCH: dict = {}


def launch_for(slot_class, capacity, shape, **kw):
    key = (slot_class, capacity, shape[:2], tuple(sorted(kw.items())))
    if key not in _LAUNCH:
        device = torch.device("cuda", torch.cuda.current_device())
        opt = ws_options(shape, capacity, **kw)
        launch = compile_fitq2_slots_ws_a8(slot_class=slot_class, **opt)
        assert launch.slot_class == slot_class and launch.path == "a8_prefill"
        _LAUNCH[key] = (launch, make_fitq2_slots_ws_a8_buffers(launch, device=device, sms=opt["sms"]))
    return _LAUNCH[key]


def layer_kw(layer):
    """The launch options a layer's rotations need."""
    return dict(gated=layer.gated, bcast=layer.bcast, shared=layer.shared)


def inputs(hidden, seed, experts=EXPERTS, top_k=TOP_K, rows=CAP):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((rows, hidden), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.argsort(torch.rand((rows, experts), generator=gen), dim=1)[:, :top_k].to(device, torch.int32)
    w = torch.softmax(torch.randn((rows, top_k), generator=gen), dim=-1).to(device)
    return x, ids, w


def group_routes(ids, w, experts=EXPERTS, seed=7):
    """Routes of the middle one of three expert groups, as a host passes them after subtracting the group's first
    expert: numbers below 0 and from ``experts`` on belong to other groups; row 1 has no local route. Also the same
    rows with a local expert of weight 0 in place of every foreign route, which add nothing."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shift = (torch.randint(-1, 2, tuple(ids.shape), generator=gen) * experts).to(ids)
    shift[1] = torch.where(torch.arange(ids.shape[1], device=ids.device) % 2 == 0, -experts, experts).to(ids)
    routes, local = ids + shift, shift == 0
    assert bool((routes < 0).any()) and bool((routes >= experts).any()) and bool(local.any())
    return routes, torch.where(local, w, torch.zeros_like(w))


def poison(buffers):
    for name in ("rotation_gate", "rotation_up", "fc1", "activated"):
        getattr(buffers, name).view(torch.uint8).fill_(0xFF)


def bind(layer, launch):
    return bind_fitq2_slots_ws_a8(layer.tiers, layer.codes, layer.mapping, layer.descriptor, layer.rotations, launch,
                                  counts=layer.counts)


def run(x, w, ids, b, buffers, *, fresh=True):
    if fresh:
        poison(buffers)
        buffers.output.fill_(float("nan"))
    out = run_fitq2_slots_ws_a8(x, w, ids, b, buffers).clone()
    torch.cuda.synchronize()
    return out


def bits_equal(a, b) -> bool:
    return torch.equal(a.contiguous().view(torch.int16 if a.dtype == torch.bfloat16 else torch.int32),
                       b.contiguous().view(torch.int16 if b.dtype == torch.bfloat16 else torch.int32))


def assert_same_bits(got, want, label):
    if not bits_equal(got, want):
        diff = (got.float() != want.float()) | (torch.isnan(got.float()) != torch.isnan(want.float()))
        raise AssertionError(f"{label}: {int(diff.sum())} of {diff.numel()} outputs differ")


# Per-block act_sc cap (relative), S10 and FP16 gates alike.
WS8S_S10_SC_CAP = 1e-3


# Set to a directory: emulator_check saves its GPU outputs there and returns, and the emulator runs later without the
# card (test_fitq2_slots_ws_a8_host.py::test_captured_gpu_outputs_match_the_emulator with the same directory). Each
# record names the commit (``WS8S_EMU_COMMIT``, required), the test case and the chip that produced it.
WS8S_EMU_CAPTURE = "WS8S_EMU_CAPTURE"
WS8S_EMU_COMMIT = "WS8S_EMU_COMMIT"


def emu_commit() -> str:
    commit = os.environ.get(WS8S_EMU_COMMIT, "")
    assert len(commit) == 40 and set(commit) <= set("0123456789abcdef"), f"{WS8S_EMU_COMMIT}={commit!r}: a full SHA"
    return commit


def emu_record_name(record) -> str:
    return "".join(c if c.isalnum() else "_" for c in f"{record['case']} {record['label']}") + ".pt"


def emulator_check(layer, launch, buffers, b, gate, up, down, x, ids, w, got, label, monkeypatch):
    """:func:`emulator_compare` of one run's GPU outputs, or their capture under ``WS8S_EMU_CAPTURE``."""
    m, inter, top_k, k = int(x.shape[0]), launch.intermediate_size, launch.top_k, launch.kernel
    gate_mode = "fp16" if getattr(k, "ws_fp16_gate", False) else "s10"
    rot16 = bool(launch.fitq_ws_a8_shared_rotation) or not bool(launch.fitq_ws_a8_prerotate)
    row_bytes = (inter + inter // 16 + 15) & ~15
    act = buffers.activated.view(torch.uint8).reshape(-1)[: m * top_k * row_bytes].reshape(m * top_k, row_bytes)

    def side(projections):
        return [{n: getattr(p, n).cpu() for n in ("trellis", "srow", "suh", "svh")} for p in projections]

    record = dict(
        label=f"{label} {type(k).__name__} gate={gate_mode} rot16={rot16}", act=act.cpu(), got=got.cpu(), x=x.cpu(),
        ids=ids.cpu(), w=w.cpu(), gate=side(gate), up=side(up), down=side(down), fc1=tuple(layer.fc1),
        fc2=tuple(layer.fc2), codes=tuple(int(c) for c in b.codes[:b.k]), inter=int(inter), top_k=int(top_k),
        kw=dict(gate_mode=gate_mode, rot16_mode=rot16, broadcast_suh=bool(layer.bcast),
                accum_shift=int(b.fitq_ws_a8_accum_shift), accum_bits=int(launch.fitq_ws_a8_accum_bits),
                post_clamp=launch.activation == "silu_post_clamp",
                swiglu_limit=float(k.driver.swiglu_limit) or None))
    out = os.environ.get(WS8S_EMU_CAPTURE)
    if out:
        record.update(commit=emu_commit(), case=os.environ["PYTEST_CURRENT_TEST"].split("::")[-1].split(" ")[0],
                      chip="sm_%d%d" % tuple(torch.cuda.get_device_capability(torch.cuda.current_device())))
        path = os.path.join(out, emu_record_name(record))
        assert not os.path.exists(path), f"captured twice: {path}"
        torch.save(record, path)
        return
    emulator_compare(record, monkeypatch)


def emulator_compare(record, monkeypatch):
    """The emulator standard of ``test_low_pair_ws_a8_bitwise_cpu_emulation``, per expert code. Its FC1 budgets scale
    with the activation count: at most 2 off-by-1 INT8 activations in 32768 (C6's rcp/ex2 boundary flips; 256 in the
    4194304 activations of 1024 rows x top-8 x I512), and block scales within 2e-4 except as many blocks as that
    budget, which stay within ``WS8S_S10_SC_CAP`` (an S10 1-LSB rcp.approx tie on one column moves a block's post-H128
    amax by up to ~7e-4, C6's dc=1.0 bound). FC2 bitwise from the GPU activations and no unexplained output stay exact.
    Where a paired program of the same family exists, ``test_ws8s_activations_equal_paired_where_the_family_matches`` is
    the stricter standard (bitwise). The output is compared in the format it was recorded in."""
    label, inter, top_k = record["label"], record["inter"], record["top_k"]
    kw = dict(record["kw"], output_dtype=record["got"].dtype)
    bits = torch.int16 if record["got"].element_size() == 2 else torch.int32
    x, ids, w, codes = record["x"], record["ids"], record["w"], record["codes"]
    gate, up, down = ([SimpleNamespace(**p) for p in record[n]] for n in ("gate", "up", "down"))
    m = int(x.shape[0])
    monkeypatch.setattr(base, "GATE_TIERS", record["fc1"])
    monkeypatch.setattr(base, "UP_TIERS", record["fc1"])
    monkeypatch.setattr(base, "DOWN_TIERS", record["fc2"])
    act_rows = record["act"].numpy()
    gpu_q = act_rows[:, :inter].view(np.int8)
    gpu_sc = act_rows[:, inter: inter + (inter // 128) * 8].copy().view(np.float32)[:, 0::2]
    cpu_q, cpu_sc, cpu_out = q._emulate_fitq2_ws_a8_cpu(x, ids, w, gate, up, down, codes, **kw)
    q_diff = np.abs(gpu_q.astype(np.int32) - cpu_q.astype(np.int32))
    max_q_off = max(2, math.ceil(2 * q_diff.size / 32768))
    assert int(q_diff.max()) <= 1, f"{label}: max INT8 act diff {q_diff.max()}"
    assert int((q_diff > 0).sum()) <= max_q_off, f"{label}: {(q_diff > 0).sum()} INT8 act diffs (max {max_q_off})"
    sc_rel_all = np.abs(gpu_sc - cpu_sc) / np.maximum(np.abs(cpu_sc), 1e-12)
    sc_rel, sc_off = float(sc_rel_all.max()), int((sc_rel_all >= 2e-4).sum())
    assert sc_rel < WS8S_S10_SC_CAP and sc_off <= max_q_off, (
        f"{label}: act_sc rel err {sc_rel} (cap {WS8S_S10_SC_CAP}), {sc_off} blocks >= 2e-4 (max {max_q_off})")
    _, _, fc2_out = q._emulate_fitq2_ws_a8_cpu(x, ids, w, gate, up, down, codes, **kw, act_override=(gpu_q, gpu_sc))
    got_bits, fc2_bits, cpu_bits = (t.contiguous().view(bits) for t in (record["got"], fc2_out, cpu_out))
    assert torch.equal(got_bits, fc2_bits), f"{label}: FC2 from the GPU activations: {int((got_bits != fc2_bits).sum())} differ"
    route_diff = ((gpu_q != cpu_q).any(axis=1) | (gpu_sc != cpu_sc).any(axis=1)).reshape(m, top_k)
    explained = torch.from_numpy(route_diff.any(axis=1))
    unexplained = int((got_bits[~explained] != cpu_bits[~explained]).sum().item())
    assert unexplained == 0, f"{label}: {unexplained} outputs differ on tokens whose FC1 routes are exact"


def single_rows(x, ids, w, b, buffers, rows):
    """Each row alone on the same program (poisoned scratch and a NaN output every 16th run: the capacity-sized
    scratch fill costs more than the one-row launch)."""
    out = {}
    for i, r in enumerate(rows):
        out[r] = run(x[r:r + 1].contiguous(), w[r:r + 1].contiguous(), ids[r:r + 1].contiguous(), b, buffers,
                     fresh=i % 16 == 0)
    return out


def replay_rows(x, ids, w, b, buffers, want, label, row_counts):
    """Each active row count captured once and replayed with poisoned scratch: bitwise equal to ``want[:rows]``, no
    allocation, the output tail untouched, under frozen kernel resolution."""
    for rows in row_counts:
        xc, wc, ic = x[:rows].contiguous(), w[:rows].contiguous(), ids[:rows].contiguous()
        eager = run(xc, wc, ic, b, buffers)
        assert_same_bits(eager, want[:rows], f"{label} rows={rows} eager")
        with kernel_resolution_guard(f"ws a8 slots rows={rows}"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_fitq2_slots_ws_a8(xc, wc, ic, b, buffers)
            for _ in range(2):
                poison(buffers)
                buffers.output.fill_(float("nan"))
                before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
                assert_same_bits(buffers.output[:rows], want[:rows], f"{label} rows={rows} replay")
                if rows < buffers.output.shape[0]:
                    assert torch.isnan(buffers.output[rows:]).all(), f"{label} rows={rows}: tail written"
        del graph


# --------------------------------------------------------------------------------------------- fixed set (5.1)
@pytest.mark.parametrize("set_name", list(SETS))
def test_ws8s_fixed_set_emulator(set_name, monkeypatch):
    """Every pattern of a set at the engine capacity (1024 rows) on its class binary, bf16 output: the emulator
    standard; every row equals its single-row run; active rows 17 / cap/2+2 / cap replay bitwise; N64-major gives the
    input-major bits; the permuted slot order gives the same bits."""
    x, ids, w = inputs(QWEN[0], 1_053_100 + sum(MARKERS[c] for c in SETS[set_name]))
    results = {}
    for pattern in patterns(set_name):
        codes, fc1, fc2 = make_layer(set_name, pattern)
        cls = ws8s_class_for([MARKERS[c] for c in codes])
        layer, (gate, up, down) = build_layer(QWEN, codes, fc1, fc2)
        label = f"{set_name} {pattern} class {cls} codes {codes}"
        launch, buffers = launch_for(cls, CAP, QWEN, out="bf16", **layer_kw(layer))
        b = bind(layer, launch)
        got = run(x, w, ids, b, buffers)
        assert torch.isfinite(got).all(), label
        emulator_check(layer, launch, buffers, b, gate, up, down, x, ids, w, got, label, monkeypatch)
        rows = range(CAP) if pattern == "split" else range(0, CAP, 37)
        for r, one in single_rows(x, ids, w, b, buffers, rows).items():
            assert_same_bits(one, got[r:r + 1], f"{label} row {r} alone")
        if pattern in ("split", "perm"):
            replay_rows(x, ids, w, b, buffers, got, label, (17, CAP // 2 + 2, CAP))
        n64, _ = build_layer(QWEN, codes, fc1, fc2, order="n64_major")
        launch64, buffers64 = launch_for(cls, CAP, QWEN, out="bf16", order="n64_major", **layer_kw(layer))
        assert_same_bits(run(x, w, ids, bind(n64, launch64), buffers64), got, f"{label} n64_major")
        results[pattern] = got
    base_pattern = "run2" if "run2" in results else "hi25"
    codes, fc1, fc2 = make_layer(set_name, base_pattern)
    pc, p1, p2 = make_layer(set_name, "perm")
    assert pc != codes and all(pc[p1[e]] == codes[fc1[e]] and pc[p2[e]] == codes[fc2[e]] for e in range(EXPERTS))
    assert_same_bits(results["perm"], results[base_pattern], f"{set_name}: permuted slot order")


@pytest.mark.parametrize("code", FLATS)
def test_ws8s_flat_code_emulator(code, monkeypatch):
    """F: every code alone (S = 1, absent slots 1..3 on the sentinel) at the engine capacity."""
    x, ids, w = inputs(QWEN[0], 1_053_150 + MARKERS[code])
    codes, fc1, fc2 = (code,), (0,) * EXPERTS, (0,) * EXPERTS
    cls = ws8s_class_for([MARKERS[code]])
    layer, (gate, up, down) = build_layer(QWEN, codes, fc1, fc2)
    launch, buffers = launch_for(cls, CAP, QWEN, out="bf16", **layer_kw(layer))
    b = bind(layer, launch)
    got = run(x, w, ids, b, buffers)
    emulator_check(layer, launch, buffers, b, gate, up, down, x, ids, w, got, f"flat {code}", monkeypatch)


@pytest.mark.parametrize(("shape", "set_name"), [(GLMF, "T1"), (GLMF, "T6"), (GLMF, "P:fq4+fq5")],
                         ids=["glmf-T1", "glmf-T6", "glmf-fq4+fq5"])
def test_ws8s_glmf_emulator(shape, set_name, monkeypatch):
    """GLM Flash geometry (H4096 I2048): the emulator standard and single rows on a sample."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    x, ids, w = inputs(shape[0], 1_053_500)
    layer, (gate, up, down) = build_layer(shape, codes, fc1, fc2)
    launch, buffers = launch_for(cls, CAP, shape, out="bf16", **layer_kw(layer))
    b = bind(layer, launch)
    got = run(x, w, ids, b, buffers)
    emulator_check(layer, launch, buffers, b, gate, up, down, x, ids, w, got, f"glmf {set_name}", monkeypatch)
    for r, one in single_rows(x, ids, w, b, buffers, range(0, CAP, 61)).items():
        assert_same_bits(one, got[r:r + 1], f"glmf {set_name} row {r} alone")


@pytest.mark.parametrize("set_name", ["T2", "T5"])
def test_ws8s_per_expert_suh_emulator(set_name, monkeypatch):
    """Per-expert SUH rows (no broadcast, no shared rotation): the emulator standard."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    x, ids, w = inputs(QWEN[0], 1_053_550)
    layer, (gate, up, down) = build_layer(QWEN, codes, fc1, fc2, bcast=False, shared=False)
    launch, buffers = launch_for(cls, CAP, QWEN, out="bf16", **layer_kw(layer))
    b = bind(layer, launch)
    got = run(x, w, ids, b, buffers)
    emulator_check(layer, launch, buffers, b, gate, up, down, x, ids, w, got, f"per-expert suh {set_name}",
                   monkeypatch)


def test_ws8s_sm120_generic_family_emulator(monkeypatch):
    """SM120 with the shared FC1 rotation runs the generic family (as the paired planner): the emulator standard."""
    if _spark():
        pytest.skip("SM121 runs the generic family in every test")
    codes, fc1, fc2 = make_layer("T5", "split")
    x, ids, w = inputs(QWEN[0], 1_053_560)
    layer, (gate, up, down) = build_layer(QWEN, codes, fc1, fc2, shared=True)
    launch, buffers = launch_for("M", CAP, QWEN, out="bf16", **layer_kw(layer))
    assert launch.slot_kernel == "generic"
    b = bind(layer, launch)
    got = run(x, w, ids, b, buffers)
    emulator_check(layer, launch, buffers, b, gate, up, down, x, ids, w, got, "sm120 generic T5", monkeypatch)


# --------------------------------------------------------------------------------------------- engine capacities
@pytest.mark.parametrize("set_name", ["T1", "T4", "T5", "T6", "P:fq4+fq5"])
def test_ws8s_engine_capacities(set_name):
    """Engine output dtype; capacity 4096 with active rows 2048 / 2752 / 4096 (captured and replayed) and capacity
    8192: every sampled row equals its single-row run, and the rows of a smaller capacity's run equal the larger one's
    (bits do not depend on the capacity or the active row count)."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    layer, _ = build_layer(QWEN, codes, fc1, fc2)
    x, ids, w = inputs(QWEN[0], 1_053_600, rows=8192)
    outs = {}
    for cap in (1024, 4096, 8192):
        launch, buffers = launch_for(cls, cap, QWEN, **layer_kw(layer))
        if cap >= 4096:
            # #1053 (d)'s hang: route blocks alone exceed the persistent grid's resident CTAs.
            assert launch.max_m_blocks > launch.blocks_per_sm * launch.sms, (launch.max_m_blocks, launch.sms)
        b = bind(layer, launch)
        got = run(x[:cap].contiguous(), w[:cap].contiguous(), ids[:cap].contiguous(), b, buffers)
        assert torch.isfinite(got).all()
        for r, one in single_rows(x, ids, w, b, buffers, range(0, cap, 97)).items():
            assert_same_bits(one, got[r:r + 1], f"{set_name} cap={cap} row {r} alone")
        if cap == 4096:
            replay_rows(x, ids, w, b, buffers, got, f"{set_name} cap={cap}", (2048, 2752, 4096))
        outs[cap] = (got, b.fitq_ws_a8_accum_shift, launch.fitq_ws_a8_accum_bits)
    for cap in (1024, 4096):
        small, big = outs[cap], outs[8192]
        if small[1:] == big[1:]:
            assert_same_bits(big[0][:cap], small[0], f"{set_name}: cap 8192 rows vs cap {cap}")


# --------------------------------------------------------------------------------------------- paired equality
def _paired_bind(layer, launch):
    """bench (f) ``legacy_bind``: tier counts E, stride E x 2, identity map, rotations replicated per tier copy; one
    code = the flat form [x, x] with tier 1 resident-empty."""
    E = len(layer.fc1)
    hidden, inter = int(layer.rotations.up_suh.shape[-1]), int(layer.full_rotations.intermediate.shape[1]) // (
        3 if layer.gated else 2)

    def with_(tier, **kw):
        return replace(tier, **kw) if is_dataclass(tier) else SimpleNamespace(**{**vars(tier), **kw})

    tiers = [with_(t, num_experts=E) for t in layer.tiers]
    if len(tiers) == 1:
        t0 = tiers[0]
        plane = (hidden // 16) * (inter // 16) * int(trellis_tile_u32(layer.codes[0]))
        empty = torch.empty(0, dtype=t0.w13_global_scale.dtype, device=t0.w13.device)
        tiers.append(with_(t0, w13=t0.w13.reshape(-1)[:plane], w2=t0.w2.reshape(-1)[:plane],
                           w13_global_scale=empty, w2_global_scale=empty))
    device = layer.descriptor.device
    mapping, descriptor = build_projection_tiered_maps(layer.fc1 if layer.gated else None, layer.fc1, layer.fc2,
                                                       tier_slots=(E, E), device=device)
    counts = tuple(layer.counts) + ((0, 0, 0),) * (2 - len(layer.counts))
    rot = layer.full_rotations

    def rep(t):
        return None if t is None else t.repeat(2, 1).contiguous()

    rotations = MixedTrellisRotations(intermediate=rep(rot.intermediate), gate_suh=layer.rotations.gate_suh,
                                      up_suh=layer.rotations.up_suh, down_svh=rep(rot.down_svh))
    if not layer.bcast:
        rotations = replace(rotations, gate_suh=rep(rot.gate_suh), up_suh=rep(rot.up_suh))
    return bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                              gate_experts=(counts[0][0], counts[1][0]), up_experts=(counts[0][1], counts[1][1]))


def _paired(layer, capacity, shape, **kw):
    opt = ws_options(shape, capacity, **kw)
    E = opt["route_num_experts"]
    markers = layer.codes if len(layer.codes) == 2 else layer.codes * 2
    seen = []
    real = mt.b12x_compile

    def rec(kernel, *a, **k):
        seen.append(kernel)
        return real(kernel, *a, **k)

    mt._CACHE.clear()
    mt.b12x_compile = rec
    try:
        launch = compile_mixed_trellis(**dict(opt, tier0_bits=markers[0], tier1_bits=markers[1], tier0_num_experts=E,
                                              tier1_num_experts=E))
    finally:
        mt.b12x_compile = real
    kernel = next(k for k in seen if hasattr(k, "ws_tiles"))
    buffers = make_mixed_trellis_buffers(launch, device=layer.descriptor.device, sms=opt["sms"])
    return launch, kernel, _paired_bind(layer, launch), buffers


def _same_family(slot_launch, paired_kernel) -> bool:
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8_sm120 import FitqMixedTrellisSM120WSA8Kernel

    if getattr(paired_kernel, "ws_m128_fc1", False) or getattr(paired_kernel, "ws_m128_fc2", False):
        return False
    paired_sm120 = isinstance(paired_kernel, FitqMixedTrellisSM120WSA8Kernel)
    return paired_sm120 == (slot_launch.slot_kernel == "sm120")


@pytest.mark.parametrize("pattern", ["hi25", "split", "one:lo", "one:hi"])
@pytest.mark.parametrize("pair", PAIRS, ids=[f"{a}+{b}" for a, b in PAIRS])
def test_ws8s_equals_paired_where_the_family_matches(pair, pattern):
    """A layer of <= 2 codes on its class binary vs the paired (flat for one code) program at the engine options and
    output dtype, capacity 1024: bitwise wherever the paired planner picks the slot binary's kernel family (same
    numerics, same per-slot shift); elsewhere (SM120 pairs the paired planner sends to the generic kernel) within the
    A8 metrics. The binding's shift equals the paired one."""
    set_name = f"P:{pair[0]}+{pair[1]}"
    lo_hi = by_bytes(pair)
    pat = {"one:lo": f"one:{lo_hi[0]}", "one:hi": f"one:{lo_hi[1]}"}.get(pattern, pattern)
    codes, fc1, fc2 = make_layer(set_name, pat)
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    layer, _ = build_layer(QWEN, codes, fc1, fc2)
    x, ids, w = inputs(QWEN[0], 1_053_700)
    launch, buffers = launch_for(cls, CAP, QWEN, **layer_kw(layer))
    b = bind(layer, launch)
    got = run(x, w, ids, b, buffers)
    p_launch, p_kernel, p_bind, p_buffers = _paired(layer, CAP, QWEN, **layer_kw(layer))
    p_buffers.output.fill_(float("nan"))
    want = run_bound_mixed_trellis(x, w, ids, p_bind, p_buffers).clone()
    torch.cuda.synchronize()
    label = f"{set_name} {pat} slot {launch.slot_kernel} vs paired {type(p_kernel).__name__}"
    assert int(b.fitq_ws_a8_accum_shift) == int(p_bind.fitq_ws_a8_accum_shift), label
    if _same_family(launch, p_kernel):
        assert_same_bits(got, want, label)
    else:
        rel_l2, cos, kl = q._a8_metrics(got, want)
        assert rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (label, rel_l2, cos, kl)


@pytest.mark.parametrize("set_name", ["P:fq2+fq3", "P:fq1p5+fq2", "P:fq4+fq5"])
def test_ws8s_ungated_equals_paired(set_name):
    """Ungated relu2 (gate row -1, gate counts 0, no broadcast) vs the paired program."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    layer, _ = build_layer(QWEN, codes, fc1, fc2, gated=False, bcast=False, shared=False)
    x, ids, w = inputs(QWEN[0], 1_053_750)
    launch, buffers = launch_for(cls, CAP, QWEN, **layer_kw(layer))
    got = run(x, w, ids, bind(layer, launch), buffers)
    p_launch, p_kernel, p_bind, p_buffers = _paired(layer, CAP, QWEN, **layer_kw(layer))
    want = run_bound_mixed_trellis(x, w, ids, p_bind, p_buffers).clone()
    torch.cuda.synchronize()
    label = f"ungated {set_name} slot {launch.slot_kernel} vs paired {type(p_kernel).__name__}"
    if _same_family(launch, p_kernel):
        assert_same_bits(got, want, label)
    else:
        rel_l2, cos, kl = q._a8_metrics(got, want)
        assert rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (label, rel_l2, cos, kl)


# --------------------------------------------------------------------------------------------- slot ABI invariances
def test_ws8s_layers_with_different_subsets_share_one_binary_in_one_graph():
    """Three layers of T5's class (four codes; its first and last code; one code) on one binary, replayed in one
    captured graph with their own buffers: each equals its eager run."""
    x, ids, w = inputs(QWEN[0], 1_053_300)
    specs = [make_layer("T5", "run2"), make_layer("T5", "subset"), make_layer("T5", "one:fq1p25")]
    assert all(set(c) <= set(WS8S_CLASSES["M"]) for c, _, _ in specs)
    launch, _ = launch_for("M", CAP, QWEN)
    device = x.device
    sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    runs, wants = [], []
    for codes, fc1, fc2 in specs:
        layer, _ = build_layer(QWEN, codes, fc1, fc2)
        b = bind(layer, launch)
        buffers = make_fitq2_slots_ws_a8_buffers(launch, device=device, sms=sms)
        wants.append(run(x, w, ids, b, buffers))
        runs.append((b, buffers))
    with kernel_resolution_guard("ws a8 slot layers in one graph"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for b, buffers in runs:
                run_fitq2_slots_ws_a8(x, w, ids, b, buffers)
        for _, buffers in runs:
            poison(buffers)
            buffers.output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
    for (b, buffers), want in zip(runs, wants):
        assert_same_bits(buffers.output, want, f"layer {b.codes} in a shared graph")


@pytest.mark.parametrize("set_name", ["T1", "P:fq1p5+fq2", "T4", "P:fq0p75+fq1p25"])
def test_ws8s_same_bits_on_every_class_holding_the_codes(set_name):
    """A layer's output does not depend on the class binary (menu, dispatch tree, ring depths) that runs it."""
    codes, fc1, fc2 = make_layer(set_name, "run2" if len(SETS[set_name]) > 2 else "hi75")
    own = ws8s_class_for([MARKERS[c] for c in codes])
    x, ids, w = inputs(QWEN[0], 1_053_400)
    layer, _ = build_layer(QWEN, codes, fc1, fc2)
    want = None
    for cls in ("L", "M", "H")[("L", "M", "H").index(own):]:
        launch, buffers = launch_for(cls, CAP, QWEN)
        got = run(x, w, ids, bind(layer, launch), buffers)
        if want is None:
            want = got
        assert_same_bits(got, want, f"{set_name} on class {cls}")


def test_ws8s_planner_entries():
    """``compile_mixed_trellis(tier_bits=[...], warp_specialized=True, activations='a8')`` and
    ``compile_fitq2_slots(...)`` reach the WS INT8 prefill planner: smallest class of the codes; fq5 is in H."""
    from b12x.moe._shared.kernels.w4a16.fitq2_slots import compile_fitq2_slots

    common = ws_options(QWEN, 64)
    for codes, cls in ((("fq1p25", "fq1p75", "fq2"), "L"), (("fq0p5", "fq1p25", "fq2", "fq3"), "M"),
                       (("fq1p75", "fq3", "fq6"), "H"), (("fq4", "fq5"), "H"), (("fq2p5",), "L")):
        launch = compile_mixed_trellis(tier_bits=[MARKERS[c] for c in codes], **common)
        assert launch.slot_class == cls and launch.path == "a8_prefill"
        assert launch.code_menu == tuple(MARKERS[c] for c in WS8S_CLASSES[cls])
        assert compile_fitq2_slots(tier_bits=[MARKERS[c] for c in codes], a8_decode=False, **common).slot_class == cls
    with pytest.raises(ValueError, match="1..4"):
        compile_mixed_trellis(tier_bits=[20050, 20075, 20100, 20125, 20150], **common)


_TRAP_CHILD = r"""
import sys, torch
from dataclasses import is_dataclass, replace
sys.path.insert(0, sys.argv[1])
from tests.moe import test_fitq2_slots_ws_a8 as t
codes, fc1, fc2 = t.make_layer("T1", "run2")
layer, _ = t.build_layer(t.QWEN, codes, fc1, fc2)
launch, buffers = t.launch_for("L", 64, t.QWEN)
b = t.bind(layer, launch)
x, ids, w = t.inputs(t.QWEN[0], 7, rows=64)
torch.cuda.synchronize()
bad = replace(b, codes=(9999,) + b.codes[1:])
try:
    t.run_fitq2_slots_ws_a8(x, w, ids, bad, buffers)
    torch.cuda.synchronize()
except Exception as e:
    print("TRAPPED", type(e).__name__, str(e)[:200])
    sys.exit(0)
print("NO TRAP")
sys.exit(1)
"""


def test_ws8s_dispatch_default_leaf_traps():
    """A slot code outside the class menu (bypassing bind validation) hits the dispatch tree's trap leaf: the launch
    fails instead of skipping work silently. Runs in a child process (the trap poisons the CUDA context)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run([sys.executable, "-c", _TRAP_CHILD, root], capture_output=True, text=True, timeout=900,
                          env=dict(os.environ, PYTHONPATH=root))
    assert proc.returncode == 0 and "TRAPPED" in proc.stdout, proc.stdout[-2000:] + proc.stderr[-3000:]


@pytest.mark.parametrize("rows", [2048, 2752, 4096])
@pytest.mark.parametrize("set_name", ["T1", "T5", "T6"])
def test_ws8s_repeat_under_load(set_name, rows):
    """Duel-kernel checklist item 4 at the checklist rows: ``B12X_LOWBIT_STRESS`` launches (default 2000) on a
    capacity-4096 program with hot L2 while a second stream runs another expert layer on the same card; every output
    equals the first, bit for bit."""
    n = int(os.environ.get("B12X_LOWBIT_STRESS", "2000"))
    codes, fc1, fc2 = make_layer(set_name, "split")
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    layer, _ = build_layer(QWEN, codes, fc1, fc2)
    launch, buffers = launch_for(cls, 4096, QWEN)
    b = bind(layer, launch)
    x, ids, w = inputs(QWEN[0], 1_053_900 + rows, rows=rows)
    lcodes, l1, l2 = make_layer("T6", "run2")
    load_layer, _ = build_layer(QWEN, lcodes, l1, l2)
    load_launch, _ = launch_for("H", 1024, QWEN)
    sms = int(torch.cuda.get_device_properties(x.device).multi_processor_count)
    load_buffers = make_fitq2_slots_ws_a8_buffers(load_launch, device=x.device, sms=sms)
    lb = bind(load_layer, load_launch)
    lx, lids, lw = inputs(QWEN[0], 1_053_990)
    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(main):
        first = run_fitq2_slots_ws_a8(x, w, ids, b, buffers).clone()
    torch.cuda.synchronize()
    assert torch.isfinite(first).all()
    bad = torch.zeros((), dtype=torch.int64, device=x.device)
    view = torch.int16 if first.dtype == torch.bfloat16 else torch.int32
    for _ in range(n):
        with torch.cuda.stream(side):
            run_fitq2_slots_ws_a8(lx, lw, lids, lb, load_buffers)
        with torch.cuda.stream(main):
            out = run_fitq2_slots_ws_a8(x, w, ids, b, buffers)
            bad += (out.view(view) != first.view(view)).any().to(torch.int64)
    torch.cuda.synchronize()
    assert int(bad) == 0, f"{set_name} rows={rows}: {int(bad)} of {n} launches differ from the first"


@pytest.mark.parametrize("cap", [64, 4096], ids=["m64", "m128"])
@pytest.mark.parametrize("set_name", ["T1", "P:fq4+fq5"])
def test_ws8s_skips_routes_outside_the_group(set_name, cap):
    """Routes below 0 and at or above the group's expert count add nothing, on both sides of the 64-routes-per-expert
    bound; a token, and a whole batch, without a local route gives zeros."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    layer, _ = build_layer(QWEN, codes, fc1, fc2)
    launch, buffers = launch_for(ws8s_class_for([MARKERS[c] for c in codes]), cap, QWEN, **layer_kw(layer))
    b = bind(layer, launch)
    x, ids, w = inputs(QWEN[0], 1_397_000, rows=cap)
    routes, local_w = group_routes(ids, w)
    got = run(x, w, routes, b, buffers)
    assert not bool(got[1].any()) and bool(got[0].any())
    assert_same_bits(got, run(x, local_w, ids, b, buffers), f"{set_name} cap={cap}: foreign routes")
    for foreign in (ids - EXPERTS, ids + EXPERTS):
        got = run(x, w, foreign, b, buffers)
        assert not bool(got.any()), f"{set_name} cap={cap}: a batch without a local route"
    assert_same_bits(run(x, w, routes, b, buffers), run(x, local_w, ids, b, buffers), f"{set_name}: after an empty one")


def test_ws8s_refuses_buffers_of_a_smaller_capacity():
    """The runtime contract refuses buffers made for a smaller capacity before any packing or launch."""
    codes, fc1, fc2 = make_layer("T1", "run2")
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    layer, _ = build_layer(QWEN, codes, fc1, fc2)
    x, ids, w = inputs(QWEN[0], 41, rows=16)
    launch_big, buffers_big = launch_for(cls, CAP, QWEN)
    _, buffers_small = launch_for(cls, 64, QWEN)
    b = bind(layer, launch_big)
    with pytest.raises((ValueError, RuntimeError)):
        run_fitq2_slots_ws_a8(x, w, ids, b, buffers_small)
    out = run(x, w, ids, b, buffers_big)
    assert bool(torch.isfinite(out).all())


@pytest.mark.parametrize(("set_name", "pattern"), [("P:fq1p5+fq2", "aligned"), ("P:fq1p5+fq2", "hi25"),
                                                   ("P:fq1p5+fq2", "split"), ("P:fq2+fq3", "split"),
                                                   ("P:fq0p5+fq1", "split"), ("P:fq4+fq5", "aligned")])
def test_ws8s_activations_equal_paired_where_the_family_matches(set_name, pattern):
    """The FC1 -> FC2 interface itself: every route's INT8 activations and block scales (and the output) of the slot
    binary equal the paired program's bit for bit where the paired planner picks the same kernel family, at 1024 rows
    in the engine options (bf16 output, the emulator tests' form). Separates kernel from emulator: a scale outside the
    emulator bound with slot == paired is the emulator's, not the slot path's."""
    codes, fc1, fc2 = make_layer(set_name, pattern)
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    layer, _ = build_layer(QWEN, codes, fc1, fc2)
    x, ids, w = inputs(QWEN[0], 1_053_100 + sum(MARKERS[c] for c in SETS[set_name]))
    launch, buffers = launch_for(cls, CAP, QWEN, out="bf16", **layer_kw(layer))
    got = run(x, w, ids, bind(layer, launch), buffers)
    p_launch, p_kernel, p_bind, p_buffers = _paired(layer, CAP, QWEN, out="bf16", **layer_kw(layer))
    poison(p_buffers)
    p_buffers.output.fill_(float("nan"))
    want = run_bound_mixed_trellis(x, w, ids, p_bind, p_buffers).clone()
    torch.cuda.synchronize()
    label = f"{set_name} {pattern} slot {launch.slot_kernel}/{cls} vs paired {type(p_kernel).__name__}"
    if not _same_family(launch, p_kernel):
        pytest.skip(f"{label}: different kernel families")
    inter, routes = QWEN[1], CAP * TOP_K
    stride = (inter + inter // 16 + 15) & ~15
    width = inter + (inter // 128) * 8

    def acts(buf):
        return buf.activated.view(torch.uint8).reshape(-1)[: routes * stride].reshape(routes, stride)[:, :width].cpu()

    a, b = acts(buffers), acts(p_buffers)
    bad_rows = (a != b).any(dim=1)
    assert not bool(bad_rows.any()), (
        f"{label}: {int(bad_rows.sum())} of {routes} routes' activations differ (q {int((a[:, :inter] != b[:, :inter]).sum())}"
        f" bytes, scale words {int((a[:, inter:] != b[:, inter:]).sum())} bytes)")
    assert_same_bits(got, want, f"{label} output")
