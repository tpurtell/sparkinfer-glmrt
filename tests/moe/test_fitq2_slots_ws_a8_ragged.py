"""#1537: ragged expert width on the WS INT8 prefill slots, on the GPU.

Every expert has its own intermediate width ``128 * n_blocks[e]`` (0 = no neuron on this rank). The rule under test:
an expert computes exactly what today's kernel computes for a layer of uniform width ``128 * n_blocks[e]``, with the
ragged layer's fixed-point shift. Three checks carry it:

- **today's program, bit for bit** (:func:`compare_uniform`): for every width that occurs, today's (``ragged=False``)
  program at that width runs the same batch on a uniform layer holding the same experts, with the ragged layer's
  shift. Every route of those experts must have the same INT8 activations and block scales, and every token that
  routes only such experts the same output. (Today's N64-major program gives the input-major bits, so the uniform
  programs are input-major and the ragged N64-major results are compared with the ragged input-major ones.)
- **the emulator standard** of ``test_fitq2_slots_ws_a8`` for tokens that mix widths (:func:`emulator`): the CPU
  emulator on the experts padded to the largest width with blocks that are exactly zero (which changes no bit of a
  live block; ``test_fitq2_slots_ws_a8_ragged_cpu.py`` shows it on the CPU). FC1 within the emulator's rcp/ex2
  budget, FC2 bit for bit from the GPU's own activations. Ungated layers have no FC1 emulator: FC2 only.
- **nothing is stored beyond a width** (:func:`assert_dead_regions_untouched`): the activation rows are filled with
  0x5A before a run; the bytes of every block an expert does not have, and whole rows of experts without a block,
  must still hold 0x5A. (Not 0xFF: a warp that wrongly stored the half of a tile that does not exist would write
  the low byte of a NaN there, which is 0xFF.)

Covered: all widths at the maximum (today's storage bytes and today's bits); random widths with 0, 1 and the
maximum; every code of M and X with every weight region and row-scale table ending at an unmapped page (memcheck does
not see ``cp.async`` reads, #1131); both tile orders; gated and ungated; uneven TP shares; one expert in every row
at the capacity; single rows; captured graphs replayed with new routes; tokens whose experts all have no block
(exactly +0.0) and tokens that gain an expert without a block (no bit changes).

``STATS`` counts what each check compared; the last test prints it and fails if a check never ran.
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16.fitq2_routed import fitq2_stage_routed_words, restage_fitq2_expert_n64_major
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8 import WS8S_CLASSES, ws8s_class_for
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8_host import (
    bind_fitq2_slots_ws_a8,
    compile_fitq2_slots_ws_a8,
    make_fitq2_slots_ws_a8_buffers,
    run_fitq2_slots_ws_a8,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    _mixed_trellis_tier_pointers,
    fitq_row_scale_table,
)
from b12x.moe._shared.trellis_codebooks import FITQ, trellis_tile_u32
from tests.moe import test_fitq2_slots_ws_a8 as t
from tests.moe import test_fitq_q_routed_experts as q
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

t.MARKERS.setdefault("fq5p5", 10355)        # the prefill test table lacks one row-sum code of class X
MARKERS = t.MARKERS
EXPERTS, TOP_K, CAP = t.EXPERTS, t.TOP_K, t.CAP
SMALL = t.QWEN                               # Qwen4 MoE: H2048, up to 4 blocks, gated
NANO = (768, 2048)                           # NemoChonk Nano: H768, up to 16 blocks, ungated
NANO_CODES = ("fq2p5", "fq3p5")
NANO_WIDTHS = (0, 1, 2, 5, 16)               # the widths of the wide ungated layers (one uniform program each)
ROWS = 256
POISON = 0x5A                                # fill of the activation rows before a run (see the module docstring)
STATS: Counter = Counter()
NO_UNIFORM: dict = {}


def _device():
    return torch.device("cuda", torch.cuda.current_device())


def tp_local_blocks(n_e: int, e: int, r: int, tp: int) -> int:
    """FORMAT-3b section 4: whole blocks, rank ``r`` holds one more if ``(r - e) mod TP < n_e mod TP``."""
    return n_e // tp + (1 if (r - e) % tp < n_e % tp else 0)


def random_blocks(max_blocks: int, seed: int, values=None) -> list[int]:
    """Random counts (out of ``values`` if given) that always contain 0, 1 and the maximum."""
    gen = torch.Generator().manual_seed(seed)
    values = list(range(max_blocks + 1)) if values is None else list(values)
    n = [values[i] for i in torch.randint(0, len(values), (EXPERTS,), generator=gen).tolist()]
    for i, v in zip(torch.randperm(EXPERTS, generator=gen)[:3].tolist(), (0, 1, max_blocks)):
        n[i] = v
    return n


def suh_rows(hidden: int):
    """The layer's one gate and one up SUH row (the engine's broadcast form), the same for every width."""
    gen = torch.Generator().manual_seed(1_537_000 + hidden)
    s = (torch.randint(0, 2, (2, hidden), generator=gen) * 2 - 1).to(torch.float16).to(_device())
    return s[0].contiguous(), s[1].contiguous()


def _stage(p, marker: int, order: str) -> torch.Tensor:
    """One projection's tiles as the kernels read them: staged words, then the tile order."""
    words = fitq2_stage_routed_words(p.trellis.contiguous().view(torch.int32)[None], base.CODES[marker]).contiguous()
    if order == "n64_major":
        words = restage_fitq2_expert_n64_major(words)
    return words.reshape(-1)


def _dummy(kk: int, nn: int, code: str):
    """A projection that is never compared (an expert of another width in a uniform comparison layer)."""
    device = _device()
    return SimpleNamespace(
        trellis=torch.zeros((kk // 16, nn // 16, 2 * int(trellis_tile_u32(MARKERS[code]))), dtype=torch.int16,
                            device=device),
        srow=torch.ones(nn, dtype=torch.float32, device=device), suh=torch.ones(kk, dtype=torch.float16, device=device),
        svh=torch.ones(nn, dtype=torch.float16, device=device))


def build_ragged_layer(shape, codes, fc1, fc2, n_blocks, *, gated=True, order="input_major", arena=None, real=None,
                       uniform_stubs=False, seed=0):
    """The ragged slot form of one layer plus its experts' projections (dicts by expert; none for a count of 0).

    ``arena``: a ``VmmGuardArena``; every weight region and every row-scale table that binds in place then ends at an
    unmapped page (:func:`guard_bound_tables` does the same for the tables the binding copies). ``real``: the
    experts that get their test projection (the others zero weights, for uniform comparison layers);
    ``uniform_stubs``: a region without an expert is one plane, as today's uniform binding wants it."""
    device = _device()
    hidden, imax = shape[:2]
    E, k = len(fc1), len(codes)
    width = [128 * int(n) for n in n_blocks]
    g_row, u_row = suh_rows(hidden)
    shared = t._spark() and gated

    def proj(kk, nn, code, role, e):
        if real is not None and e not in real:
            return _dummy(kk, nn, code)
        return t._proj(kk, nn, code, role + 10 * seed, e, torch.float32)

    live = [e for e in range(E) if width[e]]
    gate = {e: proj(hidden, width[e], codes[fc1[e]], 0, e) for e in live} if gated else None
    up = {e: proj(hidden, width[e], codes[fc1[e]], 1, e) for e in live}
    down = {e: proj(width[e], hidden, codes[fc2[e]], 2, e) for e in live}
    # Kernel tables at stride I_max; entries beyond an expert's width are NaN (a use of one would show).
    cols = 3 if gated else 2
    inter = torch.full((E, cols * imax), float("nan"), dtype=torch.float16, device=device)
    down_svh = torch.ones((E, hidden), dtype=torch.float16, device=device)
    for e in live:
        for c, part in enumerate(([gate[e].svh] if gated else []) + [up[e].svh, down[e].suh]):
            inter[e, c * imax: c * imax + width[e]] = part
        down_svh[e] = down[e].svh
    rotations = MixedTrellisRotations(
        intermediate=inter.contiguous(), gate_suh=g_row[None].contiguous() if gated else None,
        up_suh=(g_row if shared else u_row)[None].contiguous(), down_svh=down_svh.contiguous())

    def region(parts, marker, plane_k, plane_n):
        if not parts:
            stub = (plane_k // 16) * (plane_n // 16) * int(trellis_tile_u32(marker)) if uniform_stubs else 4
            return torch.zeros(stub, dtype=torch.int32, device=device)
        data = torch.cat(parts).contiguous()
        if arena is not None:
            data, _ = arena.wrap_tensor(data, align=16)
        return data

    dummy = torch.zeros(4, dtype=torch.uint8, device=device)
    tiers, counts = [], []
    for s, code in enumerate(codes):
        marker = MARKERS[code]
        f1 = [e for e in range(E) if fc1[e] == s]
        f2 = [e for e in range(E) if fc2[e] == s]
        w13 = ([_stage(gate[e], marker, order) for e in f1 if width[e]] if gated else []) + [
            _stage(up[e], marker, order) for e in f1 if width[e]]
        w2 = [_stage(down[e], marker, order) for e in f2 if width[e]]
        s13 = ([gate[e].srow for e in f1 if width[e]] if gated else []) + [up[e].srow for e in f1 if width[e]]
        # FC2 row scales: H per down expert, also for an expert without a block (never read then).
        s2 = [down[e].srow if width[e] else torch.full((hidden,), float("nan"), device=device) for e in f2]
        g13 = fitq_row_scale_table(s13, device=device)
        g2 = fitq_row_scale_table(s2, device=device)
        if arena is not None and marker in (4, 1046):      # the other codes are copied behind a unit header at bind
            g13 = arena.wrap_tensor(g13, align=16)[0] if g13.numel() else g13
            g2 = arena.wrap_tensor(g2, align=16)[0] if g2.numel() else g2
        tiers.append(SimpleNamespace(
            num_experts=max(len(f1), 1), trellis_codebook=FITQ, tile_order=order,
            w13=region(w13, marker, hidden, imax), w2=region(w2, marker, imax, hidden), w13_scale=dummy,
            w2_scale=dummy, w13_global_scale=g13, w2_global_scale=g2))
        counts.append((len(f1) if gated else 0, len(f1), len(f2)))
    layer = SimpleNamespace(
        tiers=tuple(tiers), codes=tuple(MARKERS[c] for c in codes), code_names=tuple(codes), counts=tuple(counts),
        descriptor=torch.tensor(t.slot_descriptor(k, fc1, fc2, gated), dtype=torch.int32, device=device),
        mapping=torch.arange(E, dtype=torch.int32, device=device), rotations=rotations,
        n_blocks=[int(n) for n in n_blocks], fc1=tuple(fc1), fc2=tuple(fc2), gated=gated, order=order,
        shape=tuple(shape[:2]), seed=seed, guarded=arena)
    return layer, (gate, up, down)


_LAUNCH: dict = {}


def launch_for(cls, shape, *, ragged=True, order="input_major", gated=True, cap=CAP):
    key = (cls, tuple(shape[:2]), ragged, order, gated, cap)
    if key not in _LAUNCH:
        opt = t.ws_options(shape[:2], cap, gated=gated, order=order, out="bf16")
        launch = compile_fitq2_slots_ws_a8(slot_class=cls, **opt, **({"ragged": True} if ragged else {}))
        assert launch.slot_class == cls and launch.path == "a8_prefill" and bool(launch.ragged) == ragged
        _LAUNCH[key] = (launch, make_fitq2_slots_ws_a8_buffers(launch, device=_device(), sms=opt["sms"]))
    return _LAUNCH[key]


def guard_bound_tables(b, arena):
    """Move the row-scale tables the binding copied (unit header + rows) so that each ends at an unmapped page."""
    tiers, pointers = list(b.tiers), list(b.tier_pointers)
    for s in range(b.k):
        if int(b.codes[s]) in (4, 1046):
            continue
        tier = copy.copy(tiers[s])
        for name in ("w13_global_scale", "w2_global_scale"):
            table = getattr(tier, name)
            whole = table._base
            assert whole is not None and int(table.data_ptr()) - int(whole.data_ptr()) == 16, name
            wrapped, _ = arena.wrap_tensor(whole.contiguous(), align=16)
            setattr(tier, name, wrapped[4:4 + table.numel()] if table.numel() else wrapped[4:])
            STATS["row-scale tables behind a unit header that end at an unmapped page"] += 1
        tiers[s] = tier
        pointers[s] = _mixed_trellis_tier_pointers(tier, q_headers=True)
    return replace(b, tiers=tuple(tiers), tier_pointers=tuple(pointers))


def bind(layer, launch):
    kw = {"n_blocks": layer.n_blocks} if launch.ragged else {}
    b = bind_fitq2_slots_ws_a8(layer.tiers, layer.codes, layer.mapping, layer.descriptor, layer.rotations, launch,
                               counts=layer.counts, **kw)
    return guard_bound_tables(b, layer.guarded) if layer.guarded is not None else b


def run(x, w, ids, b, buffers):
    """``t.run`` with the activation rows filled with :data:`POISON`."""
    t.poison(buffers)
    buffers.activated.view(torch.uint8).fill_(POISON)
    buffers.output.fill_(float("nan"))
    return t.run(x, w, ids, b, buffers, fresh=False)


def act_rows(buffers, launch, m: int) -> torch.Tensor:
    """The FC1 result per route: ``[I]`` INT8 activations, then 8 bytes per 128-block (its scale first)."""
    inter = launch.intermediate_size
    row_bytes = (inter + inter // 16 + 15) & ~15
    return buffers.activated.view(torch.uint8).reshape(-1)[: m * launch.top_k * row_bytes].reshape(-1, row_bytes)


def route_blocks(layer, ids) -> torch.Tensor:
    """Blocks of every route's expert (0 for a route of another group)."""
    n = torch.tensor(layer.n_blocks + [0], device=ids.device)
    return n[ids.reshape(-1).clamp(min=-1).long()]


def dead_masks(layer, launch, ids):
    imax = launch.intermediate_size
    rn = route_blocks(layer, ids)
    dead_q = (torch.arange(imax, device=ids.device) // 128)[None, :] >= rn[:, None]
    dead_sc = torch.arange(imax // 128, device=ids.device)[None, :] >= rn[:, None]
    return dead_q, dead_sc


def assert_dead_regions_untouched(layer, launch, act, ids, label):
    imax, nb = launch.intermediate_size, launch.intermediate_size // 128
    dead_q, dead_sc = dead_masks(layer, launch, ids)
    bad_q = int((act[:, :imax][dead_q] != POISON).sum())
    assert bad_q == 0, f"{label}: {bad_q} activation bytes written beyond an expert's width"
    sc = act[:, imax: imax + 8 * nb].reshape(-1, nb, 8)
    bad_sc = int((sc[dead_sc] != POISON).sum())
    assert bad_sc == 0, f"{label}: {bad_sc} block-scale bytes written beyond an expert's width"
    STATS["blocks beyond a width found untouched"] += int(dead_sc.sum())


def compare_uniform(layer, cls, x, ids, w, got, act, b, label):
    """Today's program at each width that occurs, on a uniform layer with the same experts and this layer's shift."""
    hidden, imax = layer.shape
    m, route_e = int(x.shape[0]), ids.reshape(-1)
    for c in sorted(set(layer.n_blocks) - {0}):
        members = [e for e in range(EXPERTS) if layer.n_blocks[e] == c]
        member_t = torch.tensor(members, device=ids.device, dtype=ids.dtype)
        routes = torch.isin(route_e, member_t)
        if not bool(routes.any()):
            continue
        shape_c = (hidden, 128 * c)
        if (cls, shape_c, layer.gated) not in NO_UNIFORM:
            try:
                launch_for(cls, shape_c, ragged=False, gated=layer.gated)
            except (ValueError, NotImplementedError) as exc:
                NO_UNIFORM[(cls, shape_c, layer.gated)] = f"{type(exc).__name__}: {str(exc)[:300]}"
        if (cls, shape_c, layer.gated) in NO_UNIFORM:
            STATS[f"widths without a uniform program today ({c} blocks)"] += 1
            continue
        uni, _ = build_ragged_layer(shape_c, layer.code_names, layer.fc1, layer.fc2, [c] * EXPERTS, gated=layer.gated,
                                    real=set(members), uniform_stubs=True, seed=layer.seed)
        launch_u, buffers_u = launch_for(cls, shape_c, ragged=False, gated=layer.gated)
        b_u = replace(bind(uni, launch_u), fitq_ws_a8_accum_shift=b.fitq_ws_a8_accum_shift)
        got_u = t.run(x, w, ids, b_u, buffers_u)
        act_u = act_rows(buffers_u, launch_u, m)
        ic = 128 * c
        diff = int((act[routes, :ic] != act_u[routes, :ic]).sum())
        assert diff == 0, f"{label}: {diff} INT8 activations of {c}-block experts differ from today's program"
        diff = int((act[routes, imax: imax + 8 * c] != act_u[routes, ic: ic + 8 * c]).sum())
        assert diff == 0, f"{label}: {diff} block-scale bytes of {c}-block experts differ from today's program"
        STATS["routes with today's activation bits"] += int(routes.sum())
        mine = torch.isin(ids, member_t)
        pure = (mine | (ids < 0)).all(dim=1) & mine.any(dim=1)
        if bool(pure.any()):
            t.assert_same_bits(got[pure], got_u[pure], f"{label}: tokens on {c}-block experts only vs today's program")
            STATS["tokens with today's output bits"] += int(pure.sum())


def _padded(p, role: int, code: str, hidden: int, imax: int, suh):
    """An expert's projection at the largest width, the blocks it does not have exactly zero. ``p=None``: no block."""
    words = 2 * int(trellis_tile_u32(MARKERS[code]))
    if role == 2:                                        # down [I, H]
        trellis = torch.zeros((imax // 16, hidden // 16, words), dtype=torch.int16)
        srow, svh = torch.zeros(hidden, dtype=torch.float32), torch.ones(hidden, dtype=torch.float16)
        rot = torch.zeros(imax, dtype=torch.float16)     # down SUH: 0 beyond the width, so those activations are 0
        if p is not None:
            trellis[: p.trellis.shape[0]] = p.trellis.cpu()
            srow, svh = p.srow.cpu(), p.svh.cpu()
            rot[: p.suh.numel()] = p.suh.cpu()
        return dict(trellis=trellis, srow=srow, suh=rot, svh=svh)
    trellis = torch.zeros((hidden // 16, imax // 16, words), dtype=torch.int16)
    srow, svh = torch.zeros(imax, dtype=torch.float32), torch.zeros(imax, dtype=torch.float16)
    if p is not None:
        assert p.trellis.shape[2] == words
        trellis[:, : p.trellis.shape[1]] = p.trellis.cpu()
        srow[: p.srow.numel()] = p.srow.cpu()
        svh[: p.svh.numel()] = p.svh.cpu()
    return dict(trellis=trellis, srow=srow, suh=suh.cpu(), svh=svh)


def _masked_act(layer, launch, act, ids):
    """The GPU's activation rows with the blocks an expert does not have set to 0 (the kernel leaves them alone)."""
    imax, nb = launch.intermediate_size, launch.intermediate_size // 128
    dead_q, dead_sc = dead_masks(layer, launch, ids)
    out = act.clone()
    out[:, :imax][dead_q] = 0
    sc = out[:, imax: imax + 8 * nb].reshape(-1, nb, 8)
    sc[dead_sc] = 0
    return out.cpu()


def emulator(layer, parts, launch, b, x, ids, w, got, act, label, monkeypatch):
    """The emulator standard on the padded experts (gated layers); FC2 from the GPU activations alone (ungated)."""
    gate, up, down = parts
    hidden, imax = layer.shape
    g_row, u_row = suh_rows(hidden)
    codes, k = layer.code_names, launch.kernel
    pad = lambda d, role, slots, suh: [  # noqa: E731
        _padded(d.get(e), role, codes[slots[e]], hidden, imax, suh) for e in range(EXPERTS)]
    up_p, down_p = pad(up, 1, layer.fc1, u_row), pad(down, 2, layer.fc2, g_row)
    masked = _masked_act(layer, launch, act, ids)
    common = dict(broadcast_suh=True, accum_shift=int(b.fitq_ws_a8_accum_shift),
                  accum_bits=int(launch.fitq_ws_a8_accum_bits))
    if layer.gated:
        gate_mode = "fp16" if getattr(k, "ws_fp16_gate", False) else "s10"
        rot16 = bool(launch.fitq_ws_a8_shared_rotation) or not bool(launch.fitq_ws_a8_prerotate)
        record = dict(
            label=f"{label} {type(k).__name__} gate={gate_mode} rot16={rot16}", act=masked, got=got.cpu(), x=x.cpu(),
            ids=ids.cpu(), w=w.cpu(), gate=pad(gate, 0, layer.fc1, g_row), up=up_p, down=down_p, fc1=layer.fc1,
            fc2=layer.fc2, codes=tuple(int(c) for c in b.codes[:b.k]), inter=int(imax), top_k=int(launch.top_k),
            kw=dict(common, gate_mode=gate_mode, rot16_mode=rot16, post_clamp=launch.activation == "silu_post_clamp",
                    swiglu_limit=float(k.driver.swiglu_limit) or None))
        t.emulator_compare(record, monkeypatch)
        STATS["batches on the emulator standard (FC1 and FC2)"] += 1
        return
    for name, tiers in (("GATE_TIERS", layer.fc1), ("UP_TIERS", layer.fc1), ("DOWN_TIERS", layer.fc2)):
        monkeypatch.setattr(base, name, tiers)
    rows = masked.numpy()
    gpu_q = rows[:, :imax].view(np.int8)
    gpu_sc = rows[:, imax: imax + (imax // 128) * 8].copy().view(np.float32)[:, 0::2]
    ns = lambda ps: [SimpleNamespace(**p) for p in ps]  # noqa: E731
    with np.errstate(all="ignore"):                      # the FC1 pass runs on the up weights and is thrown away
        _, _, fc2_out = q._emulate_fitq2_ws_a8_cpu(
            x.cpu(), ids.cpu(), w.cpu(), ns(up_p), ns(up_p), ns(down_p), tuple(int(c) for c in b.codes[:b.k]),
            gate_mode="fp16", rot16_mode=True, act_override=(gpu_q, gpu_sc), output_dtype=got.dtype, **common)
    diff = int((got.cpu().view(torch.int16) != fc2_out.view(torch.int16)).sum())
    assert diff == 0, f"{label}: FC2 from the GPU activations: {diff} outputs differ"
    STATS["batches with FC2 bitwise from the GPU activations (ungated)"] += 1


def routes_for(layer, seed: int, rows: int = ROWS):
    """A random batch in which every fourth token routes experts of one width only (its other routes belong to
    another expert group), so that whole tokens compare with today's program."""
    x, ids, w = t.inputs(layer.shape[0], seed, rows=rows)
    by: dict = {}
    for e, n in enumerate(layer.n_blocks):
        if n:
            by.setdefault(n, []).append(e)
    widths = sorted(by)
    for i, r in enumerate(range(0, rows, 4)):
        members = by[widths[i % len(widths)]]
        gen = torch.Generator().manual_seed(seed + r)
        pick = [members[j] for j in torch.randperm(len(members), generator=gen).tolist()][:TOP_K]
        ids[r] = torch.tensor(pick + [-(j + 1) for j in range(TOP_K - len(pick))], dtype=ids.dtype)
    return x, ids, w


def check(layer, parts, cls, x, ids, w, label, monkeypatch, *, uniform=True, emulate=True):
    launch, buffers = launch_for(cls, layer.shape, order=layer.order, gated=layer.gated)
    b = bind(layer, launch)
    got = run(x, w, ids, b, buffers)
    act = act_rows(buffers, launch, int(x.shape[0])).clone()
    assert torch.isfinite(got.float()).all(), f"{label}: not finite"
    assert_dead_regions_untouched(layer, launch, act, ids, label)
    if uniform:
        compare_uniform(layer, cls, x, ids, w, got, act, b, label)
    if emulate:
        emulator(layer, parts, launch, b, x, ids, w, got, act, label, monkeypatch)
    return SimpleNamespace(got=got, act=act, b=b, launch=launch, buffers=buffers)


def nano_layer():
    return NANO_CODES, tuple(e % 2 for e in range(EXPERTS)), tuple((e // 2) % 2 for e in range(EXPERTS))


# ------------------------------------------------------------------------------------------------------ tests
@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize(("shape", "gated"), [(SMALL, True), (NANO, False)], ids=["qwen4_gated", "nano_ungated"])
def test_full_width_gives_todays_bytes_shift_and_bits(shape, gated, order):
    """Every width at the maximum: today's storage bytes, today's shift, and the bits of today's program for the
    output and for every activation byte, at several row counts."""
    codes, fc1, fc2 = t.make_layer("T5", "run2") if gated else nano_layer()
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    old, _ = t.build_layer(shape, codes, fc1, fc2, gated=gated, order=order)
    new, _ = build_ragged_layer(shape, codes, fc1, fc2, [shape[1] // 128] * EXPERTS, gated=gated, order=order)
    for s, (a, b) in enumerate(zip(old.tiers, new.tiers)):
        for name in ("w13", "w2", "w13_global_scale", "w2_global_scale"):
            if old.counts[s][1 if name.startswith("w13") else 2]:
                assert torch.equal(getattr(a, name).reshape(-1), getattr(b, name).reshape(-1)), \
                    f"slot {s} {name}: the ragged storage is not today's"
    assert torch.equal(old.rotations.intermediate.reshape(-1), new.rotations.intermediate.reshape(-1))
    assert torch.equal(old.rotations.down_svh.reshape(-1), new.rotations.down_svh.reshape(-1))
    old.rotations = replace(old.rotations, gate_suh=new.rotations.gate_suh, up_suh=new.rotations.up_suh)
    old.guarded = None
    launch_o, buffers_o = launch_for(cls, shape, ragged=False, order=order, gated=gated)
    launch_n, buffers_n = launch_for(cls, shape, order=order, gated=gated)
    b_o = bind_fitq2_slots_ws_a8(old.tiers, old.codes, old.mapping, old.descriptor, old.rotations, launch_o,
                                 counts=old.counts)
    b_n = bind(new, launch_n)
    assert b_n.fitq_ws_a8_accum_shift == b_o.fitq_ws_a8_accum_shift
    assert b_n.w2_fitq_scale_bound == b_o.w2_fitq_scale_bound
    x, ids, w = t.inputs(shape[0], 1_537_100)
    for rows in (CAP, 1, 17, 300):
        xr, idr, wr = x[:rows].contiguous(), ids[:rows].contiguous(), w[:rows].contiguous()
        got_o = t.run(xr, wr, idr, b_o, buffers_o)
        got_n = t.run(xr, wr, idr, b_n, buffers_n)
        t.assert_same_bits(got_n, got_o, f"full width {order} rows={rows}: ragged program vs today's program")
        assert torch.equal(act_rows(buffers_n, launch_n, rows), act_rows(buffers_o, launch_o, rows)), \
            f"full width {order} rows={rows}: activation bytes"
        STATS["full-width runs with today's bits"] += 1


@pytest.mark.parametrize("set_name", ["T5", "T6", "P:fq4+fq5"])
def test_random_widths_both_orders(set_name, monkeypatch):
    """Random widths with 0, 1 and the maximum: today's program per width, the emulator, three row counts replayed
    from captured graphs, and N64-major with the input-major bits."""
    codes, fc1, fc2 = t.make_layer(set_name, "split")
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    n = random_blocks(SMALL[1] // 128, 1_537_200 + len(codes))
    layer, parts = build_ragged_layer(SMALL, codes, fc1, fc2, n)
    x, ids, w = routes_for(layer, 1_537_201)
    label = f"{set_name} class {cls} widths {n}"
    r = check(layer, parts, cls, x, ids, w, label, monkeypatch)
    t.replay_rows(x, ids, w, r.b, r.buffers, r.got, label, (17, ROWS // 2 + 2, ROWS))
    layer64, parts64 = build_ragged_layer(SMALL, codes, fc1, fc2, n, order="n64_major")
    r64 = check(layer64, parts64, cls, x, ids, w, f"{label} n64_major", monkeypatch, uniform=False, emulate=False)
    t.assert_same_bits(r64.got, r.got, f"{label}: n64_major vs input_major")
    assert torch.equal(r64.act, r.act), f"{label}: n64_major activation bytes"
    STATS["n64_major batches with the input_major bits"] += 1


@pytest.mark.parametrize("blocks", ["random", "equal_5", "equal_1", "odd"])
def test_wide_ungated_layer(blocks, monkeypatch):
    """NemoChonk Nano (ungated, up to 16 blocks): FC1 against today's program per width, FC2 bitwise from the GPU
    activations, both tile orders."""
    codes, fc1, fc2 = nano_layer()
    mb = NANO[1] // 128
    n = {"random": random_blocks(mb, 1_537_300, NANO_WIDTHS), "equal_5": [5] * EXPERTS, "equal_1": [1] * EXPERTS,
         "odd": [(1, 5)[e % 2] for e in range(EXPERTS)]}[blocks]
    layer, parts = build_ragged_layer(NANO, codes, fc1, fc2, n, gated=False)
    x, ids, w = routes_for(layer, 1_537_301, rows=64)
    r = check(layer, parts, "M", x, ids, w, f"nano {blocks}", monkeypatch)
    layer64, parts64 = build_ragged_layer(NANO, codes, fc1, fc2, n, gated=False, order="n64_major")
    r64 = check(layer64, parts64, "M", x, ids, w, f"nano {blocks} n64_major", monkeypatch, uniform=False,
                emulate=False)
    t.assert_same_bits(r64.got, r.got, f"nano {blocks}: n64_major vs input_major")
    assert torch.equal(r64.act, r.act), f"nano {blocks}: n64_major activation bytes"
    STATS["n64_major batches with the input_major bits"] += 1


def _code_groups(slot_class):
    codes = WS8S_CLASSES[slot_class] if slot_class == "M" else tuple(
        c for c in WS8S_CLASSES["X"] if c not in WS8S_CLASSES["M"])
    return [codes[i:i + 4] for i in range(0, len(codes), 4)]


@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize("slot_class", ["M", "X"])
def test_every_code_with_regions_that_end_at_an_unmapped_page(slot_class, order, monkeypatch):
    """Every code of the class (four per layer, on both projections), every weight region and every row-scale table
    ending at an unmapped page; the last experts of every region once have one block, once the maximum, once none."""
    from tests.test_fitq2_routed_a8_decode_guard_pages import VmmGuardArena

    mb = SMALL[1] // 128
    for g, codes in enumerate(_code_groups(slot_class)):
        codes = t.by_bytes(codes)
        k = len(codes)
        fc1 = tuple(e % k for e in range(EXPERTS))
        fc2 = tuple((e // 2 + 1) % k for e in range(EXPERTS))
        for tail in (1, mb, 0):
            n = random_blocks(mb, 1_537_400 + 10 * g + tail)
            n[-8:] = [tail] * 8                          # the last experts of every slot's regions, FC1 and FC2
            n[0], n[1], n[2] = mb, 3, 1
            arena = VmmGuardArena()
            try:
                layer, parts = build_ragged_layer(SMALL, codes, fc1, fc2, n, order=order, arena=arena)
                x, ids, w = routes_for(layer, 1_537_401 + g, rows=128)
                first = tail == 1 and order == "input_major"
                check(layer, parts, slot_class, x, ids, w, f"{codes} on {slot_class} {order} tail={tail}",
                      monkeypatch, uniform=order == "input_major", emulate=first or order == "n64_major" and tail == mb)
                STATS[f"guarded layers ({order})"] += 1
            finally:
                torch.cuda.synchronize()
                arena.close()


@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize(("shape", "gated"), [(SMALL, True), (NANO, False)], ids=["qwen4_gated", "nano_ungated"])
def test_low_and_top_codes_in_one_layer_with_different_widths(shape, gated, order, monkeypatch):
    """One class X layer that mixes fq2p5 with the three widest codes (fq5 and fq5p5: the ``u8`` multiply with the
    row-sum correction; fq6: 48-word tiles), every code on both projections and at several widths: the emulator
    standard for FC1 and FC2 and, gated with input-major tiles, today's program per width."""
    codes = t.by_bytes(("fq2p5", "fq5", "fq5p5", "fq6"))
    assert len(codes) == 4
    fc1 = tuple(e % 4 for e in range(EXPERTS))
    fc2 = tuple((e // 2 + 1) % 4 for e in range(EXPERTS))
    mb = shape[1] // 128
    n = random_blocks(mb, 1_539_000) if gated else random_blocks(mb, 1_539_000, NANO_WIDTHS)
    for c in range(4):                                   # every code: the maximum, one block and one more width
        mine = [e for e in range(EXPERTS) if fc1[e] == c]
        n[mine[0]], n[mine[1]], n[mine[2]] = mb, 1, 3
    layer, parts = build_ragged_layer(shape, codes, fc1, fc2, n, gated=gated, order=order)
    x, ids, w = routes_for(layer, 1_539_001, rows=128 if gated else 64)
    check(layer, parts, "X", x, ids, w, f"fq2p5+fq5+fq5p5+fq6 gated={gated} {order} widths {n}", monkeypatch,
          uniform=gated and order == "input_major", emulate=True)
    STATS["layers mixing fq2p5, fq5, fq5p5 and fq6"] += 1


@pytest.mark.parametrize("order", t.ORDERS)
def test_one_expert_in_every_row_at_the_capacity(order, monkeypatch):
    """One 3-block expert routed by all 1024 rows (16 route blocks, every FC1 tile of it a half tile): today's
    program on all of them; rows alone; and its result with other experts beside it."""
    codes, fc1, fc2 = t.make_layer("T1", "run2")
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    n = random_blocks(SMALL[1] // 128, 1_537_500)
    n[3] = 3
    layer, parts = build_ragged_layer(SMALL, codes, fc1, fc2, n, order=order)
    x, ids, w = t.inputs(SMALL[0], 1_537_501)
    ids[:, 0] = 3
    for r in range(ids.shape[0]):                       # keep the other routes of a row off expert 3
        others = [e for e in torch.randperm(EXPERTS, generator=torch.Generator().manual_seed(r)).tolist() if e != 3]
        ids[r, 1:] = torch.tensor(others[:TOP_K - 1], device=ids.device, dtype=ids.dtype)
    label = f"one expert everywhere {order}"
    r = check(layer, parts, cls, x, ids, w, label, monkeypatch, uniform=order == "input_major", emulate=False)
    sub = slice(0, 96)
    check(layer, parts, cls, x[sub].contiguous(), ids[sub].contiguous(), w[sub].contiguous(), f"{label} 96 rows",
          monkeypatch, uniform=False)
    for row, one in t.single_rows(x, ids, w, r.b, r.buffers, range(0, CAP, 37)).items():
        t.assert_same_bits(one, r.got[row:row + 1], f"{label} row {row} alone")
    w1 = torch.zeros_like(w)
    w1[:, 0] = 1.0
    ref = t.run(x, w1, ids, r.b, r.buffers)
    assert bool(ref.float().abs().sum() > 0)
    ids2 = ids.clone()
    ids2[:, 1:] = torch.roll(ids[:, 1:], 5, dims=0)     # other experts beside expert 3
    t.assert_same_bits(t.run(x, w1, ids2, r.b, r.buffers), ref, f"{label}: other co-running experts")
    for rows in (1, 7, 333):
        t.assert_same_bits(t.run(x[:rows].contiguous(), w1[:rows].contiguous(), ids2[:rows].contiguous(), r.b,
                                 r.buffers), ref[:rows], f"{label}: rows={rows}")
    STATS["rows at the capacity on one expert"] += int(x.shape[0])


@pytest.mark.parametrize("tp", [2, 3, 4, 8])
def test_tp_shares_with_zero_and_uneven_counts(tp, monkeypatch):
    """Each rank of an uneven split, every rank a layer of its own: local counts of 0 and counts of one expert that
    differ between ranks."""
    codes, fc1, fc2 = t.make_layer("T2", "split")
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    gen = torch.Generator().manual_seed(1_537_600 + tp)
    total = torch.randint(1, 4 * tp + 1, (EXPERTS,), generator=gen).tolist()
    total[0], total[1] = 1, tp + 1                       # ranks with 0, and ranks that differ by one
    local = [[tp_local_blocks(n, e, r, tp) for e, n in enumerate(total)] for r in range(tp)]
    assert all(sum(local[r][e] for r in range(tp)) == total[e] for e in range(EXPERTS))
    assert any(0 in row for row in local) and len({local[r][1] for r in range(tp)}) == 2
    ran = 0
    for r in range(tp):
        if max(local[r]) > SMALL[1] // 128:
            continue
        layer, parts = build_ragged_layer(SMALL, codes, fc1, fc2, local[r], seed=r + 1)
        x, ids, w = routes_for(layer, 1_537_601, rows=64)
        check(layer, parts, cls, x, ids, w, f"TP{tp} rank {r} counts {local[r]}", monkeypatch, emulate=r < 2)
        ran += 1
    assert ran >= 2
    STATS["TP ranks"] += ran


@pytest.mark.parametrize("order", t.ORDERS)
def test_one_graph_replays_changing_routes(order, monkeypatch):
    """One captured graph; routes, inputs and weights change in place between replays (the graph does not keep its
    inputs alive: they stay referenced here). Every replay equals an eager run of the same inputs; two of them go
    through the emulator from the replay's own activations."""
    codes, fc1, fc2 = t.make_layer("T5", "split")
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    n = random_blocks(SMALL[1] // 128, 1_537_700)
    layer, parts = build_ragged_layer(SMALL, codes, fc1, fc2, n, order=order)
    launch, buffers = launch_for(cls, SMALL, order=order)
    b = bind(layer, launch)
    rows = ROWS
    x, ids, w = routes_for(layer, 1_537_701, rows=rows)
    empty = [e for e in range(EXPERTS) if not n[e]]
    t.run(x, w, ids, b, buffers)
    with kernel_resolution_guard("ragged ws a8 slots replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_fitq2_slots_ws_a8(x, w, ids, b, buffers)
        for step in range(6):
            xn, idn, wn = routes_for(layer, 1_537_710 + step, rows=rows)
            if step == 2:
                idn[:, 0] = idn[0, 0]                    # one expert in every row
            if step == 4:
                idn[:, :len(empty)] = torch.tensor(empty, dtype=idn.dtype)   # experts without a block in every row
            x.copy_(xn), ids.copy_(idn), w.copy_(wn)
            want = t.run(x, w, ids, b, buffers)
            t.poison(buffers)
            buffers.activated.view(torch.uint8).fill_(POISON)
            buffers.output.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            got = buffers.output[:rows].clone()
            t.assert_same_bits(got, want, f"replay {step} {order}")
            assert torch.isnan(buffers.output[rows:]).all(), f"replay {step} {order}: tail written"
            act = act_rows(buffers, launch, rows).clone()
            assert_dead_regions_untouched(layer, launch, act, ids, f"replay {step} {order}")
            if step in (0, 4) and order == "input_major":
                emulator(layer, parts, launch, b, x, ids, w, got, act, f"replay {step} {order}", monkeypatch)
            STATS["graph replays with new routes"] += 1
        del graph


@pytest.mark.parametrize(("shape", "gated", "order"), [(SMALL, True, "input_major"), (SMALL, True, "n64_major"),
                                                      (NANO, False, "input_major")],
                         ids=["qwen4_gated", "qwen4_gated_n64", "nano_ungated"])
def test_experts_without_a_block_on_the_token_accumulator(shape, gated, order, monkeypatch):
    """A token whose experts all have no block is exactly +0.0 (negative route weights: a -0.0 would show), and no
    activation byte is written for it. A token that mixes them with live experts does not change by a bit when the
    routes to experts without a block are taken away (given to another group) or moved to other such experts."""
    codes, fc1, fc2 = t.make_layer("T5", "split") if gated else nano_layer()
    cls = ws8s_class_for([MARKERS[c] for c in codes])
    mb = shape[1] // 128
    n = random_blocks(mb, 1_538_000, None if gated else NANO_WIDTHS)
    empty = list(range(0, EXPERTS, 2))[:TOP_K] + [1]
    for e in range(EXPERTS):
        if e in empty:
            n[e] = 0
        elif n[e] == 0:
            n[e] = 2
    layer, parts = build_ragged_layer(shape, codes, fc1, fc2, n, gated=gated, order=order)
    rows = 128
    x, _, w = t.inputs(shape[0], 1_538_001, rows=rows)
    w = -w.abs()
    gen = torch.Generator().manual_seed(1_538_002)
    ids = torch.stack([torch.tensor(empty)[torch.randperm(len(empty), generator=gen)[:TOP_K]]
                       for _ in range(rows)]).to(x.device, torch.int32)
    label = f"experts without a block gated={gated} {order}"
    r = check(layer, parts, cls, x, ids, w, f"{label}: all routes", monkeypatch, uniform=False, emulate=False)
    assert not r.got.view(torch.int16).any(), f"{label}: a token of experts without a block is not +0.0"
    assert bool((r.act == POISON).all()), f"{label}: activation bytes were written for experts without a block"
    STATS["tokens of experts without a block that are +0.0"] += rows
    # Mixed tokens: random routes over all experts; row 5 again only experts without a block.
    _, ids_m, _ = t.inputs(shape[0], 1_538_003, rows=rows)
    ids_m[5] = ids[5]
    is_empty = torch.isin(ids_m, torch.tensor(empty, device=ids_m.device, dtype=ids_m.dtype))
    mixed = is_empty.any(dim=1) & (~is_empty).any(dim=1)
    assert int(mixed.sum()) > rows // 2
    rm = check(layer, parts, cls, x, ids_m, w, f"{label}: mixed", monkeypatch, uniform=order == "input_major",
               emulate=order == "input_major")
    assert not rm.got[5].view(torch.int16).any()
    foreign = -(torch.arange(TOP_K, device=ids_m.device, dtype=ids_m.dtype) + 1)[None, :].expand_as(ids_m)
    ids_f = torch.where(is_empty, foreign, ids_m).contiguous()
    rf = check(layer, parts, cls, x, ids_f, w, f"{label}: without them", monkeypatch, uniform=False, emulate=False)
    t.assert_same_bits(rm.got, rf.got, f"{label}: tokens with and without their routes to experts without a block")
    live_rows = (~is_empty).reshape(-1)
    assert torch.equal(rm.act[live_rows], rf.act[live_rows]), f"{label}: activations of the live routes"
    # The same routes on other experts without a block (a rotation inside the set).
    turn = {e: empty[(i + 3) % len(empty)] for i, e in enumerate(empty)}
    ids_t = ids_m.clone()
    for e, other in turn.items():
        ids_t[ids_m == e] = other
    live_per_row = [set(ids_m[r_][~is_empty[r_]].tolist()) for r_ in range(rows)]
    assert all(len(live_per_row[r_]) == int((~is_empty[r_]).sum()) for r_ in range(rows))
    rt = check(layer, parts, cls, x, ids_t, w, f"{label}: on other such experts", monkeypatch, uniform=False,
               emulate=False)
    t.assert_same_bits(rt.got, rm.got, f"{label}: the routes moved to other experts without a block")
    STATS["mixed tokens unchanged by experts without a block"] += int(mixed.sum())


def test_zz_every_check_ran(capsys):
    """Prints what the checks of this run compared. Run with the whole file: a check that never ran fails here."""
    with capsys.disabled():
        print("\n#1537 ragged WS INT8 prefill, checks of this run:")
        for name, count in sorted(STATS.items()):
            print(f"  {count:8d}  {name}")
        for key, why in sorted(NO_UNIFORM.items(), key=str):
            print(f"  no uniform program today for {key}: {why}")
    if not STATS:
        pytest.skip("no other test of this file ran in this session")
    need = ["routes with today's activation bits", "tokens with today's output bits",
            "blocks beyond a width found untouched", "batches on the emulator standard (FC1 and FC2)"]
    missing = [name for name in need if not STATS[name]]
    assert not missing, f"checks that never ran: {missing}"
