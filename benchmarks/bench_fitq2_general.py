#!/usr/bin/env python3
"""General multi-code routed FITQ 2.0 kernel (#1053 ticket f): the fixed test set and the M/E bench.

Measures a routed MoE layer whose experts use up to four FITQ 2.0 codes against TJ's mix-weighted expectation and
against the base's paired and flat programs, per path (``a8d`` routed INT8 decode, ``a16d`` A16 decode, ``a8p``
WS INT8 prefill, ``a16p`` WS A16 prefill), on the CuteAFD layouts as shipped.

Fixed set (DESIGN-1053 section 5.1; never a sweep): T1-T6 (three or four codes), P (#1054's 11 scored pairs) and
F (every code alone). Layer patterns per set: ``hi25/hi50/hi75`` (pairs: share of the higher code, as #1054),
``run2`` (.55/.35/.10; four codes .40/.30/.20/.10), ``equal``, ``subset`` (the set's lowest and highest code,
50/50), ``split`` (FC1 at run2's shares, FC2 reversed; pairs 25/75: FC1 and FC2 hold different counts per code),
``one:<code>`` (S = 1, general arm only), and for correctness runs ``aligned`` (FC1 slot = FC2 slot) and
``perm`` (slot order reversed). FC1 (gate+up) and FC2 (down) codes are drawn separately, so experts mix codes per
unit as MCQ writes them.

Arms of one group (model, path, set, live rows, routing):
- ``flat:<c>`` for every code of the set: the base's single-code program. Form ``same`` = the flat program
  ``(c, c)`` with slot 1 resident-empty (CuteAFD's canonical flat form); where the base refuses it (fq6), the
  fallback form: a base pair program from the set, bound with every expert in c's tier (#1054 COMMON section 3).
  The row records the form. ``flat:<c0> again`` repeats the first flat (A/A noise of the cell).
- ``paired:<pattern>`` for every two-code layer: the base's paired program.
- ``general:<pattern>`` for every layer, when a general backend is loaded (``--general``).
All arms of a group run on the same routed inputs, interleaved replay by replay, L2 flushed before each replay.

Layouts: CuteAFD's identity ``global_to_combined`` and per-unit descriptors (``LP/formats/fitq2.rs:1243-1415``).
Base arms bind the legacy paired layout: tier counts E per slot, stride E x T, descriptor columns = original
expert ids, rotations replicated per tier copy, projection-tight slot storage. General arms get the slot ABI form
(D10): k <= 4 resident slots, one ``total_experts = E`` stride, 3 x E descriptors, E rotation rows.

Scores (TJ Ask #334): ``E = sum_c f_c x T_c`` with ``f_c`` the NOMINAL share of all the layer's experts at code c
(gated 2/3 gate+up + 1/3 down; ungated 1/2 + 1/2), and ``M/E = T_layer / E``. Report-only columns: the active
share (experts the routes touch, each once) and the scheduled-work share ``w_c`` (route blocks x output N tiles,
partial blocks whole), with ``E_active``, ``E_work``. Floors: weight + FP32 row-scale bytes of the touched
experts at the arch's DRAM bandwidth; ``E/floor``, ``M/floor``; the COMMON safeguard flag ``E < 1.1/1.02 floor``.

Verdict (TJ Ask #336): the general kernel may replace the paired kernels by default directly only if it is NEVER
slower in any measured cell; otherwise TJ decides once it is done and dueled. Per cell, general against the paired program (two-code layers) and against the flat program
(``one:<c>`` against ``flat:<c>``): ``slower`` if the ratio exceeds 1 by more than the cell's A/A noise,
``within noise`` if above 1 but not beyond it, else ``not slower``. Cells not ``not slower`` are timed again
(``--confirm``, default 2 more tries: 3 matched pairs only if borderline) and judged on the mean ratio. The
design's 2% / 5% bar is an info column (``bar_2_5``).

Capacities (review #3839): every program is compiled at a fixed capacity (CuteAFD's routed ladders below); each
live row count runs inside a CUDA graph of its capacity's program (INT8 decode: one live_rows graph over
capacity-sized inputs, the live count in a device word; the other paths: exact rows). Every program row records
the route that capacity resolves to (kernel class, tiles, block, decode schedule; INT8 decode: per GEMM
``[nt, b_sub]`` of the capacity's bucket).

Frozen base: ``--write-manifest`` records each base program's machine code (sorted SHA-256 of every function's
``.text`` in its cached objects); ``--base-manifest`` refuses a run whose base arms differ from it, so entry
trees time byte-identical base programs in the same pass.

General backend contract (``--general auto|none|paired-proxy|module:factory``; ``auto`` loads
``b12x.moe._shared.kernels.w4a16.fitq2_slots.bench_backend()`` if the tree has it): an object with
``name``; ``refuse(path, markers) -> str | None``; ``compile(options, markers) -> launch`` (options: the path's
planner options without tier bits or tier counts); ``bind(launch, layer: SlotLayer) -> binding``;
``buffers(launch, device, sms)``; ``run(x, weights, ids, binding, buffers, live_rows_ptr=None) -> output``;
optional ``route(launch, capacity) -> dict``. ``paired-proxy`` runs the base paired program as the "general"
arm (k <= 2): an A/A check of the verdict machinery on hardware, never a result.

Modes:
    --plan-only sm120|sm121   every program's dispatch and route offline (CPU, no compile)
    --compile-only            compile every program into B12X_COMPILE_CACHE_DIR (offline target: JUDGE_ARCH)
    (default)                 time on the GPU; with --cache-only a missing program ends the run
    --report results.jsonl    markdown tables per path from a results file

    python3 benchmarks/bench_fitq2_general.py --models q4 --paths a8d --sets T1,P:fq1p5+fq2 --rows 1,64
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import math
import os
import statistics
import struct
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import torch

# ------------------------------------------------------------------------------------------------ codes and sets
MARKERS = {"fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175,
           "fq2": 2020, "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235, "fq4": 4, "fq4p5": 10345, "fq5": 1035,
           "fq6": 1046}
NAMES = {v: k for k, v in MARKERS.items()}
BITS = {"fq0p5": 0.5, "fq0p75": 0.75, "fq1": 1, "fq1p25": 1.25, "fq1p5": 1.5, "fq1p75": 1.75, "fq2": 2,
        "fq2p5": 2.5, "fq3": 3, "fq3p5": 3.5, "fq4": 4, "fq4p5": 4.5, "fq5": 5, "fq6": 6}
# DESIGN-1053 section 5.1.
TRIPLES = {
    "T1": ("fq1p25", "fq1p75", "fq2"),
    "T2": ("fq1", "fq1p5", "fq2p5"),
    "T3": ("fq1p5", "fq1p75", "fq2p5"),
    "T4": ("fq0p75", "fq2", "fq4"),
    "T5": ("fq0p5", "fq1p25", "fq2", "fq3"),
    "T6": ("fq1p75", "fq3", "fq6"),
}
# #1054 COMMON section 2: the 11 scored pairs.
PAIRS = [("fq0p5", "fq1"), ("fq0p75", "fq1p25"), ("fq1", "fq1p5"), ("fq1p25", "fq1p75"), ("fq1p5", "fq2"),
         ("fq1p75", "fq2"), ("fq1p75", "fq2p5"), ("fq2", "fq3"), ("fq3", "fq4"), ("fq3p5", "fq4p5"), ("fq4", "fq5")]
SETS = {**TRIPLES, **{f"P:{lo}+{hi}": (lo, hi) for lo, hi in PAIRS}}
# Codes the base path refuses outright (cells holding them are not timed on that path).
REFUSED = {"a8d": ("fq5",)}
# Last-resort single-code forms after the set's own pairs (a pair the base plans, the code's tier filled).
EXTRA_FALLBACK = {"fq6": ("fq4", "fq6"), "fq4": ("fq3p5", "fq4"), "fq5": ("fq4", "fq5")}
RUN2_SHARES = {2: (0.5, 0.5), 3: (0.55, 0.35, 0.10), 4: (0.40, 0.30, 0.20, 0.10)}
S_ABI = 4


def tile_words(code: str) -> int:
    from b12x.moe._shared.trellis_codebooks import trellis_tile_u32

    return int(trellis_tile_u32(MARKERS[code]))


def by_bytes(codes: Sequence[str]) -> tuple[str, ...]:
    """CuteAFD's slot order: ascending tile bytes (``fitq2_routed_pair``), then marker."""
    return tuple(sorted(set(codes), key=lambda c: (tile_words(c), BITS[c])))


def flat_codes(sets: Sequence[str]) -> tuple[str, ...]:
    """F: every code of the given sets."""
    return by_bytes([c for s in sets for c in SETS[s]])


# ----------------------------------------------------------------------------------------- models and capacities
@dataclass(frozen=True)
class Model:
    hidden: int
    inter: int
    experts: int
    topk: int
    swiglu: float | None
    gated: bool = True


MODELS = {
    "q4": Model(2048, 512, 256, 8, None),       # Qwen4-35B-A3B MoE, one RTX or one Spark
    "glmf": Model(4096, 2048, 288, 8, 10.0),    # GLM-5.3-Flash, one RTX
    "glmf2": Model(4096, 1024, 288, 8, 10.0),   # GLM-5.3-Flash, one of two Sparks
}
PATHS = ("a8d", "a16d", "a8p", "a16p")
SMS = {"sm120": 188, "sm121": 48}
BANDWIDTH = {"sm120": 1792e9, "sm121": 273e9}   # RTX PRO 6000 GDDR7, GB10 LPDDR5x (DESIGN-1053 section 4.1)
DECODE_ROWS = {"a8d": (1, 4, 8, 16, 32, 64), "a16d": (1, 4, 8, 16, 32, 64, 128)}
PREFILL_ROWS = (1024, 2048, 2752, 4096)


def capacities(model: str, path: str) -> tuple[int, ...]:
    """CuteAFD's routed ladders (kit-v8 h2.decode_caps: EXL3_CAPACITIES 1,16,80,128; GLM Flash drops 16; the routed
    INT8 decode clipped at A8R_MAX_ROWS 64). Decode and verify graphs both capture at these capacities."""
    qwen = model.startswith("q4")
    if path == "a8d":
        return (1, 16, 64) if qwen else (1, 64)
    if path == "a16d":
        return (1, 16, 80, 128) if qwen else (1, 80, 128)
    return (1024, 2048, 4096)


def capacity_of(model: str, path: str, rows: int) -> int:
    return next(c for c in capacities(model, path) if c >= rows)


def default_rows(path: str) -> tuple[int, ...]:
    return DECODE_ROWS.get(path, PREFILL_ROWS)


# ------------------------------------------------------------------------------------------------- layer patterns
@dataclass(frozen=True)
class LayerSpec:
    """One routed layer: resident slot codes (slot order) and the slot of every expert's FC1 (gate+up) and FC2."""

    codes: tuple[str, ...]
    fc1: tuple[int, ...]
    fc2: tuple[int, ...]
    gated: bool = True

    def __post_init__(self):
        if not 1 <= len(self.codes) <= S_ABI or len(set(self.codes)) != len(self.codes):
            raise ValueError(f"1..{S_ABI} distinct slot codes, got {self.codes}")
        if len(self.fc1) != len(self.fc2) or any(not 0 <= s < len(self.codes) for s in self.fc1 + self.fc2):
            raise ValueError("every expert needs an FC1 and an FC2 slot in range")

    @property
    def experts(self) -> int:
        return len(self.fc1)

    @property
    def used(self) -> tuple[str, ...]:
        """Codes some matrix of the layer uses (in slot order)."""
        return tuple(c for s, c in enumerate(self.codes) if s in self.fc1 or s in self.fc2)

    def counts(self) -> tuple[tuple[int, int, int], ...]:
        """(gate, up, down) experts per slot: gate and up share a code (``LP/formats/fitq2.rs:1206``)."""
        out = []
        for s in range(len(self.codes)):
            n1 = self.fc1.count(s)
            out.append((n1 if self.gated else 0, n1, self.fc2.count(s)))
        return tuple(out)

    def code_of(self, e: int) -> tuple[str, str]:
        return self.codes[self.fc1[e]], self.codes[self.fc2[e]]

    def weights(self) -> tuple[float, float]:
        return (2 / 3, 1 / 3) if self.gated else (1 / 2, 1 / 2)

    def nominal(self) -> dict[str, float]:
        """TJ Ask #334: share of ALL the layer's experts at each code (2/3 gate+up, 1/3 down; ungated 1/2, 1/2)."""
        w1, w2 = self.weights()
        E = self.experts
        return {c: w1 * self.fc1.count(s) / E + w2 * self.fc2.count(s) / E for s, c in enumerate(self.codes)}

    def active(self, ids: torch.Tensor) -> dict[str, float]:
        """Report only: the same share over the experts the routes touch, each counted once."""
        touched = sorted({int(e) for e in ids.reshape(-1).tolist() if int(e) >= 0})
        w1, w2 = self.weights()
        n = len(touched)
        return {c: w1 * sum(self.fc1[e] == s for e in touched) / n + w2 * sum(self.fc2[e] == s for e in touched) / n
                for s, c in enumerate(self.codes)}

    def work(self, ids: torch.Tensor, block: int, fc1_tiles: int, fc2_tiles: int) -> dict[str, float]:
        """Report only (DESIGN-1053 section 4.4 item 6): the work the kernel schedules per code, route blocks x the
        projection's 16x16 weight tiles (output N tiles x K tiles, so FC1 and FC2 weigh as their bytes do), partial
        blocks counted whole."""
        flat = [int(e) for e in ids.reshape(-1).tolist() if int(e) >= 0]
        per = [0] * self.experts
        for e in flat:
            per[e] += 1
        w = {c: 0.0 for c in self.codes}
        for e, n in enumerate(per):
            if n:
                blocks = (n + block - 1) // block
                c1, c2 = self.code_of(e)
                w[c1] += blocks * fc1_tiles
                w[c2] += blocks * fc2_tiles
        total = sum(w.values())
        return {c: v / total for c, v in w.items()}

    def permuted(self, order: Sequence[int]) -> "LayerSpec":
        """The same layer with its slots reordered (slot ``i`` of the new layer = slot ``order[i]`` of this one)."""
        inv = {old: new for new, old in enumerate(order)}
        return LayerSpec(tuple(self.codes[o] for o in order), tuple(inv[s] for s in self.fc1),
                         tuple(inv[s] for s in self.fc2), self.gated)

    def slot_descriptor(self) -> list[int]:
        """Slot ABI (D10): 3 x E words, ``slot << bits | local``, column = original expert id; ungated gate row -1."""
        bits = 9 if self.experts <= 512 else 10
        rows: list[int] = []
        for proj, slots in (("gate", self.fc1), ("up", self.fc1), ("down", self.fc2)):
            if proj == "gate" and not self.gated:
                rows += [-1] * self.experts
                continue
            seen = [0] * len(self.codes)
            for s in slots:
                rows.append((s << bits) | seen[s])
                seen[s] += 1
        return rows


def _split(E: int, shares: Sequence[float]) -> list[int]:
    """Largest-remainder integer split of E experts by shares (sums to E)."""
    raw = [E * s / sum(shares) for s in shares]
    n = [int(math.floor(r)) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: -(raw[i] - n[i]))[: E - sum(n)]:
        n[i] += 1
    return n


def _assign(E: int, shares: Sequence[float], seed: int) -> tuple[int, ...]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(E, generator=g).tolist()
    out = [0] * E
    i = 0
    for s, n in enumerate(_split(E, shares)):
        for e in perm[i:i + n]:
            out[e] = s
        i += n
    return tuple(out)


def patterns(set_name: str, general: bool = False, correctness: bool = False) -> list[str]:
    """Timed patterns of a set (``one:<c>`` only with a general arm; ``aligned``/``perm`` only for correctness)."""
    codes = SETS[set_name]
    out = (["hi25", "hi50", "hi75"] if len(codes) == 2 else ["run2", "equal", "subset"]) + ["split"]
    if general:
        out += [f"one:{c}" for c in by_bytes(codes)]
    if correctness and len(codes) > 2:
        out += ["aligned", "perm"]
    return out


def make_layer(set_name: str, pattern: str, E: int, seed: int = 1053, gated: bool = True) -> LayerSpec:
    """The layer of one pattern. FC1 and FC2 draws are independent (per-unit mixing), seeded per set and pattern."""
    codes = by_bytes(SETS[set_name])
    salt = seed + 7919 * sum(MARKERS[c] for c in codes)
    if pattern.startswith("one:"):
        c = pattern.split(":", 1)[1]
        if c not in codes:
            raise ValueError(f"{set_name}: no code {c}")
        return LayerSpec((c,), (0,) * E, (0,) * E, gated)
    if pattern.startswith("hi"):
        if len(codes) != 2:
            raise ValueError(f"{pattern}: pair sets only")
        hi = int(pattern[2:]) / 100
        shares = (1 - hi, hi)
    elif pattern == "subset":
        codes = (codes[0], codes[-1])
        shares = (0.5, 0.5)
    elif pattern == "equal":
        shares = (1 / len(codes),) * len(codes)
    elif pattern in ("run2", "aligned", "perm", "split"):
        shares = RUN2_SHARES[len(codes)] if len(codes) > 2 else (0.75, 0.25)
    else:
        raise ValueError(f"unknown pattern {pattern}")
    fc1 = _assign(E, shares, salt + 1)
    # split: FC2 takes the shares in reverse, so FC1 and FC2 hold different expert counts per code (as MCQ layers do)
    fc2 = fc1 if pattern == "aligned" else _assign(E, shares[::-1] if pattern == "split" else shares, salt + 2)
    layer = LayerSpec(codes, fc1, fc2, gated)
    if pattern == "perm":
        layer = layer.permuted(tuple(reversed(range(len(codes)))))
    return layer


# -------------------------------------------------------------------------------------------------- planner options
def planner_options(model: str, path: str, capacity: int, arch: str) -> dict:
    """The exporter's options for one program (kit-v8 harness.compile_one + h2._compile_one, copied): RTX coordinator
    programs on sm120, Spark expert programs on sm121; FP32 row scales; the model's SwiGLU clamp; tier counts E
    each (CuteAFD binds ``weight_num_experts = E x T``)."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
    from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
    from b12x.moe.fused_moe._impl import _projection_mixed_direct_topk_routes, _projection_mixed_tile_config

    m = MODELS[model]
    H, I, E, k = m.hidden, m.inter, m.experts, m.topk
    spark = arch == "sm121"
    sms = SMS[arch]
    prefill = path in ("a8p", "a16p")
    direct = _projection_mixed_direct_topk_routes(capacity, k, direct_exl3=True) and not prefill
    block = 64 if prefill else 8
    slots = capacity * k if direct else route_pack_capacity(capacity * k, block, E, topk=k)[1]

    def tile(rows, d):
        return _projection_mixed_tile_config(None, hidden_size=H, intermediate_size=I, token_count=rows,
                                             direct_topk_routes=d)

    if hasattr(mt, "FITQ_A16_LAYOUTS") and capacity == 16:
        force = tile(1, _projection_mixed_direct_topk_routes(1, k, direct_exl3=True)) if spark else (64, 256, 64, 256)
    else:
        force = tile(capacity, direct)
    opt = dict(size_m=capacity, hidden_size=H, intermediate_size=I, tier0_num_experts=E, tier1_num_experts=E, top_k=k,
               route_num_experts=E, max_m_blocks=slots if direct else (slots + block - 1) // block, sms=sms,
               workspace_sms=sms, max_shared_mem=101376, direct_topk_routes=direct, force_tile_config=force,
               trellis_codebook="fitq", swiglu_limit=m.swiglu, moe_block_size=block, rotation_input_dtype="bf16",
               full_rotation_output_dtype="bf16" if spark else "fp32", route_ids_dtype=torch.int32,
               fitq_srow_bytes=4, activation="silu" if m.gated else "relu2")
    if prefill:
        opt.update(warp_specialized=True,
                   ws_dynamic_tiles=not spark or (model.startswith("glmf") and capacity in (2048, 2752)))
    if path == "a8p":
        opt.update(activations="a8", a8_schedule="fused", broadcast_suh=True)
        if spark:
            opt.update(ws_shared_fc1_rotation=True, ws_dynamic_tiles=True)
    if path == "a8d":
        a8_slots = route_pack_capacity(capacity * k, 8, E, topk=k)[1]
        opt.update(activations="a8", a8_decode=True, moe_block_size=8, direct_topk_routes=False,
                   max_m_blocks=(a8_slots + 7) // 8, live_rows=True)
    return opt


# ------------------------------------------------------------------------------------------------ cell bookkeeping
@dataclass(frozen=True)
class Arm:
    name: str
    kind: str                     # flat | paired | general
    layer: LayerSpec
    program: tuple[str, ...] = ()  # base program codes (tier0, tier1); general: the layer's slot codes
    form: str = ""


@dataclass
class Group:
    model: str
    path: str
    set_name: str
    rows: int
    dist: str
    capacity: int
    arms: dict[str, Arm] = field(default_factory=dict)
    cells: dict[str, LayerSpec] = field(default_factory=dict)   # pattern -> layer
    refused: dict[str, str] = field(default_factory=dict)


def flat_forms(code: str, set_name: str) -> list[tuple[str, tuple[str, str], int]]:
    """Single-code program forms in order: ``same`` (c, c) slot 0; then pairs from the set holding c (lowest other
    code first), then EXTRA_FALLBACK; each (form, program, tier of c)."""
    forms = [("same", (code, code), 0)]
    others = [c for c in by_bytes(SETS[set_name]) if c != code]
    pairs = [by_bytes((code, o)) for o in others]
    if code in EXTRA_FALLBACK:
        pairs.append(by_bytes(EXTRA_FALLBACK[code]))
    for p in dict.fromkeys(pairs):
        forms.append((f"fallback:{p[0]}+{p[1]}", p, p.index(code)))
    return forms


def flat_layer(code: str, program: tuple[str, str], tier: int, E: int, gated: bool = True) -> LayerSpec:
    """Every expert in code's tier of the program (``same``: slot 1 resident-empty)."""
    codes = (code,) if program[0] == program[1] else program
    s = codes.index(code)
    del tier      # the tier is the code's index in the program
    return LayerSpec(codes, (s,) * E, (s,) * E, gated)


def plan_group(model: str, path: str, set_name: str, rows: int, dist: str, general=None,
               resolve=None, correctness: bool = False) -> Group:
    """Arms and cells of one group. ``resolve(code, set_name) -> (form, program, tier) | str`` picks the flat form
    (default: ``same``); ``general``: the loaded backend or None."""
    m = MODELS[model]
    E = m.experts
    g = Group(model, path, set_name, rows, dist, capacity_of(model, path, rows))
    refused = [c for c in SETS[set_name] if c in REFUSED.get(path, ())]
    if refused:
        g.refused["set"] = f"{path} refuses {','.join(refused)}"
        return g
    for code in by_bytes(SETS[set_name]):
        got = resolve(code, set_name) if resolve else flat_forms(code, set_name)[0]
        if isinstance(got, str):
            g.refused[f"flat:{code}"] = got
            continue
        form, program, tier = got
        g.arms[f"flat:{code}"] = Arm(f"flat:{code}", "flat", flat_layer(code, program, tier, E, m.gated),
                                     program, form)
    if g.arms:
        first = next(iter(g.arms.values()))
        g.arms[first.name + " again"] = replace(first, name=first.name + " again")
    for pat in patterns(set_name, general is not None, correctness):
        layer = make_layer(set_name, pat, E, gated=m.gated)
        g.cells[pat] = layer
        if len(layer.codes) == 2 and not pat.startswith("one:"):
            g.arms[f"paired:{pat}"] = Arm(f"paired:{pat}", "paired", layer, layer.codes, "pair")
        if general is not None:
            why = general.refuse(path, [MARKERS[c] for c in layer.codes])
            if why:
                g.refused[f"general:{pat}"] = why
            else:
                g.arms[f"general:{pat}"] = Arm(f"general:{pat}", "general", layer, layer.codes, "slots")
    return g


def expected(layer: LayerSpec, flat_us: dict[str, float], shares: dict[str, float] | None = None) -> float:
    """E = sum_c f_c T_c over the codes the layer holds (default f: nominal)."""
    f = shares if shares is not None else layer.nominal()
    return sum(f[c] * flat_us[c] for c in layer.codes if f[c] > 0)


def verdict(ratio: float, aa: float) -> str:
    """TJ Ask #336, per cell: entry time / base time against the cell's A/A noise."""
    if ratio <= 1.0:
        return "not slower"
    return "within noise" if ratio - 1.0 <= aa else "slower"


def bar_2_5(m: float, e: float) -> bool:
    """Info only (the design's bar, dropped from the verdict by Ask #336): M - E <= max(5% E, 1.5 us)."""
    return m - e <= max(0.05 * e, 1.5)


def proj_bytes(model: str, code: str) -> tuple[int, int]:
    """(FC1 gate+up, FC2) bytes of one expert at one code: tiles plus FP32 row scales."""
    m = MODELS[model]
    tb = 4 * tile_words(code)
    t = (m.hidden // 16) * (m.inter // 16)
    fc1 = (2 if m.gated else 1) * (t * tb + 4 * m.inter)
    return fc1, t * tb + 4 * m.hidden


def floor_us(model: str, layer: LayerSpec, ids: torch.Tensor, arch: str) -> float:
    """Weight + row-scale bytes of the experts the routes touch, at the arch's DRAM bandwidth."""
    touched = {int(e) for e in ids.reshape(-1).tolist() if int(e) >= 0}
    total = 0
    for e in touched:
        c1, c2 = layer.code_of(e)
        total += proj_bytes(model, c1)[0] + proj_bytes(model, c2)[1]
    return total / BANDWIDTH[arch] * 1e6


def score_cell(layer: LayerSpec, us: dict[str, float], flat_us: dict[str, float], aa: float, pat: str,
               shares_active: dict[str, float], shares_work: dict[str, float], floor: float) -> dict:
    """One cell's scores from the arm times of its group."""
    out: dict = {"pattern": pat, "codes": list(layer.codes), "k": len(layer.codes), "aa": round(aa, 5),
                 "f_nominal": {c: round(v, 4) for c, v in layer.nominal().items()},
                 "f_active": {c: round(v, 4) for c, v in shares_active.items()},
                 "w_work": {c: round(v, 4) for c, v in shares_work.items()}, "floor_us": round(floor, 3)}
    if all(c in flat_us for c in layer.codes if layer.nominal()[c] > 0):
        E = expected(layer, flat_us)
        out.update(E=round(E, 3), E_active=round(expected(layer, flat_us, shares_active), 3),
                   E_work=round(expected(layer, flat_us, shares_work), 3), E_over_floor=round(E / floor, 4),
                   E_below_floor_guard=E < 1.1 / 1.02 * floor)
        for kind in ("paired", "general"):
            t = us.get(f"{kind}:{pat}")
            if t is not None:
                out[f"{kind}_us"] = round(t, 3)
                out[f"{kind}_M_over_E"] = round(t / E, 4)
                out[f"{kind}_M_over_E_active"] = round(t / out["E_active"], 4)
                out[f"{kind}_M_over_E_work"] = round(t / out["E_work"], 4)
                out[f"{kind}_M_over_floor"] = round(t / floor, 4)
                out[f"{kind}_bar_2_5"] = bar_2_5(t, E)
                out[f"{kind}_slower_than_every_flat"] = t > max(flat_us[c] for c in layer.used)
    gen = us.get(f"general:{pat}")
    if gen is not None:
        if f"paired:{pat}" in us:
            r = gen / us[f"paired:{pat}"]
            out.update(vs_paired=round(r, 4), verdict_vs_paired=verdict(r, aa))
        if pat.startswith("one:"):
            c = pat.split(":", 1)[1]
            if c in flat_us:
                r = gen / flat_us[c]
                out.update(vs_flat=round(r, 4), verdict_vs_flat=verdict(r, aa))
    return out


def needs_confirm(cell: dict) -> bool:
    return any(cell.get(k) in ("slower", "within noise") for k in ("verdict_vs_paired", "verdict_vs_flat"))


# ---------------------------------------------------------------------------------------------- general backends
GENERAL_MODULE = "b12x.moe._shared.kernels.w4a16.fitq2_slots"


@dataclass
class SlotLayer:
    """What a general backend binds: the slot ABI form of one layer (DESIGN-1053 section 1.4(i), D10)."""

    spec: LayerSpec
    markers: tuple[int, ...]                      # resident slot codes, slot order (k <= 4)
    tiers: tuple[object, ...]                     # per resident slot: PreparedW4A16MoeWeights, projection-tight
    counts: tuple[tuple[int, int, int], ...]      # (gate, up, down) per resident slot
    descriptor: torch.Tensor                      # int32 [3 * E]
    global_to_combined: torch.Tensor              # int32 [E], identity
    rotations: object                             # MixedTrellisRotations, E rows
    total_experts: int                            # E
    sentinel: torch.Tensor                        # shared 64 B guard for absent slots (zeros)

    def abi_slots(self) -> list[tuple[int, tuple[int, int, int]]]:
        """All S_ABI slots: resident (marker, counts), then absent (0, (0, 0, 0))."""
        k = len(self.markers)
        return [(self.markers[s], self.counts[s]) for s in range(k)] + [(0, (0, 0, 0))] * (S_ABI - k)


class PairedProxy:
    """A/A check only: the base paired program as the "general" arm (k <= 2), bound in the legacy layout."""

    name = "paired-proxy"

    def refuse(self, path, markers):
        return None if len(markers) <= 2 else "paired-proxy: k > 2"

    def compile(self, options, markers):
        from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis

        bits = (markers[0], markers[0]) if len(markers) == 1 else tuple(markers)
        E = options["route_num_experts"]      # the legacy layout: tier counts E each
        return compile_mixed_trellis(**dict(options, tier0_bits=bits[0], tier1_bits=bits[1], tier0_num_experts=E,
                                            tier1_num_experts=E))

    def bind(self, launch, layer: SlotLayer):
        return legacy_bind(launch, layer)

    def buffers(self, launch, device, sms):
        from b12x.moe._shared.kernels.w4a16.mixed_trellis import make_mixed_trellis_buffers

        return make_mixed_trellis_buffers(launch, device=device, sms=sms)

    def run(self, x, weights, ids, binding, buffers, live_rows_ptr=None):
        from b12x.moe._shared.kernels.w4a16.mixed_trellis import run_bound_mixed_trellis

        kw = {"live_rows_ptr": live_rows_ptr} if live_rows_ptr is not None else {}
        return run_bound_mixed_trellis(x, weights, ids, binding, buffers, **kw)


def load_general(spec: str):
    if spec in ("", "none"):
        return None
    if spec == "paired-proxy":
        return PairedProxy()
    if spec == "auto":
        try:
            mod = importlib.import_module(GENERAL_MODULE)
        except ImportError:
            return None
        return mod.bench_backend()
    module, attr = spec.split(":", 1)
    return getattr(importlib.import_module(module), attr)()


# ---------------------------------------------------------------------------------------------- weights (GPU)
def aligned(shape, dtype, device, fill=None) -> torch.Tensor:
    """A tensor starting on a 64 KiB boundary (COMMON section 5)."""
    n = math.prod(shape)
    size = torch.empty((), dtype=dtype).element_size()
    pad = 65536 // size
    raw = torch.empty(n + pad, dtype=dtype, device=device)
    off = (-raw.data_ptr() % 65536) // size
    t = raw[off:off + n].view(shape)
    if fill is not None:
        fill(t)
    return t


def tight_payload(w13: torch.Tensor, w2: torch.Tensor, planes: int, g: int, d: int):
    """Projection-tight (W13, W2) of one slot from a payload prepared at ``m = max(g, d, 1)`` experts
    (``prepare_trellis256_moe_weights`` needs one leading expert count for both): ``planes`` x g W13 planes in
    [gate | up] order and d W2 experts; an empty FC1 keeps one dummy plane, an empty FC2 one dummy expert (CuteAFD's
    resident-empty projections). Real MCQ layers hold different FC1 and FC2 counts per code (review #3872)."""
    m = max(g, d, 1)
    v13 = w13.reshape(planes, m, -1)
    parts = [v13[0, :1]] if g == 0 else [v13[p, :g] for p in range(planes)]
    t2 = w2.reshape(m, -1)[: max(d, 1)].reshape(-1)

    def on_64k(parts_):
        """Every payload starts on a 64 KiB boundary (COMMON section 5), also after a trim or prepare's staging copy
        (fq4, fq6), so every cell times equally aligned storage (review #3873)."""
        if len(parts_) == 1 and parts_[0].is_contiguous() and parts_[0].data_ptr() % 65536 == 0:
            return parts_[0].reshape(-1)
        n = sum(x.numel() for x in parts_)
        out = aligned((n,), parts_[0].dtype, parts_[0].device)
        i = 0
        for x in parts_:
            out[i:i + x.numel()].copy_(x.reshape(-1))
            i += x.numel()
        return out

    whole13 = g == m and w13.is_contiguous()
    return on_64k([w13.reshape(-1)] if whole13 else parts), on_64k([t2])


class Weights:
    """Synthetic expert weights of one model: random tiles per (code, expert, projection) drawn once per slot,
    random +-1 rotations and FP32 row scales. Timing does not depend on tile values (any U32 stream is a tile)."""

    def __init__(self, model: str, device: torch.device, seed: int = 1053):
        from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations

        self.model, self.device, self.seed = model, device, seed
        m = MODELS[model]
        if not m.gated:
            raise ValueError("the bench builds gated layers only (no ungated model in MODELS)")
        self.m = m
        g = torch.Generator(device=device).manual_seed(seed)
        E, H, I = m.experts, m.hidden, m.inter

        def sign(*s):
            return aligned(s, torch.float16, device, lambda t: t.copy_(
                2.0 * torch.randint(0, 2, s, generator=g, device=device) - 1))

        self.rot = MixedTrellisRotations(intermediate=sign(E, (3 if m.gated else 2) * I),
                                         gate_suh=sign(E, H) if m.gated else None, up_suh=sign(E, H),
                                         down_svh=sign(E, H))
        self._slots: dict = {}
        self.sentinel = aligned((16,), torch.int32, device, lambda t: t.zero_())

    def _tiles(self, n, k16, n16, words, salt):
        g = torch.Generator(device=self.device).manual_seed(self.seed + salt)
        return aligned((n, k16, n16, 2 * words), torch.int16, self.device,
                       lambda t: t.random_(-32768, 32768, generator=g))

    def slot(self, code: str, fc1_experts: Sequence[int], fc2_experts: Sequence[int]):
        """One slot's prepared tier: projection-tight [gate | up] planes for fc1_experts, down planes for
        fc2_experts (empty projections get one dummy plane / stub, as CuteAFD's resident-empty slots); the tier
        count is the slot's own FC1 count (legacy_bind widens it to E)."""
        from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights

        key = (code, tuple(fc1_experts), tuple(fc2_experts))
        if key in self._slots:
            return self._slots[key]
        m, dev = self.m, self.device
        H, I = m.hidden, m.inter
        w = tile_words(code)
        marker = MARKERS[code]
        g1, d = len(fc1_experts), len(fc2_experts)
        n1 = max(g1, 1)
        n = max(g1, d, 1)      # one leading expert count for both payloads; tight_payload trims them
        planes = 2 if m.gated else 1
        w13 = self._tiles(planes * n, H // 16, I // 16, w, marker * 3 + 1).view(planes, n, H // 16, I // 16, 2 * w)
        w2 = self._tiles(n, I // 16, H // 16, w, marker * 3 + 2)
        idx1 = torch.tensor((list(fc1_experts) + [0] * n)[:n], device=dev)
        rot = self.rot
        prepared = prepare_trellis256_moe_weights(
            w13 if m.gated else w13[0], w2, hidden_size=H, intermediate_size=I, num_experts=n,
            activation="silu" if m.gated else "relu2", fc1_tile_n=256, fc2_tile_n=256, params_dtype=torch.float16,
            w13_layout="trellis_t256_proj", trellis_bits=marker, codebook="fitq",
            gate_suh=rot.gate_suh.index_select(0, idx1).contiguous() if m.gated else None,
            up_suh=rot.up_suh.index_select(0, idx1).contiguous(),
            intermediate_rotations=rot.intermediate.index_select(0, idx1).contiguous(),
            down_svh=rot.down_svh.index_select(0, idx1).contiguous(), tile_config=(64, 256, 64, 256))
        gs = torch.Generator(device=dev).manual_seed(self.seed + marker)

        def srow(n):
            return aligned((n,), torch.float32, dev, lambda t: t.uniform_(0.25, 4.0, generator=gs)) if n else \
                torch.empty(0, dtype=torch.float32, device=dev)

        t13, t2 = tight_payload(prepared.w13, prepared.w2, planes, g1, d)
        tier = replace(prepared, w13=t13, w2=t2, num_experts=n1,
                       w13_global_scale=srow(planes * g1 * I), w2_global_scale=srow(d * H))
        self._slots[key] = tier
        return tier

    def drop(self):
        self._slots.clear()


def legacy_layout(layer: LayerSpec, E: int):
    """(tier ids gate/up/down per expert, tier codes): the base's two-tier legacy form. One code = CuteAFD's canonical
    flat form [x, x], slot 1 resident-empty."""
    if len(layer.codes) > 2:
        raise ValueError("the legacy paired layout holds at most two codes")
    codes = layer.codes if len(layer.codes) == 2 else (layer.codes[0], layer.codes[0])
    return (layer.fc1, layer.fc1, layer.fc2), codes


def _empty_like(tier, marker: int, experts: int):
    """A resident-empty slot of the same code (CuteAFD keeps the E stride, counts 0): one dummy W13 plane and one
    dummy W2 expert viewed from ``tier``, empty row-scale tables."""
    from b12x.moe._shared.trellis_codebooks import trellis_tile_u32

    H, I = int(tier.hidden_size), int(tier.intermediate_size)
    words = int(trellis_tile_u32(marker))
    plane = (H // 16) * (I // 16) * words
    empty = torch.empty(0, dtype=tier.w13_global_scale.dtype, device=tier.w13.device)
    return replace(tier, w13=tier.w13.reshape(-1)[:plane], w2=tier.w2.reshape(-1)[:plane], num_experts=experts,
                   w13_global_scale=empty, w2_global_scale=empty)


def legacy_bind(launch, layer: SlotLayer):
    """Bind a base program on CuteAFD's legacy layout: tier counts E, stride E x T, identity global_to_combined,
    descriptor columns = expert ids (-1 padding), rotations replicated per tier copy, projection-tight storage.
    One code = the canonical flat form [x, x] (slot 1 resident-empty)."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
        MixedTrellisRotations,
        bind_mixed_trellis,
        build_projection_tiered_maps,
    )

    spec = layer.spec
    E = spec.experts
    (gate, up, down), _ = legacy_layout(spec, E)
    T = 2
    tiers = [replace(t, num_experts=E) for t in layer.tiers]
    if len(tiers) == 1:
        tiers.append(_empty_like(tiers[0], layer.markers[0], E))
    device = layer.descriptor.device
    mapping, descriptor = build_projection_tiered_maps(gate if spec.gated else None, up, down, tier_slots=(E,) * T,
                                                      device=device)
    counts = spec.counts() + ((0, 0, 0),) * (T - len(spec.codes))
    rot = layer.rotations

    def rep(t):
        return None if t is None else t.repeat(T, 1).contiguous()

    suh = (lambda t: t[:1].contiguous()) if launch.broadcast_suh else rep
    gate_suh = suh(rot.gate_suh)
    up_suh = gate_suh if launch.broadcast_suh and rot.gate_suh is not None else suh(rot.up_suh)
    rotations = MixedTrellisRotations(intermediate=rep(rot.intermediate), gate_suh=gate_suh, up_suh=up_suh,
                                      down_svh=rep(rot.down_svh))
    return bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                              gate_experts=(counts[0][0], counts[1][0]), up_experts=(counts[0][1], counts[1][1]))


def slot_layer(spec: LayerSpec, w: Weights) -> SlotLayer:
    """The slot ABI form of one layer for a general backend (D10: no per-slot replicas)."""
    E = spec.experts
    tiers = tuple(w.slot(c, [e for e in range(E) if spec.fc1[e] == s], [e for e in range(E) if spec.fc2[e] == s])
                  for s, c in enumerate(spec.codes))
    desc = torch.tensor(spec.slot_descriptor(), dtype=torch.int32, device=w.device)
    return SlotLayer(spec, tuple(MARKERS[c] for c in spec.codes), tiers, spec.counts(), desc,
                     torch.arange(E, dtype=torch.int32, device=w.device), w.rot, E, w.sentinel)


# ------------------------------------------------------------------------------------------ programs and routes
def _record_compile():
    """Context: the kernel objects compile_mixed_trellis plans (the in-process plan cache is cleared first)."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt

    class Rec:
        def __enter__(self):
            self.seen, self.real = [], mt.b12x_compile
            mt._CACHE.clear()

            def rec(kernel, *a, **k):
                self.seen.append(kernel)
                return self.real(kernel, *a, **k)

            mt.b12x_compile = rec
            return self

        def __exit__(self, *exc):
            mt.b12x_compile = self.real

    return Rec()


def route_of(kernel, launch, capacity: int) -> dict:
    """What a capacity's program resolves to (review #3839; kit-v8 h2.route_of): kernel class, tiles, block, decode
    schedule; routed INT8 decode: per GEMM [nt, b_sub] of the capacity's bucket (b_sub 0 = cooperative)."""
    out = dict(kernel=type(kernel).__name__ if kernel is not None else None, capacity=capacity,
               tile=[launch.fc1_tile_k, launch.fc1_tile_n, launch.fc2_tile_k, launch.fc2_tile_n],
               block=launch.moe_block_size, schedule=getattr(launch, "decode_schedule", None),
               a8_decode=bool(getattr(launch, "fitq_a8_decode", False)))
    if kernel is not None and hasattr(kernel, "fc1_routes"):
        def pick(rs):
            return next((list(r[1]) for r in rs if capacity <= r[0]), None)

        out.update(fc1=pick(kernel.fc1_routes), fc2=pick(kernel.fc2_routes), tile_words=list(kernel.tile_words),
                   routes=[[r[0], list(r[1]), list(r[2])] for r in kernel.routes])
    for name in ("ws_coop_fc2", "ws_m128_fc1", "ws_m128_fc2", "ws_fp16_gate", "ws_dynamic_tiles"):
        if kernel is not None and hasattr(kernel, name):
            out[name] = bool(getattr(kernel, name))
    return out


def _functions(blob: bytes) -> tuple[str, ...]:
    """Sorted SHA-256 (16 hex) of every function's .text in every CUDA ELF image of an object (kit-v8 textcmp)."""
    out, i = [], 0
    while (i := blob.find(b"\x7fELF", i)) >= 0:
        if len(blob) >= i + 64 and struct.unpack_from("<H", blob, i + 18)[0] == 190:
            off, = struct.unpack_from("<Q", blob, i + 40)
            size, n, si = struct.unpack_from("<HHH", blob, i + 58)
            h = [struct.unpack_from("<IIQQQQIIQQ", blob, i + off + k * size) for k in range(n)]
            st = i + h[si][4]
            for s in h:
                name = blob[st + s[0]:blob.find(b"\0", st + s[0])]
                if name.startswith(b".text.") and s[1] != 8:
                    out.append(hashlib.sha256(blob[i + s[4]:i + s[4] + s[5]]).hexdigest()[:16])
        i += 4
    return tuple(sorted(out))


def code_hash(launch) -> str | None:
    """Machine-code identity of a program from its cached objects (None without the disk cache)."""
    root = os.environ.get("B12X_COMPILE_CACHE_DIR")
    if not root:
        return None
    keys = [p.key for c in (getattr(launch, "compiled", None), getattr(getattr(launch, "topk_sum", None),
                                                                      "compiled", None))
            for p in getattr(c, "__b12x_programs__", ())]
    if not keys:
        return None
    h = hashlib.sha256()
    for k in sorted(keys):
        path = os.path.join(root, k[:2], f"{k}.o")
        if not os.path.exists(path):
            return None
        h.update(repr(_functions(open(path, "rb").read())).encode())
    return h.hexdigest()[:32]


def program_key(model, path, capacity, kind, codes) -> str:
    return f"{model}:{path}:{capacity}:{kind}:{'+'.join(codes)}"


# -------------------------------------------------------------------------------------------------------- timing
def make_routes(model: str, rows: int, dist: str, n: int, seed: int = 5):
    """Routed inputs of a group (kit-v8 run2.routes, copied): uniform deals experts without repeats while rows x
    top-k x 2 <= E; zipf draws by 1/rank popularity over a seeded permutation."""
    m = MODELS[model]
    E, K = m.experts, m.topk
    g = torch.Generator().manual_seed(seed + 1009 * rows + (0 if dist == "uniform" else 7))
    pop = 1.0 / torch.arange(1, E + 1) if dist != "uniform" else torch.ones(E)
    pop = pop[torch.randperm(E, generator=g)]
    out, deck = [], []
    for _ in range(n):
        if dist == "uniform" and rows * K * 2 <= E:
            if len(deck) < rows * K:
                deck = torch.randperm(E, generator=g).tolist()
            ids = torch.tensor([deck.pop() for _ in range(rows * K)]).view(rows, K)
        else:
            ids = torch.multinomial(pop.expand(rows, E), K, generator=g)
        w = torch.softmax(torch.randn(rows, K, generator=g), 1)
        x = 0.0125 * torch.randn(rows, m.hidden, generator=g)
        out.append((x, w, ids))
    return out


def n_inputs(path: str, rows: int) -> int:
    return 2 if path.endswith("p") else 16 if rows == 1 else 8


class Nvml:
    """Clock-event reasons of the timed GPU, sampled after every timed run (COMMON section 5: RTX allows idle, app
    clock and power cap bits; Spark only idle and app clock). Without pynvml the rows say "not sampled"."""

    ALLOWED = {"sm120": 0x1 | 0x2 | 0x4, "sm121": 0x1 | 0x2}

    def __init__(self, arch: str):
        self.allowed, self.h, self.masks = self.ALLOWED[arch], None, []
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("BENCH_NVML_INDEX", "0")))
        except Exception:  # noqa: BLE001
            self.h = None

    def sample(self):
        if self.h is not None:
            get = getattr(self.nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or \
                self.nv.nvmlDeviceGetCurrentClocksThrottleReasons
            self.masks.append(int(get(self.h)))

    def take(self) -> dict:
        if self.h is None:
            return {"nvml": "not sampled"}
        masks, self.masks = sorted(set(self.masks)), []
        return {"reasons": [hex(m) for m in masks], "nvml_ok": not any(m & ~self.allowed for m in masks)}


def time_arms(graphs: dict[str, list], replays: int, runs: int, flush: torch.Tensor, alias: dict[str, str],
              sample=None):
    """{arm: median of per-run medians (us)}; arms interleaved replay by replay (start rotating), L2 flushed
    before each replay outside the timed events. ``alias``: arms timed with another arm's graphs (A/A copies)."""
    names = list(graphs) + list(alias)
    per_run = {k: [] for k in names}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(runs):
        samples = {k: [] for k in names}
        for r in range(replays):
            for j in range(len(names)):
                k = names[(r + j) % len(names)]
                gs = graphs[alias.get(k, k)]
                flush.zero_()
                start.record()
                gs[r % len(gs)].replay()
                end.record()
                end.synchronize()
                samples[k].append(start.elapsed_time(end) * 1000.0)
        for k in names:
            per_run[k].append(statistics.median(samples[k]))
        if sample is not None:
            sample()
    return {k: statistics.median(v) for k, v in per_run.items()}, per_run


# -------------------------------------------------------------------------------------------------------- runner
class Runner:
    def __init__(self, args):
        self.a = args
        self.arch = args.arch
        self.general = load_general(args.general)
        self.out = open(args.out, "a") if args.out else None
        self.programs: dict[str, tuple] = {}
        self.forms: dict[tuple, object] = {}
        self.manifest_in = json.load(open(args.base_manifest)) if args.base_manifest else None
        self.manifest_out: dict[str, str] = {}
        self.bufs: dict[str, object] = {}

    def write(self, **row):
        line = json.dumps(row, default=str)
        print(line, flush=True)
        if self.out:
            self.out.write(line + "\n")
            self.out.flush()

    # ---------------------------------------------------------------- programs
    def program(self, model, path, capacity, kind, codes):
        """(launch, kernel, route) of a base program (codes = tier0, tier1) or a general one (codes = slots)."""
        key = program_key(model, path, capacity, kind, codes)
        if key in self.programs:
            return self.programs[key]
        opts = planner_options(model, path, capacity, self.arch)
        with _record_compile() as rec:
            if kind == "general":
                base = {k: v for k, v in opts.items() if k not in ("tier0_num_experts", "tier1_num_experts")}
                launch = self.general.compile(base, [MARKERS[c] for c in codes])
            else:
                from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis

                launch = compile_mixed_trellis(**dict(opts, tier0_bits=MARKERS[codes[0]],
                                                      tier1_bits=MARKERS[codes[1]]))
        kernel = next((k for k in rec.seen if type(k).__name__.startswith(("W4A16", "Fitq"))), None)
        route = route_of(kernel, launch, capacity)
        if kind == "general" and hasattr(self.general, "route"):
            route.update(self.general.route(launch, capacity) or {})
        h = code_hash(launch)
        if kind != "general":
            if h is None and (self.a.write_manifest or self.manifest_in is not None):
                raise SystemExit(f"base program {key}: no machine-code hash (compile cache root or cached objects "
                                 "missing), so the frozen-base manifest can be neither written nor checked")
            if self.manifest_in is not None and self.manifest_in.get(key) is None:
                raise SystemExit(f"base program {key}: the frozen-base manifest has no hash for it")
            self.manifest_out[key] = h
            if self.manifest_in is not None and self.manifest_in.get(key) != h:
                raise SystemExit(f"base program {key}: machine code {h} differs from the frozen base "
                                 f"{self.manifest_in.get(key)}")
        self.programs[key] = (launch, kernel, route)
        self.write(kind="program", key=key, route=route, code_hash=h)
        return self.programs[key]

    def resolve(self, model, path):
        """Flat-form resolver: the first form the base plans (a refusal is a planner ValueError)."""
        def go(code, set_name):
            ck = (model, path, code, set_name)
            if ck not in self.forms:
                errs = []
                for form, program, tier in flat_forms(code, set_name):
                    try:
                        for cap in capacities(model, path):
                            self.program(model, path, cap, "base", program)
                    except ValueError as e:
                        errs.append(f"{form}: {str(e)[:160]}")
                        continue
                    self.forms[ck] = (form, program, tier)
                    self.write(kind="form", model=model, path=path, set=set_name, code=code, form=form,
                               program=list(program), rejected=errs)
                    break
                else:
                    self.forms[ck] = "no form plans: " + " | ".join(errs)
                    self.write(kind="form", model=model, path=path, set=set_name, code=code, form=None,
                               rejected=errs)
            return self.forms[ck]
        return go

    def planned(self):
        a = self.a
        for model in a.models.split(","):
            for set_name in a.sets_list:
                for path in a.paths.split(","):
                    rows_list = [int(r) for r in a.rows.split(",")] if a.rows else default_rows(path)
                    rows_list = [r for r in rows_list if r <= max(capacities(model, path))
                                 and (r > 128) == path.endswith("p")]
                    for rows in rows_list:
                        for dist in a.dists.split(","):
                            yield model, set_name, path, rows, dist

    def compile_all(self):
        """Compile (or, offline, plan) every program the selected groups need; general programs too."""
        n_ok = n_bad = 0
        for model, set_name, path, rows, dist in self.planned():
            if dist != self.a.dists.split(",")[0]:
                continue
            try:
                g = plan_group(model, path, set_name, rows, dist, self.general, self.resolve(model, path),
                               self.a.correctness)
                for arm in g.arms.values():
                    if arm.kind == "flat":
                        continue
                    try:
                        self.program(model, path, g.capacity, "general" if arm.kind == "general" else "base",
                                     arm.program)
                        n_ok += 1
                    except ValueError as e:
                        n_bad += 1
                        self.write(kind="refused", model=model, path=path, set=set_name, capacity=g.capacity,
                                   arm=arm.name, error=str(e)[:300])
                for k, why in g.refused.items():
                    self.write(kind="refused", model=model, path=path, set=set_name, capacity=g.capacity, arm=k,
                               error=why)
            except Exception as e:  # noqa: BLE001 - report and keep going
                n_bad += 1
                self.write(kind="error", model=model, path=path, set=set_name, rows=rows,
                           error=f"{type(e).__name__}: {str(e)[:400]}")
        self.write(kind="compiled", programs=len(self.programs), ok=n_ok, refused_or_failed=n_bad)

    # ---------------------------------------------------------------- timing
    def time_all(self):
        a = self.a
        dev = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(dev)
        cc = torch.cuda.get_device_capability(dev)
        if cc != {"sm120": (12, 0), "sm121": (12, 1)}[self.arch]:
            raise SystemExit(f"--arch {self.arch} but the GPU is {cc}")
        flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
        live = aligned((1,), torch.int32, dev, lambda t: t.fill_(1))
        weights: dict[str, Weights] = {}
        last_set = None
        nvml = Nvml(self.arch)
        from b12x.moe._shared.kernels.w4a16.mixed_trellis import make_mixed_trellis_buffers, run_bound_mixed_trellis

        for model, set_name, path, rows, dist in self.planned():
            if set_name != last_set:      # fixtures live for one set (all its paths and rows)
                for w in weights.values():
                    w.drop()
                torch.cuda.empty_cache()
                last_set = set_name
            w = weights.setdefault(model, Weights(model, dev))
            t0 = time.monotonic()
            try:
                g = plan_group(model, path, set_name, rows, dist, self.general, self.resolve(model, path),
                               a.correctness)
            except Exception as e:  # noqa: BLE001
                self.write(kind="error", model=model, path=path, set=set_name, rows=rows, dist=dist,
                           error=f"{type(e).__name__}: {str(e)[:400]}")
                continue
            for k, why in g.refused.items():
                self.write(kind="refused", model=model, path=path, set=set_name, rows=rows, arm=k, error=why)
            if not g.arms:
                continue
            cap = g.capacity
            n = n_inputs(path, rows)
            inputs = make_routes(model, rows, dist, n)
            put = lambda t, dt: aligned(tuple(t.shape), dt, dev, lambda o: o.copy_(t))  # noqa: E731
            dev_inputs = []
            for x, wt, ids in inputs:
                if path == "a8d" and cap > rows:      # live_rows graph over capacity-sized buffers
                    reps = (cap + rows - 1) // rows
                    x, wt, ids = (t.repeat(reps, *([1] * (t.dim() - 1)))[:cap] for t in (x, wt, ids))
                dev_inputs.append((put(x, torch.bfloat16), put(wt.float(), torch.float32), put(ids.int(), torch.int32)))
            live.fill_(rows)
            graphs, meta, keep, alias = {}, {}, [], {}
            for name, arm in g.arms.items():
                if name.endswith(" again"):
                    alias[name] = name[: -len(" again")]
                    continue
                try:
                    kind = "general" if arm.kind == "general" else "base"
                    launch, kernel, route = self.program(model, path, cap, kind, arm.program)
                    if arm.kind == "general":
                        binding = self.general.bind(launch, slot_layer(arm.layer, w))
                        bkey = program_key(model, path, cap, kind, arm.program)
                        if bkey not in self.bufs:
                            self.bufs[bkey] = self.general.buffers(launch, dev, int(props.multi_processor_count))
                        bufs = self.bufs[bkey]

                        def fn(i, b=binding, f=bufs):
                            xi, wi, ii = dev_inputs[i]
                            return self.general.run(xi, wi, ii, b, f, live if path == "a8d" else None)
                    else:
                        binding = legacy_bind(launch, slot_layer(arm.layer, w))
                        bkey = program_key(model, path, cap, kind, arm.program)
                        if bkey not in self.bufs:
                            self.bufs[bkey] = make_mixed_trellis_buffers(launch, device=dev,
                                                                         sms=int(props.multi_processor_count))
                        bufs = self.bufs[bkey]

                        def fn(i, b=binding, f=bufs):
                            xi, wi, ii = dev_inputs[i]
                            if path == "a8d":
                                return run_bound_mixed_trellis(xi, wi, ii, b, f, live_rows_ptr=live)
                            return run_bound_mixed_trellis(xi, wi, ii, b, f)
                    for i in range(n):
                        y = fn(i)
                    torch.cuda.synchronize()
                    y = fn(0)[:rows]
                    torch.cuda.synchronize()
                    if not bool(torch.isfinite(y).all()):
                        raise RuntimeError("output not finite")
                    gs = []
                    for i in range(n):
                        cg = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg):
                            fn(i)
                        gs.append(cg)
                    graphs[name] = gs
                    meta[name] = dict(form=arm.form, program=list(arm.program), route=route)
                    keep.append((binding, bufs, fn))
                except Exception as e:  # noqa: BLE001 - one arm fails, the others still time
                    self.write(kind="arm error", model=model, path=path, set=set_name, rows=rows, dist=dist, arm=name,
                               error=f"{type(e).__name__}: {str(e)[:400]}")
            alias = {k: v for k, v in alias.items() if v in graphs}
            if not graphs:
                continue
            for gs in graphs.values():      # warm the clocks on the cell's own arms
                for cg in gs:
                    cg.replay()
            torch.cuda.synchronize()
            tries = []
            for attempt in range(1 + max(a.confirm, 0)):
                us, runs = time_arms(graphs, a.replays if not path.endswith("p") else a.prefill_replays, a.runs,
                                     flush, alias, nvml.sample)
                cells = self._score(g, us, inputs, rows)
                tries.append((us, runs, cells))
                if attempt >= a.confirm or not any(needs_confirm(c) for c in cells.values()):
                    break
            us, runs, cells = tries[-1]
            if len(tries) > 1:      # borderline: judge on the mean ratio over the tries
                for pat, c in cells.items():
                    for k in ("vs_paired", "vs_flat"):
                        if k in c:
                            vals = [t[2][pat][k] for t in tries if k in t[2][pat]]
                            aas = [t[2][pat]["aa"] for t in tries]
                            c[k + "_tries"] = vals
                            c[k] = round(statistics.mean(vals), 4)
                            c["verdict_" + k] = verdict(c[k], statistics.mean(aas))
            head = dict(model=model, path=path, set=set_name, rows=rows, dist=dist, capacity=cap, arch=self.arch,
                        tries=len(tries), **nvml.take())
            for name in list(graphs) + list(alias):
                self.write(kind="arm", **head, arm=name, us=round(us[name], 3), runs_us=[round(v, 3) for v in runs[name]],
                           **meta.get(alias.get(name, name), {}))
            for pat, c in cells.items():
                self.write(kind="cell", **head, **c)
            self.write(kind="group", **head, seconds=round(time.monotonic() - t0, 2), arms=len(graphs) + len(alias))
            del graphs, keep

    def _score(self, g: Group, us: dict, inputs, rows) -> dict:
        flat_us = {name.split(":", 1)[1]: t for name, t in us.items() if name.startswith("flat:")
                   and not name.endswith(" again")}
        again = [k for k in us if k.endswith(" again")]
        aa = abs(us[again[0]] - us[again[0][: -len(" again")]]) / us[again[0][: -len(" again")]] if again else 0.0
        m = MODELS[g.model]
        block = planner_options(g.model, g.path, g.capacity, self.arch)["moe_block_size"]
        n2 = (m.hidden // 16) * (m.inter // 16)
        n1 = (2 if m.gated else 1) * n2
        out = {}
        for pat, layer in g.cells.items():
            act = [layer.active(ids) for _, _, ids in inputs]
            wk = [layer.work(ids, block, n1, n2) for _, _, ids in inputs]
            mean = lambda ds: {c: statistics.mean(d[c] for d in ds) for c in layer.codes}  # noqa: E731
            fl = statistics.mean(floor_us(g.model, layer, ids, self.arch) for _, _, ids in inputs)
            out[pat] = score_cell(layer, us, flat_us, aa, pat, mean(act), mean(wk), fl)
        return out

    def finish(self):
        if self.a.write_manifest:
            missing = sorted(k for k, v in self.manifest_out.items() if v is None)
            if missing:
                raise SystemExit(f"manifest not written: {len(missing)} base programs without a hash, e.g. {missing[0]}")
            with open(self.a.write_manifest, "w") as f:
                json.dump(self.manifest_out, f, indent=1, sort_keys=True)


# --------------------------------------------------------------------------------------------------- plan-only
def plan_only(args):
    """Offline: every program's dispatch and route on the AOT target, no compile, no GPU."""
    import pytest

    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
    from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher

    mp = pytest.MonkeyPatch()
    _aot_dispatcher(mp)       # fakes b12x_compile, top-k sums and the CUDA queries
    target = aot_target.TARGETS[args.arch]
    mp.setattr(aot_target, "_ACTIVE_TARGET", target)
    mp.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (target.major, target.minor))
    args.cache_only = False
    r = Runner(args)
    try:
        r.compile_all()
    finally:
        mp.undo()
        del mt


# ------------------------------------------------------------------------------------------ parallel compile
_WORKER: dict = {}


def _compile_worker(job):
    """One program in a pool process (offline target set once per process)."""
    model, path, cap, kind, codes, arch, general = job
    t0 = time.monotonic()
    if "ready" not in _WORKER:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from b12x._lib.aot_target import describe_target

        describe_target(arch)
        _WORKER["ready"] = True
        _WORKER["general"] = load_general(general)
    key = program_key(model, path, cap, kind, codes)
    try:
        opts = planner_options(model, path, cap, arch)
        if kind == "general":
            base = {k: v for k, v in opts.items() if k not in ("tier0_num_experts", "tier1_num_experts")}
            launch = _WORKER["general"].compile(base, [MARKERS[c] for c in codes])
        else:
            from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt

            mt._CACHE.clear()
            launch = mt.compile_mixed_trellis(**dict(opts, tier0_bits=MARKERS[codes[0]], tier1_bits=MARKERS[codes[1]]))
        return dict(kind="compiled program", key=key, code_hash=code_hash(launch), seconds=round(time.monotonic() - t0, 1))
    except BaseException as e:  # noqa: BLE001 - SystemExit too: a lost task would hang the pool
        return dict(kind="compile error", key=key, error=f"{type(e).__name__}: {str(e)[:400]}",
                    seconds=round(time.monotonic() - t0, 1))


def compile_parallel(a, argv) -> int:
    """List every program through the offline plan (a child process: the plan fakes the compiler), then compile
    them in a spawn pool of ``--jobs`` processes. Returns the number of failed programs."""
    import multiprocessing as mp
    import subprocess

    keep = [x for x in argv if x not in ("--compile-only",)]
    drop_next = {"--jobs", "--out", "--write-manifest", "--base-manifest"}
    plan_argv, skip = [], False
    for x in keep:
        if skip:
            skip = False
            continue
        if x in drop_next:
            skip = True
            continue
        if any(x.startswith(d + "=") for d in drop_next):
            continue
        plan_argv.append(x)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    res = subprocess.run([sys.executable, os.path.abspath(__file__), "--plan-only", *plan_argv], capture_output=True,
                         text=True, env=env)
    if res.returncode:
        raise SystemExit(f"offline plan failed: {res.stderr[-2000:]}")
    rows = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
    jobs = []
    for r in rows:
        if r.get("kind") == "program":
            model, path, cap, kind, codes = r["key"].split(":")
            jobs.append((model, path, int(cap), kind, tuple(codes.split("+")), a.arch, a.general))
    out = open(a.out, "a") if a.out else None

    def emit(row):
        line = json.dumps(row)
        print(line, flush=True)
        if out:
            out.write(line + "\n")
            out.flush()

    for r in rows:
        if r.get("kind") in ("form", "refused", "error"):
            emit(r)
    emit(dict(kind="head", mode="compile", arch=a.arch, commit=_commit(), programs=len(jobs), jobs=a.jobs))
    bad, t0 = 0, time.monotonic()
    with mp.get_context("spawn").Pool(max(1, min(a.jobs, len(jobs))), maxtasksperchild=8) as pool:
        for i, r in enumerate(pool.imap_unordered(_compile_worker, jobs)):
            bad += r["kind"] != "compiled program"
            emit(dict(r, done=i + 1, of=len(jobs), elapsed=round(time.monotonic() - t0)))
    emit(dict(kind="compiled", programs=len(jobs), failed=bad))
    return bad


# ----------------------------------------------------------------------------------------------------- report
def report(path: str) -> str:
    """Markdown base tables per (arch, path, model) from a results file."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    cells = [r for r in rows if r.get("kind") == "cell"]
    arms = [r for r in rows if r.get("kind") == "arm"]
    gm = lambda xs: math.exp(statistics.mean(math.log(x) for x in xs)) if xs else float("nan")  # noqa: E731
    out = []
    keys = sorted({(r["arch"], r["path"], r["model"]) for r in cells})
    for arch, p, model in keys:
        cs = [c for c in cells if (c["arch"], c["path"], c["model"]) == (arch, p, model)]
        out.append(f"\n### {arch} {p} {model}: {len(cs)} cells\n")
        out.append("| set | pattern | rows | dist | cap | E us | paired M/E | general M/E | vs paired | vs flat "
                   "| E/floor | f nominal | w work |")
        out.append("|---|---|---:|---|---:|---:|---:|---:|---|---|---:|---|---|")
        for c in sorted(cs, key=lambda c: (c["set"], c["pattern"], c["rows"], c["dist"])):
            fmt = lambda v: "" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
            vp = f"{fmt(c.get('vs_paired'))} {c.get('verdict_vs_paired', '')}".strip()
            vf = f"{fmt(c.get('vs_flat'))} {c.get('verdict_vs_flat', '')}".strip()
            out.append(f"| {c['set']} | {c['pattern']} | {c['rows']} | {c['dist']} | {c['capacity']} "
                       f"| {fmt(c.get('E'))} | {fmt(c.get('paired_M_over_E'))} | {fmt(c.get('general_M_over_E'))} "
                       f"| {vp} | {vf} | {fmt(c.get('E_over_floor'))} "
                       f"| {' '.join(f'{k}={v:.2f}' for k, v in c['f_nominal'].items())} "
                       f"| {' '.join(f'{k}={v:.2f}' for k, v in c['w_work'].items())} |")
        pm = [c["paired_M_over_E"] for c in cs if "paired_M_over_E" in c]
        gmv = [c["general_M_over_E"] for c in cs if "general_M_over_E" in c]
        slow = [c for c in cs if c.get("paired_slower_than_every_flat")]
        verdicts = [c.get(k) for c in cs for k in ("verdict_vs_paired", "verdict_vs_flat") if c.get(k)]
        out.append(f"\npaired M/E geomean {gm(pm):.4f} (max {max(pm, default=float('nan')):.4f}, {len(pm)} cells); "
                   f"general M/E geomean {gm(gmv):.4f} ({len(gmv)} cells); verdicts: "
                   f"{ {v: verdicts.count(v) for v in sorted(set(verdicts))} }; paired slower than every one of its "
                   f"flats in {len(slow)} cells: {sorted({(c['set'], c['pattern']) for c in slow})[:12]}")
        fl = {}
        for r in arms:
            if (r["arch"], r["path"], r["model"]) == (arch, p, model) and r["arm"].startswith("flat:") \
                    and not r["arm"].endswith(" again"):
                fl.setdefault((r["arm"][5:], r["rows"]), []).append(r["us"])
        codes = by_bytes({c for c, _ in fl})
        rws = sorted({r for _, r in fl})
        out.append("\nflat (single-code) times, median over groups (us):\n")
        out.append("| code | " + " | ".join(str(r) for r in rws) + " |")
        out.append("|---|" + "---:|" * len(rws))
        for c in codes:
            out.append(f"| {c} | " + " | ".join(f"{statistics.median(fl[c, r]):.1f}" if (c, r) in fl else ""
                                                 for r in rws) + " |")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------------- main
def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--models", default="q4,glmf")
    p.add_argument("--paths", default="a8d,a16d,a8p,a16p")
    p.add_argument("--sets", default="all", help="comma list of T1..T6, P:<lo>+<hi>, 'P' (all pairs), 'all'")
    p.add_argument("--rows", default="", help="override the path's live rows")
    p.add_argument("--dists", default="uniform,zipf")
    p.add_argument("--arch", default=os.environ.get("JUDGE_ARCH", "sm120"), choices=("sm120", "sm121"))
    p.add_argument("--general", default="auto", help="auto | none | paired-proxy | module:factory")
    p.add_argument("--correctness", action="store_true", help="also the aligned and perm patterns")
    p.add_argument("--replays", type=int, default=40)
    p.add_argument("--prefill-replays", type=int, default=8)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--confirm", type=int, default=2, help="extra tries for borderline or slower cells")
    p.add_argument("--out", default="")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--jobs", type=int, default=1, help="compile-only: processes in the compile pool")
    p.add_argument("--cache-only", action="store_true", help="timing: a program missing from the cache ends the run")
    p.add_argument("--base-manifest", default="")
    p.add_argument("--write-manifest", default="")
    p.add_argument("--spark-mem-fraction", type=float, default=float(os.environ.get("SPARK_MEM_FRACTION", "0.5")))
    p.add_argument("--report", default="")
    a = p.parse_args(argv)
    names = []
    for s in a.sets.split(","):
        names += list(TRIPLES) + [k for k in SETS if k.startswith("P:")] if s == "all" else \
            [k for k in SETS if k.startswith("P:")] if s == "P" else [s]
    unknown = [s for s in names if s not in SETS]
    if unknown:
        p.error(f"unknown sets {unknown}")
    a.sets_list = list(dict.fromkeys(names))
    if a.replays <= 0 or a.runs <= 0 or a.prefill_replays <= 0:
        p.error("--replays, --prefill-replays and --runs must be positive")
    return a


def main(argv=None):
    a = parse(argv)
    if a.report:
        print(report(a.report))
        return
    if a.plan_only:
        return plan_only(a)
    if a.compile_only and a.jobs > 1:
        return 1 if compile_parallel(a, list(sys.argv[1:] if argv is None else argv)) else 0
    if a.compile_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from b12x._lib.aot_target import describe_target

        describe_target(a.arch)
        r = Runner(a)
        r.write(kind="head", mode="compile", arch=a.arch, commit=_commit(), general=getattr(r.general, "name", None))
        r.compile_all()
        r.finish()
        return
    torch.cuda.init()
    from b12x._lib import compiler

    compiler._DEVICE_UUID_KEYS[0] = ("device_uuid", f"offline-{a.arch}")      # keys of the offline compile
    if a.cache_only:
        def refuse(*_x, **k):
            raise SystemExit("a program is missing from the cache: " + str(k.get("compile_spec"))[:300])
        compiler._call_cute_compile = refuse
    if a.arch == "sm121":
        torch.cuda.set_per_process_memory_fraction(a.spark_mem_fraction, 0)
    r = Runner(a)
    props = torch.cuda.get_device_properties(0)
    r.write(kind="head", mode="time", arch=a.arch, device=props.name, sms=props.multi_processor_count,
            commit=_commit(), general=getattr(r.general, "name", None), args={k: v for k, v in vars(a).items()
                                                                             if k != "sets_list"},
            sets=a.sets_list, base_manifest=a.base_manifest or None)
    with torch.inference_mode():
        r.time_all()
    r.finish()
    r.write(kind="done")


def _commit() -> str | None:
    import subprocess

    if os.environ.get("BENCH_COMMIT"):
        return os.environ["BENCH_COMMIT"]
    try:
        return subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    sys.exit(main())
