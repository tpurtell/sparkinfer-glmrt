"""fq5p5 (5.5 bits per weight) on the FITQ 2.0 slot kernels, class X: 16-bit and INT8 decode, 16-bit and INT8 prefill,
bitwise on the GPU; and fq5 on the INT8 decode, where it too is a class X code.

Expert shapes are those Hy4-flash and GLM-5.3-Flash use per chip (one and two RTX cards; 1, 2 and 4 or 2 and 4 Spark
ranks), with their SwiGLU limit, output type and tiles; width 384 is the one with 128-wide tiles. The layers
(:data:`LAYERS`) hold fq5p5 alone, with one, two and three other codes (fq0p5 has the smallest tile, fq6 the largest),
and with FC1 and FC2 in different codes, which leaves slots without gate / up or without down experts.
:data:`INT8_LAYERS` adds fq5 without fq5p5.

Oracles: the independent 16-bit routed oracle, the same with the NumPy INT8 decode GEMM
(``tests._reference.fitq2_routed_a8_decode``) and the independent CPU emulation of the INT8 prefill, all on
``tests._reference.fitq2_trellis``; and the dense fq5p5 kernels on the same weight bytes.

Scratch buffers and output rows a run must not touch hold ordinary numbers: NaN would hide a wrong write that a later
NaN-propagating read turns into the same NaN. The guard-page tests put an unmapped page right behind, or right in
front of, every weight, input, scratch and output buffer, which finds reads through TMA that memcheck does not see."""
from __future__ import annotations

import copy
import functools
import os
import re
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path

import cutlass.cute as cute  # module level: CuTe resolves a kernel's annotations in the module's globals
import numpy as np
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a8_host as h8
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_ws_a16_host as h16
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots, route_pack_capacity
from tests._reference import fitq2_routed_a8_decode as a8ref
from tests._reference import fitq2_trellis as ref2
from tests.moe import test_fitq2_routed_a8_decode as a8r_test
from tests.moe import test_fitq2_slots_a8_decode as a8t
from tests.moe import test_fitq2_slots_ws_a8 as ws8
from tests.moe import test_fitq_q_routed_experts as q
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

FQ5P5 = 10355
SPARK = _sm12x_available() and torch.cuda.get_device_capability()[1] == 1
SWIGLU_LIMIT = 10.0
# id: (hidden, width, experts, top-k). Fewer experts than the models have; every expert gets routes.
SHAPES = {
    True: {"hy4-1536": (1536, 1536, 20, 16), "hy4-768": (1536, 768, 20, 16), "hy4-384": (1536, 384, 20, 16),
           "glm-1024": (4096, 1024, 12, 8), "glm-512": (4096, 512, 12, 8)},
    False: {"hy4-1536": (1536, 1536, 20, 16), "hy4-768": (1536, 768, 20, 16),
            "glm-2048": (4096, 2048, 12, 8), "glm-1024": (4096, 1024, 12, 8)},
}[SPARK]
SMALLEST = "hy4-384" if SPARK else "hy4-768"
# name: (codes of gate and up, codes of down), dealt to the experts in a shuffled, separate order per side.
LAYERS = {
    "only": (("fq5p5",), ("fq5p5",)),
    "with-fq0p5": (("fq0p5", "fq5p5"),) * 2,
    "with-fq6": (("fq5p5", "fq6"),) * 2,
    "with-fq0p5-fq6": (("fq0p5", "fq5p5", "fq6"),) * 2,
    "with-fq0p5-fq5-fq6": (("fq0p5", "fq5", "fq5p5", "fq6"),) * 2,
    "fc1-only": (("fq5p5",), ("fq0p5", "fq6")),
    "fc2-only": (("fq0p5", "fq6"), ("fq5p5",)),
}
# Layers of class X on the INT8 decode only: fq5 without fq5p5, and the four codes of a 4-bit GLM-5.3-Flash package.
INT8_LAYERS = {
    "fq5-only": (("fq5",), ("fq5",)),
    "fq5-with-fq4": (("fq4", "fq5"),) * 2,
    "fq5-with-fq2p5-fq3p5-fq4p5": (("fq2p5", "fq3p5", "fq4p5", "fq5"),) * 2,
    "fq5-with-fq5p5": (("fq5", "fq5p5"), ("fq5p5", "fq5")),
    "fq5-fc1-only": (("fq5",), ("fq3", "fq4")),
    "fq5-fc2-only": (("fq3", "fq4"), ("fq5",)),
}
LAYERS.update(INT8_LAYERS)
SHARED_LAYERS = [name for name in LAYERS if name not in INT8_LAYERS]
DECODE_CAPS, PREFILL_CAPS = (1, 16, 80, 128), (256, 1024, 2048, 2752, 4096)
A8_DECODE_CAPS = (1, 4, 16, 64)
PATHS = ("a16_decode", "a16_prefill", "a8_prefill", "a8_decode")
FULL_CAP = {"a16_decode": 128, "a8_decode": 64, "a16_prefill": 1024, "a8_prefill": 1024}
# FP16 bit patterns the scratch buffers hold before a run (1.60 and -4.69), and an output value no run gives.
FILLS, UNTOUCHED = (0x3E66, -0x3B4F), 7.25
SCRATCH = ("rotation_gate", "rotation_up", "fc1", "activated", "fc2")

for _table in (a8t.MARKERS, ws8.MARKERS):
    _table.update(fq5=1035, fq5p5=FQ5P5)
ws8._PROJ = a8t._PROJ       # the same projections, built once


@functools.lru_cache(maxsize=400)
def _decoded(decode, streams, code):
    return decode(streams, code).to(torch.uint8)


@pytest.fixture(autouse=True)
def _cached_reference_decoder(monkeypatch):
    """The reference decoder reads each projection several times; remember its codes."""
    for module in (ref2, base.lowref):
        real = module.decode_codes
        monkeypatch.setattr(module, "decode_codes", lambda streams, code, real=real: (
            _decoded(real, streams, code).to(torch.int64) if isinstance(streams, bytes) else real(streams, code)))


_SHAPE_IN_USE = [None]


def _keep_one_shape(shape):
    """Projections, programs and buffers of one shape at a time stay in memory."""
    if _SHAPE_IN_USE[0] != shape:
        _SHAPE_IN_USE[0] = shape
        a8t._PROJ.clear()
        _LAUNCH.clear()
        _layer.cache_clear()
        torch.cuda.empty_cache()


def _tile(width):
    n = 256 if width % 256 == 0 else 128
    return (64, n, 64, n)


def _deal(codes, experts, seed):
    """``experts`` codes, each of ``codes`` about equally often, shuffled."""
    order = torch.randperm(experts, generator=torch.Generator().manual_seed(seed)).tolist()
    out = [None] * experts
    for i, e in enumerate(order):
        out[e] = codes[i % len(codes)]
    return out


@functools.lru_cache(maxsize=None)
def _layer(shape, name, a8, order="input_major"):
    """``(bindable layer, (gate, up, down) projections, full rotations)``."""
    hidden, width, experts, _ = SHAPES[shape]
    fc1, fc2 = (_deal(codes, experts, 1160 + side) for side, codes in enumerate(LAYERS[name]))
    codes = a8t.by_bytes(fc1 + fc2)
    slots = [tuple(codes.index(c) for c in side) for side in (fc1, fc2)]
    if a8:
        ws8.PREP_TILE = _tile(width)
        layer, projections = ws8.build_layer((hidden, width), codes, *slots, order=order)
        return layer, projections, layer.full_rotations
    layer, (*projections, rotations) = a8t.build_layer((hidden, width, _tile(width)), codes, *slots, order=order)
    return layer, tuple(projections), rotations


_LAUNCH: dict = {}
RUN = {"a16_decode": fs.run_bound_mixed_trellis_slots, "a8_decode": fs.run_bound_mixed_trellis_slots,
       "a16_prefill": h16.run_bound_ws_a16_slots, "a8_prefill": h8.run_fitq2_slots_ws_a8}


def _launch(shape, path, cap, *, order="input_major", slot_class="X", dynamic=None, live=False,
            activation="silu"):
    """``(program, buffers)`` with the options CuteAFD's packager compiles for this chip."""
    key = (shape, path, cap, order, slot_class, dynamic, live, activation, SWIGLU_LIMIT)
    if key in _LAUNCH:
        return _LAUNCH[key]
    hidden, width, experts, top_k = SHAPES[shape]
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    sms, prefill, a8 = int(props.multi_processor_count), path.endswith("prefill"), path == "a8_prefill"
    block = 64 if prefill else 8
    slots = max(max_packed_route_slots(cap * top_k, block, experts),
                route_pack_capacity(cap * top_k, block, experts, topk=top_k)[1])
    form = dict(activations=path.split("_")[0], a8_decode=path == "a8_decode", live_rows=live)
    if prefill:
        form.update(warp_specialized=True, ws_dynamic_tiles=(a8 or not SPARK) if dynamic is None else dynamic)
    elif path == "a16_decode":
        form.update(slot_kernel="generic")
    if a8:
        form.update(a8_schedule="fused", broadcast_suh=True, ws_shared_fc1_rotation=SPARK)
    launch = fs.compile_fitq2_slots(
        size_m=cap, hidden_size=hidden, intermediate_size=width, top_k=top_k, route_num_experts=experts,
        max_m_blocks=(slots + block - 1) // block, sms=sms, workspace_sms=sms,
        max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=_tile(width),
        slot_class=slot_class, trellis_codebook="fitq", tile_order=order, swiglu_limit=SWIGLU_LIMIT, activation=activation,
        moe_block_size=block, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16" if SPARK else "fp32",
        **form)
    assert (launch.path, launch.slot_class) == (path, slot_class)
    make = {"a16_decode": fs.make_slot_buffers, "a8_decode": fs.make_slot_buffers,
            "a16_prefill": h16.make_ws_a16_slot_buffers,
            "a8_prefill": h8.make_fitq2_slots_ws_a8_buffers}[path]
    _LAUNCH[key] = launch, make(launch, device=torch.device("cuda", torch.cuda.current_device()), sms=sms)
    return _LAUNCH[key]


def _bind(path, layer, launch):
    bind = {"a16_decode": fs.bind_mixed_trellis_slots, "a8_decode": fs.bind_mixed_trellis_slots,
            "a16_prefill": h16.bind_ws_a16_slots,
            "a8_prefill": h8.bind_fitq2_slots_ws_a8}[path]
    return bind(layer.tiers, layer.codes, layer.mapping, layer.descriptor, layer.rotations, launch,
                counts=layer.counts)


def _run(path, x, ids, w, bound, buffers, *, fill=FILLS[0]):
    """One run over ordinary scratch contents; the output rows it must leave alone still hold ``UNTOUCHED``."""
    run = RUN[path]
    for field in SCRATCH:
        getattr(buffers, field).view(torch.int16).fill_(fill)
    buffers.output.fill_(UNTOUCHED)
    run(x, w, ids, bound, buffers)
    rows = x.shape[0]
    assert bool((buffers.output[rows:] == UNTOUCHED).all()), f"{path} rows={rows}: wrote behind its rows"
    return buffers.output[:rows].clone()


def _inputs(shape, rows, seed=1160):
    hidden, _, experts, top_k = SHAPES[shape]
    return a8t.inputs(hidden, seed, experts=experts, top_k=top_k, rows=rows)


def _oracle(shape, name, x, ids, w):
    _, (gate, up, down), rotations = _layer(shape, name, False)
    return base.reference_fitq_routed_moe(
        x, ids, w, gate, up, down, rotations, activation="silu", swiglu_limit=SWIGLU_LIMIT,
        output_dtype=torch.bfloat16 if SPARK else torch.float32, tile_k=64)


def _a8_oracle(shape, name, x, ids, w):
    _, (gate, up, down), rotations = _layer(shape, name, False)
    return a8r_test.reference_a8_routed_moe(
        x, ids, w, gate, up, down, rotations, activation="silu", swiglu_limit=SWIGLU_LIMIT,
        output_dtype=torch.bfloat16 if SPARK else torch.float32)


def _emulate(shape, name, launch, buffers, bound, x, ids, w, got, label, monkeypatch):
    layer, (gate, up, down), _ = _layer(shape, name, True)
    ws8.emulator_check(layer, launch, buffers, bound, gate, up, down, x, ids, w, got.to(torch.bfloat16), label,
                       monkeypatch)


def _replay(path, x, ids, w, bound, buffers, want, label):
    """The same bits from a captured graph over other scratch contents, without an allocation."""
    run = RUN[path]
    with kernel_resolution_guard(label):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(x, w, ids, bound, buffers)
        for fill in FILLS:
            for field in SCRATCH:
                getattr(buffers, field).view(torch.int16).fill_(fill)
            buffers.output.fill_(UNTOUCHED)
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            assert_bitwise_equal(buffers.output[:len(want)], want, f"{label} replay")
            assert bool((buffers.output[len(want):] == UNTOUCHED).all()), f"{label} replay: wrote behind its rows"


# ------------------------------------------------------------------------------------------------ 16-bit decode
@pytest.mark.parametrize("name", SHARED_LAYERS)
@pytest.mark.parametrize("shape", SHAPES)
def test_decode_gives_the_oracles_bits_for_every_row_count(shape, name):
    """Every row count from 1 to 128 on every capacity that holds it, and every row alone, equal the oracle."""
    _keep_one_shape(shape)
    x, ids, w = _inputs(shape, max(DECODE_CAPS))
    want = _oracle(shape, name, x, ids, w)
    layer = _layer(shape, name, False)[0]
    for cap in DECODE_CAPS:
        launch, buffers = _launch(shape, "a16_decode", cap)
        bound = _bind("a16_decode", layer, launch)
        spans = [(r, r + 1) for r in range(len(x))] if cap == 1 else [(0, rows) for rows in range(1, cap + 1)]
        for a, b in spans:
            got = _run("a16_decode", x[a:b], ids[a:b], w[a:b], bound, buffers, fill=FILLS[b % 2])
            assert_bitwise_equal(got, want[a:b], f"{shape} {name} cap={cap} rows {a}..{b}")
        _replay("a16_decode", x[:cap], ids[:cap], w[:cap], bound, buffers, want[:cap], f"{shape} {name} cap={cap}")


# ------------------------------------------------------------------------------------------------ INT8 decode
@pytest.mark.parametrize("name", LAYERS)
@pytest.mark.parametrize("shape", SHAPES)
def test_int8_decode_gives_the_oracles_bits_for_every_row_count(shape, name):
    _check_int8_decode_rows(shape, name, "X")


@pytest.mark.parametrize("codes", [("fq3p5", "fq4", "fq4p5"), ("fq0p5", "fq3", "fq6")], ids="+".join)
def test_int8_decode_of_class_h_gives_the_oracles_bits_at_the_width_of_two_cards(codes, monkeypatch):
    """Class H on one of two cards of GLM-5.3-Flash; ``test_fitq2_slots_a8_decode.py`` has the width of one card."""
    monkeypatch.setitem(LAYERS, "class-h", (codes,) * 2)
    _layer.cache_clear()
    _check_int8_decode_rows("glm-1024", "class-h", "H")


def _check_int8_decode_rows(shape, name, slot_class):
    """Every row alone, and every row count from 1 to 64 on every capacity that holds it: on the exact-rows program, and
    as one captured graph of the live-rows program that reads its row count from memory."""
    _keep_one_shape(shape)
    x, ids, w = _inputs(shape, max(A8_DECODE_CAPS))
    want = _a8_oracle(shape, name, x, ids, w)
    layer = _layer(shape, name, False)[0]
    counter = torch.ones(1, dtype=torch.int32, device=x.device)
    for cap in A8_DECODE_CAPS:
        launch, buffers = _launch(shape, "a8_decode", cap, slot_class=slot_class)
        bound = _bind("a8_decode", layer, launch)
        spans = [(r, r + 1) for r in range(len(x))] if cap == 1 else [(0, rows) for rows in range(1, cap + 1)]
        for a, b in spans:
            got = _run("a8_decode", x[a:b], ids[a:b], w[a:b], bound, buffers, fill=FILLS[b % 2])
            assert_bitwise_equal(got, want[a:b], f"{shape} {name} cap={cap} rows {a}..{b}")
        _replay("a8_decode", x[:cap], ids[:cap], w[:cap], bound, buffers, want[:cap], f"{shape} {name} cap={cap}")
        launch, buffers = _launch(shape, "a8_decode", cap, slot_class=slot_class, live=True)
        bound = _bind("a8_decode", layer, launch)
        with kernel_resolution_guard(f"{shape} {name} live rows cap={cap}"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                RUN["a8_decode"](x[:cap], w[:cap], ids[:cap], bound, buffers, live_rows_ptr=counter)
            for rows in range(1, cap + 1):
                for field in SCRATCH:
                    getattr(buffers, field).view(torch.int16).fill_(FILLS[rows % 2])
                buffers.output.fill_(UNTOUCHED)
                counter.fill_(rows)
                graph.replay()
                torch.cuda.synchronize()
                assert_bitwise_equal(buffers.output[:rows], want[:rows], f"{shape} {name} cap={cap} live rows={rows}")
                assert bool((buffers.output[rows:] == UNTOUCHED).all()), f"{shape} {name} cap={cap} live rows={rows}"


@pytest.mark.parametrize("name", ["only", "with-fq0p5-fq5-fq6", "fq5-with-fq2p5-fq3p5-fq4p5"])
def test_int8_decode_rows_give_the_same_bits_at_every_batch_position(name):
    shape = SMALLEST
    _keep_one_shape(shape)
    x, ids, w = _inputs(shape, 64)
    want = _a8_oracle(shape, name, x, ids, w)
    launch, buffers = _launch(shape, "a8_decode", 64)
    bound = _bind("a8_decode", _layer(shape, name, False)[0], launch)
    shuffled = torch.randperm(64, generator=torch.Generator().manual_seed(7)).to(x.device)
    for order in (torch.arange(64, device=x.device).flip(0), torch.arange(64, device=x.device).roll(37), shuffled):
        got = _run("a8_decode", x[order], ids[order], w[order], bound, buffers)
        assert_bitwise_equal(got, want[order], f"{shape} {name} rows in another order")


# ------------------------------------------------------------------------------------------------ both prefills
def _batch_positions(path, x, ids, w, bound, buffers, want, label):
    """Row counts, rows alone, and the same rows at other batch positions: the same bits per row."""
    n = len(x)
    for rows in (1, 63, 64, 65, n // 3, n - 1):
        got = _run(path, x[:rows], ids[:rows], w[:rows], bound, buffers, fill=FILLS[1])
        assert_bitwise_equal(got, want[:rows], f"{label} rows={rows}")
    for r in (0, 1, 63, 64, n // 2, n - 1):
        got = _run(path, x[r:r + 1], ids[r:r + 1], w[r:r + 1], bound, buffers)
        assert_bitwise_equal(got, want[r:r + 1], f"{label} row {r} alone")
    shuffled = torch.randperm(n, generator=torch.Generator().manual_seed(7)).to(x.device)
    for order in (torch.arange(n, device=x.device).flip(0), torch.arange(n, device=x.device).roll(37), shuffled):
        got = _run(path, x[order], ids[order], w[order], bound, buffers)
        assert_bitwise_equal(got, want[order], f"{label} rows in another order")


@pytest.mark.parametrize("name", SHARED_LAYERS)
@pytest.mark.parametrize("shape", SHAPES)
def test_16_bit_prefill_gives_the_oracles_bits_at_every_batch_position(shape, name):
    _keep_one_shape(shape)
    x, ids, w = _inputs(shape, 1024)
    want = _oracle(shape, name, x, ids, w)
    launch, buffers = _launch(shape, "a16_prefill", 1024)
    bound = _bind("a16_prefill", _layer(shape, name, False)[0], launch)
    label = f"{shape} {name} 16-bit prefill"
    assert_bitwise_equal(_run("a16_prefill", x, ids, w, bound, buffers), want, label)
    _batch_positions("a16_prefill", x, ids, w, bound, buffers, want, label)
    _replay("a16_prefill", x[:777], ids[:777], w[:777], bound, buffers, want[:777], label)


@pytest.mark.parametrize("name", SHARED_LAYERS)
@pytest.mark.parametrize("shape", SHAPES)
def test_int8_prefill_matches_the_emulator_at_every_batch_position(shape, name, monkeypatch):
    """64 rows against the CPU emulation (FC2 bitwise from the GPU's own INT8 activations, no output difference on a
    row whose FC1 is exact); the other rows by :func:`_batch_positions`."""
    _keep_one_shape(shape)
    x, ids, w = _inputs(shape, 1024)
    launch, buffers = _launch(shape, "a8_prefill", 1024)
    bound = _bind("a8_prefill", _layer(shape, name, True)[0], launch)
    label = f"{shape} {name} INT8 prefill"
    head = _run("a8_prefill", x[:64], ids[:64], w[:64], bound, buffers)
    _emulate(shape, name, launch, buffers, bound, x[:64], ids[:64], w[:64], head, label, monkeypatch)
    want = _run("a8_prefill", x, ids, w, bound, buffers)
    assert_bitwise_equal(want[:64], head, f"{label}: 64 rows alone and in 1024")
    _batch_positions("a8_prefill", x, ids, w, bound, buffers, want, label)
    _replay("a8_prefill", x[:777], ids[:777], w[:777], bound, buffers, want[:777], label)


@pytest.mark.parametrize("cap", PREFILL_CAPS)
@pytest.mark.parametrize("shape", SHAPES)
def test_every_prefill_capacity(shape, cap, monkeypatch):
    """The four-code layer on each capacity the packager exports, full and one row short of full."""
    _keep_one_shape(shape)
    name = "with-fq0p5-fq5-fq6"
    x, ids, w = _inputs(shape, cap)
    want = _oracle(shape, name, x, ids, w)
    for path in ("a16_prefill", "a8_prefill"):
        launch, buffers = _launch(shape, path, cap)
        bound = _bind(path, _layer(shape, name, path == "a8_prefill")[0], launch)
        label = f"{shape} {path} cap={cap}"
        if path == "a8_prefill":
            head = _run(path, x[:64], ids[:64], w[:64], bound, buffers)
            _emulate(shape, name, launch, buffers, bound, x[:64], ids[:64], w[:64], head, label, monkeypatch)
            want = _run(path, x, ids, w, bound, buffers)
            assert_bitwise_equal(want[:64], head, label)
        for rows in (cap, cap - 1):
            got = _run(path, x[:rows], ids[:rows], w[:rows], bound, buffers, fill=FILLS[rows % 2])
            assert_bitwise_equal(got, want[:rows], f"{label} rows={rows}")
        _LAUNCH.pop((path, cap, "input_major", "X", None, False))


# --------------------------------------------------------------------------------- tile order, class, dense kernel
@pytest.mark.parametrize("name", ["only", "with-fq0p5-fq5-fq6"])
def test_n64_major_tiles_give_the_input_major_bits(name):
    shape = SMALLEST
    _keep_one_shape(shape)
    for path in PATHS:
        a8, cap = path == "a8_prefill", FULL_CAP[path]
        x, ids, w = _inputs(shape, cap)
        outs = []
        for order in ("input_major", "n64_major"):
            launch, buffers = _launch(shape, path, cap, order=order)
            outs.append(_run(path, x, ids, w, _bind(path, _layer(shape, name, a8, order)[0], launch), buffers))
        assert_bitwise_equal(outs[1], outs[0], f"{path} n64_major")


def test_a_layer_without_fq5p5_gives_the_same_bits_on_classes_h_and_x(monkeypatch):
    shape = SMALLEST
    _keep_one_shape(shape)
    for path in PATHS:
        middle = "fq4" if path == "a8_decode" else "fq5"     # the INT8 decode has fq5 in class X only
        monkeypatch.setitem(LAYERS, "class-h", (("fq0p5", middle, "fq6"),) * 2)
        _layer.cache_clear()
        a8, cap = path == "a8_prefill", FULL_CAP[path]
        x, ids, w = _inputs(shape, cap)
        outs = []
        for slot_class in "HX":
            launch, buffers = _launch(shape, path, cap, slot_class=slot_class)
            outs.append(_run(path, x, ids, w, _bind(path, _layer(shape, "class-h", a8)[0], launch), buffers))
        assert_bitwise_equal(outs[1], outs[0], f"{path} class X against H")


@pytest.mark.parametrize("int8", [False, True], ids=["16-bit", "int8"])
def test_dense_fq5p5_kernels_read_the_same_weights_from_the_same_bytes(int8):
    """One-hot rows through the dense fq5p5 linear on a routed projection's own tile bytes give back every weight as the
    integer ``2q - 195`` the routed oracles above multiply with."""
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_a8_aot, compile_trellis_linear_aot

    k, n = 1536, 768
    proj = a8t._proj(k, n, "fq5p5", 1, 0, torch.float32)
    # Routed tiles are [K/16][N/16]; the dense payload holds 128-wide output shards of [K/16][8].
    tiles = proj.trellis.reshape(k // 16, n // 128, 8, -1).permute(1, 0, 2, 3).contiguous()
    payload = torch.cat([tiles.view(torch.uint8).flatten(), proj.srow.contiguous().view(torch.uint8)])
    make = compile_trellis_linear_a8_aot if int8 else compile_trellis_linear_aot
    program = make(input_features=k, output_features=n, sharded_side=1, bits=FQ5P5, codebook="fitq_q3k5p5",
                   rotation_count=1, max_rows=512, input_dtype="bf16")
    ones = torch.ones(k // 128, dtype=torch.float16, device="cuda")
    index = ref2.a16_perm_index(k).to("cuda")
    limit = 4 * torch.cuda.get_device_properties(0).multi_processor_count
    weights = []
    for first in range(0, k, 512):
        x = torch.eye(k, device="cuda", dtype=torch.bfloat16)[first:first + 512].index_select(1, index)
        inputs = torch.tensor([x.data_ptr()], dtype=torch.int64, device="cuda")
        out = torch.full((512, n), UNTOUCHED, dtype=torch.float32, device="cuda")
        scratch = (torch.empty(program.scratch["scratch"](512), dtype=torch.uint8, device="cuda") if int8 else
                   torch.empty(512 * ((k + 1023) // 1024) * n, dtype=torch.float32, device="cuda"))
        program.launch(inputs, payload, ones, scratch, out.flatten(), scalars=(512, 0, limit))
        torch.cuda.synchronize()
        weights.append(out.double() / proj.scale.double()[None, :])
    weights = torch.cat(weights).cpu()
    want = proj.fragments.double()
    assert float((weights - want).abs().max()) < 1e-3
    assert torch.equal(weights.round(), want) and int(want.min()) < -150 and int(want.max()) > 150


# ------------------------------------------------------------------------------------- u8 x s8 multiply
def test_the_unsigned_by_signed_multiply_is_exact_for_every_byte():
    """``mma.m16n8k32`` with ``u8`` A and ``s8`` B on this chip: all 256 x 256 byte pairs and the constant extremes,
    against INT32 arithmetic, from non-zero accumulators."""
    import cuda.bindings.driver as cuda
    from cutlass import Int32, Int64, Uint32
    from cutlass.cute.runtime import from_dlpack

    from b12x._lib.intrinsics import get_ptr_as_int64, ld_global_nc_u32, st_global_u32
    from b12x.moe._shared.kernels.w4a16.fitq2_routed_a8_decode import _imma_m16n8k32_u8s8

    # Row 0 times column 0 of a batch runs through 32 of the 65536 pairs; the last three batches are constant.
    rng, batches = np.random.default_rng(1193), 2048 + 3
    a, b = rng.integers(0, 256, (batches, 16, 32)), rng.integers(-128, 128, (batches, 8, 32))
    pairs = rng.permutation(256 * 256).reshape(-1, 32)
    a[:-3, 0], b[:-3, 0] = pairs // 256, pairs % 256 - 128
    a[-3:], b[-3:] = np.reshape([255, 255, 0], (3, 1, 1)), np.reshape([-128, 127, -128], (3, 1, 1))
    start = rng.integers(-2 ** 24, 2 ** 24, (batches, 16, 8))
    g, c = np.arange(32) >> 2, np.arange(32) & 3
    # Fragments (PTX ISA 9.5, section 9.7.16.5.10): A registers are (row g, K 4c), (g + 8, 4c), (g, 4c + 16) and
    # (g + 8, 4c + 16), B registers column g at K 4c and 4c + 16.
    part = lambda m, rows, first: np.stack([m[:, rows, first + i] for i in range(4)], -1)      # noqa: E731
    lanes_a = np.stack([part(a, g + 8 * r, 4 * c + 16 * h) for h in range(2) for r in range(2)], 2)
    lanes_b = np.stack([part(b, g, 4 * c + 16 * h) for h in range(2)], 2)
    lanes_c = np.stack([start[:, g + 8 * r, 2 * c + n] for r in range(2) for n in range(2)], 2)
    device = torch.device("cuda", torch.cuda.current_device())
    words = lambda m, t: torch.from_numpy(m.astype(t).copy().view(np.int32).reshape(-1)).to(device)  # noqa: E731
    ta, tb, tc = words(lanes_a, np.uint8), words(lanes_b, np.int8), words(lanes_c, np.int32)
    out = torch.zeros_like(tc)

    @cute.kernel
    def one(a_t: cute.Tensor, b_t: cute.Tensor, c_t: cute.Tensor, d_t: cute.Tensor):
        at = Int32(cute.arch.block_idx()[0]) * Int32(32) + Int32(cute.arch.thread_idx()[0])
        load = lambda t, i: ld_global_nc_u32(get_ptr_as_int64(t, Int64(i)))                    # noqa: E731
        res = _imma_m16n8k32_u8s8(*(load(c_t, at * Int32(4) + Int32(i)) for i in range(4)),
                                  *(load(a_t, at * Int32(4) + Int32(i)) for i in range(4)),
                                  *(load(b_t, at * Int32(2) + Int32(i)) for i in range(2)))
        # No loop statement: the DSL would stage it, and ``res`` is a Python tuple.
        [st_global_u32(get_ptr_as_int64(d_t, Int64(at * Int32(4) + Int32(i))), Uint32(r)) for i, r in enumerate(res)]

    @cute.jit
    def launch(a_t: cute.Tensor, b_t: cute.Tensor, c_t: cute.Tensor, d_t: cute.Tensor, stream):
        one(a_t, b_t, c_t, d_t).launch(grid=(batches, 1, 1), block=(32, 1, 1), stream=stream)

    args = (*(from_dlpack(t) for t in (ta, tb, tc, out)), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    cute.compile(launch, *args)(*args)
    torch.cuda.synchronize()
    want = start + np.einsum("bmk,bnk->bmn", a.astype(np.int64), b.astype(np.int64))
    want = np.stack([want[:, g + 8 * r, 2 * c + n] for r in range(2) for n in range(2)], 2)
    assert np.array_equal(out.cpu().numpy().reshape(want.shape), want)


# ------------------------------------------------------------------------------------------- INT8 worst case
@pytest.mark.parametrize("signs", [(1, 1), (1, -1), (-1, 1), (-1, -1)], ids=lambda s: "x{:+d}-act{:+d}".format(*s))
@pytest.mark.parametrize("shape", SHAPES)
def test_int8_prefill_at_the_largest_block_sums(shape, signs, monkeypatch):
    """Gate, up and down at the largest sum a K128 block can reach: every weight is ``2q - 195 = -195`` (q = 0, which an
    all-zero tile decodes to), every INT8 activation is +127 or every one is -127, so each block sums to
    ``128 * 127 * 195 = 3169920`` of the 2^22 the FP32 conversion holds. The other end, q = 195, is no worse: 2q - 195
    is then +195, and random bits cannot hold it in every weight anyway.

    A row that is zero except at each block's first input is constant after the Hadamard. Equal weights and row scales
    then give equal FC1 columns, whose Hadamard is zero except at the first, so the activation is constant again."""
    _keep_one_shape(shape)
    x_sign, act_sign = signs
    hidden, width, experts, _ = SHAPES[shape]
    kept = {}
    fc1, fc2 = (hidden, width), (width, hidden)
    for role, (k, n) in enumerate((fc1, fc1, fc2, fc1, fc2)):
        p = copy.copy(a8t._proj(k, n, "fq5p5", role, 0, torch.float32))
        p.trellis = torch.zeros_like(p.trellis)
        p.suh, p.svh, p.srow = (torch.ones_like(t) for t in (p.suh, p.svh, p.srow))
        # FC1's sums have the sign of -x: make the gate positive and give up the wanted sign.
        if role < 2:
            p.svh *= -x_sign * (act_sign if role == 1 else 1)
        p.fragments = torch.full_like(p.fragments, -195)
        p.scale = ref2.engine_scale(p.srow.cpu(), "fq5p5").to(p.srow.device)
        kept.update({(k, n, "fq5p5", role, e, torch.float32): p for e in range(experts)})
    assert set(ref2.decode_codes(p.trellis.cpu().numpy().tobytes(), "fq5p5").flatten().tolist()) == {0}
    monkeypatch.setattr(ws8, "_PROJ", kept)
    monkeypatch.setattr(ws8, "PREP_TILE", _tile(width))
    layer, (gate, up, down) = ws8.build_layer((hidden, width), ("fq5p5",), (0,) * experts, (0,) * experts)
    launch, buffers = _launch(shape, "a8_prefill", 1024)
    bound = _bind("a8_prefill", layer, launch)
    x, ids, w = _inputs(shape, 64)
    first = x_sign * (0.01 + x[:, ::128].abs())
    x = torch.zeros_like(x)
    x[:, ::128] = first
    quantized, _ = q._cpu_a8_rot_h128_quant(x.cpu(), gate[0].suh, rot16_mode=bool(launch.fitq_ws_a8_shared_rotation))
    assert set(np.unique(quantized)) == {127 * x_sign}
    got = _run("a8_prefill", x, ids, w, bound, buffers)
    row = (width + width // 16 + 15) & ~15
    act = buffers.activated.view(torch.uint8).flatten()[:64 * launch.top_k * row].view(-1, row)[:, :width]
    assert set(act.view(torch.int8).unique().tolist()) == {127 * act_sign}
    assert bool(torch.isfinite(got).all()) and int(got.count_nonzero()) > 0
    ws8.emulator_check(layer, launch, buffers, bound, gate, up, down, x, ids, w, got.to(torch.bfloat16),
                       f"{shape} largest sums {signs}", monkeypatch)


@pytest.mark.parametrize("signs", [(1, 1), (1, -1), (-1, 1), (-1, -1)], ids=lambda s: "x{:+d}-act{:+d}".format(*s))
@pytest.mark.parametrize("code", ["fq5", "fq5p5"])
@pytest.mark.parametrize("shape", SHAPES)
def test_int8_decode_at_the_largest_block_sums(shape, code, signs, monkeypatch):
    """As above on the INT8 decode, for both codes it recovers with the row sum (229 and 195 per weight): 1 row (split-K
    on the narrow shapes) to 64 rows (cooperative), against the oracle, whose INT8 activations are all +127 or all -127
    in FC1 and in FC2.

    The down projection's row scale is 1/8. It does not enter the integer sums, and with 1 the FC2 output of 2048 equal
    terms, 2048 * 8.84 * 3.78 = 68400, is past the largest FP16, in which every routed path stores it."""
    _keep_one_shape(shape)
    x_sign, act_sign = signs
    hidden, width, experts, _ = SHAPES[shape]
    centre2 = ref2.CODES[code].centre2
    kept = {}
    fc1, fc2 = (hidden, width), (width, hidden)
    for role, (k, n) in enumerate((fc1, fc1, fc2, fc1, fc2)):
        p = copy.copy(a8t._proj(k, n, code, role, 0, torch.float32))
        p.trellis = torch.zeros_like(p.trellis)
        p.suh, p.svh, p.srow = (torch.ones_like(t) for t in (p.suh, p.svh, p.srow))
        if (k, n) == fc2:
            p.srow *= 0.125
        if role < 2:
            p.svh *= -x_sign * (act_sign if role == 1 else 1)
        p.fragments = torch.full_like(p.fragments, -centre2)
        p.scale = ref2.engine_scale(p.srow.cpu(), code).to(p.srow.device)
        kept.update({(k, n, code, role, e, torch.float32): p for e in range(experts)})
    assert set(ref2.decode_codes(p.trellis.cpu().numpy().tobytes(), code).flatten().tolist()) == {0}
    monkeypatch.setattr(a8t, "_PROJ", kept)
    layer, (gate, up, down, rotations) = a8t.build_layer((hidden, width, _tile(width)), (code,), (0,) * experts,
                                                         (0,) * experts)
    x, ids, w = _inputs(shape, 64)
    first = x_sign * (0.01 + x[:, ::128].abs())
    x = torch.zeros_like(x)
    x[:, ::128] = first
    seen, real = [], a8ref.quantize

    def quantize(values):
        a, s = real(values)
        seen.append(set(np.unique(a)))
        return a, s

    monkeypatch.setattr(a8ref, "quantize", quantize)
    want = a8r_test.reference_a8_routed_moe(
        x, ids, w, gate, up, down, rotations, activation="silu", swiglu_limit=SWIGLU_LIMIT,
        output_dtype=torch.bfloat16 if SPARK else torch.float32)
    # Per expert: gate, up, down.
    assert len(seen) == 3 * experts
    assert all(v == {127 * (act_sign if i % 3 == 2 else x_sign)} for i, v in enumerate(seen))
    assert bool(torch.isfinite(want).all()) and int(want.count_nonzero()) > 0
    for cap in (1, 16, 64):
        launch, buffers = _launch(shape, "a8_decode", cap)
        got = _run("a8_decode", x[:cap], ids[:cap], w[:cap], _bind("a8_decode", layer, launch), buffers)
        assert_bitwise_equal(got, want[:cap], f"{shape} {code} largest sums {signs} cap={cap}")


# --------------------------------------------------------------------------------------------- guard pages
_GUARD_SIDE = ["behind"]


def _guarded(tensor, missing=0):
    """A copy of ``tensor`` between two unmapped pages. It ends where the second begins, with ``missing`` bytes of its
    end on that page; or, with :data:`_GUARD_SIDE` ``"front"``, it starts where the first ends."""
    if not tensor.numel():
        return tensor
    import cuda.bindings.driver as d

    def ok(result):
        assert result[0] == d.CUresult.CUDA_SUCCESS, result
        return result[1] if len(result) == 2 else None

    prop = d.CUmemAllocationProp()
    prop.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = torch.cuda.current_device()
    smallest = d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
    page = ok(d.cuMemGetAllocationGranularity(prop, smallest))
    tensor = tensor.contiguous()
    size = tensor.nbytes - missing
    held = -(-size // page) * page
    start = int(ok(d.cuMemAddressReserve(held + 2 * page, 0, 0, 0))) + page
    ok(d.cuMemMap(start, held, 0, ok(d.cuMemCreate(held, prop, 0)), 0))
    access = d.CUmemAccessDesc()
    access.location = prop.location
    access.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    ok(d.cuMemSetAccess(start, held, [access], 1))
    address = start if _GUARD_SIDE[0] == "front" else start + held - size
    ok(d.cuMemcpyDtoD(address, tensor.data_ptr(), size))
    storage = torch._C._construct_storage_from_data_pointer(address, tensor.device, tensor.nbytes)
    return torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(storage, 0, tensor.shape)


def _guard_layer(layer, missing, cut=None):
    """Every weight, row-scale and rotation table on guard pages. ``missing``: how many bytes the FC2 weights of the
    ``cut`` slot (default fq5p5) lack at their end."""
    tiers, cut = [], cut or FQ5P5
    for tier, code in zip(layer.tiers, layer.codes):
        tiers.append(replace(tier, w13=_guarded(tier.w13), w2=_guarded(tier.w2, missing if code == cut else 0),
                             w13_global_scale=_guarded(tier.w13_global_scale),
                             w2_global_scale=_guarded(tier.w2_global_scale)))
    r = layer.rotations
    gate = _guarded(r.gate_suh)
    layer.tiers = tuple(tiers)
    layer.rotations = replace(r, intermediate=_guarded(r.intermediate), gate_suh=gate,
                              up_suh=gate if r.up_suh is r.gate_suh else _guarded(r.up_suh),
                              down_svh=_guarded(r.down_svh))
    layer.descriptor, layer.mapping = _guarded(layer.descriptor), _guarded(layer.mapping)
    return layer


def _guard_buffers(buffers, rows):
    """The output with exactly ``rows`` rows and every scratch buffer on guard pages (shared ones stay shared). The
    kernels want them 16-byte aligned, so a small integer table may have up to 12 bytes between its end and the page."""
    done, new = {}, {}
    for f in fields(buffers):
        t = getattr(buffers, f.name)
        if isinstance(t, torch.Tensor) and t.numel():
            key = (t.data_ptr(), t.nbytes)
            if key not in done:
                t = t[:rows] if f.name == "output" else t
                pad = -t.nbytes % 16 // t.element_size()
                whole = torch.cat([t.flatten(), t.new_zeros(pad)])
                done[key] = _guarded(whole)[:t.numel()].view(t.shape)
            new[f.name] = done[key]
    return replace(buffers, **new)


def _guard_row_scales():
    real = mt.fitq_q_bound_row_scales

    def row_scales(rows, unit):
        # The table with its 16-byte header in front, as the kernels read it.
        table = real(rows, unit)
        whole = torch.empty(0, dtype=torch.float32, device=table.device).set_(table.untyped_storage())
        return _guarded(whole)[4:4 + table.numel()]

    mt.fitq_q_bound_row_scales = row_scales


# How a counter-check's process ends: the fault came from the launch or its synchronize, or there was none.
FAULTED, NO_FAULT = 42, 43


def _launched(run, missing=0):
    """``run()``, waited for. With ``missing`` bytes the launch has to fault, and only here: a fault ends the process
    with ``FAULTED``. Nothing is read back afterwards (:func:`_no_fault`), because a read of a cut buffer faults too,
    and any other error, such as one of the guard pages' own allocations, is no ``FAULTED``."""
    torch.cuda.synchronize()
    if missing and os.environ.get("B12X_GUARD_NOOP"):
        return None
    try:
        got = run()
        torch.cuda.synchronize()
    except Exception as error:
        if missing and re.search("illegal memory access|ILLEGAL_?ADDRESS", str(error), re.IGNORECASE):
            print(f"{type(error).__name__}: {error}", file=sys.stderr, flush=True)
            os._exit(FAULTED)
        raise
    return got


def _no_fault():
    """The end of a counter-check whose launches all finished."""
    print("no launch faulted", flush=True)
    sys.exit(NO_FAULT)


def _guarded_case(path, name, missing):
    cap = FULL_CAP[path]
    x, ids, w = _inputs(SMALLEST, cap)
    launch, buffers = _launch(SMALLEST, path, cap)
    layer = _layer(SMALLEST, name, path == "a8_prefill")[0]
    want = _run(path, x, ids, w, _bind(path, layer, launch), buffers)
    _guard_row_scales()
    bound = _bind(path, _guard_layer(layer, missing), launch)
    print("guarded launch", flush=True)
    for rows in (cap, 1, 17, cap - 1):
        ends, held = [_guarded(t[:rows]) for t in (x, ids, w)], _guard_buffers(buffers, rows)
        got = _launched(lambda: _run(path, *ends, bound, held), missing)
        if not missing:
            assert_bitwise_equal(got, want[:rows], f"{path} {name} rows={rows} on guard pages")
    if missing:
        _no_fault()


def _guarded_int8_decode(shape, name, caps, live, missing=0, cut=None):
    """The INT8 decode's other programs: every capacity (one row runs the split-K kernels), exact or live rows. With
    live rows the input, route and output rows behind the live ones lie on the unmapped page too. At capacity 1 eight
    rows run one by one, so the last expert of every slot, whose tile ends at the page, has routes."""
    x, ids, w = _inputs(shape, 64)
    layer = _layer(shape, name, False)[0]
    launch, buffers = _launch(shape, "a8_decode", 64)
    want = _run("a8_decode", x, ids, w, _bind("a8_decode", layer, launch), buffers)
    torch.cuda.synchronize()
    _guard_row_scales()
    layer = _guard_layer(layer, missing, cut)
    for cap in caps:
        launch, buffers = _launch(shape, "a8_decode", cap, live=live)
        bound = _bind("a8_decode", layer, launch)
        print("guarded launch", flush=True)
        for first, rows in [(r, 1) for r in range(8)] if cap == 1 else [(0, r) for r in (cap, cap - 1, cap // 3, 1)]:
            n = cap if live else rows
            ends = [_guarded(t[first:first + n], (n - rows) * t[0].nbytes) for t in (x, ids, w)]
            held, kw = _guard_buffers(buffers, n), {}
            if live:
                held = replace(held, output=_guarded(buffers.output, (n - rows) * buffers.output[0].nbytes))
                kw["live_rows_ptr"] = _guarded(torch.tensor([0, 0, 0, rows], dtype=torch.int32, device=x.device))[3:]
            got = _launched(lambda: RUN["a8_decode"](ends[0], ends[2], ends[1], bound, held, **kw), missing)
            if not missing:
                assert_bitwise_equal(got[:rows], want[first:first + rows],
                                     f"{shape} {name} cap={cap} live={live} rows {first}+{rows} on guard pages")
    if missing:
        _no_fault()


def _run_guarded(path, name, missing=0, side="behind", *more, noop=False):
    return subprocess.run([sys.executable, "-m", __name__, path, name, str(missing), side, *map(str, more)],
                          capture_output=True, text=True, timeout=1800, cwd=Path(__file__).resolve().parents[2],
                          env={**os.environ, "B12X_GUARD_NOOP": "1" if noop else ""})


def _assert_faulted(run):
    """The counter-check: ``run`` faults in a launch, and without the launches it ends in ``NO_FAULT``."""
    for noop, code in ((False, FAULTED), (True, NO_FAULT)):
        done = run(noop)
        assert done.returncode == code and "guarded launch" in done.stdout, (
            noop, done.returncode, done.stdout[-500:] + done.stderr[-2500:])


@pytest.mark.parametrize("path,name", [(p, n) for p in PATHS for n in (LAYERS if p == "a8_decode" else SHARED_LAYERS)])
@pytest.mark.parametrize("side", ["behind", "front"])
def test_nothing_around_weights_inputs_or_outputs_is_touched(path, name, side):
    done = _run_guarded(path, name, side=side)
    assert done.returncode == 0 and "guarded ok" in done.stdout, done.stdout[-500:] + done.stderr[-2500:]


@pytest.mark.parametrize("path", PATHS)
def test_the_guard_page_catches_16_missing_bytes(path):
    """Positive control: with the last 16 bytes of the last fq5p5 tile unmapped, the same test faults. A read of 48
    words where the tile has 44 reaches equally far behind a complete one."""
    _assert_faulted(lambda noop: _run_guarded(path, "with-fq0p5-fq6", 16, noop=noop))


@pytest.mark.parametrize("live", [False, True], ids=["exact", "live"])
@pytest.mark.parametrize("shape", [SMALLEST, "glm-1024"])
def test_no_int8_decode_program_touches_anything_around_its_buffers(shape, live):
    """All capacities, on a layer with fq5 and one with both codes."""
    for name in ("fq5-with-fq2p5-fq3p5-fq4p5", "with-fq0p5-fq5-fq6"):
        done = _run_guarded("a8_decode", name, 0, "behind", shape, "1,16,64", int(live))
        assert done.returncode == 0 and "guarded ok" in done.stdout, done.stdout[-500:] + done.stderr[-2500:]


@pytest.mark.parametrize("cap", [1, 64])
@pytest.mark.parametrize("code", ["fq5", "fq5p5"])
def test_the_guard_page_catches_16_missing_bytes_of_either_code(code, cap):
    """Positive control of the test above, on the split-K and on the cooperative kernel."""
    _assert_faulted(lambda noop: _run_guarded("a8_decode", "with-fq0p5-fq5-fq6", 16, "behind", SMALLEST, cap, 0,
                                              a8t.MARKERS[code], noop=noop))


# --------------------------------------------------------------------------------------------------- load
@pytest.mark.parametrize("path", PATHS)
def test_repeated_launches_beside_other_work_give_the_same_bits(path):
    """``B12X_LOWBIT_STRESS`` launches (default 2000) while a second stream runs another layer on the same card."""
    shape, a8, cap = SMALLEST, path == "a8_prefill", {"a16_decode": 80, "a8_decode": 64}.get(path, 1024)
    _keep_one_shape(shape)
    launch, buffers = _launch(shape, path, cap)
    other = replace(buffers, **{f.name: t.clone() for f in fields(buffers)
                                if isinstance(t := getattr(buffers, f.name), torch.Tensor)})
    other = replace(other, rotation_up=other.rotation_gate) if buffers.rotation_up is buffers.rotation_gate else other
    x, ids, w = _inputs(shape, cap)
    bound, load = (_bind(path, _layer(shape, n, a8)[0], launch) for n in ("with-fq0p5-fq6", "with-fq0p5-fq5-fq6"))
    run = RUN[path]
    first = _run(path, x, ids, w, bound, buffers)
    torch.cuda.synchronize()
    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    bits = torch.int16 if first.dtype == torch.bfloat16 else torch.int32
    bad = torch.zeros((), dtype=torch.int64, device=x.device)
    launches = int(os.environ.get("B12X_LOWBIT_STRESS", "2000"))
    for _ in range(launches):
        with torch.cuda.stream(side):
            run(x, w, ids, load, other)
        with torch.cuda.stream(main):
            run(x, w, ids, bound, buffers)
            bad += (buffers.output.view(bits) != first.view(bits)).any()
    torch.cuda.synchronize()
    assert int(bad) == 0, f"{path}: {int(bad)} of {launches} launches differ from the first"


if __name__ == "__main__":
    _GUARD_SIDE[0] = sys.argv[4]
    if len(sys.argv) > 5:
        _, _, name, missing, _, shape, caps, live, *cut = sys.argv
        _guarded_int8_decode(shape, name, [int(c) for c in caps.split(",")], live == "1", int(missing), *map(int, cut))
    else:
        _guarded_case(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    print("guarded ok", flush=True)
