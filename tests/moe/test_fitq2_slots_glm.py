"""FITQ 2.0 slot programs at the expert shape of GLM-5.4 and GLM-5.3 (6144 wide, unclamped SwiGLU): INT8 decode and
INT8 prefill, bitwise on the GPU, in the forms the exporter builds: FP32 output on RTX, BF16 on Sparks, input-major
tiles (``test_fitq2_slots_glm_exported.py`` holds the options against the exporter's list).

Slot class H, with layers of about four bits per weight, and class M with fq3 alone. The oracles are those of the
shared slot tests: the CPU INT8 routed oracle for decode, the CPU emulation of the prefill. Decode runs every row count
from 1 to 128 the way the engine does: up to 64 rows in one launch, more as 64 rows and the rest. The guard-page runs
end every weight, table, input, scratch and output buffer at an unmapped page."""
from __future__ import annotations

import functools
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
from tests.moe import test_fitq2_slots_a8_decode as a8t
from tests.moe import test_fitq2_slots_fq5p5 as slots
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_fitq2_slots_fq5p5 import _cached_reference_decoder  # noqa: F401  (autouse here too)
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

WIDTHS = (1024, 768, 512, 256) if slots.SPARK else (2048, 1024)
SHAPES = {f"glm-{w}": (6144, w, a8t.EXPERTS, a8t.TOP_K) for w in WIDTHS}
LAYERS = {
    "about-4-bits": (("fq3", "fq4", "fq4p5", "fq6"),) * 2,
    "lowest-and-highest": (("fq0p5", "fq2p5", "fq6"),) * 2,
    "fc1-and-fc2-apart": (("fq3p5", "fq6"), ("fq3", "fq4")),
    "fq3": (("fq3",),) * 2,
}
MIXED = "about-4-bits"
CAPS, STRIPE = (1, 16, 64), 64
OUTPUT = "bf16" if slots.SPARK else "fp32"
OUTPUT_DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32}[OUTPUT]
MARGIN = 4  # rows of UNTOUCHED before and after an output buffer


def _class(name):
    """The smallest class that holds the layer's codes, as a build picks it."""
    return "M" if name == "fq3" else "H"


_SLOTS_LAUNCH = slots._launch


class _Projection(base.FitqProjection):
    """The shared random projection, with 1/8 of its row scale on the down projection. Every path stores FC2 in FP16,
    and the unscaled sum over 2048 columns reaches 90000 there, past the largest FP16; the integer sums don't change."""

    def __init__(self, k, n, *args, **kwargs):
        super().__init__(k, n, *args, **kwargs)
        if n == 6144:
            self.srow *= 0.125
            self.scale *= 0.125


def _emulate(shape, name, launch, buffers, bound, x, ids, w, got, label, monkeypatch):
    """``slots._emulate`` in the program's own output format."""
    layer, (gate, up, down), _ = slots._layer(shape, name, True)
    slots.ws8.emulator_check(layer, launch, buffers, bound, gate, up, down, x, ids, w, got, label, monkeypatch)


def _patch(set_attribute, name=MIXED):
    set_attribute(base, "FitqProjection", _Projection)
    set_attribute(slots, "SHAPES", SHAPES)
    set_attribute(slots, "LAYERS", LAYERS)
    set_attribute(slots, "SMALLEST", f"glm-{WIDTHS[-1]}")
    set_attribute(slots, "SWIGLU_LIMIT", None)
    set_attribute(slots, "_emulate", _emulate)
    set_attribute(slots, "_launch", functools.partial(_SLOTS_LAUNCH, slot_class=_class(name)))


@pytest.fixture(autouse=True)
def _glm(request, monkeypatch):
    callspec = getattr(request.node, "callspec", None)
    _patch(monkeypatch.setattr, callspec.params.get("name", MIXED) if callspec else MIXED)


def _decode(shape, cap, live, name=MIXED):
    hidden, width, experts, top_k = SHAPES[shape]
    launch, buffers = a8t.launch_for(_class(name), cap, (hidden, width, slots._tile(width)), live_rows=live,
                                     experts=experts, top_k=top_k, output_dtype=OUTPUT)
    assert buffers.output.dtype == OUTPUT_DTYPE
    return launch, buffers


def _framed(buffers):
    """``(buffers with the output inside a larger tensor of UNTOUCHED, that tensor)``."""
    rows, hidden = buffers.output.shape
    frame = torch.full((rows + 2 * MARGIN, hidden), slots.UNTOUCHED, dtype=OUTPUT_DTYPE, device=buffers.output.device)
    return replace(buffers, output=frame[MARGIN:MARGIN + rows]), frame


def _untouched_around(frame, rows):
    return bool((frame[:MARGIN] == slots.UNTOUCHED).all()) and bool((frame[MARGIN + rows:] == slots.UNTOUCHED).all())


def _oracle(shape, name, x, ids, w):
    """``(layer, the oracle's rows)``."""
    hidden, width, experts, _ = SHAPES[shape]
    fc1, fc2 = (slots._deal(codes, experts, 1203 + side) for side, codes in enumerate(LAYERS[name]))
    codes = a8t.by_bytes(fc1 + fc2)
    layer, projections = a8t.build_layer((hidden, width, slots._tile(width)), codes,
                                         *([codes.index(c) for c in side] for side in (fc1, fc2)))
    return layer, a8t.reference_a8_routed_moe(x, ids, w, *projections, output_dtype=OUTPUT_DTYPE)


# ------------------------------------------------------------------------------------------------ INT8 decode
@pytest.mark.parametrize("name", LAYERS)
@pytest.mark.parametrize("shape", SHAPES)
def test_decode_gives_the_oracles_bits_for_1_to_128_rows(shape, name):
    slots._keep_one_shape(shape)
    a8t._LAUNCH.clear()
    x, ids, w = slots._inputs(shape, 2 * STRIPE)
    layer, want = _oracle(shape, name, x, ids, w)
    for cap in CAPS:
        launch, buffers = _decode(shape, cap, False, name=name)
        buffers, frame = _framed(buffers)
        bound = a8t.bind(layer, launch)
        for rows in range(1, 2 * STRIPE + 1) if cap == STRIPE else (1, cap):
            for a in range(0, rows, cap):
                b = min(rows, a + cap)
                if a == 0 and rows > cap:
                    continue  # ran as rows == cap
                a8t.poison(buffers)
                frame.fill_(slots.UNTOUCHED)
                got = fs.run_bound_mixed_trellis_slots(x[a:b], w[a:b], ids[a:b], bound, buffers)
                assert_bitwise_equal(got, want[a:b], f"{shape} {name} cap {cap}, rows {a}..{b} of {rows}")
                assert _untouched_around(frame, b - a), (cap, rows)


@pytest.mark.parametrize("name", (MIXED, "fq3"))
@pytest.mark.parametrize("shape", SHAPES)
def test_live_rows_graph_gives_the_oracles_bits_for_1_to_128_rows(shape, name):
    """One captured graph of two 64-row launches, each with its own live count, as a 128-row bucket runs."""
    slots._keep_one_shape(shape)
    a8t._LAUNCH.clear()
    x, ids, w = slots._inputs(shape, 2 * STRIPE)
    layer, want = _oracle(shape, name, x, ids, w)
    a8t.live_rows_ladder(layer, _class(name), (*SHAPES[shape][:2], slots._tile(SHAPES[shape][1])), x, ids, w, want,
                         shape, order="input_major", caps=CAPS[:2], output_dtype=OUTPUT)
    launch, buffers = _decode(shape, STRIPE, True, name=name)
    bound = a8t.bind(layer, launch)
    live = torch.zeros((2, 4), dtype=torch.int32, device=x.device)
    framed = [_framed(buffers) for _ in range(2)]
    runs = [(slice(i * STRIPE, (i + 1) * STRIPE), framed[i][0], live[i]) for i in range(2)]

    def both():
        for part, workspace, count in runs:
            fs.run_bound_mixed_trellis_slots(x[part], w[part], ids[part], bound, workspace, live_rows_ptr=count)

    live[:, 0] = STRIPE
    both()
    with kernel_resolution_guard(f"{shape} two live stripes"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            both()
    for rows in range(1, 2 * STRIPE + 1):
        counts = min(rows, STRIPE), max(0, rows - STRIPE)
        live[0, 0], live[1, 0] = counts
        a8t.poison(buffers)
        for _, frame in framed:
            frame.fill_(slots.UNTOUCHED)
        graph.replay()
        torch.cuda.synchronize()
        got = torch.cat([part.output for part, _ in framed])
        assert_bitwise_equal(got[:rows], want[:rows], f"{shape} live rows {rows}")
        assert all(_untouched_around(frame, count) for (_, frame), count in zip(framed, counts)), rows


@pytest.mark.parametrize("shape", SHAPES)
def test_decode_with_all_256_experts(shape, monkeypatch):
    """The model's expert count, on sixteen different experts per code and role."""
    slots._keep_one_shape(shape)
    a8t._LAUNCH.clear()
    real = a8t._proj
    monkeypatch.setattr(a8t, "_proj", lambda k, n, code, role, e, dtype: real(k, n, code, role, e % 16, dtype))
    monkeypatch.setitem(SHAPES, shape, (*SHAPES[shape][:2], 256, a8t.TOP_K))
    x, ids, w = slots._inputs(shape, STRIPE)
    layer, want = _oracle(shape, MIXED, x, ids, w)
    launch, buffers = _decode(shape, STRIPE, False)
    buffers, frame = _framed(buffers)
    bound = a8t.bind(layer, launch)
    for rows in (1, 8, 33, STRIPE):
        frame.fill_(slots.UNTOUCHED)
        got = fs.run_bound_mixed_trellis_slots(x[:rows], w[:rows], ids[:rows], bound, buffers)
        assert_bitwise_equal(got, want[:rows], f"{shape} 256 experts, {rows} rows")
        assert _untouched_around(frame, rows), rows


# ------------------------------------------------------------------------------------------------ INT8 prefill
@pytest.mark.parametrize("name", LAYERS)
@pytest.mark.parametrize("shape", SHAPES)
def test_prefill_matches_the_emulator_at_every_batch_position(shape, name, monkeypatch):
    slots.test_int8_prefill_matches_the_emulator_at_every_batch_position(shape, name, monkeypatch)


@pytest.mark.parametrize("name", (MIXED, "fq3"))
@pytest.mark.parametrize("cap", slots.PREFILL_CAPS)
@pytest.mark.parametrize("shape", SHAPES)
def test_every_prefill_capacity(shape, cap, name, monkeypatch):
    """Full and one row short of full, for both classes a package ships. Class M gives class H's bits."""
    slots._keep_one_shape(shape)
    x, ids, w = slots._inputs(shape, cap)
    launch, buffers = slots._launch(shape, "a8_prefill", cap)
    assert launch.slot_class == _class(name) and launch.size_m == cap
    layer = slots._layer(shape, name, True)[0]
    bound = slots._bind("a8_prefill", layer, launch)
    head = slots._run("a8_prefill", x[:64], ids[:64], w[:64], bound, buffers)
    slots._emulate(shape, name, launch, buffers, bound, x[:64], ids[:64], w[:64], head, f"{shape} {name} {cap}", monkeypatch)
    want = slots._run("a8_prefill", x, ids, w, bound, buffers, fill=slots.FILLS[1])
    assert_bitwise_equal(want[:64], head, f"{shape} {name} {cap}")
    got = slots._run("a8_prefill", x[:-1], ids[:-1], w[:-1], bound, buffers)
    assert_bitwise_equal(got, want[:-1], f"{shape} {name} {cap} less one row")
    if launch.slot_class != "H":
        launch, buffers = slots._launch(shape, "a8_prefill", cap, slot_class="H")
        got = slots._run("a8_prefill", x, ids, w, slots._bind("a8_prefill", layer, launch), buffers)
        assert_bitwise_equal(got, want, f"{shape} {name} {cap} class H against {_class(name)}")
    slots._LAUNCH.clear()


# ------------------------------------------------------------------------------------------------ guard pages
def _guarded_decode(name, live, missing):
    """``missing`` bytes of the last down tile of the layer's largest code lie on the unmapped page. With live
    rows, so do the input, route and output rows behind the live ones."""
    shape = slots.SMALLEST
    x, ids, w = slots._inputs(shape, STRIPE)
    launch, buffers = _decode(shape, STRIPE, live, name=name)
    layer, want = _oracle(shape, name, x, ids, w)
    real = mt.fitq_q_bound_row_scales

    def row_scales(rows, unit):
        table = real(rows, unit)  # the 16-byte header in front belongs to it
        whole = torch.empty(0, dtype=torch.float32, device=table.device).set_(table.untyped_storage())
        return slots._guarded(whole)[4:4 + table.numel()]

    mt.fitq_q_bound_row_scales = row_scales
    bound = a8t.bind(slots._guard_layer(layer, missing), launch)
    print("guarded launch", flush=True)
    for rows in (64, 63, 17, 1):
        if live:
            behind = STRIPE - rows
            ends = [slots._guarded(t, behind * t[0].nbytes) for t in (x, ids, w)]
            held = slots._guard_buffers(buffers, STRIPE)
            held = replace(held, output=slots._guarded(buffers.output, behind * buffers.output[0].nbytes))
            count = slots._guarded(torch.tensor([0, 0, 0, rows], dtype=torch.int32, device=x.device))[3:]
        else:
            ends, held, count = [slots._guarded(t[:rows]) for t in (x, ids, w)], slots._guard_buffers(buffers, rows), None
        got = fs.run_bound_mixed_trellis_slots(ends[0], ends[2], ends[1], bound, held, live_rows_ptr=count)
        torch.cuda.synchronize()
        assert_bitwise_equal(got[:rows], want[:rows], f"{name} live={live} rows={rows} on guard pages")


def _run_guarded(path, name, missing=0):
    return subprocess.run([sys.executable, "-m", __name__, path, name, str(missing)], capture_output=True, text=True,
                          timeout=1800, cwd=Path(__file__).resolve().parents[2])


GUARDED = ("decode", "live-decode", "a8_prefill")


@pytest.mark.parametrize("name", LAYERS)
@pytest.mark.parametrize("path", GUARDED)
def test_nothing_behind_any_buffer_is_touched(path, name):
    done = _run_guarded(path, name)
    assert done.returncode == 0 and "guarded ok" in done.stdout, done.stdout[-500:] + done.stderr[-2500:]


@pytest.mark.parametrize("path", GUARDED)
def test_the_guard_page_catches_16_missing_bytes(path):
    done = _run_guarded(path, MIXED, missing=16)
    assert done.returncode != 0 and "guarded launch" in done.stdout and "guarded ok" not in done.stdout, done.stdout
    assert re.search("CUDA error|CUDA_ERROR|cudaErrorIllegal", done.stderr), done.stderr[-2500:]
    assert "ValueError" not in done.stderr, done.stderr[-2500:]


if __name__ == "__main__":
    path, name, missing = sys.argv[1], sys.argv[2], int(sys.argv[3])
    _patch(setattr, name)
    slots.FQ5P5 = a8t.MARKERS[LAYERS[name][1][-1]]  # the code whose down weights _guard_layer cuts short
    if path == "a8_prefill":
        slots._guarded_case(path, name, missing)
    else:
        _guarded_decode(name, path == "live-decode", missing)
    print("guarded ok", flush=True)
