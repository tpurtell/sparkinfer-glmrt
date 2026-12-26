"""Ling-3.3 INT8 slots. Small expert banks for independent oracles, full banks for warmed row curves."""
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from tests.moe import test_fitq2_slots_fq5p5 as slots
from tests.moe.test_fitq2_slots_fq5p5 import _cached_reference_decoder  # noqa: F401
from tests.moe.test_fitq2_slots_glm import _framed, _untouched_around
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")
LAYER = "ling33-mixed"
OUTPUT = torch.bfloat16 if slots.SPARK else torch.float32


@pytest.fixture(params=["silu", "silu_post_clamp"])
def activation(request, monkeypatch):
    monkeypatch.setattr(slots, "SWIGLU_LIMIT", None if request.param == "silu" else 10.0)
    monkeypatch.setitem(slots.LAYERS, LAYER, (("fq3", "fq4", "fq5"),) * 2)
    yield request.param
    slots._keep_one_shape(None)
    slots.ws8._PROJ.clear()


def _shape(width, experts, monkeypatch):
    name = f"ling33-{width}-{experts}"
    monkeypatch.setitem(slots.SHAPES, name, (4096, width, experts, 8))
    slots._keep_one_shape(name)
    return name


@pytest.mark.parametrize("width", [640, 1280])
def test_decode_oracle_and_frozen_graph(width, activation, monkeypatch):
    shape = _shape(width, 12, monkeypatch)
    x, ids, w = slots._inputs(shape, 128)
    layer, projections, rotations = slots._layer(shape, LAYER, False)
    want = slots.a8r_test.reference_a8_routed_moe(
        x, ids, w, *projections, rotations, activation=activation, swiglu_limit=slots.SWIGLU_LIMIT,
        output_dtype=OUTPUT)
    assert torch.isfinite(want).all() and want.any()
    path = "a8_decode"
    exact, scratch = slots._launch(shape, path, 64, activation=activation)
    bound = slots._bind(path, layer, exact)
    for start in (0, 64):
        for end in range(start + 1, start + 65):
            got = slots._run(path, x[start:end], ids[start:end], w[start:end], bound, scratch)
            assert_bitwise_equal(got, want[start:end], f"{shape} {activation} {start}:{end}")

    launch, scratch = slots._launch(shape, path, 64, live=True, activation=activation)
    bound = slots._bind(path, layer, launch)
    live = torch.full((2, 4), 64, device=x.device, dtype=torch.int32)
    frames = [_framed(scratch) for _ in range(2)]

    def both():
        for i, (workspace, _) in enumerate(frames):
            part = slice(i * 64, (i + 1) * 64)
            slots.RUN[path](x[part], w[part], ids[part], bound, workspace, live_rows_ptr=live[i])

    both()
    with kernel_resolution_guard(f"{shape} {activation} frozen live stripes"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            both()
        for rows in range(1, 129):
            counts = min(64, rows), max(0, rows - 64)
            for i, (_, frame) in enumerate(frames):
                live[i].fill_(counts[i])
                frame.fill_(slots.UNTOUCHED)
            graph.replay()
            got = torch.cat([ws.output for ws, _ in frames])
            assert_bitwise_equal(got[:rows], want[:rows], f"{shape} {activation} live {rows}")
            assert all(_untouched_around(frame, n) for (_, frame), n in zip(frames, counts))


@pytest.mark.parametrize("width", [640, 1280])
def test_prefill_oracle(width, activation, monkeypatch):
    shape = _shape(width, 12, monkeypatch)
    path = "a8_prefill"
    x, ids, w = slots._inputs(shape, 64)
    layer, projections, _ = slots._layer(shape, LAYER, True)
    launch, scratch = slots._launch(shape, path, 2752, activation=activation)
    bound = slots._bind(path, layer, launch)
    got = slots._run(path, x, ids, w, bound, scratch)
    assert torch.isfinite(got).all() and got.any()
    slots.ws8.emulator_check(layer, launch, scratch, bound, *projections, x, ids, w, got,
                             f"{shape} {activation}", monkeypatch)


@pytest.mark.parametrize("width,experts", [(640, 512), (1280, 512)] + ([(640, 256)] if slots.SPARK else []))
def test_prefill_row_curve(width, experts, activation, monkeypatch):
    shape = _shape(width, experts, monkeypatch)
    path = "a8_prefill"
    # Reuse the shared test generator's projections across experts to bound fixture memory.
    project = slots.ws8._proj
    monkeypatch.setattr(slots.ws8, "_proj", lambda k, n, code, role, e, dtype:
                        project(k, n, code, role, e % 8, dtype))
    layer = slots._layer(shape, LAYER, True)[0]
    x, ids, w = slots._inputs(shape, 4096)
    for rows in (2048, 2752, 4096):
        launch, scratch = slots._launch(shape, path, rows, activation=activation)
        bound = slots._bind(path, layer, launch)
        args = x[:rows], w[:rows], ids[:rows], bound, scratch
        warm = slots.RUN[path](*args).clone()
        assert torch.isfinite(warm).all() and warm.any()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with kernel_resolution_guard(f"{shape} {activation} {rows} rows"):
            start.record()
            for _ in range(10):
                got = slots.RUN[path](*args)
            end.record()
            end.synchronize()
        assert_bitwise_equal(got, warm, f"{shape} {activation} {rows}")
        print(f"{shape} {activation} {rows} rows {start.elapsed_time(end) * 100 / (8 * rows):.6f} us/route")
