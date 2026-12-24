"""Dense FITQ 2.0 core matrices of GLM-5.4 and GLM-5.3 (fq6 and plain8) at their real shapes, whole and per card of
two: INT8 decode and INT8 prefill.

Decode is bitwise: every row count from 1 to 64 on every route equals the NumPy reference, and the engine's input step
plus GEMM, exact and with live rows, gives the same bits; 65 to 128 rows run as 64 and the rest. The prefill equals
the FP64 product of its own INT8 activations up to FP32 rounding, and those activations and their scales equal a CPU
quantiser bit for bit. The last bits of the product may depend on the row count, by design of the shared kernel.
``kv_a`` (N 576) stays BF16 in the package: its projection gives a row the same bits at every row count. The guard-page
runs end every buffer at an unmapped page."""
from __future__ import annotations

import functools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tests._reference import fitq2_trellis as ref
from tests.gemm import test_fitq2_a8_decode as dec
from tests.gemm import test_fitq_a8_prefill as pre

pytestmark = pytest.mark.skipif(not dec._sm12x_available(), reason="requires an SM120/SM121 GPU")

CODES = ("fitq_q4k6", "fitq_plain8")
# K, N, shard side
SHAPES = {
    "q_a": (6144, 2048, 1), "q_b": (2048, 16384, 1), "q_b_tp2": (2048, 8192, 1),
    "o": (16384, 6144, 1), "o_tp2": (8192, 6144, 2), "dense_gate_up": (6144, 12288, 1),
    "dense_gate_up_tp2": (6144, 6144, 1), "dense_down": (12288, 6144, 1), "dense_down_tp2": (6144, 6144, 2),
    "shared_gate_up_tp2": (6144, 1024, 1), "shared_down": (2048, 6144, 1), "shared_down_tp2": (1024, 6144, 2),
}
STACKS = {"dense_gate_up": (12288, 12288), "dense_gate_up_tp2": (6144, 6144), "shared_gate_up": (2048, 2048),
          "shared_gate_up_tp2": (1024, 1024)}
# a8d_routes overrides: the measured table, only per-tile CTAs, only shared memory (split over CTAs, or serial).
ROUTES = {"table": {}, "n16": dict(fused_tb=0, smem_tb=99), "shared": dict(fused_tb=0, smem_tb=1, smem_serial=False),
          "serial": dict(fused_tb=0, smem_tb=1, smem_serial=True)}


def _limit():
    return torch.cuda.get_device_properties(0).multi_processor_count * 4


def _bits(t):
    return t.contiguous().view(torch.int32)


def _signs_and_rows(k, rows, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((rows, k), device="cuda", generator=gen) * torch.exp(torch.randn((rows, 1), device="cuda", generator=gen))
    x[min(3, rows - 1), 128:256] = 0  # a zero block meets the amax floor
    signs = (torch.randint(0, 2, (k,), device="cuda", generator=gen) * 2 - 1).to(torch.float16)
    return x.to(torch.bfloat16), signs


def _had128(rows):
    """``H128`` of every 128 values of FP32 ``rows`` on the CPU: butterflies from the closest pair outwards, then the
    scale. Every step is one correctly rounded FP32 operation, so the bits are defined."""
    h = rows.cpu()
    for bit in range(7):
        low, high = h.reshape(-1, 2, 1 << bit).unbind(1)
        h = torch.stack((low + high, low - high), 1)
    return h.reshape(rows.shape) * torch.tensor(0.088388347648, dtype=torch.float32)


def _quantised(x, signs):
    """The prefill's INT8 activations ``[rows, blocks, 128]`` and FP32 scales ``[rows, blocks]``, computed on the CPU:
    :func:`_had128`, then ``round(v * fl(127 / amax))``, ties to even, and ``amax * fl(1 / 127)``, bit for bit."""
    one = functools.partial(torch.tensor, dtype=torch.float32)
    h = _had128(x.float() * signs.float()).reshape(len(x), -1, 128)
    amax = h.abs().amax(-1)
    inverse = torch.where(amax > 0, one(127.0) / amax, one(0.0))
    return (h.double() * inverse.double()[..., None]).round().to(torch.int8), amax * one(1.0 / 127.0)


# ------------------------------------------------------------------------------------------------ INT8 decode
@pytest.mark.parametrize("codebook", CODES)
@pytest.mark.parametrize("shape", SHAPES)
def test_decode_every_row_count_on_every_route(shape, codebook):
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode, a8d_routes

    k, n, side = SHAPES[shape]
    case = dec._Case(np.random.default_rng(1203), ref.DENSE_CODE[codebook], k, n, side)
    sm121 = torch.cuda.get_device_capability()[1] == 1
    seen = set()
    for name, options in ROUTES.items():
        routes = a8d_routes(k, n, sm121=sm121, kind=ref.DENSE_CODE[codebook], **options)
        if routes in seen:
            continue
        seen.add(routes)
        core = Fitq2A8Decode(k, n, codebook, sharded_side=side, routes=routes)
        program = dec._core_program(core, case.payload.numel(), f"test_glm_a8_decode_{name}")
        with kernel_resolution_guard(f"{shape} {codebook} {name}"):
            dec._run_rows(program, case, k, n, range(1, 65))


@pytest.mark.parametrize("codebook", CODES)
@pytest.mark.parametrize("shape", SHAPES)
def test_engine_decode_of_1_to_128_rows(shape, codebook):
    """Input step and GEMM, exact and as one live-rows graph of two 64-row launches, against rotation, quantiser and
    GEMM in one program, which the test above holds against the reference."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as tl
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    k, n, side = SHAPES[shape]
    x, signs = _signs_and_rows(k, 128, n)
    payload = pre._FitqWeight(np.random.default_rng(n + k), k, n, side, codebook).payload
    g = dict(input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook, sharded_side=side)
    step = dict(input_features=k, output_features=n, codebook=codebook)
    rotated, ones = torch.empty_like(x), torch.empty(k // 128, dtype=torch.float16, device="cuda")
    compile_trellis_input_aot(features=k, max_rows=128, output_dtype="bf16", fitq2_order=True).launch(
        x, signs, rotated, ones, scalars=(128, _limit()))
    whole = tl.compile_trellis_linear_a8_decode_aot(**g, rotation_count=2)
    table = torch.tensor([rotated.data_ptr(), rotated[64:].data_ptr()], dtype=torch.int64, device="cuda")
    scratch = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")
    want = torch.empty((128, n), device="cuda")
    for half in range(2):
        whole.launch(table, payload, ones, scratch, want[64 * half:], scalars=(64, half, _limit()))
    torch.cuda.synchronize()
    want = want.clone()
    out = torch.empty_like(want)
    for owner in (True, False):
        exact = (tl.compile_trellis_input_a8_decode_aot(**step),
                 tl.compile_trellis_linear_a8_decode_prequant_aot(**g, counter_owner=owner))
        live = (tl.compile_trellis_input_a8_decode_aot(**step, live_rows=True),
                tl.compile_trellis_linear_a8_decode_prequant_aot(**g, counter_owner=owner, live_rows=True))
        for rows in range(1, 129):
            out.fill_(float("nan"))
            scratch.fill_(0xA5)
            for a in range(0, rows, 64):
                count = min(64, rows - a)
                exact[0].launch(x[a:], signs, scratch, scalars=(count, _limit()))
                exact[1].launch(payload, scratch, out[a:], scalars=(count, _limit()))
            assert torch.equal(_bits(out[:rows]), _bits(want[:rows])), (owner, rows)
            assert bool(torch.isnan(out[rows:]).all()), (owner, rows)
        counts = torch.zeros((2, 4), dtype=torch.int32, device="cuda")
        for bucket in (8, 16, 32, 48, 64):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for half in range(2):
                    live[0].launch(x[64 * half:], signs, scratch, counts[half], scalars=(bucket, _limit()))
                    live[1].launch(payload, scratch, out[64 * half:], counts[half], scalars=(bucket, _limit()))
            for rows in range(1, 129) if bucket == 64 else range(1, bucket + 1):
                counts[0, 0], counts[1, 0] = min(rows, 64), max(0, rows - 64)
                out.fill_(float("nan"))
                scratch.fill_(0xA5)
                graph.replay()
                assert torch.equal(_bits(out[:rows]), _bits(want[:rows])), (owner, bucket, rows)
                assert bool(torch.isnan(out[rows:]).all()), (owner, bucket, rows)


@pytest.mark.parametrize("codebook", CODES)
@pytest.mark.parametrize("stack", STACKS)
def test_gate_and_up_in_one_launch(stack, codebook):
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as tl

    k, widths = 6144, STACKS[stack]
    n = widths[0]
    x, signs = _signs_and_rows(k, 64, n)
    payloads = [pre._FitqWeight(np.random.default_rng(i), k, n, 1, codebook).payload for i in range(2)]
    step, live_step = (tl.compile_trellis_input_a8_decode_aot(
        input_features=k, output_features=2 * n, codebook=codebook, live_rows=v) for v in (False, True))
    single = tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook)
    scratch = torch.empty(a8d_scratch_bytes(64, k, 2 * n), dtype=torch.uint8, device="cuda")
    count = torch.zeros(4, dtype=torch.int32, device="cuda")
    for owner in (False, True):
        both, live = (tl.compile_trellis_linear_a8_decode_stacked_aot(
            input_features=k, output_widths=widths, codebook=codebook, counter_owner=owner, live_rows=v) for v in (False, True))
        for rows in range(1, 65):
            step.launch(x, signs, scratch, scalars=(rows, _limit()))
            want = [torch.empty((rows, n), device="cuda") for _ in widths]
            for p, w in zip(payloads, want):
                single.launch(p, scratch, w, scalars=(rows, _limit()))
            out = torch.full((64, 2 * n), float("nan"), device="cuda")
            both.launch(*payloads, scratch, out, scalars=(rows, _limit()))
            assert torch.equal(_bits(out[:rows]), _bits(torch.cat(want, 1))) and bool(torch.isnan(out[rows:]).all()), rows
            out.fill_(float("nan"))
            count.fill_(rows)
            scratch.fill_(0xA5)
            live_step.launch(x, signs, scratch, count, scalars=(64, _limit()))
            live.launch(*payloads, scratch, out, count, scalars=(64, _limit()))
            assert torch.equal(_bits(out[:rows]), _bits(torch.cat(want, 1))) and bool(torch.isnan(out[rows:]).all()), rows


# ------------------------------------------------------------------------------------------------ INT8 prefill
@pytest.mark.parametrize("codebook", CODES)
@pytest.mark.parametrize("shape", SHAPES)
def test_prefill_against_fp64(shape, codebook):
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_h128_a8_aot

    k, n, side = SHAPES[shape]
    x, signs = _signs_and_rows(k, 4096, n)
    weight = pre._FitqWeight(np.random.default_rng(n + k), k, n, side, codebook)
    program = compile_trellis_linear_h128_a8_aot(
        input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook, sharded_side=side)
    scratch = torch.empty(program.scratch["scratch"](4096), dtype=torch.uint8, device="cuda")
    exact = weight.exact().cuda()
    out = torch.empty((4096, n), device="cuda")
    want_q, want_scale = (torch.cat(part).cuda() for part in zip(*(_quantised(rows, signs) for rows in x.split(512))))
    for rows in (1, 65, 777, 2048, 2752, 4095, 4096):
        scratch.fill_(0xA5)
        out.fill_(float("nan"))
        program.launch(x, signs, weight.payload, scratch, out, scalars=(rows, _limit()))
        torch.cuda.synchronize()
        assert bool(torch.isnan(out[rows:]).all()), rows
        # The INT8 activations and scales the kernel left in its scratch, checked against the CPU, then multiplied: no
        # quantisation error in between. The quantiser that writes both sets their order. Activations go row by row.
        # Scales go block by block, at kb * rows + row, so their stride is the rows of this launch, not the capacity:
        # h128_quantize_a8_k128 in b12x/gemm/trellis_linear/_fitq_a8.py (line 581) on SM121 and
        # h128_quantize_a8_k128_2d in _sm120_a8.py (line 388) on SM120. The offsets are asc_off, _fitq_a8.py line 354.
        aq = scratch[:rows * k].view(torch.int8).view(rows, k // 128, 128)
        at = (4096 * k + 255) // 256 * 256
        scale = scratch[at:at + rows * (k // 128) * 4].view(torch.float32).view(k // 128, rows).T
        off = (aq.short() - want_q[:rows].short()).abs()
        assert int(off.max()) == 0, f"{rows} rows: {int((off > 0).sum())} INT8 activations differ, by up to {int(off.max())}"
        assert torch.equal(_bits(scale), _bits(want_scale[:rows])), f"{rows} rows: scales differ"
        for a in range(0, rows, 512):
            want = (aq[a:a + 512].double() * scale[a:a + 512, :, None].double()).reshape(-1, k) @ exact
            got = out[a:min(rows, a + 512)].double()
            assert float((got - want).norm() / want.norm()) < 1e-5, (rows, a)
        # Without the kernel's activations: the first and last rows and both sides of every multiple of 128.
        some = sorted({r for at in range(0, rows + 128, 128) for r in (at - 1, at) if 0 <= r < rows}
                      | set(range(min(rows, 64))) | set(range(max(0, rows - 64), rows)))
        want = pre._had128_cpu_double(x[some].cpu().double() * signs.cpu().double()).cuda() @ exact
        off = (out[some].double() - want).norm(dim=1) / want.norm(dim=1)
        assert float(off.max()) < 1e-2, (rows, some[int(off.argmax())])


# ----------------------------------------------------------------------------------- output step, 16-bit programs
def _output_rows(rows, n, seed):
    """FP32 partial rows, FP16 output scales with signs, and ``H128(row) * svh`` in FP32 from the CPU."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    y = torch.randn((rows, n), device="cuda", generator=gen) * torch.exp(torch.randn((rows, 1), device="cuda", generator=gen))
    svh = (torch.randn(n, device="cuda", generator=gen) + 2).to(torch.float16)
    svh[torch.rand(n, device="cuda", generator=gen) < 0.5] *= -1
    return y, svh, _had128(y) * svh.cpu().float()


@pytest.mark.parametrize("n", (1024, 2048, 6144, 8192, 12288, 16384))
def test_output_step_against_the_cpu(n):
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_aot

    y, svh, want = _output_rows(4096, n, n)
    program, live = (compile_trellis_output_aot(features=n, live_rows=v) for v in (False, True))
    want, count = want.bfloat16().cuda().view(torch.int16), torch.zeros(4, dtype=torch.int32, device="cuda")
    out = torch.empty((4096, n), dtype=torch.bfloat16, device="cuda")
    for rows in (*range(1, 130), 777, 2048, 2752, 4095, 4096):
        out.fill_(float("nan"))
        program.launch(y, svh, out, scalars=(rows, _limit()))
        torch.cuda.synchronize()
        assert torch.equal(out[:rows].view(torch.int16), want[:rows]) and bool(torch.isnan(out[rows:]).all()), rows
    for bucket in (8, 16, 32, 48, 64, 128):
        for rows in range(1, bucket + 1):
            out[:129].fill_(float("nan"))
            count.fill_(rows)
            live.launch(y, svh, out, count, scalars=(bucket, _limit()))
            torch.cuda.synchronize()
            assert torch.equal(out[:rows].view(torch.int16), want[:rows]), (bucket, rows)
            assert bool(torch.isnan(out[rows:129]).all()), (bucket, rows)


@pytest.mark.parametrize("stack", STACKS)
def test_output_step_of_gate_and_up_against_the_cpu(stack):
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_stacked_aot

    widths = STACKS[stack]
    y, svh, want = _output_rows(64, sum(widths), widths[0])
    exact, live = (compile_trellis_output_stacked_aot(widths=widths, live_rows=v) for v in (False, True))
    out, want = torch.empty_like(y).bfloat16(), want.bfloat16().cuda().view(torch.int16)
    # NaN between the two sign vectors: side by side, a step past the first one's end would read the right signs.
    spaced = torch.full((2 * sum(widths),), float("nan"), dtype=torch.float16, device="cuda")
    signs = [spaced[2 * a:2 * a + w] for a, w in zip((0, widths[0]), widths)]
    for got, part in zip(signs, svh.split(widths)):
        got.copy_(part)
    count = torch.zeros(4, dtype=torch.int32, device="cuda")
    for rows in range(1, 65):
        out.fill_(float("nan"))
        exact.launch(y, *signs, out, scalars=(rows, _limit()))
        torch.cuda.synchronize()
        assert torch.equal(out[:rows].view(torch.int16), want[:rows]) and bool(torch.isnan(out[rows:]).all()), rows
        for bucket in {b for b in (8, 16, 32, 48, 64) if b >= rows}:
            out.fill_(float("nan"))
            count.fill_(rows)
            live.launch(y, *signs, out, count, scalars=(bucket, _limit()))
            torch.cuda.synchronize()
            assert torch.equal(out[:rows].view(torch.int16), want[:rows]), (bucket, rows)
            assert bool(torch.isnan(out[rows:]).all()), (bucket, rows)


def _payload_and_product(h, k, n, side, codebook):
    """A random payload and the FP64 product of the rows ``h`` with its matrix. Every place takes a tile from a random
    pool, because decoding the LM head's 3.7 million different ones takes minutes. The tiles run through one shard of
    128 outputs (side 1) or 128 inputs (side 2) after another, then come all row scales."""
    from b12x.integration.cuteafd.trellis_linear import fitq_payload_bytes

    rng = np.random.default_rng(n + k)
    raw, q = ref.dense_tiles(rng, 1 << 15, codebook)
    raw = torch.tensor(np.frombuffer(raw, dtype=np.uint8), device="cuda").view(1 << 15, -1)
    values = ref.dense_engine_tiles(q, codebook).cuda().double()
    srow = torch.tensor(rng.uniform(0.25, 4.0, n), dtype=torch.float32)
    h, tiles = h.cuda().double(), []
    exact = torch.zeros((len(h), n), dtype=torch.float64, device="cuda")
    for a in range(0, n if side == 1 else k, 128):
        pick = torch.tensor(rng.integers(0, 1 << 15, (k if side == 1 else n) // 2), device="cuda")
        tiles.append(raw[pick].flatten())
        if side == 1:
            exact[:, a:a + 128] = h @ ref.unit_matrix(values[pick], "gate", k)
        else:
            exact += h[:, a:a + 128] @ ref.unit_matrix(values[pick], "down", n)
    payload = torch.cat((*tiles, srow.view(torch.uint8).cuda()))
    assert payload.numel() == fitq_payload_bytes(k, n, codebook)
    return payload, exact * ref.engine_scale(srow, ref.DENSE_CODE[codebook]).cuda().double()


@pytest.mark.parametrize("codebook", CODES)
@pytest.mark.parametrize("shape", (*SHAPES, "lm_head"))
def test_16_bit_programs(shape, codebook):
    """The 16-bit chain, which the engine uses for the LM head only and which is the reference for the INT8 programs:
    rotation and output step bit for bit against the CPU, the product against FP64, and the same bits at every row
    count up to the program's exact cap. The fused K8 program gives the chain's bits."""
    from b12x.integration.cuteafd import trellis_linear as tl
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot, compile_trellis_output_aot

    head = shape == "lm_head"
    k, n, side = (6144, 154880, 1) if head else SHAPES[shape]
    most, cap = 129 if head else 4096, 129
    x, signs = _signs_and_rows(k, most, n)
    g = dict(input_features=k, output_features=n, codebook=codebook, sharded_side=side)
    program = tl.compile_trellis_linear_aot(**g, bits=ref.DENSE_BITS[codebook], rotation_count=1, input_dtype="bf16")
    assert program.geometry["exact_row_cap"] == cap
    rotated, ones = torch.empty_like(x), torch.empty(k // 128, dtype=torch.float16, device="cuda")
    compile_trellis_input_aot(features=k, output_dtype="bf16", fitq2_order=True).launch(
        x, signs, rotated, ones, scalars=(most, _limit()))
    torch.cuda.synchronize()
    h = _had128(x.float() * signs.float()).bfloat16()
    assert torch.equal(rotated.cpu().view(torch.int16), ref.a16_permute(h.view(torch.int16))) and bool((ones == 1).all())
    payload, exact = _payload_and_product(h, k, n, side, codebook)
    table = torch.tensor([rotated.data_ptr()], dtype=torch.int64, device="cuda")
    partial = torch.empty(program.scratch["partial"](most) // 4, device="cuda")
    out = torch.empty((most, n), device="cuda")

    def run(rows):
        out.fill_(float("nan"))
        partial.fill_(float("nan"))
        program.launch(table, payload, ones, partial, out, scalars=(rows, 0, _limit()))
        torch.cuda.synchronize()
        assert bool(torch.isnan(out[rows:]).all()), rows

    def check(rows):
        want = exact[:rows].view(rows, -1, 128)
        off = (out[:rows].double().view(rows, -1, 128) - want).norm(dim=2) / want.norm(dim=2)
        assert float(off.max()) < 1e-5, (rows, float(off.max()), int(off.argmax()))

    run(cap)
    check(cap)
    want = out[:cap].clone()
    for rows in range(1, cap + 1):
        run(rows)
        assert torch.equal(_bits(out[:rows]), _bits(want[:rows])), rows
    for rows in () if head else (130, 777, 2048, 2752, 4095, 4096):
        run(rows)
        check(rows)
    svh = _output_rows(1, n, 3)[1]
    done = _had128(want) * svh.cpu().float()
    done = (done if head else done.bfloat16()).cuda()
    kind = "f32" if head else "bf16"
    finish, end = compile_trellis_output_aot(features=n, output_dtype=kind), torch.empty_like(done)
    finish.launch(want, svh, end, scalars=(cap, _limit()))
    torch.cuda.synchronize()
    assert torch.equal(end.view(torch.uint8), done.view(torch.uint8))
    if codebook == "fitq_plain8":
        # Split over its inputs, the fused program stops at the partial sum in FP32: the other card's half is missing.
        raw = side == 2
        fused = tl.compile_trellis_linear_fused_aot(**g, max_rows=cap, output_dtype="raw_f32" if raw else kind)
        scratch, goal = torch.empty(fused.scratch["scratch"](cap), dtype=torch.uint8, device="cuda"), want if raw else done
        end = torch.empty_like(goal)
        for rows in range(1, cap + 1):
            end.fill_(float("nan"))
            scratch.fill_(0xA5)
            fused.launch(x, payload, signs, *(() if raw else (svh,)), scratch, end, scalars=(rows, _limit()))
            torch.cuda.synchronize()
            assert torch.equal(end[:rows].view(torch.uint8), goal[:rows].view(torch.uint8)), rows
            assert bool(torch.isnan(end[rows:]).all()), rows


# ------------------------------------------------------------------------------------------------ kv_a in BF16
def _kv_a(live=False):
    from b12x.integration.cuteafd.native_projection import compile_bf16_projection_aot

    gen = torch.Generator(device="cuda").manual_seed(576)
    x, w = (torch.randn(shape, generator=gen, device="cuda") for shape in ((4096, 6144), (576, 6144)))
    return compile_bf16_projection_aot(input_features=6144, output_features=576, live_rows=live), x.bfloat16(), (w / 16).bfloat16()


def test_kv_a_rows_do_not_depend_on_the_batch():
    program, x, w = _kv_a()
    want = torch.empty((4096, 576), dtype=torch.bfloat16, device="cuda")
    for row in range(4096):
        program.launch(x[row:], w, want[row:], scalars=(1,))
    exact = x.double() @ w.double().T
    assert float((want.double() - exact).norm() / exact.norm()) < 2.5e-3  # half a BF16 step per value
    out = torch.empty_like(want)
    for rows in (*range(1, 129), 777, 2048, 2752, 4095, 4096):
        out.fill_(float("nan"))
        program.launch(x, w, out, scalars=(rows,))
        torch.cuda.synchronize()
        assert torch.equal(out[:rows].view(torch.int16), want[:rows].view(torch.int16)), rows
        assert bool(torch.isnan(out[rows:]).all()), rows
    live, count = _kv_a(live=True)[0], torch.zeros(4, dtype=torch.int32, device="cuda")
    for bucket in (8, 16, 32, 64, 128):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            live.launch(x, w, out, count, scalars=(bucket,))
        for rows in range(1, bucket + 1):
            out.fill_(float("nan"))
            count.fill_(rows)
            graph.replay()
            assert torch.equal(out[:rows].view(torch.int16), want[:rows].view(torch.int16)), (bucket, rows)
            assert bool(torch.isnan(out[rows:]).all()), (bucket, rows)


# ------------------------------------------------------------------------------------------------ guard pages
def _guarded_kv_a(short):
    from tests.moe.test_fitq2_slots_fq5p5 import _guarded, _launched, _no_fault

    program, x, w = _kv_a()

    def end(name, t):
        return _guarded(t, 16 if name == short else 0)

    weight = end("payload", w)
    print("guarded launch", flush=True)
    for rows in ((4096,) if short else (4096, 4095, 777, 128, 65, 17, 1)):
        want = torch.empty((rows, 576), dtype=torch.bfloat16, device="cuda")
        program.launch(x, w, want, scalars=(rows,))
        held, out = end("x", x[:rows]), end("output", torch.empty_like(want))
        _launched(lambda: program.launch(held, weight, out, scalars=(rows,)), short)
        if not short:
            assert torch.equal(out.view(torch.int16), want.view(torch.int16)), rows
    if short:
        _no_fault()


def _guarded_case(path, shape, codebook, short):
    """``short``: the buffer that lacks its last 16 bytes."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as tl
    from tests.moe.test_fitq2_slots_fq5p5 import _guarded, _launched, _no_fault

    k, n, side = SHAPES[shape]
    cap = 4096 if path == "prefill" else 64
    x, signs = _signs_and_rows(k, cap, n)
    g = dict(input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook, sharded_side=side)
    weight = pre._FitqWeight(np.random.default_rng(1), k, n, side, codebook).payload
    if path == "prefill":
        program = tl.compile_trellis_linear_h128_a8_aot(**g)
        size = program.scratch["scratch"](cap)
    else:
        step = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n, codebook=codebook)
        program, size = tl.compile_trellis_linear_a8_decode_prequant_aot(**g, counter_owner=True), a8d_scratch_bytes(cap, k, n)

    def run(rows, x, signs, payload, scratch, out):
        if path == "prefill":
            program.launch(x, signs, payload, scratch, out, scalars=(rows, _limit()))
        else:
            step.launch(x, signs, scratch, scalars=(rows, _limit()))
            program.launch(payload, scratch, out, scalars=(rows, _limit()))

    def end(name, t):
        return _guarded(t, 16 if name == short else 0)

    signs_, payload = end("signs", signs), end("payload", weight)
    print("guarded launch", flush=True)
    for rows in ((cap,) if short else (cap, cap - 1, 17, 1)):
        want = torch.empty((rows, n), device="cuda")
        run(rows, x, signs, weight, torch.empty(size, dtype=torch.uint8, device="cuda"), want)
        held, out = end("x", x[:rows]), end("output", torch.empty_like(want))
        scratch = end("scratch", torch.empty(size, dtype=torch.uint8, device="cuda"))
        _launched(lambda: run(rows, held, signs_, payload, scratch, out), short)
        if not short:
            assert torch.equal(_bits(out), _bits(want)), rows
    if short:
        _no_fault()


def _run_guarded(*arguments, noop=False):
    return subprocess.run([sys.executable, "-m", __name__, *arguments], capture_output=True, text=True, timeout=1800,
                          cwd=Path(__file__).resolve().parents[2],
                          env={**os.environ, "B12X_GUARD_NOOP": "1" if noop else ""})


@pytest.mark.parametrize("codebook", CODES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("path", ("decode", "prefill"))
def test_nothing_behind_any_buffer_is_touched(path, shape, codebook):
    done = _run_guarded(path, shape, codebook, "")
    assert done.returncode == 0 and "guarded ok" in done.stdout, done.stdout[-500:] + done.stderr[-2500:]


def test_nothing_behind_a_kv_a_buffer_is_touched():
    done = _run_guarded("bf16", "kv_a", "", "")
    assert done.returncode == 0 and "guarded ok" in done.stdout, done.stdout[-500:] + done.stderr[-2500:]


@pytest.mark.parametrize("path, short", [(path, short) for path in ("decode", "prefill") for short in
                                         ("x", "signs", "payload", "output")] +
                         [("bf16", short) for short in ("x", "payload", "output")])
def test_the_guard_page_catches_16_missing_bytes_of(path, short):
    from tests.moe.test_fitq2_slots_fq5p5 import _assert_faulted

    shape = "kv_a" if path == "bf16" else "shared_down"
    _assert_faulted(lambda noop: _run_guarded(path, shape, "fitq_q4k6", short, noop=noop))


if __name__ == "__main__":
    path, shape, codebook, short = sys.argv[1:]
    _guarded_kv_a(short) if path == "bf16" else _guarded_case(path, shape, codebook, short)
    print("guarded ok", flush=True)
