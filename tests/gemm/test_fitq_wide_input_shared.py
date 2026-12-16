"""Shared wide input rotations: the kernels the wide step picks by row count, the routed mix stored by a rotation, and
the fused K8 decode of rotated rows.

The oracle is the dense F64 one of ``test_fitq_wide_input``. Bitwise claims compare programs with each other:
a launch of few rows with one of many (they take different kernels), the mix a rotation stores with
``trellis_input_mix``, and the fused K8 decode of rotated rows with the fused K8 program that rotates for itself.
"""
import numpy as np
import pytest
import torch

from tests._reference import wide_rotation as wide
from tests.gemm.test_fitq_wide_input import (KINDS, WIDTHS, _assert_rounded, _bits, _inputs, _limit, _replay,
                                              _signs, gpu)

DECODE_ROWS = (1, 2, 3, 4, 5, 7, 8, 16, 33, 63, 64)
# Rotations no package has: one with no kernel of its own for few rows, one with the widest CTA of ``cta_kernel``.
EDGE_WIDTHS = [pytest.param(2048, 256, id="2048r256"), pytest.param(4096, 1024, id="4096r1024")]


@gpu
@pytest.mark.parametrize("features,rotation", WIDTHS + EDGE_WIDTHS)
def test_row_count_does_not_change_the_bits(features, rotation):
    """Decode row counts take the CTA-per-row kernel, larger ones the warp-per-row kernel: the same bits."""
    from b12x.gemm.trellis_linear._wide_input import FEW_ROWS
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_input_a8_aot
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot, compile_trellis_input_mix_aot

    rng = np.random.default_rng(features)
    many = 2 * FEW_ROWS + 5
    rotate = compile_trellis_input_aot(features=features, max_rows=4096, output_dtype="bf16", rotation=rotation)
    both = compile_trellis_input_aot(features=features, max_rows=4096, output_dtype="bf16", rotation=rotation, mix=True)
    mix = compile_trellis_input_mix_aot(features=features, rotation=rotation, max_rows=4096)
    a8 = compile_trellis_input_a8_aot(features=features, codebook="fitq_plain8", max_rows=4096, rotation=rotation)
    blocks = torch.empty(features // 128, dtype=torch.float16, device="cuda")
    for kind in KINDS:
        x = _inputs(kind, features)[:many].contiguous()
        suh = _signs(rng, features, magnitude=kind == "tails")
        want, want_mix = torch.empty_like(x), torch.empty_like(x)
        rotate.launch(x, suh, want, blocks, scalars=(many, _limit()))
        mix.launch(x, suh, want_mix, scalars=(many, _limit()))
        torch.cuda.synchronize()
        _assert_rounded(want, wide.rotate(x, suh, rotation), 7, (kind, "rotated"), -126)
        _assert_rounded(want_mix, wide.mix(x, suh, rotation), 7, (kind, "mix"), -126)
        out, out_mix = torch.empty_like(x), torch.empty_like(x)
        for rows in (*DECODE_ROWS, FEW_ROWS, FEW_ROWS + 1):
            for limit in (_limit(), 3):
                blocks.fill_(float("nan"))
                for launch, written in (
                        (lambda: mix.launch(x, suh, out_mix, scalars=(rows, limit)), ((out_mix, want_mix),)),
                        (lambda: rotate.launch(x, suh, out, blocks, scalars=(rows, limit)), ((out, want),)),
                        (lambda: both.launch(x, suh, out, out_mix, blocks, scalars=(rows, limit)),
                         ((out, want), (out_mix, want_mix)))):
                    for got, _ in written:
                        got.fill_(float("nan"))
                    launch()
                    torch.cuda.synchronize()
                    for got, expected in written:
                        assert torch.equal(_bits(got[:rows]), _bits(expected[:rows])), (kind, rows, limit)
                        assert torch.isnan(got[rows:]).all(), (kind, rows, limit)
                    if len(written) == 2:
                        assert (blocks == 1).all(), (kind, rows, limit)
                        blocks.fill_(float("nan"))
        # INT8 rows: the scales are stored [block, rows], so compare by block.
        many_rows = x[:FEW_ROWS + 1].contiguous()
        scale_at, blocks_k = ((4096 * features + 255) // 256) * 256, features // 128
        long_scratch = torch.zeros(a8.scratch["scratch"](4096), dtype=torch.uint8, device="cuda")
        a8.launch(many_rows, suh, long_scratch, scalars=(FEW_ROWS + 1, _limit()))
        torch.cuda.synchronize()
        long_scales = long_scratch[scale_at:scale_at + (FEW_ROWS + 1) * blocks_k * 4].view(torch.float32)
        for rows in (1, 5, FEW_ROWS):
            scratch = torch.zeros_like(long_scratch)
            a8.launch(many_rows, suh, scratch, scalars=(rows, _limit()))
            torch.cuda.synchronize()
            assert torch.equal(scratch[:rows * features], long_scratch[:rows * features]), (kind, rows)
            scales = scratch[scale_at:scale_at + rows * blocks_k * 4].view(torch.float32)
            assert torch.equal(scales.reshape(-1, rows),
                               long_scales.reshape(-1, FEW_ROWS + 1)[:, :rows]), (kind, rows)


@gpu
@pytest.mark.parametrize("features,rotation", WIDTHS)
def test_live_rotations_in_a_graph(features, rotation):
    """One captured launch of each live program at the row cap writes the static program's rows up to the live count
    and nothing behind it, and reads no input row behind it."""
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot, compile_trellis_input_mix_aot

    rng = np.random.default_rng(features + 2)
    cap = 64
    options = dict(features=features, rotation=rotation, max_rows=cap)
    both = compile_trellis_input_aot(**options, output_dtype="bf16", mix=True)
    live = compile_trellis_input_aot(**options, output_dtype="bf16", live_rows=True)
    live_both = compile_trellis_input_aot(**options, output_dtype="bf16", mix=True, live_rows=True)
    live_mix = compile_trellis_input_mix_aot(**options, live_rows=True)
    x, suh = _inputs("tails", features)[:cap].contiguous(), _signs(rng, features, magnitude=True)
    blocks = torch.empty(features // 128, dtype=torch.float16, device="cuda")
    want, want_mix, *outs = (torch.empty_like(x) for _ in range(6))
    both.launch(x, suh, want, want_mix, blocks, scalars=(cap, _limit()))
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    rows_in, graph = x.clone(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        live.launch(rows_in, suh, outs[0], blocks, count, scalars=(cap, _limit()))
        live_both.launch(rows_in, suh, outs[1], outs[2], blocks, count, scalars=(cap, _limit()))
        live_mix.launch(rows_in, suh, outs[3], count, scalars=(cap, _limit()))
    for rows in (0, 1, 7, 33, 64, 90):
        for out in outs:
            out.fill_(float("nan"))
        count.fill_(rows)
        kept = min(rows, cap)
        rows_in.copy_(x)
        rows_in[kept:] = float("nan")
        graph.replay()
        torch.cuda.synchronize()
        for out, expected in zip(outs, (want, want, want_mix, want_mix)):
            assert torch.equal(_bits(out[:kept]), _bits(expected[:kept])) and torch.isnan(out[kept:]).all(), rows


@gpu
@pytest.mark.parametrize("k,n,rotation,output_dtype", [
    pytest.param(2048, 512, 2048, "bf16", id="qwen-2048x512"),
    pytest.param(4096, 4096, 4096, "bf16", id="glm-4096x4096"),
    pytest.param(4096, 1024, 4096, "f32", id="glm-4096x1024-f32"), pytest.param(1536, 8192, 512, "bf16", id="glm-q_b")])
def test_fused_k8_of_rotated_rows_matches_fused_k8(k, n, rotation, output_dtype):
    """``prerotated=True`` reads the rows ``trellis_input`` stored and returns the bits of the fused K8 program that
    rotates for itself, at every decode row count, live count and in a graph."""
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    rng = np.random.default_rng(k + n)
    cap = 64
    options = dict(input_features=k, output_features=n, bits=8, codebook="fitq_plain8", sharded_side=1,
                   max_rows=cap, output_dtype=output_dtype)
    own = compile_trellis_linear_fused_aot(**options, rotation=rotation)
    shared = compile_trellis_linear_fused_aot(**options, prerotated=True)
    shared_live = compile_trellis_linear_fused_aot(**options, prerotated=True, live_rows=True)
    rotate = compile_trellis_input_aot(features=k, max_rows=cap, output_dtype="bf16", rotation=rotation)
    payload = torch.tensor(rng.integers(0, 256, k * n + 2 * n, dtype=np.uint8), device="cuda")
    payload[k * n:] = torch.tensor(rng.uniform(0.25, 4.0, n), dtype=torch.float16, device="cuda").view(torch.uint8)
    svh = _signs(rng, n)
    out_dtype = torch.float32 if output_dtype == "f32" else torch.bfloat16
    blocks = torch.empty(k // 128, dtype=torch.float16, device="cuda")
    partials = cap * ((k + 1023) // 1024) * n * 4
    assert own.scratch["scratch"](cap) == partials + cap * k * 2
    assert shared.scratch["scratch"](cap) == shared_live.scratch["scratch"](cap) == partials
    scratch = [torch.empty(size, dtype=torch.uint8, device="cuda")
               for size in (partials + cap * k * 2, partials + 4096)]
    for kind in KINDS:
        x = _inputs(kind, k)[:cap].contiguous()
        suh = _signs(rng, k)
        rotated = torch.empty_like(x)
        rotate.launch(x, suh, rotated, blocks, scalars=(cap, _limit()))
        want = torch.empty((cap, n), dtype=out_dtype, device="cuda")
        own.launch(x, payload, suh, svh, scratch[0], want.flatten(), scalars=(cap, _limit()))
        torch.cuda.synchronize()
        assert torch.isfinite(want).all()
        out, count = torch.empty_like(want), torch.zeros(1, dtype=torch.int32, device="cuda")
        rows_in, graph = rotated.clone(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            shared_live.launch(rows_in, payload, svh, scratch[1], out.flatten(), count, scalars=(cap, _limit()))

        def check(launch, rows):
            """``launch`` reads ``rows`` rows and the partials alone, and writes ``rows`` rows of ``want``."""
            rows_in.copy_(rotated)
            rows_in[rows:] = float("nan")
            scratch[1].fill_(0xFF)
            out.fill_(float("nan"))
            launch()
            torch.cuda.synchronize()
            assert torch.equal(_bits(out[:rows]), _bits(want[:rows])) and torch.isnan(out[rows:]).all(), (kind, rows)
            assert (scratch[1][partials:] == 0xFF).all(), (kind, rows)

        for rows in DECODE_ROWS:
            check(lambda: shared.launch(rows_in, payload, svh, scratch[1], out.flatten(), scalars=(rows, _limit())),
                  rows)
        for rows in (0, 1, 7, 33, 64, 90):
            count.fill_(rows)
            check(lambda: shared_live.launch(rows_in, payload, svh, scratch[1], out.flatten(), count,
                                             scalars=(cap, _limit())), min(rows, cap))
            check(graph.replay, min(rows, cap))
        _replay(lambda: shared.launch(rotated, payload, svh, scratch[1], out.flatten(), scalars=(cap, _limit())),
                out, want)


def test_refuses_unsupported_shared_programs():
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot, fused_geometry
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    with pytest.raises(ValueError):
        compile_trellis_input_aot(features=2048, output_dtype="f16", rotation=2048, mix=True)
    with pytest.raises(ValueError):
        compile_trellis_input_aot(features=2048, output_dtype="bf16", rotation=128, mix=True)
    for refused in (dict(rotation=2048), dict(output_dtype="raw_f32")):
        for build in (fused_geometry, compile_trellis_linear_fused_aot):
            with pytest.raises(ValueError):
                build(input_features=2048, output_features=512, bits=8, codebook="fitq_plain8", prerotated=True,
                      **refused)
