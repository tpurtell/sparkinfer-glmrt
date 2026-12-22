"""The fused K8 decode of rows another program rotated (``prerotated=True``).

Matrices with one input and equal signs share one ``trellis_input`` rotation. For FITQ 2.0 that rotation writes the A16
producer order (``fitq2_order=True``), as the fused ingress does. The fused program that reads those rows must return
the bits of the fused K8 program that rotates for itself, at every decode row count, live count and in a CUDA graph,
and must read nothing of ``scratch`` behind its partials. The rows must be producer-ordered: natural-order rows give
other bits.
"""
import numpy as np
import pytest
import torch


def _sm12x_available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in ((12, 0), (12, 1))


gpu = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
DECODE_ROWS = (1, 2, 3, 4, 5, 7, 8, 16, 33, 63, 64)
KINDS = ("normal", "hot", "tails")


def _limit():
    return torch.cuda.get_device_properties(0).multi_processor_count * 4


def _signs(rng, features):
    return torch.tensor(np.where(rng.random(features) < 0.5, -1.0, 1.0).astype(np.float16), device="cuda")


def _inputs(kind, rows, features, seed=1033):
    """BF16 rows: Gaussian, a few hot channels, or heavy tails."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.2, (rows, features))
    if kind == "hot":
        x[:, rng.choice(features, 3, replace=False)] *= 400.0
    elif kind == "tails":
        x = rng.standard_t(2.0, (rows, features)) * 0.05
    return torch.tensor(x, dtype=torch.float32, device="cuda").bfloat16()


def _bits(tensor):
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


@gpu
@pytest.mark.parametrize("k,n,output_dtype", [
    pytest.param(2048, 512, "bf16", id="2048x512"), pytest.param(4096, 4096, "bf16", id="4096x4096"),
    pytest.param(4096, 1024, "f32", id="4096x1024-f32"), pytest.param(1536, 8192, "bf16", id="1536x8192")])
def test_fused_k8_of_rotated_rows_matches_fused_k8(k, n, output_dtype):
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    rng = np.random.default_rng(k + n)
    cap = 64
    options = dict(input_features=k, output_features=n, bits=8, codebook="fitq_plain8", sharded_side=1,
                   max_rows=cap, output_dtype=output_dtype)
    own = compile_trellis_linear_fused_aot(**options)
    shared = compile_trellis_linear_fused_aot(**options, prerotated=True)
    shared_live = compile_trellis_linear_fused_aot(**options, prerotated=True, live_rows=True)
    rotate = compile_trellis_input_aot(features=k, max_rows=cap, output_dtype="bf16", fitq2_order=True)
    natural = compile_trellis_input_aot(features=k, max_rows=cap, output_dtype="bf16")
    payload = torch.tensor(rng.integers(0, 256, k * n + 4 * n, dtype=np.uint8), device="cuda")
    payload[k * n:] = torch.tensor(rng.uniform(0.25, 4.0, n), dtype=torch.float32, device="cuda").view(torch.uint8)
    svh = _signs(rng, n)
    out_dtype = torch.float32 if output_dtype == "f32" else torch.bfloat16
    blocks = torch.empty(k // 128, dtype=torch.float16, device="cuda")
    partials = cap * ((k + 1023) // 1024) * n * 4
    assert own.scratch["scratch"](cap) == partials + cap * k * 2
    assert shared.scratch["scratch"](cap) == shared_live.scratch["scratch"](cap) == partials
    scratch = [torch.empty(size, dtype=torch.uint8, device="cuda")
               for size in (partials + cap * k * 2, partials + 4096)]
    for kind in KINDS:
        x = _inputs(kind, cap, k)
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
        # Natural-order rotated rows (no FITQ 2.0 producer order) are not what the decode reads.
        plain = torch.empty_like(x)
        natural.launch(x, suh, plain, blocks, scalars=(cap, _limit()))
        assert not torch.equal(_bits(plain), _bits(rotated))
        shared.launch(plain, payload, svh, scratch[1], out.flatten(), scalars=(cap, _limit()))
        torch.cuda.synchronize()
        assert not torch.equal(_bits(out), _bits(want)), kind
        for rows in (0, 1, 7, 33, 64, 90):
            count.fill_(rows)
            check(lambda: shared_live.launch(rows_in, payload, svh, scratch[1], out.flatten(), count,
                                             scalars=(cap, _limit())), min(rows, cap))
            check(graph.replay, min(rows, cap))


def test_refuses_raw_f32_of_rotated_rows():
    """A fused decode of rotated rows stores bf16/f32."""
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot, fused_geometry

    for build in (fused_geometry, compile_trellis_linear_fused_aot):
        with pytest.raises(ValueError):
            build(input_features=2048, output_features=512, bits=8, codebook="fitq_plain8", prerotated=True,
                  output_dtype="raw_f32")
