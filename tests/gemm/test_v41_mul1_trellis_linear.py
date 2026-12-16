"""DeepSeek V4.1 dense MUL1 K3, K4, K5, K6 AOT compile + Torch oracle verification.

Validates ``compile_trellis_linear_aot`` and runtime execution on every V4.1 dense
shape and bitrate required for Mia DS4.1 / V4.1-dSpark:
  - K3: 15360->5120, 5120->1280, 4096->1024
  - K4: 15360->5120
  - K5: 5120->1280, 1280->32768, 4096->1024, 8192->5120, 5120->2304
  - K6: 5120->129280, 5120->64640 (F32 out), 1280->4096

Each case checks:
  1. ``compile_trellis_linear_aot`` succeeds cleanly (both ``input_dtype='bf16'`` and
     ``sharded_side=1`` / ``2`` where appropriate).
  2. Runtime FP32 output matches the independent FP64 Reference("mul1") oracle within
     the established 1.01x BF16 GEMM accuracy bound across decode AND prefill rows.
  3. Bitwise invariance across decode row counts and CTA budgets (``1, 7, 16, 64``).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.conftest import require_b12x
from tests._reference.native_trellis import Reference


# (label, K, N, bits, sharded_side, max_rows)
V41_MUL1_DENSE_CASES = (
    # K3
    ("v41_k3_15360_5120_s1", 15360, 5120, 3, 1, 256),
    ("v41_k3_15360_5120_s2", 15360, 5120, 3, 2, 256),
    ("v41_k3_5120_1280", 5120, 1280, 3, 1, 256),
    ("v41_k3_4096_1024", 4096, 1024, 3, 1, 256),
    # K4
    ("v41_k4_15360_5120_s1", 15360, 5120, 4, 1, 256),
    ("v41_k4_15360_5120_s2", 15360, 5120, 4, 2, 256),
    # K5
    ("v41_k5_5120_1280", 5120, 1280, 5, 1, 256),
    ("v41_k5_5120_4096", 5120, 4096, 5, 1, 256),
    ("v41_k5_5120_2048", 5120, 2048, 5, 1, 256),
    ("v41_k5_5120_512", 5120, 512, 5, 1, 256),
    ("v41_k5_1280_32768", 1280, 32768, 5, 1, 256),
    ("v41_k5_4096_1024", 4096, 1024, 5, 1, 256),
    ("v41_k5_8192_5120_s1", 8192, 5120, 5, 1, 256),
    ("v41_k5_8192_5120_s2", 8192, 5120, 5, 2, 256),
    ("v41_k5_5120_2304", 5120, 2304, 5, 1, 256),
    # K6
    ("v41_k6_5120_129280", 5120, 129280, 6, 1, 16),
    ("v41_k6_5120_64640", 5120, 64640, 6, 1, 32),
    ("v41_k6_1280_4096", 1280, 4096, 6, 1, 256),
)


def _tiled_payload(rng: np.random.Generator, k: int, n: int, bits: int, side: int):
    if side == 1:
        chunk = rng.integers(0, 256, k * 128 * bits // 8, dtype=np.uint8)
        raw = np.tile(chunk, n // 128)
        unit = torch.tensor(Reference("mul1").decode_unit(chunk.tobytes(), bits, "gate", k))
        return unit, raw
    # side == 2: K-sharded in 128-row down units
    chunk = rng.integers(0, 256, 128 * n * bits // 8, dtype=np.uint8)
    raw = np.tile(chunk, k // 128)
    unit = torch.tensor(Reference("mul1").decode_unit(chunk.tobytes(), bits, "down", n))
    return unit, raw


@pytest.mark.parametrize("label,k,n,bits,side,max_rows", V41_MUL1_DENSE_CASES)
def test_v41_mul1_trellis_linear_aot_and_oracle(
    label: str,
    k: int,
    n: int,
    bits: int,
    side: int,
    max_rows: int,
) -> None:
    require_b12x()
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    rng = np.random.default_rng(887_000 + k + n + bits * 17 + side)
    unit, raw = _tiled_payload(rng, k, n, bits, side)
    x = torch.tensor(rng.normal(0.0, 0.1, (max_rows, k)), device="cuda", dtype=torch.bfloat16)
    inputs = torch.tensor([x.data_ptr()], dtype=torch.int64, device="cuda")
    payload = torch.tensor(raw, dtype=torch.uint8, device="cuda")
    scales = torch.tensor(rng.uniform(0.5, 2.0, k // 128), dtype=torch.float16, device="cuda")
    splits = (k + 1023) // 1024
    partial = torch.empty((max_rows, splits, n), dtype=torch.float32, device="cuda")
    output = torch.empty((max_rows, n), dtype=torch.float32, device="cuda")

    program = compile_trellis_linear_aot(
        input_features=k,
        output_features=n,
        sharded_side=side,
        bits=bits,
        codebook="mul1",
        rotation_count=1,
        max_rows=max_rows,
        input_dtype="bf16",
    )

    def _launch(rows: int, limit: int = 188 * 4) -> None:
        program.launch(
            inputs,
            payload,
            scales,
            partial.flatten(),
            output.flatten(),
            scalars=(rows, 0, limit),
        )

    decode_rows = min(max_rows, 64)
    _launch(decode_rows)
    torch.cuda.synchronize()
    expected_decode = output[:decode_rows].clone()

    # Check decode accuracy against independent FP64 MUL1 Reference
    scales_f64 = scales.cpu().double().repeat_interleave(128)
    x_dec_f64 = x[:decode_rows].cpu().double()
    if side == 1:
        weight = unit.double() * scales_f64[:, None]
        exact = x_dec_f64 @ weight
        baseline = (x[:decode_rows] @ weight.bfloat16().cuda()).double().cpu()
        got = expected_decode.cpu().double().view(decode_rows, n // 128, 128)
        for shard in (0, n // 256, n // 128 - 1):
            err = torch.linalg.vector_norm(got[:, shard] - exact)
            bound = torch.linalg.vector_norm(baseline - exact)
            assert err <= 1.01 * bound, f"{label} shard={shard}: err={err.item()} bound={bound.item()}"
        assert torch.equal(got[:, 0], got[:, -1])
    else:
        # K-sharded repeated 128xN blocks: sum_b (x_b * scale_b) @ unit
        x_scaled = (x_dec_f64 * scales_f64[None, :]).reshape(decode_rows, k // 128, 128).sum(dim=1)
        exact = x_scaled @ unit.double()
        x_full_bf16 = x[:decode_rows]
        w_full_bf16 = (
            unit.to(torch.float32).repeat(k // 128, 1) * scales.cpu().float().repeat_interleave(128)[:, None]
        ).bfloat16().cuda()
        baseline = (x_full_bf16 @ w_full_bf16).double().cpu()
        err = torch.linalg.vector_norm(expected_decode.cpu().double() - exact)
        bound = torch.linalg.vector_norm(baseline - exact)
        assert err <= 1.01 * bound, f"{label} s2: err={err.item()} bound={bound.item()}"

    # Bitwise row-count and CTA-budget invariance across decode sizes
    for r in (1, 7, 16, decode_rows):
        for limit in (1, 48, 188 * 4):
            partial.fill_(float("nan"))
            output.fill_(float("nan"))
            _launch(r, limit)
            torch.cuda.synchronize()
            assert torch.equal(
                output[:r].view(torch.int32), expected_decode[:r].view(torch.int32)
            ), f"{label} rows={r} limit={limit}"
            assert torch.isnan(output[r:]).all()

    # Also verify prefill route when max_rows >= 256 (exercises WidePrefill / prefill kernels!)
    if max_rows >= 256:
        partial.fill_(float("nan"))
        output.fill_(float("nan"))
        _launch(max_rows)
        torch.cuda.synchronize()
        assert torch.isfinite(output).all()
        if side == 1:
            exact_p = x.cpu().double() @ weight
            baseline_p = (x @ weight.bfloat16().cuda()).double().cpu()
            got_p = output.cpu().double().view(max_rows, n // 128, 128)
            for shard in (0, n // 128 - 1):
                err_p = torch.linalg.vector_norm(got_p[:, shard] - exact_p)
                bound_p = torch.linalg.vector_norm(baseline_p - exact_p)
                assert err_p <= 1.01 * bound_p, f"{label} prefill shard={shard}: err={err_p.item()} bound={bound_p.item()}"
        else:
            x_scaled_p = (x.cpu().double() * scales_f64[None, :]).reshape(max_rows, k // 128, 128).sum(dim=1)
            exact_p = x_scaled_p @ unit.double()
            baseline_p = (x @ w_full_bf16).double().cpu()
            err_p = torch.linalg.vector_norm(output.cpu().double() - exact_p)
            bound_p = torch.linalg.vector_norm(baseline_p - exact_p)
            assert err_p <= 1.01 * bound_p, f"{label} prefill s2: err={err_p.item()} bound={bound_p.item()}"
