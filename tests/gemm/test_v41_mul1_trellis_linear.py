"""DeepSeek V4.1 dense MUL1 K3, K4, K5, K6 AOT compile + Torch oracle verification.

Validates ``compile_trellis_linear_aot`` and runtime execution on every V4.1 dense
shape and bitrate required for Mia DS4.1 / V4.1-dSpark:
  - K3 (drafter): 5120->1280, 5120->512, 1280->32768, 4096->1024, 8192->5120 (s1/s2),
    5120->2304, 2304->5120 (s1/s2), 15360->5120 (s1/s2)
  - K4 (drafter): 5120->1280, 5120->512, 1280->32768, 4096->1024, 8192->5120 (s1/s2),
    5120->2304, 2304->5120 (s1/s2), 15360->5120 (s1/s2)
  - K5 (core + shared FFN): 5120->1280, 5120->4096, 5120->2048, 5120->512, 1280->32768,
    4096->1024, 8192->5120 (s1/s2), 5120->2304, 2304->5120 (s1/s2), 1152->5120 (s2)
  - K6 (head + indexer): 5120->129280, 5120->64640 (F32 out), 1280->4096

Each case checks:
  1. ``compile_trellis_linear_aot`` succeeds cleanly (``input_dtype='bf16'``,
     ``sharded_side=1`` / ``2`` as required).
  2. Runtime FP32 output matches the independent FP64 ``Reference("mul1")`` oracle within
     the established 1.01x BF16 GEMM accuracy bound across decode AND prefill rows.
  3. Bitwise invariance across decode row counts including K5/K3/K4 edge rows
     (``1, 7, 16, 32, 33, 48, 49, 64``) and CTA budgets (``1, 48, 188*4``).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.conftest import require_b12x
from tests._reference.native_trellis import Reference


# (label, K, N, bits, sharded_side, max_rows)
V41_MUL1_DENSE_CASES = (
    # K3 (ALL V4.1 drafter shapes)
    ("v41_k3_5120_1280", 5120, 1280, 3, 1, 256),
    ("v41_k3_5120_512", 5120, 512, 3, 1, 256),
    ("v41_k3_1280_32768", 1280, 32768, 3, 1, 256),
    ("v41_k3_4096_1024", 4096, 1024, 3, 1, 256),
    ("v41_k3_8192_5120_s1", 8192, 5120, 3, 1, 256),
    ("v41_k3_8192_5120_s2", 8192, 5120, 3, 2, 256),
    ("v41_k3_5120_2304", 5120, 2304, 3, 1, 256),
    ("v41_k3_2304_5120_s1", 2304, 5120, 3, 1, 256),
    ("v41_k3_2304_5120_s2", 2304, 5120, 3, 2, 256),
    ("v41_k3_15360_5120_s1", 15360, 5120, 3, 1, 256),
    ("v41_k3_15360_5120_s2", 15360, 5120, 3, 2, 256),
    # K4 (ALL V4.1 drafter shapes)
    ("v41_k4_5120_1280", 5120, 1280, 4, 1, 256),
    ("v41_k4_5120_512", 5120, 512, 4, 1, 256),
    ("v41_k4_1280_32768", 1280, 32768, 4, 1, 256),
    ("v41_k4_4096_1024", 4096, 1024, 4, 1, 256),
    ("v41_k4_8192_5120_s1", 8192, 5120, 4, 1, 256),
    ("v41_k4_8192_5120_s2", 8192, 5120, 4, 2, 256),
    ("v41_k4_5120_2304", 5120, 2304, 4, 1, 256),
    ("v41_k4_2304_5120_s1", 2304, 5120, 4, 1, 256),
    ("v41_k4_2304_5120_s2", 2304, 5120, 4, 2, 256),
    ("v41_k4_15360_5120_s1", 15360, 5120, 4, 1, 256),
    ("v41_k4_15360_5120_s2", 15360, 5120, 4, 2, 256),
    # K5 (ALL V4.1 core + shared FFN shapes, including 2304->5120 & TP2 1152->5120)
    ("v41_k5_5120_1280", 5120, 1280, 5, 1, 256),
    ("v41_k5_5120_4096", 5120, 4096, 5, 1, 256),
    ("v41_k5_5120_2048", 5120, 2048, 5, 1, 256),
    ("v41_k5_5120_512", 5120, 512, 5, 1, 256),
    ("v41_k5_1280_32768", 1280, 32768, 5, 1, 256),
    ("v41_k5_4096_1024", 4096, 1024, 5, 1, 256),
    ("v41_k5_8192_5120_s1", 8192, 5120, 5, 1, 256),
    ("v41_k5_8192_5120_s2", 8192, 5120, 5, 2, 256),
    ("v41_k5_5120_2304", 5120, 2304, 5, 1, 256),
    ("v41_k5_2304_5120_s1", 2304, 5120, 5, 1, 256),
    ("v41_k5_2304_5120_s2", 2304, 5120, 5, 2, 256),
    ("v41_k5_1152_5120_s2", 1152, 5120, 5, 2, 256),
    # K6 (head + indexer)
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
    max_dec_err = 0.0
    max_dec_bound = 0.0
    max_dec_ratio = 0.0
    if side == 1:
        weight = unit.double() * scales_f64[:, None]
        exact = x_dec_f64 @ weight
        baseline = (x[:decode_rows] @ weight.bfloat16().cuda()).double().cpu()
        got = expected_decode.cpu().double().view(decode_rows, n // 128, 128)
        for shard in (0, n // 256, n // 128 - 1):
            err = float(torch.linalg.vector_norm(got[:, shard] - exact).item())
            bound = float(torch.linalg.vector_norm(baseline - exact).item())
            ratio = err / bound if bound > 0 else 0.0
            if ratio >= max_dec_ratio:
                max_dec_err, max_dec_bound, max_dec_ratio = err, bound, ratio
            assert err <= 1.01 * bound, f"{label} shard={shard}: err={err} bound={bound}"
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
        err = float(torch.linalg.vector_norm(expected_decode.cpu().double() - exact).item())
        bound = float(torch.linalg.vector_norm(baseline - exact).item())
        max_dec_err, max_dec_bound = err, bound
        max_dec_ratio = err / bound if bound > 0 else 0.0
        assert err <= 1.01 * bound, f"{label} s2: err={err} bound={bound}"

    # Bitwise row-count and CTA-budget invariance across decode sizes including edges 32/33 and 48/49
    edge_rows = sorted({r for r in (1, 7, 16, 32, 33, 48, 49, decode_rows) if r <= decode_rows})
    for r in edge_rows:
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
    prefill_ratio_str = "n/a"
    if max_rows >= 256:
        partial.fill_(float("nan"))
        output.fill_(float("nan"))
        _launch(max_rows)
        torch.cuda.synchronize()
        assert torch.isfinite(output).all()
        max_pre_ratio = 0.0
        if side == 1:
            exact_p = x.cpu().double() @ weight
            baseline_p = (x @ weight.bfloat16().cuda()).double().cpu()
            got_p = output.cpu().double().view(max_rows, n // 128, 128)
            for shard in (0, n // 128 - 1):
                err_p = float(torch.linalg.vector_norm(got_p[:, shard] - exact_p).item())
                bound_p = float(torch.linalg.vector_norm(baseline_p - exact_p).item())
                max_pre_ratio = max(max_pre_ratio, err_p / bound_p if bound_p > 0 else 0.0)
                assert err_p <= 1.01 * bound_p, f"{label} prefill shard={shard}: err={err_p} bound={bound_p}"
        else:
            x_scaled_p = (x.cpu().double() * scales_f64[None, :]).reshape(max_rows, k // 128, 128).sum(dim=1)
            exact_p = x_scaled_p @ unit.double()
            baseline_p = (x @ w_full_bf16).double().cpu()
            err_p = float(torch.linalg.vector_norm(output.cpu().double() - exact_p).item())
            bound_p = float(torch.linalg.vector_norm(baseline_p - exact_p).item())
            max_pre_ratio = err_p / bound_p if bound_p > 0 else 0.0
            assert err_p <= 1.01 * bound_p, f"{label} prefill s2: err={err_p} bound={bound_p}"
        prefill_ratio_str = f"{max_pre_ratio:.4f}"

    print(
        f"[v41_dense] {label}: dec_err={max_dec_err:.4e} dec_bound={max_dec_bound:.4e} "
        f"dec_ratio={max_dec_ratio:.4f} prefill_ratio={prefill_ratio_str} edges={edge_rows}",
        flush=True,
    )
