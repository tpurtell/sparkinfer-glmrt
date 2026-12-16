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

import re
import types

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


def test_mul1_k5_sm120_decode_support_and_routes_cpu(monkeypatch) -> None:
    """Pure-CPU contract: SM120 gate, MUL1-only K5 admission, routes, and v1/v2 policy."""
    from b12x.gemm.trellis_linear import _sm120_decode
    from b12x.integration.cuteafd.trellis_linear import geometry

    monkeypatch.setattr(_sm120_decode, "resolve_target_cc", lambda: (12, 0))
    for k, n, side in (
        (5120, 4096, 1),
        (5120, 2304, 1),
        (5120, 2048, 1),
        (5120, 1280, 1),
        (5120, 1152, 1),
        (5120, 512, 1),
        (4096, 1024, 1),
        (2304, 5120, 1),
        (2304, 5120, 2),
        (1152, 5120, 2),
        (8192, 5120, 1),
        (8192, 5120, 2),
        (1280, 32768, 1),
        (1536, 24576, 1),
        (1536, 4096, 1),
        (1280, 4096, 1),
        (512, 4096, 1),
    ):
        g = geometry(k, n, bits=5, codebook="mul1", sharded_side=side,
                     rotation_count=1, max_rows=64, input_dtype="bf16")
        assert _sm120_decode.supports_sm120_decode(g), (k, n, side)

    # Reject non-MUL1 K5, F16 input, grouped, narrow N < 512, and SM121.
    assert not _sm120_decode.supports_sm120_decode(
        geometry(5120, 4096, bits=5, codebook="mcg", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")
    )
    assert not _sm120_decode.supports_sm120_decode(
        geometry(5120, 4096, bits=5, codebook="mul1", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="f16")
    )
    assert not _sm120_decode.supports_sm120_decode(
        geometry(5120, 4096, bits=5, codebook="mul1", sharded_side=1, rotation_count=4, max_rows=64, groups=4, input_dtype="bf16")
    )
    assert not _sm120_decode.supports_sm120_decode(
        geometry(5120, 256, bits=5, codebook="mul1", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")
    )

    # Verify splits==5 K5 routing and 8192->5120 N64 routing.
    assert _sm120_decode._sm120_route_for_shape(5120, 512, 5, 5, False)[0] == ("n16_unfused", 2)
    assert _sm120_decode._sm120_route_for_shape(5120, 512, 5, 5, False)[1:] == (("n16_par", 2, True),) * 4
    assert _sm120_decode._sm120_route_for_shape(5120, 1280, 5, 5, False)[:3] == (
        ("n16_par", 2, False),
        ("n16_par", 2, True),
        ("n16_par", 2, True),
    )
    assert _sm120_decode._sm120_route_for_shape(5120, 2304, 5, 5, False)[:3] == (
        ("n16_par", 2, False),
        ("n16_par", 2, True),
        ("smem", 4, 1, False),
    )
    assert _sm120_decode._sm120_route_for_shape(5120, 4096, 5, 5, False)[:2] == (
        ("n16_par", 2, False),
        ("smem", 4, 1, False),
    )
    assert _sm120_decode._sm120_route_for_shape(8192, 5120, 8, 5, False)[1] == ("smem", 4, 1, False)
    # Existing K6 route stays untouched.
    assert _sm120_decode._sm120_route_for_shape(5120, 4096, 5, 6, False)[0] == ("n16_unfused", 2)
    assert _sm120_decode._sm120_route_for_shape(8192, 5120, 8, 6, False)[1] == ("smem", 4, 2, False)

    # Verify v2 vs v1_L1 selection.
    d_k5 = _sm120_decode.Sm120Decode(
        geometry(2304, 5120, bits=5, codebook="mul1", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")
    )
    assert d_k5._use_k5_v2(is_n16_par=True, active=0, warps=10) is True
    assert d_k5._use_k5_v2(is_n16_par=True, active=0, warps=12) is False
    assert d_k5._use_k5_v2(is_n16_par=True, active=1, warps=12) is True
    assert d_k5._use_k5_v2(is_n16_par=False) is False

    monkeypatch.setattr(_sm120_decode, "resolve_target_cc", lambda: (12, 1))
    assert not _sm120_decode.supports_sm120_decode(
        geometry(5120, 4096, bits=5, codebook="mul1", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")
    )


class _CpuScalar:
    """Scalar shim so ``Sm120Decode._lane_w_bases`` and ``_lane_consts`` run verbatim on CPU."""

    def __init__(self, value: int) -> None:
        self.value = int(value)

    def to(self, _dtype) -> "_CpuScalar":
        return self

    def __int__(self) -> int:
        return self.value

    def __bool__(self) -> bool:
        return self.value != 0

    def __add__(self, other) -> "_CpuScalar":
        return _CpuScalar(self.value + int(other))

    def __radd__(self, other) -> "_CpuScalar":
        return _CpuScalar(int(other) + self.value)

    def __sub__(self, other) -> "_CpuScalar":
        return _CpuScalar(self.value - int(other))

    def __rsub__(self, other) -> "_CpuScalar":
        return _CpuScalar(int(other) - self.value)

    def __mul__(self, other) -> "_CpuScalar":
        return _CpuScalar(self.value * int(other))

    def __rmul__(self, other) -> "_CpuScalar":
        return _CpuScalar(int(other) * self.value)

    def __and__(self, other) -> "_CpuScalar":
        return _CpuScalar(self.value & int(other))

    def __or__(self, other) -> "_CpuScalar":
        return _CpuScalar(self.value | int(other))

    def __xor__(self, other) -> "_CpuScalar":
        return _CpuScalar(self.value ^ int(other))

    def __lshift__(self, other) -> "_CpuScalar":
        return _CpuScalar(self.value << int(other))

    def __rshift__(self, other) -> "_CpuScalar":
        return _CpuScalar(self.value >> int(other))

    def __lt__(self, other) -> "_CpuScalar":
        return _CpuScalar(1 if self.value < int(other) else 0)

    def __le__(self, other) -> "_CpuScalar":
        return _CpuScalar(1 if self.value <= int(other) else 0)

    def __gt__(self, other) -> "_CpuScalar":
        return _CpuScalar(1 if self.value > int(other) else 0)

    def __ge__(self, other) -> "_CpuScalar":
        return _CpuScalar(1 if self.value >= int(other) else 0)

    def __eq__(self, other) -> "_CpuScalar":  # type: ignore[override]
        return _CpuScalar(1 if self.value == int(other) else 0)

    def __ne__(self, other) -> "_CpuScalar":  # type: ignore[override]
        return _CpuScalar(1 if self.value != int(other) else 0)


def _eval_sm120_k5_lane_geom_on_cpu(
    monkeypatch: pytest.MonkeyPatch, *, use_v2: bool
) -> tuple[list[tuple[int, int]], dict[str, np.ndarray]]:
    """Execute real ``Sm120Decode._lane_w_bases`` and ``_lane_consts`` for K5 on CPU."""
    from b12x.gemm.trellis_linear import _sm120_decode
    from b12x.integration.cuteafd.trellis_linear import geometry

    d_k5 = _sm120_decode.Sm120Decode(
        geometry(5120, 4096, bits=5, codebook="mul1", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")
    )
    with monkeypatch.context() as mp:
        mp.setattr(_sm120_decode, "Int32", _CpuScalar)
        mp.setattr(_sm120_decode, "Int64", _CpuScalar)
        mp.setattr(_sm120_decode, "Uint32", _CpuScalar)
        mp.setattr(_sm120_decode.cutlass, "select_", lambda cond, a, b: a if bool(cond) else b)
        bases_fn = _sm120_decode.Sm120Decode._lane_w_bases.__wrapped__
        consts_fn = _sm120_decode.Sm120Decode._lane_consts.__wrapped__
        w_bases: list[tuple[int, int]] = []
        consts: dict[str, list[int]] = {
            "prev_lane": [],
            "shift": [],
            "lane_lt24": [],
            "idx_a": [],
            "idx_b": [],
            "sel_flag": [],
        }
        for lane in range(32):
            b0, b1 = bases_fn(d_k5, _CpuScalar(0), _CpuScalar(lane), use_v2)
            w_bases.append((int(b0), int(b1)))
            (
                prev_lane, shift, _k0_0, _k1_0, _k0_1, _k1_1, _sh0, _sh1, _fsh,
                lane_lt24, _p_mod3_eq0, idx_a, idx_b, _idx_c, sel_flag,
            ) = consts_fn(d_k5, _CpuScalar(lane), use_v2)
            consts["prev_lane"].append(int(prev_lane))
            consts["shift"].append(int(shift))
            consts["lane_lt24"].append(int(lane_lt24))
            consts["idx_a"].append(int(idx_a))
            consts["idx_b"].append(int(idx_b))
            consts["sel_flag"].append(int(sel_flag))
    return w_bases, {k: np.asarray(v, dtype=np.uint64)[None, :] for k, v in consts.items()}


def _capture_k5_emitted_ptx(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """Invoke both real K5 MUL1 decoder intrinsics on CPU and capture exact PTX passed to LLVM."""
    import b12x._lib.intrinsics as intr

    captured: list[tuple[str, str]] = []

    class _DummyScalar:
        def __init__(self, val):
            self.val = val

        def ir_value(self, *, loc=None, ip=None):
            return self.val

    class _DummyStructType:
        @staticmethod
        def get_literal(items):
            return ("struct", len(items))

    class _DummyAsmDialect:
        AD_ATT = "AD_ATT"

    def _inline_asm(_ret_ty, _args, asm_str, constraints, **_kwargs):
        captured.append((str(asm_str), str(constraints)))
        return ("asm_result", len(captured) - 1)

    def _extractvalue(_ty, val, idx, **_kwargs):
        return (val, tuple(idx))

    fake_llvm = types.SimpleNamespace(
        StructType=_DummyStructType,
        AsmDialect=_DummyAsmDialect,
        inline_asm=_inline_asm,
        extractvalue=_extractvalue,
    )
    fake_t = types.SimpleNamespace(i32=lambda: "i32")

    with monkeypatch.context() as mp:
        mp.setattr(intr, "llvm", fake_llvm)
        mp.setattr(intr, "T", fake_t)
        mp.setattr(intr, "Uint32", _DummyScalar)
        mp.setattr(intr, "Int32", _DummyScalar)
        intr.packed_dequant_trellis_mul1_k5_v2_to_half2x4.__wrapped__(0, 0, 0, 0, 0, 0, 0)
        intr.packed_dequant_trellis_mul1_k5_v1_to_half2x4.__wrapped__(0, 0, 0, 0, 0)

    assert len(captured) == 2
    assert captured[0][1] == "=r,=r,=&r,=&r,r,r,r,r,r,r,r"
    assert captured[1][1] == "=r,=r,=&r,=&r,r,r,r,r,r"
    return captured[0][0], captured[1][0]


def _ptx_prmt(a: np.ndarray, b: np.ndarray, sel: int) -> np.ndarray:
    by = [(a >> np.uint64(8 * i)) & np.uint64(0xFF) for i in range(4)] + [
        (b >> np.uint64(8 * i)) & np.uint64(0xFF) for i in range(4)
    ]
    out = np.zeros_like(a, dtype=np.uint64)
    for i in range(4):
        idx = (sel >> (4 * i)) & 0xF
        assert idx < 8, f"Unsupported prmt nibble {idx}"
        out |= by[idx] << np.uint64(8 * i)
    return out


def _emulate_k5_warp_ptx(
    asm: str, env: dict[str, np.ndarray], num_tiles: int
) -> dict[str, np.ndarray]:
    """Emulate 32-lane warp PTX (including shfl.sync.idx, setp, selp) across ``[T, 32]``."""
    mask32 = np.uint64(0xFFFFFFFF)
    shape = (num_tiles, 32)
    regs: dict[str, np.ndarray] = {
        k: np.broadcast_to(np.asarray(v, dtype=np.uint64), shape).copy()
        for k, v in env.items()
    }
    preds: dict[str, np.ndarray] = {}
    clean = re.sub(r"//.*", "", asm).replace("{", "").replace("}", "")
    for stmt in clean.split(";"):
        stmt = stmt.strip()
        if not stmt or stmt.startswith(".reg"):
            continue
        op, rest = stmt.split(None, 1)
        args = [tok.strip() for tok in rest.split(",")]

        def _u32(tok: str) -> np.ndarray:
            if tok in regs:
                return regs[tok]
            return np.full(shape, np.uint64(int(tok, 0)) & mask32, dtype=np.uint64)

        if op == "mov.b32":
            regs[args[0]] = _u32(args[1]) & mask32
        elif op == "and.b32":
            regs[args[0]] = (_u32(args[1]) & _u32(args[2])) & mask32
        elif op == "shr.u32":
            regs[args[0]] = (_u32(args[1]) >> np.minimum(_u32(args[2]), np.uint64(63))) & mask32
        elif op == "shf.r.wrap.b32":
            lo = _u32(args[1]) & mask32
            hi = _u32(args[2]) & mask32
            sh = _u32(args[3]) & np.uint64(31)
            regs[args[0]] = (((hi << np.uint64(32)) | lo) >> sh) & mask32
        elif op == "setp.ne.u32":
            preds[args[0]] = (_u32(args[1]) & mask32) != (_u32(args[2]) & mask32)
        elif op == "setp.gt.u32":
            preds[args[0]] = (_u32(args[1]) & mask32) > (_u32(args[2]) & mask32)
        elif op == "selp.b32":
            regs[args[0]] = np.where(preds[args[3]], _u32(args[1]), _u32(args[2])) & mask32
        elif op == "shfl.sync.idx.b32":
            assert int(args[3], 0) == 0x1F and int(args[4], 0) == 0xFFFFFFFF
            src = _u32(args[1])
            lane_idx = (_u32(args[2]) & np.uint64(31)).astype(np.intp)
            regs[args[0]] = np.take_along_axis(src, lane_idx, axis=1) & mask32
        elif op == "mul.lo.u32":
            regs[args[0]] = (_u32(args[1]) * _u32(args[2])) & mask32
        elif op == "dp4a.u32.u32":
            a_v, b_v, c_v = _u32(args[1]), _u32(args[2]), _u32(args[3])
            acc = c_v.copy()
            for byte_i in range(4):
                sh = np.uint64(8 * byte_i)
                acc = acc + ((a_v >> sh) & np.uint64(0xFF)) * ((b_v >> sh) & np.uint64(0xFF))
            regs[args[0]] = acc & mask32
        elif op == "prmt.b32":
            regs[args[0]] = _ptx_prmt(_u32(args[1]), _u32(args[2]), int(args[3], 0)) & mask32
        elif op == "fma.rn.f16x2":
            a_v, b_v, c_v = _u32(args[1]), _u32(args[2]), _u32(args[3])
            parts = []
            for sh in (0, 16):
                a_h = ((a_v >> np.uint64(sh)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                b_h = ((b_v >> np.uint64(sh)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                c_h = ((c_v >> np.uint64(sh)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                out_h = (a_h * b_h + c_h).astype(np.float16).view(np.uint16).astype(np.uint64)
                parts.append(out_h << np.uint64(sh))
            regs[args[0]] = (parts[0] | parts[1]) & mask32
        else:
            raise AssertionError(f"Unsupported PTX instruction in K5 emulator: {op}")
    return regs


def _encode_k5_from_definition(
    rng: np.random.Generator, num_tiles: int
) -> tuple[np.ndarray, np.ndarray]:
    """Encode ``num_tiles`` directly from the tail-biting K=5 trellis definition (5 bits/weight)."""
    sym = rng.integers(0, 32, (num_tiles, 256), dtype=np.uint64)
    st = np.zeros(num_tiles, dtype=np.uint64)
    for i in range(252, 256):
        st = ((st << np.uint64(5)) | sym[:, i]) & np.uint64(0xFFFF)
    states = np.zeros((num_tiles, 256), dtype=np.uint64)
    for i in range(256):
        st = ((st << np.uint64(5)) | sym[:, i]) & np.uint64(0xFFFF)
        states[:, i] = st
    bits = ((sym[:, :, None] >> np.arange(4, -1, -1, dtype=np.uint64)) & np.uint64(1)).reshape(
        num_tiles, 1280
    )
    words = (
        bits.reshape(num_tiles, 40, 32) << np.arange(31, -1, -1, dtype=np.uint64)
    ).sum(axis=2).astype(np.uint32)
    return words, states


def _mul1_lut_u16() -> np.ndarray:
    """Independent FP16 bit-pattern lookup table for all 65,536 MUL1 16-bit trellis states."""
    states = np.arange(65536, dtype=np.uint32)
    raw = states * np.uint32(0x83DCD12D)
    summed = sum((raw >> shift) & np.uint32(0xFF) for shift in (0, 8, 16, 24))
    accum = (summed + np.uint32(0x6400)).astype("<u2").view("<f2").astype(np.float64)
    inv, bias = np.array([0x1EEE, 0xC931], dtype="<u2").view("<f2").astype(np.float64)
    return (accum * inv + bias).astype(np.float16).view(np.uint16)


def _emulate_k5_tiles_with_kernel_ptx(
    monkeypatch: pytest.MonkeyPatch,
    words_u32: np.ndarray,
    w_bases: list[tuple[int, int]],
    consts: dict[str, np.ndarray],
    ptx: str,
    *,
    use_v2: bool,
    inactive_fill: int = 0,
) -> np.ndarray:
    """Drive real ``_load_tile_words`` + ``_decode_words_bf16`` + emitted warp PTX on CPU."""
    from b12x.gemm.trellis_linear import _sm120_decode
    from b12x.integration.cuteafd.trellis_linear import geometry

    num_tiles = words_u32.shape[0]
    w64 = words_u32.astype(np.uint64)
    d_k5 = _sm120_decode.Sm120Decode(
        geometry(5120, 4096, bits=5, codebook="mul1", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")
    )

    def _sim_ld_v2_pred(addr, off, _policy, pred):
        if int(pred) != 0:
            byte_addr = int(addr) + int(off)
            assert byte_addr % 8 == 0 and 0 <= byte_addr and byte_addr + 8 <= 160, byte_addr
            idx = byte_addr // 4
            return w64[:, idx], w64[:, idx + 1]
        fill = np.full(num_tiles, np.uint64(inactive_fill), dtype=np.uint64)
        return fill, fill

    def _sim_ld_l1_u32(addr, off, _policy):
        byte_addr = int(addr) + int(off)
        assert byte_addr % 4 == 0 and 0 <= byte_addr and byte_addr + 4 <= 160, byte_addr
        return w64[:, byte_addr // 4]

    def _sim_k5_v2(u0, u1, idx_a, idx_b, prev_lane, shift, flags):
        res = _emulate_k5_warp_ptx(
            ptx,
            {
                "$4": u0,
                "$5": u1,
                "$6": idx_a,
                "$7": idx_b,
                "$8": prev_lane,
                "$9": shift,
                "$10": flags,
            },
            num_tiles,
        )
        return res["$0"], res["$1"], res["$2"], res["$3"]

    def _sim_k5_v1(u0, u1, prev_lane, shift, is_r0):
        res = _emulate_k5_warp_ptx(
            ptx,
            {
                "$4": u0,
                "$5": u1,
                "$6": prev_lane,
                "$7": shift,
                "$8": is_r0,
            },
            num_tiles,
        )
        return res["$0"], res["$1"], res["$2"], res["$3"]

    with monkeypatch.context() as mp:
        mp.setattr(_sm120_decode, "_ld_l2_v2_off_pf_pred", _sim_ld_v2_pred)
        mp.setattr(_sm120_decode, "_ld_l1_u32_off_pf", _sim_ld_l1_u32)
        mp.setattr(_sm120_decode, "packed_dequant_trellis_mul1_k5_v2_to_half2x4", _sim_k5_v2)
        mp.setattr(_sm120_decode, "packed_dequant_trellis_mul1_k5_v1_to_half2x4", _sim_k5_v1)
        mp.setattr(_sm120_decode, "_f16x2_to_bf16x2", lambda h: h)

        load_fn = _sm120_decode.Sm120Decode._load_tile_words.__wrapped__
        dec_fn = _sm120_decode.Sm120Decode._decode_words_bf16.__wrapped__
        u0_lanes = []
        u1_lanes = []
        pred = consts["lane_lt24"][0]
        for lane in range(32):
            b0, b1 = w_bases[lane]
            lu0, lu1 = load_fn(d_k5, b0, b1, 0, 0, int(pred[lane]), use_v2)
            u0_lanes.append(lu0)
            u1_lanes.append(lu1)
        u0 = np.stack(u0_lanes, axis=1)
        u1 = np.stack(u1_lanes, axis=1)
        h0, h1, h2, h3 = dec_fn(
            d_k5, u0, u1, consts["prev_lane"], consts["shift"],
            0, 0, 0, 0, 0, 0, 0,
            0, consts["idx_a"], consts["idx_b"], 0, consts["sel_flag"],
            use_v2,
        )

    out = np.zeros((num_tiles, 32, 8), dtype=np.uint16)
    for pair, packed_h2 in enumerate((h0, h1, h2, h3)):
        out[:, :, 2 * pair] = (packed_h2 & np.uint64(0xFFFF)).astype(np.uint16)
        out[:, :, 2 * pair + 1] = (packed_h2 >> np.uint64(16)).astype(np.uint16)
    return out.reshape(num_tiles, 256)


def test_mul1_k5_sm120_decode_ptx_emulation_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Emulate BOTH emitted K5 MUL1 decoder PTX variants on CPU across all 65,536 states."""
    v2_bases, v2_consts = _eval_sm120_k5_lane_geom_on_cpu(monkeypatch, use_v2=True)
    v1_bases, v1_consts = _eval_sm120_k5_lane_geom_on_cpu(monkeypatch, use_v2=False)
    v2_ptx, v1_ptx = _capture_k5_emitted_ptx(monkeypatch)

    # Active lane predicate must cover exactly 20 lanes (20 * 8B = 160B exact K5 tile).
    assert np.array_equal(v2_consts["lane_lt24"][0], np.array([1] * 20 + [0] * 12, dtype=np.uint64))
    assert v1_bases[0] == (0, 4) and v1_bases[31] == (152, 156)

    lut_u16 = _mul1_lut_u16()

    # 1. Fixed deterministic packed tiles (independent of RNG version).
    fixed_words = np.array(
        [
            [(0x13579BDF * (w + 1) + 0x2468ACE0) & 0xFFFFFFFF for w in range(40)],
            [(0xCAFEBABE ^ ((w * 0x9E3779B1) & 0xFFFFFFFF)) for w in range(40)],
            [0x00000000 if w % 2 == 0 else 0xFFFFFFFF for w in range(40)],
            [0xAAAA5555 for _ in range(40)],
        ],
        dtype=np.uint32,
    )
    fixed_states = Reference.codewords(fixed_words.tobytes(), 5)
    expected_fixed = lut_u16[fixed_states.astype(np.int64)]
    fixed_v2 = _emulate_k5_tiles_with_kernel_ptx(
        monkeypatch, fixed_words, v2_bases, v2_consts, v2_ptx, use_v2=True
    )
    fixed_v2_poison = _emulate_k5_tiles_with_kernel_ptx(
        monkeypatch, fixed_words, v2_bases, v2_consts, v2_ptx, use_v2=True, inactive_fill=0xDEADBEEF
    )
    fixed_v1 = _emulate_k5_tiles_with_kernel_ptx(
        monkeypatch, fixed_words, v1_bases, v1_consts, v1_ptx, use_v2=False
    )
    assert np.array_equal(fixed_v2, expected_fixed)
    assert np.array_equal(fixed_v2_poison, expected_fixed)
    assert np.array_equal(fixed_v1, expected_fixed)

    # Cross-check 16x16 coordinate mapping against Reference("mul1").decode_tiles.
    ref_tiles = Reference("mul1").decode_tiles(fixed_words.tobytes(), 5).astype(np.float16)
    got_tiles = np.empty_like(ref_tiles)
    fixed_f16 = fixed_v2.view(np.float16).reshape(4, 32, 8)
    for lane in range(32):
        r, c = 2 * (lane % 4), lane // 4
        coords = (
            (r, c), (r + 1, c), (r + 8, c), (r + 9, c),
            (r, c + 8), (r + 1, c + 8), (r + 8, c + 8), (r + 9, c + 8),
        )
        for j, (rr, cc) in enumerate(coords):
            got_tiles[:, rr, cc] = fixed_f16[:, lane, j]
    assert np.array_equal(got_tiles.view(np.uint16), ref_tiles.view(np.uint16))

    # 2. First-principles tail-biting K=5 encoder across 4,096 tiles covering ALL 65,536 states.
    words_def, states_def = _encode_k5_from_definition(np.random.default_rng(890_5), 4096)
    assert int(np.unique(states_def).size) == 65536
    assert np.array_equal(Reference.codewords(words_def.tobytes(), 5), states_def.astype(np.uint32))
    expected_def = lut_u16[states_def.astype(np.int64)]
    assert np.array_equal(
        _emulate_k5_tiles_with_kernel_ptx(monkeypatch, words_def, v2_bases, v2_consts, v2_ptx, use_v2=True),
        expected_def,
    )
    assert np.array_equal(
        _emulate_k5_tiles_with_kernel_ptx(monkeypatch, words_def, v1_bases, v1_consts, v1_ptx, use_v2=False),
        expected_def,
    )

    # 3. Negative mutation checks: wrong shift, wrong word base, swapped select flags,
    #    16-instead-of-20 active lanes, and wrong w4..w7 / w0..w3 window MUST all fail.
    for use_v2, bases, consts, ptx in (
        (True, v2_bases, v2_consts, v2_ptx),
        (False, v1_bases, v1_consts, v1_ptx),
    ):
        # (a) Wrong shift
        bad_shift = dict(consts, shift=(consts["shift"] + np.uint64(8)) & np.uint64(31))
        assert not np.array_equal(
            _emulate_k5_tiles_with_kernel_ptx(monkeypatch, fixed_words, bases, bad_shift, ptx, use_v2=use_v2),
            expected_fixed,
        )
        # (b) Wrong word base
        bad_bases = (
            [((b0 + 8) % 160, (b1 + 8) % 160) for b0, b1 in bases]
            if use_v2
            else [((b0 + 4) % 156, ((b0 + 4) % 156) + 4) for b0, _ in bases]
        )
        assert not np.array_equal(
            _emulate_k5_tiles_with_kernel_ptx(monkeypatch, fixed_words, bad_bases, consts, ptx, use_v2=use_v2),
            expected_fixed,
        )
        # (c) Swapped select flags
        bad_sel = dict(consts, sel_flag=consts["sel_flag"] ^ np.uint64(1))
        assert not np.array_equal(
            _emulate_k5_tiles_with_kernel_ptx(monkeypatch, fixed_words, bases, bad_sel, ptx, use_v2=use_v2),
            expected_fixed,
        )
        # (d) Wrong window shift (w0..w3 vs w4..w7)
        bad_win_ptx = ptx.replace("shf.r.wrap.b32 wb, lo, hi, 20;", "shf.r.wrap.b32 wb, lo, hi, 21;", 1)
        assert bad_win_ptx != ptx
        assert not np.array_equal(
            _emulate_k5_tiles_with_kernel_ptx(monkeypatch, fixed_words, bases, consts, bad_win_ptx, use_v2=use_v2),
            expected_fixed,
        )
        bad_lo_ptx = ptx.replace("shr.u32 t2, lo, 5;", "shr.u32 t2, lo, 6;", 1)
        assert bad_lo_ptx != ptx
        assert not np.array_equal(
            _emulate_k5_tiles_with_kernel_ptx(monkeypatch, fixed_words, bases, consts, bad_lo_ptx, use_v2=use_v2),
            expected_fixed,
        )

    # (e) 16 instead of 20 active load lanes on v2
    bad_lanes = dict(v2_consts, lane_lt24=np.array([[1] * 16 + [0] * 16], dtype=np.uint64))
    assert not np.array_equal(
        _emulate_k5_tiles_with_kernel_ptx(monkeypatch, fixed_words, v2_bases, bad_lanes, v2_ptx, use_v2=True),
        expected_fixed,
    )


SM120_K5_BITWISE_CASES = (
    ("k5_5120_4096_s1", 5120, 4096, 1),
    ("k5_5120_2304_s1", 5120, 2304, 1),
    ("k5_5120_1280_s1", 5120, 1280, 1),
    ("k5_5120_1152_s1", 5120, 1152, 1),
    ("k5_5120_512_s1", 5120, 512, 1),
    ("k5_4096_1024_s1", 4096, 1024, 1),
    ("k5_2304_5120_s1", 2304, 5120, 1),
    ("k5_2304_5120_s2", 2304, 5120, 2),
    ("k5_1152_5120_s2", 1152, 5120, 2),
    ("k5_8192_5120_s1", 8192, 5120, 1),
    ("k5_8192_5120_s2", 8192, 5120, 2),
    ("k5_1280_32768_s1", 1280, 32768, 1),
    ("k5_1536_24576_s1", 1536, 24576, 1),
    ("k5_512_4096_s1", 512, 4096, 1),
)


@pytest.mark.parametrize("label,k,n,side", SM120_K5_BITWISE_CASES, ids=[c[0] for c in SM120_K5_BITWISE_CASES])
def test_mul1_k5_sm120_decode_bitwise_and_live_graph(
    label: str, k: int, n: int, side: int, monkeypatch
) -> None:
    """Prove SM120 MUL1 K5 Sm120Decode matches _decode_existing bitwise across exact & live CUDA graphs."""
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("Sm120Decode fast path is SM120-only")

    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.trellis_linear import _sm120_decode
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    cap = 64
    splits = (k + 1023) // 1024
    rng = np.random.default_rng(890_100 + k * 7 + n * 3 + side)
    x = torch.tensor(rng.normal(0.0, 0.1, (cap, k)), device=device, dtype=torch.bfloat16)
    inputs = torch.tensor([x.data_ptr()], dtype=torch.int64, device=device)
    payload = torch.tensor(rng.integers(0, 256, k * n * 5 // 8, dtype=np.uint8), device=device)
    scales = torch.tensor(rng.uniform(0.5, 2.0, k // 128), dtype=torch.float16, device=device)
    partial = torch.empty((cap, splits, n), dtype=torch.float32, device=device)
    out_base = torch.empty((cap, n), dtype=torch.float32, device=device)
    out_cand = torch.empty((cap, n), dtype=torch.float32, device=device)
    d_live = torch.empty((1,), dtype=torch.int32, device=device)

    with exportable_compilation(), monkeypatch.context() as patch:
        patch.setattr(_sm120_decode, "supports_sm120_decode", lambda g: False)
        prog_base = compile_trellis_linear_aot(
            input_features=k, output_features=n, bits=5, codebook="mul1",
            sharded_side=side, rotation_count=1, max_rows=cap, input_dtype="bf16",
        )
    with exportable_compilation():
        prog_cand = compile_trellis_linear_aot(
            input_features=k, output_features=n, bits=5, codebook="mul1",
            sharded_side=side, rotation_count=1, max_rows=cap, input_dtype="bf16",
        )
        prog_live = compile_trellis_linear_aot(
            input_features=k, output_features=n, bits=5, codebook="mul1",
            sharded_side=side, rotation_count=1, max_rows=cap, input_dtype="bf16",
            live_rows=True,
        )

    limit = 188 * 4
    out_base.fill_(float("nan"))
    prog_base.launch(inputs, payload, scales, partial.flatten(), out_base.flatten(), scalars=(cap, 0, limit))
    torch.cuda.synchronize()
    assert torch.isfinite(out_base).all() and torch.count_nonzero(out_base) > 0

    with kernel_resolution_guard(f"{label} precompiled"):
        for r in (1, 7, 8, 9, 16, 17, 32, 33, 48, 49, 64):
            for lim in (1, 48, limit):
                partial.fill_(float("nan"))
                out_cand.fill_(float("nan"))
                prog_cand.launch(inputs, payload, scales, partial.flatten(), out_cand.flatten(), scalars=(r, 0, lim))
                torch.cuda.synchronize()
                assert torch.equal(out_cand[:r].view(torch.int32), out_base[:r].view(torch.int32)), (label, r, lim)
                assert torch.isnan(out_cand[r:]).all(), (label, r, lim)

        for bucket in (8, 16, 32, 48, 64):
            d_live.fill_(bucket)
            prog_live.launch(inputs, payload, scales, partial.flatten(), out_cand.flatten(), d_live, scalars=(bucket, 0, limit))
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                prog_live.launch(inputs, payload, scales, partial.flatten(), out_cand.flatten(), d_live, scalars=(bucket, 0, limit))
            for lv in (v for v in (0, 1, 7, 8, 9, 16, 17, 32, 33, 48, 49, bucket) if v <= bucket):
                partial.fill_(float("nan"))
                out_cand.fill_(float("nan"))
                d_live.fill_(lv)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.isnan(out_cand[lv:]).all(), (label, bucket, lv)
                if lv > 0:
                    assert torch.equal(out_cand[:lv].view(torch.int32), out_base[:lv].view(torch.int32)), (label, bucket, lv)
            del graph


def test_mul1_k5_sm120_decode_payload_above_2gib() -> None:
    """Int64 payload addressing check: last 128-col K5 unit sits strictly past 2^31 bytes."""
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("Sm120Decode fast path is SM120-only")

    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    k, n = 8192, 420096
    unit_bytes = k * 128 * 5 // 8
    total_bytes = k * n * 5 // 8
    assert total_bytes - unit_bytes > 2**31
    wide = compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=5, codebook="mul1", input_dtype="bf16",
        rotation_count=1, max_rows=1, live_rows=True,
    )
    tail = compile_trellis_linear_aot(
        input_features=k, output_features=128, bits=5, codebook="mul1", input_dtype="bf16",
        rotation_count=1, max_rows=1,
    )
    payload = torch.empty((total_bytes,), device=device, dtype=torch.uint8)
    payload[-unit_bytes:].random_(0, 256)
    x = torch.randn((1, k), device=device, dtype=torch.bfloat16)
    table = torch.tensor([x.data_ptr()], device=device, dtype=torch.int64)
    scales = torch.rand(k // 128, device=device, dtype=torch.float16) + 0.5
    partial = torch.empty(8 * n, device=device, dtype=torch.float32)
    out = torch.full((n,), float("nan"), device=device, dtype=torch.float32)
    ref = torch.empty(128, device=device, dtype=torch.float32)
    live = torch.ones(1, device=device, dtype=torch.int32)
    limit = torch.cuda.get_device_properties(device).multi_processor_count * 4
    with kernel_resolution_guard("MUL1 K5 signed int32 byte boundary"):
        wide.launch(table, payload, scales, partial, out, live, scalars=(1, 0, limit))
        tail.launch(table, payload[-unit_bytes:], scales, partial[:8 * 128], ref, scalars=(1, 0, 1))
        torch.cuda.synchronize()
        assert torch.isfinite(ref).all() and torch.count_nonzero(ref) > 0
        assert torch.equal(out[-128:].view(torch.int32), ref.view(torch.int32))
