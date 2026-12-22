"""SM12x GPU oracle, invariance, graph, big-offset, real-checkpoint, and bandwidth tests for ``nvfp4_w4a16_linear``.

Covers the 3-tile runtime dispatch (``16x8``, ``32x128``, ``64x128``):
- Exact-reference oracle vs strict IEEE FP32 (``allow_tf32=False``) and FP64
  dequantized matmul across all 7 Muse-Glimmer DFlash2 shapes (TP1 & TP2),
  ``M in (1, 4, 15, 16, 17, 24, 32, 33, 48, 64, 65, 96, 128, 129, 192, 256)``,
  both ``bf16`` and ``f32`` outputs, ``multiplier`` and ``reciprocal`` scale
  kinds, edge ``N`` / ``K`` shapes, odd ``out_stride``, and direct
  ``out_stride > n`` slice writes
- Forced-tile bitwise comparison (``32x128`` and ``64x128`` vs ``16x8`` via
  exact ``torch.equal``) across non-multiple-of-128 ``N`` (``1, 7, 13, 65, 129,
  135, 4097``) and ``out_stride`` guard columns (aligned and unaligned slice
  offsets)
- Context K/V suffix slicing (TP1 & TP2, ``M=1..64``): shifting BOTH packed
  weight by ``q_rows * (K/2)`` and scale by ``q_rows * (K/16)`` with scalar
  ``weight_scale_2`` unchanged matches independent ``k_proj``/``v_proj``
  projections bitwise
- Strict bitwise row-count invariance across all 3 dispatched tiles
  (``M = 1..512`` spanning ``16x8``, ``32x128``, ``64x128``) and ``rows == 0``
  no-op
- CUDA graph capture/replay with ``live_rows_ptr`` mutation (buckets
  ``16..256``), cross-bucket and eager bitwise identity, poison-tail
  preservation, frozen kernel resolution, and zero replay allocations
- Targeted ``compute-sanitizer`` (``memcheck`` / ``synccheck``) coverage for
  ``32x128``, ``64x128``, ``live_rows`` buckets (``128`` and ``256``), and
  ``reciprocal`` scale edge cases
- 64-bit addressing (``Int64``) big-offset test past the ``2^31``-byte boundary
  on all 3 tiles
- Real ``meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`` tensor parity test
  against strict IEEE FP32 oracle, ``b12x.gemm.blockscaled.w4a16``, and real
  TP1/TP2 ``M=1``/``M=16`` context K/V suffix slicing
- Warmed effective-bandwidth benchmark at ``M = 1..1024`` across all 7 shapes.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import pytest
import torch
from cutlass import BFloat16, Float32, Int32

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.integration.cuteafd import (
    compile_nvfp4_w4a16_linear_aot,
    dequantize_nvfp4_w4a16_reference,
)
from b12x.integration.cuteafd._common import compile_program
from b12x.integration.cuteafd.nvfp4_w4a16_linear import (
    _Nvfp4W4A16Tile16x8,
    _Nvfp4W4A16Tiled,
    nvfp4_w4a16_linear_operands,
    nvfp4_w4a16_linear_scalars,
)
from ._cuteafd import assert_bitwise, cosine


def _has_sm12x_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


pytestmark = pytest.mark.skipif(
    not _has_sm12x_gpu(),
    reason="requires an SM120 or SM121 CUDA GPU",
)

MUSE_GLIMMER_ASSISTANT_SNAPSHOT = Path(
    os.environ.get(
        "CUTEAFD_MUSE_GLIMMER_DFLASH_SNAPSHOT",
        "/mnt/sparknest/hf-home/hub/"
        "models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant/"
        "snapshots/29586efd3008f8df8f0c6fd573ec283e3cd85e43",
    )
)

# All 7 distinct Muse-Glimmer DFlash2 linear roles (TP1 and TP2):
#   1. fc       2. q_proj / qkv   3. k_proj / kv   4. v_proj
#   5. o_proj   6. gate_proj / gate_up   7. down_proj
MUSE_GLIMMER_SHAPES_TP1 = (
    ("tp1_fc", 33280, 6656),
    ("tp1_qkv", 6656, 6144),
    ("tp1_kv", 6656, 2048),
    ("tp1_o_proj", 4096, 6656),
    ("tp1_gate_up", 6656, 39936),
    ("tp1_down_proj", 19968, 6656),
    ("tp1_q_proj", 6656, 4096),
)

MUSE_GLIMMER_SHAPES_TP2 = (
    ("tp2_fc", 33280, 6656),
    ("tp2_qkv", 6656, 3072),
    ("tp2_kv", 6656, 1024),
    ("tp2_o_proj", 2048, 6656),
    ("tp2_gate_up", 6656, 19968),
    ("tp2_down_proj", 9984, 6656),  # non-512-multiple K (78 * 128)
    ("tp2_k_proj", 6656, 512),
)

ROW_COUNTS = (1, 4, 15, 16, 17, 24, 32, 33, 48, 64, 65, 96, 128, 129, 192, 256)


def _strict_fp32_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IEEE FP32 matmul with cuBLAS TF32 disabled (restoring prior flag)."""
    prior = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return a @ b
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prior


def _make_nvfp4_weights(
    n: int,
    k: int,
    *,
    seed: int = 1098,
    scale_2: float = 0.00021,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic finite ModelOpt W4A16_NVFP4 row-major weights on GPU."""
    gen = torch.Generator(device=device).manual_seed(seed)
    weight = torch.randint(0, 256, (n, k // 2), generator=gen, device=device, dtype=torch.uint8)
    # Positive finite E4M3FN encodings in [0x20, 0x67] (~0.0625 .. 112.0), matching ModelOpt scales.
    weight_scale = torch.randint(
        0x20, 0x68, (n, k // 16), generator=gen, device=device, dtype=torch.uint8
    )
    weight_scale_2 = torch.tensor([scale_2], device=device, dtype=torch.float32)
    return weight, weight_scale, weight_scale_2


def _reference_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    *,
    global_scale_kind: str = "multiplier",
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    w_deq = dequantize_nvfp4_w4a16_reference(
        weight,
        weight_scale,
        weight_scale_2,
        global_scale_kind=global_scale_kind,
        dtype=torch.float32,
    )
    y = _strict_fp32_matmul(x.float(), w_deq.T)
    return y.to(out_dtype)


def _assert_oracle_close(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    assert torch.isfinite(actual).all(), f"{label}: non-finite output"
    assert torch.count_nonzero(actual) > 0, f"{label}: all-zero output"
    cos = cosine(actual, expected)
    assert cos > 0.99999, f"{label}: cosine={cos:.8f}"
    if actual.dtype == torch.bfloat16:
        atol = 3e-2
        rtol = 1.6e-2
    else:
        atol = 5e-4
        rtol = 5e-4
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.fixture(scope="module")
def programs():
    return {
        "bf16": compile_nvfp4_w4a16_linear_aot(output="bf16", live_rows=False),
        "bf16_live": compile_nvfp4_w4a16_linear_aot(output="bf16", live_rows=True),
        "f32": compile_nvfp4_w4a16_linear_aot(output="f32", live_rows=False),
        "f32_live": compile_nvfp4_w4a16_linear_aot(output="f32", live_rows=True),
        "bf16_reciprocal": compile_nvfp4_w4a16_linear_aot(
            output="bf16", global_scale_kind="reciprocal", live_rows=False
        ),
    }


class _ForcedTileWrapper:
    """Thin launcher forcing a single tile kernel (16x8, 32x128, or 64x128) at any (M, K, N)."""

    def __init__(self, tile):
        self.tile = tile

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w: cute.Pointer,
        ws: cute.Pointer,
        s2: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_stride: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0) and k > Int32(0) and n > Int32(0):
            gm = ((rows - Int32(1)) // Int32(self.tile.cta_m)) + Int32(1)
            gn = ((n - Int32(1)) // Int32(self.tile.cta_n)) + Int32(1)
            self.tile._launch(x, w, ws, s2, out, rows, k, n, out_stride, gm, gn, stream)


@pytest.fixture(scope="module")
def forced_tile_programs():
    built = {}
    for output, cute_dt in (("bf16", BFloat16), ("f32", Float32)):
        tiles = (
            ("16x8", _Nvfp4W4A16Tile16x8(out_dtype=cute_dt, reciprocal=False)),
            (
                "32x128",
                _Nvfp4W4A16Tiled(
                    m_sub=2, n_sub=8, n_warps=2, out_dtype=cute_dt, reciprocal=False, min_blocks_per_mp=1
                ),
            ),
            (
                "64x128",
                _Nvfp4W4A16Tiled(
                    m_sub=4, n_sub=8, n_warps=2, out_dtype=cute_dt, reciprocal=False, min_blocks_per_mp=1
                ),
            ),
        )
        built[output] = {
            tile_name: compile_program(
                _ForcedTileWrapper(tile),
                name=f"nvfp4_w4a16_forced_{tile_name}_{output}",
                operands=nvfp4_w4a16_linear_operands(output=output, live_rows=False),
                scalars=nvfp4_w4a16_linear_scalars(),
                key=("nvfp4_w4a16_forced_tile_test", tile_name, output),
                geometry={"tile": tile_name, "output_dtype": output},
                scratch={},
            )
            for tile_name, tile in tiles
        }
    return built


@pytest.mark.parametrize("output", ["bf16", "f32"])
def test_forced_tiles_bitwise_parity_non128_n_and_out_stride_guards(
    programs, forced_tile_programs, output
):
    """Force 32x128 and 64x128 against 16x8 for exact bitwise parity across odd/non-128 N & out_stride guards."""
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    raw_dtype = torch.uint16 if output == "bf16" else torch.uint32
    tiles = forced_tile_programs[output]
    dispatched = programs[output]

    # 1. Forced 32x128 and 64x128 vs 16x8 exact torch.equal across non-multiple-of-128 N and short/long K.
    edge_shapes = (
        (128, 1, (1, 15, 16, 17, 32, 33, 64, 65, 129)),
        (128, 7, (1, 15, 16, 17, 32, 33, 64, 65, 129)),
        (256, 13, (1, 16, 17, 33, 64, 65, 129)),
        (384, 65, (1, 17, 33, 65, 129)),
        (512, 135, (1, 17, 33, 65, 129)),
        (640, 135, (1, 33, 65, 129, 385)),
        (6656, 4097, (1, 33, 65, 129)),
    )
    gen = torch.Generator(device="cuda").manual_seed(1113)
    for k, n, ms in edge_shapes:
        w, ws, s2 = _make_nvfp4_weights(n, k, seed=k * 7 + n)
        x_full = torch.randn((max(ms), k), generator=gen, device="cuda", dtype=torch.bfloat16)
        for m in ms:
            x = x_full[:m].contiguous()
            ref = torch.full((m, n), float("nan"), device="cuda", dtype=out_dtype)
            tiles["16x8"].launch(x, w, ws, s2, ref, scalars=(m, k, n, n))
            for tile_name, prog in (
                ("32x128", tiles["32x128"]),
                ("64x128", tiles["64x128"]),
                ("dispatched", dispatched),
            ):
                out = torch.full((m, n), float("nan"), device="cuda", dtype=out_dtype)
                prog.launch(x, w, ws, s2, out, scalars=(m, k, n, n))
                torch.cuda.synchronize()
                assert torch.equal(out.view(raw_dtype), ref.view(raw_dtype)), (
                    f"forced-tile bitwise mismatch {tile_name} vs 16x8 ({output}) K={k} N={n} M={m}"
                )

    # 2. out_stride guard columns on forced 32x128, forced 64x128, and dispatched 64x128
    #    with non-multiple-of-128 N and both aligned and odd (unaligned) slice offsets.
    sentinel = torch.tensor(float(-9.5), device="cuda", dtype=out_dtype)
    guard_cases = (
        # (M, K, N, out_stride, col_offset)
        (33, 640, 135, 151, 0),
        (33, 640, 135, 151, 3),
        (385, 640, 135, 151, 0),
        (385, 640, 135, 151, 3),
        (129, 6656, 4097, 4113, 0),
        (129, 6656, 4097, 4113, 3),
    )
    for m, k, n, out_stride, col_off in guard_cases:
        w, ws, s2 = _make_nvfp4_weights(n, k, seed=m * 13 + n + col_off)
        x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)
        ref = torch.full((m, n), float("nan"), device="cuda", dtype=out_dtype)
        tiles["16x8"].launch(x, w, ws, s2, ref, scalars=(m, k, n, n))
        torch.cuda.synchronize()

        for tile_name, prog in (
            ("32x128", tiles["32x128"]),
            ("64x128", tiles["64x128"]),
            ("dispatched", dispatched),
        ):
            buf = torch.full((m, out_stride), sentinel, device="cuda", dtype=out_dtype)
            prog.launch(
                x,
                w,
                ws,
                s2,
                buf.reshape(-1)[col_off:],
                scalars=(m, k, n, out_stride),
            )
            torch.cuda.synchronize()
            active = buf[:, col_off : col_off + n].contiguous()
            assert torch.equal(active.view(raw_dtype), ref.view(raw_dtype)), (
                f"out_stride active mismatch {tile_name} ({output}) M={m} K={k} N={n} stride={out_stride} off={col_off}"
            )
            if col_off > 0:
                left_exp = torch.full((m, col_off), sentinel, device="cuda", dtype=out_dtype)
                assert torch.equal(buf[:, :col_off].contiguous().view(raw_dtype), left_exp.view(raw_dtype)), (
                    f"out_stride left guard clobbered {tile_name} ({output}) M={m} N={n} off={col_off}"
                )
            right_cols = out_stride - col_off - n
            if right_cols > 0:
                right_exp = torch.full((m, right_cols), sentinel, device="cuda", dtype=out_dtype)
                assert torch.equal(
                    buf[:, col_off + n :].contiguous().view(raw_dtype), right_exp.view(raw_dtype)
                ), f"out_stride right guard clobbered {tile_name} ({output}) M={m} N={n} off={col_off}"


def test_sanitizer_tiled_edge_live_and_reciprocal(programs):
    """Exact compute-sanitizer (memcheck + synccheck) matrix across 32x128, 64x128, live, and reciprocal.

    Covers:
    - 32x128 at M=33, N=135, K=128 and K=640 (plus out_stride guard columns)
    - 64x128 at M=385, N=135, K=128 and K=640, and M=129, N=4097, K=6656 (plus out_stride guards)
    - Live program at capacity=128 and 256 with live_rows in (0, 1, 17, 65, capacity)
      spanning both 32x128 (N=135) and 64x128 (N=4097 at cap=128; N=16384 at cap=256)
    - Reciprocal scale at M=33 (32x128) and M=385 (64x128)
    """
    gen = torch.Generator(device="cuda").manual_seed(4148)
    sentinel = torch.tensor(float(-11.25), device="cuda", dtype=torch.bfloat16)

    # 1 & 2. Dispatched 32x128 and 64x128 cases with non-multiple-of-128 N and guard columns
    #        (including unaligned col_off=3 scalar-store path and f32 output).
    dispatched_cases = (
        ("32x128_k128", "bf16", 33, 128, 135, 149, 0),
        ("32x128_k640", "bf16", 33, 640, 135, 151, 3),
        ("32x128_k640_f32", "f32", 33, 640, 135, 151, 3),
        ("64x128_k128", "bf16", 385, 128, 135, 149, 0),
        ("64x128_k640", "bf16", 385, 640, 135, 151, 3),
        ("64x128_k640_f32", "f32", 385, 640, 135, 151, 3),
        ("64x128_n4097_k6656", "bf16", 129, 6656, 4097, 4111, 0),
    )
    for label, out_name, m, k, n, out_stride, col_off in dispatched_cases:
        out_dt = torch.bfloat16 if out_name == "bf16" else torch.float32
        sent = torch.tensor(float(-11.25), device="cuda", dtype=out_dt)
        w, ws, s2 = _make_nvfp4_weights(n, k, seed=m * 17 + k + n + col_off)
        x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)
        buf = torch.full((m, out_stride), sent, device="cuda", dtype=out_dt)
        programs[out_name].launch(
            x, w, ws, s2, buf.reshape(-1)[col_off:], scalars=(m, k, n, out_stride)
        )
        torch.cuda.synchronize()
        expected = _reference_matmul(x, w, ws, s2, out_dtype=out_dt)
        _assert_oracle_close(buf[:, col_off : col_off + n].contiguous(), expected, f"sanitizer_{label}")
        if col_off > 0:
            left_exp = torch.full((m, col_off), sent, device="cuda", dtype=out_dt)
            assert_bitwise(buf[:, :col_off], left_exp, f"sanitizer_{label}_left_guard")
        right_exp = torch.full((m, out_stride - col_off - n), sent, device="cuda", dtype=out_dt)
        assert_bitwise(buf[:, col_off + n :], right_exp, f"sanitizer_{label}_right_guard")

    # 3. Live program at capacity=128 and 256 with live_rows in (0, 1, 17, 65, cap)
    #    covering BOTH 32x128 (N=135) and 64x128 (N=4097@cap=128, N=16384@cap=256).
    live_cases = (
        ("cap128_32x128", 128, 640, 135),
        ("cap128_64x128", 128, 256, 4097),
        ("cap256_32x128", 256, 640, 135),
        ("cap256_64x128", 256, 256, 16384),
    )
    for label, cap, k, n in live_cases:
        w, ws, s2 = _make_nvfp4_weights(n, k, seed=cap * 23 + n)
        x_buf = torch.randn((cap, k), generator=gen, device="cuda", dtype=torch.bfloat16)
        out_buf = torch.empty((cap, n), device="cuda", dtype=torch.bfloat16)
        live_hdr = torch.empty((1,), device="cuda", dtype=torch.int32)
        for lv in (0, 1, 17, 65, cap):
            out_buf.fill_(sentinel)
            live_hdr.fill_(lv)
            programs["bf16_live"].launch(
                x_buf, w, ws, s2, out_buf, live_hdr, scalars=(cap, k, n, n)
            )
            torch.cuda.synchronize()
            if lv > 0:
                eager = torch.full((lv, n), float("nan"), device="cuda", dtype=torch.bfloat16)
                programs["bf16"].launch(
                    x_buf[:lv].contiguous(), w, ws, s2, eager, scalars=(lv, k, n, n)
                )
                torch.cuda.synchronize()
                assert_bitwise(out_buf[:lv], eager, f"sanitizer_live_{label}_lv{lv}")
            if lv < cap:
                tail = torch.full((cap - lv, n), sentinel, device="cuda", dtype=torch.bfloat16)
                assert_bitwise(out_buf[lv:], tail, f"sanitizer_live_{label}_lv{lv}_tail")

    # 4. Reciprocal scale at M=33 (32x128) and M=385 (64x128).
    for m in (33, 385):
        for k in (128, 640):
            n = 135
            w, ws, s2_mul = _make_nvfp4_weights(n, k, seed=m * 29 + k, scale_2=1.0 / 4096.0)
            s2_rec = torch.tensor([4096.0], device="cuda", dtype=torch.float32)
            x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)
            out_mul = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
            out_rec = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
            programs["bf16"].launch(x, w, ws, s2_mul, out_mul, scalars=(m, k, n, n))
            programs["bf16_reciprocal"].launch(x, w, ws, s2_rec, out_rec, scalars=(m, k, n, n))
            torch.cuda.synchronize()
            assert_bitwise(out_rec, out_mul, f"sanitizer_reciprocal_M{m}_K{k}")


@pytest.mark.parametrize("shape_spec", [*MUSE_GLIMMER_SHAPES_TP1, *MUSE_GLIMMER_SHAPES_TP2])
@pytest.mark.parametrize("output", ["bf16", "f32"])
def test_muse_glimmer_all_shapes_and_row_counts_oracle(programs, shape_spec, output):
    """Exact-reference oracle across all 7 Muse-Glimmer TP1 & TP2 shapes and M=1..128."""
    label, k, n = shape_spec
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    prog = programs[output]

    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=hash(label) & 0xFFFF)
    gen = torch.Generator(device="cuda").manual_seed(42)
    x_full = torch.randn((max(ROW_COUNTS), k), generator=gen, device="cuda", dtype=torch.bfloat16)

    # Dequantize once in chunks if very large to keep GPU memory tidy while checking all M.
    w_deq = dequantize_nvfp4_w4a16_reference(
        weight, weight_scale, weight_scale_2, dtype=torch.float32
    )
    expected_full = _strict_fp32_matmul(x_full.float(), w_deq.T).to(out_dtype)
    del w_deq

    # Cross-check row 0 against true FP64 oracle for large K shapes as well.
    if label in ("tp1_fc", "tp2_down_proj"):
        w_deq_f64 = dequantize_nvfp4_w4a16_reference(
            weight[:256], weight_scale[:256], weight_scale_2, dtype=torch.float64
        )
        expected_f64_row0 = (x_full[:1].double() @ w_deq_f64.T).to(out_dtype)
        del w_deq_f64
    else:
        expected_f64_row0 = None

    with kernel_resolution_guard(f"nvfp4_w4a16_oracle_{label}_{output}"):
        for m in ROW_COUNTS:
            out = torch.full((m, n), float("nan"), device="cuda", dtype=out_dtype)
            prog.launch(
                x_full[:m].contiguous(),
                weight,
                weight_scale,
                weight_scale_2,
                out,
                scalars=(m, k, n, n),
            )
            torch.cuda.synchronize()
            _assert_oracle_close(out, expected_full[:m], f"{label} {output} M={m}")
            if expected_f64_row0 is not None and m in (1, 17, 33):
                _assert_oracle_close(
                    out[:1, :256], expected_f64_row0, f"{label} {output} M={m} vs FP64"
                )


@pytest.mark.parametrize("k", [128, 256, 384, 512, 640])
@pytest.mark.parametrize("n", [1, 7, 8, 13, 16, 135, 136])
@pytest.mark.parametrize("output", ["bf16", "f32"])
def test_edge_shapes_odd_n_and_short_k(programs, k, n, output):
    """Cover non-16-aligned/odd N and short K (< 4*128 where some warps have 0 K-blocks)."""
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    prog = programs[output]
    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=k * 31 + n)
    gen = torch.Generator(device="cuda").manual_seed(k * 17 + n)
    for m in (1, 16, 17, 32, 33, 64, 129, 256):
        x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)
        out = torch.full((m, n), float("nan"), device="cuda", dtype=out_dtype)
        prog.launch(x, weight, weight_scale, weight_scale_2, out, scalars=(m, k, n, n))
        torch.cuda.synchronize()
        expected = _reference_matmul(x, weight, weight_scale, weight_scale_2, out_dtype=out_dtype)
        _assert_oracle_close(out, expected, f"edge K={k} N={n} M={m} {output}")


def test_reciprocal_scale_convention(programs):
    k, n, m = 2048, 1024, 32
    # Exact power-of-two scale (2^-12 vs 2^12) so multiplier and reciprocal match bitwise.
    weight, weight_scale, s2_mul = _make_nvfp4_weights(n, k, seed=777, scale_2=1.0 / 4096.0)
    s2_rec = torch.tensor([4096.0], device="cuda", dtype=torch.float32)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    out_mul = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    out_rec = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    programs["bf16"].launch(x, weight, weight_scale, s2_mul, out_mul, scalars=(m, k, n, n))
    programs["bf16_reciprocal"].launch(x, weight, weight_scale, s2_rec, out_rec, scalars=(m, k, n, n))
    torch.cuda.synchronize()
    expected = _reference_matmul(
        x, weight, weight_scale, s2_rec, global_scale_kind="reciprocal", out_dtype=torch.bfloat16
    )
    _assert_oracle_close(out_rec, expected, "reciprocal")
    assert_bitwise(out_rec, out_mul, "reciprocal vs multiplier exact power-of-2 scale 2^-12")

    # Regression (#4086): subnormal reciprocal scale 2^-128 must not overflow 1/s2 into inf/NaN.
    s2_sub = torch.tensor([2.0**-128], device="cuda", dtype=torch.float32)
    x_zero = torch.zeros((16, k), device="cuda", dtype=torch.bfloat16)
    out_zero = torch.full((16, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    programs["bf16_reciprocal"].launch(
        x_zero, weight, weight_scale, s2_sub, out_zero, scalars=(16, k, n, n)
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_zero).all(), "subnormal reciprocal scale produced non-finite output on zero input"
    assert torch.equal(out_zero, torch.zeros_like(out_zero)), "0 / 2^-128 must be exact 0"

    # Also test a finite nonzero ratio with subnormal scale: (weight=1.0, scale=2^-6, x=2^-122) => acc=2^-128, acc/s2=1.0.
    w_one = torch.full((16, 128 // 2), 0x02, device="cuda", dtype=torch.uint8)  # lo=2 (+1.0), hi=0 (0.0)
    ws_tiny = torch.full((16, 128 // 16), 0x08, device="cuda", dtype=torch.uint8)  # E4M3FN 2^-6
    x_tiny = torch.zeros((16, 128), device="cuda", dtype=torch.bfloat16)
    x_tiny[:, 0] = torch.tensor(2.0**-122, dtype=torch.bfloat16)
    out_tiny = torch.full((16, 16), float("nan"), device="cuda", dtype=torch.bfloat16)
    programs["bf16_reciprocal"].launch(
        x_tiny, w_one, ws_tiny, s2_sub, out_tiny, scalars=(16, 128, 16, 16)
    )
    torch.cuda.synchronize()
    assert torch.equal(out_tiny, torch.ones_like(out_tiny)), f"expected exact 1.0, got {out_tiny[0, :4]}"


@pytest.mark.parametrize("output", ["bf16", "f32"])
def test_out_stride_direct_qkv_slice_writes(programs, output):
    """Write separate Q, K, V projections directly into one [M, N_q+N_k+N_v] buffer via out_stride."""
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    prog = programs[output]
    k = 6656
    widths = (2048, 512, 512)
    total_n = sum(widths)
    m = 32

    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    parts = [
        _make_nvfp4_weights(w, k, seed=100 + idx, scale_2=0.00017 + 1e-5 * idx)
        for idx, w in enumerate(widths)
    ]

    # Pre-fill with NaN sentinel to verify every column is written cleanly with no clobber.
    fused_out = torch.full((m, total_n), float("nan"), device="cuda", dtype=out_dtype)
    expected_parts = []
    col_offset = 0
    for (w_t, s_t, s2_t), width in zip(parts, widths):
        # Pass base pointer at element offset col_offset with row pitch total_n
        # (16B aligned since widths are multiples of 512).
        dst_ptr_tensor = fused_out.reshape(-1)[col_offset:]
        prog.launch(x, w_t, s_t, s2_t, dst_ptr_tensor, scalars=(m, k, width, total_n))
        expected_parts.append(_reference_matmul(x, w_t, s_t, s2_t, out_dtype=out_dtype))
        col_offset += width
    torch.cuda.synchronize()

    expected = torch.cat(expected_parts, dim=1)
    _assert_oracle_close(fused_out, expected, f"out_stride_qkv_{output}")

    # Also verify odd out_stride AND natural element-aligned slice base (column 3, non-16B aligned)
    # pass AotProgram.run and take the scalar store path cleanly without clobbering guards.
    odd_k, odd_n, odd_stride = 256, 127, 141
    for odd_col in (3, 8 if out_dtype == torch.bfloat16 else 4):
        w_odd, ws_odd, s2_odd = _make_nvfp4_weights(odd_n, odd_k, seed=555 + odd_col)
        x_odd = torch.randn((33, odd_k), device="cuda", dtype=torch.bfloat16)
        odd_buf = torch.full((33, odd_stride), float(-9.5), device="cuda", dtype=out_dtype)
        prog.launch(
            x_odd,
            w_odd,
            ws_odd,
            s2_odd,
            odd_buf.reshape(-1)[odd_col:],
            scalars=(33, odd_k, odd_n, odd_stride),
        )
        torch.cuda.synchronize()
        expected_odd = _reference_matmul(x_odd, w_odd, ws_odd, s2_odd, out_dtype=out_dtype)
        _assert_oracle_close(
            odd_buf[:, odd_col : odd_col + odd_n], expected_odd, f"odd_stride_slice_{output}_c{odd_col}"
        )
        assert_bitwise(
            odd_buf[:, :odd_col],
            torch.full((33, odd_col), float(-9.5), device="cuda", dtype=out_dtype),
            f"odd_stride_left_guard_{output}_c{odd_col}",
        )
        assert_bitwise(
            odd_buf[:, odd_col + odd_n :],
            torch.full((33, odd_stride - odd_col - odd_n), float(-9.5), device="cuda", dtype=out_dtype),
            f"odd_stride_right_guard_{output}_c{odd_col}",
        )


@pytest.mark.parametrize("tp_mode,q_rows,k_rows,v_rows", [("tp1", 4096, 1024, 1024), ("tp2", 2048, 512, 512)])
@pytest.mark.parametrize("output", ["bf16", "f32"])
def test_context_kv_suffix_slicing_matches_independent_kv_projections(
    programs, tp_mode, q_rows, k_rows, v_rows, output
):
    """Context K/V suffix slicing shifts BOTH packed weight (q_rows * K/2) and scale (q_rows * K/16)
    with unchanged weight_scale_2, matching independent K,V projections and full QKV bitwise.
    """
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    prog = programs[output]
    k = 6656
    kv_rows = k_rows + v_rows
    total_rows = q_rows + kv_rows
    shared_s2 = 0.00023

    w_q, s_q, s2 = _make_nvfp4_weights(q_rows, k, seed=7101, scale_2=shared_s2)
    w_k, s_k, _ = _make_nvfp4_weights(k_rows, k, seed=7102, scale_2=shared_s2)
    w_v, s_v, _ = _make_nvfp4_weights(v_rows, k, seed=7103, scale_2=shared_s2)

    qkv_w = torch.cat((w_q, w_k, w_v), dim=0).contiguous()
    qkv_s = torch.cat((s_q, s_k, s_v), dim=0).contiguous()

    # Exact byte-offset suffix pointers: weight + q_rows * (K/2), scale + q_rows * (K/16), s2 unchanged.
    kv_w_ptr = qkv_w.reshape(-1)[q_rows * (k // 2) :]
    kv_s_ptr = qkv_s.reshape(-1)[q_rows * (k // 16) :]

    gen = torch.Generator(device="cuda").manual_seed(7199)
    for m in (1, 15, 16, 17, 32, 33, 64):
        x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)

        out_sliced = torch.full((m, kv_rows), float("nan"), device="cuda", dtype=out_dtype)
        prog.launch(x, kv_w_ptr, kv_s_ptr, s2, out_sliced, scalars=(m, k, kv_rows, kv_rows))

        out_k = torch.full((m, k_rows), float("nan"), device="cuda", dtype=out_dtype)
        out_v = torch.full((m, v_rows), float("nan"), device="cuda", dtype=out_dtype)
        prog.launch(x, w_k, s_k, s2, out_k, scalars=(m, k, k_rows, k_rows))
        prog.launch(x, w_v, s_v, s2, out_v, scalars=(m, k, v_rows, v_rows))

        out_full = torch.full((m, total_rows), float("nan"), device="cuda", dtype=out_dtype)
        prog.launch(x, qkv_w, qkv_s, s2, out_full, scalars=(m, k, total_rows, total_rows))
        torch.cuda.synchronize()

        out_indep = torch.cat((out_k, out_v), dim=1)
        assert_bitwise(out_sliced, out_indep, f"kv_slice vs indep K,V {tp_mode} {output} M={m}")
        assert_bitwise(out_sliced, out_full[:, q_rows:], f"kv_slice vs full qkv {tp_mode} {output} M={m}")
        if m in (1, 33):
            expected = _reference_matmul(
                x,
                qkv_w[q_rows:],
                qkv_s[q_rows:],
                s2,
                out_dtype=out_dtype,
            )
            _assert_oracle_close(out_sliced, expected, f"kv_slice oracle {tp_mode} {output} M={m}")


@pytest.mark.parametrize("output", ["bf16", "f32"])
@pytest.mark.parametrize("k,n", [(6656, 6144), (6656, 8704), (6656, 19968), (9984, 6656), (6656, 1024)])
def test_strict_bitwise_row_count_invariance_and_zero_rows_noop(programs, output, k, n):
    """Bit-identical outputs per row across M=1..512 spanning 16x8, 32x128, and 64x128 tiles."""
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    prog = programs[output]
    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=2026)

    sweep = (1, 4, 15, 16, 17, 24, 32, 33, 48, 64, 65, 96, 128, 129, 192, 256, 512)
    gen = torch.Generator(device="cuda").manual_seed(99)
    x_full = torch.randn((max(sweep), k), generator=gen, device="cuda", dtype=torch.bfloat16)

    # Zero-row no-op must leave poisoned output untouched.
    poison = torch.full((4, n), 123.5, device="cuda", dtype=out_dtype)
    poison_saved = poison.clone()
    prog.launch(x_full[:1], weight, weight_scale, weight_scale_2, poison, scalars=(0, k, n, n))
    torch.cuda.synchronize()
    assert_bitwise(poison, poison_saved, f"rows=0 noop {output}")

    outputs = {}
    with kernel_resolution_guard(f"nvfp4_invariance_{output}_{k}_{n}"):
        for m in sweep:
            out = torch.full((m, n), float("nan"), device="cuda", dtype=out_dtype)
            prog.launch(
                x_full[:m].contiguous(),
                weight,
                weight_scale,
                weight_scale_2,
                out,
                scalars=(m, k, n, n),
            )
            torch.cuda.synchronize()
            outputs[m] = out

    ref_full = outputs[max(sweep)]
    for m in sweep:
        assert_bitwise(outputs[m], ref_full[:m], f"invariance {output} K={k} N={n} M={m} vs M=512")


@pytest.mark.parametrize("output", ["bf16", "f32"])
@pytest.mark.parametrize("bucket_rows", [16, 32, 64, 128, 256])
def test_cuda_graph_live_rows_replay_poison_tail_and_zero_alloc(
    programs, output, bucket_rows, monkeypatch
):
    """Bucketed CUDA graph capture/replay with live_rows mutation, poison tail, and bitwise parity."""
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    base_prog = programs[output]
    live_prog = programs[f"{output}_live"]
    k, n = 6656, 6144
    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=31415)

    gen = torch.Generator(device="cuda").manual_seed(2718)
    x_buf = torch.randn((bucket_rows, k), generator=gen, device="cuda", dtype=torch.bfloat16)
    out_buf = torch.empty((bucket_rows, n), device="cuda", dtype=out_dtype)
    live_hdr = torch.tensor([bucket_rows], device="cuda", dtype=torch.int32)

    # Pre-warm before capture.
    live_prog.launch(
        x_buf, weight, weight_scale, weight_scale_2, out_buf, live_hdr,
        scalars=(bucket_rows, k, n, n),
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard(f"nvfp4_graph_capture_{output}_b{bucket_rows}"):
        with torch.cuda.graph(graph):
            live_prog.launch(
                x_buf, weight, weight_scale, weight_scale_2, out_buf, live_hdr,
                scalars=(bucket_rows, k, n, n),
            )

    poison_val = torch.tensor(float(-7.25), device="cuda", dtype=out_dtype)
    live_seq = [0, 1, 4, 15, 16, 17, 32, 33, 48, 64, 65, 96, 128, 129, 192, 256, bucket_rows, bucket_rows + 17]
    # Keep unique values <= bucket_rows plus one overflow clamp check.
    seen = set()
    test_lives = []
    for lv in live_seq:
        if lv <= bucket_rows or lv == bucket_rows + 17:
            if lv not in seen:
                seen.add(lv)
                test_lives.append(lv)

    for lv in test_lives:
        x_buf.normal_()
        out_buf.fill_(poison_val)
        live_hdr.fill_(lv)
        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", lambda *a, **kw: pytest.fail("unexpected allocation in replay"))
            with kernel_resolution_guard(f"nvfp4_graph_replay_{output}_b{bucket_rows}_l{lv}"):
                graph.replay()
        torch.cuda.synchronize()

        eff = min(max(lv, 0), bucket_rows)
        if eff > 0:
            eager = torch.full((eff, n), float("nan"), device="cuda", dtype=out_dtype)
            base_prog.launch(
                x_buf[:eff].contiguous(),
                weight,
                weight_scale,
                weight_scale_2,
                eager,
                scalars=(eff, k, n, n),
            )
            torch.cuda.synchronize()
            assert_bitwise(out_buf[:eff], eager, f"graph live={lv} bucket={bucket_rows} {output}")
        if eff < bucket_rows:
            expected_tail = torch.full((bucket_rows - eff, n), poison_val, device="cuda", dtype=out_dtype)
            assert_bitwise(
                out_buf[eff:], expected_tail, f"poison tail live={lv} bucket={bucket_rows} {output}"
            )
    graph.reset()


@pytest.mark.parametrize("output", ["bf16", "f32"])
def test_cuda_graph_cross_bucket_and_eager_bitwise_identity(programs, output):
    """Same live_rows across bucket=16/32/64/128/256 graphs (spanning 16x8, 32x128, 64x128) and eager are bit-identical."""
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    base_prog = programs[output]
    live_prog = programs[f"{output}_live"]
    k, n = 6656, 6144
    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=9001)

    buckets = (16, 32, 64, 128, 256)
    gen = torch.Generator(device="cuda").manual_seed(9002)
    x_master = torch.randn((max(buckets), k), generator=gen, device="cuda", dtype=torch.bfloat16)

    graphs = {}
    buffers = {}
    for b in buckets:
        xb = x_master[:b].clone()
        ob = torch.empty((b, n), device="cuda", dtype=out_dtype)
        hdr = torch.tensor([b], device="cuda", dtype=torch.int32)
        live_prog.launch(xb, weight, weight_scale, weight_scale_2, ob, hdr, scalars=(b, k, n, n))
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            live_prog.launch(xb, weight, weight_scale, weight_scale_2, ob, hdr, scalars=(b, k, n, n))
        graphs[b] = g
        buffers[b] = (xb, ob, hdr)

    poison_val = torch.tensor(float(-3.5), device="cuda", dtype=out_dtype)
    try:
        for live in (1, 15, 16, 17, 32, 33, 64, 128, 129, 256):
            eager = torch.full((live, n), float("nan"), device="cuda", dtype=out_dtype)
            base_prog.launch(
                x_master[:live].contiguous(),
                weight,
                weight_scale,
                weight_scale_2,
                eager,
                scalars=(live, k, n, n),
            )
            torch.cuda.synchronize()
            for b in buckets:
                if live > b:
                    continue
                _, ob, hdr = buffers[b]
                ob.fill_(poison_val)
                hdr.fill_(live)
                graphs[b].replay()
                torch.cuda.synchronize()
                assert_bitwise(ob[:live], eager, f"cross-bucket b={b} live={live} vs eager {output}")
                if live < b:
                    tail = torch.full((b - live, n), poison_val, device="cuda", dtype=out_dtype)
                    assert_bitwise(ob[live:], tail, f"cross-bucket poison tail b={b} live={live} {output}")
    finally:
        for g in graphs.values():
            g.reset()


def test_int64_big_offset_addressing_past_2gb(programs):
    """Verify Int64 row/output byte addressing does not overflow past 2^31 bytes on all 3 tiles."""
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < (4 << 30):
        pytest.skip(f"need >= 4 GiB free VRAM for 2 GiB big-offset test, got {free_bytes / (1<<30):.2f} GiB")

    # Reuse one ~2.25 GiB flat BF16 buffer across all three dispatched tiles:
    #   - rows=16  (16x8):   stride=72_000_000 -> row 15 starts at 2.16 GB (> 2^31)
    #   - rows=136 (32x128): stride=8_388_608  -> row 135 starts at 2.26 GB (> 2^31)
    #   - rows=400 (64x128): stride=2_850_000  -> row 399 starts at 2.27 GB (> 2^31)
    k, n = 256, 128
    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=6464)
    flat_elems = 1_160_000_000  # 2.32 GB in BF16
    big_flat = torch.empty((flat_elems,), device="cuda", dtype=torch.bfloat16)

    for label, rows, out_stride in (
        ("tile16x8", 16, 72_000_000),
        ("tile32x128", 136, 8 * 1024 * 1024),
        ("tile64x128", 400, 2_850_000),
    ):
        assert (rows - 1) * out_stride * 2 > (1 << 31)
        assert rows * out_stride <= flat_elems
        x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)
        big_out = big_flat[: rows * out_stride].view(rows, out_stride)
        big_out[rows - 16 :, :n] = float("nan")
        programs["bf16"].launch(
            x, weight, weight_scale, weight_scale_2, big_out, scalars=(rows, k, n, out_stride)
        )
        torch.cuda.synchronize()
        expected = _reference_matmul(x, weight, weight_scale, weight_scale_2, out_dtype=torch.bfloat16)
        _assert_oracle_close(big_out[:, :n].contiguous(), expected, f"int64_big_offset_{label}_gt_2gb")


@pytest.mark.skipif(
    not (MUSE_GLIMMER_ASSISTANT_SNAPSHOT / "model.safetensors").is_file(),
    reason="local Muse-Glimmer-1.5-30B-NVFP4-assistant snapshot not mounted",
)
def test_real_muse_glimmer_assistant_checkpoint_gpu_parity(programs):
    """Run real tensors from Muse-Glimmer-1.5-30B-NVFP4-assistant on GPU vs FP32 oracle & blockscaled.w4a16."""
    from b12x._lib.intrinsics import swizzle_block_scale
    from b12x.gemm import blockscaled
    from b12x.preparation import PreparedCall, prepare_default

    st_path = MUSE_GLIMMER_ASSISTANT_SNAPSHOT / "model.safetensors"
    with st_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        data_start = 8 + hlen
        header.pop("__metadata__", None)

        def load_tensor(name: str) -> torch.Tensor:
            info = header[name]
            s, e = info["data_offsets"]
            f.seek(data_start + s)
            buf = bytearray(f.read(e - s))
            dt = {"U8": torch.uint8, "F8_E4M3": torch.uint8, "F32": torch.float32}[info["dtype"]]
            t = torch.frombuffer(buf, dtype=dt)
            if info["shape"]:
                t = t.reshape(info["shape"])
            else:
                t = t.reshape(1)
            return t.to(device="cuda", copy=True)

        stems = (
            "fc",
            "layers.0.self_attn.q_proj",
            "layers.0.self_attn.k_proj",
            "layers.0.self_attn.v_proj",
            "layers.0.self_attn.o_proj",
            "layers.0.mlp.gate_proj",
            "layers.0.mlp.up_proj",
            "layers.0.mlp.down_proj",
        )
        gen = torch.Generator(device="cuda").manual_seed(1098)
        for stem in stems:
            w = load_tensor(f"{stem}.weight")
            ws = load_tensor(f"{stem}.weight_scale")
            s2 = load_tensor(f"{stem}.weight_scale_2")
            n, k_half = map(int, w.shape)
            k = k_half * 2

            for m in (1, 16, 32, 64):
                x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)
                out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                programs["bf16"].launch(x, w, ws, s2, out, scalars=(m, k, n, n))
                torch.cuda.synchronize()
                expected = _reference_matmul(x, w, ws, s2, out_dtype=torch.bfloat16)
                _assert_oracle_close(out, expected, f"real:{stem} M={m}")

            # Also cross-check against b12x.gemm.blockscaled.w4a16 on layers.0.self_attn.o_proj.
            if stem == "layers.0.self_attn.o_proj":
                x16 = torch.randn((16, k), generator=gen, device="cuda", dtype=torch.bfloat16)
                out_aot = torch.empty((16, n), device="cuda", dtype=torch.bfloat16)
                programs["bf16"].launch(x16, w, ws, s2, out_aot, scalars=(16, k, n, n))
                swizzled = swizzle_block_scale(ws.view(torch.float8_e4m3fn)).contiguous()
                packed = blockscaled.pack_weight(
                    w, swizzled, recipe="nvfp4", global_scale=s2, global_scale_kind="multiplier"
                )
                plan = blockscaled.plan(
                    blockscaled.query_from_call(x16, packed, activation_mode="a16")
                )
                prepare_default(plan.request(name="w4a16-crosscheck", prepare_call=lambda s: PreparedCall(run=lambda: None)))
                out_b12x = blockscaled.w4a16(
                    x16, w, swizzled, s2, global_scale_kind="multiplier", plan=plan
                )
                torch.cuda.synchronize()
                _assert_oracle_close(out_aot, out_b12x, f"real:{stem} vs blockscaled.w4a16")

        # Real-checkpoint TP1 & TP2 M=1/M=16 context K/V suffix slicing parity
        # (lossless target verify can mask bad draft context K/V, so verify explicitly).
        q_w = load_tensor("layers.0.self_attn.q_proj.weight")
        k_w = load_tensor("layers.0.self_attn.k_proj.weight")
        v_w = load_tensor("layers.0.self_attn.v_proj.weight")
        q_s = load_tensor("layers.0.self_attn.q_proj.weight_scale")
        k_s = load_tensor("layers.0.self_attn.k_proj.weight_scale")
        v_s = load_tensor("layers.0.self_attn.v_proj.weight_scale")
        s2_qkv = load_tensor("layers.0.self_attn.q_proj.weight_scale_2")
        k_width = int(q_w.shape[1]) * 2
        for ranks in (1, 2):
            for rank in range(ranks):
                qr = int(q_w.shape[0]) // ranks
                kr = int(k_w.shape[0]) // ranks
                vr = int(v_w.shape[0]) // ranks
                wq_r = q_w[rank * qr : (rank + 1) * qr].contiguous()
                wk_r = k_w[rank * kr : (rank + 1) * kr].contiguous()
                wv_r = v_w[rank * vr : (rank + 1) * vr].contiguous()
                sq_r = q_s[rank * qr : (rank + 1) * qr].contiguous()
                sk_r = k_s[rank * kr : (rank + 1) * kr].contiguous()
                sv_r = v_s[rank * vr : (rank + 1) * vr].contiguous()

                qkv_w = torch.cat((wq_r, wk_r, wv_r), dim=0).contiguous()
                qkv_s = torch.cat((sq_r, sk_r, sv_r), dim=0).contiguous()
                kv_w_ptr = qkv_w.reshape(-1)[qr * (k_width // 2) :]
                kv_s_ptr = qkv_s.reshape(-1)[qr * (k_width // 16) :]
                for m in (1, 16):
                    x = torch.randn((m, k_width), generator=gen, device="cuda", dtype=torch.bfloat16)
                    out_sliced = torch.full((m, kr + vr), float("nan"), device="cuda", dtype=torch.bfloat16)
                    out_k = torch.full((m, kr), float("nan"), device="cuda", dtype=torch.bfloat16)
                    out_v = torch.full((m, vr), float("nan"), device="cuda", dtype=torch.bfloat16)
                    programs["bf16"].launch(
                        x, kv_w_ptr, kv_s_ptr, s2_qkv, out_sliced, scalars=(m, k_width, kr + vr, kr + vr)
                    )
                    programs["bf16"].launch(
                        x, wk_r, sk_r, s2_qkv, out_k, scalars=(m, k_width, kr, kr)
                    )
                    programs["bf16"].launch(
                        x, wv_r, sv_r, s2_qkv, out_v, scalars=(m, k_width, vr, vr)
                    )
                    torch.cuda.synchronize()
                    assert_bitwise(
                        out_sliced,
                        torch.cat((out_k, out_v), dim=1),
                        f"real:layers.0 kv_slice vs indep TP{ranks} rank={rank} M={m}",
                    )


@pytest.mark.skipif(
    os.environ.get("B12X_RUN_NVFP4_BENCH", "0") != "1",
    reason="set B12X_RUN_NVFP4_BENCH=1 to run the warmed bandwidth benchmark",
)
def test_warmed_bandwidth_benchmark_muse_glimmer_shapes(programs):
    """Measure warmed latency, effective bandwidth, and TFLOP/s across M=1..1024."""
    prog = programs["bf16"]
    warmup, iters = 10, 30
    for label, k, n in MUSE_GLIMMER_SHAPES_TP1:
        w, ws, s2 = _make_nvfp4_weights(n, k, seed=4096)
        weight_bytes = n * (k // 2) + n * (k // 16) + 4
        for m in (1, 16, 32, 64, 128, 256, 512, 1024):
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
            for _ in range(warmup):
                prog.launch(x, w, ws, s2, out, scalars=(m, k, n, n))
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                prog.launch(x, w, ws, s2, out, scalars=(m, k, n, n))
            end.record()
            torch.cuda.synchronize()
            ms = start.elapsed_time(end) / iters
            total_bytes = weight_bytes + (m * k + m * n) * 2
            gbps = (total_bytes / 1e9) / (ms / 1e3)
            tflops = (2.0 * m * k * n) / (ms * 1e9)
            print(
                f"BENCH {label:16s} K={k:5d} N={n:5d} M={m:4d}: "
                f"{ms * 1000:7.1f} us  eff_bw={gbps:7.1f} GB/s  {tflops:6.1f} TFLOP/s  w_MB={weight_bytes / 1e6:5.1f}"
            )
