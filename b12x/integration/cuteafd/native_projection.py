"""Shared native projection programs: block-128 FP8 and ordered-K16 BF16.

``compile_native_fp8_projection_aot`` is the ``native_attention_projection``
ABI: BF16 ``x [rows,K]``, row-major E4M3 ``weight [N,K]``, F32 block-128
``scales [ceil(N/128),K/128]``, ``out [rows,N]`` BF16 or F32 and a ``scratch``
operand. ``Fp8Projection`` with 64 decode rows: the canonical GEMV through 64
rows and the W8A16 TMA GEMM above, never W8A8.

``compile_bf16_projection_aot`` is the ``draft_bf16_projection`` ABI: BF16
``x [rows,K]``, BF16 ``w [N,K]``, ``out [rows,N]`` BF16 or F32 over
``TmaBf16Projection``'s measured row tiles, each a retile of one ordered K16
accumulation.

``live_rows=True`` appends ``live_rows_ptr`` (``b12x._lib.live_rows``): the
bucket ``rows`` scalar fixes the tiles, ``*live_rows_ptr`` bounds the rows
computed and stored, padded rows are never written, and a bucket that crosses
the FP8 64-row GEMV edge runs both routes behind disjoint device-side live
bounds, so every live row keeps the bits of an exact-row launch.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Int32, Int64

from ._common import Operand, Scalar, compile_program
from ._live_rows import with_live_rows

FP8_PROJECTION_DECODE_ROWS = 64
FP8_PROJECTION_CAPACITIES = (64, 4096)
BF16_FALLBACK_TILES = ((16, 1, 4, 16, 64, 6),)


def _output_types(output: str):
    if output not in ("bf16", "f32"):
        raise ValueError("projection output is bf16 or f32")
    if output == "bf16":
        return torch.bfloat16, cutlass.BFloat16
    return torch.float32, cutlass.Float32


class _Fp8Launch:
    def __init__(self, n: int, k: int, out_dtype):
        from ._fp8_weights import Fp8Projection

        self.projection = Fp8Projection(n, k, decode_rows=FP8_PROJECTION_DECODE_ROWS, out_dtype=out_dtype)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, scales: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.projection(x, weight, scales, out, rows, Int32(FP8_PROJECTION_DECODE_ROWS),
                        Int64(scratch.toint()), stream)


class _Fp8LaunchLive(_Fp8Launch):
    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, scales: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.projection(x, weight, scales, out, rows, Int32(FP8_PROJECTION_DECODE_ROWS),
                        Int64(scratch.toint()), stream, live_rows_ptr=live_rows_ptr)


def native_fp8_projection_operands(n: int, k: int, dtype, live_rows: bool = False) -> tuple:
    """Pointer ABI of ``native_attention_projection``.

    The GEMV and W8A16 kernels accept N in multiples of their column tile and
    read ``ceil(N/128)`` scale rows (``fp8_scale_shape``), so the scale extent
    is never truncated to ``N // 128``.
    """
    from ._fp8_weights import fp8_scale_shape

    scale_rows, scale_cols = fp8_scale_shape(n, k)
    return with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("weight", torch.uint8, f"[{n},{k}]"),
        Operand("scales", torch.float32, f"[{scale_rows},{scale_cols}]"),
        Operand("out", dtype, f"[rows,{n}]", "out"),
        Operand("scratch", torch.uint8, "[projection_scratch]", "scratch")), live_rows)


def compile_native_fp8_projection_aot(*, input_features: int, output_features: int, max_rows: int,
                                      output: str = "bf16", live_rows: bool = False):
    """``native_attention_n{N}_k{K}_m{max_rows}{_f32}`` (``_live``: trailing ``live_rows_ptr``)."""
    n, k = int(output_features), int(input_features)
    if max_rows not in FP8_PROJECTION_CAPACITIES:
        raise ValueError("native FP8 projection capacity is 64 or 4096 rows")
    dtype, cute_dtype = _output_types(output)
    launch = _Fp8LaunchLive(n, k, cute_dtype) if live_rows else _Fp8Launch(n, k, cute_dtype)
    return compile_program(launch, name="native_attention_projection",
        operands=native_fp8_projection_operands(n, k, dtype, live_rows),
        scalars=(Scalar("rows"),),
        key=(n, k, max_rows, output, launch.projection.key()) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: max(256, launch.projection.prefill_scratch_bytes(rows))},
        geometry=dict(input_features=k, output_features=n, output_dtype=str(dtype),
                      max_rows=max_rows, scale_block=128, storage="row_major_e4m3",
                      decode_rows=FP8_PROJECTION_DECODE_ROWS, reduction="canonical_fp8_gemv64_w8a16",
                      **({"live_rows": True} if live_rows else {})))


class _Bf16LaunchLive:
    def __init__(self, projection):
        self.projection = projection

    def key(self) -> tuple:
        return self.projection.key()

    @cute.jit
    def __call__(self, x: cute.Pointer, w: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.projection(x, w, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_bf16_projection_aot(*, input_features: int, output_features: int, output: str = "bf16",
                                live_rows: bool = False):
    """``draft_bf16_k{K}_n{N}{_f32}`` (``_live``: trailing ``live_rows_ptr``).

    The exact-row program is the ``draft_bf16_projection`` export: the same
    launch, operands, key and geometry, so both spellings share one object.
    """
    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection, decode_tma_tiles

    n, k = int(output_features), int(input_features)
    dtype, cute_dtype = _output_types(output)
    tiles = decode_tma_tiles(n, k) or BF16_FALLBACK_TILES
    launch = TmaBf16Projection(n, k, out_dtype=cute_dtype, tiles_by_rows=tiles)
    if live_rows:
        launch = _Bf16LaunchLive(launch)
    key = (output, launch.key()) if output != "bf16" else launch.key()
    return compile_program(launch, name="draft_bf16_projection", operands=with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("w", torch.bfloat16, f"[{n},{k}]"),
        Operand("out", dtype, f"[rows,{n}]", "out")), live_rows),
        scalars=(Scalar("rows"),), key=key + (("live_rows",) if live_rows else ()),
        geometry=dict(width=k, outputs=n, output_dtype=str(dtype), reduction="ordered_k16",
                      tiles_by_rows=tiles, **({"live_rows": True} if live_rows else {})))


def compile_bf16_joined_projection_aot(*, input_features: int, output_features: tuple[int, int],
                                       outputs: tuple[str, str] = ("bf16", "bf16"), reduction: str = "ordered_k16"):
    """Two BF16 projections of one input in one launch, each weight and output behind its own pointer.

    ``ordered_k16``: the bits of two ``compile_bf16_projection_aot`` programs at every row count. ``split_k``: K
    split over threads, other bits than the chain. Up to ``decode_rows`` rows one kernel with one tile runs, a row's
    bits do not depend on the batch, and ``x`` must hold at least ``rows`` rounded up to ``x_tile_rows``, whatever
    stands behind the live rows: 32 for ``ordered_k16``, which reads whole tiles, 1 for ``split_k``.

    ``decode_rows`` is no row limit: this program also serves prefill. For more rows it launches the two single
    kernels it contains, which read ``rows`` rows of ``x``."""
    from b12x.gemm.bf16_gemv._joined import JoinedBf16Projection, JoinedSkinnyBf16Projection, MAX_DECODE_ROWS

    k, widths = int(input_features), tuple(int(n) for n in output_features)
    dtypes = [_output_types(output) for output in outputs]
    cute_dtypes = tuple(cute_dtype for _, cute_dtype in dtypes)
    if reduction == "ordered_k16":
        launch = JoinedBf16Projection(widths, k, out_dtypes=cute_dtypes)
        detail = dict()
    elif reduction == "split_k":
        launch = JoinedSkinnyBf16Projection(widths, k, out_dtypes=cute_dtypes)
        detail = dict(threads=launch.threads)
    else:
        raise ValueError("reduction is ordered_k16 or split_k")
    x_rows = "rows" if launch.tile_rows == 1 else f"ceil(rows/{launch.tile_rows})*{launch.tile_rows}"
    return compile_program(launch, name="bf16_joined_projection", operands=(
        Operand("x", torch.bfloat16, f"[{x_rows},{k}]", note=f"above {MAX_DECODE_ROWS} rows: [rows,{k}]"),
        *(Operand(f"w{i}", torch.bfloat16, f"[{n},{k}]") for i, n in enumerate(widths)),
        *(Operand(f"out{i}", dtype, f"[rows,{n}]", "out") for i, (n, (dtype, _)) in enumerate(zip(widths, dtypes)))),
        scalars=(Scalar("rows"),), key=launch.key(),
        geometry=dict(width=k, outputs=list(widths), output_dtypes=[str(dtype) for dtype, _ in dtypes],
                      reduction=reduction, decode_rows=MAX_DECODE_ROWS, tile=launch.tile,
                      x_tile_rows=launch.tile_rows, **detail))
