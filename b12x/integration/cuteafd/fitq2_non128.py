"""AOT entry points for native packed non-128x128 FITQ 2.0 dense linears (#1405).

Provides strictly isolated, opt-in AOT programs for the two non-128x128 packed classes
produced by stock ``fitq v2.0.1``:

1. ``compile_fitq2_plain8_rot64_decode_aot`` / ``compile_fitq2_plain8_rot64_prefill_aot``:
   ``plain8`` with ``rot_in=128, rot_out=64`` (e.g. ``kv_a_proj_with_mqa`` ``[576, 4096]``).
2. ``compile_fitq2_fq6_vision_aot``:
   ``fq6`` with ``rot_in in (16, 128), rot_out=1`` (e.g. ``qwen3_moe_vit`` ``qkv``, ``proj``,
   ``linear_fc1 [4304, 1152]``, ``linear_fc2 [1152, 4304]``, ``linear_proj.{0,2}``).

Live row counts are always runtime scalars (or ``live_rows_ptr`` device scalars) and never
enter compile or cache keys.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda

from b12x.gemm.trellis_linear._fitq2_non128 import (
    PLAIN8_ROT64_DECODE_MAX_ROWS_A8,
    PLAIN8_ROT64_DECODE_MAX_ROWS_A16,
    Fitq2Fq6Vision,
    Fitq2Fq6Rot64,
    fq6_rot64_scratch_bytes,
    Fitq2Plain8Rot64DecodeA8,
    Fitq2Plain8Rot64DecodeA16,
    Fitq2Plain8Rot64Prefill,
    fq6_vision_payload_bytes,
    fq6_vision_scratch_bytes,
    plain8_rot64_decode_scratch_bytes,
    plain8_rot64_payload_bytes,
    plain8_rot64_prefill_scratch_bytes,
)

from ._common import Operand, Scalar, compile_program
from ._live_rows import with_live_rows

ABI_VERSION = 1
FQ6_ROT64_A8_DECODE = True
SCALARS = ("rows", "cta_limit")


# ---------------------------------------------------------------------------
# Class A wrappers: plain8 (rot_in=128, rot_out=64)
# ---------------------------------------------------------------------------

class _Rot64Pointers:
    def __init__(self, core):
        self.core = core

    @cute.jit
    def __call__(
        self, x: cute.Pointer, payload: cute.Pointer, suh: cute.Pointer,
        svh: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
        rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream,
    ):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, layout), cute.make_tensor(payload, layout),
            cute.make_tensor(suh, layout), cute.make_tensor(svh, layout),
            cute.make_tensor(scratch, layout), cute.make_tensor(output, layout),
            rows, cta_limit, stream,
        )


class _Rot64PointersLive:
    def __init__(self, core):
        self.core = core

    @cute.jit
    def __call__(
        self, x: cute.Pointer, payload: cute.Pointer, suh: cute.Pointer,
        svh: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream,
    ):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, layout), cute.make_tensor(payload, layout),
            cute.make_tensor(suh, layout), cute.make_tensor(svh, layout),
            cute.make_tensor(scratch, layout), cute.make_tensor(output, layout),
            rows, cta_limit, stream, live_rows_ptr=live_rows_ptr,
        )


class _Plain8Rot64PrerotPointers:
    def __init__(self, core):
        self.core = core

    @cute.jit
    def __call__(
        self, rotated: cute.Pointer, payload: cute.Pointer,
        svh: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
        rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream,
    ):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(rotated, layout), cute.make_tensor(payload, layout),
            cute.make_tensor(svh, layout), cute.make_tensor(svh, layout),
            cute.make_tensor(scratch, layout), cute.make_tensor(output, layout),
            rows, cta_limit, stream,
        )


class _Plain8Rot64PrerotPointersLive:
    def __init__(self, core):
        self.core = core

    @cute.jit
    def __call__(
        self, rotated: cute.Pointer, payload: cute.Pointer,
        svh: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream,
    ):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(rotated, layout), cute.make_tensor(payload, layout),
            cute.make_tensor(svh, layout), cute.make_tensor(svh, layout),
            cute.make_tensor(scratch, layout), cute.make_tensor(output, layout),
            rows, cta_limit, stream, live_rows_ptr=live_rows_ptr,
        )


def _validate_plain8_dims(input_features: int, output_features: int, max_rows: int):
    if any(type(v) is not int or not 0 < v <= 2**31 - 1 for v in (input_features, output_features, max_rows)):
        raise ValueError("dimensions must be positive int32")
    if input_features % 128 != 0 or output_features % 64 != 0:
        raise ValueError(f"plain8 rot64 requires K%128==0 and N%64==0, got K={input_features}, N={output_features}")


def compile_fitq2_plain8_rot64_decode_aot(
    *,
    input_features: int,
    output_features: int,
    max_rows: int = 64,
    precision: str = "a16",
    output_dtype: str = "bf16",
    prerotated: bool = False,
    live_rows: bool = False,
):
    """Compile bitwise row-invariant decode program for FITQ 2.0 ``plain8`` (``rot_in=128, rot_out=64``)."""
    _validate_plain8_dims(input_features, output_features, max_rows)
    if precision not in ("a16", "a8"):
        raise ValueError(f"precision must be 'a16' or 'a8', got {precision!r}")
    if precision == "a8" and prerotated:
        raise ValueError("prerotated=True is only supported for precision='a16'")
    cap = PLAIN8_ROT64_DECODE_MAX_ROWS_A16 if precision == "a16" else PLAIN8_ROT64_DECODE_MAX_ROWS_A8
    if max_rows > cap:
        raise ValueError(f"plain8 rot64 {precision} decode supports max_rows <= {cap}, got {max_rows}")
    if output_dtype not in ("bf16", "f32"):
        raise ValueError(f"output_dtype must be 'bf16' or 'f32', got {output_dtype!r}")

    k, n = input_features, output_features
    payload_bytes = plain8_rot64_payload_bytes(k, n)
    scratch_bytes = plain8_rot64_decode_scratch_bytes(max_rows, k, n, precision=precision, prerotated=prerotated)
    out_dt = torch.bfloat16 if output_dtype == "bf16" else torch.float32

    if precision == "a16":
        core = Fitq2Plain8Rot64DecodeA16(k, n, max_rows, output_dtype=output_dtype, prerotated=prerotated)
    else:
        core = Fitq2Plain8Rot64DecodeA8(k, n, max_rows, output_dtype=output_dtype)

    if prerotated:
        operands = with_live_rows((
            Operand("rotated", torch.bfloat16, f"[rows,{k}]"),
            Operand("payload", torch.uint8, f"[{payload_bytes}]"),
            Operand("svh", torch.float16, f"[{n}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "scratch"),
            Operand("output", out_dt, f"[rows,{n}]", "out"),
        ), live_rows)
        pointers = _Plain8Rot64PrerotPointersLive(core) if live_rows else _Plain8Rot64PrerotPointers(core)
    else:
        operands = with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{k}]"),
            Operand("payload", torch.uint8, f"[{payload_bytes}]"),
            Operand("suh", torch.float16, f"[{k}]"),
            Operand("svh", torch.float16, f"[{n}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "scratch"),
            Operand("output", out_dt, f"[rows,{n}]", "out"),
        ), live_rows)
        pointers = _Rot64PointersLive(core) if live_rows else _Rot64Pointers(core)

    g = dict(
        abi_version=ABI_VERSION,
        kind="plain8",
        rot_in=128,
        rot_out=64,
        phase="decode",
        precision=precision,
        input_features=k,
        output_features=n,
        max_rows=max_rows,
        output_dtype=output_dtype,
        prerotated=prerotated,
        exact_row_cap=core.exact_row_cap,
        **({"live_rows": True} if live_rows else {}),
    )
    return compile_program(
        pointers,
        name=f"fitq2_plain8_rot64_decode_{precision}",
        operands=operands,
        scalars=tuple(Scalar(s) for s in SCALARS),
        key=("fitq2_plain8_rot64_decode", k, n, max_rows, precision, output_dtype, prerotated, live_rows),
        version=1,
        geometry=g,
        scratch={"scratch": lambda rows: plain8_rot64_decode_scratch_bytes(rows, k, n, precision=precision, prerotated=prerotated)},
        doc=compile_fitq2_plain8_rot64_decode_aot.__doc__,
    )


def compile_fitq2_plain8_rot64_prefill_aot(
    *,
    input_features: int,
    output_features: int,
    max_rows: int = 4096,
    precision: str = "a8",
    output_dtype: str = "bf16",
    prerotated: bool = False,
    live_rows: bool = False,
):
    """Compile prefill program for FITQ 2.0 ``plain8`` (``rot_in=128, rot_out=64``)."""
    _validate_plain8_dims(input_features, output_features, max_rows)
    if precision not in ("a16", "a8"):
        raise ValueError(f"precision must be 'a16' or 'a8', got {precision!r}")
    if precision == "a8" and prerotated:
        raise ValueError("prerotated=True is only supported for precision='a16'")
    if output_dtype not in ("bf16", "f32"):
        raise ValueError(f"output_dtype must be 'bf16' or 'f32', got {output_dtype!r}")

    k, n = input_features, output_features
    payload_bytes = plain8_rot64_payload_bytes(k, n)
    scratch_bytes = plain8_rot64_prefill_scratch_bytes(max_rows, k, n, precision=precision, prerotated=prerotated)
    out_dt = torch.bfloat16 if output_dtype == "bf16" else torch.float32

    core = Fitq2Plain8Rot64Prefill(k, n, max_rows, precision=precision, output_dtype=output_dtype, prerotated=prerotated)

    if prerotated:
        operands = with_live_rows((
            Operand("rotated", torch.bfloat16, f"[rows,{k}]"),
            Operand("payload", torch.uint8, f"[{payload_bytes}]"),
            Operand("svh", torch.float16, f"[{n}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "scratch"),
            Operand("output", out_dt, f"[rows,{n}]", "out"),
        ), live_rows)
        pointers = _Plain8Rot64PrerotPointersLive(core) if live_rows else _Plain8Rot64PrerotPointers(core)
    else:
        operands = with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{k}]"),
            Operand("payload", torch.uint8, f"[{payload_bytes}]"),
            Operand("suh", torch.float16, f"[{k}]"),
            Operand("svh", torch.float16, f"[{n}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "scratch"),
            Operand("output", out_dt, f"[rows,{n}]", "out"),
        ), live_rows)
        pointers = _Rot64PointersLive(core) if live_rows else _Rot64Pointers(core)

    g = dict(
        abi_version=ABI_VERSION,
        kind="plain8",
        rot_in=128,
        rot_out=64,
        phase="prefill",
        precision=precision,
        input_features=k,
        output_features=n,
        max_rows=max_rows,
        output_dtype=output_dtype,
        prerotated=prerotated,
        exact_row_cap=core.exact_row_cap,
        **({"live_rows": True} if live_rows else {}),
    )
    return compile_program(
        pointers,
        name=f"fitq2_plain8_rot64_prefill_{precision}",
        operands=operands,
        scalars=tuple(Scalar(s) for s in SCALARS),
        key=("fitq2_plain8_rot64_prefill", k, n, max_rows, precision, output_dtype, prerotated, live_rows),
        version=1,
        geometry=g,
        scratch={"scratch": lambda rows: plain8_rot64_prefill_scratch_bytes(rows, k, n, precision=precision, prerotated=prerotated)},
        doc=compile_fitq2_plain8_rot64_prefill_aot.__doc__,
    )


# ---------------------------------------------------------------------------
# Class B wrappers: fq6 vision (rot_in=16|128, rot_out=1)
# ---------------------------------------------------------------------------

class _Fq6VisionNoBiasPointers:
    def __init__(self, core):
        self.core = core

    @cute.jit
    def __call__(
        self, x: cute.Pointer, suh: cute.Pointer, payload: cute.Pointer,
        scratch: cute.Pointer, output: cute.Pointer,
        rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream,
    ):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, layout), cute.make_tensor(suh, layout),
            cute.make_tensor(payload, layout), cute.make_tensor(suh, layout),  # bias unused
            cute.make_tensor(scratch, layout), cute.make_tensor(output, layout),
            rows, cta_limit, stream,
        )


class _Fq6VisionNoBiasPointersLive:
    def __init__(self, core):
        self.core = core

    @cute.jit
    def __call__(
        self, x: cute.Pointer, suh: cute.Pointer, payload: cute.Pointer,
        scratch: cute.Pointer, output: cute.Pointer, live_rows_ptr: cute.Pointer,
        rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream,
    ):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, layout), cute.make_tensor(suh, layout),
            cute.make_tensor(payload, layout), cute.make_tensor(suh, layout),  # bias unused
            cute.make_tensor(scratch, layout), cute.make_tensor(output, layout),
            rows, cta_limit, stream, live_rows_ptr=live_rows_ptr,
        )


class _Fq6VisionBiasPointers:
    def __init__(self, core):
        self.core = core

    @cute.jit
    def __call__(
        self, x: cute.Pointer, suh: cute.Pointer, payload: cute.Pointer,
        bias: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
        rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream,
    ):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, layout), cute.make_tensor(suh, layout),
            cute.make_tensor(payload, layout), cute.make_tensor(bias, layout),
            cute.make_tensor(scratch, layout), cute.make_tensor(output, layout),
            rows, cta_limit, stream,
        )


class _Fq6VisionBiasPointersLive:
    def __init__(self, core):
        self.core = core

    @cute.jit
    def __call__(
        self, x: cute.Pointer, suh: cute.Pointer, payload: cute.Pointer,
        bias: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream,
    ):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, layout), cute.make_tensor(suh, layout),
            cute.make_tensor(payload, layout), cute.make_tensor(bias, layout),
            cute.make_tensor(scratch, layout), cute.make_tensor(output, layout),
            rows, cta_limit, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_fitq2_fq6_vision_aot(
    *,
    input_features: int,
    output_features: int,
    rot_in: int = 128,
    max_rows: int = 4096,
    precision: str = "a8",
    output_dtype: str = "bf16",
    has_bias: bool = False,
    live_rows: bool = False,
):
    """Compile native packed ``fq6`` (``rot_in in (16, 128), rot_out=1``) vision linear program."""
    if any(type(v) is not int or not 0 < v <= 2**31 - 1 for v in (input_features, output_features, max_rows)):
        raise ValueError("dimensions must be positive int32")
    if input_features % 16 != 0 or output_features % 16 != 0:
        raise ValueError(f"fq6 vision requires K%16==0 and N%16==0, got K={input_features}, N={output_features}")
    if rot_in not in (16, 128) or input_features % rot_in != 0:
        raise ValueError(f"fq6 vision requires rot_in in (16, 128) dividing K, got rot_in={rot_in}, K={input_features}")
    if precision not in ("a16", "a8"):
        raise ValueError(f"precision must be 'a16' or 'a8', got {precision!r}")
    if output_dtype not in ("bf16", "f32"):
        raise ValueError(f"output_dtype must be 'bf16' or 'f32', got {output_dtype!r}")

    k, n = input_features, output_features
    payload_bytes = fq6_vision_payload_bytes(k, n)
    scratch_bytes = fq6_vision_scratch_bytes(max_rows, k, n, precision=precision)
    out_dt = torch.bfloat16 if output_dtype == "bf16" else torch.float32
    core = Fitq2Fq6Vision(k, n, rot_in=rot_in, max_rows=max_rows, precision=precision,
                          output_dtype=output_dtype, has_bias=has_bias)

    if has_bias:
        operands = with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{k}]"),
            Operand("suh", torch.float16, f"[{k}]"),
            Operand("payload", torch.uint8, f"[{payload_bytes}]"),
            Operand("bias", torch.bfloat16, f"[{n}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "scratch"),
            Operand("output", out_dt, f"[rows,{n}]", "out"),
        ), live_rows)
        pointers = _Fq6VisionBiasPointersLive(core) if live_rows else _Fq6VisionBiasPointers(core)
    else:
        operands = with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{k}]"),
            Operand("suh", torch.float16, f"[{k}]"),
            Operand("payload", torch.uint8, f"[{payload_bytes}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "scratch"),
            Operand("output", out_dt, f"[rows,{n}]", "out"),
        ), live_rows)
        pointers = _Fq6VisionNoBiasPointersLive(core) if live_rows else _Fq6VisionNoBiasPointers(core)

    g = dict(
        abi_version=ABI_VERSION,
        kind="fq6",
        rot_in=rot_in,
        rot_out=1,
        precision=precision,
        input_features=k,
        output_features=n,
        max_rows=max_rows,
        output_dtype=output_dtype,
        has_bias=has_bias,
        exact_row_cap=core.exact_row_cap,
        **({"live_rows": True} if live_rows else {}),
    )
    return compile_program(
        pointers,
        name=f"fitq2_fq6_vision_rot{rot_in}_{precision}",
        operands=operands,
        scalars=tuple(Scalar(s) for s in SCALARS),
        key=("fitq2_fq6_vision", k, n, rot_in, max_rows, precision, output_dtype, has_bias, live_rows),
        version=1,
        geometry=g,
        scratch={"scratch": lambda rows: fq6_vision_scratch_bytes(rows, k, n, precision=precision)},
        doc=compile_fitq2_fq6_vision_aot.__doc__,
    )


def compile_fitq2_fq6_rot64_aot(
    *, input_features: int, output_features: int, phase: str,
    max_rows: int, precision: str = "a16", live_rows: bool = False,
):
    """Native input-major fq6 H128/H64 with F16 signs and BF16 input/output."""
    k, n = input_features, output_features
    if any(type(v) is not int or not 0 < v <= 2**31 - 1 for v in (k, n, max_rows)):
        raise ValueError("dimensions must be positive int32")
    core = Fitq2Fq6Rot64(k, n, max_rows, phase=phase, precision=precision)
    payload_bytes = fq6_vision_payload_bytes(k, n)
    scratch_bytes = fq6_rot64_scratch_bytes(max_rows, k, n, phase=phase, precision=precision)
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("payload", torch.uint8, f"[{payload_bytes}]"),
        Operand("suh", torch.float16, f"[{k}]"),
        Operand("svh", torch.float16, f"[{n}]"),
        Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "scratch"),
        Operand("output", torch.bfloat16, f"[rows,{n}]", "out"),
    ), live_rows)
    return compile_program(
        _Rot64PointersLive(core) if live_rows else _Rot64Pointers(core),
        name=f"fitq2_fq6_rot64_{phase}_{precision}",
        operands=operands,
        scalars=tuple(Scalar(s) for s in SCALARS),
        key=("fitq2_fq6_rot64", k, n, phase, max_rows, precision, live_rows),
        version=1,
        geometry=dict(
            abi_version=ABI_VERSION, kind="fq6", rot_in=128, rot_out=64, phase=phase,
            precision=precision, input_features=k, output_features=n, max_rows=max_rows,
            output_dtype="bf16", prerotated=False, exact_row_cap=max_rows,
            **({"live_rows": True} if live_rows else {}),
        ),
        scratch={"scratch": lambda rows: fq6_rot64_scratch_bytes(rows, k, n, phase=phase, precision=precision)},
        doc=compile_fitq2_fq6_rot64_aot.__doc__,
    )
