"""Shared native trellis ABI v1, independent of model family and checkpoint.

All views are contiguous. ``rotated_inputs`` is an I64 device pointer table;
entry ``rotation_id`` addresses an F16 or BF16 [rows,K] matrix, selected by the
static ``input_dtype``, with K-element row stride.
The caller owns H128/sign rotations, including private id 0, and output H128
and channel scales. ``input_block_scales`` multiplies each K128 FP32 accumulator.
Output and partials stay F32. No allocation, atomics or live-row specialization.
``live_rows=True`` decode programs (up to 128 rows for FITQ, 64 otherwise) append ``live_rows_ptr``:
the bucket ``rows`` picks the route, ``*live_rows_ptr`` bounds the rows computed
and stored, and padded rows write neither partials nor output.
Update the device count outside graph capture before each replay.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda

from b12x.gemm.trellis_linear._fitq import FITQ_BITS, FITQ_PLAIN8, fitq_payload_bytes

from ._common import Operand, Scalar, compile_program
from ._live_rows import with_live_rows

ABI_VERSION = 1
CTAS_PER_SM = 4
POINTERS = ("rotated_inputs", "payload", "input_block_scales", "partial", "output")
SCALARS = ("rows", "rotation_id", "cta_limit")


def geometry(input_features, output_features, *, bits=4, codebook="e4m3",
             sharded_side=1, rotation_count=4, max_rows=4096, groups=1, input_dtype="f16",
             compact_head_shard=False):
    values = (input_features, output_features, rotation_count, max_rows)
    if any(type(v) is not int or not 0 < v <= 2**31-1 for v in values):
        raise ValueError("trellis geometry must contain positive int32 dimensions")
    if input_features % 128 or output_features % 128:
        raise ValueError("trellis input/output dimensions must be multiples of 128")
    if type(bits) is not int or (bits not in range(1, 9) and codebook not in FITQ_BITS) or codebook not in ("e4m3", "f16", "mcg", "mul1", *FITQ_BITS) or sharded_side not in (1, 2) or type(groups) is not int or groups not in (1, 4) or rotation_count < groups:
        raise ValueError("trellis requires K1--K8, mcg/mul1/e4m3/f16/fitq, side 1/2 and groups 1/4")
    if codebook in FITQ_BITS and bits != FITQ_BITS[codebook]:
        raise ValueError(f"{codebook} requires width key {FITQ_BITS[codebook]}")
    if input_dtype not in ("f16", "bf16"):
        raise ValueError("trellis input dtype must be f16 or bf16")
    if compact_head_shard and (input_features != 4608 or bits not in (6, 8)
            or codebook != "mcg" or input_dtype != "bf16" or sharded_side != 1 or groups != 1):
        raise ValueError("compact head shards require output-sharded Inkling BF16 K6/K8 MCG geometry")
    splits = (input_features + 1023) // 1024
    tasks = (max_rows + 15) // 16 * (output_features // 128) * splits * groups
    if max(tasks, max_rows * (output_features // 128) * groups, input_features * output_features // 256) > (2**31-1)//2:
        raise ValueError("trellis task/tile indexing exceeds signed int32")
    partial = max_rows * splits * output_features * 4 * groups
    if partial > 2**63-1:
        raise ValueError("trellis partials exceed signed int64 addressing")
    return dict(abi_version=ABI_VERSION, input_features=input_features,
                output_features=output_features, bits=bits, codebook=codebook,
                sharded_side=sharded_side, rotation_count=rotation_count,
                max_rows=max_rows, split_k_blocks=8, splits=splits, input_dtype=input_dtype,
                ctas_per_sm=CTAS_PER_SM, **({"groups": groups} if groups != 1 else {}),
                **({"compact_head_shard": True} if compact_head_shard else {}))


class _Pointers:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fitq_linear import native_trellis_linear
        self.core = native_trellis_linear(g)

    @cute.jit
    def __call__(self, rotated_inputs: cute.Pointer, payload: cute.Pointer,
                 input_block_scales: cute.Pointer, partial: cute.Pointer,
                 output: cute.Pointer, rows: cutlass.Int32,
                 rotation_id: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        self.core(cute.make_tensor(rotated_inputs, cute.make_layout(1, stride=1)),
                  cute.make_tensor(payload, cute.make_layout(1, stride=1)),
                  cute.make_tensor(input_block_scales, cute.make_layout(1, stride=1)),
                  cute.make_tensor(partial, cute.make_layout(1, stride=1)),
                  cute.make_tensor(output, cute.make_layout(1, stride=1)),
                  rows, rotation_id, cta_limit, stream)


class _PointersLive:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fitq_linear import native_trellis_linear
        self.core = native_trellis_linear(g)

    @cute.jit
    def __call__(self, rotated_inputs: cute.Pointer, payload: cute.Pointer,
                 input_block_scales: cute.Pointer, partial: cute.Pointer,
                 output: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: cutlass.Int32, rotation_id: cutlass.Int32,
                 cta_limit: cutlass.Int32, stream: cuda.CUstream):
        self.core(cute.make_tensor(rotated_inputs, cute.make_layout(1, stride=1)),
                  cute.make_tensor(payload, cute.make_layout(1, stride=1)),
                  cute.make_tensor(input_block_scales, cute.make_layout(1, stride=1)),
                  cute.make_tensor(partial, cute.make_layout(1, stride=1)),
                  cute.make_tensor(output, cute.make_layout(1, stride=1)),
                  rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)


GROUP_NAMES = ("q", "k", "v", "g")


class _GroupedPointers:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fitq_linear import native_trellis_linear
        self.core = native_trellis_linear(g)

    @cute.jit
    def __call__(self, rotated_inputs: cute.Pointer,
                 q_payload: cute.Pointer, k_payload: cute.Pointer,
                 v_payload: cute.Pointer, g_payload: cute.Pointer,
                 q_input_block_scales: cute.Pointer, k_input_block_scales: cute.Pointer,
                 v_input_block_scales: cute.Pointer, g_input_block_scales: cute.Pointer,
                 partial: cute.Pointer,
                 q_output: cute.Pointer, k_output: cute.Pointer,
                 v_output: cute.Pointer, g_output: cute.Pointer,
                 rows: cutlass.Int32, rotation_id: cutlass.Int32,
                 cta_limit: cutlass.Int32, stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core.call_grouped(
            cute.make_tensor(rotated_inputs, layout),
            (cute.make_tensor(q_payload, layout), cute.make_tensor(k_payload, layout),
             cute.make_tensor(v_payload, layout), cute.make_tensor(g_payload, layout)),
            (cute.make_tensor(q_input_block_scales, layout), cute.make_tensor(k_input_block_scales, layout),
             cute.make_tensor(v_input_block_scales, layout), cute.make_tensor(g_input_block_scales, layout)),
            cute.make_tensor(partial, layout),
            (cute.make_tensor(q_output, layout), cute.make_tensor(k_output, layout),
             cute.make_tensor(v_output, layout), cute.make_tensor(g_output, layout)),
            rows, rotation_id, cta_limit, stream)


class _GroupedPointersLive:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fitq_linear import native_trellis_linear
        self.core = native_trellis_linear(g)

    @cute.jit
    def __call__(self, rotated_inputs: cute.Pointer,
                 q_payload: cute.Pointer, k_payload: cute.Pointer,
                 v_payload: cute.Pointer, g_payload: cute.Pointer,
                 q_input_block_scales: cute.Pointer, k_input_block_scales: cute.Pointer,
                 v_input_block_scales: cute.Pointer, g_input_block_scales: cute.Pointer,
                 partial: cute.Pointer,
                 q_output: cute.Pointer, k_output: cute.Pointer,
                 v_output: cute.Pointer, g_output: cute.Pointer,
                 live_rows_ptr: cute.Pointer,
                 rows: cutlass.Int32, rotation_id: cutlass.Int32,
                 cta_limit: cutlass.Int32, stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core.call_grouped(
            cute.make_tensor(rotated_inputs, layout),
            (cute.make_tensor(q_payload, layout), cute.make_tensor(k_payload, layout),
             cute.make_tensor(v_payload, layout), cute.make_tensor(g_payload, layout)),
            (cute.make_tensor(q_input_block_scales, layout), cute.make_tensor(k_input_block_scales, layout),
             cute.make_tensor(v_input_block_scales, layout), cute.make_tensor(g_input_block_scales, layout)),
            cute.make_tensor(partial, layout),
            (cute.make_tensor(q_output, layout), cute.make_tensor(k_output, layout),
             cute.make_tensor(v_output, layout), cute.make_tensor(g_output, layout)),
            rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)


def _linear_key(g, codebook):
    # Legacy FP16 scale kernels used the untagged geometry key.
    return tuple(g.values()) + (("fitq_abi", 1) if codebook in FITQ_BITS else ())


def compile_trellis_linear_aot(*, input_features, output_features, bits=4,
                               codebook="e4m3", sharded_side=1,
                               rotation_count=4, max_rows=4096, groups=1, input_dtype="f16",
                               compact_head_shard=False, live_rows: bool = False):
    g = geometry(input_features, output_features, bits=bits, codebook=codebook,
                 sharded_side=sharded_side, rotation_count=rotation_count,
                 max_rows=max_rows, groups=groups, input_dtype=input_dtype,
                 compact_head_shard=compact_head_shard)
    if live_rows:
        from b12x.gemm.trellis_linear._native import live_rows_unsupported
        reason = live_rows_unsupported(g)
        if reason is not None:
            raise ValueError(f"trellis_linear live_rows: {reason}")
    k, n, s = g["input_features"], g["output_features"], g["splits"]
    # FITQ payloads carry the native per-output row scales after the tiles.
    payload_bytes = (fitq_payload_bytes(k, n, codebook)
                     if codebook in FITQ_BITS else k*n*bits//8)
    if groups == 1:
        operands = with_live_rows((
            Operand("rotated_inputs", torch.int64, f"[{rotation_count}]"),
            Operand("payload", torch.uint8, f"[{payload_bytes}]"),
            Operand("input_block_scales", torch.float16, f"[{k//128}]"),
            Operand("partial", torch.float32, f"[rows,{s},{n}]", "scratch"),
            Operand("output", torch.float32, f"[rows,{n}]", "out"),
        ), live_rows)
        pointers = _PointersLive(g) if live_rows else _Pointers(g)
    else:
        operands = with_live_rows((
            Operand("rotated_inputs", torch.int64, f"[{rotation_count}]"),
            *(Operand(f"{p}_payload", torch.uint8, f"[{payload_bytes}]") for p in GROUP_NAMES),
            *(Operand(f"{p}_input_block_scales", torch.float16, f"[{k//128}]") for p in GROUP_NAMES),
            Operand("partial", torch.float32, f"[rows,{s},{groups*n}]", "scratch"),
            *(Operand(f"{p}_output", torch.float32, f"[rows,{n}]", "out") for p in GROUP_NAMES),
        ), live_rows)
        pointers = _GroupedPointersLive(g) if live_rows else _GroupedPointers(g)
    from b12x.gemm.trellis_linear._native import decode_route_thresholds
    routes = list(decode_route_thresholds(g))
    return compile_program(pointers, name="trellis_linear", operands=operands,
                           scalars=tuple(Scalar(name) for name in SCALARS),
                           key=_linear_key(g, codebook) + (("live_rows",) if live_rows else ()), version=4,
                           geometry={**g, "exact_row_cap": pointers.core.exact_row_cap,
                                     "decode_route_thresholds": routes,
                                     **({"live_rows": True} if live_rows else {})},
                           scratch={"partial": lambda rows: groups*rows*s*n*4}, doc=__doc__)


class _StaticPrefillPointers:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fitq_linear import native_trellis_linear
        self.core = native_trellis_linear(g)

    @cute.jit
    def __call__(self, rotated_inputs: cute.Pointer, payload: cute.Pointer,
                 input_block_scales: cute.Pointer, output: cute.Pointer,
                 rows: cutlass.Int32, rotation_id: cutlass.Int32,
                 cta_limit: cutlass.Int32, stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core.call_static_prefill(
            cute.make_tensor(rotated_inputs, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(input_block_scales, layout),
            cute.make_tensor(output, layout),
            rows, rotation_id, cta_limit, stream)


def compile_trellis_linear_static_aot(*, input_features, output_features, bits,
                                      sharded_side=1, max_rows=4096):
    """Single native MUL1 K6/K8 BF16 -> F32 schedule without split scratch.

    The distinct ABI does not change the existing trellis linear programs.
    """
    if bits not in (6, 8):
        raise ValueError("static native prefill requires K6 or K8")
    g = geometry(input_features, output_features, bits=bits, codebook="mul1",
                 sharded_side=sharded_side, rotation_count=1, max_rows=max_rows,
                 groups=1, input_dtype="bf16")
    k, n = input_features, output_features
    operands = (
        Operand("rotated_inputs", torch.int64, "[1]"),
        Operand("payload", torch.uint8, f"[{k*n*bits//8}]"),
        Operand("input_block_scales", torch.float16, f"[{k//128}]"),
        Operand("output", torch.float32, f"[rows,{n}]", "out"),
    )
    return compile_program(
        _StaticPrefillPointers(g), name="trellis_linear_static",
        operands=operands, scalars=tuple(Scalar(name) for name in SCALARS),
        key=tuple(g.values()), version=1,
        geometry={**g, "schedule": "static_prefill_128x64",
                  "exact_row_cap": max_rows, "decode_route_thresholds": []},
        scratch={}, doc=__doc__)


FUSED_SCALARS = ("rows", "cta_limit")


def fused_geometry(input_features, output_features, *, bits=8, codebook="mul1",
                   sharded_side=1, max_rows=64, input_dtype="bf16", output_dtype="bf16",
                   prerotated=False):
    from b12x.gemm.trellis_linear._fused_k8 import FUSED_DECODE_MAX_ROWS, fused_scratch_bytes

    values = (input_features, output_features, max_rows)
    if any(type(v) is not int or not 0 < v <= 2**31 - 1 for v in values):
        raise ValueError("fused trellis geometry must contain positive int32 dimensions")
    if max_rows > FUSED_DECODE_MAX_ROWS:
        raise ValueError(f"fused trellis decode supports max_rows <= {FUSED_DECODE_MAX_ROWS}")
    if input_features % 128 or output_features % 128:
        raise ValueError("fused trellis input/output dimensions must be multiples of 128")
    if bits != 8 or codebook not in ("mcg", "mul1", FITQ_PLAIN8) or sharded_side not in (1, 2):
        raise ValueError("fused trellis decode requires K8, mcg/mul1/fitq_plain8, and sharded_side 1/2")
    if input_dtype != "bf16" or output_dtype not in ("bf16", "f32", "raw_f32"):
        raise ValueError("fused trellis decode requires input_dtype='bf16' and output_dtype in ('bf16', 'f32', 'raw_f32')")
    if prerotated and output_dtype == "raw_f32":
        raise ValueError("a fused decode of rotated rows stores bf16/f32")
    splits = (input_features + 1023) // 1024
    scratch = fused_scratch_bytes(max_rows, input_features, output_features, prerotated=prerotated)
    if scratch > 2**63 - 1:
        raise ValueError("fused trellis scratch exceeds signed int64 addressing")
    return dict(
        abi_version=ABI_VERSION,
        fused_transform=True,
        input_features=input_features,
        output_features=output_features,
        bits=bits,
        codebook=codebook,
        sharded_side=sharded_side,
        max_rows=max_rows,
        split_k_blocks=8,
        splits=splits,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        ctas_per_sm=CTAS_PER_SM,
        **({"prerotated_input": True} if prerotated else {}),
    )


class _FusedPointers:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fused_k8 import FusedK8TrellisDecode
        self.core = FusedK8TrellisDecode(g)

    @cute.jit
    def __call__(self, x: cute.Pointer, payload: cute.Pointer,
                 suh: cute.Pointer, svh: cute.Pointer,
                 scratch: cute.Pointer, output: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(suh, layout),
            cute.make_tensor(svh, layout),
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, cta_limit, stream,
        )


class _FusedPointersLive:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fused_k8 import FusedK8TrellisDecode
        self.core = FusedK8TrellisDecode(g)

    @cute.jit
    def __call__(self, x: cute.Pointer, payload: cute.Pointer,
                 suh: cute.Pointer, svh: cute.Pointer,
                 scratch: cute.Pointer, output: cute.Pointer,
                 live_rows_ptr: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(suh, layout),
            cute.make_tensor(svh, layout),
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, cta_limit, stream, live_rows_ptr=live_rows_ptr,
        )


class _FusedRotatedPointers:
    """Fused K8 decode of rows another program rotated: no ingress launch, no ``suh``."""

    def __init__(self, g):
        from b12x.gemm.trellis_linear._fused_k8 import FusedK8TrellisDecode
        self.core = FusedK8TrellisDecode(g)

    @cute.jit
    def __call__(self, rotated: cute.Pointer, payload: cute.Pointer, svh: cute.Pointer,
                 scratch: cute.Pointer, output: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(rotated, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(svh, layout),  # the ingress operand, constexpr-unused for rotated rows
            cute.make_tensor(svh, layout),
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, cta_limit, stream,
        )


class _FusedRotatedPointersLive:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fused_k8 import FusedK8TrellisDecode
        self.core = FusedK8TrellisDecode(g)

    @cute.jit
    def __call__(self, rotated: cute.Pointer, payload: cute.Pointer, svh: cute.Pointer,
                 scratch: cute.Pointer, output: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(rotated, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(svh, layout),  # the ingress operand, constexpr-unused for rotated rows
            cute.make_tensor(svh, layout),
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, cta_limit, stream, live_rows_ptr=live_rows_ptr,
        )


class _FusedRawPointers:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fused_k8 import FusedK8TrellisDecode
        self.core = FusedK8TrellisDecode(g)

    @cute.jit
    def __call__(self, x: cute.Pointer, payload: cute.Pointer,
                 suh: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(suh, layout),
            cute.make_tensor(suh, layout),  # constexpr-unused when output_dtype == "raw_f32"
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, cta_limit, stream,
        )


class _FusedRawPointersLive:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fused_k8 import FusedK8TrellisDecode
        self.core = FusedK8TrellisDecode(g)

    @cute.jit
    def __call__(self, x: cute.Pointer, payload: cute.Pointer,
                 suh: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
                 live_rows_ptr: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(suh, layout),
            cute.make_tensor(suh, layout),  # constexpr-unused when output_dtype == "raw_f32"
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, cta_limit, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_trellis_linear_fused_aot(*, input_features, output_features, bits=8,
                                     codebook="mul1", sharded_side=1, max_rows=64,
                                     input_dtype="bf16", output_dtype="bf16",
                                     live_rows: bool = False, prerotated: bool = False):
    """Compile fused H128-ingress + K8 decode + fused split-K/H128-egress program.

    ``fitq_plain8`` payloads append the native per-output row scales after the
    tiles (``K*N + 4*N`` bytes); the egress applies them before the output H128.
    ``prerotated=True`` takes the BF16 rows ``trellis_input`` stored in place of ``x`` and ``suh``
    and launches no ingress: matrices with one input and equal signs share one rotation. The decode and egress
    are those of the fused program, and ``scratch`` holds the partials alone. ``fitq_plain8`` reads those rows in the
    FITQ 2.0 activation order, ``trellis_input(fitq2_order=True)``.
    """
    from b12x.gemm.trellis_linear._fused_k8 import fused_scratch_bytes

    g = fused_geometry(
        input_features, output_features, bits=bits, codebook=codebook,
        sharded_side=sharded_side, max_rows=max_rows,
        input_dtype=input_dtype, output_dtype=output_dtype, prerotated=prerotated,
    )
    k, n = g["input_features"], g["output_features"]
    scratch_bytes_cap = fused_scratch_bytes(max_rows, k, n, prerotated=prerotated)
    payload_bytes = (fitq_payload_bytes(k, n, codebook)
                     if codebook in FITQ_BITS else k*n*bits//8)
    if prerotated:
        out_dt = torch.bfloat16 if output_dtype == "bf16" else torch.float32
        operands = with_live_rows((
            Operand("rotated", torch.bfloat16, f"[rows,{k}]"),
            Operand("payload", torch.uint8, f"[{payload_bytes}]"),
            Operand("svh", torch.float16, f"[{n}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes_cap}]", "scratch"),
            Operand("output", out_dt, f"[rows,{n}]", "out"),
        ), live_rows)
        pointers = _FusedRotatedPointersLive(g) if live_rows else _FusedRotatedPointers(g)
    elif output_dtype == "raw_f32":
        operands = with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{k}]"),
            Operand("payload", torch.uint8, f"[{payload_bytes}]"),
            Operand("suh", torch.float16, f"[{k}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes_cap}]", "scratch"),
            Operand("output", torch.float32, f"[rows,{n}]", "out"),
        ), live_rows)
        pointers = _FusedRawPointersLive(g) if live_rows else _FusedRawPointers(g)
    else:
        out_dt = torch.bfloat16 if output_dtype == "bf16" else torch.float32
        operands = with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{k}]"),
            Operand("payload", torch.uint8, f"[{payload_bytes}]"),
            Operand("suh", torch.float16, f"[{k}]"),
            Operand("svh", torch.float16, f"[{n}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes_cap}]", "scratch"),
            Operand("output", out_dt, f"[rows,{n}]", "out"),
        ), live_rows)
        pointers = _FusedPointersLive(g) if live_rows else _FusedPointers(g)
    return compile_program(
        pointers, name="trellis_linear_fused", operands=operands,
        scalars=tuple(Scalar(name) for name in FUSED_SCALARS),
        key=_linear_key(g, codebook) + (("live_rows",) if live_rows else ()), version=1,
        geometry={**g, "exact_row_cap": pointers.core.exact_row_cap,
                  "decode_route_thresholds": [],
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: fused_scratch_bytes(rows, k, n, prerotated=prerotated)}, doc=__doc__,
    )


class _FitqA8Pointers:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fitq_a8 import FitqPrefillA8
        self.core = FitqPrefillA8(
            g["input_features"],
            g["output_features"],
            g["codebook"],
            sharded_side=g["sharded_side"],
            max_rows=g["max_rows"],
        )

    @cute.jit
    def __call__(self, rotated_inputs: cute.Pointer, payload: cute.Pointer,
                 input_block_scales: cute.Pointer, scratch: cute.Pointer,
                 output: cute.Pointer, rows: cutlass.Int32,
                 rotation_id: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(rotated_inputs, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(input_block_scales, layout),
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, rotation_id, cta_limit, stream,
        )


def compile_trellis_linear_a8_aot(*, input_features, output_features, bits=8,
                                  codebook="fitq_plain8", sharded_side=1,
                                  rotation_count=4, max_rows=4096,
                                  input_dtype="bf16"):
    """Explicit opt-in INT8 IMMA (A8) prefill program for FITQ dense projections.

    Separate ABI from ``compile_trellis_linear_aot``: never replaces exact A16
    automatically. Dynamically quantizes BF16 rotated activations per
    ``(row, K128)`` to INT8 while decoding FITQ weights with zero weight
    quantization error onto Blackwell ``m16n8k32`` INT8 IMMA.
    """
    from b12x.gemm.trellis_linear._fitq_a8 import fitq_a8_scratch_bytes

    if codebook not in FITQ_BITS:
        raise ValueError(f"trellis_linear_fitq_a8 requires a FITQ codebook, got {codebook!r}")
    if input_dtype != "bf16":
        raise ValueError("trellis_linear_fitq_a8 requires input_dtype='bf16'")
    g = geometry(
        input_features, output_features, bits=bits, codebook=codebook,
        sharded_side=sharded_side, rotation_count=rotation_count,
        max_rows=max_rows, groups=1, input_dtype=input_dtype,
    )
    k, n = g["input_features"], g["output_features"]
    payload_bytes = fitq_payload_bytes(k, n, codebook)
    scratch_bytes_cap = fitq_a8_scratch_bytes(max_rows, k)
    operands = (
        Operand("rotated_inputs", torch.int64, f"[{rotation_count}]"),
        Operand("payload", torch.uint8, f"[{payload_bytes}]"),
        Operand("input_block_scales", torch.float16, f"[{k//128}]"),
        Operand("scratch", torch.uint8, f"[{scratch_bytes_cap}]", "scratch"),
        Operand("output", torch.float32, f"[rows,{n}]", "out"),
    )
    return compile_program(
        _FitqA8Pointers(g), name="trellis_linear_fitq_a8",
        operands=operands, scalars=tuple(Scalar(name) for name in SCALARS),
        key=_linear_key(g, codebook) + ("fitq_a8",), version=1,
        geometry={**g, "activation_precision": "int8_k128",
                  "exact_row_cap": max_rows, "decode_route_thresholds": []},
        scratch={"scratch": lambda rows: fitq_a8_scratch_bytes(rows, k)},
        doc=__doc__,
    )


class _FitqH128A8Pointers:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fitq_a8 import FitqPrefillA8
        self.core = FitqPrefillA8(
            g["input_features"],
            g["output_features"],
            g["codebook"],
            sharded_side=g["sharded_side"],
            max_rows=g["max_rows"],
        )

    @cute.jit
    def __call__(self, x: cute.Pointer, suh: cute.Pointer, payload: cute.Pointer,
                 scratch: cute.Pointer, output: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core.call_h128(
            cute.make_tensor(x, layout),
            cute.make_tensor(suh, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, cta_limit, stream,
        )


class _FitqH128IngressA8Pointers:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fitq_a8 import FitqPrefillA8
        self.core = FitqPrefillA8(
            g["input_features"],
            g["output_features"],
            g["codebook"],
            sharded_side=g["sharded_side"],
            max_rows=g["max_rows"],
        )

    @cute.jit
    def __call__(self, x: cute.Pointer, suh: cute.Pointer, scratch: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core.call_h128_ingress(
            cute.make_tensor(x, layout),
            cute.make_tensor(suh, layout),
            cute.make_tensor(scratch, layout),
            rows, cta_limit, stream,
        )


class _FitqA8PrequantPointers:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fitq_a8 import FitqPrefillA8
        self.core = FitqPrefillA8(
            g["input_features"],
            g["output_features"],
            g["codebook"],
            sharded_side=g["sharded_side"],
            max_rows=g["max_rows"],
        )

    @cute.jit
    def __call__(self, payload: cute.Pointer, scratch: cute.Pointer,
                 output: cute.Pointer, rows: cutlass.Int32,
                 cta_limit: cutlass.Int32, stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core.call_prequant(
            cute.make_tensor(payload, layout),
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, cta_limit, stream,
        )


def compile_trellis_linear_h128_a8_aot(*, input_features, output_features, bits=8,
                                       codebook="fitq_plain8", sharded_side=1,
                                       max_rows=4096, input_dtype="bf16"):
    """Explicit opt-in fused H128 + INT8 IMMA (A8) prefill program for FITQ dense projections.

    Fuses ``H128(F32(x) * F32(suh))`` directly into natural-order INT8 quantization (FITQ 2.0) +
    per-``(row, K128)`` scales (+ optional row bias), eliminating the rotated BF16
    DRAM round-trip completely. Separate opt-in ABI; never replaces exact A16.
    """
    from b12x.gemm.trellis_linear._fitq_a8 import fitq_a8_scratch_bytes

    if codebook not in FITQ_BITS:
        raise ValueError(f"trellis_linear_fitq_h128_a8 requires a FITQ codebook, got {codebook!r}")
    if input_dtype != "bf16":
        raise ValueError("trellis_linear_fitq_h128_a8 requires input_dtype='bf16'")
    g = geometry(
        input_features, output_features, bits=bits, codebook=codebook,
        sharded_side=sharded_side, rotation_count=1,
        max_rows=max_rows, groups=1, input_dtype=input_dtype,
    )
    k, n = g["input_features"], g["output_features"]
    payload_bytes = fitq_payload_bytes(k, n, codebook)
    scratch_bytes_cap = fitq_a8_scratch_bytes(max_rows, k)
    operands = (
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("suh", torch.float16, f"[{k}]"),
        Operand("payload", torch.uint8, f"[{payload_bytes}]"),
        Operand("scratch", torch.uint8, f"[{scratch_bytes_cap}]", "scratch"),
        Operand("output", torch.float32, f"[rows,{n}]", "out"),
    )
    return compile_program(
        _FitqH128A8Pointers(g), name="trellis_linear_fitq_h128_a8",
        operands=operands, scalars=tuple(Scalar(name) for name in FUSED_SCALARS),
        key=_linear_key(g, codebook) + ("fitq_h128_a8",), version=1,
        geometry={**g, "activation_precision": "int8_k128", "fused_h128_ingress": True,
                  "exact_row_cap": max_rows, "decode_route_thresholds": []},
        scratch={"scratch": lambda rows: fitq_a8_scratch_bytes(rows, k)},
        doc=__doc__,
    )


def compile_trellis_input_a8_aot(*, features, codebook="fitq_plain8", max_rows=4096):
    """Standalone fused ``H128(F32(x) * F32(suh)) -> A8`` ingress for shared-input layers."""
    from b12x.gemm.trellis_linear._fitq_a8 import fitq_a8_scratch_bytes

    if codebook not in FITQ_BITS:
        raise ValueError(f"trellis_input_fitq_a8 requires a FITQ codebook, got {codebook!r}")
    g = geometry(
        features, 128, bits=FITQ_BITS[codebook], codebook=codebook,
        sharded_side=1, rotation_count=1, max_rows=max_rows, groups=1, input_dtype="bf16",
    )
    scratch_bytes_cap = fitq_a8_scratch_bytes(max_rows, features)
    operands = (
        Operand("x", torch.bfloat16, f"[rows,{features}]"),
        Operand("suh", torch.float16, f"[{features}]"),
        Operand("scratch", torch.uint8, f"[{scratch_bytes_cap}]", "out"),
    )
    return compile_program(
        _FitqH128IngressA8Pointers(g), name="trellis_input_fitq_a8",
        operands=operands, scalars=tuple(Scalar(name) for name in FUSED_SCALARS),
        key=(features, codebook, max_rows, "fitq_input_a8"), version=1,
        geometry={"input_features": features, "codebook": codebook, "max_rows": max_rows,
                  "activation_precision": "int8_k128", "exact_row_cap": max_rows},
        scratch={"scratch": lambda rows: fitq_a8_scratch_bytes(rows, features)},
        doc=__doc__,
    )


def compile_trellis_linear_a8_prequant_aot(*, input_features, output_features, bits=8,
                                           codebook="fitq_plain8", sharded_side=1,
                                           max_rows=4096, input_dtype="bf16"):
    """Opt-in A8 IMMA GEMM consuming pre-quantized scratch from ``compile_trellis_input_a8_aot``."""
    from b12x.gemm.trellis_linear._fitq_a8 import fitq_a8_scratch_bytes

    if codebook not in FITQ_BITS:
        raise ValueError(f"trellis_linear_fitq_a8_prequant requires a FITQ codebook, got {codebook!r}")
    if input_dtype != "bf16":
        raise ValueError("trellis_linear_fitq_a8_prequant requires input_dtype='bf16'")
    g = geometry(
        input_features, output_features, bits=bits, codebook=codebook,
        sharded_side=sharded_side, rotation_count=1,
        max_rows=max_rows, groups=1, input_dtype=input_dtype,
    )
    k, n = g["input_features"], g["output_features"]
    payload_bytes = fitq_payload_bytes(k, n, codebook)
    scratch_bytes_cap = fitq_a8_scratch_bytes(max_rows, k)
    operands = (
        Operand("payload", torch.uint8, f"[{payload_bytes}]"),
        Operand("scratch", torch.uint8, f"[{scratch_bytes_cap}]"),
        Operand("output", torch.float32, f"[rows,{n}]", "out"),
    )
    return compile_program(
        _FitqA8PrequantPointers(g), name="trellis_linear_fitq_a8_prequant",
        operands=operands, scalars=tuple(Scalar(name) for name in FUSED_SCALARS),
        key=_linear_key(g, codebook) + ("fitq_a8_prequant",), version=1,
        geometry={**g, "activation_precision": "int8_k128", "prequant_input": True,
                  "exact_row_cap": max_rows, "decode_route_thresholds": []},
        scratch={"scratch": lambda rows: fitq_a8_scratch_bytes(rows, k)},
        doc=__doc__,
    )


class _FitqA8DecodePointers:
    def __init__(self, g, live_rows=False):
        from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode
        self.core = Fitq2A8Decode(
            g["input_features"], g["output_features"], g["codebook"], sharded_side=g["sharded_side"],
            max_rows=g["max_rows"],
        )
        self.rotations = g["rotation_count"]

    @cute.jit
    def __call__(self, rotated_inputs: cute.Pointer, payload: cute.Pointer,
                 input_block_scales: cute.Pointer, scratch: cute.Pointer,
                 output: cute.Pointer, rows: cutlass.Int32,
                 rotation_id: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core(cute.make_tensor(rotated_inputs, layout), cute.make_tensor(payload, layout),
                  cute.make_tensor(input_block_scales, layout), cute.make_tensor(scratch, layout),
                  cute.make_tensor(output, layout), rows, rotation_id, cta_limit, stream, self.rotations)


class _FitqA8DecodePointersLive(_FitqA8DecodePointers):
    @cute.jit
    def __call__(self, rotated_inputs: cute.Pointer, payload: cute.Pointer,
                 input_block_scales: cute.Pointer, scratch: cute.Pointer,
                 output: cute.Pointer, live_rows_ptr: cute.Pointer, rows: cutlass.Int32,
                 rotation_id: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core(cute.make_tensor(rotated_inputs, layout), cute.make_tensor(payload, layout),
                  cute.make_tensor(input_block_scales, layout), cute.make_tensor(scratch, layout),
                  cute.make_tensor(output, layout), rows, rotation_id, cta_limit, stream, self.rotations,
                  live_rows_ptr=live_rows_ptr)


def compile_trellis_linear_a8_decode_aot(*, input_features, output_features, bits=8,
                                         codebook="fitq_plain8", sharded_side=1,
                                         rotation_count=4, max_rows=64, input_dtype="bf16",
                                         live_rows: bool = False):
    """Explicit opt-in INT8 IMMA (A8) token decode for dense FITQ 2.0 projections, rows 1..64 (#1057).

    The A16 decode ABI with ``scratch`` in place of ``partial``: rotated BF16 inputs in the A16 producer order and
    ``input_block_scales`` per K128. Activations are quantised per ``(row, K128)`` on every call (FORMAT_2_DEV
    section 4); weights are the decoded codes as INT8 (``q``, or ``q ^ 0x80`` for fq5, fq5p5, fq6 and plain8) with
    the factored-centre epilogue. Never replaces exact A16 automatically. Bits depend on the shape only, never on the
    row count (decode and verify safe); ``live_rows=True`` appends ``live_rows_ptr`` (clamped to ``[0, rows]``:
    ``< 0`` -> ``0``, ``> rows`` or ``NULL`` -> full bucket ``rows``). On SM120's non-fused N16 route all bucket rows
    are computed from scratch and only stores are limited to ``live_rows`` via epilogue reload; ``*live_rows_ptr`` must
    not change between the quantizer and consuming GEMM.

    The engine runs ``compile_trellis_input_a8_decode_aot`` and ``compile_trellis_linear_a8_decode_prequant_aot``; this
    program, checked against the NumPy reference, is what their tests compare with.
    """
    from b12x.gemm.trellis_linear._fitq_a8_decode import A8D_MAX_ROWS, a8d_scratch_bytes

    if codebook not in FITQ_BITS:
        raise ValueError(f"trellis_linear_fitq_a8_decode requires a FITQ codebook, got {codebook!r}")
    if input_dtype != "bf16":
        raise ValueError("trellis_linear_fitq_a8_decode requires input_dtype='bf16'")
    if max_rows > A8D_MAX_ROWS:
        raise ValueError(f"trellis_linear_fitq_a8_decode supports max_rows <= {A8D_MAX_ROWS}")
    g = geometry(
        input_features, output_features, bits=bits, codebook=codebook,
        sharded_side=sharded_side, rotation_count=rotation_count,
        max_rows=max_rows, groups=1, input_dtype=input_dtype,
    )
    k, n = g["input_features"], g["output_features"]
    payload_bytes = fitq_payload_bytes(k, n, codebook)
    scratch_bytes_cap = a8d_scratch_bytes(max_rows, k, n)
    operands = with_live_rows((
        Operand("rotated_inputs", torch.int64, f"[{rotation_count}]"),
        Operand("payload", torch.uint8, f"[{payload_bytes}]"),
        Operand("input_block_scales", torch.float16, f"[{k//128}]"),
        Operand("scratch", torch.uint8, f"[{scratch_bytes_cap}]", "scratch"),
        Operand("output", torch.float32, f"[rows,{n}]", "out"),
    ), live_rows)
    pointers = _FitqA8DecodePointersLive(g) if live_rows else _FitqA8DecodePointers(g)
    return compile_program(
        pointers, name="trellis_linear_fitq_a8_decode",
        operands=operands, scalars=tuple(Scalar(name) for name in SCALARS),
        key=_linear_key(g, codebook) + ("fitq_a8_decode",) + (("live_rows",) if live_rows else ()), version=2,
        geometry={**g, "activation_precision": "int8_k128", "exact_row_cap": max_rows,
                  "decode_route_thresholds": [], **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: a8d_scratch_bytes(max_rows, k, n)},
        doc=compile_trellis_linear_a8_decode_aot.__doc__,
    )


class _FitqA8DecodeIngressPointers:
    def __init__(self, g):
        from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode
        self.core = Fitq2A8Decode(g["input_features"], g["output_features"], g["codebook"], max_rows=g["max_rows"])

    @cute.jit
    def __call__(self, x: cute.Pointer, suh: cute.Pointer, scratch: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core.call_ingress(cute.make_tensor(x, layout), cute.make_tensor(suh, layout),
                               cute.make_tensor(scratch, layout), rows, cta_limit, stream)


class _FitqA8DecodeIngressPointersLive(_FitqA8DecodeIngressPointers):
    @cute.jit
    def __call__(self, x: cute.Pointer, suh: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core.call_ingress(cute.make_tensor(x, layout), cute.make_tensor(suh, layout),
                               cute.make_tensor(scratch, layout), rows, cta_limit, stream,
                               live_rows_ptr=live_rows_ptr)


class _FitqA8DecodePrequantPointers:
    def __init__(self, g, counter_owner):
        from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode
        self.core = Fitq2A8Decode(
            g["input_features"], g["output_features"], g["codebook"], sharded_side=g["sharded_side"],
            max_rows=g["max_rows"], counters=counter_owner,
        )

    @cute.jit
    def __call__(self, payload: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core.call_prequant(cute.make_tensor(payload, layout), cute.make_tensor(scratch, layout),
                                cute.make_tensor(output, layout), rows, cta_limit, stream)


class _FitqA8DecodePrequantPointersLive(_FitqA8DecodePrequantPointers):
    @cute.jit
    def __call__(self, payload: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: cutlass.Int32, cta_limit: cutlass.Int32,
                 stream: cuda.CUstream):
        layout = cute.make_layout(1, stride=1)
        self.core.call_prequant(cute.make_tensor(payload, layout), cute.make_tensor(scratch, layout),
                                cute.make_tensor(output, layout), rows, cta_limit, stream,
                                live_rows_ptr=live_rows_ptr)


def _a8_decode_geometry(name, input_features, output_features, *, bits, codebook, sharded_side, max_rows,
                        input_dtype):
    from b12x.gemm.trellis_linear._fitq_a8_decode import A8D_MAX_ROWS

    if codebook not in FITQ_BITS:
        raise ValueError(f"{name} requires a FITQ codebook, got {codebook!r}")
    if input_dtype != "bf16":
        raise ValueError(f"{name} requires input_dtype='bf16'")
    if max_rows > A8D_MAX_ROWS:
        raise ValueError(f"{name} supports max_rows <= {A8D_MAX_ROWS}")
    return geometry(
        input_features, output_features, bits=bits, codebook=codebook, sharded_side=sharded_side,
        rotation_count=1, max_rows=max_rows, groups=1, input_dtype=input_dtype,
    )


def compile_trellis_input_a8_decode_aot(*, input_features, output_features, codebook="fitq_plain8", max_rows=64,
                                        live_rows: bool = False):
    """Shared input step of the INT8 decode: ``H128(F32(x) * F32(suh))`` quantised per ``(row, K128)``, one launch.

    Writes the scratch that ``compile_trellis_linear_a8_decode_prequant_aot`` reads, the bytes that ``trellis_input``
    and the quantiser of ``compile_trellis_linear_a8_decode_aot`` leave. It serves every matrix with the same
    ``input_features``, ``max_rows`` and ``suh``. ``output_features`` and ``codebook`` name the one matrix whose
    arrival counters it resets: that matrix's program is the ``counter_owner`` one. ``live_rows=True`` appends
    ``live_rows_ptr``: the bucket ``rows`` picks the launch grid, ``*live_rows_ptr`` is clamped to ``[0, rows]``
    (``< 0`` -> ``0``, ``> rows`` or ``NULL`` -> full bucket ``rows``) and bounds the active rows read and quantised,
    counters are still zeroed on every launch (including ``live == 0``), and ``*live_rows_ptr`` must not change
    between ``ingress`` and the consuming prequant/stacked/output GEMMs.
    """
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes

    name = "trellis_input_fitq_a8_decode"
    g = _a8_decode_geometry(name, input_features, output_features, bits=FITQ_BITS.get(codebook), codebook=codebook,
                            sharded_side=1, max_rows=max_rows, input_dtype="bf16")
    k, n = g["input_features"], g["output_features"]
    scratch_bytes = a8d_scratch_bytes(max_rows, k, n)
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("suh", torch.float16, f"[{k}]"),
        Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "out"),
    ), live_rows)
    pointers = _FitqA8DecodeIngressPointersLive(g) if live_rows else _FitqA8DecodeIngressPointers(g)
    return compile_program(
        pointers, name=name,
        operands=operands, scalars=tuple(Scalar(s) for s in FUSED_SCALARS),
        key=(k, n, codebook, max_rows, "fitq_input_a8_decode") + (("live_rows",) if live_rows else ()), version=1,
        geometry={"input_features": k, "output_features": n, "codebook": codebook, "max_rows": max_rows,
                  "activation_precision": "int8_k128", "exact_row_cap": max_rows,
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: scratch_bytes},
        doc=compile_trellis_input_a8_decode_aot.__doc__,
    )


def compile_trellis_linear_a8_decode_prequant_aot(*, input_features, output_features, bits=8,
                                                  codebook="fitq_plain8", sharded_side=1, max_rows=64,
                                                  input_dtype="bf16", counter_owner=False,
                                                  live_rows: bool = False):
    """The GEMM of ``compile_trellis_linear_a8_decode_aot`` on the scratch of ``compile_trellis_input_a8_decode_aot``.

    Same bits as that program on the same input, at every row count. Launch it with the input step's ``rows``.
    ``counter_owner=False``: any number of launches after one input step of this ``input_features`` and ``max_rows``.
    ``counter_owner=True``: the matrix the input step was compiled for, with the measured routes; one launch after
    each input step, because its cross-CTA route leaves the arrival counters used. ``live_rows=True`` appends
    ``live_rows_ptr``: the bucket ``rows`` picks the route, and ``*live_rows_ptr`` is clamped to ``[0, rows]``
    (``< 0`` -> ``0``, ``> rows`` or ``NULL`` -> full bucket ``rows``). On SM120's N16 route all bucket rows are
    computed from scratch and only stores are limited to ``live_rows`` (padded output rows are untouched; SM121 and
    shared-memory ``"s"`` routes bound both compute and stores). ``*live_rows_ptr`` must not change between
    ``ingress`` and the consuming prequant/stacked/output GEMMs.
    """
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_input_bytes, a8d_scratch_bytes

    name = "trellis_linear_fitq_a8_decode_prequant"
    g = _a8_decode_geometry(name, input_features, output_features, bits=bits, codebook=codebook,
                            sharded_side=sharded_side, max_rows=max_rows, input_dtype=input_dtype)
    k, n = g["input_features"], g["output_features"]
    payload_bytes = fitq_payload_bytes(k, n, codebook)
    # Only the counter owner reaches past the activations, whose size the input step's own N doesn't change.
    scratch_bytes = a8d_scratch_bytes(max_rows, k, n) if counter_owner else a8d_input_bytes(max_rows, k)
    operands = with_live_rows((
        Operand("payload", torch.uint8, f"[{payload_bytes}]"),
        Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "scratch"),
        Operand("output", torch.float32, f"[rows,{n}]", "out"),
    ), live_rows)
    pointers = (_FitqA8DecodePrequantPointersLive(g, counter_owner) if live_rows
                else _FitqA8DecodePrequantPointers(g, counter_owner))
    return compile_program(
        pointers, name=name,
        operands=operands, scalars=tuple(Scalar(s) for s in FUSED_SCALARS),
        key=_linear_key(g, codebook) + ("fitq_a8_decode_prequant", counter_owner) + (("live_rows",) if live_rows else ()),
        version=1,
        geometry={**g, "activation_precision": "int8_k128", "prequant_input": True, "counter_owner": counter_owner,
                  "exact_row_cap": max_rows, "decode_route_thresholds": [],
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: scratch_bytes},
        doc=compile_trellis_linear_a8_decode_prequant_aot.__doc__,
    )


class _FitqA8DecodeStackedPointers2:
    def __init__(self, g, widths, counter_owner, routes):
        from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode
        self.core = Fitq2A8Decode(g["input_features"], g["output_features"], g["codebook"], max_rows=g["max_rows"],
                                  counters=counter_owner, widths=widths, routes=routes)

    @cute.jit
    def launch(self, payloads, scratch: cute.Pointer, output: cute.Pointer, rows: cutlass.Int32,
               cta_limit: cutlass.Int32, stream: cuda.CUstream,
               live_rows_ptr: cute.Pointer | None = None):
        layout = cute.make_layout(1, stride=1)
        self.core.call_prequant(cute.make_tensor(payloads[0], layout), cute.make_tensor(scratch, layout),
                                cute.make_tensor(output, layout), rows, cta_limit, stream, payloads[1:],
                                live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, payload_0: cute.Pointer, payload_1: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
                 rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream):
        self.launch((payload_0, payload_1), scratch, output, rows, cta_limit, stream)


class _FitqA8DecodeStackedPointers2Live(_FitqA8DecodeStackedPointers2):
    @cute.jit
    def __call__(self, payload_0: cute.Pointer, payload_1: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream):
        self.launch((payload_0, payload_1), scratch, output, rows, cta_limit, stream, live_rows_ptr=live_rows_ptr)


class _FitqA8DecodeStackedPointers4(_FitqA8DecodeStackedPointers2):
    @cute.jit
    def __call__(self, payload_0: cute.Pointer, payload_1: cute.Pointer, payload_2: cute.Pointer,
                 payload_3: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer, rows: cutlass.Int32,
                 cta_limit: cutlass.Int32, stream: cuda.CUstream):
        self.launch((payload_0, payload_1, payload_2, payload_3), scratch, output, rows, cta_limit, stream)


class _FitqA8DecodeStackedPointers4Live(_FitqA8DecodeStackedPointers2):
    @cute.jit
    def __call__(self, payload_0: cute.Pointer, payload_1: cute.Pointer, payload_2: cute.Pointer,
                 payload_3: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream):
        self.launch((payload_0, payload_1, payload_2, payload_3), scratch, output, rows, cta_limit, stream,
                    live_rows_ptr=live_rows_ptr)


def compile_trellis_linear_a8_decode_stacked_aot(*, input_features, output_widths, codebook="fitq_plain8", max_rows=64,
                                                 counter_owner=False, routes=None, live_rows: bool = False):
    """``compile_trellis_linear_a8_decode_prequant_aot`` of 2 or 4 matrices that read one input, in one launch.

    ``payload_i`` is matrix ``i``'s own payload, the bytes its single program reads: nothing is stored twice. ``output``
    holds the matrices' F32 rows side by side, ``[rows, sum(output_widths)]``, each with the bits of its single
    program. The matrices share the codebook and the input step's ``suh``; every width is a multiple of 128.
    ``counter_owner=True`` needs an input step compiled for ``sum(output_widths)`` right before each launch.
    ``routes`` replaces the measured routes (sweeps and tests); routes never change the bits. ``live_rows=True``
    appends ``live_rows_ptr``: the bucket ``rows`` picks the route, and ``*live_rows_ptr`` is clamped to ``[0, rows]``
    (``< 0`` -> ``0``, ``> rows`` or ``NULL`` -> full bucket ``rows``). On SM120's N16 route all bucket rows are
    computed from scratch and only stores are limited to ``live_rows`` (padded output rows are untouched; SM121 and
    shared-memory ``"s"`` routes bound both compute and stores). ``*live_rows_ptr`` must not change between
    ``ingress`` and the consuming prequant/stacked/output GEMMs.
    """
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_input_bytes, a8d_scratch_bytes

    name = "trellis_linear_fitq_a8_decode_stacked"
    widths = tuple(int(w) for w in output_widths)
    launches = ({2: _FitqA8DecodeStackedPointers2Live, 4: _FitqA8DecodeStackedPointers4Live} if live_rows
                else {2: _FitqA8DecodeStackedPointers2, 4: _FitqA8DecodeStackedPointers4})
    if len(widths) not in launches:
        raise ValueError(f"{name} stacks 2 or 4 matrices, got {len(widths)}")
    g = _a8_decode_geometry(name, input_features, sum(widths), bits=FITQ_BITS.get(codebook), codebook=codebook,
                            sharded_side=1, max_rows=max_rows, input_dtype="bf16")
    k, n = g["input_features"], g["output_features"]
    launch = launches[len(widths)](g, widths, counter_owner, routes)
    scratch_bytes = a8d_scratch_bytes(max_rows, k, n) if counter_owner else a8d_input_bytes(max_rows, k)
    operands = with_live_rows((
        *(Operand(f"payload_{i}", torch.uint8, f"[{fitq_payload_bytes(k, w, codebook)}]") for i, w in enumerate(widths)),
        Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "scratch"),
        Operand("output", torch.float32, f"[rows,{n}]", "out"),
    ), live_rows)
    return compile_program(
        launch, name=name, operands=operands, scalars=tuple(Scalar(s) for s in FUSED_SCALARS),
        key=_linear_key(g, codebook) + ("fitq_a8_decode_stacked", widths, counter_owner, routes)
        + (("live_rows",) if live_rows else ()), version=1,
        geometry={**g, "output_widths": list(widths), "activation_precision": "int8_k128", "prequant_input": True,
                  "counter_owner": counter_owner, "exact_row_cap": max_rows, "decode_route_thresholds": [],
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: scratch_bytes},
        doc=compile_trellis_linear_a8_decode_stacked_aot.__doc__,
    )
