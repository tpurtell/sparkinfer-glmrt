"""AOT wrapper for SM120 adaptive fused MUL1 dense decode (K=3/4/5/6/8).

Official Duel #898-B R2 winner (``abi_version=16``):

* Covers MUL1 bit-widths ``K in {3, 4, 5, 6, 8}``, ``sharded_side in {1, 2}``
  (including ``FUSED_EGRESS`` BF16 partial output on V4.1 ``side=2`` and
  ``FUSED_RAW`` unrotated FP32 pre-egress ``output_dtype="raw_f32"`` for TP2
  F32 all-reduce followed by post-reduce ``trellis_output``), and ``output_dtype``
  in ``{"bf16", "f32", "raw_f32"}``.
* When ``output_dtype == "raw_f32"``, ``svh`` is omitted from the operand list
  (matching ``trellis_linear_fused`` / ``dense_trellis.rs`` ``FUSED_RAW``), and
  output H128 + ``svh`` are skipped at compile time.
* Strict IEEE-754 bitwise invariance across ``rows in 1..128`` (``exact_row_cap``
  configurable in ``1..128``, default ``128``), both ``exact`` and ``live_rows=True``
  bucketed CUDA graphs, and arbitrary ``cta_limit``.
* Explicit separate scratch planes:
  - ``x_rot``: ``v41_fused_xrot_elems(max_rows, k, pre_rot_thresh) * 2`` B
    (``float16`` for ``mma_mode != "bf16_f32"``, ``bfloat16`` for ``"bf16_f32"``;
    always 2 B/elem).
  - ``partial``: ``v41_fused_partial_floats(max_rows, n, splits, n_warps_lo, n_warps_hi) * 4`` B.
  - ``counters``: ``v41_fused_counter_ints(n, splits, n_warps_lo, n_warps_hi, max_m_split) * 4`` B
    (256-byte padded stride, strictly ``zero_on_create``, never aliased with
    ``partial`` or ``x_rot``; self-reset to zero by the last arriving CTA on every launch).
"""
from __future__ import annotations

from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda

from b12x.gemm.trellis_linear._v41_mul1_fused import (
    FusedMul1Decode,
    default_par_red_thresh,
    default_pre_rot_thresh,
    default_v41_splits,
    v41_fused_counter_ints,
    v41_fused_partial_floats,
    v41_fused_xrot_elems,
)

from ._common import Operand, Scalar, compile_program
from ._live_rows import with_live_rows


ABI_VERSION = 16
V41_MUL1_DECODE_MAX_ROWS = 128
V41_FUSED_SCALARS = ("rows", "cta_limit")


class V41Mul1DecodePolicy(NamedTuple):
    """Static per-shape decode policy (never depends on live row count)."""

    splits: int
    k_granularity: int
    pre_rot_thresh: int
    par_red_thresh: int
    mma_mode: str


# Official Duel #898-B R2 winner static policy table keyed by
# (input_features, output_features, bits, sharded_side, output_dtype).
V41_MUL1_DECODE_POLICY: dict[tuple[int, int, int, int, str], V41Mul1DecodePolicy] = {
    # Backbone K6
    (5120, 129280, 6, 1, "f32"):  V41Mul1DecodePolicy(1,  128, 2,  64, "bf16_f32"),      # v41_head
    (5120, 64640,  6, 1, "f32"):  V41Mul1DecodePolicy(2,  128, 0,  64, "f16_f16_k128"),  # v41_head_tp2
    (1280, 4096,   6, 1, "bf16"): V41Mul1DecodePolicy(10, 128, 32, 4,  "f16_f16_k128"),  # v41_indexer_q_b
    # Backbone K5
    (5120, 1280,   5, 1, "bf16"): V41Mul1DecodePolicy(16, 64,  16, 4,  "f16_f16_k128"),  # v41_q_a_k5
    (5120, 512,    5, 1, "bf16"): V41Mul1DecodePolicy(40, 128, 64, 2,  "f16_f16_k128"),  # v41_kv_k5
    (1280, 32768,  5, 1, "bf16"): V41Mul1DecodePolicy(1,  128, 2,  64, "f16_f16_k128"),  # v41_q_b_k5
    (4096, 1024,   5, 1, "bf16"): V41Mul1DecodePolicy(32, 128, 32, 2,  "f16_f16_k128"),  # v41_o_a_slice_k5
    (8192, 5120,   5, 1, "bf16"): V41Mul1DecodePolicy(8,  128, 2,  1,  "f16_f16_k128"),  # v41_o_b_k5
    (5120, 2304,   5, 1, "bf16"): V41Mul1DecodePolicy(20, 128, 8,  1,  "f16_f16_k128"),  # v41_shared_gate_up_k5
    (5120, 1152,   5, 1, "bf16"): V41Mul1DecodePolicy(40, 128, 32, 2,  "f16_f16_k128"),  # v41_shared_gate_up_tp2_k5
    (2304, 5120,   5, 1, "bf16"): V41Mul1DecodePolicy(9,  128, 8,  2,  "f16_f16_k128"),  # v41_shared_down_k5
    (1152, 5120,   5, 2, "bf16"): V41Mul1DecodePolicy(9,  128, 32, 4,  "f16_f16_k128"),  # v41_shared_down_tp2_k5
    # MTP K4 (MIN 2.9bpw)
    (15360, 5120,  4, 1, "bf16"): V41Mul1DecodePolicy(8,  128, 4,  1,  "f16_f16_k128"),  # v41_mtp_main_proj_k4
    (5120,  1280,  4, 1, "bf16"): V41Mul1DecodePolicy(16, 64,  16, 4,  "f16_f16_k128"),  # v41_mtp_q_a_k4
    (5120,  512,   4, 1, "bf16"): V41Mul1DecodePolicy(40, 128, 64, 2,  "f16_f16_k128"),  # v41_mtp_kv_k4
    (1280,  32768, 4, 1, "bf16"): V41Mul1DecodePolicy(1,  128, 2,  64, "f16_f16_k128"),  # v41_mtp_q_b_k4
    (4096,  1024,  4, 1, "bf16"): V41Mul1DecodePolicy(32, 128, 32, 2,  "f16_f16_k128"),  # v41_mtp_o_a_slice_k4
    (8192,  5120,  4, 1, "bf16"): V41Mul1DecodePolicy(8,  128, 2,  1,  "f16_f16_k128"),  # v41_mtp_o_b_k4
    (5120,  2304,  4, 1, "bf16"): V41Mul1DecodePolicy(20, 128, 8,  1,  "f16_f16_k128"),  # v41_mtp_shared_gate_up_k4
    (2304,  5120,  4, 1, "bf16"): V41Mul1DecodePolicy(9,  128, 8,  2,  "f16_f16_k128"),  # v41_mtp_shared_down_k4
    # MTP K3 (MAX 2xRTX)
    (15360, 5120,  3, 1, "bf16"): V41Mul1DecodePolicy(8,  128, 4,  1,  "f16_f16_k128"),  # v41_mtp_main_proj_k3
    (5120,  1280,  3, 1, "bf16"): V41Mul1DecodePolicy(20, 128, 16, 2,  "f16_f16_k128"),  # v41_mtp_q_a_k3
    (5120,  512,   3, 1, "bf16"): V41Mul1DecodePolicy(40, 128, 64, 2,  "f16_f16_k128"),  # v41_mtp_kv_k3
    (1280,  32768, 3, 1, "bf16"): V41Mul1DecodePolicy(1,  128, 2,  64, "f16_f16_k128"),  # v41_mtp_q_b_k3
    (4096,  1024,  3, 1, "bf16"): V41Mul1DecodePolicy(32, 128, 32, 2,  "f16_f16_k128"),  # v41_mtp_o_a_slice_k3
    (8192,  5120,  3, 1, "bf16"): V41Mul1DecodePolicy(8,  128, 2,  1,  "f16_f16_k128"),  # v41_mtp_o_b_k3
    (5120,  2304,  3, 1, "bf16"): V41Mul1DecodePolicy(20, 128, 8,  1,  "f16_f16_k128"),  # v41_mtp_shared_gate_up_k3
    (2304,  5120,  3, 1, "bf16"): V41Mul1DecodePolicy(9,  128, 8,  2,  "f16_f16_k128"),  # v41_mtp_shared_down_k3
}


def v41_mul1_decode_policy(
    input_features: int,
    output_features: int,
    bits: int,
    sharded_side: int = 1,
    output_dtype: str = "bf16",
) -> V41Mul1DecodePolicy:
    """Return the static SM120 decode policy for a V4.1 MUL1 projection."""
    k, n, b, side = int(input_features), int(output_features), int(bits), int(sharded_side)
    odt = str(output_dtype)
    policy = V41_MUL1_DECODE_POLICY.get((k, n, b, side, odt))
    if policy is not None:
        return policy
    splits = default_v41_splits(k, n, b, side)
    return V41Mul1DecodePolicy(
        splits=splits,
        k_granularity=128,
        pre_rot_thresh=default_pre_rot_thresh(n),
        par_red_thresh=default_par_red_thresh(n, splits),
        mma_mode="f16_f16_k128",
    )


def v41_mul1_decode_scratch_bytes(
    *,
    input_features: int,
    output_features: int,
    bits: int,
    sharded_side: int = 1,
    output_dtype: str = "bf16",
    max_rows: int = V41_MUL1_DECODE_MAX_ROWS,
    splits: int | None = None,
    pre_rot_thresh: int | None = None,
    par_red_thresh: int | None = None,
    n_warps_lo: int = 8,
    n_warps_hi: int = 8,
    m_split_32: int = 1,
    m_split_64: int = 1,
) -> dict[str, int]:
    """Exact byte sizes of ``x_rot``, ``partial``, and ``counters`` (pure Python)."""
    k, n, b, side, cap = (
        int(input_features),
        int(output_features),
        int(bits),
        int(sharded_side),
        int(max_rows),
    )
    odt = str(output_dtype)
    if b not in (3, 4, 5, 6, 8):
        raise ValueError(f"bits must be in (3, 4, 5, 6, 8), got {b}")
    if side not in (1, 2):
        raise ValueError(f"sharded_side must be 1 or 2, got {side}")
    if odt not in ("bf16", "f32", "raw_f32"):
        raise ValueError(f"output_dtype must be 'bf16', 'f32', or 'raw_f32', got {odt!r}")
    if not (1 <= cap <= V41_MUL1_DECODE_MAX_ROWS):
        raise ValueError(f"max_rows must be in 1..{V41_MUL1_DECODE_MAX_ROWS}, got {cap}")
    in_table = (k, n, b, side, odt) in V41_MUL1_DECODE_POLICY
    policy = v41_mul1_decode_policy(k, n, b, side, odt)
    s = policy.splits if splits is None else int(splits)
    prt = policy.pre_rot_thresh if pre_rot_thresh is None else int(pre_rot_thresh)
    if par_red_thresh is None:
        rth = policy.par_red_thresh if (in_table and s == policy.splits) else default_par_red_thresh(n, s)
    else:
        rth = int(par_red_thresh)
    max_ms = max(1, int(m_split_32), int(m_split_64), 2 if (cap > 64 and rth >= 65) else 1)
    return {
        "x_rot": v41_fused_xrot_elems(cap, k, prt) * 2,
        "partial": v41_fused_partial_floats(cap, n, s, int(n_warps_lo), int(n_warps_hi)) * 4,
        "counters": v41_fused_counter_ints(n, s, int(n_warps_lo), int(n_warps_hi), max_ms) * 4,
    }


def _make_core(g: dict) -> FusedMul1Decode:
    return FusedMul1Decode(
        k=g["input_features"],
        n=g["output_features"],
        bits=g["bits"],
        sharded_side=g["sharded_side"],
        output_dtype=g["output_dtype"],
        max_rows=g["max_rows"],
        n_warps_lo=g["n_warps_lo"],
        n_warps_hi=g["n_warps_hi"],
        nw_switch=g["nw_switch"],
        splits=g["splits"],
        use_v2=g["use_v2"],
        pre_rot_thresh=g["pre_rot_thresh"],
        par_red_thresh=g["par_red_thresh"],
        mma_mode=g["mma_mode"],
        red_1w_thresh=g["red_1w_thresh"],
        m_split_32=g["m_split_32"],
        m_split_64=g["m_split_64"],
        s_live_16=g["s_live_16"],
        s_live_32=g["s_live_32"],
        s_live_64=g["s_live_64"],
        k_granularity=g["k_granularity"],
    )


class _V41FusedPointers:
    def __init__(self, g: dict):
        self.core = _make_core(g)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        suh: cute.Pointer,
        x_rot: cute.Pointer,
        payload: cute.Pointer,
        svh: cute.Pointer,
        partial: cute.Pointer,
        counters: cute.Pointer,
        output: cute.Pointer,
        rows: cutlass.Int32,
        cta_limit: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        lay = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, lay),
            cute.make_tensor(suh, lay),
            cute.make_tensor(x_rot, lay),
            cute.make_tensor(payload, lay),
            cute.make_tensor(svh, lay),
            cute.make_tensor(partial, lay),
            cute.make_tensor(counters, lay),
            cute.make_tensor(output, lay),
            rows,
            cta_limit,
            stream,
        )


class _V41FusedPointersLive:
    def __init__(self, g: dict):
        self.core = _make_core(g)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        suh: cute.Pointer,
        x_rot: cute.Pointer,
        payload: cute.Pointer,
        svh: cute.Pointer,
        partial: cute.Pointer,
        counters: cute.Pointer,
        output: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: cutlass.Int32,
        cta_limit: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        lay = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, lay),
            cute.make_tensor(suh, lay),
            cute.make_tensor(x_rot, lay),
            cute.make_tensor(payload, lay),
            cute.make_tensor(svh, lay),
            cute.make_tensor(partial, lay),
            cute.make_tensor(counters, lay),
            cute.make_tensor(output, lay),
            rows,
            cta_limit,
            stream,
            live_rows_ptr=live_rows_ptr,
        )


class _V41FusedRawPointers:
    """Fused MUL1 decode with ``output_dtype == 'raw_f32'`` (no ``svh`` operand)."""

    def __init__(self, g: dict):
        self.core = _make_core(g)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        suh: cute.Pointer,
        x_rot: cute.Pointer,
        payload: cute.Pointer,
        partial: cute.Pointer,
        counters: cute.Pointer,
        output: cute.Pointer,
        rows: cutlass.Int32,
        cta_limit: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        lay = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, lay),
            cute.make_tensor(suh, lay),
            cute.make_tensor(x_rot, lay),
            cute.make_tensor(payload, lay),
            cute.make_tensor(suh, lay),  # constexpr-unused when output_dtype == "raw_f32"
            cute.make_tensor(partial, lay),
            cute.make_tensor(counters, lay),
            cute.make_tensor(output, lay),
            rows,
            cta_limit,
            stream,
        )


class _V41FusedRawPointersLive:
    """Live-row variant of :class:`_V41FusedRawPointers` (no ``svh`` operand)."""

    def __init__(self, g: dict):
        self.core = _make_core(g)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        suh: cute.Pointer,
        x_rot: cute.Pointer,
        payload: cute.Pointer,
        partial: cute.Pointer,
        counters: cute.Pointer,
        output: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: cutlass.Int32,
        cta_limit: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        lay = cute.make_layout(1, stride=1)
        self.core(
            cute.make_tensor(x, lay),
            cute.make_tensor(suh, lay),
            cute.make_tensor(x_rot, lay),
            cute.make_tensor(payload, lay),
            cute.make_tensor(suh, lay),  # constexpr-unused when output_dtype == "raw_f32"
            cute.make_tensor(partial, lay),
            cute.make_tensor(counters, lay),
            cute.make_tensor(output, lay),
            rows,
            cta_limit,
            stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_v41_mul1_fused_aot(
    *,
    input_features: int,
    output_features: int,
    bits: int,
    sharded_side: int = 1,
    output_dtype: str = "bf16",
    max_rows: int = V41_MUL1_DECODE_MAX_ROWS,
    live_rows: bool = False,
    n_warps_lo: int = 8,
    n_warps_hi: int = 8,
    nw_switch: int = 0,
    splits: int | None = None,
    use_v2: bool | None = None,
    pre_rot_thresh: int | None = None,
    par_red_thresh: int | None = None,
    mma_mode: str | None = None,
    red_1w_thresh: int = 999999,
    m_split_32: int = 1,
    m_split_64: int = 1,
    s_live_16: int = 0,
    s_live_32: int = 0,
    s_live_64: int = 0,
    k_granularity: int | None = None,
):
    """Compile an adaptive fused SM120 V4.1 MUL1 decode AOT program (ABI v16).

    When ``splits``, ``k_granularity``, ``pre_rot_thresh``, ``par_red_thresh``, or
    ``mma_mode`` are omitted, they resolve from :func:`v41_mul1_decode_policy`.
    """
    k = int(input_features)
    n = int(output_features)
    b = int(bits)
    side = int(sharded_side)
    odt = str(output_dtype)
    cap = int(max_rows)
    if b not in (3, 4, 5, 6, 8):
        raise ValueError(f"bits must be in (3, 4, 5, 6, 8), got {b}")
    if side not in (1, 2):
        raise ValueError(f"sharded_side must be 1 or 2, got {side}")
    if odt not in ("bf16", "f32", "raw_f32"):
        raise ValueError(f"output_dtype must be 'bf16', 'f32', or 'raw_f32', got {odt!r}")
    if not (1 <= cap <= V41_MUL1_DECODE_MAX_ROWS):
        raise ValueError(f"max_rows must be in 1..{V41_MUL1_DECODE_MAX_ROWS}, got {cap}")
    nw_lo = int(n_warps_lo)
    nw_hi = int(n_warps_hi)
    nws = int(nw_switch)
    in_table = (k, n, b, side, odt) in V41_MUL1_DECODE_POLICY
    policy = v41_mul1_decode_policy(k, n, b, side, odt)
    s = policy.splits if splits is None else int(splits)
    kg = policy.k_granularity if k_granularity is None else int(k_granularity)
    v2 = False if use_v2 is None else bool(use_v2)
    prt = policy.pre_rot_thresh if pre_rot_thresh is None else int(pre_rot_thresh)
    if par_red_thresh is None:
        rth = policy.par_red_thresh if (in_table and s == policy.splits) else default_par_red_thresh(n, s)
    else:
        rth = int(par_red_thresh)
    mm = policy.mma_mode if mma_mode is None else str(mma_mode)
    ms32 = int(m_split_32)
    ms64 = int(m_split_64)
    max_ms = max(1, ms32, ms64, 2 if (cap > 64 and rth >= 65) else 1)

    g = dict(
        abi_version=ABI_VERSION,
        v41_mul1_fused=True,
        input_features=k,
        output_features=n,
        bits=b,
        codebook="mul1",
        sharded_side=side,
        output_dtype=odt,
        max_rows=cap,
        n_warps_lo=nw_lo,
        n_warps_hi=nw_hi,
        nw_switch=nws,
        splits=s,
        use_v2=v2,
        pre_rot_thresh=prt,
        par_red_thresh=rth,
        mma_mode=mm,
        red_1w_thresh=int(red_1w_thresh),
        m_split_32=ms32,
        m_split_64=ms64,
        s_live_16=int(s_live_16),
        s_live_32=int(s_live_32),
        s_live_64=int(s_live_64),
        k_granularity=kg,
    )
    payload_bytes = k * n * b // 8
    xrot_elems = v41_fused_xrot_elems(cap, k, prt)
    partial_elems = v41_fused_partial_floats(cap, n, s, nw_lo, nw_hi)
    counter_elems = v41_fused_counter_ints(n, s, nw_lo, nw_hi, max_ms)
    out_dt = torch.bfloat16 if odt == "bf16" else torch.float32
    xrot_dt = torch.float16 if mm != "bf16_f32" else torch.bfloat16
    xrot_dtype_name = "float16" if xrot_dt == torch.float16 else "bfloat16"

    if odt == "raw_f32":
        operands = with_live_rows(
            (
                Operand("x", torch.bfloat16, f"[rows,{k}]"),
                Operand("suh", torch.float16, f"[{k}]"),
                Operand("x_rot", xrot_dt, f"[{xrot_elems}]", "scratch"),
                Operand("payload", torch.uint8, f"[{payload_bytes}]"),
                Operand("partial", torch.float32, f"[{partial_elems}]", "scratch"),
                Operand("counters", torch.int32, f"[{counter_elems}]", "scratch"),
                Operand("output", out_dt, f"[rows,{n}]", "out"),
            ),
            live_rows,
        )
        pointers = _V41FusedRawPointersLive(g) if live_rows else _V41FusedRawPointers(g)
    else:
        operands = with_live_rows(
            (
                Operand("x", torch.bfloat16, f"[rows,{k}]"),
                Operand("suh", torch.float16, f"[{k}]"),
                Operand("x_rot", xrot_dt, f"[{xrot_elems}]", "scratch"),
                Operand("payload", torch.uint8, f"[{payload_bytes}]"),
                Operand("svh", torch.float16, f"[{n}]"),
                Operand("partial", torch.float32, f"[{partial_elems}]", "scratch"),
                Operand("counters", torch.int32, f"[{counter_elems}]", "scratch"),
                Operand("output", out_dt, f"[rows,{n}]", "out"),
            ),
            live_rows,
        )
        pointers = _V41FusedPointersLive(g) if live_rows else _V41FusedPointers(g)
    return compile_program(
        pointers,
        name="v41_mul1_fused_decode",
        operands=operands,
        scalars=tuple(Scalar(name) for name in V41_FUSED_SCALARS),
        key=tuple(g.values()) + (("live_rows",) if live_rows else ()),
        version=ABI_VERSION,
        geometry={
            **g,
            "x_rot_dtype": xrot_dtype_name,
            "counters_zero_on_create": True,
            "exact_row_cap": cap,
            "decode_route_thresholds": [],
            "neighbour_fusion": None,
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={
            "x_rot": lambda _rows: xrot_elems * 2,
            "partial": lambda _rows: partial_elems * 4,
            "counters": lambda _rows: counter_elems * 4,
        },
        doc=__doc__,
    )
