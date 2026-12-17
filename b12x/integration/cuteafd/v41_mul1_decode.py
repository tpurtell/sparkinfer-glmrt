"""AOT wrapper for SM120 adaptive fused V4.1 MUL1 dense decode (K=3/4/5/6)."""
from __future__ import annotations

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


V41_FUSED_SCALARS = ("rows", "cta_limit")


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


def compile_v41_mul1_fused_aot(
    *,
    input_features: int,
    output_features: int,
    bits: int,
    sharded_side: int = 1,
    output_dtype: str = "bf16",
    max_rows: int = 64,
    live_rows: bool = False,
    n_warps_lo: int = 8,
    n_warps_hi: int = 8,
    nw_switch: int = 0,
    splits: int | None = None,
    use_v2: bool | None = None,
    pre_rot_thresh: int | None = None,
    par_red_thresh: int | None = None,
    mma_mode: str = "f16_f16_k128",
    red_1w_thresh: int = 999999,
    m_split_32: int = 1,
    m_split_64: int = 1,
    s_live_16: int = 0,
    s_live_32: int = 0,
    s_live_64: int = 0,
    k_granularity: int = 128,
):
    """Compile an adaptive fused SM120 V4.1 MUL1 decode AOT program."""
    k = int(input_features)
    n = int(output_features)
    b = int(bits)
    side = int(sharded_side)
    cap = int(max_rows)
    nw_lo = int(n_warps_lo)
    nw_hi = int(n_warps_hi)
    nws = int(nw_switch)
    s = default_v41_splits(k, n, b, side) if splits is None else int(splits)
    v2 = False if use_v2 is None else bool(use_v2)
    prt = default_pre_rot_thresh(n) if pre_rot_thresh is None else int(pre_rot_thresh)
    rth = default_par_red_thresh(n, s) if par_red_thresh is None else int(par_red_thresh)
    ms32 = int(m_split_32)
    ms64 = int(m_split_64)
    max_ms = max(1, ms32, ms64)

    g = dict(
        abi_version=16,
        v41_mul1_fused=True,
        input_features=k,
        output_features=n,
        bits=b,
        codebook="mul1",
        sharded_side=side,
        output_dtype=output_dtype,
        max_rows=cap,
        n_warps_lo=nw_lo,
        n_warps_hi=nw_hi,
        nw_switch=nws,
        splits=s,
        use_v2=v2,
        pre_rot_thresh=prt,
        par_red_thresh=rth,
        mma_mode=str(mma_mode),
        red_1w_thresh=int(red_1w_thresh),
        m_split_32=ms32,
        m_split_64=ms64,
        s_live_16=int(s_live_16),
        s_live_32=int(s_live_32),
        s_live_64=int(s_live_64),
        k_granularity=int(k_granularity),
    )
    payload_bytes = k * n * b // 8
    xrot_elems = v41_fused_xrot_elems(cap, k, prt)
    partial_elems = v41_fused_partial_floats(cap, n, s, nw_lo, nw_hi)
    counter_elems = v41_fused_counter_ints(n, s, nw_lo, nw_hi, max_ms)
    out_dt = torch.bfloat16 if output_dtype == "bf16" else torch.float32
    xrot_dt = torch.float16 if str(mma_mode) != "bf16_f32" else torch.bfloat16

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
        version=16,
        geometry={
            **g,
            "exact_row_cap": cap,
            "decode_route_thresholds": [],
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={
            "x_rot": lambda _rows: xrot_elems * 2,
            "partial": lambda _rows: partial_elems * 4,
            "counters": lambda _rows: counter_elems * 4,
        },
        doc=__doc__,
    )
