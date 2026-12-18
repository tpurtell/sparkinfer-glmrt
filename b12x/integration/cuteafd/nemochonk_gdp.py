"""Native AOT Mistral 5 NemoChonk Rank-3 Householder GDP programs (``nemochonk_gdp``).

Supports both **Nano** (``H=24``, ``D=3072``, ``decay_lower_bound=None``) and
**Flash** (``H=40``, ``D=5632``, ``decay_lower_bound=-20.0``) geometries with
native, unpadded ``dk=128, dv=64`` FP32 3-update serial recurrence shared
across decode, speculative verify replay, and baseline prefill.

All GDP projection weights in NemoChonk checkpoints are BF16:
- ``P = H * 772`` in-projection rows: ``cat([wq, wk, wv, wo_gate, w_decay, w_beta], dim=0)``
- ``C = H * 704`` short-conv channels: ``[q (H*128) | k (H*3*128) | v (H*3*64)]``
- ``V = H * 64`` output / gate width (``o_norm.weight`` is per-head ``[H * 64]``)

``compile_nemochonk_gdp_aot(g, max_rows=R)`` (full GDP layer)::

    x          bf16 [rows,D]             in   wide-residual read + RMSNorm input
    w_in       bf16 [P,D]                in   cat(wq, wk, wv, wo_gate, w_decay, w_beta)
    conv_w     f32  [C,4]                in   cat(q_conv1d, k_conv1d, v_conv1d)
    a_log      f32  [H]                  in   decay.A_log
    dt_bias    f32  [H]                  in   decay.dt_bias
    norm_w     bf16 [H*64]               in   o_norm.weight (per-head!)
    w_out      bf16 [D,H*64]             in   wo.weight
    conv_state bf16 [slots,3,C]          inout last 3 pre-conv [q|k|v] rows per seq
    state      f32  [slots,H,64,128]     inout unpadded FP32 recurrent state per seq
    slots      i32  [rows]               in   state slot per row (<0: zero state, not stored)
    seq_first  i32  [rows]               in   first step row of each row's sequence
    out        bf16 [rows,D]             out  GDP layer output (before wide-residual write)
    replay     f32  [replay_bytes / 4]   out  decode capacities only (spec != 0)
    scratch    u8   gdp_scratch_bytes(g, rows)
    live_rows_ptr i32 [1]                in   live_rows=True decode capacities only
    rows       int32
    spec       int32                     decode capacities only: nonzero leaves (conv_state, S)
                                         immutable and records replay inputs for gdp_commit

``compile_nemochonk_gdp_core_aot(g, max_rows=R)`` (projection-free GDP core:
conv1d + SiLU, 3-update Householder recurrence, ``RMSNormGated(norm_before_gate=False)``)::

    mixed_qkv   bf16 [rows,C]            in   raw pre-conv [q | k | v]
    gate        bf16 [rows,H*64]         in   wo_gate(x)
    decay       bf16 [rows,H]            in   w_decay(x)
    beta_logits bf16 [rows,H*3]          in   w_beta(x)
    conv_w      f32  [C,4]               in
    a_log       f32  [H]                 in
    dt_bias     f32  [H]                 in
    norm_w      bf16 [H*64]              in   o_norm.weight
    conv_state  bf16 [slots,3,C]         inout
    state       f32  [slots,H,64,128]    inout
    slots       i32  [rows]              in
    seq_first   i32  [rows]              in
    out         bf16 [rows,H*64]         out  gated & normed output (ready for wo)
    replay      f32  [replay_bytes / 4]  out  decode capacities only
    scratch     u8   gdp_core_scratch_bytes(g, rows)
    live_rows_ptr i32 [1]                in   live_rows=True decode capacities only
    rows        int32
    spec        int32                    decode capacities only

``compile_nemochonk_gdp_commit_aot(g, replay_rows=R)`` applies each sequence's
accepted prefix ``0..keep`` from ``replay`` onto committed ``(state, conv_state)``
across all GDP layers in parallel, matching serial decode bit-for-bit.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Int32, Int64

from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection
from ._common import (
    NEMOCHONK_NANO,
    AotProgram,
    NemoChonkGeometry,
    Operand,
    Scalar,
    compile_program,
)
from ._live_rows import with_live_rows
from ._nemochonk_gdp_kernels import (
    GDP_K_DIM,
    GDP_V_DIM,
    REPLAY_ROWS,
    NemoChonkGdpCommit,
    NemoChonkGdpConv,
    NemoChonkGdpConvCommit,
    NemoChonkGdpConvState,
    NemoChonkGdpGatedNorm,
    NemoChonkGdpRecurrent,
    gdp_replay_layout,
)

__all__ = [
    "compile_nemochonk_gdp_aot",
    "compile_nemochonk_gdp_commit_aot",
    "compile_nemochonk_gdp_core_aot",
    "gdp_core_scratch_bytes",
    "gdp_replay_layout",
    "gdp_scratch_bytes",
]

_ALIGN = 1024


def _align(value: int) -> int:
    return (int(value) + _ALIGN - 1) // _ALIGN * _ALIGN


@cute.jit
def _align_i64(value: Int64) -> Int64:
    return (value + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)


def _ptr(dtype, address: Int64, align: int = 16):
    return cute.make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)


def gdp_scratch_bytes(g: NemoChonkGeometry, rows: int) -> int:
    """Scratch bytes for full GDP layer: ``proj [rows, P]``, ``qkv [rows, C]``,
    ``o [rows, V]``, ``y [rows, V]`` (all BF16, each 1024-byte aligned)."""
    rows = max(int(rows), 1)
    return (
        _align(rows * g.gdp_in_width * 2)
        + _align(rows * g.gdp_conv_width * 2)
        + 2 * _align(rows * g.gdp_value_width * 2)
    )


def gdp_core_scratch_bytes(g: NemoChonkGeometry, rows: int) -> int:
    """Scratch bytes for projection-free GDP core: ``qkv [rows, C]`` and
    ``o [rows, V]`` (BF16, each 1024-byte aligned)."""
    rows = max(int(rows), 1)
    return _align(rows * g.gdp_conv_width * 2) + _align(rows * g.gdp_value_width * 2)


class _GdpFull:
    """Full NemoChonk GDP layer (BF16 in/out projections + conv + 3-update recurrence + gated norm)."""

    def __init__(self, g: NemoChonkGeometry, *, spec: bool, replay_rows: int):
        self.g = g
        self.spec = bool(spec)
        self.replay_rows = int(replay_rows)
        c, v, p = g.gdp_conv_width, g.gdp_value_width, g.gdp_in_width
        self.c, self.v, self.p = c, v, p
        self.in_proj = TmaBf16Projection(p, g.hidden)
        self.o_proj = TmaBf16Projection(g.hidden, v)
        self.conv = NemoChonkGdpConv(channels=c, proj_width=p)
        self.conv_state = NemoChonkGdpConvState(channels=c, proj_width=p)
        self.recurrent = NemoChonkGdpRecurrent(
            heads=g.gdp_heads,
            decay_stride=p,
            beta_stride=p,
            decay_lower_bound=g.decay_lower_bound,
            l2_eps=g.l2_eps,
            replay_rows=self.replay_rows,
        )
        self.norm = NemoChonkGdpGatedNorm(heads=g.gdp_heads, eps=g.norm_eps, gate_stride=p)
        self.replay = gdp_replay_layout(g.gdp_heads, c, self.replay_rows)

    def key(self) -> tuple:
        return (self.in_proj.key(), self.o_proj.key(), self.g, self.spec, self.replay_rows)

    @cute.jit
    def body(
        self,
        x: cute.Pointer,
        w_in: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        norm_w: cute.Pointer,
        w_out: cute.Pointer,
        conv_state: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            c, v, p = self.c, self.v, self.p
            m = Int64(rows)
            base = Int64(scratch.toint())
            qkv_off = base + _align_i64(m * Int64(p * 2))
            o_off = qkv_off + _align_i64(m * Int64(c * 2))
            y_off = o_off + _align_i64(m * Int64(v * 2))
            proj = _ptr(BFloat16, base)
            self.in_proj(x, w_in, proj, rows, stream, live_rows_ptr=live_rows_ptr)
            self.conv._launch(
                proj, conv_w, conv_state, slots, seq_first, _ptr(BFloat16, qkv_off), rows, stream,
                live_rows_ptr=live_rows_ptr,
            )
            self.conv_state._launch(
                proj,
                conv_state,
                slots,
                seq_first,
                _ptr(BFloat16, Int64(replay.toint()) + Int64(self.replay["proj"])),
                spec,
                rows,
                stream,
                live_rows_ptr=live_rows_ptr,
            )
            gate = _ptr(BFloat16, base + Int64(c * 2))
            decay_raw = _ptr(BFloat16, base + Int64((c + v) * 2), 2)
            beta_raw = _ptr(BFloat16, base + Int64((c + v + self.g.gdp_heads) * 2), 2)
            self.recurrent._launch(
                _ptr(BFloat16, qkv_off),
                decay_raw,
                beta_raw,
                a_log,
                dt_bias,
                state,
                slots,
                seq_first,
                _ptr(BFloat16, o_off),
                replay,
                spec,
                rows,
                stream,
                live_rows_ptr=live_rows_ptr,
            )
            self.norm._launch(
                _ptr(BFloat16, o_off), gate, norm_w, _ptr(BFloat16, y_off), rows, stream,
                live_rows_ptr=live_rows_ptr,
            )
            self.o_proj(_ptr(BFloat16, y_off), w_out, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_in: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        norm_w: cute.Pointer,
        w_out: cute.Pointer,
        conv_state: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.body(
            x, w_in, conv_w, a_log, dt_bias, norm_w, w_out, conv_state, state, slots, seq_first,
            out, state, scratch, rows, Int32(0), stream,
        )


class _GdpFullSpec(_GdpFull):
    """Decode-capacity full GDP layer with speculative replay record."""

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_in: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        norm_w: cute.Pointer,
        w_out: cute.Pointer,
        conv_state: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
    ):
        self.body(
            x, w_in, conv_w, a_log, dt_bias, norm_w, w_out, conv_state, state, slots, seq_first,
            out, replay, scratch, rows, spec, stream,
        )


class _GdpFullSpecLive:
    def __init__(self, inner: _GdpFullSpec):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_in: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        norm_w: cute.Pointer,
        w_out: cute.Pointer,
        conv_state: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
    ):
        self.inner.body(
            x, w_in, conv_w, a_log, dt_bias, norm_w, w_out, conv_state, state, slots, seq_first,
            out, replay, scratch, rows, spec, stream, live_rows_ptr=live_rows_ptr,
        )


class _GdpCore:
    """Projection-free NemoChonk GDP core (conv + conv_state + 3-update recurrence + gated norm)."""

    def __init__(self, g: NemoChonkGeometry, *, spec: bool, replay_rows: int):
        self.g = g
        self.spec = bool(spec)
        self.replay_rows = int(replay_rows)
        c, v = g.gdp_conv_width, g.gdp_value_width
        self.c, self.v = c, v
        self.conv = NemoChonkGdpConv(channels=c, proj_width=c)
        self.conv_state = NemoChonkGdpConvState(channels=c, proj_width=c)
        self.recurrent = NemoChonkGdpRecurrent(
            heads=g.gdp_heads,
            decay_stride=g.gdp_heads,
            beta_stride=g.gdp_beta_width,
            decay_lower_bound=g.decay_lower_bound,
            l2_eps=g.l2_eps,
            replay_rows=self.replay_rows,
        )
        self.norm = NemoChonkGdpGatedNorm(heads=g.gdp_heads, eps=g.norm_eps, gate_stride=v)
        self.replay = gdp_replay_layout(g.gdp_heads, c, self.replay_rows)

    def key(self) -> tuple:
        return (self.g, self.spec, self.replay_rows)

    @cute.jit
    def body(
        self,
        mixed_qkv: cute.Pointer,
        gate: cute.Pointer,
        decay_raw: cute.Pointer,
        beta_raw: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        norm_w: cute.Pointer,
        conv_state: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            c = self.c
            m = Int64(rows)
            base = Int64(scratch.toint())
            o_off = base + _align_i64(m * Int64(c * 2))
            self.conv._launch(
                mixed_qkv, conv_w, conv_state, slots, seq_first, _ptr(BFloat16, base), rows, stream,
                live_rows_ptr=live_rows_ptr,
            )
            self.conv_state._launch(
                mixed_qkv,
                conv_state,
                slots,
                seq_first,
                _ptr(BFloat16, Int64(replay.toint()) + Int64(self.replay["proj"])),
                spec,
                rows,
                stream,
                live_rows_ptr=live_rows_ptr,
            )
            self.recurrent._launch(
                _ptr(BFloat16, base),
                decay_raw,
                beta_raw,
                a_log,
                dt_bias,
                state,
                slots,
                seq_first,
                _ptr(BFloat16, o_off),
                replay,
                spec,
                rows,
                stream,
                live_rows_ptr=live_rows_ptr,
            )
            self.norm._launch(
                _ptr(BFloat16, o_off), gate, norm_w, out, rows, stream, live_rows_ptr=live_rows_ptr,
            )

    @cute.jit
    def __call__(
        self,
        mixed_qkv: cute.Pointer,
        gate: cute.Pointer,
        decay: cute.Pointer,
        beta_logits: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        norm_w: cute.Pointer,
        conv_state: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.body(
            mixed_qkv, gate, decay, beta_logits, conv_w, a_log, dt_bias, norm_w, conv_state, state,
            slots, seq_first, out, state, scratch, rows, Int32(0), stream,
        )


class _GdpCoreSpec(_GdpCore):
    """Decode-capacity projection-free GDP core with speculative replay record."""

    @cute.jit
    def __call__(
        self,
        mixed_qkv: cute.Pointer,
        gate: cute.Pointer,
        decay: cute.Pointer,
        beta_logits: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        norm_w: cute.Pointer,
        conv_state: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
    ):
        self.body(
            mixed_qkv, gate, decay, beta_logits, conv_w, a_log, dt_bias, norm_w, conv_state, state,
            slots, seq_first, out, replay, scratch, rows, spec, stream,
        )


class _GdpCoreSpecLive:
    def __init__(self, inner: _GdpCoreSpec):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        mixed_qkv: cute.Pointer,
        gate: cute.Pointer,
        decay: cute.Pointer,
        beta_logits: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        norm_w: cute.Pointer,
        conv_state: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
    ):
        self.inner.body(
            mixed_qkv, gate, decay, beta_logits, conv_w, a_log, dt_bias, norm_w, conv_state, state,
            slots, seq_first, out, replay, scratch, rows, spec, stream, live_rows_ptr=live_rows_ptr,
        )


def _validate_gdp_scalars(max_rows: int, spec: bool, replay_rows: int):
    def _validate(scalars):
        rows = int(scalars[0])
        if rows < 0 or rows > max_rows:
            raise ValueError(f"rows={rows} outside [0, {max_rows}]")
        if spec:
            spec_flag = int(scalars[1])
            if spec_flag != 0 and rows > replay_rows:
                raise ValueError(f"spec rows={rows} exceeds replay_rows={replay_rows}")

    return _validate


def compile_nemochonk_gdp_aot(
    g: NemoChonkGeometry = NEMOCHONK_NANO,
    *,
    max_rows: int,
    decode: bool | None = None,
    norm_dtype: torch.dtype = torch.bfloat16,
    live_rows: bool = False,
) -> AotProgram:
    """Compile one full NemoChonk GDP layer for ``rows <= max_rows``."""
    if norm_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("GDP norm weights must be native BF16 or FP32")
    max_rows = int(max_rows)
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    spec = (max_rows <= REPLAY_ROWS) if decode is None else bool(decode)
    if live_rows and not spec:
        raise ValueError("live_rows is supported only for decode nemochonk_gdp programs")
    replay_rows = max(max_rows, REPLAY_ROWS) if spec else REPLAY_ROWS
    launch = (_GdpFullSpec if spec else _GdpFull)(g, spec=spec, replay_rows=replay_rows)
    program_launch = _GdpFullSpecLive(launch) if live_rows else launch
    record = launch.replay["bytes"]
    h, c, v, p, heads = g.hidden, g.gdp_conv_width, g.gdp_value_width, g.gdp_in_width, g.gdp_heads
    operands = with_live_rows(
        (
            Operand("x", torch.bfloat16, f"[rows,{h}]"),
            Operand("w_in", torch.bfloat16, f"[{p},{h}]", note="cat(wq, wk, wv, wo_gate, w_decay, w_beta)"),
            Operand("conv_w", torch.float32, f"[{c},4]", align=4),
            Operand("a_log", torch.float32, f"[{heads}]", align=4),
            Operand("dt_bias", torch.float32, f"[{heads}]", align=4),
            Operand("norm_w", norm_dtype, f"[{v}]"),
            Operand("w_out", torch.bfloat16, f"[{h},{v}]"),
            Operand("conv_state", torch.bfloat16, f"[slots,3,{c}]", "inout", align=2),
            Operand("state", torch.float32, f"[slots,{heads},{GDP_V_DIM},{GDP_K_DIM}]", "inout"),
            Operand("slots", torch.int32, "[rows]", align=4),
            Operand("seq_first", torch.int32, "[rows]", align=4),
            Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
            *(
                (
                    Operand(
                        "replay",
                        torch.float32,
                        f"[{record // 4}]",
                        "out",
                        note="speculative replay record (gdp_replay_layout)",
                    ),
                )
                if spec
                else ()
            ),
            Operand("scratch", torch.uint8, "[gdp_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    return compile_program(
        program_launch,
        name=f"{g.name}_gdp",
        operands=operands,
        scalars=(Scalar("rows"), Scalar("spec")) if spec else (Scalar("rows"),),
        key=(launch.key(),)
        + (() if norm_dtype == torch.bfloat16 else (str(norm_dtype),))
        + (("live_rows",) if live_rows else ()),
        geometry={
            "hidden": h,
            "heads": heads,
            "k_dim": GDP_K_DIM,
            "v_dim": GDP_V_DIM,
            "householder": g.gdp_householder,
            "conv_kernel": g.conv_kernel,
            "conv_width": c,
            "in_width": p,
            "max_rows": max_rows,
            "decay_lower_bound": g.decay_lower_bound,
            "norm_eps": g.norm_eps,
            "l2_eps": g.l2_eps,
            "replay_rows": replay_rows if spec else None,
            "replay_bytes": record if spec else None,
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={"scratch": lambda rows: gdp_scratch_bytes(g, rows)},
        doc=__doc__,
        validate_scalars=_validate_gdp_scalars(max_rows, spec, replay_rows),
    )


def compile_nemochonk_gdp_core_aot(
    g: NemoChonkGeometry = NEMOCHONK_NANO,
    *,
    max_rows: int,
    decode: bool | None = None,
    norm_dtype: torch.dtype = torch.bfloat16,
    live_rows: bool = False,
) -> AotProgram:
    """Compile projection-free NemoChonk GDP core (conv + 3-update recurrence + gated norm)."""
    if norm_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("GDP norm weights must be native BF16 or FP32")
    max_rows = int(max_rows)
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    spec = (max_rows <= REPLAY_ROWS) if decode is None else bool(decode)
    if live_rows and not spec:
        raise ValueError("live_rows is supported only for decode nemochonk_gdp_core programs")
    replay_rows = max(max_rows, REPLAY_ROWS) if spec else REPLAY_ROWS
    launch = (_GdpCoreSpec if spec else _GdpCore)(g, spec=spec, replay_rows=replay_rows)
    program_launch = _GdpCoreSpecLive(launch) if live_rows else launch
    record = launch.replay["bytes"]
    c, v, heads = g.gdp_conv_width, g.gdp_value_width, g.gdp_heads
    operands = with_live_rows(
        (
            Operand("mixed_qkv", torch.bfloat16, f"[rows,{c}]"),
            Operand("gate", torch.bfloat16, f"[rows,{v}]"),
            Operand("decay", torch.bfloat16, f"[rows,{heads}]", align=2),
            Operand("beta_logits", torch.bfloat16, f"[rows,{g.gdp_beta_width}]", align=2),
            Operand("conv_w", torch.float32, f"[{c},4]", align=4),
            Operand("a_log", torch.float32, f"[{heads}]", align=4),
            Operand("dt_bias", torch.float32, f"[{heads}]", align=4),
            Operand("norm_w", norm_dtype, f"[{v}]"),
            Operand("conv_state", torch.bfloat16, f"[slots,3,{c}]", "inout", align=2),
            Operand("state", torch.float32, f"[slots,{heads},{GDP_V_DIM},{GDP_K_DIM}]", "inout"),
            Operand("slots", torch.int32, "[rows]", align=4),
            Operand("seq_first", torch.int32, "[rows]", align=4),
            Operand("out", torch.bfloat16, f"[rows,{v}]", "out"),
            *(
                (
                    Operand(
                        "replay",
                        torch.float32,
                        f"[{record // 4}]",
                        "out",
                        note="speculative replay record (gdp_replay_layout)",
                    ),
                )
                if spec
                else ()
            ),
            Operand("scratch", torch.uint8, "[gdp_core_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    return compile_program(
        program_launch,
        name=f"{g.name}_gdp_core",
        operands=operands,
        scalars=(Scalar("rows"), Scalar("spec")) if spec else (Scalar("rows"),),
        key=(launch.key(),)
        + (() if norm_dtype == torch.bfloat16 else (str(norm_dtype),))
        + (("live_rows",) if live_rows else ()),
        geometry={
            "heads": heads,
            "k_dim": GDP_K_DIM,
            "v_dim": GDP_V_DIM,
            "householder": g.gdp_householder,
            "conv_kernel": g.conv_kernel,
            "conv_width": c,
            "value_width": v,
            "max_rows": max_rows,
            "decay_lower_bound": g.decay_lower_bound,
            "norm_eps": g.norm_eps,
            "l2_eps": g.l2_eps,
            "replay_rows": replay_rows if spec else None,
            "replay_bytes": record if spec else None,
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={"scratch": lambda rows: gdp_core_scratch_bytes(g, rows)},
        doc=__doc__,
        validate_scalars=_validate_gdp_scalars(max_rows, spec, replay_rows),
    )


class _GdpCommit:
    def __init__(self, g: NemoChonkGeometry, replay_rows: int = REPLAY_ROWS):
        self.g = g
        c = g.gdp_conv_width
        self.recurrent = NemoChonkGdpCommit(heads=g.gdp_heads, channels=c, replay_rows=replay_rows)
        self.conv = NemoChonkGdpConvCommit(heads=g.gdp_heads, channels=c, replay_rows=replay_rows)

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        conv_state: cute.Pointer,
        replay: cute.Pointer,
        tables: cute.Pointer,
        sequences: Int32,
        layers: Int32,
        slots: Int32,
        stream: cuda.CUstream,
    ):
        self.recurrent(state, replay, tables, sequences, layers, slots, stream)
        self.conv(conv_state, replay, tables, sequences, layers, slots, stream)


def compile_nemochonk_gdp_commit_aot(
    g: NemoChonkGeometry = NEMOCHONK_NANO,
    *,
    replay_rows: int = REPLAY_ROWS,
) -> AotProgram:
    """Verify-by-replay commit across all GDP layers for accepted prefix ``0..keep``."""
    r = int(replay_rows)
    if r <= 0:
        raise ValueError("replay_rows must be positive")
    launch = _GdpCommit(g, replay_rows=r)
    heads, c = g.gdp_heads, g.gdp_conv_width
    record = gdp_replay_layout(heads, c, r)["bytes"]
    return compile_program(
        launch,
        name=f"{g.name}_gdp_commit",
        operands=(
            Operand("state", torch.float32, f"[layers,slots,{heads},{GDP_V_DIM},{GDP_K_DIM}]", "inout"),
            Operand("conv_state", torch.bfloat16, f"[layers,slots,3,{c}]", "inout", align=2),
            Operand("replay", torch.float32, f"[layers,{record // 4}]"),
            Operand("tables", torch.int32, "[3,sequences]", align=4),
        ),
        scalars=(Scalar("sequences"), Scalar("layers"), Scalar("slots")),
        key=(heads, c, r),
        geometry={
            "heads": heads,
            "k_dim": GDP_K_DIM,
            "v_dim": GDP_V_DIM,
            "householder": g.gdp_householder,
            "channels": c,
            "replay_rows": r,
            "replay_bytes": record,
        },
        doc=compile_nemochonk_gdp_commit_aot.__doc__,
    )
