"""Projection-only seams for Kimi core quantization; fused BF16 exports stay unchanged.

All projected inputs/outputs are contiguous BF16 rows. KDA retains f_a/f_b/b
and calls the original body with its original workspace, recurrence and replay.
MLA retains the original rank norm/cache, UK/query tail and UV/gate multiply.
No entry applies an o projection or changes attention arithmetic.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Int32, Int64

from b12x.attention._shared.kv_int_quant import mla_kv_cache_tag
from ._common import GLMFGeometry, Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._glm_kernels import BatchedBf16Gemm, glm_projection
from ._glmf_kernels import kda_replay_layout
from ._kda_contract import KDAGeometry, kda_layout
from ._qwen4_attention_kernels import Qwen4GateMul
from .glmf import (_Kda, _check_rows, _kda_state, _ptr, _state_geometry,
                   _replay_geometry, _align_i64, kda_scratch_bytes)
from .kimi_mla import (KimiMlaGeometry, _KimiGateMulLive, _RankNormPack, _QueryTail,
                       _align, _kv_cache_operand)
from .mla_bms import (
    mla_bms_writer_geometry,
    mla_bms_writer_operands,
    mla_bms_writer_scalars,
    validate_mla_bms_writer_scalars,
)


class _NoProjection:
    @cute.jit
    def run(self, x: cute.Pointer, w: cute.Pointer, w_fp8: cute.Pointer,
            scale: cute.Pointer, out: cute.Pointer, rows: Int32,
            fp8_rows: Int32, qscratch: Int64, stream: cuda.CUstream,
            live_rows_ptr: cute.Pointer | None = None):
        pass


class _KdaPack:
    def __init__(self, g):
        self.d, self.hd, self.heads, self.p = g.kda_width, g.kda_head_dim, g.kda_heads, g.kda_in_width
        self.full_rank_gate = kda_layout(g)["full_rank_gate"]

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer,
                 gate: cute.Pointer, fab: cute.Pointer, proj: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(q, k, v, gate, fab, proj).launch(
                grid=((self.p + 255) // 256, rows, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(q, k, v, gate, fab, proj, rows, live_rows_ptr).launch(
                grid=((self.p + 255) // 256, rows, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer,
               gate: cute.Pointer, fab: cute.Pointer, proj: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        tile, row, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        col = Int64(tile) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        r, d, hd = Int64(row), Int64(self.d), Int64(self.hd)
        if col < Int64(self.p):
            value = BFloat16(0)
            if col < d:
                value = q[r * d + col]
            elif col < Int64(2) * d:
                value = k[r * d + col - d]
            elif col < Int64(3) * d:
                value = v[r * d + col - Int64(2) * d]
            else:
                if cutlass.const_expr(self.full_rank_gate):
                    if col < Int64(3) * d + hd:
                        value = fab[r * Int64(self.hd + self.heads) + col - Int64(3) * d]
                    elif col < Int64(4) * d + hd:
                        value = gate[r * d + col - Int64(3) * d - hd]
                    else:
                        value = fab[r * Int64(self.hd + self.heads) + col - Int64(4) * d]
                else:
                    value = fab[r * Int64(2 * self.hd + self.heads) + col - Int64(3) * d]
            proj[r * Int64(self.p) + col] = value


class _KdaCore:
    def __init__(self, g, max_rows, decode, state_dtype, state_rounding):
        self.core = _Kda(g, max_rows, state_dtype=state_dtype,
                         state_rounding=state_rounding, decode=decode)
        self.core.in_proj = _NoProjection()
        self.core.output_norm = True
        self.aux_width = (1 if kda_layout(g)["full_rank_gate"] else 2) * g.kda_head_dim + g.kda_heads
        self.fab = glm_projection(self.aux_width, g.hidden)
        self.pack = _KdaPack(g)
        self.g = g
        self.fab_offset = _align(kda_scratch_bytes(g, max_rows, self.core.chunked_bytes))

    @cute.jit
    def __call__(self, x: cute.Pointer, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer,
                 gate: cute.Pointer, w_fab: cute.Pointer, w_f: cute.Pointer,
                 conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer,
                 o_norm: cute.Pointer, conv_state: cute.Pointer, state: cute.Pointer,
                 slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        fab = _ptr(BFloat16, Int64(scratch.toint()) + Int64(self.fab_offset))
        self.fab(x, w_fab, fab, rows, stream, live_rows_ptr=live_rows_ptr)
        self.pack(q, k, v, gate, fab, cute.recast_ptr(scratch, dtype=BFloat16), rows, stream,
                  live_rows_ptr=live_rows_ptr)
        self.core.body(x, w_fab, w_fab, w_fab, w_f, conv_w, a_log, dt_bias,
            o_norm, w_fab, w_fab, w_fab, conv_state, state, slots, seq_first,
            out, replay, scratch, rows, Int32(0), spec, stream, live_rows_ptr=live_rows_ptr)


class _KdaCoreProjected(_KdaCore):
    """``_KdaCore`` over in-projection rows the caller already wrote: the KDA body alone.

    The caller writes ``[rows, kda_in_width]`` BF16 (q | k | v | the original f_a, g_a/gate and
    beta rows, as the fused in-projection lays them out) at the base of ``scratch``; this program
    skips the aux projection and the q/k/v pack and runs conv, recurrence, gates and norm exactly
    as ``_KdaCore`` does after its pack. Operands, scalars and scratch are ``_KdaCore``'s."""

    @cute.jit
    def __call__(self, x: cute.Pointer, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer,
                 gate: cute.Pointer, w_fab: cute.Pointer, w_f: cute.Pointer,
                 conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer,
                 o_norm: cute.Pointer, conv_state: cute.Pointer, state: cute.Pointer,
                 slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        self.core.body(x, w_fab, w_fab, w_fab, w_f, conv_w, a_log, dt_bias,
            o_norm, w_fab, w_fab, w_fab, conv_state, state, slots, seq_first,
            out, replay, scratch, rows, Int32(0), spec, stream, live_rows_ptr=live_rows_ptr)


class _KdaCoreLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer,
                 gate: cute.Pointer, w_fab: cute.Pointer, w_f: cute.Pointer,
                 conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer,
                 o_norm: cute.Pointer, conv_state: cute.Pointer, state: cute.Pointer,
                 slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.inner(x, q, k, v, gate, w_fab, w_f, conv_w, a_log, dt_bias, o_norm,
                   conv_state, state, slots, seq_first, out, replay, scratch, rows, spec, stream,
                   live_rows_ptr=live_rows_ptr)


def compile_kimi_kda_core_aot(g=KDAGeometry(hidden=7168, kda_heads=48), *,
                               max_rows=64, decode=True, state_dtype="float32",
                               state_rounding="window", live_rows: bool = False):
    """q/k/v/g are independent [rows,D] BF16 projections; f_a and b stay native.

    w_fab is cat(f_a,b) [128+heads,H], w_f is f_b [1,D,128]. Other operands
    are the fused norm-output KDA ABI. The replay pointer is always present;
    prefill uses spec=0 and decode supports the unchanged speculative replay.
    With ``live_rows=True`` (decode only), appends ``live_rows_ptr`` so padded
    rows ``>= *live_rows_ptr`` exit early without touching outputs, state, or
    replay records; live rows with ``slot < 0`` use zero state and skip state
    writes.
    """
    max_rows = _check_rows(max_rows)
    if not isinstance(g, KDAGeometry) or g.output_gate != "full_rank":
        raise ValueError("Kimi split KDA requires full-rank KDAGeometry")
    return compile_kda_core_aot(g, max_rows=max_rows, decode=decode,
        state_dtype=state_dtype, state_rounding=state_rounding,
        live_rows=live_rows)


def compile_kda_core_aot(g, *, max_rows=64, decode=True, state_dtype="float32",
                         state_rounding="window", projected=False, live_rows: bool = False):
    """Shared projection-free KDA; retain the geometry's original gate/beta arithmetic.

    ``projected``: the caller writes the in-projection rows into ``scratch`` itself
    (``_KdaCoreProjected``); the operands, scalars and scratch are unchanged."""
    if live_rows and not decode:
        raise ValueError("live_rows is supported only for decode KDA core programs")
    max_rows = _check_rows(max_rows)
    state_torch = _kda_state(state_dtype, state_rounding)[1]
    from ._glmf_kda_fast import _GlmfKdaCoreFast, is_glmf_kda_decode
    if is_glmf_kda_decode(g, max_rows, decode, state_dtype, projected):
        launch = _GlmfKdaCoreFast(g, max_rows, decode, state_dtype, state_rounding)
    else:
        launch = (_KdaCoreProjected if projected else _KdaCore)(g, max_rows, decode, state_dtype, state_rounding)
    h, d, heads = g.hidden, g.kda_width, g.kda_heads
    full = kda_layout(g)["full_rank_gate"]
    operands = (
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        *(Operand(n, torch.bfloat16, f"[rows,{d}]") for n in ("q", "k", "v", "gate")),
        Operand("w_fab", torch.bfloat16, f"[{launch.aux_width},{h}]"),
        Operand("w_f", torch.bfloat16, f"[{1 if full else 2},{d},128]"),
        Operand("conv_w", torch.float32, f"[{3 * d},4]", align=4),
        Operand("a_log", torch.float32, f"[{heads}]", align=4),
        Operand("dt_bias", torch.float32, f"[{d}]", align=4),
        Operand("o_norm", getattr(torch, kda_layout(g)["o_norm_dtype"]), "[128]"),
        Operand("conv_state", torch.bfloat16, f"[slots,3,{3 * d}]", "inout", align=2),
        Operand("state", state_torch, f"[slots,{heads},128,128]", "inout"),
        Operand("slots", torch.int32, "[rows]", align=4),
        Operand("seq_first", torch.int32, "[rows]", align=4),
        Operand("out", torch.bfloat16, f"[rows,{d}]", "out"),
        Operand("replay", torch.float32,
                f"[{kda_replay_layout(heads, 3 * d, launch.core.replay_rows)[2] // 4}]", "inout"),
        Operand("scratch", torch.uint8, "[split_kda_scratch_bytes]", "scratch"))
    if live_rows:
        operands = with_live_rows(operands, True)
    program_launch = _KdaCoreLive(launch) if live_rows else launch
    return compile_program(program_launch, name="kimi_kda_core_projected" if projected else "kimi_kda_core",
        operands=operands, scalars=(Scalar("rows"), Scalar("spec")),
        key=(g, max_rows, decode, state_dtype, state_rounding, launch.fab.key())
        + (("projected",) if projected else ()) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: launch.fab_offset + _align(rows * launch.aux_width * 2)},
        geometry={**vars(g), "max_rows": max_rows, "decode": decode, "output_kind": "norm",
                  "fab_offset": launch.fab_offset, **_state_geometry(state_dtype, state_rounding),
                  **_replay_geometry(launch.core), **({"live_rows": True} if live_rows else {})})


class _NoAuxProjection:
    @cute.jit
    def __call__(self, a: cute.Pointer, w: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        pass


class _ProjectedKdaPack:
    def __init__(self, g):
        layout = kda_layout(g)
        self.d, self.p, self.heads = g.kda_width, g.kda_in_width, g.kda_heads
        self.fg_stride, self.beta_offset = layout["fg_stride"], layout["beta_offset"]
        self.gate_offset, self.full = layout["gate_offset"], layout["full_rank_gate"]

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer,
                 decay: cute.Pointer, gate: cute.Pointer, beta: cute.Pointer,
                 proj: cute.Pointer, fg: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(q, k, v, decay, gate, beta, proj, fg).launch(
                grid=((self.p + 255) // 256, rows, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(q, k, v, decay, gate, beta, proj, fg, rows, live_rows_ptr).launch(
                grid=((self.p + 255) // 256, rows, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer,
               decay: cute.Pointer, gate: cute.Pointer, beta: cute.Pointer,
               proj: cute.Pointer, fg: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        col = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        row_i32 = Int32(cute.arch.block_idx()[1])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row_i32 >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row, d = Int64(row_i32), Int64(self.d)
        if col < Int64(self.p):
            value = BFloat16(0)
            if col < d:
                value = q[row * d + col]
            elif col < Int64(2) * d:
                value = k[row * d + col - d]
            elif col < Int64(3) * d:
                value = v[row * d + col - Int64(2) * d]
            elif col >= Int64(self.beta_offset):
                value = beta[row * Int64(self.heads) + col - Int64(self.beta_offset)]
            else:
                if cutlass.const_expr(self.full):
                    if col >= Int64(self.gate_offset):
                        value = gate[row * d + col - Int64(self.gate_offset)]
            proj[row * Int64(self.p) + col] = value
        if col < Int64(self.fg_stride):
            value = BFloat16(0)
            if col < d:
                value = decay[row * d + col]
            else:
                value = gate[row * d + col - d]
            fg[row * Int64(self.fg_stride) + col] = value


class _ProjectedKdaCore:
    def __init__(self, g, max_rows, decode, state_dtype, state_rounding, seq_ctas: int = 1,
                 chunked_all_rows: bool = False):
        self.core = _Kda(g, max_rows, state_dtype=state_dtype, state_rounding=state_rounding,
                         decode=decode, seq_ctas=seq_ctas, chunked_all_rows=chunked_all_rows)
        self.core.in_proj = _NoProjection()
        self.core.fg = _NoAuxProjection()
        self.core.output_norm = True
        self.pack = _ProjectedKdaPack(g)
        self.p = g.kda_in_width

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer,
                 decay: cute.Pointer, gate: cute.Pointer, beta: cute.Pointer,
                 conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer,
                 o_norm: cute.Pointer, conv_state: cute.Pointer, state: cute.Pointer,
                 slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        base = Int64(scratch.toint())
        fg = _ptr(BFloat16, base + _align_i64(Int64(rows) * Int64(self.p * 2)))
        self.pack(q, k, v, decay, gate, beta, cute.recast_ptr(scratch, dtype=BFloat16), fg, rows, stream,
                  live_rows_ptr=live_rows_ptr)
        # Projection pointers are unused: only the original state/norm body runs.
        self.core.body(q, q, q, q, q, conv_w, a_log, dt_bias, o_norm,
            q, q, q, conv_state, state, slots, seq_first, out, replay, scratch,
            rows, Int32(0), spec, stream, live_rows_ptr=live_rows_ptr)


class _ProjectedKdaCoreLive:
    def __init__(self, inner: _ProjectedKdaCore):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer,
                 decay: cute.Pointer, gate: cute.Pointer, beta: cute.Pointer,
                 conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer,
                 o_norm: cute.Pointer, conv_state: cute.Pointer, state: cute.Pointer,
                 slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.inner(q, k, v, decay, gate, beta, conv_w, a_log, dt_bias, o_norm, conv_state, state,
                   slots, seq_first, out, replay, scratch, rows, spec, stream, live_rows_ptr=live_rows_ptr)


def compile_projected_kda_core_aot(g, *, max_rows=64, decode=True,
                                  state_dtype="float32", state_rounding="window",
                                  live_rows: bool = False, seq_ctas: int = 1,
                                  chunked_all_rows: bool = False):
    """All six inputs are projected BF16 rows; no resident projection weights.

    decay=f_b(f_a(x)), gate=g_b(g_a(x)) (or the full-rank gate), beta=b(x).
    The caller owns their native GEMMs and rounding; this stage preserves the
    geometry's conv, recurrent/chunked, beta rounding, norm and replay rules.

    ``chunked_all_rows`` (prefill capacities): the chunked recurrence at every
    live row count. The program then attests ``exact_row_cap = max_rows``: one
    route for every unit size. It runs one sequence per launch, as the chunked
    route already does past 64 rows.
    """
    if live_rows and not decode:
        raise ValueError("live_rows is supported only for decode projected KDA core programs")
    if not isinstance(g, (KDAGeometry, GLMFGeometry)):
        raise ValueError("projected KDA requires KDAGeometry or GLMFGeometry")
    if isinstance(seq_ctas, bool) or not isinstance(seq_ctas, int) or not 1 <= seq_ctas <= 65535:
        raise ValueError("seq_ctas must be an integer between 1 and 65535")
    max_rows = _check_rows(max_rows)
    state_torch = _kda_state(state_dtype, state_rounding)[1]
    launch = _ProjectedKdaCore(g, max_rows, decode, state_dtype, state_rounding, seq_ctas=seq_ctas,
                               chunked_all_rows=chunked_all_rows)
    d, heads = g.kda_width, g.kda_heads
    operands = (
        *(Operand(n, torch.bfloat16, f"[rows,{d}]") for n in ("q", "k", "v", "decay", "gate")),
        Operand("beta", torch.bfloat16, f"[rows,{heads}]"),
        Operand("conv_w", torch.float32, f"[{3 * d},4]", align=4),
        Operand("a_log", torch.float32, f"[{heads}]", align=4),
        Operand("dt_bias", torch.float32, f"[{d}]", align=4),
        Operand("o_norm", getattr(torch, kda_layout(g)["o_norm_dtype"]), "[128]"),
        Operand("conv_state", torch.bfloat16, f"[slots,3,{3 * d}]", "inout", align=2),
        Operand("state", state_torch, f"[slots,{heads},128,128]", "inout"),
        Operand("slots", torch.int32, "[rows]", align=4),
        Operand("seq_first", torch.int32, "[rows]", align=4),
        Operand("out", torch.bfloat16, f"[rows,{d}]", "out"),
        Operand("replay", torch.float32,
                f"[{kda_replay_layout(heads, 3 * d, launch.core.replay_rows)[2] // 4}]", "inout"),
        Operand("scratch", torch.uint8, "[projected_kda_scratch_bytes]", "scratch"))
    if live_rows:
        operands = with_live_rows(operands, True)
    program_launch = _ProjectedKdaCoreLive(launch) if live_rows else launch
    seq_key = (("seq_ctas", seq_ctas),) if seq_ctas != 1 else ()
    seq_geom = {"seq_ctas": seq_ctas} if seq_ctas != 1 else {}
    chunked_geom = {"chunked_all_rows": True, "exact_row_cap": max_rows} if chunked_all_rows else {}
    return compile_program(program_launch, name="projected_kda_core", operands=operands,
        scalars=(Scalar("rows"), Scalar("spec")),
        key=(g, max_rows, decode, state_dtype, state_rounding) + seq_key + (("live_rows",) if live_rows else ())
        + launch.core.chunked_key,
        scratch={"scratch": lambda rows: kda_scratch_bytes(g, rows, launch.core.chunked_bytes)},
        geometry={**vars(g), "max_rows": max_rows, "decode": decode, "output_kind": "norm",
                  "projected_inputs": True, **_state_geometry(state_dtype, state_rounding),
                  **_replay_geometry(launch.core), **seq_geom, **chunked_geom,
                  **({"live_rows": True} if live_rows else {})})


class _RankPack:
    def __init__(self, kv_stride):
        self.kv_stride = kv_stride

    @cute.jit
    def _launch(self, q_a: cute.Pointer, kv_a: cute.Pointer, packed: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(q_a, kv_a, packed).launch(grid=(9, rows, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(q_a, kv_a, packed, rows, live_rows_ptr).launch(
                grid=(9, rows, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, packed: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(q_a, kv_a, packed, rows, stream)

    @cute.kernel
    def kernel(self, q_a: cute.Pointer, kv_a: cute.Pointer, packed: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        tile, row, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        col = Int64(tile) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        r = Int64(row)
        if col < Int64(2112):
            value = BFloat16(0)
            if col < Int64(1536):
                value = q_a[r * Int64(1536) + col]
            else:
                value = kv_a[r * Int64(self.kv_stride) + col - Int64(1536)]
            packed[r * Int64(2112) + col] = value


class _MlaRankNorm:
    def __init__(self, g, kv_stride):
        self.pack, self.norm = _RankPack(kv_stride), _RankNormPack(g)

    @cute.jit
    def _launch(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_a_norm: cute.Pointer,
                kv_a_norm: cute.Pointer, kv_slots: cute.Pointer, q_resid: cute.Pointer,
                kv_cache: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None,
                staging: cute.Pointer | None = None,
                staging_slots: cute.Pointer | None = None,
                launch_rows: cute.Pointer | None = None,
                staging_slot_stride: Int64 | None = None,
                launch_rows_stride: Int64 | None = None):
        if cutlass.const_expr(self.norm.is_bms):
            if rows > Int32(0):
                packed = cute.recast_ptr(scratch, dtype=BFloat16)
                self.pack._launch(q_a, kv_a, packed, rows, stream, live_rows_ptr=live_rows_ptr)
                self.norm._launch(packed, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache, rows, stream,
                                  live_rows_ptr=live_rows_ptr, staging=staging,
                                  staging_slots=staging_slots, launch_rows=launch_rows,
                                  staging_slot_stride=staging_slot_stride,
                                  launch_rows_stride=launch_rows_stride)
        else:
            packed = cute.recast_ptr(scratch, dtype=BFloat16)
            self.pack._launch(q_a, kv_a, packed, rows, stream, live_rows_ptr=live_rows_ptr)
            self.norm._launch(packed, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache, rows, stream,
                              live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, kv_slots: cute.Pointer, q_resid: cute.Pointer,
                 kv_cache: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(q_a, kv_a, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache, scratch, rows, stream)


class _MlaRankNormLive:
    def __init__(self, inner: _MlaRankNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, kv_slots: cute.Pointer, q_resid: cute.Pointer,
                 kv_cache: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(q_a, kv_a, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache,
                           scratch, rows, stream, live_rows_ptr=live_rows_ptr)


class _MlaRankNormBms:
    def __init__(self, inner: _MlaRankNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, kv_slots: cute.Pointer, q_resid: cute.Pointer,
                 kv_cache: cute.Pointer, scratch: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(q_a, kv_a, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache,
                           scratch, rows, stream, staging=staging, staging_slots=staging_slots,
                           launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                           launch_rows_stride=launch_rows_stride)


class _MlaRankNormBmsLive:
    def __init__(self, inner: _MlaRankNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, kv_slots: cute.Pointer, q_resid: cute.Pointer,
                 kv_cache: cute.Pointer, scratch: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner._launch(q_a, kv_a, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache,
                           scratch, rows, stream, live_rows_ptr=live_rows_ptr, staging=staging,
                           staging_slots=staging_slots, launch_rows=launch_rows,
                           staging_slot_stride=staging_slot_stride,
                           launch_rows_stride=launch_rows_stride)


class _MlaQuery:
    def __init__(self, g):
        self.uk = BatchedBf16Gemm(n=512, k=128, batch=g.heads, a_row=g.heads * 192,
                                 a_batch=192, o_row=g.heads * 576, o_batch=576)
        self.tail = _QueryTail(g.heads)

    @cute.jit
    def _launch(self, q: cute.Pointer, w_uk: cute.Pointer, query: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        self.uk(q, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
        self.tail._launch(q, query, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q: cute.Pointer, w_uk: cute.Pointer, query: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(q, w_uk, query, rows, stream)


class _MlaQueryLive:
    def __init__(self, inner: _MlaQuery):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, w_uk: cute.Pointer, query: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(q, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)


class _MlaOutput:
    def __init__(self, g, *, live_rows: bool = False):
        self.uv = BatchedBf16Gemm(n=128, k=512, batch=g.heads, a_row=g.heads * 512,
                                 a_batch=512, o_row=g.heads * 128, o_batch=128)
        self.gate_mul = _KimiGateMulLive(g.heads * 128) if live_rows else Qwen4GateMul(g.heads * 128)

    @cute.jit
    def _launch(self, attn: cute.Pointer, w_uv: cute.Pointer, gates: cute.Pointer,
                out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self.uv(attn, w_uv, out, rows, stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(live_rows_ptr is None):
            self.gate_mul(out, gates, out, rows, stream)
        else:
            self.gate_mul(out, gates, out, rows, stream, live_rows_ptr)

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, gates: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(attn, w_uv, gates, out, rows, stream)


class _MlaOutputLive:
    def __init__(self, inner: _MlaOutput):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, gates: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(attn, w_uv, gates, out, rows, stream, live_rows_ptr=live_rows_ptr)


def _mla_geometry(g, max_rows):
    if type(g) is not KimiMlaGeometry:
        raise ValueError("split MLA requires KimiMlaGeometry (NoPE)")
    return {**vars(g), "max_rows": _check_rows(max_rows)}


def compile_kimi_mla_rank_norm_aot(g=KimiMlaGeometry(), *, max_rows=64, kv_stride=576,
                                   live_rows: bool = False):
    """Separate q_a [rows,1536], kv_a [rows,576|640]; padded kv tail is ignored."""
    # Rank norm consumes replicated q/kv-LoRA rows, not query heads. Its
    # two launches and scratch use the live row count, so one exported
    # capacity can serve both head geometries and all row buckets.
    from dataclasses import replace
    g = replace(g, heads=96)
    geometry = _mla_geometry(g, max_rows)
    del geometry["heads"]
    if kv_stride not in (576, 640):
        raise ValueError("kv_stride must be logical 576 or padded 640")
    inner = _MlaRankNorm(g, kv_stride)
    is_bms = inner.norm.is_bms
    base_operands = (
        Operand("q_a", torch.bfloat16, "[rows,1536]"),
        Operand("kv_a", torch.bfloat16, f"[rows,{kv_stride}]"),
        Operand("q_a_norm", torch.bfloat16, "[1536]"),
        Operand("kv_a_norm", torch.bfloat16, "[512]"),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("q_resid", torch.bfloat16, "[rows,1536]", "out"),
        _kv_cache_operand(g, "inout"),
        Operand("scratch", torch.uint8, "[align(rows*2112*2)]", "scratch"),
    )
    if is_bms:
        operands = with_live_rows(base_operands + mla_bms_writer_operands(), live_rows)
        launch = _MlaRankNormBmsLive(inner) if live_rows else _MlaRankNormBms(inner)
        scalars = (Scalar("rows"),) + mla_bms_writer_scalars()
        validate_scalars = validate_mla_bms_writer_scalars
        bms_geometry = {
            **mla_bms_writer_geometry(inner.norm.kv_layout, inner.norm.page_layout),
            "record_bytes": g.record_bytes,
            "kv_cache_tag": mla_kv_cache_tag(inner.norm.kv_layout),
        }
    else:
        operands = with_live_rows(base_operands, live_rows)
        launch = _MlaRankNormLive(inner) if live_rows else inner
        scalars = (Scalar("rows"),)
        validate_scalars = None
        bms_geometry = {}
    return compile_program(launch, name="kimi_mla_rank_norm",
        operands=operands, scalars=scalars,
        key=(g, max_rows, kv_stride) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: _align(rows * 2112 * 2)},
        geometry={**geometry, "kv_stride": kv_stride, **bms_geometry,
                  **({"live_rows": True} if live_rows else {})},
        validate_scalars=validate_scalars)


def compile_kimi_mla_query_aot(g=KimiMlaGeometry(), *, max_rows=64, live_rows: bool = False):
    operands = with_live_rows((
        Operand("q", torch.bfloat16, f"[rows,{g.heads},192]"),
        Operand("w_uk", torch.bfloat16, f"[{g.heads},512,128]"),
        Operand("query", torch.bfloat16, f"[rows,{g.heads},576]", "out")), live_rows)
    inner = _MlaQuery(g)
    launch = _MlaQueryLive(inner) if live_rows else inner
    return compile_program(launch, name="kimi_mla_query", operands=operands,
        scalars=(Scalar("rows"),), key=(g, max_rows) + (("live_rows",) if live_rows else ()),
        geometry={**_mla_geometry(g, max_rows), **({"live_rows": True} if live_rows else {})})


def compile_kimi_mla_gate_output_aot(g=KimiMlaGeometry(), *, max_rows=64, live_rows: bool = False):
    operands = with_live_rows((
        Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
        Operand("w_uv", torch.bfloat16, f"[{g.heads},128,512]"),
        Operand("gates", torch.bfloat16, f"[rows,{g.heads},128]"),
        Operand("out", torch.bfloat16, f"[rows,{g.heads},128]", "out")), live_rows)
    inner = _MlaOutput(g, live_rows=live_rows)
    launch = _MlaOutputLive(inner) if live_rows else inner
    return compile_program(launch, name="kimi_mla_gate_output", operands=operands,
        scalars=(Scalar("rows"),), key=(g, max_rows) + (("live_rows",) if live_rows else ()),
        geometry={**_mla_geometry(g, max_rows), **({"live_rows": True} if live_rows else {})})
