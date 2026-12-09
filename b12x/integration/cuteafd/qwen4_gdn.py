"""Native AOT Qwen 3.8 Flash Next (``qwen4_exp``) Gated DeltaNet program, family ``qwen4``.

Weights are BF16 as stored (every Qwen 3.8 Flash Next checkpoint keeps the
GDN tensors in BF16); ``H`` hidden 2560, ``K`` key width 16 x 128, ``V``
value width 48 x 128, ``C = 2K + V`` short-conv channels 10240, ``P`` in-
projection rows ``C + V + 2 * 48`` = 16480. ``rows`` is the live row count
(``rows <= max_rows``); scratch regions are laid out from it (size with
``rows = max_rows``), each 1024-byte aligned.

``compile_qwen4_gdn_aot(g, max_rows=R)`` (one GDN layer, ``qwen4_gdn_m{R}``)::

    x          bf16 [rows,H]             in   attn_hyper_connection mixed input
    w_in       bf16 [P,H]                in   cat(in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)
    conv_w     f32  [C,4]                in   linear_attn.conv1d.weight (the 1 axis dropped)
    a_log      f32  [48]                 in   A_log
    dt_bias    f32  [48]                 in
    norm_w     bf16 [128]                in   linear_attn.norm.weight (used as w, not 1 + w)
    w_out      bf16 [H,V]                in   out_proj
    conv_state bf16 [slots,3,C]          inout  last three in-projection q|k|v rows per sequence
    state      f32  [slots,48,128,128]   inout  recurrent state [head, v, k] per sequence
    slots      i32  [rows]               in   state slot of each row's sequence (<0: zero state, not kept)
    seq_first  i32  [rows]               in   first step row of each row's sequence (rows of a sequence
                                              are contiguous and in position order)
    out        bf16 [rows,H]             out  attention output (before the hyper-connection injection)
    replay     f32  [replay_bytes / 4]   out  decode capacities only: the step's replay record
    scratch    u8   qwen4_gdn_scratch_bytes(rows)
    rows       int32
    spec       int32                          decode capacities only: nonzero leaves the conv and
                                              recurrent state as they were and records every row's
                                              replay inputs (``gdn_replay_layout``) for
                                              ``qwen4_gdn_commit``

``compile_qwen4_gdn_aot(g, max_rows=R, fp8_only="decode" | "prefill")`` takes the two
projections as E4M3 only (no BF16 copy): ``w_in_fp8 [P,H]`` / ``w_in_scale`` and
``w_out_fp8 [H,V]`` / ``w_out_scale`` (FP32 128x128 block scales ``[ceil(N/128), K/128]``,
one layout for decode and prefill programs) in place of ``w_in`` / ``w_out``
(``Fp8Projection``: decode programs run FP8 GEMV tiles up to the program's decode
capacity (``FP8_DECODE_ROWS``), bitwise the ``fp8`` programs' E4M3 route, then
the W8A16 TMA GEMM; prefill programs add the
scalar ``fp8_rows``: 0 runs W8A16, bitwise the BF16 program over ``bf16(w * s)``
weights, nonzero W8A8 with E4M3 activations per row and 128-K block for ``w_out``;
``w_in`` (16480 rows, not whole 128-row scale blocks) stays W8A16).

``compile_qwen4_gdn_commit_aot(g)`` (``qwen4_gdn_commit``) applies each
sequence's accepted rows of a speculative step to every GDN layer's recurrent
and conv state in one launch; the state is bit-identical to serial steps over
those rows.

The recurrence is token-sequential (``Qwen4GdnRecurrent``: any mix of
sequences, e.g. decode or verify steps) unless the program was built for more
than ``CHUNKED_MIN_ROWS`` rows and the step has more than that many: then all
rows must be ONE sequence (a prefill step) and b12x's chunked delta-rule
prefill (``is_gdn``: 16-token tiles on tensor cores, initial = final state
``slots[0]``) runs it. Both paths read and write the same state layout, so a
sequence may alternate between them. A new sequence's slot must be zeroed
(conv state and recurrent state) before its first step.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from ._fp8_weights import FP8_DECODE_ROWS, Fp8Projection, check_w8_mode, fp8_only_operands, fp8_operands, projection, \
    w8_scalars
from ._common import QWEN38_FLASH_NEXT, AotProgram, Operand, Qwen4MoeGeometry, QwenHybridGeometry, Scalar, compile_program, qwen_core_name, \
    qwen4moe_decode_tiles
from ._glm_kernels import glm_projection
from ._glmf_kernels import GlmfKdaConvState
from ._live_rows import with_live_rows
from ._qwen4_gdn_kernels import (
    REPLAY_ROWS,
    Qwen4GdnCommit,
    Qwen4GdnConv,
    Qwen4GdnConvCommit,
    Qwen4GdnGatedNorm,
    Qwen4GdnRecurrent,
    gdn_replay_layout,
)
from .glmf import _SequenceMeta

__all__ = ["CHUNKED_MIN_ROWS", "compile_qwen4_gdn_aot", "compile_qwen4_gdn_commit_aot", "gdn_replay_layout",
           "gdn_scratch_bytes"]

_ALIGN = 1024

# Live rows above which a prefill-capacity program takes the chunked recurrence.
CHUNKED_MIN_ROWS = 64


# FP8-only GDN programs: both projections ("both", ``qwen4*_gdn_w8_m*``), or only the
# in-projection ("in", ``*_gdn_w8in_m*``) or only the out-projection ("out", ``*_gdn_w8out_m*``)
# with the other kept as the checkpoint's BF16 weight.
W8_PARTS = ("both", "in", "out")


def check_w8_parts(parts: str) -> str:
    if parts not in W8_PARTS:
        raise ValueError(f"w8_parts must be one of {W8_PARTS}, got {parts!r}")
    return parts


def _align(value: int) -> int:
    return (int(value) + _ALIGN - 1) // _ALIGN * _ALIGN


@cute.jit
def _align_i64(value: Int64) -> Int64:
    return (value + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)


def _ptr(dtype, address: Int64, align: int = 16):
    return cute.make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)


class _GdnChunked:
    """One sequence's GDN recurrence through b12x's chunked delta-rule prefill
    (prologue, then prepare + recurrence per window of tiles on one stream)."""

    def __init__(self, g: QwenHybridGeometry, max_rows: int):
        from b12x.sequence._shared.delta_prefill import _cute_kernels as dk
        from b12x.sequence._shared.delta_prefill.contract import materialize_layout
        from b12x.sequence._shared.delta_prefill.workspace import default_window_tiles
        from b12x.sequence.gdn_prefill._impl import Caps, _Layout

        heads = g.gdn_value_heads
        caps = Caps(device=torch.device("cuda", torch.cuda.current_device()), max_tokens=int(max_rows), max_seqs=1,
                    max_state_slots=1, key_heads=g.gdn_key_heads, value_heads=heads)
        # The default GdnPrefillConfig: sequential, v_split 64, k_split 1, 3 stages.
        layout = materialize_layout(caps, layout_type=_Layout, v_split=64, k_split=1, stages=3,
                                    window_tiles=default_window_tiles(heads, int(max_rows), 1))
        self.layout, self.heads = layout, heads
        self.key_width, self.conv_width = g.gdn_key_width, g.gdn_conv_width
        self.tiles_per_window = layout.window_tiles
        self.meta = _SequenceMeta()
        self.prologue = dk._PrologueKernel(
            max_seqs=1, tiles_capacity=caps.tiles_capacity, window_tiles=layout.window_tiles,
            max_windows=layout.max_windows, flag_count=layout.workspace_windows * layout.window_tiles * heads)
        self.prepare = dk._PrepareKernel(
            heads=heads, key_heads=g.gdn_key_heads, is_gdn=True, tiles_capacity=caps.tiles_capacity,
            window_tiles=layout.window_tiles, qk_l2norm=True, a_log_type=cutlass.Float32,
            dt_bias_type=cutlass.Float32)
        self.recurrence = dk._RecurrenceKernel(
            heads=heads, tiles_capacity=caps.tiles_capacity, window_tiles=layout.window_tiles,
            rows=layout.recurrence_rows, v_split=64, k_split=1, stages=3, checkpoint_export=False,
            null_state_index=None, index_type=Int32, max_sequence_tiles=layout.max_sequence_tiles, is_gdn=True)
        self.nbytes = _align(int(layout.scratch_specs()[0].nbytes)) + _align(8 * 4)

    def key(self) -> tuple:
        lay = self.layout
        return (lay.window_tiles, lay.max_windows, lay.recurrence_rows, lay.v_split, lay.k_split, lay.stages)

    @cute.jit
    def __call__(self, qkv: cute.Pointer, a_raw: cute.Pointer, b_raw: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, out: cute.Pointer,
                 scratch: Int64, ab_stride: cutlass.Constexpr, rows: Int32, stream: cuda.CUstream):
        lay = self.layout
        off = lay.offsets
        meta_base = scratch + Int64(_align(int(lay.scratch_specs()[0].nbytes)))
        i32 = lambda at: _ptr(Int32, at, 4)  # noqa: E731
        self.meta(slots, i32(meta_base), rows, stream)
        cu, num_seqs = i32(meta_base), i32(meta_base + Int64(8))
        initial, final = i32(meta_base + Int64(16)), i32(meta_base + Int64(20))
        checkpoint, checkpoint_offsets = i32(meta_base + Int64(24)), i32(meta_base + Int64(28))
        band_base, sorted_seq = i32(scratch + Int64(off["band_base"])), i32(scratch + Int64(off["sorted_seq"]))
        rank_of, pos_seq = i32(scratch + Int64(off["rank_of"])), i32(scratch + Int64(off["pos_seq"]))
        pos_local, window_table = i32(scratch + Int64(off["pos_local"])), i32(scratch + Int64(off["window_table"]))
        ready = i32(scratch + Int64(off["ready_flags"]))
        ws = scratch + Int64(off["ws"])
        base = Int64(qkv.toint())
        q = _ptr(cutlass.BFloat16, base)
        k = _ptr(cutlass.BFloat16, base + Int64(self.key_width * 2))
        v = _ptr(cutlass.BFloat16, base + Int64(2 * self.key_width * 2))
        self.prologue(cu, num_seqs, band_base, sorted_seq, rank_of, pos_seq, pos_local, window_table, ready,
                      Int32(1), stream)
        tiles = (rows + Int32(15)) // Int32(16)
        windows = (tiles + Int32(self.tiles_per_window - 1)) // Int32(self.tiles_per_window)
        for w in cutlass.range_constexpr(lay.max_windows):
            if Int32(w) < windows:
                self.prepare(q, k, a_raw, b_raw, a_log, dt_bias, cu, pos_seq, pos_local, ready,
                             _ptr(cutlass.BFloat16, ws), _ptr(cutlass.Float32, ws),
                             Int64(self.conv_width), Int64(self.conv_width), Int64(ab_stride), Int64(ab_stride),
                             Int64(1), Float32(128.0 ** -0.5), Float32(0.0), Float32(1.0e-6), Int32(w), stream)
                self.recurrence(v, cu, band_base, sorted_seq, window_table, initial, final, checkpoint,
                                checkpoint_offsets, num_seqs, ready, _ptr(cutlass.Int8, ws, 16),
                                state, out, Int64(self.conv_width), Int64(self.heads * 128),
                                Int64(self.heads * 128 * 128), Int64(1), Int32(w), stream)


class _PrefillW8A16:
    """``Fp8Projection``'s prefill call with W8A16 at every ``fp8_rows`` (the TMA GEMM over
    E4M3 tiles widened to ``bf16(w * s)``, its prefill configuration): for outputs that are not
    whole 128-row blocks of the 128x128 scale grid, which the block-FP8 GEMM cannot take."""

    def __init__(self, n: int, k: int):
        from ._fp8_weights import TmaFp8Gemm

        self.n, self.k = int(n), int(k)
        self.w8a16 = TmaFp8Gemm(self.n, self.k, scales="block", compute_warps=8, num_stages=3)

    def key(self) -> tuple:
        return ("w8a16", self.w8a16.key())

    def prefill_scratch_bytes(self, rows: int) -> int:
        return 0

    @cute.jit
    def __call__(self, x: cute.Pointer, w_fp8: cute.Pointer, scale: cute.Pointer, out: cute.Pointer,
                 rows: Int32, fp8_rows: Int32, qscratch: Int64, stream: cuda.CUstream):
        self.w8a16(x, w_fp8, scale, out, rows, stream)


def gdn_scratch_bytes(g: QwenHybridGeometry, rows: int, chunked: int = 0) -> int:
    """proj [rows,P], conv q|k|v [rows,C], o [rows,V], y [rows,V] (BF16), then the chunked
    recurrence's workspace (``chunked`` bytes, prefill capacities)."""
    rows = max(int(rows), 1)
    return (_align(rows * g.gdn_in_width * 2) + _align(rows * g.gdn_conv_width * 2)
            + 2 * _align(rows * g.gdn_value_width * 2) + _align(chunked))


class _Gdn:
    def __init__(self, g: QwenHybridGeometry, max_rows: int = 64, fp8: bool = False, w8: str | None = None,
                 activation: str = "sigmoid", decode: bool | None = None, w8_parts: str = "both"):
        self.g = g
        self.activation = activation
        prefill = w8 is not None and check_w8_mode(w8) == "prefill"
        is_decode = (not prefill if w8 is not None else (True if fp8 else int(max_rows) <= CHUNKED_MIN_ROWS)) \
            if decode is None else bool(decode)
        self.replay_rows = max(int(max_rows), REPLAY_ROWS) if is_decode else REPLAY_ROWS
        self.replay_key = () if self.replay_rows == REPLAY_ROWS else (("replay_rows", self.replay_rows),)
        fixed = isinstance(g, Qwen4MoeGeometry)
        self.chunked = None if fixed or is_decode or int(max_rows) <= CHUNKED_MIN_ROWS else _GdnChunked(g, max_rows)
        c, v, p = g.gdn_conv_width, g.gdn_value_width, g.gdn_in_width
        self.c, self.v, self.p = c, v, p
        self.fp8 = bool(fp8)
        # w8 ("decode" / "prefill"): FP8-only projections (no BF16 weight operands).
        self.w8 = w8
        # Rows the decode programs' FP8 GEMV covers (the launch's ``fp8_rows``); W8A16 above.
        self.fp8_decode_rows = FP8_DECODE_ROWS
        if w8 is None:
            self.in_proj = projection(p, g.hidden, self.fp8, fixed_bf16=fixed,
                                      fixed_tiles=qwen4moe_decode_tiles(p, g.hidden) if fixed else ())
            self.o_proj = projection(g.hidden, v, self.fp8, fixed_bf16=fixed,
                                     fixed_tiles=qwen4moe_decode_tiles(g.hidden, v) if fixed else ())
        else:
            rows = int(max_rows) if prefill else None
            # w8_parts "in" / "out": only that projection is FP8-only, the other keeps the
            # checkpoint BF16 weight (``_GdnW8Mixed``).
            self.w8_parts = check_w8_parts(w8_parts)
            # Qwen4 MoE decode programs run the FP8 GEMV to their whole capacity (m128 too), so
            # every decode width reduces K in one order; Flash Next keeps FP8_DECODE_ROWS.
            if fixed and not prefill:
                self.fp8_decode_rows = max(int(max_rows), FP8_DECODE_ROWS)
            decode_rows = None if prefill else self.fp8_decode_rows
            # The block-FP8 (W8A8) GEMM wants whole 128-row blocks; Flash Next P = 16480 and
            # Qwen4 MoE P = 12352 (96.5 blocks) are not, so their prefill in_proj is W8A16 only.
            self.in_proj = ((Fp8Projection(p, g.hidden, prefill_rows=rows, decode_rows=decode_rows)
                             if rows is None or p % 128 == 0 else _PrefillW8A16(p, g.hidden)) if w8_parts != "out"
                            else projection(p, g.hidden, False, fixed_bf16=fixed,
                                            fixed_tiles=qwen4moe_decode_tiles(p, g.hidden) if fixed else ()))
            self.o_proj = (Fp8Projection(g.hidden, v, prefill_rows=rows, decode_rows=decode_rows) if w8_parts != "in"
                           else projection(g.hidden, v, False, fixed_bf16=fixed,
                                           fixed_tiles=qwen4moe_decode_tiles(g.hidden, v) if fixed else ()))
        self.conv = Qwen4GdnConv(channels=c, proj_width=p)
        self.conv_state = GlmfKdaConvState(channels=c, proj_width=p)
        self.recurrent = Qwen4GdnRecurrent(heads=g.gdn_value_heads, key_heads=g.gdn_key_heads, ab_stride=p,
                                           replay_rows=self.replay_rows)
        self.norm = Qwen4GdnGatedNorm(heads=g.gdn_value_heads, eps=g.norm_eps, gate_stride=p,
                                      activation=activation)
        self.replay = gdn_replay_layout(g.gdn_key_heads, g.gdn_value_heads, c, self.replay_rows)
        # Speculative steps (replay records) are decode-capacity programs only.
        self.spec = is_decode

    def key(self) -> tuple:
        key = (self.in_proj.key(), self.o_proj.key(), self.g, self.fp8,
               None if self.chunked is None else self.chunked.key())
        if self.activation != "sigmoid":
            key = (*key, "gate", self.activation)
        key = key if self.w8 is None else (*key, "w8", self.w8)
        if self.w8 is not None and self.w8_parts != "both":
            key = (*key, "w8_parts", self.w8_parts)
        return key + self.replay_key

    def chunked_bytes(self) -> int:
        return 0 if self.chunked is None else self.chunked.nbytes

    def scratch_bytes(self, rows: int) -> int:
        """``gdn_scratch_bytes``, then (FP8-only prefill programs) the W8A8 quantized rows."""
        extra = 0
        if self.w8 is not None:
            extra = max(getattr(proj, "prefill_scratch_bytes", lambda _: 0)(rows)
                        for proj in (self.in_proj, self.o_proj))
        return gdn_scratch_bytes(self.g, rows, self.chunked_bytes()) + extra

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, conv_w: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out: cute.Pointer, conv_state: cute.Pointer,
                 state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, w_in, w_in, w_in, conv_w, a_log, dt_bias, norm_w, w_out, w_out, w_out, conv_state, state,
                  slots, seq_first, out, state, scratch, rows, Int32(0), stream)

    @cute.jit
    def body(self, x: cute.Pointer, w_in: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer,
             conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer,
             w_out: cute.Pointer, w_out_fp8: cute.Pointer, w_out_scale: cute.Pointer, conv_state: cute.Pointer,
             state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
             replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        c, v, p = self.c, self.v, self.p
        m = Int64(rows)
        base = Int64(scratch.toint())
        qkv_off = base + _align_i64(m * Int64(p * 2))
        o_off = qkv_off + _align_i64(m * Int64(c * 2))
        y_off = o_off + _align_i64(m * Int64(v * 2))
        bf16 = cutlass.BFloat16
        proj = _ptr(bf16, base)
        self.in_proj(x, w_in, w_in_fp8, w_in_scale, proj, rows, stream, live_rows_ptr=live_rows_ptr)
        self.core(conv_w, a_log, dt_bias, norm_w, conv_state, state, slots, seq_first, replay, scratch, rows, spec,
                  stream, live_rows_ptr=live_rows_ptr)
        self.o_proj(_ptr(bf16, y_off), w_out, w_out_fp8, w_out_scale, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def core(self, conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer,
             conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
             replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        """In-projection rows (scratch) -> conv, recurrence, gated norm -> y (scratch)."""
        c, v, p = self.c, self.v, self.p
        m = Int64(rows)
        base = Int64(scratch.toint())
        qkv_off = base + _align_i64(m * Int64(p * 2))
        o_off = qkv_off + _align_i64(m * Int64(c * 2))
        y_off = o_off + _align_i64(m * Int64(v * 2))
        bf16 = cutlass.BFloat16
        proj = _ptr(bf16, base)
        self.conv._launch(proj, conv_w, conv_state, slots, seq_first, _ptr(bf16, qkv_off), rows, stream,
                          live_rows_ptr=live_rows_ptr)
        # spec 0: the conv window advances in place; otherwise the rows go to the replay record.
        self.conv_state(proj, conv_state, slots, seq_first,
                        _ptr(bf16, Int64(replay.toint()) + Int64(self.replay["proj"])), spec, rows, stream,
                        live_rows_ptr=live_rows_ptr)
        z = _ptr(bf16, base + Int64(c * 2))
        b_raw = _ptr(bf16, base + Int64((c + v) * 2), 2)
        a_raw = _ptr(bf16, base + Int64((c + v + self.g.gdn_value_heads) * 2), 2)
        if cutlass.const_expr(self.chunked is None):
            self.recurrent._launch(_ptr(bf16, qkv_off), a_raw, b_raw, a_log, dt_bias, state, slots,
                                   _ptr(bf16, o_off), replay, spec, rows, stream, live_rows_ptr=live_rows_ptr)
        else:
            if rows > Int32(CHUNKED_MIN_ROWS):
                self.chunked(_ptr(bf16, qkv_off), a_raw, b_raw, a_log, dt_bias, state, slots, _ptr(bf16, o_off),
                             y_off + _align_i64(m * Int64(v * 2)), p, rows, stream)
            else:
                self.recurrent._launch(_ptr(bf16, qkv_off), a_raw, b_raw, a_log, dt_bias, state, slots,
                                       _ptr(bf16, o_off), replay, spec, rows, stream, live_rows_ptr=live_rows_ptr)
        self.norm._launch(_ptr(bf16, o_off), z, norm_w, _ptr(bf16, y_off), rows, stream, live_rows_ptr=live_rows_ptr)


class _GdnSpec(_Gdn):
    """The BF16 decode-capacity GDN layer with the speculative replay record."""

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, conv_w: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out: cute.Pointer, conv_state: cute.Pointer,
                 state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.body(x, w_in, w_in, w_in, conv_w, a_log, dt_bias, norm_w, w_out, w_out, w_out, conv_state, state,
                  slots, seq_first, out, replay, scratch, rows, spec, stream)


class _GdnSpecLive:
    def __init__(self, inner: _GdnSpec):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, conv_w: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out: cute.Pointer, conv_state: cute.Pointer,
                 state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.inner.body(x, w_in, w_in, w_in, conv_w, a_log, dt_bias, norm_w, w_out, w_out, w_out, conv_state, state,
                        slots, seq_first, out, replay, scratch, rows, spec, stream, live_rows_ptr=live_rows_ptr)


class _GdnFp8(_Gdn):
    """The GDN layer with FP8 in/out projections for decode rows (live rows up to the
    decode capacity read the E4M3 copies, more rows the BF16 weights) and the
    speculative replay record."""

    def __init__(self, g: QwenHybridGeometry, max_rows: int = 64, activation: str = "sigmoid",
                 decode: bool | None = None):
        super().__init__(g, max_rows, fp8=True, activation=activation, decode=True if decode is None else decode)
        if not self.spec:
            raise ValueError("FP8 GDN programs are decode capacities (speculative replay)")

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer,
                 conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer,
                 w_out: cute.Pointer, w_out_fp8: cute.Pointer, w_out_scale: cute.Pointer, conv_state: cute.Pointer,
                 state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.body(x, w_in, w_in_fp8, w_in_scale, conv_w, a_log, dt_bias, norm_w, w_out, w_out_fp8, w_out_scale,
                  conv_state, state, slots, seq_first, out, replay, scratch, rows, spec, stream)


class _GdnFp8Live:
    def __init__(self, inner: _GdnFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer,
                 conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer,
                 w_out: cute.Pointer, w_out_fp8: cute.Pointer, w_out_scale: cute.Pointer, conv_state: cute.Pointer,
                 state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.inner.body(x, w_in, w_in_fp8, w_in_scale, conv_w, a_log, dt_bias, norm_w, w_out, w_out_fp8, w_out_scale,
                        conv_state, state, slots, seq_first, out, replay, scratch, rows, spec, stream,
                        live_rows_ptr=live_rows_ptr)


class _GdnW8(_Gdn):
    """The GDN layer over FP8-only in/out projections (``Fp8Projection``, no BF16 copies)."""

    @cute.jit
    def body_w8(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, conv_w: cute.Pointer,
                a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out_fp8: cute.Pointer,
                w_out_scale: cute.Pointer, conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer,
                seq_first: cute.Pointer, out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer,
                rows: Int32, spec: Int32, fp8_rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        c, v, p = self.c, self.v, self.p
        m = Int64(rows)
        base = Int64(scratch.toint())
        y_off = base + _align_i64(m * Int64(p * 2)) + _align_i64(m * Int64(c * 2)) + _align_i64(m * Int64(v * 2))
        # W8A8 quantized rows (prefill programs) after the chunked recurrence's workspace.
        qscratch = y_off + _align_i64(m * Int64(v * 2)) + Int64(_align(self.chunked_bytes()))
        if cutlass.const_expr(live_rows_ptr is None):
            self.in_proj(x, w_in_fp8, w_in_scale, _ptr(cutlass.BFloat16, base), rows, fp8_rows, qscratch, stream)
            self.core(conv_w, a_log, dt_bias, norm_w, conv_state, state, slots, seq_first, replay, scratch, rows, spec,
                      stream)
            self.o_proj(_ptr(cutlass.BFloat16, y_off), w_out_fp8, w_out_scale, out, rows, fp8_rows, qscratch, stream)
        else:
            self.in_proj(x, w_in_fp8, w_in_scale, _ptr(cutlass.BFloat16, base), rows, fp8_rows, qscratch, stream,
                         live_rows_ptr=live_rows_ptr)
            self.core(conv_w, a_log, dt_bias, norm_w, conv_state, state, slots, seq_first, replay, scratch, rows, spec,
                      stream, live_rows_ptr=live_rows_ptr)
            self.o_proj(_ptr(cutlass.BFloat16, y_off), w_out_fp8, w_out_scale, out, rows, fp8_rows, qscratch, stream,
                        live_rows_ptr=live_rows_ptr)


class _GdnW8Decode(_GdnW8):
    """Decode capacities (speculative replay record; FP8 GEMV to the decode capacity, W8A16 above)."""

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, conv_w: cute.Pointer,
                 a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out_fp8: cute.Pointer,
                 w_out_scale: cute.Pointer, conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer,
                 seq_first: cute.Pointer, out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.body_w8(x, w_in_fp8, w_in_scale, conv_w, a_log, dt_bias, norm_w, w_out_fp8, w_out_scale, conv_state,
                     state, slots, seq_first, out, replay, scratch, rows, spec, Int32(self.fp8_decode_rows), stream)


class _GdnW8DecodeLive:
    def __init__(self, inner: _GdnW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, conv_w: cute.Pointer,
                 a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out_fp8: cute.Pointer,
                 w_out_scale: cute.Pointer, conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer,
                 seq_first: cute.Pointer, out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.inner.body_w8(x, w_in_fp8, w_in_scale, conv_w, a_log, dt_bias, norm_w, w_out_fp8, w_out_scale, conv_state,
                           state, slots, seq_first, out, replay, scratch, rows, spec,
                           Int32(self.inner.fp8_decode_rows), stream,
                           live_rows_ptr=live_rows_ptr)


class _GdnW8Prefill(_GdnW8):
    """Prefill capacities (chunked recurrence above 64 rows; W8A16, or W8A8 on ``fp8_rows``)."""

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, conv_w: cute.Pointer,
                 a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out_fp8: cute.Pointer,
                 w_out_scale: cute.Pointer, conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer,
                 seq_first: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 stream: cuda.CUstream):
        self.body_w8(x, w_in_fp8, w_in_scale, conv_w, a_log, dt_bias, norm_w, w_out_fp8, w_out_scale, conv_state,
                     state, slots, seq_first, out, state, scratch, rows, Int32(0), fp8_rows, stream)


class _GdnW8Mixed(_Gdn):
    """The GDN layer with ONE FP8-only projection (``w8_parts`` "in" or "out", ``Fp8Projection``)
    and the other the checkpoint's BF16 weight (the same projection as the BF16 programs).
    ``w_in_a``/``w_in_b`` and ``w_out_a``/``w_out_b`` are the E4M3 values and scales of the FP8
    part, or the BF16 weight twice for the BF16 part."""

    @cute.jit
    def body_mixed(self, x: cute.Pointer, w_in_a: cute.Pointer, w_in_b: cute.Pointer, conv_w: cute.Pointer,
                   a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out_a: cute.Pointer,
                   w_out_b: cute.Pointer, conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer,
                   seq_first: cute.Pointer, out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer,
                   rows: Int32, spec: Int32, fp8_rows: Int32, stream: cuda.CUstream,
                   live_rows_ptr: cute.Pointer | None = None):
        c, v, p = self.c, self.v, self.p
        m = Int64(rows)
        base = Int64(scratch.toint())
        y_off = base + _align_i64(m * Int64(p * 2)) + _align_i64(m * Int64(c * 2)) + _align_i64(m * Int64(v * 2))
        qscratch = y_off + _align_i64(m * Int64(v * 2)) + Int64(_align(self.chunked_bytes()))
        proj = _ptr(cutlass.BFloat16, base)
        y = _ptr(cutlass.BFloat16, y_off)
        if cutlass.const_expr(self.w8_parts == "out"):
            self.in_proj(x, w_in_a, w_in_a, w_in_a, proj, rows, stream, live_rows_ptr=live_rows_ptr)
        elif cutlass.const_expr(live_rows_ptr is None):
            self.in_proj(x, w_in_a, w_in_b, proj, rows, fp8_rows, qscratch, stream)
        else:
            self.in_proj(x, w_in_a, w_in_b, proj, rows, fp8_rows, qscratch, stream, live_rows_ptr=live_rows_ptr)
        self.core(conv_w, a_log, dt_bias, norm_w, conv_state, state, slots, seq_first, replay, scratch, rows, spec,
                  stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(self.w8_parts == "in"):
            self.o_proj(y, w_out_a, w_out_a, w_out_a, out, rows, stream, live_rows_ptr=live_rows_ptr)
        elif cutlass.const_expr(live_rows_ptr is None):
            self.o_proj(y, w_out_a, w_out_b, out, rows, fp8_rows, qscratch, stream)
        else:
            self.o_proj(y, w_out_a, w_out_b, out, rows, fp8_rows, qscratch, stream, live_rows_ptr=live_rows_ptr)


class _GdnW8InDecode(_GdnW8Mixed):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, conv_w: cute.Pointer,
                 a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out: cute.Pointer,
                 conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32,
                 stream: cuda.CUstream):
        self.body_mixed(x, w_in_fp8, w_in_scale, conv_w, a_log, dt_bias, norm_w, w_out, w_out, conv_state, state,
                        slots, seq_first, out, replay, scratch, rows, spec, Int32(self.fp8_decode_rows), stream)


class _GdnW8InDecodeLive:
    def __init__(self, inner: _GdnW8InDecode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, conv_w: cute.Pointer,
                 a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out: cute.Pointer,
                 conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.inner.body_mixed(x, w_in_fp8, w_in_scale, conv_w, a_log, dt_bias, norm_w, w_out, w_out, conv_state,
                              state, slots, seq_first, out, replay, scratch, rows, spec,
                              Int32(self.inner.fp8_decode_rows), stream, live_rows_ptr=live_rows_ptr)


class _GdnW8InPrefill(_GdnW8Mixed):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, conv_w: cute.Pointer,
                 a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out: cute.Pointer,
                 conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body_mixed(x, w_in_fp8, w_in_scale, conv_w, a_log, dt_bias, norm_w, w_out, w_out, conv_state, state,
                        slots, seq_first, out, state, scratch, rows, Int32(0), fp8_rows, stream)


class _GdnW8OutDecode(_GdnW8Mixed):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, conv_w: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out_fp8: cute.Pointer, w_out_scale: cute.Pointer,
                 conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32,
                 stream: cuda.CUstream):
        self.body_mixed(x, w_in, w_in, conv_w, a_log, dt_bias, norm_w, w_out_fp8, w_out_scale, conv_state, state,
                        slots, seq_first, out, replay, scratch, rows, spec, Int32(self.fp8_decode_rows), stream)


class _GdnW8OutDecodeLive:
    def __init__(self, inner: _GdnW8OutDecode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, conv_w: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out_fp8: cute.Pointer, w_out_scale: cute.Pointer,
                 conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.inner.body_mixed(x, w_in, w_in, conv_w, a_log, dt_bias, norm_w, w_out_fp8, w_out_scale, conv_state,
                              state, slots, seq_first, out, replay, scratch, rows, spec,
                              Int32(self.inner.fp8_decode_rows), stream, live_rows_ptr=live_rows_ptr)


class _GdnW8OutPrefill(_GdnW8Mixed):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, conv_w: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, norm_w: cute.Pointer, w_out_fp8: cute.Pointer, w_out_scale: cute.Pointer,
                 conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body_mixed(x, w_in, w_in, conv_w, a_log, dt_bias, norm_w, w_out_fp8, w_out_scale, conv_state, state,
                        slots, seq_first, out, state, scratch, rows, Int32(0), fp8_rows, stream)


_W8_LAUNCH = {
    # parts: (decode, decode live, prefill)
    "both": (lambda: _GdnW8Decode, lambda: _GdnW8DecodeLive, lambda: _GdnW8Prefill),
    "in": (lambda: _GdnW8InDecode, lambda: _GdnW8InDecodeLive, lambda: _GdnW8InPrefill),
    "out": (lambda: _GdnW8OutDecode, lambda: _GdnW8OutDecodeLive, lambda: _GdnW8OutPrefill),
}


def _compile_gdn_w8(g: QwenHybridGeometry, max_rows: int, mode: str,
                    activation: str = "sigmoid", norm_dtype: torch.dtype = torch.bfloat16,
                    live_rows: bool = False, parts: str = "both") -> AotProgram:
    prefill = check_w8_mode(mode) == "prefill"
    spec = not prefill
    if live_rows and prefill:
        raise ValueError("live_rows is supported only for decode qwen4_gdn programs")
    if prefill and max_rows <= CHUNKED_MIN_ROWS:
        raise ValueError("FP8-only GDN prefill programs require max_rows > CHUNKED_MIN_ROWS")
    decode_cls, live_cls, prefill_cls = (make() for make in _W8_LAUNCH[check_w8_parts(parts)])
    launch = (prefill_cls if prefill else decode_cls)(g, max_rows, w8=mode, activation=activation, decode=spec,
                                                      w8_parts=parts)
    program_launch = live_cls(launch) if live_rows else launch
    record = launch.replay["bytes"]
    h, c, v, p, heads = g.hidden, g.gdn_conv_width, g.gdn_value_width, g.gdn_in_width, g.gdn_value_heads
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        *(fp8_only_operands("w_in", p, h, prefill=prefill) if parts != "out" else
          (Operand("w_in", torch.bfloat16, f"[{p},{h}]", note="cat(in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)"),)),
        Operand("conv_w", torch.float32, f"[{c},4]", align=4),
        Operand("a_log", torch.float32, f"[{heads}]", align=4),
        Operand("dt_bias", torch.float32, f"[{heads}]", align=4),
        Operand("norm_w", norm_dtype, f"[{g.gdn_head_dim}]"),
        *(fp8_only_operands("w_out", h, v, prefill=prefill) if parts != "in" else
          (Operand("w_out", torch.bfloat16, f"[{h},{v}]"),)),
        Operand("conv_state", torch.bfloat16, f"[slots,3,{c}]", "inout", align=2),
        Operand("state", torch.float32, f"[slots,{heads},128,128]", "inout"),
        Operand("slots", torch.int32, "[rows]", align=4),
        Operand("seq_first", torch.int32, "[rows]", align=4),
        Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
        *((Operand("replay", torch.float32, f"[{record // 4}]", "out",
                   note="speculative replay record (gdn_replay_layout)"),) if spec else ()),
        Operand("scratch", torch.uint8, "[qwen4_gdn_scratch_bytes]", "scratch"),
    ), live_rows)
    scalars = (Scalar("rows"), Scalar("spec")) if spec else w8_scalars(True)
    return compile_program(
        program_launch, name=qwen_core_name(g, "gdn"), operands=operands, scalars=scalars,
        key=(max_rows, mode, launch.key()) + (() if norm_dtype == torch.bfloat16 else (str(norm_dtype),))
        + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "key_heads": g.gdn_key_heads, "value_heads": heads, "head_dim": g.gdn_head_dim,
                  "max_rows": max_rows, "in_width": p, "eps": g.norm_eps,
                  "fp8_weights": "only" if parts == "both" else parts, "mode": mode,
                  "fp8_gemv_rows": launch.fp8_decode_rows if not prefill else 0,
                  "chunked_min_rows": CHUNKED_MIN_ROWS if launch.chunked is not None else None,
                  "replay_rows": launch.replay_rows if spec else None, "replay_bytes": record if spec else None,
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": launch.scratch_bytes},
        doc=__doc__,
    )


def compile_qwen4_gdn_aot(g: QwenHybridGeometry = QWEN38_FLASH_NEXT, *, max_rows: int, fp8: bool = False,
                          fp8_only: str | None = None, activation: str = "sigmoid",
                          norm_dtype: torch.dtype = torch.bfloat16, decode: bool | None = None,
                          live_rows: bool = False, fp8_parts: str = "both") -> AotProgram:
    """One GDN layer for ``rows <= max_rows``; see the module docstring. ``fp8``
    adds ``w_in_fp8``/``w_in_scale`` and ``w_out_fp8``/``w_out_scale`` (E4M3 with
    FP32 128x128 block scales) after each BF16 weight for rows up to the program's
    decode capacity (``FP8_DECODE_ROWS``). ``fp8_only``
    (``"decode"`` for speculative decode programs, ``"prefill"`` for chunked prefill
    capacities > 64) takes those E4M3 weights and scales in place of the BF16 ones
    (no BF16 weight operand). ``decode=True`` keeps the decode structures (token-sequential
    recurrence and ``max_rows``-row replay record) for wide verify capacities > 64. ``fp8_parts``
    (with ``fp8_only``): "in" or "out" holds only that projection FP8-only and keeps the other's
    BF16 operand (``w_in`` / ``w_out``); geometry ``fp8_weights`` names the FP8 part."""
    if isinstance(g, Qwen4MoeGeometry) and (fp8 or activation != "sigmoid"):
        raise ValueError("Qwen4 MoE GDN takes BF16 or FP8-only projections and sigmoid gating")
    if check_w8_parts(fp8_parts) != "both" and fp8_only is None:
        raise ValueError("fp8_parts selects the FP8-only projections of an fp8_only program")
    if activation not in ("sigmoid", "silu"):
        raise ValueError("GDN output activation must be sigmoid or silu")
    if norm_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("GDN norm weights must be native BF16 or FP32")
    max_rows = int(max_rows)
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    if fp8_only is not None:
        if fp8:
            raise ValueError("fp8 and fp8_only are exclusive")
        if decode is not None and bool(decode) != (check_w8_mode(fp8_only) == "decode"):
            raise ValueError("decode disagrees with fp8_only mode")
        return _compile_gdn_w8(g, max_rows, fp8_only, activation, norm_dtype, live_rows=live_rows, parts=fp8_parts)
    spec = (True if fp8 else max_rows <= CHUNKED_MIN_ROWS) if decode is None else bool(decode)
    if live_rows and not spec:
        raise ValueError("live_rows is supported only for decode qwen4_gdn programs")
    launch = (_GdnFp8 if fp8 else _GdnSpec if spec else _Gdn)(g, max_rows, activation=activation, decode=spec)
    program_launch = (_GdnFp8Live(launch) if fp8 else _GdnSpecLive(launch)) if live_rows else launch
    chunked = 0 if launch.chunked is None else launch.chunked.nbytes
    record = launch.replay["bytes"]
    h, c, v, p, heads = g.hidden, g.gdn_conv_width, g.gdn_value_width, g.gdn_in_width, g.gdn_value_heads
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("w_in", torch.bfloat16, f"[{p},{h}]",
                note="cat(in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)"),
        *(fp8_operands("w_in", p, h) if fp8 else ()),
        Operand("conv_w", torch.float32, f"[{c},4]", align=4),
        Operand("a_log", torch.float32, f"[{heads}]", align=4),
        Operand("dt_bias", torch.float32, f"[{heads}]", align=4),
        Operand("norm_w", norm_dtype, f"[{g.gdn_head_dim}]"),
        Operand("w_out", torch.bfloat16, f"[{h},{v}]"),
        *(fp8_operands("w_out", h, v) if fp8 else ()),
        Operand("conv_state", torch.bfloat16, f"[slots,3,{c}]", "inout", align=2),
        Operand("state", torch.float32, f"[slots,{heads},128,128]", "inout"),
        Operand("slots", torch.int32, "[rows]", align=4),
        Operand("seq_first", torch.int32, "[rows]", align=4),
        Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
        *((Operand("replay", torch.float32, f"[{record // 4}]", "out",
                   note="speculative replay record (gdn_replay_layout)"),) if spec else ()),
        Operand("scratch", torch.uint8, "[qwen4_gdn_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        program_launch, name=qwen_core_name(g, "gdn"), operands=operands,
        scalars=(Scalar("rows"), Scalar("spec")) if spec else (Scalar("rows"),),
        key=(max_rows, launch.key()) + (() if norm_dtype == torch.bfloat16 else (str(norm_dtype),))
        + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "key_heads": g.gdn_key_heads, "value_heads": heads, "head_dim": g.gdn_head_dim,
                  "max_rows": max_rows, "in_width": p, "eps": g.norm_eps, "fp8_weights": fp8,
                  "chunked_min_rows": CHUNKED_MIN_ROWS if chunked else None,
                  "replay_rows": launch.replay_rows if spec else None, "replay_bytes": record if spec else None,
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: gdn_scratch_bytes(g, rows, chunked)},
        doc=__doc__,
    )


class _GdnCommit:
    def __init__(self, g: QwenHybridGeometry, replay_rows: int = REPLAY_ROWS):
        self.g = g
        c = g.gdn_conv_width
        self.recurrent = Qwen4GdnCommit(heads=g.gdn_value_heads, key_heads=g.gdn_key_heads, channels=c,
                                        replay_rows=replay_rows)
        self.conv = Qwen4GdnConvCommit(heads=g.gdn_value_heads, key_heads=g.gdn_key_heads, channels=c,
                                       replay_rows=replay_rows)

    @cute.jit
    def __call__(self, state: cute.Pointer, conv_state: cute.Pointer, replay: cute.Pointer, tables: cute.Pointer,
                 sequences: Int32, layers: Int32, slots: Int32, stream: cuda.CUstream):
        self.recurrent(state, replay, tables, sequences, layers, slots, stream)
        self.conv(conv_state, replay, tables, sequences, layers, slots, stream)


def compile_qwen4_gdn_commit_aot(g: QwenHybridGeometry = QWEN38_FLASH_NEXT, *,
                                 replay_rows: int = REPLAY_ROWS) -> AotProgram:
    """Verify-by-replay for the GDN layers: after a speculative decode step
    (``qwen4_gdn`` with ``spec`` = 1, which records each row's replay inputs and
    leaves the state alone), apply each sequence's accepted rows to its
    recurrent and conv state in every GDN layer.

    ``state`` FP32 ``[layers, slots, 48, 128, 128]`` and ``conv_state`` BF16
    ``[layers, slots, 3, C]`` (the layers' pools back to back), ``replay`` the
    layers' records back to back (``replay_bytes`` each), ``tables`` i32
    ``[3, sequences]``: state slot (negative: skip), first step row and
    accepted rows per sequence. The recurrent update repeats ``qwen4_gdn``'s
    arithmetic, so the state is bit-identical to serial steps over those rows.
    """
    r = int(replay_rows)
    if r <= 0:
        raise ValueError("replay_rows must be positive")
    launch = _GdnCommit(g, replay_rows=r)
    heads, c = g.gdn_value_heads, g.gdn_conv_width
    record = gdn_replay_layout(g.gdn_key_heads, heads, c, r)["bytes"]
    return compile_program(
        launch, name=qwen_core_name(g, "gdn_commit"),
        operands=(Operand("state", torch.float32, f"[layers,slots,{heads},128,128]", "inout"),
                  Operand("conv_state", torch.bfloat16, f"[layers,slots,3,{c}]", "inout", align=2),
                  Operand("replay", torch.float32, f"[layers,{record // 4}]"),
                  Operand("tables", torch.int32, "[3,sequences]", align=4)),
        scalars=(Scalar("sequences"), Scalar("layers"), Scalar("slots")),
        key=(heads, g.gdn_key_heads, c, r),
        geometry={"value_heads": heads, "key_heads": g.gdn_key_heads, "channels": c, "replay_rows": r,
                  "replay_bytes": record},
        doc=compile_qwen4_gdn_commit_aot.__doc__,
    )
