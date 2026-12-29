"""Native AOT Qwen 3.8 Flash Next (``qwen4_exp``) coordinator programs, family ``qwen4``.

Weights are BF16 (every Qwen checkpoint stores the coordinator tensors in
BF16); ``H`` hidden 2560, ``C = 4H`` the four hyper-connection streams of a
row, ``R`` the hyper-connection rank 320. ``rows`` is the live row count;
scratch regions are laid out from it (size with the capacity), each
1024-byte aligned. Arithmetic and rounding: see ``_qwen4_kernels``.

Hyper-connections (``Qwen4ExpTextGatedResidual``; streams BF16 ``[rows,4,H]``)::

    qwen4_hc_pre       residual [rows,4,H] in, norm bf16 [C] (hc_norm), w_di bf16 [R+4,C]
                       (cat(input_mix_weight_down, block_inject_weight)), w_up bf16 [C,R]
                       (input_mix_weight_up), y bf16 [rows,H] out (sublayer input),
                       inject bf16 [rows,4] out, scratch
    qwen4_hc_post_pre  x bf16 [rows,H] (sublayer output), residual [rows,4,H], inject bf16
                       [rows,4] inout (the finished site's weights in, the next site's out),
                       norm, w_di, w_up (next site), residual_out [rows,4,H] out, y out, scratch
    qwen4_hc_post      x, residual, inject, out [rows,4,H] (the last sublayer)
    qwen4_head         streams [rows,4,H], norm, w_down bf16 [R,C], w_up (hyper_connection_mixer),
                       out bf16 [rows,H] (lm_head input; this model has no final norm), scratch

MoE front: ``qwen4_router_scores`` (FP32 logits ``x @ gate^T``; the native
softmax top-10 rounds them to BF16 first, as the reference's BF16 linear),
``qwen4_shared`` (shared expert with its sigmoid gate: ``w_gate_up`` bf16
[1296,H] = cat(gate_proj, up_proj, shared_expert_gate, 15 zero rows),
``w_down`` bf16 [H,640], out = bf16(bf16(sigmoid(g)) * down(swiglu))),
``qwen4_expert_input_quant`` (FP8 K32 wire rows), ``qwen4_add``.

PLE (layer 1, ``Qwen4ExpTextPLELayer``) ``qwen4_ple_{bf16,fp8}``::

    streams    bf16 [rows,4,H]           inout  += the PLE output
    ids        i64  [rows,16]            in     table row of each n-gram head (host hashed)
    table      bf16|fp8 [T,160]          in     the n-gram table (device or host-mapped)
    scale      f32  [1]                  in     FP8 table scale (ignored for BF16)
    w_kv       bf16 [C+H,H]              in     cat(key_proj, value_proj)
    norm_key, norm_query, norm_conv bf16 [C]
    conv_w     f32  [C,4]                in     ple.conv1d.weight (dilation 3)
    conv_state bf16 [slots,9,C]          inout  the sequence's last 9 norm_conv(gv) rows
    slots, seq_first i32 [rows]          in     as the GDN program
    replay     bf16 [64,C]               out    speculative steps: every row's norm_conv(gv)
    scratch
    rows, spec int32                            spec != 0 (rows <= 64) leaves conv_state as it was
                                                and records the rows for ``qwen4_ple_commit``
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from ._common import QWEN38_FLASH_NEXT, AotProgram, Operand, Qwen4Geometry, Qwen4MoeGeometry, Scalar, compile_program, qwen_core_name, \
    qwen4moe_decode_tiles, qwen4moe_split_k
from . import _qwen4moe_splitk as splitk
from ._live_rows import with_live_rows
from ._qwen4_hc_fused import (
    Qwen4HcNormFast,
    Qwen4TmaHcUpMix,
)
from ._qwen4_kernels import (
    Qwen4Add,
    Qwen4AddPostNorm,
    Qwen4HcGate,
    Qwen4HcMix,
    Qwen4HcPost,
    Qwen4MtpNorm,
    Qwen4PleConv,
    Qwen4PleCommit,
    Qwen4PleConvState,
    Qwen4PleGate,
    Qwen4PleGather,
    Qwen4ScaleLiveRows,
    Qwen4SharedGate,
    Qwen4SwiGLU,
)
from ._qwen4_tp2 import Fp32SharedGate, fp32_output

__all__ = [
    "compile_qwen4_add_aot",
    "compile_qwen4_add_post_norm_aot",
    "compile_qwen4_hc_normed_aot",
    "compile_qwen4_expert_input_quant_aot",
    "compile_qwen4_hc_post_aot",
    "compile_qwen4_hc_post_pre_aot",
    "compile_qwen4_hc_pre_aot",
    "compile_qwen4_head_aot",
    "compile_qwen4_head_fp8_aot",
    "compile_qwen4_mtp_feedback_aot",
    "compile_qwen4_ple_aot",
    "compile_qwen4_ple_commit_aot",
    "compile_qwen4_router_scores_aot",
    "compile_qwen4_prefill_router_scores_aot",
    "compile_qwen4_shared_aot",
    "hc_scratch_bytes",
    "mtp_feedback_scratch_bytes",
    "ple_scratch_bytes",
    "shared_scratch_bytes",
]

_ALIGN = 1024
SHARED_ROWS = 1296


def _align(value: int) -> int:
    return (int(value) + _ALIGN - 1) // _ALIGN * _ALIGN


@cute.jit
def _align_i64(value: Int64) -> Int64:
    return (value + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)


def _ptr(dtype, address: Int64, align: int = 16):
    return cute.make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)


def _projection(n: int, k: int, out_dtype=cutlass.BFloat16, *, geometry=None, decode_rows: int | None = None):
    """``decode_rows``: one kernel to that many rows; without it the crossover may lie inside the decode budget."""
    from b12x.gemm.bf16_gemv._skinny import RoutedBf16Projection, TmaBf16Projection

    if isinstance(geometry, Qwen4MoeGeometry):
        # One accumulation order from a single token through prefill and verify: the row
        # tiles only retile prefill_config's K16 MMA fold.
        return TmaBf16Projection(
            n, k, out_dtype=out_dtype,
            tiles_by_rows=qwen4moe_decode_tiles(n, k, head_split=geometry.kv_heads == 1),
        )
    # K = R (320) has no skinny GEMV split (K/8 = 40 threads); the TMA route serves every row count.
    if (k // 8) % 32:
        return TmaBf16Projection(n, k, out_dtype=out_dtype)
    return RoutedBf16Projection(n, k, out_dtype=out_dtype, max_skinny_rows=decode_rows)


def _key(projection) -> tuple:
    return projection.key() if hasattr(projection, "key") else (projection.n, projection.k,
                                                                tuple(sorted(projection.config.items())))


# ---------------------------------------------------------------------------
# Hyper-connections
# ---------------------------------------------------------------------------


def _hc_splits(g: Qwen4Geometry, inject: bool) -> int:
    """Qwen4 MoE's fixed K partition of the HC down projection (1: unsplit)."""
    if not isinstance(g, Qwen4MoeGeometry):
        return 1
    return qwen4moe_split_k(g.hc_lowrank + (g.hc_count if inject else 0), g.hc_width)


def hc_scratch_bytes(g: Qwen4Geometry, rows: int, inject: bool = True) -> int:
    """normed [rows,C], d [rows,R(+4)], a [rows,R], u [rows,C] (BF16). A split HC down's FP32
    partials [split,rows,R(+4)] share u's region: the fold consumes them before HC up writes u."""
    rows = max(int(rows), 1)
    c, r = g.hc_width, g.hc_lowrank
    d_width = r + (g.hc_count if inject else 0)
    splits = _hc_splits(g, inject)
    u = rows * c * 2
    if splits > 1:
        u = max(u, splitk.partial_bytes(d_width, splits, rows))
    return _align(rows * c * 2) + _align(rows * d_width * 2) + _align(rows * r * 2) + _align(u)


# DECODE_ROWS (decode and verify) ends at 128 rows. Every launch up to it runs ``_Hc``'s decode route,
# whatever its width (duel #717, gate 2); exact launches above it are prefill and run the prefill route.
HC_DECODE_MAX_ROWS = 128
# Prefill row tiles of Qwen4 MoE's split HC down [260, 8192]: three 96-column tiles read the normed streams
# three times, where 64-column tiles need a fifth one for the last 4 columns.
HC_PREFILL_DOWN_TILES = {"warp_layout": (8, 1), "tile_m": 128, "tile_n": 96, "num_stages": 3}


class _Hc:
    """Norm (optionally after the previous site's post), low-rank mix, and the injection weights.

    The decode route's ``Qwen4TmaHcUpMix`` has 16-row tiles, which spread a few rows over many SMs and
    save a launch. At prefill widths those tiles load ``w_up`` once every 16 rows, and that traffic
    sets the time (#1116), so the prefill route has larger tiles and leaves ``Qwen4HcMix`` a launch of
    its own. Both routes take the same K16 products in the same order and round at the same points:
    a row has the same bits in either.
    """

    def __init__(self, g: Qwen4Geometry, *, post: bool, inject: bool, prefill: bool = True):
        self.g, self.post, self.inject = g, post, inject
        c, r = g.hc_width, g.hc_lowrank
        self.d_width = r + (g.hc_count if inject else 0)
        self.splits = _hc_splits(g, inject)
        self.norm = Qwen4HcNormFast(g.hidden, g.hc_count, g.norm_eps, post, use_pdl=True)
        if self.splits > 1:
            # Fixed K partition; FoldHcGate computes d and absorbs Qwen4HcGate
            # uniformly across all row counts (singleton, batched, and live_rows).
            self.di = splitk.SplitKBf16Projection(
                self.d_width, c, self.splits, qwen4moe_decode_tiles(self.d_width, c), use_pdl=True
            )
            self.gate = splitk.FoldHcGate(r, g.hc_count, self.splits, inject, use_pdl=True)
        else:
            self.di = _projection(self.d_width, c, geometry=g)
            self.gate = Qwen4HcGate(r, g.hc_count, inject, use_pdl=True)
        self.up_mix = Qwen4TmaHcUpMix(
            g.hidden, g.hc_count, r, tile_m=16, tile_n_h=16, tile_k=64, num_stages=4, use_pdl=True
        )
        self.prefill = bool(prefill)
        if self.prefill:
            from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection

            self.prefill_di = self.di
            if self.splits > 1:
                self.prefill_di = splitk.SplitKBf16Projection(self.d_width, c, self.splits, use_pdl=True,
                                                              **HC_PREFILL_DOWN_TILES)
            self.prefill_up = TmaBf16Projection(c, r, tiles_by_rows=(), use_pdl=True)
            self.prefill_mix = Qwen4HcMix(g.hidden, g.hc_count)

    def key(self) -> tuple:
        prefill = (HC_DECODE_MAX_ROWS, _key(self.prefill_di), _key(self.prefill_up)) if self.prefill else ()
        return (self.g, self.post, self.inject, self.norm.key(), _key(self.di), self.up_mix.key()) + prefill

    @cute.jit
    def body(self, delta: cute.Pointer, residual: cute.Pointer, inject: cute.Pointer, norm: cute.Pointer,
             w_di: cute.Pointer, w_up: cute.Pointer, residual_out: cute.Pointer, y: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        g = self.g
        m = Int64(rows)
        base = Int64(scratch.toint())
        normed = _ptr(cutlass.BFloat16, base)
        self.norm._launch(delta, residual, inject, norm, residual_out, normed, rows, stream,
                          live_rows_ptr=live_rows_ptr)
        self._tail(normed, inject, w_di, w_up, y, scratch, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def _tail(self, normed: cute.Pointer, inject: cute.Pointer, w_di: cute.Pointer, w_up: cute.Pointer,
              y: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
              live_rows_ptr: cute.Pointer | None = None):
        """Everything after the norm: down projection, gate (writes ``inject``), up projection and mix."""
        if cutlass.const_expr(self.prefill and live_rows_ptr is None):
            if rows <= Int32(HC_DECODE_MAX_ROWS):
                self._decode_route(normed, inject, w_di, w_up, y, scratch, rows, stream)
            else:
                self._prefill_route(normed, inject, w_di, w_up, y, scratch, rows, stream)
        else:
            self._decode_route(normed, inject, w_di, w_up, y, scratch, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def _decode_route(self, normed: cute.Pointer, inject: cute.Pointer, w_di: cute.Pointer, w_up: cute.Pointer,
                      y: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                      live_rows_ptr: cute.Pointer | None = None):
        a, _ = self._down_gate(self.di, normed, inject, w_di, scratch, rows, stream, live_rows_ptr=live_rows_ptr)
        self.up_mix._launch(a, w_up, normed, y, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def _prefill_route(self, normed: cute.Pointer, inject: cute.Pointer, w_di: cute.Pointer, w_up: cute.Pointer,
                       y: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        a, u = self._down_gate(self.prefill_di, normed, inject, w_di, scratch, rows, stream)
        self.prefill_up(a, w_up, u, rows, stream)
        self.prefill_mix._launch(u, normed, y, rows, stream)

    @cute.jit
    def _down_gate(self, di, normed: cute.Pointer, inject: cute.Pointer, w_di: cute.Pointer, scratch: cute.Pointer,
                   rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        """``di`` and the gate; the gate's ``a`` and the free ``u`` region (``hc_scratch_bytes``)."""
        g = self.g
        m = Int64(rows)
        base = Int64(scratch.toint())
        d_off = base + _align_i64(m * Int64(g.hc_width * 2))
        a_off = d_off + _align_i64(m * Int64(self.d_width * 2))
        u_off = a_off + _align_i64(m * Int64(g.hc_lowrank * 2))
        bf16 = cutlass.BFloat16
        if cutlass.const_expr(self.splits > 1):
            part = _ptr(cutlass.Float32, u_off)
            di(normed, w_di, part, rows, stream, live_rows_ptr=live_rows_ptr)
            self.gate._launch(part, _ptr(bf16, a_off), inject, rows, stream, live_rows_ptr=live_rows_ptr)
        else:
            di(normed, w_di, _ptr(bf16, d_off), rows, stream, live_rows_ptr=live_rows_ptr)
            self.gate._launch(_ptr(bf16, d_off), _ptr(bf16, a_off), inject, rows, stream,
                              live_rows_ptr=live_rows_ptr)
        return _ptr(bf16, a_off), _ptr(bf16, u_off)


class _HcPre(_Hc):
    def __init__(self, g: Qwen4Geometry):
        super().__init__(g, post=False, inject=True)

    @cute.jit
    def __call__(self, residual: cute.Pointer, norm: cute.Pointer, w_di: cute.Pointer, w_up: cute.Pointer,
                 y: cute.Pointer, inject: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(residual, residual, inject, norm, w_di, w_up, residual, y, scratch, rows, stream)


class _HcPreLive:
    def __init__(self, inner: _HcPre):
        self.inner = inner

    @cute.jit
    def __call__(self, residual: cute.Pointer, norm: cute.Pointer, w_di: cute.Pointer, w_up: cute.Pointer,
                 y: cute.Pointer, inject: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.body(residual, residual, inject, norm, w_di, w_up, residual, y, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


class _HcPostPre(_Hc):
    def __init__(self, g: Qwen4Geometry):
        super().__init__(g, post=True, inject=True)

    @cute.jit
    def __call__(self, x: cute.Pointer, residual: cute.Pointer, inject: cute.Pointer, norm: cute.Pointer,
                 w_di: cute.Pointer, w_up: cute.Pointer, residual_out: cute.Pointer, y: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, residual, inject, norm, w_di, w_up, residual_out, y, scratch, rows, stream)


class _HcPostPreLive:
    def __init__(self, inner: _HcPostPre):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, residual: cute.Pointer, inject: cute.Pointer, norm: cute.Pointer,
                 w_di: cute.Pointer, w_up: cute.Pointer, residual_out: cute.Pointer, y: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(x, residual, inject, norm, w_di, w_up, residual_out, y, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


class _HcNormed(_Hc):
    """``hc_post_pre`` after its norm (#552 stage 3): the sublayer output was already posted and
    normed by ``add_post_norm``; this runs the down projection, gate, up projection and mix."""

    def __init__(self, g: Qwen4Geometry):
        super().__init__(g, post=True, inject=True, prefill=False)  # decode launches only

    def key(self) -> tuple:
        return ("normed",) + super().key()

    @cute.jit
    def __call__(self, normed: cute.Pointer, inject: cute.Pointer, w_di: cute.Pointer, w_up: cute.Pointer,
                 y: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._tail(normed, inject, w_di, w_up, y, scratch, rows, stream)


class _HcNormedLive:
    def __init__(self, inner: _HcNormed):
        self.inner = inner

    @cute.jit
    def __call__(self, normed: cute.Pointer, inject: cute.Pointer, w_di: cute.Pointer, w_up: cute.Pointer,
                 y: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._tail(normed, inject, w_di, w_up, y, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


class _AddPostNorm:
    def __init__(self, g: Qwen4Geometry):
        self.g = g
        self.kernel = Qwen4AddPostNorm(g.hidden, g.hc_count, g.norm_eps, use_pdl=True)

    def key(self) -> tuple:
        return ("add_post_norm_pdl_v6", self.g)

    @cute.jit
    def __call__(self, a: cute.Pointer, b: cute.Pointer, residual: cute.Pointer, inject: cute.Pointer,
                 norm: cute.Pointer, out: cute.Pointer, residual_out: cute.Pointer, normed: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.kernel._launch(a, b, residual, inject, norm, out, residual_out, normed, rows, stream)


class _AddPostNormLive:
    def __init__(self, inner: _AddPostNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, a: cute.Pointer, b: cute.Pointer, residual: cute.Pointer, inject: cute.Pointer,
                 norm: cute.Pointer, out: cute.Pointer, residual_out: cute.Pointer, normed: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.kernel._launch(a, b, residual, inject, norm, out, residual_out, normed, rows, stream,
                                  live_rows_ptr=live_rows_ptr)


class _HcPostLive:
    def __init__(self, inner: Qwen4HcPost):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, residual: cute.Pointer, inject: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, residual, inject, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _Head(_Hc):
    def __init__(self, g: Qwen4Geometry):
        super().__init__(g, post=False, inject=False)

    @cute.jit
    def __call__(self, streams: cute.Pointer, norm: cute.Pointer, w_down: cute.Pointer, w_up: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(streams, streams, streams, norm, w_down, w_up, streams, out, scratch, rows, stream)


class _HeadLive:
    def __init__(self, inner: _Head):
        self.inner = inner

    @cute.jit
    def __call__(self, streams: cute.Pointer, norm: cute.Pointer, w_down: cute.Pointer, w_up: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.body(streams, streams, streams, norm, w_down, w_up, streams, out, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


def _hc_operands(g: Qwen4Geometry, inject: bool = True) -> dict[str, Operand]:
    c, r, h = g.hc_width, g.hc_lowrank, g.hidden
    di = r + g.hc_count if inject else r
    return {
        "norm": Operand("norm", torch.bfloat16, f"[{c}]", note="hc_norm.weight"),
        "w_di": Operand("w_di", torch.bfloat16, f"[{di},{c}]",
                        note="cat(input_mix_weight_down, block_inject_weight)" if inject else "input_mix_weight_down"),
        "w_up": Operand("w_up", torch.bfloat16, f"[{c},{r}]", note="input_mix_weight_up"),
        "streams": Operand("residual", torch.bfloat16, f"[rows,{g.hc_count},{h}]"),
        "y": Operand("y", torch.bfloat16, f"[rows,{h}]", "out"),
        "scratch": Operand("scratch", torch.uint8, "[hc_scratch_bytes]", "scratch"),
    }


def _hc_geometry(g: Qwen4Geometry) -> dict:
    return {"hidden": g.hidden, "streams": g.hc_count, "lowrank": g.hc_lowrank, "eps": g.norm_eps}


def compile_qwen4_hc_pre_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """A site's hyper-connection input: see the module docstring."""
    launch = _HcPre(g)
    program_launch = _HcPreLive(launch) if live_rows else launch
    o = _hc_operands(g)
    operands = with_live_rows((o["streams"], o["norm"], Operand("w_di", torch.bfloat16, o["w_di"].shape, note=o["w_di"].note),
                o["w_up"], o["y"], Operand("inject", torch.bfloat16, f"[rows,{g.hc_count}]", "out", align=2),
                o["scratch"]), live_rows)
    return compile_program(program_launch, name=qwen_core_name(g, "hc_pre"), operands=operands, scalars=(Scalar("rows"),),
                           key=launch.key() + (("live_rows",) if live_rows else ()),
                           geometry={**_hc_geometry(g), **({"live_rows": True} if live_rows else {})},
                           scratch={"scratch": lambda rows: hc_scratch_bytes(g, rows)}, doc=__doc__)


def compile_qwen4_hc_post_pre_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """A sublayer output into the streams, then the next site's input: see the module docstring."""
    launch = _HcPostPre(g)
    program_launch = _HcPostPreLive(launch) if live_rows else launch
    o = _hc_operands(g)
    h = g.hidden
    operands = with_live_rows((Operand("x", torch.bfloat16, f"[rows,{h}]"), o["streams"],
                Operand("inject", torch.bfloat16, f"[rows,{g.hc_count}]", "inout", align=2),
                o["norm"], o["w_di"], o["w_up"],
                Operand("residual_out", torch.bfloat16, f"[rows,{g.hc_count},{h}]", "out"), o["y"], o["scratch"]),
                live_rows)
    return compile_program(program_launch, name=qwen_core_name(g, "hc_post_pre"), operands=operands, scalars=(Scalar("rows"),),
                           key=launch.key() + (("live_rows",) if live_rows else ()),
                           geometry={**_hc_geometry(g), **({"live_rows": True} if live_rows else {})},
                           scratch={"scratch": lambda rows: hc_scratch_bytes(g, rows)}, doc=__doc__)


def compile_qwen4_add_post_norm_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """``add`` then ``hc_post_pre``'s post and norm in one launch (#552 stage 3): ``out = bf16(a + b)``,
    ``residual_out = bf16(S + bf16(out * inject))``, ``normed = hc_norm(residual_out)``. Bit-identical
    to ``add`` + the first launch of ``hc_post_pre``; ``hc_normed`` runs the rest of the site."""
    launch = _AddPostNorm(g)
    program_launch = _AddPostNormLive(launch) if live_rows else launch
    o = _hc_operands(g)
    h, n = g.hidden, g.hc_count
    operands = with_live_rows((Operand("a", torch.bfloat16, f"[rows,{h}]"), Operand("b", torch.bfloat16, f"[rows,{h}]"),
                o["streams"], Operand("inject", torch.bfloat16, f"[rows,{n}]", align=2), o["norm"],
                Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
                Operand("residual_out", torch.bfloat16, f"[rows,{n},{h}]", "out"),
                Operand("normed", torch.bfloat16, f"[rows,{n},{h}]", "out")), live_rows)
    return compile_program(program_launch, name=qwen_core_name(g, "add_post_norm"), operands=operands,
                           scalars=(Scalar("rows"),), key=launch.key() + (("live_rows",) if live_rows else ()),
                           geometry={**_hc_geometry(g), **({"live_rows": True} if live_rows else {})}, doc=__doc__)


def compile_qwen4_hc_normed_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """``hc_post_pre`` after ``add_post_norm``: the down projection, gate, up projection and mix of
    the already-normed streams (bit-identical to the rest of ``hc_post_pre``)."""
    launch = _HcNormed(g)
    program_launch = _HcNormedLive(launch) if live_rows else launch
    o = _hc_operands(g)
    operands = with_live_rows((Operand("normed", torch.bfloat16, f"[rows,{g.hc_count},{g.hidden}]"),
                Operand("inject", torch.bfloat16, f"[rows,{g.hc_count}]", "out", align=2),
                o["w_di"], o["w_up"], o["y"], o["scratch"]), live_rows)
    return compile_program(program_launch, name=qwen_core_name(g, "hc_normed"), operands=operands,
                           scalars=(Scalar("rows"),), key=launch.key() + (("live_rows",) if live_rows else ()),
                           geometry={**_hc_geometry(g), **({"live_rows": True} if live_rows else {})},
                           scratch={"scratch": lambda rows: hc_scratch_bytes(g, rows)}, doc=__doc__)


def compile_qwen4_hc_post_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """``out_s = bf16(residual_s + bf16(x * inject_s))``."""
    h = g.hidden
    launch = Qwen4HcPost(h, g.hc_count)
    program_launch = _HcPostLive(launch) if live_rows else launch
    operands = with_live_rows((Operand("x", torch.bfloat16, f"[rows,{h}]"),
                Operand("residual", torch.bfloat16, f"[rows,{g.hc_count},{h}]"),
                Operand("inject", torch.bfloat16, f"[rows,{g.hc_count}]", align=2),
                Operand("out", torch.bfloat16, f"[rows,{g.hc_count},{h}]", "out")), live_rows)
    return compile_program(program_launch, name=qwen_core_name(g, "hc_post"), operands=operands, scalars=(Scalar("rows"),),
                           key=(h, g.hc_count) + (("live_rows",) if live_rows else ()),
                           geometry={**_hc_geometry(g), **({"live_rows": True} if live_rows else {})}, doc=__doc__)


def compile_qwen4_head_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """The final stream mixer (no injection): the lm_head input."""
    launch = _Head(g)
    program_launch = _HeadLive(launch) if live_rows else launch
    o = _hc_operands(g, inject=False)
    operands = with_live_rows((Operand("streams", torch.bfloat16, f"[rows,{g.hc_count},{g.hidden}]"), o["norm"],
                Operand("w_down", torch.bfloat16, o["w_di"].shape, note="input_mix_weight_down"), o["w_up"],
                Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out"), o["scratch"]), live_rows)
    return compile_program(program_launch, name=qwen_core_name(g, "head"), operands=operands, scalars=(Scalar("rows"),),
                           key=launch.key() + (("live_rows",) if live_rows else ()),
                           geometry={**_hc_geometry(g), **({"live_rows": True} if live_rows else {})},
                           scratch={"scratch": lambda rows: hc_scratch_bytes(g, rows, inject=False)}, doc=__doc__)


def compile_qwen4_head_fp8_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, max_rows: int | None = None,
                               live_rows: bool = False) -> AotProgram:
    """FP32 logits of up to ``max_rows`` rows (default 64) over an E4M3 copy of ``lm_head``
    with per-row x 128-K scales (the MTP drafts' head; the target keeps the BF16 head):
    x bf16 [rows,H], w_fp8 [V,H], scale f32 [V,H/128], logits f32 [rows,V]."""
    if isinstance(g, Qwen4MoeGeometry):
        raise ValueError("this optional Flash Next representation has no Qwen4 MoE export")
    from ._fp8_weights import FP8_DECODE_ROWS
    from .glmf import _HeadFp8, _HeadFp8Live

    cap = FP8_DECODE_ROWS if max_rows is None else int(max_rows)
    if cap <= 0:
        raise ValueError("max_rows must be positive")
    h, vocab = g.hidden, g.vocab
    launch = _HeadFp8(vocab, h, max_rows=cap)
    program_launch = _HeadFp8Live(launch) if live_rows else launch
    return compile_program(
        program_launch, name=qwen_core_name(g, "head_fp8"),
        operands=with_live_rows((Operand("x", torch.bfloat16, f"[rows,{h}]"),
                  Operand("w_fp8", torch.float8_e4m3fn, f"[{vocab},{h}]"),
                  Operand("scale", torch.float32, f"[{vocab},{h // 128}]", align=4),
                  Operand("logits", torch.float32, f"[rows,{vocab}]", "out")), live_rows),
        scalars=(Scalar("rows"),), key=(vocab, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "vocab": vocab, "max_rows": cap, **({"live_rows": True} if live_rows else {})},
        doc=compile_qwen4_head_fp8_aot.__doc__,
    )


# ---------------------------------------------------------------------------
# MTP feedback
# ---------------------------------------------------------------------------


def mtp_feedback_scratch_bytes(g: Qwen4Geometry, rows: int, *, live_rows: bool = False) -> int:
    """normed hidden [rows,4,H], normed embedding [rows,H] (BF16), plus live stream count slot."""
    rows = max(int(rows), 1)
    return _align(rows * g.hc_width * 2) + _align(rows * g.hidden * 2) + (_ALIGN if live_rows else 0)


class _MtpFeedback:
    def __init__(self, g: Qwen4Geometry):
        self.g = g
        self.norm = Qwen4MtpNorm(g.hidden, g.hc_count, g.norm_eps)
        self.fc = _projection(g.hidden, g.hidden, geometry=g)
        self.scale_live = Qwen4ScaleLiveRows()

    def key(self) -> tuple:
        return (self.g, _key(self.fc))

    @cute.jit
    def body(self, hidden: cute.Pointer, hidden_rows: cute.Pointer, embed: cute.Pointer,
             norm_hidden: cute.Pointer, norm_embed: cute.Pointer, fc_hidden: cute.Pointer,
             fc_embed: cute.Pointer, streams: cute.Pointer, delta: cute.Pointer, inject: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        g = self.g
        m = Int64(rows)
        base = Int64(scratch.toint())
        e_off = base + _align_i64(m * Int64(g.hc_width * 2))
        bf16 = cutlass.BFloat16
        self.norm._launch(hidden, hidden_rows, embed, norm_hidden, norm_embed, _ptr(bf16, base), _ptr(bf16, e_off),
                          inject, rows, stream, live_rows_ptr=live_rows_ptr)
        # fc_hidden is shared by the streams: one GEMM over rows * 4 stream rows.
        if cutlass.const_expr(live_rows_ptr is None):
            self.fc(_ptr(bf16, base), fc_hidden, streams, rows * Int32(g.hc_count), stream)
            self.fc(_ptr(bf16, e_off), fc_embed, delta, rows, stream)
        else:
            live_streams = _ptr(Int32, e_off + _align_i64(m * Int64(g.hidden * 2)), 4)
            self.scale_live(live_rows_ptr, live_streams, rows, Int32(g.hc_count), stream)
            self.fc(_ptr(bf16, base), fc_hidden, streams, rows * Int32(g.hc_count), stream,
                    live_rows_ptr=live_streams)
            self.fc(_ptr(bf16, e_off), fc_embed, delta, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, hidden: cute.Pointer, hidden_rows: cute.Pointer, embed: cute.Pointer,
                 norm_hidden: cute.Pointer, norm_embed: cute.Pointer, fc_hidden: cute.Pointer,
                 fc_embed: cute.Pointer, streams: cute.Pointer, delta: cute.Pointer, inject: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(hidden, hidden_rows, embed, norm_hidden, norm_embed, fc_hidden, fc_embed,
                  streams, delta, inject, scratch, rows, stream)


class _MtpFeedbackLive:
    def __init__(self, inner: _MtpFeedback):
        self.inner = inner

    @cute.jit
    def __call__(self, hidden: cute.Pointer, hidden_rows: cute.Pointer, embed: cute.Pointer,
                 norm_hidden: cute.Pointer, norm_embed: cute.Pointer, fc_hidden: cute.Pointer,
                 fc_embed: cute.Pointer, streams: cute.Pointer, delta: cute.Pointer, inject: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(hidden, hidden_rows, embed, norm_hidden, norm_embed, fc_hidden, fc_embed,
                        streams, delta, inject, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4_mtp_feedback_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """The MTP layer's input (``residual_linear_shared``, vLLM ``Qwen4ExpMultiTokenPredictor``):
    ``streams[r, s] = bf16(fc_hidden(n_h)[s])`` with ``n_h`` the ``1 + w`` RMSNorm of the
    gathered source row ``hidden[hidden_rows[r]]`` over all ``4H`` values, and ``delta[r] =
    bf16(fc_embedding(n_e))`` with ``n_e`` the ``1 + w`` RMSNorm of the next token's
    embedding; ``inject[r, :] = 1``. ``qwen4_hc_post_pre`` with the MTP attention site then
    adds ``delta`` to every stream (vLLM's combine with no injection logits) and mixes
    the attention input. The source rows are the target's pre-mixer streams (first
    draft step) or the previous MTP step's streams (later steps)."""
    launch = _MtpFeedback(g)
    program_launch = _MtpFeedbackLive(launch) if live_rows else launch
    h, n = g.hidden, g.hc_count
    operands = with_live_rows((
        Operand("hidden", torch.bfloat16, f"[source_rows,{n},{h}]"),
        Operand("hidden_rows", torch.int32, "[rows]", align=4),
        Operand("embed", torch.bfloat16, f"[rows,{h}]"),
        Operand("norm_hidden", torch.bfloat16, f"[{n * h}]", note="mtp.pre_fc_norm_hidden.weight"),
        Operand("norm_embed", torch.bfloat16, f"[{h}]", note="mtp.pre_fc_norm_embedding.weight"),
        Operand("fc_hidden", torch.bfloat16, f"[{h},{h}]", note="mtp.fc_hidden.weight"),
        Operand("fc_embed", torch.bfloat16, f"[{h},{h}]", note="mtp.fc_embedding.weight"),
        Operand("streams", torch.bfloat16, f"[rows,{n},{h}]", "out"),
        Operand("delta", torch.bfloat16, f"[rows,{h}]", "out"),
        Operand("inject", torch.bfloat16, f"[rows,{n}]", "out", align=2),
        Operand("scratch", torch.uint8, "[mtp_feedback_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(program_launch, name=qwen_core_name(g, "mtp_feedback"), operands=operands, scalars=(Scalar("rows"),),
                           key=launch.key() + (("live_rows",) if live_rows else ()),
                           geometry={"hidden": h, "streams": n, "eps": g.norm_eps,
                                     **({"live_rows": True} if live_rows else {})},
                           scratch={"scratch": lambda rows: mtp_feedback_scratch_bytes(g, rows, live_rows=live_rows)},
                           doc=compile_qwen4_mtp_feedback_aot.__doc__)


# ---------------------------------------------------------------------------
# MoE front
# ---------------------------------------------------------------------------


def compile_qwen4_prefill_router_scores_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT) -> AotProgram:
    """One BF16-input/F32-output MMA reduction at every prefill row count."""
    if isinstance(g, Qwen4MoeGeometry):
        raise ValueError("Qwen4 MoE router_scores uses the same reduction for prefill and decode")
    from b12x.moe._shared.v41_router import _V41RouterScores

    e, h = g.routed_experts, g.hidden
    return compile_program(
        _V41RouterScores(e, hidden=h), name=qwen_core_name(g, "prefill_router_scores"),
        operands=(Operand("x", torch.bfloat16, f"[rows,{h}]"),
                  Operand("w", torch.bfloat16, f"[{e},{h}]", note="mlp.gate.weight"),
                  Operand("logits", torch.float32, f"[rows,{e}]", "out")),
        scalars=(Scalar("live_rows"),), key=(e, h, "mma_prefill"),
        geometry={"hidden": h, "experts": e, "top_k": g.top_k,
                  "route": "mma_prefill", "exact_row_cap": 2**31 - 1}, doc=__doc__,
    )


def compile_qwen4_router_scores_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """FP32 router logits ``x @ gate^T`` (BF16 operands, FP32 accumulation)."""
    if isinstance(g, Qwen4MoeGeometry):
        from .qwen4moe_core import compile_router_scores
        return compile_router_scores(g, live_rows=live_rows)
    from .glmf import _RouterScores, _RouterScoresLive

    e, h = g.routed_experts, g.hidden
    launch = _RouterScores(e, h, HC_DECODE_MAX_ROWS)
    program_launch = _RouterScoresLive(launch) if live_rows else launch
    return compile_program(
        program_launch, name=qwen_core_name(g, "router_scores"),
        operands=with_live_rows((Operand("x", torch.bfloat16, f"[rows,{h}]"),
                  Operand("w", torch.bfloat16, f"[{e},{h}]", note="mlp.gate.weight"),
                  Operand("logits", torch.float32, f"[rows,{e}]", "out")), live_rows),
        scalars=(Scalar("rows"),), key=(launch.key(),) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "experts": e, "top_k": g.top_k, **({"live_rows": True} if live_rows else {})},
        doc=__doc__,
    )


def _shared_rows(g: Qwen4Geometry) -> int:
    if isinstance(g, Qwen4MoeGeometry):
        return 2 * g.shared_inter + 1
    return -(-(2 * g.shared_inter + 1) // 16) * 16  # SHARED_ROWS for the whole inner axis


def _shared_splits(g: Qwen4Geometry) -> tuple[int, int]:
    """Qwen4 MoE's fixed K partitions of the shared gate/up and down projections ((1, 1): unsplit)."""
    if not isinstance(g, Qwen4MoeGeometry):
        return 1, 1
    gate_up = qwen4moe_split_k(_shared_rows(g), g.hidden)
    down = qwen4moe_split_k(g.hidden, g.shared_inter)
    if down > 1 and gate_up == 1:
        raise ValueError("a split shared down needs the split gate/up's BF16 shared-gate logit")
    return gate_up, down


def shared_scratch_bytes(g: Qwen4Geometry, rows: int, fp32_out: bool = False) -> int:
    """gate|up|gate-logit [rows,1296], hidden [rows,I], down [rows,H] (BF16), then (split) the BF16
    shared-gate logit [rows] and one FP32 partial plane reused by both projections. ``fp32_out`` (one
    GPU's FP32 partial) gates the down projection in ``out`` and needs no BF16 down plane."""
    rows = max(int(rows), 1)
    base = _align(rows * _shared_rows(g) * 2) + _align(rows * g.shared_inter * 2)
    if not fp32_out:
        base += _align(rows * g.hidden * 2)
    gate_up, down = _shared_splits(g)
    if gate_up == 1:
        return base
    plane = max(splitk.partial_bytes(_shared_rows(g), gate_up, rows),
                splitk.partial_bytes(g.hidden, down, rows) if down > 1 else 0)
    return base + _align(rows * 2) + _align(plane)


class _Shared:
    def __init__(self, g: Qwen4Geometry, fp32_out: bool = False):
        self.g, self.fp32_out = g, bool(fp32_out)
        i = g.shared_inter
        self.rows = _shared_rows(g)
        if self.rows < 2 * i + 1:
            raise ValueError("shared expert rows do not fit the gate/up/gate block")
        self.splits = _shared_splits(g)
        if self.splits[0] > 1:
            # Fixed K partition; the fold absorbs Qwen4SwiGLU and keeps the BF16 shared-gate logit.
            self.gate_up = splitk.SplitKBf16Projection(self.rows, g.hidden, self.splits[0],
                                                       qwen4moe_decode_tiles(self.rows, g.hidden))
            self.swiglu = splitk.FoldSwiGLU(i, self.splits[0])
            if self.splits[1] > 1:
                if self.fp32_out:
                    raise ValueError("FP32 partials are unsupported with split-K shared down")
                self.down = splitk.SplitKBf16Projection(g.hidden, i, self.splits[1], qwen4moe_decode_tiles(g.hidden, i))
                self.scale = splitk.FoldSharedGate(g.hidden, self.splits[1])
            else:
                self.down = _projection(g.hidden, i, cutlass.Float32 if fp32_out else cutlass.BFloat16, geometry=g)
                self.scale = (Fp32SharedGate if fp32_out else Qwen4SharedGate)(g.hidden, 1, 0)  # the [rows] logit array
        else:
            self.gate_up = _projection(self.rows, g.hidden, geometry=g, decode_rows=HC_DECODE_MAX_ROWS)
            self.swiglu = Qwen4SwiGLU(i, self.rows)
            self.down = _projection(g.hidden, i, cutlass.Float32 if fp32_out else cutlass.BFloat16, geometry=g)
            self.scale = (Fp32SharedGate if fp32_out else Qwen4SharedGate)(g.hidden, self.rows, 2 * i)

    def key(self) -> tuple:
        return (self.g, _key(self.gate_up), _key(self.down)) + (("fp32_out",) if self.fp32_out else ())

    @cute.jit
    def body(self, x: cute.Pointer, w_gate_up: cute.Pointer, w_down: cute.Pointer, out: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        g = self.g
        m = Int64(rows)
        base = Int64(scratch.toint())
        hid = base + _align_i64(m * Int64(self.rows * 2))
        down = hid + _align_i64(m * Int64(g.shared_inter * 2))
        bf16 = cutlass.BFloat16
        if cutlass.const_expr(self.splits[0] > 1):
            logit = down if cutlass.const_expr(self.fp32_out) else down + _align_i64(m * Int64(g.hidden * 2))
            part = _ptr(cutlass.Float32, logit + _align_i64(m * Int64(2)))
            self.gate_up(x, w_gate_up, part, rows, stream, live_rows_ptr=live_rows_ptr)
            self.swiglu._launch(part, _ptr(bf16, hid), _ptr(bf16, logit, 2), rows, stream,
                                live_rows_ptr=live_rows_ptr)
            if cutlass.const_expr(self.splits[1] > 1):
                self.down(_ptr(bf16, hid), w_down, part, rows, stream, live_rows_ptr=live_rows_ptr)
                self.scale._launch(part, _ptr(bf16, logit, 2), out, rows, stream, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.fp32_out):
                self.down(_ptr(bf16, hid), w_down, out, rows, stream, live_rows_ptr=live_rows_ptr)
                self.scale._launch(_ptr(bf16, logit, 2), out, out, rows, stream, live_rows_ptr=live_rows_ptr)
            else:
                self.down(_ptr(bf16, hid), w_down, _ptr(bf16, down), rows, stream, live_rows_ptr=live_rows_ptr)
                self.scale._launch(_ptr(bf16, logit, 2), _ptr(bf16, down), out, rows, stream,
                                   live_rows_ptr=live_rows_ptr)
        else:
            self.gate_up(x, w_gate_up, _ptr(bf16, base), rows, stream, live_rows_ptr=live_rows_ptr)
            self.swiglu._launch(_ptr(bf16, base), _ptr(bf16, hid), rows, stream, live_rows_ptr=live_rows_ptr)
            if cutlass.const_expr(self.fp32_out):  # the FP32 down partial, gated in place
                self.down(_ptr(bf16, hid), w_down, out, rows, stream, live_rows_ptr=live_rows_ptr)
                self.scale._launch(_ptr(bf16, base), out, out, rows, stream, live_rows_ptr=live_rows_ptr)
            else:
                self.down(_ptr(bf16, hid), w_down, _ptr(bf16, down), rows, stream, live_rows_ptr=live_rows_ptr)
                self.scale._launch(_ptr(bf16, base), _ptr(bf16, down), out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, w_gate_up: cute.Pointer, w_down: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, w_gate_up, w_down, out, scratch, rows, stream)


class _SharedLive:
    def __init__(self, inner: _Shared):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_gate_up: cute.Pointer, w_down: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(x, w_gate_up, w_down, out, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4_shared_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False,
                             output_dtype: str = "bfloat16") -> AotProgram:
    """Shared expert times its sigmoid gate (see the module docstring). ``output_dtype="float32"``:
    one GPU's unrounded partial of a split inner axis (``qwen4_tp2_half``)."""
    fp32_out = fp32_output(g, output_dtype)
    launch = _Shared(g, fp32_out)
    program_launch = _SharedLive(launch) if live_rows else launch
    h, i = g.hidden, g.shared_inter
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("w_gate_up", torch.bfloat16, f"[{launch.rows},{h}]",
                note=("cat(shared_expert.gate_proj, shared_expert.up_proj, shared_expert_gate)"
                      if isinstance(g, Qwen4MoeGeometry) else
                      "cat(shared_expert.gate_proj, shared_expert.up_proj, shared_expert_gate, zeros)")),
        Operand("w_down", torch.bfloat16, f"[{h},{i}]"),
        Operand("out", torch.float32 if fp32_out else torch.bfloat16, f"[rows,{h}]", "out"),
        Operand("scratch", torch.uint8, "[shared_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(program_launch, name=qwen_core_name(g, "shared"), operands=operands, scalars=(Scalar("rows"),),
                           key=launch.key() + (("live_rows",) if live_rows else ()),
                           geometry={"hidden": h, "inter": i, "rows": launch.rows,
                                     **({"live_rows": True} if live_rows else {}),
                                     **({"output_dtype": output_dtype} if fp32_out else {})},
                           scratch={"scratch": lambda rows: shared_scratch_bytes(g, rows, fp32_out)}, doc=__doc__)


def compile_qwen4_expert_input_quant_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """Routed-expert BF16 rows -> FP8 K32 wire rows (H E4M3 bytes then H/32 UE8M0)."""
    if isinstance(g, Qwen4MoeGeometry):
        raise ValueError("this optional Flash Next representation has no Qwen4 MoE export")
    from b12x._lib.quant.mxfp8_rows import compile_mxfp8_rows_quant_aot

    h = g.hidden
    compiled = compile_mxfp8_rows_quant_aot(size_k=h, expected_m=80, amax_floor=1e-4, wire_rows=True,
                                            live_rows=live_rows)
    return AotProgram(
        name=qwen_core_name(g, "expert_input_quant"), compiled=compiled,
        operands=with_live_rows((Operand("source_ptr", torch.bfloat16, f"[rows,{h}]"),
                  Operand("values_ptr", torch.uint32, f"[rows,{(h + h // 32) // 4}] (u8 [rows,{h + h // 32}])", "out"),
                  Operand("scale_rows_ptr", torch.uint8, "values_ptr + H", "out"),
                  Operand("scale_mma_ptr", torch.uint8, "unused", "in")), live_rows),
        scalars=(Scalar("m"), Scalar("grid_x")),
        geometry={"hidden": h, "row_bytes": h + h // 32, "expected_m": 80, "amax_floor": 1e-4,
                  **({"live_rows": True} if live_rows else {})},
        doc=__doc__,
    )


class _AddLive:
    def __init__(self, inner: Qwen4Add):
        self.inner = inner

    @cute.jit
    def __call__(self, a: cute.Pointer, b: cute.Pointer, out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(a, b, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4_add_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """``out = bf16(a + b)`` over ``[rows, H]`` (routed + shared expert outputs)."""
    h = g.hidden
    launch = Qwen4Add(h)
    program_launch = _AddLive(launch) if live_rows else launch
    return compile_program(
        program_launch, name=qwen_core_name(g, "add"),
        operands=with_live_rows((Operand("a", torch.bfloat16, f"[rows,{h}]"),
                  Operand("b", torch.bfloat16, f"[rows,{h}]"),
                  Operand("out", torch.bfloat16, f"[rows,{h}]", "out")), live_rows),
        scalars=(Scalar("rows"),), key=(h,) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, **({"live_rows": True} if live_rows else {})}, doc=__doc__,
    )


# ---------------------------------------------------------------------------
# PLE
# ---------------------------------------------------------------------------


def ple_scratch_bytes(g: Qwen4Geometry, rows: int) -> int:
    """emb [rows,H], kv [rows,C+H], gv [rows,C], gvn [rows,C] (BF16)."""
    rows = max(int(rows), 1)
    c, h = g.hc_width, g.hidden
    return _align(rows * g.ple_dim * 2) + _align(rows * (c + h) * 2) + 2 * _align(rows * c * 2)


class _Ple:
    def __init__(self, g: Qwen4Geometry, fp8: bool, *, fixed_decode: bool = False):
        self.g, self.fp8 = g, fp8
        c, h = g.hc_width, g.hidden
        if g.ple_dim != g.ple_rows * g.ple_row_dim:
            raise ValueError("PLE rows do not tile the PLE width")
        self.gather = Qwen4PleGather(g.ple_rows, g.ple_row_dim, fp8)
        if fixed_decode:
            if g != QWEN38_FLASH_NEXT:
                raise ValueError("fixed decode PLE requires FlashNext geometry")
            from b12x.gemm.bf16_gemv._skinny import SkinnyBf16Gemv, skinny_config

            # Preserve the singleton SIMT K fold across every target verify width.
            config = skinny_config(c + h, g.ple_dim, cutlass.BFloat16)
            self.kv = SkinnyBf16Gemv(c + h, g.ple_dim, out_dtype=cutlass.BFloat16, **config)
            self.kv_key = ("fixed_decode_skinny", c + h, g.ple_dim, tuple(sorted(config.items())))
        else:
            self.kv = _projection(c + h, g.ple_dim, geometry=g)
            self.kv_key = _key(self.kv)
        self.gate = Qwen4PleGate(h, g.hc_count, g.norm_eps)
        self.conv = Qwen4PleConv(c, g.ple_conv, g.ngram_size)
        self.state = Qwen4PleConvState(c, g.ple_state_rows)

    def key(self) -> tuple:
        return (self.g, self.fp8, self.kv_key)

    @cute.jit
    def body(self, streams: cute.Pointer, ids: cute.Pointer, table: cute.Pointer, scale: cute.Pointer,
             w_kv: cute.Pointer, norm_key: cute.Pointer, norm_query: cute.Pointer, norm_conv: cute.Pointer,
             conv_w: cute.Pointer, conv_state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
             replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        g = self.g
        m = Int64(rows)
        c, h = g.hc_width, g.hidden
        base = Int64(scratch.toint())
        kv_off = base + _align_i64(m * Int64(g.ple_dim * 2))
        gv_off = kv_off + _align_i64(m * Int64((c + h) * 2))
        gvn_off = gv_off + _align_i64(m * Int64(c * 2))
        bf16 = cutlass.BFloat16
        self.gather._launch(ids, table, scale, _ptr(bf16, base), rows, stream, live_rows_ptr=live_rows_ptr)
        self.kv(_ptr(bf16, base), w_kv, _ptr(bf16, kv_off), rows, stream, live_rows_ptr=live_rows_ptr)
        self.gate._launch(_ptr(bf16, kv_off), streams, norm_key, norm_query, norm_conv, _ptr(bf16, gv_off),
                          _ptr(bf16, gvn_off), rows, stream, live_rows_ptr=live_rows_ptr)
        self.conv._launch(_ptr(bf16, gv_off), _ptr(bf16, gvn_off), conv_w, conv_state, slots, seq_first, streams,
                          rows, stream, live_rows_ptr=live_rows_ptr)
        self.state._launch(_ptr(bf16, gvn_off), conv_state, slots, seq_first, replay, spec, rows, stream,
                           live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, streams: cute.Pointer, ids: cute.Pointer, table: cute.Pointer, scale: cute.Pointer,
                 w_kv: cute.Pointer, norm_key: cute.Pointer, norm_query: cute.Pointer, norm_conv: cute.Pointer,
                 conv_w: cute.Pointer, conv_state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.body(streams, ids, table, scale, w_kv, norm_key, norm_query, norm_conv, conv_w, conv_state,
                  slots, seq_first, replay, scratch, rows, spec, stream)


class _PleLive:
    def __init__(self, inner: _Ple):
        self.inner = inner

    @cute.jit
    def __call__(self, streams: cute.Pointer, ids: cute.Pointer, table: cute.Pointer, scale: cute.Pointer,
                 w_kv: cute.Pointer, norm_key: cute.Pointer, norm_query: cute.Pointer, norm_conv: cute.Pointer,
                 conv_w: cute.Pointer, conv_state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 replay: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.inner.body(streams, ids, table, scale, w_kv, norm_key, norm_query, norm_conv, conv_w, conv_state,
                        slots, seq_first, replay, scratch, rows, spec, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4_ple_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, fp8: bool,
                          live_rows: bool = False, fixed_decode: bool = False) -> AotProgram:
    """The PLE layer (see the module docstring); ``fp8`` selects an E4M3 table."""
    if isinstance(g, Qwen4MoeGeometry) and not fp8:
        raise ValueError("the official Qwen4 MoE table uses checkpoint E4M3 rows")
    launch = _Ple(g, fp8, fixed_decode=fixed_decode)
    op = "ple_fp8" if fp8 else "ple_bf16"
    if fixed_decode:
        op += "_decode"
    program_launch = _PleLive(launch) if live_rows else launch
    c, h = g.hc_width, g.hidden
    table = torch.float8_e4m3fn if fp8 else torch.bfloat16
    operands = with_live_rows((
        Operand("streams", torch.bfloat16, f"[rows,{g.hc_count},{h}]", "inout"),
        Operand("ids", torch.int64, f"[rows,{g.ple_rows}]", align=8),
        Operand("table", table, f"[table_rows,{g.ple_row_dim}]", note="ngram_embedding shards, one array"),
        Operand("scale", torch.float32, "[1]", align=4, note="ngram_embedding.weight_scale (FP8)"),
        Operand("w_kv", torch.bfloat16, f"[{c + h},{g.ple_dim}]", note="cat(ple.key_proj, ple.value_proj)"),
        Operand("norm_key", torch.bfloat16, f"[{c}]"),
        Operand("norm_query", torch.bfloat16, f"[{c}]"),
        Operand("norm_conv", torch.bfloat16, f"[{c}]"),
        Operand("conv_w", torch.float32, f"[{c},{g.ple_conv}]", align=4),
        Operand("conv_state", torch.bfloat16, f"[slots,{g.ple_state_rows},{c}]", "inout", align=2),
        Operand("slots", torch.int32, "[rows]", align=4),
        Operand("seq_first", torch.int32, "[rows]", align=4),
        Operand("replay", torch.bfloat16, f"[decode_capacity,{c}]" if isinstance(g, Qwen4MoeGeometry)
                else f"[64,{c}]", "out", note=("one row per speculative token" if isinstance(g, Qwen4MoeGeometry)
                else "speculative steps (spec != 0, rows <= 64): every row's norm_conv(gv)")),
        Operand("scratch", torch.uint8, "[ple_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        program_launch, name=qwen_core_name(g, op), operands=operands,
        scalars=(Scalar("rows"), Scalar("spec")),
        key=launch.key() + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "streams": g.hc_count, "rows_per_token": g.ple_rows, "row_dim": g.ple_row_dim,
                  "taps": g.ple_conv, "dilation": g.ngram_size, "state_rows": g.ple_state_rows, "fp8": fp8,
                  **({"decode_projection": "singleton_simt"} if fixed_decode else {}),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: ple_scratch_bytes(g, rows)}, doc=__doc__,
    )


def compile_qwen4_ple_commit_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, replay_rows: int = 64) -> AotProgram:
    """After a speculative step (``qwen4_ple_*`` with ``spec`` = 1): shift each
    sequence's accepted ``norm_conv(gv)`` rows from ``replay`` into its PLE conv
    state. ``tables`` i32 ``[3, sequences]``: state slot (negative: skip), first
    step row and accepted rows."""
    r = int(replay_rows)
    if r <= 0:
        raise ValueError("replay_rows must be positive")
    c = g.hc_width
    launch = Qwen4PleCommit(c, g.ple_state_rows, replay_rows=r)
    return compile_program(
        launch, name=qwen_core_name(g, "ple_commit"),
        operands=(Operand("conv_state", torch.bfloat16, f"[slots,{g.ple_state_rows},{c}]", "inout", align=2),
                  Operand("replay", torch.bfloat16, f"[{r},{c}]"),
                  Operand("tables", torch.int32, "[3,sequences]", align=4)),
        scalars=(Scalar("sequences"),), key=(c, g.ple_state_rows) if r == 64 else (c, g.ple_state_rows, r),
        geometry={"channels": c, "state_rows": g.ple_state_rows, "replay_rows": r},
        doc=compile_qwen4_ple_commit_aot.__doc__,
    )
