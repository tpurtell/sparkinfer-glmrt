"""Qwen4 MoE projection seams for the MC compact (K8/K6 trellis) core views.

The compact views store the GDN ``in_proj_qkv`` / ``in_proj_z`` / ``out_proj``, the attention
``q_proj`` / ``k_proj`` / ``v_proj`` / ``indexer.index_qk_proj`` / ``o_proj`` and the shared
expert ``gate_proj`` / ``up_proj`` / ``down_proj`` as trellis; the engine runs those through
the shared dense trellis programs. These stages run everything between them with the very
same primitives as the fused BF16 programs (``qwen4_gdn``, ``qwen4_attention``, ``qwen4``);
only packing is new. Projected rows are BF16.

``qwen4moe_gdn_projected_m{R}`` (one GDN layer)::

    x          bf16 [rows,H]             in   attn_hyper_connection mixed input (b|a projection)
    qkv        bf16 [rows,C]             in   in_proj_qkv rows
    z          bf16 [rows,V]             in   in_proj_z rows
    w_ba       bf16 [2*heads,H]          in   cat(in_proj_b, in_proj_a) (BF16 in every view)
    conv_w, a_log, dt_bias, norm_w, conv_state, state, slots, seq_first: ``qwen4moe_gdn``'s
    out        bf16 [rows,V]             out  gated-norm rows (the out_proj input)
    replay     f32                       out  decode capacities only: ``qwen4moe_gdn``'s record
    scratch    u8   ``qwen4moe_gdn``'s scratch
    rows       int32
    spec       int32                          decode capacities only (``qwen4moe_gdn``'s)

  The b|a projection is the fused program's fixed BF16 route (one K16 fold at every
  width), so with ``qkv`` / ``z`` equal to the fused in-projection's columns, ``out``,
  the conv and recurrent state and the replay record equal ``qwen4moe_gdn``'s bit for bit.

``qwen4moe_attn_pack``: ``proj [rows,9856] = q | k | v | index_qk`` (``attn_post``'s input,
the layout ``qwen4moe_attn_projection`` writes).

``qwen4moe_attn_gate``: ``out = bf16(attn * bf16(sigmoid(gate)))`` (``attn_o`` without o_proj).

``qwen4moe_shared_act``: ``hidden = bf16(bf16(silu(gate)) * up)`` and the shared-expert gate
logit ``bf16(x . shared_expert_gate)`` (FP32 dot, one fixed order).

``qwen4moe_shared_gate``: ``out = bf16(bf16(sigmoid(logit)) * down)``.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.intrinsics import ld_global_v4_u32, st_global_v4_u32

from ._common import QWEN4_MOE, Operand, Qwen4MoeGeometry, Scalar, compile_program, qwen4moe_decode_tiles
from ._fp8_weights import projection
from ._glm_kernels import _block_sum, _reduction_storage
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._qwen4_attention_kernels import Qwen4GateMul
from ._qwen4_kernels import VEC, Qwen4MtpNorm, Qwen4SharedGate, Qwen4SwiGLU, _load8, _row_threads
from .qwen4_gdn import CHUNKED_MIN_ROWS, _Gdn, _align, _align_i64, _ptr, gdn_scratch_bytes

__all__ = [
    "COMPACT_STAGES",
    "compile_qwen4moe_attn_gate_aot",
    "compile_qwen4moe_attn_pack_aot",
    "compile_qwen4moe_gdn_projected_aot",
    "compile_qwen4moe_mtp_norm_aot",
    "compile_qwen4moe_shared_act_aot",
    "compile_qwen4moe_shared_act_joined_aot",
    "compile_qwen4moe_shared_gate_aot",
]

# Row-generic stages (one 4096-row program each, like ``qwen4moe_add``).
COMPACT_STAGES = ("attn_pack", "attn_gate", "shared_act", "shared_gate", "mtp_norm")


def _check(g):
    if not isinstance(g, Qwen4MoeGeometry):
        raise ValueError("Qwen4 MoE compact stages require Qwen4MoeGeometry")


class _RowPack:
    """``out[row] = cat(src0[row], ..., src3[row])`` for BF16 rows; 16-byte vectors."""

    threads = 256

    def __init__(self, widths: tuple[int, ...]):
        if not 2 <= len(widths) <= 4 or any(int(w) <= 0 or int(w) % 8 for w in widths):
            raise ValueError("pack 2-4 BF16 sources of positive multiple-of-8 widths")
        self.widths = tuple(int(w) for w in widths) + (0,) * (4 - len(widths))
        self.total = sum(self.widths)
        self.vectors = self.total // 8

    @cute.jit
    def __call__(self, a: cute.Pointer, b: cute.Pointer, c: cute.Pointer, d: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        grid = ((self.vectors + self.threads - 1) // self.threads, rows, 1)
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(a, b, c, d, out).launch(grid=grid, block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(a, b, c, d, out, rows, live_rows_ptr).launch(
                grid=grid, block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, a: cute.Pointer, b: cute.Pointer, c: cute.Pointer, d: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row_i32 = Int32(cute.arch.block_idx()[1])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row_i32 >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(row_i32)
        v = Int64(cute.arch.block_idx()[0]) * Int64(self.threads) + Int64(cute.arch.thread_idx()[0])
        if v < Int64(self.vectors):
            col = v * Int64(8)
            w0, w1, w2 = self.widths[0], self.widths[1], self.widths[2]
            src = Int64(0)
            if col < Int64(w0):
                src = Int64(a.toint()) + (row * Int64(w0) + col) * Int64(2)
            elif col < Int64(w0 + w1):
                src = Int64(b.toint()) + (row * Int64(w1) + col - Int64(w0)) * Int64(2)
            elif col < Int64(w0 + w1 + w2):
                src = Int64(c.toint()) + (row * Int64(w2) + col - Int64(w0 + w1)) * Int64(2)
            else:
                src = Int64(d.toint()) + (row * Int64(self.widths[3]) + col - Int64(w0 + w1 + w2)) * Int64(2)
            words = ld_global_v4_u32(src)
            st_global_v4_u32(Int64(out.toint()) + (row * Int64(self.total) + col) * Int64(2),
                             words[0], words[1], words[2], words[3])


class _RowDot:
    """``logit[row] = bf16(sum_k x[row, k] * w[k])``: each thread's 8 FP32 products in K order,
    then the warp and block sums in one fixed order (independent of the row count)."""

    def __init__(self, hidden: int):
        self.hidden = int(hidden)
        self.threads = _row_threads(self.hidden)
        self.warps = self.threads // 32

    @cute.jit
    def __call__(self, x: cute.Pointer, w: cute.Pointer, logit: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, w, logit).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(x, w, logit, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, w: cute.Pointer, logit: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int64(cute.arch.thread_idx()[0])
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_reduction_storage(1, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((1, self.warps), stride=(self.warps, 1)))
        xv = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), Float32)
        wv = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), Float32)
        _load8(Int64(x.toint()) + row * Int64(self.hidden * 2) + tidx * Int64(16), xv, 0)
        _load8(Int64(w.toint()) + tidx * Int64(16), wv, 0)
        acc = Float32(0.0)
        for k in cutlass.range_constexpr(VEC):
            acc = acc + xv[k] * wv[k]
        total = _block_sum(acc, sums, Int32(0), self.warps)
        if tidx == Int64(0):
            out = cute.make_tensor(logit, cute.make_layout((row + Int64(1),)))
            out[row] = total.to(BFloat16)


# ---------------------------------------------------------------------------
# GDN over projected q|k|v and z rows
# ---------------------------------------------------------------------------


class _GdnProjected(_Gdn):
    """``qwen4moe_gdn`` from the in-projection on: the fixed BF16 b|a projection, the pack into
    the fused program's in-projection rows, then its conv, recurrence and gated norm, with the
    norm writing ``out`` (the out_proj input) in place of the fused program's scratch rows."""

    def __init__(self, g: Qwen4MoeGeometry, max_rows: int, decode: bool):
        super().__init__(g, max_rows, decode=decode)
        self.ba_width = 2 * g.gdn_value_heads
        self.ba_proj = projection(self.ba_width, g.hidden, False, fixed_bf16=True,
                                  fixed_tiles=qwen4moe_decode_tiles(self.ba_width, g.hidden))
        self.pack = _RowPack((self.c, self.v, self.ba_width))
        self.decode = bool(decode)

    def key(self) -> tuple:
        return ("projected", self.ba_proj.key(), self.g, self.decode,
                None if self.chunked is None else self.chunked.key()) + self.replay_key

    @cute.jit
    def projected(self, x: cute.Pointer, qkv: cute.Pointer, z: cute.Pointer, w_ba: cute.Pointer,
                  conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer,
                  conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                  out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32,
                  stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        c, v, p = self.c, self.v, self.p
        m = Int64(rows)
        base = Int64(scratch.toint())
        qkv_off = base + _align_i64(m * Int64(p * 2))
        o_off = qkv_off + _align_i64(m * Int64(c * 2))
        # The fused program's y rows are unused here (the norm writes `out`): b|a lands there first.
        ba_off = o_off + _align_i64(m * Int64(v * 2))
        bf16 = cutlass.BFloat16
        proj = _ptr(bf16, base)
        self.ba_proj(x, w_ba, w_ba, w_ba, _ptr(bf16, ba_off), rows, stream, live_rows_ptr=live_rows_ptr)
        self.pack(qkv, z, _ptr(bf16, ba_off), _ptr(bf16, ba_off), proj, rows, stream, live_rows_ptr=live_rows_ptr)
        self.conv._launch(proj, conv_w, conv_state, slots, seq_first, _ptr(bf16, qkv_off), rows, stream,
                          live_rows_ptr=live_rows_ptr)
        self.conv_state(proj, conv_state, slots, seq_first,
                        _ptr(bf16, Int64(replay.toint()) + Int64(self.replay["proj"])), spec, rows, stream,
                        live_rows_ptr=live_rows_ptr)
        zp = _ptr(bf16, base + Int64(c * 2))
        b_raw = _ptr(bf16, base + Int64((c + v) * 2), 2)
        a_raw = _ptr(bf16, base + Int64((c + v + self.g.gdn_value_heads) * 2), 2)
        if cutlass.const_expr(self.chunked is None):
            self.recurrent._launch(_ptr(bf16, qkv_off), a_raw, b_raw, a_log, dt_bias, state, slots, seq_first,
                                   _ptr(bf16, o_off), replay, spec, rows, stream, live_rows_ptr=live_rows_ptr)
        else:
            if cutlass.const_expr(live_rows_ptr is not None):
                raise ValueError("_GdnProjected chunked prefill route does not support live_rows_ptr")
            if rows > Int32(CHUNKED_MIN_ROWS):
                self.chunked(_ptr(bf16, qkv_off), a_raw, b_raw, a_log, dt_bias, state, slots, _ptr(bf16, o_off),
                             ba_off + _align_i64(m * Int64(v * 2)), p, rows, stream)
            else:
                self.recurrent._launch(_ptr(bf16, qkv_off), a_raw, b_raw, a_log, dt_bias, state, slots, seq_first,
                                       _ptr(bf16, o_off), replay, spec, rows, stream, live_rows_ptr=live_rows_ptr)
        self.norm._launch(_ptr(bf16, o_off), zp, norm_w, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _GdnProjectedSpec(_GdnProjected):
    @cute.jit
    def __call__(self, x: cute.Pointer, qkv: cute.Pointer, z: cute.Pointer, w_ba: cute.Pointer,
                 conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer,
                 conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer, rows: Int32, spec: Int32,
                 stream: cuda.CUstream):
        self.projected(x, qkv, z, w_ba, conv_w, a_log, dt_bias, norm_w, conv_state, state, slots, seq_first,
                       out, replay, scratch, rows, spec, stream)


class _GdnProjectedSpecLive:
    def __init__(self, inner: _GdnProjectedSpec):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, qkv: cute.Pointer, z: cute.Pointer, w_ba: cute.Pointer,
                 conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer,
                 conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, replay: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.inner.projected(x, qkv, z, w_ba, conv_w, a_log, dt_bias, norm_w, conv_state, state, slots,
                             seq_first, out, replay, scratch, rows, spec, stream, live_rows_ptr=live_rows_ptr)


class _GdnProjectedPrefill(_GdnProjected):
    """Prefill capacities: no replay record; the state advances (spec 0). The replay pointer the
    conv-state stage never writes at spec 0 is bound to ``state``, as ``qwen4moe_gdn`` does."""

    @cute.jit
    def __call__(self, x: cute.Pointer, qkv: cute.Pointer, z: cute.Pointer, w_ba: cute.Pointer,
                 conv_w: cute.Pointer, a_log: cute.Pointer, dt_bias: cute.Pointer, norm_w: cute.Pointer,
                 conv_state: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.projected(x, qkv, z, w_ba, conv_w, a_log, dt_bias, norm_w, conv_state, state, slots, seq_first,
                       out, state, scratch, rows, Int32(0), stream)


def compile_qwen4moe_gdn_projected_aot(g: Qwen4MoeGeometry = QWEN4_MOE, *, max_rows: int,
                                       decode: bool | None = None, live_rows: bool = False):
    """``qwen4moe_gdn_projected_m{max_rows}``; see the module docstring. Decode capacities
    (``max_rows <= 128`` unless ``decode`` says otherwise) keep the replay record and ``spec``."""
    _check(g)
    max_rows = int(max_rows)
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    spec = max_rows <= 128 if decode is None else bool(decode)
    if live_rows and not spec:
        raise ValueError("live_rows is supported only for decode qwen4moe_gdn_projected programs")
    launch = (_GdnProjectedSpec if spec else _GdnProjectedPrefill)(g, max_rows, spec)
    program_launch = _GdnProjectedSpecLive(launch) if live_rows else launch
    chunked = 0 if launch.chunked is None else launch.chunked.nbytes
    record = launch.replay["bytes"]
    h, c, v, heads = g.hidden, g.gdn_conv_width, g.gdn_value_width, g.gdn_value_heads
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("qkv", torch.bfloat16, f"[rows,{c}]", note="in_proj_qkv rows"),
        Operand("z", torch.bfloat16, f"[rows,{v}]", note="in_proj_z rows"),
        Operand("w_ba", torch.bfloat16, f"[{2 * heads},{h}]", note="cat(in_proj_b, in_proj_a)"),
        Operand("conv_w", torch.float32, f"[{c},4]", align=4),
        Operand("a_log", torch.float32, f"[{heads}]", align=4),
        Operand("dt_bias", torch.float32, f"[{heads}]", align=4),
        Operand("norm_w", torch.bfloat16, f"[{g.gdn_head_dim}]"),
        Operand("conv_state", torch.bfloat16, f"[slots,3,{c}]", "inout", align=2),
        Operand("state", torch.float32, f"[slots,{heads},128,128]", "inout"),
        Operand("slots", torch.int32, "[rows]", align=4),
        Operand("seq_first", torch.int32, "[rows]", align=4),
        Operand("out", torch.bfloat16, f"[rows,{v}]", "out", note="gated-norm rows (out_proj input)"),
        *((Operand("replay", torch.float32, f"[{record // 4}]", "out",
                   note="speculative replay record (gdn_replay_layout)"),) if spec else ()),
        Operand("scratch", torch.uint8, "[qwen4_gdn_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        program_launch, name="qwen4moe_gdn_projected", operands=operands,
        scalars=(Scalar("rows"), Scalar("spec")) if spec else (Scalar("rows"),),
        key=(max_rows, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "key_heads": g.gdn_key_heads, "value_heads": heads, "head_dim": g.gdn_head_dim,
                  "max_rows": max_rows, "in_width": g.gdn_in_width, "eps": g.norm_eps, "projected_inputs": True,
                  "chunked_min_rows": CHUNKED_MIN_ROWS if chunked else None,
                  "replay_rows": launch.replay_rows if spec else None, "replay_bytes": record if spec else None,
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: gdn_scratch_bytes(g, rows, chunked)},
        doc=__doc__,
    )


# ---------------------------------------------------------------------------
# Row-generic stages
# ---------------------------------------------------------------------------


class _AttnPack:
    def __init__(self, g):
        self.widths = (2 * g.heads * g.head_dim, g.kv_heads * g.head_dim, g.kv_heads * g.head_dim,
                       (g.index_heads + 1) * g.index_head_dim)
        if sum(self.widths) != g.attn_in_width:
            raise ValueError("attention pack widths disagree with attn_in_width")
        self.pack = _RowPack(self.widths)

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, index_qk: cute.Pointer,
                 proj: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.pack(q, k, v, index_qk, proj, rows, stream)


class _AttnPackLive:
    def __init__(self, inner: _AttnPack):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, index_qk: cute.Pointer,
                 proj: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.pack(q, k, v, index_qk, proj, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4moe_attn_pack_aot(g: Qwen4MoeGeometry = QWEN4_MOE, *, live_rows: bool = False):
    """``proj = q | k | v | index_qk`` per row: ``qwen4moe_attn_post``'s ``proj`` input."""
    _check(g)
    launch = _AttnPack(g)
    q, k, v, i = launch.widths
    operands = with_live_rows((
        Operand("q", torch.bfloat16, f"[rows,{q}]", note="q_proj rows (per head q then gate)"),
        Operand("k", torch.bfloat16, f"[rows,{k}]"),
        Operand("v", torch.bfloat16, f"[rows,{v}]"),
        Operand("index_qk", torch.bfloat16, f"[rows,{i}]", note="indexer.index_qk_proj rows"),
        Operand("proj", torch.bfloat16, f"[rows,{g.attn_in_width}]", "out"),
    ), live_rows)
    return compile_program(_AttnPackLive(launch) if live_rows else launch, name="qwen4moe_attn_pack",
        operands=operands, scalars=(Scalar("rows"),),
        key=(g, launch.widths) + (("live_rows",) if live_rows else ()),
        geometry={"widths": list(launch.widths), "in_width": g.attn_in_width,
                  **({"live_rows": True} if live_rows else {})}, doc=__doc__)


class _AttnGate:
    def __init__(self, g):
        self.gate = Qwen4GateMul(g.heads * g.head_dim)

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, out: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.gate._launch(attn, gate, out, rows, stream)


class _AttnGateLive:
    def __init__(self, inner: _AttnGate):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.gate._launch(attn, gate, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4moe_attn_gate_aot(g: Qwen4MoeGeometry = QWEN4_MOE, *, live_rows: bool = False):
    """``out = bf16(attn * bf16(sigmoid(gate)))``: ``qwen4moe_attn_o`` before its o_proj."""
    _check(g)
    w = g.heads * g.head_dim
    operands = with_live_rows((
        Operand("attn", torch.bfloat16, f"[rows,{w}]"),
        Operand("gate", torch.bfloat16, f"[rows,{w}]"),
        Operand("out", torch.bfloat16, f"[rows,{w}]", "out", note="o_proj input"),
    ), live_rows)
    launch = _AttnGate(g)
    return compile_program(_AttnGateLive(launch) if live_rows else launch, name="qwen4moe_attn_gate",
        operands=operands, scalars=(Scalar("rows"),), key=(g,) + (("live_rows",) if live_rows else ()),
        geometry={"width": w, **({"live_rows": True} if live_rows else {})}, doc=__doc__)


def shared_act_scratch_bytes(g: Qwen4MoeGeometry, rows: int) -> int:
    """gate | up BF16 ``[rows, 2I]``."""
    return _align(max(int(rows), 1) * 2 * g.shared_inter * 2)


class _SharedAct:
    def __init__(self, g):
        i = g.shared_inter
        self.join = _RowPack((i, i))
        self.swiglu = Qwen4SwiGLU(i, 2 * i)
        self.dot = _RowDot(g.hidden)

    @cute.jit
    def body(self, x: cute.Pointer, gate: cute.Pointer, up: cute.Pointer, w_gate: cute.Pointer,
             hidden: cute.Pointer, logit: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        packed = _ptr(cutlass.BFloat16, Int64(scratch.toint()))
        self.join(gate, up, gate, gate, packed, rows, stream, live_rows_ptr=live_rows_ptr)
        self.swiglu._launch(packed, hidden, rows, stream, live_rows_ptr=live_rows_ptr)
        self.dot(x, w_gate, logit, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, gate: cute.Pointer, up: cute.Pointer, w_gate: cute.Pointer,
                 hidden: cute.Pointer, logit: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.body(x, gate, up, w_gate, hidden, logit, scratch, rows, stream)


class _SharedActLive:
    def __init__(self, inner: _SharedAct):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, gate: cute.Pointer, up: cute.Pointer, w_gate: cute.Pointer,
                 hidden: cute.Pointer, logit: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.body(x, gate, up, w_gate, hidden, logit, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4moe_shared_act_aot(g: Qwen4MoeGeometry = QWEN4_MOE, *, live_rows: bool = False):
    """Shared-expert SwiGLU over trellis gate/up rows, and the BF16 shared-expert gate logit."""
    _check(g)
    h, i = g.hidden, g.shared_inter
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("gate", torch.bfloat16, f"[rows,{i}]", note="shared_expert.gate_proj rows"),
        Operand("up", torch.bfloat16, f"[rows,{i}]", note="shared_expert.up_proj rows"),
        Operand("w_gate", torch.bfloat16, f"[1,{h}]", note="shared_expert_gate"),
        Operand("hidden", torch.bfloat16, f"[rows,{i}]", "out", note="down_proj input"),
        Operand("logit", torch.bfloat16, "[rows]", "out", align=2),
        Operand("scratch", torch.uint8, "[shared_act_scratch_bytes]", "scratch"),
    ), live_rows)
    launch = _SharedAct(g)
    return compile_program(_SharedActLive(launch) if live_rows else launch, name="qwen4moe_shared_act",
        operands=operands, scalars=(Scalar("rows"),), key=(g,) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "inter": i, **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: shared_act_scratch_bytes(g, rows)}, doc=__doc__)


class _SharedActJoined(_SharedAct):
    @cute.jit
    def body_joined(self, x: cute.Pointer, gate_up: cute.Pointer, w_gate: cute.Pointer, hidden: cute.Pointer,
                    logit: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                    live_rows_ptr: cute.Pointer | None = None):
        self.swiglu._launch(gate_up, hidden, rows, stream, live_rows_ptr=live_rows_ptr)
        self.dot(x, w_gate, logit, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, gate_up: cute.Pointer, w_gate: cute.Pointer, hidden: cute.Pointer,
                 logit: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body_joined(x, gate_up, w_gate, hidden, logit, rows, stream)


class _SharedActJoinedLive:
    def __init__(self, inner: _SharedActJoined):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, gate_up: cute.Pointer, w_gate: cute.Pointer, hidden: cute.Pointer,
                 logit: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body_joined(x, gate_up, w_gate, hidden, logit, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4moe_shared_act_joined_aot(g: Qwen4MoeGeometry = QWEN4_MOE, *, live_rows: bool = False):
    """``qwen4moe_shared_act`` on gate and up rows that already lie side by side (one stacked launch wrote both).

    ``live_rows=True`` appends ``live_rows_ptr`` (clamped to ``[0, rows]``: ``< 0`` -> ``0``, ``> rows`` or ``NULL`` ->
    full bucket ``rows``), bounding active rows so padded rows are neither read nor written; ``*live_rows_ptr`` must
    not change between ``ingress`` and the consuming prequant/stacked/output GEMMs."""
    _check(g)
    h, i = g.hidden, g.shared_inter
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("gate_up", torch.bfloat16, f"[rows,{2 * i}]", note="shared_expert gate_proj | up_proj rows"),
        Operand("w_gate", torch.bfloat16, f"[1,{h}]", note="shared_expert_gate"),
        Operand("hidden", torch.bfloat16, f"[rows,{i}]", "out", note="down_proj input"),
        Operand("logit", torch.bfloat16, "[rows]", "out", align=2)), live_rows)
    launch = _SharedActJoined(g)
    return compile_program(_SharedActJoinedLive(launch) if live_rows else launch, name="qwen4moe_shared_act_joined",
        operands=operands,
        scalars=(Scalar("rows"),), key=(g,) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "inter": i, **({"live_rows": True} if live_rows else {})},
        doc=compile_qwen4moe_shared_act_joined_aot.__doc__)


class _SharedGate:
    def __init__(self, g):
        self.scale = Qwen4SharedGate(g.hidden, 1, 0)

    @cute.jit
    def __call__(self, logit: cute.Pointer, down: cute.Pointer, out: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.scale._launch(logit, down, out, rows, stream)


class _SharedGateLive:
    def __init__(self, inner: _SharedGate):
        self.inner = inner

    @cute.jit
    def __call__(self, logit: cute.Pointer, down: cute.Pointer, out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.scale._launch(logit, down, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4moe_shared_gate_aot(g: Qwen4MoeGeometry = QWEN4_MOE, *, live_rows: bool = False):
    """``out = bf16(bf16(sigmoid(logit)) * down)``: the shared expert's output."""
    _check(g)
    h = g.hidden
    operands = with_live_rows((
        Operand("logit", torch.bfloat16, "[rows]", align=2),
        Operand("down", torch.bfloat16, f"[rows,{h}]", note="shared_expert.down_proj rows"),
        Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
    ), live_rows)
    launch = _SharedGate(g)
    return compile_program(_SharedGateLive(launch) if live_rows else launch, name="qwen4moe_shared_gate",
        operands=operands, scalars=(Scalar("rows"),), key=(g,) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, **({"live_rows": True} if live_rows else {})}, doc=__doc__)


class _MtpNormLive:
    def __init__(self, inner: Qwen4MtpNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, hidden: cute.Pointer, hidden_rows: cute.Pointer, embed: cute.Pointer,
                 norm_hidden: cute.Pointer, norm_embed: cute.Pointer, normed_hidden: cute.Pointer,
                 normed_embed: cute.Pointer, inject: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(hidden, hidden_rows, embed, norm_hidden, norm_embed, normed_hidden,
                           normed_embed, inject, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4moe_mtp_norm_aot(g: Qwen4MoeGeometry = QWEN4_MOE, *, live_rows: bool = False):
    """Gather and normalize exactly as mtp_feedback, leaving both FCs to the compact core.
    The hidden FC consumes rows * streams contiguous H-wide rows. The embedding FC consumes
    rows H-wide rows. The caller supplies the two output buffers and unit-injection vector.
    """
    _check(g)
    h, n = g.hidden, g.hc_count
    launch = Qwen4MtpNorm(h, n, g.norm_eps)
    operands = with_live_rows((
        Operand("hidden", torch.bfloat16, f"[source_rows,{n},{h}]"),
        Operand("hidden_rows", torch.int32, "[rows]", align=4),
        Operand("embed", torch.bfloat16, f"[rows,{h}]"),
        Operand("norm_hidden", torch.bfloat16, f"[{n * h}]"),
        Operand("norm_embed", torch.bfloat16, f"[{h}]"),
        Operand("normed_hidden", torch.bfloat16, f"[rows,{n},{h}]", "out"),
        Operand("normed_embed", torch.bfloat16, f"[rows,{h}]", "out"),
        Operand("inject", torch.bfloat16, f"[rows,{n}]", "out", align=2),
    ), live_rows)
    return compile_program(_MtpNormLive(launch) if live_rows else launch, name="qwen4moe_mtp_norm",
        operands=operands, scalars=(Scalar("rows"),), key=(g,) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "streams": n, "eps": g.norm_eps, **({"live_rows": True} if live_rows else {})},
        doc=compile_qwen4moe_mtp_norm_aot.__doc__)
