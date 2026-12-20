"""Ergo's rank-local QKV producer, paged/ring GQA, and circular cache commit."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.intrinsics import rsqrt_approx_ftz_f32
from b12x.attention._shared.gqa_int_cache import store_int_head_strided32, zero_record_pad
from b12x.attention._shared.kv_int_quant import KV_INT_LAYOUT_VERSION, shfl_idx_f32
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._mimo_kernels import MimoGqaAttention, MimoQkvRope, MimoRingCommit
from .pointwise import _add, _fma, _mul, _view


def rotary_tables(positions):
    """Load-time tables for position-major [P,64]. The vendor creates inv_freq on CPU."""
    pair = torch.arange(0, 128, 2, dtype=torch.float32, device="cpu")
    inv_freq = 1.0 / (1_000_000.0 ** (pair / 128))
    angles = positions.double().unsqueeze(-1) * inv_freq.to(positions.device, torch.float64)
    return angles.cos().float(), angles.sin().float()


def _kv_params(heads, kind, kv_cache):
    if heads not in (32, 64) or kind not in ("swa", "full") or kv_cache not in ("bf16", "fp8", "i8"):
        raise ValueError("Ergo requires 32/64 query heads, swa/full attention and bf16/fp8/i8 KV")
    return dict(heads=heads, kv_heads=heads // 8, head=128, v_head=128,
                kv8="e4m3" if kv_cache == "fp8" else None,
                kv_int="i8" if kv_cache == "i8" else None, kv_group=0 if kv_cache == "fp8" else 64)


def _abi(launch, kind, kv_cache):
    return dict(heads=launch.heads, kv_heads=launch.kv_heads, head_dim=128, kind=kind,
                window=512 if kind == "swa" else 0, kv_cache=kv_cache, record_bytes=launch.record_bytes,
                **(dict(kv_group=0) if kv_cache == "fp8" else
                   dict(kv_group=64, kv_layout_version=KV_INT_LAYOUT_VERSION,
                        k_format="i8", v_format="i8") if kv_cache == "i8" else {}))


def _record(name, rows, size, fmt, mode="in"):
    if fmt == "bf16":
        return Operand(name, torch.bfloat16, f"[{rows},{size // 2}]", mode)
    return Operand(name, torch.uint8, f"[{rows},{size}]", mode)


@cute.jit
def _rms_inv(src: cute.Tensor, base: Int64, lane: Int32) -> Float32:
    # ATen vectorized_layer_norm_kernel: each lane sums four adjacent
    # elements with FMA, then lane 0 receives SHFL.DOWN 16,8,4,2,1.
    # Only the first of its four warps is nonempty at width 128.
    squares = Float32(0.0)
    for j in cutlass.range_constexpr(4):
        value = Float32(src[base + Int64(lane * Int32(4) + Int32(j))])
        squares = _fma(value, value, squares)
    for step in cutlass.range_constexpr(5):
        squares = _add(squares, cute.arch.shuffle_sync_down(squares, offset=16 >> step))
    total = shfl_idx_f32(squares, Int32(0))
    return rsqrt_approx_ftz_f32(_add(_mul(total, Float32(1.0 / 128)), Float32(1e-12)))


@cute.jit
def _rms_element(src: cute.Tensor, base: Int64, weight: cute.Tensor, dim: Int32, inv: Float32) -> Float32:
    return _bf16(_mul(Float32(weight[dim]), _mul(Float32(src[base + Int64(dim)]), inv)))


class ErgoQkvPost(MimoQkvRope):
    def __init__(self, heads, kind, kv_cache):
        super().__init__(v_scale=1.0, **_kv_params(heads, kind, kv_cache))
        self.rotary = kind == "swa"

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer, slots: cute.Pointer,
                 query: cute.Pointer, cache: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            self.post(qkv, q_weight, k_weight, positions, cos, sin, slots, query, cache).launch(
                grid=(rows, self.heads + self.kv_heads, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def post(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
             positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer, slots: cute.Pointer,
             query: cute.Pointer, cache: cute.Pointer):
        row, head, _ = cute.arch.block_idx()
        lane = Int32(cute.arch.thread_idx()[0])
        base = Int64(row) * Int64(self.width) + Int64(head) * Int64(128)
        src = _view(qkv)
        weight = _view(q_weight)
        if head >= Int32(self.heads):
            weight = _view(k_weight)

        inv = _rms_inv(src, base, lane)
        values = cute.make_rmem_tensor((4,), Float32)
        for slab in cutlass.range_constexpr(4):
            dim = lane + Int32(32 * slab)
            value = _rms_element(src, base, weight, dim, inv)
            if cutlass.const_expr(self.rotary):
                # A negative query position denotes an inactive row, with no table entry.
                pos = Int64(_view(positions)[row])
                if pos >= Int64(0):
                    partner = cute.arch.shuffle_sync_bfly(value, offset=1)
                    partner = cutlass.select_((lane & Int32(1)) == Int32(0), -partner, partner)
                    at = pos * Int64(64) + Int64(dim // Int32(2))
                    value = _bf16(_add(_mul(value, Float32(_view(cos)[at])),
                                       _mul(partner, Float32(_view(sin)[at]))))
            values[slab] = value

        if head < Int32(self.heads):
            dst = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(128)
            for slab in cutlass.range_constexpr(4):
                _view(query)[dst + Int64(lane) + Int64(32 * slab)] = BFloat16(values[slab])
        else:
            slot = Int64(_view(slots)[row])
            if slot >= Int64(0):
                kv_head = head - Int32(self.heads)
                record = Int64(cache.toint()) + slot * Int64(self.record_bytes)
                v = cute.make_rmem_tensor((4,), Float32)
                for slab in cutlass.range_constexpr(4):
                    v[slab] = Float32(src[base + Int64(self.kv_heads * 128 + 32 * slab) + Int64(lane)])
                if cutlass.const_expr(self.int_layout is not None):
                    store_int_head_strided32(values, record, kv_head, lane, self.int_layout, True)
                    store_int_head_strided32(v, record, kv_head, lane, self.int_layout, False)
                    if kv_head == Int32(0):
                        zero_record_pad(record, lane, self.int_layout)
                elif cutlass.const_expr(self.kv_fp8):
                    payload = record + Int64(kv_head) * Int64(128)
                    scale = record + Int64(self.kv_heads * 256) + Int64(kv_head) * Int64(4)
                    self._store_fp8(values, 4, payload, scale, lane)
                    self._store_fp8(v, 4, payload + Int64(self.kv_heads * 128),
                                    scale + Int64(self.kv_heads * 4), lane)
                else:
                    dst = slot * Int64(self.record) + Int64(kv_head) * Int64(128)
                    for slab in cutlass.range_constexpr(4):
                        at = dst + Int64(lane) + Int64(32 * slab)
                        _view(cache)[at] = BFloat16(values[slab])
                        _view(cache)[at + Int64(self.kv_heads * 128)] = BFloat16(v[slab])


class _ErgoQkvPostLive(ErgoQkvPost):
    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer, slots: cute.Pointer,
                 query: cute.Pointer, cache: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            self.post_live(qkv, q_weight, k_weight, positions, cos, sin, slots, query, cache,
                           rows, live_rows_ptr).launch(
                grid=(rows, self.heads + self.kv_heads, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def post_live(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                  positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer, slots: cute.Pointer,
                  query: cute.Pointer, cache: cute.Pointer, rows: Int32, live_rows_ptr: cute.Pointer):
        row, head, _ = cute.arch.block_idx()
        if Int32(row) >= load_live_rows(rows, live_rows_ptr):
            exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        base = Int64(row) * Int64(self.width) + Int64(head) * Int64(128)
        src = _view(qkv)
        weight = _view(q_weight)
        if head >= Int32(self.heads):
            weight = _view(k_weight)

        squares = Float32(0.0)
        for j in cutlass.range_constexpr(4):
            value = Float32(src[base + Int64(lane * Int32(4) + Int32(j))])
            squares = _fma(value, value, squares)
        for step in cutlass.range_constexpr(5):
            squares = _add(squares, cute.arch.shuffle_sync_down(squares, offset=16 >> step))
        total = shfl_idx_f32(squares, Int32(0))
        inv = rsqrt_approx_ftz_f32(_add(_mul(total, Float32(1.0 / 128)), Float32(1e-12)))

        values = cute.make_rmem_tensor((4,), Float32)
        for slab in cutlass.range_constexpr(4):
            dim = lane + Int32(32 * slab)
            value = _bf16(_mul(Float32(weight[dim]), _mul(Float32(src[base + Int64(dim)]), inv)))
            if cutlass.const_expr(self.rotary):
                pos = Int64(_view(positions)[row])
                if pos >= Int64(0):
                    partner = cute.arch.shuffle_sync_bfly(value, offset=1)
                    partner = cutlass.select_((lane & Int32(1)) == Int32(0), -partner, partner)
                    at = pos * Int64(64) + Int64(dim // Int32(2))
                    value = _bf16(_add(_mul(value, Float32(_view(cos)[at])),
                                       _mul(partner, Float32(_view(sin)[at]))))
            values[slab] = value

        if head < Int32(self.heads):
            dst = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(128)
            for slab in cutlass.range_constexpr(4):
                _view(query)[dst + Int64(lane) + Int64(32 * slab)] = BFloat16(values[slab])
        else:
            slot = Int64(_view(slots)[row])
            if slot >= Int64(0):
                kv_head = head - Int32(self.heads)
                record = Int64(cache.toint()) + slot * Int64(self.record_bytes)
                v = cute.make_rmem_tensor((4,), Float32)
                for slab in cutlass.range_constexpr(4):
                    v[slab] = Float32(src[base + Int64(self.kv_heads * 128 + 32 * slab) + Int64(lane)])
                if cutlass.const_expr(self.int_layout is not None):
                    store_int_head_strided32(values, record, kv_head, lane, self.int_layout, True)
                    store_int_head_strided32(v, record, kv_head, lane, self.int_layout, False)
                    if kv_head == Int32(0):
                        zero_record_pad(record, lane, self.int_layout)
                elif cutlass.const_expr(self.kv_fp8):
                    payload = record + Int64(kv_head) * Int64(128)
                    scale = record + Int64(self.kv_heads * 256) + Int64(kv_head) * Int64(4)
                    self._store_fp8(values, 4, payload, scale, lane)
                    self._store_fp8(v, 4, payload + Int64(self.kv_heads * 128),
                                    scale + Int64(self.kv_heads * 4), lane)
                else:
                    dst = slot * Int64(self.record) + Int64(kv_head) * Int64(128)
                    for slab in cutlass.range_constexpr(4):
                        at = dst + Int64(lane) + Int64(32 * slab)
                        _view(cache)[at] = BFloat16(values[slab])
                        _view(cache)[at + Int64(self.kv_heads * 128)] = BFloat16(v[slab])


def compile_ergo_qkv_post_aot(*, heads=64, kind, kv_cache="bf16", live_rows: bool = False):
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    launch = (_ErgoQkvPostLive if live_rows else ErgoQkvPost)(heads, kind, kv_cache)
    return compile_program(launch, name=f"ergo_qkv_post_{kind}", operands=with_live_rows((
        Operand("qkv", torch.bfloat16, f"[rows,{launch.width}]"),
        Operand("q_weight", torch.float32, "[128]"), Operand("k_weight", torch.float32, "[128]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("cos", torch.float32, "[positions,64] (ignored on full)"),
        Operand("sin", torch.float32, "[positions,64] (ignored on full)"),
        Operand("slots", torch.int64, "[rows]", align=8),
        Operand("query", torch.bfloat16, f"[rows,{heads},128]", "out"),
        _record("cache", "slots", launch.record_bytes, kv_cache, "inout")), live_rows),
        scalars=(Scalar("rows"),), key=(heads, kind, kv_cache) + (("live_rows",) if live_rows else ()),
        geometry=dict(_abi(launch, kind, kv_cache), **({"live_rows": True} if live_rows else {})))


class ErgoGqaAttention(MimoGqaAttention):
    def __init__(self, heads, kind, kv_cache):
        super().__init__(**_kv_params(heads, kind, kv_cache), tokens=1, window=512 if kind == "swa" else 0,
                         paged=kind == "full", sink=False, direct=True, softmax_scale=128**-0.5,
                         page_rows=64, ring_rows=576)


class _Paged:
    def __init__(self, attention):
        self.attn = attention

    @cute.jit
    def __call__(self, q: cute.Pointer, kv: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, rows: Int32, table_stride: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            unused = cute.recast_ptr(out, dtype=Float32)
            self.attn(q, kv, kv, positions, page_table, positions, page_table, q, out, unused, unused,
                      rows, table_stride, Int32(1), stream)


class _PagedLive:
    def __init__(self, inner: _Paged):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, kv: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, table_stride: Int32,
                 stream: cuda.CUstream):
        if rows > Int32(0):
            unused = cute.recast_ptr(out, dtype=Float32)
            self.inner.attn._launch(q, kv, kv, positions, page_table, positions, page_table, q, out,
                                    unused, unused, rows, table_stride, Int32(1), stream,
                                    live_rows_ptr=live_rows_ptr)


class _Sliding:
    def __init__(self, attention):
        self.attn = attention

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            unused = cute.recast_ptr(out, dtype=Float32)
            self.attn(q, ring, kv_step, positions, seq_first, ring_slots, seq_first, q, out, unused, unused,
                      rows, Int32(0), Int32(1), stream)


class _SlidingLive:
    def __init__(self, inner: _Sliding):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            unused = cute.recast_ptr(out, dtype=Float32)
            self.inner.attn._launch(q, ring, kv_step, positions, seq_first, ring_slots, seq_first, q, out,
                                    unused, unused, rows, Int32(0), Int32(1), stream,
                                    live_rows_ptr=live_rows_ptr)


def compile_ergo_attention_aot(*, heads=64, kind, kv_cache="bf16", live_rows: bool = False):
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    attn = ErgoGqaAttention(heads, kind, kv_cache)
    size = attn.record_bytes
    positions = Operand("positions", torch.int64, "[rows]", align=8)
    scalars = (Scalar("rows"),)
    if kind == "full":
        launch = _Paged(attn)
        program_launch = _PagedLive(launch) if live_rows else launch
        middle = (_record("kv", "pages*64", size, kv_cache), positions,
                  Operand("page_table", torch.int32, "[rows|1,table_stride]", align=4))
        scalars += (Scalar("table_stride"),)
    else:
        launch = _Sliding(attn)
        program_launch = _SlidingLive(launch) if live_rows else launch
        middle = (_record("kv_step", "rows", size, kv_cache), _record("ring", "rings*576", size, kv_cache),
                  positions, Operand("ring_slots", torch.int64, "[rows]", align=8),
                  Operand("seq_first", torch.int32, "[rows]", align=4))
    shape = f"[rows,{heads},128]"
    return compile_program(program_launch, name=f"ergo_attention_{kind}",
        operands=with_live_rows((Operand("q", torch.bfloat16, shape), *middle,
                                 Operand("out", torch.bfloat16, shape, "out")), live_rows),
        scalars=scalars, key=attn.key() + (("live_rows",) if live_rows else ()),
        geometry=dict(_abi(attn, kind, kv_cache), rows_per_cta=1, page_rows=64, ring_rows=576,
                      **({"live_rows": True} if live_rows else {})))


class _SwaCommitLive:
    def __init__(self, inner: MimoRingCommit):
        self.inner = inner

    @cute.jit
    def __call__(self, kv_step: cute.Pointer, ring: cute.Pointer, ring_slots: cute.Pointer,
                 seq_first: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            self.inner._launch(kv_step, ring, ring_slots, seq_first, rows, stream,
                               live_rows_ptr=live_rows_ptr)


def compile_ergo_swa_commit_aot(*, heads=64, kv_cache="bf16", live_rows: bool = False):
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    post = ErgoQkvPost(heads, "swa", kv_cache)
    launch = MimoRingCommit(record=post.record, record_bytes=post.record_bytes, ring_rows=576)
    program_launch = _SwaCommitLive(launch) if live_rows else launch
    return compile_program(program_launch, name="ergo_swa_commit", operands=with_live_rows((
        _record("kv_step", "rows", post.record_bytes, kv_cache),
        _record("ring", "rings*576", post.record_bytes, kv_cache, "inout"),
        Operand("ring_slots", torch.int64, "[rows]", align=8),
        Operand("seq_first", torch.int32, "[rows]", align=4)), live_rows),
        scalars=(Scalar("rows"),), key=(heads, kv_cache) + (("live_rows",) if live_rows else ()),
        geometry=dict(_abi(post, "swa", kv_cache), ring_rows=576,
                      **({"live_rows": True} if live_rows else {})))
