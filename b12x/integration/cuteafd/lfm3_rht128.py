"""Private native D128 LFM3 full-attention RHT+BMS AOT preparation.

Use the actual LFM3 post-norm/RoPE producer and native one-query paged
MimoGqaAttention, not a padded selected-position kernel. The original
caller-owned context-length split count and split-row capacity are
preserved. Inverse is fused into the FP32 split merge's final store (and
existing BF16 headwise gate when enabled). The private names and immutable
per-layer sign-table operands distinguish rotated from base formats.
No SWA route, no automatic format aliases, no serving registration.

Rotation semantics (matching CuteAFD #486):
- ``i4mr`` (BMS K + BMS V): bind ``k_signs`` and ``v_signs``; rotate Q, K, V
  and inverse-rotate O with ``v_signs``.
- ``i8:i4mr`` (INT8 K + BMS V): bind ``v_signs`` ONLY (``k_signs`` omitted);
  Q and INT8 K stay unrotated, rotate V and inverse-rotate O with ``v_signs``.

Default ABI is exact-row (``live_rows=False``, no trailing live pointer);
``live_rows=True`` appends ``live_rows_ptr``.
"""
from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x.attention._shared.gqa_bms_rht128 import (
    rht_bms_head_strided32,
    rotated_bms_base_format,
    rotated_bms_rotates_k,
)
from b12x.attention._shared.gqa_int_cache import integer_page_layout, integer_record_layout
from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION
from b12x.attention._shared.rht128 import RHT_LAYOUT_VERSION

from ._common import AotProgram, Operand, Scalar, compile_program
from ._glm_kernels import _bf16
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._mimo_kernels import LOG2_E, MAX_SPLITS, MimoGqaAttention
from ._qwen4_kernels import _sigmoid
from .gqa_bms_seal import validate_launch_rows_stride, validate_staging_slot_stride
from .lfm3 import _QkvPostCore
from .pointwise import _mul, _view


class _RhtPost:
    def __init__(self, kv_heads: int, fmt: str, with_gate: bool, eps: float):
        self.core = _QkvPostCore(kv_heads, fmt, 32, with_gate, eps)

    @cute.jit
    def launch(self, src: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
               cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
               slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
               gate: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
               launch_rows: cute.Pointer, k_signs: cute.Pointer | None,
               v_signs: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
               launch_rows_stride: Int64, stream: cuda.CUstream,
               live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(k_signs is not None and live_rows_ptr is not None):
                self.core.bms_kernel(
                    src, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                    rows=rows, live_rows_ptr=live_rows_ptr, rht_k_signs=k_signs, rht_v_signs=v_signs,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1),
                         block=(32, 1, 1), stream=stream)
            elif cutlass.const_expr(k_signs is not None):
                self.core.bms_kernel(
                    src, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                    rht_k_signs=k_signs, rht_v_signs=v_signs,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1),
                         block=(32, 1, 1), stream=stream)
            elif cutlass.const_expr(live_rows_ptr is not None):
                self.core.bms_kernel(
                    src, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                    rows=rows, live_rows_ptr=live_rows_ptr, rht_v_signs=v_signs,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1),
                         block=(32, 1, 1), stream=stream)
            else:
                self.core.bms_kernel(
                    src, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                    rht_v_signs=v_signs,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1),
                         block=(32, 1, 1), stream=stream)


class _RhtGatedPostKV(_RhtPost):
    @cute.jit
    def __call__(self, qkvg: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 gate: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, k_signs: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.launch(qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    staging, staging_slots, launch_rows, k_signs, v_signs, rows,
                    staging_slot_stride, launch_rows_stride, stream)


class _RhtGatedPostKVLive(_RhtPost):
    @cute.jit
    def __call__(self, qkvg: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 gate: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, k_signs: cute.Pointer, v_signs: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.launch(qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    staging, staging_slots, launch_rows, k_signs, v_signs, rows,
                    staging_slot_stride, launch_rows_stride, stream, live_rows_ptr=live_rows_ptr)


class _RhtGatedPostV(_RhtPost):
    @cute.jit
    def __call__(self, qkvg: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 gate: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.launch(qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    staging, staging_slots, launch_rows, None, v_signs, rows,
                    staging_slot_stride, launch_rows_stride, stream)


class _RhtGatedPostVLive(_RhtPost):
    @cute.jit
    def __call__(self, qkvg: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 gate: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, v_signs: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.launch(qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    staging, staging_slots, launch_rows, None, v_signs, rows,
                    staging_slot_stride, launch_rows_stride, stream, live_rows_ptr=live_rows_ptr)


class _RhtUngatedPostKV(_RhtPost):
    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 k_signs: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.launch(qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache, query,
                    staging, staging_slots, launch_rows, k_signs, v_signs, rows,
                    staging_slot_stride, launch_rows_stride, stream)


class _RhtUngatedPostKVLive(_RhtPost):
    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 k_signs: cute.Pointer, v_signs: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.launch(qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache, query,
                    staging, staging_slots, launch_rows, k_signs, v_signs, rows,
                    staging_slot_stride, launch_rows_stride, stream, live_rows_ptr=live_rows_ptr)


class _RhtUngatedPostV(_RhtPost):
    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 v_signs: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.launch(qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache, query,
                    staging, staging_slots, launch_rows, None, v_signs, rows,
                    staging_slot_stride, launch_rows_stride, stream)


class _RhtUngatedPostVLive(_RhtPost):
    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 v_signs: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.launch(qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache, query,
                    staging, staging_slots, launch_rows, None, v_signs, rows,
                    staging_slot_stride, launch_rows_stride, stream, live_rows_ptr=live_rows_ptr)


def compile_lfm3_rht128_post_aot(*, kv_heads: int, kv_format: str, max_rows: int,
                                 with_gate: bool = True, eps: float = 1e-5,
                                 live_rows: bool = False) -> AotProgram:
    """Actual LFM3 full-layer producer; rotate after norm/RoPE and before BMS."""
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")
    fmt = rotated_bms_base_format(kv_format, 128, 128)
    rotates_k = rotated_bms_rotates_k(kv_format)
    if kv_heads not in (2, 4) or not 1 <= max_rows <= 2**31 - 1:
        raise ValueError("invalid LFM3 geometry")
    if not isinstance(with_gate, bool) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("invalid LFM3 gate or norm epsilon")
    if with_gate:
        if rotates_k:
            cls = _RhtGatedPostKVLive if live_rows else _RhtGatedPostKV
        else:
            cls = _RhtGatedPostVLive if live_rows else _RhtGatedPostV
    else:
        if rotates_k:
            cls = _RhtUngatedPostKVLive if live_rows else _RhtUngatedPostKV
        else:
            cls = _RhtUngatedPostVLive if live_rows else _RhtUngatedPostV
    launch = cls(kv_heads, fmt, with_gate, eps)
    c = launch.core

    def validate(vals):
        rows, staging_stride, launch_stride = vals
        if not 0 <= rows <= max_rows:
            raise ValueError("rows outside planned capacity")
        validate_staging_slot_stride(staging_stride)
        validate_launch_rows_stride(launch_stride, min_channels=c.bms_channels)

    operands = (
        Operand("qkvg" if with_gate else "qkv", torch.bfloat16, f"[rows,{c.in_width}]"),
        Operand("q_weight", torch.bfloat16, "[128]"),
        Operand("k_weight", torch.bfloat16, "[128]"),
        Operand("cos", torch.bfloat16, "[positions,64]"),
        Operand("sin", torch.bfloat16, "[positions,64]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("slots", torch.int64, "[rows]", align=8),
        Operand("query", torch.bfloat16, f"[rows,{c.heads},128]", "out"),
        Operand("cache", torch.uint8, f"[pages,{c.page_stride_bytes}]", "inout"),
    )
    if with_gate:
        operands += (Operand("gate", torch.bfloat16, f"[rows,{c.heads}]", "out"),)
    operands += (
        Operand("staging", torch.bfloat16, f"[staging_slots,64,{c.bms_channels}]", "inout"),
        Operand("staging_slots", torch.int32, "[rows]", align=4),
        Operand("launch_rows", torch.bfloat16, f"[rows,{c.bms_channels}]", "out"),
    )
    if rotates_k:
        operands += (Operand("k_signs", torch.int32, "[4]", align=4),)
    operands += (Operand("v_signs", torch.int32, "[4]", align=4),)
    operands = with_live_rows(operands, live_rows)
    return compile_program(
        launch,
        name="lfm3_rht128_qkvg_post" if with_gate else "lfm3_rht128_qkv_post",
        operands=operands,
        scalars=(
            Scalar("rows"),
            Scalar("staging_slot_stride", "int64"),
            Scalar("launch_rows_stride", "int64"),
        ),
        key=(kv_heads, kv_format, max_rows, with_gate, float(eps), RHT_LAYOUT_VERSION)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "heads": c.heads,
            "kv_heads": kv_heads,
            "head_dim": 128,
            "kv_format": kv_format,
            "base_layout": fmt,
            "kv_cache": kv_format,
            "max_rows": max_rows,
            "in_width": c.in_width,
            "with_gate": with_gate,
            "active_pairs": 32,
            "page_rows": 64,
            "header_bytes": c.page_layout.header_bytes,
            "record_bytes": c.record_bytes,
            "page_stride_bytes": c.page_stride_bytes,
            "staging_channels": c.bms_channels,
            "staging_row_bytes": c.stage_row_bytes,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "rht_layout_version": RHT_LAYOUT_VERSION,
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=validate,
    )


class _RhtSplitMerge128:
    """Original LFM3 ordered split merge, with register-block inverse before BF16."""

    def __init__(self, heads: int, with_gate: bool):
        self.heads, self.with_gate = heads, with_gate

    @cute.jit
    def _launch(self, partial_out: cute.Pointer, partial_lse: cute.Pointer,
                gate: cute.Pointer, out: cute.Pointer, v_signs: cute.Pointer,
                rows: Int32, splits: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(partial_out, partial_lse, gate, out, v_signs, splits).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream
            )
        else:
            self.kernel(
                partial_out, partial_lse, gate, out, v_signs, splits,
                rows=rows, live_rows_ptr=live_rows_ptr,
            ).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, partial_out: cute.Pointer, partial_lse: cute.Pointer,
               gate: cute.Pointer, out: cute.Pointer, v_signs: cute.Pointer,
               splits: Int32, rows: Int32 | None = None,
               live_rows_ptr: cute.Pointer | None = None):
        row_i, head_i, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row_i) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        head, row = Int64(head_i), Int64(row_i)
        lse, po, o = _view(partial_lse), _view(partial_out), _view(out)
        top = Float32(-Float32.inf)
        for s in cutlass.range(splits, unroll=1):
            value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
            if value > top:
                top = value
        total = Float32(0.0)
        acc = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            acc[j] = Float32(0.0)
        for s in cutlass.range(splits, unroll=1):
            base = (row * Int64(splits) + Int64(s)) * Int64(self.heads) + head
            value = Float32(lse[base])
            if value > -Float32.inf:
                w = cute.math.exp2((value - top) * Float32(LOG2_E), fastmath=False)
                total = total + w
                for j in cutlass.range_constexpr(4):
                    acc[j] = acc[j] + w * Float32(po[base * Int64(128) + Int64(32 * j) + Int64(lane)])
        for j in cutlass.range_constexpr(4):
            result = Float32(0.0)
            if total > Float32(0.0):
                result = acc[j] / total
            acc[j] = result
        rht_bms_head_strided32(acc, Int64(v_signs.toint()), lane, 128, inverse=True)
        base = (row * Int64(self.heads) + head) * Int64(128)
        gate_bf16 = Float32(1.0)
        if cutlass.const_expr(self.with_gate):
            gate_bf16 = _bf16(_sigmoid(Float32(_view(gate)[row * Int64(self.heads) + head])))
        for j in cutlass.range_constexpr(4):
            # Gate order matches native _GatedSplitMerge: inverse normalized
            # FP32 O, then round original-basis attention before BF16 gate.
            result = acc[j]
            if cutlass.const_expr(self.with_gate):
                result = _mul(_bf16(result), gate_bf16)
            o[base + Int64(32 * j) + Int64(lane)] = BFloat16(result)


class _RhtFullGqa:
    def __init__(self, kv_heads: int, fmt: str, with_gate: bool):
        self.heads = 4 * kv_heads
        self.attention = MimoGqaAttention(
            heads=self.heads, kv_heads=kv_heads, tokens=1, window=0, paged=True,
            sink=False, direct=False, softmax_scale=128**-0.5, page_rows=64,
            ring_rows=256, head=128, v_head=128, kv_group=64, kv_int=fmt,
        )
        self.merge = _RhtSplitMerge128(self.heads, with_gate)

    @cute.jit
    def launch(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
               pages: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
               scratch: cute.Pointer, v_signs: cute.Pointer,
               rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream,
               live_rows_ptr: cute.Pointer | None = None):
        if (rows > Int32(0)) & (splits > Int32(0)):
            addr = Int64(scratch.toint())
            uv_bytes = Int64(rows) * Int64(splits) * Int64(self.heads * 128 * 4)
            uv = cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=16)
            lse = cute.make_ptr(
                Float32,
                addr + ((uv_bytes + Int64(1023)) // Int64(1024)) * Int64(1024),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.attention._launch(
                q, cache, cache, positions, pages, pages, pages, q,
                out, uv, lse, rows, table_stride, splits, stream, live_rows_ptr=live_rows_ptr,
            )
            self.merge._launch(
                uv, lse, gate, out, v_signs, rows, splits, stream, live_rows_ptr=live_rows_ptr,
            )


class _RhtGatedFullGqa(_RhtFullGqa):
    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                 pages: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self.launch(q, cache, positions, pages, gate, out, scratch, v_signs,
                    rows, table_stride, splits, stream)


class _RhtGatedFullGqaLive(_RhtFullGqa):
    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                 pages: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, v_signs: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self.launch(q, cache, positions, pages, gate, out, scratch, v_signs,
                    rows, table_stride, splits, stream, live_rows_ptr=live_rows_ptr)


class _RhtUngatedFullGqa(_RhtFullGqa):
    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                 pages: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 v_signs: cute.Pointer, rows: Int32, table_stride: Int32, splits: Int32,
                 stream: cuda.CUstream):
        self.launch(q, cache, positions, pages, q, out, scratch, v_signs,
                    rows, table_stride, splits, stream)


class _RhtUngatedFullGqaLive(_RhtFullGqa):
    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                 pages: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 v_signs: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self.launch(q, cache, positions, pages, q, out, scratch, v_signs,
                    rows, table_stride, splits, stream, live_rows_ptr=live_rows_ptr)


def compile_lfm3_rht128_gqa_aot(*, kv_heads: int, kv_format: str, max_rows: int,
                                max_splits: int = 32, with_gate: bool = True,
                                live_rows: bool = False) -> AotProgram:
    """Native paged full GQA with inverse fused into original split merge."""
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")
    fmt = rotated_bms_base_format(kv_format, 128, 128)
    if kv_heads not in (2, 4) or not 1 <= max_rows <= 2**31 - 1 or not 1 <= max_splits <= MAX_SPLITS:
        raise ValueError("invalid LFM3 GQA geometry")
    if not isinstance(with_gate, bool):
        raise ValueError("with_gate must be boolean")
    rec, page = integer_record_layout(kv_heads, 128, 128, fmt), integer_page_layout(kv_heads, 128, 128, fmt)
    heads = 4 * kv_heads
    if with_gate:
        cls = _RhtGatedFullGqaLive if live_rows else _RhtGatedFullGqa
    else:
        cls = _RhtUngatedFullGqaLive if live_rows else _RhtUngatedFullGqa
    launch = cls(kv_heads, fmt, with_gate)
    split_row_capacity = max(max_rows, max_splits)

    def validate(vals):
        rows, stride, splits = vals
        if not 0 <= rows <= max_rows or not 1 <= splits <= max_splits or stride < 0:
            raise ValueError("outside LFM3 RHT planned geometry")
        if rows * splits > split_row_capacity:
            raise ValueError("subdivide launch to fit LFM3 split-row capacity")

    def scratch_bytes(rows):
        align = lambda n: (n + 1023) // 1024 * 1024
        records = min(max(1, rows) * max_splits, split_row_capacity) * heads
        return align(records * 128 * 4) + align(records * 4)

    operands = (
        Operand("q", torch.bfloat16, f"[rows,{heads},128]"),
        Operand("cache", torch.uint8, f"[pages,{page.page_stride_bytes}]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("pages", torch.int32, "[rows|1,table_stride]", align=4),
    )
    if with_gate:
        operands += (Operand("gate", torch.bfloat16, f"[rows,{heads}]"),)
    operands += (
        Operand("out", torch.bfloat16, f"[rows,{heads},128]", "out"),
        Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch"),
        Operand("v_signs", torch.int32, "[4]", align=4),
    )
    operands = with_live_rows(operands, live_rows)
    return compile_program(
        launch,
        name="lfm3_rht128_gqa_gated" if with_gate else "lfm3_rht128_gqa",
        operands=operands,
        scalars=(Scalar("rows"), Scalar("table_stride"), Scalar("splits")),
        key=(kv_heads, kv_format, max_rows, max_splits, with_gate, RHT_LAYOUT_VERSION)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "heads": heads,
            "kv_heads": kv_heads,
            "head_dim": 128,
            "kv_format": kv_format,
            "base_layout": fmt,
            "max_rows": max_rows,
            "record_bytes": rec.record_bytes,
            "max_splits": max_splits,
            "split_row_capacity": split_row_capacity,
            "page_rows": 64,
            "page_stride_bytes": page.page_stride_bytes,
            "header_bytes": page.header_bytes,
            "bms_version": KV_BMS_PAGE_VERSION,
            "gated": with_gate,
            "rht_layout_version": RHT_LAYOUT_VERSION,
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={"scratch": scratch_bytes},
        validate_scalars=validate,
    )
