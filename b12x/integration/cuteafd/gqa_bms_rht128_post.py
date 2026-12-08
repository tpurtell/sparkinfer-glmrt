"""Private shared GQA RHT+BMS composition from BF16 post-RoPE Q/K and V.

Used to qualify the D128 and D256 warp composition independently of family
projection/RoPE. Not a serving adapter or replacement for a family's fused
producer. The Qwen post kernel fuses the same transformation into its own
post-projection registers; a family with D128 can call these shared helpers
at its producer boundary. No base format aliases are registered.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x.attention._shared.gqa_bms_rht128 import rotated_bms_base_format, rht_bms_head_strided32
from b12x.attention._shared.gqa_int_cache import (
    integer_record_layout, integer_page_layout, integer_bms_channels,
    store_bms_open_head_strided32, zero_record_pad,
)
from b12x.attention._shared.kv_int_quant import is_bms_fmt, zero_bms_page_headers
from b12x.attention._shared.rht128 import RHT_LAYOUT_VERSION

from ._common import AotProgram, Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows
from .gqa_bms_seal import validate_launch_rows_stride, validate_staging_slot_stride
from ._qwen4_attention_kernels import _bf16


class _RhtBmsPost:
    def __init__(self, heads, kv_heads, dim, fmt):
        self.heads, self.kv_heads, self.dim = heads, kv_heads, dim
        self.rec = integer_record_layout(kv_heads, dim, dim, fmt)
        self.page = integer_page_layout(kv_heads, dim, dim, fmt)
        self.channels = integer_bms_channels(self.rec)

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, out: cute.Pointer,
                 cache: cute.Pointer, slots: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, k_signs: cute.Pointer,
                 v_signs: cute.Pointer, live: cute.Pointer, rows: Int32,
                 staging_stride: Int64, launch_stride: Int64, stream: cuda.CUstream):
        if rows > Int32(0):
            self.kernel(q, k, v, out, cache, slots, staging, staging_slots, launch_rows,
                        k_signs, v_signs, live, rows, staging_stride, launch_stride).launch(
                grid=(rows, self.heads + 2*self.kv_heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def load_rotated(self, src: cute.Pointer, offset: Int64, signs: cute.Pointer,
                     lane: Int32, vals: cute.Tensor):
        for j in cutlass.range_constexpr(self.dim // 32):
            vals[j] = Float32(src[offset + Int64(32*j) + Int64(lane)])
        rht_bms_head_strided32(vals, Int64(signs.toint()), lane, self.dim)
        for j in cutlass.range_constexpr(self.dim // 32):
            vals[j] = _bf16(vals[j])

    @cute.jit
    def write_kv(self, src: cute.Pointer, signs: cute.Pointer, row: Int64, head: Int32,
                 lane: Int32, cache: cute.Pointer, slot: Int64, staging: cute.Pointer,
                 stage_slot: Int64, launch_rows: cute.Pointer, staging_stride: Int64,
                 launch_stride: Int64, is_k: cutlass.Constexpr):
        vals = cute.make_rmem_tensor((self.dim//32,), Float32)
        self.load_rotated(src, (row*Int64(self.kv_heads)+Int64(head))*Int64(self.dim),
                          signs, lane, vals)
        page = slot // Int64(64)
        pos = slot % Int64(64)
        pbase = Int64(cache.toint()) + page*Int64(self.page.page_stride_bytes)
        record = pbase + pos*Int64(self.rec.record_bytes)
        store_bms_open_head_strided32(vals, record, head, lane, self.rec, is_k)
        fmt = self.rec.k_fmt if is_k else self.rec.v_fmt
        if cutlass.const_expr(is_bms_fmt(fmt)):
            stage_head = Int64(head)*Int64(self.dim)
            if cutlass.const_expr(not is_k and is_bms_fmt(self.rec.k_fmt)):
                stage_head += Int64(self.kv_heads*self.dim)
            if stage_slot >= Int64(0):
                dst = stage_slot*staging_stride + pos*Int64(self.channels) + stage_head
                for j in cutlass.range_constexpr(self.dim//32):
                    staging[dst+Int64(32*j)+Int64(lane)] = BFloat16(vals[j])
            if launch_stride > Int64(0):
                dst = row*launch_stride + stage_head
                for j in cutlass.range_constexpr(self.dim//32):
                    launch_rows[dst+Int64(32*j)+Int64(lane)] = BFloat16(vals[j])
        if cutlass.const_expr(is_k):
            if head == Int32(0):
                zero_record_pad(record, lane, self.rec)
                if pos == Int64(0):
                    zero_bms_page_headers(pbase, self.page.headers_offset,
                                          self.page.headers_per_page*self.page.header_bytes,
                                          lane, 32)

    @cute.kernel
    def kernel(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, out: cute.Pointer,
               cache: cute.Pointer, slots: cute.Pointer, staging: cute.Pointer,
               staging_slots: cute.Pointer, launch_rows: cute.Pointer,
               k_signs: cute.Pointer, v_signs: cute.Pointer, live: cute.Pointer, rows: Int32,
               staging_stride: Int64, launch_stride: Int64):
        row, item, _ = cute.arch.block_idx()
        if Int32(row) >= load_live_rows(rows, live):
            exit_thread()
        row, item = Int64(row), Int32(item)
        lane = Int32(cute.arch.thread_idx()[0])
        if item < Int32(self.heads):
            vals = cute.make_rmem_tensor((self.dim//32,), Float32)
            offset = (row*Int64(self.heads)+Int64(item))*Int64(self.dim)
            self.load_rotated(q, offset, k_signs, lane, vals)
            for j in cutlass.range_constexpr(self.dim//32):
                out[offset+Int64(32*j)+Int64(lane)] = BFloat16(vals[j])
        else:
            slot = Int64(slots[row])
            if slot >= Int64(0):
                head = item - Int32(self.heads)
                if head < Int32(self.kv_heads):
                    self.write_kv(k, k_signs, row, head, lane, cache, slot, staging,
                                  Int64(staging_slots[row]), launch_rows, staging_stride,
                                  launch_stride, True)
                else:
                    self.write_kv(v, v_signs, row, head-Int32(self.kv_heads), lane,
                                  cache, slot, staging, Int64(staging_slots[row]), launch_rows,
                                  staging_stride, launch_stride, False)


def compile_gqa_rht128_post_aot(*, heads: int, kv_heads: int, dim: int,
                                kv_format: str, max_rows: int) -> AotProgram:
    fmt = rotated_bms_base_format(kv_format, dim, dim)
    if not 1 <= max_rows <= 2**31-1 or heads <= 0 or kv_heads <= 0 or heads % kv_heads or heads+2*kv_heads > 65535:
        raise ValueError("invalid GQA geometry")
    launch = _RhtBmsPost(heads, kv_heads, dim, fmt)
    c = launch.channels
    def validate(vals):
        rows, staging_stride, launch_stride = vals
        if not 0 <= rows <= max_rows:
            raise ValueError("rows outside planned capacity")
        validate_staging_slot_stride(staging_stride)
        validate_launch_rows_stride(launch_stride, min_channels=c)
    return compile_program(
        launch, name="gqa_rht128_post",
        operands=(
            Operand("q", torch.bfloat16, f"[rows,{heads},{dim}]"),
            Operand("k", torch.bfloat16, f"[rows,{kv_heads},{dim}]"),
            Operand("v", torch.bfloat16, f"[rows,{kv_heads},{dim}]"),
            Operand("out", torch.bfloat16, f"[rows,{heads},{dim}]", "out"),
            Operand("cache", torch.uint8, f"[pages,{launch.page.page_stride_bytes}]", "inout"),
            Operand("slots", torch.int64, "[rows]", align=8),
            Operand("staging", torch.bfloat16, f"[staging_slots,64,{c}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand("launch_rows", torch.bfloat16, f"[rows,{c}]", "out"),
            Operand("k_signs", torch.int32, f"[{dim//32}]", align=4),
            Operand("v_signs", torch.int32, f"[{dim//32}]", align=4),
            Operand("live", torch.int32, "[1]", align=4),
        ), scalars=(Scalar("rows"), Scalar("staging_stride","int64"), Scalar("launch_stride","int64")),
        key=(heads,kv_heads,dim,kv_format,max_rows,RHT_LAYOUT_VERSION),
        geometry={"kv_format":kv_format,"base_layout":fmt,"rht_layout_version":RHT_LAYOUT_VERSION,
                  "dim":dim,"max_rows":max_rows,
                  "page_stride_bytes":launch.page.page_stride_bytes,
                  "staging_channels":c,"live_rows":True}, validate_scalars=validate,
    )

class RhtBmsInverseStore:
    """Store original-basis BF16 O from a fully normalized FP32 attention head.

    The D256 selected-position wrapper consumes this directly. D128 is a
    reusable epilogue for a future native family integration, not a claim of
    selected-position D128 support.
    """

    def __init__(self, heads: int, dim: int):
        self.heads, self.dim = heads, dim

    @cute.jit
    def __call__(self, partial: cute.Pointer, out: cute.Pointer, signs: cute.Pointer,
                 live: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            self.kernel(partial, out, signs, rows, live).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, partial: cute.Pointer, out: cute.Pointer,
               signs: cute.Pointer, rows: Int32, live: cute.Pointer):
        row, head, _ = cute.arch.block_idx()
        if Int32(row) >= load_live_rows(rows, live):
            exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        base = (Int64(row)*Int64(self.heads)+Int64(head))*Int64(self.dim)
        vals = cute.make_rmem_tensor((self.dim//32,), Float32)
        for j in cutlass.range_constexpr(self.dim//32):
            vals[j] = partial[base+Int64(lane)+Int64(32*j)]
        rht_bms_head_strided32(vals, Int64(signs.toint()), lane, self.dim, inverse=True)
        for j in cutlass.range_constexpr(self.dim//32):
            out[base+Int64(lane)+Int64(32*j)] = BFloat16(vals[j])


def compile_gqa_rht128_inverse_aot(*, heads: int, dim: int, max_rows: int) -> AotProgram:
    """Private CPU AOT witness for the shared inverse-store geometry."""
    if dim not in (128, 256) or not 1 <= heads <= 65535 or not 1 <= max_rows <= 2**31-1:
        raise ValueError("invalid RHT geometry")
    def validate(vals):
        if not 0 <= vals[0] <= max_rows:
            raise ValueError("rows outside planned capacity")
    return compile_program(
        RhtBmsInverseStore(heads, dim), name="gqa_rht128_inverse",
        operands=(Operand("partial",torch.float32,f"[rows,{heads},{dim}]"),
                  Operand("out",torch.bfloat16,f"[rows,{heads},{dim}]","out"),
                  Operand("signs",torch.int32,f"[{dim//32}]",align=4),
                  Operand("live",torch.int32,"[1]",align=4)),
        scalars=(Scalar("rows"),), key=(heads,dim,max_rows,RHT_LAYOUT_VERSION),
        geometry={"head_dim":dim,"heads":heads,"max_rows":max_rows,"live_rows":True,
                  "rht_layout_version":RHT_LAYOUT_VERSION},validate_scalars=validate)
