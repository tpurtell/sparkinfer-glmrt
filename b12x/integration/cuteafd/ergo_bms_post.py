"""Private TP1 Ergo NoPE post. The serving selector continues to reject BMS."""
from functools import partial

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x.attention._shared.gqa_int_cache import store_bms_open_head_strided32, zero_record_pad
from b12x.attention._shared.kv_int_quant import KV_INT_LAYOUT_VERSION, zero_bms_page_headers
from ._common import Operand, Scalar, compile_program
from ._mimo_kernels import MimoQkvRope
from .ergo_attention import _rms_element, _rms_inv
from .ergo_bms_seal import _FORMATS
from .gqa_bms_seal import _bms_geometry_dict, validate_launch_rows_stride, validate_staging_slot_stride
from .pointwise import _view


class _ErgoFullBmsPost(MimoQkvRope):
    def __init__(self, fmt):
        if fmt not in _FORMATS:
            raise ValueError("Ergo full BMS post requires i4m or i8:i4m")
        super().__init__(heads=64, kv_heads=8, head=128, v_head=128, v_scale=1.0, kv_int=fmt)

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer, slots: cute.Pointer,
                 query: cute.Pointer, cache: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        # Keep the existing post ABI. Full layers never dereference rotary tables.
        if rows > Int32(0):
            self.write(qkv, q_weight, k_weight, slots, query, cache, staging, staging_slots,
                       launch_rows, staging_slot_stride, launch_rows_stride).launch(
                grid=(rows, self.heads + self.kv_heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def _mirror(self, dst: cute.Pointer, row_base: Int64, kv_head: Int32, lane: Int32,
                k: cute.Tensor, v: cute.Tensor):
        start = row_base + Int64(kv_head) * Int64(128) + Int64(lane)
        for slab in cutlass.range_constexpr(4):
            at = start + Int64(32 * slab)
            if cutlass.const_expr(self.k_is_bms):
                _view(dst)[at] = BFloat16(k[slab])
            _view(dst)[at + Int64(self.k_stage_bytes // 2)] = BFloat16(v[slab])

    @cute.kernel
    def write(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
              slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer, staging: cute.Pointer,
              staging_slots: cute.Pointer, launch_rows: cute.Pointer, staging_slot_stride: Int64,
              launch_rows_stride: Int64):
        row, head, _ = cute.arch.block_idx()
        lane = Int32(cute.arch.thread_idx()[0])
        base = Int64(row) * Int64(self.width) + Int64(head) * Int64(128)
        src = _view(qkv)
        values = cute.make_rmem_tensor((4,), Float32)
        weight = _view(q_weight)
        if head >= Int32(self.heads):
            weight = _view(k_weight)
        inv = _rms_inv(src, base, lane)
        for slab in cutlass.range_constexpr(4):
            dim = lane + Int32(32 * slab)
            values[slab] = _rms_element(src, base, weight, dim, inv)
        if head < Int32(self.heads):
            dst = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(128)
            for slab in cutlass.range_constexpr(4):
                _view(query)[dst + Int64(lane) + Int64(32 * slab)] = BFloat16(values[slab])
        else:
            slot = Int64(_view(slots)[row])
            if slot >= Int64(0):
                kv_head = head - Int32(self.heads)
                v = cute.make_rmem_tensor((4,), Float32)
                for slab in cutlass.range_constexpr(4):
                    v[slab] = Float32(src[base + Int64(self.kv_heads * 128 + 32 * slab) + Int64(lane)])
                page = slot // Int64(self.page_rows)
                offset = slot - page * Int64(self.page_rows)
                page_base = Int64(cache.toint()) + page * Int64(self.page_stride_bytes)
                record = page_base + offset * Int64(self.record_bytes)
                store_bms_open_head_strided32(values, record, kv_head, lane, self.int_layout, True)
                store_bms_open_head_strided32(v, record, kv_head, lane, self.int_layout, False)
                if kv_head == Int32(0):
                    zero_record_pad(record, lane, self.int_layout)
                    if offset == Int64(0):
                        zero_bms_page_headers(page_base, self.page_layout.headers_offset,
                                              self.page_layout.headers_per_page * self.page_layout.header_bytes,
                                              lane, 32)
                # Physical cache slots and request staging slots are independent.
                # Interior prefill pages have only a packed launch-row destination.
                stage = Int64(_view(staging_slots)[row])
                if stage >= Int64(0):
                    at = stage * staging_slot_stride + offset * Int64(self.bms_channels)
                    self._mirror(staging, at, kv_head, lane, values, v)
                if launch_rows_stride > Int64(0):
                    self._mirror(launch_rows, Int64(row) * launch_rows_stride, kv_head, lane, values, v)


def _validate(channels, scalars):
    rows, slot_stride, launch_stride = scalars
    validate_staging_slot_stride(slot_stride, min_stride=64 * channels)
    validate_launch_rows_stride(launch_stride, min_channels=channels)
    if slot_stride != 16 * 64 * channels:
        raise ValueError("Ergo P1 requires a staging slot spanning 16 full layers")
    if type(rows) is not int or not 1 <= rows <= (2**31 - 1 if launch_stride else 64):
        raise ValueError("invalid Ergo P1 post row count")


def compile_ergo_bms_post_aot(*, kv_cache: str):
    post = _ErgoFullBmsPost(kv_cache)
    channels = post.bms_channels
    layout = post.int_layout
    geometry = _bms_geometry_dict(layout, post.page_layout, channels, kv_cache, "post")
    geometry.update(kind="full", heads=64, head_dim=128, window=0, kv_group=64,
                    kv_layout_version=KV_INT_LAYOUT_VERSION, k_format=layout.k_fmt,
                    v_format=layout.v_fmt, rms_norm_eps=1e-12)
    return compile_program(
        post, name="ergo_attention_qkv_post_h64_full_" + kv_cache.replace(":", "_"),
        operands=(
            Operand("qkv", torch.bfloat16, f"[rows,{post.width}]"),
            Operand("q_weight", torch.float32, "[128]"), Operand("k_weight", torch.float32, "[128]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("cos", torch.float32, "[positions,64] (ignored on full)"),
            Operand("sin", torch.float32, "[positions,64] (ignored on full)"),
            Operand("slots", torch.int64, "[rows]", align=8),
            Operand("query", torch.bfloat16, "[rows,64,128]", "out"),
            Operand("cache", torch.uint8, f"[pages,{post.page_stride_bytes}]", "inout"),
            Operand("staging", torch.bfloat16, f"[staging_slots,64,{channels}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand("launch_rows", torch.bfloat16, f"[rows,{channels}]", "out")),
        scalars=(Scalar("rows"), Scalar("staging_slot_stride", "int64"), Scalar("launch_rows_stride", "int64")),
        key=(64, "full", kv_cache, "bms_post_v1"), geometry=geometry,
        validate_scalars=partial(_validate, channels))
