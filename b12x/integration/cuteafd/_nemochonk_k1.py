"""Private NemoChonk NoPE K1 writer and isolated reader for byte-level tests.

The gather program is a probe only. Sparse attention must decode selected
records in registers without materializing a BF16 cache.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from b12x._lib.intrinsics import st_global_v4_u32
from b12x.attention._shared.gqa_int_cache import (
    GQA_BMS_FORMATS, GQA_INT_FORMATS, integer_record_layout, load_int_head8, store_int_head_strided32, zero_record_pad,
)
from b12x.attention._shared.kv_int_quant import gqa_bms_page_layout, slot_to_bms_header_ptr
from .gqa_bms_seal import (
    compile_gqa_bms_open_pack_aot, compile_gqa_bms_seal_aot, compile_gqa_bms_seal_from_launch_rows_aot,
)
from ._common import AotProgram, Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .nemochonk_attn import _check_slot_dtype, _MQA_HEAD_DIM


class _K1Rows:
    def __init__(self, layout, gather: bool):
        self.layout = layout
        self.page = gqa_bms_page_layout(layout)
        self.gather = gather

    @cute.jit
    def __call__(self, key: cute.Pointer, value: cute.Pointer, kv_cache: cute.Pointer,
                 slot_mapping: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            self.kernel(key, value, kv_cache, slot_mapping, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(32, 1, 1), stream=stream,
            )

    @cute.kernel
    def kernel(self, key: cute.Pointer, value: cute.Pointer, kv_cache: cute.Pointer,
               slot_mapping: cute.Pointer, rows: Int32, live_rows_ptr: cute.Pointer | None):
        row = Int32(cute.arch.block_idx()[0])
        lane = Int32(cute.arch.thread_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= load_live_rows(rows, live_rows_ptr):
                exit_thread()

        # Physical slots exclude headers.
        slot = Int64(slot_mapping[row])
        record = Int64(kv_cache.toint()) + slot * Int64(self.layout.record_bytes)
        header = None
        if cutlass.const_expr(self.page.header_bytes > 0):
            pid = slot // Int64(64)
            record = (Int64(kv_cache.toint()) + pid * Int64(self.page.page_stride_bytes)
                      + (slot % Int64(64)) * Int64(self.layout.record_bytes))
            header = slot_to_bms_header_ptr(
                Int64(kv_cache.toint()), slot, Int64(64), Int64(self.page.page_stride_bytes),
                Int64(self.page.headers_offset), Int64(self.page.header_bytes),
            )
        base = Int64(row) * Int64(_MQA_HEAD_DIM)
        if cutlass.const_expr(self.gather):
            addr = cutlass.select_(slot >= Int64(0), record, Int64(-1))
            dim = lane * Int32(8)
            for plane in cutlass.range_constexpr(2):
                a, b, c, d = load_int_head8(addr, Int32(0), dim, self.layout, plane == 0, header)
                out = key if plane == 0 else value
                dst = Int64(out.toint()) + (base + Int64(dim)) * Int64(2)
                st_global_v4_u32(dst, a, b, c, d)
        else:
            if slot >= Int64(0):
                vals = cute.make_rmem_tensor(cute.make_layout((_MQA_HEAD_DIM // 32,)), Float32)
                for plane in cutlass.range_constexpr(2):
                    src = key if plane == 0 else value
                    for j in cutlass.range_constexpr(_MQA_HEAD_DIM // 32):
                        vals[j] = Float32(src[base + Int64(lane) + Int64(32 * j)])
                    store_int_head_strided32(vals, record, Int32(0), lane, self.layout, plane == 0)
                zero_record_pad(record, lane, self.layout)


class _Live:
    def __init__(self, inner: _K1Rows):
        self.inner = inner

    @cute.jit
    def __call__(self, key: cute.Pointer, value: cute.Pointer, kv_cache: cute.Pointer,
                 slot_mapping: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner(key, value, kv_cache, slot_mapping, rows, stream, live_rows_ptr)


def _compile_rows(fmt: str, *, gather: bool, live_rows: bool,
                  slot_dtype: torch.dtype = torch.int32) -> AotProgram:
    if fmt not in GQA_INT_FORMATS and not (gather and fmt in GQA_BMS_FORMATS):
        raise ValueError(f"expected a plain K1 format, got {fmt!r}")
    layout = integer_record_layout(1, _MQA_HEAD_DIM, _MQA_HEAD_DIM, fmt)
    inner = _K1Rows(layout, gather)
    stride = inner.page.page_stride_bytes
    direction = "out" if gather else "in"
    operands = with_live_rows((
        Operand("key", torch.bfloat16, "[rows,256]", direction, align=16),
        Operand("value", torch.bfloat16, "[rows,256]", direction, align=16),
        Operand("kv_cache", torch.uint8, f"[pool_pages,{stride}]",
                "in" if gather else "inout", align=16),
        Operand("slot_mapping", slot_dtype, "[rows]", align=_check_slot_dtype(slot_dtype)),
    ), live_rows)
    return compile_program(
        _Live(inner) if live_rows else inner,
        name="nemochonk_k1_probe" if gather else "nemochonk_k1_write",
        operands=operands, scalars=(Scalar("rows"),),
        key=(layout, live_rows, str(slot_dtype)),
        geometry=dict(kv_format=fmt, page_size=64, row_bytes=layout.record_bytes,
                      page_bytes=stride, live_rows=live_rows),
    )


def _compile_bms_writers(fmt: str) -> tuple[AotProgram, AotProgram, AotProgram]:
    """Open, seal committed staging, or seal whole prefill pages from BmsLaunchRows.

    The caller owns page boundaries and acceptance. Split before reusing a
    staging slot. Pass negative staging slots for full direct-seal pages.
    """
    geometry = dict(kv_heads=1, head_dim=_MQA_HEAD_DIM, kv_format=fmt)
    return (
        compile_gqa_bms_open_pack_aot(**geometry),
        compile_gqa_bms_seal_aot(**geometry),
        compile_gqa_bms_seal_from_launch_rows_aot(**geometry),
    )
