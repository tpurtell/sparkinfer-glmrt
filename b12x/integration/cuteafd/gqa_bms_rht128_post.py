"""Private shared GQA RHT+BMS composition from BF16 post-RoPE Q/K and V.

Used to qualify the D128 and D256 warp composition independently of family
projection/RoPE. Not a serving adapter or replacement for a family's fused
producer. The Qwen post kernel fuses the same transformation into its own
post-projection registers; a family with D128 can call these shared helpers
at its producer boundary. No base format aliases are registered.

For ``i4mr`` (BMS K + BMS V), Q, K, and V are rotated using ``k_signs`` and
``v_signs``. For ``i8:i4mr`` (INT8 K + BMS V), rotation is V-only: ``k_signs``
is omitted, Q and INT8 K remain unrotated, and only V is rotated with
``v_signs``. Default ABI is exact-row (``live_rows=False``, no trailing live
pointer); ``live_rows=True`` appends ``live_rows_ptr``.
"""
from __future__ import annotations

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
from b12x.attention._shared.gqa_int_cache import (
    integer_bms_channels,
    integer_page_layout,
    integer_record_layout,
    store_bms_open_head_strided32,
    zero_record_pad,
)
from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION, is_bms_fmt, zero_bms_page_headers
from b12x.attention._shared.rht128 import RHT_LAYOUT_VERSION

from ._common import AotProgram, Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._qwen4_attention_kernels import _bf16
from .gqa_bms_seal import validate_launch_rows_stride, validate_staging_slot_stride


class _RhtBmsPostCore:
    def __init__(self, heads: int, kv_heads: int, dim: int, fmt: str):
        self.heads, self.kv_heads, self.dim = heads, kv_heads, dim
        self.rec = integer_record_layout(kv_heads, dim, dim, fmt)
        self.page = integer_page_layout(kv_heads, dim, dim, fmt)
        self.channels = integer_bms_channels(self.rec)
        self.k_is_bms = is_bms_fmt(self.rec.k_fmt)
        self.v_is_bms = is_bms_fmt(self.rec.v_fmt)

    @cute.jit
    def _launch(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, out: cute.Pointer,
                cache: cute.Pointer, slots: cute.Pointer, staging: cute.Pointer,
                staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                k_signs: cute.Pointer | None, v_signs: cute.Pointer,
                rows: Int32, staging_stride: Int64, launch_stride: Int64,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(k_signs is not None and live_rows_ptr is not None):
                self.kernel(
                    q, k, v, out, cache, slots, staging, staging_slots, launch_rows,
                    v_signs, staging_stride, launch_stride,
                    k_signs=k_signs, rows=rows, live_rows_ptr=live_rows_ptr,
                ).launch(grid=(rows, self.heads + 2 * self.kv_heads, 1), block=(32, 1, 1), stream=stream)
            elif cutlass.const_expr(k_signs is not None):
                self.kernel(
                    q, k, v, out, cache, slots, staging, staging_slots, launch_rows,
                    v_signs, staging_stride, launch_stride,
                    k_signs=k_signs,
                ).launch(grid=(rows, self.heads + 2 * self.kv_heads, 1), block=(32, 1, 1), stream=stream)
            elif cutlass.const_expr(live_rows_ptr is not None):
                self.kernel(
                    q, k, v, out, cache, slots, staging, staging_slots, launch_rows,
                    v_signs, staging_stride, launch_stride,
                    rows=rows, live_rows_ptr=live_rows_ptr,
                ).launch(grid=(rows, self.heads + 2 * self.kv_heads, 1), block=(32, 1, 1), stream=stream)
            else:
                self.kernel(
                    q, k, v, out, cache, slots, staging, staging_slots, launch_rows,
                    v_signs, staging_stride, launch_stride,
                ).launch(grid=(rows, self.heads + 2 * self.kv_heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def load_head(self, src: cute.Pointer, offset: Int64, signs: cute.Pointer | None,
                  lane: Int32, vals: cute.Tensor):
        for j in cutlass.range_constexpr(self.dim // 32):
            vals[j] = Float32(src[offset + Int64(32 * j) + Int64(lane)])
        if cutlass.const_expr(signs is not None):
            rht_bms_head_strided32(vals, Int64(signs.toint()), lane, self.dim)
            for j in cutlass.range_constexpr(self.dim // 32):
                vals[j] = _bf16(vals[j])

    @cute.jit
    def write_kv(self, src: cute.Pointer, signs: cute.Pointer | None, row: Int64, head: Int32,
                 lane: Int32, cache: cute.Pointer, slot: Int64, staging: cute.Pointer,
                 stage_slot: Int64, launch_rows: cute.Pointer, staging_stride: Int64,
                 launch_stride: Int64, is_k: cutlass.Constexpr):
        vals = cute.make_rmem_tensor((self.dim // 32,), Float32)
        self.load_head(
            src,
            (row * Int64(self.kv_heads) + Int64(head)) * Int64(self.dim),
            signs,
            lane,
            vals,
        )
        page = slot // Int64(64)
        pos = slot % Int64(64)
        pbase = Int64(cache.toint()) + page * Int64(self.page.page_stride_bytes)
        record = pbase + pos * Int64(self.rec.record_bytes)
        store_bms_open_head_strided32(vals, record, head, lane, self.rec, is_k)
        fmt = self.rec.k_fmt if is_k else self.rec.v_fmt
        if cutlass.const_expr(is_bms_fmt(fmt)):
            stage_head = Int64(head) * Int64(self.dim)
            if cutlass.const_expr(not is_k and is_bms_fmt(self.rec.k_fmt)):
                stage_head += Int64(self.kv_heads * self.dim)
            if stage_slot >= Int64(0):
                dst = stage_slot * staging_stride + pos * Int64(self.channels) + stage_head
                for j in cutlass.range_constexpr(self.dim // 32):
                    staging[dst + Int64(32 * j) + Int64(lane)] = BFloat16(vals[j])
            if launch_stride > Int64(0):
                dst = row * launch_stride + stage_head
                for j in cutlass.range_constexpr(self.dim // 32):
                    launch_rows[dst + Int64(32 * j) + Int64(lane)] = BFloat16(vals[j])
        if cutlass.const_expr(is_k):
            if head == Int32(0):
                zero_record_pad(record, lane, self.rec)
                if pos == Int64(0):
                    zero_bms_page_headers(
                        pbase,
                        self.page.headers_offset,
                        self.page.headers_per_page * self.page.header_bytes,
                        lane,
                        32,
                    )

    @cute.kernel
    def kernel(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, out: cute.Pointer,
               cache: cute.Pointer, slots: cute.Pointer, staging: cute.Pointer,
               staging_slots: cute.Pointer, launch_rows: cute.Pointer,
               v_signs: cute.Pointer, staging_stride: Int64, launch_stride: Int64,
               k_signs: cute.Pointer | None = None, rows: Int32 | None = None,
               live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(k_signs is not None and not self.k_is_bms):
            raise ValueError("RHT K sign table requires BMS keys (i4mr)")
        if cutlass.const_expr(self.k_is_bms and k_signs is None):
            raise ValueError("RHT i4mr requires k_signs")
        row, item, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row, item = Int64(row), Int32(item)
        lane = Int32(cute.arch.thread_idx()[0])
        if item < Int32(self.heads):
            vals = cute.make_rmem_tensor((self.dim // 32,), Float32)
            offset = (row * Int64(self.heads) + Int64(item)) * Int64(self.dim)
            self.load_head(q, offset, k_signs, lane, vals)
            for j in cutlass.range_constexpr(self.dim // 32):
                out[offset + Int64(32 * j) + Int64(lane)] = BFloat16(vals[j])
        else:
            slot = Int64(slots[row])
            if slot >= Int64(0):
                head = item - Int32(self.heads)
                if head < Int32(self.kv_heads):
                    self.write_kv(
                        k, k_signs, row, head, lane, cache, slot, staging,
                        Int64(staging_slots[row]), launch_rows, staging_stride,
                        launch_stride, True,
                    )
                else:
                    self.write_kv(
                        v, v_signs, row, head - Int32(self.kv_heads), lane,
                        cache, slot, staging, Int64(staging_slots[row]), launch_rows,
                        staging_stride, launch_stride, False,
                    )


class _RhtBmsPostKV:
    def __init__(self, core: _RhtBmsPostCore):
        self.core = core

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, out: cute.Pointer,
                 cache: cute.Pointer, slots: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 k_signs: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, staging_stride: Int64, launch_stride: Int64,
                 stream: cuda.CUstream):
        self.core._launch(
            q, k, v, out, cache, slots, staging, staging_slots, launch_rows,
            k_signs, v_signs, rows, staging_stride, launch_stride, stream,
        )


class _RhtBmsPostKVLive:
    def __init__(self, core: _RhtBmsPostCore):
        self.core = core

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, out: cute.Pointer,
                 cache: cute.Pointer, slots: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 k_signs: cute.Pointer, v_signs: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_stride: Int64, launch_stride: Int64,
                 stream: cuda.CUstream):
        self.core._launch(
            q, k, v, out, cache, slots, staging, staging_slots, launch_rows,
            k_signs, v_signs, rows, staging_stride, launch_stride, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _RhtBmsPostV:
    def __init__(self, core: _RhtBmsPostCore):
        self.core = core

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, out: cute.Pointer,
                 cache: cute.Pointer, slots: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 v_signs: cute.Pointer,
                 rows: Int32, staging_stride: Int64, launch_stride: Int64,
                 stream: cuda.CUstream):
        self.core._launch(
            q, k, v, out, cache, slots, staging, staging_slots, launch_rows,
            None, v_signs, rows, staging_stride, launch_stride, stream,
        )


class _RhtBmsPostVLive:
    def __init__(self, core: _RhtBmsPostCore):
        self.core = core

    @cute.jit
    def __call__(self, q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, out: cute.Pointer,
                 cache: cute.Pointer, slots: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 v_signs: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_stride: Int64, launch_stride: Int64,
                 stream: cuda.CUstream):
        self.core._launch(
            q, k, v, out, cache, slots, staging, staging_slots, launch_rows,
            None, v_signs, rows, staging_stride, launch_stride, stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_gqa_rht128_post_aot(*, heads: int, kv_heads: int, dim: int,
                                kv_format: str, max_rows: int,
                                live_rows: bool = False) -> AotProgram:
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")
    fmt = rotated_bms_base_format(kv_format, dim, dim)
    rotates_k = rotated_bms_rotates_k(kv_format)
    if (
        not 1 <= max_rows <= 2**31 - 1
        or heads <= 0
        or kv_heads <= 0
        or heads % kv_heads
        or heads + 2 * kv_heads > 65535
    ):
        raise ValueError("invalid GQA geometry")
    core = _RhtBmsPostCore(heads, kv_heads, dim, fmt)
    if rotates_k:
        launch = _RhtBmsPostKVLive(core) if live_rows else _RhtBmsPostKV(core)
        sign_operands = (
            Operand("k_signs", torch.int32, f"[{dim // 32}]", align=4),
            Operand("v_signs", torch.int32, f"[{dim // 32}]", align=4),
        )
    else:
        launch = _RhtBmsPostVLive(core) if live_rows else _RhtBmsPostV(core)
        sign_operands = (
            Operand("v_signs", torch.int32, f"[{dim // 32}]", align=4),
        )
    c = core.channels

    def validate(vals):
        rows, staging_stride, launch_stride = vals
        if not 0 <= rows <= max_rows:
            raise ValueError("rows outside planned capacity")
        validate_staging_slot_stride(staging_stride)
        validate_launch_rows_stride(launch_stride, min_channels=c)

    operands = with_live_rows(
        (
            Operand("q", torch.bfloat16, f"[rows,{heads},{dim}]"),
            Operand("k", torch.bfloat16, f"[rows,{kv_heads},{dim}]"),
            Operand("v", torch.bfloat16, f"[rows,{kv_heads},{dim}]"),
            Operand("out", torch.bfloat16, f"[rows,{heads},{dim}]", "out"),
            Operand("cache", torch.uint8, f"[pages,{core.page.page_stride_bytes}]", "inout"),
            Operand("slots", torch.int64, "[rows]", align=8),
            Operand("staging", torch.bfloat16, f"[staging_slots,64,{c}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand("launch_rows", torch.bfloat16, f"[rows,{c}]", "out"),
            *sign_operands,
        ),
        live_rows,
    )
    return compile_program(
        launch,
        name="gqa_rht128_post",
        operands=operands,
        scalars=(Scalar("rows"), Scalar("staging_stride", "int64"), Scalar("launch_stride", "int64")),
        key=(heads, kv_heads, dim, kv_format, max_rows, RHT_LAYOUT_VERSION)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "kv_format": kv_format,
            "base_layout": fmt,
            "rht_layout_version": RHT_LAYOUT_VERSION,
            "bms_version": KV_BMS_PAGE_VERSION,
            "dim": dim,
            "max_rows": max_rows,
            "page_rows": 64,
            "record_bytes": core.rec.record_bytes,
            "header_bytes": core.page.header_bytes,
            "page_stride_bytes": core.page.page_stride_bytes,
            "staging_channels": c,
            "staging_row_bytes": c * 2,
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=validate,
    )


class RhtBmsInverseStore:
    """Store original-basis BF16 O from a fully normalized FP32 attention head.

    Reusable epilogue for D128/D256 inverse-store qualification.
    """

    def __init__(self, heads: int, dim: int):
        self.heads, self.dim = heads, dim

    @cute.jit
    def _launch(self, partial: cute.Pointer, out: cute.Pointer, v_signs: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(partial, out, v_signs).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream
                )
            else:
                self.kernel(partial, out, v_signs, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream
                )

    @cute.jit
    def __call__(self, partial: cute.Pointer, out: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(partial, out, v_signs, rows, stream)

    @cute.kernel
    def kernel(self, partial: cute.Pointer, out: cute.Pointer, v_signs: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        base = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(self.dim)
        vals = cute.make_rmem_tensor((self.dim // 32,), Float32)
        for j in cutlass.range_constexpr(self.dim // 32):
            vals[j] = partial[base + Int64(lane) + Int64(32 * j)]
        rht_bms_head_strided32(vals, Int64(v_signs.toint()), lane, self.dim, inverse=True)
        for j in cutlass.range_constexpr(self.dim // 32):
            out[base + Int64(lane) + Int64(32 * j)] = BFloat16(vals[j])


class _RhtBmsInverseStoreLive:
    def __init__(self, inner: RhtBmsInverseStore):
        self.inner = inner

    @cute.jit
    def __call__(self, partial: cute.Pointer, out: cute.Pointer, v_signs: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(partial, out, v_signs, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_gqa_rht128_inverse_aot(*, heads: int, dim: int, max_rows: int,
                                   live_rows: bool = False) -> AotProgram:
    """Private CPU AOT witness for the shared inverse-store geometry."""
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")
    if dim not in (128, 256) or not 1 <= heads <= 65535 or not 1 <= max_rows <= 2**31 - 1:
        raise ValueError("invalid RHT geometry")

    def validate(vals):
        if not 0 <= vals[0] <= max_rows:
            raise ValueError("rows outside planned capacity")

    inner = RhtBmsInverseStore(heads, dim)
    launch = _RhtBmsInverseStoreLive(inner) if live_rows else inner
    return compile_program(
        launch,
        name="gqa_rht128_inverse",
        operands=with_live_rows(
            (
                Operand("partial", torch.float32, f"[rows,{heads},{dim}]"),
                Operand("out", torch.bfloat16, f"[rows,{heads},{dim}]", "out"),
                Operand("v_signs", torch.int32, f"[{dim // 32}]", align=4),
            ),
            live_rows,
        ),
        scalars=(Scalar("rows"),),
        key=(heads, dim, max_rows, RHT_LAYOUT_VERSION) + (("live_rows",) if live_rows else ()),
        geometry={
            "head_dim": dim,
            "heads": heads,
            "max_rows": max_rows,
            "rht_layout_version": RHT_LAYOUT_VERSION,
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=validate,
    )
