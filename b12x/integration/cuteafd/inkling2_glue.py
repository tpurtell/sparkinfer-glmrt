"""Inkling geometry-driven FP32 residual RMSNorm and BF16 K|V record packing.

No change to MiniMax's norm: its vectorized eight-elements/thread geometry
requires H multiple2048, whereas H4608 requires tail masks or a different
CTA shape. Reusing it would alter existing compile identity/resource layouts.
Here the norm covers weighted hidden4608 and unweighted V heads128, with
F32/BF16 output selected at compile time and no zero-centered weight.
KV packing scatters rows into one flat BF16 K|V cache, with I64 slot offsets;
negative slots are skipped. The same program fills local step records or
global paged pools without a host hop. Rows and slots are runtime quantities.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
import torch

from b12x._lib.intrinsics import cvt_f32x4_to_e4m3x4, div_rn_f32
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS,
    GQA_BMS_FORMATS,
    GQA_INT_FORMATS,
    integer_bms_channels,
    integer_page_layout,
    integer_record_layout,
    store_bms_open_head_strided32,
    store_int_head_strided32,
    zero_record_pad,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    is_bms_fmt,
    zero_bms_page_headers,
)
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _block_sum, _reduction_storage, _rsqrt, _fp8_scale, _warp_max
from ._live_rows import (exit_thread, issue_live_rows, load_live_rows, load_row_held, resolve_live_rows,
                         with_live_rows)
from .gqa_bms_seal import validate_launch_rows_stride, validate_staging_slot_stride
from .inkling2_attention import (
    compile_inkling2_bms_seal_aot,
    compile_inkling2_bms_seal_from_launch_rows_aot,
)


class _Norm:
    threads = 128

    def __init__(self, width, heads, weighted, eps):
        self.width, self.heads, self.weighted, self.eps = width, heads, weighted, float(eps)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, weight, out).launch(grid=(rows, self.heads, 1),
                block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(x, weight, out, rows, live_rows_ptr).launch(grid=(rows, self.heads, 1),
                block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        tid = Int64(cute.arch.thread_idx()[0])
        base = (Int64(row)*Int64(self.heads)+Int64(head))*Int64(self.width)
        storage = utils.SmemAllocator().allocate(_reduction_storage(1, self.threads//32))
        sums = storage.sums.get_tensor(cute.make_layout((1, self.threads//32)))
        values = cute.make_rmem_tensor((self.width//self.threads,), Float32)
        square = Float32(0)
        for j in cutlass.range_constexpr(self.width//self.threads):
            value = Float32(x[base+tid+Int64(j*self.threads)])
            values[j] = value
            square = square+value*value
        if cutlass.const_expr(live_rows_ptr is not None and self.weighted):
            scales = cute.make_rmem_tensor((self.width//self.threads,), Float32)
            for j in cutlass.range_constexpr(self.width//self.threads):
                scales[j] = Float32(weight[Int64(head)*Int64(self.width)+tid+Int64(j*self.threads)])
        total = _block_sum(square, sums, Int32(0), self.threads//32)
        if cutlass.const_expr(live_rows_ptr is not None):
            # Resolved after the reduction's barrier, which holds the row and weight loads
            # ahead of it: the header load overlaps them. Padded rows store nothing.
            if Int64(row) >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        inv = _rsqrt(div_rn_f32(total, Float32(self.width))+Float32(self.eps))
        for j in cutlass.range_constexpr(self.width//self.threads):
            col = tid+Int64(j*self.threads)
            result = values[j]*inv
            if cutlass.const_expr(self.weighted):
                if cutlass.const_expr(live_rows_ptr is None):
                    result = result*Float32(weight[Int64(head)*Int64(self.width)+col])
                else:
                    result = result*scales[j]
            out[base+col] = result


class _NormLive:
    def __init__(self, inner: _Norm):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _Pack:
    threads = 256

    def __init__(self, width):
        self.width = width

    @cute.jit
    def _launch(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                cache: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(k, v, slots, cache).launch(grid=(rows, (self.width+self.threads-1)//self.threads, 1),
                block=(self.threads, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(k, v, slots, cache, rows, live_rows_ptr).launch(
                    grid=(rows, (self.width+self.threads-1)//self.threads, 1),
                    block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                 cache: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(k, v, slots, cache, rows, stream)

    @cute.kernel
    def kernel(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer, cache: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is None):
            slot = Int64(slots[row])
        else:
            raw_live = issue_live_rows(rows, live_rows_ptr)
            slot = load_row_held(slots, row)  # loads with the header, ahead of the exit
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        col = Int64(cute.arch.block_idx()[1])*Int64(self.threads)+Int64(cute.arch.thread_idx()[0])
        if slot >= Int64(0) and col < Int64(self.width):
            cache[slot*Int64(2*self.width)+col] = Float32(k[row*Int64(self.width)+col])
            cache[slot*Int64(2*self.width)+Int64(self.width)+col] = Float32(v[row*Int64(self.width)+col])


class _PackInt:
    """One warp per head; quantize the same BF16-rounded inputs as native pack."""

    def __init__(self, heads, dim, kv_format):
        if kv_format not in GQA_INT_FORMATS:
            raise ValueError(
                f"Inkling2 _PackInt does not support KV format {kv_format!r}; supported: {GQA_INT_FORMATS}"
            )
        self.heads, self.dim = heads, dim
        self.layout = integer_record_layout(heads, dim, dim, kv_format)
        self.record_bytes = self.layout.record_bytes

    @cute.jit
    def _launch(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                cache: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(k, v, slots, cache).launch(grid=(rows, self.heads, 1),
                                                  block=(32, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(k, v, slots, cache, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                 cache: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(k, v, slots, cache, rows, stream)

    @cute.kernel
    def kernel(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer, cache: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is None):
            slot = Int64(slots[Int64(row)])
        else:
            raw_live = issue_live_rows(rows, live_rows_ptr)
            slot = load_row_held(slots, Int64(row))  # loads with the header, ahead of the exit
            if Int64(row) >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        if slot >= Int64(0):
            record = Int64(cache.toint()) + slot * Int64(self.record_bytes)
            base = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(self.dim)
            vals = cute.make_rmem_tensor((self.dim // 32,), Float32)
            for plane in cutlass.range_constexpr(2):
                source = k if plane == 0 else v
                for j in cutlass.range_constexpr(self.dim // 32):
                    vals[j] = Float32(BFloat16(source[base + Int64(lane) + Int64(32*j)]))
                store_int_head_strided32(vals, record, Int32(head), lane, self.layout, plane == 0)
            if head == Int32(0):
                zero_record_pad(record, lane, self.layout)


class _PackIntBms:
    """Open-page BMS (``sealkv_i4``, ``i4m`` / ``i8:i4m``) KV writer for Inkling 2 global 64-row pages.

    Stages post-convolution, post-clip ``k`` and post-convolution, post-V-normalization ``v`` rounded
    to BF16 (matching the exact values quantized into the K1 open record — never raw F32) into:

    * ``staging: bf16[staging_slots, 64, C]`` when ``staging_slots[row] >= 0`` (zero deref when ``< 0``);
    * ``launch_rows: bf16[rows, C]`` when ``launch_rows_stride > 0`` (zero deref on decode when ``== 0``).

    Writes K1-identical open-page records at ``Int64`` ``(slot // 64) * page_stride_bytes + (slot % 64) *
    record_bytes`` and zeros all 4 ``sealkv_i4`` page headers on ``slot % 64 == 0``.

    Precondition (Review #1152 I1 page-crossing staging invariant): within a single launch, all rows
    sharing a non-negative ``staging_slots[row] == s`` must map to the same 64-token physical page
    (``slots[row] // 64``). Callers must split any page-crossing chunk at the 64-token boundary and
    seal page ``N`` before writing rows of page ``N + 1`` into staging slot ``s``, passing
    ``staging_slots[row] = -1`` for complete interior prefill pages sealed from ``launch_rows``.
    """

    def __init__(self, heads: int, dim: int, kv_format: str, page_rows: int = KV_BMS_SEAL_ROWS):
        if kv_format in ("i4mr", "i8:i4mr"):
            raise ValueError(
                f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported in Inkling2 _PackIntBms"
            )
        if kv_format not in GQA_BMS_FORMATS:
            raise ValueError(
                f"Inkling2 _PackIntBms requires one of {GQA_BMS_FORMATS}, got {kv_format!r}"
            )
        if int(page_rows) != KV_BMS_SEAL_ROWS:
            raise ValueError(
                f"Inkling2 BMS kv_format {kv_format!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
                f"got {page_rows}"
            )
        if (heads, dim) not in ((8, 128), (4, 128)):
            raise ValueError(
                f"Inkling2 _PackIntBms requires (heads, dim) in ((8, 128), (4, 128)), got ({heads}, {dim})"
            )
        self.heads, self.dim, self.page_rows = int(heads), int(dim), int(page_rows)
        self.threads = self.heads * 32
        self.layout = integer_record_layout(self.heads, self.dim, self.dim, kv_format)
        self.page_layout = integer_page_layout(
            self.heads, self.dim, self.dim, kv_format, page_rows=self.page_rows
        )
        self.record_bytes = self.layout.record_bytes
        self.page_stride_bytes = self.page_layout.page_stride_bytes
        self.k_is_bms = is_bms_fmt(self.layout.k_fmt)
        self.v_is_bms = is_bms_fmt(self.layout.v_fmt)
        self.bms_channels = integer_bms_channels(self.layout)
        self.k_stage_bytes = (self.heads * self.dim * 2) if self.k_is_bms else 0
        self.v_stage_bytes = (self.heads * self.dim * 2) if self.v_is_bms else 0
        self.stage_row_bytes = self.k_stage_bytes + self.v_stage_bytes

    @cute.jit
    def _launch(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        slots: cute.Pointer,
        cache: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    k, v, slots, cache, staging, staging_slots, launch_rows,
                    staging_slot_stride, launch_rows_stride,
                ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
            else:
                self.kernel(
                    k, v, slots, cache, staging, staging_slots, launch_rows,
                    staging_slot_stride, launch_rows_stride, rows, live_rows_ptr,
                ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        slots: cute.Pointer,
        cache: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        stream: cuda.CUstream,
    ):
        self._launch(
            k, v, slots, cache, staging, staging_slots, launch_rows,
            rows, staging_slot_stride, launch_rows_stride, stream,
        )

    @cute.kernel
    def kernel(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        slots: cute.Pointer,
        cache: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int32(cute.arch.thread_idx()[0])
        head = tidx >> Int32(5)
        lane = tidx & Int32(31)
        slot = Int64(slots[row])
        if slot >= Int64(0):
            page_id = slot // Int64(KV_BMS_SEAL_ROWS)
            in_page = slot - page_id * Int64(KV_BMS_SEAL_ROWS)
            page_base = Int64(cache.toint()) + page_id * Int64(self.page_stride_bytes)
            rec = page_base + in_page * Int64(self.record_bytes)
            stage_slot = Int64(staging_slots[row])
            stage_valid = stage_slot >= Int64(0)
            stage_row = (
                Int64(staging.toint())
                + stage_slot * (staging_slot_stride * Int64(2))
                + in_page * Int64(self.stage_row_bytes)
            )
            launch_valid = launch_rows_stride > Int64(0)
            launch_row = Int64(launch_rows.toint()) + row * (launch_rows_stride * Int64(2))
            base = (row * Int64(self.heads) + Int64(head)) * Int64(self.dim)
            vals = cute.make_rmem_tensor((self.dim // 32,), Float32)

            for j in cutlass.range_constexpr(self.dim // 32):
                vals[j] = Float32(BFloat16(k[base + Int64(lane) + Int64(32 * j)]))
            store_bms_open_head_strided32(vals, rec, head, lane, self.layout, True)
            if cutlass.const_expr(self.k_is_bms):
                if stage_valid:
                    dst_s = cute.make_tensor(
                        cute.make_ptr(
                            BFloat16,
                            stage_row + Int64(head) * Int64(self.dim * 2),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((self.dim,)),
                    )
                    for j in cutlass.range_constexpr(self.dim // 32):
                        dst_s[Int32(32 * j) + lane] = vals[j].to(BFloat16)
                if launch_valid:
                    dst_l = cute.make_tensor(
                        cute.make_ptr(
                            BFloat16,
                            launch_row + Int64(head) * Int64(self.dim * 2),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((self.dim,)),
                    )
                    for j in cutlass.range_constexpr(self.dim // 32):
                        dst_l[Int32(32 * j) + lane] = vals[j].to(BFloat16)

            for j in cutlass.range_constexpr(self.dim // 32):
                vals[j] = Float32(BFloat16(v[base + Int64(lane) + Int64(32 * j)]))
            store_bms_open_head_strided32(vals, rec, head, lane, self.layout, False)
            if cutlass.const_expr(self.v_is_bms):
                if stage_valid:
                    dst_s = cute.make_tensor(
                        cute.make_ptr(
                            BFloat16,
                            stage_row + Int64(self.k_stage_bytes) + Int64(head) * Int64(self.dim * 2),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((self.dim,)),
                    )
                    for j in cutlass.range_constexpr(self.dim // 32):
                        dst_s[Int32(32 * j) + lane] = vals[j].to(BFloat16)
                if launch_valid:
                    dst_l = cute.make_tensor(
                        cute.make_ptr(
                            BFloat16,
                            launch_row + Int64(self.k_stage_bytes) + Int64(head) * Int64(self.dim * 2),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((self.dim,)),
                    )
                    for j in cutlass.range_constexpr(self.dim // 32):
                        dst_l[Int32(32 * j) + lane] = vals[j].to(BFloat16)

            zero_record_pad(rec, tidx, self.layout)
            if in_page == Int64(0):
                zero_bms_page_headers(
                    page_base,
                    self.page_layout.headers_offset,
                    self.page_layout.headers_per_page * self.page_layout.header_bytes,
                    tidx,
                    self.threads,
                )


class _PackLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        slots: cute.Pointer,
        cache: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(k, v, slots, cache, rows, stream, live_rows_ptr=live_rows_ptr)


class _PackIntBmsLive:
    def __init__(self, inner: _PackIntBms):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        slots: cute.Pointer,
        cache: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            k, v, slots, cache, staging, staging_slots, launch_rows,
            rows, staging_slot_stride, launch_rows_stride, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _PackFp8:
    """One warp per token/head/plane, with rank-local values and scales."""
    def __init__(self, heads):
        self.heads = heads
        self.scale_offset = 2 * heads * 128
        self.record_bytes = self.scale_offset + 2 * heads * 4

    @cute.jit
    def _launch(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                cache: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(k, v, slots, cache).launch(grid=(rows, self.heads, 2), block=(32, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(k, v, slots, cache, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 2), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                 cache: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(k, v, slots, cache, rows, stream)

    @cute.kernel
    def kernel(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer, cache: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, plane = cute.arch.block_idx()
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        lane = Int64(cute.arch.thread_idx()[0])
        source = k
        if plane == Int32(1):
            source = v
        values = cute.make_rmem_tensor((4,), Float32)
        maximum = Float32(0.0)
        for j in cutlass.range_constexpr(4):
            values[j] = Float32(source[(Int64(row)*Int64(self.heads)+Int64(head))*Int64(128)+lane*Int64(4)+Int64(j)])
            maximum = cutlass.max(maximum, cute.math.abs(values[j]))
        scale = _fp8_scale(_warp_max(maximum))
        inverse = div_rn_f32(Float32(1.0), scale)
        packed = cvt_f32x4_to_e4m3x4(values[0]*inverse, values[1]*inverse,
                                    values[2]*inverse, values[3]*inverse)
        if cutlass.const_expr(live_rows_ptr is None):
            slot = Int64(slots[Int64(row)])
        else:
            # After the scale's shuffles, so the header load overlaps the value loads.
            slot = load_row_held(slots, Int64(row))
            if Int64(row) >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        if slot >= Int64(0):
            base = Int64(cache.toint())+slot*Int64(self.record_bytes)
            destination = cute.make_ptr(Uint32, base+(Int64(plane)*Int64(self.heads)+Int64(head))*Int64(128)
                                        +lane*Int64(4), cute.AddressSpace.gmem, assumed_align=4)
            destination[0] = packed
            if lane == Int64(0):
                scales = cute.make_ptr(Float32, base+Int64(self.scale_offset), cute.AddressSpace.gmem, assumed_align=4)
                scales[Int64(plane)*Int64(self.heads)+Int64(head)] = scale


class _PaddedTranspose:
    threads = 256

    def __init__(self, rows, cols, padded_cols, element_bytes):
        self.rows, self.cols, self.padded_cols = rows, cols, padded_cols
        self.element_bytes = element_bytes

    @cute.jit
    def __call__(self, source: cute.Pointer, output: cute.Pointer, stream: cuda.CUstream):
        source = cute.recast_ptr(source, dtype=Uint8)
        output = cute.recast_ptr(output, dtype=Uint8)
        total = self.cols*self.padded_cols*self.element_bytes
        self.kernel(source, output).launch(grid=((total+self.threads-1)//self.threads, 1, 1),
            block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, source: cute.Pointer, output: cute.Pointer):
        index = Int64(cute.arch.block_idx()[0])*Int64(self.threads)+Int64(cute.arch.thread_idx()[0])
        if index < Int64(self.cols*self.padded_cols*self.element_bytes):
            byte = index%Int64(self.element_bytes)
            element = index//Int64(self.element_bytes)
            row, col = element//Int64(self.padded_cols), element%Int64(self.padded_cols)
            value = Uint8(0)
            if col < Int64(self.rows):
                value = Uint8(source[(col*Int64(self.cols)+row)*Int64(self.element_bytes)+byte])
            output[index] = value


def compile_padded_transpose_aot(*, dtype=torch.bfloat16, rows=16, cols=1024, padded_cols=64):
    """Bit-exact static tensor transpose+zero-pad in one device pass.

    Input [rows,cols] becomes output [cols,padded_cols]. No floating-point
    conversion occurs: signed zeros, NaN payloads and every storage bit survive.
    Geometry is immutable weight metadata, never a live request quantity.
    """
    if (dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.int8, torch.uint8,
                      torch.int32, torch.int64) or type(rows) is not int or type(cols) is not int
            or type(padded_cols) is not int or min(rows, cols, padded_cols) <= 0 or rows > padded_cols):
        raise ValueError("invalid padded transpose dtype/geometry")
    element_bytes = torch.empty((), dtype=dtype).element_size()
    if cols*padded_cols*element_bytes > 2**63-1:
        raise ValueError("padded transpose extent exceeds signed 64-bit indexing")
    return compile_program(_PaddedTranspose(rows, cols, padded_cols, element_bytes), name="padded_transpose",
        operands=(Operand("source", dtype, f"[{rows},{cols}]"),
                  Operand("output", dtype, f"[{cols},{padded_cols}]", "out")),
        scalars=(), key=(dtype, rows, cols, padded_cols),
        geometry=dict(rows=rows, cols=cols, padded_cols=padded_cols, element_bytes=element_bytes,
                      dtype=str(dtype)), doc=__doc__)


def compile_inkling2_norm_aot(*, width=4608, heads=1, weighted=True, eps=1e-6,
                             output_dtype=torch.bfloat16, max_rows=4096, live_rows: bool = False):
    """Inkling RMSNorm (``live_rows``: trailing ``live_rows_ptr``; rows past it exit)."""
    import math
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {live_rows!r}")
    if (type(width) is not int or width <= 0 or width%128 or type(heads) is not int or heads <= 0
            or not math.isfinite(eps) or eps<=0 or output_dtype not in (torch.bfloat16, torch.float32)
            or type(max_rows) is not int or not 1 <= max_rows <= 2**31-1):
        raise ValueError("invalid Inkling RMSNorm geometry")
    norm = _Norm(width, heads, weighted, eps)
    return compile_program(_NormLive(norm) if live_rows else norm, name="inkling2_norm",
        operands=with_live_rows((Operand("x", torch.float32, f"[rows,{heads},{width}]"),
                  Operand("weight", torch.bfloat16, f"[{heads},{width}]"),
                  Operand("out", output_dtype, f"[rows,{heads},{width}]", "out")), live_rows),
        scalars=(Scalar("rows"),),
        key=(width, heads, weighted, eps, output_dtype, max_rows) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=width, heads=heads, weighted=weighted, eps=eps,
                      output_dtype=str(output_dtype), max_rows=max_rows,
                      **({"live_rows": True} if live_rows else {})), doc=__doc__)


def compile_inkling2_kv_pack_aot(
    *,
    heads=8,
    dim=128,
    input_dtype=torch.float32,
    max_rows=4096,
    kv_format="bf16",
    page_rows=KV_BMS_SEAL_ROWS,
    live_rows: bool = False,
):
    """Compile Inkling 2 KV record packer (BF16, FP8, K1 ``i8``/``i8:i4``/``i4``, or BMS ``i4m``/``i8:i4m``).

    For opt-in BMS global 64-row pages (``kv_format in ("i4m", "i8:i4m")``, ``page_rows == 64``):

    * Accepts both post-conv/post-clip/post-V-norm ``bfloat16`` and ``float32`` inputs, rounding to
      ``bfloat16`` before BOTH K1 open-page quantization and Option (a) BF16 staging / ``launch_rows``.
    * Appends Option (a) operands ``staging``, ``staging_slots`` (``-1`` skips persistent staging with
      zero deref), and ``launch_rows`` (``launch_rows_stride == 0`` skips writes on decode with zero
      deref; ``== C`` enables prefill direct sealing via ``compile_inkling2_bms_seal_from_launch_rows_aot``).
    * Enforces Review #1152 I1 page-crossing precondition: callers must split page-crossing chunks so
      no launch writes two distinct 64-token pages into the same persistent ``staging_slot >= 0``.
    """
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {live_rows!r}")
    if kv_format in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported in Inkling KV pack"
        )
    if (kv_format not in ("bf16", "fp8", *GQA_ALL_INT_FORMATS)
            or (kv_format != "bf16" and (heads, dim) not in ((8, 128), (4, 128)))
            or type(heads) is not int or heads <= 0 or type(dim) is not int or dim <= 0
            or input_dtype not in (torch.float32, torch.bfloat16) or type(max_rows) is not int
            or not 1 <= max_rows <= 2**31 - 1
            or type(page_rows) is not int or page_rows <= 0):
        raise ValueError("invalid Inkling KV pack geometry")
    is_bms = kv_format in GQA_BMS_FORMATS
    if is_bms:
        if page_rows != KV_BMS_SEAL_ROWS:
            raise ValueError(
                f"Inkling BMS kv_format {kv_format!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
                f"got {page_rows}"
            )
        pack = _PackIntBms(heads, dim, kv_format, page_rows=page_rows)
        launch = _PackIntBmsLive(pack) if live_rows else pack
        channels = pack.bms_channels
        base_operands = (
            Operand("k", input_dtype, f"[rows,{heads},{dim}]"),
            Operand("v", input_dtype, f"[rows,{heads},{dim}]"),
            Operand("slots", torch.int64, "[rows]", align=8),
            Operand("cache", torch.uint8, f"[pages,{pack.page_stride_bytes}]", "inout"),
            Operand("staging", torch.bfloat16, f"[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand(
                "launch_rows",
                torch.bfloat16,
                f"[rows,{channels}]",
                "out",
                note="per-launch BF16 BMS rows [rows, C] for prefill sealing; ignored when launch_rows_stride == 0",
            ),
        )
        scalars = (
            Scalar("rows"),
            Scalar("staging_slot_stride", "int64", "BF16 elements between staging slots (non-negative multiple of 8)"),
            Scalar(
                "launch_rows_stride",
                "int64",
                f"BF16 elements between launch_rows rows (0 disables writes on decode; exactly {channels} on prefill)",
            ),
        )

        def _validate_bms_pack_scalars(vals, *, _channels=channels) -> None:
            _, slot_stride, launch_stride = vals
            validate_staging_slot_stride(slot_stride)
            validate_launch_rows_stride(launch_stride, min_channels=_channels)

        return compile_program(
            launch,
            name="inkling2_kv_pack",
            operands=with_live_rows(base_operands, live_rows),
            scalars=scalars,
            key=(
                "cache_v2",
                heads,
                dim,
                input_dtype,
                max_rows,
                kv_format,
                "bms_sealkv_i4_v2_launch_rows",
            ) + (("live_rows",) if live_rows else ()),
            geometry=dict(
                heads=heads,
                dim=dim,
                input_dtype=str(input_dtype),
                max_rows=max_rows,
                cache_abi=2,
                kv_format=kv_format,
                kv_cache=kv_format,
                bms_version=KV_BMS_PAGE_VERSION,
                kv_bms_page_version=KV_BMS_PAGE_VERSION,
                page_rows=KV_BMS_SEAL_ROWS,
                record_bytes=pack.record_bytes,
                header_bytes=pack.page_layout.header_bytes,
                page_stride_bytes=pack.page_stride_bytes,
                staging_channels=channels,
                staging_row_bytes=channels * 2,
                scale_offset=0,
                **({"live_rows": True} if live_rows else {}),
            ),
            validate_scalars=_validate_bms_pack_scalars,
            doc=__doc__,
        )

    width = heads*dim
    pack = (_PackFp8(heads) if kv_format == "fp8" else
            _PackInt(heads, dim, kv_format) if kv_format in GQA_INT_FORMATS else _Pack(width))
    launch = _PackLive(pack) if live_rows else pack
    base_operands = (
        Operand("k", input_dtype, f"[rows,{heads},{dim}]"),
        Operand("v", input_dtype, f"[rows,{heads},{dim}]"),
        Operand("slots", torch.int64, "[rows]", align=8),
        Operand("cache", torch.uint8 if kv_format != "bf16" else torch.bfloat16,
                f"[slots,{pack.record_bytes}]" if kv_format != "bf16" else f"[slots,{2*width}]", "inout"),
    )
    return compile_program(
        launch,
        name="inkling2_kv_pack",
        operands=with_live_rows(base_operands, live_rows),
        scalars=(Scalar("rows"),),
        key=("cache_v2", heads, dim, input_dtype, max_rows, kv_format) + (("live_rows",) if live_rows else ()),
        geometry=dict(
            heads=heads, dim=dim, input_dtype=str(input_dtype), max_rows=max_rows,
            cache_abi=2, kv_format=kv_format,
            record_bytes=pack.record_bytes if kv_format != "bf16" else 4*width,
            scale_offset=pack.scale_offset if kv_format == "fp8" else 0,
            **({"live_rows": True} if live_rows else {}),
        ),
        doc=__doc__,
    )
