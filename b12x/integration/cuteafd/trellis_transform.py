"""Allocation-free H128 companions for shared native trellis ABI v1.

Input: rotated = F16(H128(F32(x) * F32(suh))). The full per-channel suh is
absorbed before H128, so the shared ABI's K128 block scales are exactly one.
Output: BF16/F32(H128(accumulator) * F32(svh)); select output_dtype="f32"
for logits or for TP reduction without a BF16 narrowing. All H128s are normalized.
Input ABI: input BF16/F32 [rows,K], suh F16 [K], rotated F16 [rows,K],
input_block_scales F16 [K/128], rows i32, cta_limit i32, CUDA stream.
Output ABI: input F32 [rows,N], svh F16 [N], output BF16/F32 [rows,N],
rows i32, cta_limit i32, CUDA stream. All arrays are contiguous row-major;
row strides are K and N elements respectively. Capacity is fixed at compile.

N-split shards replicate full suh and slice svh; K-split shards slice suh and
retain full svh. H128 boundaries must align with the shard boundaries. The
output input is the core's split-K-reduced output, not its partial workspace.
For TP2 K-split projections, the caller normally reduces F32 core outputs
before this transform; alternatively transform each rank then reduce BF16
outputs (with that extra rounding). Apply svh exactly once either way.

FITQ 2.0 dense A16 cores read their activations in the m16n8k16 logical k order
(SparkInfer ``_fitq2.FITQ2_A16_K_PERM``): compile the input transform with
``fitq2_order=True`` for them, and each 16-wide chunk of ``rotated`` then holds
physical inputs (0,1,4,5,8,9,12,13, 2,3,6,7,10,11,14,15). Block scales are unchanged.

Features are stored extents. For kv_a compile N640, transform all 640 channels,
and let the caller trim to logical N576 afterwards, before norm/rope. This is
not equivalent to padding a logical H576 rotation: the quantizer must calibrate
its stored H640 layout. No trimming, TP communication, allocation or pointer
registration occurs here. Input/output transforms may not alias their inputs.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64
from cuda.bindings import driver as cuda

from ._common import Operand, Scalar, compile_program
from ._live_rows import load_live_rows, with_live_rows
from .pointwise import _mul
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad


def _pair_offsets(offset: Int64, lane: Int32, fitq2_order: cutlass.Constexpr):
    """Store offsets of a lane's value pairs (0, 1) and (2, 3): adjacent, or the FITQ 2.0 A16 producer order (physical
    inputs 4c, 4c+1 at chunk positions 2c, 2c+1 and 4c+2, 4c+3 at 8+2c, 9+2c, c = lane & 3)."""
    if cutlass.const_expr(fitq2_order):
        first = offset - ((lane & Int32(3)) * Int32(2)).to(Int64)
        return first, first + Int64(8)
    return offset, offset + Int64(2)


class _Transform:
    def __init__(self, features, max_rows, ingress, *, relu2=False, fixed_schedule=False, fitq2_order=False):
        self.features, self.max_rows, self.ingress = features, max_rows, ingress
        self.fitq2_order = fitq2_order
        self.relu2 = relu2
        # ReLU² belongs to the fixed-schedule, BF16-rounded expert transform.
        self.allow_wide = not (fixed_schedule or relu2)
        self.blocks = features // 128

    @cute.jit
    def __call__(self, input: cute.Pointer, suh: cute.Pointer,
                 rotated: cute.Pointer, input_block_scales: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            total_tasks = rows * Int32(self.blocks)
            if cutlass.const_expr(self.allow_wide and self.blocks >= 4 and self.blocks % 4 == 0 and (self.ingress or self.blocks >= 16)):
                wpc = 8 if self.blocks % 8 == 0 else 4
                n_ct = self.blocks // wpc
                use_wide = Int32(0)
                if rows > Int32(64) and cta_limit >= Int32(n_ct):
                    if cta_limit > Int32(256):
                        if total_tasks > cta_limit * Int32(16):
                            use_wide = Int32(1)
                    elif cutlass.const_expr(self.ingress):
                        if total_tasks > cta_limit * Int32(12):
                            use_wide = Int32(1)
                if use_wide > Int32(0):
                    n_rw = max(Int32(1), min(rows, cta_limit // Int32(n_ct)))
                    self.kernel_wide(input, suh, rotated, input_block_scales, rows, wpc, live_rows_ptr).launch(
                        grid=(n_rw * Int32(n_ct), 1, 1),
                        block=(32 * wpc, 1, 1), stream=stream)
                else:
                    self.kernel(input, suh, rotated, input_block_scales, rows, live_rows_ptr).launch(
                        grid=(min((total_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                        block=(128, 1, 1), stream=stream)
            else:
                self.kernel(input, suh, rotated, input_block_scales, rows, live_rows_ptr).launch(
                    grid=(min((total_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)

    @cute.jit
    def _transform_at(self, x: cute.Tensor, y: cute.Tensor, b: cute.Tensor,
                      offset: Int64, row: Int32, block: Int32, lane: Int32,
                      s0: Float32, s1: Float32, s2: Float32, s3: Float32,
                      dst_offset: Int64 | None = None):
        v0, v1 = x[offset].to(Float32), x[offset + Int64(1)].to(Float32)
        v2, v3 = x[offset + Int64(2)].to(Float32), x[offset + Int64(3)].to(Float32)
        if cutlass.const_expr(self.ingress):
            # Preserve the F32 scale boundary before the first H4 additions.
            v0, v1, v2, v3 = _mul(v0, s0), _mul(v1, s1), _mul(v2, s2), _mul(v3, s3)
        h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
        if cutlass.const_expr(not self.ingress):
            h0, h1, h2, h3 = h0 * s0, h1 * s1, h2 * s2, h3 * s3
        if cutlass.const_expr(self.relu2):
            # The upstream linear first returns BF16; activation is squared
            # in F32 from that BF16 value, then stored as BF16.
            h0 = cutlass.max(BFloat16(h0).to(Float32), Float32(0.0))
            h1 = cutlass.max(BFloat16(h1).to(Float32), Float32(0.0))
            h2 = cutlass.max(BFloat16(h2).to(Float32), Float32(0.0))
            h3 = cutlass.max(BFloat16(h3).to(Float32), Float32(0.0))
            h0, h1, h2, h3 = _mul(h0,h0), _mul(h1,h1), _mul(h2,h2), _mul(h3,h3)
        store = offset if cutlass.const_expr(dst_offset is None) else dst_offset
        lo, hi = _pair_offsets(store, lane, self.fitq2_order)
        y[lo], y[lo + Int64(1)] = h0.to(y.element_type), h1.to(y.element_type)
        y[hi], y[hi + Int64(1)] = h2.to(y.element_type), h3.to(y.element_type)
        if cutlass.const_expr(self.ingress):
            if row == Int32(0) and lane == Int32(0):
                b[block] = Float16(1.)

    @cute.kernel
    def kernel(self, source: cute.Pointer, scales: cute.Pointer,
               output: cute.Pointer, block_scales: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)
        live_rows = load_live_rows(rows, live_rows_ptr)
        x = cute.make_tensor(source, cute.make_layout(self.max_rows * self.features))
        s = cute.make_tensor(scales, cute.make_layout(self.features))
        y = cute.make_tensor(output, cute.make_layout(self.max_rows * self.features))
        b = cute.make_tensor(block_scales, cute.make_layout(self.blocks))
        while task < live_rows * Int32(self.blocks):
            row, block = task // Int32(self.blocks), task % Int32(self.blocks)
            col = block * Int32(128) + lane * Int32(4)
            offset = row.to(Int64) * Int64(self.features) + col.to(Int64)
            s0, s1 = s[col].to(Float32), s[col + Int32(1)].to(Float32)
            s2, s3 = s[col + Int32(2)].to(Float32), s[col + Int32(3)].to(Float32)
            self._transform_at(x, y, b, offset, row, block, lane, s0, s1, s2, s3)
            task += step

    @cute.kernel
    def kernel_wide(self, source: cute.Pointer, scales: cute.Pointer,
                    output: cute.Pointer, block_scales: cute.Pointer, rows: Int32,
                    wpc: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        bid = Int32(cute.arch.block_idx()[0])
        gdim = Int32(cute.arch.grid_dim()[0])
        n_ct = self.blocks // wpc
        ct = bid % Int32(n_ct)
        r_worker = bid // Int32(n_ct)
        n_rworkers = gdim // Int32(n_ct)
        block = ct * Int32(wpc) + warp
        live_rows = load_live_rows(rows, live_rows_ptr)
        per = live_rows // n_rworkers
        rem = live_rows - per * n_rworkers
        count = per + (r_worker < rem).to(Int32)
        if count > Int32(0):
            x = cute.make_tensor(source, cute.make_layout(self.max_rows * self.features))
            s = cute.make_tensor(scales, cute.make_layout(self.features))
            y = cute.make_tensor(output, cute.make_layout(self.max_rows * self.features))
            b = cute.make_tensor(block_scales, cute.make_layout(self.blocks))
            col = block * Int32(128) + lane * Int32(4)
            s0, s1 = s[col].to(Float32), s[col + Int32(1)].to(Float32)
            s2, s3 = s[col + Int32(2)].to(Float32), s[col + Int32(3)].to(Float32)
            row = r_worker * per + min(r_worker, rem)
            if cutlass.const_expr(self.ingress):
                if row == Int32(0) and lane == Int32(0):
                    b[block] = Float16(1.)
            row_stride = Int64(self.features)
            offset = row.to(Int64) * row_stride + col.to(Int64)
            done = Int32(0)
            while done + Int32(1) < count:
                offset1 = offset + row_stride
                v0, v1 = x[offset].to(Float32), x[offset + Int64(1)].to(Float32)
                v2, v3 = x[offset + Int64(2)].to(Float32), x[offset + Int64(3)].to(Float32)
                nv0, nv1 = x[offset1].to(Float32), x[offset1 + Int64(1)].to(Float32)
                nv2, nv3 = x[offset1 + Int64(2)].to(Float32), x[offset1 + Int64(3)].to(Float32)
                if cutlass.const_expr(self.ingress):
                    v0, v1, v2, v3 = _mul(v0, s0), _mul(v1, s1), _mul(v2, s2), _mul(v3, s3)
                    nv0, nv1, nv2, nv3 = _mul(nv0, s0), _mul(nv1, s1), _mul(nv2, s2), _mul(nv3, s3)
                h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
                if cutlass.const_expr(not self.ingress):
                    h0, h1, h2, h3 = h0 * s0, h1 * s1, h2 * s2, h3 * s3
                lo, hi = _pair_offsets(offset, lane, self.fitq2_order)
                y[lo], y[lo + Int64(1)] = h0.to(y.element_type), h1.to(y.element_type)
                y[hi], y[hi + Int64(1)] = h2.to(y.element_type), h3.to(y.element_type)
                nh0, nh1, nh2, nh3 = _w4a8_had128_quad(nv0, nv1, nv2, nv3, lane)
                if cutlass.const_expr(not self.ingress):
                    nh0, nh1, nh2, nh3 = nh0 * s0, nh1 * s1, nh2 * s2, nh3 * s3
                lo, hi = _pair_offsets(offset1, lane, self.fitq2_order)
                y[lo], y[lo + Int64(1)] = nh0.to(y.element_type), nh1.to(y.element_type)
                y[hi], y[hi + Int64(1)] = nh2.to(y.element_type), nh3.to(y.element_type)
                done += Int32(2)
                offset = offset1 + row_stride
            if done < count:
                v0, v1 = x[offset].to(Float32), x[offset + Int64(1)].to(Float32)
                v2, v3 = x[offset + Int64(2)].to(Float32), x[offset + Int64(3)].to(Float32)
                if cutlass.const_expr(self.ingress):
                    v0, v1, v2, v3 = _mul(v0, s0), _mul(v1, s1), _mul(v2, s2), _mul(v3, s3)
                h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
                if cutlass.const_expr(not self.ingress):
                    h0, h1, h2, h3 = h0 * s0, h1 * s1, h2 * s2, h3 * s3
                lo, hi = _pair_offsets(offset, lane, self.fitq2_order)
                y[lo], y[lo + Int64(1)] = h0.to(y.element_type), h1.to(y.element_type)
                y[hi], y[hi + Int64(1)] = h2.to(y.element_type), h3.to(y.element_type)


GROUP_NAMES = ("q", "k", "v", "g")


class _TransformLive:
    def __init__(self, core: _Transform):
        self.core = core

    @cute.jit
    def __call__(self, input: cute.Pointer, suh: cute.Pointer,
                 rotated: cute.Pointer, input_block_scales: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, cta_limit: Int32,
                 stream: cuda.CUstream):
        self.core(input, suh, rotated, input_block_scales, rows, cta_limit, stream,
                  live_rows_ptr=live_rows_ptr)


class _Output:
    def __init__(self, features, max_rows, *, fixed_schedule=False):
        self.core = _Transform(features, max_rows, False, fixed_schedule=fixed_schedule)

    @cute.jit
    def __call__(self, input: cute.Pointer, svh: cute.Pointer, output: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        # The core's fourth operand is constexpr-unused on output.
        self.core(input, svh, output, svh, rows, cta_limit, stream, live_rows_ptr=live_rows_ptr)


class _OutputLive:
    def __init__(self, inner: _Output):
        self.inner = inner

    @cute.jit
    def __call__(self, input: cute.Pointer, svh: cute.Pointer, output: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, cta_limit: Int32,
                 stream: cuda.CUstream):
        self.inner(input, svh, output, rows, cta_limit, stream, live_rows_ptr=live_rows_ptr)


class _GroupedTransform:
    def __init__(self, features, max_rows, ingress, *, fitq2_order=False):
        self.features, self.max_rows, self.ingress = features, max_rows, ingress
        self.fitq2_order = fitq2_order
        self.blocks = features // 128

    @cute.jit
    def __call__(self, sources: tuple[cute.Pointer, cute.Pointer, cute.Pointer, cute.Pointer],
                 scales: tuple[cute.Pointer, cute.Pointer, cute.Pointer, cute.Pointer],
                 outputs: tuple[cute.Pointer, cute.Pointer, cute.Pointer, cute.Pointer],
                 block_scales: tuple[cute.Pointer, cute.Pointer, cute.Pointer, cute.Pointer],
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            self.kernel(sources, scales, outputs, block_scales, rows, live_rows_ptr).launch(
                grid=(min(rows * Int32(self.blocks), cta_limit), 1, 1),
                block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, sources: tuple[cute.Pointer, cute.Pointer, cute.Pointer, cute.Pointer],
               scales: tuple[cute.Pointer, cute.Pointer, cute.Pointer, cute.Pointer],
               outputs: tuple[cute.Pointer, cute.Pointer, cute.Pointer, cute.Pointer],
               block_scales: tuple[cute.Pointer, cute.Pointer, cute.Pointer, cute.Pointer],
               rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, proj = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)
        x0 = cute.make_tensor(sources[0], cute.make_layout(self.max_rows * self.features))
        x1 = cute.make_tensor(sources[1], cute.make_layout(self.max_rows * self.features))
        x2 = cute.make_tensor(sources[2], cute.make_layout(self.max_rows * self.features))
        x3 = cute.make_tensor(sources[3], cute.make_layout(self.max_rows * self.features))
        s_0 = cute.make_tensor(scales[0], cute.make_layout(self.features))
        s_1 = cute.make_tensor(scales[1], cute.make_layout(self.features))
        s_2 = cute.make_tensor(scales[2], cute.make_layout(self.features))
        s_3 = cute.make_tensor(scales[3], cute.make_layout(self.features))
        y0 = cute.make_tensor(outputs[0], cute.make_layout(self.max_rows * self.features))
        y1 = cute.make_tensor(outputs[1], cute.make_layout(self.max_rows * self.features))
        y2 = cute.make_tensor(outputs[2], cute.make_layout(self.max_rows * self.features))
        y3 = cute.make_tensor(outputs[3], cute.make_layout(self.max_rows * self.features))
        b0 = cute.make_tensor(block_scales[0], cute.make_layout(self.blocks))
        b1 = cute.make_tensor(block_scales[1], cute.make_layout(self.blocks))
        b2 = cute.make_tensor(block_scales[2], cute.make_layout(self.blocks))
        b3 = cute.make_tensor(block_scales[3], cute.make_layout(self.blocks))
        while task < live_rows * Int32(self.blocks):
            row, block = task // Int32(self.blocks), task % Int32(self.blocks)
            col = block * Int32(128) + lane * Int32(4)
            offset = row.to(Int64) * Int64(self.features) + col.to(Int64)
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if cutlass.const_expr(self.ingress):
                v0, v1 = x0[offset].to(Float32), x0[offset + Int64(1)].to(Float32)
                v2, v3 = x0[offset + Int64(2)].to(Float32), x0[offset + Int64(3)].to(Float32)
            elif proj == Int32(0):
                v0, v1 = x0[offset].to(Float32), x0[offset + Int64(1)].to(Float32)
                v2, v3 = x0[offset + Int64(2)].to(Float32), x0[offset + Int64(3)].to(Float32)
            elif proj == Int32(1):
                v0, v1 = x1[offset].to(Float32), x1[offset + Int64(1)].to(Float32)
                v2, v3 = x1[offset + Int64(2)].to(Float32), x1[offset + Int64(3)].to(Float32)
            elif proj == Int32(2):
                v0, v1 = x2[offset].to(Float32), x2[offset + Int64(1)].to(Float32)
                v2, v3 = x2[offset + Int64(2)].to(Float32), x2[offset + Int64(3)].to(Float32)
            else:
                v0, v1 = x3[offset].to(Float32), x3[offset + Int64(1)].to(Float32)
                v2, v3 = x3[offset + Int64(2)].to(Float32), x3[offset + Int64(3)].to(Float32)
            s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if proj == Int32(0):
                s0, s1 = s_0[col].to(Float32), s_0[col + Int32(1)].to(Float32)
                s2, s3 = s_0[col + Int32(2)].to(Float32), s_0[col + Int32(3)].to(Float32)
            elif proj == Int32(1):
                s0, s1 = s_1[col].to(Float32), s_1[col + Int32(1)].to(Float32)
                s2, s3 = s_1[col + Int32(2)].to(Float32), s_1[col + Int32(3)].to(Float32)
            elif proj == Int32(2):
                s0, s1 = s_2[col].to(Float32), s_2[col + Int32(1)].to(Float32)
                s2, s3 = s_2[col + Int32(2)].to(Float32), s_2[col + Int32(3)].to(Float32)
            else:
                s0, s1 = s_3[col].to(Float32), s_3[col + Int32(1)].to(Float32)
                s2, s3 = s_3[col + Int32(2)].to(Float32), s_3[col + Int32(3)].to(Float32)
            if cutlass.const_expr(self.ingress):
                v0, v1, v2, v3 = _mul(v0,s0), _mul(v1,s1), _mul(v2,s2), _mul(v3,s3)
            h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
            if cutlass.const_expr(not self.ingress):
                h0, h1, h2, h3 = h0*s0, h1*s1, h2*s2, h3*s3
            e0, e1 = h0.to(y0.element_type), h1.to(y0.element_type)
            e2, e3 = h2.to(y0.element_type), h3.to(y0.element_type)
            lo, hi = _pair_offsets(offset, lane, self.fitq2_order)
            if proj == Int32(0):
                y0[lo], y0[lo + Int64(1)], y0[hi], y0[hi + Int64(1)] = e0, e1, e2, e3
            elif proj == Int32(1):
                y1[lo], y1[lo + Int64(1)], y1[hi], y1[hi + Int64(1)] = e0, e1, e2, e3
            elif proj == Int32(2):
                y2[lo], y2[lo + Int64(1)], y2[hi], y2[hi + Int64(1)] = e0, e1, e2, e3
            else:
                y3[lo], y3[lo + Int64(1)], y3[hi], y3[hi + Int64(1)] = e0, e1, e2, e3
            if cutlass.const_expr(self.ingress):
                # At live_rows == 0 the loop runs zero iterations and leaves
                # block_scales unwritten; downstream *_g4_live cores also exit
                # at entry when live_rows == 0 without reading block_scales.
                if row == Int32(0) and lane == Int32(0):
                    if proj == Int32(0):
                        b0[block] = Float16(1.)
                    elif proj == Int32(1):
                        b1[block] = Float16(1.)
                    elif proj == Int32(2):
                        b2[block] = Float16(1.)
                    else:
                        b3[block] = Float16(1.)
            task += step


class _GroupedInput:
    def __init__(self, features, max_rows, fitq2_order=False):
        self.core = _GroupedTransform(features, max_rows, True, fitq2_order=fitq2_order)

    @cute.jit
    def __call__(self, input: cute.Pointer,
                 q_suh: cute.Pointer, k_suh: cute.Pointer,
                 v_suh: cute.Pointer, g_suh: cute.Pointer,
                 q_rotated: cute.Pointer, k_rotated: cute.Pointer,
                 v_rotated: cute.Pointer, g_rotated: cute.Pointer,
                 q_input_block_scales: cute.Pointer, k_input_block_scales: cute.Pointer,
                 v_input_block_scales: cute.Pointer, g_input_block_scales: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        self.core((input, input, input, input), (q_suh, k_suh, v_suh, g_suh),
                  (q_rotated, k_rotated, v_rotated, g_rotated),
                  (q_input_block_scales, k_input_block_scales,
                   v_input_block_scales, g_input_block_scales),
                  rows, cta_limit, stream)


class _GroupedInputLive:
    def __init__(self, features, max_rows, fitq2_order=False):
        self.core = _GroupedTransform(features, max_rows, True, fitq2_order=fitq2_order)

    @cute.jit
    def __call__(self, input: cute.Pointer,
                 q_suh: cute.Pointer, k_suh: cute.Pointer,
                 v_suh: cute.Pointer, g_suh: cute.Pointer,
                 q_rotated: cute.Pointer, k_rotated: cute.Pointer,
                 v_rotated: cute.Pointer, g_rotated: cute.Pointer,
                 q_input_block_scales: cute.Pointer, k_input_block_scales: cute.Pointer,
                 v_input_block_scales: cute.Pointer, g_input_block_scales: cute.Pointer,
                 live_rows_ptr: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        self.core((input, input, input, input), (q_suh, k_suh, v_suh, g_suh),
                  (q_rotated, k_rotated, v_rotated, g_rotated),
                  (q_input_block_scales, k_input_block_scales,
                   v_input_block_scales, g_input_block_scales),
                  rows, cta_limit, stream, live_rows_ptr=live_rows_ptr)


class _GroupedOutput:
    def __init__(self, features, max_rows):
        self.core = _GroupedTransform(features, max_rows, False)

    @cute.jit
    def __call__(self, q_input: cute.Pointer, k_input: cute.Pointer,
                 v_input: cute.Pointer, g_input: cute.Pointer,
                 q_svh: cute.Pointer, k_svh: cute.Pointer,
                 v_svh: cute.Pointer, g_svh: cute.Pointer,
                 q_output: cute.Pointer, k_output: cute.Pointer,
                 v_output: cute.Pointer, g_output: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        svh = (q_svh, k_svh, v_svh, g_svh)
        self.core((q_input, k_input, v_input, g_input), svh,
                  (q_output, k_output, v_output, g_output), svh,
                  rows, cta_limit, stream)


class _GroupedOutputLive:
    def __init__(self, features, max_rows):
        self.core = _GroupedTransform(features, max_rows, False)

    @cute.jit
    def __call__(self, q_input: cute.Pointer, k_input: cute.Pointer,
                 v_input: cute.Pointer, g_input: cute.Pointer,
                 q_svh: cute.Pointer, k_svh: cute.Pointer,
                 v_svh: cute.Pointer, g_svh: cute.Pointer,
                 q_output: cute.Pointer, k_output: cute.Pointer,
                 v_output: cute.Pointer, g_output: cute.Pointer,
                 live_rows_ptr: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        svh = (q_svh, k_svh, v_svh, g_svh)
        self.core((q_input, k_input, v_input, g_input), svh,
                  (q_output, k_output, v_output, g_output), svh,
                  rows, cta_limit, stream, live_rows_ptr=live_rows_ptr)


def _geometry(features, max_rows, groups=1):
    if any(type(v) is not int or v <= 0 for v in (features, max_rows)) or features % 128:
        raise ValueError("trellis transforms require positive H128-aligned features and rows")
    if type(groups) is not int or groups not in (1, 4):
        raise ValueError("trellis transform groups must be 1 or 4")
    if max_rows * (features // 128) * groups > 2**31 - 1:
        raise ValueError("trellis transform task indexing exceeds signed int32")


def compile_trellis_input_aot(*, features, input_dtype="bf16", max_rows=4096, output_dtype="f16", groups=1,
                              live_rows: bool = False, fitq2_order: bool = False):
    """Start ``rotated`` on a 64 KiB boundary: ``trellis_linear`` at 9..16 rows of 4096 features reads other
    placements up to 16% slower. ``fitq2_order`` writes the FITQ 2.0 A16 activation order (module docstring)."""
    _geometry(features, max_rows, groups)
    if input_dtype not in ("bf16", "f32"):
        raise ValueError("trellis input transform requires bf16/f32")
    if output_dtype not in ("f16", "bf16"):
        raise ValueError("trellis rotated output requires f16/bf16")
    g = dict(features=features, input_dtype=input_dtype, max_rows=max_rows)
    if output_dtype != "f16":
        g["output_dtype"] = output_dtype
    if groups != 1:
        g["groups"] = groups
    if fitq2_order:
        g["k_order"] = "fitq2"
    in_dt = torch.bfloat16 if input_dtype == "bf16" else torch.float32
    out_dt = torch.float16 if output_dtype == "f16" else torch.bfloat16
    if groups == 1:
        core = _Transform(features, max_rows, True, fitq2_order=fitq2_order)
        launch = _TransformLive(core) if live_rows else core
        operands = with_live_rows((Operand("input", in_dt, f"[rows,{features}]"),
                    Operand("suh", torch.float16, f"[{features}]"),
                    Operand("rotated", out_dt, f"[rows,{features}]", "out"),
                    Operand("input_block_scales", torch.float16, f"[{features//128}]", "out")), live_rows)
    else:
        launch = (_GroupedInputLive if live_rows else _GroupedInput)(features, max_rows, fitq2_order)
        operands = with_live_rows((Operand("input", in_dt, f"[rows,{features}]"),
                    *(Operand(f"{p}_suh", torch.float16, f"[{features}]") for p in GROUP_NAMES),
                    *(Operand(f"{p}_rotated", out_dt, f"[rows,{features}]", "out") for p in GROUP_NAMES),
                    *(Operand(f"{p}_input_block_scales", torch.float16, f"[{features//128}]", "out") for p in GROUP_NAMES)), live_rows)
    return compile_program(launch, name="trellis_input", operands=operands,
        scalars=(Scalar("rows"), Scalar("cta_limit")),
        key=tuple(g.values()) + (("live_rows",) if live_rows else ()),
        geometry={**g, "exact_row_cap": 2**31 - 1, **({"live_rows": True} if live_rows else {})}, doc=__doc__)


def compile_trellis_output_aot(*, features, output_dtype="bf16", max_rows=4096, groups=1,
                               live_rows: bool = False):
    _geometry(features, max_rows, groups)
    if output_dtype not in ("bf16", "f32"):
        raise ValueError("trellis output transform requires bf16/f32")
    g = dict(features=features, output_dtype=output_dtype, max_rows=max_rows)
    if groups != 1:
        g["groups"] = groups
    out_dt = torch.bfloat16 if output_dtype == "bf16" else torch.float32
    if groups == 1:
        inner = _Output(features, max_rows)
        launch = _OutputLive(inner) if live_rows else inner
        operands = with_live_rows((Operand("input", torch.float32, f"[rows,{features}]"),
                    Operand("svh", torch.float16, f"[{features}]"),
                    Operand("output", out_dt, f"[rows,{features}]", "out")), live_rows)
    else:
        launch = _GroupedOutputLive(features, max_rows) if live_rows else _GroupedOutput(features, max_rows)
        operands = with_live_rows((*(Operand(f"{p}_input", torch.float32, f"[rows,{features}]") for p in GROUP_NAMES),
                    *(Operand(f"{p}_svh", torch.float16, f"[{features}]") for p in GROUP_NAMES),
                    *(Operand(f"{p}_output", out_dt, f"[rows,{features}]", "out") for p in GROUP_NAMES)), live_rows)
    return compile_program(launch, name="trellis_output", operands=operands,
        scalars=(Scalar("rows"), Scalar("cta_limit")),
        key=tuple(g.values()) + (("live_rows",) if live_rows else ()),
        geometry={**g, "exact_row_cap": 2**31 - 1, **({"live_rows": True} if live_rows else {})}, doc=__doc__)


class _StackedOutput2:
    """``_Transform``'s output kernel over the rows of several matrices side by side, each with its own signs."""

    planar = False

    def __init__(self, widths, max_rows):
        self.widths, self.features = widths, sum(widths)
        self.max_rows, self.blocks = max_rows, self.features // 128
        self.plane_size = max_rows * max(widths)
        self.core = _Transform(self.features, max_rows, False)

    @cute.kernel
    def kernel(self, source: cute.Pointer, scales, output, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)
        live_rows = load_live_rows(rows, live_rows_ptr)
        x = cute.make_tensor(source, cute.make_layout(self.max_rows * self.features))
        if cutlass.const_expr(not self.planar):
            y = cute.make_tensor(output, cute.make_layout(self.max_rows * self.features))
        while task < live_rows * Int32(self.blocks):
            row, block = task // Int32(self.blocks), task % Int32(self.blocks)
            # The block's signs: matrix i holds the outputs from start on.
            signs = Int64(scales[0].toint())
            if cutlass.const_expr(self.planar):
                dst = Int64(output[0].toint())
                stride = Int32(self.widths[0])
                first = Int32(0)
            start = self.widths[0]
            for i in cutlass.range_constexpr(1, len(self.widths)):
                here = Int64(scales[i].toint()) - Int64(start * 2)
                take = block >= Int32(start // 128)
                signs = Int64(cutlass.select_(take, here, signs))
                if cutlass.const_expr(self.planar):
                    dst = Int64(cutlass.select_(take, Int64(output[i].toint()), dst))
                    stride = Int32(cutlass.select_(take, Int32(self.widths[i]), stride))
                    first = Int32(cutlass.select_(take, Int32(start), first))
                start += self.widths[i]
            col = block * Int32(128) + lane * Int32(4)
            s = cute.make_tensor(cute.make_ptr(Float16, signs, cute.AddressSpace.gmem, assumed_align=2),
                                 cute.make_layout(self.features))
            offset = row.to(Int64) * Int64(self.features) + col.to(Int64)
            s0, s1 = s[col].to(Float32), s[col + Int32(1)].to(Float32)
            s2, s3 = s[col + Int32(2)].to(Float32), s[col + Int32(3)].to(Float32)
            if cutlass.const_expr(self.planar):
                # One warp handles an entire H128 block. Its signs and output plane
                # switch at the same block boundaries, even for unequal widths.
                dest = row.to(Int64) * stride.to(Int64) + (col - first).to(Int64)
                plane = cute.make_tensor(cute.make_ptr(BFloat16, dst, cute.AddressSpace.gmem, assumed_align=16),
                                         cute.make_layout(self.plane_size))
                self.core._transform_at(x, plane, x, offset, row, block, lane, s0, s1, s2, s3, dest)
            else:
                self.core._transform_at(x, y, x, offset, row, block, lane, s0, s1, s2, s3)
            task += step

    @cute.jit
    def launch(self, input: cute.Pointer, svhs, output, rows: Int32, cta_limit: Int32,
               stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            grid = (min((rows * Int32(self.blocks) + Int32(3)) // Int32(4), cta_limit), 1, 1)
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(input, svhs, output, rows).launch(grid=grid, block=(128, 1, 1), stream=stream)
            else:
                self.kernel(input, svhs, output, rows, live_rows_ptr).launch(grid=grid, block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, input: cute.Pointer, svh_0: cute.Pointer, svh_1: cute.Pointer, output: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        self.launch(input, (svh_0, svh_1), output, rows, cta_limit, stream)


class _StackedOutput2Live(_StackedOutput2):
    @cute.jit
    def __call__(self, input: cute.Pointer, svh_0: cute.Pointer, svh_1: cute.Pointer, output: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        self.launch(input, (svh_0, svh_1), output, rows, cta_limit, stream, live_rows_ptr=live_rows_ptr)


class _StackedOutput4(_StackedOutput2):
    @cute.jit
    def __call__(self, input: cute.Pointer, svh_0: cute.Pointer, svh_1: cute.Pointer, svh_2: cute.Pointer,
                 svh_3: cute.Pointer, output: cute.Pointer, rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        self.launch(input, (svh_0, svh_1, svh_2, svh_3), output, rows, cta_limit, stream)


class _StackedOutput4Live(_StackedOutput2):
    @cute.jit
    def __call__(self, input: cute.Pointer, svh_0: cute.Pointer, svh_1: cute.Pointer, svh_2: cute.Pointer,
                 svh_3: cute.Pointer, output: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 cta_limit: Int32, stream: cuda.CUstream):
        self.launch(input, (svh_0, svh_1, svh_2, svh_3), output, rows, cta_limit, stream,
                    live_rows_ptr=live_rows_ptr)


class _PlanarOutput2(_StackedOutput2):
    planar = True

    @cute.jit
    def __call__(self, input: cute.Pointer, svh_0: cute.Pointer, svh_1: cute.Pointer,
                 output_0: cute.Pointer, output_1: cute.Pointer, rows: Int32,
                 cta_limit: Int32, stream: cuda.CUstream):
        self.launch(input, (svh_0, svh_1), (output_0, output_1), rows, cta_limit, stream)


class _PlanarOutput2Live(_StackedOutput2):
    planar = True

    @cute.jit
    def __call__(self, input: cute.Pointer, svh_0: cute.Pointer, svh_1: cute.Pointer,
                 output_0: cute.Pointer, output_1: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 cta_limit: Int32, stream: cuda.CUstream):
        self.launch(input, (svh_0, svh_1), (output_0, output_1), rows, cta_limit, stream, live_rows_ptr=live_rows_ptr)


class _PlanarOutput4(_StackedOutput2):
    planar = True

    @cute.jit
    def __call__(self, input: cute.Pointer, svh_0: cute.Pointer, svh_1: cute.Pointer, svh_2: cute.Pointer,
                 svh_3: cute.Pointer, output_0: cute.Pointer, output_1: cute.Pointer, output_2: cute.Pointer,
                 output_3: cute.Pointer, rows: Int32, cta_limit: Int32,
                 stream: cuda.CUstream):
        self.launch(input, (svh_0, svh_1, svh_2, svh_3), (output_0, output_1, output_2, output_3), rows, cta_limit, stream)


class _PlanarOutput4Live(_StackedOutput2):
    planar = True

    @cute.jit
    def __call__(self, input: cute.Pointer, svh_0: cute.Pointer, svh_1: cute.Pointer, svh_2: cute.Pointer,
                 svh_3: cute.Pointer, output_0: cute.Pointer, output_1: cute.Pointer, output_2: cute.Pointer,
                 output_3: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, cta_limit: Int32,
                 stream: cuda.CUstream):
        self.launch(input, (svh_0, svh_1, svh_2, svh_3), (output_0, output_1, output_2, output_3), rows, cta_limit, stream,
                    live_rows_ptr=live_rows_ptr)


def compile_trellis_output_stacked_aot(*, widths, max_rows=64, live_rows: bool = False, planar: bool = False):
    """``compile_trellis_output_aot`` (BF16) of 2 or 4 matrices whose F32 rows lie side by side
    (``compile_trellis_linear_a8_decode_stacked_aot``), in one launch: ``svh_i`` holds matrix ``i``'s own signs, and
    ``output`` ``[rows, sum(widths)]`` the matrices' BF16 rows side by side, with the bits of their single programs.
    ``planar=True`` replaces ``output`` with one contiguous ``output_i[rows, widths[i]]`` per matrix.
    ``live_rows=True`` appends ``live_rows_ptr`` (clamped to ``[0, rows]``: ``< 0`` -> ``0``, ``> rows`` or ``NULL`` ->
    full bucket ``rows``) so bucketed decode graphs bound active rows without reading or writing padded rows;
    ``*live_rows_ptr`` must not change between ``ingress`` and the consuming prequant/stacked/output GEMMs."""
    widths = tuple(int(w) for w in widths)
    launches = ({2: _StackedOutput2Live, 4: _StackedOutput4Live} if live_rows
                else {2: _StackedOutput2, 4: _StackedOutput4})
    if planar:
        launches = ({2: _PlanarOutput2Live, 4: _PlanarOutput4Live} if live_rows
                    else {2: _PlanarOutput2, 4: _PlanarOutput4})
    if len(widths) not in launches or any(w <= 0 or w % 128 for w in widths):
        raise ValueError(f"trellis_output_stacked takes 2 or 4 widths, multiples of 128, got {widths}")
    # Above 64 rows the single program changes its schedule; the INT8 decode stops there.
    if not 0 < max_rows <= 64:
        raise ValueError(f"trellis_output_stacked supports max_rows 1..64, got {max_rows}")
    n = sum(widths)
    outputs = ([Operand(f"output_{i}", torch.bfloat16, f"[rows,{w}]", "out") for i, w in enumerate(widths)]
               if planar else [Operand("output", torch.bfloat16, f"[rows,{n}]", "out")])
    operands = with_live_rows((
        Operand("input", torch.float32, f"[rows,{n}]"),
        *(Operand(f"svh_{i}", torch.float16, f"[{w}]") for i, w in enumerate(widths)),
        *outputs,
    ), live_rows)
    return compile_program(
        launches[len(widths)](widths, max_rows), name="trellis_output_stacked",
        operands=operands,
        scalars=(Scalar("rows"), Scalar("cta_limit")),
        key=(widths, max_rows) + (("planar",) if planar else ()) + (("live_rows",) if live_rows else ()),
        geometry={"features": n, "widths": list(widths), "output_dtype": "bf16", "max_rows": max_rows,
                  "exact_row_cap": max_rows, **({"planar": True} if planar else {}), **({"live_rows": True} if live_rows else {})},
        doc=compile_trellis_output_stacked_aot.__doc__)
