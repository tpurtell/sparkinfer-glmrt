"""Pure CuTe DSL kernels for 3-stream Wide Residual read/write/RMSNorm + MXFP8 quant.

Matches Mistral vLLM's ``wide_residual.py`` numerics: FP32 ``write``/``retention``
coefficients, FP32 ``update + extra_update``, explicit IEEE ``fma.rn.f32`` for
both write and read accumulation, IEEE RN (non-saturating) BF16 rounding,
exact BF16 pre-RMSNorm rounding, and ``hidden_size % 128 == 0`` MXFP8 quant.
"""

from __future__ import annotations

from collections.abc import Callable
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as compile_cute
from b12x._lib.compiler import run_compiled
from b12x._lib.intrinsics import (
    bfloat2_to_float2_scaled,
    block_reduce,
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2_rn,
    st_global_u8,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
    warp_reduce,
)
from b12x._lib.live_rows import load_live_rows
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils import current_cuda_stream, make_ptr

_THREADS = 256
_WARPS = _THREADS // 32
_PACK = 8  # 8 BF16 elements = 16 bytes (128-bit coalesced vector)
_FP8_MAX = 448.0

_LOCK = RLock()
_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_WARMED: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_CACHE, mirrors=(_WARMED,), lock=_LOCK)

_POINTER_DTYPES = {
    torch.bfloat16: BFloat16,
    torch.float32: Float32,
    torch.float8_e4m3fn: Uint8,
    torch.uint8: Uint8,
    torch.int32: Int32,
}


def _add_f32(left: Float32, right: Float32) -> Float32:
    return left + right


@dsl_user_op
def _f32_as_u32(value: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.bitcast(
            T.i32(), Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
        )
    )


@dsl_user_op
def _fma_rn_f32(
    a: Float32, b: Float32, c: Float32, *, loc=None, ip=None
) -> Float32:
    """Explicit IEEE round-to-nearest-even FMA ``fma.rn.f32(a, b, c)``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _sigmoid_exact(value: Float32) -> Float32:
    return div_rn_f32(Float32(1.0), Float32(1.0) + cute.math.exp(-value, fastmath=False))


@cute.jit
def _block_sum_f32(value: Float32, reduction: cute.Tensor) -> Float32:
    return block_reduce(
        warp_reduce(value, _add_f32),
        _add_f32,
        reduction,
        Float32(0.0),
    )


@cute.jit
def _e8m0_from_amax_exact(amax: Float32) -> tuple[Uint32, Float32]:
    """Bit-exact dynamic 1x32 MXFP8 E8M0 scale matching ``families.nemochonk.ops`` & vLLM ``wide_residual.py:88-95``."""
    amax_div = amax * Float32(1.0 / _FP8_MAX)
    bits = _f32_as_u32(amax_div)
    exponent = (bits >> Uint32(23)) & Uint32(0xFF)
    mantissa = bits & Uint32(0x7FFFFF)
    round_up = (mantissa != Uint32(0)) & (
        (exponent != Uint32(0)) | (mantissa > Uint32(0x400000))
    )
    e8m0 = exponent + Uint32(cutlass.select_(round_up, Uint32(1), Uint32(0)))
    e8m0 = Uint32(cutlass.select_(e8m0 > Uint32(254), Uint32(254), e8m0))
    inv_scale = Float32(
        cutlass.select_(
            e8m0 == Uint32(0),
            Float32(0.0),
            u32_as_f32((Uint32(254) - e8m0) << Uint32(23)),
        )
    )
    return e8m0, inv_scale


@cute.jit
def _swizzle_sf_offset(row: Int64, group: Int32, k_tiles: Int64) -> Int64:
    """Blackwell 128x4 MMA swizzled scale offset (matches `mxfp8_rows.py` & `wide_residual.py`)."""
    g64 = group.to(Int64)
    row32 = row % Int64(32)
    row4 = (row % Int64(128)) // Int64(32)
    tile_m = row // Int64(128)
    k4 = g64 % Int64(4)
    tile_k = g64 // Int64(4)
    return (
        tile_m * (k_tiles * Int64(512))
        + tile_k * Int64(512)
        + row32 * Int64(16)
        + row4 * Int64(4)
        + k4
    )


class _WideResidualWriteKernel:
    """Standalone 128-bit vectorized CuTe DSL kernel for `wide_residual_write`."""

    def __init__(
        self,
        streams: int,
        hidden_size: int,
        has_extra_update: bool,
    ) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.has_extra_update = bool(has_extra_update)
        self.packed = (self.hidden_size % _PACK) == 0
        self.packs = self.hidden_size // _PACK if self.packed else self.hidden_size
        self.iters = (self.packs + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        streams_ptr: cute.Pointer,
        update_ptr: cute.Pointer,
        extra_update_ptr: cute.Pointer,
        write_logit_ptr: cute.Pointer,
        retention_logit_ptr: cute.Pointer,
        new_streams_ptr: cute.Pointer,
        max_forget: Float32,
        rows: Int32,
        streams_row_stride_elems: Int64,
        update_row_stride_elems: Int64,
        extra_update_row_stride_elems: Int64,
        new_streams_row_stride_elems: Int64,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        self.kernel(
            streams_ptr,
            update_ptr,
            extra_update_ptr,
            write_logit_ptr,
            retention_logit_ptr,
            new_streams_ptr,
            max_forget,
            rows,
            streams_row_stride_elems,
            update_row_stride_elems,
            extra_update_row_stride_elems,
            new_streams_row_stride_elems,
            live_rows_ptr,
        ).launch(
            grid=(rows, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        streams_ptr: cute.Pointer,
        update_ptr: cute.Pointer,
        extra_update_ptr: cute.Pointer,
        write_logit_ptr: cute.Pointer,
        retention_logit_ptr: cute.Pointer,
        new_streams_ptr: cute.Pointer,
        max_forget: Float32,
        rows: Int32,
        streams_row_stride_elems: Int64,
        update_row_stride_elems: Int64,
        extra_update_row_stride_elems: Int64,
        new_streams_row_stride_elems: Int64,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        row_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        row = Int32(row_u)
        tid = Int32(tid_u)
        live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
        if row < live:
            row64 = row.to(Int64)
            write_s = cute.make_rmem_tensor((self.streams,), Float32)
            ret_s = cute.make_rmem_tensor((self.streams,), Float32)
            for s in cutlass.range_constexpr(self.streams):
                wl = Float32(write_logit_ptr[s])
                rl = Float32(retention_logit_ptr[s])
                write_s[s] = _sigmoid_exact(wl) * Float32(2.0)
                ret_s[s] = _fma_rn_f32(_sigmoid_exact(-rl), -max_forget, Float32(1.0))

            if cutlass.const_expr(self.packed):
                streams_base = Int64(streams_ptr.toint()) + row64 * streams_row_stride_elems * Int64(2)
                new_streams_base = Int64(new_streams_ptr.toint()) + row64 * new_streams_row_stride_elems * Int64(2)
                update_base = Int64(update_ptr.toint()) + row64 * update_row_stride_elems * Int64(2)
                extra_base = Int64(extra_update_ptr.toint()) + row64 * extra_update_row_stride_elems * Int64(2)
                stream_stride_bytes = Int64(self.hidden_size * 2)

                for it in cutlass.range_constexpr(self.iters):
                    pack = tid + Int32(it * _THREADS)
                    if cutlass.const_expr(self.packs % _THREADS == 0) or (pack < Int32(self.packs)):
                        byte_off = pack.to(Int64) * Int64(16)
                        u_words = ld_global_v4_u32(update_base + byte_off)
                        u_vals = cute.make_rmem_tensor((8,), Float32)
                        if cutlass.const_expr(self.has_extra_update):
                            e_words = ld_global_v4_u32(extra_base + byte_off)
                            for w in cutlass.range_constexpr(4):
                                u0, u1 = bfloat2_to_float2_scaled(u_words[w], Float32(1.0))
                                e0, e1 = bfloat2_to_float2_scaled(e_words[w], Float32(1.0))
                                # Keep update + extra_update in FP32 (vLLM wide_residual.py:165-173).
                                u_vals[w * 2] = u0 + e0
                                u_vals[w * 2 + 1] = u1 + e1
                        else:
                            for w in cutlass.range_constexpr(4):
                                u0, u1 = bfloat2_to_float2_scaled(u_words[w], Float32(1.0))
                                u_vals[w * 2] = u0
                                u_vals[w * 2 + 1] = u1

                        for s in cutlass.range_constexpr(self.streams):
                            s_off = Int64(s) * stream_stride_bytes + byte_off
                            x_words = ld_global_v4_u32(streams_base + s_off)
                            out_words = cute.make_rmem_tensor((4,), Uint32)
                            ws = write_s[s]
                            rs = ret_s[s]
                            for w in cutlass.range_constexpr(4):
                                x0, x1 = bfloat2_to_float2_scaled(x_words[w], Float32(1.0))
                                out_words[w] = pack_f32x2_to_bfloat2_rn(
                                    _fma_rn_f32(u_vals[w * 2], ws, x0 * rs),
                                    _fma_rn_f32(u_vals[w * 2 + 1], ws, x1 * rs),
                                )
                            st_global_v4_u32(
                                new_streams_base + s_off,
                                out_words[0],
                                out_words[1],
                                out_words[2],
                                out_words[3],
                            )
            else:
                streams_base_e = row64 * streams_row_stride_elems
                new_streams_base_e = row64 * new_streams_row_stride_elems
                update_base_e = row64 * update_row_stride_elems
                extra_base_e = row64 * extra_update_row_stride_elems
                for it in cutlass.range_constexpr(self.iters):
                    col = tid + Int32(it * _THREADS)
                    if col < Int32(self.hidden_size):
                        col64 = col.to(Int64)
                        upd = Float32(update_ptr[update_base_e + col64])
                        if cutlass.const_expr(self.has_extra_update):
                            upd = upd + Float32(extra_update_ptr[extra_base_e + col64])
                        for s in cutlass.range_constexpr(self.streams):
                            s_e = Int64(s * self.hidden_size) + col64
                            x = Float32(streams_ptr[streams_base_e + s_e])
                            new_streams_ptr[new_streams_base_e + s_e] = BFloat16(
                                _fma_rn_f32(upd, write_s[s], x * ret_s[s])
                            )


class _WideResidualFusedKernel:
    """Pure CuTe DSL fused `[write (+extra_update)] -> read1_norm [+MXFP8] -> [read2_norm [+MXFP8]]`."""

    def __init__(
        self,
        *,
        streams: int,
        hidden_size: int,
        do_write: bool,
        has_extra_update: bool,
        dual_read: bool,
        store_normed: bool,
        quantize: bool,
        store_scale_rows: bool,
        store_scale_mma: bool,
        store_normed2: bool,
        quantize2: bool,
        store_scale_rows2: bool,
        store_scale_mma2: bool,
    ) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.do_write = bool(do_write)
        self.has_extra_update = bool(do_write and has_extra_update)
        self.dual_read = bool(dual_read)
        self.store_normed = bool(store_normed)
        self.quantize = bool(quantize)
        self.store_scale_rows = bool(quantize and store_scale_rows)
        self.store_scale_mma = bool(quantize and store_scale_mma)
        self.store_normed2 = bool(dual_read and store_normed2)
        self.quantize2 = bool(dual_read and quantize2)
        self.store_scale_rows2 = bool(dual_read and quantize2 and store_scale_rows2)
        self.store_scale_mma2 = bool(dual_read and quantize2 and store_scale_mma2)
        self.needs_mma_pad = self.store_scale_mma or self.store_scale_mma2
        self.packed = (self.hidden_size % _PACK) == 0
        if (self.quantize or self.quantize2) and (self.hidden_size % 128 != 0):
            raise ValueError("MXFP8 activation quantization requires hidden_size % 128 == 0")
        self.packs = self.hidden_size // _PACK if self.packed else self.hidden_size
        self.iters = (self.packs + _THREADS - 1) // _THREADS
        self.groups = self.hidden_size // 32
        self.k_tiles = (self.groups + 3) // 4

    @cute.jit
    def __call__(
        self,
        streams_ptr: cute.Pointer,
        read_logit_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        q_ptr: cute.Pointer,
        scale_rows_ptr: cute.Pointer,
        scale_mma_ptr: cute.Pointer,
        read_logit2_ptr: cute.Pointer,
        weight2_ptr: cute.Pointer,
        out2_ptr: cute.Pointer,
        q2_ptr: cute.Pointer,
        scale_rows2_ptr: cute.Pointer,
        scale_mma2_ptr: cute.Pointer,
        update_ptr: cute.Pointer,
        extra_update_ptr: cute.Pointer,
        write_logit_ptr: cute.Pointer,
        retention_logit_ptr: cute.Pointer,
        new_streams_ptr: cute.Pointer,
        eps: Float32,
        eps2: Float32,
        max_forget: Float32,
        rows: Int32,
        grid_rows: Int32,
        streams_row_stride_elems: Int64,
        out_row_stride_elems: Int64,
        out2_row_stride_elems: Int64,
        update_row_stride_elems: Int64,
        extra_update_row_stride_elems: Int64,
        new_streams_row_stride_elems: Int64,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        self.kernel(
            streams_ptr,
            read_logit_ptr,
            weight_ptr,
            out_ptr,
            q_ptr,
            scale_rows_ptr,
            scale_mma_ptr,
            read_logit2_ptr,
            weight2_ptr,
            out2_ptr,
            q2_ptr,
            scale_rows2_ptr,
            scale_mma2_ptr,
            update_ptr,
            extra_update_ptr,
            write_logit_ptr,
            retention_logit_ptr,
            new_streams_ptr,
            eps,
            eps2,
            max_forget,
            rows,
            streams_row_stride_elems,
            out_row_stride_elems,
            out2_row_stride_elems,
            update_row_stride_elems,
            extra_update_row_stride_elems,
            new_streams_row_stride_elems,
            live_rows_ptr,
        ).launch(
            grid=(grid_rows, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _emit_packed_branch(
        self,
        *,
        row64: Int64,
        tid: Int32,
        rounded: cute.Tensor,
        inv_rms: Float32,
        weight_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        out_row_stride_elems: Int64,
        q_ptr: cute.Pointer,
        scale_rows_ptr: cute.Pointer,
        scale_mma_ptr: cute.Pointer,
        store_normed: cutlass.Constexpr,
        quantize: cutlass.Constexpr,
        store_scale_rows: cutlass.Constexpr,
        store_scale_mma: cutlass.Constexpr,
    ) -> None:
        weight_base = Int64(weight_ptr.toint())
        out_base = Int64(out_ptr.toint()) + row64 * out_row_stride_elems * Int64(2)
        q_base = Int64(q_ptr.toint()) + row64 * Int64(self.hidden_size)
        sr_base = Int64(scale_rows_ptr.toint()) + row64 * Int64(self.groups)
        smma_base = Int64(scale_mma_ptr.toint())
        sub_lane = tid & Int32(3)

        for it in cutlass.range_constexpr(self.iters):
            pack = tid + Int32(it * _THREADS)
            in_bounds = pack < Int32(self.packs)
            normed_vals = cute.make_rmem_tensor((8,), Float32)
            out_words = cute.make_rmem_tensor((4,), Uint32)
            for e in cutlass.range_constexpr(8):
                normed_vals[e] = Float32(0.0)
            if cutlass.const_expr(self.packs % _THREADS == 0) or in_bounds:
                byte_off = pack.to(Int64) * Int64(16)
                w_words = ld_global_v4_u32(weight_base + byte_off)
                for w in cutlass.range_constexpr(4):
                    w0, w1 = bfloat2_to_float2_scaled(w_words[w], Float32(1.0))
                    o0 = rounded[it, w * 2] * inv_rms * w0
                    o1 = rounded[it, w * 2 + 1] * inv_rms * w1
                    pair = pack_f32x2_to_bfloat2_rn(o0, o1)
                    out_words[w] = pair
                    if cutlass.const_expr(quantize):
                        q0, q1 = bfloat2_to_float2_scaled(pair, Float32(1.0))
                        normed_vals[w * 2] = q0
                        normed_vals[w * 2 + 1] = q1
                if cutlass.const_expr(store_normed):
                    st_global_v4_u32(
                        out_base + byte_off,
                        out_words[0],
                        out_words[1],
                        out_words[2],
                        out_words[3],
                    )
            if cutlass.const_expr(quantize):
                amax = fabs_f32(normed_vals[0])
                for e in cutlass.range_constexpr(1, 8):
                    amax = fmax_f32(amax, fabs_f32(normed_vals[e]))
                amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                if cutlass.const_expr(self.packs % _THREADS == 0) or in_bounds:
                    e8m0, inv_scale = _e8m0_from_amax_exact(amax)
                    q_lo = cvt_f32x4_to_e4m3x4(
                        normed_vals[0] * inv_scale,
                        normed_vals[1] * inv_scale,
                        normed_vals[2] * inv_scale,
                        normed_vals[3] * inv_scale,
                    )
                    q_hi = cvt_f32x4_to_e4m3x4(
                        normed_vals[4] * inv_scale,
                        normed_vals[5] * inv_scale,
                        normed_vals[6] * inv_scale,
                        normed_vals[7] * inv_scale,
                    )
                    st_global_v2_u32(q_base + pack.to(Int64) * Int64(8), q_lo, q_hi)
                    if sub_lane == Int32(0):
                        group = pack >> Int32(2)
                        s_u8 = Uint8(e8m0)
                        if cutlass.const_expr(store_scale_rows):
                            st_global_u8(sr_base + group.to(Int64), s_u8)
                        if cutlass.const_expr(store_scale_mma):
                            sf_off = _swizzle_sf_offset(row64, group, Int64(self.k_tiles))
                            st_global_u8(smma_base + sf_off, s_u8)

    @cute.kernel
    def kernel(
        self,
        streams_ptr: cute.Pointer,
        read_logit_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        q_ptr: cute.Pointer,
        scale_rows_ptr: cute.Pointer,
        scale_mma_ptr: cute.Pointer,
        read_logit2_ptr: cute.Pointer,
        weight2_ptr: cute.Pointer,
        out2_ptr: cute.Pointer,
        q2_ptr: cute.Pointer,
        scale_rows2_ptr: cute.Pointer,
        scale_mma2_ptr: cute.Pointer,
        update_ptr: cute.Pointer,
        extra_update_ptr: cute.Pointer,
        write_logit_ptr: cute.Pointer,
        retention_logit_ptr: cute.Pointer,
        new_streams_ptr: cute.Pointer,
        eps: Float32,
        eps2: Float32,
        max_forget: Float32,
        rows: Int32,
        streams_row_stride_elems: Int64,
        out_row_stride_elems: Int64,
        out2_row_stride_elems: Int64,
        update_row_stride_elems: Int64,
        extra_update_row_stride_elems: Int64,
        new_streams_row_stride_elems: Int64,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        row_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        row = Int32(row_u)
        tid = Int32(tid_u)
        live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
        row64 = row.to(Int64)

        allocator = cutlass.memory.SmemAllocator()
        reduction1 = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, _WARPS)),
            byte_alignment=16,
        )
        inv_smem = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((2,)),
            byte_alignment=16,
        )
        reduction2 = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, _WARPS)),
            byte_alignment=16,
        )

        if row >= live:
            if cutlass.const_expr(self.needs_mma_pad):
                padded_live = ((live + Int32(127)) // Int32(128)) * Int32(128)
                if row < padded_live:
                    smma1_base = Int64(scale_mma_ptr.toint())
                    smma2_base = Int64(scale_mma2_ptr.toint())
                    g_iters = (self.groups + _THREADS - 1) // _THREADS
                    for gi in cutlass.range_constexpr(g_iters):
                        g = tid + Int32(gi * _THREADS)
                        if g < Int32(self.groups):
                            sf_off = _swizzle_sf_offset(row64, g, Int64(self.k_tiles))
                            if cutlass.const_expr(self.store_scale_mma):
                                st_global_u8(smma1_base + sf_off, Uint8(0))
                            if cutlass.const_expr(self.store_scale_mma2):
                                st_global_u8(smma2_base + sf_off, Uint8(0))
        else:
            factors1 = cute.make_rmem_tensor((self.streams,), Float32)
            factors2 = cute.make_rmem_tensor((self.streams,), Float32)
            write_s = cute.make_rmem_tensor((self.streams,), Float32)
            ret_s = cute.make_rmem_tensor((self.streams,), Float32)
            for s in cutlass.range_constexpr(self.streams):
                factors1[s] = Float32(BFloat16(_sigmoid_exact(Float32(read_logit_ptr[s]))))
                if cutlass.const_expr(self.dual_read):
                    factors2[s] = Float32(BFloat16(_sigmoid_exact(Float32(read_logit2_ptr[s]))))
                if cutlass.const_expr(self.do_write):
                    wl = Float32(write_logit_ptr[s])
                    rl = Float32(retention_logit_ptr[s])
                    write_s[s] = _sigmoid_exact(wl) * Float32(2.0)
                    ret_s[s] = _fma_rn_f32(_sigmoid_exact(-rl), -max_forget, Float32(1.0))

            if cutlass.const_expr(self.packed):
                streams_base = Int64(streams_ptr.toint()) + row64 * streams_row_stride_elems * Int64(2)
                new_streams_base = Int64(new_streams_ptr.toint()) + row64 * new_streams_row_stride_elems * Int64(2)
                update_base = Int64(update_ptr.toint()) + row64 * update_row_stride_elems * Int64(2)
                extra_base = Int64(extra_update_ptr.toint()) + row64 * extra_update_row_stride_elems * Int64(2)
                stream_stride_bytes = Int64(self.hidden_size * 2)

                rounded1 = cute.make_rmem_tensor((self.iters, _PACK), Float32)
                rounded2 = cute.make_rmem_tensor(
                    (self.iters if self.dual_read else 1, _PACK), Float32
                )
                sq_sum1 = Float32(0.0)
                sq_sum2 = Float32(0.0)

                for it in cutlass.range_constexpr(self.iters):
                    pack = tid + Int32(it * _THREADS)
                    in_bounds = pack < Int32(self.packs)
                    for e in cutlass.range_constexpr(_PACK):
                        rounded1[it, e] = Float32(0.0)
                        if cutlass.const_expr(self.dual_read):
                            rounded2[it, e] = Float32(0.0)
                    if cutlass.const_expr(self.packs % _THREADS == 0) or in_bounds:
                        byte_off = pack.to(Int64) * Int64(16)
                        u_vals = cute.make_rmem_tensor((8,), Float32)
                        if cutlass.const_expr(self.do_write):
                            u_words = ld_global_v4_u32(update_base + byte_off)
                            if cutlass.const_expr(self.has_extra_update):
                                e_words = ld_global_v4_u32(extra_base + byte_off)
                                for w in cutlass.range_constexpr(4):
                                    u0, u1 = bfloat2_to_float2_scaled(u_words[w], Float32(1.0))
                                    e0, e1 = bfloat2_to_float2_scaled(e_words[w], Float32(1.0))
                                    # Keep update + extra_update in FP32 (vLLM wide_residual.py:165-173).
                                    u_vals[w * 2] = u0 + e0
                                    u_vals[w * 2 + 1] = u1 + e1
                            else:
                                for w in cutlass.range_constexpr(4):
                                    u0, u1 = bfloat2_to_float2_scaled(u_words[w], Float32(1.0))
                                    u_vals[w * 2] = u0
                                    u_vals[w * 2 + 1] = u1

                        mix1 = cute.make_rmem_tensor((8,), Float32)
                        mix2 = cute.make_rmem_tensor((8,), Float32)
                        for e in cutlass.range_constexpr(8):
                            mix1[e] = Float32(0.0)
                            if cutlass.const_expr(self.dual_read):
                                mix2[e] = Float32(0.0)

                        for s in cutlass.range_constexpr(self.streams):
                            s_off = Int64(s) * stream_stride_bytes + byte_off
                            x_words = ld_global_v4_u32(streams_base + s_off)
                            f1 = factors1[s]
                            f2 = factors2[s] if cutlass.const_expr(self.dual_read) else Float32(0.0)
                            if cutlass.const_expr(self.do_write):
                                out_words = cute.make_rmem_tensor((4,), Uint32)
                                ws = write_s[s]
                                rs = ret_s[s]
                                for w in cutlass.range_constexpr(4):
                                    x0, x1 = bfloat2_to_float2_scaled(x_words[w], Float32(1.0))
                                    nx_pair = pack_f32x2_to_bfloat2_rn(
                                        _fma_rn_f32(u_vals[w * 2], ws, x0 * rs),
                                        _fma_rn_f32(u_vals[w * 2 + 1], ws, x1 * rs),
                                    )
                                    out_words[w] = nx_pair
                                    nx0, nx1 = bfloat2_to_float2_scaled(nx_pair, Float32(1.0))
                                    mix1[w * 2] = _fma_rn_f32(f1, nx0, mix1[w * 2])
                                    mix1[w * 2 + 1] = _fma_rn_f32(f1, nx1, mix1[w * 2 + 1])
                                    if cutlass.const_expr(self.dual_read):
                                        mix2[w * 2] = _fma_rn_f32(f2, nx0, mix2[w * 2])
                                        mix2[w * 2 + 1] = _fma_rn_f32(f2, nx1, mix2[w * 2 + 1])
                                st_global_v4_u32(
                                    new_streams_base + s_off,
                                    out_words[0],
                                    out_words[1],
                                    out_words[2],
                                    out_words[3],
                                )
                            else:
                                for w in cutlass.range_constexpr(4):
                                    x0, x1 = bfloat2_to_float2_scaled(x_words[w], Float32(1.0))
                                    mix1[w * 2] = _fma_rn_f32(f1, x0, mix1[w * 2])
                                    mix1[w * 2 + 1] = _fma_rn_f32(f1, x1, mix1[w * 2 + 1])
                                    if cutlass.const_expr(self.dual_read):
                                        mix2[w * 2] = _fma_rn_f32(f2, x0, mix2[w * 2])
                                        mix2[w * 2 + 1] = _fma_rn_f32(f2, x1, mix2[w * 2 + 1])

                        # Mandatory BF16 rounding point BEFORE FP32 RMSNorm.
                        for w in cutlass.range_constexpr(4):
                            p1 = pack_f32x2_to_bfloat2_rn(mix1[w * 2], mix1[w * 2 + 1])
                            r10, r11 = bfloat2_to_float2_scaled(p1, Float32(1.0))
                            rounded1[it, w * 2] = r10
                            rounded1[it, w * 2 + 1] = r11
                            sq_sum1 += r10 * r10 + r11 * r11
                            if cutlass.const_expr(self.dual_read):
                                p2 = pack_f32x2_to_bfloat2_rn(mix2[w * 2], mix2[w * 2 + 1])
                                r20, r21 = bfloat2_to_float2_scaled(p2, Float32(1.0))
                                rounded2[it, w * 2] = r20
                                rounded2[it, w * 2 + 1] = r21
                                sq_sum2 += r20 * r20 + r21 * r21

                total1 = _block_sum_f32(sq_sum1, reduction1)
                total2 = Float32(0.0)
                if cutlass.const_expr(self.dual_read):
                    total2 = _block_sum_f32(sq_sum2, reduction2)
                if tid == Int32(0):
                    inv_smem[0] = cute.math.rsqrt(
                        div_rn_f32(total1, Float32(self.hidden_size)) + eps, fastmath=False
                    )
                    if cutlass.const_expr(self.dual_read):
                        inv_smem[1] = cute.math.rsqrt(
                            div_rn_f32(total2, Float32(self.hidden_size)) + eps2, fastmath=False
                        )
                cute.arch.sync_threads()
                inv1 = Float32(inv_smem[0])
                inv2 = Float32(inv_smem[1]) if cutlass.const_expr(self.dual_read) else Float32(0.0)

                self._emit_packed_branch(
                    row64=row64,
                    tid=tid,
                    rounded=rounded1,
                    inv_rms=inv1,
                    weight_ptr=weight_ptr,
                    out_ptr=out_ptr,
                    out_row_stride_elems=out_row_stride_elems,
                    q_ptr=q_ptr,
                    scale_rows_ptr=scale_rows_ptr,
                    scale_mma_ptr=scale_mma_ptr,
                    store_normed=self.store_normed,
                    quantize=self.quantize,
                    store_scale_rows=self.store_scale_rows,
                    store_scale_mma=self.store_scale_mma,
                )
                if cutlass.const_expr(self.dual_read):
                    self._emit_packed_branch(
                        row64=row64,
                        tid=tid,
                        rounded=rounded2,
                        inv_rms=inv2,
                        weight_ptr=weight2_ptr,
                        out_ptr=out2_ptr,
                        out_row_stride_elems=out2_row_stride_elems,
                        q_ptr=q2_ptr,
                        scale_rows_ptr=scale_rows2_ptr,
                        scale_mma_ptr=scale_mma2_ptr,
                        store_normed=self.store_normed2,
                        quantize=self.quantize2,
                        store_scale_rows=self.store_scale_rows2,
                        store_scale_mma=self.store_scale_mma2,
                    )
            else:
                streams_base_e = row64 * streams_row_stride_elems
                new_streams_base_e = row64 * new_streams_row_stride_elems
                update_base_e = row64 * update_row_stride_elems
                extra_base_e = row64 * extra_update_row_stride_elems
                out_base_e = row64 * out_row_stride_elems
                out2_base_e = row64 * out2_row_stride_elems

                rounded1 = cute.make_rmem_tensor((self.iters,), Float32)
                rounded2 = cute.make_rmem_tensor((self.iters if self.dual_read else 1,), Float32)
                sq_sum1 = Float32(0.0)
                sq_sum2 = Float32(0.0)
                for it in cutlass.range_constexpr(self.iters):
                    col = tid + Int32(it * _THREADS)
                    r1 = Float32(0.0)
                    r2 = Float32(0.0)
                    if col < Int32(self.hidden_size):
                        col64 = col.to(Int64)
                        upd = Float32(0.0)
                        if cutlass.const_expr(self.do_write):
                            upd = Float32(update_ptr[update_base_e + col64])
                            if cutlass.const_expr(self.has_extra_update):
                                upd = upd + Float32(extra_update_ptr[extra_base_e + col64])
                        m1 = Float32(0.0)
                        m2 = Float32(0.0)
                        for s in cutlass.range_constexpr(self.streams):
                            s_e = Int64(s * self.hidden_size) + col64
                            x = Float32(streams_ptr[streams_base_e + s_e])
                            if cutlass.const_expr(self.do_write):
                                nx = BFloat16(_fma_rn_f32(upd, write_s[s], x * ret_s[s]))
                                new_streams_ptr[new_streams_base_e + s_e] = nx
                                x = Float32(nx)
                            m1 = _fma_rn_f32(factors1[s], x, m1)
                            if cutlass.const_expr(self.dual_read):
                                m2 = _fma_rn_f32(factors2[s], x, m2)
                        r1 = Float32(BFloat16(m1))
                        if cutlass.const_expr(self.dual_read):
                            r2 = Float32(BFloat16(m2))
                    rounded1[it] = r1
                    sq_sum1 += r1 * r1
                    if cutlass.const_expr(self.dual_read):
                        rounded2[it] = r2
                        sq_sum2 += r2 * r2

                total1 = _block_sum_f32(sq_sum1, reduction1)
                total2 = Float32(0.0)
                if cutlass.const_expr(self.dual_read):
                    total2 = _block_sum_f32(sq_sum2, reduction2)
                if tid == Int32(0):
                    inv_smem[0] = cute.math.rsqrt(
                        div_rn_f32(total1, Float32(self.hidden_size)) + eps, fastmath=False
                    )
                    if cutlass.const_expr(self.dual_read):
                        inv_smem[1] = cute.math.rsqrt(
                            div_rn_f32(total2, Float32(self.hidden_size)) + eps2, fastmath=False
                        )
                cute.arch.sync_threads()
                inv1 = Float32(inv_smem[0])
                inv2 = Float32(inv_smem[1]) if cutlass.const_expr(self.dual_read) else Float32(0.0)
                for it in cutlass.range_constexpr(self.iters):
                    col = tid + Int32(it * _THREADS)
                    if col < Int32(self.hidden_size):
                        col64 = col.to(Int64)
                        if cutlass.const_expr(self.store_normed):
                            out_ptr[out_base_e + col64] = BFloat16(
                                rounded1[it] * inv1 * Float32(weight_ptr[col64])
                            )
                        if cutlass.const_expr(self.dual_read and self.store_normed2):
                            out2_ptr[out2_base_e + col64] = BFloat16(
                                rounded2[it] * inv2 * Float32(weight2_ptr[col64])
                            )


def _pointer(tensor: torch.Tensor) -> cute.Pointer:
    return make_ptr(
        _POINTER_DTYPES[tensor.dtype],
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16 if (tensor.data_ptr() % 16 == 0) else tensor.element_size(),
    )


def _fake_pointer(dtype: torch.dtype = torch.bfloat16) -> cute.Pointer:
    return make_ptr(
        _POINTER_DTYPES[dtype],
        16,
        cute.AddressSpace.gmem,
        assumed_align=16 if dtype in (torch.bfloat16, torch.float32) else 1,
    )


def _device_index(device: torch.device | int) -> int:
    if isinstance(device, int):
        return device
    return torch.cuda.current_device() if device.index is None else int(device.index)


def compile_write(
    *,
    streams: int,
    hidden_size: int,
    logit_dtype: torch.dtype,
    has_extra_update: bool,
    device: torch.device | int,
    has_live_rows: bool = False,
) -> Callable[..., None]:
    ordinal = _device_index(device)
    key = (
        "write",
        ordinal,
        int(streams),
        int(hidden_size),
        str(logit_dtype),
        bool(has_extra_update),
        bool(has_live_rows),
    )
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(ordinal):
            entry = _WideResidualWriteKernel(streams, hidden_size, has_extra_update)
            raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
            args: list[object] = [
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.bfloat16),
                _fake_pointer(logit_dtype),
                _fake_pointer(logit_dtype),
                _fake_pointer(torch.bfloat16),
                Float32(0.1),
                Int32(1),
                Int64(streams * hidden_size),
                Int64(hidden_size),
                Int64(hidden_size),
                Int64(streams * hidden_size),
                current_cuda_stream(),
            ]
            if has_live_rows:
                args.append(_fake_pointer(torch.int32))
            compiled = compile_cute(
                entry,
                *args,
                compile_spec=KernelCompileSpec.from_key("norm.wide_residual.write", 3, key),
            )
            _CACHE[key] = compiled
            return compiled


def compile_fused(
    *,
    streams: int,
    hidden_size: int,
    logit_dtype: torch.dtype,
    do_write: bool,
    has_extra_update: bool,
    dual_read: bool,
    store_normed: bool,
    quantize: bool,
    store_scale_rows: bool,
    store_scale_mma: bool,
    store_normed2: bool,
    quantize2: bool,
    store_scale_rows2: bool,
    store_scale_mma2: bool,
    device: torch.device | int,
    has_live_rows: bool = False,
) -> Callable[..., None]:
    ordinal = _device_index(device)
    key = (
        "fused",
        ordinal,
        int(streams),
        int(hidden_size),
        str(logit_dtype),
        bool(do_write),
        bool(do_write and has_extra_update),
        bool(dual_read),
        bool(store_normed),
        bool(quantize),
        bool(quantize and store_scale_rows),
        bool(quantize and store_scale_mma),
        bool(dual_read and store_normed2),
        bool(dual_read and quantize2),
        bool(dual_read and quantize2 and store_scale_rows2),
        bool(dual_read and quantize2 and store_scale_mma2),
        bool(has_live_rows),
    )
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(ordinal):
            entry = _WideResidualFusedKernel(
                streams=streams,
                hidden_size=hidden_size,
                do_write=do_write,
                has_extra_update=has_extra_update,
                dual_read=dual_read,
                store_normed=store_normed,
                quantize=quantize,
                store_scale_rows=store_scale_rows,
                store_scale_mma=store_scale_mma,
                store_normed2=store_normed2,
                quantize2=quantize2,
                store_scale_rows2=store_scale_rows2,
                store_scale_mma2=store_scale_mma2,
            )
            raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
            args: list[object] = [
                _fake_pointer(torch.bfloat16),  # streams
                _fake_pointer(logit_dtype),  # read_logit
                _fake_pointer(torch.bfloat16),  # weight
                _fake_pointer(torch.bfloat16),  # out
                _fake_pointer(torch.float8_e4m3fn),  # q
                _fake_pointer(torch.uint8),  # scale_rows
                _fake_pointer(torch.uint8),  # scale_mma
                _fake_pointer(logit_dtype),  # read_logit2
                _fake_pointer(torch.bfloat16),  # weight2
                _fake_pointer(torch.bfloat16),  # out2
                _fake_pointer(torch.float8_e4m3fn),  # q2
                _fake_pointer(torch.uint8),  # scale_rows2
                _fake_pointer(torch.uint8),  # scale_mma2
                _fake_pointer(torch.bfloat16),  # update
                _fake_pointer(torch.bfloat16),  # extra_update
                _fake_pointer(logit_dtype),  # write_logit
                _fake_pointer(logit_dtype),  # retention_logit
                _fake_pointer(torch.bfloat16),  # new_streams
                Float32(1.0e-5),  # eps
                Float32(1.0e-5),  # eps2
                Float32(0.1),  # max_forget
                Int32(1),  # rows
                Int32(1),  # grid_rows
                Int64(streams * hidden_size),
                Int64(hidden_size),
                Int64(hidden_size),
                Int64(hidden_size),
                Int64(hidden_size),
                Int64(streams * hidden_size),
                current_cuda_stream(),
            ]
            if has_live_rows:
                args.append(_fake_pointer(torch.int32))
            compiled = compile_cute(
                entry,
                *args,
                compile_spec=KernelCompileSpec.from_key("norm.wide_residual.fused", 3, key),
            )
            _CACHE[key] = compiled
            return compiled


def run_write_compiled(
    compiled: Callable[..., None],
    *,
    streams: torch.Tensor,
    update: torch.Tensor,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    new_streams: torch.Tensor,
    max_forget: float,
    live_rows: torch.Tensor | None = None,
) -> None:
    rows = int(streams.shape[0])
    if rows == 0:
        return
    extra = update if extra_update is None else extra_update
    args: list[object] = [
        _pointer(streams),
        _pointer(update),
        _pointer(extra),
        _pointer(write_logit),
        _pointer(retention_logit),
        _pointer(new_streams),
        float(max_forget),
        rows,
        int(streams.stride(0)),
        int(update.stride(0)),
        int(extra.stride(0)),
        int(new_streams.stride(0)),
        current_cuda_stream(),
    ]
    if live_rows is not None:
        args.append(_pointer(live_rows))
    run_compiled(compiled, tuple(args))


def run_fused_compiled(
    compiled: Callable[..., None],
    *,
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None,
    q: torch.Tensor | None,
    scale_rows: torch.Tensor | None,
    scale_mma: torch.Tensor | None,
    eps: float,
    read_logit2: torch.Tensor | None = None,
    weight2: torch.Tensor | None = None,
    out2: torch.Tensor | None = None,
    q2: torch.Tensor | None = None,
    scale_rows2: torch.Tensor | None = None,
    scale_mma2: torch.Tensor | None = None,
    eps2: float = 0.0,
    update: torch.Tensor | None = None,
    extra_update: torch.Tensor | None = None,
    write_logit: torch.Tensor | None = None,
    retention_logit: torch.Tensor | None = None,
    new_streams: torch.Tensor | None = None,
    max_forget: float = 0.0,
    live_rows: torch.Tensor | None = None,
) -> None:
    rows = int(streams.shape[0])
    if rows == 0:
        return
    needs_mma_pad = (scale_mma is not None) or (scale_mma2 is not None)
    grid_rows = ((rows + 127) // 128) * 128 if needs_mma_pad else rows

    out_t = streams if out is None else out
    q_p = _fake_pointer(torch.float8_e4m3fn) if q is None else _pointer(q)
    sr_p = _fake_pointer(torch.uint8) if scale_rows is None else _pointer(scale_rows)
    smma_p = _fake_pointer(torch.uint8) if scale_mma is None else _pointer(scale_mma)

    rl2_t = read_logit if read_logit2 is None else read_logit2
    w2_t = weight if weight2 is None else weight2
    out2_t = out_t if out2 is None else out2
    q2_p = _fake_pointer(torch.float8_e4m3fn) if q2 is None else _pointer(q2)
    sr2_p = _fake_pointer(torch.uint8) if scale_rows2 is None else _pointer(scale_rows2)
    smma2_p = _fake_pointer(torch.uint8) if scale_mma2 is None else _pointer(scale_mma2)

    upd_t = streams if update is None else update
    ext_t = upd_t if extra_update is None else extra_update
    wl_t = read_logit if write_logit is None else write_logit
    retl_t = read_logit if retention_logit is None else retention_logit
    ns_t = streams if new_streams is None else new_streams

    args: list[object] = [
        _pointer(streams),
        _pointer(read_logit),
        _pointer(weight),
        _pointer(out_t),
        q_p,
        sr_p,
        smma_p,
        _pointer(rl2_t),
        _pointer(w2_t),
        _pointer(out2_t),
        q2_p,
        sr2_p,
        smma2_p,
        _pointer(upd_t),
        _pointer(ext_t),
        _pointer(wl_t),
        _pointer(retl_t),
        _pointer(ns_t),
        float(eps),
        float(eps2),
        float(max_forget),
        rows,
        grid_rows,
        int(streams.stride(0)),
        int(out_t.stride(0)),
        int(out2_t.stride(0)),
        int(upd_t.stride(0)),
        int(ext_t.stride(0)),
        int(ns_t.stride(0)),
        current_cuda_stream(),
    ]
    if live_rows is not None:
        args.append(_pointer(live_rows))
    run_compiled(compiled, tuple(args))


def clear_caches() -> None:
    with _LOCK:
        _CACHE.clear()
        _WARMED.clear()


__all__ = [
    "clear_caches",
    "compile_fused",
    "compile_write",
    "run_fused_compiled",
    "run_write_compiled",
]
