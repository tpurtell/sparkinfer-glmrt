"""Pure CuTe DSL NoPE FP8 DSA indexer prep kernels (LayerNorm, Q quant+scale, K norm+quant+write).

Matches Mistral 5 NemoChonk (`indexer.py` & `families.nemochonk.ops`):
- Pure NoPE (`rope_dim=0`), `head_dim=128`, `num_q_heads=4` (Nano) / `8` (Flash)
- Exact FP32 LayerNorm (`eps=1e-6`) with BF16 rounding before FP8 quant
- Upward power-of-two FP32 scales (`ceil_pow2(max(amax, amax_floor) / 448.0)`)
- Planar paged `132 B/tok` cache layout `[num_pages, page_size * 132]` uint8
  with 64-bit `Int64` page-stride addressing.
"""

from __future__ import annotations

import math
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
    fabs_f32,
    fmax_f32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2_rn,
    st_global_f32,
    st_global_u32,
    st_global_v4_u32,
    u32_as_f32,
    warp_reduce,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils import current_cuda_stream, make_ptr

_INDEX_HEAD_DIM = 128
_FP8_E4M3_MAX = 448.0
DEFAULT_NOPE_Q_AMAX_FLOOR = 1e-10
DEFAULT_NOPE_K_AMAX_FLOOR = 1e-10
_LN_THREADS = 256
_LN_WARPS = _LN_THREADS // 32
_LN_PACK = 8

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
    torch.int64: Int64,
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


@cute.jit
def _pow2_scale_up(amax: Float32, amax_floor: Float32) -> tuple[Float32, Float32]:
    clamped = fmax_f32(amax, amax_floor)
    raw = clamped / Float32(_FP8_E4M3_MAX)
    bits = (_f32_as_u32(raw) + Uint32(0x7FFFFF)) & Uint32(0x7F800000)
    scale = u32_as_f32(bits)
    inv_scale = Float32(
        cutlass.select_(
            scale == Float32(0.0), Float32(0.0), Float32(1.0) / scale
        )
    )
    return scale, inv_scale


class _LayerNormBf16Kernel:
    """Vectorized 1-CTA-per-row CuTe DSL FP32 LayerNorm -> BF16 (`q_input_norm`)."""

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = int(hidden_size)
        self.packed = (self.hidden_size % _LN_PACK) == 0
        self.packs = self.hidden_size // _LN_PACK if self.packed else self.hidden_size
        self.iters = (self.packs + _LN_THREADS - 1) // _LN_THREADS

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        eps: Float32,
        rows: Int32,
        x_row_stride_elems: Int64,
        out_row_stride_elems: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            x_ptr, w_ptr, b_ptr, out_ptr, eps, x_row_stride_elems, out_row_stride_elems
        ).launch(
            grid=(rows, 1, 1),
            block=(_LN_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        eps: Float32,
        x_row_stride_elems: Int64,
        out_row_stride_elems: Int64,
    ) -> None:
        row_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        row64 = Int32(row_u).to(Int64)
        tid = Int32(tid_u)

        allocator = cutlass.memory.SmemAllocator()
        red_sum = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((1, _LN_WARPS)), byte_alignment=16
        )
        red_var = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((1, _LN_WARPS)), byte_alignment=16
        )
        stats = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((2,)), byte_alignment=16
        )

        inv_d = Float32(1.0 / float(self.hidden_size))
        if cutlass.const_expr(self.packed):
            x_base = Int64(x_ptr.toint()) + row64 * x_row_stride_elems * Int64(2)
            out_base = Int64(out_ptr.toint()) + row64 * out_row_stride_elems * Int64(2)
            w_base = Int64(w_ptr.toint())
            b_base = Int64(b_ptr.toint())
            vals = cute.make_rmem_tensor((self.iters, _LN_PACK), Float32)
            s_acc = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * _LN_THREADS)
                for e in cutlass.range_constexpr(_LN_PACK):
                    vals[it, e] = Float32(0.0)
                if cutlass.const_expr(self.packs % _LN_THREADS == 0) or (
                    pack < Int32(self.packs)
                ):
                    xw = ld_global_v4_u32(x_base + pack.to(Int64) * Int64(16))
                    for w in cutlass.range_constexpr(4):
                        v0, v1 = bfloat2_to_float2_scaled(xw[w], Float32(1.0))
                        vals[it, w * 2] = v0
                        vals[it, w * 2 + 1] = v1
                        s_acc += v0 + v1
            mean_total = block_reduce(
                warp_reduce(s_acc, _add_f32), _add_f32, red_sum, Float32(0.0)
            )
            if tid == Int32(0):
                stats[0] = mean_total * inv_d
            cute.arch.sync_threads()
            mean = Float32(stats[0])

            v_acc = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * _LN_THREADS)
                if cutlass.const_expr(self.packs % _LN_THREADS == 0) or (
                    pack < Int32(self.packs)
                ):
                    for e in cutlass.range_constexpr(_LN_PACK):
                        diff = vals[it, e] - mean
                        vals[it, e] = diff
                        v_acc += diff * diff
            var_total = block_reduce(
                warp_reduce(v_acc, _add_f32), _add_f32, red_var, Float32(0.0)
            )
            if tid == Int32(0):
                stats[1] = cute.math.rsqrt(var_total * inv_d + eps, fastmath=False)
            cute.arch.sync_threads()
            rstd = Float32(stats[1])

            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * _LN_THREADS)
                if cutlass.const_expr(self.packs % _LN_THREADS == 0) or (
                    pack < Int32(self.packs)
                ):
                    off = pack.to(Int64) * Int64(16)
                    ww = ld_global_v4_u32(w_base + off)
                    bw = ld_global_v4_u32(b_base + off)
                    ow = cute.make_rmem_tensor((4,), Uint32)
                    for w in cutlass.range_constexpr(4):
                        w0, w1 = bfloat2_to_float2_scaled(ww[w], Float32(1.0))
                        b0, b1 = bfloat2_to_float2_scaled(bw[w], Float32(1.0))
                        ow[w] = pack_f32x2_to_bfloat2_rn(
                            vals[it, w * 2] * rstd * w0 + b0,
                            vals[it, w * 2 + 1] * rstd * w1 + b1,
                        )
                    st_global_v4_u32(out_base + off, ow[0], ow[1], ow[2], ow[3])
        else:
            x_base_e = row64 * x_row_stride_elems
            out_base_e = row64 * out_row_stride_elems
            vals = cute.make_rmem_tensor((self.iters,), Float32)
            s_acc = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                col = tid + Int32(it * _LN_THREADS)
                v = Float32(0.0)
                if col < Int32(self.hidden_size):
                    v = Float32(x_ptr[x_base_e + col.to(Int64)])
                vals[it] = v
                s_acc += v
            mean_total = block_reduce(
                warp_reduce(s_acc, _add_f32), _add_f32, red_sum, Float32(0.0)
            )
            if tid == Int32(0):
                stats[0] = mean_total * inv_d
            cute.arch.sync_threads()
            mean = Float32(stats[0])
            v_acc = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                col = tid + Int32(it * _LN_THREADS)
                if col < Int32(self.hidden_size):
                    diff = vals[it] - mean
                    vals[it] = diff
                    v_acc += diff * diff
            var_total = block_reduce(
                warp_reduce(v_acc, _add_f32), _add_f32, red_var, Float32(0.0)
            )
            if tid == Int32(0):
                stats[1] = cute.math.rsqrt(var_total * inv_d + eps, fastmath=False)
            cute.arch.sync_threads()
            rstd = Float32(stats[1])
            for it in cutlass.range_constexpr(self.iters):
                col = tid + Int32(it * _LN_THREADS)
                if col < Int32(self.hidden_size):
                    col64 = col.to(Int64)
                    out_ptr[out_base_e + col64] = BFloat16(
                        vals[it] * rstd * Float32(w_ptr[col64]) + Float32(b_ptr[col64])
                    )


class _NopeQuantizeQKernel:
    """CuTe DSL per-(token, head) upward-pow2 E4M3 quant for NoPE Q [T, H, 128] + weight scaling."""

    def __init__(self, num_heads: int) -> None:
        self.num_heads = int(num_heads)

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        weights_ptr: cute.Pointer,
        q_fp8_ptr: cute.Pointer,
        weights_out_ptr: cute.Pointer,
        weights_scale: Float32,
        amax_floor: Float32,
        rows: Int32,
        q_row_stride_bytes: Int64,
        q_head_stride_bytes: Int64,
        weights_row_stride_elems: Int64,
        q_fp8_row_stride_bytes: Int64,
        weights_out_row_stride_elems: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            q_ptr,
            weights_ptr,
            q_fp8_ptr,
            weights_out_ptr,
            weights_scale,
            amax_floor,
            q_row_stride_bytes,
            q_head_stride_bytes,
            weights_row_stride_elems,
            q_fp8_row_stride_bytes,
            weights_out_row_stride_elems,
        ).launch(
            grid=(rows, self.num_heads, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_ptr: cute.Pointer,
        weights_ptr: cute.Pointer,
        q_fp8_ptr: cute.Pointer,
        weights_out_ptr: cute.Pointer,
        weights_scale: Float32,
        amax_floor: Float32,
        q_row_stride_bytes: Int64,
        q_head_stride_bytes: Int64,
        weights_row_stride_elems: Int64,
        q_fp8_row_stride_bytes: Int64,
        weights_out_row_stride_elems: Int64,
    ) -> None:
        row_u, head_u, _ = cute.arch.block_idx()
        lane_u, _, _ = cute.arch.thread_idx()
        row64 = Int32(row_u).to(Int64)
        head64 = Int32(head_u).to(Int64)
        lane = Int32(lane_u)

        src = (
            Int64(q_ptr.toint())
            + row64 * q_row_stride_bytes
            + head64 * q_head_stride_bytes
            + lane.to(Int64) * Int64(8)
        )
        w0, w1 = ld_global_v2_u32(src)
        x0, x1 = bfloat2_to_float2_scaled(w0, Float32(1.0))
        x2, x3 = bfloat2_to_float2_scaled(w1, Float32(1.0))

        amax = fmax_f32(
            fmax_f32(fabs_f32(x0), fabs_f32(x1)),
            fmax_f32(fabs_f32(x2), fabs_f32(x3)),
        )
        for shift in cutlass.range_constexpr(5):
            amax = fmax_f32(
                amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
            )
        q_scale, q_inv = _pow2_scale_up(amax, amax_floor)
        packed = cvt_f32x4_to_e4m3x4(
            x0 * q_inv, x1 * q_inv, x2 * q_inv, x3 * q_inv
        )
        dst = (
            Int64(q_fp8_ptr.toint())
            + row64 * q_fp8_row_stride_bytes
            + head64 * Int64(_INDEX_HEAD_DIM)
            + lane.to(Int64) * Int64(4)
        )
        st_global_u32(dst, packed)
        if lane == Int32(0):
            w_val = Float32(weights_ptr[row64 * weights_row_stride_elems + head64])
            weights_out_ptr[row64 * weights_out_row_stride_elems + head64] = (
                w_val * q_scale * weights_scale
            )


class _NopeLayerNormQuantizeWriteIndexKKernel:
    """Fused K LayerNorm (eps=1e-6, BF16 round) + FP8 quant + planar paged 132B cache write (Int64 offsets)."""

    def __init__(self, page_size: int) -> None:
        self.page_size = int(page_size)

    @cute.jit
    def __call__(
        self,
        k_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        cache_ptr: cute.Pointer,
        slot_mapping_ptr: cute.Pointer,
        eps: Float32,
        amax_floor: Float32,
        rows: Int32,
        k_row_stride_bytes: Int64,
        cache_page_stride_bytes: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            k_ptr,
            w_ptr,
            b_ptr,
            cache_ptr,
            slot_mapping_ptr,
            eps,
            amax_floor,
            k_row_stride_bytes,
            cache_page_stride_bytes,
        ).launch(
            grid=(rows, 1, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        k_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        cache_ptr: cute.Pointer,
        slot_mapping_ptr: cute.Pointer,
        eps: Float32,
        amax_floor: Float32,
        k_row_stride_bytes: Int64,
        cache_page_stride_bytes: Int64,
    ) -> None:
        row_u, _, _ = cute.arch.block_idx()
        lane_u, _, _ = cute.arch.thread_idx()
        row = Int32(row_u)
        lane = Int32(lane_u)
        slot64 = slot_mapping_ptr[row].to(Int64)
        if slot64 >= Int64(0):
            row64 = row.to(Int64)
            lane_off_b = lane.to(Int64) * Int64(8)
            kw0, kw1 = ld_global_v2_u32(
                Int64(k_ptr.toint()) + row64 * k_row_stride_bytes + lane_off_b
            )
            x0, x1 = bfloat2_to_float2_scaled(kw0, Float32(1.0))
            x2, x3 = bfloat2_to_float2_scaled(kw1, Float32(1.0))

            s_sum = x0 + x1 + x2 + x3
            for shift in cutlass.range_constexpr(5):
                s_sum += cute.arch.shuffle_sync_bfly(s_sum, offset=1 << shift)
            mean = s_sum * Float32(1.0 / float(_INDEX_HEAD_DIM))

            d0 = x0 - mean
            d1 = x1 - mean
            d2 = x2 - mean
            d3 = x3 - mean
            v_sum = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
            for shift in cutlass.range_constexpr(5):
                v_sum += cute.arch.shuffle_sync_bfly(v_sum, offset=1 << shift)
            rstd = cute.math.rsqrt(
                v_sum * Float32(1.0 / float(_INDEX_HEAD_DIM)) + eps, fastmath=False
            )

            ww0, ww1 = ld_global_v2_u32(Int64(w_ptr.toint()) + lane_off_b)
            bw0, bw1 = ld_global_v2_u32(Int64(b_ptr.toint()) + lane_off_b)
            w0, w1 = bfloat2_to_float2_scaled(ww0, Float32(1.0))
            w2, w3 = bfloat2_to_float2_scaled(ww1, Float32(1.0))
            b0, b1 = bfloat2_to_float2_scaled(bw0, Float32(1.0))
            b2, b3 = bfloat2_to_float2_scaled(bw1, Float32(1.0))

            # Match `ops.py:322, 756` & `indexer.py:345`: round LayerNorm output to BF16 before FP8 quant.
            n01 = pack_f32x2_to_bfloat2_rn(d0 * rstd * w0 + b0, d1 * rstd * w1 + b1)
            n23 = pack_f32x2_to_bfloat2_rn(d2 * rstd * w2 + b2, d3 * rstd * w3 + b3)
            y0, y1 = bfloat2_to_float2_scaled(n01, Float32(1.0))
            y2, y3 = bfloat2_to_float2_scaled(n23, Float32(1.0))

            amax = fmax_f32(
                fmax_f32(fabs_f32(y0), fabs_f32(y1)),
                fmax_f32(fabs_f32(y2), fabs_f32(y3)),
            )
            for shift in cutlass.range_constexpr(5):
                amax = fmax_f32(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
                )
            k_scale, k_inv = _pow2_scale_up(amax, amax_floor)
            packed = cvt_f32x4_to_e4m3x4(
                y0 * k_inv, y1 * k_inv, y2 * k_inv, y3 * k_inv
            )

            # Planar page layout: [page_size * 128 B E4M3 data | page_size * 4 B FP32 scales].
            page_id = slot64 // Int64(self.page_size)
            slot_in_page = slot64 - page_id * Int64(self.page_size)
            page_base = Int64(cache_ptr.toint()) + page_id * cache_page_stride_bytes
            data_addr = (
                page_base
                + slot_in_page * Int64(_INDEX_HEAD_DIM)
                + lane.to(Int64) * Int64(4)
            )
            st_global_u32(data_addr, packed)
            if lane == Int32(0):
                scale_addr = (
                    page_base
                    + Int64(self.page_size * _INDEX_HEAD_DIM)
                    + slot_in_page * Int64(4)
                )
                st_global_f32(scale_addr, k_scale)


def _pointer(tensor: torch.Tensor, *, as_bytes: bool = False) -> cute.Pointer:
    dtype = Uint8 if as_bytes else _POINTER_DTYPES[tensor.dtype]
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16 if (tensor.data_ptr() % 16 == 0) else tensor.element_size(),
    )


def _fake_pointer(dtype: torch.dtype) -> cute.Pointer:
    return make_ptr(
        _POINTER_DTYPES[dtype],
        16,
        cute.AddressSpace.gmem,
        assumed_align=16 if dtype in (torch.bfloat16, torch.float32, torch.int64) else 4,
    )


def _device_index(device: torch.device | int) -> int:
    if isinstance(device, int):
        return device
    return torch.cuda.current_device() if device.index is None else int(device.index)


def _compile_layernorm(hidden_size: int, device: torch.device) -> Callable[..., None]:
    ordinal = _device_index(device)
    key = ("layernorm_bf16", ordinal, int(hidden_size))
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(ordinal):
            entry = _LayerNormBf16Kernel(hidden_size)
            raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
            compiled = compile_cute(
                entry,
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.bfloat16),
                Float32(1e-6),
                Int32(1),
                Int64(hidden_size),
                Int64(hidden_size),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.dsa_indexer.layernorm_bf16", 2, key
                ),
            )
            _CACHE[key] = compiled
            return compiled


def _compile_nope_q(
    num_heads: int, weights_dtype: torch.dtype, device: torch.device
) -> Callable[..., None]:
    ordinal = _device_index(device)
    key = ("nope_q_fp8", ordinal, int(num_heads), str(weights_dtype))
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(ordinal):
            entry = _NopeQuantizeQKernel(num_heads)
            raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
            compiled = compile_cute(
                entry,
                _fake_pointer(torch.bfloat16),
                _fake_pointer(weights_dtype),
                _fake_pointer(torch.uint8),
                _fake_pointer(torch.float32),
                Float32(1.0),
                Float32(0.0),
                Int32(1),
                Int64(num_heads * _INDEX_HEAD_DIM * 2),
                Int64(_INDEX_HEAD_DIM * 2),
                Int64(num_heads),
                Int64(num_heads * _INDEX_HEAD_DIM),
                Int64(num_heads),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.dsa_indexer.nope_q_fp8", 1, key
                ),
            )
            _CACHE[key] = compiled
            return compiled


def _compile_nope_k_write(
    page_size: int, slot_dtype: torch.dtype, device: torch.device
) -> Callable[..., None]:
    ordinal = _device_index(device)
    key = ("nope_k_fp8_write", ordinal, int(page_size), str(slot_dtype))
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(ordinal):
            entry = _NopeLayerNormQuantizeWriteIndexKKernel(page_size)
            raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
            compiled = compile_cute(
                entry,
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.uint8),
                _fake_pointer(slot_dtype),
                Float32(1e-6),
                Float32(0.0),
                Int32(1),
                Int64(_INDEX_HEAD_DIM * 2),
                Int64(page_size * (_INDEX_HEAD_DIM + 4)),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.dsa_indexer.nope_k_fp8_write", 2, key
                ),
            )
            _CACHE[key] = compiled
            return compiled


def _require_ptr_align(tensor: torch.Tensor, *, name: str, align_bytes: int) -> None:
    if tensor.data_ptr() % align_bytes != 0:
        raise ValueError(
            f"{name} requires {align_bytes}-byte aligned data_ptr, got ptr={tensor.data_ptr():#x}"
        )


def _require_stride_align(tensor: torch.Tensor, dim: int, *, name: str, align_bytes: int) -> None:
    stride_bytes = int(tensor.stride(dim)) * tensor.element_size()
    if stride_bytes % align_bytes != 0:
        raise ValueError(
            f"{name} stride({dim}) requires {align_bytes}-byte alignment, "
            f"got stride={tensor.stride()}, elem_bytes={tensor.element_size()}"
        )


def warm_nope_prep(
    *,
    hidden_size: int | None = None,
    num_heads: int | None = None,
    weights_dtype: torch.dtype = torch.bfloat16,
    page_size: int | None = 64,
    slot_dtype: torch.dtype = torch.int32,
    device: torch.device | str | int | None = None,
) -> None:
    """Precompile NoPE DSA indexer prep kernels ahead of frozen kernel resolution / CUDA graph capture."""
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else (torch.device("cuda", device) if isinstance(device, int) else torch.device(device))
    )
    if hidden_size is not None:
        if int(hidden_size) <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        _compile_layernorm(int(hidden_size), dev)
    if num_heads is not None:
        if int(num_heads) <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if weights_dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"weights_dtype must be bfloat16 or float32, got {weights_dtype}")
        _compile_nope_q(int(num_heads), weights_dtype, dev)
    if page_size is not None:
        if int(page_size) <= 0:
            raise ValueError(f"page_size must be positive, got {page_size}")
        if slot_dtype not in (torch.int32, torch.int64):
            raise TypeError(f"slot_dtype must be int32 or int64, got {slot_dtype}")
        _compile_nope_k_write(int(page_size), slot_dtype, dev)


def layernorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """CuTe DSL FP32 LayerNorm -> BF16 for `[T, D]` inputs.

    Compiles lazily on first `(hidden_size, device)` use; call ``warm_nope_prep(hidden_size=...)``
    ahead of ``kernel_resolution_guard("frozen")`` or CUDA graph capture.
    """
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2 or int(x.stride(1)) != 1:
        raise ValueError("x must be CUDA bfloat16 [T, D] with unit inner stride")
    rows, dim = int(x.shape[0]), int(x.shape[1])
    if weight.device != x.device or weight.shape != (dim,) or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError(f"weight must be contiguous bfloat16 ({dim},) on {x.device}")
    if bias.device != x.device or bias.shape != (dim,) or bias.dtype != torch.bfloat16 or not bias.is_contiguous():
        raise ValueError(f"bias must be contiguous bfloat16 ({dim},) on {x.device}")
    if out is None:
        out = torch.empty_like(x)
    if out.device != x.device or out.shape != (rows, dim) or out.dtype != torch.bfloat16 or int(out.stride(1)) != 1:
        raise ValueError(f"out must be bfloat16 {(rows, dim)} with unit inner stride on {x.device}")
    if dim % _LN_PACK == 0:
        _require_ptr_align(x, name="x", align_bytes=16)
        _require_stride_align(x, 0, name="x", align_bytes=16)
        _require_ptr_align(weight, name="weight", align_bytes=16)
        _require_ptr_align(bias, name="bias", align_bytes=16)
        _require_ptr_align(out, name="out", align_bytes=16)
        _require_stride_align(out, 0, name="out", align_bytes=16)
    if rows == 0:
        return out
    compiled = _compile_layernorm(dim, x.device)
    run_compiled(
        compiled,
        (
            _pointer(x),
            _pointer(weight),
            _pointer(bias),
            _pointer(out),
            float(eps),
            rows,
            int(x.stride(0)),
            int(out.stride(0)),
            current_cuda_stream(),
        ),
    )
    return out


def quantize_nope_q_fp8(
    query: torch.Tensor,
    weights: torch.Tensor,
    *,
    q_fp8: torch.Tensor | None = None,
    weights_out: torch.Tensor | None = None,
    weights_scale: float | None = None,
    amax_floor: float = DEFAULT_NOPE_Q_AMAX_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize NoPE indexer Q `[T, H, 128]` BF16 -> E4M3 and fold `(128 * H)^-0.5 * q_scale` into weights.

    Defaults ``amax_floor`` to ``1e-10`` matching vLLM ``DEFAULT_DSA_FP8_INDEXER_Q_AMAX_FLOOR``
    (``indexer.py:55``); integrations should pass ``dsa_fp8_indexer_q_amax_floor`` from model config.
    Compiles lazily on first `(num_heads, weights_dtype, device)` use; call
    ``warm_nope_prep(num_heads=..., weights_dtype=...)`` before frozen resolution / graph capture.
    """
    af = float(amax_floor)
    if not math.isfinite(af) or af < 0.0:
        raise ValueError(f"Expected finite non-negative amax_floor, got {amax_floor!r}")
    if not query.is_cuda or query.dtype != torch.bfloat16 or query.ndim != 3:
        raise ValueError("query must be CUDA bfloat16 [T, H, 128]")
    rows, num_heads, head_dim = map(int, query.shape)
    if head_dim != _INDEX_HEAD_DIM or int(query.stride(2)) != 1:
        raise ValueError(f"query must have head_dim={_INDEX_HEAD_DIM} with unit inner stride")
    _require_ptr_align(query, name="query", align_bytes=8)
    _require_stride_align(query, 0, name="query", align_bytes=8)
    _require_stride_align(query, 1, name="query", align_bytes=8)
    if weights.device != query.device or weights.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("weights must be bfloat16 or float32 on query device")
    if weights.ndim != 2 or tuple(weights.shape) != (rows, num_heads) or int(weights.stride(1)) != 1:
        raise ValueError(f"weights must be [T, H]={(rows, num_heads)} with unit inner stride")
    if q_fp8 is None:
        q_fp8 = torch.empty((rows, num_heads, head_dim), dtype=torch.float8_e4m3fn, device=query.device)
    if weights_out is None:
        weights_out = torch.empty((rows, num_heads), dtype=torch.float32, device=query.device)
    if q_fp8.device != query.device or tuple(q_fp8.shape) != (rows, num_heads, head_dim) or q_fp8.dtype != torch.float8_e4m3fn or not q_fp8.is_contiguous():
        raise ValueError(f"q_fp8 must be contiguous float8_e4m3fn {(rows, num_heads, head_dim)} on {query.device}")
    _require_ptr_align(q_fp8, name="q_fp8", align_bytes=4)
    _require_stride_align(q_fp8, 0, name="q_fp8", align_bytes=4)
    if weights_out.device != query.device or tuple(weights_out.shape) != (rows, num_heads) or weights_out.dtype != torch.float32 or int(weights_out.stride(1)) != 1:
        raise ValueError(f"weights_out must be float32 {(rows, num_heads)} with unit inner stride on {query.device}")
    if rows == 0:
        return q_fp8, weights_out

    scale = (
        1.0 / math.sqrt(float(_INDEX_HEAD_DIM * num_heads))
        if weights_scale is None
        else float(weights_scale)
    )
    compiled = _compile_nope_q(num_heads, weights.dtype, query.device)
    run_compiled(
        compiled,
        (
            _pointer(query),
            _pointer(weights),
            _pointer(q_fp8, as_bytes=True),
            _pointer(weights_out),
            scale,
            af,
            rows,
            int(query.stride(0)) * query.element_size(),
            int(query.stride(1)) * query.element_size(),
            int(weights.stride(0)),
            int(q_fp8.stride(0)),
            int(weights_out.stride(0)),
            current_cuda_stream(),
        ),
    )
    return q_fp8, weights_out


def layernorm_quantize_write_index_k_fp8(
    keys: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    *,
    index_k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    page_size: int = 64,
    eps: float = 1e-6,
    amax_floor: float = DEFAULT_NOPE_K_AMAX_FLOOR,
) -> torch.Tensor:
    """Fused K LayerNorm (`eps=1e-6`) + upward-pow2 E4M3 quant + planar paged 132B cache write.

    Defaults ``amax_floor`` to ``1e-10`` matching vLLM ``DEFAULT_DSA_FP8_INDEXER_K_AMAX_FLOOR``
    (``indexer.py:56``); integrations should pass ``dsa_fp8_indexer_k_amax_floor`` from model config.
    Compiles lazily on first `(page_size, slot_dtype, device)` use; call
    ``warm_nope_prep(page_size=..., slot_dtype=...)`` before frozen resolution / graph capture.
    """
    af = float(amax_floor)
    if not math.isfinite(af) or af < 0.0:
        raise ValueError(f"Expected finite non-negative amax_floor, got {amax_floor!r}")
    if not keys.is_cuda or keys.dtype != torch.bfloat16 or keys.ndim != 2:
        raise ValueError("keys must be CUDA bfloat16 [T, 128]")
    rows, dim = int(keys.shape[0]), int(keys.shape[1])
    if dim != _INDEX_HEAD_DIM or int(keys.stride(1)) != 1:
        raise ValueError(f"keys must have dim={_INDEX_HEAD_DIM} with unit inner stride")
    _require_ptr_align(keys, name="keys", align_bytes=8)
    _require_stride_align(keys, 0, name="keys", align_bytes=8)
    if norm_weight.device != keys.device or norm_weight.shape != (dim,) or norm_weight.dtype != torch.bfloat16 or not norm_weight.is_contiguous():
        raise ValueError(f"norm_weight must be contiguous bfloat16 ({dim},) on {keys.device}")
    if norm_bias.device != keys.device or norm_bias.shape != (dim,) or norm_bias.dtype != torch.bfloat16 or not norm_bias.is_contiguous():
        raise ValueError(f"norm_bias must be contiguous bfloat16 ({dim},) on {keys.device}")
    _require_ptr_align(norm_weight, name="norm_weight", align_bytes=8)
    _require_ptr_align(norm_bias, name="norm_bias", align_bytes=8)
    expected_width = int(page_size) * (_INDEX_HEAD_DIM + 4)
    if (
        index_k_cache.device != keys.device
        or index_k_cache.dtype != torch.uint8
        or index_k_cache.ndim != 2
        or int(index_k_cache.shape[1]) != expected_width
        or int(index_k_cache.stride(1)) != 1
    ):
        raise ValueError(
            f"index_k_cache must be uint8 [num_pages, {expected_width}] with unit inner stride"
        )
    _require_ptr_align(index_k_cache, name="index_k_cache", align_bytes=4)
    _require_stride_align(index_k_cache, 0, name="index_k_cache", align_bytes=4)
    if (
        slot_mapping.device != keys.device
        or slot_mapping.dtype not in (torch.int32, torch.int64)
        or tuple(slot_mapping.shape) != (rows,)
        or not slot_mapping.is_contiguous()
    ):
        raise ValueError(f"slot_mapping must be contiguous int32/int64 ({rows},)")
    if rows == 0:
        return index_k_cache

    compiled = _compile_nope_k_write(int(page_size), slot_mapping.dtype, keys.device)
    run_compiled(
        compiled,
        (
            _pointer(keys),
            _pointer(norm_weight),
            _pointer(norm_bias),
            _pointer(index_k_cache, as_bytes=True),
            _pointer(slot_mapping),
            float(eps),
            af,
            rows,
            int(keys.stride(0)) * keys.element_size(),
            int(index_k_cache.stride(0)),
            current_cuda_stream(),
        ),
    )
    return index_k_cache


def clear_nope_prep_caches() -> None:
    with _LOCK:
        _CACHE.clear()
        _WARMED.clear()


__all__ = [
    "DEFAULT_NOPE_K_AMAX_FLOOR",
    "DEFAULT_NOPE_Q_AMAX_FLOOR",
    "clear_nope_prep_caches",
    "layernorm_bf16",
    "layernorm_quantize_write_index_k_fp8",
    "quantize_nope_q_fp8",
    "warm_nope_prep",
]
