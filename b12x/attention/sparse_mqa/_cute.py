"""Pure CuTe DSL kernels for NoPE DSA Sparse MQA (BF16 1024B & native FP8 528B KV)."""

from __future__ import annotations

from collections.abc import Callable
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
from cutlass import (
    BFloat16,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    const_expr,
)
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warp, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.tensor_utils import LayoutEnum

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as compile_cute
from b12x._lib.compiler import run_compiled
from b12x._lib.intrinsics import (
    bfloat2_to_float2_scaled,
    cvt_f32x4_to_e4m3x4,
    fabs_f32,
    fmax_f32,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    ld_global_nc_v4_u32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.live_rows import exit_thread, load_live_rows
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.attention._shared.contiguous import layout_utils
from b12x.attention._shared.contiguous.forward import warp_mma_gemm
from b12x.attention._shared.contiguous.softmax import Softmax

HEAD_DIM = 256
HALF_DIM = 128
FP8_KV_ROW_BYTES = 528
BF16_KV_ROW_BYTES = 1024
_FP8_E4M3_MAX = 448.0
_LOG2_E = 1.4426950408889634

_LOCK = RLock()
_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_WARMED: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_CACHE, mirrors=(_WARMED,), lock=_LOCK)

_POINTER_DTYPES = {
    torch.bfloat16: BFloat16,
    torch.float32: Float32,
    torch.uint8: Uint8,
    torch.int32: Int32,
    torch.int64: Int64,
}


@dsl_user_op
def _f32_as_u32(value: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.bitcast(
            T.i32(), Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
        )
    )


@dsl_user_op
def _cp_async_load_128b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _WriteBf16KvCacheKernel:
    """CuTe DSL writer for paged `[K(256) | V(256)]` BF16 KV cache (1024 B/tok, Int64 offsets)."""

    def __init__(self, page_size: int) -> None:
        self.page_size = int(page_size)

    @cute.jit
    def __call__(
        self,
        key_ptr: cute.Pointer,
        value_ptr: cute.Pointer,
        kv_cache_ptr: cute.Pointer,
        slot_mapping_ptr: cute.Pointer,
        num_tokens: Int32,
        k_row_stride_bytes: Int64,
        v_row_stride_bytes: Int64,
        page_stride_bytes: Int64,
        row_stride_bytes: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            key_ptr,
            value_ptr,
            kv_cache_ptr,
            slot_mapping_ptr,
            k_row_stride_bytes,
            v_row_stride_bytes,
            page_stride_bytes,
            row_stride_bytes,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        key_ptr: cute.Pointer,
        value_ptr: cute.Pointer,
        kv_cache_ptr: cute.Pointer,
        slot_mapping_ptr: cute.Pointer,
        k_row_stride_bytes: Int64,
        v_row_stride_bytes: Int64,
        page_stride_bytes: Int64,
        row_stride_bytes: Int64,
    ) -> None:
        token_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        token = Int32(token_u)
        tid = Int32(tid_u)
        slot64 = slot_mapping_ptr[token].to(Int64)
        if slot64 >= Int64(0):
            page_id = slot64 // Int64(self.page_size)
            slot_in_page = slot64 - page_id * Int64(self.page_size)
            dst_row = (
                Int64(kv_cache_ptr.toint())
                + page_id * page_stride_bytes
                + slot_in_page * row_stride_bytes
            )
            token64 = token.to(Int64)
            if tid < Int32(32):
                off = tid.to(Int64) * Int64(16)
                w0, w1, w2, w3 = ld_global_v4_u32(
                    Int64(key_ptr.toint()) + token64 * k_row_stride_bytes + off
                )
                st_global_v4_u32(dst_row + off, w0, w1, w2, w3)
            else:
                off = (tid - Int32(32)).to(Int64) * Int64(16)
                w0, w1, w2, w3 = ld_global_v4_u32(
                    Int64(value_ptr.toint()) + token64 * v_row_stride_bytes + off
                )
                st_global_v4_u32(dst_row + Int64(512) + off, w0, w1, w2, w3)


class _WriteFp8KvCacheKernel:
    """CuTe DSL writer for 528-byte FP8 KV rows (`[K(256) | V(256) | 4 FP32 scales]`, Int64 offsets)."""

    def __init__(self, page_size: int) -> None:
        self.page_size = int(page_size)

    @cute.jit
    def __call__(
        self,
        key_ptr: cute.Pointer,
        value_ptr: cute.Pointer,
        kv_cache_ptr: cute.Pointer,
        slot_mapping_ptr: cute.Pointer,
        amax_floor: Float32,
        num_tokens: Int32,
        k_row_stride_bytes: Int64,
        v_row_stride_bytes: Int64,
        page_stride_bytes: Int64,
        row_stride_bytes: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            key_ptr,
            value_ptr,
            kv_cache_ptr,
            slot_mapping_ptr,
            amax_floor,
            k_row_stride_bytes,
            v_row_stride_bytes,
            page_stride_bytes,
            row_stride_bytes,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        key_ptr: cute.Pointer,
        value_ptr: cute.Pointer,
        kv_cache_ptr: cute.Pointer,
        slot_mapping_ptr: cute.Pointer,
        amax_floor: Float32,
        k_row_stride_bytes: Int64,
        v_row_stride_bytes: Int64,
        page_stride_bytes: Int64,
        row_stride_bytes: Int64,
    ) -> None:
        token_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        token = Int32(token_u)
        tid = Int32(tid_u)
        slot64 = slot_mapping_ptr[token].to(Int64)
        if slot64 >= Int64(0):
            page_id = slot64 // Int64(self.page_size)
            slot_in_page = slot64 - page_id * Int64(self.page_size)
            dst_row = (
                Int64(kv_cache_ptr.toint())
                + page_id * page_stride_bytes
                + slot_in_page * row_stride_bytes
            )
            token64 = token.to(Int64)
            warp_id = tid // Int32(32)  # 0=K0, 1=K1, 2=V0, 3=V1
            lane = tid % Int32(32)

            src_k = (
                Int64(key_ptr.toint())
                + token64 * k_row_stride_bytes
                + warp_id.to(Int64) * Int64(256)
            )
            src_v = (
                Int64(value_ptr.toint())
                + token64 * v_row_stride_bytes
                + (warp_id - Int32(2)).to(Int64) * Int64(256)
            )
            src_base = Int64(cutlass.select_(warp_id < Int32(2), src_k, src_v))
            w0, w1 = ld_global_v2_u32(src_base + lane.to(Int64) * Int64(8))
            x0, x1 = bfloat2_to_float2_scaled(w0, Float32(1.0))
            x2, x3 = bfloat2_to_float2_scaled(w1, Float32(1.0))

            amax = fmax_f32(
                fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                fmax_f32(fabs_f32(x2), fabs_f32(x3)),
            )
            for shift in cutlass.range_constexpr(5):
                amax = fmax_f32(
                    amax,
                    cute.arch.shuffle_sync_bfly(amax, offset=1 << shift),
                )
            amax = fmax_f32(amax, amax_floor)
            scale_raw = amax / Float32(_FP8_E4M3_MAX)
            scale_bits = (_f32_as_u32(scale_raw) + Uint32(0x7FFFFF)) & Uint32(
                0x7F800000
            )
            scale = u32_as_f32(scale_bits)
            inv_scale = Float32(
                cutlass.select_(
                    scale == Float32(0.0), Float32(0.0), Float32(1.0) / scale
                )
            )
            packed = cvt_f32x4_to_e4m3x4(
                x0 * inv_scale,
                x1 * inv_scale,
                x2 * inv_scale,
                x3 * inv_scale,
            )
            st_global_u32(
                dst_row + warp_id.to(Int64) * Int64(128) + lane.to(Int64) * Int64(4),
                packed,
            )
            if lane == Int32(0):
                st_global_f32(
                    dst_row + Int64(512) + warp_id.to(Int64) * Int64(4),
                    scale,
                )


class _SparseMqaForwardKernel:
    """Tensor Core CuTe DSL paged NoPE Sparse/Dense MQA (BF16 1024B & FP8 528B KV)."""

    def __init__(
        self,
        *,
        num_q_heads: int,
        page_size: int,
        is_fp8: bool,
        is_dense: bool,
        direct_output: bool,
        tile_n: int = 64,
        has_cache_seqlens: bool = True,
        store_lse: bool = False,
    ) -> None:
        self.num_q_heads = int(num_q_heads)
        self.page_size = int(page_size)
        self.is_fp8 = bool(is_fp8)
        self.is_dense = bool(is_dense)
        self.direct_output = bool(direct_output)
        self.tile_n = int(tile_n)
        self.has_cache_seqlens = bool(has_cache_seqlens)
        self.store_lse = bool(store_lse)

        if self.tile_n not in (32, 64):
            raise ValueError(f"tile_n must be 32 or 64, got {self.tile_n}")
        self.tile_m = 16 if self.num_q_heads <= 16 else 32
        self.head_groups = (self.num_q_heads + self.tile_m - 1) // self.tile_m
        self.qk_warps = self.tile_m // 16  # 1 for H<=16, 2 for H>16
        self.half_warps = self.qk_warps * 2  # 2 or 4 warps per 128-dim V half
        self.pv_warps = self.half_warps * 2  # 4 warps (128T) or 8 warps (256T)
        self.threads = self.pv_warps * 32

    def _tiled_mma_qk(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.qk_warps, 1, 1),
            permutation_mnk=(self.tile_m, self.tile_n, 16),
        )

    def _tiled_mma_pv_half(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.qk_warps, 2, 1),
            permutation_mnk=(self.tile_m, HALF_DIM, 16),
        )

    def _shared_layouts(
        self,
    ) -> tuple[
        cute.ComposedLayout,
        cute.ComposedLayout,
        cute.ComposedLayout,
    ]:
        half_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                BFloat16,
                HALF_DIM,
            ),
            BFloat16,
        )
        prob_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                BFloat16,
                self.tile_n,
            ),
            BFloat16,
        )
        q_half_layout = cute.tile_to_shape(
            half_atom, (self.tile_m, HALF_DIM), order=(0, 1)
        )
        kv_half_layout = cute.tile_to_shape(
            half_atom, (self.tile_n, HALF_DIM), order=(0, 1)
        )
        prob_layout = cute.tile_to_shape(
            prob_atom, (self.tile_m, self.tile_n), order=(0, 1)
        )
        return q_half_layout, kv_half_layout, prob_layout

    @cute.jit
    def _load_bf16_half_pair_async(
        self,
        kv_base_addr: Int64,
        shared_bases: cute.Tensor,
        dst0: cute.Tensor,
        dst1: cute.Tensor,
        src_offset0: cutlass.Constexpr,
        src_offset1: cutlass.Constexpr,
        worker_tid: Int32,
        worker_threads: cutlass.Constexpr,
    ) -> None:
        """Async 16B copy of two 128-element BF16 halves (`K0/K1` or `V0/V1`) into swizzled SMEM."""
        vecs_per_half: cutlass.Constexpr = HALF_DIM // 8  # 16 vectors of 16B
        total_vecs: cutlass.Constexpr = self.tile_n * vecs_per_half
        iters: cutlass.Constexpr = (total_vecs + worker_threads - 1) // worker_threads
        for it in cutlass.range_constexpr(iters):
            lin = worker_tid + Int32(it * worker_threads)
            if const_expr(total_vecs % worker_threads == 0) or (lin < Int32(total_vecs)):
                tok = lin // Int32(vecs_per_half)
                vec = lin - tok * Int32(vecs_per_half)
                dim = vec * Int32(8)
                dim_bytes = vec.to(Int64) * Int64(16)
                row_off = Int64(shared_bases[tok])
                valid = row_off >= Int64(0)
                safe_off = Int64(cutlass.select_(valid, row_off, Int64(0)))
                src_bytes = Int32(cutlass.select_(valid, Int32(16), Int32(0)))
                smem0 = shared_ptr_to_u32(
                    dst0.iterator + cute.crd2idx((tok, dim), dst0.layout)
                )
                smem1 = shared_ptr_to_u32(
                    dst1.iterator + cute.crd2idx((tok, dim), dst1.layout)
                )
                _cp_async_load_128b_zfill(
                    smem0,
                    kv_base_addr + safe_off + Int64(src_offset0) + dim_bytes,
                    src_bytes,
                )
                _cp_async_load_128b_zfill(
                    smem1,
                    kv_base_addr + safe_off + Int64(src_offset1) + dim_bytes,
                    src_bytes,
                )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)

    @cute.jit
    def _load_fp8_half_pair_widen(
        self,
        kv_base_addr: Int64,
        shared_bases: cute.Tensor,
        dst0: cute.Tensor,
        dst1: cute.Tensor,
        src_offset0: cutlass.Constexpr,
        src_offset1: cutlass.Constexpr,
        worker_tid: Int32,
        worker_threads: cutlass.Constexpr,
    ) -> None:
        """Load 16B E4M3 chunks and widen losslessly to BF16 into swizzled SMEM."""
        vecs_per_half: cutlass.Constexpr = HALF_DIM // 16  # 8 vectors of 16 FP8 bytes
        total_vecs: cutlass.Constexpr = self.tile_n * vecs_per_half
        iters: cutlass.Constexpr = (total_vecs + worker_threads - 1) // worker_threads
        for it in cutlass.range_constexpr(iters):
            lin = worker_tid + Int32(it * worker_threads)
            if const_expr(total_vecs % worker_threads == 0) or (lin < Int32(total_vecs)):
                tok = lin // Int32(vecs_per_half)
                vec = lin - tok * Int32(vecs_per_half)
                dim = vec * Int32(16)
                dim_bytes = vec.to(Int64) * Int64(16)
                row_off = Int64(shared_bases[tok])
                valid = row_off >= Int64(0)

                x0, x1, x2, x3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if valid:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(
                        kv_base_addr + row_off + Int64(src_offset0) + dim_bytes
                    )
                y00, y01 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x0)
                y10, y11 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x1)
                y20, y21 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x2)
                y30, y31 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x3)
                d0_a = shared_ptr_to_u32(
                    dst0.iterator + cute.crd2idx((tok, dim), dst0.layout)
                )
                d0_b = shared_ptr_to_u32(
                    dst0.iterator + cute.crd2idx((tok, dim + Int32(8)), dst0.layout)
                )
                st_shared_v4_u32(d0_a, y00, y01, y10, y11)
                st_shared_v4_u32(d0_b, y20, y21, y30, y31)

                z0, z1, z2, z3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if valid:
                    z0, z1, z2, z3 = ld_global_nc_v4_u32(
                        kv_base_addr + row_off + Int64(src_offset1) + dim_bytes
                    )
                v00, v01 = fp8x4_e4m3_to_bfloat2x2_native_sm120(z0)
                v10, v11 = fp8x4_e4m3_to_bfloat2x2_native_sm120(z1)
                v20, v21 = fp8x4_e4m3_to_bfloat2x2_native_sm120(z2)
                v30, v31 = fp8x4_e4m3_to_bfloat2x2_native_sm120(z3)
                d1_a = shared_ptr_to_u32(
                    dst1.iterator + cute.crd2idx((tok, dim), dst1.layout)
                )
                d1_b = shared_ptr_to_u32(
                    dst1.iterator + cute.crd2idx((tok, dim + Int32(8)), dst1.layout)
                )
                st_shared_v4_u32(d1_a, v00, v01, v10, v11)
                st_shared_v4_u32(d1_b, v20, v21, v30, v31)

    @cute.jit
    def __call__(
        self,
        query_ptr: cute.Pointer,
        kv_cache_ptr: cute.Pointer,
        block_table_ptr: cute.Pointer,
        request_ids_ptr: cute.Pointer,
        topk_indices_ptr: cute.Pointer,
        cache_seqlens_ptr: cute.Pointer,
        partial_output_ptr: cute.Pointer,
        partial_lse_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        lse_out_ptr: cute.Pointer,
        num_cache_pages: Int64,
        page_stride_bytes: Int64,
        row_stride_bytes: Int64,
        table_batch: Int64,
        table_width: Int64,
        q_row_stride_elems: Int64,
        out_row_stride_elems: Int64,
        topk_width: Int32,
        sm_scale: Float32,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        q_half_layout, kv_half_layout, prob_layout = self._shared_layouts()
        tiled_mma_qk = self._tiled_mma_qk()
        tiled_mma_pv_half = self._tiled_mma_pv_half()
        self.kernel(
            query_ptr,
            kv_cache_ptr,
            block_table_ptr,
            request_ids_ptr,
            topk_indices_ptr,
            cache_seqlens_ptr,
            partial_output_ptr,
            partial_lse_ptr,
            output_ptr,
            lse_out_ptr,
            num_cache_pages,
            page_stride_bytes,
            row_stride_bytes,
            table_batch,
            table_width,
            q_row_stride_elems,
            out_row_stride_elems,
            topk_width,
            sm_scale,
            rows,
            splits,
            q_half_layout,
            kv_half_layout,
            prob_layout,
            tiled_mma_qk,
            tiled_mma_pv_half,
            live_rows_ptr,
        ).launch(
            grid=(rows, self.head_groups, splits),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        query_ptr: cute.Pointer,
        kv_cache_ptr: cute.Pointer,
        block_table_ptr: cute.Pointer,
        request_ids_ptr: cute.Pointer,
        topk_indices_ptr: cute.Pointer,
        cache_seqlens_ptr: cute.Pointer,
        partial_output_ptr: cute.Pointer,
        partial_lse_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        lse_out_ptr: cute.Pointer,
        num_cache_pages: Int64,
        page_stride_bytes: Int64,
        row_stride_bytes: Int64,
        table_batch: Int64,
        table_width: Int64,
        q_row_stride_elems: Int64,
        out_row_stride_elems: Int64,
        topk_width: Int32,
        sm_scale: Float32,
        rows: Int32,
        splits: Int32,
        q_half_layout: cute.ComposedLayout,
        kv_half_layout: cute.ComposedLayout,
        prob_layout: cute.ComposedLayout,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv_half: cute.TiledMma,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        row_u, head_group_u, split_u = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        row = Int32(row_u)
        head_group = Int32(head_group_u)
        split = Int32(split_u)
        tid = Int32(tid_u)

        allocator = cutlass.memory.SmemAllocator()
        shared_q0 = allocator.allocate_tensor(
            element_type=BFloat16, layout=q_half_layout, byte_alignment=1024
        )
        shared_q1 = allocator.allocate_tensor(
            element_type=BFloat16, layout=q_half_layout, byte_alignment=1024
        )
        shared_k0 = allocator.allocate_tensor(
            element_type=BFloat16, layout=kv_half_layout, byte_alignment=1024
        )
        shared_k1 = allocator.allocate_tensor(
            element_type=BFloat16, layout=kv_half_layout, byte_alignment=1024
        )
        shared_v0 = allocator.allocate_tensor(
            element_type=BFloat16, layout=kv_half_layout, byte_alignment=1024
        )
        shared_v1 = allocator.allocate_tensor(
            element_type=BFloat16, layout=kv_half_layout, byte_alignment=1024
        )
        shared_prob0 = allocator.allocate_tensor(
            element_type=BFloat16, layout=prob_layout, byte_alignment=1024
        )
        if const_expr(self.is_fp8):
            shared_prob1 = allocator.allocate_tensor(
                element_type=BFloat16, layout=prob_layout, byte_alignment=1024
            )
            shared_scales = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((self.tile_n, 4), stride=(4, 1)),
                byte_alignment=16,
            )
        else:
            shared_prob1 = shared_prob0
            shared_scales = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((1, 4), stride=(4, 1)),
                byte_alignment=16,
            )
        shared_row_scale = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.tile_m,), stride=(1,)),
            byte_alignment=16,
        )
        shared_bases = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((self.tile_n,), stride=(1,)),
            byte_alignment=16,
        )
        shared_tile_valid = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((1,), stride=(1,)),
            byte_alignment=4,
        )

        live = rows
        if const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
            if row >= live:
                exit_thread()

        row64 = row.to(Int64)
        first_head = head_group * Int32(self.tile_m)
        kv_base_addr = Int64(kv_cache_ptr.toint())

        # Load Q [tile_m, 256] into shared_q0 [tile_m, 128] and shared_q1 [tile_m, 128].
        q_row_base = row64 * q_row_stride_elems
        q_elem = tid
        while q_elem < Int32(self.tile_m * HALF_DIM):
            m_local = q_elem // Int32(HALF_DIM)
            d_local = q_elem - m_local * Int32(HALF_DIM)
            q_head = first_head + m_local
            v0 = BFloat16(0.0)
            v1 = BFloat16(0.0)
            if q_head < Int32(self.num_q_heads):
                h_base = q_row_base + q_head.to(Int64) * Int64(HEAD_DIM)
                v0 = query_ptr[h_base + d_local.to(Int64)]
                v1 = query_ptr[h_base + Int64(HALF_DIM) + d_local.to(Int64)]
            shared_q0[m_local, d_local] = v0
            shared_q1[m_local, d_local] = v1
            q_elem += Int32(self.threads)
        cute.arch.sync_threads()

        # Partition MMA fragments and tiled SMEM copies.
        qk_tid = tid % Int32(self.qk_warps * 32)
        half_warp_threads: cutlass.Constexpr = self.half_warps * 32
        half_id = tid // Int32(half_warp_threads)  # 0 -> D[0:128], 1 -> D[128:256]
        half_tid = tid % Int32(half_warp_threads)

        thr_mma_qk = tiled_mma_qk.get_slice(qk_tid)
        thr_mma_pv = tiled_mma_pv_half.get_slice(half_tid)

        reg_q0 = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(shared_q0))
        reg_q1 = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(shared_q1))
        reg_k0 = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(shared_k0))
        reg_k1 = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(shared_k1))

        shared_v0_t = layout_utils.transpose_view(shared_v0)
        shared_v1_t = layout_utils.transpose_view(shared_v1)
        reg_p = thr_mma_pv.make_fragment_A(thr_mma_pv.partition_A(shared_prob0))
        reg_v = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(shared_v0_t))

        copy_atom_nt = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
        )
        copy_atom_tr = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16
        )
        copy_q = cute.make_tiled_copy_A(copy_atom_nt, tiled_mma_qk).get_slice(qk_tid)
        copy_k = cute.make_tiled_copy_B(copy_atom_nt, tiled_mma_qk).get_slice(qk_tid)
        copy_p = cute.make_tiled_copy_A(copy_atom_nt, tiled_mma_pv_half).get_slice(
            half_tid
        )
        copy_v = cute.make_tiled_copy_B(copy_atom_tr, tiled_mma_pv_half).get_slice(
            half_tid
        )

        src_q0 = copy_q.partition_S(shared_q0)
        src_q1 = copy_q.partition_S(shared_q1)
        src_k0 = copy_k.partition_S(shared_k0)
        src_k1 = copy_k.partition_S(shared_k1)
        src_p0 = copy_p.partition_S(shared_prob0)
        src_p1 = copy_p.partition_S(shared_prob1)
        src_v0 = copy_v.partition_S(shared_v0_t)
        src_v1 = copy_v.partition_S(shared_v1_t)

        # Preload Q halves into registers ONCE for all KV tiles.
        if tid < Int32(self.qk_warps * 32):
            rq0_view = copy_q.retile(reg_q0)
            rq1_view = copy_q.retile(reg_q1)
            for k_step in cutlass.range_constexpr(cute.size(src_q0.shape[2])):
                cute.copy(copy_q, src_q0[None, None, k_step], rq0_view[None, None, k_step])
                cute.copy(copy_q, src_q1[None, None, k_step], rq1_view[None, None, k_step])

        acc_out = cute.make_rmem_tensor(
            thr_mma_pv.partition_shape_C((self.tile_m, HALF_DIM)), Float32
        )
        acc_out.fill(0.0)

        score_layout = thr_mma_qk.partition_C(
            cute.make_identity_tensor((self.tile_m, self.tile_n))
        ).layout
        score_mn_layout = layout_utils.convert_layout_acc_mn(score_layout)
        softmax = Softmax.create(
            Float32(sm_scale * Float32(_LOG2_E)),
            cute.size(score_mn_layout.shape[0]),
            arch=120,
        )
        softmax.reset()

        req_id = request_ids_ptr[row].to(Int64)
        req_valid = (req_id >= Int64(0)) & (req_id < table_batch)
        table_row_base = req_id * table_width
        max_table_tokens = table_width * Int64(self.page_size)
        seqlen64 = max_table_tokens
        if const_expr(self.has_cache_seqlens):
            sl = cache_seqlens_ptr[row].to(Int64)
            seqlen64 = Int64(cutlass.select_(sl > Int64(0), sl, Int64(0)))
            seqlen64 = Int64(
                cutlass.select_(
                    seqlen64 < max_table_tokens, seqlen64, max_table_tokens
                )
            )

        if const_expr(self.is_dense):
            total_tokens = Int32(cutlass.select_(req_valid, seqlen64.to(Int32), Int32(0)))
            total_tiles = (total_tokens + Int32(self.tile_n - 1)) // Int32(self.tile_n)
        else:
            total_tiles = (topk_width + Int32(self.tile_n - 1)) // Int32(self.tile_n)

        tiles_per_split = (total_tiles + splits - Int32(1)) // splits
        tile_begin = split * tiles_per_split
        tile_end = tile_begin + tiles_per_split
        tile_end = Int32(cutlass.select_(tile_end < total_tiles, tile_end, total_tiles))
        tile_count_local = Int32(
            cutlass.select_(tile_end > tile_begin, tile_end - tile_begin, Int32(0))
        )

        topk_row_base = row64 * topk_width.to(Int64)
        v_worker_threads: cutlass.Constexpr = self.threads - self.qk_warps * 32

        for local_tile in cutlass.range(tile_count_local, unroll=1):
            tile_idx = tile_begin + local_tile
            if tid == Int32(0):
                shared_tile_valid[0] = Int32(0)
            cute.arch.sync_threads()

            if tid < Int32(self.tile_n):
                slot_col = tile_idx * Int32(self.tile_n) + tid
                byte_off = Int64(-1)
                if const_expr(self.is_dense):
                    pos64 = slot_col.to(Int64)
                    if req_valid & (pos64 < seqlen64):
                        page_col = pos64 // Int64(self.page_size)
                        slot_in_page = pos64 - page_col * Int64(self.page_size)
                        if page_col < table_width:
                            pid = block_table_ptr[table_row_base + page_col].to(Int64)
                            if (pid >= Int64(0)) & (pid < num_cache_pages):
                                byte_off = (
                                    pid * page_stride_bytes
                                    + slot_in_page * row_stride_bytes
                                )
                                shared_tile_valid[0] = Int32(1)
                else:
                    if req_valid & (slot_col < topk_width):
                        pos64 = topk_indices_ptr[
                            topk_row_base + slot_col.to(Int64)
                        ].to(Int64)
                        if (pos64 >= Int64(0)) & (pos64 < seqlen64):
                            page_col = pos64 // Int64(self.page_size)
                            slot_in_page = pos64 - page_col * Int64(self.page_size)
                            if page_col < table_width:
                                pid = block_table_ptr[table_row_base + page_col].to(
                                    Int64
                                )
                                if (pid >= Int64(0)) & (pid < num_cache_pages):
                                    byte_off = (
                                        pid * page_stride_bytes
                                        + slot_in_page * row_stride_bytes
                                    )
                                    shared_tile_valid[0] = Int32(1)
                shared_bases[tid] = byte_off
            cute.arch.sync_threads()

            if shared_tile_valid[0] != Int32(0):
                # Stage K0 and K1 (plus FP8 scales) across all CTA threads.
                if const_expr(self.is_fp8):
                    self._load_fp8_half_pair_widen(
                        kv_base_addr,
                        shared_bases,
                        shared_k0,
                        shared_k1,
                        0,
                        128,
                        tid,
                        self.threads,
                    )
                    if tid < Int32(self.tile_n):
                        boff = Int64(shared_bases[tid])
                        if boff >= Int64(0):
                            s0, s1, s2, s3 = ld_global_nc_v4_u32(
                                kv_base_addr + boff + Int64(512)
                            )
                            shared_scales[tid, 0] = u32_as_f32(s0)
                            shared_scales[tid, 1] = u32_as_f32(s1)
                            shared_scales[tid, 2] = u32_as_f32(s2)
                            shared_scales[tid, 3] = u32_as_f32(s3)
                        else:
                            shared_scales[tid, 0] = Float32(0.0)
                            shared_scales[tid, 1] = Float32(0.0)
                            shared_scales[tid, 2] = Float32(0.0)
                            shared_scales[tid, 3] = Float32(0.0)
                else:
                    self._load_bf16_half_pair_async(
                        kv_base_addr,
                        shared_bases,
                        shared_k0,
                        shared_k1,
                        0,
                        256,
                        tid,
                        self.threads,
                    )
                cute.arch.sync_threads()

                # Overlap QK+Softmax on qk_warps with V0+V1 loading on remaining warps.
                if tid < Int32(self.qk_warps * 32):
                    acc_s0 = cute.make_rmem_tensor(
                        thr_mma_qk.partition_shape_C((self.tile_m, self.tile_n)),
                        Float32,
                    )
                    acc_s0.fill(0.0)
                    warp_mma_gemm(
                        tiled_mma_qk,
                        acc_s0,
                        reg_q0,
                        reg_k0,
                        src_q0,
                        src_k0,
                        copy_q,
                        copy_k,
                        A_in_regs=True,
                    )
                    if const_expr(self.is_fp8):
                        acc_s1 = cute.make_rmem_tensor(
                            thr_mma_qk.partition_shape_C((self.tile_m, self.tile_n)),
                            Float32,
                        )
                        acc_s1.fill(0.0)
                        warp_mma_gemm(
                            tiled_mma_qk,
                            acc_s1,
                            reg_q1,
                            reg_k1,
                            src_q1,
                            src_k1,
                            copy_q,
                            copy_k,
                            A_in_regs=True,
                        )
                        s0_mn = layout_utils.reshape_acc_to_mn(acc_s0)
                        s1_mn = layout_utils.reshape_acc_to_mn(acc_s1)
                        s_coords = layout_utils.reshape_acc_to_mn(
                            thr_mma_qk.partition_C(
                                cute.make_identity_tensor((self.tile_m, self.tile_n))
                            )
                        )
                        for n in cutlass.range_constexpr(cute.size(s0_mn.shape[1])):
                            tok_n = s_coords[0, n][1]
                            sk0 = Float32(shared_scales[tok_n, 0])
                            sk1 = Float32(shared_scales[tok_n, 1])
                            tok_invalid = Int64(shared_bases[tok_n]) < Int64(0)
                            for m in cutlass.range_constexpr(cute.size(s0_mn.shape[0])):
                                coord = s_coords[m, n]
                                val = s0_mn[m, n] * sk0 + s1_mn[m, n] * sk1
                                if tok_invalid | (
                                    first_head + coord[0] >= Int32(self.num_q_heads)
                                ):
                                    val = -Float32.inf
                                s0_mn[m, n] = val
                    else:
                        warp_mma_gemm(
                            tiled_mma_qk,
                            acc_s0,
                            reg_q1,
                            reg_k1,
                            src_q1,
                            src_k1,
                            copy_q,
                            copy_k,
                            A_in_regs=True,
                        )
                        s0_mn = layout_utils.reshape_acc_to_mn(acc_s0)
                        s_coords = layout_utils.reshape_acc_to_mn(
                            thr_mma_qk.partition_C(
                                cute.make_identity_tensor((self.tile_m, self.tile_n))
                            )
                        )
                        for n in cutlass.range_constexpr(cute.size(s0_mn.shape[1])):
                            tok_n = s_coords[0, n][1]
                            tok_invalid = Int64(shared_bases[tok_n]) < Int64(0)
                            for m in cutlass.range_constexpr(cute.size(s0_mn.shape[0])):
                                coord = s_coords[m, n]
                                if tok_invalid | (
                                    first_head + coord[0] >= Int32(self.num_q_heads)
                                ):
                                    s0_mn[m, n] = -Float32.inf

                    row_scale = softmax.online_softmax(
                        acc_s0, is_first=False, check_inf=True
                    )
                    for n in cutlass.range_constexpr(cute.size(s0_mn.shape[1])):
                        tok_n = s_coords[0, n][1]
                        if const_expr(self.is_fp8):
                            sv0 = Float32(shared_scales[tok_n, 2])
                            sv1 = Float32(shared_scales[tok_n, 3])
                            for m in cutlass.range_constexpr(cute.size(s0_mn.shape[0])):
                                coord = s_coords[m, n]
                                p_val = s0_mn[m, n]
                                shared_prob0[coord[0], coord[1]] = BFloat16(p_val * sv0)
                                shared_prob1[coord[0], coord[1]] = BFloat16(p_val * sv1)
                        else:
                            for m in cutlass.range_constexpr(cute.size(s0_mn.shape[0])):
                                coord = s_coords[m, n]
                                shared_prob0[coord[0], coord[1]] = BFloat16(s0_mn[m, n])
                    for m in cutlass.range_constexpr(cute.size(s0_mn.shape[0])):
                        if s_coords[m, 0][1] == Int32(0):
                            shared_row_scale[s_coords[m, 0][0]] = row_scale[m]
                else:
                    v_tid = tid - Int32(self.qk_warps * 32)
                    if const_expr(self.is_fp8):
                        self._load_fp8_half_pair_widen(
                            kv_base_addr,
                            shared_bases,
                            shared_v0,
                            shared_v1,
                            256,
                            384,
                            v_tid,
                            v_worker_threads,
                        )
                    else:
                        self._load_bf16_half_pair_async(
                            kv_base_addr,
                            shared_bases,
                            shared_v0,
                            shared_v1,
                            512,
                            768,
                            v_tid,
                            v_worker_threads,
                        )
                cute.arch.sync_threads()

                # PV MMA across all warps (half 0 owns D[0:128], half 1 owns D[128:256]).
                out_mn = layout_utils.reshape_acc_to_mn(acc_out)
                out_coords = layout_utils.reshape_acc_to_mn(
                    thr_mma_pv.partition_C(
                        cute.make_identity_tensor((self.tile_m, HALF_DIM))
                    )
                )
                for m in cutlass.range_constexpr(cute.size(out_mn.shape[0])):
                    scale_r = Float32(shared_row_scale[out_coords[m, 0][0]])
                    out_mn[m, None].store(out_mn[m, None].load() * scale_r)

                if half_id == Int32(0):
                    warp_mma_gemm(
                        tiled_mma_pv_half,
                        acc_out,
                        reg_p,
                        reg_v,
                        src_p0,
                        src_v0,
                        copy_p,
                        copy_v,
                    )
                else:
                    if const_expr(self.is_fp8):
                        warp_mma_gemm(
                            tiled_mma_pv_half,
                            acc_out,
                            reg_p,
                            reg_v,
                            src_p1,
                            src_v1,
                            copy_p,
                            copy_v,
                        )
                    else:
                        warp_mma_gemm(
                            tiled_mma_pv_half,
                            acc_out,
                            reg_p,
                            reg_v,
                            src_p0,
                            src_v1,
                            copy_p,
                            copy_v,
                        )
                cute.arch.sync_threads()

        # Finalize softmax and emit output / partials.
        if tid < Int32(self.qk_warps * 32):
            final_scale = softmax.finalize()
            s_coords = layout_utils.reshape_acc_to_mn(
                thr_mma_qk.partition_C(
                    cute.make_identity_tensor((self.tile_m, self.tile_n))
                )
            )
            if s_coords[0, 0][1] == Int32(0):
                for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                    m_local = s_coords[m, 0][0]
                    lse_val = Float32(softmax.row_sum[m])
                    is_empty = lse_val == -Float32.inf
                    shared_row_scale[m_local] = Float32(
                        cutlass.select_(
                            is_empty, Float32(0.0), Float32(final_scale[m])
                        )
                    )
                    q_head = first_head + m_local
                    if q_head < Int32(self.num_q_heads):
                        if const_expr(not self.direct_output):
                            lse_off = (
                                row64 * splits.to(Int64) + split.to(Int64)
                            ) * Int64(self.num_q_heads) + q_head.to(Int64)
                            partial_lse_ptr[lse_off] = lse_val
                        elif const_expr(self.store_lse):
                            lse_off = row64 * Int64(self.num_q_heads) + q_head.to(Int64)
                            lse_out_ptr[lse_off] = Float32(
                                cutlass.select_(is_empty, Float32.inf, lse_val)
                            )
        cute.arch.sync_threads()

        out_mn = layout_utils.reshape_acc_to_mn(acc_out)
        out_coords = layout_utils.reshape_acc_to_mn(
            thr_mma_pv.partition_C(cute.make_identity_tensor((self.tile_m, HALF_DIM)))
        )
        col_offset = Int32(cutlass.select_(half_id == Int32(0), Int32(0), Int32(HALF_DIM)))
        if const_expr(self.direct_output):
            row_out_base = row64 * out_row_stride_elems
            for m in cutlass.range_constexpr(cute.size(out_mn.shape[0])):
                m_local = out_coords[m, 0][0]
                inv_s = Float32(shared_row_scale[m_local])
                out_mn[m, None].store(out_mn[m, None].load() * inv_s)
                q_head = first_head + m_local
                if q_head < Int32(self.num_q_heads):
                    h_base = row_out_base + q_head.to(Int64) * Int64(HEAD_DIM)
                    for n in cutlass.range_constexpr(cute.size(out_mn.shape[1])):
                        col = col_offset + out_coords[m, n][1]
                        output_ptr[h_base + col.to(Int64)] = BFloat16(out_mn[m, n])
        else:
            row_part_base = (
                (row64 * splits.to(Int64) + split.to(Int64)) * Int64(self.num_q_heads)
            ) * Int64(HEAD_DIM)
            for m in cutlass.range_constexpr(cute.size(out_mn.shape[0])):
                m_local = out_coords[m, 0][0]
                inv_s = Float32(shared_row_scale[m_local])
                out_mn[m, None].store(out_mn[m, None].load() * inv_s)
                q_head = first_head + m_local
                if q_head < Int32(self.num_q_heads):
                    h_base = row_part_base + q_head.to(Int64) * Int64(HEAD_DIM)
                    for n in cutlass.range_constexpr(cute.size(out_mn.shape[1])):
                        col = col_offset + out_coords[m, n][1]
                        partial_output_ptr[h_base + col.to(Int64)] = Float32(
                            out_mn[m, n]
                        )


class _SparseMqaMergeKernel:
    """Deterministic split-K LSE merge kernel (1 warp per `(row, head)`, Int64 offsets)."""

    def __init__(
        self,
        *,
        num_q_heads: int,
        num_splits: int,
        store_lse: bool = False,
    ) -> None:
        self.num_q_heads = int(num_q_heads)
        self.num_splits = int(num_splits)
        self.store_lse = bool(store_lse)

    @cute.jit
    def __call__(
        self,
        partial_output_ptr: cute.Pointer,
        partial_lse_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        lse_out_ptr: cute.Pointer,
        out_row_stride_elems: Int64,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        self.kernel(
            partial_output_ptr,
            partial_lse_ptr,
            output_ptr,
            lse_out_ptr,
            out_row_stride_elems,
            rows,
            live_rows_ptr,
        ).launch(
            grid=(rows, self.num_q_heads, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_output_ptr: cute.Pointer,
        partial_lse_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        lse_out_ptr: cute.Pointer,
        out_row_stride_elems: Int64,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        row_u, head_u, _ = cute.arch.block_idx()
        lane_u, _, _ = cute.arch.thread_idx()
        row = Int32(row_u)
        head = Int32(head_u)
        lane = Int32(lane_u)

        live = rows
        if const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
            if row >= live:
                exit_thread()

        row64 = row.to(Int64)
        head64 = head.to(Int64)
        splits64 = Int64(self.num_splits)
        heads64 = Int64(self.num_q_heads)

        lse_vals = cute.make_rmem_tensor((self.num_splits,), Float32)
        max_lse = -Float32.inf
        for s in cutlass.range_constexpr(self.num_splits):
            lse_off = (row64 * splits64 + Int64(s)) * heads64 + head64
            lv = Float32(partial_lse_ptr[lse_off])
            lse_vals[s] = lv
            max_lse = fmax_f32(max_lse, lv)

        out_base = row64 * out_row_stride_elems + head64 * Int64(HEAD_DIM)
        if max_lse == -Float32.inf:
            for j in cutlass.range_constexpr(8):
                col = lane + Int32(j * 32)
                output_ptr[out_base + col.to(Int64)] = BFloat16(0.0)
            if const_expr(self.store_lse):
                if lane == Int32(0):
                    lse_out_ptr[row64 * heads64 + head64] = Float32.inf
        else:
            weights = cute.make_rmem_tensor((self.num_splits,), Float32)
            total_w = Float32(0.0)
            for s in cutlass.range_constexpr(self.num_splits):
                lv = lse_vals[s]
                w = Float32(
                    cutlass.select_(
                        lv == -Float32.inf,
                        Float32(0.0),
                        cute.math.exp(lv - max_lse, fastmath=False),
                    )
                )
                weights[s] = w
                total_w += w
            inv_w = Float32(1.0) / total_w

            acc = cute.make_rmem_tensor((8,), Float32)
            for j in cutlass.range_constexpr(8):
                acc[j] = Float32(0.0)
            for s in cutlass.range_constexpr(self.num_splits):
                w_norm = weights[s] * inv_w
                if w_norm != Float32(0.0):
                    part_base = (
                        (row64 * splits64 + Int64(s)) * heads64 + head64
                    ) * Int64(HEAD_DIM)
                    for j in cutlass.range_constexpr(8):
                        col = lane + Int32(j * 32)
                        acc[j] += w_norm * Float32(
                            partial_output_ptr[part_base + col.to(Int64)]
                        )
            for j in cutlass.range_constexpr(8):
                col = lane + Int32(j * 32)
                output_ptr[out_base + col.to(Int64)] = BFloat16(acc[j])
            if const_expr(self.store_lse):
                if lane == Int32(0):
                    lse_out_ptr[row64 * heads64 + head64] = (
                        max_lse
                        + cute.math.log2(total_w, fastmath=False)
                        * Float32(0.6931471805599453)
                    )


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


def compile_write_bf16_kv(
    *, page_size: int, slot_dtype: torch.dtype, device: torch.device | int
) -> Callable[..., None]:
    ordinal = _device_index(device)
    key = ("write_bf16_kv", ordinal, int(page_size), str(slot_dtype))
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(ordinal):
            entry = _WriteBf16KvCacheKernel(page_size)
            raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
            compiled = compile_cute(
                entry,
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.uint8),
                _fake_pointer(slot_dtype),
                Int32(1),
                Int64(512),
                Int64(512),
                Int64(page_size * BF16_KV_ROW_BYTES),
                Int64(BF16_KV_ROW_BYTES),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.sparse_mqa.write_bf16", 1, key
                ),
            )
            _CACHE[key] = compiled
            return compiled


def compile_write_fp8_kv(
    *, page_size: int, slot_dtype: torch.dtype, device: torch.device | int
) -> Callable[..., None]:
    ordinal = _device_index(device)
    key = ("write_fp8_kv", ordinal, int(page_size), str(slot_dtype))
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(ordinal):
            entry = _WriteFp8KvCacheKernel(page_size)
            raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
            compiled = compile_cute(
                entry,
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.uint8),
                _fake_pointer(slot_dtype),
                Float32(0.0),
                Int32(1),
                Int64(512),
                Int64(512),
                Int64(page_size * FP8_KV_ROW_BYTES),
                Int64(FP8_KV_ROW_BYTES),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.sparse_mqa.write_fp8", 1, key
                ),
            )
            _CACHE[key] = compiled
            return compiled


def compile_forward(
    *,
    num_q_heads: int,
    page_size: int,
    is_fp8: bool,
    is_dense: bool,
    direct_output: bool,
    tile_n: int,
    has_cache_seqlens: bool,
    store_lse: bool,
    has_live_rows: bool,
    device: torch.device | int,
) -> Callable[..., None]:
    ordinal = _device_index(device)
    key = (
        "forward",
        ordinal,
        int(num_q_heads),
        int(page_size),
        bool(is_fp8),
        bool(is_dense),
        bool(direct_output),
        int(tile_n),
        bool(has_cache_seqlens),
        bool(store_lse),
        bool(has_live_rows),
    )
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(ordinal):
            entry = _SparseMqaForwardKernel(
                num_q_heads=num_q_heads,
                page_size=page_size,
                is_fp8=is_fp8,
                is_dense=is_dense,
                direct_output=direct_output,
                tile_n=tile_n,
                has_cache_seqlens=has_cache_seqlens,
                store_lse=store_lse,
            )
            raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
            args: list[object] = [
                _fake_pointer(torch.bfloat16),  # query
                _fake_pointer(torch.uint8),  # kv_cache (byte pointer)
                _fake_pointer(torch.int32),  # block_table
                _fake_pointer(torch.int32),  # request_ids
                _fake_pointer(torch.int32),  # topk_indices
                _fake_pointer(torch.int32),  # cache_seqlens
                _fake_pointer(torch.float32),  # partial_output
                _fake_pointer(torch.float32),  # partial_lse
                _fake_pointer(torch.bfloat16),  # output
                _fake_pointer(torch.float32),  # lse_out
                Int64(1),  # num_cache_pages
                Int64(page_size * (FP8_KV_ROW_BYTES if is_fp8 else BF16_KV_ROW_BYTES)),
                Int64(FP8_KV_ROW_BYTES if is_fp8 else BF16_KV_ROW_BYTES),
                Int64(1),  # table_batch
                Int64(1),  # table_width
                Int64(num_q_heads * HEAD_DIM),  # q_row_stride_elems
                Int64(num_q_heads * HEAD_DIM),  # out_row_stride_elems
                Int32(2048),  # topk_width
                Float32(1.0 / 16.0),  # sm_scale
                Int32(1),  # rows
                Int32(1),  # splits
                current_cuda_stream(),
            ]
            if has_live_rows:
                args.append(_fake_pointer(torch.int32))
            compiled = compile_cute(
                entry,
                *args,
                compile_spec=KernelCompileSpec.from_key(
                    "attention.sparse_mqa.forward", 1, key
                ),
            )
            _CACHE[key] = compiled
            return compiled


def compile_merge(
    *,
    num_q_heads: int,
    num_splits: int,
    store_lse: bool,
    has_live_rows: bool,
    device: torch.device | int,
) -> Callable[..., None]:
    ordinal = _device_index(device)
    key = (
        "merge",
        ordinal,
        int(num_q_heads),
        int(num_splits),
        bool(store_lse),
        bool(has_live_rows),
    )
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(ordinal):
            entry = _SparseMqaMergeKernel(
                num_q_heads=num_q_heads,
                num_splits=num_splits,
                store_lse=store_lse,
            )
            raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
            args: list[object] = [
                _fake_pointer(torch.float32),
                _fake_pointer(torch.float32),
                _fake_pointer(torch.bfloat16),
                _fake_pointer(torch.float32),
                Int64(num_q_heads * HEAD_DIM),
                Int32(1),
                current_cuda_stream(),
            ]
            if has_live_rows:
                args.append(_fake_pointer(torch.int32))
            compiled = compile_cute(
                entry,
                *args,
                compile_spec=KernelCompileSpec.from_key(
                    "attention.sparse_mqa.merge", 1, key
                ),
            )
            _CACHE[key] = compiled
            return compiled


def run_write_bf16_kv(
    *,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    compiled: Callable[..., None] | None = None,
) -> None:
    num_tokens = int(slot_mapping.shape[0])
    if num_tokens == 0:
        return
    page_size = int(kv_cache.shape[1])
    if compiled is None:
        compiled = compile_write_bf16_kv(
            page_size=page_size,
            slot_dtype=slot_mapping.dtype,
            device=kv_cache.device,
        )
    elem_bytes = kv_cache.element_size()
    run_compiled(
        compiled,
        (
            _pointer(key),
            _pointer(value),
            _pointer(kv_cache, as_bytes=True),
            _pointer(slot_mapping),
            num_tokens,
            int(key.stride(0)) * key.element_size(),
            int(value.stride(0)) * value.element_size(),
            int(kv_cache.stride(0)) * elem_bytes,
            int(kv_cache.stride(1)) * elem_bytes,
            current_cuda_stream(),
        ),
    )


def run_write_fp8_kv(
    *,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    scale_floor: float = 0.0,
    compiled: Callable[..., None] | None = None,
) -> None:
    num_tokens = int(slot_mapping.shape[0])
    if num_tokens == 0:
        return
    page_size = int(kv_cache.shape[1])
    if compiled is None:
        compiled = compile_write_fp8_kv(
            page_size=page_size,
            slot_dtype=slot_mapping.dtype,
            device=kv_cache.device,
        )
    run_compiled(
        compiled,
        (
            _pointer(key),
            _pointer(value),
            _pointer(kv_cache, as_bytes=True),
            _pointer(slot_mapping),
            float(_FP8_E4M3_MAX * float(scale_floor)),
            num_tokens,
            int(key.stride(0)) * key.element_size(),
            int(value.stride(0)) * value.element_size(),
            int(kv_cache.stride(0)),
            int(kv_cache.stride(1)),
            current_cuda_stream(),
        ),
    )


def run_forward_and_merge(
    *,
    forward_compiled: Callable[..., None],
    merge_compiled: Callable[..., None] | None,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    topk_indices: torch.Tensor | None,
    cache_seqlens: torch.Tensor | None,
    partial_output: torch.Tensor | None,
    partial_lse: torch.Tensor | None,
    output: torch.Tensor,
    lse_out: torch.Tensor | None,
    sm_scale: float,
    num_splits: int,
    live_rows: torch.Tensor | None = None,
) -> None:
    rows = int(query.shape[0])
    if rows == 0:
        return
    elem_bytes = kv_cache.element_size()
    topk_t = request_ids if topk_indices is None else topk_indices
    topk_width = 0 if topk_indices is None else int(topk_indices.shape[1])
    seqlens_t = request_ids if cache_seqlens is None else cache_seqlens
    pout_p = (
        _fake_pointer(torch.float32)
        if partial_output is None
        else _pointer(partial_output)
    )
    plse_p = (
        _fake_pointer(torch.float32) if partial_lse is None else _pointer(partial_lse)
    )
    lse_p = _fake_pointer(torch.float32) if lse_out is None else _pointer(lse_out)
    stream = current_cuda_stream()

    fwd_args: list[object] = [
        _pointer(query),
        _pointer(kv_cache, as_bytes=True),
        _pointer(block_table),
        _pointer(request_ids),
        _pointer(topk_t),
        _pointer(seqlens_t),
        pout_p,
        plse_p,
        _pointer(output),
        lse_p,
        int(kv_cache.shape[0]),
        int(kv_cache.stride(0)) * elem_bytes,
        int(kv_cache.stride(1)) * elem_bytes,
        int(block_table.shape[0]),
        int(block_table.shape[1]),
        int(query.stride(0)),
        int(output.stride(0)),
        topk_width,
        float(sm_scale),
        rows,
        int(num_splits),
        stream,
    ]
    if live_rows is not None:
        fwd_args.append(_pointer(live_rows))
    run_compiled(forward_compiled, tuple(fwd_args))

    if int(num_splits) > 1:
        assert merge_compiled is not None
        assert partial_output is not None and partial_lse is not None
        merge_args: list[object] = [
            _pointer(partial_output),
            _pointer(partial_lse),
            _pointer(output),
            lse_p,
            int(output.stride(0)),
            rows,
            stream,
        ]
        if live_rows is not None:
            merge_args.append(_pointer(live_rows))
        run_compiled(merge_compiled, tuple(merge_args))


def clear_caches() -> None:
    with _LOCK:
        _CACHE.clear()
        _WARMED.clear()


__all__ = [
    "BF16_KV_ROW_BYTES",
    "FP8_KV_ROW_BYTES",
    "HEAD_DIM",
    "clear_caches",
    "compile_forward",
    "compile_merge",
    "compile_write_bf16_kv",
    "compile_write_fp8_kv",
    "run_forward_and_merge",
    "run_write_bf16_kv",
    "run_write_fp8_kv",
]
