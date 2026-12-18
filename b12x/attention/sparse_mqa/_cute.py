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
    bf16_mma_m16n8k16_f32,
    bfloat2_to_float2_scaled,
    cvt_f32x4_to_e4m3x4,
    fabs_f32,
    fmax_f32,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    ld_shared_f32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_bfloat2_rn,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_u32,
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


@dsl_user_op
def _cp_async_load_128b_cg_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """16B L1-bypassing cp.async without L2::128B prefetch (for 16B scale footers on scattered tokens)."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _exp2_approx_ftz(value: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32(value: Float32, mask: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(value).ir_value(loc=loc, ip=ip),
                Int32(mask).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _vote_ballot_sync(predicate: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(predicate).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldmatrix_m16n16x2_trans_b8(
    smem_addr: Int32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load two transposed 16x16 byte matrices (32 D-cols x 16 tokens) via SM120/SM121 LDSM.8.MT1616.2."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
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


class _SparseMqaFp8DirectKernel:
    """Direct-FP8-in-SMEM CuTe DSL paged NoPE Sparse/Dense MQA (528B FP8 KV).

    Key SM120/SM121 optimizations over synchronous FP8 widen-to-BF16:
    1. Zero-SMEM Q register residency (coalesced 64-bit loads matching ldmatrix k-order).
    2. Raw 528B FP8 rows (`256B K | 256B V | 16B 4xF32 scales`) streamed via 128-bit
       `cp.async.cg.shared.global.L2::128B` directly into XOR-swizzled SMEM with
       hardware zero-fill on invalid tokens.
    3. All CTA warps active on BOTH QK (`N`-parallel `ldmatrix.m8n8.x4.b16` + native
       `cvt.rn.bf16x2.e4m3x2`) and PV (`D`-parallel `ldmatrix.m16n16.x2.trans.b8` +
       native `cvt.rn.bf16x2.e4m3x2`), with post-QK `sk0/sk1` and post-softmax `sv0/sv1`
       scale folding.
    4. Multi-stage `cp.async` pipelining (`kv_stages=2` full KV overlap, or `kv_stages=1`
       split-phase K/V overlap) + overlapped next-tile Int64 page-table resolution.
    5. Vectorized epilogue (`st.global.u32` BF16x2 / `st.global.v2.f32` FP32x2).
    """

    def __init__(
        self,
        *,
        num_q_heads: int,
        page_size: int,
        is_dense: bool,
        direct_output: bool,
        tile_n: int = 64,
        has_cache_seqlens: bool = True,
        store_lse: bool = False,
    ) -> None:
        self.num_q_heads = int(num_q_heads)
        self.page_size = int(page_size)
        self.page_is_pow2 = self.page_size > 0 and (self.page_size & (self.page_size - 1)) == 0
        self.page_shift = self.page_size.bit_length() - 1 if self.page_is_pow2 else 0
        self.page_mask = self.page_size - 1 if self.page_is_pow2 else 0
        self.is_dense = bool(is_dense)
        self.direct_output = bool(direct_output)
        self.tile_n = int(tile_n)
        self.has_cache_seqlens = bool(has_cache_seqlens)
        self.store_lse = bool(store_lse)

        if self.tile_n not in (32, 64):
            raise ValueError(f"tile_n must be 32 or 64, got {self.tile_n}")

        # Static compile-time schedule (strictly independent of live request counts):
        # - H <= 16, tile_n=64: Q in XOR-swizzled SMEM, split-phase K/V (kv_stages=1),
        #   256T, 49.7 KB SMEM, <=124 regs -> 2 CTAs/SM = 16 warps/SM on SM120/SM121.
        # - H <= 16, tile_n=32: double-buffered stage_n=32, 128T -> 2 CTAs/SM.
        # - H > 16 decode (tile_n=64): double-buffered stage_n=64, Q in regs, 256T.
        # - H > 16 prefill / tile_n=32: double-buffered stage_n=32, Q in regs, 128T
        #   -> 2 CTAs/SM on SM120/SM121.
        self.tile_m = 16 if self.num_q_heads <= 16 else 32
        self.head_groups = (self.num_q_heads + self.tile_m - 1) // self.tile_m
        self.m_warps = self.tile_m // 16  # 1 for H<=16, 2 for H>16
        self.has_hi_heads = self.num_q_heads > 8
        if self.tile_m == 16:
            if self.tile_n == 64:
                self.stage_n = 64
                self.kv_stages = 1
                self.q_in_smem = True
                self.n_warps = 8
            else:
                self.stage_n = 32
                self.kv_stages = 2
                self.q_in_smem = False
                self.n_warps = 4
        else:
            if not self.direct_output and self.tile_n == 64:
                self.stage_n = 64
                self.kv_stages = 2
                self.q_in_smem = False
                self.n_warps = 4
            else:
                self.stage_n = 32
                self.kv_stages = 2
                self.q_in_smem = False
                self.n_warps = 2

        self.sub_per_tile = self.tile_n // self.stage_n
        self.min_blocks_per_mp = 0
        self.n_warp_shift = self.n_warps.bit_length() - 1
        self.n_warp_mask = self.n_warps - 1
        self.total_warps = self.m_warps * self.n_warps
        self.threads = self.total_warps * 32
        self.qk_n_tiles = self.stage_n // (self.n_warps * 8)  # 1 or 2
        self.pv_d_cols = HEAD_DIM // self.n_warps  # 32, 64, or 128
        self.pv_n8_tiles = self.pv_d_cols // 8  # 4, 8, or 16
        self.pv_blk32 = self.pv_d_cols // 32  # 1, 2, or 4
        self.prob_stride = self.stage_n + 8  # 72 (stage_n=64) or 40 (stage_n=32): 0 bank conflicts
        self.valid_warps = self.stage_n // 32  # 1 or 2

    def smem_bytes(self) -> int:
        offset = 0

        def _alloc(nbytes: int, align: int = 1) -> None:
            nonlocal offset
            offset = ((offset + align - 1) // align) * align + nbytes

        if self.q_in_smem:
            _alloc(self.tile_m * HEAD_DIM * 2, 128)  # s_q
        _alloc(self.kv_stages * self.stage_n * HEAD_DIM, 128)  # s_k_raw
        _alloc(self.kv_stages * self.stage_n * HEAD_DIM, 128)  # s_v_raw
        _alloc(2 * self.stage_n * 16, 16)  # s_scales (always 2 stages)
        _alloc(self.tile_m * self.prob_stride * 2, 128)  # s_prob0
        _alloc(self.tile_m * self.prob_stride * 2, 128)  # s_prob1
        _alloc(self.m_warps * self.n_warps * 16 * 4, 16)  # s_warp_max
        _alloc(self.m_warps * self.n_warps * 16 * 4, 16)  # s_warp_sum
        _alloc(2 * self.stage_n * 8, 16)  # s_bases
        _alloc(2 * self.valid_warps * 4, 4)  # s_tile_valid
        return offset

    @cute.jit
    def _resolve_bases(
        self,
        sub_tile_idx: Int32,
        base_stage: Int32,
        req_valid,
        seqlen64: Int64,
        topk_width: Int32,
        topk_row_base: Int64,
        table_row_base: Int64,
        table_width: Int64,
        num_cache_pages: Int64,
        page_stride_bytes: Int64,
        row_stride_bytes: Int64,
        block_table_ptr: cute.Pointer,
        topk_indices_ptr: cute.Pointer,
        s_bases: cute.Tensor,
        s_tile_valid: cute.Tensor,
        tid: Int32,
        warp_id: Int32,
        lane: Int32,
    ) -> None:
        """Resolve `stage_n` Int64 KV row offsets and per-warp validity flags (threads 0..stage_n-1)."""
        if tid < Int32(self.stage_n):
            slot_col = sub_tile_idx * Int32(self.stage_n) + tid
            byte_off = Int64(-1)
            if const_expr(self.is_dense):
                pos64 = slot_col.to(Int64)
                if req_valid & (pos64 < seqlen64):
                    if const_expr(self.page_is_pow2):
                        page_col = pos64 >> Int64(self.page_shift)
                        slot_in_page = pos64 & Int64(self.page_mask)
                    else:
                        page_col = pos64 // Int64(self.page_size)
                        slot_in_page = pos64 - page_col * Int64(self.page_size)
                    if page_col < table_width:
                        pid = block_table_ptr[table_row_base + page_col].to(Int64)
                        if (pid >= Int64(0)) & (pid < num_cache_pages):
                            byte_off = (
                                pid * page_stride_bytes
                                + slot_in_page * row_stride_bytes
                            )
            else:
                if req_valid & (slot_col < topk_width):
                    pos64 = topk_indices_ptr[topk_row_base + slot_col.to(Int64)].to(
                        Int64
                    )
                    if (pos64 >= Int64(0)) & (pos64 < seqlen64):
                        if const_expr(self.page_is_pow2):
                            page_col = pos64 >> Int64(self.page_shift)
                            slot_in_page = pos64 & Int64(self.page_mask)
                        else:
                            page_col = pos64 // Int64(self.page_size)
                            slot_in_page = pos64 - page_col * Int64(self.page_size)
                        if page_col < table_width:
                            pid = block_table_ptr[table_row_base + page_col].to(Int64)
                            if (pid >= Int64(0)) & (pid < num_cache_pages):
                                byte_off = (
                                    pid * page_stride_bytes
                                    + slot_in_page * row_stride_bytes
                                )
            s_bases[base_stage, tid] = byte_off
            any_v = (
                _vote_ballot_sync(
                    Int32(cutlass.select_(byte_off >= Int64(0), Int32(1), Int32(0)))
                )
                != Uint32(0)
            )
            if lane == Int32(0):
                s_tile_valid[base_stage, warp_id] = Int32(
                    cutlass.select_(any_v, Int32(1), Int32(0))
                )

    @cute.jit
    def _tile_is_valid(self, s_tile_valid: cute.Tensor, base_stage: Int32):
        if const_expr(self.valid_warps == 1):
            return Int32(s_tile_valid[base_stage, 0]) != Int32(0)
        else:
            return (
                Int32(s_tile_valid[base_stage, 0]) | Int32(s_tile_valid[base_stage, 1])
            ) != Int32(0)

    @cute.jit
    def _issue_fp8_kv_full(
        self,
        stage: Int32,
        kv_base_addr: Int64,
        s_bases: cute.Tensor,
        s_tile_valid: cute.Tensor,
        s_k_raw_addr: Int32,
        s_v_raw_addr: Int32,
        s_scales_addr: Int32,
        tid: Int32,
    ) -> None:
        """Issue 128-bit XOR-swizzled cp.async for 528B FP8 rows (K + V + distributed scales)."""
        if self._tile_is_valid(s_tile_valid, stage):
            chunk16 = tid & Int32(15)
            tok_in_group = tid >> Int32(4)
            tok_group_stride: cutlass.Constexpr = self.threads // 16
            iters: cutlass.Constexpr = self.stage_n // tok_group_stride
            stage_bytes: cutlass.Constexpr = self.stage_n * HEAD_DIM
            k_stage_addr = s_k_raw_addr + stage * Int32(stage_bytes)
            v_stage_addr = s_v_raw_addr + stage * Int32(stage_bytes)
            sc_stage_addr = s_scales_addr + stage * Int32(self.stage_n * 16)
            dim_off = (chunk16 << Int32(4)).to(Int64)

            for it in cutlass.range_constexpr(iters):
                tok = tok_in_group + Int32(it * tok_group_stride)
                swiz_c = chunk16 ^ (tok & Int32(15))
                smem_off = tok * Int32(HEAD_DIM) + (swiz_c << Int32(4))
                row_off = Int64(s_bases[stage, tok])
                valid = row_off >= Int64(0)
                safe_off = Int64(cutlass.select_(valid, row_off, Int64(0)))
                nbytes = Int32(cutlass.select_(valid, Int32(16), Int32(0)))
                row_addr = kv_base_addr + safe_off
                _cp_async_load_128b_zfill(
                    k_stage_addr + smem_off,
                    row_addr + dim_off,
                    nbytes,
                )
                _cp_async_load_128b_zfill(
                    v_stage_addr + smem_off,
                    row_addr + Int64(HEAD_DIM) + dim_off,
                    nbytes,
                )
                if chunk16 == Int32(0):
                    _cp_async_load_128b_cg_zfill(
                        sc_stage_addr + tok * Int32(16),
                        row_addr + Int64(512),
                        nbytes,
                    )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _issue_fp8_k_and_scales(
        self,
        base_stage: Int32,
        kv_base_addr: Int64,
        s_bases: cute.Tensor,
        s_tile_valid: cute.Tensor,
        s_k_raw_addr: Int32,
        s_scales_addr: Int32,
        tid: Int32,
    ) -> None:
        """Issue 128-bit XOR-swizzled cp.async for FP8 K (single-stage) + scales (`base_stage`)."""
        if self._tile_is_valid(s_tile_valid, base_stage):
            chunk16 = tid & Int32(15)
            tok_in_group = tid >> Int32(4)
            tok_group_stride: cutlass.Constexpr = self.threads // 16
            iters: cutlass.Constexpr = self.stage_n // tok_group_stride
            dim_off = (chunk16 << Int32(4)).to(Int64)
            sc_stage_addr = s_scales_addr + base_stage * Int32(self.stage_n * 16)

            for it in cutlass.range_constexpr(iters):
                tok = tok_in_group + Int32(it * tok_group_stride)
                swiz_c = chunk16 ^ (tok & Int32(15))
                smem_off = tok * Int32(HEAD_DIM) + (swiz_c << Int32(4))
                row_off = Int64(s_bases[base_stage, tok])
                valid = row_off >= Int64(0)
                safe_off = Int64(cutlass.select_(valid, row_off, Int64(0)))
                nbytes = Int32(cutlass.select_(valid, Int32(16), Int32(0)))
                row_addr = kv_base_addr + safe_off
                _cp_async_load_128b_zfill(
                    s_k_raw_addr + smem_off,
                    row_addr + dim_off,
                    nbytes,
                )
                if chunk16 == Int32(0):
                    _cp_async_load_128b_cg_zfill(
                        sc_stage_addr + tok * Int32(16),
                        row_addr + Int64(512),
                        nbytes,
                    )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _issue_fp8_v(
        self,
        base_stage: Int32,
        kv_base_addr: Int64,
        s_bases: cute.Tensor,
        s_tile_valid: cute.Tensor,
        s_v_raw_addr: Int32,
        tid: Int32,
    ) -> None:
        """Issue 128-bit XOR-swizzled cp.async for FP8 V (single-stage)."""
        if self._tile_is_valid(s_tile_valid, base_stage):
            chunk16 = tid & Int32(15)
            tok_in_group = tid >> Int32(4)
            tok_group_stride: cutlass.Constexpr = self.threads // 16
            iters: cutlass.Constexpr = self.stage_n // tok_group_stride
            dim_off = (chunk16 << Int32(4)).to(Int64)

            for it in cutlass.range_constexpr(iters):
                tok = tok_in_group + Int32(it * tok_group_stride)
                swiz_c = chunk16 ^ (tok & Int32(15))
                smem_off = tok * Int32(HEAD_DIM) + (swiz_c << Int32(4))
                row_off = Int64(s_bases[base_stage, tok])
                valid = row_off >= Int64(0)
                safe_off = Int64(cutlass.select_(valid, row_off, Int64(0)))
                nbytes = Int32(cutlass.select_(valid, Int32(16), Int32(0)))
                _cp_async_load_128b_zfill(
                    s_v_raw_addr + smem_off,
                    kv_base_addr + safe_off + Int64(HEAD_DIM) + dim_off,
                    nbytes,
                )
        cute.arch.cp_async_commit_group()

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
            live_rows_ptr,
        ).launch(
            grid=(
                (rows * Int32(self.head_groups), splits, 1)
                if const_expr(self.head_groups > 1)
                else (rows, 1, splits)
            ),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=self.min_blocks_per_mp,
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
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        bx_u, by_u, bz_u = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        if const_expr(self.head_groups > 1):
            bx = Int32(bx_u)
            row = bx // Int32(self.head_groups)
            head_group = bx - row * Int32(self.head_groups)
            split = Int32(by_u)
        else:
            row = Int32(bx_u)
            head_group = Int32(0)
            split = Int32(bz_u)
        tid = Int32(tid_u)

        if const_expr(live_rows_ptr is not None):
            if row >= load_live_rows(rows, live_rows_ptr):
                exit_thread()

        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        group = lane >> Int32(2)  # 0..7
        tg = lane & Int32(3)  # 0..3
        if const_expr(self.m_warps == 1):
            m_warp = Int32(0)
            n_warp = warp_id
        else:
            m_warp = warp_id >> Int32(self.n_warp_shift)
            n_warp = warp_id & Int32(self.n_warp_mask)

        allocator = cutlass.memory.SmemAllocator()
        s_q_addr = Int32(0)
        if const_expr(self.q_in_smem):
            s_q = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((self.tile_m * HEAD_DIM * 2,), stride=(1,)),
                byte_alignment=128,
            )
            s_q_addr = shared_ptr_to_u32(s_q.iterator)
        s_k_raw = allocator.allocate_tensor(
            element_type=Uint8,
            layout=cute.make_layout((self.kv_stages * self.stage_n * HEAD_DIM,), stride=(1,)),
            byte_alignment=128,
        )
        s_v_raw = allocator.allocate_tensor(
            element_type=Uint8,
            layout=cute.make_layout((self.kv_stages * self.stage_n * HEAD_DIM,), stride=(1,)),
            byte_alignment=128,
        )
        s_scales = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((2 * self.stage_n * 4,), stride=(1,)),
            byte_alignment=16,
        )
        s_prob0 = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=cute.make_layout(
                (self.tile_m, self.prob_stride), stride=(self.prob_stride, 1)
            ),
            byte_alignment=128,
        )
        s_prob1 = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=cute.make_layout(
                (self.tile_m, self.prob_stride), stride=(self.prob_stride, 1)
            ),
            byte_alignment=128,
        )
        s_warp_max = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout(
                (self.m_warps, self.n_warps, 16),
                stride=(self.n_warps * 16, 16, 1),
            ),
            byte_alignment=16,
        )
        s_warp_sum = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout(
                (self.m_warps, self.n_warps, 16),
                stride=(self.n_warps * 16, 16, 1),
            ),
            byte_alignment=16,
        )
        s_bases = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((2, self.stage_n), stride=(self.stage_n, 1)),
            byte_alignment=16,
        )
        s_tile_valid = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((2, self.valid_warps), stride=(self.valid_warps, 1)),
            byte_alignment=4,
        )

        s_k_raw_addr = shared_ptr_to_u32(s_k_raw.iterator)
        s_v_raw_addr = shared_ptr_to_u32(s_v_raw.iterator)
        s_scales_addr = shared_ptr_to_u32(s_scales.iterator)
        s_prob0_addr = shared_ptr_to_u32(s_prob0.iterator)
        s_prob1_addr = shared_ptr_to_u32(s_prob1.iterator)

        row64 = row.to(Int64)
        first_head = head_group * Int32(self.tile_m)
        kv_base_addr = Int64(kv_cache_ptr.toint())
        score_scale = Float32(sm_scale * Float32(_LOG2_E))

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

        total_tokens = Int32(0)
        if const_expr(self.is_dense):
            total_tokens = Int32(cutlass.select_(req_valid, seqlen64.to(Int32), Int32(0)))
            total_tiles = (total_tokens + Int32(self.tile_n - 1)) // Int32(self.tile_n)
        else:
            total_tiles = (topk_width + Int32(self.tile_n - 1)) // Int32(self.tile_n)

        tiles_per_split = (total_tiles + splits - Int32(1)) // splits
        tile_begin = split * tiles_per_split
        tile_end = tile_begin + tiles_per_split
        tile_end = Int32(cutlass.select_(tile_end < total_tiles, tile_end, total_tiles))

        if const_expr(self.sub_per_tile == 1):
            sub_begin = tile_begin
            sub_end = tile_end
        else:
            max_sub = (
                (total_tokens + Int32(self.stage_n - 1)) // Int32(self.stage_n)
                if const_expr(self.is_dense)
                else (topk_width + Int32(self.stage_n - 1)) // Int32(self.stage_n)
            )
            sub_begin = tile_begin * Int32(self.sub_per_tile)
            sub_end_raw = tile_end * Int32(self.sub_per_tile)
            sub_end = Int32(
                cutlass.select_(sub_end_raw < max_sub, sub_end_raw, max_sub)
            )
        sub_count = Int32(
            cutlass.select_(sub_end > sub_begin, sub_end - sub_begin, Int32(0))
        )
        topk_row_base = row64 * topk_width.to(Int64)

        # Resolve sub-tile 0 bases in parallel with Q load (into regs or XOR-swizzled s_q).
        h0_local = m_warp * Int32(16) + group
        h1_local = h0_local + Int32(8)
        q_head0 = first_head + h0_local
        q_head1 = first_head + h1_local
        valid_h0 = q_head0 < Int32(self.num_q_heads)
        valid_h1 = q_head1 < Int32(self.num_q_heads)

        q_a0 = None
        q_a2 = None
        q_a1 = None
        q_a3 = None
        if const_expr(not self.q_in_smem):
            q_a0 = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), Uint32)
            q_a2 = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), Uint32)
            if const_expr(self.has_hi_heads):
                q_a1 = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), Uint32)
                q_a3 = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), Uint32)

        q_row_base_bytes = (
            Int64(query_ptr.toint()) + row64 * q_row_stride_elems * Int64(2)
        )
        if sub_count > Int32(0):
            self._resolve_bases(
                sub_begin,
                Int32(0),
                req_valid,
                seqlen64,
                topk_width,
                topk_row_base,
                table_row_base,
                table_width,
                num_cache_pages,
                page_stride_bytes,
                row_stride_bytes,
                block_table_ptr,
                topk_indices_ptr,
                s_bases,
                s_tile_valid,
                tid,
                warp_id,
                lane,
            )
            if const_expr(self.q_in_smem):
                q_chunks_total: cutlass.Constexpr = self.tile_m * 32
                q_iters: cutlass.Constexpr = q_chunks_total // self.threads
                for qi in cutlass.range_constexpr(q_iters):
                    qlin = tid + Int32(qi * self.threads)
                    qm = qlin >> Int32(5)
                    qc16 = qlin & Int32(31)
                    qh = first_head + qm
                    q_valid = qh < Int32(self.num_q_heads)
                    q_safe_h = Int32(cutlass.select_(q_valid, qh, Int32(0)))
                    q_swiz16 = qc16 ^ ((qm & Int32(3)) << Int32(1))
                    _cp_async_load_128b_zfill(
                        s_q_addr + qm * Int32(HEAD_DIM * 2) + (q_swiz16 << Int32(4)),
                        q_row_base_bytes
                        + q_safe_h.to(Int64) * Int64(HEAD_DIM * 2)
                        + (qc16 << Int32(4)).to(Int64),
                        Int32(cutlass.select_(q_valid, Int32(16), Int32(0))),
                    )
                cute.arch.cp_async_commit_group()
            else:
                q_h0_addr = q_row_base_bytes + q_head0.to(Int64) * Int64(HEAD_DIM * 2)
                q_h1_addr = q_row_base_bytes + q_head1.to(Int64) * Int64(HEAD_DIM * 2)
                for k16 in cutlass.range_constexpr(16):
                    col_bytes = (Int32(k16 * 16) + (tg << Int32(2))).to(Int64) * Int64(2)
                    if valid_h0:
                        qa0, qa2 = ld_global_nc_v2_u32(q_h0_addr + col_bytes)
                        q_a0[k16] = qa0
                        q_a2[k16] = qa2
                    else:
                        q_a0[k16] = Uint32(0)
                        q_a2[k16] = Uint32(0)
                    if const_expr(self.has_hi_heads):
                        if valid_h1:
                            qa1, qa3 = ld_global_nc_v2_u32(q_h1_addr + col_bytes)
                            q_a1[k16] = qa1
                            q_a3[k16] = qa3
                        else:
                            q_a1[k16] = Uint32(0)
                            q_a3[k16] = Uint32(0)
            cute.arch.sync_threads()

            # Issue sub-tile 0 KV cp.async; overlap sub-tile 1 base resolution!
            if const_expr(self.kv_stages == 2):
                self._issue_fp8_kv_full(
                    Int32(0),
                    kv_base_addr,
                    s_bases,
                    s_tile_valid,
                    s_k_raw_addr,
                    s_v_raw_addr,
                    s_scales_addr,
                    tid,
                )
            else:
                self._issue_fp8_k_and_scales(
                    Int32(0),
                    kv_base_addr,
                    s_bases,
                    s_tile_valid,
                    s_k_raw_addr,
                    s_scales_addr,
                    tid,
                )
                self._issue_fp8_v(
                    Int32(0),
                    kv_base_addr,
                    s_bases,
                    s_tile_valid,
                    s_v_raw_addr,
                    tid,
                )

            if sub_count > Int32(1):
                self._resolve_bases(
                    sub_begin + Int32(1),
                    Int32(1),
                    req_valid,
                    seqlen64,
                    topk_width,
                    topk_row_base,
                    table_row_base,
                    table_width,
                    num_cache_pages,
                    page_stride_bytes,
                    row_stride_bytes,
                    block_table_ptr,
                    topk_indices_ptr,
                    s_bases,
                    s_tile_valid,
                    tid,
                    warp_id,
                    lane,
                )

            if const_expr(self.kv_stages == 2):
                cute.arch.cp_async_wait_group(0)
            else:
                cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

        # Persistent output accumulators and softmax state.
        o_h0_d0 = cute.make_rmem_tensor(
            cute.make_layout((self.pv_n8_tiles,), stride=(1,)), Float32
        )
        o_h0_d1 = cute.make_rmem_tensor(
            cute.make_layout((self.pv_n8_tiles,), stride=(1,)), Float32
        )
        o_h1_d0 = None
        o_h1_d1 = None
        if const_expr(self.has_hi_heads):
            o_h1_d0 = cute.make_rmem_tensor(
                cute.make_layout((self.pv_n8_tiles,), stride=(1,)), Float32
            )
            o_h1_d1 = cute.make_rmem_tensor(
                cute.make_layout((self.pv_n8_tiles,), stride=(1,)), Float32
            )
        for n8 in cutlass.range_constexpr(self.pv_n8_tiles):
            o_h0_d0[n8] = Float32(0.0)
            o_h0_d1[n8] = Float32(0.0)
            if const_expr(self.has_hi_heads):
                o_h1_d0[n8] = Float32(0.0)
                o_h1_d1[n8] = Float32(0.0)

        row_max0 = -Float32.inf
        row_sum0 = Float32(0.0)
        row_max1 = -Float32.inf
        row_sum1 = Float32(0.0)

        # Precompute thread-invariant LDSM indices for QK and PV.
        qk_mat_idx = lane >> Int32(3)  # 0..3
        qk_lane8 = lane & Int32(7)
        l16 = lane & Int32(15)
        pv_fp8_v_row = (
            (l16 & Int32(1))
            | ((l16 & Int32(4)) >> Int32(1))
            | ((l16 & Int32(8)) >> Int32(1))
            | ((l16 & Int32(2)) << Int32(2))
        )
        pv_chunk_base = (
            n_warp * Int32(self.pv_d_cols // 16) + (lane >> Int32(4))
        )
        s_prob_warp = Int32(
            cutlass.select_(
                n_warp < Int32(self.n_warps // 2), s_prob0_addr, s_prob1_addr
            )
        )

        # Main pipelined loop over sub-tiles.
        for step in cutlass.range(sub_count, unroll=1):
            cur = step & Int32(1)
            nxt = cur ^ Int32(1)
            has_next = (step + Int32(1)) < sub_count

            if const_expr(self.kv_stages == 2):
                if has_next:
                    self._issue_fp8_kv_full(
                        nxt,
                        kv_base_addr,
                        s_bases,
                        s_tile_valid,
                        s_k_raw_addr,
                        s_v_raw_addr,
                        s_scales_addr,
                        tid,
                    )

            cur_valid = self._tile_is_valid(s_tile_valid, cur)
            s_h0 = cute.make_rmem_tensor(
                cute.make_layout((self.qk_n_tiles * 2,), stride=(1,)), Float32
            )
            s_h1 = None
            if const_expr(self.has_hi_heads):
                s_h1 = cute.make_rmem_tensor(
                    cute.make_layout((self.qk_n_tiles * 2,), stride=(1,)), Float32
                )

            sc_stage = s_scales_addr + cur * Int32(self.stage_n * 16)

            if cur_valid:
                k_stage_addr = (
                    s_k_raw_addr + cur * Int32(self.stage_n * HEAD_DIM)
                    if const_expr(self.kv_stages == 2)
                    else s_k_raw_addr
                )
                m_loc0 = -Float32.inf
                m_loc1 = -Float32.inf
                for nt in cutlass.range_constexpr(self.qk_n_tiles):
                    tok_base = (
                        n_warp * Int32(self.qk_n_tiles) + Int32(nt)
                    ) * Int32(8)
                    qk_tok_ldm = tok_base + qk_lane8
                    k_row_base = k_stage_addr + qk_tok_ldm * Int32(HEAD_DIM)
                    qk_swiz_mask = qk_tok_ldm & Int32(15)

                    # First 128 dims (K0 -> sk0)
                    c0 = Float32(0.0)
                    c1 = Float32(0.0)
                    c2 = Float32(0.0)
                    c3 = Float32(0.0)
                    q_swiz_row = (h0_local & Int32(3)) << Int32(2)
                    sq_h0_row = s_q_addr + h0_local * Int32(HEAD_DIM * 2)
                    sq_h1_row = sq_h0_row + Int32(8 * HEAD_DIM * 2)
                    for slab in cutlass.range_constexpr(2):
                        swiz_c = (Int32(slab * 4) + qk_mat_idx) ^ qk_swiz_mask
                        k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(
                            k_row_base + (swiz_c << Int32(4))
                        )
                        kregs = (k0, k1, k2, k3)
                        for blk in cutlass.range_constexpr(4):
                            k16 = slab * 4 + blk
                            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kregs[blk])
                            if const_expr(self.q_in_smem):
                                q_off8 = ((Int32(k16 * 4) + tg) ^ q_swiz_row) << Int32(3)
                                a0_r, a2_r = ld_shared_v2_u32(sq_h0_row + q_off8)
                                if const_expr(self.has_hi_heads):
                                    a1_r, a3_r = ld_shared_v2_u32(sq_h1_row + q_off8)
                                else:
                                    a1_r, a3_r = Uint32(0), Uint32(0)
                            else:
                                a0_r, a2_r = q_a0[k16], q_a2[k16]
                                a1_r = q_a1[k16] if const_expr(self.has_hi_heads) else Uint32(0)
                                a3_r = q_a3[k16] if const_expr(self.has_hi_heads) else Uint32(0)
                            c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                                c0, c1, c2, c3,
                                a0_r, a1_r, a2_r, a3_r,
                                b0, b1,
                            )

                    # Second 128 dims (K1 -> sk1)
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    d2 = Float32(0.0)
                    d3 = Float32(0.0)
                    for slab in cutlass.range_constexpr(2, 4):
                        swiz_c = (Int32(slab * 4) + qk_mat_idx) ^ qk_swiz_mask
                        k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(
                            k_row_base + (swiz_c << Int32(4))
                        )
                        kregs = (k0, k1, k2, k3)
                        for blk in cutlass.range_constexpr(4):
                            k16 = slab * 4 + blk
                            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kregs[blk])
                            if const_expr(self.q_in_smem):
                                q_off8 = ((Int32(k16 * 4) + tg) ^ q_swiz_row) << Int32(3)
                                a0_r, a2_r = ld_shared_v2_u32(sq_h0_row + q_off8)
                                if const_expr(self.has_hi_heads):
                                    a1_r, a3_r = ld_shared_v2_u32(sq_h1_row + q_off8)
                                else:
                                    a1_r, a3_r = Uint32(0), Uint32(0)
                            else:
                                a0_r, a2_r = q_a0[k16], q_a2[k16]
                                a1_r = q_a1[k16] if const_expr(self.has_hi_heads) else Uint32(0)
                                a3_r = q_a3[k16] if const_expr(self.has_hi_heads) else Uint32(0)
                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                d0, d1, d2, d3,
                                a0_r, a1_r, a2_r, a3_r,
                                b0, b1,
                            )

                    tok0 = tok_base + (tg << Int32(1))
                    tok1 = tok0 + Int32(1)
                    sc_t0 = sc_stage + tok0 * Int32(16)
                    sc_t1 = sc_stage + tok1 * Int32(16)
                    u_sk0_0, u_sk1_0 = ld_shared_v2_u32(sc_t0)
                    u_sk0_1, u_sk1_1 = ld_shared_v2_u32(sc_t1)
                    sk0_0 = u32_as_f32(u_sk0_0) * score_scale
                    sk1_0 = u32_as_f32(u_sk1_0) * score_scale
                    sk0_1 = u32_as_f32(u_sk0_1) * score_scale
                    sk1_1 = u32_as_f32(u_sk1_1) * score_scale
                    v0 = Int64(s_bases[cur, tok0]) >= Int64(0)
                    v1 = Int64(s_bases[cur, tok1]) >= Int64(0)

                    s0_0 = Float32(
                        cutlass.select_(
                            v0 & valid_h0, c0 * sk0_0 + d0 * sk1_0, -Float32.inf
                        )
                    )
                    s0_1 = Float32(
                        cutlass.select_(
                            v1 & valid_h0, c1 * sk0_1 + d1 * sk1_1, -Float32.inf
                        )
                    )
                    s_h0[2 * nt] = s0_0
                    s_h0[2 * nt + 1] = s0_1
                    m_loc0 = fmax_f32(m_loc0, fmax_f32(s0_0, s0_1))

                    if const_expr(self.has_hi_heads):
                        s1_0 = Float32(
                            cutlass.select_(
                                v0 & valid_h1, c2 * sk0_0 + d2 * sk1_0, -Float32.inf
                            )
                        )
                        s1_1 = Float32(
                            cutlass.select_(
                                v1 & valid_h1, c3 * sk0_1 + d3 * sk1_1, -Float32.inf
                            )
                        )
                        s_h1[2 * nt] = s1_0
                        s_h1[2 * nt + 1] = s1_1
                        m_loc1 = fmax_f32(m_loc1, fmax_f32(s1_0, s1_1))

                m_loc0 = fmax_f32(m_loc0, _shfl_xor_f32(m_loc0, Int32(1)))
                m_loc0 = fmax_f32(m_loc0, _shfl_xor_f32(m_loc0, Int32(2)))
                if tg == Int32(0):
                    s_warp_max[m_warp, n_warp, group] = m_loc0
                if const_expr(self.has_hi_heads):
                    m_loc1 = fmax_f32(m_loc1, _shfl_xor_f32(m_loc1, Int32(1)))
                    m_loc1 = fmax_f32(m_loc1, _shfl_xor_f32(m_loc1, Int32(2)))
                    if tg == Int32(0):
                        s_warp_max[m_warp, n_warp, group + Int32(8)] = m_loc1

            # Barrier 1: s_warp_max visible; s_bases[cur] dead; (for kv_stages==1, s_k_raw dead).
            cute.arch.sync_threads()

            if const_expr(self.kv_stages == 1):
                if has_next:
                    self._issue_fp8_k_and_scales(
                        nxt,
                        kv_base_addr,
                        s_bases,
                        s_tile_valid,
                        s_k_raw_addr,
                        s_scales_addr,
                        tid,
                    )

            rescale0 = Float32(1.0)
            rescale1 = Float32(1.0)
            if cur_valid:
                # Deterministic cross-warp max reduction.
                tile_max0 = fmax_f32(
                    Float32(s_warp_max[m_warp, 0, group]),
                    Float32(s_warp_max[m_warp, 1, group]),
                )
                if const_expr(self.n_warps >= 4):
                    m23_0 = fmax_f32(
                        Float32(s_warp_max[m_warp, 2, group]),
                        Float32(s_warp_max[m_warp, 3, group]),
                    )
                    tile_max0 = fmax_f32(tile_max0, m23_0)
                if const_expr(self.n_warps == 8):
                    m45_0 = fmax_f32(
                        Float32(s_warp_max[m_warp, 4, group]),
                        Float32(s_warp_max[m_warp, 5, group]),
                    )
                    m67_0 = fmax_f32(
                        Float32(s_warp_max[m_warp, 6, group]),
                        Float32(s_warp_max[m_warp, 7, group]),
                    )
                    tile_max0 = fmax_f32(tile_max0, fmax_f32(m45_0, m67_0))

                new_max0 = fmax_f32(row_max0, tile_max0)
                if new_max0 != -Float32.inf:
                    rescale0 = Float32(
                        cutlass.select_(
                            row_max0 == -Float32.inf,
                            Float32(0.0),
                            _exp2_approx_ftz(row_max0 - new_max0),
                        )
                    )
                    row_max0 = new_max0

                new_max1 = -Float32.inf
                if const_expr(self.has_hi_heads):
                    h1_idx = group + Int32(8)
                    tile_max1 = fmax_f32(
                        Float32(s_warp_max[m_warp, 0, h1_idx]),
                        Float32(s_warp_max[m_warp, 1, h1_idx]),
                    )
                    if const_expr(self.n_warps >= 4):
                        m23_1 = fmax_f32(
                            Float32(s_warp_max[m_warp, 2, h1_idx]),
                            Float32(s_warp_max[m_warp, 3, h1_idx]),
                        )
                        tile_max1 = fmax_f32(tile_max1, m23_1)
                    if const_expr(self.n_warps == 8):
                        m45_1 = fmax_f32(
                            Float32(s_warp_max[m_warp, 4, h1_idx]),
                            Float32(s_warp_max[m_warp, 5, h1_idx]),
                        )
                        m67_1 = fmax_f32(
                            Float32(s_warp_max[m_warp, 6, h1_idx]),
                            Float32(s_warp_max[m_warp, 7, h1_idx]),
                        )
                        tile_max1 = fmax_f32(tile_max1, fmax_f32(m45_1, m67_1))
                    new_max1 = fmax_f32(row_max1, tile_max1)
                    if new_max1 != -Float32.inf:
                        rescale1 = Float32(
                            cutlass.select_(
                                row_max1 == -Float32.inf,
                                Float32(0.0),
                                _exp2_approx_ftz(row_max1 - new_max1),
                            )
                        )
                        row_max1 = new_max1

                ps0 = Float32(0.0)
                ps1 = Float32(0.0)
                for nt in cutlass.range_constexpr(self.qk_n_tiles):
                    tok0 = (
                        n_warp * Int32(self.qk_n_tiles) + Int32(nt)
                    ) * Int32(8) + (tg << Int32(1))
                    tok1 = tok0 + Int32(1)
                    s0_0 = s_h0[2 * nt]
                    s0_1 = s_h0[2 * nt + 1]
                    p0_0 = Float32(
                        cutlass.select_(
                            (s0_0 == -Float32.inf) | (new_max0 == -Float32.inf),
                            Float32(0.0),
                            _exp2_approx_ftz(s0_0 - new_max0),
                        )
                    )
                    p0_1 = Float32(
                        cutlass.select_(
                            (s0_1 == -Float32.inf) | (new_max0 == -Float32.inf),
                            Float32(0.0),
                            _exp2_approx_ftz(s0_1 - new_max0),
                        )
                    )
                    ps0 += p0_0 + p0_1

                    sc_t0 = sc_stage + tok0 * Int32(16)
                    sc_t1 = sc_stage + tok1 * Int32(16)
                    u_sv0_0, u_sv1_0 = ld_shared_v2_u32(sc_t0 + Int32(8))
                    u_sv0_1, u_sv1_1 = ld_shared_v2_u32(sc_t1 + Int32(8))
                    sv0_0 = u32_as_f32(u_sv0_0)
                    sv1_0 = u32_as_f32(u_sv1_0)
                    sv0_1 = u32_as_f32(u_sv0_1)
                    sv1_1 = u32_as_f32(u_sv1_1)

                    off0 = (h0_local * Int32(self.prob_stride) + tok0) * Int32(2)
                    st_shared_u32(
                        s_prob0_addr + off0,
                        pack_f32x2_to_bfloat2_rn(p0_0 * sv0_0, p0_1 * sv0_1),
                    )
                    st_shared_u32(
                        s_prob1_addr + off0,
                        pack_f32x2_to_bfloat2_rn(p0_0 * sv1_0, p0_1 * sv1_1),
                    )

                    if const_expr(self.has_hi_heads):
                        s1_0 = s_h1[2 * nt]
                        s1_1 = s_h1[2 * nt + 1]
                        p1_0 = Float32(
                            cutlass.select_(
                                (s1_0 == -Float32.inf) | (new_max1 == -Float32.inf),
                                Float32(0.0),
                                _exp2_approx_ftz(s1_0 - new_max1),
                            )
                        )
                        p1_1 = Float32(
                            cutlass.select_(
                                (s1_1 == -Float32.inf) | (new_max1 == -Float32.inf),
                                Float32(0.0),
                                _exp2_approx_ftz(s1_1 - new_max1),
                            )
                        )
                        ps1 += p1_0 + p1_1
                        off1 = (h1_local * Int32(self.prob_stride) + tok0) * Int32(2)
                        st_shared_u32(
                            s_prob0_addr + off1,
                            pack_f32x2_to_bfloat2_rn(p1_0 * sv0_0, p1_1 * sv0_1),
                        )
                        st_shared_u32(
                            s_prob1_addr + off1,
                            pack_f32x2_to_bfloat2_rn(p1_0 * sv1_0, p1_1 * sv1_1),
                        )

                ps0 = ps0 + _shfl_xor_f32(ps0, Int32(1))
                ps0 = ps0 + _shfl_xor_f32(ps0, Int32(2))
                if tg == Int32(0):
                    s_warp_sum[m_warp, n_warp, group] = ps0
                if const_expr(self.has_hi_heads):
                    ps1 = ps1 + _shfl_xor_f32(ps1, Int32(1))
                    ps1 = ps1 + _shfl_xor_f32(ps1, Int32(2))
                    if tg == Int32(0):
                        s_warp_sum[m_warp, n_warp, group + Int32(8)] = ps1

            # Overlap step + 2 base resolution into now-dead s_bases[cur]!
            if (step + Int32(2)) < sub_count:
                self._resolve_bases(
                    sub_begin + step + Int32(2),
                    cur,
                    req_valid,
                    seqlen64,
                    topk_width,
                    topk_row_base,
                    table_row_base,
                    table_width,
                    num_cache_pages,
                    page_stride_bytes,
                    row_stride_bytes,
                    block_table_ptr,
                    topk_indices_ptr,
                    s_bases,
                    s_tile_valid,
                    tid,
                    warp_id,
                    lane,
                )

            if const_expr(self.kv_stages == 1):
                if has_next:
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)

            # Barrier 2: s_prob0/1, s_warp_sum, s_bases[cur] (step+2), and V[step] visible.
            cute.arch.sync_threads()

            if cur_valid:
                # Deterministic cross-warp sum reduction + accumulator rescale.
                tile_sum0 = Float32(s_warp_sum[m_warp, 0, group]) + Float32(
                    s_warp_sum[m_warp, 1, group]
                )
                if const_expr(self.n_warps >= 4):
                    s23_0 = Float32(s_warp_sum[m_warp, 2, group]) + Float32(
                        s_warp_sum[m_warp, 3, group]
                    )
                    tile_sum0 = tile_sum0 + s23_0
                if const_expr(self.n_warps == 8):
                    s45_0 = Float32(s_warp_sum[m_warp, 4, group]) + Float32(
                        s_warp_sum[m_warp, 5, group]
                    )
                    s67_0 = Float32(s_warp_sum[m_warp, 6, group]) + Float32(
                        s_warp_sum[m_warp, 7, group]
                    )
                    tile_sum0 = tile_sum0 + (s45_0 + s67_0)
                row_sum0 = row_sum0 * rescale0 + tile_sum0

                if const_expr(self.has_hi_heads):
                    h1_idx = group + Int32(8)
                    tile_sum1 = Float32(s_warp_sum[m_warp, 0, h1_idx]) + Float32(
                        s_warp_sum[m_warp, 1, h1_idx]
                    )
                    if const_expr(self.n_warps >= 4):
                        s23_1 = Float32(s_warp_sum[m_warp, 2, h1_idx]) + Float32(
                            s_warp_sum[m_warp, 3, h1_idx]
                        )
                        tile_sum1 = tile_sum1 + s23_1
                    if const_expr(self.n_warps == 8):
                        s45_1 = Float32(s_warp_sum[m_warp, 4, h1_idx]) + Float32(
                            s_warp_sum[m_warp, 5, h1_idx]
                        )
                        s67_1 = Float32(s_warp_sum[m_warp, 6, h1_idx]) + Float32(
                            s_warp_sum[m_warp, 7, h1_idx]
                        )
                        tile_sum1 = tile_sum1 + (s45_1 + s67_1)
                    row_sum1 = row_sum1 * rescale1 + tile_sum1

                for n8 in cutlass.range_constexpr(self.pv_n8_tiles):
                    o_h0_d0[n8] = o_h0_d0[n8] * rescale0
                    o_h0_d1[n8] = o_h0_d1[n8] * rescale0
                    if const_expr(self.has_hi_heads):
                        o_h1_d0[n8] = o_h1_d0[n8] * rescale1
                        o_h1_d1[n8] = o_h1_d1[n8] * rescale1

                # D-parallel PV MMA with LDSM.8.MT1616.2 + native E4M3->BF16x2.
                v_stage_base = (
                    s_v_raw_addr + cur * Int32(self.stage_n * HEAD_DIM)
                    if const_expr(self.kv_stages == 2)
                    else s_v_raw_addr
                )
                for k16 in cutlass.range_constexpr(self.stage_n // 16):
                    t_base = Int32(k16 * 16)
                    p0_addr = (
                        s_prob_warp
                        + (h0_local * Int32(self.prob_stride) + t_base + (tg << Int32(1)))
                        * Int32(2)
                    )
                    p_a0 = ld_shared_u32(p0_addr)
                    p_a2 = ld_shared_u32(p0_addr + Int32(16))
                    p_a1 = Uint32(0)
                    p_a3 = Uint32(0)
                    if const_expr(self.has_hi_heads):
                        p1_addr = (
                            s_prob_warp
                            + (
                                h1_local * Int32(self.prob_stride)
                                + t_base
                                + (tg << Int32(1))
                            )
                            * Int32(2)
                        )
                        p_a1 = ld_shared_u32(p1_addr)
                        p_a3 = ld_shared_u32(p1_addr + Int32(16))

                    t_load = t_base + pv_fp8_v_row
                    v_row_addr = v_stage_base + t_load * Int32(HEAD_DIM)
                    v_swiz = t_load & Int32(15)
                    for blk32 in cutlass.range_constexpr(self.pv_blk32):
                        swiz_c = (pv_chunk_base + Int32(blk32 * 2)) ^ v_swiz
                        f0, f1, f2, f3 = _ldmatrix_m16n16x2_trans_b8(
                            v_row_addr + (swiz_c << Int32(4))
                        )
                        fregs = (f0, f1, f2, f3)
                        for sub in cutlass.range_constexpr(4):
                            n8 = blk32 * 4 + sub
                            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(fregs[sub])
                            if const_expr(self.has_hi_heads):
                                r0, r1, r2, r3 = bf16_mma_m16n8k16_f32(
                                    o_h0_d0[n8], o_h0_d1[n8], o_h1_d0[n8], o_h1_d1[n8],
                                    p_a0, p_a1, p_a2, p_a3,
                                    b0, b1,
                                )
                                o_h0_d0[n8] = r0
                                o_h0_d1[n8] = r1
                                o_h1_d0[n8] = r2
                                o_h1_d1[n8] = r3
                            else:
                                r0, r1, _, _ = bf16_mma_m16n8k16_f32(
                                    o_h0_d0[n8], o_h0_d1[n8], Float32(0.0), Float32(0.0),
                                    p_a0, Uint32(0), p_a2, Uint32(0),
                                    b0, b1,
                                )
                                o_h0_d0[n8] = r0
                                o_h0_d1[n8] = r1

            if has_next:
                if const_expr(self.kv_stages == 2):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                else:
                    # s_v_raw is dead -> issue V[step+1], wait for K[step+1]+scales[nxt].
                    cute.arch.sync_threads()
                    self._issue_fp8_v(
                        nxt,
                        kv_base_addr,
                        s_bases,
                        s_tile_valid,
                        s_v_raw_addr,
                        tid,
                    )
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()

        # Vectorized epilogue: finalize softmax and emit direct BF16 or split-K FP32 partials + LSE.
        is_empty0 = (
            (row_sum0 == Float32(0.0))
            | (row_max0 == -Float32.inf)
            | (row_sum0 != row_sum0)
        )
        safe_sum0 = Float32(cutlass.select_(is_empty0, Float32(1.0), row_sum0))
        inv_sum0 = Float32(
            cutlass.select_(is_empty0, Float32(0.0), Float32(1.0) / safe_sum0)
        )
        lse0 = Float32(
            cutlass.select_(
                is_empty0,
                -Float32.inf,
                (row_max0 + cute.math.log2(safe_sum0, fastmath=True))
                * Float32(0.6931471805599453),
            )
        )

        inv_sum1 = Float32(0.0)
        lse1 = -Float32.inf
        is_empty1 = is_empty0
        if const_expr(self.has_hi_heads):
            is_empty1 = (
                (row_sum1 == Float32(0.0))
                | (row_max1 == -Float32.inf)
                | (row_sum1 != row_sum1)
            )
            safe_sum1 = Float32(cutlass.select_(is_empty1, Float32(1.0), row_sum1))
            inv_sum1 = Float32(
                cutlass.select_(is_empty1, Float32(0.0), Float32(1.0) / safe_sum1)
            )
            lse1 = Float32(
                cutlass.select_(
                    is_empty1,
                    -Float32.inf,
                    (row_max1 + cute.math.log2(safe_sum1, fastmath=True))
                    * Float32(0.6931471805599453),
                )
            )

        if (n_warp == Int32(0)) & (tg == Int32(0)):
            if valid_h0:
                if const_expr(not self.direct_output):
                    lse_off0 = (
                        row64 * splits.to(Int64) + split.to(Int64)
                    ) * Int64(self.num_q_heads) + q_head0.to(Int64)
                    partial_lse_ptr[lse_off0] = lse0
                elif const_expr(self.store_lse):
                    lse_off0 = row64 * Int64(self.num_q_heads) + q_head0.to(Int64)
                    lse_out_ptr[lse_off0] = Float32(
                        cutlass.select_(is_empty0, Float32.inf, lse0)
                    )
            if const_expr(self.has_hi_heads):
                if valid_h1:
                    if const_expr(not self.direct_output):
                        lse_off1 = (
                            row64 * splits.to(Int64) + split.to(Int64)
                        ) * Int64(self.num_q_heads) + q_head1.to(Int64)
                        partial_lse_ptr[lse_off1] = lse1
                    elif const_expr(self.store_lse):
                        lse_off1 = row64 * Int64(self.num_q_heads) + q_head1.to(Int64)
                        lse_out_ptr[lse_off1] = Float32(
                            cutlass.select_(is_empty1, Float32.inf, lse1)
                        )

        d_warp_base = n_warp * Int32(self.pv_d_cols) + (tg << Int32(1))
        if const_expr(self.direct_output):
            out_row_bytes = (
                Int64(output_ptr.toint()) + row64 * out_row_stride_elems * Int64(2)
            )
            if valid_h0:
                h0_out = out_row_bytes + q_head0.to(Int64) * Int64(HEAD_DIM * 2)
                for n8 in cutlass.range_constexpr(self.pv_n8_tiles):
                    col = (d_warp_base + Int32(n8 * 8)).to(Int64)
                    st_global_u32(
                        h0_out + col * Int64(2),
                        pack_f32x2_to_bfloat2_rn(
                            o_h0_d0[n8] * inv_sum0, o_h0_d1[n8] * inv_sum0
                        ),
                    )
            if const_expr(self.has_hi_heads):
                if valid_h1:
                    h1_out = out_row_bytes + q_head1.to(Int64) * Int64(HEAD_DIM * 2)
                    for n8 in cutlass.range_constexpr(self.pv_n8_tiles):
                        col = (d_warp_base + Int32(n8 * 8)).to(Int64)
                        st_global_u32(
                            h1_out + col * Int64(2),
                            pack_f32x2_to_bfloat2_rn(
                                o_h1_d0[n8] * inv_sum1, o_h1_d1[n8] * inv_sum1
                            ),
                        )
        else:
            part_row_bytes = (
                Int64(partial_output_ptr.toint())
                + (
                    (row64 * splits.to(Int64) + split.to(Int64))
                    * Int64(self.num_q_heads)
                )
                * Int64(HEAD_DIM * 4)
            )
            if valid_h0:
                h0_part = part_row_bytes + q_head0.to(Int64) * Int64(HEAD_DIM * 4)
                for n8 in cutlass.range_constexpr(self.pv_n8_tiles):
                    col = (d_warp_base + Int32(n8 * 8)).to(Int64)
                    st_global_v2_f32(
                        h0_part + col * Int64(4),
                        o_h0_d0[n8] * inv_sum0,
                        o_h0_d1[n8] * inv_sum0,
                    )
            if const_expr(self.has_hi_heads):
                if valid_h1:
                    h1_part = part_row_bytes + q_head1.to(Int64) * Int64(HEAD_DIM * 4)
                    for n8 in cutlass.range_constexpr(self.pv_n8_tiles):
                        col = (d_warp_base + Int32(n8 * 8)).to(Int64)
                        st_global_v2_f32(
                            h1_part + col * Int64(4),
                            o_h1_d0[n8] * inv_sum1,
                            o_h1_d1[n8] * inv_sum1,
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
        self._fp8_direct = (
            _SparseMqaFp8DirectKernel(
                num_q_heads=self.num_q_heads,
                page_size=self.page_size,
                is_dense=self.is_dense,
                direct_output=self.direct_output,
                tile_n=self.tile_n,
                has_cache_seqlens=self.has_cache_seqlens,
                store_lse=self.store_lse,
            )
            if self.is_fp8
            else None
        )
        if self._fp8_direct is not None:
            self.threads = self._fp8_direct.threads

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
        if const_expr(self.is_fp8):
            self._fp8_direct(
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
                stream,
                live_rows_ptr,
            )
        else:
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

        out_base_bytes = (
            Int64(output_ptr.toint())
            + (row64 * out_row_stride_elems + head64 * Int64(HEAD_DIM)) * Int64(2)
        )
        col_a = (lane << Int32(2)).to(Int64)  # 0..124 step 4 (128B warp-coalesced)
        col_b = col_a + Int64(HALF_DIM)  # 128..252 step 4
        if max_lse == -Float32.inf:
            st_global_v2_u32(out_base_bytes + col_a * Int64(2), Uint32(0), Uint32(0))
            st_global_v2_u32(out_base_bytes + col_b * Int64(2), Uint32(0), Uint32(0))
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

            a0 = Float32(0.0)
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            a3 = Float32(0.0)
            a4 = Float32(0.0)
            a5 = Float32(0.0)
            a6 = Float32(0.0)
            a7 = Float32(0.0)
            part_ptr_base = Int64(partial_output_ptr.toint())
            for s in cutlass.range_constexpr(self.num_splits):
                w_norm = weights[s] * inv_w
                if w_norm != Float32(0.0):
                    part_base_bytes = (
                        part_ptr_base
                        + (
                            ((row64 * splits64 + Int64(s)) * heads64 + head64)
                            * Int64(HEAD_DIM)
                        )
                        * Int64(4)
                    )
                    u0, u1, u2, u3 = ld_global_v4_u32(
                        part_base_bytes + col_a * Int64(4)
                    )
                    u4, u5, u6, u7 = ld_global_v4_u32(
                        part_base_bytes + col_b * Int64(4)
                    )
                    a0 += w_norm * u32_as_f32(u0)
                    a1 += w_norm * u32_as_f32(u1)
                    a2 += w_norm * u32_as_f32(u2)
                    a3 += w_norm * u32_as_f32(u3)
                    a4 += w_norm * u32_as_f32(u4)
                    a5 += w_norm * u32_as_f32(u5)
                    a6 += w_norm * u32_as_f32(u6)
                    a7 += w_norm * u32_as_f32(u7)
            st_global_v2_u32(
                out_base_bytes + col_a * Int64(2),
                pack_f32x2_to_bfloat2_rn(a0, a1),
                pack_f32x2_to_bfloat2_rn(a2, a3),
            )
            st_global_v2_u32(
                out_base_bytes + col_b * Int64(2),
                pack_f32x2_to_bfloat2_rn(a4, a5),
                pack_f32x2_to_bfloat2_rn(a6, a7),
            )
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
                    "attention.sparse_mqa.forward", 2, key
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
                    "attention.sparse_mqa.merge", 2, key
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
