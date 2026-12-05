"""Single-pass vectorized CuTe DSL port of the terminal mHC head (sigmoid collapse + RMSNorm).

Supports both `[4, 4H]` (DSV4 / HY4) and `[4H, 4]` (ERNIE 5.5 Flash) weight
layouts via 128-bit / 64-bit coalesced global loads/stores while retaining
residual streams in registers across Pass 1 -> Pass 2 (eliminating the second
global residual read).
"""

from __future__ import annotations

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bfloat2_to_float2_scaled,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_u32_l2hint,
    ld_global_v2_u32,
    ld_global_v2_u32_l2hint,
    ld_global_v4_u32,
    ld_global_v4_u32_l2hint,
    pack_f32x2_to_bfloat2_rn,
    st_global_f32,
    st_global_u32,
    st_global_u32_l2hint,
    st_global_v2_u32,
    st_global_v2_u32_l2hint,
    st_global_v4_u32,
    st_global_v4_u32_l2hint,
    weight_stream_policy,
)
from b12x._lib.live_rows import exit_thread, load_live_rows
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from b12x.norm.mhc._post_cute import _ld_global_f32_ordered

_HEAD_THREADS = 256
_HEAD_REDUCTIONS = 5  # sum r^2 and four mixes


@dsl_user_op
def _ld_global_u32_ordered(base_ptr: Int64, *, loc=None, ip=None) -> Uint32:
    """Coherent 4-byte global load."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u32_fast(base_ptr: Int64, *, loc=None, ip=None) -> Uint32:
    """Pipelined coherent 4-byte global load (use only when not following PDL wait)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_v2_u32_fast(base_ptr: Int64, *, loc=None, ip=None):
    """Pipelined coherent 8-byte global load (use only when not following PDL wait)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_v4_u32_fast(base_ptr: Int64, *, loc=None, ip=None):
    """Pipelined coherent 16-byte global load (use only when not following PDL wait)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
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


@dsl_user_op
def _prmt_bf16_pick(word: Uint32, selector: Int32, *, loc=None, ip=None) -> Float32:
    """Unpack either low or high BF16 lane from ``word`` into FP32 in 1 ``prmt.b32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(word).ir_value(loc=loc, ip=ip), Int32(selector).ir_value(loc=loc, ip=ip)],
            "prmt.b32 $0, $1, 0, $2;",
            "=f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_v4_f32(base_ptr: Int64, *, loc=None, ip=None):
    """Load 128 bits (4 x f32) from global memory via non-coherent cache."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


@cute.jit
def _warp_sum(value: Float32) -> Float32:
    for shift in cutlass.range_constexpr(5):
        value = Float32(value + cute.arch.shuffle_sync_bfly(value, offset=1 << shift))
    return value


def _default_head_params(hidden_size: int) -> tuple[int, int, bool]:
    h = int(hidden_size)
    if h == 3072:
        return 384, 8, True
    if h == 4096:
        return 256, 8, True
    if h == 5120:
        return 320, 8, False
    if h == 6144:
        return 384, 8, False
    if h == 7168:
        return 448, 4, False
    return 256, 8, False


class MhcHeadKernel:
    """Vectorized terminal head: residual [T,4,H] BF16 -> normalized [T,H] BF16."""

    def __init__(
        self,
        *,
        hidden_size: int,
        rms_eps: float,
        hc_eps: float,
        norm_eps: float,
        store_collapsed: bool = False,
        fn_col_major: bool = False,
        threads: int | None = None,
        vec_elems: int | None = None,
        use_pdl: bool = False,
        cache_r: bool | None = None,
        coalesced_fn: bool = False,
    ):
        self.hidden = int(hidden_size)
        def_threads, def_vec, def_cache_r = _default_head_params(self.hidden)
        self.threads = int(def_threads if threads is None else threads)
        self.vec_elems = int(def_vec if vec_elems is None else vec_elems)
        if self.vec_elems not in (2, 4, 8):
            raise ValueError(f"vec_elems must be 2, 4, or 8, got {self.vec_elems}")
        if self.threads <= 0 or self.threads % 32 != 0 or self.threads > 1024:
            raise ValueError(f"threads must be a multiple of 32 in 32..1024, got {self.threads}")
        if self.hidden % self.vec_elems != 0:
            raise ValueError(f"mHC head hidden {self.hidden} must divide by {self.vec_elems}")
        self.total_vecs = self.hidden // self.vec_elems
        self.vec_iters = (self.total_vecs + self.threads - 1) // self.threads
        self.exact_vecs = (self.total_vecs % self.threads) == 0
        self.u_count = self.vec_elems // 2  # 4 for v4, 2 for v2
        self.warps = self.threads // 32
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.norm_eps = float(norm_eps)
        self.store_collapsed = bool(store_collapsed)
        self.fn_col_major = bool(fn_col_major)
        self.use_pdl = bool(use_pdl)
        self.cache_r = bool(def_cache_r if cache_r is None else cache_r)
        self.coalesced_fn = bool(coalesced_fn)
        if self.coalesced_fn and (not self.fn_col_major or not self.exact_vecs):
            raise ValueError("coalesced_fn requires fn_col_major=True and hidden divisible by threads*vec_elems")

    def _storage(self):
        warps = self.warps

        class HeadStorage:
            pass

        HeadStorage.__annotations__ = {
            "sums": cute.struct.Align[
                cute.struct.MemRange[Float32, _HEAD_REDUCTIONS * warps], 16
            ],
            "norm_sums": cute.struct.Align[
                cute.struct.MemRange[Float32, warps], 16
            ],
        }
        return cute.struct(HeadStorage)

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        scale: cute.Pointer,
        base: cute.Pointer,
        norm: cute.Pointer,
        collapsed: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if const_expr(live_rows_ptr is None):
                self.kernel(
                    Int64(residual.toint()),
                    Int64(fn.toint()),
                    Int64(scale.toint()),
                    Int64(base.toint()),
                    Int64(norm.toint()),
                    Int64(collapsed.toint()),
                    Int64(out.toint()),
                ).launch(
                    grid=(rows, 1, 1),
                    block=(self.threads, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )
            else:
                self.kernel(
                    Int64(residual.toint()),
                    Int64(fn.toint()),
                    Int64(scale.toint()),
                    Int64(base.toint()),
                    Int64(norm.toint()),
                    Int64(collapsed.toint()),
                    Int64(out.toint()),
                    rows,
                    live_rows_ptr,
                ).launch(
                    grid=(rows, 1, 1),
                    block=(self.threads, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )

    @cute.kernel
    def kernel(
        self,
        r_addr: Int64,
        fn_addr: Int64,
        scale_addr: Int64,
        base_addr: Int64,
        norm_addr: Int64,
        collapsed_addr: Int64,
        out_addr: Int64,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tok_i32 = Int32(cute.arch.block_idx()[0])
        if const_expr(live_rows_ptr is not None):
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            live = load_live_rows(rows, live_rows_ptr)
            if tok_i32 >= live:
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                exit_thread()
        token = Int64(tok_i32)
        tidx = Int32(cute.arch.thread_idx()[0])
        lane = tidx & Int32(31)
        warp = tidx >> Int32(5)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        sums = storage.sums.get_tensor(
            cute.make_layout((_HEAD_REDUCTIONS, self.warps), stride=(self.warps, 1))
        )
        norm_sums = storage.norm_sums.get_tensor(
            cute.make_layout((self.warps,), stride=(1,))
        )

        if const_expr(self.use_pdl and live_rows_ptr is None):
            cute.arch.griddepcontrol_wait()

        r_vecs = cute.make_rmem_tensor(
            cute.make_layout(
                (self.vec_iters if self.cache_r else 1, 4, self.u_count),
                stride=(4 * self.u_count, self.u_count, 1),
            ),
            Uint32,
        )
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        acc2 = Float32(0.0)
        acc3 = Float32(0.0)
        acc4 = Float32(0.0)

        h_bytes = Int64(self.hidden * 2)
        prmt_sel = Int32(0x3244) if ((lane & Int32(1)) != Int32(0)) else Int32(0x1044)
        for it in cutlass.range_constexpr(self.vec_iters):
            v_idx = it * self.threads + tidx
            if const_expr(self.exact_vecs) or v_idx < Int32(self.total_vecs):
                h_off = Int64(v_idx) * Int64(self.vec_elems)
                r_base = r_addr + (token * Int64(4 * self.hidden) + h_off) * Int64(2)
                warp_h = Int64((it * self.threads + warp * 32) * self.vec_elems)
                for s_id in cutlass.range_constexpr(4):
                    if const_expr(self.vec_elems == 8):
                        u0, u1, u2, u3 = (
                            ld_global_v4_u32(r_base + Int64(s_id) * h_bytes)
                            if const_expr(self.use_pdl)
                            else _ld_global_v4_u32_fast(r_base + Int64(s_id) * h_bytes)
                        )
                        if const_expr(self.cache_r):
                            r_vecs[it, s_id, 0] = u0
                            r_vecs[it, s_id, 1] = u1
                            r_vecs[it, s_id, 2] = u2
                            r_vecs[it, s_id, 3] = u3
                        r0a, r0b = _bf16_lo(u0), _bf16_hi(u0)
                        r1a, r1b = _bf16_lo(u1), _bf16_hi(u1)
                        r2a, r2b = _bf16_lo(u2), _bf16_hi(u2)
                        r3a, r3b = _bf16_lo(u3), _bf16_hi(u3)
                        acc0 = acc0 + (
                            r0a * r0a + r0b * r0b + r1a * r1a + r1b * r1b
                            + r2a * r2a + r2b * r2b + r3a * r3a + r3b * r3b
                        )
                        if const_expr(self.fn_col_major and self.coalesced_fn):
                            fn_w = fn_addr + (Int64(s_id * self.hidden) + warp_h) * Int64(16)
                            for c_blk in cutlass.range_constexpr(8):
                                f0, f1, f2, f3 = _ld_global_nc_v4_f32(
                                    fn_w + Int64(c_blk * 32 + lane) * Int64(16)
                                )
                                src_lane = Int32(c_blk * 4) + (lane >> Int32(3))
                                su0 = Uint32(cute.arch.shuffle_sync(u0, src_lane))
                                su1 = Uint32(cute.arch.shuffle_sync(u1, src_lane))
                                su2 = Uint32(cute.arch.shuffle_sync(u2, src_lane))
                                su3 = Uint32(cute.arch.shuffle_sync(u3, src_lane))
                                lo_u = su1 if ((lane & Int32(2)) != Int32(0)) else su0
                                hi_u = su3 if ((lane & Int32(2)) != Int32(0)) else su2
                                u_pick = hi_u if ((lane & Int32(4)) != Int32(0)) else lo_u
                                rv = _prmt_bf16_pick(u_pick, prmt_sel)
                                acc1 = acc1 + f0 * rv
                                acc2 = acc2 + f1 * rv
                                acc3 = acc3 + f2 * rv
                                acc4 = acc4 + f3 * rv
                        elif const_expr(self.fn_col_major):
                            fn_s = fn_addr + (Int64(s_id * self.hidden) + h_off) * Int64(16)
                            for u_idx, (ra, rb) in ((0, (r0a, r0b)), (1, (r1a, r1b)), (2, (r2a, r2b)), (3, (r3a, r3b))):
                                f0a, f1a, f2a, f3a = _ld_global_nc_v4_f32(fn_s + Int64(u_idx * 32))
                                f0b, f1b, f2b, f3b = _ld_global_nc_v4_f32(fn_s + Int64(u_idx * 32 + 16))
                                acc1 = acc1 + f0a * ra + f0b * rb
                                acc2 = acc2 + f1a * ra + f1b * rb
                                acc3 = acc3 + f2a * ra + f2b * rb
                                acc4 = acc4 + f3a * ra + f3b * rb
                        else:
                            k_off = Int64(s_id * self.hidden) + h_off
                            stride_w = Int64(4 * self.hidden * 4)
                            row0 = fn_addr + k_off * Int64(4)
                            w00, w01, w02, w03 = _ld_global_nc_v4_f32(row0)
                            w04, w05, w06, w07 = _ld_global_nc_v4_f32(row0 + Int64(16))
                            acc1 = acc1 + (w00 * r0a + w01 * r0b + w02 * r1a + w03 * r1b + w04 * r2a + w05 * r2b + w06 * r3a + w07 * r3b)
                            w10, w11, w12, w13 = _ld_global_nc_v4_f32(row0 + stride_w)
                            w14, w15, w16, w17 = _ld_global_nc_v4_f32(row0 + stride_w + Int64(16))
                            acc2 = acc2 + (w10 * r0a + w11 * r0b + w12 * r1a + w13 * r1b + w14 * r2a + w15 * r2b + w16 * r3a + w17 * r3b)
                            w20, w21, w22, w23 = _ld_global_nc_v4_f32(row0 + Int64(2) * stride_w)
                            w24, w25, w26, w27 = _ld_global_nc_v4_f32(row0 + Int64(2) * stride_w + Int64(16))
                            acc3 = acc3 + (w20 * r0a + w21 * r0b + w22 * r1a + w23 * r1b + w24 * r2a + w25 * r2b + w26 * r3a + w27 * r3b)
                            w30, w31, w32, w33 = _ld_global_nc_v4_f32(row0 + Int64(3) * stride_w)
                            w34, w35, w36, w37 = _ld_global_nc_v4_f32(row0 + Int64(3) * stride_w + Int64(16))
                            acc4 = acc4 + (w30 * r0a + w31 * r0b + w32 * r1a + w33 * r1b + w34 * r2a + w35 * r2b + w36 * r3a + w37 * r3b)
                    elif const_expr(self.vec_elems == 4):
                        u0, u1 = (
                            ld_global_v2_u32(r_base + Int64(s_id) * h_bytes)
                            if const_expr(self.use_pdl)
                            else _ld_global_v2_u32_fast(r_base + Int64(s_id) * h_bytes)
                        )
                        if const_expr(self.cache_r):
                            r_vecs[it, s_id, 0] = u0
                            r_vecs[it, s_id, 1] = u1
                        r0a, r0b = _bf16_lo(u0), _bf16_hi(u0)
                        r1a, r1b = _bf16_lo(u1), _bf16_hi(u1)
                        acc0 = acc0 + (r0a * r0a + r0b * r0b + r1a * r1a + r1b * r1b)
                        if const_expr(self.fn_col_major and self.coalesced_fn):
                            fn_w = fn_addr + (Int64(s_id * self.hidden) + warp_h) * Int64(16)
                            for c_blk in cutlass.range_constexpr(4):
                                f0, f1, f2, f3 = _ld_global_nc_v4_f32(
                                    fn_w + Int64(c_blk * 32 + lane) * Int64(16)
                                )
                                src_lane = Int32(c_blk * 8) + (lane >> Int32(2))
                                su0 = Uint32(cute.arch.shuffle_sync(u0, src_lane))
                                su1 = Uint32(cute.arch.shuffle_sync(u1, src_lane))
                                u_pick = su1 if ((lane & Int32(2)) != Int32(0)) else su0
                                rv = _prmt_bf16_pick(u_pick, prmt_sel)
                                acc1 = acc1 + f0 * rv
                                acc2 = acc2 + f1 * rv
                                acc3 = acc3 + f2 * rv
                                acc4 = acc4 + f3 * rv
                        elif const_expr(self.fn_col_major):
                            fn_s = fn_addr + (Int64(s_id * self.hidden) + h_off) * Int64(16)
                            for u_idx, (ra, rb) in ((0, (r0a, r0b)), (1, (r1a, r1b))):
                                f0a, f1a, f2a, f3a = _ld_global_nc_v4_f32(fn_s + Int64(u_idx * 32))
                                f0b, f1b, f2b, f3b = _ld_global_nc_v4_f32(fn_s + Int64(u_idx * 32 + 16))
                                acc1 = acc1 + f0a * ra + f0b * rb
                                acc2 = acc2 + f1a * ra + f1b * rb
                                acc3 = acc3 + f2a * ra + f2b * rb
                                acc4 = acc4 + f3a * ra + f3b * rb
                        else:
                            k_off = Int64(s_id * self.hidden) + h_off
                            stride_w = Int64(4 * self.hidden * 4)
                            row0 = fn_addr + k_off * Int64(4)
                            w00, w01, w02, w03 = _ld_global_nc_v4_f32(row0)
                            acc1 = acc1 + (w00 * r0a + w01 * r0b + w02 * r1a + w03 * r1b)
                            w10, w11, w12, w13 = _ld_global_nc_v4_f32(row0 + stride_w)
                            acc2 = acc2 + (w10 * r0a + w11 * r0b + w12 * r1a + w13 * r1b)
                            w20, w21, w22, w23 = _ld_global_nc_v4_f32(row0 + Int64(2) * stride_w)
                            acc3 = acc3 + (w20 * r0a + w21 * r0b + w22 * r1a + w23 * r1b)
                            w30, w31, w32, w33 = _ld_global_nc_v4_f32(row0 + Int64(3) * stride_w)
                            acc4 = acc4 + (w30 * r0a + w31 * r0b + w32 * r1a + w33 * r1b)
                    else:
                        u0 = (
                            _ld_global_u32_ordered(r_base + Int64(s_id) * h_bytes)
                            if const_expr(self.use_pdl)
                            else _ld_global_u32_fast(r_base + Int64(s_id) * h_bytes)
                        )
                        if const_expr(self.cache_r):
                            r_vecs[it, s_id, 0] = u0
                        r0a, r0b = _bf16_lo(u0), _bf16_hi(u0)
                        acc0 = acc0 + (r0a * r0a + r0b * r0b)
                        if const_expr(self.fn_col_major and self.coalesced_fn):
                            fn_w = fn_addr + (Int64(s_id * self.hidden) + warp_h) * Int64(16)
                            for c_blk in cutlass.range_constexpr(2):
                                f0, f1, f2, f3 = _ld_global_nc_v4_f32(
                                    fn_w + Int64(c_blk * 32 + lane) * Int64(16)
                                )
                                src_lane = Int32(c_blk * 16) + (lane >> Int32(1))
                                u_pick = Uint32(cute.arch.shuffle_sync(u0, src_lane))
                                rv = _prmt_bf16_pick(u_pick, prmt_sel)
                                acc1 = acc1 + f0 * rv
                                acc2 = acc2 + f1 * rv
                                acc3 = acc3 + f2 * rv
                                acc4 = acc4 + f3 * rv
                        elif const_expr(self.fn_col_major):
                            fn_s = fn_addr + (Int64(s_id * self.hidden) + h_off) * Int64(16)
                            f0a, f1a, f2a, f3a = _ld_global_nc_v4_f32(fn_s)
                            f0b, f1b, f2b, f3b = _ld_global_nc_v4_f32(fn_s + Int64(16))
                            acc1 = acc1 + f0a * r0a + f0b * r0b
                            acc2 = acc2 + f1a * r0a + f1b * r0b
                            acc3 = acc3 + f2a * r0a + f2b * r0b
                            acc4 = acc4 + f3a * r0a + f3b * r0b
                        else:
                            k_off = Int64(s_id * self.hidden) + h_off
                            stride_w = Int64(4 * self.hidden * 4)
                            row0 = fn_addr + k_off * Int64(4)
                            w00 = ld_global_nc_f32(row0)
                            w01 = ld_global_nc_f32(row0 + Int64(4))
                            acc1 = acc1 + w00 * r0a + w01 * r0b
                            w10 = ld_global_nc_f32(row0 + stride_w)
                            w11 = ld_global_nc_f32(row0 + stride_w + Int64(4))
                            acc2 = acc2 + w10 * r0a + w11 * r0b
                            w20 = ld_global_nc_f32(row0 + Int64(2) * stride_w)
                            w21 = ld_global_nc_f32(row0 + Int64(2) * stride_w + Int64(4))
                            acc3 = acc3 + w20 * r0a + w21 * r0b
                            w30 = ld_global_nc_f32(row0 + Int64(3) * stride_w)
                            w31 = ld_global_nc_f32(row0 + Int64(3) * stride_w + Int64(4))
                            acc4 = acc4 + w30 * r0a + w31 * r0b

        acc0 = _warp_sum(acc0)
        acc1 = _warp_sum(acc1)
        acc2 = _warp_sum(acc2)
        acc3 = _warp_sum(acc3)
        acc4 = _warp_sum(acc4)
        if lane == Int32(0):
            sums[0, warp] = acc0
            sums[1, warp] = acc1
            sums[2, warp] = acc2
            sums[3, warp] = acc3
            sums[4, warp] = acc4
        cute.arch.sync_threads()

        # Reduce across warps: use warp butterfly + shuffle for 0..4
        tot0 = Float32(0.0)
        tot1 = Float32(0.0)
        tot2 = Float32(0.0)
        tot3 = Float32(0.0)
        tot4 = Float32(0.0)
        if lane < Int32(self.warps):
            tot0 = Float32(sums[0, lane])
            tot1 = Float32(sums[1, lane])
            tot2 = Float32(sums[2, lane])
            tot3 = Float32(sums[3, lane])
            tot4 = Float32(sums[4, lane])
        tot0 = _warp_sum(tot0)
        tot1 = _warp_sum(tot1)
        tot2 = _warp_sum(tot2)
        tot3 = _warp_sum(tot3)
        tot4 = _warp_sum(tot4)

        hc_scale = ld_global_nc_f32(scale_addr)
        b_lane = Float32(0.0)
        if lane < Int32(4):
            b_lane = ld_global_nc_f32(base_addr + Int64(lane) * Int64(4))

        input_rms = cute.math.rsqrt(
            tot0 / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=False
        )
        my_mix = Float32(0.0)
        if lane == Int32(0):
            my_mix = tot1
        elif lane == Int32(1):
            my_mix = tot2
        elif lane == Int32(2):
            my_mix = tot3
        elif lane == Int32(3):
            my_mix = tot4
        my_pre = Float32(0.0)
        if lane < Int32(4):
            logit = my_mix * input_rms * hc_scale + b_lane
            my_pre = Float32(1.0) / (
                Float32(1.0) + cute.math.exp(-logit, fastmath=False)
            ) + Float32(self.hc_eps)
        p0 = Float32(cute.arch.shuffle_sync(my_pre, Int32(0)))
        p1 = Float32(cute.arch.shuffle_sync(my_pre, Int32(1)))
        p2 = Float32(cute.arch.shuffle_sync(my_pre, Int32(2)))
        p3 = Float32(cute.arch.shuffle_sync(my_pre, Int32(3)))

        # Pass 2: contract (from register cache if cache_r, else vectorized L2 re-read) -> exact BF16 boundary -> RMSNorm
        yc_vecs = cute.make_rmem_tensor(
            cute.make_layout((self.vec_iters, self.u_count), stride=(self.u_count, 1)),
            Uint32,
        )
        sq_c = Float32(0.0)
        c_tok = collapsed_addr + token * Int64(self.hidden * 2)
        for it in cutlass.range_constexpr(self.vec_iters):
            v_idx = it * self.threads + tidx
            if const_expr(self.exact_vecs) or v_idx < Int32(self.total_vecs):
                h_off = Int64(v_idx) * Int64(self.vec_elems)
                r_base = r_addr + (token * Int64(4 * self.hidden) + h_off) * Int64(2)
                if const_expr(self.cache_r):
                    for u_idx in cutlass.range_constexpr(self.u_count):
                        r0a, r0b = bfloat2_to_float2_scaled(r_vecs[it, 0, u_idx], Float32(1.0))
                        r1a, r1b = bfloat2_to_float2_scaled(r_vecs[it, 1, u_idx], Float32(1.0))
                        r2a, r2b = bfloat2_to_float2_scaled(r_vecs[it, 2, u_idx], Float32(1.0))
                        r3a, r3b = bfloat2_to_float2_scaled(r_vecs[it, 3, u_idx], Float32(1.0))
                        yp = pack_f32x2_to_bfloat2_rn(
                            p0 * r0a + p1 * r1a + p2 * r2a + p3 * r3a,
                            p0 * r0b + p1 * r1b + p2 * r2b + p3 * r3b,
                        )
                        yc_vecs[it, u_idx] = yp
                        ya, yb = _bf16_lo(yp), _bf16_hi(yp)
                        sq_c = sq_c + ya * ya + yb * yb
                else:
                    if const_expr(self.vec_elems == 8):
                        r0s = ld_global_v4_u32(r_base)
                        r1s = ld_global_v4_u32(r_base + h_bytes)
                        r2s = ld_global_v4_u32(r_base + Int64(2) * h_bytes)
                        r3s = ld_global_v4_u32(r_base + Int64(3) * h_bytes)
                    elif const_expr(self.vec_elems == 4):
                        r0s = ld_global_v2_u32(r_base)
                        r1s = ld_global_v2_u32(r_base + h_bytes)
                        r2s = ld_global_v2_u32(r_base + Int64(2) * h_bytes)
                        r3s = ld_global_v2_u32(r_base + Int64(3) * h_bytes)
                    else:
                        r0s = (_ld_global_u32_ordered(r_base),)
                        r1s = (_ld_global_u32_ordered(r_base + h_bytes),)
                        r2s = (_ld_global_u32_ordered(r_base + Int64(2) * h_bytes),)
                        r3s = (_ld_global_u32_ordered(r_base + Int64(3) * h_bytes),)
                    for u_idx in cutlass.range_constexpr(self.u_count):
                        r0a, r0b = bfloat2_to_float2_scaled(r0s[u_idx], Float32(1.0))
                        r1a, r1b = bfloat2_to_float2_scaled(r1s[u_idx], Float32(1.0))
                        r2a, r2b = bfloat2_to_float2_scaled(r2s[u_idx], Float32(1.0))
                        r3a, r3b = bfloat2_to_float2_scaled(r3s[u_idx], Float32(1.0))
                        yp = pack_f32x2_to_bfloat2_rn(
                            p0 * r0a + p1 * r1a + p2 * r2a + p3 * r3a,
                            p0 * r0b + p1 * r1b + p2 * r2b + p3 * r3b,
                        )
                        yc_vecs[it, u_idx] = yp
                        ya, yb = _bf16_lo(yp), _bf16_hi(yp)
                        sq_c = sq_c + ya * ya + yb * yb
                if const_expr(self.store_collapsed):
                    if const_expr(self.vec_elems == 8):
                        st_global_v4_u32(
                            c_tok + h_off * Int64(2),
                            yc_vecs[it, 0], yc_vecs[it, 1], yc_vecs[it, 2], yc_vecs[it, 3],
                        )
                    elif const_expr(self.vec_elems == 4):
                        st_global_v2_u32(
                            c_tok + h_off * Int64(2), yc_vecs[it, 0], yc_vecs[it, 1]
                        )
                    else:
                        st_global_u32(c_tok + h_off * Int64(2), yc_vecs[it, 0])

        nw_vecs = cute.make_rmem_tensor(
            cute.make_layout((self.vec_iters, self.u_count), stride=(self.u_count, 1)),
            Uint32,
        )
        for it in cutlass.range_constexpr(self.vec_iters):
            v_idx = it * self.threads + tidx
            if const_expr(self.exact_vecs) or v_idx < Int32(self.total_vecs):
                h_off = Int64(v_idx) * Int64(self.vec_elems)
                if const_expr(self.vec_elems == 8):
                    a, b, c, d = ld_global_nc_v4_u32(norm_addr + h_off * Int64(2))
                    nw_vecs[it, 0], nw_vecs[it, 1], nw_vecs[it, 2], nw_vecs[it, 3] = a, b, c, d
                elif const_expr(self.vec_elems == 4):
                    a, b = ld_global_nc_v2_u32(norm_addr + h_off * Int64(2))
                    nw_vecs[it, 0], nw_vecs[it, 1] = a, b
                else:
                    nw_vecs[it, 0] = ld_global_nc_u32(norm_addr + h_off * Int64(2))

        sq_c = _warp_sum(sq_c)
        if lane == Int32(0):
            norm_sums[warp] = sq_c
        cute.arch.sync_threads()

        w_val = Float32(0.0)
        if lane < Int32(self.warps):
            w_val = Float32(norm_sums[lane])
        total_sq = _warp_sum(w_val)
        output_rms = cute.math.rsqrt(
            total_sq / Float32(self.hidden) + Float32(self.norm_eps), fastmath=False
        )

        y_tok = out_addr + token * Int64(self.hidden * 2)
        for it in cutlass.range_constexpr(self.vec_iters):
            v_idx = it * self.threads + tidx
            if const_expr(self.exact_vecs) or v_idx < Int32(self.total_vecs):
                h_off = Int64(v_idx) * Int64(self.vec_elems)
                o_arr = cute.make_rmem_tensor(
                    cute.make_layout((self.u_count,), stride=(1,)), Uint32
                )
                for u_idx in cutlass.range_constexpr(self.u_count):
                    ya, yb = bfloat2_to_float2_scaled(yc_vecs[it, u_idx], output_rms)
                    nwa, nwb = bfloat2_to_float2_scaled(nw_vecs[it, u_idx], Float32(1.0))
                    o_arr[u_idx] = pack_f32x2_to_bfloat2_rn(ya * nwa, yb * nwb)
                if const_expr(self.vec_elems == 8):
                    st_global_v4_u32(
                        y_tok + h_off * Int64(2),
                        o_arr[0], o_arr[1], o_arr[2], o_arr[3],
                    )
                elif const_expr(self.vec_elems == 4):
                    st_global_v2_u32(y_tok + h_off * Int64(2), o_arr[0], o_arr[1])
                else:
                    st_global_u32(y_tok + h_off * Int64(2), o_arr[0])

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _load_vec_u32(
    base_ptr: Int64,
    vec_elems: cutlass.Constexpr[int],
    ordered: cutlass.Constexpr[bool],
    use_l2hint: cutlass.Constexpr[bool],
    policy: Uint64,
):
    if const_expr(vec_elems == 8):
        if const_expr(use_l2hint):
            return ld_global_v4_u32_l2hint(base_ptr, policy)
        if const_expr(ordered):
            return ld_global_v4_u32(base_ptr)
        return _ld_global_v4_u32_fast(base_ptr)
    if const_expr(vec_elems == 4):
        if const_expr(use_l2hint):
            a, b = ld_global_v2_u32_l2hint(base_ptr, policy)
        elif const_expr(ordered):
            a, b = ld_global_v2_u32(base_ptr)
        else:
            a, b = _ld_global_v2_u32_fast(base_ptr)
        return a, b, Uint32(0), Uint32(0)
    if const_expr(use_l2hint):
        a = ld_global_u32_l2hint(base_ptr, policy)
    elif const_expr(ordered):
        a = _ld_global_u32_ordered(base_ptr)
    else:
        a = _ld_global_u32_fast(base_ptr)
    return a, Uint32(0), Uint32(0), Uint32(0)


@cute.jit
def _store_vec_u32(
    base_ptr: Int64,
    vec_elems: cutlass.Constexpr[int],
    u0: Uint32,
    u1: Uint32,
    u2: Uint32,
    u3: Uint32,
    use_l2hint: cutlass.Constexpr[bool],
    policy: Uint64,
) -> None:
    if const_expr(vec_elems == 8):
        if const_expr(use_l2hint):
            st_global_v4_u32_l2hint(base_ptr, u0, u1, u2, u3, policy)
        else:
            st_global_v4_u32(base_ptr, u0, u1, u2, u3)
    elif const_expr(vec_elems == 4):
        if const_expr(use_l2hint):
            st_global_v2_u32_l2hint(base_ptr, u0, u1, policy)
        else:
            st_global_v2_u32(base_ptr, u0, u1)
    else:
        if const_expr(use_l2hint):
            st_global_u32_l2hint(base_ptr, u0, policy)
        else:
            st_global_u32(base_ptr, u0)


@lru_cache(maxsize=8)
def _split_partial_storage_cls():
    class HeadSplitPartialStorage:
        pass

    HeadSplitPartialStorage.__annotations__ = {
        "s_fn": cute.struct.Align[cute.struct.MemRange[Float32, 8 * 4 * 33], 16],
    }
    return cute.struct(HeadSplitPartialStorage)


@lru_cache(maxsize=16)
def _split_finalize_storage_cls(splits: int, warps: int):
    class HeadSplitFinalizeStorage:
        pass

    HeadSplitFinalizeStorage.__annotations__ = {
        "s_raw": cute.struct.Align[cute.struct.MemRange[Float32, int(splits) * 5], 16],
        "s_part": cute.struct.Align[cute.struct.MemRange[Float32, 5], 16],
        "norm_sums": cute.struct.Align[cute.struct.MemRange[Float32, int(warps)], 16],
    }
    return cute.struct(HeadSplitFinalizeStorage)


@cute.jit
def _head_chunk_live_rows(
    rows: Int32,
    total_rows: Int32,
    row_offset: Int32,
    live_rows_ptr: cute.Pointer,
) -> Int32:
    eff = load_live_rows(total_rows, live_rows_ptr) - row_offset
    if eff < Int32(0):
        eff = Int32(0)
    elif eff > rows:
        eff = rows
    return cute.arch.make_warp_uniform(eff)


class MhcHeadSplitPartialKernel:
    """Split-H persistent 128-bit partial projection for mHC head (writes [rows, S, 5] into out).

    PDL contract (``use_pdl=True``): static weight matrix ``fn`` is prefetched
    ahead of ``griddepcontrol_wait()`` and must remain static/ready before the
    preceding PDL-enabled launch; when ``wait_pdl=True``, dynamic activation
    ``residual`` loads occur strictly after ``griddepcontrol_wait()``.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        fn_col_major: bool = False,
        max_m_tiles: int = 8,
        split_first: bool = False,
        use_pdl: bool = True,
        wait_pdl: bool = False,
        double_buf: bool = True,
    ):
        self.hidden = int(hidden_size)
        if self.hidden <= 0 or self.hidden % 64 != 0:
            raise ValueError(f"MhcHeadSplitPartialKernel hidden {self.hidden} must divide by 64")
        self.splits = self.hidden // 64
        self.fn_col_major = bool(fn_col_major)
        self.max_m_tiles = int(max_m_tiles)
        self.split_first = bool(split_first)
        self.use_pdl = bool(use_pdl)
        self.wait_pdl = bool(wait_pdl)
        self.double_buf = bool(double_buf)

    @cute.jit
    def _launch(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
    ):
        if rows > Int32(0):
            m_tiles_total = (rows + Int32(7)) // Int32(8)
            grid_m = m_tiles_total
            if const_expr(self.max_m_tiles > 0):
                if grid_m > Int32(self.max_m_tiles):
                    grid_m = Int32(self.max_m_tiles)
            grid = (
                (Int32(self.splits), grid_m, Int32(1))
                if const_expr(self.split_first)
                else (grid_m, Int32(self.splits), Int32(1))
            )
            if const_expr(live_rows_ptr is None):
                self.kernel(
                    Int64(residual.toint()),
                    Int64(fn.toint()),
                    Int64(out.toint()),
                    rows,
                    m_tiles_total,
                    grid_m,
                ).launch(
                    grid=grid,
                    block=(256, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )
            else:
                self.kernel(
                    Int64(residual.toint()),
                    Int64(fn.toint()),
                    Int64(out.toint()),
                    rows,
                    m_tiles_total,
                    grid_m,
                    live_rows_ptr,
                    rows if const_expr(total_rows is None) else total_rows,
                    Int32(0) if const_expr(row_offset is None) else row_offset,
                ).launch(
                    grid=grid,
                    block=(256, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(residual, fn, out, rows, stream)

    @cute.kernel
    def kernel(
        self,
        r_addr: Int64,
        fn_addr: Int64,
        out_addr: Int64,
        rows: Int32,
        m_tiles_total: Int32,
        grid_m: Int32,
        live_rows_ptr: cute.Pointer | None = None,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
    ):
        bx, by, _ = cute.arch.block_idx()
        split = Int32(bx if const_expr(self.split_first) else by)
        m_tile0 = Int32(by if const_expr(self.split_first) else bx)
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        stream_id = lane >> Int32(3)
        sub = lane & Int32(7)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_split_partial_storage_cls())
        s_fn = storage.s_fn.get_tensor(
            cute.make_layout((8, 4, 33), stride=(4 * 33, 33, 1))
        )

        h_base = Int64(split) * Int64(64)
        if const_expr(self.fn_col_major):
            ls_id = tidx >> Int32(6)
            lh = tidx & Int32(63)
            fn_off = (
                (Int64(ls_id) * Int64(self.hidden) + h_base + Int64(lh)) * Int64(4)
            ) * Int64(4)
            f0, f1, f2, f3 = _ld_global_nc_v4_f32(fn_addr + fn_off)
        else:
            mix_ld = tidx >> Int32(6)
            k0 = (tidx & Int32(63)) * Int32(4)
            ls_id = k0 >> Int32(6)
            lh0 = k0 & Int32(63)
            fn_off = (
                Int64(mix_ld) * Int64(4 * self.hidden)
                + Int64(ls_id) * Int64(self.hidden)
                + h_base
                + Int64(lh0)
            ) * Int64(4)
            f0, f1, f2, f3 = _ld_global_nc_v4_f32(fn_addr + fn_off)

        if const_expr(self.wait_pdl and self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(live_rows_ptr is not None):
            rows = _head_chunk_live_rows(rows, total_rows, row_offset, live_rows_ptr)
            if m_tile0 * Int32(8) >= rows:
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                exit_thread()
            m_tiles_total = (rows + Int32(7)) // Int32(8)

        if const_expr(self.fn_col_major):
            dst_lane = tidx >> Int32(3)
            j_st = tidx & Int32(7)
            s_fn[j_st, 0, dst_lane] = f0
            s_fn[j_st, 1, dst_lane] = f1
            s_fn[j_st, 2, dst_lane] = f2
            s_fn[j_st, 3, dst_lane] = f3
        else:
            k0 = (tidx & Int32(63)) * Int32(4)
            mix_ld = tidx >> Int32(6)
            dst_lane = k0 >> Int32(3)
            j0 = (k0 & Int32(63)) & Int32(7)
            s_fn[j0, mix_ld, dst_lane] = f0
            s_fn[j0 + Int32(1), mix_ld, dst_lane] = f1
            s_fn[j0 + Int32(2), mix_ld, dst_lane] = f2
            s_fn[j0 + Int32(3), mix_ld, dst_lane] = f3

        cute.arch.sync_threads()

        w = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(4, 1)), Float32)
        for j in cutlass.range_constexpr(8):
            for m in cutlass.range_constexpr(4):
                w[j, m] = Float32(s_fn[j, m, lane])

        col_off = Int64(stream_id) * Int64(self.hidden) + h_base + Int64(sub * 8)
        out_row_bytes = Int64(self.hidden * 2)
        split_out_off = Int64(split) * Int64(20)

        u0 = Uint32(0)
        u1 = Uint32(0)
        u2 = Uint32(0)
        u3 = Uint32(0)
        if const_expr(self.double_buf):
            tok0 = m_tile0 * Int32(8) + warp
            if tok0 < rows:
                r_ptr0 = r_addr + (Int64(tok0) * Int64(4 * self.hidden) + col_off) * Int64(2)
                if const_expr(self.wait_pdl and self.use_pdl):
                    u0, u1, u2, u3 = ld_global_v4_u32(r_ptr0)
                else:
                    u0, u1, u2, u3 = _ld_global_v4_u32_fast(r_ptr0)

        m_tile = m_tile0
        while m_tile < m_tiles_total:
            tok = m_tile * Int32(8) + warp
            nu0 = Uint32(0)
            nu1 = Uint32(0)
            nu2 = Uint32(0)
            nu3 = Uint32(0)
            if const_expr(self.double_buf):
                next_m = m_tile + grid_m
                next_tok = next_m * Int32(8) + warp
                if next_m < m_tiles_total and next_tok < rows:
                    r_ptr_n = r_addr + (Int64(next_tok) * Int64(4 * self.hidden) + col_off) * Int64(2)
                    if const_expr(self.wait_pdl and self.use_pdl):
                        nu0, nu1, nu2, nu3 = ld_global_v4_u32(r_ptr_n)
                    else:
                        nu0, nu1, nu2, nu3 = _ld_global_v4_u32_fast(r_ptr_n)
            else:
                if tok < rows:
                    r_ptr = r_addr + (Int64(tok) * Int64(4 * self.hidden) + col_off) * Int64(2)
                    if const_expr(self.wait_pdl and self.use_pdl):
                        u0, u1, u2, u3 = ld_global_v4_u32(r_ptr)
                    else:
                        u0, u1, u2, u3 = _ld_global_v4_u32_fast(r_ptr)

            if tok < rows:
                r0, r1 = _bf16_lo(u0), _bf16_hi(u0)
                r2, r3 = _bf16_lo(u1), _bf16_hi(u1)
                r4, r5 = _bf16_lo(u2), _bf16_hi(u2)
                r6, r7 = _bf16_lo(u3), _bf16_hi(u3)
                sq = ((r0 * r0 + r1 * r1) + (r2 * r2 + r3 * r3)) + (
                    (r4 * r4 + r5 * r5) + (r6 * r6 + r7 * r7)
                )
                d0 = ((w[0, 0] * r0 + w[1, 0] * r1) + (w[2, 0] * r2 + w[3, 0] * r3)) + (
                    (w[4, 0] * r4 + w[5, 0] * r5) + (w[6, 0] * r6 + w[7, 0] * r7)
                )
                d1 = ((w[0, 1] * r0 + w[1, 1] * r1) + (w[2, 1] * r2 + w[3, 1] * r3)) + (
                    (w[4, 1] * r4 + w[5, 1] * r5) + (w[6, 1] * r6 + w[7, 1] * r7)
                )
                d2 = ((w[0, 2] * r0 + w[1, 2] * r1) + (w[2, 2] * r2 + w[3, 2] * r3)) + (
                    (w[4, 2] * r4 + w[5, 2] * r5) + (w[6, 2] * r6 + w[7, 2] * r7)
                )
                d3 = ((w[0, 3] * r0 + w[1, 3] * r1) + (w[2, 3] * r2 + w[3, 3] * r3)) + (
                    (w[4, 3] * r4 + w[5, 3] * r5) + (w[6, 3] * r6 + w[7, 3] * r7)
                )
                sq = _warp_sum(sq)
                d0 = _warp_sum(d0)
                d1 = _warp_sum(d1)
                d2 = _warp_sum(d2)
                d3 = _warp_sum(d3)
                if lane < Int32(5):
                    val = sq
                    if lane == Int32(1):
                        val = d0
                    elif lane == Int32(2):
                        val = d1
                    elif lane == Int32(3):
                        val = d2
                    elif lane == Int32(4):
                        val = d3
                    st_global_f32(
                        out_addr + Int64(tok) * out_row_bytes + split_out_off + Int64(lane) * Int64(4),
                        val,
                    )

            if const_expr(self.double_buf):
                u0, u1, u2, u3 = nu0, nu1, nu2, nu3
            m_tile = m_tile + grid_m

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class MhcHeadSplitFinalizeKernel:
    """Split-H finalize for mHC head: reduces [S, 5] partials from out, collapses residual, RMSNorm."""

    def __init__(
        self,
        *,
        hidden_size: int,
        rms_eps: float,
        hc_eps: float,
        norm_eps: float,
        store_collapsed: bool = False,
        threads: int = 512,
        vec_elems: int = 8,
        use_pdl: bool = True,
        preload_r: bool = True,
        evict_out_min_rows: int = -1,
        evict_r_min_rows: int = -1,
    ):
        self.hidden = int(hidden_size)
        if self.hidden <= 0 or self.hidden % 64 != 0:
            raise ValueError(f"MhcHeadSplitFinalizeKernel hidden {self.hidden} must divide by 64")
        self.splits = self.hidden // 64
        self.threads = int(threads)
        self.vec_elems = int(vec_elems)
        if self.vec_elems not in (2, 4, 8):
            raise ValueError(f"vec_elems must be 2, 4, or 8, got {self.vec_elems}")
        if self.threads <= 0 or self.threads % 32 != 0 or self.threads > 1024:
            raise ValueError(f"threads must be a multiple of 32 in 32..1024, got {self.threads}")
        if self.threads < 160:
            raise ValueError(f"MhcHeadSplitFinalizeKernel requires threads >= 160 (5 warps), got {self.threads}")
        if self.hidden % self.vec_elems != 0:
            raise ValueError(f"hidden {self.hidden} must divide by {self.vec_elems}")
        self.total_vecs = self.hidden // self.vec_elems
        self.vec_iters = (self.total_vecs + self.threads - 1) // self.threads
        self.exact_vecs = (self.total_vecs % self.threads) == 0
        self.u_count = self.vec_elems // 2
        self.warps = self.threads // 32
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.norm_eps = float(norm_eps)
        self.store_collapsed = bool(store_collapsed)
        self.use_pdl = bool(use_pdl)
        self.preload_r = bool(preload_r)
        self.evict_out_min_rows = int(evict_out_min_rows)
        self.evict_r_min_rows = int(evict_r_min_rows)

    @cute.jit
    def _launch(
        self,
        residual: cute.Pointer,
        scale: cute.Pointer,
        base: cute.Pointer,
        norm: cute.Pointer,
        collapsed: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        total_rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        row_offset: Int32 | None = None,
    ):
        if rows > Int32(0):
            evict_out_flag = Int32(0)
            if const_expr(self.evict_out_min_rows >= 0):
                if total_rows >= Int32(self.evict_out_min_rows):
                    evict_out_flag = Int32(1)
            evict_r_flag = Int32(0)
            if const_expr(self.evict_r_min_rows >= 0):
                if total_rows >= Int32(self.evict_r_min_rows):
                    evict_r_flag = Int32(1)
            if const_expr(live_rows_ptr is None):
                self.kernel(
                    Int64(residual.toint()),
                    Int64(scale.toint()),
                    Int64(base.toint()),
                    Int64(norm.toint()),
                    Int64(collapsed.toint()),
                    Int64(out.toint()),
                    evict_out_flag,
                    evict_r_flag,
                ).launch(
                    grid=(rows, 1, 1),
                    block=(self.threads, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )
            else:
                self.kernel(
                    Int64(residual.toint()),
                    Int64(scale.toint()),
                    Int64(base.toint()),
                    Int64(norm.toint()),
                    Int64(collapsed.toint()),
                    Int64(out.toint()),
                    evict_out_flag,
                    evict_r_flag,
                    rows,
                    total_rows,
                    Int32(0) if const_expr(row_offset is None) else row_offset,
                    live_rows_ptr,
                ).launch(
                    grid=(rows, 1, 1),
                    block=(self.threads, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        scale: cute.Pointer,
        base: cute.Pointer,
        norm: cute.Pointer,
        collapsed: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        total_rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(residual, scale, base, norm, collapsed, out, rows, total_rows, stream)

    @cute.kernel
    def kernel(
        self,
        r_addr: Int64,
        scale_addr: Int64,
        base_addr: Int64,
        norm_addr: Int64,
        collapsed_addr: Int64,
        out_addr: Int64,
        evict_out_flag: Int32,
        evict_r_flag: Int32,
        rows: Int32 | None = None,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tok = Int64(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        lane = tidx & Int32(31)
        warp = tidx >> Int32(5)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_split_finalize_storage_cls(self.splits, self.warps))
        s_raw = storage.s_raw.get_tensor(cute.make_layout((self.splits * 5,), stride=(1,)))
        s_part = storage.s_part.get_tensor(cute.make_layout((5,), stride=(1,)))
        norm_sums = storage.norm_sums.get_tensor(cute.make_layout((self.warps,), stride=(1,)))

        hc_scale = ld_global_nc_f32(scale_addr)
        b_lane = Float32(0.0)
        if lane < Int32(4):
            b_lane = ld_global_nc_f32(base_addr + Int64(lane) * Int64(4))

        nw_vecs = cute.make_rmem_tensor(
            cute.make_layout((self.vec_iters, self.u_count), stride=(self.u_count, 1)),
            Uint32,
        )
        for it in cutlass.range_constexpr(self.vec_iters):
            v_idx = it * self.threads + tidx
            if const_expr(self.exact_vecs) or v_idx < Int32(self.total_vecs):
                h_off = Int64(v_idx) * Int64(self.vec_elems)
                if const_expr(self.vec_elems == 8):
                    a, b, c, d = ld_global_nc_v4_u32(norm_addr + h_off * Int64(2))
                    nw_vecs[it, 0], nw_vecs[it, 1], nw_vecs[it, 2], nw_vecs[it, 3] = a, b, c, d
                elif const_expr(self.vec_elems == 4):
                    a, b = ld_global_nc_v2_u32(norm_addr + h_off * Int64(2))
                    nw_vecs[it, 0], nw_vecs[it, 1] = a, b
                else:
                    nw_vecs[it, 0] = ld_global_nc_u32(norm_addr + h_off * Int64(2))

        r_policy = Uint64(0)
        if const_expr(self.evict_r_min_rows >= 0):
            r_policy = weight_stream_policy(evict_r_flag)
        out_policy = Uint64(0)
        if const_expr(self.evict_out_min_rows >= 0):
            out_policy = weight_stream_policy(evict_out_flag)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(live_rows_ptr is not None):
            eff_tokens = _head_chunk_live_rows(rows, total_rows, row_offset, live_rows_ptr)
            if Int32(tok) >= eff_tokens:
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                exit_thread()

        p_tok = out_addr + tok * Int64(self.hidden * 2)
        raw_elems = self.splits * 5
        raw_iters = (raw_elems + self.threads - 1) // self.threads
        for k in cutlass.range_constexpr(raw_iters):
            idx = k * self.threads + tidx
            if idx < Int32(raw_elems):
                s_raw[idx] = _ld_global_f32_ordered(p_tok + Int64(idx) * Int64(4))

        r_vecs = cute.make_rmem_tensor(
            cute.make_layout(
                (self.vec_iters if self.preload_r else 1, 4, self.u_count),
                stride=(4 * self.u_count, self.u_count, 1),
            ),
            Uint32,
        )
        h_bytes = Int64(self.hidden * 2)
        if const_expr(self.preload_r):
            for it in cutlass.range_constexpr(self.vec_iters):
                v_idx = it * self.threads + tidx
                if const_expr(self.exact_vecs) or v_idx < Int32(self.total_vecs):
                    h_off = Int64(v_idx) * Int64(self.vec_elems)
                    r_base = r_addr + (tok * Int64(4 * self.hidden) + h_off) * Int64(2)
                    for s_id in cutlass.range_constexpr(4):
                        u0, u1, u2, u3 = _load_vec_u32(
                            r_base + Int64(s_id) * h_bytes,
                            self.vec_elems,
                            True,
                            self.evict_r_min_rows >= 0,
                            r_policy,
                        )
                        us = (u0, u1, u2, u3)
                        for u_idx in cutlass.range_constexpr(self.u_count):
                            r_vecs[it, s_id, u_idx] = us[u_idx]

        cute.arch.sync_threads()

        if warp < Int32(5):
            v = Float32(0.0)
            split_iters = (self.splits + 31) // 32
            for c in cutlass.range_constexpr(split_iters):
                s_idx = c * 32 + lane
                if const_expr(self.splits % 32 == 0) or s_idx < Int32(self.splits):
                    v = v + Float32(s_raw[s_idx * Int32(5) + warp])
            v = _warp_sum(v)
            if lane == Int32(0):
                s_part[warp] = v

        cute.arch.sync_threads()

        tot0 = Float32(s_part[0])
        input_rms = cute.math.rsqrt(
            tot0 / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=False
        )
        my_pre = Float32(0.0)
        if lane < Int32(4):
            my_mix = Float32(s_part[Int32(1) + lane])
            logit = my_mix * input_rms * hc_scale + b_lane
            my_pre = Float32(1.0) / (
                Float32(1.0) + cute.math.exp(-logit, fastmath=False)
            ) + Float32(self.hc_eps)
        p0 = Float32(cute.arch.shuffle_sync(my_pre, Int32(0)))
        p1 = Float32(cute.arch.shuffle_sync(my_pre, Int32(1)))
        p2 = Float32(cute.arch.shuffle_sync(my_pre, Int32(2)))
        p3 = Float32(cute.arch.shuffle_sync(my_pre, Int32(3)))

        yc_vecs = cute.make_rmem_tensor(
            cute.make_layout((self.vec_iters, self.u_count), stride=(self.u_count, 1)),
            Uint32,
        )
        sq_c = Float32(0.0)
        c_tok = collapsed_addr + tok * Int64(self.hidden * 2)
        for it in cutlass.range_constexpr(self.vec_iters):
            v_idx = it * self.threads + tidx
            if const_expr(self.exact_vecs) or v_idx < Int32(self.total_vecs):
                h_off = Int64(v_idx) * Int64(self.vec_elems)
                if const_expr(self.preload_r):
                    for u_idx in cutlass.range_constexpr(self.u_count):
                        r0a, r0b = bfloat2_to_float2_scaled(r_vecs[it, 0, u_idx], Float32(1.0))
                        r1a, r1b = bfloat2_to_float2_scaled(r_vecs[it, 1, u_idx], Float32(1.0))
                        r2a, r2b = bfloat2_to_float2_scaled(r_vecs[it, 2, u_idx], Float32(1.0))
                        r3a, r3b = bfloat2_to_float2_scaled(r_vecs[it, 3, u_idx], Float32(1.0))
                        yp = pack_f32x2_to_bfloat2_rn(
                            p0 * r0a + p1 * r1a + p2 * r2a + p3 * r3a,
                            p0 * r0b + p1 * r1b + p2 * r2b + p3 * r3b,
                        )
                        yc_vecs[it, u_idx] = yp
                        ya, yb = _bf16_lo(yp), _bf16_hi(yp)
                        sq_c = sq_c + ya * ya + yb * yb
                else:
                    r_base = r_addr + (tok * Int64(4 * self.hidden) + h_off) * Int64(2)
                    r0s = _load_vec_u32(r_base, self.vec_elems, True, self.evict_r_min_rows >= 0, r_policy)
                    r1s = _load_vec_u32(r_base + h_bytes, self.vec_elems, True, self.evict_r_min_rows >= 0, r_policy)
                    r2s = _load_vec_u32(r_base + Int64(2) * h_bytes, self.vec_elems, True, self.evict_r_min_rows >= 0, r_policy)
                    r3s = _load_vec_u32(r_base + Int64(3) * h_bytes, self.vec_elems, True, self.evict_r_min_rows >= 0, r_policy)
                    for u_idx in cutlass.range_constexpr(self.u_count):
                        r0a, r0b = bfloat2_to_float2_scaled(r0s[u_idx], Float32(1.0))
                        r1a, r1b = bfloat2_to_float2_scaled(r1s[u_idx], Float32(1.0))
                        r2a, r2b = bfloat2_to_float2_scaled(r2s[u_idx], Float32(1.0))
                        r3a, r3b = bfloat2_to_float2_scaled(r3s[u_idx], Float32(1.0))
                        yp = pack_f32x2_to_bfloat2_rn(
                            p0 * r0a + p1 * r1a + p2 * r2a + p3 * r3a,
                            p0 * r0b + p1 * r1b + p2 * r2b + p3 * r3b,
                        )
                        yc_vecs[it, u_idx] = yp
                        ya, yb = _bf16_lo(yp), _bf16_hi(yp)
                        sq_c = sq_c + ya * ya + yb * yb

                if const_expr(self.store_collapsed):
                    c0 = yc_vecs[it, 0]
                    c1 = yc_vecs[it, 1] if const_expr(self.u_count > 1) else Uint32(0)
                    c2 = yc_vecs[it, 2] if const_expr(self.u_count > 2) else Uint32(0)
                    c3 = yc_vecs[it, 3] if const_expr(self.u_count > 3) else Uint32(0)
                    _store_vec_u32(
                        c_tok + h_off * Int64(2),
                        self.vec_elems,
                        c0, c1, c2, c3,
                        self.evict_out_min_rows >= 0,
                        out_policy,
                    )

        sq_c = _warp_sum(sq_c)
        if lane == Int32(0):
            norm_sums[warp] = sq_c
        cute.arch.sync_threads()

        w_val = Float32(0.0)
        if lane < Int32(self.warps):
            w_val = Float32(norm_sums[lane])
        total_sq = _warp_sum(w_val)
        output_rms = cute.math.rsqrt(
            total_sq / Float32(self.hidden) + Float32(self.norm_eps), fastmath=False
        )

        y_tok = out_addr + tok * Int64(self.hidden * 2)
        for it in cutlass.range_constexpr(self.vec_iters):
            v_idx = it * self.threads + tidx
            if const_expr(self.exact_vecs) or v_idx < Int32(self.total_vecs):
                h_off = Int64(v_idx) * Int64(self.vec_elems)
                o_arr = cute.make_rmem_tensor(
                    cute.make_layout((self.u_count,), stride=(1,)), Uint32
                )
                for u_idx in cutlass.range_constexpr(self.u_count):
                    ya, yb = bfloat2_to_float2_scaled(yc_vecs[it, u_idx], output_rms)
                    nwa, nwb = bfloat2_to_float2_scaled(nw_vecs[it, u_idx], Float32(1.0))
                    o_arr[u_idx] = pack_f32x2_to_bfloat2_rn(ya * nwa, yb * nwb)
                o0 = o_arr[0]
                o1 = o_arr[1] if const_expr(self.u_count > 1) else Uint32(0)
                o2 = o_arr[2] if const_expr(self.u_count > 2) else Uint32(0)
                o3 = o_arr[3] if const_expr(self.u_count > 3) else Uint32(0)
                _store_vec_u32(
                    y_tok + h_off * Int64(2),
                    self.vec_elems,
                    o0, o1, o2, o3,
                    self.evict_out_min_rows >= 0,
                    out_policy,
                )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


__all__ = [
    "MhcHeadKernel",
    "MhcHeadSplitPartialKernel",
    "MhcHeadSplitFinalizeKernel",
    "_HEAD_THREADS",
]
