"""Vectorized CuTe DSL kernels for ERNIE 5.5 Flash mHC-pre (H=4096, fn=[4H, 24]).

The partial kernel also has a fused mode that forms the post update
``out = bf16(prev_post * x + prev_comb^T residual)`` while it stages a
micro-batch, stores it, and projects the rounded values: one launch pair
then carries the bits of a post launch followed by a pre launch.
"""

from __future__ import annotations

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bfloat2_to_float2_scaled,
    ld_global_nc_f32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2,
    st_global_f32,
    st_global_v4_u32,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._post_cute import mhc_post_mix
from ._kernels import (
    _MHC_MULT,
    _MIXES,
    _PARTIALS,
    _warp_allreduce_sum,
    _warp_column4_allreduce_sum,
    _warp_quad_allreduce_max,
    _warp_quad_allreduce_sum,
)

_ERNIE_HIDDEN = 4096
_ERNIE_SPLITS = 64
_ERNIE_PARTIAL_THREADS = 256
_ERNIE_FINALIZE_THREADS = 256
# Live tokens up to which the partial kernel runs 8 and 16 tokens per CTA (else 32),
# measured on an RTX PRO 6000 for pre and for fused post + pre.
_AUTO_BLOCK_M_ROWS = (24, 192)
_AUTO_BLOCK_M_ROWS_FUSED = (64, 192)


@dsl_user_op
def _ld_global_nc_v4_f32(base_ptr: Int64, *, loc=None, ip=None):
    """Load 128 bits (4 x f32) from immutable weights via non-coherent cache."""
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


@dsl_user_op
def _ld_global_f32_ordered(base_ptr: Int64, *, loc=None, ip=None) -> Float32:
    """Ordered coherent f32 load (never hoisted across barriers or griddepcontrol.wait)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sqrt_rn_f32(value: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE round-to-nearest-even sqrt.rn.f32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "sqrt.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@lru_cache(maxsize=4)
def _ernie_partial_storage_cls(fn_streams: int):
    fn_stride = 65  # 2*32 + 1: spreads STS banks across mix blocks
    r_u32_stride = 33
    out_stride = 29

    class ErniePrePartialStorage:
        pass

    ErniePrePartialStorage.__annotations__ = {
        "s_fn": cute.struct.Align[
            cute.struct.MemRange[Float32, int(fn_streams) * _MIXES * fn_stride],
            16,
        ],
        "s_r": cute.struct.Align[
            cute.struct.MemRange[Uint32, 8 * _MHC_MULT * r_u32_stride],
            16,
        ],
        "s_out": cute.struct.Align[
            cute.struct.MemRange[Float32, 8 * out_stride],
            16,
        ],
    }
    return cute.struct(ErniePrePartialStorage)


@lru_cache(maxsize=2)
def _ernie_finalize_storage_cls(threads: int):
    nwarps = int(threads) // 32

    class ErniePreFinalizeStorage:
        pass

    ErniePreFinalizeStorage.__annotations__ = {
        "partials": cute.struct.Align[
            cute.struct.MemRange[Float32, _PARTIALS],
            16,
        ],
        "norm_sums": cute.struct.Align[
            cute.struct.MemRange[Float32, nwarps],
            16,
        ],
    }
    return cute.struct(ErniePreFinalizeStorage)


@cute.jit
def _warp_reduce_scatter_24(acc: cute.Tensor, lane: Int32) -> Float32:
    """Reduce-scatter 24 [8, 3] values into lane = (mi << 2) | j (j < 3) in 24 SHFL.BFLY ops."""
    b4 = (lane & Int32(16)) != Int32(0)
    s1 = cute.make_rmem_tensor(cute.make_layout((12,), stride=(1,)), Float32)
    for k in cutlass.range_constexpr(12):
        lo_val = acc[k // 3, k % 3]
        hi_val = acc[(12 + k) // 3, (12 + k) % 3]
        send = lo_val if b4 else hi_val
        keep = hi_val if b4 else lo_val
        s1[k] = keep + Float32(cute.arch.shuffle_sync_bfly(send, offset=16))

    b3 = (lane & Int32(8)) != Int32(0)
    s2 = cute.make_rmem_tensor(cute.make_layout((6,), stride=(1,)), Float32)
    for k in cutlass.range_constexpr(6):
        lo_val = s1[k]
        hi_val = s1[6 + k]
        send = lo_val if b3 else hi_val
        keep = hi_val if b3 else lo_val
        s2[k] = keep + Float32(cute.arch.shuffle_sync_bfly(send, offset=8))

    b2 = (lane & Int32(4)) != Int32(0)
    s3 = cute.make_rmem_tensor(cute.make_layout((3,), stride=(1,)), Float32)
    for k in cutlass.range_constexpr(3):
        lo_val = s2[k]
        hi_val = s2[3 + k]
        send = lo_val if b2 else hi_val
        keep = hi_val if b2 else lo_val
        s3[k] = keep + Float32(cute.arch.shuffle_sync_bfly(send, offset=4))

    b1 = (lane & Int32(2)) != Int32(0)
    send0 = s3[0] if b1 else s3[2]
    keep0 = s3[2] if b1 else s3[0]
    r0 = keep0 + Float32(cute.arch.shuffle_sync_bfly(send0, offset=2))
    r1 = s3[1] + Float32(cute.arch.shuffle_sync_bfly(s3[1], offset=2))

    b0 = (lane & Int32(1)) != Int32(0)
    peer_src = r0 if (b0 or b1) else r1
    keep_src = (r0 if b1 else r1) if b0 else r0
    return keep_src + Float32(cute.arch.shuffle_sync_bfly(peer_src, offset=1))


class ErnieMhcPrePartialKernel:
    """Coalesced 128-bit S=64 partial projection + sum(r^2) kernel for ERNIE mHC-pre.

    The tokens a CTA covers is a launch argument, not compiled in: `block_m=None`
    picks 8, 16 or 32 from the live token count (a short launch spreads its
    micro-batches over more CTAs instead of running them one after another in a few),
    an integer fixes it. A token's arithmetic does not depend on the choice.

    Each CTA owns `(m_tile, split)` covering `block_m` tokens and 64 hidden elements
    across all 4 streams (`K_split = 256`), caching each warp's 24 `fn` weights in
    registers once at prologue, processing 8-token micro-batches via compact runtime
    iteration, reducing all 24 mixes in 24 SHFL.BFLY ops via reduce-scatter, and
    coalescing all 25 partial stores through `s_out`.

    Every `(token, split)` executes an identical reduction tree independent of live
    `num_tokens`, guaranteeing exact per-row bitwise invariance across `M = 1..4096`.

    Dynamic operands (`residual`, and in fused mode `x`, `prev_post`, `prev_comb`)
    are read only after `griddepcontrol.wait`: under PDL the kernel that wrote them
    may still be running when this one starts (a vectorized post signals its
    dependents on entry). The immutable `fn` staging stays ahead of the wait.

    `fused_post=True` (launch with `post_pre`): a micro-batch is staged by forming
    the post update of its 8 tokens x 4 streams x 64 columns, one stream chunk of 8
    columns per thread, with `mhc_post_mix` and the packed BF16 rounding of the
    standalone post kernel. The rounded words go to `out` and to the shared-memory
    stage, so the projection sees exactly what a pre launch would read back.
    """

    def __init__(
        self,
        *,
        block_m: int | None = 32,
        split_first: bool = False,
        use_pdl: bool = True,
        fn_stages: int = 2,
        fused_post: bool = False,
    ):
        self.fused_post = bool(fused_post)
        self.block_m = None if block_m is None else int(block_m)
        if self.block_m is not None and (self.block_m < 8 or self.block_m % 8 != 0):
            raise ValueError(f"block_m must be a positive multiple of 8, got {self.block_m}")
        self.split_first = bool(split_first)
        self.use_pdl = bool(use_pdl)
        self.fn_stages = int(fn_stages)
        if self.fn_stages not in (1, 2):
            raise ValueError(f"fn_stages must be 1 or 2, got {self.fn_stages}")
        self.fn_streams = _MHC_MULT // self.fn_stages

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        partials: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        if const_expr(self.fused_post):
            raise TypeError("a fused_post kernel is launched with post_pre()")
        r_addr = Int64(residual.toint())
        self._launch(
            r_addr, Int64(fn.toint()), Int64(partials.toint()),
            r_addr, r_addr, r_addr, r_addr, num_tokens, stream,
        )

    @cute.jit
    def post_pre(
        self,
        x: cute.Pointer,
        residual: cute.Pointer,
        prev_post: cute.Pointer,
        prev_comb: cute.Pointer,
        fn: cute.Pointer,
        partials: cute.Pointer,
        out: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        if const_expr(not self.fused_post):
            raise TypeError("post_pre() needs fused_post=True")
        self._launch(
            Int64(residual.toint()), Int64(fn.toint()), Int64(partials.toint()),
            Int64(x.toint()), Int64(prev_post.toint()), Int64(prev_comb.toint()),
            Int64(out.toint()), num_tokens, stream,
        )

    @cute.jit
    def _launch(
        self,
        r_addr: Int64,
        fn_addr: Int64,
        partials_addr: Int64,
        x_addr: Int64,
        pp_addr: Int64,
        pc_addr: Int64,
        out_addr: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        if num_tokens > Int32(0):
            block_m = Int32(32)
            if const_expr(self.block_m is not None):
                block_m = Int32(self.block_m)
            else:
                rows_8, rows_16 = (
                    _AUTO_BLOCK_M_ROWS_FUSED if self.fused_post else _AUTO_BLOCK_M_ROWS
                )
                block_m = (
                    Int32(8) if num_tokens <= Int32(rows_8)
                    else (Int32(16) if num_tokens <= Int32(rows_16) else Int32(32))
                )
            m_tiles = (num_tokens + block_m - Int32(1)) // block_m
            grid = (
                (Int32(_ERNIE_SPLITS), m_tiles, Int32(1))
                if const_expr(self.split_first)
                else (m_tiles, Int32(_ERNIE_SPLITS), Int32(1))
            )
            self.kernel(
                r_addr, fn_addr, partials_addr, x_addr, pp_addr, pc_addr, out_addr, num_tokens,
                block_m,
            ).launch(
                grid=grid,
                block=(_ERNIE_PARTIAL_THREADS, 1, 1),
                use_pdl=self.use_pdl,
                stream=stream,
            )

    @cute.jit
    def _stage_rows(
        self,
        s_r: cute.Tensor,
        tidx: Int32,
        tok: Int64,
        h_base: Int64,
        r_addr: Int64,
        x_addr: Int64,
        pp_addr: Int64,
        pc_addr: Int64,
        out_addr: Int64,
    ):
        """Stage this thread's 8 columns of one stream of token ``tok`` (its warp's token)."""
        lane = tidx & Int32(31)
        q0 = lane & Int32(7)
        s_id0 = lane >> Int32(3)
        u_base = q0 * Int32(4)
        mi0 = tidx >> Int32(5)
        col_off = h_base + Int64(q0 * 8)
        r_tok = r_addr + (tok * Int64(_MHC_MULT * _ERNIE_HIDDEN) + col_off) * Int64(2)
        if const_expr(not self.fused_post):
            u0, u1, u2, u3 = ld_global_v4_u32(r_tok + Int64(s_id0) * Int64(_ERNIE_HIDDEN * 2))
            s_r[mi0, s_id0, u_base] = u0
            s_r[mi0, s_id0, u_base + Int32(1)] = u1
            s_r[mi0, s_id0, u_base + Int32(2)] = u2
            s_r[mi0, s_id0, u_base + Int32(3)] = u3
        else:
            # 4 prev_post + 16 prev_comb of this token: one coalesced load per warp.
            coeff = Float32(0.0)
            if lane < Int32(4):
                coeff = _ld_global_f32_ordered(pp_addr + (tok * Int64(4) + Int64(lane)) * Int64(4))
            elif lane < Int32(20):
                coeff = _ld_global_f32_ordered(
                    pc_addr + (tok * Int64(16) + Int64(lane - Int32(4))) * Int64(4)
                )
            pp = Float32(cute.arch.shuffle_sync(coeff, s_id0))
            c0 = Float32(cute.arch.shuffle_sync(coeff, Int32(4) + s_id0))
            c1 = Float32(cute.arch.shuffle_sync(coeff, Int32(8) + s_id0))
            c2 = Float32(cute.arch.shuffle_sync(coeff, Int32(12) + s_id0))
            c3 = Float32(cute.arch.shuffle_sync(coeff, Int32(16) + s_id0))
            xw = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Uint32)
            rw = cute.make_rmem_tensor(cute.make_layout((_MHC_MULT, 4), stride=(4, 1)), Uint32)
            xw[0], xw[1], xw[2], xw[3] = ld_global_v4_u32(
                x_addr + (tok * Int64(_ERNIE_HIDDEN) + col_off) * Int64(2)
            )
            for t in cutlass.range_constexpr(_MHC_MULT):
                rw[t, 0], rw[t, 1], rw[t, 2], rw[t, 3] = ld_global_v4_u32(
                    r_tok + Int64(t * _ERNIE_HIDDEN * 2)
                )
            ow = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Uint32)
            for k in cutlass.range_constexpr(4):
                ow[k] = pack_f32x2_to_bfloat2(
                    mhc_post_mix(
                        pp, c0, c1, c2, c3, _bf16_lo(xw[k]),
                        _bf16_lo(rw[0, k]), _bf16_lo(rw[1, k]), _bf16_lo(rw[2, k]), _bf16_lo(rw[3, k]),
                    ),
                    mhc_post_mix(
                        pp, c0, c1, c2, c3, _bf16_hi(xw[k]),
                        _bf16_hi(rw[0, k]), _bf16_hi(rw[1, k]), _bf16_hi(rw[2, k]), _bf16_hi(rw[3, k]),
                    ),
                )
                s_r[mi0, s_id0, u_base + Int32(k)] = ow[k]
            st_global_v4_u32(
                out_addr
                + (tok * Int64(_MHC_MULT * _ERNIE_HIDDEN) + Int64(s_id0) * Int64(_ERNIE_HIDDEN) + col_off)
                * Int64(2),
                ow[0], ow[1], ow[2], ow[3],
            )

    @cute.jit
    def _park_fn(self, s_fn: cute.Tensor, fn_ld: cute.Tensor, tidx: Int32, vectors: cutlass.Constexpr):
        """Store this thread's loaded stage-1 weight vectors to their shared-memory slots."""
        for p in cutlass.range_constexpr(vectors):
            vidx = tidx + Int32(p * _ERNIE_PARTIAL_THREADS)
            k_row = vidx // Int32(_MIXES // 4)
            mix0 = (vidx - k_row * Int32(_MIXES // 4)) * Int32(4)
            ls_id = k_row >> Int32(6)
            col = k_row & Int32(63)
            for k in cutlass.range_constexpr(4):
                s_fn[ls_id, mix0 + Int32(k), col] = fn_ld[p, k]

    @cute.kernel
    def kernel(
        self,
        r_addr: Int64,
        fn_addr: Int64,
        partials_addr: Int64,
        x_addr: Int64,
        pp_addr: Int64,
        pc_addr: Int64,
        out_addr: Int64,
        num_tokens: Int32,
        block_m: Int32,
    ):
        bx, by, _ = cute.arch.block_idx()
        split = Int32(bx if const_expr(self.split_first) else by)
        m_tile = Int32(by if const_expr(self.split_first) else bx)
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)

        m_start = m_tile * block_m
        m_end = m_start + block_m
        h_base = Int64(split * 64)
        fn_stride = 65
        r_u32_stride = 33
        out_stride = 29

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_ernie_partial_storage_cls(self.fn_streams))
        s_fn = storage.s_fn.get_tensor(
            cute.make_layout(
                (self.fn_streams, _MIXES, fn_stride),
                stride=(_MIXES * fn_stride, fn_stride, 1),
            )
        )
        s_r = storage.s_r.get_tensor(
            cute.make_layout(
                (8, _MHC_MULT, r_u32_stride),
                stride=(_MHC_MULT * r_u32_stride, r_u32_stride, 1),
            )
        )
        s_out = storage.s_out.get_tensor(
            cute.make_layout((8, out_stride), stride=(out_stride, 1))
        )

        # Cache this warp's 3 mixes x 4 streams x 2 cols = 24 weights in registers.
        fn_reg = cute.make_rmem_tensor(
            cute.make_layout((_MHC_MULT, 6), stride=(6, 1)), Float32
        )
        m0 = warp
        m1 = warp + Int32(8)
        m2 = warp + Int32(16)
        c_even = lane * Int32(2)
        c_odd = c_even + Int32(1)
        vecs_per_row = _MIXES // 4  # 6
        p_per_stage = (self.fn_streams * 64 * vecs_per_row) // _ERNIE_PARTIAL_THREADS

        # Stage-1 weights: issue the loads, and park them in shared memory only after
        # the stream loads of micro-batch 0 are out too, so a cold launch waits for
        # both at once. (The fused stage needs the registers: it parks them first.)
        fn_ld = cute.make_rmem_tensor(cute.make_layout((p_per_stage, 4), stride=(4, 1)), Float32)
        for p in cutlass.range_constexpr(p_per_stage):
            vidx = tidx + Int32(p * _ERNIE_PARTIAL_THREADS)
            k_row = vidx // Int32(vecs_per_row)
            m_blk = vidx - k_row * Int32(vecs_per_row)
            ls_id = k_row >> Int32(6)
            col = k_row & Int32(63)
            fn_off = (
                (Int64(ls_id) * Int64(_ERNIE_HIDDEN) + h_base + Int64(col)) * Int64(_MIXES)
                + Int64(m_blk * Int32(4))
            ) * Int64(4)
            fn_ld[p, 0], fn_ld[p, 1], fn_ld[p, 2], fn_ld[p, 3] = _ld_global_nc_v4_f32(fn_addr + fn_off)
        if const_expr(self.fused_post):
            self._park_fn(s_fn, fn_ld, tidx, p_per_stage)

        # Dynamic operands may still be in flight in the kernel ahead of this one.
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # Stage micro-batch 0 behind the first prologue barrier. A warp is a token.
        mi0 = warp
        if m_start + mi0 < num_tokens:
            self._stage_rows(
                s_r, tidx, Int64(m_start + mi0), h_base,
                r_addr, x_addr, pp_addr, pc_addr, out_addr,
            )
        if const_expr(not self.fused_post):
            self._park_fn(s_fn, fn_ld, tidx, p_per_stage)

        cute.arch.sync_threads()

        for ls_id in cutlass.range_constexpr(self.fn_streams):
            fn_reg[ls_id, 0] = Float32(s_fn[ls_id, m0, c_even])
            fn_reg[ls_id, 1] = Float32(s_fn[ls_id, m0, c_odd])
            fn_reg[ls_id, 2] = Float32(s_fn[ls_id, m1, c_even])
            fn_reg[ls_id, 3] = Float32(s_fn[ls_id, m1, c_odd])
            fn_reg[ls_id, 4] = Float32(s_fn[ls_id, m2, c_even])
            fn_reg[ls_id, 5] = Float32(s_fn[ls_id, m2, c_odd])

        if const_expr(self.fn_stages == 2):
            cute.arch.sync_threads()
            for p in cutlass.range_constexpr(3):
                vidx = tidx + Int32(p * _ERNIE_PARTIAL_THREADS)
                k_row = vidx // Int32(vecs_per_row)
                m_blk = vidx - k_row * Int32(vecs_per_row)
                mix0 = m_blk * Int32(4)
                ls_id = k_row >> Int32(6)
                col = k_row & Int32(63)
                fn_off = (
                    (Int64(2 + ls_id) * Int64(_ERNIE_HIDDEN) + h_base + Int64(col)) * Int64(_MIXES)
                    + Int64(mix0)
                ) * Int64(4)
                f0, f1, f2, f3 = _ld_global_nc_v4_f32(fn_addr + fn_off)
                s_fn[ls_id, mix0, col] = f0
                s_fn[ls_id, mix0 + Int32(1), col] = f1
                s_fn[ls_id, mix0 + Int32(2), col] = f2
                s_fn[ls_id, mix0 + Int32(3), col] = f3
            cute.arch.sync_threads()
            for ls_id in cutlass.range_constexpr(2):
                fn_reg[2 + ls_id, 0] = Float32(s_fn[ls_id, m0, c_even])
                fn_reg[2 + ls_id, 1] = Float32(s_fn[ls_id, m0, c_odd])
                fn_reg[2 + ls_id, 2] = Float32(s_fn[ls_id, m1, c_even])
                fn_reg[2 + ls_id, 3] = Float32(s_fn[ls_id, m1, c_odd])
                fn_reg[2 + ls_id, 4] = Float32(s_fn[ls_id, m2, c_even])
                fn_reg[2 + ls_id, 5] = Float32(s_fn[ls_id, m2, c_odd])

        acc = cute.make_rmem_tensor(cute.make_layout((8, 3), stride=(3, 1)), Float32)
        split_off = Int64(split) * Int64(_PARTIALS)

        mb = Int32(0)
        mb_start = m_start
        while mb_start < m_end:
            if mb_start < num_tokens:
                live_mb = num_tokens - mb_start
                if live_mb > Int32(8):
                    live_mb = Int32(8)
                if mb > Int32(0):
                    if mi0 < live_mb:
                        self._stage_rows(
                            s_r, tidx, Int64(mb_start + mi0), h_base,
                            r_addr, x_addr, pp_addr, pc_addr, out_addr,
                        )
                    cute.arch.sync_threads()

                for mi in cutlass.range_constexpr(8):
                    for j in cutlass.range_constexpr(3):
                        acc[mi, j] = Float32(0.0)

                for s_id in cutlass.range_constexpr(_MHC_MULT):
                    f0a = fn_reg[s_id, 0]
                    f0b = fn_reg[s_id, 1]
                    f1a = fn_reg[s_id, 2]
                    f1b = fn_reg[s_id, 3]
                    f2a = fn_reg[s_id, 4]
                    f2b = fn_reg[s_id, 5]
                    for mi in cutlass.range_constexpr(8):
                        if mi < live_mb:
                            u = s_r[mi, s_id, lane]
                            ra, rb = _bf16_lo(u), _bf16_hi(u)
                            acc[mi, 0] = acc[mi, 0] + f0a * ra + f0b * rb
                            acc[mi, 1] = acc[mi, 1] + f1a * ra + f1b * rb
                            acc[mi, 2] = acc[mi, 2] + f2a * ra + f2b * rb

                reduced_val = _warp_reduce_scatter_24(acc, lane)
                j_out = lane & Int32(3)
                mi_out = lane >> Int32(2)
                if j_out < Int32(3) and mi_out < live_mb:
                    s_out[mi_out, Int32(1) + j_out * Int32(8) + warp] = reduced_val

                if warp < live_mb:
                    u0 = s_r[warp, 0, lane]
                    u1 = s_r[warp, 1, lane]
                    u2 = s_r[warp, 2, lane]
                    u3 = s_r[warp, 3, lane]
                    r0a, r0b = _bf16_lo(u0), _bf16_hi(u0)
                    r1a, r1b = _bf16_lo(u1), _bf16_hi(u1)
                    r2a, r2b = _bf16_lo(u2), _bf16_hi(u2)
                    r3a, r3b = _bf16_lo(u3), _bf16_hi(u3)
                    sq_val = (
                        r0a * r0a + r0b * r0b + r1a * r1a + r1b * r1b
                        + r2a * r2a + r2b * r2b + r3a * r3a + r3b * r3b
                    )
                    sq_val = _warp_allreduce_sum(sq_val)
                    if lane == Int32(0):
                        s_out[warp, Int32(0)] = sq_val

                cute.arch.sync_threads()

                if warp < live_mb:
                    if lane < Int32(_PARTIALS):
                        p_tok = partials_addr + Int64(mb_start + warp) * Int64(64 * _PARTIALS * 4)
                        st_global_f32(
                            p_tok + (split_off + Int64(lane)) * Int64(4),
                            s_out[warp, lane],
                        )
            mb = mb + Int32(1)
            mb_start = mb_start + Int32(8)

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class ErnieMhcPreFinalizeKernel:
    """Two-barrier vectorized finalize for S=64 ERNIE mHC-pre.

    Every warp computes `pre[0..3]` locally, collapses `residual`, computes
    exact-BF16-boundary RMSNorm, and stores `y` via 128-bit `v4.u32` before Warp 0
    runs the 20-iter Sinkhorn `comb` and `post` writes (zero barrier wait behind Sinkhorn).
    """

    def __init__(
        self,
        *,
        threads: int = _ERNIE_FINALIZE_THREADS,
        rms_eps: float = 1.0e-6,
        hc_eps: float = 1.0e-6,
        sinkhorn_iters: int = 20,
        norm_eps: float = 1.0e-6,
        eps_outside_sqrt: bool = True,
        use_pdl: bool = True,
        preload_r: bool = False,
        sinkhorn_at_end: bool = True,
    ):
        self.threads = int(threads)
        if self.threads not in (256, 512):
            raise ValueError(f"threads must be 256 or 512, got {self.threads}")
        self.nwarps = self.threads // 32
        self.v4_iters = (_ERNIE_HIDDEN // 8) // self.threads
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.norm_eps = float(norm_eps)
        self.eps_outside_sqrt = bool(eps_outside_sqrt)
        self.use_pdl = bool(use_pdl)
        self.preload_r = bool(preload_r)
        self.sinkhorn_at_end = bool(sinkhorn_at_end)

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        partials: cute.Pointer,
        scale: cute.Pointer,
        base: cute.Pointer,
        norm: cute.Pointer,
        post: cute.Pointer,
        comb: cute.Pointer,
        y: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        if num_tokens > Int32(0):
            self.kernel(
                Int64(residual.toint()),
                Int64(partials.toint()),
                Int64(scale.toint()),
                Int64(base.toint()),
                Int64(norm.toint()),
                Int64(post.toint()),
                Int64(comb.toint()),
                Int64(y.toint()),
            ).launch(
                grid=(num_tokens, 1, 1),
                block=(self.threads, 1, 1),
                use_pdl=self.use_pdl,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        r_addr: Int64,
        partials_addr: Int64,
        scale_addr: Int64,
        base_addr: Int64,
        norm_addr: Int64,
        post_addr: Int64,
        comb_addr: Int64,
        y_addr: Int64,
    ):
        tok = Int64(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_ernie_finalize_storage_cls(self.threads))
        s_part = storage.partials.get_tensor(cute.make_layout((_PARTIALS,), stride=(1,)))
        s_norm = storage.norm_sums.get_tensor(cute.make_layout((self.nwarps,), stride=(1,)))

        nw0 = cute.make_rmem_tensor(cute.make_layout((self.v4_iters, 4), stride=(4, 1)), Uint32)
        for it in cutlass.range_constexpr(self.v4_iters):
            h_off = Int64(it * self.threads + tidx) * Int64(8)
            a, b, c, d = ld_global_nc_v4_u32(norm_addr + h_off * Int64(2))
            nw0[it, 0], nw0[it, 1], nw0[it, 2], nw0[it, 3] = a, b, c, d

        sc0 = ld_global_nc_f32(scale_addr)
        sc1 = ld_global_nc_f32(scale_addr + Int64(4))
        sc2 = ld_global_nc_f32(scale_addr + Int64(8))
        b_lane = Float32(0.0)
        if lane < Int32(_MIXES):
            b_lane = ld_global_nc_f32(base_addr + Int64(lane) * Int64(4))

        r_vecs = cute.make_rmem_tensor(
            cute.make_layout((self.v4_iters, _MHC_MULT, 4), stride=(_MHC_MULT * 4, 4, 1)),
            Uint32,
        )
        str_b = Int64(_ERNIE_HIDDEN * 2)
        if const_expr(self.preload_r):
            for it in cutlass.range_constexpr(self.v4_iters):
                h_off = Int64(it * self.threads + tidx) * Int64(8)
                r_base = r_addr + (tok * Int64(4 * _ERNIE_HIDDEN) + h_off) * Int64(2)
                for s_id in cutlass.range_constexpr(_MHC_MULT):
                    a, b, c, d = ld_global_v4_u32(r_base + Int64(s_id) * str_b)
                    r_vecs[it, s_id, 0] = a
                    r_vecs[it, s_id, 1] = b
                    r_vecs[it, s_id, 2] = c
                    r_vecs[it, s_id, 3] = d

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        p_tok = partials_addr + tok * Int64(_ERNIE_SPLITS * _PARTIALS * 4)
        col_iters = (_PARTIALS + self.nwarps - 1) // self.nwarps
        for k in cutlass.range_constexpr(col_iters):
            col = warp + Int32(k * self.nwarps)
            if col < Int32(_PARTIALS):
                va = _ld_global_f32_ordered(
                    p_tok + (Int64(lane) * Int64(_PARTIALS) + Int64(col)) * Int64(4)
                )
                vb = _ld_global_f32_ordered(
                    p_tok + (Int64(lane + Int32(32)) * Int64(_PARTIALS) + Int64(col)) * Int64(4)
                )
                v = _warp_allreduce_sum(va + vb)
                if lane == Int32(0):
                    s_part[col] = v

        if const_expr(not self.preload_r):
            for it in cutlass.range_constexpr(self.v4_iters):
                h_off = Int64(it * self.threads + tidx) * Int64(8)
                r_base = r_addr + (tok * Int64(4 * _ERNIE_HIDDEN) + h_off) * Int64(2)
                for s_id in cutlass.range_constexpr(_MHC_MULT):
                    a, b, c, d = ld_global_v4_u32(r_base + Int64(s_id) * str_b)
                    r_vecs[it, s_id, 0] = a
                    r_vecs[it, s_id, 1] = b
                    r_vecs[it, s_id, 2] = c
                    r_vecs[it, s_id, 3] = d

        cute.arch.sync_threads()

        mean_sq = Float32(s_part[0]) / Float32(4 * _ERNIE_HIDDEN)
        inv_rms = Float32(0.0)
        if const_expr(self.eps_outside_sqrt):
            inv_rms = Float32(1.0) / (_sqrt_rn_f32(mean_sq) + Float32(self.rms_eps))
        else:
            inv_rms = cute.math.rsqrt(mean_sq + Float32(self.rms_eps), fastmath=True)

        my_pre = Float32(0.0)
        if lane < Int32(4):
            mx = Float32(s_part[Int32(1) + lane]) * inv_rms
            my_pre = (
                Float32(1.0)
                / (Float32(1.0) + cute.math.exp(-(mx * sc0 + b_lane), fastmath=True))
                + Float32(self.hc_eps)
            )
        p0 = Float32(cute.arch.shuffle_sync(my_pre, Int32(0)))
        p1 = Float32(cute.arch.shuffle_sync(my_pre, Int32(1)))
        p2 = Float32(cute.arch.shuffle_sync(my_pre, Int32(2)))
        p3 = Float32(cute.arch.shuffle_sync(my_pre, Int32(3)))

        if const_expr(not self.sinkhorn_at_end):
            if warp == Int32(0):
                self._run_post_sinkhorn(
                    tok, lane, inv_rms, sc1, sc2, b_lane, s_part, post_addr, comb_addr
                )

        y_pre_u32 = cute.make_rmem_tensor(
            cute.make_layout((self.v4_iters, 4), stride=(4, 1)), Uint32
        )
        sq_y = Float32(0.0)
        for it in cutlass.range_constexpr(self.v4_iters):
            for u_idx in cutlass.range_constexpr(4):
                r0a, r0b = bfloat2_to_float2_scaled(r_vecs[it, 0, u_idx], Float32(1.0))
                r1a, r1b = bfloat2_to_float2_scaled(r_vecs[it, 1, u_idx], Float32(1.0))
                r2a, r2b = bfloat2_to_float2_scaled(r_vecs[it, 2, u_idx], Float32(1.0))
                r3a, r3b = bfloat2_to_float2_scaled(r_vecs[it, 3, u_idx], Float32(1.0))
                yp = pack_f32x2_to_bfloat2(
                    p0 * r0a + p1 * r1a + p2 * r2a + p3 * r3a,
                    p0 * r0b + p1 * r1b + p2 * r2b + p3 * r3b,
                )
                y_pre_u32[it, u_idx] = yp
                ya, yb = _bf16_lo(yp), _bf16_hi(yp)
                sq_y = sq_y + ya * ya + yb * yb

        sq_y = _warp_allreduce_sum(sq_y)
        if lane == Int32(0):
            s_norm[warp] = sq_y
        cute.arch.sync_threads()

        w_val = Float32(0.0)
        if lane < Int32(self.nwarps):
            w_val = Float32(s_norm[lane])
        total_sq = _warp_allreduce_sum(w_val)
        y_rms = cute.math.rsqrt(
            total_sq / Float32(_ERNIE_HIDDEN) + Float32(self.norm_eps),
            fastmath=True,
        )

        y_tok = y_addr + tok * Int64(_ERNIE_HIDDEN * 2)
        for it in cutlass.range_constexpr(self.v4_iters):
            h_off = Int64(it * self.threads + tidx) * Int64(8)
            o_arr = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Uint32)
            for u_idx in cutlass.range_constexpr(4):
                ya, yb = bfloat2_to_float2_scaled(y_pre_u32[it, u_idx], y_rms)
                nwa, nwb = bfloat2_to_float2_scaled(nw0[it, u_idx], Float32(1.0))
                o_arr[u_idx] = pack_f32x2_to_bfloat2(ya * nwa, yb * nwb)
            st_global_v4_u32(
                y_tok + h_off * Int64(2), o_arr[0], o_arr[1], o_arr[2], o_arr[3]
            )

        if const_expr(self.sinkhorn_at_end):
            if warp == Int32(0):
                self._run_post_sinkhorn(
                    tok, lane, inv_rms, sc1, sc2, b_lane, s_part, post_addr, comb_addr
                )

    @cute.jit
    def _run_post_sinkhorn(
        self,
        tok: Int64,
        lane: Int32,
        inv_rms: Float32,
        sc1: Float32,
        sc2: Float32,
        b_lane: Float32,
        s_part: cute.Tensor,
        post_addr: Int64,
        comb_addr: Int64,
    ):
        mix_val = Float32(0.0)
        if lane < Int32(_MIXES):
            mix_val = Float32(s_part[Int32(1) + lane]) * inv_rms
        if lane >= Int32(4) and lane < Int32(8):
            post_val = Float32(2.0) / (
                Float32(1.0) + cute.math.exp(-(mix_val * sc1 + b_lane), fastmath=True)
            )
            st_global_f32(
                post_addr + (tok * Int64(4) + Int64(lane - Int32(4))) * Int64(4),
                post_val,
            )
        c_logit = Float32(0.0)
        if lane >= Int32(8) and lane < Int32(_MIXES):
            c_logit = mix_val * sc2 + b_lane
        cvalue = Float32(cute.arch.shuffle_sync(c_logit, (lane + Int32(8)) & Int32(31)))
        row_max = _warp_quad_allreduce_max(cvalue)
        cvalue = cute.math.exp(cvalue - row_max, fastmath=True)
        row_sum = _warp_quad_allreduce_sum(cvalue)
        cvalue = cvalue * cute.arch.rcp_approx(row_sum) + Float32(self.hc_eps)
        col_sum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
        cvalue = cvalue * cute.arch.rcp_approx(col_sum)
        for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
            row_sum = _warp_quad_allreduce_sum(cvalue) + Float32(self.hc_eps)
            cvalue = cvalue * cute.arch.rcp_approx(row_sum)
            col_sum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
            cvalue = cvalue * cute.arch.rcp_approx(col_sum)
        if lane < Int32(16):
            st_global_f32(
                comb_addr + (tok * Int64(16) + Int64(lane)) * Int64(4), cvalue
            )


__all__ = [
    "ErnieMhcPrePartialKernel",
    "ErnieMhcPreFinalizeKernel",
]
