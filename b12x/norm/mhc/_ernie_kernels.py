"""Vectorized CuTe DSL kernels for ERNIE 5.5 Flash mHC-pre and fused post+pre (H=4096, fn=[4H, 24])."""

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
    ld_global_nc_v4_u32,
    ld_global_v2_u32,
    ld_global_v2_u32_l2hint,
    ld_global_v4_u32,
    ld_global_v4_u32_l2hint,
    pack_f32x2_to_bfloat2_rn,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_global_v4_u32_l2hint,
    weight_stream_policy,
)
from b12x._lib.live_rows import exit_thread, load_live_rows
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._head_cute import _ld_global_u32_ordered
from ._kernels import (
    _MHC_MULT,
    _MIXES,
    _PARTIALS,
    _warp_allreduce_sum,
    _warp_column4_allreduce_sum,
    _warp_quad_allreduce_max,
    _warp_quad_allreduce_sum,
)
from ._post_cute import _ld_global_f32_ordered, mix_post_pair_u32

_ERNIE_HIDDEN = 4096
_ERNIE_SPLITS = 64
_ERNIE_PARTIAL_THREADS = 256
_ERNIE_FINALIZE_THREADS = 256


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


@dsl_user_op
def _bar_sync_named(bar_id: int, num_threads: int, *, loc=None, ip=None) -> None:
    """Synchronize an aligned subset of threads within the CTA."""
    llvm.inline_asm(
        None,
        [],
        f"bar.sync {int(bar_id)}, {int(num_threads)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@lru_cache(maxsize=16)
def _ernie_partial_storage_cls(fn_streams: int, r_stages: int, include_sq: bool = False):
    fn_stride = 65  # 2*32 + 1: spreads STS banks across mix blocks
    r_u32_stride = 33
    out_stride = 29

    class ErniePrePartialStorage:
        pass

    ann = {
        "s_fn": cute.struct.Align[
            cute.struct.MemRange[Float32, int(fn_streams) * _MIXES * fn_stride],
            16,
        ],
        "s_r": cute.struct.Align[
            cute.struct.MemRange[Uint32, int(r_stages) * 8 * _MHC_MULT * r_u32_stride],
            16,
        ],
        "s_out": cute.struct.Align[
            cute.struct.MemRange[Float32, int(r_stages) * 8 * out_stride],
            16,
        ],
    }
    if include_sq:
        ann["s_sq"] = cute.struct.Align[
            cute.struct.MemRange[Float32, int(r_stages) * 8],
            16,
        ]
    ErniePrePartialStorage.__annotations__ = ann
    return cute.struct(ErniePrePartialStorage)


@cute.jit
def _chunk_live_rows(
    num_tokens: Int32,
    total_rows: Int32,
    row_offset: Int32,
    live_rows_ptr: cute.Pointer,
) -> Int32:
    eff = load_live_rows(total_rows, live_rows_ptr) - row_offset
    if eff < Int32(0):
        eff = Int32(0)
    elif eff > num_tokens:
        eff = num_tokens
    return cute.arch.make_warp_uniform(eff)


@cute.jit
def _sq_quad_u32(u0: Uint32, u1: Uint32, u2: Uint32, u3: Uint32) -> Float32:
    """Sum of squares of four packed BF16x2 words in fixed order."""
    r0a, r0b = _bf16_lo(u0), _bf16_hi(u0)
    r1a, r1b = _bf16_lo(u1), _bf16_hi(u1)
    r2a, r2b = _bf16_lo(u2), _bf16_hi(u2)
    r3a, r3b = _bf16_lo(u3), _bf16_hi(u3)
    return (
        r0a * r0a + r0b * r0b + r1a * r1a + r1b * r1b
        + r2a * r2a + r2b * r2b + r3a * r3a + r3b * r3b
    )


@cute.jit
def _load_fn_stage(
    s_fn: cute.Tensor,
    fn_addr: Int64,
    h_base: Int64,
    tidx: Int32,
    fn_streams: cutlass.Constexpr[int],
    stream_base: cutlass.Constexpr[int],
) -> None:
    vecs_per_row = _MIXES // 4  # 6
    p_per_stage = (fn_streams * 64 * vecs_per_row) // _ERNIE_PARTIAL_THREADS
    for p in cutlass.range_constexpr(p_per_stage):
        vidx = tidx + Int32(p * _ERNIE_PARTIAL_THREADS)
        k_row = vidx // Int32(vecs_per_row)
        m_blk = vidx - k_row * Int32(vecs_per_row)
        mix0 = m_blk * Int32(4)
        ls_id = k_row >> Int32(6)
        col = k_row & Int32(63)
        fn_off = (
            (Int64(Int32(stream_base) + ls_id) * Int64(_ERNIE_HIDDEN) + h_base + Int64(col))
            * Int64(_MIXES)
            + Int64(mix0)
        ) * Int64(4)
        f0, f1, f2, f3 = _ld_global_nc_v4_f32(fn_addr + fn_off)
        s_fn[ls_id, mix0, col] = f0
        s_fn[ls_id, mix0 + Int32(1), col] = f1
        s_fn[ls_id, mix0 + Int32(2), col] = f2
        s_fn[ls_id, mix0 + Int32(3), col] = f3


@cute.jit
def _load_fn_stage_regs(
    fn_ld: cute.Tensor,
    fn_addr: Int64,
    h_base: Int64,
    tidx: Int32,
    fn_streams: cutlass.Constexpr[int],
    stream_base: cutlass.Constexpr[int],
) -> None:
    vecs_per_row = _MIXES // 4  # 6
    p_per_stage = (fn_streams * 64 * vecs_per_row) // _ERNIE_PARTIAL_THREADS
    for p in cutlass.range_constexpr(p_per_stage):
        vidx = tidx + Int32(p * _ERNIE_PARTIAL_THREADS)
        k_row = vidx // Int32(vecs_per_row)
        m_blk = vidx - k_row * Int32(vecs_per_row)
        mix0 = m_blk * Int32(4)
        ls_id = k_row >> Int32(6)
        col = k_row & Int32(63)
        fn_off = (
            (Int64(Int32(stream_base) + ls_id) * Int64(_ERNIE_HIDDEN) + h_base + Int64(col))
            * Int64(_MIXES)
            + Int64(mix0)
        ) * Int64(4)
        f0, f1, f2, f3 = _ld_global_nc_v4_f32(fn_addr + fn_off)
        fn_ld[p, 0] = f0
        fn_ld[p, 1] = f1
        fn_ld[p, 2] = f2
        fn_ld[p, 3] = f3


@cute.jit
def _park_fn_stage_regs(
    s_fn: cute.Tensor,
    fn_ld: cute.Tensor,
    tidx: Int32,
    fn_streams: cutlass.Constexpr[int],
) -> None:
    vecs_per_row = _MIXES // 4  # 6
    p_per_stage = (fn_streams * 64 * vecs_per_row) // _ERNIE_PARTIAL_THREADS
    for p in cutlass.range_constexpr(p_per_stage):
        vidx = tidx + Int32(p * _ERNIE_PARTIAL_THREADS)
        k_row = vidx // Int32(vecs_per_row)
        m_blk = vidx - k_row * Int32(vecs_per_row)
        mix0 = m_blk * Int32(4)
        ls_id = k_row >> Int32(6)
        col = k_row & Int32(63)
        s_fn[ls_id, mix0, col] = fn_ld[p, 0]
        s_fn[ls_id, mix0 + Int32(1), col] = fn_ld[p, 1]
        s_fn[ls_id, mix0 + Int32(2), col] = fn_ld[p, 2]
        s_fn[ls_id, mix0 + Int32(3), col] = fn_ld[p, 3]


@cute.jit
def _copy_fn_stage_to_regs(
    s_fn: cute.Tensor,
    fn_reg: cute.Tensor,
    m0: Int32,
    m1: Int32,
    m2: Int32,
    c_even: Int32,
    c_odd: Int32,
    dst_base: cutlass.Constexpr[int],
    count: cutlass.Constexpr[int],
) -> None:
    """Copy a staged SMEM ``fn`` slice into warp-private registers."""
    for ls_id in cutlass.range_constexpr(count):
        fn_reg[dst_base + ls_id, 0] = Float32(s_fn[ls_id, m0, c_even])
        fn_reg[dst_base + ls_id, 1] = Float32(s_fn[ls_id, m0, c_odd])
        fn_reg[dst_base + ls_id, 2] = Float32(s_fn[ls_id, m1, c_even])
        fn_reg[dst_base + ls_id, 3] = Float32(s_fn[ls_id, m1, c_odd])
        fn_reg[dst_base + ls_id, 4] = Float32(s_fn[ls_id, m2, c_even])
        fn_reg[dst_base + ls_id, 5] = Float32(s_fn[ls_id, m2, c_odd])


@cute.jit
def _reduce_microbatch_partials(
    s_r: cute.Tensor,
    fn_reg: cute.Tensor,
    acc: cute.Tensor,
    s_out: cute.Tensor,
    buf_idx: Int32,
    live_mb: Int32,
    warp: Int32,
    lane: Int32,
) -> None:
    """Accumulate 8 tokens x 24 mixes from SMEM residuals and scatter into ``s_out``."""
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
                u = s_r[buf_idx, mi, s_id, lane]
                ra, rb = _bf16_lo(u), _bf16_hi(u)
                acc[mi, 0] = acc[mi, 0] + f0a * ra + f0b * rb
                acc[mi, 1] = acc[mi, 1] + f1a * ra + f1b * rb
                acc[mi, 2] = acc[mi, 2] + f2a * ra + f2b * rb
    reduced_val = _warp_reduce_scatter_24(acc, lane)
    j_out = lane & Int32(3)
    mi_out = lane >> Int32(2)
    if j_out < Int32(3) and mi_out < live_mb:
        s_out[buf_idx, mi_out, Int32(1) + j_out * Int32(8) + warp] = reduced_val


@lru_cache(maxsize=4)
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
    """Coalesced 128-bit persistent S=64 partial projection for standalone mHC-pre.

    Uses the 8-warp x 3-mix warp-scatter tree (24 ``SHFL.BFLY`` ops across 8
    tokens) while persisting across ``grid_m = min(ceil(rows / 8), max_m_tiles)``
    tiles to keep ``fn_reg`` resident in warp registers across prefill rows.

    PDL contract (``use_pdl=True`` and ``pre_pdl_fn=True``): static weight
    matrix ``fn`` is intentionally prefetched ahead of ``griddepcontrol_wait()``
    and must remain static/ready before the preceding PDL launch; dynamic
    ``residual`` activations are loaded strictly after ``griddepcontrol_wait()``.
    """

    def __init__(
        self,
        *,
        max_m_tiles: int = 11,
        block_m: int = 8,
        split_first: bool = False,
        use_pdl: bool = True,
        fn_stages: int = 2,
        double_buf: bool = True,
        pre_pdl_fn: bool = False,
    ):
        self.max_m_tiles = int(max_m_tiles)
        if self.max_m_tiles < 0:
            raise ValueError(f"max_m_tiles must be non-negative, got {self.max_m_tiles}")
        self.block_m = int(block_m)
        if self.block_m != 8:
            raise ValueError(f"block_m must be 8, got {self.block_m}")
        self.split_first = bool(split_first)
        self.use_pdl = bool(use_pdl)
        self.fn_stages = int(fn_stages)
        if self.fn_stages not in (1, 2):
            raise ValueError(f"fn_stages must be 1 or 2, got {self.fn_stages}")
        self.fn_streams = _MHC_MULT // self.fn_stages
        self.double_buf = bool(double_buf)
        self.r_stages = 2 if self.double_buf else 1
        self.pre_pdl_fn = bool(pre_pdl_fn)

    @cute.jit
    def _launch(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        partials: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
    ):
        if num_tokens > Int32(0):
            m_tiles_total = (num_tokens + Int32(7)) // Int32(8)
            grid_m = m_tiles_total
            if const_expr(self.max_m_tiles > 0):
                if grid_m > Int32(self.max_m_tiles):
                    grid_m = Int32(self.max_m_tiles)
            grid = (
                (Int32(_ERNIE_SPLITS), grid_m, Int32(1))
                if const_expr(self.split_first)
                else (grid_m, Int32(_ERNIE_SPLITS), Int32(1))
            )
            if const_expr(live_rows_ptr is None):
                self.kernel(
                    Int64(residual.toint()),
                    Int64(fn.toint()),
                    Int64(partials.toint()),
                    num_tokens,
                    m_tiles_total,
                    grid_m,
                ).launch(
                    grid=grid,
                    block=(_ERNIE_PARTIAL_THREADS, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )
            else:
                self.kernel(
                    Int64(residual.toint()),
                    Int64(fn.toint()),
                    Int64(partials.toint()),
                    num_tokens,
                    m_tiles_total,
                    grid_m,
                    live_rows_ptr,
                    num_tokens if const_expr(total_rows is None) else total_rows,
                    Int32(0) if const_expr(row_offset is None) else row_offset,
                ).launch(
                    grid=grid,
                    block=(_ERNIE_PARTIAL_THREADS, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        partials: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(residual, fn, partials, num_tokens, stream)

    @cute.kernel
    def kernel(
        self,
        r_addr: Int64,
        fn_addr: Int64,
        partials_addr: Int64,
        num_tokens: Int32,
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

        h_base = Int64(split * 64)
        fn_stride = 65
        r_u32_stride = 33
        out_stride = 29

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_ernie_partial_storage_cls(self.fn_streams, self.r_stages))
        s_fn = storage.s_fn.get_tensor(
            cute.make_layout(
                (self.fn_streams, _MIXES, fn_stride),
                stride=(_MIXES * fn_stride, fn_stride, 1),
            )
        )
        s_r = storage.s_r.get_tensor(
            cute.make_layout(
                (self.r_stages, 8, _MHC_MULT, r_u32_stride),
                stride=(
                    8 * _MHC_MULT * r_u32_stride,
                    _MHC_MULT * r_u32_stride,
                    r_u32_stride,
                    1,
                ),
            )
        )
        s_out = storage.s_out.get_tensor(
            cute.make_layout(
                (self.r_stages, 8, out_stride),
                stride=(8 * out_stride, out_stride, 1),
            )
        )

        fn_reg = cute.make_rmem_tensor(
            cute.make_layout((_MHC_MULT, 6), stride=(6, 1)), Float32
        )
        m0 = warp
        m1 = warp + Int32(8)
        m2 = warp + Int32(16)
        c_even = lane * Int32(2)
        c_odd = c_even + Int32(1)

        if const_expr(self.pre_pdl_fn):
            p_per_stage = (self.fn_streams * 64 * (_MIXES // 4)) // _ERNIE_PARTIAL_THREADS
            fn_ld = cute.make_rmem_tensor(
                cute.make_layout((p_per_stage, 4), stride=(4, 1)), Float32
            )
            if const_expr(self.fn_stages == 2):
                _load_fn_stage(s_fn, fn_addr, h_base, tidx, self.fn_streams, 0)
                cute.arch.sync_threads()
                _copy_fn_stage_to_regs(s_fn, fn_reg, m0, m1, m2, c_even, c_odd, 0, 2)
                cute.arch.sync_threads()
                _load_fn_stage_regs(fn_ld, fn_addr, h_base, tidx, 2, 2)
            else:
                _load_fn_stage_regs(fn_ld, fn_addr, h_base, tidx, self.fn_streams, 0)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if const_expr(live_rows_ptr is not None):
                num_tokens = _chunk_live_rows(num_tokens, total_rows, row_offset, live_rows_ptr)
                if m_tile0 * Int32(8) >= num_tokens:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    exit_thread()
                m_tiles_total = (num_tokens + Int32(7)) // Int32(8)
            q0_p = tidx & Int32(7)
            row_p = tidx >> Int32(3)
            s_id0_p = row_p & Int32(3)
            mi0_p = row_p >> Int32(2)
            m_start0 = m_tile0 * Int32(8)
            has_r0 = m_start0 + mi0_p < num_tokens
            r0_u0 = Uint32(0)
            r0_u1 = Uint32(0)
            r0_u2 = Uint32(0)
            r0_u3 = Uint32(0)
            if has_r0:
                tok0 = Int64(m_start0 + mi0_p)
                r_off0 = (
                    tok0 * Int64(_MHC_MULT * _ERNIE_HIDDEN)
                    + Int64(s_id0_p) * Int64(_ERNIE_HIDDEN)
                    + h_base
                    + Int64(q0_p * 8)
                ) * Int64(2)
                r0_u0, r0_u1, r0_u2, r0_u3 = ld_global_v4_u32(r_addr + r_off0)
            _park_fn_stage_regs(s_fn, fn_ld, tidx, self.fn_streams)
            if has_r0:
                ub0 = q0_p * Int32(4)
                s_r[0, mi0_p, s_id0_p, ub0] = r0_u0
                s_r[0, mi0_p, s_id0_p, ub0 + Int32(1)] = r0_u1
                s_r[0, mi0_p, s_id0_p, ub0 + Int32(2)] = r0_u2
                s_r[0, mi0_p, s_id0_p, ub0 + Int32(3)] = r0_u3
            cute.arch.sync_threads()
        else:
            _load_fn_stage(s_fn, fn_addr, h_base, tidx, self.fn_streams, 0)

            if const_expr(self.fn_stages == 2):
                cute.arch.sync_threads()
                _copy_fn_stage_to_regs(s_fn, fn_reg, m0, m1, m2, c_even, c_odd, 0, 2)
                cute.arch.sync_threads()
                _load_fn_stage(s_fn, fn_addr, h_base, tidx, 2, 2)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if const_expr(live_rows_ptr is not None):
                num_tokens = _chunk_live_rows(num_tokens, total_rows, row_offset, live_rows_ptr)
                if m_tile0 * Int32(8) >= num_tokens:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    exit_thread()
                m_tiles_total = (num_tokens + Int32(7)) // Int32(8)
            q0_p = tidx & Int32(7)
            row_p = tidx >> Int32(3)
            s_id0_p = row_p & Int32(3)
            mi0_p = row_p >> Int32(2)
            m_start0 = m_tile0 * Int32(8)
            if m_start0 + mi0_p < num_tokens:
                tok0 = Int64(m_start0 + mi0_p)
                r_off0 = (
                    tok0 * Int64(_MHC_MULT * _ERNIE_HIDDEN)
                    + Int64(s_id0_p) * Int64(_ERNIE_HIDDEN)
                    + h_base
                    + Int64(q0_p * 8)
                ) * Int64(2)
                u0, u1, u2, u3 = ld_global_v4_u32(r_addr + r_off0)
                ub0 = q0_p * Int32(4)
                s_r[0, mi0_p, s_id0_p, ub0] = u0
                s_r[0, mi0_p, s_id0_p, ub0 + Int32(1)] = u1
                s_r[0, mi0_p, s_id0_p, ub0 + Int32(2)] = u2
                s_r[0, mi0_p, s_id0_p, ub0 + Int32(3)] = u3

            cute.arch.sync_threads()

        fn_dst_base = 2 if self.fn_stages == 2 else 0
        _copy_fn_stage_to_regs(
            s_fn, fn_reg, m0, m1, m2, c_even, c_odd, fn_dst_base, self.fn_streams
        )

        acc = cute.make_rmem_tensor(cute.make_layout((8, 3), stride=(3, 1)), Float32)
        split_off = Int64(split) * Int64(_PARTIALS)

        buf = Int32(0)
        m_tile = m_tile0
        while m_tile < m_tiles_total:
            mb_start = m_tile * Int32(8)
            live_mb = num_tokens - mb_start
            if live_mb > Int32(8):
                live_mb = Int32(8)

            nu0 = Uint32(0)
            nu1 = Uint32(0)
            nu2 = Uint32(0)
            nu3 = Uint32(0)
            has_next = Int32(0)
            if const_expr(self.double_buf):
                next_m = m_tile + grid_m
                next_start = next_m * Int32(8)
                mi_n = tidx >> Int32(5)
                if next_m < m_tiles_total and next_start + mi_n < num_tokens:
                    has_next = Int32(1)
                    q_n = tidx & Int32(7)
                    s_id_n = (tidx >> Int32(3)) & Int32(3)
                    tok_n = Int64(next_start + mi_n)
                    r_off_n = (
                        tok_n * Int64(_MHC_MULT * _ERNIE_HIDDEN)
                        + Int64(s_id_n) * Int64(_ERNIE_HIDDEN)
                        + h_base
                        + Int64(q_n * 8)
                    ) * Int64(2)
                    nu0, nu1, nu2, nu3 = ld_global_v4_u32(r_addr + r_off_n)
            else:
                if m_tile != m_tile0:
                    mi_c = tidx >> Int32(5)
                    if mi_c < live_mb:
                        q_c = tidx & Int32(7)
                        s_id_c = (tidx >> Int32(3)) & Int32(3)
                        tok_m = Int64(mb_start + mi_c)
                        r_off_m = (
                            tok_m * Int64(_MHC_MULT * _ERNIE_HIDDEN)
                            + Int64(s_id_c) * Int64(_ERNIE_HIDDEN)
                            + h_base
                            + Int64(q_c * 8)
                        ) * Int64(2)
                        u0, u1, u2, u3 = ld_global_v4_u32(r_addr + r_off_m)
                        ub_c = q_c * Int32(4)
                        s_r[0, mi_c, s_id_c, ub_c] = u0
                        s_r[0, mi_c, s_id_c, ub_c + Int32(1)] = u1
                        s_r[0, mi_c, s_id_c, ub_c + Int32(2)] = u2
                        s_r[0, mi_c, s_id_c, ub_c + Int32(3)] = u3
                    cute.arch.sync_threads()

            _reduce_microbatch_partials(s_r, fn_reg, acc, s_out, buf, live_mb, warp, lane)

            if warp < live_mb:
                u0 = s_r[buf, warp, 0, lane]
                u1 = s_r[buf, warp, 1, lane]
                u2 = s_r[buf, warp, 2, lane]
                u3 = s_r[buf, warp, 3, lane]
                sq_val = _warp_allreduce_sum(_sq_quad_u32(u0, u1, u2, u3))
                if lane == Int32(0):
                    s_out[buf, warp, Int32(0)] = sq_val
            if const_expr(self.double_buf):
                if has_next != Int32(0):
                    nbuf = Int32(1) - buf
                    mi_s = tidx >> Int32(5)
                    s_id_s = (tidx >> Int32(3)) & Int32(3)
                    ub_s = (tidx & Int32(7)) * Int32(4)
                    s_r[nbuf, mi_s, s_id_s, ub_s] = nu0
                    s_r[nbuf, mi_s, s_id_s, ub_s + Int32(1)] = nu1
                    s_r[nbuf, mi_s, s_id_s, ub_s + Int32(2)] = nu2
                    s_r[nbuf, mi_s, s_id_s, ub_s + Int32(3)] = nu3

            cute.arch.sync_threads()

            if warp < live_mb:
                if lane < Int32(_PARTIALS):
                    p_tok = partials_addr + Int64(mb_start + warp) * Int64(64 * _PARTIALS * 4)
                    st_global_f32(
                        p_tok + (split_off + Int64(lane)) * Int64(4),
                        s_out[buf, warp, lane],
                    )

            m_tile = m_tile + grid_m
            if const_expr(self.double_buf):
                buf = Int32(1) - buf

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _post_pre_u32_stage_a_body(
    tok: Int64,
    warp: Int32,
    lane: Int32,
    x_addr: Int64,
    r_addr: Int64,
    pp_addr: Int64,
    pc_addr: Int64,
    r_out_addr: Int64,
    s_r: cute.Tensor,
    s_out: cute.Tensor,
    h_base: Int64,
    h_bytes: Int64,
    in_bounds: bool,
) -> None:
    c_pc = Float32(0.0)
    c_pp = Float32(0.0)
    if in_bounds:
        if lane < Int32(16):
            c_pc = _ld_global_f32_ordered(
                pc_addr + (tok * Int64(16) + Int64(lane)) * Int64(4)
            )
        if lane < Int32(4):
            c_pp = _ld_global_f32_ordered(
                pp_addr + (tok * Int64(4) + Int64(lane)) * Int64(4)
            )
    pp0 = Float32(cute.arch.shuffle_sync(c_pp, Int32(0)))
    pp1 = Float32(cute.arch.shuffle_sync(c_pp, Int32(1)))
    pp2 = Float32(cute.arch.shuffle_sync(c_pp, Int32(2)))
    pp3 = Float32(cute.arch.shuffle_sync(c_pp, Int32(3)))
    pc00 = Float32(cute.arch.shuffle_sync(c_pc, Int32(0)))
    pc01 = Float32(cute.arch.shuffle_sync(c_pc, Int32(1)))
    pc02 = Float32(cute.arch.shuffle_sync(c_pc, Int32(2)))
    pc03 = Float32(cute.arch.shuffle_sync(c_pc, Int32(3)))
    pc10 = Float32(cute.arch.shuffle_sync(c_pc, Int32(4)))
    pc11 = Float32(cute.arch.shuffle_sync(c_pc, Int32(5)))
    pc12 = Float32(cute.arch.shuffle_sync(c_pc, Int32(6)))
    pc13 = Float32(cute.arch.shuffle_sync(c_pc, Int32(7)))
    pc20 = Float32(cute.arch.shuffle_sync(c_pc, Int32(8)))
    pc21 = Float32(cute.arch.shuffle_sync(c_pc, Int32(9)))
    pc22 = Float32(cute.arch.shuffle_sync(c_pc, Int32(10)))
    pc23 = Float32(cute.arch.shuffle_sync(c_pc, Int32(11)))
    pc30 = Float32(cute.arch.shuffle_sync(c_pc, Int32(12)))
    pc31 = Float32(cute.arch.shuffle_sync(c_pc, Int32(13)))
    pc32 = Float32(cute.arch.shuffle_sync(c_pc, Int32(14)))
    pc33 = Float32(cute.arch.shuffle_sync(c_pc, Int32(15)))

    sq_val = Float32(0.0)
    if in_bounds:
        x_off = (tok * Int64(_ERNIE_HIDDEN) + h_base + Int64(lane * 2)) * Int64(2)
        r_base = r_addr + (tok * Int64(_MHC_MULT * _ERNIE_HIDDEN) + h_base + Int64(lane * 2)) * Int64(2)
        ro_base = r_out_addr + (tok * Int64(_MHC_MULT * _ERNIE_HIDDEN) + h_base + Int64(lane * 2)) * Int64(2)
        xu = _ld_global_u32_ordered(x_addr + x_off)
        r0u = _ld_global_u32_ordered(r_base)
        r1u = _ld_global_u32_ordered(r_base + h_bytes)
        r2u = _ld_global_u32_ordered(r_base + Int64(2) * h_bytes)
        r3u = _ld_global_u32_ordered(r_base + Int64(3) * h_bytes)
        o0, o1, o2, o3 = mix_post_pair_u32(
            xu, r0u, r1u, r2u, r3u,
            pp0, pp1, pp2, pp3,
            pc00, pc01, pc02, pc03,
            pc10, pc11, pc12, pc13,
            pc20, pc21, pc22, pc23,
            pc30, pc31, pc32, pc33,
        )
        st_global_u32(ro_base, o0)
        st_global_u32(ro_base + h_bytes, o1)
        st_global_u32(ro_base + Int64(2) * h_bytes, o2)
        st_global_u32(ro_base + Int64(3) * h_bytes, o3)
        s_r[0, warp, 0, lane] = o0
        s_r[0, warp, 1, lane] = o1
        s_r[0, warp, 2, lane] = o2
        s_r[0, warp, 3, lane] = o3
        sq_val = _sq_quad_u32(o0, o1, o2, o3)

    for shift in cutlass.range_constexpr(5):
        sq_val = sq_val + Float32(cute.arch.shuffle_sync_bfly(sq_val, offset=1 << shift))
    if in_bounds and lane == Int32(0):
        s_out[0, warp, Int32(0)] = sq_val


class ErnieMhcPostPreU32PartialKernel:
    """32-bit 1-warp-per-token persistent S=64 partial kernel for low-M fused post+pre.

    Doubles CTA grid parallelism over ``block_m=16`` for ``rows <= 32`` (e.g. ``M=16``
    launches 128 CTAs across 128 SMs instead of 64 CTAs), halves Stage A registers,
    and preserves exact IEEE reduction order matching ``ErnieMhcPostPreV2PartialKernel``.

    PDL contract (``use_pdl=True`` and ``pre_pdl_fn=True``): static weight
    matrix ``fn`` is intentionally prefetched ahead of ``griddepcontrol_wait()``
    and must remain static/ready before the preceding PDL launch; dynamic
    operands (``x``, ``residual``, ``prev_post``, ``prev_comb``) are read
    strictly after ``griddepcontrol_wait()``.
    """

    def __init__(
        self,
        *,
        max_m_tiles: int = 11,
        split_first: bool = False,
        use_pdl: bool = True,
        fn_stages: int = 2,
        pre_pdl_fn: bool = True,
    ):
        self.max_m_tiles = int(max_m_tiles)
        self.split_first = bool(split_first)
        self.use_pdl = bool(use_pdl)
        self.fn_stages = int(fn_stages)
        if self.fn_stages not in (1, 2):
            raise ValueError(f"fn_stages must be 1 or 2, got {self.fn_stages}")
        self.fn_streams = _MHC_MULT // self.fn_stages
        self.pre_pdl_fn = bool(pre_pdl_fn)

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        residual: cute.Pointer,
        prev_post: cute.Pointer,
        prev_comb: cute.Pointer,
        fn: cute.Pointer,
        partials: cute.Pointer,
        residual_out: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
    ):
        if num_tokens > Int32(0):
            m_tiles_total = (num_tokens + Int32(7)) // Int32(8)
            grid_m = m_tiles_total
            if const_expr(self.max_m_tiles > 0):
                if grid_m > Int32(self.max_m_tiles):
                    grid_m = Int32(self.max_m_tiles)
            grid = (
                (Int32(_ERNIE_SPLITS), grid_m, Int32(1))
                if const_expr(self.split_first)
                else (grid_m, Int32(_ERNIE_SPLITS), Int32(1))
            )
            if const_expr(live_rows_ptr is None):
                self.kernel(
                    Int64(x.toint()),
                    Int64(residual.toint()),
                    Int64(prev_post.toint()),
                    Int64(prev_comb.toint()),
                    Int64(fn.toint()),
                    Int64(partials.toint()),
                    Int64(residual_out.toint()),
                    num_tokens,
                    m_tiles_total,
                    grid_m,
                ).launch(
                    grid=grid,
                    block=(_ERNIE_PARTIAL_THREADS, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )
            else:
                self.kernel(
                    Int64(x.toint()),
                    Int64(residual.toint()),
                    Int64(prev_post.toint()),
                    Int64(prev_comb.toint()),
                    Int64(fn.toint()),
                    Int64(partials.toint()),
                    Int64(residual_out.toint()),
                    num_tokens,
                    m_tiles_total,
                    grid_m,
                    live_rows_ptr,
                    num_tokens if const_expr(total_rows is None) else total_rows,
                    Int32(0) if const_expr(row_offset is None) else row_offset,
                ).launch(
                    grid=grid,
                    block=(_ERNIE_PARTIAL_THREADS, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        residual: cute.Pointer,
        prev_post: cute.Pointer,
        prev_comb: cute.Pointer,
        fn: cute.Pointer,
        partials: cute.Pointer,
        residual_out: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(x, residual, prev_post, prev_comb, fn, partials, residual_out, num_tokens, stream)

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,
        r_addr: Int64,
        pp_addr: Int64,
        pc_addr: Int64,
        fn_addr: Int64,
        partials_addr: Int64,
        r_out_addr: Int64,
        num_tokens: Int32,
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

        h_base = Int64(split * 64)
        fn_stride = 65
        r_u32_stride = 33
        out_stride = 29

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(
            _ernie_partial_storage_cls(self.fn_streams, 1, include_sq=False)
        )
        s_fn = storage.s_fn.get_tensor(
            cute.make_layout(
                (self.fn_streams, _MIXES, fn_stride),
                stride=(_MIXES * fn_stride, fn_stride, 1),
            )
        )
        s_r = storage.s_r.get_tensor(
            cute.make_layout(
                (1, 8, _MHC_MULT, r_u32_stride),
                stride=(
                    8 * _MHC_MULT * r_u32_stride,
                    _MHC_MULT * r_u32_stride,
                    r_u32_stride,
                    1,
                ),
            )
        )
        s_out = storage.s_out.get_tensor(
            cute.make_layout(
                (1, 8, out_stride),
                stride=(8 * out_stride, out_stride, 1),
            )
        )

        fn_reg = cute.make_rmem_tensor(
            cute.make_layout((_MHC_MULT, 6), stride=(6, 1)), Float32
        )
        m0 = warp
        m1 = warp + Int32(8)
        m2 = warp + Int32(16)
        c_even = lane * Int32(2)
        c_odd = c_even + Int32(1)

        if const_expr(self.pre_pdl_fn):
            p_per_stage = (self.fn_streams * 64 * (_MIXES // 4)) // _ERNIE_PARTIAL_THREADS
            fn_ld = cute.make_rmem_tensor(
                cute.make_layout((p_per_stage, 4), stride=(4, 1)), Float32
            )
            if const_expr(self.fn_stages == 2):
                _load_fn_stage(s_fn, fn_addr, h_base, tidx, self.fn_streams, 0)
                cute.arch.sync_threads()
                _copy_fn_stage_to_regs(s_fn, fn_reg, m0, m1, m2, c_even, c_odd, 0, 2)
                cute.arch.sync_threads()
                _load_fn_stage_regs(fn_ld, fn_addr, h_base, tidx, 2, 2)
            else:
                _load_fn_stage_regs(fn_ld, fn_addr, h_base, tidx, self.fn_streams, 0)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if const_expr(live_rows_ptr is not None):
                num_tokens = _chunk_live_rows(num_tokens, total_rows, row_offset, live_rows_ptr)
                if m_tile0 * Int32(8) >= num_tokens:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    exit_thread()
                m_tiles_total = (num_tokens + Int32(7)) // Int32(8)
            _park_fn_stage_regs(s_fn, fn_ld, tidx, self.fn_streams)
            cute.arch.sync_threads()
            fn_dst_base = 2 if self.fn_stages == 2 else 0
            _copy_fn_stage_to_regs(
                s_fn, fn_reg, m0, m1, m2, c_even, c_odd, fn_dst_base, self.fn_streams
            )
        else:
            _load_fn_stage(s_fn, fn_addr, h_base, tidx, self.fn_streams, 0)
            cute.arch.sync_threads()
            _copy_fn_stage_to_regs(s_fn, fn_reg, m0, m1, m2, c_even, c_odd, 0, self.fn_streams)
            if const_expr(self.fn_stages == 2):
                cute.arch.sync_threads()
                _load_fn_stage(s_fn, fn_addr, h_base, tidx, 2, 2)
                cute.arch.sync_threads()
                _copy_fn_stage_to_regs(s_fn, fn_reg, m0, m1, m2, c_even, c_odd, 2, 2)
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if const_expr(live_rows_ptr is not None):
                num_tokens = _chunk_live_rows(num_tokens, total_rows, row_offset, live_rows_ptr)
                if m_tile0 * Int32(8) >= num_tokens:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    exit_thread()
                m_tiles_total = (num_tokens + Int32(7)) // Int32(8)

        acc = cute.make_rmem_tensor(cute.make_layout((8, 3), stride=(3, 1)), Float32)
        split_off = Int64(split) * Int64(_PARTIALS)
        h_bytes = Int64(_ERNIE_HIDDEN * 2)

        m_tile = m_tile0
        while m_tile < m_tiles_total:
            mb_start = m_tile * Int32(8)
            live_mb = num_tokens - mb_start
            if live_mb > Int32(8):
                live_mb = Int32(8)
            in_b = warp < live_mb
            tok = Int64(mb_start + warp)
            _post_pre_u32_stage_a_body(
                tok, warp, lane,
                x_addr, r_addr, pp_addr, pc_addr, r_out_addr,
                s_r, s_out, h_base, h_bytes, in_b,
            )
            cute.arch.sync_threads()
            _reduce_microbatch_partials(s_r, fn_reg, acc, s_out, Int32(0), live_mb, warp, lane)
            cute.arch.sync_threads()
            if warp < live_mb and lane < Int32(_PARTIALS):
                p_tok = partials_addr + Int64(mb_start + warp) * Int64(64 * _PARTIALS * 4)
                st_global_f32(
                    p_tok + (split_off + Int64(lane)) * Int64(4),
                    s_out[0, warp, lane],
                )
            m_tile = m_tile + grid_m

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _load_post_pre_src_v2(
    tok: Int64,
    q2: Int32,
    h_base: Int64,
    h_bytes: Int64,
    x_addr: Int64,
    r_addr: Int64,
    pp_addr: Int64,
    pc_addr: Int64,
    use_evict: cutlass.Constexpr[bool],
    src_policy: Uint64,
):
    c_pc = _ld_global_f32_ordered(pc_addr + (tok * Int64(16) + Int64(q2)) * Int64(4))
    c_pp = Float32(0.0)
    if q2 < Int32(4):
        c_pp = _ld_global_f32_ordered(pp_addr + (tok * Int64(4) + Int64(q2)) * Int64(4))
    x_off = (tok * Int64(_ERNIE_HIDDEN) + h_base + Int64(q2 * 4)) * Int64(2)
    r_base = r_addr + (tok * Int64(_MHC_MULT * _ERNIE_HIDDEN) + h_base + Int64(q2 * 4)) * Int64(2)
    if const_expr(use_evict):
        xu0, xu1 = ld_global_v2_u32_l2hint(x_addr + x_off, src_policy)
        r0u0, r0u1 = ld_global_v2_u32_l2hint(r_base, src_policy)
        r1u0, r1u1 = ld_global_v2_u32_l2hint(r_base + h_bytes, src_policy)
        r2u0, r2u1 = ld_global_v2_u32_l2hint(r_base + Int64(2) * h_bytes, src_policy)
        r3u0, r3u1 = ld_global_v2_u32_l2hint(r_base + Int64(3) * h_bytes, src_policy)
    else:
        xu0, xu1 = ld_global_v2_u32(x_addr + x_off)
        r0u0, r0u1 = ld_global_v2_u32(r_base)
        r1u0, r1u1 = ld_global_v2_u32(r_base + h_bytes)
        r2u0, r2u1 = ld_global_v2_u32(r_base + Int64(2) * h_bytes)
        r3u0, r3u1 = ld_global_v2_u32(r_base + Int64(3) * h_bytes)
    return c_pc, c_pp, xu0, xu1, r0u0, r0u1, r1u0, r1u1, r2u0, r2u1, r3u0, r3u1


class ErnieMhcPostPreV2PartialKernel:
    """64-bit vectorized persistent S=64 partial kernel for fused ERNIE mHC post+pre.

    Processes 16 tokens per CTA step: Stage A uses 64-bit ``ld_global_v2_u32`` /
    ``st_global_v2_u32`` across all 256 threads (16 tokens x 16 chunks), stores
    ``residual_out``, populates ``s_r[2, 8, 4, 33]``, and computes ``sq_val`` in
    registers. Stage B runs both 8-token ``_warp_reduce_scatter_24`` passes out
    of SMEM with zero extra global reads and only 2 barriers per 16 tokens.

    PDL contract (``use_pdl=True`` and ``pre_pdl_fn=True``): static weight
    matrix ``fn`` is intentionally prefetched ahead of ``griddepcontrol_wait()``
    and must remain static/ready before the preceding PDL launch; dynamic
    operands (``x``, ``residual``, ``prev_post``, ``prev_comb``) are read
    strictly after ``griddepcontrol_wait()``.
    """

    def __init__(
        self,
        *,
        max_m_tiles: int = 8,
        split_first: bool = False,
        use_pdl: bool = True,
        fn_stages: int = 2,
        pre_pdl_fn: bool = False,
        evict_src_min_rows: int = -1,
        prefetch_next: bool = False,
    ):
        self.max_m_tiles = int(max_m_tiles)
        if self.max_m_tiles < 0:
            raise ValueError(f"max_m_tiles must be non-negative, got {self.max_m_tiles}")
        self.split_first = bool(split_first)
        self.use_pdl = bool(use_pdl)
        self.fn_stages = int(fn_stages)
        if self.fn_stages not in (1, 2):
            raise ValueError(f"fn_stages must be 1 or 2, got {self.fn_stages}")
        self.fn_streams = _MHC_MULT // self.fn_stages
        self.pre_pdl_fn = bool(pre_pdl_fn)
        self.evict_src_min_rows = int(evict_src_min_rows)
        self.prefetch_next = bool(prefetch_next)

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        residual: cute.Pointer,
        prev_post: cute.Pointer,
        prev_comb: cute.Pointer,
        fn: cute.Pointer,
        partials: cute.Pointer,
        residual_out: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
    ):
        if num_tokens > Int32(0):
            m_tiles_total = (num_tokens + Int32(15)) // Int32(16)
            grid_m = m_tiles_total
            if const_expr(self.max_m_tiles > 0):
                if grid_m > Int32(self.max_m_tiles):
                    grid_m = Int32(self.max_m_tiles)
            grid = (
                (Int32(_ERNIE_SPLITS), grid_m, Int32(1))
                if const_expr(self.split_first)
                else (grid_m, Int32(_ERNIE_SPLITS), Int32(1))
            )
            evict_flag = Int32(0)
            if const_expr(self.evict_src_min_rows >= 0):
                if num_tokens > Int32(self.evict_src_min_rows):
                    evict_flag = Int32(1)
            if const_expr(live_rows_ptr is None):
                self.kernel(
                    Int64(x.toint()),
                    Int64(residual.toint()),
                    Int64(prev_post.toint()),
                    Int64(prev_comb.toint()),
                    Int64(fn.toint()),
                    Int64(partials.toint()),
                    Int64(residual_out.toint()),
                    num_tokens,
                    m_tiles_total,
                    grid_m,
                    evict_flag,
                ).launch(
                    grid=grid,
                    block=(_ERNIE_PARTIAL_THREADS, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )
            else:
                self.kernel(
                    Int64(x.toint()),
                    Int64(residual.toint()),
                    Int64(prev_post.toint()),
                    Int64(prev_comb.toint()),
                    Int64(fn.toint()),
                    Int64(partials.toint()),
                    Int64(residual_out.toint()),
                    num_tokens,
                    m_tiles_total,
                    grid_m,
                    evict_flag,
                    live_rows_ptr,
                    num_tokens if const_expr(total_rows is None) else total_rows,
                    Int32(0) if const_expr(row_offset is None) else row_offset,
                ).launch(
                    grid=grid,
                    block=(_ERNIE_PARTIAL_THREADS, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        residual: cute.Pointer,
        prev_post: cute.Pointer,
        prev_comb: cute.Pointer,
        fn: cute.Pointer,
        partials: cute.Pointer,
        residual_out: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(x, residual, prev_post, prev_comb, fn, partials, residual_out, num_tokens, stream)

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,
        r_addr: Int64,
        pp_addr: Int64,
        pc_addr: Int64,
        fn_addr: Int64,
        partials_addr: Int64,
        r_out_addr: Int64,
        num_tokens: Int32,
        m_tiles_total: Int32,
        grid_m: Int32,
        evict_flag: Int32,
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

        h_base = Int64(split * 64)
        fn_stride = 65
        r_u32_stride = 33
        out_stride = 29

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(
            _ernie_partial_storage_cls(self.fn_streams, 2, include_sq=True)
        )
        s_fn = storage.s_fn.get_tensor(
            cute.make_layout(
                (self.fn_streams, _MIXES, fn_stride),
                stride=(_MIXES * fn_stride, fn_stride, 1),
            )
        )
        s_r = storage.s_r.get_tensor(
            cute.make_layout(
                (2, 8, _MHC_MULT, r_u32_stride),
                stride=(
                    8 * _MHC_MULT * r_u32_stride,
                    _MHC_MULT * r_u32_stride,
                    r_u32_stride,
                    1,
                ),
            )
        )
        s_out = storage.s_out.get_tensor(
            cute.make_layout(
                (2, 8, out_stride),
                stride=(8 * out_stride, out_stride, 1),
            )
        )
        s_sq = storage.s_sq.get_tensor(
            cute.make_layout((2, 8), stride=(8, 1))
        )

        fn_reg = cute.make_rmem_tensor(
            cute.make_layout((_MHC_MULT, 6), stride=(6, 1)), Float32
        )
        m0 = warp
        m1 = warp + Int32(8)
        m2 = warp + Int32(16)
        c_even = lane * Int32(2)
        c_odd = c_even + Int32(1)

        tok_loc = tidx >> Int32(4)
        mb_post = tok_loc >> Int32(3)
        tok_in_mb = tok_loc & Int32(7)
        half_warp = lane >> Int32(4)
        q2 = lane & Int32(15)
        u0_off = q2 * Int32(2)
        u1_off = u0_off + Int32(1)
        shfl_base = half_warp * Int32(16)
        h_bytes = Int64(_ERNIE_HIDDEN * 2)

        src_policy = Uint64(0)
        if const_expr(self.evict_src_min_rows >= 0):
            src_policy = weight_stream_policy(evict_flag)

        c_pc = Float32(0.0)
        c_pp = Float32(0.0)
        xu0 = xu1 = Uint32(0)
        r0u0 = r0u1 = Uint32(0)
        r1u0 = r1u1 = Uint32(0)
        r2u0 = r2u1 = Uint32(0)
        r3u0 = r3u1 = Uint32(0)

        if const_expr(self.pre_pdl_fn):
            p_per_stage = (self.fn_streams * 64 * (_MIXES // 4)) // _ERNIE_PARTIAL_THREADS
            fn_ld = cute.make_rmem_tensor(
                cute.make_layout((p_per_stage, 4), stride=(4, 1)), Float32
            )
            if const_expr(self.fn_stages == 2):
                _load_fn_stage(s_fn, fn_addr, h_base, tidx, self.fn_streams, 0)
                cute.arch.sync_threads()
                _copy_fn_stage_to_regs(s_fn, fn_reg, m0, m1, m2, c_even, c_odd, 0, 2)
                cute.arch.sync_threads()
                _load_fn_stage_regs(fn_ld, fn_addr, h_base, tidx, 2, 2)
            else:
                _load_fn_stage_regs(fn_ld, fn_addr, h_base, tidx, self.fn_streams, 0)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if const_expr(live_rows_ptr is not None):
                num_tokens = _chunk_live_rows(num_tokens, total_rows, row_offset, live_rows_ptr)
                if m_tile0 * Int32(16) >= num_tokens:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    exit_thread()
                m_tiles_total = (num_tokens + Int32(15)) // Int32(16)

            t0_start = m_tile0 * Int32(16)
            if t0_start + tok_loc < num_tokens:
                src_tok0 = Int64(t0_start + tok_loc)
                (
                    c_pc, c_pp, xu0, xu1, r0u0, r0u1, r1u0, r1u1, r2u0, r2u1, r3u0, r3u1,
                ) = _load_post_pre_src_v2(
                    src_tok0, q2, h_base, h_bytes, x_addr, r_addr, pp_addr, pc_addr,
                    self.evict_src_min_rows >= 0, src_policy,
                )

            _park_fn_stage_regs(s_fn, fn_ld, tidx, self.fn_streams)
            cute.arch.sync_threads()
            fn_dst_base = 2 if self.fn_stages == 2 else 0
            _copy_fn_stage_to_regs(
                s_fn, fn_reg, m0, m1, m2, c_even, c_odd, fn_dst_base, self.fn_streams
            )
        else:
            _load_fn_stage(s_fn, fn_addr, h_base, tidx, self.fn_streams, 0)
            cute.arch.sync_threads()
            _copy_fn_stage_to_regs(s_fn, fn_reg, m0, m1, m2, c_even, c_odd, 0, self.fn_streams)

            if const_expr(self.fn_stages == 2):
                cute.arch.sync_threads()
                _load_fn_stage(s_fn, fn_addr, h_base, tidx, 2, 2)
                cute.arch.sync_threads()
                _copy_fn_stage_to_regs(s_fn, fn_reg, m0, m1, m2, c_even, c_odd, 2, 2)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if const_expr(live_rows_ptr is not None):
                num_tokens = _chunk_live_rows(num_tokens, total_rows, row_offset, live_rows_ptr)
                if m_tile0 * Int32(16) >= num_tokens:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    exit_thread()
                m_tiles_total = (num_tokens + Int32(15)) // Int32(16)

        acc = cute.make_rmem_tensor(cute.make_layout((8, 3), stride=(3, 1)), Float32)
        split_off = Int64(split) * Int64(_PARTIALS)

        m_tile = m_tile0
        while m_tile < m_tiles_total:
            tile_start = m_tile * Int32(16)
            live_tile = num_tokens - tile_start
            if live_tile > Int32(16):
                live_tile = Int32(16)

            in_bounds_w = tok_loc < live_tile
            if const_expr(not (self.pre_pdl_fn or self.prefetch_next)):
                c_pc = Float32(0.0)
                c_pp = Float32(0.0)
                if in_bounds_w:
                    src_tok = Int64(tile_start + tok_loc)
                    c_pc = _ld_global_f32_ordered(
                        pc_addr + (src_tok * Int64(16) + Int64(q2)) * Int64(4)
                    )
                    if q2 < Int32(4):
                        c_pp = _ld_global_f32_ordered(
                            pp_addr + (src_tok * Int64(4) + Int64(q2)) * Int64(4)
                        )
            elif const_expr(not self.prefetch_next):
                if m_tile != m_tile0:
                    c_pc = Float32(0.0)
                    c_pp = Float32(0.0)
                    if in_bounds_w:
                        (
                            c_pc, c_pp, xu0, xu1, r0u0, r0u1, r1u0, r1u1, r2u0, r2u1, r3u0, r3u1,
                        ) = _load_post_pre_src_v2(
                            Int64(tile_start + tok_loc), q2, h_base, h_bytes,
                            x_addr, r_addr, pp_addr, pc_addr,
                            self.evict_src_min_rows >= 0, src_policy,
                        )
            elif const_expr(not self.pre_pdl_fn):
                if m_tile == m_tile0:
                    c_pc = Float32(0.0)
                    c_pp = Float32(0.0)
                    if in_bounds_w:
                        (
                            c_pc, c_pp, xu0, xu1, r0u0, r0u1, r1u0, r1u1, r2u0, r2u1, r3u0, r3u1,
                        ) = _load_post_pre_src_v2(
                            Int64(tile_start + tok_loc), q2, h_base, h_bytes,
                            x_addr, r_addr, pp_addr, pc_addr,
                            self.evict_src_min_rows >= 0, src_policy,
                        )

            pp0 = Float32(cute.arch.shuffle_sync(c_pp, shfl_base))
            pp1 = Float32(cute.arch.shuffle_sync(c_pp, shfl_base + Int32(1)))
            pp2 = Float32(cute.arch.shuffle_sync(c_pp, shfl_base + Int32(2)))
            pp3 = Float32(cute.arch.shuffle_sync(c_pp, shfl_base + Int32(3)))
            pc00 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base))
            pc01 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(1)))
            pc02 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(2)))
            pc03 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(3)))
            pc10 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(4)))
            pc11 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(5)))
            pc12 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(6)))
            pc13 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(7)))
            pc20 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(8)))
            pc21 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(9)))
            pc22 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(10)))
            pc23 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(11)))
            pc30 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(12)))
            pc31 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(13)))
            pc32 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(14)))
            pc33 = Float32(cute.arch.shuffle_sync(c_pc, shfl_base + Int32(15)))

            sq_val = Float32(0.0)
            if in_bounds_w:
                tok = Int64(tile_start + tok_loc)
                ro_base = r_out_addr + (tok * Int64(_MHC_MULT * _ERNIE_HIDDEN) + h_base + Int64(q2 * 4)) * Int64(2)
                if const_expr(not (self.pre_pdl_fn or self.prefetch_next)):
                    x_off = (tok * Int64(_ERNIE_HIDDEN) + h_base + Int64(q2 * 4)) * Int64(2)
                    r_base = r_addr + (tok * Int64(_MHC_MULT * _ERNIE_HIDDEN) + h_base + Int64(q2 * 4)) * Int64(2)
                    if const_expr(self.evict_src_min_rows >= 0):
                        xu0, xu1 = ld_global_v2_u32_l2hint(x_addr + x_off, src_policy)
                        r0u0, r0u1 = ld_global_v2_u32_l2hint(r_base, src_policy)
                        r1u0, r1u1 = ld_global_v2_u32_l2hint(r_base + h_bytes, src_policy)
                        r2u0, r2u1 = ld_global_v2_u32_l2hint(r_base + Int64(2) * h_bytes, src_policy)
                        r3u0, r3u1 = ld_global_v2_u32_l2hint(r_base + Int64(3) * h_bytes, src_policy)
                    else:
                        xu0, xu1 = ld_global_v2_u32(x_addr + x_off)
                        r0u0, r0u1 = ld_global_v2_u32(r_base)
                        r1u0, r1u1 = ld_global_v2_u32(r_base + h_bytes)
                        r2u0, r2u1 = ld_global_v2_u32(r_base + Int64(2) * h_bytes)
                        r3u0, r3u1 = ld_global_v2_u32(r_base + Int64(3) * h_bytes)

                o0a, o1a, o2a, o3a = mix_post_pair_u32(
                    xu0, r0u0, r1u0, r2u0, r3u0,
                    pp0, pp1, pp2, pp3,
                    pc00, pc01, pc02, pc03,
                    pc10, pc11, pc12, pc13,
                    pc20, pc21, pc22, pc23,
                    pc30, pc31, pc32, pc33,
                )
                o0b, o1b, o2b, o3b = mix_post_pair_u32(
                    xu1, r0u1, r1u1, r2u1, r3u1,
                    pp0, pp1, pp2, pp3,
                    pc00, pc01, pc02, pc03,
                    pc10, pc11, pc12, pc13,
                    pc20, pc21, pc22, pc23,
                    pc30, pc31, pc32, pc33,
                )
                st_global_v2_u32(ro_base, o0a, o0b)
                st_global_v2_u32(ro_base + h_bytes, o1a, o1b)
                st_global_v2_u32(ro_base + Int64(2) * h_bytes, o2a, o2b)
                st_global_v2_u32(ro_base + Int64(3) * h_bytes, o3a, o3b)

                s_r[mb_post, tok_in_mb, 0, u0_off] = o0a
                s_r[mb_post, tok_in_mb, 0, u1_off] = o0b
                s_r[mb_post, tok_in_mb, 1, u0_off] = o1a
                s_r[mb_post, tok_in_mb, 1, u1_off] = o1b
                s_r[mb_post, tok_in_mb, 2, u0_off] = o2a
                s_r[mb_post, tok_in_mb, 2, u1_off] = o2b
                s_r[mb_post, tok_in_mb, 3, u0_off] = o3a
                s_r[mb_post, tok_in_mb, 3, u1_off] = o3b

                sq_val = _sq_quad_u32(o0a, o1a, o2a, o3a) + _sq_quad_u32(o0b, o1b, o2b, o3b)

            for shift in cutlass.range_constexpr(4):
                sq_val = sq_val + Float32(cute.arch.shuffle_sync_bfly(sq_val, offset=1 << shift))
            if in_bounds_w and q2 == Int32(0):
                s_sq[mb_post, tok_in_mb] = sq_val

            if const_expr(self.prefetch_next):
                next_m = m_tile + grid_m
                next_start = next_m * Int32(16)
                c_pc = Float32(0.0)
                c_pp = Float32(0.0)
                if next_m < m_tiles_total and next_start + tok_loc < num_tokens:
                    (
                        c_pc, c_pp, xu0, xu1, r0u0, r0u1, r1u0, r1u1, r2u0, r2u1, r3u0, r3u1,
                    ) = _load_post_pre_src_v2(
                        Int64(next_start + tok_loc), q2, h_base, h_bytes,
                        x_addr, r_addr, pp_addr, pc_addr,
                        self.evict_src_min_rows >= 0, src_policy,
                    )

            cute.arch.sync_threads()

            mb_i = Int32(0)
            while mb_i < Int32(2):
                mb_start = tile_start + mb_i * Int32(8)
                if mb_start < num_tokens:
                    live_mb = num_tokens - mb_start
                    if live_mb > Int32(8):
                        live_mb = Int32(8)
                    _reduce_microbatch_partials(
                        s_r, fn_reg, acc, s_out, mb_i, live_mb, warp, lane
                    )
                    if warp < live_mb and lane == Int32(0):
                        s_out[mb_i, warp, Int32(0)] = s_sq[mb_i, warp]
                mb_i = mb_i + Int32(1)

            cute.arch.sync_threads()

            mb_w = Int32(0)
            while mb_w < Int32(2):
                mb_start = tile_start + mb_w * Int32(8)
                if mb_start < num_tokens:
                    live_mb = num_tokens - mb_start
                    if live_mb > Int32(8):
                        live_mb = Int32(8)
                    if warp < live_mb and lane < Int32(_PARTIALS):
                        p_tok = partials_addr + Int64(mb_start + warp) * Int64(64 * _PARTIALS * 4)
                        st_global_f32(
                            p_tok + (split_off + Int64(lane)) * Int64(4),
                            s_out[mb_w, warp, lane],
                        )
                mb_w = mb_w + Int32(1)

            m_tile = m_tile + grid_m

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class ErnieMhcPreFinalizeKernel:
    """Two-barrier vectorized finalize for S=64 ERNIE mHC-pre and post+pre.

    Supports ``overlap_sinkhorn=True`` (``threads=288`` or ``544``: ``y_warps`` reduce ``y``
    across named barrier ``bar.sync 1, y_threads`` while the extra warp runs the 20-step
    Sinkhorn loop in parallel) as well as ``threads=256/512`` legacy modes.
    """

    def __init__(
        self,
        *,
        threads: int = 288,
        rms_eps: float = 1.0e-6,
        hc_eps: float = 1.0e-6,
        sinkhorn_iters: int = 20,
        norm_eps: float = 1.0e-6,
        eps_outside_sqrt: bool = True,
        use_pdl: bool = True,
        preload_r: bool = False,
        sinkhorn_at_end: bool = True,
        overlap_sinkhorn: bool = True,
        prefetch_nw: bool = True,
        early_part_sync: bool = False,
        drop_r_vecs: bool = False,
        early_nw: bool = False,
        evict_r_min_rows: int = -1,
        evict_y_min_rows: int = -1,
    ):
        self.threads = int(threads)
        self.overlap_sinkhorn = bool(overlap_sinkhorn)
        if self.overlap_sinkhorn:
            if self.threads not in (288, 544):
                raise ValueError(f"overlap_sinkhorn requires threads=288 or 544, got {self.threads}")
            self.y_warps = (self.threads // 32) - 1
        else:
            if self.threads not in (256, 512):
                raise ValueError(f"threads must be 256 or 512, got {self.threads}")
            self.y_warps = self.threads // 32
        self.y_threads = self.y_warps * 32
        self.nwarps = self.threads // 32
        self.v4_iters = (_ERNIE_HIDDEN // 8) // self.y_threads
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.norm_eps = float(norm_eps)
        self.eps_outside_sqrt = bool(eps_outside_sqrt)
        self.use_pdl = bool(use_pdl)
        self.preload_r = bool(preload_r)
        self.sinkhorn_at_end = bool(sinkhorn_at_end)
        self.prefetch_nw = bool(prefetch_nw)
        self.early_part_sync = bool(early_part_sync)
        self.drop_r_vecs = bool(drop_r_vecs)
        self.early_nw = bool(early_nw)
        self.evict_r_min_rows = int(evict_r_min_rows)
        self.evict_y_min_rows = int(evict_y_min_rows)

    @cute.jit
    def _launch(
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
        live_rows_ptr: cute.Pointer | None = None,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
    ):
        if num_tokens > Int32(0):
            evict_r_flag = Int32(0)
            if const_expr(self.evict_r_min_rows >= 0):
                if num_tokens > Int32(self.evict_r_min_rows):
                    evict_r_flag = Int32(1)
            evict_y_flag = Int32(0)
            if const_expr(self.evict_y_min_rows >= 0):
                if num_tokens > Int32(self.evict_y_min_rows):
                    evict_y_flag = Int32(1)
            if const_expr(live_rows_ptr is None):
                self.kernel(
                    Int64(residual.toint()),
                    Int64(partials.toint()),
                    Int64(scale.toint()),
                    Int64(base.toint()),
                    Int64(norm.toint()),
                    Int64(post.toint()),
                    Int64(comb.toint()),
                    Int64(y.toint()),
                    evict_r_flag,
                    evict_y_flag,
                ).launch(
                    grid=(num_tokens, 1, 1),
                    block=(self.threads, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )
            else:
                self.kernel(
                    Int64(residual.toint()),
                    Int64(partials.toint()),
                    Int64(scale.toint()),
                    Int64(base.toint()),
                    Int64(norm.toint()),
                    Int64(post.toint()),
                    Int64(comb.toint()),
                    Int64(y.toint()),
                    evict_r_flag,
                    evict_y_flag,
                    num_tokens,
                    live_rows_ptr,
                    num_tokens if const_expr(total_rows is None) else total_rows,
                    Int32(0) if const_expr(row_offset is None) else row_offset,
                ).launch(
                    grid=(num_tokens, 1, 1),
                    block=(self.threads, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )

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
        self._launch(residual, partials, scale, base, norm, post, comb, y, num_tokens, stream)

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
        evict_r_flag: Int32,
        evict_y_flag: Int32,
        num_tokens: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
    ):
        tok = Int64(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_ernie_finalize_storage_cls(self.threads))
        s_part = storage.partials.get_tensor(cute.make_layout((_PARTIALS,), stride=(1,)))
        s_norm = storage.norm_sums.get_tensor(cute.make_layout((self.nwarps,), stride=(1,)))

        sc0 = ld_global_nc_f32(scale_addr)
        sc1 = ld_global_nc_f32(scale_addr + Int64(4))
        sc2 = ld_global_nc_f32(scale_addr + Int64(8))
        b_lane = Float32(0.0)
        if lane < Int32(_MIXES):
            b_lane = ld_global_nc_f32(base_addr + Int64(lane) * Int64(4))

        load_r = (warp < Int32(self.y_warps)) if const_expr(self.overlap_sinkhorn) else True
        nw0 = cute.make_rmem_tensor(cute.make_layout((self.v4_iters, 4), stride=(4, 1)), Uint32)
        if const_expr(self.early_nw):
            if load_r:
                self._load_nw(nw0, tidx, norm_addr)

        r_policy = Uint64(0)
        if const_expr(self.evict_r_min_rows >= 0):
            r_policy = weight_stream_policy(evict_r_flag)
        y_policy = Uint64(0)
        if const_expr(self.evict_y_min_rows >= 0):
            y_policy = weight_stream_policy(evict_y_flag)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(live_rows_ptr is not None):
            eff_tokens = _chunk_live_rows(num_tokens, total_rows, row_offset, live_rows_ptr)
            if Int32(tok) >= eff_tokens:
                exit_thread()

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

        r_vecs = cute.make_rmem_tensor(
            cute.make_layout(
                (1 if (self.early_part_sync and self.drop_r_vecs) else self.v4_iters, _MHC_MULT, 4),
                stride=(_MHC_MULT * 4, 4, 1),
            ),
            Uint32,
        )
        str_b = Int64(_ERNIE_HIDDEN * 2)
        if const_expr(not self.early_part_sync):
            if load_r:
                for it in cutlass.range_constexpr(self.v4_iters):
                    self._load_r_iter(r_vecs, it, it, tok, tidx, r_addr, str_b, r_policy)

        cute.arch.sync_threads()

        mean_sq = Float32(s_part[0]) / Float32(4 * _ERNIE_HIDDEN)
        inv_rms = Float32(0.0)
        if const_expr(self.eps_outside_sqrt):
            inv_rms = Float32(1.0) / (_sqrt_rn_f32(mean_sq) + Float32(self.rms_eps))
        else:
            inv_rms = cute.math.rsqrt(mean_sq + Float32(self.rms_eps), fastmath=True)

        if const_expr(self.overlap_sinkhorn):
            if warp == Int32(self.y_warps):
                self._run_post_sinkhorn(
                    tok, lane, inv_rms, sc1, sc2, b_lane, s_part, post_addr, comb_addr
                )
            else:
                self._run_y_norm(
                    tok, tidx, warp, lane, inv_rms, sc0, b_lane,
                    s_part, s_norm, r_vecs, nw0, r_addr, str_b, r_policy, y_policy,
                    norm_addr, y_addr, True,
                )
        else:
            if const_expr(not self.sinkhorn_at_end):
                if warp == Int32(0):
                    self._run_post_sinkhorn(
                        tok, lane, inv_rms, sc1, sc2, b_lane, s_part, post_addr, comb_addr
                    )
            self._run_y_norm(
                tok, tidx, warp, lane, inv_rms, sc0, b_lane,
                s_part, s_norm, r_vecs, nw0, r_addr, str_b, r_policy, y_policy,
                norm_addr, y_addr, False,
            )
            if const_expr(self.sinkhorn_at_end):
                if warp == Int32(0):
                    self._run_post_sinkhorn(
                        tok, lane, inv_rms, sc1, sc2, b_lane, s_part, post_addr, comb_addr
                    )

    @cute.jit
    def _load_nw(self, nw0: cute.Tensor, tidx: Int32, norm_addr: Int64) -> None:
        for it in cutlass.range_constexpr(self.v4_iters):
            h_off = Int64(it * self.y_threads + tidx) * Int64(8)
            a, b, c, d = ld_global_nc_v4_u32(norm_addr + h_off * Int64(2))
            nw0[it, 0], nw0[it, 1], nw0[it, 2], nw0[it, 3] = a, b, c, d

    @cute.jit
    def _load_r_iter(
        self,
        r_vecs: cute.Tensor,
        dst_it: cutlass.Constexpr[int],
        src_it: cutlass.Constexpr[int],
        tok: Int64,
        tidx: Int32,
        r_addr: Int64,
        str_b: Int64,
        r_policy: Uint64,
    ) -> None:
        h_r = Int64(src_it * self.y_threads + tidx) * Int64(8)
        r_b = r_addr + (tok * Int64(4 * _ERNIE_HIDDEN) + h_r) * Int64(2)
        for s_id in cutlass.range_constexpr(_MHC_MULT):
            if const_expr(self.evict_r_min_rows >= 0):
                ra, rb, rc, rd = ld_global_v4_u32_l2hint(r_b + Int64(s_id) * str_b, r_policy)
            else:
                ra, rb, rc, rd = ld_global_v4_u32(r_b + Int64(s_id) * str_b)
            r_vecs[dst_it, s_id, 0] = ra
            r_vecs[dst_it, s_id, 1] = rb
            r_vecs[dst_it, s_id, 2] = rc
            r_vecs[dst_it, s_id, 3] = rd

    @cute.jit
    def _run_y_norm(
        self,
        tok: Int64,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        inv_rms: Float32,
        sc0: Float32,
        b_lane: Float32,
        s_part: cute.Tensor,
        s_norm: cute.Tensor,
        r_vecs: cute.Tensor,
        nw0: cute.Tensor,
        r_addr: Int64,
        str_b: Int64,
        r_policy: Uint64,
        y_policy: Uint64,
        norm_addr: Int64,
        y_addr: Int64,
        named_bar: cutlass.Constexpr[bool],
    ):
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

        if const_expr(self.early_part_sync and not self.drop_r_vecs):
            for it in cutlass.range_constexpr(self.v4_iters):
                self._load_r_iter(r_vecs, it, it, tok, tidx, r_addr, str_b, r_policy)

        y_pre_u32 = cute.make_rmem_tensor(
            cute.make_layout((self.v4_iters, 4), stride=(4, 1)), Uint32
        )
        sq_y = Float32(0.0)
        for it in cutlass.range_constexpr(self.v4_iters):
            r_it = 0 if const_expr(self.early_part_sync and self.drop_r_vecs) else it
            if const_expr(self.early_part_sync and self.drop_r_vecs):
                self._load_r_iter(r_vecs, 0, it, tok, tidx, r_addr, str_b, r_policy)
            for u_idx in cutlass.range_constexpr(4):
                r0a, r0b = bfloat2_to_float2_scaled(r_vecs[r_it, 0, u_idx], Float32(1.0))
                r1a, r1b = bfloat2_to_float2_scaled(r_vecs[r_it, 1, u_idx], Float32(1.0))
                r2a, r2b = bfloat2_to_float2_scaled(r_vecs[r_it, 2, u_idx], Float32(1.0))
                r3a, r3b = bfloat2_to_float2_scaled(r_vecs[r_it, 3, u_idx], Float32(1.0))
                yp = pack_f32x2_to_bfloat2_rn(
                    p0 * r0a + p1 * r1a + p2 * r2a + p3 * r3a,
                    p0 * r0b + p1 * r1b + p2 * r2b + p3 * r3b,
                )
                y_pre_u32[it, u_idx] = yp
                ya, yb = _bf16_lo(yp), _bf16_hi(yp)
                sq_y = sq_y + ya * ya + yb * yb

        if const_expr(not self.early_nw and self.prefetch_nw):
            self._load_nw(nw0, tidx, norm_addr)

        sq_y = _warp_allreduce_sum(sq_y)
        if lane == Int32(0):
            s_norm[warp] = sq_y
        if const_expr(named_bar):
            _bar_sync_named(1, self.y_threads)
        else:
            cute.arch.sync_threads()

        if const_expr(not self.early_nw and not self.prefetch_nw):
            self._load_nw(nw0, tidx, norm_addr)

        w_val = Float32(0.0)
        if lane < Int32(self.y_warps):
            w_val = Float32(s_norm[lane])
        total_sq = _warp_allreduce_sum(w_val)
        y_rms = cute.math.rsqrt(
            total_sq / Float32(_ERNIE_HIDDEN) + Float32(self.norm_eps),
            fastmath=True,
        )

        y_tok = y_addr + tok * Int64(_ERNIE_HIDDEN * 2)
        for it in cutlass.range_constexpr(self.v4_iters):
            h_off = Int64(it * self.y_threads + tidx) * Int64(8)
            o_arr = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Uint32)
            for u_idx in cutlass.range_constexpr(4):
                ya, yb = bfloat2_to_float2_scaled(y_pre_u32[it, u_idx], y_rms)
                nwa, nwb = bfloat2_to_float2_scaled(nw0[it, u_idx], Float32(1.0))
                o_arr[u_idx] = pack_f32x2_to_bfloat2_rn(ya * nwa, yb * nwb)
            y_ptr = y_tok + h_off * Int64(2)
            if const_expr(self.evict_y_min_rows >= 0):
                st_global_v4_u32_l2hint(y_ptr, o_arr[0], o_arr[1], o_arr[2], o_arr[3], y_policy)
            else:
                st_global_v4_u32(y_ptr, o_arr[0], o_arr[1], o_arr[2], o_arr[3])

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
    "ErnieMhcPostPreU32PartialKernel",
    "ErnieMhcPostPreV2PartialKernel",
    "ErnieMhcPreFinalizeKernel",
]
