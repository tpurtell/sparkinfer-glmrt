"""Fused 3-pass BF16-split dual-router for ERNIE 5.5 Flash (``[M, 4096] @ [512, 4096]^T``).

Only corrected scores (``sigmoid(logits0) + sigmoid(logits1) + bias``) compete for
top-10 expert IDs; ties within selection order break toward the lower expert ID.
Output weights sum the uncorrected sigmoids over the ten winners, normalize, and
scale by the gathered ``scale[id]``.

Architecture & Per-Row Bitwise Invariance
-----------------------------------------
Every FP32 weight matrix ``w0, w1 [512, 4096]`` is decomposed online into three
exact BF16 components ``w = w_p0 + w_p1 + w_p2`` (full 24-bit significand precision),
accumulated into FP32 via Tensor Core ``mma.m16n8k16.f32.bf16`` across four fixed
1024-element K chunks (with K64 Kahan compensation on pass 0 and exact IEEE-754
``two_sum`` reduction across chunks and passes).

Every live-``rows`` regime executes the exact same 4-chunk reduction tree so row ``i``
is strictly bitwise identical across all batch widths ``M = 1..4096``:

* ``rows <= 16``:   ``_DualRouterProjSmall(tile_m=16, tile_n_exp=4, stages=3)`` (4 parallel K-warps)
* ``rows <= 32``:   ``_DualRouterProjSmall(tile_m=16, tile_n_exp=8, stages=3)``
* ``rows <= 80``:   ``_DualRouterProjSmall(tile_m=16, tile_n_exp=16, stages=2)``
* ``rows <= 1024``: ``_DualRouterProjMid(tile_m=64, tile_n_exp=16, warp=(2,4), stages=3)`` (2 CTAs/SM)
* ``rows > 1024``:  ``_DualRouterProjLarge(tile_m=64, tile_n_exp=32, warp=(4,4), stages=3)`` (collaborative SMEM split + ``ldmatrix.x4``)
* Epilogue:         ``_DualRouterSelect`` (128-thread PDL-overlapped top-10 selector)

No live request quantity enters any compile or cache key.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    cp_async4_shared_global,
    div_rn_f32,
    fmax_f32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_v2_f32,
    st_shared_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from ._common import Operand, Scalar, compile_program
from ._qwen4_kernels import _sigmoid

_HIDDEN = 4096
_EXPERTS = 512
_TOPK = 10
_K_CHUNKS = 4
_BLOCKS_PER_CHUNK = 64 // _K_CHUNKS


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


@dsl_user_op
def _ld_global_nc_v4_f32(base_ptr: Int64, *, loc=None, ip=None):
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
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_global_v4_f32_ordered(base_ptr: Int64, *, loc=None, ip=None):
    """Side-effecting v4 FP32 load so LLVM cannot hoist scratch reads above PDL wait."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _add_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Explicit IEEE-754 RNE add preventing algebraic reassociation in TwoSum."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sub_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Explicit IEEE-754 RNE subtract preventing algebraic reassociation in TwoSum."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _two_sum_f32(a: Float32, b: Float32):
    """Error-free Knuth transformation: exact ``a + b == s + e`` in FP32."""
    s = _add_rn_f32(a, b)
    v = _sub_rn_f32(s, a)
    e = _add_rn_f32(_sub_rn_f32(a, _sub_rn_f32(s, v)), _sub_rn_f32(b, v))
    return s, e


@cute.jit
def _split_f32x2_to_3x_bf16x2(wa: Float32, wb: Float32):
    p0 = pack_f32x2_to_bfloat2(wa, wb)
    r1a = wa - _bf16_lo(p0)
    r1b = wb - _bf16_hi(p0)
    p1 = pack_f32x2_to_bfloat2(r1a, r1b)
    r2a = r1a - _bf16_lo(p1)
    r2b = r1b - _bf16_hi(p1)
    p2 = pack_f32x2_to_bfloat2(r2a, r2b)
    return p0, p1, p2


@cute.jit
def _split_f32x4_to_3x_bf16x4(u0: Uint32, u1: Uint32, u2: Uint32, u3: Uint32):
    p0a, p1a, p2a = _split_f32x2_to_3x_bf16x2(u32_as_f32(u0), u32_as_f32(u1))
    p0b, p1b, p2b = _split_f32x2_to_3x_bf16x2(u32_as_f32(u2), u32_as_f32(u3))
    return (p0a, p0b), (p1a, p1b), (p2a, p2b)


@cute.jit
def _fold_kahan_k64(seg0: cute.Tensor, a0: cute.Tensor, c0: cute.Tensor, frags: cutlass.Constexpr):
    for i in cutlass.range_constexpr(frags):
        y = seg0[i] - c0[i]
        t = a0[i] + y
        c0[i] = (t - a0[i]) - y
        a0[i] = t


@cute.jit
def _combine_passes_f32(hi: Float32, lo: Float32, p1: Float32, p2: Float32) -> Float32:
    hi_f, err_f = _two_sum_f32(hi, p1)
    lo_f = _add_rn_f32(_add_rn_f32(lo, err_f), p2)
    return _add_rn_f32(hi_f, lo_f)


class _DualRouterProjSmall:
    """Small-M fused dual projection (4 parallel K-warps of 1024 K each)."""

    def __init__(self, *, tile_m: int = 16, tile_n_exp: int = 4, stages: int = 3, use_pdl: bool = True):
        self.tile_m = int(tile_m)
        self.tile_n_exp = int(tile_n_exp)
        self.bn = 2 * self.tile_n_exp
        self.bn_padded = max(8, self.bn)
        self.warps = _K_CHUNKS
        self.threads = self.warps * 32
        self.stages = int(stages)
        self.use_pdl = bool(use_pdl)
        self.m_tiles = self.tile_m // 16
        self.n_tiles = self.bn_padded // 8
        self.frags = self.m_tiles * self.n_tiles * 4
        self.a_stage_bytes = self.tile_m * 128
        self.w_stage_bytes = self.bn * 256
        self.stage_bytes = self.a_stage_bytes + self.w_stage_bytes
        self.warp_ring_bytes = self.stages * self.stage_bytes
        self.ring_bytes = self.warps * self.warp_ring_bytes
        self.reduce_bytes = self.warps * 4 * self.tile_m * self.bn_padded * 4
        self.smem_bytes = max(self.ring_bytes, self.reduce_bytes)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.smem_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        grid_n = _EXPERTS // self.tile_n_exp
        self.kernel(
            Int64(x.toint()), Int64(w0.toint()), Int64(w1.toint()), Int64(scratch.toint()), rows,
        ).launch(grid=(grid_n, grid_m, 1), block=(self.threads, 1, 1), use_pdl=self.use_pdl, stream=stream)

    @cute.jit
    def _load_warp_stage(self, stage_addr: Int32, x_tile: Int64, w0_tile: Int64, w1_tile: Int64,
                         k_block: Int32, live_rows: Int32, lane: Int32):
        k_elem = Int64(k_block) * Int64(64)
        a_chunks = self.tile_m * 8
        for q in cutlass.range_constexpr(_ceil_div(a_chunks, 32)):
            idx = lane + Int32(q * 32)
            if idx < Int32(a_chunks):
                row = idx >> Int32(3)
                if row < live_rows:
                    chunk = idx & Int32(7)
                    swz_chunk = chunk ^ (row & Int32(7))
                    dst = stage_addr + row * Int32(128) + swz_chunk * Int32(16)
                    src = x_tile + Int64(row) * Int64(_HIDDEN * 2) + (k_elem + Int64(chunk * 8)) * Int64(2)
                    cp_async4_shared_global(dst, src)
        w_chunks = self.bn * 16
        sa_end = stage_addr + Int32(self.a_stage_bytes)
        for q in cutlass.range_constexpr(_ceil_div(w_chunks, 32)):
            idx = lane + Int32(q * 32)
            if idx < Int32(w_chunks):
                row = idx >> Int32(4)
                chunk = idx & Int32(15)
                swz_chunk = chunk ^ (row & Int32(7))
                dst = sa_end + row * Int32(256) + swz_chunk * Int32(16)
                if row < Int32(self.tile_n_exp):
                    src = w0_tile + Int64(row) * Int64(_HIDDEN * 4) + (k_elem + Int64(chunk * 4)) * Int64(4)
                    cp_async4_shared_global(dst, src)
                else:
                    src = w1_tile + Int64(row - Int32(self.tile_n_exp)) * Int64(_HIDDEN * 4) + (k_elem + Int64(chunk * 4)) * Int64(4)
                    cp_async4_shared_global(dst, src)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _mma_warp_k64(self, stage_addr: Int32, a0: cute.Tensor, c0: cute.Tensor,
                      a1: cute.Tensor, a2: cute.Tensor, mat: Int32, mrow: Int32, g: Int32, j: Int32):
        sw_base = stage_addr + Int32(self.a_stage_bytes)
        swz_a = mrow & Int32(7)
        seg0 = cute.make_rmem_tensor((self.frags,), Float32)
        for i in cutlass.range_constexpr(self.frags):
            seg0[i] = Float32(0.0)
        for step in cutlass.range_constexpr(4):
            apiece = ((Int32(2 * step) + (mat >> Int32(1))) ^ swz_a) * Int32(16)
            xa = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
            for mt in cutlass.range_constexpr(self.m_tiles):
                arow = Int32(mt * 16) + Int32(8) * (mat & Int32(1)) + mrow
                u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(stage_addr + arow * Int32(128) + apiece)
                xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3] = u0, u1, u2, u3
            for nt in cutlass.range_constexpr(self.n_tiles):
                nrow = Int32(nt * 8) + g
                b0_p0, b0_p1, b0_p2 = Uint32(0), Uint32(0), Uint32(0)
                b1_p0, b1_p1, b1_p2 = Uint32(0), Uint32(0), Uint32(0)
                if nrow < Int32(self.bn):
                    w_row_base = sw_base + nrow * Int32(256)
                    k_byte0 = Int32(step * 64 + j * 8)
                    k_byte1 = k_byte0 + Int32(32)
                    c0_idx = (k_byte0 >> Int32(4)) ^ (nrow & Int32(7))
                    c1_idx = (k_byte1 >> Int32(4)) ^ (nrow & Int32(7))
                    w_u0, w_u1 = ld_shared_v2_u32(w_row_base + c0_idx * Int32(16) + (k_byte0 & Int32(15)))
                    w_u2, w_u3 = ld_shared_v2_u32(w_row_base + c1_idx * Int32(16) + (k_byte1 & Int32(15)))
                    b0_p0, b0_p1, b0_p2 = _split_f32x2_to_3x_bf16x2(u32_as_f32(w_u0), u32_as_f32(w_u1))
                    b1_p0, b1_p1, b1_p2 = _split_f32x2_to_3x_bf16x2(u32_as_f32(w_u2), u32_as_f32(w_u3))
                for mt in cutlass.range_constexpr(self.m_tiles):
                    f = 4 * (mt * self.n_tiles + nt)
                    x0, x1, x2, x3 = xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3]
                    seg0[f], seg0[f + 1], seg0[f + 2], seg0[f + 3] = bf16_mma_m16n8k16_f32(
                        seg0[f], seg0[f + 1], seg0[f + 2], seg0[f + 3], x0, x1, x2, x3, b0_p0, b1_p0
                    )
                    a1[f], a1[f + 1], a1[f + 2], a1[f + 3] = bf16_mma_m16n8k16_f32(
                        a1[f], a1[f + 1], a1[f + 2], a1[f + 3], x0, x1, x2, x3, b0_p1, b1_p1
                    )
                    a2[f], a2[f + 1], a2[f + 2], a2[f + 3] = bf16_mma_m16n8k16_f32(
                        a2[f], a2[f + 1], a2[f + 2], a2[f + 3], x0, x1, x2, x3, b0_p2, b1_p2
                    )
        _fold_kahan_k64(seg0, a0, c0, self.frags)

    @cute.kernel
    def kernel(self, x_addr: Int64, w0_addr: Int64, w1_addr: Int64, scratch_addr: Int64, rows: Int32):
        n_tile = Int32(cute.arch.block_idx()[0])
        m_tile = Int32(cute.arch.block_idx()[1])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_k = tidx >> Int32(5)
        lane = tidx & Int32(31)
        mat = lane >> Int32(3)
        mrow = lane & Int32(7)
        g = lane >> Int32(2)
        j = lane & Int32(3)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        buf_ptr = storage.buf.data_ptr()
        ring_base = shared_ptr_to_u32(buf_ptr) + warp_k * Int32(self.warp_ring_bytes)
        s_red = cute.make_tensor(
            cute.recast_ptr(buf_ptr, dtype=Float32),
            cute.make_layout(
                (self.warps, 4, self.tile_m, self.bn_padded),
                stride=(4 * self.tile_m * self.bn_padded, self.tile_m * self.bn_padded, self.bn_padded, 1),
            ),
        )

        row0 = m_tile * Int32(self.tile_m)
        live_rows = rows - row0
        if live_rows > Int32(self.tile_m):
            live_rows = Int32(self.tile_m)

        # Zero tail padding rows in sA once upfront so live K-steps only issue cp.async.
        if live_rows < Int32(self.tile_m):
            a_chunks = self.tile_m * 8
            for q in cutlass.range_constexpr(_ceil_div(a_chunks, 32)):
                idx = lane + Int32(q * 32)
                if idx < Int32(a_chunks):
                    row = idx >> Int32(3)
                    if row >= live_rows:
                        chunk = idx & Int32(7)
                        swz_chunk = chunk ^ (row & Int32(7))
                        off = row * Int32(128) + swz_chunk * Int32(16)
                        for s in cutlass.range_constexpr(self.stages):
                            dst = ring_base + Int32(s * self.stage_bytes) + off
                            for z in cutlass.range_constexpr(4):
                                st_shared_u32(dst + Int32(4 * z), Uint32(0))

        exp0 = n_tile * Int32(self.tile_n_exp)
        x_tile = x_addr + Int64(row0) * Int64(_HIDDEN * 2)
        w0_tile = w0_addr + Int64(exp0) * Int64(_HIDDEN * 4)
        w1_tile = w1_addr + Int64(exp0) * Int64(_HIDDEN * 4)

        a0 = cute.make_rmem_tensor((self.frags,), Float32)
        c0 = cute.make_rmem_tensor((self.frags,), Float32)
        a1 = cute.make_rmem_tensor((self.frags,), Float32)
        a2 = cute.make_rmem_tensor((self.frags,), Float32)
        for i in cutlass.range_constexpr(self.frags):
            a0[i] = Float32(0.0); c0[i] = Float32(0.0); a1[i] = Float32(0.0); a2[i] = Float32(0.0)

        k_start = warp_k * Int32(_BLOCKS_PER_CHUNK)
        for pre in cutlass.range_constexpr(self.stages - 1):
            st_addr = ring_base + Int32(pre * self.stage_bytes)
            if const_expr(pre < _BLOCKS_PER_CHUNK):
                self._load_warp_stage(st_addr, x_tile, w0_tile, w1_tile, k_start + Int32(pre), live_rows, lane)

        for local_k in cutlass.range(_BLOCKS_PER_CHUNK, unroll=1):
            next_k = local_k + Int32(self.stages - 1)
            if next_k < Int32(_BLOCKS_PER_CHUNK):
                nxt_stage = next_k % Int32(self.stages)
                self._load_warp_stage(
                    ring_base + nxt_stage * Int32(self.stage_bytes), x_tile, w0_tile, w1_tile,
                    k_start + next_k, live_rows, lane,
                )
                cute.arch.cp_async_wait_group(self.stages - 1)
            else:
                cute.arch.cp_async_wait_group(0)
            # cp.async.wait_group only orders the calling lane; a per-warp barrier
            # covers cross-lane SMEM reads and tail zeroing without CTA stalling.
            warp_bar = warp_k + Int32(1)
            cute.arch.barrier(barrier_id=warp_bar, number_of_threads=Int32(32))
            cur_stage = local_k % Int32(self.stages)
            self._mma_warp_k64(ring_base + cur_stage * Int32(self.stage_bytes), a0, c0, a1, a2, mat, mrow, g, j)
            cute.arch.barrier(barrier_id=warp_bar, number_of_threads=Int32(32))

        cute.arch.sync_threads()
        for mt in cutlass.range_constexpr(self.m_tiles):
            mr0 = Int32(mt * 16) + g
            mr1 = mr0 + Int32(8)
            for nt in cutlass.range_constexpr(self.n_tiles):
                f = 4 * (mt * self.n_tiles + nt)
                c_lo = Int32(nt * 8) + j * Int32(2)
                s_red[warp_k, 0, mr0, c_lo], s_red[warp_k, 0, mr0, c_lo + 1] = a0[f + 0], a0[f + 1]
                s_red[warp_k, 0, mr1, c_lo], s_red[warp_k, 0, mr1, c_lo + 1] = a0[f + 2], a0[f + 3]
                s_red[warp_k, 1, mr0, c_lo], s_red[warp_k, 1, mr0, c_lo + 1] = -c0[f + 0], -c0[f + 1]
                s_red[warp_k, 1, mr1, c_lo], s_red[warp_k, 1, mr1, c_lo + 1] = -c0[f + 2], -c0[f + 3]
                s_red[warp_k, 2, mr0, c_lo], s_red[warp_k, 2, mr0, c_lo + 1] = a1[f + 0], a1[f + 1]
                s_red[warp_k, 2, mr1, c_lo], s_red[warp_k, 2, mr1, c_lo + 1] = a1[f + 2], a1[f + 3]
                s_red[warp_k, 3, mr0, c_lo], s_red[warp_k, 3, mr0, c_lo + 1] = a2[f + 0], a2[f + 1]
                s_red[warp_k, 3, mr1, c_lo], s_red[warp_k, 3, mr1, c_lo + 1] = a2[f + 2], a2[f + 3]
        cute.arch.sync_threads()

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        total_out = self.tile_m * self.bn
        for q in cutlass.range_constexpr(_ceil_div(total_out, self.threads)):
            idx = tidx + Int32(q * self.threads)
            if idx < Int32(total_out):
                mr = idx // Int32(self.bn)
                mc = idx % Int32(self.bn)
                row = row0 + mr
                if row < rows:
                    hi = s_red[0, 0, mr, mc]
                    lo = s_red[0, 1, mr, mc]
                    p1 = s_red[0, 2, mr, mc]
                    p2 = s_red[0, 3, mr, mc]
                    for w in cutlass.range_constexpr(1, self.warps):
                        hi, e = _two_sum_f32(hi, s_red[w, 0, mr, mc])
                        lo = _add_rn_f32(_add_rn_f32(lo, e), s_red[w, 1, mr, mc])
                        p1 = p1 + s_red[w, 2, mr, mc]
                        p2 = p2 + s_red[w, 3, mr, mc]
                    val = _combine_passes_f32(hi, lo, p1, p2)
                    is_w1 = mc // Int32(self.tile_n_exp)
                    exp_idx = exp0 + (mc % Int32(self.tile_n_exp))
                    dst = scratch_addr + Int64(row) * Int64(4096) + (Int64(is_w1) * Int64(_EXPERTS) + Int64(exp_idx)) * Int64(4)
                    st_global_f32(dst, val)


class _DualRouterProjMid:
    """Medium-M fused projection (64x16 experts, 2x4 warps, 3 stages, 2 CTAs/SM, RF prefetch)."""

    def __init__(self, *, tile_m: int = 64, tile_n_exp: int = 16, warp_m: int = 2, warp_n: int = 4,
                 stages: int = 3, use_pdl: bool = True):
        self.tile_m = int(tile_m)
        self.tile_n_exp = int(tile_n_exp)
        self.bn = 2 * self.tile_n_exp
        self.warp_m = int(warp_m)
        self.warp_n = int(warp_n)
        self.warps = self.warp_m * self.warp_n
        self.threads = self.warps * 32
        self.stages = int(stages)
        self.use_pdl = bool(use_pdl)
        self.warp_rows = self.tile_m // self.warp_m
        self.warp_cols = self.bn // self.warp_n
        self.m_tiles = self.warp_rows // 16
        self.n_tiles = self.warp_cols // 8
        self.frags = self.m_tiles * self.n_tiles * 4
        self.a_stage_bytes = self.tile_m * 128
        self.w_stage_bytes = self.bn * 256
        self.stage_bytes = self.a_stage_bytes + self.w_stage_bytes
        self.ring_bytes = self.stages * self.stage_bytes

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "ring": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.ring_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        grid_n = _EXPERTS // self.tile_n_exp
        self.kernel(
            Int64(x.toint()), Int64(w0.toint()), Int64(w1.toint()), Int64(scratch.toint()), rows,
        ).launch(grid=(grid_n, grid_m, 1), block=(self.threads, 1, 1), use_pdl=self.use_pdl, stream=stream)

    @cute.jit
    def _load_stage(self, stage_addr: Int32, x_tile: Int64, w0_tile: Int64, w1_tile: Int64,
                    k_block: Int32, live_rows: Int32, tidx: Int32):
        k_elem = Int64(k_block) * Int64(64)
        a_chunks = self.tile_m * 8
        for q in cutlass.range_constexpr(_ceil_div(a_chunks, self.threads)):
            idx = tidx + Int32(q * self.threads)
            if idx < Int32(a_chunks):
                row = idx >> Int32(3)
                chunk = idx & Int32(7)
                swz_chunk = chunk ^ (row & Int32(7))
                dst = stage_addr + row * Int32(128) + swz_chunk * Int32(16)
                if row < live_rows:
                    src = x_tile + Int64(row) * Int64(_HIDDEN * 2) + (k_elem + Int64(chunk * 8)) * Int64(2)
                    cp_async4_shared_global(dst, src)
                else:
                    for z in cutlass.range_constexpr(4):
                        st_shared_u32(dst + Int32(4 * z), Uint32(0))
        w_chunks = self.bn * 16
        sa_end = stage_addr + Int32(self.a_stage_bytes)
        for q in cutlass.range_constexpr(_ceil_div(w_chunks, self.threads)):
            idx = tidx + Int32(q * self.threads)
            if idx < Int32(w_chunks):
                row = idx >> Int32(4)
                chunk = idx & Int32(15)
                swz_chunk = chunk ^ (row & Int32(7))
                dst = sa_end + row * Int32(256) + swz_chunk * Int32(16)
                if row < Int32(self.tile_n_exp):
                    src = w0_tile + Int64(row) * Int64(_HIDDEN * 4) + (k_elem + Int64(chunk * 4)) * Int64(4)
                    cp_async4_shared_global(dst, src)
                else:
                    src = w1_tile + Int64(row - Int32(self.tile_n_exp)) * Int64(_HIDDEN * 4) + (k_elem + Int64(chunk * 4)) * Int64(4)
                    cp_async4_shared_global(dst, src)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _load_step_rf(self, stage_addr: Int32, sw_base: Int32, step: int,
                      xa: cute.Tensor, b_rf: cute.Tensor, wm: Int32, wn: Int32,
                      mat: Int32, mrow: Int32, g: Int32, j: Int32):
        swz_a = mrow & Int32(7)
        apiece = ((Int32(2 * step) + (mat >> Int32(1))) ^ swz_a) * Int32(16)
        for mt in cutlass.range_constexpr(self.m_tiles):
            arow = wm * Int32(self.warp_rows) + Int32(mt * 16) + Int32(8) * (mat & Int32(1)) + mrow
            u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(stage_addr + arow * Int32(128) + apiece)
            xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3] = u0, u1, u2, u3
        for nt in cutlass.range_constexpr(self.n_tiles):
            nrow = wn * Int32(self.warp_cols) + Int32(nt * 8) + g
            w_row_base = sw_base + nrow * Int32(256)
            k_byte0 = Int32(step * 64 + j * 8)
            k_byte1 = k_byte0 + Int32(32)
            c0_idx = (k_byte0 >> Int32(4)) ^ (nrow & Int32(7))
            c1_idx = (k_byte1 >> Int32(4)) ^ (nrow & Int32(7))
            w_u0, w_u1 = ld_shared_v2_u32(w_row_base + c0_idx * Int32(16) + (k_byte0 & Int32(15)))
            w_u2, w_u3 = ld_shared_v2_u32(w_row_base + c1_idx * Int32(16) + (k_byte1 & Int32(15)))
            b_rf[6 * nt + 0], b_rf[6 * nt + 1], b_rf[6 * nt + 2] = _split_f32x2_to_3x_bf16x2(u32_as_f32(w_u0), u32_as_f32(w_u1))
            b_rf[6 * nt + 3], b_rf[6 * nt + 4], b_rf[6 * nt + 5] = _split_f32x2_to_3x_bf16x2(u32_as_f32(w_u2), u32_as_f32(w_u3))

    @cute.jit
    def _mma_k64(self, stage_addr: Int32, a0: cute.Tensor, c0: cute.Tensor,
                 a1: cute.Tensor, a2: cute.Tensor, wm: Int32, wn: Int32,
                 mat: Int32, mrow: Int32, g: Int32, j: Int32):
        sw_base = stage_addr + Int32(self.a_stage_bytes)
        seg0 = cute.make_rmem_tensor((self.frags,), Float32)
        for i in cutlass.range_constexpr(self.frags):
            seg0[i] = Float32(0.0)
        xa_cur = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
        xa_nxt = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
        b_cur = cute.make_rmem_tensor((self.n_tiles * 6,), Uint32)
        b_nxt = cute.make_rmem_tensor((self.n_tiles * 6,), Uint32)

        self._load_step_rf(stage_addr, sw_base, 0, xa_cur, b_cur, wm, wn, mat, mrow, g, j)
        for step in cutlass.range_constexpr(4):
            if const_expr(step < 3):
                self._load_step_rf(stage_addr, sw_base, step + 1, xa_nxt, b_nxt, wm, wn, mat, mrow, g, j)
            for nt in cutlass.range_constexpr(self.n_tiles):
                b0_p0, b0_p1, b0_p2 = b_cur[6 * nt + 0], b_cur[6 * nt + 1], b_cur[6 * nt + 2]
                b1_p0, b1_p1, b1_p2 = b_cur[6 * nt + 3], b_cur[6 * nt + 4], b_cur[6 * nt + 5]
                for mt in cutlass.range_constexpr(self.m_tiles):
                    f = 4 * (mt * self.n_tiles + nt)
                    x0, x1, x2, x3 = xa_cur[4 * mt + 0], xa_cur[4 * mt + 1], xa_cur[4 * mt + 2], xa_cur[4 * mt + 3]
                    seg0[f], seg0[f + 1], seg0[f + 2], seg0[f + 3] = bf16_mma_m16n8k16_f32(
                        seg0[f], seg0[f + 1], seg0[f + 2], seg0[f + 3], x0, x1, x2, x3, b0_p0, b1_p0
                    )
                    a1[f], a1[f + 1], a1[f + 2], a1[f + 3] = bf16_mma_m16n8k16_f32(
                        a1[f], a1[f + 1], a1[f + 2], a1[f + 3], x0, x1, x2, x3, b0_p1, b1_p1
                    )
                    a2[f], a2[f + 1], a2[f + 2], a2[f + 3] = bf16_mma_m16n8k16_f32(
                        a2[f], a2[f + 1], a2[f + 2], a2[f + 3], x0, x1, x2, x3, b0_p2, b1_p2
                    )
            if const_expr(step < 3):
                for q in cutlass.range_constexpr(4 * self.m_tiles):
                    xa_cur[q] = xa_nxt[q]
                for q in cutlass.range_constexpr(self.n_tiles * 6):
                    b_cur[q] = b_nxt[q]
        _fold_kahan_k64(seg0, a0, c0, self.frags)

    @cute.kernel
    def kernel(self, x_addr: Int64, w0_addr: Int64, w1_addr: Int64, scratch_addr: Int64, rows: Int32):
        n_tile = Int32(cute.arch.block_idx()[0])
        m_tile = Int32(cute.arch.block_idx()[1])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        wm = warp_id // Int32(self.warp_n)
        wn = warp_id % Int32(self.warp_n)
        mat = lane >> Int32(3)
        mrow = lane & Int32(7)
        g = lane >> Int32(2)
        j = lane & Int32(3)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        ring_base = shared_ptr_to_u32(storage.ring.data_ptr())

        row0 = m_tile * Int32(self.tile_m)
        live_rows = rows - row0
        if live_rows > Int32(self.tile_m):
            live_rows = Int32(self.tile_m)
        exp0 = n_tile * Int32(self.tile_n_exp)
        x_tile = x_addr + Int64(row0) * Int64(_HIDDEN * 2)
        w0_tile = w0_addr + Int64(exp0) * Int64(_HIDDEN * 4)
        w1_tile = w1_addr + Int64(exp0) * Int64(_HIDDEN * 4)

        tot_hi = cute.make_rmem_tensor((self.frags,), Float32)
        tot_lo = cute.make_rmem_tensor((self.frags,), Float32)
        tot1 = cute.make_rmem_tensor((self.frags,), Float32)
        tot2 = cute.make_rmem_tensor((self.frags,), Float32)
        a0 = cute.make_rmem_tensor((self.frags,), Float32)
        c0 = cute.make_rmem_tensor((self.frags,), Float32)
        a1 = cute.make_rmem_tensor((self.frags,), Float32)
        a2 = cute.make_rmem_tensor((self.frags,), Float32)
        for i in cutlass.range_constexpr(self.frags):
            tot_hi[i] = Float32(0.0); tot_lo[i] = Float32(0.0); tot1[i] = Float32(0.0); tot2[i] = Float32(0.0)

        for pre in cutlass.range_constexpr(self.stages - 1):
            self._load_stage(ring_base + Int32(pre * self.stage_bytes), x_tile, w0_tile, w1_tile, Int32(pre), live_rows, tidx)

        for chunk_s in cutlass.range_constexpr(_K_CHUNKS):
            for i in cutlass.range_constexpr(self.frags):
                a0[i] = Float32(0.0); c0[i] = Float32(0.0); a1[i] = Float32(0.0); a2[i] = Float32(0.0)
            for local_k in cutlass.range(_BLOCKS_PER_CHUNK, unroll=1):
                blk = Int32(chunk_s * _BLOCKS_PER_CHUNK) + local_k
                next_blk = blk + Int32(self.stages - 1)
                if next_blk < Int32(64):
                    nxt_stage = next_blk % Int32(self.stages)
                    self._load_stage(
                        ring_base + nxt_stage * Int32(self.stage_bytes), x_tile, w0_tile, w1_tile,
                        next_blk, live_rows, tidx,
                    )
                    cute.arch.cp_async_wait_group(self.stages - 1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                cur_stage = blk % Int32(self.stages)
                self._mma_k64(ring_base + cur_stage * Int32(self.stage_bytes), a0, c0, a1, a2, wm, wn, mat, mrow, g, j)
                cute.arch.sync_threads()
            if const_expr(chunk_s == 0):
                for i in cutlass.range_constexpr(self.frags):
                    tot_hi[i] = a0[i]; tot_lo[i] = -c0[i]; tot1[i] = a1[i]; tot2[i] = a2[i]
            else:
                for i in cutlass.range_constexpr(self.frags):
                    hi_new, err = _two_sum_f32(tot_hi[i], a0[i])
                    tot_hi[i] = hi_new
                    tot_lo[i] = _sub_rn_f32(_add_rn_f32(tot_lo[i], err), c0[i])
                    tot1[i] = tot1[i] + a1[i]
                    tot2[i] = tot2[i] + a2[i]

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        for mt in cutlass.range_constexpr(self.m_tiles):
            r0 = row0 + wm * Int32(self.warp_rows) + Int32(mt * 16) + g
            r1 = r0 + Int32(8)
            for nt in cutlass.range_constexpr(self.n_tiles):
                f = 4 * (mt * self.n_tiles + nt)
                v0 = _combine_passes_f32(tot_hi[f + 0], tot_lo[f + 0], tot1[f + 0], tot2[f + 0])
                v1 = _combine_passes_f32(tot_hi[f + 1], tot_lo[f + 1], tot1[f + 1], tot2[f + 1])
                v2 = _combine_passes_f32(tot_hi[f + 2], tot_lo[f + 2], tot1[f + 2], tot2[f + 2])
                v3 = _combine_passes_f32(tot_hi[f + 3], tot_lo[f + 3], tot1[f + 3], tot2[f + 3])
                col_local = wn * Int32(self.warp_cols) + Int32(nt * 8) + j * Int32(2)
                is_w1 = col_local // Int32(self.tile_n_exp)
                exp_idx = exp0 + (col_local % Int32(self.tile_n_exp))
                off_c = (Int64(is_w1) * Int64(_EXPERTS) + Int64(exp_idx)) * Int64(4)
                if r0 < rows:
                    st_global_v2_f32(scratch_addr + Int64(r0) * Int64(4096) + off_c, v0, v1)
                if r1 < rows:
                    st_global_v2_f32(scratch_addr + Int64(r1) * Int64(4096) + off_c, v2, v3)


class _DualRouterProjLarge:
    """Large-M fused projection (64x32 experts, 4x4 warps, collaborative SMEM split + ldmatrix.x4)."""

    def __init__(self, *, tile_m: int = 64, tile_n_exp: int = 32, warp_m: int = 4, warp_n: int = 4,
                 stages: int = 3, use_pdl: bool = True):
        self.tile_m = int(tile_m)
        self.tile_n_exp = int(tile_n_exp)
        self.bn = 2 * self.tile_n_exp
        self.warp_m = int(warp_m)
        self.warp_n = int(warp_n)
        self.warps = self.warp_m * self.warp_n
        self.threads = self.warps * 32
        self.stages = int(stages)
        self.use_pdl = bool(use_pdl)
        self.warp_rows = self.tile_m // self.warp_m
        self.warp_cols = self.bn // self.warp_n
        self.m_tiles = self.warp_rows // 16
        self.n_tiles = self.warp_cols // 8
        self.n_pairs = self.n_tiles // 2
        self.frags = self.m_tiles * self.n_tiles * 4
        self.sa_stage_bytes = self.tile_m * 128
        self.sw_stage_bytes = self.bn * 256
        self.b_pass_bytes = self.bn * 128
        self.sa_total_bytes = self.stages * self.sa_stage_bytes
        self.sw_total_bytes = self.stages * self.sw_stage_bytes
        self.sb_total_bytes = 3 * self.b_pass_bytes

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sA": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.sa_total_bytes], 128],
            "sW": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.sw_total_bytes], 128],
            "sB": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.sb_total_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        grid_n = _EXPERTS // self.tile_n_exp
        self.kernel(
            Int64(x.toint()), Int64(w0.toint()), Int64(w1.toint()), Int64(scratch.toint()), rows,
        ).launch(grid=(grid_n, grid_m, 1), block=(self.threads, 1, 1), use_pdl=self.use_pdl, stream=stream)

    @cute.jit
    def _load_stage(self, sa_addr: Int32, sw_addr: Int32, x_tile: Int64, w0_tile: Int64,
                    w1_tile: Int64, k_block: Int32, live_rows: Int32, tidx: Int32):
        k_elem = Int64(k_block) * Int64(64)
        a_chunks = self.tile_m * 8
        for q in cutlass.range_constexpr(_ceil_div(a_chunks, self.threads)):
            idx = tidx + Int32(q * self.threads)
            if idx < Int32(a_chunks):
                row = idx >> Int32(3)
                chunk = idx & Int32(7)
                swz_chunk = chunk ^ (row & Int32(7))
                dst = sa_addr + row * Int32(128) + swz_chunk * Int32(16)
                if row < live_rows:
                    src = x_tile + Int64(row) * Int64(_HIDDEN * 2) + (k_elem + Int64(chunk * 8)) * Int64(2)
                    cp_async4_shared_global(dst, src)
                else:
                    for z in cutlass.range_constexpr(4):
                        st_shared_u32(dst + Int32(4 * z), Uint32(0))
        w_chunks = self.bn * 16
        for q in cutlass.range_constexpr(_ceil_div(w_chunks, self.threads)):
            idx = tidx + Int32(q * self.threads)
            if idx < Int32(w_chunks):
                row = idx >> Int32(4)
                chunk = idx & Int32(15)
                dst = sw_addr + row * Int32(256) + chunk * Int32(16)
                if row < Int32(self.tile_n_exp):
                    src = w0_tile + Int64(row) * Int64(_HIDDEN * 4) + (k_elem + Int64(chunk * 4)) * Int64(4)
                    cp_async4_shared_global(dst, src)
                else:
                    src = w1_tile + Int64(row - Int32(self.tile_n_exp)) * Int64(_HIDDEN * 4) + (k_elem + Int64(chunk * 4)) * Int64(4)
                    cp_async4_shared_global(dst, src)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(self, x_addr: Int64, w0_addr: Int64, w1_addr: Int64, scratch_addr: Int64, rows: Int32):
        n_tile = Int32(cute.arch.block_idx()[0])
        m_tile = Int32(cute.arch.block_idx()[1])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        wm = warp_id // Int32(self.warp_n)
        wn = warp_id % Int32(self.warp_n)
        mat = lane >> Int32(3)
        mrow = lane & Int32(7)
        g = lane >> Int32(2)
        j = lane & Int32(3)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        sa_base = shared_ptr_to_u32(storage.sA.data_ptr())
        sw_base = shared_ptr_to_u32(storage.sW.data_ptr())
        sb_base = shared_ptr_to_u32(storage.sB.data_ptr())

        row0 = m_tile * Int32(self.tile_m)
        live_rows = rows - row0
        if live_rows > Int32(self.tile_m):
            live_rows = Int32(self.tile_m)
        exp0 = n_tile * Int32(self.tile_n_exp)
        x_tile = x_addr + Int64(row0) * Int64(_HIDDEN * 2)
        w0_tile = w0_addr + Int64(exp0) * Int64(_HIDDEN * 4)
        w1_tile = w1_addr + Int64(exp0) * Int64(_HIDDEN * 4)

        tot_hi = cute.make_rmem_tensor((self.frags,), Float32)
        tot_lo = cute.make_rmem_tensor((self.frags,), Float32)
        tot1 = cute.make_rmem_tensor((self.frags,), Float32)
        tot2 = cute.make_rmem_tensor((self.frags,), Float32)
        a0 = cute.make_rmem_tensor((self.frags,), Float32)
        c0 = cute.make_rmem_tensor((self.frags,), Float32)
        a1 = cute.make_rmem_tensor((self.frags,), Float32)
        a2 = cute.make_rmem_tensor((self.frags,), Float32)
        seg0 = cute.make_rmem_tensor((self.frags,), Float32)
        for i in cutlass.range_constexpr(self.frags):
            tot_hi[i] = Float32(0.0); tot_lo[i] = Float32(0.0); tot1[i] = Float32(0.0); tot2[i] = Float32(0.0)

        for pre in cutlass.range_constexpr(self.stages - 1):
            self._load_stage(
                sa_base + Int32(pre * self.sa_stage_bytes),
                sw_base + Int32(pre * self.sw_stage_bytes),
                x_tile, w0_tile, w1_tile, Int32(pre), live_rows, tidx,
            )

        swz_m = mrow & Int32(7)
        xa = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
        xb0 = cute.make_rmem_tensor((4 * self.n_pairs,), Uint32)
        xb1 = cute.make_rmem_tensor((4 * self.n_pairs,), Uint32)

        for chunk_s in cutlass.range_constexpr(_K_CHUNKS):
            for i in cutlass.range_constexpr(self.frags):
                a0[i] = Float32(0.0); c0[i] = Float32(0.0); a1[i] = Float32(0.0); a2[i] = Float32(0.0)
            for local_k in cutlass.range(_BLOCKS_PER_CHUNK, unroll=1):
                blk = Int32(chunk_s * _BLOCKS_PER_CHUNK) + local_k
                next_blk = blk + Int32(self.stages - 1)
                if next_blk < Int32(64):
                    nxt_stage = next_blk % Int32(self.stages)
                    self._load_stage(
                        sa_base + nxt_stage * Int32(self.sa_stage_bytes),
                        sw_base + nxt_stage * Int32(self.sw_stage_bytes),
                        x_tile, w0_tile, w1_tile, next_blk, live_rows, tidx,
                    )
                    cute.arch.cp_async_wait_group(self.stages - 1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                cur_stage = blk % Int32(self.stages)
                sa_cur = sa_base + cur_stage * Int32(self.sa_stage_bytes)
                sw_cur = sw_base + cur_stage * Int32(self.sw_stage_bytes)
                # All warps split FP32 weights into 3 swizzled BF16 passes once per stage.
                chunks_8 = self.bn * 8
                for i in cutlass.range_constexpr(_ceil_div(chunks_8, self.threads)):
                    ch = Int32(i * self.threads) + Int32(tidx)
                    if ch < Int32(chunks_8):
                        n = ch >> Int32(3)
                        c = ch & Int32(7)
                        swz_c = (c ^ (n & Int32(7))) * Int32(16)
                        r_off = sw_cur + n * Int32(256) + c * Int32(32)
                        u0, u1, u2, u3 = ld_shared_v4_u32(r_off)
                        u4, u5, u6, u7 = ld_shared_v4_u32(r_off + Int32(16))
                        (p0a, p0b), (p1a, p1b), (p2a, p2b) = _split_f32x4_to_3x_bf16x4(u0, u1, u2, u3)
                        (p0c, p0d), (p1c, p1d), (p2c, p2d) = _split_f32x4_to_3x_bf16x4(u4, u5, u6, u7)
                        b_row = n * Int32(128) + swz_c
                        st_shared_v4_u32(sb_base + b_row, p0a, p0b, p0c, p0d)
                        st_shared_v4_u32(sb_base + Int32(self.b_pass_bytes) + b_row, p1a, p1b, p1c, p1d)
                        st_shared_v4_u32(sb_base + Int32(2 * self.b_pass_bytes) + b_row, p2a, p2b, p2c, p2d)
                cute.arch.sync_threads()

                for i in cutlass.range_constexpr(self.frags):
                    seg0[i] = Float32(0.0)

                for step in cutlass.range_constexpr(4):
                    piece = ((Int32(2 * step) + (mat >> Int32(1))) ^ swz_m) * Int32(16)
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        arow = wm * Int32(self.warp_rows) + Int32(mt * 16) + Int32(8) * (mat & Int32(1)) + mrow
                        u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(sa_cur + arow * Int32(128) + piece)
                        xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3] = u0, u1, u2, u3
                    for np in cutlass.range_constexpr(self.n_pairs):
                        brow = wn * Int32(self.warp_cols) + Int32(np * 16) + Int32(8) * (mat & Int32(1)) + mrow
                        off_b = brow * Int32(128) + piece
                        u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(sb_base + off_b)
                        xb0[4 * np + 0], xb0[4 * np + 1], xb0[4 * np + 2], xb0[4 * np + 3] = u0, u1, u2, u3
                        v0, v1, v2, v3 = ldmatrix_m8n8x4_b16(sb_base + Int32(self.b_pass_bytes) + off_b)
                        xb1[4 * np + 0], xb1[4 * np + 1], xb1[4 * np + 2], xb1[4 * np + 3] = v0, v1, v2, v3
                    for np in cutlass.range_constexpr(self.n_pairs):
                        for mt in cutlass.range_constexpr(self.m_tiles):
                            x0, x1, x2, x3 = xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3]
                            f0 = 4 * (mt * self.n_tiles + 2 * np)
                            f1 = f0 + 4
                            seg0[f0], seg0[f0 + 1], seg0[f0 + 2], seg0[f0 + 3] = bf16_mma_m16n8k16_f32(
                                seg0[f0], seg0[f0 + 1], seg0[f0 + 2], seg0[f0 + 3], x0, x1, x2, x3, xb0[4 * np + 0], xb0[4 * np + 2]
                            )
                            seg0[f1], seg0[f1 + 1], seg0[f1 + 2], seg0[f1 + 3] = bf16_mma_m16n8k16_f32(
                                seg0[f1], seg0[f1 + 1], seg0[f1 + 2], seg0[f1 + 3], x0, x1, x2, x3, xb0[4 * np + 1], xb0[4 * np + 3]
                            )
                            a1[f0], a1[f0 + 1], a1[f0 + 2], a1[f0 + 3] = bf16_mma_m16n8k16_f32(
                                a1[f0], a1[f0 + 1], a1[f0 + 2], a1[f0 + 3], x0, x1, x2, x3, xb1[4 * np + 0], xb1[4 * np + 2]
                            )
                            a1[f1], a1[f1 + 1], a1[f1 + 2], a1[f1 + 3] = bf16_mma_m16n8k16_f32(
                                a1[f1], a1[f1 + 1], a1[f1 + 2], a1[f1 + 3], x0, x1, x2, x3, xb1[4 * np + 1], xb1[4 * np + 3]
                            )
                    for np in cutlass.range_constexpr(self.n_pairs):
                        brow = wn * Int32(self.warp_cols) + Int32(np * 16) + Int32(8) * (mat & Int32(1)) + mrow
                        w0, w1, w2, w3 = ldmatrix_m8n8x4_b16(sb_base + Int32(2 * self.b_pass_bytes) + brow * Int32(128) + piece)
                        for mt in cutlass.range_constexpr(self.m_tiles):
                            x0, x1, x2, x3 = xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3]
                            f0 = 4 * (mt * self.n_tiles + 2 * np)
                            f1 = f0 + 4
                            a2[f0], a2[f0 + 1], a2[f0 + 2], a2[f0 + 3] = bf16_mma_m16n8k16_f32(
                                a2[f0], a2[f0 + 1], a2[f0 + 2], a2[f0 + 3], x0, x1, x2, x3, w0, w2
                            )
                            a2[f1], a2[f1 + 1], a2[f1 + 2], a2[f1 + 3] = bf16_mma_m16n8k16_f32(
                                a2[f1], a2[f1 + 1], a2[f1 + 2], a2[f1 + 3], x0, x1, x2, x3, w1, w3
                            )

                _fold_kahan_k64(seg0, a0, c0, self.frags)
                cute.arch.sync_threads()

            if const_expr(chunk_s == 0):
                for i in cutlass.range_constexpr(self.frags):
                    tot_hi[i] = a0[i]; tot_lo[i] = -c0[i]; tot1[i] = a1[i]; tot2[i] = a2[i]
            else:
                for i in cutlass.range_constexpr(self.frags):
                    hi_new, err = _two_sum_f32(tot_hi[i], a0[i])
                    tot_hi[i] = hi_new
                    tot_lo[i] = _sub_rn_f32(_add_rn_f32(tot_lo[i], err), c0[i])
                    tot1[i] = tot1[i] + a1[i]
                    tot2[i] = tot2[i] + a2[i]

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        for mt in cutlass.range_constexpr(self.m_tiles):
            r0 = row0 + wm * Int32(self.warp_rows) + Int32(mt * 16) + g
            r1 = r0 + Int32(8)
            for nt in cutlass.range_constexpr(self.n_tiles):
                f = 4 * (mt * self.n_tiles + nt)
                v0 = _combine_passes_f32(tot_hi[f + 0], tot_lo[f + 0], tot1[f + 0], tot2[f + 0])
                v1 = _combine_passes_f32(tot_hi[f + 1], tot_lo[f + 1], tot1[f + 1], tot2[f + 1])
                v2 = _combine_passes_f32(tot_hi[f + 2], tot_lo[f + 2], tot1[f + 2], tot2[f + 2])
                v3 = _combine_passes_f32(tot_hi[f + 3], tot_lo[f + 3], tot1[f + 3], tot2[f + 3])
                col_local = wn * Int32(self.warp_cols) + Int32(nt * 8) + j * Int32(2)
                is_w1 = col_local // Int32(self.tile_n_exp)
                exp_idx = exp0 + (col_local % Int32(self.tile_n_exp))
                off_c = (Int64(is_w1) * Int64(_EXPERTS) + Int64(exp_idx)) * Int64(4)
                if r0 < rows:
                    st_global_v2_f32(scratch_addr + Int64(r0) * Int64(4096) + off_c, v0, v1)
                if r1 < rows:
                    st_global_v2_f32(scratch_addr + Int64(r1) * Int64(4096) + off_c, v2, v3)


class _DualRouterSelect:
    """Vectorized 128-thread PDL-overlapped top-10 selector over ``[rows, 2, 512]`` logits."""

    def __init__(self, *, use_pdl: bool = True):
        self.use_pdl = bool(use_pdl)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "c_score": cute.struct.Align[cute.struct.MemRange[Float32, 40], 16],
            "c_id": cute.struct.Align[cute.struct.MemRange[Int32, 40], 16],
            "c_raw": cute.struct.Align[cute.struct.MemRange[Float32, 40], 16],
            "c_scale": cute.struct.Align[cute.struct.MemRange[Float32, 40], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, scratch: cute.Pointer, bias: cute.Pointer, scale: cute.Pointer,
                 ids: cute.Pointer, weights: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(
            Int64(scratch.toint()), Int64(bias.toint()), Int64(scale.toint()),
            Int64(ids.toint()), Int64(weights.toint()),
        ).launch(grid=(rows, 1, 1), block=(128, 1, 1), use_pdl=self.use_pdl, stream=stream)

    @cute.kernel
    def kernel(self, scratch_addr: Int64, bias_addr: Int64, scale_addr: Int64,
               ids_addr: Int64, weights_addr: Int64):
        row = Int64(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        c_score = storage.c_score.get_tensor(cute.make_layout((40,)))
        c_id = storage.c_id.get_tensor(cute.make_layout((40,)))
        c_raw = storage.c_raw.get_tensor(cute.make_layout((40,)))
        c_scale = storage.c_scale.get_tensor(cute.make_layout((40,)))

        # Preload immutable bias & scale before PDL wait while projection finishes.
        off16 = Int64(tidx) * Int64(16)
        b0, b1, b2, b3 = _ld_global_nc_v4_f32(bias_addr + off16)
        s0, s1, s2, s3 = _ld_global_nc_v4_f32(scale_addr + off16)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        row_base = scratch_addr + row * Int64(4096)
        l0_0, l0_1, l0_2, l0_3 = _ld_global_v4_f32_ordered(row_base + off16)
        l1_0, l1_1, l1_2, l1_3 = _ld_global_v4_f32_ordered(row_base + Int64(2048) + off16)

        raw = cute.make_rmem_tensor((4,), Float32)
        sc = cute.make_rmem_tensor((4,), Float32)
        scl = cute.make_rmem_tensor((4,), Float32)

        raw[0] = _sigmoid(l0_0) + _sigmoid(l1_0)
        raw[1] = _sigmoid(l0_1) + _sigmoid(l1_1)
        raw[2] = _sigmoid(l0_2) + _sigmoid(l1_2)
        raw[3] = _sigmoid(l0_3) + _sigmoid(l1_3)
        sc[0], sc[1], sc[2], sc[3] = raw[0] + b0, raw[1] + b1, raw[2] + b2, raw[3] + b3
        scl[0], scl[1], scl[2], scl[3] = s0, s1, s2, s3

        e_base = tidx * Int32(4)
        for k in cutlass.range_constexpr(_TOPK):
            best = sc[0]
            idx = e_base
            for i in cutlass.range_constexpr(1, 4):
                cand = e_base + Int32(i)
                if (sc[i] > best) | ((sc[i] == best) & (cand < idx)):
                    best, idx = sc[i], cand
            for shift in cutlass.range_constexpr(5):
                other = Float32(cute.arch.shuffle_sync_bfly(best, offset=1 << shift))
                other_id = Int32(cute.arch.shuffle_sync_bfly(idx, offset=1 << shift))
                if (other > best) | ((other == best) & (other_id < idx)):
                    best, idx = other, other_id
            for i in cutlass.range_constexpr(4):
                if e_base + Int32(i) == idx:
                    sc[i] = Float32(-float("inf"))
                    slot = warp * Int32(_TOPK) + Int32(k)
                    c_score[slot], c_id[slot], c_raw[slot], c_scale[slot] = best, idx, raw[i], scl[i]

        cute.arch.sync_threads()

        if warp == Int32(0):
            v0, id0, pos0 = c_score[lane], c_id[lane], lane
            v1, id1, pos1 = Float32(-float("inf")), Int32(_EXPERTS), Int32(40)
            if lane < Int32(8):
                p = lane + Int32(32)
                v1, id1, pos1 = c_score[p], c_id[p], p
            denom = Float32(0.0)
            my_id = Int32(0)
            my_raw = Float32(0.0)
            my_scale = Float32(0.0)
            for k in cutlass.range_constexpr(_TOPK):
                best, idx, win_pos = v0, id0, pos0
                if (v1 > best) | ((v1 == best) & (id1 < idx)):
                    best, idx, win_pos = v1, id1, pos1
                for shift in cutlass.range_constexpr(5):
                    other = Float32(cute.arch.shuffle_sync_bfly(best, offset=1 << shift))
                    other_id = Int32(cute.arch.shuffle_sync_bfly(idx, offset=1 << shift))
                    other_pos = Int32(cute.arch.shuffle_sync_bfly(win_pos, offset=1 << shift))
                    if (other > best) | ((other == best) & (other_id < idx)):
                        best, idx, win_pos = other, other_id, other_pos
                if pos0 == win_pos:
                    v0 = Float32(-float("inf"))
                if pos1 == win_pos:
                    v1 = Float32(-float("inf"))
                w_raw = c_raw[win_pos]
                denom = denom + w_raw
                if lane == Int32(k):
                    my_id, my_raw, my_scale = idx, w_raw, c_scale[win_pos]
            if lane < Int32(_TOPK):
                ids_ptr = cute.make_ptr(Int32, ids_addr + row * Int64(40) + Int64(lane) * Int64(4), cute.AddressSpace.gmem, assumed_align=4)
                wts_ptr = cute.make_ptr(Float32, weights_addr + row * Int64(40) + Int64(lane) * Int64(4), cute.AddressSpace.gmem, assumed_align=4)
                ids_ptr[0] = my_id
                wts_ptr[0] = div_rn_f32(my_raw, fmax_f32(denom, Float32(1e-20))) * my_scale


class _DualRouter:
    def __init__(self):
        self.small_16 = _DualRouterProjSmall(tile_m=16, tile_n_exp=4, stages=3, use_pdl=True)
        self.small_32 = _DualRouterProjSmall(tile_m=16, tile_n_exp=8, stages=3, use_pdl=True)
        self.small_80 = _DualRouterProjSmall(tile_m=16, tile_n_exp=16, stages=2, use_pdl=True)
        self.mid = _DualRouterProjMid(tile_m=64, tile_n_exp=16, warp_m=2, warp_n=4, stages=3, use_pdl=True)
        self.large = _DualRouterProjLarge(tile_m=64, tile_n_exp=32, warp_m=4, warp_n=4, stages=3, use_pdl=True)
        self.select = _DualRouterSelect(use_pdl=True)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w0: cute.Pointer,
        w1: cute.Pointer,
        bias: cute.Pointer,
        scale: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            if rows <= Int32(16):
                self.small_16(x, w0, w1, scratch, rows, stream)
            elif rows <= Int32(32):
                self.small_32(x, w0, w1, scratch, rows, stream)
            elif rows <= Int32(80):
                self.small_80(x, w0, w1, scratch, rows, stream)
            elif rows <= Int32(1024):
                self.mid(x, w0, w1, scratch, rows, stream)
            else:
                self.large(x, w0, w1, scratch, rows, stream)
            self.select(scratch, bias, scale, ids, weights, rows, stream)


def compile_ernie55_router_aot():
    return compile_program(
        _DualRouter(),
        name="ernie55_router",
        operands=(
            Operand("x", torch.bfloat16, "[rows,4096]"),
            Operand("w0", torch.float32, "[512,4096]"),
            Operand("w1", torch.float32, "[512,4096]"),
            Operand("bias", torch.float32, "[512]"),
            Operand("scale", torch.float32, "[512]"),
            Operand("ids", torch.int32, "[rows,10]", "out", align=4),
            Operand("weights", torch.float32, "[rows,10]", "out", align=4),
            Operand("scratch", torch.float32, "[2,rows,512]", "scratch"),
        ),
        scalars=(Scalar("rows"),),
        key=(),
        geometry=dict(experts=_EXPERTS, topk=_TOPK),
        scratch={"scratch": lambda rows: 4096 * rows},
        doc=__doc__,
    )
