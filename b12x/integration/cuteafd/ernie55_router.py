"""Fused 3-pass BF16-split dual-router for ERNIE 5.5 Flash (``[M, 4096] @ [512, 4096]^T``).

Only corrected scores (``sigmoid(logits0) + sigmoid(logits1) + bias``) compete for
top-10 expert IDs; ties within selection order break toward the lower expert ID.
Output weights sum the uncorrected sigmoids over the ten winners, normalize, and
scale by the gathered ``scale[id]``.

Architecture & Per-Row Bitwise Invariance
-----------------------------------------
Every FP32 weight matrix ``w0, w1 [512, 4096]`` is decomposed online into three
exact BF16 components ``w = w_p0 + w_p1 + w_p2`` (full 24-bit significand precision),
accumulated into FP32 via Tensor Core ``mma.m16n8k16.f32.bf16`` across eight fixed
512-element K chunks. Inside each 512-K chunk, pass 0 resets its MMA accumulator
every 64-K block (4 MMA instructions) and folds into ``a0`` via explicit IEEE-754
RNE ``add.rn.f32`` to prevent multi-step MMA truncation drift, while passes 1 and 2
accumulate across the chunk. At each chunk boundary, ``(a0, a1, a2)`` folds into a
double-float ``(hi_c, lo_c)`` pair via Knuth ``two_sum``, and all eight chunks fold
in ascending chunk order into ``(tot_hi, tot_lo)`` before final IEEE-754 rounding.

Every live-``rows`` regime executes the exact same 8-chunk K64-RNE double-float
reduction tree so row ``i`` is strictly bitwise identical across all batch widths
``M = 1..4096``:

* ``rows <= 16``:   ``_DualRouterProjSmall(tile_m=16, tile_n_exp=4, warps=8, stages=2)``
* ``rows <= 32``:   ``_DualRouterProjSmall(tile_m=16, tile_n_exp=8, warps=8, stages=2)``
* ``rows <= 64``:   ``_DualRouterProjSmall(tile_m=32, tile_n_exp=8, warps=4, stages=2)``
* ``rows <= 80``:   ``_DualRouterProjSmall(tile_m=16, tile_n_exp=16, warps=4, stages=2)``
* ``rows <= 128``:  ``_DualRouterProjWarpSpec(tile_m=32, tile_n_exp=16, warp=(2,2), min_blocks_per_mp=2)``
* ``rows <= 256``:  ``_DualRouterProjWarpSpec(tile_m=64, tile_n_exp=16, warp=(4,2))``
* ``rows <= 512``:  ``_DualRouterProjWarpSpec(tile_m=64, tile_n_exp=32, warp=(4,2))``
* ``rows > 512``:   ``_DualRouterProjWarpSpec(tile_m=128, tile_n_exp=32, warp=(4,2), regs=208/80)``
* Epilogue:         ``_DualRouterSelect`` (128-thread PDL-overlapped ``redux.sync`` top-10 selector)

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
    cp_async4_shared_global_pred,
    div_rn_f32,
    fmax_f32,
    ld_global_nc_v4_u32,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_v2_f32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from ._common import Operand, Scalar, compile_program
from ._qwen4_kernels import _sigmoid

_HIDDEN = 4096
_EXPERTS = 512
_TOPK = 10
_K_CHUNKS = 8
_TOTAL_BLKS = _HIDDEN // 64
_BLKS_PER_CHUNK = _TOTAL_BLKS // _K_CHUNKS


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
    """Explicit IEEE-754 RNE add preventing algebraic reassociation in TwoSum and K64 folds."""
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


class _DualRouterProjSmall:
    """Small-M fused dual projection (4 or 8 parallel K-warps over 8 fixed 512-K chunks)."""

    def __init__(
        self,
        *,
        tile_m: int = 16,
        tile_n_exp: int = 4,
        warps: int = 8,
        stages: int = 2,
        use_pdl: bool = True,
    ):
        self.tile_m = int(tile_m)
        self.tile_n_exp = int(tile_n_exp)
        self.bn = 2 * self.tile_n_exp
        assert self.bn % 8 == 0
        self.warps = int(warps)
        assert _K_CHUNKS % self.warps == 0
        self.chunks_per_warp = _K_CHUNKS // self.warps
        assert self.chunks_per_warp in (1, 2)
        self.blks_per_warp = self.chunks_per_warp * _BLKS_PER_CHUNK
        self.threads = self.warps * 32
        self.stages = int(stages)
        self.use_pdl = bool(use_pdl)
        self.m_tiles = self.tile_m // 16
        self.n_tiles = self.bn // 8
        self.frags = self.m_tiles * self.n_tiles * 4
        self.a_stage_bytes = self.tile_m * 128
        self.w_stage_bytes = self.bn * 256
        self.stage_bytes = self.a_stage_bytes + self.w_stage_bytes
        self.warp_ring_bytes = self.stages * self.stage_bytes
        self.ring_bytes = self.warps * self.warp_ring_bytes
        self.reduce_bytes = _K_CHUNKS * 2 * self.tile_m * self.bn * 4
        self.smem_bytes = max(self.ring_bytes, self.reduce_bytes)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.smem_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w0: cute.Pointer,
        w1: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        grid_n = _EXPERTS // self.tile_n_exp
        self.kernel(
            Int64(x.toint()),
            Int64(w0.toint()),
            Int64(w1.toint()),
            Int64(scratch.toint()),
            rows,
        ).launch(grid=(grid_n, grid_m, 1), block=(self.threads, 1, 1), use_pdl=self.use_pdl, stream=stream)

    @cute.jit
    def _load_warp_stage(
        self,
        stage_addr: Int32,
        x_tile: Int64,
        w0_tile: Int64,
        w1_tile: Int64,
        k_block: Int32,
        live_rows: Int32,
        lane: Int32,
    ):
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
                    src = (
                        w1_tile
                        + Int64(row - Int32(self.tile_n_exp)) * Int64(_HIDDEN * 4)
                        + (k_elem + Int64(chunk * 4)) * Int64(4)
                    )
                    cp_async4_shared_global(dst, src)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _mma_warp_k64(
        self,
        stage_addr: Int32,
        seg0: cute.Tensor,
        a0: cute.Tensor,
        a1: cute.Tensor,
        a2: cute.Tensor,
        mat: Int32,
        mrow: Int32,
        g: Int32,
        j: Int32,
    ):
        sw_base = stage_addr + Int32(self.a_stage_bytes)
        swz_a = mrow & Int32(7)
        xa = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
        for i in cutlass.range_constexpr(self.frags):
            seg0[i] = Float32(0.0)
        for step in cutlass.range_constexpr(4):
            apiece = ((Int32(2 * step) + (mat >> Int32(1))) ^ swz_a) * Int32(16)
            for mt in cutlass.range_constexpr(self.m_tiles):
                arow = Int32(mt * 16) + Int32(8) * (mat & Int32(1)) + mrow
                u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(stage_addr + arow * Int32(128) + apiece)
                xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3] = u0, u1, u2, u3
            for nt in cutlass.range_constexpr(self.n_tiles):
                nrow = Int32(nt * 8) + g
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
        for i in cutlass.range_constexpr(self.frags):
            a0[i] = _add_rn_f32(a0[i], seg0[i])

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
                (_K_CHUNKS, 2, self.tile_m, self.bn),
                stride=(2 * self.tile_m * self.bn, self.tile_m * self.bn, self.bn, 1),
            ),
        )

        row0 = m_tile * Int32(self.tile_m)
        live_rows = rows - row0
        if live_rows > Int32(self.tile_m):
            live_rows = Int32(self.tile_m)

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
                            st_shared_v4_u32(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

        exp0 = n_tile * Int32(self.tile_n_exp)
        x_tile = x_addr + Int64(row0) * Int64(_HIDDEN * 2)
        w0_tile = w0_addr + Int64(exp0) * Int64(_HIDDEN * 4)
        w1_tile = w1_addr + Int64(exp0) * Int64(_HIDDEN * 4)

        k_start = warp_k * Int32(self.blks_per_warp)
        for pre in cutlass.range_constexpr(self.stages - 1):
            if const_expr(pre < self.blks_per_warp):
                self._load_warp_stage(
                    ring_base + Int32(pre * self.stage_bytes),
                    x_tile,
                    w0_tile,
                    w1_tile,
                    k_start + Int32(pre),
                    live_rows,
                    lane,
                )

        h0 = cute.make_rmem_tensor((self.frags,), Float32)
        l0 = cute.make_rmem_tensor((self.frags,), Float32)
        a0 = cute.make_rmem_tensor((self.frags,), Float32)
        seg0 = cute.make_rmem_tensor((self.frags,), Float32)
        a1 = cute.make_rmem_tensor((self.frags,), Float32)
        a2 = cute.make_rmem_tensor((self.frags,), Float32)
        for i in cutlass.range_constexpr(self.frags):
            h0[i] = Float32(0.0)
            l0[i] = Float32(0.0)

        warp_bar = warp_k + Int32(1)
        for sub_c in cutlass.range_constexpr(self.chunks_per_warp):
            for i in cutlass.range_constexpr(self.frags):
                a0[i] = Float32(0.0)
                a1[i] = Float32(0.0)
                a2[i] = Float32(0.0)
            for lk in cutlass.range(_BLKS_PER_CHUNK, unroll=1):
                local_k = Int32(sub_c * _BLKS_PER_CHUNK) + lk
                next_k = local_k + Int32(self.stages - 1)
                if next_k < Int32(self.blks_per_warp):
                    nxt_stage = next_k % Int32(self.stages)
                    self._load_warp_stage(
                        ring_base + nxt_stage * Int32(self.stage_bytes),
                        x_tile,
                        w0_tile,
                        w1_tile,
                        k_start + next_k,
                        live_rows,
                        lane,
                    )
                    cute.arch.cp_async_wait_group(self.stages - 1)
                else:
                    cute.arch.cp_async_wait_group(0)
                # cp.async.wait_group only orders the calling lane; a per-warp barrier
                # covers cross-lane SMEM reads and tail zeroing without CTA stalling.
                cute.arch.barrier(barrier_id=warp_bar, number_of_threads=Int32(32))
                cur_stage = local_k % Int32(self.stages)
                self._mma_warp_k64(ring_base + cur_stage * Int32(self.stage_bytes), seg0, a0, a1, a2, mat, mrow, g, j)
                cute.arch.barrier(barrier_id=warp_bar, number_of_threads=Int32(32))

            if const_expr(sub_c == 0 and self.chunks_per_warp == 2):
                for i in cutlass.range_constexpr(self.frags):
                    h_c, e1 = _two_sum_f32(a0[i], a1[i])
                    h0[i] = h_c
                    l0[i] = _add_rn_f32(e1, a2[i])
            else:
                for i in cutlass.range_constexpr(self.frags):
                    h_c, e1 = _two_sum_f32(a0[i], a1[i])
                    a0[i] = h_c
                    a1[i] = _add_rn_f32(e1, a2[i])

        cute.arch.sync_threads()
        if const_expr(self.chunks_per_warp == 2):
            c0_idx = warp_k * Int32(2)
            c1_idx = c0_idx + Int32(1)
            for mt in cutlass.range_constexpr(self.m_tiles):
                mr0 = Int32(mt * 16) + g
                mr1 = mr0 + Int32(8)
                for nt in cutlass.range_constexpr(self.n_tiles):
                    f = 4 * (mt * self.n_tiles + nt)
                    c_lo = Int32(nt * 8) + j * Int32(2)
                    s_red[c0_idx, 0, mr0, c_lo], s_red[c0_idx, 0, mr0, c_lo + 1] = h0[f + 0], h0[f + 1]
                    s_red[c0_idx, 0, mr1, c_lo], s_red[c0_idx, 0, mr1, c_lo + 1] = h0[f + 2], h0[f + 3]
                    s_red[c0_idx, 1, mr0, c_lo], s_red[c0_idx, 1, mr0, c_lo + 1] = l0[f + 0], l0[f + 1]
                    s_red[c0_idx, 1, mr1, c_lo], s_red[c0_idx, 1, mr1, c_lo + 1] = l0[f + 2], l0[f + 3]
                    s_red[c1_idx, 0, mr0, c_lo], s_red[c1_idx, 0, mr0, c_lo + 1] = a0[f + 0], a0[f + 1]
                    s_red[c1_idx, 0, mr1, c_lo], s_red[c1_idx, 0, mr1, c_lo + 1] = a0[f + 2], a0[f + 3]
                    s_red[c1_idx, 1, mr0, c_lo], s_red[c1_idx, 1, mr0, c_lo + 1] = a1[f + 0], a1[f + 1]
                    s_red[c1_idx, 1, mr1, c_lo], s_red[c1_idx, 1, mr1, c_lo + 1] = a1[f + 2], a1[f + 3]
        else:
            for mt in cutlass.range_constexpr(self.m_tiles):
                mr0 = Int32(mt * 16) + g
                mr1 = mr0 + Int32(8)
                for nt in cutlass.range_constexpr(self.n_tiles):
                    f = 4 * (mt * self.n_tiles + nt)
                    c_lo = Int32(nt * 8) + j * Int32(2)
                    s_red[warp_k, 0, mr0, c_lo], s_red[warp_k, 0, mr0, c_lo + 1] = a0[f + 0], a0[f + 1]
                    s_red[warp_k, 0, mr1, c_lo], s_red[warp_k, 0, mr1, c_lo + 1] = a0[f + 2], a0[f + 3]
                    s_red[warp_k, 1, mr0, c_lo], s_red[warp_k, 1, mr0, c_lo + 1] = a1[f + 0], a1[f + 1]
                    s_red[warp_k, 1, mr1, c_lo], s_red[warp_k, 1, mr1, c_lo + 1] = a1[f + 2], a1[f + 3]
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
                    hi = Float32(0.0)
                    lo = Float32(0.0)
                    for w in cutlass.range_constexpr(_K_CHUNKS):
                        hi, e = _two_sum_f32(hi, s_red[w, 0, mr, mc])
                        lo = _add_rn_f32(_add_rn_f32(lo, e), s_red[w, 1, mr, mc])
                    val = _add_rn_f32(hi, lo)
                    is_w1 = mc // Int32(self.tile_n_exp)
                    exp_idx = exp0 + (mc % Int32(self.tile_n_exp))
                    dst = scratch_addr + Int64(row) * Int64(4096) + (Int64(is_w1) * Int64(_EXPERTS) + Int64(exp_idx)) * Int64(4)
                    st_global_f32(dst, val)


class _DualRouterProjWarpSpec:
    """Warp-specialized mbarrier 3-pass BF16 projection for mid/large batch sizes.

    Producer warps (4 warps) stream ``sA`` via ``cp.async.128`` and pipeline
    ``ld.global.nc.v4.u32 -> 3x bf16 split -> st.shared.v4.u32`` directly into
    swizzled ``sB`` (no intermediate FP32 weight SMEM). Consumer warps
    (4 or 8 warps) execute a pure ``ldmatrix.x4 + mma.m16n8k16`` stream with
    even/odd register ping-pong, K64 RNE pass-0 folding (``a0 += seg0``), and
    exact 8-chunk TwoSum reduction. At 128x64, three K32 stages leave room for the entire
    running high fragment in lane-private shared slots. Pairs of stages still
    fold pass zero once per K64. Only the completed row logits reach global scratch.
    """

    def __init__(
        self,
        *,
        tile_m: int = 128,
        tile_n_exp: int = 32,
        warp_m: int = 4,
        warp_n: int = 2,
        cons_regs: int = 208,
        prod_regs: int = 80,
        use_setmaxnreg: bool = False,
        min_blocks_per_mp: int = 1,
        shared_high: bool = False,
        use_pdl: bool = True,
    ):
        self.tile_m = int(tile_m)
        self.tile_n_exp = int(tile_n_exp)
        self.bn = 2 * self.tile_n_exp
        self.warp_m = int(warp_m)
        self.warp_n = int(warp_n)
        self.cons_warps = self.warp_m * self.warp_n
        self.cons_threads = self.cons_warps * 32
        self.prod_warps = 4
        self.prod_threads = self.prod_warps * 32
        self.threads = self.cons_threads + self.prod_threads
        self.cons_regs = int(cons_regs)
        self.prod_regs = int(prod_regs)
        self.use_setmaxnreg = bool(use_setmaxnreg)
        self.min_blocks_per_mp = int(min_blocks_per_mp)
        self.shared_high = bool(shared_high)
        if self.use_setmaxnreg:
            # Leave >= 1024 regs/SM slack to avoid SM120/SM121 exact-fill TRY_ALLOC stalls.
            assert (self.cons_threads * self.cons_regs + self.prod_threads * self.prod_regs) * self.min_blocks_per_mp < 65536
        self.stage_k = 32 if self.shared_high else 64
        self.stages = 3 if self.shared_high else 2
        self.k_steps = self.stage_k // 16
        self.vectors_per_row = self.stage_k // 8
        self.vector_shift = self.vectors_per_row.bit_length() - 1
        self.use_pdl = bool(use_pdl)

        self.warp_rows = self.tile_m // self.warp_m
        self.warp_cols = self.bn // self.warp_n
        assert self.warp_rows % 16 == 0 and self.warp_cols % 16 == 0
        self.m_tiles = self.warp_rows // 16
        self.n_tiles = self.warp_cols // 8
        self.n_pairs = self.n_tiles // 2
        self.frags = self.m_tiles * self.n_tiles * 4

        self.sa_stage_bytes = self.tile_m * self.stage_k * 2
        self.sb_pass_bytes = self.bn * self.stage_k * 2
        self.sb_stage_bytes = 3 * self.sb_pass_bytes
        self.sa_total_bytes = self.stages * self.sa_stage_bytes
        self.sb_total_bytes = self.stages * self.sb_stage_bytes
        self.w_chunks_8 = self.bn * self.vectors_per_row

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "mbar": cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.stages * 2], 64],
            "sA": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.sa_total_bytes], 128],
            "sB": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.sb_total_bytes], 128],
        }
        if self.shared_high:
            Storage.__annotations__["high"] = cute.struct.Align[
                cute.struct.MemRange[Float32, self.cons_threads * (self.frags)], 128
            ]
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w0: cute.Pointer,
        w1: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        grid_n = _EXPERTS // self.tile_n_exp
        self.kernel(
            Int64(x.toint()),
            Int64(w0.toint()),
            Int64(w1.toint()),
            Int64(scratch.toint()),
            rows,
        ).launch(
            grid=(grid_n, grid_m, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=self.min_blocks_per_mp,
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.jit
    def _prod_load_w(self, w0_tile: Int64, w1_tile: Int64, k_elem: Int64, q: int, ptid: Int32):
        ch = Int32(q * self.prod_threads) + ptid
        u0, u1, u2, u3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        u4, u5, u6, u7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if ch < Int32(self.w_chunks_8):
            n = ch >> Int32(self.vector_shift)
            c = ch & Int32(self.vectors_per_row - 1)
            base = Int64(0)
            if n < Int32(self.tile_n_exp):
                base = w0_tile + Int64(n) * Int64(_HIDDEN * 4) + (k_elem + Int64(c * 8)) * Int64(4)
            else:
                base = (
                    w1_tile
                    + Int64(n - Int32(self.tile_n_exp)) * Int64(_HIDDEN * 4)
                    + (k_elem + Int64(c * 8)) * Int64(4)
                )
            u0, u1, u2, u3 = ld_global_nc_v4_u32(base)
            u4, u5, u6, u7 = ld_global_nc_v4_u32(base + Int64(16))
        return u0, u1, u2, u3, u4, u5, u6, u7

    @cute.jit
    def _prod_split_store_w(
        self,
        sb_st: Int32,
        q: int,
        ptid: Int32,
        u0: Uint32,
        u1: Uint32,
        u2: Uint32,
        u3: Uint32,
        u4: Uint32,
        u5: Uint32,
        u6: Uint32,
        u7: Uint32,
    ):
        ch = Int32(q * self.prod_threads) + ptid
        if ch < Int32(self.w_chunks_8):
            n = ch >> Int32(self.vector_shift)
            c = ch & Int32(self.vectors_per_row - 1)
            swz_c = c ^ (n & Int32(self.vectors_per_row - 1))
            (p0a, p0b), (p1a, p1b), (p2a, p2b) = _split_f32x4_to_3x_bf16x4(u0, u1, u2, u3)
            (p0c, p0d), (p1c, p1d), (p2c, p2d) = _split_f32x4_to_3x_bf16x4(u4, u5, u6, u7)
            b_off = n * Int32(self.stage_k * 2) + swz_c * Int32(16)
            st_shared_v4_u32(sb_st + b_off, p0a, p0b, p0c, p0d)
            st_shared_v4_u32(sb_st + Int32(self.sb_pass_bytes) + b_off, p1a, p1b, p1c, p1d)
            st_shared_v4_u32(sb_st + Int32(2 * self.sb_pass_bytes) + b_off, p2a, p2b, p2c, p2d)

    @cute.jit
    def _ld_a_mt(self, sa_cur: Int32, step: int, mt: int, xa: cute.Tensor, wm: Int32, mat: Int32, mrow: Int32):
        c_a = Int32(2 * step) + (mat >> Int32(1))
        arow = wm * Int32(self.warp_rows) + Int32(mt * 16) + Int32(8) * (mat & Int32(1)) + mrow
        swz_c = c_a ^ (arow & Int32(self.vectors_per_row - 1))
        u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(sa_cur + arow * Int32(self.stage_k * 2) + swz_c * Int32(16))
        xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3] = u0, u1, u2, u3

    @cute.jit
    def _ld_b_pass(self, sb_cur: Int32, step: int, p_idx: int, xb: cute.Tensor, wn: Int32, mat: Int32, mrow: Int32):
        # Swapping mat's bit roles produces (n0_k0, n0_k1, n1_k0, n1_k1) directly in register pairs.
        c_b = Int32(2 * step) + (mat & Int32(1))
        pass_base = sb_cur + Int32(p_idx * self.sb_pass_bytes)
        for np in cutlass.range_constexpr(self.n_pairs):
            brow = wn * Int32(self.warp_cols) + Int32(np * 16) + Int32(8) * (mat >> Int32(1)) + mrow
            swz_c = c_b ^ (brow & Int32(self.vectors_per_row - 1))
            u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(pass_base + brow * Int32(self.stage_k * 2) + swz_c * Int32(16))
            xb[4 * np + 0], xb[4 * np + 1], xb[4 * np + 2], xb[4 * np + 3] = u0, u1, u2, u3

    @cute.jit
    def _mma_pass(self, acc: cute.Tensor, xa: cute.Tensor, xb: cute.Tensor):
        for np in cutlass.range_constexpr(self.n_pairs):
            b00, b01 = xb[4 * np + 0], xb[4 * np + 1]
            b10, b11 = xb[4 * np + 2], xb[4 * np + 3]
            for mt in cutlass.range_constexpr(self.m_tiles):
                x0, x1, x2, x3 = xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3]
                f0 = 4 * (mt * self.n_tiles + 2 * np)
                f1 = f0 + 4
                acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3] = bf16_mma_m16n8k16_f32(
                    acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3], x0, x1, x2, x3, b00, b01
                )
                acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3] = bf16_mma_m16n8k16_f32(
                    acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3], x0, x1, x2, x3, b10, b11
                )

    @cute.jit
    def _mma_a2_and_ld_a(
        self,
        a2: cute.Tensor,
        xa: cute.Tensor,
        xb: cute.Tensor,
        sa_cur: Int32,
        step: int,
        wm: Int32,
        mat: Int32,
        mrow: Int32,
    ):
        for mt in cutlass.range_constexpr(self.m_tiles):
            x0, x1, x2, x3 = xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3]
            for np in cutlass.range_constexpr(self.n_pairs):
                f0 = 4 * (mt * self.n_tiles + 2 * np)
                f1 = f0 + 4
                a2[f0], a2[f0 + 1], a2[f0 + 2], a2[f0 + 3] = bf16_mma_m16n8k16_f32(
                    a2[f0], a2[f0 + 1], a2[f0 + 2], a2[f0 + 3], x0, x1, x2, x3, xb[4 * np + 0], xb[4 * np + 1]
                )
                a2[f1], a2[f1 + 1], a2[f1 + 2], a2[f1 + 3] = bf16_mma_m16n8k16_f32(
                    a2[f1], a2[f1 + 1], a2[f1 + 2], a2[f1 + 3], x0, x1, x2, x3, xb[4 * np + 2], xb[4 * np + 3]
                )
            if const_expr(step + 1 < self.k_steps):
                self._ld_a_mt(sa_cur, step + 1, mt, xa, wm, mat, mrow)

    @cute.kernel
    def kernel(self, x_addr: Int64, w0_addr: Int64, w1_addr: Int64, scratch_addr: Int64, rows: Int32):
        n_tile = Int32(cute.arch.block_idx()[0])
        m_tile = Int32(cute.arch.block_idx()[1])
        tidx = Int32(cute.arch.thread_idx()[0])

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        mbar_ptr = storage.mbar.data_ptr()
        sa_base = shared_ptr_to_u32(storage.sA.data_ptr())
        sb_base = shared_ptr_to_u32(storage.sB.data_ptr())

        row0 = m_tile * Int32(self.tile_m)
        live_rows = rows - row0
        if live_rows > Int32(self.tile_m):
            live_rows = Int32(self.tile_m)

        if tidx == Int32(0):
            for s in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_ptr + s, Int32(self.prod_threads))
                cute.arch.mbarrier_init(mbar_ptr + (self.stages + s), Int32(self.cons_threads))
            cute.arch.mbarrier_init_fence()

        if live_rows < Int32(self.tile_m):
            a_chunks = self.tile_m * self.vectors_per_row
            for q in cutlass.range_constexpr(_ceil_div(a_chunks, self.threads)):
                idx = tidx + Int32(q * self.threads)
                if idx < Int32(a_chunks):
                    row = idx >> Int32(self.vector_shift)
                    if row >= live_rows:
                        chunk = idx & Int32(self.vectors_per_row - 1)
                        swz_c = chunk ^ (row & Int32(self.vectors_per_row - 1))
                        off = row * Int32(self.stage_k * 2) + swz_c * Int32(16)
                        for s in cutlass.range_constexpr(self.stages):
                            st_shared_v4_u32(
                                sa_base + Int32(s * self.sa_stage_bytes) + off,
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )

        cute.arch.sync_threads()

        exp0 = n_tile * Int32(self.tile_n_exp)
        x_tile = x_addr + Int64(row0) * Int64(_HIDDEN * 2)
        w0_tile = w0_addr + Int64(exp0) * Int64(_HIDDEN * 4)
        w1_tile = w1_addr + Int64(exp0) * Int64(_HIDDEN * 4)

        if tidx >= Int32(self.cons_threads):
            if const_expr(self.use_setmaxnreg):
                cute.arch.warpgroup_reg_dealloc(self.prod_regs)
            ptid = tidx - Int32(self.cons_threads)
            a_chunks = self.tile_m * self.vectors_per_row
            w_iters = _ceil_div(self.w_chunks_8, self.prod_threads)

            for blk in cutlass.range(_HIDDEN // self.stage_k, unroll=1):
                st = blk % Int32(self.stages)
                if blk >= Int32(self.stages):
                    empty_parity = ((blk // Int32(self.stages)) & Int32(1)) ^ Int32(1)
                    cute.arch.mbarrier_wait(mbar_ptr + Int32(self.stages) + st, empty_parity)

                sa_st = sa_base + st * Int32(self.sa_stage_bytes)
                sb_st = sb_base + st * Int32(self.sb_stage_bytes)
                k_elem = Int64(blk) * Int64(self.stage_k)

                for q in cutlass.range_constexpr(_ceil_div(a_chunks, self.prod_threads)):
                    idx = ptid + Int32(q * self.prod_threads)
                    if idx < Int32(a_chunks):
                        row = idx >> Int32(self.vector_shift)
                        chunk = idx & Int32(self.vectors_per_row - 1)
                        swz_c = chunk ^ (row & Int32(self.vectors_per_row - 1))
                        dst = sa_st + row * Int32(self.stage_k * 2) + swz_c * Int32(16)
                        src = x_tile + Int64(row) * Int64(_HIDDEN * 2) + (k_elem + Int64(chunk * 8)) * Int64(2)
                        pred = Int32(1) if row < live_rows else Int32(0)
                        cp_async4_shared_global_pred(dst, src, pred)
                cute.arch.cp_async_commit_group()

                if const_expr(w_iters >= 2):
                    u0, u1, u2, u3, u4, u5, u6, u7 = self._prod_load_w(w0_tile, w1_tile, k_elem, 0, ptid)
                    for q in cutlass.range_constexpr(w_iters):
                        v0, v1, v2, v3, v4, v5, v6, v7 = (
                            Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                            Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                        )
                        if const_expr(q + 1 < w_iters):
                            v0, v1, v2, v3, v4, v5, v6, v7 = self._prod_load_w(w0_tile, w1_tile, k_elem, q + 1, ptid)
                        self._prod_split_store_w(sb_st, q, ptid, u0, u1, u2, u3, u4, u5, u6, u7)
                        if const_expr(q + 1 < w_iters):
                            u0, u1, u2, u3, u4, u5, u6, u7 = v0, v1, v2, v3, v4, v5, v6, v7
                else:
                    for q in cutlass.range_constexpr(w_iters):
                        u0, u1, u2, u3, u4, u5, u6, u7 = self._prod_load_w(w0_tile, w1_tile, k_elem, q, ptid)
                        self._prod_split_store_w(sb_st, q, ptid, u0, u1, u2, u3, u4, u5, u6, u7)

                cute.arch.cp_async_wait_group(0)
                cute.arch.mbarrier_arrive(mbar_ptr + st)
        else:
            if const_expr(self.use_setmaxnreg):
                cute.arch.warpgroup_reg_alloc(self.cons_regs)
            warp_id = tidx >> Int32(5)
            lane = tidx & Int32(31)
            wm = warp_id // Int32(self.warp_n)
            wn = warp_id % Int32(self.warp_n)
            mat = lane >> Int32(3)
            mrow = lane & Int32(7)
            g = lane >> Int32(2)
            j = lane & Int32(3)

            tot_hi = cute.make_rmem_tensor((1 if self.shared_high else self.frags,), Float32)
            if const_expr(self.shared_high):
                high = storage.high.get_tensor(
                    cute.make_layout((self.frags, self.cons_threads), stride=(self.cons_threads, 1))
                )
            tot_lo = cute.make_rmem_tensor((self.frags,), Float32)
            a0 = cute.make_rmem_tensor((self.frags,), Float32)
            seg0 = cute.make_rmem_tensor((self.frags,), Float32)
            a1 = cute.make_rmem_tensor((self.frags,), Float32)
            a2 = cute.make_rmem_tensor((self.frags,), Float32)
            for i in cutlass.range_constexpr(self.frags):
                if const_expr(not self.shared_high):
                    tot_hi[i] = Float32(0.0)
                else:
                    high[i, tidx] = Float32(0.0)
                tot_lo[i] = Float32(0.0)

            xa = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
            xb0 = cute.make_rmem_tensor((4 * self.n_pairs,), Uint32)
            xb1 = cute.make_rmem_tensor((4 * self.n_pairs,), Uint32)

            for chunk_s in cutlass.range(_K_CHUNKS, unroll=1):
                for i in cutlass.range_constexpr(self.frags):
                    a0[i] = Float32(0.0)
                    a1[i] = Float32(0.0)
                    a2[i] = Float32(0.0)

                for local_k in cutlass.range(_BLKS_PER_CHUNK, unroll=1):
                    for i in cutlass.range_constexpr(self.frags):
                        seg0[i] = Float32(0.0)
                    for stage_in_k64 in cutlass.range_constexpr(64 // self.stage_k):
                        blk = (chunk_s * Int32(_BLKS_PER_CHUNK) + local_k) * Int32(64 // self.stage_k) + Int32(stage_in_k64)
                        st = blk % Int32(self.stages)
                        full_parity = (blk // Int32(self.stages)) & Int32(1)
                        cute.arch.mbarrier_wait(mbar_ptr + st, full_parity)

                        sa_cur = sa_base + st * Int32(self.sa_stage_bytes)
                        sb_cur = sb_base + st * Int32(self.sb_stage_bytes)

                        for mt in cutlass.range_constexpr(self.m_tiles):
                            self._ld_a_mt(sa_cur, 0, mt, xa, wm, mat, mrow)
                        self._ld_b_pass(sb_cur, 0, 0, xb0, wn, mat, mrow)

                        for step in cutlass.range_constexpr(self.k_steps):
                            if const_expr((step & 1) == 0):
                                self._ld_b_pass(sb_cur, step, 1, xb1, wn, mat, mrow)
                                self._mma_pass(seg0, xa, xb0)

                                self._ld_b_pass(sb_cur, step, 2, xb0, wn, mat, mrow)
                                self._mma_pass(a1, xa, xb1)

                                self._ld_b_pass(sb_cur, step + 1, 0, xb1, wn, mat, mrow)
                                self._mma_a2_and_ld_a(a2, xa, xb0, sa_cur, step, wm, mat, mrow)
                            else:
                                self._ld_b_pass(sb_cur, step, 1, xb0, wn, mat, mrow)
                                self._mma_pass(seg0, xa, xb1)

                                self._ld_b_pass(sb_cur, step, 2, xb1, wn, mat, mrow)
                                self._mma_pass(a1, xa, xb0)

                                if const_expr(step + 1 < self.k_steps):
                                    self._ld_b_pass(sb_cur, step + 1, 0, xb0, wn, mat, mrow)
                                self._mma_a2_and_ld_a(a2, xa, xb1, sa_cur, step, wm, mat, mrow)

                        # The last a2 MMA has consumed every shared fragment in this stage.
                        cute.arch.mbarrier_arrive(mbar_ptr + Int32(self.stages) + st)
                    for i in cutlass.range_constexpr(self.frags):
                        a0[i] = _add_rn_f32(a0[i], seg0[i])

                for i in cutlass.range_constexpr(self.frags):
                    h_c, e1 = _two_sum_f32(a0[i], a1[i])
                    l_c = _add_rn_f32(e1, a2[i])
                    if const_expr(not self.shared_high):
                        hi_n, e2 = _two_sum_f32(tot_hi[i], h_c)
                        tot_hi[i] = hi_n
                    else:
                        hi_n, e2 = _two_sum_f32(high[i, tidx], h_c)
                        high[i, tidx] = hi_n
                    tot_lo[i] = _add_rn_f32(_add_rn_f32(tot_lo[i], e2), l_c)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            for mt in cutlass.range_constexpr(self.m_tiles):
                r0 = row0 + wm * Int32(self.warp_rows) + Int32(mt * 16) + g
                r1 = r0 + Int32(8)
                for nt in cutlass.range_constexpr(self.n_tiles):
                    f = 4 * (mt * self.n_tiles + nt)
                    for k in cutlass.range_constexpr(4):
                        if const_expr(not self.shared_high):
                            seg0[f + k] = _add_rn_f32(tot_hi[f + k], tot_lo[f + k])
                        else:
                            seg0[f + k] = _add_rn_f32(high[f + k, tidx], tot_lo[f + k])
                    col_local = wn * Int32(self.warp_cols) + Int32(nt * 8) + j * Int32(2)
                    is_w1 = col_local // Int32(self.tile_n_exp)
                    exp_idx = exp0 + (col_local % Int32(self.tile_n_exp))
                    off_c = (Int64(is_w1) * Int64(_EXPERTS) + Int64(exp_idx)) * Int64(4)
                    if r0 < rows:
                        st_global_v2_f32(scratch_addr + Int64(r0) * Int64(4096) + off_c, seg0[f], seg0[f + 1])
                    if r1 < rows:
                        st_global_v2_f32(scratch_addr + Int64(r1) * Int64(4096) + off_c, seg0[f + 2], seg0[f + 3])


@dsl_user_op
def _ordered_score(value: Float32, *, loc=None, ip=None):
    """Monotone signed integer key for a finite corrected score, with equal signed zeros."""
    return Int32(llvm.inline_asm(
        T.i32(), [Float32(value).ir_value(loc=loc, ip=ip)],
        """{
            .reg .f32 canonical;
            .reg .b32 bits, sign;
            add.rn.f32 canonical, $1, 0f00000000;
            mov.b32 bits, canonical;
            shr.s32 sign, bits, 31;
            shr.u32 sign, sign, 1;
            xor.b32 $0, sign, bits;
        }""",
        "=r,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    ))


class _DualRouterSelect:
    """Vectorized 128-thread PDL-overlapped top-10 selector over ``[rows, 2, 512]`` logits."""

    def __init__(self, *, use_pdl: bool = True):
        self.use_pdl = bool(use_pdl)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "c_score": cute.struct.Align[cute.struct.MemRange[Int32, 40], 16],
            "c_low": cute.struct.Align[cute.struct.MemRange[Int32, 40], 16],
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
        c_low = storage.c_low.get_tensor(cute.make_layout((40,)))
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
        sc = cute.make_rmem_tensor((4,), Int32)
        low = cute.make_rmem_tensor((4,), Int32)
        scl = cute.make_rmem_tensor((4,), Float32)

        raw[0] = _sigmoid(l0_0) + _sigmoid(l1_0)
        raw[1] = _sigmoid(l0_1) + _sigmoid(l1_1)
        raw[2] = _sigmoid(l0_2) + _sigmoid(l1_2)
        raw[3] = _sigmoid(l0_3) + _sigmoid(l1_3)
        # The high FP32 sum alone may erase an adjacent learned correction bias.
        # TwoSum preserves its residual for the comparisons while raw stays FP32.
        corrections = (b0, b1, b2, b3)
        for i in cutlass.range_constexpr(4):
            high, error = _two_sum_f32(raw[i], corrections[i])
            sc[i], low[i] = _ordered_score(high), _ordered_score(error)
        scl[0], scl[1], scl[2], scl[3] = s0, s1, s2, s3

        e_base = tidx * Int32(4)
        for k in cutlass.range_constexpr(_TOPK):
            best, best_low = sc[0], low[0]
            idx = e_base
            for i in cutlass.range_constexpr(1, 4):
                cand = e_base + Int32(i)
                if (sc[i] > best) | ((sc[i] == best) & (low[i] > best_low)):
                    best, best_low, idx = sc[i], low[i], cand
            top = cute.arch.warp_redux_sync(best, "max")
            if best != top:
                best_low = Int32(-2147483648)
            top_low = cute.arch.warp_redux_sync(best_low, "max")
            if (best != top) | (best_low != top_low):
                idx = Int32(_EXPERTS)
            idx = cute.arch.warp_redux_sync(idx, "min")
            for i in cutlass.range_constexpr(4):
                if e_base + Int32(i) == idx:
                    sc[i] = Int32(-2147483648)
                    slot = warp * Int32(_TOPK) + Int32(k)
                    c_low[slot] = best_low
                    c_score[slot], c_id[slot], c_raw[slot], c_scale[slot] = best, idx, raw[i], scl[i]

        cute.arch.sync_threads()

        if warp == Int32(0):
            # Each of the four sorted warp lists contributes only its current head.
            pos = lane * Int32(_TOPK)
            denom = Float32(0.0)
            my_id = Int32(0)
            my_raw = Float32(0.0)
            my_scale = Float32(0.0)
            for k in cutlass.range_constexpr(_TOPK):
                head, tail, idx = Int32(-2147483648), Int32(-2147483648), Int32(_EXPERTS)
                if lane < Int32(4):
                    head, tail, idx = c_score[pos], c_low[pos], c_id[pos]
                best = cute.arch.warp_redux_sync(head, "max")
                if head != best:
                    tail = Int32(-2147483648)
                best_tail = cute.arch.warp_redux_sync(tail, "max")
                if (head != best) | (tail != best_tail):
                    idx = Int32(_EXPERTS)
                idx = cute.arch.warp_redux_sync(idx, "min")
                owner = idx >> Int32(7)
                win_pos = Int32(cute.arch.shuffle_sync(pos, offset=owner))
                if lane == owner:
                    pos = pos + Int32(1)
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
        self.small_16 = _DualRouterProjSmall(tile_m=16, tile_n_exp=4, warps=8, stages=2, use_pdl=True)
        self.small_32 = _DualRouterProjSmall(tile_m=16, tile_n_exp=8, warps=8, stages=2, use_pdl=True)
        self.small_64 = _DualRouterProjSmall(tile_m=32, tile_n_exp=8, warps=4, stages=2, use_pdl=True)
        self.small_80 = _DualRouterProjSmall(tile_m=16, tile_n_exp=16, warps=4, stages=2, use_pdl=True)
        self.ws_128 = _DualRouterProjWarpSpec(
            tile_m=32,
            tile_n_exp=16,
            warp_m=2,
            warp_n=2,
            use_setmaxnreg=False,
            min_blocks_per_mp=2,
            shared_high=False,
            use_pdl=True,
        )
        self.ws_256 = _DualRouterProjWarpSpec(
            tile_m=64,
            tile_n_exp=16,
            warp_m=4,
            warp_n=2,
            use_setmaxnreg=False,
            min_blocks_per_mp=1,
            shared_high=False,
            use_pdl=True,
        )
        self.ws_512 = _DualRouterProjWarpSpec(
            tile_m=64,
            tile_n_exp=32,
            warp_m=4,
            warp_n=2,
            use_setmaxnreg=False,
            min_blocks_per_mp=1,
            shared_high=False,
            use_pdl=True,
        )
        self.ws_large = _DualRouterProjWarpSpec(
            tile_m=128,
            tile_n_exp=32,
            warp_m=4,
            warp_n=2,
            cons_regs=208,
            prod_regs=80,
            use_setmaxnreg=True,
            min_blocks_per_mp=1,
            shared_high=True,
            use_pdl=True,
        )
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
            elif rows <= Int32(64):
                self.small_64(x, w0, w1, scratch, rows, stream)
            elif rows <= Int32(80):
                self.small_80(x, w0, w1, scratch, rows, stream)
            elif rows <= Int32(128):
                self.ws_128(x, w0, w1, scratch, rows, stream)
            elif rows <= Int32(256):
                self.ws_256(x, w0, w1, scratch, rows, stream)
            elif rows <= Int32(512):
                self.ws_512(x, w0, w1, scratch, rows, stream)
            else:
                self.ws_large(x, w0, w1, scratch, rows, stream)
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
