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
def _ld_global_v2_f32(base_ptr: Int64, *, loc=None, ip=None):
    """Coherent v2 FP32 load for thread-private L2 scratch stash reads across chunks."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _anchor_i64_to_loop(val: Int64, dep: Int32, *, loc=None, ip=None) -> Int64:
    """Keep 64-bit epilogue scratch address computation inside the chunk loop to avoid LICM register pressure."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(val).ir_value(loc=loc, ip=ip), Int32(dep).ir_value(loc=loc, ip=ip)],
            "mov.b64 $0, $1;",
            "=l,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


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


@dsl_user_op
def _f32_to_ordered_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    """Monotonic order-preserving IEEE-754 float32 -> uint32 (canonicalizes -0.0 to +0.0)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 z; .reg .u32 u, m; .reg .s32 s; "
            "add.rn.f32 z, $1, 0f00000000; "
            "mov.b32 u, z; "
            "mov.b32 s, u; "
            "shr.s32 s, s, 31; "
            "mov.b32 m, s; "
            "or.b32 m, m, 0x80000000; "
            "xor.b32 $0, u, m; }",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_u32(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "max.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _redux_max_u32(val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _redux_min_u32(val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "redux.sync.min.u32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _redux_or_u32(val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "redux.sync.or.b32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lowest_matching_lane(val: Uint32, target: Uint32, *, loc=None, ip=None) -> Int32:
    """Lowest lane index in full warp where ``val == target``."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip), Uint32(target).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; .reg .b32 m, r; "
            "setp.eq.u32 p, $1, $2; "
            "vote.sync.ballot.b32 m, p, 0xffffffff; "
            "brev.b32 r, m; "
            "clz.b32 $0, r; }",
            "=r,r,r",
            has_side_effects=True,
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
    """Warp-specialized 2-stage mbarrier 3-pass BF16 projection for mid/large batch sizes.

    Producer warps (4 warps) stream ``sA`` via ``cp.async.128`` and pipeline
    ``ld.global.nc.v4.u32 -> 3x bf16 split -> st.shared.v4.u32`` directly into
    2-stage swizzled ``sB`` (no intermediate FP32 weight SMEM). Consumer warps
    (4 or 8 warps) execute a pure ``ldmatrix.x4 + mma.m16n8k16`` stream with
    even/odd register ping-pong, K64 RNE pass-0 folding (``a0 += seg0``), and
    exact 8-chunk TwoSum reduction. For ``128x64`` tiles (``stash_tot_hi=True``),
    running ``tot_hi`` is stashed in L2-resident output scratch between chunks
    via a parallel burst load/store through the dead ``seg0`` registers, keeping
    full 80-reg pipelined producers and <= 208-reg consumers with zero spills on
    both SM120 and SM121.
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
        stash_tot_hi: bool = False,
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
        self.stash_tot_hi = bool(stash_tot_hi)
        if self.use_setmaxnreg:
            # Leave >= 1024 regs/SM slack to avoid SM120/SM121 exact-fill TRY_ALLOC stalls.
            assert (self.cons_threads * self.cons_regs + self.prod_threads * self.prod_regs) * self.min_blocks_per_mp < 65536
        self.stages = 2
        self.use_pdl = bool(use_pdl)

        self.warp_rows = self.tile_m // self.warp_m
        self.warp_cols = self.bn // self.warp_n
        assert self.warp_rows % 16 == 0 and self.warp_cols % 16 == 0
        self.m_tiles = self.warp_rows // 16
        self.n_tiles = self.warp_cols // 8
        self.n_pairs = self.n_tiles // 2
        self.frags = self.m_tiles * self.n_tiles * 4

        self.sa_stage_bytes = self.tile_m * 128
        self.sb_pass_bytes = self.bn * 128
        self.sb_stage_bytes = 3 * self.sb_pass_bytes
        self.sa_total_bytes = self.stages * self.sa_stage_bytes
        self.sb_total_bytes = self.stages * self.sb_stage_bytes
        self.w_chunks_8 = self.bn * 8

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "mbar": cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.stages * 2], 64],
            "sA": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.sa_total_bytes], 128],
            "sB": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.sb_total_bytes], 128],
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
            n = ch >> Int32(3)
            c = ch & Int32(7)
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
            n = ch >> Int32(3)
            c = ch & Int32(7)
            swz_c = c ^ (n & Int32(7))
            (p0a, p0b), (p1a, p1b), (p2a, p2b) = _split_f32x4_to_3x_bf16x4(u0, u1, u2, u3)
            (p0c, p0d), (p1c, p1d), (p2c, p2d) = _split_f32x4_to_3x_bf16x4(u4, u5, u6, u7)
            b_off = n * Int32(128) + swz_c * Int32(16)
            st_shared_v4_u32(sb_st + b_off, p0a, p0b, p0c, p0d)
            st_shared_v4_u32(sb_st + Int32(self.sb_pass_bytes) + b_off, p1a, p1b, p1c, p1d)
            st_shared_v4_u32(sb_st + Int32(2 * self.sb_pass_bytes) + b_off, p2a, p2b, p2c, p2d)

    @cute.jit
    def _ld_a_mt(self, sa_cur: Int32, step: int, mt: int, xa: cute.Tensor, wm: Int32, mat: Int32, mrow: Int32):
        c_a = Int32(2 * step) + (mat >> Int32(1))
        arow = wm * Int32(self.warp_rows) + Int32(mt * 16) + Int32(8) * (mat & Int32(1)) + mrow
        swz_c = c_a ^ (arow & Int32(7))
        u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(sa_cur + arow * Int32(128) + swz_c * Int32(16))
        xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3] = u0, u1, u2, u3

    @cute.jit
    def _ld_b_pass(self, sb_cur: Int32, step: int, p_idx: int, xb: cute.Tensor, wn: Int32, mat: Int32, mrow: Int32):
        # Swapping mat's bit roles produces (n0_k0, n0_k1, n1_k0, n1_k1) directly in register pairs.
        c_b = Int32(2 * step) + (mat & Int32(1))
        pass_base = sb_cur + Int32(p_idx * self.sb_pass_bytes)
        for np in cutlass.range_constexpr(self.n_pairs):
            brow = wn * Int32(self.warp_cols) + Int32(np * 16) + Int32(8) * (mat >> Int32(1)) + mrow
            swz_c = c_b ^ (brow & Int32(7))
            u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(pass_base + brow * Int32(128) + swz_c * Int32(16))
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
            if const_expr(step < 3):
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
            a_chunks = self.tile_m * 8
            for q in cutlass.range_constexpr(_ceil_div(a_chunks, self.threads)):
                idx = tidx + Int32(q * self.threads)
                if idx < Int32(a_chunks):
                    row = idx >> Int32(3)
                    if row >= live_rows:
                        chunk = idx & Int32(7)
                        swz_c = chunk ^ (row & Int32(7))
                        off = row * Int32(128) + swz_c * Int32(16)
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
            a_chunks = self.tile_m * 8
            w_iters = _ceil_div(self.w_chunks_8, self.prod_threads)

            for blk in cutlass.range(_TOTAL_BLKS, unroll=1):
                st = blk & Int32(1)
                if blk >= Int32(2):
                    empty_parity = ((blk >> Int32(1)) & Int32(1)) ^ Int32(1)
                    cute.arch.mbarrier_wait(mbar_ptr + Int32(2) + st, empty_parity)

                sa_st = sa_base + st * Int32(self.sa_stage_bytes)
                sb_st = sb_base + st * Int32(self.sb_stage_bytes)
                k_elem = Int64(blk) * Int64(64)

                for q in cutlass.range_constexpr(_ceil_div(a_chunks, self.prod_threads)):
                    idx = ptid + Int32(q * self.prod_threads)
                    if idx < Int32(a_chunks):
                        row = idx >> Int32(3)
                        chunk = idx & Int32(7)
                        swz_c = chunk ^ (row & Int32(7))
                        dst = sa_st + row * Int32(128) + swz_c * Int32(16)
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

            tot_hi = cute.make_rmem_tensor((1 if self.stash_tot_hi else self.frags,), Float32)
            tot_lo = cute.make_rmem_tensor((self.frags,), Float32)
            a0 = cute.make_rmem_tensor((self.frags,), Float32)
            seg0 = cute.make_rmem_tensor((self.frags,), Float32)
            a1 = cute.make_rmem_tensor((self.frags,), Float32)
            a2 = cute.make_rmem_tensor((self.frags,), Float32)
            for i in cutlass.range_constexpr(self.frags):
                if const_expr(not self.stash_tot_hi):
                    tot_hi[i] = Float32(0.0)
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
                    blk = chunk_s * Int32(_BLKS_PER_CHUNK) + local_k
                    st = blk & Int32(1)
                    full_parity = (blk >> Int32(1)) & Int32(1)
                    cute.arch.mbarrier_wait(mbar_ptr + st, full_parity)

                    sa_cur = sa_base + st * Int32(self.sa_stage_bytes)
                    sb_cur = sb_base + st * Int32(self.sb_stage_bytes)

                    for mt in cutlass.range_constexpr(self.m_tiles):
                        self._ld_a_mt(sa_cur, 0, mt, xa, wm, mat, mrow)
                    self._ld_b_pass(sb_cur, 0, 0, xb0, wn, mat, mrow)

                    for step in cutlass.range_constexpr(4):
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

                            if const_expr(step < 3):
                                self._ld_b_pass(sb_cur, step + 1, 0, xb0, wn, mat, mrow)
                            self._mma_a2_and_ld_a(a2, xa, xb1, sa_cur, step, wm, mat, mrow)

                    # Signal empty only after step=3 a2 MMA retires the final ldmatrix reads.
                    cute.arch.mbarrier_arrive(mbar_ptr + Int32(2) + st)
                    for i in cutlass.range_constexpr(self.frags):
                        a0[i] = _add_rn_f32(a0[i], seg0[i])

                if const_expr(self.stash_tot_hi):
                    if const_expr(self.use_pdl):
                        if chunk_s == Int32(_K_CHUNKS - 1):
                            cute.arch.griddepcontrol_launch_dependents()
                    scr_c = _anchor_i64_to_loop(scratch_addr, chunk_s)
                    # Per-mt parallel burst load -> vectorized TwoSum -> parallel burst store via dead seg0 (0 spills).
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        r0 = row0 + wm * Int32(self.warp_rows) + Int32(mt * 16) + g
                        r1 = r0 + Int32(8)
                        f_base = mt * self.n_tiles * 4
                        if chunk_s > Int32(0):
                            for nt in cutlass.range_constexpr(self.n_tiles):
                                f = f_base + 4 * nt
                                col_local = wn * Int32(self.warp_cols) + Int32(nt * 8) + j * Int32(2)
                                is_w1 = col_local // Int32(self.tile_n_exp)
                                exp_idx = exp0 + (col_local % Int32(self.tile_n_exp))
                                off_c = (Int64(is_w1) * Int64(_EXPERTS) + Int64(exp_idx)) * Int64(4)
                                if r0 < rows:
                                    seg0[f + 0], seg0[f + 1] = _ld_global_v2_f32(scr_c + Int64(r0) * Int64(4096) + off_c)
                                if r1 < rows:
                                    seg0[f + 2], seg0[f + 3] = _ld_global_v2_f32(scr_c + Int64(r1) * Int64(4096) + off_c)
                        else:
                            for k_f in cutlass.range_constexpr(self.n_tiles * 4):
                                seg0[f_base + k_f] = Float32(0.0)
                        for k_f in cutlass.range_constexpr(self.n_tiles * 4):
                            idx_f = f_base + k_f
                            h_c, e1 = _two_sum_f32(a0[idx_f], a1[idx_f])
                            l_c = _add_rn_f32(e1, a2[idx_f])
                            hi_n, e2 = _two_sum_f32(seg0[idx_f], h_c)
                            seg0[idx_f] = hi_n
                            tot_lo[idx_f] = _add_rn_f32(_add_rn_f32(tot_lo[idx_f], e2), l_c)
                        if chunk_s == Int32(_K_CHUNKS - 1):
                            for k_f in cutlass.range_constexpr(self.n_tiles * 4):
                                seg0[f_base + k_f] = _add_rn_f32(seg0[f_base + k_f], tot_lo[f_base + k_f])
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            f = f_base + 4 * nt
                            col_local = wn * Int32(self.warp_cols) + Int32(nt * 8) + j * Int32(2)
                            is_w1 = col_local // Int32(self.tile_n_exp)
                            exp_idx = exp0 + (col_local % Int32(self.tile_n_exp))
                            off_c = (Int64(is_w1) * Int64(_EXPERTS) + Int64(exp_idx)) * Int64(4)
                            if r0 < rows:
                                st_global_v2_f32(scr_c + Int64(r0) * Int64(4096) + off_c, seg0[f + 0], seg0[f + 1])
                            if r1 < rows:
                                st_global_v2_f32(scr_c + Int64(r1) * Int64(4096) + off_c, seg0[f + 2], seg0[f + 3])
                else:
                    for i in cutlass.range_constexpr(self.frags):
                        h_c, e1 = _two_sum_f32(a0[i], a1[i])
                        l_c = _add_rn_f32(e1, a2[i])
                        hi_n, e2 = _two_sum_f32(tot_hi[i], h_c)
                        tot_hi[i] = hi_n
                        tot_lo[i] = _add_rn_f32(_add_rn_f32(tot_lo[i], e2), l_c)

            if const_expr(not self.stash_tot_hi):
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                for mt in cutlass.range_constexpr(self.m_tiles):
                    r0 = row0 + wm * Int32(self.warp_rows) + Int32(mt * 16) + g
                    r1 = r0 + Int32(8)
                    for nt in cutlass.range_constexpr(self.n_tiles):
                        f = 4 * (mt * self.n_tiles + nt)
                        v0 = _add_rn_f32(tot_hi[f + 0], tot_lo[f + 0])
                        v1 = _add_rn_f32(tot_hi[f + 1], tot_lo[f + 1])
                        v2 = _add_rn_f32(tot_hi[f + 2], tot_lo[f + 2])
                        v3 = _add_rn_f32(tot_hi[f + 3], tot_lo[f + 3])
                        col_local = wn * Int32(self.warp_cols) + Int32(nt * 8) + j * Int32(2)
                        is_w1 = col_local // Int32(self.tile_n_exp)
                        exp_idx = exp0 + (col_local % Int32(self.tile_n_exp))
                        off_c = (Int64(is_w1) * Int64(_EXPERTS) + Int64(exp_idx)) * Int64(4)
                        if r0 < rows:
                            st_global_v2_f32(scratch_addr + Int64(r0) * Int64(4096) + off_c, v0, v1)
                        if r1 < rows:
                            st_global_v2_f32(scratch_addr + Int64(r1) * Int64(4096) + off_c, v2, v3)


class _DualRouterSelect:
    """128-thread PDL-overlapped hardware-REDUX top-10 selector (4 experts/thread)."""

    def __init__(self, *, use_pdl: bool = True):
        self.use_pdl = bool(use_pdl)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "c_ord": cute.struct.Align[cute.struct.MemRange[Uint32, 40], 16],
            "c_id": cute.struct.Align[cute.struct.MemRange[Int32, 40], 16],
            "c_raw": cute.struct.Align[cute.struct.MemRange[Float32, 40], 16],
            "c_scale": cute.struct.Align[cute.struct.MemRange[Float32, 40], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        scratch: cute.Pointer,
        bias: cute.Pointer,
        scale: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            Int64(scratch.toint()),
            Int64(bias.toint()),
            Int64(scale.toint()),
            Int64(ids.toint()),
            Int64(weights.toint()),
        ).launch(grid=(rows, 1, 1), block=(128, 1, 1), use_pdl=self.use_pdl, stream=stream)

    @cute.kernel
    def kernel(
        self,
        scratch_addr: Int64,
        bias_addr: Int64,
        scale_addr: Int64,
        ids_addr: Int64,
        weights_addr: Int64,
    ):
        row = Int64(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        c_ord = storage.c_ord.get_tensor(cute.make_layout((40,)))
        c_id = storage.c_id.get_tensor(cute.make_layout((40,)))
        c_raw = storage.c_raw.get_tensor(cute.make_layout((40,)))
        c_scale = storage.c_scale.get_tensor(cute.make_layout((40,)))

        off16 = Int64(tidx) * Int64(16)
        b0, b1, b2, b3 = _ld_global_nc_v4_f32(bias_addr + off16)
        s0, s1, s2, s3 = _ld_global_nc_v4_f32(scale_addr + off16)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        row_base = scratch_addr + row * Int64(4096)
        l0_0, l0_1, l0_2, l0_3 = _ld_global_v4_f32_ordered(row_base + off16)
        l1_0, l1_1, l1_2, l1_3 = _ld_global_v4_f32_ordered(row_base + Int64(2048) + off16)

        r0 = _sigmoid(l0_0) + _sigmoid(l1_0)
        r1 = _sigmoid(l0_1) + _sigmoid(l1_1)
        r2 = _sigmoid(l0_2) + _sigmoid(l1_2)
        r3 = _sigmoid(l0_3) + _sigmoid(l1_3)

        o0 = _f32_to_ordered_u32(r0 + b0)
        o1 = _f32_to_ordered_u32(r1 + b1)
        o2 = _f32_to_ordered_u32(r2 + b2)
        o3 = _f32_to_ordered_u32(r3 + b3)

        e_base = tidx * Int32(4)
        for k in cutlass.range_constexpr(_TOPK):
            best = _max_u32(_max_u32(o0, o1), _max_u32(o2, o3))
            max_o = _redux_max_u32(best)
            win_lane = _lowest_matching_lane(best, max_o)
            if lane == win_lane:
                win_sub = Int32(0)
                win_raw = r0
                win_scl = s0
                if o0 == max_o:
                    o0 = Uint32(0)
                elif o1 == max_o:
                    win_sub = Int32(1)
                    win_raw = r1
                    win_scl = s1
                    o1 = Uint32(0)
                elif o2 == max_o:
                    win_sub = Int32(2)
                    win_raw = r2
                    win_scl = s2
                    o2 = Uint32(0)
                else:
                    win_sub = Int32(3)
                    win_raw = r3
                    win_scl = s3
                    o3 = Uint32(0)
                slot = warp * Int32(_TOPK) + Int32(k)
                c_ord[slot] = max_o
                c_id[slot] = e_base + win_sub
                c_raw[slot] = win_raw
                c_scale[slot] = win_scl

        cute.arch.sync_threads()

        if warp == Int32(0):
            ko0 = Uint32(c_ord[lane])
            id0 = Int32(c_id[lane])
            pos0 = lane
            ko1 = Uint32(0)
            id1 = Int32(_EXPERTS)
            pos1 = Int32(40)
            if lane < Int32(8):
                p = lane + Int32(32)
                ko1 = Uint32(c_ord[p])
                id1 = Int32(c_id[p])
                pos1 = p

            denom = Float32(0.0)
            my_id = Int32(0)
            my_raw = Float32(0.0)
            my_scale = Float32(0.0)
            for k in cutlass.range_constexpr(_TOPK):
                best_o = _max_u32(ko0, ko1)
                max_o = _redux_max_u32(best_o)
                cand_id = Uint32(_EXPERTS)
                if ko0 == max_o:
                    cand_id = Uint32(id0)
                if (ko1 == max_o) & (Uint32(id1) < cand_id):
                    cand_id = Uint32(id1)
                win_id = Int32(_redux_min_u32(cand_id))
                local_pos = Uint32(0)
                if id0 == win_id:
                    local_pos = Uint32(pos0)
                    ko0 = Uint32(0)
                    id0 = Int32(_EXPERTS)
                if id1 == win_id:
                    local_pos = Uint32(pos1)
                    ko1 = Uint32(0)
                    id1 = Int32(_EXPERTS)
                win_pos = Int32(_redux_or_u32(local_pos))
                w_raw = Float32(c_raw[win_pos])
                denom = denom + w_raw
                if lane == Int32(k):
                    my_id = win_id
                    my_raw = w_raw
                    my_scale = Float32(c_scale[win_pos])

            if lane < Int32(_TOPK):
                ids_ptr = cute.make_ptr(
                    Int32,
                    ids_addr + row * Int64(40) + Int64(lane) * Int64(4),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
                wts_ptr = cute.make_ptr(
                    Float32,
                    weights_addr + row * Int64(40) + Int64(lane) * Int64(4),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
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
            stash_tot_hi=False,
            use_pdl=True,
        )
        self.ws_256 = _DualRouterProjWarpSpec(
            tile_m=64,
            tile_n_exp=16,
            warp_m=4,
            warp_n=2,
            use_setmaxnreg=False,
            min_blocks_per_mp=1,
            stash_tot_hi=False,
            use_pdl=True,
        )
        self.ws_512 = _DualRouterProjWarpSpec(
            tile_m=64,
            tile_n_exp=32,
            warp_m=4,
            warp_n=2,
            use_setmaxnreg=False,
            min_blocks_per_mp=1,
            stash_tot_hi=False,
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
            stash_tot_hi=True,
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
