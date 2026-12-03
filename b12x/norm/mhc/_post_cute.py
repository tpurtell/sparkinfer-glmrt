"""Vectorized 128-bit / 64-bit CuTe DSL kernel for standalone mHC post (mix back)."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    ld_global_v2_u32,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2,
    st_global_v2_u32,
    st_global_v4_u32,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo


@dsl_user_op
def _ld_global_f32_ordered(base_ptr: Int64, *, loc=None, ip=None) -> Float32:
    """Coherent 4-byte aligned f32 load."""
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


def _f32_asm(text: str, *operands, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip) for value in operands],
            text,
            "=f" + ",f" * len(operands),
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Rounded product that is never contracted into a neighbouring add."""
    return _f32_asm("mul.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return _f32_asm("fma.rn.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


def mhc_post_mix(pp, c0, c1, c2, c3, x, r0, r1, r2, r3):
    """One stream of the post update, ``pp * x + sum_t c_t * r_t``, in FP32.

    The operation order is spelled out (one rounded product, four fused
    multiply-adds) so that every kernel that forms the update, standalone or
    fused with the next pre, produces the same bits whatever the compiler
    would contract on its own.
    """
    return _fma_rn(c3, r3, _fma_rn(c2, r2, _fma_rn(c1, r1, _fma_rn(pp, x, _mul_rn(c0, r0)))))


class MHCPostVectorKernel:
    """Vectorized standalone mHC post: ``out = bf16(prev_post * x + prev_comb^T residual)``.

    Zero shared memory, zero barriers. Uses warp-coalesced ``lane < 20`` load +
    ``shuffle_sync`` for the 20 scalar mixing coefficients (4-byte safe alignment)
    and 128-bit ``v4.u32`` (or 64-bit ``v2.u32``) coalesced global loads/stores.
    Arithmetic is ``mhc_post_mix`` (pinned FP32 operation order) with IEEE BF16 RN rounding.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        threads: int = 64,
        vec_elems: int = 8,
        use_pdl: bool = True,
        rows_first: bool = False,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.threads = int(threads)
        self.vec_elems = int(vec_elems)
        if self.vec_elems not in (4, 8):
            raise ValueError(f"vec_elems must be 4 or 8, got {self.vec_elems}")
        if self.threads <= 0 or self.threads % 32 != 0:
            raise ValueError(f"threads must be a positive multiple of 32, got {self.threads}")
        self.block_h = self.threads * self.vec_elems
        if self.hidden_size % self.block_h != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} must be divisible by block_h={self.block_h}"
            )
        self.tiles = self.hidden_size // self.block_h
        self.use_pdl = bool(use_pdl)
        self.rows_first = bool(rows_first)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        residual: cute.Pointer,
        prev_post: cute.Pointer,
        prev_comb: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        if rows > Int32(0):
            grid = (
                (rows, Int32(self.tiles), Int32(1))
                if const_expr(self.rows_first)
                else (Int32(self.tiles), rows, Int32(1))
            )
            self.kernel(
                Int64(x.toint()),
                Int64(residual.toint()),
                Int64(prev_post.toint()),
                Int64(prev_comb.toint()),
                Int64(out.toint()),
            ).launch(
                grid=grid,
                block=(self.threads, 1, 1),
                use_pdl=self.use_pdl,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,
        r_addr: Int64,
        pp_addr: Int64,
        pc_addr: Int64,
        out_addr: Int64,
    ) -> None:
        bx, by, _ = cute.arch.block_idx()
        tok = Int64(bx if const_expr(self.rows_first) else by)
        tile = Int64(by if const_expr(self.rows_first) else bx)
        tidx = Int64(cute.arch.thread_idx()[0])
        lane = Int32(tidx) & Int32(31)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        # Load 4 prev_post + 16 prev_comb scalars via 1 coalesced instruction per warp
        coeff = Float32(0.0)
        if lane < Int32(4):
            coeff = _ld_global_f32_ordered(pp_addr + (tok * Int64(4) + Int64(lane)) * Int64(4))
        elif lane < Int32(20):
            coeff = _ld_global_f32_ordered(
                pc_addr + (tok * Int64(16) + Int64(lane - Int32(4))) * Int64(4)
            )

        pp0 = Float32(cute.arch.shuffle_sync(coeff, Int32(0)))
        pp1 = Float32(cute.arch.shuffle_sync(coeff, Int32(1)))
        pp2 = Float32(cute.arch.shuffle_sync(coeff, Int32(2)))
        pp3 = Float32(cute.arch.shuffle_sync(coeff, Int32(3)))

        pc00 = Float32(cute.arch.shuffle_sync(coeff, Int32(4)))
        pc01 = Float32(cute.arch.shuffle_sync(coeff, Int32(5)))
        pc02 = Float32(cute.arch.shuffle_sync(coeff, Int32(6)))
        pc03 = Float32(cute.arch.shuffle_sync(coeff, Int32(7)))
        pc10 = Float32(cute.arch.shuffle_sync(coeff, Int32(8)))
        pc11 = Float32(cute.arch.shuffle_sync(coeff, Int32(9)))
        pc12 = Float32(cute.arch.shuffle_sync(coeff, Int32(10)))
        pc13 = Float32(cute.arch.shuffle_sync(coeff, Int32(11)))
        pc20 = Float32(cute.arch.shuffle_sync(coeff, Int32(12)))
        pc21 = Float32(cute.arch.shuffle_sync(coeff, Int32(13)))
        pc22 = Float32(cute.arch.shuffle_sync(coeff, Int32(14)))
        pc23 = Float32(cute.arch.shuffle_sync(coeff, Int32(15)))
        pc30 = Float32(cute.arch.shuffle_sync(coeff, Int32(16)))
        pc31 = Float32(cute.arch.shuffle_sync(coeff, Int32(17)))
        pc32 = Float32(cute.arch.shuffle_sync(coeff, Int32(18)))
        pc33 = Float32(cute.arch.shuffle_sync(coeff, Int32(19)))

        h_col = tile * Int64(self.block_h) + tidx * Int64(self.vec_elems)
        h_bytes = Int64(self.hidden_size * 2)
        x_ptr = x_addr + (tok * Int64(self.hidden_size) + h_col) * Int64(2)
        r_base = r_addr + (tok * Int64(4 * self.hidden_size) + h_col) * Int64(2)
        o_base = out_addr + (tok * Int64(4 * self.hidden_size) + h_col) * Int64(2)

        if const_expr(self.vec_elems == 8):
            xu0, xu1, xu2, xu3 = ld_global_v4_u32(x_ptr)
            r0u0, r0u1, r0u2, r0u3 = ld_global_v4_u32(r_base)
            r1u0, r1u1, r1u2, r1u3 = ld_global_v4_u32(r_base + h_bytes)
            r2u0, r2u1, r2u2, r2u3 = ld_global_v4_u32(r_base + Int64(2) * h_bytes)
            r3u0, r3u1, r3u2, r3u3 = ld_global_v4_u32(r_base + Int64(3) * h_bytes)

            o0u0, o1u0, o2u0, o3u0 = self._mix_pair_u32(
                xu0, r0u0, r1u0, r2u0, r3u0,
                pp0, pp1, pp2, pp3,
                pc00, pc01, pc02, pc03,
                pc10, pc11, pc12, pc13,
                pc20, pc21, pc22, pc23,
                pc30, pc31, pc32, pc33,
            )
            o0u1, o1u1, o2u1, o3u1 = self._mix_pair_u32(
                xu1, r0u1, r1u1, r2u1, r3u1,
                pp0, pp1, pp2, pp3,
                pc00, pc01, pc02, pc03,
                pc10, pc11, pc12, pc13,
                pc20, pc21, pc22, pc23,
                pc30, pc31, pc32, pc33,
            )
            o0u2, o1u2, o2u2, o3u2 = self._mix_pair_u32(
                xu2, r0u2, r1u2, r2u2, r3u2,
                pp0, pp1, pp2, pp3,
                pc00, pc01, pc02, pc03,
                pc10, pc11, pc12, pc13,
                pc20, pc21, pc22, pc23,
                pc30, pc31, pc32, pc33,
            )
            o0u3, o1u3, o2u3, o3u3 = self._mix_pair_u32(
                xu3, r0u3, r1u3, r2u3, r3u3,
                pp0, pp1, pp2, pp3,
                pc00, pc01, pc02, pc03,
                pc10, pc11, pc12, pc13,
                pc20, pc21, pc22, pc23,
                pc30, pc31, pc32, pc33,
            )

            st_global_v4_u32(o_base, o0u0, o0u1, o0u2, o0u3)
            st_global_v4_u32(o_base + h_bytes, o1u0, o1u1, o1u2, o1u3)
            st_global_v4_u32(o_base + Int64(2) * h_bytes, o2u0, o2u1, o2u2, o2u3)
            st_global_v4_u32(o_base + Int64(3) * h_bytes, o3u0, o3u1, o3u2, o3u3)
        else:
            xu0, xu1 = ld_global_v2_u32(x_ptr)
            r0u0, r0u1 = ld_global_v2_u32(r_base)
            r1u0, r1u1 = ld_global_v2_u32(r_base + h_bytes)
            r2u0, r2u1 = ld_global_v2_u32(r_base + Int64(2) * h_bytes)
            r3u0, r3u1 = ld_global_v2_u32(r_base + Int64(3) * h_bytes)

            o0u0, o1u0, o2u0, o3u0 = self._mix_pair_u32(
                xu0, r0u0, r1u0, r2u0, r3u0,
                pp0, pp1, pp2, pp3,
                pc00, pc01, pc02, pc03,
                pc10, pc11, pc12, pc13,
                pc20, pc21, pc22, pc23,
                pc30, pc31, pc32, pc33,
            )
            o0u1, o1u1, o2u1, o3u1 = self._mix_pair_u32(
                xu1, r0u1, r1u1, r2u1, r3u1,
                pp0, pp1, pp2, pp3,
                pc00, pc01, pc02, pc03,
                pc10, pc11, pc12, pc13,
                pc20, pc21, pc22, pc23,
                pc30, pc31, pc32, pc33,
            )

            st_global_v2_u32(o_base, o0u0, o0u1)
            st_global_v2_u32(o_base + h_bytes, o1u0, o1u1)
            st_global_v2_u32(o_base + Int64(2) * h_bytes, o2u0, o2u1)
            st_global_v2_u32(o_base + Int64(3) * h_bytes, o3u0, o3u1)

    @cute.jit
    def _mix_pair_u32(
        self,
        xu: Uint32,
        r0u: Uint32,
        r1u: Uint32,
        r2u: Uint32,
        r3u: Uint32,
        pp0: Float32,
        pp1: Float32,
        pp2: Float32,
        pp3: Float32,
        pc00: Float32,
        pc01: Float32,
        pc02: Float32,
        pc03: Float32,
        pc10: Float32,
        pc11: Float32,
        pc12: Float32,
        pc13: Float32,
        pc20: Float32,
        pc21: Float32,
        pc22: Float32,
        pc23: Float32,
        pc30: Float32,
        pc31: Float32,
        pc32: Float32,
        pc33: Float32,
    ):
        xa, xb = _bf16_lo(xu), _bf16_hi(xu)
        r0a, r0b = _bf16_lo(r0u), _bf16_hi(r0u)
        r1a, r1b = _bf16_lo(r1u), _bf16_hi(r1u)
        r2a, r2b = _bf16_lo(r2u), _bf16_hi(r2u)
        r3a, r3b = _bf16_lo(r3u), _bf16_hi(r3u)
        o0 = pack_f32x2_to_bfloat2(
            mhc_post_mix(pp0, pc00, pc10, pc20, pc30, xa, r0a, r1a, r2a, r3a),
            mhc_post_mix(pp0, pc00, pc10, pc20, pc30, xb, r0b, r1b, r2b, r3b),
        )
        o1 = pack_f32x2_to_bfloat2(
            mhc_post_mix(pp1, pc01, pc11, pc21, pc31, xa, r0a, r1a, r2a, r3a),
            mhc_post_mix(pp1, pc01, pc11, pc21, pc31, xb, r0b, r1b, r2b, r3b),
        )
        o2 = pack_f32x2_to_bfloat2(
            mhc_post_mix(pp2, pc02, pc12, pc22, pc32, xa, r0a, r1a, r2a, r3a),
            mhc_post_mix(pp2, pc02, pc12, pc22, pc32, xb, r0b, r1b, r2b, r3b),
        )
        o3 = pack_f32x2_to_bfloat2(
            mhc_post_mix(pp3, pc03, pc13, pc23, pc33, xa, r0a, r1a, r2a, r3a),
            mhc_post_mix(pp3, pc03, pc13, pc23, pc33, xb, r0b, r1b, r2b, r3b),
        )
        return o0, o1, o2, o3


__all__ = ["MHCPostVectorKernel", "mhc_post_mix"]
