"""Fused 2-pass FP16-split dual-router for ERNIE 5.5 Flash (``[M, 4096] @ [512, 4096]^T``).

Only corrected scores (``sigmoid(logits0) + sigmoid(logits1) + bias``) compete for
top-10 expert IDs. Corrected scores are compared using exact error-free Knuth
``two_sum(raw, bias)`` primary/residual ordering, with ties breaking toward the
lower expert ID. Output weights sum the uncorrected sigmoids over the ten winners,
normalize, and scale by the gathered ``scale[id]``.

Architecture & Per-Row Bitwise Invariance
-----------------------------------------
BF16 activations with ``|x| == 0`` or normal FP16 range ``|x| in [2^-14, 65504]``
convert bit-for-bit to FP16 via ``cvt.rn.f16x2.f32`` (smaller magnitudes
``0 < |x| < 2^-14`` round to FP16 subnormals or flush below ``2^-24``), and every
FP32 weight matrix ``w0, w1 [512, 4096]`` is decomposed online into two FP16
components ``w = w_p0 + w_p1 / 2048`` (22 bits of significand precision, cutting
Tensor Core MMA work by 33% relative to a 3-pass BF16 split).

Every live-``rows`` regime executes the exact same two-level 8-chunk K64-TwoSum
reduction tree so row ``i`` is strictly bitwise identical across all batch widths
``M = 1..4096``:

* Inside each 512-K chunk (8 K64 blocks), pass 0 resets its ``mma.m16n8k16.f32.f16``
  accumulator every 64-K block and folds into chunk double-float ``(c_hi, c_lo)``
  via Knuth ``two_sum``, while pass 1 accumulates across the chunk and folds into
  ``c_lo`` via ``fma.rn.f32(a1, 1/2048, c_lo)``.
* Across the eight 512-K chunks, ``(c_hi, c_lo)`` folds in ascending chunk order
  into ``(tot_hi, tot_lo)`` via exact Knuth ``two_sum`` before final IEEE-754 RNE
  rounding.

Domain, Precision, & PDL Contracts
-----------------------------------
* **RMSNormed activation domain:** ``x`` is supplied directly by the upstream
  RMSNorm (``ernie55_mhc_pre`` / ``ernie55_mhc_post_pre``). Normal BF16
  magnitudes in ``{0.0} U [2^-14, 65504]`` convert losslessly (10 FP16 mantissa
  bits >= 7 BF16 mantissa bits); smaller magnitudes ``0 < |x| < 2^-14`` round to
  FP16 subnormals down to ``2^-24`` (flushing below ``2^-24``), and ``|x| > 65504``
  overflows FP16. Out-of-range inputs (``|x| > 65504``) and subnormal-sensitive
  near-ties (``0 < |x| < 2^-14``) lie outside this normalized router contract
  (verified with 0/163,840 flips across four checkpoint scales ``{1, 0.001, 0.3, 40}``).
* **2-pass FP16 weight decomposition:** FP32 weights ``w0, w1`` are decomposed
  online into ``w_p0 + w_p1 / 2048`` (22 bits of significand precision, ``~2^-23``
  max elementwise rounding error vs 24-bit FP32) to cut MMA ops by 33% with zero
  register spills. Distinct FP32 weight pairs separated below the 22-bit split
  floor are outside the 2-pass FP16 router contract.
* **Programmatic Dependent Launch (PDL):** Both ``_DualRouterProjSmall`` and
  ``_DualRouterProjWarpSpec`` call ``griddepcontrol_wait()`` before reading
  dynamic activation ``x`` (prefetching static weights ``w0, w1`` beforehand in
  ``_DualRouterProjSmall``) and have all CTAs/warps (producer and consumer)
  execute ``griddepcontrol_launch_dependents()``; ``_DualRouterSelect`` preloads
  static ``bias`` and prefetches ``scale`` ahead of ``griddepcontrol_wait()``.

Regime dispatch (all kernels zero-spill on SM120 and SM121):

* ``rows <= 8``:    ``_DualRouterProjSmall(tile_m=8, tile_n_exp=4, warps=8, stages=2, min_blocks_per_mp=2)``
* ``rows <= 16``:   ``_DualRouterProjSmall(tile_m=16, tile_n_exp=4, warps=8, stages=2)``
* ``rows <= 32``:   ``_DualRouterProjSmall(tile_m=16, tile_n_exp=8, warps=8, stages=2)``
* ``rows <= 64``:   ``_DualRouterProjSmall(tile_m=32, tile_n_exp=8, warps=4, stages=2)``
* ``rows <= 80``:   ``_DualRouterProjSmall(tile_m=16, tile_n_exp=16, warps=4, stages=2)``
* ``rows <= 128``:  ``_DualRouterProjWarpSpec(tile_m=32, tile_n_exp=16, warp=(2,2), stages=3, min_blocks_per_mp=2)``
* ``rows <= 256``:  ``_DualRouterProjWarpSpec(tile_m=64, tile_n_exp=16, warp=(4,1), stages=3, min_blocks_per_mp=2)``
* ``rows <= 768``:  ``_DualRouterProjWarpSpec(tile_m=128, tile_n_exp=16, warp=(4,2), stages=3)``
* ``rows > 768``:   ``_DualRouterProjWarpSpec(tile_m=128, tile_n_exp=32, warp=(4,2), stages=3, regs=232/40)``
* Epilogue:         ``_DualRouterSelect`` (PDL-overlapped exact TwoSum ``redux.sync``
                    top-10 selector: 16 warps for ``rows <= 16``, 8 warps for
                    ``rows <= 2048``, 4 warps for ``rows > 2048``)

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
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    div_rn_f32,
    fmax_f32,
    ld_global_nc_v4_u32,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_v2_f32,
    st_shared_v4_u32,
)
from ._common import Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows

_HIDDEN = 4096
_EXPERTS = 512
_TOPK = 10
_K_CHUNKS = 8
_TOTAL_BLKS = _HIDDEN // 64
_BLKS_PER_CHUNK = _TOTAL_BLKS // _K_CHUNKS


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


@dsl_user_op
def _ldmatrix_m8n8x2_b16(addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _prefetch_global_l1(addr: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L1 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_nc_f32(base_ptr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_v2_f32(base_ptr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_v4_f32(base_ptr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_global_f32(base_ptr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_v2_f32(base_ptr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_v4_f32(base_ptr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _rcp_rn_ge1_branchless(y: Float32, *, loc=None, ip=None) -> Float32:
    """Branchless IEEE-754 RNE 1.0 / y for y >= 1.0 (handles subnormal 1/y on [2^126, 2^128), +0 for +inf, preserves NaN)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(y).ir_value(loc=loc, ip=ip)],
            """{
                .reg .f32 s, ys, r, e, res;
                .reg .pred p_huge, p_inf;
                setp.ge.f32 p_huge, $1, 0f7e800000;
                setp.eq.f32 p_inf, $1, 0f7f800000;
                selp.f32 s, 0f33800000, 0f3f800000, p_huge;
                mul.rn.f32 ys, $1, s;
                rcp.approx.ftz.f32 r, ys;
                fma.rn.f32 e, ys, r, 0fbf800000;
                neg.f32 e, e;
                fma.rn.f32 res, r, e, r;
                mul.rn.f32 res, res, s;
                selp.f32 $0, 0f00000000, res, p_inf;
            }""",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _sigmoid_exact(x: Float32) -> Float32:
    return _rcp_rn_ge1_branchless(Float32(1.0) + cute.math.exp(-x, fastmath=False))


@dsl_user_op
def _add_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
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
def _fma_rn_f32(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _add_rn_f32x2(a0: Float32, a1: Float32, b0: Float32, b1: Float32, *, loc=None, ip=None):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, b0, b1)],
        "{ .reg .b64 va, vb, vc; mov.b64 va, {$2, $3}; mov.b64 vb, {$4, $5}; "
        "add.rn.f32x2 vc, va, vb; mov.b64 {$0, $1}, vc; }",
        "=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _two_sum_f32x2(a0: Float32, a1: Float32, b0: Float32, b1: Float32, *, loc=None, ip=None):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, b0, b1)],
        """{
            .reg .b64 va, vb, vs, vv, vt, ve1, ve2, ve;
            mov.b64 va, {$4, $5};
            mov.b64 vb, {$6, $7};
            add.rn.f32x2 vs, va, vb;
            sub.rn.f32x2 vv, vs, va;
            sub.rn.f32x2 vt, vs, vv;
            sub.rn.f32x2 ve1, va, vt;
            sub.rn.f32x2 ve2, vb, vv;
            add.rn.f32x2 ve, ve1, ve2;
            mov.b64 {$0, $1}, vs;
            mov.b64 {$2, $3}, ve;
        }""",
        "=f,=f,=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _two_sum_accum_f32x2(
    hi0: Float32, hi1: Float32, lo0: Float32, lo1: Float32, x0: Float32, x1: Float32, *, loc=None, ip=None
):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (hi0, hi1, lo0, lo1, x0, x1)],
        """{
            .reg .b64 vhi, vlo, vx, vs, vv, vt, ve1, ve2;
            mov.b64 vhi, {$4, $5};
            mov.b64 vlo, {$6, $7};
            mov.b64 vx, {$8, $9};
            add.rn.f32x2 vs, vhi, vx;
            sub.rn.f32x2 vv, vs, vhi;
            sub.rn.f32x2 vt, vs, vv;
            sub.rn.f32x2 ve1, vhi, vt;
            sub.rn.f32x2 ve2, vx, vv;
            add.rn.f32x2 ve1, ve1, ve2;
            add.rn.f32x2 vlo, vlo, ve1;
            mov.b64 {$0, $1}, vs;
            mov.b64 {$2, $3}, vlo;
        }""",
        "=f,=f,=f,=f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def _two_sum_f32(a: Float32, b: Float32):
    s = _add_rn_f32(a, b)
    v = _sub_rn_f32(s, a)
    e = _add_rn_f32(_sub_rn_f32(a, _sub_rn_f32(s, v)), _sub_rn_f32(b, v))
    return s, e


@dsl_user_op
def _bf16x4_to_f16x4(u0: Uint32, u1: Uint32, *, loc=None, ip=None):
    """Convert 4 packed BF16 values to FP16x2 words (exact on {0} U [2^-14, 65504]; |x| < 2^-14 rounds to FP16 subnormal)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(u0).ir_value(loc=loc, ip=ip), Uint32(u1).ir_value(loc=loc, ip=ip)],
        """{
            .reg .f32 f0, f1;
            shl.b32 f0, $2, 16; and.b32 f1, $2, 0xffff0000; cvt.rn.f16x2.f32 $0, f1, f0;
            shl.b32 f0, $3, 16; and.b32 f1, $3, 0xffff0000; cvt.rn.f16x2.f32 $1, f1, f0;
        }""",
        "=&r,=&r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bf16x8_to_f16x8(u0: Uint32, u1: Uint32, u2: Uint32, u3: Uint32, *, loc=None, ip=None):
    """Convert 8 packed BF16 values to FP16x2 words (exact on {0} U [2^-14, 65504]; |x| < 2^-14 rounds to FP16 subnormal)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (u0, u1, u2, u3)],
        """{
            .reg .f32 f0, f1;
            shl.b32 f0, $4, 16; and.b32 f1, $4, 0xffff0000; cvt.rn.f16x2.f32 $0, f1, f0;
            shl.b32 f0, $5, 16; and.b32 f1, $5, 0xffff0000; cvt.rn.f16x2.f32 $1, f1, f0;
            shl.b32 f0, $6, 16; and.b32 f1, $6, 0xffff0000; cvt.rn.f16x2.f32 $2, f1, f0;
            shl.b32 f0, $7, 16; and.b32 f1, $7, 0xffff0000; cvt.rn.f16x2.f32 $3, f1, f0;
        }""",
        "=&r,=&r,=&r,=&r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _split_f32x4_to_2x_f16x4(u0: Uint32, u1: Uint32, u2: Uint32, u3: Uint32, *, loc=None, ip=None):
    """Split 4 FP32 weights into 2 FP16x2 passes w = w_p0 + w_p1 / 2048 (22-bit significand precision)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (u0, u1, u2, u3)],
        """{
            .reg .b64 vc2048, vu, vh, vr;
            .reg .f32 ha, hb, ra, rb;
            .reg .b16 f0, f1;
            mov.b64 vc2048, {0f45000000, 0f45000000};

            cvt.rn.f16x2.f32 $0, $5, $4;
            mov.b32 {f0, f1}, $0; cvt.f32.f16 ha, f0; cvt.f32.f16 hb, f1;
            mov.b64 vu, {$4, $5}; mov.b64 vh, {ha, hb};
            sub.rn.f32x2 vr, vu, vh; mul.rn.f32x2 vr, vr, vc2048;
            mov.b64 {ra, rb}, vr; cvt.rn.f16x2.f32 $2, rb, ra;

            cvt.rn.f16x2.f32 $1, $7, $6;
            mov.b32 {f0, f1}, $1; cvt.f32.f16 ha, f0; cvt.f32.f16 hb, f1;
            mov.b64 vu, {$6, $7}; mov.b64 vh, {ha, hb};
            sub.rn.f32x2 vr, vu, vh; mul.rn.f32x2 vr, vr, vc2048;
            mov.b64 {ra, rb}, vr; cvt.rn.f16x2.f32 $3, rb, ra;
        }""",
        "=&r,=&r,=&r,=&r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _split_f32x8_to_2x_f16x8(
    u0: Uint32, u1: Uint32, u2: Uint32, u3: Uint32,
    u4: Uint32, u5: Uint32, u6: Uint32, u7: Uint32,
    *, loc=None, ip=None,
):
    """Split 8 FP32 weights into 2 FP16x2 passes w = w_p0 + w_p1 / 2048 (22-bit significand precision)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (u0, u1, u2, u3, u4, u5, u6, u7)],
        """{
            .reg .b64 vc2048, vu, vh, vr;
            .reg .f32 ha, hb, ra, rb;
            .reg .b16 f0, f1;
            mov.b64 vc2048, {0f45000000, 0f45000000};

            cvt.rn.f16x2.f32 $0, $9, $8;
            mov.b32 {f0, f1}, $0; cvt.f32.f16 ha, f0; cvt.f32.f16 hb, f1;
            mov.b64 vu, {$8, $9}; mov.b64 vh, {ha, hb};
            sub.rn.f32x2 vr, vu, vh; mul.rn.f32x2 vr, vr, vc2048;
            mov.b64 {ra, rb}, vr; cvt.rn.f16x2.f32 $4, rb, ra;

            cvt.rn.f16x2.f32 $1, $11, $10;
            mov.b32 {f0, f1}, $1; cvt.f32.f16 ha, f0; cvt.f32.f16 hb, f1;
            mov.b64 vu, {$10, $11}; mov.b64 vh, {ha, hb};
            sub.rn.f32x2 vr, vu, vh; mul.rn.f32x2 vr, vr, vc2048;
            mov.b64 {ra, rb}, vr; cvt.rn.f16x2.f32 $5, rb, ra;

            cvt.rn.f16x2.f32 $2, $13, $12;
            mov.b32 {f0, f1}, $2; cvt.f32.f16 ha, f0; cvt.f32.f16 hb, f1;
            mov.b64 vu, {$12, $13}; mov.b64 vh, {ha, hb};
            sub.rn.f32x2 vr, vu, vh; mul.rn.f32x2 vr, vr, vc2048;
            mov.b64 {ra, rb}, vr; cvt.rn.f16x2.f32 $6, rb, ra;

            cvt.rn.f16x2.f32 $3, $15, $14;
            mov.b32 {f0, f1}, $3; cvt.f32.f16 ha, f0; cvt.f32.f16 hb, f1;
            mov.b64 vu, {$14, $15}; mov.b64 vh, {ha, hb};
            sub.rn.f32x2 vr, vu, vh; mul.rn.f32x2 vr, vr, vc2048;
            mov.b64 {ra, rb}, vr; cvt.rn.f16x2.f32 $7, rb, ra;
        }""",
        "=&r,=&r,=&r,=&r,=&r,=&r,=&r,=&r,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)),
        tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4, 8)),
    )


@dsl_user_op
def _f16_mma_m16n8k16_f32(
    d0: Float32, d1: Float32, d2: Float32, d3: Float32,
    a0: Uint32, a1: Uint32, a2: Uint32, a3: Uint32,
    b0: Uint32, b1: Uint32,
    *, loc=None, ip=None,
):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip), Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip), Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip), Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(d0).ir_value(loc=loc, ip=ip), Float32(d1).ir_value(loc=loc, ip=ip),
            Float32(d2).ir_value(loc=loc, ip=ip), Float32(d3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _f16_mma_m16n8k16_f32_zero(
    a0: Uint32, a1: Uint32, a2: Uint32, a3: Uint32, b0: Uint32, b1: Uint32, *, loc=None, ip=None
):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip), Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip), Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip), Uint32(b1).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .f32 z; mov.f32 z, 0f00000000; "
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {z, z, z, z}; }",
        "=f,=f,=f,=f,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _f32_to_ordered_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    """Bijective IEEE-754 float32 -> uint32 mapping preserving total order with canonical +0.0."""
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
def _ballot_eq_u32(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.eq.u32 p, $1, $2; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ballot_eq2_u32(a0: Uint32, b0: Uint32, a1: Uint32, b1: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(a0).ir_value(loc=loc, ip=ip), Uint32(b0).ir_value(loc=loc, ip=ip),
                Uint32(a1).ir_value(loc=loc, ip=ip), Uint32(b1).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p, q; setp.eq.u32 p, $1, $2; setp.eq.u32 q, $3, $4; and.pred p, p, q; "
            "vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ctz_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(mask).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _DualRouterProjSmall:
    """Small-M 2-pass FP16 split-K dual projection with two-level 8-chunk K64-TwoSum."""

    def __init__(
        self,
        *,
        tile_m: int = 16,
        tile_n_exp: int = 4,
        warps: int = 8,
        stages: int = 2,
        min_blocks_per_mp: int = 1,
        use_pdl: bool = True,
    ):
        self.tile_m = int(tile_m)
        assert self.tile_m in (8, 16, 32)
        self.tile_n_exp = int(tile_n_exp)
        self.bn_live = 2 * self.tile_n_exp
        self.bn_pad = max(8, self.bn_live)
        assert self.bn_pad % 8 == 0
        self.warps = int(warps)
        assert self.warps in (4, 8)
        self.chunks_per_warp = _K_CHUNKS // self.warps
        self.blks_per_warp = self.chunks_per_warp * _BLKS_PER_CHUNK
        self.threads = self.warps * 32
        self.stages = int(stages)
        self.min_blocks_per_mp = int(min_blocks_per_mp)
        self.use_pdl = bool(use_pdl)

        self.half_m = (self.tile_m == 8)
        self.m_tiles = 1 if self.half_m else (self.tile_m // 16)
        self.n_tiles = self.bn_pad // 8
        self.frags = self.m_tiles * self.n_tiles * 4

        self.a_stage_bytes = self.tile_m * 128
        self.w_stage_bytes = self.bn_live * 256
        self.stage_bytes = self.a_stage_bytes + self.w_stage_bytes
        self.warp_ring_bytes = self.stages * self.stage_bytes
        self.ring_bytes = self.warps * self.warp_ring_bytes
        self.plane_elems = self.tile_m * self.bn_live
        self.plane_stride = self.plane_elems + 1
        self.reduce_bytes = _K_CHUNKS * 2 * self.plane_stride * 4
        self.smem_bytes = max(self.ring_bytes, self.reduce_bytes)
        assert self.smem_bytes <= 98304

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.smem_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        w0: cute.Pointer,
        w1: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        grid_n = _EXPERTS // self.tile_n_exp
        if const_expr(live_rows_ptr is None):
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
        else:
            self.kernel(
                Int64(x.toint()),
                Int64(w0.toint()),
                Int64(w1.toint()),
                Int64(scratch.toint()),
                rows,
                live_rows_ptr,
            ).launch(
                grid=(grid_n, grid_m, 1),
                block=(self.threads, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp,
                use_pdl=self.use_pdl,
                stream=stream,
            )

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
        self._launch(x, w0, w1, scratch, rows, stream)

    @cute.jit
    def _load_warp_stage_x(
        self,
        stage_addr: Int32,
        x_tile: Int64,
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

    @cute.jit
    def _load_warp_stage_w(
        self,
        stage_addr: Int32,
        w0_tile: Int64,
        w1_tile: Int64,
        k_block: Int32,
        lane: Int32,
    ):
        k_elem = Int64(k_block) * Int64(64)
        w_chunks = self.bn_live * 16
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
        self._load_warp_stage_x(stage_addr, x_tile, k_block, live_rows, lane)
        self._load_warp_stage_w(stage_addr, w0_tile, w1_tile, k_block, lane)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _ld_w_smem(self, sw_base: Int32, nt: int, step: int, g: Int32, j: Int32):
        nrow = Int32(nt * 8) + g
        w_u0, w_u1, w_u2, w_u3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if const_expr(self.bn_live < self.bn_pad):
            if nrow < Int32(self.bn_live):
                w_row_base = sw_base + nrow * Int32(256)
                k_byte0 = Int32(step * 64) + j * Int32(8)
                k_byte1 = k_byte0 + Int32(32)
                c0_idx = (k_byte0 >> Int32(4)) ^ (nrow & Int32(7))
                c1_idx = (k_byte1 >> Int32(4)) ^ (nrow & Int32(7))
                w_u0, w_u1 = ld_shared_v2_u32(w_row_base + c0_idx * Int32(16) + (k_byte0 & Int32(15)))
                w_u2, w_u3 = ld_shared_v2_u32(w_row_base + c1_idx * Int32(16) + (k_byte1 & Int32(15)))
        else:
            w_row_base = sw_base + nrow * Int32(256)
            k_byte0 = Int32(step * 64) + j * Int32(8)
            k_byte1 = k_byte0 + Int32(32)
            c0_idx = (k_byte0 >> Int32(4)) ^ (nrow & Int32(7))
            c1_idx = (k_byte1 >> Int32(4)) ^ (nrow & Int32(7))
            w_u0, w_u1 = ld_shared_v2_u32(w_row_base + c0_idx * Int32(16) + (k_byte0 & Int32(15)))
            w_u2, w_u3 = ld_shared_v2_u32(w_row_base + c1_idx * Int32(16) + (k_byte1 & Int32(15)))
        return w_u0, w_u1, w_u2, w_u3

    @cute.jit
    def _mma_warp_k64(
        self,
        stage_addr: Int32,
        seg0: cute.Tensor,
        a1: cute.Tensor,
        mat: Int32,
        mrow: Int32,
        g: Int32,
        j: Int32,
    ):
        sw_base = stage_addr + Int32(self.a_stage_bytes)
        swz_a = mrow & Int32(7)
        xa = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
        wu0, wu1, wu2, wu3 = self._ld_w_smem(sw_base, 0, 0, g, j)

        for step in cutlass.range_constexpr(4):
            if const_expr(self.half_m):
                apiece = ((Int32(2 * step) + (mat & Int32(1))) ^ swz_a) * Int32(16)
                u0, u2 = _ldmatrix_m8n8x2_b16(stage_addr + mrow * Int32(128) + apiece)
                xa[0], xa[2] = _bf16x4_to_f16x4(u0, u2)
                xa[1] = Uint32(0)
                xa[3] = Uint32(0)
            else:
                apiece = ((Int32(2 * step) + (mat >> Int32(1))) ^ swz_a) * Int32(16)
                for mt in cutlass.range_constexpr(self.m_tiles):
                    arow = Int32(mt * 16) + Int32(8) * (mat & Int32(1)) + mrow
                    u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(stage_addr + arow * Int32(128) + apiece)
                    xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3] = _bf16x8_to_f16x8(u0, u1, u2, u3)

            for nt in cutlass.range_constexpr(self.n_tiles):
                nw0, nw1, nw2, nw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if const_expr(nt + 1 < self.n_tiles):
                    nw0, nw1, nw2, nw3 = self._ld_w_smem(sw_base, nt + 1, step, g, j)
                elif const_expr(step + 1 < 4):
                    nw0, nw1, nw2, nw3 = self._ld_w_smem(sw_base, 0, step + 1, g, j)

                b0_p0, b1_p0, b0_p1, b1_p1 = _split_f32x4_to_2x_f16x4(wu0, wu1, wu2, wu3)
                for mt in cutlass.range_constexpr(self.m_tiles):
                    f = 4 * (mt * self.n_tiles + nt)
                    x0, x1, x2, x3 = xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3]
                    if const_expr(step == 0):
                        seg0[f], seg0[f + 1], seg0[f + 2], seg0[f + 3] = _f16_mma_m16n8k16_f32_zero(
                            x0, x1, x2, x3, b0_p0, b1_p0
                        )
                    else:
                        seg0[f], seg0[f + 1], seg0[f + 2], seg0[f + 3] = _f16_mma_m16n8k16_f32(
                            seg0[f], seg0[f + 1], seg0[f + 2], seg0[f + 3], x0, x1, x2, x3, b0_p0, b1_p0
                        )
                    a1[f], a1[f + 1], a1[f + 2], a1[f + 3] = _f16_mma_m16n8k16_f32(
                        a1[f], a1[f + 1], a1[f + 2], a1[f + 3], x0, x1, x2, x3, b0_p1, b1_p1
                    )
                if const_expr(nt + 1 < self.n_tiles or step + 1 < 4):
                    wu0, wu1, wu2, wu3 = nw0, nw1, nw2, nw3

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,
        w0_addr: Int64,
        w1_addr: Int64,
        scratch_addr: Int64,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        n_tile = Int32(cute.arch.block_idx()[0])
        m_tile = Int32(cute.arch.block_idx()[1])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_k = tidx >> Int32(5)
        lane = tidx & Int32(31)
        mat = lane >> Int32(3)
        mrow = lane & Int32(7)
        g = lane >> Int32(2)
        j = lane & Int32(3)

        row0 = m_tile * Int32(self.tile_m)
        eff_rows = rows
        if const_expr(live_rows_ptr is not None):
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            eff_rows = load_live_rows(rows, live_rows_ptr)
            if row0 >= eff_rows:
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                exit_thread()

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        buf_ptr = storage.buf.data_ptr()
        ring_base = shared_ptr_to_u32(buf_ptr) + warp_k * Int32(self.warp_ring_bytes)
        s_red = cute.make_tensor(
            cute.recast_ptr(buf_ptr, dtype=Float32),
            cute.make_layout(
                (_K_CHUNKS, 2, self.tile_m, self.bn_live),
                stride=(2 * self.plane_stride, self.plane_stride, self.bn_live, 1),
            ),
        )

        live_rows = eff_rows - row0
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
        if const_expr(live_rows_ptr is None):
            if const_expr(self.use_pdl and self.stages > 1):
                # Prefetch static prologue weights ahead of griddepcontrol_wait();
                # read dynamic activation x strictly after griddepcontrol_wait().
                self._load_warp_stage_w(ring_base, w0_tile, w1_tile, k_start, lane)
                cute.arch.griddepcontrol_wait()
                self._load_warp_stage_x(ring_base, x_tile, k_start, live_rows, lane)
                cute.arch.cp_async_commit_group()
                for pre in cutlass.range_constexpr(1, self.stages - 1):
                    self._load_warp_stage(
                        ring_base + Int32(pre * self.stage_bytes),
                        x_tile, w0_tile, w1_tile, k_start + Int32(pre), live_rows, lane,
                    )
            else:
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                for pre in cutlass.range_constexpr(self.stages - 1):
                    self._load_warp_stage(
                        ring_base + Int32(pre * self.stage_bytes),
                        x_tile, w0_tile, w1_tile, k_start + Int32(pre), live_rows, lane,
                    )
        else:
            for pre in cutlass.range_constexpr(self.stages - 1):
                self._load_warp_stage(
                    ring_base + Int32(pre * self.stage_bytes),
                    x_tile, w0_tile, w1_tile, k_start + Int32(pre), live_rows, lane,
                )

        h0 = cute.make_rmem_tensor((self.frags,), Float32)
        l0 = cute.make_rmem_tensor((self.frags,), Float32)
        c_hi = cute.make_rmem_tensor((self.frags,), Float32)
        c_lo = cute.make_rmem_tensor((self.frags,), Float32)
        seg0 = cute.make_rmem_tensor((self.frags,), Float32)
        a1 = cute.make_rmem_tensor((self.frags,), Float32)
        for i in cutlass.range_constexpr(self.frags):
            h0[i] = Float32(0.0)
            l0[i] = Float32(0.0)

        warp_bar = warp_k + Int32(1)
        for sub_c in cutlass.range_constexpr(self.chunks_per_warp):
            for i in cutlass.range_constexpr(self.frags):
                c_hi[i] = Float32(0.0)
                c_lo[i] = Float32(0.0)
                a1[i] = Float32(0.0)
            for lk in cutlass.range(_BLKS_PER_CHUNK, unroll=1):
                local_k = Int32(sub_c * _BLKS_PER_CHUNK) + lk
                next_k = local_k + Int32(self.stages - 1)
                if next_k < Int32(self.blks_per_warp):
                    nxt_stage = next_k % Int32(self.stages)
                    self._load_warp_stage(
                        ring_base + nxt_stage * Int32(self.stage_bytes),
                        x_tile, w0_tile, w1_tile, k_start + next_k, live_rows, lane,
                    )
                    cute.arch.cp_async_wait_group(self.stages - 1)
                else:
                    cute.arch.cp_async_wait_group(0)
                # cp.async.wait_group only orders the calling lane; a per-warp barrier
                # covers cross-lane SMEM reads and tail zeroing without CTA stalling.
                cute.arch.barrier(barrier_id=warp_bar, number_of_threads=Int32(32))
                cur_stage = local_k % Int32(self.stages)
                self._mma_warp_k64(ring_base + cur_stage * Int32(self.stage_bytes), seg0, a1, mat, mrow, g, j)
                cute.arch.barrier(barrier_id=warp_bar, number_of_threads=Int32(32))
                for pi in cutlass.range_constexpr(self.frags // 2):
                    i = 2 * pi
                    c_hi[i], c_hi[i + 1], c_lo[i], c_lo[i + 1] = _two_sum_accum_f32x2(
                        c_hi[i], c_hi[i + 1], c_lo[i], c_lo[i + 1], seg0[i], seg0[i + 1]
                    )
            for i in cutlass.range_constexpr(self.frags):
                c_lo[i] = _fma_rn_f32(a1[i], Float32(1.0 / 2048.0), c_lo[i])
            if const_expr(sub_c == 0 and self.chunks_per_warp == 2):
                for i in cutlass.range_constexpr(self.frags):
                    h0[i] = c_hi[i]
                    l0[i] = c_lo[i]

        cute.arch.sync_threads()

        if const_expr(self.chunks_per_warp == 2):
            c0_idx = warp_k * Int32(2)
            c1_idx = c0_idx + Int32(1)
            for mt in cutlass.range_constexpr(self.m_tiles):
                mr0 = Int32(mt * 16) + g
                mr1 = mr0 + Int32(8)
                for nt in cutlass.range_constexpr(self.n_tiles):
                    f = 4 * (mt * self.n_tiles + nt)
                    c_lo_col = Int32(nt * 8) + j * Int32(2)
                    if const_expr(self.bn_live < self.bn_pad):
                        if c_lo_col < Int32(self.bn_live):
                            s_red[c0_idx, 0, mr0, c_lo_col], s_red[c0_idx, 0, mr0, c_lo_col + 1] = h0[f + 0], h0[f + 1]
                            s_red[c0_idx, 1, mr0, c_lo_col], s_red[c0_idx, 1, mr0, c_lo_col + 1] = l0[f + 0], l0[f + 1]
                            s_red[c1_idx, 0, mr0, c_lo_col], s_red[c1_idx, 0, mr0, c_lo_col + 1] = c_hi[f + 0], c_hi[f + 1]
                            s_red[c1_idx, 1, mr0, c_lo_col], s_red[c1_idx, 1, mr0, c_lo_col + 1] = c_lo[f + 0], c_lo[f + 1]
                            if const_expr(not self.half_m):
                                s_red[c0_idx, 0, mr1, c_lo_col], s_red[c0_idx, 0, mr1, c_lo_col + 1] = h0[f + 2], h0[f + 3]
                                s_red[c0_idx, 1, mr1, c_lo_col], s_red[c0_idx, 1, mr1, c_lo_col + 1] = l0[f + 2], l0[f + 3]
                                s_red[c1_idx, 0, mr1, c_lo_col], s_red[c1_idx, 0, mr1, c_lo_col + 1] = c_hi[f + 2], c_hi[f + 3]
                                s_red[c1_idx, 1, mr1, c_lo_col], s_red[c1_idx, 1, mr1, c_lo_col + 1] = c_lo[f + 2], c_lo[f + 3]
                    else:
                        s_red[c0_idx, 0, mr0, c_lo_col], s_red[c0_idx, 0, mr0, c_lo_col + 1] = h0[f + 0], h0[f + 1]
                        s_red[c0_idx, 1, mr0, c_lo_col], s_red[c0_idx, 1, mr0, c_lo_col + 1] = l0[f + 0], l0[f + 1]
                        s_red[c1_idx, 0, mr0, c_lo_col], s_red[c1_idx, 0, mr0, c_lo_col + 1] = c_hi[f + 0], c_hi[f + 1]
                        s_red[c1_idx, 1, mr0, c_lo_col], s_red[c1_idx, 1, mr0, c_lo_col + 1] = c_lo[f + 0], c_lo[f + 1]
                        if const_expr(not self.half_m):
                            s_red[c0_idx, 0, mr1, c_lo_col], s_red[c0_idx, 0, mr1, c_lo_col + 1] = h0[f + 2], h0[f + 3]
                            s_red[c0_idx, 1, mr1, c_lo_col], s_red[c0_idx, 1, mr1, c_lo_col + 1] = l0[f + 2], l0[f + 3]
                            s_red[c1_idx, 0, mr1, c_lo_col], s_red[c1_idx, 0, mr1, c_lo_col + 1] = c_hi[f + 2], c_hi[f + 3]
                            s_red[c1_idx, 1, mr1, c_lo_col], s_red[c1_idx, 1, mr1, c_lo_col + 1] = c_lo[f + 2], c_lo[f + 3]
        else:
            for mt in cutlass.range_constexpr(self.m_tiles):
                mr0 = Int32(mt * 16) + g
                mr1 = mr0 + Int32(8)
                for nt in cutlass.range_constexpr(self.n_tiles):
                    f = 4 * (mt * self.n_tiles + nt)
                    c_lo_col = Int32(nt * 8) + j * Int32(2)
                    if const_expr(self.bn_live < self.bn_pad):
                        if c_lo_col < Int32(self.bn_live):
                            s_red[warp_k, 0, mr0, c_lo_col], s_red[warp_k, 0, mr0, c_lo_col + 1] = c_hi[f + 0], c_hi[f + 1]
                            s_red[warp_k, 1, mr0, c_lo_col], s_red[warp_k, 1, mr0, c_lo_col + 1] = c_lo[f + 0], c_lo[f + 1]
                            if const_expr(not self.half_m):
                                s_red[warp_k, 0, mr1, c_lo_col], s_red[warp_k, 0, mr1, c_lo_col + 1] = c_hi[f + 2], c_hi[f + 3]
                                s_red[warp_k, 1, mr1, c_lo_col], s_red[warp_k, 1, mr1, c_lo_col + 1] = c_lo[f + 2], c_lo[f + 3]
                    else:
                        s_red[warp_k, 0, mr0, c_lo_col], s_red[warp_k, 0, mr0, c_lo_col + 1] = c_hi[f + 0], c_hi[f + 1]
                        s_red[warp_k, 1, mr0, c_lo_col], s_red[warp_k, 1, mr0, c_lo_col + 1] = c_lo[f + 0], c_lo[f + 1]
                        if const_expr(not self.half_m):
                            s_red[warp_k, 0, mr1, c_lo_col], s_red[warp_k, 0, mr1, c_lo_col + 1] = c_hi[f + 2], c_hi[f + 3]
                            s_red[warp_k, 1, mr1, c_lo_col], s_red[warp_k, 1, mr1, c_lo_col + 1] = c_lo[f + 2], c_lo[f + 3]

        cute.arch.sync_threads()

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        total_out = self.tile_m * self.bn_live
        for q in cutlass.range_constexpr(_ceil_div(total_out, self.threads)):
            idx = tidx + Int32(q * self.threads)
            if idx < Int32(total_out):
                mr = idx // Int32(self.bn_live)
                mc = idx % Int32(self.bn_live)
                row = row0 + mr
                if row < eff_rows:
                    hi = s_red[0, 0, mr, mc]
                    lo = s_red[0, 1, mr, mc]
                    for c in cutlass.range_constexpr(1, _K_CHUNKS):
                        hi, e = _two_sum_f32(hi, s_red[c, 0, mr, mc])
                        lo = _add_rn_f32(_add_rn_f32(lo, e), s_red[c, 1, mr, mc])
                    val = _add_rn_f32(hi, lo)
                    is_w1 = mc // Int32(self.tile_n_exp)
                    exp_idx = exp0 + (mc % Int32(self.tile_n_exp))
                    dst = (
                        scratch_addr
                        + Int64(row) * Int64(4096)
                        + (Int64(is_w1) * Int64(_EXPERTS) + Int64(exp_idx)) * Int64(4)
                    )
                    st_global_f32(dst, val)


class _DualRouterProjWarpSpec:
    """Warp-specialized 3-stage 2-pass FP16 dual projection with zero-stash 8-chunk K64-TwoSum."""

    def __init__(
        self,
        *,
        tile_m: int = 128,
        tile_n_exp: int = 32,
        warp_m: int = 4,
        warp_n: int = 2,
        prod_warps: int = 4,
        stages: int = 3,
        cons_regs: int = 232,
        prod_regs: int = 40,
        use_setmaxnreg: bool = False,
        min_blocks_per_mp: int = 1,
        lean_prod: bool = False,
        low_reg_cons: bool = False,
        use_pdl: bool = True,
    ):
        self.tile_m = int(tile_m)
        self.tile_n_exp = int(tile_n_exp)
        self.bn = 2 * self.tile_n_exp
        self.warp_m = int(warp_m)
        self.warp_n = int(warp_n)
        self.cons_warps = self.warp_m * self.warp_n
        self.prod_warps = int(prod_warps)
        self.cons_threads = self.cons_warps * 32
        self.prod_threads = self.prod_warps * 32
        self.threads = self.cons_threads + self.prod_threads
        self.stages = int(stages)
        self.cons_regs = int(cons_regs)
        self.prod_regs = int(prod_regs)
        self.use_setmaxnreg = bool(use_setmaxnreg)
        self.min_blocks_per_mp = int(min_blocks_per_mp)
        self.lean_prod = bool(lean_prod)
        self.low_reg_cons = bool(low_reg_cons)
        self.use_pdl = bool(use_pdl)

        if self.use_setmaxnreg:
            assert self.cons_threads % 128 == 0 and self.prod_threads % 128 == 0
            cta_reg_pool = self.threads * ((65536 // (self.threads * self.min_blocks_per_mp)) // 8 * 8)
            assert self.cons_threads * self.cons_regs + self.prod_threads * self.prod_regs <= cta_reg_pool

        self.warp_rows = self.tile_m // self.warp_m
        self.warp_cols = self.bn // self.warp_n
        assert self.warp_rows % 16 == 0 and self.warp_cols % 16 == 0
        self.m_tiles = self.warp_rows // 16
        self.n_tiles = self.warp_cols // 8
        self.n_pairs = self.n_tiles // 2
        self.frags = self.m_tiles * self.n_tiles * 4

        self.sa_stage_bytes = self.tile_m * 128
        self.sb_pass_bytes = self.bn * 128
        self.sb_stage_bytes = 2 * self.sb_pass_bytes
        self.sa_total_bytes = self.stages * self.sa_stage_bytes
        self.sb_total_bytes = self.stages * self.sb_stage_bytes
        self.a_chunks = self.tile_m * 8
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
    def _launch(
        self,
        x: cute.Pointer,
        w0: cute.Pointer,
        w1: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        grid_n = _EXPERTS // self.tile_n_exp
        if const_expr(live_rows_ptr is None):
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
        else:
            self.kernel(
                Int64(x.toint()),
                Int64(w0.toint()),
                Int64(w1.toint()),
                Int64(scratch.toint()),
                rows,
                live_rows_ptr,
            ).launch(
                grid=(grid_n, grid_m, 1),
                block=(self.threads, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp,
                use_pdl=self.use_pdl,
                stream=stream,
            )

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
        self._launch(x, w0, w1, scratch, rows, stream)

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
        u0: Uint32, u1: Uint32, u2: Uint32, u3: Uint32,
        u4: Uint32, u5: Uint32, u6: Uint32, u7: Uint32,
    ):
        ch = Int32(q * self.prod_threads) + ptid
        if ch < Int32(self.w_chunks_8):
            n = ch >> Int32(3)
            c = ch & Int32(7)
            swz_c = c ^ (n & Int32(7))
            (p0a, p0b, p0c, p0d), (p1a, p1b, p1c, p1d) = _split_f32x8_to_2x_f16x8(u0, u1, u2, u3, u4, u5, u6, u7)
            b_off = n * Int32(128) + swz_c * Int32(16)
            st_shared_v4_u32(sb_st + b_off, p0a, p0b, p0c, p0d)
            st_shared_v4_u32(sb_st + Int32(self.sb_pass_bytes) + b_off, p1a, p1b, p1c, p1d)

    @cute.jit
    def _ld_a_raw_mt(self, sa_warp: Int32, step: int, mt: int, xa: cute.Tensor, mat: Int32, mrow: Int32):
        c_a = Int32(2 * step) + (mat >> Int32(1))
        arow = Int32(mt * 16) + Int32(8) * (mat & Int32(1)) + mrow
        swz_c = c_a ^ (mrow & Int32(7))
        u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(sa_warp + arow * Int32(128) + swz_c * Int32(16))
        xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3] = u0, u1, u2, u3

    @cute.jit
    def _cvt_a_all(self, xa: cute.Tensor):
        for mt in cutlass.range_constexpr(self.m_tiles):
            xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3] = _bf16x8_to_f16x8(
                xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3]
            )

    @cute.jit
    def _ld_b_pair(self, sb_warp: Int32, step: int, p_idx: int, np: int, xb: cute.Tensor, mat: Int32, mrow: Int32):
        c_b = Int32(2 * step) + (mat & Int32(1))
        pass_base = sb_warp + Int32(p_idx * self.sb_pass_bytes)
        swz_c = c_b ^ (mrow & Int32(7))
        brow = Int32(np * 16) + Int32(8) * (mat >> Int32(1)) + mrow
        u0, u1, u2, u3 = ldmatrix_m8n8x4_b16(pass_base + brow * Int32(128) + swz_c * Int32(16))
        xb[0], xb[1], xb[2], xb[3] = u0, u1, u2, u3

    @cute.jit
    def _mma_pair(self, acc: cute.Tensor, xa: cute.Tensor, xb: cute.Tensor, np: int, is_zero: bool = False):
        b00, b01, b10, b11 = xb[0], xb[1], xb[2], xb[3]
        for mt in cutlass.range_constexpr(self.m_tiles):
            x0, x1, x2, x3 = xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3]
            f0 = 4 * (mt * self.n_tiles + 2 * np)
            f1 = f0 + 4
            if const_expr(is_zero):
                acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3] = _f16_mma_m16n8k16_f32_zero(x0, x1, x2, x3, b00, b01)
                acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3] = _f16_mma_m16n8k16_f32_zero(x0, x1, x2, x3, b10, b11)
            else:
                acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3] = _f16_mma_m16n8k16_f32(
                    acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3], x0, x1, x2, x3, b00, b01
                )
                acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3] = _f16_mma_m16n8k16_f32(
                    acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3], x0, x1, x2, x3, b10, b11
                )

    @cute.jit
    def _mma_pair_and_ld_a(
        self,
        acc: cute.Tensor,
        xa: cute.Tensor,
        xb: cute.Tensor,
        np: int,
        sa_warp: Int32,
        step: int,
        mat: Int32,
        mrow: Int32,
    ):
        b00, b01, b10, b11 = xb[0], xb[1], xb[2], xb[3]
        for mt in cutlass.range_constexpr(self.m_tiles):
            x0, x1, x2, x3 = xa[4 * mt + 0], xa[4 * mt + 1], xa[4 * mt + 2], xa[4 * mt + 3]
            f0 = 4 * (mt * self.n_tiles + 2 * np)
            f1 = f0 + 4
            acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3] = _f16_mma_m16n8k16_f32(
                acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3], x0, x1, x2, x3, b00, b01
            )
            acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3] = _f16_mma_m16n8k16_f32(
                acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3], x0, x1, x2, x3, b10, b11
            )
            if const_expr(step < 3):
                self._ld_a_raw_mt(sa_warp, step + 1, mt, xa, mat, mrow)
        if const_expr(step < 3):
            self._cvt_a_all(xa)

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,
        w0_addr: Int64,
        w1_addr: Int64,
        scratch_addr: Int64,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if const_expr(live_rows_ptr is not None):
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if Int32(cute.arch.block_idx()[1]) * Int32(self.tile_m) >= load_live_rows(rows, live_rows_ptr):
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                exit_thread()

        tidx = Int32(cute.arch.thread_idx()[0])
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        mbar_ptr = storage.mbar.data_ptr()
        sa_base = shared_ptr_to_u32(storage.sA.data_ptr())
        sb_base = shared_ptr_to_u32(storage.sB.data_ptr())

        if tidx == Int32(0):
            for s in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_ptr + s, Int32(self.prod_threads))
                cute.arch.mbarrier_init(mbar_ptr + (self.stages + s), Int32(self.cons_threads))
            cute.arch.mbarrier_init_fence()

        m_tile_init = Int32(cute.arch.block_idx()[1])
        eff_rows_init = load_live_rows(rows, live_rows_ptr) if const_expr(live_rows_ptr is not None) else rows
        live_rows_init = eff_rows_init - m_tile_init * Int32(self.tile_m)
        if live_rows_init < Int32(self.tile_m):
            for q in cutlass.range_constexpr(_ceil_div(self.a_chunks, self.threads)):
                idx = tidx + Int32(q * self.threads)
                if idx < Int32(self.a_chunks):
                    row = idx >> Int32(3)
                    if row >= live_rows_init:
                        chunk = idx & Int32(7)
                        swz_c = chunk ^ (row & Int32(7))
                        off = row * Int32(128) + swz_c * Int32(16)
                        for s in cutlass.range_constexpr(self.stages):
                            st_shared_v4_u32(
                                sa_base + Int32(s * self.sa_stage_bytes) + off,
                                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                            )

        cute.arch.sync_threads()

        if const_expr(self.use_pdl and live_rows_ptr is None):
            # Order dynamic activation x loads strictly after any preceding PDL kernel.
            cute.arch.griddepcontrol_wait()

        if tidx >= Int32(self.cons_threads):
            if const_expr(self.use_setmaxnreg):
                cute.arch.warpgroup_reg_dealloc(self.prod_regs)
            n_tile = Int32(cute.arch.block_idx()[0])
            m_tile = Int32(cute.arch.block_idx()[1])
            row0 = m_tile * Int32(self.tile_m)
            eff_rows_prod = load_live_rows(rows, live_rows_ptr) if const_expr(live_rows_ptr is not None) else rows
            live_rows = eff_rows_prod - row0
            if live_rows > Int32(self.tile_m):
                live_rows = Int32(self.tile_m)
            exp0 = n_tile * Int32(self.tile_n_exp)
            x_tile = x_addr + Int64(row0) * Int64(_HIDDEN * 2)
            w0_tile = w0_addr + Int64(exp0) * Int64(_HIDDEN * 4)
            w1_tile = w1_addr + Int64(exp0) * Int64(_HIDDEN * 4)

            ptid = tidx - Int32(self.cons_threads)
            a_iters = _ceil_div(self.a_chunks, self.prod_threads)
            w_iters = _ceil_div(self.w_chunks_8, self.prod_threads)

            st_p = Int32(0)
            empty_parity = Int32(1)
            for blk in cutlass.range(_TOTAL_BLKS, unroll=1):
                k_elem = Int64(blk) * Int64(64)
                if blk >= Int32(self.stages):
                    cute.arch.mbarrier_wait(mbar_ptr + Int32(self.stages) + st_p, empty_parity)
                sa_st = sa_base + st_p * Int32(self.sa_stage_bytes)
                sb_st = sb_base + st_p * Int32(self.sb_stage_bytes)
                if const_expr(self.lean_prod):
                    for q in cutlass.range(a_iters, unroll=1):
                        idx = ptid + q * Int32(self.prod_threads)
                        if idx < Int32(self.a_chunks):
                            row = idx >> Int32(3)
                            chunk = idx & Int32(7)
                            swz_c = chunk ^ (row & Int32(7))
                            dst = sa_st + row * Int32(128) + swz_c * Int32(16)
                            src = x_tile + Int64(row) * Int64(_HIDDEN * 2) + (k_elem + Int64(chunk * 8)) * Int64(2)
                            pred = Int32(1) if row < live_rows else Int32(0)
                            cp_async4_shared_global_pred(dst, src, pred)
                    cute.arch.cp_async_commit_group()
                    for q in cutlass.range(w_iters, unroll=1):
                        ch = q * Int32(self.prod_threads) + ptid
                        if ch < Int32(self.w_chunks_8):
                            n = ch >> Int32(3)
                            c = ch & Int32(7)
                            base = w0_tile + Int64(n) * Int64(_HIDDEN * 4) + (k_elem + Int64(c * 8)) * Int64(4)
                            if n >= Int32(self.tile_n_exp):
                                base = (
                                    w1_tile
                                    + Int64(n - Int32(self.tile_n_exp)) * Int64(_HIDDEN * 4)
                                    + (k_elem + Int64(c * 8)) * Int64(4)
                                )
                            u0, u1, u2, u3 = ld_global_nc_v4_u32(base)
                            u4, u5, u6, u7 = ld_global_nc_v4_u32(base + Int64(16))
                            (p0a, p0b, p0c, p0d), (p1a, p1b, p1c, p1d) = _split_f32x8_to_2x_f16x8(
                                u0, u1, u2, u3, u4, u5, u6, u7
                            )
                            swz_c = c ^ (n & Int32(7))
                            b_off = n * Int32(128) + swz_c * Int32(16)
                            st_shared_v4_u32(sb_st + b_off, p0a, p0b, p0c, p0d)
                            st_shared_v4_u32(sb_st + Int32(self.sb_pass_bytes) + b_off, p1a, p1b, p1c, p1d)
                else:
                    for q in cutlass.range_constexpr(a_iters):
                        idx = ptid + Int32(q * self.prod_threads)
                        if idx < Int32(self.a_chunks):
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
                            v0, v1, v2, v3, v4, v5, v6, v7 = (Uint32(0),) * 8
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
                cute.arch.mbarrier_arrive(mbar_ptr + st_p)
                st_p = st_p + Int32(1)
                if st_p == Int32(self.stages):
                    st_p = Int32(0)
                    empty_parity = empty_parity ^ Int32(1)
        else:
            if const_expr(self.use_setmaxnreg):
                cute.arch.warpgroup_reg_alloc(self.cons_regs)
            warp_id = tidx >> Int32(5)
            lane = tidx & Int32(31)
            wm = warp_id // Int32(self.warp_n)
            wn = warp_id % Int32(self.warp_n)
            mat = lane >> Int32(3)
            mrow = lane & Int32(7)
            sa_warp_base = sa_base + wm * Int32(self.warp_rows * 128)
            sb_warp_base = sb_base + wn * Int32(self.warp_cols * 128)

            tot_hi = cute.make_rmem_tensor((self.frags,), Float32)
            tot_lo = cute.make_rmem_tensor((self.frags,), Float32)
            c_hi = cute.make_rmem_tensor((self.frags,), Float32)
            c_lo = cute.make_rmem_tensor((self.frags,), Float32)
            seg0 = cute.make_rmem_tensor((self.frags,), Float32)
            a1 = cute.make_rmem_tensor((self.frags,), Float32)
            for i in cutlass.range_constexpr(self.frags):
                tot_hi[i] = Float32(0.0)
                tot_lo[i] = Float32(0.0)

            xa = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
            xb_a = cute.make_rmem_tensor((4,), Uint32)
            xb_b = cute.make_rmem_tensor((4,), Uint32)

            st_k = Int32(0)
            full_parity = Int32(0)
            for chunk_s in cutlass.range(_K_CHUNKS, unroll=1):
                for i in cutlass.range_constexpr(self.frags):
                    c_hi[i] = Float32(0.0)
                    c_lo[i] = Float32(0.0)
                    a1[i] = Float32(0.0)

                for local_k in cutlass.range(_BLKS_PER_CHUNK, unroll=1):
                    cute.arch.mbarrier_wait(mbar_ptr + st_k, full_parity)
                    sa_cur = sa_warp_base + st_k * Int32(self.sa_stage_bytes)
                    sb_cur = sb_warp_base + st_k * Int32(self.sb_stage_bytes)
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        self._ld_a_raw_mt(sa_cur, 0, mt, xa, mat, mrow)
                    self._ld_b_pair(sb_cur, 0, 0, 0, xb_a, mat, mrow)
                    self._cvt_a_all(xa)

                    if const_expr(self.n_pairs == 1):
                        for step in cutlass.range_constexpr(4):
                            self._ld_b_pair(sb_cur, step, 1, 0, xb_b, mat, mrow)
                            self._mma_pair(seg0, xa, xb_a, 0, is_zero=(step == 0))
                            if const_expr(step < 3):
                                self._ld_b_pair(sb_cur, step + 1, 0, 0, xb_a, mat, mrow)
                            self._mma_pair_and_ld_a(a1, xa, xb_b, 0, sa_cur, step, mat, mrow)
                    elif const_expr(self.low_reg_cons):
                        for step in cutlass.range_constexpr(4):
                            if const_expr(step > 0):
                                for mt in cutlass.range_constexpr(self.m_tiles):
                                    self._ld_a_raw_mt(sa_cur, step, mt, xa, mat, mrow)
                                self._cvt_a_all(xa)
                                self._ld_b_pair(sb_cur, step, 0, 0, xb_a, mat, mrow)
                            self._ld_b_pair(sb_cur, step, 0, 1, xb_b, mat, mrow)
                            self._mma_pair(seg0, xa, xb_a, 0, is_zero=(step == 0))
                            self._ld_b_pair(sb_cur, step, 1, 0, xb_a, mat, mrow)
                            self._mma_pair(seg0, xa, xb_b, 1, is_zero=(step == 0))
                            self._ld_b_pair(sb_cur, step, 1, 1, xb_b, mat, mrow)
                            self._mma_pair(a1, xa, xb_a, 0, is_zero=False)
                            self._mma_pair(a1, xa, xb_b, 1, is_zero=False)
                    else:
                        for step in cutlass.range_constexpr(4):
                            self._ld_b_pair(sb_cur, step, 0, 1, xb_b, mat, mrow)
                            self._mma_pair(seg0, xa, xb_a, 0, is_zero=(step == 0))
                            self._ld_b_pair(sb_cur, step, 1, 0, xb_a, mat, mrow)
                            self._mma_pair(seg0, xa, xb_b, 1, is_zero=(step == 0))
                            self._ld_b_pair(sb_cur, step, 1, 1, xb_b, mat, mrow)
                            self._mma_pair(a1, xa, xb_a, 0, is_zero=False)
                            if const_expr(step < 3):
                                self._ld_b_pair(sb_cur, step + 1, 0, 0, xb_a, mat, mrow)
                            self._mma_pair_and_ld_a(a1, xa, xb_b, 1, sa_cur, step, mat, mrow)

                    cute.arch.mbarrier_arrive(mbar_ptr + Int32(self.stages) + st_k)

                    for pi in cutlass.range_constexpr(self.frags // 2):
                        i = 2 * pi
                        c_hi[i], c_hi[i + 1], c_lo[i], c_lo[i + 1] = _two_sum_accum_f32x2(
                            c_hi[i], c_hi[i + 1], c_lo[i], c_lo[i + 1], seg0[i], seg0[i + 1]
                        )

                    st_k = st_k + Int32(1)
                    if st_k == Int32(self.stages):
                        st_k = Int32(0)
                        full_parity = full_parity ^ Int32(1)

                for i in cutlass.range_constexpr(self.frags):
                    c_lo[i] = _fma_rn_f32(a1[i], Float32(1.0 / 2048.0), c_lo[i])

                for pi in cutlass.range_constexpr(self.frags // 2):
                    i = 2 * pi
                    hi0, hi1, e0, e1 = _two_sum_f32x2(tot_hi[i], tot_hi[i + 1], c_hi[i], c_hi[i + 1])
                    tot_hi[i], tot_hi[i + 1] = hi0, hi1
                    t0, t1 = _add_rn_f32x2(tot_lo[i], tot_lo[i + 1], e0, e1)
                    tot_lo[i], tot_lo[i + 1] = _add_rn_f32x2(t0, t1, c_lo[i], c_lo[i + 1])

            n_tile_ep = Int32(cute.arch.block_idx()[0])
            m_tile_ep = Int32(cute.arch.block_idx()[1])
            eff_rows_ep = load_live_rows(rows, live_rows_ptr) if const_expr(live_rows_ptr is not None) else rows
            row0_ep = m_tile_ep * Int32(self.tile_m)
            exp0_ep = n_tile_ep * Int32(self.tile_n_exp)
            tidx_ep = Int32(cute.arch.thread_idx()[0])
            warp_ep = tidx_ep >> Int32(5)
            lane_ep = tidx_ep & Int32(31)
            wm_ep = warp_ep // Int32(self.warp_n)
            wn_ep = warp_ep % Int32(self.warp_n)
            g = lane_ep >> Int32(2)
            j = lane_ep & Int32(3)
            for mt in cutlass.range_constexpr(self.m_tiles):
                r0 = row0_ep + wm_ep * Int32(self.warp_rows) + Int32(mt * 16) + g
                r1 = r0 + Int32(8)
                for nt in cutlass.range_constexpr(self.n_tiles):
                    f = 4 * (mt * self.n_tiles + nt)
                    v0, v1 = _add_rn_f32x2(tot_hi[f + 0], tot_hi[f + 1], tot_lo[f + 0], tot_lo[f + 1])
                    v2, v3 = _add_rn_f32x2(tot_hi[f + 2], tot_hi[f + 3], tot_lo[f + 2], tot_lo[f + 3])
                    col_local = wn_ep * Int32(self.warp_cols) + Int32(nt * 8) + j * Int32(2)
                    is_w1 = col_local // Int32(self.tile_n_exp)
                    exp_idx = exp0_ep + (col_local % Int32(self.tile_n_exp))
                    off_c = (Int64(is_w1) * Int64(_EXPERTS) + Int64(exp_idx)) * Int64(4)
                    if r0 < eff_rows_ep:
                        st_global_v2_f32(scratch_addr + Int64(r0) * Int64(4096) + off_c, v0, v1)
                    if r1 < eff_rows_ep:
                        st_global_v2_f32(scratch_addr + Int64(r1) * Int64(4096) + off_c, v2, v3)

        if const_expr(self.use_pdl):
            # All warps (both producer and consumer) must execute launch_dependents per PTX PDL contract.
            cute.arch.griddepcontrol_launch_dependents()


class _DualRouterSelect:
    """PDL-overlapped exact TwoSum(raw, bias) hardware redux.sync top-10 selector (4, 8, or 16 warps)."""

    def __init__(self, *, warps: int = 8, use_pdl: bool = True):
        assert warps in (4, 8, 16)
        self.warps = int(warps)
        self.threads = self.warps * 32
        self.per_thr = _EXPERTS // self.threads
        self.slots = self.warps * _TOPK
        self.use_pdl = bool(use_pdl)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "c_hi": cute.struct.Align[cute.struct.MemRange[Uint32, self.slots], 16],
            "c_lo": cute.struct.Align[cute.struct.MemRange[Uint32, self.slots], 16],
            "c_id": cute.struct.Align[cute.struct.MemRange[Int32, self.slots], 16],
            "c_raw": cute.struct.Align[cute.struct.MemRange[Float32, self.slots], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
        self,
        scratch: cute.Pointer,
        bias: cute.Pointer,
        scale: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if const_expr(live_rows_ptr is None):
            self.kernel(
                Int64(scratch.toint()),
                Int64(bias.toint()),
                Int64(scale.toint()),
                Int64(ids.toint()),
                Int64(weights.toint()),
            ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), use_pdl=self.use_pdl, stream=stream)
        else:
            self.kernel(
                Int64(scratch.toint()),
                Int64(bias.toint()),
                Int64(scale.toint()),
                Int64(ids.toint()),
                Int64(weights.toint()),
                rows,
                live_rows_ptr,
            ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), use_pdl=self.use_pdl, stream=stream)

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
        self._launch(scratch, bias, scale, ids, weights, rows, stream)

    @cute.kernel
    def kernel(
        self,
        scratch_addr: Int64,
        bias_addr: Int64,
        scale_addr: Int64,
        ids_addr: Int64,
        weights_addr: Int64,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row = Int64(cute.arch.block_idx()[0])
        if const_expr(live_rows_ptr is not None):
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        c_hi = storage.c_hi.get_tensor(cute.make_layout((self.slots,)))
        c_lo = storage.c_lo.get_tensor(cute.make_layout((self.slots,)))
        c_id = storage.c_id.get_tensor(cute.make_layout((self.slots,)))
        c_raw = storage.c_raw.get_tensor(cute.make_layout((self.slots,)))

        row_base = scratch_addr + row * Int64(4096)

        if const_expr(self.per_thr == 1):
            off4 = Int64(tidx) * Int64(4)
            if tidx < Int32(16):
                _prefetch_global_l1(scale_addr + Int64(tidx) * Int64(128))
            b0 = _ld_global_nc_f32(bias_addr + off4)
            if const_expr(self.use_pdl and live_rows_ptr is None):
                cute.arch.griddepcontrol_wait()
            l0_0 = _ld_global_f32(row_base + off4)
            l1_0 = _ld_global_f32(row_base + Int64(2048) + off4)
            r0 = _add_rn_f32(_sigmoid_exact(l0_0), _sigmoid_exact(l1_0))
            sh0, sl0 = _two_sum_f32(r0, b0)
            h0, lo0 = _f32_to_ordered_u32(sh0), _f32_to_ordered_u32(sl0)

            for k in cutlass.range_constexpr(_TOPK):
                max_h = _redux_max_u32(h0)
                ballot = _ballot_eq_u32(h0, max_h)
                if (ballot & (ballot - Uint32(1))) != Uint32(0):
                    cand_l = lo0 if h0 == max_h else Uint32(0)
                    max_l = _redux_max_u32(cand_l)
                    ballot = _ballot_eq2_u32(h0, max_h, lo0, max_l)
                win_lane = _ctz_u32(ballot)
                if lane == win_lane:
                    slot = warp * Int32(_TOPK) + Int32(k)
                    c_hi[slot] = h0
                    c_lo[slot] = lo0
                    c_id[slot] = tidx
                    c_raw[slot] = r0
                    h0 = Uint32(0)
                    lo0 = Uint32(0)
        elif const_expr(self.per_thr == 2):
            off8 = Int64(tidx) * Int64(8)
            if tidx < Int32(16):
                _prefetch_global_l1(scale_addr + Int64(tidx) * Int64(128))
            b0, b1 = _ld_global_nc_v2_f32(bias_addr + off8)
            if const_expr(self.use_pdl and live_rows_ptr is None):
                cute.arch.griddepcontrol_wait()
            l0_0, l0_1 = _ld_global_v2_f32(row_base + off8)
            l1_0, l1_1 = _ld_global_v2_f32(row_base + Int64(2048) + off8)
            r0 = _add_rn_f32(_sigmoid_exact(l0_0), _sigmoid_exact(l1_0))
            r1 = _add_rn_f32(_sigmoid_exact(l0_1), _sigmoid_exact(l1_1))
            sh0, sh1, sl0, sl1 = _two_sum_f32x2(r0, r1, b0, b1)
            h0, lo0 = _f32_to_ordered_u32(sh0), _f32_to_ordered_u32(sl0)
            h1, lo1 = _f32_to_ordered_u32(sh1), _f32_to_ordered_u32(sl1)

            e_base = tidx * Int32(2)
            for k in cutlass.range_constexpr(_TOPK):
                best_h = _max_u32(h0, h1)
                max_h = _redux_max_u32(best_h)
                ballot = _ballot_eq_u32(best_h, max_h)
                if (ballot & (ballot - Uint32(1))) != Uint32(0):
                    lane_lo = Uint32(0)
                    if h0 == max_h:
                        lane_lo = _max_u32(lane_lo, lo0)
                    if h1 == max_h:
                        lane_lo = _max_u32(lane_lo, lo1)
                    max_lo = _redux_max_u32(lane_lo)
                    ballot = _ballot_eq2_u32(best_h, max_h, lane_lo, max_lo)
                win_lane = _ctz_u32(ballot)
                if lane == win_lane:
                    pick1 = (h1 == max_h) & ((h0 != max_h) | (lo1 > lo0))
                    slot = warp * Int32(_TOPK) + Int32(k)
                    c_hi[slot] = max_h
                    if pick1:
                        c_lo[slot] = lo1
                        c_id[slot] = e_base + Int32(1)
                        c_raw[slot] = r1
                        h1 = Uint32(0)
                        lo1 = Uint32(0)
                    else:
                        c_lo[slot] = lo0
                        c_id[slot] = e_base
                        c_raw[slot] = r0
                        h0 = Uint32(0)
                        lo0 = Uint32(0)
        else:
            off16 = Int64(tidx) * Int64(16)
            if tidx < Int32(16):
                _prefetch_global_l1(scale_addr + Int64(tidx) * Int64(128))
            b0, b1, b2, b3 = _ld_global_nc_v4_f32(bias_addr + off16)
            if const_expr(self.use_pdl and live_rows_ptr is None):
                cute.arch.griddepcontrol_wait()
            l0_0, l0_1, l0_2, l0_3 = _ld_global_v4_f32(row_base + off16)
            l1_0, l1_1, l1_2, l1_3 = _ld_global_v4_f32(row_base + Int64(2048) + off16)
            r0 = _add_rn_f32(_sigmoid_exact(l0_0), _sigmoid_exact(l1_0))
            r1 = _add_rn_f32(_sigmoid_exact(l0_1), _sigmoid_exact(l1_1))
            r2 = _add_rn_f32(_sigmoid_exact(l0_2), _sigmoid_exact(l1_2))
            r3 = _add_rn_f32(_sigmoid_exact(l0_3), _sigmoid_exact(l1_3))
            sh0, sh1, sl0, sl1 = _two_sum_f32x2(r0, r1, b0, b1)
            sh2, sh3, sl2, sl3 = _two_sum_f32x2(r2, r3, b2, b3)
            h0, lo0 = _f32_to_ordered_u32(sh0), _f32_to_ordered_u32(sl0)
            h1, lo1 = _f32_to_ordered_u32(sh1), _f32_to_ordered_u32(sl1)
            h2, lo2 = _f32_to_ordered_u32(sh2), _f32_to_ordered_u32(sl2)
            h3, lo3 = _f32_to_ordered_u32(sh3), _f32_to_ordered_u32(sl3)

            e_base = tidx * Int32(4)
            for k in cutlass.range_constexpr(_TOPK):
                best_h = _max_u32(_max_u32(h0, h1), _max_u32(h2, h3))
                max_h = _redux_max_u32(best_h)
                ballot = _ballot_eq_u32(best_h, max_h)
                if (ballot & (ballot - Uint32(1))) != Uint32(0):
                    lane_lo = Uint32(0)
                    if h0 == max_h:
                        lane_lo = _max_u32(lane_lo, lo0)
                    if h1 == max_h:
                        lane_lo = _max_u32(lane_lo, lo1)
                    if h2 == max_h:
                        lane_lo = _max_u32(lane_lo, lo2)
                    if h3 == max_h:
                        lane_lo = _max_u32(lane_lo, lo3)
                    max_lo = _redux_max_u32(lane_lo)
                    ballot = _ballot_eq2_u32(best_h, max_h, lane_lo, max_lo)
                win_lane = _ctz_u32(ballot)
                if lane == win_lane:
                    has_win = Int32(0)
                    win_sub = Int32(0)
                    win_lo = Uint32(0)
                    if h0 == max_h:
                        has_win = Int32(1)
                        win_lo = lo0
                        win_sub = Int32(0)
                    if (h1 == max_h) & ((has_win == Int32(0)) | (lo1 > win_lo)):
                        has_win = Int32(1)
                        win_lo = lo1
                        win_sub = Int32(1)
                    if (h2 == max_h) & ((has_win == Int32(0)) | (lo2 > win_lo)):
                        has_win = Int32(1)
                        win_lo = lo2
                        win_sub = Int32(2)
                    if (h3 == max_h) & ((has_win == Int32(0)) | (lo3 > win_lo)):
                        win_lo = lo3
                        win_sub = Int32(3)
                    win_raw = r0
                    if win_sub == Int32(0):
                        h0 = Uint32(0)
                        lo0 = Uint32(0)
                    elif win_sub == Int32(1):
                        win_raw = r1
                        h1 = Uint32(0)
                        lo1 = Uint32(0)
                    elif win_sub == Int32(2):
                        win_raw = r2
                        h2 = Uint32(0)
                        lo2 = Uint32(0)
                    else:
                        win_raw = r3
                        h3 = Uint32(0)
                        lo3 = Uint32(0)
                    slot = warp * Int32(_TOPK) + Int32(k)
                    c_hi[slot] = max_h
                    c_lo[slot] = win_lo
                    c_id[slot] = e_base + win_sub
                    c_raw[slot] = win_raw

        cute.arch.sync_threads()

        if warp == Int32(0):
            pos = lane * Int32(_TOPK)
            head_h = Uint32(0)
            head_l = Uint32(0)
            if lane < Int32(self.warps):
                head_h = Uint32(c_hi[pos])
                head_l = Uint32(c_lo[pos])

            denom = Float32(0.0)
            my_id = Int32(0)
            my_raw = Float32(0.0)
            for k in cutlass.range_constexpr(_TOPK):
                max_h = _redux_max_u32(head_h)
                ballot = _ballot_eq_u32(head_h, max_h)
                if (ballot & (ballot - Uint32(1))) != Uint32(0):
                    cand_l = head_l if head_h == max_h else Uint32(0)
                    max_l = _redux_max_u32(cand_l)
                    ballot = _ballot_eq2_u32(head_h, max_h, head_l, max_l)
                owner = _ctz_u32(ballot)
                win_pos = Int32(cute.arch.shuffle_sync(pos, offset=owner))
                if const_expr(k < _TOPK - 1):
                    if lane == owner:
                        pos = pos + Int32(1)
                        head_h = Uint32(c_hi[pos])
                        head_l = Uint32(c_lo[pos])
                w_raw = Float32(c_raw[win_pos])
                denom = denom + w_raw
                if lane == Int32(k):
                    my_id = Int32(c_id[win_pos])
                    my_raw = w_raw

            if lane < Int32(_TOPK):
                my_scale = _ld_global_nc_f32(scale_addr + Int64(my_id) * Int64(4))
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
        self.small_8 = _DualRouterProjSmall(tile_m=8, tile_n_exp=4, warps=8, stages=2, min_blocks_per_mp=2, use_pdl=True)
        self.small_16 = _DualRouterProjSmall(tile_m=16, tile_n_exp=4, warps=8, stages=2, min_blocks_per_mp=1, use_pdl=True)
        self.small_32 = _DualRouterProjSmall(tile_m=16, tile_n_exp=8, warps=8, stages=2, min_blocks_per_mp=1, use_pdl=True)
        self.small_64 = _DualRouterProjSmall(tile_m=32, tile_n_exp=8, warps=4, stages=2, min_blocks_per_mp=1, use_pdl=True)
        self.small_80 = _DualRouterProjSmall(tile_m=16, tile_n_exp=16, warps=4, stages=2, min_blocks_per_mp=1, use_pdl=True)
        self.ws_128 = _DualRouterProjWarpSpec(
            tile_m=32,
            tile_n_exp=16,
            warp_m=2,
            warp_n=2,
            prod_warps=4,
            stages=3,
            min_blocks_per_mp=2,
            use_pdl=True,
        )
        self.ws_256 = _DualRouterProjWarpSpec(
            tile_m=64,
            tile_n_exp=16,
            warp_m=4,
            warp_n=1,
            prod_warps=4,
            stages=3,
            min_blocks_per_mp=2,
            use_pdl=True,
        )
        self.ws_512 = _DualRouterProjWarpSpec(
            tile_m=128,
            tile_n_exp=16,
            warp_m=4,
            warp_n=2,
            prod_warps=4,
            stages=3,
            min_blocks_per_mp=1,
            use_pdl=True,
        )
        self.ws_large = _DualRouterProjWarpSpec(
            tile_m=128,
            tile_n_exp=32,
            warp_m=4,
            warp_n=2,
            prod_warps=4,
            stages=3,
            cons_regs=232,
            prod_regs=40,
            use_setmaxnreg=True,
            min_blocks_per_mp=1,
            lean_prod=True,
            low_reg_cons=True,
            use_pdl=True,
        )
        self.select_16w = _DualRouterSelect(warps=16, use_pdl=True)
        self.select_8w = _DualRouterSelect(warps=8, use_pdl=True)
        self.select_4w = _DualRouterSelect(warps=4, use_pdl=True)

    @cute.jit
    def _launch(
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if rows <= Int32(8):
                self.small_8._launch(x, w0, w1, scratch, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(16):
                self.small_16._launch(x, w0, w1, scratch, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(32):
                self.small_32._launch(x, w0, w1, scratch, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(64):
                self.small_64._launch(x, w0, w1, scratch, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(80):
                self.small_80._launch(x, w0, w1, scratch, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(128):
                self.ws_128._launch(x, w0, w1, scratch, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(256):
                self.ws_256._launch(x, w0, w1, scratch, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(768):
                self.ws_512._launch(x, w0, w1, scratch, rows, stream, live_rows_ptr=live_rows_ptr)
            else:
                self.ws_large._launch(x, w0, w1, scratch, rows, stream, live_rows_ptr=live_rows_ptr)

            if rows <= Int32(16):
                self.select_16w._launch(scratch, bias, scale, ids, weights, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(2048):
                self.select_8w._launch(scratch, bias, scale, ids, weights, rows, stream, live_rows_ptr=live_rows_ptr)
            else:
                self.select_4w._launch(scratch, bias, scale, ids, weights, rows, stream, live_rows_ptr=live_rows_ptr)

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
        self._launch(x, w0, w1, bias, scale, ids, weights, scratch, rows, stream)


class _DualRouterLive:
    def __init__(self, inner: _DualRouter):
        self.inner = inner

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
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            x, w0, w1, bias, scale, ids, weights, scratch, rows, stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_ernie55_router_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _DualRouter()
    launch = _DualRouterLive(inner) if live_rows else inner
    operands = with_live_rows((
        Operand("x", torch.bfloat16, "[rows,4096]"),
        Operand("w0", torch.float32, "[512,4096]"),
        Operand("w1", torch.float32, "[512,4096]"),
        Operand("bias", torch.float32, "[512]"),
        Operand("scale", torch.float32, "[512]"),
        Operand("ids", torch.int32, "[rows,10]", "out", align=4),
        Operand("weights", torch.float32, "[rows,10]", "out", align=4),
        Operand("scratch", torch.float32, "[2,rows,512]", "scratch"),
    ), live_rows)
    return compile_program(
        launch,
        name="ernie55_router",
        operands=operands,
        scalars=(Scalar("rows"),),
        key=() + (("live_rows",) if live_rows else ()),
        geometry=dict(experts=_EXPERTS, topk=_TOPK, **({"live_rows": True} if live_rows else {})),
        scratch={"scratch": lambda rows: 4096 * rows},
        doc=__doc__,
    )
