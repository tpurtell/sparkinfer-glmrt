"""High-roofline SM120 MUL1 dense decode engine for DeepSeek-V4.1 (K=3/4/5/6).

Unified zero-spill AOT engine featuring:
1. Direct FP32-magic MUL1 byte-sum decode straight to ``bf16x2`` (eliminating
   intermediate FP16 conversions) across all four V4.1 bit-widths (K3/K4/K5/K6)
   and both ``sharded_side`` layouts, with single-base 64-bit weight addressing
   (``byte_off + 4`` for ``u1``) keeping every kernel at ``STACK=0, LOCAL=0, LDL/STL=0``.
2. Overlapped 16-byte L1-cached ``cp.async.ca.shared.global.L2::128B`` double-buffered
   ``x_rot`` staging (overlapping L1/L2 activation fetches with 64-MMA K128 compute
   while sharing ``x_rot`` in L1 across resident CTAs on each SM).
3. Specialized single-K128 split fast path (``k128_per_split == 1``, 1-stage SMEM,
   0 outer loop overhead) for high-launch-count skinny shapes (``v41_o_a_slice_k5``
   320x/step, ``v41_kv``, ``v41_shared_gate_up_tp2``, ``v41_indexer_q_b``).
4. Software-pipelined ``ldmatrix.m8n8.{x2,x4}`` + dual-depth weight prefetch +
   20-FFMA Sylvester H128 with folded ``1/sqrt(128)`` + deterministic ``G``-warp
   canonical FP32 tree reduction (fused last-CTA for ``m=1``, parallel ``kernel_reduce_egress_gw``
   for ``m >= 2``) — 100% bit-identical across ``m = 1..64`` and arbitrary ``cta_limit``.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    f16x2_to_f32x2,
    ld_global_nc_v2_u32,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v4_f32,
    weight_stream_policy,
)
from b12x._lib.live_rows import exit_thread, load_live_rows
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from b12x.integration.cuteafd.pointwise import _mul
from b12x.moe._shared.kernels.trellis_ring import trellis256_lane_geom_bits

from ._fitq_decode import _ld_l2_u32_off_pf
from ._native import add_rn_f32, st_shared_v2_f32_offset


_MUL1_MULT = 0x83DCD12D
_MUL1_MAGIC_F32 = 0x4B000000
_MUL1_INV_F32_HEX = "0f3bddc000"
_MUL1_BIAS_F32_HEX = "0fc75dc374"
_INV_SQRT_128 = 0.08838834764831845


# ---------------------------------------------------------------------------
# Low-level PTX memory, ldmatrix, sync, atomic, H128, and MUL1 decode ops
# ---------------------------------------------------------------------------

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
def _pack_f32x2_to_bf16x2_rn(x0: Float32, x1: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x0).ir_value(loc=loc, ip=ip), Float32(x1).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_cg_16b_zero(
    smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None
) -> None:
    """16-byte L1-bypass ``cp.async.cg.L2::128B`` copy with hardware zero-fill."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_cg_16b(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None) -> None:
    """Unconditional 16-byte L1-bypass ``cp.async.cg.L2::128B`` copy."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global.L2::128B [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_commit_group(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_group_0(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_group 0;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldmatrix_x2(addr: Int32, *, loc=None, ip=None):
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
def _ldmatrix_x4(addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_v2_u32_off(addr: Int64, offset: cutlass.Constexpr, *, loc=None, ip=None):
    off = int(offset)
    addr_op = f"[$2 + {off}]" if off else "[$2]"
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        f"ld.global.nc.v2.u32 {{$0, $1}}, {addr_op};",
        "=r,=r,l",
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
def _ld_l1_u32_off_pf(
    addr: Int64, offset: cutlass.Constexpr, policy: Uint64, *, loc=None, ip=None
) -> Uint32:
    off = int(offset)
    addr_op = f"[$1 + {off}]" if off else "[$1]"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(policy).ir_value(loc=loc, ip=ip)],
            f"ld.global.nc.L2::cache_hint.L2::256B.u32 $0, {addr_op}, $2;",
            "=r,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_l2_u32_off_pf_pred(
    addr: Int64, offset: cutlass.Constexpr, policy: Uint64, pred: Int32, *, loc=None, ip=None
) -> Uint32:
    off = int(offset)
    addr_op = f"[$1 + {off}]" if off else "[$1]"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint64(policy).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; "
            "mov.u32 $0, 0; "
            "setp.ne.s32 p, $3, 0; "
            f"@p ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 $0, {addr_op}, $2; }}",
            "=&r,l,l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_l2_v2_off_pf_pred(
    addr: Int64, offset: cutlass.Constexpr, policy: Uint64, pred: Int32, *, loc=None, ip=None
):
    off = int(offset)
    addr_op = f"[$2 + {off}]" if off else "[$2]"
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(policy).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; "
        "mov.u32 $0, 0; mov.u32 $1, 0; "
        "setp.ne.s32 p, $4, 0; "
        f"@p ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {{$0, $1}}, {addr_op}, $3; }}",
        "=&r,=&r,l,l,r",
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
def _st_shared_v2_u32(addr: Int32, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.u32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_f32(addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_v4_f32(
    addr: Int32, v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_u32(addr: Int32, val: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_u32_sync(addr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_cg_v2_f32(addr: Int64, v0: Float32, v1: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _fence_and_atomic_add_u32(addr: Int64, inc: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(inc).ir_value(loc=loc, ip=ip)],
            "fence.acq_rel.gpu;\natom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_relaxed_u32(addr: Int64, val: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _had128_quad_fast(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32, lane: Int32
):
    """Unnormalized Sylvester H128 using 20 FFMA instead of 40 FADD + 20 SEL."""
    s0 = v0 + v1
    d0 = v0 - v1
    s1 = v2 + v3
    d1 = v2 - v3
    h0 = s0 + s1
    h1 = d0 + d1
    h2 = s0 - s1
    h3 = d0 - d1
    for i in cutlass.range_constexpr(5):
        st = 1 << i
        sgn = cutlass.select_((lane & Int32(st)) != Int32(0), Float32(-1.0), Float32(1.0))
        p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
        p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
        p2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
        p3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
        h0 = _fma_rn_f32(sgn, h0, p0)
        h1 = _fma_rn_f32(sgn, h1, p1)
        h2 = _fma_rn_f32(sgn, h2, p2)
        h3 = _fma_rn_f32(sgn, h3, p3)
    return h0, h1, h2, h3


def _mul1_quad_to_bf16x2_ptx(
    out_lo_pair: str, out_hi_pair: str,
    r0: str, r1: str, r2: str, r3: str,
) -> str:
    return "\n".join((
        f"mul.lo.u32 {r3}, {r3}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r3}, {r3}, ones, magic;",
        f"mul.lo.u32 {r2}, {r2}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r2}, {r2}, ones, magic;",
        f"mul.lo.u32 {r1}, {r1}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r1}, {r1}, ones, magic;",
        f"mul.lo.u32 {r0}, {r0}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r0}, {r0}, ones, magic;",
        f"mov.b32 f3, {r3}; mov.b32 f2, {r2}; mov.b32 f1, {r1}; mov.b32 f0, {r0};",
        f"fma.rn.f32 f3, f3, {_MUL1_INV_F32_HEX}, {_MUL1_BIAS_F32_HEX};",
        f"fma.rn.f32 f2, f2, {_MUL1_INV_F32_HEX}, {_MUL1_BIAS_F32_HEX};",
        f"fma.rn.f32 f1, f1, {_MUL1_INV_F32_HEX}, {_MUL1_BIAS_F32_HEX};",
        f"fma.rn.f32 f0, f0, {_MUL1_INV_F32_HEX}, {_MUL1_BIAS_F32_HEX};",
        f"cvt.rn.bf16x2.f32 {out_hi_pair}, f3, f2;",
        f"cvt.rn.bf16x2.f32 {out_lo_pair}, f1, f0;",
    ))


@dsl_user_op
def _decode_mul1_k3_to_bf16x2x4(u0, ia, ib, s2, *, loc=None, ip=None):
    asm = f"""{{
        .reg .b32 a, b, lo, hi, wb, t0, t1, t2, t3, ones, magic;
        .reg .f32 f0, f1, f2, f3;
        shfl.sync.idx.b32 a, $4, $5, 0x1f, 0xffffffff;
        shfl.sync.idx.b32 b, $4, $6, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, b, a, $7;
        shr.u32 hi, a, $7;
        shf.r.wrap.b32 wb, lo, hi, 12;
        mov.b32 ones, 0x01010101;
        mov.b32 magic, {_MUL1_MAGIC_F32:#x};
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 3; and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 6; and.b32 t1, t1, 0xffff;
        shr.u32 t0, lo, 9; and.b32 t0, t0, 0xffff;
        {_mul1_quad_to_bf16x2_ptx("$2", "$3", "t0", "t1", "t2", "t3")}
        and.b32 t3, wb, 0xffff;
        shr.u32 t2, wb, 3; and.b32 t2, t2, 0xffff;
        shr.u32 t1, wb, 6; and.b32 t1, t1, 0xffff;
        shr.u32 t0, wb, 9; and.b32 t0, t0, 0xffff;
        {_mul1_quad_to_bf16x2_ptx("$0", "$1", "t0", "t1", "t2", "t3")}
    }}"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Int32(ia).ir_value(loc=loc, ip=ip),
            Int32(ib).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=&r,=&r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _decode_mul1_k4_to_bf16x2x4(u0, prev_lane, *, loc=None, ip=None):
    asm = f"""{{
        .reg .b32 aw, s4, t4, t8, t0, t1, t2, t3, ones, magic;
        .reg .f32 f0, f1, f2, f3;
        shfl.sync.idx.b32 aw, $4, $5, 0x1f, 0xffffffff;
        mov.b32 ones, 0x01010101;
        mov.b32 magic, {_MUL1_MAGIC_F32:#x};
        shr.u32 s4, $4, 4;
        and.b32 t3, $4, 0xffff;
        and.b32 t2, s4, 0xffff;
        prmt.b32 t1, $4, 0, 0x4421;
        prmt.b32 t0, s4, 0, 0x4421;
        {_mul1_quad_to_bf16x2_ptx("$2", "$3", "t0", "t1", "t2", "t3")}
        prmt.b32 t3, $4, 0, 0x4432;
        shf.r.wrap.b32 t4, $4, aw, 20;
        shf.r.wrap.b32 t8, $4, aw, 24;
        and.b32 t2, t4, 0xffff;
        and.b32 t1, t8, 0xffff;
        prmt.b32 t0, t4, 0, 0x4421;
        {_mul1_quad_to_bf16x2_ptx("$0", "$1", "t0", "t1", "t2", "t3")}
    }}"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(u0).ir_value(loc=loc, ip=ip), Int32(prev_lane).ir_value(loc=loc, ip=ip)],
        asm,
        "=r,=r,=&r,=&r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _decode_mul1_k5_v1_to_bf16x2x4(u0, u1, prev_lane, shift, is_r0, *, loc=None, ip=None):
    asm = f"""{{
        .reg .pred p_r0;
        .reg .b32 src, wp, lo, hi, wb, t0, t1, t2, t3, ones, magic;
        .reg .f32 f0, f1, f2, f3;
        setp.ne.u32 p_r0, $8, 0;
        selp.b32 src, $4, $5, p_r0;
        shfl.sync.idx.b32 wp, src, $6, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, $5, $4, $7;
        mov.b32 ones, 0x01010101;
        mov.b32 magic, {_MUL1_MAGIC_F32:#x};
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 5;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 10; and.b32 t1, t1, 0xffff;
        shr.u32 t0, lo, 15; and.b32 t0, t0, 0xffff;
        {_mul1_quad_to_bf16x2_ptx("$2", "$3", "t0", "t1", "t2", "t3")}
        shf.r.wrap.b32 hi, $4, wp, $7;
        shf.r.wrap.b32 wb, lo, hi, 20;
        and.b32 t3, wb, 0xffff;
        shr.u32 t2, wb, 5;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, wb, 10; and.b32 t1, t1, 0xffff;
        shr.u32 t0, wb, 15; and.b32 t0, t0, 0xffff;
        {_mul1_quad_to_bf16x2_ptx("$0", "$1", "t0", "t1", "t2", "t3")}
    }}"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Int32(prev_lane).ir_value(loc=loc, ip=ip),
            Int32(shift).ir_value(loc=loc, ip=ip),
            Int32(is_r0).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=&r,=&r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _decode_mul1_k5_v2_to_bf16x2x4(
    u0, u1, idx_a, idx_b, prev_lane, shift, flags, *, loc=None, ip=None
):
    asm = f"""{{
        .reg .pred p_sel, p_q;
        .reg .b32 ev, od, w0, w1, src, wp, lo, hi, wb, t0, t1, t2, t3, ones, magic;
        .reg .f32 f0, f1, f2, f3;
        shfl.sync.idx.b32 ev, $4, $6, 0x1f, 0xffffffff;
        shfl.sync.idx.b32 od, $5, $7, 0x1f, 0xffffffff;
        and.b32 t0, $10, 1;
        setp.ne.u32 p_sel, t0, 0;
        setp.gt.u32 p_q, $10, 1;
        selp.b32 w0, od, ev, p_sel;
        selp.b32 w1, ev, od, p_sel;
        selp.b32 src, od, ev, p_q;
        shfl.sync.idx.b32 wp, src, $8, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, w1, w0, $9;
        mov.b32 ones, 0x01010101;
        mov.b32 magic, {_MUL1_MAGIC_F32:#x};
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 5;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 10; and.b32 t1, t1, 0xffff;
        shr.u32 t0, lo, 15; and.b32 t0, t0, 0xffff;
        {_mul1_quad_to_bf16x2_ptx("$2", "$3", "t0", "t1", "t2", "t3")}
        shf.r.wrap.b32 hi, w0, wp, $9;
        shf.r.wrap.b32 wb, lo, hi, 20;
        and.b32 t3, wb, 0xffff;
        shr.u32 t2, wb, 5;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, wb, 10; and.b32 t1, t1, 0xffff;
        shr.u32 t0, wb, 15; and.b32 t0, t0, 0xffff;
        {_mul1_quad_to_bf16x2_ptx("$0", "$1", "t0", "t1", "t2", "t3")}
    }}"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Int32(idx_a).ir_value(loc=loc, ip=ip),
            Int32(idx_b).ir_value(loc=loc, ip=ip),
            Int32(prev_lane).ir_value(loc=loc, ip=ip),
            Int32(shift).ir_value(loc=loc, ip=ip),
            Int32(flags).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=&r,=&r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _decode_mul1_k6_v2_to_bf16x2x4(
    u0, u1, idx_a, idx_b, prev_lane, shift, sel_flag, *, loc=None, ip=None
):
    asm = f"""{{
        .reg .pred p_sel;
        .reg .b32 ev, od, w0, w1, z0, lo, hi, t0, t1, t2, t3, ones, magic;
        .reg .f32 f0, f1, f2, f3;
        shfl.sync.idx.b32 ev, $4, $6, 0x1f, 0xffffffff;
        shfl.sync.idx.b32 od, $5, $7, 0x1f, 0xffffffff;
        setp.ne.u32 p_sel, $10, 0;
        selp.b32 w0, od, ev, p_sel;
        selp.b32 w1, ev, od, p_sel;
        shfl.sync.idx.b32 z0, w1, $8, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, w1, w0, $9;
        shf.r.wrap.b32 hi, w0, z0, $9;
        mov.b32 ones, 0x01010101;
        mov.b32 magic, {_MUL1_MAGIC_F32:#x};
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 6;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 12; and.b32 t1, t1, 0xffff;
        shf.r.wrap.b32 t0, lo, hi, 18; and.b32 t0, t0, 0xffff;
        {_mul1_quad_to_bf16x2_ptx("$2", "$3", "t0", "t1", "t2", "t3")}
        shf.r.wrap.b32 t3, lo, hi, 24; and.b32 t3, t3, 0xffff;
        shf.r.wrap.b32 t2, lo, hi, 30; and.b32 t2, t2, 0xffff;
        shr.u32 t1, hi, 4;  and.b32 t1, t1, 0xffff;
        shr.u32 t0, hi, 10; and.b32 t0, t0, 0xffff;
        {_mul1_quad_to_bf16x2_ptx("$0", "$1", "t0", "t1", "t2", "t3")}
    }}"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Int32(idx_a).ir_value(loc=loc, ip=ip),
            Int32(idx_b).ir_value(loc=loc, ip=ip),
            Int32(prev_lane).ir_value(loc=loc, ip=ip),
            Int32(shift).ir_value(loc=loc, ip=ip),
            Int32(sel_flag).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=&r,=&r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _decode_mul1_k6_v1_to_bf16x2x4(u0, u1, prev_lane, shift, *, loc=None, ip=None):
    asm = f"""{{
        .reg .b32 z0, lo, hi, t0, t1, t2, t3, ones, magic;
        .reg .f32 f0, f1, f2, f3;
        shfl.sync.idx.b32 z0, $5, $6, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, $5, $4, $7;
        shf.r.wrap.b32 hi, $4, z0, $7;
        mov.b32 ones, 0x01010101;
        mov.b32 magic, {_MUL1_MAGIC_F32:#x};
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 6;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 12; and.b32 t1, t1, 0xffff;
        shf.r.wrap.b32 t0, lo, hi, 18; and.b32 t0, t0, 0xffff;
        {_mul1_quad_to_bf16x2_ptx("$2", "$3", "t0", "t1", "t2", "t3")}
        shf.r.wrap.b32 t3, lo, hi, 24; and.b32 t3, t3, 0xffff;
        shf.r.wrap.b32 t2, lo, hi, 30; and.b32 t2, t2, 0xffff;
        shr.u32 t1, hi, 4;  and.b32 t1, t1, 0xffff;
        shr.u32 t0, hi, 10; and.b32 t0, t0, 0xffff;
        {_mul1_quad_to_bf16x2_ptx("$0", "$1", "t0", "t1", "t2", "t3")}
    }}"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Int32(prev_lane).ir_value(loc=loc, ip=ip),
            Int32(shift).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=&r,=&r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


# ---------------------------------------------------------------------------
# Shape -> Static Geometry Policy Helpers
# ---------------------------------------------------------------------------

def default_v41_splits(k: int, n: int, bits: int, side: int) -> int:
    k128 = k // 128
    n128 = n // 128
    if n128 >= 200:
        return 1
    best_s = 1
    for s in range(1, k128 + 1):
        if k128 % s == 0 and n128 * s <= 376:
            best_s = s
    return best_s


def canonical_reduce_groups(splits: int, min_warps: int = 8) -> int:
    if min_warps >= 8 and splits >= 16 and splits % 8 == 0:
        return 8
    candidates = (4, 5, 3, 2) if min_warps >= 5 else (4, 3, 2)
    for g in candidates:
        if splits >= g and splits % g == 0:
            return g
    return 1


def default_pre_rot_thresh(n: int) -> int:
    n128 = n // 128
    if n128 >= 400:
        return 2
    if n128 >= 40:
        return 8
    return 64


def default_par_red_thresh(n: int, splits: int) -> int:
    if splits <= 1:
        return 64
    n128 = n // 128
    if n128 <= 20:
        return 1
    if n128 <= 64:
        return 8
    return 64


def v41_fused_partial_floats(
    max_rows: int, n: int, splits: int, n_warps_lo: int = 8, n_warps_hi: int = 8
) -> int:
    if splits <= 1 and n_warps_lo == 8 and n_warps_hi == 8:
        return 1
    return (n // 128) * max_rows * splits * 128


def v41_fused_counter_ints(
    n: int, splits: int, n_warps_lo: int = 8, n_warps_hi: int = 8
) -> int:
    if splits <= 1 and n_warps_lo == 8 and n_warps_hi == 8:
        return 1
    return n // 128


def v41_fused_xrot_elems(max_rows: int, k: int, pre_rot_thresh: int) -> int:
    if pre_rot_thresh >= max_rows:
        return 1
    return max_rows * k


# ---------------------------------------------------------------------------
# Unified Fused SM120 MUL1 Decode Engine
# ---------------------------------------------------------------------------

class FusedMul1Decode:
    """Adaptive SM120 MUL1 dense decode engine (hybrid N64/N128, K=3/4/5/6)."""

    def __init__(
        self,
        *,
        k: int,
        n: int,
        bits: int,
        sharded_side: int = 1,
        output_dtype: str = "bf16",
        max_rows: int = 64,
        n_warps_lo: int = 8,
        n_warps_hi: int = 8,
        nw_switch: int = 0,
        splits: int | None = None,
        use_v2: bool | None = None,
        pre_rot_thresh: int | None = None,
        par_red_thresh: int | None = None,
    ):
        if k % 128 != 0 or n % 128 != 0:
            raise ValueError("FusedMul1Decode requires H128-aligned K and N")
        if bits not in (3, 4, 5, 6):
            raise ValueError(f"FusedMul1Decode supports bits in (3,4,5,6), got {bits}")
        if sharded_side not in (1, 2):
            raise ValueError(f"sharded_side must be 1 or 2, got {sharded_side}")
        if output_dtype not in ("bf16", "f32"):
            raise ValueError(f"output_dtype must be 'bf16' or 'f32', got {output_dtype!r}")
        if not (1 <= max_rows <= 64):
            raise ValueError(f"max_rows must be in 1..64, got {max_rows}")
        if n_warps_lo not in (4, 8) or n_warps_hi not in (4, 8):
            raise ValueError("n_warps_lo and n_warps_hi must be 4 or 8")

        self.k = int(k)
        self.n = int(n)
        self.bits = int(bits)
        self.input_units = int(sharded_side) == 2
        self.output_dtype = str(output_dtype)
        self.out_bf16 = self.output_dtype == "bf16"
        self.max_rows = int(max_rows)
        self.k128 = self.k // 128
        self.n128 = self.n // 128
        self.tile_bytes = 32 * self.bits
        self.k16_byte_stride = 8 * self.tile_bytes
        self.k128_step_bytes = (
            (self.n // 16 * 8) * self.tile_bytes
            if self.input_units
            else 64 * self.tile_bytes
        )

        self.n_warps_lo = int(n_warps_lo)
        self.n_warps_hi = int(n_warps_hi)
        self.nw_switch = int(nw_switch)

        chosen_splits = (
            default_v41_splits(self.k, self.n, self.bits, sharded_side)
            if splits is None
            else int(splits)
        )
        if chosen_splits < 1 or self.k128 % chosen_splits != 0:
            raise ValueError(f"splits={chosen_splits} must evenly divide K/128={self.k128}")
        self.splits = chosen_splits
        self.k128_per_split = self.k128 // self.splits
        min_nw = min(self.n_warps_lo, self.n_warps_hi) if self.nw_switch > 0 else self.n_warps_hi
        self.reduce_groups = canonical_reduce_groups(self.splits, min_nw) if self.splits > 1 else 1
        self.needs_u1 = self.bits in (5, 6)
        self.use_v2 = False if use_v2 is None else bool(use_v2)
        self.pre_rot_thresh = (
            default_pre_rot_thresh(self.n) if pre_rot_thresh is None else int(pre_rot_thresh)
        )
        self.par_red_thresh = (
            default_par_red_thresh(self.n, self.splits)
            if par_red_thresh is None
            else int(par_red_thresh)
        )

    @property
    def exact_row_cap(self) -> int:
        return self.max_rows

    def _nw_for_bucket(self, bucket_max: int) -> int:
        return self.n_warps_lo if bucket_max <= self.nw_switch else self.n_warps_hi

    def _min_blocks_for(self, n_warps: int, active: int) -> int:
        if n_warps == 4 and active <= 2:
            return 4
        return 2

    def _prefetch_k16_for(self, active: int) -> int:
        if active <= 1:
            return 8
        return 4

    def _storage(self, m_rows: int, stages: int, n_warps: int):
        class Storage:
            pass

        uses_partial = (self.splits > 1) or (n_warps == 4)
        if not uses_partial:
            min_epi = 16 * 132 if m_rows >= 16 else 8 * 132
        else:
            min_epi = n_warps * 132
        x_u32 = max(stages * 16 * (m_rows + 1) * 4, min_epi)
        Storage.__annotations__ = {
            "x": cute.struct.Align[cute.struct.MemRange[Uint32, x_u32], 16],
            "flag": cute.struct.Align[cute.struct.MemRange[Uint32, 4], 16],
        }
        return cute.struct(Storage)

    def _reduce_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[Float32, max(1, self.reduce_groups) * 132], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _lane_w_base(self, payload_ptr: Int64, lane: Int32) -> Int64:
        """Single 64-bit weight base pointer (u1 loads use constant ``byte_off + 4``)."""
        if cutlass.const_expr(self.bits == 3 or self.bits == 4):
            return payload_ptr + lane.to(Int64) * Int64(4)
        if cutlass.const_expr(self.use_v2):
            return payload_ptr + lane.to(Int64) * Int64(8)
        if cutlass.const_expr(self.bits == 5):
            return payload_ptr + ((lane + (lane >> Int32(2))) * Int32(4)).to(Int64)
        return payload_ptr + (((lane >> Int32(1)) * Int32(3) + (lane & Int32(1))) * Int32(4)).to(Int64)

    @cute.jit
    def _lane_consts(self, lane: Int32):
        prev_lane = (lane + Int32(31)) & Int32(31)
        if cutlass.const_expr(self.bits == 3):
            ia, ib, s2, _ = trellis256_lane_geom_bits(lane, 0, 8, 3)
            lane_pred = (lane < Int32(24)).to(Int32)
            return prev_lane, s2, lane_pred, ia, ib, Int32(0)
        if cutlass.const_expr(self.bits == 4):
            return prev_lane, Int32(0), Int32(1), Int32(0), Int32(0), Int32(0)
        if cutlass.const_expr(self.bits == 5):
            lane_r = lane & Int32(3)
            shift = (Int32(3) - lane_r) << Int32(3)
            lane_pred = (lane < Int32(20)).to(Int32)
            if cutlass.const_expr(self.use_v2):
                q = lane >> Int32(2)
                idx_mid = q * Int32(5) + lane_r
                idx_lo = idx_mid + Int32(1)
                sel_bit = idx_mid & Int32(1)
                q_odd = q & Int32(1)
                idx_a = cutlass.select_(sel_bit != Int32(0), idx_lo, idx_mid) >> Int32(1)
                idx_b = cutlass.select_(sel_bit != Int32(0), idx_mid, idx_lo) >> Int32(1)
                sel_flag = (q_odd << Int32(1)) | sel_bit
                return prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag
            sel_flag = (lane_r == Int32(0)).to(Int32)
            return prev_lane, shift, Int32(1), Int32(0), Int32(0), sel_flag
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        lane_pred = (lane < Int32(24)).to(Int32)
        if cutlass.const_expr(self.use_v2):
            k4 = lane >> Int32(2)
            r4 = lane & Int32(3)
            idx_a = k4 * Int32(3) + cutlass.select_(
                r4 == Int32(0), Int32(0), cutlass.select_(r4 == Int32(1), Int32(1), Int32(2))
            )
            idx_b = k4 * Int32(3) + cutlass.select_(
                r4 <= Int32(1), Int32(0), cutlass.select_(r4 == Int32(2), Int32(1), Int32(2))
            )
            sel_flag = (r4 == Int32(1) or r4 == Int32(2)).to(Int32)
            return prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag
        return prev_lane, shift, Int32(1), Int32(0), Int32(0), Int32(0)

    @cute.jit
    def _load_tile_words(
        self, w_kb: Int64, byte_off: cutlass.Constexpr, policy: Uint64, lane_pred: Int32
    ):
        if cutlass.const_expr(self.bits == 3):
            return _ld_l2_u32_off_pf_pred(w_kb, byte_off, policy, lane_pred), Uint32(0)
        if cutlass.const_expr(self.bits == 4):
            return _ld_l2_u32_off_pf(w_kb, byte_off, policy), Uint32(0)
        if cutlass.const_expr(self.use_v2):
            return _ld_l2_v2_off_pf_pred(w_kb, byte_off, policy, lane_pred)
        return (
            _ld_l1_u32_off_pf(w_kb, byte_off, policy),
            _ld_l1_u32_off_pf(w_kb, byte_off + 4, policy),
        )

    @cute.jit
    def _decode_bf16(
        self, u0: Uint32, u1: Uint32,
        prev_lane: Int32, shift: Int32, idx_a: Int32, idx_b: Int32, sel_flag: Int32,
    ):
        if cutlass.const_expr(self.bits == 3):
            return _decode_mul1_k3_to_bf16x2x4(u0, idx_a, idx_b, shift)
        if cutlass.const_expr(self.bits == 4):
            return _decode_mul1_k4_to_bf16x2x4(u0, prev_lane)
        if cutlass.const_expr(self.bits == 5):
            if cutlass.const_expr(self.use_v2):
                return _decode_mul1_k5_v2_to_bf16x2x4(u0, u1, idx_a, idx_b, prev_lane, shift, sel_flag)
            return _decode_mul1_k5_v1_to_bf16x2x4(u0, u1, prev_lane, shift, sel_flag)
        if cutlass.const_expr(self.use_v2):
            return _decode_mul1_k6_v2_to_bf16x2x4(u0, u1, idx_a, idx_b, prev_lane, shift, sel_flag)
        return _decode_mul1_k6_v1_to_bf16x2x4(u0, u1, prev_lane, shift)

    @cute.jit
    def _cp_async_stage_a(
        self,
        xrot_ptr: Int64,
        sx_cp: Int32,
        kb: Int32,
        r0: Int32,
        k8: Int32,
        rows: Int32,
        nw: cutlass.Constexpr,
        m_cap: cutlass.Constexpr,
        guaranteed_rows: cutlass.Constexpr,
    ):
        """Asynchronous 16-byte L2->SMEM copy of pre-rotated ``x_rot`` tile (0 data regs)."""
        rows_per_iter = 2 * nw
        g_base = xrot_ptr + (
            r0.to(Int64) * Int64(self.k) + kb.to(Int64) * Int64(128) + k8.to(Int64) * Int64(8)
        ) * Int64(2)
        if cutlass.const_expr(m_cap < rows_per_iter):
            if r0 < Int32(m_cap):
                src_b = cutlass.select_(r0 < rows, Int32(16), Int32(0))
                _cp_async_cg_16b_zero(sx_cp, g_base, src_b)
        else:
            cp_iters = m_cap // rows_per_iter
            for ri in cutlass.range_constexpr(cp_iters):
                r = r0 + Int32(ri * rows_per_iter)
                s_addr = sx_cp + Int32(ri * rows_per_iter * 16)
                g_addr = g_base + Int64(ri * rows_per_iter * self.k * 2)
                if cutlass.const_expr((ri + 1) * rows_per_iter <= guaranteed_rows):
                    _cp_async_cg_16b(s_addr, g_addr)
                else:
                    src_b = cutlass.select_(r < rows, Int32(16), Int32(0))
                    _cp_async_cg_16b_zero(s_addr, g_addr, src_b)

    @cute.jit
    def _stage_smem_a(
        self,
        x_ptr: Int64,
        suh_ptr: Int64,
        xrot_ptr: Int64,
        sx_h128_base: Int32,
        kb: Int32,
        warp: Int32,
        lane: Int32,
        rows: Int32,
        nw: cutlass.Constexpr,
        row_iters: cutlass.Constexpr,
        guaranteed_rows: cutlass.Constexpr,
        pre_rotated: cutlass.Constexpr,
    ):
        col = kb * Int32(128) + lane * Int32(4)
        col_bytes = col.to(Int64) * Int64(2)

        if cutlass.const_expr(pre_rotated):
            x_base = xrot_ptr + warp.to(Int64) * Int64(self.k * 2) + col_bytes
            if cutlass.const_expr(row_iters == 1):
                if warp < rows:
                    x01, x23 = _ld_global_nc_v2_u32_off(x_base, 0)
                    _st_shared_v2_u32(sx_h128_base + warp * Int32(16), x01, x23)
                else:
                    _st_shared_v2_u32(sx_h128_base + warp * Int32(16), Uint32(0), Uint32(0))
            elif cutlass.const_expr(row_iters < 8):
                for ri in cutlass.range_constexpr(row_iters):
                    r = warp + Int32(ri * nw)
                    st_addr = sx_h128_base + r * Int32(16)
                    row_off = ri * nw * self.k * 2
                    if cutlass.const_expr((ri + 1) * nw <= guaranteed_rows):
                        x01, x23 = _ld_global_nc_v2_u32_off(x_base, row_off)
                        _st_shared_v2_u32(st_addr, x01, x23)
                    else:
                        if r < rows:
                            x01, x23 = _ld_global_nc_v2_u32_off(x_base, row_off)
                            _st_shared_v2_u32(st_addr, x01, x23)
                        else:
                            _st_shared_v2_u32(st_addr, Uint32(0), Uint32(0))
            else:
                for ri in cutlass.range(row_iters, unroll=2):
                    r = warp + ri * Int32(nw)
                    st_addr = sx_h128_base + r * Int32(16)
                    row_addr = x_base + ri.to(Int64) * Int64(nw * self.k * 2)
                    if r < rows:
                        x01, x23 = _ld_global_nc_v2_u32_off(row_addr, 0)
                        _st_shared_v2_u32(st_addr, x01, x23)
                    else:
                        _st_shared_v2_u32(st_addr, Uint32(0), Uint32(0))
        else:
            inv_s = Float32(_INV_SQRT_128)
            if cutlass.const_expr(row_iters == 1):
                if warp < rows:
                    sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_bytes)
                    s0, s1 = f16x2_to_f32x2(sh01)
                    s2, s3 = f16x2_to_f32x2(sh23)
                    s0, s1, s2, s3 = _mul(s0, inv_s), _mul(s1, inv_s), _mul(s2, inv_s), _mul(s3, inv_s)
                    x_off = warp.to(Int64) * Int64(self.k * 2) + col_bytes
                    x01, x23 = ld_global_nc_v2_u32(x_ptr + x_off)
                    v0 = _mul(_bf16_lo(x01), s0)
                    v1 = _mul(_bf16_hi(x01), s1)
                    v2 = _mul(_bf16_lo(x23), s2)
                    v3 = _mul(_bf16_hi(x23), s3)
                    h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
                    _st_shared_v2_u32(
                        sx_h128_base + warp * Int32(16),
                        _pack_f32x2_to_bf16x2_rn(h0, h1),
                        _pack_f32x2_to_bf16x2_rn(h2, h3),
                    )
                else:
                    _st_shared_v2_u32(sx_h128_base + warp * Int32(16), Uint32(0), Uint32(0))
            else:
                sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_bytes)
                s0, s1 = f16x2_to_f32x2(sh01)
                s2, s3 = f16x2_to_f32x2(sh23)
                s0, s1, s2, s3 = _mul(s0, inv_s), _mul(s1, inv_s), _mul(s2, inv_s), _mul(s3, inv_s)
                if cutlass.const_expr(row_iters <= 8):
                    for ri in cutlass.range_constexpr(row_iters):
                        r = warp + Int32(ri * nw)
                        st_addr = sx_h128_base + r * Int32(16)
                        if cutlass.const_expr((ri + 1) * nw <= guaranteed_rows):
                            x_off = r.to(Int64) * Int64(self.k * 2) + col_bytes
                            x01, x23 = ld_global_nc_v2_u32(x_ptr + x_off)
                            v0 = _mul(_bf16_lo(x01), s0)
                            v1 = _mul(_bf16_hi(x01), s1)
                            v2 = _mul(_bf16_lo(x23), s2)
                            v3 = _mul(_bf16_hi(x23), s3)
                            h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
                            _st_shared_v2_u32(
                                st_addr,
                                _pack_f32x2_to_bf16x2_rn(h0, h1),
                                _pack_f32x2_to_bf16x2_rn(h2, h3),
                            )
                        else:
                            if r < rows:
                                x_off = r.to(Int64) * Int64(self.k * 2) + col_bytes
                                x01, x23 = ld_global_nc_v2_u32(x_ptr + x_off)
                                v0 = _mul(_bf16_lo(x01), s0)
                                v1 = _mul(_bf16_hi(x01), s1)
                                v2 = _mul(_bf16_lo(x23), s2)
                                v3 = _mul(_bf16_hi(x23), s3)
                                h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
                                _st_shared_v2_u32(
                                    st_addr,
                                    _pack_f32x2_to_bf16x2_rn(h0, h1),
                                    _pack_f32x2_to_bf16x2_rn(h2, h3),
                                )
                            else:
                                _st_shared_v2_u32(st_addr, Uint32(0), Uint32(0))
                else:
                    for ri in cutlass.range(row_iters, unroll=1):
                        r = warp + ri * Int32(nw)
                        st_addr = sx_h128_base + r * Int32(16)
                        if r < rows:
                            x_off = r.to(Int64) * Int64(self.k * 2) + col_bytes
                            x01, x23 = ld_global_nc_v2_u32(x_ptr + x_off)
                            v0 = _mul(_bf16_lo(x01), s0)
                            v1 = _mul(_bf16_hi(x01), s1)
                            v2 = _mul(_bf16_lo(x23), s2)
                            v3 = _mul(_bf16_hi(x23), s3)
                            h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
                            _st_shared_v2_u32(
                                st_addr,
                                _pack_f32x2_to_bf16x2_rn(h0, h1),
                                _pack_f32x2_to_bf16x2_rn(h2, h3),
                            )
                        else:
                            _st_shared_v2_u32(st_addr, Uint32(0), Uint32(0))

    @cute.jit
    def _emit_h128_row(
        self,
        v0: Float32, v1: Float32, v2: Float32, v3: Float32,
        sv0: Float32, sv1: Float32, sv2: Float32, sv3: Float32,
        output_ptr: Int64, row: Int32, col_out: Int32, lane: Int32,
    ):
        h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
        h0, h1, h2, h3 = _mul(h0, sv0), _mul(h1, sv1), _mul(h2, sv2), _mul(h3, sv3)
        if cutlass.const_expr(self.out_bf16):
            out_addr = output_ptr + (row.to(Int64) * Int64(self.n) + col_out.to(Int64)) * Int64(2)
            st_global_v2_u32(
                out_addr,
                _pack_f32x2_to_bf16x2_rn(h0, h1),
                _pack_f32x2_to_bf16x2_rn(h2, h3),
            )
        else:
            out_addr = output_ptr + (row.to(Int64) * Int64(self.n) + col_out.to(Int64)) * Int64(4)
            st_global_v4_f32(out_addr, h0, h1, h2, h3)

    @cute.jit
    def _load_and_sum_splits(self, base_addr: Int64, count: cutlass.Constexpr):
        if cutlass.const_expr(count == 1):
            return _ld_global_cg_v4_f32(base_addr)
        if cutlass.const_expr(count == 2):
            a0, a1, a2, a3 = _ld_global_cg_v4_f32(base_addr)
            b0, b1, b2, b3 = _ld_global_cg_v4_f32(base_addr + Int64(512))
            return add_rn_f32(a0, b0), add_rn_f32(a1, b1), add_rn_f32(a2, b2), add_rn_f32(a3, b3)
        if cutlass.const_expr(count == 3):
            a0, a1, a2, a3 = _ld_global_cg_v4_f32(base_addr)
            b0, b1, b2, b3 = _ld_global_cg_v4_f32(base_addr + Int64(512))
            c0, c1, c2, c3 = _ld_global_cg_v4_f32(base_addr + Int64(1024))
            t0, t1, t2, t3 = add_rn_f32(a0, b0), add_rn_f32(a1, b1), add_rn_f32(a2, b2), add_rn_f32(a3, b3)
            return add_rn_f32(t0, c0), add_rn_f32(t1, c1), add_rn_f32(t2, c2), add_rn_f32(t3, c3)
        if cutlass.const_expr(count == 4):
            a0, a1, a2, a3 = _ld_global_cg_v4_f32(base_addr)
            b0, b1, b2, b3 = _ld_global_cg_v4_f32(base_addr + Int64(512))
            c0, c1, c2, c3 = _ld_global_cg_v4_f32(base_addr + Int64(1024))
            d0, d1, d2, d3 = _ld_global_cg_v4_f32(base_addr + Int64(1536))
            t0, t1, t2, t3 = add_rn_f32(a0, b0), add_rn_f32(a1, b1), add_rn_f32(a2, b2), add_rn_f32(a3, b3)
            t0, t1, t2, t3 = add_rn_f32(t0, c0), add_rn_f32(t1, c1), add_rn_f32(t2, c2), add_rn_f32(t3, c3)
            return add_rn_f32(t0, d0), add_rn_f32(t1, d1), add_rn_f32(t2, d2), add_rn_f32(t3, d3)
        t0, t1, t2, t3 = self._load_and_sum_splits(base_addr, 4)
        for c in cutlass.range_constexpr(4, count, 4):
            rem = count - c
            c_addr = base_addr + Int64(c * 512)
            if cutlass.const_expr(rem >= 4):
                a0, a1, a2, a3 = _ld_global_cg_v4_f32(c_addr)
                b0, b1, b2, b3 = _ld_global_cg_v4_f32(c_addr + Int64(512))
                c0, c1, c2, c3 = _ld_global_cg_v4_f32(c_addr + Int64(1024))
                d0, d1, d2, d3 = _ld_global_cg_v4_f32(c_addr + Int64(1536))
                t0, t1, t2, t3 = add_rn_f32(t0, a0), add_rn_f32(t1, a1), add_rn_f32(t2, a2), add_rn_f32(t3, a3)
                t0, t1, t2, t3 = add_rn_f32(t0, b0), add_rn_f32(t1, b1), add_rn_f32(t2, b2), add_rn_f32(t3, b3)
                t0, t1, t2, t3 = add_rn_f32(t0, c0), add_rn_f32(t1, c1), add_rn_f32(t2, c2), add_rn_f32(t3, c3)
                t0, t1, t2, t3 = add_rn_f32(t0, d0), add_rn_f32(t1, d1), add_rn_f32(t2, d2), add_rn_f32(t3, d3)
            elif cutlass.const_expr(rem == 3):
                a0, a1, a2, a3 = _ld_global_cg_v4_f32(c_addr)
                b0, b1, b2, b3 = _ld_global_cg_v4_f32(c_addr + Int64(512))
                c0, c1, c2, c3 = _ld_global_cg_v4_f32(c_addr + Int64(1024))
                t0, t1, t2, t3 = add_rn_f32(t0, a0), add_rn_f32(t1, a1), add_rn_f32(t2, a2), add_rn_f32(t3, a3)
                t0, t1, t2, t3 = add_rn_f32(t0, b0), add_rn_f32(t1, b1), add_rn_f32(t2, b2), add_rn_f32(t3, b3)
                t0, t1, t2, t3 = add_rn_f32(t0, c0), add_rn_f32(t1, c1), add_rn_f32(t2, c2), add_rn_f32(t3, c3)
            elif cutlass.const_expr(rem == 2):
                a0, a1, a2, a3 = _ld_global_cg_v4_f32(c_addr)
                b0, b1, b2, b3 = _ld_global_cg_v4_f32(c_addr + Int64(512))
                t0, t1, t2, t3 = add_rn_f32(t0, a0), add_rn_f32(t1, a1), add_rn_f32(t2, a2), add_rn_f32(t3, a3)
                t0, t1, t2, t3 = add_rn_f32(t0, b0), add_rn_f32(t1, b1), add_rn_f32(t2, b2), add_rn_f32(t3, b3)
            else:
                a0, a1, a2, a3 = _ld_global_cg_v4_f32(c_addr)
                t0, t1, t2, t3 = add_rn_f32(t0, a0), add_rn_f32(t1, a1), add_rn_f32(t2, a2), add_rn_f32(t3, a3)
        return t0, t1, t2, t3

    @cute.jit
    def _reduce_row_canonical_1w(self, row_base: Int64):
        """Single-warp canonical G-group split-K sum (bit-identical to G-warp mode)."""
        G = self.reduce_groups
        P = self.splits // G
        if cutlass.const_expr(G == 1):
            return self._load_and_sum_splits(row_base, self.splits)
        if cutlass.const_expr(P == 1 and G <= 5):
            return self._load_and_sum_splits(row_base, G)
        t0, t1, t2, t3 = self._load_and_sum_splits(row_base, P)
        for gi in cutlass.range(1, G, unroll=1):
            g_base = row_base + gi.to(Int64) * Int64(P * 512)
            g0, g1, g2, g3 = self._load_and_sum_splits(g_base, P)
            t0 = add_rn_f32(t0, g0)
            t1 = add_rn_f32(t1, g1)
            t2 = add_rn_f32(t2, g2)
            t3 = add_rn_f32(t3, g3)
        return t0, t1, t2, t3

    @cute.jit
    def _last_cta_reduce_and_egress(
        self,
        partial_ptr: Int64,
        svh_ptr: Int64,
        output_ptr: Int64,
        sx: Int32,
        nb: Int32,
        rows: Int32,
        warp: Int32,
        lane: Int32,
        nw: cutlass.Constexpr,
    ):
        col_out = nb * Int32(128) + lane * Int32(4)
        inv_s = Float32(_INV_SQRT_128)
        G = self.reduce_groups
        P = self.splits // G
        nb_base = partial_ptr + (
            nb.to(Int64) * Int64(self.max_rows * self.splits * 128) + (lane * Int32(4)).to(Int64)
        ) * Int64(4)
        row_stride_bytes = Int64(self.splits * 128 * 4)

        if cutlass.const_expr(G > 1):
            max_sim = nw // G
            if rows <= Int32(max_sim):
                sim_row = warp // Int32(G)
                sim_g = warp - sim_row * Int32(G)
                sv01, sv23 = Uint32(0), Uint32(0)
                if sim_row < rows and sim_g == Int32(0):
                    sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                g0, g1, g2, g3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if sim_row < rows:
                    row_base = nb_base + sim_row.to(Int64) * row_stride_bytes
                    g_addr = row_base + (sim_g * Int32(P)).to(Int64) * Int64(512)
                    g0, g1, g2, g3 = self._load_and_sum_splits(g_addr, P)
                    if sim_g > Int32(0):
                        _st_shared_v4_f32(
                            sx + ((sim_row * Int32(G) + sim_g) * Int32(132) + lane * Int32(4)) * Int32(4),
                            g0, g1, g2, g3,
                        )
                cute.arch.sync_threads()
                if sim_row < rows and sim_g == Int32(0):
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)
                    sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    s_base = sx + (sim_row * Int32(G) * Int32(132) + lane * Int32(4)) * Int32(4)
                    t0, t1, t2, t3 = g0, g1, g2, g3
                    for gi in cutlass.range_constexpr(1, G):
                        q0, q1, q2, q3 = _ld_shared_v4_f32(s_base + Int32(gi * 132 * 4))
                        t0 = add_rn_f32(t0, q0)
                        t1 = add_rn_f32(t1, q1)
                        t2 = add_rn_f32(t2, q2)
                        t3 = add_rn_f32(t3, q3)
                    self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, sim_row, col_out, lane)
            elif rows <= Int32(8):
                sim_row0 = warp // Int32(G)
                sim_g = warp - sim_row0 * Int32(G)
                sv01, sv23 = Uint32(0), Uint32(0)
                if sim_row0 < Int32(max_sim) and sim_g == Int32(0):
                    sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                sv0, sv1 = f16x2_to_f32x2(sv01)
                sv2, sv3 = f16x2_to_f32x2(sv23)
                sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                r_base = Int32(0)
                while r_base < rows:
                    sim_row = r_base + sim_row0
                    g0, g1, g2, g3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    if sim_row0 < Int32(max_sim) and sim_row < rows:
                        row_base = nb_base + sim_row.to(Int64) * row_stride_bytes
                        g_addr = row_base + (sim_g * Int32(P)).to(Int64) * Int64(512)
                        g0, g1, g2, g3 = self._load_and_sum_splits(g_addr, P)
                        if sim_g > Int32(0):
                            _st_shared_v4_f32(
                                sx + ((sim_row0 * Int32(G) + sim_g) * Int32(132) + lane * Int32(4)) * Int32(4),
                                g0, g1, g2, g3,
                            )
                    cute.arch.sync_threads()
                    if sim_row0 < Int32(max_sim) and sim_row < rows and sim_g == Int32(0):
                        s_base = sx + (sim_row0 * Int32(G) * Int32(132) + lane * Int32(4)) * Int32(4)
                        t0, t1, t2, t3 = g0, g1, g2, g3
                        for gi in cutlass.range_constexpr(1, G):
                            q0, q1, q2, q3 = _ld_shared_v4_f32(s_base + Int32(gi * 132 * 4))
                            t0 = add_rn_f32(t0, q0)
                            t1 = add_rn_f32(t1, q1)
                            t2 = add_rn_f32(t2, q2)
                            t3 = add_rn_f32(t3, q3)
                        self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, sim_row, col_out, lane)
                    r_base += Int32(max_sim)
                    if r_base < rows:
                        cute.arch.sync_threads()
            else:
                if warp < rows:
                    sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)
                    sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    r = warp
                    while r < rows:
                        row_base = nb_base + r.to(Int64) * row_stride_bytes
                        t0, t1, t2, t3 = self._reduce_row_canonical_1w(row_base)
                        self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r, col_out, lane)
                        r += Int32(nw)
        else:
            if warp < rows:
                sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                sv0, sv1 = f16x2_to_f32x2(sv01)
                sv2, sv3 = f16x2_to_f32x2(sv23)
                sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                r = warp
                while r < rows:
                    row_base = nb_base + r.to(Int64) * row_stride_bytes
                    t0, t1, t2, t3 = self._load_and_sum_splits(row_base, self.splits)
                    self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r, col_out, lane)
                    r += Int32(nw)

    @cute.jit
    def _decode_task_coords(self, task: Int32, nw: cutlass.Constexpr):
        n_tiles = self.n128 * (8 // nw)
        if cutlass.const_expr(self.splits == 1):
            nb_tile = task
            sp = Int32(0)
        elif cutlass.const_expr(self.input_units):
            nb_tile = task % Int32(n_tiles)
            sp = task // Int32(n_tiles)
        else:
            sp = task % Int32(self.splits)
            nb_tile = task // Int32(self.splits)
        if cutlass.const_expr(nw == 4):
            nb = nb_tile >> Int32(1)
            half = nb_tile & Int32(1)
        else:
            nb = nb_tile
            half = Int32(0)
        return nb, half, sp

    @cute.jit
    def _run_m8_loop(
        self,
        task: Int32, step: Int32, total_tiles: Int32,
        tid: Int32, warp: Int32, lane: Int32,
        sx: Int32, flag_addr: Int32,
        nw: cutlass.Constexpr,
        stages: cutlass.Constexpr,
        prefetch_k16: cutlass.Constexpr,
        pre_rotated: cutlass.Constexpr,
        fused_reduce: cutlass.Constexpr,
        x_ptr: Int64, suh_ptr: Int64, xrot_ptr: Int64, payload_ptr: Int64, svh_ptr: Int64,
        partial_ptr: Int64, counters_ptr: Int64, output_ptr: Int64,
        w_base: Int64,
        rows: Int32, policy: Uint64,
        prev_lane: Int32, shift: Int32, lane_pred: Int32,
        idx_a: Int32, idx_b: Int32, sel_flag: Int32,
    ):
        M_PAD = 9
        stage_bytes = 16 * M_PAD * 16
        row_iters = 8 // nw
        uses_partial = (self.splits > 1) or (nw == 4)
        arrivals = self.splits * (8 // nw)
        sx_h128_base = sx + ((lane >> Int32(1)) * Int32(M_PAD)) * Int32(16) + (lane & Int32(1)) * Int32(8)
        k8_cp = tid & Int32(15)
        r0_cp = tid >> Int32(4)
        sx_cp = sx + (k8_cp * Int32(M_PAD) + r0_cp) * Int32(16)
        sx_ldm = sx + (((lane >> Int32(3)) & Int32(1)) * Int32(M_PAD) + (lane & Int32(7))) * Int32(16)
        lane_r = lane >> Int32(2)
        lane_c = (lane & Int32(3)) * Int32(2)
        smem_out_w = sx + (lane_r * Int32(132) + warp * Int32(16) + lane_c) * Int32(4)

        while task < total_tiles:
            nb, half, sp = self._decode_task_coords(task, nw)
            warp_n16 = half * Int32(4) + warp if cutlass.const_expr(nw == 4) else warp

            total = cute.make_rmem_tensor((2, 2), Float32)
            total.fill(Float32(0.0))

            kb0 = sp * Int32(self.k128_per_split)
            if cutlass.const_expr(self.input_units):
                tile_kb0 = kb0.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + warp_n16.to(Int64)
            else:
                tile_kb0 = nb.to(Int64) * Int64(self.k // 16 * 8) + kb0.to(Int64) * Int64(64) + warp_n16.to(Int64)
            w_kb = w_base + tile_kb0 * Int64(self.tile_bytes)

            u0_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)
            if cutlass.const_expr(self.needs_u1):
                u1_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)

            if cutlass.const_expr(pre_rotated):
                self._cp_async_stage_a(xrot_ptr, sx_cp, kb0, r0_cp, k8_cp, rows, nw, 8, 0)
                _cp_async_commit_group()
                for ki in cutlass.range_constexpr(prefetch_k16):
                    u0, u1 = self._load_tile_words(w_kb, ki * self.k16_byte_stride, policy, lane_pred)
                    u0_buf[ki] = u0
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf[ki] = u1
                _cp_async_wait_group_0()
            else:
                for ki in cutlass.range_constexpr(prefetch_k16):
                    u0, u1 = self._load_tile_words(w_kb, ki * self.k16_byte_stride, policy, lane_pred)
                    u0_buf[ki] = u0
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf[ki] = u1
                self._stage_smem_a(
                    x_ptr, suh_ptr, xrot_ptr, sx_h128_base, kb0, warp, lane, rows,
                    nw, row_iters, 0, False,
                )
            cute.arch.sync_threads()

            if cutlass.const_expr(self.k128_per_split == 1):
                sx_rd = sx_ldm
                if cutlass.const_expr(prefetch_k16 == 8):
                    for k16 in cutlass.range_constexpr(8):
                        a0, a2 = _ldmatrix_x2(sx_rd + Int32((2 * k16) * M_PAD * 16))
                        u1_v = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                        b0, b1, b2, b3 = self._decode_bf16(
                            u0_buf[k16], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                        )
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            total[0, 0], total[0, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b0, b1,
                        )
                        total[0, 0], total[0, 1] = d0, d1
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            total[1, 0], total[1, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b2, b3,
                        )
                        total[1, 0], total[1, 1] = d0, d1
                else:
                    for ki in cutlass.range_constexpr(4):
                        a0, a2 = _ldmatrix_x2(sx_rd + Int32((2 * ki) * M_PAD * 16))
                        u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                        b0, b1, b2, b3 = self._decode_bf16(
                            u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                        )
                        nu0, nu1 = self._load_tile_words(
                            w_kb, (4 + ki) * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[ki] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = nu1
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            total[0, 0], total[0, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b0, b1,
                        )
                        total[0, 0], total[0, 1] = d0, d1
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            total[1, 0], total[1, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b2, b3,
                        )
                        total[1, 0], total[1, 1] = d0, d1
                    for ki in cutlass.range_constexpr(4):
                        a0, a2 = _ldmatrix_x2(sx_rd + Int32((2 * (4 + ki)) * M_PAD * 16))
                        u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                        b0, b1, b2, b3 = self._decode_bf16(
                            u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                        )
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            total[0, 0], total[0, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b0, b1,
                        )
                        total[0, 0], total[0, 1] = d0, d1
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            total[1, 0], total[1, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b2, b3,
                        )
                        total[1, 0], total[1, 1] = d0, d1
            else:
                for bi in cutlass.range(self.k128_per_split, unroll=1):
                    st_off = (bi & Int32(1)) * Int32(stage_bytes) if cutlass.const_expr(stages == 2) else Int32(0)
                    sx_rd = sx_ldm + st_off
                    w_next = w_kb + Int64(self.k128_step_bytes)
                    has_next = (bi + Int32(1)) < Int32(self.k128_per_split)
                    if cutlass.const_expr(pre_rotated):
                        if has_next:
                            next_st = ((bi + Int32(1)) & Int32(1)) * Int32(stage_bytes)
                            self._cp_async_stage_a(
                                xrot_ptr, sx_cp + next_st, kb0 + bi + Int32(1), r0_cp, k8_cp, rows, nw, 8, 0
                            )
                            _cp_async_commit_group()

                    if cutlass.const_expr(prefetch_k16 == 8):
                        for k16 in cutlass.range_constexpr(8):
                            a0, a2 = _ldmatrix_x2(sx_rd + Int32((2 * k16) * M_PAD * 16))
                            u1_v = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                            b0, b1, b2, b3 = self._decode_bf16(
                                u0_buf[k16], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                            )
                            if has_next:
                                nu0, nu1 = self._load_tile_words(
                                    w_next, k16 * self.k16_byte_stride, policy, lane_pred
                                )
                                u0_buf[k16] = nu0
                                if cutlass.const_expr(self.needs_u1):
                                    u1_buf[k16] = nu1
                            d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                                total[0, 0], total[0, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1,
                            )
                            total[0, 0], total[0, 1] = d0, d1
                            d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                                total[1, 0], total[1, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b2, b3,
                            )
                            total[1, 0], total[1, 1] = d0, d1
                    else:
                        for ki in cutlass.range_constexpr(4):
                            a0, a2 = _ldmatrix_x2(sx_rd + Int32((2 * ki) * M_PAD * 16))
                            u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                            b0, b1, b2, b3 = self._decode_bf16(
                                u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                            )
                            nu0, nu1 = self._load_tile_words(
                                w_kb, (4 + ki) * self.k16_byte_stride, policy, lane_pred
                            )
                            u0_buf[ki] = nu0
                            if cutlass.const_expr(self.needs_u1):
                                u1_buf[ki] = nu1
                            d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                                total[0, 0], total[0, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1,
                            )
                            total[0, 0], total[0, 1] = d0, d1
                            d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                                total[1, 0], total[1, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b2, b3,
                            )
                            total[1, 0], total[1, 1] = d0, d1
                        for ki in cutlass.range_constexpr(4):
                            a0, a2 = _ldmatrix_x2(sx_rd + Int32((2 * (4 + ki)) * M_PAD * 16))
                            u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                            b0, b1, b2, b3 = self._decode_bf16(
                                u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                            )
                            if has_next:
                                nu0, nu1 = self._load_tile_words(
                                    w_next, ki * self.k16_byte_stride, policy, lane_pred
                                )
                                u0_buf[ki] = nu0
                                if cutlass.const_expr(self.needs_u1):
                                    u1_buf[ki] = nu1
                            d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                                total[0, 0], total[0, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1,
                            )
                            total[0, 0], total[0, 1] = d0, d1
                            d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                                total[1, 0], total[1, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b2, b3,
                            )
                            total[1, 0], total[1, 1] = d0, d1

                    if has_next:
                        if cutlass.const_expr(pre_rotated):
                            _cp_async_wait_group_0()
                        else:
                            next_st = ((bi + Int32(1)) & Int32(1)) * Int32(stage_bytes)
                            self._stage_smem_a(
                                x_ptr, suh_ptr, xrot_ptr, sx_h128_base + next_st,
                                kb0 + bi + Int32(1), warp, lane, rows, nw, row_iters, 0, False,
                            )
                        w_kb = w_next
                        cute.arch.sync_threads()

            if cutlass.const_expr(not uses_partial):
                cute.arch.sync_threads()
                st_shared_v2_f32_offset(smem_out_w, 0, total[0, 0], total[0, 1])
                st_shared_v2_f32_offset(smem_out_w, 32, total[1, 0], total[1, 1])
                cute.arch.sync_threads()
                if warp < rows:
                    col_out = nb * Int32(128) + lane * Int32(4)
                    sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)
                    inv_s = Float32(_INV_SQRT_128)
                    sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    v0, v1, v2, v3 = _ld_shared_v4_f32(sx + (warp * Int32(132) + lane * Int32(4)) * Int32(4))
                    self._emit_h128_row(v0, v1, v2, v3, sv0, sv1, sv2, sv3, output_ptr, warp, col_out, lane)
            else:
                if lane_r < rows:
                    col128 = warp_n16 * Int32(16) + lane_c
                    p_off = (
                        ((nb.to(Int64) * Int64(self.max_rows) + lane_r.to(Int64)) * Int64(self.splits)
                         + sp.to(Int64)) * Int64(128) + col128.to(Int64)
                    ) * Int64(4)
                    _st_global_cg_v2_f32(partial_ptr + p_off, total[0, 0], total[0, 1])
                    _st_global_cg_v2_f32(partial_ptr + p_off + Int64(32), total[1, 0], total[1, 1])
                if cutlass.const_expr(fused_reduce):
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        cnt_addr = counters_ptr + nb.to(Int64) * Int64(4)
                        old = _fence_and_atomic_add_u32(cnt_addr, Uint32(1))
                        is_last_u = (old == Uint32(arrivals - 1)).to(Uint32)
                        if is_last_u != Uint32(0):
                            _st_global_relaxed_u32(cnt_addr, Uint32(0))
                        _st_shared_u32(flag_addr, is_last_u)
                    cute.arch.sync_threads()
                    if _ld_shared_u32_sync(flag_addr) != Uint32(0):
                        self._last_cta_reduce_and_egress(
                            partial_ptr, svh_ptr, output_ptr, sx, nb, rows, warp, lane, nw
                        )

            if task + step < total_tiles:
                cute.arch.sync_threads()
            task += step

    @cute.jit
    def _run_active_loop(
        self,
        task: Int32, step: Int32, total_tiles: Int32,
        tid: Int32, warp: Int32, lane: Int32,
        sx: Int32, flag_addr: Int32,
        nw: cutlass.Constexpr,
        eff_active: cutlass.Constexpr,
        stages: cutlass.Constexpr,
        prefetch_k16: cutlass.Constexpr,
        guaranteed_rows: cutlass.Constexpr,
        pre_rotated: cutlass.Constexpr,
        fused_reduce: cutlass.Constexpr,
        x_ptr: Int64, suh_ptr: Int64, xrot_ptr: Int64, payload_ptr: Int64, svh_ptr: Int64,
        partial_ptr: Int64, counters_ptr: Int64, output_ptr: Int64,
        w_base: Int64,
        rows: Int32, policy: Uint64,
        prev_lane: Int32, shift: Int32, lane_pred: Int32,
        idx_a: Int32, idx_b: Int32, sel_flag: Int32,
    ):
        M = 16 * eff_active
        M_PAD = M + 1
        stage_bytes = 16 * M_PAD * 16
        row_iters = M // nw
        uses_partial = (self.splits > 1) or (nw == 4)
        arrivals = self.splits * (8 // nw)
        sx_h128_base = sx + ((lane >> Int32(1)) * Int32(M_PAD)) * Int32(16) + (lane & Int32(1)) * Int32(8)
        k8_cp = tid & Int32(15)
        r0_cp = tid >> Int32(4)
        sx_cp = sx + (k8_cp * Int32(M_PAD) + r0_cp) * Int32(16)
        sx_ldm = sx + ((lane >> Int32(4)) * Int32(M_PAD) + (lane & Int32(15))) * Int32(16)
        lane_r = lane >> Int32(2)
        lane_c = (lane & Int32(3)) * Int32(2)
        smem_out_w = sx + (lane_r * Int32(132) + warp * Int32(16) + lane_c) * Int32(4)

        while task < total_tiles:
            nb, half, sp = self._decode_task_coords(task, nw)
            warp_n16 = half * Int32(4) + warp if cutlass.const_expr(nw == 4) else warp

            total = cute.make_rmem_tensor((eff_active, 2, 4), Float32)
            total.fill(Float32(0.0))

            kb0 = sp * Int32(self.k128_per_split)
            if cutlass.const_expr(self.input_units):
                tile_kb0 = kb0.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + warp_n16.to(Int64)
            else:
                tile_kb0 = nb.to(Int64) * Int64(self.k // 16 * 8) + kb0.to(Int64) * Int64(64) + warp_n16.to(Int64)
            w_kb = w_base + tile_kb0 * Int64(self.tile_bytes)

            u0_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)
            if cutlass.const_expr(self.needs_u1):
                u1_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)

            if cutlass.const_expr(pre_rotated):
                self._cp_async_stage_a(xrot_ptr, sx_cp, kb0, r0_cp, k8_cp, rows, nw, M, guaranteed_rows)
                _cp_async_commit_group()
                for ki in cutlass.range_constexpr(prefetch_k16):
                    u0, u1 = self._load_tile_words(w_kb, ki * self.k16_byte_stride, policy, lane_pred)
                    u0_buf[ki] = u0
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf[ki] = u1
                _cp_async_wait_group_0()
            else:
                for ki in cutlass.range_constexpr(prefetch_k16):
                    u0, u1 = self._load_tile_words(w_kb, ki * self.k16_byte_stride, policy, lane_pred)
                    u0_buf[ki] = u0
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf[ki] = u1
                self._stage_smem_a(
                    x_ptr, suh_ptr, xrot_ptr, sx_h128_base, kb0, warp, lane, rows,
                    nw, row_iters, guaranteed_rows, False,
                )
            cute.arch.sync_threads()

            if cutlass.const_expr(self.k128_per_split == 1):
                sx_rd = sx_ldm
                if cutlass.const_expr(prefetch_k16 == 8):
                    for k16 in cutlass.range_constexpr(8):
                        ca0, ca1, ca2, ca3 = _ldmatrix_x4(sx_rd + Int32(((2 * k16) * M_PAD) * 16))
                        u1_v = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                        b0, b1, b2, b3 = self._decode_bf16(
                            u0_buf[k16], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                        )
                        for mb in cutlass.range_constexpr(eff_active):
                            if cutlass.const_expr(mb + 1 < eff_active):
                                na0, na1, na2, na3 = _ldmatrix_x4(
                                    sx_rd + Int32(((2 * k16) * M_PAD + (mb + 1) * 16) * 16)
                                )
                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                ca0, ca1, ca2, ca3, b0, b1,
                            )
                            total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                ca0, ca1, ca2, ca3, b2, b3,
                            )
                            total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = d0, d1, d2, d3
                            if cutlass.const_expr(mb + 1 < eff_active):
                                ca0, ca1, ca2, ca3 = na0, na1, na2, na3
                else:
                    for ki in cutlass.range_constexpr(4):
                        ca0, ca1, ca2, ca3 = _ldmatrix_x4(sx_rd + Int32(((2 * ki) * M_PAD) * 16))
                        u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                        b0, b1, b2, b3 = self._decode_bf16(
                            u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                        )
                        nu0, nu1 = self._load_tile_words(
                            w_kb, (4 + ki) * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[ki] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = nu1
                        for mb in cutlass.range_constexpr(eff_active):
                            if cutlass.const_expr(mb + 1 < eff_active):
                                na0, na1, na2, na3 = _ldmatrix_x4(
                                    sx_rd + Int32(((2 * ki) * M_PAD + (mb + 1) * 16) * 16)
                                )
                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                ca0, ca1, ca2, ca3, b0, b1,
                            )
                            total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                ca0, ca1, ca2, ca3, b2, b3,
                            )
                            total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = d0, d1, d2, d3
                            if cutlass.const_expr(mb + 1 < eff_active):
                                ca0, ca1, ca2, ca3 = na0, na1, na2, na3
                    for ki in cutlass.range_constexpr(4):
                        ca0, ca1, ca2, ca3 = _ldmatrix_x4(sx_rd + Int32(((2 * (4 + ki)) * M_PAD) * 16))
                        u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                        b0, b1, b2, b3 = self._decode_bf16(
                            u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                        )
                        for mb in cutlass.range_constexpr(eff_active):
                            if cutlass.const_expr(mb + 1 < eff_active):
                                na0, na1, na2, na3 = _ldmatrix_x4(
                                    sx_rd + Int32(((2 * (4 + ki)) * M_PAD + (mb + 1) * 16) * 16)
                                )
                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                ca0, ca1, ca2, ca3, b0, b1,
                            )
                            total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                ca0, ca1, ca2, ca3, b2, b3,
                            )
                            total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = d0, d1, d2, d3
                            if cutlass.const_expr(mb + 1 < eff_active):
                                ca0, ca1, ca2, ca3 = na0, na1, na2, na3
            else:
                for bi in cutlass.range(self.k128_per_split, unroll=1):
                    st_off = (bi & Int32(1)) * Int32(stage_bytes) if cutlass.const_expr(stages == 2) else Int32(0)
                    sx_rd = sx_ldm + st_off
                    w_next = w_kb + Int64(self.k128_step_bytes)
                    has_next = (bi + Int32(1)) < Int32(self.k128_per_split)
                    if cutlass.const_expr(pre_rotated):
                        if has_next:
                            next_st = ((bi + Int32(1)) & Int32(1)) * Int32(stage_bytes)
                            self._cp_async_stage_a(
                                xrot_ptr, sx_cp + next_st, kb0 + bi + Int32(1),
                                r0_cp, k8_cp, rows, nw, M, guaranteed_rows,
                            )
                            _cp_async_commit_group()

                    if cutlass.const_expr(prefetch_k16 == 8):
                        for k16 in cutlass.range_constexpr(8):
                            ca0, ca1, ca2, ca3 = _ldmatrix_x4(sx_rd + Int32(((2 * k16) * M_PAD) * 16))
                            u1_v = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                            b0, b1, b2, b3 = self._decode_bf16(
                                u0_buf[k16], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                            )
                            if has_next:
                                nu0, nu1 = self._load_tile_words(
                                    w_next, k16 * self.k16_byte_stride, policy, lane_pred
                                )
                                u0_buf[k16] = nu0
                                if cutlass.const_expr(self.needs_u1):
                                    u1_buf[k16] = nu1
                            for mb in cutlass.range_constexpr(eff_active):
                                if cutlass.const_expr(mb + 1 < eff_active):
                                    na0, na1, na2, na3 = _ldmatrix_x4(
                                        sx_rd + Int32(((2 * k16) * M_PAD + (mb + 1) * 16) * 16)
                                    )
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                    ca0, ca1, ca2, ca3, b0, b1,
                                )
                                total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                    ca0, ca1, ca2, ca3, b2, b3,
                                )
                                total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = d0, d1, d2, d3
                                if cutlass.const_expr(mb + 1 < eff_active):
                                    ca0, ca1, ca2, ca3 = na0, na1, na2, na3
                    else:
                        for ki in cutlass.range_constexpr(4):
                            ca0, ca1, ca2, ca3 = _ldmatrix_x4(sx_rd + Int32(((2 * ki) * M_PAD) * 16))
                            u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                            b0, b1, b2, b3 = self._decode_bf16(
                                u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                            )
                            nu0, nu1 = self._load_tile_words(
                                w_kb, (4 + ki) * self.k16_byte_stride, policy, lane_pred
                            )
                            u0_buf[ki] = nu0
                            if cutlass.const_expr(self.needs_u1):
                                u1_buf[ki] = nu1
                            for mb in cutlass.range_constexpr(eff_active):
                                if cutlass.const_expr(mb + 1 < eff_active):
                                    na0, na1, na2, na3 = _ldmatrix_x4(
                                        sx_rd + Int32(((2 * ki) * M_PAD + (mb + 1) * 16) * 16)
                                    )
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                    ca0, ca1, ca2, ca3, b0, b1,
                                )
                                total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                    ca0, ca1, ca2, ca3, b2, b3,
                                )
                                total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = d0, d1, d2, d3
                                if cutlass.const_expr(mb + 1 < eff_active):
                                    ca0, ca1, ca2, ca3 = na0, na1, na2, na3
                        for ki in cutlass.range_constexpr(4):
                            ca0, ca1, ca2, ca3 = _ldmatrix_x4(sx_rd + Int32(((2 * (4 + ki)) * M_PAD) * 16))
                            u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                            b0, b1, b2, b3 = self._decode_bf16(
                                u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                            )
                            if has_next:
                                nu0, nu1 = self._load_tile_words(
                                    w_next, ki * self.k16_byte_stride, policy, lane_pred
                                )
                                u0_buf[ki] = nu0
                                if cutlass.const_expr(self.needs_u1):
                                    u1_buf[ki] = nu1
                            for mb in cutlass.range_constexpr(eff_active):
                                if cutlass.const_expr(mb + 1 < eff_active):
                                    na0, na1, na2, na3 = _ldmatrix_x4(
                                        sx_rd + Int32(((2 * (4 + ki)) * M_PAD + (mb + 1) * 16) * 16)
                                    )
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                    ca0, ca1, ca2, ca3, b0, b1,
                                )
                                total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                    ca0, ca1, ca2, ca3, b2, b3,
                                )
                                total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = d0, d1, d2, d3
                                if cutlass.const_expr(mb + 1 < eff_active):
                                    ca0, ca1, ca2, ca3 = na0, na1, na2, na3

                    if has_next:
                        if cutlass.const_expr(pre_rotated):
                            _cp_async_wait_group_0()
                        else:
                            next_st = ((bi + Int32(1)) & Int32(1)) * Int32(stage_bytes)
                            self._stage_smem_a(
                                x_ptr, suh_ptr, xrot_ptr, sx_h128_base + next_st,
                                kb0 + bi + Int32(1), warp, lane, rows,
                                nw, row_iters, guaranteed_rows, False,
                            )
                        w_kb = w_next
                        cute.arch.sync_threads()

            if cutlass.const_expr(not uses_partial):
                col_out = nb * Int32(128) + lane * Int32(4)
                sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                for mb in cutlass.range_constexpr(eff_active):
                    r_base = Int32(mb * 16)
                    if r_base < rows:
                        cute.arch.sync_threads()
                        st_shared_v2_f32_offset(smem_out_w, 0, total[mb, 0, 0], total[mb, 0, 1])
                        st_shared_v2_f32_offset(smem_out_w, 32, total[mb, 1, 0], total[mb, 1, 1])
                        st_shared_v2_f32_offset(smem_out_w + Int32(8 * 132 * 4), 0, total[mb, 0, 2], total[mb, 0, 3])
                        st_shared_v2_f32_offset(smem_out_w + Int32(8 * 132 * 4), 32, total[mb, 1, 2], total[mb, 1, 3])
                        cute.arch.sync_threads()
                        inv_s = Float32(_INV_SQRT_128)
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                        for sub in cutlass.range(2, unroll=1):
                            r_sub = r_base + sub * Int32(8) + warp
                            if r_sub < rows:
                                v0, v1, v2, v3 = _ld_shared_v4_f32(
                                    sx + ((sub * Int32(8) + warp) * Int32(132) + lane * Int32(4)) * Int32(4)
                                )
                                self._emit_h128_row(v0, v1, v2, v3, sv0, sv1, sv2, sv3, output_ptr, r_sub, col_out, lane)
            else:
                col128 = warp_n16 * Int32(16) + lane_c
                nb_sp_base = (
                    (nb.to(Int64) * Int64(self.max_rows * self.splits) + sp.to(Int64)) * Int64(128)
                    + col128.to(Int64)
                ) * Int64(4)
                row_stride_p = Int64(self.splits * 128 * 4)
                for mb in cutlass.range_constexpr(eff_active):
                    row0 = Int32(mb * 16) + lane_r
                    row1 = row0 + Int32(8)
                    if row0 < rows:
                        p0 = partial_ptr + nb_sp_base + row0.to(Int64) * row_stride_p
                        _st_global_cg_v2_f32(p0, total[mb, 0, 0], total[mb, 0, 1])
                        _st_global_cg_v2_f32(p0 + Int64(32), total[mb, 1, 0], total[mb, 1, 1])
                    if row1 < rows:
                        p1 = partial_ptr + nb_sp_base + row1.to(Int64) * row_stride_p
                        _st_global_cg_v2_f32(p1, total[mb, 0, 2], total[mb, 0, 3])
                        _st_global_cg_v2_f32(p1 + Int64(32), total[mb, 1, 2], total[mb, 1, 3])
                if cutlass.const_expr(fused_reduce):
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        cnt_addr = counters_ptr + nb.to(Int64) * Int64(4)
                        old = _fence_and_atomic_add_u32(cnt_addr, Uint32(1))
                        is_last_u = (old == Uint32(arrivals - 1)).to(Uint32)
                        if is_last_u != Uint32(0):
                            _st_global_relaxed_u32(cnt_addr, Uint32(0))
                        _st_shared_u32(flag_addr, is_last_u)
                    cute.arch.sync_threads()
                    if _ld_shared_u32_sync(flag_addr) != Uint32(0):
                        self._last_cta_reduce_and_egress(
                            partial_ptr, svh_ptr, output_ptr, sx, nb, rows, warp, lane, nw
                        )

            if task + step < total_tiles:
                cute.arch.sync_threads()
            task += step

    # -----------------------------------------------------------------------
    # Auxiliary Kernels: Pre-Rotation Ingress & Parallel Split-K Reduce+Egress
    # -----------------------------------------------------------------------

    @cute.jit
    def _run_ingress_body(
        self,
        x_ptr: Int64, suh_ptr: Int64, xrot_ptr: Int64,
        rows: Int32, task: Int32, step: Int32, warp: Int32, lane: Int32,
    ):
        row_groups = (rows + Int32(3)) >> Int32(2)
        total_tasks = Int32(self.k128) * row_groups
        inv_s = Float32(_INV_SQRT_128)
        while task < total_tasks:
            kb = task % Int32(self.k128)
            rg = task // Int32(self.k128)
            r = rg * Int32(4) + warp
            if r < rows:
                col = kb * Int32(128) + lane * Int32(4)
                col_bytes = col.to(Int64) * Int64(2)
                sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_bytes)
                s0, s1 = f16x2_to_f32x2(sh01)
                s2, s3 = f16x2_to_f32x2(sh23)
                s0, s1, s2, s3 = _mul(s0, inv_s), _mul(s1, inv_s), _mul(s2, inv_s), _mul(s3, inv_s)
                x_off = r.to(Int64) * Int64(self.k * 2) + col_bytes
                x01, x23 = ld_global_nc_v2_u32(x_ptr + x_off)
                v0 = _mul(_bf16_lo(x01), s0)
                v1 = _mul(_bf16_hi(x01), s1)
                v2 = _mul(_bf16_lo(x23), s2)
                v3 = _mul(_bf16_hi(x23), s3)
                h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
                st_global_v2_u32(
                    xrot_ptr + x_off,
                    _pack_f32x2_to_bf16x2_rn(h0, h1),
                    _pack_f32x2_to_bf16x2_rn(h2, h3),
                )
            task += step

    @cute.kernel
    def kernel_ingress(
        self, x: cute.Tensor, suh: cute.Tensor, x_rot: cute.Tensor, rows: Int32
    ):
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        if rows > Int32(0):
            self._run_ingress_body(
                x.iterator.toint(), suh.iterator.toint(), x_rot.iterator.toint(),
                rows, task, step, warp, lane,
            )

    @cute.kernel
    def kernel_ingress_live(
        self,
        x: cute.Tensor, suh: cute.Tensor, x_rot: cute.Tensor,
        live_rows_ptr: cute.Pointer, rows: Int32,
    ):
        live = load_live_rows(rows, live_rows_ptr)
        if live <= Int32(0):
            exit_thread()
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        self._run_ingress_body(
            x.iterator.toint(), suh.iterator.toint(), x_rot.iterator.toint(),
            live, task, step, warp, lane,
        )

    @cute.jit
    def _run_reduce_egress_gw_body(
        self,
        partial_ptr: Int64, svh_ptr: Int64, output_ptr: Int64,
        sbuf: Int32, rows: Int32, task: Int32, step: Int32, warp: Int32, lane: Int32,
    ):
        """G-warp-per-row parallel reduction (used when n128 * rows < 128)."""
        G = self.reduce_groups
        P = self.splits // G
        total_tasks = Int32(self.n128) * rows
        row_stride_bytes = Int64(self.splits * 128 * 4)
        inv_s = Float32(_INV_SQRT_128)

        while task < total_tasks:
            nb = task % Int32(self.n128)
            r = task // Int32(self.n128)
            row_base = (
                partial_ptr
                + (nb.to(Int64) * Int64(self.max_rows * self.splits * 128) + (lane * Int32(4)).to(Int64)) * Int64(4)
                + r.to(Int64) * row_stride_bytes
            )
            col_out = nb * Int32(128) + lane * Int32(4)
            sv01, sv23 = Uint32(0), Uint32(0)
            if warp == Int32(0):
                sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
            g_addr = row_base + (warp * Int32(P)).to(Int64) * Int64(512)
            g0, g1, g2, g3 = self._load_and_sum_splits(g_addr, P)
            if warp > Int32(0):
                _st_shared_v4_f32(sbuf + (warp * Int32(132) + lane * Int32(4)) * Int32(4), g0, g1, g2, g3)
            cute.arch.sync_threads()
            if warp == Int32(0):
                sv0, sv1 = f16x2_to_f32x2(sv01)
                sv2, sv3 = f16x2_to_f32x2(sv23)
                sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                t0, t1, t2, t3 = g0, g1, g2, g3
                for gi in cutlass.range_constexpr(1, G):
                    q0, q1, q2, q3 = _ld_shared_v4_f32(sbuf + (Int32(gi * 132) + lane * Int32(4)) * Int32(4))
                    t0 = add_rn_f32(t0, q0)
                    t1 = add_rn_f32(t1, q1)
                    t2 = add_rn_f32(t2, q2)
                    t3 = add_rn_f32(t3, q3)
                self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r, col_out, lane)
            if task + step < total_tasks:
                cute.arch.sync_threads()
            task += step

    @cute.jit
    def _run_reduce_egress_1w_body(
        self,
        partial_ptr: Int64, svh_ptr: Int64, output_ptr: Int64,
        rows: Int32, task: Int32, step: Int32, warp: Int32, lane: Int32,
        warps_per_cta: cutlass.Constexpr,
    ):
        """Zero-barrier 1-warp-per-row reduction + H128 egress (100% warp utilization)."""
        total_tasks = Int32(self.n128) * rows
        row_stride_bytes = Int64(self.splits * 128 * 4)
        inv_s = Float32(_INV_SQRT_128)

        t_base = task * Int32(warps_per_cta)
        t_step = step * Int32(warps_per_cta)
        while t_base < total_tasks:
            tw = t_base + warp
            if tw < total_tasks:
                nb = tw % Int32(self.n128)
                r = tw // Int32(self.n128)
                row_base = (
                    partial_ptr
                    + (nb.to(Int64) * Int64(self.max_rows * self.splits * 128) + (lane * Int32(4)).to(Int64)) * Int64(4)
                    + r.to(Int64) * row_stride_bytes
                )
                col_out = nb * Int32(128) + lane * Int32(4)
                sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                sv0, sv1 = f16x2_to_f32x2(sv01)
                sv2, sv3 = f16x2_to_f32x2(sv23)
                sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                t0, t1, t2, t3 = self._reduce_row_canonical_1w(row_base)
                self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r, col_out, lane)
            t_base += t_step

    @cute.kernel
    def kernel_reduce_egress_gw(
        self, partial: cute.Tensor, svh: cute.Tensor, output: cute.Tensor, rows: Int32
    ):
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._reduce_storage())
        sbuf = shared_ptr_to_u32(storage.buf.data_ptr())
        if rows > Int32(0):
            self._run_reduce_egress_gw_body(
                partial.iterator.toint(), svh.iterator.toint(), output.iterator.toint(),
                sbuf, rows, task, step, warp, lane,
            )

    @cute.kernel
    def kernel_reduce_egress_1w(
        self, partial: cute.Tensor, svh: cute.Tensor, output: cute.Tensor, rows: Int32
    ):
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        if rows > Int32(0):
            self._run_reduce_egress_1w_body(
                partial.iterator.toint(), svh.iterator.toint(), output.iterator.toint(),
                rows, task, step, warp, lane, 2,
            )

    @cute.kernel
    def kernel_reduce_egress_live_gw(
        self,
        partial: cute.Tensor, svh: cute.Tensor, output: cute.Tensor,
        live_rows_ptr: cute.Pointer, rows: Int32,
    ):
        live = load_live_rows(rows, live_rows_ptr)
        if live <= Int32(0):
            exit_thread()
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._reduce_storage())
        sbuf = shared_ptr_to_u32(storage.buf.data_ptr())
        self._run_reduce_egress_gw_body(
            partial.iterator.toint(), svh.iterator.toint(), output.iterator.toint(),
            sbuf, live, task, step, warp, lane,
        )

    @cute.kernel
    def kernel_reduce_egress_live_1w(
        self,
        partial: cute.Tensor, svh: cute.Tensor, output: cute.Tensor,
        live_rows_ptr: cute.Pointer, rows: Int32,
    ):
        live = load_live_rows(rows, live_rows_ptr)
        if live <= Int32(0):
            exit_thread()
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        self._run_reduce_egress_1w_body(
            partial.iterator.toint(), svh.iterator.toint(), output.iterator.toint(),
            live, task, step, warp, lane, 2,
        )

    # -----------------------------------------------------------------------
    # Main GEMM Kernels (Exact & Live)
    # -----------------------------------------------------------------------

    @cute.kernel
    def kernel_exact(
        self,
        x: cute.Tensor,
        suh: cute.Tensor,
        x_rot: cute.Tensor,
        payload: cute.Tensor,
        svh: cute.Tensor,
        partial: cute.Tensor,
        counters: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        nw: cutlass.Constexpr,
        active: cutlass.Constexpr,
        pre_rotated: cutlass.Constexpr,
        fused_reduce: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)

        M = 8 if active == 0 else 16 * active
        stages = 1 if self.k128_per_split == 1 else 2
        pf_k16 = self._prefetch_k16_for(active)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(M, stages, nw))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        flag_addr = shared_ptr_to_u32(storage.flag.data_ptr())

        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        xrot_ptr = x_rot.iterator.toint()
        payload_ptr = payload.iterator.toint()
        svh_ptr = svh.iterator.toint()
        partial_ptr = partial.iterator.toint()
        counters_ptr = counters.iterator.toint()
        output_ptr = output.iterator.toint()

        w_base = self._lane_w_base(payload_ptr, lane)
        prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag = self._lane_consts(lane)
        policy = weight_stream_policy(Int32(1))
        total_tiles = Int32(self.n128 * (8 // nw) * self.splits)

        if rows > Int32(0):
            if cutlass.const_expr(active == 0):
                self._run_m8_loop(
                    task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw, stages, pf_k16,
                    pre_rotated, fused_reduce,
                    x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                    w_base, rows, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                )
            else:
                guaranteed = 8 if active == 1 else 16 * (active - 1)
                self._run_active_loop(
                    task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw,
                    active, stages, pf_k16, guaranteed, pre_rotated, fused_reduce,
                    x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                    w_base, rows, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                )

    @cute.kernel
    def kernel_live(
        self,
        x: cute.Tensor,
        suh: cute.Tensor,
        x_rot: cute.Tensor,
        payload: cute.Tensor,
        svh: cute.Tensor,
        partial: cute.Tensor,
        counters: cute.Tensor,
        output: cute.Tensor,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        nw: cutlass.Constexpr,
        pre_rotated: cutlass.Constexpr,
        fused_reduce: cutlass.Constexpr,
    ):
        live = load_live_rows(rows, live_rows_ptr)
        if live <= Int32(0):
            exit_thread()

        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)

        stages_hi = 1 if self.k128_per_split == 1 else 2
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(64, stages_hi, nw))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        flag_addr = shared_ptr_to_u32(storage.flag.data_ptr())

        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        xrot_ptr = x_rot.iterator.toint()
        payload_ptr = payload.iterator.toint()
        svh_ptr = svh.iterator.toint()
        partial_ptr = partial.iterator.toint()
        counters_ptr = counters.iterator.toint()
        output_ptr = output.iterator.toint()

        w_base = self._lane_w_base(payload_ptr, lane)
        prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag = self._lane_consts(lane)
        policy = weight_stream_policy(Int32(1))
        total_tiles = Int32(self.n128 * (8 // nw) * self.splits)

        if live <= Int32(8):
            self._run_m8_loop(
                task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw, stages_hi, 4,
                pre_rotated, fused_reduce,
                x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                w_base, live, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
            )
        elif live <= Int32(16):
            self._run_active_loop(
                task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw, 1, stages_hi, 4, 0,
                pre_rotated, fused_reduce,
                x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                w_base, live, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
            )
        elif live <= Int32(32):
            self._run_active_loop(
                task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw, 2, stages_hi, 4, 0,
                pre_rotated, fused_reduce,
                x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                w_base, live, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
            )
        elif live <= Int32(48):
            self._run_active_loop(
                task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw, 3, stages_hi, 4, 0,
                pre_rotated, fused_reduce,
                x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                w_base, live, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
            )
        else:
            self._run_active_loop(
                task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw, 4, stages_hi, 4, 0,
                pre_rotated, fused_reduce,
                x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                w_base, live, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
            )

    @cute.jit
    def _launch_reduce(
        self,
        partial: cute.Tensor, svh: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        use_1w: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        total_red = Int32(self.n128) * rows
        if cutlass.const_expr(use_1w or self.reduce_groups == 1):
            red_grid = min((total_red + Int32(1)) >> Int32(1), cta_limit)
            if cutlass.const_expr(live_rows_ptr is not None):
                self.kernel_reduce_egress_live_1w(
                    partial, svh, output, live_rows_ptr, rows
                ).launch(grid=(red_grid, 1, 1), block=(64, 1, 1), stream=stream)
            else:
                self.kernel_reduce_egress_1w(partial, svh, output, rows).launch(
                    grid=(red_grid, 1, 1), block=(64, 1, 1), stream=stream
                )
        else:
            red_grid = min(total_red, cta_limit)
            red_threads = self.reduce_groups * 32
            if cutlass.const_expr(live_rows_ptr is not None):
                self.kernel_reduce_egress_live_gw(
                    partial, svh, output, live_rows_ptr, rows
                ).launch(grid=(red_grid, 1, 1), block=(red_threads, 1, 1), stream=stream)
            else:
                self.kernel_reduce_egress_gw(partial, svh, output, rows).launch(
                    grid=(red_grid, 1, 1), block=(red_threads, 1, 1), stream=stream
                )

    @cute.jit
    def _launch_exact_mode(
        self,
        x: cute.Tensor, suh: cute.Tensor, x_rot: cute.Tensor, payload: cute.Tensor,
        svh: cute.Tensor, partial: cute.Tensor, counters: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        nw: cutlass.Constexpr,
        active: cutlass.Constexpr,
        use_pre_rot: cutlass.Constexpr,
        use_par_red: cutlass.Constexpr,
        use_1w_red: cutlass.Constexpr,
    ):
        if cutlass.const_expr(use_pre_rot):
            ing_tasks = Int32(self.k128) * ((rows + Int32(3)) >> Int32(2))
            ing_grid = min(ing_tasks, cta_limit)
            self.kernel_ingress(x, suh, x_rot, rows).launch(
                grid=(ing_grid, 1, 1), block=(128, 1, 1), stream=stream
            )
        grid_x = min(Int32(self.n128 * (8 // nw) * self.splits), cta_limit)
        mb = self._min_blocks_for(nw, active)
        self.kernel_exact(
            x, suh, x_rot, payload, svh, partial, counters, output,
            rows, nw, active, use_pre_rot, not use_par_red,
        ).launch(
            grid=(grid_x, 1, 1), block=(nw * 32, 1, 1), min_blocks_per_mp=mb, stream=stream
        )
        if cutlass.const_expr(use_par_red):
            self._launch_reduce(partial, svh, output, rows, cta_limit, stream, use_1w_red)

    @cute.jit
    def _launch_exact_bucket(
        self,
        x: cute.Tensor, suh: cute.Tensor, x_rot: cute.Tensor, payload: cute.Tensor,
        svh: cute.Tensor, partial: cute.Tensor, counters: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        active: cutlass.Constexpr,
    ):
        if cutlass.const_expr(active == 0):
            # Clean sub-M8 threshold evaluation across (1, 2, 4, 8) without duplicate kernels
            def _cfg(m_sub: int):
                nw = self._nw_for_bucket(m_sub)
                up = (self.splits > 1) or (nw == 4)
                pr = m_sub > self.pre_rot_thresh
                rd = up and (m_sub > self.par_red_thresh)
                r1 = self.reduce_groups == 1
                return (nw, pr, rd, r1)

            c1, c2, c4, c8 = _cfg(1), _cfg(2), _cfg(4), _cfg(8)
            if cutlass.const_expr(c1 == c2 == c4 == c8):
                self._launch_exact_mode(
                    x, suh, x_rot, payload, svh, partial, counters, output,
                    rows, cta_limit, stream, c8[0], 0, c8[1], c8[2], c8[3],
                )
            elif cutlass.const_expr(c2 == c4 == c8):
                if rows <= Int32(1):
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c1[0], 0, c1[1], c1[2], c1[3],
                    )
                else:
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c8[0], 0, c8[1], c8[2], c8[3],
                    )
            elif cutlass.const_expr(c1 == c2 and c4 == c8):
                if rows <= Int32(2):
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c2[0], 0, c2[1], c2[2], c2[3],
                    )
                else:
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c8[0], 0, c8[1], c8[2], c8[3],
                    )
            elif cutlass.const_expr(c1 == c2 == c4):
                if rows <= Int32(4):
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c4[0], 0, c4[1], c4[2], c4[3],
                    )
                else:
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c8[0], 0, c8[1], c8[2], c8[3],
                    )
            else:
                if rows <= Int32(1):
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c1[0], 0, c1[1], c1[2], c1[3],
                    )
                elif rows <= Int32(2):
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c2[0], 0, c2[1], c2[2], c2[3],
                    )
                elif rows <= Int32(4):
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c4[0], 0, c4[1], c4[2], c4[3],
                    )
                else:
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c8[0], 0, c8[1], c8[2], c8[3],
                    )
        else:
            bucket_max = 16 * active
            nw = self._nw_for_bucket(bucket_max)
            up = (self.splits > 1) or (nw == 4)
            use_pre_rot = bucket_max > self.pre_rot_thresh
            use_par_red = up and (bucket_max > self.par_red_thresh)
            use_1w_red = self.reduce_groups == 1
            self._launch_exact_mode(
                x, suh, x_rot, payload, svh, partial, counters, output,
                rows, cta_limit, stream, nw, active, use_pre_rot, use_par_red, use_1w_red,
            )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        suh: cute.Tensor,
        x_rot: cute.Tensor,
        payload: cute.Tensor,
        svh: cute.Tensor,
        partial: cute.Tensor,
        counters: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            if cutlass.const_expr(live_rows_ptr is not None):
                nw_live = self.n_warps_hi
                up_live = (self.splits > 1) or (nw_live == 4)
                use_pre_rot_live = self.pre_rot_thresh < self.max_rows
                use_par_red_live = up_live and (self.par_red_thresh < self.max_rows)
                if cutlass.const_expr(use_pre_rot_live):
                    ing_tasks = Int32(self.k128) * ((rows + Int32(3)) >> Int32(2))
                    ing_grid = min(ing_tasks, cta_limit)
                    self.kernel_ingress_live(x, suh, x_rot, live_rows_ptr, rows).launch(
                        grid=(ing_grid, 1, 1), block=(128, 1, 1), stream=stream
                    )
                grid_x = min(Int32(self.n128 * (8 // nw_live) * self.splits), cta_limit)
                self.kernel_live(
                    x, suh, x_rot, payload, svh, partial, counters, output,
                    live_rows_ptr, rows, nw_live, use_pre_rot_live, not use_par_red_live,
                ).launch(
                    grid=(grid_x, 1, 1), block=(nw_live * 32, 1, 1), min_blocks_per_mp=2, stream=stream
                )
                if cutlass.const_expr(use_par_red_live):
                    self._launch_reduce(
                        partial, svh, output, rows, cta_limit, stream,
                        self.reduce_groups == 1, live_rows_ptr=live_rows_ptr,
                    )
            else:
                if rows <= Int32(8):
                    self._launch_exact_bucket(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, 0,
                    )
                elif rows <= Int32(16):
                    self._launch_exact_bucket(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, 1,
                    )
                elif rows <= Int32(32):
                    self._launch_exact_bucket(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, 2,
                    )
                elif rows <= Int32(48):
                    self._launch_exact_bucket(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, 3,
                    )
                else:
                    self._launch_exact_bucket(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, 4,
                    )
