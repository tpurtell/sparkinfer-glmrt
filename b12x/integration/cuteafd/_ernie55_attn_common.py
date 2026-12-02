"""Shared CuTe DSL primitives and helpers for ERNIE 5.5 Flash MLA-DSA & HCA SM120/SM121 kernels."""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    fmax_f32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x.attention.dense_mla._forward import _exit_thread
from b12x.attention.dense_mla._math import exp2_approx, log2_approx

_LN2 = math.log(2.0)
_LOG2E = math.log2(math.e)


@dsl_user_op
def ballot_sync(pred: Int32, *, loc=None, ip=None) -> Uint32:
    """Warp-wide predicate bitmask (`vote.sync.ballot.b32`)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(pred).ir_value(loc=loc, ip=ip)],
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
def ctz_u32(x: Uint32, *, loc=None, ip=None) -> Int32:
    """Count trailing zeros of nonzero u32 bitmask (`clz(brev(x))`)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ue8m0_zext_byte_to_fp32(byte: Uint32, *, loc=None, ip=None) -> Float32:
    """Expand zero-extended UE8M0 byte (1..254) to FP32 `2^(byte - 127)` (`0` -> `0.0`)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(byte).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 b; shl.b32 b, $1, 23; mov.b32 $0, b; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_v2_f32(
    smem_addr: Int32, v0: Float32, v1: Float32, *, loc=None, ip=None
):
    """Store 64 bits (2 x float32) to shared memory."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_v2_f32(
    smem_addr: Int32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Load 64 bits (2 x float32) from shared memory."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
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
def st_shared_v2_u32(
    smem_addr: Int32, v0: Uint32, v1: Uint32, *, loc=None, ip=None
):
    """Store 64 bits (2 x uint32) to shared memory."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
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


@cute.jit
def zero_smem_bytes(dst_addr: Int32, *, num_bytes: cutlass.Constexpr):
    """Zero ``num_bytes`` (multiple of 16, optionally +8) in shared memory."""
    z = Uint32(0)
    for i in cutlass.range(num_bytes // 16, unroll=4):
        st_shared_v4_u32(dst_addr + Int32(i) * Int32(16), z, z, z, z)
    if cutlass.const_expr(num_bytes % 16 == 8):
        st_shared_v2_u32(dst_addr + Int32((num_bytes // 16) * 16), z, z)


@cute.jit
def warp_sum_i32(value: Int32) -> Int32:
    for shift in cutlass.range_constexpr(5):
        value = value + Int32(cute.arch.shuffle_sync_bfly(value, offset=1 << shift))
    return value


@cute.jit
def write_empty_row_and_exit(
    out_ptr: cute.Pointer,
    lse_ptr: cute.Pointer,
    sink_ptr: cute.Pointer,
    query_row: Int32,
    head_base: Int32,
    num_heads: Int32,
    tid: Int32,
    *,
    hpb: cutlass.Constexpr,
    dim: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
):
    """Zero BF16 output row-head slice and emit exact Float32 sink LSE when length == 0."""
    # Total BF16 elements = hpb * dim; 16-byte stores cover 8 BF16 elements each.
    total_v4: cutlass.Constexpr = (hpb * dim) // 8
    vecs_per_head: cutlass.Constexpr = dim // 8
    out_base = Int64(out_ptr.toint()) + (Int64(query_row) * Int64(num_heads) + Int64(head_base)) * Int64(dim * 2)
    z = Uint32(0)
    idx = tid
    while idx < Int32(total_v4):
        st_global_v4_u32(out_base + Int64(idx) * Int64(16), z, z, z, z)
        idx = idx + Int32(num_threads)
    if tid < Int32(hpb):
        h = head_base + tid
        lse_addr = Int64(query_row) * Int64(num_heads) + Int64(h)
        lse_ptr[lse_addr] = Float32(sink_ptr[h])
    _exit_thread()


@cute.jit
def mbarrier_step_2wg_3stage(slot: Int32, phase: Int32):
    """Advance ``slot = (slot + 2) % 3`` and toggle ``phase`` when crossing a 3-chunk boundary."""
    next_slot = Int32(2)
    next_phase = phase
    if slot != Int32(0):
        next_slot = slot - Int32(1)
        next_phase = phase ^ Int32(1)
    return next_slot, next_phase


@cute.jit
def qk_mask_and_local_softmax_hpb8(
    qk0: Float32,
    qk1: Float32,
    valid_mask: Uint32,
    c0: Int32,
    c1: Int32,
    sm_scale_log2: Float32,
):
    """Mask & reduce 8-candidate-per-warp QK scores for ``hpb=8`` (m8 row)."""
    v0 = (valid_mask >> Uint32(c0)) & Uint32(1)
    v1 = (valid_mask >> Uint32(c1)) & Uint32(1)
    s0 = (qk0 * sm_scale_log2) if v0 != Uint32(0) else Float32(-1.0e30)
    s1 = (qk1 * sm_scale_log2) if v1 != Uint32(0) else Float32(-1.0e30)

    lmax = fmax_f32(s0, s1)
    lmax = fmax_f32(lmax, cute.arch.shuffle_sync_bfly(lmax, offset=2))
    lmax = fmax_f32(lmax, cute.arch.shuffle_sync_bfly(lmax, offset=1))

    p0 = exp2_approx(s0 - lmax) if (v0 != Uint32(0) and lmax > Float32(-1.0e29)) else Float32(0.0)
    p1 = exp2_approx(s1 - lmax) if (v1 != Uint32(0) and lmax > Float32(-1.0e29)) else Float32(0.0)
    lsum = p0 + p1
    lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=2)
    lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=1)
    return lmax, lsum, p0, p1


@cute.jit
def qk_mask_and_local_softmax_hpb16(
    qk0: Float32,
    qk1: Float32,
    qk2: Float32,
    qk3: Float32,
    valid_mask: Uint32,
    c0: Int32,
    c1: Int32,
    sm_scale_log2: Float32,
):
    """Mask & reduce 8-candidate-per-warp QK scores for ``hpb=16`` (two m8 head rows)."""
    v0 = (valid_mask >> Uint32(c0)) & Uint32(1)
    v1 = (valid_mask >> Uint32(c1)) & Uint32(1)
    s0 = (qk0 * sm_scale_log2) if v0 != Uint32(0) else Float32(-1.0e30)
    s2 = (qk2 * sm_scale_log2) if v0 != Uint32(0) else Float32(-1.0e30)
    s1 = (qk1 * sm_scale_log2) if v1 != Uint32(0) else Float32(-1.0e30)
    s3 = (qk3 * sm_scale_log2) if v1 != Uint32(0) else Float32(-1.0e30)

    lmax0 = fmax_f32(s0, s1)
    lmax1 = fmax_f32(s2, s3)
    lmax0 = fmax_f32(lmax0, cute.arch.shuffle_sync_bfly(lmax0, offset=2))
    lmax1 = fmax_f32(lmax1, cute.arch.shuffle_sync_bfly(lmax1, offset=2))
    lmax0 = fmax_f32(lmax0, cute.arch.shuffle_sync_bfly(lmax0, offset=1))
    lmax1 = fmax_f32(lmax1, cute.arch.shuffle_sync_bfly(lmax1, offset=1))

    p0 = exp2_approx(s0 - lmax0) if (v0 != Uint32(0) and lmax0 > Float32(-1.0e29)) else Float32(0.0)
    p1 = exp2_approx(s1 - lmax0) if (v1 != Uint32(0) and lmax0 > Float32(-1.0e29)) else Float32(0.0)
    p2 = exp2_approx(s2 - lmax1) if (v0 != Uint32(0) and lmax1 > Float32(-1.0e29)) else Float32(0.0)
    p3 = exp2_approx(s3 - lmax1) if (v1 != Uint32(0) and lmax1 > Float32(-1.0e29)) else Float32(0.0)
    lsum0 = p0 + p1
    lsum1 = p2 + p3
    lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=2)
    lsum1 = lsum1 + cute.arch.shuffle_sync_bfly(lsum1, offset=2)
    lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=1)
    lsum1 = lsum1 + cute.arch.shuffle_sync_bfly(lsum1, offset=1)
    return lmax0, lsum0, lmax1, lsum1, p0, p1, p2, p3


@cute.jit
def finalize_with_sink_log2(gmax2: Float32, gsum2: Float32, sink_val: Float32):
    """Overflow-safe fold of one trained attention sink logit into base-2 online state.

    Returns ``(alpha_acc, inv_denom, final_lse_ln)`` where ``out_el = acc_el * alpha_acc * inv_denom``
    and ``final_lse_ln`` is natural log. When ``gsum2 == 0.0`` (empty chunk/row), returns
    ``(0.0, 1.0, sink_val)`` identically.
    """
    alpha_acc = Float32(0.0)
    inv_denom = Float32(1.0)
    lse_ln = sink_val
    if gsum2 > Float32(0.0):
        sink_log2 = sink_val * Float32(_LOG2E)
        m_fin2 = fmax_f32(gmax2, sink_log2)
        alpha_acc = exp2_approx(gmax2 - m_fin2) if gmax2 > Float32(-1.0e29) else Float32(0.0)
        sink_w = exp2_approx(sink_log2 - m_fin2)
        denom = gsum2 * alpha_acc + sink_w
        inv_denom = Float32(1.0) / denom if denom > Float32(0.0) else Float32(0.0)
        lse_ln = (m_fin2 + log2_approx(denom)) * Float32(_LN2)
    return alpha_acc, inv_denom, lse_ln


@dsl_user_op
def u8x4_per_elem_asym_fmz_to_bf16x2x2(
    word: Uint32,
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    fmz0: Float32,
    fmz1: Float32,
    fmz2: Float32,
    fmz3: Float32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """``prmt``-widen 4 ``u8`` codes from 4 tokens with hoisted ``fmz_i = 2^23 + zp_i``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(s0).ir_value(loc=loc, ip=ip),
            Float32(s1).ir_value(loc=loc, ip=ip),
            Float32(s2).ir_value(loc=loc, ip=ip),
            Float32(s3).ir_value(loc=loc, ip=ip),
            Float32(fmz0).ir_value(loc=loc, ip=ip),
            Float32(fmz1).ir_value(loc=loc, ip=ip),
            Float32(fmz2).ir_value(loc=loc, ip=ip),
            Float32(fmz3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, $7;
            sub.f32 f1, f1, $8;
            sub.f32 f2, f2, $9;
            sub.f32 f3, f3, $10;
            mul.rn.f32 f0, f0, $3;
            mul.rn.f32 f1, f1, $4;
            mul.rn.f32 f2, f2, $5;
            mul.rn.f32 f3, f3, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f,f,f,f,f,f,f,f",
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
def lanemask_lt(*, loc=None, ip=None) -> Uint32:
    """Bitmask of lanes strictly less than the calling thread's lane ID."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %lanemask_lt;",
            "=r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def popc_u32(x: Uint32, *, loc=None, ip=None) -> Int32:
    """Population count of set bits in a 32-bit integer."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_u64(smem_addr: Int32, val: Int64, *, loc=None, ip=None):
    """Store 64-bit integer to shared memory (8-byte aligned)."""
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u64 [$0], $1;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_u64(smem_addr: Int32, *, loc=None, ip=None) -> Int64:
    """Load 64-bit integer from shared memory (8-byte aligned)."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u64 $0, [$1];",
            "=l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u8x4_per_elem_sub_fmz_to_bf16x2x2(
    word: Uint32,
    fmz0: Float32,
    fmz1: Float32,
    fmz2: Float32,
    fmz3: Float32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """``prmt``-widen 4 ``u8`` codes from 4 tokens as exact BF16 ``(q_i - zp_i)`` (scale prescaled in ``sm_p``)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(fmz0).ir_value(loc=loc, ip=ip),
            Float32(fmz1).ir_value(loc=loc, ip=ip),
            Float32(fmz2).ir_value(loc=loc, ip=ip),
            Float32(fmz3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, $3;
            sub.f32 f1, f1, $4;
            sub.f32 f2, f2, $5;
            sub.f32 f3, f3, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f,f,f,f",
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
def fence_mbarrier_init_release_cluster(*, loc=None, ip=None):
    """Order ``mbarrier.init`` writes before async proxy (``cp.async.bulk``) arrivals."""
    llvm.inline_asm(
        None,
        [],
        "fence.mbarrier_init.release.cluster;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
