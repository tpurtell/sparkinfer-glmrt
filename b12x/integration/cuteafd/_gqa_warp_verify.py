"""Shared SM120 warp-local GQA attention & coalesced verify primitives.

Provides bank-conflict-free Swizzle<3,3,3> warp MMA building blocks (QK, PV),
register-resident online softmax, direct vector epilogues, and warp-parallel
split-KV reductions for the CuteAFD GQA/SWA i8 decode & speculative verify kernels.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    fmax_f32,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_v4_u32,
    st_shared_u32,
)
from b12x.attention.dense_mla._math import exp2_approx

LOG2_E = 1.4426950408889634


@dsl_user_op
def rcp_approx_ftz_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Fast SM120 reciprocal approximation ``1 / val`` (FTZ)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bf16_round_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Round FP32 scalar to BF16 precision and widen back via ``cvt.rn.bf16``/``cvt.f32.bf16``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 tmp; cvt.rn.bf16.f32 tmp, $1; cvt.f32.bf16 $0, tmp; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def load_q_regs_slice(
    q_ptr: Int64,
    row0: Int64,
    t_local0: Int32,
    t_local1: Int32,
    head0: Int32,
    head1: Int32,
    valid0: Int32,
    valid1: Int32,
    tid: Int32,
    r_q0: cute.Tensor,
    r_q1: cute.Tensor,
    r_q2: cute.Tensor,
    r_q3: cute.Tensor,
    heads: cutlass.Constexpr,
    head_stride_elems: cutlass.Constexpr,
    slice_elems: cutlass.Constexpr,
    col_offset_elems: cutlass.Constexpr = 0,
):
    """Load a ``16 x slice_elems`` BF16 slice of Q directly into MMA A-fragment registers."""
    blks: cutlass.Constexpr = slice_elems // 16
    row_bytes: cutlass.Constexpr = head_stride_elems * 2
    base_off = Int64(col_offset_elems * 2) + Int64(tid * Int32(4))
    q_addr0 = q_ptr + ((row0 + Int64(t_local0)) * Int64(heads) + Int64(head0)) * Int64(row_bytes) + base_off
    q_addr1 = q_ptr + ((row0 + Int64(t_local1)) * Int64(heads) + Int64(head1)) * Int64(row_bytes) + base_off
    r_q0.fill(Uint32(0))
    r_q1.fill(Uint32(0))
    r_q2.fill(Uint32(0))
    r_q3.fill(Uint32(0))
    if valid0 != Int32(0):
        for blk in cutlass.range_constexpr(blks):
            r_q0[blk] = ld_global_nc_u32(q_addr0 + Int64(blk * 32))
            r_q2[blk] = ld_global_nc_u32(q_addr0 + Int64(blk * 32 + 16))
    if valid1 != Int32(0):
        for blk in cutlass.range_constexpr(blks):
            r_q1[blk] = ld_global_nc_u32(q_addr1 + Int64(blk * 32))
            r_q3[blk] = ld_global_nc_u32(q_addr1 + Int64(blk * 32 + 16))


@cute.jit
def qk_bf16_swiz_warp(
    r_q0: cute.Tensor,
    r_q1: cute.Tensor,
    r_q2: cute.Tensor,
    r_q3: cute.Tensor,
    acc_s: cute.Tensor,
    sk_stage_addr: Int32,
    b_row: Int32,
    b_chunk: Int32,
    d_elems: cutlass.Constexpr,
):
    """Compute ``16 x 64`` raw FP32 ``Q @ K^T`` from Swizzle<3,3,3> ``(64, d_elems)`` BF16 ``sK``."""
    slabs: cutlass.Constexpr = d_elems // 32
    row_bytes: cutlass.Constexpr = d_elems * 2
    nt_step_bytes: cutlass.Constexpr = 8 * row_bytes
    s_reg = [Float32(0.0) for _ in range(32)]
    for slab in cutlass.range_constexpr(slabs):
        swiz_c = (Int32(slab * 4) + b_chunk) ^ b_row
        base_addr = sk_stage_addr + b_row * Int32(row_bytes) + swiz_c * Int32(16)
        k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(base_addr)
        kb0 = slab * 2
        kb1 = slab * 2 + 1
        for nt in cutlass.range_constexpr(8):
            nk0, nk1, nk2, nk3 = k0, k1, k2, k3
            if const_expr(nt < 7):
                nk0, nk1, nk2, nk3 = ldmatrix_m8n8x4_b16(base_addr + Int32((nt + 1) * nt_step_bytes))
            (
                s_reg[nt * 4],
                s_reg[nt * 4 + 1],
                s_reg[nt * 4 + 2],
                s_reg[nt * 4 + 3],
            ) = mma_m16n8k16_f32_bf16(
                s_reg[nt * 4],
                s_reg[nt * 4 + 1],
                s_reg[nt * 4 + 2],
                s_reg[nt * 4 + 3],
                r_q0[kb0],
                r_q1[kb0],
                r_q2[kb0],
                r_q3[kb0],
                k0,
                k1,
            )
            (
                s_reg[nt * 4],
                s_reg[nt * 4 + 1],
                s_reg[nt * 4 + 2],
                s_reg[nt * 4 + 3],
            ) = mma_m16n8k16_f32_bf16(
                s_reg[nt * 4],
                s_reg[nt * 4 + 1],
                s_reg[nt * 4 + 2],
                s_reg[nt * 4 + 3],
                r_q0[kb1],
                r_q1[kb1],
                r_q2[kb1],
                r_q3[kb1],
                k2,
                k3,
            )
            k0, k1, k2, k3 = nk0, nk1, nk2, nk3
    for i in cutlass.range_constexpr(32):
        acc_s[i] = s_reg[i]


@cute.jit
def pv_bf16_rs_swiz_warp(
    p_u32: cute.Tensor,
    acc_o: cute.Tensor,
    sv_stage_addr: Int32,
    v_row: Int32,
    v_row_lo: Int32,
    v_chunk: Int32,
    d_elems: cutlass.Constexpr,
):
    """Register-sourced BF16 ``P @ V`` over Swizzle<3,3,3> ``(64, d_elems)`` BF16 ``sV``."""
    blks: cutlass.Constexpr = d_elems // 16
    row_bytes: cutlass.Constexpr = d_elems * 2
    o_elems: cutlass.Constexpr = d_elems // 2
    o_reg = [acc_o[i] for i in range(o_elems)]
    for ks in cutlass.range_constexpr(4):
        a0 = p_u32[ks * 4]
        a1 = p_u32[ks * 4 + 1]
        a2 = p_u32[ks * 4 + 2]
        a3 = p_u32[ks * 4 + 3]
        v_ks_row = sv_stage_addr + (Int32(ks * 16) + v_row) * Int32(row_bytes)
        swiz0 = v_chunk ^ v_row_lo
        v0, v1, v2, v3 = ldmatrix_m8n8x4_trans_b16(v_ks_row + swiz0 * Int32(16))
        for blk in cutlass.range_constexpr(blks):
            nv0, nv1, nv2, nv3 = v0, v1, v2, v3
            if const_expr(blk < blks - 1):
                nswiz = (Int32((blk + 1) * 2) + v_chunk) ^ v_row_lo
                nv0, nv1, nv2, nv3 = ldmatrix_m8n8x4_trans_b16(v_ks_row + nswiz * Int32(16))
            n0 = blk * 2
            o_reg[n0 * 4], o_reg[n0 * 4 + 1], o_reg[n0 * 4 + 2], o_reg[n0 * 4 + 3] = mma_m16n8k16_f32_bf16(
                o_reg[n0 * 4], o_reg[n0 * 4 + 1], o_reg[n0 * 4 + 2], o_reg[n0 * 4 + 3],
                a0, a1, a2, a3, v0, v1,
            )
            n1 = blk * 2 + 1
            o_reg[n1 * 4], o_reg[n1 * 4 + 1], o_reg[n1 * 4 + 2], o_reg[n1 * 4 + 3] = mma_m16n8k16_f32_bf16(
                o_reg[n1 * 4], o_reg[n1 * 4 + 1], o_reg[n1 * 4 + 2], o_reg[n1 * 4 + 3],
                a0, a1, a2, a3, v2, v3,
            )
            v0, v1, v2, v3 = nv0, nv1, nv2, nv3
    for i in cutlass.range_constexpr(o_elems):
        acc_o[i] = o_reg[i]


@cute.jit
def online_softmax_pack_warp_alpha(
    acc_s: cute.Tensor,
    acc_o: cute.Tensor,
    p_u32: cute.Tensor,
    m0_max: Float32,
    m1_max: Float32,
    l0_sum: Float32,
    l1_sum: Float32,
    scale_log2: Float32,
    o_nt_count: cutlass.Constexpr,
):
    """Exact online softmax returning ``(m0_max, m1_max, l0_sum, l1_sum, alpha0, alpha1)``."""
    rm0 = fmax_f32(acc_s[0], acc_s[1])
    rm1 = fmax_f32(acc_s[2], acc_s[3])
    for nt in cutlass.range_constexpr(1, 8):
        rm0 = fmax_f32(rm0, fmax_f32(acc_s[nt * 4], acc_s[nt * 4 + 1]))
        rm1 = fmax_f32(rm1, fmax_f32(acc_s[nt * 4 + 2], acc_s[nt * 4 + 3]))
    for off in (1, 2):
        rm0 = fmax_f32(rm0, cute.arch.shuffle_sync_bfly(rm0, offset=off))
        rm1 = fmax_f32(rm1, cute.arch.shuffle_sync_bfly(rm1, offset=off))

    rm0_log2 = cutlass.select_(rm0 == -Float32.inf, -Float32.inf, rm0 * scale_log2)
    rm1_log2 = cutlass.select_(rm1 == -Float32.inf, -Float32.inf, rm1 * scale_log2)
    new_m0 = fmax_f32(m0_max, rm0_log2)
    new_m1 = fmax_f32(m1_max, rm1_log2)
    safe_m0 = cutlass.select_(new_m0 == -Float32.inf, Float32(0.0), new_m0)
    safe_m1 = cutlass.select_(new_m1 == -Float32.inf, Float32(0.0), new_m1)

    alpha0 = exp2_approx(m0_max - safe_m0)
    alpha1 = exp2_approx(m1_max - safe_m1)
    l0_sum = l0_sum * alpha0
    l1_sum = l1_sum * alpha1
    if cute.arch.vote_any_sync(alpha0 != Float32(1.0)):
        for nt in cutlass.range_constexpr(o_nt_count):
            acc_o[nt * 4] = acc_o[nt * 4] * alpha0
            acc_o[nt * 4 + 1] = acc_o[nt * 4 + 1] * alpha0
    if cute.arch.vote_any_sync(alpha1 != Float32(1.0)):
        for nt in cutlass.range_constexpr(o_nt_count):
            acc_o[nt * 4 + 2] = acc_o[nt * 4 + 2] * alpha1
            acc_o[nt * 4 + 3] = acc_o[nt * 4 + 3] * alpha1

    m0_max = new_m0
    m1_max = new_m1

    s0_add = Float32(0.0)
    s1_add = Float32(0.0)
    for ks in cutlass.range_constexpr(4):
        nt0 = ks * 2
        nt1 = ks * 2 + 1
        p00 = exp2_approx(acc_s[nt0 * 4] * scale_log2 - safe_m0)
        p01 = exp2_approx(acc_s[nt0 * 4 + 1] * scale_log2 - safe_m0)
        p10 = exp2_approx(acc_s[nt0 * 4 + 2] * scale_log2 - safe_m1)
        p11 = exp2_approx(acc_s[nt0 * 4 + 3] * scale_log2 - safe_m1)
        q00 = exp2_approx(acc_s[nt1 * 4] * scale_log2 - safe_m0)
        q01 = exp2_approx(acc_s[nt1 * 4 + 1] * scale_log2 - safe_m0)
        q10 = exp2_approx(acc_s[nt1 * 4 + 2] * scale_log2 - safe_m1)
        q11 = exp2_approx(acc_s[nt1 * 4 + 3] * scale_log2 - safe_m1)
        s0_add = s0_add + (p00 + p01) + (q00 + q01)
        s1_add = s1_add + (p10 + p11) + (q10 + q11)
        p_u32[ks * 4] = pack_f32x2_to_bfloat2(p00, p01)
        p_u32[ks * 4 + 1] = pack_f32x2_to_bfloat2(p10, p11)
        p_u32[ks * 4 + 2] = pack_f32x2_to_bfloat2(q00, q01)
        p_u32[ks * 4 + 3] = pack_f32x2_to_bfloat2(q10, q11)
    l0_sum = l0_sum + s0_add
    l1_sum = l1_sum + s1_add
    return m0_max, m1_max, l0_sum, l1_sum, alpha0, alpha1


@cute.jit
def online_softmax_pack_warp(
    acc_s: cute.Tensor,
    acc_o: cute.Tensor,
    p_u32: cute.Tensor,
    m0_max: Float32,
    m1_max: Float32,
    l0_sum: Float32,
    l1_sum: Float32,
    scale_log2: Float32,
    o_nt_count: cutlass.Constexpr,
):
    """Exact online softmax over ``16 x 64`` ``acc_s``, rescale ``acc_o``, pack BF16 ``p_u32``."""
    m0_max, m1_max, l0_sum, l1_sum, _, _ = online_softmax_pack_warp_alpha(
        acc_s, acc_o, p_u32, m0_max, m1_max, l0_sum, l1_sum, scale_log2, o_nt_count
    )
    return m0_max, m1_max, l0_sum, l1_sum


@cute.jit
def finalize_scale_warp(
    m0_max: Float32,
    m1_max: Float32,
    l0_sum: Float32,
    l1_sum: Float32,
    valid0: Int32,
    valid1: Int32,
    sink0_log2: Float32,
    sink1_log2: Float32,
    has_sink: cutlass.Constexpr,
):
    """Reduce warp row sums across 4-lane groups and return ``(inv0, inv1, lse0, lse1)``."""
    for off in (1, 2):
        l0_sum = l0_sum + cute.arch.shuffle_sync_bfly(l0_sum, offset=off)
        l1_sum = l1_sum + cute.arch.shuffle_sync_bfly(l1_sum, offset=off)

    inv0 = Float32(0.0)
    lse0 = -Float32.inf
    if valid0 != Int32(0):
        if const_expr(has_sink):
            top0 = fmax_f32(m0_max, sink0_log2)
            res0 = exp2_approx(m0_max - top0)
            denom0 = l0_sum * res0 + exp2_approx(sink0_log2 - top0)
            bad0 = (denom0 == Float32(0.0)) | (denom0 != denom0)
            safe_d0 = cutlass.select_(bad0, Float32(1.0), denom0)
            inv0 = cutlass.select_(bad0, Float32(0.0), res0 * rcp_approx_ftz_f32(safe_d0))
            lse0 = cutlass.select_(
                bad0, -Float32.inf, (top0 + cute.math.log2(safe_d0, fastmath=True)) * Float32(1.0 / LOG2_E)
            )
        else:
            bad0 = (l0_sum == Float32(0.0)) | (l0_sum != l0_sum)
            safe_d0 = cutlass.select_(bad0, Float32(1.0), l0_sum)
            inv0 = cutlass.select_(bad0, Float32(0.0), rcp_approx_ftz_f32(safe_d0))
            lse0 = cutlass.select_(
                bad0, -Float32.inf, (m0_max + cute.math.log2(safe_d0, fastmath=True)) * Float32(1.0 / LOG2_E)
            )

    inv1 = Float32(0.0)
    lse1 = -Float32.inf
    if valid1 != Int32(0):
        if const_expr(has_sink):
            top1 = fmax_f32(m1_max, sink1_log2)
            res1 = exp2_approx(m1_max - top1)
            denom1 = l1_sum * res1 + exp2_approx(sink1_log2 - top1)
            bad1 = (denom1 == Float32(0.0)) | (denom1 != denom1)
            safe_d1 = cutlass.select_(bad1, Float32(1.0), denom1)
            inv1 = cutlass.select_(bad1, Float32(0.0), res1 * rcp_approx_ftz_f32(safe_d1))
            lse1 = cutlass.select_(
                bad1, -Float32.inf, (top1 + cute.math.log2(safe_d1, fastmath=True)) * Float32(1.0 / LOG2_E)
            )
        else:
            bad1 = (l1_sum == Float32(0.0)) | (l1_sum != l1_sum)
            safe_d1 = cutlass.select_(bad1, Float32(1.0), l1_sum)
            inv1 = cutlass.select_(bad1, Float32(0.0), rcp_approx_ftz_f32(safe_d1))
            lse1 = cutlass.select_(
                bad1, -Float32.inf, (m1_max + cute.math.log2(safe_d1, fastmath=True)) * Float32(1.0 / LOG2_E)
            )

    return inv0, inv1, lse0, lse1


@cute.jit
def qk_bf16_swiz_warp_d256_n32(
    r_q0: cute.Tensor,
    r_q1: cute.Tensor,
    r_q2: cute.Tensor,
    r_q3: cute.Tensor,
    acc_s: cute.Tensor,
    sk0_addr: Int32,
    sk1_addr: Int32,
    b_row: Int32,
    b_chunk: Int32,
):
    """Compute ``16 x 32`` FP32 ``Q @ K^T`` for ``D=256`` from two Swizzle<3,3,3> ``(32, 128)`` ``sK`` halves."""
    s_reg = [Float32(0.0) for _ in range(16)]
    for half in cutlass.range_constexpr(2):
        sk_addr = sk0_addr if const_expr(half == 0) else sk1_addr
        kb_base = half * 8
        for slab in cutlass.range_constexpr(4):
            swiz_c = (Int32(slab * 4) + b_chunk) ^ b_row
            base_addr = sk_addr + b_row * Int32(256) + swiz_c * Int32(16)
            k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(base_addr)
            kb0 = kb_base + slab * 2
            kb1 = kb0 + 1
            for nt in cutlass.range_constexpr(4):
                nk0, nk1, nk2, nk3 = k0, k1, k2, k3
                if const_expr(nt < 3):
                    nk0, nk1, nk2, nk3 = ldmatrix_m8n8x4_b16(base_addr + Int32((nt + 1) * 2048))
                (
                    s_reg[nt * 4],
                    s_reg[nt * 4 + 1],
                    s_reg[nt * 4 + 2],
                    s_reg[nt * 4 + 3],
                ) = mma_m16n8k16_f32_bf16(
                    s_reg[nt * 4],
                    s_reg[nt * 4 + 1],
                    s_reg[nt * 4 + 2],
                    s_reg[nt * 4 + 3],
                    r_q0[kb0],
                    r_q1[kb0],
                    r_q2[kb0],
                    r_q3[kb0],
                    k0,
                    k1,
                )
                (
                    s_reg[nt * 4],
                    s_reg[nt * 4 + 1],
                    s_reg[nt * 4 + 2],
                    s_reg[nt * 4 + 3],
                ) = mma_m16n8k16_f32_bf16(
                    s_reg[nt * 4],
                    s_reg[nt * 4 + 1],
                    s_reg[nt * 4 + 2],
                    s_reg[nt * 4 + 3],
                    r_q0[kb1],
                    r_q1[kb1],
                    r_q2[kb1],
                    r_q3[kb1],
                    k2,
                    k3,
                )
                k0, k1, k2, k3 = nk0, nk1, nk2, nk3
    for i in cutlass.range_constexpr(16):
        acc_s[i] = s_reg[i]


@cute.jit
def online_softmax_pack_warp_n32_sp(
    acc_s: cute.Tensor,
    acc_o: cute.Tensor,
    sp_group_base: Int32,
    lane: Int32,
    m0_max: Float32,
    m1_max: Float32,
    l0_sum: Float32,
    l1_sum: Float32,
    scale_log2: Float32,
    o_nt_count: cutlass.Constexpr,
):
    """Online softmax over ``16 x 32`` ``acc_s``, store BF16 ``P`` into ``s_p``, return ``(m0, m1, l0, l1, a0, a1)``."""
    group_id = lane >> Int32(2)
    tid = lane & Int32(3)
    rm0 = fmax_f32(acc_s[0], acc_s[1])
    rm1 = fmax_f32(acc_s[2], acc_s[3])
    for nt in cutlass.range_constexpr(1, 4):
        rm0 = fmax_f32(rm0, fmax_f32(acc_s[nt * 4], acc_s[nt * 4 + 1]))
        rm1 = fmax_f32(rm1, fmax_f32(acc_s[nt * 4 + 2], acc_s[nt * 4 + 3]))
    for off in (1, 2):
        rm0 = fmax_f32(rm0, cute.arch.shuffle_sync_bfly(rm0, offset=off))
        rm1 = fmax_f32(rm1, cute.arch.shuffle_sync_bfly(rm1, offset=off))

    rm0_log2 = cutlass.select_(rm0 == -Float32.inf, -Float32.inf, rm0 * scale_log2)
    rm1_log2 = cutlass.select_(rm1 == -Float32.inf, -Float32.inf, rm1 * scale_log2)
    new_m0 = fmax_f32(m0_max, rm0_log2)
    new_m1 = fmax_f32(m1_max, rm1_log2)
    safe_m0 = cutlass.select_(new_m0 == -Float32.inf, Float32(0.0), new_m0)
    safe_m1 = cutlass.select_(new_m1 == -Float32.inf, Float32(0.0), new_m1)

    alpha0 = exp2_approx(m0_max - safe_m0)
    alpha1 = exp2_approx(m1_max - safe_m1)
    l0_sum = l0_sum * alpha0
    l1_sum = l1_sum * alpha1
    if cute.arch.vote_any_sync(alpha0 != Float32(1.0)):
        for nt in cutlass.range_constexpr(o_nt_count):
            acc_o[nt * 4] = acc_o[nt * 4] * alpha0
            acc_o[nt * 4 + 1] = acc_o[nt * 4 + 1] * alpha0
    if cute.arch.vote_any_sync(alpha1 != Float32(1.0)):
        for nt in cutlass.range_constexpr(o_nt_count):
            acc_o[nt * 4 + 2] = acc_o[nt * 4 + 2] * alpha1
            acc_o[nt * 4 + 3] = acc_o[nt * 4 + 3] * alpha1

    m0_max = new_m0
    m1_max = new_m1

    swiz_row0 = (group_id >> Int32(1)) & Int32(3)
    swiz_row1 = ((group_id + Int32(8)) >> Int32(1)) & Int32(3)
    row0_off = sp_group_base + group_id * Int32(64) + tid * Int32(4)
    row1_off = sp_group_base + (group_id + Int32(8)) * Int32(64) + tid * Int32(4)

    s0_add = Float32(0.0)
    s1_add = Float32(0.0)
    for ks in cutlass.range_constexpr(2):
        nt0 = ks * 2
        nt1 = ks * 2 + 1
        p00 = exp2_approx(acc_s[nt0 * 4] * scale_log2 - safe_m0)
        p01 = exp2_approx(acc_s[nt0 * 4 + 1] * scale_log2 - safe_m0)
        p10 = exp2_approx(acc_s[nt0 * 4 + 2] * scale_log2 - safe_m1)
        p11 = exp2_approx(acc_s[nt0 * 4 + 3] * scale_log2 - safe_m1)
        q00 = exp2_approx(acc_s[nt1 * 4] * scale_log2 - safe_m0)
        q01 = exp2_approx(acc_s[nt1 * 4 + 1] * scale_log2 - safe_m0)
        q10 = exp2_approx(acc_s[nt1 * 4 + 2] * scale_log2 - safe_m1)
        q11 = exp2_approx(acc_s[nt1 * 4 + 3] * scale_log2 - safe_m1)
        s0_add = s0_add + (p00 + p01) + (q00 + q01)
        s1_add = s1_add + (p10 + p11) + (q10 + q11)
        c_even = Int32(ks * 2)
        c_odd = Int32(ks * 2 + 1)
        st_shared_u32(row0_off + (c_even ^ swiz_row0) * Int32(16), pack_f32x2_to_bfloat2(p00, p01))
        st_shared_u32(row1_off + (c_even ^ swiz_row1) * Int32(16), pack_f32x2_to_bfloat2(p10, p11))
        st_shared_u32(row0_off + (c_odd ^ swiz_row0) * Int32(16), pack_f32x2_to_bfloat2(q00, q01))
        st_shared_u32(row1_off + (c_odd ^ swiz_row1) * Int32(16), pack_f32x2_to_bfloat2(q10, q11))
    l0_sum = l0_sum + s0_add
    l1_sum = l1_sum + s1_add
    return m0_max, m1_max, l0_sum, l1_sum, alpha0, alpha1


@cute.jit
def pv_bf16_sp_swiz_warp_n32_q64(
    sp_group_base: Int32,
    acc_o: cute.Tensor,
    sv_half_base: Int32,
    lane: Int32,
    v_row: Int32,
    v_row_lo: Int32,
    v_chunk: Int32,
    d_quarter_half: Int32,
):
    """Shared-P BF16 ``P @ V`` over ``(32, 64)`` quarter-D slice (`acc_o` has 32 FP32 regs)."""
    o_reg = [acc_o[i] for i in range(32)]
    sp_row = lane & Int32(15)
    sp_col_half = lane >> Int32(4)
    sp_swiz_row = (sp_row >> Int32(1)) & Int32(3)
    blk_base = d_quarter_half * Int32(4)
    for ks in cutlass.range_constexpr(2):
        p_col_chunk = Int32(ks * 2) + sp_col_half
        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
            sp_group_base + sp_row * Int32(64) + (p_col_chunk ^ sp_swiz_row) * Int32(16)
        )
        v_ks_row = sv_half_base + (Int32(ks * 16) + v_row) * Int32(256)
        swiz0 = (blk_base * Int32(2) + v_chunk) ^ v_row_lo
        v0, v1, v2, v3 = ldmatrix_m8n8x4_trans_b16(v_ks_row + swiz0 * Int32(16))
        for blk in cutlass.range_constexpr(4):
            nv0, nv1, nv2, nv3 = v0, v1, v2, v3
            if const_expr(blk < 3):
                nswiz = ((blk_base + Int32(blk + 1)) * Int32(2) + v_chunk) ^ v_row_lo
                nv0, nv1, nv2, nv3 = ldmatrix_m8n8x4_trans_b16(v_ks_row + nswiz * Int32(16))
            n0 = blk * 2
            o_reg[n0 * 4], o_reg[n0 * 4 + 1], o_reg[n0 * 4 + 2], o_reg[n0 * 4 + 3] = mma_m16n8k16_f32_bf16(
                o_reg[n0 * 4], o_reg[n0 * 4 + 1], o_reg[n0 * 4 + 2], o_reg[n0 * 4 + 3],
                a0, a1, a2, a3, v0, v1,
            )
            n1 = blk * 2 + 1
            o_reg[n1 * 4], o_reg[n1 * 4 + 1], o_reg[n1 * 4 + 2], o_reg[n1 * 4 + 3] = mma_m16n8k16_f32_bf16(
                o_reg[n1 * 4], o_reg[n1 * 4 + 1], o_reg[n1 * 4 + 2], o_reg[n1 * 4 + 3],
                a0, a1, a2, a3, v2, v3,
            )
            v0, v1, v2, v3 = nv0, nv1, nv2, nv3
    for i in cutlass.range_constexpr(32):
        acc_o[i] = o_reg[i]
