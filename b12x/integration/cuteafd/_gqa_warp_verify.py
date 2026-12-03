"""Shared SM120 warp-local GQA attention & coalesced verify primitives.

Provides bank-conflict-free Swizzle<3,3,3> warp MMA building blocks (QK, PV),
register-resident online softmax, direct vector epilogues, and warp-parallel
split-KV reductions for the CuteAFD GQA/SWA i8 decode & speculative verify kernels.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    fmax_f32,
    ld_global_nc_u32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2,
    st_shared_f32,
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


@dsl_user_op
def st_shared_i64_off(smem_addr: Int32, byte_off: int, val: Int64, *, loc=None, ip=None):
    """Store signed 64-bit integer to shared memory at constant ``byte_off``."""
    off = int(byte_off)
    asm = f"st.shared.s64 [$0+{off}], $1;" if off else "st.shared.s64 [$0], $1;"
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
        asm,
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_i64_off(smem_addr: Int32, byte_off: int, *, loc=None, ip=None) -> Int64:
    """Load signed 64-bit integer from shared memory at constant ``byte_off``."""
    off = int(byte_off)
    asm = f"ld.shared.s64 $0, [$1+{off}];" if off else "ld.shared.s64 $0, [$1];"
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            asm,
            "=l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_i64(smem_addr: Int32, val: Int64, *, loc=None, ip=None):
    """Store signed 64-bit integer to shared memory at ``smem_addr``."""
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
        "st.shared.s64 [$0], $1;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_i64(smem_addr: Int32, *, loc=None, ip=None) -> Int64:
    """Load signed 64-bit integer from shared memory at ``smem_addr``."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.s64 $0, [$1];",
            "=l,r",
            has_side_effects=True,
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
def load_q_regs_m0_slice(
    q_ptr: Int64,
    row0: Int64,
    t_local0: Int32,
    head0: Int32,
    valid0: Int32,
    tid: Int32,
    r_q0: cute.Tensor,
    r_q2: cute.Tensor,
    heads: cutlass.Constexpr,
    head_stride_elems: cutlass.Constexpr,
    slice_elems: cutlass.Constexpr,
    col_offset_elems: cutlass.Constexpr = 0,
):
    """Load an ``8 x slice_elems`` (``m0`` only) BF16 slice of Q directly into MMA A-fragment registers."""
    blks: cutlass.Constexpr = slice_elems // 16
    row_bytes: cutlass.Constexpr = head_stride_elems * 2
    base_off = Int64(col_offset_elems * 2) + Int64(tid * Int32(4))
    q_addr0 = q_ptr + ((row0 + Int64(t_local0)) * Int64(heads) + Int64(head0)) * Int64(row_bytes) + base_off
    if valid0 != Int32(0):
        for blk in cutlass.range_constexpr(blks):
            r_q0[blk] = ld_global_nc_u32(q_addr0 + Int64(blk * 32))
            r_q2[blk] = ld_global_nc_u32(q_addr0 + Int64(blk * 32 + 16))
    else:
        r_q0.fill(Uint32(0))
        r_q2.fill(Uint32(0))


@cute.jit
def qk_bf16_swiz_warp_m0(
    r_q0: cute.Tensor,
    r_q2: cute.Tensor,
    acc_s16: cute.Tensor,
    sk_stage_addr: Int32,
    b_row: Int32,
    b_chunk: Int32,
    d_elems: cutlass.Constexpr,
):
    """Compute ``8 x 64`` (``m0`` only) FP32 ``Q @ K^T`` into compact ``16``-elem ``acc_s16``."""
    slabs: cutlass.Constexpr = d_elems // 32
    row_bytes: cutlass.Constexpr = d_elems * 2
    nt_step_bytes: cutlass.Constexpr = 8 * row_bytes
    s_reg = [Float32(0.0) for _ in range(16)]
    z = Float32(0.0)
    u0 = Uint32(0)
    for slab in cutlass.range_constexpr(slabs):
        swiz_c = (Int32(slab * 4) + b_chunk) ^ b_row
        base_addr = sk_stage_addr + b_row * Int32(row_bytes) + swiz_c * Int32(16)
        k0, k1, k2, k3 = _ldmatrix_m8n8x4_b16_off(base_addr, 0)
        kb0 = slab * 2
        kb1 = slab * 2 + 1
        for nt in cutlass.range_constexpr(8):
            nk0, nk1, nk2, nk3 = k0, k1, k2, k3
            if const_expr(nt < 7):
                nk0, nk1, nk2, nk3 = _ldmatrix_m8n8x4_b16_off(base_addr, (nt + 1) * nt_step_bytes)
            s_reg[nt * 2], s_reg[nt * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                s_reg[nt * 2], s_reg[nt * 2 + 1], z, z,
                r_q0[kb0], u0, r_q2[kb0], u0, k0, k1,
            )
            s_reg[nt * 2], s_reg[nt * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                s_reg[nt * 2], s_reg[nt * 2 + 1], z, z,
                r_q0[kb1], u0, r_q2[kb1], u0, k2, k3,
            )
            k0, k1, k2, k3 = nk0, nk1, nk2, nk3
    for i in cutlass.range_constexpr(16):
        acc_s16[i] = s_reg[i]


@dsl_user_op
def _ldmatrix_m8n8x4_b16_off(smem_addr: Int32, byte_offset: int = 0, *, loc=None, ip=None):
    """Issue ``ldmatrix.sync.aligned.m8n8.x4.shared.b16`` at ``smem_addr + byte_offset``."""
    off = int(byte_offset)
    addr = f"[$4+{off}]" if off else "[$4]"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$0, $1, $2, $3}}, {addr};",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldmatrix_m8n8x4_trans_b16_off(smem_addr: Int32, byte_offset: int = 0, *, loc=None, ip=None):
    """Issue ``ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16`` at ``smem_addr + byte_offset``."""
    off = int(byte_offset)
    addr = f"[$4+{off}]" if off else "[$4]"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        f"ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 {{$0, $1, $2, $3}}, {addr};",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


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
        k0, k1, k2, k3 = _ldmatrix_m8n8x4_b16_off(base_addr, 0)
        kb0 = slab * 2
        kb1 = slab * 2 + 1
        for nt in cutlass.range_constexpr(8):
            nk0, nk1, nk2, nk3 = k0, k1, k2, k3
            if const_expr(nt < 7):
                nk0, nk1, nk2, nk3 = _ldmatrix_m8n8x4_b16_off(base_addr, (nt + 1) * nt_step_bytes)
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
    prefetch_v: cutlass.Constexpr = True,
):
    """Register-sourced BF16 ``P @ V`` over Swizzle<3,3,3> ``(64, d_elems)`` BF16 ``sV``."""
    blks: cutlass.Constexpr = d_elems // 16
    row_bytes: cutlass.Constexpr = d_elems * 2
    o_elems: cutlass.Constexpr = d_elems // 2
    o_reg = [acc_o[i] for i in range(o_elems)]
    v_row_base = sv_stage_addr + v_row * Int32(row_bytes)
    v_col_addrs = [v_row_base + ((Int32(b * 2) + v_chunk) ^ v_row_lo) * Int32(16) for b in range(min(blks, 4))]
    for ks in cutlass.range_constexpr(4):
        a0 = p_u32[ks * 4]
        a1 = p_u32[ks * 4 + 1]
        a2 = p_u32[ks * 4 + 2]
        a3 = p_u32[ks * 4 + 3]
        ks_byte_off = ks * 16 * row_bytes
        if const_expr(prefetch_v):
            v0, v1, v2, v3 = _ldmatrix_m8n8x4_trans_b16_off(v_col_addrs[0], ks_byte_off)
            for blk in cutlass.range_constexpr(blks):
                nv0, nv1, nv2, nv3 = v0, v1, v2, v3
                if const_expr(blk < blks - 1):
                    nv0, nv1, nv2, nv3 = _ldmatrix_m8n8x4_trans_b16_off(
                        v_col_addrs[(blk + 1) & 3], ks_byte_off + ((blk + 1) >> 2) * 128
                    )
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
        else:
            for blk in cutlass.range_constexpr(blks):
                v0, v1, v2, v3 = _ldmatrix_m8n8x4_trans_b16_off(
                    v_col_addrs[blk & 3], ks_byte_off + (blk >> 2) * 128
                )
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
    o_base: cutlass.Constexpr = 0,
    write_row1=True,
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
            acc_o[o_base + nt * 4] = acc_o[o_base + nt * 4] * alpha0
            acc_o[o_base + nt * 4 + 1] = acc_o[o_base + nt * 4 + 1] * alpha0
    if cute.arch.vote_any_sync(alpha1 != Float32(1.0)):
        for nt in cutlass.range_constexpr(o_nt_count):
            acc_o[o_base + nt * 4 + 2] = acc_o[o_base + nt * 4 + 2] * alpha1
            acc_o[o_base + nt * 4 + 3] = acc_o[o_base + nt * 4 + 3] * alpha1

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
        st_shared_u32(row0_off + (c_odd ^ swiz_row0) * Int32(16), pack_f32x2_to_bfloat2(q00, q01))
        if write_row1:
            st_shared_u32(row1_off + (c_even ^ swiz_row1) * Int32(16), pack_f32x2_to_bfloat2(p10, p11))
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
    o_base: cutlass.Constexpr = 0,
):
    """Shared-P BF16 ``P @ V`` over ``(32, 64)`` quarter-D slice (`acc_o` has 32 FP32 regs)."""
    o_reg = [acc_o[o_base + i] for i in range(32)]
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
        acc_o[o_base + i] = o_reg[i]


@cute.jit
def online_softmax_pack_m0_n32_sp(
    acc_s: cute.Tensor,
    acc_o: cute.Tensor,
    sp_group_base: Int32,
    lane: Int32,
    m0_max: Float32,
    l0_sum: Float32,
    scale_log2: Float32,
    o_elems: cutlass.Constexpr = 16,
):
    """Single-row (``m0`` only, ``8 x 32``) online softmax storing BF16 ``P`` to Swizzle ``s_p``."""
    group_id = lane >> Int32(2)
    tid = lane & Int32(3)
    rm0 = fmax_f32(acc_s[0], acc_s[1])
    for nt in cutlass.range_constexpr(1, 4):
        rm0 = fmax_f32(rm0, fmax_f32(acc_s[nt * 4], acc_s[nt * 4 + 1]))
    for off in (1, 2):
        rm0 = fmax_f32(rm0, cute.arch.shuffle_sync_bfly(rm0, offset=off))

    rm0_log2 = cutlass.select_(rm0 == -Float32.inf, -Float32.inf, rm0 * scale_log2)
    new_m0 = fmax_f32(m0_max, rm0_log2)
    safe_m0 = cutlass.select_(new_m0 == -Float32.inf, Float32(0.0), new_m0)

    alpha0 = exp2_approx(m0_max - safe_m0)
    l0_sum = l0_sum * alpha0
    if cute.arch.vote_any_sync(alpha0 != Float32(1.0)):
        for i in cutlass.range_constexpr(o_elems):
            acc_o[i] = acc_o[i] * alpha0

    m0_max = new_m0
    swiz_row0 = (group_id >> Int32(1)) & Int32(3)
    row0_off = sp_group_base + group_id * Int32(64) + tid * Int32(4)

    s0_add = Float32(0.0)
    for ks in cutlass.range_constexpr(2):
        nt0 = ks * 2
        nt1 = ks * 2 + 1
        p00 = exp2_approx(acc_s[nt0 * 4] * scale_log2 - safe_m0)
        p01 = exp2_approx(acc_s[nt0 * 4 + 1] * scale_log2 - safe_m0)
        q00 = exp2_approx(acc_s[nt1 * 4] * scale_log2 - safe_m0)
        q01 = exp2_approx(acc_s[nt1 * 4 + 1] * scale_log2 - safe_m0)
        s0_add = s0_add + (p00 + p01) + (q00 + q01)
        c_even = Int32(ks * 2)
        c_odd = Int32(ks * 2 + 1)
        st_shared_u32(row0_off + (c_even ^ swiz_row0) * Int32(16), pack_f32x2_to_bfloat2(p00, p01))
        st_shared_u32(row0_off + (c_odd ^ swiz_row0) * Int32(16), pack_f32x2_to_bfloat2(q00, q01))
    l0_sum = l0_sum + s0_add
    return m0_max, l0_sum, alpha0


@cute.jit
def pv_bf16_sp_m0_swiz_warp_n32_q64(
    sp_group_base: Int32,
    acc_o: cute.Tensor,
    sv_half_base: Int32,
    lane: Int32,
    v_row: Int32,
    v_row_lo: Int32,
    v_chunk: Int32,
    d_quarter_half: Int32,
):
    """Single-row (``m0`` only) shared-P BF16 ``P @ V`` over ``(32, 64)`` quarter-D slice (``16`` FP32 regs)."""
    o_reg = [acc_o[i] for i in range(16)]
    sp_row = lane & Int32(7)
    sp_col_half = lane >> Int32(4)
    sp_swiz_row = (sp_row >> Int32(1)) & Int32(3)
    blk_base = d_quarter_half * Int32(4)
    v_row_base = sv_half_base + v_row * Int32(256)
    z = Float32(0.0)
    u0 = Uint32(0)
    for ks in cutlass.range_constexpr(2):
        p_col_chunk = Int32(ks * 2) + sp_col_half
        a0, _, a2, _ = _ldmatrix_m8n8x4_b16_off(
            sp_group_base + sp_row * Int32(64) + (p_col_chunk ^ sp_swiz_row) * Int32(16), 0
        )
        ks_byte_off = ks * 16 * 256
        v0, v1, v2, v3 = _ldmatrix_m8n8x4_trans_b16_off(
            v_row_base + (((blk_base * Int32(2) + v_chunk) ^ v_row_lo) * Int32(16)), ks_byte_off
        )
        for blk in cutlass.range_constexpr(4):
            nv0, nv1, nv2, nv3 = v0, v1, v2, v3
            if const_expr(blk < 3):
                nswiz = ((blk_base + Int32(blk + 1)) * Int32(2) + v_chunk) ^ v_row_lo
                nv0, nv1, nv2, nv3 = _ldmatrix_m8n8x4_trans_b16_off(v_row_base + nswiz * Int32(16), ks_byte_off)
            n0 = blk * 2
            o_reg[n0 * 2], o_reg[n0 * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                o_reg[n0 * 2], o_reg[n0 * 2 + 1], z, z, a0, u0, a2, u0, v0, v1,
            )
            n1 = blk * 2 + 1
            o_reg[n1 * 2], o_reg[n1 * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                o_reg[n1 * 2], o_reg[n1 * 2 + 1], z, z, a0, u0, a2, u0, v2, v3,
            )
            v0, v1, v2, v3 = nv0, nv1, nv2, nv3
    for i in cutlass.range_constexpr(16):
        acc_o[i] = o_reg[i]


@cute.jit
def online_softmax_pack_warp_n64_sp(
    acc_s: cute.Tensor,
    sp_base: Int32,
    s_scale_base: Int32,
    lane: Int32,
    m0_max: Float32,
    m1_max: Float32,
    l0_sum: Float32,
    l1_sum: Float32,
    scale_log2: Float32,
):
    """Online softmax over ``16 x 64`` ``acc_s`` writing BF16 ``P`` to Swizzle<3,3,3> ``s_p`` and alpha to ``s_scale``."""
    group_id = lane >> Int32(2)
    tid = lane & Int32(3)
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
    if tid == Int32(0):
        st_shared_f32(s_scale_base + group_id * Int32(4), alpha0)
        st_shared_f32(s_scale_base + (group_id + Int32(8)) * Int32(4), alpha1)

    m0_max = new_m0
    m1_max = new_m1

    swiz_row = group_id & Int32(7)
    row0_off = sp_base + group_id * Int32(128) + tid * Int32(4)
    row1_off = sp_base + (group_id + Int32(8)) * Int32(128) + tid * Int32(4)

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
        c_even = Int32(ks * 2)
        c_odd = Int32(ks * 2 + 1)
        st_shared_u32(row0_off + (c_even ^ swiz_row) * Int32(16), pack_f32x2_to_bfloat2(p00, p01))
        st_shared_u32(row1_off + (c_even ^ swiz_row) * Int32(16), pack_f32x2_to_bfloat2(p10, p11))
        st_shared_u32(row0_off + (c_odd ^ swiz_row) * Int32(16), pack_f32x2_to_bfloat2(q00, q01))
        st_shared_u32(row1_off + (c_odd ^ swiz_row) * Int32(16), pack_f32x2_to_bfloat2(q10, q11))
    l0_sum = l0_sum + s0_add
    l1_sum = l1_sum + s1_add
    return m0_max, m1_max, l0_sum, l1_sum


@cute.jit
def pv_bf16_sp_swiz_warp_n64_slice(
    sp_base: Int32,
    acc_o: cute.Tensor,
    sv_base: Int32,
    lane: Int32,
    v_row: Int32,
    v_row_lo: Int32,
    v_chunk: Int32,
    blk_base: Int32,
    d_elems: cutlass.Constexpr,
    slice_blks: cutlass.Constexpr,
):
    """Shared-P BF16 ``P @ V`` over ``(64, d_elems)`` for a ``slice_blks * 16`` column slice of ``V``."""
    row_bytes: cutlass.Constexpr = d_elems * 2
    o_elems: cutlass.Constexpr = slice_blks * 8
    o_reg = [acc_o[i] for i in range(o_elems)]
    sp_row = lane & Int32(15)
    sp_col_half = lane >> Int32(4)
    sp_swiz_row = sp_row & Int32(7)
    v_row_base = sv_base + v_row * Int32(row_bytes)
    v_addrs = [v_row_base + ((blk_base * Int32(2) + Int32(b * 2) + v_chunk) ^ v_row_lo) * Int32(16) for b in range(slice_blks)]
    for ks in cutlass.range_constexpr(4):
        p_col_chunk = Int32(ks * 2) + sp_col_half
        a0, a1, a2, a3 = _ldmatrix_m8n8x4_b16_off(
            sp_base + sp_row * Int32(128) + (p_col_chunk ^ sp_swiz_row) * Int32(16), 0
        )
        ks_byte_off = ks * 16 * row_bytes
        v0, v1, v2, v3 = _ldmatrix_m8n8x4_trans_b16_off(v_addrs[0], ks_byte_off)
        for blk in cutlass.range_constexpr(slice_blks):
            nv0, nv1, nv2, nv3 = v0, v1, v2, v3
            if const_expr(blk < slice_blks - 1):
                nv0, nv1, nv2, nv3 = _ldmatrix_m8n8x4_trans_b16_off(v_addrs[blk + 1], ks_byte_off)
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
def _online_softmax_pack_m0_n64_sp_impl(
    acc_s: cute.Tensor,
    sp_base: Int32,
    s_scale_base: Int32,
    lane: Int32,
    m0_max: Float32,
    l0_sum: Float32,
    scale_log2: Float32,
    stride: cutlass.Constexpr,
):
    """Shared implementation of single-row (``m0`` only, ``8 x 64``) online softmax into ``s_p``."""
    group_id = lane >> Int32(2)
    tid = lane & Int32(3)
    rm0 = fmax_f32(acc_s[0], acc_s[1])
    for nt in cutlass.range_constexpr(1, 8):
        rm0 = fmax_f32(rm0, fmax_f32(acc_s[nt * stride], acc_s[nt * stride + 1]))
    for off in (1, 2):
        rm0 = fmax_f32(rm0, cute.arch.shuffle_sync_bfly(rm0, offset=off))

    rm0_log2 = cutlass.select_(rm0 == -Float32.inf, -Float32.inf, rm0 * scale_log2)
    new_m0 = fmax_f32(m0_max, rm0_log2)
    safe_m0 = cutlass.select_(new_m0 == -Float32.inf, Float32(0.0), new_m0)

    alpha0 = exp2_approx(m0_max - safe_m0)
    l0_sum = l0_sum * alpha0
    if tid == Int32(0):
        st_shared_f32(s_scale_base + group_id * Int32(4), alpha0)

    m0_max = new_m0
    swiz_row = group_id & Int32(7)
    row0_off = sp_base + group_id * Int32(128) + tid * Int32(4)

    s0_add = Float32(0.0)
    for ks in cutlass.range_constexpr(4):
        nt0 = ks * 2
        nt1 = ks * 2 + 1
        p00 = exp2_approx(acc_s[nt0 * stride] * scale_log2 - safe_m0)
        p01 = exp2_approx(acc_s[nt0 * stride + 1] * scale_log2 - safe_m0)
        q00 = exp2_approx(acc_s[nt1 * stride] * scale_log2 - safe_m0)
        q01 = exp2_approx(acc_s[nt1 * stride + 1] * scale_log2 - safe_m0)
        s0_add = s0_add + (p00 + p01) + (q00 + q01)
        c_even = Int32(ks * 2)
        c_odd = Int32(ks * 2 + 1)
        st_shared_u32(row0_off + (c_even ^ swiz_row) * Int32(16), pack_f32x2_to_bfloat2(p00, p01))
        st_shared_u32(row0_off + (c_odd ^ swiz_row) * Int32(16), pack_f32x2_to_bfloat2(q00, q01))
    l0_sum = l0_sum + s0_add
    return m0_max, l0_sum


@cute.jit
def online_softmax_pack_m0_n64_sp(
    acc_s: cute.Tensor,
    sp_base: Int32,
    s_scale_base: Int32,
    lane: Int32,
    m0_max: Float32,
    l0_sum: Float32,
    scale_log2: Float32,
):
    """Single-row (``m0`` only, ``8 x 64``) online softmax storing BF16 ``P`` to Swizzle<3,3,3> ``s_p``."""
    return _online_softmax_pack_m0_n64_sp_impl(
        acc_s, sp_base, s_scale_base, lane, m0_max, l0_sum, scale_log2, 4
    )


@cute.jit
def online_softmax_pack_m0_n64_sp_16(
    acc_s16: cute.Tensor,
    sp_base: Int32,
    s_scale_base: Int32,
    lane: Int32,
    m0_max: Float32,
    l0_sum: Float32,
    scale_log2: Float32,
):
    """Compact 16-elem ``acc_s`` single-row (``m0`` only, ``8 x 64``) online softmax into ``s_p``."""
    return _online_softmax_pack_m0_n64_sp_impl(
        acc_s16, sp_base, s_scale_base, lane, m0_max, l0_sum, scale_log2, 2
    )


@cute.jit
def pv_bf16_sp_m0_swiz_warp_slice(
    sp_base: Int32,
    acc_o: cute.Tensor,
    sv_base: Int32,
    lane: Int32,
    v_row: Int32,
    v_row_lo: Int32,
    v_chunk: Int32,
    blk_base: Int32,
    d_elems: cutlass.Constexpr,
    slice_blks: cutlass.Constexpr,
    p_bottom_zeroed: cutlass.Constexpr = False,
):
    """Single-row (``m0`` only) shared-P BF16 ``P @ V`` over a ``slice_blks * 16`` slice of ``V``."""
    row_bytes: cutlass.Constexpr = d_elems * 2
    o_elems: cutlass.Constexpr = slice_blks * 4
    o_reg = [acc_o[i] for i in range(o_elems)]
    sp_row = lane & Int32(15 if p_bottom_zeroed else 7)
    sp_col_half = lane >> Int32(4)
    sp_swiz_row = sp_row & Int32(7)
    z = Float32(0.0)
    u0 = Uint32(0)
    v_row_base = sv_base + v_row * Int32(row_bytes)
    v_addrs = [v_row_base + ((blk_base * Int32(2) + Int32(b * 2) + v_chunk) ^ v_row_lo) * Int32(16) for b in range(slice_blks)]
    for ks in cutlass.range_constexpr(4):
        p_col_chunk = Int32(ks * 2) + sp_col_half
        a0, a1, a2, a3 = _ldmatrix_m8n8x4_b16_off(
            sp_base + sp_row * Int32(128) + (p_col_chunk ^ sp_swiz_row) * Int32(16), 0
        )
        pa1 = a1 if const_expr(p_bottom_zeroed) else u0
        pa3 = a3 if const_expr(p_bottom_zeroed) else u0
        ks_byte_off = ks * 16 * row_bytes
        v0, v1, v2, v3 = _ldmatrix_m8n8x4_trans_b16_off(v_addrs[0], ks_byte_off)
        for blk in cutlass.range_constexpr(slice_blks):
            nv0, nv1, nv2, nv3 = v0, v1, v2, v3
            if const_expr(blk < slice_blks - 1):
                nv0, nv1, nv2, nv3 = _ldmatrix_m8n8x4_trans_b16_off(v_addrs[blk + 1], ks_byte_off)
            n0 = blk * 2
            o_reg[n0 * 2], o_reg[n0 * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                o_reg[n0 * 2], o_reg[n0 * 2 + 1], z, z, a0, pa1, a2, pa3, v0, v1,
            )
            n1 = blk * 2 + 1
            o_reg[n1 * 2], o_reg[n1 * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                o_reg[n1 * 2], o_reg[n1 * 2 + 1], z, z, a0, pa1, a2, pa3, v2, v3,
            )
            v0, v1, v2, v3 = nv0, nv1, nv2, nv3
    for i in cutlass.range_constexpr(o_elems):
        acc_o[i] = o_reg[i]


@cute.jit
def finalize_scale_m0_warp(
    m0_max: Float32,
    l0_sum: Float32,
    valid0: Int32,
    sink0_log2: Float32,
    has_sink: cutlass.Constexpr,
):
    """Single-row (``m0`` only) warp reduction returning ``(inv0, lse0)``."""
    for off in (1, 2):
        l0_sum = l0_sum + cute.arch.shuffle_sync_bfly(l0_sum, offset=off)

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
    return inv0, lse0


@cute.jit
def qk_bf16_swiz_warp_d256_n32_splitq(
    r_q0: cute.Tensor,
    r_q1: cute.Tensor,
    r_q2: cute.Tensor,
    r_q3: cute.Tensor,
    sq_hi_base: Int32,
    m_grp: Int32,
    acc_s: cute.Tensor,
    sk0_addr: Int32,
    sk1_addr: Int32,
    lane: Int32,
    b_row: Int32,
    b_chunk: Int32,
    reg_half1_slabs: cutlass.Constexpr = 2,
    m_cap: cutlass.Constexpr = 24,
):
    """Compute ``16 x 32`` FP32 ``Q @ K^T`` for ``D=256`` with head slice in regs and tail in ``s_q_hi``."""
    s_reg = [Float32(0.0) for _ in range(16)]
    for slab in cutlass.range_constexpr(4):
        swiz_c = (Int32(slab * 4) + b_chunk) ^ b_row
        base_addr = sk0_addr + b_row * Int32(256) + swiz_c * Int32(16)
        k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(base_addr)
        kb0 = slab * 2
        kb1 = kb0 + 1
        for nt in cutlass.range_constexpr(4):
            nk0, nk1, nk2, nk3 = k0, k1, k2, k3
            if const_expr(nt < 3):
                nk0, nk1, nk2, nk3 = ldmatrix_m8n8x4_b16(base_addr + Int32((nt + 1) * 2048))
            s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3] = mma_m16n8k16_f32_bf16(
                s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3],
                r_q0[kb0], r_q1[kb0], r_q2[kb0], r_q3[kb0], k0, k1,
            )
            s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3] = mma_m16n8k16_f32_bf16(
                s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3],
                r_q0[kb1], r_q1[kb1], r_q2[kb1], r_q3[kb1], k2, k3,
            )
            k0, k1, k2, k3 = nk0, nk1, nk2, nk3

    for slab in cutlass.range_constexpr(reg_half1_slabs):
        swiz_c = (Int32(slab * 4) + b_chunk) ^ b_row
        base_addr = sk1_addr + b_row * Int32(256) + swiz_c * Int32(16)
        k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(base_addr)
        kb0 = 8 + slab * 2
        kb1 = kb0 + 1
        for nt in cutlass.range_constexpr(4):
            nk0, nk1, nk2, nk3 = k0, k1, k2, k3
            if const_expr(nt < 3):
                nk0, nk1, nk2, nk3 = ldmatrix_m8n8x4_b16(base_addr + Int32((nt + 1) * 2048))
            s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3] = mma_m16n8k16_f32_bf16(
                s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3],
                r_q0[kb0], r_q1[kb0], r_q2[kb0], r_q3[kb0], k0, k1,
            )
            s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3] = mma_m16n8k16_f32_bf16(
                s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3],
                r_q0[kb1], r_q1[kb1], r_q2[kb1], r_q3[kb1], k2, k3,
            )
            k0, k1, k2, k3 = nk0, nk1, nk2, nk3

    sq_width: cutlass.Constexpr = (4 - reg_half1_slabs) * 32
    sq_row_bytes: cutlass.Constexpr = sq_width * 2
    q_row_in_grp = lane & Int32(15)
    q_k_half = lane >> Int32(4)
    q_m = m_grp * Int32(16) + q_row_in_grp
    q_m_safe = cutlass.select_(q_m < Int32(m_cap), q_m, Int32(0))
    q_swiz = q_m_safe & Int32(7)
    q_row_addr = sq_hi_base + q_m_safe * Int32(sq_row_bytes)
    for sq_slab in cutlass.range_constexpr(4 - reg_half1_slabs):
        slab = reg_half1_slabs + sq_slab
        qc0 = (Int32(sq_slab * 4) + q_k_half) ^ q_swiz
        qc1 = (Int32(sq_slab * 4 + 2) + q_k_half) ^ q_swiz
        q0a, q1a, q2a, q3a = ldmatrix_m8n8x4_b16(q_row_addr + qc0 * Int32(16))
        q0b, q1b, q2b, q3b = ldmatrix_m8n8x4_b16(q_row_addr + qc1 * Int32(16))
        swiz_c = (Int32(slab * 4) + b_chunk) ^ b_row
        base_addr = sk1_addr + b_row * Int32(256) + swiz_c * Int32(16)
        k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(base_addr)
        for nt in cutlass.range_constexpr(4):
            nk0, nk1, nk2, nk3 = k0, k1, k2, k3
            if const_expr(nt < 3):
                nk0, nk1, nk2, nk3 = ldmatrix_m8n8x4_b16(base_addr + Int32((nt + 1) * 2048))
            s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3] = mma_m16n8k16_f32_bf16(
                s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3],
                q0a, q1a, q2a, q3a, k0, k1,
            )
            s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3] = mma_m16n8k16_f32_bf16(
                s_reg[nt * 4], s_reg[nt * 4 + 1], s_reg[nt * 4 + 2], s_reg[nt * 4 + 3],
                q0b, q1b, q2b, q3b, k2, k3,
            )
            k0, k1, k2, k3 = nk0, nk1, nk2, nk3
    for i in cutlass.range_constexpr(16):
        acc_s[i] = s_reg[i]
