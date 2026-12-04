"""Shared CuTe DSL primitives and helpers for ERNIE 5.5 Flash MLA-DSA & HCA SM120/SM121 kernels."""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bfloat2_habs2,
    bfloat2_hmax2,
    bfloat2_hmax_to_f32,
    div_full_f32,
    fmax_f32,
    half2_to_float2_scaled,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_v4_u32,
    pack_f32x2_to_bfloat2,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x.attention.dense_mla._forward import _exit_thread
from b12x.attention.dense_mla._math import exp2_approx, log2_approx
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

_LN2 = math.log(2.0)
_LOG2E = math.log2(math.e)
SCRATCH_ALIGN = 1024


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
def ld_shared_v2_f32(smem_addr: Int32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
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
def qk_mask_and_local_softmax_1row(
    qk0: Float32,
    qk1: Float32,
    valid_mask: Uint32,
    c0: Int32,
    c1: Int32,
    sm_scale_log2: Float32,
):
    """Mask & reduce 8-candidate-per-warp QK scores for one head row (parallel 8-warp split)."""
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
def _emit_16x512_u16_body(
    smem_base: Int32,
    dst_head0_ptr: Int64,
    dst_head_stride: Int64,
    w_in_wg: Int32,
    lane: Int32,
    *,
    heads_per_warp: cutlass.Constexpr,
):
    h_idx0 = w_in_wg * Int32(heads_per_warp)
    for h_delta in cutlass.range_constexpr(heads_per_warp):
        h_loc = h_idx0 + Int32(h_delta)
        h_xor = h_loc & Int32(7)
        sm_h = smem_base + h_loc * Int32(1024)
        dst_h = dst_head0_ptr + Int64(h_loc) * dst_head_stride
        for half_i in cutlass.range_constexpr(2):
            swiz_c = (Int32(half_i * 32) + lane) ^ h_xor
            v0, v1, v2, v3 = ld_shared_v4_u32(sm_h + swiz_c * Int32(16))
            st_global_v4_u32(dst_h + Int64(half_i * 512 + lane * 16), v0, v1, v2, v3)


@cute.jit
def coalesced_emit_16x512_u16_from_smem(
    kv_base_addr: Int32,
    dst_head0_ptr: Int64,
    dst_head_stride: Int64,
    w_in_wg: Int32,
    lane: Int32,
):
    """Barrier on staged 16x512 XOR-swizzled u16 SMEM and emit coalesced 128-bit stores."""
    cute.arch.barrier(barrier_id=3, number_of_threads=256)
    _emit_16x512_u16_body(kv_base_addr, dst_head0_ptr, dst_head_stride, w_in_wg, lane, heads_per_warp=2)


@cute.jit
def wg_barrier_128(wg: Int32):
    """Warpgroup-local 128-thread barrier (`barrier_id=3..6` for up to 4 warpgroups)."""
    if wg == Int32(0):
        cute.arch.barrier(barrier_id=3, number_of_threads=128)
    elif wg == Int32(1):
        cute.arch.barrier(barrier_id=4, number_of_threads=128)
    elif wg == Int32(2):
        cute.arch.barrier(barrier_id=5, number_of_threads=128)
    else:
        cute.arch.barrier(barrier_id=6, number_of_threads=128)


@cute.jit
def coalesced_emit_16x512_u16_from_smem_4warp(
    smem_base: Int32,
    dst_head0_ptr: Int64,
    dst_head_stride: Int64,
    wg: Int32,
    w_in_wg: Int32,
    lane: Int32,
):
    """Warpgroup-barrier on staged 16x512 XOR-swizzled u16 SMEM and emit 128-bit stores (4 warps)."""
    wg_barrier_128(wg)
    _emit_16x512_u16_body(smem_base, dst_head0_ptr, dst_head_stride, w_in_wg, lane, heads_per_warp=4)


@cute.jit
def coalesced_emit_8x512_u16_from_smem_4warp(
    smem_base: Int32,
    dst_head0_ptr: Int64,
    dst_head_stride: Int64,
    wg: Int32,
    w_in_wg: Int32,
    lane: Int32,
):
    """Warpgroup-barrier on staged 8x512 XOR-swizzled u16 SMEM and emit 128-bit stores (4 warps)."""
    wg_barrier_128(wg)
    _emit_16x512_u16_body(smem_base, dst_head0_ptr, dst_head_stride, w_in_wg, lane, heads_per_warp=2)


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
        inv_denom = div_full_f32(Float32(1.0), denom) if denom > Float32(0.0) else Float32(0.0)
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
def red_or_shared_u32(
    smem_addr: Int32,
    val: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Atomic bitwise-OR reduction into shared memory ``u32``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "red.shared.or.b32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def f16x2_has_tiny_oct(
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    w4: Uint32,
    w5: Uint32,
    w6: Uint32,
    w7: Uint32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Return 1 iff any of the 16 FP16 lanes in ``(w0..w7)`` has ``|s| < 2^-12`` (subnormal/near-subnormal)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(w0).ir_value(loc=loc, ip=ip),
                Uint32(w1).ir_value(loc=loc, ip=ip),
                Uint32(w2).ir_value(loc=loc, ip=ip),
                Uint32(w3).ir_value(loc=loc, ip=ip),
                Uint32(w4).ir_value(loc=loc, ip=ip),
                Uint32(w5).ir_value(loc=loc, ip=ip),
                Uint32(w6).ir_value(loc=loc, ip=ip),
                Uint32(w7).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 a, b, m0, m1, lo, hi, r;
                .reg .pred p0, p1;
                and.b32 a, $1, 0x7FFF7FFF;
                and.b32 b, $2, 0x7FFF7FFF;
                min.f16x2 m0, a, b;
                and.b32 a, $3, 0x7FFF7FFF;
                and.b32 b, $4, 0x7FFF7FFF;
                min.f16x2 m1, a, b;
                min.f16x2 m0, m0, m1;
                and.b32 a, $5, 0x7FFF7FFF;
                and.b32 b, $6, 0x7FFF7FFF;
                min.f16x2 m1, a, b;
                min.f16x2 m0, m0, m1;
                and.b32 a, $7, 0x7FFF7FFF;
                and.b32 b, $8, 0x7FFF7FFF;
                min.f16x2 m1, a, b;
                min.f16x2 m0, m0, m1;
                and.b32 lo, m0, 0xFFFF;
                shr.b32 hi, m0, 16;
                setp.lt.u32 p0, lo, 0x0C00;
                setp.lt.u32 p1, hi, 0x0C00;
                mov.b32 r, 0;
                @p0 mov.b32 r, 1;
                @p1 mov.b32 r, 1;
                mov.b32 $0, r;
            }
            """,
            "=r,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_two_f16_prescaled_to_half2(
    pab_h2: Uint32,
    w0: Uint32,
    w1: Uint32,
    is_hi: int,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Scale ``pab_h2`` by lane-matched FP16 scales with branchless ``2^14`` boost for ``0 < |s| < 1.0``.

    Returns ``(scaled_half2, flags_2bit)`` where bit 0/1 indicates whether lane 0/1 was boosted by ``2^14``.
    """
    sel = "0x7632" if int(is_hi) else "0x5410"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(pab_h2).ir_value(loc=loc, ip=ip),
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b32 gs, slo, shi, mlo, mhi, mul_h2, gs_s, fl, fh;
            .reg .pred plo, phi;
            prmt.b32 gs, $3, $4, {sel};
            and.b32 slo, gs, 0x7FFF;
            shr.b32 shi, gs, 16;
            and.b32 shi, shi, 0x7FFF;
            sub.u32 slo, slo, 1;
            sub.u32 shi, shi, 1;
            setp.lt.u32 plo, slo, 0x3BFF;
            setp.lt.u32 phi, shi, 0x3BFF;
            selp.b32 mlo, 0x7400, 0x3C00, plo;
            selp.b32 mhi, 0x74000000, 0x3C000000, phi;
            or.b32 mul_h2, mlo, mhi;
            mul.rn.f16x2 gs_s, gs, mul_h2;
            mul.rn.f16x2 $0, $2, gs_s;
            selp.b32 fl, 1, 0, plo;
            selp.b32 fh, 2, 0, phi;
            or.b32 $1, fl, fh;
        }}
        """,
        "=&r,=r,r,r,r",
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
def pack_two_f16_scaled_to_half2(
    pab_h2: Uint32,
    w0: Uint32,
    w1: Uint32,
    is_hi: int,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Multiply packed FP16 pair ``pab_h2`` by lane-matched FP16 scales from ``w0, w1``."""
    sel = "0x7632" if int(is_hi) else "0x5410"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(pab_h2).ir_value(loc=loc, ip=ip),
                Uint32(w0).ir_value(loc=loc, ip=ip),
                Uint32(w1).ir_value(loc=loc, ip=ip),
            ],
            f"""
            {{
                .reg .b32 gs;
                prmt.b32 gs, $2, $3, {sel};
                mul.rn.f16x2 $0, $1, gs;
            }}
            """,
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u8x4_to_half2x2_fast(
    word: Uint32,
    neg01: Uint32,
    neg23: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """4-op exact ``(u8 - zp)`` to ``half2x2`` for normal-scale keys (``neg = 0xE400 | zp``)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Uint32(neg01).ir_value(loc=loc, ip=ip),
            Uint32(neg23).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 c, h01, h23;
            mov.b32 c, 0x00006400;
            prmt.b32 h01, $2, c, 0x5150;
            prmt.b32 h23, $2, c, 0x5352;
            add.f16x2 $0, h01, $3;
            add.f16x2 $1, h23, $4;
        }
        """,
        "=&r,=r,r,r,r",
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
def u8x4_to_half2x2_pos(
    word: Uint32,
    pos01: Uint32,
    pos23: Uint32,
    neg01: Uint32,
    neg23: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Exact 4-op ``(u8 - zp) * B_scale`` to ``half2x2`` using pre-masked ``pos = neg & 0x7F007F00``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Uint32(pos01).ir_value(loc=loc, ip=ip),
            Uint32(pos23).ir_value(loc=loc, ip=ip),
            Uint32(neg01).ir_value(loc=loc, ip=ip),
            Uint32(neg23).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 h01, h23;
            prmt.b32 h01, $2, $3, 0x7150;
            prmt.b32 h23, $2, $4, 0x7352;
            add.f16x2 $0, h01, $5;
            add.f16x2 $1, h23, $6;
        }
        """,
        "=&r,=r,r,r,r,r,r",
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
def u8_zp_word_to_neg_half2(
    zp_word: Uint32,
    grp_idx: cutlass.Constexpr,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Broadcast one byte from ``zp_word`` into ``half2(-(1024 + zp), -(1024 + zp))``."""
    sel = 0x5050 + int(grp_idx) * 0x0101
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(zp_word).ir_value(loc=loc, ip=ip)],
            f"{{ .reg .b32 m; mov.b32 m, 0x0000E400; prmt.b32 $0, $1, m, {sel:#x}; }}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u8_zps_to_neg_half2x2(
    z0: Uint32,
    z1: Uint32,
    z2: Uint32,
    z3: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Pack 4 scalar ``u8`` zero points into two ``half2(-(1024 + zp))`` registers."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(z0).ir_value(loc=loc, ip=ip),
            Uint32(z1).ir_value(loc=loc, ip=ip),
            Uint32(z2).ir_value(loc=loc, ip=ip),
            Uint32(z3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, p01, p23;
            mov.b32 m, 0x0000E400;
            prmt.b32 p01, $2, $3, 0x0040;
            prmt.b32 $0, p01, m, 0x5150;
            prmt.b32 p23, $4, $5, 0x0040;
            prmt.b32 $1, p23, m, 0x5150;
        }
        """,
        "=&r,=r,r,r,r,r",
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
def u8x4_to_half2x2(
    word: Uint32,
    neg01: Uint32,
    neg23: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Exact ``(u8 - zp) * B_scale`` to ``half2x2`` using per-key exponent embedded in ``neg01/neg23``.

    Normal keys carry ``neg = 0xE400 | zp`` (``B_scale = 1``); tiny-scale keys carry
    ``neg = 0xAC00 | zp`` (``B_scale = 2^-14``). Clearing bit 15 and the low byte of ``neg``
    yields the matching positive bias (``0x6400`` or ``0x2C00``) with zero extra arguments.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Uint32(neg01).ir_value(loc=loc, ip=ip),
            Uint32(neg23).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, h01, h23;
            mov.b32 m, 0x7F007F00;
            prmt.b32 h01, $2, m, 0x4140;
            prmt.b32 h23, $2, m, 0x4342;
            lop3.b32 h01, h01, $3, m, 0xF8;
            lop3.b32 h23, h23, $4, m, 0xF8;
            add.f16x2 $0, h01, $3;
            add.f16x2 $1, h23, $4;
        }
        """,
        "=&r,=r,r,r,r",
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
def prescale_f16_pair_and_neg(
    sc_h2: Uint32,
    neg_h2: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Branchless ``2^14 / 2^-14`` split-exponent balance for small FP16 KV scales (``0 < |s| < 1.0``).

    Leaves ``|s| == 0`` and ``|s| >= 1.0`` (including ``4.0..65504.0``) unscaled so large scales never overflow.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(sc_h2).ir_value(loc=loc, ip=ip),
            Uint32(neg_h2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 slo, shi, mlo, mhi, mul_h2, nlo, nhi, nsub;
            .reg .pred plo, phi;
            and.b32 slo, $2, 0x7FFF;
            shr.b32 shi, $2, 16;
            and.b32 shi, shi, 0x7FFF;
            sub.u32 slo, slo, 1;
            sub.u32 shi, shi, 1;
            setp.lt.u32 plo, slo, 0x3BFF;
            setp.lt.u32 phi, shi, 0x3BFF;
            selp.b32 mlo, 0x7400, 0x3C00, plo;
            selp.b32 mhi, 0x74000000, 0x3C000000, phi;
            or.b32 mul_h2, mlo, mhi;
            selp.b32 nlo, 0x3800, 0, plo;
            selp.b32 nhi, 0x38000000, 0, phi;
            or.b32 nsub, nlo, nhi;
            mul.rn.f16x2 $0, $2, mul_h2;
            sub.u32 $1, $3, nsub;
        }
        """,
        "=&r,=r,r,r",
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


@cute.jit
def bf16x16_reduce_amax(
    u0: Uint32,
    u1: Uint32,
    u2: Uint32,
    u3: Uint32,
    u4: Uint32,
    u5: Uint32,
    u6: Uint32,
    u7: Uint32,
    *,
    width: cutlass.Constexpr = 16,
) -> Float32:
    """Tree-reduce absolute maximum of 8 packed ``bf16x2`` registers across ``width`` lanes."""
    m0 = bfloat2_hmax2(bfloat2_habs2(u0), bfloat2_habs2(u1))
    m1 = bfloat2_hmax2(bfloat2_habs2(u2), bfloat2_habs2(u3))
    m2 = bfloat2_hmax2(bfloat2_habs2(u4), bfloat2_habs2(u5))
    m3 = bfloat2_hmax2(bfloat2_habs2(u6), bfloat2_habs2(u7))
    m_pair = bfloat2_hmax2(bfloat2_hmax2(m0, m1), bfloat2_hmax2(m2, m3))
    if cutlass.const_expr(width >= 32):
        m_pair = bfloat2_hmax2(m_pair, Uint32(cute.arch.shuffle_sync_bfly(m_pair, offset=16)))
    if cutlass.const_expr(width >= 16):
        m_pair = bfloat2_hmax2(m_pair, Uint32(cute.arch.shuffle_sync_bfly(m_pair, offset=8)))
    for off in cutlass.range_constexpr(3):
        m_pair = bfloat2_hmax2(m_pair, Uint32(cute.arch.shuffle_sync_bfly(m_pair, offset=(1 << off))))
    return bfloat2_hmax_to_f32(m_pair)


@dsl_user_op
def u8x4_zps_word_to_neg_half2x2(
    zps: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Unpack 4 ``u8`` zero points in ``zps`` into two ``half2(-(1024 + zp))`` bias words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(zps).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 m;
            mov.b32 m, 0x0000E400;
            prmt.b32 $0, $2, m, 0x5150;
            prmt.b32 $1, $2, m, 0x5352;
        }
        """,
        "=&r,=r,r",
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
def u4x8_sub_zp128_to_bf16x2x4(
    word: Uint32,
    zp128: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Eight packed ``u4`` codes to four exact ``bf16x2(code - zp)`` words via ``zp128 = bf16x2(128 + zp)``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip), Uint32(zp128).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 xlo, xhi, t01, t23, m, p0, p1, p2, p3;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            prmt.b32 t01, xlo, xhi, 0x5140;
            prmt.b32 t23, xlo, xhi, 0x7362;
            mov.b32 m, 0x43434343;
            prmt.b32 p0, t01, m, 0x4140;
            prmt.b32 p1, t01, m, 0x4342;
            prmt.b32 p2, t23, m, 0x4140;
            prmt.b32 p3, t23, m, 0x4342;
            sub.rn.bf16x2 $0, p0, $5;
            sub.rn.bf16x2 $1, p1, $5;
            sub.rn.bf16x2 $2, p2, $5;
            sub.rn.bf16x2 $3, p3, $5;
        }
        """,
        "=&r,=&r,=&r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def bf16x2_split_f16_scales(sc: Uint32, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    """Split packed FP16 scale pair into exact ``(bf16x2(s), bf16x2(s - bf16(s)))``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(sc).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 b0, b1;
            .reg .f16 h0, h1;
            .reg .b32 t, r0, r1;
            .reg .f32 s0, s1, f0, f1;
            cvt.u16.u32 b0, $2;
            shr.b32 t, $2, 16;
            cvt.u16.u32 b1, t;
            mov.b16 h0, b0;
            mov.b16 h1, b1;
            cvt.f32.f16 s0, h0;
            cvt.f32.f16 s1, h1;
            cvt.rn.bf16x2.f32 $0, s1, s0;
            shl.b32 r0, $0, 16;
            and.b32 r1, $0, 0xFFFF0000;
            mov.b32 f0, r0;
            mov.b32 f1, r1;
            sub.f32 s0, s0, f0;
            sub.f32 s1, s1, f1;
            cvt.rn.bf16x2.f32 $1, s1, s0;
        }
        """,
        "=&r,=&r,r",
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


def _u4x4_cand_to_bf16x2x2_impl(word, zb01, zb89, sh01, sh89, sl01, sl89, *, hi_nibble, loc, ip):
    shift = "shr.b32 sh, $2, 1;" if hi_nibble else "shl.b32 sh, $2, 3;"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (word, zb01, zb89, sh01, sh89, sl01, sl89)],
        f"""
        {{
            .reg .b32 sh, m, d0, d1, t0, t1;
            {shift}
            lop3.b32 sh, sh, 0x78787878, 0x80808080, 0xEA;
            mov.b32 m, 0x00000041;
            prmt.b32 d0, sh, m, 0x4140;
            prmt.b32 d1, sh, m, 0x4342;
            add.rn.bf16x2 d0, d0, $3;
            add.rn.bf16x2 d1, d1, $4;
            mul.rn.bf16x2 t0, d0, $7;
            mul.rn.bf16x2 t1, d1, $8;
            fma.rn.bf16x2 $0, d0, $5, t0;
            fma.rn.bf16x2 $1, d1, $6, t1;
        }}
        """,
        "=&r,=r,r,r,r,r,r,r,r",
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
def u4x4_cand_lo_to_bf16x2x2(
    word: Uint32,
    zb01: Uint32,
    zb89: Uint32,
    sh01: Uint32,
    sh89: Uint32,
    sl01: Uint32,
    sl89: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Low nibbles of four candidate bytes to packed ``bf16x2((code - zp_i) * s_i)``."""
    return _u4x4_cand_to_bf16x2x2_impl(word, zb01, zb89, sh01, sh89, sl01, sl89, hi_nibble=False, loc=loc, ip=ip)


@dsl_user_op
def u4x4_cand_hi_to_bf16x2x2(
    word: Uint32,
    zb01: Uint32,
    zb89: Uint32,
    sh01: Uint32,
    sh89: Uint32,
    sl01: Uint32,
    sl89: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """High nibbles of four candidate bytes to packed ``bf16x2((code - zp_i) * s_i)``."""
    return _u4x4_cand_to_bf16x2x2_impl(word, zb01, zb89, sh01, sh89, sl01, sl89, hi_nibble=True, loc=loc, ip=ip)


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


def device_max_splits(sm_count: int, max_splits: int) -> int:
    """Static per-device split cap derived solely from ``cudaDevAttrMultiProcessorCount``."""
    cap = max(1, int(max_splits))
    sms = int(sm_count)
    if sms <= 0:
        return cap
    if sms < 64:
        limit = 4
    elif sms < 128:
        limit = 8
    else:
        limit = 32
    return max(1, min(cap, limit))


def row_split_count(
    eff_keys: int,
    max_splits: int,
    split_chunk: int,
    sm_count: int | None = None,
) -> int:
    """Deterministic per-row split count dependent only on ``eff_keys`` and static SM count."""
    cap = max(1, int(max_splits)) if sm_count is None else device_max_splits(sm_count, max_splits)
    if int(eff_keys) <= 0 or cap <= 1:
        return 1
    splits = (int(eff_keys) + int(split_chunk) - 1) // int(split_chunk)
    return max(1, min(cap, splits))


def align_scratch_bytes(value: int) -> int:
    """Round byte size up to a 1024-byte boundary."""
    return ((int(value) + SCRATCH_ALIGN - 1) // SCRATCH_ALIGN) * SCRATCH_ALIGN


def scratch_per_row_bytes(
    heads: int,
    dim: int,
    max_splits: int,
    partial_fmt: str = "fp32",
) -> tuple[int, int, int]:
    """Return strictly linear ``(total, acc, lse)`` per-row scratch byte sizes."""
    splits = int(max_splits)
    if splits <= 1:
        return 0, 0, 0
    if partial_fmt not in ("fp32", "fp16", "bf16"):
        raise ValueError(f"unsupported partial_fmt={partial_fmt!r}")
    elem_bytes = 4 if partial_fmt == "fp32" else 2
    acc_bytes = align_scratch_bytes(int(heads) * splits * int(dim) * elem_bytes)
    lse_bytes = align_scratch_bytes(int(heads) * splits * 8)
    return acc_bytes + lse_bytes, acc_bytes, lse_bytes


@cute.jit
def compute_device_max_splits(device_sm_count: Int32, *, max_splits: cutlass.Constexpr) -> Int32:
    """Device-side mirror of :func:`device_max_splits` (uses only static SM count)."""
    cap = Int32(max_splits)
    limit = cap
    if device_sm_count > Int32(0):
        if device_sm_count < Int32(64):
            limit = Int32(4)
        elif device_sm_count < Int32(128):
            limit = Int32(8)
        else:
            limit = Int32(32)
    return limit if limit < cap else cap


@cute.jit
def compute_row_splits(
    eff_keys: Int32,
    device_sm_count: Int32,
    *,
    max_splits: cutlass.Constexpr,
    split_chunk: cutlass.Constexpr,
) -> Int32:
    """Compute per-row split count independent of live batch ``rows`` (``spec == decode`` safe)."""
    cap = compute_device_max_splits(device_sm_count, max_splits=max_splits)
    splits = Int32(1)
    if eff_keys > Int32(split_chunk) and cap > Int32(1):
        splits = (eff_keys + Int32(split_chunk - 1)) // Int32(split_chunk)
        if splits > cap:
            splits = cap
    return splits


@cute.jit
def split_chunk_range(active_chunks: Int32, row_splits: Int32, split_idx: Int32):
    """Balanced partition of ``active_chunks`` across ``row_splits`` contiguous splits."""
    base_c = active_chunks // row_splits
    rem_c = active_chunks - base_c * row_splits
    extra = Int32(1) if split_idx < rem_c else Int32(0)
    tail_rem = split_idx if split_idx < rem_c else rem_c
    chunk_begin = split_idx * base_c + tail_rem
    chunk_count = base_c + extra
    return chunk_begin, chunk_count


@dsl_user_op
def shfl_idx_f32(val: Float32, src_lane: Int32, *, loc=None, ip=None) -> Float32:
    """Warp-wide indexed shuffle (`shfl.sync.idx.b32`) without shared-memory staging."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip), Int32(src_lane).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _accum_split_512_packed_loaded(
    acc,
    w: Float32,
    u0: Uint32,
    u1: Uint32,
    u2: Uint32,
    u3: Uint32,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    partial_fmt: cutlass.Constexpr,
):
    """Scale and accumulate pre-fetched 16-element FP16/BF16 partial slice."""
    if cutlass.const_expr(partial_fmt == "fp16"):
        a0, a1 = half2_to_float2_scaled(u0, w)
        a2, a3 = half2_to_float2_scaled(u1, w)
        a4, a5 = half2_to_float2_scaled(u2, w)
        a6, a7 = half2_to_float2_scaled(u3, w)
        b0, b1 = half2_to_float2_scaled(v0, w)
        b2, b3 = half2_to_float2_scaled(v1, w)
        b4, b5 = half2_to_float2_scaled(v2, w)
        b6, b7 = half2_to_float2_scaled(v3, w)
        acc[0], acc[1], acc[2], acc[3] = acc[0] + a0, acc[1] + a1, acc[2] + a2, acc[3] + a3
        acc[4], acc[5], acc[6], acc[7] = acc[4] + a4, acc[5] + a5, acc[6] + a6, acc[7] + a7
        acc[8], acc[9], acc[10], acc[11] = acc[8] + b0, acc[9] + b1, acc[10] + b2, acc[11] + b3
        acc[12], acc[13], acc[14], acc[15] = acc[12] + b4, acc[13] + b5, acc[14] + b6, acc[15] + b7
    else:
        u_tup = (u0, u1, u2, u3, v0, v1, v2, v3)
        for p_i in cutlass.range_constexpr(8):
            acc[p_i * 2 + 0] = acc[p_i * 2 + 0] + w * _bf16_lo(u_tup[p_i])
            acc[p_i * 2 + 1] = acc[p_i * 2 + 1] + w * _bf16_hi(u_tup[p_i])


@cute.jit
def _reduce_head_splits(
    acc_part: cute.Pointer,
    lse_part: cute.Pointer,
    sink: cute.Pointer,
    out: cute.Pointer,
    lse: cute.Pointer,
    row64: Int64,
    head: Int32,
    row_splits: Int32,
    lane: Int32,
    acc,
    *,
    heads: cutlass.Constexpr,
    max_splits: cutlass.Constexpr,
    dim: cutlass.Constexpr,
    partial_fmt: cutlass.Constexpr,
):
    """Merge ``row_splits`` deterministic partials for one `(row, head)` in warp `lane`."""
    gmax_s = Float32(-1.0e30)
    gsum_s = Float32(0.0)
    if lane < row_splits:
        lse_off = (
            (row64 * Int64(heads) + Int64(head)) * Int64(max_splits) + Int64(lane)
        ) * Int64(8)
        u_m, u_s = ld_global_nc_v2_u32(Int64(lse_part.toint()) + lse_off)
        gmax_s = u32_as_f32(u_m)
        gsum_s = u32_as_f32(u_s)

    active = Int32(1) if (lane < row_splits and gsum_s > Float32(0.0) and gmax_s > Float32(-1.0e29)) else Int32(0)
    m_lane = gmax_s if active != Int32(0) else Float32(-1.0e30)
    m_splits = m_lane
    for shift in cutlass.range_constexpr(5):
        m_splits = fmax_f32(m_splits, Float32(cute.arch.shuffle_sync_bfly(m_splits, offset=1 << shift)))

    sink_val = Float32(sink[head])
    sink_log2 = sink_val * Float32(_LOG2E)
    m_fin = fmax_f32(m_splits, sink_log2)
    rel_w = exp2_approx(m_lane - m_fin) if active != Int32(0) else Float32(0.0)
    term = gsum_s * rel_w if active != Int32(0) else Float32(0.0)
    split_w = rel_w if cutlass.const_expr(partial_fmt == "fp32") else term

    denom_splits = term
    for shift in cutlass.range_constexpr(5):
        denom_splits = denom_splits + Float32(cute.arch.shuffle_sync_bfly(denom_splits, offset=1 << shift))

    inv_d = Float32(0.0)
    if m_splits > Float32(-1.0e29):
        sink_w = exp2_approx(sink_log2 - m_fin)
        denom = denom_splits + sink_w
        if denom > Float32(0.0):
            inv_d = div_full_f32(Float32(1.0), denom)
        if lane == Int32(0):
            lse[row64 * Int64(heads) + Int64(head)] = (m_fin + log2_approx(denom)) * Float32(_LN2)
    elif lane == Int32(0):
        lse[row64 * Int64(heads) + Int64(head)] = sink_val

    for i in cutlass.range_constexpr(16):
        acc[i] = Float32(0.0)

    elem_bytes: cutlass.Constexpr = 4 if partial_fmt == "fp32" else 2
    row_head_base = (
        Int64(acc_part.toint())
        + (row64 * Int64(heads) + Int64(head)) * Int64(max_splits * dim * elem_bytes)
    )
    split_stride = Int64(dim * elem_bytes)
    out_head_base = (
        Int64(out.toint())
        + (row64 * Int64(heads) + Int64(head)) * Int64(dim * 2)
    )

    if cutlass.const_expr(partial_fmt == "fp32"):
        d_base = row_head_base + Int64(lane * 16)
        for s in cutlass.range(row_splits, unroll=1):
            w = shfl_idx_f32(split_w, s)
            if w > Float32(0.0):
                addr = d_base + Int64(s) * split_stride
                for q in cutlass.range_constexpr(4):
                    u0, u1, u2, u3 = ld_global_nc_v4_u32(addr + Int64(q * 512))
                    acc[q * 4 + 0] = acc[q * 4 + 0] + w * u32_as_f32(u0)
                    acc[q * 4 + 1] = acc[q * 4 + 1] + w * u32_as_f32(u1)
                    acc[q * 4 + 2] = acc[q * 4 + 2] + w * u32_as_f32(u2)
                    acc[q * 4 + 3] = acc[q * 4 + 3] + w * u32_as_f32(u3)
        out_base = out_head_base + Int64(lane * 8)
        for q in cutlass.range_constexpr(4):
            st_global_v2_u32(
                out_base + Int64(q * 256),
                pack_f32x2_to_bfloat2(acc[q * 4 + 0] * inv_d, acc[q * 4 + 1] * inv_d),
                pack_f32x2_to_bfloat2(acc[q * 4 + 2] * inv_d, acc[q * 4 + 3] * inv_d),
            )
    else:
        d_base = row_head_base + Int64(lane * 16)
        s = Int32(0)
        while (s + Int32(1)) < row_splits:
            w0 = shfl_idx_f32(split_w, s)
            w1 = shfl_idx_f32(split_w, s + Int32(1))
            addr0 = d_base + Int64(s) * split_stride
            addr1 = addr0 + split_stride
            u0_0, u0_1, u0_2, u0_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            v0_0, v0_1, v0_2, v0_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            u1_0, u1_1, u1_2, u1_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            v1_0, v1_1, v1_2, v1_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if w0 > Float32(0.0):
                u0_0, u0_1, u0_2, u0_3 = ld_global_nc_v4_u32(addr0)
                v0_0, v0_1, v0_2, v0_3 = ld_global_nc_v4_u32(addr0 + Int64(512))
            if w1 > Float32(0.0):
                u1_0, u1_1, u1_2, u1_3 = ld_global_nc_v4_u32(addr1)
                v1_0, v1_1, v1_2, v1_3 = ld_global_nc_v4_u32(addr1 + Int64(512))
            if w0 > Float32(0.0):
                _accum_split_512_packed_loaded(
                    acc, w0, u0_0, u0_1, u0_2, u0_3, v0_0, v0_1, v0_2, v0_3,
                    partial_fmt=partial_fmt,
                )
            if w1 > Float32(0.0):
                _accum_split_512_packed_loaded(
                    acc, w1, u1_0, u1_1, u1_2, u1_3, v1_0, v1_1, v1_2, v1_3,
                    partial_fmt=partial_fmt,
                )
            s = s + Int32(2)
        if s < row_splits:
            w = shfl_idx_f32(split_w, s)
            if w > Float32(0.0):
                addr = d_base + Int64(s) * split_stride
                u0, u1, u2, u3 = ld_global_nc_v4_u32(addr)
                v0, v1, v2, v3 = ld_global_nc_v4_u32(addr + Int64(512))
                _accum_split_512_packed_loaded(
                    acc, w, u0, u1, u2, u3, v0, v1, v2, v3,
                    partial_fmt=partial_fmt,
                )
        out_base = out_head_base + Int64(lane * 16)
        st_global_v4_u32(
            out_base,
            pack_f32x2_to_bfloat2(acc[0] * inv_d, acc[1] * inv_d),
            pack_f32x2_to_bfloat2(acc[2] * inv_d, acc[3] * inv_d),
            pack_f32x2_to_bfloat2(acc[4] * inv_d, acc[5] * inv_d),
            pack_f32x2_to_bfloat2(acc[6] * inv_d, acc[7] * inv_d),
        )
        st_global_v4_u32(
            out_base + Int64(512),
            pack_f32x2_to_bfloat2(acc[8] * inv_d, acc[9] * inv_d),
            pack_f32x2_to_bfloat2(acc[10] * inv_d, acc[11] * inv_d),
            pack_f32x2_to_bfloat2(acc[12] * inv_d, acc[13] * inv_d),
            pack_f32x2_to_bfloat2(acc[14] * inv_d, acc[15] * inv_d),
        )


class Ernie55SplitMerge:
    """Zero-SMEM, barrier-free warp-per-head split-K partial merge for ERNIE 5.5 Flash.

    Independent warps per CTA merge `heads_per_cta` heads (`grid=(rows, heads // hpc, 1)`),
    reading split weights directly via warp shuffles and issuing 128-bit coalesced
    partial loads and BF16 output stores. Single-split rows (`row_splits <= 1`)
    return immediately without reading scratch or rewriting outputs.
    """

    def __init__(
        self,
        *,
        heads: int,
        max_splits: int,
        split_chunk: int,
        is_hca: bool,
        partial_fmt: str = "fp32",
        dim: int = 512,
        chunk_tokens: int = 128,
        window_tokens: int = 128,
        heads_per_cta: int = 2,
    ):
        self.heads = int(heads)
        self.max_splits = int(max_splits)
        self.split_chunk = int(split_chunk)
        self.is_hca = bool(is_hca)
        self.partial_fmt = str(partial_fmt)
        self.dim = int(dim)
        self.chunk_tokens = int(chunk_tokens)
        self.window_tokens = int(window_tokens)
        self.heads_per_cta = int(heads_per_cta)
        if self.partial_fmt not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"unsupported partial_fmt={self.partial_fmt!r}")
        if not 1 <= self.max_splits <= 32:
            raise ValueError(f"max_splits must be in 1..32, got {self.max_splits}")
        if self.dim != 512:
            raise ValueError(f"Ernie55SplitMerge expects dim=512, got {self.dim}")
        if self.heads % self.heads_per_cta != 0:
            raise ValueError(f"Ernie55SplitMerge expects heads % {self.heads_per_cta} == 0, got {self.heads}")

    @cute.jit
    def __call__(
        self,
        acc_part: cute.Pointer,
        lse_part: cute.Pointer,
        meta_len_or_pos: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        lse: cute.Pointer,
        rows: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(acc_part, lse_part, meta_len_or_pos, sink, out, lse, device_sm_count).launch(
            grid=(rows, self.heads // self.heads_per_cta, 1),
            block=(self.heads_per_cta * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        acc_part: cute.Pointer,
        lse_part: cute.Pointer,
        meta_len_or_pos: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        lse: cute.Pointer,
        device_sm_count: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        row = Int32(cute.arch.block_idx()[0])
        head = Int32(cute.arch.block_idx()[1]) * Int32(self.heads_per_cta) + warp_id
        row64 = Int64(row)

        eff_keys = Int32(0)
        if cutlass.const_expr(self.is_hca):
            pos = Int32(meta_len_or_pos[row64])
            if pos >= Int32(0):
                length = pos + Int32(1)
                eff_keys = (length // Int32(self.chunk_tokens)) + cutlass.min(length, Int32(self.window_tokens))
        else:
            eff_keys = Int32(meta_len_or_pos[row64])

        row_splits = compute_row_splits(
            eff_keys,
            device_sm_count,
            max_splits=self.max_splits,
            split_chunk=self.split_chunk,
        )
        if row_splits <= Int32(1):
            _exit_thread()

        acc = cute.make_rmem_tensor((16,), Float32)
        _reduce_head_splits(
            acc_part,
            lse_part,
            sink,
            out,
            lse,
            row64,
            head,
            row_splits,
            lane,
            acc,
            heads=self.heads,
            max_splits=self.max_splits,
            dim=self.dim,
            partial_fmt=self.partial_fmt,
        )
