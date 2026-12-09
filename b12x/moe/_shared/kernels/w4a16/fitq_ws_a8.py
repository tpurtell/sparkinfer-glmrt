"""Dedicated CuTe DSL FITQ warp-specialized INT8 (A8) routed-MoE prefill engine.

100% CuTe DSL (zero Triton compute kernels). Strictly opt-in for
``trellis_codebook == "fitq"`` with ``warp_specialized=True, activations="a8"``,
leaving MCG, MUL1, exact FITQ A16, and non-FITQ A8 cubins 100% byte-identical.

Key structural optimizations over the generic WS A8 prototype:
1. Fused FC1 + activation (clamped/unclamped SiLU or SiTU) + H128 + IMMA-ordered
   INT8 quantization (``ws_fc1_act_a8``), eliminating the full ``fc1`` DRAM
   round-trip and standalone ``ws_act`` launch.
2. Compact INT8 A-ring (``block * 136`` B/stage: ``block * 128`` B swizzled INT8
   + ``block * 8`` B interleaved ``(a_sc, t6_bias)`` float2) enabling deeper
   weight/activation rings (``a=3/bc=3`` hoisted FC1, ``a=2/bc=3`` in-tile FC1
   with 16-row double-buffered BF16 ping-pong, ``a=4/bc=5`` FC2).
3. Hardware-class FC1 input pipeline:
   - SM120 (GDDR7 / 128 MiB L2) or ``broadcast_suh=True``: hoisted token-major
     ``ws_prerotate_a8`` writes IMMA-ordered INT8 gate+up into existing
     ``rotation_gate`` and metadata into unused ``fc1`` (zero extra VRAM),
     removing all rotation/quant/shuffle work from the FC1 producer.
   - SM121 (LPDDR5X / 24 MiB L2) with per-expert ``suh``: branchless in-tile
     16-row ping-pong rotation+quant using ``rcp.approx.ftz.f32`` (zero IEEE
     div calls, zero ``WARPSYNC.COLLECTIVE`` stalls), direct BF16->F32 unpack,
     cancelled ``1/sqrt(128)`` rescale, and tier-gated ``t6`` ``dp4a`` bias.
4. Software-pipelined consumer IMMA K-loop (overlapping next N16 SMEM loads with
   current ``IMMA.16832.S8`` instructions), early ``bar_a_empty`` release before
   rescale, and deferred ``2x`` scaling for ``fitq_t6``.
5. Deterministic compact per-32-col INT8 + FP32-scale FC2 output (``1.125``
   B/elem inside existing ``buffers.fc2``) paired with a zero-SMEM 1-warp/unit
   ``FitqTopKSumA8Kernel`` using branchless H128 and ``PRMT``-based ``s8->f32``
   unpack, cutting ``fc2`` + ``topk_sum`` DRAM traffic by 44% while preserving
   100% bitwise graph-replay determinism.
"""

from __future__ import annotations

import math
from dataclasses import replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.compiler import OptLevel
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, Uint64, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics import (
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2,
    f16x2_to_f32x2,
    fmin_f32,
    fmax_f32,
    get_ptr_as_int64,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_u32_l2hint,
    st_global_v2_u32,
    st_global_v2_u32_l2hint,
    st_global_v4_f32,
    st_global_v4_u32,
    st_global_v4_u32_l2hint,
    st_shared_f32,
    st_shared_i32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.gemm.trellis_linear._fitq import (
    FITQ_T4,
    FITQ_T6,
    fitq_lane_decode_consts,
    fitq_lane_words,
    fitq_split_to_s8x4x2_hoisted,
)
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)

from .kernel import (
    W4A16TopKSumCompileResult,
    _had_bfly_quad_fma,
    _lane_bit_sign_f32,
    _ld_global_nc_v2_u32_pred,
    _pack_f32x2_to_bf16x2_exact,
)
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _CLAIM_SLOTS,
    _CONSUMER_REGS,
    _MAX_BC_STAGES,
    _PRODUCER_REGS,
    _PRODUCER_THREADS,
    _PRODUCER_WARPS,
    _TILE_HEADER_WORDS,
    _TILE_STAGES,
    _atom_add_acq_rel_gpu,
    _atom_add_relaxed_gpu,
    _consumer_bar_sync,
    _consumer_bar_sync_128,
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _mbar_arrive,
    _mbar_arrive_expect_tx,
    _mbar_init,
    _mbar_wait,
    _producer_bar_sync,
    _st_relaxed_gpu_u32,
)
from .ws_a8 import (
    A8_H2_ABS_MASK,
    A8_H2_LIFT,
    A8_H2_NEG_ONE,
    A8_H2_ONE,
    A8_H2_PRESCALE,
    A8_INV_MAX,
    A8_MAGIC_BITS,
    A8_ROT_UNSCALE,
    A8_TINY_AMAX,
    b32_and,
    h2_add,
    h2_butterfly,
    h2_fma,
    h2_max,
    h2_mul,
    h2_pair_scale_to_s8x4,
    h2_sub,
    a8_rescale,
    dp4a_s8_ones,
    f32x4_to_s8x4,
    imma_m16n8k32_s8,
    imma_m16n8k16_s8,
    prmt_b32,
    st_shared_v2_u32_a8,
)

_RS_H128 = 0.088388347648  # 1 / sqrt(128)
_RS_H128_DIV_127 = _RS_H128 / 127.0
_INV_127 = 1.0 / 127.0
_FITQ_TOPK_SUM_A8_CACHE: dict[tuple[object, ...], W4A16TopKSumCompileResult] = {}


# ---------------------------------------------------------------------------
# Fast branchless inline PTX helpers (zero IEEE div CALL, zero I2F bottleneck)
# ---------------------------------------------------------------------------


@dsl_user_op
def _abs_exp_upper(x: Float32, *, loc=None, ip=None):
    """Return floor(log2(abs(x))) + 1, including FP32 subnormals."""
    return Int32(llvm.inline_asm(
        T.i32(), [x.ir_value(loc=loc, ip=ip)],
        """{ .reg .u32 b,e,m; .reg .pred p; mov.b32 b,$1;
        and.b32 b,b,0x7fffffff; shr.u32 e,b,23; sub.s32 e,e,126;
        bfind.u32 m,b; sub.s32 m,m,148; setp.lt.u32 p,b,0x00800000;
        selp.b32 e,m,e,p; setp.eq.u32 p,b,0; selp.b32 $0,-600,e,p; }""",
        "=r,f", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip))


@dsl_user_op
def _fixed_add(addr: Int64, value: Float32, shift: Int32, *, loc=None, ip=None):
    # Ordinary binary scales use FP32, where the power-of-two multiplication is
    # exact down to the integer rounding threshold. FP64 covers extreme shifts.
    llvm.inline_asm(None, [x.ir_value(loc=loc, ip=ip) for x in (addr, value, shift)],
        """{ .reg .b32 e,i; .reg .f32 f; .reg .f64 s,v; .reg .pred p;
        add.s32 e,$2,126; setp.gt.u32 p,e,253; @p bra wide;
        add.s32 e,$2,127; shl.b32 e,e,23; mov.b32 f,e;
        mul.rn.f32 f,$1,f; cvt.rni.s32.f32 i,f; bra store;
        wide: add.s32 e,$2,1023; shl.b32 e,e,20; mov.b64 s,{0,e};
        cvt.f64.f32 v,$1; mul.rn.f64 v,v,s; cvt.rni.s32.f64 i,v;
        store: red.relaxed.gpu.global.add.s32 [$0],i; }""",
        "l,f,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip)


@dsl_user_op
def _fixed_result(value: Int32, shift: Int32, *, loc=None, ip=None):
    return Float32(llvm.inline_asm(
        T.f32(), [value.ir_value(loc=loc, ip=ip), shift.ir_value(loc=loc, ip=ip)],
        """{ .reg .b32 e; .reg .f64 s,v; sub.s32 e,1023,$2; shl.b32 e,e,20;
        mov.b64 s,{0,e}; cvt.rn.f64.s32 v,$1; mul.rn.f64 v,v,s; cvt.rn.f32.f64 $0,v; }""",
        "=f,r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip))


@dsl_user_op
def _fast_sigmoid_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Fast 3-instruction ``1 / (1 + exp(-x))`` with zero IEEE div CALL."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 t, e, d;\n"
            "mul.rn.f32 t, $1, 0fBFB8AA3B;\n"  # -log2(e) = -1.4426950408889634
            "ex2.approx.ftz.f32 e, t;\n"
            "add.rn.f32 d, e, 0f3F800000;\n"
            "rcp.approx.ftz.f32 $0, d; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_all_i32(cond: Int32, *, loc=None, ip=None) -> Int32:
    """Warp-uniform predicate via ``vote.sync.all.pred`` (proves uniformity to ptxas)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(cond).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p, q;\n"
            "setp.ne.b32 p, $1, 0;\n"
            "vote.sync.all.pred q, p, 0xffffffff;\n"
            "selp.s32 $0, 1, 0, q; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_127(amax: Float32, *, loc=None, ip=None) -> Float32:
    """Fast branchless ``127.0 / amax`` when ``amax > 0`` else ``0.0`` (no IEEE div CALL)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(amax).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 r; .reg .pred p;\n"
            "setp.gt.f32 p, $1, 0f00000000;\n"
            "rcp.approx.ftz.f32 r, $1;\n"
            "mul.rn.f32 r, r, 0f42fe0000;\n"
            "selp.f32 $0, r, 0f00000000, p; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_to_f32x2(u: Uint32, *, loc=None, ip=None):
    """Exact bit-shift unpack of bf16x2 ``u`` to two Float32 values (2 integer ops)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(u).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 lo, hi; shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; "
        "mov.b32 $0, lo; mov.b32 $1, hi; }",
        "=f,=f,r",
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
def _fmax_abs_f32(acc: Float32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(acc).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 av; abs.f32 av, $2; max.f32 $0, $1, av; }",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_as_u32(v: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(v).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async16_zfill(smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None):
    """16-byte ``cp.async.cg.L2::128B`` with automatic zero-fill when ``src_bytes == 0``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async8_zfill(smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None):
    """8-byte ``cp.async.ca`` with automatic zero-fill when ``src_bytes == 0``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 8, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _s8x4_scaled_to_f32x4(packed: Uint32, scale: Float32, *, loc=None, ip=None):
    """Exact PRMT-based unpack of 4 signed int8 bytes times FP32 ``scale`` (zero I2F)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 u, k, p0, p1, p2, p3; .reg .f32 f0, f1, f2, f3;\n"
        "xor.b32 u, $4, 0x80808080;\n"
        "mov.b32 k, 0x4b400000;\n"
        "prmt.b32 p0, u, k, 0x7650;\n"
        "prmt.b32 p1, u, k, 0x7651;\n"
        "prmt.b32 p2, u, k, 0x7652;\n"
        "prmt.b32 p3, u, k, 0x7653;\n"
        "mov.b32 f0, p0; mov.b32 f1, p1; mov.b32 f2, p2; mov.b32 f3, p3;\n"
        "sub.rn.f32 f0, f0, 0f4b400080;\n"
        "sub.rn.f32 f1, f1, 0f4b400080;\n"
        "sub.rn.f32 f2, f2, 0f4b400080;\n"
        "sub.rn.f32 f3, f3, 0f4b400080;\n"
        "mul.rn.f32 $0, f0, $5;\n"
        "mul.rn.f32 $1, f1, $5;\n"
        "mul.rn.f32 $2, f2, $5;\n"
        "mul.rn.f32 $3, f3, $5; }",
        "=f,=f,=f,=f,r,f",
        has_side_effects=False,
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
def _f32x4_to_hi_lo(v0, v1, v2, v3, inv, rb: int, *, loc=None, ip=None):
    """round(v * inv) (|v * inv| < 128 * 2^rb) as a signed (8 + rb)-bit value split into
    ``hi = t >> rb`` (four int8, one word) and ``lo = t & (2^rb - 1)`` (four rb-bit fields in
    the low bits): ``t = 2^rb hi + lo``."""
    rb = int(rb)
    mask = (1 << rb) - 1
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Float32(x).ir_value(loc=loc, ip=ip) for x in (v0, v1, v2, v3, inv)],
        "{ .reg .f32 a, b, c, d; .reg .b32 m, ua, ub, uc, ud, p, q, l;\n"
        "mov.b32 m, 0x4B400000;\n"
        "fma.rn.f32 a, $2, $6, m;\n"
        "fma.rn.f32 b, $3, $6, m;\n"
        "fma.rn.f32 c, $4, $6, m;\n"
        "fma.rn.f32 d, $5, $6, m;\n"
        "mov.b32 ua, a; mov.b32 ub, b; mov.b32 uc, c; mov.b32 ud, d;\n"
        f"and.b32 l, ua, {mask};\n"
        f"and.b32 m, ub, {mask}; shl.b32 m, m, {rb}; or.b32 l, l, m;\n"
        f"and.b32 m, uc, {mask}; shl.b32 m, m, {2 * rb}; or.b32 l, l, m;\n"
        f"and.b32 m, ud, {mask}; shl.b32 m, m, {3 * rb}; or.b32 $1, l, m;\n"
        f"shr.u32 ua, ua, {rb}; shr.u32 ub, ub, {rb}; shr.u32 uc, uc, {rb}; shr.u32 ud, ud, {rb};\n"
        "prmt.b32 p, ua, ub, 0x0040;\n"
        "prmt.b32 q, uc, ud, 0x0040;\n"
        "prmt.b32 $0, p, q, 0x5410; }",
        "=r,=r,f,f,f,f,f",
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
def _rcp_approx_scaled(amax: Float32, numer: float, *, loc=None, ip=None) -> Float32:
    """Fast branchless ``numer / amax`` when ``amax > 0`` else ``0.0`` (no IEEE div CALL)."""
    import struct

    bits = struct.unpack("<I", struct.pack("<f", float(numer)))[0]
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(amax).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 r; .reg .pred p;\n"
            "setp.gt.f32 p, $1, 0f00000000;\n"
            "rcp.approx.ftz.f32 r, $1;\n"
            f"mul.rn.f32 r, r, 0f{bits:08x};\n"
            "selp.f32 $0, r, 0f00000000, p; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_roundup_bf16(v: Float32, *, loc=None, ip=None):
    """A non-negative FP32 rounded up to its 16 high bits (a BF16): ``(bits >> 16, value)``.
    Block scales are stored this way: full FP32 exponent range, and the quantizer divides by the
    stored value itself, so the 8-bit mantissa costs no accuracy (the step grows by < 0.8%)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(v).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 u; mov.b32 u, $2; add.u32 u, u, 0xFFFF; and.b32 u, u, 0xFFFF0000;\n"
        "mov.b32 $1, u; shr.u32 $0, u, 16; }",
        "=r,=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_shared_bf16_to_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 u; ld.shared.u16 u, [$1]; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_bf16_to_f32_evict_first_pred(
    addr: Int64, pred: Int32, policy: Uint64, *, loc=None, ip=None
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
                Uint64(policy).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; .reg .b32 u; setp.ne.b32 p, $2, 0; mov.b32 u, 0;\n"
            "@p ld.global.nc.L2::cache_hint.u16 u, [$1], $3; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,l,r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_b16(addr: Int32, val: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.u16.u32 h, $1; st.shared.b16 [$0], h; }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lo_x4_scaled_to_f32x4(word: Uint32, shift: Int32, scale: Float32, rb: int, *, loc=None, ip=None):
    """Four rb-bit fields of ``word`` at bit ``shift`` + (0, rb, 8 rb, 9 rb), times ``scale``:
    the residuals of two neighbouring writer lanes (rb bytes each) for four columns."""
    rb = int(rb)
    mask = (1 << rb) - 1
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip), Int32(shift).ir_value(loc=loc, ip=ip),
         Float32(scale).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 u, a; .reg .f32 f;\n"
        "shr.u32 u, $4, $5;\n"
        f"and.b32 a, u, {mask}; cvt.rn.f32.u32 f, a; mul.rn.f32 $0, f, $6;\n"
        f"shr.u32 a, u, {rb}; and.b32 a, a, {mask}; cvt.rn.f32.u32 f, a; mul.rn.f32 $1, f, $6;\n"
        f"shr.u32 a, u, {8 * rb}; and.b32 a, a, {mask}; cvt.rn.f32.u32 f, a; mul.rn.f32 $2, f, $6;\n"
        f"shr.u32 a, u, {9 * rb}; and.b32 a, a, {mask}; cvt.rn.f32.u32 f, a; mul.rn.f32 $3, f, $6; }}",
        "=f,=f,=f,=f,r,r,f",
        has_side_effects=False,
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
def _ld_global_nc_bits_pred(addr: Int64, pred: Int32, nbytes: int, *, loc=None, ip=None) -> Uint32:
    """Predicated zero-extended 2- or 4-byte read-only load."""
    ty = "u16" if int(nbytes) == 2 else "u32"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0;\n"
            f"@p ld.global.nc.{ty} $0, [$1]; }}",
            "=r,l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_u32_evict_first_pred(
    addr: Int64, pred: Int32, policy: Uint64, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
                Uint64(policy).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0;\n"
            "@p ld.global.nc.L2::cache_hint.u32 $0, [$1], $3; }",
            "=r,l,r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_f16_from_f32(addr: Int32, val: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.rn.f16.f32 h, $1; st.shared.b16 [$0], h; }",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_f16_to_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; ld.shared.b16 h, [$1]; cvt.f32.f16 $0, h; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_f16_to_f32_evict_first_pred(
    addr: Int64, pred: Int32, policy: Uint64, *, loc=None, ip=None
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
                Uint64(policy).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; .reg .b16 h; setp.ne.b32 p, $2, 0; mov.b16 h, 0;\n"
            "@p ld.global.nc.L2::cache_hint.b16 h, [$1], $3; cvt.f32.f16 $0, h; }",
            "=f,l,r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_f32_evict_first_pred(
    addr: Int64, pred: Int32, policy: Uint64, *, loc=None, ip=None
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
                Uint64(policy).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.f32 $0, 0f00000000;\n"
            "@p ld.global.nc.L2::cache_hint.f32 $0, [$1], $3; }",
            "=f,l,r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _had128_quad_unscaled_branchless(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32,
    sg0: Float32, sg1: Float32, sg2: Float32, sg3: Float32, sg4: Float32,
):
    """Unnormalized H128 across one warp (4 elems/lane); caller folds ``1/sqrt(128)`` into scale."""
    s0 = v0 + v1
    d0 = v0 - v1
    s1 = v2 + v3
    d1 = v2 - v3
    h0 = s0 + s1
    h1 = d0 + d1
    h2 = s0 - s1
    h3 = d0 - d1
    sgs = (sg0, sg1, sg2, sg3, sg4)
    for i in cutlass.range_constexpr(5):
        st = 1 << i
        p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
        p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
        p2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
        p3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
        h0, h1, h2, h3 = _had_bfly_quad_fma(h0, h1, h2, h3, p0, p1, p2, p3, sgs[i])
    return h0, h1, h2, h3


@cute.jit
def _had128_quad_pair_unscaled_branchless(
    a0: Float32, a1: Float32, a2: Float32, a3: Float32,
    b0: Float32, b1: Float32, b2: Float32, b3: Float32,
    sg0: Float32, sg1: Float32, sg2: Float32, sg3: Float32, sg4: Float32,
):
    """Paired unnormalized H128 across one warp (overlapping SHFLs, zero ``rs`` multiply)."""
    as0 = a0 + a1
    ad0 = a0 - a1
    as1 = a2 + a3
    ad1 = a2 - a3
    ha0 = as0 + as1
    ha1 = ad0 + ad1
    ha2 = as0 - as1
    ha3 = ad0 - ad1

    bs0 = b0 + b1
    bd0 = b0 - b1
    bs1 = b2 + b3
    bd1 = b2 - b3
    hb0 = bs0 + bs1
    hb1 = bd0 + bd1
    hb2 = bs0 - bs1
    hb3 = bd0 - bd1

    sgs = (sg0, sg1, sg2, sg3, sg4)
    for i in cutlass.range_constexpr(5):
        st = 1 << i
        sg = sgs[i]
        pa0 = cute.arch.shuffle_sync_bfly(ha0, offset=st)
        pa1 = cute.arch.shuffle_sync_bfly(ha1, offset=st)
        pa2 = cute.arch.shuffle_sync_bfly(ha2, offset=st)
        pa3 = cute.arch.shuffle_sync_bfly(ha3, offset=st)
        pb0 = cute.arch.shuffle_sync_bfly(hb0, offset=st)
        pb1 = cute.arch.shuffle_sync_bfly(hb1, offset=st)
        pb2 = cute.arch.shuffle_sync_bfly(hb2, offset=st)
        pb3 = cute.arch.shuffle_sync_bfly(hb3, offset=st)
        ha0, ha1, ha2, ha3 = _had_bfly_quad_fma(ha0, ha1, ha2, ha3, pa0, pa1, pa2, pa3, sg)
        hb0, hb1, hb2, hb3 = _had_bfly_quad_fma(hb0, hb1, hb2, hb3, pb0, pb1, pb2, pb3, sg)
    return ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3


def _resolve_target_cc() -> tuple[int, int]:
    if torch.cuda.is_available():
        maj, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        return (int(maj), int(minor))
    return (12, 0)


def fitq_ws_a8_prerotate_default(
    *,
    broadcast_suh: bool,
    hidden_size: int,
    intermediate_size: int,
    capability: tuple[int, int] | None = None,
) -> bool:
    """Default hoisted INT8 pre-rotation policy for FITQ WS A8.

    - ``broadcast_suh=True``: O(T) unique-token pre-quantization wins everywhere.
    - SM120 (GDDR7 / 128 MiB L2): hoisted token-major INT8 pre-rotation removes
      all H128/quantize work from FC1 while writing half the bytes of FP16.
    - SM121 (LPDDR5X / 24 MiB L2): clean zero-WARPSYNC in-tile 16-row ping-pong
      rotation avoids the 285 MB per-route DRAM round-trip.
    """
    if 4 * int(intermediate_size) < int(hidden_size) // 8:
        return False
    if broadcast_suh:
        return True
    cc = _resolve_target_cc() if capability is None else tuple(capability)
    return tuple(cc) != (12, 1)


# ---------------------------------------------------------------------------
# Compact INT8 FC2 -> BF16/FP32 TopK-sum kernel (zero SMEM, 1 warp per unit)
# ---------------------------------------------------------------------------


class FitqTopKSumA8Kernel:
    """Zero-SMEM, 1-warp-per-(token, H128) reduction over compact per-32 INT8 FC2."""

    WARPS_PER_CTA = 8
    CTA_THREADS = 256

    def __init__(
        self,
        *,
        topk: int,
        hidden_size: int,
        full_rotation_output_dtype: str = "bf16",
        use_expert_map: bool = True,
        broadcast_svh: bool = False,
        direct: bool = False,
        fc2_group: int = 32,
        srow_exact: bool = False,
        fc2_bits: int = 8,
        wide_scales: bool = False,
    ):
        if int(fc2_group) not in (8, 16, 32):
            raise ValueError("FITQ A8 FC2 scale group must be 8, 16 or 32 columns")
        if int(fc2_bits) not in (8, 9, 10):
            raise ValueError("FITQ A8 FC2 output precision must be 8, 9 or 10 bits")
        self.direct = bool(direct)
        self.wide_scales = bool(wide_scales)
        self.fc2_group = int(fc2_group)
        self.srow_exact = bool(srow_exact)
        self.fc2_rb = int(fc2_bits) - 8
        self.topk = int(topk)
        self.hidden_size = int(hidden_size)
        self.full_rotation_output_dtype = str(full_rotation_output_dtype)
        self.full_rotation_output_bf16 = self.full_rotation_output_dtype == "bf16"
        self.use_expert_map = bool(use_expert_map)
        self.broadcast_svh = bool(broadcast_svh)

    @cute.jit
    def __call__(
        self,
        fc2_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        route_expert_ids_ptr: cute.Pointer,
        expert_map_ptr: cute.Pointer,
        svh_ptr: cute.Pointer,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        nblk = Int32(self.hidden_size // 128)
        total_units = active_m * nblk
        grid_x = (total_units + Int32(self.WARPS_PER_CTA - 1)) // Int32(self.WARPS_PER_CTA)
        # Keep flat 1-element layouts for pointer forwarding; all indexing uses explicit Int64.
        fc2_flat = cute.make_tensor(fc2_ptr, layout=cute.make_layout((Int64(1),), stride=(1,)))
        output_flat = cute.make_tensor(output_ptr, layout=cute.make_layout((Int64(1),), stride=(1,)))
        topk_weights_flat = cute.make_tensor(
            topk_weights_ptr,
            layout=cute.make_layout((active_m.to(Int64) * Int64(self.topk),), stride=(1,)),
        )
        route_expert_ids_flat = cute.make_tensor(
            route_expert_ids_ptr,
            layout=cute.make_layout((active_m.to(Int64) * Int64(self.topk),), stride=(1,)),
        )
        expert_map_flat = cute.make_tensor(
            expert_map_ptr,
            layout=cute.make_layout((route_num_experts.to(Int64),), stride=(1,)),
        )
        svh_flat = cute.make_tensor(svh_ptr, layout=cute.make_layout((Int64(1),), stride=(1,)))
        if cutlass.const_expr(self.direct):
            self.finalize_direct(fc2_flat, output_flat, active_m).launch(
                grid=(active_m, (self.hidden_size + 255) // 256, 1), block=[256, 1, 1], stream=stream)
        else:
            self.kernel_a8(
                fc2_flat,
                output_flat,
                topk_weights_flat,
                route_expert_ids_flat,
                expert_map_flat,
                svh_flat,
                weight_num_experts,
                route_num_experts,
                active_m,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.CTA_THREADS, 1, 1],
                stream=stream,
            )

    @cute.kernel
    def finalize_direct(self, fc2: cute.Tensor, output: cute.Tensor, active_m: Int32):
        tid, _, _ = cute.arch.thread_idx()
        token, group, _ = cute.arch.block_idx()
        col = Int32(group) * Int32(256) + Int32(tid)
        if col < Int32(self.hidden_size):
            row = Int64(token) * Int64(4 * (self.hidden_size + 4))
            ptr = get_ptr_as_int64(fc2, Int64(0)) + row
            shift = ld_global_nc_u32(ptr + Int64(4 * self.hidden_size)).to(Int32)
            value = ld_global_nc_u32(ptr + Int64(col) * Int64(4)).to(Int32)
            output[Int64(token) * Int64(self.hidden_size) + Int64(col)] = _fixed_result(value, shift).to(output.element_type)

    @cute.kernel
    def kernel_a8(
        self,
        fc2_flat: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        route_expert_ids_flat: cute.Tensor,
        expert_map_flat: cute.Tensor,
        svh_flat: cute.Tensor,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        unit = Int32(bidx) * Int32(self.WARPS_PER_CTA) + warp
        nblk = Int32(self.hidden_size // 128)
        total_units = active_m * nblk
        if unit < total_units:
            token = unit // nblk
            blk = unit - token * nblk
            col0 = blk * Int32(128) + lane * Int32(4)
            sc_idx = blk * Int32(128 // self.fc2_group) + (lane >> Int32((self.fc2_group // 4).bit_length() - 1))
            sg0 = _lane_bit_sign_f32(lane, Int32(1))
            sg1 = _lane_bit_sign_f32(lane, Int32(2))
            sg2 = _lane_bit_sign_f32(lane, Int32(4))
            sg3 = _lane_bit_sign_f32(lane, Int32(8))
            sg4 = _lane_bit_sign_f32(lane, Int32(16))

            fc2_base = get_ptr_as_int64(fc2_flat, Int64(0))
            svh_base = get_ptr_as_int64(svh_flat, Int64(0))
            out_base = get_ptr_as_int64(output_flat, Int64(0))
            row_stride_b = Int64(2 * self.hidden_size)
            h_i64 = Int64(self.hidden_size)
            col0_i64 = Int64(col0)
            sc_off_i64 = h_i64 + Int64(sc_idx) * Int64(2)
            # Row-scale pointer of the route's expert, left by FC2 after the block scales.
            res_off = self.hidden_size + (self.hidden_size // self.fc2_group) * 2
            rs_ptr_off_i64 = Int64((res_off + self.hidden_size * self.fc2_rb // 8 + 7) // 8 * 8)
            # Residual bits of this lane's 4 columns: writer lanes (q' = 0,1 or 2,3) of the
            # 32-column group, rb bytes each, fields at rb * 2w + (0, rb) of each.
            res_off_i64 = Int64(res_off) + Int64(
                (blk * Int32(4) + (lane >> Int32(3))) * Int32(4 * self.fc2_rb)
                + (lane & Int32(1)) * Int32(2 * self.fc2_rb)
            )
            res_shift = ((lane & Int32(7)) >> Int32(1)) * Int32(2 * self.fc2_rb)
            policy = create_l2_evict_first_policy()
            rs = Float32(_RS_H128)

            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)

            for route in cutlass.range_constexpr(self.topk):
                row = token * Int32(self.topk) + Int32(route)
                raw_expert = route_expert_ids_flat[row].to(Int32)
                expert = raw_expert
                if cutlass.const_expr(self.use_expert_map):
                    expert = Int32(-1)
                    if raw_expert >= Int32(0) and raw_expert < route_num_experts:
                        expert = expert_map_flat[raw_expert].to(Int32)
                valid = (expert >= Int32(0) and expert < weight_num_experts).to(Int32)
                safe_exp = cutlass.select_(valid != Int32(0), expert, Int32(0))
                if cutlass.const_expr(self.broadcast_svh):
                    s_addr = svh_base + col0_i64 * Int64(2)
                else:
                    s_addr = svh_base + (Int64(safe_exp) * h_i64 + col0_i64) * Int64(2)
                sp01, sp23 = _ld_global_nc_v2_u32_pred(s_addr, valid)
                row_ptr = fc2_base + Int64(row) * row_stride_b
                q4 = _ld_global_nc_u32_evict_first_pred(row_ptr + col0_i64, valid, policy)
                if cutlass.const_expr(self.wide_scales):
                    sc = _ld_global_nc_bf16_to_f32_evict_first_pred(row_ptr + sc_off_i64, valid, policy)
                else:
                    sc = _ld_global_nc_f16_to_f32_evict_first_pred(row_ptr + sc_off_i64, valid, policy)
                wt = Float32(0.0)
                if valid != Int32(0):
                    wt = topk_weights_flat[row].to(Float32)
                eff_sc = sc * (wt * rs)
                if cutlass.const_expr(self.fc2_rb > 0):
                    v0, v1, v2, v3 = _s8x4_scaled_to_f32x4(q4, eff_sc * Float32(1 << self.fc2_rb))
                    rbits = _ld_global_nc_bits_pred(row_ptr + res_off_i64, valid, 2 * self.fc2_rb)
                    e0, e1, e2, e3 = _lo_x4_scaled_to_f32x4(rbits, res_shift, eff_sc, self.fc2_rb)
                    v0 = v0 + e0
                    v1 = v1 + e1
                    v2 = v2 + e2
                    v3 = v3 + e3
                else:
                    v0, v1, v2, v3 = _s8x4_scaled_to_f32x4(q4, eff_sc)
                if cutlass.const_expr(self.srow_exact):
                    rp_lo, rp_hi = _ld_global_nc_v2_u32_pred(row_ptr + rs_ptr_off_i64, valid)
                    rs_ptr = Int64(rp_lo) | (Int64(rp_hi) << Int64(32))
                    rw01, rw23 = _ld_global_nc_v2_u32_pred(rs_ptr + col0_i64 * Int64(2), valid)
                    rw0, rw1 = f16x2_to_f32x2(rw01)
                    rw2, rw3 = f16x2_to_f32x2(rw23)
                    v0 = v0 * rw0
                    v1 = v1 * rw1
                    v2 = v2 * rw2
                    v3 = v3 * rw3
                h0, h1, h2, h3 = _had128_quad_unscaled_branchless(
                    v0, v1, v2, v3, sg0, sg1, sg2, sg3, sg4
                )
                s0, s1 = f16x2_to_f32x2(sp01)
                s2, s3 = f16x2_to_f32x2(sp23)
                acc0 = acc0 + h0 * s0
                acc1 = acc1 + h1 * s1
                acc2 = acc2 + h2 * s2
                acc3 = acc3 + h3 * s3

            if cutlass.const_expr(self.full_rotation_output_bf16):
                st_global_v2_u32(
                    out_base + (Int64(token) * h_i64 + col0_i64) * Int64(2),
                    _pack_f32x2_to_bf16x2_exact(acc0, acc1),
                    _pack_f32x2_to_bf16x2_exact(acc2, acc3),
                )
            else:
                st_global_v4_f32(
                    out_base + (Int64(token) * h_i64 + col0_i64) * Int64(4),
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                )


def compile_fitq_topk_sum_a8(
    *,
    topk: int,
    hidden_size: int,
    num_experts: int,
    route_num_experts: int,
    route_ids_dtype: torch.dtype = torch.int32,
    use_expert_map: bool = True,
    full_rotation_output_dtype: str = "bf16",
    broadcast_svh: bool = False,
    direct: bool = False,
    fc2_group: int = 32,
    srow_exact: bool = False,
    fc2_bits: int = 8,
    wide_scales: bool = False,
) -> W4A16TopKSumCompileResult:
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("top-k route expert ids must be int32 or int64")
    if full_rotation_output_dtype not in ("bf16", "fp32"):
        raise ValueError("full_rotation_output_dtype must be 'fp32' or 'bf16'")
    cache_key = (
        "fitq_topk_sum_a8",
        2,
        int(topk),
        int(hidden_size),
        str(full_rotation_output_dtype),
        str(route_ids_dtype),
        bool(use_expert_map),
        bool(broadcast_svh),
        bool(direct),
        int(fc2_group),
        bool(srow_exact),
        int(fc2_bits),
        bool(wide_scales),
    )
    cached = _FITQ_TOPK_SUM_A8_CACHE.get(cache_key)
    if cached is not None:
        return attach_programs(
            replace(
                cached,
                num_experts=int(num_experts),
                route_num_experts=int(route_num_experts),
            ),
            cached,
        )
    kernel = FitqTopKSumA8Kernel(
        topk=topk,
        hidden_size=hidden_size,
        full_rotation_output_dtype=full_rotation_output_dtype,
        use_expert_map=use_expert_map,
        broadcast_svh=broadcast_svh,
        direct=direct,
        fc2_group=fc2_group,
        srow_exact=srow_exact,
        fc2_bits=fc2_bits,
        wide_scales=wide_scales,
    )
    fc2_fake = make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16)
    out_dtype = cutlass.BFloat16 if full_rotation_output_dtype == "bf16" else cutlass.Float32
    output_fake = make_ptr(out_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    topk_weights_fake = make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
    route_cutlass_dtype = cutlass.Int32 if route_ids_dtype == torch.int32 else cutlass.Int64
    route_align = 4 if route_ids_dtype == torch.int32 else 8
    route_ids_fake = make_ptr(
        route_cutlass_dtype, route_align, cute.AddressSpace.gmem, assumed_align=route_align
    )
    expert_map_fake = make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4)
    svh_fake = make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16)
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=cache_key)
    compiled = b12x_compile(
        kernel,
        fc2_fake,
        output_fake,
        topk_weights_fake,
        route_ids_fake,
        expert_map_fake,
        svh_fake,
        Int32(num_experts),
        Int32(route_num_experts),
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("moe.w4a16.fitq_topk_sum_a8", 2, cache_key),
        dsl_compile_options=OptLevel(2),
    )
    result = W4A16TopKSumCompileResult(
        compiled=compiled,
        m=0,
        topk=int(topk),
        hidden_size=int(hidden_size),
        full_rotation=True,
        coupled_hadamard=False,
        num_experts=int(num_experts),
        route_num_experts=int(route_num_experts),
        route_ids_dtype=route_ids_dtype,
        use_expert_map=bool(use_expert_map),
        full_rotation_output_dtype=str(full_rotation_output_dtype),
        broadcast_svh=bool(broadcast_svh),
        reply_format=0,
        element_dtype="fp16",
    )
    attach_programs(result, compiled)
    _FITQ_TOPK_SUM_A8_CACHE[cache_key] = result
    return result


# ---------------------------------------------------------------------------
# Dedicated FITQ WS A8 routed-MoE prefill kernel
# ---------------------------------------------------------------------------


class FitqMixedTrellisWSA8Kernel(W4A16MixedTrellisKernel):
    """Warp-specialized FITQ INT8 (A8) routed-MoE prefill (SM120/SM121)."""

    WS_ABI_VERSION = 103
    WS_ROT_CTAS_PER_SM = 12

    def __init__(
        self,
        *,
        driver,
        tier0,
        tier1,
        max_shared_mem: int,
        descriptor_bits: int = 9,
        ws_tile_n: tuple[int, int] | None = None,
        dynamic_tiles: bool = False,
        prerotate: bool | None = None,
        direct: bool = False,
        direct_broadcast_svh: bool = False,
        fc2_group: int = 32,
        srow_exact: bool = False,
        rot_f16: bool = False,
        gate_bits: int = 8,
        fc2_bits: int = 8,
        wide_scales: bool = False,
        fc2_srow_exact: bool = False,
    ):
        self.direct = bool(direct)
        self.direct_broadcast_svh = bool(direct_broadcast_svh)
        self.direct_dot_exp = math.ceil(math.log2(
            128 * 12 * driver.intermediate_size * driver.top_k *
            max(t.fc1.fitq_output_unit * (57 if t.trellis_bits == 4 else 225) for t in (tier0, tier1))))
        self.a8_fc2_srow_exact = bool(fc2_srow_exact)
        if int(fc2_bits) not in (8, 9, 10):
            raise ValueError("FITQ A8 FC2 output precision must be 8, 9 or 10 bits")
        self.a8_fc2_rb = int(fc2_bits) - 8
        self.a8_wide_scales = bool(wide_scales)

        if int(gate_bits) not in (8, 10):
            raise ValueError("FITQ A8 staged gate precision must be 8 or 10 bits")
        self.a8_gate_bits = int(gate_bits)
        if int(fc2_group) not in (8, 16, 32):
            raise ValueError("FITQ A8 FC2 scale group must be 8, 16 or 32 columns")
        self.a8_fc2_group = int(fc2_group)
        self.a8_srow_exact = bool(srow_exact)
        self.a8_rot_f16 = bool(rot_f16)
        if self.direct and not self.a8_rot_f16:
            raise ValueError("K16 direct FC2 requires packed input rotation")
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            descriptor_bits=descriptor_bits,
            compact_weights=False,
        )
        d = driver
        if not bool(d.fc1.fitq):
            raise ValueError("FitqMixedTrellisWSA8Kernel requires FITQ codebook")
        if d.direct_topk_routes or d.coupled_hadamard or d.rotation_input_dtype != "bf16":
            raise ValueError(
                "FitqMixedTrellisWSA8Kernel requires packed routes, H128 rotation, and BF16 inputs"
            )
        block = int(d.moe_block_size)
        if block not in (16, 32, 64):
            raise ValueError("FitqMixedTrellisWSA8Kernel requires 16/32/64-row route blocks")
        hidden = int(self.hidden_size)
        inter = int(self.intermediate_size)
        if hidden % 128 or inter % 128:
            raise ValueError("FitqMixedTrellisWSA8Kernel requires H128-aligned hidden & inter")
        if ws_tile_n is None:
            tile_fc1, tile_fc2 = int(d.fc1.tile_n), int(d.fc2.tile_n)
        else:
            tile_fc1, tile_fc2 = int(ws_tile_n[0]), int(ws_tile_n[1])
        # Widen 128 -> 256 whenever divisible (2x A reuse + 2 consumer warps/SMSP).
        # Four consumer warps leave room for the independently scaled K16 dots
        # in the register file, and retain one complete H128 per output tile.
        if self.direct:
            tile_fc1, tile_fc2 = 128, 128
        if not self.direct and tile_fc1 == 128 and inter % 256 == 0:
            tile_fc1 = 256
        if not self.direct and tile_fc2 == 128 and hidden % 256 == 0:
            tile_fc2 = 256
        if tile_fc1 not in (128, 256) or tile_fc2 not in (128, 256):
            raise ValueError("FitqMixedTrellisWSA8Kernel requires 128/256-wide N tiles")
        if inter % tile_fc1 or hidden % tile_fc2:
            raise ValueError("gate/up halves and FC2 must hold whole N tiles")

        self.ws_m = block
        self.ws_mb = block // 16
        self.ws_tiles = (tile_fc1, tile_fc2)
        self.ws_bits = (int(tier0.trellis_bits), int(tier1.trellis_bits))
        self.ws_max_bits = max(self.ws_bits)
        self.ws_fitq = True
        self.ws_a8 = True
        self.ws_wire = False
        self.row_addresses = False
        self.broadcast_suh = bool(d.broadcast_suh)
        # Keep ws_prerotate=False in MixedTrellisCompileResult so make_mixed_trellis_buffers
        # aliases rotation_up to rotation_gate (zero extra VRAM; gate+up INT8 both fit in rotation_gate).
        self.ws_prerotate = False
        self.ws_dynamic = bool(dynamic_tiles)
        self.ws_bidir_claim = bool(self.ws_dynamic)
        self.ws_stream_store = int(d.size_m) >= 512
        self.ws_claim_state_words = 2
        self.ws_rot_ctas_per_sm = int(self.WS_ROT_CTAS_PER_SM)

        cc = _resolve_target_cc()
        self.ws_target_cc = cc
        if prerotate is None:
            self.ws_prerotate_a8 = fitq_ws_a8_prerotate_default(
                broadcast_suh=self.broadcast_suh,
                hidden_size=hidden,
                intermediate_size=inter,
                capability=cc,
            )
        else:
            if bool(prerotate) and 4 * inter < hidden // 8:
                raise ValueError("hoisted FITQ A8 prerotation requires 4*inter >= hidden/8")
            self.ws_prerotate_a8 = bool(prerotate)
        if self.broadcast_suh and not self.ws_prerotate_a8:
            # Broadcast SUH always uses O(T) token pre-quantization when storage allows.
            if 4 * inter >= hidden // 8:
                self.ws_prerotate_a8 = True

        # Compact INT8 A-slot: block * 128 B swizzled INT8 + block * 8 B interleaved (a_sc, t6_bias).
        self.ws_a_payload_bytes = block * 128
        self.a8_groups = 8 if direct else 1
        self.ws_a_slot = block * (128 + self.a8_groups * 8)  # 8704 B for block=64 (128-byte aligned)
        self.ws_tile_slot = 4 * (_TILE_HEADER_WORDS + block)

        def _build_layout(
            tile_n: int,
            *,
            gate_bytes: int = 0,
            up_tmp_bytes: int = 0,
            raw_bytes: int = 0,
            fc2_sc_bytes: int = 0,
            want_a: tuple[int, ...] = (3, 2),
        ):
            bc_slot = 4 * (tile_n // 16) * 32 * self.ws_max_bits
            fixed = (
                gate_bytes
                + up_tmp_bytes
                + raw_bytes
                + fc2_sc_bytes
                + _TILE_STAGES * (self.ws_tile_slot + 2 * _BARRIER_BYTES)
                + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            )
            budget = int(max_shared_mem) - 1024 - fixed
            chosen_a, chosen_bc = 0, 0
            for cand_a in want_a:
                rest = budget - cand_a * (self.ws_a_slot + 2 * _BARRIER_BYTES)
                cand_bc = (
                    min(_MAX_BC_STAGES, rest // (bc_slot + 2 * _BARRIER_BYTES))
                    if rest > 0
                    else 0
                )
                if cand_bc >= 3 or (cand_a == want_a[-1] and cand_bc >= 2):
                    chosen_a, chosen_bc = cand_a, cand_bc
                    break
            if chosen_bc < 2:
                raise ValueError(
                    f"FitqMixedTrellisWSA8Kernel SMEM overflow: tile_n={tile_n} "
                    f"max_shared_mem={max_shared_mem} fixed={fixed}"
                )
            a_off = 0
            raw_off = a_off + chosen_a * self.ws_a_slot
            bc_off = raw_off + raw_bytes
            gate_off = bc_off + chosen_bc * bc_slot
            up_tmp_off = gate_off + gate_bytes
            fc2_sc_off = up_tmp_off + up_tmp_bytes
            tile_off = fc2_sc_off + fc2_sc_bytes
            bar_a_full = tile_off + _TILE_STAGES * self.ws_tile_slot
            bar_a_empty = bar_a_full + chosen_a * _BARRIER_BYTES
            bar_bc_full = bar_a_empty + chosen_a * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + chosen_bc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + chosen_bc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _TILE_STAGES * _BARRIER_BYTES
            claim_off = bar_t_empty + _TILE_STAGES * _BARRIER_BYTES
            smem_bytes = claim_off + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            return {
                "a_stages": chosen_a,
                "bc_stages": chosen_bc,
                "bc_slot": bc_slot,
                "a_off": a_off,
                "raw_off": raw_off,
                "bc_off": bc_off,
                "gate_off": gate_off,
                "up_tmp_off": up_tmp_off,
                "fc2_sc_off": fc2_sc_off,
                "tile_off": tile_off,
                "bar_a_full": bar_a_full,
                "bar_a_empty": bar_a_empty,
                "bar_bc_full": bar_bc_full,
                "bar_bc_empty": bar_bc_empty,
                "bar_t_full": bar_t_full,
                "bar_t_empty": bar_t_empty,
                "claim_off": claim_off,
                "smem_bytes": smem_bytes,
                "shared_words": (smem_bytes + 3) // 4,
            }

        # FC1 fused gate+up+act+H128+INT8 layout: compact per-32-col INT8+FP16-scale
        # gate staging saves 15 KiB SMEM vs FP16, unlocking BOTH bc_stages=4 AND a
        # 3-stage 16-row async raw BF16 ring (2 cp.async groups in flight) on SM121.
        # The 10-bit gate's 2-bit residual plane takes the third raw stage's room on SM121.
        self.ws_raw_stages = 3 if self.a8_gate_bits == 8 else 2
        raw_bytes = 0 if self.ws_prerotate_a8 else (self.ws_raw_stages * 16 * 256)
        fc1_want_a = (3, 2) if self.ws_prerotate_a8 else (2,)
        gate_compact_bytes = block * tile_fc1 + block * (tile_fc1 // 32) * 2
        if self.a8_gate_bits == 10:
            gate_compact_bytes += block * tile_fc1 // 4
        self._layout_fc1 = _build_layout(
            tile_fc1,
            gate_bytes=gate_compact_bytes,
            up_tmp_bytes=4 * tile_fc1 * 2,
            raw_bytes=raw_bytes,
            want_a=fc1_want_a,
        )
        # FC2 layout: compact INT8 A + deeper bc ring + 1 KiB FP16 scale staging
        self._layout_fc2 = _build_layout(
            tile_fc2,
            fc2_sc_bytes=(8 * tile_fc2 * 4 if self.direct else
                          block * (tile_fc2 // 32) * 2 if self.a8_fc2_group == 32 else 0),
            want_a=(4, 3, 2),
        )

        self._ws_set_phase(True)
        self.blocks_per_sm = 1
        max_smem = max(self._layout_fc1["smem_bytes"], self._layout_fc2["smem_bytes"])
        if max_smem > int(max_shared_mem):
            raise ValueError("FitqMixedTrellisWSA8Kernel SMEM exceeds device limit")
        self._ws_max_smem_bytes = max_smem
        self._ws_max_shared_words = (max_smem + 3) // 4
        self.ws_smem_bytes = max_smem
        self.shared_words = self._ws_max_shared_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            "fitq_mixed_trellis_ws_a8",
            self.WS_ABI_VERSION, self.direct, self.direct_broadcast_svh,
            super().__cache_key__,
            self.ws_tiles,
            self.ws_dynamic,
            self.ws_prerotate_a8,
            self.broadcast_suh,
            self.ws_stream_store,
            self.ws_target_cc,
            self._layout_fc1["a_stages"],
            self._layout_fc1["bc_stages"],
            self._layout_fc2["a_stages"],
            self._layout_fc2["bc_stages"],
            self.a8_fc2_group,
            self.a8_srow_exact,
            self.a8_rot_f16,
            self.a8_gate_bits,
            self.ws_raw_stages,
            self.a8_fc2_rb,
            self.a8_wide_scales,
            self.a8_fc2_srow_exact,
        )

    def _ws_set_phase(self, is_fc1: bool):
        tile_n = self.ws_tiles[0 if is_fc1 else 1]
        self.ws_n = tile_n
        self.ws_n16 = tile_n // 16
        self.ws_consumer_warps = tile_n // 32
        self.ws_consumer_threads = tile_n
        self.ws_consumer_slots = tile_n
        self.ws_threads = self.ws_consumer_slots + _PRODUCER_THREADS
        self.ws_setmaxnreg = self.ws_threads > 256
        lay = self._layout_fc1 if is_fc1 else self._layout_fc2
        self.ws_a_stages = lay["a_stages"]
        self.ws_bc_stages = lay["bc_stages"]
        self.ws_bc_slot = lay["bc_slot"]
        self.ws_a_off = lay["a_off"]
        self.ws_raw_off = lay["raw_off"]
        self.ws_bc_off = lay["bc_off"]
        self.ws_gate_off = lay["gate_off"]
        self.ws_up_tmp_off = lay["up_tmp_off"]
        self.ws_fc2_sc_off = lay["fc2_sc_off"]
        self.ws_tile_off = lay["tile_off"]
        self.ws_bar_a_full = lay["bar_a_full"]
        self.ws_bar_a_empty = lay["bar_a_empty"]
        self.ws_bar_bc_full = lay["bar_bc_full"]
        self.ws_bar_bc_empty = lay["bar_bc_empty"]
        self.ws_bar_t_full = lay["bar_t_full"]
        self.ws_bar_t_empty = lay["bar_t_empty"]
        self.ws_claim_off = lay["claim_off"]
        self.ws_smem_bytes = lay["smem_bytes"]
        self.shared_words = lay["shared_words"]

    # ------------------------------------------------------------------
    # Host entry: exact same ABI as W4A16MixedTrellisWSKernel.__call__
    # ------------------------------------------------------------------

    @cute.jit
    def __call__(
        self,
        rotation_input_ptr: cute.Pointer,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        t0_w13_ptr: cute.Pointer,
        t0_w2_ptr: cute.Pointer,
        t0_w13_scales_ptr: cute.Pointer,
        t0_w2_scales_ptr: cute.Pointer,
        t0_w13_global_ptr: cute.Pointer,
        t0_w2_global_ptr: cute.Pointer,
        t1_w13_ptr: cute.Pointer,
        t1_w2_ptr: cute.Pointer,
        t1_w13_scales_ptr: cute.Pointer,
        t1_w2_scales_ptr: cute.Pointer,
        t1_w13_global_ptr: cute.Pointer,
        t1_w2_global_ptr: cute.Pointer,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        packed_route_indices: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map_ptr: cute.Pointer,
        global_to_combined_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        fc1_scratch: cute.Tensor,
        fc2_scratch: cute.Tensor,
        workspace: cute.Tensor,
        intermediate_rotations_ptr: cute.Pointer,
        gate_suh_ptr: cute.Pointer,
        up_suh_ptr: cute.Pointer,
        trellis_lut_ptr: cute.Pointer,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        direct_svh_ptr=None,
        direct_bound_ptr=None,
    ):
        tier0_experts = Int64(tier0_num_experts)
        tier1_experts = Int64(tier1_num_experts)
        tier0_fc2 = Int64(tier0_fc2_experts)
        tier1_fc2 = Int64(tier1_fc2_experts)
        tier0_gate = Int64(tier0_gate_experts)
        tier1_gate = Int64(tier1_gate_experts)
        total_experts = tier0_experts + tier1_experts
        h16 = Int64(self.hidden_size // 16)
        fc1_n16 = Int64(self.driver.fc1_cols // 16)
        i16 = Int64(self.intermediate_size // 16)
        b0 = Int64(8 * self.tier0.trellis_bits)
        b1 = Int64(8 * self.tier1.trellis_bits)
        fc1_cols = Int64(self.driver.fc1_cols)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        t0_w13 = flat(t0_w13_ptr, tier0_gate * h16 * fc1_n16 * b0)
        t1_w13 = flat(t1_w13_ptr, tier1_gate * h16 * fc1_n16 * b1)
        t0_w2 = flat(t0_w2_ptr, tier0_fc2 * i16 * h16 * b0)
        t1_w2 = flat(t1_w2_ptr, tier1_fc2 * i16 * h16 * b1)
        t0_w13_global = flat(t0_w13_global_ptr, tier0_gate * fc1_cols)
        t1_w13_global = flat(t1_w13_global_ptr, tier1_gate * fc1_cols)
        t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2 * Int64(self.hidden_size))
        t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2 * Int64(self.hidden_size))
        descriptor_map = flat(descriptor_map_ptr, Int64(3) * total_experts)
        intermediate_rotations = flat(
            intermediate_rotations_ptr, total_experts * Int64(3 * self.intermediate_size)
        )
        suh_rows = Int64(1) if cutlass.const_expr(self.broadcast_suh) else total_experts
        gate_suh = flat(gate_suh_ptr, suh_rows * Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, suh_rows * Int64(self.hidden_size))
        rotation_input = flat(rotation_input_ptr, active_m.to(Int64) * Int64(self.hidden_size))

        fc1_a_src = rotation_input
        fc1_meta_src = fc1
        if cutlass.const_expr(self.ws_prerotate_a8):
            global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(Int64))
            if cutlass.const_expr(self.broadcast_suh):
                self.ws_token_prerotate_a8_kernel(
                    rotation_input,
                    rotation_gate,
                    fc1,
                    gate_suh,
                    up_suh,
                    active_m,
                ).launch(
                    grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                    block=[256, 1, 1],
                    stream=stream,
                )
            elif cutlass.const_expr(self.a8_rot_f16 and self.top_k <= 8):
                self.ws_route_prerotate_a8_h2_kernel(
                    rotation_input,
                    rotation_gate,
                    fc1,
                    gate_suh,
                    up_suh,
                    raw_topk_ids,
                    global_to_combined,
                    route_num_experts,
                    tier0_num_experts + tier1_num_experts,
                    active_m,
                ).launch(
                    grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                    block=[256, 1, 1],
                    stream=stream,
                )
            else:
                self.ws_route_prerotate_a8_kernel(
                    rotation_input,
                    rotation_gate,
                    fc1,
                    gate_suh,
                    up_suh,
                    raw_topk_ids,
                    global_to_combined,
                    route_num_experts,
                    tier0_num_experts + tier1_num_experts,
                    active_m,
                ).launch(
                    grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                    block=[256, 1, 1],
                    stream=stream,
                )
            fc1_a_src = rotation_gate

        self._ws_set_phase(True)
        self.ws_fc1_act_a8_kernel(
            fc1_a_src,
            fc1_meta_src,
            t0_w13,
            t1_w13,
            t0_w13_global,
            t1_w13_global,
            activated,
            intermediate_rotations,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            gate_suh,
            up_suh,
            tier0_num_experts,
            tier1_num_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            active_m,
            workspace,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.ws_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

        self._ws_set_phase(False)
        direct_weights = None
        direct_svh = None
        if cutlass.const_expr(self.direct):
            direct_weights = flat(topk_weights_ptr, active_m.to(Int64) * Int64(self.top_k))
            direct_svh = flat(direct_svh_ptr, Int64(1))
            global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(Int64))
            self.prepare_direct(activated, fc2, direct_weights, raw_topk_ids, global_to_combined,
                                descriptor_map, flat(direct_bound_ptr, Int64(1)),
                                tier0_num_experts + tier1_num_experts, route_num_experts).launch(
                grid=(active_m, 1, 1), block=[256, 1, 1], stream=stream)
        self.ws_fc2_a8_kernel(
            activated,
            t0_w2,
            t1_w2,
            t0_w2_global,
            t1_w2_global,
            fc2,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            workspace,
            direct_weights, direct_svh,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.ws_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words

    # ------------------------------------------------------------------
    # Hoisted pre-rotation + INT8 quantization kernels (O(T) & token-major)
    # ------------------------------------------------------------------

    @cute.jit
    def _quantize_and_store_a8_warp(
        self,
        h0: Float32,
        h1: Float32,
        h2: Float32,
        h3: Float32,
        lane: Int32,
        odd: Int32,
        src_lane: Int32,
        data_addr: Int64,
        meta_addr: Int64,
        stream_hint: cutlass.Constexpr,
    ):
        """Quantize unscaled H128 warp quad -> IMMA-ordered INT8 + (a_sc, t6_bias) float2."""
        amax = _fmax_abs_f32(Float32(0.0), h0)
        amax = _fmax_abs_f32(amax, h1)
        amax = _fmax_abs_f32(amax, h2)
        amax = _fmax_abs_f32(amax, h3)
        for si in cutlass.range_constexpr(2 if self.direct else 5):
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
        inv = _rcp_approx_127(amax)
        nat = f32x4_to_s8x4(h0, h1, h2, h3, inv)
        lo_w = cute.arch.shuffle_sync(nat, src_lane)
        hi_w = cute.arch.shuffle_sync(nat, src_lane + Int32(2))
        packed = cutlass.select_(
            odd != Int32(0),
            prmt_b32(lo_w, hi_w, 0x7632),
            prmt_b32(lo_w, hi_w, 0x5410),
        )
        if cutlass.const_expr(stream_hint):
            st_global_u32_l2hint(data_addr, packed, create_l2_evict_first_policy())
        else:
            st_global_u32(data_addr, packed)
        s_sum = dp4a_s8_ones(nat, Int32(0))
        for si in cutlass.range_constexpr(2 if self.direct else 5):
            s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
        writer = (lane & Int32(3)) if cutlass.const_expr(self.direct) else lane
        if writer == Int32(0):
            dst_meta = meta_addr
            if cutlass.const_expr(self.direct):
                dst_meta = dst_meta + Int64(lane >> Int32(2)) * Int64(8)
            a_sc = amax * Float32(_RS_H128_DIV_127)
            t6_b = -Float32(s_sum) * a_sc
            if cutlass.const_expr(stream_hint):
                st_global_v2_u32_l2hint(
                    dst_meta, _f32_as_u32(a_sc), _f32_as_u32(t6_b), create_l2_evict_first_policy()
                )
            else:
                st_global_v2_u32(dst_meta, _f32_as_u32(a_sc), _f32_as_u32(t6_b))

    @cute.kernel
    def prepare_direct(self, act: cute.Tensor, output: cute.Tensor, weights: cute.Tensor,
                       ids: cute.Tensor, expert_map: cute.Tensor, desc: cute.Tensor,
                       bounds: cute.Tensor, experts: Int32, route_experts: Int32):
        tid, _, _ = cute.arch.thread_idx()
        token, _, _ = cute.arch.block_idx()
        row = get_ptr_as_int64(output, Int64(0)) + Int64(token) * Int64(4 * (self.hidden_size + 4))
        for chunk in cutlass.range_constexpr((self.hidden_size + 255) // 256):
            col = Int32(tid) + Int32(chunk * 256)
            if col < Int32(self.hidden_size):
                st_global_u32(row + col.to(Int64) * Int64(4), Uint32(0))
        if Int32(tid) < Int32(32):
            lane = Int32(tid)
            exp = Int32(-600)
            blocks = self.intermediate_size // (128 // self.a8_groups)
            for i in cutlass.range_constexpr((self.top_k * blocks + 31) // 32):
                index = lane + Int32(32 * i)
                if index < Int32(self.top_k * blocks):
                    route = Int64(token) * Int64(self.top_k) + (index // Int32(blocks)).to(Int64)
                    raw = ids[route].to(Int32)
                    if raw >= Int32(0) and raw < route_experts:
                        expert = expert_map[raw].to(Int32)
                        if expert >= Int32(0) and expert < experts:
                            if desc[expert] >= Int32(0) and desc[experts + expert] >= Int32(0) and desc[experts * Int32(2) + expert] >= Int32(0):
                                meta = get_ptr_as_int64(act, Int64(0)) + route * Int64(2 * self.intermediate_size)
                                a = u32_as_f32(ld_global_nc_u32(meta + Int64(self.intermediate_size) + (index % Int32(blocks)).to(Int64) * Int64(8)))
                                exp = cutlass.max(exp, _abs_exp_upper(a) + _abs_exp_upper(weights[route]))
            for j in cutlass.range_constexpr(5):
                exp = cutlass.max(exp, cute.arch.shuffle_sync_bfly(exp, offset=1 << j))
            if lane == Int32(0):
                # |q_A| <= 128. The decoded magnitude is <= 57 (T4) or <= 225 (T6).
                # The H128 row has L1 norm sqrt(128) < 12. All K route magnitudes
                # together fit below 2^29 integer units, including rounding slack.
                e = exp + _abs_exp_upper(bounds[0]) + Int32(self.direct_dot_exp)
                shift = cutlass.min(Int32(500), Int32(29) - e)
                st_global_u32(row + Int64(4 * self.hidden_size), shift.to(Uint32))

    @cute.kernel
    def ws_token_prerotate_a8_kernel(
        self,
        x_input: cute.Tensor,
        rot_out: cute.Tensor,
        meta_out: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        active_m: Int32,
    ):
        """O(T) token-only H128 + INT8 quantize for broadcast (uniform) SUH."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        nblk = Int32(self.hidden_size // 128)
        unit = Int32(bidx) * Int32(8) + (tid >> Int32(5))
        stride = Int32(gdim) * Int32(8)
        total = active_m * nblk
        h_i64 = Int64(self.hidden_size)
        meta_row_b = Int64(self.a8_groups * self.hidden_size // 8)
        meta_half_b = Int64(self.a8_groups * self.hidden_size // 16)
        x_base = get_ptr_as_int64(x_input, Int64(0))
        rot_base = get_ptr_as_int64(rot_out, Int64(0))
        meta_base = get_ptr_as_int64(meta_out, Int64(0))
        gsuh_base = get_ptr_as_int64(gate_suh, Int64(0))
        usuh_base = get_ptr_as_int64(up_suh, Int64(0))
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        while unit < total:
            tok = unit // nblk
            kb = unit - tok * nblk
            col_i64 = Int64(kb * Int32(128) + lane * Int32(4))
            xw0, xw1 = ld_global_nc_v2_u32(x_base + (Int64(tok) * h_i64 + col_i64) * Int64(2))
            x0, x1 = _bf16x2_to_f32x2(xw0)
            x2, x3 = _bf16x2_to_f32x2(xw1)
            gw0, gw1 = ld_global_nc_v2_u32(gsuh_base + col_i64 * Int64(2))
            uw0, uw1 = ld_global_nc_v2_u32(usuh_base + col_i64 * Int64(2))
            gs0, gs1 = f16x2_to_f32x2(gw0)
            gs2, gs3 = f16x2_to_f32x2(gw1)
            us0, us1 = f16x2_to_f32x2(uw0)
            us2, us3 = f16x2_to_f32x2(uw1)
            gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = _had128_quad_pair_unscaled_branchless(
                x0 * gs0, x1 * gs1, x2 * gs2, x3 * gs3,
                x0 * us0, x1 * us1, x2 * us2, x3 * us3,
                sg0, sg1, sg2, sg3, sg4,
            )
            row_rot = rot_base + Int64(tok) * (Int64(2) * h_i64)
            row_meta = meta_base + Int64(tok) * meta_row_b + Int64(kb) * Int64(8 * self.a8_groups)
            self._quantize_and_store_a8_warp(
                gh0, gh1, gh2, gh3, lane, odd, src_lane,
                row_rot + col_i64, row_meta, False,
            )
            self._quantize_and_store_a8_warp(
                uh0, uh1, uh2, uh3, lane, odd, src_lane,
                row_rot + h_i64 + col_i64, row_meta + meta_half_b, False,
            )
            unit += stride

    @cute.kernel
    def ws_route_prerotate_a8_kernel(
        self,
        x_input: cute.Tensor,
        rot_out: cute.Tensor,
        meta_out: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
        active_m: Int32,
    ):
        """Token-major per-route H128 + INT8 quantize (reads BF16 X once per token)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        nblk = Int32(self.hidden_size // 128)
        unit = Int32(bidx) * Int32(8) + (tid >> Int32(5))
        stride = Int32(gdim) * Int32(8)
        total = active_m * nblk
        h_i64 = Int64(self.hidden_size)
        meta_row_b = Int64(self.a8_groups * self.hidden_size // 8)
        meta_half_b = Int64(self.a8_groups * self.hidden_size // 16)
        topk_i32 = Int32(self.top_k)
        topk_i64 = Int64(self.top_k)
        x_base = get_ptr_as_int64(x_input, Int64(0))
        rot_base = get_ptr_as_int64(rot_out, Int64(0))
        meta_base = get_ptr_as_int64(meta_out, Int64(0))
        gsuh_base = get_ptr_as_int64(gate_suh, Int64(0))
        usuh_base = get_ptr_as_int64(up_suh, Int64(0))
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        while unit < total:
            tok = unit // nblk
            kb = unit - tok * nblk
            col_i64 = Int64(kb * Int32(128) + lane * Int32(4))
            xw0, xw1 = ld_global_nc_v2_u32(x_base + (Int64(tok) * h_i64 + col_i64) * Int64(2))
            x0, x1 = _bf16x2_to_f32x2(xw0)
            x2, x3 = _bf16x2_to_f32x2(xw1)
            tok_route0 = Int64(tok) * topk_i64

            if cutlass.const_expr(self.top_k <= 32):
                my_exp = Int32(-1)
                if lane < topk_i32:
                    g_exp = raw_topk_ids[tok * topk_i32 + lane].to(Int32)
                    if g_exp >= Int32(0) and g_exp < route_num_experts:
                        c_exp = global_to_combined[g_exp].to(Int32)
                        if c_exp >= Int32(0) and c_exp < total_experts:
                            my_exp = c_exp
                ex_cur = cute.arch.shuffle_sync(my_exp, Int32(0))
                ok_cur = (ex_cur >= Int32(0)).to(Int32)
                s_off0 = (Int64(cutlass.select_(ok_cur != Int32(0), ex_cur, Int32(0))) * h_i64 + col_i64) * Int64(2)
                cgw0, cgw1 = _ld_global_nc_v2_u32_pred(gsuh_base + s_off0, ok_cur)
                cuw0, cuw1 = _ld_global_nc_v2_u32_pred(usuh_base + s_off0, ok_cur)
                j = Int32(0)
                while j < topk_i32:
                    nxt_j = j + Int32(1)
                    ok_nxt = Int32(0)
                    ngw0 = Uint32(0)
                    ngw1 = Uint32(0)
                    nuw0 = Uint32(0)
                    nuw1 = Uint32(0)
                    if nxt_j < topk_i32:
                        ex_nxt = cute.arch.shuffle_sync(my_exp, nxt_j)
                        ok_nxt = (ex_nxt >= Int32(0)).to(Int32)
                        sn_off = (
                            Int64(cutlass.select_(ok_nxt != Int32(0), ex_nxt, Int32(0))) * h_i64
                            + col_i64
                        ) * Int64(2)
                        ngw0, ngw1 = _ld_global_nc_v2_u32_pred(gsuh_base + sn_off, ok_nxt)
                        nuw0, nuw1 = _ld_global_nc_v2_u32_pred(usuh_base + sn_off, ok_nxt)
                    if ok_cur != Int32(0):
                        gs0, gs1 = f16x2_to_f32x2(cgw0)
                        gs2, gs3 = f16x2_to_f32x2(cgw1)
                        us0, us1 = f16x2_to_f32x2(cuw0)
                        us2, us3 = f16x2_to_f32x2(cuw1)
                        gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = _had128_quad_pair_unscaled_branchless(
                            x0 * gs0, x1 * gs1, x2 * gs2, x3 * gs3,
                            x0 * us0, x1 * us1, x2 * us2, x3 * us3,
                            sg0, sg1, sg2, sg3, sg4,
                        )
                        route_id = tok_route0 + Int64(j)
                        row_rot = rot_base + route_id * (Int64(2) * h_i64)
                        row_meta = meta_base + route_id * meta_row_b + Int64(kb) * Int64(8 * self.a8_groups)
                        self._quantize_and_store_a8_warp(
                            gh0, gh1, gh2, gh3, lane, odd, src_lane,
                            row_rot + col_i64, row_meta, False,
                        )
                        self._quantize_and_store_a8_warp(
                            uh0, uh1, uh2, uh3, lane, odd, src_lane,
                            row_rot + h_i64 + col_i64, row_meta + meta_half_b, False,
                        )
                    ok_cur = ok_nxt
                    cgw0, cgw1 = ngw0, ngw1
                    cuw0, cuw1 = nuw0, nuw1
                    j = nxt_j
            else:
                for j in cutlass.range_constexpr(self.top_k):
                    g_exp = raw_topk_ids[tok * topk_i32 + Int32(j)].to(Int32)
                    c_exp = Int32(-1)
                    if g_exp >= Int32(0) and g_exp < route_num_experts:
                        c_exp = global_to_combined[g_exp].to(Int32)
                    if c_exp >= Int32(0) and c_exp < total_experts:
                        s_off = (Int64(c_exp) * h_i64 + col_i64) * Int64(2)
                        gw0, gw1 = ld_global_nc_v2_u32(gsuh_base + s_off)
                        uw0, uw1 = ld_global_nc_v2_u32(usuh_base + s_off)
                        gs0, gs1 = f16x2_to_f32x2(gw0)
                        gs2, gs3 = f16x2_to_f32x2(gw1)
                        us0, us1 = f16x2_to_f32x2(uw0)
                        us2, us3 = f16x2_to_f32x2(uw1)
                        gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = _had128_quad_pair_unscaled_branchless(
                            x0 * gs0, x1 * gs1, x2 * gs2, x3 * gs3,
                            x0 * us0, x1 * us1, x2 * us2, x3 * us3,
                            sg0, sg1, sg2, sg3, sg4,
                        )
                        route_id = tok_route0 + Int64(j)
                        row_rot = rot_base + route_id * (Int64(2) * h_i64)
                        row_meta = meta_base + route_id * meta_row_b + Int64(kb) * Int64(8 * self.a8_groups)
                        self._quantize_and_store_a8_warp(
                            gh0, gh1, gh2, gh3, lane, odd, src_lane,
                            row_rot + col_i64, row_meta, False,
                        )
                        self._quantize_and_store_a8_warp(
                            uh0, uh1, uh2, uh3, lane, odd, src_lane,
                            row_rot + h_i64 + col_i64, row_meta + meta_half_b, False,
                        )
            unit += stride

    @cute.kernel
    def ws_route_prerotate_a8_h2_kernel(
        self,
        x_input: cute.Tensor,
        rot_out: cute.Tensor,
        meta_out: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
        active_m: Int32,
    ):
        """Packed-FP16 per-route H128 + INT8 quantize: one warp per (token, 128-wide K block),
        one quad of lanes per route (top_k <= 8), 32 K elements per lane. The token's block is
        read once (64 B per lane); every route's gate and up row block takes two cross-lane
        stages and leaves as coalesced 16-byte stores in the IMMA K order."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        part = lane & Int32(3)
        quad = lane >> Int32(2)
        nblk = Int32(self.hidden_size // 128)
        unit = Int32(bidx) * Int32(8) + (tid >> Int32(5))
        stride = Int32(gdim) * Int32(8)
        total = active_m * nblk
        h_i64 = Int64(self.hidden_size)
        meta_row_b = Int64(self.a8_groups * self.hidden_size // 8)
        meta_half_b = Int64(self.a8_groups * self.hidden_size // 16)
        topk_i32 = Int32(self.top_k)
        x_base = get_ptr_as_int64(x_input, Int64(0))
        rot_base = get_ptr_as_int64(rot_out, Int64(0))
        meta_base = get_ptr_as_int64(meta_out, Int64(0))
        suh_bases = (get_ptr_as_int64(gate_suh, Int64(0)), get_ptr_as_int64(up_suh, Int64(0)))
        col = Int64(part) * Int64(32)

        while unit < total:
            tok = unit // nblk
            kb = unit - tok * nblk
            my_exp = Int32(-1)
            if lane < topk_i32:
                g_exp = raw_topk_ids[tok * topk_i32 + lane].to(Int32)
                if g_exp >= Int32(0) and g_exp < route_num_experts:
                    c_exp = global_to_combined[g_exp].to(Int32)
                    if c_exp >= Int32(0) and c_exp < total_experts:
                        my_exp = c_exp
            expert = cute.arch.shuffle_sync(my_exp, quad)
            ok = (expert >= Int32(0)).to(Int32)
            safe = cutlass.select_(ok != Int32(0), expert, Int32(0))
            blk_col = Int64(kb) * Int64(128) + col
            xh = []
            for i in cutlass.range_constexpr(4):
                x0, x1, x2, x3 = ld_global_nc_v4_u32(
                    x_base + (Int64(tok) * h_i64 + blk_col) * Int64(2) + Int64(16 * i)
                )
                xh.append(h2_mul(cvt_bf16x2_to_f16x2(x0), Uint32(A8_H2_PRESCALE)))
                xh.append(h2_mul(cvt_bf16x2_to_f16x2(x1), Uint32(A8_H2_PRESCALE)))
                xh.append(h2_mul(cvt_bf16x2_to_f16x2(x2), Uint32(A8_H2_PRESCALE)))
                xh.append(h2_mul(cvt_bf16x2_to_f16x2(x3), Uint32(A8_H2_PRESCALE)))
            route_id = Int64(tok) * Int64(self.top_k) + Int64(quad)
            row_rot = rot_base + route_id * (Int64(2) * h_i64)
            row_meta = meta_base + route_id * meta_row_b + Int64(kb) * Int64(8 * self.a8_groups)
            for proj in cutlass.range_constexpr(2):
                w = []
                for i in cutlass.range_constexpr(4):
                    s0, s1, s2, s3 = ld_global_nc_v4_u32(
                        suh_bases[proj] + (Int64(safe) * h_i64 + blk_col) * Int64(2) + Int64(16 * i)
                    )
                    w.append(h2_mul(xh[4 * i], s0))
                    w.append(h2_mul(xh[4 * i + 1], s1))
                    w.append(h2_mul(xh[4 * i + 2], s2))
                    w.append(h2_mul(xh[4 * i + 3], s3))
                self._a8_h2_rotate(w, 16, lane, 2)
                if cutlass.const_expr(self.direct):
                    q0, asc0, bias0 = self._a8_h2_quantize(w[:8], 8, lane, 0, True)
                    q1, asc1, bias1 = self._a8_h2_quantize(w[8:], 8, lane, 0, True)
                    q = [*q0, *q1]
                else:
                    q, a_sc, bias = self._a8_h2_quantize(w, 16, lane, 2, True)
                if ok != Int32(0):
                    out = row_rot + Int64(proj) * h_i64 + blk_col
                    for ch in cutlass.range_constexpr(2):
                        st_global_v4_u32(
                            out + Int64(16 * ch), q[4 * ch], q[4 * ch + 1], q[4 * ch + 2], q[4 * ch + 3]
                        )
                    if cutlass.const_expr(self.direct):
                        dst = row_meta + Int64(proj) * meta_half_b + Int64(part) * Int64(16)
                        st_global_v4_u32(dst, _f32_as_u32(asc0), _f32_as_u32(bias0),
                                        _f32_as_u32(asc1), _f32_as_u32(bias1))
                    elif part == Int32(0):
                        st_global_v2_u32(
                            row_meta + Int64(proj) * meta_half_b, _f32_as_u32(a_sc), _f32_as_u32(bias)
                        )
            unit += stride

    # ------------------------------------------------------------------
    # Entry kernels for FC1 (fused act->A8) and FC2 (compact INT8 out)
    # ------------------------------------------------------------------

    @cute.kernel
    def ws_fc1_act_a8_kernel(
        self,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        self._ws_gemm_a8(
            True,
            a_src,
            a_meta_src,
            t0_w,
            t1_w,
            t0_global,
            t1_global,
            c_out,
            intermediate_rotations,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            gate_suh,
            up_suh,
            tier0_num_experts,
            tier1_num_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            active_m,
            workspace,
        )

    @cute.kernel
    def ws_fc2_a8_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
        direct_weights=None, direct_svh=None,
    ):
        self._ws_gemm_a8(
            False,
            a_src,
            a_src,
            t0_w,
            t1_w,
            t0_global,
            t1_global,
            c_out,
            a_src,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            a_src,
            a_src,
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            workspace,
            direct_weights, direct_svh,
        )

    @cute.jit
    def _ws_gemm_a8(
        self,
        is_fc1: cutlass.Constexpr,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
        direct_weights=None, direct_svh=None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.ws_a_stages):
                _mbar_init(base + Int32(self.ws_bar_a_full + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(
                    base + Int32(self.ws_bar_a_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            for s in cutlass.range_constexpr(self.ws_bc_stages):
                _mbar_init(base + Int32(self.ws_bar_bc_full + 8 * s), Int32(1))
                _mbar_init(
                    base + Int32(self.ws_bar_bc_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            for s in cutlass.range_constexpr(_TILE_STAGES):
                _mbar_init(base + Int32(self.ws_bar_t_full + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(
                    base + Int32(self.ws_bar_t_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            _fence_mbar_init()
        cute.arch.sync_threads()

        k_size = self.hidden_size if is_fc1 else self.intermediate_size
        n_total = self.driver.fc1_cols if is_fc1 else self.hidden_size

        if tid >= Int32(self.ws_consumer_slots):
            if cutlass.const_expr(self.ws_setmaxnreg):
                cute.arch.warpgroup_reg_dealloc(_PRODUCER_REGS)
            self._ws_producer_a8(
                is_fc1,
                k_size,
                n_total,
                base,
                tid - Int32(self.ws_consumer_slots),
                Int32(bidx),
                Int32(gdim),
                active_m,
                a_src,
                a_meta_src,
                t0_w,
                t1_w,
                t0_global,
                t1_global,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                gate_suh,
                up_suh,
                tier0_num_experts,
                tier1_num_experts,
                tier0_lo_experts,
                tier1_lo_experts,
                tier0_hi_experts,
                tier1_hi_experts,
                workspace,
            )
        else:
            if cutlass.const_expr(self.ws_setmaxnreg):
                cute.arch.warpgroup_reg_alloc(_CONSUMER_REGS)
            self._ws_consumer_a8(
                is_fc1, k_size, n_total, base, tid, c_out, intermediate_rotations, direct_weights, direct_svh
            )

    # ------------------------------------------------------------------
    # Tile scheduling (paired gate+up for FC1; bidirectional dynamic or static)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_tile_meta(
        self,
        is_fc1: cutlass.Constexpr,
        t: Int32,
        n_tiles: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
    ):
        rb = t // n_tiles
        nt = t - rb * n_tiles
        combined = block_expert_ids[rb].to(Int32)
        total = tier0_num_experts + tier1_num_experts
        tier = Int32(-1)
        local = Int32(0)
        row = Int32(2)
        bound0 = tier0_lo_experts
        bound1 = tier1_lo_experts
        if cutlass.const_expr(is_fc1):
            row = Int32(0)
            if nt >= n_tiles // Int32(2):
                row = Int32(1)
                bound0 = tier0_hi_experts
                bound1 = tier1_hi_experts
        if combined >= Int32(0) and combined < total:
            descriptor = descriptor_map[Int64(row) * Int64(total) + Int64(combined)].to(Int32)
            if cutlass.const_expr(self.direct and not is_fc1):
                if descriptor_map[combined] < Int32(0) or descriptor_map[total + combined] < Int32(0):
                    descriptor = Int32(-1)
            if descriptor >= Int32(0):
                d_tier = descriptor >> Int32(self.descriptor_bits)
                d_local = descriptor & Int32((1 << self.descriptor_bits) - 1)
                if d_tier == Int32(0) and d_local < bound0:
                    tier = Int32(0)
                    local = d_local
                if d_tier == Int32(1) and d_local < bound1:
                    tier = Int32(1)
                    local = d_local
        return rb, nt, combined, tier, local

    @cute.jit
    def _ws_next_claim(
        self,
        is_fc1: cutlass.Constexpr,
        j: Int32,
        nclaimed: Int32,
        cta: Int32,
        grid: Int32,
        total_tiles: Int32,
        claim_base: Int32,
        counter_addr: Int64,
        ptid: Int32,
        n_tiles: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
    ):
        """Claim next valid tile; FC1 always pairs gate immediately followed by up on same CTA."""
        found = Int32(0)
        t = total_tiles
        rb = Int32(0)
        nt = Int32(0)
        combined = Int32(0)
        tier = Int32(-1)
        local = Int32(0)
        meta = (
            n_tiles,
            block_expert_ids,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_lo_experts,
            tier1_lo_experts,
            tier0_hi_experts,
            tier1_hi_experts,
        )
        half_tiles = n_tiles // Int32(2)
        if cutlass.const_expr(self.ws_dynamic):
            slot = claim_base + (j % Int32(_CLAIM_SLOTS)) * Int32(4)
            if j >= nclaimed:
                if ptid == Int32(0):
                    c = total_tiles
                    if cutlass.const_expr(is_fc1):
                        pending_up = ld_shared_i32_relaxed(claim_base + Int32(4 * _CLAIM_SLOTS))
                        if pending_up >= Int32(0):
                            c = pending_up
                            st_shared_i32(claim_base + Int32(4 * _CLAIM_SLOTS), Int32(-1))
                            found = Int32(1)
                    if found == Int32(0):
                        route_blocks_lim = total_tiles // n_tiles
                        pairs_per_rb = half_tiles if cutlass.const_expr(is_fc1) else n_tiles
                        total_pairs = route_blocks_lim * pairs_per_rb
                        raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                        while found == Int32(0):
                            if raw_k >= total_pairs:
                                c = total_tiles
                                found = Int32(1)
                            else:
                                raw_rb = raw_k // pairs_per_rb
                                c_nt_base = raw_k - raw_rb * pairs_per_rb
                                half_rb = raw_rb >> Int32(1)
                                c_rb_map = cutlass.select_(
                                    (raw_rb & Int32(1)) == Int32(0),
                                    half_rb,
                                    route_blocks_lim - Int32(1) - half_rb,
                                )
                                c_tile = c_rb_map * n_tiles + c_nt_base
                                _crb, _cnt, _ccomb, c_tier, _cloc = self._ws_tile_meta(
                                    is_fc1, c_tile, *meta
                                )
                                tile_ok = (c_tier >= Int32(0)).to(Int32)
                                if cutlass.const_expr(is_fc1):
                                    if tile_ok != Int32(0):
                                        _urb, _unt, _ucomb, u_tier, _uloc = self._ws_tile_meta(
                                            is_fc1, c_tile + half_tiles, *meta
                                        )
                                        tile_ok = (u_tier >= Int32(0)).to(Int32)
                                if tile_ok != Int32(0):
                                    if cutlass.const_expr(is_fc1):
                                        st_shared_i32(
                                            claim_base + Int32(4 * _CLAIM_SLOTS),
                                            c_tile + half_tiles,
                                        )
                                    c = c_tile
                                    found = Int32(1)
                                else:
                                    raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                    st_shared_i32(slot, c)
                _producer_bar_sync()
                nclaimed = j + Int32(1)
            t = ld_shared_i32_relaxed(slot)
            j += Int32(1)
            if t < total_tiles:
                rb, nt, combined, tier, local = self._ws_tile_meta(is_fc1, t, *meta)
        else:
            if cutlass.const_expr(is_fc1):
                # Deterministic static pairing: claim 2*k -> gate, 2*k+1 -> matching up.
                route_blocks_lim = total_tiles // n_tiles
                total_pairs = route_blocks_lim * half_tiles
                while found == Int32(0):
                    pair_step = j >> Int32(1)
                    is_up = j & Int32(1)
                    j += Int32(1)
                    p = cta + pair_step * grid
                    if p >= total_pairs:
                        t = total_tiles
                        found = Int32(1)
                    else:
                        p_rb = p // half_tiles
                        p_nt = p - p_rb * half_tiles
                        g_tile = p_rb * n_tiles + p_nt
                        u_tile = g_tile + half_tiles
                        if is_up == Int32(0):
                            rb, nt, combined, tier, local = self._ws_tile_meta(is_fc1, g_tile, *meta)
                            if tier >= Int32(0):
                                _urb, _unt, _ucomb, u_tier, _uloc = self._ws_tile_meta(
                                    is_fc1, u_tile, *meta
                                )
                                if u_tier >= Int32(0):
                                    t = g_tile
                                    found = Int32(1)
                                else:
                                    j += Int32(1)
                            else:
                                j += Int32(1)
                        else:
                            rb, nt, combined, tier, local = self._ws_tile_meta(is_fc1, u_tile, *meta)
                            t = u_tile
                            found = Int32(1)
            else:
                while found == Int32(0):
                    t = cta + j * grid
                    j += Int32(1)
                    if t >= total_tiles:
                        t = total_tiles
                        found = Int32(1)
                    else:
                        rb, nt, combined, tier, local = self._ws_tile_meta(is_fc1, t, *meta)
                        if tier >= Int32(0):
                            found = Int32(1)
        return j, nclaimed, t, rb, nt, combined, tier, local

    @cute.jit
    def _ws_valid_rows(self, packed_route_indices: cute.Tensor, rb: Int32, live: Int32, lane: Int32):
        count = Int32(0)
        for i in cutlass.range_constexpr((self.ws_m + 31) // 32):
            r = lane + Int32(32 * i)
            if r < Int32(self.ws_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(r)].to(Int32)
                if idx < live:
                    count += Int32(1)
        return cute.arch.warp_redux_sync(count, "add")

    @cute.jit
    def _ws_weight_row(
        self,
        is_fc1: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        nt: Int32,
        n_tiles: Int32,
        local: Int32,
        tier: Int32,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
    ):
        bits = Int32(self.ws_bits[0])
        wbase = get_ptr_as_int64(t0_w, Int64(0))
        gate_count = tier0_lo_experts
        if tier == Int32(1):
            bits = Int32(self.ws_bits[1])
            wbase = get_ptr_as_int64(t1_w, Int64(0))
            gate_count = tier1_lo_experts
        tile_u32 = Int64(8) * bits.to(Int64)
        row_bytes = Int32(self.ws_n16 * 32) * bits
        if cutlass.const_expr(is_fc1):
            half_n16 = Int64(n_total // 32)
            proj = Int64(0)
            if nt >= n_tiles // Int32(2):
                proj = Int64(1)
            local_n16 = Int64(nt) * Int64(self.ws_n16) - proj * half_n16
            proj_expert_u32 = Int64(k_size // 16) * half_n16 * tile_u32
            plane_u32 = gate_count.to(Int64) * proj_expert_u32
            first_u32 = proj * plane_u32 + Int64(local) * proj_expert_u32 + local_n16 * tile_u32
            stride_u32 = half_n16 * tile_u32
        else:
            n16_total = Int64(n_total // 16)
            first_u32 = (
                Int64(local) * Int64(k_size // 16) * n16_total * tile_u32
                + Int64(nt) * Int64(self.ws_n16) * tile_u32
            )
            stride_u32 = n16_total * tile_u32
        return wbase + first_u32 * Int64(4), stride_u32 * Int64(4), row_bytes

    @cute.jit
    def _ws_last_block(self, block_expert_ids: cute.Tensor, rb: Int32, route_blocks: Int32):
        """Directional last-reader check: keeps multi-block experts in L2 only until the final block."""
        last = Int32(1)
        if cutlass.const_expr(self.ws_bidir_claim):
            half = (route_blocks + Int32(1)) >> Int32(1)
            if rb < half:
                if rb + Int32(1) < half:
                    if block_expert_ids[rb + Int32(1)].to(Int32) == block_expert_ids[rb].to(Int32):
                        last = Int32(0)
            else:
                if rb - Int32(1) >= half:
                    if block_expert_ids[rb - Int32(1)].to(Int32) == block_expert_ids[rb].to(Int32):
                        last = Int32(0)
        else:
            if rb + Int32(1) < route_blocks:
                if block_expert_ids[rb + Int32(1)].to(Int32) == block_expert_ids[rb].to(Int32):
                    last = Int32(0)
        return last

    @cute.jit
    def _ws_issue_bc(
        self,
        base: Int32,
        slot: Int32,
        unit: Int32,
        wrow0: Int64,
        wstride: Int64,
        row_bytes: Int32,
        last_reader: Int32,
    ):
        bar = base + Int32(self.ws_bar_bc_full) + slot * Int32(_BARRIER_BYTES)
        dst = base + Int32(self.ws_bc_off) + slot * Int32(self.ws_bc_slot)
        _mbar_arrive_expect_tx(bar, row_bytes * Int32(4))
        if last_reader != Int32(0):
            policy = create_l2_evict_first_policy()
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar_l2hint(
                    dst + Int32(q) * row_bytes,
                    wrow0 + Int64(k16) * wstride,
                    row_bytes,
                    bar,
                    policy,
                )
        else:
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar(
                    dst + Int32(q) * row_bytes,
                    wrow0 + Int64(k16) * wstride,
                    row_bytes,
                    bar,
                )

    @cute.jit
    def _ws_fitq_row_scales(
        self,
        is_fc1: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        table: cute.Tensor,
        local: Int32,
        nt: Int32,
    ) -> Int64:
        n0 = Int64(nt) * Int64(self.ws_n)
        index = Int64(local) * Int64(n_total) + n0
        if cutlass.const_expr(is_fc1):
            half = Int64(n_total // 2)
            proj = (n0 >= half).to(Int64)
            plane = Int64(cute.size(table)) // Int64(2)
            index = proj * plane + Int64(local) * half + (n0 - proj * half)
        return get_ptr_as_int64(table, Int64(0)) + index * Int64(2)

    @cute.jit
    def _ws_publish_tile(
        self,
        base: Int32,
        ti: Int32,
        valid: Int32,
        rb: Int32,
        nt: Int32,
        tier: Int32,
        scale: Float32,
        packed_route_indices: cute.Tensor,
        live: Int32,
        ptid: Int32,
        combined: Int32,
        row_scales: Int64,
        is_end: cutlass.Constexpr = False,
    ):
        slot = ti % Int32(_TILE_STAGES)
        _mbar_wait(
            base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES),
            ((ti // Int32(_TILE_STAGES)) & Int32(1)) ^ Int32(1),
        )
        hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_tile_slot)
        if ptid == Int32(0):
            st_shared_i32(hdr, valid)
            st_shared_i32(hdr + Int32(4), rb)
            st_shared_i32(hdr + Int32(8), nt)
            st_shared_i32(hdr + Int32(12), tier)
            st_shared_f32(hdr + Int32(16), scale)
            st_shared_i32(hdr + Int32(20), (row_scales & Int64(0xFFFFFFFF)).to(Int32))
            st_shared_i32(hdr + Int32(24), (row_scales >> Int64(32)).to(Int32))
            st_shared_i32(hdr + Int32(28), combined)
        if cutlass.const_expr(not is_end):
            if ptid < Int32(self.ws_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(ptid)].to(Int32)
                if idx >= live:
                    idx = Int32(-1)
                st_shared_i32(hdr + Int32(4 * _TILE_HEADER_WORDS) + ptid * Int32(4), idx)
        _mbar_arrive(base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES))

    # ------------------------------------------------------------------
    # Producer: Mode A (pre-quantized INT8 cp.async: SM120 FC1 / broadcast_suh / ALL FC2)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_load_rows_int8(
        self,
        is_fc1: cutlass.Constexpr,
        rows: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb: Int32,
        ptid: Int32,
        live: Int32,
    ):
        """Row indices for compact INT8 gather: 128 threads cover 16 rows x 8 chunks + ptid scale."""
        use_token_id = is_fc1 and self.broadcast_suh
        for i in cutlass.range_constexpr(self.ws_m // 16 + 1):
            r = (ptid >> Int32(3)) + Int32(16 * i)
            if cutlass.const_expr(i == self.ws_m // 16):
                r = ptid
            row_id = Int32(-1)
            if r < Int32(self.ws_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(r)].to(Int32)
                if idx < live:
                    row_id = (idx // Int32(self.top_k)) if cutlass.const_expr(use_token_id) else idx
            rows[i] = row_id

    @cute.jit
    def _ws_issue_a_int8(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        rows: cute.Tensor,
        base: Int32,
        slot: Int32,
        kblock: Int32,
        nt: Int32,
        n_tiles: Int32,
        ptid: Int32,
        bar: Int32,
    ):
        """cp.async compact INT8 rows (stride 128 B) + interleaved (a_sc, t6_bias) float2."""
        c = ptid & Int32(7)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        src_base = get_ptr_as_int64(a_src, Int64(0))
        row_stride_b = Int64(2 * k_size)
        proj_off = Int64(0)
        if cutlass.const_expr(is_fc1):
            if nt >= n_tiles // Int32(2):
                proj_off = Int64(k_size)
        kb_off = proj_off + Int64(kblock) * Int64(128) + Int64(c) * Int64(16)
        for i in cutlass.range_constexpr(self.ws_m // 16):
            r = (ptid >> Int32(3)) + Int32(16 * i)
            row_id = rows[i]
            ok = (row_id >= Int32(0)).to(Int32)
            safe_r = cutlass.select_(ok != Int32(0), row_id, Int32(0))
            _cp_async16_zfill(
                a_slot + r * Int32(128) + ((c ^ r) & Int32(7)) * Int32(16),
                src_base + Int64(safe_r) * row_stride_b + kb_off,
                ok * Int32(16),
            )
        if ptid < Int32(self.ws_m):
            row_id = rows[self.ws_m // 16]
            ok = (row_id >= Int32(0)).to(Int32)
            safe_r = cutlass.select_(ok != Int32(0), row_id, Int32(0))
            if cutlass.const_expr(is_fc1):
                meta_base = get_ptr_as_int64(a_meta_src, Int64(0))
                meta_row_b = Int64(self.a8_groups * k_size // 8)
                meta_proj_off = Int64(0)
                if nt >= n_tiles // Int32(2):
                    meta_proj_off = Int64(self.a8_groups * k_size // 16)
                meta_src_addr = (
                    meta_base + Int64(safe_r) * meta_row_b + meta_proj_off + Int64(kblock) * Int64(8 * self.a8_groups)
                )
            else:
                meta_src_addr = (
                    src_base
                    + Int64(safe_r) * row_stride_b
                    + Int64(k_size)
                    + Int64(kblock) * Int64(8 * self.a8_groups)
                )
            meta_dst = a_slot + Int32(self.ws_a_payload_bytes) + ptid * Int32(8 * self.a8_groups)
            if cutlass.const_expr(self.direct):
                for pair in cutlass.range_constexpr(4):
                    _cp_async16_zfill(meta_dst + Int32(pair * 16), meta_src_addr + Int64(pair * 16), ok * Int32(16))
            else:
                _cp_async8_zfill(meta_dst, meta_src_addr, ok * Int32(8))
        if cutlass.const_expr(self.direct):
            # Complete each producer's row and scale copies before publishing
            # this ring slot to the matrix and scalar consumer loads.
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            _mbar_arrive(bar)
        else:
            _cp_async_mbar_arrive_noinc(bar)

    # ------------------------------------------------------------------
    # Producer: Mode B (SM121 in-tile 16-row ping-pong BF16 -> H128 -> INT8)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_load_token_rows_bf16(
        self,
        rows: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb: Int32,
        ptid: Int32,
        live: Int32,
    ):
        """Token ids for this half-warp's 2 rows per 16-row chunk (4 chunks -> 8 ids for M=64)."""
        warp = ptid >> Int32(5)
        half = (ptid >> Int32(4)) & Int32(1)
        r_in_chunk0 = warp * Int32(4) + half * Int32(2)
        for ch in cutlass.range_constexpr(self.ws_m // 16):
            for sub in cutlass.range_constexpr(2):
                r = Int32(16 * ch) + r_in_chunk0 + Int32(sub)
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(r)].to(Int32)
                tok = Int32(-1)
                if idx < live:
                    tok = idx // Int32(self.top_k)
                rows[2 * ch + sub] = tok

    @cute.jit
    def _ws_issue_raw_chunk_dyn(
        self,
        a_src_base: Int64,
        rows: cute.Tensor,
        raw_buf_addr: Int32,
        kblock: Int32,
        ch_dyn: Int32,
        r_in_chunk0: Int32,
        l16: Int32,
    ):
        """Issue 2 zero-filling 16B cp.async copies for this half-warp's 2 rows in runtime chunk ``ch_dyn``."""
        h_i64 = Int64(self.hidden_size)
        col_b = (Int64(kblock) * Int64(128) + Int64(l16) * Int64(8)) * Int64(2)
        pos_hi = l16 & Int32(8)
        pos_lo = l16 & Int32(7)
        tok0 = rows[0]
        tok1 = rows[1]
        for ci in cutlass.range_constexpr(1, self.ws_m // 16):
            tok0 = cutlass.select_(ch_dyn == Int32(ci), rows[2 * ci], tok0)
            tok1 = cutlass.select_(ch_dyn == Int32(ci), rows[2 * ci + 1], tok1)
        if cutlass.const_expr(self.direct and self.a8_rot_f16):
            # Neon R2's two coalesced 128-byte halves per eight producer lanes,
            # retaining this schedule's existing H128 shared-memory permutation.
            tok = cutlass.select_(l16 < Int32(8), tok0, tok1)
            r_loc = r_in_chunk0 + (l16 >> Int32(3))
            nbytes = (tok >= Int32(0)).to(Int32) * Int32(16)
            safe = cutlass.max(tok, Int32(0))
            dst = raw_buf_addr + r_loc * Int32(256) + (pos_lo ^ (r_loc & Int32(7))) * Int32(16)
            src = a_src_base + (Int64(safe) * h_i64 + Int64(kblock) * Int64(128) + Int64(pos_lo) * Int64(8)) * Int64(2)
            _cp_async16_zfill(dst, src, nbytes)
            _cp_async16_zfill(dst + Int32(128), src + Int64(128), nbytes)
        else:
            toks = (tok0, tok1)
            for sub in cutlass.range_constexpr(2):
                tok = toks[sub]
                ok = (tok >= Int32(0)).to(Int32)
                safe_tok = cutlass.select_(ok != Int32(0), tok, Int32(0))
                r_loc = r_in_chunk0 + Int32(sub)
                dst = raw_buf_addr + r_loc * Int32(256) + (pos_hi | (pos_lo ^ (r_loc & Int32(7)))) * Int32(16)
                _cp_async16_zfill(dst, a_src_base + Int64(safe_tok) * h_i64 * Int64(2) + col_b, ok * Int32(16))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _ws_rotate_quant_chunk16(
        self,
        raw_buf_addr: Int32,
        a_slot: Int32,
        ch: cutlass.Constexpr,
        r_in_chunk0: Int32,
        l16: Int32,
        suh_f,
        sgs,
        emit_t6_bias: cutlass.Constexpr,
    ):
        """Rotate + quantize this half-warp's 2 rows from ``raw_buf_addr`` into compact ``a_slot``.

        100% branchless arithmetic (no IEEE div CALL, tier-specialized t6 bias -> skip dp4a on t4).
        """
        pos_hi = l16 & Int32(8)
        pos_lo = l16 & Int32(7)
        odd = l16 & Int32(1)
        chunk = l16 >> Int32(1)
        for sub in cutlass.range_constexpr(2):
            r_loc = r_in_chunk0 + Int32(sub)
            row = Int32(16 * ch) + r_loc
            src = raw_buf_addr + r_loc * Int32(256) + (pos_hi | (pos_lo ^ (r_loc & Int32(7)))) * Int32(16)
            w0, w1, w2, w3 = ld_shared_v4_u32(src)
            f0, f1 = _bf16x2_to_f32x2(w0)
            f2, f3 = _bf16x2_to_f32x2(w1)
            f4, f5 = _bf16x2_to_f32x2(w2)
            f6, f7 = _bf16x2_to_f32x2(w3)
            v = [
                f0 * suh_f[0],
                f1 * suh_f[1],
                f2 * suh_f[2],
                f3 * suh_f[3],
                f4 * suh_f[4],
                f5 * suh_f[5],
                f6 * suh_f[6],
                f7 * suh_f[7],
            ]
            # 3 in-register H8 stages
            for bi in cutlass.range_constexpr(3):
                b = 1 << bi
                for e in cutlass.range_constexpr(8):
                    if cutlass.const_expr((e & b) == 0):
                        lo = v[e]
                        hi = v[e | b]
                        v[e] = lo + hi
                        v[e | b] = lo - hi
            # 4 half-warp H16 stages
            for si in cutlass.range_constexpr(4):
                st = 1 << si
                sg = sgs[si]
                for e in cutlass.range_constexpr(8):
                    p = cute.arch.shuffle_sync_bfly(v[e], offset=st)
                    v[e] = p + sg * v[e]
            # Quantize directly (1/sqrt(128) cancels out of v/amax, folded into a_sc once!)
            amax = Float32(0.0)
            for e in cutlass.range_constexpr(8):
                amax = _fmax_abs_f32(amax, v[e])
            for si in cutlass.range_constexpr(4):
                amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
            inv = _rcp_approx_127(amax)
            lo_q = f32x4_to_s8x4(v[0], v[1], v[2], v[3], inv)
            hi_q = f32x4_to_s8x4(v[4], v[5], v[6], v[7], inv)
            send = cutlass.select_(odd != Int32(0), lo_q, hi_q)
            recv = cute.arch.shuffle_sync_bfly(send, offset=1)
            pa = cutlass.select_(odd != Int32(0), recv, lo_q)
            pb = cutlass.select_(odd != Int32(0), hi_q, recv)
            out0 = prmt_b32(pa, pb, 0x5410)
            out1 = prmt_b32(pa, pb, 0x7632)
            pos = (chunk ^ row) & Int32(7)
            st_shared_v2_u32_a8(a_slot + row * Int32(128) + pos * Int32(16) + odd * Int32(8), out0, out1)
            if cutlass.const_expr(emit_t6_bias):
                s_sum = dp4a_s8_ones(lo_q, dp4a_s8_ones(hi_q, Int32(0)))
                for si in cutlass.range_constexpr(4):
                    s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
                if l16 == Int32(0):
                    a_sc = amax * Float32(_RS_H128_DIV_127)
                    meta_addr = a_slot + Int32(self.ws_a_payload_bytes) + row * Int32(8)
                    st_shared_v2_u32_a8(meta_addr, _f32_as_u32(a_sc), _f32_as_u32(-Float32(s_sum) * a_sc))
            else:
                if l16 == Int32(0):
                    a_sc = amax * Float32(_RS_H128_DIV_127)
                    st_shared_f32(a_slot + Int32(self.ws_a_payload_bytes) + row * Int32(8), a_sc)

    @cute.jit
    def _a8_h2_quantize(self, w, nw: cutlass.Constexpr, lane: Int32, lane_bits: cutlass.Constexpr,
                        emit_t6_bias: cutlass.Constexpr):
        """Quantize the ``nw`` packed-FP16 words one lane holds of a rotated 128-wide row block
        (the block spans ``2 ** lane_bits`` lanes; values carry the 2^-3 prescale) to int8 with
        the block's absmax scale: K16 chunk c of the lane as four int8x4 words in IMMA K order,
        the block's real scale and its -sum(q) * scale bias (block-uniform)."""
        m = b32_and(w[0], Uint32(A8_H2_ABS_MASK))
        for i in cutlass.range_constexpr(1, nw):
            m = h2_max(m, b32_and(w[i], Uint32(A8_H2_ABS_MASK)))
        m0, m1 = f16x2_to_f32x2(m)
        amax = fmax_f32(m0, m1)
        for bi in cutlass.range_constexpr(lane_bits):
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << bi))
        # A tiny block (127 / amax past the FP16 range) is first lifted by an exact 2^12, so it
        # keeps all 127 levels instead of a clamped scale.
        tiny = amax < Float32(A8_TINY_AMAX)
        lift = cutlass.select_(tiny, Uint32(A8_H2_LIFT), Uint32(A8_H2_ONE))
        amax = amax * cutlass.select_(tiny, Float32(4096.0), Float32(1.0))
        unscale = cutlass.select_(
            tiny, Float32(A8_ROT_UNSCALE / (4096.0 * 127.0)), Float32(A8_ROT_UNSCALE / 127.0)
        )
        inv = fmin_f32(_rcp_approx_127(amax), Float32(A8_INV_MAX))
        inv2 = pack_f32x2_to_f16x2(inv, inv)
        inv_r, _inv_hi = f16x2_to_f32x2(inv2)
        # q = round(v * inv_r)  =>  real = q * (unscale / inv_r); 127 / inv_r without a division.
        a_sc = unscale * _rcp_approx_127(inv_r)
        q = []
        for ch in cutlass.range_constexpr(nw // 8):
            for t in cutlass.range_constexpr(4):
                q.append(h2_pair_scale_to_s8x4(
                    h2_mul(w[8 * ch + t], lift), h2_mul(w[8 * ch + t + 4], lift), inv2
                ))
        bias = Float32(0.0)
        if cutlass.const_expr(emit_t6_bias):
            s_sum = Int32(0)
            for i in cutlass.range_constexpr(nw // 2):
                s_sum = dp4a_s8_ones(q[i], s_sum)
            for bi in cutlass.range_constexpr(lane_bits):
                s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << bi)
            bias = -Float32(s_sum) * a_sc
        return q, a_sc, bias

    @cute.jit
    def _a8_h2_rotate(self, w, nw: cutlass.Constexpr, lane: Int32, lane_bits: cutlass.Constexpr):
        """Unnormalized H128 of one 128-wide row block in packed FP16, in place: the block spans
        ``2 ** lane_bits`` lanes of ``nw`` f16x2 words each (lane p holds elements
        2 nw p .. 2 nw (p + 1) - 1). Cross-lane stages are one shuffle + one fma per word; the
        rest stays in registers. No FP32 widening."""
        for bi in cutlass.range_constexpr(lane_bits):
            sgn = cutlass.select_(
                ((lane >> Int32(bi)) & Int32(1)) != Int32(0),
                Uint32(A8_H2_NEG_ONE), Uint32(A8_H2_ONE),
            )
            for i in cutlass.range_constexpr(nw):
                w[i] = h2_fma(w[i], sgn, cute.arch.shuffle_sync_bfly(w[i], offset=1 << bi))
        for i in cutlass.range_constexpr(nw):
            w[i] = h2_butterfly(w[i])
        for bi in cutlass.range_constexpr(nw.bit_length() - 1):
            b = 1 << bi
            for i in cutlass.range_constexpr(nw):
                if cutlass.const_expr(i & b == 0):
                    lo = w[i]
                    hi = w[i | b]
                    w[i] = h2_add(lo, hi)
                    w[i | b] = h2_sub(lo, hi)

    @cute.jit
    def _ws_rotate_quant_chunk16_h2(
        self,
        raw_buf_addr: Int32,
        a_slot: Int32,
        ch: cutlass.Constexpr,
        ptid: Int32,
        sws,
        emit_t6_bias: cutlass.Constexpr,
    ):
        """Packed-FP16 rotate + quantize of one staged 16-row chunk: eight lanes per row, one K16
        chunk (16 elements, 8 f16x2 words) per lane, so the four producer warps take all 16 rows
        in one pass with three cross-lane stages."""
        lane = ptid & Int32(31)
        t8 = lane & Int32(7)
        r_loc = (ptid >> Int32(5)) * Int32(4) + (lane >> Int32(3))
        row = Int32(16 * ch) + r_loc
        w = []
        for i in cutlass.range_constexpr(2):
            c = t8 * Int32(2) + Int32(i)
            pos = (c & Int32(8)) | ((c & Int32(7)) ^ (r_loc & Int32(7)))
            x0, x1, x2, x3 = ld_shared_v4_u32(raw_buf_addr + r_loc * Int32(256) + pos * Int32(16))
            w.append(h2_mul(cvt_bf16x2_to_f16x2(x0), sws[4 * i]))
            w.append(h2_mul(cvt_bf16x2_to_f16x2(x1), sws[4 * i + 1]))
            w.append(h2_mul(cvt_bf16x2_to_f16x2(x2), sws[4 * i + 2]))
            w.append(h2_mul(cvt_bf16x2_to_f16x2(x3), sws[4 * i + 3]))
        self._a8_h2_rotate(w, 8, lane, 3)
        q, a_sc, bias = self._a8_h2_quantize(w, 8, lane, 0 if self.direct else 3, emit_t6_bias)
        st_shared_v4_u32(
            a_slot + row * Int32(128) + ((t8 ^ row) & Int32(7)) * Int32(16), q[0], q[1], q[2], q[3]
        )
        if cutlass.const_expr(self.direct) or t8 == Int32(0):
            meta_addr = a_slot + Int32(self.ws_a_payload_bytes) + row * Int32(8 * self.a8_groups)
            if cutlass.const_expr(self.direct):
                meta_addr += t8 * Int32(8)
            if cutlass.const_expr(emit_t6_bias):
                st_shared_v2_u32_a8(meta_addr, _f32_as_u32(a_sc), _f32_as_u32(bias))
            else:
                st_shared_f32(meta_addr, a_sc)

    @cute.jit
    def _ws_fill_a_intile(
        self,
        a_src_base: Int64,
        rows: cute.Tensor,
        base: Int32,
        a_slot_idx: Int32,
        valid: Int32,
        n_active: Int32,
        total_u: Int32,
        u_cons: Int32,
        u_issued: Int32,
        ikb: Int32,
        ich: Int32,
        suh_w,
        ptid: Int32,
        sgs,
        emit_t6_bias: cutlass.Constexpr,
    ):
        """3-stage 16-row async BF16 ring (2 cp.async groups in flight) -> H128 -> INT8."""
        warp = ptid >> Int32(5)
        half = (ptid >> Int32(4)) & Int32(1)
        l16 = ptid & Int32(15)
        r_in_chunk0 = warp * Int32(4) + half * Int32(2)
        raw0 = base + Int32(self.ws_raw_off)
        a_slot = base + Int32(self.ws_a_off) + a_slot_idx * Int32(self.ws_a_slot)
        if cutlass.const_expr(self.a8_rot_f16):
            sws = [h2_mul(suh_w[i], Uint32(A8_H2_PRESCALE)) for i in range(8)]
        else:
            s0, s1 = f16x2_to_f32x2(suh_w[0])
            s2, s3 = f16x2_to_f32x2(suh_w[1])
            s4, s5 = f16x2_to_f32x2(suh_w[2])
            s6, s7 = f16x2_to_f32x2(suh_w[3])
            suh_f = (s0, s1, s2, s3, s4, s5, s6, s7)
        n_chunks = self.ws_m // 16
        for ch in cutlass.range_constexpr(n_chunks):
            if cutlass.const_expr(ch == 0) or Int32(16 * ch) < valid:
                cur_slot = u_cons % Int32(self.ws_raw_stages)
                cur_raw = raw0 + cur_slot * Int32(4096)
                if u_issued < total_u:
                    iss_slot = u_issued % Int32(self.ws_raw_stages)
                    self._ws_issue_raw_chunk_dyn(
                        a_src_base, rows, raw0 + iss_slot * Int32(4096), ikb, ich, r_in_chunk0, l16
                    )
                    u_issued += Int32(1)
                    ich += Int32(1)
                    if ich == n_active:
                        ich = Int32(0)
                        ikb += Int32(1)
                    cute.arch.cp_async_wait_group(self.ws_raw_stages - 1)
                elif cutlass.const_expr(self.ws_raw_stages == 3):
                    if u_issued - u_cons >= Int32(2):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                else:
                    cute.arch.cp_async_wait_group(0)
                if cutlass.const_expr(self.direct):
                    cute.arch.sync_warp()
                if cutlass.const_expr(self.a8_rot_f16):
                    self._ws_rotate_quant_chunk16_h2(cur_raw, a_slot, ch, ptid, sws, emit_t6_bias)
                else:
                    self._ws_rotate_quant_chunk16(
                        cur_raw, a_slot, ch, r_in_chunk0, l16, suh_f, sgs, emit_t6_bias
                    )
                if cutlass.const_expr(self.direct):
                    cute.arch.sync_warp()
                u_cons += Int32(1)
        return u_cons, u_issued, ikb, ich

    @cute.jit
    def _ws_producer_a8(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        base: Int32,
        ptid: Int32,
        cta: Int32,
        grid: Int32,
        active_m: Int32,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
        workspace: cute.Tensor,
    ):
        lane = ptid & Int32(31)
        l16 = lane & Int32(15)
        n_tiles = Int32(n_total // self.ws_n)
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
        total_tiles = route_blocks * n_tiles
        live = active_m * Int32(self.top_k)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks_per_tile = Int32(k_size // 128)
        c_units = Int32(k_size // 64)
        meta = (
            n_tiles,
            block_expert_ids,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_lo_experts,
            tier1_lo_experts,
            tier0_hi_experts,
            tier1_hi_experts,
        )
        claim_base = base + Int32(self.ws_claim_off)
        if cutlass.const_expr(is_fc1 and self.ws_dynamic):
            if ptid == Int32(0):
                st_shared_i32(claim_base + Int32(4 * _CLAIM_SLOTS), Int32(-1))
        counter_addr = get_ptr_as_int64(workspace, Int64(0))
        claim = (cta, grid, total_tiles, claim_base, counter_addr, ptid)
        nclaimed = Int32(0)

        # Weight cursor prologue (nc units ahead).
        jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim(
            is_fc1, Int32(0), nclaimed, *claim, *meta
        )
        cu = Int32(0)
        crow0 = Int64(0)
        cstride = Int64(0)
        crow_bytes = Int32(0)
        clast = Int32(0)
        if ct < total_tiles and ptid == Int32(0):
            crow0, cstride, crow_bytes = self._ws_weight_row(
                is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                tier0_lo_experts, tier1_lo_experts,
            )
            clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)
        bc_issued = Int32(0)
        for i in cutlass.range_constexpr(nc):
            if ct < total_tiles:
                if ptid == Int32(0):
                    self._ws_issue_bc(base, Int32(i), cu, crow0, cstride, crow_bytes, clast)
                bc_issued += Int32(1)
                cu += Int32(1)
                if cu == c_units:
                    cu = Int32(0)
                    jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim(
                        is_fc1, jc, nclaimed, *claim, *meta
                    )
                    if ct < total_tiles and ptid == Int32(0):
                        crow0, cstride, crow_bytes = self._ws_weight_row(
                            is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                            tier0_lo_experts, tier1_lo_experts,
                        )
                        clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)

        use_direct_int8 = (not is_fc1) or self.ws_prerotate_a8

        if cutlass.const_expr(use_direct_int8):
            # Mode A: decoupled A-ring (na stages) + tile-publish cursor.
            rows = cute.make_rmem_tensor((self.ws_m // 16 + 1,), Int32)
            ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            ab = Int32(0)
            prev_arb = Int32(-1)
            if at < total_tiles:
                self._ws_load_rows_int8(is_fc1, rows, packed_route_indices, arb, ptid, live)
                prev_arb = arb
            a_issued = Int32(0)
            for i in cutlass.range_constexpr(na):
                if at < total_tiles:
                    self._ws_issue_a_int8(
                        is_fc1, k_size, a_src, a_meta_src, rows, base, Int32(i), ab,
                        _ant, n_tiles, ptid, base + Int32(self.ws_bar_a_full + i * _BARRIER_BYTES),
                    )
                    a_issued += Int32(1)
                    ab += Int32(1)
                    if ab == blocks_per_tile:
                        ab = Int32(0)
                        ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim(
                            is_fc1, ja, nclaimed, *claim, *meta
                        )
                        if at < total_tiles and arb != prev_arb:
                            self._ws_load_rows_int8(is_fc1, rows, packed_route_indices, arb, ptid, live)
                            prev_arb = arb

            jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            blk = Int32(0)
            ti = Int32(0)
            while dt < total_tiles:
                dvalid = Int32(0)
                if ptid < Int32(32):
                    dvalid = self._ws_valid_rows(packed_route_indices, drb, live, lane)
                scale = cutlass.select_(
                    dtier == Int32(1),
                    Float32(self.tier1.fc1.fitq_output_unit),
                    Float32(self.tier0.fc1.fitq_output_unit),
                )
                row_scales = Int64(0)
                if ptid == Int32(0):
                    row_scales = cutlass.select_(
                        dtier == Int32(1),
                        self._ws_fitq_row_scales(is_fc1, n_total, t1_global, dlocal, dnt),
                        self._ws_fitq_row_scales(is_fc1, n_total, t0_global, dlocal, dnt),
                    )
                self._ws_publish_tile(
                    base, ti, dvalid, drb, dnt, dtier, scale,
                    packed_route_indices, live, ptid, dcomb, row_scales, False,
                )
                ti += Int32(1)
                b = Int32(0)
                while b < blocks_per_tile:
                    if blk >= Int32(1):
                        # Release slot0 early (at ks==2) -> refill bc unit 0 first, then A, then bc unit 1.
                        if ct < total_tiles:
                            fill = bc_issued % Int32(nc)
                            if ptid == Int32(0):
                                _mbar_wait(
                                    base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                    ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                )
                                self._ws_issue_bc(base, fill, cu, crow0, cstride, crow_bytes, clast)
                            bc_issued += Int32(1)
                            cu += Int32(1)
                            if cu == c_units:
                                cu = Int32(0)
                                jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = (
                                    self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                )
                                if ct < total_tiles and ptid == Int32(0):
                                    crow0, cstride, crow_bytes = self._ws_weight_row(
                                        is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier,
                                        t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                    )
                                    clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)
                        if at < total_tiles:
                            fill = a_issued % Int32(na)
                            _mbar_wait(
                                base + Int32(self.ws_bar_a_empty) + fill * Int32(_BARRIER_BYTES),
                                ((a_issued // Int32(na)) & Int32(1)) ^ Int32(1),
                            )
                            self._ws_issue_a_int8(
                                is_fc1, k_size, a_src, a_meta_src, rows, base, fill, ab,
                                _ant, n_tiles, ptid,
                                base + Int32(self.ws_bar_a_full) + fill * Int32(_BARRIER_BYTES),
                            )
                            a_issued += Int32(1)
                            ab += Int32(1)
                            if ab == blocks_per_tile:
                                ab = Int32(0)
                                ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = (
                                    self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                                )
                                if at < total_tiles and arb != prev_arb:
                                    self._ws_load_rows_int8(
                                        is_fc1, rows, packed_route_indices, arb, ptid, live
                                    )
                                    prev_arb = arb
                        if ct < total_tiles:
                            fill = bc_issued % Int32(nc)
                            if ptid == Int32(0):
                                _mbar_wait(
                                    base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                    ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                )
                                self._ws_issue_bc(base, fill, cu, crow0, cstride, crow_bytes, clast)
                            bc_issued += Int32(1)
                            cu += Int32(1)
                            if cu == c_units:
                                cu = Int32(0)
                                jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = (
                                    self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                )
                                if ct < total_tiles and ptid == Int32(0):
                                    crow0, cstride, crow_bytes = self._ws_weight_row(
                                        is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier,
                                        t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                    )
                                    clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)
                    blk += Int32(1)
                    b += Int32(1)
                jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim(
                    is_fc1, jd, nclaimed, *claim, *meta
                )
        else:
            # Mode B: SM121 in-tile 16-row ping-pong BF16 -> H128 -> INT8 (2 cursors: c and d).
            a_src_base = get_ptr_as_int64(a_src, Int64(0))
            rows = cute.make_rmem_tensor((self.ws_m // 8,), Int32)
            n_suh = 8 if self.a8_rot_f16 else 4
            suh_next = cute.make_rmem_tensor((n_suh,), Uint32)
            sgs = (
                _lane_bit_sign_f32(l16, Int32(1)),
                _lane_bit_sign_f32(l16, Int32(2)),
                _lane_bit_sign_f32(l16, Int32(4)),
                _lane_bit_sign_f32(l16, Int32(8)),
            )
            jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            prev_drb = Int32(-1)
            blk = Int32(0)
            ti = Int32(0)
            while dt < total_tiles:
                dvalid = self._ws_valid_rows(packed_route_indices, drb, live, lane)
                if drb != prev_drb:
                    self._ws_load_token_rows_bf16(rows, packed_route_indices, drb, ptid, live)
                    prev_drb = drb
                # Prefetch first 2 chunks immediately into raw[0], raw[1] (2 groups in flight)!
                n_active = (dvalid + Int32(15)) >> Int32(4)
                if n_active < Int32(1):
                    n_active = Int32(1)
                if n_active > Int32(self.ws_m // 16):
                    n_active = Int32(self.ws_m // 16)
                total_u = blocks_per_tile * n_active
                p_warp = ptid >> Int32(5)
                p_half = (ptid >> Int32(4)) & Int32(1)
                p_r0 = p_warp * Int32(4) + p_half * Int32(2)
                raw_base = base + Int32(self.ws_raw_off)
                self._ws_issue_raw_chunk_dyn(
                    a_src_base, rows, raw_base, Int32(0), Int32(0), p_r0, l16
                )
                u_issued = Int32(1)
                ikb = Int32(0)
                ich = Int32(1)
                if ich == n_active:
                    ich = Int32(0)
                    ikb = Int32(1)
                if cutlass.const_expr(self.ws_raw_stages == 3):
                    if u_issued < total_u:
                        self._ws_issue_raw_chunk_dyn(
                            a_src_base, rows, raw_base + Int32(4096), ikb, ich, p_r0, l16
                        )
                        u_issued = Int32(2)
                        ich += Int32(1)
                        if ich == n_active:
                            ich = Int32(0)
                            ikb += Int32(1)
                u_cons = Int32(0)
                scale = cutlass.select_(
                    dtier == Int32(1),
                    Float32(self.tier1.fc1.fitq_output_unit),
                    Float32(self.tier0.fc1.fitq_output_unit),
                )
                row_scales = Int64(0)
                if ptid == Int32(0):
                    row_scales = cutlass.select_(
                        dtier == Int32(1),
                        self._ws_fitq_row_scales(is_fc1, n_total, t1_global, dlocal, dnt),
                        self._ws_fitq_row_scales(is_fc1, n_total, t0_global, dlocal, dnt),
                    )
                self._ws_publish_tile(
                    base, ti, dvalid, drb, dnt, dtier, scale,
                    packed_route_indices, live, ptid, dcomb, row_scales, False,
                )
                ti += Int32(1)
                if cutlass.const_expr(self.a8_rot_f16):
                    suh_off = Int64(dcomb) * Int64(k_size) + Int64((lane & Int32(7)) * Int32(16))
                else:
                    suh_off = Int64(dcomb) * Int64(k_size) + Int64(l16 * Int32(8))
                suh_addr = get_ptr_as_int64(gate_suh, suh_off)
                if dnt >= n_tiles // Int32(2):
                    suh_addr = get_ptr_as_int64(up_suh, suh_off)
                for si in cutlass.range_constexpr(n_suh // 4):
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(suh_addr + Int64(16 * si))
                    suh_next[4 * si] = w0
                    suh_next[4 * si + 1] = w1
                    suh_next[4 * si + 2] = w2
                    suh_next[4 * si + 3] = w3
                b = Int32(0)
                while b < blocks_per_tile:
                    if cutlass.const_expr(self.a8_rot_f16):
                        suh_w = (suh_next[0], suh_next[1], suh_next[2], suh_next[3],
                                 suh_next[4], suh_next[5], suh_next[6], suh_next[7])
                    else:
                        suh_w = (suh_next[0], suh_next[1], suh_next[2], suh_next[3])
                    if b + Int32(1) < blocks_per_tile:
                        for si in cutlass.range_constexpr(n_suh // 4):
                            w0, w1, w2, w3 = ld_global_nc_v4_u32(
                                suh_addr + Int64(b + Int32(1)) * Int64(256) + Int64(16 * si)
                            )
                            suh_next[4 * si] = w0
                            suh_next[4 * si + 1] = w1
                            suh_next[4 * si + 2] = w2
                            suh_next[4 * si + 3] = w3
                    a_slot = blk % Int32(na)
                    _mbar_wait(
                        base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES),
                        ((blk // Int32(na)) & Int32(1)) ^ Int32(1),
                    )
                    if dtier == Int32(0):
                        u_cons, u_issued, ikb, ich = self._ws_fill_a_intile(
                            a_src_base, rows, base, a_slot, dvalid, n_active, total_u,
                            u_cons, u_issued, ikb, ich, suh_w, ptid, sgs,
                            bool(self.ws_bits[0] == 6),
                        )
                    else:
                        u_cons, u_issued, ikb, ich = self._ws_fill_a_intile(
                            a_src_base, rows, base, a_slot, dvalid, n_active, total_u,
                            u_cons, u_issued, ikb, ich, suh_w, ptid, sgs,
                            bool(self.ws_bits[1] == 6),
                        )
                    _mbar_arrive(base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES))
                    if blk >= Int32(1):
                        for _u in cutlass.range_constexpr(2):
                            if ct < total_tiles:
                                fill = bc_issued % Int32(nc)
                                if ptid == Int32(0):
                                    _mbar_wait(
                                        base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                        ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                    )
                                    self._ws_issue_bc(
                                        base, fill, cu, crow0, cstride, crow_bytes, clast
                                    )
                                bc_issued += Int32(1)
                                cu += Int32(1)
                                if cu == c_units:
                                    cu = Int32(0)
                                    jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = (
                                        self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                    )
                                    if ct < total_tiles and ptid == Int32(0):
                                        crow0, cstride, crow_bytes = self._ws_weight_row(
                                            is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier,
                                            t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                        )
                                        clast = self._ws_last_block(
                                            block_expert_ids, _crb, route_blocks
                                        )
                    blk += Int32(1)
                    b += Int32(1)
                jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim(
                    is_fc1, jd, nclaimed, *claim, *meta
                )

        # End sentinel
        self._ws_publish_tile(
            base, ti, Int32(-1), Int32(0), Int32(0), Int32(0), Float32(0.0),
            packed_route_indices, live, ptid, Int32(0), Int64(0), True,
        )
        if cutlass.const_expr(self.ws_dynamic):
            if ptid == Int32(0):
                done_addr = get_ptr_as_int64(workspace, Int64(1))
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                    _st_relaxed_gpu_u32(counter_addr, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))

    # ------------------------------------------------------------------
    # Consumer: software-pipelined FITQ INT8 IMMA K-loop
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_load_fitq_pair(
        self,
        bits: cutlass.Constexpr,
        row_addr0: Int32,
        row_addr1: Int32,
        t_off: Int32,
        ci_b: Int32,
        pi_b: Int32,
        fi_b: Int32,
    ):
        t0 = row_addr0 + t_off
        p0 = ld_shared_u32(t0 + pi_b)
        if cutlass.const_expr(bits == 4):
            c0, f0 = ld_shared_v2_u32(t0 + ci_b)
        else:
            c0 = ld_shared_u32(t0 + ci_b)
            f0 = ld_shared_u32(t0 + fi_b)
        t1 = row_addr1 + t_off
        p1 = ld_shared_u32(t1 + pi_b)
        if cutlass.const_expr(bits == 4):
            c1, f1 = ld_shared_v2_u32(t1 + ci_b)
        else:
            c1 = ld_shared_u32(t1 + ci_b)
            f1 = ld_shared_u32(t1 + fi_b)
        return p0, c0, f0, p1, c1, f1

    @cute.jit
    def _accumulate_k16_pair(self, acc, idx: cutlass.Constexpr, a, bw0: Uint32, bw1: Uint32,
                             meta: Int32, mb: cutlass.Constexpr, ks: cutlass.Constexpr, lane: Int32):
        for sub in cutlass.range_constexpr(2):
            b = bw0 if cutlass.const_expr(sub == 0) else bw1
            d = imma_m16n8k16_s8(a[2 * sub], a[2 * sub + 1], b)
            for rh in cutlass.range_constexpr(2):
                r = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                sc = ld_shared_f32(meta + r * Int32(64) + Int32(16 * ks + 8 * sub))
                for j in cutlass.range_constexpr(2):
                    out = 2 * rh + j
                    acc[idx + out][0] = a8_rescale(acc[idx + out][0], d[out], sc)

    @cute.jit
    def _ws_kloop_fitq_a8(
        self,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        facc,
        iacc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
    ):
        bits = self.ws_bits[tier_idx]
        kind = FITQ_T4 if cutlass.const_expr(bits == 4) else FITQ_T6
        tile_bytes = 32 * bits
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks = Int32(k_size // 128)
        row_bytes = self.ws_n16 * 32 * bits
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)

        ci, pi, fi = fitq_lane_words(lane, kind)
        ci_b = ci * Int32(4)
        pi_b = pi * Int32(4)
        fi_b = fi * Int32(4)
        _, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh = fitq_lane_decode_consts(lane)
        t_off0 = (cw * Int32(2)) * Int32(tile_bytes)
        t_off1 = (cw * Int32(2) + Int32(1)) * Int32(tile_bytes)

        if cutlass.const_expr(bits == 6):
            rb = [cute.make_rmem_tensor((1,), Float32) for _ in range(2 * active)]
            for i in cutlass.range_constexpr(2 * active):
                rb[i][0] = Float32(0.0)

        s_rows = [cute.make_rmem_tensor((1,), Float32) for _ in range(2 * active)]
        for _b in cutlass.range(k_size // 128, unroll=1):
            a_slot = blk % Int32(na)
            unit0 = step >> Int32(2)
            slot0 = unit0 % Int32(nc)
            slot1 = (unit0 + Int32(1)) % Int32(nc)
            _mbar_wait(
                base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                (unit0 // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                (blk // Int32(na)) & Int32(1),
            )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)

            # Prefetch ks=0 jj=0 weight SMEM loads
            p0, c0, f0, p1, c1, f1 = self._ws_load_fitq_pair(
                bits, bc0, bc0 + Int32(row_bytes), t_off0, ci_b, pi_b, fi_b
            )
            for ks in cutlass.range_constexpr(4):
                q0 = 2 * ks
                q1 = 2 * ks + 1
                ra0 = (bc0 if cutlass.const_expr(q0 < 4) else bc1) + Int32((q0 % 4) * row_bytes)
                ra1 = (bc0 if cutlass.const_expr(q1 < 4) else bc1) + Int32((q1 % 4) * row_bytes)
                a_regs = []
                for mb in cutlass.range_constexpr(active):
                    row = Int32(16 * mb) + lrow
                    c = Int32(2 * ks) + lchunk
                    pos = (c ^ row) & Int32(7)
                    a_regs.append(
                        ldmatrix_m8n8x4_b16(a_base + row * Int32(128) + pos * Int32(16))
                    )
                # Decode jj=0 while preloading jj=1 from SMEM
                b0_q0, b1_q0 = fitq_split_to_s8x4x2_hoisted(
                    c0, p0, f0, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                b0_q1, b1_q1 = fitq_split_to_s8x4x2_hoisted(
                    c1, p1, f1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                np0, nc0, nf0, np1, nc1, nf1 = self._ws_load_fitq_pair(
                    bits, ra0, ra1, t_off1, ci_b, pi_b, fi_b
                )
                for mb in cutlass.range_constexpr(active):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + 0) * 2 + h) * 4
                        if cutlass.const_expr(ks == 0):
                            ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                        else:
                            ic0, ic1, ic2, ic3 = iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                        bw0 = b0_q0 if cutlass.const_expr(h == 0) else b1_q0
                        bw1 = b0_q1 if cutlass.const_expr(h == 0) else b1_q1
                        if cutlass.const_expr(self.direct):
                            self._accumulate_k16_pair(facc, o, a_regs[mb], bw0, bw1,
                                                      a_base + Int32(self.ws_a_payload_bytes), mb, ks, lane)
                        else:
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                ic0, ic1, ic2, ic3,
                                a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                                bw0, bw1,
                            )
                            iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = d0, d1, d2, d3
                # Early release slot0 & wait slot1 before preloading ks=2
                if cutlass.const_expr(ks == 1):
                    _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                    _mbar_wait(
                        base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                        ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                    )
                # Decode jj=1 while preloading next ks's jj=0
                b0_q0, b1_q0 = fitq_split_to_s8x4x2_hoisted(
                    nc0, np0, nf0, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                b0_q1, b1_q1 = fitq_split_to_s8x4x2_hoisted(
                    nc1, np1, nf1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                if cutlass.const_expr(ks < 3):
                    nq0 = 2 * (ks + 1)
                    nq1 = nq0 + 1
                    nra0 = (bc0 if cutlass.const_expr(nq0 < 4) else bc1) + Int32((nq0 % 4) * row_bytes)
                    nra1 = (bc0 if cutlass.const_expr(nq1 < 4) else bc1) + Int32((nq1 % 4) * row_bytes)
                    p0, c0, f0, p1, c1, f1 = self._ws_load_fitq_pair(
                        bits, nra0, nra1, t_off0, ci_b, pi_b, fi_b
                    )
                for mb in cutlass.range_constexpr(active):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + 1) * 2 + h) * 4
                        if cutlass.const_expr(ks == 0):
                            ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                        else:
                            ic0, ic1, ic2, ic3 = iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                        bw0 = b0_q0 if cutlass.const_expr(h == 0) else b1_q0
                        bw1 = b0_q1 if cutlass.const_expr(h == 0) else b1_q1
                        if cutlass.const_expr(self.direct):
                            self._accumulate_k16_pair(facc, o, a_regs[mb], bw0, bw1,
                                                      a_base + Int32(self.ws_a_payload_bytes), mb, ks, lane)
                        else:
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                ic0, ic1, ic2, ic3,
                                a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                                bw0, bw1,
                            )
                            iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = d0, d1, d2, d3

            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            if cutlass.const_expr(self.direct):
                if cutlass.const_expr(bits == 6):
                    for mb in cutlass.range_constexpr(active):
                        for rh in cutlass.range_constexpr(2):
                            r = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                            ptr = a_base + Int32(self.ws_a_payload_bytes) + r * Int32(64)
                            for sub in cutlass.range_constexpr(8):
                                rb[2 * mb + rh][0] = rb[2 * mb + rh][0] + ld_shared_f32(ptr + Int32(8 * sub + 4))
                _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
            else:
                # Hoist all scale (+ t6 bias) loads from a_slot and release a_empty EARLY!
                meta_base = a_base + Int32(self.ws_a_payload_bytes)
                for mb in cutlass.range_constexpr(active):
                    r0 = Int32(16 * mb) + (lane >> Int32(2))
                    r1 = r0 + Int32(8)
                    if cutlass.const_expr(bits == 6):
                        su0, bu0 = ld_shared_v2_u32(meta_base + r0 * Int32(8))
                        su1, bu1 = ld_shared_v2_u32(meta_base + r1 * Int32(8))
                        s_rows[2 * mb][0] = u32_as_f32(su0)
                        s_rows[2 * mb + 1][0] = u32_as_f32(su1)
                        rb[2 * mb][0] = rb[2 * mb][0] + u32_as_f32(bu0)
                        rb[2 * mb + 1][0] = rb[2 * mb + 1][0] + u32_as_f32(bu1)
                    else:
                        s_rows[2 * mb][0] = ld_shared_f32(meta_base + r0 * Int32(8))
                        s_rows[2 * mb + 1][0] = ld_shared_f32(meta_base + r1 * Int32(8))
                _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))

                for mb in cutlass.range_constexpr(active):
                    s0 = s_rows[2 * mb][0]
                    s1 = s_rows[2 * mb + 1][0]
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o = ((mb * 2 + jj) * 2 + h) * 4
                            facc[o][0] = a8_rescale(facc[o][0], iacc[o][0], s0)
                            facc[o + 1][0] = a8_rescale(facc[o + 1][0], iacc[o + 1][0], s0)
                            facc[o + 2][0] = a8_rescale(facc[o + 2][0], iacc[o + 2][0], s1)
                            facc[o + 3][0] = a8_rescale(facc[o + 3][0], iacc[o + 3][0], s1)
            step += Int32(8)
            blk += Int32(1)

        if cutlass.const_expr(bits == 6):
            # Fold deferred 2x + per-row t6 bias ONCE after K-loop (saves 2*active*K/128 FMULs).
            for mb in cutlass.range_constexpr(active):
                rb0 = rb[2 * mb][0]
                rb1 = rb[2 * mb + 1][0]
                for jj in cutlass.range_constexpr(2):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + jj) * 2 + h) * 4
                        facc[o][0] = facc[o][0] * Float32(2.0) + rb0
                        facc[o + 1][0] = facc[o + 1][0] * Float32(2.0) + rb0
                        facc[o + 2][0] = facc[o + 2][0] * Float32(2.0) + rb1
                        facc[o + 3][0] = facc[o + 3][0] * Float32(2.0) + rb1
        return step, blk

    # ------------------------------------------------------------------
    # Epilogues: (1) Gate SMEM stage, (2) Fused Up+Act+H128+INT8, (3) FC2 compact INT8
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_quad_pack_f16_a8(self, acc, fitq_sc, mb: cutlass.Constexpr, rh: cutlass.Constexpr, b0: Int32, b1: Int32):
        """Scale 1-chain FP32 accumulators -> FP16x2 and quad-transpose into 4 contiguous u32 words."""
        w = []
        for jj in cutlass.range_constexpr(2):
            for h in cutlass.range_constexpr(2):
                o = ((mb * 2 + jj) * 2 + h) * 4 + 2 * rh
                sc0, sc1 = fitq_sc[2 * jj + h]
                w.append(Int32(pack_f32x2_to_f16x2(acc[o][0] * sc0, acc[o + 1][0] * sc1)))
        t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[0], w[2]), offset=2)
        t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[1], w[3]), offset=2)
        w[2] = cutlass.select_(b1 != Int32(0), w[2], t0)
        w[3] = cutlass.select_(b1 != Int32(0), w[3], t1)
        w[0] = cutlass.select_(b1 != Int32(0), t0, w[0])
        w[1] = cutlass.select_(b1 != Int32(0), t1, w[1])
        t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[0], w[1]), offset=1)
        t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[2], w[3]), offset=1)
        w[1] = cutlass.select_(b0 != Int32(0), w[1], t0)
        w[3] = cutlass.select_(b0 != Int32(0), w[3], t1)
        w[0] = cutlass.select_(b0 != Int32(0), t0, w[0])
        w[2] = cutlass.select_(b0 != Int32(0), t1, w[2])
        return Uint32(w[0]), Uint32(w[1]), Uint32(w[2]), Uint32(w[3])

    @cute.jit
    def _ws_store_gate_a8(
        self,
        active: cutlass.Constexpr,
        acc,
        tid: Int32,
        base: Int32,
        valid: Int32,
        scale: Float32,
        row_scales: Int64,
    ):
        """Compact per-32-col INT8 + FP32-scale gate staging in SMEM (saves 14 KiB vs FP16)."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        sc_warps = self.ws_n // 32
        gate_base = base + Int32(self.ws_gate_off) + cw * Int32(32) + Int32(8) * q
        gate_sc_base = base + Int32(self.ws_gate_off + self.ws_m * self.ws_n)
        gate_lo_base = gate_sc_base + Int32(self.ws_m * (self.ws_n // 32) * 2)
        fitq_sc = []
        sc_base = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = f16x2_to_f32x2(
                ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )
            if cutlass.const_expr(self.a8_srow_exact):
                # Quantize before the per-column row scale: the staged block keeps one
                # relative precision for every column; the fused epilogue applies the scale.
                fitq_sc.append((scale, scale))
            else:
                fitq_sc.append((rs0 * scale, rs1 * scale))
        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                    row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                    x = []
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o = ((mb * 2 + jj) * 2 + h) * 4 + 2 * rh
                            sc0, sc1 = fitq_sc[2 * jj + h]
                            x.append(acc[o][0] * sc0)
                            x.append(acc[o + 1][0] * sc1)
                    amax = Float32(0.0)
                    for e in cutlass.range_constexpr(8):
                        amax = _fmax_abs_f32(amax, x[e])
                    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                    gq = 511.0 if self.a8_gate_bits == 10 else 127.0
                    if cutlass.const_expr(self.a8_wide_scales):
                        g_sc_bits, g_sc = _f32_roundup_bf16(amax * Float32(1.0 / gq))
                        inv = _rcp_approx_scaled(g_sc, 1.0)
                    else:
                        inv = _rcp_approx_scaled(amax, gq)
                    if cutlass.const_expr(self.a8_gate_bits == 10):
                        p0, l0 = _f32x4_to_hi_lo(x[0], x[1], x[2], x[3], inv, 2)
                        p1, l1 = _f32x4_to_hi_lo(x[4], x[5], x[6], x[7], inv, 2)
                        if row < valid:
                            # 2-bit residuals stay in the writer's column order (thread q holds
                            # columns 8w + 2q + b at field 2w + b): 2 bytes per thread.
                            _st_shared_b16(
                                gate_lo_base + row * Int32(self.ws_n // 4) + cw * Int32(8) + q * Int32(2),
                                l0 | (l1 << Uint32(8)),
                            )
                    else:
                        p0 = f32x4_to_s8x4(x[0], x[1], x[2], x[3], inv)
                        p1 = f32x4_to_s8x4(x[4], x[5], x[6], x[7], inv)
                    send1 = cutlass.select_(b1 != Int32(0), p0, p1)
                    recv1 = cute.arch.shuffle_sync_bfly(send1, offset=2)
                    u0 = cutlass.select_(b1 != Int32(0), recv1, p0)
                    u1 = cutlass.select_(b1 != Int32(0), p1, recv1)
                    even_half = prmt_b32(u0, u1, 0x5410)
                    odd_half = prmt_b32(u0, u1, 0x7632)
                    send2 = cutlass.select_(b0 != Int32(0), even_half, odd_half)
                    recv2 = cute.arch.shuffle_sync_bfly(send2, offset=1)
                    pa = cutlass.select_(b0 != Int32(0), recv2, even_half)
                    pb = cutlass.select_(b0 != Int32(0), odd_half, recv2)
                    out0 = prmt_b32(pa, pb, 0x5410)
                    out1 = prmt_b32(pa, pb, 0x7632)
                    if row < valid:
                        st_shared_v2_u32_a8(gate_base + row * Int32(self.ws_n), out0, out1)
                        if q == Int32(0):
                            if cutlass.const_expr(self.a8_wide_scales):
                                _st_shared_b16(
                                    gate_sc_base + (row * Int32(sc_warps) + cw) * Int32(2), g_sc_bits
                                )
                            else:
                                _st_shared_f16_from_f32(
                                    gate_sc_base + (row * Int32(sc_warps) + cw) * Int32(2),
                                    amax * Float32(1.0 / gq),
                                )

    @cute.jit
    def _ws_store_fused_up_a8(
        self,
        active: cutlass.Constexpr,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt_half: Int32,
        valid: Int32,
        scale: Float32,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        row_scales: Int64,
        gate_row_scales: Int64,
    ):
        """Fused up + SwiGLU/SiTU + H128 + IMMA-ordered INT8 quantize -> ``activated``."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        row_bytes = self.ws_n * 2
        local_col = cw * Int32(32) + Int32(8) * q
        row_in_8 = lane >> Int32(2)

        if cutlass.const_expr(self.ws_n == 256):
            half_id = cw & Int32(1)
            warp_row = cw >> Int32(1)
            col_in_tile = half_id * Int32(128) + lane * Int32(4)
            kb_in_tile = half_id
        else:
            warp_row = cw
            col_in_tile = lane * Int32(4)
            kb_in_tile = Int32(0)
        act_col0 = nt_half * Int32(self.ws_n) + col_in_tile
        act_kb = nt_half * Int32(self.ws_n // 128) + kb_in_tile
        isz = Int32(self.intermediate_size)
        isz_i64 = Int64(self.intermediate_size)
        rot_row = Int64(3 * self.intermediate_size)
        expert = ld_shared_i32_relaxed(hdr + Int32(28))

        s_base = Int64(expert) * rot_row + Int64(act_col0)
        svg_01, svg_23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_base))
        svu_01, svu_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, s_base + isz_i64)
        )
        sd_01, sd_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, s_base + isz_i64 + isz_i64)
        )
        svg0, svg1 = f16x2_to_f32x2(svg_01)
        svg2, svg3 = f16x2_to_f32x2(svg_23)
        svu0, svu1 = f16x2_to_f32x2(svu_01)
        svu2, svu3 = f16x2_to_f32x2(svu_23)
        sd0, sd1 = f16x2_to_f32x2(sd_01)
        sd2, sd3 = f16x2_to_f32x2(sd_23)
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        if cutlass.const_expr(self.a8_srow_exact):
            grs01, grs23 = ld_global_nc_v2_u32(gate_row_scales + Int64(col_in_tile) * Int64(2))
            grs0, grs1 = f16x2_to_f32x2(grs01)
            grs2, grs3 = f16x2_to_f32x2(grs23)
        if cutlass.const_expr(self.driver.activation_is_situ):
            beta = Float32(SITU_DEFAULT_BETA)
            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
            inv_beta = Float32(1.0 / SITU_DEFAULT_BETA)
        act_base_ptr = get_ptr_as_int64(c_out, Int64(0))
        act_col0_i64 = Int64(act_col0)
        act_meta_off = isz_i64 + Int64(act_kb) * Int64(8 * self.a8_groups)
        up_st_base = base + Int32(self.ws_up_tmp_off) + local_col * Int32(2)
        sc_warps = self.ws_n // 32
        g_ld_base = base + Int32(self.ws_gate_off) + col_in_tile
        g_sc_base = base + Int32(self.ws_gate_off + self.ws_m * self.ws_n)
        g_sc_col = col_in_tile >> Int32(5)
        # 10-bit gate residuals of this lane's 4 columns: the writer pair (q' = 0,1 or 2,3) of
        # the 32-column group, fields at 4 * w + (0, 2) of each 16-bit half.
        g_lo_addr = (
            g_sc_base + Int32(self.ws_m * (self.ws_n // 32) * 2)
            + (col_in_tile >> Int32(5)) * Int32(8) + (lane & Int32(1)) * Int32(4)
        )
        g_lo_shift = ((lane & Int32(7)) >> Int32(1)) * Int32(4)
        u_ld_addr = base + Int32(self.ws_up_tmp_off) + warp_row * Int32(row_bytes) + col_in_tile * Int32(2)
        fitq_sc = []
        sc_base = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = f16x2_to_f32x2(
                ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )
            fitq_sc.append((rs0 * scale, rs1 * scale))

        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                    w0, w1, w2, w3 = self._ws_quad_pack_f16_a8(acc, fitq_sc, mb, rh, b0, b1)
                    sub = Int32(0)
                    while sub < Int32(2):
                        slab_base = Int32(16 * mb + 8 * rh) + sub * Int32(4)
                        if slab_base < valid:
                            sub_lo = sub * Int32(4)
                            if row_in_8 >= sub_lo and row_in_8 < sub_lo + Int32(4):
                                st_shared_v4_u32(
                                    up_st_base + (row_in_8 - sub_lo) * Int32(row_bytes),
                                    w0, w1, w2, w3,
                                )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                            r_full = slab_base + warp_row
                            if r_full < valid:
                                route = ld_shared_i32_relaxed(
                                    hdr + Int32(4 * _TILE_HEADER_WORDS) + r_full * Int32(4)
                                )
                                if route >= Int32(0):
                                    gq4 = ld_shared_u32(g_ld_base + r_full * Int32(self.ws_n))
                                    if cutlass.const_expr(self.a8_wide_scales):
                                        gsc = _ld_shared_bf16_to_f32(
                                            g_sc_base + (r_full * Int32(sc_warps) + g_sc_col) * Int32(2)
                                        )
                                    else:
                                        gsc = _ld_shared_f16_to_f32(
                                            g_sc_base + (r_full * Int32(sc_warps) + g_sc_col) * Int32(2)
                                        )
                                    if cutlass.const_expr(self.a8_gate_bits == 10):
                                        g0, g1, g2, g3 = _s8x4_scaled_to_f32x4(gq4, gsc * Float32(4.0))
                                        r0, r1, r2, r3 = _lo_x4_scaled_to_f32x4(
                                            ld_shared_u32(g_lo_addr + r_full * Int32(self.ws_n // 4)),
                                            g_lo_shift, gsc, 2,
                                        )
                                        g0 = g0 + r0
                                        g1 = g1 + r1
                                        g2 = g2 + r2
                                        g3 = g3 + r3
                                    else:
                                        g0, g1, g2, g3 = _s8x4_scaled_to_f32x4(gq4, gsc)
                                    if cutlass.const_expr(self.a8_srow_exact):
                                        g0 = g0 * grs0
                                        g1 = g1 * grs1
                                        g2 = g2 * grs2
                                        g3 = g3 * grs3
                                    up01, up23 = ld_shared_v2_u32(u_ld_addr)
                                    u0, u1 = f16x2_to_f32x2(up01)
                                    u2, u3 = f16x2_to_f32x2(up23)
                                    gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                        self.driver._had128_quad_pair_branchless(
                                            g0, g1, g2, g3, u0, u1, u2, u3,
                                            sg0, sg1, sg2, sg3, sg4,
                                        )
                                    )
                                    ig0, ig1, ig2, ig3 = gh0 * svg0, gh1 * svg1, gh2 * svg2, gh3 * svg3
                                    iu0, iu1, iu2, iu3 = uh0 * svu0, uh1 * svu1, uh2 * svu2, uh3 * svu3
                                    if cutlass.const_expr(self.driver.activation_is_situ):
                                        a0 = (
                                            beta
                                            * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig0)
                                            * linear_beta
                                            * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd0
                                        )
                                        a1 = (
                                            beta
                                            * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig1)
                                            * linear_beta
                                            * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd1
                                        )
                                        a2 = (
                                            beta
                                            * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig2)
                                            * linear_beta
                                            * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd2
                                        )
                                        a3 = (
                                            beta
                                            * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig3)
                                            * linear_beta
                                            * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd3
                                        )
                                    else:
                                        ig0, iu0 = self.driver._clamp_swiglu_inputs(ig0, iu0)
                                        ig1, iu1 = self.driver._clamp_swiglu_inputs(ig1, iu1)
                                        ig2, iu2 = self.driver._clamp_swiglu_inputs(ig2, iu2)
                                        ig3, iu3 = self.driver._clamp_swiglu_inputs(ig3, iu3)
                                        g0_act = ig0 * _fast_sigmoid_f32(ig0)
                                        g1_act = ig1 * _fast_sigmoid_f32(ig1)
                                        g2_act = ig2 * _fast_sigmoid_f32(ig2)
                                        g3_act = ig3 * _fast_sigmoid_f32(ig3)
                                        if cutlass.const_expr(self.driver.activation_is_post_clamp):
                                            lim = Float32(self.driver.swiglu_limit)
                                            g0_act = cutlass.select_(g0_act > lim, lim, g0_act)
                                            g1_act = cutlass.select_(g1_act > lim, lim, g1_act)
                                            g2_act = cutlass.select_(g2_act > lim, lim, g2_act)
                                            g3_act = cutlass.select_(g3_act > lim, lim, g3_act)
                                        a0 = g0_act * iu0 * sd0
                                        a1 = g1_act * iu1 * sd1
                                        a2 = g2_act * iu2 * sd2
                                        a3 = g3_act * iu3 * sd3
                                    # Unscaled H128 -> direct IMMA-ordered INT8 + interleaved (a_sc, t6_bias)!
                                    ho0, ho1, ho2, ho3 = _had128_quad_unscaled_branchless(
                                        a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                                    )
                                    row_base = act_base_ptr + Int64(route) * (Int64(2) * isz_i64)
                                    self._quantize_and_store_a8_warp(
                                        ho0, ho1, ho2, ho3, lane, odd, src_lane,
                                        row_base + act_col0_i64,
                                        row_base + act_meta_off,
                                        self.ws_stream_store,
                                    )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                        sub += Int32(1)

    @cute.jit
    def _store_direct(self, active: cutlass.Constexpr, acc, tid: Int32, base: Int32,
                      hdr: Int32, nt: Int32, valid: Int32, scale: Float32,
                      c_out: cute.Tensor, row_scales: Int64, weights: cute.Tensor, svh: cute.Tensor):
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        q = lane & Int32(3)
        tile = base + Int32(self.ws_fc2_sc_off)
        out = get_ptr_as_int64(c_out, Int64(0))
        subtiles = self.ws_n // 128
        half = warp % Int32(subtiles)
        warp_row = warp // Int32(subtiles)
        col = nt * Int32(self.ws_n) + half * Int32(128) + lane * Int32(4)
        expert = ld_shared_i32_relaxed(hdr + Int32(28))
        sv_col = Int64(col)
        if cutlass.const_expr(not self.direct_broadcast_svh):
            sv_col = sv_col + Int64(expert) * Int64(self.hidden_size)
        a, b = ld_global_nc_v2_u32(get_ptr_as_int64(svh, sv_col))
        sv0, sv1 = f16x2_to_f32x2(a)
        sv2, sv3 = f16x2_to_f32x2(b)
        signs = [_lane_bit_sign_f32(lane, Int32(1 << j)) for j in range(5)]
        row8 = lane >> Int32(2)
        dest = tile + (row8 * Int32(self.ws_n) + warp * Int32(32)) * Int32(4)
        rscale = []
        for w in cutlass.range_constexpr(4):
            pair = ld_global_nc_u32(row_scales + Int64(warp * Int32(32) + q * Int32(2) + Int32(8 * w)) * Int64(2))
            rs0, rs1 = f16x2_to_f32x2(pair)
            rscale.append((rs0 * scale, rs1 * scale))
        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                first = Int32(16 * mb + 8 * rh)
                if first < valid:
                    for w in cutlass.range_constexpr(4):
                        idx = (4 * mb + w) * 4 + 2 * rh
                        sc0, sc1 = rscale[w]
                        pair_offset = ((q * Int32(2) + Int32(8 * w)) ^ (row8 * Int32(4))) * Int32(4)
                        st_shared_v2_u32_a8(dest + pair_offset, _f32_as_u32(acc[idx][0] * sc0),
                                          _f32_as_u32(acc[idx + 1][0] * sc1))
                    if cutlass.const_expr(self.ws_n == 256):
                        _consumer_bar_sync()
                    else:
                        _consumer_bar_sync_128()
                    for group in cutlass.range_constexpr(2):
                        srcrow = warp_row + Int32(4 * group)
                        if first + srcrow < valid:
                            route = ld_shared_i32_relaxed(hdr + Int32(4 * _TILE_HEADER_WORDS) + (first + srcrow) * Int32(4))
                            if route >= Int32(0):
                                src = tile + (srcrow * Int32(self.ws_n) + half * Int32(128) + (lane ^ srcrow) * Int32(4)) * Int32(4)
                                p0, p1, p2, p3 = ld_shared_v4_u32(src)
                                h0, h1, h2, h3 = _had128_quad_unscaled_branchless(
                                    u32_as_f32(p0), u32_as_f32(p1), u32_as_f32(p2), u32_as_f32(p3),
                                    signs[0], signs[1], signs[2], signs[3], signs[4])
                                wt = weights[Int64(route)] * Float32(_RS_H128)
                                token = route // Int32(self.top_k)
                                row = out + Int64(token) * Int64(4 * (self.hidden_size + 4))
                                shift = ld_global_nc_u32(row + Int64(4 * self.hidden_size)).to(Int32)
                                addr = row + Int64(col) * Int64(4)
                                _fixed_add(addr, h0 * wt * sv0, shift)
                                _fixed_add(addr + Int64(4), h1 * wt * sv1, shift)
                                _fixed_add(addr + Int64(8), h2 * wt * sv2, shift)
                                _fixed_add(addr + Int64(12), h3 * wt * sv3, shift)
                    if cutlass.const_expr(self.ws_n == 256):
                        _consumer_bar_sync()
                    else:
                        _consumer_bar_sync_128()

    @cute.jit
    def _ws_store_fc2_a8(
        self,
        active: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: Float32,
        c_out: cute.Tensor,
        row_scales: Int64,
    ):
        """Compact INT8 FC2 rows inside ``buffers.fc2``: ``H`` int8, one FP16 scale per
        ``a8_fc2_group`` columns and, when quantizing ahead of the row scale, the address
        of the expert's row scales for the top-k reduction."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        col = nt * Int32(self.ws_n) + cw * Int32(32) + Int32(8) * q
        col_i64 = Int64(col)
        h_i64 = Int64(n_total)
        row_stride_b = Int64(2 * n_total)
        out_base = get_ptr_as_int64(c_out, Int64(0))
        sc_warps = self.ws_n // 32
        sc_smem_base = base + Int32(self.ws_fc2_sc_off)
        policy = create_l2_evict_first_policy()

        fitq_sc = []
        sc_base = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = f16x2_to_f32x2(
                ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )
            if cutlass.const_expr(self.a8_fc2_srow_exact):
                fitq_sc.append((scale, scale))
            else:
                fitq_sc.append((rs0 * scale, rs1 * scale))
        ngrp = 32 // self.a8_fc2_group
        wpg = 4 // ngrp
        sc_row_off = Int64(n_total) + Int64((nt * Int32(self.ws_n) + cw * Int32(32)) // Int32(self.a8_fc2_group)) * Int64(2)
        rb = self.a8_fc2_rb
        qmax = float(127 * (1 << rb) + (1 << rb) - 1)
        res_off = n_total + (n_total // self.a8_fc2_group) * 2
        rs_ptr_off = Int64((res_off + n_total * rb // 8 + 7) // 8 * 8)
        res_row_off = Int64(res_off) + Int64(((nt * Int32(self.ws_n) + cw * Int32(32)) >> Int32(5)) * Int32(4 * rb))

        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                    row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                    x = []
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o = ((mb * 2 + jj) * 2 + h) * 4 + 2 * rh
                            sc0, sc1 = fitq_sc[2 * jj + h]
                            x.append(acc[o][0] * sc0)
                            x.append(acc[o + 1][0] * sc1)
                    # Per-group amax across the 4 lanes of the quad (2 shfl.bfly, 0 SMEM):
                    # thread q holds columns 8w + 2q, 8w + 2q + 1 for w = 0..3.
                    gmax = []
                    ginv = []
                    gbits = []
                    for gi in cutlass.range_constexpr(ngrp):
                        ga = Float32(0.0)
                        for e in cutlass.range_constexpr(2 * wpg * gi, 2 * wpg * (gi + 1)):
                            ga = _fmax_abs_f32(ga, x[e])
                        ga = fmax_f32(ga, cute.arch.shuffle_sync_bfly(ga, offset=1))
                        ga = fmax_f32(ga, cute.arch.shuffle_sync_bfly(ga, offset=2))
                        if cutlass.const_expr(self.a8_wide_scales):
                            gb, gs = _f32_roundup_bf16(ga * Float32(1.0 / qmax))
                            gbits.append(gb)
                            ginv.append(_rcp_approx_scaled(gs, 1.0))
                        else:
                            ginv.append(_rcp_approx_scaled(ga, qmax))
                        gmax.append(ga)
                    amax = gmax[0]
                    if cutlass.const_expr(ngrp == 4):
                        one = Float32(1.0)
                        y = (x[0] * ginv[0], x[1] * ginv[0], x[2] * ginv[1], x[3] * ginv[1],
                             x[4] * ginv[2], x[5] * ginv[2], x[6] * ginv[3], x[7] * ginv[3])
                        iv = (one, one)
                    else:
                        y = (x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7])
                        iv = (ginv[0], ginv[ngrp - 1])
                    if cutlass.const_expr(rb == 0):
                        p0 = f32x4_to_s8x4(y[0], y[1], y[2], y[3], iv[0])
                        p1 = f32x4_to_s8x4(y[4], y[5], y[6], y[7], iv[1])
                    else:
                        p0, l0 = _f32x4_to_hi_lo(y[0], y[1], y[2], y[3], iv[0], rb)
                        p1, l1 = _f32x4_to_hi_lo(y[4], y[5], y[6], y[7], iv[1], rb)
                        # Residual fields stay in the writer's column order (thread q holds
                        # columns 8w + 2q + b at field 2w + b, rb bytes per thread); the quad's
                        # 4 rb bytes are gathered into lane q == 0 for one coalesced store.
                        lres = l0 | (l1 << Uint32(4 * rb))
                        lres = lres | (cute.arch.shuffle_sync_bfly(lres, offset=1) << Uint32(8 * rb))
                        lres_hi = cute.arch.shuffle_sync_bfly(lres, offset=2)
                    # 2-stage quad byte-pair transpose: lane q -> contiguous cols [8q..8q+7]
                    send1 = cutlass.select_(b1 != Int32(0), p0, p1)
                    recv1 = cute.arch.shuffle_sync_bfly(send1, offset=2)
                    u0 = cutlass.select_(b1 != Int32(0), recv1, p0)
                    u1 = cutlass.select_(b1 != Int32(0), p1, recv1)
                    even_half = prmt_b32(u0, u1, 0x5410)
                    odd_half = prmt_b32(u0, u1, 0x7632)
                    send2 = cutlass.select_(b0 != Int32(0), even_half, odd_half)
                    recv2 = cute.arch.shuffle_sync_bfly(send2, offset=1)
                    pa = cutlass.select_(b0 != Int32(0), recv2, even_half)
                    pb = cutlass.select_(b0 != Int32(0), odd_half, recv2)
                    out0 = prmt_b32(pa, pb, 0x5410)
                    out1 = prmt_b32(pa, pb, 0x7632)
                    if row < valid:
                        route = ld_shared_i32_relaxed(
                            hdr + Int32(4 * _TILE_HEADER_WORDS) + row * Int32(4)
                        )
                        if route >= Int32(0):
                            dst = out_base + Int64(route) * row_stride_b + col_i64
                            if cutlass.const_expr(self.ws_stream_store):
                                st_global_v2_u32_l2hint(dst, out0, out1, policy)
                            else:
                                st_global_v2_u32(dst, out0, out1)
                            if cutlass.const_expr(ngrp > 1):
                                if q == Int32(0):
                                    sdst = out_base + Int64(route) * row_stride_b + sc_row_off
                                    if cutlass.const_expr(self.a8_wide_scales):
                                        s01 = gbits[0] | (gbits[1] << Uint32(16))
                                    else:
                                        s01 = pack_f32x2_to_f16x2(
                                            gmax[0] * Float32(1.0 / qmax), gmax[1] * Float32(1.0 / qmax)
                                        )
                                    if cutlass.const_expr(ngrp == 2):
                                        if cutlass.const_expr(self.ws_stream_store):
                                            st_global_u32_l2hint(sdst, s01, policy)
                                        else:
                                            st_global_u32(sdst, s01)
                                    else:
                                        if cutlass.const_expr(self.a8_wide_scales):
                                            s23 = gbits[2] | (gbits[3] << Uint32(16))
                                        else:
                                            s23 = pack_f32x2_to_f16x2(
                                                gmax[2] * Float32(1.0 / qmax), gmax[3] * Float32(1.0 / qmax)
                                            )
                                        if cutlass.const_expr(self.ws_stream_store):
                                            st_global_v2_u32_l2hint(sdst, s01, s23, policy)
                                        else:
                                            st_global_v2_u32(sdst, s01, s23)
                            if cutlass.const_expr(rb > 0):
                                if q == Int32(0):
                                    rdst = out_base + Int64(route) * row_stride_b + res_row_off
                                    if cutlass.const_expr(rb == 1):
                                        st_global_u32(rdst, lres | (lres_hi << Uint32(16)))
                                    else:
                                        st_global_v2_u32(rdst, lres, lres_hi)
                            if cutlass.const_expr(self.a8_fc2_srow_exact):
                                if tid == (lane & Int32(28)) and nt == Int32(0):
                                    st_global_v2_u32(
                                        out_base + Int64(route) * row_stride_b + rs_ptr_off,
                                        (row_scales & Int64(0xFFFFFFFF)).to(Uint32),
                                        (row_scales >> Int64(32)).to(Uint32),
                                    )
                        if cutlass.const_expr(ngrp == 1):
                            if q == Int32(0):
                                if cutlass.const_expr(self.a8_wide_scales):
                                    _st_shared_b16(
                                        sc_smem_base + (row * Int32(sc_warps) + cw) * Int32(2), gbits[0]
                                    )
                                else:
                                    _st_shared_f16_from_f32(
                                        sc_smem_base + (row * Int32(sc_warps) + cw) * Int32(2),
                                        amax * Float32(1.0 / qmax),
                                    )

        # Coalesced 16-byte (N=256) or 8-byte (N=128) global stores of per-32-col FP16 scales
        if cutlass.const_expr(ngrp > 1):
            pass
        elif cutlass.const_expr(self.ws_n == 256):
            _consumer_bar_sync()
            if tid < Int32(self.ws_m):
                s_row = tid
                if s_row < valid:
                    route = ld_shared_i32_relaxed(
                        hdr + Int32(4 * _TILE_HEADER_WORDS) + s_row * Int32(4)
                    )
                    if route >= Int32(0):
                        v0, v1, v2, v3 = ld_shared_v4_u32(sc_smem_base + s_row * Int32(16))
                        sc_off = Int64(nt * Int32(8)) * Int64(2)
                        dst = out_base + Int64(route) * row_stride_b + h_i64 + sc_off
                        if cutlass.const_expr(self.ws_stream_store):
                            st_global_v4_u32_l2hint(dst, v0, v1, v2, v3, policy)
                        else:
                            st_global_v4_u32(dst, v0, v1, v2, v3)
            _consumer_bar_sync()
        else:
            _consumer_bar_sync_128()
            if tid < Int32(self.ws_m):
                s_row = tid
                if s_row < valid:
                    route = ld_shared_i32_relaxed(
                        hdr + Int32(4 * _TILE_HEADER_WORDS) + s_row * Int32(4)
                    )
                    if route >= Int32(0):
                        v0, v1 = ld_shared_v2_u32(sc_smem_base + s_row * Int32(8))
                        sc_off = Int64(nt * Int32(4)) * Int64(2)
                        dst = out_base + Int64(route) * row_stride_b + h_i64 + sc_off
                        if cutlass.const_expr(self.ws_stream_store):
                            st_global_v2_u32_l2hint(dst, v0, v1, policy)
                        else:
                            st_global_v2_u32(dst, v0, v1)
            _consumer_bar_sync_128()

    @cute.jit
    def _ws_consumer_a8(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        base: Int32,
        tid: Int32,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        direct_weights=None, direct_svh=None,
    ):
        n_acc = self.ws_mb * 2 * 2 * 4
        iacc = [cute.make_rmem_tensor((1,), Uint32) for _ in range(n_acc)]
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
        step = Int32(0)
        blk = Int32(0)
        ti = Int32(0)
        done = Int32(0)
        gate_rs = Int64(0)
        half_tiles = Int32((n_total // 2) // self.ws_n)
        while done == Int32(0):
            slot = ti % Int32(_TILE_STAGES)
            _mbar_wait(
                base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES),
                (ti // Int32(_TILE_STAGES)) & Int32(1),
            )
            hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_tile_slot)
            valid = ld_shared_i32_relaxed(hdr)
            if valid < Int32(0):
                done = Int32(1)
            else:
                nt = ld_shared_i32_relaxed(hdr + Int32(8))
                tier = ld_shared_i32_relaxed(hdr + Int32(12))
                scale = ld_shared_f32(hdr + Int32(16))
                lo_rs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                hi_rs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                row_scales = lo_rs | (hi_rs << Int64(32))
                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = Float32(0.0)
                if cutlass.const_expr(is_fc1 and self.a8_srow_exact):
                    # A gate tile is always followed by its paired up tile on this CTA.
                    gate_rs = cutlass.select_(nt < half_tiles, row_scales, gate_rs)
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)
                for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                    if occupied == Int32(active):
                        if tier == Int32(0):
                            step, blk = self._ws_kloop_fitq_a8(
                                0, active, k_size, acc, iacc, base, tid, step, blk
                            )
                        else:
                            step, blk = self._ws_kloop_fitq_a8(
                                1, active, k_size, acc, iacc, base, tid, step, blk
                            )
                        if cutlass.const_expr(is_fc1):
                            if nt < half_tiles:
                                self._ws_store_gate_a8(
                                    active, acc, tid, base, valid, scale, row_scales
                                )
                            else:
                                self._ws_store_fused_up_a8(
                                    active, acc, tid, base, hdr, nt - half_tiles,
                                    valid, scale, c_out, intermediate_rotations, row_scales,
                                    gate_rs,
                                )
                        elif cutlass.const_expr(self.direct):
                            self._store_direct(active, acc, tid, base, hdr, nt, valid, scale,
                                               c_out, row_scales, direct_weights, direct_svh)
                        else:
                            self._ws_store_fc2_a8(
                                active, n_total, acc, tid, base, hdr, nt,
                                valid, scale, c_out, row_scales,
                            )
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)
