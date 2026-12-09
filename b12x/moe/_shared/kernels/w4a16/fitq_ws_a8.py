"""Dedicated CuTe DSL FITQ warp-specialized INT8 (A8) routed-MoE prefill engine.

100% CuTe DSL (zero Triton compute kernels). Strictly opt-in for
``trellis_codebook == "fitq"`` with ``warp_specialized=True, activations="a8"``,
leaving MCG, MUL1, exact FITQ A16, and non-FITQ A8 cubins 100% byte-identical.

Round 2 architecture (SM120 RTX PRO 6000 + SM121 GB10 Spark):
1. Paired ``M=64, N=256`` fused FC1+Act kernel (``ws_fc1_act_a8_kernel``;
   ``N=128`` fallback when ``intermediate_size % 256 != 0``):
   - Computes ``gate[0..N]`` then ``up[0..N]`` per CTA with full ``N=256`` width
     (native ``gate_tier != up_tier`` heterogeneous projection support).
   - Stores intermediate ``gate`` in SMEM as compact per-32-col signed 10-bit +
     exact-ceiling BF16 scale (``21,504 B`` for ``64 x 256``, ``own_err = 0.00158``
     -> ``+0.00009`` on ``rel_l2``, full FP32 exponent range, zero gain bias),
     unlocking ``up_rows = 4`` (all 8 consumer warps active in parallel).
   - **SM121 in-tile producer** (``ws_prerotate_a8=False``): uses a dedicated
     ``2 x 4,096 B`` (``8,192 B``) zero-bank-conflict ``cp.async.cg.L2::128B``
     double-buffered raw ``BF16 X`` ring (100% contiguous 128B+128B coalescing,
     prefetched prescaled ``suh``, seamless ``gate->up`` prefetch) overlapped
     with 8-threads/row packed-FP16 H128 (``_a8_rot16_h2``, zero FP32 widening,
     zero IEEE div CALLs, single 16B IMMA-ordered SMEM store, zero producer
     ``__syncthreads`` in the K-loop) while keeping ``a_stages=2, bc_stages=4``
     (``99,864 B`` SMEM) and publishing ``bar_a_full`` before TMA ``bc`` waits.
   - **SM120 / ``broadcast_suh`` hoisted prerotation** (``ws_prerotate_a8=True``):
     packed-FP16 quarter-row H128 (``_a8_rot32_h2``, 2 shuffles, 0 FFMA) + 16B
     coalesced ``st.global.v4`` stores aliasing ``rotation_up`` -> ``rotation_gate``
     (``-128 MiB`` VRAM saved vs MUL1), unlocking ``a_stages=3, bc_stages=4``
     (``100,344 B`` SMEM) in ``ws_fc1_act_a8_kernel``!
2. Full-depth ``M=64, N=256`` ``ws_fc2_a8_kernel`` (``a_stages=4, bc_stages=5``,
   ``99,864 B`` SMEM, 32-row ``meta_smem`` flush halving epilogue barriers)
   writing sector-aligned per-32-col signed 9-bit + FP32-scale output
   (``1.25 B/elem`` = exact ``5.0`` 32B sectors per H128 block, ``-37.5%``
   FC2+TopKSum DRAM traffic vs FP16, zero underflow).
3. Zero-SMEM, software-pipelined 2-stream ``FitqTopKSumA8Kernel`` (1 warp per
   ``(token, H128)`` unit, 1-route-ahead prefetch, single ``v2_u32`` load for
   interleaved ``(q_lo, fp32_scale)``, exact zero-I2F 9-bit unpack, branchless
   H128, full 64-bit ``Int64`` addressing).
"""

from __future__ import annotations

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
    fmax_f32,
    fmin_f32,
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
    _MAX_BC_STAGES,
    _PRODUCER_THREADS,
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
    A8_MAGIC_BITS,
    a8_rescale,
    dp4a_s8_ones,
    f32x4_to_s8x4,
    imma_m16n8k32_s8,
    prmt_b32,
    st_shared_v2_u32_a8,
)

_RS_H128 = 0.088388347648  # 1 / sqrt(128)
_RS_H128_DIV_127 = _RS_H128 / 127.0
_INV_255 = 1.0 / 255.0
_INV_511 = 1.0 / 511.0
_FITQ_TOPK_SUM_A8_CACHE: dict[tuple[object, ...], W4A16TopKSumCompileResult] = {}

# Tile header word count (16 int32s = 64 B, 16-byte aligned; holds dual gate+up meta for FC1).
_FITQ_TILE_HEADER_WORDS = 16
# Register split for 384-thread CTAs: 128*112 + 256*192 = 63,488 <= 65,536.
_FITQ_PRODUCER_REGS = 112
_FITQ_CONSUMER_REGS = 192
# Double-buffered 16-row coalesced L2::128B cp.async raw BF16 ring: 2 x 4096 B = 8192 B.
_RAW_SLAB_BYTES = 4096
_RAW_RING_BYTES = 2 * _RAW_SLAB_BYTES

# Packed FP16 H128 + quantize constants.
_A8_H2_ONE = 0x3C003C00       # (+1.0, +1.0)
_A8_H2_NEG_ONE = 0xBC00BC00   # (-1.0, -1.0)
_A8_H2_PRESCALE = 0x30003000  # (0.125, 0.125)
_A8_H2_ABS_MASK = 0x7FFF7FFF
_A8_H2_LIFT = 0x6C006C00      # (4096.0, 4096.0)
_A8_ROT_UNSCALE = 8.0 * _RS_H128
_A8_INV_MAX = 65504.0
_A8_TINY_AMAX = 0.001953125


# ---------------------------------------------------------------------------
# Inline PTX helpers (packed FP16 H128, 9/10-bit pack/unpack, cp.async)
# ---------------------------------------------------------------------------


def _asm(ret, args, text, constraints, *, side_effects=False, loc=None, ip=None):
    return llvm.inline_asm(
        ret,
        args,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _make_h2_binary(opname: str):
    @dsl_user_op
    def op(a, b, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                f"{opname} $0, $1, $2;",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    return op


_h2_add = _make_h2_binary("add.rn.f16x2")
_h2_sub = _make_h2_binary("sub.rn.f16x2")
_h2_mul = _make_h2_binary("mul.rn.f16x2")
_h2_max = _make_h2_binary("max.f16x2")
_b32_and = _make_h2_binary("and.b32")


@dsl_user_op
def _h2_fma(a, b, c, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c)],
            "fma.rn.f16x2 $0, $1, $2, $3;",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _h2_butterfly(a, *, loc=None, ip=None) -> Uint32:
    """(lo + hi, lo - hi) of one packed f16x2 pair."""
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 s, k;\n"
            "shf.l.wrap.b32 s, $1, $1, 16;\n"
            "mov.b32 k, 0xBC003C00;\n"
            "fma.rn.f16x2 $0, $1, k, s; }",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _h2_pair_scale_to_s8x4(lo, hi, inv2, *, loc=None, ip=None) -> Uint32:
    """Two f16x2 words (k 2t,2t+1 and 2t+8,2t+9) -> int8x4 in IMMA K order."""
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in (lo, hi, inv2)],
            "{ .reg .b32 c, x, y;\n"
            "mov.b32 c, 0x66006600;\n"
            "fma.rn.f16x2 x, $1, $3, c;\n"
            "fma.rn.f16x2 y, $2, $3, c;\n"
            "prmt.b32 $0, x, y, 0x6420; }",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fast_sigmoid_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Fast 3-instruction ``1 / (1 + exp(-x))`` with zero IEEE div CALL."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 t, e, d;\n"
            "mul.rn.f32 t, $1, 0fBFB8AA3B;\n"
            "ex2.approx.ftz.f32 e, t;\n"
            "add.rn.f32 d, e, 0f3F800000;\n"
            "rcp.approx.ftz.f32 $0, d; }",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_all_i32(cond: Int32, *, loc=None, ip=None) -> Int32:
    """Warp-uniform predicate via ``vote.sync.all.pred``."""
    return Int32(
        _asm(
            T.i32(),
            [Int32(cond).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p, q;\n"
            "setp.ne.b32 p, $1, 0;\n"
            "vote.sync.all.pred q, p, 0xffffffff;\n"
            "selp.s32 $0, 1, 0, q; }",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_127(amax: Float32, *, loc=None, ip=None) -> Float32:
    """Branchless ``126.9995 / amax`` when normal positive ``amax`` else ``0.0``."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(amax).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 r; .reg .pred p;\n"
            "setp.gt.f32 p, $1, 0f00800000;\n"
            "rcp.approx.ftz.f32 r, $1;\n"
            "mul.rn.f32 r, r, 0f42FDFFBE;\n"
            "selp.f32 $0, r, 0f00000000, p; }",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_255(amax: Float32, *, loc=None, ip=None) -> Float32:
    """Branchless ``254.999 / amax`` when normal positive ``amax`` else ``0.0``."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(amax).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 r; .reg .pred p;\n"
            "setp.gt.f32 p, $1, 0f00800000;\n"
            "rcp.approx.ftz.f32 r, $1;\n"
            "mul.rn.f32 r, r, 0f437EFFBE;\n"
            "selp.f32 $0, r, 0f00000000, p; }",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_511(amax: Float32, *, loc=None, ip=None) -> Float32:
    """Branchless ``510.998 / amax`` when normal positive ``amax`` else ``0.0``."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(amax).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 r; .reg .pred p;\n"
            "setp.gt.f32 p, $1, 0f00800000;\n"
            "rcp.approx.ftz.f32 r, $1;\n"
            "mul.rn.f32 r, r, 0f43FF7FBE;\n"
            "selp.f32 $0, r, 0f00000000, p; }",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_div_f32(num: Float32, den: Float32, *, loc=None, ip=None) -> Float32:
    """Branchless ``num / den`` via ``rcp.approx.ftz`` when normal positive ``den`` else ``0.0``."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(num).ir_value(loc=loc, ip=ip), Float32(den).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 r; .reg .pred p;\n"
            "setp.gt.f32 p, $2, 0f00800000;\n"
            "rcp.approx.ftz.f32 r, $2;\n"
            "mul.rn.f32 r, $1, r;\n"
            "selp.f32 $0, r, 0f00000000, p; }",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax_abs_f32(acc: Float32, val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(acc).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 a; abs.f32 a, $2; max.f32 $0, $1, a; }",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_as_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(T.i32(), [Float32(val).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _f32_to_bf16_ceil(val: Float32, *, loc=None, ip=None):
    """Round non-negative FP32 UP to BF16, returning ``(bf16_u32_lo16, exact_f32)``."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 u, up; .reg .pred p;\n"
        "setp.gt.f32 p, $2, 0f00800000;\n"
        "mov.b32 u, $2;\n"
        "add.u32 up, u, 0x0000ffff;\n"
        "and.b32 up, up, 0xffff0000;\n"
        "selp.b32 up, up, 0, p;\n"
        "shr.u32 $0, up, 16;\n"
        "mov.b32 $1, up; }",
        "=r,=f,f",
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_u16(addr: Int32, val: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.u16.u32 h, $1; st.shared.u16 [$0], h; }",
        "r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_bf16_as_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    """Load BF16 from SMEM and shift left 16 bits -> exact FP32 (zero underflow)."""
    return Float32(
        _asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 h; .reg .u32 u; ld.shared.u16 h, [$1]; cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async16_zfill(smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async8_zfill(smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 8, $2;",
        "r,l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32x4_to_s9x4(v0, v1, v2, v3, inv, *, loc=None, ip=None):
    """Quantize 4 FP32 values to signed 9-bit ``[-255..255]`` -> ``(hi_s8x4, lo_bits)``."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Float32(x).ir_value(loc=loc, ip=ip) for x in (v0, v1, v2, v3, inv)],
        "{ .reg .f32 fa, fb, fc, fd; .reg .b32 m, a, b, c, d, p, q, l0, l1, l2, l3;\n"
        "mov.b32 m, 0x4B400000;\n"
        "fma.rn.f32 fa, $2, $6, m;\n"
        "fma.rn.f32 fb, $3, $6, m;\n"
        "fma.rn.f32 fc, $4, $6, m;\n"
        "fma.rn.f32 fd, $5, $6, m;\n"
        "mov.b32 a, fa; mov.b32 b, fb; mov.b32 c, fc; mov.b32 d, fd;\n"
        "and.b32 l0, a, 1; and.b32 l1, b, 1; and.b32 l2, c, 1; and.b32 l3, d, 1;\n"
        "shl.b32 l1, l1, 1; shl.b32 l2, l2, 8; shl.b32 l3, l3, 9;\n"
        "or.b32 l0, l0, l1; or.b32 l2, l2, l3; or.b32 $1, l0, l2;\n"
        "shr.u32 a, a, 1; shr.u32 b, b, 1; shr.u32 c, c, 1; shr.u32 d, d, 1;\n"
        "prmt.b32 p, a, b, 0x0040;\n"
        "prmt.b32 q, c, d, 0x0040;\n"
        "prmt.b32 $0, p, q, 0x5410; }",
        "=r,=r,f,f,f,f,f",
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _s9x4_scaled_to_f32x4(hi_s8x4: Uint32, lo_4b: Uint32, scale: Float32, *, loc=None, ip=None):
    """Exact zero-I2F unpack of 4 signed 9-bit values ``(2*hi + lo) * scale``."""
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Uint32(hi_s8x4).ir_value(loc=loc, ip=ip),
            Uint32(lo_4b).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 u, b0, b1, b2, b3, l0, l1, l2, l3, k;\n"
        ".reg .f32 f0, f1, f2, f3;\n"
        "xor.b32 u, $4, 0x80808080;\n"
        "mov.b32 k, 0x4b400000;\n"
        "bfe.u32 b0, u, 0, 8; bfe.u32 b1, u, 8, 8;\n"
        "bfe.u32 b2, u, 16, 8; bfe.u32 b3, u, 24, 8;\n"
        "bfe.u32 l0, $5, 0, 1; bfe.u32 l1, $5, 1, 1;\n"
        "bfe.u32 l2, $5, 2, 1; bfe.u32 l3, $5, 3, 1;\n"
        "shl.b32 b0, b0, 1; shl.b32 b1, b1, 1; shl.b32 b2, b2, 1; shl.b32 b3, b3, 1;\n"
        "or.b32 b0, b0, l0; or.b32 b1, b1, l1; or.b32 b2, b2, l2; or.b32 b3, b3, l3;\n"
        "or.b32 b0, b0, k; or.b32 b1, b1, k; or.b32 b2, b2, k; or.b32 b3, b3, k;\n"
        "mov.b32 f0, b0; mov.b32 f1, b1; mov.b32 f2, b2; mov.b32 f3, b3;\n"
        "sub.rn.f32 f0, f0, 0f4b400100;\n"
        "sub.rn.f32 f1, f1, 0f4b400100;\n"
        "sub.rn.f32 f2, f2, 0f4b400100;\n"
        "sub.rn.f32 f3, f3, 0f4b400100;\n"
        "mul.rn.f32 $0, f0, $6;\n"
        "mul.rn.f32 $1, f1, $6;\n"
        "mul.rn.f32 $2, f2, $6;\n"
        "mul.rn.f32 $3, f3, $6; }",
        "=f,=f,=f,=f,r,r,f",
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
def _f32x4_to_s10x4(v0, v1, v2, v3, inv, *, loc=None, ip=None):
    """Quantize 4 FP32 values (cols 2q,2q+1, 8+2q,8+2q+1) to signed 10-bit ``[-511..511]``.

    Returns ``(hi_s8x4, lo_2b_bits)`` where ``lo_2b_bits`` places the 2 LSBs at
    bit offsets ``0, 2, 16, 18`` so shifting by ``4*q`` and OR-reducing across
    ``q=0..3`` packs all 16 columns' 2-bit LSBs in exact column order into 1 ``uint32``.
    """
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Float32(x).ir_value(loc=loc, ip=ip) for x in (v0, v1, v2, v3, inv)],
        "{ .reg .f32 fa, fb, fc, fd; .reg .b32 m, a, b, c, d, p, q, l0, l1, l2, l3;\n"
        "mov.b32 m, 0x4B400000;\n"
        "fma.rn.f32 fa, $2, $6, m;\n"
        "fma.rn.f32 fb, $3, $6, m;\n"
        "fma.rn.f32 fc, $4, $6, m;\n"
        "fma.rn.f32 fd, $5, $6, m;\n"
        "mov.b32 a, fa; mov.b32 b, fb; mov.b32 c, fc; mov.b32 d, fd;\n"
        "and.b32 l0, a, 3; and.b32 l1, b, 3; and.b32 l2, c, 3; and.b32 l3, d, 3;\n"
        "shl.b32 l1, l1, 2; shl.b32 l2, l2, 16; shl.b32 l3, l3, 18;\n"
        "or.b32 l0, l0, l1; or.b32 l2, l2, l3; or.b32 $1, l0, l2;\n"
        "shr.u32 a, a, 2; shr.u32 b, b, 2; shr.u32 c, c, 2; shr.u32 d, d, 2;\n"
        "prmt.b32 p, a, b, 0x0040;\n"
        "prmt.b32 q, c, d, 0x0040;\n"
        "prmt.b32 $0, p, q, 0x5410; }",
        "=r,=r,f,f,f,f,f",
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _s10x4_scaled_to_f32x4(hi_s8x4: Uint32, lo_8b: Uint32, scale: Float32, *, loc=None, ip=None):
    """Exact zero-I2F unpack of 4 signed 10-bit values ``(4*hi + lo) * scale``."""
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Uint32(hi_s8x4).ir_value(loc=loc, ip=ip),
            Uint32(lo_8b).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 u, b0, b1, b2, b3, l0, l1, l2, l3, k;\n"
        ".reg .f32 f0, f1, f2, f3;\n"
        "xor.b32 u, $4, 0x80808080;\n"
        "mov.b32 k, 0x4b400000;\n"
        "bfe.u32 b0, u, 0, 8; bfe.u32 b1, u, 8, 8;\n"
        "bfe.u32 b2, u, 16, 8; bfe.u32 b3, u, 24, 8;\n"
        "bfe.u32 l0, $5, 0, 2; bfe.u32 l1, $5, 2, 2;\n"
        "bfe.u32 l2, $5, 4, 2; bfe.u32 l3, $5, 6, 2;\n"
        "shl.b32 b0, b0, 2; shl.b32 b1, b1, 2; shl.b32 b2, b2, 2; shl.b32 b3, b3, 2;\n"
        "or.b32 b0, b0, l0; or.b32 b1, b1, l1; or.b32 b2, b2, l2; or.b32 b3, b3, l3;\n"
        "or.b32 b0, b0, k; or.b32 b1, b1, k; or.b32 b2, b2, k; or.b32 b3, b3, k;\n"
        "mov.b32 f0, b0; mov.b32 f1, b1; mov.b32 f2, b2; mov.b32 f3, b3;\n"
        "sub.rn.f32 f0, f0, 0f4b400200;\n"
        "sub.rn.f32 f1, f1, 0f4b400200;\n"
        "sub.rn.f32 f2, f2, 0f4b400200;\n"
        "sub.rn.f32 f3, f3, 0f4b400200;\n"
        "mul.rn.f32 $0, f0, $6;\n"
        "mul.rn.f32 $1, f1, $6;\n"
        "mul.rn.f32 $2, f2, $6;\n"
        "mul.rn.f32 $3, f3, $6; }",
        "=f,=f,=f,=f,r,r,f",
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
def _ld_global_nc_u32_evict_first_pred(
    addr: Int64, pred: Int32, policy: Uint64, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
                Uint64(policy).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0;\n"
            "@p ld.global.nc.L2::cache_hint.u32 $0, [$1], $3; }",
            "=r,l,r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_v2_u32_evict_first_pred(
    addr: Int64, pred: Int32, policy: Uint64, *, loc=None, ip=None
):
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
            Uint64(policy).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; mov.b32 $0, 0; mov.b32 $1, 0;\n"
        "@p ld.global.nc.L2::cache_hint.v2.u32 {$0, $1}, [$2], $4; }",
        "=r,=r,l,r,l",
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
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
def _a8_rot32_h2(xs, sw, lane: Int32, emit_t6_bias: cutlass.Constexpr):
    """Packed-FP16 quarter-row H128 + IMMA-order INT8 quantize (32 K elems/thread, 2 shuffles)."""
    w = [_h2_mul(xs[i], sw[i]) for i in range(16)]
    for bi in cutlass.range_constexpr(2):
        sgn = cutlass.select_(
            ((lane >> Int32(bi)) & Int32(1)) != Int32(0),
            Uint32(_A8_H2_NEG_ONE),
            Uint32(_A8_H2_ONE),
        )
        for i in cutlass.range_constexpr(16):
            w[i] = _h2_fma(w[i], sgn, cute.arch.shuffle_sync_bfly(w[i], offset=1 << bi))
    for i in cutlass.range_constexpr(16):
        w[i] = _h2_butterfly(w[i])
    for bi in cutlass.range_constexpr(4):
        b = 1 << bi
        for i in cutlass.range_constexpr(16):
            if cutlass.const_expr((i & b) == 0):
                lo = w[i]
                hi = w[i | b]
                w[i] = _h2_add(lo, hi)
                w[i | b] = _h2_sub(lo, hi)
    m = _b32_and(w[0], Uint32(_A8_H2_ABS_MASK))
    for i in cutlass.range_constexpr(1, 16):
        m = _h2_max(m, _b32_and(w[i], Uint32(_A8_H2_ABS_MASK)))
    m0, m1 = f16x2_to_f32x2(m)
    amax = fmax_f32(m0, m1)
    for bi in cutlass.range_constexpr(2):
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << bi))
    tiny = amax < Float32(_A8_TINY_AMAX)
    lift = cutlass.select_(tiny, Uint32(_A8_H2_LIFT), Uint32(_A8_H2_ONE))
    amax_l = amax * cutlass.select_(tiny, Float32(4096.0), Float32(1.0))
    unscale = cutlass.select_(
        tiny, Float32(_A8_ROT_UNSCALE / 4096.0), Float32(_A8_ROT_UNSCALE)
    )
    inv = fmin_f32(_rcp_approx_127(amax_l), Float32(_A8_INV_MAX))
    inv2 = pack_f32x2_to_f16x2(inv, inv)
    inv_r, _inv_hi = f16x2_to_f32x2(inv2)
    a_sc = _rcp_approx_div_f32(unscale, inv_r)
    q = []
    for ch in cutlass.range_constexpr(2):
        for t in cutlass.range_constexpr(4):
            q.append(
                _h2_pair_scale_to_s8x4(
                    _h2_mul(w[8 * ch + t], lift),
                    _h2_mul(w[8 * ch + t + 4], lift),
                    inv2,
                )
            )
    bias = Float32(0.0)
    if cutlass.const_expr(emit_t6_bias):
        s_sum = Int32(0)
        for i in cutlass.range_constexpr(8):
            s_sum = dp4a_s8_ones(q[i], s_sum)
        for bi in cutlass.range_constexpr(2):
            s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << bi)
        bias = -Float32(s_sum) * a_sc
    return q, a_sc, bias


@cute.jit
def _a8_rot16_h2(xs, sw, lane: Int32, emit_t6_bias: cutlass.Constexpr):
    """Packed-FP16 eighth-row H128 + IMMA-order INT8 quantize (16 K elems/thread, 8 regs)."""
    w = [_h2_mul(xs[i], sw[i]) for i in range(8)]
    for bi in cutlass.range_constexpr(3):
        sgn = cutlass.select_(
            ((lane >> Int32(bi)) & Int32(1)) != Int32(0),
            Uint32(_A8_H2_NEG_ONE),
            Uint32(_A8_H2_ONE),
        )
        for i in cutlass.range_constexpr(8):
            w[i] = _h2_fma(w[i], sgn, cute.arch.shuffle_sync_bfly(w[i], offset=1 << bi))
    for i in cutlass.range_constexpr(8):
        w[i] = _h2_butterfly(w[i])
    for bi in cutlass.range_constexpr(3):
        b = 1 << bi
        for i in cutlass.range_constexpr(8):
            if cutlass.const_expr((i & b) == 0):
                lo = w[i]
                hi = w[i | b]
                w[i] = _h2_add(lo, hi)
                w[i | b] = _h2_sub(lo, hi)
    m = _b32_and(w[0], Uint32(_A8_H2_ABS_MASK))
    for i in cutlass.range_constexpr(1, 8):
        m = _h2_max(m, _b32_and(w[i], Uint32(_A8_H2_ABS_MASK)))
    m0, m1 = f16x2_to_f32x2(m)
    amax = fmax_f32(m0, m1)
    for bi in cutlass.range_constexpr(3):
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << bi))
    tiny = amax < Float32(_A8_TINY_AMAX)
    lift = cutlass.select_(tiny, Uint32(_A8_H2_LIFT), Uint32(_A8_H2_ONE))
    amax_l = amax * cutlass.select_(tiny, Float32(4096.0), Float32(1.0))
    unscale = cutlass.select_(
        tiny, Float32(_A8_ROT_UNSCALE / 4096.0), Float32(_A8_ROT_UNSCALE)
    )
    inv = fmin_f32(_rcp_approx_127(amax_l), Float32(_A8_INV_MAX))
    inv2 = pack_f32x2_to_f16x2(inv, inv)
    inv_r, _inv_hi = f16x2_to_f32x2(inv2)
    a_sc = _rcp_approx_div_f32(unscale, inv_r)
    q = []
    for t in cutlass.range_constexpr(4):
        q.append(
            _h2_pair_scale_to_s8x4(
                _h2_mul(w[t], lift),
                _h2_mul(w[t + 4], lift),
                inv2,
            )
        )
    bias = Float32(0.0)
    if cutlass.const_expr(emit_t6_bias):
        s_sum = Int32(0)
        for i in cutlass.range_constexpr(4):
            s_sum = dp4a_s8_ones(q[i], s_sum)
        for bi in cutlass.range_constexpr(3):
            s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << bi)
        bias = -Float32(s_sum) * a_sc
    return q, a_sc, bias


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
    """Default hoisted INT8 prerotation policy for FITQ WS A8.

    SM120 (1.8 TB/s GDDR7, 188 SMs, 96 MiB L2) wins strongly by hoisting INT8
    prerotation into ``rotation_gate`` (aliasing ``rotation_up`` -> ``rotation_gate``,
    saving 128 MiB VRAM vs MUL1) and storing ``(a_sc, t6_bias)`` in the unused ``fc1``
    buffer (requiring ``4 * intermediate_size >= hidden_size // 8``).
    SM121 (GB10 unified memory) keeps ``ws_prerotate=False`` so ``BF16 X`` is
    streamed via double-buffered ``cp.async`` directly into in-tile ``_a8_rot16_h2``.
    ``broadcast_suh=True`` hoists an O(T) token pass on both architectures.
    """
    if 4 * int(intermediate_size) < int(hidden_size) // 8:
        return False
    if broadcast_suh:
        return True
    cc = _resolve_target_cc() if capability is None else capability
    return cc == (12, 0)


# ---------------------------------------------------------------------------
# Zero-SMEM, 2-stream 9-bit + FP32-scale TopK-Sum + H128 + SVH kernel
# ---------------------------------------------------------------------------


class FitqTopKSumA8Kernel:
    """Zero-SMEM, 2-stream TopK-sum over sector-aligned 9-bit + FP32-scale FC2 output.

    Each row of ``fc2`` (stride ``2 * hidden_size`` bytes) stores:
    - ``[0 .. hidden_size)``: high 8-bit signed bytes ``q >> 1`` (4 sectors/H128);
    - ``[hidden_size .. hidden_size + (hidden_size // 32) * 8)``: interleaved
      ``(q_lo_u32, sc_f32)`` = 8 bytes per 32-col group (exact 1 sector/H128!).
    Total = ``1.25 B/elem`` (exact ``5.0`` 32B sectors/H128, ``-37.5%`` traffic).
    """

    WARPS_PER_CTA = 4
    THREADS_PER_CTA = WARPS_PER_CTA * 32

    def __init__(
        self,
        *,
        topk: int,
        hidden_size: int,
        full_rotation_output_dtype: str = "bf16",
        use_expert_map: bool = True,
        broadcast_svh: bool = False,
    ):
        if hidden_size % 128:
            raise ValueError("FitqTopKSumA8Kernel requires hidden_size divisible by 128")
        self.topk = int(topk)
        self.hidden_size = int(hidden_size)
        self.full_rotation_output_bf16 = str(full_rotation_output_dtype) == "bf16"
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
        weight_num_experts: Int32,
        route_num_experts: Int32,
        active_m: Int32,
        stream: cuda.CUstream,
    ):
        fc2_flat = cute.make_tensor(fc2_ptr, layout=cute.make_layout((Int64(1),), stride=(1,)))
        output_flat = cute.make_tensor(
            output_ptr, layout=cute.make_layout((Int64(1),), stride=(1,))
        )
        topk_weights_flat = cute.make_tensor(
            topk_weights_ptr,
            layout=cute.make_layout((active_m.to(Int64) * Int64(self.topk),), stride=(1,)),
        )
        route_expert_ids_flat = cute.make_tensor(
            route_expert_ids_ptr,
            layout=cute.make_layout((active_m.to(Int64) * Int64(self.topk),), stride=(1,)),
        )
        expert_map_flat = cute.make_tensor(
            expert_map_ptr, layout=cute.make_layout((route_num_experts.to(Int64),), stride=(1,))
        )
        svh_flat = cute.make_tensor(svh_ptr, layout=cute.make_layout((Int64(1),), stride=(1,)))
        units = active_m * Int32(self.hidden_size // 128)
        grid = (units + Int32(self.WARPS_PER_CTA - 1)) // Int32(self.WARPS_PER_CTA)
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
        ).launch(grid=[grid, 1, 1], block=[self.THREADS_PER_CTA, 1, 1], stream=stream)

    @cute.kernel
    def kernel_a8(
        self,
        fc2_flat: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        route_expert_ids_flat: cute.Tensor,
        expert_map_flat: cute.Tensor,
        svh_flat: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        active_m: Int32,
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
            grp_idx = blk * Int32(4) + (lane >> Int32(3))
            lo_shift = Uint32((lane & Int32(7)) * Int32(4))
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
            meta_off_i64 = h_i64 + Int64(grp_idx) * Int64(8)
            policy = create_l2_evict_first_policy()
            rs = Float32(_RS_H128)

            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)

            # Software-pipelined 1-route-ahead prefetch hides DRAM latency behind H128!
            row0 = token * Int32(self.topk)
            raw0 = route_expert_ids_flat[row0].to(Int32)
            exp0 = raw0
            if cutlass.const_expr(self.use_expert_map):
                exp0 = Int32(-1)
                if raw0 >= Int32(0) and raw0 < route_num_experts:
                    exp0 = expert_map_flat[raw0].to(Int32)
            vld = (exp0 >= Int32(0) and exp0 < weight_num_experts).to(Int32)
            sexp = cutlass.select_(vld != Int32(0), exp0, Int32(0))
            s_addr = (
                svh_base + col0_i64 * Int64(2)
                if cutlass.const_expr(self.broadcast_svh)
                else svh_base + (Int64(sexp) * h_i64 + col0_i64) * Int64(2)
            )
            sp01, sp23 = _ld_global_nc_v2_u32_pred(s_addr, vld)
            rptr = fc2_base + Int64(row0) * row_stride_b
            q_hi = _ld_global_nc_u32_evict_first_pred(rptr + col0_i64, vld, policy)
            q_lo_u32, sc_u32 = _ld_global_nc_v2_u32_evict_first_pred(
                rptr + meta_off_i64, vld, policy
            )
            wt = Float32(0.0)
            if vld != Int32(0):
                wt = topk_weights_flat[row0].to(Float32)

            for route in cutlass.range_constexpr(self.topk):
                # Issue next route's DRAM reads BEFORE unpacking/H128 of current route!
                if cutlass.const_expr(route + 1 < self.topk):
                    n_row = token * Int32(self.topk) + Int32(route + 1)
                    n_raw = route_expert_ids_flat[n_row].to(Int32)
                    n_exp = n_raw
                    if cutlass.const_expr(self.use_expert_map):
                        n_exp = Int32(-1)
                        if n_raw >= Int32(0) and n_raw < route_num_experts:
                            n_exp = expert_map_flat[n_raw].to(Int32)
                    n_vld = (n_exp >= Int32(0) and n_exp < weight_num_experts).to(Int32)
                    n_sexp = cutlass.select_(n_vld != Int32(0), n_exp, Int32(0))
                    n_saddr = (
                        svh_base + col0_i64 * Int64(2)
                        if cutlass.const_expr(self.broadcast_svh)
                        else svh_base + (Int64(n_sexp) * h_i64 + col0_i64) * Int64(2)
                    )
                    n_sp01, n_sp23 = _ld_global_nc_v2_u32_pred(n_saddr, n_vld)
                    n_rptr = fc2_base + Int64(n_row) * row_stride_b
                    n_qhi = _ld_global_nc_u32_evict_first_pred(n_rptr + col0_i64, n_vld, policy)
                    n_qlo, n_sc = _ld_global_nc_v2_u32_evict_first_pred(
                        n_rptr + meta_off_i64, n_vld, policy
                    )
                    n_wt = Float32(0.0)
                    if n_vld != Int32(0):
                        n_wt = topk_weights_flat[n_row].to(Float32)

                sc = u32_as_f32(sc_u32)
                eff_sc = sc * (wt * rs)
                lo_4b = (q_lo_u32 >> lo_shift) & Uint32(0xF)
                v0, v1, v2, v3 = _s9x4_scaled_to_f32x4(q_hi, lo_4b, eff_sc)
                h0, h1, h2, h3 = _had128_quad_unscaled_branchless(
                    v0, v1, v2, v3, sg0, sg1, sg2, sg3, sg4
                )
                s0, s1 = f16x2_to_f32x2(sp01)
                s2, s3 = f16x2_to_f32x2(sp23)
                acc0 = acc0 + h0 * s0
                acc1 = acc1 + h1 * s1
                acc2 = acc2 + h2 * s2
                acc3 = acc3 + h3 * s3

                if cutlass.const_expr(route + 1 < self.topk):
                    sp01, sp23 = n_sp01, n_sp23
                    q_hi, q_lo_u32, sc_u32, wt = n_qhi, n_qlo, n_sc, n_wt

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
) -> W4A16TopKSumCompileResult:
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("top-k route expert ids must be int32 or int64")
    if full_rotation_output_dtype not in ("bf16", "fp32"):
        raise ValueError("full_rotation_output_dtype must be 'fp32' or 'bf16'")
    cache_key = (
        "fitq_topk_sum_a8",
        5,
        int(topk),
        int(hidden_size),
        str(full_rotation_output_dtype),
        str(route_ids_dtype),
        bool(use_expert_map),
        bool(broadcast_svh),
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
        compile_spec=KernelCompileSpec.from_key("moe.w4a16.fitq_topk_sum_a8", 5, cache_key),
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
# Dedicated FITQ WS A8 routed-MoE prefill kernel (Round 2 v3)
# ---------------------------------------------------------------------------


class FitqMixedTrellisWSA8Kernel(W4A16MixedTrellisKernel):
    """Warp-specialized FITQ INT8 (A8) routed-MoE prefill (SM120/SM121)."""

    WS_ABI_VERSION = 210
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
    ):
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
        # Prefer full N=256 whenever inter/hidden allow it.
        if tile_fc1 == 128 and inter % 256 == 0:
            tile_fc1 = 256
        if tile_fc1 == 256 and inter % 256 != 0:
            tile_fc1 = 128
        if tile_fc2 == 128 and hidden % 256 == 0:
            tile_fc2 = 256
        if tile_fc1 not in (128, 256) or inter % tile_fc1:
            raise ValueError("FC1 must hold whole 128/256-wide N tiles")
        if tile_fc2 not in (128, 256) or hidden % tile_fc2:
            raise ValueError("FC2 must hold whole 128/256-wide N tiles")

        self.ws_m = block
        self.ws_mb = block // 16
        self.ws_tiles = (tile_fc1, tile_fc2)
        self.ws_bits = (int(tier0.trellis_bits), int(tier1.trellis_bits))
        self.ws_max_bits = max(self.ws_bits)
        self.ws_has_t6 = 6 in self.ws_bits
        self.ws_fitq = True
        self.ws_a8 = True
        self.ws_wire = False
        self.row_addresses = False
        self.broadcast_suh = bool(d.broadcast_suh)
        # Keep ws_prerotate=False in MixedTrellisCompileResult so make_mixed_trellis_buffers
        # aliases rotation_up to rotation_gate (saves 128 MiB on SM120 vs MUL1/A16).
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
            if 4 * inter >= hidden // 8:
                self.ws_prerotate_a8 = True

        # Compact INT8 A slot: block * 128 B swizzled INT8 + block * 8 B (a_sc, t6_bias) float2.
        self.ws_a_payload_bytes = block * 128
        self.ws_a_slot_bytes = block * 136  # 8704 B for block=64 (128B aligned)
        self.ws_tile_slot = 4 * (_FITQ_TILE_HEADER_WORDS + block)

        def _build_layout(
            tile_n: int,
            *,
            gate_hi_bytes: int = 0,
            gate_lo_bytes: int = 0,
            gate_sc_bytes: int = 0,
            raw_ring_bytes: int = 0,
            fc2_meta_bytes: int = 0,
            want_a: tuple[int, ...] = (4, 3, 2),
        ):
            a_slot = self.ws_a_slot_bytes
            bc_slot = 4 * (tile_n // 16) * 32 * self.ws_max_bits
            fixed = (
                gate_hi_bytes
                + gate_lo_bytes
                + gate_sc_bytes
                + raw_ring_bytes
                + fc2_meta_bytes
                + _TILE_STAGES * (self.ws_tile_slot + 2 * _BARRIER_BYTES)
                + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            )
            budget = int(max_shared_mem) - 1024 - fixed
            chosen_a, chosen_bc = 0, 0
            for cand_a in want_a:
                rest = budget - cand_a * (a_slot + 2 * _BARRIER_BYTES)
                cand_bc = (
                    min(_MAX_BC_STAGES, rest // (bc_slot + 2 * _BARRIER_BYTES))
                    if rest > 0
                    else 0
                )
                if cand_bc >= 4 or (cand_a == want_a[-1] and cand_bc >= 2):
                    chosen_a, chosen_bc = cand_a, cand_bc
                    break
            if chosen_bc < 2:
                raise ValueError(
                    f"FitqMixedTrellisWSA8Kernel SMEM overflow: tile_n={tile_n} "
                    f"max_shared_mem={max_shared_mem} fixed={fixed}"
                )
            a_off = 0
            bc_off = a_off + chosen_a * a_slot
            raw_off = bc_off + chosen_bc * bc_slot
            gate_hi_off = raw_off + raw_ring_bytes
            gate_lo_off = gate_hi_off + gate_hi_bytes
            gate_sc_off = gate_lo_off + gate_lo_bytes
            fc2_meta_off = gate_sc_off + gate_sc_bytes
            tile_off = fc2_meta_off + fc2_meta_bytes
            bar_a_full = tile_off + _TILE_STAGES * self.ws_tile_slot
            bar_a_empty = bar_a_full + chosen_a * _BARRIER_BYTES
            bar_bc_full = bar_a_empty + chosen_a * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + chosen_bc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + chosen_bc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _TILE_STAGES * _BARRIER_BYTES
            claim_off = bar_t_empty + _TILE_STAGES * _BARRIER_BYTES
            smem_bytes = claim_off + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            return {
                "a_slot": a_slot,
                "a_stages": chosen_a,
                "bc_stages": chosen_bc,
                "bc_slot": bc_slot,
                "a_off": a_off,
                "bc_off": bc_off,
                "raw_off": raw_off,
                "gate_hi_off": gate_hi_off,
                "gate_lo_off": gate_lo_off,
                "gate_sc_off": gate_sc_off,
                "fc2_meta_off": fc2_meta_off,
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

        # FC1 paired N=tile_fc1 with compact per-32-col signed 10-bit + BF16-scale gate SMEM:
        # - gate_hi: block * tile_fc1 B (16384 B for 64x256)
        # - gate_lo: block * (tile_fc1 // 4) B (4096 B: 2 u32 per 32-col group)
        # - gate_sc: block * (tile_fc1 // 32) * 2 B (1024 B: bf16 per 32-col group, full FP32 exponent!)
        # - up_tmp : 4 * tile_fc1 * 2 B (2048 B -> ALL 8 consumer warps active in parallel!)
        # - SM120 (prerotate=True, raw=0): a_stages=3, bc_stages=4 (99672 B <= 100352 B)!
        # - SM121 (prerotate=False, raw=8192 B): a_stages=2, bc_stages=4 (99160 B <= 100352 B)!
        self._layout_fc1 = _build_layout(
            tile_fc1,
            gate_hi_bytes=block * tile_fc1,
            gate_lo_bytes=block * (tile_fc1 // 4),
            gate_sc_bytes=block * (tile_fc1 // 32) * 2,
            raw_ring_bytes=0 if self.ws_prerotate_a8 else _RAW_RING_BYTES,
            fc2_meta_bytes=4 * tile_fc1 * 2,
            want_a=(3, 2) if self.ws_prerotate_a8 else (2,),
        )
        # FC2 full-depth M=64, N=tile_fc2: 32-row interleaved (q_lo_u32, sc_f32) slab = 2048 B -> a=4, bc=5!
        fc2_meta_slab_bytes = min(32, block) * (tile_fc2 // 32) * 8
        self._layout_fc2 = _build_layout(
            tile_fc2,
            fc2_meta_bytes=fc2_meta_slab_bytes,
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
            self.WS_ABI_VERSION,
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
        )

    def _ws_set_phase(self, is_fc1: bool):
        tile_n = self.ws_tiles[0] if is_fc1 else self.ws_tiles[1]
        self.ws_n = tile_n
        self.ws_n16 = tile_n // 16
        self.ws_consumer_warps = tile_n // 32
        self.ws_consumer_threads = tile_n
        self.ws_consumer_slots = tile_n
        self.ws_threads = self.ws_consumer_slots + _PRODUCER_THREADS
        self.ws_setmaxnreg = self.ws_threads > 256
        lay = self._layout_fc1 if is_fc1 else self._layout_fc2
        self.ws_a_slot = lay["a_slot"]
        self.ws_a_stages = lay["a_stages"]
        self.ws_bc_stages = lay["bc_stages"]
        self.ws_bc_slot = lay["bc_slot"]
        self.ws_a_off = lay["a_off"]
        self.ws_bc_off = lay["bc_off"]
        self.ws_raw_off = lay["raw_off"]
        self.ws_gate_hi_off = lay["gate_hi_off"]
        self.ws_gate_lo_off = lay["gate_lo_off"]
        self.ws_gate_sc_off = lay["gate_sc_off"]
        self.ws_fc2_meta_off = lay["fc2_meta_off"]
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
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.ws_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words

    # ------------------------------------------------------------------
    # Hoisted packed-FP16 quarter-row INT8 prerotation (SM120 / bcast SUH)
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
        q_dst: Int64,
        meta_addr: Int64,
        stream_store: cutlass.Constexpr,
    ):
        """Quantize 128 unscaled H128 elems across one warp -> IMMA-order INT8 + (a_sc, t6_bias)."""
        amax = _fmax_abs_f32(_fmax_abs_f32(Float32(0.0), h0), h1)
        amax = _fmax_abs_f32(_fmax_abs_f32(amax, h2), h3)
        for st in cutlass.range_constexpr(5):
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << st))
        inv = _rcp_approx_127(amax)
        nat = f32x4_to_s8x4(h0, h1, h2, h3, inv)
        lo_w = cute.arch.shuffle_sync(nat, src_lane)
        hi_w = cute.arch.shuffle_sync(nat, src_lane + Int32(2))
        q_out = cutlass.select_(
            odd != Int32(0),
            prmt_b32(lo_w, hi_w, 0x7632),
            prmt_b32(lo_w, hi_w, 0x5410),
        )
        if cutlass.const_expr(stream_store):
            st_global_u32_l2hint(q_dst, q_out, create_l2_evict_first_policy())
        else:
            st_global_u32(q_dst, q_out)
        a_sc = amax * Float32(_RS_H128_DIV_127)
        t6_b = Float32(0.0)
        if cutlass.const_expr(self.ws_has_t6):
            s_sum = dp4a_s8_ones(nat, Int32(0))
            for st in cutlass.range_constexpr(5):
                s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << st)
            t6_b = -Float32(s_sum) * a_sc
        if lane == Int32(0):
            if cutlass.const_expr(stream_store):
                st_global_v2_u32_l2hint(
                    meta_addr, _f32_as_u32(a_sc), _f32_as_u32(t6_b), create_l2_evict_first_policy()
                )
            else:
                st_global_v2_u32(meta_addr, _f32_as_u32(a_sc), _f32_as_u32(t6_b))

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
        """O(T) packed-FP16 quarter-row H128 + 16B coalesced INT8 store (broadcast SUH)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        part = lane & Int32(3)
        quad_id = tid >> Int32(2)
        nblk = Int32(self.hidden_size // 128)
        unit = Int32(bidx) * Int32(64) + quad_id
        stride = Int32(gdim) * Int32(64)
        total = active_m * nblk
        h_i64 = Int64(self.hidden_size)
        meta_row_b = Int64(self.hidden_size // 8)
        meta_half_b = Int64(self.hidden_size // 16)
        x_base = get_ptr_as_int64(x_input, Int64(0))
        rot_base = get_ptr_as_int64(rot_out, Int64(0))
        meta_base = get_ptr_as_int64(meta_out, Int64(0))
        suh_bases = (get_ptr_as_int64(gate_suh, Int64(0)), get_ptr_as_int64(up_suh, Int64(0)))
        part_col = Int64(part * Int32(32))

        while unit < total:
            tok = unit // nblk
            kb = unit - tok * nblk
            blk_col = Int64(kb) * Int64(128) + part_col
            xh = []
            for i in cutlass.range_constexpr(4):
                x0, x1, x2, x3 = ld_global_nc_v4_u32(
                    x_base + (Int64(tok) * h_i64 + blk_col) * Int64(2) + Int64(16 * i)
                )
                xh.append(_h2_mul(cvt_bf16x2_to_f16x2(x0), Uint32(_A8_H2_PRESCALE)))
                xh.append(_h2_mul(cvt_bf16x2_to_f16x2(x1), Uint32(_A8_H2_PRESCALE)))
                xh.append(_h2_mul(cvt_bf16x2_to_f16x2(x2), Uint32(_A8_H2_PRESCALE)))
                xh.append(_h2_mul(cvt_bf16x2_to_f16x2(x3), Uint32(_A8_H2_PRESCALE)))
            row_rot = rot_base + Int64(tok) * (Int64(2) * h_i64)
            row_meta = meta_base + Int64(tok) * meta_row_b + Int64(kb) * Int64(8)
            for proj in cutlass.range_constexpr(2):
                sw = []
                for i in cutlass.range_constexpr(4):
                    s0, s1, s2, s3 = ld_global_nc_v4_u32(
                        suh_bases[proj] + blk_col * Int64(2) + Int64(16 * i)
                    )
                    sw.extend((s0, s1, s2, s3))
                q, a_sc, bias = _a8_rot32_h2(xh, sw, lane, self.ws_has_t6)
                out_ptr = row_rot + (Int64(0) if cutlass.const_expr(proj == 0) else h_i64) + blk_col
                for ch in cutlass.range_constexpr(2):
                    st_global_v4_u32(
                        out_ptr + Int64(16 * ch),
                        q[4 * ch], q[4 * ch + 1], q[4 * ch + 2], q[4 * ch + 3],
                    )
                if part == Int32(0):
                    m_ptr = row_meta + (Int64(0) if cutlass.const_expr(proj == 0) else meta_half_b)
                    st_global_v2_u32(m_ptr, _f32_as_u32(a_sc), _f32_as_u32(bias))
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
        """Token-major packed-FP16 quarter-row H128 + 16B coalesced INT8 store."""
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
        meta_row_b = Int64(self.hidden_size // 8)
        meta_half_b = Int64(self.hidden_size // 16)
        topk_i32 = Int32(self.top_k)
        topk_i64 = Int64(self.top_k)
        x_base = get_ptr_as_int64(x_input, Int64(0))
        rot_base = get_ptr_as_int64(rot_out, Int64(0))
        meta_base = get_ptr_as_int64(meta_out, Int64(0))
        suh_bases = (get_ptr_as_int64(gate_suh, Int64(0)), get_ptr_as_int64(up_suh, Int64(0)))
        part_col = Int64(part * Int32(32))
        route_passes = (self.top_k + 7) // 8

        while unit < total:
            tok = unit // nblk
            kb = unit - tok * nblk
            blk_col = Int64(kb) * Int64(128) + part_col
            xh = []
            for i in cutlass.range_constexpr(4):
                x0, x1, x2, x3 = ld_global_nc_v4_u32(
                    x_base + (Int64(tok) * h_i64 + blk_col) * Int64(2) + Int64(16 * i)
                )
                xh.append(_h2_mul(cvt_bf16x2_to_f16x2(x0), Uint32(_A8_H2_PRESCALE)))
                xh.append(_h2_mul(cvt_bf16x2_to_f16x2(x1), Uint32(_A8_H2_PRESCALE)))
                xh.append(_h2_mul(cvt_bf16x2_to_f16x2(x2), Uint32(_A8_H2_PRESCALE)))
                xh.append(_h2_mul(cvt_bf16x2_to_f16x2(x3), Uint32(_A8_H2_PRESCALE)))
            tok_route0 = Int64(tok) * topk_i64
            for rp in cutlass.range_constexpr(route_passes):
                r_off = Int32(8 * rp)
                my_exp = Int32(-1)
                r_lane = r_off + lane
                if lane < Int32(8) and r_lane < topk_i32:
                    g_exp = raw_topk_ids[Int64(tok) * topk_i64 + Int64(r_lane)].to(Int32)
                    if g_exp >= Int32(0) and g_exp < route_num_experts:
                        c_exp = global_to_combined[g_exp].to(Int32)
                        if c_exp >= Int32(0) and c_exp < total_experts:
                            my_exp = c_exp
                expert = cute.arch.shuffle_sync(my_exp, quad)
                ok = (expert >= Int32(0)).to(Int32)
                safe = cutlass.select_(ok != Int32(0), expert, Int32(0))
                route_id = tok_route0 + Int64(r_off + quad)
                row_rot = rot_base + route_id * (Int64(2) * h_i64)
                row_meta = meta_base + route_id * meta_row_b + Int64(kb) * Int64(8)
                for proj in cutlass.range_constexpr(2):
                    sw = []
                    for i in cutlass.range_constexpr(4):
                        s0, s1, s2, s3 = ld_global_nc_v4_u32(
                            suh_bases[proj]
                            + (Int64(safe) * h_i64 + blk_col) * Int64(2)
                            + Int64(16 * i)
                        )
                        sw.extend((s0, s1, s2, s3))
                    q, a_sc, bias = _a8_rot32_h2(xh, sw, lane, self.ws_has_t6)
                    if ok != Int32(0):
                        out_ptr = (
                            row_rot
                            + (Int64(0) if cutlass.const_expr(proj == 0) else h_i64)
                            + blk_col
                        )
                        for ch in cutlass.range_constexpr(2):
                            st_global_v4_u32(
                                out_ptr + Int64(16 * ch),
                                q[4 * ch], q[4 * ch + 1], q[4 * ch + 2], q[4 * ch + 3],
                            )
                        if part == Int32(0):
                            m_ptr = row_meta + (
                                Int64(0) if cutlass.const_expr(proj == 0) else meta_half_b
                            )
                            st_global_v2_u32(m_ptr, _f32_as_u32(a_sc), _f32_as_u32(bias))
            unit += stride

    # ------------------------------------------------------------------
    # Entry kernels: Paired N=256 (or 128) FC1+Act and full-depth 9-bit FC2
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
                cute.arch.warpgroup_reg_dealloc(_FITQ_PRODUCER_REGS)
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
                cute.arch.warpgroup_reg_alloc(_FITQ_CONSUMER_REGS)
            self._ws_consumer_a8(
                is_fc1, k_size, n_total, base, tid, c_out, intermediate_rotations
            )

    # ------------------------------------------------------------------
    # Tile scheduling (FC1: 1 paired claim = gate + up of N=256/128; FC2: N=256/128)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_proj_tier(
        self,
        combined: Int32,
        row: Int32,
        bound0: Int32,
        bound1: Int32,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
    ):
        tier = Int32(-1)
        local = Int32(0)
        if combined >= Int32(0) and combined < total_experts:
            descriptor = descriptor_map[Int64(row) * Int64(total_experts) + Int64(combined)].to(
                Int32
            )
            if descriptor >= Int32(0):
                d_tier = descriptor >> Int32(self.descriptor_bits)
                d_local = descriptor & Int32((1 << self.descriptor_bits) - 1)
                if d_tier == Int32(0) and d_local < bound0:
                    tier = Int32(0)
                    local = d_local
                if d_tier == Int32(1) and d_local < bound1:
                    tier = Int32(1)
                    local = d_local
        return tier, local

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
        if cutlass.const_expr(is_fc1):
            gt, gl = self._ws_proj_tier(
                combined, Int32(0), tier0_lo_experts, tier1_lo_experts, descriptor_map, total
            )
            ut, ul = self._ws_proj_tier(
                combined, Int32(1), tier0_hi_experts, tier1_hi_experts, descriptor_map, total
            )
            return rb, nt, combined, gt, gl, ut, ul
        else:
            dt, dl = self._ws_proj_tier(
                combined, Int32(2), tier0_lo_experts, tier1_lo_experts, descriptor_map, total
            )
            return rb, nt, combined, dt, dl, dt, dl

    @cute.jit
    def _ws_next_claim(
        self,
        is_fc1: cutlass.Constexpr,
        j: Int32,
        nclaimed: Int32,
        cta: Int32,
        grid: Int32,
        route_blocks: Int32,
        n_tiles: Int32,
        claim_base: Int32,
        counter_addr: Int64,
        ptid: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
    ):
        total_tiles = route_blocks * n_tiles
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
        t = total_tiles
        rb = Int32(0)
        nt = Int32(0)
        combined = Int32(0)
        gt = Int32(-1)
        gl = Int32(0)
        ut = Int32(-1)
        ul = Int32(0)
        if cutlass.const_expr(self.ws_dynamic):
            slot = claim_base + (j % Int32(_CLAIM_SLOTS)) * Int32(4)
            if j >= nclaimed:
                if ptid == Int32(0):
                    c = total_tiles
                    found = Int32(0)
                    raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                    while found == Int32(0):
                        if raw_k >= total_tiles:
                            c = total_tiles
                            found = Int32(1)
                        else:
                            raw_rb = raw_k // n_tiles
                            c_nt = raw_k - raw_rb * n_tiles
                            half_rb = raw_rb >> Int32(1)
                            c_rb = cutlass.select_(
                                (raw_rb & Int32(1)) == Int32(0),
                                half_rb,
                                route_blocks - Int32(1) - half_rb,
                            )
                            c_tile = c_rb * n_tiles + c_nt
                            _rb, _nt, _cb, cgt, _cgl, cut, _cul = self._ws_tile_meta(
                                is_fc1, c_tile, *meta
                            )
                            ok = (cgt >= Int32(0) and cut >= Int32(0)).to(Int32)
                            if ok != Int32(0):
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
                rb, nt, combined, gt, gl, ut, ul = self._ws_tile_meta(is_fc1, t, *meta)
        else:
            found = Int32(0)
            while found == Int32(0):
                t = cta + j * grid
                j += Int32(1)
                if t >= total_tiles:
                    t = total_tiles
                    found = Int32(1)
                else:
                    rb, nt, combined, gt, gl, ut, ul = self._ws_tile_meta(is_fc1, t, *meta)
                    if gt >= Int32(0) and ut >= Int32(0):
                        found = Int32(1)
        return j, nclaimed, t, rb, nt, combined, gt, gl, ut, ul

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
        proj: Int32,
        local: Int32,
        tier: Int32,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
    ):
        bits = Int32(self.ws_bits[0])
        wbase = get_ptr_as_int64(t0_w, Int64(0))
        gate_count = tier0_gate_experts
        if tier == Int32(1):
            bits = Int32(self.ws_bits[1])
            wbase = get_ptr_as_int64(t1_w, Int64(0))
            gate_count = tier1_gate_experts
        tile_u32 = Int64(8) * bits.to(Int64)
        row_bytes = Int32(self.ws_n16 * 32) * bits
        if cutlass.const_expr(is_fc1):
            half_n16 = Int64(n_total // 32)
            local_n16 = Int64(nt) * Int64(self.ws_n16)
            proj_expert_u32 = Int64(k_size // 16) * half_n16 * tile_u32
            plane_u32 = gate_count.to(Int64) * proj_expert_u32
            first_u32 = (
                Int64(proj) * plane_u32 + Int64(local) * proj_expert_u32 + local_n16 * tile_u32
            )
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
        last = Int32(1)
        e = block_expert_ids[rb].to(Int32)
        if cutlass.const_expr(self.ws_bidir_claim):
            half = (route_blocks + Int32(1)) >> Int32(1)
            if rb < half:
                if rb + Int32(1) < half:
                    if block_expert_ids[rb + Int32(1)].to(Int32) == e:
                        last = Int32(0)
            else:
                if rb - Int32(1) >= half:
                    if block_expert_ids[rb - Int32(1)].to(Int32) == e:
                        last = Int32(0)
        else:
            if rb + Int32(1) < route_blocks:
                if block_expert_ids[rb + Int32(1)].to(Int32) == e:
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
                    dst + Int32(q) * row_bytes, wrow0 + Int64(k16) * wstride, row_bytes, bar, policy
                )
        else:
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar(
                    dst + Int32(q) * row_bytes, wrow0 + Int64(k16) * wstride, row_bytes, bar
                )

    @cute.jit
    def _ws_fitq_row_scales_proj(
        self,
        is_fc1: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        table: cute.Tensor,
        local: Int32,
        nt: Int32,
        proj: cutlass.Constexpr,
    ) -> Int64:
        if cutlass.const_expr(is_fc1):
            half = Int64(n_total // 2)
            plane = Int64(cute.size(table)) // Int64(2)
            index = Int64(proj) * plane + Int64(local) * half + Int64(nt) * Int64(self.ws_n)
        else:
            index = Int64(local) * Int64(n_total) + Int64(nt) * Int64(self.ws_n)
        return get_ptr_as_int64(table, Int64(0)) + index * Int64(2)

    @cute.jit
    def _ws_publish_tile(
        self,
        base: Int32,
        ti: Int32,
        valid: Int32,
        rb: Int32,
        nt: Int32,
        gtier: Int32,
        utier: Int32,
        gscale: Float32,
        uscale: Float32,
        grs: Int64,
        urs: Int64,
        packed_route_indices: cute.Tensor,
        live: Int32,
        ptid: Int32,
        combined: Int32,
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
            st_shared_i32(hdr + Int32(12), gtier)
            st_shared_f32(hdr + Int32(16), gscale)
            st_shared_i32(hdr + Int32(20), (grs & Int64(0xFFFFFFFF)).to(Int32))
            st_shared_i32(hdr + Int32(24), (grs >> Int64(32)).to(Int32))
            st_shared_i32(hdr + Int32(28), combined)
            st_shared_i32(hdr + Int32(32), utier)
            st_shared_f32(hdr + Int32(36), uscale)
            st_shared_i32(hdr + Int32(40), (urs & Int64(0xFFFFFFFF)).to(Int32))
            st_shared_i32(hdr + Int32(44), (urs >> Int64(32)).to(Int32))
        if cutlass.const_expr(not is_end):
            if ptid < Int32(self.ws_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(ptid)].to(Int32)
                if idx >= live:
                    idx = Int32(-1)
                st_shared_i32(hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + ptid * Int32(4), idx)
        _mbar_arrive(base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES))

    # ------------------------------------------------------------------
    # Producer: Mode A (pre-quantized INT8 cp.async: SM120 FC1 & ALL FC2)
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
        proj: Int32,
        ptid: Int32,
        bar: Int32,
    ):
        a_dst = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        c = ptid & Int32(7)
        src_base = get_ptr_as_int64(a_src, Int64(0))
        row_stride_b = Int64(2 * k_size)
        proj_off = Int64(proj) * Int64(k_size) if cutlass.const_expr(is_fc1) else Int64(0)
        kb_off = proj_off + Int64(kblock) * Int64(128) + Int64(c) * Int64(16)
        for i in cutlass.range_constexpr(self.ws_m // 16):
            r = (ptid >> Int32(3)) + Int32(16 * i)
            row_id = rows[i]
            ok = (row_id >= Int32(0)).to(Int32)
            safe_r = cutlass.select_(ok != Int32(0), row_id, Int32(0))
            _cp_async16_zfill(
                a_dst + r * Int32(128) + ((c ^ r) & Int32(7)) * Int32(16),
                src_base + Int64(safe_r) * row_stride_b + kb_off,
                ok * Int32(16),
            )
        if ptid < Int32(self.ws_m):
            row_id = rows[self.ws_m // 16]
            ok = (row_id >= Int32(0)).to(Int32)
            safe_r = cutlass.select_(ok != Int32(0), row_id, Int32(0))
            if cutlass.const_expr(is_fc1):
                meta_base = get_ptr_as_int64(a_meta_src, Int64(0))
                meta_row_b = Int64(k_size // 8)
                meta_proj_off = Int64(proj) * Int64(k_size // 16)
                meta_src_addr = (
                    meta_base + Int64(safe_r) * meta_row_b + meta_proj_off + Int64(kblock) * Int64(8)
                )
            else:
                meta_src_addr = (
                    src_base
                    + Int64(safe_r) * row_stride_b
                    + Int64(k_size)
                    + Int64(kblock) * Int64(8)
                )
            _cp_async8_zfill(
                a_dst + Int32(self.ws_a_payload_bytes) + ptid * Int32(8),
                meta_src_addr,
                ok * Int32(8),
            )
        _cp_async_mbar_arrive_noinc(bar)

    # ------------------------------------------------------------------
    # Producer: Mode B (SM121 coalesced 16-row L2::128B cp.async + _a8_rot16_h2)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_load_toks_slab16(
        self,
        toks: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb: Int32,
        r_loc: Int32,
        live: Int32,
    ):
        for s in cutlass.range_constexpr(self.ws_mb):
            row = Int32(16 * s) + r_loc
            tok = Int32(-1)
            if row < Int32(self.ws_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(row)].to(Int32)
                if idx < live:
                    tok = idx // Int32(self.top_k)
            toks[s] = tok

    @cute.jit
    def _ws_cp_async_raw_slab16(
        self,
        raw_buf_addr: Int32,
        a_src_base: Int64,
        tok: Int32,
        kblock: Int32,
        r_loc: Int32,
        chunk: Int32,
    ):
        """100% coalesced 128B+128B L2::128B async copy of 16 rows x 128 BF16 (4096 B)."""
        ok = (tok >= Int32(0)).to(Int32)
        safe_tok = cutlass.select_(ok != Int32(0), tok, Int32(0))
        h_i64 = Int64(self.hidden_size)
        col0 = Int64(kblock) * Int64(128) + Int64(chunk * Int32(8))
        src0 = a_src_base + (Int64(safe_tok) * h_i64 + col0) * Int64(2)
        row_b = raw_buf_addr + r_loc * Int32(256)
        nbytes = ok * Int32(16)
        _cp_async16_zfill(row_b + ((chunk ^ r_loc) & Int32(7)) * Int32(16), src0, nbytes)
        _cp_async16_zfill(
            row_b + Int32(128) + (((chunk ^ r_loc) ^ Int32(1)) & Int32(7)) * Int32(16),
            src0 + Int64(128),
            nbytes,
        )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _ws_rot_raw_slab16(
        self,
        raw_buf_addr: Int32,
        a_dst: Int32,
        row: Int32,
        r_loc: Int32,
        chunk: Int32,
        lane: Int32,
        sw_p,
        tier0_u: Int32,
    ):
        """Zero-bank-conflict read 16 BF16 elems -> _a8_rot16_h2 -> 16B IMMA store into a_dst."""
        half = chunk >> Int32(2)
        c0 = (chunk & Int32(3)) << Int32(1)
        base_h = raw_buf_addr + r_loc * Int32(256) + half * Int32(128)
        swz_m = r_loc ^ half
        x0, x1, x2, x3 = ld_shared_v4_u32(base_h + ((c0 ^ swz_m) & Int32(7)) * Int32(16))
        x4, x5, x6, x7 = ld_shared_v4_u32(
            base_h + (((c0 + Int32(1)) ^ swz_m) & Int32(7)) * Int32(16)
        )
        xh = (
            cvt_bf16x2_to_f16x2(x0),
            cvt_bf16x2_to_f16x2(x1),
            cvt_bf16x2_to_f16x2(x2),
            cvt_bf16x2_to_f16x2(x3),
            cvt_bf16x2_to_f16x2(x4),
            cvt_bf16x2_to_f16x2(x5),
            cvt_bf16x2_to_f16x2(x6),
            cvt_bf16x2_to_f16x2(x7),
        )
        if tier0_u != Int32(0):
            q, a_sc, bias = _a8_rot16_h2(xh, sw_p, lane, bool(self.ws_bits[0] == 6))
            st_shared_v4_u32(
                a_dst + row * Int32(128) + ((chunk ^ row) & Int32(7)) * Int32(16),
                q[0], q[1], q[2], q[3],
            )
            if chunk == Int32(0):
                meta_addr = a_dst + Int32(self.ws_a_payload_bytes) + row * Int32(8)
                if cutlass.const_expr(self.ws_bits[0] == 6):
                    st_shared_v2_u32_a8(meta_addr, _f32_as_u32(a_sc), _f32_as_u32(bias))
                else:
                    st_shared_f32(meta_addr, a_sc)
        else:
            q, a_sc, bias = _a8_rot16_h2(xh, sw_p, lane, bool(self.ws_bits[1] == 6))
            st_shared_v4_u32(
                a_dst + row * Int32(128) + ((chunk ^ row) & Int32(7)) * Int32(16),
                q[0], q[1], q[2], q[3],
            )
            if chunk == Int32(0):
                meta_addr = a_dst + Int32(self.ws_a_payload_bytes) + row * Int32(8)
                if cutlass.const_expr(self.ws_bits[1] == 6):
                    st_shared_v2_u32_a8(meta_addr, _f32_as_u32(a_sc), _f32_as_u32(bias))
                else:
                    st_shared_f32(meta_addr, a_sc)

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
        n_tiles = Int32((n_total // 2) // self.ws_n if is_fc1 else n_total // self.ws_n)
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
        total_tiles = route_blocks * n_tiles
        live = active_m * Int32(self.top_k)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks_per_tile = Int32(k_size // 128)
        c_units = Int32(k_size // 64)
        n_projs = 2 if is_fc1 else 1
        meta = (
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
        counter_addr = get_ptr_as_int64(workspace, Int64(0))
        claim = (cta, grid, route_blocks, n_tiles, claim_base, counter_addr, ptid)
        nclaimed = Int32(0)

        # Weight cursor prologue (nc K64 units ahead across gate -> up -> next tile).
        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = self._ws_next_claim(
            is_fc1, Int32(0), nclaimed, *claim, *meta
        )
        cproj = Int32(0)
        cu = Int32(0)
        cwrow0 = Int64(0)
        cwstride = Int64(0)
        crow_bytes = Int32(0)
        clast = Int32(0)
        if ct < total_tiles and ptid == Int32(0):
            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt, t0_w, t1_w,
                tier0_lo_experts, tier1_lo_experts,
            )
            clast = self._ws_last_block(block_expert_ids, crb, route_blocks)

        bc_issued = Int32(0)
        for i in cutlass.range_constexpr(nc):
            if ct < total_tiles:
                if ptid == Int32(0):
                    self._ws_issue_bc(base, Int32(i), cu, cwrow0, cwstride, crow_bytes, clast)
                bc_issued += Int32(1)
                cu += Int32(1)
                if cu == c_units:
                    cu = Int32(0)
                    if cutlass.const_expr(is_fc1):
                        if cproj == Int32(0):
                            cproj = Int32(1)
                            if ptid == Int32(0):
                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut, t0_w, t1_w,
                                    tier0_lo_experts, tier1_lo_experts,
                                )
                        else:
                            cproj = Int32(0)
                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                            )
                            if ct < total_tiles and ptid == Int32(0):
                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt, t0_w, t1_w,
                                    tier0_lo_experts, tier1_lo_experts,
                                )
                                clast = self._ws_last_block(block_expert_ids, crb, route_blocks)
                    else:
                        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                            self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                        )
                        if ct < total_tiles and ptid == Int32(0):
                            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt, t0_w, t1_w,
                                tier0_lo_experts, tier1_lo_experts,
                            )
                            clast = self._ws_last_block(block_expert_ids, crb, route_blocks)

        use_direct_int8 = (not is_fc1) or self.ws_prerotate_a8
        t0_unit = self.tier0.fc1.fitq_output_unit if is_fc1 else self.tier0.fc2.fitq_output_unit
        t1_unit = self.tier1.fc1.fitq_output_unit if is_fc1 else self.tier1.fc2.fitq_output_unit

        if cutlass.const_expr(use_direct_int8):
            rows = cute.make_rmem_tensor((self.ws_m // 16 + 1,), Int32)
            ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            aproj = Int32(0)
            ab = Int32(0)
            prev_arb = Int32(-1)
            if at < total_tiles:
                self._ws_load_rows_int8(is_fc1, rows, packed_route_indices, arb, ptid, live)
                prev_arb = arb
            a_issued = Int32(0)
            for i in cutlass.range_constexpr(na):
                if at < total_tiles:
                    self._ws_issue_a_int8(
                        is_fc1, k_size, a_src, a_meta_src, rows, base, Int32(i), ab, aproj, ptid,
                        base + Int32(self.ws_bar_a_full + i * _BARRIER_BYTES),
                    )
                    a_issued += Int32(1)
                    ab += Int32(1)
                    if ab == blocks_per_tile:
                        ab = Int32(0)
                        if cutlass.const_expr(is_fc1):
                            if aproj == Int32(0):
                                aproj = Int32(1)
                            else:
                                aproj = Int32(0)
                                ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                    self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                                )
                                if at < total_tiles and arb != prev_arb:
                                    self._ws_load_rows_int8(
                                        is_fc1, rows, packed_route_indices, arb, ptid, live
                                    )
                                    prev_arb = arb
                        else:
                            ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                            )
                            if at < total_tiles and arb != prev_arb:
                                self._ws_load_rows_int8(
                                    is_fc1, rows, packed_route_indices, arb, ptid, live
                                )
                                prev_arb = arb

            jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            blk = Int32(0)
            ti = Int32(0)
            while dt < total_tiles:
                dvalid = Int32(0)
                if ptid < Int32(32):
                    dvalid = self._ws_valid_rows(packed_route_indices, drb, live, lane)
                gscale = cutlass.select_(dgt == Int32(1), Float32(t1_unit), Float32(t0_unit))
                uscale = cutlass.select_(dut == Int32(1), Float32(t1_unit), Float32(t0_unit))
                grs = Int64(0)
                urs = Int64(0)
                if ptid == Int32(0):
                    grs = cutlass.select_(
                        dgt == Int32(1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dgl, dnt, 0),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dgl, dnt, 0),
                    )
                    if cutlass.const_expr(is_fc1):
                        urs = cutlass.select_(
                            dut == Int32(1),
                            self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dul, dnt, 1),
                            self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dul, dnt, 1),
                        )
                self._ws_publish_tile(
                    base, ti, dvalid, drb, dnt, dgt, dut, gscale, uscale, grs, urs,
                    packed_route_indices, live, ptid, dcomb, False,
                )
                ti += Int32(1)
                for _p in cutlass.range_constexpr(n_projs):
                    b = Int32(0)
                    while b < blocks_per_tile:
                        if blk >= Int32(1):
                            if ct < total_tiles:
                                fill = bc_issued % Int32(nc)
                                if ptid == Int32(0):
                                    _mbar_wait(
                                        base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                        ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                    )
                                    self._ws_issue_bc(
                                        base, fill, cu, cwrow0, cwstride, crow_bytes, clast
                                    )
                                bc_issued += Int32(1)
                                cu += Int32(1)
                                if cu == c_units:
                                    cu = Int32(0)
                                    if cutlass.const_expr(is_fc1):
                                        if cproj == Int32(0):
                                            cproj = Int32(1)
                                            if ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                        else:
                                            cproj = Int32(0)
                                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                            )
                                            if ct < total_tiles and ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                                clast = self._ws_last_block(
                                                    block_expert_ids, crb, route_blocks
                                                )
                                    else:
                                        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                            self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                        )
                                        if ct < total_tiles and ptid == Int32(0):
                                            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                            )
                                            clast = self._ws_last_block(
                                                block_expert_ids, crb, route_blocks
                                            )
                            if at < total_tiles:
                                fill = a_issued % Int32(na)
                                _mbar_wait(
                                    base + Int32(self.ws_bar_a_empty) + fill * Int32(_BARRIER_BYTES),
                                    ((a_issued // Int32(na)) & Int32(1)) ^ Int32(1),
                                )
                                self._ws_issue_a_int8(
                                    is_fc1, k_size, a_src, a_meta_src, rows, base, fill, ab, aproj,
                                    ptid, base + Int32(self.ws_bar_a_full) + fill * Int32(_BARRIER_BYTES),
                                )
                                a_issued += Int32(1)
                                ab += Int32(1)
                                if ab == blocks_per_tile:
                                    ab = Int32(0)
                                    if cutlass.const_expr(is_fc1):
                                        if aproj == Int32(0):
                                            aproj = Int32(1)
                                        else:
                                            aproj = Int32(0)
                                            ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                                self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                                            )
                                            if at < total_tiles and arb != prev_arb:
                                                self._ws_load_rows_int8(
                                                    is_fc1, rows, packed_route_indices, arb, ptid, live
                                                )
                                                prev_arb = arb
                                    else:
                                        ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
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
                                    self._ws_issue_bc(
                                        base, fill, cu, cwrow0, cwstride, crow_bytes, clast
                                    )
                                bc_issued += Int32(1)
                                cu += Int32(1)
                                if cu == c_units:
                                    cu = Int32(0)
                                    if cutlass.const_expr(is_fc1):
                                        if cproj == Int32(0):
                                            cproj = Int32(1)
                                            if ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                        else:
                                            cproj = Int32(0)
                                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                            )
                                            if ct < total_tiles and ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                                clast = self._ws_last_block(
                                                    block_expert_ids, crb, route_blocks
                                                )
                                    else:
                                        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                            self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                        )
                                        if ct < total_tiles and ptid == Int32(0):
                                            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                            )
                                            clast = self._ws_last_block(
                                                block_expert_ids, crb, route_blocks
                                            )
                        blk += Int32(1)
                        b += Int32(1)
                jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                    is_fc1, jd, nclaimed, *claim, *meta
                )
        else:
            # Mode B (SM121): coalesced 128B+128B L2::128B double-buffered cp.async raw BF16
            # + _a8_rot16_h2 (prefetched prescaled suh, zero drain across gate->up)!
            a_src_base = get_ptr_as_int64(a_src, Int64(0))
            raw_base0 = base + Int32(self.ws_raw_off)
            raw_base1 = raw_base0 + Int32(_RAW_SLAB_BYTES)
            r_loc = ptid >> Int32(3)
            chunk = ptid & Int32(7)
            toks = cute.make_rmem_tensor((self.ws_mb,), Int32)
            jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            prev_drb = Int32(-1)
            prev_v = Int32(0)
            blk = Int32(0)
            ti = Int32(0)
            while _warp_all_i32((dt < total_tiles).to(Int32)) != Int32(0):
                if _warp_all_i32((drb != prev_drb).to(Int32)) != Int32(0):
                    prev_v = self._ws_valid_rows(packed_route_indices, drb, live, lane)
                    self._ws_load_toks_slab16(toks, packed_route_indices, drb, r_loc, live)
                    prev_drb = drb
                dvalid = prev_v
                gtier0_u = _warp_all_i32((dgt == Int32(0)).to(Int32))
                utier0_u = _warp_all_i32((dut == Int32(0)).to(Int32))
                gscale = cutlass.select_(dgt == Int32(1), Float32(t1_unit), Float32(t0_unit))
                uscale = cutlass.select_(dut == Int32(1), Float32(t1_unit), Float32(t0_unit))
                grs = Int64(0)
                urs = Int64(0)
                if ptid == Int32(0):
                    grs = cutlass.select_(
                        dgt == Int32(1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dgl, dnt, 0),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dgl, dnt, 0),
                    )
                    urs = cutlass.select_(
                        dut == Int32(1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dul, dnt, 1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dul, dnt, 1),
                    )
                self._ws_publish_tile(
                    base, ti, dvalid, drb, dnt, dgt, dut, gscale, uscale, grs, urs,
                    packed_route_indices, live, ptid, dcomb, False,
                )
                ti += Int32(1)
                suh_off = Int64(dcomb) * Int64(k_size) + Int64(chunk * Int32(16))
                gsuh_addr = get_ptr_as_int64(gate_suh, suh_off)
                usuh_addr = get_ptr_as_int64(up_suh, suh_off)
                # Prologue: prefetch slab 0 of kblock 0 AND gate_suh[0] before K-loop!
                self._ws_cp_async_raw_slab16(
                    raw_base0, a_src_base, toks[0], Int32(0), r_loc, chunk
                )
                cur_buf = Int32(0)
                s0, s1, s2, s3 = ld_global_nc_v4_u32(gsuh_addr)
                s4, s5, s6, s7 = ld_global_nc_v4_u32(gsuh_addr + Int64(16))

                for p_idx in cutlass.range_constexpr(2):
                    suh_base = gsuh_addr if cutlass.const_expr(p_idx == 0) else usuh_addr
                    ptier0_u = gtier0_u if cutlass.const_expr(p_idx == 0) else utier0_u
                    b = Int32(0)
                    while b < blocks_per_tile:
                        # Fold exact 0.125 prescale into suh ONCE per kblock (4x fewer HMUL2)!
                        sw_p = (
                            _h2_mul(s0, Uint32(_A8_H2_PRESCALE)),
                            _h2_mul(s1, Uint32(_A8_H2_PRESCALE)),
                            _h2_mul(s2, Uint32(_A8_H2_PRESCALE)),
                            _h2_mul(s3, Uint32(_A8_H2_PRESCALE)),
                            _h2_mul(s4, Uint32(_A8_H2_PRESCALE)),
                            _h2_mul(s5, Uint32(_A8_H2_PRESCALE)),
                            _h2_mul(s6, Uint32(_A8_H2_PRESCALE)),
                            _h2_mul(s7, Uint32(_A8_H2_PRESCALE)),
                        )
                        # Prefetch next kblock's suh (hidden behind mbar_wait + 4 slab rotations!).
                        ns0, ns1, ns2, ns3 = s0, s1, s2, s3
                        ns4, ns5, ns6, ns7 = s4, s5, s6, s7
                        if b + Int32(1) < blocks_per_tile:
                            nxt_addr = suh_base + Int64(b + Int32(1)) * Int64(256)
                            ns0, ns1, ns2, ns3 = ld_global_nc_v4_u32(nxt_addr)
                            ns4, ns5, ns6, ns7 = ld_global_nc_v4_u32(nxt_addr + Int64(16))
                        elif cutlass.const_expr(p_idx == 0):
                            ns0, ns1, ns2, ns3 = ld_global_nc_v4_u32(usuh_addr)
                            ns4, ns5, ns6, ns7 = ld_global_nc_v4_u32(usuh_addr + Int64(16))

                        a_slot = blk % Int32(na)
                        _mbar_wait(
                            base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES),
                            ((blk // Int32(na)) & Int32(1)) ^ Int32(1),
                        )
                        a_dst = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
                        for s in cutlass.range_constexpr(self.ws_mb):
                            if cutlass.const_expr(s == 0) or _warp_all_i32(
                                (Int32(16 * s) < dvalid).to(Int32)
                            ) != Int32(0):
                                next_buf_addr = cutlass.select_(
                                    cur_buf == Int32(0), raw_base1, raw_base0
                                )
                                cur_buf_addr = cutlass.select_(
                                    cur_buf == Int32(0), raw_base0, raw_base1
                                )
                                issued_next = Int32(0)
                                if cutlass.const_expr(s + 1 < self.ws_mb):
                                    if _warp_all_i32((Int32(16 * (s + 1)) < dvalid).to(Int32)) != Int32(0):
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[s + 1], b, r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                    elif b + Int32(1) < blocks_per_tile:
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], b + Int32(1), r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                    elif cutlass.const_expr(p_idx == 0):
                                        # Seamless gate->up prefetch (zero drain!)
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], Int32(0), r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                else:
                                    if b + Int32(1) < blocks_per_tile:
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], b + Int32(1), r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                    elif cutlass.const_expr(p_idx == 0):
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], Int32(0), r_loc, chunk
                                        )
                                        issued_next = Int32(1)

                                if issued_next != Int32(0):
                                    cute.arch.cp_async_wait_group(1)
                                else:
                                    cute.arch.cp_async_wait_group(0)
                                # Ensure all 8 threads of each row finished cp.async before reading!
                                cute.arch.sync_warp()
                                self._ws_rot_raw_slab16(
                                    cur_buf_addr, a_dst, Int32(16 * s) + r_loc,
                                    r_loc, chunk, lane, sw_p, ptier0_u,
                                )
                                cur_buf = cur_buf ^ Int32(1)

                        s0, s1, s2, s3 = ns0, ns1, ns2, ns3
                        s4, s5, s6, s7 = ns4, ns5, ns6, ns7
                        # Publish A-slot FIRST so consumer NEVER stalls on ptid==0 bc waits!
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
                                            base, fill, cu, cwrow0, cwstride, crow_bytes, clast
                                        )
                                    bc_issued += Int32(1)
                                    cu += Int32(1)
                                    if cu == c_units:
                                        cu = Int32(0)
                                        if cproj == Int32(0):
                                            cproj = Int32(1)
                                            if ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                        else:
                                            cproj = Int32(0)
                                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                            )
                                            if ct < total_tiles and ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                                clast = self._ws_last_block(
                                                    block_expert_ids, crb, route_blocks
                                                )
                        blk += Int32(1)
                        b += Int32(1)
                jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                    is_fc1, jd, nclaimed, *claim, *meta
                )

        # End sentinel
        self._ws_publish_tile(
            base, ti, Int32(-1), Int32(0), Int32(0), Int32(0), Int32(0), Float32(0.0), Float32(0.0),
            Int64(0), Int64(0), packed_route_indices, live, ptid, Int32(0), True,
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
        row_bytes = self.ws_n16 * tile_bytes
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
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
                            ic0, ic1, ic2, ic3 = (
                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                            )
                        bw0 = b0_q0 if cutlass.const_expr(h == 0) else b1_q0
                        bw1 = b0_q1 if cutlass.const_expr(h == 0) else b1_q1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            ic0, ic1, ic2, ic3,
                            a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                            bw0, bw1,
                        )
                        iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = d0, d1, d2, d3
                if cutlass.const_expr(ks == 1):
                    _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                    _mbar_wait(
                        base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                        ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                    )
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
                            ic0, ic1, ic2, ic3 = (
                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                            )
                        bw0 = b0_q0 if cutlass.const_expr(h == 0) else b1_q0
                        bw1 = b0_q1 if cutlass.const_expr(h == 0) else b1_q1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            ic0, ic1, ic2, ic3,
                            a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                            bw0, bw1,
                        )
                        iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = d0, d1, d2, d3

            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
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
    # Epilogues: (1) 10-bit Gate SMEM + Fused Act->INT8, (2) 9-bit+FP32 FC2
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_quad_pack_f16_a8(self, acc, fitq_sc, mb: cutlass.Constexpr, rh: cutlass.Constexpr, b0: Int32, b1: Int32):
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
    def _ws_store_gate_s10_a8(
        self, acc, tid: Int32, base: Int32, valid: Int32, scale: Float32, row_scales: Int64
    ):
        """Quantize gate[0..valid, 0..ws_n] into compact per-32-col signed 10-bit + FP32 SMEM."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        grps_per_row = self.ws_n // 32
        hi_base = base + Int32(self.ws_gate_hi_off) + cw * Int32(32) + Int32(8) * q
        lo_base = base + Int32(self.ws_gate_lo_off)
        sc_base_s = base + Int32(self.ws_gate_sc_off)

        fitq_sc = []
        sc_col = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = f16x2_to_f32x2(
                ld_global_nc_u32(row_scales + (sc_col + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )
            fitq_sc.append((rs0 * scale, rs1 * scale))

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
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
                    sc_u16, sc_f32 = _f32_to_bf16_ceil(amax * Float32(_INV_511))
                    inv = _rcp_approx_div_f32(Float32(0.999996), sc_f32)
                    p0, lo0 = _f32x4_to_s10x4(x[0], x[1], x[2], x[3], inv)
                    p1, lo1 = _f32x4_to_s10x4(x[4], x[5], x[6], x[7], inv)
                    # 2-stage byte-pair transpose for high int8 bytes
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
                    hi0 = prmt_b32(pa, pb, 0x5410)
                    hi1 = prmt_b32(pa, pb, 0x7632)
                    # 2-shuffle quad OR-reduce for 2-bit LSBs of cols 0..15 (lo0_w) and 16..31 (lo1_w)
                    qsh = Uint32(q * Int32(4))
                    lo0_w = lo0 << qsh
                    lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=1)
                    lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=2)
                    lo1_w = lo1 << qsh
                    lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=1)
                    lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=2)
                    if row < valid:
                        st_shared_v2_u32_a8(hi_base + row * Int32(self.ws_n), hi0, hi1)
                        if q == Int32(0):
                            g_idx = row * Int32(grps_per_row) + cw
                            st_shared_v2_u32_a8(lo_base + g_idx * Int32(8), lo0_w, lo1_w)
                            _st_shared_u16(sc_base_s + g_idx * Int32(2), sc_u16)

    @cute.jit
    def _ws_act_store_s10_a8(
        self,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: Float32,
        row_scales: Int64,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
    ):
        """Fuse 10-bit gate SMEM + register up -> SwiGLU/SiTU -> H128 -> IMMA-order INT8.

        Uses all consumer warps (8 warps for N=256 = 2 H128 halves x 4 rows simultaneously,
        4 warps for N=128 = 1 H128 half x 4 rows simultaneously). Reuses gate_hi_off as
        2048 B / 1024 B ping-pong scratch? No: gate rows are read BEFORE overwriting, so we
        use a tiny 2-stage slab transpose directly in gate_hi_off? Wait: NO, even safer:
        we read gate row ``r_full`` BEFORE overwriting ``up`` into a separate 8-row slab?
        WAIT: we can transpose ``up`` directly in ``gate_hi_off`` ONLY after reading gate, OR
        use 4-row slab in ``gate_hi``? No: if we overwrite row ``r`` of ``gate_hi`` with
        FP16 ``up``, FP16 is 2 B/elem while gate_hi is 1 B/elem (so 4 rows of FP16 = 8 rows
        of gate_hi)! We can safely process rows in REVERSE or use a 4-row staging window,
        WAIT — EVEN BETTER: ``raw_ring`` or ``up`` in-register?!
        In fact, ``up`` is ALREADY in registers of warps ``0..3`` (cols 0..127) and ``4..7``
        (cols 128..255)! And we have ``856 B``.. wait: we already have ``2216 B`` free SMEM
        on SM121 and ``1704 B`` free on SM120, OR we can transpose ``up`` directly using
        ``gate_hi_off`` AFTER unpacking ``gate``?! Wait: ``up`` is 256 cols x 2 B = 512 B/row!
        For 2 rows (``cw_in_half < 2``) = 1024 B, or for 4 rows = 2048 B!
        Even simpler: ``gate_hi`` for rows ``0..63`` is ALREADY read in order ``mb = 0, 1, 2, 3``:
        when processing ``mb`` (rows ``16*mb .. 16*mb + 15``), wait — at ``mb=0``, rows ``0..63``
        are still live in ``gate_hi``! We MUST NOT overwrite ``gate_hi`` of rows ``mb+1``!
        Instead, allocate ``up_tmp = 4 * tile_n * 2``? For ``N=256`` that's ``2048 B`` — check SMEM:
        SM121: ``98,136 + 2,048 = 100,184 B <= 100,352 B``!!
        SM120: ``98,648 + 2,048 = 100,696 B`` (344 B over for a=3; use ``2 * tile_n * 2 = 1024 B`` ->
        ``98,648 + 1,024 = 99,672 B <= 100,352 B`` -> fits BOTH SM120 (a=3, bc=4!) AND SM121 (a=2, bc=4!)!!).
        Wait: with ``2`` rows at a time in ``up_tmp`` (``1024 B`` = 2 rows x 256 FP16), 4 warps work
        at once (2 rows x 2 H128 halves) — OR with ``gate_hi`` + ``4`` rows (``2048 B``) on SM121
        and ``2`` rows (``1024 B``) on SM120 — OR wait: ``fc2_meta`` isn't used in FC1, AND in
        ``_ws_act_store_s10_a8``, once we pack ``up`` into ``up_tmp`` (`2 rows x tile_n FP16 = 1024 B`
        or `4 rows x tile_n FP16 = 2048 B` — let's check: for `N=256`, `2 rows x 256 FP16 = 1024 B`
        or **even better: `up` stored in `gate_hi`? NO, `1024 B` dedicated `up_tmp` is 100% race-free
        and fits BOTH `a=3, bc=4` on SM120 (`99,672 B`) AND `a=2, bc=4` on SM121 (`99,160 B`)!!**).
        """
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        row_in_8 = lane >> Int32(2)

        half_idx = cw >> Int32(2) if cutlass.const_expr(self.ws_n == 256) else Int32(0)
        w_in_half = cw & Int32(3)
        grps_per_row = self.ws_n // 32
        gate_grp = half_idx * Int32(4) + (lane >> Int32(3))
        gate_lo_sub = (lane >> Int32(2)) & Int32(1)
        gate_lo_sh = Uint32((lane & Int32(3)) * Int32(8))

        act_col0 = nt * Int32(self.ws_n) + half_idx * Int32(128) + lane * Int32(4)
        act_kb = nt * Int32(self.ws_n // 128) + half_idx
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
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        if cutlass.const_expr(self.driver.activation_is_situ):
            beta = Float32(SITU_DEFAULT_BETA)
            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
            inv_beta = Float32(1.0 / SITU_DEFAULT_BETA)

        act_base_ptr = get_ptr_as_int64(c_out, Int64(0))
        act_col0_i64 = Int64(act_col0)
        act_meta_off = isz_i64 + Int64(act_kb) * Int64(8)

        # up_tmp (stored at ws_fc2_meta_off in FC1 layout: 4 rows x ws_n x 2 B = 2048 B or 1024 B)
        # All 8 consumer warps (N=256) or 4 warps (N=128) execute in parallel (100% warp utilization!).
        up_tmp = base + Int32(self.ws_fc2_meta_off)
        up_st_col = cw * Int32(32) + Int32(8) * q
        up_st_base = up_tmp + up_st_col * Int32(2)
        up_row_bytes = self.ws_n * 2
        up_ld_addr = up_tmp + w_in_half * Int32(up_row_bytes) + half_idx * Int32(256) + lane * Int32(8)

        gate_hi_col = half_idx * Int32(128) + lane * Int32(4)
        gate_hi_base = base + Int32(self.ws_gate_hi_off) + gate_hi_col
        gate_lo_base = base + Int32(self.ws_gate_lo_off)
        gate_sc_base = base + Int32(self.ws_gate_sc_off)

        fitq_sc = []
        sc_col = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = f16x2_to_f32x2(
                ld_global_nc_u32(row_scales + (sc_col + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )
            fitq_sc.append((rs0 * scale, rs1 * scale))

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    w0, w1, w2, w3 = self._ws_quad_pack_f16_a8(acc, fitq_sc, mb, rh, b0, b1)
                    sub = Int32(0)
                    while sub < Int32(2):
                        slab_base = Int32(16 * mb + 8 * rh) + sub * Int32(4)
                        if _warp_all_i32((slab_base < valid).to(Int32)) != Int32(0):
                            sub_lo = sub * Int32(4)
                            if row_in_8 >= sub_lo and row_in_8 < sub_lo + Int32(4):
                                st_shared_v4_u32(
                                    up_st_base + (row_in_8 - sub_lo) * Int32(up_row_bytes),
                                    w0, w1, w2, w3,
                                )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                            r_full = slab_base + w_in_half
                            if _warp_all_i32((r_full < valid).to(Int32)) != Int32(0):
                                route = ld_shared_i32_relaxed(
                                    hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_full * Int32(4)
                                )
                                if _warp_all_i32((route >= Int32(0)).to(Int32)) != Int32(0):
                                    g_hi = ld_shared_u32(
                                        gate_hi_base + r_full * Int32(self.ws_n)
                                    )
                                    g_idx = r_full * Int32(grps_per_row) + gate_grp
                                    g_lo_w = ld_shared_u32(
                                        gate_lo_base + g_idx * Int32(8) + gate_lo_sub * Int32(4)
                                    )
                                    g_sc = _ld_shared_bf16_as_f32(gate_sc_base + g_idx * Int32(2))
                                    g_lo8 = (g_lo_w >> gate_lo_sh) & Uint32(0xFF)
                                    g0, g1, g2, g3 = _s10x4_scaled_to_f32x4(g_hi, g_lo8, g_sc)
                                    up01, up23 = ld_shared_v2_u32(up_ld_addr)
                                    u0, u1 = f16x2_to_f32x2(up01)
                                    u2, u3 = f16x2_to_f32x2(up23)
                                    gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                        self.driver._had128_quad_pair_branchless(
                                            g0, g1, g2, g3, u0, u1, u2, u3,
                                            sg0, sg1, sg2, sg3, sg4,
                                        )
                                    )
                                    svg0, svg1 = f16x2_to_f32x2(svg_01)
                                    svg2, svg3 = f16x2_to_f32x2(svg_23)
                                    svu0, svu1 = f16x2_to_f32x2(svu_01)
                                    svu2, svu3 = f16x2_to_f32x2(svu_23)
                                    sd0, sd1 = f16x2_to_f32x2(sd_01)
                                    sd2, sd3 = f16x2_to_f32x2(sd_23)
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
    def _ws_store_fc2_a8(
        self,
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
        """Sector-aligned per-32-col signed 9-bit + FP32-scale FC2 store (1.25 B/elem, 5.0 sectors/H128)."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        col = nt * Int32(self.ws_n) + cw * Int32(32) + Int32(8) * q
        col_i64 = Int64(col)
        h_i64 = Int64(n_total)
        meta_base_off = h_i64 + Int64(nt * Int32(self.ws_n // 32) * Int32(8))
        row_stride_b = Int64(2 * n_total)
        out_base = get_ptr_as_int64(c_out, Int64(0))
        grps_per_row = self.ws_n // 32
        meta_smem = base + Int32(self.ws_fc2_meta_off)
        policy = create_l2_evict_first_policy()

        fitq_sc = []
        sc_base = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = f16x2_to_f32x2(
                ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )
            fitq_sc.append((rs0 * scale, rs1 * scale))

        slab_mbs = min(2, self.ws_mb)
        n_slabs = (self.ws_mb + slab_mbs - 1) // slab_mbs
        flush_rows = slab_mbs * 16
        for mp in cutlass.range_constexpr(n_slabs):
            if cutlass.const_expr(mp == 0) or _warp_all_i32(
                (Int32(flush_rows * mp) < valid).to(Int32)
            ) != Int32(0):
                for m_in in cutlass.range_constexpr(slab_mbs):
                    mb = mp * slab_mbs + m_in
                    if cutlass.const_expr(mb < self.ws_mb):
                        if cutlass.const_expr(mb == 0) or _warp_all_i32(
                            (Int32(16 * mb) < valid).to(Int32)
                        ) != Int32(0):
                            for rh in cutlass.range_constexpr(2):
                                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                                ) != Int32(0):
                                    r_in_slab = Int32(16 * m_in + 8 * rh) + (lane >> Int32(2))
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
                                    inv = _rcp_approx_255(amax)
                                    p0, lo0 = _f32x4_to_s9x4(x[0], x[1], x[2], x[3], inv)
                                    p1, lo1 = _f32x4_to_s9x4(x[4], x[5], x[6], x[7], inv)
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
                                    hi0 = prmt_b32(pa, pb, 0x5410)
                                    hi1 = prmt_b32(pa, pb, 0x7632)
                                    lo_w = (lo0 | (lo1 << Uint32(16))) << Uint32(q * Int32(2))
                                    lo_w = lo_w | cute.arch.shuffle_sync_bfly(lo_w, offset=1)
                                    lo_w = lo_w | cute.arch.shuffle_sync_bfly(lo_w, offset=2)
                                    if row < valid:
                                        route = ld_shared_i32_relaxed(
                                            hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + row * Int32(4)
                                        )
                                        if route >= Int32(0):
                                            dst = out_base + Int64(route) * row_stride_b + col_i64
                                            if cutlass.const_expr(self.ws_stream_store):
                                                st_global_v2_u32_l2hint(dst, hi0, hi1, policy)
                                            else:
                                                st_global_v2_u32(dst, hi0, hi1)
                                        if q == Int32(0):
                                            g_slot = r_in_slab * Int32(grps_per_row) + cw
                                            st_shared_v2_u32_a8(
                                                meta_smem + g_slot * Int32(8),
                                                lo_w,
                                                _f32_as_u32(amax * Float32(_INV_255)),
                                            )

                # Coalesced 16-byte global stores of up to 32 rows in ONE wave (halves barriers!).
                if cutlass.const_expr(self.ws_n == 256):
                    _consumer_bar_sync()
                    if tid < Int32(flush_rows * 4):
                        s_r = tid >> Int32(2)
                        ch16 = tid & Int32(3)
                        r_loc = Int32(flush_rows * mp) + s_r
                        if r_loc < valid:
                            route = ld_shared_i32_relaxed(
                                hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_loc * Int32(4)
                            )
                            if route >= Int32(0):
                                v0, v1, v2, v3 = ld_shared_v4_u32(meta_smem + tid * Int32(16))
                                dst = (
                                    out_base
                                    + Int64(route) * row_stride_b
                                    + meta_base_off
                                    + Int64(ch16 * Int32(16))
                                )
                                if cutlass.const_expr(self.ws_stream_store):
                                    st_global_v4_u32_l2hint(dst, v0, v1, v2, v3, policy)
                                else:
                                    st_global_v4_u32(dst, v0, v1, v2, v3)
                    _consumer_bar_sync()
                else:
                    _consumer_bar_sync_128()
                    if tid < Int32(flush_rows * 2):
                        s_r = tid >> Int32(1)
                        ch16 = tid & Int32(1)
                        r_loc = Int32(flush_rows * mp) + s_r
                        if r_loc < valid:
                            route = ld_shared_i32_relaxed(
                                hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_loc * Int32(4)
                            )
                            if route >= Int32(0):
                                v0, v1, v2, v3 = ld_shared_v4_u32(meta_smem + tid * Int32(16))
                                dst = (
                                    out_base
                                    + Int64(route) * row_stride_b
                                    + meta_base_off
                                    + Int64(ch16 * Int32(16))
                                )
                                if cutlass.const_expr(self.ws_stream_store):
                                    st_global_v4_u32_l2hint(dst, v0, v1, v2, v3, policy)
                                else:
                                    st_global_v4_u32(dst, v0, v1, v2, v3)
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
    ):
        n_acc = self.ws_mb * 2 * 2 * 4
        iacc = [cute.make_rmem_tensor((1,), Uint32) for _ in range(n_acc)]
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
        step = Int32(0)
        blk = Int32(0)
        ti = Int32(0)
        done = Int32(0)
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
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)

                if cutlass.const_expr(is_fc1):
                    # Pass 0: Gate -> compact 10-bit + FP32 SMEM
                    gtier = ld_shared_i32_relaxed(hdr + Int32(12))
                    for i in cutlass.range_constexpr(n_acc):
                        acc[i][0] = Float32(0.0)
                    for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                        if occupied == Int32(active):
                            if gtier == Int32(0):
                                step, blk = self._ws_kloop_fitq_a8(
                                    0, active, k_size, acc, iacc, base, tid, step, blk
                                )
                            else:
                                step, blk = self._ws_kloop_fitq_a8(
                                    1, active, k_size, acc, iacc, base, tid, step, blk
                                )
                    valid = ld_shared_i32_relaxed(hdr)
                    gscale = ld_shared_f32(hdr + Int32(16))
                    lo_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                    hi_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                    grs = lo_grs | (hi_grs << Int64(32))
                    self._ws_store_gate_s10_a8(acc, tid, base, valid, gscale, grs)
                    if cutlass.const_expr(self.ws_n == 256):
                        _consumer_bar_sync()
                    else:
                        _consumer_bar_sync_128()

                    # Pass 1: Up -> fuse with 10-bit gate SMEM -> SwiGLU/SiTU -> H128 -> INT8
                    utier = ld_shared_i32_relaxed(hdr + Int32(32))
                    for i in cutlass.range_constexpr(n_acc):
                        acc[i][0] = Float32(0.0)
                    for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                        if occupied == Int32(active):
                            if utier == Int32(0):
                                step, blk = self._ws_kloop_fitq_a8(
                                    0, active, k_size, acc, iacc, base, tid, step, blk
                                )
                            else:
                                step, blk = self._ws_kloop_fitq_a8(
                                    1, active, k_size, acc, iacc, base, tid, step, blk
                                )
                    valid = ld_shared_i32_relaxed(hdr)
                    nt = ld_shared_i32_relaxed(hdr + Int32(8))
                    uscale = ld_shared_f32(hdr + Int32(36))
                    lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                    hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                    urs = lo_urs | (hi_urs << Int64(32))
                    self._ws_act_store_s10_a8(
                        acc, tid, base, hdr, nt, valid, uscale, urs,
                        c_out, intermediate_rotations,
                    )
                else:
                    dtier = ld_shared_i32_relaxed(hdr + Int32(12))
                    for i in cutlass.range_constexpr(n_acc):
                        acc[i][0] = Float32(0.0)
                    for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                        if occupied == Int32(active):
                            if dtier == Int32(0):
                                step, blk = self._ws_kloop_fitq_a8(
                                    0, active, k_size, acc, iacc, base, tid, step, blk
                                )
                            else:
                                step, blk = self._ws_kloop_fitq_a8(
                                    1, active, k_size, acc, iacc, base, tid, step, blk
                                )
                    valid = ld_shared_i32_relaxed(hdr)
                    nt = ld_shared_i32_relaxed(hdr + Int32(8))
                    dscale = ld_shared_f32(hdr + Int32(16))
                    lo_drs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                    hi_drs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                    drs = lo_drs | (hi_drs << Int64(32))
                    self._ws_store_fc2_a8(
                        n_total, acc, tid, base, hdr, nt, valid, dscale, c_out, drs,
                    )
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)
