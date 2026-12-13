"""Selected-position specialization of the CuTe paged-forward engine.

The engine supports direct BF16 output for large QSA prefills and FP32 split
partials for latency-sensitive small launches. Cache strides specialize the
compiled callable so both entries consume zero-copy per-layer views from an
interleaved BLHNC allocation without carrying layout arithmetic as runtime
state. Every page-scaled cache offset is widened to Int64 before multiplication.
"""

from __future__ import annotations

from collections.abc import Callable
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
from cutlass import (
    BFloat16,
    Float32,
    Float8E4M3FN,
    Int32,
    Int64,
    Uint8,
    Uint32,
    const_expr,
)
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warp, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import LayoutEnum

from b12x.attention._shared.gqa_bms_rht128 import rht_bms_head_strided32
from b12x.attention._shared.gqa_int_cache import (
    load_staged_int_group_scale_f16_bias,
    load_staged_int_group_scale_zp,
    stage_int_head_meta_async,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_SEAL_ROWS,
    gqa_bms_page_layout,
    is_bms_fmt,
    sealkv_i4_gqa_header_layout,
    shfl_idx_f32,
    u4x8_asym_f16_1024_fma_to_bf16x2x4,
    u8x8_asym_f16_1024_fma_to_bf16x2x4,
)
from b12x.attention._shared.contiguous import layout_utils
from b12x.attention._shared.contiguous.forward import (
    warp_mma_gemm,
)
from b12x.attention._shared.contiguous.softmax import Softmax
from b12x.attention._shared.cute.ops import fmax
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.compiler import run_compiled
from b12x._lib.compile_plan import compile_only_launches_enabled, program_keys, record_program
from b12x._lib.intrinsics import (
    atomic_add_shared_i32,
    bfloat2_to_float2_scaled,
    pack_f32x2_to_bfloat2,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_shared_f32,
    st_shared_v2_u32,
    st_shared_v4_u32,
    warp_reduce,
)
from b12x._lib.live_rows import exit_thread, load_live_rows
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils import current_cuda_stream, make_ptr

from ._selected_forward_config import HEAD_DIM as _HEAD_DIM
from ._selected_forward_config import MAX_SPLITS as _NUM_SPLITS
from ._selected_forward_config import SELECTION_WIDTH as _SELECTION_WIDTH


_THREADS = 128
_WARPS = _THREADS // 32
_MAX_SELECTED_FORWARD_SMEM_BYTES = 101_376
_LOG2_E = 1.4426950408889634
_LOCK = RLock()
_KERNEL_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_WARMED: dict[tuple[object, ...], Callable[..., None]] = {}
_MERGE_CACHE: dict[tuple[int, int, int, str], Callable[..., None]] = {}
_MERGE_WARMED: dict[tuple[int, int, int, str], Callable[..., None]] = {}


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


@dsl_user_op
def _exp2_approx(value: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pointer_as_int64(pointer, offset, *, loc=None, ip=None) -> Int64:
    element_pointer = pointer + offset
    return Int64(llvm.ptrtoint(T.i64(), element_pointer.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _cp_async_load_128b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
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
def _cp_async_load_32b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _vote_ballot_sync(predicate: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(predicate).ir_value(loc=loc, ip=ip)],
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
def _popc_u32(value: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(value).ir_value(loc=loc, ip=ip)],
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
def _match_any_sync_i64(value: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(value).ir_value(loc=loc, ip=ip)],
            "match.any.sync.b64 $0, $1, 0xffffffff;",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ctz_u32(value: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(value).ir_value(loc=loc, ip=ip)],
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
def _shfl_idx_i32(value: Int32, src_lane: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(value).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_f16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Read-only cache load of a 2B-aligned FP16 scalar widened to FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 raw; .reg .f16 h; ld.global.nc.u16 raw, [$1]; mov.b16 h, raw; cvt.f32.f16 $0, h; }",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _decode_sealkv_i4x8_to_f32x8(
    mu_word: Uint32,
    mu_scale: Float32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    """Decode 8 packed ``sealkv_i4`` nibbles via exact FP32 ``0x6400`` FMA into 8 FP32 bit words."""
    neg_1032_sc = Float32(-1032.0) * mu_scale
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [
            Uint32(mu_word).ir_value(loc=loc, ip=ip),
            Float32(mu_scale).ir_value(loc=loc, ip=ip),
            Float32(neg_1032_sc).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 mx, xlo, xhi, r0, r1, r2, r3;
            .reg .f16 h0, h1, h2, h3, h4, h5, h6, h7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            xor.b32 mx, $8, 0x88888888;
            and.b32 xlo, mx, 0x0F0F0F0F;
            shr.b32 xhi, mx, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            prmt.b32 r0, xlo, 0x00006400, 0x5150;
            prmt.b32 r1, xhi, 0x00006400, 0x5150;
            prmt.b32 r2, xlo, 0x00006400, 0x5352;
            prmt.b32 r3, xhi, 0x00006400, 0x5352;
            mov.b32 {h0, h2}, r0;
            mov.b32 {h1, h3}, r1;
            mov.b32 {h4, h6}, r2;
            mov.b32 {h5, h7}, r3;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            cvt.f32.f16 f4, h4;
            cvt.f32.f16 f5, h5;
            cvt.f32.f16 f6, h6;
            cvt.f32.f16 f7, h7;
            fma.rn.f32 f0, f0, $9, $10;
            fma.rn.f32 f1, f1, $9, $10;
            fma.rn.f32 f2, f2, $9, $10;
            fma.rn.f32 f3, f3, $9, $10;
            fma.rn.f32 f4, f4, $9, $10;
            fma.rn.f32 f5, f5, $9, $10;
            fma.rn.f32 f6, f6, $9, $10;
            fma.rn.f32 f7, f7, $9, $10;
            mov.b32 $0, f0;
            mov.b32 $1, f1;
            mov.b32 $2, f2;
            mov.b32 $3, f3;
            mov.b32 $4, f4;
            mov.b32 $5, f5;
            mov.b32 $6, f6;
            mov.b32 $7, f7;
        }
        """,
        "=r,=r,=r,=r,=r,=r,=r,=r,r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(8))


@dsl_user_op
def _u4x8_dq_f16x2_fma_add_f32_mu_to_bf16x2x4(
    word: Uint32,
    scale: Float32,
    neg_1024_zp_f16x2: Uint32,
    mu0: Uint32,
    mu1: Uint32,
    mu2: Uint32,
    mu3: Uint32,
    mu4: Uint32,
    mu5: Uint32,
    mu6: Uint32,
    mu7: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Exact RFC C1 single-rounding ``bf16(fma.rn(q - zp, s, mu_hat_f32))`` from pre-decoded FP32 means.

    ``add.rn.f16x2(0x6400 | q, 0xE400 | zp)`` computes ``(q - zp) in [-15, +15]`` exactly in FP16x2,
    then a single ``fma.rn.f32(Float32(q - zp), scale, mu_hat_f32)`` computes the exact RFC C1 sum
    with zero extra ``add.f32`` instructions. Exhaustively verified 0/2,649,920 bitwise mismatches
    against ``u4x8_asym_f16_1024_fma_mu_to_bf16x2x4``, ``unpack_gqa_bms_page_torch``, and K1 on open
    blocks (``mu_hat_f32 = +0.0f``) including zero and all FP16 subnormals.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Uint32(neg_1024_zp_f16x2).ir_value(loc=loc, ip=ip),
            Uint32(mu0).ir_value(loc=loc, ip=ip),
            Uint32(mu1).ir_value(loc=loc, ip=ip),
            Uint32(mu2).ir_value(loc=loc, ip=ip),
            Uint32(mu3).ir_value(loc=loc, ip=ip),
            Uint32(mu4).ir_value(loc=loc, ip=ip),
            Uint32(mu5).ir_value(loc=loc, ip=ip),
            Uint32(mu6).ir_value(loc=loc, ip=ip),
            Uint32(mu7).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, r0, r1;
            .reg .f16 h0, h1, h2, h3;
            .reg .f32 f0, f1, m0, m1;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;

            prmt.b32 r0, xlo, 0x00006400, 0x5150;
            prmt.b32 r1, xhi, 0x00006400, 0x5150;
            add.rn.f16x2 r0, r0, $6;
            add.rn.f16x2 r1, r1, $6;
            mov.b32 {h0, h2}, r0;
            mov.b32 {h1, h3}, r1;

            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mov.b32 m0, $7;
            mov.b32 m1, $8;
            fma.rn.f32 f0, f0, $5, m0;
            fma.rn.f32 f1, f1, $5, m1;
            cvt.rn.bf16x2.f32 $0, f1, f0;

            cvt.f32.f16 f0, h2;
            cvt.f32.f16 f1, h3;
            mov.b32 m0, $9;
            mov.b32 m1, $10;
            fma.rn.f32 f0, f0, $5, m0;
            fma.rn.f32 f1, f1, $5, m1;
            cvt.rn.bf16x2.f32 $1, f1, f0;

            prmt.b32 r0, xlo, 0x00006400, 0x5352;
            prmt.b32 r1, xhi, 0x00006400, 0x5352;
            add.rn.f16x2 r0, r0, $6;
            add.rn.f16x2 r1, r1, $6;
            mov.b32 {h0, h2}, r0;
            mov.b32 {h1, h3}, r1;

            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mov.b32 m0, $11;
            mov.b32 m1, $12;
            fma.rn.f32 f0, f0, $5, m0;
            fma.rn.f32 f1, f1, $5, m1;
            cvt.rn.bf16x2.f32 $2, f1, f0;

            cvt.f32.f16 f0, h2;
            cvt.f32.f16 f1, h3;
            mov.b32 m0, $13;
            mov.b32 m1, $14;
            fma.rn.f32 f0, f0, $5, m0;
            fma.rn.f32 f1, f1, $5, m1;
            cvt.rn.bf16x2.f32 $3, f1, f0;
        }
        """,
        "=r,=r,=r,=r,r,f,r,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _u4x8_dq_f16x2_fma_mu_to_bf16x2x4_lowreg(
    word: Uint32,
    scale: Float32,
    neg_1024_zp_f16x2: Uint32,
    mu_word: Uint32,
    mu_scale: Float32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Low-register pair-interleaved exact RFC C1 widen-FMA directly from packed ``sealkv_i4`` mean word."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Uint32(neg_1024_zp_f16x2).ir_value(loc=loc, ip=ip),
            Uint32(mu_word).ir_value(loc=loc, ip=ip),
            Float32(mu_scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, r0, r1, mx, mlo, mhi, m, u0, u1;
            .reg .f16 h0, h1, h2, h3;
            .reg .f32 f0, f1, qm0, qm1;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            xor.b32 mx, $7, 0x88888888;
            and.b32 mlo, mx, 0x0F0F0F0F;
            shr.b32 mhi, mx, 4;
            and.b32 mhi, mhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;

            prmt.b32 r0, xlo, 0x00006400, 0x5150;
            prmt.b32 r1, xhi, 0x00006400, 0x5150;
            add.rn.f16x2 r0, r0, $6;
            add.rn.f16x2 r1, r1, $6;
            mov.b32 {h0, h2}, r0;
            mov.b32 {h1, h3}, r1;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            fma.rn.f32 f0, f0, $5, 0f00000000;
            fma.rn.f32 f1, f1, $5, 0f00000000;
            prmt.b32 u0, mlo, m, 0x7440;
            prmt.b32 u1, mhi, m, 0x7440;
            mov.b32 qm0, u0;
            mov.b32 qm1, u1;
            sub.f32 qm0, qm0, 0f4B000008;
            sub.f32 qm1, qm1, 0f4B000008;
            fma.rn.f32 f0, qm0, $8, f0;
            fma.rn.f32 f1, qm1, $8, f1;
            cvt.rn.bf16x2.f32 $0, f1, f0;

            cvt.f32.f16 f0, h2;
            cvt.f32.f16 f1, h3;
            fma.rn.f32 f0, f0, $5, 0f00000000;
            fma.rn.f32 f1, f1, $5, 0f00000000;
            prmt.b32 u0, mlo, m, 0x7441;
            prmt.b32 u1, mhi, m, 0x7441;
            mov.b32 qm0, u0;
            mov.b32 qm1, u1;
            sub.f32 qm0, qm0, 0f4B000008;
            sub.f32 qm1, qm1, 0f4B000008;
            fma.rn.f32 f0, qm0, $8, f0;
            fma.rn.f32 f1, qm1, $8, f1;
            cvt.rn.bf16x2.f32 $1, f1, f0;

            prmt.b32 r0, xlo, 0x00006400, 0x5352;
            prmt.b32 r1, xhi, 0x00006400, 0x5352;
            add.rn.f16x2 r0, r0, $6;
            add.rn.f16x2 r1, r1, $6;
            mov.b32 {h0, h2}, r0;
            mov.b32 {h1, h3}, r1;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            fma.rn.f32 f0, f0, $5, 0f00000000;
            fma.rn.f32 f1, f1, $5, 0f00000000;
            prmt.b32 u0, mlo, m, 0x7442;
            prmt.b32 u1, mhi, m, 0x7442;
            mov.b32 qm0, u0;
            mov.b32 qm1, u1;
            sub.f32 qm0, qm0, 0f4B000008;
            sub.f32 qm1, qm1, 0f4B000008;
            fma.rn.f32 f0, qm0, $8, f0;
            fma.rn.f32 f1, qm1, $8, f1;
            cvt.rn.bf16x2.f32 $2, f1, f0;

            cvt.f32.f16 f0, h2;
            cvt.f32.f16 f1, h3;
            fma.rn.f32 f0, f0, $5, 0f00000000;
            fma.rn.f32 f1, f1, $5, 0f00000000;
            prmt.b32 u0, mlo, m, 0x7443;
            prmt.b32 u1, mhi, m, 0x7443;
            mov.b32 qm0, u0;
            mov.b32 qm1, u1;
            sub.f32 qm0, qm0, 0f4B000008;
            sub.f32 qm1, qm1, 0f4B000008;
            fma.rn.f32 f0, qm0, $8, f0;
            fma.rn.f32 f1, qm1, $8, f1;
            cvt.rn.bf16x2.f32 $3, f1, f0;
        }
        """,
        "=r,=r,=r,=r,r,f,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


class _SelectedPositionPagedForwardKernel:
    """Paged-forward entry over caller-selected logical K/V positions."""

    def __init__(
        self,
        *,
        q_heads: int,
        kv_heads: int,
        kv_is_fp8: bool,
        direct_output: bool,
        kv_warps: int,
        page_size: int,
        key_strides: tuple[int, int, int],
        value_strides: tuple[int, int, int],
        selection_width: int = _SELECTION_WIDTH,
        head_dim: int = _HEAD_DIM,
        selection_groups: int = 1,
        inline_scale_offsets: tuple[int, int] | None = None,
        int_layout=None,
        int_value_layout=None,
        implicit_row_tables: bool = False,
    ) -> None:
        self.q_heads = int(q_heads)
        self.selection_width = int(selection_width)
        self.head_dim = int(head_dim)
        self.selection_groups = int(selection_groups)
        if self.head_dim not in (192, 256):
            raise ValueError("selected-position head_dim must be 192 or 256")
        if self.selection_width <= 0:
            raise ValueError("selected-position capacity must be positive")
        self.kv_heads = int(kv_heads)
        if self.kv_heads <= 0 or self.q_heads <= 0 or self.q_heads % self.kv_heads:
            raise ValueError("query heads must be a positive multiple of KV heads")
        if self.selection_groups <= 0 or self.kv_heads % self.selection_groups:
            raise ValueError("selection groups must divide KV heads")
        self.heads_per_kv = self.q_heads // self.kv_heads
        self.kv_is_fp8 = bool(kv_is_fp8)
        self.int_layout = int_layout
        self.int_value_layout = int_value_layout
        self.async_fp8 = bool(self.kv_is_fp8 and self.int_layout is None and int(kv_warps) <= 2)
        self.async_kv = (not self.kv_is_fp8) or self.async_fp8
        self.k_is_bms = False
        self.v_is_bms = False
        self.k_hdr_layout = None
        self.v_hdr_layout = None
        self.k_hdr_plane = None
        self.v_hdr_plane = None
        self.k_hdr_plane_offset = 0
        self.v_hdr_plane_offset = 0
        self.shared_hdr_bases = False
        if int_layout is not None:
            planar = int_value_layout is not None
            value_layout = int_value_layout if planar else int_layout
            self.k_is_bms = is_bms_fmt(int_layout.k_fmt)
            self.v_is_bms = is_bms_fmt(value_layout.k_fmt if planar else int_layout.v_fmt)
            k_has_bms = self.k_is_bms or ((not planar) and self.v_is_bms)
            v_has_bms = self.v_is_bms if planar else k_has_bms
            if (k_has_bms or v_has_bms) and int(page_size) != KV_BMS_SEAL_ROWS:
                raise ValueError(
                    f"BMS integer selected KV requires page_size={KV_BMS_SEAL_ROWS}, got {page_size}"
                )
            k_page_stride = (
                gqa_bms_page_layout(int_layout, page_rows=page_size).page_stride_bytes
                if k_has_bms
                else page_size * int_layout.record_bytes
            )
            v_page_stride = (
                gqa_bms_page_layout(value_layout, page_rows=page_size).page_stride_bytes
                if v_has_bms
                else page_size * value_layout.record_bytes
            )
            if k_has_bms:
                self.k_hdr_layout = sealkv_i4_gqa_header_layout(int_layout)
            if v_has_bms:
                self.v_hdr_layout = (
                    sealkv_i4_gqa_header_layout(int_value_layout)
                    if planar
                    else self.k_hdr_layout
                )
            if self.k_is_bms:
                self.k_hdr_plane = self.k_hdr_layout.k_plane
                self.k_hdr_plane_offset = self.k_hdr_layout.k_header_offset
            if self.v_is_bms:
                self.v_hdr_plane = (
                    self.v_hdr_layout.k_plane if planar else self.v_hdr_layout.v_plane
                )
                self.v_hdr_plane_offset = (
                    self.v_hdr_layout.k_header_offset
                    if planar
                    else self.v_hdr_layout.v_header_offset
                )
            if (self.kv_is_fp8 or inline_scale_offsets is not None
                    or int_layout.kv_heads != kv_heads or int_layout.k_dim != head_dim
                    or int_layout.v_dim != (0 if planar else head_dim)
                    or value_layout.kv_heads != kv_heads
                    or value_layout.k_dim != head_dim
                    or (planar and value_layout.v_dim != 0)
                    or tuple(key_strides) != (k_page_stride, int_layout.record_bytes, 0)
                    or tuple(value_strides) != (v_page_stride, value_layout.record_bytes, 0)):
                raise ValueError("integer selected KV requires byte-record strides")
        elif int_value_layout is not None:
            raise ValueError("integer value layout requires integer key layout")
        self.inline_scale_offsets = inline_scale_offsets
        if inline_scale_offsets is not None and not self.kv_is_fp8:
            raise ValueError("inline descales require FP8 KV")
        self.direct_output = bool(direct_output)
        self.kv_warps = int(kv_warps)
        if self.kv_warps not in (1, 2, 4):
            raise ValueError(
                "selected-position paged forward requires 1, 2, or 4 KV warps"
            )
        self.tile_n = 16 * self.kv_warps
        self.tile_count = (self.selection_width + self.tile_n - 1) // self.tile_n
        self.page_size = int(page_size)
        if self.page_size <= 0:
            raise ValueError(
                "selected-position paged forward page_size must be positive"
            )
        self.key_page_stride, self.key_token_stride, self.key_head_stride = map(
            int, key_strides
        )
        (
            self.value_page_stride,
            self.value_token_stride,
            self.value_head_stride,
        ) = map(int, value_strides)
        self.shared_cache_strides = tuple(map(int, key_strides)) == tuple(
            map(int, value_strides)
        )
        self.shared_hdr_bases = (
            self.shared_cache_strides
            and (self.k_hdr_layout is not None)
            and (self.v_hdr_layout is not None)
            and (self.k_hdr_layout.header_bytes == self.v_hdr_layout.header_bytes)
        )
        self.implicit_row_tables = bool(implicit_row_tables)
        if self.implicit_row_tables and (self.head_dim != 256 or self.heads_per_kv != 8):
            raise ValueError("implicit_row_tables requires D256 and GQA8")
        if self.head_dim == 256 and 8 < self.heads_per_kv < 16:
            self.slot_m = 16
            self.qk_warps = 2
        else:
            self.slot_m = 16 if self.heads_per_kv <= 16 else 32
            self.qk_warps = 1 if self.heads_per_kv <= 16 else 2
        self.pv_warps = self.qk_warps * 4
        self.tile_m = self.qk_warps * 16
        self.rows_per_cta = self.tile_m // self.slot_m
        self.threads = self.pv_warps * 32
        self.base_stages = 3 if self.k_is_bms else 2
        # Per-plane FP32 pre-decode buffer (7 blocks = 7168 B D256 / 5376 B D192: covers 100% of
        # contig (<=3) and stride3 (<=7) 16-token BMS blocks in a tile). Overflow tiles (> 7 unique
        # blocks, e.g. stride17) overlay the same SMEM buffer with raw headers + FP32 scales at zero
        # extra SMEM cost.
        self.bms_f32_cap = 7
        self.bms_ovf_cap = min(
            self.tile_n,
            (self.bms_f32_cap * self.head_dim * 4) // (self.head_dim // 2 + 4),
        )
        self.bms_ovf_scale_off = self.bms_ovf_cap * (self.head_dim // 2)
        self._validate_static_smem_budget()

    def _int_payload_bytes(self) -> tuple[int, int]:
        """Return per-token key/value payload bytes per head for integer caches."""
        if self.int_layout is None:
            return 0, 0
        v_raw_layout = (
            self.int_value_layout if self.int_value_layout is not None else self.int_layout
        )
        k_bytes = self.int_layout.k_head_payload_bytes
        v_bytes = (
            v_raw_layout.k_head_payload_bytes
            if self.int_value_layout is not None
            else v_raw_layout.v_head_payload_bytes
        )
        return k_bytes, v_bytes

    def _kv_format_label(self) -> str:
        """Return a canonical format label for SMEM diagnostics."""
        if self.int_layout is None:
            return "fp8" if self.kv_is_fp8 else "bf16"
        k_fmt = self.int_layout.k_fmt
        v_fmt = (
            self.int_value_layout.k_fmt
            if self.int_value_layout is not None
            else self.int_layout.v_fmt
        )
        return k_fmt if k_fmt == v_fmt else f"{k_fmt}:{v_fmt}"

    def static_smem_bytes(self) -> int:
        """Compute exact static SMEM bytes allocated by ``kernel()``."""
        offset = 0

        def _alloc(nbytes: int, align: int = 1) -> None:
            nonlocal offset
            offset = ((offset + align - 1) // align) * align + nbytes

        _alloc(self.tile_m * self.head_dim * 2, 1024)
        _alloc(self.tile_n * self.head_dim * 2, 1024)
        _alloc(self.tile_n * self.head_dim * 2, 1024)
        _alloc(self.tile_m * self.tile_n * 2, 1024)
        _alloc(self.tile_m * 4, 16)
        _alloc(self.base_stages * self.tile_n * 8, 16)
        _alloc(self.base_stages * self.tile_n * 8, 16)
        _alloc(self.tile_count * 4, 4)
        _alloc(self.tile_count * 4, 4)
        _alloc(4, 4)
        if self.int_layout is not None:
            k_head_bytes, v_head_bytes = self._int_payload_bytes()
            _alloc(self.tile_n * k_head_bytes, 16)
            _alloc(self.tile_n * v_head_bytes, 16)
            _alloc(self.tile_n * 16, 16)
            _alloc(self.tile_n * 16, 16)
            if self.k_hdr_layout is not None:
                _alloc(self.base_stages * self.tile_n * 8, 16)
                _alloc(self.base_stages * self.tile_n, 16)
                _alloc(self.base_stages * 4, 4)
            if self.v_hdr_layout is not None and not self.shared_hdr_bases:
                _alloc(self.base_stages * self.tile_n * 8, 16)
                _alloc(self.base_stages * self.tile_n, 16)
                _alloc(self.base_stages * 4, 4)
            if self.k_is_bms:
                _alloc(self.bms_f32_cap * self.head_dim * 4, 16)
            if self.v_is_bms:
                _alloc(self.bms_f32_cap * self.head_dim * 4, 16)
        elif self.async_fp8:
            _alloc(self.tile_n * self.head_dim, 16)
            _alloc(self.tile_n * self.head_dim, 16)
            if self.inline_scale_offsets is not None:
                _alloc(self.tile_n * 4, 16)
                _alloc(self.tile_n * 4, 16)
        if self.rows_per_cta != 1:
            _alloc(self.pv_warps * 4, 16)
        return offset

    def _validate_static_smem_budget(self) -> None:
        smem_bytes = self.static_smem_bytes()
        if smem_bytes > _MAX_SELECTED_FORWARD_SMEM_BYTES:
            kv_format = self._kv_format_label()
            raise ValueError(
                f"selected-position paged forward requires {smem_bytes} B static SMEM "
                f"(exceeds {_MAX_SELECTED_FORWARD_SMEM_BYTES} B SM120/SM121 opt-in limit) "
                f"for head_dim={self.head_dim}, kv_format={kv_format!r}, "
                f"kv_warps={self.kv_warps}, tile_m={self.tile_m}, tile_n={self.tile_n}; "
                "use kv_warps=2"
            )

    def _tiled_mma_qk(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.qk_warps, 1, 1),
            permutation_mnk=(self.tile_m, self.tile_n, 16),
        )

    def _tiled_mma_pv(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.qk_warps, 4, 1),
            permutation_mnk=(self.tile_m, self.head_dim, 16),
        )

    @cute.jit
    def _descale_pair(self, pair: Uint32, scale: Float32) -> Uint32:
        low, high = bfloat2_to_float2_scaled(pair, scale)
        return pack_f32x2_to_bfloat2(low, high)

    @cute.jit
    def _load_fp8_vector_to_bf16_shared(
        self,
        source: cute.Pointer,
        source_base: Int64,
        destination: cute.Tensor,
        token: Int32,
        dimension_base: Int32,
        head: Int32,
        head_stride: cutlass.Constexpr,
        scale_offset: cutlass.Constexpr,
    ) -> None:
        x0 = Uint32(0)
        x1 = Uint32(0)
        x2 = Uint32(0)
        x3 = Uint32(0)
        if source_base >= Int64(0):
            x0, x1, x2, x3 = ld_global_nc_v4_u32(
                _pointer_as_int64(source, source_base + dimension_base.to(Int64))
            )
        y00, y01 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x0)
        y10, y11 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x1)
        y20, y21 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x2)
        y30, y31 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x3)
        if const_expr(self.inline_scale_offsets is not None):
            scale = Float32(1.0)
            if source_base >= Int64(0):
                address = (_pointer_as_int64(source, source_base)
                           - head.to(Int64) * Int64(head_stride)
                           + Int64(scale_offset) + head.to(Int64) * Int64(4))
                scale = cute.make_tensor(cute.make_ptr(Float32, address, cute.AddressSpace.gmem,
                                                      assumed_align=4), cute.make_layout((1,)))[0]
            y00 = self._descale_pair(y00, scale)
            y01 = self._descale_pair(y01, scale)
            y10 = self._descale_pair(y10, scale)
            y11 = self._descale_pair(y11, scale)
            y20 = self._descale_pair(y20, scale)
            y21 = self._descale_pair(y21, scale)
            y30 = self._descale_pair(y30, scale)
            y31 = self._descale_pair(y31, scale)
        destination0 = shared_ptr_to_u32(
            destination.iterator
            + cute.crd2idx((token, dimension_base), destination.layout)
        )
        destination1 = shared_ptr_to_u32(
            destination.iterator
            + cute.crd2idx(
                (token, dimension_base + Int32(8)),
                destination.layout,
            )
        )
        st_shared_v4_u32(destination0, y00, y01, y10, y11)
        st_shared_v4_u32(destination1, y20, y21, y30, y31)

    @cute.jit
    def _issue_fp8_async_copy(
        self,
        stage: Int32,
        kv_head: Int32,
        source: cute.Pointer,
        bases: cute.Tensor,
        raw_addr: Int32,
        meta_addr: Int32,
        thread: Int32,
        head_stride: cutlass.Constexpr,
        scale_offset: cutlass.Constexpr,
    ) -> None:
        vectors_per_row = self.head_dim // 16
        total_vectors = self.tile_n * vectors_per_row
        for vector_iter in cutlass.range_constexpr(
            (total_vectors + self.threads - 1) // self.threads
        ):
            linear_vector = thread + Int32(vector_iter * self.threads)
            if const_expr(total_vectors % self.threads == 0) or (linear_vector < Int32(total_vectors)):
                token = linear_vector // Int32(vectors_per_row)
                dimension_base = (linear_vector % Int32(vectors_per_row)) * Int32(16)
                base = Int64(bases[stage, token])
                valid = base >= Int64(0)
                safe_base = Int64(cutlass.select_(valid, base, Int64(0)))
                src_bytes = cutlass.select_(valid, Int32(16), Int32(0))
                _cp_async_load_128b_zfill(
                    raw_addr + linear_vector * Int32(16),
                    _pointer_as_int64(source, safe_base + dimension_base.to(Int64)),
                    src_bytes,
                )
        if const_expr(self.inline_scale_offsets is not None):
            if thread < Int32(self.tile_n):
                base = Int64(bases[stage, thread])
                valid = base >= Int64(0)
                safe_base = Int64(cutlass.select_(valid, base, Int64(0)))
                valid_scale_addr = (
                    _pointer_as_int64(source, safe_base)
                    - kv_head.to(Int64) * Int64(head_stride)
                    + Int64(scale_offset)
                    + kv_head.to(Int64) * Int64(4)
                )
                fallback_addr = _pointer_as_int64(source, Int64(0))
                scale_addr = Int64(cutlass.select_(valid, valid_scale_addr, fallback_addr))
                scale_bytes = cutlass.select_(valid, Int32(4), Int32(0))
                _cp_async_load_32b_zfill(
                    meta_addr + thread * Int32(4),
                    scale_addr,
                    scale_bytes,
                )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _widen_fp8_plane(
        self,
        raw_addr: Int32,
        meta_addr: Int32,
        destination: cute.Tensor,
        worker_tid: Int32,
        worker_threads: cutlass.Constexpr,
    ) -> None:
        vectors_per_row = self.head_dim // 16
        total_vectors = self.tile_n * vectors_per_row
        # Inline per-token FP32 K/V scales are folded post-QK-MMA and post-Softmax,
        # so widening is exact E4M3 -> BF16 with zero FP32 scale ALU or BF16 repacks.
        iters = (total_vectors + worker_threads - 1) // worker_threads
        for vector_iter in cutlass.range_constexpr(iters):
            linear_vector = worker_tid + Int32(vector_iter * worker_threads)
            if const_expr(total_vectors % worker_threads == 0) or (linear_vector < Int32(total_vectors)):
                token = linear_vector // Int32(vectors_per_row)
                dimension_base = (linear_vector % Int32(vectors_per_row)) * Int32(16)
                x0, x1, x2, x3 = ld_shared_v4_u32(raw_addr + linear_vector * Int32(16))
                y00, y01 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x0)
                y10, y11 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x1)
                y20, y21 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x2)
                y30, y31 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x3)
                destination0 = shared_ptr_to_u32(
                    destination.iterator
                    + cute.crd2idx((token, dimension_base), destination.layout)
                )
                destination1 = shared_ptr_to_u32(
                    destination.iterator
                    + cute.crd2idx((token, dimension_base + Int32(8)), destination.layout)
                )
                st_shared_v4_u32(destination0, y00, y01, y10, y11)
                st_shared_v4_u32(destination1, y20, y21, y30, y31)

    def _shared_layouts(
        self,
    ) -> tuple[
        cute.ComposedLayout,
        cute.ComposedLayout,
        cute.ComposedLayout,
        cute.ComposedLayout,
    ]:
        head_layout_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                BFloat16,
                self.head_dim,
            ),
            BFloat16,
        )
        probability_layout_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                BFloat16,
                self.tile_n,
            ),
            BFloat16,
        )
        query_layout = cute.tile_to_shape(
            head_layout_atom,
            (self.tile_m, self.head_dim),
            order=(0, 1),
        )
        key_layout = cute.tile_to_shape(
            head_layout_atom,
            (self.tile_n, self.head_dim),
            order=(0, 1),
        )
        value_layout = cute.tile_to_shape(
            head_layout_atom,
            (self.tile_n, self.head_dim),
            order=(0, 1),
        )
        probability_layout = cute.tile_to_shape(
            probability_layout_atom,
            (self.tile_m, self.tile_n),
            order=(0, 1),
        )
        return query_layout, key_layout, value_layout, probability_layout

    @cute.jit
    def _launch(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_descale: cute.Pointer,
        v_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        rht_v_signs: cute.Pointer | None = None,
    ) -> None:
        if const_expr(rht_v_signs is not None):
            if const_expr(
                (not self.direct_output)
                or (self.head_dim != 256)
                or (self.tile_n < self.tile_m)
            ):
                raise ValueError(
                    "fused RHT inverse in selected_positions requires direct_output=True, "
                    "head_dim=256, and tile_n >= tile_m"
                )
        query_layout, key_layout, value_layout, probability_layout = (
            self._shared_layouts()
        )
        tiled_mma_qk = self._tiled_mma_qk()
        tiled_mma_pv = self._tiled_mma_pv()
        row_groups = (
            rows
            if const_expr(self.rows_per_cta == 1)
            else (rows + Int32(self.rows_per_cta - 1))
            // Int32(self.rows_per_cta)
        )
        if const_expr(live_rows_ptr is None and rht_v_signs is None):
            self.kernel(
                query,
                key_cache,
                value_cache,
                k_descale,
                v_descale,
                block_table,
                request_ids,
                selected_positions,
                query_positions,
                partial_output,
                partial_lse,
                output,
                num_cache_pages,
                table_batch,
                table_width,
                softmax_scale,
                rows,
                splits,
                query_layout,
                key_layout,
                value_layout,
                probability_layout,
                tiled_mma_qk,
                tiled_mma_pv,
            ).launch(
                grid=(row_groups, self.kv_heads, splits),
                block=(self.threads, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
            )
        elif const_expr(rht_v_signs is None):
            self.kernel(
                query,
                key_cache,
                value_cache,
                k_descale,
                v_descale,
                block_table,
                request_ids,
                selected_positions,
                query_positions,
                partial_output,
                partial_lse,
                output,
                num_cache_pages,
                table_batch,
                table_width,
                softmax_scale,
                rows,
                splits,
                query_layout,
                key_layout,
                value_layout,
                probability_layout,
                tiled_mma_qk,
                tiled_mma_pv,
                live_rows_ptr,
            ).launch(
                grid=(row_groups, self.kv_heads, splits),
                block=(self.threads, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
            )
        elif const_expr(live_rows_ptr is None):
            self.kernel(
                query,
                key_cache,
                value_cache,
                k_descale,
                v_descale,
                block_table,
                request_ids,
                selected_positions,
                query_positions,
                partial_output,
                partial_lse,
                output,
                num_cache_pages,
                table_batch,
                table_width,
                softmax_scale,
                rows,
                splits,
                query_layout,
                key_layout,
                value_layout,
                probability_layout,
                tiled_mma_qk,
                tiled_mma_pv,
                rht_v_signs=rht_v_signs,
            ).launch(
                grid=(row_groups, self.kv_heads, splits),
                block=(self.threads, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
            )
        else:
            self.kernel(
                query,
                key_cache,
                value_cache,
                k_descale,
                v_descale,
                block_table,
                request_ids,
                selected_positions,
                query_positions,
                partial_output,
                partial_lse,
                output,
                num_cache_pages,
                table_batch,
                table_width,
                softmax_scale,
                rows,
                splits,
                query_layout,
                key_layout,
                value_layout,
                probability_layout,
                tiled_mma_qk,
                tiled_mma_pv,
                live_rows_ptr,
                rht_v_signs,
            ).launch(
                grid=(row_groups, self.kv_heads, splits),
                block=(self.threads, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
            )

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_descale: cute.Pointer,
        v_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self._launch(
            query,
            key_cache,
            value_cache,
            k_descale,
            v_descale,
            block_table,
            request_ids,
            selected_positions,
            query_positions,
            partial_output,
            partial_lse,
            output,
            num_cache_pages,
            table_batch,
            table_width,
            softmax_scale,
            rows,
            splits,
            stream,
        )

    @cute.jit
    def _resolve_selected_bases_warp(
        self,
        tile: Int32,
        stage: Int32,
        kv_head: Int32,
        position_base: Int64,
        table_row_base: Int64,
        request_valid,
        query_position: Int64,
        block_table: cute.Pointer,
        selected_positions: cute.Pointer,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor,
        key_hdr_bases,
        value_hdr_bases,
        key_tok_hdr_slot,
        value_tok_hdr_slot,
        key_hdr_num_uniq,
        value_hdr_num_uniq,
        num_cache_pages: Int64,
        table_width: Int64,
        lane: Int32,
    ) -> None:
        key_head_offset = kv_head.to(Int64) * Int64(self.key_head_stride)
        value_head_offset = kv_head.to(Int64) * Int64(self.value_head_stride)
        lane_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
        k_uniq_total = Int32(0)
        v_uniq_total = Int32(0)
        for col_iter in cutlass.range_constexpr((self.tile_n + 31) // 32):
            column = lane + Int32(col_iter * 32)
            key_base = Int64(-1)
            value_base = Int64(-1)
            key_hdr_base = Int64(-1)
            value_hdr_base = Int64(-1)
            if column < Int32(self.tile_n):
                selected_column = tile * Int32(self.tile_n) + column
                valid = request_valid & (selected_column < Int32(self.selection_width))
                logical_position = Int32(-1)
                if valid:
                    logical_position = Int32(
                        selected_positions[position_base + selected_column.to(Int64)]
                    )
                    valid = (logical_position >= Int32(0)) & (
                        logical_position.to(Int64) <= query_position
                    )

                physical_page = Int64(-1)
                page_offset = Int64(0)
                if valid:
                    logical_page = logical_position // Int32(self.page_size)
                    valid = logical_page.to(Int64) < table_width
                    if valid:
                        physical_page = block_table[
                            table_row_base + logical_page.to(Int64)
                        ].to(Int64)
                        valid = (physical_page >= Int64(0)) & (
                            physical_page < num_cache_pages
                        )
                        page_offset = (
                            logical_position - logical_page * Int32(self.page_size)
                        ).to(Int64)

                if valid:
                    key_page_base = physical_page * Int64(self.key_page_stride)
                    key_base = (
                        key_page_base
                        + page_offset * Int64(self.key_token_stride)
                        + key_head_offset
                    )
                    if const_expr(self.shared_cache_strides):
                        value_base = key_base
                    else:
                        value_base = (
                            physical_page * Int64(self.value_page_stride)
                            + page_offset * Int64(self.value_token_stride)
                            + value_head_offset
                        )
                    if const_expr(self.k_hdr_layout is not None):
                        key_hdr_base = (
                            key_page_base
                            + Int64(self.page_size * self.key_token_stride)
                            + (page_offset >> Int64(4))
                            * Int64(self.k_hdr_layout.header_bytes)
                        )
                    if const_expr(
                        (self.v_hdr_layout is not None) and (not self.shared_hdr_bases)
                    ):
                        value_hdr_base = (
                            physical_page * Int64(self.value_page_stride)
                            + Int64(self.page_size * self.value_token_stride)
                            + (page_offset >> Int64(4))
                            * Int64(self.v_hdr_layout.header_bytes)
                        )
                key_bases[stage, column] = key_base
                if const_expr(not self.shared_cache_strides):
                    value_bases[stage, column] = value_base
            if const_expr(self.k_hdr_layout is not None):
                same_mask = _match_any_sync_i64(key_hdr_base)
                leader = _ctz_u32(same_mask)
                is_uniq = (key_hdr_base >= Int64(0)) & (lane == leader)
                uniq_ballot = _vote_ballot_sync(Int32(is_uniq))
                my_slot = k_uniq_total + _popc_u32(uniq_ballot & lane_mask)
                if is_uniq:
                    key_hdr_bases[stage, my_slot] = key_hdr_base
                tok_slot = cutlass.select_(
                    key_hdr_base >= Int64(0),
                    _shfl_idx_i32(my_slot, leader),
                    Int32(255),
                )
                if column < Int32(self.tile_n):
                    key_tok_hdr_slot[stage, column] = Uint8(tok_slot)
                k_uniq_total = k_uniq_total + _popc_u32(uniq_ballot)
            if const_expr(
                (self.v_hdr_layout is not None) and (not self.shared_hdr_bases)
            ):
                same_mask_v = _match_any_sync_i64(value_hdr_base)
                leader_v = _ctz_u32(same_mask_v)
                is_uniq_v = (value_hdr_base >= Int64(0)) & (lane == leader_v)
                uniq_ballot_v = _vote_ballot_sync(Int32(is_uniq_v))
                my_slot_v = v_uniq_total + _popc_u32(uniq_ballot_v & lane_mask)
                if is_uniq_v:
                    value_hdr_bases[stage, my_slot_v] = value_hdr_base
                tok_slot_v = cutlass.select_(
                    value_hdr_base >= Int64(0),
                    _shfl_idx_i32(my_slot_v, leader_v),
                    Int32(255),
                )
                if column < Int32(self.tile_n):
                    value_tok_hdr_slot[stage, column] = Uint8(tok_slot_v)
                v_uniq_total = v_uniq_total + _popc_u32(uniq_ballot_v)
        if const_expr(self.k_hdr_layout is not None):
            if lane == Int32(0):
                key_hdr_num_uniq[stage] = k_uniq_total
        if const_expr(
            (self.v_hdr_layout is not None) and (not self.shared_hdr_bases)
        ):
            if lane == Int32(0):
                value_hdr_num_uniq[stage] = v_uniq_total

    @cute.jit
    def _issue_int_async_copy(
        self,
        stage: Int32,
        kv_head: Int32,
        cache: cute.Pointer,
        bases: cute.Tensor,
        raw_addr: Int32,
        meta_addr: Int32,
        thread: Int32,
        layout: cutlass.Constexpr,
        is_k: cutlass.Constexpr,
    ) -> None:
        """Stage raw K1 payload and 16B meta into SMEM via ``cp.async`` (BMS headers pre-decode on idle warps)."""
        payload_offset = layout.k_payload_offset if is_k else layout.v_payload_offset
        head_bytes = layout.k_head_payload_bytes if is_k else layout.v_head_payload_bytes
        vecs_per_row: cutlass.Constexpr = head_bytes // 16
        fallback_ptr = _pointer_as_int64(cache, Int64(0))
        total_vecs: cutlass.Constexpr = self.tile_n * vecs_per_row
        for vi in cutlass.range_constexpr((total_vecs + self.threads - 1) // self.threads):
            linear = thread + Int32(vi * self.threads)
            if const_expr(total_vecs % self.threads == 0) or (linear < Int32(total_vecs)):
                token = linear // Int32(vecs_per_row)
                vec = linear % Int32(vecs_per_row)
                offset = Int64(bases[stage, token])
                valid = offset >= Int64(0)
                src_ptr = cutlass.select_(
                    valid,
                    _pointer_as_int64(
                        cache,
                        offset
                        + Int64(payload_offset)
                        + kv_head.to(Int64) * Int64(head_bytes)
                        + Int64(vec * 16),
                    ),
                    fallback_ptr,
                )
                _cp_async_load_128b_zfill(
                    raw_addr + linear * Int32(16),
                    src_ptr,
                    cutlass.select_(valid, Int32(16), Int32(0)),
                )
        if thread < Int32(self.tile_n):
            offset = Int64(bases[stage, thread])
            rec = cutlass.select_(offset >= Int64(0), _pointer_as_int64(cache, offset), Int64(-1))
            stage_int_head_meta_async(
                rec,
                fallback_ptr,
                kv_head,
                meta_addr + thread * Int32(16),
                layout,
                is_k,
            )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _predecode_bms_hdrs_f32_warps(
        self,
        stage: Int32,
        kv_head: Int32,
        cache: cute.Pointer,
        hdr_bases,
        hdr_num_uniq,
        s_mu_f32_addr: Int32,
        tid: Int32,
        num_threads: cutlass.Constexpr,
        hdr_plane: cutlass.Constexpr,
        hdr_plane_offset: cutlass.Constexpr,
    ) -> None:
        """Pre-decode BMS headers into bank-free FP32 SMEM (or overlay raw headers on overflow tiles)."""
        num_uniq = cute.arch.make_warp_uniform(Int32(hdr_num_uniq[stage]))
        hdr_head_bytes: cutlass.Constexpr = hdr_plane.head_payload_bytes
        scale_head_off = (
            Int64(hdr_plane_offset + hdr_plane.scales_offset)
            + kv_head.to(Int64) * Int64(2)
        )
        raw_head_off = (
            Int64(hdr_plane_offset)
            + kv_head.to(Int64) * Int64(hdr_head_bytes)
        )
        if num_uniq <= Int32(self.bms_f32_cap):
            if const_expr(self.head_dim == 256):
                # 16 lanes/block: 16 consecutive lanes load 1 coalesced 128B line per block.
                blocks_per_iter: cutlass.Constexpr = num_threads // 16
                grp_u = tid >> Int32(4)
                col = tid & Int32(15)
                grp_leader = (tid & Int32(31)) & Int32(16)
                swiz = (col >> Int32(1)) & Int32(3)
                q0_off = (Int32(0) ^ swiz) * Int32(16)
                q1_off = (Int32(1) ^ swiz) * Int32(16)
                q2_off = (Int32(2) ^ swiz) * Int32(16)
                q3_off = (Int32(3) ^ swiz) * Int32(16)
                col_raw_off = raw_head_off + Int64(col * Int32(8))
                if num_uniq == Int32(0):
                    if grp_u == Int32(0):
                        z = Uint32(0)
                        dst_base = s_mu_f32_addr + col * Int32(64)
                        st_shared_v4_u32(dst_base, z, z, z, z)
                        st_shared_v4_u32(dst_base + Int32(16), z, z, z, z)
                        st_shared_v4_u32(dst_base + Int32(32), z, z, z, z)
                        st_shared_v4_u32(dst_base + Int32(48), z, z, z, z)
                else:
                    iters = (num_uniq + Int32(blocks_per_iter) - Int32(1)) // Int32(blocks_per_iter)
                    for ci in cutlass.range(iters, unroll=1):
                        u = ci * Int32(blocks_per_iter) + grp_u
                        blk_ok = u < num_uniq
                        sc_raw = Float32(0.0)
                        w0 = Uint32(0)
                        w1 = Uint32(0)
                        if blk_ok:
                            hdr_off = Int64(hdr_bases[stage, u])
                            if col == Int32(0):
                                sc_raw = _ld_global_nc_f16_to_f32(
                                    _pointer_as_int64(cache, hdr_off + scale_head_off)
                                )
                            w0, w1 = ld_global_nc_v2_u32(
                                _pointer_as_int64(cache, hdr_off + col_raw_off)
                            )
                        mu_sc = shfl_idx_f32(sc_raw, grp_leader)
                        if blk_ok:
                            dst_base = s_mu_f32_addr + u * Int32(self.head_dim * 4) + col * Int32(64)
                            if mu_sc != Float32(0.0):
                                f0, f1, f2, f3, f4, f5, f6, f7 = _decode_sealkv_i4x8_to_f32x8(w0, mu_sc)
                                st_shared_v4_u32(dst_base + q0_off, f0, f1, f2, f3)
                                st_shared_v4_u32(dst_base + q1_off, f4, f5, f6, f7)
                                f0, f1, f2, f3, f4, f5, f6, f7 = _decode_sealkv_i4x8_to_f32x8(w1, mu_sc)
                                st_shared_v4_u32(dst_base + q2_off, f0, f1, f2, f3)
                                st_shared_v4_u32(dst_base + q3_off, f4, f5, f6, f7)
                            else:
                                z = Uint32(0)
                                st_shared_v4_u32(dst_base, z, z, z, z)
                                st_shared_v4_u32(dst_base + Int32(16), z, z, z, z)
                                st_shared_v4_u32(dst_base + Int32(32), z, z, z, z)
                                st_shared_v4_u32(dst_base + Int32(48), z, z, z, z)
            else:
                # D192: 4 lanes/block = 8 blocks/warp -> single pass covers all bms_f32_cap=7 blocks.
                # Issue scale + all 3 raw header loads in parallel (1 global round-trip), then decode
                # via a compact rolled loop over the already-loaded registers to keep code < 64 KB I-cache.
                grp_u = tid >> Int32(2)
                col = tid & Int32(3)
                grp_leader = (tid & Int32(31)) & Int32(28)
                c0 = col * Int32(3)
                if num_uniq == Int32(0):
                    if grp_u == Int32(0):
                        z = Uint32(0)
                        dst0 = s_mu_f32_addr + c0 * Int32(64)
                        for si in cutlass.range(12, unroll=1):
                            st_shared_v4_u32(dst0 + si * Int32(16), z, z, z, z)
                else:
                    blk_ok = grp_u < num_uniq
                    sc_raw = Float32(0.0)
                    w0, w1 = Uint32(0), Uint32(0)
                    w2, w3 = Uint32(0), Uint32(0)
                    w4, w5 = Uint32(0), Uint32(0)
                    if blk_ok:
                        hdr_off = Int64(hdr_bases[stage, grp_u])
                        if col == Int32(0):
                            sc_raw = _ld_global_nc_f16_to_f32(
                                _pointer_as_int64(cache, hdr_off + scale_head_off)
                            )
                        base_ptr = _pointer_as_int64(
                            cache, hdr_off + raw_head_off + Int64(col * Int32(24))
                        )
                        w0, w1 = ld_global_nc_v2_u32(base_ptr)
                        w2, w3 = ld_global_nc_v2_u32(base_ptr + Int64(8))
                        w4, w5 = ld_global_nc_v2_u32(base_ptr + Int64(16))
                    mu_sc = shfl_idx_f32(sc_raw, grp_leader)
                    if blk_ok:
                        dst_row = s_mu_f32_addr + grp_u * Int32(self.head_dim * 4)
                        if mu_sc != Float32(0.0):
                            for j in cutlass.range(3, unroll=1):
                                wa = cutlass.select_(
                                    j == Int32(0),
                                    w0,
                                    cutlass.select_(j == Int32(1), w2, w4),
                                )
                                wb = cutlass.select_(
                                    j == Int32(0),
                                    w1,
                                    cutlass.select_(j == Int32(1), w3, w5),
                                )
                                cj = c0 + j
                                swiz = (cj >> Int32(1)) & Int32(3)
                                dst_j = dst_row + cj * Int32(64)
                                f0, f1, f2, f3, f4, f5, f6, f7 = _decode_sealkv_i4x8_to_f32x8(wa, mu_sc)
                                st_shared_v4_u32(dst_j + ((Int32(0) ^ swiz) * Int32(16)), f0, f1, f2, f3)
                                st_shared_v4_u32(dst_j + ((Int32(1) ^ swiz) * Int32(16)), f4, f5, f6, f7)
                                f0, f1, f2, f3, f4, f5, f6, f7 = _decode_sealkv_i4x8_to_f32x8(wb, mu_sc)
                                st_shared_v4_u32(dst_j + ((Int32(2) ^ swiz) * Int32(16)), f0, f1, f2, f3)
                                st_shared_v4_u32(dst_j + ((Int32(3) ^ swiz) * Int32(16)), f4, f5, f6, f7)
                        else:
                            z = Uint32(0)
                            dst0 = dst_row + c0 * Int32(64)
                            for si in cutlass.range(12, unroll=1):
                                st_shared_v4_u32(dst0 + si * Int32(16), z, z, z, z)
        else:
            # Overflow tile (num_uniq > bms_f32_cap, e.g. stride17): overlay raw headers + FP32 scales
            # directly inside s_mu_f32_addr at zero extra SMEM cost.
            ovf_n = cutlass.select_(
                num_uniq < Int32(self.bms_ovf_cap),
                num_uniq,
                Int32(self.bms_ovf_cap),
            )
            sc_iters = (ovf_n + Int32(num_threads) - Int32(1)) // Int32(num_threads)
            for si in cutlass.range(sc_iters, unroll=1):
                u_s = si * Int32(num_threads) + tid
                if u_s < ovf_n:
                    hdr_off_s = Int64(hdr_bases[stage, u_s])
                    st_shared_f32(
                        s_mu_f32_addr + Int32(self.bms_ovf_scale_off) + u_s * Int32(4),
                        _ld_global_nc_f16_to_f32(_pointer_as_int64(cache, hdr_off_s + scale_head_off)),
                    )
            if const_expr(self.head_dim == 256):
                total_vecs = ovf_n << Int32(3)
                ovf_iters = (total_vecs + Int32(num_threads) - Int32(1)) // Int32(num_threads)
                for oi in cutlass.range(ovf_iters, unroll=1):
                    vec_idx = oi * Int32(num_threads) + tid
                    if vec_idx < total_vecs:
                        u_ovf = vec_idx >> Int32(3)
                        v_ovf = vec_idx & Int32(7)
                        hdr_off_o = Int64(hdr_bases[stage, u_ovf])
                        ow0, ow1, ow2, ow3 = ld_global_nc_v4_u32(
                            _pointer_as_int64(
                                cache, hdr_off_o + raw_head_off + Int64(v_ovf * Int32(16))
                            )
                        )
                        st_shared_v4_u32(s_mu_f32_addr + vec_idx * Int32(16), ow0, ow1, ow2, ow3)
            else:
                total_vecs = ovf_n * Int32(12)
                ovf_iters = (total_vecs + Int32(num_threads) - Int32(1)) // Int32(num_threads)
                for oi in cutlass.range(ovf_iters, unroll=1):
                    vec_idx = oi * Int32(num_threads) + tid
                    if vec_idx < total_vecs:
                        u_ovf = vec_idx // Int32(12)
                        v_ovf = vec_idx - u_ovf * Int32(12)
                        hdr_off_o = Int64(hdr_bases[stage, u_ovf])
                        ow0, ow1 = ld_global_nc_v2_u32(
                            _pointer_as_int64(
                                cache, hdr_off_o + raw_head_off + Int64(v_ovf * Int32(8))
                            )
                        )
                        st_shared_v2_u32(s_mu_f32_addr + vec_idx * Int32(8), ow0, ow1)

    @cute.jit
    def _widen_int_plane(
        self,
        stage: Int32,
        kv_head: Int32,
        cache: cute.Pointer,
        hdr_bases,
        tok_hdr_slot,
        hdr_num_uniq,
        s_mu_f32_addr: Int32,
        raw_addr: Int32,
        meta_addr: Int32,
        destination: cute.Tensor,
        thread: Int32,
        is_k: cutlass.Constexpr,
        unroll_fast: cutlass.Constexpr = True,
    ) -> None:
        """Widen staged K1/BMS integer payloads via exact RFC C1 single-rounding FP32 FMA."""
        layout = (
            self.int_layout
            if const_expr(is_k or self.int_value_layout is None)
            else self.int_value_layout
        )
        eff_is_k = True if const_expr(is_k or self.int_value_layout is not None) else False
        fmt = layout.k_fmt if eff_is_k else layout.v_fmt
        is_bms: cutlass.Constexpr = is_bms_fmt(fmt)
        hdr_plane = self.k_hdr_plane if is_k else self.v_hdr_plane
        hdr_plane_offset: cutlass.Constexpr = (
            self.k_hdr_plane_offset if is_k else self.v_hdr_plane_offset
        )
        chunks16_per_row: cutlass.Constexpr = self.head_dim // 16
        total_chunks16: cutlass.Constexpr = self.tile_n * chunks16_per_row
        iters: cutlass.Constexpr = (total_chunks16 + self.threads - 1) // self.threads
        sub = thread & Int32(3)
        quad_base = thread & Int32(28)
        num_uniq = Int32(0)
        if const_expr(is_bms):
            num_uniq = cute.arch.make_warp_uniform(Int32(hdr_num_uniq[stage]))
        for batch_start in cutlass.range_constexpr(0, iters, 4):
            batch_sz: cutlass.Constexpr = min(4, iters - batch_start)
            linear_meta = thread + Int32((batch_start + sub) * self.threads)
            s_m = Float32(0.0)
            nb_m = Float32(0.0)
            neg_zp_h2_m = Int32(0)
            slot_m = Int32(255)
            if (sub < Int32(batch_sz)) and (
                const_expr(total_chunks16 % self.threads == 0)
                or (linear_meta < Int32(total_chunks16))
            ):
                tok_m = linear_meta // Int32(chunks16_per_row)
                grp_m = (linear_meta % Int32(chunks16_per_row)) >> Int32(2)
                if const_expr(is_bms):
                    s_m, zp_m = load_staged_int_group_scale_zp(
                        meta_addr + tok_m * Int32(16), kv_head, grp_m, layout, eff_is_k
                    )
                    h_zp = Uint32(0xE400) | Uint32(zp_m)
                    neg_zp_h2_m = Int32(h_zp | (h_zp << Uint32(16)))
                    slot_m = Int32(tok_hdr_slot[stage, tok_m])
                else:
                    s_m, nb_m = load_staged_int_group_scale_f16_bias(
                        meta_addr + tok_m * Int32(16), kv_head, grp_m, layout, eff_is_k
                    )
            if const_expr(is_bms):
                if num_uniq <= Int32(self.bms_f32_cap):
                    # CTA-uniform fast path (100% of contig/stride3): branchless LDS.128 (slot 0 is
                    # always initialized even on empty tile 0), unrolled in the hot main loop for
                    # constant layout folding & LDS ILP (rolled in one-shot tile-0 prologue to stay
                    # under the 64 KB L1 I-cache ceiling), single-FMA RFC C1 widen with zero FADD.
                    if const_expr(unroll_fast):
                        for k in cutlass.range_constexpr(batch_sz):
                            vi = batch_start + k
                            linear = thread + Int32(vi * self.threads)
                            scale = shfl_idx_f32(s_m, quad_base + Int32(k))
                            neg_zp_h2 = Uint32(_shfl_idx_i32(neg_zp_h2_m, quad_base + Int32(k)))
                            slot = _shfl_idx_i32(slot_m, quad_base + Int32(k))
                            if const_expr(total_chunks16 % self.threads == 0) or (linear < Int32(total_chunks16)):
                                token = linear // Int32(chunks16_per_row)
                                c = linear - token * Int32(chunks16_per_row)
                                dim = c * Int32(16)
                                a, b = ld_shared_v2_u32(raw_addr + linear * Int32(8))
                                safe_slot = cutlass.select_(
                                    slot < Int32(self.bms_f32_cap), slot, Int32(0)
                                )
                                swiz = (c >> Int32(1)) & Int32(3)
                                mu_base = s_mu_f32_addr + safe_slot * Int32(self.head_dim * 4) + c * Int32(64)
                                m0, m1, m2, m3 = ld_shared_v4_u32(mu_base + ((Int32(0) ^ swiz) * Int32(16)))
                                m4, m5, m6, m7 = ld_shared_v4_u32(mu_base + ((Int32(1) ^ swiz) * Int32(16)))
                                b0, b1, b2, b3 = _u4x8_dq_f16x2_fma_add_f32_mu_to_bf16x2x4(
                                    a, scale, neg_zp_h2, m0, m1, m2, m3, m4, m5, m6, m7
                                )
                                m0, m1, m2, m3 = ld_shared_v4_u32(mu_base + ((Int32(2) ^ swiz) * Int32(16)))
                                m4, m5, m6, m7 = ld_shared_v4_u32(mu_base + ((Int32(3) ^ swiz) * Int32(16)))
                                b4, b5, b6, b7 = _u4x8_dq_f16x2_fma_add_f32_mu_to_bf16x2x4(
                                    b, scale, neg_zp_h2, m0, m1, m2, m3, m4, m5, m6, m7
                                )
                                dst0 = shared_ptr_to_u32(
                                    destination.iterator + cute.crd2idx((token, dim), destination.layout)
                                )
                                dst1 = shared_ptr_to_u32(
                                    destination.iterator + cute.crd2idx((token, dim + Int32(8)), destination.layout)
                                )
                                st_shared_v4_u32(dst0, b0, b1, b2, b3)
                                st_shared_v4_u32(dst1, b4, b5, b6, b7)
                    else:
                        for k in cutlass.range(batch_sz, unroll=1):
                            vi = Int32(batch_start) + k
                            linear = thread + vi * Int32(self.threads)
                            scale = shfl_idx_f32(s_m, quad_base + k)
                            neg_zp_h2 = Uint32(_shfl_idx_i32(neg_zp_h2_m, quad_base + k))
                            slot = _shfl_idx_i32(slot_m, quad_base + k)
                            if const_expr(total_chunks16 % self.threads == 0) or (linear < Int32(total_chunks16)):
                                token = linear // Int32(chunks16_per_row)
                                c = linear - token * Int32(chunks16_per_row)
                                dim = c * Int32(16)
                                a, b = ld_shared_v2_u32(raw_addr + linear * Int32(8))
                                safe_slot = cutlass.select_(
                                    slot < Int32(self.bms_f32_cap), slot, Int32(0)
                                )
                                swiz = (c >> Int32(1)) & Int32(3)
                                mu_base = s_mu_f32_addr + safe_slot * Int32(self.head_dim * 4) + c * Int32(64)
                                m0, m1, m2, m3 = ld_shared_v4_u32(mu_base + ((Int32(0) ^ swiz) * Int32(16)))
                                m4, m5, m6, m7 = ld_shared_v4_u32(mu_base + ((Int32(1) ^ swiz) * Int32(16)))
                                b0, b1, b2, b3 = _u4x8_dq_f16x2_fma_add_f32_mu_to_bf16x2x4(
                                    a, scale, neg_zp_h2, m0, m1, m2, m3, m4, m5, m6, m7
                                )
                                m0, m1, m2, m3 = ld_shared_v4_u32(mu_base + ((Int32(2) ^ swiz) * Int32(16)))
                                m4, m5, m6, m7 = ld_shared_v4_u32(mu_base + ((Int32(3) ^ swiz) * Int32(16)))
                                b4, b5, b6, b7 = _u4x8_dq_f16x2_fma_add_f32_mu_to_bf16x2x4(
                                    b, scale, neg_zp_h2, m0, m1, m2, m3, m4, m5, m6, m7
                                )
                                dst0 = shared_ptr_to_u32(
                                    destination.iterator + cute.crd2idx((token, dim), destination.layout)
                                )
                                dst1 = shared_ptr_to_u32(
                                    destination.iterator + cute.crd2idx((token, dim + Int32(8)), destination.layout)
                                )
                                st_shared_v4_u32(dst0, b0, b1, b2, b3)
                                st_shared_v4_u32(dst1, b4, b5, b6, b7)
                else:
                    # CTA-uniform overflow path (num_uniq > bms_f32_cap, e.g. stride17): read overlaid
                    # raw headers + FP32 scales from s_mu_f32_addr via low-register exact C1 helper.
                    for k in cutlass.range(batch_sz, unroll=1):
                        vi = Int32(batch_start) + k
                        linear = thread + vi * Int32(self.threads)
                        scale = shfl_idx_f32(s_m, quad_base + k)
                        neg_zp_h2 = Uint32(_shfl_idx_i32(neg_zp_h2_m, quad_base + k))
                        slot = _shfl_idx_i32(slot_m, quad_base + k)
                        if const_expr(total_chunks16 % self.threads == 0) or (linear < Int32(total_chunks16)):
                            token = linear // Int32(chunks16_per_row)
                            c = linear - token * Int32(chunks16_per_row)
                            dim = c * Int32(16)
                            a, b = ld_shared_v2_u32(raw_addr + linear * Int32(8))
                            mu_sc = Float32(0.0)
                            mu_a = Uint32(0)
                            mu_b = Uint32(0)
                            if slot < Int32(self.bms_ovf_cap):
                                mu_sc = ld_shared_f32(
                                    s_mu_f32_addr + Int32(self.bms_ovf_scale_off) + slot * Int32(4)
                                )
                                mu_a, mu_b = ld_shared_v2_u32(
                                    s_mu_f32_addr + slot * Int32(self.head_dim // 2) + c * Int32(8)
                                )
                            elif const_expr(self.bms_ovf_cap < self.tile_n):
                                if slot < Int32(self.tile_n):
                                    hdr_off = Int64(hdr_bases[stage, slot])
                                    mu_sc = _ld_global_nc_f16_to_f32(
                                        _pointer_as_int64(
                                            cache,
                                            hdr_off
                                            + Int64(hdr_plane_offset + hdr_plane.scales_offset)
                                            + kv_head.to(Int64) * Int64(2),
                                        )
                                    )
                                    mu_a, mu_b = ld_global_nc_v2_u32(
                                        _pointer_as_int64(
                                            cache,
                                            hdr_off
                                            + Int64(hdr_plane_offset)
                                            + kv_head.to(Int64)
                                            * Int64(hdr_plane.head_payload_bytes)
                                            + Int64(c * Int32(8)),
                                        )
                                    )
                            b0, b1, b2, b3 = _u4x8_dq_f16x2_fma_mu_to_bf16x2x4_lowreg(
                                a, scale, neg_zp_h2, mu_a, mu_sc
                            )
                            b4, b5, b6, b7 = _u4x8_dq_f16x2_fma_mu_to_bf16x2x4_lowreg(
                                b, scale, neg_zp_h2, mu_b, mu_sc
                            )
                            dst0 = shared_ptr_to_u32(
                                destination.iterator + cute.crd2idx((token, dim), destination.layout)
                            )
                            dst1 = shared_ptr_to_u32(
                                destination.iterator + cute.crd2idx((token, dim + Int32(8)), destination.layout)
                            )
                            st_shared_v4_u32(dst0, b0, b1, b2, b3)
                            st_shared_v4_u32(dst1, b4, b5, b6, b7)
            else:
                for k in cutlass.range_constexpr(batch_sz):
                    vi = batch_start + k
                    linear = thread + Int32(vi * self.threads)
                    scale = shfl_idx_f32(s_m, quad_base + Int32(k))
                    neg_b = shfl_idx_f32(nb_m, quad_base + Int32(k))
                    if const_expr(total_chunks16 % self.threads == 0) or (linear < Int32(total_chunks16)):
                        token = linear // Int32(chunks16_per_row)
                        c = linear - token * Int32(chunks16_per_row)
                        dim = c * Int32(16)
                        if const_expr(fmt == "i8"):
                            a, b, c_w, d_w = ld_shared_v4_u32(raw_addr + linear * Int32(16))
                            b0, b1, b2, b3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a, b, scale, neg_b)
                            b4, b5, b6, b7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c_w, d_w, scale, neg_b)
                        else:
                            a, b = ld_shared_v2_u32(raw_addr + linear * Int32(8))
                            b0, b1, b2, b3 = u4x8_asym_f16_1024_fma_to_bf16x2x4(a, scale, neg_b)
                            b4, b5, b6, b7 = u4x8_asym_f16_1024_fma_to_bf16x2x4(b, scale, neg_b)
                        dst0 = shared_ptr_to_u32(
                            destination.iterator + cute.crd2idx((token, dim), destination.layout)
                        )
                        dst1 = shared_ptr_to_u32(
                            destination.iterator + cute.crd2idx((token, dim + Int32(8)), destination.layout)
                        )
                        st_shared_v4_u32(dst0, b0, b1, b2, b3)
                        st_shared_v4_u32(dst1, b4, b5, b6, b7)

    @cute.jit
    def _issue_key_load(
        self,
        stage: Int32,
        kv_head: Int32,
        key_cache: cute.Pointer,
        key_bases: cute.Tensor,
        shared_key: cute.Tensor,
        s_k_raw_addr: Int32,
        s_k_meta_addr: Int32,
        thread: Int32,
    ) -> None:
        if const_expr(self.int_layout is not None):
            self._issue_int_async_copy(
                stage,
                kv_head,
                key_cache,
                key_bases,
                s_k_raw_addr,
                s_k_meta_addr,
                thread,
                self.int_layout,
                True,
            )
        elif const_expr(self.async_fp8):
            self._issue_fp8_async_copy(
                stage,
                kv_head,
                key_cache,
                key_bases,
                s_k_raw_addr,
                s_k_meta_addr,
                thread,
                self.key_head_stride,
                self.inline_scale_offsets[0]
                if self.inline_scale_offsets is not None
                else 0,
            )
        elif const_expr(self.async_kv):
            tokens_per_iter = self.threads // 8
            sub_token = thread // Int32(8)
            dimension_col = (thread % Int32(8)) * Int32(8)
            for tok_iter in cutlass.range_constexpr(
                (self.tile_n + tokens_per_iter - 1) // tokens_per_iter
            ):
                token = sub_token + Int32(tok_iter * tokens_per_iter)
                if const_expr(self.tile_n % tokens_per_iter == 0):
                    key_base = Int64(key_bases[stage, token])
                    key_valid = key_base >= Int64(0)
                    safe_key_base = Int64(
                        cutlass.select_(key_valid, key_base, Int64(0))
                    )
                    src_bytes = cutlass.select_(key_valid, Int32(16), Int32(0))
                    for chunk in cutlass.range_constexpr(self.head_dim // 64):
                        dimension_base = dimension_col + Int32(chunk * 64)
                        key_destination = shared_ptr_to_u32(
                            shared_key.iterator
                            + cute.crd2idx(
                                (token, dimension_base),
                                shared_key.layout,
                            )
                        )
                        _cp_async_load_128b_zfill(
                            key_destination,
                            _pointer_as_int64(
                                key_cache,
                                safe_key_base + dimension_base.to(Int64),
                            ),
                            src_bytes,
                        )
                else:
                    if token < Int32(self.tile_n):
                        key_base = Int64(key_bases[stage, token])
                        key_valid = key_base >= Int64(0)
                        safe_key_base = Int64(
                            cutlass.select_(key_valid, key_base, Int64(0))
                        )
                        src_bytes = cutlass.select_(key_valid, Int32(16), Int32(0))
                        for chunk in cutlass.range_constexpr(self.head_dim // 64):
                            dimension_base = dimension_col + Int32(chunk * 64)
                            key_destination = shared_ptr_to_u32(
                                shared_key.iterator
                                + cute.crd2idx(
                                    (token, dimension_base),
                                    shared_key.layout,
                                )
                            )
                            _cp_async_load_128b_zfill(
                                key_destination,
                                _pointer_as_int64(
                                    key_cache,
                                    safe_key_base + dimension_base.to(Int64),
                                ),
                                src_bytes,
                            )
            cute.arch.cp_async_commit_group()
        else:
            vectors_per_row = self.head_dim // 16
            for vector_iter in cutlass.range_constexpr(
                (self.tile_n * vectors_per_row + self.threads - 1) // self.threads
            ):
                linear_vector = thread + Int32(vector_iter * self.threads)
                if linear_vector < Int32(self.tile_n * vectors_per_row):
                    token = linear_vector // Int32(vectors_per_row)
                    dimension_base = (
                        linear_vector % Int32(vectors_per_row)
                    ) * Int32(16)
                    key_base = Int64(key_bases[stage, token])
                    self._load_fp8_vector_to_bf16_shared(
                        key_cache,
                        key_base,
                        shared_key,
                        token,
                        dimension_base,
                        kv_head,
                        self.key_head_stride,
                        self.inline_scale_offsets[0]
                        if self.inline_scale_offsets is not None
                        else 0,
                    )

    @cute.jit
    def _issue_value_load(
        self,
        stage: Int32,
        kv_head: Int32,
        value_cache: cute.Pointer,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor,
        shared_value: cute.Tensor,
        s_v_raw_addr: Int32,
        s_v_meta_addr: Int32,
        thread: Int32,
    ) -> None:
        if const_expr(self.int_layout is not None):
            v_bases = key_bases if const_expr(self.shared_cache_strides) else value_bases
            v_eff_layout = self.int_value_layout if const_expr(self.int_value_layout is not None) else self.int_layout
            v_eff_is_k = True if const_expr(self.int_value_layout is not None) else False
            self._issue_int_async_copy(
                stage,
                kv_head,
                value_cache,
                v_bases,
                s_v_raw_addr,
                s_v_meta_addr,
                thread,
                v_eff_layout,
                v_eff_is_k,
            )
        elif const_expr(self.async_fp8):
            v_bases = key_bases if const_expr(self.shared_cache_strides) else value_bases
            self._issue_fp8_async_copy(
                stage,
                kv_head,
                value_cache,
                v_bases,
                s_v_raw_addr,
                s_v_meta_addr,
                thread,
                self.value_head_stride,
                self.inline_scale_offsets[1]
                if self.inline_scale_offsets is not None
                else 0,
            )
        elif const_expr(self.async_kv):
            tokens_per_iter = self.threads // 8
            sub_token = thread // Int32(8)
            dimension_col = (thread % Int32(8)) * Int32(8)
            for tok_iter in cutlass.range_constexpr(
                (self.tile_n + tokens_per_iter - 1) // tokens_per_iter
            ):
                token = sub_token + Int32(tok_iter * tokens_per_iter)
                if const_expr(self.tile_n % tokens_per_iter == 0):
                    value_base = Int64(key_bases[stage, token])
                    if const_expr(not self.shared_cache_strides):
                        value_base = Int64(value_bases[stage, token])
                    value_valid = value_base >= Int64(0)
                    safe_value_base = Int64(
                        cutlass.select_(value_valid, value_base, Int64(0))
                    )
                    src_bytes = cutlass.select_(value_valid, Int32(16), Int32(0))
                    for chunk in cutlass.range_constexpr(self.head_dim // 64):
                        dimension_base = dimension_col + Int32(chunk * 64)
                        value_destination = shared_ptr_to_u32(
                            shared_value.iterator
                            + cute.crd2idx(
                                (token, dimension_base),
                                shared_value.layout,
                            )
                        )
                        _cp_async_load_128b_zfill(
                            value_destination,
                            _pointer_as_int64(
                                value_cache,
                                safe_value_base + dimension_base.to(Int64),
                            ),
                            src_bytes,
                        )
                else:
                    if token < Int32(self.tile_n):
                        value_base = Int64(key_bases[stage, token])
                        if const_expr(not self.shared_cache_strides):
                            value_base = Int64(value_bases[stage, token])
                        value_valid = value_base >= Int64(0)
                        safe_value_base = Int64(
                            cutlass.select_(value_valid, value_base, Int64(0))
                        )
                        src_bytes = cutlass.select_(value_valid, Int32(16), Int32(0))
                        for chunk in cutlass.range_constexpr(self.head_dim // 64):
                            dimension_base = dimension_col + Int32(chunk * 64)
                            value_destination = shared_ptr_to_u32(
                                shared_value.iterator
                                + cute.crd2idx(
                                    (token, dimension_base),
                                    shared_value.layout,
                                )
                            )
                            _cp_async_load_128b_zfill(
                                value_destination,
                                _pointer_as_int64(
                                    value_cache,
                                    safe_value_base + dimension_base.to(Int64),
                                ),
                                src_bytes,
                            )
            cute.arch.cp_async_commit_group()
        else:
            vectors_per_row = self.head_dim // 16
            for vector_iter in cutlass.range_constexpr(
                (self.tile_n * vectors_per_row + self.threads - 1) // self.threads
            ):
                linear_vector = thread + Int32(vector_iter * self.threads)
                if linear_vector < Int32(self.tile_n * vectors_per_row):
                    token = linear_vector // Int32(vectors_per_row)
                    dimension_base = (
                        linear_vector % Int32(vectors_per_row)
                    ) * Int32(16)
                    value_base = Int64(key_bases[stage, token])
                    if const_expr(not self.shared_cache_strides):
                        value_base = Int64(value_bases[stage, token])
                    self._load_fp8_vector_to_bf16_shared(
                        value_cache,
                        value_base,
                        shared_value,
                        token,
                        dimension_base,
                        kv_head,
                        self.value_head_stride,
                        self.inline_scale_offsets[1]
                        if self.inline_scale_offsets is not None
                        else 0,
                    )

    @cute.jit
    def _selected_qk_softmax(
        self,
        stage: Int32,
        slots_per_pass: Int32,
        key_bases: cute.Tensor,
        shared_probability: cute.Tensor,
        shared_row_scale: cute.Tensor,
        thread: Int32,
        tiled_mma_qk: cute.TiledMma,
        register_query: cute.Tensor,
        register_key: cute.Tensor,
        copy_query: cute.TiledCopy,
        copy_key: cute.TiledCopy,
        copy_source_query: cute.Tensor,
        copy_source_key: cute.Tensor,
        softmax: Softmax,
        s_k_meta_addr: Int32,
        s_v_meta_addr: Int32,
        is_first: cutlass.Constexpr,
    ) -> None:
        if thread < Int32(self.qk_warps * 32):
            accumulator_score = cute.make_rmem_tensor(
                tiled_mma_qk.get_slice(thread).partition_shape_C(
                    (self.tile_m, self.tile_n)
                ),
                Float32,
            )
            accumulator_score.fill(0.0)
            warp_mma_gemm(
                tiled_mma_qk,
                accumulator_score,
                register_query,
                register_key,
                copy_source_query,
                copy_source_key,
                copy_query,
                copy_key,
                A_in_regs=not is_first,
            )
            score_mn = layout_utils.reshape_acc_to_mn(accumulator_score)
            score_coordinates = layout_utils.reshape_acc_to_mn(
                tiled_mma_qk.get_slice(thread).partition_C(
                    cute.make_identity_tensor((self.tile_m, self.tile_n))
                )
            )
            for n in cutlass.range_constexpr(cute.size(score_mn.shape[1])):
                tok_n = score_coordinates[0, n][1]
                k_tok_scale = Float32(1.0)
                if const_expr(self.async_fp8 and self.inline_scale_offsets is not None):
                    k_tok_scale = ld_shared_f32(s_k_meta_addr + tok_n * Int32(4))
                tok_invalid = Int64(key_bases[stage, tok_n]) < Int64(0)
                for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                    coordinate = score_coordinates[m, n]
                    if const_expr(self.async_fp8 and self.inline_scale_offsets is not None):
                        score_mn[m, n] = score_mn[m, n] * k_tok_scale
                    if const_expr(self.rows_per_cta == 1):
                        if (coordinate[0] >= Int32(self.heads_per_kv)) | tok_invalid:
                            score_mn[m, n] = -Float32.inf
                    else:
                        m_row = coordinate[0]
                        slot = m_row // Int32(self.slot_m)
                        local_head = m_row - slot * Int32(self.slot_m)
                        if (
                            (slot >= slots_per_pass)
                            | (local_head >= Int32(self.heads_per_kv))
                            | tok_invalid
                        ):
                            score_mn[m, n] = -Float32.inf

            row_scale = softmax.online_softmax(
                accumulator_score,
                is_first=is_first,
                check_inf=True,
            )
            for n in cutlass.range_constexpr(cute.size(score_mn.shape[1])):
                tok_n = score_coordinates[0, n][1]
                v_tok_scale = Float32(1.0)
                if const_expr(self.async_fp8 and self.inline_scale_offsets is not None):
                    v_tok_scale = ld_shared_f32(s_v_meta_addr + tok_n * Int32(4))
                for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                    coordinate = score_coordinates[m, n]
                    p_val = score_mn[m, n]
                    if const_expr(self.async_fp8 and self.inline_scale_offsets is not None):
                        p_val = p_val * v_tok_scale
                    shared_probability[coordinate[0], coordinate[1]] = BFloat16(p_val)
            for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                if score_coordinates[m, 0][1] == Int32(0):
                    shared_row_scale[score_coordinates[m, 0][0]] = row_scale[m]

    @cute.jit
    def _selected_pv_mma(
        self,
        shared_row_scale: cute.Tensor,
        thread: Int32,
        tiled_mma_pv: cute.TiledMma,
        register_probability: cute.Tensor,
        register_value: cute.Tensor,
        copy_probability: cute.TiledCopy,
        copy_value: cute.TiledCopy,
        copy_source_probability: cute.Tensor,
        copy_source_value: cute.Tensor,
        accumulator_output: cute.Tensor,
        is_first: cutlass.Constexpr,
    ) -> None:
        output_mn = layout_utils.reshape_acc_to_mn(accumulator_output)
        output_coordinates = layout_utils.reshape_acc_to_mn(
            tiled_mma_pv.get_slice(thread).partition_C(
                cute.make_identity_tensor((self.tile_m, self.head_dim))
            )
        )
        if const_expr(not is_first):
            for m in cutlass.range_constexpr(cute.size(output_mn.shape[0])):
                scale = Float32(shared_row_scale[output_coordinates[m, 0][0]])
                output_mn[m, None].store(output_mn[m, None].load() * scale)
        warp_mma_gemm(
            tiled_mma_pv,
            accumulator_output,
            register_probability,
            register_value,
            copy_source_probability,
            copy_source_value,
            copy_probability,
            copy_value,
        )

    @cute.jit
    def _scan_selected_flags(
        self,
        split: Int32,
        position_base: Int64,
        request_valid,
        query_position: Int64,
        selected_positions: cute.Pointer,
        tile_flags: cute.Tensor,
        tiles_per_split: Int32,
        splits: Int32,
        thread: Int32,
    ) -> None:
        """Flag every extra tile (local_tile >= 1) that can hold a selected position."""
        extra_tiles = tiles_per_split - Int32(1)
        if const_expr(self.selection_width % 4 == 0):
            groups_per_tile = self.tile_n // 4
            scan_total = extra_tiles * Int32(groups_per_tile)
            for scan_iter in cutlass.range(
                (scan_total + Int32(self.threads) - 1) // Int32(self.threads),
                unroll=1,
            ):
                linear = thread + Int32(scan_iter * self.threads)
                if linear < scan_total:
                    local_tile = Int32(1) + linear // Int32(groups_per_tile)
                    column_group = linear % Int32(groups_per_tile)
                    tile = split + local_tile * splits
                    selected_column = (
                        tile * Int32(self.tile_n) + column_group * Int32(4)
                    )
                    if request_valid & (
                        selected_column < Int32(self.selection_width)
                    ):
                        word0, word1, word2, word3 = ld_global_nc_v4_u32(
                            _pointer_as_int64(
                                selected_positions,
                                position_base + selected_column.to(Int64),
                            )
                        )
                        selected0 = word0.to(Int32).to(Int64)
                        selected1 = word1.to(Int32).to(Int64)
                        selected2 = word2.to(Int32).to(Int64)
                        selected3 = word3.to(Int32).to(Int64)
                        valid = (
                            (
                                (selected0 >= Int64(0))
                                & (selected0 <= query_position)
                            )
                            | (
                                (selected1 >= Int64(0))
                                & (selected1 <= query_position)
                            )
                            | (
                                (selected2 >= Int64(0))
                                & (selected2 <= query_position)
                            )
                            | (
                                (selected3 >= Int64(0))
                                & (selected3 <= query_position)
                            )
                        )
                        if valid:
                            tile_flags[local_tile] = Int32(1)
        else:
            scan_total = extra_tiles * Int32(self.tile_n)
            for scan_iter in cutlass.range(
                (scan_total + Int32(self.threads) - 1) // Int32(self.threads),
                unroll=1,
            ):
                linear = thread + Int32(scan_iter * self.threads)
                if linear < scan_total:
                    local_tile = Int32(1) + linear // Int32(self.tile_n)
                    column = linear % Int32(self.tile_n)
                    tile = split + local_tile * splits
                    selected_column = tile * Int32(self.tile_n) + column
                    valid = request_valid & (
                        selected_column < Int32(self.selection_width)
                    )
                    if valid:
                        logical_position = selected_positions[
                            position_base + selected_column.to(Int64)
                        ].to(Int64)
                        valid = (logical_position >= Int64(0)) & (
                            logical_position <= query_position
                        )
                    if valid:
                        tile_flags[local_tile] = Int32(1)

    @cute.jit
    def _run_pass(
        self,
        pass_row: Int32,
        slots_per_pass: Int32,
        split: Int32,
        splits: Int32,
        kv_head: Int32,
        selection_group: Int32,
        first_query_head: Int32,
        tiles_per_split: Int32,
        thread: Int32,
        qk_thread: Int32,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        v_scale: Float32,
        shared_query: cute.Tensor,
        shared_key: cute.Tensor,
        shared_value: cute.Tensor,
        s_k_raw_addr: Int32,
        s_v_raw_addr: Int32,
        s_k_meta_addr: Int32,
        s_v_meta_addr: Int32,
        s_k_mu_f32_addr: Int32,
        s_v_mu_f32_addr: Int32,
        shared_probability: cute.Tensor,
        shared_row_scale: cute.Tensor,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor,
        key_hdr_bases,
        value_hdr_bases,
        key_tok_hdr_slot,
        value_tok_hdr_slot,
        key_hdr_num_uniq,
        value_hdr_num_uniq,
        tile_flags: cute.Tensor,
        active_tiles: cute.Tensor,
        shared_num_extra: cute.Tensor,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        register_query: cute.Tensor,
        register_key: cute.Tensor,
        register_probability: cute.Tensor,
        register_value: cute.Tensor,
        copy_query: cute.TiledCopy,
        copy_key: cute.TiledCopy,
        copy_probability: cute.TiledCopy,
        copy_value: cute.TiledCopy,
        copy_source_query: cute.Tensor,
        copy_source_key: cute.Tensor,
        copy_source_probability: cute.Tensor,
        copy_source_value: cute.Tensor,
        accumulator_output: cute.Tensor,
        softmax: Softmax,
        rht_v_signs: cute.Pointer | None = None,
    ) -> None:
        if const_expr(self.implicit_row_tables):
            request_id = cutlass.select_(table_batch == Int64(1), Int64(0), pass_row.to(Int64))
        else:
            request_id = request_ids[pass_row].to(Int64)
        query_position = query_positions[pass_row].to(Int64)
        request_valid = (request_id >= Int64(0)) & (request_id < table_batch)
        position_base = (
            pass_row.to(Int64) * Int64(self.selection_groups)
            + selection_group.to(Int64)
        ) * Int64(self.selection_width)
        table_row_base = request_id * table_width

        flag_element = thread
        while flag_element < tiles_per_split:
            tile_flags[flag_element] = Int32(0)
            flag_element += Int32(self.threads)
        if thread == Int32(0):
            shared_num_extra[0] = Int32(0)

        query_element = thread
        while query_element < Int32(self.tile_m * self.head_dim):
            if const_expr(self.rows_per_cta == 1):
                local_head = query_element // Int32(self.head_dim)
                dimension = query_element - local_head * Int32(self.head_dim)
                query_value = Float32(0.0)
                if local_head < Int32(self.heads_per_kv):
                    query_head = first_query_head + local_head
                    query_offset = (
                        pass_row.to(Int64) * Int64(self.q_heads)
                        + query_head.to(Int64)
                    ) * Int64(self.head_dim) + dimension.to(Int64)
                    query_value = Float32(query[query_offset])
                shared_query[local_head, dimension] = BFloat16(query_value)
            else:
                m_row = query_element // Int32(self.head_dim)
                dimension = query_element - m_row * Int32(self.head_dim)
                slot = m_row // Int32(self.slot_m)
                local_head = m_row - slot * Int32(self.slot_m)
                query_value = Float32(0.0)
                if (slot < slots_per_pass) & (
                    local_head < Int32(self.heads_per_kv)
                ):
                    query_row = pass_row + slot
                    query_head = first_query_head + local_head
                    query_offset = (
                        query_row.to(Int64) * Int64(self.q_heads)
                        + query_head.to(Int64)
                    ) * Int64(self.head_dim) + dimension.to(Int64)
                    query_value = Float32(query[query_offset])
                shared_query[m_row, dimension] = BFloat16(query_value)
            query_element += Int32(self.threads)

        v_hdr_bases = (
            key_hdr_bases if const_expr(self.shared_hdr_bases) else value_hdr_bases
        )
        v_tok_hdr_slot = (
            key_tok_hdr_slot if const_expr(self.shared_hdr_bases) else value_tok_hdr_slot
        )
        v_hdr_num_uniq = (
            key_hdr_num_uniq if const_expr(self.shared_hdr_bases) else value_hdr_num_uniq
        )
        free_warps: cutlass.Constexpr = self.pv_warps - self.qk_warps - 1
        k_pre_warps: cutlass.Constexpr = (
            (free_warps + 1) // 2
            if (self.k_is_bms and self.v_is_bms)
            else (free_warps if self.k_is_bms else 0)
        )
        v_pre_warps: cutlass.Constexpr = (
            free_warps - k_pre_warps
            if (self.k_is_bms and self.v_is_bms)
            else (free_warps if self.v_is_bms else 0)
        )
        k_pre_start_thread: cutlass.Constexpr = (self.qk_warps + 1) * 32
        k_pre_end_thread: cutlass.Constexpr = (self.qk_warps + 1 + k_pre_warps) * 32
        k_pre_threads: cutlass.Constexpr = k_pre_warps * 32
        v_pre_start_thread: cutlass.Constexpr = k_pre_end_thread
        v_pre_threads: cutlass.Constexpr = v_pre_warps * 32
        tile0_v_pre_threads: cutlass.Constexpr = free_warps * 32
        if thread < Int32(32):
            self._resolve_selected_bases_warp(
                split,
                Int32(0),
                kv_head,
                position_base,
                table_row_base,
                request_valid,
                query_position,
                block_table,
                selected_positions,
                key_bases,
                value_bases,
                key_hdr_bases,
                value_hdr_bases,
                key_tok_hdr_slot,
                value_tok_hdr_slot,
                key_hdr_num_uniq,
                value_hdr_num_uniq,
                num_cache_pages,
                table_width,
                thread,
            )
        cute.arch.sync_threads()

        accumulator_output.fill(0.0)
        softmax.reset()

        self._issue_key_load(
            Int32(0),
            kv_head,
            key_cache,
            key_bases,
            shared_key,
            s_k_raw_addr,
            s_k_meta_addr,
            thread,
        )
        self._issue_value_load(
            Int32(0),
            kv_head,
            value_cache,
            key_bases,
            value_bases,
            shared_value,
            s_v_raw_addr,
            s_v_meta_addr,
            thread,
        )
        if tiles_per_split > Int32(1):
            self._scan_selected_flags(
                split,
                position_base,
                request_valid,
                query_position,
                selected_positions,
                tile_flags,
                tiles_per_split,
                splits,
                thread,
            )
        if const_expr(self.k_is_bms):
            self._predecode_bms_hdrs_f32_warps(
                Int32(0),
                kv_head,
                key_cache,
                key_hdr_bases,
                key_hdr_num_uniq,
                s_k_mu_f32_addr,
                thread,
                self.threads,
                self.k_hdr_plane,
                self.k_hdr_plane_offset,
            )
        if const_expr(self.async_fp8):
            cute.arch.cp_async_wait_group(0)
        elif const_expr(self.async_kv):
            cute.arch.cp_async_wait_group(1)
        cute.arch.sync_threads()
        if const_expr(self.int_layout is not None):
            self._widen_int_plane(
                Int32(0),
                kv_head,
                key_cache,
                key_hdr_bases,
                key_tok_hdr_slot,
                key_hdr_num_uniq,
                s_k_mu_f32_addr,
                s_k_raw_addr,
                s_k_meta_addr,
                shared_key,
                thread,
                True,
                unroll_fast=False,
            )
            cute.arch.sync_threads()
        elif const_expr(self.async_fp8):
            self._widen_fp8_plane(s_k_raw_addr, s_k_meta_addr, shared_key, thread, self.threads)
            cute.arch.sync_threads()

        self._selected_qk_softmax(
            Int32(0),
            slots_per_pass,
            key_bases,
            shared_probability,
            shared_row_scale,
            thread,
            tiled_mma_qk,
            register_query,
            register_key,
            copy_query,
            copy_key,
            copy_source_query,
            copy_source_key,
            softmax,
            s_k_meta_addr,
            s_v_meta_addr,
            is_first=True,
        )
        if thread >= Int32(self.qk_warps * 32):
            if thread < Int32((self.qk_warps + 1) * 32):
                if tiles_per_split > Int32(1):
                    resolver_lane = thread - Int32(self.qk_warps * 32)
                    num_extra = Int32(0)
                    lane_mask = (Uint32(1) << Uint32(resolver_lane)) - Uint32(1)
                    chunk_count = (tiles_per_split + Int32(30)) // Int32(32)
                    for chunk in cutlass.range(chunk_count, unroll=1):
                        local_tile = Int32(1) + chunk * Int32(32) + resolver_lane
                        hit = Int32(0)
                        if local_tile < tiles_per_split:
                            if tile_flags[local_tile] != Int32(0):
                                hit = Int32(1)
                        ballot = _vote_ballot_sync(hit)
                        if hit != Int32(0):
                            active_tiles[
                                num_extra + _popc_u32(ballot & lane_mask)
                            ] = split + local_tile * splits
                        num_extra += _popc_u32(ballot)
                    if resolver_lane == Int32(0):
                        shared_num_extra[0] = num_extra
                    if num_extra > Int32(0):
                        cute.arch.sync_warp()
                        self._resolve_selected_bases_warp(
                            Int32(active_tiles[0]),
                            Int32(1),
                            kv_head,
                            position_base,
                            table_row_base,
                            request_valid,
                            query_position,
                            block_table,
                            selected_positions,
                            key_bases,
                            value_bases,
                            key_hdr_bases,
                            value_hdr_bases,
                            key_tok_hdr_slot,
                            value_tok_hdr_slot,
                            key_hdr_num_uniq,
                            value_hdr_num_uniq,
                            num_cache_pages,
                            table_width,
                            resolver_lane,
                        )
                    if const_expr(self.k_is_bms):
                        if num_extra > Int32(1):
                            self._resolve_selected_bases_warp(
                                Int32(active_tiles[1]),
                                Int32(2),
                                kv_head,
                                position_base,
                                table_row_base,
                                request_valid,
                                query_position,
                                block_table,
                                selected_positions,
                                key_bases,
                                value_bases,
                                key_hdr_bases,
                                value_hdr_bases,
                                key_tok_hdr_slot,
                                value_tok_hdr_slot,
                                key_hdr_num_uniq,
                                value_hdr_num_uniq,
                                num_cache_pages,
                                table_width,
                                resolver_lane,
                            )
            else:
                if const_expr(self.v_is_bms):
                    self._predecode_bms_hdrs_f32_warps(
                        Int32(0),
                        kv_head,
                        value_cache,
                        v_hdr_bases,
                        v_hdr_num_uniq,
                        s_v_mu_f32_addr,
                        thread - Int32((self.qk_warps + 1) * 32),
                        tile0_v_pre_threads,
                        self.v_hdr_plane,
                        self.v_hdr_plane_offset,
                    )
                elif const_expr(self.async_fp8):
                    self._widen_fp8_plane(
                        s_v_raw_addr,
                        s_v_meta_addr,
                        shared_value,
                        thread - Int32((self.qk_warps + 1) * 32),
                        self.threads - (self.qk_warps + 1) * 32,
                    )
        if const_expr(self.async_kv and not self.async_fp8):
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        num_extra = Int32(shared_num_extra[0])
        if num_extra > Int32(0):
            self._issue_key_load(
                Int32(1),
                kv_head,
                key_cache,
                key_bases,
                shared_key,
                s_k_raw_addr,
                s_k_meta_addr,
                thread,
            )
            if const_expr(self.async_fp8):
                self._issue_value_load(
                    Int32(1),
                    kv_head,
                    value_cache,
                    key_bases,
                    value_bases,
                    shared_value,
                    s_v_raw_addr,
                    s_v_meta_addr,
                    thread,
                )
            if const_expr(self.k_is_bms):
                self._predecode_bms_hdrs_f32_warps(
                    Int32(1),
                    kv_head,
                    key_cache,
                    key_hdr_bases,
                    key_hdr_num_uniq,
                    s_k_mu_f32_addr,
                    thread,
                    self.threads,
                    self.k_hdr_plane,
                    self.k_hdr_plane_offset,
                )
        if const_expr(self.int_layout is not None):
            self._widen_int_plane(
                Int32(0),
                kv_head,
                value_cache,
                v_hdr_bases,
                v_tok_hdr_slot,
                v_hdr_num_uniq,
                s_v_mu_f32_addr,
                s_v_raw_addr,
                s_v_meta_addr,
                shared_value,
                thread,
                False,
                unroll_fast=False,
            )
            cute.arch.sync_threads()
            if num_extra > Int32(0):
                self._issue_value_load(
                    Int32(1),
                    kv_head,
                    value_cache,
                    key_bases,
                    value_bases,
                    shared_value,
                    s_v_raw_addr,
                    s_v_meta_addr,
                    thread,
                )
        self._selected_pv_mma(
            shared_row_scale,
            thread,
            tiled_mma_pv,
            register_probability,
            register_value,
            copy_probability,
            copy_value,
            copy_source_probability,
            copy_source_value,
            accumulator_output,
            is_first=True,
        )

        stage_ring = Int32(1)
        next_ring = Int32(2)
        stage2_ring = Int32(0)
        for extra_idx in cutlass.range(num_extra, unroll=1):
            stage = (
                stage_ring
                if const_expr(self.k_is_bms)
                else ((extra_idx + Int32(1)) & Int32(1))
            )
            next_stage = (
                next_ring
                if const_expr(self.k_is_bms)
                else (extra_idx & Int32(1))
            )
            if const_expr(self.int_layout is None and not self.async_fp8):
                cute.arch.sync_threads()
                self._issue_value_load(
                    stage,
                    kv_head,
                    value_cache,
                    key_bases,
                    value_bases,
                    shared_value,
                    s_v_raw_addr,
                    s_v_meta_addr,
                    thread,
                )
            if const_expr(self.async_fp8):
                cute.arch.cp_async_wait_group(0)
            elif const_expr(self.async_kv):
                cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()
            if const_expr(self.int_layout is not None):
                self._widen_int_plane(
                    stage,
                    kv_head,
                    key_cache,
                    key_hdr_bases,
                    key_tok_hdr_slot,
                    key_hdr_num_uniq,
                    s_k_mu_f32_addr,
                    s_k_raw_addr,
                    s_k_meta_addr,
                    shared_key,
                    thread,
                    True,
                )
                cute.arch.sync_threads()
            elif const_expr(self.async_fp8):
                self._widen_fp8_plane(s_k_raw_addr, s_k_meta_addr, shared_key, thread, self.threads)
                cute.arch.sync_threads()

            self._selected_qk_softmax(
                stage,
                slots_per_pass,
                key_bases,
                shared_probability,
                shared_row_scale,
                thread,
                tiled_mma_qk,
                register_query,
                register_key,
                copy_query,
                copy_key,
                copy_source_query,
                copy_source_key,
                softmax,
                s_k_meta_addr,
                s_v_meta_addr,
                is_first=False,
            )
            if thread >= Int32(self.qk_warps * 32):
                if thread < Int32((self.qk_warps + 1) * 32):
                    if const_expr(self.k_is_bms):
                        if extra_idx + Int32(2) < num_extra:
                            resolver_lane = thread - Int32(self.qk_warps * 32)
                            self._resolve_selected_bases_warp(
                                Int32(active_tiles[extra_idx + Int32(2)]),
                                stage2_ring,
                                kv_head,
                                position_base,
                                table_row_base,
                                request_valid,
                                query_position,
                                block_table,
                                selected_positions,
                                key_bases,
                                value_bases,
                                key_hdr_bases,
                                value_hdr_bases,
                                key_tok_hdr_slot,
                                value_tok_hdr_slot,
                                key_hdr_num_uniq,
                                value_hdr_num_uniq,
                                num_cache_pages,
                                table_width,
                                resolver_lane,
                            )
                    else:
                        if extra_idx + Int32(1) < num_extra:
                            resolver_lane = thread - Int32(self.qk_warps * 32)
                            self._resolve_selected_bases_warp(
                                Int32(active_tiles[extra_idx + Int32(1)]),
                                next_stage,
                                kv_head,
                                position_base,
                                table_row_base,
                                request_valid,
                                query_position,
                                block_table,
                                selected_positions,
                                key_bases,
                                value_bases,
                                key_hdr_bases,
                                value_hdr_bases,
                                key_tok_hdr_slot,
                                value_tok_hdr_slot,
                                key_hdr_num_uniq,
                                value_hdr_num_uniq,
                                num_cache_pages,
                                table_width,
                                resolver_lane,
                            )
                else:
                    if const_expr(self.k_is_bms and self.v_is_bms):
                        if thread < Int32(k_pre_end_thread):
                            if extra_idx + Int32(1) < num_extra:
                                self._predecode_bms_hdrs_f32_warps(
                                    next_stage,
                                    kv_head,
                                    key_cache,
                                    key_hdr_bases,
                                    key_hdr_num_uniq,
                                    s_k_mu_f32_addr,
                                    thread - Int32(k_pre_start_thread),
                                    k_pre_threads,
                                    self.k_hdr_plane,
                                    self.k_hdr_plane_offset,
                                )
                        else:
                            self._predecode_bms_hdrs_f32_warps(
                                stage,
                                kv_head,
                                value_cache,
                                v_hdr_bases,
                                v_hdr_num_uniq,
                                s_v_mu_f32_addr,
                                thread - Int32(v_pre_start_thread),
                                v_pre_threads,
                                self.v_hdr_plane,
                                self.v_hdr_plane_offset,
                            )
                    elif const_expr(self.k_is_bms):
                        if extra_idx + Int32(1) < num_extra:
                            self._predecode_bms_hdrs_f32_warps(
                                next_stage,
                                kv_head,
                                key_cache,
                                key_hdr_bases,
                                key_hdr_num_uniq,
                                s_k_mu_f32_addr,
                                thread - Int32(k_pre_start_thread),
                                k_pre_threads,
                                self.k_hdr_plane,
                                self.k_hdr_plane_offset,
                            )
                    elif const_expr(self.v_is_bms):
                        self._predecode_bms_hdrs_f32_warps(
                            stage,
                            kv_head,
                            value_cache,
                            v_hdr_bases,
                            v_hdr_num_uniq,
                            s_v_mu_f32_addr,
                            thread - Int32(v_pre_start_thread),
                            v_pre_threads,
                            self.v_hdr_plane,
                            self.v_hdr_plane_offset,
                        )
                    elif const_expr(self.async_fp8):
                        self._widen_fp8_plane(
                            s_v_raw_addr,
                            s_v_meta_addr,
                            shared_value,
                            thread - Int32((self.qk_warps + 1) * 32),
                            self.threads - (self.qk_warps + 1) * 32,
                        )
            if const_expr(self.async_kv and not self.async_fp8):
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if extra_idx + Int32(1) < num_extra:
                self._issue_key_load(
                    next_stage,
                    kv_head,
                    key_cache,
                    key_bases,
                    shared_key,
                    s_k_raw_addr,
                    s_k_meta_addr,
                    thread,
                )
                if const_expr(self.async_fp8):
                    self._issue_value_load(
                        next_stage,
                        kv_head,
                        value_cache,
                        key_bases,
                        value_bases,
                        shared_value,
                        s_v_raw_addr,
                        s_v_meta_addr,
                        thread,
                    )
            if const_expr(self.int_layout is not None):
                self._widen_int_plane(
                    stage,
                    kv_head,
                    value_cache,
                    v_hdr_bases,
                    v_tok_hdr_slot,
                    v_hdr_num_uniq,
                    s_v_mu_f32_addr,
                    s_v_raw_addr,
                    s_v_meta_addr,
                    shared_value,
                    thread,
                    False,
                )
                cute.arch.sync_threads()
                if extra_idx + Int32(1) < num_extra:
                    self._issue_value_load(
                        next_stage,
                        kv_head,
                        value_cache,
                        key_bases,
                        value_bases,
                        shared_value,
                        s_v_raw_addr,
                        s_v_meta_addr,
                        thread,
                    )
            self._selected_pv_mma(
                shared_row_scale,
                thread,
                tiled_mma_pv,
                register_probability,
                register_value,
                copy_probability,
                copy_value,
                copy_source_probability,
                copy_source_value,
                accumulator_output,
                is_first=False,
            )
            if const_expr(self.k_is_bms):
                prev_stage = stage_ring
                stage_ring = next_ring
                next_ring = stage2_ring
                stage2_ring = prev_stage
        cute.arch.sync_threads()

        if thread < Int32(self.qk_warps * 32):
            output_scale = softmax.finalize()
            score_coordinates = layout_utils.reshape_acc_to_mn(
                tiled_mma_qk.get_slice(qk_thread).partition_C(
                    cute.make_identity_tensor((self.tile_m, self.tile_n))
                )
            )
            if score_coordinates[0, 0][1] == Int32(0):
                for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                    if const_expr(self.rows_per_cta == 1):
                        local_head = score_coordinates[m, 0][0]
                        scale = output_scale[m]
                        if const_expr(self.kv_is_fp8):
                            scale *= v_scale
                        shared_row_scale[local_head] = scale
                        if const_expr(not self.direct_output) and (
                            local_head < Int32(self.heads_per_kv)
                        ):
                            query_head = first_query_head + local_head
                            lse_offset = (
                                pass_row.to(Int64) * splits.to(Int64)
                                + split.to(Int64)
                            ) * Int64(self.q_heads) + query_head.to(Int64)
                            partial_lse[lse_offset] = Float32(
                                softmax.row_sum[m]
                            )
                    else:
                        m_row = score_coordinates[m, 0][0]
                        slot = m_row // Int32(self.slot_m)
                        local_head = m_row - slot * Int32(self.slot_m)
                        scale = output_scale[m]
                        if const_expr(self.kv_is_fp8):
                            scale *= v_scale
                        shared_row_scale[m_row] = scale
                        if const_expr(not self.direct_output) and (
                            (slot < slots_per_pass)
                            & (local_head < Int32(self.heads_per_kv))
                        ):
                            query_row = pass_row + slot
                            query_head = first_query_head + local_head
                            lse_offset = (
                                query_row.to(Int64) * splits.to(Int64)
                                + split.to(Int64)
                            ) * Int64(self.q_heads) + query_head.to(Int64)
                            partial_lse[lse_offset] = Float32(
                                softmax.row_sum[m]
                            )
        cute.arch.sync_threads()

        output_mn = layout_utils.reshape_acc_to_mn(accumulator_output)
        output_coordinates = layout_utils.reshape_acc_to_mn(
            tiled_mma_pv.get_slice(thread).partition_C(
                cute.make_identity_tensor((self.tile_m, self.head_dim))
            )
        )
        if const_expr(rht_v_signs is not None):
            # Fuse inverse RHT_128 directly before BF16 store by transposing the
            # normalized FP32 MMA tile through dead shared_key / shared_value SMEM
            # (0 extra SMEM, 0 extra global scratch, single BF16 rounding).
            half_rows: cutlass.Constexpr = self.tile_n // 2
            s_out_lo_addr = shared_ptr_to_u32(shared_key.iterator)
            s_out_hi_addr = shared_ptr_to_u32(shared_value.iterator)
            for m in cutlass.range_constexpr(cute.size(output_mn.shape[0])):
                m_row = output_coordinates[m, 0][0]
                scale = Float32(shared_row_scale[m_row])
                output_mn[m, None].store(output_mn[m, None].load() * scale)
                if const_expr(self.tile_m <= half_rows):
                    row_base_addr = s_out_lo_addr + m_row * Int32(self.head_dim * 4)
                else:
                    is_hi = m_row >= Int32(half_rows)
                    row_in_buf = cutlass.select_(
                        is_hi, m_row - Int32(half_rows), m_row
                    )
                    buf_base = cutlass.select_(
                        is_hi, s_out_hi_addr, s_out_lo_addr
                    )
                    row_base_addr = buf_base + row_in_buf * Int32(self.head_dim * 4)
                for n in cutlass.range_constexpr(cute.size(output_mn.shape[1])):
                    col = output_coordinates[m, n][1]
                    st_shared_f32(
                        row_base_addr + col * Int32(4), Float32(output_mn[m, n])
                    )
            cute.arch.sync_threads()
            warp_id = thread // Int32(32)
            lane = thread % Int32(32)
            signs_addr = Int64(rht_v_signs.toint())
            for r_iter in cutlass.range_constexpr(
                (self.tile_m + self.pv_warps - 1) // self.pv_warps
            ):
                m_row = warp_id + Int32(r_iter * self.pv_warps)
                if m_row < Int32(self.tile_m):
                    if const_expr(self.rows_per_cta == 1):
                        valid_row = m_row < Int32(self.heads_per_kv)
                        query_row = pass_row
                        query_head = first_query_head + m_row
                    else:
                        slot = m_row // Int32(self.slot_m)
                        local_head = m_row - slot * Int32(self.slot_m)
                        valid_row = (slot < slots_per_pass) & (
                            local_head < Int32(self.heads_per_kv)
                        )
                        query_row = pass_row + slot
                        query_head = first_query_head + local_head
                    if valid_row:
                        if const_expr(self.tile_m <= half_rows):
                            row_base_addr = s_out_lo_addr + m_row * Int32(
                                self.head_dim * 4
                            )
                        else:
                            is_hi = m_row >= Int32(half_rows)
                            row_in_buf = cutlass.select_(
                                is_hi, m_row - Int32(half_rows), m_row
                            )
                            buf_base = cutlass.select_(
                                is_hi, s_out_hi_addr, s_out_lo_addr
                            )
                            row_base_addr = buf_base + row_in_buf * Int32(
                                self.head_dim * 4
                            )
                        vals = cute.make_rmem_tensor((8,), Float32)
                        for j in cutlass.range_constexpr(8):
                            vals[j] = ld_shared_f32(
                                row_base_addr + (lane + Int32(32 * j)) * Int32(4)
                            )
                        rht_bms_head_strided32(
                            vals, signs_addr, lane, 256, inverse=True
                        )
                        output_base = (
                            query_row.to(Int64) * Int64(self.q_heads)
                            + query_head.to(Int64)
                        ) * Int64(self.head_dim)
                        for j in cutlass.range_constexpr(8):
                            output[
                                output_base + (lane + Int32(32 * j)).to(Int64)
                            ] = BFloat16(vals[j])
        elif const_expr(self.rows_per_cta == 1):
            output_base = (
                pass_row.to(Int64) * Int64(self.q_heads)
                if const_expr(self.direct_output)
                else (pass_row.to(Int64) * splits.to(Int64) + split.to(Int64))
                * Int64(self.q_heads)
            ) * Int64(self.head_dim)
            for m in cutlass.range_constexpr(cute.size(output_mn.shape[0])):
                scale = Float32(shared_row_scale[output_coordinates[m, 0][0]])
                output_mn[m, None].store(output_mn[m, None].load() * scale)
                for n in cutlass.range_constexpr(cute.size(output_mn.shape[1])):
                    coordinate = output_coordinates[m, n]
                    if coordinate[0] < Int32(self.heads_per_kv):
                        query_head = first_query_head + coordinate[0]
                        offset = (
                            output_base
                            + query_head.to(Int64) * Int64(self.head_dim)
                            + coordinate[1].to(Int64)
                        )
                        if const_expr(self.direct_output):
                            output[offset] = BFloat16(output_mn[m, n])
                        else:
                            partial_output[offset] = Float32(output_mn[m, n])
        else:
            for m in cutlass.range_constexpr(cute.size(output_mn.shape[0])):
                m_row = output_coordinates[m, 0][0]
                slot = m_row // Int32(self.slot_m)
                local_head = m_row - slot * Int32(self.slot_m)
                scale = Float32(shared_row_scale[m_row])
                output_mn[m, None].store(output_mn[m, None].load() * scale)
                if (slot < slots_per_pass) & (
                    local_head < Int32(self.heads_per_kv)
                ):
                    query_row = pass_row + slot
                    query_head = first_query_head + local_head
                    output_base = (
                        query_row.to(Int64) * Int64(self.q_heads)
                        if const_expr(self.direct_output)
                        else (
                            query_row.to(Int64) * splits.to(Int64)
                            + split.to(Int64)
                        )
                        * Int64(self.q_heads)
                    ) * Int64(self.head_dim) + query_head.to(Int64) * Int64(
                        self.head_dim
                    )
                    for n in cutlass.range_constexpr(
                        cute.size(output_mn.shape[1])
                    ):
                        coordinate = output_coordinates[m, n]
                        offset = output_base + coordinate[1].to(Int64)
                        if const_expr(self.direct_output):
                            output[offset] = BFloat16(output_mn[m, n])
                        else:
                            partial_output[offset] = Float32(output_mn[m, n])

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_descale: cute.Pointer,
        v_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
        rows: Int32,
        splits: Int32,
        query_layout: cute.ComposedLayout,
        key_layout: cute.ComposedLayout,
        value_layout: cute.ComposedLayout,
        probability_layout: cute.ComposedLayout,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        live_rows_ptr: cute.Pointer | None = None,
        rht_v_signs: cute.Pointer | None = None,
    ) -> None:
        row_group_idx, kv_head_idx, split_idx = cute.arch.block_idx()
        live = rows
        if const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
            if const_expr(self.rows_per_cta == 1):
                if Int32(row_group_idx) >= live:
                    exit_thread()
            else:
                if Int32(row_group_idx) * Int32(self.rows_per_cta) >= live:
                    exit_thread()
        thread_idx, _, _ = cute.arch.thread_idx()
        thread = Int32(thread_idx)
        split = Int32(split_idx)
        kv_head = Int32(kv_head_idx)
        selection_group = kv_head // Int32(self.kv_heads // self.selection_groups)

        k_scale = Float32(1.0)
        v_scale = Float32(1.0)
        if const_expr(self.kv_is_fp8 and self.inline_scale_offsets is None):
            k_scale = Float32(k_descale[0])
            v_scale = Float32(v_descale[0])

        allocator = cutlass.utils.SmemAllocator()
        shared_query = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=query_layout,
            byte_alignment=1024,
        )
        shared_key = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=key_layout,
            byte_alignment=1024,
        )
        shared_value = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=value_layout,
            byte_alignment=1024,
        )
        shared_probability = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=probability_layout,
            byte_alignment=1024,
        )
        shared_row_scale = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.tile_m,), stride=(1,)),
            byte_alignment=16,
        )
        key_bases = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((self.base_stages, self.tile_n), stride=(self.tile_n, 1)),
            byte_alignment=16,
        )
        value_bases = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((self.base_stages, self.tile_n), stride=(self.tile_n, 1)),
            byte_alignment=16,
        )
        tile_flags = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.tile_count,), stride=(1,)),
            byte_alignment=4,
        )
        active_tiles = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.tile_count,), stride=(1,)),
            byte_alignment=4,
        )
        shared_num_extra = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((1,), stride=(1,)),
            byte_alignment=4,
        )
        s_k_raw_addr = Int32(0)
        s_v_raw_addr = Int32(0)
        s_k_meta_addr = Int32(0)
        s_v_meta_addr = Int32(0)
        s_k_mu_f32_addr = Int32(0)
        s_v_mu_f32_addr = Int32(0)
        key_hdr_bases = None
        value_hdr_bases = None
        key_tok_hdr_slot = None
        value_tok_hdr_slot = None
        key_hdr_num_uniq = None
        value_hdr_num_uniq = None
        if const_expr(self.int_layout is not None):
            v_raw_layout = (
                self.int_value_layout if const_expr(self.int_value_layout is not None) else self.int_layout
            )
            k_raw_bytes = self.tile_n * self.int_layout.k_head_payload_bytes
            v_raw_bytes = self.tile_n * (
                v_raw_layout.k_head_payload_bytes
                if const_expr(self.int_value_layout is not None)
                else v_raw_layout.v_head_payload_bytes
            )
            shared_key_raw = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((k_raw_bytes,), stride=(1,)),
                byte_alignment=16,
            )
            shared_value_raw = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((v_raw_bytes,), stride=(1,)),
                byte_alignment=16,
            )
            shared_key_meta = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((self.tile_n * 16,), stride=(1,)),
                byte_alignment=16,
            )
            shared_value_meta = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((self.tile_n * 16,), stride=(1,)),
                byte_alignment=16,
            )
            s_k_raw_addr = shared_ptr_to_u32(shared_key_raw.iterator)
            s_v_raw_addr = shared_ptr_to_u32(shared_value_raw.iterator)
            s_k_meta_addr = shared_ptr_to_u32(shared_key_meta.iterator)
            s_v_meta_addr = shared_ptr_to_u32(shared_value_meta.iterator)
            if const_expr(self.k_hdr_layout is not None):
                key_hdr_bases = allocator.allocate_tensor(
                    element_type=Int64,
                    layout=cute.make_layout((self.base_stages, self.tile_n), stride=(self.tile_n, 1)),
                    byte_alignment=16,
                )
                key_tok_hdr_slot = allocator.allocate_tensor(
                    element_type=Uint8,
                    layout=cute.make_layout((self.base_stages, self.tile_n), stride=(self.tile_n, 1)),
                    byte_alignment=16,
                )
                key_hdr_num_uniq = allocator.allocate_tensor(
                    element_type=Int32,
                    layout=cute.make_layout((self.base_stages,), stride=(1,)),
                    byte_alignment=4,
                )
            if const_expr(
                (self.v_hdr_layout is not None) and (not self.shared_hdr_bases)
            ):
                value_hdr_bases = allocator.allocate_tensor(
                    element_type=Int64,
                    layout=cute.make_layout((self.base_stages, self.tile_n), stride=(self.tile_n, 1)),
                    byte_alignment=16,
                )
                value_tok_hdr_slot = allocator.allocate_tensor(
                    element_type=Uint8,
                    layout=cute.make_layout((self.base_stages, self.tile_n), stride=(self.tile_n, 1)),
                    byte_alignment=16,
                )
                value_hdr_num_uniq = allocator.allocate_tensor(
                    element_type=Int32,
                    layout=cute.make_layout((self.base_stages,), stride=(1,)),
                    byte_alignment=4,
                )
            if const_expr(self.k_is_bms):
                shared_key_mu_f32 = allocator.allocate_tensor(
                    element_type=Uint8,
                    layout=cute.make_layout(
                        (self.bms_f32_cap * self.head_dim * 4,), stride=(1,)
                    ),
                    byte_alignment=16,
                )
                s_k_mu_f32_addr = shared_ptr_to_u32(shared_key_mu_f32.iterator)
            if const_expr(self.v_is_bms):
                shared_value_mu_f32 = allocator.allocate_tensor(
                    element_type=Uint8,
                    layout=cute.make_layout(
                        (self.bms_f32_cap * self.head_dim * 4,), stride=(1,)
                    ),
                    byte_alignment=16,
                )
                s_v_mu_f32_addr = shared_ptr_to_u32(shared_value_mu_f32.iterator)
        elif const_expr(self.async_fp8):
            fp8_raw_bytes = self.tile_n * self.head_dim
            shared_key_raw = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((fp8_raw_bytes,), stride=(1,)),
                byte_alignment=16,
            )
            shared_value_raw = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((fp8_raw_bytes,), stride=(1,)),
                byte_alignment=16,
            )
            s_k_raw_addr = shared_ptr_to_u32(shared_key_raw.iterator)
            s_v_raw_addr = shared_ptr_to_u32(shared_value_raw.iterator)
            if const_expr(self.inline_scale_offsets is not None):
                shared_key_meta = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout((self.tile_n,), stride=(1,)),
                    byte_alignment=16,
                )
                shared_value_meta = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout((self.tile_n,), stride=(1,)),
                    byte_alignment=16,
                )
                s_k_meta_addr = shared_ptr_to_u32(shared_key_meta.iterator)
                s_v_meta_addr = shared_ptr_to_u32(shared_value_meta.iterator)

        tile_count = Int32(self.tile_count)
        tiles_per_split = (tile_count - split + splits - Int32(1)) // splits
        qk_thread = thread % Int32(self.qk_warps * 32)
        thread_mma_qk = tiled_mma_qk.get_slice(qk_thread)
        thread_mma_pv = tiled_mma_pv.get_slice(thread)
        register_query = thread_mma_qk.make_fragment_A(
            thread_mma_qk.partition_A(shared_query)
        )
        register_key = thread_mma_qk.make_fragment_B(
            thread_mma_qk.partition_B(shared_key)
        )
        shared_value_transposed = layout_utils.transpose_view(shared_value)
        register_probability = thread_mma_pv.make_fragment_A(
            thread_mma_pv.partition_A(shared_probability)
        )
        register_value = thread_mma_pv.make_fragment_B(
            thread_mma_pv.partition_B(shared_value_transposed)
        )
        copy_atom_query_key = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
            BFloat16,
        )
        copy_atom_value = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
            BFloat16,
        )
        copy_query = cute.make_tiled_copy_A(
            copy_atom_query_key, tiled_mma_qk
        ).get_slice(qk_thread)
        copy_key = cute.make_tiled_copy_B(copy_atom_query_key, tiled_mma_qk).get_slice(
            qk_thread
        )
        copy_probability = cute.make_tiled_copy_A(
            copy_atom_query_key, tiled_mma_pv
        ).get_slice(thread)
        copy_value = cute.make_tiled_copy_B(copy_atom_value, tiled_mma_pv).get_slice(
            thread
        )
        copy_source_query = copy_query.partition_S(shared_query)
        copy_source_key = copy_key.partition_S(shared_key)
        copy_source_probability = copy_probability.partition_S(shared_probability)
        copy_source_value = copy_value.partition_S(shared_value_transposed)
        accumulator_output = cute.make_rmem_tensor(
            thread_mma_pv.partition_shape_C((self.tile_m, self.head_dim)),
            Float32,
        )
        score_layout = thread_mma_qk.partition_C(
            cute.make_identity_tensor((self.tile_m, self.tile_n))
        ).layout
        score_mn_layout = layout_utils.convert_layout_acc_mn(score_layout)
        score_scale = Float32(softmax_scale * Float32(_LOG2_E))
        if const_expr(self.kv_is_fp8):
            score_scale *= k_scale
        softmax = Softmax.create(
            score_scale,
            cute.size(score_mn_layout.shape[0]),
            arch=120,
        )
        first_query_head = kv_head * Int32(self.heads_per_kv)

        if const_expr(self.rows_per_cta == 1):
            row = Int32(row_group_idx)
            self._run_pass(
                row,
                Int32(1),
                split,
                splits,
                kv_head,
                selection_group,
                first_query_head,
                tiles_per_split,
                thread,
                qk_thread,
                query,
                key_cache,
                value_cache,
                block_table,
                request_ids,
                selected_positions,
                query_positions,
                partial_output,
                partial_lse,
                output,
                num_cache_pages,
                table_batch,
                table_width,
                v_scale,
                shared_query,
                shared_key,
                shared_value,
                s_k_raw_addr,
                s_v_raw_addr,
                s_k_meta_addr,
                s_v_meta_addr,
                s_k_mu_f32_addr,
                s_v_mu_f32_addr,
                shared_probability,
                shared_row_scale,
                key_bases,
                value_bases,
                key_hdr_bases,
                value_hdr_bases,
                key_tok_hdr_slot,
                value_tok_hdr_slot,
                key_hdr_num_uniq,
                value_hdr_num_uniq,
                tile_flags,
                active_tiles,
                shared_num_extra,
                tiled_mma_qk,
                tiled_mma_pv,
                register_query,
                register_key,
                register_probability,
                register_value,
                copy_query,
                copy_key,
                copy_probability,
                copy_value,
                copy_source_query,
                copy_source_key,
                copy_source_probability,
                copy_source_value,
                accumulator_output,
                softmax,
                rht_v_signs=rht_v_signs,
            )
        else:
            shared_warp_mismatch = allocator.allocate_tensor(
                element_type=Int32,
                layout=cute.make_layout((self.pv_warps,), stride=(1,)),
                byte_alignment=16,
            )
            row_base = Int32(row_group_idx) * Int32(self.rows_per_cta)
            remaining_rows = live - row_base
            active_rows = cutlass.select_(
                remaining_rows < Int32(self.rows_per_cta),
                remaining_rows,
                Int32(self.rows_per_cta),
            )
            pass_count = cutlass.select_(
                active_rows > Int32(0), Int32(1), Int32(0)
            )
            slots_per_pass = active_rows
            if active_rows > Int32(1):
                req0 = request_ids[row_base].to(Int64)
                qpos0 = query_positions[row_base].to(Int64)
                pos_base0 = (
                    row_base.to(Int64) * Int64(self.selection_groups)
                    + selection_group.to(Int64)
                ) * Int64(self.selection_width)
                local_mismatch = Int32(0)
                for s_idx in cutlass.range_constexpr(self.rows_per_cta - 1):
                    s = s_idx + 1
                    if Int32(s) < active_rows:
                        row_s = row_base + Int32(s)
                        if (request_ids[row_s].to(Int64) != req0) | (
                            query_positions[row_s].to(Int64) != qpos0
                        ):
                            local_mismatch = Int32(1)
                if local_mismatch == Int32(0):
                    if const_expr(self.selection_width % 4 == 0):
                        groups_per_tile = self.tile_n // 4
                        check_total = tiles_per_split * Int32(groups_per_tile)
                        for check_iter in cutlass.range(
                            (check_total + Int32(self.threads) - 1)
                            // Int32(self.threads),
                            unroll=1,
                        ):
                            linear = thread + Int32(check_iter * self.threads)
                            if linear < check_total:
                                local_tile = linear // Int32(groups_per_tile)
                                column_group = linear % Int32(groups_per_tile)
                                tile = split + local_tile * splits
                                selected_column = (
                                    tile * Int32(self.tile_n)
                                    + column_group * Int32(4)
                                )
                                if selected_column < Int32(self.selection_width):
                                    w0, w1, w2, w3 = ld_global_nc_v4_u32(
                                        _pointer_as_int64(
                                            selected_positions,
                                            pos_base0 + selected_column.to(Int64),
                                        )
                                    )
                                    for s_idx in cutlass.range_constexpr(
                                        self.rows_per_cta - 1
                                    ):
                                        s = s_idx + 1
                                        if Int32(s) < active_rows:
                                            pos_base_s = (
                                                pos_base0
                                                + Int64(s)
                                                * Int64(self.selection_groups)
                                                * Int64(self.selection_width)
                                            )
                                            u0, u1, u2, u3 = ld_global_nc_v4_u32(
                                                _pointer_as_int64(
                                                    selected_positions,
                                                    pos_base_s
                                                    + selected_column.to(Int64),
                                                )
                                            )
                                            if (
                                                (u0.to(Int32) != w0.to(Int32))
                                                | (u1.to(Int32) != w1.to(Int32))
                                                | (u2.to(Int32) != w2.to(Int32))
                                                | (u3.to(Int32) != w3.to(Int32))
                                            ):
                                                local_mismatch = Int32(1)
                    else:
                        check_total = tiles_per_split * Int32(self.tile_n)
                        for check_iter in cutlass.range(
                            (check_total + Int32(self.threads) - 1)
                            // Int32(self.threads),
                            unroll=1,
                        ):
                            linear = thread + Int32(check_iter * self.threads)
                            if linear < check_total:
                                local_tile = linear // Int32(self.tile_n)
                                column = linear % Int32(self.tile_n)
                                tile = split + local_tile * splits
                                selected_column = (
                                    tile * Int32(self.tile_n) + column
                                )
                                if selected_column < Int32(self.selection_width):
                                    val0 = Int32(
                                        selected_positions[
                                            pos_base0 + selected_column.to(Int64)
                                        ]
                                    )
                                    for s_idx in cutlass.range_constexpr(
                                        self.rows_per_cta - 1
                                    ):
                                        s = s_idx + 1
                                        if Int32(s) < active_rows:
                                            pos_base_s = (
                                                pos_base0
                                                + Int64(s)
                                                * Int64(self.selection_groups)
                                                * Int64(self.selection_width)
                                            )
                                            vals = Int32(
                                                selected_positions[
                                                    pos_base_s
                                                    + selected_column.to(Int64)
                                                ]
                                            )
                                            if vals != val0:
                                                local_mismatch = Int32(1)
                warp_id = thread // Int32(32)
                lane = thread % Int32(32)
                mismatch_ballot = _vote_ballot_sync(local_mismatch)
                if lane == Int32(0):
                    shared_warp_mismatch[warp_id] = _popc_u32(mismatch_ballot)
                cute.arch.sync_threads()
                any_mismatch = Int32(0)
                for w in cutlass.range_constexpr(self.pv_warps):
                    any_mismatch = any_mismatch | Int32(shared_warp_mismatch[w])
                if any_mismatch != Int32(0):
                    pass_count = active_rows
                    slots_per_pass = Int32(1)

            for pass_idx in cutlass.range(pass_count, unroll=1):
                if pass_idx > Int32(0):
                    cute.arch.sync_threads()
                pass_row = row_base + pass_idx
                self._run_pass(
                    pass_row,
                    slots_per_pass,
                    split,
                    splits,
                    kv_head,
                    selection_group,
                    first_query_head,
                    tiles_per_split,
                    thread,
                    qk_thread,
                    query,
                    key_cache,
                    value_cache,
                    block_table,
                    request_ids,
                    selected_positions,
                    query_positions,
                    partial_output,
                    partial_lse,
                    output,
                    num_cache_pages,
                    table_batch,
                    table_width,
                    v_scale,
                    shared_query,
                    shared_key,
                    shared_value,
                    s_k_raw_addr,
                    s_v_raw_addr,
                    s_k_meta_addr,
                    s_v_meta_addr,
                    s_k_mu_f32_addr,
                    s_v_mu_f32_addr,
                    shared_probability,
                    shared_row_scale,
                    key_bases,
                    value_bases,
                    key_hdr_bases,
                    value_hdr_bases,
                    key_tok_hdr_slot,
                    value_tok_hdr_slot,
                    key_hdr_num_uniq,
                    value_hdr_num_uniq,
                    tile_flags,
                    active_tiles,
                    shared_num_extra,
                    tiled_mma_qk,
                    tiled_mma_pv,
                    register_query,
                    register_key,
                    register_probability,
                    register_value,
                    copy_query,
                    copy_key,
                    copy_probability,
                    copy_value,
                    copy_source_query,
                    copy_source_key,
                    copy_source_probability,
                    copy_source_value,
                    accumulator_output,
                    softmax,
                    rht_v_signs=rht_v_signs,
                )


class _SparseGqaMergeKernel:
    """Merge FP32 split-softmax partials into caller-owned BF16 output."""

    def __init__(self, *, q_heads: int, head_dim: int = _HEAD_DIM) -> None:
        self.q_heads = int(q_heads)
        self.head_dim = int(head_dim)

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(partial_output, partial_lse, output, splits).launch(
            grid=(self.q_heads, rows, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        splits: Int32,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        query_head, row, _ = cute.arch.block_idx()
        if const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        thread, _, _ = cute.arch.thread_idx()
        thread_i = Int32(thread)
        row_i = Int64(row)
        head_i = Int64(query_head)
        lane = thread_i % Int32(32)
        warp_id = thread_i // Int32(32)
        weights = cute.make_rmem_tensor((_NUM_SPLITS // 32,), Float32)
        local_maximum = Float32(-Float32.inf)
        for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
            split = lane + Int32(slot * 32)
            weight = Float32(-Float32.inf)
            if split < splits:
                offset = (row_i * splits.to(Int64) + split.to(Int64)) * Int64(
                    self.q_heads
                ) + head_i
                weight = Float32(partial_lse[offset])
            weights[slot] = weight
            local_maximum = fmax(local_maximum, weight)
        maximum = warp_reduce(local_maximum, fmax)

        local_denominator = Float32(0.0)
        for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
            weight = Float32(0.0)
            if weights[slot] > Float32(-Float32.inf):
                weight = _exp2_approx(
                    (Float32(weights[slot]) - maximum) * Float32(_LOG2_E)
                )
            weights[slot] = weight
            local_denominator += weight
        denominator = warp_reduce(local_denominator, _add)
        inverse = Float32(0.0)
        if denominator > Float32(0.0):
            inverse = Float32(1.0) / denominator

        allocator = cutlass.utils.SmemAllocator()
        shared_weights = allocator.allocate_tensor(
            Float32,
            layout=cute.make_layout((_NUM_SPLITS,), stride=(1,)),
            byte_alignment=16,
        )
        if warp_id == Int32(0):
            for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
                shared_weights[lane + Int32(slot * 32)] = weights[slot]
        cute.arch.sync_threads()

        # Adjacent lanes load adjacent head dimensions. Preserve the original
        # split-pair accumulation and ascending butterfly reduction order.
        for tile in cutlass.range_constexpr((self.head_dim + _THREADS - 1) // _THREADS):
            dimension = thread_i + Int32(tile * _THREADS)
            partials = cute.make_rmem_tensor((32,), Float32)
            for split_lane in cutlass.range_constexpr(32):
                total = Float32(0.0)
                for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
                    split = Int32(split_lane + slot * 32)
                    if (split < splits) & (dimension < Int32(self.head_dim)):
                        offset = (
                            (row_i * splits.to(Int64) + split.to(Int64))
                            * Int64(self.q_heads)
                            + head_i
                        ) * Int64(self.head_dim) + dimension.to(Int64)
                        total += Float32(partial_output[offset]) * Float32(
                            shared_weights[split]
                        )
                partials[split_lane] = total
            for stage in cutlass.range_constexpr(5):
                for group in cutlass.range_constexpr(32 // (2 << stage)):
                    left = group * (2 << stage)
                    right = left + (1 << stage)
                    partials[left] = Float32(partials[left]) + Float32(partials[right])
            output_offset = (row_i * Int64(self.q_heads) + head_i) * Int64(
                self.head_dim
            ) + dimension.to(Int64)
            if dimension < Int32(self.head_dim):
                output[output_offset] = BFloat16(Float32(partials[0]) * inverse)


class _CooperativeSparseGqaMergeKernel(_SparseGqaMergeKernel):
    """Distribute each ordered split reduction across four warps and dimension tiles."""

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(partial_output, partial_lse, output, splits).launch(
            grid=(self.q_heads, rows, self.head_dim // 32),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        splits: Int32,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        query_head, row, tile = cute.arch.block_idx()
        if const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        thread, _, _ = cute.arch.thread_idx()
        lane = Int32(thread) % Int32(32)
        warp = Int32(thread) // Int32(32)
        row_i, head_i = Int64(row), Int64(query_head)
        weights = cute.make_rmem_tensor((2,), Float32)
        maximum = Float32(-Float32.inf)
        for slot in cutlass.range_constexpr(2):
            split = lane + Int32(slot * 32)
            weight = Float32(-Float32.inf)
            if split < splits:
                offset = (row_i * splits.to(Int64) + split.to(Int64)) * Int64(
                    self.q_heads
                ) + head_i
                weight = Float32(partial_lse[offset])
            weights[slot] = weight
            maximum = fmax(maximum, weight)
        maximum = warp_reduce(maximum, fmax)
        denominator = Float32(0.0)
        for slot in cutlass.range_constexpr(2):
            weight = Float32(0.0)
            if weights[slot] > Float32(-Float32.inf):
                weight = _exp2_approx(
                    (Float32(weights[slot]) - maximum) * Float32(_LOG2_E)
                )
            weights[slot] = weight
            denominator += weight
        denominator = warp_reduce(denominator, _add)
        inverse = Float32(0.0)
        if denominator > Float32(0.0):
            inverse = Float32(1.0) / denominator

        allocator = cutlass.utils.SmemAllocator()
        shared_weights = allocator.allocate_tensor(
            Float32,
            layout=cute.make_layout((64,), stride=(1,)),
            byte_alignment=16,
        )
        shared_partials = allocator.allocate_tensor(
            Float32,
            layout=cute.make_layout((4, 32), stride=(32, 1)),
            byte_alignment=16,
        )
        if warp == Int32(0):
            for slot in cutlass.range_constexpr(2):
                shared_weights[lane + Int32(slot * 32)] = weights[slot]
        cute.arch.sync_threads()

        dimension = Int64(tile) * Int64(32) + lane.to(Int64)
        partials = cute.make_rmem_tensor((8,), Float32)
        for local in cutlass.range_constexpr(8):
            total = Float32(0.0)
            for slot in cutlass.range_constexpr(2):
                split = warp * Int32(8) + Int32(local + slot * 32)
                if split < splits:
                    offset = (
                        (row_i * splits.to(Int64) + split.to(Int64))
                        * Int64(self.q_heads)
                        + head_i
                    ) * Int64(self.head_dim) + dimension
                    total += Float32(partial_output[offset]) * Float32(
                        shared_weights[split]
                    )
            partials[local] = total
        # Pair s with s+32; ascending butterfly stages 0..2 stay warp-local.
        for stage in cutlass.range_constexpr(3):
            for group in cutlass.range_constexpr(8 // (2 << stage)):
                left = group * (2 << stage)
                partials[left] = Float32(partials[left]) + Float32(
                    partials[left + (1 << stage)]
                )
        shared_partials[warp, lane] = partials[0]
        cute.arch.sync_threads()
        if warp == Int32(0):
            # Stages 3 and 4 join the four warp-owned contiguous groups.
            column = lane
            low = Float32(shared_partials[0, column]) + Float32(
                shared_partials[1, column]
            )
            high = Float32(shared_partials[2, column]) + Float32(
                shared_partials[3, column]
            )
            dimension = Int64(tile) * Int64(32) + column.to(Int64)
            offset = (row_i * Int64(self.q_heads) + head_i) * Int64(
                self.head_dim
            ) + dimension
            output[offset] = BFloat16((low + high) * inverse)


class _ShapeAdaptiveSparseGqaMergeKernel:
    """Trade split parallelism for independent query rows in one compiled callable."""

    def __init__(self, *, q_heads: int, head_dim: int = _HEAD_DIM) -> None:
        self.q_heads = q_heads
        self.head_dim = int(head_dim)
        self.serial = _SparseGqaMergeKernel(q_heads=q_heads, head_dim=head_dim)
        self.cooperative = _CooperativeSparseGqaMergeKernel(q_heads=q_heads, head_dim=head_dim)

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        # Independent query rows supply parallelism without multiplying CTAs
        # across head dimensions. Both branches preserve the same reduction tree.
        if rows > splits:
            self.serial.kernel(partial_output, partial_lse, output, splits).launch(
                grid=(self.q_heads, rows, 1),
                block=(_THREADS, 1, 1),
                stream=stream,
            )
        else:
            self.cooperative.kernel(partial_output, partial_lse, output, splits).launch(
                grid=(self.q_heads, rows, self.head_dim // 32),
                block=(_THREADS, 1, 1),
                stream=stream,
            )


_MERGE_KERNEL = _ShapeAdaptiveSparseGqaMergeKernel


def _cache_key(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    *,
    direct_output: bool,
    kv_warps: int,
    selection_width: int = _SELECTION_WIDTH,
    selection_groups: int = 1,
) -> tuple[object, ...]:
    device_index = query.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return (
        int(device_index),
        int(query.shape[1]),
        int(key_cache.shape[2]),
        int(request_ids.element_size() * 8),
        key_cache.dtype,
        int(key_cache.shape[1]),
        tuple(map(int, key_cache.stride()[:3])),
        tuple(map(int, value_cache.stride()[:3])),
        bool(direct_output),
        int(kv_warps),
        int(selection_width),
        int(query.shape[2]),
        int(selection_groups),
    )


def _pointer(
    tensor: torch.Tensor,
    dtype: type[cutlass.Numeric],
) -> cute.Pointer:
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _fake_pointer(dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        16,
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _compile(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    direct_output: bool,
    kv_warps: int,
    selection_width: int = _SELECTION_WIDTH,
    selection_groups: int = 1,
) -> tuple[tuple[object, ...], Callable[..., None]]:
    key = _cache_key(
        query,
        key_cache,
        value_cache,
        request_ids,
        direct_output=direct_output,
        kv_warps=kv_warps,
        selection_width=selection_width,
        selection_groups=selection_groups,
    )
    with _LOCK:
        cached = _KERNEL_CACHE.get(key)
        if cached is not None:
            return key, cached
        (
            _,
            q_heads,
            kv_heads,
            request_id_bits,
            kv_dtype,
            page_size,
            key_strides,
            value_strides,
            direct_output,
            kv_warps,
            selection_width,
            head_dim,
            selection_groups,
        ) = key
        request_id_type = Int32 if request_id_bits == 32 else Int64
        kv_type = Float8E4M3FN if kv_dtype == torch.float8_e4m3fn else BFloat16
        from .forward_extend_generic import PagedForwardKernel

        kernel = PagedForwardKernel.selected_positions(
            q_heads=q_heads,
            kv_heads=kv_heads,
            kv_is_fp8=kv_dtype == torch.float8_e4m3fn,
            direct_output=direct_output,
            kv_warps=kv_warps,
            page_size=page_size,
            key_strides=key_strides,
            value_strides=value_strides,
            selection_width=selection_width,
            head_dim=head_dim,
            selection_groups=selection_groups,
        )
        with torch.cuda.device(key[0]):
            raise_if_kernel_resolution_frozen(
                "cute.compile",
                target=kernel,
                cache_key=key,
            )
            raw = b12x_compile(
                kernel,
                _fake_pointer(BFloat16),
                _fake_pointer(kv_type),
                _fake_pointer(kv_type),
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(Int32),
                _fake_pointer(request_id_type),
                _fake_pointer(Int32),
                _fake_pointer(Int64),
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(BFloat16),
                Int64(1),
                Int64(1),
                Int64(1),
                Float32(1.0),
                Int32(1),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.paged.selected_forward",
                    6,
                    (
                        q_heads,
                        kv_heads,
                        request_id_bits,
                        str(kv_dtype),
                        page_size,
                        key_strides,
                        value_strides,
                        direct_output,
                        kv_warps,
                        selection_width,
                        head_dim,
                        selection_groups,
                    ),
                    labels=(
                        "q_heads",
                        "kv_heads",
                        "request_id_bits",
                        "kv_dtype",
                        "page_size",
                        "key_strides",
                        "value_strides",
                        "direct_output",
                        "kv_warps",
                        "selection_width",
                        "head_dim",
                        "selection_groups",
                    ),
                ),
            )
        _KERNEL_CACHE[key] = raw
        return key, raw


def precompile_sparse_gqa_split(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    selection_width: int = _SELECTION_WIDTH,
    selection_groups: int = 1,
) -> None:
    """Compile the caller's planned selection capacity without storage writes."""
    with torch.cuda.device(query.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "CuTe sparse GQA compilation is forbidden during capture"
            )
        _compile(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            request_ids=request_ids,
            direct_output=False,
            kv_warps=2,
            selection_width=selection_width,
            selection_groups=selection_groups,
        )


def launch_sparse_gqa_split(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    softmax_scale: float,
    splits: int,
) -> None:
    """Launch the specialized split core without allocation or fallback."""
    key = _cache_key(
        query,
        key_cache,
        value_cache,
        request_ids,
        direct_output=False,
        kv_warps=2,
        selection_width=int(selected_positions.shape[-1]),
        selection_groups=(int(selected_positions.shape[1]) if selected_positions.ndim == 3 else 1),
    )
    with torch.cuda.device(query.device):
        capturing = torch.cuda.is_current_stream_capturing()
        with _LOCK:
            raw = _KERNEL_CACHE.get(key)
            warmed = raw is not None and _WARMED.get(key) is raw
        if capturing and (raw is None or not warmed):
            raise RuntimeError(
                "CuTe sparse GQA must be compiled and warm-run before CUDA graph "
                "capture"
            )
        if raw is None:
            key, raw = _compile(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                request_ids=request_ids,
                direct_output=False,
                kv_warps=2,
                selection_width=int(selected_positions.shape[-1]),
                selection_groups=(int(selected_positions.shape[1]) if selected_positions.ndim == 3 else 1),
            )
        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        kv_type = Float8E4M3FN if key_cache.dtype == torch.float8_e4m3fn else BFloat16
        run_compiled(
            raw,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32),
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32),
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _pointer(partial_output, Float32),
                _pointer(partial_lse, Float32),
                _fake_pointer(BFloat16),
                int(key_cache.shape[0]),
                int(block_table.shape[0]),
                int(block_table.shape[1]),
                float(softmax_scale),
                int(query.shape[0]),
                int(splits),
                current_cuda_stream(),
            ),
        )
    if not capturing:
        with _LOCK:
            if _KERNEL_CACHE.get(key) is raw:
                _WARMED[key] = raw


def launch_selected_paged_gqa_direct(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    output: torch.Tensor,
    softmax_scale: float,
    kv_warps: int,
) -> None:
    """Launch direct selected-position paged attention without split scratch."""
    kv_warps = int(kv_warps)
    key = _cache_key(
        query,
        key_cache,
        value_cache,
        request_ids,
        direct_output=True,
        kv_warps=kv_warps,
        selection_width=int(selected_positions.shape[-1]),
        selection_groups=(int(selected_positions.shape[1]) if selected_positions.ndim == 3 else 1),
    )
    with torch.cuda.device(query.device):
        capturing = torch.cuda.is_current_stream_capturing()
        with _LOCK:
            raw = _KERNEL_CACHE.get(key)
            warmed = raw is not None and _WARMED.get(key) is raw
        if capturing and (raw is None or not warmed):
            raise RuntimeError(
                "selected-position paged attention must be compiled and warm-run "
                "before CUDA graph capture"
            )
        if raw is None:
            key, raw = _compile(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                request_ids=request_ids,
                direct_output=True,
                kv_warps=kv_warps,
                selection_width=int(selected_positions.shape[-1]),
                selection_groups=(int(selected_positions.shape[1]) if selected_positions.ndim == 3 else 1),
            )
        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        kv_type = Float8E4M3FN if key_cache.dtype == torch.float8_e4m3fn else BFloat16
        run_compiled(
            raw,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32),
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32),
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _pointer(output, BFloat16),
                int(key_cache.shape[0]),
                int(block_table.shape[0]),
                int(block_table.shape[1]),
                float(softmax_scale),
                int(query.shape[0]),
                1,
                current_cuda_stream(),
            ),
        )
    if not capturing:
        with _LOCK:
            if _KERNEL_CACHE.get(key) is raw:
                _WARMED[key] = raw


def launch_sparse_gqa_merge(
    *,
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    output: torch.Tensor,
    rows: int,
    splits: int,
) -> None:
    """Merge the Qwen split layout without allocation or fallback."""
    device_index = partial_output.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    q_heads = int(partial_output.shape[2])
    head_dim = int(partial_output.shape[3])
    if head_dim not in (192, 256):
        raise ValueError("selected-position merge head_dim must be 192 or 256")
    key = (int(device_index), q_heads, head_dim, _MERGE_KERNEL.__name__)
    with torch.cuda.device(device_index):
        capturing = torch.cuda.is_current_stream_capturing()
        with _LOCK:
            raw = _MERGE_CACHE.get(key)
            warmed = raw is not None and _MERGE_WARMED.get(key) is raw
        if capturing and (raw is None or not warmed):
            raise RuntimeError(
                "CuTe sparse GQA merge must be compiled and warm-run before "
                "CUDA graph capture"
            )
        if raw is None:
            kernel = _MERGE_KERNEL(q_heads=q_heads, head_dim=head_dim)
            raise_if_kernel_resolution_frozen(
                "cute.compile",
                target=kernel,
                cache_key=key,
            )
            raw = b12x_compile(
                kernel,
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(BFloat16),
                Int32(1),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.qsa.sparse_gqa_merge",
                    10,
                    key[1:],
                ),
            )
            with _LOCK:
                _MERGE_CACHE[key] = raw
        if compile_only_launches_enabled():
            for program in program_keys(raw):
                record_program(program)
            return raw
        run_compiled(
            raw,
            (
                _pointer(partial_output, Float32),
                _pointer(partial_lse, Float32),
                _pointer(output, BFloat16),
                int(rows),
                int(splits),
                current_cuda_stream(),
            ),
        )
    if not capturing:
        with _LOCK:
            if _MERGE_CACHE.get(key) is raw:
                _MERGE_WARMED[key] = raw


def clear_caches() -> None:
    """Clear process-local compiled and warm-launch state for focused tests."""
    with _LOCK:
        _KERNEL_CACHE.clear()
        _WARMED.clear()
        _MERGE_CACHE.clear()
        _MERGE_WARMED.clear()


__all__ = [
    "clear_caches",
    "launch_selected_paged_gqa_direct",
    "launch_sparse_gqa_split",
    "launch_sparse_gqa_merge",
    "precompile_sparse_gqa_split",
]
