"""High-roofline SM120 MUL1 dense decode engine (K=3/4/5/6/8, bf16/f32/raw_f32).

Unified zero-spill AOT engine (Round 2) featuring:
1. Native bit-exact MUL1 FP16 ``half2`` decode (``dp4a`` + ``prmt`` + ``fma.rn.f16x2``)
   paired with ``mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`` accumulated per
   ``K128``/``K64`` block into canonical FP32 totals (32 fewer decode insns/K128, half
   the inner-loop accumulator registers, and zero-conversion FP16 partial storage).
2. Bit-identical FP16 partial storage for ``k128_per_split == 1`` shapes (halving split-K
   L2 partial read/write traffic), SMEM-coalesced 32-lane partial stores across all row
   buckets (32-row batches when SMEM permits, eliminating 8x half-sector write amplification),
   and dedicated ``s_epi`` SMEM for ``m <= 8`` eliminating pre-store barriers.
3. ``K64`` split-K wave-fitting (e.g. ``v41_q_a_k5`` / ``v41_mtp_q_a_k4`` at 160 CTAs = 1
   SM120 wave) with exact canonical group reduction preserving 100% IEEE-754 bitwise
   invariance across ``m = 1..128``, ``live_rows``, and arbitrary ``cta_limit``.
4. Compile-time-specialized single-launch last-CTA reduction (per-warp barrier-free ``m=1``
   inline H128, 256-byte padded arrival counters with single-fence ``atom.acq_rel.gpu``,
   warp-0 coalesced partial store with ``sync_warp``, and 8-warp cooperative multi-row
   reduction for ``m <= 4``) plus multi-row cooperative ``kernel_reduce_egress_gw``
   (``r_cta in {1, 2, 4}``) for parallel FP16 partial reduction.
5. Strictly 64-bit ``Int64`` pool/row/buffer offset addressing (0 Gate 4B AST warnings)
   and ``STACK=0, LOCAL=0, LDL/STL=0`` across every generated SM120 kernel.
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
_MUL1_F16_ACC = 0x00006400
_MUL1_F16_KINV = 0x1EEE1EEE
_MUL1_F16_KBIAS = 0xC931C931
_INV_SQRT_128 = 0.08838834764831845


# ---------------------------------------------------------------------------
# Low-level PTX memory, MMA, ldmatrix, sync, atomic, H128, and MUL1 decode ops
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
def _pack_f32x2_to_f16x2_rn(x0: Float32, x1: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x0).ir_value(loc=loc, ip=ip), Float32(x1).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f16_mma_m16n8k16_f16(
    c01: Uint32, c23: Uint32,
    a0: Uint32, a1: Uint32, a2: Uint32, a3: Uint32,
    b0: Uint32, b1: Uint32,
    *, loc=None, ip=None,
):
    """SM120 2x-rate FP16xFP16->FP16 Tensor Core MMA (8 cycles/subcore)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Uint32(c01).ir_value(loc=loc, ip=ip),
            Uint32(c23).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{$0, $1}, {$2, $3, $4, $5}, {$6, $7}, {$8, $9};",
        "=r,=r,r,r,r,r,r,r,r,r",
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
def _f16_mma_m16n8k16_f32(
    c0: Float32, c1: Float32, c2: Float32, c3: Float32,
    a0: Uint32, a1: Uint32, a2: Uint32, a3: Uint32,
    b0: Uint32, b1: Uint32,
    *, loc=None, ip=None,
):
    """FP16xFP16->FP32 Tensor Core MMA."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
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
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _cp_async_ca_16b_zero(
    smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None
) -> None:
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
def _cp_async_ca_16b(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None) -> None:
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
def _ld_shared_v2_u32(addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u32 {$0, $1}, [$2];",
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
def _st_shared_u32_off(addr: Int32, offset: cutlass.Constexpr, val: Uint32, *, loc=None, ip=None):
    off = int(offset)
    addr_op = f"[$0 + {off}]" if off else "[$0]"
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        f"st.shared.u32 {addr_op}, $1;",
        "r,r",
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
def _st_global_cg_u32(addr: Int64, v0: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(v0).ir_value(loc=loc, ip=ip)],
        "st.global.cg.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cg_v2_u32(addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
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
def _st_global_cg_v4_f32(
    addr: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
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
def _ld_global_cg_v2_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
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
def _fence_and_atomic_add_u32(addr: Int64, inc: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(inc).ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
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


def _mul1_quad_to_f16x2_ptx(
    out_lo_pair: str, out_hi_pair: str,
    r0: str, r1: str, r2: str, r3: str,
) -> str:
    """Bit-exact EXL3 MUL1 decode to half2x2 using packed HFMA2 (saves 2 insns/quad vs FP32+F2FP)."""
    return "\n".join((
        f"mul.lo.u32 {r3}, {r3}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r3}, {r3}, ones, acc;",
        f"mul.lo.u32 {r2}, {r2}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r2}, {r2}, ones, acc;",
        f"mul.lo.u32 {r1}, {r1}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r1}, {r1}, ones, acc;",
        f"mul.lo.u32 {r0}, {r0}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r0}, {r0}, ones, acc;",
        f"prmt.b32 h, {r2}, {r3}, 0x5410;",
        f"fma.rn.f16x2 {out_hi_pair}, h, kinv, kbias;",
        f"prmt.b32 h, {r0}, {r1}, 0x5410;",
        f"fma.rn.f16x2 {out_lo_pair}, h, kinv, kbias;",
    ))


def _mul1_quad_ptx(
    to_f16: bool,
    out_lo_pair: str, out_hi_pair: str,
    r0: str, r1: str, r2: str, r3: str,
) -> str:
    if to_f16:
        return _mul1_quad_to_f16x2_ptx(out_lo_pair, out_hi_pair, r0, r1, r2, r3)
    return _mul1_quad_to_bf16x2_ptx(out_lo_pair, out_hi_pair, r0, r1, r2, r3)


def _mul1_header_ptx(to_f16: bool) -> str:
    if to_f16:
        return (
            ".reg .b32 h, ones, acc, kinv, kbias;\n"
            "mov.b32 ones, 0x01010101;\n"
            f"mov.b32 acc, {_MUL1_F16_ACC:#x};\n"
            f"mov.b32 kinv, {_MUL1_F16_KINV:#x};\n"
            f"mov.b32 kbias, {_MUL1_F16_KBIAS:#x};"
        )
    return (
        ".reg .b32 ones, magic;\n"
        ".reg .f32 f0, f1, f2, f3;\n"
        "mov.b32 ones, 0x01010101;\n"
        f"mov.b32 magic, {_MUL1_MAGIC_F32:#x};"
    )


@dsl_user_op
def _decode_mul1_k3(u0, ia, ib, s2, to_f16: cutlass.Constexpr, *, loc=None, ip=None):
    f16 = bool(to_f16)
    asm = f"""{{
        .reg .b32 a, b, lo, hi, wb, t0, t1, t2, t3;
        {_mul1_header_ptx(f16)}
        shfl.sync.idx.b32 a, $4, $5, 0x1f, 0xffffffff;
        shfl.sync.idx.b32 b, $4, $6, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, b, a, $7;
        shr.u32 hi, a, $7;
        shf.r.wrap.b32 wb, lo, hi, 12;
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 3; and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 6; and.b32 t1, t1, 0xffff;
        shr.u32 t0, lo, 9; and.b32 t0, t0, 0xffff;
        {_mul1_quad_ptx(f16, "$2", "$3", "t0", "t1", "t2", "t3")}
        and.b32 t3, wb, 0xffff;
        shr.u32 t2, wb, 3; and.b32 t2, t2, 0xffff;
        shr.u32 t1, wb, 6; and.b32 t1, t1, 0xffff;
        shr.u32 t0, wb, 9; and.b32 t0, t0, 0xffff;
        {_mul1_quad_ptx(f16, "$0", "$1", "t0", "t1", "t2", "t3")}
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
def _decode_mul1_k4(u0, prev_lane, to_f16: cutlass.Constexpr, *, loc=None, ip=None):
    f16 = bool(to_f16)
    asm = f"""{{
        .reg .b32 aw, s4, t4, t8, t0, t1, t2, t3;
        {_mul1_header_ptx(f16)}
        shfl.sync.idx.b32 aw, $4, $5, 0x1f, 0xffffffff;
        shr.u32 s4, $4, 4;
        and.b32 t3, $4, 0xffff;
        and.b32 t2, s4, 0xffff;
        prmt.b32 t1, $4, 0, 0x4421;
        prmt.b32 t0, s4, 0, 0x4421;
        {_mul1_quad_ptx(f16, "$2", "$3", "t0", "t1", "t2", "t3")}
        prmt.b32 t3, $4, 0, 0x4432;
        shf.r.wrap.b32 t4, $4, aw, 20;
        shf.r.wrap.b32 t8, $4, aw, 24;
        and.b32 t2, t4, 0xffff;
        and.b32 t1, t8, 0xffff;
        prmt.b32 t0, t4, 0, 0x4421;
        {_mul1_quad_ptx(f16, "$0", "$1", "t0", "t1", "t2", "t3")}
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
def _decode_mul1_k5_v1(u0, u1, prev_lane, shift, is_r0, to_f16: cutlass.Constexpr, *, loc=None, ip=None):
    f16 = bool(to_f16)
    asm = f"""{{
        .reg .pred p_r0;
        .reg .b32 src, wp, lo, hi, wb, t0, t1, t2, t3;
        {_mul1_header_ptx(f16)}
        setp.ne.u32 p_r0, $8, 0;
        selp.b32 src, $4, $5, p_r0;
        shfl.sync.idx.b32 wp, src, $6, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, $5, $4, $7;
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 5;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 10; and.b32 t1, t1, 0xffff;
        shr.u32 t0, lo, 15; and.b32 t0, t0, 0xffff;
        {_mul1_quad_ptx(f16, "$2", "$3", "t0", "t1", "t2", "t3")}
        shf.r.wrap.b32 hi, $4, wp, $7;
        shf.r.wrap.b32 wb, lo, hi, 20;
        and.b32 t3, wb, 0xffff;
        shr.u32 t2, wb, 5;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, wb, 10; and.b32 t1, t1, 0xffff;
        shr.u32 t0, wb, 15; and.b32 t0, t0, 0xffff;
        {_mul1_quad_ptx(f16, "$0", "$1", "t0", "t1", "t2", "t3")}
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
def _decode_mul1_k5_v2(
    u0, u1, idx_a, idx_b, prev_lane, shift, flags, to_f16: cutlass.Constexpr, *, loc=None, ip=None
):
    f16 = bool(to_f16)
    asm = f"""{{
        .reg .pred p_sel, p_q;
        .reg .b32 ev, od, w0, w1, src, wp, lo, hi, wb, t0, t1, t2, t3;
        {_mul1_header_ptx(f16)}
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
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 5;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 10; and.b32 t1, t1, 0xffff;
        shr.u32 t0, lo, 15; and.b32 t0, t0, 0xffff;
        {_mul1_quad_ptx(f16, "$2", "$3", "t0", "t1", "t2", "t3")}
        shf.r.wrap.b32 hi, w0, wp, $9;
        shf.r.wrap.b32 wb, lo, hi, 20;
        and.b32 t3, wb, 0xffff;
        shr.u32 t2, wb, 5;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, wb, 10; and.b32 t1, t1, 0xffff;
        shr.u32 t0, wb, 15; and.b32 t0, t0, 0xffff;
        {_mul1_quad_ptx(f16, "$0", "$1", "t0", "t1", "t2", "t3")}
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
def _decode_mul1_k6_v2(
    u0, u1, idx_a, idx_b, prev_lane, shift, sel_flag, to_f16: cutlass.Constexpr, *, loc=None, ip=None
):
    f16 = bool(to_f16)
    asm = f"""{{
        .reg .pred p_sel;
        .reg .b32 ev, od, w0, w1, z0, lo, hi, t0, t1, t2, t3;
        {_mul1_header_ptx(f16)}
        shfl.sync.idx.b32 ev, $4, $6, 0x1f, 0xffffffff;
        shfl.sync.idx.b32 od, $5, $7, 0x1f, 0xffffffff;
        setp.ne.u32 p_sel, $10, 0;
        selp.b32 w0, od, ev, p_sel;
        selp.b32 w1, ev, od, p_sel;
        shfl.sync.idx.b32 z0, w1, $8, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, w1, w0, $9;
        shf.r.wrap.b32 hi, w0, z0, $9;
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 6;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 12; and.b32 t1, t1, 0xffff;
        shf.r.wrap.b32 t0, lo, hi, 18; and.b32 t0, t0, 0xffff;
        {_mul1_quad_ptx(f16, "$2", "$3", "t0", "t1", "t2", "t3")}
        shf.r.wrap.b32 t3, lo, hi, 24; and.b32 t3, t3, 0xffff;
        shf.r.wrap.b32 t2, lo, hi, 30; and.b32 t2, t2, 0xffff;
        shr.u32 t1, hi, 4;  and.b32 t1, t1, 0xffff;
        shr.u32 t0, hi, 10; and.b32 t0, t0, 0xffff;
        {_mul1_quad_ptx(f16, "$0", "$1", "t0", "t1", "t2", "t3")}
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
def _decode_mul1_k6_v1(u0, u1, prev_lane, shift, to_f16: cutlass.Constexpr, *, loc=None, ip=None):
    f16 = bool(to_f16)
    asm = f"""{{
        .reg .b32 z0, lo, hi, t0, t1, t2, t3;
        {_mul1_header_ptx(f16)}
        shfl.sync.idx.b32 z0, $5, $6, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, $5, $4, $7;
        shf.r.wrap.b32 hi, $4, z0, $7;
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 6;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 12; and.b32 t1, t1, 0xffff;
        shf.r.wrap.b32 t0, lo, hi, 18; and.b32 t0, t0, 0xffff;
        {_mul1_quad_ptx(f16, "$2", "$3", "t0", "t1", "t2", "t3")}
        shf.r.wrap.b32 t3, lo, hi, 24; and.b32 t3, t3, 0xffff;
        shf.r.wrap.b32 t2, lo, hi, 30; and.b32 t2, t2, 0xffff;
        shr.u32 t1, hi, 4;  and.b32 t1, t1, 0xffff;
        shr.u32 t0, hi, 10; and.b32 t0, t0, 0xffff;
        {_mul1_quad_ptx(f16, "$0", "$1", "t0", "t1", "t2", "t3")}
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


def _mul1_pair_ptx(to_f16: bool, out_pair: str, r_lo: str, r_hi: str) -> str:
    if to_f16:
        return "\n".join((
            f"mul.lo.u32 {r_lo}, {r_lo}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r_lo}, {r_lo}, 0x01010101, {_MUL1_F16_ACC:#x};",
            f"mul.lo.u32 {r_hi}, {r_hi}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r_hi}, {r_hi}, 0x01010101, {_MUL1_F16_ACC:#x};",
            f"prmt.b32 h, {r_lo}, {r_hi}, 0x5410;",
            f"fma.rn.f16x2 {out_pair}, h, kinv, kbias;",
        ))
    return "\n".join((
        f"mul.lo.u32 {r_lo}, {r_lo}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r_lo}, {r_lo}, 0x01010101, {_MUL1_MAGIC_F32:#x};",
        f"mul.lo.u32 {r_hi}, {r_hi}, {_MUL1_MULT:#x}; dp4a.u32.u32 {r_hi}, {r_hi}, 0x01010101, {_MUL1_MAGIC_F32:#x};",
        f"mov.b32 f0, {r_lo}; mov.b32 f1, {r_hi};",
        f"fma.rn.f32 f0, f0, {_MUL1_INV_F32_HEX}, {_MUL1_BIAS_F32_HEX};",
        f"fma.rn.f32 f1, f1, {_MUL1_INV_F32_HEX}, {_MUL1_BIAS_F32_HEX};",
        f"cvt.rn.bf16x2.f32 {out_pair}, f1, f0;",
    ))


@dsl_user_op
def _decode_mul1_k8(u0, u1, prev_lane, to_f16: cutlass.Constexpr, *, loc=None, ip=None):
    f16 = bool(to_f16)
    hdr = (
        f".reg .b32 h, kinv, kbias;\n"
        f"mov.b32 kinv, {_MUL1_F16_KINV:#x};\n"
        f"mov.b32 kbias, {_MUL1_F16_KBIAS:#x};"
        if f16
        else ".reg .f32 f0, f1;"
    )
    asm = f"""{{
        .reg .b32 z0, t0, t1, t2;
        {hdr}
        prmt.b32 t0, $5, 0, 0x4421;
        and.b32 t1, $5, 0xffff;
        {_mul1_pair_ptx(f16, "$3", "t0", "t1")}
        shf.r.wrap.b32 t0, $5, $4, 24; and.b32 t0, t0, 0xffff;
        shr.u32 t1, $5, 16;
        {_mul1_pair_ptx(f16, "$2", "t0", "t1")}
        shfl.sync.idx.b32 z0, $5, $6, 0x1f, 0xffffffff;
        shf.r.wrap.b32 z0, $4, z0, 24; and.b32 z0, z0, 0xffff;
        shr.u32 t2, $4, 16;
        prmt.b32 t0, $4, 0, 0x4421;
        and.b32 t1, $4, 0xffff;
        {_mul1_pair_ptx(f16, "$1", "t0", "t1")}
        {_mul1_pair_ptx(f16, "$0", "z0", "t2")}
    }}"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Int32(prev_lane).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=&r,=&r,r,r,r",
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
            if splits >= 16 and g < 4 and min_warps >= 8:
                return 8
            return g
    if splits >= 16 and min_warps >= 8:
        return 8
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


_COUNTER_STRIDE_INTS = 64  # 256-byte spacing prevents L2 partition false sharing across nb counters


def v41_fused_counter_ints(
    n: int, splits: int, n_warps_lo: int = 8, n_warps_hi: int = 8, max_m_split: int = 4
) -> int:
    if splits <= 1 and n_warps_lo == 8 and n_warps_hi == 8:
        return 1
    return (n // 128) * max(1, int(max_m_split)) * _COUNTER_STRIDE_INTS


def v41_fused_xrot_elems(max_rows: int, k: int, pre_rot_thresh: int) -> int:
    if pre_rot_thresh >= max_rows:
        return 1
    return max_rows * k


# ---------------------------------------------------------------------------
# Unified Fused SM120 MUL1 Decode Engine (Round 2)
# ---------------------------------------------------------------------------

class FusedMul1Decode:
    """Adaptive SM120 MUL1 dense decode engine (K=3/4/5/6/8, bf16/f32/raw_f32, FP16-K128/FP32 MMA)."""

    def __init__(
        self,
        *,
        k: int,
        n: int,
        bits: int,
        sharded_side: int = 1,
        output_dtype: str = "bf16",
        max_rows: int = 128,
        n_warps_lo: int = 8,
        n_warps_hi: int = 8,
        nw_switch: int = 0,
        splits: int | None = None,
        use_v2: bool | None = None,
        pre_rot_thresh: int | None = None,
        par_red_thresh: int | None = None,
        mma_mode: str = "f16_f16_k128",
        red_1w_thresh: int = 999999,
        m_split_32: int = 1,
        m_split_64: int = 1,
        s_live_16: int = 0,
        s_live_32: int = 0,
        s_live_64: int = 0,
        k_granularity: int = 128,
    ):
        if k % 128 != 0 or n % 128 != 0:
            raise ValueError("FusedMul1Decode requires H128-aligned K and N")
        if bits not in (3, 4, 5, 6, 8):
            raise ValueError(f"FusedMul1Decode supports bits in (3,4,5,6,8), got {bits}")
        if sharded_side not in (1, 2):
            raise ValueError(f"sharded_side must be 1 or 2, got {sharded_side}")
        if output_dtype not in ("bf16", "f32", "raw_f32"):
            raise ValueError(f"output_dtype must be 'bf16', 'f32', or 'raw_f32', got {output_dtype!r}")
        if not (1 <= max_rows <= 128):
            raise ValueError(f"max_rows must be in 1..128, got {max_rows}")
        if n_warps_lo not in (4, 8) or n_warps_hi not in (4, 8):
            raise ValueError("n_warps_lo and n_warps_hi must be 4 or 8")
        if mma_mode not in ("f16_f16_k128", "f16_f32", "bf16_f32"):
            raise ValueError(f"Invalid mma_mode={mma_mode!r}")
        if m_split_32 not in (1, 2):
            raise ValueError(f"m_split_32 must be 1 or 2, got {m_split_32}")
        if m_split_64 not in (1, 2, 4):
            raise ValueError(f"m_split_64 must be 1, 2, or 4, got {m_split_64}")
        if k_granularity not in (64, 128):
            raise ValueError(f"k_granularity must be 64 or 128, got {k_granularity}")

        self.k = int(k)
        self.n = int(n)
        self.bits = int(bits)
        self.input_units = int(sharded_side) == 2
        self.output_dtype = str(output_dtype)
        self.out_bf16 = self.output_dtype == "bf16"
        self.raw_f32 = self.output_dtype == "raw_f32"
        self.max_rows = int(max_rows)
        self.k128 = self.k // 128
        self.k64 = self.k // 64
        self.n128 = self.n // 128
        self.k_gran = int(k_granularity)
        self.use_k64 = self.k_gran == 64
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
        if self.use_k64:
            if not (1 <= chosen_splits <= self.k64):
                raise ValueError(f"K64 splits={chosen_splits} must be in 1..{self.k64}")
        else:
            if chosen_splits < 1 or self.k128 % chosen_splits != 0:
                raise ValueError(f"splits={chosen_splits} must evenly divide K/128={self.k128}")
        self.splits = chosen_splits
        self.k128_per_split = 0 if self.use_k64 else (self.k128 // self.splits)
        self.k64_q = self.k64 // self.splits
        self.k64_rem = self.k64 % self.splits
        min_nw = min(self.n_warps_lo, self.n_warps_hi) if self.nw_switch > 0 else self.n_warps_hi
        self.reduce_groups = canonical_reduce_groups(self.splits, min_nw) if self.splits > 1 else 1
        self.reduce_gq = self.splits // self.reduce_groups
        self.reduce_gr = self.splits % self.reduce_groups
        self.needs_u1 = self.bits in (5, 6, 8)
        self.use_v2 = False if use_v2 is None else bool(use_v2)
        self.pre_rot_thresh = (
            default_pre_rot_thresh(self.n) if pre_rot_thresh is None else int(pre_rot_thresh)
        )
        self.par_red_thresh = (
            default_par_red_thresh(self.n, self.splits)
            if par_red_thresh is None
            else int(par_red_thresh)
        )
        self.mma_mode = str(mma_mode)
        self.use_f16_io = self.mma_mode != "bf16_f32"
        self.use_f16_k128 = self.mma_mode == "f16_f16_k128"
        self.red_1w_thresh = int(red_1w_thresh)
        self.m_split_32 = int(m_split_32)
        self.m_split_64 = int(m_split_64)

        def _norm_sl(v: int) -> int:
            if self.splits == 1 or v <= 0:
                return self.splits
            if v not in (self.splits, self.reduce_groups, 1):
                raise ValueError(
                    f"s_live={v} must be in (splits={self.splits}, G={self.reduce_groups}, 1)"
                )
            return int(v)

        self.s_live_16 = _norm_sl(int(s_live_16))
        self.s_live_32 = _norm_sl(int(s_live_32))
        self.s_live_64 = _norm_sl(int(s_live_64))

    @property
    def exact_row_cap(self) -> int:
        return self.max_rows

    def _nw_for_bucket(self, bucket_max: int) -> int:
        return self.n_warps_lo if bucket_max <= self.nw_switch else self.n_warps_hi

    def _min_blocks_for(self, n_warps: int, eff_active: int, stages: int = 2) -> int:
        if eff_active > 4:
            return 2 if stages == 1 else 1
        if n_warps == 4 and eff_active <= 2:
            return 4
        return 2

    def _prefetch_k16_for(self, eff_active: int, s_live: int) -> int:
        if self.use_k64:
            if eff_active <= 1:
                return 4
            if self.bits == 8 and eff_active >= 2:
                return 2
            if eff_active >= 2 and s_live < self.splits:
                return 2
            return 4
        if eff_active <= 1:
            return 4 if self.bits == 8 else 8
        need_chunk_f32 = (s_live < self.splits) and (self.k128_per_split > 1)
        if eff_active >= 2 and need_chunk_f32:
            return 2
        if self.bits == 8 and 2 <= eff_active <= 4:
            return 2
        return 4

    def _partial_is_f16(self, s_live: int) -> bool:
        if self.use_k64:
            return self.use_f16_k128 and (self.k64_q == 1 and self.k64_rem == 0) and (s_live == self.splits)
        return self.use_f16_k128 and (self.k128_per_split == 1) and (s_live == self.splits)

    def _storage(self, m_rows: int, stages: int, n_warps: int, s_live: int, need_m8_epi: bool = False):
        class Storage:
            pass

        uses_partial = (s_live > 1) or (n_warps == 4)
        if not uses_partial:
            # Direct H128 egress: 32 rows (2x mb) when m_rows >= 32 to halve barriers!
            if m_rows >= 32:
                min_epi = 32 * 132
            elif m_rows >= 16:
                min_epi = 16 * 132
            else:
                min_epi = 8 * 132
        else:
            # Coalesced partial store needs 32*132 u32 (stages==2, m>=32) or 16*132 u32 (m>=16);
            # fused reduce needs n_warps*132 (or 4*G*132 for m<=4 coop)
            coop_epi = 4 * self.reduce_groups * 132 if (m_rows <= 8 and self.par_red_thresh >= 2) else 0
            act_epi = (32 * 132) if (m_rows >= 32 and stages == 2 and n_warps == 8) else ((16 * 132) if (m_rows >= 16 and n_warps == 8) else 0)
            min_epi = max(n_warps * 132, coop_epi, act_epi)
        warp_inline_u32 = (n_warps * 64) if m_rows <= 8 else 0
        x_u32 = max(stages * 16 * (m_rows + 1) * 4, min_epi, warp_inline_u32)
        epi_u32 = (8 * 132) if (m_rows <= 8 or need_m8_epi) else 4
        Storage.__annotations__ = {
            "x": cute.struct.Align[cute.struct.MemRange[Uint32, x_u32], 16],
            "epi": cute.struct.Align[cute.struct.MemRange[Uint32, epi_u32], 16],
            "flag": cute.struct.Align[cute.struct.MemRange[Uint32, 4], 16],
        }
        return cute.struct(Storage)

    def _reduce_storage(self, r_cta: int = 1):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[Float32, max(1, int(r_cta)) * max(1, self.reduce_groups) * 132], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _pack_xrot_pair(self, x0: Float32, x1: Float32) -> Uint32:
        if cutlass.const_expr(self.use_f16_io):
            return _pack_f32x2_to_f16x2_rn(x0, x1)
        return _pack_f32x2_to_bf16x2_rn(x0, x1)

    @cute.jit
    def _lane_w_base(self, payload_ptr: Int64, lane: Int32) -> Int64:
        if cutlass.const_expr(self.bits == 3 or self.bits == 4):
            return payload_ptr + lane.to(Int64) * Int64(4)
        if cutlass.const_expr(self.bits == 8 or self.use_v2):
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
        if cutlass.const_expr(self.bits == 4 or self.bits == 8):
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
        if cutlass.const_expr(self.bits == 8):
            return (
                _ld_l2_u32_off_pf(w_kb, byte_off, policy),
                _ld_l2_u32_off_pf(w_kb, byte_off + 4, policy),
            )
        if cutlass.const_expr(self.use_v2):
            return _ld_l2_v2_off_pf_pred(w_kb, byte_off, policy, lane_pred)
        return (
            _ld_l1_u32_off_pf(w_kb, byte_off, policy),
            _ld_l1_u32_off_pf(w_kb, byte_off + 4, policy),
        )

    @cute.jit
    def _decode_w(
        self, u0: Uint32, u1: Uint32,
        prev_lane: Int32, shift: Int32, idx_a: Int32, idx_b: Int32, sel_flag: Int32,
    ):
        to_f16 = self.use_f16_io
        if cutlass.const_expr(self.bits == 3):
            return _decode_mul1_k3(u0, idx_a, idx_b, shift, to_f16)
        if cutlass.const_expr(self.bits == 4):
            return _decode_mul1_k4(u0, prev_lane, to_f16)
        if cutlass.const_expr(self.bits == 8):
            return _decode_mul1_k8(u0, u1, prev_lane, to_f16)
        if cutlass.const_expr(self.bits == 5):
            if cutlass.const_expr(self.use_v2):
                return _decode_mul1_k5_v2(u0, u1, idx_a, idx_b, prev_lane, shift, sel_flag, to_f16)
            return _decode_mul1_k5_v1(u0, u1, prev_lane, shift, sel_flag, to_f16)
        if cutlass.const_expr(self.use_v2):
            return _decode_mul1_k6_v2(u0, u1, idx_a, idx_b, prev_lane, shift, sel_flag, to_f16)
        return _decode_mul1_k6_v1(u0, u1, prev_lane, shift, to_f16)

    @cute.jit
    def _mma_f32(
        self, c0: Float32, c1: Float32, c2: Float32, c3: Float32,
        a0: Uint32, a1: Uint32, a2: Uint32, a3: Uint32, b0: Uint32, b1: Uint32,
    ):
        if cutlass.const_expr(self.use_f16_io):
            return _f16_mma_m16n8k16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1)
        return bf16_mma_m16n8k16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1)

    @cute.jit
    def _cp_async_stage_a(
        self,
        xrot_ptr: Int64,
        sx_cp: Int32,
        kb: Int32,
        r_base: Int32,
        r0: Int32,
        k8: Int32,
        rows: Int32,
        nw: cutlass.Constexpr,
        m_cap: cutlass.Constexpr,
        guaranteed_rows: cutlass.Constexpr,
    ):
        rows_per_iter = 2 * nw
        g_row0 = r_base + r0
        g_base = xrot_ptr + (
            g_row0.to(Int64) * Int64(self.k) + kb.to(Int64) * Int64(128) + k8.to(Int64) * Int64(8)
        ) * Int64(2)
        if cutlass.const_expr(m_cap < rows_per_iter):
            if r0 < Int32(m_cap):
                src_b = cutlass.select_(g_row0 < rows, Int32(16), Int32(0))
                _cp_async_ca_16b_zero(sx_cp, g_base, src_b)
        else:
            cp_iters = m_cap // rows_per_iter
            for ri in cutlass.range_constexpr(cp_iters):
                r = g_row0 + Int32(ri * rows_per_iter)
                s_addr = sx_cp + Int32(ri * rows_per_iter * 16)
                g_addr = g_base + Int64(ri * rows_per_iter * self.k * 2)
                if cutlass.const_expr((ri + 1) * rows_per_iter <= guaranteed_rows):
                    _cp_async_ca_16b(s_addr, g_addr)
                else:
                    src_b = cutlass.select_(r < rows, Int32(16), Int32(0))
                    _cp_async_ca_16b_zero(s_addr, g_addr, src_b)

    @cute.jit
    def _cp_async_stage_a_k64(
        self,
        xrot_ptr: Int64,
        sx_cp64: Int32,
        hb: Int32,
        r_base: Int32,
        r0_64: Int32,
        k8_64: Int32,
        rows: Int32,
        nw: cutlass.Constexpr,
        m_cap: cutlass.Constexpr,
        guaranteed_rows: cutlass.Constexpr,
    ):
        rows_per_iter = 4 * nw
        g_row0 = r_base + r0_64
        g_base = xrot_ptr + (
            g_row0.to(Int64) * Int64(self.k) + hb.to(Int64) * Int64(64) + k8_64.to(Int64) * Int64(8)
        ) * Int64(2)
        cp_iters = (m_cap + rows_per_iter - 1) // rows_per_iter
        for ri in cutlass.range_constexpr(cp_iters):
            r_loc = r0_64 + Int32(ri * rows_per_iter)
            r = g_row0 + Int32(ri * rows_per_iter)
            s_addr = sx_cp64 + Int32(ri * rows_per_iter * 16)
            g_addr = g_base + Int64(ri * rows_per_iter * self.k * 2)
            if cutlass.const_expr((ri + 1) * rows_per_iter <= m_cap):
                if cutlass.const_expr((ri + 1) * rows_per_iter <= guaranteed_rows):
                    _cp_async_ca_16b(s_addr, g_addr)
                else:
                    src_b = cutlass.select_(r < rows, Int32(16), Int32(0))
                    _cp_async_ca_16b_zero(s_addr, g_addr, src_b)
            else:
                if r_loc < Int32(m_cap):
                    src_b = cutlass.select_(r < rows, Int32(16), Int32(0))
                    _cp_async_ca_16b_zero(s_addr, g_addr, src_b)

    @cute.jit
    def _group_split_range(self, g_idx: Int32):
        if cutlass.const_expr(self.reduce_gr == 0):
            return g_idx * Int32(self.reduce_gq), Int32(self.reduce_gq)
        start = g_idx * Int32(self.reduce_gq) + cutlass.select_(
            g_idx < Int32(self.reduce_gr), g_idx, Int32(self.reduce_gr)
        )
        cnt = cutlass.select_(
            g_idx < Int32(self.reduce_gr), Int32(self.reduce_gq + 1), Int32(self.reduce_gq)
        )
        return start, cnt

    @cute.jit
    def _k64_split_start(self, c_idx: Int32) -> Int32:
        if cutlass.const_expr(self.k64_rem == 0):
            return c_idx * Int32(self.k64_q)
        return c_idx * Int32(self.k64_q) + cutlass.select_(
            c_idx < Int32(self.k64_rem), c_idx, Int32(self.k64_rem)
        )

    @cute.jit
    def _k64_split_len(self, c_idx: Int32) -> Int32:
        if cutlass.const_expr(self.k64_rem == 0):
            return Int32(self.k64_q)
        return cutlass.select_(
            c_idx < Int32(self.k64_rem), Int32(self.k64_q + 1), Int32(self.k64_q)
        )

    @cute.jit
    def _w_ptr_for_hb(self, w_base: Int64, nb: Int32, warp_n16: Int32, hb: Int32) -> Int64:
        kb = hb >> Int32(1)
        hb_half = hb & Int32(1)
        if cutlass.const_expr(self.input_units):
            tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + warp_n16.to(Int64)
        else:
            tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + warp_n16.to(Int64)
        return w_base + tile_kb * Int64(self.tile_bytes) + hb_half.to(Int64) * Int64(4 * self.k16_byte_stride)

    @cute.jit
    def _stage_warp_inline(
        self,
        x_ptr: Int64,
        suh_ptr: Int64,
        sx_warp: Int32,
        kb: Int32,
        rows: Int32,
        lane: Int32,
        warp_rows: cutlass.Constexpr,
    ):
        """Per-warp barrier-free inline H128 for 1, 2, or 4 rows into warp-private SMEM."""
        col = kb * Int32(128) + lane * Int32(4)
        col_bytes = col.to(Int64) * Int64(2)
        inv_s = Float32(_INV_SQRT_128)
        sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_bytes)
        s0, s1 = f16x2_to_f32x2(sh01)
        s2, s3 = f16x2_to_f32x2(sh23)
        s0, s1, s2, s3 = _mul(s0, inv_s), _mul(s1, inv_s), _mul(s2, inv_s), _mul(s3, inv_s)
        if cutlass.const_expr(warp_rows == 1):
            x01, x23 = ld_global_nc_v2_u32(x_ptr + col_bytes)
            v0 = _mul(_bf16_lo(x01), s0)
            v1 = _mul(_bf16_hi(x01), s1)
            v2 = _mul(_bf16_lo(x23), s2)
            v3 = _mul(_bf16_hi(x23), s3)
            h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
            _st_shared_v2_u32(
                sx_warp + lane * Int32(8),
                self._pack_xrot_pair(h0, h1),
                self._pack_xrot_pair(h2, h3),
            )
        else:
            k8_st = lane >> Int32(1)
            sub_st = (lane & Int32(1)) * Int32(8)
            for ri in cutlass.range_constexpr(warp_rows):
                dst = sx_warp + (k8_st * Int32(warp_rows) + Int32(ri)) * Int32(16) + sub_st
                if Int32(ri) < rows:
                    x01, x23 = ld_global_nc_v2_u32(x_ptr + Int64(ri) * Int64(self.k * 2) + col_bytes)
                    v0 = _mul(_bf16_lo(x01), s0)
                    v1 = _mul(_bf16_hi(x01), s1)
                    v2 = _mul(_bf16_lo(x23), s2)
                    v3 = _mul(_bf16_hi(x23), s3)
                    h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
                    _st_shared_v2_u32(
                        dst,
                        self._pack_xrot_pair(h0, h1),
                        self._pack_xrot_pair(h2, h3),
                    )
                else:
                    _st_shared_v2_u32(dst, Uint32(0), Uint32(0))
        cute.arch.sync_warp()

    @cute.jit
    def _stage_smem_a_inline(
        self,
        x_ptr: Int64,
        suh_ptr: Int64,
        sx_h128_base: Int32,
        kb: Int32,
        r_base: Int32,
        warp: Int32,
        lane: Int32,
        rows: Int32,
        nw: cutlass.Constexpr,
        row_iters: cutlass.Constexpr,
        guaranteed_rows: cutlass.Constexpr,
    ):
        col = kb * Int32(128) + lane * Int32(4)
        col_bytes = col.to(Int64) * Int64(2)
        inv_s = Float32(_INV_SQRT_128)
        if cutlass.const_expr(row_iters == 1):
            gr = r_base + warp
            if gr < rows:
                sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_bytes)
                s0, s1 = f16x2_to_f32x2(sh01)
                s2, s3 = f16x2_to_f32x2(sh23)
                s0, s1, s2, s3 = _mul(s0, inv_s), _mul(s1, inv_s), _mul(s2, inv_s), _mul(s3, inv_s)
                x_off = gr.to(Int64) * Int64(self.k * 2) + col_bytes
                x01, x23 = ld_global_nc_v2_u32(x_ptr + x_off)
                v0 = _mul(_bf16_lo(x01), s0)
                v1 = _mul(_bf16_hi(x01), s1)
                v2 = _mul(_bf16_lo(x23), s2)
                v3 = _mul(_bf16_hi(x23), s3)
                h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
                _st_shared_v2_u32(
                    sx_h128_base + warp * Int32(16),
                    self._pack_xrot_pair(h0, h1),
                    self._pack_xrot_pair(h2, h3),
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
                    rl = warp + Int32(ri * nw)
                    gr = r_base + rl
                    st_addr = sx_h128_base + rl * Int32(16)
                    if cutlass.const_expr((ri + 1) * nw <= guaranteed_rows):
                        x_off = gr.to(Int64) * Int64(self.k * 2) + col_bytes
                        x01, x23 = ld_global_nc_v2_u32(x_ptr + x_off)
                        v0 = _mul(_bf16_lo(x01), s0)
                        v1 = _mul(_bf16_hi(x01), s1)
                        v2 = _mul(_bf16_lo(x23), s2)
                        v3 = _mul(_bf16_hi(x23), s3)
                        h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
                        _st_shared_v2_u32(
                            st_addr,
                            self._pack_xrot_pair(h0, h1),
                            self._pack_xrot_pair(h2, h3),
                        )
                    else:
                        if gr < rows:
                            x_off = gr.to(Int64) * Int64(self.k * 2) + col_bytes
                            x01, x23 = ld_global_nc_v2_u32(x_ptr + x_off)
                            v0 = _mul(_bf16_lo(x01), s0)
                            v1 = _mul(_bf16_hi(x01), s1)
                            v2 = _mul(_bf16_lo(x23), s2)
                            v3 = _mul(_bf16_hi(x23), s3)
                            h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
                            _st_shared_v2_u32(
                                st_addr,
                                self._pack_xrot_pair(h0, h1),
                                self._pack_xrot_pair(h2, h3),
                            )
                        else:
                            _st_shared_v2_u32(st_addr, Uint32(0), Uint32(0))
            else:
                for ri in cutlass.range(row_iters, unroll=1):
                    rl = warp + ri * Int32(nw)
                    gr = r_base + rl
                    st_addr = sx_h128_base + rl * Int32(16)
                    if gr < rows:
                        x_off = gr.to(Int64) * Int64(self.k * 2) + col_bytes
                        x01, x23 = ld_global_nc_v2_u32(x_ptr + x_off)
                        v0 = _mul(_bf16_lo(x01), s0)
                        v1 = _mul(_bf16_hi(x01), s1)
                        v2 = _mul(_bf16_lo(x23), s2)
                        v3 = _mul(_bf16_hi(x23), s3)
                        h0, h1, h2, h3 = _had128_quad_fast(v0, v1, v2, v3, lane)
                        _st_shared_v2_u32(
                            st_addr,
                            self._pack_xrot_pair(h0, h1),
                            self._pack_xrot_pair(h2, h3),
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
        if cutlass.const_expr(self.raw_f32):
            out_addr = output_ptr + (row.to(Int64) * Int64(self.n) + col_out.to(Int64)) * Int64(4)
            st_global_v4_f32(out_addr, v0, v1, v2, v3)
        else:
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
    def _ld_partial_quad(self, addr: Int64, partial_f16: cutlass.Constexpr):
        if cutlass.const_expr(partial_f16):
            p01, p23 = _ld_global_cg_v2_u32(addr)
            a0, a1 = f16x2_to_f32x2(p01)
            a2, a3 = f16x2_to_f32x2(p23)
            return a0, a1, a2, a3
        return _ld_global_cg_v4_f32(addr)

    @cute.jit
    def _load_and_sum_splits(
        self, base_addr: Int64, sp_stride: Int64, count: cutlass.Constexpr, partial_f16: cutlass.Constexpr
    ):
        if cutlass.const_expr(count == 1):
            return self._ld_partial_quad(base_addr, partial_f16)
        if cutlass.const_expr(count == 2):
            a0, a1, a2, a3 = self._ld_partial_quad(base_addr, partial_f16)
            b0, b1, b2, b3 = self._ld_partial_quad(base_addr + sp_stride, partial_f16)
            return add_rn_f32(a0, b0), add_rn_f32(a1, b1), add_rn_f32(a2, b2), add_rn_f32(a3, b3)
        if cutlass.const_expr(count == 3):
            a0, a1, a2, a3 = self._ld_partial_quad(base_addr, partial_f16)
            b0, b1, b2, b3 = self._ld_partial_quad(base_addr + sp_stride, partial_f16)
            c0, c1, c2, c3 = self._ld_partial_quad(base_addr + sp_stride * Int64(2), partial_f16)
            t0, t1, t2, t3 = add_rn_f32(a0, b0), add_rn_f32(a1, b1), add_rn_f32(a2, b2), add_rn_f32(a3, b3)
            return add_rn_f32(t0, c0), add_rn_f32(t1, c1), add_rn_f32(t2, c2), add_rn_f32(t3, c3)
        if cutlass.const_expr(count == 4):
            a0, a1, a2, a3 = self._ld_partial_quad(base_addr, partial_f16)
            b0, b1, b2, b3 = self._ld_partial_quad(base_addr + sp_stride, partial_f16)
            c0, c1, c2, c3 = self._ld_partial_quad(base_addr + sp_stride * Int64(2), partial_f16)
            d0, d1, d2, d3 = self._ld_partial_quad(base_addr + sp_stride * Int64(3), partial_f16)
            t0, t1, t2, t3 = add_rn_f32(a0, b0), add_rn_f32(a1, b1), add_rn_f32(a2, b2), add_rn_f32(a3, b3)
            t0, t1, t2, t3 = add_rn_f32(t0, c0), add_rn_f32(t1, c1), add_rn_f32(t2, c2), add_rn_f32(t3, c3)
            return add_rn_f32(t0, d0), add_rn_f32(t1, d1), add_rn_f32(t2, d2), add_rn_f32(t3, d3)
        t0, t1, t2, t3 = self._load_and_sum_splits(base_addr, sp_stride, 4, partial_f16)
        for c in cutlass.range_constexpr(4, count, 4):
            rem = count - c
            c_addr = base_addr + sp_stride * Int64(c)
            if cutlass.const_expr(rem >= 4):
                a0, a1, a2, a3 = self._ld_partial_quad(c_addr, partial_f16)
                b0, b1, b2, b3 = self._ld_partial_quad(c_addr + sp_stride, partial_f16)
                c0, c1, c2, c3 = self._ld_partial_quad(c_addr + sp_stride * Int64(2), partial_f16)
                d0, d1, d2, d3 = self._ld_partial_quad(c_addr + sp_stride * Int64(3), partial_f16)
                t0, t1, t2, t3 = add_rn_f32(t0, a0), add_rn_f32(t1, a1), add_rn_f32(t2, a2), add_rn_f32(t3, a3)
                t0, t1, t2, t3 = add_rn_f32(t0, b0), add_rn_f32(t1, b1), add_rn_f32(t2, b2), add_rn_f32(t3, b3)
                t0, t1, t2, t3 = add_rn_f32(t0, c0), add_rn_f32(t1, c1), add_rn_f32(t2, c2), add_rn_f32(t3, c3)
                t0, t1, t2, t3 = add_rn_f32(t0, d0), add_rn_f32(t1, d1), add_rn_f32(t2, d2), add_rn_f32(t3, d3)
            elif cutlass.const_expr(rem == 3):
                a0, a1, a2, a3 = self._ld_partial_quad(c_addr, partial_f16)
                b0, b1, b2, b3 = self._ld_partial_quad(c_addr + sp_stride, partial_f16)
                c0, c1, c2, c3 = self._ld_partial_quad(c_addr + sp_stride * Int64(2), partial_f16)
                t0, t1, t2, t3 = add_rn_f32(t0, a0), add_rn_f32(t1, a1), add_rn_f32(t2, a2), add_rn_f32(t3, a3)
                t0, t1, t2, t3 = add_rn_f32(t0, b0), add_rn_f32(t1, b1), add_rn_f32(t2, b2), add_rn_f32(t3, b3)
                t0, t1, t2, t3 = add_rn_f32(t0, c0), add_rn_f32(t1, c1), add_rn_f32(t2, c2), add_rn_f32(t3, c3)
            elif cutlass.const_expr(rem == 2):
                a0, a1, a2, a3 = self._ld_partial_quad(c_addr, partial_f16)
                b0, b1, b2, b3 = self._ld_partial_quad(c_addr + sp_stride, partial_f16)
                t0, t1, t2, t3 = add_rn_f32(t0, a0), add_rn_f32(t1, a1), add_rn_f32(t2, a2), add_rn_f32(t3, a3)
                t0, t1, t2, t3 = add_rn_f32(t0, b0), add_rn_f32(t1, b1), add_rn_f32(t2, b2), add_rn_f32(t3, b3)
            else:
                a0, a1, a2, a3 = self._ld_partial_quad(c_addr, partial_f16)
                t0, t1, t2, t3 = add_rn_f32(t0, a0), add_rn_f32(t1, a1), add_rn_f32(t2, a2), add_rn_f32(t3, a3)
        return t0, t1, t2, t3

    @cute.jit
    def _load_and_sum_group(
        self, row_base: Int64, sp_stride: Int64, g_idx: Int32, partial_f16: cutlass.Constexpr
    ):
        """Load and canonically sum one reduction group (supports even or uneven G)."""
        start, cnt = self._group_split_range(g_idx)
        g_addr = row_base + sp_stride * start.to(Int64)
        t0, t1, t2, t3 = self._load_and_sum_splits(g_addr, sp_stride, self.reduce_gq, partial_f16)
        if cutlass.const_expr(self.reduce_gr != 0):
            if cnt > Int32(self.reduce_gq):
                a0, a1, a2, a3 = self._ld_partial_quad(g_addr + sp_stride * Int64(self.reduce_gq), partial_f16)
                t0, t1 = add_rn_f32(t0, a0), add_rn_f32(t1, a1)
                t2, t3 = add_rn_f32(t2, a2), add_rn_f32(t3, a3)
        return t0, t1, t2, t3

    @cute.jit
    def _reduce_row_canonical_1w(
        self, row_base: Int64, sp_stride: Int64, s_live: cutlass.Constexpr, partial_f16: cutlass.Constexpr
    ):
        """Single-warp canonical G-group split-K sum (bit-identical across s_live in {S, G, 1})."""
        G_red = self.reduce_groups if s_live == self.splits else 1
        if cutlass.const_expr(G_red == 1):
            return self._load_and_sum_splits(row_base, sp_stride, s_live, partial_f16)
        if cutlass.const_expr(self.reduce_gr == 0 and self.reduce_gq == 1 and G_red <= 5):
            return self._load_and_sum_splits(row_base, sp_stride, G_red, partial_f16)
        t0, t1, t2, t3 = self._load_and_sum_group(row_base, sp_stride, Int32(0), partial_f16)
        for gi in cutlass.range(1, G_red, unroll=1):
            g0, g1, g2, g3 = self._load_and_sum_group(row_base, sp_stride, gi, partial_f16)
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
        m_grp: Int32,
        r_base: Int32,
        grp_rows: Int32,
        row_cap_p: Int32,
        warp: Int32,
        lane: Int32,
        nw: cutlass.Constexpr,
        m_split: cutlass.Constexpr,
        s_live: cutlass.Constexpr,
        max_grp_rows: cutlass.Constexpr,
        partial_f16: cutlass.Constexpr,
    ):
        """Compile-time specialized fused last-CTA reduction (zero dead branches)."""
        col_out = nb * Int32(128) + lane * Int32(4)
        inv_s = Float32(_INV_SQRT_128)
        elem_b = 2 if partial_f16 else 4
        row_b = Int64(128 * elem_b)
        sp_stride = row_cap_p.to(Int64) * row_b
        nb_stride = Int64(s_live) * sp_stride
        base_mgrp = (
            partial_ptr
            + nb.to(Int64) * nb_stride
            + r_base.to(Int64) * row_b
            + (lane * Int32(4)).to(Int64) * Int64(elem_b)
        )
        G_red = self.reduce_groups if s_live == self.splits else 1
        P_red = s_live // G_red

        if cutlass.const_expr(max_grp_rows == 1):
            if cutlass.const_expr(G_red > 1 and G_red <= nw):
                sv01, sv23 = Uint32(0), Uint32(0)
                if cutlass.const_expr(not self.raw_f32):
                    if warp == Int32(0):
                        sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                g0, g1, g2, g3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if warp < Int32(G_red):
                    g0, g1, g2, g3 = self._load_and_sum_group(base_mgrp, sp_stride, warp, partial_f16)
                    if warp > Int32(0):
                        _st_shared_v4_f32(
                            sx + (warp * Int32(132) + lane * Int32(4)) * Int32(4), g0, g1, g2, g3
                        )
                cute.arch.sync_threads()
                if warp == Int32(0):
                    sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                    if cutlass.const_expr(not self.raw_f32):
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    t0, t1, t2, t3 = g0, g1, g2, g3
                    for gi in cutlass.range_constexpr(1, G_red):
                        q0, q1, q2, q3 = _ld_shared_v4_f32(
                            sx + (Int32(gi * 132) + lane * Int32(4)) * Int32(4)
                        )
                        t0, t1 = add_rn_f32(t0, q0), add_rn_f32(t1, q1)
                        t2, t3 = add_rn_f32(t2, q2), add_rn_f32(t3, q3)
                    self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r_base, col_out, lane)
            else:
                if warp == Int32(0):
                    sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                    if cutlass.const_expr(not self.raw_f32):
                        sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    t0, t1, t2, t3 = self._reduce_row_canonical_1w(base_mgrp, sp_stride, s_live, partial_f16)
                    self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r_base, col_out, lane)
        elif cutlass.const_expr(max_grp_rows > 0 and max_grp_rows <= nw):
            if cutlass.const_expr(max_grp_rows == 2 and G_red > 1 and G_red * 2 <= nw):
                sim_row = warp // Int32(G_red)
                sim_g = warp - sim_row * Int32(G_red)
                sv01, sv23 = Uint32(0), Uint32(0)
                if cutlass.const_expr(not self.raw_f32):
                    if sim_row < grp_rows and sim_g == Int32(0):
                        sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                g0, g1, g2, g3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if sim_row < grp_rows:
                    r_addr = base_mgrp + sim_row.to(Int64) * row_b
                    g0, g1, g2, g3 = self._load_and_sum_group(r_addr, sp_stride, sim_g, partial_f16)
                    if sim_g > Int32(0):
                        _st_shared_v4_f32(
                            sx + ((sim_row * Int32(G_red) + sim_g) * Int32(132) + lane * Int32(4)) * Int32(4),
                            g0, g1, g2, g3,
                        )
                cute.arch.sync_threads()
                if sim_row < grp_rows and sim_g == Int32(0):
                    sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                    if cutlass.const_expr(not self.raw_f32):
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    s_base = sx + (sim_row * Int32(G_red) * Int32(132) + lane * Int32(4)) * Int32(4)
                    t0, t1, t2, t3 = g0, g1, g2, g3
                    for gi in cutlass.range_constexpr(1, G_red):
                        q0, q1, q2, q3 = _ld_shared_v4_f32(s_base + Int32(gi * 132 * 4))
                        t0, t1 = add_rn_f32(t0, q0), add_rn_f32(t1, q1)
                        t2, t3 = add_rn_f32(t2, q2), add_rn_f32(t3, q3)
                    self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r_base + sim_row, col_out, lane)
            elif cutlass.const_expr(max_grp_rows in (2, 4) and G_red > 1 and G_red <= nw):
                # 8-warp cooperative multi-row reduction: 1 single BAR.SYNC for all rows + parallel H128 egress!
                sv01, sv23 = Uint32(0), Uint32(0)
                if cutlass.const_expr(not self.raw_f32):
                    if warp < grp_rows:
                        sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                if warp < Int32(G_red):
                    for ri in cutlass.range_constexpr(max_grp_rows):
                        if Int32(ri) < grp_rows:
                            r_addr = base_mgrp + Int64(ri) * row_b
                            g0, g1, g2, g3 = self._load_and_sum_group(r_addr, sp_stride, warp, partial_f16)
                            _st_shared_v4_f32(
                                sx + ((Int32(ri * G_red) + warp) * Int32(132) + lane * Int32(4)) * Int32(4),
                                g0, g1, g2, g3,
                            )
                cute.arch.sync_threads()
                if warp < grp_rows:
                    sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                    if cutlass.const_expr(not self.raw_f32):
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    s_base = sx + (warp * Int32(G_red * 132) + lane * Int32(4)) * Int32(4)
                    t0, t1, t2, t3 = _ld_shared_v4_f32(s_base)
                    for gi in cutlass.range_constexpr(1, G_red):
                        q0, q1, q2, q3 = _ld_shared_v4_f32(s_base + Int32(gi * 132 * 4))
                        t0, t1 = add_rn_f32(t0, q0), add_rn_f32(t1, q1)
                        t2, t3 = add_rn_f32(t2, q2), add_rn_f32(t3, q3)
                    self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r_base + warp, col_out, lane)
            else:
                if warp < grp_rows:
                    sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                    if cutlass.const_expr(not self.raw_f32):
                        sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    r_addr = base_mgrp + warp.to(Int64) * row_b
                    t0, t1, t2, t3 = self._reduce_row_canonical_1w(r_addr, sp_stride, s_live, partial_f16)
                    self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r_base + warp, col_out, lane)
        else:
            # Zero-barrier parallel 1-warp-per-row loop (handles m=16..64 and live_rows cleanly!)
            if cutlass.const_expr(max_grp_rows == 0):
                # Dynamic live_rows: use G-warp cooperative when grp_rows == 1, zero-barrier 1w when >= 2
                if grp_rows == Int32(1) and cutlass.const_expr(G_red > 1 and G_red <= nw):
                    sv01, sv23 = Uint32(0), Uint32(0)
                    if cutlass.const_expr(not self.raw_f32):
                        if warp == Int32(0):
                            sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                    g0, g1, g2, g3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    if warp < Int32(G_red):
                        g0, g1, g2, g3 = self._load_and_sum_group(base_mgrp, sp_stride, warp, partial_f16)
                        if warp > Int32(0):
                            _st_shared_v4_f32(
                                sx + (warp * Int32(132) + lane * Int32(4)) * Int32(4), g0, g1, g2, g3
                            )
                    cute.arch.sync_threads()
                    if warp == Int32(0):
                        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                        if cutlass.const_expr(not self.raw_f32):
                            sv0, sv1 = f16x2_to_f32x2(sv01)
                            sv2, sv3 = f16x2_to_f32x2(sv23)
                            sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                        t0, t1, t2, t3 = g0, g1, g2, g3
                        for gi in cutlass.range_constexpr(1, G_red):
                            q0, q1, q2, q3 = _ld_shared_v4_f32(
                                sx + (Int32(gi * 132) + lane * Int32(4)) * Int32(4)
                            )
                            t0, t1 = add_rn_f32(t0, q0), add_rn_f32(t1, q1)
                            t2, t3 = add_rn_f32(t2, q2), add_rn_f32(t3, q3)
                        self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r_base, col_out, lane)
                else:
                    if warp < grp_rows:
                        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                        if cutlass.const_expr(not self.raw_f32):
                            sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                            sv0, sv1 = f16x2_to_f32x2(sv01)
                            sv2, sv3 = f16x2_to_f32x2(sv23)
                            sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                        rl = warp
                        while rl < grp_rows:
                            r_addr = base_mgrp + rl.to(Int64) * row_b
                            t0, t1, t2, t3 = self._reduce_row_canonical_1w(r_addr, sp_stride, s_live, partial_f16)
                            self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r_base + rl, col_out, lane)
                            rl += Int32(nw)
            else:
                if warp < grp_rows:
                    sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                    if cutlass.const_expr(not self.raw_f32):
                        sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    rl = warp
                    while rl < grp_rows:
                        r_addr = base_mgrp + rl.to(Int64) * row_b
                        t0, t1, t2, t3 = self._reduce_row_canonical_1w(r_addr, sp_stride, s_live, partial_f16)
                        self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r_base + rl, col_out, lane)
                        rl += Int32(nw)

    @cute.jit
    def _decode_task_coords(
        self, task: Int32, nw: cutlass.Constexpr, s_live: cutlass.Constexpr, m_split: cutlass.Constexpr
    ):
        n_tiles = self.n128 * (8 // nw)
        if cutlass.const_expr(m_split > 1):
            m_grp = task % Int32(m_split)
            t2 = task // Int32(m_split)
        else:
            m_grp = Int32(0)
            t2 = task
        if cutlass.const_expr(s_live == 1):
            nb_tile = t2
            sp = Int32(0)
        elif cutlass.const_expr(self.input_units):
            nb_tile = t2 % Int32(n_tiles)
            sp = t2 // Int32(n_tiles)
        else:
            sp = t2 % Int32(s_live)
            nb_tile = t2 // Int32(s_live)
        if cutlass.const_expr(nw == 4):
            nb = nb_tile >> Int32(1)
            half = nb_tile & Int32(1)
        else:
            nb = nb_tile
            half = Int32(0)
        return nb, half, sp, m_grp

    # -----------------------------------------------------------------------
    # K128 Inner Compute Helpers (m<=8 and m>=16)
    # -----------------------------------------------------------------------

    @cute.jit
    def _compute_one_k128_m8(
        self,
        acc_f16, acc_f32,
        u0_buf, u1_buf,
        sx_rd: Int32,
        w_kb: Int64, w_next: Int64,
        has_next: Int32,
        k16_smem_stride: cutlass.Constexpr,
        prefetch_k16: cutlass.Constexpr,
        is_single_k128: cutlass.Constexpr,
        policy: Uint64,
        prev_lane: Int32, shift: Int32, lane_pred: Int32,
        idx_a: Int32, idx_b: Int32, sel_flag: Int32,
    ):
        if cutlass.const_expr(prefetch_k16 == 8):
            for k16 in cutlass.range_constexpr(8):
                a0, a2 = _ldmatrix_x2(sx_rd + Int32(k16 * k16_smem_stride))
                u1_v = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                b0, b1, b2, b3 = self._decode_w(
                    u0_buf[k16], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                )
                if cutlass.const_expr(not is_single_k128):
                    if has_next:
                        nu0, nu1 = self._load_tile_words(
                            w_next, k16 * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[k16] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[k16] = nu1
                if cutlass.const_expr(self.use_f16_k128):
                    d01, _ = _f16_mma_m16n8k16_f16(
                        acc_f16[0], Uint32(0), a0, Uint32(0), a2, Uint32(0), b0, b1
                    )
                    acc_f16[0] = d01
                    d01, _ = _f16_mma_m16n8k16_f16(
                        acc_f16[1], Uint32(0), a0, Uint32(0), a2, Uint32(0), b2, b3
                    )
                    acc_f16[1] = d01
                else:
                    d0, d1, _, _ = self._mma_f32(
                        acc_f32[0, 0], acc_f32[0, 1], Float32(0.0), Float32(0.0),
                        a0, Uint32(0), a2, Uint32(0), b0, b1,
                    )
                    acc_f32[0, 0], acc_f32[0, 1] = d0, d1
                    d0, d1, _, _ = self._mma_f32(
                        acc_f32[1, 0], acc_f32[1, 1], Float32(0.0), Float32(0.0),
                        a0, Uint32(0), a2, Uint32(0), b2, b3,
                    )
                    acc_f32[1, 0], acc_f32[1, 1] = d0, d1
        else:
            for ki in cutlass.range_constexpr(4):
                a0, a2 = _ldmatrix_x2(sx_rd + Int32(ki * k16_smem_stride))
                u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                b0, b1, b2, b3 = self._decode_w(
                    u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                )
                nu0, nu1 = self._load_tile_words(
                    w_kb, (4 + ki) * self.k16_byte_stride, policy, lane_pred
                )
                u0_buf[ki] = nu0
                if cutlass.const_expr(self.needs_u1):
                    u1_buf[ki] = nu1
                if cutlass.const_expr(self.use_f16_k128):
                    d01, _ = _f16_mma_m16n8k16_f16(
                        acc_f16[0], Uint32(0), a0, Uint32(0), a2, Uint32(0), b0, b1
                    )
                    acc_f16[0] = d01
                    d01, _ = _f16_mma_m16n8k16_f16(
                        acc_f16[1], Uint32(0), a0, Uint32(0), a2, Uint32(0), b2, b3
                    )
                    acc_f16[1] = d01
                else:
                    d0, d1, _, _ = self._mma_f32(
                        acc_f32[0, 0], acc_f32[0, 1], Float32(0.0), Float32(0.0),
                        a0, Uint32(0), a2, Uint32(0), b0, b1,
                    )
                    acc_f32[0, 0], acc_f32[0, 1] = d0, d1
                    d0, d1, _, _ = self._mma_f32(
                        acc_f32[1, 0], acc_f32[1, 1], Float32(0.0), Float32(0.0),
                        a0, Uint32(0), a2, Uint32(0), b2, b3,
                    )
                    acc_f32[1, 0], acc_f32[1, 1] = d0, d1
            for ki in cutlass.range_constexpr(4):
                a0, a2 = _ldmatrix_x2(sx_rd + Int32((4 + ki) * k16_smem_stride))
                u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                b0, b1, b2, b3 = self._decode_w(
                    u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                )
                if cutlass.const_expr(not is_single_k128):
                    if has_next:
                        nu0, nu1 = self._load_tile_words(
                            w_next, ki * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[ki] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = nu1
                if cutlass.const_expr(self.use_f16_k128):
                    d01, _ = _f16_mma_m16n8k16_f16(
                        acc_f16[0], Uint32(0), a0, Uint32(0), a2, Uint32(0), b0, b1
                    )
                    acc_f16[0] = d01
                    d01, _ = _f16_mma_m16n8k16_f16(
                        acc_f16[1], Uint32(0), a0, Uint32(0), a2, Uint32(0), b2, b3
                    )
                    acc_f16[1] = d01
                else:
                    d0, d1, _, _ = self._mma_f32(
                        acc_f32[0, 0], acc_f32[0, 1], Float32(0.0), Float32(0.0),
                        a0, Uint32(0), a2, Uint32(0), b0, b1,
                    )
                    acc_f32[0, 0], acc_f32[0, 1] = d0, d1
                    d0, d1, _, _ = self._mma_f32(
                        acc_f32[1, 0], acc_f32[1, 1], Float32(0.0), Float32(0.0),
                        a0, Uint32(0), a2, Uint32(0), b2, b3,
                    )
                    acc_f32[1, 0], acc_f32[1, 1] = d0, d1

    @cute.jit
    def _mma_k16_active_step(
        self,
        acc_f16, acc_f32,
        sx_rd: Int32,
        k16_idx: cutlass.Constexpr,
        M_PAD: cutlass.Constexpr,
        eff_active: cutlass.Constexpr,
        b0: Uint32, b1: Uint32, b2: Uint32, b3: Uint32,
    ):
        """Execute all eff_active x 2 MMAs for one k16 step (no na double-buf when eff_active>=4 to save 4 regs)."""
        if cutlass.const_expr(eff_active >= 4):
            for mb in cutlass.range_constexpr(eff_active):
                ca0, ca1, ca2, ca3 = _ldmatrix_x4(
                    sx_rd + Int32(((2 * k16_idx) * M_PAD + mb * 16) * 16)
                )
                if cutlass.const_expr(self.use_f16_k128):
                    d01, d23 = _f16_mma_m16n8k16_f16(
                        acc_f16[mb, 0, 0], acc_f16[mb, 0, 1], ca0, ca1, ca2, ca3, b0, b1
                    )
                    acc_f16[mb, 0, 0], acc_f16[mb, 0, 1] = d01, d23
                    d01, d23 = _f16_mma_m16n8k16_f16(
                        acc_f16[mb, 1, 0], acc_f16[mb, 1, 1], ca0, ca1, ca2, ca3, b2, b3
                    )
                    acc_f16[mb, 1, 0], acc_f16[mb, 1, 1] = d01, d23
                else:
                    d0, d1, d2, d3 = self._mma_f32(
                        acc_f32[mb, 0, 0], acc_f32[mb, 0, 1], acc_f32[mb, 0, 2], acc_f32[mb, 0, 3],
                        ca0, ca1, ca2, ca3, b0, b1,
                    )
                    acc_f32[mb, 0, 0], acc_f32[mb, 0, 1], acc_f32[mb, 0, 2], acc_f32[mb, 0, 3] = d0, d1, d2, d3
                    d0, d1, d2, d3 = self._mma_f32(
                        acc_f32[mb, 1, 0], acc_f32[mb, 1, 1], acc_f32[mb, 1, 2], acc_f32[mb, 1, 3],
                        ca0, ca1, ca2, ca3, b2, b3,
                    )
                    acc_f32[mb, 1, 0], acc_f32[mb, 1, 1], acc_f32[mb, 1, 2], acc_f32[mb, 1, 3] = d0, d1, d2, d3
        else:
            ca0, ca1, ca2, ca3 = _ldmatrix_x4(sx_rd + Int32(((2 * k16_idx) * M_PAD) * 16))
            for mb in cutlass.range_constexpr(eff_active):
                if cutlass.const_expr(mb + 1 < eff_active):
                    na0, na1, na2, na3 = _ldmatrix_x4(
                        sx_rd + Int32(((2 * k16_idx) * M_PAD + (mb + 1) * 16) * 16)
                    )
                if cutlass.const_expr(self.use_f16_k128):
                    d01, d23 = _f16_mma_m16n8k16_f16(
                        acc_f16[mb, 0, 0], acc_f16[mb, 0, 1], ca0, ca1, ca2, ca3, b0, b1
                    )
                    acc_f16[mb, 0, 0], acc_f16[mb, 0, 1] = d01, d23
                    d01, d23 = _f16_mma_m16n8k16_f16(
                        acc_f16[mb, 1, 0], acc_f16[mb, 1, 1], ca0, ca1, ca2, ca3, b2, b3
                    )
                    acc_f16[mb, 1, 0], acc_f16[mb, 1, 1] = d01, d23
                else:
                    d0, d1, d2, d3 = self._mma_f32(
                        acc_f32[mb, 0, 0], acc_f32[mb, 0, 1], acc_f32[mb, 0, 2], acc_f32[mb, 0, 3],
                        ca0, ca1, ca2, ca3, b0, b1,
                    )
                    acc_f32[mb, 0, 0], acc_f32[mb, 0, 1], acc_f32[mb, 0, 2], acc_f32[mb, 0, 3] = d0, d1, d2, d3
                    d0, d1, d2, d3 = self._mma_f32(
                        acc_f32[mb, 1, 0], acc_f32[mb, 1, 1], acc_f32[mb, 1, 2], acc_f32[mb, 1, 3],
                        ca0, ca1, ca2, ca3, b2, b3,
                    )
                    acc_f32[mb, 1, 0], acc_f32[mb, 1, 1], acc_f32[mb, 1, 2], acc_f32[mb, 1, 3] = d0, d1, d2, d3
                if cutlass.const_expr(mb + 1 < eff_active):
                    ca0, ca1, ca2, ca3 = na0, na1, na2, na3

    @cute.jit
    def _compute_one_k128_active(
        self,
        acc_f16, acc_f32,
        u0_buf, u1_buf,
        sx_rd: Int32,
        w_kb: Int64, w_next: Int64,
        has_next: Int32,
        M_PAD: cutlass.Constexpr,
        eff_active: cutlass.Constexpr,
        prefetch_k16: cutlass.Constexpr,
        is_single_k128: cutlass.Constexpr,
        policy: Uint64,
        prev_lane: Int32, shift: Int32, lane_pred: Int32,
        idx_a: Int32, idx_b: Int32, sel_flag: Int32,
    ):
        if cutlass.const_expr(prefetch_k16 == 8):
            for k16 in cutlass.range_constexpr(8):
                u1_v = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                b0, b1, b2, b3 = self._decode_w(
                    u0_buf[k16], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                )
                if cutlass.const_expr(not is_single_k128):
                    if has_next:
                        nu0, nu1 = self._load_tile_words(
                            w_next, k16 * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[k16] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[k16] = nu1
                self._mma_k16_active_step(acc_f16, acc_f32, sx_rd, k16, M_PAD, eff_active, b0, b1, b2, b3)
        elif cutlass.const_expr(prefetch_k16 == 4):
            for ki in cutlass.range_constexpr(4):
                u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                b0, b1, b2, b3 = self._decode_w(
                    u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                )
                nu0, nu1 = self._load_tile_words(
                    w_kb, (4 + ki) * self.k16_byte_stride, policy, lane_pred
                )
                u0_buf[ki] = nu0
                if cutlass.const_expr(self.needs_u1):
                    u1_buf[ki] = nu1
                self._mma_k16_active_step(acc_f16, acc_f32, sx_rd, ki, M_PAD, eff_active, b0, b1, b2, b3)
            for ki in cutlass.range_constexpr(4):
                u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                b0, b1, b2, b3 = self._decode_w(
                    u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                )
                if cutlass.const_expr(not is_single_k128):
                    if has_next:
                        nu0, nu1 = self._load_tile_words(
                            w_next, ki * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[ki] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = nu1
                self._mma_k16_active_step(acc_f16, acc_f32, sx_rd, 4 + ki, M_PAD, eff_active, b0, b1, b2, b3)
        else:
            # prefetch_k16 == 2 (minimal register footprint at M=64!)
            for blk in cutlass.range_constexpr(4):
                for ki in cutlass.range_constexpr(2):
                    k16_i = blk * 2 + ki
                    u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                    b0, b1, b2, b3 = self._decode_w(
                        u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                    )
                    if cutlass.const_expr(blk < 3):
                        nu0, nu1 = self._load_tile_words(
                            w_kb, ((blk + 1) * 2 + ki) * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[ki] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = nu1
                    elif cutlass.const_expr(not is_single_k128):
                        if has_next:
                            nu0, nu1 = self._load_tile_words(
                                w_next, ki * self.k16_byte_stride, policy, lane_pred
                            )
                            u0_buf[ki] = nu0
                            if cutlass.const_expr(self.needs_u1):
                                u1_buf[ki] = nu1
                    self._mma_k16_active_step(
                        acc_f16, acc_f32, sx_rd, k16_i, M_PAD, eff_active, b0, b1, b2, b3
                    )

    @cute.jit
    def _compute_one_k64_m8(
        self,
        acc_f16, acc_f32,
        u0_buf, u1_buf,
        sx_rd: Int32,
        w_hb: Int64, w_next: Int64,
        has_next: Int32,
        k16_smem_stride: cutlass.Constexpr,
        prefetch_k16: cutlass.Constexpr,
        policy: Uint64,
        prev_lane: Int32, shift: Int32, lane_pred: Int32,
        idx_a: Int32, idx_b: Int32, sel_flag: Int32,
    ):
        if cutlass.const_expr(prefetch_k16 == 4):
            for k16 in cutlass.range_constexpr(4):
                a0, a2 = _ldmatrix_x2(sx_rd + Int32(k16 * k16_smem_stride))
                u1_v = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                b0, b1, b2, b3 = self._decode_w(
                    u0_buf[k16], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                )
                if has_next:
                    nu0, nu1 = self._load_tile_words(
                        w_next, k16 * self.k16_byte_stride, policy, lane_pred
                    )
                    u0_buf[k16] = nu0
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf[k16] = nu1
                if cutlass.const_expr(self.use_f16_k128):
                    d01, _ = _f16_mma_m16n8k16_f16(
                        acc_f16[0], Uint32(0), a0, Uint32(0), a2, Uint32(0), b0, b1
                    )
                    acc_f16[0] = d01
                    d01, _ = _f16_mma_m16n8k16_f16(
                        acc_f16[1], Uint32(0), a0, Uint32(0), a2, Uint32(0), b2, b3
                    )
                    acc_f16[1] = d01
                else:
                    d0, d1, _, _ = self._mma_f32(
                        acc_f32[0, 0], acc_f32[0, 1], Float32(0.0), Float32(0.0),
                        a0, Uint32(0), a2, Uint32(0), b0, b1,
                    )
                    acc_f32[0, 0], acc_f32[0, 1] = d0, d1
                    d0, d1, _, _ = self._mma_f32(
                        acc_f32[1, 0], acc_f32[1, 1], Float32(0.0), Float32(0.0),
                        a0, Uint32(0), a2, Uint32(0), b2, b3,
                    )
                    acc_f32[1, 0], acc_f32[1, 1] = d0, d1
        else:
            for blk in cutlass.range_constexpr(2):
                for ki in cutlass.range_constexpr(2):
                    k16_i = blk * 2 + ki
                    a0, a2 = _ldmatrix_x2(sx_rd + Int32(k16_i * k16_smem_stride))
                    u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                    b0, b1, b2, b3 = self._decode_w(
                        u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                    )
                    if cutlass.const_expr(blk == 0):
                        nu0, nu1 = self._load_tile_words(
                            w_hb, (2 + ki) * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[ki] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = nu1
                    elif has_next:
                        nu0, nu1 = self._load_tile_words(
                            w_next, ki * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[ki] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = nu1
                    if cutlass.const_expr(self.use_f16_k128):
                        d01, _ = _f16_mma_m16n8k16_f16(
                            acc_f16[0], Uint32(0), a0, Uint32(0), a2, Uint32(0), b0, b1
                        )
                        acc_f16[0] = d01
                        d01, _ = _f16_mma_m16n8k16_f16(
                            acc_f16[1], Uint32(0), a0, Uint32(0), a2, Uint32(0), b2, b3
                        )
                        acc_f16[1] = d01
                    else:
                        d0, d1, _, _ = self._mma_f32(
                            acc_f32[0, 0], acc_f32[0, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b0, b1,
                        )
                        acc_f32[0, 0], acc_f32[0, 1] = d0, d1
                        d0, d1, _, _ = self._mma_f32(
                            acc_f32[1, 0], acc_f32[1, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b2, b3,
                        )
                        acc_f32[1, 0], acc_f32[1, 1] = d0, d1

    @cute.jit
    def _compute_one_k64_active(
        self,
        acc_f16, acc_f32,
        u0_buf, u1_buf,
        sx_rd: Int32,
        w_hb: Int64, w_next: Int64,
        has_next: Int32,
        M_PAD: cutlass.Constexpr,
        eff_active: cutlass.Constexpr,
        prefetch_k16: cutlass.Constexpr,
        policy: Uint64,
        prev_lane: Int32, shift: Int32, lane_pred: Int32,
        idx_a: Int32, idx_b: Int32, sel_flag: Int32,
    ):
        if cutlass.const_expr(prefetch_k16 == 4):
            for k16 in cutlass.range_constexpr(4):
                u1_v = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                b0, b1, b2, b3 = self._decode_w(
                    u0_buf[k16], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                )
                if has_next:
                    nu0, nu1 = self._load_tile_words(
                        w_next, k16 * self.k16_byte_stride, policy, lane_pred
                    )
                    u0_buf[k16] = nu0
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf[k16] = nu1
                self._mma_k16_active_step(
                    acc_f16, acc_f32, sx_rd, k16, M_PAD, eff_active, b0, b1, b2, b3
                )
        else:
            for blk in cutlass.range_constexpr(2):
                for ki in cutlass.range_constexpr(2):
                    k16_i = blk * 2 + ki
                    u1_v = u1_buf[ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                    b0, b1, b2, b3 = self._decode_w(
                        u0_buf[ki], u1_v, prev_lane, shift, idx_a, idx_b, sel_flag
                    )
                    if cutlass.const_expr(blk == 0):
                        nu0, nu1 = self._load_tile_words(
                            w_hb, (2 + ki) * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[ki] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = nu1
                    elif has_next:
                        nu0, nu1 = self._load_tile_words(
                            w_next, ki * self.k16_byte_stride, policy, lane_pred
                        )
                        u0_buf[ki] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = nu1
                    self._mma_k16_active_step(
                        acc_f16, acc_f32, sx_rd, k16_i, M_PAD, eff_active, b0, b1, b2, b3
                    )

    # -----------------------------------------------------------------------
    # Main M<=8 Loop
    # -----------------------------------------------------------------------

    @cute.jit
    def _run_m8_loop(
        self,
        task: Int32, step: Int32, total_tiles: Int32,
        tid: Int32, warp: Int32, lane: Int32,
        sx: Int32, s_epi: Int32, flag_addr: Int32,
        nw: cutlass.Constexpr,
        stages: cutlass.Constexpr,
        prefetch_k16: cutlass.Constexpr,
        pre_rotated: cutlass.Constexpr,
        fused_reduce: cutlass.Constexpr,
        max_grp_rows: cutlass.Constexpr,
        row_cap_p: Int32,
        x_ptr: Int64, suh_ptr: Int64, xrot_ptr: Int64, payload_ptr: Int64, svh_ptr: Int64,
        partial_ptr: Int64, counters_ptr: Int64, output_ptr: Int64,
        w_base: Int64,
        rows: Int32, policy: Uint64,
        prev_lane: Int32, shift: Int32, lane_pred: Int32,
        idx_a: Int32, idx_b: Int32, sel_flag: Int32,
        dynamic_m_split: cutlass.Constexpr = False,
    ):
        M_PAD = 9
        stage_bytes = 16 * M_PAD * 16
        stage_bytes_k64 = 8 * M_PAD * 16
        row_iters = 8 // nw
        s_live = self.splits
        uses_partial = (s_live > 1) or (nw == 4)
        partial_f16 = self._partial_is_f16(s_live)
        arrivals = s_live * (8 // nw)
        short_k = (self.k64_q <= 5) if self.use_k64 else (self.k128_per_split <= 2)
        warp_rows = 1 if (not pre_rotated and max_grp_rows == 1 and short_k) else 0
        warp_inline_mode = warp_rows > 0
        k16_smem_stride = (32 * warp_rows) if warp_inline_mode else (2 * M_PAD * 16)
        sx_warp = sx + warp * Int32(256 * max(1, warp_rows))
        sx_h128_base = sx + ((lane >> Int32(1)) * Int32(M_PAD)) * Int32(16) + (lane & Int32(1)) * Int32(8)
        k8_cp = tid & Int32(15)
        r0_cp = tid >> Int32(4)
        sx_cp = sx + (k8_cp * Int32(M_PAD) + r0_cp) * Int32(16)
        k8_cp64 = tid & Int32(7)
        r0_cp64 = tid >> Int32(3)
        sx_cp64 = sx + (k8_cp64 * Int32(M_PAD) + r0_cp64) * Int32(16)
        sx_ldm = (
            sx_warp + (((lane >> Int32(3)) & Int32(1)) * Int32(warp_rows) + (lane & Int32(warp_rows - 1))) * Int32(16)
            if cutlass.const_expr(warp_inline_mode)
            else sx + (((lane >> Int32(3)) & Int32(1)) * Int32(M_PAD) + (lane & Int32(7))) * Int32(16)
        )
        lane_r = lane >> Int32(2)
        lane_c = (lane & Int32(3)) * Int32(2)
        smem_out_f32 = s_epi + (lane_r * Int32(132) + warp * Int32(16) + lane_c) * Int32(4)
        smem_out_f16 = s_epi + (lane_r * Int32(132) + warp * Int32(16) + lane_c) * Int32(2)

        while task < total_tiles:
            nb, half, sp, _ = self._decode_task_coords(task, nw, s_live, 1)
            warp_n16 = half * Int32(4) + warp if cutlass.const_expr(nw == 4) else warp

            total = cute.make_rmem_tensor((2, 2), Float32)
            k128_f16 = cute.make_rmem_tensor((2,), Uint32)
            if cutlass.const_expr(not self.use_f16_k128):
                total.fill(Float32(0.0))

            u0_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)
            u1_buf = cute.make_rmem_tensor((prefetch_k16 if self.needs_u1 else 1,), Uint32)

            if cutlass.const_expr(self.use_k64):
                h_start = self._k64_split_start(sp)
                h_cnt = self._k64_split_len(sp)
                w_hb = self._w_ptr_for_hb(w_base, nb, warp_n16, h_start)
                kb_init = h_start >> Int32(1)
                if cutlass.const_expr(pre_rotated):
                    self._cp_async_stage_a_k64(
                        xrot_ptr, sx_cp64, h_start, Int32(0), r0_cp64, k8_cp64, rows, nw, 8, 0
                    )
                    _cp_async_commit_group()
                    for ki in cutlass.range_constexpr(prefetch_k16):
                        u0, u1 = self._load_tile_words(w_hb, ki * self.k16_byte_stride, policy, lane_pred)
                        u0_buf[ki] = u0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = u1
                    _cp_async_wait_group_0()
                    cute.arch.sync_threads()
                elif cutlass.const_expr(warp_inline_mode):
                    for ki in cutlass.range_constexpr(prefetch_k16):
                        u0, u1 = self._load_tile_words(w_hb, ki * self.k16_byte_stride, policy, lane_pred)
                        u0_buf[ki] = u0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = u1
                    self._stage_warp_inline(x_ptr, suh_ptr, sx_warp, kb_init, rows, lane, warp_rows)
                else:
                    for ki in cutlass.range_constexpr(prefetch_k16):
                        u0, u1 = self._load_tile_words(w_hb, ki * self.k16_byte_stride, policy, lane_pred)
                        u0_buf[ki] = u0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = u1
                    init_st = (kb_init & Int32(1)) * Int32(stage_bytes)
                    self._stage_smem_a_inline(
                        x_ptr, suh_ptr, sx_h128_base + init_st, kb_init, Int32(0), warp, lane, rows, nw, row_iters, 0
                    )
                    cute.arch.sync_threads()

                for hi in cutlass.range(h_cnt, unroll=1):
                    hb = h_start + hi
                    kb = hb >> Int32(1)
                    hb_half = hb & Int32(1)
                    has_next = (hi + Int32(1)) < h_cnt
                    w_next = w_hb + cutlass.select_(
                        hb_half == Int32(0),
                        Int64(4 * self.k16_byte_stride),
                        Int64(self.k128_step_bytes - 4 * self.k16_byte_stride),
                    )
                    if cutlass.const_expr(pre_rotated):
                        sx_rd = sx_ldm + (hi & Int32(1)) * Int32(stage_bytes_k64)
                        if has_next:
                            next_st = ((hi + Int32(1)) & Int32(1)) * Int32(stage_bytes_k64)
                            self._cp_async_stage_a_k64(
                                xrot_ptr, sx_cp64 + next_st, hb + Int32(1), Int32(0),
                                r0_cp64, k8_cp64, rows, nw, 8, 0,
                            )
                            _cp_async_commit_group()
                    elif cutlass.const_expr(warp_inline_mode):
                        sx_rd = sx_ldm + hb_half * Int32(128 * warp_rows)
                    else:
                        sx_rd = sx_ldm + (kb & Int32(1)) * Int32(stage_bytes) + hb_half * Int32(8 * M_PAD * 16)
                    if cutlass.const_expr(self.use_f16_k128):
                        k128_f16[0] = Uint32(0)
                        k128_f16[1] = Uint32(0)
                    self._compute_one_k64_m8(
                        k128_f16, total, u0_buf, u1_buf, sx_rd, w_hb, w_next, has_next,
                        k16_smem_stride, prefetch_k16, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                    )
                    if cutlass.const_expr(self.use_f16_k128 and not partial_f16):
                        f0, f1 = f16x2_to_f32x2(k128_f16[0])
                        f2, f3 = f16x2_to_f32x2(k128_f16[1])
                        if hi == Int32(0):
                            total[0, 0], total[0, 1], total[1, 0], total[1, 1] = f0, f1, f2, f3
                        else:
                            total[0, 0] = add_rn_f32(total[0, 0], f0)
                            total[0, 1] = add_rn_f32(total[0, 1], f1)
                            total[1, 0] = add_rn_f32(total[1, 0], f2)
                            total[1, 1] = add_rn_f32(total[1, 1], f3)
                    if has_next:
                        if cutlass.const_expr(pre_rotated):
                            _cp_async_wait_group_0()
                            w_hb = w_next
                            cute.arch.sync_threads()
                        elif cutlass.const_expr(warp_inline_mode):
                            if hb_half != Int32(0):
                                cute.arch.sync_warp()
                                self._stage_warp_inline(x_ptr, suh_ptr, sx_warp, kb + Int32(1), rows, lane, warp_rows)
                            w_hb = w_next
                        else:
                            if hb_half != Int32(0):
                                next_st = ((kb + Int32(1)) & Int32(1)) * Int32(stage_bytes)
                                self._stage_smem_a_inline(
                                    x_ptr, suh_ptr, sx_h128_base + next_st,
                                    kb + Int32(1), Int32(0), warp, lane, rows, nw, row_iters, 0,
                                )
                                cute.arch.sync_threads()
                            w_hb = w_next
            else:
                kb0 = sp * Int32(self.k128_per_split)
                if cutlass.const_expr(self.input_units):
                    tile_kb0 = kb0.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + warp_n16.to(Int64)
                else:
                    tile_kb0 = nb.to(Int64) * Int64(self.k // 16 * 8) + kb0.to(Int64) * Int64(64) + warp_n16.to(Int64)
                w_kb = w_base + tile_kb0 * Int64(self.tile_bytes)

                if cutlass.const_expr(pre_rotated):
                    self._cp_async_stage_a(xrot_ptr, sx_cp, kb0, Int32(0), r0_cp, k8_cp, rows, nw, 8, 0)
                    _cp_async_commit_group()
                    for ki in cutlass.range_constexpr(prefetch_k16):
                        u0, u1 = self._load_tile_words(w_kb, ki * self.k16_byte_stride, policy, lane_pred)
                        u0_buf[ki] = u0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = u1
                    _cp_async_wait_group_0()
                    cute.arch.sync_threads()
                elif cutlass.const_expr(warp_inline_mode):
                    for ki in cutlass.range_constexpr(prefetch_k16):
                        u0, u1 = self._load_tile_words(w_kb, ki * self.k16_byte_stride, policy, lane_pred)
                        u0_buf[ki] = u0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = u1
                    self._stage_warp_inline(x_ptr, suh_ptr, sx_warp, kb0, rows, lane, warp_rows)
                else:
                    for ki in cutlass.range_constexpr(prefetch_k16):
                        u0, u1 = self._load_tile_words(w_kb, ki * self.k16_byte_stride, policy, lane_pred)
                        u0_buf[ki] = u0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[ki] = u1
                    self._stage_smem_a_inline(
                        x_ptr, suh_ptr, sx_h128_base, kb0, Int32(0), warp, lane, rows, nw, row_iters, 0
                    )
                    cute.arch.sync_threads()

                if cutlass.const_expr(self.k128_per_split == 1):
                    if cutlass.const_expr(self.use_f16_k128):
                        k128_f16[0] = Uint32(0)
                        k128_f16[1] = Uint32(0)
                    self._compute_one_k128_m8(
                        k128_f16, total, u0_buf, u1_buf, sx_ldm, w_kb, w_kb, Int32(0),
                        k16_smem_stride, prefetch_k16, True, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                    )
                    if cutlass.const_expr(self.use_f16_k128 and not partial_f16):
                        f0, f1 = f16x2_to_f32x2(k128_f16[0])
                        f2, f3 = f16x2_to_f32x2(k128_f16[1])
                        total[0, 0], total[0, 1], total[1, 0], total[1, 1] = f0, f1, f2, f3
                else:
                    for bi in cutlass.range(self.k128_per_split, unroll=1):
                        st_off = (
                            Int32(0)
                            if cutlass.const_expr(warp_inline_mode or stages != 2)
                            else (bi & Int32(1)) * Int32(stage_bytes)
                        )
                        sx_rd = sx_ldm + st_off
                        w_next = w_kb + Int64(self.k128_step_bytes)
                        has_next = (bi + Int32(1)) < Int32(self.k128_per_split)
                        if cutlass.const_expr(pre_rotated):
                            if has_next:
                                next_st = ((bi + Int32(1)) & Int32(1)) * Int32(stage_bytes)
                                self._cp_async_stage_a(
                                    xrot_ptr, sx_cp + next_st, kb0 + bi + Int32(1), Int32(0),
                                    r0_cp, k8_cp, rows, nw, 8, 0,
                                )
                                _cp_async_commit_group()
                        if cutlass.const_expr(self.use_f16_k128):
                            k128_f16[0] = Uint32(0)
                            k128_f16[1] = Uint32(0)
                        self._compute_one_k128_m8(
                            k128_f16, total, u0_buf, u1_buf, sx_rd, w_kb, w_next, has_next,
                            k16_smem_stride, prefetch_k16, False, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                        )
                        if cutlass.const_expr(self.use_f16_k128):
                            f0, f1 = f16x2_to_f32x2(k128_f16[0])
                            f2, f3 = f16x2_to_f32x2(k128_f16[1])
                            if bi == Int32(0):
                                total[0, 0], total[0, 1], total[1, 0], total[1, 1] = f0, f1, f2, f3
                            else:
                                total[0, 0] = add_rn_f32(total[0, 0], f0)
                                total[0, 1] = add_rn_f32(total[0, 1], f1)
                                total[1, 0] = add_rn_f32(total[1, 0], f2)
                                total[1, 1] = add_rn_f32(total[1, 1], f3)
                        if has_next:
                            if cutlass.const_expr(pre_rotated):
                                _cp_async_wait_group_0()
                                w_kb = w_next
                                cute.arch.sync_threads()
                            elif cutlass.const_expr(warp_inline_mode):
                                cute.arch.sync_warp()
                                self._stage_warp_inline(x_ptr, suh_ptr, sx_warp, kb0 + bi + Int32(1), rows, lane, warp_rows)
                                w_kb = w_next
                            else:
                                next_st = ((bi + Int32(1)) & Int32(1)) * Int32(stage_bytes)
                                self._stage_smem_a_inline(
                                    x_ptr, suh_ptr, sx_h128_base + next_st,
                                    kb0 + bi + Int32(1), Int32(0), warp, lane, rows, nw, row_iters, 0,
                                )
                                w_kb = w_next
                                cute.arch.sync_threads()

            if cutlass.const_expr(not uses_partial):
                st_shared_v2_f32_offset(smem_out_f32, 0, total[0, 0], total[0, 1])
                st_shared_v2_f32_offset(smem_out_f32, 32, total[1, 0], total[1, 1])
                cute.arch.sync_threads()
                if warp < rows:
                    col_out = nb * Int32(128) + lane * Int32(4)
                    sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                    if cutlass.const_expr(not self.raw_f32):
                        sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        inv_s = Float32(_INV_SQRT_128)
                        sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    v0, v1, v2, v3 = _ld_shared_v4_f32(s_epi + (warp * Int32(132) + lane * Int32(4)) * Int32(4))
                    self._emit_h128_row(v0, v1, v2, v3, sv0, sv1, sv2, sv3, output_ptr, warp, col_out, lane)
            else:
                elem_b = 2 if partial_f16 else 4
                row_b = Int64(128 * elem_b)
                sp_stride = row_cap_p.to(Int64) * row_b
                nb_sp_base = partial_ptr + (nb.to(Int64) * Int64(s_live) + sp.to(Int64)) * sp_stride
                if cutlass.const_expr(nw == 8):
                    # Coalesced 32-lane partial store via dedicated s_epi (0 pre-barrier, 4x-8x fewer L2 store sectors!)
                    if cutlass.const_expr(partial_f16):
                        if lane_r < rows:
                            _st_shared_u32_off(smem_out_f16, 0, k128_f16[0])
                            _st_shared_u32_off(smem_out_f16, 16, k128_f16[1])
                    else:
                        if lane_r < rows:
                            st_shared_v2_f32_offset(smem_out_f32, 0, total[0, 0], total[0, 1])
                            st_shared_v2_f32_offset(smem_out_f32, 32, total[1, 0], total[1, 1])
                    cute.arch.sync_threads()
                    if cutlass.const_expr(fused_reduce and max_grp_rows in (1, 2, 4)):
                        # Warp 0 writes all rows (1..4) coalesced -> sync_warp suffices before atomic (0 CTA BAR!)
                        if warp == Int32(0):
                            for ri in cutlass.range_constexpr(max_grp_rows):
                                if Int32(ri) < rows:
                                    p_row = nb_sp_base + Int64(ri) * row_b + (lane * Int32(4)).to(Int64) * Int64(elem_b)
                                    if cutlass.const_expr(partial_f16):
                                        v01, v23 = _ld_shared_v2_u32(s_epi + (Int32(ri * 132) + lane * Int32(4)) * Int32(2))
                                        _st_global_cg_v2_u32(p_row, v01, v23)
                                    else:
                                        v0, v1, v2, v3 = _ld_shared_v4_f32(s_epi + (Int32(ri * 132) + lane * Int32(4)) * Int32(4))
                                        _st_global_cg_v4_f32(p_row, v0, v1, v2, v3)
                    else:
                        if warp < rows:
                            p_row = nb_sp_base + warp.to(Int64) * row_b + (lane * Int32(4)).to(Int64) * Int64(elem_b)
                            if cutlass.const_expr(partial_f16):
                                v01, v23 = _ld_shared_v2_u32(s_epi + (warp * Int32(132) + lane * Int32(4)) * Int32(2))
                                _st_global_cg_v2_u32(p_row, v01, v23)
                            else:
                                v0, v1, v2, v3 = _ld_shared_v4_f32(s_epi + (warp * Int32(132) + lane * Int32(4)) * Int32(4))
                                _st_global_cg_v4_f32(p_row, v0, v1, v2, v3)
                else:
                    if lane_r < rows:
                        col128 = warp_n16 * Int32(16) + lane_c
                        p_off = nb_sp_base + lane_r.to(Int64) * row_b + col128.to(Int64) * Int64(elem_b)
                        if cutlass.const_expr(partial_f16):
                            _st_global_cg_u32(p_off, k128_f16[0])
                            _st_global_cg_u32(p_off + Int64(16), k128_f16[1])
                        else:
                            _st_global_cg_v2_f32(p_off, total[0, 0], total[0, 1])
                            _st_global_cg_v2_f32(p_off + Int64(32), total[1, 0], total[1, 1])

                if cutlass.const_expr(fused_reduce):
                    if cutlass.const_expr(nw == 8 and max_grp_rows in (1, 2, 4)):
                        # Only warp 0 wrote global memory -> sync_warp suffices before atomic!
                        cute.arch.sync_warp()
                    else:
                        cute.arch.sync_threads()
                    if tid == Int32(0):
                        cnt_addr = counters_ptr + nb.to(Int64) * Int64(_COUNTER_STRIDE_INTS * 4)
                        old = _fence_and_atomic_add_u32(cnt_addr, Uint32(1))
                        is_last_u = (old == Uint32(arrivals - 1)).to(Uint32)
                        if is_last_u != Uint32(0):
                            _st_global_relaxed_u32(cnt_addr, Uint32(0))
                        _st_shared_u32(flag_addr, is_last_u)
                    cute.arch.sync_threads()
                    if _ld_shared_u32_sync(flag_addr) != Uint32(0):
                        self._last_cta_reduce_and_egress(
                            partial_ptr, svh_ptr, output_ptr, sx, nb, Int32(0), Int32(0),
                            rows, row_cap_p, warp, lane, nw, 1, s_live, max_grp_rows, partial_f16,
                        )

            if task + step < total_tiles:
                cute.arch.sync_threads()
            task += step

    # -----------------------------------------------------------------------
    # Main Active Loop (M >= 16, supports M_split and Canonical s_live in {S, G, 1})
    # -----------------------------------------------------------------------

    @cute.jit
    def _run_k64_active_tile(
        self,
        total, k128_f16, chunk_acc, grp_acc, u0_buf, u1_buf,
        sx_cp64: Int32, sx_h128_base: Int32, sx_ldm: Int32,
        r0_cp64: Int32, k8_cp64: Int32,
        nb: Int32, warp_n16: Int32, sp: Int32, r_base: Int32,
        warp: Int32, lane: Int32, rows: Int32,
        nw: cutlass.Constexpr, eff_active: cutlass.Constexpr,
        prefetch_k16: cutlass.Constexpr, guaranteed_rows: cutlass.Constexpr,
        pre_rotated: cutlass.Constexpr, s_live: cutlass.Constexpr,
        partial_f16: cutlass.Constexpr, need_grp_f32: cutlass.Constexpr,
        M: cutlass.Constexpr, M_PAD: cutlass.Constexpr,
        stage_bytes: cutlass.Constexpr, stage_bytes_k64: cutlass.Constexpr,
        row_iters: cutlass.Constexpr,
        x_ptr: Int64, suh_ptr: Int64, xrot_ptr: Int64, w_base: Int64,
        policy: Uint64,
        prev_lane: Int32, shift: Int32, lane_pred: Int32,
        idx_a: Int32, idx_b: Int32, sel_flag: Int32,
    ):
        """K64-granularity active K-loop supporting s_live in {S, G, 1} with exact canonical order."""
        if cutlass.const_expr(s_live == self.splits):
            c_start = sp
            c_cnt = Int32(1)
        elif cutlass.const_expr(s_live == 1):
            c_start = Int32(0)
            c_cnt = Int32(self.splits)
        else:
            c_start, c_cnt = self._group_split_range(sp)

        h_start = self._k64_split_start(c_start)
        h_end = self._k64_split_start(c_start + c_cnt)
        h_cnt = h_end - h_start
        w_hb = self._w_ptr_for_hb(w_base, nb, warp_n16, h_start)
        kb_init = h_start >> Int32(1)

        if cutlass.const_expr(pre_rotated):
            self._cp_async_stage_a_k64(
                xrot_ptr, sx_cp64, h_start, r_base, r0_cp64, k8_cp64, rows, nw, M, guaranteed_rows
            )
            _cp_async_commit_group()
            for ki in cutlass.range_constexpr(prefetch_k16):
                u0, u1 = self._load_tile_words(w_hb, ki * self.k16_byte_stride, policy, lane_pred)
                u0_buf[ki] = u0
                if cutlass.const_expr(self.needs_u1):
                    u1_buf[ki] = u1
            _cp_async_wait_group_0()
        else:
            for ki in cutlass.range_constexpr(prefetch_k16):
                u0, u1 = self._load_tile_words(w_hb, ki * self.k16_byte_stride, policy, lane_pred)
                u0_buf[ki] = u0
                if cutlass.const_expr(self.needs_u1):
                    u1_buf[ki] = u1
            init_st = (kb_init & Int32(1)) * Int32(stage_bytes)
            self._stage_smem_a_inline(
                x_ptr, suh_ptr, sx_h128_base + init_st, kb_init, r_base, warp, lane, rows,
                nw, row_iters, guaranteed_rows,
            )
        cute.arch.sync_threads()

        c_cur = c_start
        b_in_c = Int32(0)
        c_len = self._k64_split_len(c_start)
        c_done = Int32(0)
        g_cur = Int32(0)
        p_in_g = Int32(0)
        _, g_len = self._group_split_range(Int32(0))

        for hi in cutlass.range(h_cnt, unroll=1):
            hb = h_start + hi
            kb = hb >> Int32(1)
            hb_half = hb & Int32(1)
            has_next = (hi + Int32(1)) < h_cnt
            w_next = w_hb + cutlass.select_(
                hb_half == Int32(0),
                Int64(4 * self.k16_byte_stride),
                Int64(self.k128_step_bytes - 4 * self.k16_byte_stride),
            )
            if cutlass.const_expr(pre_rotated):
                sx_rd = sx_ldm + (hi & Int32(1)) * Int32(stage_bytes_k64)
                if has_next:
                    next_st = ((hi + Int32(1)) & Int32(1)) * Int32(stage_bytes_k64)
                    self._cp_async_stage_a_k64(
                        xrot_ptr, sx_cp64 + next_st, hb + Int32(1), r_base,
                        r0_cp64, k8_cp64, rows, nw, M, guaranteed_rows,
                    )
                    _cp_async_commit_group()
            else:
                sx_rd = sx_ldm + (kb & Int32(1)) * Int32(stage_bytes) + hb_half * Int32(8 * M_PAD * 16)

            if cutlass.const_expr(self.use_f16_k128):
                for mb in cutlass.range_constexpr(eff_active):
                    for n8 in cutlass.range_constexpr(2):
                        k128_f16[mb, n8, 0] = Uint32(0)
                        k128_f16[mb, n8, 1] = Uint32(0)
            elif cutlass.const_expr(s_live < self.splits):
                if b_in_c == Int32(0):
                    chunk_acc.fill(Float32(0.0))

            if cutlass.const_expr(s_live == self.splits):
                self._compute_one_k64_active(
                    k128_f16, total, u0_buf, u1_buf, sx_rd, w_hb, w_next, has_next,
                    M_PAD, eff_active, prefetch_k16, policy,
                    prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                )
                if cutlass.const_expr(self.use_f16_k128 and not partial_f16):
                    for mb in cutlass.range_constexpr(eff_active):
                        for n8 in cutlass.range_constexpr(2):
                            f0, f1 = f16x2_to_f32x2(k128_f16[mb, n8, 0])
                            f2, f3 = f16x2_to_f32x2(k128_f16[mb, n8, 1])
                            if hi == Int32(0):
                                total[mb, n8, 0], total[mb, n8, 1] = f0, f1
                                total[mb, n8, 2], total[mb, n8, 3] = f2, f3
                            else:
                                total[mb, n8, 0] = add_rn_f32(total[mb, n8, 0], f0)
                                total[mb, n8, 1] = add_rn_f32(total[mb, n8, 1], f1)
                                total[mb, n8, 2] = add_rn_f32(total[mb, n8, 2], f2)
                                total[mb, n8, 3] = add_rn_f32(total[mb, n8, 3], f3)
            else:
                self._compute_one_k64_active(
                    k128_f16, chunk_acc, u0_buf, u1_buf, sx_rd, w_hb, w_next, has_next,
                    M_PAD, eff_active, prefetch_k16, policy,
                    prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                )
                if cutlass.const_expr(self.use_f16_k128):
                    for mb in cutlass.range_constexpr(eff_active):
                        for n8 in cutlass.range_constexpr(2):
                            f0, f1 = f16x2_to_f32x2(k128_f16[mb, n8, 0])
                            f2, f3 = f16x2_to_f32x2(k128_f16[mb, n8, 1])
                            if b_in_c == Int32(0):
                                chunk_acc[mb, n8, 0], chunk_acc[mb, n8, 1] = f0, f1
                                chunk_acc[mb, n8, 2], chunk_acc[mb, n8, 3] = f2, f3
                            else:
                                chunk_acc[mb, n8, 0] = add_rn_f32(chunk_acc[mb, n8, 0], f0)
                                chunk_acc[mb, n8, 1] = add_rn_f32(chunk_acc[mb, n8, 1], f1)
                                chunk_acc[mb, n8, 2] = add_rn_f32(chunk_acc[mb, n8, 2], f2)
                                chunk_acc[mb, n8, 3] = add_rn_f32(chunk_acc[mb, n8, 3], f3)
                b_in_c += Int32(1)
                if b_in_c == c_len:
                    if cutlass.const_expr(not need_grp_f32):
                        for mb in cutlass.range_constexpr(eff_active):
                            for n8 in cutlass.range_constexpr(2):
                                if c_done == Int32(0):
                                    total[mb, n8, 0], total[mb, n8, 1] = chunk_acc[mb, n8, 0], chunk_acc[mb, n8, 1]
                                    total[mb, n8, 2], total[mb, n8, 3] = chunk_acc[mb, n8, 2], chunk_acc[mb, n8, 3]
                                else:
                                    total[mb, n8, 0] = add_rn_f32(total[mb, n8, 0], chunk_acc[mb, n8, 0])
                                    total[mb, n8, 1] = add_rn_f32(total[mb, n8, 1], chunk_acc[mb, n8, 1])
                                    total[mb, n8, 2] = add_rn_f32(total[mb, n8, 2], chunk_acc[mb, n8, 2])
                                    total[mb, n8, 3] = add_rn_f32(total[mb, n8, 3], chunk_acc[mb, n8, 3])
                    else:
                        for mb in cutlass.range_constexpr(eff_active):
                            for n8 in cutlass.range_constexpr(2):
                                if p_in_g == Int32(0):
                                    grp_acc[mb, n8, 0], grp_acc[mb, n8, 1] = chunk_acc[mb, n8, 0], chunk_acc[mb, n8, 1]
                                    grp_acc[mb, n8, 2], grp_acc[mb, n8, 3] = chunk_acc[mb, n8, 2], chunk_acc[mb, n8, 3]
                                else:
                                    grp_acc[mb, n8, 0] = add_rn_f32(grp_acc[mb, n8, 0], chunk_acc[mb, n8, 0])
                                    grp_acc[mb, n8, 1] = add_rn_f32(grp_acc[mb, n8, 1], chunk_acc[mb, n8, 1])
                                    grp_acc[mb, n8, 2] = add_rn_f32(grp_acc[mb, n8, 2], chunk_acc[mb, n8, 2])
                                    grp_acc[mb, n8, 3] = add_rn_f32(grp_acc[mb, n8, 3], chunk_acc[mb, n8, 3])
                        p_in_g += Int32(1)
                        if p_in_g == g_len:
                            for mb in cutlass.range_constexpr(eff_active):
                                for n8 in cutlass.range_constexpr(2):
                                    if g_cur == Int32(0):
                                        total[mb, n8, 0], total[mb, n8, 1] = grp_acc[mb, n8, 0], grp_acc[mb, n8, 1]
                                        total[mb, n8, 2], total[mb, n8, 3] = grp_acc[mb, n8, 2], grp_acc[mb, n8, 3]
                                    else:
                                        total[mb, n8, 0] = add_rn_f32(total[mb, n8, 0], grp_acc[mb, n8, 0])
                                        total[mb, n8, 1] = add_rn_f32(total[mb, n8, 1], grp_acc[mb, n8, 1])
                                        total[mb, n8, 2] = add_rn_f32(total[mb, n8, 2], grp_acc[mb, n8, 2])
                                        total[mb, n8, 3] = add_rn_f32(total[mb, n8, 3], grp_acc[mb, n8, 3])
                            g_cur += Int32(1)
                            p_in_g = Int32(0)
                            _, g_len = self._group_split_range(g_cur)
                    c_done += Int32(1)
                    c_cur += Int32(1)
                    b_in_c = Int32(0)
                    c_len = self._k64_split_len(c_cur)

            if has_next:
                if cutlass.const_expr(pre_rotated):
                    _cp_async_wait_group_0()
                    w_hb = w_next
                    cute.arch.sync_threads()
                else:
                    if hb_half != Int32(0):
                        next_st = ((kb + Int32(1)) & Int32(1)) * Int32(stage_bytes)
                        self._stage_smem_a_inline(
                            x_ptr, suh_ptr, sx_h128_base + next_st,
                            kb + Int32(1), r_base, warp, lane, rows,
                            nw, row_iters, guaranteed_rows,
                        )
                        cute.arch.sync_threads()
                    w_hb = w_next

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
        m_split: cutlass.Constexpr,
        s_live: cutlass.Constexpr,
        max_grp_rows: cutlass.Constexpr,
        row_cap_p: Int32,
        x_ptr: Int64, suh_ptr: Int64, xrot_ptr: Int64, payload_ptr: Int64, svh_ptr: Int64,
        partial_ptr: Int64, counters_ptr: Int64, output_ptr: Int64,
        w_base: Int64,
        rows: Int32, policy: Uint64,
        prev_lane: Int32, shift: Int32, lane_pred: Int32,
        idx_a: Int32, idx_b: Int32, sel_flag: Int32,
        dynamic_m_split: cutlass.Constexpr = False,
    ):
        M = 16 * eff_active
        M_PAD = M + 1
        stage_bytes = 16 * M_PAD * 16
        stage_bytes_k64 = 8 * M_PAD * 16
        row_iters = M // nw
        uses_partial = (s_live > 1) or (nw == 4)
        partial_f16 = self._partial_is_f16(s_live)
        arrivals = s_live * (8 // nw)
        k128_cta = 0 if self.use_k64 else (self.k128 // s_live)
        is_single_k128 = (not self.use_k64) and (k128_cta == 1)
        # Canonical chunk structure inside one CTA when s_live < self.splits:
        G_tot = self.reduce_groups
        P_tot = self.splits // G_tot
        sx_h128_base = sx + ((lane >> Int32(1)) * Int32(M_PAD)) * Int32(16) + (lane & Int32(1)) * Int32(8)
        k8_cp = tid & Int32(15)
        r0_cp = tid >> Int32(4)
        sx_cp = sx + (k8_cp * Int32(M_PAD) + r0_cp) * Int32(16)
        k8_cp64 = tid & Int32(7)
        r0_cp64 = tid >> Int32(3)
        sx_cp64 = sx + (k8_cp64 * Int32(M_PAD) + r0_cp64) * Int32(16)
        sx_ldm = sx + ((lane >> Int32(4)) * Int32(M_PAD) + (lane & Int32(15))) * Int32(16)
        lane_r = lane >> Int32(2)
        lane_c = (lane & Int32(3)) * Int32(2)
        smem_out_w = sx + (lane_r * Int32(132) + warp * Int32(16) + lane_c) * Int32(4)

        if cutlass.const_expr(dynamic_m_split):
            m_hi = (rows > Int32(64)).to(Int32)
            eff_total_tiles = total_tiles << m_hi
        else:
            m_hi = Int32(0)
            eff_total_tiles = total_tiles

        while task < eff_total_tiles:
            if cutlass.const_expr(dynamic_m_split):
                m_grp = task & m_hi
                t2 = task >> m_hi
                nb, half, sp, _ = self._decode_task_coords(t2, nw, s_live, 1)
                r_base = m_grp << Int32(6)
            else:
                nb, half, sp, m_grp = self._decode_task_coords(task, nw, s_live, m_split)
                r_base = m_grp * Int32(M) if cutlass.const_expr(m_split > 1) else Int32(0)
            warp_n16 = half * Int32(4) + warp if cutlass.const_expr(nw == 4) else warp

            total = cute.make_rmem_tensor((eff_active, 2, 4), Float32)
            k128_f16 = cute.make_rmem_tensor((eff_active, 2, 2), Uint32)
            # Only allocate extra chunk/group accumulators when actually needed!
            need_chunk_f32 = (s_live < self.splits) and (self.use_k64 or self.k128_per_split > 1)
            need_grp_f32 = (
                (s_live == 1) and (self.splits > 1) and (G_tot > 1)
                and (self.reduce_gq > 1 or self.reduce_gr > 0)
            )
            chunk_acc = cute.make_rmem_tensor((eff_active if need_chunk_f32 else 1, 2, 4), Float32)
            grp_acc = cute.make_rmem_tensor((eff_active if need_grp_f32 else 1, 2, 4), Float32)
            if cutlass.const_expr(not self.use_f16_k128 and s_live == self.splits):
                total.fill(Float32(0.0))

            u0_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)
            u1_buf = cute.make_rmem_tensor((prefetch_k16 if self.needs_u1 else 1,), Uint32)

            if cutlass.const_expr(self.use_k64):
                self._run_k64_active_tile(
                    total, k128_f16, chunk_acc, grp_acc, u0_buf, u1_buf,
                    sx_cp64, sx_h128_base, sx_ldm, r0_cp64, k8_cp64,
                    nb, warp_n16, sp, r_base, warp, lane, rows,
                    nw, eff_active, prefetch_k16, guaranteed_rows,
                    pre_rotated, s_live, partial_f16, need_grp_f32,
                    M, M_PAD, stage_bytes, stage_bytes_k64, row_iters,
                    x_ptr, suh_ptr, xrot_ptr, w_base, policy,
                    prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                )
            else:
                kb0 = sp * Int32(k128_cta)
                if cutlass.const_expr(self.input_units):
                    tile_kb0 = kb0.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + warp_n16.to(Int64)
                else:
                    tile_kb0 = nb.to(Int64) * Int64(self.k // 16 * 8) + kb0.to(Int64) * Int64(64) + warp_n16.to(Int64)
                w_kb = w_base + tile_kb0 * Int64(self.tile_bytes)

                if cutlass.const_expr(pre_rotated):
                    self._cp_async_stage_a(
                        xrot_ptr, sx_cp, kb0, r_base, r0_cp, k8_cp, rows, nw, M, guaranteed_rows
                    )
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
                    self._stage_smem_a_inline(
                        x_ptr, suh_ptr, sx_h128_base, kb0, r_base, warp, lane, rows,
                        nw, row_iters, guaranteed_rows,
                    )
                cute.arch.sync_threads()

                if cutlass.const_expr(is_single_k128):
                    if cutlass.const_expr(self.use_f16_k128):
                        for mb in cutlass.range_constexpr(eff_active):
                            for n8 in cutlass.range_constexpr(2):
                                k128_f16[mb, n8, 0] = Uint32(0)
                                k128_f16[mb, n8, 1] = Uint32(0)
                    self._compute_one_k128_active(
                        k128_f16, total, u0_buf, u1_buf, sx_ldm, w_kb, w_kb, Int32(0),
                        M_PAD, eff_active, prefetch_k16, True, policy,
                        prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                    )
                    if cutlass.const_expr(self.use_f16_k128 and not partial_f16):
                        for mb in cutlass.range_constexpr(eff_active):
                            for n8 in cutlass.range_constexpr(2):
                                f0, f1 = f16x2_to_f32x2(k128_f16[mb, n8, 0])
                                f2, f3 = f16x2_to_f32x2(k128_f16[mb, n8, 1])
                                total[mb, n8, 0], total[mb, n8, 1] = f0, f1
                                total[mb, n8, 2], total[mb, n8, 3] = f2, f3
                else:
                    for bi in cutlass.range(k128_cta, unroll=1):
                        st_off = (bi & Int32(1)) * Int32(stage_bytes) if cutlass.const_expr(stages == 2) else Int32(0)
                        sx_rd = sx_ldm + st_off
                        w_next = w_kb + Int64(self.k128_step_bytes)
                        has_next = (bi + Int32(1)) < Int32(k128_cta)
                        if cutlass.const_expr(pre_rotated):
                            if has_next:
                                next_st = ((bi + Int32(1)) & Int32(1)) * Int32(stage_bytes)
                                self._cp_async_stage_a(
                                    xrot_ptr, sx_cp + next_st, kb0 + bi + Int32(1), r_base,
                                    r0_cp, k8_cp, rows, nw, M, guaranteed_rows,
                                )
                                _cp_async_commit_group()

                        if cutlass.const_expr(self.use_f16_k128):
                            for mb in cutlass.range_constexpr(eff_active):
                                for n8 in cutlass.range_constexpr(2):
                                    k128_f16[mb, n8, 0] = Uint32(0)
                                    k128_f16[mb, n8, 1] = Uint32(0)
                        elif cutlass.const_expr(s_live < self.splits):
                            in_chunk_start = (
                                True if cutlass.const_expr(self.k128_per_split == 1)
                                else ((bi % Int32(self.k128_per_split)) == Int32(0))
                            )
                            if in_chunk_start:
                                if cutlass.const_expr(need_chunk_f32):
                                    chunk_acc.fill(Float32(0.0))

                        if cutlass.const_expr(s_live == self.splits):
                            self._compute_one_k128_active(
                                k128_f16, total, u0_buf, u1_buf, sx_rd, w_kb, w_next, has_next,
                                M_PAD, eff_active, prefetch_k16, False, policy,
                                prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                            )
                            if cutlass.const_expr(self.use_f16_k128):
                                for mb in cutlass.range_constexpr(eff_active):
                                    for n8 in cutlass.range_constexpr(2):
                                        f0, f1 = f16x2_to_f32x2(k128_f16[mb, n8, 0])
                                        f2, f3 = f16x2_to_f32x2(k128_f16[mb, n8, 1])
                                        if bi == Int32(0):
                                            total[mb, n8, 0], total[mb, n8, 1] = f0, f1
                                            total[mb, n8, 2], total[mb, n8, 3] = f2, f3
                                        else:
                                            total[mb, n8, 0] = add_rn_f32(total[mb, n8, 0], f0)
                                            total[mb, n8, 1] = add_rn_f32(total[mb, n8, 1], f1)
                                            total[mb, n8, 2] = add_rn_f32(total[mb, n8, 2], f2)
                                            total[mb, n8, 3] = add_rn_f32(total[mb, n8, 3], f3)
                        else:
                            if cutlass.const_expr(self.k128_per_split == 1):
                                if cutlass.const_expr(self.use_f16_k128):
                                    self._compute_one_k128_active(
                                        k128_f16, total, u0_buf, u1_buf, sx_rd, w_kb, w_next, has_next,
                                        M_PAD, eff_active, prefetch_k16, False, policy,
                                        prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                                    )
                                else:
                                    c_tmp = cute.make_rmem_tensor((eff_active, 2, 4), Float32)
                                    c_tmp.fill(Float32(0.0))
                                    self._compute_one_k128_active(
                                        k128_f16, c_tmp, u0_buf, u1_buf, sx_rd, w_kb, w_next, has_next,
                                        M_PAD, eff_active, prefetch_k16, False, policy,
                                        prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                                    )
                                if cutlass.const_expr(not need_grp_f32):
                                    for mb in cutlass.range_constexpr(eff_active):
                                        for n8 in cutlass.range_constexpr(2):
                                            if cutlass.const_expr(self.use_f16_k128):
                                                f0, f1 = f16x2_to_f32x2(k128_f16[mb, n8, 0])
                                                f2, f3 = f16x2_to_f32x2(k128_f16[mb, n8, 1])
                                            else:
                                                f0, f1 = c_tmp[mb, n8, 0], c_tmp[mb, n8, 1]
                                                f2, f3 = c_tmp[mb, n8, 2], c_tmp[mb, n8, 3]
                                            if bi == Int32(0):
                                                total[mb, n8, 0], total[mb, n8, 1] = f0, f1
                                                total[mb, n8, 2], total[mb, n8, 3] = f2, f3
                                            else:
                                                total[mb, n8, 0] = add_rn_f32(total[mb, n8, 0], f0)
                                                total[mb, n8, 1] = add_rn_f32(total[mb, n8, 1], f1)
                                                total[mb, n8, 2] = add_rn_f32(total[mb, n8, 2], f2)
                                                total[mb, n8, 3] = add_rn_f32(total[mb, n8, 3], f3)
                                else:
                                    p_idx = bi % Int32(P_tot)
                                    g_idx = bi // Int32(P_tot)
                                    for mb in cutlass.range_constexpr(eff_active):
                                        for n8 in cutlass.range_constexpr(2):
                                            if cutlass.const_expr(self.use_f16_k128):
                                                f0, f1 = f16x2_to_f32x2(k128_f16[mb, n8, 0])
                                                f2, f3 = f16x2_to_f32x2(k128_f16[mb, n8, 1])
                                            else:
                                                f0, f1 = c_tmp[mb, n8, 0], c_tmp[mb, n8, 1]
                                                f2, f3 = c_tmp[mb, n8, 2], c_tmp[mb, n8, 3]
                                            if p_idx == Int32(0):
                                                grp_acc[mb, n8, 0], grp_acc[mb, n8, 1] = f0, f1
                                                grp_acc[mb, n8, 2], grp_acc[mb, n8, 3] = f2, f3
                                            else:
                                                grp_acc[mb, n8, 0] = add_rn_f32(grp_acc[mb, n8, 0], f0)
                                                grp_acc[mb, n8, 1] = add_rn_f32(grp_acc[mb, n8, 1], f1)
                                                grp_acc[mb, n8, 2] = add_rn_f32(grp_acc[mb, n8, 2], f2)
                                                grp_acc[mb, n8, 3] = add_rn_f32(grp_acc[mb, n8, 3], f3)
                                    if p_idx == Int32(P_tot - 1):
                                        for mb in cutlass.range_constexpr(eff_active):
                                            for n8 in cutlass.range_constexpr(2):
                                                if g_idx == Int32(0):
                                                    total[mb, n8, 0], total[mb, n8, 1] = grp_acc[mb, n8, 0], grp_acc[mb, n8, 1]
                                                    total[mb, n8, 2], total[mb, n8, 3] = grp_acc[mb, n8, 2], grp_acc[mb, n8, 3]
                                                else:
                                                    total[mb, n8, 0] = add_rn_f32(total[mb, n8, 0], grp_acc[mb, n8, 0])
                                                    total[mb, n8, 1] = add_rn_f32(total[mb, n8, 1], grp_acc[mb, n8, 1])
                                                    total[mb, n8, 2] = add_rn_f32(total[mb, n8, 2], grp_acc[mb, n8, 2])
                                                    total[mb, n8, 3] = add_rn_f32(total[mb, n8, 3], grp_acc[mb, n8, 3])
                            else:
                                b_in_c = bi % Int32(self.k128_per_split)
                                c_idx = bi // Int32(self.k128_per_split)
                                self._compute_one_k128_active(
                                    k128_f16, chunk_acc, u0_buf, u1_buf, sx_rd, w_kb, w_next, has_next,
                                    M_PAD, eff_active, prefetch_k16, False, policy,
                                    prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                                )
                                if cutlass.const_expr(self.use_f16_k128):
                                    for mb in cutlass.range_constexpr(eff_active):
                                        for n8 in cutlass.range_constexpr(2):
                                            f0, f1 = f16x2_to_f32x2(k128_f16[mb, n8, 0])
                                            f2, f3 = f16x2_to_f32x2(k128_f16[mb, n8, 1])
                                            if b_in_c == Int32(0):
                                                chunk_acc[mb, n8, 0], chunk_acc[mb, n8, 1] = f0, f1
                                                chunk_acc[mb, n8, 2], chunk_acc[mb, n8, 3] = f2, f3
                                            else:
                                                chunk_acc[mb, n8, 0] = add_rn_f32(chunk_acc[mb, n8, 0], f0)
                                                chunk_acc[mb, n8, 1] = add_rn_f32(chunk_acc[mb, n8, 1], f1)
                                                chunk_acc[mb, n8, 2] = add_rn_f32(chunk_acc[mb, n8, 2], f2)
                                                chunk_acc[mb, n8, 3] = add_rn_f32(chunk_acc[mb, n8, 3], f3)
                                if b_in_c == Int32(self.k128_per_split - 1):
                                    if cutlass.const_expr(not need_grp_f32):
                                        for mb in cutlass.range_constexpr(eff_active):
                                            for n8 in cutlass.range_constexpr(2):
                                                if c_idx == Int32(0):
                                                    total[mb, n8, 0], total[mb, n8, 1] = chunk_acc[mb, n8, 0], chunk_acc[mb, n8, 1]
                                                    total[mb, n8, 2], total[mb, n8, 3] = chunk_acc[mb, n8, 2], chunk_acc[mb, n8, 3]
                                                else:
                                                    total[mb, n8, 0] = add_rn_f32(total[mb, n8, 0], chunk_acc[mb, n8, 0])
                                                    total[mb, n8, 1] = add_rn_f32(total[mb, n8, 1], chunk_acc[mb, n8, 1])
                                                    total[mb, n8, 2] = add_rn_f32(total[mb, n8, 2], chunk_acc[mb, n8, 2])
                                                    total[mb, n8, 3] = add_rn_f32(total[mb, n8, 3], chunk_acc[mb, n8, 3])
                                    else:
                                        p_idx = c_idx % Int32(P_tot)
                                        g_idx = c_idx // Int32(P_tot)
                                        for mb in cutlass.range_constexpr(eff_active):
                                            for n8 in cutlass.range_constexpr(2):
                                                if p_idx == Int32(0):
                                                    grp_acc[mb, n8, 0], grp_acc[mb, n8, 1] = chunk_acc[mb, n8, 0], chunk_acc[mb, n8, 1]
                                                    grp_acc[mb, n8, 2], grp_acc[mb, n8, 3] = chunk_acc[mb, n8, 2], chunk_acc[mb, n8, 3]
                                                else:
                                                    grp_acc[mb, n8, 0] = add_rn_f32(grp_acc[mb, n8, 0], chunk_acc[mb, n8, 0])
                                                    grp_acc[mb, n8, 1] = add_rn_f32(grp_acc[mb, n8, 1], chunk_acc[mb, n8, 1])
                                                    grp_acc[mb, n8, 2] = add_rn_f32(grp_acc[mb, n8, 2], chunk_acc[mb, n8, 2])
                                                    grp_acc[mb, n8, 3] = add_rn_f32(grp_acc[mb, n8, 3], chunk_acc[mb, n8, 3])
                                        if p_idx == Int32(P_tot - 1):
                                            for mb in cutlass.range_constexpr(eff_active):
                                                for n8 in cutlass.range_constexpr(2):
                                                    if g_idx == Int32(0):
                                                        total[mb, n8, 0], total[mb, n8, 1] = grp_acc[mb, n8, 0], grp_acc[mb, n8, 1]
                                                        total[mb, n8, 2], total[mb, n8, 3] = grp_acc[mb, n8, 2], grp_acc[mb, n8, 3]
                                                    else:
                                                        total[mb, n8, 0] = add_rn_f32(total[mb, n8, 0], grp_acc[mb, n8, 0])
                                                        total[mb, n8, 1] = add_rn_f32(total[mb, n8, 1], grp_acc[mb, n8, 1])
                                                        total[mb, n8, 2] = add_rn_f32(total[mb, n8, 2], grp_acc[mb, n8, 2])
                                                        total[mb, n8, 3] = add_rn_f32(total[mb, n8, 3], grp_acc[mb, n8, 3])

                        if has_next:
                            if cutlass.const_expr(pre_rotated):
                                _cp_async_wait_group_0()
                            else:
                                next_st = ((bi + Int32(1)) & Int32(1)) * Int32(stage_bytes)
                                self._stage_smem_a_inline(
                                    x_ptr, suh_ptr, sx_h128_base + next_st,
                                    kb0 + bi + Int32(1), r_base, warp, lane, rows,
                                    nw, row_iters, guaranteed_rows,
                                )
                            w_kb = w_next
                            cute.arch.sync_threads()

            # Epilogue: Direct H128 Egress vs Partial Store (+ optional fused reduce)
            if cutlass.const_expr(not uses_partial):
                col_out = nb * Int32(128) + lane * Int32(4)
                sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                if cutlass.const_expr(not self.raw_f32):
                    sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                    inv_s = Float32(_INV_SQRT_128)
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)
                    sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                if cutlass.const_expr(eff_active >= 2 and (eff_active % 2 == 0)):
                    # Emit 32 rows per barrier pair (halves epilogue BAR.SYNC count!)
                    for mb2 in cutlass.range_constexpr(eff_active // 2):
                        mb_a = mb2 * 2
                        mb_b = mb_a + 1
                        r_pair = r_base + Int32(mb_a * 16)
                        if r_pair < rows:
                            cute.arch.sync_threads()
                            st_shared_v2_f32_offset(smem_out_w, 0, total[mb_a, 0, 0], total[mb_a, 0, 1])
                            st_shared_v2_f32_offset(smem_out_w, 32, total[mb_a, 1, 0], total[mb_a, 1, 1])
                            st_shared_v2_f32_offset(smem_out_w + Int32(8 * 132 * 4), 0, total[mb_a, 0, 2], total[mb_a, 0, 3])
                            st_shared_v2_f32_offset(smem_out_w + Int32(8 * 132 * 4), 32, total[mb_a, 1, 2], total[mb_a, 1, 3])
                            st_shared_v2_f32_offset(smem_out_w + Int32(16 * 132 * 4), 0, total[mb_b, 0, 0], total[mb_b, 0, 1])
                            st_shared_v2_f32_offset(smem_out_w + Int32(16 * 132 * 4), 32, total[mb_b, 1, 0], total[mb_b, 1, 1])
                            st_shared_v2_f32_offset(smem_out_w + Int32(24 * 132 * 4), 0, total[mb_b, 0, 2], total[mb_b, 0, 3])
                            st_shared_v2_f32_offset(smem_out_w + Int32(24 * 132 * 4), 32, total[mb_b, 1, 2], total[mb_b, 1, 3])
                            cute.arch.sync_threads()
                            for sub in cutlass.range(4, unroll=1):
                                r_sub = r_pair + sub * Int32(8) + warp
                                if r_sub < rows:
                                    v0, v1, v2, v3 = _ld_shared_v4_f32(
                                        sx + ((sub * Int32(8) + warp) * Int32(132) + lane * Int32(4)) * Int32(4)
                                    )
                                    self._emit_h128_row(v0, v1, v2, v3, sv0, sv1, sv2, sv3, output_ptr, r_sub, col_out, lane)
                else:
                    for mb in cutlass.range_constexpr(eff_active):
                        r_blk = r_base + Int32(mb * 16)
                        if r_blk < rows:
                            cute.arch.sync_threads()
                            st_shared_v2_f32_offset(smem_out_w, 0, total[mb, 0, 0], total[mb, 0, 1])
                            st_shared_v2_f32_offset(smem_out_w, 32, total[mb, 1, 0], total[mb, 1, 1])
                            st_shared_v2_f32_offset(smem_out_w + Int32(8 * 132 * 4), 0, total[mb, 0, 2], total[mb, 0, 3])
                            st_shared_v2_f32_offset(smem_out_w + Int32(8 * 132 * 4), 32, total[mb, 1, 2], total[mb, 1, 3])
                            cute.arch.sync_threads()
                            for sub in cutlass.range(2, unroll=1):
                                r_sub = r_blk + sub * Int32(8) + warp
                                if r_sub < rows:
                                    v0, v1, v2, v3 = _ld_shared_v4_f32(
                                        sx + ((sub * Int32(8) + warp) * Int32(132) + lane * Int32(4)) * Int32(4)
                                    )
                                    self._emit_h128_row(v0, v1, v2, v3, sv0, sv1, sv2, sv3, output_ptr, r_sub, col_out, lane)
            else:
                elem_b = 2 if partial_f16 else 4
                row_b = Int64(128 * elem_b)
                sp_stride = row_cap_p.to(Int64) * row_b
                nb_stride = Int64(s_live) * sp_stride
                nb_sp_row_base = (
                    partial_ptr
                    + nb.to(Int64) * nb_stride
                    + sp.to(Int64) * sp_stride
                    + r_base.to(Int64) * row_b
                )
                use_smem_pstore = (nw == 8) and (
                    partial_f16 or not (fused_reduce and max_grp_rows == 0 and eff_active >= 3)
                )
                if cutlass.const_expr(use_smem_pstore):
                    # Coalesced 32-lane partial stores via sx (eliminates 8x L2 half-sector write amplification!)
                    nb_sp_lane_base = nb_sp_row_base + (lane * Int32(4)).to(Int64) * Int64(elem_b)
                    sx_rd_base = sx + (warp * Int32(132) + lane * Int32(4)) * Int32(elem_b)
                    can_batch32 = (eff_active >= 2) and (eff_active % 2 == 0) and (partial_f16 or stages == 2)
                    if cutlass.const_expr(can_batch32):
                        smem_p_f16 = sx + (lane_r * Int32(132) + warp * Int32(16) + lane_c) * Int32(2)
                        for mb2 in cutlass.range_constexpr(eff_active // 2):
                            mb_a = mb2 * 2
                            mb_b = mb_a + 1
                            r_pair = r_base + Int32(mb_a * 16)
                            if r_pair < rows:
                                cute.arch.sync_threads()
                                if cutlass.const_expr(partial_f16):
                                    _st_shared_u32_off(smem_p_f16, 0, k128_f16[mb_a, 0, 0])
                                    _st_shared_u32_off(smem_p_f16, 16, k128_f16[mb_a, 1, 0])
                                    _st_shared_u32_off(smem_p_f16 + Int32(8 * 132 * 2), 0, k128_f16[mb_a, 0, 1])
                                    _st_shared_u32_off(smem_p_f16 + Int32(8 * 132 * 2), 16, k128_f16[mb_a, 1, 1])
                                    _st_shared_u32_off(smem_p_f16 + Int32(16 * 132 * 2), 0, k128_f16[mb_b, 0, 0])
                                    _st_shared_u32_off(smem_p_f16 + Int32(16 * 132 * 2), 16, k128_f16[mb_b, 1, 0])
                                    _st_shared_u32_off(smem_p_f16 + Int32(24 * 132 * 2), 0, k128_f16[mb_b, 0, 1])
                                    _st_shared_u32_off(smem_p_f16 + Int32(24 * 132 * 2), 16, k128_f16[mb_b, 1, 1])
                                else:
                                    st_shared_v2_f32_offset(smem_out_w, 0, total[mb_a, 0, 0], total[mb_a, 0, 1])
                                    st_shared_v2_f32_offset(smem_out_w, 32, total[mb_a, 1, 0], total[mb_a, 1, 1])
                                    st_shared_v2_f32_offset(smem_out_w + Int32(8 * 132 * 4), 0, total[mb_a, 0, 2], total[mb_a, 0, 3])
                                    st_shared_v2_f32_offset(smem_out_w + Int32(8 * 132 * 4), 32, total[mb_a, 1, 2], total[mb_a, 1, 3])
                                    st_shared_v2_f32_offset(smem_out_w + Int32(16 * 132 * 4), 0, total[mb_b, 0, 0], total[mb_b, 0, 1])
                                    st_shared_v2_f32_offset(smem_out_w + Int32(16 * 132 * 4), 32, total[mb_b, 1, 0], total[mb_b, 1, 1])
                                    st_shared_v2_f32_offset(smem_out_w + Int32(24 * 132 * 4), 0, total[mb_b, 0, 2], total[mb_b, 0, 3])
                                    st_shared_v2_f32_offset(smem_out_w + Int32(24 * 132 * 4), 32, total[mb_b, 1, 2], total[mb_b, 1, 3])
                                cute.arch.sync_threads()
                                for sub in cutlass.range(4, unroll=1):
                                    rl = Int32(mb_a * 16) + sub * Int32(8) + warp
                                    if r_base + rl < rows:
                                        p_row = nb_sp_lane_base + rl.to(Int64) * row_b
                                        if cutlass.const_expr(partial_f16):
                                            v01, v23 = _ld_shared_v2_u32(
                                                sx_rd_base + sub * Int32(8 * 132 * 2)
                                            )
                                            _st_global_cg_v2_u32(p_row, v01, v23)
                                        else:
                                            v0, v1, v2, v3 = _ld_shared_v4_f32(
                                                sx_rd_base + sub * Int32(8 * 132 * 4)
                                            )
                                            _st_global_cg_v4_f32(p_row, v0, v1, v2, v3)
                    else:
                        smem_p_f16 = sx + (lane_r * Int32(132) + warp * Int32(16) + lane_c) * Int32(2)
                        for mb in cutlass.range_constexpr(eff_active):
                            r_blk = r_base + Int32(mb * 16)
                            if r_blk < rows:
                                cute.arch.sync_threads()
                                if cutlass.const_expr(partial_f16):
                                    _st_shared_u32_off(smem_p_f16, 0, k128_f16[mb, 0, 0])
                                    _st_shared_u32_off(smem_p_f16, 16, k128_f16[mb, 1, 0])
                                    _st_shared_u32_off(smem_p_f16 + Int32(8 * 132 * 2), 0, k128_f16[mb, 0, 1])
                                    _st_shared_u32_off(smem_p_f16 + Int32(8 * 132 * 2), 16, k128_f16[mb, 1, 1])
                                else:
                                    st_shared_v2_f32_offset(smem_out_w, 0, total[mb, 0, 0], total[mb, 0, 1])
                                    st_shared_v2_f32_offset(smem_out_w, 32, total[mb, 1, 0], total[mb, 1, 1])
                                    st_shared_v2_f32_offset(smem_out_w + Int32(8 * 132 * 4), 0, total[mb, 0, 2], total[mb, 0, 3])
                                    st_shared_v2_f32_offset(smem_out_w + Int32(8 * 132 * 4), 32, total[mb, 1, 2], total[mb, 1, 3])
                                cute.arch.sync_threads()
                                for sub in cutlass.range(2, unroll=1):
                                    rl = Int32(mb * 16) + sub * Int32(8) + warp
                                    if r_base + rl < rows:
                                        p_row = nb_sp_lane_base + rl.to(Int64) * row_b
                                        if cutlass.const_expr(partial_f16):
                                            v01, v23 = _ld_shared_v2_u32(
                                                sx_rd_base + sub * Int32(8 * 132 * 2)
                                            )
                                            _st_global_cg_v2_u32(p_row, v01, v23)
                                        else:
                                            v0, v1, v2, v3 = _ld_shared_v4_f32(
                                                sx_rd_base + sub * Int32(8 * 132 * 4)
                                            )
                                            _st_global_cg_v4_f32(p_row, v0, v1, v2, v3)
                else:
                    col128 = warp_n16 * Int32(16) + lane_c
                    nb_sp_base = nb_sp_row_base + col128.to(Int64) * Int64(elem_b)
                    for mb in cutlass.range_constexpr(eff_active):
                        rl0 = Int32(mb * 16) + lane_r
                        rl1 = rl0 + Int32(8)
                        if r_base + rl0 < rows:
                            p0 = nb_sp_base + rl0.to(Int64) * row_b
                            if cutlass.const_expr(partial_f16):
                                _st_global_cg_u32(p0, k128_f16[mb, 0, 0])
                                _st_global_cg_u32(p0 + Int64(16), k128_f16[mb, 1, 0])
                            else:
                                _st_global_cg_v2_f32(p0, total[mb, 0, 0], total[mb, 0, 1])
                                _st_global_cg_v2_f32(p0 + Int64(32), total[mb, 1, 0], total[mb, 1, 1])
                        if r_base + rl1 < rows:
                            p1 = nb_sp_base + rl1.to(Int64) * row_b
                            if cutlass.const_expr(partial_f16):
                                _st_global_cg_u32(p1, k128_f16[mb, 0, 1])
                                _st_global_cg_u32(p1 + Int64(16), k128_f16[mb, 1, 1])
                            else:
                                _st_global_cg_v2_f32(p1, total[mb, 0, 2], total[mb, 0, 3])
                                _st_global_cg_v2_f32(p1 + Int64(32), total[mb, 1, 2], total[mb, 1, 3])
                if cutlass.const_expr(fused_reduce):
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        cnt_addr = counters_ptr + (m_grp.to(Int64) * Int64(self.n128) + nb.to(Int64)) * Int64(_COUNTER_STRIDE_INTS * 4)
                        old = _fence_and_atomic_add_u32(cnt_addr, Uint32(1))
                        is_last_u = (old == Uint32(arrivals - 1)).to(Uint32)
                        if is_last_u != Uint32(0):
                            _st_global_relaxed_u32(cnt_addr, Uint32(0))
                        _st_shared_u32(flag_addr, is_last_u)
                    cute.arch.sync_threads()
                    if _ld_shared_u32_sync(flag_addr) != Uint32(0):
                        if cutlass.const_expr(m_split > 1 or dynamic_m_split):
                            rem_rows = rows - r_base
                            grp_rows = cutlass.select_(
                                rem_rows > Int32(0),
                                cutlass.select_(rem_rows < Int32(M), rem_rows, Int32(M)),
                                Int32(0),
                            )
                        else:
                            grp_rows = rows
                        self._last_cta_reduce_and_egress(
                            partial_ptr, svh_ptr, output_ptr, sx, nb, m_grp, r_base,
                            grp_rows, row_cap_p, warp, lane, nw, m_split, s_live, max_grp_rows, partial_f16,
                        )

            if task + step < eff_total_tiles:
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
        total_tasks = (Int64(self.k128) * row_groups.to(Int64)).to(Int32)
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
                    self._pack_xrot_pair(h0, h1),
                    self._pack_xrot_pair(h2, h3),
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
        sbuf: Int32, rows: Int32, row_cap_p: Int32, task: Int32, step: Int32, warp: Int32, lane: Int32,
        m_split: cutlass.Constexpr, m_tile: cutlass.Constexpr,
        s_live: cutlass.Constexpr, partial_f16: cutlass.Constexpr,
        r_cta: cutlass.Constexpr,
    ):
        G_red = self.reduce_groups if s_live == self.splits else 1
        row_groups = (
            rows if cutlass.const_expr(r_cta == 1)
            else (rows + Int32(r_cta - 1)) // Int32(r_cta)
        )
        total_tasks = (Int64(self.n128) * row_groups.to(Int64)).to(Int32)
        elem_b = 2 if partial_f16 else 4
        row_b = Int64(128 * elem_b)
        sp_stride = row_cap_p.to(Int64) * row_b
        nb_stride = Int64(s_live) * sp_stride
        inv_s = Float32(_INV_SQRT_128)

        while task < total_tasks:
            nb = task % Int32(self.n128)
            rg = task // Int32(self.n128)
            col_out = nb * Int32(128) + lane * Int32(4)
            if cutlass.const_expr(r_cta == 1):
                r = rg
                row_base = (
                    partial_ptr
                    + nb.to(Int64) * nb_stride
                    + r.to(Int64) * row_b
                    + (lane * Int32(4)).to(Int64) * Int64(elem_b)
                )
                sv01, sv23 = Uint32(0), Uint32(0)
                if cutlass.const_expr(not self.raw_f32):
                    if warp == Int32(0):
                        sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                if cutlass.const_expr(G_red > 1):
                    g0, g1, g2, g3 = self._load_and_sum_group(row_base, sp_stride, warp, partial_f16)
                else:
                    g0, g1, g2, g3 = self._load_and_sum_splits(row_base, sp_stride, s_live, partial_f16)
                if warp > Int32(0):
                    _st_shared_v4_f32(sbuf + (warp * Int32(132) + lane * Int32(4)) * Int32(4), g0, g1, g2, g3)
                cute.arch.sync_threads()
                if warp == Int32(0):
                    sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                    if cutlass.const_expr(not self.raw_f32):
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                    t0, t1, t2, t3 = g0, g1, g2, g3
                    for gi in cutlass.range_constexpr(1, G_red):
                        q0, q1, q2, q3 = _ld_shared_v4_f32(sbuf + (Int32(gi * 132) + lane * Int32(4)) * Int32(4))
                        t0, t1 = add_rn_f32(t0, q0), add_rn_f32(t1, q1)
                        t2, t3 = add_rn_f32(t2, q2), add_rn_f32(t3, q3)
                    self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r, col_out, lane)
            else:
                # Multi-row cooperative reduction: r_cta rows per CTA -> 1 BAR.SYNC, r_cta-way parallel H128!
                r0 = rg * Int32(r_cta)
                sv01, sv23 = Uint32(0), Uint32(0)
                if cutlass.const_expr(not self.raw_f32):
                    if warp < Int32(r_cta):
                        sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                nb_base = partial_ptr + nb.to(Int64) * nb_stride + (lane * Int32(4)).to(Int64) * Int64(elem_b)
                for ri in cutlass.range_constexpr(r_cta):
                    r = r0 + Int32(ri)
                    if r < rows:
                        row_base = nb_base + r.to(Int64) * row_b
                        g0, g1, g2, g3 = self._load_and_sum_group(row_base, sp_stride, warp, partial_f16)
                        _st_shared_v4_f32(
                            sbuf + ((Int32(ri * G_red) + warp) * Int32(132) + lane * Int32(4)) * Int32(4),
                            g0, g1, g2, g3,
                        )
                cute.arch.sync_threads()
                if warp < Int32(r_cta):
                    r_out = r0 + warp
                    if r_out < rows:
                        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                        if cutlass.const_expr(not self.raw_f32):
                            sv0, sv1 = f16x2_to_f32x2(sv01)
                            sv2, sv3 = f16x2_to_f32x2(sv23)
                            sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                        s_base = sbuf + (warp * Int32(G_red * 132) + lane * Int32(4)) * Int32(4)
                        t0, t1, t2, t3 = _ld_shared_v4_f32(s_base)
                        for gi in cutlass.range_constexpr(1, G_red):
                            q0, q1, q2, q3 = _ld_shared_v4_f32(s_base + Int32(gi * 132 * 4))
                            t0, t1 = add_rn_f32(t0, q0), add_rn_f32(t1, q1)
                            t2, t3 = add_rn_f32(t2, q2), add_rn_f32(t3, q3)
                        self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r_out, col_out, lane)
            if task + step < total_tasks:
                cute.arch.sync_threads()
            task += step

    @cute.jit
    def _run_reduce_egress_1w_body(
        self,
        partial_ptr: Int64, svh_ptr: Int64, output_ptr: Int64,
        rows: Int32, row_cap_p: Int32, task: Int32, step: Int32, warp: Int32, lane: Int32,
        warps_per_cta: cutlass.Constexpr,
        m_split: cutlass.Constexpr, m_tile: cutlass.Constexpr,
        s_live: cutlass.Constexpr, partial_f16: cutlass.Constexpr,
    ):
        """Zero-barrier 1-warp-per-row reduction + H128 egress (100% warp utilization)."""
        total_tasks = (Int64(self.n128) * rows.to(Int64)).to(Int32)
        elem_b = 2 if partial_f16 else 4
        row_b = Int64(128 * elem_b)
        sp_stride = row_cap_p.to(Int64) * row_b
        nb_stride = Int64(s_live) * sp_stride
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
                    + nb.to(Int64) * nb_stride
                    + r.to(Int64) * row_b
                    + (lane * Int32(4)).to(Int64) * Int64(elem_b)
                )
                col_out = nb * Int32(128) + lane * Int32(4)
                sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                if cutlass.const_expr(not self.raw_f32):
                    sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col_out.to(Int64) * Int64(2))
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)
                    sv0, sv1, sv2, sv3 = _mul(sv0, inv_s), _mul(sv1, inv_s), _mul(sv2, inv_s), _mul(sv3, inv_s)
                t0, t1, t2, t3 = self._reduce_row_canonical_1w(row_base, sp_stride, s_live, partial_f16)
                self._emit_h128_row(t0, t1, t2, t3, sv0, sv1, sv2, sv3, output_ptr, r, col_out, lane)
            t_base += t_step

    @cute.kernel
    def kernel_reduce_egress_gw(
        self, partial: cute.Tensor, svh: cute.Tensor, output: cute.Tensor,
        rows: Int32, row_cap_p: Int32,
        m_split: cutlass.Constexpr, m_tile: cutlass.Constexpr,
        s_live: cutlass.Constexpr, partial_f16: cutlass.Constexpr,
        r_cta: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._reduce_storage(r_cta))
        sbuf = shared_ptr_to_u32(storage.buf.data_ptr())
        if rows > Int32(0):
            self._run_reduce_egress_gw_body(
                partial.iterator.toint(), svh.iterator.toint(), output.iterator.toint(),
                sbuf, rows, row_cap_p, task, step, warp, lane,
                m_split, m_tile, s_live, partial_f16, r_cta,
            )

    @cute.kernel
    def kernel_reduce_egress_1w(
        self, partial: cute.Tensor, svh: cute.Tensor, output: cute.Tensor,
        rows: Int32, row_cap_p: Int32,
        m_split: cutlass.Constexpr, m_tile: cutlass.Constexpr,
        s_live: cutlass.Constexpr, partial_f16: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        if rows > Int32(0):
            self._run_reduce_egress_1w_body(
                partial.iterator.toint(), svh.iterator.toint(), output.iterator.toint(),
                rows, row_cap_p, task, step, warp, lane, 2,
                m_split, m_tile, s_live, partial_f16,
            )

    @cute.kernel
    def kernel_reduce_egress_live_gw(
        self,
        partial: cute.Tensor, svh: cute.Tensor, output: cute.Tensor,
        live_rows_ptr: cute.Pointer, rows: Int32,
        s_live: cutlass.Constexpr, partial_f16: cutlass.Constexpr,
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
            sbuf, live, live, task, step, warp, lane,
            1, 64, s_live, partial_f16, 1,
        )

    @cute.kernel
    def kernel_reduce_egress_live_1w(
        self,
        partial: cute.Tensor, svh: cute.Tensor, output: cute.Tensor,
        live_rows_ptr: cute.Pointer, rows: Int32,
        s_live: cutlass.Constexpr, partial_f16: cutlass.Constexpr,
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
            live, live, task, step, warp, lane, 2,
            1, 64, s_live, partial_f16,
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
        row_cap_p: Int32,
        nw: cutlass.Constexpr,
        eff_active: cutlass.Constexpr,
        pre_rotated: cutlass.Constexpr,
        fused_reduce: cutlass.Constexpr,
        m_split: cutlass.Constexpr,
        s_live: cutlass.Constexpr,
        max_grp_rows: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)

        M = 8 if eff_active == 0 else 16 * eff_active
        k128_cta = 0 if self.use_k64 else (self.k128 // s_live)
        stages = 1 if (not self.use_k64 and k128_cta == 1) else 2
        pf_k16 = self._prefetch_k16_for(eff_active, s_live)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(M, stages, nw, s_live))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        s_epi = shared_ptr_to_u32(storage.epi.data_ptr())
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
        policy = weight_stream_policy(Int32(1 if m_split == 1 else 0))
        total_tiles = Int32(self.n128 * (8 // nw) * s_live * m_split)

        if rows > Int32(0):
            if cutlass.const_expr(eff_active == 0):
                self._run_m8_loop(
                    task, step, total_tiles, tid, warp, lane, sx, s_epi, flag_addr, nw, stages, pf_k16,
                    pre_rotated, fused_reduce, max_grp_rows, row_cap_p,
                    x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                    w_base, rows, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                )
            else:
                guaranteed = (
                    0
                    if m_split > 1
                    else (
                        8
                        if eff_active == 1
                        else (64 if eff_active == 6 else (96 if eff_active == 8 else 16 * (eff_active - 1)))
                    )
                )
                self._run_active_loop(
                    task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw,
                    eff_active, stages, pf_k16, guaranteed, pre_rotated, fused_reduce,
                    m_split, s_live, max_grp_rows, row_cap_p,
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

        stages_hi = 1 if (not self.use_k64 and self.k128_per_split == 1) else 2
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(64, stages_hi, nw, self.splits, need_m8_epi=True))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        s_epi = shared_ptr_to_u32(storage.epi.data_ptr())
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
        pf_hi = (
            2
            if (self.use_f16_k128 and not self.use_k64 and self.k128_per_split > 1 and not self.out_bf16)
            else self._prefetch_k16_for(4, self.splits)
        )
        pf_hi_dyn = (
            2
            if (self.max_rows > 64 and self.use_f16_k128 and not self.use_k64 and self.k128_per_split > 1)
            else pf_hi
        )

        if live <= Int32(8):
            self._run_m8_loop(
                task, step, total_tiles, tid, warp, lane, sx, s_epi, flag_addr, nw, stages_hi, 4,
                pre_rotated, fused_reduce, 0, live,
                x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                w_base, live, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
            )
        elif live <= Int32(16):
            self._run_active_loop(
                task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw, 1, stages_hi, 4, 0,
                pre_rotated, fused_reduce, 1, self.splits, 0, live,
                x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                w_base, live, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
            )
        elif live <= Int32(32):
            pf_mid = 2 if self.bits == 8 else 4
            self._run_active_loop(
                task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw, 2, stages_hi, pf_mid, 0,
                pre_rotated, fused_reduce, 1, self.splits, 0, live,
                x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                w_base, live, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
            )
        elif live <= Int32(48):
            self._run_active_loop(
                task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw, 3, stages_hi, pf_hi, 0,
                pre_rotated, fused_reduce, 1, self.splits, 0, live,
                x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                w_base, live, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
            )
        else:
            self._run_active_loop(
                task, step, total_tiles, tid, warp, lane, sx, flag_addr, nw, 4, stages_hi, pf_hi_dyn, 0,
                pre_rotated, fused_reduce, 1, self.splits, 0, live,
                x_ptr, suh_ptr, xrot_ptr, payload_ptr, svh_ptr, partial_ptr, counters_ptr, output_ptr,
                w_base, live, policy, prev_lane, shift, lane_pred, idx_a, idx_b, sel_flag,
                dynamic_m_split=self.max_rows > 64,
            )

    @cute.jit
    def _launch_reduce(
        self,
        partial: cute.Tensor, svh: cute.Tensor, output: cute.Tensor,
        rows: Int32, row_cap_p: Int32, cta_limit: Int32, stream: cuda.CUstream,
        use_1w: cutlass.Constexpr,
        m_split: cutlass.Constexpr, m_tile: cutlass.Constexpr,
        s_live: cutlass.Constexpr, partial_f16: cutlass.Constexpr,
        r_cta: cutlass.Constexpr = 1,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        G_red = self.reduce_groups if s_live == self.splits else 1
        if cutlass.const_expr(use_1w or G_red == 1):
            total_red = (Int64(self.n128) * rows.to(Int64)).to(Int32)
            red_grid = min((total_red + Int32(1)) >> Int32(1), cta_limit)
            if cutlass.const_expr(live_rows_ptr is not None):
                self.kernel_reduce_egress_live_1w(
                    partial, svh, output, live_rows_ptr, rows, s_live, partial_f16
                ).launch(grid=(red_grid, 1, 1), block=(64, 1, 1), stream=stream)
            else:
                self.kernel_reduce_egress_1w(
                    partial, svh, output, rows, row_cap_p, m_split, m_tile, s_live, partial_f16
                ).launch(grid=(red_grid, 1, 1), block=(64, 1, 1), stream=stream)
        else:
            red_threads = G_red * 32
            if cutlass.const_expr(live_rows_ptr is not None):
                total_red = (Int64(self.n128) * rows.to(Int64)).to(Int32)
                red_grid = min(total_red, cta_limit)
                self.kernel_reduce_egress_live_gw(
                    partial, svh, output, live_rows_ptr, rows, s_live, partial_f16
                ).launch(grid=(red_grid, 1, 1), block=(red_threads, 1, 1), stream=stream)
            else:
                row_groups = (
                    rows if cutlass.const_expr(r_cta == 1)
                    else (rows + Int32(r_cta - 1)) // Int32(r_cta)
                )
                total_red = (Int64(self.n128) * row_groups.to(Int64)).to(Int32)
                red_grid = min(total_red, cta_limit)
                self.kernel_reduce_egress_gw(
                    partial, svh, output, rows, row_cap_p, m_split, m_tile, s_live, partial_f16, r_cta
                ).launch(grid=(red_grid, 1, 1), block=(red_threads, 1, 1), stream=stream)

    @cute.jit
    def _launch_exact_mode(
        self,
        x: cute.Tensor, suh: cute.Tensor, x_rot: cute.Tensor, payload: cute.Tensor,
        svh: cute.Tensor, partial: cute.Tensor, counters: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        nw: cutlass.Constexpr,
        eff_active: cutlass.Constexpr,
        use_pre_rot: cutlass.Constexpr,
        use_par_red: cutlass.Constexpr,
        use_1w_red: cutlass.Constexpr,
        m_split: cutlass.Constexpr,
        s_live: cutlass.Constexpr,
        max_grp_rows: cutlass.Constexpr,
        r_cta: cutlass.Constexpr = 1,
    ):
        if cutlass.const_expr(use_pre_rot):
            ing_tasks = (Int64(self.k128) * ((rows + Int32(3)) >> Int32(2)).to(Int64)).to(Int32)
            ing_grid = min(ing_tasks, cta_limit)
            self.kernel_ingress(x, suh, x_rot, rows).launch(
                grid=(ing_grid, 1, 1), block=(128, 1, 1), stream=stream
            )
        m_tile = 8 if eff_active == 0 else 16 * eff_active
        row_cap_p = rows
        partial_f16 = self._partial_is_f16(s_live)
        k128_cta = 0 if self.use_k64 else (self.k128 // s_live)
        stages = 1 if (not self.use_k64 and k128_cta == 1) else 2
        grid_x = min(Int32(self.n128 * (8 // nw) * s_live * m_split), cta_limit)
        mb = self._min_blocks_for(nw, eff_active, stages)
        self.kernel_exact(
            x, suh, x_rot, payload, svh, partial, counters, output,
            rows, row_cap_p, nw, eff_active, use_pre_rot, not use_par_red,
            m_split, s_live, max_grp_rows,
        ).launch(
            grid=(grid_x, 1, 1), block=(nw * 32, 1, 1), min_blocks_per_mp=mb, stream=stream
        )
        if cutlass.const_expr(use_par_red):
            self._launch_reduce(
                partial, svh, output, rows, row_cap_p, cta_limit, stream,
                use_1w_red, m_split, m_tile, s_live, partial_f16, r_cta,
            )

    @cute.jit
    def _launch_exact_bucket(
        self,
        x: cute.Tensor, suh: cute.Tensor, x_rot: cute.Tensor, payload: cute.Tensor,
        svh: cute.Tensor, partial: cute.Tensor, counters: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        active: cutlass.Constexpr,
    ):
        if cutlass.const_expr(active == 0):
            def _cfg(m_sub: int):
                nw = self._nw_for_bucket(m_sub)
                sl = self.splits
                up = (sl > 1) or (nw == 4)
                pr = m_sub > self.pre_rot_thresh
                rd = up and (m_sub > self.par_red_thresh)
                r1 = (self.reduce_groups == 1) or (self.n128 * m_sub >= self.red_1w_thresh)
                return (nw, pr, rd, r1, m_sub)

            c1, c2, c4, c8 = _cfg(1), _cfg(2), _cfg(4), _cfg(8)
            # Always keep m=1 specialized when fused_reduce or inline H128 is active (per-warp barrier-free m=1!)
            spec_m1 = (not c1[1]) or (not c1[2]) or (c1[:4] != c2[:4])
            if cutlass.const_expr(not spec_m1 and c1[:4] == c2[:4] == c4[:4] == c8[:4]):
                self._launch_exact_mode(
                    x, suh, x_rot, payload, svh, partial, counters, output,
                    rows, cta_limit, stream, c8[0], 0, c8[1], c8[2], c8[3], 1, self.splits, 8,
                )
            else:
                if rows <= Int32(1):
                    self._launch_exact_mode(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, c1[0], 0, c1[1], c1[2], c1[3], 1, self.splits, 1,
                    )
                else:
                    # For rows in 2..8: specialize 2/4/8 whenever fused_reduce is active in those buckets!
                    same_248 = (c2[:4] == c4[:4] == c8[:4]) and c8[2]
                    same_48 = (c4[:4] == c8[:4]) and c8[2]
                    if cutlass.const_expr(same_248):
                        self._launch_exact_mode(
                            x, suh, x_rot, payload, svh, partial, counters, output,
                            rows, cta_limit, stream, c8[0], 0, c8[1], c8[2], c8[3], 1, self.splits, 8,
                        )
                    elif cutlass.const_expr(same_48):
                        if rows <= Int32(2):
                            self._launch_exact_mode(
                                x, suh, x_rot, payload, svh, partial, counters, output,
                                rows, cta_limit, stream, c2[0], 0, c2[1], c2[2], c2[3], 1, self.splits, 2,
                            )
                        else:
                            self._launch_exact_mode(
                                x, suh, x_rot, payload, svh, partial, counters, output,
                                rows, cta_limit, stream, c8[0], 0, c8[1], c8[2], c8[3], 1, self.splits, 8,
                            )
                    else:
                        if rows <= Int32(2):
                            self._launch_exact_mode(
                                x, suh, x_rot, payload, svh, partial, counters, output,
                                rows, cta_limit, stream, c2[0], 0, c2[1], c2[2], c2[3], 1, self.splits, 2,
                            )
                        elif rows <= Int32(4):
                            self._launch_exact_mode(
                                x, suh, x_rot, payload, svh, partial, counters, output,
                                rows, cta_limit, stream, c4[0], 0, c4[1], c4[2], c4[3], 1, self.splits, 4,
                            )
                        else:
                            self._launch_exact_mode(
                                x, suh, x_rot, payload, svh, partial, counters, output,
                                rows, cta_limit, stream, c8[0], 0, c8[1], c8[2], c8[3], 1, self.splits, 8,
                            )
        else:
            bucket_max = 16 * active
            nw = self._nw_for_bucket(bucket_max)
            if cutlass.const_expr(active == 1):
                ms = 1
                sl = self.s_live_16
            elif cutlass.const_expr(active == 2):
                ms = self.m_split_32
                sl = self.s_live_32
            elif cutlass.const_expr(active == 3):
                ms = 1
                sl = self.splits
            elif cutlass.const_expr(active == 4):
                ms = self.m_split_64
                sl = self.s_live_64
            else:
                single_pass_128 = (
                    (self.n128 >= 256)
                    or (not self.use_k64 and self.k128_per_split == 1 and self.n128 * self.splits >= 256)
                )
                ms = 1 if single_pass_128 else 2
                sl = self.splits
            eff_active = active // ms
            if cutlass.const_expr(eff_active >= 3 and sl < self.splits and (self.use_k64 or self.k128_per_split > 1)):
                sl = self.splits
            max_grp_rows = 16 * eff_active
            up = (sl > 1) or (nw == 4)
            use_pre_rot = bucket_max > self.pre_rot_thresh
            use_par_red = up and (bucket_max > self.par_red_thresh)
            G_red = self.reduce_groups if sl == self.splits else 1
            tasks_est = self.n128 * bucket_max
            pf16_b = self._partial_is_f16(sl)
            use_1w_red = (
                (G_red == 1)
                or (tasks_est >= self.red_1w_thresh)
                or (active >= 6 and G_red == 2 and not pf16_b and tasks_est >= 4096)
            )
            r_cta = (
                4 if (pf16_b and G_red >= 4 and tasks_est >= 512)
                else (2 if (pf16_b and G_red >= 2 and tasks_est >= 256) else 1)
            )
            self._launch_exact_mode(
                x, suh, x_rot, payload, svh, partial, counters, output,
                rows, cta_limit, stream, nw, eff_active, use_pre_rot, use_par_red, use_1w_red,
                ms, sl, max_grp_rows, r_cta,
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
                    ing_tasks = (Int64(self.k128) * ((rows + Int32(3)) >> Int32(2)).to(Int64)).to(Int32)
                    ing_grid = min(ing_tasks, cta_limit)
                    self.kernel_ingress_live(x, suh, x_rot, live_rows_ptr, rows).launch(
                        grid=(ing_grid, 1, 1), block=(128, 1, 1), stream=stream
                    )
                base_tiles = Int32(self.n128 * (8 // nw_live) * self.splits)
                if cutlass.const_expr(self.max_rows > 64):
                    live_tiles = cutlass.select_(rows > Int32(64), base_tiles * Int32(2), base_tiles)
                else:
                    live_tiles = base_tiles
                grid_x = min(live_tiles, cta_limit)
                self.kernel_live(
                    x, suh, x_rot, payload, svh, partial, counters, output,
                    live_rows_ptr, rows, nw_live, use_pre_rot_live, not use_par_red_live,
                ).launch(
                    grid=(grid_x, 1, 1), block=(nw_live * 32, 1, 1), min_blocks_per_mp=2, stream=stream
                )
                if cutlass.const_expr(use_par_red_live):
                    pf16_live = self._partial_is_f16(self.splits)
                    use_1w_live = (
                        (self.reduce_groups == 1)
                        or (self.max_rows > 64 and self.reduce_groups == 2 and not pf16_live and self.n128 >= 256)
                    )
                    self._launch_reduce(
                        partial, svh, output, rows, rows, cta_limit, stream,
                        use_1w_live, 1, 64, self.splits, pf16_live,
                        live_rows_ptr=live_rows_ptr,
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
                elif cutlass.const_expr(self.max_rows <= 64):
                    self._launch_exact_bucket(
                        x, suh, x_rot, payload, svh, partial, counters, output,
                        rows, cta_limit, stream, 4,
                    )
                else:
                    if rows <= Int32(64):
                        self._launch_exact_bucket(
                            x, suh, x_rot, payload, svh, partial, counters, output,
                            rows, cta_limit, stream, 4,
                        )
                    elif cutlass.const_expr(self.max_rows <= 96):
                        self._launch_exact_bucket(
                            x, suh, x_rot, payload, svh, partial, counters, output,
                            rows, cta_limit, stream, 6,
                        )
                    else:
                        if rows <= Int32(96):
                            self._launch_exact_bucket(
                                x, suh, x_rot, payload, svh, partial, counters, output,
                                rows, cta_limit, stream, 6,
                            )
                        else:
                            self._launch_exact_bucket(
                                x, suh, x_rot, payload, svh, partial, counters, output,
                                rows, cta_limit, stream, 8,
                            )
