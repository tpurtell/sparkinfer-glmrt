"""Dedicated SM120 + SM121 persistent routed-expert MUL1 K=2.5 (bits=25) & K=3 (bits=3) decode kernel.

Targets DeepSeek-V4.1-Flash (Mia EXL3) routed decode (`m = 1..64`, `top_k = 6`,
`H = 5120`, `I in {384, 768, 1152, 2304}`, `swiglu_limit = 10.0`, `silu`, `mul1`,
`tier_bits = (25, 3)`) across BOTH SM120 (RTX PRO 6000) and SM121 (GB10 Spark)
while leaving all existing `b12x` kernels and cubins 100% untouched.

Architectural highlights (v3):
1. Inline zero-launch SMEM route packer (`BLOCK_M = 8` or dual-path `BLOCK_M = 16`
   register B-reuse) inside a single persistent `ROT -> FC1 (+ fixed Split-K fused
   into last-CTA SwiGLU ACT) -> FC2` kernel + PDL-overlapped zero-SMEM `topk_sum`.
2. Fixed `fc1_split_k in {1, 2, 4}` fused directly into `_run_fused_act_block`:
   - Cuts `m = 1` / `m = 4` SM120 `FC1` critical path by 2x-4x (`40 -> 20 / 10`
     K-slabs per CTA) and multiplies low-M SM occupancy (`216 -> 432 / 864` CTAs
     across 188 SMs) with ZERO extra A-reads and ZERO extra synchronization!
   - Accumulates partial halves in fixed `ks = 0..split_k-1` FP32 order inside
     ACT -> 100% bit-for-bit invariant across `m = 1..64` (Gate 2).
3. Compile-time `single_tile` (`n_chunk == 1`) K-loop fast path + full-wave
   `batch_blocks = 0` scheduling: eliminates multi-tile loop/branch/register
   overhead, maximizes LPDDR5X/GDDR7 contiguous tile coalescing, and keeps
   5 CTAs/SM (`stages=3`, `REG <= 96`) or 4 CTAs/SM (`stages=4`, `bm16`) with
   strictly `STACK=0, LOCAL=0, SASS LDL/STL=0` on both SM120 and SM121.
4. Exact-divisor adaptive `rot_splits` (`10 / 5 / 2 / 1` for `H/128 = 40`):
   zero warp imbalance at every batch size.
5. Optimized 4-temp zero-`SGXT` inline PTX MUL1 K=2.5 (`bits=25`, 80 B/tile)
   and K=3 (`bits=3`, 96 B/tile) decoders with unified FC1/FC2 `_run_gemm_chunk`
   instantiations, double-buffered `ldmatrix` + zero-bank-conflict `ld.shared.u32`,
   and full `Int64` >4 GiB pool addressing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, Uint64, dsl_user_op
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    create_l2_evict_first_policy,
    create_l2_evict_unchanged_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v2_u32_l2hint,
    st_global_v4_u32,
    st_shared_f16_from_f32,
    st_shared_i32,
    st_shared_v4_f32,
    st_shared_v4_u32,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.moe._shared.kernels.trellis_ring import trellis256_lane_geom_bits
from b12x.moe._shared.trellis_codebooks import (
    MUL1_K2P5_BITS,
    MUL1_MULTIPLIER,
    trellis_tile_u32,
)

from .fitq_syav_topk_sum import compile_fitq_syav_topk_sum
from .fitq_ws_a8 import _st_global_v4_f32_l2hint
from .kernel import (
    _had_bfly_quad_fma,
    _lane_bit_sign_f32,
    _ld_global_nc_i32_pred,
    _ld_global_nc_v2_u32_pred,
    _pack_f32x2_to_bf16x2_exact,
    _vote_ballot_u32,
)
from .mixed_trellis import _descriptor_bits
from .mixed_trellis_k4 import (
    _atomic_add_acq_rel_gpu_i32,
    _atomic_add_relaxed_gpu_i32,
    _cp_async4_l2hint,
    _cp_async4_pred_l2hint,
    _ld_global_acquire_gpu_i32,
    _ld_global_cg_v2_u32,
    _ld_global_nc_v2_u32_l2hint,
    _nanosleep,
    _st_global_relaxed_gpu_i32,
)


# Workspace header layout (all int32 words, zero-initialized once and reset by last exiting CTA).
_WS_ROUTE_CLAIM = 0
_WS_ROUTE_READY = 1
_WS_CURSOR = 2
_WS_EXIT_COUNT = 3
_WS_FC2_DONE_BLOCKS = 4
_WS_HEADER = 5
_MAX_ROUTE_BLOCKS = 512  # Supports m=64 * top_k=6 = 384 worst-case distinct blocks with headroom.
_WORKSPACE_WORDS = _WS_HEADER + _MAX_ROUTE_BLOCKS
_ROUTE_SMEM_BYTES = 2048 * 4 + 32  # Supports E_tot <= 2048 combined experts + 4 warp scan words.

# Per-block ws_state bitfield (1 full int32 word per route block):
#   bits 0..9   (0x000003FF): fc1_done_count (max 1023; supports 72 * 4 = 288)
#   bit  10     (0x00000400): act_ready
#   bits 11..15 (0x0000F800): rot_done_count (max 31)
#   bits 16..25 (0x03FF0000): fc2_done_count (max 1023)
#   bit  26     (0x04000000): rot_sums_done (used when zero_hfma2=True)
_ST_FC1_MASK = 0x000003FF
_ST_ACT_READY = 0x00000400
_ST_ROT_STEP = 0x00000800
_ST_ROT_MASK = 0x0000F800
_ST_FC2_STEP = 0x00010000
_ST_FC2_MASK = 0x03FF0000
_ST_ROT_DONE = 0x04000000

# Actions broadcast from thread 0 via SMEM ctrl area.
_ACT_EXIT = 0
_ACT_ROT = 1
_ACT_FC1 = 2
_ACT_FC2 = 3
_ACT_SUM = 4

# Thread-0 scheduler cache bits (1 int32 register):
#   bits 0..10: rb + 1
#   bit  11:    rot_ready observed
#   bit  12:    act_ready observed
_SC_TAG_MASK = 0x7FF
_SC_ROT_READY = 1 << 11
_SC_ACT_READY = 1 << 12

_A_SLAB_BYTES = 2048  # 8 rows x 128 FP16 = 2048 B.

_V41_MUL1_DECODE_CACHE: dict[tuple[object, ...], Any] = {}


# ---------------------------------------------------------------------------
# Low-level PTX helpers
# ---------------------------------------------------------------------------

@dsl_user_op
def _atomic_add_shared_i32(
    smem_addr: Int32,
    val: Int32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(smem_addr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _match_any_sync_u32(
    val: Int32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc_u32(
    val: Uint32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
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
def _ctz_u32(
    val: Uint32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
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
def _st_global_release_gpu_i32(
    gmem_addr: Int64,
    val: Int32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_l1na_v2_u32_l2hint_pred(
    addr: Int64,
    pred: Int32,
    policy: Uint64,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """L2-coherent L1::no_allocate + L2::cache_hint predicated 64-bit load."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
            Uint64(policy).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .pred p;
            setp.ne.s32 p, $3, 0;
            @p ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {$0, $1}, [$2], $4;
            @!p mov.b32 $0, 0;
            @!p mov.b32 $1, 0;
        }""",
        "=r,=r,l,r,l",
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
def _st_global_f32(
    gmem_addr: Int64,
    val: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_f32(
    smem_addr: Int32,
    val: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_f32(
    smem_addr: Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cg_f32_pred(
    gmem_addr: Int64,
    pred: Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int64(gmem_addr).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .pred p;
                setp.ne.s32 p, $2, 0;
                @p ld.global.cg.f32 $0, [$1];
                @!p mov.f32 $0, 0f00000000;
            }""",
            "=f,l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _dequant_mul1_k2p5_raw(
    aw: Uint32,
    bw: Uint32,
    s2: Int32,
    s2_5: Int32,
    s2_10: Int32,
    zero_hfma2: cutlass.Constexpr[bool] = False,
    opt_extract: cutlass.Constexpr[bool] = False,
    *,
    loc=None,
    ip=None,
):
    """Fused 4-temp zero-SGXT MUL1 K=2.5 (bits=25) decode from (aw, bw, s2).

    - ``opt_extract=True`` uses 3-window 64-bit shifts (s2, s2+5, s2+10) so 6 of 8
      weights extract in 1 inst (and/prmt) and only 2 need shr+and (-2 INT insts/tile).
    - ``zero_hfma2=True`` accumulates into ``0x3C00`` (exact FP16 ``1.0 + byte_sum/1024``)
      and emits ``half2x4`` directly with ZERO ``HFMA2`` in the K-loop (linear fixup
      ``acc * (1024*kinv) + row_sum(A) * kbias`` runs once in the epilogue).
    """
    acc_hex = "0x00003c00" if zero_hfma2 else "0x00006400"
    if zero_hfma2:
        pack_a = (
            "prmt.b32 $3, t2, t3, 0x5410;\n"
            "prmt.b32 $2, t0, t1, 0x5410;\n"
        )
        pack_b = (
            "prmt.b32 $1, t2, t3, 0x5410;\n"
            "prmt.b32 $0, t0, t1, 0x5410;\n"
        )
        fma_decls = ""
        fma_inits = ""
    else:
        pack_a = (
            "prmt.b32 h, t2, t3, 0x5410; fma.rn.f16x2 $3, h, kinv, kbias;\n"
            "prmt.b32 h, t0, t1, 0x5410; fma.rn.f16x2 $2, h, kinv, kbias;\n"
        )
        pack_b = (
            "prmt.b32 h, t2, t3, 0x5410; fma.rn.f16x2 $1, h, kinv, kbias;\n"
            "prmt.b32 h, t0, t1, 0x5410; fma.rn.f16x2 $0, h, kinv, kbias;\n"
        )
        fma_decls = ".reg .b32 h, kinv, kbias;\n"
        fma_inits = (
            "mov.b32 kinv, 0x1eee1eee;\n"
            "mov.b32 kbias, 0xc931c931;\n"
        )

    if opt_extract:
        asm = f"""{{
            .reg .u64 p64, u64;
            .reg .b32 lo0, lo5, lo10, dum, t0, t1, t2, t3;
            .reg .b32 ones, acc;
            {fma_decls}
            shf.r.wrap.b32 lo0, $5, $4, $6;
            mov.b64 p64, {{$5, $4}};
            shr.u64 u64, p64, $7;
            mov.b64 {{lo5, dum}}, u64;
            shr.u64 u64, p64, $8;
            mov.b64 {{lo10, dum}}, u64;
            mov.b32 ones, 0x01010101;
            mov.b32 acc, {acc_hex};
            {fma_inits}
            and.b32 t3, lo0, 0xffff;
            shr.u32 t2, lo0, 3;  and.b32 t2, t2, 0xffff;
            and.b32 t1, lo5, 0xffff;
            prmt.b32 t0, lo0, 0, 0x4421;
            mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
            mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
            mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
            mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
            {pack_a}
            and.b32 t3, lo10, 0xffff;
            prmt.b32 t2, lo5, 0, 0x4421;
            shr.u32 t1, lo10, 5;  and.b32 t1, t1, 0xffff;
            prmt.b32 t0, lo10, 0, 0x4421;
            mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
            mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
            mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
            mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
            {pack_b}
        }}"""
        args = [
            Uint32(aw).ir_value(loc=loc, ip=ip),
            Uint32(bw).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
            Int32(s2_5).ir_value(loc=loc, ip=ip),
            Int32(s2_10).ir_value(loc=loc, ip=ip),
        ]
        constraints = "=r,=r,=r,=r,r,r,r,r,r"
    else:
        asm = f"""{{
            .reg .b32 lo, hi, wb, t0, t1, t2, t3;
            .reg .b32 ones, acc;
            {fma_decls}
            shf.r.wrap.b32 lo, $5, $4, $6;
            shr.u32 hi, $4, $6;
            mov.b32 ones, 0x01010101;
            mov.b32 acc, {acc_hex};
            {fma_inits}
            and.b32 t3, lo, 0xffff;
            shr.u32 t2, lo, 3;  and.b32 t2, t2, 0xffff;
            shr.u32 t1, lo, 5;  and.b32 t1, t1, 0xffff;
            prmt.b32 t0, lo, 0, 0x4421;
            mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
            mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
            mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
            mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
            {pack_a}
            shf.r.wrap.b32 wb, lo, hi, 10;
            and.b32 t3, wb, 0xffff;
            shr.u32 t2, wb, 3;  and.b32 t2, t2, 0xffff;
            shr.u32 t1, wb, 5;  and.b32 t1, t1, 0xffff;
            prmt.b32 t0, wb, 0, 0x4421;
            mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
            mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
            mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
            mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
            {pack_b}
        }}"""
        args = [
            Uint32(aw).ir_value(loc=loc, ip=ip),
            Uint32(bw).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ]
        constraints = "=r,=r,=r,=r,r,r,r"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        args,
        asm,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _dequant_mul1_k3_raw(
    aw: Uint32,
    bw: Uint32,
    s2: Int32,
    s2_12: Int32,
    zero_hfma2: cutlass.Constexpr[bool] = False,
    opt_extract: cutlass.Constexpr[bool] = False,
    *,
    loc=None,
    ip=None,
):
    """Fused 4-temp zero-SGXT MUL1 K=3 (bits=3) decode from (aw, bw, s2)."""
    acc_hex = "0x00003c00" if zero_hfma2 else "0x00006400"
    if zero_hfma2:
        pack_a = (
            "prmt.b32 $3, t2, t3, 0x5410;\n"
            "prmt.b32 $2, t0, t1, 0x5410;\n"
        )
        pack_b = (
            "prmt.b32 $1, t2, t3, 0x5410;\n"
            "prmt.b32 $0, t0, t1, 0x5410;\n"
        )
        fma_decls = ""
        fma_inits = ""
    else:
        pack_a = (
            "prmt.b32 h, t2, t3, 0x5410; fma.rn.f16x2 $3, h, kinv, kbias;\n"
            "prmt.b32 h, t0, t1, 0x5410; fma.rn.f16x2 $2, h, kinv, kbias;\n"
        )
        pack_b = (
            "prmt.b32 h, t2, t3, 0x5410; fma.rn.f16x2 $1, h, kinv, kbias;\n"
            "prmt.b32 h, t0, t1, 0x5410; fma.rn.f16x2 $0, h, kinv, kbias;\n"
        )
        fma_decls = ".reg .b32 h, kinv, kbias;\n"
        fma_inits = (
            "mov.b32 kinv, 0x1eee1eee;\n"
            "mov.b32 kbias, 0xc931c931;\n"
        )

    if opt_extract:
        asm = f"""{{
            .reg .u64 p64, u64;
            .reg .b32 lo, wb, dum, t0, t1, t2, t3;
            .reg .b32 ones, acc;
            {fma_decls}
            shf.r.wrap.b32 lo, $5, $4, $6;
            mov.b64 p64, {{$5, $4}};
            shr.u64 u64, p64, $7;
            mov.b64 {{wb, dum}}, u64;
            mov.b32 ones, 0x01010101;
            mov.b32 acc, {acc_hex};
            {fma_inits}
            and.b32 t3, lo, 0xffff;
            shr.u32 t2, lo, 3;  and.b32 t2, t2, 0xffff;
            shr.u32 t1, lo, 6;  and.b32 t1, t1, 0xffff;
            shr.u32 t0, lo, 9;  and.b32 t0, t0, 0xffff;
            mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
            mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
            mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
            mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
            {pack_a}
            and.b32 t3, wb, 0xffff;
            shr.u32 t2, wb, 3;  and.b32 t2, t2, 0xffff;
            shr.u32 t1, wb, 6;  and.b32 t1, t1, 0xffff;
            shr.u32 t0, wb, 9;  and.b32 t0, t0, 0xffff;
            mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
            mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
            mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
            mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
            {pack_b}
        }}"""
        args = [
            Uint32(aw).ir_value(loc=loc, ip=ip),
            Uint32(bw).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
            Int32(s2_12).ir_value(loc=loc, ip=ip),
        ]
        constraints = "=r,=r,=r,=r,r,r,r,r"
    else:
        asm = f"""{{
            .reg .b32 lo, hi, wb, t0, t1, t2, t3;
            .reg .b32 ones, acc;
            {fma_decls}
            shf.r.wrap.b32 lo, $5, $4, $6;
            shr.u32 hi, $4, $6;
            mov.b32 ones, 0x01010101;
            mov.b32 acc, {acc_hex};
            {fma_inits}
            and.b32 t3, lo, 0xffff;
            shr.u32 t2, lo, 3;  and.b32 t2, t2, 0xffff;
            shr.u32 t1, lo, 6;  and.b32 t1, t1, 0xffff;
            shr.u32 t0, lo, 9;  and.b32 t0, t0, 0xffff;
            mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
            mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
            mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
            mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
            {pack_a}
            shf.r.wrap.b32 wb, lo, hi, 12;
            and.b32 t3, wb, 0xffff;
            shr.u32 t2, wb, 3;  and.b32 t2, t2, 0xffff;
            shr.u32 t1, wb, 6;  and.b32 t1, t1, 0xffff;
            shr.u32 t0, wb, 9;  and.b32 t0, t0, 0xffff;
            mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
            mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
            mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
            mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
            {pack_b}
        }}"""
        args = [
            Uint32(aw).ir_value(loc=loc, ip=ip),
            Uint32(bw).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ]
        constraints = "=r,=r,=r,=r,r,r,r"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        args,
        asm,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@cute.jit
def _cp_async_wait_rem(rem: Int32, max_rem: cutlass.Constexpr[int]):
    """Wait until at most ``min(rem, max_rem)`` cp.async groups remain in flight."""
    if cutlass.const_expr(max_rem >= 5) and rem >= Int32(5):
        cute.arch.cp_async_wait_group(5)
    elif cutlass.const_expr(max_rem >= 4) and rem >= Int32(4):
        cute.arch.cp_async_wait_group(4)
    elif cutlass.const_expr(max_rem >= 3) and rem >= Int32(3):
        cute.arch.cp_async_wait_group(3)
    elif cutlass.const_expr(max_rem >= 2) and rem >= Int32(2):
        cute.arch.cp_async_wait_group(2)
    elif cutlass.const_expr(max_rem >= 1) and rem >= Int32(1):
        cute.arch.cp_async_wait_group(1)
    else:
        cute.arch.cp_async_wait_group(0)


@cute.jit
def _had128_quad_branchless(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    sg0: cutlass.Float32,
    sg1: cutlass.Float32,
    sg2: cutlass.Float32,
    sg3: cutlass.Float32,
    sg4: cutlass.Float32,
):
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
    rs = cutlass.Float32(0.088388347648)
    return h0 * rs, h1 * rs, h2 * rs, h3 * rs


@cute.jit
def _had128_quad_pair_branchless(
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    a2: cutlass.Float32,
    a3: cutlass.Float32,
    b0: cutlass.Float32,
    b1: cutlass.Float32,
    b2: cutlass.Float32,
    b3: cutlass.Float32,
    sg0: cutlass.Float32,
    sg1: cutlass.Float32,
    sg2: cutlass.Float32,
    sg3: cutlass.Float32,
    sg4: cutlass.Float32,
):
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
        ha0, ha1, ha2, ha3 = _had_bfly_quad_fma(
            ha0, ha1, ha2, ha3, pa0, pa1, pa2, pa3, sg
        )
        hb0, hb1, hb2, hb3 = _had_bfly_quad_fma(
            hb0, hb1, hb2, hb3, pb0, pb1, pb2, pb3, sg
        )
    rs = cutlass.Float32(0.088388347648)
    return (
        ha0 * rs, ha1 * rs, ha2 * rs, ha3 * rs,
        hb0 * rs, hb1 * rs, hb2 * rs, hb3 * rs,
    )


def _b_stage_bytes_mul1(tile_n: int, bits: int) -> int:
    return 8 * (tile_n // 16) * 4 * trellis_tile_u32(bits)


def _smem_layout_mul1(
    fc1_tile_n: int,
    fc2_tile_n: int,
    stages_t0: int,
    stages_t1: int,
    a_stages: int,
    block_m: int,
    overlap_epilogue: bool = False,
    g2_stages_cap: int = 3,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(a_off, a_off_g2, fold_off, zero16_off, ctrl_off, total_words)``."""
    tile_n = max(fc1_tile_n, fc2_tile_n)
    fold_bytes = 1024 if tile_n == 32 else 2048
    out_bytes = 8 * (tile_n + 8) * 2
    b_ring_g1 = max(
        stages_t0 * _b_stage_bytes_mul1(fc1_tile_n, MUL1_K2P5_BITS),
        stages_t1 * _b_stage_bytes_mul1(fc1_tile_n, 3),
        stages_t0 * _b_stage_bytes_mul1(fc2_tile_n, MUL1_K2P5_BITS),
        stages_t1 * _b_stage_bytes_mul1(fc2_tile_n, 3),
        fold_bytes if overlap_epilogue else 0,
    )
    a_off = ((b_ring_g1 + 127) // 128) * 128
    ba_g1 = a_off + a_stages * _A_SLAB_BYTES

    g2_st0 = min(stages_t0, g2_stages_cap)
    g2_st1 = min(stages_t1, g2_stages_cap)
    b_ring_g2 = max(
        g2_st0 * _b_stage_bytes_mul1(fc1_tile_n, MUL1_K2P5_BITS),
        g2_st1 * _b_stage_bytes_mul1(fc1_tile_n, 3),
        g2_st0 * _b_stage_bytes_mul1(fc2_tile_n, MUL1_K2P5_BITS),
        g2_st1 * _b_stage_bytes_mul1(fc2_tile_n, 3),
        fold_bytes if overlap_epilogue else 0,
    )
    a_off_g2 = ((b_ring_g2 + 127) // 128) * 128
    ba_g2 = (a_off_g2 + max(g2_st0, g2_st1) * (2 * _A_SLAB_BYTES)) if block_m == 16 else 0

    if overlap_epilogue:
        fold_off = 0
        zero16_off = ((max(ba_g1, ba_g2, out_bytes) + 15) // 16) * 16
    else:
        fold_off = ((max(ba_g1, ba_g2) + 127) // 128) * 128
        zero16_off = ((max(fold_off + fold_bytes, out_bytes) + 15) // 16) * 16
    ctrl_off = zero16_off + 16
    total_bytes = max(((ctrl_off + 48 + 15) // 16) * 16, _ROUTE_SMEM_BYTES)
    total_bytes = ((total_bytes + 127) // 128) * 128
    return a_off, a_off_g2, fold_off, zero16_off, ctrl_off, total_bytes // 4


@cute.jit
def _mul1_lane_geom(bits: cutlass.Constexpr[int], lane: Int32):
    """Return ``(g0_off_bytes, g1_off_bytes, s2, s2_a, s2_b)`` for MUL1 K=2.5 (25) or K=3 (3)."""
    if cutlass.const_expr(bits == MUL1_K2P5_BITS):
        b0 = Int32(626) + Int32(20) * lane
        b2 = Int32(660) + Int32(20) * lane
        i0 = b0 >> Int32(5)
        i2 = (b2 - Int32(1)) >> Int32(5)
        ia = i0 - Int32(20) * (i0 >= Int32(20)).to(Int32)
        ib = i2 - Int32(20) * (i2 >= Int32(20)).to(Int32)
        s2 = (i2 + Int32(1)) * Int32(32) - b2
        return ia * Int32(4), ib * Int32(4), s2, s2 + Int32(5), s2 + Int32(10)
    ia, ib, s2, _ = trellis256_lane_geom_bits(lane, 0, 8, 3)
    return ia * Int32(4), ib * Int32(4), s2, s2 + Int32(12), Int32(0)


@cute.jit
def _dequant_mul1_words(
    bits: cutlass.Constexpr[int],
    aw: Uint32,
    bw: Uint32,
    s2: Int32,
    s2_a: Int32,
    s2_b: Int32,
    zero_hfma2: cutlass.Constexpr[bool],
    opt_extract: cutlass.Constexpr[bool],
):
    if cutlass.const_expr(bits == MUL1_K2P5_BITS):
        return _dequant_mul1_k2p5_raw(aw, bw, s2, s2_a, s2_b, zero_hfma2, opt_extract)
    return _dequant_mul1_k3_raw(aw, bw, s2, s2_a, zero_hfma2, opt_extract)


@cute.jit
def _consume_slab_mul1(
    bits: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    zero_hfma2: cutlass.Constexpr[bool],
    opt_extract: cutlass.Constexpr[bool],
    b_stage_base: Int32,
    a_rd_stage0: Int32,
    a_rd_stage1: Int32,
    a_sub_stride: Int32,
    warp_row: Int32,
    w_n: Int32,
    g0_off: Int32,
    g1_off: Int32,
    s2: Int32,
    s2_a: Int32,
    s2_b: Int32,
    acc,
):
    """1-group K128 slab consumer (up to 8 rows)."""
    cta_n_blocks = tile_n // 16
    tile_bytes = 4 * trellis_tile_u32(bits)
    k16_bytes = cta_n_blocks * tile_bytes
    b_warp_base = (
        b_stage_base
        + warp_row * Int32(2 * k16_bytes)
        + w_n * Int32(n_frags * tile_bytes)
    )
    sub_steps = ((0, 0), (0, 1), (1, 0), (1, 1))

    a0_cur, a1_cur = ldmatrix_m8n8x2_b16(a_rd_stage0)
    aw_cur = []
    bw_cur = []
    for jj in cutlass.range_constexpr(n_frags):
        tb = b_warp_base + Int32(jj * tile_bytes)
        aw_cur.append(ld_shared_u32(tb + g0_off))
        bw_cur.append(ld_shared_u32(tb + g1_off))

    for s_idx in cutlass.range_constexpr(4):
        o0_0, o1_0, o2_0, o3_0 = _dequant_mul1_words(
            bits, aw_cur[0], bw_cur[0], s2, s2_a, s2_b, zero_hfma2, opt_extract
        )
        if cutlass.const_expr(s_idx + 1 < 4):
            nxt_sub, nxt_kk = sub_steps[s_idx + 1]
            nxt_sub_off = Int32(0) if cutlass.const_expr(nxt_sub == 0) else a_sub_stride
            nxt_a_addr = (
                a_rd_stage0 if cutlass.const_expr(nxt_kk == 0) else a_rd_stage1
            ) + nxt_sub_off
            a0_nxt, a1_nxt = ldmatrix_m8n8x2_b16(nxt_a_addr)
            nxt_b_base = b_warp_base + Int32((nxt_sub * 4 + nxt_kk) * k16_bytes)
            aw_nxt = []
            bw_nxt = []
            for jj in cutlass.range_constexpr(n_frags):
                tb_n = nxt_b_base + Int32(jj * tile_bytes)
                aw_nxt.append(ld_shared_u32(tb_n + g0_off))
                bw_nxt.append(ld_shared_u32(tb_n + g1_off))

        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            acc[0][0], acc[1][0], acc[2][0], acc[3][0],
            o0_0, o2_0, o1_0, o3_0, a0_cur, a1_cur,
        )
        acc[0][0], acc[1][0], acc[2][0], acc[3][0] = d0, d1, d2, d3

        for jj in cutlass.range_constexpr(1, n_frags):
            o0, o1, o2, o3 = _dequant_mul1_words(
                bits, aw_cur[jj], bw_cur[jj], s2, s2_a, s2_b, zero_hfma2, opt_extract
            )
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                o0, o2, o1, o3, a0_cur, a1_cur,
            )
            acc[jj * 4 + 0][0] = d0
            acc[jj * 4 + 1][0] = d1
            acc[jj * 4 + 2][0] = d2
            acc[jj * 4 + 3][0] = d3

        if cutlass.const_expr(s_idx + 1 < 4):
            a0_cur, a1_cur = a0_nxt, a1_nxt
            aw_cur, bw_cur = aw_nxt, bw_nxt


@cute.jit
def _consume_slab_mul1_g2(
    bits: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    zero_hfma2: cutlass.Constexpr[bool],
    opt_extract: cutlass.Constexpr[bool],
    b_stage_base: Int32,
    a0_rd_stage0: Int32,
    a0_rd_stage1: Int32,
    a0_sub_stride: Int32,
    a1_rd_stage0: Int32,
    a1_rd_stage1: Int32,
    a1_sub_stride: Int32,
    warp_row: Int32,
    w_n: Int32,
    g0_off: Int32,
    g1_off: Int32,
    s2: Int32,
    s2_a: Int32,
    s2_b: Int32,
    acc0,
    acc1,
):
    """2-group register B-reuse K128 slab consumer (9..16 rows, 100% bitwise identical)."""
    cta_n_blocks = tile_n // 16
    tile_bytes = 4 * trellis_tile_u32(bits)
    k16_bytes = cta_n_blocks * tile_bytes
    b_warp_base = (
        b_stage_base
        + warp_row * Int32(2 * k16_bytes)
        + w_n * Int32(n_frags * tile_bytes)
    )
    sub_steps = ((0, 0), (0, 1), (1, 0), (1, 1))

    g0_a0, g0_a1 = ldmatrix_m8n8x2_b16(a0_rd_stage0)
    g1_a0, g1_a1 = ldmatrix_m8n8x2_b16(a1_rd_stage0)
    aw_cur = []
    bw_cur = []
    for jj in cutlass.range_constexpr(n_frags):
        tb = b_warp_base + Int32(jj * tile_bytes)
        aw_cur.append(ld_shared_u32(tb + g0_off))
        bw_cur.append(ld_shared_u32(tb + g1_off))

    for s_idx in cutlass.range_constexpr(4):
        o0_0, o1_0, o2_0, o3_0 = _dequant_mul1_words(
            bits, aw_cur[0], bw_cur[0], s2, s2_a, s2_b, zero_hfma2, opt_extract
        )
        if cutlass.const_expr(s_idx + 1 < 4):
            nxt_sub, nxt_kk = sub_steps[s_idx + 1]
            nxt_off0 = Int32(0) if cutlass.const_expr(nxt_sub == 0) else a0_sub_stride
            nxt_off1 = Int32(0) if cutlass.const_expr(nxt_sub == 0) else a1_sub_stride
            nxt_a0_addr = (
                a0_rd_stage0 if cutlass.const_expr(nxt_kk == 0) else a0_rd_stage1
            ) + nxt_off0
            nxt_a1_addr = (
                a1_rd_stage0 if cutlass.const_expr(nxt_kk == 0) else a1_rd_stage1
            ) + nxt_off1
            g0_a0_nxt, g0_a1_nxt = ldmatrix_m8n8x2_b16(nxt_a0_addr)
            g1_a0_nxt, g1_a1_nxt = ldmatrix_m8n8x2_b16(nxt_a1_addr)
            nxt_b_base = b_warp_base + Int32((nxt_sub * 4 + nxt_kk) * k16_bytes)
            aw_nxt = []
            bw_nxt = []
            for jj in cutlass.range_constexpr(n_frags):
                tb_n = nxt_b_base + Int32(jj * tile_bytes)
                aw_nxt.append(ld_shared_u32(tb_n + g0_off))
                bw_nxt.append(ld_shared_u32(tb_n + g1_off))

        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            acc0[0][0], acc0[1][0], acc0[2][0], acc0[3][0],
            o0_0, o2_0, o1_0, o3_0, g0_a0, g0_a1,
        )
        acc0[0][0], acc0[1][0], acc0[2][0], acc0[3][0] = d0, d1, d2, d3
        e0, e1, e2, e3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            acc1[0][0], acc1[1][0], acc1[2][0], acc1[3][0],
            o0_0, o2_0, o1_0, o3_0, g1_a0, g1_a1,
        )
        acc1[0][0], acc1[1][0], acc1[2][0], acc1[3][0] = e0, e1, e2, e3

        for jj in cutlass.range_constexpr(1, n_frags):
            o0, o1, o2, o3 = _dequant_mul1_words(
                bits, aw_cur[jj], bw_cur[jj], s2, s2_a, s2_b, zero_hfma2, opt_extract
            )
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc0[jj * 4 + 0][0], acc0[jj * 4 + 1][0],
                acc0[jj * 4 + 2][0], acc0[jj * 4 + 3][0],
                o0, o2, o1, o3, g0_a0, g0_a1,
            )
            acc0[jj * 4 + 0][0] = d0
            acc0[jj * 4 + 1][0] = d1
            acc0[jj * 4 + 2][0] = d2
            acc0[jj * 4 + 3][0] = d3
            e0, e1, e2, e3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc1[jj * 4 + 0][0], acc1[jj * 4 + 1][0],
                acc1[jj * 4 + 2][0], acc1[jj * 4 + 3][0],
                o0, o2, o1, o3, g1_a0, g1_a1,
            )
            acc1[jj * 4 + 0][0] = e0
            acc1[jj * 4 + 1][0] = e1
            acc1[jj * 4 + 2][0] = e2
            acc1[jj * 4 + 3][0] = e3

        if cutlass.const_expr(s_idx + 1 < 4):
            g0_a0, g0_a1 = g0_a0_nxt, g0_a1_nxt
            g1_a0, g1_a1 = g1_a0_nxt, g1_a1_nxt
            aw_cur, bw_cur = aw_nxt, bw_nxt


# ---------------------------------------------------------------------------
# Persistent MUL1 K=2.5 / K=3 Decode Kernel (v5)
# ---------------------------------------------------------------------------

class V41Mul1PersistentDecodeKernel:
    """Persistent inline-route-pack + ROT/FC1(+Split-K)/ACT/FC2(/TOPK_SUM) decode kernel."""

    KERNEL_VERSION = 5

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        descriptor_bits: int,
        output_dtype: str = "fp32",
        swiglu_limit: float = 10.0,
        block_m: int = 16,
        in_kernel_sum: bool = False,
        fc1_split_k: int = 1,
        fc1_tile_n: int = 64,
        fc2_tile_n: int = 64,
        stages_t0: int = 3,
        stages_t1: int = 3,
        a_stages: int = 3,
        ctas_per_sm: int = 4,
        rot_splits: int = 10,
        fc1_chunk_max: int = 1,
        fc2_chunk_max: int = 1,
        batch_blocks: int = 0,
        wait_nanosleep: int = 16,
        zero_hfma2: bool = True,
        opt_extract: bool = True,
        contig_b_load: bool = True,
        overlap_epilogue: bool = True,
        wave_c3_throttle: bool = True,
        low_m_tile_n32_thresh: int = 0,
        g2_stages_cap: int = 3,
    ):
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.top_k = int(top_k)
        self.descriptor_bits = int(descriptor_bits)
        self.output_dtype = str(output_dtype)
        self.output_bf16 = self.output_dtype == "bf16"
        self.swiglu_limit = float(swiglu_limit)
        self.block_m = int(block_m)
        self.in_kernel_sum = bool(in_kernel_sum)
        self.fc1_split_k = int(fc1_split_k)
        self.fc1_tile_n = int(fc1_tile_n)
        self.fc2_tile_n = int(fc2_tile_n)
        self.stages_t0 = int(stages_t0)
        self.stages_t1 = int(stages_t1)
        self.single_tile = (int(fc1_chunk_max) == 1 and int(fc2_chunk_max) == 1)
        self.overlap_epilogue = bool(overlap_epilogue) and self.single_tile
        # In single_tile mode each A-slab is consumed once -> no need for extra A pin slots.
        self.a_stages = max(self.stages_t0, self.stages_t1) if self.single_tile else max(int(a_stages), self.stages_t0, self.stages_t1)
        self.ctas_per_sm = int(ctas_per_sm)
        self.rot_splits = int(rot_splits)
        self.fc1_chunk_max = int(fc1_chunk_max)
        self.fc2_chunk_max = int(fc2_chunk_max)
        self.batch_blocks = int(batch_blocks)
        self.wait_nanosleep = int(wait_nanosleep)
        self.zero_hfma2 = bool(zero_hfma2)
        self.opt_extract = bool(opt_extract)
        self.contig_b_load = bool(contig_b_load)
        self.wave_c3_throttle = bool(wave_c3_throttle)
        self.low_m_tile_n32_thresh = int(low_m_tile_n32_thresh)
        self.g2_stages_cap = int(g2_stages_cap)

        assert self.hidden_size % 128 == 0
        assert self.intermediate_size % 128 == 0
        assert (self.hidden_size // 128) % self.fc1_split_k == 0
        assert self.fc1_split_k in (1, 2, 4)
        assert self.output_dtype in ("fp32", "bf16")
        assert self.block_m in (8, 16)
        assert self.fc1_tile_n in (32, 64)
        assert self.fc2_tile_n in (32, 64)
        assert self.intermediate_size % self.fc1_tile_n == 0
        assert self.hidden_size % self.fc2_tile_n == 0
        assert self.g2_stages_cap >= 2

        (
            self.a_off,
            self.a_off_g2,
            self.fold_off,
            self.zero16_off,
            self.ctrl_off,
            self.smem_words,
        ) = _smem_layout_mul1(
            self.fc1_tile_n,
            self.fc2_tile_n,
            self.stages_t0,
            self.stages_t1,
            self.a_stages,
            self.block_m,
            self.overlap_epilogue,
            self.g2_stages_cap,
        )
        smem_bytes = self.smem_words * 4 + 1024
        max_fit = max(1, 102400 // smem_bytes)
        if self.ctas_per_sm > max_fit:
            self.ctas_per_sm = max_fit

    def cache_key(self) -> tuple[object, ...]:
        return (
            "v41_mul1_persistent_decode",
            self.KERNEL_VERSION,
            self.hidden_size,
            self.intermediate_size,
            self.top_k,
            self.descriptor_bits,
            self.output_dtype,
            self.swiglu_limit,
            self.block_m,
            self.in_kernel_sum,
            self.fc1_split_k,
            self.fc1_tile_n,
            self.fc2_tile_n,
            self.stages_t0,
            self.stages_t1,
            self.a_stages,
            self.ctas_per_sm,
            self.rot_splits,
            self.fc1_chunk_max,
            self.fc2_chunk_max,
            self.batch_blocks,
            self.wait_nanosleep,
            self.zero_hfma2,
            self.opt_extract,
            self.contig_b_load,
            self.overlap_epilogue,
            self.wave_c3_throttle,
            self.low_m_tile_n32_thresh,
            self.g2_stages_cap,
        )

    @cute.jit
    def _hoist_b_slab_offsets(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        tid: Int32,
    ):
        cta_n_blocks = tile_n // 16
        chunks_per_tile = trellis_tile_u32(bits) // 4
        chunks_per_k16 = cta_n_blocks * chunks_per_tile
        b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
        if cutlass.const_expr(self.contig_b_load and tile_n == 64 and chunks_per_k16 <= 32):
            warp_id = tid >> Int32(5)
            lane = tid & Int32(31)
            safe_lane = cutlass.select_(lane < Int32(chunks_per_k16), lane, Int32(0))
            off0 = (Int64(warp_id) * b_k16_stride_u32 + Int64(safe_lane) * Int64(4)) * Int64(4)
            step4 = Int64(4) * b_k16_stride_u32 * Int64(4)
            val = (lane < Int32(chunks_per_k16)).to(Int32)
            return b_base_addr + off0, (step4,), (val,)
        if cutlass.const_expr(self.contig_b_load and tile_n == 32 and chunks_per_k16 <= 16):
            k16 = tid >> Int32(4)
            in_k16 = tid & Int32(15)
            safe_in = cutlass.select_(in_k16 < Int32(chunks_per_k16), in_k16, Int32(0))
            off0 = (Int64(k16) * b_k16_stride_u32 + Int64(safe_in) * Int64(4)) * Int64(4)
            val = (in_k16 < Int32(chunks_per_k16)).to(Int32)
            return b_base_addr + off0, (), (val,)
        total_chunks = 8 * chunks_per_k16
        iters = (total_chunks + 127) // 128

        offs = []
        valids = []
        for it in cutlass.range_constexpr(iters):
            rem_tail = total_chunks - it * 128
            if cutlass.const_expr(rem_tail >= 128):
                chunk = Int32(it * 128) + tid
                val = Int32(1)
            else:
                if cutlass.const_expr((rem_tail & (rem_tail - 1)) == 0):
                    chunk = Int32(it * 128) + (tid & Int32(rem_tail - 1))
                else:
                    chunk = Int32(it * 128) + cutlass.select_(
                        tid < Int32(rem_tail), tid, Int32(0)
                    )
                val = (tid < Int32(rem_tail)).to(Int32)
            k16 = chunk // Int32(chunks_per_k16)
            in_k16 = chunk - k16 * Int32(chunks_per_k16)
            off_b = (Int64(k16) * b_k16_stride_u32 + Int64(in_k16) * Int64(4)) * Int64(4)
            offs.append(off_b)
            valids.append(val)
        return b_base_addr, offs, valids

    @cute.jit
    def _fetch_b_slab(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_addr: Int64,
        b_offs,
        b_valids,
        tid: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        cta_n_blocks = tile_n // 16
        chunks_per_tile = trellis_tile_u32(bits) // 4
        chunks_per_k16 = cta_n_blocks * chunks_per_tile
        k16_bytes = chunks_per_k16 * 16
        if cutlass.const_expr(self.contig_b_load and tile_n == 64 and chunks_per_k16 <= 32):
            warp_id = tid >> Int32(5)
            lane = tid & Int32(31)
            dst0 = b_stage_base + warp_id * Int32(k16_bytes) + lane * Int32(16)
            dst1 = dst0 + Int32(4 * k16_bytes)
            src0 = b_slab_addr
            src1 = b_slab_addr + b_offs[0]
            val = b_valids[0]
            _cp_async4_pred_l2hint(dst0, src0, val, b_l2_policy)
            _cp_async4_pred_l2hint(dst1, src1, val, b_l2_policy)
            return
        if cutlass.const_expr(self.contig_b_load and tile_n == 32 and chunks_per_k16 <= 16):
            k16 = tid >> Int32(4)
            in_k16 = tid & Int32(15)
            dst0 = b_stage_base + k16 * Int32(k16_bytes) + in_k16 * Int32(16)
            src0 = b_slab_addr
            val = b_valids[0]
            _cp_async4_pred_l2hint(dst0, src0, val, b_l2_policy)
            return
        total_chunks = 8 * chunks_per_k16
        iters = (total_chunks + 127) // 128
        b_dst_tid = b_stage_base + tid * Int32(16)

        for it in cutlass.range_constexpr(iters):
            dst = b_dst_tid + Int32(it * 2048)
            src = b_slab_addr + b_offs[it]
            if cutlass.const_expr((it + 1) * 128 <= total_chunks):
                _cp_async4_l2hint(dst, src, b_l2_policy)
            else:
                _cp_async4_pred_l2hint(dst, src, b_valids[it], b_l2_policy)

    @cute.jit
    def _fetch_a_slab(
        self,
        a_stage_base: Int32,
        a_row_base0: Int64,
        a_swz_off0: Int32,
        a_valid0: Int32,
        slab: Int32,
    ):
        cp_async4_shared_global_pred(
            a_stage_base + a_swz_off0,
            a_row_base0 + Int64(slab) * Int64(256),
            a_valid0,
        )

    @cute.jit
    def _fetch_a_slab_g2(
        self,
        a_stage_base: Int32,
        a_row_base0: Int64,
        a_row_base1: Int64,
        a_swz_off0: Int32,
        a_valid1: Int32,
        slab: Int32,
    ):
        slab_b = Int64(slab) * Int64(256)
        cp_async4_shared_global(
            a_stage_base + a_swz_off0,
            a_row_base0 + slab_b,
        )
        cp_async4_shared_global_pred(
            a_stage_base + Int32(_A_SLAB_BYTES) + a_swz_off0,
            a_row_base1 + slab_b,
            a_valid1,
        )

    @cute.jit
    def _activate_h128_quad_f32(
        self,
        g0: cutlass.Float32,
        g1: cutlass.Float32,
        g2: cutlass.Float32,
        g3: cutlass.Float32,
        u0: cutlass.Float32,
        u1: cutlass.Float32,
        u2: cutlass.Float32,
        u3: cutlass.Float32,
        svg01: Uint32,
        svg23: Uint32,
        svu01: Uint32,
        svu23: Uint32,
        sd01: Uint32,
        sd23: Uint32,
        sg0: cutlass.Float32,
        sg1: cutlass.Float32,
        sg2: cutlass.Float32,
        sg3: cutlass.Float32,
        sg4: cutlass.Float32,
    ):
        gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = _had128_quad_pair_branchless(
            g0, g1, g2, g3, u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4
        )
        svg0, svg1 = f16x2_to_f32x2(svg01)
        svg2, svg3 = f16x2_to_f32x2(svg23)
        svu0, svu1 = f16x2_to_f32x2(svu01)
        svu2, svu3 = f16x2_to_f32x2(svu23)
        sd0, sd1 = f16x2_to_f32x2(sd01)
        sd2, sd3 = f16x2_to_f32x2(sd23)

        lim = cutlass.Float32(self.swiglu_limit)
        nlim = cutlass.Float32(-self.swiglu_limit)
        ig0 = gh0 * svg0
        iu0 = uh0 * svu0
        if ig0 > lim:
            ig0 = lim
        if iu0 > lim:
            iu0 = lim
        if iu0 < nlim:
            iu0 = nlim
        ig1 = gh1 * svg1
        iu1 = uh1 * svu1
        if ig1 > lim:
            ig1 = lim
        if iu1 > lim:
            iu1 = lim
        if iu1 < nlim:
            iu1 = nlim
        ig2 = gh2 * svg2
        iu2 = uh2 * svu2
        if ig2 > lim:
            ig2 = lim
        if iu2 > lim:
            iu2 = lim
        if iu2 < nlim:
            iu2 = nlim
        ig3 = gh3 * svg3
        iu3 = uh3 * svu3
        if ig3 > lim:
            ig3 = lim
        if iu3 > lim:
            iu3 = lim
        if iu3 < nlim:
            iu3 = nlim

        one = cutlass.Float32(1.0)
        a0 = (ig0 / (one + cute.math.exp(-ig0, fastmath=False))) * iu0 * sd0
        a1 = (ig1 / (one + cute.math.exp(-ig1, fastmath=False))) * iu1 * sd1
        a2 = (ig2 / (one + cute.math.exp(-ig2, fastmath=False))) * iu2 * sd2
        a3 = (ig3 / (one + cute.math.exp(-ig3, fastmath=False))) * iu3 * sd3

        o0, o1, o2, o3 = _had128_quad_branchless(
            a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
        )
        return pack_f32x2_to_f16x2(o0, o1), pack_f32x2_to_f16x2(o2, o3)

    @cute.jit
    def _run_fused_act_block(
        self,
        fc1_base: Int64,
        fc1_split_stride_bytes: Int64,
        activated_base: Int64,
        act_row_sum_base: Int64,
        intermediate_rotations: cute.Tensor,
        combined_expert: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        warp_id: Int32,
        lane: Int32,
    ):
        """Fused Split-K partial fold (exact ks=0..split_k-1 FP32 order) + H128 + SwiGLU + H128."""
        nblk = Int32(self.intermediate_size // 128)
        total_units = valid_rows * nblk
        isz = Int64(self.intermediate_size)
        exp_rot_base = Int64(combined_expert) * Int64(3 * self.intermediate_size)
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        u = warp_id
        while u < total_units:
            r = u // nblk
            blk = u - r * nblk
            route = cute.arch.shuffle_sync(route_lane, r)
            col0 = blk * Int32(128) + lane * Int32(4)
            g_off = Int64(route) * Int64(2 * self.intermediate_size) + Int64(col0)
            u_off = g_off + isz
            s_off = exp_rot_base + Int64(col0)

            g_addr0 = fc1_base + g_off * Int64(2)
            u_addr0 = fc1_base + u_off * Int64(2)
            gp01, gp23 = _ld_global_cg_v2_u32(g_addr0)
            up01, up23 = _ld_global_cg_v2_u32(u_addr0)
            g0, g1 = f16x2_to_f32x2(gp01)
            g2, g3 = f16x2_to_f32x2(gp23)
            u0, u1 = f16x2_to_f32x2(up01)
            u2, u3 = f16x2_to_f32x2(up23)

            for ks in cutlass.range_constexpr(1, self.fc1_split_k):
                ks_off = Int64(ks) * fc1_split_stride_bytes
                gp01_k, gp23_k = _ld_global_cg_v2_u32(g_addr0 + ks_off)
                up01_k, up23_k = _ld_global_cg_v2_u32(u_addr0 + ks_off)
                gk0, gk1 = f16x2_to_f32x2(gp01_k)
                gk2, gk3 = f16x2_to_f32x2(gp23_k)
                uk0, uk1 = f16x2_to_f32x2(up01_k)
                uk2, uk3 = f16x2_to_f32x2(up23_k)
                g0 += gk0
                g1 += gk1
                g2 += gk2
                g3 += gk3
                u0 += uk0
                u1 += uk1
                u2 += uk2
                u3 += uk3

            svg01, svg23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off)
            )
            svu01, svu23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off + isz)
            )
            sd01, sd23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off + isz + isz)
            )

            p01, p23 = self._activate_h128_quad_f32(
                g0, g1, g2, g3, u0, u1, u2, u3,
                svg01, svg23, svu01, svu23, sd01, sd23,
                sg0, sg1, sg2, sg3, sg4,
            )
            out_off = Int64(route) * isz + Int64(col0)
            st_global_v2_u32(activated_base + out_off * Int64(2), p01, p23)
            if cutlass.const_expr(self.zero_hfma2):
                af0, af1 = f16x2_to_f32x2(p01)
                af2, af3 = f16x2_to_f32x2(p23)
                asum = (af0 + af1) + (af2 + af3)
                for d in cutlass.range_constexpr(5):
                    asum = asum + cute.arch.shuffle_sync_bfly(asum, offset=(1 << d))
                if lane == Int32(0):
                    _st_shared_f32(smem_base + u * Int32(4), asum)
            u += Int32(4)

        if cutlass.const_expr(self.zero_hfma2):
            cute.arch.sync_threads()
            r_idx = warp_id
            while r_idx < valid_rows:
                route_r = cute.arch.shuffle_sync(route_lane, r_idx)
                vs = cutlass.Float32(0.0)
                if lane < nblk:
                    vs = _ld_shared_f32(smem_base + (r_idx * nblk + lane) * Int32(4))
                for d in cutlass.range_constexpr(5):
                    vs = vs + cute.arch.shuffle_sync_bfly(vs, offset=(1 << d))
                if lane == Int32(0):
                    _st_global_f32(act_row_sum_base + Int64(route_r) * Int64(4), vs)
                r_idx += Int32(4)

    @cute.jit
    def _run_inline_topk_sum(
        self,
        fc2_base: Int64,
        output_base: Int64,
        topk_weights: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        down_svh: cute.Tensor,
        ws_fc2_done_addr: Int64,
        actual_blocks: Int32,
        sum_cta_idx: Int32,
        total_experts: Int32,
        route_num_experts: Int32,
        active_m: Int32,
        tid: Int32,
        warp_id: Int32,
        lane: Int32,
        fc2_policy: Uint64,
    ):
        nblk = Int32(self.hidden_size // 128)
        total_units = active_m * nblk
        unit = sum_cta_idx * Int32(4) + warp_id

        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        in_bounds = (unit < total_units).to(Int32)
        token = Int32(0)
        blk = Int32(0)
        col0 = Int32(0)
        my_valid = Int32(0)
        my_expert = Int32(0)
        my_weight = cutlass.Float32(0.0)
        if in_bounds != Int32(0):
            token = unit // nblk
            blk = unit - token * nblk
            col0 = blk * Int32(128) + lane * Int32(4)
            if lane < Int32(self.top_k):
                row_l = Int64(token) * Int64(self.top_k) + Int64(lane)
                raw_e = raw_topk_ids[row_l].to(Int32)
                in_map = (raw_e >= Int32(0) and raw_e < route_num_experts).to(Int32)
                safe_raw = cutlass.select_(in_map != Int32(0), raw_e, Int32(0))
                ex = _ld_global_nc_i32_pred(
                    get_ptr_as_int64(global_to_combined, Int64(safe_raw)),
                    in_map,
                )
                if in_map == Int32(0):
                    ex = Int32(-1)
                if ex >= Int32(0) and ex < total_experts:
                    my_valid = Int32(1)
                    my_expert = ex
                    my_weight = topk_weights[row_l].to(cutlass.Float32)

        valid_mask = _vote_ballot_u32(my_valid)

        sp01_pre = []
        sp23_pre = []
        for r in cutlass.range_constexpr(self.top_k):
            v_r = Int32((valid_mask >> Uint32(r)) & Uint32(1))
            ex_r = cute.arch.shuffle_sync(my_expert, Int32(r))
            s_r = Int64(ex_r) * Int64(self.hidden_size) + Int64(col0)
            sp01_r, sp23_r = _ld_global_nc_v2_u32_pred(
                get_ptr_as_int64(down_svh, s_r), v_r
            )
            sp01_pre.append(sp01_r)
            sp23_pre.append(sp23_r)

        if tid == Int32(0):
            done_b = _ld_global_acquire_gpu_i32(ws_fc2_done_addr)
            while done_b < actual_blocks:
                if cutlass.const_expr(self.wait_nanosleep > 0):
                    _nanosleep(Int32(self.wait_nanosleep))
                done_b = _ld_global_acquire_gpu_i32(ws_fc2_done_addr)
        cute.arch.sync_threads()

        if in_bounds != Int32(0):
            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            acc2 = cutlass.Float32(0.0)
            acc3 = cutlass.Float32(0.0)
            base_row0 = Int64(token) * Int64(self.top_k * self.hidden_size) + Int64(col0)
            groups = [(start, min(start + 4, self.top_k)) for start in range(0, self.top_k, 4)]

            def _fetch_fc2_grp(start_r: int, stop_r: int):
                p01_q = []
                p23_q = []
                for r in cutlass.range_constexpr(start_r, stop_r):
                    v_r = Int32((valid_mask >> Uint32(r)) & Uint32(1))
                    row_r = base_row0 + Int64(r * self.hidden_size)
                    p01_r, p23_r = _ld_global_l1na_v2_u32_l2hint_pred(
                        fc2_base + row_r * Int64(2), v_r, fc2_policy
                    )
                    p01_q.append(p01_r)
                    p23_q.append(p23_r)
                return p01_q, p23_q

            p01_cur, p23_cur = _fetch_fc2_grp(groups[0][0], groups[0][1])
            for g_idx in cutlass.range_constexpr(len(groups)):
                g_start, g_stop = groups[g_idx]
                if cutlass.const_expr(g_idx + 1 < len(groups)):
                    p01_nxt, p23_nxt = _fetch_fc2_grp(
                        groups[g_idx + 1][0], groups[g_idx + 1][1]
                    )
                for k in cutlass.range_constexpr(g_stop - g_start):
                    r = g_start + k
                    w_r = cute.arch.shuffle_sync(my_weight, Int32(r))
                    v0, v1 = f16x2_to_f32x2(p01_cur[k])
                    v2, v3 = f16x2_to_f32x2(p23_cur[k])
                    h0, h1, h2, h3 = _had128_quad_branchless(
                        v0, v1, v2, v3, sg0, sg1, sg2, sg3, sg4
                    )
                    s0, s1 = f16x2_to_f32x2(sp01_pre[r])
                    s2, s3 = f16x2_to_f32x2(sp23_pre[r])
                    acc0 += h0 * s0 * w_r
                    acc1 += h1 * s1 * w_r
                    acc2 += h2 * s2 * w_r
                    acc3 += h3 * s3 * w_r
                if cutlass.const_expr(g_idx + 1 < len(groups)):
                    p01_cur = p01_nxt
                    p23_cur = p23_nxt

            out_elem = Int64(token) * Int64(self.hidden_size) + Int64(col0)
            if cutlass.const_expr(self.output_bf16):
                st_global_v2_u32_l2hint(
                    output_base + out_elem * Int64(2),
                    _pack_f32x2_to_bf16x2_exact(acc0, acc1),
                    _pack_f32x2_to_bf16x2_exact(acc2, acc3),
                    fc2_policy,
                )
            else:
                _st_global_v4_f32_l2hint(
                    output_base + out_elem * Int64(4),
                    acc0, acc1, acc2, acc3,
                    fc2_policy,
                )

    @cute.jit
    def _epilogue_store_disjoint(
        self,
        tile_n: cutlass.Constexpr[int],
        row_base: cutlass.Constexpr[int],
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        acc,
        global_scale_f32: cutlass.Float32,
        row_sum_base: Int64,
        output_n_tile: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
    ):
        if cutlass.const_expr(self.overlap_epilogue and row_base == 0):
            cute.arch.sync_threads()
        fold_base = smem_base + Int32(self.fold_off)
        row0 = (lane & Int32(3)) << Int32(1)
        row1 = row0 + Int32(1)
        col_lo0 = lane >> Int32(2)
        col_hi0 = col_lo0 + Int32(8)

        scale_eff = (
            cutlass.Float32(6.9296875) * global_scale_f32
            if cutlass.const_expr(self.zero_hfma2)
            else global_scale_f32
        )

        if cutlass.const_expr(tile_n == 32):
            if warp_row == Int32(1):
                f_addr = fold_base + (w_n * Int32(32) + lane) * Int32(16)
                st_shared_v4_f32(f_addr, acc[0][0], acc[1][0], acc[2][0], acc[3][0])
            cute.arch.sync_threads()
            if warp_row == Int32(0):
                rb0 = cutlass.Float32(0.0)
                rb1 = cutlass.Float32(0.0)
                if cutlass.const_expr(self.zero_hfma2):
                    kbias_gs = cutlass.Float32(-10.3828125) * global_scale_f32
                    r_in = (
                        lane >= Int32(row_base)
                        and lane < valid_rows
                        and lane < Int32(row_base + 8)
                    ).to(Int32)
                    rs_l = _ld_global_cg_f32_pred(
                        row_sum_base + Int64(route_lane) * Int64(4), r_in
                    )
                    rb0 = cute.arch.shuffle_sync(rs_l, row0 + Int32(row_base)) * kbias_gs
                    rb1 = cute.arch.shuffle_sync(rs_l, row1 + Int32(row_base)) * kbias_gs
                f_addr = fold_base + (w_n * Int32(32) + lane) * Int32(16)
                f0, f1, f2, f3 = ld_shared_v4_f32(f_addr)
                cute.arch.sync_warp()
                half_out_base = fold_base + w_n * Int32(512)
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(24) + col_lo0) * Int32(2),
                    (acc[0][0] + f0) * scale_eff + rb0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(24) + col_lo0) * Int32(2),
                    (acc[1][0] + f1) * scale_eff + rb1,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(24) + col_hi0) * Int32(2),
                    (acc[2][0] + f2) * scale_eff + rb0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(24) + col_hi0) * Int32(2),
                    (acc[3][0] + f3) * scale_eff + rb1,
                )
                cute.arch.sync_warp()
                row = lane >> Int32(1)
                c8 = lane & Int32(1)
                route_idx = cute.arch.shuffle_sync(route_lane, row + Int32(row_base))
                if lane < Int32(16) and row + Int32(row_base) < valid_rows:
                    q0, q1, q2, q3 = ld_shared_v4_u32(
                        half_out_base + row * Int32(48) + c8 * Int32(16)
                    )
                    out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                        output_n_tile * Int32(32) + w_n * Int32(16) + c8 * Int32(8)
                    )
                    st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
        else:
            if warp_row == Int32(1):
                for jj in cutlass.range_constexpr(2):
                    f_addr = (
                        fold_base
                        + ((w_n * Int32(2) + Int32(jj)) * Int32(32) + lane) * Int32(16)
                    )
                    st_shared_v4_f32(
                        f_addr,
                        acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    )
            cute.arch.sync_threads()
            if warp_row == Int32(0):
                rb0 = cutlass.Float32(0.0)
                rb1 = cutlass.Float32(0.0)
                if cutlass.const_expr(self.zero_hfma2):
                    kbias_gs = cutlass.Float32(-10.3828125) * global_scale_f32
                    r_in = (
                        lane >= Int32(row_base)
                        and lane < valid_rows
                        and lane < Int32(row_base + 8)
                    ).to(Int32)
                    rs_l = _ld_global_cg_f32_pred(
                        row_sum_base + Int64(route_lane) * Int64(4), r_in
                    )
                    rb0 = cute.arch.shuffle_sync(rs_l, row0 + Int32(row_base)) * kbias_gs
                    rb1 = cute.arch.shuffle_sync(rs_l, row1 + Int32(row_base)) * kbias_gs
                f_addr0 = fold_base + (w_n * Int32(64) + lane) * Int32(16)
                f_addr1 = f_addr0 + Int32(512)
                f0_0, f0_1, f0_2, f0_3 = ld_shared_v4_f32(f_addr0)
                f1_0, f1_1, f1_2, f1_3 = ld_shared_v4_f32(f_addr1)
                cute.arch.sync_warp()
                half_out_base = fold_base + w_n * Int32(1024)
                col_lo1 = col_lo0 + Int32(16)
                col_hi1 = col_lo0 + Int32(24)
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_lo0) * Int32(2),
                    (acc[0][0] + f0_0) * scale_eff + rb0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_lo0) * Int32(2),
                    (acc[1][0] + f0_1) * scale_eff + rb1,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_hi0) * Int32(2),
                    (acc[2][0] + f0_2) * scale_eff + rb0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_hi0) * Int32(2),
                    (acc[3][0] + f0_3) * scale_eff + rb1,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_lo1) * Int32(2),
                    (acc[4][0] + f1_0) * scale_eff + rb0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_lo1) * Int32(2),
                    (acc[5][0] + f1_1) * scale_eff + rb1,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_hi1) * Int32(2),
                    (acc[6][0] + f1_2) * scale_eff + rb0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_hi1) * Int32(2),
                    (acc[7][0] + f1_3) * scale_eff + rb1,
                )
                cute.arch.sync_warp()
                row = lane >> Int32(2)
                c8 = lane & Int32(3)
                route_idx = cute.arch.shuffle_sync(route_lane, row + Int32(row_base))
                if row + Int32(row_base) < valid_rows:
                    q0, q1, q2, q3 = ld_shared_v4_u32(
                        half_out_base + row * Int32(80) + c8 * Int32(16)
                    )
                    out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                        output_n_tile * Int32(64) + w_n * Int32(32) + c8 * Int32(8)
                    )
                    st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)

    @cute.jit
    def _run_gemm_chunk_g1(
        self,
        tile_n: cutlass.Constexpr[int],
        bits: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        global_scale_f32: cutlass.Float32,
        row_sum_base: Int64,
        output_n_tile_start: Int32,
        n_chunk: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        c_route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        g0_off, g1_off, s2, s2_a, s2_b = _mul1_lane_geom(bits, lane)
        b_base_addr, b_offs, b_valids = self._hoist_b_slab_offsets(
            bits, tile_n, b_tensor_base, b_tile_base_u32, b_k16_stride_u32, tid
        )
        cta_n_blocks = tile_n // 16
        n_frags = cta_n_blocks // 2
        tile_u32 = trellis_tile_u32(bits)
        b_stage_bytes = _b_stage_bytes_mul1(tile_n, bits)
        pref = stages - 1
        pow2_stages = (stages & (stages - 1)) == 0
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)

        a_base = smem_base + Int32(self.a_off)
        zero16_addr = smem_base + Int32(self.zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_rd_mask = Int32(0)
        a_stage_stride = Int32(0)
        a_sub_stride = Int32(0)
        if r_ldm < valid_rows:
            a_rd_base0 = a_base + (((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4))
            a_rd_base1 = a_base + (((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4))
            a_rd_mask = Int32(-1)
            a_stage_stride = Int32(_A_SLAB_BYTES)
            a_sub_stride = Int32(128)

        row0 = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row0)
        a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
        a_valid0 = (row0 < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        if cutlass.const_expr(self.single_tile):
            # Lean compile-time n_chunk == 1 K-loop: split steady-state + drain (zero branches in steady loop).
            in_flight = k_slabs
            if in_flight > Int32(pref):
                in_flight = Int32(pref)

            if wait_dep != Int32(0):
                for p in cutlass.range_constexpr(pref):
                    if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                        self._fetch_b_slab(
                            bits, tile_n, smem_base + Int32(p * b_stage_bytes),
                            b_base_addr + Int64(p) * b_slab_step_bytes,
                            b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                        )
                cute.arch.cp_async_commit_group()

                if tid == Int32(0):
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                    while (st_v & dep_mask) != dep_val:
                        if cutlass.const_expr(self.wait_nanosleep > 0):
                            _nanosleep(Int32(self.wait_nanosleep))
                        st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                cute.arch.sync_threads()

                if cutlass.const_expr(not self.in_kernel_sum):
                    if signal_pdl != Int32(0):
                        cute.arch.griddepcontrol_launch_dependents()

                for p in cutlass.range_constexpr(pref):
                    if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                        self._fetch_a_slab(
                            a_base + Int32(p * _A_SLAB_BYTES),
                            a_row_base0, a_swz_off0, a_valid0, Int32(p),
                        )
                        cute.arch.cp_async_commit_group()
                _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
                cute.arch.sync_threads()
            else:
                if cutlass.const_expr(not self.in_kernel_sum):
                    if signal_pdl != Int32(0):
                        cute.arch.griddepcontrol_launch_dependents()
                for p in cutlass.range_constexpr(pref):
                    if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                        self._fetch_b_slab(
                            bits, tile_n, smem_base + Int32(p * b_stage_bytes),
                            b_base_addr + Int64(p) * b_slab_step_bytes,
                            b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                        )
                        self._fetch_a_slab(
                            a_base + Int32(p * _A_SLAB_BYTES),
                            a_row_base0, a_swz_off0, a_valid0, Int32(p),
                        )
                        cute.arch.cp_async_commit_group()
                _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
                cute.arch.sync_threads()

            acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc[idx].fill(0.0)

            b_ring_bytes = Int32(stages * b_stage_bytes)
            a_ring_bytes = Int32(stages * _A_SLAB_BYTES)
            rd_b_off = Int32(0)
            wr_b_off = Int32(pref * b_stage_bytes)
            rd_a_off = Int32(0)
            wr_a_off = Int32(pref * _A_SLAB_BYTES)
            b_next_addr = b_base_addr + Int64(pref) * b_slab_step_bytes
            a_next_addr = a_row_base0 + Int64(pref * 256)
            steady_end = k_slabs - Int32(pref)
            s = Int32(0)
            while s < steady_end:
                self._fetch_b_slab(
                    bits, tile_n, smem_base + wr_b_off,
                    b_next_addr,
                    b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                )
                cp_async4_shared_global_pred(
                    a_base + wr_a_off + a_swz_off0,
                    a_next_addr,
                    a_valid0,
                )
                cute.arch.cp_async_commit_group()
                b_next_addr += b_slab_step_bytes
                a_next_addr += Int64(256)
                wr_b_off += Int32(b_stage_bytes)
                if wr_b_off == b_ring_bytes:
                    wr_b_off = Int32(0)
                wr_a_off += Int32(_A_SLAB_BYTES)
                if wr_a_off == a_ring_bytes:
                    wr_a_off = Int32(0)

                a_stage_off = rd_a_off & a_rd_mask
                _consume_slab_mul1(
                    bits, tile_n, n_frags, self.zero_hfma2, self.opt_extract,
                    smem_base + rd_b_off,
                    a_rd_base0 + a_stage_off,
                    a_rd_base1 + a_stage_off,
                    a_sub_stride,
                    warp_row, w_n, g0_off, g1_off, s2, s2_a, s2_b, acc,
                )

                rd_b_off += Int32(b_stage_bytes)
                if rd_b_off == b_ring_bytes:
                    rd_b_off = Int32(0)
                rd_a_off += Int32(_A_SLAB_BYTES)
                if rd_a_off == a_ring_bytes:
                    rd_a_off = Int32(0)

                cute.arch.cp_async_wait_group(pref - 1)
                cute.arch.sync_threads()
                s += Int32(1)

            while s < k_slabs:
                a_stage_off = rd_a_off & a_rd_mask
                _consume_slab_mul1(
                    bits, tile_n, n_frags, self.zero_hfma2, self.opt_extract,
                    smem_base + rd_b_off,
                    a_rd_base0 + a_stage_off,
                    a_rd_base1 + a_stage_off,
                    a_sub_stride,
                    warp_row, w_n, g0_off, g1_off, s2, s2_a, s2_b, acc,
                )
                rd_b_off += Int32(b_stage_bytes)
                if rd_b_off == b_ring_bytes:
                    rd_b_off = Int32(0)
                rd_a_off += Int32(_A_SLAB_BYTES)
                if rd_a_off == a_ring_bytes:
                    rd_a_off = Int32(0)
                if s + Int32(1) < k_slabs:
                    _cp_async_wait_rem(k_slabs - Int32(2) - s, pref - 1)
                    cute.arch.sync_threads()
                s += Int32(1)

            self._epilogue_store_disjoint(
                tile_n, 0, c_tensor_base, c_stride_elem, acc,
                global_scale_f32, row_sum_base,
                output_n_tile_start,
                c_route_lane, valid_rows, smem_base, warp_row, w_n, lane,
            )
            return

        b_tile_step_bytes = Int64(cta_n_blocks * tile_u32) * Int64(4)
        total_steps = n_chunk * k_slabs
        pin_a = (k_slabs <= Int32(self.a_stages)).to(Int32)

        p_c_cur = Int32(0)
        p_s_cur = Int32(0)
        p_cs = []
        p_ss = []
        for _p in cutlass.range_constexpr(pref):
            p_cs.append(p_c_cur)
            p_ss.append(p_s_cur)
            p_s_cur = p_s_cur + Int32(1)
            if p_s_cur == k_slabs:
                p_s_cur = Int32(0)
                p_c_cur = p_c_cur + Int32(1)
        next_c = p_c_cur
        next_s = p_s_cur

        in_flight = total_steps
        if in_flight > Int32(pref):
            in_flight = Int32(pref)

        if wait_dep != Int32(0):
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    b_addr_p = (
                        b_base_addr
                        + Int64(p_cs[p]) * b_tile_step_bytes
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    self._fetch_b_slab(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes), b_addr_p,
                        b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            if cutlass.const_expr(not self.in_kernel_sum):
                if signal_pdl != Int32(0):
                    cute.arch.griddepcontrol_launch_dependents()

            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    if cutlass.const_expr(p == 0) or pin_a == Int32(0) or p_cs[p] == Int32(0):
                        a_dst_p = p_ss[p] if cutlass.const_expr(p == 0) else cutlass.select_(pin_a != Int32(0), p_ss[p], Int32(p))
                        self._fetch_a_slab(
                            a_base + a_dst_p * Int32(_A_SLAB_BYTES),
                            a_row_base0, a_swz_off0, a_valid0, p_ss[p],
                        )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            if cutlass.const_expr(not self.in_kernel_sum):
                if signal_pdl != Int32(0):
                    cute.arch.griddepcontrol_launch_dependents()
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    b_addr_p = (
                        b_base_addr
                        + Int64(p_cs[p]) * b_tile_step_bytes
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    self._fetch_b_slab(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes), b_addr_p,
                        b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                    )
                    if cutlass.const_expr(p == 0) or pin_a == Int32(0) or p_cs[p] == Int32(0):
                        a_dst_p = Int32(0) if cutlass.const_expr(p == 0) else cutlass.select_(pin_a != Int32(0), p_ss[p], Int32(p))
                        self._fetch_a_slab(
                            a_base + a_dst_p * Int32(_A_SLAB_BYTES),
                            a_row_base0, a_swz_off0, a_valid0, p_ss[p],
                        )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        b_stage = Int32(0)
        g = Int32(0)
        next_g = Int32(pref)
        acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]

        c_idx = Int32(0)
        s = Int32(0)
        while c_idx < n_chunk:
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc[idx].fill(0.0)
            s = Int32(0)
            while s < k_slabs:
                if cutlass.const_expr(pow2_stages):
                    wr_b_stage = (b_stage + Int32(pref)) & Int32(stages - 1)
                else:
                    wr_b_stage = b_stage + Int32(pref)
                    if wr_b_stage >= Int32(stages):
                        wr_b_stage -= Int32(stages)

                if next_g < total_steps:
                    b_addr_n = (
                        b_base_addr
                        + Int64(next_c) * b_tile_step_bytes
                        + Int64(next_s) * b_slab_step_bytes
                    )
                    self._fetch_b_slab(
                        bits, tile_n, smem_base + wr_b_stage * Int32(b_stage_bytes), b_addr_n,
                        b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                    )
                    if pin_a == Int32(0) or next_c == Int32(0):
                        wr_a_stage = cutlass.select_(pin_a != Int32(0), next_s, wr_b_stage)
                        self._fetch_a_slab(
                            a_base + wr_a_stage * Int32(_A_SLAB_BYTES),
                            a_row_base0, a_swz_off0, a_valid0, next_s,
                        )
                    cute.arch.cp_async_commit_group()
                    next_g += Int32(1)
                    next_s += Int32(1)
                    if next_s == k_slabs:
                        next_s = Int32(0)
                        next_c += Int32(1)

                a_st = cutlass.select_(pin_a != Int32(0), s, b_stage)
                a_stage_off = a_st * a_stage_stride
                _consume_slab_mul1(
                    bits, tile_n, n_frags, self.zero_hfma2, self.opt_extract,
                    smem_base + b_stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off,
                    a_rd_base1 + a_stage_off,
                    a_sub_stride,
                    warp_row, w_n, g0_off, g1_off, s2, s2_a, s2_b, acc,
                )

                if cutlass.const_expr(pow2_stages):
                    b_stage = (b_stage + Int32(1)) & Int32(stages - 1)
                else:
                    b_stage += Int32(1)
                    if b_stage == Int32(stages):
                        b_stage = Int32(0)

                rem_after = total_steps - Int32(2) - g
                if s + Int32(1) < k_slabs:
                    _cp_async_wait_rem(rem_after, pref - 1)
                    cute.arch.sync_threads()
                else:
                    self._epilogue_store_disjoint(
                        tile_n, 0, c_tensor_base, c_stride_elem, acc,
                        global_scale_f32, row_sum_base,
                        output_n_tile_start + c_idx,
                        c_route_lane, valid_rows, smem_base, warp_row, w_n, lane,
                    )
                    if c_idx + Int32(1) < n_chunk:
                        _cp_async_wait_rem(rem_after, pref - 1)
                        cute.arch.sync_threads()

                g += Int32(1)
                s += Int32(1)
            c_idx += Int32(1)

    @cute.jit
    def _run_gemm_chunk_g2(
        self,
        tile_n: cutlass.Constexpr[int],
        bits: cutlass.Constexpr[int],
        g2_stages: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        global_scale_f32: cutlass.Float32,
        row_sum_base: Int64,
        output_n_tile_start: Int32,
        n_chunk: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        c_route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        g0_off, g1_off, s2, s2_a, s2_b = _mul1_lane_geom(bits, lane)
        b_base_addr, b_offs, b_valids = self._hoist_b_slab_offsets(
            bits, tile_n, b_tensor_base, b_tile_base_u32, b_k16_stride_u32, tid
        )
        cta_n_blocks = tile_n // 16
        n_frags = cta_n_blocks // 2
        tile_u32 = trellis_tile_u32(bits)
        b_stage_bytes = _b_stage_bytes_mul1(tile_n, bits)
        a_g2_stride = 2 * _A_SLAB_BYTES
        pref = g2_stages - 1
        pow2_stages = (g2_stages & (g2_stages - 1)) == 0
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)

        a_base = smem_base + Int32(self.a_off_g2)
        zero16_addr = smem_base + Int32(self.zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        swz0 = ((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4)
        swz1 = ((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4)

        a0_rd_base0 = a_base + swz0
        a0_rd_base1 = a_base + swz1
        a0_stage_stride = Int32(a_g2_stride)
        a0_sub_stride = Int32(128)

        a1_rd_base0 = zero16_addr
        a1_rd_base1 = zero16_addr
        a1_rd_mask = Int32(0)
        a1_stage_stride = Int32(0)
        a1_sub_stride = Int32(0)
        if r_ldm + Int32(8) < valid_rows:
            a1_rd_base0 = a_base + Int32(_A_SLAB_BYTES) + swz0
            a1_rd_base1 = a_base + Int32(_A_SLAB_BYTES) + swz1
            a1_rd_mask = Int32(-1)
            a1_stage_stride = Int32(a_g2_stride)
            a1_sub_stride = Int32(128)

        row0 = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row0)
        route1 = cute.arch.shuffle_sync(route_lane, row0 + Int32(8))
        a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
        a_valid1 = (row0 + Int32(8) < valid_rows).to(Int32)
        c0_bytes = Int64(c0_a << Int32(4))
        a_row_base0 = a_tensor_base + Int64(route0) * Int64(a_stride_bytes) + c0_bytes
        a_row_base1 = a_tensor_base + Int64(route1) * Int64(a_stride_bytes) + c0_bytes

        if cutlass.const_expr(self.single_tile):
            in_flight = k_slabs
            if in_flight > Int32(pref):
                in_flight = Int32(pref)

            if wait_dep != Int32(0):
                for p in cutlass.range_constexpr(pref):
                    if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                        self._fetch_b_slab(
                            bits, tile_n, smem_base + Int32(p * b_stage_bytes),
                            b_base_addr + Int64(p) * b_slab_step_bytes,
                            b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                        )
                cute.arch.cp_async_commit_group()

                if tid == Int32(0):
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                    while (st_v & dep_mask) != dep_val:
                        if cutlass.const_expr(self.wait_nanosleep > 0):
                            _nanosleep(Int32(self.wait_nanosleep))
                        st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                cute.arch.sync_threads()

                if cutlass.const_expr(not self.in_kernel_sum):
                    if signal_pdl != Int32(0):
                        cute.arch.griddepcontrol_launch_dependents()

                for p in cutlass.range_constexpr(pref):
                    if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                        self._fetch_a_slab_g2(
                            a_base + Int32(p * a_g2_stride),
                            a_row_base0, a_row_base1, a_swz_off0, a_valid1, Int32(p),
                        )
                        cute.arch.cp_async_commit_group()
                _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
                cute.arch.sync_threads()
            else:
                if cutlass.const_expr(not self.in_kernel_sum):
                    if signal_pdl != Int32(0):
                        cute.arch.griddepcontrol_launch_dependents()
                for p in cutlass.range_constexpr(pref):
                    if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                        self._fetch_b_slab(
                            bits, tile_n, smem_base + Int32(p * b_stage_bytes),
                            b_base_addr + Int64(p) * b_slab_step_bytes,
                            b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                        )
                        self._fetch_a_slab_g2(
                            a_base + Int32(p * a_g2_stride),
                            a_row_base0, a_row_base1, a_swz_off0, a_valid1, Int32(p),
                        )
                        cute.arch.cp_async_commit_group()
                _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
                cute.arch.sync_threads()

            acc0 = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
            acc1 = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc0[idx].fill(0.0)
                acc1[idx].fill(0.0)

            b_ring_bytes = Int32(g2_stages * b_stage_bytes)
            a_ring_bytes = Int32(g2_stages * a_g2_stride)
            rd_b_off = Int32(0)
            wr_b_off = Int32(pref * b_stage_bytes)
            rd_a_off = Int32(0)
            wr_a_off = Int32(pref * a_g2_stride)
            b_next_addr = b_base_addr + Int64(pref) * b_slab_step_bytes
            a0_next_addr = a_row_base0 + Int64(pref * 256)
            a1_next_addr = a_row_base1 + Int64(pref * 256)
            steady_end = k_slabs - Int32(pref)
            s = Int32(0)
            while s < steady_end:
                self._fetch_b_slab(
                    bits, tile_n, smem_base + wr_b_off,
                    b_next_addr,
                    b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                )
                cp_async4_shared_global(
                    a_base + wr_a_off + a_swz_off0,
                    a0_next_addr,
                )
                cp_async4_shared_global_pred(
                    a_base + wr_a_off + Int32(_A_SLAB_BYTES) + a_swz_off0,
                    a1_next_addr,
                    a_valid1,
                )
                cute.arch.cp_async_commit_group()
                b_next_addr += b_slab_step_bytes
                a0_next_addr += Int64(256)
                a1_next_addr += Int64(256)
                wr_b_off += Int32(b_stage_bytes)
                if wr_b_off == b_ring_bytes:
                    wr_b_off = Int32(0)
                wr_a_off += Int32(a_g2_stride)
                if wr_a_off == a_ring_bytes:
                    wr_a_off = Int32(0)

                a1_off = rd_a_off & a1_rd_mask
                _consume_slab_mul1_g2(
                    bits, tile_n, n_frags, self.zero_hfma2, self.opt_extract,
                    smem_base + rd_b_off,
                    a0_rd_base0 + rd_a_off, a0_rd_base1 + rd_a_off, a0_sub_stride,
                    a1_rd_base0 + a1_off, a1_rd_base1 + a1_off, a1_sub_stride,
                    warp_row, w_n, g0_off, g1_off, s2, s2_a, s2_b, acc0, acc1,
                )

                rd_b_off += Int32(b_stage_bytes)
                if rd_b_off == b_ring_bytes:
                    rd_b_off = Int32(0)
                rd_a_off += Int32(a_g2_stride)
                if rd_a_off == a_ring_bytes:
                    rd_a_off = Int32(0)

                cute.arch.cp_async_wait_group(pref - 1)
                cute.arch.sync_threads()
                s += Int32(1)

            while s < k_slabs:
                a1_off = rd_a_off & a1_rd_mask
                _consume_slab_mul1_g2(
                    bits, tile_n, n_frags, self.zero_hfma2, self.opt_extract,
                    smem_base + rd_b_off,
                    a0_rd_base0 + rd_a_off, a0_rd_base1 + rd_a_off, a0_sub_stride,
                    a1_rd_base0 + a1_off, a1_rd_base1 + a1_off, a1_sub_stride,
                    warp_row, w_n, g0_off, g1_off, s2, s2_a, s2_b, acc0, acc1,
                )
                rd_b_off += Int32(b_stage_bytes)
                if rd_b_off == b_ring_bytes:
                    rd_b_off = Int32(0)
                rd_a_off += Int32(a_g2_stride)
                if rd_a_off == a_ring_bytes:
                    rd_a_off = Int32(0)
                if s + Int32(1) < k_slabs:
                    _cp_async_wait_rem(k_slabs - Int32(2) - s, pref - 1)
                    cute.arch.sync_threads()
                s += Int32(1)

            self._epilogue_store_disjoint(
                tile_n, 0, c_tensor_base, c_stride_elem, acc0,
                global_scale_f32, row_sum_base,
                output_n_tile_start,
                c_route_lane, valid_rows, smem_base, warp_row, w_n, lane,
            )
            cute.arch.sync_threads()
            self._epilogue_store_disjoint(
                tile_n, 8, c_tensor_base, c_stride_elem, acc1,
                global_scale_f32, row_sum_base,
                output_n_tile_start,
                c_route_lane, valid_rows, smem_base, warp_row, w_n, lane,
            )
            return

        b_tile_step_bytes = Int64(cta_n_blocks * tile_u32) * Int64(4)
        total_steps = n_chunk * k_slabs
        pin_a = (k_slabs <= Int32(g2_stages)).to(Int32)

        p_c_cur = Int32(0)
        p_s_cur = Int32(0)
        p_cs = []
        p_ss = []
        for _p in cutlass.range_constexpr(pref):
            p_cs.append(p_c_cur)
            p_ss.append(p_s_cur)
            p_s_cur = p_s_cur + Int32(1)
            if p_s_cur == k_slabs:
                p_s_cur = Int32(0)
                p_c_cur = p_c_cur + Int32(1)
        next_c = p_c_cur
        next_s = p_s_cur

        in_flight = total_steps
        if in_flight > Int32(pref):
            in_flight = Int32(pref)

        if wait_dep != Int32(0):
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    b_addr_p = (
                        b_base_addr
                        + Int64(p_cs[p]) * b_tile_step_bytes
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    self._fetch_b_slab(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes), b_addr_p,
                        b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            if cutlass.const_expr(not self.in_kernel_sum):
                if signal_pdl != Int32(0):
                    cute.arch.griddepcontrol_launch_dependents()

            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    if cutlass.const_expr(p == 0) or pin_a == Int32(0) or p_cs[p] == Int32(0):
                        a_dst_p = p_ss[p] if cutlass.const_expr(p == 0) else cutlass.select_(pin_a != Int32(0), p_ss[p], Int32(p))
                        self._fetch_a_slab_g2(
                            a_base + a_dst_p * Int32(a_g2_stride),
                            a_row_base0, a_row_base1, a_swz_off0, a_valid1, p_ss[p],
                        )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            if cutlass.const_expr(not self.in_kernel_sum):
                if signal_pdl != Int32(0):
                    cute.arch.griddepcontrol_launch_dependents()
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    b_addr_p = (
                        b_base_addr
                        + Int64(p_cs[p]) * b_tile_step_bytes
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    self._fetch_b_slab(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes), b_addr_p,
                        b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                    )
                    if cutlass.const_expr(p == 0) or pin_a == Int32(0) or p_cs[p] == Int32(0):
                        a_dst_p = Int32(0) if cutlass.const_expr(p == 0) else cutlass.select_(pin_a != Int32(0), p_ss[p], Int32(p))
                        self._fetch_a_slab_g2(
                            a_base + a_dst_p * Int32(a_g2_stride),
                            a_row_base0, a_row_base1, a_swz_off0, a_valid1, p_ss[p],
                        )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        b_stage = Int32(0)
        g = Int32(0)
        next_g = Int32(pref)
        acc0 = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
        acc1 = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]

        c_idx = Int32(0)
        s = Int32(0)
        while c_idx < n_chunk:
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc0[idx].fill(0.0)
                acc1[idx].fill(0.0)
            s = Int32(0)
            while s < k_slabs:
                if cutlass.const_expr(pow2_stages):
                    wr_b_stage = (b_stage + Int32(pref)) & Int32(g2_stages - 1)
                else:
                    wr_b_stage = b_stage + Int32(pref)
                    if wr_b_stage >= Int32(g2_stages):
                        wr_b_stage -= Int32(g2_stages)

                if next_g < total_steps:
                    b_addr_n = (
                        b_base_addr
                        + Int64(next_c) * b_tile_step_bytes
                        + Int64(next_s) * b_slab_step_bytes
                    )
                    self._fetch_b_slab(
                        bits, tile_n, smem_base + wr_b_stage * Int32(b_stage_bytes), b_addr_n,
                        b_offs, b_valids, tid, use_evict_first, b_l2_policy,
                    )
                    if pin_a == Int32(0) or next_c == Int32(0):
                        wr_a_stage = cutlass.select_(pin_a != Int32(0), next_s, wr_b_stage)
                        self._fetch_a_slab_g2(
                            a_base + wr_a_stage * Int32(a_g2_stride),
                            a_row_base0, a_row_base1, a_swz_off0, a_valid1, next_s,
                        )
                    cute.arch.cp_async_commit_group()
                    next_g += Int32(1)
                    next_s += Int32(1)
                    if next_s == k_slabs:
                        next_s = Int32(0)
                        next_c += Int32(1)

                a_st = cutlass.select_(pin_a != Int32(0), s, b_stage)
                a0_off = a_st * a0_stage_stride
                a1_off = a_st * a1_stage_stride
                _consume_slab_mul1_g2(
                    bits, tile_n, n_frags, self.zero_hfma2, self.opt_extract,
                    smem_base + b_stage * Int32(b_stage_bytes),
                    a0_rd_base0 + a0_off, a0_rd_base1 + a0_off, a0_sub_stride,
                    a1_rd_base0 + a1_off, a1_rd_base1 + a1_off, a1_sub_stride,
                    warp_row, w_n, g0_off, g1_off, s2, s2_a, s2_b, acc0, acc1,
                )

                if cutlass.const_expr(pow2_stages):
                    b_stage = (b_stage + Int32(1)) & Int32(g2_stages - 1)
                else:
                    b_stage += Int32(1)
                    if b_stage == Int32(g2_stages):
                        b_stage = Int32(0)

                rem_after = total_steps - Int32(2) - g
                if s + Int32(1) < k_slabs:
                    _cp_async_wait_rem(rem_after, pref - 1)
                    cute.arch.sync_threads()
                else:
                    self._epilogue_store_disjoint(
                        tile_n, 0, c_tensor_base, c_stride_elem, acc0,
                        global_scale_f32, row_sum_base,
                        output_n_tile_start + c_idx,
                        c_route_lane, valid_rows, smem_base, warp_row, w_n, lane,
                    )
                    cute.arch.sync_threads()
                    self._epilogue_store_disjoint(
                        tile_n, 8, c_tensor_base, c_stride_elem, acc1,
                        global_scale_f32, row_sum_base,
                        output_n_tile_start + c_idx,
                        c_route_lane, valid_rows, smem_base, warp_row, w_n, lane,
                    )
                    if c_idx + Int32(1) < n_chunk:
                        _cp_async_wait_rem(rem_after, pref - 1)
                        cute.arch.sync_threads()

                g += Int32(1)
                s += Int32(1)
            c_idx += Int32(1)

    @cute.jit
    def _run_gemm_chunk(
        self,
        tile_n: cutlass.Constexpr[int],
        bits: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        global_scale_f32: cutlass.Float32,
        row_sum_base: Int64,
        output_n_tile_start: Int32,
        n_chunk: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        c_route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        if cutlass.const_expr(self.block_m == 16):
            if valid_rows <= Int32(8):
                self._run_gemm_chunk_g1(
                    tile_n, bits, stages, a_stride_bytes, c_tensor_base, c_stride_elem,
                    global_scale_f32, row_sum_base,
                    output_n_tile_start, n_chunk, a_tensor_base,
                    b_tensor_base, b_tile_base_u32, b_k16_stride_u32, k_slabs,
                    route_lane, c_route_lane, valid_rows, smem_base, tid, warp_row, w_n, lane,
                    use_evict_first, b_l2_policy,
                    wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
                )
            else:
                g2_stages = min(stages, self.g2_stages_cap)
                self._run_gemm_chunk_g2(
                    tile_n, bits, g2_stages, a_stride_bytes, c_tensor_base, c_stride_elem,
                    global_scale_f32, row_sum_base,
                    output_n_tile_start, n_chunk, a_tensor_base,
                    b_tensor_base, b_tile_base_u32, b_k16_stride_u32, k_slabs,
                    route_lane, c_route_lane, valid_rows, smem_base, tid, warp_row, w_n, lane,
                    use_evict_first, b_l2_policy,
                    wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
                )
        else:
            self._run_gemm_chunk_g1(
                tile_n, bits, stages, a_stride_bytes, c_tensor_base, c_stride_elem,
                global_scale_f32, row_sum_base,
                output_n_tile_start, n_chunk, a_tensor_base,
                b_tensor_base, b_tile_base_u32, b_k16_stride_u32, k_slabs,
                route_lane, c_route_lane, valid_rows, smem_base, tid, warp_row, w_n, lane,
                use_evict_first, b_l2_policy,
                wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
            )

    @cute.jit
    def _inline_route_pack(
        self,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        ws_base: Int64,
        smem_base: Int32,
        tid: Int32,
        warp_id: Int32,
        lane: Int32,
        live_routes: Int32,
        route_num_experts: Int32,
        total_experts: Int32,
    ):
        bm_shift = 4 if self.block_m == 16 else 3
        bm_mask = self.block_m - 1

        # Fast 1-warp register route-pack for live_routes <= 32 (m <= 5, zero SMEM scan).
        done_fast = Int32(0)
        if live_routes <= Int32(32):
            fast_ok = Int32(0)
            if warp_id == Int32(0):
                ex_w = Int32(-1)
                if lane < live_routes:
                    raw_w = raw_topk_ids[lane].to(Int32)
                    if raw_w >= Int32(0) and raw_w < route_num_experts:
                        e_w = global_to_combined[raw_w].to(Int32)
                        if e_w >= Int32(0) and e_w < total_experts:
                            ex_w = e_w
                val_mask = _vote_ballot_u32((ex_w >= Int32(0)).to(Int32))
                eq_mask = _match_any_sync_u32(ex_w) & val_mask
                cnt_w = _popc_u32(eq_mask) if ex_w >= Int32(0) else Int32(0)
                too_big = _vote_ballot_u32((cnt_w > Int32(self.block_m)).to(Int32))
                if too_big == Uint32(0):
                    fast_ok = Int32(1)
                    lower_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
                    rank_w = _popc_u32(eq_mask & lower_mask)
                    is_head = (ex_w >= Int32(0) and rank_w == Int32(0)).to(Int32)
                    head_mask = _vote_ballot_u32(is_head)
                    tot_blks = _popc_u32(head_mask)
                    has_g2_m = _vote_ballot_u32((cnt_w > Int32(8)).to(Int32))
                    has_g2_f = (has_g2_m != Uint32(0)).to(Int32)
                    my_blk_head = _popc_u32(head_mask & lower_mask)
                    head_lane = _ctz_u32(eq_mask) if ex_w >= Int32(0) else Int32(0)
                    my_blk = cute.arch.shuffle_sync(my_blk_head, head_lane)
                    if is_head != Int32(0):
                        block_expert_ids[my_blk] = ex_w | (cnt_w << Int32(16))
                    if ex_w >= Int32(0):
                        packed_route_indices[my_blk * Int32(self.block_m) + rank_w] = lane
                    if lane == Int32(0):
                        st_shared_i32(
                            smem_base + Int32(self.ctrl_off + 28),
                            (tot_blks + Int32(1)) | (has_g2_f << Int32(16)),
                        )
                if lane == Int32(0):
                    st_shared_i32(smem_base + Int32(self.ctrl_off + 24), fast_ok)
            cute.arch.sync_threads()
            done_fast = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 24))
            if done_fast != Int32(0):
                if tid == Int32(0):
                    _st_global_release_gpu_i32(
                        ws_base + Int64(_WS_ROUTE_READY * 4),
                        ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 28)),
                    )

        if done_fast == Int32(0):
            i = tid
            while i < total_experts:
                st_shared_i32(smem_base + i * Int32(4), Int32(0))
                i += Int32(128)
            cute.arch.sync_threads()

            ex0 = Int32(-1)
            ex1 = Int32(-1)
            ex2 = Int32(-1)
            r0 = tid
            if r0 < live_routes:
                raw0 = raw_topk_ids[r0].to(Int32)
                if raw0 >= Int32(0) and raw0 < route_num_experts:
                    e0 = global_to_combined[raw0].to(Int32)
                    if e0 >= Int32(0) and e0 < total_experts:
                        ex0 = e0
                        _atomic_add_shared_i32(smem_base + e0 * Int32(4), Int32(1))
            r1 = tid + Int32(128)
            if r1 < live_routes:
                raw1 = raw_topk_ids[r1].to(Int32)
                if raw1 >= Int32(0) and raw1 < route_num_experts:
                    e1 = global_to_combined[raw1].to(Int32)
                    if e1 >= Int32(0) and e1 < total_experts:
                        ex1 = e1
                        _atomic_add_shared_i32(smem_base + e1 * Int32(4), Int32(1))
            r2 = tid + Int32(256)
            if r2 < live_routes:
                raw2 = raw_topk_ids[r2].to(Int32)
                if raw2 >= Int32(0) and raw2 < route_num_experts:
                    e2 = global_to_combined[raw2].to(Int32)
                    if e2 >= Int32(0) and e2 < total_experts:
                        ex2 = e2
                        _atomic_add_shared_i32(smem_base + e2 * Int32(4), Int32(1))
            cute.arch.sync_threads()

            per_t = (total_experts + Int32(127)) >> Int32(7)
            e_start = tid * per_t
            e_end = e_start + per_t
            if e_end > total_experts:
                e_end = total_experts

            my_blks = Int32(0)
            e = e_start
            while e < e_end:
                c = ld_shared_i32_relaxed(smem_base + e * Int32(4))
                if c > Int32(0):
                    my_blks += (c + Int32(bm_mask)) >> Int32(bm_shift)
                e += Int32(1)

            val = my_blks
            for d in cutlass.range_constexpr(5):
                st = 1 << d
                up = cute.arch.shuffle_sync_up(val, offset=st)
                if lane >= Int32(st):
                    val += up
            scan_base = smem_base + Int32(2048 * 4)
            if lane == Int32(31):
                st_shared_i32(scan_base + warp_id * Int32(4), val)
            cute.arch.sync_threads()

            w0 = ld_shared_i32_relaxed(scan_base + Int32(0))
            w1 = ld_shared_i32_relaxed(scan_base + Int32(4))
            w2 = ld_shared_i32_relaxed(scan_base + Int32(8))
            w3 = ld_shared_i32_relaxed(scan_base + Int32(12))
            warp_base = Int32(0)
            if warp_id == Int32(1):
                warp_base = w0
            elif warp_id == Int32(2):
                warp_base = w0 + w1
            elif warp_id == Int32(3):
                warp_base = w0 + w1 + w2
            run_blk = warp_base + val - my_blks
            total_blocks = w0 + w1 + w2 + w3

            local_has_g2 = Int32(0)
            e = e_start
            while e < e_end:
                c = ld_shared_i32_relaxed(smem_base + e * Int32(4))
                if c > Int32(0):
                    nb = (c + Int32(bm_mask)) >> Int32(bm_shift)
                    st_shared_i32(smem_base + e * Int32(4), run_blk << Int32(16))
                    b = Int32(0)
                    while b < nb:
                        rem = c - (b << Int32(bm_shift))
                        vr = Int32(self.block_m)
                        if rem < vr:
                            vr = rem
                        if vr > Int32(8):
                            local_has_g2 = Int32(1)
                        same_next = (b + Int32(1) < nb).to(Int32)
                        packed_meta = e | (vr << Int32(16)) | (same_next << Int32(30))
                        block_expert_ids[run_blk + b] = packed_meta
                        b += Int32(1)
                    run_blk += nb
                e += Int32(1)
            g2_w = (_vote_ballot_u32(local_has_g2) != Uint32(0)).to(Int32)
            if lane == Int32(0):
                st_shared_i32(scan_base + Int32(16) + warp_id * Int32(4), g2_w)
            cute.arch.sync_threads()

            if ex0 >= Int32(0):
                old0 = _atomic_add_shared_i32(smem_base + ex0 * Int32(4), Int32(1))
                rb0 = (old0 >> Int32(16)) + ((old0 & Int32(0xFFFF)) >> Int32(bm_shift))
                sl0 = old0 & Int32(bm_mask)
                packed_route_indices[rb0 * Int32(self.block_m) + sl0] = r0
            if ex1 >= Int32(0):
                old1 = _atomic_add_shared_i32(smem_base + ex1 * Int32(4), Int32(1))
                rb1 = (old1 >> Int32(16)) + ((old1 & Int32(0xFFFF)) >> Int32(bm_shift))
                sl1 = old1 & Int32(bm_mask)
                packed_route_indices[rb1 * Int32(self.block_m) + sl1] = r1
            if ex2 >= Int32(0):
                old2 = _atomic_add_shared_i32(smem_base + ex2 * Int32(4), Int32(1))
                rb2 = (old2 >> Int32(16)) + ((old2 & Int32(0xFFFF)) >> Int32(bm_shift))
                sl2 = old2 & Int32(bm_mask)
                packed_route_indices[rb2 * Int32(self.block_m) + sl2] = r2
            cute.arch.sync_threads()

            if tid == Int32(0):
                any_g2 = (
                    ld_shared_i32_relaxed(scan_base + Int32(16))
                    | ld_shared_i32_relaxed(scan_base + Int32(20))
                    | ld_shared_i32_relaxed(scan_base + Int32(24))
                    | ld_shared_i32_relaxed(scan_base + Int32(28))
                )
                _st_global_release_gpu_i32(
                    ws_base + Int64(_WS_ROUTE_READY * 4),
                    (total_blocks + Int32(1)) | (any_g2 << Int32(16)),
                )

    @cute.kernel
    def persistent_kernel(
        self,
        rotation_input: cute.Tensor,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        t0_w13: cute.Tensor,
        t0_w2: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t0_w2_global: cute.Tensor,
        t1_w13: cute.Tensor,
        t1_w2: cute.Tensor,
        t1_w13_global: cute.Tensor,
        t1_w2_global: cute.Tensor,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        output: cute.Tensor,
        blk_sums: cute.Tensor,
        topk_weights: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        down_svh: cute.Tensor,
        workspace: cute.Tensor,
        packed_route_indices: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        global_to_combined: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        persistent_ctas: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        w_n = warp_id & Int32(1)
        warp_row = warp_id >> Int32(1)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.smem_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        ws_base = get_ptr_as_int64(workspace, Int64(0))
        ws_state_base = ws_base + Int64(_WS_HEADER * 4)
        blk_sums_base = get_ptr_as_int64(blk_sums, Int64(0))
        total_experts = tier0_num_experts + tier1_num_experts
        live_routes = active_m * Int32(self.top_k)

        # Phase -1: Deadlock-free inline SMEM route packing by whoever arrives first.
        if tid == Int32(0):
            claim = _atomic_add_relaxed_gpu_i32(
                ws_base + Int64(_WS_ROUTE_CLAIM * 4), Int32(1)
            )
            st_shared_i32(smem_base + Int32(self.ctrl_off + 16), (claim == Int32(0)).to(Int32))
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
            self._inline_route_pack(
                raw_topk_ids, global_to_combined, packed_route_indices,
                block_expert_ids, ws_base, smem_base, tid, warp_id, lane,
                live_routes, route_num_experts, total_experts,
            )
        if tid == Int32(0):
            rdy = _ld_global_acquire_gpu_i32(ws_base + Int64(_WS_ROUTE_READY * 4))
            while rdy == Int32(0):
                _nanosleep(Int32(8))
                rdy = _ld_global_acquire_gpu_i32(ws_base + Int64(_WS_ROUTE_READY * 4))
            st_shared_i32(smem_base + Int32(self.ctrl_off + 20), rdy)
            st_shared_v4_u32(
                smem_base + Int32(self.zero16_off),
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
            )
        cute.arch.sync_threads()
        rdy_word = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 20))
        actual_blocks = (rdy_word & Int32(0xFFFF)) - Int32(1)
        has_g2 = (rdy_word >> Int32(16)) & Int32(1)
        pdl_signaled = Int32(0)

        sum_ctas = Int32(0)
        if cutlass.const_expr(self.in_kernel_sum):
            sum_ctas = (active_m * Int32(self.hidden_size // 128) + Int32(3)) >> Int32(2)

        if actual_blocks > Int32(0) or sum_ctas > Int32(0):
            fc1_half_tiles = self.intermediate_size // self.fc1_tile_n
            fc1_n_tiles = 2 * fc1_half_tiles
            fc2_n_tiles = self.hidden_size // self.fc2_tile_n
            rot_nblk = self.hidden_size // 128
            fc1_k_slabs = (self.hidden_size // 128) // self.fc1_split_k
            row_sum_stride = _MAX_ROUTE_BLOCKS
            act_row_sum_base = blk_sums_base + Int64(2 * self.fc1_split_k * row_sum_stride * 4)
            rot_scratch_base = blk_sums_base + Int64((2 * self.fc1_split_k + 1) * row_sum_stride * 4)

            use_fc1_n32 = Int32(0)
            if cutlass.const_expr(
                self.low_m_tile_n32_thresh > 0
                and self.fc1_tile_n == 64
                and self.fc1_split_k == 1
                and self.single_tile
            ):
                # has_g2 == 0 guarantees every block has valid_rows <= 8 -> g1 only, 0 g2 code!
                use_fc1_n32 = (
                    has_g2 == Int32(0)
                    and actual_blocks <= Int32(self.low_m_tile_n32_thresh)
                ).to(Int32)

            # Exact-divisor adaptive rot_splits (20 / 10 / 5 / 2 / 1 for H/128 = 40):
            eff_rot_splits = Int32(self.rot_splits)
            if actual_blocks > Int32(48):
                eff_rot_splits = Int32(1)
            elif actual_blocks > Int32(24) and eff_rot_splits > Int32(2):
                eff_rot_splits = Int32(2)
            elif actual_blocks > Int32(12) and eff_rot_splits > Int32(5):
                eff_rot_splits = Int32(5)
            blks_per_chunk = (Int32(rot_nblk) + eff_rot_splits - Int32(1)) // eff_rot_splits
            rot_ready_val = eff_rot_splits * Int32(_ST_ROT_STEP)

            if cutlass.const_expr(self.single_tile):
                fc1_chunk = Int32(1)
                if cutlass.const_expr(
                    self.low_m_tile_n32_thresh > 0
                    and self.fc1_tile_n == 64
                    and self.fc1_split_k == 1
                ):
                    fc1_n_tasks = cutlass.select_(
                        use_fc1_n32 != Int32(0), Int32(2 * fc1_n_tiles), Int32(fc1_n_tiles)
                    )
                    fc1_tasks_per_block = fc1_n_tasks
                else:
                    fc1_n_tasks = Int32(fc1_n_tiles)
                    fc1_tasks_per_block = Int32(fc1_n_tiles * self.fc1_split_k)
                fc2_chunk = Int32(1)
                fc2_tasks_per_block = Int32(fc2_n_tiles)
            else:
                fc1_chunk = Int32(1)
                if cutlass.const_expr(self.fc1_chunk_max >= 4 and fc1_half_tiles % 4 == 0):
                    fc1_t4 = actual_blocks * Int32(fc1_n_tiles // 4)
                    if fc1_t4 >= persistent_ctas * Int32(2):
                        fc1_chunk = Int32(4)
                if cutlass.const_expr(self.fc1_chunk_max >= 2 and fc1_half_tiles % 2 == 0):
                    if fc1_chunk == Int32(1):
                        fc1_t2 = actual_blocks * Int32(fc1_n_tiles // 2)
                        if fc1_t2 >= persistent_ctas * Int32(2):
                            fc1_chunk = Int32(2)
                fc1_n_tasks = Int32(fc1_n_tiles) // fc1_chunk
                fc1_tasks_per_block = fc1_n_tasks * Int32(self.fc1_split_k)

                fc2_chunk = Int32(1)
                if cutlass.const_expr(self.fc2_chunk_max >= 4 and fc2_n_tiles % 4 == 0):
                    fc2_t4 = actual_blocks * Int32(fc2_n_tiles // 4)
                    if fc2_t4 >= persistent_ctas:
                        fc2_chunk = Int32(4)
                if cutlass.const_expr(self.fc2_chunk_max >= 2 and fc2_n_tiles % 2 == 0):
                    if fc2_chunk == Int32(1):
                        fc2_t2 = actual_blocks * Int32(fc2_n_tiles // 2)
                        if fc2_t2 >= persistent_ctas:
                            fc2_chunk = Int32(2)
                fc2_tasks_per_block = Int32(fc2_n_tiles) // fc2_chunk

            tasks_per_block = eff_rot_splits + fc1_tasks_per_block + fc2_tasks_per_block
            total_moe_tasks = actual_blocks * tasks_per_block
            total_tasks = total_moe_tasks + sum_ctas

            # Wave-aware CTA throttling (100% deadlock-free: non-participating CTAs
            # still join the exit barrier after reading actual_blocks).
            active_ctas = persistent_ctas
            if cutlass.const_expr(self.wave_c3_throttle and self.ctas_per_sm == 4):
                if total_moe_tasks > persistent_ctas:
                    c3 = (persistent_ctas * Int32(3)) >> Int32(2)
                    tot_fc1 = actual_blocks * fc1_tasks_per_block
                    tot_fc2 = actual_blocks * fc2_tasks_per_block
                    w4 = (
                        (tot_fc1 + persistent_ctas - Int32(1)) // persistent_ctas
                        + (tot_fc2 + persistent_ctas - Int32(1)) // persistent_ctas
                    )
                    w3 = (
                        (tot_fc1 + c3 - Int32(1)) // c3
                        + (tot_fc2 + c3 - Int32(1)) // c3
                    )
                    if w4 >= w3:
                        active_ctas = c3
            if total_tasks < active_ctas:
                active_ctas = total_tasks

            if cta < active_ctas:
                batch_g = actual_blocks
                full_batch_tasks = total_moe_tasks
                num_full_batches = Int32(1)
                if cutlass.const_expr(self.batch_blocks > 0):
                    batch_g = Int32(self.batch_blocks)
                    if batch_g > actual_blocks:
                        batch_g = actual_blocks
                    if batch_g < Int32(1):
                        batch_g = Int32(1)
                    full_batch_tasks = batch_g * tasks_per_block
                    num_full_batches = actual_blocks // batch_g
                b_l2_policy = create_l2_evict_first_policy()
                b_l2_unchanged = create_l2_evict_unchanged_policy()

                cache = Int32(0)
                running = Int32(1)
                while running != Int32(0):
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        action_d = Int32(_ACT_EXIT)
                        arg0_d = Int32(0)
                        arg1_d = Int32(0)
                        arg2_d = Int32(0)
                        g = _atomic_add_relaxed_gpu_i32(
                            ws_base + Int64(_WS_CURSOR * 4), Int32(1)
                        )
                        if g < total_moe_tasks:
                            if cutlass.const_expr(self.batch_blocks <= 0):
                                rem = g
                                rb_start = Int32(0)
                                nb_batch = actual_blocks
                            else:
                                b_idx = g // full_batch_tasks
                                rem = g - b_idx * full_batch_tasks
                                rb_start = b_idx * batch_g
                                nb_batch = batch_g
                                if b_idx >= num_full_batches:
                                    nb_batch = actual_blocks - rb_start
                            b_rot = nb_batch * eff_rot_splits
                            b_fc1 = nb_batch * fc1_tasks_per_block
                            kind_d = Int32(0)
                            rb_t = Int32(0)
                            sub_t = Int32(0)
                            if rem < b_rot:
                                loc_rb = rem // eff_rot_splits
                                kind_d = Int32(0)
                                rb_t = rb_start + loc_rb
                                sub_t = rem - loc_rb * eff_rot_splits
                            elif rem < b_rot + b_fc1:
                                t = rem - b_rot
                                loc_rb = t // fc1_tasks_per_block
                                kind_d = Int32(1)
                                rb_t = rb_start + loc_rb
                                sub_t = t - loc_rb * fc1_tasks_per_block
                            else:
                                t = rem - b_rot - b_fc1
                                loc_rb = t // fc2_tasks_per_block
                                kind_d = Int32(2)
                                rb_t = rb_start + loc_rb
                                sub_t = t - loc_rb * fc2_tasks_per_block

                            if kind_d == Int32(0):
                                action_d = Int32(_ACT_ROT)
                                arg0_d = rb_t
                                arg1_d = sub_t
                                arg2_d = Int32(0)
                            elif kind_d == Int32(1):
                                if cutlass.const_expr(self.fc1_split_k == 1):
                                    ks_t = Int32(0)
                                    c_t = sub_t
                                else:
                                    # ks outer, nt inner -> contiguous N-tile coalescing across SMs!
                                    ks_t = sub_t // fc1_n_tasks
                                    c_t = sub_t - ks_t * fc1_n_tasks
                                nt_t = c_t * fc1_chunk
                                if (cache & Int32(_SC_TAG_MASK)) != rb_t + Int32(1):
                                    cache = rb_t + Int32(1)
                                rot_rdy = ((cache & Int32(_SC_ROT_READY)) != Int32(0)).to(Int32)
                                if rot_rdy == Int32(0):
                                    st_val = _ld_global_acquire_gpu_i32(
                                        ws_state_base + Int64(rb_t) * Int64(4)
                                    )
                                    if cutlass.const_expr(self.zero_hfma2):
                                        if (st_val & Int32(_ST_ROT_DONE)) != Int32(0):
                                            rot_rdy = Int32(1)
                                            cache = cache | Int32(_SC_ROT_READY)
                                    else:
                                        if (st_val & Int32(_ST_ROT_MASK)) == rot_ready_val:
                                            rot_rdy = Int32(1)
                                            cache = cache | Int32(_SC_ROT_READY)
                                action_d = Int32(_ACT_FC1)
                                arg0_d = rb_t
                                arg1_d = (ks_t << Int32(16)) | nt_t
                                arg2_d = rot_rdy
                            else:
                                nt_t = sub_t * fc2_chunk
                                if (cache & Int32(_SC_TAG_MASK)) != rb_t + Int32(1):
                                    cache = rb_t + Int32(1)
                                act_rdy = ((cache & Int32(_SC_ACT_READY)) != Int32(0)).to(Int32)
                                if act_rdy == Int32(0):
                                    st_val = _ld_global_acquire_gpu_i32(
                                        ws_state_base + Int64(rb_t) * Int64(4)
                                    )
                                    if (st_val & Int32(_ST_ACT_READY)) != Int32(0):
                                        act_rdy = Int32(1)
                                        cache = cache | Int32(_SC_ACT_READY)
                                pdl_now = Int32(0)
                                if cutlass.const_expr(not self.in_kernel_sum):
                                    pdl_now = (g + active_ctas >= total_moe_tasks).to(Int32)
                                action_d = Int32(_ACT_FC2)
                                arg0_d = rb_t
                                arg1_d = nt_t
                                arg2_d = act_rdy | (pdl_now << Int32(1))
                        elif cutlass.const_expr(self.in_kernel_sum) and g < total_tasks:
                            action_d = Int32(_ACT_SUM)
                            arg0_d = g - total_moe_tasks
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 0), action_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 4), arg0_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 8), arg1_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 12), arg2_d)
                    cute.arch.sync_threads()

                    action = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 0))
                    rb = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 4))
                    arg1 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 8))
                    arg2 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 12))

                    if action == Int32(_ACT_EXIT):
                        running = Int32(0)
                    elif cutlass.const_expr(self.in_kernel_sum) and action == Int32(_ACT_SUM):
                        self._run_inline_topk_sum(
                            get_ptr_as_int64(fc2, Int64(0)),
                            get_ptr_as_int64(output, Int64(0)),
                            topk_weights,
                            raw_topk_ids,
                            global_to_combined,
                            down_svh,
                            ws_base + Int64(_WS_FC2_DONE_BLOCKS * 4),
                            actual_blocks,
                            rb,
                            total_experts,
                            route_num_experts,
                            active_m,
                            tid,
                            warp_id,
                            lane,
                            b_l2_policy,
                        )
                    elif action == Int32(_ACT_ROT):
                        meta = block_expert_ids[rb].to(Int32)
                        combined_expert = meta & Int32(0xFFFF)
                        valid_rows = (meta >> Int32(16)) & Int32(0xFF)
                        use_ef_rot = ((meta >> Int32(30)) & Int32(1)) ^ Int32(1)

                        route_lane = Int32(0)
                        if lane < valid_rows:
                            route_lane = packed_route_indices[rb * Int32(self.block_m) + lane].to(Int32)
                        tok_lane = route_lane // Int32(self.top_k)

                        blk_start = arg1 * blks_per_chunk
                        blk_end = blk_start + blks_per_chunk
                        if blk_end > Int32(rot_nblk):
                            blk_end = Int32(rot_nblk)

                        sg0 = _lane_bit_sign_f32(lane, Int32(1))
                        sg1 = _lane_bit_sign_f32(lane, Int32(2))
                        sg2 = _lane_bit_sign_f32(lane, Int32(4))
                        sg3 = _lane_bit_sign_f32(lane, Int32(8))
                        sg4 = _lane_bit_sign_f32(lane, Int32(16))

                        rot_gate_base_r = get_ptr_as_int64(rotation_gate, Int64(0))
                        rot_up_base_r = get_ptr_as_int64(rotation_up, Int64(0))
                        blk = blk_start + warp_id
                        while blk < blk_end:
                            col0 = blk * Int32(128) + lane * Int32(4)
                            s_off = Int64(combined_expert) * Int64(self.hidden_size) + Int64(col0)
                            gw0 = Uint32(0)
                            gw1 = Uint32(0)
                            uw0 = Uint32(0)
                            uw1 = Uint32(0)
                            if use_ef_rot != Int32(0):
                                gw0, gw1 = _ld_global_nc_v2_u32_l2hint(
                                    get_ptr_as_int64(gate_suh, s_off), b_l2_policy
                                )
                                uw0, uw1 = _ld_global_nc_v2_u32_l2hint(
                                    get_ptr_as_int64(up_suh, s_off), b_l2_policy
                                )
                            else:
                                gw0, gw1 = ld_global_nc_v2_u32(get_ptr_as_int64(gate_suh, s_off))
                                uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                            r_idx = Int32(0)
                            while r_idx < valid_rows:
                                route_r = cute.arch.shuffle_sync(route_lane, r_idx)
                                tok_r = cute.arch.shuffle_sync(tok_lane, r_idx)
                                x_off = Int64(tok_r) * Int64(self.hidden_size) + Int64(col0)
                                out_off = Int64(route_r) * Int64(self.hidden_size) + Int64(col0)
                                xw0, xw1 = ld_global_nc_v2_u32(
                                    get_ptr_as_int64(rotation_input, x_off)
                                )
                                xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                                xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                                gv0, gv1 = f16x2_to_f32x2(half2_mul(xh0, gw0))
                                gv2, gv3 = f16x2_to_f32x2(half2_mul(xh1, gw1))
                                uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                                uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                                gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                    _had128_quad_pair_branchless(
                                        gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3,
                                        sg0, sg1, sg2, sg3, sg4,
                                    )
                                )
                                gp01 = pack_f32x2_to_f16x2(gh0, gh1)
                                gp23 = pack_f32x2_to_f16x2(gh2, gh3)
                                up01 = pack_f32x2_to_f16x2(uh0, uh1)
                                up23 = pack_f32x2_to_f16x2(uh2, uh3)
                                st_global_v2_u32(
                                    rot_gate_base_r + out_off * Int64(2), gp01, gp23
                                )
                                st_global_v2_u32(
                                    rot_up_base_r + out_off * Int64(2), up01, up23
                                )
                                if cutlass.const_expr(self.zero_hfma2):
                                    gf0, gf1 = f16x2_to_f32x2(gp01)
                                    gf2, gf3 = f16x2_to_f32x2(gp23)
                                    gs_v = (gf0 + gf1) + (gf2 + gf3)
                                    uf0, uf1 = f16x2_to_f32x2(up01)
                                    uf2, uf3 = f16x2_to_f32x2(up23)
                                    us_v = (uf0 + uf1) + (uf2 + uf3)
                                    for d in cutlass.range_constexpr(5):
                                        gs_v = gs_v + cute.arch.shuffle_sync_bfly(gs_v, offset=(1 << d))
                                        us_v = us_v + cute.arch.shuffle_sync_bfly(us_v, offset=(1 << d))
                                    if lane == Int32(0):
                                        r_sum_idx = Int64(route_r) * Int64(2 * rot_nblk) + Int64(blk)
                                        _st_global_f32(rot_scratch_base + r_sum_idx * Int64(4), gs_v)
                                        _st_global_f32(
                                            rot_scratch_base + (r_sum_idx + Int64(rot_nblk)) * Int64(4),
                                            us_v,
                                        )
                                r_idx += Int32(1)
                            blk += Int32(4)

                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            prev_rot = _atomic_add_acq_rel_gpu_i32(
                                ws_state_base + Int64(rb) * Int64(4),
                                Int32(_ST_ROT_STEP),
                            )
                            if cutlass.const_expr(self.zero_hfma2):
                                is_last_rot = (
                                    ((prev_rot & Int32(_ST_ROT_MASK)) + Int32(_ST_ROT_STEP))
                                    == rot_ready_val
                                ).to(Int32)
                                st_shared_i32(smem_base + Int32(self.ctrl_off + 24), is_last_rot)
                        if cutlass.const_expr(self.zero_hfma2):
                            cute.arch.sync_threads()
                            if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 24)) != Int32(0):
                                r_red = warp_id
                                while r_red < valid_rows:
                                    rt_red = cute.arch.shuffle_sync(route_lane, r_red)
                                    for ks_r in cutlass.range_constexpr(self.fc1_split_k):
                                        bg = rot_scratch_base + (
                                            Int64(rt_red) * Int64(2 * rot_nblk)
                                            + Int64(ks_r * fc1_k_slabs)
                                        ) * Int64(4)
                                        bu = bg + Int64(rot_nblk * 4)
                                        vg = _ld_global_cg_f32_pred(
                                            bg + Int64(lane) * Int64(4),
                                            (lane < Int32(fc1_k_slabs)).to(Int32),
                                        )
                                        vu = _ld_global_cg_f32_pred(
                                            bu + Int64(lane) * Int64(4),
                                            (lane < Int32(fc1_k_slabs)).to(Int32),
                                        )
                                        if cutlass.const_expr(fc1_k_slabs > 32):
                                            vg = vg + _ld_global_cg_f32_pred(
                                                bg + Int64(lane + Int32(32)) * Int64(4),
                                                (lane + Int32(32) < Int32(fc1_k_slabs)).to(Int32),
                                            )
                                            vu = vu + _ld_global_cg_f32_pred(
                                                bu + Int64(lane + Int32(32)) * Int64(4),
                                                (lane + Int32(32) < Int32(fc1_k_slabs)).to(Int32),
                                            )
                                        for d in cutlass.range_constexpr(5):
                                            vg = vg + cute.arch.shuffle_sync_bfly(vg, offset=(1 << d))
                                            vu = vu + cute.arch.shuffle_sync_bfly(vu, offset=(1 << d))
                                        if lane == Int32(0):
                                            _st_global_f32(
                                                blk_sums_base
                                                + (Int64(ks_r * row_sum_stride) + Int64(rt_red)) * Int64(4),
                                                vg,
                                            )
                                            _st_global_f32(
                                                blk_sums_base
                                                + (Int64((self.fc1_split_k + ks_r) * row_sum_stride) + Int64(rt_red)) * Int64(4),
                                                vu,
                                            )
                                    r_red += Int32(4)
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb) * Int64(4),
                                        Int32(_ST_ROT_DONE),
                                    )
                    else:
                        is_fc1_rt = (action == Int32(_ACT_FC1)).to(Int32)
                        signal_pdl = Int32(0)
                        if cutlass.const_expr(not self.in_kernel_sum):
                            if is_fc1_rt == Int32(0):
                                if (arg2 & Int32(2)) != Int32(0) and pdl_signaled == Int32(0):
                                    signal_pdl = Int32(1)

                        meta = block_expert_ids[rb].to(Int32)
                        combined_expert = meta & Int32(0xFFFF)
                        valid_rows = (meta >> Int32(16)) & Int32(0xFF)
                        use_evict_first = ((meta >> Int32(30)) & Int32(1)) ^ Int32(1)
                        b_l2_cur = b_l2_policy
                        if use_evict_first == Int32(0):
                            b_l2_cur = b_l2_unchanged

                        route_lane = Int32(0)
                        if lane < valid_rows:
                            route_lane = packed_route_indices[rb * Int32(self.block_m) + lane].to(Int32)
                        a_route_lane = route_lane
                        c_route_lane = route_lane

                        ks_rt = arg1 >> Int32(16)
                        output_n_tile = arg1 & Int32(0xFFFF)
                        eff_fc1_half_tiles = (
                            cutlass.select_(
                                use_fc1_n32 != Int32(0),
                                Int32(2 * fc1_half_tiles),
                                Int32(fc1_half_tiles),
                            )
                            if cutlass.const_expr(
                                self.low_m_tile_n32_thresh > 0
                                and self.fc1_tile_n == 64
                                and self.fc1_split_k == 1
                                and self.single_tile
                            )
                            else Int32(fc1_half_tiles)
                        )
                        descriptor_row = Int32(2)
                        proj = Int32(0)
                        local_n_tile = output_n_tile
                        if is_fc1_rt != Int32(0):
                            if output_n_tile >= eff_fc1_half_tiles:
                                descriptor_row = Int32(1)
                                proj = Int32(1)
                                local_n_tile = output_n_tile - eff_fc1_half_tiles
                            else:
                                descriptor_row = Int32(0)

                        descriptor = descriptor_map[
                            Int64(descriptor_row) * Int64(total_experts) + Int64(combined_expert)
                        ].to(Int32)

                        if descriptor >= Int32(0):
                            tier = descriptor >> Int32(self.descriptor_bits)
                            local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
                            t0_lim = tier0_fc2_experts
                            t1_lim = tier1_fc2_experts
                            if is_fc1_rt != Int32(0):
                                if proj != Int32(0):
                                    t0_lim = tier0_up_experts
                                    t1_lim = tier1_up_experts
                                else:
                                    t0_lim = tier0_gate_experts
                                    t1_lim = tier1_gate_experts
                            is_t0 = tier == Int32(0) and local_expert < t0_lim
                            is_t1 = tier == Int32(1) and local_expert < t1_lim

                            if is_t0 or is_t1:
                                ws_state_addr = ws_state_base + Int64(rb) * Int64(4)
                                k_slab_off_fc1 = Int64(ks_rt * Int32(fc1_k_slabs))
                                fc1_split_stride_bytes = (
                                    Int64(live_routes) * Int64(2 * self.intermediate_size) * Int64(2)
                                )
                                rs_fc1_base = blk_sums_base + (
                                    Int64(proj) * Int64(self.fc1_split_k * row_sum_stride)
                                    + Int64(ks_rt) * Int64(row_sum_stride)
                                ) * Int64(4)
                                rot_dep_mask = (
                                    Int32(_ST_ROT_DONE)
                                    if cutlass.const_expr(self.zero_hfma2)
                                    else Int32(_ST_ROT_MASK)
                                )
                                rot_dep_val = (
                                    Int32(_ST_ROT_DONE)
                                    if cutlass.const_expr(self.zero_hfma2)
                                    else rot_ready_val
                                )

                                if cutlass.const_expr(
                                    self.low_m_tile_n32_thresh > 0
                                    and self.fc1_tile_n == 64
                                    and self.fc1_split_k == 1
                                    and self.single_tile
                                ) and (is_fc1_rt != Int32(0) and use_fc1_n32 != Int32(0)):
                                    a_tensor_base = get_ptr_as_int64(rotation_gate, Int64(0))
                                    if proj != Int32(0):
                                        a_tensor_base = get_ptr_as_int64(rotation_up, Int64(0))
                                    a_stride_bytes = Int32(self.hidden_size * 2)
                                    c_tensor_base = get_ptr_as_int64(fc1, Int64(0))
                                    c_stride_elem = Int32(2 * self.intermediate_size)
                                    k_slabs = Int32(fc1_k_slabs)
                                    wait_dep = (arg2 == Int32(0)).to(Int32)
                                    dep_mask = rot_dep_mask
                                    dep_val = rot_dep_val
                                    half_n16 = self.intermediate_size // 16
                                    if is_t0:
                                        t_u32_0 = trellis_tile_u32(MUL1_K2P5_BITS)
                                        b_base_0 = get_ptr_as_int64(t0_w13, Int64(0))
                                        g_scale_0 = t0_w13_global[local_expert].to(cutlass.Float32)
                                        proj_u32_0 = Int64((self.hidden_size // 16) * half_n16 * t_u32_0)
                                        b_k16_0 = Int64(half_n16 * t_u32_0)
                                        plane_u32_0 = Int64(tier0_gate_experts) * proj_u32_0
                                        b_tile_0 = (
                                            Int64(proj) * plane_u32_0
                                            + Int64(local_expert) * proj_u32_0
                                            + Int64(local_n_tile) * Int64(2 * t_u32_0)
                                        )
                                        self._run_gemm_chunk_g1(
                                            32, MUL1_K2P5_BITS, self.stages_t0,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale_0, rs_fc1_base,
                                            output_n_tile, Int32(1),
                                            a_tensor_base, b_base_0, b_tile_0, b_k16_0,
                                            k_slabs, a_route_lane, c_route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            Int32(0),
                                        )
                                    else:
                                        t_u32_1 = trellis_tile_u32(3)
                                        b_base_1 = get_ptr_as_int64(t1_w13, Int64(0))
                                        g_scale_1 = t1_w13_global[local_expert].to(cutlass.Float32)
                                        proj_u32_1 = Int64((self.hidden_size // 16) * half_n16 * t_u32_1)
                                        b_k16_1 = Int64(half_n16 * t_u32_1)
                                        plane_u32_1 = Int64(tier1_gate_experts) * proj_u32_1
                                        b_tile_1 = (
                                            Int64(proj) * plane_u32_1
                                            + Int64(local_expert) * proj_u32_1
                                            + Int64(local_n_tile) * Int64(2 * t_u32_1)
                                        )
                                        self._run_gemm_chunk_g1(
                                            32, 3, self.stages_t1,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale_1, rs_fc1_base,
                                            output_n_tile, Int32(1),
                                            a_tensor_base, b_base_1, b_tile_1, b_k16_1,
                                            k_slabs, a_route_lane, c_route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            Int32(0),
                                        )
                                elif cutlass.const_expr(self.fc1_tile_n == self.fc2_tile_n):
                                    a_tensor_base = get_ptr_as_int64(activated, Int64(0))
                                    a_stride_bytes = Int32(self.intermediate_size * 2)
                                    c_tensor_base = get_ptr_as_int64(fc2, Int64(0))
                                    c_stride_elem = Int32(self.hidden_size)
                                    k_slabs = Int32(self.intermediate_size // 128)
                                    n_chunk = fc2_chunk
                                    wait_dep = ((arg2 & Int32(1)) == Int32(0)).to(Int32)
                                    dep_mask = Int32(_ST_ACT_READY)
                                    dep_val = Int32(_ST_ACT_READY)
                                    pdl_flag = signal_pdl
                                    rs_cur_base = act_row_sum_base
                                    if is_fc1_rt != Int32(0):
                                        a_tensor_base = get_ptr_as_int64(rotation_gate, Int64(0))
                                        if proj != Int32(0):
                                            a_tensor_base = get_ptr_as_int64(rotation_up, Int64(0))
                                        if cutlass.const_expr(self.fc1_split_k > 1):
                                            a_tensor_base = a_tensor_base + k_slab_off_fc1 * Int64(256)
                                        a_stride_bytes = Int32(self.hidden_size * 2)
                                        c_tensor_base = get_ptr_as_int64(fc1, Int64(0))
                                        if cutlass.const_expr(self.fc1_split_k > 1):
                                            c_tensor_base = c_tensor_base + Int64(ks_rt) * fc1_split_stride_bytes
                                        c_stride_elem = Int32(2 * self.intermediate_size)
                                        k_slabs = Int32(fc1_k_slabs)
                                        n_chunk = fc1_chunk
                                        wait_dep = (arg2 == Int32(0)).to(Int32)
                                        dep_mask = rot_dep_mask
                                        dep_val = rot_dep_val
                                        pdl_flag = Int32(0)
                                        rs_cur_base = rs_fc1_base

                                    cta_n_blocks = self.fc1_tile_n // 16
                                    half_n16 = self.intermediate_size // 16
                                    n16 = self.hidden_size // 16

                                    if is_t0:
                                        t_u32_0 = trellis_tile_u32(MUL1_K2P5_BITS)
                                        b_base_0 = get_ptr_as_int64(t0_w2, Int64(0))
                                        g_scale_0 = cutlass.Float32(0.0)
                                        b_k16_0 = Int64(n16 * t_u32_0)
                                        b_tile_0 = Int64(0)
                                        if is_fc1_rt != Int32(0):
                                            b_base_0 = get_ptr_as_int64(t0_w13, Int64(0))
                                            g_scale_0 = t0_w13_global[local_expert].to(cutlass.Float32)
                                            proj_u32_0 = Int64((self.hidden_size // 16) * half_n16 * t_u32_0)
                                            b_k16_0 = Int64(half_n16 * t_u32_0)
                                            plane_u32_0 = Int64(tier0_gate_experts) * proj_u32_0
                                            b_tile_0 = (
                                                Int64(proj) * plane_u32_0
                                                + Int64(local_expert) * proj_u32_0
                                                + Int64(local_n_tile) * Int64(cta_n_blocks * t_u32_0)
                                            )
                                            if cutlass.const_expr(self.fc1_split_k > 1):
                                                b_tile_0 = b_tile_0 + k_slab_off_fc1 * Int64(8) * b_k16_0
                                        else:
                                            g_scale_0 = t0_w2_global[local_expert].to(cutlass.Float32)
                                            exp_u32_0 = Int64((self.intermediate_size // 16) * n16 * t_u32_0)
                                            b_tile_0 = (
                                                Int64(local_expert) * exp_u32_0
                                                + Int64(output_n_tile) * Int64(cta_n_blocks * t_u32_0)
                                            )
                                        self._run_gemm_chunk(
                                            self.fc1_tile_n, MUL1_K2P5_BITS, self.stages_t0,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale_0, rs_cur_base,
                                            output_n_tile, n_chunk,
                                            a_tensor_base, b_base_0, b_tile_0, b_k16_0,
                                            k_slabs, a_route_lane, c_route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            pdl_flag,
                                        )
                                    else:
                                        t_u32_1 = trellis_tile_u32(3)
                                        b_base_1 = get_ptr_as_int64(t1_w2, Int64(0))
                                        g_scale_1 = cutlass.Float32(0.0)
                                        b_k16_1 = Int64(n16 * t_u32_1)
                                        b_tile_1 = Int64(0)
                                        if is_fc1_rt != Int32(0):
                                            b_base_1 = get_ptr_as_int64(t1_w13, Int64(0))
                                            g_scale_1 = t1_w13_global[local_expert].to(cutlass.Float32)
                                            proj_u32_1 = Int64((self.hidden_size // 16) * half_n16 * t_u32_1)
                                            b_k16_1 = Int64(half_n16 * t_u32_1)
                                            plane_u32_1 = Int64(tier1_gate_experts) * proj_u32_1
                                            b_tile_1 = (
                                                Int64(proj) * plane_u32_1
                                                + Int64(local_expert) * proj_u32_1
                                                + Int64(local_n_tile) * Int64(cta_n_blocks * t_u32_1)
                                            )
                                            if cutlass.const_expr(self.fc1_split_k > 1):
                                                b_tile_1 = b_tile_1 + k_slab_off_fc1 * Int64(8) * b_k16_1
                                        else:
                                            g_scale_1 = t1_w2_global[local_expert].to(cutlass.Float32)
                                            exp_u32_1 = Int64((self.intermediate_size // 16) * n16 * t_u32_1)
                                            b_tile_1 = (
                                                Int64(local_expert) * exp_u32_1
                                                + Int64(output_n_tile) * Int64(cta_n_blocks * t_u32_1)
                                            )
                                        self._run_gemm_chunk(
                                            self.fc1_tile_n, 3, self.stages_t1,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale_1, rs_cur_base,
                                            output_n_tile, n_chunk,
                                            a_tensor_base, b_base_1, b_tile_1, b_k16_1,
                                            k_slabs, a_route_lane, c_route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            pdl_flag,
                                        )
                                    if pdl_flag != Int32(0):
                                        pdl_signaled = Int32(1)
                                elif is_fc1_rt != Int32(0):
                                    a_tensor_base = get_ptr_as_int64(rotation_gate, Int64(0))
                                    if proj != Int32(0):
                                        a_tensor_base = get_ptr_as_int64(rotation_up, Int64(0))
                                    if cutlass.const_expr(self.fc1_split_k > 1):
                                        a_tensor_base = a_tensor_base + k_slab_off_fc1 * Int64(256)
                                    a_stride_bytes = Int32(self.hidden_size * 2)
                                    c_tensor_base = get_ptr_as_int64(fc1, Int64(0))
                                    if cutlass.const_expr(self.fc1_split_k > 1):
                                        c_tensor_base = c_tensor_base + Int64(ks_rt) * fc1_split_stride_bytes
                                    c_stride_elem = Int32(2 * self.intermediate_size)
                                    k_slabs = Int32(fc1_k_slabs)
                                    n_chunk = fc1_chunk
                                    wait_dep = (arg2 == Int32(0)).to(Int32)
                                    dep_mask = rot_dep_mask
                                    dep_val = rot_dep_val
                                    fc1_cta_n_blocks = self.fc1_tile_n // 16
                                    half_n16 = self.intermediate_size // 16

                                    if is_t0:
                                        t_u32_0 = trellis_tile_u32(MUL1_K2P5_BITS)
                                        b_base_0 = get_ptr_as_int64(t0_w13, Int64(0))
                                        g_scale_0 = t0_w13_global[local_expert].to(cutlass.Float32)
                                        proj_u32_0 = Int64((self.hidden_size // 16) * half_n16 * t_u32_0)
                                        b_k16_0 = Int64(half_n16 * t_u32_0)
                                        plane_u32_0 = Int64(tier0_gate_experts) * proj_u32_0
                                        b_tile_0 = (
                                            Int64(proj) * plane_u32_0
                                            + Int64(local_expert) * proj_u32_0
                                            + Int64(local_n_tile) * Int64(fc1_cta_n_blocks * t_u32_0)
                                        )
                                        if cutlass.const_expr(self.fc1_split_k > 1):
                                            b_tile_0 = b_tile_0 + k_slab_off_fc1 * Int64(8) * b_k16_0
                                        self._run_gemm_chunk(
                                            self.fc1_tile_n, MUL1_K2P5_BITS, self.stages_t0,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale_0, rs_fc1_base,
                                            output_n_tile, n_chunk,
                                            a_tensor_base, b_base_0, b_tile_0, b_k16_0,
                                            k_slabs, a_route_lane, c_route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            Int32(0),
                                        )
                                    else:
                                        t_u32_1 = trellis_tile_u32(3)
                                        b_base_1 = get_ptr_as_int64(t1_w13, Int64(0))
                                        g_scale_1 = t1_w13_global[local_expert].to(cutlass.Float32)
                                        proj_u32_1 = Int64((self.hidden_size // 16) * half_n16 * t_u32_1)
                                        b_k16_1 = Int64(half_n16 * t_u32_1)
                                        plane_u32_1 = Int64(tier1_gate_experts) * proj_u32_1
                                        b_tile_1 = (
                                            Int64(proj) * plane_u32_1
                                            + Int64(local_expert) * proj_u32_1
                                            + Int64(local_n_tile) * Int64(fc1_cta_n_blocks * t_u32_1)
                                        )
                                        if cutlass.const_expr(self.fc1_split_k > 1):
                                            b_tile_1 = b_tile_1 + k_slab_off_fc1 * Int64(8) * b_k16_1
                                        self._run_gemm_chunk(
                                            self.fc1_tile_n, 3, self.stages_t1,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale_1, rs_fc1_base,
                                            output_n_tile, n_chunk,
                                            a_tensor_base, b_base_1, b_tile_1, b_k16_1,
                                            k_slabs, a_route_lane, c_route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            Int32(0),
                                        )
                                else:
                                    a_tensor_base = get_ptr_as_int64(activated, Int64(0))
                                    a_stride_bytes = Int32(self.intermediate_size * 2)
                                    c_tensor_base = get_ptr_as_int64(fc2, Int64(0))
                                    c_stride_elem = Int32(self.hidden_size)
                                    k_slabs = Int32(self.intermediate_size // 128)
                                    n_chunk = fc2_chunk
                                    wait_dep = ((arg2 & Int32(1)) == Int32(0)).to(Int32)
                                    dep_mask = Int32(_ST_ACT_READY)
                                    dep_val = Int32(_ST_ACT_READY)
                                    fc2_cta_n_blocks = self.fc2_tile_n // 16
                                    n16 = self.hidden_size // 16

                                    if is_t0:
                                        t_u32_0 = trellis_tile_u32(MUL1_K2P5_BITS)
                                        b_base_0 = get_ptr_as_int64(t0_w2, Int64(0))
                                        g_scale_0 = t0_w2_global[local_expert].to(cutlass.Float32)
                                        exp_u32_0 = Int64((self.intermediate_size // 16) * n16 * t_u32_0)
                                        b_k16_0 = Int64(n16 * t_u32_0)
                                        b_tile_0 = (
                                            Int64(local_expert) * exp_u32_0
                                            + Int64(output_n_tile) * Int64(fc2_cta_n_blocks * t_u32_0)
                                        )
                                        self._run_gemm_chunk(
                                            self.fc2_tile_n, MUL1_K2P5_BITS, self.stages_t0,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale_0, act_row_sum_base,
                                            output_n_tile, n_chunk,
                                            a_tensor_base, b_base_0, b_tile_0, b_k16_0,
                                            k_slabs, a_route_lane, c_route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            signal_pdl,
                                        )
                                    else:
                                        t_u32_1 = trellis_tile_u32(3)
                                        b_base_1 = get_ptr_as_int64(t1_w2, Int64(0))
                                        g_scale_1 = t1_w2_global[local_expert].to(cutlass.Float32)
                                        exp_u32_1 = Int64((self.intermediate_size // 16) * n16 * t_u32_1)
                                        b_k16_1 = Int64(n16 * t_u32_1)
                                        b_tile_1 = (
                                            Int64(local_expert) * exp_u32_1
                                            + Int64(output_n_tile) * Int64(fc2_cta_n_blocks * t_u32_1)
                                        )
                                        self._run_gemm_chunk(
                                            self.fc2_tile_n, 3, self.stages_t1,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale_1, act_row_sum_base,
                                            output_n_tile, n_chunk,
                                            a_tensor_base, b_base_1, b_tile_1, b_k16_1,
                                            k_slabs, a_route_lane, c_route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            signal_pdl,
                                        )
                                    if signal_pdl != Int32(0):
                                        pdl_signaled = Int32(1)

                        if is_fc1_rt != Int32(0):
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                old_st = _atomic_add_acq_rel_gpu_i32(
                                    ws_state_base + Int64(rb) * Int64(4), Int32(1)
                                )
                                is_last = (
                                    (old_st & Int32(_ST_FC1_MASK)) + Int32(1) == fc1_tasks_per_block
                                ).to(Int32)
                                st_shared_i32(smem_base + Int32(self.ctrl_off + 16), is_last)
                            cute.arch.sync_threads()
                            if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
                                self._run_fused_act_block(
                                    get_ptr_as_int64(fc1, Int64(0)),
                                    Int64(live_routes) * Int64(2 * self.intermediate_size) * Int64(2),
                                    get_ptr_as_int64(activated, Int64(0)),
                                    act_row_sum_base,
                                    intermediate_rotations,
                                    combined_expert,
                                    a_route_lane,
                                    valid_rows,
                                    smem_base,
                                    warp_id,
                                    lane,
                                )
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb) * Int64(4),
                                        Int32(_ST_ACT_READY),
                                    )
                        elif cutlass.const_expr(self.in_kernel_sum):
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                old_st2 = _atomic_add_acq_rel_gpu_i32(
                                    ws_state_base + Int64(rb) * Int64(4),
                                    Int32(_ST_FC2_STEP),
                                )
                                fc2_done = ((old_st2 & Int32(_ST_FC2_MASK)) >> Int32(16)) + Int32(1)
                                if fc2_done == fc2_tasks_per_block:
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_base + Int64(_WS_FC2_DONE_BLOCKS * 4),
                                        Int32(1),
                                    )

        if cutlass.const_expr(not self.in_kernel_sum):
            if pdl_signaled == Int32(0):
                cute.arch.griddepcontrol_launch_dependents()

        # ALL persistent_ctas CTAs join exit barrier; the unique last CTA resets workspace.
        cute.arch.sync_threads()
        if tid == Int32(0):
            old_exit = _atomic_add_acq_rel_gpu_i32(
                ws_base + Int64(_WS_EXIT_COUNT * 4), Int32(1)
            )
            st_shared_i32(
                smem_base + Int32(self.ctrl_off + 16),
                (old_exit + Int32(1) == persistent_ctas).to(Int32),
            )
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
            total_reset = Int32(_WS_HEADER) + actual_blocks
            idx = tid
            while idx < total_reset:
                _st_global_relaxed_gpu_i32(ws_base + Int64(idx) * Int64(4), Int32(0))
                idx += Int32(128)

    @cute.jit
    def __call__(
        self,
        rotation_input_ptr: cute.Pointer,
        rotation_gate_ptr: cute.Pointer,
        rotation_up_ptr: cute.Pointer,
        gate_suh_ptr: cute.Pointer,
        up_suh_ptr: cute.Pointer,
        t0_w13_ptr: cute.Pointer,
        t0_w2_ptr: cute.Pointer,
        t0_w13_global_ptr: cute.Pointer,
        t0_w2_global_ptr: cute.Pointer,
        t1_w13_ptr: cute.Pointer,
        t1_w2_ptr: cute.Pointer,
        t1_w13_global_ptr: cute.Pointer,
        t1_w2_global_ptr: cute.Pointer,
        fc1_ptr: cute.Pointer,
        activated_ptr: cute.Pointer,
        fc2_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        blk_sums_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        intermediate_rotations_ptr: cute.Pointer,
        down_svh_ptr: cute.Pointer,
        workspace_ptr: cute.Pointer,
        packed_route_indices_ptr: cute.Pointer,
        raw_topk_ids_ptr: cute.Pointer,
        block_expert_ids_ptr: cute.Pointer,
        descriptor_map_ptr: cute.Pointer,
        global_to_combined_ptr: cute.Pointer,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        persistent_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        t0_e = Int64(tier0_num_experts)
        t1_e = Int64(tier1_num_experts)
        tot_e = t0_e + t1_e
        h16 = Int64(self.hidden_size // 16)
        i16 = Int64(self.intermediate_size // 16)
        u0 = Int64(trellis_tile_u32(MUL1_K2P5_BITS))
        u1 = Int64(trellis_tile_u32(3))
        cap_r = Int64(active_m) * Int64(self.top_k)
        inter_r = cap_r

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        rotation_input = flat(rotation_input_ptr, Int64(active_m) * Int64(self.hidden_size))
        rotation_gate = flat(rotation_gate_ptr, inter_r * Int64(self.hidden_size))
        rotation_up = flat(rotation_up_ptr, inter_r * Int64(self.hidden_size))
        gate_suh = flat(gate_suh_ptr, tot_e * Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, tot_e * Int64(self.hidden_size))
        t0_w13 = flat(t0_w13_ptr, (Int64(tier0_gate_experts) + Int64(tier0_up_experts)) * h16 * i16 * u0)
        t0_w2 = flat(t0_w2_ptr, Int64(tier0_fc2_experts) * i16 * h16 * u0)
        t0_w13_global = flat(t0_w13_global_ptr, t0_e)
        t0_w2_global = flat(t0_w2_global_ptr, t0_e)
        t1_w13 = flat(t1_w13_ptr, (Int64(tier1_gate_experts) + Int64(tier1_up_experts)) * h16 * i16 * u1)
        t1_w2 = flat(t1_w2_ptr, Int64(tier1_fc2_experts) * i16 * h16 * u1)
        t1_w13_global = flat(t1_w13_global_ptr, t1_e)
        t1_w2_global = flat(t1_w2_global_ptr, t1_e)
        fc1 = flat(fc1_ptr, Int64(self.fc1_split_k) * inter_r * Int64(2 * self.intermediate_size))
        activated = flat(activated_ptr, inter_r * Int64(self.intermediate_size))
        fc2 = flat(fc2_ptr, cap_r * Int64(self.hidden_size))
        output = flat(output_ptr, Int64(active_m) * Int64(self.hidden_size))
        blk_sums = flat(
            blk_sums_ptr,
            Int64(_MAX_ROUTE_BLOCKS) * Int64(2 * self.fc1_split_k + 1 + 2 * (self.hidden_size // 128)),
        )
        topk_weights = flat(topk_weights_ptr, cap_r)
        intermediate_rotations = flat(
            intermediate_rotations_ptr, tot_e * Int64(3 * self.intermediate_size)
        )
        down_svh = flat(down_svh_ptr, tot_e * Int64(self.hidden_size))
        workspace = flat(workspace_ptr, Int64(_WORKSPACE_WORDS))
        packed_route_indices = flat(
            packed_route_indices_ptr, Int64(_MAX_ROUTE_BLOCKS * self.block_m)
        )
        raw_topk_ids = flat(raw_topk_ids_ptr, cap_r)
        block_expert_ids = flat(block_expert_ids_ptr, Int64(_MAX_ROUTE_BLOCKS))
        descriptor_map = flat(descriptor_map_ptr, Int64(3) * tot_e)
        global_to_combined = flat(global_to_combined_ptr, Int64(route_num_experts) + Int64(1))

        self.persistent_kernel(
            rotation_input,
            rotation_gate,
            rotation_up,
            gate_suh,
            up_suh,
            t0_w13,
            t0_w2,
            t0_w13_global,
            t0_w2_global,
            t1_w13,
            t1_w2,
            t1_w13_global,
            t1_w2_global,
            fc1,
            activated,
            fc2,
            output,
            blk_sums,
            topk_weights,
            intermediate_rotations,
            down_svh,
            workspace,
            packed_route_indices,
            raw_topk_ids,
            block_expert_ids,
            descriptor_map,
            global_to_combined,
            tier0_num_experts,
            tier1_num_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            route_num_experts,
            active_m,
            persistent_ctas,
        ).launch(
            grid=(persistent_ctas, 1, 1),
            block=[128, 1, 1],
            min_blocks_per_mp=self.ctas_per_sm,
            use_pdl=not self.in_kernel_sum,
            stream=stream,
        )


# ---------------------------------------------------------------------------
# Compile / Bind / Buffer / Run Plan Interface
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V41Mul1DecodeCompileResult:
    compiled_core: Any
    topk_sum: Any | None
    kernel: V41Mul1PersistentDecodeKernel
    max_rows: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    output_dtype: str
    sms: int
    persistent_ctas: int
    tier0_num_experts: int
    tier1_num_experts: int
    route_num_experts: int


@dataclass(frozen=True)
class V41Mul1DecodeBinding:
    plan: V41Mul1DecodeCompileResult
    tier0_w13_ptr: Any
    tier0_w2_ptr: Any
    tier0_w13_global_ptr: Any
    tier0_w2_global_ptr: Any
    tier1_w13_ptr: Any
    tier1_w2_ptr: Any
    tier1_w13_global_ptr: Any
    tier1_w2_global_ptr: Any
    gate_suh_ptr: Any
    up_suh_ptr: Any
    intermediate_rotations_ptr: Any
    down_svh_ptr: Any
    descriptor_map_ptr: Any
    global_to_combined_ptr: Any
    tier0_num_experts: int
    tier1_num_experts: int
    tier0_gate_experts: int
    tier1_gate_experts: int
    tier0_up_experts: int
    tier1_up_experts: int
    tier0_fc2_experts: int
    tier1_fc2_experts: int
    route_num_experts: int
    _keepalive: tuple[Any, ...]


@dataclass
class V41Mul1DecodeBuffers:
    rotation_gate: torch.Tensor
    rotation_up: torch.Tensor
    fc1: torch.Tensor
    activated: torch.Tensor
    fc2: torch.Tensor
    output: torch.Tensor
    blk_sums: torch.Tensor
    packed_route_indices: torch.Tensor
    block_expert_ids: torch.Tensor
    workspace: torch.Tensor
    rotation_gate_ptr: Any
    rotation_up_ptr: Any
    fc1_ptr: Any
    activated_ptr: Any
    fc2_ptr: Any
    output_ptr: Any
    blk_sums_ptr: Any
    packed_route_indices_ptr: Any
    block_expert_ids_ptr: Any
    workspace_ptr: Any


def _alloc_64k(shape: tuple[int, ...], dtype: torch.dtype, device: Any) -> torch.Tensor:
    """Allocate a contiguous 64 KiB-aligned GPU tensor (#28352)."""
    align = 65536
    numel = 1
    for d in shape:
        numel *= int(d)
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    nbytes = numel * elem_bytes
    raw = torch.empty(nbytes + align, dtype=torch.uint8, device=device)
    pad = (-int(raw.data_ptr())) % align
    return raw[pad : pad + nbytes].view(dtype).reshape(shape)


def _select_v41_mul1_config(
    arch: str,
    intermediate_size: int,
) -> dict[str, Any]:
    """Select static architecture-specialized kernel configuration (never keyed on live M)."""
    if arch == "sm120":
        use_low_m_n32 = int(intermediate_size) <= 1152
        return dict(
            block_m=16,
            in_kernel_sum=False,
            fc1_split_k=1,
            fc1_tile_n=64,
            fc2_tile_n=64,
            stages_t0=3,
            stages_t1=3,
            a_stages=3,
            ctas_per_sm=4,
            rot_splits=10,
            fc1_chunk_max=1,
            fc2_chunk_max=1,
            batch_blocks=0,
            wait_nanosleep=16,
            zero_hfma2=True,
            opt_extract=True,
            contig_b_load=True,
            overlap_epilogue=True,
            wave_c3_throttle=True,
            low_m_tile_n32_thresh=28 if use_low_m_n32 else 0,
            g2_stages_cap=3,
        )
    # SM121 (GB10 Spark, LPDDR5X): ctas_per_sm=2 on tp2/tp3 maximizes DRAM row-buffer
    # locality with 6-stage g1 / 4-stage g2 prefetch + fc1_split_k=4 single-expert waves;
    # ctas_per_sm=3 on tp6 (I<=384, 3 FC2 K-slabs) hides short-tile epilogue latency.
    # 2-kernel PDL avoids per-FC2-tile atomics and runs topk_sum at full SM occupancy.
    is_tp6 = int(intermediate_size) <= 384
    return dict(
        block_m=16,
        in_kernel_sum=False,
        fc1_split_k=4,
        fc1_tile_n=64,
        fc2_tile_n=64,
        stages_t0=6,
        stages_t1=6,
        a_stages=6,
        ctas_per_sm=3 if is_tp6 else 2,
        rot_splits=10,
        fc1_chunk_max=1,
        fc2_chunk_max=1,
        batch_blocks=0,
        wait_nanosleep=16,
        zero_hfma2=False,
        opt_extract=True,
        contig_b_load=False,
        overlap_epilogue=True,
        wave_c3_throttle=False,
        low_m_tile_n32_thresh=0,
        g2_stages_cap=4,
    )


def compile_v41_mul1_decode(
    *,
    arch: str,
    sms: int,
    max_rows: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    output_dtype: str,
    swiglu_limit: float,
    tier0_num_experts: int,
    tier1_num_experts: int,
    route_num_experts: int,
    config_override: dict[str, Any] | None = None,
) -> V41Mul1DecodeCompileResult:
    cfg = _select_v41_mul1_config(arch, intermediate_size)
    if config_override:
        cfg.update(config_override)
    desc_bits = _descriptor_bits(route_num_experts)

    kernel = V41Mul1PersistentDecodeKernel(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        descriptor_bits=desc_bits,
        output_dtype=output_dtype,
        swiglu_limit=swiglu_limit,
        **cfg,
    )
    persistent_ctas = max(1, int(sms) * int(kernel.ctas_per_sm))

    total_experts = int(tier0_num_experts) + int(tier1_num_experts)
    topk_sum = None
    if not kernel.in_kernel_sum:
        topk_sum = compile_fitq_syav_topk_sum(
            topk=top_k,
            hidden_size=hidden_size,
            num_experts=total_experts,
            route_num_experts=route_num_experts,
            route_ids_dtype=torch.int32,
            use_expert_map=True,
            full_rotation_output_dtype=output_dtype,
            broadcast_svh=False,
            in_kernel_finalize=False,
        )

    out_cutlass_dt = cutlass.BFloat16 if output_dtype == "bf16" else cutlass.Float32
    ckey = (arch, kernel.cache_key())
    compiled_core = _V41_MUL1_DECODE_CACHE.get(ckey)
    if compiled_core is None:
        raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=ckey)

        compile_args = (
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(out_cutlass_dt, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
            Int32(tier0_num_experts),
            Int32(tier1_num_experts),
            Int32(tier0_num_experts),
            Int32(tier1_num_experts),
            Int32(tier0_num_experts),
            Int32(tier1_num_experts),
            Int32(tier0_num_experts),
            Int32(tier1_num_experts),
            Int32(route_num_experts),
            Int32(max_rows),
            Int32(persistent_ctas),
            current_cuda_stream(),
        )
        compiled_core = b12x_compile(
            kernel,
            *compile_args,
            compile_spec=KernelCompileSpec.from_key(
                "moe.w4a16.v41_mul1_persistent_decode",
                V41Mul1PersistentDecodeKernel.KERNEL_VERSION,
                ckey,
            ),
        )
        _V41_MUL1_DECODE_CACHE[ckey] = compiled_core

    return V41Mul1DecodeCompileResult(
        compiled_core=compiled_core,
        topk_sum=topk_sum,
        kernel=kernel,
        max_rows=int(max_rows),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        top_k=int(top_k),
        output_dtype=str(output_dtype),
        sms=int(sms),
        persistent_ctas=persistent_ctas,
        tier0_num_experts=int(tier0_num_experts),
        tier1_num_experts=int(tier1_num_experts),
        route_num_experts=int(route_num_experts),
    )


def bind_v41_mul1_decode(
    plan: V41Mul1DecodeCompileResult,
    fix: Any,
) -> V41Mul1DecodeBinding:
    t0 = fix.tier0
    t1 = fix.tier1
    rot = fix.rotations
    g_cnt = fix.gate_experts or (int(t0.num_experts), int(t1.num_experts))
    u_cnt = fix.up_experts or (int(t0.num_experts), int(t1.num_experts))
    fc2_0 = int(t0.w2_global_scale.numel())
    fc2_1 = int(t1.w2_global_scale.numel())
    return V41Mul1DecodeBinding(
        plan=plan,
        tier0_w13_ptr=make_ptr(cutlass.Int32, t0.w13.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        tier0_w2_ptr=make_ptr(cutlass.Int32, t0.w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        tier0_w13_global_ptr=make_ptr(cutlass.Float32, t0.w13_global_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        tier0_w2_global_ptr=make_ptr(cutlass.Float32, t0.w2_global_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        tier1_w13_ptr=make_ptr(cutlass.Int32, t1.w13.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        tier1_w2_ptr=make_ptr(cutlass.Int32, t1.w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        tier1_w13_global_ptr=make_ptr(cutlass.Float32, t1.w13_global_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        tier1_w2_global_ptr=make_ptr(cutlass.Float32, t1.w2_global_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        gate_suh_ptr=make_ptr(cutlass.Float16, rot.gate_suh.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        up_suh_ptr=make_ptr(cutlass.Float16, rot.up_suh.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        intermediate_rotations_ptr=make_ptr(cutlass.Float16, rot.intermediate.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        down_svh_ptr=make_ptr(cutlass.Float16, rot.down_svh.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        descriptor_map_ptr=make_ptr(cutlass.Int32, fix.descriptor_map.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        global_to_combined_ptr=make_ptr(cutlass.Int32, fix.global_to_combined.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        tier0_num_experts=int(t0.num_experts),
        tier1_num_experts=int(t1.num_experts),
        tier0_gate_experts=int(g_cnt[0]),
        tier1_gate_experts=int(g_cnt[1]),
        tier0_up_experts=int(u_cnt[0]),
        tier1_up_experts=int(u_cnt[1]),
        tier0_fc2_experts=fc2_0,
        tier1_fc2_experts=fc2_1,
        route_num_experts=int(fix.global_to_combined.numel()),
        _keepalive=(t0, t1, rot, fix.descriptor_map, fix.global_to_combined),
    )


def make_v41_mul1_decode_buffers(
    plan: V41Mul1DecodeCompileResult,
    device: Any,
) -> V41Mul1DecodeBuffers:
    cap_routes = plan.max_rows * plan.top_k
    out_dt = torch.bfloat16 if plan.output_dtype == "bf16" else torch.float32
    out_cutlass_dt = cutlass.BFloat16 if plan.output_dtype == "bf16" else cutlass.Float32
    ws = _alloc_64k((_WORKSPACE_WORDS,), torch.int32, device)
    ws.zero_()
    inter_rows = cap_routes
    rot_gate = _alloc_64k((inter_rows * plan.hidden_size,), torch.float16, device)
    rot_up = _alloc_64k((inter_rows * plan.hidden_size,), torch.float16, device)
    fc1 = _alloc_64k(
        (plan.kernel.fc1_split_k * inter_rows * 2 * plan.intermediate_size,),
        torch.float16,
        device,
    )
    activated = _alloc_64k((inter_rows * plan.intermediate_size,), torch.float16, device)
    fc2 = _alloc_64k((cap_routes * plan.hidden_size,), torch.float16, device)
    output = _alloc_64k((plan.max_rows, plan.hidden_size), out_dt, device)
    blk_sums = _alloc_64k(
        (max(cap_routes, _MAX_ROUTE_BLOCKS) * (2 * plan.kernel.fc1_split_k + 1 + 2 * (plan.hidden_size // 128)),),
        torch.float32,
        device,
    )
    packed_routes = _alloc_64k((_MAX_ROUTE_BLOCKS * plan.kernel.block_m,), torch.int32, device)
    block_experts = _alloc_64k((_MAX_ROUTE_BLOCKS,), torch.int32, device)
    return V41Mul1DecodeBuffers(
        rotation_gate=rot_gate,
        rotation_up=rot_up,
        fc1=fc1,
        activated=activated,
        fc2=fc2,
        output=output,
        blk_sums=blk_sums,
        packed_route_indices=packed_routes,
        block_expert_ids=block_experts,
        workspace=ws,
        rotation_gate_ptr=make_ptr(cutlass.Float16, rot_gate.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        rotation_up_ptr=make_ptr(cutlass.Float16, rot_up.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        fc1_ptr=make_ptr(cutlass.Float16, fc1.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        activated_ptr=make_ptr(cutlass.Float16, activated.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        fc2_ptr=make_ptr(cutlass.Float16, fc2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        output_ptr=make_ptr(out_cutlass_dt, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        blk_sums_ptr=make_ptr(cutlass.Float32, blk_sums.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        packed_route_indices_ptr=make_ptr(cutlass.Int32, packed_routes.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        block_expert_ids_ptr=make_ptr(cutlass.Int32, block_experts.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        workspace_ptr=make_ptr(cutlass.Int32, ws.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
    )


def run_v41_mul1_decode(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    bound: V41Mul1DecodeBinding,
    bufs: V41Mul1DecodeBuffers,
    live_rows_ptr: torch.Tensor | None = None,
) -> torch.Tensor:
    if live_rows_ptr is not None:
        raise NotImplementedError("live_rows_ptr is not enabled in exact plan")
    plan = bound.plan
    m = int(x.shape[0])
    stream = current_cuda_stream()

    plan.compiled_core(
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        bufs.rotation_gate_ptr,
        bufs.rotation_up_ptr,
        bound.gate_suh_ptr,
        bound.up_suh_ptr,
        bound.tier0_w13_ptr,
        bound.tier0_w2_ptr,
        bound.tier0_w13_global_ptr,
        bound.tier0_w2_global_ptr,
        bound.tier1_w13_ptr,
        bound.tier1_w2_ptr,
        bound.tier1_w13_global_ptr,
        bound.tier1_w2_global_ptr,
        bufs.fc1_ptr,
        bufs.activated_ptr,
        bufs.fc2_ptr,
        bufs.output_ptr,
        bufs.blk_sums_ptr,
        make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        bound.intermediate_rotations_ptr,
        bound.down_svh_ptr,
        bufs.workspace_ptr,
        bufs.packed_route_indices_ptr,
        make_ptr(cutlass.Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        bufs.block_expert_ids_ptr,
        bound.descriptor_map_ptr,
        bound.global_to_combined_ptr,
        Int32(bound.tier0_num_experts),
        Int32(bound.tier1_num_experts),
        Int32(bound.tier0_gate_experts),
        Int32(bound.tier1_gate_experts),
        Int32(bound.tier0_up_experts),
        Int32(bound.tier1_up_experts),
        Int32(bound.tier0_fc2_experts),
        Int32(bound.tier1_fc2_experts),
        Int32(bound.route_num_experts),
        Int32(m),
        Int32(plan.persistent_ctas),
        stream,
    )
    if plan.topk_sum is not None:
        plan.topk_sum.compiled(
            bufs.fc2_ptr,
            bufs.output_ptr,
            make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            bound.global_to_combined_ptr,
            bound.down_svh_ptr,
            Int32(bound.tier0_num_experts + bound.tier1_num_experts),
            Int32(bound.route_num_experts),
            Int32(m),
            stream,
        )
    return bufs.output[:m]
