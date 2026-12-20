"""Dedicated SM121 (GB10 Spark) persistent routed-expert MUL1 (K in {2, 2.5, 3, 4, 5}) decode kernel.

Targets DeepSeek-V4.1-Flash (EXL3 MUL1 ``(25, 3)``) and cross-family SM121 MUL1
routed decode (``m = 1..128``, arbitrary 128-aligned ``H``/``I``, ``top_k <= 32``,
``silu`` unclamped / clamped / ``silu_post_clamp`` / ``situ``, ``live_rows=False|True``,
``tier_bits`` in ``{2, 25, 3, 4, 5}``) on the exact production ``W4A16MixedTrellisKernel`` +
2-kernel PDL ``compile_routed_topk_sum`` ABI.

Also provides shared low-level MUL1 K=2/2.5/3/4/5 decode, Hadamard, and inline-route-pack
primitives used by the SM120 ``W4A16MixedTrellisV41Mul1SM120Decode`` kernel.

Architectural highlights:
1. Inline zero-launch SMEM route packer (``BLOCK_M = 16`` register B-reuse) inside
   one persistent ``ROT -> FC1 (fixed Split-K fused into last-CTA activation) -> FC2``
   kernel + PDL-overlapped zero-SMEM ``topk_sum``.
2. Static compile-time ``fc1_split_k`` fused directly into ``_run_fused_act_block`` in
   fixed ``ks = 0..fc1_split_k-1`` FP32 order -> 100% bit-for-bit invariant across
   ``m = 1..128`` (exact) and ``0..=128`` (``live_rows=True``) and across capacities.
3. ``workspace`` holds only the 4 header words (zero-on-create, reset by the unique
   last-exiting CTA for CUDA graph replay); per-block ``ws_state`` and ``BLOCK_M = 16``
   route metadata live in ``fc2_scratch`` (zeroed/populated by the winning route-pack
   CTA before releasing ``ROUTE_READY``).
4. Optimized 4-temp zero-``SGXT`` inline PTX MUL1 K=2/2.5/3/4/5 decoders with deep
   g1 / g2 cp.async prefetch rings and full ``Int64`` >4 GiB pool addressing.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, Uint64, dsl_user_op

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
    st_global_v4_u32,
    st_shared_f16_from_f32,
    st_shared_i32,
    st_shared_v4_f32,
    st_shared_v4_u32,
)
from b12x._lib.live_rows import load_live_rows
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.kernels.trellis_ring import trellis256_lane_geom_bits
from b12x.moe._shared.trellis_codebooks import (
    MUL1,
    MUL1_K2P5_BITS,
    MUL1_MULTIPLIER,
    trellis_tile_u32,
)

from .kernel import (
    W4A16FusedMoeKernel,
    _had_bfly_quad_fma,
    _lane_bit_sign_f32,
    _vote_ballot_u32,
)
from .mixed_trellis import W4A16MixedTrellisKernel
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


# Workspace header layout in zero-on-create ``workspace`` (only 4 int32 words).
# Reset to 0 by the unique last-exiting CTA for CUDA graph replay.
_WS_ROUTE_CLAIM = 0
_WS_ROUTE_READY = 1
_WS_CURSOR = 2
_WS_EXIT_COUNT = 3
_WS_HEADER = 4
_ROUTE_SMEM_BYTES = 2048 * 4 + 32  # Supports E_tot <= 2048 combined experts + 4 warp scan words.

# Per-block ws_state bitfield (stored in ``fc2_scratch`` at offset 0, zeroed by the
# unique route-pack CTA before releasing ``_WS_ROUTE_READY``):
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

# Thread-0 scheduler cache bits (1 int32 register):
#   bits 0..10: rb + 1 (supports up to 2047 route blocks)
#   bit  11:    rot_ready observed
#   bit  12:    act_ready observed
_SC_TAG_MASK = 0x7FF
_SC_ROT_READY = 1 << 11
_SC_ACT_READY = 1 << 12

SM121_MUL1_DECODE_SUPPORTED_BITS = frozenset({2, MUL1_K2P5_BITS, 3, 4, 5})
SM121_MUL1_DECODE_SUPPORTED_ACTIVATIONS = frozenset(
    {"silu", "silu_v41", "silu_post_clamp", "situ"}
)

# Context-local opt-in/opt-out override for cross-family SM121 MUL1 routed decode.
_SM121_MUL1_ROUTED_DECODE_OVERRIDE: ContextVar[bool | None] = ContextVar(
    "b12x_sm121_mul1_routed_decode_override", default=None
)


@contextmanager
def sm121_mul1_routed_decode_override(enabled: bool | None) -> Iterator[None]:
    """Explicitly opt in (True) or out (False) of SM121 MUL1 routed decode dispatch."""
    tok = _SM121_MUL1_ROUTED_DECODE_OVERRIDE.set(
        None if enabled is None else bool(enabled)
    )
    try:
        yield
    finally:
        _SM121_MUL1_ROUTED_DECODE_OVERRIDE.reset(tok)


_A_SLAB_BYTES = 2048  # 8 rows x 128 FP16 = 2048 B.


def _align256(n: int) -> int:
    return ((int(n) + 255) // 256) * 256


def _compute_v41_fc2_scratch_layout(
    *,
    size_m: int,
    top_k: int,
    hidden_size: int,
    block_m: int,
    fc1_split_k: int,
    zero_hfma2: bool,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(ws_state_off, bm16_meta_off, bm16_routes_off, blk_sums_off, row_sum_stride, min_bytes)``."""
    max_routes = max(int(size_m) * int(top_k), 1)
    ws_state_off = 0
    bm16_meta_off = _align256(max_routes * 4)
    bm16_routes_off = bm16_meta_off + _align256(max_routes * 4)
    blk_sums_off = bm16_routes_off + _align256(max_routes * int(block_m) * 4)
    row_sum_stride = max_routes
    if zero_hfma2:
        rot_nblk = int(hidden_size) // 128
        blk_sums_bytes = row_sum_stride * (2 * int(fc1_split_k) + 1 + 2 * rot_nblk) * 4
        min_bytes = _align256(blk_sums_off + blk_sums_bytes)
    else:
        min_bytes = blk_sums_off
    return (
        ws_state_off,
        bm16_meta_off,
        bm16_routes_off,
        blk_sums_off,
        row_sum_stride,
        min_bytes,
    )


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
def _ld_global_i32(
    gmem_addr: Int64,
    *,
    loc=None,
    ip=None,
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_i32(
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
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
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
            has_side_effects=True,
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
            has_side_effects=True,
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
    b0: int = MUL1_K2P5_BITS,
    b1: int = 3,
    intermediate_size: int = 2304,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(a_off, a_off_g2, fold_off, zero16_off, ctrl_off, total_words)``."""
    tile_n = max(fc1_tile_n, fc2_tile_n)
    fold_bytes = 1024 if tile_n == 32 else 2048
    out_bytes = 8 * (tile_n + 8) * 2
    act_scratch_bytes = int(block_m) * (int(intermediate_size) // 128) * 4
    b_ring_g1 = max(
        stages_t0 * _b_stage_bytes_mul1(fc1_tile_n, b0),
        stages_t1 * _b_stage_bytes_mul1(fc1_tile_n, b1),
        stages_t0 * _b_stage_bytes_mul1(fc2_tile_n, b0),
        stages_t1 * _b_stage_bytes_mul1(fc2_tile_n, b1),
        fold_bytes if overlap_epilogue else 0,
    )
    a_off = ((b_ring_g1 + 127) // 128) * 128
    ba_g1 = a_off + a_stages * _A_SLAB_BYTES

    g2_st0 = min(stages_t0, g2_stages_cap)
    g2_st1 = min(stages_t1, g2_stages_cap)
    b_ring_g2 = max(
        g2_st0 * _b_stage_bytes_mul1(fc1_tile_n, b0),
        g2_st1 * _b_stage_bytes_mul1(fc1_tile_n, b1),
        g2_st0 * _b_stage_bytes_mul1(fc2_tile_n, b0),
        g2_st1 * _b_stage_bytes_mul1(fc2_tile_n, b1),
        fold_bytes if overlap_epilogue else 0,
    )
    a_off_g2 = ((b_ring_g2 + 127) // 128) * 128
    ba_g2 = (a_off_g2 + max(g2_st0, g2_st1) * (2 * _A_SLAB_BYTES)) if block_m == 16 else 0

    if overlap_epilogue:
        fold_off = 0
        zero16_off = ((max(ba_g1, ba_g2, out_bytes, act_scratch_bytes) + 15) // 16) * 16
    else:
        fold_off = ((max(ba_g1, ba_g2, act_scratch_bytes) + 127) // 128) * 128
        zero16_off = ((max(fold_off + fold_bytes, out_bytes) + 15) // 16) * 16
    ctrl_off = zero16_off + 16
    total_bytes = max(((ctrl_off + 48 + 15) // 16) * 16, _ROUTE_SMEM_BYTES)
    total_bytes = ((total_bytes + 127) // 128) * 128
    return a_off, a_off_g2, fold_off, zero16_off, ctrl_off, total_bytes // 4


@dsl_user_op
def _dequant_mul1_k2_raw(
    aw: Uint32,
    bw: Uint32,
    s2: Int32,
    zero_hfma2: cutlass.Constexpr[bool] = False,
    *,
    loc=None,
    ip=None,
):
    """Fused 4-temp zero-SGXT MUL1 K=2 (bits=2) decode from (aw, bw, s2).

    All 8 weights span 30 bits in a single 32-bit shifted window ``lo``.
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
    asm = f"""{{
        .reg .b32 lo, t0, t1, t2, t3;
        .reg .b32 ones, acc;
        {fma_decls}
        shf.r.wrap.b32 lo, $5, $4, $6;
        mov.b32 ones, 0x01010101;
        mov.b32 acc, {acc_hex};
        {fma_inits}
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 2;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 4;  and.b32 t1, t1, 0xffff;
        shr.u32 t0, lo, 6;  and.b32 t0, t0, 0xffff;
        mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
        mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
        mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
        mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
        {pack_a}
        prmt.b32 t3, lo, 0, 0x4421;
        shr.u32 t2, lo, 10; and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 12; and.b32 t1, t1, 0xffff;
        shr.u32 t0, lo, 14; and.b32 t0, t0, 0xffff;
        mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
        mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
        mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
        mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
        {pack_b}
    }}"""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(aw).ir_value(loc=loc, ip=ip),
            Uint32(bw).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=r,=r,r,r,r",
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
def _dequant_mul1_k4_raw(
    bw: Uint32,
    prev_lane: Int32,
    zero_hfma2: cutlass.Constexpr[bool] = False,
    *,
    loc=None,
    ip=None,
):
    """Fused 4-temp zero-SGXT MUL1 K=4 (bits=4) decode from lane word ``bw`` + shuffled ``aw``.

    Overlaps the single warp shuffle ``aw = shfl(bw, prev_lane)`` behind ``w4..w7``
    dequant and avoids any second SMEM load per 16x16 tile.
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
    asm = f"""{{
        .reg .b32 aw, s4, t4, t8, t0, t1, t2, t3;
        .reg .b32 ones, acc;
        {fma_decls}
        shfl.sync.idx.b32 aw, $4, $5, 0x1f, 0xffffffff;
        shr.u32 s4, $4, 4;
        mov.b32 ones, 0x01010101;
        mov.b32 acc, {acc_hex};
        {fma_inits}
        and.b32 t3, $4, 0xffff;
        and.b32 t2, s4, 0xffff;
        prmt.b32 t1, $4, 0, 0x4421;
        prmt.b32 t0, s4, 0, 0x4421;
        mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
        mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
        mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
        mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
        {pack_a}
        prmt.b32 t3, $4, 0, 0x4432;
        shf.r.wrap.b32 t4, $4, aw, 20;
        shf.r.wrap.b32 t8, $4, aw, 24;
        and.b32 t2, t4, 0xffff;
        and.b32 t1, t8, 0xffff;
        prmt.b32 t0, t4, 0, 0x4421;
        mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
        mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
        mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
        mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
        {pack_b}
    }}"""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(bw).ir_value(loc=loc, ip=ip),
            Int32(prev_lane).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=&r,=&r,r,r",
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
def _dequant_mul1_k5_raw(
    u0: Uint32,
    u1: Uint32,
    s2: Int32,
    prev_lane: Int32,
    is_r0: Int32,
    zero_hfma2: cutlass.Constexpr[bool] = False,
    *,
    loc=None,
    ip=None,
):
    """Fused 4-temp zero-SGXT MUL1 K=5 (bits=5) decode from 2 adjacent ring words + 1 warp shuffle."""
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
    asm = f"""{{
        .reg .pred p_r0;
        .reg .b32 src, wp, lo, hi, wb, t0, t1, t2, t3;
        .reg .b32 ones, acc;
        {fma_decls}
        setp.ne.u32 p_r0, $8, 0;
        selp.b32 src, $4, $5, p_r0;
        shfl.sync.idx.b32 wp, src, $7, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, $5, $4, $6;
        mov.b32 ones, 0x01010101;
        mov.b32 acc, {acc_hex};
        {fma_inits}
        and.b32 t3, lo, 0xffff;
        shr.u32 t2, lo, 5;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, lo, 10; and.b32 t1, t1, 0xffff;
        shr.u32 t0, lo, 15; and.b32 t0, t0, 0xffff;
        mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
        mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
        mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
        mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
        {pack_a}
        shf.r.wrap.b32 hi, $4, wp, $6;
        shf.r.wrap.b32 wb, lo, hi, 20;
        and.b32 t3, wb, 0xffff;
        shr.u32 t2, wb, 5;  and.b32 t2, t2, 0xffff;
        shr.u32 t1, wb, 10; and.b32 t1, t1, 0xffff;
        shr.u32 t0, wb, 15; and.b32 t0, t0, 0xffff;
        mul.lo.u32 t3, t3, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t3, t3, ones, acc;
        mul.lo.u32 t2, t2, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t2, t2, ones, acc;
        mul.lo.u32 t1, t1, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t1, t1, ones, acc;
        mul.lo.u32 t0, t0, {MUL1_MULTIPLIER:#x}; dp4a.u32.u32 t0, t0, ones, acc;
        {pack_b}
    }}"""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
            Int32(prev_lane).ir_value(loc=loc, ip=ip),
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
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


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
def _mul1_lane_geom_n128(bits: cutlass.Constexpr[int], lane: Int32):
    """Return ``(g0_off_bytes, g1_off_bytes, s2, s2_a, s2_b)`` for MUL1 K in {2, 2.5, 3, 4, 5}."""
    if cutlass.const_expr(bits == MUL1_K2P5_BITS or bits == 3):
        return _mul1_lane_geom(bits, lane)
    if cutlass.const_expr(bits == 2):
        ia, ib, s2, _ = trellis256_lane_geom_bits(lane, 0, 8, 2)
        return ia * Int32(4), ib * Int32(4), s2, Int32(0), Int32(0)
    if cutlass.const_expr(bits == 4):
        prev_lane = (lane - Int32(1)) & Int32(31)
        return lane * Int32(4), Int32(0), prev_lane, Int32(0), Int32(0)
    # bits == 5: 40-word ring, 2 adjacent SMEM loads (u0, u1) + 1 warp shuffle.
    q = lane >> Int32(2)
    r = lane & Int32(3)
    widx = q * Int32(5) + r
    s2 = (Int32(3) - r) * Int32(8)
    prev_lane = (lane - Int32(1)) & Int32(31)
    is_r0 = (r == Int32(0)).to(Int32)
    return widx * Int32(4), (widx + Int32(1)) * Int32(4), s2, prev_lane, is_r0


@cute.jit
def _dequant_mul1_words_n128(
    bits: cutlass.Constexpr[int],
    aw: Uint32,
    bw: Uint32,
    s2: Int32,
    s2_a: Int32,
    s2_b: Int32,
    zero_hfma2: cutlass.Constexpr[bool],
    opt_extract: cutlass.Constexpr[bool],
):
    if cutlass.const_expr(bits == MUL1_K2P5_BITS or bits == 3):
        return _dequant_mul1_words(bits, aw, bw, s2, s2_a, s2_b, zero_hfma2, opt_extract)
    if cutlass.const_expr(bits == 2):
        return _dequant_mul1_k2_raw(aw, bw, s2, zero_hfma2)
    if cutlass.const_expr(bits == 4):
        return _dequant_mul1_k4_raw(aw, s2, zero_hfma2)
    return _dequant_mul1_k5_raw(aw, bw, s2, s2_a, s2_b, zero_hfma2)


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
        if cutlass.const_expr(bits != 4):
            bw_cur.append(ld_shared_u32(tb + g1_off))

    for s_idx in cutlass.range_constexpr(4):
        bw_0 = Uint32(0) if cutlass.const_expr(bits == 4) else bw_cur[0]
        o0_0, o1_0, o2_0, o3_0 = _dequant_mul1_words_n128(
            bits, aw_cur[0], bw_0, s2, s2_a, s2_b, zero_hfma2, opt_extract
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
                if cutlass.const_expr(bits != 4):
                    bw_nxt.append(ld_shared_u32(tb_n + g1_off))

        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            acc[0][0], acc[1][0], acc[2][0], acc[3][0],
            o0_0, o2_0, o1_0, o3_0, a0_cur, a1_cur,
        )
        acc[0][0], acc[1][0], acc[2][0], acc[3][0] = d0, d1, d2, d3

        for jj in cutlass.range_constexpr(1, n_frags):
            bw_j = Uint32(0) if cutlass.const_expr(bits == 4) else bw_cur[jj]
            o0, o1, o2, o3 = _dequant_mul1_words_n128(
                bits, aw_cur[jj], bw_j, s2, s2_a, s2_b, zero_hfma2, opt_extract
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
            aw_cur = aw_nxt
            if cutlass.const_expr(bits != 4):
                bw_cur = bw_nxt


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
        if cutlass.const_expr(bits != 4):
            bw_cur.append(ld_shared_u32(tb + g1_off))

    for s_idx in cutlass.range_constexpr(4):
        bw_0 = Uint32(0) if cutlass.const_expr(bits == 4) else bw_cur[0]
        o0_0, o1_0, o2_0, o3_0 = _dequant_mul1_words_n128(
            bits, aw_cur[0], bw_0, s2, s2_a, s2_b, zero_hfma2, opt_extract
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
                if cutlass.const_expr(bits != 4):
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
            bw_j = Uint32(0) if cutlass.const_expr(bits == 4) else bw_cur[jj]
            o0, o1, o2, o3 = _dequant_mul1_words_n128(
                bits, aw_cur[jj], bw_j, s2, s2_a, s2_b, zero_hfma2, opt_extract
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
            aw_cur = aw_nxt
            if cutlass.const_expr(bits != 4):
                bw_cur = bw_nxt


# ---------------------------------------------------------------------------
# Production SM121 Persistent MUL1 K in {2, 2.5, 3, 4, 5} Decode Kernel
# ---------------------------------------------------------------------------

class W4A16MixedTrellisV41Mul1SM121Decode(W4A16MixedTrellisKernel):
    """SM121 (GB10 Spark) persistent inline-route-pack + ROT/FC1(Split-K)/ACT/FC2 decode kernel."""

    KERNEL_VERSION = 7

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        descriptor_bits: int = 9,
        live_rows: bool = False,
    ):
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            descriptor_bits=descriptor_bits,
            paired_boundary=None,
            compact_weights=False,
            token_major_rotation=False,
        )
        act = str(self.driver.activation).strip().lower()
        b0 = int(self.tier0.trellis_bits)
        b1 = int(self.tier1.trellis_bits)
        total_experts = int(self.tier0.num_experts) + int(self.tier1.num_experts)
        if (
            self.tier0.trellis_codebook != MUL1
            or self.tier1.trellis_codebook != MUL1
            or b0 not in SM121_MUL1_DECODE_SUPPORTED_BITS
            or b1 not in SM121_MUL1_DECODE_SUPPORTED_BITS
            or self.compact_weights
            or not self.driver.activation_is_gated
            or act not in SM121_MUL1_DECODE_SUPPORTED_ACTIVATIONS
            or int(self.hidden_size) < 128
            or int(self.hidden_size) % 128 != 0
            or int(self.intermediate_size) < 128
            or int(self.intermediate_size) % 128 != 0
            or not (1 <= int(self.top_k) <= 32)
            or not (1 <= int(self.size_m) <= 128)
            or total_experts > 2048
            or int(self.driver.moe_block_size) != 8
            or int(self.driver.fc2.moe_block_size) != 8
            or int(self.driver.fc2.schedule_route_block_factor) != 1
            or self.driver.direct_topk_routes
            or self.driver.fused_input_rotation
            or self.driver.broadcast_suh
            or self.driver.coupled_hadamard
            or self.driver.rotation_input_dtype != "bf16"
            or int(self.driver.fc1.tile_k) not in (64, 128)
            or int(self.driver.fc2.tile_k) not in (64, 128)
        ):
            raise ValueError(
                "W4A16MixedTrellisV41Mul1SM121Decode requires MUL1 K in {2, 2.5, 3, 4, 5}, "
                "non-compact SM121 m8 gated decode geometry (128-aligned H/I, m in 1..128, top_k in 1..32)"
            )

        self.b0 = b0
        self.b1 = b1
        self.live_rows = bool(live_rows)
        self.has_swiglu_limit = bool(self.driver.has_swiglu_limit)
        self.swiglu_limit = float(self.driver.swiglu_limit) if self.has_swiglu_limit else 0.0
        self.activation_is_situ = bool(self.driver.activation_is_situ)
        self.activation_is_post_clamp = bool(self.driver.activation_is_post_clamp)
        self.sc_tag_mask = _SC_TAG_MASK if int(self.size_m) * int(self.top_k) <= 2047 else 0xFFFF
        self.sc_rot_ready = _SC_ROT_READY if self.sc_tag_mask == _SC_TAG_MASK else (1 << 16)
        self.sc_act_ready = _SC_ACT_READY if self.sc_tag_mask == _SC_TAG_MASK else (1 << 17)
        self.block_m = 16
        self.in_kernel_sum = False
        self.fc1_tile_n = 64
        self.fc2_tile_n = 64
        rot_nblk = int(self.hidden_size) // 128
        fc1_n_tiles = (2 * int(self.intermediate_size)) // self.fc1_tile_n
        if fc1_n_tiles > _ST_FC1_MASK:
            raise ValueError(
                f"W4A16MixedTrellisV41Mul1SM121Decode intermediate_size={self.intermediate_size} "
                f"exceeds 10-bit FC1 completion counter ({fc1_n_tiles} > {_ST_FC1_MASK})"
            )
        prefer_sk2 = (
            (int(self.hidden_size) < 2048 and int(self.intermediate_size) >= 512)
            or (int(self.hidden_size) <= 2048 and int(self.intermediate_size) >= 768)
        )
        if not prefer_sk2 and rot_nblk % 4 == 0 and fc1_n_tiles * 4 <= _ST_FC1_MASK:
            fc1_split_k = 4
        elif rot_nblk % 2 == 0 and fc1_n_tiles * 2 <= _ST_FC1_MASK:
            fc1_split_k = 2
        else:
            fc1_split_k = 1
        self.fc1_split_k = fc1_split_k
        max_b = max(
            3 if self.b0 == MUL1_K2P5_BITS else self.b0,
            3 if self.b1 == MUL1_K2P5_BITS else self.b1,
        )
        self.single_tile = True
        self.overlap_epilogue = True
        self.ctas_per_sm = 3 if int(self.intermediate_size) <= 384 else 2
        if self.ctas_per_sm == 3 and max_b >= 4:
            st = 5 if max_b == 4 else 4
            self.stages_t0 = st
            self.stages_t1 = st
            self.a_stages = st
            self.g2_stages_cap = 3
        else:
            self.stages_t0 = 6
            self.stages_t1 = 6
            self.a_stages = 6
            self.g2_stages_cap = 4
        self.rot_splits = max(1, min((rot_nblk + 3) // 4, 16))
        self.fc1_chunk_max = 1
        self.fc2_chunk_max = 1
        self.batch_blocks = 0
        self.wait_nanosleep = 16
        self.zero_hfma2 = False
        self.opt_extract = True
        self.contig_b_load = False
        self.wave_c3_throttle = False
        self.low_m_tile_n32_thresh = 0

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
            self.b0,
            self.b1,
            self.intermediate_size,
        )
        smem_bytes = self.smem_words * 4 + 1024
        max_fit = max(1, 102400 // smem_bytes)
        if self.ctas_per_sm > max_fit:
            self.ctas_per_sm = max_fit
        self.persistent_ctas_per_sm = self.ctas_per_sm
        self.cta_threads = 128
        self.shared_words = self.smem_words

        (
            self.ws_state_off,
            self.bm16_meta_off,
            self.bm16_routes_off,
            self.blk_sums_off,
            self.row_sum_stride,
            self.fc2_scratch_min_bytes,
        ) = _compute_v41_fc2_scratch_layout(
            size_m=self.size_m,
            top_k=self.top_k,
            hidden_size=self.hidden_size,
            block_m=self.block_m,
            fc1_split_k=self.fc1_split_k,
            zero_hfma2=self.zero_hfma2,
        )

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "v41_mul1_sm121_decode",
                self.KERNEL_VERSION,
                self.b0,
                self.b1,
                self.live_rows,
                self.has_swiglu_limit,
                self.swiglu_limit,
                self.activation_is_situ,
                self.activation_is_post_clamp,
                self.sc_tag_mask,
                self.block_m,
                self.fc1_split_k,
                self.fc1_tile_n,
                self.fc2_tile_n,
                self.stages_t0,
                self.stages_t1,
                self.a_stages,
                self.persistent_ctas_per_sm,
                self.rot_splits,
                self.wait_nanosleep,
                self.zero_hfma2,
                self.opt_extract,
                self.contig_b_load,
                self.overlap_epilogue,
                self.g2_stages_cap,
                self.row_sum_stride,
                self.fc2_scratch_min_bytes,
            ),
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
        ig1 = gh1 * svg1
        iu1 = uh1 * svu1
        ig2 = gh2 * svg2
        iu2 = uh2 * svu2
        ig3 = gh3 * svg3
        iu3 = uh3 * svu3
        if cutlass.const_expr(self.has_swiglu_limit):
            if cutlass.const_expr(not self.activation_is_post_clamp):
                if ig0 > lim:
                    ig0 = lim
                if ig1 > lim:
                    ig1 = lim
                if ig2 > lim:
                    ig2 = lim
                if ig3 > lim:
                    ig3 = lim
            if iu0 > lim:
                iu0 = lim
            if iu0 < nlim:
                iu0 = nlim
            if iu1 > lim:
                iu1 = lim
            if iu1 < nlim:
                iu1 = nlim
            if iu2 > lim:
                iu2 = lim
            if iu2 < nlim:
                iu2 = nlim
            if iu3 > lim:
                iu3 = lim
            if iu3 < nlim:
                iu3 = nlim

        if cutlass.const_expr(self.activation_is_situ):
            beta = cutlass.Float32(SITU_DEFAULT_BETA)
            inv_beta = cutlass.Float32(1.0 / SITU_DEFAULT_BETA)
            linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)
            a0 = (
                beta
                * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math)
                * self.driver._sigmoid_f32(ig0)
                * linear_beta
                * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math)
                * sd0
            )
            a1 = (
                beta
                * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math)
                * self.driver._sigmoid_f32(ig1)
                * linear_beta
                * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math)
                * sd1
            )
            a2 = (
                beta
                * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math)
                * self.driver._sigmoid_f32(ig2)
                * linear_beta
                * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math)
                * sd2
            )
            a3 = (
                beta
                * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math)
                * self.driver._sigmoid_f32(ig3)
                * linear_beta
                * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math)
                * sd3
            )
        elif cutlass.const_expr(self.activation_is_post_clamp):
            one = cutlass.Float32(1.0)
            s0 = ig0 / (one + cute.math.exp(-ig0, fastmath=False))
            s1 = ig1 / (one + cute.math.exp(-ig1, fastmath=False))
            s2 = ig2 / (one + cute.math.exp(-ig2, fastmath=False))
            s3 = ig3 / (one + cute.math.exp(-ig3, fastmath=False))
            if s0 > lim:
                s0 = lim
            if s1 > lim:
                s1 = lim
            if s2 > lim:
                s2 = lim
            if s3 > lim:
                s3 = lim
            a0 = s0 * iu0 * sd0
            a1 = s1 * iu1 * sd1
            a2 = s2 * iu2 * sd2
            a3 = s3 * iu3 * sd3
        else:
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
            nblk_c = self.intermediate_size // 128
            cute.arch.sync_threads()
            r_idx = warp_id
            while r_idx < valid_rows:
                route_r = cute.arch.shuffle_sync(route_lane, r_idx)
                vs = cutlass.Float32(0.0)
                if cutlass.const_expr(nblk_c <= 32):
                    if lane < nblk:
                        vs = _ld_shared_f32(smem_base + (r_idx * nblk + lane) * Int32(4))
                else:
                    for b_off in cutlass.range_constexpr(0, nblk_c, 32):
                        bi = lane + Int32(b_off)
                        if bi < nblk:
                            vs = vs + _ld_shared_f32(smem_base + (r_idx * nblk + bi) * Int32(4))
                for d in cutlass.range_constexpr(5):
                    vs = vs + cute.arch.shuffle_sync_bfly(vs, offset=(1 << d))
                if lane == Int32(0):
                    _st_global_f32(act_row_sum_base + Int64(route_r) * Int64(4), vs)
                r_idx += Int32(4)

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
        g0_off, g1_off, s2, s2_a, s2_b = _mul1_lane_geom_n128(bits, lane)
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
        g0_off, g1_off, s2, s2_a, s2_b = _mul1_lane_geom_n128(bits, lane)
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
        bm16_routes_base: Int64,
        bm16_meta_base: Int64,
        ws_state_base: Int64,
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
                        _st_global_i32(
                            bm16_meta_base + Int64(my_blk) * Int64(4),
                            ex_w | (cnt_w << Int32(16)),
                        )
                    if ex_w >= Int32(0):
                        _st_global_i32(
                            bm16_routes_base
                            + Int64(my_blk * Int32(self.block_m) + rank_w) * Int64(4),
                            lane,
                        )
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
                rdy_fast = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 28))
                tot_fast = (rdy_fast & Int32(0xFFFF)) - Int32(1)
                if tid < tot_fast:
                    _st_global_relaxed_gpu_i32(
                        ws_state_base + Int64(tid) * Int64(4), Int32(0)
                    )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_global_release_gpu_i32(
                        ws_base + Int64(_WS_ROUTE_READY * 4),
                        rdy_fast,
                    )

        if done_fast == Int32(0):
            i = tid
            while i < total_experts:
                st_shared_i32(smem_base + i * Int32(4), Int32(0))
                i += Int32(128)
            cute.arch.sync_threads()

            use_loop = Int32(0)
            if cutlass.const_expr(self.size_m * self.top_k > 384):
                use_loop = (live_routes > Int32(384)).to(Int32)

            ex0 = Int32(-1)
            ex1 = Int32(-1)
            ex2 = Int32(-1)
            r0 = tid
            r1 = tid + Int32(128)
            r2 = tid + Int32(256)
            if cutlass.const_expr(self.size_m * self.top_k > 384) and use_loop != Int32(0):
                r = tid
                while r < live_routes:
                    raw_r = raw_topk_ids[r].to(Int32)
                    if raw_r >= Int32(0) and raw_r < route_num_experts:
                        e_r = global_to_combined[raw_r].to(Int32)
                        if e_r >= Int32(0) and e_r < total_experts:
                            _atomic_add_shared_i32(smem_base + e_r * Int32(4), Int32(1))
                    r += Int32(128)
            else:
                if r0 < live_routes:
                    raw0 = raw_topk_ids[r0].to(Int32)
                    if raw0 >= Int32(0) and raw0 < route_num_experts:
                        e0 = global_to_combined[raw0].to(Int32)
                        if e0 >= Int32(0) and e0 < total_experts:
                            ex0 = e0
                            _atomic_add_shared_i32(smem_base + e0 * Int32(4), Int32(1))
                if r1 < live_routes:
                    raw1 = raw_topk_ids[r1].to(Int32)
                    if raw1 >= Int32(0) and raw1 < route_num_experts:
                        e1 = global_to_combined[raw1].to(Int32)
                        if e1 >= Int32(0) and e1 < total_experts:
                            ex1 = e1
                            _atomic_add_shared_i32(smem_base + e1 * Int32(4), Int32(1))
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
                        _st_global_i32(
                            bm16_meta_base + Int64(run_blk + b) * Int64(4),
                            packed_meta,
                        )
                        b += Int32(1)
                    run_blk += nb
                e += Int32(1)
            g2_w = (_vote_ballot_u32(local_has_g2) != Uint32(0)).to(Int32)
            if lane == Int32(0):
                st_shared_i32(scan_base + Int32(16) + warp_id * Int32(4), g2_w)
            cute.arch.sync_threads()

            if cutlass.const_expr(self.size_m * self.top_k > 384) and use_loop != Int32(0):
                r = tid
                while r < live_routes:
                    raw_r = raw_topk_ids[r].to(Int32)
                    if raw_r >= Int32(0) and raw_r < route_num_experts:
                        e_r = global_to_combined[raw_r].to(Int32)
                        if e_r >= Int32(0) and e_r < total_experts:
                            old_r = _atomic_add_shared_i32(smem_base + e_r * Int32(4), Int32(1))
                            rb_r = (old_r >> Int32(16)) + ((old_r & Int32(0xFFFF)) >> Int32(bm_shift))
                            sl_r = old_r & Int32(bm_mask)
                            _st_global_i32(
                                bm16_routes_base
                                + Int64(rb_r * Int32(self.block_m) + sl_r) * Int64(4),
                                r,
                            )
                    r += Int32(128)
            else:
                if ex0 >= Int32(0):
                    old0 = _atomic_add_shared_i32(smem_base + ex0 * Int32(4), Int32(1))
                    rb0 = (old0 >> Int32(16)) + ((old0 & Int32(0xFFFF)) >> Int32(bm_shift))
                    sl0 = old0 & Int32(bm_mask)
                    _st_global_i32(
                        bm16_routes_base
                        + Int64(rb0 * Int32(self.block_m) + sl0) * Int64(4),
                        r0,
                    )
                if ex1 >= Int32(0):
                    old1 = _atomic_add_shared_i32(smem_base + ex1 * Int32(4), Int32(1))
                    rb1 = (old1 >> Int32(16)) + ((old1 & Int32(0xFFFF)) >> Int32(bm_shift))
                    sl1 = old1 & Int32(bm_mask)
                    _st_global_i32(
                        bm16_routes_base
                        + Int64(rb1 * Int32(self.block_m) + sl1) * Int64(4),
                        r1,
                    )
                if ex2 >= Int32(0):
                    old2 = _atomic_add_shared_i32(smem_base + ex2 * Int32(4), Int32(1))
                    rb2 = (old2 >> Int32(16)) + ((old2 & Int32(0xFFFF)) >> Int32(bm_shift))
                    sl2 = old2 & Int32(bm_mask)
                    _st_global_i32(
                        bm16_routes_base
                        + Int64(rb2 * Int32(self.block_m) + sl2) * Int64(4),
                        r2,
                    )

            zi = tid
            while zi < total_blocks:
                _st_global_relaxed_gpu_i32(ws_state_base + Int64(zi) * Int64(4), Int32(0))
                zi += Int32(128)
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

    @cute.jit
    def _persistent_body(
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
        fc2_scratch: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        raw_topk_ids: cute.Tensor,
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        w_n = warp_id & Int32(1)
        warp_row = warp_id >> Int32(1)
        eff_m = load_live_rows(active_m, live_rows_ptr)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.smem_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        ws_base = get_ptr_as_int64(workspace, Int64(0))
        scratch_base = get_ptr_as_int64(fc2_scratch, Int64(0))
        ws_state_base = scratch_base + Int64(self.ws_state_off)
        bm16_meta_base = scratch_base + Int64(self.bm16_meta_off)
        bm16_routes_base = scratch_base + Int64(self.bm16_routes_off)
        blk_sums_base = scratch_base + Int64(self.blk_sums_off)
        total_experts = tier0_num_experts + tier1_num_experts
        live_routes = eff_m * Int32(self.top_k)

        # Phase -1: Deadlock-free inline SMEM route packing by whoever arrives first.
        if tid == Int32(0):
            claim = _atomic_add_relaxed_gpu_i32(
                ws_base + Int64(_WS_ROUTE_CLAIM * 4), Int32(1)
            )
            st_shared_i32(smem_base + Int32(self.ctrl_off + 16), (claim == Int32(0)).to(Int32))
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
            self._inline_route_pack(
                raw_topk_ids, global_to_combined, bm16_routes_base,
                bm16_meta_base, ws_state_base, ws_base, smem_base, tid, warp_id, lane,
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

        if actual_blocks > Int32(0):
            fc1_half_tiles = self.intermediate_size // self.fc1_tile_n
            fc1_n_tiles = 2 * fc1_half_tiles
            fc2_n_tiles = self.hidden_size // self.fc2_tile_n
            rot_nblk = self.hidden_size // 128
            fc1_k_slabs = (self.hidden_size // 128) // self.fc1_split_k
            row_sum_stride = self.row_sum_stride
            act_row_sum_base = blk_sums_base + Int64(2 * self.fc1_split_k * row_sum_stride * 4)
            rot_scratch_base = blk_sums_base + Int64((2 * self.fc1_split_k + 1) * row_sum_stride * 4)

            use_fc1_n32 = Int32(0)
            if cutlass.const_expr(
                self.low_m_tile_n32_thresh > 0
                and self.fc1_tile_n == 64
                and self.fc1_split_k == 1
                and self.single_tile
            ):
                use_fc1_n32 = (
                    has_g2 == Int32(0)
                    and actual_blocks <= Int32(self.low_m_tile_n32_thresh)
                ).to(Int32)

            # Exact-divisor adaptive rot_splits (10 / 5 / 2 / 1 for H/128 = 40):
            eff_rot_splits = Int32(self.rot_splits)
            if actual_blocks > Int32(48):
                eff_rot_splits = Int32(1)
            elif actual_blocks > Int32(24) and eff_rot_splits > Int32(2):
                eff_rot_splits = Int32(2)
            elif actual_blocks > Int32(12) and eff_rot_splits > Int32(5):
                eff_rot_splits = Int32(5)
            blks_per_chunk = (Int32(rot_nblk) + eff_rot_splits - Int32(1)) // eff_rot_splits
            rot_ready_val = eff_rot_splits * Int32(_ST_ROT_STEP)

            fc1_chunk = Int32(1)
            fc1_n_tasks = Int32(fc1_n_tiles)
            fc1_tasks_per_block = Int32(fc1_n_tiles * self.fc1_split_k)
            fc2_chunk = Int32(1)
            fc2_tasks_per_block = Int32(fc2_n_tiles)

            tasks_per_block = eff_rot_splits + fc1_tasks_per_block + fc2_tasks_per_block
            total_moe_tasks = actual_blocks * tasks_per_block

            active_ctas = persistent_ctas
            if total_moe_tasks < active_ctas:
                active_ctas = total_moe_tasks

            if cta < active_ctas:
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
                            b_rot = actual_blocks * eff_rot_splits
                            b_fc1 = actual_blocks * fc1_tasks_per_block
                            kind_d = Int32(0)
                            rb_t = Int32(0)
                            sub_t = Int32(0)
                            if g < b_rot:
                                rb_t = g // eff_rot_splits
                                kind_d = Int32(0)
                                sub_t = g - rb_t * eff_rot_splits
                            elif g < b_rot + b_fc1:
                                t = g - b_rot
                                rb_t = t // fc1_tasks_per_block
                                kind_d = Int32(1)
                                sub_t = t - rb_t * fc1_tasks_per_block
                            else:
                                t = g - b_rot - b_fc1
                                rb_t = t // fc2_tasks_per_block
                                kind_d = Int32(2)
                                sub_t = t - rb_t * fc2_tasks_per_block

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
                                if (cache & Int32(self.sc_tag_mask)) != rb_t + Int32(1):
                                    cache = rb_t + Int32(1)
                                rot_rdy = ((cache & Int32(self.sc_rot_ready)) != Int32(0)).to(Int32)
                                if rot_rdy == Int32(0):
                                    st_val = _ld_global_acquire_gpu_i32(
                                        ws_state_base + Int64(rb_t) * Int64(4)
                                    )
                                    if cutlass.const_expr(self.zero_hfma2):
                                        if (st_val & Int32(_ST_ROT_DONE)) != Int32(0):
                                            rot_rdy = Int32(1)
                                            cache = cache | Int32(self.sc_rot_ready)
                                    else:
                                        if (st_val & Int32(_ST_ROT_MASK)) == rot_ready_val:
                                            rot_rdy = Int32(1)
                                            cache = cache | Int32(self.sc_rot_ready)
                                action_d = Int32(_ACT_FC1)
                                arg0_d = rb_t
                                arg1_d = (ks_t << Int32(16)) | nt_t
                                arg2_d = rot_rdy
                            else:
                                nt_t = sub_t * fc2_chunk
                                if (cache & Int32(self.sc_tag_mask)) != rb_t + Int32(1):
                                    cache = rb_t + Int32(1)
                                act_rdy = ((cache & Int32(self.sc_act_ready)) != Int32(0)).to(Int32)
                                if act_rdy == Int32(0):
                                    st_val = _ld_global_acquire_gpu_i32(
                                        ws_state_base + Int64(rb_t) * Int64(4)
                                    )
                                    if (st_val & Int32(_ST_ACT_READY)) != Int32(0):
                                        act_rdy = Int32(1)
                                        cache = cache | Int32(self.sc_act_ready)
                                pdl_now = (g + active_ctas >= total_moe_tasks).to(Int32)
                                action_d = Int32(_ACT_FC2)
                                arg0_d = rb_t
                                arg1_d = nt_t
                                arg2_d = act_rdy | (pdl_now << Int32(1))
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
                    elif action == Int32(_ACT_ROT):
                        meta = _ld_global_i32(bm16_meta_base + Int64(rb) * Int64(4))
                        combined_expert = meta & Int32(0xFFFF)
                        valid_rows = (meta >> Int32(16)) & Int32(0xFF)
                        use_ef_rot = ((meta >> Int32(30)) & Int32(1)) ^ Int32(1)

                        route_lane = Int32(0)
                        if lane < valid_rows:
                            route_lane = _ld_global_i32(
                                bm16_routes_base
                                + Int64(rb * Int32(self.block_m) + lane) * Int64(4)
                            )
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
                                        vg = cutlass.Float32(0.0)
                                        vu = cutlass.Float32(0.0)
                                        for b_off in cutlass.range_constexpr(0, fc1_k_slabs, 32):
                                            in_b = (lane + Int32(b_off) < Int32(fc1_k_slabs)).to(Int32)
                                            vg = vg + _ld_global_cg_f32_pred(
                                                bg + Int64(lane + Int32(b_off)) * Int64(4),
                                                in_b,
                                            )
                                            vu = vu + _ld_global_cg_f32_pred(
                                                bu + Int64(lane + Int32(b_off)) * Int64(4),
                                                in_b,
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

                        meta = _ld_global_i32(bm16_meta_base + Int64(rb) * Int64(4))
                        combined_expert = meta & Int32(0xFFFF)
                        valid_rows = (meta >> Int32(16)) & Int32(0xFF)
                        use_evict_first = ((meta >> Int32(30)) & Int32(1)) ^ Int32(1)
                        b_l2_cur = b_l2_policy
                        if use_evict_first == Int32(0):
                            b_l2_cur = b_l2_unchanged

                        route_lane = Int32(0)
                        if lane < valid_rows:
                            route_lane = _ld_global_i32(
                                bm16_routes_base
                                + Int64(rb * Int32(self.block_m) + lane) * Int64(4)
                            )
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
                                        t_u32_0 = trellis_tile_u32(self.b0)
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
                                            32, self.b0, self.stages_t0,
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
                                        t_u32_1 = trellis_tile_u32(self.b1)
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
                                            32, self.b1, self.stages_t1,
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

                                    if cutlass.const_expr(self.b0 == self.b1):
                                        t_u32 = trellis_tile_u32(self.b0)
                                        b_base_p = get_ptr_as_int64(t0_w2, Int64(0))
                                        g_scale = cutlass.Float32(0.0)
                                        b_k16 = Int64(n16 * t_u32)
                                        b_tile = Int64(0)
                                        if is_t0:
                                            if is_fc1_rt != Int32(0):
                                                b_base_p = get_ptr_as_int64(t0_w13, Int64(0))
                                                g_scale = t0_w13_global[local_expert].to(cutlass.Float32)
                                                proj_u32 = Int64((self.hidden_size // 16) * half_n16 * t_u32)
                                                b_k16 = Int64(half_n16 * t_u32)
                                                plane_u32 = Int64(tier0_gate_experts) * proj_u32
                                                b_tile = (
                                                    Int64(proj) * plane_u32
                                                    + Int64(local_expert) * proj_u32
                                                    + Int64(local_n_tile) * Int64(cta_n_blocks * t_u32)
                                                )
                                                if cutlass.const_expr(self.fc1_split_k > 1):
                                                    b_tile = b_tile + k_slab_off_fc1 * Int64(8) * b_k16
                                            else:
                                                g_scale = t0_w2_global[local_expert].to(cutlass.Float32)
                                                exp_u32 = Int64((self.intermediate_size // 16) * n16 * t_u32)
                                                b_tile = (
                                                    Int64(local_expert) * exp_u32
                                                    + Int64(output_n_tile) * Int64(cta_n_blocks * t_u32)
                                                )
                                        else:
                                            b_base_p = get_ptr_as_int64(t1_w2, Int64(0))
                                            if is_fc1_rt != Int32(0):
                                                b_base_p = get_ptr_as_int64(t1_w13, Int64(0))
                                                g_scale = t1_w13_global[local_expert].to(cutlass.Float32)
                                                proj_u32 = Int64((self.hidden_size // 16) * half_n16 * t_u32)
                                                b_k16 = Int64(half_n16 * t_u32)
                                                plane_u32 = Int64(tier1_gate_experts) * proj_u32
                                                b_tile = (
                                                    Int64(proj) * plane_u32
                                                    + Int64(local_expert) * proj_u32
                                                    + Int64(local_n_tile) * Int64(cta_n_blocks * t_u32)
                                                )
                                                if cutlass.const_expr(self.fc1_split_k > 1):
                                                    b_tile = b_tile + k_slab_off_fc1 * Int64(8) * b_k16
                                            else:
                                                g_scale = t1_w2_global[local_expert].to(cutlass.Float32)
                                                exp_u32 = Int64((self.intermediate_size // 16) * n16 * t_u32)
                                                b_tile = (
                                                    Int64(local_expert) * exp_u32
                                                    + Int64(output_n_tile) * Int64(cta_n_blocks * t_u32)
                                                )
                                        self._run_gemm_chunk(
                                            self.fc1_tile_n, self.b0, self.stages_t0,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale, rs_cur_base,
                                            output_n_tile, n_chunk,
                                            a_tensor_base, b_base_p, b_tile, b_k16,
                                            k_slabs, a_route_lane, c_route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            pdl_flag,
                                        )
                                    elif is_t0:
                                        t_u32_0 = trellis_tile_u32(self.b0)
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
                                            self.fc1_tile_n, self.b0, self.stages_t0,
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
                                        t_u32_1 = trellis_tile_u32(self.b1)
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
                                            self.fc1_tile_n, self.b1, self.stages_t1,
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
                                        t_u32_0 = trellis_tile_u32(self.b0)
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
                                            self.fc1_tile_n, self.b0, self.stages_t0,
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
                                        t_u32_1 = trellis_tile_u32(self.b1)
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
                                            self.fc1_tile_n, self.b1, self.stages_t1,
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
                                        t_u32_0 = trellis_tile_u32(self.b0)
                                        b_base_0 = get_ptr_as_int64(t0_w2, Int64(0))
                                        g_scale_0 = t0_w2_global[local_expert].to(cutlass.Float32)
                                        exp_u32_0 = Int64((self.intermediate_size // 16) * n16 * t_u32_0)
                                        b_k16_0 = Int64(n16 * t_u32_0)
                                        b_tile_0 = (
                                            Int64(local_expert) * exp_u32_0
                                            + Int64(output_n_tile) * Int64(fc2_cta_n_blocks * t_u32_0)
                                        )
                                        self._run_gemm_chunk(
                                            self.fc2_tile_n, self.b0, self.stages_t0,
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
                                        t_u32_1 = trellis_tile_u32(self.b1)
                                        b_base_1 = get_ptr_as_int64(t1_w2, Int64(0))
                                        g_scale_1 = t1_w2_global[local_expert].to(cutlass.Float32)
                                        exp_u32_1 = Int64((self.intermediate_size // 16) * n16 * t_u32_1)
                                        b_k16_1 = Int64(n16 * t_u32_1)
                                        b_tile_1 = (
                                            Int64(local_expert) * exp_u32_1
                                            + Int64(output_n_tile) * Int64(fc2_cta_n_blocks * t_u32_1)
                                        )
                                        self._run_gemm_chunk(
                                            self.fc2_tile_n, self.b1, self.stages_t1,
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

        if pdl_signaled == Int32(0):
            cute.arch.griddepcontrol_launch_dependents()

        # ALL persistent_ctas CTAs join exit barrier; the unique last CTA resets workspace header.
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
            if tid < Int32(_WS_HEADER):
                _st_global_relaxed_gpu_i32(ws_base + Int64(tid) * Int64(4), Int32(0))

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
        fc2_scratch: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        raw_topk_ids: cute.Tensor,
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
        self._persistent_body(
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
            fc2_scratch,
            intermediate_rotations,
            workspace,
            raw_topk_ids,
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
            None,
        )

    @cute.kernel
    def persistent_kernel_live(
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
        fc2_scratch: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        raw_topk_ids: cute.Tensor,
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
        live_rows_ptr: cute.Pointer,
    ):
        self._persistent_body(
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
            fc2_scratch,
            intermediate_rotations,
            workspace,
            raw_topk_ids,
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
            live_rows_ptr,
        )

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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        t0_e = Int64(tier0_num_experts)
        t1_e = Int64(tier1_num_experts)
        tot_e = t0_e + t1_e
        h16 = Int64(self.hidden_size // 16)
        i16 = Int64(self.intermediate_size // 16)
        u0 = Int64(trellis_tile_u32(self.b0))
        u1 = Int64(trellis_tile_u32(self.b1))

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        rotation_input = flat(rotation_input_ptr, Int64(active_m) * Int64(self.hidden_size))
        gate_suh = flat(gate_suh_ptr, tot_e * Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, tot_e * Int64(self.hidden_size))
        t0_w13 = flat(t0_w13_ptr, (Int64(tier0_gate_experts) + Int64(tier0_up_experts)) * h16 * i16 * u0)
        t0_w2 = flat(t0_w2_ptr, Int64(tier0_fc2_experts) * i16 * h16 * u0)
        t0_w13_global = flat(t0_w13_global_ptr, t0_e)
        t0_w2_global = flat(t0_w2_global_ptr, Int64(tier0_fc2_experts))
        t1_w13 = flat(t1_w13_ptr, (Int64(tier1_gate_experts) + Int64(tier1_up_experts)) * h16 * i16 * u1)
        t1_w2 = flat(t1_w2_ptr, Int64(tier1_fc2_experts) * i16 * h16 * u1)
        t1_w13_global = flat(t1_w13_global_ptr, t1_e)
        t1_w2_global = flat(t1_w2_global_ptr, Int64(tier1_fc2_experts))
        intermediate_rotations = flat(
            intermediate_rotations_ptr, tot_e * Int64(3 * self.intermediate_size)
        )
        descriptor_map = flat(descriptor_map_ptr, Int64(3) * tot_e)
        global_to_combined = flat(global_to_combined_ptr, Int64(route_num_experts))

        runtime_sms = grid_x // Int32(self.blocks_per_sm)
        if runtime_sms < Int32(1):
            runtime_sms = Int32(1)
        persistent_ctas = runtime_sms * Int32(self.persistent_ctas_per_sm)

        if cutlass.const_expr(live_rows_ptr is None):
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
                fc2_scratch,
                intermediate_rotations,
                workspace,
                raw_topk_ids,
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
                min_blocks_per_mp=self.persistent_ctas_per_sm,
                use_pdl=True,
                stream=stream,
            )
        else:
            self.persistent_kernel_live(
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
                fc2_scratch,
                intermediate_rotations,
                workspace,
                raw_topk_ids,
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
                live_rows_ptr,
            ).launch(
                grid=(persistent_ctas, 1, 1),
                block=[128, 1, 1],
                min_blocks_per_mp=self.persistent_ctas_per_sm,
                use_pdl=True,
                stream=stream,
            )
