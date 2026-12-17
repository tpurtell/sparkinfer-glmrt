"""Native Kimi EXLR8-v4 PMUL1x-F16 K1.5 (1.5 bpw) CuTe DSL expert kernels.

Design contract (frozen in ``b12x.integration.cuteafd.pmul_contract``):
- Quantized persistent weight storage only: reads 48-byte packed K1.5 tiles
  inline from caller-owned ``uint8`` arenas via 64-bit byte offsets (safe past
  4 GiB). Zero dense, dequantized, or INT8 weight caches.
- Exact ``pmul1x-f16`` decode: 384-bit circular ring funnel shift
  (``shf.r.wrap.b32``) -> 4 consecutive 20-bit states -> exact centered FP16
  integer MMA B-fragments ``[-510, +502]`` / ``[-510, +492]`` via bit-exact
  IEEE FP16 ``0x6400`` offset + ``add.rn.f16x2`` (zero ``I2F.F16`` ops).
- Single-pass FC1 across all 28 K128 blocks (``H = 3584``): folds
  ``c * su_block`` (``c = FP16(0x1eee) = 0.00676727294921875``) in FP32 per
  K128 block, then fuses H128, ``svh``, exact Kimi ``Situ4_25``
  (``beta = 4.0``, ``linear_beta = 25.0`` via hardware ``tanh.approx.f32``),
  ``down.suh``, and down-input H128 into route-major FP16
  ``intermediate[route, u_local, 128]``. No global FC1 partial buffer.
  - Decode (``group_rows=16``): 256-thread high-occupancy CTA with 4-stage
    ``cp.async.bulk`` weight ring (3-ahead prefetch) + swizzled ``cp.async`` A
    staging + ``ldmatrix``.
  - Prefill/Segments (``group_rows=64``): 384-thread warp-specialized CTA
    (1 producer warpgroup + 2 consumer warpgroups for gate/up) with 3-stage
    coupled ``(A, W)`` ring supporting up to 6 M16 tiles (96 rows) via
    deterministic same-expert tail-group fusion, compact cursor load balancing
    across all SMs, and dynamic ``last_reader`` L2 eviction hints.
- FC2 down-projection over owned units ``0..unit_count[e]-1`` in ascending
  ``unit_map`` order, processing output block pairs (``N=256``):
  - When ``unit_limit <= 4`` (Spark TP6): pins ALL units of ``intermediate``
    in SMEM with a 4-stage power-of-2 W ring and O(1) direct group dispatch
    (zero cursor overhead, zero redundant ``intermediate`` reads).
  - When ``unit_limit > 4`` (RTX TP2): streams with a 4-stage coupled ring
    for ``<=4`` tiles and 2-stage ring for 5..8 tiles (up to 128 rows via
    even/odd same-expert pair fusion + compact cursor load balance).
  - Compact cursor load balancing across all SMs and parallel WG0+WG1 4-row
    bank-conflict-free FP32 SMEM staging emitting full coalesced 512B row
    stores while warp-uniformly skipping empty padded quarters.
- Reduce sums ``route_weights[row, k] * fc2[block, row*16 + k, :]`` in fixed
  ascending ``k = 0..15`` order with high-MLP aligned coalesced FP32 loads,
  applies inverse H128 and ``signs_out`` once per token, and stores exact
  ``float32`` (``Role.RTX`` / SM120) or ``bfloat16`` (``Role.SPARK`` / SM121).
- Strict bitwise ``spec == decode``: single invariant decode route across
  ``rows in 1..=64``, bitwise identical across decode, chunked 65..128,
  prefill, segments, and ``cta_limit``.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.intrinsics import (
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    create_l2_evict_first_policy,
    f16_mma_m16n8k16_f32,
    half2_to_float2_scaled,
    ld_global_b16,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_i32_relaxed,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v4_f32,
    st_shared_i32,
    u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.integration.cuteafd.pmul_contract import (
    CTAS_PER_SM,
    EXPERTS,
    HIDDEN,
    K_BLOCKS,
    PMUL_SCALE,
    SITU_BETA,
    SITU_LINEAR_BETA,
    TILE_BYTES,
    TOP_K,
    UNITS,
    Role,
    Schedule,
    geometry as contract_geometry,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from b12x.moe._shared.kernels.w4a16.exlr8 import signed_byte
from b12x.moe._shared.kernels.w4a16.exlr8_grouped import (
    ballot_sync_u32,
    bind_loop_i32,
    cp_async4_shared_global_cg_zfill,
    fma_rn_f32,
    ld_ring_u32_offset,
    ld_shared_v4_f32,
    ldmatrix_m8n8x4_b16_offset,
    shfl_sync_idx_i64,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import (
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _fence_proxy_async_shared_cta,
    _mbar_arrive,
    _mbar_arrive_expect_tx,
    _mbar_init,
    _mbar_wait,
)


# Warp-specialized register split (128 * 40 + 256 * 232 = 64,512 <= 65,536).
_WS_PRODUCER_THREADS = 128
_WS_CONSUMER_THREADS = 256
_WS_PRODUCER_REGS = 40
_WS_CONSUMER_REGS = 232
_FC2_PRODUCER_REGS = 48
_FC2_CONSUMER_REGS = 224
_WS_TILE_STAGES = 2

# K1.5 K128 block weight size: 64 tiles * 48 B = 3,072 B (16B aligned).
_K128_W_BYTES = 64 * TILE_BYTES  # 3072
_FC1_W_PAIR_BYTES = 2 * _K128_W_BYTES  # 6144 (gate + up)
_FC2_W_PAIR_BYTES = 2 * _K128_W_BYTES  # 6144 (2 contiguous down blocks)
_A_TILE_BYTES = 16 * 128 * 2  # 4096 (one M16 x K128 FP16 tile)

# Epilogue SMEM geometry:
# - Decode FC1 uses 8-row half-tile (stride 136 = 4352 B x 2).
# - WS prefill FC1 uses a single shared 8-row F32 buffer (stride 132 = 4224 B,
#   16B aligned, zero bank conflicts) via two-phase gate->up staging so ALL 8
#   consumer warps run H128 + SiTU + H128 + store in parallel while fitting
#   3 full 6-tile coupled stages in 97,280 B <= 100,352 B.
# - FC2 (both decode and WS prefill) uses a 4-row per-WG FP32 staging buffer
#   (stride 136 FP32 = 544 B -> 2,176 B/WG = 4,352 B total, 100% zero bank
#   conflicts!) so WG0 and WG1 run 100% in parallel and emit full coalesced
#   512B FP32 row stores while skipping empty padded 4-row quarters uniformly.
_EPI_STRIDE_F32 = 136
_EPI_HALF_BYTES = 8 * _EPI_STRIDE_F32 * 4  # 4352 B
_WS_EPI_STRIDE_F32 = 136
_WS_EPI_8ROW_BYTES = 8 * _WS_EPI_STRIDE_F32 * 4  # 4352 B (0 store bank conflicts!)
_FC2_EPI_STRIDE_F32 = 136  # 136 FP32 = 544 B (136 % 32 == 8 -> 0 bank conflicts!)
_FC2_EPI_WG_BYTES = 4 * _FC2_EPI_STRIDE_F32 * 4  # 2176 B (4 rows x 544 B)

# Exact IEEE FP32 FC2 partial row size: 128 x FP32 = 512 B/row.
_FC2_ROW_BYTES = 512


@dsl_user_op
def _f32x2_to_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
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
def _tanh_approx_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Single-instruction hardware tanh.approx.f32 (<= 2 ULP, full NaN propagation)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sigmoid_approx_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Overflow-free, branchless FP32 sigmoid preserving the exact negative tail.

    Evaluates ``e = exp(-|x|)`` via ``ex2.approx.f32`` and selects
    ``e / (1 + e)`` for ``x < 0`` and ``1 / (1 + e)`` for ``x >= 0``.
    Preserves the nonzero negative tail through FP32 range (unlike
    ``0.5 * tanh(x / 2) + 0.5``, which truncates to exact zero once
    ``tanh(x / 2)`` rounds to ``-1.0``), never overflows for large ``|x|``,
    and propagates ``NaN`` cleanly.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 nag, p, e, den, inv, neg_sig; .reg .pred is_neg; "
            "abs.f32 nag, $1; neg.f32 nag, nag; "
            "mul.rn.f32 p, nag, 0f3fb8aa3b; "
            "ex2.approx.f32 e, p; "
            "add.rn.f32 den, e, 0f3f800000; "
            "rcp.approx.f32 inv, den; "
            "mul.rn.f32 neg_sig, e, inv; "
            "setp.lt.f32 is_neg, $1, 0f00000000; "
            "selp.f32 $0, neg_sig, inv, is_neg; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bar_sync_consumers(*, loc=None, ip=None):
    """Named CTA barrier synchronizing only the 256 consumer threads (ID 1)."""
    llvm.inline_asm(
        None,
        [],
        "bar.sync 1, 256;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync_wg(bar_id: Int32, *, loc=None, ip=None):
    """Named CTA barrier for a 128-thread warpgroup (bar_id = 1 for WG0, 2 for WG1)."""
    llvm.inline_asm(
        None,
        [Int32(bar_id).ir_value(loc=loc, ip=ip)],
        "bar.sync $0, 128;",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync_prod(*, loc=None, ip=None):
    """Named CTA barrier for producer warpgroup (128 threads, ID 3)."""
    llvm.inline_asm(
        None,
        [],
        "bar.sync 3, 128;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async4_ca_zfill(
    smem_addr: Int32, gmem_addr: Int64, valid_copy: Int32, *, loc=None, ip=None
):
    """16B cp.async.ca with zero-fill when valid_copy == 0 (gmem_addr must be in-bounds)."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(valid_copy).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred q; .reg .b32 sz; setp.ne.b32 q, $2, 0; "
        "selp.b32 sz, 16, 0, q; cp.async.ca.shared.global [$0], [$1], 16, sz; }",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_v2_f32(smem_addr: Int32, v0: Float32, v1: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_b16(smem_addr: Int32, val: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.u16.u32 h, $1; st.shared.b16 [$0], h; }",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_b16_u32(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; ld.shared.b16 h, [$1]; cvt.u32.u16 $0, h; }",
            "=r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_cs_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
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
        "st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_bf16x4_cs(
    address: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 lo, hi; cvt.rn.bf16x2.f32 lo, $2, $1; "
        "cvt.rn.bf16x2.f32 hi, $4, $3; st.global.cs.v2.b32 [$0], {lo, hi}; }",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_v2_u32(
    addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_add_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    """Atomic global fetch-add (used strictly for CTA work-item claiming)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_lu_v4_f32_off(
    base_addr: Int64, byte_off: cutlass.Constexpr, *, loc=None, ip=None
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(base_addr).ir_value(loc=loc, ip=ip)],
        f"ld.global.lu.v4.f32 {{$0, $1, $2, $3}}, [$4 + {int(byte_off)}];",
        "=f,=f,=f,=f,l",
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
def _pmul_k1p5_decode_quad(
    w1: Uint32, w_prev: Uint32, s_last: Uint32, *, loc=None, ip=None
):
    """Extract 4 consecutive 20-bit PMUL1x-F16 states via one funnel shift and
    decode them to 4 exact centered FP16x2 MMA B-fragments ``(b0, b1, b2, b3)``.

    Uses bit-exact IEEE FP16 magic offset ``0x6400`` (``1024.0``) folded into
    ``dp4a.u32.u32`` + ``prmt.b32`` + ``add.rn.f16x2`` with ``0xe5fee5fe``
    (``-1534.0``), producing bit-identical FP16 outputs ``sum - 510`` in
    ``[-510, +502]`` / ``[-510, +492]`` with zero ``I2F.F16`` instructions.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Uint32(w_prev).ir_value(loc=loc, ip=ip),
            Uint32(s_last).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 bits29, st, a, b, pe, po, se, so, h2, cbias;
            shf.r.wrap.b32 bits29, $4, $5, $6;
            mov.b32 cbias, 0xe5fee5fe;

            shr.u32 st, bits29, 9;
            and.b32 st, st, 0xfffff;
            mul.lo.u32 a, st, 0x13755ec1;
            mul.lo.u32 b, st, 0xf8d9b559;
            prmt.b32 pe, a, b, 0x7610;
            prmt.b32 po, a, b, 0x5432;
            dp4a.u32.u32 se, pe, 0x01010101, 0x6400;
            dp4a.u32.u32 so, po, 0x01010101, 0x6400;
            prmt.b32 h2, se, so, 0x5410;
            add.rn.f16x2 $0, h2, cbias;

            shr.u32 st, bits29, 6;
            and.b32 st, st, 0xfffff;
            mul.lo.u32 a, st, 0x13755ec1;
            mul.lo.u32 b, st, 0xf8d9b559;
            prmt.b32 pe, a, b, 0x7610;
            prmt.b32 po, a, b, 0x5432;
            dp4a.u32.u32 se, pe, 0x01010101, 0x6400;
            dp4a.u32.u32 so, po, 0x01010101, 0x6400;
            prmt.b32 h2, se, so, 0x5410;
            add.rn.f16x2 $1, h2, cbias;

            shr.u32 st, bits29, 3;
            and.b32 st, st, 0xfffff;
            mul.lo.u32 a, st, 0x13755ec1;
            mul.lo.u32 b, st, 0xf8d9b559;
            prmt.b32 pe, a, b, 0x7610;
            prmt.b32 po, a, b, 0x5432;
            dp4a.u32.u32 se, pe, 0x01010101, 0x6400;
            dp4a.u32.u32 so, po, 0x01010101, 0x6400;
            prmt.b32 h2, se, so, 0x5410;
            add.rn.f16x2 $2, h2, cbias;

            and.b32 st, bits29, 0xfffff;
            mul.lo.u32 a, st, 0x13755ec1;
            mul.lo.u32 b, st, 0xf8d9b559;
            prmt.b32 pe, a, b, 0x7610;
            prmt.b32 po, a, b, 0x5432;
            dp4a.u32.u32 se, pe, 0x01010101, 0x6400;
            dp4a.u32.u32 so, po, 0x01010101, 0x6400;
            prmt.b32 h2, se, so, 0x5410;
            add.rn.f16x2 $3, h2, cbias;
        }
        """,
        "=r,=r,=r,=r,r,r,r",
        has_side_effects=False,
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


@cute.jit
def pmul_k1p5_lane_geom(lane: Int32):
    """Precompute warp-lane circular ring indices ``(w_prev, w1, s_last)`` for K1.5."""
    b_end_pos = lane * Int32(12) + Int32(396)
    i1 = (b_end_pos - Int32(1)) >> Int32(5)
    w1 = i1 - Int32(12) * (i1 >= Int32(12)).to(Int32)
    w_prev = w1 - Int32(1)
    if w1 == Int32(0):
        w_prev = Int32(11)
    s_last = ((i1 + Int32(1)) * Int32(32) - b_end_pos).to(Uint32)
    return w_prev, w1, s_last


@cute.jit
def _tile_byte_offset(tile: Int32) -> Int64:
    """64-bit byte offset of K1.5 tile ``tile`` inside a packed uint8 arena."""
    return tile.to(Int64) * Int64(TILE_BYTES)


@cute.jit
def _load_f16x4_to_f32x4(address: Int64, col: Int32):
    w0, w1 = ld_global_nc_v2_u32(address + col.to(Int64) * Int64(2))
    v0, v1 = half2_to_float2_scaled(w0, Float32(1.0))
    v2, v3 = half2_to_float2_scaled(w1, Float32(1.0))
    return v0, v1, v2, v3


@cute.jit
def _situ4_25(gate: Float32, up: Float32) -> Float32:
    """Fast hardware Kimi K3.1 SiTU: ``(4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(u / 25))``."""
    sig = _sigmoid_approx_f32(gate)
    situ_gate = Float32(SITU_BETA) * _tanh_approx_f32(gate * Float32(0.25)) * sig
    situ_up = Float32(SITU_LINEAR_BETA) * _tanh_approx_f32(up * Float32(1.0 / SITU_LINEAR_BETA))
    return situ_gate * situ_up


@cute.jit
def _mma_k128_block_from_smem(
    total: cute.Tensor,
    a_base: Int32,
    b_base: Int32,
    lane: Int32,
    w_n: Int32,
    k_scale: Float32,
    active_m: cutlass.Constexpr,
):
    """Accumulate one K128 block (8 K16 steps x N32) from swizzled SMEM A and
    packed SMEM K1.5 B into FP32 ``total[active_m, 4, 4]`` with exact FMA fold."""
    acc = cute.make_rmem_tensor((active_m, 4, 4), Float32)
    acc.fill(Float32(0.0))

    w_prev, w1, s_last = pmul_k1p5_lane_geom(lane)
    r_m = lane & Int32(15)
    c_half = lane >> Int32(4)
    b_p0 = b_base + (w_n * Int32(2) * Int32(12) + w_prev) * Int32(4)
    b_c0 = b_base + (w_n * Int32(2) * Int32(12) + w1) * Int32(4)

    p_next0 = ld_ring_u32_offset(b_p0, 0)
    c_next0 = ld_ring_u32_offset(b_c0, 0)

    for k16 in cutlass.range_constexpr(8):
        p0, c0 = p_next0, c_next0
        cur_off = k16 * 8 * TILE_BYTES
        p1 = ld_ring_u32_offset(b_p0, cur_off + TILE_BYTES)
        c1 = ld_ring_u32_offset(b_c0, cur_off + TILE_BYTES)

        b00, b01, b02, b03 = _pmul_k1p5_decode_quad(c0, p0, s_last)
        if cutlass.const_expr(k16 < 7):
            next_off = (k16 + 1) * 8 * TILE_BYTES
            p_next0 = ld_ring_u32_offset(b_p0, next_off)
            c_next0 = ld_ring_u32_offset(b_c0, next_off)
        b10, b11, b12, b13 = _pmul_k1p5_decode_quad(c1, p1, s_last)

        col = Int32(k16 * 2) + c_half
        addr_k16 = a_base + (r_m * Int32(16) + (col ^ (r_m & Int32(7)))) * Int32(16)
        for idx in cutlass.range_constexpr(active_m):
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(addr_k16, idx * _A_TILE_BYTES)
            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                acc[idx, 0, 0], acc[idx, 0, 1], acc[idx, 0, 2], acc[idx, 0, 3],
                a0, a1, a2, a3, b00, b01,
            )
            acc[idx, 0, 0], acc[idx, 0, 1], acc[idx, 0, 2], acc[idx, 0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                acc[idx, 1, 0], acc[idx, 1, 1], acc[idx, 1, 2], acc[idx, 1, 3],
                a0, a1, a2, a3, b02, b03,
            )
            acc[idx, 1, 0], acc[idx, 1, 1], acc[idx, 1, 2], acc[idx, 1, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                acc[idx, 2, 0], acc[idx, 2, 1], acc[idx, 2, 2], acc[idx, 2, 3],
                a0, a1, a2, a3, b10, b11,
            )
            acc[idx, 2, 0], acc[idx, 2, 1], acc[idx, 2, 2], acc[idx, 2, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                acc[idx, 3, 0], acc[idx, 3, 1], acc[idx, 3, 2], acc[idx, 3, 3],
                a0, a1, a2, a3, b12, b13,
            )
            acc[idx, 3, 0], acc[idx, 3, 1], acc[idx, 3, 2], acc[idx, 3, 3] = d0, d1, d2, d3

    for idx in cutlass.range_constexpr(active_m):
        for n in cutlass.range_constexpr(4):
            for v in cutlass.range_constexpr(4):
                total[idx, n, v] = fma_rn_f32(acc[idx, n, v], k_scale, total[idx, n, v])


@cute.jit
def _mma_k128_unscaled_from_smem(
    total: cute.Tensor,
    a_base: Int32,
    b_base: Int32,
    lane: Int32,
    w_n: Int32,
    active_m: cutlass.Constexpr,
):
    """Accumulate one FC2 unit (K128 x N32) directly into FP32 ``total[active_m, 4, 4]``."""
    w_prev, w1, s_last = pmul_k1p5_lane_geom(lane)
    r_m = lane & Int32(15)
    c_half = lane >> Int32(4)
    b_p0 = b_base + (w_n * Int32(2) * Int32(12) + w_prev) * Int32(4)
    b_c0 = b_base + (w_n * Int32(2) * Int32(12) + w1) * Int32(4)

    p_next0 = ld_ring_u32_offset(b_p0, 0)
    c_next0 = ld_ring_u32_offset(b_c0, 0)

    for k16 in cutlass.range_constexpr(8):
        p0, c0 = p_next0, c_next0
        cur_off = k16 * 8 * TILE_BYTES
        p1 = ld_ring_u32_offset(b_p0, cur_off + TILE_BYTES)
        c1 = ld_ring_u32_offset(b_c0, cur_off + TILE_BYTES)

        b00, b01, b02, b03 = _pmul_k1p5_decode_quad(c0, p0, s_last)
        if cutlass.const_expr(k16 < 7):
            next_off = (k16 + 1) * 8 * TILE_BYTES
            p_next0 = ld_ring_u32_offset(b_p0, next_off)
            c_next0 = ld_ring_u32_offset(b_c0, next_off)
        b10, b11, b12, b13 = _pmul_k1p5_decode_quad(c1, p1, s_last)

        col = Int32(k16 * 2) + c_half
        addr_k16 = a_base + (r_m * Int32(16) + (col ^ (r_m & Int32(7)))) * Int32(16)
        for idx in cutlass.range_constexpr(active_m):
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(addr_k16, idx * _A_TILE_BYTES)
            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                total[idx, 0, 0], total[idx, 0, 1], total[idx, 0, 2], total[idx, 0, 3],
                a0, a1, a2, a3, b00, b01,
            )
            total[idx, 0, 0], total[idx, 0, 1], total[idx, 0, 2], total[idx, 0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                total[idx, 1, 0], total[idx, 1, 1], total[idx, 1, 2], total[idx, 1, 3],
                a0, a1, a2, a3, b02, b03,
            )
            total[idx, 1, 0], total[idx, 1, 1], total[idx, 1, 2], total[idx, 1, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                total[idx, 2, 0], total[idx, 2, 1], total[idx, 2, 2], total[idx, 2, 3],
                a0, a1, a2, a3, b10, b11,
            )
            total[idx, 2, 0], total[idx, 2, 1], total[idx, 2, 2], total[idx, 2, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                total[idx, 3, 0], total[idx, 3, 1], total[idx, 3, 2], total[idx, 3, 3],
                a0, a1, a2, a3, b12, b13,
            )
            total[idx, 3, 0], total[idx, 3, 1], total[idx, 3, 2], total[idx, 3, 3] = d0, d1, d2, d3


@cute.jit
def _is_tail_skipped(
    g: Int32,
    groups: Int32,
    group_expert: cute.Tensor,
    route_slots: cute.Tensor,
    max_slot: Int32,
    lane: Int32,
    max_tail_tiles: cutlass.Constexpr,
) -> Int32:
    """Return 1 iff ``g`` is the LAST group of its expert, has a same-expert
    predecessor ``g - 1``, and has no valid routes past ``max_tail_tiles * 16``
    (i.e. ``<= 16`` rows for 5-tile fusion, ``<= 32`` rows for 6-tile fusion)."""
    res = Int32(0)
    if g > Int32(0) and g < groups:
        exp = group_expert[g]
        if group_expert[g - Int32(1)] == exp:
            is_last = Int32(1)
            if g + Int32(1) < groups:
                if group_expert[g + Int32(1)] == exp:
                    is_last = Int32(0)
            if is_last != Int32(0):
                gb = g.to(Int64) * Int64(64)
                s_hi = route_slots[gb + Int64(32) + lane.to(Int64)]
                v_hi = ballot_sync_u32(((s_hi >= Int32(0)) & (s_hi < max_slot)).to(Int32))
                if v_hi == Uint32(0):
                    if cutlass.const_expr(max_tail_tiles == 2):
                        res = Int32(1)
                    else:
                        s_lo = route_slots[gb + lane.to(Int64)]
                        v_lo = ballot_sync_u32(((s_lo >= Int32(0)) & (s_lo < max_slot)).to(Int32))
                        if (v_lo >> Uint32(16)) == Uint32(0):
                            res = Int32(1)
    return res


class PmulK1p5Kernel:
    """Single-pass Kimi EXLR8-v4 PMUL1x-F16 K1.5 expert pipeline."""

    ABI_VERSION = 1
    CODE_VERSION = 21
    CTAS_PER_SM = CTAS_PER_SM
    DECODE_FC1_STAGES = 4
    DECODE_FC2_STAGES = 3
    WS_FC1_STAGES = 3
    WS_FC1_MAX_M = 6
    WS_FC2_PIN4_W_STAGES = 4
    WS_FC2_STR4_STAGES = 4
    WS_FC2_STR6_STAGES = 3
    WS_FC2_STR8_STAGES = 2

    def __init__(self, role: Role | str, schedule: Schedule | str):
        self.role = Role(role)
        self.schedule = Schedule(schedule)
        g = contract_geometry(self.role, self.schedule)
        self.hidden_size = int(g["hidden"])
        self.intermediate = int(g["intermediate"])
        self.units = int(g["units"])
        self.top_k = int(g["top_k"])
        self.experts = int(g["experts"])
        self.blocks = int(g["k_blocks"])
        self.max_rows = int(g["max_rows"])
        self.max_groups = int(g["max_groups"])
        self.group_rows = int(g["group_rows"])
        self.m_tiles = self.group_rows // 16  # 1 for decode, 4 for prefill/segments
        self.output_f32 = self.role is Role.RTX
        self.row_addresses = bool(g["row_addresses"])

        # Decode FC1 SMEM (2 CTAs/SM <= 49.5 KiB/CTA): 41,088 B.
        self.dec_fc1_stage_bytes = _A_TILE_BYTES + _FC1_W_PAIR_BYTES  # 10240 B
        self.dec_fc1_bar_off = self.DECODE_FC1_STAGES * self.dec_fc1_stage_bytes  # 40960 B
        self.dec_fc1_smem_bytes = self.dec_fc1_bar_off + 128  # 41088 B

        # Decode FC2 SMEM (2 CTAs/SM <= 49.5 KiB/CTA, parallel WG0+WG1 FP32 epilogue!):
        #   pin_a:     4 * 4096 A + 3 * 6144 W = 34,816 B
        #   streaming: 3 * (4096 A + 6144 W)   = 30,720 B
        #   epilogue:  2 * 2176 B (4-row FP32/WG, 0 bank conflicts) = 4,352 B
        #   mbarriers: 128 B -> Total = 39,296 B (38.38 KiB << 49.5 KiB!)
        self.dec_fc2_a_pin_bytes = 4 * _A_TILE_BYTES  # 16384 B
        self.dec_fc2_buf_bytes = self.dec_fc2_a_pin_bytes + self.DECODE_FC2_STAGES * _FC2_W_PAIR_BYTES  # 34816 B
        self.dec_fc2_epi_off = self.dec_fc2_buf_bytes  # 34816 B
        self.dec_fc2_bar_off = self.dec_fc2_epi_off + 2 * _FC2_EPI_WG_BYTES  # 39168 B
        self.dec_fc2_smem_bytes = self.dec_fc2_bar_off + 128  # 39296 B

        # WS Prefill FC1 SMEM (1 CTA/SM, <= 100,352 B):
        #   3 coupled stages * (6 * 4096 A + 6144 W) = 92,160 B (FULL 3 stages + 6 M16 tiles!)
        #   shared 8-row two-phase epilogue (stride 136 -> 0 bank conflicts!) = 4,352 B
        #   2 tile headers * 192 B (64 B meta + 56 packed f16 scales = 112 B) = 384 B
        #   private producer precomputed byte offsets + 16B task slot: 384 + 16 = 400 B
        #   mbarriers = 128 B
        #   Total = 97,424 B (95.1 KiB << 98 KiB)
        self.ws_fc1_a_bytes = self.WS_FC1_MAX_M * _A_TILE_BYTES  # 24576 B
        self.ws_fc1_stage_bytes = self.ws_fc1_a_bytes + _FC1_W_PAIR_BYTES  # 30720 B
        self.ws_fc1_epi_off = self.WS_FC1_STAGES * self.ws_fc1_stage_bytes  # 92160 B
        self.ws_fc1_hdr_off = self.ws_fc1_epi_off + _WS_EPI_8ROW_BYTES  # 96512 B
        self.ws_fc1_hdr_bytes = 192  # 64 B meta + 112 B (56 x f16) + 16 B pad
        self.ws_fc1_poff_off = self.ws_fc1_hdr_off + _WS_TILE_STAGES * self.ws_fc1_hdr_bytes  # 96896 B
        self.ws_fc1_task_off = self.ws_fc1_poff_off + 384  # 97280 B
        self.ws_fc1_bar_off = self.ws_fc1_task_off + 16  # 97296 B
        self.ws_fc1_smem_bytes = self.ws_fc1_bar_off + 128  # 97424 B

        # WS Prefill FC2 SMEM (1 CTA/SM, <= 100,352 B, parallel WG0+WG1 FP32 epilogue!):
        #   Main buf = 92,160 B:
        #     pin4 (ul<=4, m<=4): 4*4*4096 (65536 A) + 4*6144 (24576 W) = 90,112 B (& 3 mask!)
        #     str4 (ul>4,  m<=4): 4*(4*4096 + 6144)  = 90,112 B (& 3 mask!)
        #     str6 (any,   5..6): 3*(6*4096 + 6144)  = 92,160 B (3 coupled stages!)
        #     str8 (any,   7..8): 2*(8*4096 + 6144)  = 77,824 B (& 1 mask!)
        #   FP32 4-row epilogue (stride 544 B -> 0 bank conflicts): 2 * 2,176 B = 4,352 B
        #   2 tile headers x 608 B (32B meta + 512B slots + 56B sv_scales + 8B pad) = 1,216 B
        #   Producer active_groups broadcast slot = 16 B
        #   Mbarriers = 192 B (24 barriers x 8 B)
        #   Total = 97,936 B (95.64 KiB << 98 KiB!)
        self.ws_fc2_pin4_w_off = 4 * 4 * _A_TILE_BYTES  # 65536 B
        self.ws_fc2_str4_stage_bytes = 4 * _A_TILE_BYTES + _FC2_W_PAIR_BYTES  # 22528 B
        self.ws_fc2_str6_stage_bytes = 6 * _A_TILE_BYTES + _FC2_W_PAIR_BYTES  # 30720 B
        self.ws_fc2_str8_stage_bytes = 8 * _A_TILE_BYTES + _FC2_W_PAIR_BYTES  # 38912 B
        self.ws_fc2_buf_bytes = self.WS_FC2_STR6_STAGES * self.ws_fc2_str6_stage_bytes  # 92160 B
        self.ws_fc2_epi_off = self.ws_fc2_buf_bytes  # 92160 B
        self.ws_fc2_hdr_off = self.ws_fc2_epi_off + 2 * _FC2_EPI_WG_BYTES  # 96512 B
        self.ws_fc2_hdr_bytes = 608  # 32B meta + 512B slots + 56B sv_scales + 8B pad
        self.ws_fc2_task_off = self.ws_fc2_hdr_off + _WS_TILE_STAGES * self.ws_fc2_hdr_bytes  # 97728 B
        self.ws_fc2_bar_off = self.ws_fc2_task_off + 16  # 97744 B
        self.ws_fc2_smem_bytes = self.ws_fc2_bar_off + 192  # 97936 B
        self._check_mbarrier_layouts()

    def _check_mbarrier_layouts(self):
        """Every ring's mbarriers sit past all of its data, staging included (CuteAFD #589)."""
        dec_fc1_bar = self.dec_fc1_bar_off
        check_mbarriers_clear_of_data(
            "pmul decode FC1", [("full", dec_fc1_bar, dec_fc1_bar + 8 * self.DECODE_FC1_STAGES)],
            [("stage ring", 0, self.DECODE_FC1_STAGES * self.dec_fc1_stage_bytes),
             # The gate/up epilogue stages over the dead ring from byte 0.
             ("epilogue staging", 0, 2 * _EPI_HALF_BYTES)],
            total=self.dec_fc1_smem_bytes,
        )
        dec_fc2_bar = self.dec_fc2_bar_off
        check_mbarriers_clear_of_data(
            "pmul decode FC2", [("full+A", dec_fc2_bar, dec_fc2_bar + 8 * (self.DECODE_FC2_STAGES + 1))],
            [("pinned A + W ring", 0, self.dec_fc2_buf_bytes),
             ("epilogue", self.dec_fc2_epi_off, self.dec_fc2_epi_off + 2 * _FC2_EPI_WG_BYTES)],
            total=self.dec_fc2_smem_bytes,
        )
        ws_fc1_bar = self.ws_fc1_bar_off
        check_mbarriers_clear_of_data(
            "pmul WS FC1",
            [("full+empty+tile", ws_fc1_bar, ws_fc1_bar + 16 * (self.WS_FC1_STAGES + _WS_TILE_STAGES))],
            [("stage ring", 0, self.WS_FC1_STAGES * self.ws_fc1_stage_bytes),
             ("epilogue", self.ws_fc1_epi_off, self.ws_fc1_epi_off + _WS_EPI_8ROW_BYTES),
             ("tile headers", self.ws_fc1_hdr_off, self.ws_fc1_hdr_off + _WS_TILE_STAGES * self.ws_fc1_hdr_bytes),
             ("row offsets", self.ws_fc1_poff_off, self.ws_fc1_poff_off + 3 * 32 * 4),
             ("task slot", self.ws_fc1_task_off, self.ws_fc1_task_off + 16)],
            total=self.ws_fc1_smem_bytes,
        )
        ws_fc2_bar = self.ws_fc2_bar_off
        # bar4 full/empty 4+4, bar3 3+3, bar2 2+2, A ready/free 1+1, tile full/empty 2+2.
        ws_fc2_barriers = 2 * 4 + 2 * 3 + 2 * 2 + 2 + 2 * _WS_TILE_STAGES
        check_mbarriers_clear_of_data(
            "pmul WS FC2", [("all", ws_fc2_bar, ws_fc2_bar + 8 * ws_fc2_barriers)],
            [("pin4 A + W", 0, self.ws_fc2_pin4_w_off + self.WS_FC2_PIN4_W_STAGES * _FC2_W_PAIR_BYTES),
             ("str4 ring", 0, self.WS_FC2_STR4_STAGES * self.ws_fc2_str4_stage_bytes),
             ("str6 ring", 0, self.WS_FC2_STR6_STAGES * self.ws_fc2_str6_stage_bytes),
             ("str8 ring", 0, self.WS_FC2_STR8_STAGES * self.ws_fc2_str8_stage_bytes),
             ("epilogue", self.ws_fc2_epi_off, self.ws_fc2_epi_off + 2 * _FC2_EPI_WG_BYTES),
             ("tile headers", self.ws_fc2_hdr_off, self.ws_fc2_hdr_off + _WS_TILE_STAGES * self.ws_fc2_hdr_bytes),
             ("task slot", self.ws_fc2_task_off, self.ws_fc2_task_off + 16)],
            total=self.ws_fc2_smem_bytes,
        )

    @property
    def __cache_key__(self):
        return (
            "pmul_k1p5_a16",
            self.ABI_VERSION,
            self.CODE_VERSION,
            self.role.value,
            self.schedule.value,
            self.hidden_size,
            self.units,
            self.top_k,
            self.experts,
            self.max_rows,
            self.max_groups,
            self.group_rows,
            self.output_f32,
            self.row_addresses,
        )

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,
        pointers: cute.Tensor,
        group_expert: cute.Tensor,
        route_slots: cute.Tensor,
        group_count: cute.Tensor,
        unit_count: cute.Tensor,
        unit_map: cute.Tensor,
        route_weights: cute.Tensor,
        intermediate: cute.Tensor,
        fc2: cute.Tensor,
        signs_out: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        unit_limit: Int32,
        l2_bytes: Int32,
        stream: cuda.CUstream,
    ):
        if (
            rows > Int32(0)
            and rows <= Int32(self.max_rows)
            and cta_limit > Int32(0)
            and unit_limit > Int32(0)
            and unit_limit <= Int32(self.units)
        ):
            if cutlass.const_expr(self.m_tiles == 1):
                sm_est = max(Int32(1), cta_limit // Int32(CTAS_PER_SM))
                dec_grid_cap = min(max(Int32(1), sm_est * Int32(2)), cta_limit)
                fc1_grid = min(Int32(self.max_groups) * unit_limit, dec_grid_cap)
                fc2_grid = min(Int32(self.max_groups * (self.blocks // 2)), dec_grid_cap)
                red_grid = min((rows * Int32(self.blocks) + Int32(7)) // Int32(8), cta_limit)
                self.fc1_decode_kernel(
                    activation, pointers, group_expert, route_slots, group_count,
                    unit_count, unit_map, intermediate, rows, unit_limit,
                ).launch(grid=(fc1_grid, 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)
                self.fc2_decode_kernel(
                    pointers, group_expert, route_slots, group_count, unit_count, unit_map,
                    intermediate, fc2, rows, unit_limit, Int32(0), Int32(self.blocks), Int32(0),
                ).launch(grid=(fc2_grid, 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)
                self.reduce_kernel(
                    route_weights, fc2, signs_out, output, group_count, rows,
                    Int32(0), Int32(self.blocks),
                ).launch(grid=(red_grid, 1, 1), block=(256, 1, 1), stream=stream)
            else:
                sm_grid = min(max(Int32(1), cta_limit // Int32(CTAS_PER_SM)), cta_limit)
                fc1_grid = min(Int32(self.max_groups) * unit_limit, sm_grid)
                fc2_grid = min(Int32(self.max_groups * (self.blocks // 2)), sm_grid)

                max_slot = rows * Int32(TOP_K)
                full_fc2_bytes = max_slot.to(Int64) * Int64(self.blocks * _FC2_ROW_BYTES)
                half_fc2_bytes = max_slot.to(Int64) * Int64((self.blocks // 2) * _FC2_ROW_BYTES)
                s8_fc2_bytes = max_slot.to(Int64) * Int64(8 * _FC2_ROW_BYTES)
                s4_fc2_bytes = max_slot.to(Int64) * Int64(4 * _FC2_ROW_BYTES)
                inter_bytes = max_slot.to(Int64) * unit_limit.to(Int64) * Int64(256)
                l2_64 = l2_bytes.to(Int64)
                l2_3q = (l2_64 * Int64(3)) // Int64(4)
                inter_streaming = (inter_bytes > (l2_64 // Int64(2))).to(Int32)

                self.zero_counters_kernel(fc2, rows).launch(
                    grid=(1, 1, 1), block=(32, 1, 1), stream=stream,
                )
                self.fc1_ws_kernel(
                    activation, pointers, group_expert, route_slots, group_count,
                    unit_count, unit_map, intermediate, fc2, rows, unit_limit, inter_streaming,
                ).launch(
                    grid=(fc1_grid, 1, 1),
                    block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
                    min_blocks_per_mp=1,
                    stream=stream,
                )

                s_blocks = Int32(self.blocks)
                streaming_fc2 = (full_fc2_bytes > l2_64).to(Int32)
                if full_fc2_bytes > l2_3q:
                    if (
                        ((half_fc2_bytes + inter_bytes) <= l2_64)
                        if unit_limit <= Int32(4)
                        else (half_fc2_bytes <= l2_3q)
                    ):
                        s_blocks = Int32(self.blocks // 2)
                        streaming_fc2 = Int32(0)
                    elif unit_limit <= Int32(4) and (s8_fc2_bytes + inter_bytes) <= l2_64:
                        s_blocks = Int32(8)
                        streaming_fc2 = Int32(0)
                    elif (
                        ((s4_fc2_bytes + inter_bytes) <= l2_64)
                        if unit_limit <= Int32(4)
                        else (s4_fc2_bytes <= l2_3q)
                    ):
                        s_blocks = Int32(4)
                        streaming_fc2 = Int32(0)

                s_base = Int32(0)
                while s_base < Int32(self.blocks):
                    cur_blocks = min(s_blocks, Int32(self.blocks) - s_base)
                    red_grid = min((rows * cur_blocks + Int32(7)) // Int32(8), cta_limit)
                    self.fc2_ws_kernel(
                        pointers, group_expert, route_slots, group_count, unit_count, unit_map,
                        intermediate, fc2, rows, unit_limit, s_base, cur_blocks, streaming_fc2,
                    ).launch(
                        grid=(fc2_grid, 1, 1),
                        block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
                        min_blocks_per_mp=1,
                        stream=stream,
                    )
                    self.reduce_kernel(
                        route_weights, fc2, signs_out, output, group_count, rows,
                        s_base, cur_blocks,
                    ).launch(grid=(red_grid, 1, 1), block=(256, 1, 1), stream=stream)
                    s_base += cur_blocks

    @cute.kernel
    def zero_counters_kernel(
        self,
        fc2: cute.Tensor,
        rows: Int32,
    ):
        """Zero the single dynamic CTA work-claim counter for fc1_ws_kernel at fc2[0].

        fc1_ws_kernel runs strictly before fc2_ws_kernel writes any FP32 partial;
        fc2_ws_kernel uses zero-counter static interleaved assignment and overwrites
        all active routes before reduce_kernel reads fc2."""
        tid = Int32(cute.arch.thread_idx()[0])
        if tid == Int32(0) and rows > Int32(0):
            _st_global_i32(Int64(fc2.iterator.toint()), Int32(0))

    # ------------------------------------------------------------------
    # DECODE FC1 (group_rows=16, 256 threads, 4-stage cp.async.bulk ring)
    # ------------------------------------------------------------------

    @cute.kernel
    def fc1_decode_kernel(
        self,
        activation: cute.Tensor,
        pointers: cute.Tensor,
        group_expert: cute.Tensor,
        route_slots: cute.Tensor,
        group_count: cute.Tensor,
        unit_count: cute.Tensor,
        unit_map: cute.Tensor,
        intermediate: cute.Tensor,
        rows: Int32,
        unit_limit: Int32,
    ):
        smem = utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[Uint32, (self.dec_fc1_smem_bytes + 3) // 4], 1024
            ]

        storage = smem.allocate(Storage)
        ring = shared_ptr_to_u32(storage.words.data_ptr())
        stages = self.DECODE_FC1_STAGES
        stage_bytes = self.dec_fc1_stage_bytes
        bar_full = ring + Int32(self.dec_fc1_bar_off)

        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        proj = warp >> Int32(2)
        w_n = warp & Int32(3)
        r_mma = lane >> Int32(2)
        k_lane_off = (lane & Int32(3)) * Int32(2)

        r_s = tid >> Int32(4)
        c_s = tid & Int32(15)
        a_dst_off = (r_s * Int32(16) + (c_s ^ (r_s & Int32(7)))) * Int32(16)

        if tid == Int32(0):
            for s in cutlass.range_constexpr(stages):
                _mbar_init(bar_full + Int32(s * 8), Int32(257))
            _fence_mbar_init()
        cute.arch.sync_threads()

        groups = group_count[0]
        if groups < Int32(0) or groups > Int32(self.max_groups):
            groups = Int32(0)

        policy = create_l2_evict_first_policy()
        act_addr = Int64(activation.iterator.toint())
        inter_addr = Int64(intermediate.iterator.toint())
        max_slot = rows * Int32(TOP_K)
        total_tasks = groups * unit_limit
        seq = Int32(0)

        while task < total_tasks:
            group = task // unit_limit
            u_local = task % unit_limit
            expert = group_expert[group]
            uc = Int32(0)
            if expert >= Int32(0) and expert < Int32(EXPERTS):
                uc = unit_count[expert]
                if uc > unit_limit:
                    uc = unit_limit
            unit = Int32(-1)
            if u_local < uc:
                unit = unit_map[expert.to(Int64) * Int64(UNITS) + u_local.to(Int64)]
            if unit >= Int32(0) and unit < Int32(UNITS):
                g_base = group.to(Int64) * Int64(16)
                s_head = route_slots[g_base]
                if s_head >= Int32(0) and s_head < max_slot:
                    desc_base = (expert.to(Int64) * Int64(UNITS) + unit.to(Int64)) * Int64(3)
                    pay_g = pointers[desc_base * Int64(3)]
                    pay_u = pointers[(desc_base + Int64(1)) * Int64(3)]
                    blk_ptr = pointers[(desc_base + proj.to(Int64)) * Int64(3) + Int64(2)]
                    gs_ptr = pointers[desc_base * Int64(3) + Int64(1)]
                    us_ptr = pointers[(desc_base + Int64(1)) * Int64(3) + Int64(1)]
                    ds_ptr = pointers[(desc_base + Int64(2)) * Int64(3) + Int64(1)]

                    last_reader = Int32(1)
                    if group + Int32(1) < groups:
                        if group_expert[group + Int32(1)] == expert:
                            last_reader = Int32(0)

                    sl_s = route_slots[g_base + r_s.to(Int64)]
                    a_valid = ((sl_s >= Int32(0)) & (sl_s < max_slot)).to(Int32)
                    a_row = (sl_s // Int32(TOP_K)) if a_valid != Int32(0) else Int32(0)
                    a_row_base = act_addr + (a_row.to(Int64) * Int64(HIDDEN) + c_s.to(Int64) * Int64(8)) * Int64(2)

                    for p_kb in cutlass.range_constexpr(3):
                        slot = (seq + Int32(p_kb)) & Int32(3)
                        st_base = ring + slot * Int32(stage_bytes)
                        mb = bar_full + slot * Int32(8)
                        if tid == Int32(0):
                            _mbar_arrive_expect_tx(mb, Int32(_FC1_W_PAIR_BYTES))
                            w_off = _tile_byte_offset(Int32(p_kb * 64))
                            if last_reader != Int32(0):
                                cp_async_bulk_g2s_mbar_l2hint(
                                    st_base + Int32(_A_TILE_BYTES), pay_g + w_off, Int32(_K128_W_BYTES), mb, policy
                                )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    st_base + Int32(_A_TILE_BYTES + _K128_W_BYTES), pay_u + w_off, Int32(_K128_W_BYTES), mb, policy
                                )
                            else:
                                cp_async_bulk_g2s_mbar(
                                    st_base + Int32(_A_TILE_BYTES), pay_g + w_off, Int32(_K128_W_BYTES), mb
                                )
                                cp_async_bulk_g2s_mbar(
                                    st_base + Int32(_A_TILE_BYTES + _K128_W_BYTES), pay_u + w_off, Int32(_K128_W_BYTES), mb
                                )
                        _cp_async4_ca_zfill(st_base + a_dst_off, a_row_base + Int64(p_kb * 256), a_valid)
                        _cp_async_mbar_arrive_noinc(mb)

                    total = cute.make_rmem_tensor((1, 4, 4), Float32)
                    total.fill(Float32(0.0))

                    # Preload all 28 K-block scales once into warp lanes 0..27 (zero in-loop global loads!).
                    my_k_scale = Float32(0.0)
                    if lane < Int32(K_BLOCKS):
                        sc_b16 = ld_global_b16(blk_ptr + lane.to(Int64) * Int64(2))
                        sc_f32, _ = half2_to_float2_scaled(sc_b16, Float32(1.0))
                        my_k_scale = Float32(PMUL_SCALE) * sc_f32

                    for kb in cutlass.range(K_BLOCKS):
                        cur_seq = seq + kb
                        cur_slot = cur_seq & Int32(3)
                        cur_phase = (cur_seq >> Int32(2)) & Int32(1)
                        _mbar_wait(bar_full + cur_slot * Int32(8), cur_phase)

                        pf_kb = kb + Int32(3)
                        if pf_kb < Int32(K_BLOCKS):
                            pf_seq = seq + pf_kb
                            pf_slot = pf_seq & Int32(3)
                            pf_base = ring + pf_slot * Int32(stage_bytes)
                            pf_mb = bar_full + pf_slot * Int32(8)
                            if tid == Int32(0):
                                _mbar_arrive_expect_tx(pf_mb, Int32(_FC1_W_PAIR_BYTES))
                                w_off = _tile_byte_offset(pf_kb * Int32(64))
                                if last_reader != Int32(0):
                                    cp_async_bulk_g2s_mbar_l2hint(
                                        pf_base + Int32(_A_TILE_BYTES), pay_g + w_off, Int32(_K128_W_BYTES), pf_mb, policy
                                    )
                                    cp_async_bulk_g2s_mbar_l2hint(
                                        pf_base + Int32(_A_TILE_BYTES + _K128_W_BYTES), pay_u + w_off, Int32(_K128_W_BYTES), pf_mb, policy
                                    )
                                else:
                                    cp_async_bulk_g2s_mbar(
                                        pf_base + Int32(_A_TILE_BYTES), pay_g + w_off, Int32(_K128_W_BYTES), pf_mb
                                    )
                                    cp_async_bulk_g2s_mbar(
                                        pf_base + Int32(_A_TILE_BYTES + _K128_W_BYTES), pay_u + w_off, Int32(_K128_W_BYTES), pf_mb
                                    )
                            _cp_async4_ca_zfill(pf_base + a_dst_off, a_row_base + pf_kb.to(Int64) * Int64(256), a_valid)
                            _cp_async_mbar_arrive_noinc(pf_mb)

                        cur_base = ring + cur_slot * Int32(stage_bytes)
                        b_base = cur_base + Int32(_A_TILE_BYTES) + proj * Int32(_K128_W_BYTES)
                        k_scale = cute.arch.shuffle_sync(my_k_scale, kb)
                        _mma_k128_block_from_smem(total, cur_base, b_base, lane, w_n, k_scale, 1)
                        _fence_proxy_async_shared_cta()
                        cute.arch.sync_threads()

                    seq += Int32(K_BLOCKS)

                    epi_col = lane * Int32(4)
                    gs0, gs1, gs2, gs3 = _load_f16x4_to_f32x4(gs_ptr, epi_col)
                    us0, us1, us2, us3 = _load_f16x4_to_f32x4(us_ptr, epi_col)
                    ds0, ds1, ds2, ds3 = _load_f16x4_to_f32x4(ds_ptr, epi_col)
                    my_slot = route_slots[g_base + lane.to(Int64)] if lane < Int32(16) else Int32(-1)
                    has_hi = (
                        ballot_sync_u32(
                            ((lane >= Int32(8)) & (lane < Int32(16)) & (my_slot >= Int32(0)) & (my_slot < max_slot)).to(Int32)
                        )
                        != Uint32(0)
                    )
                    s_gate_base = ring
                    s_up_base = ring + Int32(_EPI_HALF_BYTES)

                    for half_r in cutlass.range_constexpr(2):
                        if cutlass.const_expr(half_r == 0) or has_hi:
                            s_dst_base = s_gate_base if proj == Int32(0) else s_up_base
                            for n in cutlass.range_constexpr(4):
                                col = w_n * Int32(32) + Int32(n * 8) + k_lane_off
                                s_off = (r_mma * Int32(_EPI_STRIDE_F32) + col) * Int32(4)
                                _st_shared_v2_f32(
                                    s_dst_base + s_off,
                                    total[0, n, 2 * half_r],
                                    total[0, n, 2 * half_r + 1],
                                )
                            cute.arch.sync_threads()

                            rr = warp + Int32(half_r * 8)
                            slot = cute.arch.shuffle_sync(my_slot, rr)
                            if slot >= Int32(0) and slot < max_slot:
                                sb_off = (warp * Int32(_EPI_STRIDE_F32) + epi_col) * Int32(4)
                                g0, g1, g2, g3 = ld_shared_v4_f32(s_gate_base + sb_off)
                                u0, u1, u2, u3 = ld_shared_v4_f32(s_up_base + sb_off)
                                gh0, gh1, gh2, gh3 = _w4a8_had128_quad(g0, g1, g2, g3, lane)
                                uh0, uh1, uh2, uh3 = _w4a8_had128_quad(u0, u1, u2, u3, lane)
                                a_0 = _situ4_25(gh0 * gs0, uh0 * us0) * ds0
                                a_1 = _situ4_25(gh1 * gs1, uh1 * us1) * ds1
                                a_2 = _situ4_25(gh2 * gs2, uh2 * us2) * ds2
                                a_3 = _situ4_25(gh3 * gs3, uh3 * us3) * ds3
                                h0, h1, h2, h3 = _w4a8_had128_quad(a_0, a_1, a_2, a_3, lane)
                                dst = inter_addr + (
                                    (slot.to(Int64) * unit_limit.to(Int64) + u_local.to(Int64))
                                    * Int64(128)
                                    + epi_col.to(Int64)
                                ) * Int64(2)
                                st_global_v2_u32(
                                    dst,
                                    _f32x2_to_f16x2(h0, h1),
                                    _f32x2_to_f16x2(h2, h3),
                                )
                            cute.arch.sync_threads()
            task += step

    # ------------------------------------------------------------------
    # PREFILL / SEGMENTS FC1 (384 threads WS, 3 coupled stages x <=6 tiles,
    # compact cursor load balancing across all SMs!)
    # ------------------------------------------------------------------

    @cute.jit
    def _fc1_ws_issue_kb(
        self,
        kb: Int32,
        slot: Int32,
        empty_phase: Int32,
        ptid: Int32,
        ring: Int32,
        poff_base: Int32,
        act_col_base: Int64,
        pay_g: Int64,
        pay_u: Int64,
        last_reader: Int32,
        policy: Uint64,
        num_live: Int32,
        live_m: Int32,
        r_p0: Int32,
        r_p1: Int32,
        off_p0: Int32,
        off_p1: Int32,
    ):
        bar_full_off = self.ws_fc1_bar_off
        bar_empty_off = bar_full_off + 8 * self.WS_FC1_STAGES
        _mbar_wait(ring + Int32(bar_empty_off) + slot * Int32(8), empty_phase)
        stage = ring + slot * Int32(self.ws_fc1_stage_bytes)
        full = ring + Int32(bar_full_off) + slot * Int32(8)
        if ptid == Int32(0):
            _mbar_arrive_expect_tx(full, Int32(_FC1_W_PAIR_BYTES))
            w_off_b = _tile_byte_offset(kb * Int32(64))
            if last_reader != Int32(0):
                cp_async_bulk_g2s_mbar_l2hint(
                    stage + Int32(self.ws_fc1_a_bytes),
                    pay_g + w_off_b, Int32(_K128_W_BYTES), full, policy,
                )
                cp_async_bulk_g2s_mbar_l2hint(
                    stage + Int32(self.ws_fc1_a_bytes + _K128_W_BYTES),
                    pay_u + w_off_b, Int32(_K128_W_BYTES), full, policy,
                )
            else:
                cp_async_bulk_g2s_mbar(
                    stage + Int32(self.ws_fc1_a_bytes),
                    pay_g + w_off_b, Int32(_K128_W_BYTES), full,
                )
                cp_async_bulk_g2s_mbar(
                    stage + Int32(self.ws_fc1_a_bytes + _K128_W_BYTES),
                    pay_u + w_off_b, Int32(_K128_W_BYTES), full,
                )
        x_kb = act_col_base + kb.to(Int64) * Int64(256)
        for idx in cutlass.range_constexpr(6):
            if Int32(idx) < num_live:
                tc = (live_m >> Int32(idx * 3)) & Int32(7)
                bo0 = ld_shared_i32_relaxed(poff_base + (tc * Int32(16) + r_p0) * Int32(4))
                bo1 = ld_shared_i32_relaxed(poff_base + (tc * Int32(16) + r_p1) * Int32(4))
                v0 = (bo0 >= Int32(0)).to(Int32)
                v1 = (bo1 >= Int32(0)).to(Int32)
                t_stage = stage + Int32(idx * _A_TILE_BYTES)
                _cp_async4_ca_zfill(
                    t_stage + off_p0, x_kb + (bo0 if v0 != Int32(0) else Int32(0)).to(Int64), v0
                )
                _cp_async4_ca_zfill(
                    t_stage + off_p1, x_kb + (bo1 if v1 != Int32(0) else Int32(0)).to(Int64), v1
                )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _fc1_ws_producer(
        self,
        ptid: Int32,
        ring: Int32,
        activation: cute.Tensor,
        pointers: cute.Tensor,
        group_expert: cute.Tensor,
        route_slots: cute.Tensor,
        unit_count: cute.Tensor,
        unit_map: cute.Tensor,
        counter_addr: Int64,
        rows: Int32,
        groups: Int32,
        unit_limit: Int32,
    ):
        lane = ptid & Int32(31)
        stages = self.WS_FC1_STAGES
        hdr_off = self.ws_fc1_hdr_off
        hdr_bytes = self.ws_fc1_hdr_bytes
        poff_off = self.ws_fc1_poff_off
        task_off = self.ws_fc1_task_off
        bar_full_off = self.ws_fc1_bar_off
        bar_empty_off = bar_full_off + 8 * stages
        bar_tfull_off = bar_empty_off + 8 * stages
        bar_tempty_off = bar_tfull_off + 8 * _WS_TILE_STAGES

        act_addr = Int64(activation.iterator.toint())
        max_slot = rows * Int32(TOP_K)
        policy = create_l2_evict_first_policy()

        c_p = ptid & Int32(15)
        r_p0 = ptid >> Int32(4)
        r_p1 = r_p0 + Int32(8)
        off_p0 = (r_p0 * Int32(16) + (c_p ^ (r_p0 & Int32(7)))) * Int32(16)
        off_p1 = (r_p1 * Int32(16) + (c_p ^ (r_p1 & Int32(7)))) * Int32(16)
        act_col_base = act_addr + c_p.to(Int64) * Int64(16)

        # Track (slot, empty_phase) without integer division!
        slot_cur = Int32(0)
        ep_cur = Int32(1)  # initial empty barrier phase wait = 1 (already empty!)
        ti = Int32(0)
        # Dynamic CTA work claiming over compact active groups -> eliminates static
        # skew/tail-wave imbalance while keeping all units of each group L2-synchronized!
        cur_g = Int32(-1)
        cur_ag = Int32(-1)
        done_p = Int32(0)

        while done_p == Int32(0):
            if ptid == Int32(0):
                claimed = _atomic_add_global_i32(counter_addr, Int32(1))
                st_shared_i32(ring + Int32(task_off), claimed)
            _bar_sync_prod()
            task = ld_shared_i32_relaxed(ring + Int32(task_off))
            _bar_sync_prod()

            target_ag = task // unit_limit
            u_local = task % unit_limit

            while cur_ag < target_ag and cur_g + Int32(1) < groups:
                cur_g += Int32(1)
                if _is_tail_skipped(cur_g, groups, group_expert, route_slots, max_slot, lane, 2) == Int32(0):
                    cur_ag += Int32(1)

            if cur_ag < target_ag:
                done_p = Int32(1)
            else:
                group = cur_g
                expert = group_expert[group]
                uc = Int32(0)
                if expert >= Int32(0) and expert < Int32(EXPERTS):
                    uc = unit_count[expert]
                    if uc > unit_limit:
                        uc = unit_limit
                unit = Int32(-1)
                if u_local < uc:
                    unit = unit_map[expert.to(Int64) * Int64(UNITS) + u_local.to(Int64)]

                if unit >= Int32(0) and unit < Int32(UNITS):
                    gbase = group.to(Int64) * Int64(64)
                    s_lo = route_slots[gbase + lane.to(Int64)]
                    s_hi = route_slots[gbase + Int64(32) + lane.to(Int64)]
                    v_lo = ballot_sync_u32(((s_lo >= Int32(0)) & (s_lo < max_slot)).to(Int32))
                    v_hi = ballot_sync_u32(((s_hi >= Int32(0)) & (s_hi < max_slot)).to(Int32))
                    num_live = Int32(0)
                    live_m = Int32(0)
                    for m in cutlass.range_constexpr(4):
                        w = v_lo if m < 2 else v_hi
                        if ((w >> Uint32(16 * (m & 1))) & Uint32(0xFFFF)) != Uint32(0):
                            live_m = live_m | (Int32(m) << (num_live * Int32(3)))
                            num_live += Int32(1)

                    s2_lo = Int32(-1)
                    absorbed_next = _is_tail_skipped(
                        group + Int32(1), groups, group_expert, route_slots, max_slot, lane, 2
                    )
                    if absorbed_next != Int32(0):
                        g2base = (group + Int32(1)).to(Int64) * Int64(64)
                        s2_lo = route_slots[g2base + lane.to(Int64)]
                        v2_lo = ballot_sync_u32(((s2_lo >= Int32(0)) & (s2_lo < max_slot)).to(Int32))
                        for m2 in cutlass.range_constexpr(2):
                            if ((v2_lo >> Uint32(16 * m2)) & Uint32(0xFFFF)) != Uint32(0):
                                live_m = live_m | (Int32(4 + m2) << (num_live * Int32(3)))
                                num_live += Int32(1)

                    if num_live > Int32(0):
                        desc_base = (expert.to(Int64) * Int64(UNITS) + unit.to(Int64)) * Int64(3)
                        pay_g = pointers[desc_base * Int64(3)]
                        pay_u = pointers[(desc_base + Int64(1)) * Int64(3)]
                        blk_g_ptr = pointers[desc_base * Int64(3) + Int64(2)]
                        blk_u_ptr = pointers[(desc_base + Int64(1)) * Int64(3) + Int64(2)]

                        next_after = group + Int32(1) + absorbed_next
                        last_reader = Int32(1)
                        if next_after < groups:
                            if group_expert[next_after] == expert:
                                last_reader = Int32(0)

                        # Precompute activation byte offsets ONCE into private SMEM (0 math in kb loop!).
                        poff_base = ring + Int32(poff_off)
                        if ptid < Int32(32):
                            o0 = ((s_lo // Int32(TOP_K)) * Int32(HIDDEN * 2)) if (s_lo >= Int32(0) and s_lo < max_slot) else Int32(-1)
                            o1 = ((s_hi // Int32(TOP_K)) * Int32(HIDDEN * 2)) if (s_hi >= Int32(0) and s_hi < max_slot) else Int32(-1)
                            o2 = ((s2_lo // Int32(TOP_K)) * Int32(HIDDEN * 2)) if (s2_lo >= Int32(0) and s2_lo < max_slot) else Int32(-1)
                            st_shared_i32(poff_base + lane * Int32(4), o0)
                            st_shared_i32(poff_base + (lane + Int32(32)) * Int32(4), o1)
                            st_shared_i32(poff_base + (lane + Int32(64)) * Int32(4), o2)
                        _bar_sync_prod()

                        sc_val = Uint32(0)
                        if ptid < Int32(2 * K_BLOCKS):
                            p_s = Int32(0) if ptid < Int32(K_BLOCKS) else Int32(1)
                            kb_s = ptid - p_s * Int32(K_BLOCKS)
                            sc_ptr = blk_g_ptr if p_s == Int32(0) else blk_u_ptr
                            sc_val = ld_global_b16(sc_ptr + kb_s.to(Int64) * Int64(2))

                        hslot = ti & Int32(1)
                        _mbar_wait(
                            ring + Int32(bar_tempty_off) + hslot * Int32(8),
                            ((ti >> Int32(1)) & Int32(1)) ^ Int32(1),
                        )
                        hdr = ring + Int32(hdr_off) + hslot * Int32(hdr_bytes)
                        if ptid == Int32(0):
                            st_shared_i32(hdr, num_live)
                            st_shared_i32(hdr + Int32(4), live_m)
                            st_shared_i32(hdr + Int32(8), group)
                            st_shared_i32(hdr + Int32(12), u_local)
                            st_shared_i32(hdr + Int32(16), expert)
                            st_shared_i32(hdr + Int32(20), unit)
                        if ptid < Int32(2 * K_BLOCKS):
                            _st_shared_b16(hdr + Int32(64) + ptid * Int32(2), sc_val)
                        _mbar_arrive(ring + Int32(bar_tfull_off) + hslot * Int32(8))
                        ti += Int32(1)

                        # 2-stage pipelined cp.async + TMA streaming across all 28 K128 blocks
                        # (wait_group(1) keeps 2 stages concurrently in flight, 100% racecheck-clean!).
                        self._fc1_ws_issue_kb(
                            Int32(0), slot_cur, ep_cur, ptid, ring, poff_base,
                            act_col_base, pay_g, pay_u, last_reader, policy,
                            num_live, live_m, r_p0, r_p1, off_p0, off_p1,
                        )
                        slot_prev = slot_cur
                        slot_cur += Int32(1)
                        if slot_cur == Int32(stages):
                            slot_cur = Int32(0)
                            ep_cur ^= Int32(1)

                        for kb in cutlass.range(K_BLOCKS - 1):
                            self._fc1_ws_issue_kb(
                                kb + Int32(1), slot_cur, ep_cur, ptid, ring, poff_base,
                                act_col_base, pay_g, pay_u, last_reader, policy,
                                num_live, live_m, r_p0, r_p1, off_p0, off_p1,
                            )
                            cute.arch.cp_async_wait_group(1)
                            _mbar_arrive(ring + Int32(bar_full_off) + slot_prev * Int32(8))
                            slot_prev = slot_cur
                            slot_cur += Int32(1)
                            if slot_cur == Int32(stages):
                                slot_cur = Int32(0)
                                ep_cur ^= Int32(1)

                        cute.arch.cp_async_wait_group(0)
                        _mbar_arrive(ring + Int32(bar_full_off) + slot_prev * Int32(8))
                        _bar_sync_prod()

        hslot = ti & Int32(1)
        _mbar_wait(
            ring + Int32(bar_tempty_off) + hslot * Int32(8),
            ((ti >> Int32(1)) & Int32(1)) ^ Int32(1),
        )
        if ptid == Int32(0):
            st_shared_i32(ring + Int32(hdr_off) + hslot * Int32(hdr_bytes), Int32(-1))
        _mbar_arrive(ring + Int32(bar_tfull_off) + hslot * Int32(8))

    @cute.jit
    def _fc1_ws_consumer_tile(
        self,
        ring: Int32,
        hdr: Int32,
        slot_c: Int32,
        ph_c: Int32,
        lane: Int32,
        cw: Int32,
        pointers: cute.Tensor,
        route_slots: cute.Tensor,
        intermediate: cute.Tensor,
        rows: Int32,
        unit_limit: Int32,
        inter_streaming: Int32,
        active_m: cutlass.Constexpr,
    ):
        stages = self.WS_FC1_STAGES
        stage_bytes = self.ws_fc1_stage_bytes
        bar_full_off = self.ws_fc1_bar_off
        bar_empty_off = bar_full_off + 8 * stages
        proj = cw >> Int32(2)  # 0 = gate, 1 = up
        w_n = cw & Int32(3)

        total = cute.make_rmem_tensor((active_m, 4, 4), Float32)
        total.fill(Float32(0.0))

        for kb in cutlass.range(K_BLOCKS):
            _mbar_wait(ring + Int32(bar_full_off) + slot_c * Int32(8), ph_c)
            stage = ring + slot_c * Int32(stage_bytes)
            b_base = stage + Int32(self.ws_fc1_a_bytes) + proj * Int32(_K128_W_BYTES)
            sc_b16 = _ld_shared_b16_u32(hdr + Int32(64) + (proj * Int32(K_BLOCKS) + kb) * Int32(2))
            sc_f32, _ = half2_to_float2_scaled(sc_b16, Float32(1.0))
            k_scale = Float32(PMUL_SCALE) * sc_f32
            _mma_k128_block_from_smem(total, stage, b_base, lane, w_n, k_scale, active_m)
            _fence_proxy_async_shared_cta()
            _mbar_arrive(ring + Int32(bar_empty_off) + slot_c * Int32(8))
            slot_c += Int32(1)
            if slot_c == Int32(stages):
                slot_c = Int32(0)
                ph_c ^= Int32(1)

        # Single-copy bank-conflict-free 8-row two-phase epilogue loop
        # (eliminates 42x epilogue unroll bloat & 2.6M SMEM store conflicts!).
        inter_addr = Int64(intermediate.iterator.toint())
        max_slot = rows * Int32(TOP_K)
        live_m = ld_shared_i32_relaxed(hdr + Int32(4))
        group = ld_shared_i32_relaxed(hdr + Int32(8))
        u_local = ld_shared_i32_relaxed(hdr + Int32(12))
        expert = ld_shared_i32_relaxed(hdr + Int32(16))
        unit = ld_shared_i32_relaxed(hdr + Int32(20))

        desc_base = (expert.to(Int64) * Int64(UNITS) + unit.to(Int64)) * Int64(3)
        gs_ptr = pointers[desc_base * Int64(3) + Int64(1)]
        us_ptr = pointers[(desc_base + Int64(1)) * Int64(3) + Int64(1)]
        ds_ptr = pointers[(desc_base + Int64(2)) * Int64(3) + Int64(1)]

        epi_col = lane * Int32(4)
        gs0, gs1, gs2, gs3 = _load_f16x4_to_f32x4(gs_ptr, epi_col)
        us0, us1, us2, us3 = _load_f16x4_to_f32x4(us_ptr, epi_col)
        ds0, ds1, ds2, ds3 = _load_f16x4_to_f32x4(ds_ptr, epi_col)

        s_epi_base = ring + Int32(self.ws_fc1_epi_off)
        r_mma = lane >> Int32(2)  # 0..7
        k_lane_off = (lane & Int32(3)) * Int32(2)
        g_base = group.to(Int64) * Int64(64)
        sb_off = (cw * Int32(_WS_EPI_STRIDE_F32) + epi_col) * Int32(4)

        for idx in cutlass.range_constexpr(active_m):
            tc = (live_m >> Int32(idx * 3)) & Int32(7)
            for half_r in cutlass.range_constexpr(2):
                rr = cw + Int32(half_r * 8)
                slot = route_slots[g_base + (tc * Int32(16) + rr).to(Int64)]
                valid_row = (slot >= Int32(0)) and (slot < max_slot)

                # Phase A: WG0 writes 8 gate rows (0 bank conflicts!) -> all 8 warps load gate.
                if proj == Int32(0):
                    for n in cutlass.range_constexpr(4):
                        col = w_n * Int32(32) + Int32(n * 8) + k_lane_off
                        s_off = (r_mma * Int32(_WS_EPI_STRIDE_F32) + col) * Int32(4)
                        _st_shared_v2_f32(
                            s_epi_base + s_off,
                            total[idx, n, 2 * half_r],
                            total[idx, n, 2 * half_r + 1],
                        )
                _bar_sync_consumers()

                g0 = Float32(0.0)
                g1 = Float32(0.0)
                g2 = Float32(0.0)
                g3 = Float32(0.0)
                if valid_row:
                    g0, g1, g2, g3 = ld_shared_v4_f32(s_epi_base + sb_off)
                _bar_sync_consumers()

                # Phase B: WG1 writes 8 up rows WHILE all 8 warps compute H128(gate) * gs!
                if proj == Int32(1):
                    for n in cutlass.range_constexpr(4):
                        col = w_n * Int32(32) + Int32(n * 8) + k_lane_off
                        s_off = (r_mma * Int32(_WS_EPI_STRIDE_F32) + col) * Int32(4)
                        _st_shared_v2_f32(
                            s_epi_base + s_off,
                            total[idx, n, 2 * half_r],
                            total[idx, n, 2 * half_r + 1],
                        )
                gh0 = Float32(0.0)
                gh1 = Float32(0.0)
                gh2 = Float32(0.0)
                gh3 = Float32(0.0)
                if valid_row:
                    t0, t1, t2, t3 = _w4a8_had128_quad(g0, g1, g2, g3, lane)
                    gh0 = t0 * gs0
                    gh1 = t1 * gs1
                    gh2 = t2 * gs2
                    gh3 = t3 * gs3
                _bar_sync_consumers()

                u0 = Float32(0.0)
                u1 = Float32(0.0)
                u2 = Float32(0.0)
                u3 = Float32(0.0)
                if valid_row:
                    u0, u1, u2, u3 = ld_shared_v4_f32(s_epi_base + sb_off)
                _bar_sync_consumers()

                if valid_row:
                    uh0, uh1, uh2, uh3 = _w4a8_had128_quad(u0, u1, u2, u3, lane)
                    a_0 = _situ4_25(gh0, uh0 * us0) * ds0
                    a_1 = _situ4_25(gh1, uh1 * us1) * ds1
                    a_2 = _situ4_25(gh2, uh2 * us2) * ds2
                    a_3 = _situ4_25(gh3, uh3 * us3) * ds3
                    h0, h1, h2, h3 = _w4a8_had128_quad(a_0, a_1, a_2, a_3, lane)
                    dst = inter_addr + (
                        (slot.to(Int64) * unit_limit.to(Int64) + u_local.to(Int64))
                        * Int64(128)
                        + epi_col.to(Int64)
                    ) * Int64(2)
                    w0_f16 = _f32x2_to_f16x2(h0, h1)
                    w1_f16 = _f32x2_to_f16x2(h2, h3)
                    if inter_streaming != Int32(0):
                        _st_global_cs_v2_u32(dst, w0_f16, w1_f16)
                    else:
                        st_global_v2_u32(dst, w0_f16, w1_f16)
        return slot_c, ph_c

    @cute.kernel
    def fc1_ws_kernel(
        self,
        activation: cute.Tensor,
        pointers: cute.Tensor,
        group_expert: cute.Tensor,
        route_slots: cute.Tensor,
        group_count: cute.Tensor,
        unit_count: cute.Tensor,
        unit_map: cute.Tensor,
        intermediate: cute.Tensor,
        fc2: cute.Tensor,
        rows: Int32,
        unit_limit: Int32,
        inter_streaming: Int32,
    ):
        smem = utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[Uint32, (self.ws_fc1_smem_bytes + 3) // 4], 1024
            ]

        storage = smem.allocate(Storage)
        ring = shared_ptr_to_u32(storage.words.data_ptr())
        stages = self.WS_FC1_STAGES
        bar_full_off = self.ws_fc1_bar_off
        bar_empty_off = bar_full_off + 8 * stages
        bar_tfull_off = bar_empty_off + 8 * stages
        bar_tempty_off = bar_tfull_off + 8 * _WS_TILE_STAGES

        tid = Int32(cute.arch.thread_idx()[0])

        if tid == Int32(0):
            for s in cutlass.range_constexpr(stages):
                _mbar_init(ring + Int32(bar_full_off + 8 * s), Int32(_WS_PRODUCER_THREADS + 1))
                _mbar_init(ring + Int32(bar_empty_off + 8 * s), Int32(_WS_CONSUMER_THREADS))
            for s in cutlass.range_constexpr(_WS_TILE_STAGES):
                _mbar_init(ring + Int32(bar_tfull_off + 8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(ring + Int32(bar_tempty_off + 8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_WS_PRODUCER_REGS)
            groups = group_count[0]
            if groups < Int32(0) or groups > Int32(self.max_groups):
                groups = Int32(0)
            counter_addr = Int64(fc2.iterator.toint())
            self._fc1_ws_producer(
                tid - Int32(_WS_CONSUMER_THREADS),
                ring, activation, pointers, group_expert,
                route_slots, unit_count, unit_map, counter_addr, rows, groups, unit_limit,
            )
        else:
            cute.arch.warpgroup_reg_alloc(_WS_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            hdr_off = self.ws_fc1_hdr_off
            hdr_bytes = self.ws_fc1_hdr_bytes
            slot_c = Int32(0)
            ph_c = Int32(0)
            ti = Int32(0)
            done = Int32(0)
            while done == Int32(0):
                hslot = ti & Int32(1)
                _mbar_wait(
                    ring + Int32(bar_tfull_off) + hslot * Int32(8),
                    (ti >> Int32(1)) & Int32(1),
                )
                hdr = ring + Int32(hdr_off) + hslot * Int32(hdr_bytes)
                num_live = ld_shared_i32_relaxed(hdr)
                if num_live < Int32(0):
                    done = Int32(1)
                else:
                    if num_live == Int32(5):
                        slot_c, ph_c = self._fc1_ws_consumer_tile(
                            ring, hdr, slot_c, ph_c, lane, cw,
                            pointers, route_slots, intermediate, rows, unit_limit, inter_streaming, 5,
                        )
                    elif num_live == Int32(4):
                        slot_c, ph_c = self._fc1_ws_consumer_tile(
                            ring, hdr, slot_c, ph_c, lane, cw,
                            pointers, route_slots, intermediate, rows, unit_limit, inter_streaming, 4,
                        )
                    elif num_live == Int32(6):
                        slot_c, ph_c = self._fc1_ws_consumer_tile(
                            ring, hdr, slot_c, ph_c, lane, cw,
                            pointers, route_slots, intermediate, rows, unit_limit, inter_streaming, 6,
                        )
                    elif num_live == Int32(1):
                        slot_c, ph_c = self._fc1_ws_consumer_tile(
                            ring, hdr, slot_c, ph_c, lane, cw,
                            pointers, route_slots, intermediate, rows, unit_limit, inter_streaming, 1,
                        )
                    elif num_live == Int32(2):
                        slot_c, ph_c = self._fc1_ws_consumer_tile(
                            ring, hdr, slot_c, ph_c, lane, cw,
                            pointers, route_slots, intermediate, rows, unit_limit, inter_streaming, 2,
                        )
                    else:
                        slot_c, ph_c = self._fc1_ws_consumer_tile(
                            ring, hdr, slot_c, ph_c, lane, cw,
                            pointers, route_slots, intermediate, rows, unit_limit, inter_streaming, 3,
                        )
                    _mbar_arrive(ring + Int32(bar_tempty_off) + hslot * Int32(8))
                    ti += Int32(1)

    # ------------------------------------------------------------------
    # DECODE FC2 (group_rows=16, 256 threads, N=256 block-pairs, 3-stage W,
    # parallel WG0+WG1 4-row bank-conflict-free exact FP32 epilogue!)
    # ------------------------------------------------------------------

    @cute.kernel
    def fc2_decode_kernel(
        self,
        pointers: cute.Tensor,
        group_expert: cute.Tensor,
        route_slots: cute.Tensor,
        group_count: cute.Tensor,
        unit_count: cute.Tensor,
        unit_map: cute.Tensor,
        intermediate: cute.Tensor,
        fc2: cute.Tensor,
        rows: Int32,
        unit_limit: Int32,
        slice_base: Int32,
        slice_blocks: Int32,
        streaming: Int32,
    ):
        smem = utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[Uint32, (self.dec_fc2_smem_bytes + 3) // 4], 1024
            ]

        storage = smem.allocate(Storage)
        buf = shared_ptr_to_u32(storage.words.data_ptr())
        bar_full = buf + Int32(self.dec_fc2_bar_off)
        bar_a = bar_full + Int32(self.DECODE_FC2_STAGES * 8)

        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        b_half = warp >> Int32(2)
        w_n = warp & Int32(3)
        r_mma = lane >> Int32(2)

        r_s = tid >> Int32(4)
        c_s = tid & Int32(15)
        a_dst_off = (r_s * Int32(16) + (c_s ^ (r_s & Int32(7)))) * Int32(16)

        stages = self.DECODE_FC2_STAGES
        if tid == Int32(0):
            for s in cutlass.range_constexpr(stages):
                _mbar_init(bar_full + Int32(s * 8), Int32(257))
            _mbar_init(bar_a, Int32(256))
            _fence_mbar_init()
        cute.arch.sync_threads()

        groups = group_count[0]
        if groups < Int32(0) or groups > Int32(self.max_groups):
            groups = Int32(0)

        policy = create_l2_evict_first_policy()
        inter_addr = Int64(intermediate.iterator.toint())
        fc2_addr = Int64(fc2.iterator.toint())
        max_slot = rows * Int32(TOP_K)

        pair_slices = slice_blocks >> Int32(1)
        bulk_groups = (groups // step) * step
        tail_groups = groups - bulk_groups
        limit_tasks = bulk_groups + tail_groups * pair_slices

        pin_a = unit_limit <= Int32(4)
        seq = Int32(0)
        a_seq = Int32(0)

        while task < limit_tasks:
            group = Int32(0)
            bp_start = Int32(0)
            bp_count = pair_slices
            if task < bulk_groups:
                group = task
            else:
                t_rem = task - bulk_groups
                group = bulk_groups + (t_rem // pair_slices)
                bp_start = t_rem % pair_slices
                bp_count = Int32(1)

            g_base = group.to(Int64) * Int64(16)
            s_head = route_slots[g_base]
            if s_head >= Int32(0) and s_head < max_slot:
                expert = group_expert[group]
                uc = Int32(0)
                if expert >= Int32(0) and expert < Int32(EXPERTS):
                    uc = unit_count[expert]
                    if uc > unit_limit:
                        uc = unit_limit

                sl_s = route_slots[g_base + r_s.to(Int64)]
                a_valid = ((sl_s >= Int32(0)) & (sl_s < max_slot)).to(Int32)
                safe_sl = sl_s if a_valid != Int32(0) else Int32(0)
                a_slot_base = inter_addr + (
                    safe_sl.to(Int64) * unit_limit.to(Int64) * Int64(128) + c_s.to(Int64) * Int64(8)
                ) * Int64(2)

                last_reader = Int32(1)
                if group + Int32(1) < groups:
                    if group_expert[group + Int32(1)] == expert:
                        last_reader = Int32(0)

                my_pay = Int64(0)
                my_sv = Int64(0)
                if lane < uc:
                    my_u = unit_map[expert.to(Int64) * Int64(UNITS) + lane.to(Int64)]
                    if my_u >= Int32(0) and my_u < Int32(UNITS):
                        my_d = (expert.to(Int64) * Int64(UNITS) + my_u.to(Int64)) * Int64(3) + Int64(2)
                        my_pay = pointers[my_d * Int64(3)]
                        my_sv = pointers[my_d * Int64(3) + Int64(2)]

                if pin_a and uc > Int32(0):
                    for u_loc in cutlass.range(uc):
                        cp_async4_shared_global_cg_zfill(
                            buf + u_loc * Int32(_A_TILE_BYTES) + a_dst_off,
                            a_slot_base + u_loc.to(Int64) * Int64(256),
                            a_valid,
                            Int32(1),
                        )
                    _cp_async_mbar_arrive_noinc(bar_a)
                    _mbar_wait(bar_a, (a_seq & Int32(1)))
                    a_seq += Int32(1)

                sv_ptr = shfl_sync_idx_i64(my_sv, Int32(0))
                my_sv_scale = Float32(0.0)
                if uc > Int32(0) and sv_ptr != Int64(0) and lane < Int32(K_BLOCKS):
                    sv_b16 = ld_global_b16(sv_ptr + lane.to(Int64) * Int64(2))
                    sv_f32, _ = half2_to_float2_scaled(sv_b16, Float32(1.0))
                    my_sv_scale = Float32(PMUL_SCALE) * sv_f32
                my_slot = route_slots[g_base + lane.to(Int64)] if lane < Int32(16) else Int32(-1)
                valid_q_mask = ballot_sync_u32(
                    ((lane < Int32(16)) & (my_slot >= Int32(0)) & (my_slot < max_slot)).to(Int32)
                )
                s_epi_wg = buf + Int32(self.dec_fc2_epi_off) + b_half * Int32(_FC2_EPI_WG_BYTES)
                k_lane_off = (lane & Int32(3)) * Int32(2)
                total = cute.make_rmem_tensor((1, 4, 4), Float32)

                for bp_i in cutlass.range(bp_count):
                    b_local0 = (bp_start + bp_i) * Int32(2)
                    b0 = slice_base + b_local0
                    total.fill(Float32(0.0))

                    if uc > Int32(0):
                        w_tile_off = _tile_byte_offset(b0 * Int32(64))
                        p_end = min(uc, Int32(2))
                        for p_u in cutlass.range(p_end):
                            pay_p = shfl_sync_idx_i64(my_pay, p_u)
                            ps = (Uint32(seq + p_u) % Uint32(stages)).to(Int32)
                            mb_p = bar_full + ps * Int32(8)
                            wp_dst = (
                                (buf + Int32(self.dec_fc2_a_pin_bytes) + ps * Int32(_FC2_W_PAIR_BYTES))
                                if pin_a
                                else (buf + ps * Int32(_A_TILE_BYTES + _FC2_W_PAIR_BYTES) + Int32(_A_TILE_BYTES))
                            )
                            if tid == Int32(0):
                                if pay_p != Int64(0):
                                    _mbar_arrive_expect_tx(mb_p, Int32(_FC2_W_PAIR_BYTES))
                                    if last_reader != Int32(0):
                                        cp_async_bulk_g2s_mbar_l2hint(
                                            wp_dst, pay_p + w_tile_off, Int32(_FC2_W_PAIR_BYTES), mb_p, policy
                                        )
                                    else:
                                        cp_async_bulk_g2s_mbar(
                                            wp_dst, pay_p + w_tile_off, Int32(_FC2_W_PAIR_BYTES), mb_p
                                        )
                                else:
                                    _mbar_arrive(mb_p)
                            if not pin_a:
                                ap_dst = buf + ps * Int32(_A_TILE_BYTES + _FC2_W_PAIR_BYTES) + a_dst_off
                                cp_async4_shared_global_cg_zfill(
                                    ap_dst, a_slot_base + p_u.to(Int64) * Int64(256), a_valid, Int32(1)
                                )
                            _cp_async_mbar_arrive_noinc(mb_p)

                        for u_loc in cutlass.range(uc):
                            cur_seq = seq + u_loc
                            cur_s = (Uint32(cur_seq) % Uint32(stages)).to(Int32)
                            cur_ph = ((Uint32(cur_seq) // Uint32(stages)) & Uint32(1)).to(Int32)
                            _mbar_wait(bar_full + cur_s * Int32(8), cur_ph)

                            nu = u_loc + Int32(2)
                            if nu < uc:
                                pay_n = shfl_sync_idx_i64(my_pay, nu)
                                ns = (Uint32(seq + nu) % Uint32(stages)).to(Int32)
                                mb_n = bar_full + ns * Int32(8)
                                wn_dst = (
                                    (buf + Int32(self.dec_fc2_a_pin_bytes) + ns * Int32(_FC2_W_PAIR_BYTES))
                                    if pin_a
                                    else (buf + ns * Int32(_A_TILE_BYTES + _FC2_W_PAIR_BYTES) + Int32(_A_TILE_BYTES))
                                )
                                if tid == Int32(0):
                                    if pay_n != Int64(0):
                                        _mbar_arrive_expect_tx(mb_n, Int32(_FC2_W_PAIR_BYTES))
                                        if last_reader != Int32(0):
                                            cp_async_bulk_g2s_mbar_l2hint(
                                                wn_dst, pay_n + w_tile_off, Int32(_FC2_W_PAIR_BYTES), mb_n, policy
                                            )
                                        else:
                                            cp_async_bulk_g2s_mbar(
                                                wn_dst, pay_n + w_tile_off, Int32(_FC2_W_PAIR_BYTES), mb_n
                                            )
                                    else:
                                        _mbar_arrive(mb_n)
                                if not pin_a:
                                    an_dst = buf + ns * Int32(_A_TILE_BYTES + _FC2_W_PAIR_BYTES) + a_dst_off
                                    cp_async4_shared_global_cg_zfill(
                                        an_dst, a_slot_base + nu.to(Int64) * Int64(256), a_valid, Int32(1)
                                    )
                                _cp_async_mbar_arrive_noinc(mb_n)

                            cur_pay = shfl_sync_idx_i64(my_pay, u_loc)
                            if cur_pay != Int64(0):
                                a_cur = (
                                    (buf + u_loc * Int32(_A_TILE_BYTES))
                                    if pin_a
                                    else (buf + cur_s * Int32(_A_TILE_BYTES + _FC2_W_PAIR_BYTES))
                                )
                                w_cur_base = (
                                    (buf + Int32(self.dec_fc2_a_pin_bytes) + cur_s * Int32(_FC2_W_PAIR_BYTES))
                                    if pin_a
                                    else (a_cur + Int32(_A_TILE_BYTES))
                                )
                                b_cur = w_cur_base + b_half * Int32(_K128_W_BYTES)
                                _mma_k128_unscaled_from_smem(total, a_cur, b_cur, lane, w_n, 1)
                            _fence_proxy_async_shared_cta()
                            cute.arch.sync_threads()
                        seq += uc

                    scale_my = cute.arch.shuffle_sync(my_sv_scale, b0 + b_half)

                    b_base = fc2_addr + (b_local0 + b_half).to(Int64) * max_slot.to(Int64) * Int64(_FC2_ROW_BYTES)
                    for half_r in cutlass.range_constexpr(2):
                        for sub_r in cutlass.range_constexpr(2):
                            q_r = 2 * half_r + sub_r
                            if ((valid_q_mask >> Uint32(q_r * 4)) & Uint32(0xF)) != Uint32(0):
                                if (r_mma >> Int32(2)) == Int32(sub_r):
                                    r_in_4 = r_mma & Int32(3)
                                    for n in cutlass.range_constexpr(4):
                                        col = w_n * Int32(32) + Int32(n * 8) + k_lane_off
                                        s_off = (r_in_4 * Int32(_FC2_EPI_STRIDE_F32) + col) * Int32(4)
                                        _st_shared_v2_f32(
                                            s_epi_wg + s_off,
                                            total[0, n, 2 * half_r] * scale_my,
                                            total[0, n, 2 * half_r + 1] * scale_my,
                                        )
                                _bar_sync_wg(b_half + Int32(1))

                                rr = Int32(q_r * 4) + w_n
                                sl = cute.arch.shuffle_sync(my_slot, rr)
                                if sl >= Int32(0) and sl < max_slot:
                                    sb_off = (w_n * Int32(_FC2_EPI_STRIDE_F32) + lane * Int32(4)) * Int32(4)
                                    f0, f1, f2, f3 = ld_shared_v4_f32(s_epi_wg + sb_off)
                                    dst = b_base + sl.to(Int64) * Int64(_FC2_ROW_BYTES) + lane.to(Int64) * Int64(16)
                                    if streaming != Int32(0):
                                        _st_global_cs_v4_f32(dst, f0, f1, f2, f3)
                                    else:
                                        st_global_v4_f32(dst, f0, f1, f2, f3)
                                _bar_sync_wg(b_half + Int32(1))
            task += step

    # ------------------------------------------------------------------
    # PREFILL / SEGMENTS FC2 (384 threads WS, zero-counter interleaved CTAs,
    # producer-driven headers, dual-mode pin4 + 3-stage str6 + 2-stage str8
    # with 2-stage pipelined cp.async and even/odd pair fusion for ALL ul!)
    # ------------------------------------------------------------------

    @cute.jit
    def _fc2_ws_issue_str(
        self,
        buf: Int32,
        s_slots_hdr: Int32,
        slot: Int32,
        empty_phase: Int32,
        b0: Int32,
        u_loc: Int32,
        ptid: Int32,
        my_pay: Int64,
        last_reader: Int32,
        policy: Uint64,
        inter_col_base: Int64,
        unit_limit: Int32,
        max_slot: Int32,
        num_live: Int32,
        live_m: Int32,
        r_p0: Int32,
        r_p1: Int32,
        off_p0: Int32,
        off_p1: Int32,
        bar_full_off: cutlass.Constexpr,
        bar_empty_off: cutlass.Constexpr,
        stage_bytes: cutlass.Constexpr,
        max_tiles: cutlass.Constexpr,
    ):
        """Issue one coupled (A, W) streaming stage into buf and commit cp.async."""
        _mbar_wait(buf + Int32(bar_empty_off) + slot * Int32(8), empty_phase)
        st_base = buf + slot * Int32(stage_bytes)
        full = buf + Int32(bar_full_off) + slot * Int32(8)
        w_tile_off = _tile_byte_offset(b0 * Int32(64))
        if ptid < Int32(32):
            pay = shfl_sync_idx_i64(my_pay, u_loc)
            if ptid == Int32(0):
                if pay != Int64(0):
                    _mbar_arrive_expect_tx(full, Int32(_FC2_W_PAIR_BYTES))
                    w_dst = st_base + Int32(max_tiles * _A_TILE_BYTES)
                    if last_reader != Int32(0):
                        cp_async_bulk_g2s_mbar_l2hint(
                            w_dst, pay + w_tile_off, Int32(_FC2_W_PAIR_BYTES), full, policy,
                        )
                    else:
                        cp_async_bulk_g2s_mbar(
                            w_dst, pay + w_tile_off, Int32(_FC2_W_PAIR_BYTES), full,
                        )
                else:
                    _mbar_arrive(full)
        u_col_off = u_loc.to(Int64) * Int64(256)
        for idx in cutlass.range_constexpr(max_tiles):
            if Int32(idx) < num_live:
                tc = (live_m >> Int32(idx * 3)) & Int32(7)
                sl0 = ld_shared_i32_relaxed(s_slots_hdr + (tc * Int32(16) + r_p0) * Int32(4))
                sl1 = ld_shared_i32_relaxed(s_slots_hdr + (tc * Int32(16) + r_p1) * Int32(4))
                v0 = ((sl0 >= Int32(0)) & (sl0 < max_slot)).to(Int32)
                v1 = ((sl1 >= Int32(0)) & (sl1 < max_slot)).to(Int32)
                safe0 = sl0 if v0 != Int32(0) else Int32(0)
                safe1 = sl1 if v1 != Int32(0) else Int32(0)
                t_dst = st_base + Int32(idx * _A_TILE_BYTES)
                s0_addr = inter_col_base + (safe0.to(Int64) * unit_limit.to(Int64)) * Int64(256) + u_col_off
                s1_addr = inter_col_base + (safe1.to(Int64) * unit_limit.to(Int64)) * Int64(256) + u_col_off
                cp_async4_shared_global_cg_zfill(t_dst + off_p0, s0_addr, v0, Int32(1))
                cp_async4_shared_global_cg_zfill(t_dst + off_p1, s1_addr, v1, Int32(1))
            elif cutlass.const_expr(max_tiles == 8 and idx == 7):
                if num_live == Int32(7):
                    t_dst = st_base + Int32(idx * _A_TILE_BYTES)
                    cp_async4_shared_global_cg_zfill(t_dst + off_p0, inter_col_base, Int32(0), Int32(1))
                    cp_async4_shared_global_cg_zfill(t_dst + off_p1, inter_col_base, Int32(0), Int32(1))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _fc2_ws_consumer_bp(
        self,
        buf: Int32,
        hdr: Int32,
        uc: Int32,
        is_pin: Int32,
        seq4: Int32,
        slot3: Int32,
        ph3: Int32,
        seq2: Int32,
        b_out_my: Int32,
        b_glob_my: Int32,
        live_m: Int32,
        num_live: Int32,
        fc2: cute.Tensor,
        max_slot: Int32,
        lane: Int32,
        w_n: Int32,
        b_half: Int32,
        streaming: Int32,
        active_m: cutlass.Constexpr,
    ):
        """Run one output block-pair with static-shape ``total[active_m, 4, 4]``."""
        bar4_full_off = self.ws_fc2_bar_off
        bar4_empty_off = bar4_full_off + 32
        bar3_full_off = bar4_empty_off + 32
        bar3_empty_off = bar3_full_off + 24
        bar2_full_off = bar3_empty_off + 24
        bar2_empty_off = bar2_full_off + 16

        total = cute.make_rmem_tensor((active_m, 4, 4), Float32)
        total.fill(Float32(0.0))

        if cutlass.const_expr(active_m <= 4):
            for u_loc in cutlass.range(uc):
                slot = seq4 & Int32(3)
                phase = (seq4 >> Int32(2)) & Int32(1)
                _mbar_wait(buf + Int32(bar4_full_off) + slot * Int32(8), phase)
                a_cur = (
                    (buf + u_loc * Int32(4 * _A_TILE_BYTES))
                    if is_pin != Int32(0)
                    else (buf + slot * Int32(self.ws_fc2_str4_stage_bytes))
                )
                w_cur = (
                    (buf + Int32(self.ws_fc2_pin4_w_off) + slot * Int32(_FC2_W_PAIR_BYTES))
                    if is_pin != Int32(0)
                    else (a_cur + Int32(4 * _A_TILE_BYTES))
                )
                b_cur = w_cur + b_half * Int32(_K128_W_BYTES)
                _mma_k128_unscaled_from_smem(total, a_cur, b_cur, lane, w_n, active_m)
                _fence_proxy_async_shared_cta()
                _mbar_arrive(buf + Int32(bar4_empty_off) + slot * Int32(8))
                seq4 += Int32(1)
        elif cutlass.const_expr(active_m <= 6):
            # 3-stage coupled str6 ring (covers 5..6 tiles for BOTH Spark TP6 & RTX TP2!).
            for u_loc in cutlass.range(uc):
                _mbar_wait(buf + Int32(bar3_full_off) + slot3 * Int32(8), ph3)
                a_cur = buf + slot3 * Int32(self.ws_fc2_str6_stage_bytes)
                b_cur = a_cur + Int32(6 * _A_TILE_BYTES) + b_half * Int32(_K128_W_BYTES)
                _mma_k128_unscaled_from_smem(total, a_cur, b_cur, lane, w_n, active_m)
                _fence_proxy_async_shared_cta()
                _mbar_arrive(buf + Int32(bar3_empty_off) + slot3 * Int32(8))
                slot3 += Int32(1)
                if slot3 == Int32(3):
                    slot3 = Int32(0)
                    ph3 ^= Int32(1)
        else:
            # 2-stage coupled str8 ring (7..8 tiles).
            for u_loc in cutlass.range(uc):
                slot = seq2 & Int32(1)
                phase = (seq2 >> Int32(1)) & Int32(1)
                _mbar_wait(buf + Int32(bar2_full_off) + slot * Int32(8), phase)
                a_cur = buf + slot * Int32(self.ws_fc2_str8_stage_bytes)
                b_cur = a_cur + Int32(8 * _A_TILE_BYTES) + b_half * Int32(_K128_W_BYTES)
                _mma_k128_unscaled_from_smem(total, a_cur, b_cur, lane, w_n, active_m)
                _fence_proxy_async_shared_cta()
                _mbar_arrive(buf + Int32(bar2_empty_off) + slot * Int32(8))
                seq2 += Int32(1)

        s_slots_hdr = hdr + Int32(32)
        sv_b16 = _ld_shared_b16_u32(hdr + Int32(544) + b_glob_my * Int32(2))
        sv_f32, _ = half2_to_float2_scaled(sv_b16, Float32(1.0))
        scale_my = Float32(PMUL_SCALE) * sv_f32

        b_base = Int64(fc2.iterator.toint()) + b_out_my.to(Int64) * max_slot.to(Int64) * Int64(_FC2_ROW_BYTES)
        s_epi_wg = buf + Int32(self.ws_fc2_epi_off) + b_half * Int32(_FC2_EPI_WG_BYTES)
        r_mma = lane >> Int32(2)
        k_lane_off = (lane & Int32(3)) * Int32(2)

        # Parallel WG0+WG1 4-row exact IEEE FP32 SMEM epilogue (0 bank conflicts,
        # 100% coalesced 512B full-row stores, warp-uniform skip on empty quarters!).
        for idx in cutlass.range_constexpr(active_m):
            if Int32(idx) < num_live:
                tc = (live_m >> Int32(idx * 3)) & Int32(7)
                my_slot = (
                    ld_shared_i32_relaxed(s_slots_hdr + (tc * Int32(16) + lane) * Int32(4))
                    if lane < Int32(16)
                    else Int32(-1)
                )
                valid_q_mask = ballot_sync_u32(
                    ((lane < Int32(16)) & (my_slot >= Int32(0)) & (my_slot < max_slot)).to(Int32)
                )
                for half_r in cutlass.range_constexpr(2):
                    for sub_r in cutlass.range_constexpr(2):
                        q_r = 2 * half_r + sub_r
                        if ((valid_q_mask >> Uint32(q_r * 4)) & Uint32(0xF)) != Uint32(0):
                            if (r_mma >> Int32(2)) == Int32(sub_r):
                                r_in_4 = r_mma & Int32(3)
                                for n in cutlass.range_constexpr(4):
                                    col = w_n * Int32(32) + Int32(n * 8) + k_lane_off
                                    s_off = (r_in_4 * Int32(_FC2_EPI_STRIDE_F32) + col) * Int32(4)
                                    _st_shared_v2_f32(
                                        s_epi_wg + s_off,
                                        total[idx, n, 2 * half_r] * scale_my,
                                        total[idx, n, 2 * half_r + 1] * scale_my,
                                    )
                            _bar_sync_wg(b_half + Int32(1))

                            rr = Int32(q_r * 4) + w_n
                            sl = cute.arch.shuffle_sync(my_slot, rr)
                            if sl >= Int32(0) and sl < max_slot:
                                sb_off = (w_n * Int32(_FC2_EPI_STRIDE_F32) + lane * Int32(4)) * Int32(4)
                                f0, f1, f2, f3 = ld_shared_v4_f32(s_epi_wg + sb_off)
                                dst = b_base + sl.to(Int64) * Int64(_FC2_ROW_BYTES) + lane.to(Int64) * Int64(16)
                                if streaming != Int32(0):
                                    _st_global_cs_v4_f32(dst, f0, f1, f2, f3)
                                else:
                                    st_global_v4_f32(dst, f0, f1, f2, f3)
                            _bar_sync_wg(b_half + Int32(1))

        return seq4, slot3, ph3, seq2

    @cute.jit
    def _fc2_count_active(
        self,
        groups: Int32,
        group_expert: cute.Tensor,
    ) -> Int32:
        """Count total active even/odd same-expert pair tasks across ``0..groups-1``."""
        ag = Int32(0)
        run_e = Int32(-1)
        run_i = Int32(0)
        g = Int32(0)
        while g < groups:
            e = group_expert[g]
            if e == run_e:
                run_i += Int32(1)
            else:
                run_e = e
                run_i = Int32(0)
            if (run_i & Int32(1)) == Int32(0):
                ag += Int32(1)
            g += Int32(1)
        return ag

    @cute.kernel
    def fc2_ws_kernel(
        self,
        pointers: cute.Tensor,
        group_expert: cute.Tensor,
        route_slots: cute.Tensor,
        group_count: cute.Tensor,
        unit_count: cute.Tensor,
        unit_map: cute.Tensor,
        intermediate: cute.Tensor,
        fc2: cute.Tensor,
        rows: Int32,
        unit_limit: Int32,
        slice_base: Int32,
        slice_blocks: Int32,
        streaming: Int32,
    ):
        smem = utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[Uint32, (self.ws_fc2_smem_bytes + 3) // 4], 1024
            ]

        storage = smem.allocate(Storage)
        buf = shared_ptr_to_u32(storage.words.data_ptr())
        bar4_full_off = self.ws_fc2_bar_off
        bar4_empty_off = bar4_full_off + 32
        bar3_full_off = bar4_empty_off + 32
        bar3_empty_off = bar3_full_off + 24
        bar2_full_off = bar3_empty_off + 24
        bar2_empty_off = bar2_full_off + 16
        bar_a_ready_off = bar2_empty_off + 16
        bar_a_free_off = bar_a_ready_off + 8
        bar_tfull_off = bar_a_free_off + 8
        bar_tempty_off = bar_tfull_off + 16

        tid = Int32(cute.arch.thread_idx()[0])

        if tid == Int32(0):
            w_arr4 = Int32(1) if unit_limit <= Int32(4) else Int32(_WS_PRODUCER_THREADS + 1)
            for s in cutlass.range_constexpr(4):
                _mbar_init(buf + Int32(bar4_full_off + 8 * s), w_arr4)
                _mbar_init(buf + Int32(bar4_empty_off + 8 * s), Int32(_WS_CONSUMER_THREADS))
            for s in cutlass.range_constexpr(3):
                _mbar_init(buf + Int32(bar3_full_off + 8 * s), Int32(_WS_PRODUCER_THREADS + 1))
                _mbar_init(buf + Int32(bar3_empty_off + 8 * s), Int32(_WS_CONSUMER_THREADS))
            for s in cutlass.range_constexpr(2):
                _mbar_init(buf + Int32(bar2_full_off + 8 * s), Int32(_WS_PRODUCER_THREADS + 1))
                _mbar_init(buf + Int32(bar2_empty_off + 8 * s), Int32(_WS_CONSUMER_THREADS))
            _mbar_init(buf + Int32(bar_a_ready_off), Int32(_WS_PRODUCER_THREADS))
            _mbar_init(buf + Int32(bar_a_free_off), Int32(_WS_CONSUMER_THREADS))
            for s in cutlass.range_constexpr(_WS_TILE_STAGES):
                _mbar_init(buf + Int32(bar_tfull_off + 8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(buf + Int32(bar_tempty_off + 8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_FC2_PRODUCER_REGS)
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            lane = ptid & Int32(31)
            c_p = ptid & Int32(15)
            r_p0 = ptid >> Int32(4)
            r_p1 = r_p0 + Int32(8)
            off_p0 = (r_p0 * Int32(16) + (c_p ^ (r_p0 & Int32(7)))) * Int32(16)
            off_p1 = (r_p1 * Int32(16) + (c_p ^ (r_p1 & Int32(7)))) * Int32(16)

            step = max(Int32(1), Int32(cute.arch.grid_dim()[0]))
            groups = group_count[0]
            if groups < Int32(0) or groups > Int32(self.max_groups):
                groups = Int32(0)
            max_slot = rows * Int32(TOP_K)
            pin_cap = (unit_limit <= Int32(4)).to(Int32)

            if ptid == Int32(0):
                ag_cnt = self._fc2_count_active(groups, group_expert)
                st_shared_i32(buf + Int32(self.ws_fc2_task_off + 4), ag_cnt)
            _bar_sync_prod()
            active_groups = ld_shared_i32_relaxed(buf + Int32(self.ws_fc2_task_off + 4))

            pair_slices = slice_blocks >> Int32(1)
            bulk_ag = (active_groups // step) * step
            limit_tasks = bulk_ag + (active_groups - bulk_ag) * pair_slices

            inter_addr = Int64(intermediate.iterator.toint())
            policy = create_l2_evict_first_policy()
            hdr_off = self.ws_fc2_hdr_off
            hdr_bytes = self.ws_fc2_hdr_bytes

            seq4 = Int32(0)
            seq3 = Int32(0)
            slot3 = Int32(0)
            ep3 = Int32(1)
            seq2 = Int32(0)
            pin_seq = Int32(0)
            pin_pending = Int32(0)
            last_mode = Int32(-1)  # -1=none, 0=pin4, 1=str4, 2=str6, 3=str8
            ti = Int32(0)
            cur_g = Int32(-1)
            cur_ag = Int32(-1)
            cur_run_e = Int32(-1)
            cur_run_i = Int32(0)
            task = Int32(cute.arch.block_idx()[0])

            while task < limit_tasks:
                target_ag = Int32(0)
                bp_start = Int32(0)
                bp_count = pair_slices
                if task < bulk_ag:
                    target_ag = task
                else:
                    t_rem = task - bulk_ag
                    target_ag = bulk_ag + (t_rem // pair_slices)
                    bp_start = t_rem % pair_slices
                    bp_count = Int32(1)

                while cur_ag < target_ag and cur_g + Int32(1) < groups:
                    cur_g += Int32(1)
                    e_c = group_expert[cur_g]
                    if e_c == cur_run_e:
                        cur_run_i += Int32(1)
                    else:
                        cur_run_e = e_c
                        cur_run_i = Int32(0)
                    if (cur_run_i & Int32(1)) == Int32(0):
                        cur_ag += Int32(1)

                if cur_ag == target_ag:
                    group = cur_g
                    expert = group_expert[group]
                    pair_next = Int32(0)
                    if group + Int32(1) < groups:
                        if group_expert[group + Int32(1)] == expert:
                            pair_next = Int32(1)

                    gbase = group.to(Int64) * Int64(64)
                    s_lo = route_slots[gbase + lane.to(Int64)]
                    s_hi = route_slots[gbase + Int64(32) + lane.to(Int64)]
                    v_lo = ballot_sync_u32(((s_lo >= Int32(0)) & (s_lo < max_slot)).to(Int32))
                    v_hi = ballot_sync_u32(((s_hi >= Int32(0)) & (s_hi < max_slot)).to(Int32))
                    num_live = Int32(0)
                    live_m = Int32(0)
                    for m in cutlass.range_constexpr(4):
                        w = v_lo if m < 2 else v_hi
                        if ((w >> Uint32(16 * (m & 1))) & Uint32(0xFFFF)) != Uint32(0):
                            live_m = live_m | (Int32(m) << (num_live * Int32(3)))
                            num_live += Int32(1)

                    s2_lo = Int32(-1)
                    s2_hi = Int32(-1)
                    if pair_next != Int32(0):
                        g2base = (group + Int32(1)).to(Int64) * Int64(64)
                        s2_lo = route_slots[g2base + lane.to(Int64)]
                        s2_hi = route_slots[g2base + Int64(32) + lane.to(Int64)]
                        v2_lo = ballot_sync_u32(((s2_lo >= Int32(0)) & (s2_lo < max_slot)).to(Int32))
                        v2_hi = ballot_sync_u32(((s2_hi >= Int32(0)) & (s2_hi < max_slot)).to(Int32))
                        for m2 in cutlass.range_constexpr(4):
                            w2 = v2_lo if m2 < 2 else v2_hi
                            if ((w2 >> Uint32(16 * (m2 & 1))) & Uint32(0xFFFF)) != Uint32(0):
                                live_m = live_m | (Int32(4 + m2) << (num_live * Int32(3)))
                                num_live += Int32(1)

                    if num_live > Int32(0):
                        uc = Int32(0)
                        if expert >= Int32(0) and expert < Int32(EXPERTS):
                            uc = unit_count[expert]
                            if uc > unit_limit:
                                uc = unit_limit

                        cur_mode = Int32(3)
                        if num_live <= Int32(4):
                            cur_mode = Int32(0) if pin_cap != Int32(0) else Int32(1)
                        elif num_live <= Int32(6):
                            cur_mode = Int32(2)

                        # Preload sv_block scales (28 x FP16) into header once per task!
                        sv_val = Uint32(0)
                        if ptid < Int32(K_BLOCKS) and uc > Int32(0):
                            u0 = unit_map[expert.to(Int64) * Int64(UNITS)]
                            if u0 >= Int32(0) and u0 < Int32(UNITS):
                                d0 = (expert.to(Int64) * Int64(UNITS) + u0.to(Int64)) * Int64(3) + Int64(2)
                                sv_ptr = pointers[d0 * Int64(3) + Int64(2)]
                                if sv_ptr != Int64(0):
                                    sv_val = ld_global_b16(sv_ptr + ptid.to(Int64) * Int64(2))

                        hslot = ti & Int32(1)
                        _mbar_wait(
                            buf + Int32(bar_tempty_off) + hslot * Int32(8),
                            ((ti >> Int32(1)) & Int32(1)) ^ Int32(1),
                        )
                        hdr = buf + Int32(hdr_off) + hslot * Int32(hdr_bytes)
                        s_slots_hdr = hdr + Int32(32)
                        if ptid == Int32(0):
                            st_shared_i32(hdr, num_live)
                            st_shared_i32(hdr + Int32(4), live_m)
                            st_shared_i32(hdr + Int32(8), uc)
                            st_shared_i32(hdr + Int32(12), cur_mode)
                            st_shared_i32(hdr + Int32(16), bp_start)
                            st_shared_i32(hdr + Int32(20), bp_count)
                        if ptid < Int32(32):
                            st_shared_i32(s_slots_hdr + lane * Int32(4), s_lo)
                            st_shared_i32(s_slots_hdr + (lane + Int32(32)) * Int32(4), s_hi)
                            st_shared_i32(s_slots_hdr + (lane + Int32(64)) * Int32(4), s2_lo)
                            st_shared_i32(s_slots_hdr + (lane + Int32(96)) * Int32(4), s2_hi)
                        if ptid < Int32(K_BLOCKS):
                            _st_shared_b16(hdr + Int32(544) + ptid * Int32(2), sv_val)
                        _bar_sync_prod()
                        _mbar_arrive(buf + Int32(bar_tfull_off) + hslot * Int32(8))
                        ti += Int32(1)

                        if uc > Int32(0):
                            # Drain previous ring layout in buf whenever mode changes.
                            if last_mode >= Int32(0) and last_mode != cur_mode:
                                if last_mode == Int32(0):
                                    if pin_pending != Int32(0):
                                        _mbar_wait(
                                            buf + Int32(bar_a_free_off),
                                            (pin_seq - Int32(1)) & Int32(1),
                                        )
                                        pin_pending = Int32(0)
                                elif last_mode == Int32(1):
                                    for back in cutlass.range_constexpr(4):
                                        if seq4 > Int32(back):
                                            sb = seq4 - Int32(1 + back)
                                            _mbar_wait(
                                                buf + Int32(bar4_empty_off) + (sb & Int32(3)) * Int32(8),
                                                (sb >> Int32(2)) & Int32(1),
                                            )
                                elif last_mode == Int32(2):
                                    for back in cutlass.range_constexpr(3):
                                        if seq3 > Int32(back):
                                            sb = seq3 - Int32(1 + back)
                                            _mbar_wait(
                                                buf + Int32(bar3_empty_off) + (Uint32(sb) % Uint32(3)).to(Int32) * Int32(8),
                                                ((Uint32(sb) // Uint32(3)) & Uint32(1)).to(Int32),
                                            )
                                else:
                                    for back in cutlass.range_constexpr(2):
                                        if seq2 > Int32(back):
                                            sb = seq2 - Int32(1 + back)
                                            _mbar_wait(
                                                buf + Int32(bar2_empty_off) + (sb & Int32(1)) * Int32(8),
                                                (sb >> Int32(1)) & Int32(1),
                                            )
                            last_mode = cur_mode

                            next_after = group + Int32(1) + pair_next
                            last_reader = Int32(1)
                            if next_after < groups:
                                if group_expert[next_after] == expert:
                                    last_reader = Int32(0)

                            my_pay = Int64(0)
                            if ptid < uc:
                                my_u = unit_map[expert.to(Int64) * Int64(UNITS) + ptid.to(Int64)]
                                if my_u >= Int32(0) and my_u < Int32(UNITS):
                                    my_d = (expert.to(Int64) * Int64(UNITS) + my_u.to(Int64)) * Int64(3) + Int64(2)
                                    my_pay = pointers[my_d * Int64(3)]

                            inter_col_base = inter_addr + c_p.to(Int64) * Int64(16)
                            total_steps = bp_count * uc

                            if cur_mode == Int32(0):
                                # pin4: SMEM-pinned A (4 units x 4 tiles) + 4-stage W ring (& 3 mask)!
                                if pin_pending != Int32(0):
                                    _mbar_wait(
                                        buf + Int32(bar_a_free_off),
                                        (pin_seq - Int32(1)) & Int32(1),
                                    )
                                    pin_pending = Int32(0)
                                for u_loc in cutlass.range(uc):
                                    u_smem_base = buf + u_loc * Int32(4 * _A_TILE_BYTES)
                                    u_col_off = u_loc.to(Int64) * Int64(256)
                                    for idx in cutlass.range_constexpr(4):
                                        if Int32(idx) < num_live:
                                            tc = (live_m >> Int32(idx * 3)) & Int32(7)
                                            sl0 = ld_shared_i32_relaxed(s_slots_hdr + (tc * Int32(16) + r_p0) * Int32(4))
                                            sl1 = ld_shared_i32_relaxed(s_slots_hdr + (tc * Int32(16) + r_p1) * Int32(4))
                                            v0 = ((sl0 >= Int32(0)) & (sl0 < max_slot)).to(Int32)
                                            v1 = ((sl1 >= Int32(0)) & (sl1 < max_slot)).to(Int32)
                                            safe0 = sl0 if v0 != Int32(0) else Int32(0)
                                            safe1 = sl1 if v1 != Int32(0) else Int32(0)
                                            t_dst = u_smem_base + Int32(idx * _A_TILE_BYTES)
                                            s0_addr = inter_col_base + (safe0.to(Int64) * unit_limit.to(Int64)) * Int64(256) + u_col_off
                                            s1_addr = inter_col_base + (safe1.to(Int64) * unit_limit.to(Int64)) * Int64(256) + u_col_off
                                            cp_async4_shared_global_cg_zfill(t_dst + off_p0, s0_addr, v0, Int32(1))
                                            cp_async4_shared_global_cg_zfill(t_dst + off_p1, s1_addr, v1, Int32(1))
                                cute.arch.cp_async_commit_group()
                                cute.arch.cp_async_wait_group(0)
                                _mbar_arrive(buf + Int32(bar_a_ready_off))
                                pin_seq += Int32(1)
                                pin_pending = Int32(1)

                                for bp_i in cutlass.range(bp_count):
                                    b0 = slice_base + (bp_start + bp_i) * Int32(2)
                                    w_tile_off = _tile_byte_offset(b0 * Int32(64))
                                    for u_loc in cutlass.range(uc):
                                        slot = seq4 & Int32(3)
                                        if ptid < Int32(32):
                                            pay = shfl_sync_idx_i64(my_pay, u_loc)
                                            if ptid == Int32(0):
                                                _mbar_wait(
                                                    buf + Int32(bar4_empty_off) + slot * Int32(8),
                                                    ((seq4 >> Int32(2)) & Int32(1)) ^ Int32(1),
                                                )
                                                w_full = buf + Int32(bar4_full_off) + slot * Int32(8)
                                                if pay != Int64(0):
                                                    w_dst = buf + Int32(self.ws_fc2_pin4_w_off) + slot * Int32(_FC2_W_PAIR_BYTES)
                                                    _mbar_arrive_expect_tx(w_full, Int32(_FC2_W_PAIR_BYTES))
                                                    if last_reader != Int32(0):
                                                        cp_async_bulk_g2s_mbar_l2hint(
                                                            w_dst, pay + w_tile_off, Int32(_FC2_W_PAIR_BYTES), w_full, policy
                                                        )
                                                    else:
                                                        cp_async_bulk_g2s_mbar(
                                                            w_dst, pay + w_tile_off, Int32(_FC2_W_PAIR_BYTES), w_full
                                                        )
                                                else:
                                                    _mbar_arrive(w_full)
                                        seq4 += Int32(1)
                            elif cur_mode == Int32(1):
                                # str4: 4-stage coupled ring with 2-stage cp.async pipelining (racecheck-clean!).
                                bp_i = Int32(0)
                                u_loc = Int32(0)
                                slot_p = seq4 & Int32(3)
                                self._fc2_ws_issue_str(
                                    buf, s_slots_hdr, slot_p, ((seq4 >> Int32(2)) & Int32(1)) ^ Int32(1),
                                    slice_base + (bp_start + bp_i) * Int32(2), u_loc,
                                    ptid, my_pay, last_reader, policy, inter_col_base, unit_limit,
                                    max_slot, num_live, live_m, r_p0, r_p1, off_p0, off_p1,
                                    bar4_full_off, bar4_empty_off, self.ws_fc2_str4_stage_bytes, 4,
                                )
                                seq4 += Int32(1)
                                for _st in cutlass.range(total_steps - Int32(1)):
                                    u_loc += Int32(1)
                                    if u_loc == uc:
                                        u_loc = Int32(0)
                                        bp_i += Int32(1)
                                    slot_n = seq4 & Int32(3)
                                    self._fc2_ws_issue_str(
                                        buf, s_slots_hdr, slot_n, ((seq4 >> Int32(2)) & Int32(1)) ^ Int32(1),
                                        slice_base + (bp_start + bp_i) * Int32(2), u_loc,
                                        ptid, my_pay, last_reader, policy, inter_col_base, unit_limit,
                                        max_slot, num_live, live_m, r_p0, r_p1, off_p0, off_p1,
                                        bar4_full_off, bar4_empty_off, self.ws_fc2_str4_stage_bytes, 4,
                                    )
                                    cute.arch.cp_async_wait_group(1)
                                    _mbar_arrive(buf + Int32(bar4_full_off) + slot_p * Int32(8))
                                    slot_p = slot_n
                                    seq4 += Int32(1)
                                cute.arch.cp_async_wait_group(0)
                                _mbar_arrive(buf + Int32(bar4_full_off) + slot_p * Int32(8))
                            elif cur_mode == Int32(2):
                                # str6: 3-stage coupled ring (5..6 tiles) with 2-stage cp.async pipelining!
                                bp_i = Int32(0)
                                u_loc = Int32(0)
                                slot_p = slot3
                                self._fc2_ws_issue_str(
                                    buf, s_slots_hdr, slot3, ep3,
                                    slice_base + (bp_start + bp_i) * Int32(2), u_loc,
                                    ptid, my_pay, last_reader, policy, inter_col_base, unit_limit,
                                    max_slot, num_live, live_m, r_p0, r_p1, off_p0, off_p1,
                                    bar3_full_off, bar3_empty_off, self.ws_fc2_str6_stage_bytes, 6,
                                )
                                seq3 += Int32(1)
                                slot3 += Int32(1)
                                if slot3 == Int32(3):
                                    slot3 = Int32(0)
                                    ep3 ^= Int32(1)
                                for _st in cutlass.range(total_steps - Int32(1)):
                                    u_loc += Int32(1)
                                    if u_loc == uc:
                                        u_loc = Int32(0)
                                        bp_i += Int32(1)
                                    slot_n = slot3
                                    self._fc2_ws_issue_str(
                                        buf, s_slots_hdr, slot3, ep3,
                                        slice_base + (bp_start + bp_i) * Int32(2), u_loc,
                                        ptid, my_pay, last_reader, policy, inter_col_base, unit_limit,
                                        max_slot, num_live, live_m, r_p0, r_p1, off_p0, off_p1,
                                        bar3_full_off, bar3_empty_off, self.ws_fc2_str6_stage_bytes, 6,
                                    )
                                    cute.arch.cp_async_wait_group(1)
                                    _mbar_arrive(buf + Int32(bar3_full_off) + slot_p * Int32(8))
                                    slot_p = slot_n
                                    seq3 += Int32(1)
                                    slot3 += Int32(1)
                                    if slot3 == Int32(3):
                                        slot3 = Int32(0)
                                        ep3 ^= Int32(1)
                                cute.arch.cp_async_wait_group(0)
                                _mbar_arrive(buf + Int32(bar3_full_off) + slot_p * Int32(8))
                            else:
                                # str8: 2-stage coupled ring (7..8 tiles) with 2-stage cp.async pipelining!
                                bp_i = Int32(0)
                                u_loc = Int32(0)
                                slot_p = seq2 & Int32(1)
                                self._fc2_ws_issue_str(
                                    buf, s_slots_hdr, slot_p, ((seq2 >> Int32(1)) & Int32(1)) ^ Int32(1),
                                    slice_base + (bp_start + bp_i) * Int32(2), u_loc,
                                    ptid, my_pay, last_reader, policy, inter_col_base, unit_limit,
                                    max_slot, num_live, live_m, r_p0, r_p1, off_p0, off_p1,
                                    bar2_full_off, bar2_empty_off, self.ws_fc2_str8_stage_bytes, 8,
                                )
                                seq2 += Int32(1)
                                for _st in cutlass.range(total_steps - Int32(1)):
                                    u_loc += Int32(1)
                                    if u_loc == uc:
                                        u_loc = Int32(0)
                                        bp_i += Int32(1)
                                    slot_n = seq2 & Int32(1)
                                    self._fc2_ws_issue_str(
                                        buf, s_slots_hdr, slot_n, ((seq2 >> Int32(1)) & Int32(1)) ^ Int32(1),
                                        slice_base + (bp_start + bp_i) * Int32(2), u_loc,
                                        ptid, my_pay, last_reader, policy, inter_col_base, unit_limit,
                                        max_slot, num_live, live_m, r_p0, r_p1, off_p0, off_p1,
                                        bar2_full_off, bar2_empty_off, self.ws_fc2_str8_stage_bytes, 8,
                                    )
                                    cute.arch.cp_async_wait_group(1)
                                    _mbar_arrive(buf + Int32(bar2_full_off) + slot_p * Int32(8))
                                    slot_p = slot_n
                                    seq2 += Int32(1)
                                cute.arch.cp_async_wait_group(0)
                                _mbar_arrive(buf + Int32(bar2_full_off) + slot_p * Int32(8))
                            _bar_sync_prod()
                task += step

            # Signal sentinel header to consumer warpgroup.
            hslot = ti & Int32(1)
            _mbar_wait(
                buf + Int32(bar_tempty_off) + hslot * Int32(8),
                ((ti >> Int32(1)) & Int32(1)) ^ Int32(1),
            )
            if ptid == Int32(0):
                st_shared_i32(buf + Int32(hdr_off) + hslot * Int32(hdr_bytes), Int32(-1))
            _mbar_arrive(buf + Int32(bar_tfull_off) + hslot * Int32(8))
        else:
            cute.arch.warpgroup_reg_alloc(_FC2_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            b_half = cw >> Int32(2)
            w_n = cw & Int32(3)

            max_slot = rows * Int32(TOP_K)
            hdr_off = self.ws_fc2_hdr_off
            hdr_bytes = self.ws_fc2_hdr_bytes

            seq4 = Int32(0)
            slot3 = Int32(0)
            ph3 = Int32(0)
            seq2 = Int32(0)
            pin_seq = Int32(0)
            ti = Int32(0)
            done_c = Int32(0)

            while done_c == Int32(0):
                hslot = ti & Int32(1)
                _mbar_wait(
                    buf + Int32(bar_tfull_off) + hslot * Int32(8),
                    (ti >> Int32(1)) & Int32(1),
                )
                hdr = buf + Int32(hdr_off) + hslot * Int32(hdr_bytes)
                num_live = ld_shared_i32_relaxed(hdr)
                if num_live < Int32(0):
                    done_c = Int32(1)
                else:
                    live_m = ld_shared_i32_relaxed(hdr + Int32(4))
                    uc = ld_shared_i32_relaxed(hdr + Int32(8))
                    cur_mode = ld_shared_i32_relaxed(hdr + Int32(12))
                    bp_start = ld_shared_i32_relaxed(hdr + Int32(16))
                    bp_count = ld_shared_i32_relaxed(hdr + Int32(20))

                    is_pin = (cur_mode == Int32(0)).to(Int32)
                    pin_act = ((is_pin != Int32(0)) & (uc > Int32(0))).to(Int32)
                    if pin_act != Int32(0):
                        _mbar_wait(buf + Int32(bar_a_ready_off), (pin_seq & Int32(1)))

                    for bp_i in cutlass.range(bp_count):
                        b_local0 = (bp_start + bp_i) * Int32(2)
                        b_out_my = b_local0 + b_half
                        b_glob_my = slice_base + b_out_my
                        live_m_b = bind_loop_i32(live_m, bp_i)

                        if num_live == Int32(5):
                            seq4, slot3, ph3, seq2 = self._fc2_ws_consumer_bp(
                                buf, hdr, uc, is_pin, seq4, slot3, ph3, seq2, b_out_my, b_glob_my,
                                live_m_b, num_live, fc2, max_slot, lane, w_n, b_half, streaming, 5,
                            )
                        elif num_live == Int32(4):
                            seq4, slot3, ph3, seq2 = self._fc2_ws_consumer_bp(
                                buf, hdr, uc, is_pin, seq4, slot3, ph3, seq2, b_out_my, b_glob_my,
                                live_m_b, num_live, fc2, max_slot, lane, w_n, b_half, streaming, 4,
                            )
                        elif num_live == Int32(6):
                            seq4, slot3, ph3, seq2 = self._fc2_ws_consumer_bp(
                                buf, hdr, uc, is_pin, seq4, slot3, ph3, seq2, b_out_my, b_glob_my,
                                live_m_b, num_live, fc2, max_slot, lane, w_n, b_half, streaming, 6,
                            )
                        elif num_live >= Int32(7):
                            seq4, slot3, ph3, seq2 = self._fc2_ws_consumer_bp(
                                buf, hdr, uc, is_pin, seq4, slot3, ph3, seq2, b_out_my, b_glob_my,
                                live_m_b, num_live, fc2, max_slot, lane, w_n, b_half, streaming, 8,
                            )
                        elif num_live == Int32(1):
                            seq4, slot3, ph3, seq2 = self._fc2_ws_consumer_bp(
                                buf, hdr, uc, is_pin, seq4, slot3, ph3, seq2, b_out_my, b_glob_my,
                                live_m_b, num_live, fc2, max_slot, lane, w_n, b_half, streaming, 1,
                            )
                        elif num_live == Int32(2):
                            seq4, slot3, ph3, seq2 = self._fc2_ws_consumer_bp(
                                buf, hdr, uc, is_pin, seq4, slot3, ph3, seq2, b_out_my, b_glob_my,
                                live_m_b, num_live, fc2, max_slot, lane, w_n, b_half, streaming, 2,
                            )
                        else:
                            seq4, slot3, ph3, seq2 = self._fc2_ws_consumer_bp(
                                buf, hdr, uc, is_pin, seq4, slot3, ph3, seq2, b_out_my, b_glob_my,
                                live_m_b, num_live, fc2, max_slot, lane, w_n, b_half, streaming, 3,
                            )

                    _bar_sync_wg(b_half + Int32(1))
                    if pin_act != Int32(0):
                        _mbar_arrive(buf + Int32(bar_a_free_off))
                        pin_seq += Int32(1)
                    _mbar_arrive(buf + Int32(bar_tempty_off) + hslot * Int32(8))
                    ti += Int32(1)

    # ------------------------------------------------------------------
    # REDUCE KERNEL (256 threads, high-MLP exact FP32 512B -> FP32/BF16)
    # ------------------------------------------------------------------

    @cute.kernel
    def reduce_kernel(
        self,
        route_weights: cute.Tensor,
        fc2: cute.Tensor,
        signs_out: cute.Tensor,
        output: cute.Tensor,
        group_count: cute.Tensor,
        rows: Int32,
        slice_base: Int32,
        slice_blocks: Int32,
    ):
        """Token-level weighted sum in ascending slot order 0..15, inverse H128,
        ``signs_out``, and role-typed store (F32 for RTX, BF16 for Spark)."""
        groups = group_count[0]
        valid_groups = (groups > Int32(0)) and (groups <= Int32(self.max_groups))

        tid = Int32(cute.arch.thread_idx()[0])
        cta = Int32(cute.arch.block_idx()[0])
        grid = max(Int32(1), Int32(cute.arch.grid_dim()[0]))
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        task = cta * Int32(8) + warp
        step = grid * Int32(8)

        rw_addr = Int64(route_weights.iterator.toint())
        fc2_addr = Int64(fc2.iterator.toint())
        max_slot = rows * Int32(TOP_K)

        eff_w = cute.make_rmem_tensor(4, Float32)
        pf = cute.make_rmem_tensor((4, 4), Float32)

        while task < rows * slice_blocks:
            row = (Uint32(task) // Uint32(slice_blocks)).to(Int32)
            b_out = (Uint32(task) % Uint32(slice_blocks)).to(Int32)
            block = slice_base + b_out
            col = block * Int32(128) + lane * Int32(4)

            v0 = Float32(0.0)
            v1 = Float32(0.0)
            v2 = Float32(0.0)
            v3 = Float32(0.0)

            if valid_groups:
                row_route_base = row.to(Int64) * Int64(TOP_K)
                rw_ptr = rw_addr + row_route_base * Int64(4)
                slot_base = b_out.to(Int64) * max_slot.to(Int64) + row_route_base
                row_fc2_base = fc2_addr + slot_base * Int64(_FC2_ROW_BYTES) + lane.to(Int64) * Int64(16)

                # Four 4-slot MLP batches preserving exact ascending slot 0..15 FMA order!
                grp_k = Int32(0)
                while grp_k < Int32(4):
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(rw_ptr + (grp_k * Int32(16)).to(Int64))
                    eff_w[0] = u32_as_f32(w0)
                    eff_w[1] = u32_as_f32(w1)
                    eff_w[2] = u32_as_f32(w2)
                    eff_w[3] = u32_as_f32(w3)
                    g_base = row_fc2_base + (grp_k * Int32(4 * _FC2_ROW_BYTES)).to(Int64)
                    for s in cutlass.range_constexpr(4):
                        f0, f1, f2, f3 = _ld_global_lu_v4_f32_off(g_base, s * _FC2_ROW_BYTES)
                        pf[s, 0] = f0
                        pf[s, 1] = f1
                        pf[s, 2] = f2
                        pf[s, 3] = f3
                    for s in cutlass.range_constexpr(4):
                        ew_s = eff_w[s]
                        v0 = fma_rn_f32(ew_s, pf[s, 0], v0)
                        v1 = fma_rn_f32(ew_s, pf[s, 1], v1)
                        v2 = fma_rn_f32(ew_s, pf[s, 2], v2)
                        v3 = fma_rn_f32(ew_s, pf[s, 3], v3)
                    grp_k += Int32(1)

            h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
            signs = ld_global_nc_u32(Int64(signs_out.iterator.toint()) + col.to(Int64))
            o0 = h0 * signed_byte(signs, 0)
            o1 = h1 * signed_byte(signs, 1)
            o2 = h2 * signed_byte(signs, 2)
            o3 = h3 * signed_byte(signs, 3)

            out_elem_bytes = 4 if self.output_f32 else 2
            out_addr = Int64(output.iterator.toint())
            row_base = out_addr + row.to(Int64) * Int64(HIDDEN * out_elem_bytes)
            if cutlass.const_expr(self.row_addresses):
                row_base = cute.make_ptr(
                    Int64, out_addr, cute.AddressSpace.gmem, assumed_align=8
                )[row]
            if cutlass.const_expr(self.output_f32):
                _st_global_cs_v4_f32(row_base + col.to(Int64) * Int64(4), o0, o1, o2, o3)
            else:
                _store_bf16x4_cs(row_base + col.to(Int64) * Int64(2), o0, o1, o2, o3)
            task += step
