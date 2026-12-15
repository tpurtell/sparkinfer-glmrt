"""Fused wide input rotation companions: dual output (+routed_mix) and fused RMSNorm + wide rotation.

All programs live in this standalone module so existing 128-wide and norm programs
remain 100% SHA-256 byte-identical on SM120 and SM121 (Gate 3).

Capabilities:
- ``WideDualInput``: single-pass ``H_R = H_m (x) H_128`` for ``R in (2048, 4096)``
  that writes BOTH the full rotated output (BF16 or A8) AND the intermediate
  ``H_m`` BF16 ``routed_mixed_out`` from Step 1 FP32 registers (zero extra reads,
  zero extra butterfly work, zero extra rounding on the full rotated output).
- ``WideNormInput``: single-pass fused ``RMSNorm + wide rotation`` (plus optional
  ``norm_out`` write and optional ``routed_mixed_out`` co-production) for
  ``(K, R) in ((2048, 2048), (4096, 4096), (1536, 512))`` across ``bf16`` and
  ``a8`` epilogues, with full ``live_rows_ptr`` support. Uses exact TwoSum
  double-float sum-of-squares, one FP64 ``rsqrt`` per CTA, and zero-double-rounding
  48-bit-to-BF16 narrowing matching ``oracle_rms_norm_f64`` bit-for-bit.
"""
from __future__ import annotations

import math
import struct

import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cuda.bindings import driver as cuda
from cutlass import Float16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    f16x2_to_f32x2,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
)
from b12x._lib.live_rows import load_live_rows
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd._live_rows import with_live_rows
from b12x.integration.cuteafd.pointwise import _add, _mul, _sub
from b12x.moe._shared.kernels.w4a16.ws_a8 import f32x4_to_s8x4, prmt_b32

from ._fitq import FITQ_BITS, FITQ_T6
from ._fitq_a8 import _bf16x2_to_f32x2, _dp4a_s8_ones, _fmax_abs_f32, _fmax_f32, fitq_a8_scratch_bytes
from ._wide_input import (
    BLOCK,
    _butterfly_list,
    _had128_quad_scaled,
    _ld_shared_v4_f32,
    _pack_bf16_8,
    _shfl_butterfly_8,
    _st_shared_v4_f32,
    _unpack_and_mul_8,
    check_rotation,
)

_INV_SQRT_128 = 1.0 / math.sqrt(128.0)


def _f64_ptx_hex(value: float) -> str:
    bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]
    return f"0d{bits:016x}"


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
        "r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v2_f32(smem_addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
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
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _twosum(a: Float32, b: Float32):
    """Exact Knuth TwoSum using explicit IEEE-754 add.rn / sub.rn (no reassociation)."""
    s = _add(a, b)
    bb = _sub(s, a)
    e = _add(_sub(a, _sub(s, bb)), _sub(b, bb))
    return s, e


@cute.jit
def _df_add_f32(hi: Float32, lo: Float32, x: Float32):
    """Accumulate non-negative FP32 ``x`` into double-float ``(hi, lo)``."""
    s, e = _twosum(hi, x)
    return s, _add(lo, e)


@cute.jit
def _df_add_df(ahi: Float32, alo: Float32, bhi: Float32, blo: Float32):
    """Exact double-float addition ``(ahi, alo) + (bhi, blo)`` with renormalization."""
    s, e = _twosum(ahi, bhi)
    return _twosum(s, _add(_add(alo, blo), e))


@cute.jit
def _warp_sum_df(hi: Float32, lo: Float32):
    hi, lo = _twosum(hi, lo)
    for si in cutlass.range_constexpr(5):
        off = 1 << si
        phi = cute.arch.shuffle_sync_bfly(hi, offset=off)
        plo = cute.arch.shuffle_sync_bfly(lo, offset=off)
        hi, lo = _df_add_df(hi, lo, phi, plo)
    return hi, lo


@dsl_user_op
def _rsqrt_f64_split(
    sum_hi: Float32, sum_lo: Float32, k_hex: cutlass.Constexpr, eps_hex: cutlass.Constexpr,
    *, loc=None, ip=None,
):
    """Compute exact FP64 ``1 / sqrt((sum_hi + sum_lo) / K + eps)`` and split into (inv_hi, inv_lo) FP32."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Float32(sum_hi).ir_value(loc=loc, ip=ip), Float32(sum_lo).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .f64 d_sum, d_lo, d_k, d_eps, d_mean, d_sq, d_inv, d_hi, d_rem;\n"
        "  .reg .f32 f_hi, f_lo;\n"
        "  cvt.f64.f32 d_sum, $2;\n"
        "  cvt.f64.f32 d_lo, $3;\n"
        "  add.rn.f64 d_sum, d_sum, d_lo;\n"
        f"  mov.f64 d_k, {k_hex};\n"
        f"  mov.f64 d_eps, {eps_hex};\n"
        "  div.rn.f64 d_mean, d_sum, d_k;\n"
        "  add.rn.f64 d_mean, d_mean, d_eps;\n"
        "  sqrt.rn.f64 d_sq, d_mean;\n"
        "  mov.f64 d_inv, 0d3ff0000000000000;\n"
        "  div.rn.f64 d_inv, d_inv, d_sq;\n"
        "  cvt.rn.f32.f64 f_hi, d_inv;\n"
        "  cvt.f64.f32 d_hi, f_hi;\n"
        "  sub.rn.f64 d_rem, d_inv, d_hi;\n"
        "  cvt.rn.f32.f64 f_lo, d_rem;\n"
        "  mov.f32 $0, f_hi;\n"
        "  mov.f32 $1, f_lo;\n"
        "}",
        "=f,=f,f,f",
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
def _exact_norm_bf16x2(
    x_u32: Uint32, w_u32: Uint32, inv_hi: Float32, inv_lo: Float32, *, loc=None, ip=None
):
    """Compute exact 48-bit-rounded ``BF16(x * inv_rms * w)`` pair matching ``oracle_rms_norm_f64``.

    Returns ``(packed_bf16x2, f0_bf16_as_f32, f1_bf16_as_f32)`` with zero double-rounding.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.f32(), T.f32()]),
        [
            Uint32(x_u32).ir_value(loc=loc, ip=ip),
            Uint32(w_u32).ir_value(loc=loc, ip=ip),
            Float32(inv_hi).ir_value(loc=loc, ip=ip),
            Float32(inv_lo).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 out_pk;\n"
        "  .reg .u32 xlo, xhi, wlo, whi, bhi, blo, lo16, mag_lo, sxor, adj, f0u, f1u;\n"
        "  .reg .f32 fx0, fx1, fw0, fw1, xw0, xw1, ph0, pl0, ph1, pl1, negp, n0, n1;\n"
        "  .reg .pred p_tie, p_nz, p_opp;\n"
        "  shl.b32 xlo, $3, 16; and.b32 xhi, $3, 0xffff0000;\n"
        "  shl.b32 wlo, $4, 16; and.b32 whi, $4, 0xffff0000;\n"
        "  mov.b32 fx0, xlo; mov.b32 fx1, xhi;\n"
        "  mov.b32 fw0, wlo; mov.b32 fw1, whi;\n"
        "  mul.rn.f32 xw0, fx0, fw0;\n"
        "  mul.rn.f32 ph0, xw0, $5;\n"
        "  neg.f32 negp, ph0;\n"
        "  fma.rn.f32 pl0, xw0, $5, negp;\n"
        "  fma.rn.f32 pl0, xw0, $6, pl0;\n"
        "  mov.b32 bhi, ph0; mov.b32 blo, pl0;\n"
        "  and.b32 lo16, bhi, 0xffff; and.b32 mag_lo, blo, 0x7fffffff;\n"
        "  setp.eq.u32 p_tie, lo16, 0x8000; setp.ne.u32 p_nz, mag_lo, 0;\n"
        "  and.pred p_tie, p_tie, p_nz;\n"
        "  xor.b32 sxor, bhi, blo; setp.lt.s32 p_opp, sxor, 0;\n"
        "  selp.s32 adj, -1, 1, p_opp;\n"
        "  @p_tie add.u32 bhi, bhi, adj;\n"
        "  mov.b32 n0, bhi;\n"
        "  mul.rn.f32 xw1, fx1, fw1;\n"
        "  mul.rn.f32 ph1, xw1, $5;\n"
        "  neg.f32 negp, ph1;\n"
        "  fma.rn.f32 pl1, xw1, $5, negp;\n"
        "  fma.rn.f32 pl1, xw1, $6, pl1;\n"
        "  mov.b32 bhi, ph1; mov.b32 blo, pl1;\n"
        "  and.b32 lo16, bhi, 0xffff; and.b32 mag_lo, blo, 0x7fffffff;\n"
        "  setp.eq.u32 p_tie, lo16, 0x8000; setp.ne.u32 p_nz, mag_lo, 0;\n"
        "  and.pred p_tie, p_tie, p_nz;\n"
        "  xor.b32 sxor, bhi, blo; setp.lt.s32 p_opp, sxor, 0;\n"
        "  selp.s32 adj, -1, 1, p_opp;\n"
        "  @p_tie add.u32 bhi, bhi, adj;\n"
        "  mov.b32 n1, bhi;\n"
        "  cvt.rn.bf16x2.f32 out_pk, n1, n0;\n"
        "  shl.b32 f0u, out_pk, 16; and.b32 f1u, out_pk, 0xffff0000;\n"
        "  mov.b32 $0, out_pk;\n"
        "  mov.b32 $1, f0u;\n"
        "  mov.b32 $2, f1u;\n"
        "}",
        "=r,=f,=f,r,r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
    )


@cute.jit
def _norm_mul_8(
    x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32,
    w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32,
    s0: Uint32, s1: Uint32, s2: Uint32, s3: Uint32,
    inv_hi: Float32, inv_lo: Float32,
):
    """Apply exact BF16 RMSNorm to 8 elements, return (4 packed norm BF16x2, 8 scaled F32 values)."""
    pk0, nf0, nf1 = _exact_norm_bf16x2(x0, w0, inv_hi, inv_lo)
    pk1, nf2, nf3 = _exact_norm_bf16x2(x1, w1, inv_hi, inv_lo)
    pk2, nf4, nf5 = _exact_norm_bf16x2(x2, w2, inv_hi, inv_lo)
    pk3, nf6, nf7 = _exact_norm_bf16x2(x3, w3, inv_hi, inv_lo)
    sf0, sf1 = f16x2_to_f32x2(s0)
    sf2, sf3 = f16x2_to_f32x2(s1)
    sf4, sf5 = f16x2_to_f32x2(s2)
    sf6, sf7 = f16x2_to_f32x2(s3)
    return (
        pk0, pk1, pk2, pk3,
        _mul(nf0, sf0), _mul(nf1, sf1), _mul(nf2, sf2), _mul(nf3, sf3),
        _mul(nf4, sf4), _mul(nf5, sf5), _mul(nf6, sf6), _mul(nf7, sf7),
    )


@cute.jit
def _accum_sq_4words(x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32, hi: Float32, lo: Float32):
    f0, f1 = _bf16x2_to_f32x2(x0)
    f2, f3 = _bf16x2_to_f32x2(x1)
    f4, f5 = _bf16x2_to_f32x2(x2)
    f6, f7 = _bf16x2_to_f32x2(x3)
    hi, lo = _df_add_f32(hi, lo, _mul(f0, f0))
    hi, lo = _df_add_f32(hi, lo, _mul(f1, f1))
    hi, lo = _df_add_f32(hi, lo, _mul(f2, f2))
    hi, lo = _df_add_f32(hi, lo, _mul(f3, f3))
    hi, lo = _df_add_f32(hi, lo, _mul(f4, f4))
    hi, lo = _df_add_f32(hi, lo, _mul(f5, f5))
    hi, lo = _df_add_f32(hi, lo, _mul(f6, f6))
    hi, lo = _df_add_f32(hi, lo, _mul(f7, f7))
    return hi, lo


@cute.jit
def _store_bf16_quad(
    out_base: Int64, block_scales: cute.Pointer, k: cutlass.Constexpr,
    write_scales: cutlass.Constexpr, row: Int32, kb: Int32, lane: Int32,
    h0: Float32, h1: Float32, h2: Float32, h3: Float32,
):
    from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

    st_global_v2_u32(
        out_base + (row.to(Int64) * Int64(k) + (kb * Int32(BLOCK) + lane * Int32(4)).to(Int64)) * Int64(2),
        _pack_f32x2_to_bf16x2_rn(h0, h1),
        _pack_f32x2_to_bf16x2_rn(h2, h3),
    )
    if cutlass.const_expr(write_scales):
        ones = cute.make_tensor(block_scales, cute.make_layout(k // BLOCK))
        if row == Int32(0) and lane == Int32(0):
            ones[kb] = Float16(1.0)


@cute.jit
def _store_a8_quad(
    out_base: Int64, k: cutlass.Constexpr, aq_off: cutlass.Constexpr, asc_off: cutlass.Constexpr,
    rows: Int32, row: Int32, kb: Int32, lane: Int32,
    h0: Float32, h1: Float32, h2: Float32, h3: Float32,
):
    amax = _fmax_abs_f32(Float32(0.0), h0)
    amax = _fmax_abs_f32(amax, h1)
    amax = _fmax_abs_f32(amax, h2)
    amax = _fmax_abs_f32(amax, h3)
    for si in cutlass.range_constexpr(5):
        amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
    inv = Float32(0.0)
    if amax > Float32(0.0):
        inv = Float32(127.0) / amax
    natural = f32x4_to_s8x4(h0, h1, h2, h3, inv)
    src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
    lo_w = cute.arch.shuffle_sync(natural, src_lane)
    hi_w = cute.arch.shuffle_sync(natural, src_lane + Int32(2))
    packed = prmt_b32(lo_w, hi_w, 0x5410)
    if (lane & Int32(1)) != Int32(0):
        packed = prmt_b32(lo_w, hi_w, 0x7632)
    st_global_u32(
        out_base + Int64(aq_off) + row.to(Int64) * Int64(k) + (kb * Int32(BLOCK) + lane * Int32(4)).to(Int64),
        packed,
    )
    if lane == Int32(0):
        a_scale = amax * Float32(1.0 / 127.0)
        st_global_f32(
            out_base + Int64(asc_off) + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
            a_scale,
        )


# ---------------------------------------------------------------------------
# 1. Dual-Output Wide Input (full H_R + routed_mixed_out, no norm)
# ---------------------------------------------------------------------------

class WideDualInput:
    """Single-pass H_R (R=K in {2048, 4096}) writing both rotated output (bf16/a8) and routed_mixed_out."""

    def __init__(self, features: int, rotation: int, epilogue: str, max_rows: int, *,
                 block_scales: bool = False):
        if features != rotation or rotation not in (2048, 4096):
            raise ValueError(f"WideDualInput requires features==rotation in (2048, 4096), got {(features, rotation)}")
        if epilogue not in ("bf16", "a8"):
            raise ValueError(f"WideDualInput supports epilogue in ('bf16', 'a8'), got {epilogue!r}")
        self.k = int(features)
        self.rotation = int(rotation)
        self.max_rows = int(max_rows)
        self.epilogue = epilogue
        self.a8 = epilogue == "a8"
        self.block_scales = bool(block_scales) and (not self.a8)
        self.mix = self.rotation // BLOCK
        self.mix_stages = int(round(math.log2(self.mix)))
        self.inv_sqrt_m = 1.0 / math.sqrt(self.mix)
        self.aq_off = 0
        self.asc_off = ((self.max_rows * self.k + 255) // 256) * 256

    def _storage(self):
        smem_floats = self.mix * BLOCK

        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[Float32, smem_floats], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def launch_impl(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        block_scales: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            self.kernel(x, suh, out, block_scales, routed_mixed, rows, live_rows_ptr).launch(
                grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        block_scales: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        bid = Int32(cute.arch.block_idx()[0])
        gdim = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        s_buf = shared_ptr_to_u32(storage.buf.data_ptr())

        lane_b = lane & Int32(self.mix - 1)
        lane_half = lane >> Int32(4)
        blocks_per_warp = self.mix // 8
        sc_m = Float32(self.inv_sqrt_m)

        if cutlass.const_expr(self.block_scales):
            if bid == Int32(0) and lane == Int32(0) and live_rows > Int32(0):
                ones = cute.make_tensor(block_scales, cute.make_layout(self.k // BLOCK))
                for bi in cutlass.range_constexpr(blocks_per_warp):
                    ones[warp * Int32(blocks_per_warp) + Int32(bi)] = Float16(1.0)

        if cutlass.const_expr(self.mix == 32):
            q0 = warp * Int32(4)
            col_a = (lane_b * Int32(BLOCK) + warp * Int32(16)).to(Int64) * Int64(2)
        else:
            q0 = warp * Int32(4) + lane_half * Int32(2)
            col_a = (lane_b * Int32(BLOCK) + warp * Int32(16) + lane_half * Int32(8)).to(Int64) * Int64(2)
            sa0, sa1, sa2, sa3 = ld_global_nc_v4_u32(suh.toint() + col_a)

        per = live_rows // gdim
        rem = live_rows - per * gdim
        count = per + (bid < rem).to(Int32)
        if count > Int32(0):
            row = bid * per + min(bid, rem)
            done = Int32(0)
            while done < count:
                r_off = row.to(Int64) * Int64(self.k * 2)
                s_row_b = s_buf + lane_b * Int32(512)
                # Step 1: H_m * (1/sqrt(m)) -> write BF16 routed_mixed_out AND FP32 SMEM!
                if cutlass.const_expr(self.mix == 32):
                    for half in cutlass.range(2, unroll=1):
                        col_h = col_a + half.to(Int64) * Int64(16)
                        xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x.toint() + r_off + col_h)
                        ga0, ga1, ga2, ga3 = ld_global_nc_v4_u32(suh.toint() + col_h)
                        v0, v1, v2, v3, v4, v5, v6, v7 = _unpack_and_mul_8(
                            xa0, xa1, xa2, xa3, ga0, ga1, ga2, ga3
                        )
                        v0, v1, v2, v3, v4, v5, v6, v7 = _shfl_butterfly_8(
                            v0, v1, v2, v3, v4, v5, v6, v7, lane_b, 5
                        )
                        v0, v1, v2, v3 = _mul(v0, sc_m), _mul(v1, sc_m), _mul(v2, sc_m), _mul(v3, sc_m)
                        v4, v5, v6, v7 = _mul(v4, sc_m), _mul(v5, sc_m), _mul(v6, sc_m), _mul(v7, sc_m)
                        o0, o1, o2, o3 = _pack_bf16_8(v0, v1, v2, v3, v4, v5, v6, v7)
                        st_global_v4_u32(routed_mixed.toint() + r_off + col_h, o0, o1, o2, o3)
                        qh = q0 + half * Int32(2)
                        _st_shared_v4_f32(s_row_b + (qh ^ lane_b) * Int32(16), v0, v1, v2, v3)
                        _st_shared_v4_f32(s_row_b + ((qh + Int32(1)) ^ lane_b) * Int32(16), v4, v5, v6, v7)
                else:
                    xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x.toint() + r_off + col_a)
                    v0, v1, v2, v3, v4, v5, v6, v7 = _unpack_and_mul_8(xa0, xa1, xa2, xa3, sa0, sa1, sa2, sa3)
                    v0, v1, v2, v3, v4, v5, v6, v7 = _shfl_butterfly_8(
                        v0, v1, v2, v3, v4, v5, v6, v7, lane_b, self.mix_stages
                    )
                    v0, v1, v2, v3 = _mul(v0, sc_m), _mul(v1, sc_m), _mul(v2, sc_m), _mul(v3, sc_m)
                    v4, v5, v6, v7 = _mul(v4, sc_m), _mul(v5, sc_m), _mul(v6, sc_m), _mul(v7, sc_m)
                    o0, o1, o2, o3 = _pack_bf16_8(v0, v1, v2, v3, v4, v5, v6, v7)
                    st_global_v4_u32(routed_mixed.toint() + r_off + col_a, o0, o1, o2, o3)
                    _st_shared_v4_f32(s_row_b + (q0 ^ lane_b) * Int32(16), v0, v1, v2, v3)
                    _st_shared_v4_f32(s_row_b + ((q0 + Int32(1)) ^ lane_b) * Int32(16), v4, v5, v6, v7)

                cute.arch.sync_threads()

                # Step 2: H_128 * (1/sqrt(128)) from exact FP32 SMEM (single BF16/A8 rounding!).
                out_base = out.toint()
                for bi in cutlass.range(blocks_per_warp, unroll=1):
                    b = warp * Int32(blocks_per_warp) + bi
                    h0, h1, h2, h3 = _ld_shared_v4_f32(s_buf + b * Int32(512) + (lane ^ b) * Int32(16))
                    h0, h1, h2, h3 = _had128_quad_scaled(h0, h1, h2, h3, lane, _INV_SQRT_128)
                    if cutlass.const_expr(self.a8):
                        _store_a8_quad(out_base, self.k, self.aq_off, self.asc_off, rows, row, b, lane, h0, h1, h2, h3)
                    else:
                        _store_bf16_quad(out_base, block_scales, self.k, False, row, b, lane, h0, h1, h2, h3)

                done += Int32(1)
                row += Int32(1)
                if done < count:
                    cute.arch.sync_threads()


class _WideDualBf16:
    def __init__(self, core: WideDualInput):
        self.core = core

    @cute.jit
    def __call__(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        block_scales: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.core.launch_impl(x, suh, out, block_scales, routed_mixed, rows, cta_limit, stream)


class _WideDualBf16Live:
    def __init__(self, core: WideDualInput):
        self.core = core

    @cute.jit
    def __call__(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        block_scales: cute.Pointer, routed_mixed: cute.Pointer, live_rows_ptr: cute.Pointer,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.core.launch_impl(x, suh, out, block_scales, routed_mixed, rows, cta_limit, stream, live_rows_ptr)


class _WideDualA8:
    def __init__(self, core: WideDualInput):
        self.core = core

    @cute.jit
    def __call__(
        self, x: cute.Pointer, suh: cute.Pointer, scratch: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.core.launch_impl(x, suh, scratch, scratch, routed_mixed, rows, cta_limit, stream)


def compile_wide_input_dual_aot(
    *, features: int, rotation: int, epilogue: str = "bf16", max_rows: int = 4096,
    block_scales: bool = False, live_rows: bool = False,
):
    """Compile dual-output wide rotation (full H_R + routed_mixed_out in one launch)."""
    core = WideDualInput(features, rotation, epilogue, max_rows, block_scales=block_scales)
    if epilogue == "a8":
        if live_rows:
            raise ValueError("WideDualInput a8 does not use live_rows")
        scratch_bytes = fitq_a8_scratch_bytes(max_rows, features)
        operands = (
            Operand("x", torch.bfloat16, f"[rows,{features}]"),
            Operand("suh", torch.float16, f"[{features}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "out"),
            Operand("routed_mixed", torch.bfloat16, f"[rows,{features}]", "out"),
        )
        return compile_program(
            _WideDualA8(core), name="wide_input_dual_a8", operands=operands,
            scalars=(Scalar("rows"), Scalar("cta_limit")),
            key=(features, rotation, max_rows, "wide_dual_a8"), version=1,
            geometry=dict(features=features, rotation=rotation, epilogue="a8", max_rows=max_rows),
            scratch={"scratch": lambda rows: fitq_a8_scratch_bytes(rows, features)},
        )
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{features}]"),
        Operand("suh", torch.float16, f"[{features}]"),
        Operand("rotated", torch.bfloat16, f"[rows,{features}]", "out"),
        Operand("block_scales", torch.float16, f"[{features // BLOCK}]", "out"),
        Operand("routed_mixed", torch.bfloat16, f"[rows,{features}]", "out"),
    ), live_rows)
    launcher = _WideDualBf16Live(core) if live_rows else _WideDualBf16(core)
    return compile_program(
        launcher, name="wide_input_dual_bf16", operands=operands,
        scalars=(Scalar("rows"), Scalar("cta_limit")),
        key=(features, rotation, max_rows, bool(block_scales), bool(live_rows), "wide_dual_bf16"), version=1,
        geometry=dict(
            features=features, rotation=rotation, epilogue="bf16", max_rows=max_rows,
            block_scales=bool(block_scales), **({"live_rows": True} if live_rows else {}),
        ),
    )


# ---------------------------------------------------------------------------
# 2. Fused RMSNorm + Wide Input Rotation (+ optional norm_out + optional routed_mix)
# ---------------------------------------------------------------------------

class WideNormInput:
    """Fused exact RMSNorm + wide rotation H_R (BF16 or A8) + optional norm_out + optional routed_mixed_out."""

    def __init__(
        self, features: int, rotation: int, epilogue: str, max_rows: int, *,
        eps: float = 1e-5, block_scales: bool = False, emit_routed_mix: bool = False,
        write_norm_out: bool = True,
    ):
        check_rotation(features, rotation)
        if (features, rotation) not in ((2048, 2048), (4096, 4096), (1536, 512)):
            raise ValueError(f"WideNormInput supports (2048,2048), (4096,4096), (1536,512); got {(features, rotation)}")
        if epilogue not in ("bf16", "a8"):
            raise ValueError(f"WideNormInput supports epilogue in ('bf16', 'a8'), got {epilogue!r}")
        if emit_routed_mix and features != rotation:
            raise ValueError("emit_routed_mix requires features == rotation")
        self.k = int(features)
        self.rotation = int(rotation)
        self.max_rows = int(max_rows)
        self.eps = float(eps)
        self.k_hex = _f64_ptx_hex(float(self.k))
        self.eps_hex = _f64_ptx_hex(self.eps)
        self.epilogue = epilogue
        self.a8 = epilogue == "a8"
        self.block_scales = bool(block_scales) and (not self.a8)
        self.emit_routed_mix = bool(emit_routed_mix)
        self.write_norm_out = bool(write_norm_out)
        self.mix = self.rotation // BLOCK
        self.groups = self.k // self.rotation
        self.mix_stages = int(round(math.log2(self.mix)))
        self.inv_sqrt_m = 1.0 / math.sqrt(self.mix)
        self.inv_sqrt_r = 1.0 / math.sqrt(self.rotation)
        self.aq_off = 0
        self.asc_off = ((self.max_rows * self.k + 255) // 256) * 256

    def _storage_wide(self):
        smem_floats = self.mix * BLOCK

        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[Float32, smem_floats], 16],
            "norm": cute.struct.Align[cute.struct.MemRange[Float32, 16], 16],
        }
        return cute.struct(Storage)

    def _storage_1536(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "norm": cute.struct.Align[cute.struct.MemRange[Float32, 16], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def launch_impl(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            if cutlass.const_expr(self.k == 1536):
                self.kernel_1536(x_pre, norm_w, suh, out, block_scales, norm_out, rows, live_rows_ptr).launch(
                    grid=(min(rows, cta_limit), 1, 1), block=(96, 1, 1), stream=stream
                )
            else:
                self.kernel_wide(
                    x_pre, norm_w, suh, out, block_scales, norm_out, routed_mixed, rows, live_rows_ptr
                ).launch(
                    grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream
                )

    @cute.kernel
    def kernel_wide(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Fused RMSNorm + H_2048/H_4096 (+ optional norm_out + optional routed_mixed_out)."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        bid = Int32(cute.arch.block_idx()[0])
        gdim = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_wide())
        s_buf = shared_ptr_to_u32(storage.buf.data_ptr())
        s_norm = shared_ptr_to_u32(storage.norm.data_ptr())

        lane_b = lane & Int32(self.mix - 1)
        lane_half = lane >> Int32(4)
        blocks_per_warp = self.mix // 8
        sc_m = Float32(self.inv_sqrt_m)
        step2_scale = _INV_SQRT_128 if self.emit_routed_mix else self.inv_sqrt_r

        if cutlass.const_expr(self.block_scales):
            if bid == Int32(0) and lane == Int32(0) and live_rows > Int32(0):
                ones = cute.make_tensor(block_scales, cute.make_layout(self.k // BLOCK))
                for bi in cutlass.range_constexpr(blocks_per_warp):
                    ones[warp * Int32(blocks_per_warp) + Int32(bi)] = Float16(1.0)

        if cutlass.const_expr(self.mix == 32):
            q0 = warp * Int32(4)
            col_a = (lane_b * Int32(BLOCK) + warp * Int32(16)).to(Int64) * Int64(2)
        else:
            q0 = warp * Int32(4) + lane_half * Int32(2)
            col_a = (lane_b * Int32(BLOCK) + warp * Int32(16) + lane_half * Int32(8)).to(Int64) * Int64(2)
            wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32(norm_w.toint() + col_a)
            sa0, sa1, sa2, sa3 = ld_global_nc_v4_u32(suh.toint() + col_a)

        per = live_rows // gdim
        rem = live_rows - per * gdim
        count = per + (bid < rem).to(Int32)
        if count > Int32(0):
            row = bid * per + min(bid, rem)
            done = Int32(0)
            while done < count:
                r_off = row.to(Int64) * Int64(self.k * 2)

                # Step 0: Load x_pre once into registers, compute exact double-float sum of squares.
                xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_pre.toint() + r_off + col_a)
                sq_hi, sq_lo = _accum_sq_4words(xa0, xa1, xa2, xa3, Float32(0.0), Float32(0.0))
                if cutlass.const_expr(self.mix == 32):
                    xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(x_pre.toint() + r_off + col_a + Int64(16))
                    sq_hi, sq_lo = _accum_sq_4words(xb0, xb1, xb2, xb3, sq_hi, sq_lo)

                sq_hi, sq_lo = _warp_sum_df(sq_hi, sq_lo)
                if lane == Int32(0):
                    _st_shared_v2_f32(s_norm + warp * Int32(8), sq_hi, sq_lo)
                cute.arch.sync_threads()

                inv_hi = Float32(0.0)
                inv_lo = Float32(0.0)
                if lane == Int32(0):
                    t_hi, t_lo = _ld_shared_v2_f32(s_norm)
                    for wi in cutlass.range_constexpr(1, 8):
                        wh, wl = _ld_shared_v2_f32(s_norm + Int32(wi * 8))
                        t_hi, t_lo = _df_add_df(t_hi, t_lo, wh, wl)
                    inv_hi, inv_lo = _rsqrt_f64_split(t_hi, t_lo, self.k_hex, self.eps_hex)
                inv_hi = cute.arch.shuffle_sync(inv_hi, Int32(0))
                inv_lo = cute.arch.shuffle_sync(inv_lo, Int32(0))

                # Step 1: Exact BF16 norm (+ optional norm_out) -> multiply by suh -> H_m (+ optional routed_mix) -> SMEM.
                s_row_b = s_buf + lane_b * Int32(512)
                if cutlass.const_expr(self.mix == 32):
                    gwa0, gwa1, gwa2, gwa3 = ld_global_nc_v4_u32(norm_w.toint() + col_a)
                    gsa0, gsa1, gsa2, gsa3 = ld_global_nc_v4_u32(suh.toint() + col_a)
                    na0, na1, na2, na3, v0, v1, v2, v3, v4, v5, v6, v7 = _norm_mul_8(
                        xa0, xa1, xa2, xa3, gwa0, gwa1, gwa2, gwa3, gsa0, gsa1, gsa2, gsa3, inv_hi, inv_lo
                    )
                else:
                    na0, na1, na2, na3, v0, v1, v2, v3, v4, v5, v6, v7 = _norm_mul_8(
                        xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3, sa0, sa1, sa2, sa3, inv_hi, inv_lo
                    )
                if cutlass.const_expr(self.write_norm_out):
                    st_global_v4_u32(norm_out.toint() + r_off + col_a, na0, na1, na2, na3)
                v0, v1, v2, v3, v4, v5, v6, v7 = _shfl_butterfly_8(
                    v0, v1, v2, v3, v4, v5, v6, v7, lane_b, self.mix_stages
                )
                if cutlass.const_expr(self.emit_routed_mix):
                    v0, v1, v2, v3 = _mul(v0, sc_m), _mul(v1, sc_m), _mul(v2, sc_m), _mul(v3, sc_m)
                    v4, v5, v6, v7 = _mul(v4, sc_m), _mul(v5, sc_m), _mul(v6, sc_m), _mul(v7, sc_m)
                    o0, o1, o2, o3 = _pack_bf16_8(v0, v1, v2, v3, v4, v5, v6, v7)
                    st_global_v4_u32(routed_mixed.toint() + r_off + col_a, o0, o1, o2, o3)
                _st_shared_v4_f32(s_row_b + (q0 ^ lane_b) * Int32(16), v0, v1, v2, v3)
                _st_shared_v4_f32(s_row_b + ((q0 + Int32(1)) ^ lane_b) * Int32(16), v4, v5, v6, v7)

                if cutlass.const_expr(self.mix == 32):
                    col_b = col_a + Int64(16)
                    gwb0, gwb1, gwb2, gwb3 = ld_global_nc_v4_u32(norm_w.toint() + col_b)
                    gsb0, gsb1, gsb2, gsb3 = ld_global_nc_v4_u32(suh.toint() + col_b)
                    nb0, nb1, nb2, nb3, v0, v1, v2, v3, v4, v5, v6, v7 = _norm_mul_8(
                        xb0, xb1, xb2, xb3, gwb0, gwb1, gwb2, gwb3, gsb0, gsb1, gsb2, gsb3, inv_hi, inv_lo
                    )
                    if cutlass.const_expr(self.write_norm_out):
                        st_global_v4_u32(norm_out.toint() + r_off + col_b, nb0, nb1, nb2, nb3)
                    v0, v1, v2, v3, v4, v5, v6, v7 = _shfl_butterfly_8(v0, v1, v2, v3, v4, v5, v6, v7, lane_b, 5)
                    if cutlass.const_expr(self.emit_routed_mix):
                        v0, v1, v2, v3 = _mul(v0, sc_m), _mul(v1, sc_m), _mul(v2, sc_m), _mul(v3, sc_m)
                        v4, v5, v6, v7 = _mul(v4, sc_m), _mul(v5, sc_m), _mul(v6, sc_m), _mul(v7, sc_m)
                        o0, o1, o2, o3 = _pack_bf16_8(v0, v1, v2, v3, v4, v5, v6, v7)
                        st_global_v4_u32(routed_mixed.toint() + r_off + col_b, o0, o1, o2, o3)
                    _st_shared_v4_f32(s_row_b + ((q0 + Int32(2)) ^ lane_b) * Int32(16), v0, v1, v2, v3)
                    _st_shared_v4_f32(s_row_b + ((q0 + Int32(3)) ^ lane_b) * Int32(16), v4, v5, v6, v7)

                cute.arch.sync_threads()

                # Step 2: Bank-conflict-free SMEM read -> H_128 -> epilogue.
                out_base = out.toint()
                for bi in cutlass.range_constexpr(blocks_per_warp):
                    b = warp * Int32(blocks_per_warp) + Int32(bi)
                    h0, h1, h2, h3 = _ld_shared_v4_f32(s_buf + b * Int32(512) + (lane ^ b) * Int32(16))
                    h0, h1, h2, h3 = _had128_quad_scaled(h0, h1, h2, h3, lane, step2_scale)
                    if cutlass.const_expr(self.a8):
                        _store_a8_quad(out_base, self.k, self.aq_off, self.asc_off, rows, row, b, lane, h0, h1, h2, h3)
                    else:
                        _store_bf16_quad(out_base, block_scales, self.k, False, row, b, lane, h0, h1, h2, h3)

                done += Int32(1)
                row += Int32(1)
                if done < count:
                    cute.arch.sync_threads()

    @cute.kernel
    def kernel_1536(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Fused RMSNorm(1536) + 3x H_512 (3 warps = 96 threads/CTA, 64B SMEM, zero transpose)."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)  # 0, 1, 2 = one 512-group per warp
        bid = Int32(cute.arch.block_idx()[0])
        gdim = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_1536())
        s_norm = shared_ptr_to_u32(storage.norm.data_ptr())

        x_base = x_pre.toint()
        w_base = norm_w.toint()
        suh_base = suh.toint()
        out_base = out.toint()
        nout_base = norm_out.toint()
        row_stride = Int64(self.k * 2)

        first_kb = warp * Int32(4)
        base_col = (first_kb * Int32(BLOCK) + lane * Int32(4)).to(Int64) * Int64(2)

        # Hoist norm_weight and suh for all 4 blocks of this warp's 512-group.
        w0a, w0b = ld_global_nc_v2_u32(w_base + base_col)
        w1a, w1b = ld_global_nc_v2_u32(w_base + base_col + Int64(256))
        w2a, w2b = ld_global_nc_v2_u32(w_base + base_col + Int64(512))
        w3a, w3b = ld_global_nc_v2_u32(w_base + base_col + Int64(768))
        s0a, s0b = ld_global_nc_v2_u32(suh_base + base_col)
        s1a, s1b = ld_global_nc_v2_u32(suh_base + base_col + Int64(256))
        s2a, s2b = ld_global_nc_v2_u32(suh_base + base_col + Int64(512))
        s3a, s3b = ld_global_nc_v2_u32(suh_base + base_col + Int64(768))

        per = live_rows // gdim
        rem = live_rows - per * gdim
        count = per + (bid < rem).to(Int32)
        if count > Int32(0):
            row = bid * per + min(bid, rem)
            done = Int32(0)
            while done < count:
                r_off = row.to(Int64) * row_stride
                x0a, x0b = ld_global_nc_v2_u32(x_base + r_off + base_col)
                x1a, x1b = ld_global_nc_v2_u32(x_base + r_off + base_col + Int64(256))
                x2a, x2b = ld_global_nc_v2_u32(x_base + r_off + base_col + Int64(512))
                x3a, x3b = ld_global_nc_v2_u32(x_base + r_off + base_col + Int64(768))

                sq_hi, sq_lo = _accum_sq_4words(x0a, x0b, x1a, x1b, Float32(0.0), Float32(0.0))
                sq_hi, sq_lo = _accum_sq_4words(x2a, x2b, x3a, x3b, sq_hi, sq_lo)
                sq_hi, sq_lo = _warp_sum_df(sq_hi, sq_lo)
                if lane == Int32(0):
                    _st_shared_v2_f32(s_norm + warp * Int32(8), sq_hi, sq_lo)
                cute.arch.sync_threads()

                inv_hi = Float32(0.0)
                inv_lo = Float32(0.0)
                if lane == Int32(0):
                    t_hi, t_lo = _ld_shared_v2_f32(s_norm)
                    w1h, w1l = _ld_shared_v2_f32(s_norm + Int32(8))
                    t_hi, t_lo = _df_add_df(t_hi, t_lo, w1h, w1l)
                    w2h, w2l = _ld_shared_v2_f32(s_norm + Int32(16))
                    t_hi, t_lo = _df_add_df(t_hi, t_lo, w2h, w2l)
                    inv_hi, inv_lo = _rsqrt_f64_split(t_hi, t_lo, self.k_hex, self.eps_hex)
                inv_hi = cute.arch.shuffle_sync(inv_hi, Int32(0))
                inv_lo = cute.arch.shuffle_sync(inv_lo, Int32(0))

                p0a, p0b, p1a, p1b, q00, q01, q02, q03, q10, q11, q12, q13 = _norm_mul_8(
                    x0a, x0b, x1a, x1b, w0a, w0b, w1a, w1b, s0a, s0b, s1a, s1b, inv_hi, inv_lo
                )
                p2a, p2b, p3a, p3b, q20, q21, q22, q23, q30, q31, q32, q33 = _norm_mul_8(
                    x2a, x2b, x3a, x3b, w2a, w2b, w3a, w3b, s2a, s2b, s3a, s3b, inv_hi, inv_lo
                )
                if cutlass.const_expr(self.write_norm_out):
                    st_global_v2_u32(nout_base + r_off + base_col, p0a, p0b)
                    st_global_v2_u32(nout_base + r_off + base_col + Int64(256), p1a, p1b)
                    st_global_v2_u32(nout_base + r_off + base_col + Int64(512), p2a, p2b)
                    st_global_v2_u32(nout_base + r_off + base_col + Int64(768), p3a, p3b)

                # Explicit 4-point Sylvester H_4 butterfly across the 4 blocks for each of the 4 columns.
                c0 = _butterfly_list([q00, q10, q20, q30])
                c1 = _butterfly_list([q01, q11, q21, q31])
                c2 = _butterfly_list([q02, q12, q22, q32])
                c3 = _butterfly_list([q03, q13, q23, q33])
                for b in cutlass.range_constexpr(4):
                    h0, h1, h2, h3 = c0[b], c1[b], c2[b], c3[b]
                    h0, h1, h2, h3 = _had128_quad_scaled(h0, h1, h2, h3, lane, self.inv_sqrt_r)
                    kb = first_kb + Int32(b)
                    if cutlass.const_expr(self.a8):
                        _store_a8_quad(out_base, self.k, self.aq_off, self.asc_off, rows, row, kb, lane, h0, h1, h2, h3)
                    else:
                        _store_bf16_quad(out_base, block_scales, self.k, self.block_scales, row, kb, lane, h0, h1, h2, h3)

                done += Int32(1)
                row += Int32(1)
                if done < count:
                    cute.arch.sync_threads()


class _WideNormBf16:
    def __init__(self, core: WideNormInput):
        self.core = core

    @cute.jit
    def __call__(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.core.launch_impl(x_pre, norm_w, suh, out, block_scales, norm_out, out, rows, cta_limit, stream)


class _WideNormBf16Live:
    def __init__(self, core: WideNormInput):
        self.core = core

    @cute.jit
    def __call__(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer,
        live_rows_ptr: cute.Pointer, rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.core.launch_impl(
            x_pre, norm_w, suh, out, block_scales, norm_out, out, rows, cta_limit, stream, live_rows_ptr
        )


class _WideNormBf16Dual:
    def __init__(self, core: WideNormInput):
        self.core = core

    @cute.jit
    def __call__(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.core.launch_impl(
            x_pre, norm_w, suh, out, block_scales, norm_out, routed_mixed, rows, cta_limit, stream
        )


class _WideNormBf16DualLive:
    def __init__(self, core: WideNormInput):
        self.core = core

    @cute.jit
    def __call__(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer, routed_mixed: cute.Pointer,
        live_rows_ptr: cute.Pointer, rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.core.launch_impl(
            x_pre, norm_w, suh, out, block_scales, norm_out, routed_mixed, rows, cta_limit, stream, live_rows_ptr
        )


class _WideNormA8:
    def __init__(self, core: WideNormInput):
        self.core = core

    @cute.jit
    def __call__(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        scratch: cute.Pointer, norm_out: cute.Pointer,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.core.launch_impl(x_pre, norm_w, suh, scratch, scratch, norm_out, scratch, rows, cta_limit, stream)


class _WideNormA8Dual:
    def __init__(self, core: WideNormInput):
        self.core = core

    @cute.jit
    def __call__(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        scratch: cute.Pointer, norm_out: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.core.launch_impl(
            x_pre, norm_w, suh, scratch, scratch, norm_out, routed_mixed, rows, cta_limit, stream
        )


def compile_wide_norm_input_aot(
    *, features: int, rotation: int, epilogue: str = "bf16", eps: float = 1e-5, max_rows: int = 4096,
    block_scales: bool = False, emit_routed_mix: bool = False, write_norm_out: bool = True,
    live_rows: bool = False,
):
    """Compile fused RMSNorm + wide rotation (BF16 or A8, optional norm_out & routed_mixed_out)."""
    core = WideNormInput(
        features, rotation, epilogue, max_rows, eps=eps, block_scales=block_scales,
        emit_routed_mix=emit_routed_mix, write_norm_out=write_norm_out,
    )
    geom = dict(
        features=features, rotation=rotation, epilogue=epilogue, eps=float(eps), max_rows=max_rows,
        block_scales=bool(block_scales) and (epilogue != "a8"),
        emit_routed_mix=bool(emit_routed_mix), write_norm_out=bool(write_norm_out),
        **({"live_rows": True} if live_rows else {}),
    )
    if epilogue == "a8":
        if live_rows:
            raise ValueError("WideNormInput a8 does not use live_rows")
        scratch_bytes = fitq_a8_scratch_bytes(max_rows, features)
        base_ops = (
            Operand("x_pre", torch.bfloat16, f"[rows,{features}]"),
            Operand("norm_weight", torch.bfloat16, f"[{features}]"),
            Operand("suh", torch.float16, f"[{features}]"),
            Operand("scratch", torch.uint8, f"[{scratch_bytes}]", "out"),
            Operand("norm_out", torch.bfloat16, f"[rows,{features}]", "out"),
        )
        if emit_routed_mix:
            operands = base_ops + (Operand("routed_mixed", torch.bfloat16, f"[rows,{features}]", "out"),)
            launcher = _WideNormA8Dual(core)
            name = "wide_norm_input_dual_a8"
        else:
            operands = base_ops
            launcher = _WideNormA8(core)
            name = "wide_norm_input_a8"
        return compile_program(
            launcher, name=name, operands=operands,
            scalars=(Scalar("rows"), Scalar("cta_limit")),
            key=(features, rotation, float(eps), max_rows, bool(emit_routed_mix), bool(write_norm_out), name),
            version=1, geometry=geom,
            scratch={"scratch": lambda rows: fitq_a8_scratch_bytes(rows, features)},
        )

    base_ops = (
        Operand("x_pre", torch.bfloat16, f"[rows,{features}]"),
        Operand("norm_weight", torch.bfloat16, f"[{features}]"),
        Operand("suh", torch.float16, f"[{features}]"),
        Operand("rotated", torch.bfloat16, f"[rows,{features}]", "out"),
        Operand("block_scales", torch.float16, f"[{features // BLOCK}]", "out"),
        Operand("norm_out", torch.bfloat16, f"[rows,{features}]", "out"),
    )
    if emit_routed_mix:
        operands = with_live_rows(
            base_ops + (Operand("routed_mixed", torch.bfloat16, f"[rows,{features}]", "out"),), live_rows
        )
        launcher = _WideNormBf16DualLive(core) if live_rows else _WideNormBf16Dual(core)
        name = "wide_norm_input_dual_bf16"
    else:
        operands = with_live_rows(base_ops, live_rows)
        launcher = _WideNormBf16Live(core) if live_rows else _WideNormBf16(core)
        name = "wide_norm_input_bf16"
    return compile_program(
        launcher, name=name, operands=operands,
        scalars=(Scalar("rows"), Scalar("cta_limit")),
        key=(
            features, rotation, float(eps), max_rows, bool(block_scales),
            bool(emit_routed_mix), bool(write_norm_out), bool(live_rows), name,
        ),
        version=1, geometry=geom,
    )
