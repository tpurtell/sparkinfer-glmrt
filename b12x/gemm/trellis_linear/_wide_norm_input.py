"""Fused wide input rotation companions: dual output (+routed_mix) and fused RMSNorm + wide rotation.

All programs live in this standalone module so existing 128-wide and norm programs
remain 100% SHA-256 byte-identical on SM120 and SM121 (Gate 3).

Round 2 architecture (100% aligned sector coalescing, zero bank conflicts, zero spills):
- ``WideDualInput``: single-pass ``H_R = H_m (x) H_128`` for ``R=K in (2048, 4096)``
  writing BOTH the full rotated output (BF16 or A8) AND the intermediate ``H_m`` BF16
  ``routed_mixed_out`` from Step 1 FP32 registers (zero extra reads, zero extra rounding):
  - ``R=2048`` eager BF16 decode (``m <= 4``, non-live): zero-SMEM zero-barrier
    1-warp/block FFMA pairwise tree (``dual_block1w_kernel``).
  - Decode (``m <= 64`` / live / ``R=4096``): 8-warp 100% 32B sector-coalesced
    ``v4_u32`` CTA with 0-bank-conflict XOR-swizzled FP32 SMEM transpose (``dual_cta8_sec_kernel``).
  - Prefill (``m > 64``, non-live): 8-warp 4-stripe ``v2_u32`` 0-conflict CTA with
    ``st.global.cs`` streaming stores on ``routed_mixed_out`` (``dual_stripe4_kernel``).
- ``WideNormInput``: single-pass fused ``RMSNorm + wide rotation`` (+ optional
  ``norm_out`` + optional ``routed_mixed_out``) for ``(K, R) in ((2048, 2048), (4096, 4096), (1536, 512))``
  across ``bf16`` and ``a8`` epilogues, with full ``live_rows_ptr`` support:
  - Uses double-word TwoSum + 2nd-order Halley/Newton refinement whenever co-producing
    ``routed_mixed_out`` (matching ``oracle_rms_norm_f64`` bit-for-bit even on 400x outliers
    and heavy tails), and fast F32 FMA + 1-step Newton refinement otherwise.
  - ``K=R in (2048, 4096)``: 8-warp 32B sector-coalesced ``v4_u32`` CTA for decode/live
    (``norm_cta8_sec_kernel``) and 8-warp 4-stripe 0-conflict CTA with ``st.global.cs`` on
    ``norm_out``/``routed_mixed_out`` for prefill (``norm_stripe4_kernel``).
  - ``(1536, 512)``: 3-warp (1 row/CTA) fast F32-Newton kernel for decode/live
    (``kernel_1536_1row``) and 6-warp (2 rows/CTA) streaming kernel with ``st.global.cs``
    on ``norm_out`` for prefill (``kernel_1536_2row``).

Every output value depends strictly on its own row alone (bitwise row-count and ``cta_limit``
invariant across ``rows in 1..64``) and uses 64-bit row-stride addressing throughout.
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

from b12x._lib.intrinsics import (
    f16x2_to_f32x2,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    pack_f32x2_to_bfloat2,
    rsqrt_approx_ftz_f32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_f32,
)
from b12x._lib.live_rows import load_live_rows
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd._live_rows import with_live_rows
from b12x.integration.cuteafd.pointwise import _add, _fma, _mul, _sub
from b12x.moe._shared.kernels.w4a16.ws_a8 import f32x4_to_s8x4, prmt_b32

from ._fitq_a8 import _bf16x2_to_f32x2, _fmax_abs_f32, _fmax_f32, fitq_a8_scratch_bytes
from ._wide_input import (
    BLOCK,
    _block_pairwise_tree,
    _butterfly_list,
    _had128_quad_scaled,
    _ld_shared_v4_f32,
    _pack_bf16_8,
    _shfl_bfly_4_shifted,
    _shfl_bfly_8_shifted,
    _st_global_cs_v2_u32,
    _st_shared_v4_f32,
    _unpack_and_mul_8,
    check_rotation,
)

_INV_SQRT_128 = 1.0 / math.sqrt(128.0)


# ---------------------------------------------------------------------------
# Fast Double-Word & F32 Reduction Helpers
# ---------------------------------------------------------------------------

def _f32_pair(value: float) -> tuple[float, float]:
    hi = struct.unpack(">f", struct.pack(">f", float(value)))[0]
    lo = struct.unpack(">f", struct.pack(">f", float(value) - float(hi)))[0]
    return hi, lo


def _two_sum(a, b):
    t = _add(a, b)
    bp = _sub(t, a)
    return t, _add(_sub(a, _sub(t, bp)), _sub(b, bp))


def _dw_add(x, y):
    hi, err = _two_sum(x[0], y[0])
    return hi, _add(_add(x[1], y[1]), err)


def _dw_add_lanes(val, offset: int):
    return _dw_add(
        val,
        (
            cute.arch.shuffle_sync_bfly(val[0], offset=offset),
            cute.arch.shuffle_sync_bfly(val[1], offset=offset),
        ),
    )


def _dw_rsqrt_mean(total, count: int, eps: float):
    """48-bit double-word ``1 / sqrt((total[0] + total[1]) / count + eps)`` (zero FP64 ops)."""
    scale_hi, scale_lo = _f32_pair(1.0 / count)
    mean_hi = _mul(total[0], Float32(scale_hi))
    mean_lo = _mul(total[1], Float32(scale_hi))
    if scale_lo != 0.0:
        mean_lo = _add(
            _add(_fma(total[0], Float32(scale_hi), -mean_hi), _mul(total[0], Float32(scale_lo))),
            mean_lo,
        )
    eps_hi, eps_lo = _f32_pair(eps)
    mean_hi, err = _two_sum(mean_hi, Float32(eps_hi))
    mean_lo = _add(_add(mean_lo, Float32(eps_lo)), err)
    g = rsqrt_approx_ftz_f32(mean_hi)
    sq_hi = _mul(g, g)
    sq_lo = _fma(g, g, -sq_hi)
    p_hi = _mul(mean_hi, sq_hi)
    p_lo = _fma(mean_hi, sq_hi, -p_hi)
    res = _sub(
        _sub(_sub(_sub(Float32(1.0), p_hi), p_lo), _mul(mean_hi, sq_lo)),
        _mul(mean_lo, sq_hi),
    )
    return g, _mul(_mul(g, res), _fma(res, Float32(0.375), Float32(0.5)))


def _dw_scale(value, hi, lo):
    p = _mul(value, hi)
    return _add(p, _fma(value, lo, _fma(value, hi, -p)))


@cute.jit
def _cta_reduce_dw(sq0: Float32, sq1: Float32, s_norm: Int32, warp: Int32, lane: Int32):
    """8-warp CTA double-word sum reduction via 5-step warp + 3-step cross-warp butterfly."""
    sq = (sq0, sq1)
    for si in cutlass.range_constexpr(5):
        sq = _dw_add_lanes(sq, 1 << si)
    if lane == Int32(0):
        st_shared_f32(s_norm + warp * Int32(8), sq[0])
        st_shared_f32(s_norm + warp * Int32(8) + Int32(4), sq[1])
    cute.arch.sync_threads()
    tot = (
        ld_shared_f32(s_norm + (lane & Int32(7)) * Int32(8)),
        ld_shared_f32(s_norm + (lane & Int32(7)) * Int32(8) + Int32(4)),
    )
    for si in cutlass.range_constexpr(3):
        tot = _dw_add_lanes(tot, 1 << si)
    return tot[0], tot[1]


@cute.jit
def _cta_reduce_f32(sq_f: Float32, s_norm: Int32, warp: Int32, lane: Int32) -> Float32:
    """8-warp CTA F32 sum reduction via 5-step warp + 3-step cross-warp butterfly."""
    for si in cutlass.range_constexpr(5):
        sq_f = sq_f + cute.arch.shuffle_sync_bfly(sq_f, offset=1 << si)
    if lane == Int32(0):
        st_shared_f32(s_norm + warp * Int32(4), sq_f)
    cute.arch.sync_threads()
    tf = ld_shared_f32(s_norm + (lane & Int32(7)) * Int32(4))
    for si in cutlass.range_constexpr(3):
        tf = tf + cute.arch.shuffle_sync_bfly(tf, offset=1 << si)
    return tf


def _norm_pack_8(x0, x1, x2, x3, w0, w1, w2, w3, inv_hi, inv_lo, exact: bool):
    """Normalize 8 BF16 elements with BF16 weights and pack back to 4 BF16x2 words."""
    xf = (*_bf16x2_to_f32x2(x0), *_bf16x2_to_f32x2(x1), *_bf16x2_to_f32x2(x2), *_bf16x2_to_f32x2(x3))
    wf = (*_bf16x2_to_f32x2(w0), *_bf16x2_to_f32x2(w1), *_bf16x2_to_f32x2(w2), *_bf16x2_to_f32x2(w3))
    if exact:
        ef = [_dw_scale(_mul(xf[i], wf[i]), inv_hi, inv_lo) for i in range(8)]
    else:
        ef = [_mul(_mul(xf[i], wf[i]), inv_hi) for i in range(8)]
    return (
        pack_f32x2_to_bfloat2(ef[0], ef[1]),
        pack_f32x2_to_bfloat2(ef[2], ef[3]),
        pack_f32x2_to_bfloat2(ef[4], ef[5]),
        pack_f32x2_to_bfloat2(ef[6], ef[7]),
    )


def _stripe4_dual_step1(xb, sb, rb, s_buf, row_b, col_b, kb0, q_col, lane, chunk: int, sc_m: Float32):
    """4-stripe Step 1 for prefill dual output (0-conflict SMEM write + streaming routed_mixed write)."""
    from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

    c0, c1, c2, c3 = [], [], [], []
    for i in range(chunk):
        off = col_b + Int64(i * BLOCK * 2)
        x01, x23 = ld_global_nc_v2_u32(xb + row_b + off)
        s01, s23 = ld_global_nc_v2_u32(sb + off)
        xf = (*_bf16x2_to_f32x2(x01), *_bf16x2_to_f32x2(x23))
        sf = (*f16x2_to_f32x2(s01), *f16x2_to_f32x2(s23))
        c0.append(_mul(xf[0], sf[0]))
        c1.append(_mul(xf[1], sf[1]))
        c2.append(_mul(xf[2], sf[2]))
        c3.append(_mul(xf[3], sf[3]))
    m0 = _butterfly_list(c0)
    m1 = _butterfly_list(c1)
    m2 = _butterfly_list(c2)
    m3 = _butterfly_list(c3)
    for i in range(chunk):
        v0, v1, v2, v3 = _shfl_bfly_4_shifted(m0[i], m1[i], m2[i], m3[i], lane, 2, 3)
        v0, v1, v2, v3 = _mul(v0, sc_m), _mul(v1, sc_m), _mul(v2, sc_m), _mul(v3, sc_m)
        off = col_b + Int64(i * BLOCK * 2)
        _st_global_cs_v2_u32(
            rb + row_b + off,
            _pack_f32x2_to_bf16x2_rn(v0, v1),
            _pack_f32x2_to_bf16x2_rn(v2, v3),
        )
        bk = kb0 + Int32(i)
        sw = (bk & Int32(4)) if chunk == 4 else ((bk & Int32(2)) << Int32(1))
        _st_shared_v4_f32(s_buf + bk * Int32(512) + (q_col ^ sw) * Int32(16), v0, v1, v2, v3)


def _stripe4_norm_step1(
    xb, wb, sb, nb, rb, s_buf, s_norm, row_b, col_b, kb0, q_col, warp, lane,
    k: int, eps: float, chunk: int, exact_norm: bool, write_norm_out: bool,
    emit_routed_mix: bool, sc_m: Float32,
):
    """4-stripe Step 0+1 for prefill fused RMSNorm + H_R (0-conflict SMEM + streaming norm/mix writes)."""
    from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

    raw_x = [ld_global_nc_v2_u32(xb + row_b + col_b + Int64(i * BLOCK * 2)) for i in range(chunk)]
    if exact_norm:
        sq = (Float32(0.0), Float32(0.0))
        for i in range(chunk):
            f0, f1 = _bf16x2_to_f32x2(raw_x[i][0])
            f2, f3 = _bf16x2_to_f32x2(raw_x[i][1])
            q_sq = _dw_add(_two_sum(_mul(f0, f0), _mul(f1, f1)), _two_sum(_mul(f2, f2), _mul(f3, f3)))
            sq = q_sq if i == 0 else _dw_add(sq, q_sq)
        tot0, tot1 = _cta_reduce_dw(sq[0], sq[1], s_norm, warp, lane)
        inv_hi, inv_lo = _dw_rsqrt_mean((tot0, tot1), k, eps)
    else:
        sq_f = Float32(0.0)
        for i in range(chunk):
            f0, f1 = _bf16x2_to_f32x2(raw_x[i][0])
            f2, f3 = _bf16x2_to_f32x2(raw_x[i][1])
            sq_f = _fma(f0, f0, _fma(f1, f1, _fma(f2, f2, _fma(f3, f3, sq_f))))
        tf = _cta_reduce_f32(sq_f, s_norm, warp, lane)
        mean_v = _fma(tf, Float32(1.0 / k), Float32(eps))
        inv_hi = rsqrt_approx_ftz_f32(mean_v)
        inv_hi = _mul(inv_hi, _fma(_mul(_mul(Float32(-0.5), mean_v), inv_hi), inv_hi, Float32(1.5)))
        inv_lo = Float32(0.0)

    c0, c1, c2, c3 = [], [], [], []
    for i in range(chunk):
        off = col_b + Int64(i * BLOCK * 2)
        w01, w23 = ld_global_nc_v2_u32(wb + off)
        s01, s23 = ld_global_nc_v2_u32(sb + off)
        xf = (*_bf16x2_to_f32x2(raw_x[i][0]), *_bf16x2_to_f32x2(raw_x[i][1]))
        wf = (*_bf16x2_to_f32x2(w01), *_bf16x2_to_f32x2(w23))
        if exact_norm:
            ef = [_dw_scale(_mul(xf[j], wf[j]), inv_hi, inv_lo) for j in range(4)]
        else:
            ef = [_mul(_mul(xf[j], wf[j]), inv_hi) for j in range(4)]
        n01 = pack_f32x2_to_bfloat2(ef[0], ef[1])
        n23 = pack_f32x2_to_bfloat2(ef[2], ef[3])
        if write_norm_out:
            _st_global_cs_v2_u32(nb + row_b + off, n01, n23)
        nf = (*_bf16x2_to_f32x2(n01), *_bf16x2_to_f32x2(n23))
        sf = (*f16x2_to_f32x2(s01), *f16x2_to_f32x2(s23))
        c0.append(_mul(nf[0], sf[0]))
        c1.append(_mul(nf[1], sf[1]))
        c2.append(_mul(nf[2], sf[2]))
        c3.append(_mul(nf[3], sf[3]))

    m0 = _butterfly_list(c0)
    m1 = _butterfly_list(c1)
    m2 = _butterfly_list(c2)
    m3 = _butterfly_list(c3)
    for i in range(chunk):
        v0, v1, v2, v3 = _shfl_bfly_4_shifted(m0[i], m1[i], m2[i], m3[i], lane, 2, 3)
        if emit_routed_mix:
            v0, v1, v2, v3 = _mul(v0, sc_m), _mul(v1, sc_m), _mul(v2, sc_m), _mul(v3, sc_m)
            off = col_b + Int64(i * BLOCK * 2)
            _st_global_cs_v2_u32(
                rb + row_b + off,
                _pack_f32x2_to_bf16x2_rn(v0, v1),
                _pack_f32x2_to_bf16x2_rn(v2, v3),
            )
        bk = kb0 + Int32(i)
        sw = (bk & Int32(4)) if chunk == 4 else ((bk & Int32(2)) << Int32(1))
        _st_shared_v4_f32(s_buf + bk * Int32(512) + (q_col ^ sw) * Int32(16), v0, v1, v2, v3)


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
            use_b1 = (self.rotation == 2048 and not self.a8 and live_rows_ptr is None)
            if cutlass.const_expr(use_b1):
                if rows <= Int32(4):
                    n_blocks = self.k // BLOCK
                    self.dual_block1w_kernel(x, suh, out, block_scales, routed_mixed, rows).launch(
                        grid=(min(rows * Int32(n_blocks), cta_limit), 1, 1),
                        block=(32, 1, 1), stream=stream,
                    )
                elif rows > Int32(64):
                    self.dual_stripe4_kernel(x, suh, out, block_scales, routed_mixed, rows).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                    )
                else:
                    self.dual_cta8_sec_kernel(
                        x, suh, out, block_scales, routed_mixed, rows, None
                    ).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                    )
            elif cutlass.const_expr(live_rows_ptr is None):
                if rows > Int32(64):
                    self.dual_stripe4_kernel(x, suh, out, block_scales, routed_mixed, rows).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                    )
                else:
                    self.dual_cta8_sec_kernel(
                        x, suh, out, block_scales, routed_mixed, rows, None
                    ).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                    )
            else:
                self.dual_cta8_sec_kernel(
                    x, suh, out, block_scales, routed_mixed, rows, live_rows_ptr
                ).launch(
                    grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                )

    @cute.kernel
    def dual_block1w_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        block_scales: cute.Pointer, routed_mixed: cute.Pointer, rows: Int32,
    ):
        """Zero-SMEM, zero-barrier 1-warp/block FFMA pairwise dual kernel for R=2048 m<=4."""
        from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

        lane = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        xb, sb, ob, rb = x.toint(), suh.toint(), out.toint(), routed_mixed.toint()
        blocks = self.k // BLOCK
        if cutlass.const_expr(self.block_scales):
            if task == Int32(0) and lane < Int32(self.k // 256) and rows > Int32(0):
                st_global_u32(block_scales.toint() + lane.to(Int64) * Int64(4), Uint32(0x3C003C00))
        sc_m = Float32(self.inv_sqrt_m)
        col0 = (lane * Int32(4)).to(Int64) * Int64(2)
        total = rows * Int32(blocks)
        while task < total:
            row = task // Int32(blocks)
            kb = task - row * Int32(blocks)
            row_b = row.to(Int64) * Int64(self.k * 2)
            v0, v1, v2, v3 = _block_pairwise_tree(xb, sb, row_b, col0, self.mix, kb, self.mix_stages)
            v0, v1, v2, v3 = _mul(v0, sc_m), _mul(v1, sc_m), _mul(v2, sc_m), _mul(v3, sc_m)
            rmix_col = (kb * Int32(BLOCK) + lane * Int32(4)).to(Int64) * Int64(2)
            st_global_v2_u32(
                rb + row_b + rmix_col,
                _pack_f32x2_to_bf16x2_rn(v0, v1),
                _pack_f32x2_to_bf16x2_rn(v2, v3),
            )
            h0, h1, h2, h3 = _had128_quad_scaled(v0, v1, v2, v3, lane, _INV_SQRT_128)
            _store_bf16_quad(ob, block_scales, self.k, False, row, kb, lane, h0, h1, h2, h3)
            task += step

    @cute.kernel
    def dual_cta8_sec_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        block_scales: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """100% 32B sector-coalesced 8-warp CTA dual kernel (0-bank-conflict XOR swizzle)."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        bid = Int32(cute.arch.block_idx()[0])
        gdim = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        if cutlass.const_expr(self.block_scales):
            if bid == Int32(0) and warp == Int32(0) and lane < Int32(self.k // 256) and live_rows > Int32(0):
                st_global_u32(block_scales.toint() + lane.to(Int64) * Int64(4), Uint32(0x3C003C00))

        storage = cutlass_utils.SmemAllocator().allocate(self._storage())
        s_buf = shared_ptr_to_u32(storage.buf.data_ptr())

        lane_s = lane & Int32(1)
        lane_b = lane >> Int32(1)
        blocks_per_warp = self.mix // 8
        sc_m = Float32(self.inv_sqrt_m)
        q0 = warp * Int32(4) + lane_s * Int32(2)
        col_in_b = warp * Int32(16) + lane_s * Int32(8)

        if cutlass.const_expr(self.mix == 16):
            b0 = lane_b
            sw0 = (b0 & Int32(1)) | ((b0 & Int32(2)) << Int32(1))
            s_row0 = s_buf + b0 * Int32(512)
            st0_a = s_row0 + (q0 ^ sw0) * Int32(16)
            st0_b = s_row0 + ((q0 + Int32(1)) ^ sw0) * Int32(16)
            col0_b = (b0 * Int32(BLOCK) + col_in_b).to(Int64) * Int64(2)
            sa0, sa1, sa2, sa3 = ld_global_nc_v4_u32(suh.toint() + col0_b)
        else:
            b0 = lane_b * Int32(2)
            b1 = b0 + Int32(1)
            sw0 = ((b0 >> Int32(1)) & Int32(1)) | (b0 & Int32(4))
            s_row0 = s_buf + b0 * Int32(512)
            s_row1 = s_buf + b1 * Int32(512)
            st0_a = s_row0 + (q0 ^ sw0) * Int32(16)
            st0_b = s_row0 + ((q0 + Int32(1)) ^ sw0) * Int32(16)
            st1_a = s_row1 + (q0 ^ sw0) * Int32(16)
            st1_b = s_row1 + ((q0 + Int32(1)) ^ sw0) * Int32(16)
            col0_b = (b0 * Int32(BLOCK) + col_in_b).to(Int64) * Int64(2)
            col1_b = col0_b + Int64(BLOCK * 2)

        xb, sb, ob, rb = x.toint(), suh.toint(), out.toint(), routed_mixed.toint()
        row_stride = Int64(self.k * 2)

        row = bid
        while row < live_rows:
            r_off = row.to(Int64) * row_stride
            if cutlass.const_expr(self.mix == 16):
                xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(xb + r_off + col0_b)
                a = _unpack_and_mul_8(xa0, xa1, xa2, xa3, sa0, sa1, sa2, sa3)
                lo = _shfl_bfly_8_shifted(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], lane, 1, 4)
                lo = (
                    _mul(lo[0], sc_m), _mul(lo[1], sc_m), _mul(lo[2], sc_m), _mul(lo[3], sc_m),
                    _mul(lo[4], sc_m), _mul(lo[5], sc_m), _mul(lo[6], sc_m), _mul(lo[7], sc_m),
                )
                o0, o1, o2, o3 = _pack_bf16_8(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7])
                st_global_v4_u32(rb + r_off + col0_b, o0, o1, o2, o3)
                _st_shared_v4_f32(st0_a, lo[0], lo[1], lo[2], lo[3])
                _st_shared_v4_f32(st0_b, lo[4], lo[5], lo[6], lo[7])
            else:
                xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(xb + r_off + col0_b)
                xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(xb + r_off + col1_b)
                ga0, ga1, ga2, ga3 = ld_global_nc_v4_u32(sb + col0_b)
                gb0, gb1, gb2, gb3 = ld_global_nc_v4_u32(sb + col1_b)
                a = _unpack_and_mul_8(xa0, xa1, xa2, xa3, ga0, ga1, ga2, ga3)
                b = _unpack_and_mul_8(xb0, xb1, xb2, xb3, gb0, gb1, gb2, gb3)
                lo = (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3],
                      a[4] + b[4], a[5] + b[5], a[6] + b[6], a[7] + b[7])
                hi = (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3],
                      a[4] - b[4], a[5] - b[5], a[6] - b[6], a[7] - b[7])
                lo = _shfl_bfly_8_shifted(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], lane, 1, 4)
                lo = (
                    _mul(lo[0], sc_m), _mul(lo[1], sc_m), _mul(lo[2], sc_m), _mul(lo[3], sc_m),
                    _mul(lo[4], sc_m), _mul(lo[5], sc_m), _mul(lo[6], sc_m), _mul(lo[7], sc_m),
                )
                o0, o1, o2, o3 = _pack_bf16_8(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7])
                st_global_v4_u32(rb + r_off + col0_b, o0, o1, o2, o3)
                _st_shared_v4_f32(st0_a, lo[0], lo[1], lo[2], lo[3])
                _st_shared_v4_f32(st0_b, lo[4], lo[5], lo[6], lo[7])
                hi = _shfl_bfly_8_shifted(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7], lane, 1, 4)
                hi = (
                    _mul(hi[0], sc_m), _mul(hi[1], sc_m), _mul(hi[2], sc_m), _mul(hi[3], sc_m),
                    _mul(hi[4], sc_m), _mul(hi[5], sc_m), _mul(hi[6], sc_m), _mul(hi[7], sc_m),
                )
                o0, o1, o2, o3 = _pack_bf16_8(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7])
                st_global_v4_u32(rb + r_off + col1_b, o0, o1, o2, o3)
                _st_shared_v4_f32(st1_a, hi[0], hi[1], hi[2], hi[3])
                _st_shared_v4_f32(st1_b, hi[4], hi[5], hi[6], hi[7])

            cute.arch.sync_threads()

            for bi in cutlass.range_constexpr(blocks_per_warp):
                bk = warp * Int32(blocks_per_warp) + Int32(bi)
                if cutlass.const_expr(self.mix == 16):
                    swk = (bk & Int32(1)) | ((bk & Int32(2)) << Int32(1))
                else:
                    swk = ((bk >> Int32(1)) & Int32(1)) | (bk & Int32(4))
                h0, h1, h2, h3 = _ld_shared_v4_f32(s_buf + bk * Int32(512) + (lane ^ swk) * Int32(16))
                h0, h1, h2, h3 = _had128_quad_scaled(h0, h1, h2, h3, lane, _INV_SQRT_128)
                if cutlass.const_expr(self.a8):
                    _store_a8_quad(ob, self.k, self.aq_off, self.asc_off, rows, row, bk, lane, h0, h1, h2, h3)
                else:
                    _store_bf16_quad(ob, block_scales, self.k, False, row, bk, lane, h0, h1, h2, h3)

            row += gdim
            if row < live_rows:
                cute.arch.sync_threads()

    @cute.kernel
    def dual_stripe4_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        block_scales: cute.Pointer, routed_mixed: cute.Pointer, rows: Int32,
    ):
        """Prefill (m > 64) 4-stripe 8-warp 0-conflict dual CTA with st.global.cs routed_mixed."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        bid, gdim = Int32(cute.arch.block_idx()[0]), Int32(cute.arch.grid_dim()[0])

        if cutlass.const_expr(self.block_scales):
            if bid == Int32(0) and warp == Int32(0) and lane < Int32(self.k // 256) and rows > Int32(0):
                st_global_u32(block_scales.toint() + lane.to(Int64) * Int64(4), Uint32(0x3C003C00))

        storage = cutlass_utils.SmemAllocator().allocate(self._storage())
        s_buf = shared_ptr_to_u32(storage.buf.data_ptr())

        chunk = self.mix // 8
        lane_s = lane & Int32(3)
        lane_g = lane >> Int32(2)
        q_col = warp * Int32(4) + lane_s
        kb0 = lane_g * Int32(chunk)
        col_b = (kb0 * Int32(BLOCK) + q_col * Int32(4)).to(Int64) * Int64(2)
        blocks_per_warp = self.mix // 8
        sc_m = Float32(self.inv_sqrt_m)
        xb, sb, ob, rb = x.toint(), suh.toint(), out.toint(), routed_mixed.toint()

        row = bid
        while row < rows:
            row_b = row.to(Int64) * Int64(self.k * 2)
            _stripe4_dual_step1(xb, sb, rb, s_buf, row_b, col_b, kb0, q_col, lane, chunk, sc_m)
            cute.arch.sync_threads()
            for bi in cutlass.range_constexpr(blocks_per_warp):
                bk = warp * Int32(blocks_per_warp) + Int32(bi)
                sw = (bk & Int32(4)) if cutlass.const_expr(chunk == 4) else ((bk & Int32(2)) << Int32(1))
                h0, h1, h2, h3 = _ld_shared_v4_f32(s_buf + bk * Int32(512) + (lane ^ sw) * Int32(16))
                h0, h1, h2, h3 = _had128_quad_scaled(h0, h1, h2, h3, lane, _INV_SQRT_128)
                if cutlass.const_expr(self.a8):
                    _store_a8_quad(ob, self.k, self.aq_off, self.asc_off, rows, row, bk, lane, h0, h1, h2, h3)
                else:
                    _store_bf16_quad(ob, block_scales, self.k, False, row, bk, lane, h0, h1, h2, h3)
            row += gdim
            if row < rows:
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
            key=(features, rotation, max_rows, "wide_dual_a8"), version=2,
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
        key=(features, rotation, max_rows, bool(block_scales), bool(live_rows), "wide_dual_bf16"), version=2,
        geometry=dict(
            features=features, rotation=rotation, epilogue="bf16", max_rows=max_rows,
            block_scales=bool(block_scales), **({"live_rows": True} if live_rows else {}),
        ),
    )


# ---------------------------------------------------------------------------
# 2. Fused RMSNorm + Wide Input Rotation (+ optional norm_out + optional routed_mix)
# ---------------------------------------------------------------------------

class WideNormInput:
    """Fused RMSNorm + wide rotation H_R (BF16 or A8) + optional norm_out + optional routed_mixed_out."""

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
        self.epilogue = epilogue
        self.a8 = epilogue == "a8"
        self.block_scales = bool(block_scales) and (not self.a8)
        self.emit_routed_mix = bool(emit_routed_mix)
        self.exact_norm = bool(emit_routed_mix)
        self.write_norm_out = bool(write_norm_out)
        self.mix = self.rotation // BLOCK
        self.groups = self.k // self.rotation
        self.mix_stages = int(round(math.log2(self.mix)))
        self.inv_sqrt_m = 1.0 / math.sqrt(self.mix)
        self.inv_sqrt_r = 1.0 / math.sqrt(self.rotation)
        self.step2_scale = _INV_SQRT_128 if self.emit_routed_mix else self.inv_sqrt_r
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
            "norm": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16],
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
                if cutlass.const_expr(live_rows_ptr is None):
                    if rows > Int32(64):
                        self.kernel_1536_2row(x_pre, norm_w, suh, out, block_scales, norm_out, rows).launch(
                            grid=(min((rows + Int32(1)) // Int32(2), cta_limit), 1, 1),
                            block=(192, 1, 1), stream=stream,
                        )
                    else:
                        self.kernel_1536_1row(
                            x_pre, norm_w, suh, out, block_scales, norm_out, rows, None
                        ).launch(
                            grid=(min(rows, cta_limit), 1, 1), block=(96, 1, 1), stream=stream,
                        )
                else:
                    self.kernel_1536_1row(
                        x_pre, norm_w, suh, out, block_scales, norm_out, rows, live_rows_ptr
                    ).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(96, 1, 1), stream=stream,
                    )
            elif cutlass.const_expr(live_rows_ptr is None):
                if rows > Int32(64):
                    self.norm_stripe4_kernel(
                        x_pre, norm_w, suh, out, block_scales, norm_out, routed_mixed, rows
                    ).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                    )
                else:
                    self.norm_cta8_sec_kernel(
                        x_pre, norm_w, suh, out, block_scales, norm_out, routed_mixed, rows, None
                    ).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                    )
            else:
                self.norm_cta8_sec_kernel(
                    x_pre, norm_w, suh, out, block_scales, norm_out, routed_mixed, rows, live_rows_ptr
                ).launch(
                    grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                )

    @cute.kernel
    def norm_cta8_sec_kernel(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Decode / live 100% 32B sector-coalesced 8-warp CTA fused RMSNorm + H_2048/H_4096."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        bid = Int32(cute.arch.block_idx()[0])
        gdim = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        if cutlass.const_expr(self.block_scales):
            if bid == Int32(0) and warp == Int32(0) and lane < Int32(self.k // 256) and live_rows > Int32(0):
                st_global_u32(block_scales.toint() + lane.to(Int64) * Int64(4), Uint32(0x3C003C00))

        storage = cutlass_utils.SmemAllocator().allocate(self._storage_wide())
        s_buf = shared_ptr_to_u32(storage.buf.data_ptr())
        s_norm = shared_ptr_to_u32(storage.norm.data_ptr())

        lane_s = lane & Int32(1)
        lane_b = lane >> Int32(1)
        blocks_per_warp = self.mix // 8
        sc_m = Float32(self.inv_sqrt_m)
        q0 = warp * Int32(4) + lane_s * Int32(2)
        col_in_b = warp * Int32(16) + lane_s * Int32(8)

        if cutlass.const_expr(self.mix == 16):
            b0 = lane_b
            sw0 = (b0 & Int32(1)) | ((b0 & Int32(2)) << Int32(1))
            s_row0 = s_buf + b0 * Int32(512)
            st0_a = s_row0 + (q0 ^ sw0) * Int32(16)
            st0_b = s_row0 + ((q0 + Int32(1)) ^ sw0) * Int32(16)
            col0_b = (b0 * Int32(BLOCK) + col_in_b).to(Int64) * Int64(2)
        else:
            b0 = lane_b * Int32(2)
            b1 = b0 + Int32(1)
            sw0 = ((b0 >> Int32(1)) & Int32(1)) | (b0 & Int32(4))
            s_row0 = s_buf + b0 * Int32(512)
            s_row1 = s_buf + b1 * Int32(512)
            st0_a = s_row0 + (q0 ^ sw0) * Int32(16)
            st0_b = s_row0 + ((q0 + Int32(1)) ^ sw0) * Int32(16)
            st1_a = s_row1 + (q0 ^ sw0) * Int32(16)
            st1_b = s_row1 + ((q0 + Int32(1)) ^ sw0) * Int32(16)
            col0_b = (b0 * Int32(BLOCK) + col_in_b).to(Int64) * Int64(2)
            col1_b = col0_b + Int64(BLOCK * 2)

        xb, wb, sb = x_pre.toint(), norm_w.toint(), suh.toint()
        ob, nb, rb = out.toint(), norm_out.toint(), routed_mixed.toint()
        row_stride = Int64(self.k * 2)

        row = bid
        while row < live_rows:
            r_off = row.to(Int64) * row_stride
            xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(xb + r_off + col0_b)
            if cutlass.const_expr(self.mix == 32):
                xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(xb + r_off + col1_b)

            # Step 0: Sum of squares & rsqrt across all 8 warps.
            if cutlass.const_expr(self.exact_norm):
                f0, f1 = _bf16x2_to_f32x2(xa0)
                f2, f3 = _bf16x2_to_f32x2(xa1)
                f4, f5 = _bf16x2_to_f32x2(xa2)
                f6, f7 = _bf16x2_to_f32x2(xa3)
                sq = _dw_add(
                    _dw_add(_two_sum(_mul(f0, f0), _mul(f1, f1)), _two_sum(_mul(f2, f2), _mul(f3, f3))),
                    _dw_add(_two_sum(_mul(f4, f4), _mul(f5, f5)), _two_sum(_mul(f6, f6), _mul(f7, f7))),
                )
                if cutlass.const_expr(self.mix == 32):
                    g0, g1 = _bf16x2_to_f32x2(xb0)
                    g2, g3 = _bf16x2_to_f32x2(xb1)
                    g4, g5 = _bf16x2_to_f32x2(xb2)
                    g6, g7 = _bf16x2_to_f32x2(xb3)
                    sq2 = _dw_add(
                        _dw_add(_two_sum(_mul(g0, g0), _mul(g1, g1)), _two_sum(_mul(g2, g2), _mul(g3, g3))),
                        _dw_add(_two_sum(_mul(g4, g4), _mul(g5, g5)), _two_sum(_mul(g6, g6), _mul(g7, g7))),
                    )
                    sq = _dw_add(sq, sq2)
                tot0, tot1 = _cta_reduce_dw(sq[0], sq[1], s_norm, warp, lane)
                inv_hi, inv_lo = _dw_rsqrt_mean((tot0, tot1), self.k, self.eps)
            else:
                f0, f1 = _bf16x2_to_f32x2(xa0)
                f2, f3 = _bf16x2_to_f32x2(xa1)
                f4, f5 = _bf16x2_to_f32x2(xa2)
                f6, f7 = _bf16x2_to_f32x2(xa3)
                sq_f = _fma(
                    f0, f0, _fma(f1, f1, _fma(f2, f2, _fma(f3, f3, _fma(f4, f4, _fma(f5, f5, _fma(f6, f6, _mul(f7, f7)))))))
                )
                if cutlass.const_expr(self.mix == 32):
                    g0, g1 = _bf16x2_to_f32x2(xb0)
                    g2, g3 = _bf16x2_to_f32x2(xb1)
                    g4, g5 = _bf16x2_to_f32x2(xb2)
                    g6, g7 = _bf16x2_to_f32x2(xb3)
                    sq_f = _fma(
                        g0, g0, _fma(g1, g1, _fma(g2, g2, _fma(g3, g3, _fma(g4, g4, _fma(g5, g5, _fma(g6, g6, _fma(g7, g7, sq_f)))))))
                    )
                tf = _cta_reduce_f32(sq_f, s_norm, warp, lane)
                mean_v = _fma(tf, Float32(1.0 / self.k), Float32(self.eps))
                inv_hi = rsqrt_approx_ftz_f32(mean_v)
                inv_hi = _mul(inv_hi, _fma(_mul(_mul(Float32(-0.5), mean_v), inv_hi), inv_hi, Float32(1.5)))
                inv_lo = Float32(0.0)

            # Step 1: Normalize -> optional norm_out -> multiply by suh -> H_m (+ optional routed_mix) -> SMEM.
            wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32(wb + col0_b)
            na0, na1, na2, na3 = _norm_pack_8(
                xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3, inv_hi, inv_lo, self.exact_norm,
            )
            if cutlass.const_expr(self.write_norm_out):
                st_global_v4_u32(nb + r_off + col0_b, na0, na1, na2, na3)
            sa0, sa1, sa2, sa3 = ld_global_nc_v4_u32(sb + col0_b)
            a = _unpack_and_mul_8(na0, na1, na2, na3, sa0, sa1, sa2, sa3)

            if cutlass.const_expr(self.mix == 16):
                lo = _shfl_bfly_8_shifted(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], lane, 1, 4)
                if cutlass.const_expr(self.emit_routed_mix):
                    lo = (
                        _mul(lo[0], sc_m), _mul(lo[1], sc_m), _mul(lo[2], sc_m), _mul(lo[3], sc_m),
                        _mul(lo[4], sc_m), _mul(lo[5], sc_m), _mul(lo[6], sc_m), _mul(lo[7], sc_m),
                    )
                    o0, o1, o2, o3 = _pack_bf16_8(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7])
                    st_global_v4_u32(rb + r_off + col0_b, o0, o1, o2, o3)
                _st_shared_v4_f32(st0_a, lo[0], lo[1], lo[2], lo[3])
                _st_shared_v4_f32(st0_b, lo[4], lo[5], lo[6], lo[7])
            else:
                wb0, wb1, wb2, wb3 = ld_global_nc_v4_u32(wb + col1_b)
                nb0, nb1, nb2, nb3 = _norm_pack_8(
                    xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3, inv_hi, inv_lo, self.exact_norm,
                )
                if cutlass.const_expr(self.write_norm_out):
                    st_global_v4_u32(nb + r_off + col1_b, nb0, nb1, nb2, nb3)
                sb0, sb1, sb2, sb3 = ld_global_nc_v4_u32(sb + col1_b)
                b = _unpack_and_mul_8(nb0, nb1, nb2, nb3, sb0, sb1, sb2, sb3)
                lo = (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3],
                      a[4] + b[4], a[5] + b[5], a[6] + b[6], a[7] + b[7])
                hi = (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3],
                      a[4] - b[4], a[5] - b[5], a[6] - b[6], a[7] - b[7])
                lo = _shfl_bfly_8_shifted(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], lane, 1, 4)
                if cutlass.const_expr(self.emit_routed_mix):
                    lo = (
                        _mul(lo[0], sc_m), _mul(lo[1], sc_m), _mul(lo[2], sc_m), _mul(lo[3], sc_m),
                        _mul(lo[4], sc_m), _mul(lo[5], sc_m), _mul(lo[6], sc_m), _mul(lo[7], sc_m),
                    )
                    o0, o1, o2, o3 = _pack_bf16_8(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7])
                    st_global_v4_u32(rb + r_off + col0_b, o0, o1, o2, o3)
                _st_shared_v4_f32(st0_a, lo[0], lo[1], lo[2], lo[3])
                _st_shared_v4_f32(st0_b, lo[4], lo[5], lo[6], lo[7])
                hi = _shfl_bfly_8_shifted(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7], lane, 1, 4)
                if cutlass.const_expr(self.emit_routed_mix):
                    hi = (
                        _mul(hi[0], sc_m), _mul(hi[1], sc_m), _mul(hi[2], sc_m), _mul(hi[3], sc_m),
                        _mul(hi[4], sc_m), _mul(hi[5], sc_m), _mul(hi[6], sc_m), _mul(hi[7], sc_m),
                    )
                    o0, o1, o2, o3 = _pack_bf16_8(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7])
                    st_global_v4_u32(rb + r_off + col1_b, o0, o1, o2, o3)
                _st_shared_v4_f32(st1_a, hi[0], hi[1], hi[2], hi[3])
                _st_shared_v4_f32(st1_b, hi[4], hi[5], hi[6], hi[7])

            cute.arch.sync_threads()

            # Step 2: 0-bank-conflict SMEM read -> H_128 -> epilogue.
            for bi in cutlass.range_constexpr(blocks_per_warp):
                bk = warp * Int32(blocks_per_warp) + Int32(bi)
                if cutlass.const_expr(self.mix == 16):
                    swk = (bk & Int32(1)) | ((bk & Int32(2)) << Int32(1))
                else:
                    swk = ((bk >> Int32(1)) & Int32(1)) | (bk & Int32(4))
                h0, h1, h2, h3 = _ld_shared_v4_f32(s_buf + bk * Int32(512) + (lane ^ swk) * Int32(16))
                h0, h1, h2, h3 = _had128_quad_scaled(h0, h1, h2, h3, lane, self.step2_scale)
                if cutlass.const_expr(self.a8):
                    _store_a8_quad(ob, self.k, self.aq_off, self.asc_off, rows, row, bk, lane, h0, h1, h2, h3)
                else:
                    _store_bf16_quad(ob, block_scales, self.k, False, row, bk, lane, h0, h1, h2, h3)

            row += gdim
            if row < live_rows:
                cute.arch.sync_threads()

    @cute.kernel
    def norm_stripe4_kernel(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer, routed_mixed: cute.Pointer,
        rows: Int32,
    ):
        """Prefill (m > 64) 4-stripe 8-warp 0-conflict fused RMSNorm + H_R with st.global.cs."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        bid, gdim = Int32(cute.arch.block_idx()[0]), Int32(cute.arch.grid_dim()[0])

        if cutlass.const_expr(self.block_scales):
            if bid == Int32(0) and warp == Int32(0) and lane < Int32(self.k // 256) and rows > Int32(0):
                st_global_u32(block_scales.toint() + lane.to(Int64) * Int64(4), Uint32(0x3C003C00))

        storage = cutlass_utils.SmemAllocator().allocate(self._storage_wide())
        s_buf = shared_ptr_to_u32(storage.buf.data_ptr())
        s_norm = shared_ptr_to_u32(storage.norm.data_ptr())

        chunk = self.mix // 8
        lane_s = lane & Int32(3)
        lane_g = lane >> Int32(2)
        q_col = warp * Int32(4) + lane_s
        kb0 = lane_g * Int32(chunk)
        col_b = (kb0 * Int32(BLOCK) + q_col * Int32(4)).to(Int64) * Int64(2)
        blocks_per_warp = self.mix // 8
        sc_m = Float32(self.inv_sqrt_m)
        xb, wb, sb = x_pre.toint(), norm_w.toint(), suh.toint()
        ob, nb, rb = out.toint(), norm_out.toint(), routed_mixed.toint()

        row = bid
        while row < rows:
            row_b = row.to(Int64) * Int64(self.k * 2)
            _stripe4_norm_step1(
                xb, wb, sb, nb, rb, s_buf, s_norm, row_b, col_b, kb0, q_col, warp, lane,
                self.k, self.eps, chunk, self.exact_norm, self.write_norm_out,
                self.emit_routed_mix, sc_m,
            )
            cute.arch.sync_threads()
            for bi in cutlass.range_constexpr(blocks_per_warp):
                bk = warp * Int32(blocks_per_warp) + Int32(bi)
                sw = (bk & Int32(4)) if cutlass.const_expr(chunk == 4) else ((bk & Int32(2)) << Int32(1))
                h0, h1, h2, h3 = _ld_shared_v4_f32(s_buf + bk * Int32(512) + (lane ^ sw) * Int32(16))
                h0, h1, h2, h3 = _had128_quad_scaled(h0, h1, h2, h3, lane, self.step2_scale)
                if cutlass.const_expr(self.a8):
                    _store_a8_quad(ob, self.k, self.aq_off, self.asc_off, rows, row, bk, lane, h0, h1, h2, h3)
                else:
                    _store_bf16_quad(ob, block_scales, self.k, False, row, bk, lane, h0, h1, h2, h3)
            row += gdim
            if row < rows:
                cute.arch.sync_threads()

    @cute.kernel
    def kernel_1536_1row(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Decode / live fused RMSNorm(1536) + 3x H_512 (3 warps = 96 threads/CTA, 32B SMEM)."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        bid, gdim = Int32(cute.arch.block_idx()[0]), Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        if cutlass.const_expr(self.block_scales):
            if bid == Int32(0) and warp == Int32(0) and lane < Int32(self.k // 256) and live_rows > Int32(0):
                st_global_u32(block_scales.toint() + lane.to(Int64) * Int64(4), Uint32(0x3C003C00))

        storage = cutlass_utils.SmemAllocator().allocate(self._storage_1536())
        s_norm = shared_ptr_to_u32(storage.norm.data_ptr())

        first_kb = warp * Int32(4)
        base_col = (first_kb * Int32(BLOCK) + lane * Int32(4)).to(Int64) * Int64(2)
        xb, wb, sb, ob, nb = x_pre.toint(), norm_w.toint(), suh.toint(), out.toint(), norm_out.toint()

        row = bid
        while row < live_rows:
            r_off = row.to(Int64) * Int64(self.k * 2)
            x0a, x0b = ld_global_nc_v2_u32(xb + r_off + base_col)
            x1a, x1b = ld_global_nc_v2_u32(xb + r_off + base_col + Int64(256))
            x2a, x2b = ld_global_nc_v2_u32(xb + r_off + base_col + Int64(512))
            x3a, x3b = ld_global_nc_v2_u32(xb + r_off + base_col + Int64(768))
            sq = Float32(0.0)
            for u in (x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b):
                f0, f1 = _bf16x2_to_f32x2(u)
                sq = _fma(f0, f0, _fma(f1, f1, sq))
            for si in cutlass.range_constexpr(5):
                sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=1 << si)
            if lane == Int32(0):
                st_shared_f32(s_norm + warp * Int32(4), sq)
            cute.arch.sync_threads()
            tot = ld_shared_f32(s_norm) + ld_shared_f32(s_norm + Int32(4)) + ld_shared_f32(s_norm + Int32(8))
            mv = _fma(tot, Float32(1.0 / 1536.0), Float32(self.eps))
            inv = rsqrt_approx_ftz_f32(mv)
            inv = _mul(inv, _fma(_mul(_mul(Float32(-0.5), mv), inv), inv, Float32(1.5)))

            c0, c1, c2, c3 = [], [], [], []
            for bi, (xa, xb_u) in enumerate(((x0a, x0b), (x1a, x1b), (x2a, x2b), (x3a, x3b))):
                off = base_col + Int64(bi * 256)
                wa, wb_u = ld_global_nc_v2_u32(wb + off)
                sa, sb_u = ld_global_nc_v2_u32(sb + off)
                xf = (*_bf16x2_to_f32x2(xa), *_bf16x2_to_f32x2(xb_u))
                wf = (*_bf16x2_to_f32x2(wa), *_bf16x2_to_f32x2(wb_u))
                ef = [_mul(_mul(xf[j], wf[j]), inv) for j in range(4)]
                p0, p1 = pack_f32x2_to_bfloat2(ef[0], ef[1]), pack_f32x2_to_bfloat2(ef[2], ef[3])
                if cutlass.const_expr(self.write_norm_out):
                    st_global_v2_u32(nb + r_off + off, p0, p1)
                nf = (*_bf16x2_to_f32x2(p0), *_bf16x2_to_f32x2(p1))
                sf = (*f16x2_to_f32x2(sa), *f16x2_to_f32x2(sb_u))
                c0.append(_mul(nf[0], sf[0]))
                c1.append(_mul(nf[1], sf[1]))
                c2.append(_mul(nf[2], sf[2]))
                c3.append(_mul(nf[3], sf[3]))
            m0 = _butterfly_list(c0)
            m1 = _butterfly_list(c1)
            m2 = _butterfly_list(c2)
            m3 = _butterfly_list(c3)
            from ._fused_k8 import _pack_f32x2_to_bf16x2_rn
            for bi in cutlass.range_constexpr(4):
                h0, h1, h2, h3 = _had128_quad_scaled(m0[bi], m1[bi], m2[bi], m3[bi], lane, self.inv_sqrt_r)
                if cutlass.const_expr(self.a8):
                    kb = first_kb + Int32(bi)
                    _store_a8_quad(ob, self.k, self.aq_off, self.asc_off, rows, row, kb, lane, h0, h1, h2, h3)
                else:
                    st_global_v2_u32(
                        ob + r_off + base_col + Int64(bi * 256),
                        _pack_f32x2_to_bf16x2_rn(h0, h1),
                        _pack_f32x2_to_bf16x2_rn(h2, h3),
                    )
            row += gdim
            if row < live_rows:
                cute.arch.sync_threads()

    @cute.kernel
    def kernel_1536_2row(
        self, x_pre: cute.Pointer, norm_w: cute.Pointer, suh: cute.Pointer,
        out: cute.Pointer, block_scales: cute.Pointer, norm_out: cute.Pointer,
        rows: Int32,
    ):
        """Prefill (m > 64) 6-warp (192 threads = 2 rows/CTA) fused RMSNorm(1536) + 3x H_512 with st.global.cs."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, gwarp = tid & Int32(31), tid >> Int32(5)
        sub = gwarp // Int32(3)
        warp = gwarp - sub * Int32(3)
        bid, gdim = Int32(cute.arch.block_idx()[0]), Int32(cute.arch.grid_dim()[0])

        if cutlass.const_expr(self.block_scales):
            if bid == Int32(0) and gwarp == Int32(0) and lane < Int32(self.k // 256) and rows > Int32(0):
                st_global_u32(block_scales.toint() + lane.to(Int64) * Int64(4), Uint32(0x3C003C00))

        storage = cutlass_utils.SmemAllocator().allocate(self._storage_1536())
        s_norm = shared_ptr_to_u32(storage.norm.data_ptr())

        first_kb = warp * Int32(4)
        base_col = (first_kb * Int32(BLOCK) + lane * Int32(4)).to(Int64) * Int64(2)
        xb, wb, sb, ob, nb = x_pre.toint(), norm_w.toint(), suh.toint(), out.toint(), norm_out.toint()

        row_pair = bid * Int32(2)
        step = gdim * Int32(2)
        while row_pair < rows:
            row = row_pair + sub
            valid = row < rows
            r_off = row.to(Int64) * Int64(self.k * 2)
            x0a = Uint32(0)
            x0b = Uint32(0)
            x1a = Uint32(0)
            x1b = Uint32(0)
            x2a = Uint32(0)
            x2b = Uint32(0)
            x3a = Uint32(0)
            x3b = Uint32(0)
            if valid:
                x0a, x0b = ld_global_nc_v2_u32(xb + r_off + base_col)
                x1a, x1b = ld_global_nc_v2_u32(xb + r_off + base_col + Int64(256))
                x2a, x2b = ld_global_nc_v2_u32(xb + r_off + base_col + Int64(512))
                x3a, x3b = ld_global_nc_v2_u32(xb + r_off + base_col + Int64(768))
            sq = Float32(0.0)
            for u in (x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b):
                f0, f1 = _bf16x2_to_f32x2(u)
                sq = _fma(f0, f0, _fma(f1, f1, sq))
            for si in cutlass.range_constexpr(5):
                sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=1 << si)
            if lane == Int32(0):
                st_shared_f32(s_norm + (sub * Int32(4) + warp) * Int32(4), sq)
            cute.arch.sync_threads()
            if valid:
                s_base = s_norm + sub * Int32(16)
                tot = ld_shared_f32(s_base) + ld_shared_f32(s_base + Int32(4)) + ld_shared_f32(s_base + Int32(8))
                mv = _fma(tot, Float32(1.0 / 1536.0), Float32(self.eps))
                inv = rsqrt_approx_ftz_f32(mv)
                inv = _mul(inv, _fma(_mul(_mul(Float32(-0.5), mv), inv), inv, Float32(1.5)))
                c0, c1, c2, c3 = [], [], [], []
                for bi, (xa, xb_u) in enumerate(((x0a, x0b), (x1a, x1b), (x2a, x2b), (x3a, x3b))):
                    off = base_col + Int64(bi * 256)
                    wa, wb_u = ld_global_nc_v2_u32(wb + off)
                    sa, sb_u = ld_global_nc_v2_u32(sb + off)
                    xf = (*_bf16x2_to_f32x2(xa), *_bf16x2_to_f32x2(xb_u))
                    wf = (*_bf16x2_to_f32x2(wa), *_bf16x2_to_f32x2(wb_u))
                    ef = [_mul(_mul(xf[j], wf[j]), inv) for j in range(4)]
                    p0, p1 = pack_f32x2_to_bfloat2(ef[0], ef[1]), pack_f32x2_to_bfloat2(ef[2], ef[3])
                    if cutlass.const_expr(self.write_norm_out):
                        _st_global_cs_v2_u32(nb + r_off + off, p0, p1)
                    nf = (*_bf16x2_to_f32x2(p0), *_bf16x2_to_f32x2(p1))
                    sf = (*f16x2_to_f32x2(sa), *f16x2_to_f32x2(sb_u))
                    c0.append(_mul(nf[0], sf[0]))
                    c1.append(_mul(nf[1], sf[1]))
                    c2.append(_mul(nf[2], sf[2]))
                    c3.append(_mul(nf[3], sf[3]))
                m0 = _butterfly_list(c0)
                m1 = _butterfly_list(c1)
                m2 = _butterfly_list(c2)
                m3 = _butterfly_list(c3)
                from ._fused_k8 import _pack_f32x2_to_bf16x2_rn
                for bi in cutlass.range_constexpr(4):
                    h0, h1, h2, h3 = _had128_quad_scaled(m0[bi], m1[bi], m2[bi], m3[bi], lane, self.inv_sqrt_r)
                    if cutlass.const_expr(self.a8):
                        kb = first_kb + Int32(bi)
                        _store_a8_quad(ob, self.k, self.aq_off, self.asc_off, rows, row, kb, lane, h0, h1, h2, h3)
                    else:
                        st_global_v2_u32(
                            ob + r_off + base_col + Int64(bi * 256),
                            _pack_f32x2_to_bf16x2_rn(h0, h1),
                            _pack_f32x2_to_bf16x2_rn(h2, h3),
                        )
            row_pair += step
            if row_pair < rows:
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
            version=2, geometry=geom,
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
        version=2, geometry=geom,
    )
