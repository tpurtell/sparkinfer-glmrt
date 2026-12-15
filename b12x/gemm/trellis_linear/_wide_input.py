"""Input rotations wider than 128: ``x -> H_R(F32(x) * F32(suh)) / sqrt(R)`` per ``R``-wide block of K.

``H_R`` is the natural-order Sylvester Hadamard matrix, ``R`` a power of two in 256..4096 that divides K. With
``m = R / 128``, ``H_R = H_m (x) H_128``: the signs, then an ``m``-point butterfly across the 128-wide blocks at each
of the 128 positions (scaled by ``1 / sqrt(m)``), then the normalized H128 inside every block. Every operation is
F32; the first rounding is the epilogue's:

- ``"bf16"`` / ``"f16"``: the rotated row, as ``trellis_input`` and the fused K8 ingress store it.
- ``"a8"`` / ``"a8_t6"``: INT8 per ``(row, K128 block)`` in IMMA order with its scale (and the ``fitq_t6`` row bias),
  as ``FitqPrefillA8.h128_quantize_a8_k128`` stores it. The INT8 blocks stay 128 wide.
- ``"mix"``: BF16 of the butterfly alone, without H128. A kernel that applies H128 with signs of one to this row
  computes the ``R``-wide rotation, with this one extra BF16 rounding.

Each row is one warp's work, entirely in registers; every value depends on its own row alone, never on the row count.
"""
from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass import Float16, Float32, Int32, Int64

from b12x._lib.intrinsics import (
    f16x2_to_f32x2, ld_global_nc_v2_u32, pack_f32x2_to_f16x2, st_global_f32,
    st_global_u32, st_global_v2_u32, )
from b12x._lib.live_rows import load_live_rows
from b12x.integration.cuteafd.pointwise import _mul
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from b12x.moe._shared.kernels.w4a16.ws_a8 import f32x4_to_s8x4, prmt_b32

BLOCK = 128
MAX_ROTATION = 4096
EPILOGUES = ("bf16", "f16", "a8", "a8_t6", "mix")


def check_rotation(features: int, rotation: int) -> int:
    """``rotation`` when a K-wide input can rotate in blocks of it: 128, or a wide block this module runs."""
    if type(rotation) is not int or rotation < BLOCK or rotation > MAX_ROTATION or rotation & (rotation - 1) \
            or features % rotation:
        raise ValueError(f"an input rotation is a power of two in {BLOCK}..{MAX_ROTATION} that divides the "
                         f"{features} input features, not {rotation!r}")
    return rotation


def _butterfly(values: list) -> list:
    """Natural-order Sylvester butterfly over a Python list of F32 values, scaled by ``1 / sqrt(len)``."""
    values, width = list(values), 1
    while width < len(values):
        for i in range(len(values)):
            if not i & width:
                low, high = values[i], values[i + width]
                values[i], values[i + width] = low + high, low - high
        width *= 2
    scale = 1.0 / math.sqrt(len(values))
    return [_mul(value, Float32(scale)) for value in values]


def _signed_quad(x_addr, suh_addr):
    """Four consecutive F32 ``x * suh`` values from BF16 inputs and FP16 signs."""
    from ._fitq_a8 import _bf16x2_to_f32x2

    x01, x23 = ld_global_nc_v2_u32(x_addr)
    s01, s23 = ld_global_nc_v2_u32(suh_addr)
    return tuple(_mul(value, sign) for value, sign in zip(
        (*_bf16x2_to_f32x2(x01), *_bf16x2_to_f32x2(x23)), (*f16x2_to_f32x2(s01), *f16x2_to_f32x2(s23))))


def _mixed_quads(x_addr, suh_addr, mix: int) -> list:
    """Per block, the lane's four values of ``x * suh`` after the cross-block butterfly."""
    quads = [_signed_quad(x_addr + Int64(b * BLOCK * 2), suh_addr + Int64(b * BLOCK * 2)) for b in range(mix)]
    columns = [_butterfly([quad[i] for quad in quads]) for i in range(4)]
    return [tuple(column[b] for column in columns) for b in range(mix)]


class WideInput:
    """One input rotation step of ``rows`` BF16 rows of ``features`` values in blocks of ``rotation``."""

    def __init__(self, features: int, rotation: int, epilogue: str, *, a8_offsets=(0, 0, 0),
                 block_scales: bool = False):
        if check_rotation(features, rotation) == BLOCK:
            raise ValueError("a 128-wide rotation is the existing H128 step, not a wide one")
        if epilogue not in EPILOGUES:
            raise ValueError(f"unsupported wide input epilogue {epilogue!r}")
        self.k, self.rotation, self.epilogue = features, rotation, epilogue
        self.mix, self.groups = rotation // BLOCK, features // rotation
        self.a8 = epilogue in ("a8", "a8_t6")
        self.t6 = epilogue == "a8_t6"
        self.f16 = epilogue == "f16"
        self.hadamard = epilogue != "mix"
        self.aq_off, self.asc_off, self.bias_off = a8_offsets
        self.block_scales = bool(block_scales)

    @cute.jit
    def launch(self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
               out_offset: Int64, rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
               live_rows_ptr: cute.Pointer | None = None):
        """``out_offset``: bytes from ``out`` to the first rotated row. ``block_scales`` is written (with ones) only
        when the step was built for it."""
        self.row_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr).launch(
            grid=(min((rows + Int32(3)) // Int32(4), cta_limit), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def _store_rotated(self, base: Int64, scales: cute.Pointer, row: Int32, kb: Int32, lane: Int32,
                       h0: Float32, h1: Float32, h2: Float32, h3: Float32):
        from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

        pack = pack_f32x2_to_f16x2 if self.f16 else _pack_f32x2_to_bf16x2_rn
        st_global_v2_u32(base + (row.to(Int64) * Int64(self.k) + (kb * Int32(BLOCK) + lane * Int32(4)).to(Int64))
                         * Int64(2), pack(h0, h1), pack(h2, h3))
        if cutlass.const_expr(self.block_scales):
            ones = cute.make_tensor(scales, cute.make_layout(self.k // BLOCK))
            if row == Int32(0) and lane == Int32(0):
                ones[kb] = Float16(1.0)

    @cute.jit
    def _store_a8(self, base: Int64, rows: Int32, row: Int32, kb: Int32, lane: Int32,
                  h0: Float32, h1: Float32, h2: Float32, h3: Float32) -> Float32:
        """One block as ``FitqPrefillA8`` stores it; returns the block's share of the ``fitq_t6`` row bias."""
        from ._fitq_a8 import _dp4a_s8_ones, _fmax_abs_f32, _fmax_f32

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
        # Each K16 chunk (four lanes) in IMMA order [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15].
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        lo_w = cute.arch.shuffle_sync(natural, src_lane)
        hi_w = cute.arch.shuffle_sync(natural, src_lane + Int32(2))
        packed = prmt_b32(lo_w, hi_w, 0x5410)
        if (lane & Int32(1)) != Int32(0):
            packed = prmt_b32(lo_w, hi_w, 0x7632)
        st_global_u32(base + Int64(self.aq_off) + row.to(Int64) * Int64(self.k)
                      + (kb * Int32(BLOCK) + lane * Int32(4)).to(Int64), packed)
        a_scale = amax * Float32(1.0 / 127.0)
        stored = a_scale * Float32(2.0) if cutlass.const_expr(self.t6) else a_scale
        if lane == Int32(0):
            st_global_f32(base + Int64(self.asc_off)
                          + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4), stored)
        share = Float32(0.0)
        if cutlass.const_expr(self.t6):
            s_sum = _dp4a_s8_ones(natural, Int32(0))
            for si in cutlass.range_constexpr(5):
                s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
            share = Float32(s_sum) * a_scale
        return share

    @cute.jit
    def _row_group(self, x_base: Int64, suh_base: Int64, out_base: Int64, scales: cute.Pointer, rows: Int32,
                   row: Int32, first: Int32, lane: Int32, bias: Float32) -> Float32:
        """One warp rotates and stores one ``rotation``-wide group of a row; returns the running ``fitq_t6`` bias."""
        column = (first * Int32(BLOCK) + lane * Int32(4)).to(Int64)
        mixed = _mixed_quads(x_base + (row.to(Int64) * Int64(self.k) + column) * Int64(2),
                             suh_base + column * Int64(2), self.mix)
        for b in cutlass.range_constexpr(self.mix):
            v0, v1, v2, v3 = mixed[b]
            if cutlass.const_expr(self.hadamard):
                v0, v1, v2, v3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
            kb = first + Int32(b)
            if cutlass.const_expr(self.a8):
                share = self._store_a8(out_base, rows, row, kb, lane, v0, v1, v2, v3)
                if cutlass.const_expr(self.t6):
                    bias = bias - share
            else:
                self._store_rotated(out_base, scales, row, kb, lane, v0, v1, v2, v3)
        return bias

    @cute.kernel
    def row_kernel(self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
                   out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        row = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)
        live_rows = load_live_rows(rows, live_rows_ptr)
        x_base, suh_base, out_base = x.toint(), suh.toint(), out.toint() + out_offset
        while row < live_rows:
            bias = Float32(0.0)
            group = Int32(0)
            while group < Int32(self.groups):
                bias = self._row_group(x_base, suh_base, out_base, block_scales, rows, row, group * Int32(self.mix),
                                       lane, bias)
                group += Int32(1)
            if cutlass.const_expr(self.t6):
                if lane == Int32(0):
                    st_global_f32(out_base + Int64(self.bias_off) + row.to(Int64) * Int64(4), bias)
            row += step
