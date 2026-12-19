"""Input rotations wider than 128: ``x -> H_R(F32(x) * F32(suh)) / sqrt(R)`` per ``R``-wide block of K.

``H_R`` is the natural-order Sylvester Hadamard matrix, ``R`` a power of two in 256..4096 that divides K. With
``m = R / 128``, ``H_R = H_m (x) H_128``: the signs, then an ``m``-point butterfly across the 128-wide blocks at each
of the 128 positions (scaled by ``1 / sqrt(m)``), then the normalized H128 inside every block. Every operation is
F32; the first rounding is the epilogue's:

- ``"bf16"`` / ``"f16"``: the rotated row, as ``trellis_input`` and the fused K8 ingress store it.
- ``"a8"`` / ``"a8_bias"``: INT8 per ``(row, K128 block)`` in IMMA order with its scale (and the half-centre row bias),
  as ``FitqPrefillA8.h128_quantize_a8_k128`` stores it. The INT8 blocks stay 128 wide.
- ``"mix"``: BF16 of the butterfly alone, without H128. A kernel that applies H128 with signs of one to this row
  computes the ``R``-wide rotation, with this one extra BF16 rounding.

Three kernels compute the same values, bit for bit, and the launches pick one by the row count:

- ``row_kernel``: one warp per row, the whole row in registers. The least work per row; the many-row route.
- ``cta_kernel``: one CTA per row, one to four quads per thread. A warp holds a stripe of adjacent quads of every
  block of a group: the cross-block butterfly runs inside the thread and then across the lanes of the warp, one
  shared-memory transpose puts whole 128-wide blocks into every warp, and H128 runs there. A row takes a
  thread's time for a few quads instead of a warp's time for the whole row; the route of decode row counts.
- ``stripe_mix_kernel``: the stripes of ``cta_kernel`` for the ``"mix"`` rows. Without H128 nothing crosses a warp,
  so every stripe is a CTA of its own.

All apply the stages in the same order to the same operands, so every value depends on its own row alone, never
on the row count or the route. ``row_kernel`` and ``cta_kernel`` can store the ``"mix"`` rows next to the rotated
ones.
"""
from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cuda.bindings import driver as cuda
from cutlass import Float16, Float32, Int32, Int64

from b12x._lib.intrinsics import (
    f16x2_to_f32x2, ld_global_nc_v2_u32, ld_shared_v4_f32, pack_f32x2_to_bfloat2_rn, pack_f32x2_to_f16x2,
    shared_ptr_to_u32, st_global_f32, st_global_u32, st_global_v2_u32, st_shared_v4_f32, )
from b12x._lib.live_rows import load_live_rows
from b12x.integration.cuteafd.pointwise import _mul
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from b12x.moe._shared.kernels.w4a16.ws_a8 import f32x4_to_s8x4, prmt_b32

BLOCK = 128
MAX_ROTATION = 4096
EPILOGUES = ("bf16", "f16", "a8", "a8_bias", "mix")
# ``cta_kernel`` rotates one row with at most 1024 threads of at least one quad.
CTA_MAX_FEATURES = 4096
# The largest row count of ``cta_kernel`` and ``stripe_mix_kernel``: every decode row count. Measured on an RTX PRO
# 6000 and on a GB10, ``row_kernel`` is slower or equal up to here, but for the mix at 128 rows on the GB10.
FEW_ROWS = 128
# Adjacent lanes of a ``cta_kernel`` warp that hold adjacent quads of the same blocks, by the blocks of a group
# (4 where not listed). A thread holds that many 32nds of the group's blocks: fewer lanes make more warps with
# fewer quads each, which start slower and finish sooner.
CTA_STRIPE_LANES = {4: 16}
# The same of ``stripe_mix_kernel``.
MIX_STRIPE_LANES = 8


def check_rotation(features: int, rotation: int) -> int:
    """``rotation`` when a K-wide input can rotate in blocks of it: 128, or a wide block this module runs."""
    if type(rotation) is not int or rotation < BLOCK or rotation > MAX_ROTATION or rotation & (rotation - 1) \
            or features % rotation:
        raise ValueError(f"an input rotation is a power of two in {BLOCK}..{MAX_ROTATION} that divides the "
                         f"{features} input features, not {rotation!r}")
    return rotation


def _butterfly_stages(values: list) -> list:
    """Natural-order Sylvester butterfly over a Python list of F32 values, without its scale."""
    values, width = list(values), 1
    while width < len(values):
        for i in range(len(values)):
            if not i & width:
                low, high = values[i], values[i + width]
                values[i], values[i + width] = low + high, low - high
        width *= 2
    return values


def _butterfly(values: list) -> list:
    """Natural-order Sylvester butterfly over a Python list of F32 values, scaled by ``1 / sqrt(len)``."""
    scale = 1.0 / math.sqrt(len(values))
    return [_mul(value, Float32(scale)) for value in _butterfly_stages(values)]


@cute.jit
def _lane_butterfly(value: Float32, lane: Int32, offset: cutlass.Constexpr) -> Float32:
    """One butterfly stage across the lanes ``offset`` apart: ``low + high`` in the low lane, ``low - high`` in
    the high one, as ``_butterfly`` computes them."""
    other = cute.arch.shuffle_sync_bfly(value, offset=offset)
    stage = other + value
    if (lane & Int32(offset)) != Int32(0):
        stage = other - value
    return stage


def _pack_bf16_quad(values) -> tuple:
    """Four F32 values rounded to two packed BF16 pairs."""
    return pack_f32x2_to_bfloat2_rn(values[0], values[1]), pack_f32x2_to_bfloat2_rn(values[2], values[3])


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


def _stripe_quads(x_addr, suh_addr, held: int, mix: int, lane) -> list:
    """``_mixed_quads`` for a lane that holds ``held`` adjacent blocks of the ``mix``, the lanes ``32 * held / mix``
    and more apart holding the others: the same stages in the same order, the first ones in registers and the
    rest across the lanes."""
    quads = [_signed_quad(x_addr + Int64(b * BLOCK * 2), suh_addr + Int64(b * BLOCK * 2)) for b in range(held)]
    columns = [_butterfly_stages([quad[i] for quad in quads]) for i in range(4)]
    scale = Float32(1.0 / math.sqrt(mix))
    mixed = []
    for b in range(held):
        values, offset = [column[b] for column in columns], 32 * held // mix
        while offset < 32:
            values = [_lane_butterfly(value, lane, offset) for value in values]
            offset *= 2
        mixed.append(tuple(_mul(value, scale) for value in values))
    return mixed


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
        self.a8 = epilogue in ("a8", "a8_bias")
        self.row_bias = epilogue == "a8_bias"
        self.f16 = epilogue == "f16"
        self.hadamard = epilogue != "mix"
        self.aq_off, self.asc_off, self.bias_off = a8_offsets
        self.block_scales = bool(block_scales)
        # ``cta_kernel``: while the blocks mix, a warp is a stripe of ``cta_lanes`` adjacent quads of every block of a
        # group. A thread holds one of those quads of ``chunk`` adjacent blocks; the lane's low bits pick the quad and
        # its high bits the blocks. Afterwards a warp holds ``chunk`` whole K128 blocks. Rows of the transpose are
        # ``pitch`` values apart, so the quads of a thread fall on different banks.
        self.cta_lanes = CTA_STRIPE_LANES.get(self.mix, 4)
        self.chunk = self.mix * self.cta_lanes // 32
        self.stripes = 32 // self.cta_lanes
        self.pitch = BLOCK + 16 // max(1, self.chunk)
        self.warps = self.groups * self.stripes
        # ``stripe_mix_kernel``: the same stripes, ``held`` adjacent blocks a thread.
        self.held = self.mix * MIX_STRIPE_LANES // 32
        # Whether few rows have a kernel of their own. The half-centre row bias sums over a row's blocks in one
        # warp's order, which only ``row_kernel`` has.
        self.few = self.held > 0 if not self.hadamard else (
            not self.row_bias and features <= CTA_MAX_FEATURES and 1 <= self.chunk <= 4 and self.warps <= 32)

    @cute.jit
    def launch(self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
               out_offset: Int64, rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
               live_rows_ptr: cute.Pointer | None = None, mix_out: cute.Pointer | None = None):
        """``out_offset``: bytes from ``out`` to the first rotated row. ``block_scales`` is written (with ones) only
        when the step was built for it. ``mix_out`` takes the ``"mix"`` rows of the same signs, with any other
        epilogue."""
        if cutlass.const_expr(self.few):
            if rows > Int32(FEW_ROWS):
                self._launch_rows(x, suh, out, block_scales, out_offset, rows, cta_limit, stream, live_rows_ptr,
                                  mix_out)
            elif cutlass.const_expr(self.hadamard):
                self.cta_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr, mix_out).launch(
                    grid=(min(rows, cta_limit), 1, 1), block=(self.warps * 32, 1, 1), stream=stream)
            else:
                self.stripe_mix_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                    grid=(min(rows * Int32(self.groups * 32 // MIX_STRIPE_LANES), cta_limit), 1, 1),
                    block=(32, 1, 1), stream=stream)
        else:
            self._launch_rows(x, suh, out, block_scales, out_offset, rows, cta_limit, stream, live_rows_ptr, mix_out)

    @cute.jit
    def _launch_rows(self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
                     out_offset: Int64, rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
                     live_rows_ptr: cute.Pointer | None = None, mix_out: cute.Pointer | None = None):
        self.row_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr, mix_out).launch(
            grid=(min((rows + Int32(3)) // Int32(4), cta_limit), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def _store_rotated(self, base: Int64, scales: cute.Pointer, row: Int32, kb: Int32, lane: Int32,
                       h0: Float32, h1: Float32, h2: Float32, h3: Float32):
        pack = pack_f32x2_to_f16x2 if self.f16 else pack_f32x2_to_bfloat2_rn
        st_global_v2_u32(base + (row.to(Int64) * Int64(self.k) + (kb * Int32(BLOCK) + lane * Int32(4)).to(Int64))
                         * Int64(2), pack(h0, h1), pack(h2, h3))
        if cutlass.const_expr(self.block_scales):
            ones = cute.make_tensor(scales, cute.make_layout(self.k // BLOCK))
            if row == Int32(0) and lane == Int32(0):
                ones[kb] = Float16(1.0)

    @cute.jit
    def _store_a8(self, base: Int64, rows: Int32, row: Int32, kb: Int32, lane: Int32,
                  h0: Float32, h1: Float32, h2: Float32, h3: Float32) -> Float32:
        """One block as ``FitqPrefillA8`` stores it; returns the block's share of the half-centre row bias."""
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
        stored = a_scale * Float32(2.0) if cutlass.const_expr(self.row_bias) else a_scale
        if lane == Int32(0):
            st_global_f32(base + Int64(self.asc_off)
                          + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4), stored)
        share = Float32(0.0)
        if cutlass.const_expr(self.row_bias):
            s_sum = _dp4a_s8_ones(natural, Int32(0))
            for si in cutlass.range_constexpr(5):
                s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
            share = Float32(s_sum) * a_scale
        return share

    @cute.jit
    def _row_group(self, x_base: Int64, suh_base: Int64, out_base: Int64, scales: cute.Pointer, rows: Int32,
                   row: Int32, first: Int32, lane: Int32, bias: Float32,
                   mix_out: cute.Pointer | None = None) -> Float32:
        """One warp rotates and stores one ``rotation``-wide group of a row; returns the running half-centre bias."""
        column = (first * Int32(BLOCK) + lane * Int32(4)).to(Int64)
        row_at = (row.to(Int64) * Int64(self.k) + column) * Int64(2)
        mixed = _mixed_quads(x_base + row_at, suh_base + column * Int64(2), self.mix)
        for b in cutlass.range_constexpr(self.mix):
            v0, v1, v2, v3 = mixed[b]
            if cutlass.const_expr(mix_out is not None):
                st_global_v2_u32(mix_out.toint() + row_at + Int64(b * BLOCK * 2), *_pack_bf16_quad(mixed[b]))
            if cutlass.const_expr(self.hadamard):
                v0, v1, v2, v3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
            kb = first + Int32(b)
            if cutlass.const_expr(self.a8):
                share = self._store_a8(out_base, rows, row, kb, lane, v0, v1, v2, v3)
                if cutlass.const_expr(self.row_bias):
                    bias = bias - share
            else:
                self._store_rotated(out_base, scales, row, kb, lane, v0, v1, v2, v3)
        return bias

    @cute.kernel
    def row_kernel(self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
                   out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
                   mix_out: cute.Pointer | None = None):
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
                                       lane, bias, mix_out)
                group += Int32(1)
            if cutlass.const_expr(self.row_bias):
                if lane == Int32(0):
                    st_global_f32(out_base + Int64(self.bias_off) + row.to(Int64) * Int64(4), bias)
            row += step

    def _cta_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "row": cute.struct.Align[cute.struct.MemRange[Float32, (self.k // BLOCK) * self.pitch], 16]}
        return cute.struct(Storage)

    @cute.kernel
    def cta_kernel(self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
                   out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
                   mix_out: cute.Pointer | None = None):
        """One CTA per row, in stripes; with ``mix_out`` the cross-block mix is stored on the way."""
        chunk, stripes = self.chunk, self.stripes
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        row = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)
        # While the blocks mix: the thread's column of a block, and the first of its ``chunk`` blocks.
        stripe, group = warp % Int32(stripes), warp // Int32(stripes)
        col = (stripe * Int32(self.cta_lanes) + (lane & Int32(self.cta_lanes - 1))) * Int32(4)
        first = group * Int32(self.mix) + (lane // Int32(self.cta_lanes)) * Int32(chunk)
        mix_at = (first * Int32(BLOCK) + col).to(Int64) * Int64(2)
        storage = cutlass_utils.SmemAllocator().allocate(self._cta_storage())
        staged = shared_ptr_to_u32(storage.row.data_ptr())
        x_base, suh_base, out_base = x.toint(), suh.toint(), out.toint() + out_offset
        while row < live_rows:
            row_at = row.to(Int64) * Int64(self.k * 2) + mix_at
            mixed = _stripe_quads(x_base + row_at, suh_base + mix_at, chunk, self.mix, lane)
            for i in cutlass.range_constexpr(chunk):
                if cutlass.const_expr(mix_out is not None):
                    st_global_v2_u32(mix_out.toint() + row_at + Int64(i * BLOCK * 2), *_pack_bf16_quad(mixed[i]))
                st_shared_v4_f32(staged + ((first + Int32(i)) * Int32(self.pitch) + col) * Int32(4), *mixed[i])
            # Transpose: ``chunk`` whole K128 blocks into every warp, a position quad of each per lane.
            cute.arch.sync_threads()
            for i in cutlass.range_constexpr(chunk):
                kb = group * Int32(self.mix) + stripe + Int32(i * stripes)
                h0, h1, h2, h3 = ld_shared_v4_f32(staged + (kb * Int32(self.pitch) + lane * Int32(4)) * Int32(4))
                h0, h1, h2, h3 = _w4a8_had128_quad(h0, h1, h2, h3, lane)
                if cutlass.const_expr(self.a8):
                    self._store_a8(out_base, rows, row, kb, lane, h0, h1, h2, h3)
                else:
                    self._store_rotated(out_base, block_scales, row, kb, lane, h0, h1, h2, h3)
            row += step
            # The next row's quads may not land before every thread has read this row's.
            if row < live_rows:
                cute.arch.sync_threads()

    @cute.kernel
    def stripe_mix_kernel(self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, out_offset: Int64,
                          rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        """The ``"mix"`` rows alone, one warp a stripe of every block of a group. Adjacent lanes read adjacent bytes of
        a block, so a stripe takes whole memory sectors, and a row is four warps per group on separate SMs."""
        held, stripes = self.held, 32 // MIX_STRIPE_LANES
        lane = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)
        x_base, suh_base, out_base = x.toint(), suh.toint(), out.toint() + out_offset
        while task < live_rows * Int32(self.groups * stripes):
            tile, stripe = task // Int32(stripes), task % Int32(stripes)
            col = (stripe * Int32(MIX_STRIPE_LANES) + (lane & Int32(MIX_STRIPE_LANES - 1))) * Int32(4)
            within = ((lane // Int32(MIX_STRIPE_LANES)) * Int32(held * BLOCK) + col).to(Int64) * Int64(2)
            row_at = tile.to(Int64) * Int64(self.rotation * 2) + within
            suh_at = (tile % Int32(self.groups)).to(Int64) * Int64(self.rotation * 2) + within
            mixed = _stripe_quads(x_base + row_at, suh_base + suh_at, held, self.mix, lane)
            for i in cutlass.range_constexpr(held):
                st_global_v2_u32(out_base + row_at + Int64(i * BLOCK * 2), *_pack_bf16_quad(mixed[i]))
            task += step
