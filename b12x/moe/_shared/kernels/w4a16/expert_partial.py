"""Unweighted EXL3 TP replies, compacted by a request-stable region row map.

The existing weighted-sum kernel is not changed. This epilogue replaces it
only when a worker selects per-route partial replies.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (cvt_f32_to_e4m3, cvt_e4m3_to_f32_via_f16,
                                 div_rn_f32)
from b12x.attention._shared.kv_int_quant import (compute_asym_scale_zp, fmax_f32, fmin_f32,
                                                 quantize_value_u_asym, sanitize_f32_for_kv_quant)
from b12x.attention._shared.rht128 import rht128_hash_multipliers, rht128_warp_forward
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.pointwise import _view
from .kernel import W4A16TopKSumKernel


FORMATS = ("bf16", "nvfp4", "fp8", "nvfp4r", "i8", "i8r")

# "nvfp4r": the row-scaled NVFP4 record, for partials that are normalized after
# the reply (per-expert RMS norm), where a row may be arbitrarily small.
#
#   [width/2]   E2M1 values, two per byte, low nibble first
#   [width/16]  one E4M3 scale per 16 values
#   [16]        the row scale as little-endian F32, then 12 zero bytes
#
# value = E2M1 * E4M3 scale * row scale. The plain record has no row scale: E4M3
# has full 3-bit mantissas only down to 2^-6 and nothing below 2^-9, so a block
# whose largest value is under 6 * 2^-6 (0.094) gets a coarse scale and one
# under 6 * 2^-9 (0.012) is crushed.
#
# The row scale is the power of two 2^(e - 10), where 2^e <= row maximum <
# 2^(e + 1): the row divided by it peaks in [1024, 2048), so every block scale is
# at most 352 (E4M3 reaches 448) and keeps a full mantissa down to 2^-13.4 of
# the row maximum. The biased exponent is clamped to 1..253, so the scale and its reciprocal are
# normal F32 numbers; an all-zero row stores 0.0, which makes an all-zero record
# decode to zeros. Scaling by a power of two is exact, so the only rounding is
# NVFP4's own: the relative error of a row does not depend on its magnitude.
# Ceiling: a row maximum in about [3.35e38, FLT_MAX] rounds up past F32's top
# and decodes to +-Inf (3.3e38 still decodes finite); activations never get there.
ROW_SCALE_BYTES = 16

# "i8": the integer record, K1 v1 asymmetric per-64 "i8" groups
# (attention/_shared/kv_int_quant.py):
#
#   [width]      u8 codes
#   [width/32]   one FP16 scale per 64 values, little-endian
#   [width/64]   one u8 zero point per 64 values
#
# value = (code - zero point) * scale.
#
# "i8r": the same record of the row rotated by RHT_128 a 128-column block at a
# time (attention/_shared/rht128.py, table-free signs). The reader sums the
# ranks in the rotated basis and applies the inverse rotation once per row,
# before any per-column weight; an RMS over the row is the same in either basis.
INTEGER_FORMATS = ("i8", "i8r")


def partial_row_bytes(width, format):
    if width <= 0 or width % 128 or format not in FORMATS:
        raise ValueError("expert partials require a positive H128 width and bf16/nvfp4/fp8/nvfp4r/i8/i8r")
    if format == "nvfp4r" and width % 1024:
        raise ValueError("row-scaled NVFP4 partials require an H1024 width")
    if format in INTEGER_FORMATS and width % 1024:
        raise ValueError("i8 partials require an H1024 width")
    stride = {"bf16": width * 2, "nvfp4": width // 2 + width // 16,
              "fp8": width + width // 32,
              "nvfp4r": width // 2 + width // 16 + ROW_SCALE_BYTES,
              "i8": width + width // 32 + width // 64,
              "i8r": width + width // 32 + width // 64}[format]
    if stride % 16:
        raise ValueError(f"expert partial {format} width {width} has a non-16-byte-aligned record ({stride} bytes)")
    return stride


@dsl_user_op
def _fp4_pair(lo, hi, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(),
        [Float32(lo).ir_value(), Float32(hi).ir_value()],
        "{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v, $2, $1; cvt.u32.u8 $0, v; }",
        "=r,f,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def fp8_scale(amax, *, loc=None, ip=None):
    # Compare amax's significand to 448 / 256 exactly. Division/log2 can
    # underflow or round across a power-of-two boundary before the ceil.
    result = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.i32()]),
        [Float32(amax).ir_value()], """
        { .reg .pred tiny, above; .reg .f32 x; .reg .b32 bits, mant;
          .reg .s32 exponent, adjust;
          mov.f32 x, $2;
          setp.lt.f32 tiny, x, 0f00800000;
          @tiny mul.rn.f32 x, x, 0f4B800000;
          selp.s32 adjust, 24, 0, tiny;
          mov.b32 bits, x;
          bfe.u32 exponent, bits, 23, 8;
          sub.s32 exponent, exponent, 135;
          sub.s32 exponent, exponent, adjust;
          and.b32 mant, bits, 8388607;
          setp.gt.u32 above, mant, 6291456;
          @above add.s32 exponent, exponent, 1;
          max.s32 exponent, exponent, -127;
          min.s32 exponent, exponent, 127;
          add.s32 $1, exponent, 127;
          shl.b32 bits, $1, 23;
          setp.eq.u32 tiny, $1, 0;
          @tiny mov.b32 bits, 4194304;
          mov.b32 $0, bits;
        }""", "=f,=r,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT)
    return (Float32(llvm.extractvalue(T.f32(), result, [0])),
            Uint32(llvm.extractvalue(T.i32(), result, [1])))


@dsl_user_op
def row_scale(amax, *, loc=None, ip=None):
    """The row scale of the "nvfp4r" record for a row maximum: (F32 bits, reciprocal).

    2^(e - 10) for 2^e <= amax < 2^(e + 1), biased exponent clamped to 1..253;
    (0, 0.0) for a zero maximum. Multiplying a row by the reciprocal is exact.
    """
    result = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(amax).ir_value()], """
        { .reg .pred zero; .reg .b32 bits, inverse; .reg .s32 exponent;
          mov.b32 bits, $2;
          setp.eq.u32 zero, bits, 0;
          bfe.u32 exponent, bits, 23, 8;
          sub.s32 exponent, exponent, 10;
          max.s32 exponent, exponent, 1;
          min.s32 exponent, exponent, 253;
          shl.b32 bits, exponent, 23;
          sub.s32 exponent, 254, exponent;
          shl.b32 inverse, exponent, 23;
          @zero mov.b32 bits, 0;
          @zero mov.b32 inverse, 0;
          mov.b32 $0, bits;
          mov.b32 $1, inverse;
        }""", "=r,=f,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT)
    return (Uint32(llvm.extractvalue(T.i32(), result, [0])),
            Float32(llvm.extractvalue(T.f32(), result, [1])))


@cute.jit
def decode_fp4(code: Uint32):
    magnitude = code & Uint32(7)
    value = Float32(0.0)
    for i in cutlass.range_constexpr(8):
        if magnitude == Uint32(i):
            value = Float32((0.0, .5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)[i])
    if (code & Uint32(8)) != Uint32(0):
        value = -value
    return value


class PartialWriter:
    """Store four consecutive columns per lane. Eight lanes own one K32 group."""

    def __init__(self, width, format):
        self.width, self.format = width, format
        self.stride = partial_row_bytes(width, format)

    @cute.jit
    def store_integer(self, values, out, pair, col, lane):
        """The "i8" / "i8r" record of one warp-owned 128-column block: lane l holds columns
        col .. col + 3 = 4 l .. 4 l + 3 of the block (RHT layout "contig4")."""
        base = pair * Int64(self.stride)
        if cutlass.const_expr(self.format == "i8r"):
            m = cute.make_rmem_tensor((4,), Float32)
            rht128_hash_multipliers(m, Int32(col // Int64(128)), lane, "contig4")
            rht128_warp_forward(values, m, lane)
        # Lanes 0..15 hold the block's first group of 64, lanes 16..31 the second.
        lo, hi = Float32(0.0), Float32(0.0)
        for j in cutlass.range_constexpr(4):
            values[j] = sanitize_f32_for_kv_quant(values[j])
            lo, hi = fmin_f32(lo, values[j]), fmax_f32(hi, values[j])
        for shift in cutlass.range_constexpr(4):
            lo = fmin_f32(lo, Float32(cute.arch.shuffle_sync_bfly(lo, offset=1 << shift)))
            hi = fmax_f32(hi, Float32(cute.arch.shuffle_sync_bfly(hi, offset=1 << shift)))
        bits, scale, zero = compute_asym_scale_zp(lo, hi, 255)
        for j in cutlass.range_constexpr(4):
            code = Int32(0)
            if scale > Float32(0.0):
                code = quantize_value_u_asym(values[j], scale, zero, 255)
            out[base + col + Int64(j)] = Uint8(code & Int32(0xFF))
        if lane % Int32(16) == Int32(0):
            group = col // Int64(64)
            out[base + Int64(self.width) + group * Int64(2)] = Uint8(bits & Uint32(0xFF))
            out[base + Int64(self.width) + group * Int64(2) + Int64(1)] = Uint8(bits >> Uint32(8))
            out[base + Int64(self.width + self.width // 32) + group] = Uint8(zero & Int32(0xFF))

    @cute.jit
    def store(self, values, out, pair, col, lane, mask=0xFFFFFFFF):
        base = pair * Int64(self.stride)
        if cutlass.const_expr(self.format in INTEGER_FORMATS):
            raise ValueError("an integer record is stored a whole 128-column block at a time (store_integer)")
        if cutlass.const_expr(self.format == "bf16"):
            base = pair * Int64(self.width)
            for j in cutlass.range_constexpr(4):
                out[base + col + Int64(j)] = BFloat16(values[j])
        else:
            amax = Float32(0.0)
            for j in cutlass.range_constexpr(4):
                amax = cutlass.max(amax, cute.math.abs(values[j]))
            for shift in cutlass.range_constexpr(3 if self.format == "fp8" else 2):
                amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift, mask=mask))
            scale, code = Float32(1.0), Uint32(0)
            # A row-scaled record stores its blocks as plain NVFP4; the caller has
            # already multiplied the values by the reciprocal row scale.
            if cutlass.const_expr(self.format != "fp8"):
                if amax > Float32(0.0):
                    code = cvt_f32_to_e4m3(div_rn_f32(amax, Float32(6.0)))
                    scale = cvt_e4m3_to_f32_via_f16(code)
                    if scale < Float32(2.0 ** -9):
                        scale, code = Float32(2.0 ** -9), Uint32(1)
                for j in cutlass.range_constexpr(2):
                    packed = _fp4_pair(div_rn_f32(values[j * 2], scale),
                                       div_rn_f32(values[j * 2 + 1], scale))
                    if amax == Float32(0.0):
                        packed = Uint32(0)
                    out[base + col // Int64(2) + Int64(j)] = Uint8(packed)
                if lane % Int32(4) == Int32(0):
                    out[base + Int64(self.width // 2) + col // Int64(16)] = Uint8(code)
            else:
                if amax > Float32(0.0):
                    scale, code = fp8_scale(amax)
                for j in cutlass.range_constexpr(4):
                    value = cvt_f32_to_e4m3(div_rn_f32(values[j], scale))
                    if amax == Float32(0.0):
                        value = Uint32(0)
                    out[base + col + Int64(j)] = Uint8(value)
                if lane % Int32(8) == Int32(0):
                    out[base + Int64(self.width) + col // Int64(32)] = Uint8(code)


class ExpertPartial(PartialWriter):
    def __init__(self, width, topk, format, rotated=True):
        super().__init__(width, format)
        self.topk, self.rotated = topk, rotated
        self.hadamard = W4A16TopKSumKernel(topk=topk, hidden_size=width,
            element_dtype="fp16", full_rotation=True, num_experts=1)

    @cute.jit
    def __call__(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
                 expert_map: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 region_rows: Int32, rows: Int32, local_experts: Int32, experts: Int32,
                 stream: cuda.CUstream):
        if region_rows > Int32(0):
            if cutlass.const_expr(self.format == "nvfp4r"):
                self.row_kernel(fc2, svh, ids, expert_map, row_map, out, rows, local_experts, experts).launch(
                    grid=(region_rows, self.topk, 1), block=(256, 1, 1), stream=stream)
            else:
                self.kernel(fc2, svh, ids, expert_map, row_map, out, rows, local_experts, experts).launch(
                    grid=(region_rows, self.topk, self.width // 128), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def row_kernel(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
                   expert_map: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                   rows: Int32, local_experts: Int32, experts: Int32):
        """One block per record: the row maximum sets the row scale before any block is stored.

        Warp w owns the 128-column slabs w, w + 8, ...; a thread keeps its four columns of each
        slab in registers between the maximum and the store, so the source is read once.
        """
        fc2, svh, ids, expert_map, row_map, out = (_view(p) for p in (fc2, svh, ids, expert_map, row_map, out))
        region, route, _ = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        warp, lane = thread // Int32(32), thread % Int32(32)
        slabs = self.width // 1024
        row = Int64(row_map[Int64(region)])
        maxima = cutlass.memory.SmemAllocator().allocate_tensor(Float32, cute.make_layout((8,)))
        values = cute.make_rmem_tensor((4 * slabs,), Float32)
        values.fill(0.0)
        # row_map is uint32: Int64() sign-extends 0xFFFFFFFF to -1, so bound both sides.
        if row >= Int64(0) and row < Int64(rows):
            source = (row * Int64(self.topk) + Int64(route)) * Int64(self.width)
            expert = Int32(0)
            if cutlass.const_expr(self.rotated):
                raw = Int32(ids[row * Int64(self.topk) + Int64(route)])
                expert = Int32(-1)
                if raw >= Int32(0) and raw < experts:
                    expert = Int32(expert_map[Int64(raw)])
            amax = Float32(0.0)
            for i in cutlass.range_constexpr(slabs):
                col = (Int64(warp) + Int64(8 * i)) * Int64(128) + Int64(lane) * Int64(4)
                if cutlass.const_expr(self.rotated):
                    if expert >= Int32(0) and expert < local_experts:
                        v0, v1, v2, v3 = self.hadamard._had128_quad(
                            Float32(fc2[source + col]), Float32(fc2[source + col + Int64(1)]),
                            Float32(fc2[source + col + Int64(2)]), Float32(fc2[source + col + Int64(3)]), lane)
                        quad = (v0, v1, v2, v3)
                        for j in cutlass.range_constexpr(4):
                            values[4 * i + j] = quad[j] * Float32(
                                svh[Int64(expert) * Int64(self.width) + col + Int64(j)])
                else:
                    for j in cutlass.range_constexpr(4):
                        values[4 * i + j] = Float32(fc2[source + col + Int64(j)])
                for j in cutlass.range_constexpr(4):
                    amax = cutlass.max(amax, cute.math.abs(values[4 * i + j]))
            for shift in cutlass.range_constexpr(5):
                amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
            if lane == Int32(0):
                maxima[warp] = amax
            cute.arch.sync_threads()
            for w in cutlass.range_constexpr(8):
                amax = cutlass.max(amax, Float32(maxima[w]))
            bits, inverse = row_scale(amax)
            pair = Int64(region) * Int64(self.topk) + Int64(route)
            if thread < Int32(ROW_SCALE_BYTES):
                byte = Uint32(0)
                if thread < Int32(4):
                    byte = (bits >> (Uint32(thread) * Uint32(8))) & Uint32(255)
                out[pair * Int64(self.stride) + Int64(self.width // 2 + self.width // 16) + Int64(thread)] = Uint8(byte)
            quad = cute.make_rmem_tensor((4,), Float32)
            for i in cutlass.range_constexpr(slabs):
                col = (Int64(warp) + Int64(8 * i)) * Int64(128) + Int64(lane) * Int64(4)
                for j in cutlass.range_constexpr(4):
                    quad[j] = values[4 * i + j] * inverse
                self.store(quad, out, pair, col, lane)

    @cute.kernel
    def kernel(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
               expert_map: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
               rows: Int32, local_experts: Int32, experts: Int32):
        fc2, svh, ids, expert_map, row_map, out = (_view(p) for p in (fc2, svh, ids, expert_map, row_map, out))
        region, route, slab = cute.arch.block_idx()
        lane = Int32(cute.arch.thread_idx()[0])
        row = Int64(row_map[Int64(region)])
        col = Int64(slab) * Int64(128) + Int64(lane) * Int64(4)
        values = cute.make_rmem_tensor((4,), Float32)
        values.fill(0.0)
        # row_map is uint32: Int64() sign-extends 0xFFFFFFFF to -1, so bound both sides.
        if row >= Int64(0) and row < Int64(rows):
            if cutlass.const_expr(self.rotated):
                raw = Int32(ids[row * Int64(self.topk) + Int64(route)])
                expert = Int32(-1)
                if raw >= Int32(0) and raw < experts:
                    expert = Int32(expert_map[Int64(raw)])
                if expert >= Int32(0) and expert < local_experts:
                    base = (row * Int64(self.topk) + Int64(route)) * Int64(self.width) + col
                    v0, v1, v2, v3 = self.hadamard._had128_quad(
                        Float32(fc2[base]), Float32(fc2[base + Int64(1)]),
                        Float32(fc2[base + Int64(2)]), Float32(fc2[base + Int64(3)]), lane)
                    values[0], values[1], values[2], values[3] = v0, v1, v2, v3
                    for j in cutlass.range_constexpr(4):
                        values[j] = values[j] * Float32(svh[Int64(expert) * Int64(self.width) + col + Int64(j)])
            else:
                for j in cutlass.range_constexpr(4):
                    values[j] = Float32(fc2[(row * Int64(self.topk) + Int64(route)) * Int64(self.width) + col + Int64(j)])
            if cutlass.const_expr(self.format in INTEGER_FORMATS):
                self.store_integer(values, out, Int64(region) * Int64(self.topk) + Int64(route), col, lane)
            else:
                self.store(values, out, Int64(region) * Int64(self.topk) + Int64(route), col, lane)


def compile_expert_partial_aot(*, width=4096, topk=8, format, rotated=True):
    stride = partial_row_bytes(width, format)
    if topk <= 0:
        raise ValueError("expert partials require positive topk")
    return compile_program(ExpertPartial(width, topk, format, rotated), name=f"expert_partial_{format}",
        operands=(Operand("fc2", torch.float16 if rotated else torch.float32, f"[rows,{topk},{width}]"),
                  Operand("svh", torch.float16, f"[local_experts,{width}]"),
                  Operand("ids", torch.int32, f"[rows,{topk}]", align=4),
                  Operand("expert_map", torch.int32, "[experts]", align=4),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  Operand("out", torch.bfloat16 if format == "bf16" else torch.uint8,
                          f"[region_rows,{topk},{width if format == 'bf16' else stride}]", "out")),
        scalars=tuple(Scalar(n) for n in ("region_rows", "rows", "local_experts", "experts")),
        key=(width, topk, format, rotated),
        geometry=dict(width=width, topk=topk, format=format, rotated=rotated, row_bytes=stride))
