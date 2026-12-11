"""The i6 partial record and the reply-wire reference transform (CuteAFD RFC #573), Spark side.

A row-wide writer over restored F32 rank partials ``[rows, topk, width]`` (the
``rotated=False`` input of ``expert_partial``), one 256-thread CTA per (region row, route).
It adds two things to the transform-off writers, and leaves those writers untouched:

**The i6 record** (``i6``; CuteAFD ``cuteafd_core::i6_row``), always ``width * 6 / 8 +
width / 32 + 16`` bytes (6416 at 8192)::

    [width * 6 / 8]  codes: four 6-bit two's-complement codes per 3 bytes, the LE 24-bit word
                     c0 | c1 << 6 | c2 << 12 | c3 << 18; groups of 32 in column order
    [width / 32]     one E5M3 scale per 32 values (5-bit exponent, bias 15, 3-bit mantissa;
                     field 0 is subnormal m / 8 * 2^-14; no Inf or NaN)
    [16]             trailer: row scale F32 LE, gain F32 LE (0.0 without a reference), 8 zero bytes

- row scale ``s_row = 2^e`` with ``max|v| / s_row`` in ``[1, 2)``, biased exponent clamped to
  ``1..253``; an all-zero row stores 0.0, zero codes and zero scales;
- group scale ``sigma = round_up_e5m3((amax_g / s_row) / 31)``, at least the subnormal 2^-17;
- codes ``clamp(rne(v / (sigma * s_row)), -31, 31)``; decode ``v = c * sigma * s_row``.

**The reference transform** (``reference=True``, programs ``expert_partial_{format}_ref``):
for the route's expert ``e = expert_map[ids[row, route]]`` and its canonical BF16 direction
``q[e]`` (``[local_experts, width]``), the writer computes

1. ``g = sum_i y_i q_i`` in the canonical order: thread ``t`` of 256 sums columns
   ``t + 256 i`` (rounded multiply, rounded add), a warp butterfly with shifts 1..16, then
   warps 0..7 added in order from 0.0;
2. ``rho_i = fma(-g, q_i, y_i)``;
3. the format's record of ``rho`` (scales on ``rho``) and ``g`` as an exact F32 in the trailer:
   fp8 and i8 append 16 bytes (``g``, 12 zero bytes); nvfp4r and i6 carry ``g`` at bytes
   4..8 of their own trailer.

A route without a direction (``ids`` or ``expert_map`` out of range) passes through with
``g = 0``: its payload is the transform-off record. Rows are expected to be finite.
CuteAFD's ``cuteafd_core::reply_ref`` is the byte-exact reference.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    div_rn_f32,
    ld_global_nc_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_u32,
    st_shared_u8,
    st_shared_u16,
    st_shared_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x.attention._shared.kv_int_quant import cvt_rni_s32_f32
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.pointwise import _add, _fma, _mul, _view
from .expert_partial import (_quantize_quad_fp8, _quantize_quad_i8, _quantize_quad_nvfp4,
                             partial_row_bytes, row_scale)

REF_FORMATS = ("fp8", "i8", "nvfp4r", "i6")
# Records whose gain needs an appended 16-byte trailer (nvfp4r and i6 have their own).
APPENDED = ("fp8", "i8")
TRAILER_BYTES = 16
I6_GROUP = 32
I6_CODE_MAX = 31


def i6_row_bytes(width: int) -> int:
    if width <= 0 or width % 1024:
        raise ValueError("i6 partials require a positive H1024 width")
    return width * 6 // 8 + width // 32 + TRAILER_BYTES


def reference_row_bytes(width: int, format: str, reference: bool) -> int:
    """Bytes of one record, with (``reference``) or without the gain."""
    if format not in REF_FORMATS:
        raise ValueError(f"reference records are {'/'.join(REF_FORMATS)}, not {format}")
    if format == "i6":
        return i6_row_bytes(width)
    plain = partial_row_bytes(width, format)
    return plain + (TRAILER_BYTES if reference and format in APPENDED else 0)


def _check_combination(format, reference, family):
    """Refuse every (format, reference) pair the reply-reference programs do not implement."""
    if type(reference) is not bool:
        raise ValueError(f"{family}: reference must be a bool, not {reference!r}")
    if format not in REF_FORMATS:
        raise ValueError(f"{family}: reference-transform records are {'/'.join(REF_FORMATS)}, not {format!r}")
    if not reference and format != "i6":
        raise ValueError(f"{family}: the transform-off {format} program is not this factory's "
                         "(only i6 has a transform-off program here)")


def gain_offset(width: int, format: str) -> int:
    """Byte offset of the trailer gain in a referenced record."""
    plain = reference_row_bytes(width, format, False)
    return plain if format in APPENDED else plain - TRAILER_BYTES + 4


@dsl_user_op
def f32_bits(value, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(), [Float32(value).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;", "=r,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _ceil_s32(value, *, loc=None, ip=None):
    return Int32(llvm.inline_asm(T.i32(), [Float32(value).ir_value(loc=loc, ip=ip)],
        "cvt.rpi.s32.f32 $0, $1;", "=r,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def i6_row_scale(amax, *, loc=None, ip=None):
    """The i6 row scale (F32) of a row maximum: 2^e with amax / 2^e in [1, 2), biased
    exponent clamped to 1..253; 0.0 for a zero maximum."""
    return Float32(llvm.inline_asm(T.f32(), [Float32(amax).ir_value(loc=loc, ip=ip)], """
        { .reg .pred zero; .reg .b32 bits; .reg .s32 exponent;
          mov.b32 bits, $1;
          setp.eq.u32 zero, bits, 0;
          bfe.u32 exponent, bits, 23, 8;
          max.s32 exponent, exponent, 1;
          min.s32 exponent, exponent, 253;
          shl.b32 bits, exponent, 23;
          @zero mov.b32 bits, 0;
          mov.b32 $0, bits;
        }""", "=f,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@cute.jit
def e5m3_value(code: Uint32) -> Float32:
    """The value of an E5M3 byte (exact)."""
    exponent, mantissa = code >> Uint32(3), code & Uint32(7)
    value = u32_as_f32(((exponent + Uint32(112)) << Uint32(23)) | (mantissa << Uint32(20)))
    if exponent == Uint32(0):
        value = _mul(Float32(Int32(mantissa)), Float32(2.0 ** -17))
    return value


@cute.jit
def i6_group_scale(amax: Float32, s_row: Float32) -> Uint32:
    """The E5M3 group scale code of a group maximum under a nonzero row scale:
    the smallest code whose value is at least (amax / s_row) / 31, and at least code 1."""
    v = div_rn_f32(div_rn_f32(amax, s_row), Float32(float(I6_CODE_MAX)))
    code = Int32(0)
    if v >= Float32(2.0 ** -14):
        bits = f32_bits(v)
        fraction = bits & Uint32(0x7FFFFF)
        mantissa = Int32(fraction >> Uint32(20))
        if (fraction & Uint32(0xFFFFF)) != Uint32(0):
            mantissa = mantissa + Int32(1)
        code = ((Int32(bits >> Uint32(23)) - Int32(112)) << Int32(3)) + mantissa
    elif v > Float32(0.0):
        # Subnormal E5M3 steps of 2^-17: v * 2^17 is exact, then the ceiling.
        code = _ceil_s32(_mul(v, Float32(2.0 ** 17)))
    if code < Int32(1):
        code = Int32(1)
    if code > Int32(255):
        code = Int32(255)
    return Uint32(code)


@cute.jit
def i6_code(value: Float32, step: Float32) -> Uint32:
    """One 6-bit field: clamp(rne(value / step), -31, 31), two's complement."""
    c = cvt_rni_s32_f32(div_rn_f32(value, step))
    if c < Int32(-I6_CODE_MAX):
        c = Int32(-I6_CODE_MAX)
    if c > Int32(I6_CODE_MAX):
        c = Int32(I6_CODE_MAX)
    return Uint32(c) & Uint32(63)


@cute.jit
def i6_field_value(field: Uint32, sigma: Float32, s_row: Float32) -> Float32:
    """Decode one 6-bit field: (c * sigma) * s_row (both products exact)."""
    c = Int32(field)
    if (field & Uint32(32)) != Uint32(0):
        c = c - Int32(64)
    return _mul(_mul(Float32(c), sigma), s_row)


class ExpertPartialRef:
    """Row-wide writer: the i6 record (with or without a reference) and the referenced
    fp8/i8/nvfp4r records, over F32 partials (``rotated=False``)."""

    def __init__(self, width, topk, format, reference):
        if format not in REF_FORMATS:
            raise ValueError(f"expert_partial_ref formats are {'/'.join(REF_FORMATS)}, not {format}")
        if not reference and format != "i6":
            raise ValueError(f"the transform-off {format} record is expert_partial's")
        if width <= 0 or width % 1024 or width > 8192:
            raise ValueError("expert_partial_ref requires an H1024 width of at most 8192")
        if topk <= 0:
            raise ValueError("expert partials require positive topk")
        self.width, self.topk, self.format, self.reference = width, topk, format, reference
        self.stride = reference_row_bytes(width, format, reference)
        self.plain = reference_row_bytes(width, format, False)
        self.slabs = width // 1024
        self.max_region_rows = 0x7FFF_FFFF // topk

    def _storage(self):
        record_n = (self.stride + 15) // 16 * 16

        class Storage:
            pass

        Storage.__annotations__ = {
            "maxima": cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16],
            "totals": cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16],
            "record": cute.struct.Align[cute.struct.MemRange[Uint8, record_n], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
                 expert_map: cute.Pointer, row_map: cute.Pointer, q: cute.Pointer, out: cute.Pointer,
                 region_rows: Int32, rows: Int32, local_experts: Int32, experts: Int32,
                 stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_region_rows):
            self.kernel(fc2, ids, expert_map, row_map, q, out, rows, local_experts, experts,
                        self._storage()).launch(
                grid=(region_rows * Int32(self.topk), 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def _gain(self, fc2, qv, source_elem: Int64, q_base: Int64, thread: Int32, warp: Int32,
              lane: Int32, totals) -> Float32:
        """The canonical g = sum_i y_i q_i (identical on every thread)."""
        partial = Float32(0.0)
        for i in cutlass.range_constexpr(self.width // 256):
            col = Int64(thread + Int32(256 * i))
            partial = _add(partial, _mul(Float32(fc2[source_elem + col]), Float32(qv[q_base + col])))
        for shift in cutlass.range_constexpr(5):
            partial = _add(partial, Float32(cute.arch.shuffle_sync_bfly(partial, offset=1 << shift)))
        if lane == Int32(0):
            totals[warp] = partial
        cute.arch.sync_threads()
        total = Float32(0.0)
        for w in cutlass.range_constexpr(8):
            total = _add(total, Float32(totals[w]))
        return total

    @cute.jit
    def _row_max(self, values, warp: Int32, lane: Int32, maxima) -> Float32:
        amax = Float32(0.0)
        for k in cutlass.range_constexpr(4 * self.slabs):
            amax = cutlass.max(amax, cute.math.abs(values[k]))
        for shift in cutlass.range_constexpr(5):
            amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
        if lane == Int32(0):
            maxima[warp] = amax
        cute.arch.sync_threads()
        for w in cutlass.range_constexpr(8):
            amax = cutlass.max(amax, Float32(maxima[w]))
        return amax

    @cute.jit
    def _stage_i6(self, values, record: Int32, thread: Int32, warp: Int32, lane: Int32,
                  gain: Float32, maxima):
        s_row = i6_row_scale(self._row_max(values, warp, lane, maxima))
        for i in cutlass.range_constexpr(self.slabs):
            col = Int32(i * 1024) + thread * Int32(4)
            amax = Float32(0.0)
            for j in cutlass.range_constexpr(4):
                amax = cutlass.max(amax, cute.math.abs(values[4 * i + j]))
            for shift in cutlass.range_constexpr(3):
                amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
            word, code = Uint32(0), Uint32(0)
            if s_row > Float32(0.0):
                code = i6_group_scale(amax, s_row)
                step = _mul(e5m3_value(code), s_row)
                for j in cutlass.range_constexpr(4):
                    word = word | (i6_code(values[4 * i + j], step) << Uint32(6 * j))
            at = record + (col >> Int32(2)) * Int32(3)
            st_shared_u8(at, Uint8(word & Uint32(255)))
            st_shared_u8(at + Int32(1), Uint8((word >> Uint32(8)) & Uint32(255)))
            st_shared_u8(at + Int32(2), Uint8(word >> Uint32(16)))
            if (lane & Int32(7)) == Int32(0):
                st_shared_u8(record + Int32(self.width * 6 // 8) + (col >> Int32(5)), Uint8(code))
        if thread == Int32(0):
            st_shared_v4_u32(record + Int32(self.width * 6 // 8 + self.width // 32),
                             f32_bits(s_row), f32_bits(gain), Uint32(0), Uint32(0))

    @cute.jit
    def _stage(self, values, record: Int32, thread: Int32, warp: Int32, lane: Int32,
               gain: Float32, maxima):
        if const_expr(self.format == "i6"):
            self._stage_i6(values, record, thread, warp, lane, gain, maxima)
        elif const_expr(self.format == "fp8"):
            for i in cutlass.range_constexpr(self.slabs):
                col = Int32(i * 1024) + thread * Int32(4)
                packed, code = _quantize_quad_fp8(values[4 * i], values[4 * i + 1],
                                                  values[4 * i + 2], values[4 * i + 3])
                st_shared_u32(record + col, packed)
                if (lane & Int32(7)) == Int32(0):
                    st_shared_u8(record + Int32(self.width) + (col >> Int32(5)), Uint8(code))
            if thread == Int32(0):
                st_shared_v4_u32(record + Int32(self.plain), f32_bits(gain), Uint32(0), Uint32(0), Uint32(0))
        elif const_expr(self.format == "i8"):
            for i in cutlass.range_constexpr(self.slabs):
                col = Int32(i * 1024) + thread * Int32(4)
                packed, bits, zero = _quantize_quad_i8(values[4 * i], values[4 * i + 1],
                                                       values[4 * i + 2], values[4 * i + 3],
                                                       col >> Int32(7), lane, False)
                st_shared_u32(record + col, packed)
                bits_hi = Uint32(cute.arch.shuffle_sync_bfly(bits, offset=16))
                zp_hi = Int32(cute.arch.shuffle_sync_bfly(zero, offset=16))
                if lane == Int32(0):
                    block = col >> Int32(7)
                    st_shared_u32(record + Int32(self.width) + block * Int32(4), bits | (bits_hi << Uint32(16)))
                    st_shared_u16(record + Int32(self.width + self.width // 32) + block * Int32(2),
                                  Uint32(zero) | (Uint32(zp_hi) << Uint32(8)))
            if thread == Int32(0):
                st_shared_v4_u32(record + Int32(self.plain), f32_bits(gain), Uint32(0), Uint32(0), Uint32(0))
        else:  # nvfp4r
            bits, inverse = row_scale(self._row_max(values, warp, lane, maxima))
            for i in cutlass.range_constexpr(self.slabs):
                col = Int32(i * 1024) + thread * Int32(4)
                packed16, code = _quantize_quad_nvfp4(values[4 * i] * inverse, values[4 * i + 1] * inverse,
                                                      values[4 * i + 2] * inverse, values[4 * i + 3] * inverse)
                st_shared_u16(record + (col >> Int32(1)), packed16)
                if (lane & Int32(3)) == Int32(0):
                    st_shared_u8(record + Int32(self.width // 2) + (col >> Int32(4)), Uint8(code))
            if thread == Int32(0):
                st_shared_v4_u32(record + Int32(self.width // 2 + self.width // 16),
                                 bits, f32_bits(gain), Uint32(0), Uint32(0))

    @cute.kernel
    def kernel(self, fc2_ptr: cute.Pointer, ids_ptr: cute.Pointer, expert_map_ptr: cute.Pointer,
               row_map_ptr: cute.Pointer, q_ptr: cute.Pointer, out_ptr: cute.Pointer,
               rows: Int32, local_experts: Int32, experts: Int32, Storage: cutlass.Constexpr):
        pair = Int64(cute.arch.block_idx()[0])
        region = pair // Int64(self.topk)
        route = pair % Int64(self.topk)
        row_map = _view(row_map_ptr)
        row = Int64(row_map[region])
        # row_map is uint32: Int64() sign-extends 0xFFFFFFFF to -1, so bound both sides.
        # region/row are CTA-uniform, so all threads enter or skip the barriers together.
        if row >= Int64(0) and row < Int64(rows):
            thread = Int32(cute.arch.thread_idx()[0])
            warp, lane = thread >> Int32(5), thread & Int32(31)
            storage = cutlass.memory.SmemAllocator().allocate(Storage)
            maxima = storage.maxima.get_tensor(cute.make_layout((8,)))
            totals = storage.totals.get_tensor(cute.make_layout((8,)))
            record = shared_ptr_to_u32(storage.record.data_ptr())
            fc2 = _view(fc2_ptr)
            fc2_addr = Int64(fc2_ptr.toint())
            source_elem = (row * Int64(self.topk) + route) * Int64(self.width)

            values = cute.make_rmem_tensor((4 * self.slabs,), Float32)
            for i in cutlass.range_constexpr(self.slabs):
                col = Int64(i * 1024) + Int64(thread) * Int64(4)
                u0, u1, u2, u3 = ld_global_nc_v4_u32(fc2_addr + (source_elem + col) * Int64(4))
                values[4 * i] = u32_as_f32(u0)
                values[4 * i + 1] = u32_as_f32(u1)
                values[4 * i + 2] = u32_as_f32(u2)
                values[4 * i + 3] = u32_as_f32(u3)

            gain = Float32(0.0)
            if const_expr(self.reference):
                ids = _view(ids_ptr)
                expert_map = _view(expert_map_ptr)
                raw = Int32(ids[row * Int64(self.topk) + route])
                expert = Int32(-1)
                if raw >= Int32(0) and raw < experts:
                    expert = Int32(expert_map[Int64(raw)])
                # CTA-uniform: a route without a direction passes through (g = 0).
                if expert >= Int32(0) and expert < local_experts:
                    qv = _view(q_ptr)
                    q_base = Int64(expert) * Int64(self.width)
                    gain = self._gain(fc2, qv, source_elem, q_base, thread, warp, lane, totals)
                    # -g as a sign flip (fma(-g, q, y), as the reference): 0.0 - g would turn
                    # g = +0 into +0 and change the sign of a -0 partial.
                    negative = u32_as_f32(f32_bits(gain) ^ Uint32(0x80000000))
                    for i in cutlass.range_constexpr(self.slabs):
                        col = q_base + Int64(i * 1024) + Int64(thread) * Int64(4)
                        for j in cutlass.range_constexpr(4):
                            values[4 * i + j] = _fma(negative, Float32(qv[col + Int64(j)]), values[4 * i + j])

            self._stage(values, record, thread, warp, lane, gain, maxima)
            cute.arch.sync_threads()
            dst = Int64(out_ptr.toint()) + pair * Int64(self.stride)
            for k in cutlass.range_constexpr((self.stride // 16 + 255) // 256):
                index = thread + Int32(256 * k)
                if index < Int32(self.stride // 16):
                    w0, w1, w2, w3 = ld_shared_v4_u32(record + index * Int32(16))
                    st_global_v4_u32(dst + Int64(index) * Int64(16), w0, w1, w2, w3)


class ExpertPartialI6(ExpertPartialRef):
    """The transform-off i6 writer, with expert_partial's ABI (no direction operand)."""

    def __init__(self, width, topk):
        super().__init__(width, topk, "i6", False)

    @cute.jit
    def __call__(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
                 expert_map: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 region_rows: Int32, rows: Int32, local_experts: Int32, experts: Int32,
                 stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_region_rows):
            # ids, expert_map and q are constexpr-unused without a reference.
            self.kernel(fc2, ids, expert_map, row_map, fc2, out, rows, local_experts, experts,
                        self._storage()).launch(
                grid=(region_rows * Int32(self.topk), 1, 1), block=(256, 1, 1), stream=stream)


def compile_expert_partial_ref_aot(*, width=8192, topk=8, format, reference=True):
    """``expert_partial_{format}_ref`` (``reference``), or the transform-off ``expert_partial_i6``
    with ``expert_partial``'s ABI. Any other combination is refused: the transform-off
    fp8/i8/nvfp4r writers are ``expert_partial``'s."""
    _check_combination(format, reference, "expert_partial")
    op = ExpertPartialRef(width, topk, format, reference) if reference else ExpertPartialI6(width, topk)

    def _validate_scalars(scalars):
        if int(scalars[0]) > op.max_region_rows:
            raise ValueError(f"expert_partial_{format}: grid.x overflow (region_rows={int(scalars[0])} * topk={topk})")

    name = f"expert_partial_{format}" + ("_ref" if reference else "")
    return compile_program(op, name=name,
        operands=(Operand("fc2", torch.float32, f"[rows,{topk},{width}]"),
                  Operand("svh", torch.float16, f"[local_experts,{width}]", note="unused (rotated=False)"),
                  Operand("ids", torch.int32, f"[rows,{topk}]", align=4),
                  Operand("expert_map", torch.int32, "[experts]", align=4),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  *((Operand("q", torch.bfloat16, f"[local_experts,{width}]",
                             note="canonical BF16 direction per local expert"),) if reference else ()),
                  Operand("out", torch.uint8, f"[region_rows,{topk},{op.stride}]", "out")),
        scalars=tuple(Scalar(n) for n in ("region_rows", "rows", "local_experts", "experts")),
        key=(width, topk, format, reference),
        geometry=dict(width=width, topk=topk, format=format, rotated=False, reference=reference,
                      row_bytes=op.stride, gain_offset=gain_offset(width, format) if reference else None),
        validate_scalars=_validate_scalars)
