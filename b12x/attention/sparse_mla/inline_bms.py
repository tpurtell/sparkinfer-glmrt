"""Inline sealkv_i4 operands for the score-order sparse K1 tensor-core reader."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import cvt_f32_to_bf16_bits, ld_global_nc_v4_u32
from b12x.attention._shared import kv_int_quant as k1


_HEADER = k1.sealkv_i4_plane_layout(1, 512)


@cute.jit
def header_for_slot(base: Int64, stride: Int64, slot: Int32, record_bytes: cutlass.Constexpr):
    header = Int64(0)
    scale = Float32(0)
    if slot >= 0:
        header = k1.slot_to_bms_header_ptr(
            base, Int64(slot), Int64(64), stride, Int64(64 * record_bytes), Int64(_HEADER.header_bytes))
        scale = k1.cvt_f16_bits_to_f32(k1.ld_global_nc_u16(header + Int64(_HEADER.scales_offset)))
    return header, scale


@cute.jit
def pv_header_words(base: Int64, stride: Int64, slot: Int32, warp: Int32, record_bytes: cutlass.Constexpr):
    """Each lane owns one candidate and fetches only its warp's 64-channel V slice."""
    header, scale = header_for_slot(base, stride, slot, record_bytes)
    a, b, c, d = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
    e, f, g, h = a, b, c, d
    if scale != Float32(0):
        address = header + Int64(warp * Int32(32))
        a, b, c, d = ld_global_nc_v4_u32(address)
        e, f, g, h = ld_global_nc_v4_u32(address + Int64(16))
    return scale, (a, b, c, d, e, f, g, h)


@cute.jit
def pv_mean_byte(lo: Uint32, hi: Uint32, source: Int32, column: Int32):
    # The source lane owns the candidate; the receiving lane owns its output column.
    first = cute.arch.shuffle_sync(lo, source)
    second = cute.arch.shuffle_sync(hi, source)
    word = first if column < 4 else second
    return (word >> Uint32((column & Int32(3)) * Int32(8))) & Uint32(255)


@cute.jit
def pv_element_bits(code: Uint32, token_meta: Uint32, token_scale: Float32, mean_byte: Uint32, mean_scale: Float32,
               original_bits: Uint32, high: cutlass.Constexpr):
    # The open or masked lane returns the existing K1 BF16 bits untouched.
    bits = original_bits & Uint32(0xffff)
    if mean_scale != Float32(0):
        nibble = (mean_byte >> Uint32(4 if high else 0)) & Uint32(15)
        mean = k1.dequantize_sealkv_i4_scalar(Int32(nibble ^ Uint32(8)) - Int32(8), mean_scale)
        diff = Float32(Int32(code & Uint32(15)) - Int32(token_meta & Uint32(15)))
        bits = cvt_f32_to_bf16_bits(cute.math.fma(diff, token_scale, mean))
    return bits
