"""K3 integer GQA/SWA record access for fused producers and attention tiles.

K1 owns the physical layout and all quantization math. These helpers consume
BF16-rounded values from a producer and widen directly into its consumer's
BF16 tile, without a globally materialized BF16 cache. Legacy FP8 layouts
remain owned by their existing family kernels.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32, const_expr

from b12x._lib.intrinsics import (
    ld_global_nc_u8, ld_global_nc_u32, ld_global_nc_v2_u32,
    st_global_u8, st_global_u16,
)
from .kv_int_quant import (
    GqaRecordLayout, gqa_record_layout, quantize_group64_asym, store_group64_u8_strided32,
    store_group64_u4_strided32, ld_global_nc_u16, cvt_f16_bits_to_f32,
    u8x8_asym_to_bf16x2x4, u4x8_asym_to_bf16x2x4,
)

GQA_INT_FORMATS = ("i8", "i8:i4", "i4")
SWA_INT_FORMATS = ("i8",)


def integer_record_layout(kv_heads: int, k_dim: int, v_dim: int, fmt: str,
                          *, swa: bool = False) -> GqaRecordLayout:
    """Resolve only the curated integer formats; never reinterpret legacy bytes."""
    if fmt not in (SWA_INT_FORMATS if swa else GQA_INT_FORMATS):
        raise ValueError(f"unsupported {'SWA' if swa else 'GQA'} integer format {fmt!r}")
    if k_dim not in (64, 128, 192, 256) or v_dim not in (64, 128, 192, 256):
        raise ValueError("integer GQA/SWA head dimensions must be 64, 128, 192 or 256")
    k_fmt, _, v_fmt = fmt.partition(":")
    return gqa_record_layout(kv_heads, k_dim, v_dim, k_fmt, v_fmt or k_fmt)


@cute.jit
def store_int_head_strided32(vals: cute.Tensor, record: Int64, head: Int32,
                             lane: Int32, layout: cutlass.Constexpr,
                             is_k: cutlass.Constexpr):
    """One warp owns a head; lane l holds values l + 32*j.

    Sole ownership of each head ensures packed i4 metadata never races; the
    unused high nibble for an odd number of groups is explicitly zero.
    """
    fmt = layout.k_fmt if is_k else layout.v_fmt
    groups = layout.k_groups_per_head if is_k else layout.v_groups_per_head
    payload = record + Int64(layout.k_payload_offset if is_k else layout.v_payload_offset)
    payload += Int64(head) * Int64(layout.k_head_payload_bytes if is_k else layout.v_head_payload_bytes)
    scales = record + Int64(layout.k_scales_offset if is_k else layout.v_scales_offset)
    scales += Int64(head) * Int64(2 * groups)
    zps = record + Int64(layout.k_zps_offset if is_k else layout.v_zps_offset)
    zps += Int64(head) * Int64(layout.k_zp_bytes_per_head if is_k else layout.v_zp_bytes_per_head)
    packed_zp = Int32(0)
    for g in cutlass.range_constexpr(groups):
        q0, q1, s, z = quantize_group64_asym(vals[2*g], vals[2*g+1], 255 if fmt == "i8" else 15)
        if const_expr(fmt == "i8"):
            store_group64_u8_strided32(payload + Int64(64*g), q0, q1, lane)
        else:
            store_group64_u4_strided32(payload + Int64(32*g), q0, q1, lane)
        if lane == Int32(0):
            st_global_u16(scales + Int64(2*g), s)
            if const_expr(fmt == "i8"):
                st_global_u8(zps + Int64(g), Uint8(z))
            elif const_expr(g % 2 == 0):
                packed_zp = z
                if const_expr(g == groups - 1):
                    st_global_u8(zps + Int64(g//2), Uint8(packed_zp))
            else:
                st_global_u8(zps + Int64(g//2), Uint8(packed_zp | (z << Int32(4))))


@cute.jit
def zero_record_pad(record: Int64, thread: Int32, layout: cutlass.Constexpr):
    """Zero the trailing bytes (integer planes have no inter-plane gaps)."""
    if thread < Int32(layout.pad_bytes):
        st_global_u8(record + Int64(layout.unaligned_bytes) + Int64(thread), Uint8(0))


@cute.jit
def load_int_head8(record: Int64, head: Int32, dim: Int32,
                   layout: cutlass.Constexpr, is_k: cutlass.Constexpr):
    """Eight BF16 values (4 packed words), with dim a multiple of eight.

    Negative record addresses denote masked keys; no global load is issued.
    """
    fmt = layout.k_fmt if is_k else layout.v_fmt
    groups = layout.k_groups_per_head if is_k else layout.v_groups_per_head
    payload_offset = layout.k_payload_offset if is_k else layout.v_payload_offset
    head_bytes = layout.k_head_payload_bytes if is_k else layout.v_head_payload_bytes
    scales_offset = layout.k_scales_offset if is_k else layout.v_scales_offset
    zp_stride = layout.k_zp_bytes_per_head if is_k else layout.v_zp_bytes_per_head
    zps_offset = layout.k_zps_offset if is_k else layout.v_zps_offset
    b0, b1, b2, b3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
    if record >= Int64(0):
        g = dim // Int32(64)
        payload = record + Int64(payload_offset) + Int64(head) * Int64(head_bytes)
        s = cvt_f16_bits_to_f32(ld_global_nc_u16(
            record + Int64(scales_offset) + (Int64(head) * Int64(groups) + Int64(g)) * Int64(2)))
        zp_ptr = record + Int64(zps_offset) + Int64(head) * Int64(zp_stride)
        if const_expr(fmt == "i8"):
            zp = Uint32(ld_global_nc_u8(zp_ptr + Int64(g)))
            lo, hi = ld_global_nc_v2_u32(payload + Int64(dim))
            b0, b1, b2, b3 = u8x8_asym_to_bf16x2x4(lo, hi, s, zp)
        else:
            packed = Uint32(ld_global_nc_u8(zp_ptr + Int64(g // Int32(2))))
            zp = (packed >> Uint32((g % Int32(2)) * Int32(4))) & Uint32(15)
            word = ld_global_nc_u32(payload + Int64(dim // Int32(2)))
            b0, b1, b2, b3 = u4x8_asym_to_bf16x2x4(word, s, zp)
    return b0, b1, b2, b3
