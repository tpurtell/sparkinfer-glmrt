"""K3 integer GQA/SWA record access for fused producers and attention tiles.

K1 owns the physical layout and all quantization math. These helpers consume
BF16-rounded values from a producer and widen directly into its consumer's
BF16 tile, without a globally materialized BF16 cache. Legacy FP8 layouts
remain owned by their existing family kernels.
"""
from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib.intrinsics import (
    ld_global_nc_u8, ld_global_nc_u32, ld_global_nc_v2_u32,
    st_global_u8, st_global_u16, st_global_u32, st_global_v4_u32,
)
from .kv_int_quant import (
    BmsPageLayout, GqaRecordLayout, KV_BMS_SEAL_ROWS, SealkvI4GqaHeaderLayout,
    SealkvI4PlaneLayout, gqa_bms_page_layout, gqa_record_layout, is_bms_fmt,
    quantize_group64_asym, sealkv_i4_gqa_header_layout, sealkv_i4_plane_layout,
    store_group64_u8_strided32, store_group64_u4_strided32, ld_global_nc_u16,
    cvt_f16_bits_to_f32, ld_shared_u8_zext, ld_shared_u16_zext, zp_to_magic_f32,
    u8_zp_to_neg_bf16x2, u8x8_asym_to_bf16x2x4, u4x8_asym_to_bf16x2x4,
    u4x8_asym_fma_mu_to_bf16x2x4, zero_bms_page_headers,
)

GQA_INT_FORMATS = ("i8", "i8:i4", "i4")
GQA_BMS_FORMATS = ("i8:i4m", "i4m")
GQA_ALL_INT_FORMATS = (*GQA_INT_FORMATS, *GQA_BMS_FORMATS)
SWA_INT_FORMATS = ("i8",)


def integer_record_layout(kv_heads: int, k_dim: int, v_dim: int, fmt: str,
                          *, swa: bool = False) -> GqaRecordLayout:
    """Resolve only the curated integer formats; never reinterpret legacy bytes."""
    if fmt not in (SWA_INT_FORMATS if swa else GQA_ALL_INT_FORMATS):
        raise ValueError(f"unsupported {'SWA' if swa else 'GQA'} integer format {fmt!r}")
    if k_dim not in (64, 128, 192, 256) or v_dim not in (64, 128, 192, 256):
        raise ValueError("integer GQA/SWA head dimensions must be 64, 128, 192 or 256")
    k_fmt, _, v_fmt = fmt.partition(":")
    return gqa_record_layout(kv_heads, k_dim, v_dim, k_fmt, v_fmt or k_fmt)


def integer_page_layout(kv_heads: int, k_dim: int, v_dim: int, fmt: str,
                        *, page_rows: int = KV_BMS_SEAL_ROWS,
                        swa: bool = False) -> BmsPageLayout:
    """Resolve 16 B-aligned page layout (plain K1 stride or BMS ``64*R + 4*H`` stride)."""
    rec = integer_record_layout(kv_heads, k_dim, v_dim, fmt, swa=swa)
    return gqa_bms_page_layout(rec, page_rows=page_rows)


def integer_bms_channels(layout: GqaRecordLayout) -> int:
    """Number of BF16 open-page staging channels per token per layer for ``layout``."""
    channels = 0
    if is_bms_fmt(layout.k_fmt):
        channels += layout.kv_heads * layout.k_dim
    if layout.v_dim > 0 and is_bms_fmt(layout.v_fmt):
        channels += layout.kv_heads * layout.v_dim
    return channels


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


@cute.jit
def load_int_head8_bms(
    record: Int64,
    header_record: Int64,
    head: Int32,
    dim: Int32,
    layout: cutlass.Constexpr,
    hdr_layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
):
    """Eight BF16 values (4 packed words) from a K1+BMS ``sealkv_i4`` record (open or sealed)."""
    fmt = layout.k_fmt if is_k else layout.v_fmt
    if const_expr(not is_bms_fmt(fmt)):
        return load_int_head8(record, head, dim, layout, is_k)
    groups = layout.k_groups_per_head if is_k else layout.v_groups_per_head
    payload_offset = layout.k_payload_offset if is_k else layout.v_payload_offset
    head_bytes = layout.k_head_payload_bytes if is_k else layout.v_head_payload_bytes
    scales_offset = layout.k_scales_offset if is_k else layout.v_scales_offset
    zp_stride = layout.k_zp_bytes_per_head if is_k else layout.v_zp_bytes_per_head
    zps_offset = layout.k_zps_offset if is_k else layout.v_zps_offset
    hdr_plane = hdr_layout.k_plane if is_k else hdr_layout.v_plane
    hdr_plane_off = hdr_layout.k_header_offset if is_k else hdr_layout.v_header_offset
    b0, b1, b2, b3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
    if record >= Int64(0):
        g = dim // Int32(64)
        payload = record + Int64(payload_offset) + Int64(head) * Int64(head_bytes)
        s = cvt_f16_bits_to_f32(ld_global_nc_u16(
            record + Int64(scales_offset) + (Int64(head) * Int64(groups) + Int64(g)) * Int64(2)))
        zp_ptr = record + Int64(zps_offset) + Int64(head) * Int64(zp_stride)
        packed = Uint32(ld_global_nc_u8(zp_ptr + Int64(g // Int32(2))))
        zp = (packed >> Uint32((g % Int32(2)) * Int32(4))) & Uint32(15)
        word = ld_global_nc_u32(payload + Int64(dim // Int32(2)))
        hdr_ptr = header_record + Int64(hdr_plane_off)
        mu_word = ld_global_nc_u32(
            hdr_ptr + Int64(head) * Int64(hdr_plane.head_payload_bytes) + Int64(dim // Int32(2))
        )
        mu_scale = cvt_f16_bits_to_f32(
            ld_global_nc_u16(hdr_ptr + Int64(hdr_plane.scales_offset) + Int64(head) * Int64(2))
        )
        b0, b1, b2, b3 = u4x8_asym_fma_mu_to_bf16x2x4(word, s, zp, mu_word, mu_scale)
    return b0, b1, b2, b3


@cute.jit
def zero_gqa_bms_page_headers_on_row0(
    cache_base: Int64,
    slot: Int64,
    page_size: Int64,
    page_stride_bytes: Int64,
    record_bytes: cutlass.Constexpr,
    header_bytes: cutlass.Constexpr,
    tid: Int32,
    num_threads: cutlass.Constexpr,
):
    """Zero all BMS headers of ``slot``'s page whenever ``slot % page_size == 0`` (RFC C4)."""
    if const_expr(header_bytes > 0):
        page_id = slot // page_size
        in_page = slot - page_id * page_size
        if in_page == Int64(0):
            hdr_base = cache_base + page_id * page_stride_bytes + page_size * Int64(record_bytes)
            total_vecs = (page_size >> Int64(4)) * Int64(header_bytes // 16)
            vec = tid.to(Int64)
            step = Int64(num_threads)
            while vec < total_vecs:
                st_global_v4_u32(
                    hdr_base + vec * Int64(16),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                vec = vec + step


@cute.jit
def stage_sealkv_i4_head_async(
    header_plane_ptr: Int64,
    fallback_ptr: Int64,
    kv_head: Int32,
    s_hdr_payload_addr: Int32,
    s_hdr_scale_addr: Int32,
    plane_layout: cutlass.Constexpr,
    lane: Int32,
):
    """Warp-cooperative ``cp.async`` staging of one ``sealkv_i4`` head (nibbles + 4B-aligned scale)."""
    head_bytes: cutlass.Constexpr = plane_layout.head_payload_bytes
    vecs: cutlass.Constexpr = head_bytes // 16
    valid = header_plane_ptr >= Int64(0)
    safe_hdr = cutlass.select_(valid, header_plane_ptr, fallback_ptr)
    if lane < Int32(vecs):
        src = safe_hdr + Int64(kv_head) * Int64(head_bytes) + Int64(lane) * Int64(16)
        cp_async_load_128b_zfill(
            s_hdr_payload_addr + lane * Int32(16),
            src,
            cutlass.select_(valid, Int32(16), Int32(0)),
        )
    if lane == Int32(vecs):
        s_ptr = safe_hdr + Int64(plane_layout.scales_offset) + Int64(kv_head) * Int64(2)
        s_aligned = s_ptr & ~Int64(3)
        cp_async_load_32b_zfill(
            s_hdr_scale_addr,
            s_aligned,
            cutlass.select_(valid, Int32(4), Int32(0)),
        )


@cute.jit
def load_staged_sealkv_i4_scale(
    s_hdr_scale_addr: Int32,
    kv_head: Int32,
    plane_layout: cutlass.Constexpr,
) -> Float32:
    """Read FP16->FP32 ``mu_scale`` from the 4B-aligned word staged by :func:`stage_sealkv_i4_head_async`."""
    s_shift = (Int32(plane_layout.scales_offset) + kv_head * Int32(2)) & Int32(3)
    return cvt_f16_bits_to_f32(ld_shared_u16_zext(s_hdr_scale_addr + s_shift))


@dsl_user_op
def cp_async_load_32b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """4-byte ``cp.async.ca`` copy with zero-fill past ``src_bytes``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_load_64b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """8-byte ``cp.async.ca`` copy with zero-fill past ``src_bytes``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 8, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_load_128b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """16-byte ``cp.async.cg.L2::128B`` copy with zero-fill past ``src_bytes``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def stage_int_head_meta_async(
    record: Int64,
    fallback_ptr: Int64,
    kv_head: Int32,
    s_meta_addr: Int32,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
    meta_bytes: cutlass.Constexpr = 16,
):
    """Stage per-head FP16 scales + packed ZPs via 4B ``cp.async`` into an 8B or 16B ``s_meta`` slot.

    ``s_meta_addr`` is 8B/16B-aligned:
      When ``meta_bytes == 16``:
        bytes ``[0..8)``  hold 1 or 2 4B-aligned global words covering ``scales``;
        bytes ``[8..16)`` hold 1 or 2 4B-aligned global words covering ``zps``.
      When ``meta_bytes == 8`` (valid when ``groups <= 2``):
        bytes ``[0..4)`` hold 1 4B-aligned word covering ``scales``;
        bytes ``[4..8)`` hold 1 4B-aligned word covering ``zps``.
    Since ``record_bytes`` is a multiple of 16, ``align_up(field_end, 4)`` never
    crosses the token record boundary.
    """
    groups = layout.k_groups_per_head if is_k else layout.v_groups_per_head
    scales_offset = layout.k_scales_offset if is_k else layout.v_scales_offset
    zps_offset = layout.k_zps_offset if is_k else layout.v_zps_offset
    zp_stride = layout.k_zp_bytes_per_head if is_k else layout.v_zp_bytes_per_head
    scale_bytes: cutlass.Constexpr = 2 * groups
    zp_slot_off: cutlass.Constexpr = 4 if meta_bytes == 8 else 8

    s_align: cutlass.Constexpr = math.gcd(scales_offset, scale_bytes, 4)
    z_align: cutlass.Constexpr = math.gcd(zps_offset, zp_stride, 4)

    valid = record >= Int64(0)
    safe_rec = cutlass.select_(valid, record, fallback_ptr)
    src_b = cutlass.select_(valid, Int32(4), Int32(0))

    s_ptr = safe_rec + Int64(scales_offset) + Int64(kv_head) * Int64(scale_bytes)
    s_aligned = s_ptr & ~Int64(3)
    cp_async_load_32b_zfill(s_meta_addr, s_aligned, src_b)
    if const_expr(meta_bytes == 16 and scale_bytes > 4):
        cp_async_load_32b_zfill(s_meta_addr + Int32(4), s_aligned + Int64(4), src_b)
    elif const_expr(meta_bytes == 16 and scale_bytes > s_align):
        if ((Int32(s_ptr) & Int32(3)) + Int32(scale_bytes)) > Int32(4):
            cp_async_load_32b_zfill(s_meta_addr + Int32(4), s_aligned + Int64(4), src_b)

    z_ptr = safe_rec + Int64(zps_offset) + Int64(kv_head) * Int64(zp_stride)
    z_aligned = z_ptr & ~Int64(3)
    cp_async_load_32b_zfill(s_meta_addr + Int32(zp_slot_off), z_aligned, src_b)
    if const_expr(meta_bytes == 16 and zp_stride > 4):
        cp_async_load_32b_zfill(s_meta_addr + Int32(12), z_aligned + Int64(4), src_b)
    elif const_expr(meta_bytes == 16 and zp_stride > z_align):
        if ((Int32(z_ptr) & Int32(3)) + Int32(zp_stride)) > Int32(4):
            cp_async_load_32b_zfill(s_meta_addr + Int32(12), z_aligned + Int64(4), src_b)


@cute.jit
def load_staged_int_group_zp(
    s_meta_addr: Int32,
    kv_head: Int32,
    group_idx,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
    meta_bytes: cutlass.Constexpr = 16,
) -> Uint32:
    """Read only integer ``zp`` from 8B/16B ``s_meta`` staged by ``stage_int_head_meta_async``."""
    fmt = layout.k_fmt if is_k else layout.v_fmt
    zps_offset = layout.k_zps_offset if is_k else layout.v_zps_offset
    zp_stride = layout.k_zp_bytes_per_head if is_k else layout.v_zp_bytes_per_head
    zp_slot_off: cutlass.Constexpr = 4 if meta_bytes == 8 else 8
    z_shift = (
        Int32(0)
        if const_expr(zps_offset % 4 == 0 and zp_stride % 4 == 0)
        else ((Int32(zps_offset) + kv_head * Int32(zp_stride)) & Int32(3))
    )
    if const_expr(fmt == "i8"):
        zp = ld_shared_u8_zext(s_meta_addr + Int32(zp_slot_off) + z_shift + Int32(group_idx))
    else:
        packed = ld_shared_u8_zext(
            s_meta_addr + Int32(zp_slot_off) + z_shift + (Int32(group_idx) >> Int32(1))
        )
        zp = (packed >> Uint32((Int32(group_idx) & Int32(1)) * Int32(4))) & Uint32(15)
    return zp


@cute.jit
def load_staged_int_group_scale_zp(
    s_meta_addr: Int32,
    kv_head: Int32,
    group_idx,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
    meta_bytes: cutlass.Constexpr = 16,
):
    """Read raw ``(scale: Float32, zp: Uint32)`` from 8B/16B ``s_meta`` staged by ``stage_int_head_meta_async``."""
    groups = layout.k_groups_per_head if is_k else layout.v_groups_per_head
    scales_offset = layout.k_scales_offset if is_k else layout.v_scales_offset
    s_shift = (
        Int32(0)
        if const_expr(scales_offset % 4 == 0 and (2 * groups) % 4 == 0)
        else ((Int32(scales_offset) + kv_head * Int32(2 * groups)) & Int32(3))
    )
    scale = cvt_f16_bits_to_f32(
        ld_shared_u16_zext(s_meta_addr + s_shift + Int32(group_idx) * Int32(2))
    )
    zp = load_staged_int_group_zp(
        s_meta_addr, kv_head, group_idx, layout, is_k, meta_bytes=meta_bytes
    )
    return scale, zp


@cute.jit
def load_staged_int_group_scale_fmz(
    s_meta_addr: Int32,
    kv_head: Int32,
    group_idx: Int32,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
    meta_bytes: cutlass.Constexpr = 16,
):
    """Read ``(scale: Float32, fmz: Float32)`` from 8B/16B ``s_meta`` staged by ``stage_int_head_meta_async``."""
    scale, zp = load_staged_int_group_scale_zp(
        s_meta_addr, kv_head, group_idx, layout, is_k, meta_bytes=meta_bytes
    )
    return scale, zp_to_magic_f32(zp)


@cute.jit
def load_staged_int_group_scale_f16_bias(
    s_meta_addr: Int32,
    kv_head: Int32,
    group_idx: Int32,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
    meta_bytes: cutlass.Constexpr = 16,
):
    """Read ``(scale: Float32, neg_1024_zp_scale: Float32)`` from 8B/16B ``s_meta``."""
    scale, zp = load_staged_int_group_scale_zp(
        s_meta_addr, kv_head, group_idx, layout, is_k, meta_bytes=meta_bytes
    )
    return scale, -(Float32(Int32(1024) + Int32(zp)) * scale)


@cute.jit
def load_staged_int_group_scale_f16_bias_noshift(
    s_meta_addr: Int32,
    kv_head: Int32,
    group_idx: Int32,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
    meta_bytes: cutlass.Constexpr = 16,
):
    """Read ``(scale, scale/16, -(1024+zp)*scale, -(64+zp)*scale)`` from 8B/16B ``s_meta``."""
    scale, zp = load_staged_int_group_scale_zp(
        s_meta_addr, kv_head, group_idx, layout, is_k, meta_bytes=meta_bytes
    )
    zp_i32 = Int32(zp)
    return (
        scale,
        scale * Float32(0.0625),
        -(Float32(Int32(1024) + zp_i32) * scale),
        -(Float32(Int32(64) + zp_i32) * scale),
    )


@cute.jit
def load_staged_int_group_fmz(
    s_meta_addr: Int32,
    kv_head: Int32,
    group_idx: cutlass.Constexpr,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
    meta_bytes: cutlass.Constexpr = 16,
) -> Float32:
    """Read only ``fmz: Float32`` from 8B/16B ``s_meta`` (constant group_idx)."""
    zp = load_staged_int_group_zp(
        s_meta_addr, kv_head, group_idx, layout, is_k, meta_bytes=meta_bytes
    )
    return zp_to_magic_f32(zp)


@cute.jit
def load_staged_int_group_neg_128_zp_bf16x2(
    s_meta_addr: Int32,
    kv_head: Int32,
    group_idx,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
    meta_bytes: cutlass.Constexpr = 16,
) -> Uint32:
    """Read packed ``bf16x2(-(128 + zp))`` (``0xC300C300 | zp | (zp << 16)``) for ``u4x8_sub_zp_bf16x2x4``."""
    zp = load_staged_int_group_zp(
        s_meta_addr, kv_head, group_idx, layout, is_k, meta_bytes=meta_bytes
    )
    return Uint32(0xC300C300) | zp | (zp << Uint32(16))


@cute.jit
def load_staged_int_group_neg_zp_bf16x2(
    s_meta_addr: Int32,
    kv_head: Int32,
    group_idx,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
    meta_bytes: cutlass.Constexpr = 16,
) -> Uint32:
    """Read packed ``bf16x2(-float(zp))`` for ``u8x8_sub_zp_bf16x2x4``."""
    zp = load_staged_int_group_zp(
        s_meta_addr, kv_head, group_idx, layout, is_k, meta_bytes=meta_bytes
    )
    return u8_zp_to_neg_bf16x2(zp)


@cute.jit
def load_staged_int_group_scale(
    s_meta_addr: Int32,
    kv_head: Int32,
    group_idx,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
    meta_bytes: cutlass.Constexpr = 16,
) -> Float32:
    """Read only FP16->FP32 ``scale`` from 8B/16B ``s_meta``."""
    groups = layout.k_groups_per_head if is_k else layout.v_groups_per_head
    scales_offset = layout.k_scales_offset if is_k else layout.v_scales_offset
    s_shift = (
        Int32(0)
        if const_expr(scales_offset % 4 == 0 and (2 * groups) % 4 == 0)
        else ((Int32(scales_offset) + kv_head * Int32(2 * groups)) & Int32(3))
    )
    return cvt_f16_bits_to_f32(
        ld_shared_u16_zext(s_meta_addr + Int32(group_idx) * Int32(2) + s_shift)
    )


@cute.jit
def decode_packed_int_group_scale(
    s_word: Uint32,
    kv_head: Int32,
    group_idx,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
) -> Float32:
    """Extract FP16->FP32 ``scale`` from a preloaded 32-bit packed scale word (``groups <= 2``)."""
    groups = layout.k_groups_per_head if is_k else layout.v_groups_per_head
    scales_offset = layout.k_scales_offset if is_k else layout.v_scales_offset
    s_shift_bits = (
        Int32(0)
        if const_expr(scales_offset % 4 == 0 and (2 * groups) % 4 == 0)
        else (((Int32(scales_offset) + kv_head * Int32(2 * groups)) & Int32(3)) * Int32(8))
    )
    bit_off = s_shift_bits + Int32(group_idx) * Int32(16)
    bits = (s_word >> Uint32(bit_off)) & Uint32(0xFFFF)
    return cvt_f16_bits_to_f32(bits)


@cute.jit
def decode_packed_int_group_zp(
    z_word: Uint32,
    kv_head: Int32,
    group_idx,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
) -> Uint32:
    """Extract integer ``zp`` from a preloaded 32-bit packed ZP word (``groups <= 2``)."""
    fmt = layout.k_fmt if is_k else layout.v_fmt
    zps_offset = layout.k_zps_offset if is_k else layout.v_zps_offset
    zp_stride = layout.k_zp_bytes_per_head if is_k else layout.v_zp_bytes_per_head
    z_shift = (
        Int32(0)
        if const_expr(zps_offset % 4 == 0 and zp_stride % 4 == 0)
        else ((Int32(zps_offset) + kv_head * Int32(zp_stride)) & Int32(3))
    )
    if const_expr(fmt == "i8"):
        return (z_word >> Uint32((z_shift + Int32(group_idx)) * Int32(8))) & Uint32(0xFF)
    bit_off = (z_shift + (Int32(group_idx) >> Int32(1))) * Int32(8) + (Int32(group_idx) & Int32(1)) * Int32(4)
    return (z_word >> Uint32(bit_off)) & Uint32(15)


@cute.jit
def decode_packed_int_group_scale_fmz(
    s_word: Uint32,
    z_word: Uint32,
    kv_head: Int32,
    group_idx,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
):
    """Extract ``(scale, zp_to_magic_f32(zp))`` from preloaded 8B-slot ``(s_word, z_word)``."""
    scale = decode_packed_int_group_scale(s_word, kv_head, group_idx, layout, is_k)
    zp = decode_packed_int_group_zp(z_word, kv_head, group_idx, layout, is_k)
    return scale, zp_to_magic_f32(zp)


@cute.jit
def decode_packed_int_group_scale_f16_bias(
    s_word: Uint32,
    z_word: Uint32,
    kv_head: Int32,
    group_idx,
    layout: cutlass.Constexpr,
    is_k: cutlass.Constexpr,
):
    """Extract ``(scale, -(1024 + zp) * scale)`` from preloaded 8B-slot ``(s_word, z_word)``."""
    scale = decode_packed_int_group_scale(s_word, kv_head, group_idx, layout, is_k)
    zp = decode_packed_int_group_zp(z_word, kv_head, group_idx, layout, is_k)
    return scale, -(Float32(Int32(1024) + Int32(zp)) * scale)
