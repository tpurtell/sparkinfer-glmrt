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

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib.intrinsics import (
    ld_shared_u32, ld_shared_v2_u32, shared_ptr_to_u32, st_shared_v4_u32,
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


@dsl_user_op
def _copy_zfill(dst: Int32, src: Int64, size: int, valid_bytes: Int32, *, loc=None, ip=None):
    policy = "cg" if size == 16 else "ca"
    llvm.inline_asm(
        None, [dst.ir_value(loc=loc, ip=ip), src.ir_value(loc=loc, ip=ip),
               valid_bytes.ir_value(loc=loc, ip=ip)],
        f"cp.async.{policy}.shared.global [$0], [$1], {size}, $2;", "r,l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    )


@cute.jit
def _tile_addr(tile, row, dim):
    return shared_ptr_to_u32(tile.iterator + cute.crd2idx((row, dim), tile.layout))


@cute.jit
def _meta_offsets(head, group, layout: cutlass.Constexpr, is_k: cutlass.Constexpr):
    groups = layout.k_groups_per_head if is_k else layout.v_groups_per_head
    stride = layout.k_zp_bytes_per_head if is_k else layout.v_zp_bytes_per_head
    fmt = layout.k_fmt if is_k else layout.v_fmt
    scale = (layout.k_scales_offset if is_k else layout.v_scales_offset) + (head * groups + group) * 2
    zp = (layout.k_zps_offset if is_k else layout.v_zps_offset) + head * stride
    zp += group if const_expr(fmt == "i8") else group // 2
    return scale, zp


@cute.jit
def stage_int_group(tile, row, group, record: Int64, fallback: Int64, head,
                    layout: cutlass.Constexpr, is_k: cutlass.Constexpr):
    """One thread issues the compressed payload and metadata for 64 BF16 destinations.

    Their eight destination vectors are exclusive to this group. Use the first
    two or four for payload and vector four for the two aligned metadata words.
    The containing record is 16-byte padded, including planar final heads.
    """
    fmt = layout.k_fmt if is_k else layout.v_fmt
    head_bytes = layout.k_head_payload_bytes if is_k else layout.v_head_payload_bytes
    offset = layout.k_payload_offset if is_k else layout.v_payload_offset
    chunks = 4 if fmt == "i8" else 2
    valid = record >= Int64(0)
    payload = record + Int64(offset) + Int64(head) * Int64(head_bytes) + Int64(group * chunks * 16)
    dim = group * 64
    for c in cutlass.range_constexpr(chunks):
        src = cutlass.select_(valid, payload + Int64(c * 16), fallback)
        _copy_zfill(_tile_addr(tile, row, dim + c * 8), src, 16,
                    cutlass.select_(valid, Int32(16), Int32(0)))
    scale, zp = _meta_offsets(head, group, layout, is_k)
    meta = _tile_addr(tile, row, dim + 32)
    count = cutlass.select_(valid, Int32(4), Int32(0))
    _copy_zfill(meta, cutlass.select_(valid, record + Int64(scale & ~3), fallback), 4, count)
    _copy_zfill(meta + Int32(4), cutlass.select_(valid, record + Int64(zp & ~3), fallback), 4, count)


@cute.jit
def stage_int_plane(tile, bases, buf, cache, head, thread, rows: cutlass.Constexpr,
                    threads: cutlass.Constexpr, layout: cutlass.Constexpr, is_k: cutlass.Constexpr,
                    relative: cutlass.Constexpr = False):
    groups = layout.k_groups_per_head if is_k else layout.v_groups_per_head
    for i in cutlass.range_constexpr((rows * groups + threads - 1) // threads):
        index = thread + Int32(i * threads)
        if const_expr(rows * groups % threads == 0) or index < Int32(rows * groups):
            row, group = index // groups, index % groups
            record = Int64(bases[buf, row])
            if const_expr(relative):
                record = cutlass.select_(record >= Int64(0), Int64(cache.toint()) + record, Int64(-1))
            stage_int_group(tile, row, group, record, Int64(cache.toint()), head, layout, is_k)


@cute.jit
def widen_int_plane(tile, head, thread, rows: cutlass.Constexpr, threads: cutlass.Constexpr,
                    layout: cutlass.Constexpr, is_k: cutlass.Constexpr):
    """Widen in place after the caller's async wait and CTA barrier.

    Eight adjacent lanes own each group. Publish the BF16 tile to every MMA
    warp before returning.
    """
    groups = layout.k_groups_per_head if is_k else layout.v_groups_per_head
    fmt = layout.k_fmt if is_k else layout.v_fmt
    # Each conditional iteration is warp-uniform for the supported attention tiles.
    assert (rows * groups * 8) % 32 == 0 and threads % 32 == 0
    # A decode thread can own many vectors. Keep only the current vector's
    # addresses and unpack temporaries live across the in-place store.
    for i in cutlass.range((rows * groups * 8 + threads - 1) // threads, unroll=1):
        index = thread + Int32(i * threads)
        if const_expr(rows * groups * 8 % threads == 0) or index < Int32(rows * groups * 8):
            row, group = index // (groups * 8), (index // 8) % groups
            lane = index % 8
            dim = group * 64
            scale_off, zp_off = _meta_offsets(head, group, layout, is_k)
            scales, zps = ld_shared_v2_u32(_tile_addr(tile, row, dim + 32))
            scale = cvt_f16_bits_to_f32(scales >> Uint32((scale_off & 2) * 8))
            if const_expr(fmt == "i8"):
                zp = (zps >> Uint32((zp_off & 3) * 8)) & Uint32(255)
                addr = _tile_addr(tile, row, dim + (lane // 2) * 8) + (lane % 2) * 8
                lo, hi = ld_shared_v2_u32(addr)
                words = u8x8_asym_to_bf16x2x4(lo, hi, scale, zp)
            else:
                shift = (zp_off & 3) * 8 + (group % 2) * 4
                zp = (zps >> Uint32(shift)) & Uint32(15)
                addr = _tile_addr(tile, row, dim + (lane // 4) * 8) + (lane % 4) * 4
                words = u4x8_asym_to_bf16x2x4(ld_shared_u32(addr), scale, zp)
            # All readers of these aliased vectors belong to this warp.
            cute.arch.sync_warp()
            st_shared_v4_u32(_tile_addr(tile, row, dim + lane * 8), *words)
    cute.arch.sync_threads()
