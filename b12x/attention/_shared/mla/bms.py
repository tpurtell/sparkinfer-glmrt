"""Shared MLA block-mean header and direct post-commit page seal."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint8, Uint32

from b12x._lib.intrinsics import (
    fabs_f32, fmax_f32,
    ld_global_nc_u32, shared_ptr_to_u32, st_global_u8, st_global_u16, st_global_u32,
)
from b12x.attention._shared import kv_int_quant as k1


MLA_BMS_BLOCK_ROWS = k1.KV_BMS_BLOCK_ROWS
MLA_BMS_SEAL_ROWS = k1.KV_BMS_SEAL_ROWS
MLA_BMS_CHANNELS = 512
_MLA_HEADER = k1.sealkv_i4_plane_layout(1, MLA_BMS_CHANNELS)
MLA_BMS_HEADER_BYTES = _MLA_HEADER.header_bytes
MLA_BMS_SCALE_OFFSET = _MLA_HEADER.scales_offset


def mla_bms_page_stride(page_rows: int, record_bytes: int) -> int:
    if page_rows != MLA_BMS_SEAL_ROWS:
        raise ValueError("MLA block means require 64-row pages")
    return k1.bms_page_layout(record_bytes, MLA_BMS_HEADER_BYTES, page_rows=page_rows).page_stride_bytes


@cute.jit
def mla_bms_header_ptr(
    cache_base: Int64, page_id: Int64, page_stride_bytes: Int64,
    page_rows: Int64, record_bytes: Int64, block_in_page: Int32,
) -> Int64:
    return (cache_base + page_id * page_stride_bytes + page_rows * record_bytes
            + block_in_page.to(Int64) * Int64(MLA_BMS_HEADER_BYTES))


@cute.jit
def mla_bms_decode_pair(packed: Uint32, scale: Float32):
    lo = Int32((packed & Uint32(15)) ^ Uint32(8)) - Int32(8)
    hi = Int32(((packed >> Uint32(4)) & Uint32(15)) ^ Uint32(8)) - Int32(8)
    return k1.dequantize_sealkv_i4_scalar(lo, scale), k1.dequantize_sealkv_i4_scalar(hi, scale)


@cute.jit
def zero_mla_bms_headers(page: Int64, record_bytes: cutlass.Constexpr, lane: Int32):
    """Called by one warp writing row zero, including on recycled pages."""
    k1.zero_bms_page_headers(page, MLA_BMS_SEAL_ROWS * record_bytes, 4 * MLA_BMS_HEADER_BYTES, lane, 32)


class MlaBmsSeal:
    """One CTA per 16-token block. Source slots and destination pages are independent.

    The host supplies unique (source slot / token start, physical page) pairs for
    completed pages, stream-ordered after K1 writes. Each page already contains its
    final RoPE and padding bytes. The seal rewrites only its latent and headers.

    When ``staging_slot_stride == 512`` and ``source_slots`` holds ``token_starts``,
    this exact kernel seals 64 contiguous rows directly from linear ``BmsLaunchRows``
    (``bf16[rows, 512]``), guaranteeing byte-for-byte route identity (RFC #402 G2).
    """

    def __init__(self, layout: k1.MlaRecordLayout):
        if layout.content_fmt not in ("i4", "i4m") or layout.latent_dim != MLA_BMS_CHANNELS:
            raise ValueError("MLA block means require a 512-channel i4 latent")
        self.layout = layout
        self.stride = mla_bms_page_stride(MLA_BMS_SEAL_ROWS, layout.record_bytes)

    @cute.jit
    def __call__(
        self, staging: cute.Pointer, cache: cute.Pointer, source_slots: cute.Pointer,
        page_ids: cute.Pointer, staging_slot_stride: Int64, num_pages: Int64, count: Int32,
        stream: cuda.CUstream,
    ):
        # Staging strides count BF16 elements; page strides count bytes.
        if count > Int32(0):
            self.kernel(staging, cache, source_slots, page_ids, staging_slot_stride, num_pages).launch(
                grid=(4, count, 1), block=(256, 1, 1), stream=stream,
            )

    @cute.kernel
    def kernel(
        self, staging: cute.Pointer, cache: cute.Pointer, source_slots: cute.Pointer,
        page_ids: cute.Pointer, staging_slot_stride: Int64, num_pages: Int64,
    ):
        scratch = cutlass_utils.SmemAllocator()
        maxima = scratch.allocate_tensor(Float32, cute.make_layout(8))
        zp_tmp = scratch.allocate_tensor(Int32, cute.make_layout(8))
        zp_addr = shared_ptr_to_u32(zp_tmp.iterator)

        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        block, request, _ = cute.arch.block_idx()
        block = Int32(block)
        slot = Int64(source_slots[request])
        page_id = Int64(page_ids[request])
        # CTA-uniform guard: negative slots/page_ids and OOB page_ids >= num_pages skip with zero deref.
        if slot >= Int64(0) and page_id >= Int64(0) and page_id < num_pages:
            cache_base = Int64(cache.toint())
            header = mla_bms_header_ptr(cache_base, page_id, Int64(self.stride), Int64(64),
                                        Int64(self.layout.record_bytes), block)
            page = cache_base + page_id * Int64(self.stride)
            src = slot * staging_slot_stride + block.to(Int64) * Int64(16 * 512) + tid.to(Int64) * Int64(2)

            values = cute.make_rmem_tensor((16, 2), Float32)
            for t in cutlass.range_constexpr(16):
                for j in cutlass.range_constexpr(2):
                    values[t, j] = k1.sanitize_f32_for_kv_quant(Float32(staging[src + Int64(t * 512 + j)]))
            means = cute.make_rmem_tensor(2, Float32)
            for j in cutlass.range_constexpr(2):
                means[j] = k1.bms_mean16_pairwise_f32(
                    values[0, j], values[1, j], values[2, j], values[3, j],
                    values[4, j], values[5, j], values[6, j], values[7, j],
                    values[8, j], values[9, j], values[10, j], values[11, j],
                    values[12, j], values[13, j], values[14, j], values[15, j])
            m0, m1 = means[0], means[1]
            maximum = k1.warp_max_f32(fmax_f32(fabs_f32(m0), fabs_f32(m1)))
            if lane == Int32(0):
                maxima[warp] = maximum
            cute.arch.barrier()
            maximum = Float32(0)
            for group in cutlass.range_constexpr(8):
                maximum = fmax_f32(maximum, maxima[group])
            bits, scale = k1.compute_sealkv_i4_scale(maximum)
            q0 = k1.quantize_value_sealkv_i4(m0, scale)
            q1 = k1.quantize_value_sealkv_i4(m1, scale)
            st_global_u8(header + tid.to(Int64), k1.sealkv_i4_pack_pair(q0, q1))
            if tid == Int32(0):
                st_global_u16(header + Int64(MLA_BMS_SCALE_OFFSET), bits)
            if tid < Int32(14):
                st_global_u8(header + Int64(258) + tid.to(Int64), Uint8(0))
            mu0 = k1.dequantize_sealkv_i4_scalar(q0, scale)
            mu1 = k1.dequantize_sealkv_i4_scalar(q1, scale)
            for t in cutlass.range_constexpr(16):
                row = block * Int32(16) + Int32(t)
                rec = page + row.to(Int64) * Int64(self.layout.record_bytes)
                r0 = k1.sub_rn_f32(values[t, 0], mu0)
                r1 = k1.sub_rn_f32(values[t, 1], mu1)
                k1.store_mla_int_latent_group64(rec, r0, r1, warp, lane, zp_addr, layout=self.layout)
                cute.arch.barrier()
                k1.finish_mla_int_i4_zps(rec, tid, zp_addr, layout=self.layout)
                cute.arch.barrier()


class MlaBmsOpenWrite:
    """Write K1 rows, retain the exact latent for sealing and reset recycled headers.

    Precondition (Review #1152 I1 page-crossing staging invariant): within a single launch,
    all rows sharing a non-negative ``staging_slots[row] == s`` must belong to the same
    64-token physical page (``physical_slots[row] // 64``). Rows with
    ``staging_slots[row] < 0`` still write their K1 open record (and zero headers on
    ``in_page == 0``) while skipping persistent ``staging`` with zero dereference.
    """

    def __init__(self, layout: k1.MlaRecordLayout):
        if layout.content_fmt not in ("i4", "i4m") or layout.latent_dim != MLA_BMS_CHANNELS:
            raise ValueError("MLA block means require a 512-channel i4 latent")
        self.layout = layout
        self.stride = mla_bms_page_stride(MLA_BMS_SEAL_ROWS, layout.record_bytes)

    @cute.jit
    def __call__(
        self, latent: cute.Pointer, rope: cute.Pointer, cache: cute.Pointer, staging: cute.Pointer,
        physical_slots: cute.Pointer, staging_slots: cute.Pointer, staging_slot_stride: Int64,
        num_pages: Int64, rows: Int32, stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            self.kernel(latent, rope, cache, staging, physical_slots, staging_slots,
                        staging_slot_stride, num_pages).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream,
            )

    @cute.kernel
    def kernel(
        self, latent: cute.Pointer, rope: cute.Pointer, cache: cute.Pointer, staging: cute.Pointer,
        physical_slots: cute.Pointer, staging_slots: cute.Pointer, staging_slot_stride: Int64,
        num_pages: Int64,
    ):
        zp = cutlass_utils.SmemAllocator().allocate_tensor(Int32, cute.make_layout(8))
        zp_addr = shared_ptr_to_u32(zp.iterator)

        t = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid % Int32(32), tid // Int32(32)
        slot = Int64(physical_slots[t])
        page_id = slot // Int64(64)
        stage_slot = Int64(staging_slots[t])
        # CTA-uniform guard: negative or OOB physical slots skip with zero cache/staging deref.
        if slot >= Int64(0) and page_id < num_pages:
            row = slot - page_id * Int64(64)
            page = Int64(cache.toint()) + page_id * Int64(self.stride)
            rec = page + row * Int64(self.layout.record_bytes)
            src = t * Int64(512) + tid.to(Int64) * Int64(2)
            x0, x1 = latent[src], latent[src + Int64(1)]
            if stage_slot >= Int64(0):
                stage = stage_slot * staging_slot_stride + row * Int64(512) + tid.to(Int64) * Int64(2)
                staging[stage] = x0
                staging[stage + Int64(1)] = x1
            k1.store_mla_int_latent_group64(rec, Float32(x0), Float32(x1),
                                            warp, lane, zp_addr, layout=self.layout)
            if warp == Int32(0):
                if cutlass.const_expr(self.layout.rope_fmt == "bf16"):
                    # K1 copies the input pair verbatim, including the sign and payload of NaNs.
                    pair_offset = lane.to(Int64) * Int64(4)
                    bits = ld_global_nc_u32(Int64(rope.toint()) + t * Int64(128) + pair_offset)
                    st_global_u32(rec + Int64(self.layout.rope_payload_offset) + pair_offset, bits)
                    k1._zero_byte_range(rec, self.layout.unaligned_bytes, self.layout.pad_bytes, lane)
                else:
                    r0, r1 = Float32(0), Float32(0)
                    if cutlass.const_expr(self.layout.rope_fmt == "i8"):
                        offset = t * Int64(64) + lane.to(Int64) * Int64(2)
                        r0, r1 = Float32(rope[offset]), Float32(rope[offset + Int64(1)])
                    k1.store_mla_rope_and_pad(rec, r0, r1, lane, layout=self.layout)
                if row == Int64(0):
                    zero_mla_bms_headers(page, self.layout.record_bytes, lane)
            cute.arch.barrier()
            k1.finish_mla_int_i4_zps(rec, tid, zp_addr, layout=self.layout)
