"""Shared AOT GQA BMS (``sealkv_i4``) page sealers and open-page packers.

Reusable across all B5 GQA families (Qwen4 / Qwen4-MoE ``2x256``, dense Qwen
``4x256``, Inkling2 ``4x128`` / ``8x128``, LFM3 ``8x128``, MiMo ``4x(192|128)``
/ ``8x(192|128)``, Muse ``head_dim=64``, and planar MiniMax ``2x128`` /
``4x128`` with ``v_dim=0``).

All sealing arithmetic delegates directly to
:func:`b12x.attention._shared.kv_int_quant.seal_gqa_bms_block16_plane_device`,
guaranteeing byte-for-byte identity across staging seals, direct-KV prefill
seals, and the Torch oracle (RFC #402 G1/G2). All pool and staging offsets are
computed in strict ``Int64`` arithmetic; live counts and strides never enter
compile or cache keys.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint8, const_expr

from b12x._lib.intrinsics import (
    ld_global_v4_u32,
    st_global_u8,
    st_global_u16,
    st_global_v4_u32,
)
from b12x.attention._shared.gqa_int_cache import (
    GQA_BMS_FORMATS,
    integer_bms_channels,
    integer_record_layout,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_BLOCK_ROWS,
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    KV_INT4_QMAX,
    KV_INT8_QMAX,
    KV_INT_GROUP_SIZE,
    BmsPageLayout,
    GqaRecordLayout,
    SealkvI4GqaHeaderLayout,
    _zero_byte_range,
    bf16_bits_to_f32,
    gqa_bms_page_layout,
    gqa_record_layout,
    is_bms_fmt,
    ld_global_nc_u16,
    quantize_group64_asym,
    seal_gqa_bms_block16_plane_device,
    sealkv_i4_gqa_header_layout,
    store_group64_u4_pairs,
    store_group64_u8_pairs,
    zero_bms_page_headers,
)

from ._common import AotProgram, Operand, Scalar, compile_program

__all__ = [
    "compile_gqa_bms_open_pack_aot",
    "compile_gqa_bms_seal_aot",
    "compile_gqa_bms_seal_from_kv_aot",
    "compile_gqa_bms_seal_pages_aot",
]


def _resolve_gqa_bms_layout(
    *,
    kv_heads: int,
    head_dim: int | None,
    k_dim: int | None,
    v_dim: int | None,
    kv_format: str,
) -> tuple[GqaRecordLayout, BmsPageLayout, SealkvI4GqaHeaderLayout, int]:
    if kv_format in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported in GQA BMS AOT sealers"
        )
    if kv_format not in GQA_BMS_FORMATS:
        raise ValueError(
            f"GQA BMS AOT sealer requires one of {GQA_BMS_FORMATS}, got {kv_format!r}"
        )
    if type(kv_heads) is not int or kv_heads <= 0:
        raise ValueError(f"kv_heads must be a positive int, got {kv_heads!r}")
    if head_dim is not None:
        if k_dim is not None or v_dim is not None:
            raise ValueError("specify either head_dim or (k_dim, v_dim), not both")
        if type(head_dim) is not int:
            raise ValueError(f"head_dim must be an int, got {head_dim!r}")
        resolved_k_dim = head_dim
        resolved_v_dim = head_dim
    else:
        if type(k_dim) is not int:
            raise ValueError("must specify head_dim or integer k_dim")
        resolved_k_dim = k_dim
        resolved_v_dim = resolved_k_dim if v_dim is None else v_dim
        if type(resolved_v_dim) is not int:
            raise ValueError(f"v_dim must be an int, got {v_dim!r}")

    if resolved_k_dim not in (64, 128, 192, 256):
        raise ValueError(f"k_dim must be one of (64, 128, 192, 256), got {resolved_k_dim}")
    if resolved_v_dim not in (0, 64, 128, 192, 256):
        raise ValueError(f"v_dim must be one of (0, 64, 128, 192, 256), got {resolved_v_dim}")

    if resolved_v_dim == 0:
        if kv_format != "i4m":
            raise ValueError(
                f"single-plane GQA BMS (v_dim=0) requires kv_format='i4m', got {kv_format!r}"
            )
        layout = gqa_record_layout(kv_heads, resolved_k_dim, 0, "i4m")
    else:
        layout = integer_record_layout(kv_heads, resolved_k_dim, resolved_v_dim, kv_format)

    page_layout = gqa_bms_page_layout(layout, page_rows=KV_BMS_SEAL_ROWS)
    hdr_layout = sealkv_i4_gqa_header_layout(layout)
    channels = integer_bms_channels(layout)
    return layout, page_layout, hdr_layout, channels


class _GqaBmsSealBase:
    """Shared device helper dispatching ``seal_gqa_bms_block16_plane_device`` for AOT pointers."""

    def __init__(
        self,
        layout: GqaRecordLayout,
        page_layout: BmsPageLayout,
        hdr_layout: SealkvI4GqaHeaderLayout,
        *,
        from_staging: bool,
    ):
        self.layout = layout
        self.page_layout = page_layout
        self.hdr_layout = hdr_layout
        self.from_staging = bool(from_staging)
        self.k_is_bms = hdr_layout.k_plane is not None
        self.v_is_bms = hdr_layout.v_plane is not None
        self.num_bms_planes = (1 if self.k_is_bms else 0) + (1 if self.v_is_bms else 0)
        self.max_dim = max(
            layout.k_dim if self.k_is_bms else 0,
            layout.v_dim if self.v_is_bms else 0,
        )
        self.k_stage_bytes = layout.kv_heads * layout.k_dim * 2 if self.k_is_bms else 0
        self.v_stage_bytes = layout.kv_heads * layout.v_dim * 2 if self.v_is_bms else 0
        self.stage_row_bytes = self.k_stage_bytes + self.v_stage_bytes
        self.k_row_bytes = layout.kv_heads * layout.k_dim * 2
        self.v_row_bytes = layout.kv_heads * layout.v_dim * 2
        self.threads = 128

    @cute.jit
    def _seal_plane(
        self,
        is_k: cutlass.Constexpr,
        head: Int32,
        src_idx: Int64,
        block_b: Int32,
        block_row_base: Int32,
        page_base: Int64,
        hdr_base: Int64,
        src_k_base: Int64,
        src_v_base: Int64,
        staging_slot_stride_bytes: Int64,
        tidx: Int32,
        s_x: cute.Tensor,
        s_mu: cute.Tensor,
        s_q: cute.Tensor,
        s_warp_max: cute.Tensor,
        zero_rec_pad: cutlass.Constexpr,
    ):
        head_dim: cutlass.Constexpr = self.layout.k_dim if is_k else self.layout.v_dim
        payload_offset: cutlass.Constexpr = (
            self.layout.k_payload_offset if is_k else self.layout.v_payload_offset
        )
        scales_offset: cutlass.Constexpr = (
            self.layout.k_scales_offset if is_k else self.layout.v_scales_offset
        )
        zps_offset: cutlass.Constexpr = (
            self.layout.k_zps_offset if is_k else self.layout.v_zps_offset
        )
        zp_bytes_per_head: cutlass.Constexpr = (
            self.layout.k_zp_bytes_per_head if is_k else self.layout.v_zp_bytes_per_head
        )
        plane_layout = self.hdr_layout.k_plane if is_k else self.hdr_layout.v_plane
        hdr_plane_off: cutlass.Constexpr = (
            self.hdr_layout.k_header_offset if is_k else self.hdr_layout.v_header_offset
        )
        stage_plane_off: cutlass.Constexpr = (
            0 if is_k else (self.k_stage_bytes if self.k_is_bms else 0)
        )
        block_tok64 = (block_b * Int32(KV_BMS_BLOCK_ROWS)).to(Int64)
        if const_expr(self.from_staging):
            src_row_stride = Int64(self.stage_row_bytes)
            src_head = (
                src_k_base
                + src_idx * staging_slot_stride_bytes
                + block_tok64 * src_row_stride
                + Int64(stage_plane_off)
                + head.to(Int64) * Int64(head_dim * 2)
            )
        else:
            src_base = src_k_base if const_expr(is_k) else src_v_base
            src_row_stride = Int64(self.k_row_bytes if is_k else self.v_row_bytes)
            src_head = (
                src_base
                + (src_idx + block_tok64) * src_row_stride
                + head.to(Int64) * Int64(head_dim * 2)
            )
        seal_gqa_bms_block16_plane_device(
            src_head,
            src_row_stride,
            page_base,
            hdr_base + Int64(hdr_plane_off),
            block_row_base,
            head,
            tidx,
            s_x,
            s_mu,
            s_q,
            s_warp_max,
            head_dim=head_dim,
            record_bytes=self.layout.record_bytes,
            payload_offset=payload_offset,
            scales_offset=scales_offset,
            zps_offset=zps_offset,
            zp_bytes_per_head=zp_bytes_per_head,
            plane_layout=plane_layout,
            record_unaligned_bytes=self.layout.unaligned_bytes,
            record_pad_bytes=self.layout.pad_bytes,
            zero_rec_pad=zero_rec_pad,
        )

    @cute.jit
    def _seal_cta_body(
        self,
        src_k_base: Int64,
        src_v_base: Int64,
        cache_base: Int64,
        source_indices: cute.Pointer,
        page_ids: cute.Pointer,
        staging_slot_stride_bytes: Int64,
    ):
        seal_idx = Int32(cute.arch.block_idx()[0])
        block_b = Int32(cute.arch.block_idx()[1])
        hz = Int32(cute.arch.block_idx()[2])
        tidx = Int32(cute.arch.thread_idx()[0])

        allocator = cutlass_utils.SmemAllocator()
        s_x = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((KV_BMS_BLOCK_ROWS * self.max_dim,), stride=(1,)),
            byte_alignment=16,
        )
        s_mu = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.max_dim,), stride=(1,)),
            byte_alignment=16,
        )
        s_q = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.max_dim,), stride=(1,)),
            byte_alignment=16,
        )
        s_warp_max = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((4,), stride=(1,)),
            byte_alignment=16,
        )

        src_idx = Int64(source_indices[seal_idx])
        page_id = Int64(page_ids[seal_idx])
        if src_idx >= Int64(0) and page_id >= Int64(0):
            block_row_base = block_b * Int32(KV_BMS_BLOCK_ROWS)
            page_base = cache_base + page_id * Int64(self.page_layout.page_stride_bytes)
            hdr_base = (
                page_base
                + Int64(self.page_layout.headers_offset)
                + block_b.to(Int64) * Int64(self.hdr_layout.header_bytes)
            )
            if const_expr(self.k_is_bms and self.v_is_bms):
                if hz < Int32(self.layout.kv_heads):
                    self._seal_plane(
                        True,
                        hz,
                        src_idx,
                        block_b,
                        block_row_base,
                        page_base,
                        hdr_base,
                        src_k_base,
                        src_v_base,
                        staging_slot_stride_bytes,
                        tidx,
                        s_x,
                        s_mu,
                        s_q,
                        s_warp_max,
                        True,
                    )
                else:
                    self._seal_plane(
                        False,
                        hz - Int32(self.layout.kv_heads),
                        src_idx,
                        block_b,
                        block_row_base,
                        page_base,
                        hdr_base,
                        src_k_base,
                        src_v_base,
                        staging_slot_stride_bytes,
                        tidx,
                        s_x,
                        s_mu,
                        s_q,
                        s_warp_max,
                        False,
                    )
            elif const_expr(self.k_is_bms):
                self._seal_plane(
                    True,
                    hz,
                    src_idx,
                    block_b,
                    block_row_base,
                    page_base,
                    hdr_base,
                    src_k_base,
                    src_v_base,
                    staging_slot_stride_bytes,
                    tidx,
                    s_x,
                    s_mu,
                    s_q,
                    s_warp_max,
                    True,
                )
            else:
                # V-only BMS (i8:i4m): leaves K record bytes untouched, seals V + zero record pad.
                self._seal_plane(
                    False,
                    hz,
                    src_idx,
                    block_b,
                    block_row_base,
                    page_base,
                    hdr_base,
                    src_k_base,
                    src_v_base,
                    staging_slot_stride_bytes,
                    tidx,
                    s_x,
                    s_mu,
                    s_q,
                    s_warp_max,
                    True,
                )


class _GqaBmsSealStagingAot(_GqaBmsSealBase):
    """Seal ``count`` completed 64-token GQA BMS pages from BF16 open-page staging."""

    def __init__(
        self,
        layout: GqaRecordLayout,
        page_layout: BmsPageLayout,
        hdr_layout: SealkvI4GqaHeaderLayout,
    ):
        super().__init__(layout, page_layout, hdr_layout, from_staging=True)

    @cute.jit
    def __call__(
        self,
        staging: cute.Pointer,
        kv_cache: cute.Pointer,
        source_slots: cute.Pointer,
        page_ids: cute.Pointer,
        staging_slot_stride: Int64,
        count: Int32,
        stream: cuda.CUstream,
    ):
        if count > Int32(0):
            self.kernel(
                staging,
                kv_cache,
                source_slots,
                page_ids,
                staging_slot_stride,
            ).launch(
                grid=(count, 4, self.layout.kv_heads * self.num_bms_planes),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        staging: cute.Pointer,
        kv_cache: cute.Pointer,
        source_slots: cute.Pointer,
        page_ids: cute.Pointer,
        staging_slot_stride: Int64,
    ):
        staging_base = Int64(staging.toint())
        cache_base = Int64(kv_cache.toint())
        self._seal_cta_body(
            staging_base,
            staging_base,
            cache_base,
            source_slots,
            page_ids,
            staging_slot_stride * Int64(2),
        )


class _GqaBmsSealFromKvDualAot(_GqaBmsSealBase):
    """Seal ``count`` completed 64-token ``i4m`` pages directly from contiguous BF16 K and V."""

    def __init__(
        self,
        layout: GqaRecordLayout,
        page_layout: BmsPageLayout,
        hdr_layout: SealkvI4GqaHeaderLayout,
    ):
        super().__init__(layout, page_layout, hdr_layout, from_staging=False)

    @cute.jit
    def __call__(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        kv_cache: cute.Pointer,
        token_starts: cute.Pointer,
        page_ids: cute.Pointer,
        count: Int32,
        stream: cuda.CUstream,
    ):
        if count > Int32(0):
            self.kernel(k, v, kv_cache, token_starts, page_ids).launch(
                grid=(count, 4, self.layout.kv_heads * self.num_bms_planes),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        kv_cache: cute.Pointer,
        token_starts: cute.Pointer,
        page_ids: cute.Pointer,
    ):
        self._seal_cta_body(
            Int64(k.toint()),
            Int64(v.toint()),
            Int64(kv_cache.toint()),
            token_starts,
            page_ids,
            Int64(0),
        )


class _GqaBmsSealFromKvSingleAot(_GqaBmsSealBase):
    """Seal ``count`` completed 64-token single-BMS-plane pages (``i8:i4m`` V-only or planar ``i4m``)."""

    def __init__(
        self,
        layout: GqaRecordLayout,
        page_layout: BmsPageLayout,
        hdr_layout: SealkvI4GqaHeaderLayout,
    ):
        super().__init__(layout, page_layout, hdr_layout, from_staging=False)

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        kv_cache: cute.Pointer,
        token_starts: cute.Pointer,
        page_ids: cute.Pointer,
        count: Int32,
        stream: cuda.CUstream,
    ):
        if count > Int32(0):
            self.kernel(src, kv_cache, token_starts, page_ids).launch(
                grid=(count, 4, self.layout.kv_heads * self.num_bms_planes),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        kv_cache: cute.Pointer,
        token_starts: cute.Pointer,
        page_ids: cute.Pointer,
    ):
        src_base = Int64(src.toint())
        self._seal_cta_body(
            src_base,
            src_base,
            Int64(kv_cache.toint()),
            token_starts,
            page_ids,
            Int64(0),
        )


class _GqaBmsOpenPackBase:
    """Fused AOT open-page GQA BMS packer: K1 open record + row-0 header zero + BF16 staging."""

    def __init__(
        self,
        layout: GqaRecordLayout,
        page_layout: BmsPageLayout,
        hdr_layout: SealkvI4GqaHeaderLayout,
    ):
        self.layout = layout
        self.page_layout = page_layout
        self.hdr_layout = hdr_layout
        self.has_v = layout.v_dim > 0
        self.k_is_bms = is_bms_fmt(layout.k_fmt)
        self.v_is_bms = self.has_v and is_bms_fmt(layout.v_fmt)
        self.k_row_bytes = layout.kv_heads * layout.k_dim * 2
        self.v_row_bytes = layout.kv_heads * layout.v_dim * 2
        self.k_stage_bytes = self.k_row_bytes if self.k_is_bms else 0
        self.v_stage_bytes = self.v_row_bytes if self.v_is_bms else 0
        self.stage_row_bytes = self.k_stage_bytes + self.v_stage_bytes
        units = layout.kv_heads * (2 if self.has_v else 1)
        self.warps_per_token = min(units, 8)
        self.threads = self.warps_per_token * 32

    @cute.jit
    def _pack_plane_head(
        self,
        src_head_ptr: Int64,
        dst_payload_head_ptr: Int64,
        dst_scales_head_ptr: Int64,
        dst_zps_head_ptr: Int64,
        fmt: cutlass.Constexpr,
        head_dim: cutlass.Constexpr,
        lane: Int32,
    ):
        qmax = KV_INT8_QMAX if fmt == "i8" else KV_INT4_QMAX
        group_payload_bytes = 64 if fmt == "i8" else 32
        num_groups = head_dim // KV_INT_GROUP_SIZE
        num_pairs = (num_groups + 1) // 2
        for pair_idx in cutlass.range_constexpr(num_pairs):
            g_even = pair_idx * 2
            g_odd = g_even + 1
            src0 = src_head_ptr + Int64(g_even * 128)
            dst0 = dst_payload_head_ptr + Int64(g_even * group_payload_bytes)
            x0 = bf16_bits_to_f32(ld_global_nc_u16(src0 + lane.to(Int64) * Int64(4)))
            x1 = bf16_bits_to_f32(ld_global_nc_u16(src0 + lane.to(Int64) * Int64(4) + Int64(2)))
            q0, q1, s0, z0 = quantize_group64_asym(x0, x1, qmax)
            if const_expr(fmt == "i8"):
                store_group64_u8_pairs(dst0, q0, q1, lane)
            else:
                store_group64_u4_pairs(dst0, q0, q1, lane)
            if lane == Int32(0):
                st_global_u16(dst_scales_head_ptr + Int64(g_even * 2), s0)
                if const_expr(fmt == "i8"):
                    st_global_u8(dst_zps_head_ptr + Int64(g_even), Uint8(z0 & Int32(0xFF)))

            z1 = Int32(0)
            if const_expr(g_odd < num_groups):
                src1 = src_head_ptr + Int64(g_odd * 128)
                dst1 = dst_payload_head_ptr + Int64(g_odd * group_payload_bytes)
                y0 = bf16_bits_to_f32(ld_global_nc_u16(src1 + lane.to(Int64) * Int64(4)))
                y1 = bf16_bits_to_f32(
                    ld_global_nc_u16(src1 + lane.to(Int64) * Int64(4) + Int64(2))
                )
                p0, p1, s1, z1 = quantize_group64_asym(y0, y1, qmax)
                if const_expr(fmt == "i8"):
                    store_group64_u8_pairs(dst1, p0, p1, lane)
                else:
                    store_group64_u4_pairs(dst1, p0, p1, lane)
                if lane == Int32(0):
                    st_global_u16(dst_scales_head_ptr + Int64(g_odd * 2), s1)
                    if const_expr(fmt == "i8"):
                        st_global_u8(dst_zps_head_ptr + Int64(g_odd), Uint8(z1 & Int32(0xFF)))

            if const_expr(fmt != "i8"):
                if lane == Int32(0):
                    zp_byte = Uint8((z0 & Int32(0xF)) | ((z1 & Int32(0xF)) << Int32(4)))
                    st_global_u8(dst_zps_head_ptr + Int64(pair_idx), zp_byte)

    @cute.jit
    def _open_pack_body(
        self,
        k_base: Int64,
        v_base: Int64,
        cache_base: Int64,
        staging_base: Int64,
        physical_slots: cute.Pointer,
        staging_slots: cute.Pointer,
        staging_slot_stride_bytes: Int64,
    ):
        tok = Int64(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = tidx // Int32(32)
        lane = tidx % Int32(32)
        slot = Int64(physical_slots[tok])
        if slot >= Int64(0):
            page_id = slot // Int64(KV_BMS_SEAL_ROWS)
            in_page = slot - page_id * Int64(KV_BMS_SEAL_ROWS)
            page_base = cache_base + page_id * Int64(self.page_layout.page_stride_bytes)
            rec_ptr = page_base + in_page * Int64(self.layout.record_bytes)
            units = self.layout.kv_heads * (2 if self.has_v else 1)
            for it in cutlass.range_constexpr(
                (units + self.warps_per_token - 1) // self.warps_per_token
            ):
                unit = Int32(it * self.warps_per_token) + warp_id
                if unit < Int32(self.layout.kv_heads):
                    h = unit.to(Int64)
                    self._pack_plane_head(
                        k_base + tok * Int64(self.k_row_bytes) + h * Int64(self.layout.k_dim * 2),
                        rec_ptr
                        + Int64(self.layout.k_payload_offset)
                        + h * Int64(self.layout.k_head_payload_bytes),
                        rec_ptr
                        + Int64(self.layout.k_scales_offset)
                        + h * Int64(self.layout.k_groups_per_head * 2),
                        rec_ptr
                        + Int64(self.layout.k_zps_offset)
                        + h * Int64(self.layout.k_zp_bytes_per_head),
                        self.layout.k_fmt,
                        self.layout.k_dim,
                        lane,
                    )
                elif const_expr(self.has_v):
                    if unit < Int32(units):
                        h = (unit - Int32(self.layout.kv_heads)).to(Int64)
                        self._pack_plane_head(
                            v_base
                            + tok * Int64(self.v_row_bytes)
                            + h * Int64(self.layout.v_dim * 2),
                            rec_ptr
                            + Int64(self.layout.v_payload_offset)
                            + h * Int64(self.layout.v_head_payload_bytes),
                            rec_ptr
                            + Int64(self.layout.v_scales_offset)
                            + h * Int64(self.layout.v_groups_per_head * 2),
                            rec_ptr
                            + Int64(self.layout.v_zps_offset)
                            + h * Int64(self.layout.v_zp_bytes_per_head),
                            self.layout.v_fmt,
                            self.layout.v_dim,
                            lane,
                        )
            if warp_id == Int32(0):
                _zero_byte_range(rec_ptr, self.layout.unaligned_bytes, self.layout.pad_bytes, lane)
            if in_page == Int64(0):
                zero_bms_page_headers(
                    page_base,
                    self.page_layout.headers_offset,
                    self.page_layout.headers_per_page * self.page_layout.header_bytes,
                    tidx,
                    self.threads,
                )
            stage_slot = Int64(staging_slots[tok])
            if stage_slot >= Int64(0):
                dst_stage = (
                    staging_base
                    + stage_slot * staging_slot_stride_bytes
                    + in_page * Int64(self.stage_row_bytes)
                )
                if const_expr(self.k_is_bms):
                    k_vecs: cutlass.Constexpr = self.k_stage_bytes // 16
                    src_k = k_base + tok * Int64(self.k_row_bytes)
                    for it in cutlass.range_constexpr((k_vecs + self.threads - 1) // self.threads):
                        vi = Int32(it * self.threads) + tidx
                        if vi < Int32(k_vecs):
                            w0, w1, w2, w3 = ld_global_v4_u32(src_k + vi.to(Int64) * Int64(16))
                            st_global_v4_u32(dst_stage + vi.to(Int64) * Int64(16), w0, w1, w2, w3)
                if const_expr(self.v_is_bms):
                    v_vecs: cutlass.Constexpr = self.v_stage_bytes // 16
                    src_v = v_base + tok * Int64(self.v_row_bytes)
                    dst_v = dst_stage + Int64(self.k_stage_bytes)
                    for it in cutlass.range_constexpr((v_vecs + self.threads - 1) // self.threads):
                        vi = Int32(it * self.threads) + tidx
                        if vi < Int32(v_vecs):
                            w0, w1, w2, w3 = ld_global_v4_u32(src_v + vi.to(Int64) * Int64(16))
                            st_global_v4_u32(dst_v + vi.to(Int64) * Int64(16), w0, w1, w2, w3)


class _GqaBmsOpenPackDualAot(_GqaBmsOpenPackBase):
    @cute.jit
    def __call__(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        kv_cache: cute.Pointer,
        staging: cute.Pointer,
        physical_slots: cute.Pointer,
        staging_slots: cute.Pointer,
        staging_slot_stride: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            self.kernel(
                k,
                v,
                kv_cache,
                staging,
                physical_slots,
                staging_slots,
                staging_slot_stride,
            ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        kv_cache: cute.Pointer,
        staging: cute.Pointer,
        physical_slots: cute.Pointer,
        staging_slots: cute.Pointer,
        staging_slot_stride: Int64,
    ):
        self._open_pack_body(
            Int64(k.toint()),
            Int64(v.toint()),
            Int64(kv_cache.toint()),
            Int64(staging.toint()),
            physical_slots,
            staging_slots,
            staging_slot_stride * Int64(2),
        )


class _GqaBmsOpenPackSingleAot(_GqaBmsOpenPackBase):
    @cute.jit
    def __call__(
        self,
        k: cute.Pointer,
        kv_cache: cute.Pointer,
        staging: cute.Pointer,
        physical_slots: cute.Pointer,
        staging_slots: cute.Pointer,
        staging_slot_stride: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            self.kernel(
                k,
                kv_cache,
                staging,
                physical_slots,
                staging_slots,
                staging_slot_stride,
            ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        k: cute.Pointer,
        kv_cache: cute.Pointer,
        staging: cute.Pointer,
        physical_slots: cute.Pointer,
        staging_slots: cute.Pointer,
        staging_slot_stride: Int64,
    ):
        k_base = Int64(k.toint())
        self._open_pack_body(
            k_base,
            k_base,
            Int64(kv_cache.toint()),
            Int64(staging.toint()),
            physical_slots,
            staging_slots,
            staging_slot_stride * Int64(2),
        )


def _bms_geometry_dict(
    layout: GqaRecordLayout,
    page_layout: BmsPageLayout,
    channels: int,
    kv_format: str,
    mode: str,
) -> dict[str, object]:
    return {
        "kv_heads": layout.kv_heads,
        "k_dim": layout.k_dim,
        "v_dim": layout.v_dim,
        "kv_format": kv_format,
        "bms_version": KV_BMS_PAGE_VERSION,
        "page_rows": KV_BMS_SEAL_ROWS,
        "block_rows": KV_BMS_BLOCK_ROWS,
        "record_bytes": layout.record_bytes,
        "header_bytes": page_layout.header_bytes,
        "page_stride_bytes": page_layout.page_stride_bytes,
        "staging_channels": channels,
        "mode": mode,
    }


def compile_gqa_bms_seal_aot(
    *,
    kv_heads: int,
    head_dim: int | None = None,
    k_dim: int | None = None,
    v_dim: int | None = None,
    kv_format: str = "i4m",
    name: str = "gqa_bms_seal",
) -> AotProgram:
    """Compile an AOT 64-token GQA BMS page sealer reading from open-page BF16 staging.

    ABI::

        staging              bf16  [staging_slots,64,C]        in
        kv_cache             u8    [pages,page_stride_bytes]   inout
        source_slots         i32   [count]                     in  (<0 skips)
        page_ids             i32   [count]                     in  (<0 skips)
        staging_slot_stride  int64 BF16 elements between source slots (multiple of 8)
        count                int32 runtime number of pages to seal (0 is a safe no-op)
    """
    layout, page_layout, hdr_layout, channels = _resolve_gqa_bms_layout(
        kv_heads=kv_heads, head_dim=head_dim, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format
    )
    kernel = _GqaBmsSealStagingAot(layout, page_layout, hdr_layout)
    return compile_program(
        kernel,
        name=name,
        operands=(
            Operand("staging", torch.bfloat16, f"[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]"),
            Operand("kv_cache", torch.uint8, f"[pages,{page_layout.page_stride_bytes}]", "inout"),
            Operand("source_slots", torch.int32, "[count]", align=4),
            Operand("page_ids", torch.int32, "[count]", align=4),
        ),
        scalars=(
            Scalar("staging_slot_stride", "int64", "BF16 elements between source slots (multiple of 8)"),
            Scalar("count"),
        ),
        key=(
            "sealkv_i4_v1",
            "staging",
            layout.kv_heads,
            layout.k_dim,
            layout.v_dim,
            layout.k_fmt,
            layout.v_fmt,
        ),
        geometry=_bms_geometry_dict(layout, page_layout, channels, kv_format, "staging"),
    )


compile_gqa_bms_seal_pages_aot = compile_gqa_bms_seal_aot


def compile_gqa_bms_seal_from_kv_aot(
    *,
    kv_heads: int,
    head_dim: int | None = None,
    k_dim: int | None = None,
    v_dim: int | None = None,
    kv_format: str = "i4m",
    name: str = "gqa_bms_seal_from_kv",
) -> AotProgram:
    """Compile an AOT 64-token GQA BMS page sealer reading directly from contiguous BF16 K/V rows.

    Produces byte-identical pages to :func:`compile_gqa_bms_seal_aot` (RFC #402 G2).
    """
    layout, page_layout, hdr_layout, channels = _resolve_gqa_bms_layout(
        kv_heads=kv_heads, head_dim=head_dim, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format
    )
    k_is_bms = hdr_layout.k_plane is not None
    v_is_bms = hdr_layout.v_plane is not None
    if k_is_bms and v_is_bms:
        kernel = _GqaBmsSealFromKvDualAot(layout, page_layout, hdr_layout)
        src_operands = (
            Operand("k", torch.bfloat16, f"[tokens,{layout.kv_heads},{layout.k_dim}]"),
            Operand("v", torch.bfloat16, f"[tokens,{layout.kv_heads},{layout.v_dim}]"),
        )
    elif k_is_bms:
        kernel = _GqaBmsSealFromKvSingleAot(layout, page_layout, hdr_layout)
        src_operands = (
            Operand("k", torch.bfloat16, f"[tokens,{layout.kv_heads},{layout.k_dim}]"),
        )
    else:
        kernel = _GqaBmsSealFromKvSingleAot(layout, page_layout, hdr_layout)
        src_operands = (
            Operand("v", torch.bfloat16, f"[tokens,{layout.kv_heads},{layout.v_dim}]"),
        )
    return compile_program(
        kernel,
        name=name,
        operands=(
            *src_operands,
            Operand("kv_cache", torch.uint8, f"[pages,{page_layout.page_stride_bytes}]", "inout"),
            Operand("token_starts", torch.int32, "[count]", align=4),
            Operand("page_ids", torch.int32, "[count]", align=4),
        ),
        scalars=(Scalar("count"),),
        key=(
            "sealkv_i4_v1",
            "from_kv",
            layout.kv_heads,
            layout.k_dim,
            layout.v_dim,
            layout.k_fmt,
            layout.v_fmt,
        ),
        geometry=_bms_geometry_dict(layout, page_layout, channels, kv_format, "from_kv"),
    )


def compile_gqa_bms_open_pack_aot(
    *,
    kv_heads: int,
    head_dim: int | None = None,
    k_dim: int | None = None,
    v_dim: int | None = None,
    kv_format: str = "i4m",
    name: str = "gqa_bms_open_pack",
) -> AotProgram:
    """Compile an AOT GQA BMS open-page packer (K1 open record + row-0 header zero + BF16 staging)."""
    layout, page_layout, hdr_layout, channels = _resolve_gqa_bms_layout(
        kv_heads=kv_heads, head_dim=head_dim, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format
    )
    if layout.v_dim > 0:
        kernel = _GqaBmsOpenPackDualAot(layout, page_layout, hdr_layout)
        src_operands = (
            Operand("k", torch.bfloat16, f"[rows,{layout.kv_heads},{layout.k_dim}]"),
            Operand("v", torch.bfloat16, f"[rows,{layout.kv_heads},{layout.v_dim}]"),
        )
    else:
        kernel = _GqaBmsOpenPackSingleAot(layout, page_layout, hdr_layout)
        src_operands = (
            Operand("k", torch.bfloat16, f"[rows,{layout.kv_heads},{layout.k_dim}]"),
        )
    return compile_program(
        kernel,
        name=name,
        operands=(
            *src_operands,
            Operand("kv_cache", torch.uint8, f"[pages,{page_layout.page_stride_bytes}]", "inout"),
            Operand(
                "staging",
                torch.bfloat16,
                f"[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]",
                "inout",
            ),
            Operand("physical_slots", torch.int64, "[rows]", align=8),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
        ),
        scalars=(
            Scalar("staging_slot_stride", "int64", "BF16 elements between staging slots (multiple of 8)"),
            Scalar("rows"),
        ),
        key=(
            "sealkv_i4_v1",
            "open_pack",
            layout.kv_heads,
            layout.k_dim,
            layout.v_dim,
            layout.k_fmt,
            layout.v_fmt,
        ),
        geometry=_bms_geometry_dict(layout, page_layout, channels, kv_format, "open_pack"),
    )
