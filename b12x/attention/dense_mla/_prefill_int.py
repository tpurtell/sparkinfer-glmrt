"""K3 dense-MLA prefill reading packed asymmetric per-64 integer records.

Follows the query-tiled MMA architecture of :class:`DenseMlaFp8PrefillKernel`,
reading frozen ``#2942 K1`` ``i8``/``i4`` latent records (with ``bf16`` or ``i8``
RoPE or NoPE) natively from shared memory with in-register ``prmt`` dequantization.

Key layout advantage over FP8:
  Because per-64 V scales/zero-points are applied in registers when widening V
  for PV (one 64-dim quantization group per warp ``g = warp_id``), the softmax
  probability matrix ``P`` stays UNSCALED (one shared copy instead of four).
  Unscaled ``P`` shrinks the dead-KV ``P`` + ``sum`` overlay to <= 8,192 B (fits
  even the smallest 352 B ``i4:i8`` half-chunk = 11,264 B), while unused
  ``reduce[1024..2560)`` (1,536 B) stages all 8 groups x 32 tokens of ``(scale_f16,
  zp_u8)`` for both half-chunks with zero extra register spill.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    cp_async_bulk_g2s_mbar,
    fmax_f32,
    get_ptr_as_int64,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m16n16x1_trans_b8,
    ldmatrix_m8n8x4_b16,
    mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_f32,
    st_shared_u8,
    st_shared_u16,
    st_shared_u32,
    st_shared_v4_f32,
    st_shared_v4_u32,
)
from b12x.attention._shared.kv_int_quant import (
    MlaRecordLayout,
    cvt_f16_bits_to_f32,
    ld_shared_u8_zext,
    ld_shared_u16_zext,
    ld_shared_v2_f32,
    u4x8_asym_sub_zp_fmz_to_bf16x2x4,
    u8x4_asym_sub_zp_fmz_to_bf16x2x2,
    u8x4_per_elem_asym_fmz_to_bf16x2x2,
    u8x4_rope_to_bf16x2x2,
    zp_to_magic_f32,
)

from ._math import exp2_approx, log2_approx

LATENT_DIM = 512
VALUE_DIM = 512
GROUP = 64
LATENT_GROUPS = 8
HEADS_PER_TILE = 16
_MASK = -1.0e30
_LN2 = 0.6931471805599453


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align


class DenseMlaIntPrefillKernel:
    """Query-tiled causal extend kernel for ``i8``/``i4`` MLA records."""

    def __init__(
        self,
        *,
        num_heads: int,
        kv_layout: MlaRecordLayout,
        page_size: int = 64,
        chunk: int = 64,
        min_blocks: int = 1,
    ):
        if num_heads % HEADS_PER_TILE:
            raise ValueError("int MLA prefill needs a multiple of sixteen heads")
        if kv_layout.content_fmt not in ("i8", "i4"):
            raise ValueError(f"unsupported int content_fmt {kv_layout.content_fmt!r}")
        if kv_layout.latent_dim != LATENT_DIM or kv_layout.rope_dim not in (0, 64):
            raise ValueError(
                f"expected (512, 0|64) dims, got ({kv_layout.latent_dim}, {kv_layout.rope_dim})"
            )
        if chunk != 64 or page_size % chunk:
            raise ValueError("chunk must be 64 and divide page_size")
        self.num_heads = int(num_heads)
        self.kv_layout = kv_layout
        self.page_size = int(page_size)
        self.chunk = int(chunk)
        self.min_blocks = int(min_blocks)
        self.head_tiles = self.num_heads // HEADS_PER_TILE

        self.record_bytes = int(kv_layout.record_bytes)
        self.rope_dim = int(kv_layout.rope_dim)
        self.qk_dim = LATENT_DIM + self.rope_dim
        self.q_row_bytes = self.qk_dim * 2 + 16
        self.is_i4 = kv_layout.content_fmt == "i4"
        self.has_rope = self.rope_dim > 0
        self.is_i8_rope = kv_layout.rope_fmt == "i8"
        self.rope_offset = int(kv_layout.rope_payload_offset)
        self.rope_meta_offset = (
            int(kv_layout.rope_meta_offset) if kv_layout.rope_meta_bytes > 0 else -1
        )
        self.scales_offset = int(kv_layout.latent_scales_offset)
        self.zps_offset = int(kv_layout.latent_zps_offset)

        # 3-stage pair specialization (288 threads, stages=3 x 32 records) saves barriers on small total_q
        # when 3*32*R + Q(2 rows) + reduce(2560) + mbar(48) + 1024 PTX fits within SM120 101,376 B.
        pair_raw = (
            3 * 32 * self.record_bytes
            + 2 * HEADS_PER_TILE * self.q_row_bytes
            + 640 * 4
            + 6 * 8
        )
        self.pair_smem_bytes = _align_up(pair_raw, 128)
        self.use_3stage_pair = (self.pair_smem_bytes + 1024) <= 101376

        quad_raw = (
            4 * HEADS_PER_TILE * self.q_row_bytes
            + 32 * self.record_bytes
            + 640 * 4
            + 2 * 8
        )
        self.quad_smem_bytes = _align_up(quad_raw, 128)
        if self.quad_smem_bytes + 1024 > 101376:
            raise ValueError(
                f"int MLA quad prefill SMEM {self.quad_smem_bytes + 1024}B exceeds 101,376 B"
            )

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "q": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, 4 * HEADS_PER_TILE * self.q_row_bytes],
                128,
            ],
            "kv": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, 32 * self.record_bytes],
                128,
            ],
            # [0..1024): warp max/sum reduction; [1024..2560): hc=0,1 (scale_f16[512B] | zp_u8[256B]).
            "reduce": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, 640],
                16,
            ],
            "mbar": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint64, 2],
                16,
            ],
        }
        return cute.struct(Storage)

    def _storage_pair(self):
        class StoragePair:
            pass

        StoragePair.__annotations__ = {
            "kv": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, 3 * 32 * self.record_bytes],
                128,
            ],
            "q": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, 2 * HEADS_PER_TILE * self.q_row_bytes],
                128,
            ],
            "reduce": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, 640],
                16,
            ],
            "mbar": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint64, 6],
                16,
            ],
        }
        return cute.struct(StoragePair)

    @cute.jit
    def __call__(
        self,
        q_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        sm_scale_log2: Float32,
        q_stride_row_bytes: Int64,
        page_stride_bytes: Int64,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.use_3stage_pair):
            if total_q <= Int32(self.page_size):
                query_tiles_pair = (total_q + Int32(1)) // Int32(2) + (batch // Int32(2))
                self.kernel_pair(
                    q_bytes, cache_bytes, page_table, cache_seqlens, cu_seqlens_q,
                    output, final_lse, sm_scale_log2, q_stride_row_bytes,
                    page_stride_bytes, page_table_stride, total_q, batch,
                ).launch(
                    grid=(self.head_tiles, query_tiles_pair, 1),
                    block=[288, 1, 1],
                    min_blocks_per_mp=self.min_blocks,
                    stream=stream,
                )
            else:
                query_tiles_quad = (total_q + batch * Int32(3)) // Int32(4)
                self.kernel(
                    q_bytes, cache_bytes, page_table, cache_seqlens, cu_seqlens_q,
                    output, final_lse, sm_scale_log2, q_stride_row_bytes,
                    page_stride_bytes, page_table_stride, total_q, batch,
                ).launch(
                    grid=(self.head_tiles, query_tiles_quad, 1),
                    block=[256, 1, 1],
                    min_blocks_per_mp=self.min_blocks,
                    stream=stream,
                )
        else:
            query_tiles_quad = (total_q + batch * Int32(3)) // Int32(4)
            self.kernel(
                q_bytes, cache_bytes, page_table, cache_seqlens, cu_seqlens_q,
                output, final_lse, sm_scale_log2, q_stride_row_bytes,
                page_stride_bytes, page_table_stride, total_q, batch,
            ).launch(
                grid=(self.head_tiles, query_tiles_quad, 1),
                block=[256, 1, 1],
                min_blocks_per_mp=self.min_blocks,
                stream=stream,
            )

    # ---------------------------------------------------------------- helpers
    @cute.jit
    def _stage_query(
        self,
        q_bytes: cute.Tensor,
        q_addr: Int32,
        query_row: Int32,
        head_base: Int32,
        total_q: Int32,
        math_tid: Int32,
        q_stride_row_bytes: Int64,
        *,
        use_pair: cutlass.Constexpr = True,
    ):
        """Stage 16 query heads, permuting per-64 groups to match in-register K widening.

        Within each 64-dim group (4 x 16-dim blocks), storing block ``l = 0..3``'s
        8 u32 words ``(w0..w7)`` at ``row_base + grp*128 + k*16 + l*4`` aligns
        ``ldmatrix_m8n8x4_b16`` directly with direct ``ld_shared_v4/v2`` K loads
        with zero shuffles. Raw BF16 RoPE (when present and not ``i8``) stays natural
        so K-RoPE can use ``ldmatrix``.
        """
        group_threads: cutlass.Constexpr = 128 if use_pair else 64
        group = math_tid // Int32(group_threads)
        tid = math_tid - group * Int32(group_threads)
        row = query_row + group
        safe_row = row
        if row >= total_q:
            safe_row = Int32(0)
        if cutlass.const_expr(not use_pair) or row < total_q:
            blocks_per_head: cutlass.Constexpr = self.qk_dim // 16
            units: cutlass.Constexpr = HEADS_PER_TILE * blocks_per_head
            unit = tid
            while unit < Int32(units):
                head = unit // Int32(blocks_per_head)
                block = unit - head * Int32(blocks_per_head)
                src = get_ptr_as_int64(
                    q_bytes,
                    safe_row.to(Int64) * q_stride_row_bytes
                    + (head_base + head).to(Int64) * Int64(self.qk_dim * 2)
                    + (block * Int32(32)).to(Int64),
                )
                w0, w1, w2, w3 = ld_global_nc_v4_u32(src)
                w4, w5, w6, w7 = ld_global_nc_v4_u32(src + Int64(16))
                row_base = (
                    q_addr
                    + group * Int32(HEADS_PER_TILE * self.q_row_bytes)
                    + head * Int32(self.q_row_bytes)
                )
                perm_blocks: cutlass.Constexpr = (
                    (LATENT_DIM + self.rope_dim) // 16
                    if self.is_i8_rope
                    else (LATENT_DIM // 16)
                )
                if block < Int32(perm_blocks):
                    grp = block >> Int32(2)
                    l = block & Int32(3)
                    tile0 = row_base + grp * Int32(128) + l * Int32(4)
                    st_shared_u32(tile0, w0)
                    st_shared_u32(tile0 + Int32(16), w1)
                    st_shared_u32(tile0 + Int32(32), w2)
                    st_shared_u32(tile0 + Int32(48), w3)
                    st_shared_u32(tile0 + Int32(64), w4)
                    st_shared_u32(tile0 + Int32(80), w5)
                    st_shared_u32(tile0 + Int32(96), w6)
                    st_shared_u32(tile0 + Int32(112), w7)
                else:
                    dst = row_base + block * Int32(32)
                    st_shared_v4_u32(dst, w0, w1, w2, w3)
                    st_shared_v4_u32(dst + Int32(16), w4, w5, w6, w7)
                unit += Int32(group_threads)

    @cute.jit
    def _scores_unified_pair(
        self,
        q_addr: Int32,
        s_kv: Int32,
        first_in_half: Int32,
        lane: Int32,
        *,
        single_query: cutlass.Constexpr = False,
    ):
        """Sixteen heads x 8 candidates for queries ``q0`` (and ``q1``)."""
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_col_bytes = (lane >> Int32(4)) * Int32(16)
        q0_lane = q_addr + a_row * Int32(self.q_row_bytes) + a_col_bytes
        q1_lane = q0_lane + Int32(HEADS_PER_TILE * self.q_row_bytes)

        kv_row_addr = s_kv + (first_in_half + gid) * Int32(self.record_bytes)
        c0 = first_in_half + tid * Int32(2)
        sc_base = s_kv + c0 * Int32(self.record_bytes) + Int32(self.scales_offset)

        qk0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        qk1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]

        # Vectorized preload of all 8 group FP16 scales (c0, c0+1) and 8 ZPs.
        sca0, sca1, sca2, sca3 = ld_shared_v4_u32(sc_base)
        scb0, scb1, scb2, scb3 = ld_shared_v4_u32(sc_base + Int32(self.record_bytes))
        sca = (sca0, sca1, sca2, sca3)
        scb = (scb0, scb1, scb2, scb3)
        if cutlass.const_expr(not self.is_i4):
            zpa, zpb = ld_shared_v2_u32(kv_row_addr + Int32(self.zps_offset))
            zp_words = (zpa, zpb)
        else:
            zp_all = ld_shared_u32(kv_row_addr + Int32(self.zps_offset))

        for grp in cutlass.range_constexpr(LATENT_GROUPS):
            t0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
            t1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
            if cutlass.const_expr(not self.is_i4):
                zp = (zp_words[grp >> 2] >> Uint32((grp & 3) * 8)) & Uint32(0xFF)
                fmz = zp_to_magic_f32(zp)
                u0, u1, u2, u3 = ld_shared_v4_u32(
                    kv_row_addr + Int32(grp * 64) + tid * Int32(16)
                )
                k_words = (u0, u1, u2, u3)
                for ks in cutlass.range_constexpr(4):
                    b0, b1 = u8x4_asym_sub_zp_fmz_to_bf16x2x2(k_words[ks], fmz)
                    q_off: cutlass.Constexpr = (grp * 4 + ks) * 32
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q0_lane + Int32(q_off))
                    t0[0], t0[1], t0[2], t0[3] = mma_m16n8k16_f32_bf16(
                        t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b0, b1
                    )
                    if cutlass.const_expr(not single_query):
                        a0_1, a1_1, a2_1, a3_1 = ldmatrix_m8n8x4_b16(q1_lane + Int32(q_off))
                        t1[0], t1[1], t1[2], t1[3] = mma_m16n8k16_f32_bf16(
                            t1[0], t1[1], t1[2], t1[3], a0_1, a1_1, a2_1, a3_1, b0, b1
                        )
            else:
                zp = (zp_all >> Uint32(grp * 4)) & Uint32(0xF)
                fmz = zp_to_magic_f32(zp)
                u0, u1 = ld_shared_v2_u32(
                    kv_row_addr + Int32(grp * 32) + tid * Int32(8)
                )
                b00, b01, b10, b11 = u4x8_asym_sub_zp_fmz_to_bf16x2x4(u0, fmz)
                b_pair0 = ((b00, b01), (b10, b11))
                for ks in cutlass.range_constexpr(2):
                    q_off: cutlass.Constexpr = (grp * 4 + ks) * 32
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q0_lane + Int32(q_off))
                    t0[0], t0[1], t0[2], t0[3] = mma_m16n8k16_f32_bf16(
                        t0[0], t0[1], t0[2], t0[3],
                        a0, a1, a2, a3, b_pair0[ks][0], b_pair0[ks][1],
                    )
                    if cutlass.const_expr(not single_query):
                        a0_1, a1_1, a2_1, a3_1 = ldmatrix_m8n8x4_b16(q1_lane + Int32(q_off))
                        t1[0], t1[1], t1[2], t1[3] = mma_m16n8k16_f32_bf16(
                            t1[0], t1[1], t1[2], t1[3],
                            a0_1, a1_1, a2_1, a3_1, b_pair0[ks][0], b_pair0[ks][1],
                        )
                b20, b21, b30, b31 = u4x8_asym_sub_zp_fmz_to_bf16x2x4(u1, fmz)
                b_pair1 = ((b20, b21), (b30, b31))
                for ks in cutlass.range_constexpr(2):
                    q_off: cutlass.Constexpr = (grp * 4 + 2 + ks) * 32
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q0_lane + Int32(q_off))
                    t0[0], t0[1], t0[2], t0[3] = mma_m16n8k16_f32_bf16(
                        t0[0], t0[1], t0[2], t0[3],
                        a0, a1, a2, a3, b_pair1[ks][0], b_pair1[ks][1],
                    )
                    if cutlass.const_expr(not single_query):
                        a0_1, a1_1, a2_1, a3_1 = ldmatrix_m8n8x4_b16(q1_lane + Int32(q_off))
                        t1[0], t1[1], t1[2], t1[3] = mma_m16n8k16_f32_bf16(
                            t1[0], t1[1], t1[2], t1[3],
                            a0_1, a1_1, a2_1, a3_1, b_pair1[ks][0], b_pair1[ks][1],
                        )

            w_idx: cutlass.Constexpr = grp >> 1
            if cutlass.const_expr((grp & 1) == 0):
                s0 = cvt_f16_bits_to_f32(sca[w_idx] & Uint32(0xFFFF))
                s1 = cvt_f16_bits_to_f32(scb[w_idx] & Uint32(0xFFFF))
            else:
                s0 = cvt_f16_bits_to_f32(sca[w_idx] >> Uint32(16))
                s1 = cvt_f16_bits_to_f32(scb[w_idx] >> Uint32(16))
            qk0[0] = qk0[0] + t0[0] * s0
            qk0[1] = qk0[1] + t0[1] * s1
            qk0[2] = qk0[2] + t0[2] * s0
            qk0[3] = qk0[3] + t0[3] * s1
            if cutlass.const_expr(not single_query):
                qk1[0] = qk1[0] + t1[0] * s0
                qk1[1] = qk1[1] + t1[1] * s1
                qk1[2] = qk1[2] + t1[2] * s0
                qk1[3] = qk1[3] + t1[3] * s1

        if cutlass.const_expr(self.has_rope):
            if cutlass.const_expr(self.is_i8_rope):
                rope_sc, rope_off = ld_shared_v2_f32(
                    kv_row_addr + Int32(self.rope_meta_offset)
                )
                r0, r1, r2, r3 = ld_shared_v4_u32(
                    kv_row_addr + Int32(self.rope_offset) + tid * Int32(16)
                )
                r_words = (r0, r1, r2, r3)
                for ks in cutlass.range_constexpr(4):
                    b0, b1 = u8x4_rope_to_bf16x2x2(r_words[ks], rope_sc, rope_off)
                    q_off: cutlass.Constexpr = (LATENT_DIM * 2) + ks * 32
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q0_lane + Int32(q_off))
                    qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
                        qk0[0], qk0[1], qk0[2], qk0[3], a0, a1, a2, a3, b0, b1
                    )
                    if cutlass.const_expr(not single_query):
                        a0_1, a1_1, a2_1, a3_1 = ldmatrix_m8n8x4_b16(q1_lane + Int32(q_off))
                        qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                            qk1[0], qk1[1], qk1[2], qk1[3], a0_1, a1_1, a2_1, a3_1, b0, b1
                        )
            else:
                b_row = lane & Int32(7)
                b_col = (lane >> Int32(3)) * Int32(16)
                k_lane = s_kv + (first_in_half + b_row) * Int32(self.record_bytes) + b_col
                for slab in cutlass.range_constexpr(2):
                    k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(
                        k_lane + Int32(self.rope_offset + slab * 64)
                    )
                    k_slab = (k0, k1, k2, k3)
                    for half in cutlass.range_constexpr(2):
                        b0 = k_slab[half * 2]
                        b1 = k_slab[half * 2 + 1]
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                            q0_lane + Int32((LATENT_DIM + slab * 32 + half * 16) * 2)
                        )
                        qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
                            qk0[0], qk0[1], qk0[2], qk0[3], a0, a1, a2, a3, b0, b1
                        )
                        if cutlass.const_expr(not single_query):
                            a0_1, a1_1, a2_1, a3_1 = ldmatrix_m8n8x4_b16(
                                q1_lane + Int32((LATENT_DIM + slab * 32 + half * 16) * 2)
                            )
                            qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                                qk1[0], qk1[1], qk1[2], qk1[3],
                                a0_1, a1_1, a2_1, a3_1, b0, b1,
                            )
        return qk0, qk1

    @cute.jit
    def _stage_scale_zp(
        self,
        kv_base: Int32,
        red_addr: Int32,
        hc_byte_off: Int32,
        warp_id: Int32,
        lane: Int32,
    ):
        """All 8 warps copy 8 groups x 32 tokens of (scale_u16, zp_u8) into ``red_addr[1024..2560)``."""
        row_s = kv_base + lane * Int32(self.record_bytes)
        sc = ld_shared_u16_zext(row_s + Int32(self.scales_offset) + warp_id * Int32(2))
        st_shared_u16(
            red_addr + hc_byte_off + warp_id * Int32(64) + lane * Int32(2), sc
        )
        if cutlass.const_expr(not self.is_i4):
            zp = ld_shared_u8_zext(row_s + Int32(self.zps_offset) + warp_id)
        else:
            zp_b = ld_shared_u8_zext(
                row_s + Int32(self.zps_offset) + (warp_id >> Int32(1))
            )
            zp = (zp_b >> Uint32((warp_id & Int32(1)) * Int32(4))) & Uint32(0xF)
        st_shared_u8(
            red_addr + hc_byte_off + Int32(512) + warp_id * Int32(32) + lane,
            zp.to(cutlass.Uint8),
        )

    @cute.jit
    def _pv_step(
        self,
        acc_tuple,
        v_regs,
        p_tuple,
        red_addr: Int32,
        warp_id: Int32,
        tid: Int32,
        *,
        ks: cutlass.Constexpr,
    ):
        """One 16-token PV step over ``v_regs`` for 1, 2, or 4 queries."""
        hc: cutlass.Constexpr = ks >> 1
        ks_tok: cutlass.Constexpr = (ks & 1) * 16
        sc_addr = (
            red_addr
            + Int32(1024 + hc * 768 + ks_tok * 2)
            + warp_id * Int32(64)
            + tid * Int32(4)
        )
        zp_addr = (
            red_addr
            + Int32(1024 + hc * 768 + 512 + ks_tok)
            + warp_id * Int32(32)
            + tid * Int32(2)
        )
        sc01 = ld_shared_u32(sc_addr)
        sc23 = ld_shared_u32(sc_addr + Int32(16))
        s0 = cvt_f16_bits_to_f32(sc01 & Uint32(0xFFFF))
        s1 = cvt_f16_bits_to_f32(sc01 >> Uint32(16))
        s2 = cvt_f16_bits_to_f32(sc23 & Uint32(0xFFFF))
        s3 = cvt_f16_bits_to_f32(sc23 >> Uint32(16))

        zp01 = ld_shared_u16_zext(zp_addr)
        zp23 = ld_shared_u16_zext(zp_addr + Int32(8))
        fmz0 = zp_to_magic_f32(zp01 & Uint32(0xFF))
        fmz1 = zp_to_magic_f32(zp01 >> Uint32(8))
        fmz2 = zp_to_magic_f32(zp23 & Uint32(0xFF))
        fmz3 = zp_to_magic_f32(zp23 >> Uint32(8))

        nq: cutlass.Constexpr = len(acc_tuple)
        if cutlass.const_expr(not self.is_i4):
            for b in cutlass.range_constexpr(4):
                f0, f1 = v_regs[b]
                b0, b1 = u8x4_per_elem_asym_fmz_to_bf16x2x2(
                    f0, s0, s1, s2, s3, fmz0, fmz1, fmz2, fmz3
                )
                b2, b3 = u8x4_per_elem_asym_fmz_to_bf16x2x2(
                    f1, s0, s1, s2, s3, fmz0, fmz1, fmz2, fmz3
                )
                n0 = b * 2
                n1 = b * 2 + 1
                for qi in cutlass.range_constexpr(nq):
                    ac = acc_tuple[qi]
                    pq = p_tuple[qi]
                    ac[n0 * 4], ac[n0 * 4 + 1], ac[n0 * 4 + 2], ac[n0 * 4 + 3] = (
                        mma_m16n8k16_f32_bf16(
                            ac[n0 * 4], ac[n0 * 4 + 1], ac[n0 * 4 + 2], ac[n0 * 4 + 3],
                            pq[0], pq[1], pq[2], pq[3], b0, b1,
                        )
                    )
                    ac[n1 * 4], ac[n1 * 4 + 1], ac[n1 * 4 + 2], ac[n1 * 4 + 3] = (
                        mma_m16n8k16_f32_bf16(
                            ac[n1 * 4], ac[n1 * 4 + 1], ac[n1 * 4 + 2], ac[n1 * 4 + 3],
                            pq[0], pq[1], pq[2], pq[3], b2, b3,
                        )
                    )
        else:
            for p_idx in cutlass.range_constexpr(4):
                b: cutlass.Constexpr = p_idx // 2
                w_idx: cutlass.Constexpr = p_idx % 2
                code = v_regs[b][w_idx]
                lo_code = code & Uint32(0x0F0F0F0F)
                hi_code = (code >> Uint32(4)) & Uint32(0x0F0F0F0F)
                vb_e0, vb_e1 = u8x4_per_elem_asym_fmz_to_bf16x2x2(
                    lo_code, s0, s1, s2, s3, fmz0, fmz1, fmz2, fmz3
                )
                ev: cutlass.Constexpr = p_idx * 2
                for qi in cutlass.range_constexpr(nq):
                    ac = acc_tuple[qi]
                    pq = p_tuple[qi]
                    ac[ev * 4], ac[ev * 4 + 1], ac[ev * 4 + 2], ac[ev * 4 + 3] = (
                        mma_m16n8k16_f32_bf16(
                            ac[ev * 4], ac[ev * 4 + 1], ac[ev * 4 + 2], ac[ev * 4 + 3],
                            pq[0], pq[1], pq[2], pq[3], vb_e0, vb_e1,
                        )
                    )
                vb_o0, vb_o1 = u8x4_per_elem_asym_fmz_to_bf16x2x2(
                    hi_code, s0, s1, s2, s3, fmz0, fmz1, fmz2, fmz3
                )
                od: cutlass.Constexpr = p_idx * 2 + 1
                for qi in cutlass.range_constexpr(nq):
                    ac = acc_tuple[qi]
                    pq = p_tuple[qi]
                    ac[od * 4], ac[od * 4 + 1], ac[od * 4 + 2], ac[od * 4 + 3] = (
                        mma_m16n8k16_f32_bf16(
                            ac[od * 4], ac[od * 4 + 1], ac[od * 4 + 2], ac[od * 4 + 3],
                            pq[0], pq[1], pq[2], pq[3], vb_o0, vb_o1,
                        )
                    )
        return acc_tuple

    @cute.jit
    def _store_row_output(
        self,
        acc_frag,
        t0: Float32,
        t1: Float32,
        stat_m0: Float32,
        stat_m1: Float32,
        query_row: Int32,
        head_base: Int32,
        warp_id: Int32,
        gid: Int32,
        tid: Int32,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        *,
        lse_warp: cutlass.Constexpr,
    ):
        inv0 = Float32(0.0)
        inv1 = Float32(0.0)
        if t0 > Float32(0.0):
            inv0 = Float32(1.0) / t0
        if t1 > Float32(0.0):
            inv1 = Float32(1.0) / t1
        h0 = head_base + gid
        h1 = h0 + Int32(8)
        if cutlass.const_expr(not self.is_i4):
            col_off = (warp_id * Int32(GROUP) + tid * Int32(2)).to(Int64)
            out0 = get_ptr_as_int64(
                output,
                (query_row.to(Int64) * Int64(self.num_heads) + h0.to(Int64))
                * Int64(VALUE_DIM)
                + col_off,
            )
            out1 = out0 + Int64(8 * VALUE_DIM * 2)
            for j in cutlass.range_constexpr(8):
                st_global_u32(
                    out0 + Int64(j * 16),
                    pack_f32x2_to_bfloat2(acc_frag[j * 4] * inv0, acc_frag[j * 4 + 1] * inv0),
                )
                st_global_u32(
                    out1 + Int64(j * 16),
                    pack_f32x2_to_bfloat2(acc_frag[j * 4 + 2] * inv1, acc_frag[j * 4 + 3] * inv1),
                )
        else:
            col_off = (warp_id * Int32(GROUP)).to(Int64)
            out0 = get_ptr_as_int64(
                output,
                (query_row.to(Int64) * Int64(self.num_heads) + h0.to(Int64))
                * Int64(VALUE_DIM)
                + col_off,
            )
            out1 = out0 + Int64(8 * VALUE_DIM * 2)
            for p in cutlass.range_constexpr(4):
                ev: cutlass.Constexpr = p * 2
                od: cutlass.Constexpr = p * 2 + 1
                lane_byte = Int64(p * 32) + (tid * Int32(8)).to(Int64)
                st_global_u32(
                    out0 + lane_byte,
                    pack_f32x2_to_bfloat2(acc_frag[ev * 4] * inv0, acc_frag[od * 4] * inv0),
                )
                st_global_u32(
                    out0 + lane_byte + Int64(4),
                    pack_f32x2_to_bfloat2(acc_frag[ev * 4 + 1] * inv0, acc_frag[od * 4 + 1] * inv0),
                )
                st_global_u32(
                    out1 + lane_byte,
                    pack_f32x2_to_bfloat2(acc_frag[ev * 4 + 2] * inv1, acc_frag[od * 4 + 2] * inv1),
                )
                st_global_u32(
                    out1 + lane_byte + Int64(4),
                    pack_f32x2_to_bfloat2(acc_frag[ev * 4 + 3] * inv1, acc_frag[od * 4 + 3] * inv1),
                )
        if warp_id == Int32(lse_warp) and tid == Int32(0):
            lse0 = Float32(-Float32.inf)
            lse1 = Float32(-Float32.inf)
            if t0 > Float32(0.0):
                lse0 = (log2_approx(t0) + stat_m0) * Float32(_LN2)
            if t1 > Float32(0.0):
                lse1 = (log2_approx(t1) + stat_m1) * Float32(_LN2)
            final_lse[query_row, h0] = lse0
            final_lse[query_row, h1] = lse1

    @cute.jit
    def _issue_kv_half_chunk(
        self,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        table_base: Int64,
        page_stride_bytes: Int64,
        cache_length: Int32,
        token_begin: Int32,
        dst: Int32,
        full_mbar,
        lane: Int32,
    ):
        if lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_mbar, Int32(32 * self.record_bytes)
            )
        if token_begin + Int32(32) <= cache_length:
            if lane == Int32(0):
                page = token_begin // Int32(self.page_size)
                physical = Int32(page_table[table_base + page.to(Int64)])
                src = get_ptr_as_int64(
                    cache_bytes,
                    physical.to(Int64) * page_stride_bytes
                    + (token_begin - page * Int32(self.page_size)).to(Int64)
                    * Int64(self.record_bytes),
                )
                cp_async_bulk_g2s_mbar(
                    dst, src, Int32(32 * self.record_bytes),
                    shared_ptr_to_u32(full_mbar),
                )
        else:
            token = token_begin + lane
            if token >= cache_length:
                token = Int32(0)
            page = token // Int32(self.page_size)
            physical = Int32(page_table[table_base + page.to(Int64)])
            src = get_ptr_as_int64(
                cache_bytes,
                physical.to(Int64) * page_stride_bytes
                + (token - page * Int32(self.page_size)).to(Int64)
                * Int64(self.record_bytes),
            )
            cp_async_bulk_g2s_mbar(
                dst + lane * Int32(self.record_bytes), src, Int32(self.record_bytes),
                shared_ptr_to_u32(full_mbar),
            )

    # ------------------------------------------------------------ main loops
    @cute.jit
    def _run_unified_quad(
        self,
        q_addr: Int32,
        kv_base: Int32,
        red_addr: Int32,
        mbar_base,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        table_base: Int64,
        page_stride_bytes: Int64,
        cache_length: Int32,
        active_chunks: Int32,
        visible_end_0: Int32,
        visible_end_1: Int32,
        visible_end_2: Int32,
        visible_end_3: Int32,
        query_row_0: Int32,
        query_valid_0: Int32,
        query_valid_1: Int32,
        query_valid_2: Int32,
        query_valid_3: Int32,
        head_base: Int32,
        warp_id: Int32,
        lane: Int32,
        scale_log2: Float32,
        output: cute.Tensor,
        final_lse: cute.Tensor,
    ):
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        sub = warp_id & Int32(1)
        q_pair = warp_id >> Int32(2)
        w_sub = warp_id & Int32(3)
        first_in_half_h0 = w_sub * Int32(8)
        first_in_half_h1 = (w_sub ^ Int32(1)) * Int32(8)
        s_my = w_sub >> Int32(1)
        q_pair_addr = q_addr + q_pair * Int32(2 * HEADS_PER_TILE * self.q_row_bytes)

        vis_a = visible_end_0
        vis_b = visible_end_1
        if q_pair != Int32(0):
            vis_a = visible_end_2
            vis_b = visible_end_3

        acc0_frag = cute.make_rmem_tensor(32, Float32)
        acc1_frag = cute.make_rmem_tensor(32, Float32)
        acc2_frag = cute.make_rmem_tensor(32, Float32)
        acc3_frag = cute.make_rmem_tensor(32, Float32)
        for i in cutlass.range_constexpr(32):
            acc0_frag[i] = Float32(0.0)
            acc1_frag[i] = Float32(0.0)
            acc2_frag[i] = Float32(0.0)
            acc3_frag[i] = Float32(0.0)

        stat_m0_q0 = Float32(_MASK)
        stat_m1_q0 = Float32(_MASK)
        stat_m0_q1 = Float32(_MASK)
        stat_m1_q1 = Float32(_MASK)
        stat_m0_q2 = Float32(_MASK)
        stat_m1_q2 = Float32(_MASK)
        stat_m0_q3 = Float32(_MASK)
        stat_m1_q3 = Float32(_MASK)

        stat_l0_a = Float32(0.0)
        stat_l1_a = Float32(0.0)
        stat_l0_b = Float32(0.0)
        stat_l1_b = Float32(0.0)

        l16 = lane & Int32(15)
        v_row = (
            (l16 & Int32(1))
            | ((l16 & Int32(12)) >> Int32(1))
            | ((l16 & Int32(2)) << Int32(2))
        )
        v_grp_bytes: cutlass.Constexpr = 32 if self.is_i4 else 64
        v_col_off = warp_id * Int32(v_grp_bytes)
        v_lane0 = kv_base + v_row * Int32(self.record_bytes) + v_col_off
        v_lane1 = v_lane0 + Int32(16 * self.record_bytes)
        v_iters: cutlass.Constexpr = 2 if self.is_i4 else 4

        phase = Int32(0)
        for local in cutlass.range(active_chunks, unroll=1):
            chunk_begin = Int32(local) * Int32(64)

            # --- Half-Chunk 0 (records 0..31) ---
            cute.arch.mbarrier_wait(mbar_base + Int32(0), phase=phase)
            qk_h0_a, qk_h0_b = self._scores_unified_pair(
                q_pair_addr, kv_base, first_in_half_h0, lane, single_query=False
            )
            v0_regs = []
            v1_regs = []
            for b in cutlass.range_constexpr(v_iters):
                v0_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane0 + Int32(b * 16)))
                v1_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane1 + Int32(b * 16)))
            self._stage_scale_zp(kv_base, red_addr, Int32(1024), warp_id, lane)

            cute.arch.barrier(barrier_id=2, number_of_threads=256)
            if warp_id == Int32(0):
                self._issue_kv_half_chunk(
                    cache_bytes, page_table, table_base, page_stride_bytes,
                    cache_length, chunk_begin + Int32(32), kv_base, mbar_base + Int32(1), lane,
                )

            c0 = chunk_begin + first_in_half_h0 + tid * Int32(2)
            if c0 >= vis_a:
                qk_h0_a[0] = Float32(_MASK)
                qk_h0_a[2] = Float32(_MASK)
            if c0 + Int32(1) >= vis_a:
                qk_h0_a[1] = Float32(_MASK)
                qk_h0_a[3] = Float32(_MASK)
            for r in cutlass.range_constexpr(4):
                qk_h0_a[r] = qk_h0_a[r] * scale_log2
            if c0 >= vis_b:
                qk_h0_b[0] = Float32(_MASK)
                qk_h0_b[2] = Float32(_MASK)
            if c0 + Int32(1) >= vis_b:
                qk_h0_b[1] = Float32(_MASK)
                qk_h0_b[3] = Float32(_MASK)
            for r in cutlass.range_constexpr(4):
                qk_h0_b[r] = qk_h0_b[r] * scale_log2

            # --- Half-Chunk 1 (records 32..63) ---
            cute.arch.mbarrier_wait(mbar_base + Int32(1), phase=phase)
            phase ^= Int32(1)
            qk_h1_a, qk_h1_b = self._scores_unified_pair(
                q_pair_addr, kv_base, first_in_half_h1, lane, single_query=False
            )
            v2_regs = []
            v3_regs = []
            for b in cutlass.range_constexpr(v_iters):
                v2_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane0 + Int32(b * 16)))
                v3_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane1 + Int32(b * 16)))
            self._stage_scale_zp(kv_base, red_addr, Int32(1792), warp_id, lane)

            c1 = chunk_begin + Int32(32) + first_in_half_h1 + tid * Int32(2)
            if c1 >= vis_a:
                qk_h1_a[0] = Float32(_MASK)
                qk_h1_a[2] = Float32(_MASK)
            if c1 + Int32(1) >= vis_a:
                qk_h1_a[1] = Float32(_MASK)
                qk_h1_a[3] = Float32(_MASK)
            for r in cutlass.range_constexpr(4):
                qk_h1_a[r] = qk_h1_a[r] * scale_log2
            mx0_a = fmax_f32(fmax_f32(qk_h0_a[0], qk_h0_a[1]), fmax_f32(qk_h1_a[0], qk_h1_a[1]))
            mx1_a = fmax_f32(fmax_f32(qk_h0_a[2], qk_h0_a[3]), fmax_f32(qk_h1_a[2], qk_h1_a[3]))
            for off in (1, 2):
                mx0_a = fmax_f32(mx0_a, cute.arch.shuffle_sync_bfly(mx0_a, offset=off))
                mx1_a = fmax_f32(mx1_a, cute.arch.shuffle_sync_bfly(mx1_a, offset=off))

            if c1 >= vis_b:
                qk_h1_b[0] = Float32(_MASK)
                qk_h1_b[2] = Float32(_MASK)
            if c1 + Int32(1) >= vis_b:
                qk_h1_b[1] = Float32(_MASK)
                qk_h1_b[3] = Float32(_MASK)
            for r in cutlass.range_constexpr(4):
                qk_h1_b[r] = qk_h1_b[r] * scale_log2
            mx0_b = fmax_f32(fmax_f32(qk_h0_b[0], qk_h0_b[1]), fmax_f32(qk_h1_b[0], qk_h1_b[1]))
            mx1_b = fmax_f32(fmax_f32(qk_h0_b[2], qk_h0_b[3]), fmax_f32(qk_h1_b[2], qk_h1_b[3]))
            for off in (1, 2):
                mx0_b = fmax_f32(mx0_b, cute.arch.shuffle_sync_bfly(mx0_b, offset=off))
                mx1_b = fmax_f32(mx1_b, cute.arch.shuffle_sync_bfly(mx1_b, offset=off))

            if tid == Int32(0):
                dst_red = red_addr + (q_pair * Int32(32) + w_sub * Int32(8) + gid) * Int32(16)
                st_shared_v4_f32(dst_red, mx0_a, mx1_a, mx0_b, mx1_b)

            # Barrier A: HC1 KV reads + scale/zp + row-max writes complete!
            cute.arch.barrier(barrier_id=2, number_of_threads=256)

            bm0_q0 = stat_m0_q0
            bm1_q0 = stat_m1_q0
            bm0_q1 = stat_m0_q1
            bm1_q1 = stat_m1_q1
            bm0_q2 = stat_m0_q2
            bm1_q2 = stat_m1_q2
            bm0_q3 = stat_m0_q3
            bm1_q3 = stat_m1_q3
            base_r = red_addr + gid * Int32(16)
            for w in cutlass.range_constexpr(4):
                m0_0, m1_0, m0_1, m1_1 = ld_shared_v4_f32(base_r + Int32(w * 128))
                m0_2, m1_2, m0_3, m1_3 = ld_shared_v4_f32(base_r + Int32(512 + w * 128))
                bm0_q0 = fmax_f32(bm0_q0, m0_0)
                bm1_q0 = fmax_f32(bm1_q0, m1_0)
                bm0_q1 = fmax_f32(bm0_q1, m0_1)
                bm1_q1 = fmax_f32(bm1_q1, m1_1)
                bm0_q2 = fmax_f32(bm0_q2, m0_2)
                bm1_q2 = fmax_f32(bm1_q2, m1_2)
                bm0_q3 = fmax_f32(bm0_q3, m0_3)
                bm1_q3 = fmax_f32(bm1_q3, m1_3)

            if chunk_begin >= visible_end_0:
                bm0_q0 = stat_m0_q0
                bm1_q0 = stat_m1_q0
            if chunk_begin >= visible_end_1:
                bm0_q1 = stat_m0_q1
                bm1_q1 = stat_m1_q1
            if chunk_begin >= visible_end_2:
                bm0_q2 = stat_m0_q2
                bm1_q2 = stat_m1_q2
            if chunk_begin >= visible_end_3:
                bm0_q3 = stat_m0_q3
                bm1_q3 = stat_m1_q3

            alpha0_q0 = exp2_approx(stat_m0_q0 - bm0_q0)
            alpha1_q0 = exp2_approx(stat_m1_q0 - bm1_q0)
            alpha0_q1 = exp2_approx(stat_m0_q1 - bm0_q1)
            alpha1_q1 = exp2_approx(stat_m1_q1 - bm1_q1)
            alpha0_q2 = exp2_approx(stat_m0_q2 - bm0_q2)
            alpha1_q2 = exp2_approx(stat_m1_q2 - bm1_q2)
            alpha0_q3 = exp2_approx(stat_m0_q3 - bm0_q3)
            alpha1_q3 = exp2_approx(stat_m1_q3 - bm1_q3)

            stat_m0_q0 = bm0_q0
            stat_m1_q0 = bm1_q0
            stat_m0_q1 = bm0_q1
            stat_m1_q1 = bm1_q1
            stat_m0_q2 = bm0_q2
            stat_m1_q2 = bm1_q2
            stat_m0_q3 = bm0_q3
            stat_m1_q3 = bm1_q3

            bm0_a = bm0_q0
            bm1_a = bm1_q0
            bm0_b = bm0_q1
            bm1_b = bm1_q1
            alpha0_a = alpha0_q0
            alpha1_a = alpha1_q0
            alpha0_b = alpha0_q1
            alpha1_b = alpha1_q1
            if q_pair != Int32(0):
                bm0_a = bm0_q2
                bm1_a = bm1_q2
                bm0_b = bm0_q3
                bm1_b = bm1_q3
                alpha0_a = alpha0_q2
                alpha1_a = alpha1_q2
                alpha0_b = alpha0_q3
                alpha1_b = alpha1_q3

            prob_h0_a = [
                exp2_approx(qk_h0_a[0] - bm0_a),
                exp2_approx(qk_h0_a[1] - bm0_a),
                exp2_approx(qk_h0_a[2] - bm1_a),
                exp2_approx(qk_h0_a[3] - bm1_a),
            ]
            prob_h1_a = [
                exp2_approx(qk_h1_a[0] - bm0_a),
                exp2_approx(qk_h1_a[1] - bm0_a),
                exp2_approx(qk_h1_a[2] - bm1_a),
                exp2_approx(qk_h1_a[3] - bm1_a),
            ]
            if chunk_begin >= vis_a:
                for r in cutlass.range_constexpr(4):
                    prob_h0_a[r] = Float32(0.0)
                    prob_h1_a[r] = Float32(0.0)

            prob_h0_b = [
                exp2_approx(qk_h0_b[0] - bm0_b),
                exp2_approx(qk_h0_b[1] - bm0_b),
                exp2_approx(qk_h0_b[2] - bm1_b),
                exp2_approx(qk_h0_b[3] - bm1_b),
            ]
            prob_h1_b = [
                exp2_approx(qk_h1_b[0] - bm0_b),
                exp2_approx(qk_h1_b[1] - bm0_b),
                exp2_approx(qk_h1_b[2] - bm1_b),
                exp2_approx(qk_h1_b[3] - bm1_b),
            ]
            if chunk_begin >= vis_b:
                for r in cutlass.range_constexpr(4):
                    prob_h0_b[r] = Float32(0.0)
                    prob_h1_b[r] = Float32(0.0)

            acc0 = [acc0_frag[i] for i in range(32)]
            acc1 = [acc1_frag[i] for i in range(32)]
            acc2 = [acc2_frag[i] for i in range(32)]
            acc3 = [acc3_frag[i] for i in range(32)]
            for j in cutlass.range_constexpr(8):
                acc0[j * 4] = acc0[j * 4] * alpha0_q0
                acc0[j * 4 + 1] = acc0[j * 4 + 1] * alpha0_q0
                acc0[j * 4 + 2] = acc0[j * 4 + 2] * alpha1_q0
                acc0[j * 4 + 3] = acc0[j * 4 + 3] * alpha1_q0
                acc1[j * 4] = acc1[j * 4] * alpha0_q1
                acc1[j * 4 + 1] = acc1[j * 4 + 1] * alpha0_q1
                acc1[j * 4 + 2] = acc1[j * 4 + 2] * alpha1_q1
                acc1[j * 4 + 3] = acc1[j * 4 + 3] * alpha1_q1
                acc2[j * 4] = acc2[j * 4] * alpha0_q2
                acc2[j * 4 + 1] = acc2[j * 4 + 1] * alpha0_q2
                acc2[j * 4 + 2] = acc2[j * 4 + 2] * alpha1_q2
                acc2[j * 4 + 3] = acc2[j * 4 + 3] * alpha1_q2
                acc3[j * 4] = acc3[j * 4] * alpha0_q3
                acc3[j * 4 + 1] = acc3[j * 4 + 1] * alpha0_q3
                acc3[j * 4 + 2] = acc3[j * 4 + 2] * alpha1_q3
                acc3[j * 4 + 3] = acc3[j * 4 + 3] * alpha1_q3

            # Stage ALL 4 ks tiles of unscaled P (8,192 B <= 32 * 352 = 11,264 B) into kv_base[0..8192),
            # while each warp tracks its own linear softmax sum directly in registers (zero sum SMEM traffic).
            dst_p_h0 = (
                kv_base
                + s_my * Int32(2048)
                + q_pair * Int32(1024)
                + lane * Int32(16)
                + sub * Int32(8)
            )
            dst_p_h1 = (dst_p_h0 ^ Int32(8)) + Int32(4096)
            st_shared_u32(dst_p_h0, pack_f32x2_to_bfloat2(prob_h0_a[0], prob_h0_a[1]))
            st_shared_u32(dst_p_h0 + Int32(4), pack_f32x2_to_bfloat2(prob_h0_a[2], prob_h0_a[3]))
            st_shared_u32(dst_p_h0 + Int32(512), pack_f32x2_to_bfloat2(prob_h0_b[0], prob_h0_b[1]))
            st_shared_u32(dst_p_h0 + Int32(516), pack_f32x2_to_bfloat2(prob_h0_b[2], prob_h0_b[3]))

            st_shared_u32(dst_p_h1, pack_f32x2_to_bfloat2(prob_h1_a[0], prob_h1_a[1]))
            st_shared_u32(dst_p_h1 + Int32(4), pack_f32x2_to_bfloat2(prob_h1_a[2], prob_h1_a[3]))
            st_shared_u32(dst_p_h1 + Int32(512), pack_f32x2_to_bfloat2(prob_h1_b[0], prob_h1_b[1]))
            st_shared_u32(dst_p_h1 + Int32(516), pack_f32x2_to_bfloat2(prob_h1_b[2], prob_h1_b[3]))

            stat_l0_a = stat_l0_a * alpha0_a + (
                (prob_h0_a[0] + prob_h0_a[1]) + (prob_h1_a[0] + prob_h1_a[1])
            )
            stat_l1_a = stat_l1_a * alpha1_a + (
                (prob_h0_a[2] + prob_h0_a[3]) + (prob_h1_a[2] + prob_h1_a[3])
            )
            stat_l0_b = stat_l0_b * alpha0_b + (
                (prob_h0_b[0] + prob_h0_b[1]) + (prob_h1_b[0] + prob_h1_b[1])
            )
            stat_l1_b = stat_l1_b * alpha1_b + (
                (prob_h0_b[2] + prob_h0_b[3]) + (prob_h1_b[2] + prob_h1_b[3])
            )

            # Barrier B1: all unscaled P(ks=0..3) ready in kv_base[0..8192)!
            cute.arch.barrier(barrier_id=2, number_of_threads=256)

            src_p = kv_base + lane * Int32(16)
            p_q0 = ld_shared_v4_u32(src_p)
            p_q1 = ld_shared_v4_u32(src_p + Int32(512))
            p_q2 = ld_shared_v4_u32(src_p + Int32(1024))
            p_q3 = ld_shared_v4_u32(src_p + Int32(1536))
            acc0, acc1, acc2, acc3 = self._pv_step(
                (acc0, acc1, acc2, acc3), v0_regs, (p_q0, p_q1, p_q2, p_q3),
                red_addr, warp_id, tid, ks=0,
            )

            p_q0 = ld_shared_v4_u32(src_p + Int32(2048))
            p_q1 = ld_shared_v4_u32(src_p + Int32(2560))
            p_q2 = ld_shared_v4_u32(src_p + Int32(3072))
            p_q3 = ld_shared_v4_u32(src_p + Int32(3584))
            acc0, acc1, acc2, acc3 = self._pv_step(
                (acc0, acc1, acc2, acc3), v1_regs, (p_q0, p_q1, p_q2, p_q3),
                red_addr, warp_id, tid, ks=1,
            )

            p_q0 = ld_shared_v4_u32(src_p + Int32(4096))
            p_q1 = ld_shared_v4_u32(src_p + Int32(4608))
            p_q2 = ld_shared_v4_u32(src_p + Int32(5120))
            p_q3 = ld_shared_v4_u32(src_p + Int32(5632))
            acc0, acc1, acc2, acc3 = self._pv_step(
                (acc0, acc1, acc2, acc3), v2_regs, (p_q0, p_q1, p_q2, p_q3),
                red_addr, warp_id, tid, ks=2,
            )

            p_q0 = ld_shared_v4_u32(src_p + Int32(6144))
            p_q1 = ld_shared_v4_u32(src_p + Int32(6656))
            p_q2 = ld_shared_v4_u32(src_p + Int32(7168))
            p_q3 = ld_shared_v4_u32(src_p + Int32(7680))

            cute.arch.barrier(barrier_id=2, number_of_threads=256)
            if local + Int32(1) < active_chunks and warp_id == Int32(0):
                self._issue_kv_half_chunk(
                    cache_bytes, page_table, table_base, page_stride_bytes,
                    cache_length, chunk_begin + Int32(64), kv_base, mbar_base + Int32(0), lane,
                )

            acc0, acc1, acc2, acc3 = self._pv_step(
                (acc0, acc1, acc2, acc3), v3_regs, (p_q0, p_q1, p_q2, p_q3),
                red_addr, warp_id, tid, ks=3,
            )

            for i in cutlass.range_constexpr(32):
                acc0_frag[i] = acc0[i]
                acc1_frag[i] = acc1[i]
                acc2_frag[i] = acc2[i]
                acc3_frag[i] = acc3[i]

        for off in (1, 2):
            stat_l0_a = stat_l0_a + cute.arch.shuffle_sync_bfly(stat_l0_a, offset=off)
            stat_l1_a = stat_l1_a + cute.arch.shuffle_sync_bfly(stat_l1_a, offset=off)
            stat_l0_b = stat_l0_b + cute.arch.shuffle_sync_bfly(stat_l0_b, offset=off)
            stat_l1_b = stat_l1_b + cute.arch.shuffle_sync_bfly(stat_l1_b, offset=off)
        if tid == Int32(0):
            dst_l = red_addr + (q_pair * Int32(32) + w_sub * Int32(8) + gid) * Int32(16)
            st_shared_v4_f32(dst_l, stat_l0_a, stat_l1_a, stat_l0_b, stat_l1_b)
        cute.arch.barrier(barrier_id=2, number_of_threads=256)

        t0_q0, t1_q0 = Float32(0.0), Float32(0.0)
        t0_q1, t1_q1 = Float32(0.0), Float32(0.0)
        t0_q2, t1_q2 = Float32(0.0), Float32(0.0)
        t0_q3, t1_q3 = Float32(0.0), Float32(0.0)
        base_l = red_addr + gid * Int32(16)
        for w in cutlass.range_constexpr(4):
            l0_0, l1_0, l0_1, l1_1 = ld_shared_v4_f32(base_l + Int32(w * 128))
            l0_2, l1_2, l0_3, l1_3 = ld_shared_v4_f32(base_l + Int32(512 + w * 128))
            t0_q0 = t0_q0 + l0_0
            t1_q0 = t1_q0 + l1_0
            t0_q1 = t0_q1 + l0_1
            t1_q1 = t1_q1 + l1_1
            t0_q2 = t0_q2 + l0_2
            t1_q2 = t1_q2 + l1_2
            t0_q3 = t0_q3 + l0_3
            t1_q3 = t1_q3 + l1_3

        if query_valid_0 != Int32(0):
            self._store_row_output(
                acc0_frag, t0_q0, t1_q0, stat_m0_q0, stat_m1_q0,
                query_row_0, head_base, warp_id, gid, tid, output, final_lse, lse_warp=0,
            )
        if query_valid_1 != Int32(0):
            self._store_row_output(
                acc1_frag, t0_q1, t1_q1, stat_m0_q1, stat_m1_q1,
                query_row_0 + Int32(1), head_base, warp_id, gid, tid, output, final_lse, lse_warp=1,
            )
        if query_valid_2 != Int32(0):
            self._store_row_output(
                acc2_frag, t0_q2, t1_q2, stat_m0_q2, stat_m1_q2,
                query_row_0 + Int32(2), head_base, warp_id, gid, tid, output, final_lse, lse_warp=2,
            )
        if query_valid_3 != Int32(0):
            self._store_row_output(
                acc3_frag, t0_q3, t1_q3, stat_m0_q3, stat_m1_q3,
                query_row_0 + Int32(3), head_base, warp_id, gid, tid, output, final_lse, lse_warp=3,
            )

    @cute.jit
    def _run_unified_pair(
        self,
        q_addr: Int32,
        kv_addr0: Int32,
        red_addr: Int32,
        mbar_base,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        table_base: Int64,
        page_stride_bytes: Int64,
        cache_length: Int32,
        active_chunks: Int32,
        visible_end_0: Int32,
        visible_end_1: Int32,
        query_row_0: Int32,
        query_row_1: Int32,
        query_valid_0: Int32,
        query_valid_1: Int32,
        head_base: Int32,
        warp_id: Int32,
        lane: Int32,
        scale_log2: Float32,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        *,
        single_query: cutlass.Constexpr = False,
    ):
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        bw = warp_id >> Int32(1)
        sub = warp_id & Int32(1)
        first_in_half = (warp_id & Int32(3)) * Int32(8)

        kv_addr1 = q_addr + Int32(2 * HEADS_PER_TILE * self.q_row_bytes)
        p_addr = kv_addr1 + Int32(32 * self.record_bytes)
        sum_addr = p_addr + Int32(4096)

        acc0_frag = cute.make_rmem_tensor(32, Float32)
        acc1_frag = cute.make_rmem_tensor(32, Float32)
        for i in cutlass.range_constexpr(32):
            acc0_frag[i] = Float32(0.0)
            if cutlass.const_expr(not single_query):
                acc1_frag[i] = Float32(0.0)

        stat_m0_q0 = Float32(_MASK)
        stat_m1_q0 = Float32(_MASK)
        stat_m0_q1 = Float32(_MASK)
        stat_m1_q1 = Float32(_MASK)
        stat_l0_q0 = Float32(0.0)
        stat_l1_q0 = Float32(0.0)
        stat_l0_q1 = Float32(0.0)
        stat_l1_q1 = Float32(0.0)

        l16 = lane & Int32(15)
        v_row = (
            (l16 & Int32(1))
            | ((l16 & Int32(12)) >> Int32(1))
            | ((l16 & Int32(2)) << Int32(2))
        )
        v_grp_bytes: cutlass.Constexpr = 32 if self.is_i4 else 64
        v_col_off = warp_id * Int32(v_grp_bytes)
        v_lane0 = kv_addr0 + v_row * Int32(self.record_bytes) + v_col_off
        v_lane1 = v_lane0 + Int32(16 * self.record_bytes)
        v_lane2 = kv_addr1 + v_row * Int32(self.record_bytes) + v_col_off
        v_lane3 = v_lane2 + Int32(16 * self.record_bytes)
        v_iters: cutlass.Constexpr = 2 if self.is_i4 else 4

        q_pad_lane = (
            q_addr
            + (gid >> Int32(1)) * Int32(self.q_row_bytes)
            + Int32(self.qk_dim * 2)
            + (gid & Int32(1)) * Int32(8)
        )

        phase = Int32(0)
        for local in cutlass.range(active_chunks, unroll=1):
            chunk_begin = Int32(local) * Int32(64)
            s_wait = Int32(0)
            s_other = Int32(1)
            s_kv_score = kv_addr0
            if warp_id >= Int32(4):
                s_wait = Int32(1)
                s_other = Int32(0)
                s_kv_score = kv_addr1
            cute.arch.mbarrier_wait(mbar_base + s_wait, phase=phase)

            qk0, qk1 = self._scores_unified_pair(
                q_addr, s_kv_score, first_in_half, lane, single_query=single_query
            )

            cute.arch.mbarrier_wait(mbar_base + s_other, phase=phase)
            phase ^= Int32(1)

            v0_regs = []
            v1_regs = []
            v2_regs = []
            v3_regs = []
            for b in cutlass.range_constexpr(v_iters):
                v0_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane0 + Int32(b * 16)))
                v1_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane1 + Int32(b * 16)))
                v2_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane2 + Int32(b * 16)))
                v3_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane3 + Int32(b * 16)))
            self._stage_scale_zp(kv_addr0, red_addr, Int32(1024), warp_id, lane)
            self._stage_scale_zp(kv_addr1, red_addr, Int32(1792), warp_id, lane)

            c0 = chunk_begin + warp_id * Int32(8) + tid * Int32(2)
            if c0 >= visible_end_0:
                qk0[0] = Float32(_MASK)
                qk0[2] = Float32(_MASK)
            if c0 + Int32(1) >= visible_end_0:
                qk0[1] = Float32(_MASK)
                qk0[3] = Float32(_MASK)
            for r in cutlass.range_constexpr(4):
                qk0[r] = qk0[r] * scale_log2
            mx0_q0 = fmax_f32(qk0[0], qk0[1])
            mx1_q0 = fmax_f32(qk0[2], qk0[3])
            for off in (1, 2):
                mx0_q0 = fmax_f32(mx0_q0, cute.arch.shuffle_sync_bfly(mx0_q0, offset=off))
                mx1_q0 = fmax_f32(mx1_q0, cute.arch.shuffle_sync_bfly(mx1_q0, offset=off))

            if cutlass.const_expr(not single_query):
                if c0 >= visible_end_1:
                    qk1[0] = Float32(_MASK)
                    qk1[2] = Float32(_MASK)
                if c0 + Int32(1) >= visible_end_1:
                    qk1[1] = Float32(_MASK)
                    qk1[3] = Float32(_MASK)
                for r in cutlass.range_constexpr(4):
                    qk1[r] = qk1[r] * scale_log2
                mx0_q1 = fmax_f32(qk1[0], qk1[1])
                mx1_q1 = fmax_f32(qk1[2], qk1[3])
                for off in (1, 2):
                    mx0_q1 = fmax_f32(mx0_q1, cute.arch.shuffle_sync_bfly(mx0_q1, offset=off))
                    mx1_q1 = fmax_f32(mx1_q1, cute.arch.shuffle_sync_bfly(mx1_q1, offset=off))

            if tid == Int32(0):
                st_shared_f32(red_addr + (warp_id * Int32(16) + gid) * Int32(4), mx0_q0)
                st_shared_f32(red_addr + (warp_id * Int32(16) + gid + Int32(8)) * Int32(4), mx1_q0)
                if cutlass.const_expr(not single_query):
                    q_pad_w = q_pad_lane + warp_id * Int32(4 * self.q_row_bytes)
                    st_shared_f32(q_pad_w, mx0_q1)
                    st_shared_f32(q_pad_w + Int32(4), mx1_q1)

            cute.arch.barrier(barrier_id=2, number_of_threads=256)
            if local + Int32(1) < active_chunks:
                if warp_id == Int32(0):
                    self._issue_kv_half_chunk(
                        cache_bytes, page_table, table_base, page_stride_bytes,
                        cache_length, chunk_begin + Int32(64), kv_addr0, mbar_base + Int32(0), lane,
                    )
                if warp_id == Int32(1):
                    self._issue_kv_half_chunk(
                        cache_bytes, page_table, table_base, page_stride_bytes,
                        cache_length, chunk_begin + Int32(96), kv_addr1, mbar_base + Int32(1), lane,
                    )

            bm0_q0 = stat_m0_q0
            bm1_q0 = stat_m1_q0
            bm0_q1 = stat_m0_q1
            bm1_q1 = stat_m1_q1
            for w in cutlass.range_constexpr(8):
                bm0_q0 = fmax_f32(bm0_q0, ld_shared_f32(red_addr + Int32((w * 16) * 4) + gid * Int32(4)))
                bm1_q0 = fmax_f32(bm1_q0, ld_shared_f32(red_addr + Int32((w * 16 + 8) * 4) + gid * Int32(4)))
                if cutlass.const_expr(not single_query):
                    bm0_q1 = fmax_f32(bm0_q1, ld_shared_f32(q_pad_lane + Int32(w * 4 * self.q_row_bytes)))
                    bm1_q1 = fmax_f32(bm1_q1, ld_shared_f32(q_pad_lane + Int32(w * 4 * self.q_row_bytes + 4)))

            if cutlass.const_expr(not single_query):
                if chunk_begin >= visible_end_0:
                    bm0_q0 = stat_m0_q0
                    bm1_q0 = stat_m1_q0

            alpha0_q0 = exp2_approx(stat_m0_q0 - bm0_q0)
            alpha1_q0 = exp2_approx(stat_m1_q0 - bm1_q0)
            stat_m0_q0 = bm0_q0
            stat_m1_q0 = bm1_q0
            prob0 = [
                exp2_approx(qk0[0] - bm0_q0),
                exp2_approx(qk0[1] - bm0_q0),
                exp2_approx(qk0[2] - bm1_q0),
                exp2_approx(qk0[3] - bm1_q0),
            ]
            if cutlass.const_expr(not single_query):
                if chunk_begin >= visible_end_0:
                    for r in cutlass.range_constexpr(4):
                        prob0[r] = Float32(0.0)
                alpha0_q1 = exp2_approx(stat_m0_q1 - bm0_q1)
                alpha1_q1 = exp2_approx(stat_m1_q1 - bm1_q1)
                stat_m0_q1 = bm0_q1
                stat_m1_q1 = bm1_q1
                prob1 = [
                    exp2_approx(qk1[0] - bm0_q1),
                    exp2_approx(qk1[1] - bm0_q1),
                    exp2_approx(qk1[2] - bm1_q1),
                    exp2_approx(qk1[3] - bm1_q1),
                ]
            else:
                alpha0_q1 = Float32(1.0)
                alpha1_q1 = Float32(1.0)
                prob1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]

            acc0 = [acc0_frag[i] for i in range(32)]
            acc1 = [acc1_frag[i] for i in range(32)]
            for j in cutlass.range_constexpr(8):
                acc0[j * 4] = acc0[j * 4] * alpha0_q0
                acc0[j * 4 + 1] = acc0[j * 4 + 1] * alpha0_q0
                acc0[j * 4 + 2] = acc0[j * 4 + 2] * alpha1_q0
                acc0[j * 4 + 3] = acc0[j * 4 + 3] * alpha1_q0
                if cutlass.const_expr(not single_query):
                    acc1[j * 4] = acc1[j * 4] * alpha0_q1
                    acc1[j * 4 + 1] = acc1[j * 4 + 1] * alpha0_q1
                    acc1[j * 4 + 2] = acc1[j * 4 + 2] * alpha1_q1
                    acc1[j * 4 + 3] = acc1[j * 4 + 3] * alpha1_q1

            dst_p = p_addr + bw * Int32(1024) + lane * Int32(16) + sub * Int32(8)
            st_shared_u32(dst_p, pack_f32x2_to_bfloat2(prob0[0], prob0[1]))
            st_shared_u32(dst_p + Int32(4), pack_f32x2_to_bfloat2(prob0[2], prob0[3]))
            if cutlass.const_expr(not single_query):
                st_shared_u32(dst_p + Int32(512), pack_f32x2_to_bfloat2(prob1[0], prob1[1]))
                st_shared_u32(dst_p + Int32(516), pack_f32x2_to_bfloat2(prob1[2], prob1[3]))

            if sub == Int32(0):
                dst_sum = sum_addr + bw * Int32(512) + lane * Int32(16)
                st_shared_v4_f32(
                    dst_sum,
                    prob0[0] + prob0[1],
                    prob0[2] + prob0[3],
                    prob1[0] + prob1[1],
                    prob1[2] + prob1[3],
                )

            cute.arch.barrier(barrier_id=2, number_of_threads=256)

            if sub == Int32(1):
                src_sum = sum_addr + bw * Int32(512) + lane * Int32(16)
                s0_q0, s1_q0, s0_q1, s1_q1 = ld_shared_v4_f32(src_sum)
                stat_l0_q0 = stat_l0_q0 * alpha0_q0 + ((s0_q0 + prob0[0]) + prob0[1])
                stat_l1_q0 = stat_l1_q0 * alpha1_q0 + ((s1_q0 + prob0[2]) + prob0[3])
                if cutlass.const_expr(not single_query):
                    stat_l0_q1 = stat_l0_q1 * alpha0_q1 + ((s0_q1 + prob1[0]) + prob1[1])
                    stat_l1_q1 = stat_l1_q1 * alpha1_q1 + ((s1_q1 + prob1[2]) + prob1[3])

            src_p = p_addr + lane * Int32(16)
            p_all_v = (v0_regs, v1_regs, v2_regs, v3_regs)
            for ks in cutlass.range_constexpr(4):
                pq0 = ld_shared_v4_u32(src_p + Int32(ks * 1024))
                if cutlass.const_expr(single_query):
                    (acc0,) = self._pv_step((acc0,), p_all_v[ks], (pq0,), red_addr, warp_id, tid, ks=ks)
                else:
                    pq1 = ld_shared_v4_u32(src_p + Int32(ks * 1024 + 512))
                    acc0, acc1 = self._pv_step(
                        (acc0, acc1), p_all_v[ks], (pq0, pq1), red_addr, warp_id, tid, ks=ks
                    )

            for i in cutlass.range_constexpr(32):
                acc0_frag[i] = acc0[i]
                if cutlass.const_expr(not single_query):
                    acc1_frag[i] = acc1[i]

        l0_q0 = stat_l0_q0
        l1_q0 = stat_l1_q0
        l0_q1 = stat_l0_q1
        l1_q1 = stat_l1_q1
        for off in (1, 2):
            l0_q0 = l0_q0 + cute.arch.shuffle_sync_bfly(l0_q0, offset=off)
            l1_q0 = l1_q0 + cute.arch.shuffle_sync_bfly(l1_q0, offset=off)
            if cutlass.const_expr(not single_query):
                l0_q1 = l0_q1 + cute.arch.shuffle_sync_bfly(l0_q1, offset=off)
                l1_q1 = l1_q1 + cute.arch.shuffle_sync_bfly(l1_q1, offset=off)
        if sub == Int32(1) and tid == Int32(0):
            st_shared_f32(red_addr + (bw * Int32(16) + gid) * Int32(4), l0_q0)
            st_shared_f32(red_addr + (bw * Int32(16) + gid + Int32(8)) * Int32(4), l1_q0)
            if cutlass.const_expr(not single_query):
                st_shared_f32(red_addr + Int32(64 * 4) + (bw * Int32(16) + gid) * Int32(4), l0_q1)
                st_shared_f32(red_addr + Int32(64 * 4) + (bw * Int32(16) + gid + Int32(8)) * Int32(4), l1_q1)
        cute.arch.barrier(barrier_id=2, number_of_threads=256)

        t0_q0, t1_q0 = Float32(0.0), Float32(0.0)
        t0_q1, t1_q1 = Float32(0.0), Float32(0.0)
        for w in cutlass.range_constexpr(4):
            t0_q0 = t0_q0 + ld_shared_f32(red_addr + Int32((w * 16) * 4) + gid * Int32(4))
            t1_q0 = t1_q0 + ld_shared_f32(red_addr + Int32((w * 16 + 8) * 4) + gid * Int32(4))
            if cutlass.const_expr(not single_query):
                t0_q1 = t0_q1 + ld_shared_f32(red_addr + Int32((64 + w * 16) * 4) + gid * Int32(4))
                t1_q1 = t1_q1 + ld_shared_f32(red_addr + Int32((64 + w * 16 + 8) * 4) + gid * Int32(4))

        if query_valid_0 != Int32(0):
            self._store_row_output(
                acc0_frag, t0_q0, t1_q0, stat_m0_q0, stat_m1_q0,
                query_row_0, head_base, warp_id, gid, tid, output, final_lse, lse_warp=0,
            )
        if cutlass.const_expr(not single_query):
            if query_valid_1 != Int32(0):
                self._store_row_output(
                    acc1_frag, t0_q1, t1_q1, stat_m0_q1, stat_m1_q1,
                    query_row_1, head_base, warp_id, gid, tid, output, final_lse, lse_warp=1,
                )

    @cute.jit
    def _run_pair_3stage(
        self,
        q_addr: Int32,
        kv_base: Int32,
        red_addr: Int32,
        mbar_base,
        active_chunks: Int32,
        visible_end_0: Int32,
        visible_end_1: Int32,
        query_row_0: Int32,
        query_row_1: Int32,
        query_valid_0: Int32,
        query_valid_1: Int32,
        head_base: Int32,
        warp_id: Int32,
        lane: Int32,
        scale_log2: Float32,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        *,
        single_query: cutlass.Constexpr = False,
    ):
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        bw = warp_id >> Int32(1)
        sub = warp_id & Int32(1)
        first_in_half = (warp_id & Int32(3)) * Int32(8)

        acc0_frag = cute.make_rmem_tensor(32, Float32)
        acc1_frag = cute.make_rmem_tensor(32, Float32)
        for i in cutlass.range_constexpr(32):
            acc0_frag[i] = Float32(0.0)
            if cutlass.const_expr(not single_query):
                acc1_frag[i] = Float32(0.0)

        stat_m0_q0 = Float32(_MASK)
        stat_m1_q0 = Float32(_MASK)
        stat_m0_q1 = Float32(_MASK)
        stat_m1_q1 = Float32(_MASK)
        stat_l0_q0 = Float32(0.0)
        stat_l1_q0 = Float32(0.0)
        stat_l0_q1 = Float32(0.0)
        stat_l1_q1 = Float32(0.0)

        l16 = lane & Int32(15)
        v_row = (
            (l16 & Int32(1))
            | ((l16 & Int32(12)) >> Int32(1))
            | ((l16 & Int32(2)) << Int32(2))
        )
        v_grp_bytes: cutlass.Constexpr = 32 if self.is_i4 else 64
        v_col_off = warp_id * Int32(v_grp_bytes)
        v_iters: cutlass.Constexpr = 2 if self.is_i4 else 4

        q_pad_lane = (
            q_addr
            + (gid >> Int32(1)) * Int32(self.q_row_bytes)
            + Int32(self.qk_dim * 2)
            + (gid & Int32(1)) * Int32(8)
        )

        stage = Int32(0)
        phase = Int32(0)
        if cutlass.const_expr(single_query):
            if visible_end_0 <= Int32(32) and active_chunks == Int32(1):
                cute.arch.mbarrier_wait(mbar_base + Int32(0), phase=Int32(0))
                qk0, _ = self._scores_unified_pair(
                    q_addr, kv_base, first_in_half, lane, single_query=True
                )
                v_lane0 = kv_base + v_row * Int32(self.record_bytes) + v_col_off
                v_lane1 = v_lane0 + Int32(16 * self.record_bytes)
                v0_regs = []
                v1_regs = []
                for b in cutlass.range_constexpr(v_iters):
                    v0_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane0 + Int32(b * 16)))
                    v1_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane1 + Int32(b * 16)))
                self._stage_scale_zp(kv_base, red_addr, Int32(1024), warp_id, lane)

                c0 = warp_id * Int32(8) + tid * Int32(2)
                if c0 >= visible_end_0:
                    qk0[0] = Float32(_MASK)
                    qk0[2] = Float32(_MASK)
                if c0 + Int32(1) >= visible_end_0:
                    qk0[1] = Float32(_MASK)
                    qk0[3] = Float32(_MASK)
                for r in cutlass.range_constexpr(4):
                    qk0[r] = qk0[r] * scale_log2
                mx0_q0 = fmax_f32(qk0[0], qk0[1])
                mx1_q0 = fmax_f32(qk0[2], qk0[3])
                for off in (1, 2):
                    mx0_q0 = fmax_f32(mx0_q0, cute.arch.shuffle_sync_bfly(mx0_q0, offset=off))
                    mx1_q0 = fmax_f32(mx1_q0, cute.arch.shuffle_sync_bfly(mx1_q0, offset=off))
                if tid == Int32(0):
                    st_shared_f32(red_addr + (warp_id * Int32(16) + gid) * Int32(4), mx0_q0)
                    st_shared_f32(red_addr + (warp_id * Int32(16) + gid + Int32(8)) * Int32(4), mx1_q0)

                cute.arch.barrier(barrier_id=2, number_of_threads=256)

                bm0_q0 = stat_m0_q0
                bm1_q0 = stat_m1_q0
                for w in cutlass.range_constexpr(8):
                    bm0_q0 = fmax_f32(bm0_q0, ld_shared_f32(red_addr + Int32((w * 16) * 4) + gid * Int32(4)))
                    bm1_q0 = fmax_f32(bm1_q0, ld_shared_f32(red_addr + Int32((w * 16 + 8) * 4) + gid * Int32(4)))
                stat_m0_q0 = bm0_q0
                stat_m1_q0 = bm1_q0

                prob0 = [
                    exp2_approx(qk0[0] - bm0_q0),
                    exp2_approx(qk0[1] - bm0_q0),
                    exp2_approx(qk0[2] - bm1_q0),
                    exp2_approx(qk0[3] - bm1_q0),
                ]
                kv_addr1 = kv_base + Int32(32 * self.record_bytes)
                dst_p = kv_addr1 + bw * Int32(512) + lane * Int32(16) + sub * Int32(8)
                st_shared_u32(dst_p, pack_f32x2_to_bfloat2(prob0[0], prob0[1]))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_bfloat2(prob0[2], prob0[3]))
                if sub == Int32(0):
                    dst_sum = kv_addr1 + Int32(2048) + bw * Int32(512) + lane * Int32(16)
                    st_shared_v4_f32(
                        dst_sum, prob0[0] + prob0[1], prob0[2] + prob0[3],
                        Float32(0.0), Float32(0.0),
                    )
                cute.arch.barrier(barrier_id=2, number_of_threads=256)
                if sub == Int32(1):
                    src_sum = kv_addr1 + Int32(2048) + bw * Int32(512) + lane * Int32(16)
                    s0_q0, s1_q0, _, _ = ld_shared_v4_f32(src_sum)
                    stat_l0_q0 = (s0_q0 + prob0[0]) + prob0[1]
                    stat_l1_q0 = (s1_q0 + prob0[2]) + prob0[3]
                src_p = kv_addr1 + lane * Int32(16)
                pq0 = ld_shared_v4_u32(src_p)
                pq1 = ld_shared_v4_u32(src_p + Int32(512))
                acc0 = [acc0_frag[i] for i in range(32)]
                (acc0,) = self._pv_step((acc0,), v0_regs, (pq0,), red_addr, warp_id, tid, ks=0)
                (acc0,) = self._pv_step((acc0,), v1_regs, (pq1,), red_addr, warp_id, tid, ks=1)
                for i in cutlass.range_constexpr(32):
                    acc0_frag[i] = acc0[i]
                active_chunks = Int32(0)

        for local in cutlass.range(active_chunks, unroll=1):
            chunk_begin = Int32(local) * Int32(64)
            s0 = stage
            p0 = phase
            stage += Int32(1)
            if stage == Int32(3):
                stage = Int32(0)
                phase ^= Int32(1)
            s1 = stage
            p1 = phase
            stage += Int32(1)
            if stage == Int32(3):
                stage = Int32(0)
                phase ^= Int32(1)

            kv_addr0 = kv_base + s0 * Int32(32 * self.record_bytes)
            kv_addr1 = kv_base + s1 * Int32(32 * self.record_bytes)
            s_wait = s0
            p_wait = p0
            s_other = s1
            p_other = p1
            s_kv_score = kv_addr0
            if warp_id >= Int32(4):
                s_wait = s1
                p_wait = p1
                s_other = s0
                p_other = p0
                s_kv_score = kv_addr1
            cute.arch.mbarrier_wait(mbar_base + s_wait, phase=p_wait)

            qk0, qk1 = self._scores_unified_pair(
                q_addr, s_kv_score, first_in_half, lane, single_query=single_query
            )

            cute.arch.mbarrier_wait(mbar_base + s_other, phase=p_other)
            v_lane0 = kv_addr0 + v_row * Int32(self.record_bytes) + v_col_off
            v_lane2 = kv_addr1 + v_row * Int32(self.record_bytes) + v_col_off
            v0_regs = []
            v2_regs = []
            for b in cutlass.range_constexpr(v_iters):
                v0_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane0 + Int32(b * 16)))
                v2_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane2 + Int32(b * 16)))
            self._stage_scale_zp(kv_addr0, red_addr, Int32(1024), warp_id, lane)
            self._stage_scale_zp(kv_addr1, red_addr, Int32(1792), warp_id, lane)

            if cutlass.const_expr(single_query):
                v_lane1 = v_lane0 + Int32(16 * self.record_bytes)
                v_lane3 = v_lane2 + Int32(16 * self.record_bytes)
                v1_regs = []
                v3_regs = []
                for b in cutlass.range_constexpr(v_iters):
                    v1_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane1 + Int32(b * 16)))
                    v3_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane3 + Int32(b * 16)))
                cute.arch.sync_warp()
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive(mbar_base + Int32(3) + s0)

            c0 = chunk_begin + warp_id * Int32(8) + tid * Int32(2)
            if c0 >= visible_end_0:
                qk0[0] = Float32(_MASK)
                qk0[2] = Float32(_MASK)
            if c0 + Int32(1) >= visible_end_0:
                qk0[1] = Float32(_MASK)
                qk0[3] = Float32(_MASK)
            for r in cutlass.range_constexpr(4):
                qk0[r] = qk0[r] * scale_log2
            mx0_q0 = fmax_f32(qk0[0], qk0[1])
            mx1_q0 = fmax_f32(qk0[2], qk0[3])
            for off in (1, 2):
                mx0_q0 = fmax_f32(mx0_q0, cute.arch.shuffle_sync_bfly(mx0_q0, offset=off))
                mx1_q0 = fmax_f32(mx1_q0, cute.arch.shuffle_sync_bfly(mx1_q0, offset=off))

            if cutlass.const_expr(not single_query):
                if c0 >= visible_end_1:
                    qk1[0] = Float32(_MASK)
                    qk1[2] = Float32(_MASK)
                if c0 + Int32(1) >= visible_end_1:
                    qk1[1] = Float32(_MASK)
                    qk1[3] = Float32(_MASK)
                for r in cutlass.range_constexpr(4):
                    qk1[r] = qk1[r] * scale_log2
                mx0_q1 = fmax_f32(qk1[0], qk1[1])
                mx1_q1 = fmax_f32(qk1[2], qk1[3])
                for off in (1, 2):
                    mx0_q1 = fmax_f32(mx0_q1, cute.arch.shuffle_sync_bfly(mx0_q1, offset=off))
                    mx1_q1 = fmax_f32(mx1_q1, cute.arch.shuffle_sync_bfly(mx1_q1, offset=off))

            if tid == Int32(0):
                st_shared_f32(red_addr + (warp_id * Int32(16) + gid) * Int32(4), mx0_q0)
                st_shared_f32(red_addr + (warp_id * Int32(16) + gid + Int32(8)) * Int32(4), mx1_q0)
                if cutlass.const_expr(not single_query):
                    q_pad_w = q_pad_lane + warp_id * Int32(4 * self.q_row_bytes)
                    st_shared_f32(q_pad_w, mx0_q1)
                    st_shared_f32(q_pad_w + Int32(4), mx1_q1)

            cute.arch.barrier(barrier_id=2, number_of_threads=256)

            if cutlass.const_expr(not single_query):
                v_lane1 = v_lane0 + Int32(16 * self.record_bytes)
                v1_regs = []
                for b in cutlass.range_constexpr(v_iters):
                    v1_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane1 + Int32(b * 16)))

            bm0_q0 = stat_m0_q0
            bm1_q0 = stat_m1_q0
            bm0_q1 = stat_m0_q1
            bm1_q1 = stat_m1_q1
            for w in cutlass.range_constexpr(8):
                bm0_q0 = fmax_f32(bm0_q0, ld_shared_f32(red_addr + Int32((w * 16) * 4) + gid * Int32(4)))
                bm1_q0 = fmax_f32(bm1_q0, ld_shared_f32(red_addr + Int32((w * 16 + 8) * 4) + gid * Int32(4)))
                if cutlass.const_expr(not single_query):
                    bm0_q1 = fmax_f32(bm0_q1, ld_shared_f32(q_pad_lane + Int32(w * 4 * self.q_row_bytes)))
                    bm1_q1 = fmax_f32(bm1_q1, ld_shared_f32(q_pad_lane + Int32(w * 4 * self.q_row_bytes + 4)))

            if cutlass.const_expr(not single_query):
                if chunk_begin >= visible_end_0:
                    bm0_q0 = stat_m0_q0
                    bm1_q0 = stat_m1_q0

            alpha0_q0 = exp2_approx(stat_m0_q0 - bm0_q0)
            alpha1_q0 = exp2_approx(stat_m1_q0 - bm1_q0)
            stat_m0_q0 = bm0_q0
            stat_m1_q0 = bm1_q0
            prob0 = [
                exp2_approx(qk0[0] - bm0_q0),
                exp2_approx(qk0[1] - bm0_q0),
                exp2_approx(qk0[2] - bm1_q0),
                exp2_approx(qk0[3] - bm1_q0),
            ]
            if cutlass.const_expr(not single_query):
                if chunk_begin >= visible_end_0:
                    for r in cutlass.range_constexpr(4):
                        prob0[r] = Float32(0.0)
                alpha0_q1 = exp2_approx(stat_m0_q1 - bm0_q1)
                alpha1_q1 = exp2_approx(stat_m1_q1 - bm1_q1)
                stat_m0_q1 = bm0_q1
                stat_m1_q1 = bm1_q1
                prob1 = [
                    exp2_approx(qk1[0] - bm0_q1),
                    exp2_approx(qk1[1] - bm0_q1),
                    exp2_approx(qk1[2] - bm1_q1),
                    exp2_approx(qk1[3] - bm1_q1),
                ]
            else:
                alpha0_q1 = Float32(1.0)
                alpha1_q1 = Float32(1.0)
                prob1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]

            acc0 = [acc0_frag[i] for i in range(32)]
            acc1 = [acc1_frag[i] for i in range(32)]
            for j in cutlass.range_constexpr(8):
                acc0[j * 4] = acc0[j * 4] * alpha0_q0
                acc0[j * 4 + 1] = acc0[j * 4 + 1] * alpha0_q0
                acc0[j * 4 + 2] = acc0[j * 4 + 2] * alpha1_q0
                acc0[j * 4 + 3] = acc0[j * 4 + 3] * alpha1_q0
                if cutlass.const_expr(not single_query):
                    acc1[j * 4] = acc1[j * 4] * alpha0_q1
                    acc1[j * 4 + 1] = acc1[j * 4 + 1] * alpha0_q1
                    acc1[j * 4 + 2] = acc1[j * 4 + 2] * alpha1_q1
                    acc1[j * 4 + 3] = acc1[j * 4 + 3] * alpha1_q1

            if cutlass.const_expr(single_query):
                dst_p = kv_addr1 + bw * Int32(512) + lane * Int32(16) + sub * Int32(8)
                st_shared_u32(dst_p, pack_f32x2_to_bfloat2(prob0[0], prob0[1]))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_bfloat2(prob0[2], prob0[3]))
                if sub == Int32(0):
                    dst_sum = kv_addr1 + Int32(2048) + bw * Int32(512) + lane * Int32(16)
                    st_shared_v4_f32(
                        dst_sum, prob0[0] + prob0[1], prob0[2] + prob0[3],
                        Float32(0.0), Float32(0.0),
                    )
                cute.arch.barrier(barrier_id=2, number_of_threads=256)
                if sub == Int32(1):
                    src_sum = kv_addr1 + Int32(2048) + bw * Int32(512) + lane * Int32(16)
                    s0_q0, s1_q0, _, _ = ld_shared_v4_f32(src_sum)
                    stat_l0_q0 = stat_l0_q0 * alpha0_q0 + ((s0_q0 + prob0[0]) + prob0[1])
                    stat_l1_q0 = stat_l1_q0 * alpha1_q0 + ((s1_q0 + prob0[2]) + prob0[3])
                src_p = kv_addr1 + lane * Int32(16)
                pq0 = ld_shared_v4_u32(src_p)
                pq1 = ld_shared_v4_u32(src_p + Int32(512))
                pq2 = ld_shared_v4_u32(src_p + Int32(1024))
                pq3 = ld_shared_v4_u32(src_p + Int32(1536))
                cute.arch.sync_warp()
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive(mbar_base + Int32(3) + s1)
                (acc0,) = self._pv_step((acc0,), v0_regs, (pq0,), red_addr, warp_id, tid, ks=0)
                (acc0,) = self._pv_step((acc0,), v1_regs, (pq1,), red_addr, warp_id, tid, ks=1)
                (acc0,) = self._pv_step((acc0,), v2_regs, (pq2,), red_addr, warp_id, tid, ks=2)
                (acc0,) = self._pv_step((acc0,), v3_regs, (pq3,), red_addr, warp_id, tid, ks=3)
                for i in cutlass.range_constexpr(32):
                    acc0_frag[i] = acc0[i]
            else:
                # Write unscaled P(ks=0,1) into kv_addr0[0..2048) + sum into [2048..4096),
                # and P(ks=2,3) into kv_addr1[0..2048) (< 16 * 352 = 5,632 B so rows 16..31 stay untouched).
                kv_p_dst = kv_addr0
                if bw >= Int32(2):
                    kv_p_dst = kv_addr1
                dst_p = kv_p_dst + (bw & Int32(1)) * Int32(1024) + lane * Int32(16) + sub * Int32(8)
                st_shared_u32(dst_p, pack_f32x2_to_bfloat2(prob0[0], prob0[1]))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_bfloat2(prob0[2], prob0[3]))
                st_shared_u32(dst_p + Int32(512), pack_f32x2_to_bfloat2(prob1[0], prob1[1]))
                st_shared_u32(dst_p + Int32(516), pack_f32x2_to_bfloat2(prob1[2], prob1[3]))
                if sub == Int32(0):
                    dst_sum = kv_addr0 + Int32(2048) + bw * Int32(512) + lane * Int32(16)
                    st_shared_v4_f32(
                        dst_sum,
                        prob0[0] + prob0[1],
                        prob0[2] + prob0[3],
                        prob1[0] + prob1[1],
                        prob1[2] + prob1[3],
                    )
                cute.arch.barrier(barrier_id=2, number_of_threads=256)

                if sub == Int32(1):
                    src_sum = kv_addr0 + Int32(2048) + bw * Int32(512) + lane * Int32(16)
                    s0_q0, s1_q0, s0_q1, s1_q1 = ld_shared_v4_f32(src_sum)
                    stat_l0_q0 = stat_l0_q0 * alpha0_q0 + ((s0_q0 + prob0[0]) + prob0[1])
                    stat_l1_q0 = stat_l1_q0 * alpha1_q0 + ((s1_q0 + prob0[2]) + prob0[3])
                    stat_l0_q1 = stat_l0_q1 * alpha0_q1 + ((s0_q1 + prob1[0]) + prob1[1])
                    stat_l1_q1 = stat_l1_q1 * alpha1_q1 + ((s1_q1 + prob1[2]) + prob1[3])

                src_p01 = kv_addr0 + lane * Int32(16)
                p0_q0 = ld_shared_v4_u32(src_p01)
                p0_q1 = ld_shared_v4_u32(src_p01 + Int32(512))
                p1_q0 = ld_shared_v4_u32(src_p01 + Int32(1024))
                p1_q1 = ld_shared_v4_u32(src_p01 + Int32(1536))
                cute.arch.sync_warp()
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive(mbar_base + Int32(3) + s0)

                acc0, acc1 = self._pv_step((acc0, acc1), v0_regs, (p0_q0, p0_q1), red_addr, warp_id, tid, ks=0)
                acc0, acc1 = self._pv_step((acc0, acc1), v1_regs, (p1_q0, p1_q1), red_addr, warp_id, tid, ks=1)

                src_p23 = kv_addr1 + lane * Int32(16)
                p2_q0 = ld_shared_v4_u32(src_p23)
                p2_q1 = ld_shared_v4_u32(src_p23 + Int32(512))
                p3_q0 = ld_shared_v4_u32(src_p23 + Int32(1024))
                p3_q1 = ld_shared_v4_u32(src_p23 + Int32(1536))

                v_lane3 = v_lane2 + Int32(16 * self.record_bytes)
                v3_regs = []
                for b in cutlass.range_constexpr(v_iters):
                    v3_regs.append(ldmatrix_m16n16x1_trans_b8(v_lane3 + Int32(b * 16)))
                cute.arch.sync_warp()
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive(mbar_base + Int32(3) + s1)

                acc0, acc1 = self._pv_step((acc0, acc1), v2_regs, (p2_q0, p2_q1), red_addr, warp_id, tid, ks=2)
                acc0, acc1 = self._pv_step((acc0, acc1), v3_regs, (p3_q0, p3_q1), red_addr, warp_id, tid, ks=3)
                for i in cutlass.range_constexpr(32):
                    acc0_frag[i] = acc0[i]
                    acc1_frag[i] = acc1[i]

        l0_q0 = stat_l0_q0
        l1_q0 = stat_l1_q0
        l0_q1 = stat_l0_q1
        l1_q1 = stat_l1_q1
        for off in (1, 2):
            l0_q0 = l0_q0 + cute.arch.shuffle_sync_bfly(l0_q0, offset=off)
            l1_q0 = l1_q0 + cute.arch.shuffle_sync_bfly(l1_q0, offset=off)
            if cutlass.const_expr(not single_query):
                l0_q1 = l0_q1 + cute.arch.shuffle_sync_bfly(l0_q1, offset=off)
                l1_q1 = l1_q1 + cute.arch.shuffle_sync_bfly(l1_q1, offset=off)
        if sub == Int32(1) and tid == Int32(0):
            st_shared_f32(red_addr + (bw * Int32(16) + gid) * Int32(4), l0_q0)
            st_shared_f32(red_addr + (bw * Int32(16) + gid + Int32(8)) * Int32(4), l1_q0)
            if cutlass.const_expr(not single_query):
                st_shared_f32(red_addr + Int32(64 * 4) + (bw * Int32(16) + gid) * Int32(4), l0_q1)
                st_shared_f32(red_addr + Int32(64 * 4) + (bw * Int32(16) + gid + Int32(8)) * Int32(4), l1_q1)
        cute.arch.barrier(barrier_id=2, number_of_threads=256)

        t0_q0, t1_q0 = Float32(0.0), Float32(0.0)
        t0_q1, t1_q1 = Float32(0.0), Float32(0.0)
        for w in cutlass.range_constexpr(4):
            t0_q0 = t0_q0 + ld_shared_f32(red_addr + Int32((w * 16) * 4) + gid * Int32(4))
            t1_q0 = t1_q0 + ld_shared_f32(red_addr + Int32((w * 16 + 8) * 4) + gid * Int32(4))
            if cutlass.const_expr(not single_query):
                t0_q1 = t0_q1 + ld_shared_f32(red_addr + Int32((64 + w * 16) * 4) + gid * Int32(4))
                t1_q1 = t1_q1 + ld_shared_f32(red_addr + Int32((64 + w * 16 + 8) * 4) + gid * Int32(4))

        if query_valid_0 != Int32(0):
            self._store_row_output(
                acc0_frag, t0_q0, t1_q0, stat_m0_q0, stat_m1_q0,
                query_row_0, head_base, warp_id, gid, tid, output, final_lse, lse_warp=0,
            )
        if cutlass.const_expr(not single_query):
            if query_valid_1 != Int32(0):
                self._store_row_output(
                    acc1_frag, t0_q1, t1_q1, stat_m0_q1, stat_m1_q1,
                    query_row_1, head_base, warp_id, gid, tid, output, final_lse, lse_warp=1,
                )

    # --------------------------------------------------------------- kernels
    @cute.kernel
    def kernel_pair(
        self,
        q_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        sm_scale_log2: Float32,
        q_stride_row_bytes: Int64,
        page_stride_bytes: Int64,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        head_tile, raw_tile, _ = cute.arch.block_idx()
        raw_tile = Int32(raw_tile)
        tile_index = raw_tile
        if batch == Int32(1):
            full_two_row_tiles = total_q // Int32(2)
            if raw_tile < full_two_row_tiles:
                tile_index = (full_two_row_tiles - Int32(1)) - raw_tile
        head_base = Int32(head_tile) * Int32(HEADS_PER_TILE)

        request = Int32(0)
        remaining = tile_index
        scan = Int32(0)
        found = Int32(0)
        tile_offset = Int32(0)
        while scan < batch:
            if found == Int32(0):
                scan_begin = Int32(cu_seqlens_q[scan])
                scan_end = Int32(cu_seqlens_q[scan + Int32(1)])
                scan_tiles = (scan_end - scan_begin + Int32(1)) // Int32(2)
                if remaining < scan_tiles:
                    request = scan
                    tile_offset = remaining
                    found = Int32(1)
                else:
                    remaining -= scan_tiles
            scan += Int32(1)
        tile_valid = found
        query_start = Int32(cu_seqlens_q[request]) + tile_offset * Int32(2)
        query_begin = Int32(cu_seqlens_q[request])
        query_end = Int32(cu_seqlens_q[request + Int32(1)])
        query_length = query_end - query_begin
        cache_length = Int32(cache_seqlens[request])
        causal_end = cache_length - query_length + (query_start - query_begin) + Int32(2)
        if causal_end < Int32(0):
            causal_end = Int32(0)
        if causal_end > cache_length:
            causal_end = cache_length
        active_chunks = (causal_end + Int32(self.chunk - 1)) // Int32(self.chunk)
        if tile_valid == Int32(0):
            active_chunks = Int32(0)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_pair())
        kv_addr = shared_ptr_to_u32(storage.kv.data_ptr())
        q_addr = shared_ptr_to_u32(storage.q.data_ptr())
        red_addr = shared_ptr_to_u32(storage.reduce.data_ptr())
        mbar_base = storage.mbar.data_ptr()

        if tid == Int32(0):
            for s in cutlass.range_constexpr(3):
                cute.arch.mbarrier_init(mbar_base + s, Int32(1))
                cute.arch.mbarrier_init(mbar_base + Int32(3 + s), Int32(8))
        cute.arch.barrier()

        if warp_id == Int32(8):
            producer_phase = Int32(1)
            stage = Int32(0)
            table_base = request.to(Int64) * page_table_stride
            active_half_chunks = active_chunks * Int32(2)
            if (
                (query_start + Int32(1) >= total_q or query_start + Int32(1) >= query_end)
                and cache_length <= Int32(32)
                and active_chunks == Int32(1)
            ):
                active_half_chunks = Int32(1)
            for h in cutlass.range(active_half_chunks, unroll=1):
                token_begin = Int32(h) * Int32(32)
                cute.arch.mbarrier_wait(
                    mbar_base + Int32(3) + stage, phase=producer_phase
                )
                full = mbar_base + stage
                dst = kv_addr + stage * Int32(32 * self.record_bytes)
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full, Int32(32 * self.record_bytes)
                    )
                if token_begin + Int32(32) <= cache_length:
                    if lane == Int32(0):
                        page = token_begin // Int32(self.page_size)
                        physical = Int32(page_table[table_base + page.to(Int64)])
                        src = get_ptr_as_int64(
                            cache_bytes,
                            physical.to(Int64) * page_stride_bytes
                            + (token_begin - page * Int32(self.page_size)).to(Int64)
                            * Int64(self.record_bytes),
                        )
                        cp_async_bulk_g2s_mbar(
                            dst, src, Int32(32 * self.record_bytes),
                            shared_ptr_to_u32(full),
                        )
                else:
                    valid_count = cache_length - token_begin
                    if valid_count > Int32(0) and lane == Int32(0):
                        page = token_begin // Int32(self.page_size)
                        physical = Int32(page_table[table_base + page.to(Int64)])
                        src = get_ptr_as_int64(
                            cache_bytes,
                            physical.to(Int64) * page_stride_bytes
                            + (token_begin - page * Int32(self.page_size)).to(Int64)
                            * Int64(self.record_bytes),
                        )
                        cp_async_bulk_g2s_mbar(
                            dst, src, valid_count * Int32(self.record_bytes),
                            shared_ptr_to_u32(full),
                        )
                    if lane >= valid_count:
                        physical0 = Int32(page_table[table_base])
                        src0 = get_ptr_as_int64(
                            cache_bytes,
                            physical0.to(Int64) * page_stride_bytes,
                        )
                        cp_async_bulk_g2s_mbar(
                            dst + lane * Int32(self.record_bytes), src0, Int32(self.record_bytes),
                            shared_ptr_to_u32(full),
                        )
                stage += Int32(1)
                if stage == Int32(3):
                    stage = Int32(0)
                    producer_phase ^= Int32(1)
        else:
            self._stage_query(
                q_bytes, q_addr, query_start, head_base, total_q, tid,
                q_stride_row_bytes, use_pair=True,
            )
            cute.arch.barrier(barrier_id=1, number_of_threads=256)
            query_row_0 = query_start
            query_row_1 = query_start + Int32(1)
            query_valid_0 = Int32(1)
            if query_row_0 >= total_q or query_row_0 >= query_end or tile_valid == Int32(0):
                query_valid_0 = Int32(0)
            query_valid_1 = Int32(1)
            if query_row_1 >= total_q or query_row_1 >= query_end or tile_valid == Int32(0):
                query_valid_1 = Int32(0)
            visible_end_0 = cache_length - query_length + (query_row_0 - query_begin) + Int32(1)
            if visible_end_0 > cache_length:
                visible_end_0 = cache_length
            if visible_end_0 < Int32(0):
                visible_end_0 = Int32(0)
            visible_end_1 = cache_length - query_length + (query_row_1 - query_begin) + Int32(1)
            if visible_end_1 > cache_length:
                visible_end_1 = cache_length
            if visible_end_1 < Int32(0):
                visible_end_1 = Int32(0)
            if query_valid_1 != Int32(0):
                self._run_pair_3stage(
                    q_addr, kv_addr, red_addr, mbar_base, active_chunks,
                    visible_end_0, visible_end_1,
                    query_row_0, query_row_1,
                    query_valid_0, query_valid_1,
                    head_base, warp_id, lane, sm_scale_log2,
                    output, final_lse, single_query=False,
                )
            else:
                self._run_pair_3stage(
                    q_addr, kv_addr, red_addr, mbar_base, active_chunks,
                    visible_end_0, visible_end_1,
                    query_row_0, query_row_1,
                    query_valid_0, query_valid_1,
                    head_base, warp_id, lane, sm_scale_log2,
                    output, final_lse, single_query=True,
                )

    @cute.kernel
    def kernel(
        self,
        q_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        sm_scale_log2: Float32,
        q_stride_row_bytes: Int64,
        page_stride_bytes: Int64,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        head_tile, raw_tile, _ = cute.arch.block_idx()
        raw_tile = Int32(raw_tile)
        tile_index = raw_tile
        if batch == Int32(1):
            num_tiles = (total_q + Int32(3)) // Int32(4)
            if raw_tile < num_tiles:
                tile_index = (num_tiles - Int32(1)) - raw_tile
        head_base = Int32(head_tile) * Int32(HEADS_PER_TILE)

        request = Int32(0)
        remaining = tile_index
        scan = Int32(0)
        found = Int32(0)
        tile_offset = Int32(0)
        while scan < batch:
            if found == Int32(0):
                scan_begin = Int32(cu_seqlens_q[scan])
                scan_end = Int32(cu_seqlens_q[scan + Int32(1)])
                scan_tiles = (scan_end - scan_begin + Int32(3)) // Int32(4)
                if remaining < scan_tiles:
                    request = scan
                    tile_offset = remaining
                    found = Int32(1)
                else:
                    remaining -= scan_tiles
            scan += Int32(1)
        tile_valid = found
        query_start = Int32(cu_seqlens_q[request]) + tile_offset * Int32(4)
        query_begin = Int32(cu_seqlens_q[request])
        query_end = Int32(cu_seqlens_q[request + Int32(1)])
        query_length = query_end - query_begin
        cache_length = Int32(cache_seqlens[request])
        causal_end = cache_length - query_length + (query_start - query_begin) + Int32(4)
        if causal_end < Int32(0):
            causal_end = Int32(0)
        if causal_end > cache_length:
            causal_end = cache_length
        active_chunks = (causal_end + Int32(self.chunk - 1)) // Int32(self.chunk)
        if tile_valid == Int32(0):
            active_chunks = Int32(0)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        kv_addr = shared_ptr_to_u32(storage.kv.data_ptr())
        q_addr = shared_ptr_to_u32(storage.q.data_ptr())
        red_addr = shared_ptr_to_u32(storage.reduce.data_ptr())
        mbar_base = storage.mbar.data_ptr()

        if tid == Int32(0):
            cute.arch.mbarrier_init(mbar_base + Int32(0), Int32(1))
            cute.arch.mbarrier_init(mbar_base + Int32(1), Int32(1))
        cute.arch.barrier()

        query_row_0 = query_start
        query_row_1 = query_start + Int32(1)
        query_row_2 = query_start + Int32(2)
        query_row_3 = query_start + Int32(3)
        query_valid_0 = Int32(1)
        if query_row_0 >= total_q or query_row_0 >= query_end or tile_valid == Int32(0):
            query_valid_0 = Int32(0)
        query_valid_1 = Int32(1)
        if query_row_1 >= total_q or query_row_1 >= query_end or tile_valid == Int32(0):
            query_valid_1 = Int32(0)
        query_valid_2 = Int32(1)
        if query_row_2 >= total_q or query_row_2 >= query_end or tile_valid == Int32(0):
            query_valid_2 = Int32(0)
        query_valid_3 = Int32(1)
        if query_row_3 >= total_q or query_row_3 >= query_end or tile_valid == Int32(0):
            query_valid_3 = Int32(0)
        use_pair = query_valid_2 == Int32(0)

        table_base = request.to(Int64) * page_table_stride
        if active_chunks > Int32(0):
            if warp_id == Int32(0):
                self._issue_kv_half_chunk(
                    cache_bytes, page_table, table_base, page_stride_bytes,
                    cache_length, Int32(0), kv_addr, mbar_base + Int32(0), lane,
                )
            if use_pair and warp_id == Int32(1):
                self._issue_kv_half_chunk(
                    cache_bytes, page_table, table_base, page_stride_bytes,
                    cache_length, Int32(32),
                    q_addr + Int32(2 * HEADS_PER_TILE * self.q_row_bytes),
                    mbar_base + Int32(1), lane,
                )

        if use_pair:
            self._stage_query(
                q_bytes, q_addr, query_start, head_base, total_q, tid,
                q_stride_row_bytes, use_pair=True,
            )
        else:
            self._stage_query(
                q_bytes, q_addr, query_start, head_base, total_q, tid,
                q_stride_row_bytes, use_pair=False,
            )
        cute.arch.barrier(barrier_id=1, number_of_threads=256)

        visible_end_0 = cache_length - query_length + (query_row_0 - query_begin) + Int32(1)
        if visible_end_0 > cache_length:
            visible_end_0 = cache_length
        if visible_end_0 < Int32(0):
            visible_end_0 = Int32(0)
        visible_end_1 = cache_length - query_length + (query_row_1 - query_begin) + Int32(1)
        if visible_end_1 > cache_length:
            visible_end_1 = cache_length
        if visible_end_1 < Int32(0):
            visible_end_1 = Int32(0)
        visible_end_2 = cache_length - query_length + (query_row_2 - query_begin) + Int32(1)
        if visible_end_2 > cache_length:
            visible_end_2 = cache_length
        if visible_end_2 < Int32(0):
            visible_end_2 = Int32(0)
        visible_end_3 = cache_length - query_length + (query_row_3 - query_begin) + Int32(1)
        if visible_end_3 > cache_length:
            visible_end_3 = cache_length
        if visible_end_3 < Int32(0):
            visible_end_3 = Int32(0)

        if not use_pair:
            self._run_unified_quad(
                q_addr, kv_addr, red_addr, mbar_base,
                cache_bytes, page_table, table_base, page_stride_bytes, cache_length,
                active_chunks,
                visible_end_0, visible_end_1, visible_end_2, visible_end_3,
                query_row_0, query_valid_0, query_valid_1, query_valid_2, query_valid_3,
                head_base, warp_id, lane, sm_scale_log2, output, final_lse,
            )
        elif query_valid_1 != Int32(0):
            self._run_unified_pair(
                q_addr, kv_addr, red_addr, mbar_base,
                cache_bytes, page_table, table_base, page_stride_bytes, cache_length,
                active_chunks,
                visible_end_0, visible_end_1,
                query_row_0, query_row_1,
                query_valid_0, query_valid_1,
                head_base, warp_id, lane, sm_scale_log2, output, final_lse,
                single_query=False,
            )
        else:
            self._run_unified_pair(
                q_addr, kv_addr, red_addr, mbar_base,
                cache_bytes, page_table, table_base, page_stride_bytes, cache_length,
                active_chunks,
                visible_end_0, visible_end_1,
                query_row_0, query_row_1,
                query_valid_0, query_valid_1,
                head_base, warp_id, lane, sm_scale_log2, output, final_lse,
                single_query=True,
            )


__all__ = ["DenseMlaIntPrefillKernel"]
