"""ERNIE target HCA over native compressed C128 pages and the overlapping SWA.

The logical keys are all completed chunks followed by the chronological window
(including the current token). Both include token 127 at the first boundary.
The caller maps each row to a sequence's physical two-record compressed pages
and supplies the window slots, which may point into committed rings or private
prefill/verification storage in the same 584-byte-slot arena.

Warp-specialized SM120/SM121 Tensor Core pipeline:
- Grid ``(heads // hpb, rows, 1)`` schedules all head tiles of each row in the
  same SM wave for L2 cache reuse while keeping every CTA's execution strictly
  invariant to live batch ``rows`` (exact ``spec == decode`` bitwise parity).
- IO warp streams contiguous 16-byte-aligned compressed pairs (1168 B: two
  576 B payloads + both 8 B UE8M0 scales) via ``cp.async.bulk`` with zero
  blocking GMEM scale reads, uses overlapped 576 B TMA for odd compressed
  boundaries and 16-byte-aligned even SWA slots, and compacts unaligned SWA
  slots across 4 lanes per token (8 tokens simultaneously) into a conflict-free
  1200 B/pair SMEM staging buffer.
- Math warps execute 2-way K-split QK and 8-warp (7 E4M3 NoPE + 1 BF16 RoPE)
  PV using ``m16n8k16`` BF16 Tensor Core MMAs with overflow-safe sink fold and
  zero external scratch.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64

from b12x._lib.intrinsics import (
    cp_async_bulk_g2s_mbar,
    fmax_f32,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m16n16x1_trans_b8,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_shared_u32,
    st_shared_v4_f32,
    st_shared_v4_u32,
    store_bf16x2,
)
from b12x.attention.dsv4_compressor._cute import (
    MAIN_HEAD,
    MAIN_NOPE,
    PAYLOAD_BYTES,
    SCALE_BYTES,
    main_page_bytes,
)
from ._common import Operand, Scalar, compile_program
from ._ernie55_attn_common import (
    _LOG2E,
    ballot_sync,
    exp2_approx,
    fence_mbarrier_init_release_cluster,
    finalize_with_sink_log2,
    lanemask_lt,
    ld_shared_u64,
    ld_shared_v2_f32,
    mbarrier_step_2wg_3stage,
    popc_u32,
    qk_mask_and_local_softmax_hpb8,
    qk_mask_and_local_softmax_hpb16,
    st_shared_u64,
    st_shared_v2_f32,
    st_shared_v2_u32,
    ue8m0_zext_byte_to_fp32,
    warp_sum_i32,
    write_empty_row_and_exit,
    zero_smem_bytes,
)

_CHUNK = 128
_WINDOW = 128
_PAGE_BYTES = main_page_bytes(_CHUNK)      # 1728 B
_WINDOW_SLOT = PAYLOAD_BYTES + SCALE_BYTES  # 584 B
_HCA_PAIR_BYTES = 2 * PAYLOAD_BYTES + 2 * SCALE_BYTES  # 1168 B contiguous per compressed page
_HCA_PAIR_STRIDE = 1200  # 1168 B + 32 B pad -> step 12 banks/pair, 16 banks/sub (conflict-free)


@cute.jit
def _io_gather_hca_chunk(
    comp_base: Int64,
    swa_base: Int64,
    compressed_pages: cute.Pointer,
    swa_slots: cute.Pointer,
    page_table_offset: Int64,
    query_row: Int32,
    kv_dst_addr: Int32,
    tok_mask_addr: Int32,
    swa_src_stage_addr: Int32,
    swa_dst_stage_addr: Int32,
    swa_sc_dst_stage_addr: Int32,
    full_mbar_ptr,
    token_begin: Int32,
    ncomp: Int32,
    total: Int32,
    io_lane: Int32,
):
    """Gather one 32-key mixed compressed/SWA chunk via 1168 B Pair-TMA & 8-way SWA ILP."""
    full_mbar_addr = shared_ptr_to_u32(full_mbar_ptr)
    tok = token_begin + io_lane
    is_comp = Int32(1) if tok < ncomp else Int32(0)
    is_swa = Int32(1) if (tok >= ncomp and tok < total) else Int32(0)
    is_valid = is_comp | is_swa

    valid_mask = ballot_sync(is_valid)
    if io_lane == Int32(0):
        st_shared_u32(tok_mask_addr, valid_mask)

    pair = io_lane >> Int32(1)
    sub = io_lane & Int32(1)
    pair_dst = kv_dst_addr + pair * Int32(_HCA_PAIR_STRIDE)
    row_payload_dst = pair_dst + sub * Int32(PAYLOAD_BYTES)
    row_scale_dst = pair_dst + Int32(2 * PAYLOAD_BYTES) + sub * Int32(SCALE_BYTES)

    tma_src = Int64(0)
    tma_dst = Int32(0)
    tma_bytes = Int32(0)
    sc_src = Int64(0)
    need_sc = Int32(0)
    s_src = Int64(0)
    is_ld_swa = Int32(0)

    if is_comp != Int32(0):
        if sub == Int32(0):
            page = Int64(compressed_pages[page_table_offset + Int64(tok >> Int32(1))])
            page_addr = comp_base + page * Int64(_PAGE_BYTES)
            tma_src = page_addr
            if (tok + Int32(1)) < ncomp:
                # Copy both payloads + both 8B scales in one 1168B TMA (zero separate scale LDG!).
                tma_dst = pair_dst
                tma_bytes = Int32(_HCA_PAIR_BYTES)
            else:
                tma_dst = row_payload_dst
                tma_bytes = Int32(PAYLOAD_BYTES)
                sc_src = page_addr + Int64(2 * PAYLOAD_BYTES)
                need_sc = Int32(1)
    elif is_swa != Int32(0):
        swa_slot_i32 = Int32(swa_slots[Int64(query_row) * Int64(_WINDOW) + Int64(tok - ncomp)])
        s_src = swa_base + Int64(swa_slot_i32) * Int64(_WINDOW_SLOT)
        if (s_src & Int64(15)) == Int64(0):
            tma_src = s_src
            tma_dst = row_payload_dst
            tma_bytes = Int32(PAYLOAD_BYTES)
            sc_src = s_src + Int64(PAYLOAD_BYTES)
            need_sc = Int32(1)
        else:
            is_ld_swa = Int32(1)
    else:
        zero_smem_bytes(row_payload_dst, num_bytes=PAYLOAD_BYTES)
        st_shared_v2_u32(row_scale_dst, Uint32(0), Uint32(0))

    # Fire 1168B/576B TMA bulk copies FIRST so scales and unaligned SWA copies overlap TMA flight.
    tx_bytes = warp_sum_i32(tma_bytes)
    if io_lane == Int32(0):
        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, tx_bytes)
    cute.arch.sync_warp()
    if tma_bytes != Int32(0):
        cp_async_bulk_g2s_mbar(tma_dst, tma_src, tma_bytes, full_mbar_addr)
    if need_sc != Int32(0):
        sc0, sc1 = ld_global_nc_v2_u32(sc_src)
        st_shared_v2_u32(row_scale_dst, sc0, sc1)

    # Unaligned SWA slots (8B-aligned odd slots): compact and copy 8 tokens at once (4 lanes/token).
    odd_mask = ballot_sync(is_ld_swa)
    n_odd = popc_u32(odd_mask)
    if n_odd != Int32(0):
        rank = popc_u32(odd_mask & lanemask_lt())
        if is_ld_swa != Int32(0):
            st_shared_u64(swa_src_stage_addr + rank * Int32(8), s_src)
            st_shared_u32(swa_dst_stage_addr + rank * Int32(4), row_payload_dst)
            st_shared_u32(swa_sc_dst_stage_addr + rank * Int32(4), row_scale_dst)
        cute.arch.sync_warp()
        tok_slot = io_lane >> Int32(2)
        in_grp = io_lane & Int32(3)
        k_base = Int32(0)
        while k_base < n_odd:
            k = k_base + tok_slot
            if k < n_odd:
                s_e = ld_shared_u64(swa_src_stage_addr + k * Int32(8))
                d_e = ld_shared_u32(swa_dst_stage_addr + k * Int32(4))
                # Batch 0 (bytes 0..192 + 8B scales)
                a0, a1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 0))
                b0, b1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 32))
                c0, c1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 64))
                d0, d1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 96))
                e0, e1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 128))
                f0, f1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 160))
                if in_grp == Int32(0):
                    sc_e = ld_shared_u32(swa_sc_dst_stage_addr + k * Int32(4))
                    sc0, sc1 = ld_global_nc_v2_u32(s_e + Int64(PAYLOAD_BYTES))
                    st_shared_v2_u32(sc_e, sc0, sc1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(0), a0, a1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(32), b0, b1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(64), c0, c1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(96), d0, d1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(128), e0, e1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(160), f0, f1)
                # Batch 1 (bytes 192..384)
                a0, a1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 192))
                b0, b1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 224))
                c0, c1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 256))
                d0, d1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 288))
                e0, e1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 320))
                f0, f1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 352))
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(192), a0, a1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(224), b0, b1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(256), c0, c1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(288), d0, d1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(320), e0, e1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(352), f0, f1)
                # Batch 2 (bytes 384..576)
                a0, a1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 384))
                b0, b1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 416))
                c0, c1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 448))
                d0, d1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 480))
                e0, e1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 512))
                f0, f1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + 544))
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(384), a0, a1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(416), b0, b1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(448), c0, c1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(480), d0, d1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(512), e0, e1)
                st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(544), f0, f1)
            k_base = k_base + Int32(8)

    cute.arch.sync_warp()
    cute.arch.mbarrier_arrive(full_mbar_ptr)


class _DenseHCA:
    """SM120/SM121 warp-specialized Tensor Core HCA kernel (zero external scratch)."""

    def __init__(self, heads: int, *, hpb: int = 8, n_wg: int = 2, bi: int = 32):
        self.heads = int(heads)
        self.hpb = int(hpb)
        self.n_wg = int(n_wg)
        self.bi = int(bi)
        if self.hpb not in (8, 16) or self.n_wg not in (1, 2) or self.bi != 32 or (self.n_wg == 1 and self.hpb == 8):
            raise ValueError(f"unsupported HCA config hpb={hpb}, n_wg={n_wg}, bi={bi}")
        if self.n_wg == 2:
            self.stages = 4 if self.hpb == 8 else 3
        else:
            self.stages = 3
        self.head_tiles = self.heads // self.hpb
        self.math_warps = 8 * self.n_wg
        self.math_threads = self.math_warps * 32
        self.num_threads = (self.math_warps + 1) * 32
        self.sm_p_group_elems = self.hpb * self.bi
        self.sm_p_group_bytes = self.sm_p_group_elems * 2
        self.sm_p_wg_copies = 8
        self.sm_p_wg_bytes = self.sm_p_wg_copies * self.sm_p_group_bytes
        self.qk_part_elems_per_lane = 2 if self.hpb == 8 else 4
        self.reduce_wg_bytes = 4 * self.hpb * 2 * 4
        self.acc_elems = 16 if self.hpb == 8 else 32

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, (self.stages * self.bi // 2) * _HCA_PAIR_STRIDE], 128],
            "q_nope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * MAIN_NOPE], 128],
            "q_rope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * 64], 128],
            # qk_part (<= 2048 B/WG) overlays dead sm_p (8192 B/WG for hpb=16, 4096 B/WG for hpb=8).
            "sm_p": cute.struct.Align[
                cute.struct.MemRange[BFloat16, self.n_wg * self.sm_p_wg_copies * self.sm_p_group_elems], 128
            ],
            "reduce": cute.struct.Align[cute.struct.MemRange[Float32, self.n_wg * 4 * self.hpb * 2], 16],
            "swa_src_stage": cute.struct.Align[cute.struct.MemRange[Int64, 32], 16],
            "swa_dst_stage": cute.struct.Align[cute.struct.MemRange[Uint32, 32], 16],
            "swa_sc_dst_stage": cute.struct.Align[cute.struct.MemRange[Uint32, 32], 16],
            "tok_mask": cute.struct.Align[cute.struct.MemRange[Uint32, max(4, self.stages)], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 2 * self.stages], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        positions: cute.Pointer,
        sequence_ids: cute.Pointer,
        compressed_pages: cute.Pointer,
        compressed_cache: cute.Pointer,
        swa_slots: cute.Pointer,
        swa_cache: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        lse: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q, positions, sequence_ids, compressed_pages, compressed_cache,
            swa_slots, swa_cache, sink, out, lse, table_stride,
        ).launch(
            grid=(self.head_tiles, rows, 1),
            block=(self.num_threads, 1, 1),
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.jit
    def _run_wg_loop(
        self,
        wg_chunks: Int32,
        kv_base_addr: Int32,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        sm_p_wg_addr: Int32,
        reduce_wg_addr: Int32,
        tok_mask_base_addr: Int32,
        mbar_base,
        sm_scale_log2: Float32,
        w_in_wg: Int32,
        wg_tid: Int32,
        lane: Int32,
        gid: Int32,
        ltid: Int32,
        acc_frag,
        *,
        slot_init: cutlass.Constexpr,
        barrier_id: cutlass.Constexpr,
    ):
        gmax0 = Float32(-1.0e30)
        gmax1 = Float32(-1.0e30)
        gsum0 = Float32(0.0)
        gsum1 = Float32(0.0)

        if cutlass.const_expr(self.hpb == 8):
            a_row = lane & Int32(7)
            a_half = (lane >> Int32(3)) & Int32(1)
            h_xor = a_row
        else:
            a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
            a_half = (lane >> Int32(4)) & Int32(1)
            h_xor = a_row & Int32(7)

        kv_stage_bytes = Int32((self.bi // 2) * _HCA_PAIR_STRIDE)

        slot = Int32(slot_init)
        phase = Int32(0)
        for _it in cutlass.range(wg_chunks, unroll=1):
            cute.arch.mbarrier_wait(mbar_base + slot, phase=phase)
            kv_buf = kv_base_addr + slot * kv_stage_bytes

            qk_half = w_in_wg >> Int32(2)
            qk_sub_warp = w_in_wg & Int32(3)
            warp_first_cand = qk_sub_warp * Int32(8)
            cand_row_addr = (
                kv_buf
                + ((warp_first_cand + gid) >> Int32(1)) * Int32(_HCA_PAIR_STRIDE)
                + (gid & Int32(1)) * Int32(PAYLOAD_BYTES)
            )
            c0 = warp_first_cand + ltid * Int32(2)
            c1 = c0 + Int32(1)
            c0_pair_sc_addr = kv_buf + (c0 >> Int32(1)) * Int32(_HCA_PAIR_STRIDE) + Int32(2 * PAYLOAD_BYTES)
            qk_part_off = (qk_sub_warp * Int32(32) + lane) * Int32(self.qk_part_elems_per_lane * 4)

            # S1 + S2: 2-way K-split QK (half 0 = groups 0..3; half 1 = groups 4..6 + 64 RoPE).
            qk0 = Float32(0.0)
            qk1 = Float32(0.0)
            qk2 = Float32(0.0)
            qk3 = Float32(0.0)

            if qk_half == Int32(0):
                sc_w0 = ld_shared_u32(c0_pair_sc_addr)
                sc_w1 = ld_shared_u32(c0_pair_sc_addr + Int32(8))
                for grp_i in cutlass.range_constexpr(4):
                    kb = cand_row_addr + Int32(grp_i * 64) + ltid * Int32(16)
                    u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                    ks_words = (u0, u1, u2, u3)
                    t0 = Float32(0.0)
                    t1 = Float32(0.0)
                    t2 = Float32(0.0)
                    t3 = Float32(0.0)
                    q_row_base = q_nope_addr + (Int32(grp_i * self.hpb) + a_row) * Int32(128)
                    for ks in cutlass.range_constexpr(4):
                        b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(ks_words[ks])
                        swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                        if cutlass.const_expr(self.hpb == 8):
                            a0, a2 = ldmatrix_m8n8x2_b16(q_row_base + swiz_ch * Int32(16))
                            t0, t1, _, _ = mma_m16n8k16_f32_bf16(
                                t0, t1, Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1,
                            )
                        else:
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                            t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                    ks0 = ue8m0_zext_byte_to_fp32((sc_w0 >> Uint32(grp_i * 8)) & Uint32(0xFF))
                    ks1 = ue8m0_zext_byte_to_fp32((sc_w1 >> Uint32(grp_i * 8)) & Uint32(0xFF))
                    qk0 = qk0 + t0 * ks0
                    qk1 = qk1 + t1 * ks1
                    if cutlass.const_expr(self.hpb == 16):
                        qk2 = qk2 + t2 * ks0
                        qk3 = qk3 + t3 * ks1
            else:
                sc_w0 = ld_shared_u32(c0_pair_sc_addr + Int32(4))
                sc_w1 = ld_shared_u32(c0_pair_sc_addr + Int32(12))
                for grp_i in cutlass.range_constexpr(3):
                    grp: cutlass.Constexpr = 4 + grp_i
                    kb = cand_row_addr + Int32(grp * 64) + ltid * Int32(16)
                    u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                    ks_words = (u0, u1, u2, u3)
                    t0 = Float32(0.0)
                    t1 = Float32(0.0)
                    t2 = Float32(0.0)
                    t3 = Float32(0.0)
                    q_row_base = q_nope_addr + (Int32(grp * self.hpb) + a_row) * Int32(128)
                    for ks in cutlass.range_constexpr(4):
                        b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(ks_words[ks])
                        swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                        if cutlass.const_expr(self.hpb == 8):
                            a0, a2 = ldmatrix_m8n8x2_b16(q_row_base + swiz_ch * Int32(16))
                            t0, t1, _, _ = mma_m16n8k16_f32_bf16(
                                t0, t1, Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1,
                            )
                        else:
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                            t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                    ks0 = ue8m0_zext_byte_to_fp32((sc_w0 >> Uint32(grp_i * 8)) & Uint32(0xFF))
                    ks1 = ue8m0_zext_byte_to_fp32((sc_w1 >> Uint32(grp_i * 8)) & Uint32(0xFF))
                    qk0 = qk0 + t0 * ks0
                    qk1 = qk1 + t1 * ks1
                    if cutlass.const_expr(self.hpb == 16):
                        qk2 = qk2 + t2 * ks0
                        qk3 = qk3 + t3 * ks1

                rope_row_addr = cand_row_addr + Int32(MAIN_NOPE)
                q_rope_row = q_rope_addr + a_row * Int32(128)
                for ks in cutlass.range_constexpr(4):
                    b0 = ld_shared_u32(rope_row_addr + Int32(ks * 32) + ltid * Int32(4))
                    b1 = ld_shared_u32(rope_row_addr + Int32(ks * 32 + 16) + ltid * Int32(4))
                    swiz_rc = (Int32(ks * 2) + a_half) ^ h_xor
                    if cutlass.const_expr(self.hpb == 8):
                        a0, a2 = ldmatrix_m8n8x2_b16(q_rope_row + swiz_rc * Int32(16))
                        qk0, qk1, _, _ = mma_m16n8k16_f32_bf16(
                            qk0, qk1, Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b0, b1,
                        )
                    else:
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                        qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1)

                if cutlass.const_expr(self.hpb == 8):
                    st_shared_v2_f32(sm_p_wg_addr + qk_part_off, qk0, qk1)
                else:
                    st_shared_v4_f32(sm_p_wg_addr + qk_part_off, qk0, qk1, qk2, qk3)
            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)

            # S3 + S4 + S5: Combine QK halves, online softmax, write 8 copies of sm_p (7 scaled + 1 RoPE).
            lmax0 = Float32(-1.0e30)
            lmax1 = Float32(-1.0e30)
            p0 = Float32(0.0)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            if qk_half == Int32(0):
                valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
                if cutlass.const_expr(self.hpb == 8):
                    pq0, pq1 = ld_shared_v2_f32(sm_p_wg_addr + qk_part_off)
                    qk0 = qk0 + pq0
                    qk1 = qk1 + pq1
                    lmax0, lsum0, p0, p1 = qk_mask_and_local_softmax_hpb8(
                        qk0, qk1, valid_mask, c0, c1, sm_scale_log2
                    )
                    if ltid == Int32(0):
                        st_shared_v2_f32(
                            reduce_wg_addr + (qk_sub_warp * Int32(8) + gid) * Int32(8),
                            lmax0, lsum0,
                        )
                else:
                    pq0, pq1, pq2, pq3 = ld_shared_v4_f32(sm_p_wg_addr + qk_part_off)
                    qk0 = qk0 + pq0
                    qk1 = qk1 + pq1
                    qk2 = qk2 + pq2
                    qk3 = qk3 + pq3
                    lmax0, lsum0, lmax1, lsum1, p0, p1, p2, p3 = qk_mask_and_local_softmax_hpb16(
                        qk0, qk1, qk2, qk3, valid_mask, c0, c1, sm_scale_log2
                    )
                    if ltid == Int32(0):
                        st_shared_v4_f32(
                            reduce_wg_addr + (qk_sub_warp * Int32(8) + gid) * Int32(16),
                            lmax0, lsum0, lmax1, lsum1,
                        )
            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)

            p_xor = (gid >> Int32(1)) & Int32(3)
            p_write_off0 = gid * Int32(64) + (qk_sub_warp ^ p_xor) * Int32(16) + ltid * Int32(4)
            p_write_off1 = (gid + Int32(8)) * Int32(64) + (qk_sub_warp ^ p_xor) * Int32(16) + ltid * Int32(4)

            if cutlass.const_expr(self.hpb == 8):
                wm = cute.make_rmem_tensor((4,), Float32)
                ws = cute.make_rmem_tensor((4,), Float32)
                bmax = Float32(-1.0e30)
                for w_i in cutlass.range_constexpr(4):
                    mv, sv = ld_shared_v2_f32(reduce_wg_addr + (Int32(w_i * 8) + gid) * Int32(8))
                    wm[w_i] = mv
                    ws[w_i] = sv
                    bmax = fmax_f32(bmax, mv)
                bsum = Float32(0.0)
                for w_i in cutlass.range_constexpr(4):
                    if wm[w_i] > Float32(-1.0e29):
                        bsum = bsum + ws[w_i] * exp2_approx(wm[w_i] - bmax)
                new_m0 = fmax_f32(gmax0, bmax)
                alpha0 = exp2_approx(gmax0 - new_m0) if gmax0 > Float32(-1.0e29) else Float32(0.0)
                bscale0 = exp2_approx(bmax - new_m0) if bmax > Float32(-1.0e29) else Float32(0.0)
                for nt in cutlass.range_constexpr(8):
                    acc_frag[nt * 2 + 0] = acc_frag[nt * 2 + 0] * alpha0
                    acc_frag[nt * 2 + 1] = acc_frag[nt * 2 + 1] * alpha0
                gsum0 = gsum0 * alpha0 + bsum * bscale0
                gmax0 = new_m0

                if qk_half == Int32(0):
                    wr0 = exp2_approx(lmax0 - new_m0) if lmax0 > Float32(-1.0e29) else Float32(0.0)
                    p0w = p0 * wr0
                    p1w = p1 * wr0
                    s0_lo, s0_hi, s1_lo, s1_hi = ld_shared_v4_u32(c0_pair_sc_addr)
                    for g in cutlass.range_constexpr(4):
                        gs0 = ue8m0_zext_byte_to_fp32((s0_lo >> Uint32(g * 8)) & Uint32(0xFF))
                        gs1 = ue8m0_zext_byte_to_fp32((s1_lo >> Uint32(g * 8)) & Uint32(0xFF))
                        st_shared_u32(
                            sm_p_wg_addr + Int32(g * self.sm_p_group_bytes) + p_write_off0,
                            pack_f32x2_to_bfloat2(p0w * gs0, p1w * gs1),
                        )
                    for g_i in cutlass.range_constexpr(3):
                        g: cutlass.Constexpr = 4 + g_i
                        gs0 = ue8m0_zext_byte_to_fp32((s0_hi >> Uint32(g_i * 8)) & Uint32(0xFF))
                        gs1 = ue8m0_zext_byte_to_fp32((s1_hi >> Uint32(g_i * 8)) & Uint32(0xFF))
                        st_shared_u32(
                            sm_p_wg_addr + Int32(g * self.sm_p_group_bytes) + p_write_off0,
                            pack_f32x2_to_bfloat2(p0w * gs0, p1w * gs1),
                        )
                    st_shared_u32(
                        sm_p_wg_addr + Int32(7 * self.sm_p_group_bytes) + p_write_off0,
                        pack_f32x2_to_bfloat2(p0w, p1w),
                    )
            else:
                wm0 = cute.make_rmem_tensor((4,), Float32)
                ws0 = cute.make_rmem_tensor((4,), Float32)
                wm1 = cute.make_rmem_tensor((4,), Float32)
                ws1 = cute.make_rmem_tensor((4,), Float32)
                bmax0 = Float32(-1.0e30)
                bmax1 = Float32(-1.0e30)
                for w_i in cutlass.range_constexpr(4):
                    m0v, s0v, m1v, s1v = ld_shared_v4_f32(reduce_wg_addr + (Int32(w_i * 8) + gid) * Int32(16))
                    wm0[w_i] = m0v
                    ws0[w_i] = s0v
                    wm1[w_i] = m1v
                    ws1[w_i] = s1v
                    bmax0 = fmax_f32(bmax0, m0v)
                    bmax1 = fmax_f32(bmax1, m1v)
                bsum0 = Float32(0.0)
                bsum1 = Float32(0.0)
                for w_i in cutlass.range_constexpr(4):
                    if wm0[w_i] > Float32(-1.0e29):
                        bsum0 = bsum0 + ws0[w_i] * exp2_approx(wm0[w_i] - bmax0)
                    if wm1[w_i] > Float32(-1.0e29):
                        bsum1 = bsum1 + ws1[w_i] * exp2_approx(wm1[w_i] - bmax1)
                new_m0 = fmax_f32(gmax0, bmax0)
                new_m1 = fmax_f32(gmax1, bmax1)
                alpha0 = exp2_approx(gmax0 - new_m0) if gmax0 > Float32(-1.0e29) else Float32(0.0)
                alpha1 = exp2_approx(gmax1 - new_m1) if gmax1 > Float32(-1.0e29) else Float32(0.0)
                bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
                bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = nt * 4
                    acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
                    acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
                    acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
                    acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1
                gsum0 = gsum0 * alpha0 + bsum0 * bscale0
                gsum1 = gsum1 * alpha1 + bsum1 * bscale1
                gmax0 = new_m0
                gmax1 = new_m1

                if qk_half == Int32(0):
                    wr0 = exp2_approx(lmax0 - new_m0) if lmax0 > Float32(-1.0e29) else Float32(0.0)
                    wr1 = exp2_approx(lmax1 - new_m1) if lmax1 > Float32(-1.0e29) else Float32(0.0)
                    p0w = p0 * wr0
                    p1w = p1 * wr0
                    p2w = p2 * wr1
                    p3w = p3 * wr1
                    s0_lo, s0_hi, s1_lo, s1_hi = ld_shared_v4_u32(c0_pair_sc_addr)
                    for g in cutlass.range_constexpr(4):
                        gs0 = ue8m0_zext_byte_to_fp32((s0_lo >> Uint32(g * 8)) & Uint32(0xFF))
                        gs1 = ue8m0_zext_byte_to_fp32((s1_lo >> Uint32(g * 8)) & Uint32(0xFF))
                        g_off: cutlass.Constexpr = g * self.sm_p_group_bytes
                        st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_write_off0, pack_f32x2_to_bfloat2(p0w * gs0, p1w * gs1))
                        st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_write_off1, pack_f32x2_to_bfloat2(p2w * gs0, p3w * gs1))
                    for g_i in cutlass.range_constexpr(3):
                        g: cutlass.Constexpr = 4 + g_i
                        gs0 = ue8m0_zext_byte_to_fp32((s0_hi >> Uint32(g_i * 8)) & Uint32(0xFF))
                        gs1 = ue8m0_zext_byte_to_fp32((s1_hi >> Uint32(g_i * 8)) & Uint32(0xFF))
                        g_off: cutlass.Constexpr = g * self.sm_p_group_bytes
                        st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_write_off0, pack_f32x2_to_bfloat2(p0w * gs0, p1w * gs1))
                        st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_write_off1, pack_f32x2_to_bfloat2(p2w * gs0, p3w * gs1))
                    r_off: cutlass.Constexpr = 7 * self.sm_p_group_bytes
                    st_shared_u32(sm_p_wg_addr + Int32(r_off) + p_write_off0, pack_f32x2_to_bfloat2(p0w, p1w))
                    st_shared_u32(sm_p_wg_addr + Int32(r_off) + p_write_off1, pack_f32x2_to_bfloat2(p2w, p3w))
            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)

            # S6: PV via Tensor Core BF16 MMA (warps 0..6 E4M3 NoPE, warp 7 BF16 RoPE).
            l16 = lane & Int32(15)
            v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
            vbase = (
                kv_buf
                + (v_perm_row >> Int32(1)) * Int32(_HCA_PAIR_STRIDE)
                + (v_perm_row & Int32(1)) * Int32(PAYLOAD_BYTES)
                + w_in_wg * Int32(64)
            )
            sm_p_warp_addr = sm_p_wg_addr + w_in_wg * Int32(self.sm_p_group_bytes)
            p_rd_xor = (a_row >> Int32(1)) & Int32(3)
            matrix = lane >> Int32(3)
            matrix_row = lane & Int32(7)

            for ks in cutlass.range(2, unroll=1):
                swiz_c = (ks * Int32(2) + a_half) ^ p_rd_xor
                if cutlass.const_expr(self.hpb == 8):
                    pa0, pa2 = ldmatrix_m8n8x2_b16(sm_p_warp_addr + a_row * Int32(64) + swiz_c * Int32(16))
                else:
                    pa0, pa1, pa2, pa3 = ldmatrix_m8n8x4_b16(sm_p_warp_addr + a_row * Int32(64) + swiz_c * Int32(16))

                if w_in_wg < Int32(7):
                    next_code = Uint32(0)
                    v_ks_base = vbase + ks * Int32(8 * _HCA_PAIR_STRIDE)
                    for nt in cutlass.range_constexpr(8):
                        code = Uint32(0)
                        if cutlass.const_expr(nt % 2 == 0):
                            code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((nt // 2) * 16))
                        else:
                            code = next_code
                        vb0, vb1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(code)
                        if cutlass.const_expr(self.hpb == 8):
                            d0, d1, _, _ = mma_m16n8k16_f32_bf16(
                                acc_frag[nt * 2 + 0], acc_frag[nt * 2 + 1], Float32(0.0), Float32(0.0),
                                pa0, Uint32(0), pa2, Uint32(0), vb0, vb1,
                            )
                            acc_frag[nt * 2 + 0] = d0
                            acc_frag[nt * 2 + 1] = d1
                        else:
                            bi_i: cutlass.Constexpr = nt * 4
                            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                                acc_frag[bi_i + 0], acc_frag[bi_i + 1], acc_frag[bi_i + 2], acc_frag[bi_i + 3],
                                pa0, pa1, pa2, pa3, vb0, vb1,
                            )
                            acc_frag[bi_i + 0] = d0
                            acc_frag[bi_i + 1] = d1
                            acc_frag[bi_i + 2] = d2
                            acc_frag[bi_i + 3] = d3
                else:
                    krow = ks * Int32(16) + (matrix & Int32(1)) * Int32(8) + matrix_row
                    rope_row_base = (
                        kv_buf
                        + (krow >> Int32(1)) * Int32(_HCA_PAIR_STRIDE)
                        + (krow & Int32(1)) * Int32(PAYLOAD_BYTES)
                        + Int32(MAIN_NOPE)
                    )
                    for pair in cutlass.range_constexpr(4):
                        col_off = Int32(pair * 32) + (matrix >> Int32(1)) * Int32(16)
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_trans_b16(rope_row_base + col_off)
                        nt0: cutlass.Constexpr = pair * 2
                        nt1: cutlass.Constexpr = pair * 2 + 1
                        if cutlass.const_expr(self.hpb == 8):
                            d0, d1, _, _ = mma_m16n8k16_f32_bf16(
                                acc_frag[nt0 * 2 + 0], acc_frag[nt0 * 2 + 1], Float32(0.0), Float32(0.0),
                                pa0, Uint32(0), pa2, Uint32(0), b0, b1,
                            )
                            acc_frag[nt0 * 2 + 0] = d0
                            acc_frag[nt0 * 2 + 1] = d1
                            e0, e1, _, _ = mma_m16n8k16_f32_bf16(
                                acc_frag[nt1 * 2 + 0], acc_frag[nt1 * 2 + 1], Float32(0.0), Float32(0.0),
                                pa0, Uint32(0), pa2, Uint32(0), b2, b3,
                            )
                            acc_frag[nt1 * 2 + 0] = e0
                            acc_frag[nt1 * 2 + 1] = e1
                        else:
                            i0: cutlass.Constexpr = nt0 * 4
                            i1: cutlass.Constexpr = nt1 * 4
                            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                                acc_frag[i0 + 0], acc_frag[i0 + 1], acc_frag[i0 + 2], acc_frag[i0 + 3],
                                pa0, pa1, pa2, pa3, b0, b1,
                            )
                            acc_frag[i0 + 0] = d0
                            acc_frag[i0 + 1] = d1
                            acc_frag[i0 + 2] = d2
                            acc_frag[i0 + 3] = d3
                            e0, e1, e2, e3 = mma_m16n8k16_f32_bf16(
                                acc_frag[i1 + 0], acc_frag[i1 + 1], acc_frag[i1 + 2], acc_frag[i1 + 3],
                                pa0, pa1, pa2, pa3, b2, b3,
                            )
                            acc_frag[i1 + 0] = e0
                            acc_frag[i1 + 1] = e1
                            acc_frag[i1 + 2] = e2
                            acc_frag[i1 + 3] = e3

            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)
            if wg_tid == Int32(0):
                cute.arch.mbarrier_arrive(mbar_base + Int32(self.stages) + slot)
            if cutlass.const_expr(self.n_wg == 2 and self.stages == 4):
                slot = slot ^ Int32(2)
                if slot < Int32(2):
                    phase = phase ^ Int32(1)
            elif cutlass.const_expr(self.n_wg == 2 and self.stages == 3):
                slot, phase = mbarrier_step_2wg_3stage(slot, phase)
            else:
                slot = (slot + Int32(1))
                if slot == Int32(self.stages):
                    slot = Int32(0)
                    phase = phase ^ Int32(1)
        return gmax0, gsum0, gmax1, gsum1

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        positions: cute.Pointer,
        sequence_ids: cute.Pointer,
        compressed_pages: cute.Pointer,
        compressed_cache: cute.Pointer,
        swa_slots: cute.Pointer,
        swa_cache: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        lse: cute.Pointer,
        table_stride: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        head_tile = Int32(cute.arch.block_idx()[0])
        query_row = Int32(cute.arch.block_idx()[1])
        head_base = head_tile * Int32(self.hpb)

        pos = positions[Int64(query_row)]
        if pos < Int32(0):
            write_empty_row_and_exit(
                out, lse, sink, query_row, head_base, Int32(self.heads), tid,
                hpb=self.hpb, dim=MAIN_HEAD, num_threads=self.num_threads,
            )

        length = pos + Int32(1)
        ncomp = length // Int32(_CHUNK)
        nwin = cutlass.min(length, Int32(_WINDOW))
        total = ncomp + nwin
        active_chunks = (total + Int32(self.bi - 1)) // Int32(self.bi)
        page_table_offset = Int64(sequence_ids[Int64(query_row)]) * Int64(table_stride)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        kv_base_addr = shared_ptr_to_u32(st.kv.data_ptr())
        q_nope_addr = shared_ptr_to_u32(st.q_nope.data_ptr())
        q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        swa_src_stage_addr = shared_ptr_to_u32(st.swa_src_stage.data_ptr())
        swa_dst_stage_addr = shared_ptr_to_u32(st.swa_dst_stage.data_ptr())
        swa_sc_dst_stage_addr = shared_ptr_to_u32(st.swa_sc_dst_stage.data_ptr())
        tok_mask_base_addr = shared_ptr_to_u32(st.tok_mask.data_ptr())
        mbar_base = st.mbar.data_ptr()

        if tid == Int32(0):
            for mb_i in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_base + Int32(mb_i), Int32(33))
                cute.arch.mbarrier_init(mbar_base + Int32(self.stages + mb_i), Int32(1))
            fence_mbarrier_init_release_cluster()
        cute.arch.barrier()

        kv_stage_bytes = Int32((self.bi // 2) * _HCA_PAIR_STRIDE)

        if warp_id == Int32(self.math_warps):
            comp_base = Int64(compressed_cache.toint())
            swa_base = Int64(swa_cache.toint())
            prod_slot = Int32(0)
            prod_phase = Int32(1)
            for local_chunk in cutlass.range(active_chunks, unroll=1):
                token_begin = Int32(local_chunk) * Int32(self.bi)
                cute.arch.mbarrier_wait(mbar_base + Int32(self.stages) + prod_slot, phase=prod_phase)
                _io_gather_hca_chunk(
                    comp_base, swa_base, compressed_pages, swa_slots,
                    page_table_offset, query_row,
                    kv_base_addr + prod_slot * kv_stage_bytes,
                    tok_mask_base_addr + prod_slot * Int32(4),
                    swa_src_stage_addr, swa_dst_stage_addr, swa_sc_dst_stage_addr,
                    mbar_base + prod_slot,
                    token_begin, ncomp, total, lane,
                )
                prod_slot = prod_slot + Int32(1)
                if prod_slot == Int32(self.stages):
                    prod_slot = Int32(0)
                    prod_phase = prod_phase ^ Int32(1)
        else:
            gid = lane >> Int32(2)
            ltid = lane & Int32(3)
            q_gmem_base = Int64(q.toint()) + (Int64(query_row) * Int64(self.heads) + Int64(head_base)) * Int64(MAIN_HEAD * 2)

            # S0: Cooperative XOR-swizzled Q staging (448 NoPE permuted in 64-dim groups + 64 RoPE).
            total_nope_vecs: cutlass.Constexpr = self.hpb * 56
            idx_q = tid
            while idx_q < Int32(total_nope_vecs):
                h_loc = idx_q // Int32(56)
                v_loc = idx_q - h_loc * Int32(56)
                u0, u1, u2, u3 = ld_global_nc_v4_u32(
                    q_gmem_base + Int64(h_loc) * Int64(MAIN_HEAD * 2) + Int64(v_loc * 16)
                )
                grp = v_loc >> Int32(3)
                in_grp = v_loc & Int32(7)
                l = in_grp >> Int32(1)
                seg = in_grp & Int32(1)
                ch0 = seg * Int32(4)
                h_xor = h_loc & Int32(7)
                row_base = q_nope_addr + (grp * Int32(self.hpb) + h_loc) * Int32(128)
                st_shared_u32(row_base + ((ch0 + Int32(0)) ^ h_xor) * Int32(16) + l * Int32(4), u0)
                st_shared_u32(row_base + ((ch0 + Int32(1)) ^ h_xor) * Int32(16) + l * Int32(4), u1)
                st_shared_u32(row_base + ((ch0 + Int32(2)) ^ h_xor) * Int32(16) + l * Int32(4), u2)
                st_shared_u32(row_base + ((ch0 + Int32(3)) ^ h_xor) * Int32(16) + l * Int32(4), u3)
                idx_q = idx_q + Int32(self.math_threads)

            total_rope_vecs: cutlass.Constexpr = self.hpb * 8
            idx_r = tid
            while idx_r < Int32(total_rope_vecs):
                rh = idx_r >> Int32(3)
                rc = idx_r & Int32(7)
                r0, r1, r2, r3 = ld_global_nc_v4_u32(
                    q_gmem_base + Int64(rh) * Int64(MAIN_HEAD * 2) + Int64(MAIN_NOPE * 2 + rc * 16)
                )
                st_shared_v4_u32(q_rope_addr + rh * Int32(128) + (rc ^ (rh & Int32(7))) * Int32(16), r0, r1, r2, r3)
                idx_r = idx_r + Int32(self.math_threads)

            cute.arch.barrier(barrier_id=5, number_of_threads=self.math_threads)

            acc_frag = cute.make_rmem_tensor((self.acc_elems,), Float32)
            for i in cutlass.range_constexpr(self.acc_elems):
                acc_frag[i] = Float32(0.0)
            sm_scale_log2 = Float32(float(MAIN_HEAD) ** -0.5 * _LOG2E)
            gmax0 = Float32(-1.0e30)
            gmax1 = Float32(-1.0e30)
            gsum0 = Float32(0.0)
            gsum1 = Float32(0.0)

            if cutlass.const_expr(self.n_wg == 2):
                wg = warp_id >> Int32(3)
                w_in_wg = warp_id & Int32(7)
                wg_tid = tid & Int32(255)
                if wg == Int32(0):
                    wg0_chunks = (active_chunks + Int32(1)) >> Int32(1)
                    gmax0, gsum0, gmax1, gsum1 = self._run_wg_loop(
                        wg0_chunks, kv_base_addr, q_nope_addr, q_rope_addr,
                        sm_p_addr, reduce_addr, tok_mask_base_addr,
                        mbar_base, sm_scale_log2, w_in_wg, wg_tid, lane, gid, ltid, acc_frag,
                        slot_init=0, barrier_id=3,
                    )
                else:
                    wg1_chunks = active_chunks >> Int32(1)
                    gmax0, gsum0, gmax1, gsum1 = self._run_wg_loop(
                        wg1_chunks, kv_base_addr, q_nope_addr, q_rope_addr,
                        sm_p_addr + Int32(self.sm_p_wg_bytes),
                        reduce_addr + Int32(self.reduce_wg_bytes),
                        tok_mask_base_addr, mbar_base, sm_scale_log2, w_in_wg, wg_tid, lane, gid, ltid, acc_frag,
                        slot_init=1, barrier_id=4,
                    )

                # Merge WG1 -> WG0 inside dead kv SMEM, fold FP32 sink, write output.
                cute.arch.barrier(barrier_id=5, number_of_threads=512)
                if wg == Int32(1):
                    for nt in cutlass.range_constexpr(8):
                        d0 = w_in_wg * Int32(64) + Int32(nt * 8) + ltid * Int32(2)
                        if cutlass.const_expr(self.hpb == 8):
                            st_shared_v2_f32(
                                kv_base_addr + (gid * Int32(512) + d0) * Int32(4),
                                acc_frag[nt * 2 + 0], acc_frag[nt * 2 + 1],
                            )
                        else:
                            bi_i: cutlass.Constexpr = nt * 4
                            st_shared_v2_f32(
                                kv_base_addr + (gid * Int32(512) + d0) * Int32(4),
                                acc_frag[bi_i + 0], acc_frag[bi_i + 1],
                            )
                            st_shared_v2_f32(
                                kv_base_addr + ((gid + Int32(8)) * Int32(512) + d0) * Int32(4),
                                acc_frag[bi_i + 2], acc_frag[bi_i + 3],
                            )
                    if w_in_wg == Int32(0) and ltid == Int32(0):
                        st_shared_v2_f32(kv_base_addr + Int32(self.hpb * 512 * 4) + gid * Int32(8), gmax0, gsum0)
                        if cutlass.const_expr(self.hpb == 16):
                            st_shared_v2_f32(
                                kv_base_addr + Int32(self.hpb * 512 * 4) + (gid + Int32(8)) * Int32(8),
                                gmax1, gsum1,
                            )
                cute.arch.barrier(barrier_id=5, number_of_threads=512)

                if wg == Int32(0):
                    out_row_base = Int64(out.toint()) + (Int64(query_row) * Int64(self.heads) + Int64(head_base)) * Int64(MAIN_HEAD * 2)
                    m1_0, s1_0 = ld_shared_v2_f32(kv_base_addr + Int32(self.hpb * 512 * 4) + gid * Int32(8))
                    m_fin0 = fmax_f32(gmax0, m1_0)
                    w0_0 = exp2_approx(gmax0 - m_fin0) if gmax0 > Float32(-1.0e29) else Float32(0.0)
                    w1_0 = exp2_approx(m1_0 - m_fin0) if m1_0 > Float32(-1.0e29) else Float32(0.0)
                    s_comb0 = gsum0 * w0_0 + s1_0 * w1_0
                    alpha_s0, inv0, lse0 = finalize_with_sink_log2(m_fin0, s_comb0, Float32(sink[head_base + gid]))
                    scale0_a = w0_0 * alpha_s0 * inv0
                    scale0_b = w1_0 * alpha_s0 * inv0

                    if cutlass.const_expr(self.hpb == 16):
                        m1_1, s1_1 = ld_shared_v2_f32(kv_base_addr + Int32(self.hpb * 512 * 4) + (gid + Int32(8)) * Int32(8))
                        m_fin1 = fmax_f32(gmax1, m1_1)
                        w0_1 = exp2_approx(gmax1 - m_fin1) if gmax1 > Float32(-1.0e29) else Float32(0.0)
                        w1_1 = exp2_approx(m1_1 - m_fin1) if m1_1 > Float32(-1.0e29) else Float32(0.0)
                        s_comb1 = gsum1 * w0_1 + s1_1 * w1_1
                        alpha_s1, inv1, lse1 = finalize_with_sink_log2(m_fin1, s_comb1, Float32(sink[head_base + gid + Int32(8)]))
                        scale1_a = w0_1 * alpha_s1 * inv1
                        scale1_b = w1_1 * alpha_s1 * inv1

                    for nt in cutlass.range_constexpr(8):
                        d0 = w_in_wg * Int32(64) + Int32(nt * 8) + ltid * Int32(2)
                        v1_0, v1_1 = ld_shared_v2_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4))
                        if cutlass.const_expr(self.hpb == 8):
                            o0 = acc_frag[nt * 2 + 0] * scale0_a + v1_0 * scale0_b
                            o1 = acc_frag[nt * 2 + 1] * scale0_a + v1_1 * scale0_b
                            store_bf16x2(out_row_base + (Int64(gid) * Int64(MAIN_HEAD) + Int64(d0)) * Int64(2), o0, o1)
                        else:
                            bi_i: cutlass.Constexpr = nt * 4
                            o0 = acc_frag[bi_i + 0] * scale0_a + v1_0 * scale0_b
                            o1 = acc_frag[bi_i + 1] * scale0_a + v1_1 * scale0_b
                            store_bf16x2(out_row_base + (Int64(gid) * Int64(MAIN_HEAD) + Int64(d0)) * Int64(2), o0, o1)
                            v2_0, v2_1 = ld_shared_v2_f32(kv_base_addr + ((gid + Int32(8)) * Int32(512) + d0) * Int32(4))
                            o2 = acc_frag[bi_i + 2] * scale1_a + v2_0 * scale1_b
                            o3 = acc_frag[bi_i + 3] * scale1_a + v2_1 * scale1_b
                            store_bf16x2(out_row_base + (Int64(gid + Int32(8)) * Int64(MAIN_HEAD) + Int64(d0)) * Int64(2), o2, o3)

                    if w_in_wg == Int32(0) and ltid == Int32(0):
                        lse_row_base = Int64(query_row) * Int64(self.heads) + Int64(head_base)
                        lse[lse_row_base + Int64(gid)] = lse0
                        if cutlass.const_expr(self.hpb == 16):
                            lse[lse_row_base + Int64(gid + Int32(8))] = lse1
            else:
                gmax0, gsum0, gmax1, gsum1 = self._run_wg_loop(
                    active_chunks, kv_base_addr, q_nope_addr, q_rope_addr,
                    sm_p_addr, reduce_addr, tok_mask_base_addr,
                    mbar_base, sm_scale_log2, warp_id, tid, lane, gid, ltid, acc_frag,
                    slot_init=0, barrier_id=3,
                )
                out_row_base = Int64(out.toint()) + (Int64(query_row) * Int64(self.heads) + Int64(head_base)) * Int64(MAIN_HEAD * 2)
                alpha_s0, inv0, lse0 = finalize_with_sink_log2(gmax0, gsum0, Float32(sink[head_base + gid]))
                scale0 = alpha_s0 * inv0
                alpha_s1, inv1, lse1 = finalize_with_sink_log2(gmax1, gsum1, Float32(sink[head_base + gid + Int32(8)]))
                scale1 = alpha_s1 * inv1
                for nt in cutlass.range_constexpr(8):
                    d0 = warp_id * Int32(64) + Int32(nt * 8) + ltid * Int32(2)
                    bi_i: cutlass.Constexpr = nt * 4
                    store_bf16x2(
                        out_row_base + (Int64(gid) * Int64(MAIN_HEAD) + Int64(d0)) * Int64(2),
                        acc_frag[bi_i + 0] * scale0, acc_frag[bi_i + 1] * scale0,
                    )
                    store_bf16x2(
                        out_row_base + (Int64(gid + Int32(8)) * Int64(MAIN_HEAD) + Int64(d0)) * Int64(2),
                        acc_frag[bi_i + 2] * scale1, acc_frag[bi_i + 3] * scale1,
                    )
                if warp_id == Int32(0) and ltid == Int32(0):
                    lse_row_base = Int64(query_row) * Int64(self.heads) + Int64(head_base)
                    lse[lse_row_base + Int64(gid)] = lse0
                    lse[lse_row_base + Int64(gid + Int32(8))] = lse1


def compile_ernie55_hca_aot(*, heads: int = 64, _hpb: int | None = None, _n_wg: int | None = None):
    """Compile target HCA for TP1 (64 local heads) or TP2 (32 local heads)."""
    if heads not in (32, 64):
        raise ValueError("ERNIE target HCA requires 32 or 64 local heads")
    hpb = 16 if _hpb is None else int(_hpb)
    n_wg = 1 if _n_wg is None else int(_n_wg)
    extra_key = () if (_hpb is None and _n_wg is None) else (hpb, n_wg)
    return compile_program(
        _DenseHCA(heads, hpb=hpb, n_wg=n_wg), name=f"ernie55_hca_h{heads}",
        operands=(
            Operand("q", torch.bfloat16, f"[rows,{heads},512]"),
            Operand("positions", torch.int32, "[rows]"),
            Operand("sequence_ids", torch.int32, "[rows]"),
            Operand("compressed_pages", torch.int32, "[sequences,table_stride]"),
            Operand("compressed_cache", torch.uint8, f"[pages,{_PAGE_BYTES}]"),
            Operand("swa_slots", torch.int32, f"[rows,{_WINDOW}]"),
            Operand("swa_cache", torch.uint8, f"[slots,{_WINDOW_SLOT}]"),
            Operand("sink", torch.float32, f"[{heads}]"),
            Operand("out", torch.bfloat16, f"[rows,{heads},512]", "out"),
            Operand("lse", torch.float32, f"[rows,{heads}]", "out"),
        ),
        scalars=(Scalar("rows"), Scalar("table_stride")),
        geometry={"heads": heads, "compress_ratio": _CHUNK, "window": _WINDOW},
        key=(heads, *extra_key), doc=__doc__)
