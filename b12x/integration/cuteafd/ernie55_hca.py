"""ERNIE target HCA over native compressed C128 pages and the overlapping SWA.

The logical keys are all completed chunks followed by the chronological window
(including the current token). Both include token 127 at the first boundary.
The caller maps each row to a sequence's physical two-record compressed pages
and supplies the window slots, which may point into committed rings or private
prefill/verification storage in the same 584-byte-slot arena.

SM120/SM121 Tensor Core HCA architecture:
- Decode / verification (``rows <= 64``, covering CuteAFD's ``DECODE_ROWS=64`` budget):
  dispatches to the warp-specialized 9-warp (``n_wg=1``, ``hpb=16``, ``bi=32``,
  ``stages=3``) Tensor Core kernel (``_DenseHCA``) using ``1168 B`` Pair-TMA,
  8-way parallel unaligned SWA compaction, dedicated ``2 KB`` ``qk_part`` +
  lockless non-blocking ``mbarrier_arrive``, and deterministic per-row split-K
  across SMs (``grid=(rows * (heads // 16), grid_splits, 1)``) where ``row_splits``
  depends ONLY on that row's key count and static ``device_sm_count`` (never live
  batch ``rows``), keeping ``spec == decode`` 100% bitwise identical across all
  decode/verify batch sizes ``rows in 1..64``. Single-split rows bypass scratch and
  merge completely; multi-split rows emit FP32 partial sums coalesced
  into a zero-SMEM, barrier-free 2-way pipelined warp merge (``Ernie55SplitMerge``).
- Wide prefill (``rows > 64``, strictly outside the decode/verify ``DECODE_ROWS``
  invariance contract): dispatches to the 8-warp (``hpb=32, n_wg=2, bi=32,
  stages=2, splits=1``) prefill kernel (``_PrefillHCA``) with 2-level FP32
  accumulation and zero split-merge scratch traffic; not required to be
  bitwise-invariant with ``rows <= 64`` decode/verify batches.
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
    div_full_f32,
    fmax_f32,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m16n16x1_trans_b8,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2,
    pack_f32x2_to_half2,
    shared_ptr_to_u32,
    st_global_v2_f32,
    st_shared_u32,
    st_shared_v4_u32,
)
from b12x.attention.dense_mla._forward import _exit_thread
from b12x.attention.dsv4_compressor._cute import (
    MAIN_HEAD,
    MAIN_NOPE,
    PAYLOAD_BYTES,
    SCALE_BYTES,
    main_page_bytes,
)
from ._common import Operand, Scalar, compile_program
from ._live_rows import load_live_rows, with_live_rows


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows
from ._ernie55_attn_common import (
    _LOG2E,
    Ernie55SplitMerge,
    ballot_sync,
    coalesced_emit_16x512_u16_from_smem,
    coalesced_emit_16x512_u16_from_smem_4warp,
    compute_device_max_splits,
    compute_row_splits,
    exp2_approx,
    fence_mbarrier_init_release_cluster,
    finalize_with_sink_log2,
    lanemask_lt,
    ld_shared_u64,
    ld_shared_v2_f32,
    popc_u32,
    qk_mask_and_local_softmax_1row,
    scratch_per_row_bytes,
    split_chunk_range,
    st_shared_u64,
    st_shared_v2_f32,
    st_shared_v2_u32,
    ue8m0_zext_byte_to_fp32,
    warp_sum_i32,
    wg_barrier_128,
    write_empty_row_and_exit,
    zero_smem_bytes,
)

_CHUNK = 128
_WINDOW = 128
_PAGE_BYTES = main_page_bytes(_CHUNK)      # 1728 B
_WINDOW_SLOT = PAYLOAD_BYTES + SCALE_BYTES  # 584 B
_HCA_PAIR_BYTES = 2 * PAYLOAD_BYTES + 2 * SCALE_BYTES  # 1168 B contiguous per compressed page
_HCA_PAIR_STRIDE = 1200  # 1168 B + 32 B pad -> conflict-free for transposed ldmatrix

DEFAULT_HCA_MAX_SPLITS = 4
DEFAULT_HCA_SPLIT_CHUNK = 64
DEFAULT_HCA_PARTIAL_FMT = "fp32"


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
    *,
    bi: cutlass.Constexpr = 32,
):
    """Gather one 16- or 32-key mixed compressed/SWA chunk via 1168 B Pair-TMA & 8-way SWA ILP."""
    full_mbar_addr = shared_ptr_to_u32(full_mbar_ptr)
    tok = token_begin + io_lane
    in_chunk = Int32(1) if io_lane < Int32(bi) else Int32(0)
    is_comp = Int32(1) if (in_chunk != Int32(0) and tok < ncomp) else Int32(0)
    is_swa = Int32(1) if (in_chunk != Int32(0) and tok >= ncomp and tok < total) else Int32(0)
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
    elif in_chunk != Int32(0):
        zero_smem_bytes(row_payload_dst, num_bytes=PAYLOAD_BYTES)
        st_shared_v2_u32(row_scale_dst, Uint32(0), Uint32(0))

    tx_bytes = warp_sum_i32(tma_bytes)
    if io_lane == Int32(0):
        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, tx_bytes)
    cute.arch.sync_warp()
    if tma_bytes != Int32(0):
        cp_async_bulk_g2s_mbar(tma_dst, tma_src, tma_bytes, full_mbar_addr)
    if need_sc != Int32(0):
        sc0, sc1 = ld_global_nc_v2_u32(sc_src)
        st_shared_v2_u32(row_scale_dst, sc0, sc1)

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
                if in_grp == Int32(0):
                    sc_e = ld_shared_u32(swa_sc_dst_stage_addr + k * Int32(4))
                    sc0, sc1 = ld_global_nc_v2_u32(s_e + Int64(PAYLOAD_BYTES))
                    st_shared_v2_u32(sc_e, sc0, sc1)
                for blk_i in cutlass.range_constexpr(3):
                    off_b: cutlass.Constexpr = blk_i * 192
                    a0, a1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + off_b + 0))
                    b0, b1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + off_b + 32))
                    c0, c1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + off_b + 64))
                    d0, d1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + off_b + 96))
                    e0, e1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + off_b + 128))
                    f0, f1 = ld_global_nc_v2_u32(s_e + Int64(in_grp * 8 + off_b + 160))
                    st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(off_b + 0), a0, a1)
                    st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(off_b + 32), b0, b1)
                    st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(off_b + 64), c0, c1)
                    st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(off_b + 96), d0, d1)
                    st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(off_b + 128), e0, e1)
                    st_shared_v2_u32(d_e + in_grp * Int32(8) + Int32(off_b + 160), f0, f1)
            k_base = k_base + Int32(8)

    cute.arch.sync_warp()
    cute.arch.mbarrier_arrive(full_mbar_ptr)


class _DenseHCA:
    """SM120/SM121 Tensor Core HCA kernel (``hpb=16, n_wg=1, bi=32, stages=3``) with deterministic split-K."""

    def __init__(
        self,
        heads: int,
        *,
        max_splits: int = DEFAULT_HCA_MAX_SPLITS,
        split_chunk: int = DEFAULT_HCA_SPLIT_CHUNK,
        partial_fmt: str = DEFAULT_HCA_PARTIAL_FMT,
    ):
        self.heads = int(heads)
        self.hpb = 16
        self.n_wg = 1
        self.bi = 32
        self.stages = 3
        self.max_splits = int(max_splits)
        self.split_chunk = int(split_chunk)
        self.partial_fmt = str(partial_fmt)
        if self.partial_fmt not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"unsupported partial_fmt={partial_fmt!r}")
        if self.max_splits > 1 and self.split_chunk < self.bi:
            raise ValueError(f"split_chunk ({self.split_chunk}) must be >= bi ({self.bi})")
        self.head_tiles = self.heads // self.hpb
        self.math_warps = 8
        self.math_threads = 256
        self.num_threads = 288
        self.sm_p_group_elems = self.hpb * self.bi
        self.sm_p_group_bytes = self.sm_p_group_elems * 2
        self.sm_p_wg_bytes = 8 * self.sm_p_group_bytes
        self.qk_part_elems_per_lane = 2
        self.qk_part_wg_bytes = 2 * 4 * 32 * self.qk_part_elems_per_lane * 4
        self.sm_p_wg_stride = self.sm_p_wg_bytes
        self.reduce_wg_bytes = 4 * self.hpb * 2 * 4
        self.acc_elems = 32

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, (self.stages * self.bi // 2) * _HCA_PAIR_STRIDE], 128],
            "q_nope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * MAIN_NOPE], 128],
            "q_rope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * 64], 128],
            "sm_p": cute.struct.Align[cute.struct.MemRange[BFloat16, self.sm_p_wg_stride // 2], 128],
            "qk_part": cute.struct.Align[cute.struct.MemRange[Float32, self.qk_part_wg_bytes // 4], 16],
            "reduce": cute.struct.Align[cute.struct.MemRange[Float32, self.reduce_wg_bytes // 4], 16],
            "swa_src_stage": cute.struct.Align[cute.struct.MemRange[Int64, 32], 16],
            "swa_dst_stage": cute.struct.Align[cute.struct.MemRange[Uint32, 32], 16],
            "swa_sc_dst_stage": cute.struct.Align[cute.struct.MemRange[Uint32, 32], 16],
            "tok_mask": cute.struct.Align[cute.struct.MemRange[Uint32, max(4, self.stages)], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 2 * self.stages], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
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
        acc_part: cute.Pointer,
        lse_part: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        grid_splits = (
            compute_device_max_splits(device_sm_count, max_splits=self.max_splits)
            if cutlass.const_expr(self.max_splits > 1)
            else Int32(1)
        )
        grid_dims = (rows * Int32(self.head_tiles), grid_splits, 1)
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(
                q, positions, sequence_ids, compressed_pages, compressed_cache,
                swa_slots, swa_cache, sink, out, lse, acc_part, lse_part,
                table_stride, device_sm_count,
            ).launch(
                grid=grid_dims,
                block=(self.num_threads, 1, 1),
                stream=stream,
            )
        else:
            self.kernel(
                q, positions, sequence_ids, compressed_pages, compressed_cache,
                swa_slots, swa_cache, sink, out, lse, acc_part, lse_part,
                table_stride, device_sm_count, rows, live_rows_ptr,
            ).launch(
                grid=grid_dims,
                block=(self.num_threads, 1, 1),
                stream=stream,
            )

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
        acc_part: cute.Pointer,
        lse_part: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
    ):
        grid_splits = (
            compute_device_max_splits(device_sm_count, max_splits=self.max_splits)
            if cutlass.const_expr(self.max_splits > 1)
            else Int32(1)
        )
        grid_dims = (rows * Int32(self.head_tiles), grid_splits, 1)
        self.kernel(
            q, positions, sequence_ids, compressed_pages, compressed_cache,
            swa_slots, swa_cache, sink, out, lse, acc_part, lse_part,
            table_stride, device_sm_count,
        ).launch(
            grid=grid_dims,
            block=(self.num_threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _stage_q_smem(self, q_gmem_base: Int64, q_nope_addr: Int32, q_rope_addr: Int32, tid: Int32):
        """Cooperative XOR-swizzled Q staging (448 NoPE permuted in 64-dim groups + 64 RoPE)."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        for h_iter in cutlass.range_constexpr(2):
            h_loc = warp + Int32(h_iter * 8)
            h_xor = h_loc & Int32(7)
            row_q_ptr = q_gmem_base + Int64(h_loc) * Int64(MAIN_HEAD * 2)
            for seg_i in cutlass.range_constexpr(2):
                v_loc = lane + Int32(seg_i * 32)
                if cutlass.const_expr(seg_i == 0) or (lane < Int32(24)):
                    u0, u1, u2, u3 = ld_global_nc_v4_u32(row_q_ptr + Int64(v_loc * 16))
                    grp = v_loc >> Int32(3)
                    in_grp = v_loc & Int32(7)
                    l = in_grp >> Int32(1)
                    seg = in_grp & Int32(1)
                    ch0 = seg * Int32(4)
                    row_base = q_nope_addr + (grp * Int32(self.hpb) + h_loc) * Int32(128)
                    st_shared_u32(row_base + ((ch0 + Int32(0)) ^ h_xor) * Int32(16) + l * Int32(4), u0)
                    st_shared_u32(row_base + ((ch0 + Int32(1)) ^ h_xor) * Int32(16) + l * Int32(4), u1)
                    st_shared_u32(row_base + ((ch0 + Int32(2)) ^ h_xor) * Int32(16) + l * Int32(4), u2)
                    st_shared_u32(row_base + ((ch0 + Int32(3)) ^ h_xor) * Int32(16) + l * Int32(4), u3)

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

    @cute.jit
    def _run_wg_loop(
        self,
        wg_chunks: Int32,
        kv_base_addr: Int32,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        sm_p_wg_addr: Int32,
        qk_part_wg_addr: Int32,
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
    ):
        gmax0 = Float32(-1.0e30)
        gmax1 = Float32(-1.0e30)
        gsum0 = Float32(0.0)
        gsum1 = Float32(0.0)

        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_half = (lane >> Int32(4)) & Int32(1)
        h_xor = a_row & Int32(7)
        kv_stage_bytes = Int32((self.bi // 2) * _HCA_PAIR_STRIDE)

        slot = Int32(0)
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
            qk_part_off = (qk_sub_warp * Int32(32) + lane) * Int32(8)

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
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                        t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                    ks0 = ue8m0_zext_byte_to_fp32((sc_w0 >> Uint32(grp_i * 8)) & Uint32(0xFF))
                    ks1 = ue8m0_zext_byte_to_fp32((sc_w1 >> Uint32(grp_i * 8)) & Uint32(0xFF))
                    qk0 = qk0 + t0 * ks0
                    qk1 = qk1 + t1 * ks1
                    qk2 = qk2 + t2 * ks0
                    qk3 = qk3 + t3 * ks1
                st_shared_v2_f32(qk_part_wg_addr + qk_part_off, qk2, qk3)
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
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                        t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                    ks0 = ue8m0_zext_byte_to_fp32((sc_w0 >> Uint32(grp_i * 8)) & Uint32(0xFF))
                    ks1 = ue8m0_zext_byte_to_fp32((sc_w1 >> Uint32(grp_i * 8)) & Uint32(0xFF))
                    qk0 = qk0 + t0 * ks0
                    qk1 = qk1 + t1 * ks1
                    qk2 = qk2 + t2 * ks0
                    qk3 = qk3 + t3 * ks1

                rope_row_addr = cand_row_addr + Int32(MAIN_NOPE)
                q_rope_row = q_rope_addr + a_row * Int32(128)
                for ks in cutlass.range_constexpr(4):
                    b0 = ld_shared_u32(rope_row_addr + Int32(ks * 32) + ltid * Int32(4))
                    b1 = ld_shared_u32(rope_row_addr + Int32(ks * 32 + 16) + ltid * Int32(4))
                    swiz_rc = (Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                    qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1)

                st_shared_v2_f32(qk_part_wg_addr + Int32(1024) + qk_part_off, qk0, qk1)
            cute.arch.barrier(barrier_id=3, number_of_threads=256)

            valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
            rd_off = qk_part_off + (Int32(1024) if qk_half == Int32(0) else Int32(0))
            pq0, pq1 = ld_shared_v2_f32(qk_part_wg_addr + rd_off)
            qa = (qk0 + pq0) if qk_half == Int32(0) else (qk2 + pq0)
            qb = (qk1 + pq1) if qk_half == Int32(0) else (qk3 + pq1)
            lmax_r, lsum_r, pa, pb = qk_mask_and_local_softmax_1row(
                qa, qb, valid_mask, c0, c1, sm_scale_log2
            )
            if ltid == Int32(0):
                st_shared_v2_f32(
                    reduce_wg_addr + (qk_sub_warp * Int32(8) + gid) * Int32(16) + qk_half * Int32(8),
                    lmax_r, lsum_r,
                )
            cute.arch.barrier(barrier_id=3, number_of_threads=256)

            p_xor = (gid >> Int32(1)) & Int32(3)
            p_write_off = (gid + qk_half * Int32(8)) * Int32(64) + (qk_sub_warp ^ p_xor) * Int32(16) + ltid * Int32(4)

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

            new_m_r = new_m0 if qk_half == Int32(0) else new_m1
            wr_r = exp2_approx(lmax_r - new_m_r) if lmax_r > Float32(-1.0e29) else Float32(0.0)
            paw, pbw = pa * wr_r, pb * wr_r
            s0_lo, s0_hi, s1_lo, s1_hi = ld_shared_v4_u32(c0_pair_sc_addr)
            for g in cutlass.range_constexpr(4):
                gs0 = ue8m0_zext_byte_to_fp32((s0_lo >> Uint32(g * 8)) & Uint32(0xFF))
                gs1 = ue8m0_zext_byte_to_fp32((s1_lo >> Uint32(g * 8)) & Uint32(0xFF))
                g_off: cutlass.Constexpr = g * self.sm_p_group_bytes
                st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_write_off, pack_f32x2_to_bfloat2(paw * gs0, pbw * gs1))
            for g_i in cutlass.range_constexpr(3):
                g: cutlass.Constexpr = 4 + g_i
                gs0 = ue8m0_zext_byte_to_fp32((s0_hi >> Uint32(g_i * 8)) & Uint32(0xFF))
                gs1 = ue8m0_zext_byte_to_fp32((s1_hi >> Uint32(g_i * 8)) & Uint32(0xFF))
                g_off: cutlass.Constexpr = g * self.sm_p_group_bytes
                st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_write_off, pack_f32x2_to_bfloat2(paw * gs0, pbw * gs1))
            r_off: cutlass.Constexpr = 7 * self.sm_p_group_bytes
            st_shared_u32(sm_p_wg_addr + Int32(r_off) + p_write_off, pack_f32x2_to_bfloat2(paw, pbw))
            cute.arch.barrier(barrier_id=3, number_of_threads=256)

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
                        i0: cutlass.Constexpr = (pair * 2) * 4
                        i1: cutlass.Constexpr = (pair * 2 + 1) * 4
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

            cute.arch.mbarrier_arrive(mbar_base + Int32(self.stages) + slot)
            slot = slot + Int32(1)
            if slot == Int32(self.stages):
                slot = Int32(0)
                phase = phase ^ Int32(1)
        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
        return gmax0, gsum0, gmax1, gsum1

    @cute.jit
    def _write_final_or_partial(
        self,
        out: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        acc_part: cute.Pointer,
        lse_part: cute.Pointer,
        kv_base_addr: Int32,
        row64: Int64,
        head_base: Int32,
        split_idx: Int32,
        row_splits: Int32,
        w_in_wg: Int32,
        lane: Int32,
        gid: Int32,
        ltid: Int32,
        acc_frag,
        gmax0: Float32,
        gsum0: Float32,
        gmax1: Float32,
        gsum1: Float32,
    ):
        """Emit SMEM-coalesced final BF16 output for 1-split rows or split partial into scratch."""
        h_xor0 = gid & Int32(7)
        sm_h0 = kv_base_addr + gid * Int32(1024)
        sm_h1 = kv_base_addr + (gid + Int32(8)) * Int32(1024)
        if cutlass.const_expr(self.max_splits == 1) or row_splits <= Int32(1):
            out_row_base = Int64(out.toint()) + (row64 * Int64(self.heads) + Int64(head_base)) * Int64(MAIN_HEAD * 2)
            alpha_s0, inv0, lse0 = finalize_with_sink_log2(gmax0, gsum0, Float32(sink[head_base + gid]))
            alpha_s1, inv1, lse1 = finalize_with_sink_log2(gmax1, gsum1, Float32(sink[head_base + gid + Int32(8)]))
            scale0 = alpha_s0 * inv0
            scale1 = alpha_s1 * inv1

            for nt in cutlass.range_constexpr(8):
                bi_i: cutlass.Constexpr = nt * 4
                swiz_c = (w_in_wg * Int32(8) + Int32(nt)) ^ h_xor0
                c_off = swiz_c * Int32(16) + ltid * Int32(4)
                st_shared_u32(sm_h0 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 0] * scale0, acc_frag[bi_i + 1] * scale0))
                st_shared_u32(sm_h1 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 2] * scale1, acc_frag[bi_i + 3] * scale1))

            if w_in_wg == Int32(0) and ltid == Int32(0):
                lse_row_base = row64 * Int64(self.heads) + Int64(head_base)
                lse[lse_row_base + Int64(gid)] = lse0
                lse[lse_row_base + Int64(gid + Int32(8))] = lse1

            coalesced_emit_16x512_u16_from_smem(kv_base_addr, out_row_base, Int64(MAIN_HEAD * 2), w_in_wg, lane)
        else:
            elem_bytes: cutlass.Constexpr = 4 if self.partial_fmt == "fp32" else 2
            part_base = Int64(acc_part.toint())
            if cutlass.const_expr(self.partial_fmt == "fp32"):
                part_off0 = ((row64 * Int64(self.heads) + Int64(head_base + gid)) * Int64(self.max_splits) + Int64(split_idx)) * Int64(MAIN_HEAD * 4)
                part_off1 = ((row64 * Int64(self.heads) + Int64(head_base + gid + Int32(8))) * Int64(self.max_splits) + Int64(split_idx)) * Int64(MAIN_HEAD * 4)
                for nt in cutlass.range_constexpr(8):
                    d0 = w_in_wg * Int32(64) + Int32(nt * 8) + ltid * Int32(2)
                    bi_i: cutlass.Constexpr = nt * 4
                    st_global_v2_f32(part_base + part_off0 + Int64(d0 * 4), acc_frag[bi_i + 0], acc_frag[bi_i + 1])
                    st_global_v2_f32(part_base + part_off1 + Int64(d0 * 4), acc_frag[bi_i + 2], acc_frag[bi_i + 3])
            else:
                inv_g0 = div_full_f32(Float32(1.0), gsum0) if gsum0 > Float32(0.0) else Float32(0.0)
                inv_g1 = div_full_f32(Float32(1.0), gsum1) if gsum1 > Float32(0.0) else Float32(0.0)
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = nt * 4
                    swiz_c = (w_in_wg * Int32(8) + Int32(nt)) ^ h_xor0
                    c_off = swiz_c * Int32(16) + ltid * Int32(4)
                    if cutlass.const_expr(self.partial_fmt == "fp16"):
                        st_shared_u32(sm_h0 + c_off, pack_f32x2_to_half2(acc_frag[bi_i + 0] * inv_g0, acc_frag[bi_i + 1] * inv_g0))
                        st_shared_u32(sm_h1 + c_off, pack_f32x2_to_half2(acc_frag[bi_i + 2] * inv_g1, acc_frag[bi_i + 3] * inv_g1))
                    else:
                        st_shared_u32(sm_h0 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 0] * inv_g0, acc_frag[bi_i + 1] * inv_g0))
                        st_shared_u32(sm_h1 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 2] * inv_g1, acc_frag[bi_i + 3] * inv_g1))
                part_head_stride = Int64(self.max_splits * MAIN_HEAD * elem_bytes)
                part_head0 = (
                    part_base
                    + ((row64 * Int64(self.heads) + Int64(head_base)) * Int64(self.max_splits) + Int64(split_idx))
                    * Int64(MAIN_HEAD * elem_bytes)
                )
                coalesced_emit_16x512_u16_from_smem(kv_base_addr, part_head0, part_head_stride, w_in_wg, lane)

            if w_in_wg == Int32(0) and ltid == Int32(0):
                lse_base = Int64(lse_part.toint())
                lse_off0 = ((row64 * Int64(self.heads) + Int64(head_base + gid)) * Int64(self.max_splits) + Int64(split_idx)) * Int64(8)
                lse_off1 = ((row64 * Int64(self.heads) + Int64(head_base + gid + Int32(8))) * Int64(self.max_splits) + Int64(split_idx)) * Int64(8)
                st_global_v2_f32(lse_base + lse_off0, gmax0, gsum0)
                st_global_v2_f32(lse_base + lse_off1, gmax1, gsum1)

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
        acc_part: cute.Pointer,
        lse_part: cute.Pointer,
        table_stride: Int32,
        device_sm_count: Int32,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        cta = Int32(cute.arch.block_idx()[0])
        head_tile = cta % Int32(self.head_tiles)
        query_row = cta // Int32(self.head_tiles)
        if cutlass.const_expr(live_rows_ptr is not None):
            if query_row >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        split_idx = Int32(cute.arch.block_idx()[1])
        row64 = Int64(query_row)
        head_base = head_tile * Int32(self.hpb)

        pos = Int32(positions[row64])
        if pos < Int32(0):
            if split_idx == Int32(0):
                write_empty_row_and_exit(
                    out, lse, sink, query_row, head_base, Int32(self.heads), tid,
                    hpb=self.hpb, dim=MAIN_HEAD, num_threads=self.num_threads,
                )
            _exit_thread()

        length = pos + Int32(1)
        ncomp = length // Int32(_CHUNK)
        nwin = cutlass.min(length, Int32(_WINDOW))
        total = ncomp + nwin
        row_splits = (
            compute_row_splits(
                total,
                device_sm_count,
                max_splits=self.max_splits,
                split_chunk=self.split_chunk,
            )
            if cutlass.const_expr(self.max_splits > 1)
            else Int32(1)
        )
        if split_idx >= row_splits:
            _exit_thread()

        active_chunks = (total + Int32(self.bi - 1)) // Int32(self.bi)
        chunk_begin, chunk_count = split_chunk_range(active_chunks, row_splits, split_idx)
        if chunk_count <= Int32(0):
            _exit_thread()

        page_table_offset = Int64(sequence_ids[row64]) * Int64(table_stride)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        kv_base_addr = shared_ptr_to_u32(st.kv.data_ptr())
        q_nope_addr = shared_ptr_to_u32(st.q_nope.data_ptr())
        q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        qk_part_addr = shared_ptr_to_u32(st.qk_part.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        swa_src_stage_addr = shared_ptr_to_u32(st.swa_src_stage.data_ptr())
        swa_dst_stage_addr = shared_ptr_to_u32(st.swa_dst_stage.data_ptr())
        swa_sc_dst_stage_addr = shared_ptr_to_u32(st.swa_sc_dst_stage.data_ptr())
        tok_mask_base_addr = shared_ptr_to_u32(st.tok_mask.data_ptr())
        mbar_base = st.mbar.data_ptr()

        if tid == Int32(0):
            for mb_i in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_base + Int32(mb_i), Int32(33))
                cute.arch.mbarrier_init(mbar_base + Int32(self.stages + mb_i), Int32(self.math_threads))
            fence_mbarrier_init_release_cluster()
        cute.arch.barrier()

        kv_stage_bytes = Int32((self.bi // 2) * _HCA_PAIR_STRIDE)
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        q_gmem_base = Int64(q.toint()) + (row64 * Int64(self.heads) + Int64(head_base)) * Int64(MAIN_HEAD * 2)

        if warp_id == Int32(self.math_warps):
            comp_base = Int64(compressed_cache.toint())
            swa_base = Int64(swa_cache.toint())
            prod_slot = Int32(0)
            prod_phase = Int32(1)
            for local_chunk in cutlass.range(chunk_count, unroll=1):
                token_begin = (chunk_begin + Int32(local_chunk)) * Int32(self.bi)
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
            self._stage_q_smem(q_gmem_base, q_nope_addr, q_rope_addr, tid)
            cute.arch.barrier(barrier_id=5, number_of_threads=self.math_threads)

            acc_frag = cute.make_rmem_tensor((self.acc_elems,), Float32)
            for i in cutlass.range_constexpr(self.acc_elems):
                acc_frag[i] = Float32(0.0)
            sm_scale_log2 = Float32(float(MAIN_HEAD) ** -0.5 * _LOG2E)
            gmax0, gsum0, gmax1, gsum1 = self._run_wg_loop(
                chunk_count, kv_base_addr, q_nope_addr, q_rope_addr,
                sm_p_addr, qk_part_addr, reduce_addr, tok_mask_base_addr,
                mbar_base, sm_scale_log2, warp_id, tid, lane, gid, ltid, acc_frag,
            )
            self._write_final_or_partial(
                out, lse, sink, acc_part, lse_part,
                kv_base_addr, row64, head_base, split_idx, row_splits,
                warp_id, lane, gid, ltid, acc_frag, gmax0, gsum0, gmax1, gsum1,
            )


class _PrefillHCA:
    """SM120/SM121 8-warp (256-thread) wide-prefill HCA kernel with 2-level FP32 block accumulation.

    Uses ``hpb=32, n_wg=2, bi=32, stages=2, splits=1`` across 8 warps so each SM subpartition holds
    2 warps (unlocking the 255-register ceiling for zero-spill 2-level FP32 accumulation), while
    warp 0 prefetches the next chunk via TMA overlapped with ``_stage_q_smem`` and ``_compute_chunk_mma``.
    """

    def __init__(self, heads: int):
        self.heads = int(heads)
        self.hpb = 32
        self.wg_heads = 16
        self.n_wg = 2
        self.bi = 32
        self.stages = 2
        self.head_tiles = self.heads // self.hpb
        self.math_warps = 8
        self.math_threads = 256
        self.num_threads = 256
        self.sm_p_group_elems = self.wg_heads * self.bi
        self.sm_p_group_bytes = self.sm_p_group_elems * 2
        self.sm_p_wg_bytes = 8 * self.sm_p_group_bytes
        self.reduce_wg_bytes = 4 * 8 * 8
        self.acc_elems = 64

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, (self.stages * self.bi // 2) * _HCA_PAIR_STRIDE], 128],
            "q_nope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * MAIN_NOPE], 128],
            "q_rope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * 64], 128],
            "sm_p": cute.struct.Align[cute.struct.MemRange[BFloat16, (self.n_wg * self.sm_p_wg_bytes) // 2], 128],
            "reduce": cute.struct.Align[cute.struct.MemRange[Float32, (self.n_wg * self.reduce_wg_bytes) // 4], 16],
            "swa_src_stage": cute.struct.Align[cute.struct.MemRange[Int64, 32], 16],
            "swa_dst_stage": cute.struct.Align[cute.struct.MemRange[Uint32, 32], 16],
            "swa_sc_dst_stage": cute.struct.Align[cute.struct.MemRange[Uint32, 32], 16],
            "tok_mask": cute.struct.Align[cute.struct.MemRange[Uint32, 4], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, self.stages], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(
                q, positions, sequence_ids, compressed_pages, compressed_cache,
                swa_slots, swa_cache, sink, out, lse, table_stride,
            ).launch(
                grid=(rows * Int32(self.head_tiles), 1, 1),
                block=(self.num_threads, 1, 1),
                stream=stream,
            )
        else:
            self.kernel(
                q, positions, sequence_ids, compressed_pages, compressed_cache,
                swa_slots, swa_cache, sink, out, lse, table_stride, rows, live_rows_ptr,
            ).launch(
                grid=(rows * Int32(self.head_tiles), 1, 1),
                block=(self.num_threads, 1, 1),
                stream=stream,
            )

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
            grid=(rows * Int32(self.head_tiles), 1, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _stage_q_smem(self, q_gmem_base: Int64, q_nope_addr: Int32, q_rope_addr: Int32, tid: Int32):
        """Cooperative XOR-swizzled Q staging across 32 heads (448 NoPE + 64 RoPE)."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        for h_iter in cutlass.range_constexpr(4):
            h_loc = warp + Int32(h_iter * 8)
            h_xor = h_loc & Int32(7)
            row_q_ptr = q_gmem_base + Int64(h_loc) * Int64(MAIN_HEAD * 2)
            for seg_i in cutlass.range_constexpr(2):
                v_loc = lane + Int32(seg_i * 32)
                if cutlass.const_expr(seg_i == 0) or (lane < Int32(24)):
                    u0, u1, u2, u3 = ld_global_nc_v4_u32(row_q_ptr + Int64(v_loc * 16))
                    grp = v_loc >> Int32(3)
                    in_grp = v_loc & Int32(7)
                    l = in_grp >> Int32(1)
                    seg = in_grp & Int32(1)
                    ch0 = seg * Int32(4)
                    row_base = q_nope_addr + (grp * Int32(self.hpb) + h_loc) * Int32(128)
                    st_shared_u32(row_base + ((ch0 + Int32(0)) ^ h_xor) * Int32(16) + l * Int32(4), u0)
                    st_shared_u32(row_base + ((ch0 + Int32(1)) ^ h_xor) * Int32(16) + l * Int32(4), u1)
                    st_shared_u32(row_base + ((ch0 + Int32(2)) ^ h_xor) * Int32(16) + l * Int32(4), u2)
                    st_shared_u32(row_base + ((ch0 + Int32(3)) ^ h_xor) * Int32(16) + l * Int32(4), u3)

        # 32 heads * 8 vectors = 256 vectors -> 1 vector per math thread!
        rh = tid >> Int32(3)
        rc = tid & Int32(7)
        r0, r1, r2, r3 = ld_global_nc_v4_u32(
            q_gmem_base + Int64(rh) * Int64(MAIN_HEAD * 2) + Int64(MAIN_NOPE * 2 + rc * 16)
        )
        st_shared_v4_u32(q_rope_addr + rh * Int32(128) + (rc ^ (rh & Int32(7))) * Int32(16), r0, r1, r2, r3)

    @cute.jit
    def _compute_chunk_mma(
        self,
        kv_buf: Int32,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        sm_p_wg_addr: Int32,
        reduce_wg_addr: Int32,
        tok_mask_base_addr: Int32,
        sm_scale_log2: Float32,
        wg: Int32,
        w_in_wg: Int32,
        lane: Int32,
        gid: Int32,
        ltid: Int32,
        slot: Int32,
        h_abs_in_wg: Int32,
        a_half: Int32,
        h_xor: Int32,
        acc_frag,
        gmax0: Float32,
        gsum0: Float32,
        gmax1: Float32,
        gsum1: Float32,
    ):
        warp_first_cand = w_in_wg * Int32(8)
        cand_row_addr = (
            kv_buf
            + ((warp_first_cand + gid) >> Int32(1)) * Int32(_HCA_PAIR_STRIDE)
            + (gid & Int32(1)) * Int32(PAYLOAD_BYTES)
        )
        c0 = warp_first_cand + ltid * Int32(2)
        c1 = c0 + Int32(1)
        c0_pair_sc_addr = kv_buf + (c0 >> Int32(1)) * Int32(_HCA_PAIR_STRIDE) + Int32(2 * PAYLOAD_BYTES)

        qk0 = Float32(0.0)
        qk1 = Float32(0.0)
        qk2 = Float32(0.0)
        qk3 = Float32(0.0)

        s0_lo, s0_hi, s1_lo, s1_hi = ld_shared_v4_u32(c0_pair_sc_addr)
        for grp in cutlass.range_constexpr(7):
            kb = cand_row_addr + Int32(grp * 64) + ltid * Int32(16)
            u0, u1, u2, u3 = ld_shared_v4_u32(kb)
            ks_words = (u0, u1, u2, u3)
            t0 = Float32(0.0)
            t1 = Float32(0.0)
            t2 = Float32(0.0)
            t3 = Float32(0.0)
            q_row_base = q_nope_addr + (Int32(grp * self.hpb) + h_abs_in_wg) * Int32(128)
            for ks in cutlass.range_constexpr(4):
                b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(ks_words[ks])
                swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
            sc0_word = s0_lo if cutlass.const_expr(grp < 4) else s0_hi
            sc1_word = s1_lo if cutlass.const_expr(grp < 4) else s1_hi
            sc_sh: cutlass.Constexpr = (grp % 4) * 8
            ks0 = ue8m0_zext_byte_to_fp32((sc0_word >> Uint32(sc_sh)) & Uint32(0xFF))
            ks1 = ue8m0_zext_byte_to_fp32((sc1_word >> Uint32(sc_sh)) & Uint32(0xFF))
            qk0 = qk0 + t0 * ks0
            qk1 = qk1 + t1 * ks1
            qk2 = qk2 + t2 * ks0
            qk3 = qk3 + t3 * ks1

        rope_row_addr = cand_row_addr + Int32(MAIN_NOPE)
        q_rope_row = q_rope_addr + h_abs_in_wg * Int32(128)
        for ks in cutlass.range_constexpr(4):
            b0 = ld_shared_u32(rope_row_addr + Int32(ks * 32) + ltid * Int32(4))
            b1 = ld_shared_u32(rope_row_addr + Int32(ks * 32 + 16) + ltid * Int32(4))
            swiz_rc = (Int32(ks * 2) + a_half) ^ h_xor
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
            qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1)

        valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
        v0 = (valid_mask >> Uint32(c0)) & Uint32(1)
        v1 = (valid_mask >> Uint32(c1)) & Uint32(1)
        s0_0 = (qk0 * sm_scale_log2) if v0 != Uint32(0) else Float32(-1.0e30)
        s0_1 = (qk1 * sm_scale_log2) if v1 != Uint32(0) else Float32(-1.0e30)
        s1_0 = (qk2 * sm_scale_log2) if v0 != Uint32(0) else Float32(-1.0e30)
        s1_1 = (qk3 * sm_scale_log2) if v1 != Uint32(0) else Float32(-1.0e30)

        mx0 = fmax_f32(s0_0, s0_1)
        mx0 = fmax_f32(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=2))
        mx0 = fmax_f32(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=1))
        mx1 = fmax_f32(s1_0, s1_1)
        mx1 = fmax_f32(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=2))
        mx1 = fmax_f32(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=1))

        if ltid == Int32(0):
            st_shared_v2_f32(reduce_wg_addr + (w_in_wg * Int32(8) + gid) * Int32(8), mx0, mx1)
        wg_barrier_128(wg)

        bm0 = gmax0
        bm1 = gmax1
        for w_i in cutlass.range_constexpr(4):
            rm0, rm1 = ld_shared_v2_f32(reduce_wg_addr + (Int32(w_i * 8) + gid) * Int32(8))
            bm0 = fmax_f32(bm0, rm0)
            bm1 = fmax_f32(bm1, rm1)

        alpha0 = exp2_approx(gmax0 - bm0) if (gmax0 > Float32(-1.0e29) and bm0 > Float32(-1.0e29)) else Float32(0.0)
        alpha1 = exp2_approx(gmax1 - bm1) if (gmax1 > Float32(-1.0e29) and bm1 > Float32(-1.0e29)) else Float32(0.0)
        gmax0 = bm0
        gmax1 = bm1

        p0_lo = exp2_approx(s0_0 - bm0) if (v0 != Uint32(0) and bm0 > Float32(-1.0e29)) else Float32(0.0)
        p1_lo = exp2_approx(s0_1 - bm0) if (v1 != Uint32(0) and bm0 > Float32(-1.0e29)) else Float32(0.0)
        p0_hi = exp2_approx(s1_0 - bm1) if (v0 != Uint32(0) and bm1 > Float32(-1.0e29)) else Float32(0.0)
        p1_hi = exp2_approx(s1_1 - bm1) if (v1 != Uint32(0) and bm1 > Float32(-1.0e29)) else Float32(0.0)

        lsum0 = p0_lo + p1_lo
        lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=2)
        lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=1)
        lsum1 = p0_hi + p1_hi
        lsum1 = lsum1 + cute.arch.shuffle_sync_bfly(lsum1, offset=2)
        lsum1 = lsum1 + cute.arch.shuffle_sync_bfly(lsum1, offset=1)
        gsum0 = gsum0 * alpha0 + lsum0
        gsum1 = gsum1 * alpha1 + lsum1

        for nt in cutlass.range_constexpr(16):
            bi_i: cutlass.Constexpr = nt * 4
            acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
            acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
            acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
            acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1

        p_xor = (gid >> Int32(1)) & Int32(3)
        p_col = (w_in_wg ^ p_xor) * Int32(16) + ltid * Int32(4)
        p_off_lo = gid * Int32(64) + p_col
        p_off_hi = (gid + Int32(8)) * Int32(64) + p_col
        for g in cutlass.range_constexpr(4):
            gs0 = ue8m0_zext_byte_to_fp32((s0_lo >> Uint32(g * 8)) & Uint32(0xFF))
            gs1 = ue8m0_zext_byte_to_fp32((s1_lo >> Uint32(g * 8)) & Uint32(0xFF))
            g_off: cutlass.Constexpr = g * self.sm_p_group_bytes
            st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_off_lo, pack_f32x2_to_bfloat2(p0_lo * gs0, p1_lo * gs1))
            st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_off_hi, pack_f32x2_to_bfloat2(p0_hi * gs0, p1_hi * gs1))
        for g_i in cutlass.range_constexpr(3):
            g: cutlass.Constexpr = 4 + g_i
            gs0 = ue8m0_zext_byte_to_fp32((s0_hi >> Uint32(g_i * 8)) & Uint32(0xFF))
            gs1 = ue8m0_zext_byte_to_fp32((s1_hi >> Uint32(g_i * 8)) & Uint32(0xFF))
            g_off: cutlass.Constexpr = g * self.sm_p_group_bytes
            st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_off_lo, pack_f32x2_to_bfloat2(p0_lo * gs0, p1_lo * gs1))
            st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_off_hi, pack_f32x2_to_bfloat2(p0_hi * gs0, p1_hi * gs1))
        r_off: cutlass.Constexpr = 7 * self.sm_p_group_bytes
        st_shared_u32(sm_p_wg_addr + Int32(r_off) + p_off_lo, pack_f32x2_to_bfloat2(p0_lo, p1_lo))
        st_shared_u32(sm_p_wg_addr + Int32(r_off) + p_off_hi, pack_f32x2_to_bfloat2(p0_hi, p1_hi))
        wg_barrier_128(wg)

        a_row = h_abs_in_wg - wg * Int32(16)
        l16 = lane & Int32(15)
        v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
        vbase0 = (
            kv_buf
            + (v_perm_row >> Int32(1)) * Int32(_HCA_PAIR_STRIDE)
            + (v_perm_row & Int32(1)) * Int32(PAYLOAD_BYTES)
            + w_in_wg * Int32(128)
        )
        p_rd_xor = (a_row >> Int32(1)) & Int32(3)
        matrix = lane >> Int32(3)
        matrix_row = lane & Int32(7)

        for ks in cutlass.range(2, unroll=1):
            swiz_c = (ks * Int32(2) + a_half) ^ p_rd_xor
            for g_step in cutlass.range_constexpr(2):
                grp = w_in_wg * Int32(2) + Int32(g_step)
                acc_off: cutlass.Constexpr = g_step * 32
                sm_p_warp_addr = sm_p_wg_addr + grp * Int32(self.sm_p_group_bytes)
                pa0, pa1, pa2, pa3 = ldmatrix_m8n8x4_b16(sm_p_warp_addr + a_row * Int32(64) + swiz_c * Int32(16))
                if cutlass.const_expr(g_step == 0) or w_in_wg < Int32(3):
                    next_code = Uint32(0)
                    v_ks_base = vbase0 + Int32(g_step * 64) + ks * Int32(8 * _HCA_PAIR_STRIDE)
                    for nt in cutlass.range_constexpr(8):
                        code = Uint32(0)
                        if cutlass.const_expr(nt % 2 == 0):
                            code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((nt // 2) * 16))
                        else:
                            code = next_code
                        vb0, vb1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(code)
                        bi_i: cutlass.Constexpr = acc_off + nt * 4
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
                        i0: cutlass.Constexpr = acc_off + (pair * 2) * 4
                        i1: cutlass.Constexpr = acc_off + (pair * 2 + 1) * 4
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
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        cta = Int32(cute.arch.block_idx()[0])
        head_tile = cta % Int32(self.head_tiles) if cutlass.const_expr(self.head_tiles > 1) else Int32(0)
        query_row = cta // Int32(self.head_tiles) if cutlass.const_expr(self.head_tiles > 1) else cta
        if cutlass.const_expr(live_rows_ptr is not None):
            if query_row >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        row64 = Int64(query_row)
        head_base = head_tile * Int32(self.hpb)

        pos = Int32(positions[row64])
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

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        kv_base_addr = shared_ptr_to_u32(st.kv.data_ptr())
        tok_mask_base_addr = shared_ptr_to_u32(st.tok_mask.data_ptr())
        mbar_base = st.mbar.data_ptr()

        if tid == Int32(0):
            for mb_i in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_base + Int32(mb_i), Int32(33))
            fence_mbarrier_init_release_cluster()
        cute.arch.barrier()

        kv_stage_bytes = Int32((self.bi // 2) * _HCA_PAIR_STRIDE)
        swa_src_stage_addr = shared_ptr_to_u32(st.swa_src_stage.data_ptr())
        swa_dst_stage_addr = shared_ptr_to_u32(st.swa_dst_stage.data_ptr())
        swa_sc_dst_stage_addr = shared_ptr_to_u32(st.swa_sc_dst_stage.data_ptr())
        comp_base = Int64(compressed_cache.toint())
        swa_base = Int64(swa_cache.toint())
        page_table_offset = Int64(sequence_ids[row64]) * Int64(table_stride)

        if warp_id == Int32(0) and active_chunks > Int32(0):
            _io_gather_hca_chunk(
                comp_base, swa_base, compressed_pages, swa_slots,
                page_table_offset, query_row,
                kv_base_addr, tok_mask_base_addr,
                swa_src_stage_addr, swa_dst_stage_addr, swa_sc_dst_stage_addr,
                mbar_base,
                Int32(0), ncomp, total, lane,
            )

        q_nope_addr = shared_ptr_to_u32(st.q_nope.data_ptr())
        q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        q_gmem_base = Int64(q.toint()) + (row64 * Int64(self.heads) + Int64(head_base)) * Int64(MAIN_HEAD * 2)
        self._stage_q_smem(q_gmem_base, q_nope_addr, q_rope_addr, tid)
        cute.arch.barrier()

        wg = warp_id >> Int32(2)
        w_in_wg = warp_id & Int32(3)
        sm_p_wg_addr = sm_p_addr + wg * Int32(self.sm_p_wg_bytes)
        reduce_wg_addr = reduce_addr + wg * Int32(self.reduce_wg_bytes)

        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        h_abs_in_wg = wg * Int32(16) + a_row
        a_half = (lane >> Int32(4)) & Int32(1)
        h_xor = h_abs_in_wg & Int32(7)

        acc_frag = cute.make_rmem_tensor((self.acc_elems,), Float32)
        acc_out = cute.make_rmem_tensor((self.acc_elems,), Float32)
        for i in cutlass.range_constexpr(self.acc_elems):
            acc_frag[i] = Float32(0.0)
            acc_out[i] = Float32(0.0)
        sm_scale_log2 = Float32(float(MAIN_HEAD) ** -0.5 * _LOG2E)
        gmax0 = Float32(-1.0e30)
        gmax1 = Float32(-1.0e30)
        gsum0 = Float32(0.0)
        gsum1 = Float32(0.0)
        gmax_out0 = Float32(-1.0e30)
        gmax_out1 = Float32(-1.0e30)
        gsum_out0 = Float32(0.0)
        gsum_out1 = Float32(0.0)

        slot = Int32(0)
        phase = Int32(0)
        for _it in cutlass.range(active_chunks, unroll=1):
            next_it = Int32(_it) + Int32(1)
            next_slot = slot ^ Int32(1)
            if warp_id == Int32(0) and next_it < active_chunks:
                _io_gather_hca_chunk(
                    comp_base, swa_base, compressed_pages, swa_slots,
                    page_table_offset, query_row,
                    kv_base_addr + next_slot * kv_stage_bytes,
                    tok_mask_base_addr + next_slot * Int32(4),
                    swa_src_stage_addr, swa_dst_stage_addr, swa_sc_dst_stage_addr,
                    mbar_base + next_slot,
                    next_it * Int32(self.bi), ncomp, total, lane,
                )
            cute.arch.mbarrier_wait(mbar_base + slot, phase=phase)
            kv_buf = kv_base_addr + slot * kv_stage_bytes
            gmax0, gsum0, gmax1, gsum1 = self._compute_chunk_mma(
                kv_buf, q_nope_addr, q_rope_addr,
                sm_p_wg_addr, reduce_wg_addr, tok_mask_base_addr,
                sm_scale_log2, wg, w_in_wg, lane, gid, ltid, slot,
                h_abs_in_wg, a_half, h_xor, acc_frag, gmax0, gsum0, gmax1, gsum1,
            )
            cute.arch.barrier()
            slot = next_slot
            if slot == Int32(0):
                phase = phase ^ Int32(1)

            # 2-level FP32 block fold every 4 chunks keeps Tensor Core MMA drift bounded.
            if ((Int32(_it) & Int32(3)) == Int32(3)) or (next_it == active_chunks):
                nm0 = fmax_f32(gmax_out0, gmax0)
                nm1 = fmax_f32(gmax_out1, gmax1)
                a_o0 = exp2_approx(gmax_out0 - nm0) if (gmax_out0 > Float32(-1.0e29) and nm0 > Float32(-1.0e29)) else Float32(0.0)
                a_o1 = exp2_approx(gmax_out1 - nm1) if (gmax_out1 > Float32(-1.0e29) and nm1 > Float32(-1.0e29)) else Float32(0.0)
                a_b0 = exp2_approx(gmax0 - nm0) if (gmax0 > Float32(-1.0e29) and nm0 > Float32(-1.0e29)) else Float32(0.0)
                a_b1 = exp2_approx(gmax1 - nm1) if (gmax1 > Float32(-1.0e29) and nm1 > Float32(-1.0e29)) else Float32(0.0)
                for nt in cutlass.range_constexpr(16):
                    bi_i: cutlass.Constexpr = nt * 4
                    acc_out[bi_i + 0] = acc_out[bi_i + 0] * a_o0 + acc_frag[bi_i + 0] * a_b0
                    acc_out[bi_i + 1] = acc_out[bi_i + 1] * a_o0 + acc_frag[bi_i + 1] * a_b0
                    acc_out[bi_i + 2] = acc_out[bi_i + 2] * a_o1 + acc_frag[bi_i + 2] * a_b1
                    acc_out[bi_i + 3] = acc_out[bi_i + 3] * a_o1 + acc_frag[bi_i + 3] * a_b1
                    acc_frag[bi_i + 0] = Float32(0.0)
                    acc_frag[bi_i + 1] = Float32(0.0)
                    acc_frag[bi_i + 2] = Float32(0.0)
                    acc_frag[bi_i + 3] = Float32(0.0)
                gsum_out0 = gsum_out0 * a_o0 + gsum0 * a_b0
                gsum_out1 = gsum_out1 * a_o1 + gsum1 * a_b1
                gmax_out0 = nm0
                gmax_out1 = nm1
                gmax0 = Float32(-1.0e30)
                gmax1 = Float32(-1.0e30)
                gsum0 = Float32(0.0)
                gsum1 = Float32(0.0)

        if ltid == Int32(0):
            st_shared_v2_f32(reduce_wg_addr + (w_in_wg * Int32(8) + gid) * Int32(8), gsum_out0, gsum_out1)
        wg_barrier_128(wg)

        tot_gsum0 = Float32(0.0)
        tot_gsum1 = Float32(0.0)
        for w_i in cutlass.range_constexpr(4):
            s0v, s1v = ld_shared_v2_f32(reduce_wg_addr + (Int32(w_i * 8) + gid) * Int32(8))
            tot_gsum0 = tot_gsum0 + s0v
            tot_gsum1 = tot_gsum1 + s1v

        cute.arch.barrier()

        wg_head_base = head_base + wg * Int32(16)
        out_smem_wg = kv_base_addr + wg * Int32(16 * 1024)
        out_row_base = Int64(out.toint()) + (row64 * Int64(self.heads) + Int64(wg_head_base)) * Int64(MAIN_HEAD * 2)
        alpha_s0, inv0, lse0 = finalize_with_sink_log2(gmax_out0, tot_gsum0, Float32(sink[wg_head_base + gid]))
        alpha_s1, inv1, lse1 = finalize_with_sink_log2(gmax_out1, tot_gsum1, Float32(sink[wg_head_base + gid + Int32(8)]))
        scale0 = alpha_s0 * inv0
        scale1 = alpha_s1 * inv1

        h_xor0 = gid & Int32(7)
        sm_h0 = out_smem_wg + gid * Int32(1024)
        sm_h1 = out_smem_wg + (gid + Int32(8)) * Int32(1024)
        for g_step in cutlass.range_constexpr(2):
            acc_off: cutlass.Constexpr = g_step * 32
            c_chunk = w_in_wg * Int32(2) + Int32(g_step)
            for nt in cutlass.range_constexpr(8):
                bi_i: cutlass.Constexpr = acc_off + nt * 4
                swiz_c = (c_chunk * Int32(8) + Int32(nt)) ^ h_xor0
                c_off = swiz_c * Int32(16) + ltid * Int32(4)
                st_shared_u32(sm_h0 + c_off, pack_f32x2_to_bfloat2(acc_out[bi_i + 0] * scale0, acc_out[bi_i + 1] * scale0))
                st_shared_u32(sm_h1 + c_off, pack_f32x2_to_bfloat2(acc_out[bi_i + 2] * scale1, acc_out[bi_i + 3] * scale1))

        if w_in_wg == Int32(0) and ltid == Int32(0):
            lse_row_base = row64 * Int64(self.heads) + Int64(wg_head_base)
            lse[lse_row_base + Int64(gid)] = lse0
            lse[lse_row_base + Int64(gid + Int32(8))] = lse1

        coalesced_emit_16x512_u16_from_smem_4warp(
            out_smem_wg, out_row_base, Int64(MAIN_HEAD * 2), wg, w_in_wg, lane,
        )


class _HCALaunch:
    """Split-K decode (``rows <= 64``) + single-split wide-prefill (``rows > 64``) HCA launcher."""

    def __init__(
        self,
        heads: int,
        *,
        max_splits: int = DEFAULT_HCA_MAX_SPLITS,
        split_chunk: int = DEFAULT_HCA_SPLIT_CHUNK,
        partial_fmt: str = DEFAULT_HCA_PARTIAL_FMT,
    ):
        self.heads = int(heads)
        self.max_splits = int(max_splits)
        self.split_chunk = int(split_chunk)
        self.partial_fmt = str(partial_fmt)
        self.hca = _DenseHCA(
            self.heads,
            max_splits=self.max_splits,
            split_chunk=self.split_chunk,
            partial_fmt=self.partial_fmt,
        )
        self.prefill = _PrefillHCA(self.heads)
        _, self.acc_bytes_per_row, _ = scratch_per_row_bytes(
            self.heads, MAIN_HEAD, self.max_splits, self.partial_fmt,
        )
        self.merge = (
            Ernie55SplitMerge(
                heads=self.heads,
                max_splits=self.max_splits,
                split_chunk=self.split_chunk,
                is_hca=True,
                partial_fmt=self.partial_fmt,
                dim=MAIN_HEAD,
                chunk_tokens=_CHUNK,
                window_tokens=_WINDOW,
            )
            if self.max_splits > 1
            else None
        )

    @cute.jit
    def _launch(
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
        scratch: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Dispatch ``rows <= 64`` (decode/verify) to ``_DenseHCA`` and ``rows > 64`` (prefill) to ``_PrefillHCA``."""
        if rows <= Int32(64):
            scratch_base = Int64(scratch.toint())
            acc_part = cute.make_ptr(Float32, scratch_base, cute.AddressSpace.gmem, assumed_align=16)
            lse_part = cute.make_ptr(
                Float32,
                scratch_base + Int64(rows) * Int64(self.acc_bytes_per_row),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.hca._launch(
                q, positions, sequence_ids, compressed_pages, compressed_cache,
                swa_slots, swa_cache, sink, out, lse, acc_part, lse_part,
                rows, table_stride, device_sm_count, stream,
                live_rows_ptr=live_rows_ptr,
            )
            if cutlass.const_expr(self.merge is not None):
                self.merge._launch(
                    acc_part, lse_part, positions, sink, out, lse, rows, device_sm_count, stream,
                    live_rows_ptr=live_rows_ptr,
                )
        else:
            self.prefill._launch(
                q, positions, sequence_ids, compressed_pages, compressed_cache,
                swa_slots, swa_cache, sink, out, lse,
                rows, table_stride, stream,
                live_rows_ptr=live_rows_ptr,
            )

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
        scratch: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
    ):
        """Dispatch ``rows <= 64`` (decode/verify) to ``_DenseHCA`` and ``rows > 64`` (prefill) to ``_PrefillHCA``."""
        if rows <= Int32(64):
            scratch_base = Int64(scratch.toint())
            acc_part = cute.make_ptr(Float32, scratch_base, cute.AddressSpace.gmem, assumed_align=16)
            lse_part = cute.make_ptr(
                Float32,
                scratch_base + Int64(rows) * Int64(self.acc_bytes_per_row),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.hca(
                q, positions, sequence_ids, compressed_pages, compressed_cache,
                swa_slots, swa_cache, sink, out, lse, acc_part, lse_part,
                rows, table_stride, device_sm_count, stream,
            )
            if cutlass.const_expr(self.merge is not None):
                self.merge(acc_part, lse_part, positions, sink, out, lse, rows, device_sm_count, stream)
        else:
            self.prefill(
                q, positions, sequence_ids, compressed_pages, compressed_cache,
                swa_slots, swa_cache, sink, out, lse,
                rows, table_stride, stream,
            )


class _HCALaunchLive:
    def __init__(self, inner: _HCALaunch):
        self.inner = inner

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
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q, positions, sequence_ids, compressed_pages, compressed_cache,
            swa_slots, swa_cache, sink, out, lse, scratch,
            rows, table_stride, device_sm_count, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _HCADirectLaunch:
    """Single-split zero-scratch HCA launcher (``max_splits == 1``)."""

    def __init__(self, heads: int):
        self.hca = _DenseHCA(heads, max_splits=1, split_chunk=_CHUNK + _WINDOW, partial_fmt="fp32")

    @cute.jit
    def _launch(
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        self.hca._launch(
            q, positions, sequence_ids, compressed_pages, compressed_cache,
            swa_slots, swa_cache, sink, out, lse, lse, lse,
            rows, table_stride, Int32(0), stream,
            live_rows_ptr=live_rows_ptr,
        )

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
        self.hca(
            q, positions, sequence_ids, compressed_pages, compressed_cache,
            swa_slots, swa_cache, sink, out, lse, lse, lse,
            rows, table_stride, Int32(0), stream,
        )


class _HCADirectLaunchLive:
    def __init__(self, inner: _HCADirectLaunch):
        self.inner = inner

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
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q, positions, sequence_ids, compressed_pages, compressed_cache,
            swa_slots, swa_cache, sink, out, lse,
            rows, table_stride, stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_ernie55_hca_aot(
    *,
    heads: int = 64,
    _max_splits: int | None = None,
    _split_chunk: int | None = None,
    _partial_fmt: str | None = None,
    live_rows: bool = False,
):
    """Compile target HCA for TP1 (64 local heads) or TP2 (32 local heads)."""
    _validate_live_rows(live_rows)
    if heads not in (32, 64):
        raise ValueError("ERNIE target HCA requires 32 or 64 local heads")
    max_splits = DEFAULT_HCA_MAX_SPLITS if _max_splits is None else int(_max_splits)
    split_chunk = DEFAULT_HCA_SPLIT_CHUNK if _split_chunk is None else int(_split_chunk)
    partial_fmt = DEFAULT_HCA_PARTIAL_FMT if _partial_fmt is None else str(_partial_fmt)

    base_operands = (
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
    )
    geometry = {
        "heads": heads,
        "compress_ratio": _CHUNK,
        "window": _WINDOW,
        "max_splits": max_splits,
        "split_chunk": split_chunk,
        **({"live_rows": True} if live_rows else {}),
    }
    if max_splits > 1:
        per_row, _, _ = scratch_per_row_bytes(heads, MAIN_HEAD, max_splits, partial_fmt)
        inner = _HCALaunch(
            heads,
            max_splits=max_splits,
            split_chunk=split_chunk,
            partial_fmt=partial_fmt,
        )
        launcher = _HCALaunchLive(inner) if live_rows else inner
        operands = with_live_rows(
            base_operands + (Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch"),),
            live_rows,
        )
        scalars = (Scalar("rows"), Scalar("table_stride"), Scalar("device_sm_count"))
        geometry["partial_fmt"] = partial_fmt
        geometry["runtime_sm_count"] = True
        scratch = {"scratch": lambda rows, pr=per_row: int(rows) * pr}
    else:
        inner = _HCADirectLaunch(heads)
        launcher = _HCADirectLaunchLive(inner) if live_rows else inner
        operands = with_live_rows(base_operands, live_rows)
        scalars = (Scalar("rows"), Scalar("table_stride"))
        geometry["runtime_sm_count"] = False
        scratch = None

    return compile_program(
        launcher,
        name=f"ernie55_hca_h{heads}",
        operands=operands,
        scalars=scalars,
        geometry=geometry,
        key=(heads, max_splits, split_chunk, partial_fmt) + (("live_rows",) if live_rows else ()),
        scratch=scratch,
        doc=__doc__,
    )
