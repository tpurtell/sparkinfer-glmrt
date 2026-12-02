"""ERNIE target MLA-DSA standalone pointer ABI.

Physical pages contain 256 contiguous token records in both banks. Index
records are [128 E4M3 bytes, one F32 scale]; MLA records are the existing
shared 512-latent + 64-RoPE layouts. All metadata is device-resident.
Projection inputs are logical BF16 outputs, not widened checkpoint weights.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64, Uint8, Uint32, Uint64

from b12x._lib.intrinsics import (
    cp_async_bulk_g2s_mbar,
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m16n16x1_trans_b8,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_shared_u32,
    st_shared_v4_f32,
    st_shared_v4_u32,
    store_bf16x2,
)
from b12x.attention._shared.kv_int_quant import (
    canonical_mla_kv_cache,
    cvt_f16_bits_to_f32,
    finish_mla_int_i4_zps,
    ld_shared_u8_zext,
    ld_shared_u16_zext,
    ld_shared_v2_f32,
    mla_kv_cache_tag,
    parse_mla_kv_cache,
    store_mla_int_latent_group64,
    store_mla_rope_and_pad,
    u4x8_asym_sub_zp_to_bf16x2x4,
    u8x2_rope_to_bf16x2,
    u8x4_asym_sub_zp_fmz_to_bf16x2x2,
    zp_to_magic_f32,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from ._common import Operand, Scalar, compile_program
from ._ernie55_attn_common import (
    _LOG2E,
    ballot_sync,
    ctz_u32,
    exp2_approx,
    fence_mbarrier_init_release_cluster,
    finalize_with_sink_log2,
    ld_shared_v2_f32 as common_ld_shared_v2_f32,
    mbarrier_step_2wg_3stage,
    qk_mask_and_local_softmax_hpb8,
    qk_mask_and_local_softmax_hpb16,
    st_shared_v2_f32,
    u8x4_per_elem_asym_fmz_to_bf16x2x2,
    u8x4_per_elem_sub_fmz_to_bf16x2x2,
    warp_sum_i32,
    write_empty_row_and_exit,
    zero_smem_bytes,
)
from ._glm_kernels import (BatchedBf16Gemm, _bf16, _fp8_scale,
                          _reduction_storage, _rsqrt, _warp_max, _warp_sum)

BF = torch.bfloat16
FP = torch.float32
I = torch.int32
U = torch.uint8
HEADS = 64
PAGE = 256
TOPK = 2048
WINDOW = 128
UNION = TOPK + WINDOW
SELECT_CHUNK = 2048
EPS = 1e-6
MLA_KV_CACHES = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")


@cute.jit
def _phase(phase: cute.Pointer, positions: cute.Pointer, row: Int64, pair: Int32):
    at = Int64(positions[row]) * 64 + Int64(pair)
    return Float32(phase[at]), Float32(phase[at + 32])


@cute.jit
def _physical(pages: cute.Pointer, seq: Int32, stride: Int32, token: Int32):
    page = pages[Int64(seq) * Int64(stride) + Int64(token // PAGE)]
    return Int64(page) * PAGE + Int64(token % PAGE)


class _RankPack:
    def __init__(self, layout, kv_a_stride):
        self.layout = layout
        self.kv_a_stride = kv_a_stride

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_weight: cute.Pointer,
                 kv_weight: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
                 phase: cute.Pointer, q_c: cute.Pointer, cache: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.kernel(q_a, kv_a, q_weight, kv_weight, positions, slots, phase,
                    q_c, cache).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_weight: cute.Pointer,
               kv_weight: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
               phase: cute.Pointer, q_c: cute.Pointer, cache: cute.Pointer):
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        storage = utils.SmemAllocator().allocate(_reduction_storage(3, 8))
        sums = storage.sums.get_tensor(cute.make_layout((3, 8), stride=(8, 1)))

        q_base = Int64(q_a.toint()) + row * Int64(1024 * 2)
        qw_base = Int64(q_weight.toint())
        qa0, qa1 = ld_global_nc_v2_u32(q_base + Int64(tid) * Int64(8))
        qw0, qw1 = ld_global_nc_v2_u32(qw_base + Int64(tid) * Int64(8))
        q0, q1 = _bf16_lo(qa0), _bf16_hi(qa0)
        q2, q3 = _bf16_lo(qa1), _bf16_hi(qa1)
        qs = (q0 * q0 + q1 * q1) + (q2 * q2 + q3 * q3)

        kv_base = Int64(kv_a.toint()) + row * Int64(self.kv_a_stride * 2)
        kvw_base = Int64(kv_weight.toint())
        kv_u = ld_global_nc_u32(kv_base + Int64(tid) * Int64(4))
        kvw_u = ld_global_nc_u32(kvw_base + Int64(tid) * Int64(4))
        k0, k1 = _bf16_lo(kv_u), _bf16_hi(kv_u)
        ks = k0 * k0 + k1 * k1

        qs_w = _warp_sum(qs)
        ks_w = _warp_sum(ks)
        if lane == Int32(0):
            sums[0, warp] = qs_w
            sums[1, warp] = ks_w
        cute.arch.sync_threads()

        q_total = Float32(0.0)
        k_total = Float32(0.0)
        for sw in cutlass.range_constexpr(8):
            q_total = q_total + sums[0, sw]
            k_total = k_total + sums[1, sw]
        qi = _rsqrt(q_total / Float32(1024.0) + Float32(EPS))
        ki = _rsqrt(k_total / Float32(512.0) + Float32(EPS))

        qc_base = Int64(q_c.toint()) + row * Int64(1024 * 2)
        st_global_v2_u32(
            qc_base + Int64(tid) * Int64(8),
            pack_f32x2_to_bfloat2(q0 * qi * _bf16_lo(qw0), q1 * qi * _bf16_hi(qw0)),
            pack_f32x2_to_bfloat2(q2 * qi * _bf16_lo(qw1), q3 * qi * _bf16_hi(qw1)),
        )

        slot = Int64(slots[row])
        if slot >= Int64(0):
            v0 = _bf16(k0 * ki * _bf16_lo(kvw_u))
            v1 = _bf16(k1 * ki * _bf16_hi(kvw_u))
            record = Int64(cache.toint()) + slot * Int64(self.layout.record_bytes)

            if cutlass.const_expr(self.layout.content_fmt in ("i4", "i8")):
                zps = shared_ptr_to_u32(storage.sums.data_ptr()) + Int32(16 * 4)
                store_mla_int_latent_group64(record, v0, v1, warp, lane, zps, layout=self.layout)
                if cutlass.const_expr(self.layout.content_fmt == "i4"):
                    cute.arch.barrier()
                    finish_mla_int_i4_zps(record, tid, zps, layout=self.layout)
                if tid < Int32(32):
                    rk_u = ld_global_nc_u32(kv_base + Int64(512 * 2) + Int64(tid) * Int64(4))
                    a, b = _bf16_lo(rk_u), _bf16_hi(rk_u)
                    c, s = _phase(phase, positions, row, tid)
                    r0 = _bf16(a * c - b * s)
                    r1 = _bf16(b * c + a * s)
                    store_mla_rope_and_pad(record, r0, r1, tid, layout=self.layout)
            elif cutlass.const_expr(self.layout.content_fmt == "fp8"):
                w_amax = _warp_max(fmax_f32(fabs_f32(v0), fabs_f32(v1)))
                if lane == Int32(0):
                    sums[2, warp] = w_amax
                cute.arch.sync_threads()
                grp_w = warp & ~Int32(1)
                amax = fmax_f32(sums[2, grp_w], sums[2, grp_w + Int32(1)])
                scale = _fp8_scale(amax)
                nv0 = cute.arch.shuffle_sync_bfly(v0, offset=1)
                nv1 = cute.arch.shuffle_sync_bfly(v1, offset=1)
                if (lane & Int32(1)) == Int32(0):
                    packed = cvt_f32x4_to_e4m3x4(
                        div_rn_f32(v0, scale), div_rn_f32(v1, scale),
                        div_rn_f32(nv0, scale), div_rn_f32(nv1, scale),
                    )
                    st_global_u32(record + Int64(tid) * Int64(2), packed)
                if (tid & Int32(63)) == Int32(0):
                    st_global_f32(record + Int64(512 + (tid >> Int32(6)) * 4), scale)
                if tid < Int32(32):
                    rk_u = ld_global_nc_u32(kv_base + Int64(512 * 2) + Int64(tid) * Int64(4))
                    a, b = _bf16_lo(rk_u), _bf16_hi(rk_u)
                    c, s = _phase(phase, positions, row, tid)
                    r0 = _bf16(a * c - b * s)
                    r1 = _bf16(b * c + a * s)
                    st_global_u32(record + Int64(528) + Int64(tid) * Int64(4), pack_f32x2_to_bfloat2(r0, r1))
            else:
                st_global_u32(record + Int64(tid) * Int64(4), pack_f32x2_to_bfloat2(v0, v1))
                if tid < Int32(32):
                    rk_u = ld_global_nc_u32(kv_base + Int64(512 * 2) + Int64(tid) * Int64(4))
                    a, b = _bf16_lo(rk_u), _bf16_hi(rk_u)
                    c, s = _phase(phase, positions, row, tid)
                    r0 = _bf16(a * c - b * s)
                    r1 = _bf16(b * c + a * s)
                    st_global_u32(record + Int64(1024) + Int64(tid) * Int64(4), pack_f32x2_to_bfloat2(r0, r1))


class _QAbsorb:
    def __init__(self):
        self.gemm = BatchedBf16Gemm(n=512, k=192, batch=64, a_row=64*256,
                                    a_batch=256, o_row=64*576, o_batch=576)

    @cute.jit
    def __call__(self, q: cute.Pointer, w_uk: cute.Pointer, positions: cute.Pointer,
                 phase: cute.Pointer, query: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.gemm(q, w_uk, query, rows, stream)
        self.tail(q, positions, phase, query).launch(grid=(rows, 64, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def tail(self, q: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer):
        row, head, _ = cute.arch.block_idx()
        pair = Int32(cute.arch.thread_idx()[0])
        rh = Int64(row) * 64 + Int64(head)
        c, s = _phase(phase, positions, Int64(row), pair)
        a = Float32(q[rh * 256 + 192 + 2 * pair])
        b = Float32(q[rh * 256 + 193 + 2 * pair])
        query[rh * 576 + 512 + 2 * pair] = BFloat16(a * c - b * s)
        query[rh * 576 + 513 + 2 * pair] = BFloat16(b * c + a * s)


class _IndexPost:
    @cute.jit
    def __call__(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
                 k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                 weights: cute.Pointer, cache: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(iq, ik, iw, k_weight, k_bias, positions, slots, phase,
                    query, weights, cache).launch(grid=(rows, 65, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
               k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
               slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
               weights: cute.Pointer, cache: cute.Pointer):
        r, head, _ = cute.arch.block_idx()
        row = Int64(r)
        lane = Int32(cute.arch.thread_idx()[0])
        c, s = _phase(phase, positions, row, lane)
        vals = cute.make_rmem_tensor((4,), Float32)
        if head < 64:
            base = (row * 64 + Int64(head)) * 128
            for j in cutlass.range_constexpr(4):
                vals[j] = Float32(iq[base + lane + 32*j])
            a, b = vals[0], vals[1]
            query[base + lane] = BFloat16(a*c - b*s)
            query[base + lane + 32] = BFloat16(b*c + a*s)
            query[base + lane + 64] = BFloat16(vals[2])
            query[base + lane + 96] = BFloat16(vals[3])
            if lane == 0:
                weights[row * 64 + head] = Float32(iw[row * 64 + head]) * Float32(128**-0.5 * 64**-0.5)
        else:
            total = Float32(0)
            for j in cutlass.range_constexpr(4):
                vals[j] = Float32(ik[row * 128 + lane + 32*j])
                total += vals[j]
            mean = _warp_sum(total) / Float32(128)
            var = Float32(0)
            for j in cutlass.range_constexpr(4):
                diff = vals[j] - mean
                var += diff * diff
            inv = _rsqrt(_warp_sum(var) / Float32(128) + Float32(EPS))
            for j in cutlass.range_constexpr(4):
                d = lane + 32*j
                vals[j] = Float32(BFloat16((vals[j]-mean)*inv*Float32(k_weight[d])+Float32(k_bias[d])))
            a, b = vals[0], vals[1]
            vals[0] = Float32(BFloat16(a*c-b*s))
            vals[1] = Float32(BFloat16(b*c+a*s))
            amax = Float32(0)
            for j in cutlass.range_constexpr(4):
                amax = fmax_f32(amax, fabs_f32(vals[j]))
            scale = _fp8_scale(_warp_max(amax))
            slot = Int64(slots[row])
            if slot >= 0:
                addr = Int64(cache.toint()) + slot * 132
                data = cute.make_ptr(Float8E4M3FN, addr, cute.AddressSpace.gmem, assumed_align=4)
                for j in cutlass.range_constexpr(4):
                    data[lane+32*j] = Float8E4M3FN(div_rn_f32(vals[j], scale))
                if lane == 0:
                    sc = cute.make_ptr(Float32, addr+128, cute.AddressSpace.gmem, assumed_align=4)
                    sc[0] = scale


class _Select:
    def __init__(self):
        from b12x.attention.dsa_indexer.tiled_topk import (
            DSATiledTopkKernel, _build_row_topk_kernel, _resolve_smem_candidate_capacity,
        )
        self.candidates = _resolve_smem_candidate_capacity(topk=TOPK)
        self.first = _build_row_topk_kernel(TOPK, False, self.candidates, deterministic=True)
        self.fold = DSATiledTopkKernel(
            topk=TOPK, zero_row_start=True, is_first=False,
            smem_candidate_capacity=self.candidates, deterministic=True,
        )

    @cute.jit
    def __call__(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                 positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
                 logits: cute.Pointer, prefix: cute.Pointer, values: cute.Pointer,
                 indices: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
                 selected: cute.Pointer, lengths: cute.Pointer,
                 rows: Int32, width: Int32, table_stride: Int32, stream: cuda.CUstream):
        p = cute.make_tensor(prefix, cute.make_layout((rows,)))
        l = cute.make_tensor(logits, cute.make_layout((Int64(rows)*SELECT_CHUNK,)))
        v = cute.make_tensor(values, cute.make_layout((Int64(rows)*TOPK,)))
        i = cute.make_tensor(indices, cute.make_layout((Int64(rows)*TOPK,)))
        va = cute.make_tensor(values_alt, cute.make_layout((Int64(rows)*TOPK,)))
        ia = cute.make_tensor(indices_alt, cute.make_layout((Int64(rows)*TOPK,)))
        extent = cutlass.min(width, Int32(SELECT_CHUNK))
        self.score(query, weights, cache, positions, sequence_ids, pages, logits, prefix,
                   Int32(0), table_stride).launch(grid=(extent, rows, 1), block=(256,1,1), stream=stream)
        self.first(l, p, p, v, i, va, ia, p, Int32(0), rows, Int32(SELECT_CHUNK),
                   Int32(0), Int32(0), Int32(1), Int32(1), Int32(TOPK),
                   Int32(0), extent, Int32(0), Int32(1), Int32(1), Int32(0), stream)
        # Fold consecutive logical chunks. Input/output carry banks must not alias.
        # The shared selector clips each row against its full prefix length, and
        # emits carried winners before local winners, both in logical-ID order.
        chunks = (width + SELECT_CHUNK - 1) // SELECT_CHUNK
        for chunk in range(1, chunks):
            offset = chunk * SELECT_CHUNK
            extent = cutlass.min(width-offset, Int32(SELECT_CHUNK))
            self.score(query, weights, cache, positions, sequence_ids, pages, logits, prefix,
                       offset, table_stride).launch(grid=(extent, rows, 1), block=(256,1,1), stream=stream)
            if chunk % 2 == 1:
                self.fold(l, p, p, va, ia, v, i, p, Int32(0), rows, Int32(SELECT_CHUNK),
                          Int32(0), Int32(0), Int32(1), Int32(1), Int32(TOPK),
                          offset, extent, offset, Int32(1), Int32(1), Int32(0), stream)
            else:
                self.fold(l, p, p, v, i, va, ia, p, Int32(0), rows, Int32(SELECT_CHUNK),
                          Int32(0), Int32(0), Int32(1), Int32(1), Int32(TOPK),
                          offset, extent, offset, Int32(1), Int32(1), Int32(0), stream)
        if chunks % 2 == 0:
            self.union(positions, sequence_ids, pages, indices_alt, selected, lengths, table_stride).launch(
                grid=(rows,1,1), block=(256,1,1), stream=stream)
        else:
            self.union(positions, sequence_ids, pages, indices, selected, lengths, table_stride).launch(
                grid=(rows,1,1), block=(256,1,1), stream=stream)

    @cute.kernel
    def score(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
              positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
              logits: cute.Pointer, prefix: cute.Pointer, offset: Int32, table_stride: Int32):
        local, r, _ = cute.arch.block_idx()
        token = offset + local
        row = Int64(r)
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid % 32, tid // 32
        n = cutlass.max(Int32(0), positions[row]+1-WINDOW)
        # For dense rows selection is unnecessary; union emits all causal rows.
        live = Int32(0)
        if n > TOPK:
            live = n
        if local == 0 and tid == 0:
            prefix[row] = live
        if token < live:
            slot = _physical(pages, sequence_ids[row], table_stride, token)
            addr = Int64(cache.toint()) + slot * 132
            key = cute.make_ptr(Float8E4M3FN, addr, cute.AddressSpace.gmem, assumed_align=4)
            sc = cute.make_ptr(Float32, addr+128, cute.AddressSpace.gmem, assumed_align=4)
            kval = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                kval[j] = Float32(key[lane+32*j]) * sc[0]
            agg = Float32(0)
            for h in cutlass.range_constexpr(8):
                head = warp + 8*h
                dot = Float32(0)
                for j in cutlass.range_constexpr(4):
                    dot += Float32(query[(row*64+head)*128+lane+32*j])*kval[j]
                agg += fmax_f32(_warp_sum(dot), Float32(0))*weights[row*64+head]
            sums = utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout((8,)), 16)
            if lane == 0:
                sums[warp] = agg
            cute.arch.sync_threads()
            if tid == 0:
                total = Float32(0)
                for j in cutlass.range_constexpr(8):
                    total += sums[j]
                logits[row*SELECT_CHUNK+Int64(local)] = total

    @cute.kernel
    def union(self, positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
              indices: cute.Pointer, selected: cute.Pointer, lengths: cute.Pointer, table_stride: Int32):
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        length = positions[row]+1
        count = cutlass.min(length, Int32(UNION))
        if tid == 0:
            lengths[row] = count
        for j in cutlass.range_constexpr(9):
            d = tid + 256*j
            if d < UNION:
                slot = Int32(-1)
                if d < count:
                    token = d
                    if length > UNION:
                        if d < TOPK:
                            token = indices[row*TOPK+d]
                        else:
                            token = length-WINDOW+d-TOPK
                    slot = Int32(_physical(pages, sequence_ids[row], table_stride, token))
                selected[row*UNION+d] = slot


@cute.jit
def _io_gather_mla_chunk(
    cache_base: Int64,
    selected: cute.Pointer,
    row64: Int64,
    kv_dst_addr: Int32,
    tok_mask_addr: Int32,
    full_mbar_ptr,
    token_begin: Int32,
    length: Int32,
    io_lane: Int32,
    *,
    record_bytes: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
):
    """Gather one 32-key sparse/window MLA union chunk into SMEM via TMA bulk async."""
    full_mbar_addr = shared_ptr_to_u32(full_mbar_ptr)
    tok = token_begin + io_lane
    slot = Int32(-1)
    if tok < length:
        slot = Int32(selected[row64 * Int64(UNION) + Int64(tok)])
    is_valid = Int32(1) if slot >= Int32(0) else Int32(0)
    valid_mask = ballot_sync(is_valid)
    if io_lane == Int32(0):
        st_shared_u32(tok_mask_addr, valid_mask)

    row_kv_dst = kv_dst_addr + io_lane * Int32(kv_smem_stride)
    if is_valid == Int32(0):
        zero_smem_bytes(row_kv_dst, num_bytes=record_bytes)

    if (cache_base & Int64(15)) == Int64(0):
        tx_bytes = warp_sum_i32(Int32(record_bytes) if is_valid != Int32(0) else Int32(0))
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, tx_bytes)
        cute.arch.sync_warp()
        if is_valid != Int32(0):
            src = cache_base + Int64(slot) * Int64(record_bytes)
            cp_async_bulk_g2s_mbar(row_kv_dst, src, Int32(record_bytes), full_mbar_addr)
    else:
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, Int32(0))
        rem = valid_mask
        while rem != Uint32(0):
            e = ctz_u32(rem)
            rem = rem & (rem - Uint32(1))
            slot_e = Int64(Int32(cute.arch.shuffle_sync(slot, e)))
            src_e = cache_base + slot_e * Int64(record_bytes)
            dst_e = kv_dst_addr + e * Int32(kv_smem_stride)
            idx_w = io_lane
            while idx_w < Int32(record_bytes // 4):
                st_shared_u32(dst_e + idx_w * Int32(4), ld_global_nc_u32(src_e + Int64(idx_w) * Int64(4)))
                idx_w = idx_w + Int32(32)
    cute.arch.sync_warp()
    cute.arch.mbarrier_arrive(full_mbar_ptr)


class _Attention:
    """Warp-specialized SM120/SM121 Tensor Core ERNIE 5.5 Flash MLA-DSA kernel.

    Preserves zero external scratch, exact existing pointer ABI, ``Int64``
    pool-scaled addressing, unsigned K1 ``u8`` widen via ``ld.shared.u8`` +
    ``prmt``, and strict ``spec == decode`` bitwise invariance via grid
    ``(64 // hpb, rows, 1)``.
    """

    def __init__(self, layout, *, hpb: int = 8, n_wg: int = 2, bi: int = 32):
        self.layout = layout
        self.content_fmt = layout.content_fmt
        self.rope_fmt = layout.rope_fmt
        self.record_bytes = int(layout.record_bytes)
        self.is_fp8 = (self.content_fmt == "fp8")
        self.is_i8 = (self.content_fmt == "i8")
        self.is_int_kv = (self.content_fmt in ("i8", "i4"))
        self.is_bf16 = (self.content_fmt == "bf16")
        self.hpb = int(hpb)
        self.n_wg = int(n_wg)
        self.bi = int(bi)
        if self.hpb not in (8, 16) or self.n_wg not in (1, 2) or self.bi != 32:
            raise ValueError(f"unsupported MLA attention config hpb={hpb}, n_wg={n_wg}, bi={bi}")
        if self.is_bf16 and self.n_wg != 1:
            raise ValueError("bf16 MLA record (1152 B) requires n_wg=1 (2 stages)")
        self.kv_smem_stride = 1168 if self.is_bf16 else self.record_bytes
        self.head_tiles = HEADS // self.hpb
        self.math_warps = 8 * self.n_wg
        self.math_threads = self.math_warps * 32
        self.num_threads = (self.math_warps + 1) * 32
        self.sm_p_copies = 4 if self.is_fp8 else (8 if self.is_i8 else 1)
        self.sm_p_group_elems = self.hpb * self.bi
        self.sm_p_group_bytes = self.sm_p_group_elems * 2
        self.sm_p_wg_bytes = self.sm_p_copies * self.sm_p_group_bytes
        self.qk_part_elems_per_lane = 2 if self.hpb == 8 else 4
        self.qk_part_wg_bytes = 4 * 32 * self.qk_part_elems_per_lane * 4
        self.sm_p_wg_stride = max(self.sm_p_wg_bytes, self.qk_part_wg_bytes)
        self.reduce_wg_bytes = 4 * self.hpb * 2 * 4
        self.acc_elems = 16 if self.hpb == 8 else 32
        self.q_nope_smem_elems = self.hpb * 512
        if self.n_wg == 2:
            smem_4stage = (
                4 * self.bi * self.kv_smem_stride
                + (self.q_nope_smem_elems + self.hpb * 64) * 2
                + self.n_wg * self.sm_p_wg_stride
                + self.n_wg * self.reduce_wg_bytes
                + 512
            )
            self.stages = 4 if (self.hpb == 8 and smem_4stage <= 101_376) else 3
        else:
            self.stages = 2 if self.is_bf16 else 3

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, self.stages * self.bi * self.kv_smem_stride], 128],
            "q_nope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.q_nope_smem_elems], 128],
            "q_rope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * 64], 128],
            # qk_part (<= 2048 B/WG) overlays dead sm_p per WG since they never overlap in time.
            "sm_p": cute.struct.Align[
                cute.struct.MemRange[BFloat16, (self.n_wg * self.sm_p_wg_stride) // 2], 128
            ],
            "reduce": cute.struct.Align[cute.struct.MemRange[Float32, self.n_wg * 4 * self.hpb * 2], 16],
            "tok_mask": cute.struct.Align[cute.struct.MemRange[Uint32, max(4, self.stages)], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 2 * self.stages], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, query: cute.Pointer, cache: cute.Pointer, selected: cute.Pointer,
                 lengths: cute.Pointer, sink: cute.Pointer, latent: cute.Pointer,
                 lse: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(query, cache, selected, lengths, sink, latent, lse).launch(
            grid=(self.head_tiles, rows, 1), block=(self.num_threads, 1, 1),
            min_blocks_per_mp=1, stream=stream,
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

        kv_stage_bytes = Int32(self.bi * self.kv_smem_stride)

        slot = Int32(slot_init)
        phase = Int32(0)
        for _it in cutlass.range(wg_chunks, unroll=1):
            cute.arch.mbarrier_wait(mbar_base + slot, phase=phase)
            kv_buf = kv_base_addr + slot * kv_stage_bytes

            qk_half = w_in_wg >> Int32(2)
            qk_sub_warp = w_in_wg & Int32(3)
            warp_first_cand = qk_sub_warp * Int32(8)
            cand_row_addr = kv_buf + (warp_first_cand + gid) * Int32(self.kv_smem_stride)
            c0 = warp_first_cand + ltid * Int32(2)
            c1 = c0 + Int32(1)
            qk_part_off = (qk_sub_warp * Int32(32) + lane) * Int32(self.qk_part_elems_per_lane * 4)

            # S1 + S2: 2-way K-split QK (half 0 = lower 256 NoPE; half 1 = upper 256 NoPE + 64 RoPE).
            qk0 = Float32(0.0)
            qk1 = Float32(0.0)
            qk2 = Float32(0.0)
            qk3 = Float32(0.0)

            if cutlass.const_expr(self.is_fp8):
                blk_start = qk_half * Int32(2)
                for blk_i in cutlass.range_constexpr(2):
                    blk = blk_start + Int32(blk_i)
                    t0 = Float32(0.0)
                    t1 = Float32(0.0)
                    t2 = Float32(0.0)
                    t3 = Float32(0.0)
                    q_row_base = q_nope_addr + (blk * Int32(self.hpb) + a_row) * Int32(256)
                    for hk in cutlass.range_constexpr(2):
                        kb = cand_row_addr + blk * Int32(128) + Int32(hk * 16) + ltid * Int32(32)
                        u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                        hk_words = (u0, u1, u2, u3)
                        for j in cutlass.range_constexpr(4):
                            ks: cutlass.Constexpr = hk * 4 + j
                            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(hk_words[j])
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
                    sc_off = Int32(512) + blk * Int32(4)
                    ks0 = ld_shared_f32(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_off)
                    ks1 = ld_shared_f32(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_off)
                    qk0 = qk0 + t0 * ks0
                    qk1 = qk1 + t1 * ks1
                    if cutlass.const_expr(self.hpb == 16):
                        qk2 = qk2 + t2 * ks0
                        qk3 = qk3 + t3 * ks1
            elif cutlass.const_expr(self.is_int_kv):
                grp_start = qk_half * Int32(4)
                for grp_i in cutlass.range_constexpr(4):
                    grp = grp_start + Int32(grp_i)
                    t0 = Float32(0.0)
                    t1 = Float32(0.0)
                    t2 = Float32(0.0)
                    t3 = Float32(0.0)
                    q_row_base = q_nope_addr + (grp * Int32(self.hpb) + a_row) * Int32(128)
                    if cutlass.const_expr(self.content_fmt == "i8"):
                        zp = ld_shared_u8_zext(cand_row_addr + Int32(self.layout.latent_zps_offset) + grp)
                        fmz = zp_to_magic_f32(zp)
                        kb = cand_row_addr + grp * Int32(64) + ltid * Int32(16)
                        u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                        ks_words = (u0, u1, u2, u3)
                        for ks in cutlass.range_constexpr(4):
                            b0, b1 = u8x4_asym_sub_zp_fmz_to_bf16x2x2(ks_words[ks], fmz)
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
                    else:
                        zp_byte = ld_shared_u8_zext(
                            cand_row_addr + Int32(self.layout.latent_zps_offset) + (grp >> Int32(1))
                        )
                        zp = (zp_byte >> Uint32((grp & Int32(1)) * Int32(4))) & Uint32(0xF)
                        kb = cand_row_addr + grp * Int32(32) + ltid * Int32(8)
                        u0, u1 = ld_shared_v2_u32(kb)
                        b00, b01, b10, b11 = u4x8_asym_sub_zp_to_bf16x2x4(u0, zp)
                        b20, b21, b30, b31 = u4x8_asym_sub_zp_to_bf16x2x4(u1, zp)
                        bs = (b00, b01, b10, b11, b20, b21, b30, b31)
                        for ks in cutlass.range_constexpr(4):
                            swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                            if cutlass.const_expr(self.hpb == 8):
                                a0, a2 = ldmatrix_m8n8x2_b16(q_row_base + swiz_ch * Int32(16))
                                t0, t1, _, _ = mma_m16n8k16_f32_bf16(
                                    t0, t1, Float32(0.0), Float32(0.0),
                                    a0, Uint32(0), a2, Uint32(0), bs[ks * 2], bs[ks * 2 + 1],
                                )
                            else:
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(
                                    t0, t1, t2, t3, a0, a1, a2, a3, bs[ks * 2], bs[ks * 2 + 1]
                                )
                    sc_off = Int32(self.layout.latent_scales_offset) + grp * Int32(2)
                    ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_off))
                    ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_off))
                    qk0 = qk0 + t0 * ks0
                    qk1 = qk1 + t1 * ks1
                    if cutlass.const_expr(self.hpb == 16):
                        qk2 = qk2 + t2 * ks0
                        qk3 = qk3 + t3 * ks1
            else:
                grp_start = qk_half * Int32(4)
                for grp_i in cutlass.range_constexpr(4):
                    grp = grp_start + Int32(grp_i)
                    k_grp_addr = cand_row_addr + grp * Int32(128)
                    q_row_base = q_nope_addr + (grp * Int32(self.hpb) + a_row) * Int32(128)
                    for ks in cutlass.range_constexpr(4):
                        b0 = ld_shared_u32(k_grp_addr + Int32(ks * 32) + ltid * Int32(4))
                        b1 = ld_shared_u32(k_grp_addr + Int32(ks * 32 + 16) + ltid * Int32(4))
                        swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                        if cutlass.const_expr(self.hpb == 8):
                            a0, a2 = ldmatrix_m8n8x2_b16(q_row_base + swiz_ch * Int32(16))
                            qk0, qk1, _, _ = mma_m16n8k16_f32_bf16(
                                qk0, qk1, Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1,
                            )
                        else:
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                            qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1)

            if qk_half == Int32(1):
                rope_row_addr = cand_row_addr + Int32(self.layout.rope_payload_offset)
                q_rope_row = q_rope_addr + a_row * Int32(128)
                if cutlass.const_expr(self.rope_fmt == "i8"):
                    r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.layout.rope_meta_offset))
                    for ks in cutlass.range_constexpr(4):
                        rb0 = u8x2_rope_to_bf16x2(
                            ld_shared_u16_zext(rope_row_addr + Int32(ks * 16) + ltid * Int32(2)),
                            r_scale, r_offset,
                        )
                        rb1 = u8x2_rope_to_bf16x2(
                            ld_shared_u16_zext(rope_row_addr + Int32(ks * 16 + 8) + ltid * Int32(2)),
                            r_scale, r_offset,
                        )
                        swiz_rc = (Int32(ks * 2) + a_half) ^ h_xor
                        if cutlass.const_expr(self.hpb == 8):
                            a0, a2 = ldmatrix_m8n8x2_b16(q_rope_row + swiz_rc * Int32(16))
                            qk0, qk1, _, _ = mma_m16n8k16_f32_bf16(
                                qk0, qk1, Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), rb0, rb1,
                            )
                        else:
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                            qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)
                else:
                    for ks in cutlass.range_constexpr(4):
                        rb0 = ld_shared_u32(rope_row_addr + Int32(ks * 32) + ltid * Int32(4))
                        rb1 = ld_shared_u32(rope_row_addr + Int32(ks * 32 + 16) + ltid * Int32(4))
                        swiz_rc = (Int32(ks * 2) + a_half) ^ h_xor
                        if cutlass.const_expr(self.hpb == 8):
                            a0, a2 = ldmatrix_m8n8x2_b16(q_rope_row + swiz_rc * Int32(16))
                            qk0, qk1, _, _ = mma_m16n8k16_f32_bf16(
                                qk0, qk1, Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), rb0, rb1,
                            )
                        else:
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                            qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)

                if cutlass.const_expr(self.hpb == 8):
                    st_shared_v2_f32(sm_p_wg_addr + qk_part_off, qk0, qk1)
                else:
                    st_shared_v4_f32(sm_p_wg_addr + qk_part_off, qk0, qk1, qk2, qk3)
            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)

            # S3 + S4 + S5: Combine QK halves, online softmax, write SMEM probabilities.
            lmax0 = Float32(-1.0e30)
            lmax1 = Float32(-1.0e30)
            p0 = Float32(0.0)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            if qk_half == Int32(0):
                valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
                if cutlass.const_expr(self.hpb == 8):
                    pq0, pq1 = common_ld_shared_v2_f32(sm_p_wg_addr + qk_part_off)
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
                    mv, sv = common_ld_shared_v2_f32(reduce_wg_addr + (Int32(w_i * 8) + gid) * Int32(8))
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
                    if cutlass.const_expr(self.is_fp8):
                        sc0_0, sc0_1, sc0_2, sc0_3 = ld_shared_v4_f32(kv_buf + c0 * Int32(self.kv_smem_stride) + Int32(512))
                        sc1_0, sc1_1, sc1_2, sc1_3 = ld_shared_v4_f32(kv_buf + c1 * Int32(self.kv_smem_stride) + Int32(512))
                        scs0 = (sc0_0, sc0_1, sc0_2, sc0_3)
                        scs1 = (sc1_0, sc1_1, sc1_2, sc1_3)
                        for g in cutlass.range_constexpr(4):
                            st_shared_u32(
                                sm_p_wg_addr + Int32(g * self.sm_p_group_bytes) + p_write_off0,
                                pack_f32x2_to_bfloat2(p0w * scs0[g], p1w * scs1[g]),
                            )
                    elif cutlass.const_expr(self.is_i8):
                        sc_base = Int32(self.layout.latent_scales_offset)
                        u0_0, u0_1, u0_2, u0_3 = ld_shared_v4_u32(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_base)
                        u1_0, u1_1, u1_2, u1_3 = ld_shared_v4_u32(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_base)
                        w0_tup = (u0_0, u0_1, u0_2, u0_3)
                        w1_tup = (u1_0, u1_1, u1_2, u1_3)
                        for p2g in cutlass.range_constexpr(4):
                            gs0_lo = cvt_f16_bits_to_f32(w0_tup[p2g] & Uint32(0xFFFF))
                            gs1_lo = cvt_f16_bits_to_f32(w1_tup[p2g] & Uint32(0xFFFF))
                            gs0_hi = cvt_f16_bits_to_f32(w0_tup[p2g] >> Uint32(16))
                            gs1_hi = cvt_f16_bits_to_f32(w1_tup[p2g] >> Uint32(16))
                            st_shared_u32(
                                sm_p_wg_addr + Int32((p2g * 2) * self.sm_p_group_bytes) + p_write_off0,
                                pack_f32x2_to_bfloat2(p0w * gs0_lo, p1w * gs1_lo),
                            )
                            st_shared_u32(
                                sm_p_wg_addr + Int32((p2g * 2 + 1) * self.sm_p_group_bytes) + p_write_off0,
                                pack_f32x2_to_bfloat2(p0w * gs0_hi, p1w * gs1_hi),
                            )
                    else:
                        st_shared_u32(sm_p_wg_addr + p_write_off0, pack_f32x2_to_bfloat2(p0w, p1w))
            else:
                bmax0 = Float32(-1.0e30)
                bmax1 = Float32(-1.0e30)
                for w_i in cutlass.range_constexpr(4):
                    m0v, _, m1v, _ = ld_shared_v4_f32(reduce_wg_addr + (Int32(w_i * 8) + gid) * Int32(16))
                    bmax0 = fmax_f32(bmax0, m0v)
                    bmax1 = fmax_f32(bmax1, m1v)
                bsum0 = Float32(0.0)
                bsum1 = Float32(0.0)
                for w_i in cutlass.range_constexpr(4):
                    m0v, s0v, m1v, s1v = ld_shared_v4_f32(reduce_wg_addr + (Int32(w_i * 8) + gid) * Int32(16))
                    if m0v > Float32(-1.0e29):
                        bsum0 = bsum0 + s0v * exp2_approx(m0v - bmax0)
                    if m1v > Float32(-1.0e29):
                        bsum1 = bsum1 + s1v * exp2_approx(m1v - bmax1)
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
                    if cutlass.const_expr(self.is_fp8):
                        sc0_0, sc0_1, sc0_2, sc0_3 = ld_shared_v4_f32(kv_buf + c0 * Int32(self.kv_smem_stride) + Int32(512))
                        sc1_0, sc1_1, sc1_2, sc1_3 = ld_shared_v4_f32(kv_buf + c1 * Int32(self.kv_smem_stride) + Int32(512))
                        scs0 = (sc0_0, sc0_1, sc0_2, sc0_3)
                        scs1 = (sc1_0, sc1_1, sc1_2, sc1_3)
                        for g in cutlass.range_constexpr(4):
                            g_off: cutlass.Constexpr = g * self.sm_p_group_bytes
                            st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_write_off0, pack_f32x2_to_bfloat2(p0w * scs0[g], p1w * scs1[g]))
                            st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_write_off1, pack_f32x2_to_bfloat2(p2w * scs0[g], p3w * scs1[g]))
                    elif cutlass.const_expr(self.is_i8):
                        sc_base = Int32(self.layout.latent_scales_offset)
                        c0_sc_addr = kv_buf + c0 * Int32(self.kv_smem_stride) + sc_base
                        c1_sc_addr = kv_buf + c1 * Int32(self.kv_smem_stride) + sc_base
                        for p2g in cutlass.range_constexpr(4):
                            w0_p = ld_shared_u32(c0_sc_addr + Int32(p2g * 4))
                            w1_p = ld_shared_u32(c1_sc_addr + Int32(p2g * 4))
                            gs0_lo = cvt_f16_bits_to_f32(w0_p & Uint32(0xFFFF))
                            gs1_lo = cvt_f16_bits_to_f32(w1_p & Uint32(0xFFFF))
                            g_lo_off: cutlass.Constexpr = (p2g * 2) * self.sm_p_group_bytes
                            st_shared_u32(sm_p_wg_addr + Int32(g_lo_off) + p_write_off0, pack_f32x2_to_bfloat2(p0w * gs0_lo, p1w * gs1_lo))
                            st_shared_u32(sm_p_wg_addr + Int32(g_lo_off) + p_write_off1, pack_f32x2_to_bfloat2(p2w * gs0_lo, p3w * gs1_lo))
                            gs0_hi = cvt_f16_bits_to_f32(w0_p >> Uint32(16))
                            gs1_hi = cvt_f16_bits_to_f32(w1_p >> Uint32(16))
                            g_hi_off: cutlass.Constexpr = (p2g * 2 + 1) * self.sm_p_group_bytes
                            st_shared_u32(sm_p_wg_addr + Int32(g_hi_off) + p_write_off0, pack_f32x2_to_bfloat2(p0w * gs0_hi, p1w * gs1_hi))
                            st_shared_u32(sm_p_wg_addr + Int32(g_hi_off) + p_write_off1, pack_f32x2_to_bfloat2(p2w * gs0_hi, p3w * gs1_hi))
                    else:
                        st_shared_u32(sm_p_wg_addr + p_write_off0, pack_f32x2_to_bfloat2(p0w, p1w))
                        st_shared_u32(sm_p_wg_addr + p_write_off1, pack_f32x2_to_bfloat2(p2w, p3w))
            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)

            # S6: PV via Tensor Core BF16 MMA (8 warps x 64 dims = 512 latent).
            l16 = lane & Int32(15)
            v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
            v_grp_bytes: cutlass.Constexpr = 32 if self.content_fmt == "i4" else 64
            vbase = kv_buf + v_perm_row * Int32(self.kv_smem_stride) + w_in_wg * Int32(v_grp_bytes)
            sm_p_g_addr = (
                sm_p_wg_addr + (w_in_wg >> Int32(1)) * Int32(self.sm_p_group_bytes)
                if cutlass.const_expr(self.is_fp8)
                else (
                    sm_p_wg_addr + w_in_wg * Int32(self.sm_p_group_bytes)
                    if cutlass.const_expr(self.is_i8)
                    else sm_p_wg_addr
                )
            )
            p_rd_xor = (a_row >> Int32(1)) & Int32(3)
            matrix = lane >> Int32(3)
            matrix_row = lane & Int32(7)

            for ks in cutlass.range(2, unroll=1):
                swiz_c = (ks * Int32(2) + a_half) ^ p_rd_xor
                if cutlass.const_expr(self.hpb == 8):
                    pa0, pa2 = ldmatrix_m8n8x2_b16(sm_p_g_addr + a_row * Int32(64) + swiz_c * Int32(16))
                else:
                    pa0, pa1, pa2, pa3 = ldmatrix_m8n8x4_b16(sm_p_g_addr + a_row * Int32(64) + swiz_c * Int32(16))

                if cutlass.const_expr(self.is_fp8):
                    next_code = Uint32(0)
                    v_ks_base = vbase + ks * Int32(16 * self.kv_smem_stride)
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
                elif cutlass.const_expr(self.is_i8):
                    k0 = ks * Int32(16) + ltid * Int32(2)
                    k1 = k0 + Int32(1)
                    k2 = k0 + Int32(8)
                    k3 = k0 + Int32(9)
                    z_off = Int32(self.layout.latent_zps_offset) + w_in_wg
                    fmz0 = zp_to_magic_f32(ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off))
                    fmz1 = zp_to_magic_f32(ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off))
                    fmz2 = zp_to_magic_f32(ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off))
                    fmz3 = zp_to_magic_f32(ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off))
                    v_ks_base = vbase + ks * Int32(16 * self.kv_smem_stride)
                    next_code = Uint32(0)
                    for nt in cutlass.range_constexpr(8):
                        code = Uint32(0)
                        if cutlass.const_expr(nt % 2 == 0):
                            code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((nt // 2) * 16))
                        else:
                            code = next_code
                        vb0, vb1 = u8x4_per_elem_sub_fmz_to_bf16x2x2(code, fmz0, fmz1, fmz2, fmz3)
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
                elif cutlass.const_expr(self.is_int_kv):
                    k0 = ks * Int32(16) + ltid * Int32(2)
                    k1 = k0 + Int32(1)
                    k2 = k0 + Int32(8)
                    k3 = k0 + Int32(9)
                    s_off = Int32(self.layout.latent_scales_offset) + w_in_wg * Int32(2)
                    s0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + s_off))
                    s1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + s_off))
                    s2 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + s_off))
                    s3 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + s_off))
                    v_ks_base = vbase + ks * Int32(16 * self.kv_smem_stride)
                    z_off = Int32(self.layout.latent_zps_offset) + (w_in_wg >> Int32(1))
                    z_shift = Uint32((w_in_wg & Int32(1)) * Int32(4))
                    fmz0 = zp_to_magic_f32((ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF))
                    fmz1 = zp_to_magic_f32((ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF))
                    fmz2 = zp_to_magic_f32((ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF))
                    fmz3 = zp_to_magic_f32((ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF))
                    next_code = Uint32(0)
                    for p_idx in cutlass.range_constexpr(4):
                        code = Uint32(0)
                        if cutlass.const_expr(p_idx % 2 == 0):
                            code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((p_idx // 2) * 16))
                        else:
                            code = next_code
                        lo_code = code & Uint32(0x0F0F0F0F)
                        hi_code = (code >> Uint32(4)) & Uint32(0x0F0F0F0F)
                        vb_e0, vb_e1 = u8x4_per_elem_asym_fmz_to_bf16x2x2(lo_code, s0, s1, s2, s3, fmz0, fmz1, fmz2, fmz3)
                        vb_o0, vb_o1 = u8x4_per_elem_asym_fmz_to_bf16x2x2(hi_code, s0, s1, s2, s3, fmz0, fmz1, fmz2, fmz3)
                        if cutlass.const_expr(self.hpb == 8):
                            ev: cutlass.Constexpr = (p_idx * 2) * 2
                            od: cutlass.Constexpr = (p_idx * 2 + 1) * 2
                            d0, d1, _, _ = mma_m16n8k16_f32_bf16(
                                acc_frag[ev + 0], acc_frag[ev + 1], Float32(0.0), Float32(0.0),
                                pa0, Uint32(0), pa2, Uint32(0), vb_e0, vb_e1,
                            )
                            acc_frag[ev + 0] = d0
                            acc_frag[ev + 1] = d1
                            e0, e1, _, _ = mma_m16n8k16_f32_bf16(
                                acc_frag[od + 0], acc_frag[od + 1], Float32(0.0), Float32(0.0),
                                pa0, Uint32(0), pa2, Uint32(0), vb_o0, vb_o1,
                            )
                            acc_frag[od + 0] = e0
                            acc_frag[od + 1] = e1
                        else:
                            ev: cutlass.Constexpr = (p_idx * 2) * 4
                            od: cutlass.Constexpr = (p_idx * 2 + 1) * 4
                            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                                acc_frag[ev + 0], acc_frag[ev + 1], acc_frag[ev + 2], acc_frag[ev + 3],
                                pa0, pa1, pa2, pa3, vb_e0, vb_e1,
                            )
                            acc_frag[ev + 0] = d0
                            acc_frag[ev + 1] = d1
                            acc_frag[ev + 2] = d2
                            acc_frag[ev + 3] = d3
                            e0, e1, e2, e3 = mma_m16n8k16_f32_bf16(
                                acc_frag[od + 0], acc_frag[od + 1], acc_frag[od + 2], acc_frag[od + 3],
                                pa0, pa1, pa2, pa3, vb_o0, vb_o1,
                            )
                            acc_frag[od + 0] = e0
                            acc_frag[od + 1] = e1
                            acc_frag[od + 2] = e2
                            acc_frag[od + 3] = e3
                else:
                    krow = ks * Int32(16) + (matrix & Int32(1)) * Int32(8) + matrix_row
                    v_row_base = kv_buf + krow * Int32(self.kv_smem_stride) + w_in_wg * Int32(128)
                    for pair in cutlass.range_constexpr(4):
                        col_off = Int32(pair * 32) + (matrix >> Int32(1)) * Int32(16)
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_trans_b16(v_row_base + col_off)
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
                slot = slot + Int32(1)
                if slot == Int32(self.stages):
                    slot = Int32(0)
                    phase = phase ^ Int32(1)
        return gmax0, gsum0, gmax1, gsum1

    @cute.kernel
    def kernel(self, query: cute.Pointer, cache: cute.Pointer, selected: cute.Pointer,
               lengths: cute.Pointer, sink: cute.Pointer, latent: cute.Pointer, lse: cute.Pointer):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        head_tile = Int32(cute.arch.block_idx()[0])
        query_row = Int32(cute.arch.block_idx()[1])
        head_base = head_tile * Int32(self.hpb)
        row64 = Int64(query_row)

        length = lengths[row64]
        if length <= Int32(0):
            write_empty_row_and_exit(
                latent, lse, sink, query_row, head_base, Int32(HEADS), tid,
                hpb=self.hpb, dim=512, num_threads=self.num_threads,
            )

        active_chunks = (length + Int32(self.bi - 1)) // Int32(self.bi)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        kv_base_addr = shared_ptr_to_u32(st.kv.data_ptr())
        q_nope_addr = shared_ptr_to_u32(st.q_nope.data_ptr())
        q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        tok_mask_base_addr = shared_ptr_to_u32(st.tok_mask.data_ptr())
        mbar_base = st.mbar.data_ptr()

        if tid == Int32(0):
            for mb_i in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_base + Int32(mb_i), Int32(33))
                cute.arch.mbarrier_init(mbar_base + Int32(self.stages + mb_i), Int32(1))
            fence_mbarrier_init_release_cluster()
        cute.arch.barrier()

        kv_stage_bytes = Int32(self.bi * self.kv_smem_stride)

        if warp_id == Int32(self.math_warps):
            cache_base = Int64(cache.toint())
            prod_slot = Int32(0)
            prod_phase = Int32(1)
            for local_chunk in cutlass.range(active_chunks, unroll=1):
                token_begin = Int32(local_chunk) * Int32(self.bi)
                cute.arch.mbarrier_wait(mbar_base + Int32(self.stages) + prod_slot, phase=prod_phase)
                _io_gather_mla_chunk(
                    cache_base, selected, row64,
                    kv_base_addr + prod_slot * kv_stage_bytes,
                    tok_mask_base_addr + prod_slot * Int32(4),
                    mbar_base + prod_slot,
                    token_begin, length, lane,
                    record_bytes=self.record_bytes,
                    kv_smem_stride=self.kv_smem_stride,
                )
                prod_slot = prod_slot + Int32(1)
                if prod_slot == Int32(self.stages):
                    prod_slot = Int32(0)
                    prod_phase = prod_phase ^ Int32(1)
        else:
            gid = lane >> Int32(2)
            ltid = lane & Int32(3)
            q_gmem_base = Int64(query.toint()) + (row64 * Int64(HEADS) + Int64(head_base)) * Int64(576 * 2)

            # S0: Cooperative XOR-swizzled Q staging (512 NoPE + 64 RoPE).
            total_nope_vecs: cutlass.Constexpr = self.hpb * 64
            idx_q = tid
            while idx_q < Int32(total_nope_vecs):
                h_loc = idx_q >> Int32(6)
                v_loc = idx_q & Int32(63)
                h_xor = h_loc & Int32(7)
                u0, u1, u2, u3 = ld_global_nc_v4_u32(
                    q_gmem_base + Int64(h_loc) * Int64(576 * 2) + Int64(v_loc * 16)
                )
                if cutlass.const_expr(self.is_fp8):
                    blk = v_loc >> Int32(4)
                    in_blk = v_loc & Int32(15)
                    l = in_blk >> Int32(2)
                    seg = in_blk & Int32(3)
                    ch0 = seg * Int32(4)
                    row_base = q_nope_addr + (blk * Int32(self.hpb) + h_loc) * Int32(256)
                    st_shared_u32(row_base + ((ch0 + Int32(0)) ^ h_xor) * Int32(16) + l * Int32(4), u0)
                    st_shared_u32(row_base + ((ch0 + Int32(1)) ^ h_xor) * Int32(16) + l * Int32(4), u1)
                    st_shared_u32(row_base + ((ch0 + Int32(2)) ^ h_xor) * Int32(16) + l * Int32(4), u2)
                    st_shared_u32(row_base + ((ch0 + Int32(3)) ^ h_xor) * Int32(16) + l * Int32(4), u3)
                elif cutlass.const_expr(self.is_int_kv):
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
                else:
                    grp = v_loc >> Int32(3)
                    rc = v_loc & Int32(7)
                    row_base = q_nope_addr + (grp * Int32(self.hpb) + h_loc) * Int32(128)
                    st_shared_v4_u32(row_base + (rc ^ h_xor) * Int32(16), u0, u1, u2, u3)
                idx_q = idx_q + Int32(self.math_threads)

            total_rope_vecs: cutlass.Constexpr = self.hpb * 8
            idx_r = tid
            while idx_r < Int32(total_rope_vecs):
                rh = idx_r >> Int32(3)
                rc = idx_r & Int32(7)
                r0, r1, r2, r3 = ld_global_nc_v4_u32(
                    q_gmem_base + Int64(rh) * Int64(576 * 2) + Int64(1024 + rc * 16)
                )
                st_shared_v4_u32(q_rope_addr + rh * Int32(128) + (rc ^ (rh & Int32(7))) * Int32(16), r0, r1, r2, r3)
                idx_r = idx_r + Int32(self.math_threads)

            cute.arch.barrier(barrier_id=5, number_of_threads=self.math_threads)

            acc_frag = cute.make_rmem_tensor((self.acc_elems,), Float32)
            for i in cutlass.range_constexpr(self.acc_elems):
                acc_frag[i] = Float32(0.0)
            sm_scale_log2 = Float32(256.0 ** -0.5 * _LOG2E)
            gmax0 = Float32(-1.0e30)
            gmax1 = Float32(-1.0e30)
            gsum0 = Float32(0.0)
            gsum1 = Float32(0.0)

            out_row_base = Int64(latent.toint()) + (row64 * Int64(HEADS) + Int64(head_base)) * Int64(512 * 2)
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
                        sm_p_addr + Int32(self.sm_p_wg_stride),
                        reduce_addr + Int32(self.reduce_wg_bytes),
                        tok_mask_base_addr, mbar_base, sm_scale_log2, w_in_wg, wg_tid, lane, gid, ltid, acc_frag,
                        slot_init=1, barrier_id=4,
                    )

                cute.arch.barrier(barrier_id=5, number_of_threads=512)
                if wg == Int32(1):
                    if cutlass.const_expr(self.content_fmt == "i4"):
                        for p_idx in cutlass.range_constexpr(4):
                            d0 = w_in_wg * Int32(64) + Int32(p_idx * 16) + ltid * Int32(4)
                            if cutlass.const_expr(self.hpb == 8):
                                ev: cutlass.Constexpr = (p_idx * 2) * 2
                                od: cutlass.Constexpr = (p_idx * 2 + 1) * 2
                                st_shared_v2_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4), acc_frag[ev + 0], acc_frag[od + 0])
                                st_shared_v2_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(2)) * Int32(4), acc_frag[ev + 1], acc_frag[od + 1])
                            else:
                                ev: cutlass.Constexpr = (p_idx * 2) * 4
                                od: cutlass.Constexpr = (p_idx * 2 + 1) * 4
                                st_shared_v2_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4), acc_frag[ev + 0], acc_frag[od + 0])
                                st_shared_v2_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(2)) * Int32(4), acc_frag[ev + 1], acc_frag[od + 1])
                                st_shared_v2_f32(kv_base_addr + ((gid + Int32(8)) * Int32(512) + d0) * Int32(4), acc_frag[ev + 2], acc_frag[od + 2])
                                st_shared_v2_f32(kv_base_addr + ((gid + Int32(8)) * Int32(512) + d0 + Int32(2)) * Int32(4), acc_frag[ev + 3], acc_frag[od + 3])
                    else:
                        for nt in cutlass.range_constexpr(8):
                            d0 = w_in_wg * Int32(64) + Int32(nt * 8) + ltid * Int32(2)
                            if cutlass.const_expr(self.hpb == 8):
                                st_shared_v2_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4), acc_frag[nt * 2 + 0], acc_frag[nt * 2 + 1])
                            else:
                                bi_i: cutlass.Constexpr = nt * 4
                                st_shared_v2_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4), acc_frag[bi_i + 0], acc_frag[bi_i + 1])
                                st_shared_v2_f32(kv_base_addr + ((gid + Int32(8)) * Int32(512) + d0) * Int32(4), acc_frag[bi_i + 2], acc_frag[bi_i + 3])
                    if w_in_wg == Int32(0) and ltid == Int32(0):
                        st_shared_v2_f32(kv_base_addr + Int32(self.hpb * 512 * 4) + gid * Int32(8), gmax0, gsum0)
                        if cutlass.const_expr(self.hpb == 16):
                            st_shared_v2_f32(kv_base_addr + Int32(self.hpb * 512 * 4) + (gid + Int32(8)) * Int32(8), gmax1, gsum1)
                cute.arch.barrier(barrier_id=5, number_of_threads=512)

                if wg == Int32(0):
                    m1_0, s1_0 = common_ld_shared_v2_f32(kv_base_addr + Int32(self.hpb * 512 * 4) + gid * Int32(8))
                    m_fin0 = fmax_f32(gmax0, m1_0)
                    w0_0 = exp2_approx(gmax0 - m_fin0) if gmax0 > Float32(-1.0e29) else Float32(0.0)
                    w1_0 = exp2_approx(m1_0 - m_fin0) if m1_0 > Float32(-1.0e29) else Float32(0.0)
                    s_comb0 = gsum0 * w0_0 + s1_0 * w1_0
                    alpha_s0, inv0, lse0 = finalize_with_sink_log2(m_fin0, s_comb0, Float32(sink[head_base + gid]))
                    scale0_a = w0_0 * alpha_s0 * inv0
                    scale0_b = w1_0 * alpha_s0 * inv0

                    scale1_a = Float32(0.0)
                    scale1_b = Float32(0.0)
                    lse1 = Float32(0.0)
                    if cutlass.const_expr(self.hpb == 16):
                        m1_1, s1_1 = common_ld_shared_v2_f32(kv_base_addr + Int32(self.hpb * 512 * 4) + (gid + Int32(8)) * Int32(8))
                        m_fin1 = fmax_f32(gmax1, m1_1)
                        w0_1 = exp2_approx(gmax1 - m_fin1) if gmax1 > Float32(-1.0e29) else Float32(0.0)
                        w1_1 = exp2_approx(m1_1 - m_fin1) if m1_1 > Float32(-1.0e29) else Float32(0.0)
                        s_comb1 = gsum1 * w0_1 + s1_1 * w1_1
                        alpha_s1, inv1, lse1 = finalize_with_sink_log2(m_fin1, s_comb1, Float32(sink[head_base + gid + Int32(8)]))
                        scale1_a = w0_1 * alpha_s1 * inv1
                        scale1_b = w1_1 * alpha_s1 * inv1

                    if cutlass.const_expr(self.content_fmt == "i4"):
                        for p_idx in cutlass.range_constexpr(4):
                            d0 = w_in_wg * Int32(64) + Int32(p_idx * 16) + ltid * Int32(4)
                            va0, va1 = common_ld_shared_v2_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4))
                            va2, va3 = common_ld_shared_v2_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(2)) * Int32(4))
                            if cutlass.const_expr(self.hpb == 8):
                                ev: cutlass.Constexpr = (p_idx * 2) * 2
                                od: cutlass.Constexpr = (p_idx * 2 + 1) * 2
                                store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0)) * Int64(2),
                                             acc_frag[ev + 0] * scale0_a + va0 * scale0_b, acc_frag[od + 0] * scale0_a + va1 * scale0_b)
                                store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0 + Int32(2))) * Int64(2),
                                             acc_frag[ev + 1] * scale0_a + va2 * scale0_b, acc_frag[od + 1] * scale0_a + va3 * scale0_b)
                            else:
                                ev: cutlass.Constexpr = (p_idx * 2) * 4
                                od: cutlass.Constexpr = (p_idx * 2 + 1) * 4
                                store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0)) * Int64(2),
                                             acc_frag[ev + 0] * scale0_a + va0 * scale0_b, acc_frag[od + 0] * scale0_a + va1 * scale0_b)
                                store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0 + Int32(2))) * Int64(2),
                                             acc_frag[ev + 1] * scale0_a + va2 * scale0_b, acc_frag[od + 1] * scale0_a + va3 * scale0_b)
                                vb0, vb1 = common_ld_shared_v2_f32(kv_base_addr + ((gid + Int32(8)) * Int32(512) + d0) * Int32(4))
                                vb2, vb3 = common_ld_shared_v2_f32(kv_base_addr + ((gid + Int32(8)) * Int32(512) + d0 + Int32(2)) * Int32(4))
                                store_bf16x2(out_row_base + (Int64(gid + Int32(8)) * Int64(512) + Int64(d0)) * Int64(2),
                                             acc_frag[ev + 2] * scale1_a + vb0 * scale1_b, acc_frag[od + 2] * scale1_a + vb1 * scale1_b)
                                store_bf16x2(out_row_base + (Int64(gid + Int32(8)) * Int64(512) + Int64(d0 + Int32(2))) * Int64(2),
                                             acc_frag[ev + 3] * scale1_a + vb2 * scale1_b, acc_frag[od + 3] * scale1_a + vb3 * scale1_b)
                    else:
                        for nt in cutlass.range_constexpr(8):
                            d0 = w_in_wg * Int32(64) + Int32(nt * 8) + ltid * Int32(2)
                            v1_0, v1_1 = common_ld_shared_v2_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4))
                            if cutlass.const_expr(self.hpb == 8):
                                store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0)) * Int64(2),
                                             acc_frag[nt * 2 + 0] * scale0_a + v1_0 * scale0_b,
                                             acc_frag[nt * 2 + 1] * scale0_a + v1_1 * scale0_b)
                            else:
                                bi_i: cutlass.Constexpr = nt * 4
                                store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0)) * Int64(2),
                                             acc_frag[bi_i + 0] * scale0_a + v1_0 * scale0_b,
                                             acc_frag[bi_i + 1] * scale0_a + v1_1 * scale0_b)
                                v2_0, v2_1 = common_ld_shared_v2_f32(kv_base_addr + ((gid + Int32(8)) * Int32(512) + d0) * Int32(4))
                                store_bf16x2(out_row_base + (Int64(gid + Int32(8)) * Int64(512) + Int64(d0)) * Int64(2),
                                             acc_frag[bi_i + 2] * scale1_a + v2_0 * scale1_b,
                                             acc_frag[bi_i + 3] * scale1_a + v2_1 * scale1_b)

                    if w_in_wg == Int32(0) and ltid == Int32(0):
                        lse_row_base = row64 * Int64(HEADS) + Int64(head_base)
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
                alpha_s0, inv0, lse0 = finalize_with_sink_log2(gmax0, gsum0, Float32(sink[head_base + gid]))
                scale0 = alpha_s0 * inv0
                scale1 = Float32(0.0)
                lse1 = Float32(0.0)
                if cutlass.const_expr(self.hpb == 16):
                    alpha_s1, inv1, lse1 = finalize_with_sink_log2(gmax1, gsum1, Float32(sink[head_base + gid + Int32(8)]))
                    scale1 = alpha_s1 * inv1

                if cutlass.const_expr(self.content_fmt == "i4"):
                    for p_idx in cutlass.range_constexpr(4):
                        d0 = warp_id * Int32(64) + Int32(p_idx * 16) + ltid * Int32(4)
                        if cutlass.const_expr(self.hpb == 8):
                            ev: cutlass.Constexpr = (p_idx * 2) * 2
                            od: cutlass.Constexpr = (p_idx * 2 + 1) * 2
                            store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0)) * Int64(2),
                                         acc_frag[ev + 0] * scale0, acc_frag[od + 0] * scale0)
                            store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0 + Int32(2))) * Int64(2),
                                         acc_frag[ev + 1] * scale0, acc_frag[od + 1] * scale0)
                        else:
                            ev: cutlass.Constexpr = (p_idx * 2) * 4
                            od: cutlass.Constexpr = (p_idx * 2 + 1) * 4
                            store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0)) * Int64(2),
                                         acc_frag[ev + 0] * scale0, acc_frag[od + 0] * scale0)
                            store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0 + Int32(2))) * Int64(2),
                                         acc_frag[ev + 1] * scale0, acc_frag[od + 1] * scale0)
                            store_bf16x2(out_row_base + (Int64(gid + Int32(8)) * Int64(512) + Int64(d0)) * Int64(2),
                                         acc_frag[ev + 2] * scale1, acc_frag[od + 2] * scale1)
                            store_bf16x2(out_row_base + (Int64(gid + Int32(8)) * Int64(512) + Int64(d0 + Int32(2))) * Int64(2),
                                         acc_frag[ev + 3] * scale1, acc_frag[od + 3] * scale1)
                else:
                    for nt in cutlass.range_constexpr(8):
                        d0 = warp_id * Int32(64) + Int32(nt * 8) + ltid * Int32(2)
                        if cutlass.const_expr(self.hpb == 8):
                            store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0)) * Int64(2),
                                         acc_frag[nt * 2 + 0] * scale0, acc_frag[nt * 2 + 1] * scale0)
                        else:
                            bi_i: cutlass.Constexpr = nt * 4
                            store_bf16x2(out_row_base + (Int64(gid) * Int64(512) + Int64(d0)) * Int64(2),
                                         acc_frag[bi_i + 0] * scale0, acc_frag[bi_i + 1] * scale0)
                            store_bf16x2(out_row_base + (Int64(gid + Int32(8)) * Int64(512) + Int64(d0)) * Int64(2),
                                         acc_frag[bi_i + 2] * scale1, acc_frag[bi_i + 3] * scale1)

                if warp_id == Int32(0) and ltid == Int32(0):
                    lse_row_base = row64 * Int64(HEADS) + Int64(head_base)
                    lse[lse_row_base + Int64(gid)] = lse0
                    if cutlass.const_expr(self.hpb == 16):
                        lse[lse_row_base + Int64(gid + Int32(8))] = lse1


class _UV:
    def __init__(self):
        self.gemm = BatchedBf16Gemm(n=256,k=512,batch=64,a_row=64*512,a_batch=512,
                                    o_row=64*256,o_batch=256)

    @cute.jit
    def __call__(self, latent: cute.Pointer, w_uv: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.gemm(latent,w_uv,out,rows,stream)


class _HcaQuery:
    def __init__(self, heads):
        self.heads = heads

    @cute.jit
    def __call__(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer,
                 query: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(raw,positions,phase,query).launch(grid=(rows,self.heads,1),block=(32,1,1),stream=stream)

    @cute.kernel
    def kernel(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer):
        row, head, _ = cute.arch.block_idx()
        lane = Int32(cute.arch.thread_idx()[0])
        base = (Int64(row)*self.heads+Int64(head))*512
        vals = cute.make_rmem_tensor((16,),Float32)
        square = Float32(0)
        for j in cutlass.range_constexpr(16):
            vals[j] = Float32(raw[base+lane+32*j])
            square += vals[j]*vals[j]
        inv = _rsqrt(_warp_sum(square)/Float32(512)+Float32(EPS))
        for j in cutlass.range_constexpr(14):
            query[base+lane+32*j] = BFloat16(vals[j]*inv)
        a = Float32(raw[base+448+2*lane])*inv
        b = Float32(raw[base+449+2*lane])*inv
        c,s = _phase(phase,positions,Int64(row),lane)
        query[base+448+2*lane] = BFloat16(a*c-b*s)
        query[base+449+2*lane] = BFloat16(b*c+a*s)


def _op(name, dtype, shape, role="in"):
    return Operand(name,dtype,shape,role,align=4 if dtype in (FP,I,U) else 16)


def _compile(launch, name, operands, *, geometry=None, key=(), scalars=("rows",), scratch=None):
    return compile_program(launch,name="ernie55_"+name,operands=operands,
        scalars=tuple(Scalar(s) for s in scalars),geometry=geometry or {},key=key,scratch=scratch)


def _cache_kind(kind):
    layout = parse_mla_kv_cache(kind)
    if layout.content_fmt == "bf16":
        return layout, BF, "[pool_tokens,576]"
    return layout, U, f"[pool_tokens,{layout.record_bytes}]"



def compile_ernie55_mla_rank_pack_aot(*, kind, kv_a_stride=576):
    if kv_a_stride not in (576, 640):
        raise ValueError("KV-A projection stride must be logical 576 or checkpoint-native 640")
    kind = canonical_mla_kv_cache(kind)
    layout, dtype, shape = _cache_kind(kind)
    suffix = "_s640" if kv_a_stride == 640 else ""
    return _compile(_RankPack(layout,kv_a_stride),"mla_rank_pack_"+mla_kv_cache_tag(layout)+suffix,(
        _op("q_a",BF,"[rows,1024]"),_op("kv_a",BF,f"[rows,{kv_a_stride}]"),
        _op("q_weight",BF,"[1024]"),_op("kv_weight",BF,"[512]"),
        _op("positions",I,"[rows]"),_op("slots",I,"[rows]"),_op("phase",FP,"[positions,64]"),
        _op("q_c",BF,"[rows,1024]","out"),_op("cache",dtype,shape,"inout")),
        geometry={"q_rank":1024,"kv_rank":512,"eps":EPS,"record_bytes":layout.record_bytes,"kv_cache":kind,"kv_a_stride":kv_a_stride},key=(kind,kv_a_stride))


def compile_ernie55_mla_q_absorb_aot():
    return _compile(_QAbsorb(),"mla_q_absorb",(
        _op("q",BF,"[rows,64,256]"),_op("w_uk",BF,"[64,512,192]"),
        _op("positions",I,"[rows]"),_op("phase",FP,"[positions,64]"),
        _op("query",BF,"[rows,64,576]","out")),geometry={"heads":64,"nope":192,"rope":64,"latent":512})


def compile_ernie55_index_post_aot():
    return _compile(_IndexPost(),"index_post",(
        _op("iq",BF,"[rows,64,128]"),_op("ik",BF,"[rows,128]"),_op("iw",BF,"[rows,64]"),
        _op("k_weight",BF,"[128]"),_op("k_bias",BF,"[128]"),_op("positions",I,"[rows]"),
        _op("slots",I,"[rows]"),_op("phase",FP,"[positions,64]"),_op("query",BF,"[rows,64,128]","out"),
        _op("weights",FP,"[rows,64]","out"),_op("cache",U,"[pool_tokens,132]","inout")),
        geometry={"heads":64,"head_dim":128,"rope":64,"eps":EPS,"record_bytes":132,"page_rows":PAGE})


def compile_ernie55_index_select_aot(*, max_rows, max_context):
    if not 1 <= max_rows <= 4096 or not 1 <= max_context <= 1048576:
        raise ValueError("unsupported selector capacity")
    launch = _Select()
    return _compile(launch,"index_select",(
        _op("query",BF,"[rows,64,128]"),_op("weights",FP,"[rows,64]"),_op("cache",U,"[pool_tokens,132]"),
        _op("positions",I,"[rows]"),_op("sequence_ids",I,"[rows]"),_op("pages",I,"[sequences,table_stride]"),
        _op("logits",FP,f"[rows,{SELECT_CHUNK}]","scratch"),_op("prefix",I,"[rows]","scratch"),
        _op("values",FP,"[rows,2048]","scratch"),_op("indices",I,"[rows,2048]","scratch"),
        _op("values_alt",FP,"[rows,2048]","scratch"),_op("indices_alt",I,"[rows,2048]","scratch"),
        _op("selected",I,"[rows,2176]","out"),_op("lengths",I,"[rows]","out")),
        geometry={"heads":64,"page_rows":PAGE,"topk":TOPK,"window":WINDOW,"union":UNION,
                  "max_rows":max_rows,"max_context":max_context,"smem_candidates":launch.candidates,
                  "score_chunk":SELECT_CHUNK,"deterministic":True,"carry_banks":2},
        key=("chunk_fold_v1",max_rows,max_context,SELECT_CHUNK,launch.candidates),
        scalars=("rows","width","table_stride"),
        scratch={"logits":lambda rows:max_rows*SELECT_CHUNK*4,"prefix":lambda rows:max_rows*4,
                 "values":lambda rows:max_rows*TOPK*4,"indices":lambda rows:max_rows*TOPK*4,
                 "values_alt":lambda rows:max_rows*TOPK*4,"indices_alt":lambda rows:max_rows*TOPK*4})


def compile_ernie55_mla_attention_aot(*, kind, _hpb: int | None = None, _n_wg: int | None = None):
    kind = canonical_mla_kv_cache(kind)
    layout, dtype, shape = _cache_kind(kind)
    def_hpb = 16 if layout.content_fmt in ("bf16", "fp8", "i8") else 8
    def_n_wg = 1 if layout.content_fmt in ("bf16", "fp8", "i8") else 2
    if _hpb is None and _n_wg is None:
        hpb = def_hpb
        n_wg = def_n_wg
        extra_key = ()
    else:
        hpb = def_hpb if _hpb is None else int(_hpb)
        n_wg = def_n_wg if _n_wg is None else int(_n_wg)
        extra_key = (hpb, n_wg)
    return _compile(_Attention(layout, hpb=hpb, n_wg=n_wg),"mla_attention_"+mla_kv_cache_tag(layout),(
        _op("query",BF,"[rows,64,576]"),_op("cache",dtype,shape),
        _op("selected",I,"[rows,2176]"),_op("lengths",I,"[rows]"),_op("sink",BF,"[64]"),
        _op("latent",BF,"[rows,64,512]","out"),_op("lse",FP,"[rows,64]","out")),
        geometry={"heads":64,"latent":512,"rope":64,"union":UNION,"scale":256**-0.5,
                  "record_bytes":layout.record_bytes,"kv_cache":kind},key=(kind, *extra_key))


def compile_ernie55_mla_uv_aot():
    return _compile(_UV(),"mla_uv",(_op("latent",BF,"[rows,64,512]"),_op("w_uv",BF,"[64,256,512]"),
        _op("out",BF,"[rows,64,256]","out")),geometry={"heads":64,"latent":512,"value":256})


def compile_ernie55_hca_query_aot(*, heads):
    if heads not in (32,64):
        raise ValueError("HCA heads must be 32 or 64")
    return _compile(_HcaQuery(heads),f"hca_query_h{heads}",(
        _op("raw",BF,f"[rows,{heads},512]"),_op("positions",I,"[rows]"),
        _op("phase",FP,"[positions,64]"),_op("query",BF,f"[rows,{heads},512]","out")),
        geometry={"heads":heads,"dim":512,"eps":EPS,"rope":64},key=(heads,))


class _IndexProject:
    """Three independent checkpoint-native BF16 projections, no packed weights."""
    def __init__(self):
        self.iq = BatchedBf16Gemm(n=8192, k=1024, batch=1, a_row=1024, a_batch=1024,
                                  o_row=8192, o_batch=8192)
        self.ik = BatchedBf16Gemm(n=128, k=4096, batch=1, a_row=4096, a_batch=4096,
                                  o_row=128, o_batch=128)
        self.iw = BatchedBf16Gemm(n=64, k=4096, batch=1, a_row=4096, a_batch=4096,
                                  o_row=64, o_batch=64, tile_n=64)

    @cute.jit
    def __call__(self, x: cute.Pointer, q_c: cute.Pointer, w_iq: cute.Pointer,
                 w_ik: cute.Pointer, w_iw: cute.Pointer, iq: cute.Pointer,
                 ik: cute.Pointer, iw: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.iq(q_c, w_iq, iq, rows, stream)
        self.ik(x, w_ik, ik, rows, stream)
        self.iw(x, w_iw, iw, rows, stream)


def compile_ernie55_index_project_aot():
    return _compile(_IndexProject(),"index_project",(
        _op("x",BF,"[rows,4096]"),_op("q_c",BF,"[rows,1024]"),
        _op("w_iq",BF,"[8192,1024]"),_op("w_ik",BF,"[128,4096]"),_op("w_iw",BF,"[64,4096]"),
        _op("iq",BF,"[rows,64,128]","out"),_op("ik",BF,"[rows,128]","out"),
        _op("iw",BF,"[rows,64]","out")),geometry={"heads":64,"head_dim":128,"hidden":4096,"q_rank":1024})


def compile_ernie55_mla_phase_aot():
    """Plain target MLA/DSA 8e6 table (same frequencies, different pair layouts)."""
    from .ernie55_output import _Phase
    return _compile(_Phase(True),"mla_phase",(_op("phase",FP,"[positions,64]","out"),),
        scalars=("positions",),geometry={"theta":8000000,"rope":64,"mode":"plain"})
