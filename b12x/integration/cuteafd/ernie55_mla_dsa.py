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
from cutlass import BFloat16, Float8E4M3FN, Float32, Float64, Int32, Int64, Uint8, Uint32, Uint64

from b12x._lib.intrinsics import (
    atomic_add_shared_i32,
    byte_perm,
    cp_async4_shared_global_pred,
    cp_async_bulk_g2s_mbar,
    cvt_f32x4_to_e4m3x4,
    div_full_f32,
    div_rn_f32,
    f16_mma_m16n8k16_f32,
    fabs_f32,
    fmax_f32,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_i32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m16n16x1_trans_b8,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2,
    pack_f32x2_to_half2,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_f32,
    st_shared_i32,
    st_shared_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x.attention.dense_mla._forward import _exit_thread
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
    zp_to_magic_f32,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from ._common import Operand, Scalar, compile_program
from ._ernie55_attn_common import (
    _LOG2E,
    Ernie55SplitMerge,
    ballot_sync,
    coalesced_emit_16x512_u16_from_smem,
    coalesced_emit_16x512_u16_from_smem_4warp,
    compute_device_max_splits,
    compute_row_splits,
    ctz_u32,
    exp2_approx,
    fence_mbarrier_init_release_cluster,
    finalize_with_sink_log2,
    ld_shared_v2_f32,
    pack_two_f16_scaled_to_half2,
    qk_mask_and_local_softmax_1row,
    scratch_per_row_bytes,
    split_chunk_range,
    st_shared_v2_f32,
    u8_zp_word_to_neg_half2,
    u8_zps_to_neg_half2x2,
    u8x4_per_elem_asym_fmz_to_bf16x2x2,
    u8x4_to_half2x2,
    warp_sum_i32,
    wg_barrier_128,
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
DEFAULT_MLA_MAX_SPLITS = 8
DEFAULT_MLA_SPLIT_CHUNK = 288
DEFAULT_MLA_PARTIAL_FMT = "fp16"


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
                                    a_batch=256, o_row=64*576, o_batch=576, num_stages=2)

    @cute.jit
    def __call__(self, q: cute.Pointer, w_uk: cute.Pointer, positions: cute.Pointer,
                 phase: cute.Pointer, query: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.gemm(q, w_uk, query, rows, stream)
        if rows <= Int32(16):
            self.tail_1h(q, positions, phase, query).launch(grid=(rows, 64, 1), block=(32, 1, 1), stream=stream)
        else:
            self.tail_8h(q, positions, phase, query).launch(grid=(rows, 8, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def _rope_warp(self, q_base: Int64, phase_ptr: Int64, query_base: Int64, row: Int64, head: Int32, pair: Int32):
        rh = row * Int64(64) + Int64(head)
        p_off = Int64(pair) * Int64(4)
        c = ld_global_nc_f32(phase_ptr + p_off)
        s = ld_global_nc_f32(phase_ptr + Int64(128) + p_off)
        ab = ld_global_nc_u32(q_base + (rh * Int64(256) + Int64(192)) * Int64(2) + p_off)
        a = _bf16_lo(ab)
        b = _bf16_hi(ab)
        st_global_u32(
            query_base + (rh * Int64(576) + Int64(512)) * Int64(2) + p_off,
            pack_f32x2_to_bfloat2(a * c - b * s, b * c + a * s),
        )

    @cute.kernel
    def tail_1h(self, q: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer):
        row = Int64(cute.arch.block_idx()[0])
        head = Int32(cute.arch.block_idx()[1])
        pair = Int32(cute.arch.thread_idx()[0])
        phase_ptr = Int64(phase.toint()) + Int64(positions[row]) * Int64(256)
        self._rope_warp(Int64(q.toint()), phase_ptr, Int64(query.toint()), row, head, pair)

    @cute.kernel
    def tail_8h(self, q: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer):
        row = Int64(cute.arch.block_idx()[0])
        head_tile = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        pair = tid & Int32(31)
        head = head_tile * Int32(8) + warp
        phase_ptr = Int64(phase.toint()) + Int64(positions[row]) * Int64(256)
        self._rope_warp(Int64(q.toint()), phase_ptr, Int64(query.toint()), row, head, pair)


class _IndexPost:
    @cute.jit
    def __call__(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
                 k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                 weights: cute.Pointer, cache: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows <= Int32(64):
            self.kernel_1h(iq, ik, iw, k_weight, k_bias, positions, slots, phase,
                           query, weights, cache).launch(grid=(rows, 65, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel_8h(iq, ik, iw, k_weight, k_bias, positions, slots, phase,
                           query, weights, cache).launch(grid=(rows, 9, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def _body(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
              k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
              slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
              weights: cute.Pointer, cache: cute.Pointer, row: Int64, head: Int32, lane: Int32):
        c, s = _phase(phase, positions, row, lane)
        vals = cute.make_rmem_tensor((4,), Float32)
        if head < Int32(64):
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

    @cute.kernel
    def kernel_1h(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
                  k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
                  slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                  weights: cute.Pointer, cache: cute.Pointer):
        r, head, _ = cute.arch.block_idx()
        lane = Int32(cute.arch.thread_idx()[0])
        self._body(iq, ik, iw, k_weight, k_bias, positions, slots, phase, query, weights, cache,
                   Int64(r), Int32(head), lane)

    @cute.kernel
    def kernel_8h(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
                  k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
                  slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                  weights: cute.Pointer, cache: cute.Pointer):
        r, h_tile, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        head = Int32(h_tile) * Int32(8) + (tid >> Int32(5))
        if head < Int32(65):
            self._body(iq, ik, iw, k_weight, k_bias, positions, slots, phase, query, weights, cache,
                       Int64(r), head, tid & Int32(31))


@cute.jit
def _perm_pack_e4m3x16_to_ldmatrix(
    w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32,
):
    """Permute 16 contiguous E4M3 bytes into 4 u32 words matching ldmatrix + m16n8k16 B-operand."""
    p0 = byte_perm(w0, w2, Int32(0x5410))
    p1 = byte_perm(w0, w2, Int32(0x7632))
    p2 = byte_perm(w1, w3, Int32(0x5410))
    p3 = byte_perm(w1, w3, Int32(0x7632))
    return p0, p1, p2, p3


class _Select:
    """SM120/SM121 Tensor Core ERNIE-5.5 bounded index selector.

    Dispatches on runtime ``rows`` with zero live-request compile keys:
    - ``rows <= 64`` (decode/verify): ``score_decode`` runs 1 row per CTA
      (Option H, ``M_mma=16 heads x N_mma=8 keys``, ``BK=16``) so every row
      stays 100% bitwise-identical between ``rows=1`` and ``rows=2..64``.
    - ``rows > 64`` (wide prefill): ``score_prefill`` runs ``BQ=32 x BK=128``
      using 1-head-per-stage double-buffered ``cp.async`` Q (42.3 KB SMEM -> 2 CTAs/SM)
      and TMA/coalesced in-place repacked K across 64 heads in registers with dense-tile
      ballot grouping.
    """

    DECODE_BK = 16
    PREFILL_BQ = 32
    PREFILL_BK = 128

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

    def _decode_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sQ": cute.struct.Align[cute.struct.MemRange[BFloat16, 64 * 128], 128],
            "sK": cute.struct.Align[cute.struct.MemRange[Uint32, self.DECODE_BK * 33], 128],
            "sW": cute.struct.Align[cute.struct.MemRange[Float32, 64], 16],
            "sRed": cute.struct.Align[cute.struct.MemRange[Float32, 4 * self.DECODE_BK], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 1], 16],
        }
        return cute.struct(Storage)

    def _prefill_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sK": cute.struct.Align[cute.struct.MemRange[Uint8, self.PREFILL_BK * 128], 128],
            "sQ0": cute.struct.Align[cute.struct.MemRange[BFloat16, self.PREFILL_BQ * 128], 128],
            "sBuf1": cute.struct.Align[cute.struct.MemRange[Uint8, max(self.PREFILL_BK * 132, self.PREFILL_BQ * 256)], 128],
            "sScales": cute.struct.Align[cute.struct.MemRange[Float32, self.PREFILL_BK], 16],
            "sLive": cute.struct.Align[cute.struct.MemRange[Int32, self.PREFILL_BQ], 16],
            "sSeq": cute.struct.Align[cute.struct.MemRange[Int32, self.PREFILL_BQ], 16],
            "sActive": cute.struct.Align[cute.struct.MemRange[Uint32, 4], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 1], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                 positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
                 logits: cute.Pointer, prefix: cute.Pointer, values: cute.Pointer,
                 indices: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
                 selected: cute.Pointer, lengths: cute.Pointer,
                 rows: Int32, width: Int32, table_stride: Int32, stream: cuda.CUstream):
        p = cute.make_tensor(prefix, cute.make_layout((rows,)))
        l = cute.make_tensor(logits, cute.make_layout((Int64(rows) * SELECT_CHUNK,)))
        v = cute.make_tensor(values, cute.make_layout((Int64(rows) * TOPK,)))
        i = cute.make_tensor(indices, cute.make_layout((Int64(rows) * TOPK,)))
        va = cute.make_tensor(values_alt, cute.make_layout((Int64(rows) * TOPK,)))
        ia = cute.make_tensor(indices_alt, cute.make_layout((Int64(rows) * TOPK,)))

        is_decode = rows <= Int32(64)
        row_tiles_pre = (rows + Int32(self.PREFILL_BQ - 1)) // Int32(self.PREFILL_BQ)
        chunks = (width + Int32(SELECT_CHUNK - 1)) // Int32(SELECT_CHUNK)

        bounds = cute.recast_ptr(lengths, dtype=Float32)
        if width > Int32(TOPK):
            self.error_bounds(query, weights, cache, positions, sequence_ids, pages,
                              bounds, width, table_stride).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
            extent = cutlass.min(width, Int32(SELECT_CHUNK))
            if is_decode:
                dec_k_tiles = (extent + Int32(self.DECODE_BK - 1)) // Int32(self.DECODE_BK)
                self.score_decode(
                    query, weights, cache, positions, sequence_ids, pages, logits, prefix,
                    Int32(0), extent, table_stride,
                ).launch(grid=(dec_k_tiles, rows, 1), block=(128, 1, 1), stream=stream)
            else:
                pre_k_tiles = (extent + Int32(self.PREFILL_BK - 1)) // Int32(self.PREFILL_BK)
                self.score_prefill(
                    query, weights, cache, positions, sequence_ids, pages, logits, prefix,
                    rows, Int32(0), extent, table_stride,
                ).launch(grid=(row_tiles_pre, pre_k_tiles, 1), block=(256, 1, 1), stream=stream)

            self.first(l, p, p, v, i, va, ia, p, Int32(0), rows, Int32(SELECT_CHUNK),
                       Int32(0), Int32(0), Int32(1), Int32(1), Int32(TOPK),
                       Int32(0), extent, Int32(0), Int32(1), Int32(1), Int32(0), stream)
            # Fold consecutive logical chunks. Input/output carry banks must not alias.
            # The shared selector clips each row against its full prefix length, and
            # emits carried winners before local winners, both in logical-ID order.
            for chunk in range(1, chunks):
                offset = chunk * Int32(SELECT_CHUNK)
                extent = cutlass.min(width - offset, Int32(SELECT_CHUNK))
                if is_decode:
                    dec_k_tiles = (extent + Int32(self.DECODE_BK - 1)) // Int32(self.DECODE_BK)
                    self.score_decode(
                        query, weights, cache, positions, sequence_ids, pages, logits, prefix,
                        offset, extent, table_stride,
                    ).launch(grid=(dec_k_tiles, rows, 1), block=(128, 1, 1), stream=stream)
                else:
                    pre_k_tiles = (extent + Int32(self.PREFILL_BK - 1)) // Int32(self.PREFILL_BK)
                    self.score_prefill(
                        query, weights, cache, positions, sequence_ids, pages, logits, prefix,
                        rows, offset, extent, table_stride,
                    ).launch(grid=(row_tiles_pre, pre_k_tiles, 1), block=(256, 1, 1), stream=stream)
                if chunk % 2 == 1:
                    self.fold(l, p, p, va, ia, v, i, p, Int32(0), rows, Int32(SELECT_CHUNK),
                              Int32(0), Int32(0), Int32(1), Int32(1), Int32(TOPK),
                              offset, extent, offset, Int32(1), Int32(1), Int32(0), stream)
                    self.refine(query, weights, cache, sequence_ids, pages, logits, prefix,
                                v, i, va, ia, bounds, offset, extent, table_stride).launch(
                        grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
                else:
                    self.fold(l, p, p, v, i, va, ia, p, Int32(0), rows, Int32(SELECT_CHUNK),
                              Int32(0), Int32(0), Int32(1), Int32(1), Int32(TOPK),
                              offset, extent, offset, Int32(1), Int32(1), Int32(0), stream)
                    self.refine(query, weights, cache, sequence_ids, pages, logits, prefix,
                                va, ia, v, i, bounds, offset, extent, table_stride).launch(
                        grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        if chunks % 2 == 0:
            self.union(positions, sequence_ids, pages, indices_alt, selected, lengths, table_stride).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        else:
            self.union(positions, sequence_ids, pages, indices, selected, lengths, table_stride).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)


    @cute.kernel
    def error_bounds(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                     positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
                     bounds: cute.Pointer, width: Int32, table_stride: Int32):
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid % 32
        warp = tid // 32
        n = cutlass.min(width, Int32(positions[row]) + 1 - WINDOW)
        if n <= Int32(TOPK):
            _exit_thread()
        sums = utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout(16), 16)
        # E4M3 magnitudes are <=448. Bound signed head-weight cancellation
        # using absolute products, including both dot and head reductions.
        norm = Float32(0)
        for j in cutlass.range_constexpr(32):
            k = tid + Int32(j * 256)
            norm += fabs_f32(Float32(query[row * 8192 + Int64(k)])) * fabs_f32(weights[row * 64 + Int64(k // 128)])
        max_scale = Float32(0)
        seq = Int32(sequence_ids[row])
        for tok in range(tid, n, 256):
            at = _physical(pages, seq, table_stride, tok)
            scale = ld_global_nc_f32(Int64(cache.toint()) + at * 132 + 128)
            max_scale = fmax_f32(max_scale, fabs_f32(scale))
        norm = _warp_sum(norm)
        max_scale = _warp_max(max_scale)
        if lane == 0:
            sums[warp] = norm
            sums[warp + 8] = max_scale
        cute.arch.sync_threads()
        if warp == 0:
            norm = Float32(sums[lane]) if lane < 8 else Float32(0)
            max_scale = Float32(sums[lane + 8]) if lane < 8 else Float32(0)
            norm = _warp_sum(norm)
            max_scale = _warp_max(max_scale)
            if lane == 0:
                # Twice the absolute error radius bounds the displacement of
                # a challenger relative to the approximate Kth score.
                bounds[row] = norm * max_scale * Float32(448.0 / 16384.0)

    @cute.jit
    def _exact_score(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                     pages: cute.Pointer, row: Int64, seq: Int32, table_stride: Int32,
                     token: Int32, lane: Int32):
        slot = _physical(pages, seq, table_stride, token)
        addr = Int64(cache.toint()) + slot * 132
        key = cute.make_ptr(Float8E4M3FN, addr, cute.AddressSpace.gmem, assumed_align=4)
        scale = Float64(ld_global_nc_f32(addr + 128))
        kv = cute.make_rmem_tensor(cute.make_layout(4), Float64)
        for j in cutlass.range_constexpr(4):
            kv[j] = Float64(Float32(key[lane + Int32(j * 32)])) * scale
        result = Float64(0)
        for h in cutlass.range(64, unroll=1):
            dot = Float64(0)
            for j in cutlass.range_constexpr(4):
                q = Float32(query[(row * 64 + Int64(h)) * 128 + Int64(lane + Int32(j * 32))])
                dot += Float64(q) * kv[j]
            for j in cutlass.range_constexpr(5):
                dot += cute.arch.shuffle_sync_bfly(dot, offset=1 << j)
            if dot > Float64(0):
                result += dot * Float64(weights[row * 64 + Int64(h)])
        return result

    @cute.kernel
    def refine(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
               sequence_ids: cute.Pointer, pages: cute.Pointer, logits: cute.Pointer, prefix: cute.Pointer,
               carry_scores, carry_ids, next_scores, next_ids, bounds: cute.Pointer,
               offset: Int32, extent: Int32, table_stride: Int32):
        row = Int64(cute.arch.block_idx()[0])
        local = cutlass.min(Int32(prefix[row]) - offset, extent)
        if local <= 0:
            _exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid % 32, tid // 32
        base = row * TOPK
        sm = utils.SmemAllocator()
        counts = sm.allocate_tensor(Int32, cute.make_layout(258), 16)
        minima = sm.allocate_tensor(Float32, cute.make_layout(8), 16)
        # Store virtual IDs in logical order (carry, then new chunk).
        nearby = sm.allocate_tensor(Int32, cute.make_layout(2 * TOPK), 16)
        scores = sm.allocate_tensor(Float64, cute.make_layout(2 * TOPK), 16)
        keep = sm.allocate_tensor(Int32, cute.make_layout(2 * TOPK), 16)
        cutoff = Float32(float("inf"))
        for j in cutlass.range_constexpr(8):
            cutoff = cutlass.min(cutoff, Float32(next_scores[base + tid + Int32(j * 256)]))
        for sh in cutlass.range_constexpr(5):
            cutoff = cutlass.min(cutoff, cute.arch.shuffle_sync_bfly(cutoff, offset=1 << sh))
        if lane == 0:
            minima[warp] = cutoff
        if tid < 2:
            counts[256 + tid] = Int32(0)
        cute.arch.sync_threads()
        cutoff = Float32(minima[tid % 8])
        for sh in cutlass.range_constexpr(3):
            cutoff = cutlass.min(cutoff, cute.arch.shuffle_sync_bfly(cutoff, offset=1 << sh))
        radius = Float32(bounds[row])
        lo, hi = cutoff - radius, cutoff + radius
        certain = Int32(0)
        for j in cutlass.range_constexpr(16):
            ix = tid + Int32(j * 256)
            if ix < TOPK + local:
                approx = Float32(0)
                if cutlass.const_expr(j < 8):
                    approx = Float32(carry_scores[base + ix])
                else:
                    approx = Float32(logits[base + ix - TOPK])
                win = Int32(0)
                if approx > hi:
                    win = Int32(1)
                elif approx >= lo:
                    dst = atomic_add_shared_i32(shared_ptr_to_u32(counts.iterator) + 256 * 4, Int32(1))
                    nearby[dst] = ix
                keep[ix] = win
                certain += win
        certain = warp_sum_i32(certain)
        if lane == 0:
            atomic_add_shared_i32(shared_ptr_to_u32(counts.iterator) + 257 * 4, certain)
        cute.arch.sync_threads()
        n_near = Int32(counts[256])
        remaining = Int32(TOPK) - Int32(counts[257])
        if n_near <= remaining:
            _exit_thread()

        seq = Int32(sequence_ids[row])
        for p in range(warp, n_near, 8):
            ix = Int32(nearby[p])
            token = offset + ix - TOPK
            if ix < TOPK:
                token = Int32(carry_ids[base + ix])
            score = self._exact_score(query, weights, cache, pages, row, seq, table_stride, token, lane)
            if lane == 0:
                scores[p] = score
        cute.arch.sync_threads()
        for p in range(tid, n_near, 256):
            ix = Int32(nearby[p])
            score = Float64(scores[p])
            rank = Int32(0)
            for other in range(n_near):
                s = Float64(scores[other])
                if s > score or (s == score and Int32(nearby[other]) < ix):
                    rank += 1
            keep[ix] = Int32(1) if rank < remaining else Int32(0)
        cute.arch.sync_threads()
        # Per-thread contiguous runs preserve ascending logical IDs.
        start = tid * 16
        valid = cutlass.min(Int32(16), TOPK + local - start)
        n_out = Int32(0)
        for j in range(valid):
            n_out += Int32(keep[start + j])
        counts[tid] = n_out
        cute.arch.sync_threads()
        if tid == 0:
            count = Int32(0)
            for thread in range(256):
                n = Int32(counts[thread])
                counts[thread] = count
                count += n
        cute.arch.sync_threads()
        out = Int32(counts[tid])
        for j in range(valid):
            ix = start + j
            if Int32(keep[ix]) != 0:
                if ix < TOPK:
                    next_ids[base + out] = carry_ids[base + ix]
                    next_scores[base + out] = carry_scores[base + ix]
                else:
                    next_ids[base + out] = offset + ix - TOPK
                    next_scores[base + out] = logits[base + ix - TOPK]
                out += 1

    @cute.kernel
    def score_decode(
        self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
        positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
        logits: cute.Pointer, prefix: cute.Pointer, offset: Int32, extent: Int32, table_stride: Int32,
    ):
        k_tile, r, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        row = Int64(r)
        local_k0 = Int32(k_tile) * Int32(self.DECODE_BK)
        token_k0 = offset + local_k0

        n = cutlass.max(Int32(0), Int32(positions[row]) + Int32(1) - Int32(WINDOW))
        live = n if n > Int32(TOPK) else Int32(0)
        if offset == Int32(0) and Int32(k_tile) == Int32(0) and tid == Int32(0):
            prefix[row] = live
        if token_k0 >= live or local_k0 >= extent:
            _exit_thread()

        tok_rem = cutlass.min(live - token_k0, extent - local_k0)
        n_valid = cutlass.min(Int32(self.DECODE_BK), tok_rem)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._decode_storage())
        sQ_addr = shared_ptr_to_u32(st.sQ.data_ptr())
        sK_addr = shared_ptr_to_u32(st.sK.data_ptr())
        sW_addr = shared_ptr_to_u32(st.sW.data_ptr())
        sRed_addr = shared_ptr_to_u32(st.sRed.data_ptr())
        mbar_ptr = st.mbar.data_ptr()
        mbar_addr = shared_ptr_to_u32(mbar_ptr)

        if tid == Int32(0):
            cute.arch.mbarrier_init(mbar_ptr, Int32(1))
            fence_mbarrier_init_release_cluster()
        cute.arch.sync_threads()

        # Cooperative async load of Q [64, 128] (1024 x 16B = 8 chunks per thread) + weights [64]
        q_row_base = Int64(query.toint()) + row * Int64(64 * 128 * 2)
        for it in cutlass.range_constexpr(8):
            chunk_idx = tid + Int32(it * 128)
            h = chunk_idx >> Int32(4)
            ch = chunk_idx & Int32(15)
            g_src = q_row_base + Int64(h * 256 + ch * 16)
            s_dst = sQ_addr + h * Int32(256) + (ch ^ (h & Int32(7))) * Int32(16)
            cp_async4_shared_global_pred(s_dst, g_src, Int32(1))
        cute.arch.cp_async_commit_group()

        if tid < Int32(64):
            st_shared_f32(sW_addr + tid * Int32(4), Float32(weights[row * Int64(64) + Int64(tid)]))

        pg = Int64(pages[Int64(sequence_ids[row]) * Int64(table_stride) + Int64(token_k0 // Int32(PAGE))])
        slot0 = pg * Int64(PAGE) + Int64(token_k0 & Int32(PAGE - 1))
        k_gmem_base = Int64(cache.toint()) + slot0 * Int64(132)
        use_tma = ((k_gmem_base & Int64(15)) == Int64(0)) and ((n_valid & Int32(3)) == Int32(0))
        if use_tma:
            if tid == Int32(0):
                tx = n_valid * Int32(132)
                cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, tx)
                cp_async_bulk_g2s_mbar(sK_addr, k_gmem_base, tx, mbar_addr)
            cute.arch.mbarrier_wait(mbar_ptr, phase=Int32(0))
        else:
            total_u32 = n_valid * Int32(33)
            idx_u = tid
            while idx_u < total_u32:
                st_shared_u32(sK_addr + idx_u * Int32(4), ld_global_nc_u32(k_gmem_base + Int64(idx_u) * Int64(4)))
                idx_u = idx_u + Int32(128)
            cute.arch.sync_threads()

        # In-place bank-conflict-free repack: 16 tokens x 8 chunks = 128 threads
        rp_tok = tid >> Int32(3)
        rp_ch = tid & Int32(7)
        w0 = Uint32(0)
        w1 = Uint32(0)
        w2 = Uint32(0)
        w3 = Uint32(0)
        if rp_tok < n_valid:
            raw_addr = sK_addr + rp_tok * Int32(132) + rp_ch * Int32(16)
            w0 = ld_shared_u32(raw_addr + Int32(0))
            w1 = ld_shared_u32(raw_addr + Int32(4))
            w2 = ld_shared_u32(raw_addr + Int32(8))
            w3 = ld_shared_u32(raw_addr + Int32(12))
        my_sc = Float32(0.0)
        if tid < n_valid:
            my_sc = ld_shared_f32(sK_addr + tid * Int32(132) + Int32(128))
        cute.arch.sync_threads()

        p0, p1, p2, p3 = _perm_pack_e4m3x16_to_ldmatrix(w0, w1, w2, w3)
        st_shared_v4_u32(sK_addr + rp_tok * Int32(128) + (rp_ch ^ (rp_tok & Int32(7))) * Int32(16), p0, p1, p2, p3)
        if tid < Int32(self.DECODE_BK):
            st_shared_f32(sK_addr + Int32(self.DECODE_BK * 128) + tid * Int32(4), my_sc)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_half = (lane >> Int32(4)) & Int32(1)
        h_abs = warp * Int32(16) + a_row
        h_xor = h_abs & Int32(7)

        r = lane & Int32(7)
        m = lane >> Int32(3)
        w_h0 = ld_shared_f32(sW_addr + (warp * Int32(16) + gid) * Int32(4))
        w_h1 = ld_shared_f32(sW_addr + (warp * Int32(16) + gid + Int32(8)) * Int32(4))

        for nt in cutlass.range_constexpr(2):
            d0 = Float32(0.0)
            d1 = Float32(0.0)
            d2 = Float32(0.0)
            d3 = Float32(0.0)
            for half_i in cutlass.range_constexpr(2):
                k_tok = Int32(nt * 8) + r
                k_ch = Int32(half_i * 4) + m
                kr0, kr1, kr2, kr3 = ldmatrix_m8n8x4_b16(
                    sK_addr + k_tok * Int32(128) + (k_ch ^ (k_tok & Int32(7))) * Int32(16)
                )
                kr_tup = (kr0, kr1, kr2, kr3)
                for kk in cutlass.range_constexpr(4):
                    q_ch = Int32(half_i * 8 + kk * 2) + a_half
                    qa0, qa1, qa2, qa3 = ldmatrix_m8n8x4_b16(
                        sQ_addr + h_abs * Int32(256) + (q_ch ^ h_xor) * Int32(16)
                    )
                    kb0, kb1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kr_tup[kk])
                    d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                        d0, d1, d2, d3, qa0, qa1, qa2, qa3, kb0, kb1,
                    )
            s_even = fmax_f32(d0, Float32(0.0)) * w_h0 + fmax_f32(d2, Float32(0.0)) * w_h1
            s_odd = fmax_f32(d1, Float32(0.0)) * w_h0 + fmax_f32(d3, Float32(0.0)) * w_h1
            for sh in cutlass.range_constexpr(3):
                off_s: cutlass.Constexpr = 1 << (sh + 2)
                s_even = s_even + Float32(cute.arch.shuffle_sync_bfly(s_even, offset=off_s))
                s_odd = s_odd + Float32(cute.arch.shuffle_sync_bfly(s_odd, offset=off_s))
            if gid == Int32(0):
                k_pair0 = Int32(nt * 8) + ltid * Int32(2)
                st_shared_f32(sRed_addr + (warp * Int32(16) + k_pair0) * Int32(4), s_even)
                st_shared_f32(sRed_addr + (warp * Int32(16) + k_pair0 + Int32(1)) * Int32(4), s_odd)

        cute.arch.sync_threads()
        if tid < n_valid:
            tot = (
                ld_shared_f32(sRed_addr + tid * Int32(4))
                + ld_shared_f32(sRed_addr + (Int32(16) + tid) * Int32(4))
                + ld_shared_f32(sRed_addr + (Int32(32) + tid) * Int32(4))
                + ld_shared_f32(sRed_addr + (Int32(48) + tid) * Int32(4))
            )
            sc_k = ld_shared_f32(sK_addr + Int32(self.DECODE_BK * 128) + tid * Int32(4))
            logits[row * Int64(SELECT_CHUNK) + Int64(local_k0 + tid)] = tot * sc_k

    @cute.jit
    def _score_half_mma(
        self,
        sQ_half: Int32,
        sK_addr: Int32,
        qr_smem: Int32,
        a_half: Int32,
        qr_xor: Int32,
        k_tok_base: Int32,
        k_r: Int32,
        k_m: Int32,
        sc_arr,
        *,
        k_half_off: cutlass.Constexpr,
        init_zero: cutlass.Constexpr,
    ):
        q_row_s = sQ_half + qr_smem * Int32(128)
        qa0_0, qa1_0, qa2_0, qa3_0 = ldmatrix_m8n8x4_b16(q_row_s + ((Int32(0) + a_half) ^ qr_xor) * Int32(16))
        qa0_1, qa1_1, qa2_1, qa3_1 = ldmatrix_m8n8x4_b16(q_row_s + ((Int32(2) + a_half) ^ qr_xor) * Int32(16))
        qa0_2, qa1_2, qa2_2, qa3_2 = ldmatrix_m8n8x4_b16(q_row_s + ((Int32(4) + a_half) ^ qr_xor) * Int32(16))
        qa0_3, qa1_3, qa2_3, qa3_3 = ldmatrix_m8n8x4_b16(q_row_s + ((Int32(6) + a_half) ^ qr_xor) * Int32(16))
        for nt in cutlass.range_constexpr(4):
            k_tok = k_tok_base + Int32(nt * 8) + k_r
            kr0, kr1, kr2, kr3 = ldmatrix_m8n8x4_b16(
                sK_addr + k_tok * Int32(128) + ((Int32(k_half_off) + k_m) ^ (k_tok & Int32(7))) * Int32(16)
            )
            bi: cutlass.Constexpr = nt * 4
            if cutlass.const_expr(init_zero):
                d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            else:
                d0, d1, d2, d3 = sc_arr[bi + 0], sc_arr[bi + 1], sc_arr[bi + 2], sc_arr[bi + 3]
            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kr0)
            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, qa0_0, qa1_0, qa2_0, qa3_0, b0, b1)
            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kr1)
            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, qa0_1, qa1_1, qa2_1, qa3_1, b0, b1)
            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kr2)
            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, qa0_2, qa1_2, qa2_2, qa3_2, b0, b1)
            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kr3)
            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, qa0_3, qa1_3, qa2_3, qa3_3, b0, b1)
            sc_arr[bi + 0], sc_arr[bi + 1], sc_arr[bi + 2], sc_arr[bi + 3] = d0, d1, d2, d3

    @cute.kernel
    def score_prefill(
        self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
        positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
        logits: cute.Pointer, prefix: cute.Pointer, rows: Int32, offset: Int32, extent: Int32, table_stride: Int32,
    ):
        row_tile, k_tile, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        warp_q = warp_id >> Int32(2)
        warp_k = warp_id & Int32(3)
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)

        r_base = Int32(row_tile) * Int32(self.PREFILL_BQ)
        local_k0 = Int32(k_tile) * Int32(self.PREFILL_BK)
        token_k0 = offset + local_k0

        smem = utils.SmemAllocator()
        st = smem.allocate(self._prefill_storage())
        sK_addr = shared_ptr_to_u32(st.sK.data_ptr())
        sQ0_addr = shared_ptr_to_u32(st.sQ0.data_ptr())
        sBuf1_addr = shared_ptr_to_u32(st.sBuf1.data_ptr())
        sKraw_addr = sBuf1_addr
        sScales_addr = shared_ptr_to_u32(st.sScales.data_ptr())
        sLive_addr = shared_ptr_to_u32(st.sLive.data_ptr())
        sSeq_addr = shared_ptr_to_u32(st.sSeq.data_ptr())
        sActive_addr = shared_ptr_to_u32(st.sActive.data_ptr())
        mbar_ptr = st.mbar.data_ptr()
        mbar_addr = shared_ptr_to_u32(mbar_ptr)

        if tid == Int32(0):
            cute.arch.mbarrier_init(mbar_ptr, Int32(1))
            fence_mbarrier_init_release_cluster()
        if warp_id == Int32(0):
            r_abs = r_base + lane
            valid_row = r_abs < rows
            r64 = Int64(r_abs)
            pos_r = Int32(positions[r64]) if valid_row else Int32(-1)
            n_r = cutlass.max(Int32(0), pos_r + Int32(1) - Int32(WINDOW))
            live_r = n_r if n_r > Int32(TOPK) else Int32(0)
            if offset == Int32(0) and Int32(k_tile) == Int32(0) and valid_row:
                prefix[r64] = live_r
            seq_r = Int32(sequence_ids[r64]) if valid_row else Int32(-1)
            st_shared_i32(sLive_addr + lane * Int32(4), live_r)
            st_shared_i32(sSeq_addr + lane * Int32(4), seq_r)
            active = Int32(1) if (valid_row and (token_k0 < live_r) and (local_k0 < extent)) else Int32(0)
            mask = ballot_sync(active)
            if lane == Int32(0):
                st_shared_u32(sActive_addr, mask)
        cute.arch.sync_threads()

        rem_mask = ld_shared_u32(sActive_addr)
        if rem_mask == Uint32(0):
            _exit_thread()

        q_base_ptr = Int64(query.toint())
        cache_base_ptr = Int64(cache.toint())

        # cp.async Q staging: 1 full head/stage = 32 rows x 256 B = 8,192 B (2 vecs/thread -> 42.3 KB SMEM = 2 CTAs/SM).
        # Note +16 rows preserves (row & 7), so both vectors share one swizzle offset!
        row_in_16 = tid >> Int32(4)
        q_half_sub = (tid >> Int32(3)) & Int32(1)
        q_ch = tid & Int32(7)
        cp_q_rem = rows - (r_base + row_in_16)
        cp_q_g0 = q_base_ptr + Int64(r_base + row_in_16) * Int64(16384) + Int64((tid & Int32(15)) * 16)
        cp_q_s0 = q_half_sub * Int32(4096) + row_in_16 * Int32(128) + (q_ch ^ (row_in_16 & Int32(7))) * Int32(16)

        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_half = (lane >> Int32(4)) & Int32(1)
        qr_smem = warp_q * Int32(16) + a_row
        qr_xor = qr_smem & Int32(7)
        k_r = lane & Int32(7)
        k_m = lane >> Int32(3)

        row0_loc = warp_q * Int32(16) + gid
        row1_loc = row0_loc + Int32(8)
        k_tok_base = warp_k * Int32(32)

        mbar_phase = Int32(0)
        sc_arr = cute.make_rmem_tensor((16,), Float32)
        acc_arr = cute.make_rmem_tensor((16,), Float32)

        while rem_mask != Uint32(0):
            first_r = ctz_u32(rem_mask)
            cur_seq = ld_shared_i32(sSeq_addr + first_r * Int32(4))
            lane_live = ld_shared_i32(sLive_addr + lane * Int32(4))
            lane_seq = ld_shared_i32(sSeq_addr + lane * Int32(4))
            in_rem = ((rem_mask >> Uint32(lane)) & Uint32(1)) != Uint32(0)
            in_cur = Int32(1) if (in_rem and lane_seq == cur_seq) else Int32(0)
            seq_mask = ballot_sync(in_cur)
            max_live_seq = lane_live if in_cur != Int32(0) else Int32(0)
            for sh in cutlass.range_constexpr(5):
                other_live = Int32(cute.arch.shuffle_sync_bfly(max_live_seq, offset=1 << sh))
                max_live_seq = cutlass.max(max_live_seq, other_live)
            valid_k = cutlass.min(cutlass.min(max_live_seq - token_k0, extent - local_k0), Int32(self.PREFILL_BK))

            cp_async4_shared_global_pred(
                sQ0_addr + cp_q_s0, cp_q_g0, Int32(1) if cp_q_rem > Int32(0) else Int32(0),
            )
            cp_async4_shared_global_pred(
                sQ0_addr + cp_q_s0 + Int32(2048),
                cp_q_g0 + Int64(16 * 16384),
                Int32(1) if cp_q_rem > Int32(16) else Int32(0),
            )
            cute.arch.cp_async_commit_group()

            pg = Int64(pages[Int64(cur_seq) * Int64(table_stride) + Int64(token_k0 // Int32(PAGE))])
            src_base = cache_base_ptr + (pg * Int64(PAGE) + Int64(token_k0 & Int32(PAGE - 1))) * Int64(132)
            use_tma = ((src_base & Int64(15)) == Int64(0)) and ((valid_k & Int32(3)) == Int32(0))
            if use_tma:
                if tid == Int32(0):
                    tx = valid_k * Int32(132)
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, tx)
                    cp_async_bulk_g2s_mbar(sKraw_addr, src_base, tx, mbar_addr)
                cute.arch.mbarrier_wait(mbar_ptr, phase=mbar_phase)
                mbar_phase = mbar_phase ^ Int32(1)
            else:
                total_u32 = valid_k * Int32(33)
                idx_u = tid
                while idx_u < total_u32:
                    st_shared_u32(sKraw_addr + idx_u * Int32(4), ld_global_nc_u32(src_base + Int64(idx_u) * Int64(4)))
                    idx_u = idx_u + Int32(256)
            cute.arch.sync_threads()

            # Disjoint conflict-free K repack (128 tokens x 8 chunks = 1024 chunks -> 4/thread)
            for it in cutlass.range_constexpr(4):
                c_idx = tid + Int32(it * 256)
                rp_tok = c_idx >> Int32(3)
                rp_ch = c_idx & Int32(7)
                dst_addr = sK_addr + rp_tok * Int32(128) + (rp_ch ^ (rp_tok & Int32(7))) * Int32(16)
                if rp_tok < valid_k:
                    raw_addr = sKraw_addr + rp_tok * Int32(132) + rp_ch * Int32(16)
                    w0 = ld_shared_u32(raw_addr + Int32(0))
                    w1 = ld_shared_u32(raw_addr + Int32(4))
                    w2 = ld_shared_u32(raw_addr + Int32(8))
                    w3 = ld_shared_u32(raw_addr + Int32(12))
                    p0, p1, p2, p3 = _perm_pack_e4m3x16_to_ldmatrix(w0, w1, w2, w3)
                    st_shared_v4_u32(dst_addr, p0, p1, p2, p3)
                else:
                    z = Uint32(0)
                    st_shared_v4_u32(dst_addr, z, z, z, z)
            if tid < Int32(self.PREFILL_BK):
                sc_v = ld_shared_f32(sKraw_addr + tid * Int32(132) + Int32(128)) if tid < valid_k else Float32(0.0)
                st_shared_f32(sScales_addr + tid * Int32(4), sc_v)

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            for idx_a in cutlass.range_constexpr(16):
                acc_arr[idx_a] = Float32(0.0)
            row0_in_seq = ((seq_mask >> Uint32(row0_loc)) & Uint32(1)) != Uint32(0)
            row1_in_seq = ((seq_mask >> Uint32(row1_loc)) & Uint32(1)) != Uint32(0)
            row0_abs = r_base + row0_loc
            row1_abs = r_base + row1_loc
            w_base_ptr = Int64(weights.toint())

            for h in cutlass.range(64, unroll=1):
                sQ_cur = sQ0_addr if (h & Int32(1)) == Int32(0) else sBuf1_addr
                sQ_nxt = sBuf1_addr if (h & Int32(1)) == Int32(0) else sQ0_addr
                h_nxt = h + Int32(1)
                if h_nxt < Int32(64):
                    h_off = Int64(h_nxt) * Int64(256)
                    cp_async4_shared_global_pred(
                        sQ_nxt + cp_q_s0, cp_q_g0 + h_off, Int32(1) if cp_q_rem > Int32(0) else Int32(0),
                    )
                    cp_async4_shared_global_pred(
                        sQ_nxt + cp_q_s0 + Int32(2048),
                        cp_q_g0 + Int64(16 * 16384) + h_off,
                        Int32(1) if cp_q_rem > Int32(16) else Int32(0),
                    )
                    cute.arch.cp_async_commit_group()

                self._score_half_mma(
                    sQ_cur, sK_addr, qr_smem, a_half, qr_xor,
                    k_tok_base, k_r, k_m, sc_arr, k_half_off=0, init_zero=True,
                )
                self._score_half_mma(
                    sQ_cur + Int32(4096), sK_addr, qr_smem, a_half, qr_xor,
                    k_tok_base, k_r, k_m, sc_arr, k_half_off=4, init_zero=False,
                )
                w0_val = ld_global_nc_f32(w_base_ptr + (Int64(row0_abs) * Int64(64) + Int64(h)) * Int64(4)) if row0_in_seq else Float32(0.0)
                w1_val = ld_global_nc_f32(w_base_ptr + (Int64(row1_abs) * Int64(64) + Int64(h)) * Int64(4)) if row1_in_seq else Float32(0.0)
                for nt in cutlass.range_constexpr(4):
                    bi: cutlass.Constexpr = nt * 4
                    acc_arr[bi + 0] = acc_arr[bi + 0] + fmax_f32(sc_arr[bi + 0], Float32(0.0)) * w0_val
                    acc_arr[bi + 1] = acc_arr[bi + 1] + fmax_f32(sc_arr[bi + 1], Float32(0.0)) * w0_val
                    acc_arr[bi + 2] = acc_arr[bi + 2] + fmax_f32(sc_arr[bi + 2], Float32(0.0)) * w1_val
                    acc_arr[bi + 3] = acc_arr[bi + 3] + fmax_f32(sc_arr[bi + 3], Float32(0.0)) * w1_val

                if h_nxt < Int32(64):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

            # Multiply scales & store logits for rows in seq_mask
            logits_base_ptr = Int64(logits.toint())
            live0 = ld_shared_i32(sLive_addr + row0_loc * Int32(4)) if row0_in_seq else Int32(0)
            live1 = ld_shared_i32(sLive_addr + row1_loc * Int32(4)) if row1_in_seq else Int32(0)
            lim0 = cutlass.min(live0 - token_k0, extent - local_k0) if row0_in_seq else Int32(0)
            lim1 = cutlass.min(live1 - token_k0, extent - local_k0) if row1_in_seq else Int32(0)
            for nt in cutlass.range_constexpr(4):
                k0_loc = k_tok_base + Int32(nt * 8) + ltid * Int32(2)
                k1_loc = k0_loc + Int32(1)
                sc0 = ld_shared_f32(sScales_addr + k0_loc * Int32(4))
                sc1 = ld_shared_f32(sScales_addr + k1_loc * Int32(4))
                bi: cutlass.Constexpr = nt * 4
                if k1_loc < lim0:
                    st_global_v2_f32(
                        logits_base_ptr + (Int64(row0_abs) * Int64(SELECT_CHUNK) + Int64(local_k0 + k0_loc)) * Int64(4),
                        acc_arr[bi + 0] * sc0,
                        acc_arr[bi + 1] * sc1,
                    )
                elif k0_loc < lim0:
                    st_global_f32(
                        logits_base_ptr + (Int64(row0_abs) * Int64(SELECT_CHUNK) + Int64(local_k0 + k0_loc)) * Int64(4),
                        acc_arr[bi + 0] * sc0,
                    )
                if k1_loc < lim1:
                    st_global_v2_f32(
                        logits_base_ptr + (Int64(row1_abs) * Int64(SELECT_CHUNK) + Int64(local_k0 + k0_loc)) * Int64(4),
                        acc_arr[bi + 2] * sc0,
                        acc_arr[bi + 3] * sc1,
                    )
                elif k0_loc < lim1:
                    st_global_f32(
                        logits_base_ptr + (Int64(row1_abs) * Int64(SELECT_CHUNK) + Int64(local_k0 + k0_loc)) * Int64(4),
                        acc_arr[bi + 2] * sc0,
                    )

            rem_mask = rem_mask ^ seq_mask
            if rem_mask != Uint32(0):
                cute.arch.sync_threads()

    @cute.kernel
    def union(self, positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
              indices: cute.Pointer, selected: cute.Pointer, lengths: cute.Pointer, table_stride: Int32):
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        length = Int32(positions[row]) + Int32(1)
        count = cutlass.min(length, Int32(UNION))
        seq = Int32(sequence_ids[row])
        if tid == Int32(0):
            lengths[row] = count
        for j in cutlass.range_constexpr(9):
            d = tid + Int32(256 * j)
            if d < Int32(UNION):
                slot = Int32(-1)
                if d < count:
                    token = d
                    if length > Int32(UNION):
                        if d < Int32(TOPK):
                            token = Int32(indices[row * Int64(TOPK) + Int64(d)])
                        else:
                            token = length - Int32(WINDOW) + d - Int32(TOPK)
                    slot = Int32(_physical(pages, seq, table_stride, token))
                selected[row * Int64(UNION) + Int64(d)] = slot


@cute.jit
def _io_gather_mla_chunk(
    cache_base: Int64,
    slot: Int32,
    kv_dst_addr: Int32,
    tok_mask_addr: Int32,
    full_mbar_ptr,
    io_lane: Int32,
    *,
    record_bytes: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
):
    """Gather one 32-key sparse/window MLA union chunk into SMEM via TMA bulk async."""
    full_mbar_addr = shared_ptr_to_u32(full_mbar_ptr)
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
    """SM120/SM121 Tensor Core ERNIE 5.5 Flash MLA-DSA kernel with deterministic split-K.

    Round 3 warp-specialized 9-warp (`hpb=16, n_wg=1, bi=32`) TMA + Q-in-SMEM kernel
    with 8-warp symmetric softmax/sm_p, 4-op exact FP16-MMA i8 dequantization, lockless
    non-blocking consumer mbarrier arrival, SMEM-coalesced 128-bit output/partial stores,
    and warp-parallel :class:`Ernie55SplitMerge` reduction.
    """

    def __init__(
        self,
        layout,
        *,
        max_splits: int = DEFAULT_MLA_MAX_SPLITS,
        split_chunk: int = DEFAULT_MLA_SPLIT_CHUNK,
        partial_fmt: str = DEFAULT_MLA_PARTIAL_FMT,
    ):
        self.layout = layout
        self.content_fmt = layout.content_fmt
        self.rope_fmt = layout.rope_fmt
        self.record_bytes = int(layout.record_bytes)
        self.is_fp8 = (self.content_fmt == "fp8")
        self.is_i8 = (self.content_fmt == "i8")
        self.is_int_kv = (self.content_fmt in ("i8", "i4"))
        self.is_bf16 = (self.content_fmt == "bf16")
        self.hpb = 16
        self.n_wg = 1
        self.bi = 32
        self.stages = 2 if self.is_bf16 else 3
        self.max_splits = int(max_splits)
        self.split_chunk = int(split_chunk)
        self.partial_fmt = str(partial_fmt)
        if self.partial_fmt not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"unsupported partial_fmt={partial_fmt!r}")
        if self.max_splits > 1 and self.split_chunk < self.bi:
            raise ValueError(f"split_chunk ({self.split_chunk}) must be >= bi ({self.bi})")
        self.kv_smem_stride = 1168 if self.is_bf16 else self.record_bytes
        self.head_tiles = HEADS // self.hpb
        self.math_warps = 8
        self.math_threads = 256
        self.num_threads = 288
        self.sm_p_copies = 4 if self.is_fp8 else (8 if self.is_i8 else 1)
        self.sm_p_group_elems = self.hpb * self.bi
        self.sm_p_group_bytes = self.sm_p_group_elems * 2
        self.sm_p_wg_bytes = self.sm_p_copies * self.sm_p_group_bytes
        self.qk_part_elems_per_lane = 2
        self.qk_part_wg_bytes = 2 * 4 * 32 * self.qk_part_elems_per_lane * 4
        self.sm_p_wg_stride = self.sm_p_wg_bytes
        self.reduce_wg_bytes = 4 * self.hpb * 2 * 4
        self.acc_elems = 32
        self.q_nope_smem_elems = self.hpb * 512
        self.q_rope_smem_elems = self.hpb * 64

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, self.stages * self.bi * self.kv_smem_stride], 128],
            "q_nope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.q_nope_smem_elems], 128],
            "q_rope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.q_rope_smem_elems], 128],
            "sm_p": cute.struct.Align[cute.struct.MemRange[BFloat16, self.sm_p_wg_bytes // 2], 128],
            "qk_part": cute.struct.Align[cute.struct.MemRange[Float32, self.qk_part_wg_bytes // 4], 16],
            "reduce": cute.struct.Align[cute.struct.MemRange[Float32, 4 * self.hpb * 2], 16],
            "q_scale": cute.struct.Align[cute.struct.MemRange[Float32, self.hpb], 16],
            "tok_mask": cute.struct.Align[cute.struct.MemRange[Uint32, max(4, self.stages)], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 2 * self.stages], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        cache: cute.Pointer,
        selected: cute.Pointer,
        lengths: cute.Pointer,
        sink: cute.Pointer,
        latent: cute.Pointer,
        lse: cute.Pointer,
        acc_part: cute.Pointer,
        lse_part: cute.Pointer,
        rows: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
    ):
        grid_splits = (
            compute_device_max_splits(device_sm_count, max_splits=self.max_splits)
            if cutlass.const_expr(self.max_splits > 1)
            else Int32(1)
        )
        grid_dims = (self.head_tiles, grid_splits, rows)
        self.kernel(
            query, cache, selected, lengths, sink, latent, lse, acc_part, lse_part, device_sm_count
        ).launch(
            grid=grid_dims,
            block=(self.num_threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _stage_q_smem(
        self,
        q_gmem_base: Int64,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        q_scale_addr: Int32,
        tid: Int32,
    ):
        """Cooperative XOR-swizzled Q staging into SMEM (512 NoPE + 64 RoPE)."""
        if cutlass.const_expr(self.is_i8):
            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            for h_iter in cutlass.range_constexpr(2):
                h_loc = warp + Int32(h_iter * 8)
                h_xor = h_loc & Int32(7)
                row_q_ptr = q_gmem_base + Int64(h_loc) * Int64(576 * 2)
                u0_0, u0_1, u0_2, u0_3 = ld_global_nc_v4_u32(row_q_ptr + Int64(lane * 16))
                u1_0, u1_1, u1_2, u1_3 = ld_global_nc_v4_u32(row_q_ptr + Int64((lane + Int32(32)) * 16))
                f0, f1 = _bf16_lo(u0_0), _bf16_hi(u0_0)
                f2, f3 = _bf16_lo(u0_1), _bf16_hi(u0_1)
                f4, f5 = _bf16_lo(u0_2), _bf16_hi(u0_2)
                f6, f7 = _bf16_lo(u0_3), _bf16_hi(u0_3)
                g0, g1 = _bf16_lo(u1_0), _bf16_hi(u1_0)
                g2, g3 = _bf16_lo(u1_1), _bf16_hi(u1_1)
                g4, g5 = _bf16_lo(u1_2), _bf16_hi(u1_2)
                g6, g7 = _bf16_lo(u1_3), _bf16_hi(u1_3)
                amax = fmax_f32(
                    fmax_f32(fmax_f32(fabs_f32(f0), fabs_f32(f1)), fmax_f32(fabs_f32(f2), fabs_f32(f3))),
                    fmax_f32(fmax_f32(fabs_f32(f4), fabs_f32(f5)), fmax_f32(fabs_f32(f6), fabs_f32(f7))),
                )
                amax = fmax_f32(
                    amax,
                    fmax_f32(
                        fmax_f32(fmax_f32(fabs_f32(g0), fabs_f32(g1)), fmax_f32(fabs_f32(g2), fabs_f32(g3))),
                        fmax_f32(fmax_f32(fabs_f32(g4), fabs_f32(g5)), fmax_f32(fabs_f32(g6), fabs_f32(g7))),
                    ),
                )
                for shift in cutlass.range_constexpr(5):
                    amax = fmax_f32(amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)))
                has_nz = amax > Float32(1.0e-35)
                inv_s = div_full_f32(Float32(16.0), amax) if has_nz else Float32(0.0)
                q_s = (amax * Float32(1.0 / 16.0)) if has_nz else Float32(0.0)
                if lane == Int32(0):
                    st_shared_f32(q_scale_addr + h_loc * Int32(4), q_s)
                for seg_i in cutlass.range_constexpr(2):
                    v_loc = lane + Int32(seg_i * 32)
                    grp = v_loc >> Int32(3)
                    in_grp = v_loc & Int32(7)
                    l = in_grp >> Int32(1)
                    seg = in_grp & Int32(1)
                    ch0 = seg * Int32(4)
                    row_base = q_nope_addr + (grp * Int32(self.hpb) + h_loc) * Int32(128)
                    if cutlass.const_expr(seg_i == 0):
                        h0 = pack_f32x2_to_half2(f0 * inv_s, f1 * inv_s)
                        h1 = pack_f32x2_to_half2(f2 * inv_s, f3 * inv_s)
                        h2 = pack_f32x2_to_half2(f4 * inv_s, f5 * inv_s)
                        h3 = pack_f32x2_to_half2(f6 * inv_s, f7 * inv_s)
                    else:
                        h0 = pack_f32x2_to_half2(g0 * inv_s, g1 * inv_s)
                        h1 = pack_f32x2_to_half2(g2 * inv_s, g3 * inv_s)
                        h2 = pack_f32x2_to_half2(g4 * inv_s, g5 * inv_s)
                        h3 = pack_f32x2_to_half2(g6 * inv_s, g7 * inv_s)
                    st_shared_u32(row_base + ((ch0 + Int32(0)) ^ h_xor) * Int32(16) + l * Int32(4), h0)
                    st_shared_u32(row_base + ((ch0 + Int32(1)) ^ h_xor) * Int32(16) + l * Int32(4), h1)
                    st_shared_u32(row_base + ((ch0 + Int32(2)) ^ h_xor) * Int32(16) + l * Int32(4), h2)
                    st_shared_u32(row_base + ((ch0 + Int32(3)) ^ h_xor) * Int32(16) + l * Int32(4), h3)
        else:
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

    @cute.jit
    def _compute_chunk_mma(
        self,
        kv_buf: Int32,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        q_scale_addr: Int32,
        sm_p_wg_addr: Int32,
        qk_part_wg_addr: Int32,
        reduce_wg_addr: Int32,
        tok_mask_base_addr: Int32,
        sm_scale_log2: Float32,
        warp_id: Int32,
        lane: Int32,
        gid: Int32,
        ltid: Int32,
        slot: Int32,
        a_row: Int32,
        a_half: Int32,
        h_xor: Int32,
        acc_frag,
        gmax0: Float32,
        gsum0: Float32,
        gmax1: Float32,
        gsum1: Float32,
    ):
        qk_half = warp_id >> Int32(2)
        qk_sub_warp = warp_id & Int32(3)
        warp_first_cand = qk_sub_warp * Int32(8)
        cand_row_addr = kv_buf + (warp_first_cand + gid) * Int32(self.kv_smem_stride)
        c0 = warp_first_cand + ltid * Int32(2)
        c1 = c0 + Int32(1)
        qk_part_off = (qk_sub_warp * Int32(32) + lane) * Int32(self.qk_part_elems_per_lane * 4)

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
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                        t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                sc_off = Int32(512) + blk * Int32(4)
                ks0 = ld_shared_f32(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_off)
                ks1 = ld_shared_f32(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_off)
                qk0 = qk0 + t0 * ks0
                qk1 = qk1 + t1 * ks1
                qk2 = qk2 + t2 * ks0
                qk3 = qk3 + t3 * ks1
        elif cutlass.const_expr(self.is_i8):
            grp_start = qk_half * Int32(4)
            zp_word = ld_shared_u32(cand_row_addr + Int32(self.layout.latent_zps_offset) + qk_half * Int32(4))
            sc_off = Int32(self.layout.latent_scales_offset) + qk_half * Int32(8)
            sc0_lo, sc0_hi = ld_shared_v2_u32(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_off)
            sc1_lo, sc1_hi = ld_shared_v2_u32(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_off)
            sc0_words = (sc0_lo, sc0_hi)
            sc1_words = (sc1_lo, sc1_hi)
            for grp_i in cutlass.range_constexpr(4):
                grp = grp_start + Int32(grp_i)
                t0 = Float32(0.0)
                t1 = Float32(0.0)
                t2 = Float32(0.0)
                t3 = Float32(0.0)
                q_row_base = q_nope_addr + (grp * Int32(self.hpb) + a_row) * Int32(128)
                neg_g = u8_zp_word_to_neg_half2(zp_word, grp_i)
                kb = cand_row_addr + grp * Int32(64) + ltid * Int32(16)
                u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                ks_words = (u0, u1, u2, u3)
                for ks in cutlass.range_constexpr(4):
                    b0, b1 = u8x4_to_half2x2(ks_words[ks], neg_g, neg_g)
                    swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                    t0, t1, t2, t3 = f16_mma_m16n8k16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                sw_i: cutlass.Constexpr = grp_i // 2
                sw_sh: cutlass.Constexpr = (grp_i % 2) * 16
                ks0 = cvt_f16_bits_to_f32((sc0_words[sw_i] >> Uint32(sw_sh)) & Uint32(0xFFFF))
                ks1 = cvt_f16_bits_to_f32((sc1_words[sw_i] >> Uint32(sw_sh)) & Uint32(0xFFFF))
                qk0 = qk0 + t0 * ks0
                qk1 = qk1 + t1 * ks1
                qk2 = qk2 + t2 * ks0
                qk3 = qk3 + t3 * ks1
            qs0 = ld_shared_f32(q_scale_addr + gid * Int32(4))
            qs1 = ld_shared_f32(q_scale_addr + (gid + Int32(8)) * Int32(4))
            qk0 = qk0 * qs0
            qk1 = qk1 * qs0
            qk2 = qk2 * qs1
            qk3 = qk3 * qs1
        elif cutlass.const_expr(self.is_int_kv):
            grp_start = qk_half * Int32(4)
            for grp_i in cutlass.range_constexpr(4):
                grp = grp_start + Int32(grp_i)
                t0 = Float32(0.0)
                t1 = Float32(0.0)
                t2 = Float32(0.0)
                t3 = Float32(0.0)
                q_row_base = q_nope_addr + (grp * Int32(self.hpb) + a_row) * Int32(128)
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
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                    t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(
                        t0, t1, t2, t3, a0, a1, a2, a3, bs[ks * 2], bs[ks * 2 + 1]
                    )
                sc_off = Int32(self.layout.latent_scales_offset) + grp * Int32(2)
                ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_off))
                ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_off))
                qk0 = qk0 + t0 * ks0
                qk1 = qk1 + t1 * ks1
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
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                    qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)
            else:
                for ks in cutlass.range_constexpr(4):
                    rb0 = ld_shared_u32(rope_row_addr + Int32(ks * 32) + ltid * Int32(4))
                    rb1 = ld_shared_u32(rope_row_addr + Int32(ks * 32 + 16) + ltid * Int32(4))
                    swiz_rc = (Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                    qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)
            st_shared_v2_f32(qk_part_wg_addr + Int32(1024) + qk_part_off, qk0, qk1)
        else:
            st_shared_v2_f32(qk_part_wg_addr + qk_part_off, qk2, qk3)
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
        paw = pa * wr_r
        pbw = pb * wr_r
        if cutlass.const_expr(self.is_fp8):
            sc0_0, sc0_1, sc0_2, sc0_3 = ld_shared_v4_f32(kv_buf + c0 * Int32(self.kv_smem_stride) + Int32(512))
            sc1_0, sc1_1, sc1_2, sc1_3 = ld_shared_v4_f32(kv_buf + c1 * Int32(self.kv_smem_stride) + Int32(512))
            scs0 = (sc0_0, sc0_1, sc0_2, sc0_3)
            scs1 = (sc1_0, sc1_1, sc1_2, sc1_3)
            for g in cutlass.range_constexpr(4):
                g_off: cutlass.Constexpr = g * self.sm_p_group_bytes
                st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_write_off, pack_f32x2_to_bfloat2(paw * scs0[g], pbw * scs1[g]))
        elif cutlass.const_expr(self.is_i8):
            sc_base = Int32(self.layout.latent_scales_offset)
            u0_0, u0_1, u0_2, u0_3 = ld_shared_v4_u32(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_base)
            u1_0, u1_1, u1_2, u1_3 = ld_shared_v4_u32(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_base)
            w0_tup = (u0_0, u0_1, u0_2, u0_3)
            w1_tup = (u1_0, u1_1, u1_2, u1_3)
            pab_h2 = pack_f32x2_to_half2(paw, pbw)
            for p2g in cutlass.range_constexpr(4):
                g_lo_off: cutlass.Constexpr = (p2g * 2) * self.sm_p_group_bytes
                g_hi_off: cutlass.Constexpr = (p2g * 2 + 1) * self.sm_p_group_bytes
                st_shared_u32(
                    sm_p_wg_addr + Int32(g_lo_off) + p_write_off,
                    pack_two_f16_scaled_to_half2(pab_h2, w0_tup[p2g], w1_tup[p2g], 0),
                )
                st_shared_u32(
                    sm_p_wg_addr + Int32(g_hi_off) + p_write_off,
                    pack_two_f16_scaled_to_half2(pab_h2, w0_tup[p2g], w1_tup[p2g], 1),
                )
        else:
            st_shared_u32(sm_p_wg_addr + p_write_off, pack_f32x2_to_bfloat2(paw, pbw))
        cute.arch.barrier(barrier_id=3, number_of_threads=256)

        l16 = lane & Int32(15)
        v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
        v_grp_bytes: cutlass.Constexpr = 32 if self.content_fmt == "i4" else 64
        vbase = kv_buf + v_perm_row * Int32(self.kv_smem_stride) + warp_id * Int32(v_grp_bytes)
        sm_p_g_addr = (
            sm_p_wg_addr + (warp_id >> Int32(1)) * Int32(self.sm_p_group_bytes)
            if cutlass.const_expr(self.is_fp8)
            else (
                sm_p_wg_addr + warp_id * Int32(self.sm_p_group_bytes)
                if cutlass.const_expr(self.is_i8)
                else sm_p_wg_addr
            )
        )
        p_rd_xor = (a_row >> Int32(1)) & Int32(3)
        matrix = lane >> Int32(3)
        matrix_row = lane & Int32(7)

        for ks in cutlass.range(2, unroll=1):
            swiz_c = (ks * Int32(2) + a_half) ^ p_rd_xor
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
                z_off = Int32(self.layout.latent_zps_offset) + warp_id
                z0 = ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off)
                z1 = ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off)
                z2 = ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off)
                z3 = ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off)
                neg01, neg23 = u8_zps_to_neg_half2x2(z0, z1, z2, z3)
                v_ks_base = vbase + ks * Int32(16 * self.kv_smem_stride)
                next_code = Uint32(0)
                for nt in cutlass.range_constexpr(8):
                    code = Uint32(0)
                    if cutlass.const_expr(nt % 2 == 0):
                        code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((nt // 2) * 16))
                    else:
                        code = next_code
                    vb0, vb1 = u8x4_to_half2x2(code, neg01, neg23)
                    bi_i: cutlass.Constexpr = nt * 4
                    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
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
                s_off = Int32(self.layout.latent_scales_offset) + warp_id * Int32(2)
                s0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + s_off))
                s1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + s_off))
                s2 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + s_off))
                s3 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + s_off))
                v_ks_base = vbase + ks * Int32(16 * self.kv_smem_stride)
                z_off = Int32(self.layout.latent_zps_offset) + (warp_id >> Int32(1))
                z_shift = Uint32((warp_id & Int32(1)) * Int32(4))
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
                v_row_base = kv_buf + krow * Int32(self.kv_smem_stride) + warp_id * Int32(128)
                for pair in cutlass.range_constexpr(4):
                    col_off = Int32(pair * 32) + (matrix >> Int32(1)) * Int32(16)
                    b0, b1, b2, b3 = ldmatrix_m8n8x4_trans_b16(v_row_base + col_off)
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
        return gmax0, gsum0, gmax1, gsum1

    @cute.jit
    def _run_wg_loop(
        self,
        wg_chunks: Int32,
        kv_base_addr: Int32,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        q_scale_addr: Int32,
        sm_p_wg_addr: Int32,
        qk_part_wg_addr: Int32,
        reduce_wg_addr: Int32,
        tok_mask_base_addr: Int32,
        mbar_base,
        sm_scale_log2: Float32,
        warp_id: Int32,
        tid: Int32,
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
        kv_stage_bytes = Int32(self.bi * self.kv_smem_stride)

        slot = Int32(0)
        phase = Int32(0)
        for _it in cutlass.range(wg_chunks, unroll=1):
            cute.arch.mbarrier_wait(mbar_base + slot, phase=phase)
            kv_buf = kv_base_addr + slot * kv_stage_bytes
            gmax0, gsum0, gmax1, gsum1 = self._compute_chunk_mma(
                kv_buf, q_nope_addr, q_rope_addr, q_scale_addr,
                sm_p_wg_addr, qk_part_wg_addr, reduce_wg_addr, tok_mask_base_addr,
                sm_scale_log2, warp_id, lane, gid, ltid, slot,
                a_row, a_half, h_xor, acc_frag, gmax0, gsum0, gmax1, gsum1,
            )
            cute.arch.mbarrier_arrive(mbar_base + Int32(self.stages) + slot)
            slot = slot + Int32(1)
            if slot == Int32(self.stages):
                slot = Int32(0)
                phase = phase ^ Int32(1)
        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
        return gmax0, gsum0, gmax1, gsum1

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        cache: cute.Pointer,
        selected: cute.Pointer,
        lengths: cute.Pointer,
        sink: cute.Pointer,
        latent: cute.Pointer,
        lse: cute.Pointer,
        acc_part: cute.Pointer,
        lse_part: cute.Pointer,
        device_sm_count: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        head_tile = Int32(cute.arch.block_idx()[0])
        split_idx = Int32(cute.arch.block_idx()[1])
        query_row = Int32(cute.arch.block_idx()[2])
        head_base = head_tile * Int32(self.hpb)
        row64 = Int64(query_row)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())

        length = Int32(lengths[row64])
        if length <= Int32(0):
            if split_idx == Int32(0):
                write_empty_row_and_exit(
                    latent, lse, sink, query_row, head_base, Int32(HEADS), tid,
                    hpb=self.hpb, dim=512, num_threads=self.num_threads,
                )
            _exit_thread()

        row_splits = (
            compute_row_splits(
                length,
                device_sm_count,
                max_splits=self.max_splits,
                split_chunk=self.split_chunk,
            )
            if cutlass.const_expr(self.max_splits > 1)
            else Int32(1)
        )
        if split_idx >= row_splits:
            _exit_thread()

        active_chunks = (length + Int32(self.bi - 1)) // Int32(self.bi)
        chunk_begin, chunk_count = split_chunk_range(active_chunks, row_splits, split_idx)
        if chunk_count <= Int32(0):
            _exit_thread()

        kv_base_addr = shared_ptr_to_u32(st.kv.data_ptr())
        q_nope_addr = shared_ptr_to_u32(st.q_nope.data_ptr())
        q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
        q_scale_addr = shared_ptr_to_u32(st.q_scale.data_ptr())
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        qk_part_addr = shared_ptr_to_u32(st.qk_part.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        tok_mask_base_addr = shared_ptr_to_u32(st.tok_mask.data_ptr())
        mbar_base = st.mbar.data_ptr()

        if tid == Int32(0):
            for mb_i in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_base + Int32(mb_i), Int32(33))
                cute.arch.mbarrier_init(mbar_base + Int32(self.stages + mb_i), Int32(self.math_threads))
            fence_mbarrier_init_release_cluster()
        cute.arch.barrier()

        kv_stage_bytes = Int32(self.bi * self.kv_smem_stride)
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        q_gmem_base = Int64(query.toint()) + (row64 * Int64(HEADS) + Int64(head_base)) * Int64(576 * 2)

        if warp_id == Int32(self.math_warps):
            cache_base = Int64(cache.toint())
            prod_slot = Int32(0)
            prod_phase = Int32(1)
            next_tok = chunk_begin * Int32(self.bi) + lane
            next_slot = Int32(-1)
            if chunk_count > Int32(0) and next_tok < length:
                next_slot = Int32(selected[row64 * Int64(UNION) + Int64(next_tok)])
            for local_chunk in cutlass.range(chunk_count, unroll=1):
                slot_cur = next_slot
                nxt_tok = (chunk_begin + Int32(local_chunk) + Int32(1)) * Int32(self.bi) + lane
                if (Int32(local_chunk) + Int32(1)) < chunk_count and nxt_tok < length:
                    next_slot = Int32(selected[row64 * Int64(UNION) + Int64(nxt_tok)])
                else:
                    next_slot = Int32(-1)
                cute.arch.mbarrier_wait(mbar_base + Int32(self.stages) + prod_slot, phase=prod_phase)
                _io_gather_mla_chunk(
                    cache_base, slot_cur,
                    kv_base_addr + prod_slot * kv_stage_bytes,
                    tok_mask_base_addr + prod_slot * Int32(4),
                    mbar_base + prod_slot,
                    lane,
                    record_bytes=self.record_bytes,
                    kv_smem_stride=self.kv_smem_stride,
                )
                prod_slot = prod_slot + Int32(1)
                if prod_slot == Int32(self.stages):
                    prod_slot = Int32(0)
                    prod_phase = prod_phase ^ Int32(1)
        else:
            self._stage_q_smem(q_gmem_base, q_nope_addr, q_rope_addr, q_scale_addr, tid)
            cute.arch.barrier(barrier_id=5, number_of_threads=self.math_threads)

            acc_frag = cute.make_rmem_tensor((self.acc_elems,), Float32)
            for i in cutlass.range_constexpr(self.acc_elems):
                acc_frag[i] = Float32(0.0)
            sm_scale_log2 = Float32(256.0 ** -0.5 * _LOG2E)
            gmax0, gsum0, gmax1, gsum1 = self._run_wg_loop(
                chunk_count, kv_base_addr, q_nope_addr, q_rope_addr, q_scale_addr,
                sm_p_addr, qk_part_addr, reduce_addr, tok_mask_base_addr,
                mbar_base, sm_scale_log2, warp_id, tid, lane, gid, ltid, acc_frag,
            )
            self._write_final_or_partial(
                latent, lse, sink, acc_part, lse_part,
                kv_base_addr, row64, head_base, split_idx, row_splits,
                warp_id, lane, gid, ltid, acc_frag, gmax0, gsum0, gmax1, gsum1,
            )

    @cute.jit
    def _write_final_or_partial(
        self,
        latent: cute.Pointer,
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
            out_row_base = Int64(latent.toint()) + (row64 * Int64(HEADS) + Int64(head_base)) * Int64(512 * 2)
            alpha_s0, inv0, lse0 = finalize_with_sink_log2(gmax0, gsum0, Float32(sink[head_base + gid]))
            alpha_s1, inv1, lse1 = finalize_with_sink_log2(gmax1, gsum1, Float32(sink[head_base + gid + Int32(8)]))
            scale0 = alpha_s0 * inv0
            scale1 = alpha_s1 * inv1

            if cutlass.const_expr(self.content_fmt == "i4"):
                for p_idx in cutlass.range_constexpr(4):
                    ev: cutlass.Constexpr = (p_idx * 2) * 4
                    od: cutlass.Constexpr = (p_idx * 2 + 1) * 4
                    swiz_c = (w_in_wg * Int32(8) + Int32(p_idx * 2) + (ltid >> Int32(1))) ^ h_xor0
                    off_a = swiz_c * Int32(16) + (ltid & Int32(1)) * Int32(8)
                    st_shared_u32(sm_h0 + off_a, pack_f32x2_to_bfloat2(acc_frag[ev + 0] * scale0, acc_frag[od + 0] * scale0))
                    st_shared_u32(sm_h0 + off_a + Int32(4), pack_f32x2_to_bfloat2(acc_frag[ev + 1] * scale0, acc_frag[od + 1] * scale0))
                    st_shared_u32(sm_h1 + off_a, pack_f32x2_to_bfloat2(acc_frag[ev + 2] * scale1, acc_frag[od + 2] * scale1))
                    st_shared_u32(sm_h1 + off_a + Int32(4), pack_f32x2_to_bfloat2(acc_frag[ev + 3] * scale1, acc_frag[od + 3] * scale1))
            else:
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = nt * 4
                    swiz_c = (w_in_wg * Int32(8) + Int32(nt)) ^ h_xor0
                    c_off = swiz_c * Int32(16) + ltid * Int32(4)
                    st_shared_u32(sm_h0 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 0] * scale0, acc_frag[bi_i + 1] * scale0))
                    st_shared_u32(sm_h1 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 2] * scale1, acc_frag[bi_i + 3] * scale1))

            if w_in_wg == Int32(0) and ltid == Int32(0):
                lse_row_base = row64 * Int64(HEADS) + Int64(head_base)
                lse[lse_row_base + Int64(gid)] = lse0
                lse[lse_row_base + Int64(gid + Int32(8))] = lse1

            coalesced_emit_16x512_u16_from_smem(kv_base_addr, out_row_base, Int64(512 * 2), w_in_wg, lane)
        else:
            elem_bytes: cutlass.Constexpr = 4 if self.partial_fmt == "fp32" else 2
            part_base = Int64(acc_part.toint())
            if cutlass.const_expr(self.partial_fmt == "fp32"):
                part_off0 = ((row64 * Int64(HEADS) + Int64(head_base + gid)) * Int64(self.max_splits) + Int64(split_idx)) * Int64(512 * 4)
                part_off1 = ((row64 * Int64(HEADS) + Int64(head_base + gid + Int32(8))) * Int64(self.max_splits) + Int64(split_idx)) * Int64(512 * 4)
                if cutlass.const_expr(self.content_fmt == "i4"):
                    for p_idx in cutlass.range_constexpr(4):
                        d0 = w_in_wg * Int32(64) + Int32(p_idx * 16) + ltid * Int32(4)
                        ev: cutlass.Constexpr = (p_idx * 2) * 4
                        od: cutlass.Constexpr = (p_idx * 2 + 1) * 4
                        st_global_v2_f32(part_base + part_off0 + Int64(d0 * 4), acc_frag[ev + 0], acc_frag[od + 0])
                        st_global_v2_f32(part_base + part_off0 + Int64((d0 + Int32(2)) * 4), acc_frag[ev + 1], acc_frag[od + 1])
                        st_global_v2_f32(part_base + part_off1 + Int64(d0 * 4), acc_frag[ev + 2], acc_frag[od + 2])
                        st_global_v2_f32(part_base + part_off1 + Int64((d0 + Int32(2)) * 4), acc_frag[ev + 3], acc_frag[od + 3])
                else:
                    for nt in cutlass.range_constexpr(8):
                        d0 = w_in_wg * Int32(64) + Int32(nt * 8) + ltid * Int32(2)
                        bi_i: cutlass.Constexpr = nt * 4
                        st_global_v2_f32(part_base + part_off0 + Int64(d0 * 4), acc_frag[bi_i + 0], acc_frag[bi_i + 1])
                        st_global_v2_f32(part_base + part_off1 + Int64(d0 * 4), acc_frag[bi_i + 2], acc_frag[bi_i + 3])
            else:
                inv_g0 = div_full_f32(Float32(1.0), gsum0) if gsum0 > Float32(0.0) else Float32(0.0)
                inv_g1 = div_full_f32(Float32(1.0), gsum1) if gsum1 > Float32(0.0) else Float32(0.0)
                if cutlass.const_expr(self.content_fmt == "i4"):
                    for p_idx in cutlass.range_constexpr(4):
                        ev: cutlass.Constexpr = (p_idx * 2) * 4
                        od: cutlass.Constexpr = (p_idx * 2 + 1) * 4
                        swiz_c = (w_in_wg * Int32(8) + Int32(p_idx * 2) + (ltid >> Int32(1))) ^ h_xor0
                        off_a = swiz_c * Int32(16) + (ltid & Int32(1)) * Int32(8)
                        if cutlass.const_expr(self.partial_fmt == "fp16"):
                            st_shared_u32(sm_h0 + off_a, pack_f32x2_to_half2(acc_frag[ev + 0] * inv_g0, acc_frag[od + 0] * inv_g0))
                            st_shared_u32(sm_h0 + off_a + Int32(4), pack_f32x2_to_half2(acc_frag[ev + 1] * inv_g0, acc_frag[od + 1] * inv_g0))
                            st_shared_u32(sm_h1 + off_a, pack_f32x2_to_half2(acc_frag[ev + 2] * inv_g1, acc_frag[od + 2] * inv_g1))
                            st_shared_u32(sm_h1 + off_a + Int32(4), pack_f32x2_to_half2(acc_frag[ev + 3] * inv_g1, acc_frag[od + 3] * inv_g1))
                        else:
                            st_shared_u32(sm_h0 + off_a, pack_f32x2_to_bfloat2(acc_frag[ev + 0] * inv_g0, acc_frag[od + 0] * inv_g0))
                            st_shared_u32(sm_h0 + off_a + Int32(4), pack_f32x2_to_bfloat2(acc_frag[ev + 1] * inv_g0, acc_frag[od + 1] * inv_g0))
                            st_shared_u32(sm_h1 + off_a, pack_f32x2_to_bfloat2(acc_frag[ev + 2] * inv_g1, acc_frag[od + 2] * inv_g1))
                            st_shared_u32(sm_h1 + off_a + Int32(4), pack_f32x2_to_bfloat2(acc_frag[ev + 3] * inv_g1, acc_frag[od + 3] * inv_g1))
                else:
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

                part_head_stride = Int64(self.max_splits * 512 * elem_bytes)
                part_head0 = (
                    part_base
                    + ((row64 * Int64(HEADS) + Int64(head_base)) * Int64(self.max_splits) + Int64(split_idx))
                    * Int64(512 * elem_bytes)
                )
                coalesced_emit_16x512_u16_from_smem(kv_base_addr, part_head0, part_head_stride, w_in_wg, lane)

            if w_in_wg == Int32(0) and ltid == Int32(0):
                lse_base = Int64(lse_part.toint())
                lse_off0 = ((row64 * Int64(HEADS) + Int64(head_base + gid)) * Int64(self.max_splits) + Int64(split_idx)) * Int64(8)
                lse_off1 = ((row64 * Int64(HEADS) + Int64(head_base + gid + Int32(8))) * Int64(self.max_splits) + Int64(split_idx)) * Int64(8)
                st_global_v2_f32(lse_base + lse_off0, gmax0, gsum0)
                st_global_v2_f32(lse_base + lse_off1, gmax1, gsum1)


class _AttentionPrefill:
    """SM120/SM121 wide-prefill MLA-DSA kernel (``rows > 64``, ``hpb=32, n_wg=2, bi=32, stages=2, splits=1``).

    Two independent 4-warp warpgroups share one KV TMA gather (halving KV/selected bandwidth vs
    ``hpb=16``) and run single-pass without ``qk_part`` scratch or split-K partial merge.
    """

    def __init__(self, layout):
        self.layout = layout
        self.content_fmt = layout.content_fmt
        self.rope_fmt = layout.rope_fmt
        self.record_bytes = int(layout.record_bytes)
        self.is_fp8 = (self.content_fmt == "fp8")
        self.is_i8 = (self.content_fmt == "i8")
        self.is_int_kv = (self.content_fmt in ("i8", "i4"))
        self.hpb = 32
        self.wg_heads = 16
        self.n_wg = 2
        self.bi = 32
        self.stages = 2
        self.kv_smem_stride = self.record_bytes
        self.head_tiles = HEADS // self.hpb
        self.math_warps = 8
        self.math_threads = 256
        self.num_threads = 288
        self.sm_p_copies = 4 if self.is_fp8 else (8 if self.is_i8 else 1)
        self.sm_p_group_elems = self.wg_heads * self.bi
        self.sm_p_group_bytes = self.sm_p_group_elems * 2
        self.sm_p_wg_bytes = self.sm_p_copies * self.sm_p_group_bytes
        self.reduce_wg_bytes = 4 * 8 * 8  # 4 warps * 8 gids * (float, float) = 256 B/wg
        self.acc_elems = 64
        self.q_nope_smem_elems = self.hpb * 512
        self.q_rope_smem_elems = self.hpb * 64

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, self.stages * self.bi * self.kv_smem_stride], 128],
            "q_nope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.q_nope_smem_elems], 128],
            "q_rope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.q_rope_smem_elems], 128],
            "sm_p": cute.struct.Align[cute.struct.MemRange[BFloat16, (self.n_wg * self.sm_p_wg_bytes) // 2], 128],
            "reduce": cute.struct.Align[cute.struct.MemRange[Float32, (self.n_wg * self.reduce_wg_bytes) // 4], 16],
            "q_scale": cute.struct.Align[cute.struct.MemRange[Float32, self.hpb], 16],
            "tok_mask": cute.struct.Align[cute.struct.MemRange[Uint32, 4], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 2 * self.stages], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        cache: cute.Pointer,
        selected: cute.Pointer,
        lengths: cute.Pointer,
        sink: cute.Pointer,
        latent: cute.Pointer,
        lse: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(query, cache, selected, lengths, sink, latent, lse).launch(
            grid=(self.head_tiles, 1, rows),
            block=(self.num_threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _stage_q_smem(
        self,
        q_gmem_base: Int64,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        q_scale_addr: Int32,
        tid: Int32,
    ):
        """Cooperative XOR-swizzled Q staging into SMEM across 32 heads (512 NoPE + 64 RoPE)."""
        if cutlass.const_expr(self.is_i8):
            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            for h_iter in cutlass.range_constexpr(4):
                h_loc = warp + Int32(h_iter * 8)
                h_xor = h_loc & Int32(7)
                row_q_ptr = q_gmem_base + Int64(h_loc) * Int64(576 * 2)
                u0_0, u0_1, u0_2, u0_3 = ld_global_nc_v4_u32(row_q_ptr + Int64(lane * 16))
                u1_0, u1_1, u1_2, u1_3 = ld_global_nc_v4_u32(row_q_ptr + Int64((lane + Int32(32)) * 16))
                f0, f1 = _bf16_lo(u0_0), _bf16_hi(u0_0)
                f2, f3 = _bf16_lo(u0_1), _bf16_hi(u0_1)
                f4, f5 = _bf16_lo(u0_2), _bf16_hi(u0_2)
                f6, f7 = _bf16_lo(u0_3), _bf16_hi(u0_3)
                g0, g1 = _bf16_lo(u1_0), _bf16_hi(u1_0)
                g2, g3 = _bf16_lo(u1_1), _bf16_hi(u1_1)
                g4, g5 = _bf16_lo(u1_2), _bf16_hi(u1_2)
                g6, g7 = _bf16_lo(u1_3), _bf16_hi(u1_3)
                amax = fmax_f32(
                    fmax_f32(fmax_f32(fabs_f32(f0), fabs_f32(f1)), fmax_f32(fabs_f32(f2), fabs_f32(f3))),
                    fmax_f32(fmax_f32(fabs_f32(f4), fabs_f32(f5)), fmax_f32(fabs_f32(f6), fabs_f32(f7))),
                )
                amax = fmax_f32(
                    amax,
                    fmax_f32(
                        fmax_f32(fmax_f32(fabs_f32(g0), fabs_f32(g1)), fmax_f32(fabs_f32(g2), fabs_f32(g3))),
                        fmax_f32(fmax_f32(fabs_f32(g4), fabs_f32(g5)), fmax_f32(fabs_f32(g6), fabs_f32(g7))),
                    ),
                )
                for shift in cutlass.range_constexpr(5):
                    amax = fmax_f32(amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)))
                has_nz = amax > Float32(1.0e-35)
                inv_s = div_full_f32(Float32(16.0), amax) if has_nz else Float32(0.0)
                q_s = (amax * Float32(1.0 / 16.0)) if has_nz else Float32(0.0)
                if lane == Int32(0):
                    st_shared_f32(q_scale_addr + h_loc * Int32(4), q_s)
                for seg_i in cutlass.range_constexpr(2):
                    v_loc = lane + Int32(seg_i * 32)
                    grp = v_loc >> Int32(3)
                    in_grp = v_loc & Int32(7)
                    l = in_grp >> Int32(1)
                    seg = in_grp & Int32(1)
                    ch0 = seg * Int32(4)
                    row_base = q_nope_addr + (grp * Int32(self.hpb) + h_loc) * Int32(128)
                    if cutlass.const_expr(seg_i == 0):
                        h0 = pack_f32x2_to_half2(f0 * inv_s, f1 * inv_s)
                        h1 = pack_f32x2_to_half2(f2 * inv_s, f3 * inv_s)
                        h2 = pack_f32x2_to_half2(f4 * inv_s, f5 * inv_s)
                        h3 = pack_f32x2_to_half2(f6 * inv_s, f7 * inv_s)
                    else:
                        h0 = pack_f32x2_to_half2(g0 * inv_s, g1 * inv_s)
                        h1 = pack_f32x2_to_half2(g2 * inv_s, g3 * inv_s)
                        h2 = pack_f32x2_to_half2(g4 * inv_s, g5 * inv_s)
                        h3 = pack_f32x2_to_half2(g6 * inv_s, g7 * inv_s)
                    st_shared_u32(row_base + ((ch0 + Int32(0)) ^ h_xor) * Int32(16) + l * Int32(4), h0)
                    st_shared_u32(row_base + ((ch0 + Int32(1)) ^ h_xor) * Int32(16) + l * Int32(4), h1)
                    st_shared_u32(row_base + ((ch0 + Int32(2)) ^ h_xor) * Int32(16) + l * Int32(4), h2)
                    st_shared_u32(row_base + ((ch0 + Int32(3)) ^ h_xor) * Int32(16) + l * Int32(4), h3)
        else:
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
                else:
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

    @cute.jit
    def _compute_chunk_mma(
        self,
        kv_buf: Int32,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        q_scale_addr: Int32,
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
        cand_row_addr = kv_buf + (warp_first_cand + gid) * Int32(self.kv_smem_stride)
        c0 = warp_first_cand + ltid * Int32(2)
        c1 = c0 + Int32(1)

        qk0 = Float32(0.0)
        qk1 = Float32(0.0)
        qk2 = Float32(0.0)
        qk3 = Float32(0.0)

        if cutlass.const_expr(self.is_fp8):
            for blk in cutlass.range_constexpr(4):
                t0 = Float32(0.0)
                t1 = Float32(0.0)
                t2 = Float32(0.0)
                t3 = Float32(0.0)
                q_row_base = q_nope_addr + (Int32(blk * self.hpb) + h_abs_in_wg) * Int32(256)
                for hk in cutlass.range_constexpr(2):
                    kb = cand_row_addr + Int32(blk * 128 + hk * 16) + ltid * Int32(32)
                    u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                    hk_words = (u0, u1, u2, u3)
                    for j in cutlass.range_constexpr(4):
                        ks: cutlass.Constexpr = hk * 4 + j
                        b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(hk_words[j])
                        swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                        t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                sc_off = Int32(512 + blk * 4)
                ks0 = ld_shared_f32(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_off)
                ks1 = ld_shared_f32(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_off)
                qk0 = qk0 + t0 * ks0
                qk1 = qk1 + t1 * ks1
                qk2 = qk2 + t2 * ks0
                qk3 = qk3 + t3 * ks1
        elif cutlass.const_expr(self.is_i8):
            zp_lo, zp_hi = ld_shared_v2_u32(cand_row_addr + Int32(self.layout.latent_zps_offset))
            sc_off = Int32(self.layout.latent_scales_offset)
            sc0_0, sc0_1, sc0_2, sc0_3 = ld_shared_v4_u32(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_off)
            sc1_0, sc1_1, sc1_2, sc1_3 = ld_shared_v4_u32(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_off)
            sc0_words = (sc0_0, sc0_1, sc0_2, sc0_3)
            sc1_words = (sc1_0, sc1_1, sc1_2, sc1_3)
            for grp in cutlass.range_constexpr(8):
                zp_word = zp_lo if cutlass.const_expr(grp < 4) else zp_hi
                neg_g = u8_zp_word_to_neg_half2(zp_word, grp % 4)
                t0 = Float32(0.0)
                t1 = Float32(0.0)
                t2 = Float32(0.0)
                t3 = Float32(0.0)
                q_row_base = q_nope_addr + (Int32(grp * self.hpb) + h_abs_in_wg) * Int32(128)
                kb = cand_row_addr + Int32(grp * 64) + ltid * Int32(16)
                u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                ks_words = (u0, u1, u2, u3)
                for ks in cutlass.range_constexpr(4):
                    b0, b1 = u8x4_to_half2x2(ks_words[ks], neg_g, neg_g)
                    swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                    t0, t1, t2, t3 = f16_mma_m16n8k16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                sw_i: cutlass.Constexpr = grp // 2
                sw_sh: cutlass.Constexpr = (grp % 2) * 16
                ks0 = cvt_f16_bits_to_f32((sc0_words[sw_i] >> Uint32(sw_sh)) & Uint32(0xFFFF))
                ks1 = cvt_f16_bits_to_f32((sc1_words[sw_i] >> Uint32(sw_sh)) & Uint32(0xFFFF))
                qk0 = qk0 + t0 * ks0
                qk1 = qk1 + t1 * ks1
                qk2 = qk2 + t2 * ks0
                qk3 = qk3 + t3 * ks1
            qs0 = ld_shared_f32(q_scale_addr + (wg * Int32(16) + gid) * Int32(4))
            qs1 = ld_shared_f32(q_scale_addr + (wg * Int32(16) + gid + Int32(8)) * Int32(4))
            qk0 = qk0 * qs0
            qk1 = qk1 * qs0
            qk2 = qk2 * qs1
            qk3 = qk3 * qs1
        else:
            for grp in cutlass.range_constexpr(8):
                t0 = Float32(0.0)
                t1 = Float32(0.0)
                t2 = Float32(0.0)
                t3 = Float32(0.0)
                q_row_base = q_nope_addr + (Int32(grp * self.hpb) + h_abs_in_wg) * Int32(128)
                zp_byte = ld_shared_u8_zext(
                    cand_row_addr + Int32(self.layout.latent_zps_offset + (grp // 2))
                )
                zp = (zp_byte >> Uint32((grp % 2) * 4)) & Uint32(0xF)
                kb = cand_row_addr + Int32(grp * 32) + ltid * Int32(8)
                u0, u1 = ld_shared_v2_u32(kb)
                b00, b01, b10, b11 = u4x8_asym_sub_zp_to_bf16x2x4(u0, zp)
                b20, b21, b30, b31 = u4x8_asym_sub_zp_to_bf16x2x4(u1, zp)
                bs = (b00, b01, b10, b11, b20, b21, b30, b31)
                for ks in cutlass.range_constexpr(4):
                    swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                    t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(
                        t0, t1, t2, t3, a0, a1, a2, a3, bs[ks * 2], bs[ks * 2 + 1]
                    )
                sc_off = Int32(self.layout.latent_scales_offset + grp * 2)
                ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_off))
                ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_off))
                qk0 = qk0 + t0 * ks0
                qk1 = qk1 + t1 * ks1
                qk2 = qk2 + t2 * ks0
                qk3 = qk3 + t3 * ks1

        # Add 64-dim RoPE contribution directly in registers (no qk_part staging)
        rope_row_addr = cand_row_addr + Int32(self.layout.rope_payload_offset)
        q_rope_row = q_rope_addr + h_abs_in_wg * Int32(128)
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
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)
        else:
            for ks in cutlass.range_constexpr(4):
                rb0 = ld_shared_u32(rope_row_addr + Int32(ks * 32) + ltid * Int32(4))
                rb1 = ld_shared_u32(rope_row_addr + Int32(ks * 32 + 16) + ltid * Int32(4))
                swiz_rc = (Int32(ks * 2) + a_half) ^ h_xor
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)

        # Single-barrier warpgroup softmax: sync chunk max across 4 warps, accumulate local sums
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
        if cutlass.const_expr(self.is_fp8):
            sc0_0, sc0_1, sc0_2, sc0_3 = ld_shared_v4_f32(kv_buf + c0 * Int32(self.kv_smem_stride) + Int32(512))
            sc1_0, sc1_1, sc1_2, sc1_3 = ld_shared_v4_f32(kv_buf + c1 * Int32(self.kv_smem_stride) + Int32(512))
            scs0 = (sc0_0, sc0_1, sc0_2, sc0_3)
            scs1 = (sc1_0, sc1_1, sc1_2, sc1_3)
            for g in cutlass.range_constexpr(4):
                g_off: cutlass.Constexpr = g * self.sm_p_group_bytes
                st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_off_lo, pack_f32x2_to_bfloat2(p0_lo * scs0[g], p1_lo * scs1[g]))
                st_shared_u32(sm_p_wg_addr + Int32(g_off) + p_off_hi, pack_f32x2_to_bfloat2(p0_hi * scs0[g], p1_hi * scs1[g]))
        elif cutlass.const_expr(self.is_i8):
            sc_base = Int32(self.layout.latent_scales_offset)
            u0_0, u0_1, u0_2, u0_3 = ld_shared_v4_u32(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_base)
            u1_0, u1_1, u1_2, u1_3 = ld_shared_v4_u32(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_base)
            w0_tup = (u0_0, u0_1, u0_2, u0_3)
            w1_tup = (u1_0, u1_1, u1_2, u1_3)
            pab_lo = pack_f32x2_to_half2(p0_lo, p1_lo)
            pab_hi = pack_f32x2_to_half2(p0_hi, p1_hi)
            for p2g in cutlass.range_constexpr(4):
                g_lo_off: cutlass.Constexpr = (p2g * 2) * self.sm_p_group_bytes
                g_hi_off: cutlass.Constexpr = (p2g * 2 + 1) * self.sm_p_group_bytes
                st_shared_u32(
                    sm_p_wg_addr + Int32(g_lo_off) + p_off_lo,
                    pack_two_f16_scaled_to_half2(pab_lo, w0_tup[p2g], w1_tup[p2g], 0),
                )
                st_shared_u32(
                    sm_p_wg_addr + Int32(g_hi_off) + p_off_lo,
                    pack_two_f16_scaled_to_half2(pab_lo, w0_tup[p2g], w1_tup[p2g], 1),
                )
                st_shared_u32(
                    sm_p_wg_addr + Int32(g_lo_off) + p_off_hi,
                    pack_two_f16_scaled_to_half2(pab_hi, w0_tup[p2g], w1_tup[p2g], 0),
                )
                st_shared_u32(
                    sm_p_wg_addr + Int32(g_hi_off) + p_off_hi,
                    pack_two_f16_scaled_to_half2(pab_hi, w0_tup[p2g], w1_tup[p2g], 1),
                )
        else:
            st_shared_u32(sm_p_wg_addr + p_off_lo, pack_f32x2_to_bfloat2(p0_lo, p1_lo))
            st_shared_u32(sm_p_wg_addr + p_off_hi, pack_f32x2_to_bfloat2(p0_hi, p1_hi))
        wg_barrier_128(wg)

        # Value MMA: each of the 4 warps in wg owns two 64-dim latent groups
        a_row = h_abs_in_wg - wg * Int32(16)
        l16 = lane & Int32(15)
        v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
        v_grp_bytes: cutlass.Constexpr = 32 if self.content_fmt == "i4" else 64
        vbase0 = kv_buf + v_perm_row * Int32(self.kv_smem_stride) + w_in_wg * Int32(2 * v_grp_bytes)
        p_rd_xor = (a_row >> Int32(1)) & Int32(3)

        for ks in cutlass.range(2, unroll=1):
            swiz_c = (ks * Int32(2) + a_half) ^ p_rd_xor
            if cutlass.const_expr(self.is_fp8):
                pa0, pa1, pa2, pa3 = ldmatrix_m8n8x4_b16(
                    sm_p_wg_addr + w_in_wg * Int32(self.sm_p_group_bytes) + a_row * Int32(64) + swiz_c * Int32(16)
                )
                for g_step in cutlass.range_constexpr(2):
                    acc_off: cutlass.Constexpr = g_step * 32
                    v_ks_base = vbase0 + Int32(g_step * v_grp_bytes) + ks * Int32(16 * self.kv_smem_stride)
                    next_code = Uint32(0)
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
            elif cutlass.const_expr(self.is_i8):
                k0 = ks * Int32(16) + ltid * Int32(2)
                k1 = k0 + Int32(1)
                k2 = k0 + Int32(8)
                k3 = k0 + Int32(9)
                for g_step in cutlass.range_constexpr(2):
                    grp = w_in_wg * Int32(2) + Int32(g_step)
                    acc_off: cutlass.Constexpr = g_step * 32
                    pa0, pa1, pa2, pa3 = ldmatrix_m8n8x4_b16(
                        sm_p_wg_addr + grp * Int32(self.sm_p_group_bytes) + a_row * Int32(64) + swiz_c * Int32(16)
                    )
                    z_off = Int32(self.layout.latent_zps_offset) + grp
                    z0 = ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off)
                    z1 = ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off)
                    z2 = ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off)
                    z3 = ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off)
                    neg01, neg23 = u8_zps_to_neg_half2x2(z0, z1, z2, z3)
                    v_ks_base = vbase0 + Int32(g_step * v_grp_bytes) + ks * Int32(16 * self.kv_smem_stride)
                    next_code = Uint32(0)
                    for nt in cutlass.range_constexpr(8):
                        code = Uint32(0)
                        if cutlass.const_expr(nt % 2 == 0):
                            code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((nt // 2) * 16))
                        else:
                            code = next_code
                        vb0, vb1 = u8x4_to_half2x2(code, neg01, neg23)
                        bi_i: cutlass.Constexpr = acc_off + nt * 4
                        d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                            acc_frag[bi_i + 0], acc_frag[bi_i + 1], acc_frag[bi_i + 2], acc_frag[bi_i + 3],
                            pa0, pa1, pa2, pa3, vb0, vb1,
                        )
                        acc_frag[bi_i + 0] = d0
                        acc_frag[bi_i + 1] = d1
                        acc_frag[bi_i + 2] = d2
                        acc_frag[bi_i + 3] = d3
            else:
                pa0, pa1, pa2, pa3 = ldmatrix_m8n8x4_b16(sm_p_wg_addr + a_row * Int32(64) + swiz_c * Int32(16))
                k0 = ks * Int32(16) + ltid * Int32(2)
                k1 = k0 + Int32(1)
                k2 = k0 + Int32(8)
                k3 = k0 + Int32(9)
                z_off = Int32(self.layout.latent_zps_offset) + w_in_wg
                zb0 = ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off)
                zb1 = ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off)
                zb2 = ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off)
                zb3 = ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off)
                for g_step in cutlass.range_constexpr(2):
                    grp = w_in_wg * Int32(2) + Int32(g_step)
                    acc_off: cutlass.Constexpr = g_step * 32
                    s_off = Int32(self.layout.latent_scales_offset) + grp * Int32(2)
                    s0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + s_off))
                    s1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + s_off))
                    s2 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + s_off))
                    s3 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + s_off))
                    z_shift: cutlass.Constexpr = g_step * 4
                    fmz0 = zp_to_magic_f32((zb0 >> Uint32(z_shift)) & Uint32(0xF))
                    fmz1 = zp_to_magic_f32((zb1 >> Uint32(z_shift)) & Uint32(0xF))
                    fmz2 = zp_to_magic_f32((zb2 >> Uint32(z_shift)) & Uint32(0xF))
                    fmz3 = zp_to_magic_f32((zb3 >> Uint32(z_shift)) & Uint32(0xF))
                    v_ks_base = vbase0 + Int32(g_step * v_grp_bytes) + ks * Int32(16 * self.kv_smem_stride)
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
                        ev: cutlass.Constexpr = acc_off + (p_idx * 2) * 4
                        od: cutlass.Constexpr = acc_off + (p_idx * 2 + 1) * 4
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
        return gmax0, gsum0, gmax1, gsum1

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        cache: cute.Pointer,
        selected: cute.Pointer,
        lengths: cute.Pointer,
        sink: cute.Pointer,
        latent: cute.Pointer,
        lse: cute.Pointer,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        head_tile = Int32(cute.arch.block_idx()[0])
        query_row = Int32(cute.arch.block_idx()[2])
        head_base = head_tile * Int32(self.hpb)
        row64 = Int64(query_row)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())

        length = Int32(lengths[row64])
        if length <= Int32(0):
            write_empty_row_and_exit(
                latent, lse, sink, query_row, head_base, Int32(HEADS), tid,
                hpb=self.hpb, dim=512, num_threads=self.num_threads,
            )

        active_chunks = (length + Int32(self.bi - 1)) // Int32(self.bi)

        kv_base_addr = shared_ptr_to_u32(st.kv.data_ptr())
        q_nope_addr = shared_ptr_to_u32(st.q_nope.data_ptr())
        q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
        q_scale_addr = shared_ptr_to_u32(st.q_scale.data_ptr())
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        tok_mask_base_addr = shared_ptr_to_u32(st.tok_mask.data_ptr())
        mbar_base = st.mbar.data_ptr()

        if tid == Int32(0):
            for mb_i in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_base + Int32(mb_i), Int32(33))
                cute.arch.mbarrier_init(mbar_base + Int32(self.stages + mb_i), Int32(self.math_threads))
            fence_mbarrier_init_release_cluster()
        cute.arch.barrier()

        kv_stage_bytes = Int32(self.bi * self.kv_smem_stride)
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        q_gmem_base = Int64(query.toint()) + (row64 * Int64(HEADS) + Int64(head_base)) * Int64(576 * 2)

        if warp_id == Int32(self.math_warps):
            cache_base = Int64(cache.toint())
            prod_slot = Int32(0)
            prod_phase = Int32(1)
            next_slot = Int32(-1)
            if active_chunks > Int32(0) and lane < length:
                next_slot = Int32(selected[row64 * Int64(UNION) + Int64(lane)])
            for local_chunk in cutlass.range(active_chunks, unroll=1):
                slot_cur = next_slot
                nxt_tok = (Int32(local_chunk) + Int32(1)) * Int32(self.bi) + lane
                if (Int32(local_chunk) + Int32(1)) < active_chunks and nxt_tok < length:
                    next_slot = Int32(selected[row64 * Int64(UNION) + Int64(nxt_tok)])
                else:
                    next_slot = Int32(-1)
                cute.arch.mbarrier_wait(mbar_base + Int32(self.stages) + prod_slot, phase=prod_phase)
                _io_gather_mla_chunk(
                    cache_base, slot_cur,
                    kv_base_addr + prod_slot * kv_stage_bytes,
                    tok_mask_base_addr + prod_slot * Int32(4),
                    mbar_base + prod_slot,
                    lane,
                    record_bytes=self.record_bytes,
                    kv_smem_stride=self.kv_smem_stride,
                )
                prod_slot = prod_slot + Int32(1)
                if prod_slot == Int32(self.stages):
                    prod_slot = Int32(0)
                    prod_phase = prod_phase ^ Int32(1)
        else:
            self._stage_q_smem(q_gmem_base, q_nope_addr, q_rope_addr, q_scale_addr, tid)
            cute.arch.barrier(barrier_id=5, number_of_threads=self.math_threads)

            wg = warp_id >> Int32(2)
            w_in_wg = warp_id & Int32(3)
            sm_p_wg_addr = sm_p_addr + wg * Int32(self.sm_p_wg_bytes)
            reduce_wg_addr = reduce_addr + wg * Int32(self.reduce_wg_bytes)

            a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
            h_abs_in_wg = wg * Int32(16) + a_row
            a_half = (lane >> Int32(4)) & Int32(1)
            h_xor = h_abs_in_wg & Int32(7)

            acc_frag = cute.make_rmem_tensor((self.acc_elems,), Float32)
            for i in cutlass.range_constexpr(self.acc_elems):
                acc_frag[i] = Float32(0.0)
            sm_scale_log2 = Float32(256.0 ** -0.5 * _LOG2E)
            gmax0 = Float32(-1.0e30)
            gmax1 = Float32(-1.0e30)
            gsum0 = Float32(0.0)
            gsum1 = Float32(0.0)

            slot = Int32(0)
            phase = Int32(0)
            for _it in cutlass.range(active_chunks, unroll=1):
                cute.arch.mbarrier_wait(mbar_base + slot, phase=phase)
                kv_buf = kv_base_addr + slot * kv_stage_bytes
                gmax0, gsum0, gmax1, gsum1 = self._compute_chunk_mma(
                    kv_buf, q_nope_addr, q_rope_addr, q_scale_addr,
                    sm_p_wg_addr, reduce_wg_addr, tok_mask_base_addr,
                    sm_scale_log2, wg, w_in_wg, lane, gid, ltid, slot,
                    h_abs_in_wg, a_half, h_xor, acc_frag, gmax0, gsum0, gmax1, gsum1,
                )
                cute.arch.mbarrier_arrive(mbar_base + Int32(self.stages) + slot)
                slot = slot + Int32(1)
                if slot == Int32(self.stages):
                    slot = Int32(0)
                    phase = phase ^ Int32(1)

            if ltid == Int32(0):
                st_shared_v2_f32(reduce_wg_addr + (w_in_wg * Int32(8) + gid) * Int32(8), gsum0, gsum1)
            wg_barrier_128(wg)

            tot_gsum0 = Float32(0.0)
            tot_gsum1 = Float32(0.0)
            for w_i in cutlass.range_constexpr(4):
                s0v, s1v = ld_shared_v2_f32(reduce_wg_addr + (Int32(w_i * 8) + gid) * Int32(8))
                tot_gsum0 = tot_gsum0 + s0v
                tot_gsum1 = tot_gsum1 + s1v

            cute.arch.barrier(barrier_id=5, number_of_threads=self.math_threads)

            wg_head_base = head_base + wg * Int32(16)
            out_smem_wg = q_nope_addr + wg * Int32(16 * 1024)
            out_row_base = Int64(latent.toint()) + (row64 * Int64(HEADS) + Int64(wg_head_base)) * Int64(512 * 2)
            alpha_s0, inv0, lse0 = finalize_with_sink_log2(gmax0, tot_gsum0, Float32(sink[wg_head_base + gid]))
            alpha_s1, inv1, lse1 = finalize_with_sink_log2(gmax1, tot_gsum1, Float32(sink[wg_head_base + gid + Int32(8)]))
            scale0 = alpha_s0 * inv0
            scale1 = alpha_s1 * inv1

            h_xor0 = gid & Int32(7)
            sm_h0 = out_smem_wg + gid * Int32(1024)
            sm_h1 = out_smem_wg + (gid + Int32(8)) * Int32(1024)
            if cutlass.const_expr(self.content_fmt == "i4"):
                for g_step in cutlass.range_constexpr(2):
                    acc_off: cutlass.Constexpr = g_step * 32
                    c_chunk = w_in_wg * Int32(2) + Int32(g_step)
                    for p_idx in cutlass.range_constexpr(4):
                        ev: cutlass.Constexpr = acc_off + (p_idx * 2) * 4
                        od: cutlass.Constexpr = acc_off + (p_idx * 2 + 1) * 4
                        swiz_c = (c_chunk * Int32(8) + Int32(p_idx * 2) + (ltid >> Int32(1))) ^ h_xor0
                        off_a = swiz_c * Int32(16) + (ltid & Int32(1)) * Int32(8)
                        st_shared_u32(sm_h0 + off_a, pack_f32x2_to_bfloat2(acc_frag[ev + 0] * scale0, acc_frag[od + 0] * scale0))
                        st_shared_u32(sm_h0 + off_a + Int32(4), pack_f32x2_to_bfloat2(acc_frag[ev + 1] * scale0, acc_frag[od + 1] * scale0))
                        st_shared_u32(sm_h1 + off_a, pack_f32x2_to_bfloat2(acc_frag[ev + 2] * scale1, acc_frag[od + 2] * scale1))
                        st_shared_u32(sm_h1 + off_a + Int32(4), pack_f32x2_to_bfloat2(acc_frag[ev + 3] * scale1, acc_frag[od + 3] * scale1))
            else:
                for g_step in cutlass.range_constexpr(2):
                    acc_off: cutlass.Constexpr = g_step * 32
                    c_chunk = w_in_wg * Int32(2) + Int32(g_step)
                    for nt in cutlass.range_constexpr(8):
                        bi_i: cutlass.Constexpr = acc_off + nt * 4
                        swiz_c = (c_chunk * Int32(8) + Int32(nt)) ^ h_xor0
                        c_off = swiz_c * Int32(16) + ltid * Int32(4)
                        st_shared_u32(sm_h0 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 0] * scale0, acc_frag[bi_i + 1] * scale0))
                        st_shared_u32(sm_h1 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 2] * scale1, acc_frag[bi_i + 3] * scale1))

            if w_in_wg == Int32(0) and ltid == Int32(0):
                lse_row_base = row64 * Int64(HEADS) + Int64(wg_head_base)
                lse[lse_row_base + Int64(gid)] = lse0
                lse[lse_row_base + Int64(gid + Int32(8))] = lse1

            coalesced_emit_16x512_u16_from_smem_4warp(
                out_smem_wg, out_row_base, Int64(512 * 2), wg, w_in_wg, lane,
            )


class _AttentionLaunch:
    """Split-K decode (``rows <= 64``) + single-split wide-prefill (``rows > 64``) launcher."""

    def __init__(
        self,
        layout,
        *,
        max_splits: int = DEFAULT_MLA_MAX_SPLITS,
        split_chunk: int = DEFAULT_MLA_SPLIT_CHUNK,
        partial_fmt: str = DEFAULT_MLA_PARTIAL_FMT,
    ):
        self.attn = _Attention(
            layout,
            max_splits=max_splits,
            split_chunk=split_chunk,
            partial_fmt=partial_fmt,
        )
        self.is_bf16 = (layout.content_fmt == "bf16")
        self.prefill = (
            _Attention(layout, max_splits=1, split_chunk=UNION, partial_fmt="fp32")
            if self.is_bf16
            else _AttentionPrefill(layout)
        )
        self.max_splits = int(max_splits)
        self.split_chunk = int(split_chunk)
        self.partial_fmt = str(partial_fmt)
        _, self.acc_bytes_per_row, _ = scratch_per_row_bytes(
            HEADS, 512, self.max_splits, self.partial_fmt,
        )
        self.merge = (
            Ernie55SplitMerge(
                heads=HEADS,
                max_splits=self.max_splits,
                split_chunk=self.split_chunk,
                is_hca=False,
                partial_fmt=self.partial_fmt,
                dim=512,
            )
            if self.max_splits > 1
            else None
        )

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        cache: cute.Pointer,
        selected: cute.Pointer,
        lengths: cute.Pointer,
        sink: cute.Pointer,
        latent: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
    ):
        if rows <= Int32(64):
            scratch_base = Int64(scratch.toint())
            acc_part = cute.make_ptr(Float32, scratch_base, cute.AddressSpace.gmem, assumed_align=16)
            lse_part = cute.make_ptr(
                Float32,
                scratch_base + Int64(rows) * Int64(self.acc_bytes_per_row),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.attn(
                query, cache, selected, lengths, sink, latent, lse, acc_part, lse_part,
                rows, device_sm_count, stream,
            )
            if cutlass.const_expr(self.merge is not None):
                self.merge(acc_part, lse_part, lengths, sink, latent, lse, rows, device_sm_count, stream)
        else:
            if cutlass.const_expr(self.is_bf16):
                self.prefill(
                    query, cache, selected, lengths, sink, latent, lse, lse, lse,
                    rows, Int32(0), stream,
                )
            else:
                self.prefill(
                    query, cache, selected, lengths, sink, latent, lse,
                    rows, stream,
                )


class _AttentionDirectLaunch:
    """Single-split zero-scratch MLA launcher (``max_splits == 1``)."""

    def __init__(self, layout):
        self.attn = _Attention(layout, max_splits=1, split_chunk=UNION, partial_fmt="fp32")

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        cache: cute.Pointer,
        selected: cute.Pointer,
        lengths: cute.Pointer,
        sink: cute.Pointer,
        latent: cute.Pointer,
        lse: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.attn(
            query, cache, selected, lengths, sink, latent, lse,
            lse, lse, rows, Int32(0), stream,
        )


class _UV:
    def __init__(self):
        self.gemm_decode = BatchedBf16Gemm(n=256, k=512, batch=64, a_row=64*512, a_batch=512,
                                           o_row=64*256, o_batch=256)
        self.gemm_prefill = BatchedBf16Gemm(n=256, k=512, batch=64, a_row=64*512, a_batch=512,
                                            o_row=64*256, o_batch=256, num_stages=2)

    @cute.jit
    def __call__(self, latent: cute.Pointer, w_uv: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        if rows <= Int32(64):
            self.gemm_decode(latent, w_uv, out, rows, stream)
        else:
            self.gemm_prefill(latent, w_uv, out, rows, stream)


class _HcaQuery:
    def __init__(self, heads):
        self.heads = heads

    @cute.jit
    def __call__(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer,
                 query: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows <= Int32(64):
            self.kernel_1h(raw, positions, phase, query).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel_8h(raw, positions, phase, query).launch(grid=(rows, self.heads // 8, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def _warp_body(self, raw_base: Int64, phase_ptr: Int64, out_base: Int64, row: Int64, head: Int32, lane: Int32):
        head_off = (row * Int64(self.heads) + Int64(head)) * Int64(512 * 2)
        src = raw_base + head_off
        dst = out_base + head_off
        u0, u1, u2, u3 = ld_global_nc_v4_u32(src + Int64(lane * 16))
        v0, v1, v2, v3 = ld_global_nc_v4_u32(src + Int64(512 + lane * 16))
        f0, f1 = _bf16_lo(u0), _bf16_hi(u0)
        f2, f3 = _bf16_lo(u1), _bf16_hi(u1)
        f4, f5 = _bf16_lo(u2), _bf16_hi(u2)
        f6, f7 = _bf16_lo(u3), _bf16_hi(u3)
        g0, g1 = _bf16_lo(v0), _bf16_hi(v0)
        g2, g3 = _bf16_lo(v1), _bf16_hi(v1)
        g4, g5 = _bf16_lo(v2), _bf16_hi(v2)
        g6, g7 = _bf16_lo(v3), _bf16_hi(v3)
        sq = (
            (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3)
            + (f4 * f4 + f5 * f5) + (f6 * f6 + f7 * f7)
            + (g0 * g0 + g1 * g1) + (g2 * g2 + g3 * g3)
            + (g4 * g4 + g5 * g5) + (g6 * g6 + g7 * g7)
        )
        inv = _rsqrt(_warp_sum(sq) / Float32(512) + Float32(EPS))
        st_global_v4_u32(
            dst + Int64(lane * 16),
            pack_f32x2_to_bfloat2(f0 * inv, f1 * inv),
            pack_f32x2_to_bfloat2(f2 * inv, f3 * inv),
            pack_f32x2_to_bfloat2(f4 * inv, f5 * inv),
            pack_f32x2_to_bfloat2(f6 * inv, f7 * inv),
        )
        if lane < Int32(24):
            st_global_v4_u32(
                dst + Int64(512 + lane * 16),
                pack_f32x2_to_bfloat2(g0 * inv, g1 * inv),
                pack_f32x2_to_bfloat2(g2 * inv, g3 * inv),
                pack_f32x2_to_bfloat2(g4 * inv, g5 * inv),
                pack_f32x2_to_bfloat2(g6 * inv, g7 * inv),
            )
        else:
            lane_rope = lane - Int32(24)
            p_off = Int64(lane_rope * Int32(16))
            c0 = ld_global_nc_f32(phase_ptr + p_off)
            c1 = ld_global_nc_f32(phase_ptr + p_off + Int64(4))
            c2 = ld_global_nc_f32(phase_ptr + p_off + Int64(8))
            c3 = ld_global_nc_f32(phase_ptr + p_off + Int64(12))
            s0 = ld_global_nc_f32(phase_ptr + Int64(128) + p_off)
            s1 = ld_global_nc_f32(phase_ptr + Int64(128) + p_off + Int64(4))
            s2 = ld_global_nc_f32(phase_ptr + Int64(128) + p_off + Int64(8))
            s3 = ld_global_nc_f32(phase_ptr + Int64(128) + p_off + Int64(12))
            a0, b0 = g0 * inv, g1 * inv
            a1, b1 = g2 * inv, g3 * inv
            a2, b2 = g4 * inv, g5 * inv
            a3, b3 = g6 * inv, g7 * inv
            st_global_v4_u32(
                dst + Int64(512 + lane * 16),
                pack_f32x2_to_bfloat2(a0 * c0 - b0 * s0, b0 * c0 + a0 * s0),
                pack_f32x2_to_bfloat2(a1 * c1 - b1 * s1, b1 * c1 + a1 * s1),
                pack_f32x2_to_bfloat2(a2 * c2 - b2 * s2, b2 * c2 + a2 * s2),
                pack_f32x2_to_bfloat2(a3 * c3 - b3 * s3, b3 * c3 + a3 * s3),
            )

    @cute.kernel
    def kernel_1h(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer):
        row = Int64(cute.arch.block_idx()[0])
        head = Int32(cute.arch.block_idx()[1])
        lane = Int32(cute.arch.thread_idx()[0])
        phase_ptr = Int64(phase.toint()) + Int64(positions[row]) * Int64(256)
        self._warp_body(Int64(raw.toint()), phase_ptr, Int64(query.toint()), row, head, lane)

    @cute.kernel
    def kernel_8h(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer):
        row = Int64(cute.arch.block_idx()[0])
        h_tile = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        head = h_tile * Int32(8) + (tid >> Int32(5))
        phase_ptr = Int64(phase.toint()) + Int64(positions[row]) * Int64(256)
        self._warp_body(Int64(raw.toint()), phase_ptr, Int64(query.toint()), row, head, tid & Int32(31))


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
        key=("chunk_fold_v2",max_rows,max_context,SELECT_CHUNK,launch.candidates),
        scalars=("rows","width","table_stride"),
        scratch={"logits":lambda rows:max_rows*SELECT_CHUNK*4,"prefix":lambda rows:max_rows*4,
                 "values":lambda rows:max_rows*TOPK*4,"indices":lambda rows:max_rows*TOPK*4,
                 "values_alt":lambda rows:max_rows*TOPK*4,"indices_alt":lambda rows:max_rows*TOPK*4})


def compile_ernie55_mla_attention_aot(
    *,
    kind,
    _max_splits: int | None = None,
    _split_chunk: int | None = None,
    _partial_fmt: str | None = None,
):
    kind = canonical_mla_kv_cache(kind)
    layout, dtype, shape = _cache_kind(kind)
    max_splits = DEFAULT_MLA_MAX_SPLITS if _max_splits is None else int(_max_splits)
    split_chunk = DEFAULT_MLA_SPLIT_CHUNK if _split_chunk is None else int(_split_chunk)
    partial_fmt = DEFAULT_MLA_PARTIAL_FMT if _partial_fmt is None else str(_partial_fmt)
    is_default = (_max_splits is None and _split_chunk is None and _partial_fmt is None)
    extra_key = () if is_default else (max_splits, split_chunk, partial_fmt)

    base_operands = (
        _op("query", BF, "[rows,64,576]"),
        _op("cache", dtype, shape),
        _op("selected", I, "[rows,2176]"),
        _op("lengths", I, "[rows]"),
        _op("sink", BF, "[64]"),
        _op("latent", BF, "[rows,64,512]", "out"),
        _op("lse", FP, "[rows,64]", "out"),
    )
    geometry = {
        "heads": 64, "latent": 512, "rope": 64, "union": UNION, "scale": 256 ** -0.5,
        "record_bytes": layout.record_bytes, "kv_cache": kind,
        "max_splits": max_splits, "split_chunk": split_chunk,
    }
    if max_splits > 1:
        per_row, _, _ = scratch_per_row_bytes(HEADS, 512, max_splits, partial_fmt)
        launcher = _AttentionLaunch(
            layout,
            max_splits=max_splits,
            split_chunk=split_chunk,
            partial_fmt=partial_fmt,
        )
        operands = base_operands + (Operand("scratch", U, "[scratch_bytes]", "scratch"),)
        scalars = ("rows", "device_sm_count")
        geometry["partial_fmt"] = partial_fmt
        geometry["runtime_sm_count"] = True
        scratch = {"scratch": lambda rows, pr=per_row: int(rows) * pr}
    else:
        launcher = _AttentionDirectLaunch(layout)
        operands = base_operands
        scalars = ("rows",)
        geometry["runtime_sm_count"] = False
        scratch = None

    return _compile(
        launcher,
        "mla_attention_" + mla_kv_cache_tag(layout),
        operands,
        geometry=geometry,
        key=(kind, *extra_key),
        scalars=scalars,
        scratch=scratch,
    )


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
        self.iq_dec = BatchedBf16Gemm(n=8192, k=1024, batch=1, a_row=1024, a_batch=1024,
                                      o_row=8192, o_batch=8192)
        self.ik_dec = BatchedBf16Gemm(n=128, k=4096, batch=1, a_row=4096, a_batch=4096,
                                      o_row=128, o_batch=128)
        self.iw_dec = BatchedBf16Gemm(n=64, k=4096, batch=1, a_row=4096, a_batch=4096,
                                      o_row=64, o_batch=64, tile_n=64)
        self.iq_pre = BatchedBf16Gemm(n=8192, k=1024, batch=1, a_row=1024, a_batch=1024,
                                      o_row=8192, o_batch=8192, num_stages=2)
        self.ik_pre = BatchedBf16Gemm(n=128, k=4096, batch=1, a_row=4096, a_batch=4096,
                                      o_row=128, o_batch=128, compute_warps=2, tile_n=64, num_stages=2)
        self.iw_pre = BatchedBf16Gemm(n=64, k=4096, batch=1, a_row=4096, a_batch=4096,
                                      o_row=64, o_batch=64, compute_warps=2, tile_n=64, num_stages=2)

    @cute.jit
    def __call__(self, x: cute.Pointer, q_c: cute.Pointer, w_iq: cute.Pointer,
                 w_ik: cute.Pointer, w_iw: cute.Pointer, iq: cute.Pointer,
                 ik: cute.Pointer, iw: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows <= Int32(64):
            self.iq_dec(q_c, w_iq, iq, rows, stream)
            self.ik_dec(x, w_ik, ik, rows, stream)
            self.iw_dec(x, w_iw, iw, rows, stream)
        else:
            self.iq_pre(q_c, w_iq, iq, rows, stream)
            self.ik_pre(x, w_ik, ik, rows, stream)
            self.iw_pre(x, w_iw, iw, rows, stream)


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
