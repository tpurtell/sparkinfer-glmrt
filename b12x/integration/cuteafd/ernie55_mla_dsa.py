"""ERNIE target MLA-DSA standalone pointer ABI.

Physical pages contain 256 contiguous token records in both banks. Index
records are [128 E4M3 bytes, one F32 scale]; MLA records are the existing
shared 512-latent + 64-RoPE layouts. All metadata is device-resident.
Projection inputs are logical BF16 outputs, not widened checkpoint weights.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial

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
    f32_to_raw_bits,
    fabs_f32,
    fmax_f32,
    fmin_f32,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    half2_mul,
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
    rcp_approx_ftz,
    red_add_shared_i32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_f32,
    st_shared_i32,
    st_shared_u32,
    st_shared_v4_f32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x.attention.dense_mla._forward import _exit_thread
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    canonical_mla_kv_cache,
    cvt_f16_bits_to_f32,
    finish_mla_int_i4_zps,
    ld_shared_u8_zext,
    ld_shared_u16_zext,
    ld_shared_v2_f32,
    mla_bms_page_layout,
    mla_kv_cache_tag,
    parse_mla_kv_cache,
    store_mla_int_latent_group64,
    store_mla_rope_and_pad,
    u4x8_asym_sub_zp_to_bf16x2x4,
    u8x2_rope_to_bf16x2,
    u8x4_rope_to_bf16x2x2,
    zp_to_magic_f32,
)
from b12x.attention.sparse_mla.inline_bms import (
    BMS_HEADER_BYTES,
    BMS_HEADER_SCALE_OFFSET,
    _neg_128_zp_bf16x2,
    u4x4_cand_asym_f32_fma_mu,
    u4x8_asym_bf16x2_fma_mu,
    u4x16_asym_bf16x2_fma_mu,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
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
    bf16x16_reduce_amax,
    bf16x2_split_f16_scales,
    coalesced_emit_16x512_u16_from_smem,
    coalesced_emit_8x512_u16_from_smem_4warp,
    compute_device_max_splits,
    compute_row_splits,
    ctz_u32,
    clz_u64,
    exp2_approx,
    log2_approx,
    f16x2_has_tiny_oct,
    f64_to_raw_bits,
    fence_mbarrier_init_release_cluster,
    finalize_with_sink_log2,
    lanemask_lt,
    ld_shared_v2_f32,
    pack_two_f16_prescaled_to_half2,
    pack_two_f16_scaled_to_half2,
    popc_u32,
    prescale_f16_pair_and_neg,
    qk_mask_and_local_softmax_1row,
    red_max_global_u32,
    red_or_shared_u32,
    scratch_per_row_bytes,
    shfl_bfly_f64,
    split_chunk_range,
    st_shared_v2_f32,
    st_shared_v2_u32,
    u4x4_cand_hi_to_bf16x2x2,
    u4x4_cand_lo_to_bf16x2x2,
    u4x8_sub_zp128_to_bf16x2x4,
    u8_zp_word_to_neg_half2,
    u8_zps_to_neg_half2x2,
    u8x4_to_half2x2,
    u8x4_to_half2x2_fast,
    u8x4_to_half2x2_pos,
    u8x4_zps_word_to_neg_half2x2,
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
MLA_BMS_KV_CACHES = ("i4m:bf16", "i4m:i8")
DEFAULT_MLA_MAX_SPLITS = 8
DEFAULT_MLA_SPLIT_CHUNK = 288
DEFAULT_MLA_PARTIAL_FMT = "bf16"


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
    def _launch(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_weight: cute.Pointer,
                kv_weight: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
                phase: cute.Pointer, q_c: cute.Pointer, cache: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(q_a, kv_a, q_weight, kv_weight, positions, slots, phase,
                        q_c, cache).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(q_a, kv_a, q_weight, kv_weight, positions, slots, phase,
                        q_c, cache, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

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
               phase: cute.Pointer, q_c: cute.Pointer, cache: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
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


class _RankPackLive:
    def __init__(self, inner: _RankPack):
        self.inner = inner

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_weight: cute.Pointer,
                 kv_weight: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
                 phase: cute.Pointer, q_c: cute.Pointer, cache: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(q_a, kv_a, q_weight, kv_weight, positions, slots, phase,
                           q_c, cache, rows, stream, live_rows_ptr=live_rows_ptr)


class _BmsLatent:
    """ERNIE BMS pre-pass: RMSNorm q_a/kv_a + plain RoPE-64 -> BF16 (q_c, latent[512], rope[64]).

    Produces the exact BF16 latent (which also serves as Option (a) ``BmsLaunchRows``) and
    RoPE key consumed by shared ``MlaBmsOpenWrite`` and ``MlaBmsSeal``.
    """

    def __init__(self, kv_a_stride: int):
        self.kv_a_stride = int(kv_a_stride)

    @cute.jit
    def _launch(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_weight: cute.Pointer,
        kv_weight: cute.Pointer,
        positions: cute.Pointer,
        phase: cute.Pointer,
        q_c: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    q_a, kv_a, q_weight, kv_weight, positions, phase, q_c, latent, rope
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
            else:
                self.kernel(
                    q_a, kv_a, q_weight, kv_weight, positions, phase, q_c, latent, rope,
                    rows, live_rows_ptr,
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_weight: cute.Pointer,
        kv_weight: cute.Pointer,
        positions: cute.Pointer,
        phase: cute.Pointer,
        q_c: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(q_a, kv_a, q_weight, kv_weight, positions, phase, q_c, latent, rope, rows, stream)

    @cute.kernel
    def kernel(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_weight: cute.Pointer,
        kv_weight: cute.Pointer,
        positions: cute.Pointer,
        phase: cute.Pointer,
        q_c: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        storage = utils.SmemAllocator().allocate(_reduction_storage(2, 8))
        sums = storage.sums.get_tensor(cute.make_layout((2, 8), stride=(8, 1)))
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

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

        v0 = _bf16(k0 * ki * _bf16_lo(kvw_u))
        v1 = _bf16(k1 * ki * _bf16_hi(kvw_u))
        lat_base = Int64(latent.toint()) + row * Int64(512 * 2)
        st_global_u32(lat_base + Int64(tid) * Int64(4), pack_f32x2_to_bfloat2(v0, v1))

        if tid < Int32(32):
            rk_u = ld_global_nc_u32(kv_base + Int64(512 * 2) + Int64(tid) * Int64(4))
            a, b = _bf16_lo(rk_u), _bf16_hi(rk_u)
            c, s = _phase(phase, positions, row, tid)
            r0 = _bf16(a * c - b * s)
            r1 = _bf16(b * c + a * s)
            rope_base = Int64(rope.toint()) + row * Int64(64 * 2)
            st_global_u32(rope_base + Int64(tid) * Int64(4), pack_f32x2_to_bfloat2(r0, r1))


class _BmsLatentLive:
    def __init__(self, inner: _BmsLatent):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_weight: cute.Pointer,
        kv_weight: cute.Pointer,
        positions: cute.Pointer,
        phase: cute.Pointer,
        q_c: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q_a, kv_a, q_weight, kv_weight, positions, phase, q_c, latent, rope,
            rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _QAbsorb:
    def __init__(self):
        self.gemm = BatchedBf16Gemm(n=512, k=192, batch=64, a_row=64*256,
                                    a_batch=256, o_row=64*576, o_batch=576, num_stages=2)
        self.gemm_wide = BatchedBf16Gemm(n=512, k=192, batch=64, a_row=64*256,
                                         a_batch=256, o_row=64*576, o_batch=576,
                                         compute_warps=8, num_stages=3)

    @cute.jit
    def _launch(self, q: cute.Pointer, w_uk: cute.Pointer, positions: cute.Pointer,
                phase: cute.Pointer, query: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if rows <= Int32(1024):
            self.gemm(q, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
        else:
            self.gemm_wide(q, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(live_rows_ptr is None):
            if rows <= Int32(16):
                self.tail_1h(q, positions, phase, query).launch(grid=(rows, 64, 1), block=(32, 1, 1), stream=stream)
            else:
                self.tail_8h(q, positions, phase, query).launch(grid=(rows, 8, 1), block=(256, 1, 1), stream=stream)
        else:
            if rows <= Int32(16):
                self.tail_1h(q, positions, phase, query, rows, live_rows_ptr).launch(
                    grid=(rows, 64, 1), block=(32, 1, 1), stream=stream)
            else:
                self.tail_8h(q, positions, phase, query, rows, live_rows_ptr).launch(
                    grid=(rows, 8, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, q: cute.Pointer, w_uk: cute.Pointer, positions: cute.Pointer,
                 phase: cute.Pointer, query: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows <= Int32(1024):
            self.gemm(q, w_uk, query, rows, stream)
        else:
            self.gemm_wide(q, w_uk, query, rows, stream)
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
    def tail_1h(self, q: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        head = Int32(cute.arch.block_idx()[1])
        pair = Int32(cute.arch.thread_idx()[0])
        phase_ptr = Int64(phase.toint()) + Int64(positions[row]) * Int64(256)
        self._rope_warp(Int64(q.toint()), phase_ptr, Int64(query.toint()), row, head, pair)

    @cute.kernel
    def tail_8h(self, q: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        head_tile = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        pair = tid & Int32(31)
        head = head_tile * Int32(8) + warp
        phase_ptr = Int64(phase.toint()) + Int64(positions[row]) * Int64(256)
        self._rope_warp(Int64(q.toint()), phase_ptr, Int64(query.toint()), row, head, pair)


class _QAbsorbLive:
    def __init__(self, inner: _QAbsorb):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, w_uk: cute.Pointer, positions: cute.Pointer,
                 phase: cute.Pointer, query: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(q, w_uk, positions, phase, query, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _IndexPost:
    @cute.jit
    def _launch(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
                k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
                slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                weights: cute.Pointer, cache: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            if rows <= Int32(64):
                self.kernel_1h(iq, ik, iw, k_weight, k_bias, positions, slots, phase,
                               query, weights, cache).launch(grid=(rows, 65, 1), block=(32, 1, 1), stream=stream)
            else:
                self.kernel_8h(iq, ik, iw, k_weight, k_bias, positions, slots, phase,
                               query, weights, cache).launch(grid=(rows, 9, 1), block=(256, 1, 1), stream=stream)
        else:
            if rows <= Int32(64):
                self.kernel_1h(iq, ik, iw, k_weight, k_bias, positions, slots, phase,
                               query, weights, cache, rows, live_rows_ptr).launch(
                    grid=(rows, 65, 1), block=(32, 1, 1), stream=stream)
            else:
                self.kernel_8h(iq, ik, iw, k_weight, k_bias, positions, slots, phase,
                               query, weights, cache, rows, live_rows_ptr).launch(
                    grid=(rows, 9, 1), block=(256, 1, 1), stream=stream)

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
                  weights: cute.Pointer, cache: cute.Pointer,
                  rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        r, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(r) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        self._body(iq, ik, iw, k_weight, k_bias, positions, slots, phase, query, weights, cache,
                   Int64(r), Int32(head), lane)

    @cute.kernel
    def kernel_8h(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
                  k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
                  slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                  weights: cute.Pointer, cache: cute.Pointer,
                  rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        r, h_tile, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(r) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        head = Int32(h_tile) * Int32(8) + (tid >> Int32(5))
        if head < Int32(65):
            self._body(iq, ik, iw, k_weight, k_bias, positions, slots, phase, query, weights, cache,
                       Int64(r), head, tid & Int32(31))


class _IndexPostLive:
    def __init__(self, inner: _IndexPost):
        self.inner = inner

    @cute.jit
    def __call__(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
                 k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                 weights: cute.Pointer, cache: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(iq, ik, iw, k_weight, k_bias, positions, slots, phase,
                           query, weights, cache, rows, stream, live_rows_ptr=live_rows_ptr)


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


_SELECT_BAND_CAP = 64
_SELECT_EXTRA_CAP = 60
_SELECT_SUPER_CHUNK = 4 * SELECT_CHUNK  # 8192 keys across 4 x 2048 score banks


@cute.jit
def _f32_to_desc_sortable_u32(val: Float32) -> Uint32:
    """Map IEEE-754 Float32 to Uint32 such that smaller Uint32 corresponds to larger Float32."""
    bits = Uint32(0) if val == Float32(0.0) else f32_to_raw_bits(val)
    is_neg = (bits >> Uint32(31)) != Uint32(0)
    return bits if is_neg else (bits ^ Uint32(0x7FFFFFFF))


@cute.jit
def _desc_u32_to_f32(key: Uint32) -> Float32:
    is_neg = (key >> Uint32(31)) != Uint32(0)
    bits = key if is_neg else (key ^ Uint32(0x7FFFFFFF))
    return u32_as_f32(bits)


@cute.jit
def _f64_to_desc_sortable_u64(val: Float64) -> Uint64:
    """Map IEEE-754 Float64 to Uint64 such that smaller Uint64 corresponds to larger Float64."""
    bits = Uint64(0) if val == Float64(0.0) else f64_to_raw_bits(val)
    is_neg = (bits >> Uint64(63)) != Uint64(0)
    return bits if is_neg else (bits ^ Uint64(0x7FFFFFFFFFFFFFFF))


@cute.jit
def _store_score_pair(
    dst_row: Int64,
    off0: Int32,
    s0: Float32,
    s1: Float32,
    k0_loc: Int32,
    k1_loc: Int32,
    lim: Int32,
    is_aligned_8b: cutlass.Boolean,
):
    """Store up to 2 consecutive scores safely (8B aligned vector store or 4B scalar fallback)."""
    addr = dst_row + Int64(off0) * Int64(4)
    if k1_loc < lim:
        if is_aligned_8b:
            st_global_v2_f32(addr, s0, s1)
        else:
            st_global_f32(addr, s0)
            st_global_f32(addr + Int64(4), s1)
    elif k0_loc < lim:
        st_global_f32(addr, s0)


@cute.jit
def _row_weight_has_mixed_signs(
    weights: cute.Pointer,
    row: Int64,
    tid: Int32,
    lane: Int32,
    wsum_addr: Int32,
) -> Int32:
    """Return 1 iff ``weights[row, 0..63]`` contains both positive and negative values."""
    warp = tid >> Int32(5)
    cute.arch.sync_threads()
    if tid < Int32(64):
        wv = ld_global_nc_f32(Int64(weights.toint()) + (row * Int64(64) + Int64(tid)) * Int64(4))
        pm = ballot_sync(Int32(1) if wv > Float32(0.0) else Int32(0))
        nm = ballot_sync(Int32(1) if wv < Float32(0.0) else Int32(0))
        if lane == Int32(0):
            st_shared_u32(wsum_addr + warp * Int32(4), pm)
            st_shared_u32(wsum_addr + (Int32(2) + warp) * Int32(4), nm)
    cute.arch.sync_threads()
    has_pos = (ld_shared_u32(wsum_addr) | ld_shared_u32(wsum_addr + Int32(4))) != Uint32(0)
    has_neg = (ld_shared_u32(wsum_addr + Int32(8)) | ld_shared_u32(wsum_addr + Int32(12))) != Uint32(0)
    res = Int32(1) if (has_pos and has_neg) else Int32(0)
    cute.arch.sync_threads()
    return res


@cute.jit
def _band_eps_from_bounds(
    ref_val: Float32,
    max_abs: Float32,
    max_contrib_abs: Float32,
    has_mixed_w: Int32,
) -> Float32:
    """Error bound around FP32 pivot accounting for signed cross-head cancellation."""
    base_eps = fmax_f32(fmax_f32(fabs_f32(ref_val), max_abs) * Float32(2.0e-5), Float32(1.0e-7))
    # IEEE-754 summation of 64 signed terms + product/scale roundoff <= 65 * 2^-24 * sum|contrib| (~3.87e-6).
    return fmax_f32(base_eps, max_contrib_abs * Float32(5.0e-6)) if has_mixed_w != Int32(0) else base_eps


@cute.jit
def _select_bank_row_ptr(
    logits_base: Int64,
    va_base: Int64,
    ia_base: Int64,
    sel_base: Int64,
    row: Int64,
    bank: Int32,
) -> Int64:
    """Return base byte pointer of score bank ``bank in {0, 1, 2, 3}`` for ``row``."""
    p = logits_base + row * Int64(SELECT_CHUNK * 4)
    if bank == Int32(1):
        p = va_base + row * Int64(SELECT_CHUNK * 4)
    elif bank == Int32(2):
        p = ia_base + row * Int64(SELECT_CHUNK * 4)
    elif bank == Int32(3):
        p = sel_base + row * Int64(UNION * 4)
    return p


@cute.jit
def _block_find_radix_bin_2048_512t(
    hist_addr: Int32,
    rem_k: Int32,
    nbins: cutlass.Constexpr,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    wsum_addr: Int32,
    meta_addr: Int32,
):
    """Register-fused exclusive scan of 2048 histogram bins across 512 threads + locate ``rem_k`` bin."""
    u0, u1, u2, u3 = ld_shared_v4_u32(hist_addr + tid * Int32(16))
    v0, v1, v2, v3 = Int32(u0), Int32(u1), Int32(u2), Int32(u3)
    s1 = v0 + v1
    s2 = s1 + v2
    tot = s2 + v3
    x = tot
    for sh in cutlass.range_constexpr(5):
        off: cutlass.Constexpr = 1 << sh
        up = Int32(cute.arch.shuffle_sync_up(x, offset=off))
        if lane >= Int32(off):
            x = x + up
    if lane == Int32(31):
        st_shared_i32(wsum_addr + warp * Int32(4), x)
    cute.arch.sync_threads()
    if warp == Int32(0):
        wv = ld_shared_i32(wsum_addr + lane * Int32(4)) if lane < Int32(16) else Int32(0)
        wx = wv
        for sh in cutlass.range_constexpr(4):
            off: cutlass.Constexpr = 1 << sh
            up = Int32(cute.arch.shuffle_sync_up(wx, offset=off))
            if lane >= Int32(off):
                wx = wx + up
        if lane < Int32(16):
            st_shared_i32(wsum_addr + lane * Int32(4), wx - wv)
    cute.arch.sync_threads()
    base = (x - tot) + ld_shared_i32(wsum_addr + warp * Int32(4))
    if tid < Int32(nbins // 4):
        c0 = base
        c1 = base + v0
        c2 = base + s1
        c3 = base + s2
        c4 = base + tot
        b0 = tid * Int32(4)
        if c0 < rem_k and c1 >= rem_k:
            st_shared_i32(meta_addr + Int32(4), b0)
            st_shared_i32(meta_addr + Int32(8), rem_k - c0)
            st_shared_i32(meta_addr + Int32(12), v0)
        elif c1 < rem_k and c2 >= rem_k:
            st_shared_i32(meta_addr + Int32(4), b0 + Int32(1))
            st_shared_i32(meta_addr + Int32(8), rem_k - c1)
            st_shared_i32(meta_addr + Int32(12), v1)
        elif c2 < rem_k and c3 >= rem_k:
            st_shared_i32(meta_addr + Int32(4), b0 + Int32(2))
            st_shared_i32(meta_addr + Int32(8), rem_k - c2)
            st_shared_i32(meta_addr + Int32(12), v2)
        elif c3 < rem_k and c4 >= rem_k:
            st_shared_i32(meta_addr + Int32(4), b0 + Int32(3))
            st_shared_i32(meta_addr + Int32(8), rem_k - c3)
            st_shared_i32(meta_addr + Int32(12), v3)
    cute.arch.sync_threads()


@cute.jit
def _block_max_f32_512t(val: Float32, warp: Int32, lane: Int32, wsum_addr: Int32) -> Float32:
    v = val
    for sh in cutlass.range_constexpr(5):
        v = fmax_f32(v, Float32(cute.arch.shuffle_sync_bfly(v, offset=1 << sh)))
    if lane == Int32(0):
        st_shared_f32(wsum_addr + warp * Int32(4), v)
    cute.arch.sync_threads()
    if warp == Int32(0):
        wv = ld_shared_f32(wsum_addr + lane * Int32(4)) if lane < Int32(16) else Float32(-3.4028235e38)
        for sh in cutlass.range_constexpr(4):
            wv = fmax_f32(wv, Float32(cute.arch.shuffle_sync_bfly(wv, offset=1 << sh)))
        if lane == Int32(0):
            st_shared_f32(wsum_addr + Int32(64), wv)
    cute.arch.sync_threads()
    res = ld_shared_f32(wsum_addr + Int32(64))
    cute.arch.sync_threads()
    return res


@cute.jit
def _block_min_f32_512t(val: Float32, warp: Int32, lane: Int32, wsum_addr: Int32) -> Float32:
    v = val
    for sh in cutlass.range_constexpr(5):
        v = fmin_f32(v, Float32(cute.arch.shuffle_sync_bfly(v, offset=1 << sh)))
    if lane == Int32(0):
        st_shared_f32(wsum_addr + warp * Int32(4), v)
    cute.arch.sync_threads()
    if warp == Int32(0):
        wv = ld_shared_f32(wsum_addr + lane * Int32(4)) if lane < Int32(16) else Float32(3.4028235e38)
        for sh in cutlass.range_constexpr(4):
            wv = fmin_f32(wv, Float32(cute.arch.shuffle_sync_bfly(wv, offset=1 << sh)))
        if lane == Int32(0):
            st_shared_f32(wsum_addr + Int32(64), wv)
    cute.arch.sync_threads()
    res = ld_shared_f32(wsum_addr + Int32(64))
    cute.arch.sync_threads()
    return res


@cute.jit
def _block_sum_i32_512t(val: Int32, warp: Int32, lane: Int32, wsum_addr: Int32) -> Int32:
    v = warp_sum_i32(val)
    if lane == Int32(0):
        st_shared_i32(wsum_addr + warp * Int32(4), v)
    cute.arch.sync_threads()
    if warp == Int32(0):
        wv = ld_shared_i32(wsum_addr + lane * Int32(4)) if lane < Int32(16) else Int32(0)
        for sh in cutlass.range_constexpr(4):
            wv = wv + Int32(cute.arch.shuffle_sync_bfly(wv, offset=1 << sh))
        if lane == Int32(0):
            st_shared_i32(wsum_addr + Int32(64), wv)
    cute.arch.sync_threads()
    res = ld_shared_i32(wsum_addr + Int32(64))
    cute.arch.sync_threads()
    return res


@cute.jit
def _block_prefix_sum_256(hist_addr: Int32, tid: Int32, warp: Int32, lane: Int32, wsum_addr: Int32):
    """In-place exclusive prefix sum of 256 Int32 histogram bins in SMEM."""
    v = ld_shared_i32(hist_addr + tid * Int32(4))
    x = v
    for sh in cutlass.range_constexpr(5):
        off: cutlass.Constexpr = 1 << sh
        up = Int32(cute.arch.shuffle_sync_up(x, offset=off))
        if lane >= Int32(off):
            x = x + up
    if lane == Int32(31):
        st_shared_i32(wsum_addr + warp * Int32(4), x)
    cute.arch.sync_threads()
    if warp == Int32(0):
        wv = ld_shared_i32(wsum_addr + lane * Int32(4)) if lane < Int32(8) else Int32(0)
        wx = wv
        for sh in cutlass.range_constexpr(3):
            off: cutlass.Constexpr = 1 << sh
            up = Int32(cute.arch.shuffle_sync_up(wx, offset=off))
            if lane >= Int32(off):
                wx = wx + up
        if lane < Int32(8):
            st_shared_i32(wsum_addr + lane * Int32(4), wx - wv)
    cute.arch.sync_threads()
    w_off = ld_shared_i32(wsum_addr + warp * Int32(4))
    st_shared_i32(hist_addr + tid * Int32(4), (x - v) + w_off)
    cute.arch.sync_threads()


class _Select:
    """SM120/SM121 Tensor Core ERNIE-5.5 bounded index selector.

    Mathematical ranking contract: selects top-2048 keys ranked by exact FP64
    ``(relu(q @ k) * w).sum()`` descending, breaking exact FP64 ties by smaller
    logical token ID ascending, then outputs physical page slots sorted by logical ID
    plus the trailing local window.

    Dispatches on runtime ``rows`` with zero live-request compile keys and 8192-key
    super-chunks across the 4 existing 2048-element per-row banks:
    - ``rows <= 64`` (decode/verify, and unconditionally for ``live_rows``):
      ``score_decode`` runs 1 row per CTA (``DECODE_BK=64``, flipped Q/K MMA loop)
      with the 8K super-chunk selector so every row stays 100% bitwise-identical
      across all ``live <= 64`` regardless of bucket capacity.
    - ``64 < rows <= 384`` (non-live): ``score_prefill_med`` (``MED_BQ=32 x MED_BK=128``, 256 threads).
    - ``rows > 384`` (non-live): ``score_prefill`` (``PREFILL_BQ=64 x PREFILL_BK=256``, 512 threads,
      one-shot E4M3-to-BF16 key conversion, 32 k-tiles/chunk L2 Q sharing).
    - Selection/folding: 512-thread 11-11-10 bit register-fused radix select, deferred
      intermediate-chunk boundary slack, exact Float64 scoring across signed cancellation
      and near-tie bands, deterministic 16-bin Float64 radix + logical-ID ordering on wide
      bands, and O(k) fast path when query or weights are provably zero.
    """

    DECODE_BK = 64
    MED_BQ = 32
    MED_BK = 128
    PREFILL_BQ = 64
    PREFILL_BK = 256

    def __init__(self, *, parity=False):
        self.parity = parity
        self.candidates = 8192

    def _decode_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sQ": cute.struct.Align[cute.struct.MemRange[BFloat16, 64 * 128], 128],
            "sKraw": cute.struct.Align[cute.struct.MemRange[Uint32, self.DECODE_BK * 33], 128],
            "sK": cute.struct.Align[cute.struct.MemRange[Uint32, self.DECODE_BK * 32], 128],
            "sScales": cute.struct.Align[cute.struct.MemRange[Float32, self.DECODE_BK], 16],
            "sW": cute.struct.Align[cute.struct.MemRange[Float32, 64], 16],
            "sRed": cute.struct.Align[cute.struct.MemRange[Float32, 4 * self.DECODE_BK], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 1], 16],
        }
        return cute.struct(Storage)

    def _prefill_med_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sK": cute.struct.Align[cute.struct.MemRange[Uint8, self.MED_BK * 128], 128],
            "sQ0": cute.struct.Align[cute.struct.MemRange[BFloat16, self.MED_BQ * 128], 128],
            "sBuf1": cute.struct.Align[cute.struct.MemRange[Uint8, max(self.MED_BK * 132, self.MED_BQ * 256)], 128],
            "sScales": cute.struct.Align[cute.struct.MemRange[Float32, self.MED_BK], 16],
            "sLive": cute.struct.Align[cute.struct.MemRange[Int32, self.MED_BQ], 16],
            "sSeq": cute.struct.Align[cute.struct.MemRange[Int32, self.MED_BQ], 16],
            "sActive": cute.struct.Align[cute.struct.MemRange[Uint32, 4], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 1], 16],
        }
        return cute.struct(Storage)

    def _prefill_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sK": cute.struct.Align[cute.struct.MemRange[BFloat16, self.PREFILL_BK * 128], 128],
            "sQ0": cute.struct.Align[cute.struct.MemRange[BFloat16, self.PREFILL_BQ * 128], 128],
            "sQ1": cute.struct.Align[cute.struct.MemRange[BFloat16, self.PREFILL_BQ * 128], 128],
            "sScales": cute.struct.Align[cute.struct.MemRange[Float32, self.PREFILL_BK], 16],
            "sLive": cute.struct.Align[cute.struct.MemRange[Int32, self.PREFILL_BQ], 16],
            "sSeq": cute.struct.Align[cute.struct.MemRange[Int32, self.PREFILL_BQ], 16],
            "sActive": cute.struct.Align[cute.struct.MemRange[Uint32, 4], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 1], 16],
        }
        return cute.struct(Storage)

    def _seed8k_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sKey": cute.struct.Align[cute.struct.MemRange[Uint32, _SELECT_SUPER_CHUNK], 128],
            "sHist": cute.struct.Align[cute.struct.MemRange[Int32, 2048], 128],
            "sWinBits": cute.struct.Align[cute.struct.MemRange[Uint32, _SELECT_SUPER_CHUNK // 32], 16],
            "sBandBits": cute.struct.Align[cute.struct.MemRange[Uint32, _SELECT_SUPER_CHUNK // 32], 16],
            "sWsum": cute.struct.Align[cute.struct.MemRange[Int32, 32], 16],
            "sBandPos": cute.struct.Align[cute.struct.MemRange[Int32, _SELECT_BAND_CAP], 16],
            "sBandF64": cute.struct.Align[cute.struct.MemRange[Float64, _SELECT_BAND_CAP], 16],
            "sRed64": cute.struct.Align[cute.struct.MemRange[Float64, 65], 16],
            "sK64": cute.struct.Align[cute.struct.MemRange[Float64, 128], 16],
            "sMeta": cute.struct.Align[cute.struct.MemRange[Int32, 32], 16],
        }
        return cute.struct(Storage)

    def _fold8k_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sKey": cute.struct.Align[cute.struct.MemRange[Uint32, 4160], 128],
            "sNewId": cute.struct.Align[cute.struct.MemRange[Int32, 2112], 16],
            "sEvict": cute.struct.Align[cute.struct.MemRange[Int32, TOPK], 16],
            "sHist": cute.struct.Align[cute.struct.MemRange[Int32, 2048], 128],
            "sWinBits": cute.struct.Align[cute.struct.MemRange[Uint32, 132], 16],
            "sBandBits": cute.struct.Align[cute.struct.MemRange[Uint32, 132], 16],
            "sWsum": cute.struct.Align[cute.struct.MemRange[Int32, 32], 16],
            "sBandPos": cute.struct.Align[cute.struct.MemRange[Int32, _SELECT_BAND_CAP], 16],
            "sBandId": cute.struct.Align[cute.struct.MemRange[Int32, _SELECT_BAND_CAP], 16],
            "sBandF64": cute.struct.Align[cute.struct.MemRange[Float64, _SELECT_BAND_CAP], 16],
            "sRed64": cute.struct.Align[cute.struct.MemRange[Float64, 65], 16],
            "sK64": cute.struct.Align[cute.struct.MemRange[Float64, 128], 16],
            "sMeta": cute.struct.Align[cute.struct.MemRange[Int32, 32], 16],
        }
        return cute.struct(Storage)

    def _fold_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sKey": cute.struct.Align[cute.struct.MemRange[Uint32, 4096], 128],
            "sNewId": cute.struct.Align[cute.struct.MemRange[Int32, 2048], 16],
            "sEvict": cute.struct.Align[cute.struct.MemRange[Int32, 2048], 16],
            "sHist": cute.struct.Align[cute.struct.MemRange[Int32, 8 * 256], 16],
            "sWsum": cute.struct.Align[cute.struct.MemRange[Int32, 16], 16],
            "sBandPos": cute.struct.Align[cute.struct.MemRange[Int32, _SELECT_BAND_CAP], 16],
            "sBandId": cute.struct.Align[cute.struct.MemRange[Int32, _SELECT_BAND_CAP], 16],
            "sBandF64": cute.struct.Align[cute.struct.MemRange[Float64, _SELECT_BAND_CAP], 16],
            "sRedF64": cute.struct.Align[cute.struct.MemRange[Float64, 256], 16],
            "sK64": cute.struct.Align[cute.struct.MemRange[Float64, 128], 16],
            "sMeta": cute.struct.Align[cute.struct.MemRange[Int32, 32], 16],
        }
        return cute.struct(Storage)

    def _union_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[Int32, TOPK], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
                logits: cute.Pointer, prefix: cute.Pointer, values: cute.Pointer,
                indices: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
                selected: cute.Pointer, lengths: cute.Pointer,
                rows: Int32, width: Int32, table_stride: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is not None):
            # Live decode/verify buckets must stay on the deterministic decode scorer +
            # 8K selector path regardless of bucket capacity so (bucket > 64, live <= 64)
            # remains bitwise identical to exact-row decode.
            chunk_step = Int32(_SELECT_SUPER_CHUNK)
            chunks = (width + chunk_step - Int32(1)) // chunk_step
            for chunk in range(chunks):
                offset = chunk * chunk_step
                extent = cutlass.min(width - offset, chunk_step)
                dec_k_tiles = (extent + Int32(self.DECODE_BK - 1)) // Int32(self.DECODE_BK)
                self.score_decode(
                    query, weights, cache, positions, sequence_ids, pages,
                    logits, values, values_alt, indices_alt, selected, prefix,
                    offset, extent, table_stride, Int32(0), rows, live_rows_ptr,
                ).launch(grid=(dec_k_tiles, rows, 1), block=(128, 1, 1), stream=stream)
                if chunk == 0:
                    self.seed_select_8k(
                        query, weights, cache, sequence_ids, pages,
                        logits, values_alt, indices_alt, selected, prefix,
                        values, indices, extent, width, table_stride, Int32(self.DECODE_BK),
                        cache, values, rows, live_rows_ptr,
                    ).launch(grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
                else:
                    self.fold_chunk_8k(
                        query, weights, cache, sequence_ids, pages,
                        logits, values_alt, indices_alt, selected, prefix,
                        values, indices, offset, extent, width, table_stride, cache,
                        rows, live_rows_ptr,
                    ).launch(grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)

            self.union_sorted(
                positions, sequence_ids, pages, indices, selected, lengths, table_stride,
                rows, live_rows_ptr,
            ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        else:
            is_decode = rows <= Int32(64)
            use_8k = rows <= Int32(512)
            is_med = (rows <= Int32(384)) if use_8k else (rows <= Int32(1024))
            scorer_bk = Int32(self.DECODE_BK) if is_decode else (Int32(self.MED_BK) if is_med else Int32(self.PREFILL_BK))
            chunk_step = Int32(_SELECT_SUPER_CHUNK) if use_8k else Int32(SELECT_CHUNK)
            row_tiles_med = (rows + Int32(self.MED_BQ - 1)) // Int32(self.MED_BQ)
            row_tiles_pre = (rows + Int32(self.PREFILL_BQ - 1)) // Int32(self.PREFILL_BQ)
            chunks = (width + chunk_step - Int32(1)) // chunk_step

            for chunk in range(chunks):
                offset = chunk * chunk_step
                extent = cutlass.min(width - offset, chunk_step)
                if is_decode:
                    dec_k_tiles = (extent + Int32(self.DECODE_BK - 1)) // Int32(self.DECODE_BK)
                    self.score_decode(
                        query, weights, cache, positions, sequence_ids, pages,
                        logits, values, values_alt, indices_alt, selected, prefix,
                        offset, extent, table_stride, Int32(0),
                    ).launch(grid=(dec_k_tiles, rows, 1), block=(128, 1, 1), stream=stream)
                elif is_med:
                    med_k_tiles = (extent + Int32(self.MED_BK - 1)) // Int32(self.MED_BK)
                    self.score_prefill_med(
                        query, weights, cache, positions, sequence_ids, pages,
                        logits, values, values_alt, indices_alt, selected, prefix,
                        rows, offset, extent, table_stride,
                    ).launch(grid=(row_tiles_med, med_k_tiles, 1), block=(256, 1, 1), stream=stream)
                else:
                    pre_k_tiles = (extent + Int32(self.PREFILL_BK - 1)) // Int32(self.PREFILL_BK)
                    self.score_prefill(
                        query, weights, cache, positions, sequence_ids, pages,
                        logits, values, values_alt, indices_alt, selected, prefix,
                        rows, offset, extent, table_stride,
                    ).launch(grid=(row_tiles_pre, pre_k_tiles, 1), block=(512, 1, 1), stream=stream)
                if use_8k:
                    if chunk == 0:
                        self.seed_select_8k(
                            query, weights, cache, sequence_ids, pages,
                            logits, values_alt, indices_alt, selected, prefix,
                            values, indices, extent, width, table_stride, scorer_bk, cache, values,
                        ).launch(grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
                    else:
                        self.fold_chunk_8k(
                            query, weights, cache, sequence_ids, pages,
                            logits, values_alt, indices_alt, selected, prefix,
                            values, indices, offset, extent, width, table_stride, cache,
                        ).launch(grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
                else:
                    if chunk == 0:
                        self.seed_chunk0(
                            weights, logits, prefix, values, indices, values_alt, extent, scorer_bk,
                        ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
                    else:
                        self.fold_chunk(
                            query, weights, cache, sequence_ids, pages, logits, prefix,
                            values, indices, values_alt, offset, extent, table_stride,
                        ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

            self.union_sorted(
                positions, sequence_ids, pages, indices, selected, lengths, table_stride,
            ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                 positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
                 logits: cute.Pointer, prefix: cute.Pointer, values: cute.Pointer,
                 indices: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
                 selected: cute.Pointer, lengths: cute.Pointer,
                 rows: Int32, width: Int32, table_stride: Int32, stream: cuda.CUstream):
        self._launch(query, weights, cache, positions, sequence_ids, pages,
                     logits, prefix, values, indices, values_alt, indices_alt,
                     selected, lengths, rows, width, table_stride, stream)

    @cute.kernel
    def score_decode(
        self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
        positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
        logits: cute.Pointer, values: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
        selected: cute.Pointer, prefix: cute.Pointer,
        offset: Int32, extent: Int32, table_stride: Int32, rank: Int32,
        rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None,
    ):
        k_tile, r, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(r) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        row = Int64(r)
        local_k0 = Int32(k_tile) * Int32(self.DECODE_BK)
        token_k0 = offset + local_k0

        n = cutlass.max(Int32(0), Int32(positions[row]) + Int32(1) - Int32(WINDOW))
        live = n if n > Int32(TOPK) else Int32(0)
        if offset == Int32(0) and Int32(k_tile) == Int32(0) and tid == Int32(0):
            if not cutlass.const_expr(self.parity) or rank == Int32(0):
                prefix[row] = live
        if token_k0 >= live or local_k0 >= extent:
            _exit_thread()

        pg = Int64(0)
        if cutlass.const_expr(self.parity):
            pg = Int64(pages[Int64(sequence_ids[row]) * Int64(table_stride) + Int64(token_k0 // Int32(PAGE))])
            if (pg & Int64(1)) != Int64(rank):
                _exit_thread()
            pg = pg >> Int64(1)

        tok_rem = cutlass.min(live - token_k0, extent - local_k0)
        n_valid = cutlass.min(Int32(self.DECODE_BK), tok_rem)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._decode_storage())
        sQ_addr = shared_ptr_to_u32(st.sQ.data_ptr())
        sKraw_addr = shared_ptr_to_u32(st.sKraw.data_ptr())
        sK_addr = shared_ptr_to_u32(st.sK.data_ptr())
        sScales_addr = shared_ptr_to_u32(st.sScales.data_ptr())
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

        if cutlass.const_expr(not self.parity):
            pg = Int64(pages[Int64(sequence_ids[row]) * Int64(table_stride) + Int64(token_k0 // Int32(PAGE))])
        slot0 = pg * Int64(PAGE) + Int64(token_k0 & Int32(PAGE - 1))
        k_gmem_base = Int64(cache.toint()) + slot0 * Int64(132)
        use_tma = ((k_gmem_base & Int64(15)) == Int64(0)) and ((n_valid & Int32(3)) == Int32(0))
        if use_tma:
            if tid == Int32(0):
                tx = n_valid * Int32(132)
                cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, tx)
                cp_async_bulk_g2s_mbar(sKraw_addr, k_gmem_base, tx, mbar_addr)
            cute.arch.mbarrier_wait(mbar_ptr, phase=Int32(0))
        else:
            total_u32 = n_valid * Int32(33)
            idx_u = tid
            while idx_u < total_u32:
                st_shared_u32(sKraw_addr + idx_u * Int32(4), ld_global_nc_u32(k_gmem_base + Int64(idx_u) * Int64(4)))
                idx_u = idx_u + Int32(128)
            cute.arch.sync_threads()

        # Bank-conflict-free repack sKraw -> sK: 64 tokens x 8 chunks = 512 chunks = 4 iters/thread
        for it in cutlass.range_constexpr(4):
            c_idx = tid + Int32(it * 128)
            rp_tok = c_idx >> Int32(3)
            rp_ch = c_idx & Int32(7)
            dst_addr = sK_addr + rp_tok * Int32(128) + (rp_ch ^ (rp_tok & Int32(7))) * Int32(16)
            if rp_tok < n_valid:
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
        if tid < Int32(self.DECODE_BK):
            sc_v = ld_shared_f32(sKraw_addr + tid * Int32(132) + Int32(128)) if tid < n_valid else Float32(0.0)
            st_shared_f32(sScales_addr + tid * Int32(4), sc_v)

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

        r_lane = lane & Int32(7)
        m_lane = lane >> Int32(3)
        w_h0 = ld_shared_f32(sW_addr + (warp * Int32(16) + gid) * Int32(4))
        w_h1 = ld_shared_f32(sW_addr + (warp * Int32(16) + gid + Int32(8)) * Int32(4))

        # Flipped Q/K MMA loop: load Q once per 32-key batch (4x fewer Q ldmatrix!) in exact K-order.
        d_arr = cute.make_rmem_tensor((16,), Float32)
        for batch_k in cutlass.range_constexpr(2):
            for idx_d in cutlass.range_constexpr(16):
                d_arr[idx_d] = Float32(0.0)
            for half_i in cutlass.range_constexpr(2):
                q_row_s = sQ_addr + h_abs * Int32(256)
                qa0_0, qa1_0, qa2_0, qa3_0 = ldmatrix_m8n8x4_b16(q_row_s + ((Int32(half_i * 8 + 0) + a_half) ^ h_xor) * Int32(16))
                qa0_1, qa1_1, qa2_1, qa3_1 = ldmatrix_m8n8x4_b16(q_row_s + ((Int32(half_i * 8 + 2) + a_half) ^ h_xor) * Int32(16))
                qa0_2, qa1_2, qa2_2, qa3_2 = ldmatrix_m8n8x4_b16(q_row_s + ((Int32(half_i * 8 + 4) + a_half) ^ h_xor) * Int32(16))
                qa0_3, qa1_3, qa2_3, qa3_3 = ldmatrix_m8n8x4_b16(q_row_s + ((Int32(half_i * 8 + 6) + a_half) ^ h_xor) * Int32(16))
                for nt in cutlass.range_constexpr(4):
                    k_tok = Int32(batch_k * 32 + nt * 8) + r_lane
                    k_ch = Int32(half_i * 4) + m_lane
                    kr0, kr1, kr2, kr3 = ldmatrix_m8n8x4_b16(
                        sK_addr + k_tok * Int32(128) + (k_ch ^ (k_tok & Int32(7))) * Int32(16)
                    )
                    bi: cutlass.Constexpr = nt * 4
                    d0, d1, d2, d3 = d_arr[bi + 0], d_arr[bi + 1], d_arr[bi + 2], d_arr[bi + 3]
                    kb0, kb1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kr0)
                    d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, qa0_0, qa1_0, qa2_0, qa3_0, kb0, kb1)
                    kb0, kb1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kr1)
                    d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, qa0_1, qa1_1, qa2_1, qa3_1, kb0, kb1)
                    kb0, kb1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kr2)
                    d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, qa0_2, qa1_2, qa2_2, qa3_2, kb0, kb1)
                    kb0, kb1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kr3)
                    d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, qa0_3, qa1_3, qa2_3, qa3_3, kb0, kb1)
                    d_arr[bi + 0], d_arr[bi + 1], d_arr[bi + 2], d_arr[bi + 3] = d0, d1, d2, d3
            for nt in cutlass.range_constexpr(4):
                bi: cutlass.Constexpr = nt * 4
                r0 = fmax_f32(d_arr[bi + 0], Float32(0.0))
                r1 = fmax_f32(d_arr[bi + 1], Float32(0.0))
                r2 = fmax_f32(d_arr[bi + 2], Float32(0.0))
                r3 = fmax_f32(d_arr[bi + 3], Float32(0.0))
                s_even = r0 * w_h0 + r2 * w_h1
                s_odd = r1 * w_h0 + r3 * w_h1
                for sh in cutlass.range_constexpr(3):
                    off_s: cutlass.Constexpr = 1 << (sh + 2)
                    s_even = s_even + Float32(cute.arch.shuffle_sync_bfly(s_even, offset=off_s))
                    s_odd = s_odd + Float32(cute.arch.shuffle_sync_bfly(s_odd, offset=off_s))
                if gid == Int32(0):
                    k_pair0 = Int32(batch_k * 32 + nt * 8) + ltid * Int32(2)
                    st_shared_f32(sRed_addr + (warp * Int32(64) + k_pair0) * Int32(4), s_even)
                    st_shared_f32(sRed_addr + (warp * Int32(64) + k_pair0 + Int32(1)) * Int32(4), s_odd)
            aw0 = fabs_f32(w_h0)
            aw1 = fabs_f32(w_h1)
            for nt in cutlass.range_constexpr(4):
                bi: cutlass.Constexpr = nt * 4
                a_even = fmax_f32(d_arr[bi + 0], Float32(0.0)) * aw0 + fmax_f32(d_arr[bi + 2], Float32(0.0)) * aw1
                a_odd = fmax_f32(d_arr[bi + 1], Float32(0.0)) * aw0 + fmax_f32(d_arr[bi + 3], Float32(0.0)) * aw1
                for sh in cutlass.range_constexpr(3):
                    off_s: cutlass.Constexpr = 1 << (sh + 2)
                    a_even = a_even + Float32(cute.arch.shuffle_sync_bfly(a_even, offset=off_s))
                    a_odd = a_odd + Float32(cute.arch.shuffle_sync_bfly(a_odd, offset=off_s))
                if gid == Int32(0):
                    k_pair0 = Int32(batch_k * 32 + nt * 8) + ltid * Int32(2)
                    st_shared_f32(sKraw_addr + (warp * Int32(64) + k_pair0) * Int32(4), a_even)
                    st_shared_f32(sKraw_addr + (warp * Int32(64) + k_pair0 + Int32(1)) * Int32(4), a_odd)

        cute.arch.sync_threads()
        if tid < n_valid:
            tot = (
                ld_shared_f32(sRed_addr + tid * Int32(4))
                + ld_shared_f32(sRed_addr + (Int32(64) + tid) * Int32(4))
                + ld_shared_f32(sRed_addr + (Int32(128) + tid) * Int32(4))
                + ld_shared_f32(sRed_addr + (Int32(192) + tid) * Int32(4))
            )
            sc_k = ld_shared_f32(sScales_addr + tid * Int32(4))
            bank = local_k0 >> Int32(11)
            in_bank_k0 = local_k0 & Int32(SELECT_CHUNK - 1)
            dst_row = _select_bank_row_ptr(
                Int64(logits.toint()), Int64(values_alt.toint()),
                Int64(indices_alt.toint()), Int64(selected.toint()), row, bank,
            )
            st_global_f32(dst_row + Int64(in_bank_k0 + tid) * Int64(4), tot * sc_k)
        c_loc = Float32(0.0)
        if tid < Int32(64):
            if tid < n_valid:
                atot = (
                    ld_shared_f32(sKraw_addr + tid * Int32(4))
                    + ld_shared_f32(sKraw_addr + (Int32(64) + tid) * Int32(4))
                    + ld_shared_f32(sKraw_addr + (Int32(128) + tid) * Int32(4))
                    + ld_shared_f32(sKraw_addr + (Int32(192) + tid) * Int32(4))
                )
                c_loc = atot * fabs_f32(ld_shared_f32(sScales_addr + tid * Int32(4)))
            for sh in cutlass.range_constexpr(5):
                c_loc = fmax_f32(c_loc, Float32(cute.arch.shuffle_sync_bfly(c_loc, offset=1 << sh)))
            if lane == Int32(0):
                st_shared_f32(sKraw_addr + Int32(1024) + warp * Int32(4), c_loc)
        cute.arch.sync_threads()
        if tid == Int32(0):
            tile_mx = fmax_f32(ld_shared_f32(sKraw_addr + Int32(1024)), ld_shared_f32(sKraw_addr + Int32(1028)))
            tile_mx = fmax_f32(tile_mx if tile_mx == tile_mx else Float32(0.0), Float32(0.0))
            if cutlass.const_expr(self.parity):
                # The two CUDA devices write disjoint entries. Later chunks
                # combine on the projection owner without PCIe peer atomics.
                tile_stride = Int64(_SELECT_SUPER_CHUNK // self.DECODE_BK)
                st_global_f32(Int64(values.toint()) + (row * tile_stride + Int64(k_tile)) * Int64(4), tile_mx)
            elif offset == Int32(0):
                st_global_f32(Int64(values.toint()) + (row * Int64(TOPK) + Int64(k_tile)) * Int64(4), tile_mx)
            else:
                red_max_global_u32(
                    Int64(selected.toint()) + (row * Int64(UNION) + Int64(2051)) * Int64(4),
                    Uint32(0) if tile_mx == Float32(0.0) else f32_to_raw_bits(tile_mx),
                )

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
    def score_prefill_med(
        self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
        positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
        logits: cute.Pointer, values: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
        selected: cute.Pointer, prefix: cute.Pointer,
        rows: Int32, offset: Int32, extent: Int32, table_stride: Int32,
    ):
        row_tile, k_tile, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        warp_q = warp_id >> Int32(2)
        warp_k = warp_id & Int32(3)
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)

        r_base = Int32(row_tile) * Int32(self.MED_BQ)
        local_k0 = Int32(k_tile) * Int32(self.MED_BK)
        token_k0 = offset + local_k0

        smem = utils.SmemAllocator()
        st = smem.allocate(self._prefill_med_storage())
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
            valid_k = cutlass.min(cutlass.min(max_live_seq - token_k0, extent - local_k0), Int32(self.MED_BK))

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
            if tid < Int32(self.MED_BK):
                sc_v = ld_shared_f32(sKraw_addr + tid * Int32(132) + Int32(128)) if tid < valid_k else Float32(0.0)
                st_shared_f32(sScales_addr + tid * Int32(4), sc_v)

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            for idx_a in cutlass.range_constexpr(16):
                acc_arr[idx_a] = Float32(0.0)
            abs_b0 = Float32(0.0)
            abs_b1 = Float32(0.0)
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

                w0_val = ld_global_nc_f32(w_base_ptr + (Int64(row0_abs) * Int64(64) + Int64(h)) * Int64(4)) if row0_in_seq else Float32(0.0)
                w1_val = ld_global_nc_f32(w_base_ptr + (Int64(row1_abs) * Int64(64) + Int64(h)) * Int64(4)) if row1_in_seq else Float32(0.0)
                self._score_half_mma(
                    sQ_cur, sK_addr, qr_smem, a_half, qr_xor,
                    k_tok_base, k_r, k_m, sc_arr, k_half_off=0, init_zero=True,
                )
                self._score_half_mma(
                    sQ_cur + Int32(4096), sK_addr, qr_smem, a_half, qr_xor,
                    k_tok_base, k_r, k_m, sc_arr, k_half_off=4, init_zero=False,
                )
                m0_h = Float32(0.0)
                m1_h = Float32(0.0)
                for nt in cutlass.range_constexpr(4):
                    bi: cutlass.Constexpr = nt * 4
                    p00 = fmax_f32(sc_arr[bi + 0], Float32(0.0))
                    p01 = fmax_f32(sc_arr[bi + 1], Float32(0.0))
                    p10 = fmax_f32(sc_arr[bi + 2], Float32(0.0))
                    p11 = fmax_f32(sc_arr[bi + 3], Float32(0.0))
                    acc_arr[bi + 0] = acc_arr[bi + 0] + p00 * w0_val
                    acc_arr[bi + 1] = acc_arr[bi + 1] + p01 * w0_val
                    acc_arr[bi + 2] = acc_arr[bi + 2] + p10 * w1_val
                    acc_arr[bi + 3] = acc_arr[bi + 3] + p11 * w1_val
                    m0_h = fmax_f32(m0_h, fmax_f32(p00, p01))
                    m1_h = fmax_f32(m1_h, fmax_f32(p10, p11))
                abs_b0 = abs_b0 + m0_h * fabs_f32(w0_val)
                abs_b1 = abs_b1 + m1_h * fabs_f32(w1_val)

                if h_nxt < Int32(64):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

            bank = local_k0 >> Int32(11)
            in_bank_k0 = local_k0 & Int32(SELECT_CHUNK - 1)
            logits_base = Int64(logits.toint())
            va_base = Int64(values_alt.toint())
            ia_base = Int64(indices_alt.toint())
            sel_base = Int64(selected.toint())
            live0 = ld_shared_i32(sLive_addr + row0_loc * Int32(4)) if row0_in_seq else Int32(0)
            live1 = ld_shared_i32(sLive_addr + row1_loc * Int32(4)) if row1_in_seq else Int32(0)
            lim0 = cutlass.min(live0 - token_k0, extent - local_k0) if row0_in_seq else Int32(0)
            lim1 = cutlass.min(live1 - token_k0, extent - local_k0) if row1_in_seq else Int32(0)
            dst_r0 = _select_bank_row_ptr(logits_base, va_base, ia_base, sel_base, Int64(row0_abs), bank)
            dst_r1 = _select_bank_row_ptr(logits_base, va_base, ia_base, sel_base, Int64(row1_abs), bank)
            r0_8b = (dst_r0 & Int64(7)) == Int64(0)
            r1_8b = (dst_r1 & Int64(7)) == Int64(0)
            mx_sc0 = Float32(0.0)
            mx_sc1 = Float32(0.0)
            for nt in cutlass.range_constexpr(4):
                k0_loc = k_tok_base + Int32(nt * 8) + ltid * Int32(2)
                k1_loc = k0_loc + Int32(1)
                sc0 = ld_shared_f32(sScales_addr + k0_loc * Int32(4))
                sc1 = ld_shared_f32(sScales_addr + k1_loc * Int32(4))
                if k1_loc < lim0:
                    mx_sc0 = fmax_f32(mx_sc0, fmax_f32(fabs_f32(sc0), fabs_f32(sc1)))
                elif k0_loc < lim0:
                    mx_sc0 = fmax_f32(mx_sc0, fabs_f32(sc0))
                if k1_loc < lim1:
                    mx_sc1 = fmax_f32(mx_sc1, fmax_f32(fabs_f32(sc0), fabs_f32(sc1)))
                elif k0_loc < lim1:
                    mx_sc1 = fmax_f32(mx_sc1, fabs_f32(sc0))
                bi: cutlass.Constexpr = nt * 4
                _store_score_pair(dst_r0, in_bank_k0 + k0_loc, acc_arr[bi + 0] * sc0, acc_arr[bi + 1] * sc1, k0_loc, k1_loc, lim0, r0_8b)
                _store_score_pair(dst_r1, in_bank_k0 + k0_loc, acc_arr[bi + 2] * sc0, acc_arr[bi + 3] * sc1, k0_loc, k1_loc, lim1, r1_8b)

            c0_m = (abs_b0 * mx_sc0) if row0_in_seq else Float32(0.0)
            c1_m = (abs_b1 * mx_sc1) if row1_in_seq else Float32(0.0)
            c0_m = fmax_f32(c0_m, Float32(cute.arch.shuffle_sync_bfly(c0_m, offset=1)))
            c0_m = fmax_f32(c0_m, Float32(cute.arch.shuffle_sync_bfly(c0_m, offset=2)))
            c1_m = fmax_f32(c1_m, Float32(cute.arch.shuffle_sync_bfly(c1_m, offset=1)))
            c1_m = fmax_f32(c1_m, Float32(cute.arch.shuffle_sync_bfly(c1_m, offset=2)))
            cute.arch.sync_threads()
            if ltid == Int32(0):
                st_shared_f32(sK_addr + (row0_loc * Int32(4) + warp_k) * Int32(4), c0_m)
                st_shared_f32(sK_addr + (row1_loc * Int32(4) + warp_k) * Int32(4), c1_m)
            cute.arch.sync_threads()
            if tid < Int32(self.MED_BQ) and (((seq_mask >> Uint32(tid)) & Uint32(1)) != Uint32(0)):
                rmx = Float32(0.0)
                for sj in cutlass.range_constexpr(4):
                    rmx = fmax_f32(rmx, ld_shared_f32(sK_addr + (tid * Int32(4) + Int32(sj)) * Int32(4)))
                rmx = fmax_f32(rmx if rmx == rmx else Float32(0.0), Float32(0.0))
                r_abs_w = Int64(r_base + tid)
                if offset == Int32(0):
                    st_global_f32(Int64(values.toint()) + (r_abs_w * Int64(TOPK) + Int64(k_tile)) * Int64(4), rmx)
                elif rows <= Int32(512):
                    red_max_global_u32(
                        Int64(selected.toint()) + (r_abs_w * Int64(UNION) + Int64(2051)) * Int64(4),
                        Uint32(0) if rmx == Float32(0.0) else f32_to_raw_bits(rmx),
                    )
                else:
                    red_max_global_u32(
                        Int64(values_alt.toint()) + (r_abs_w * Int64(TOPK) + Int64(2)) * Int64(4),
                        Uint32(0) if rmx == Float32(0.0) else f32_to_raw_bits(rmx),
                    )

            rem_mask = rem_mask ^ seq_mask
            if rem_mask != Uint32(0):
                cute.arch.sync_threads()

    @cute.jit
    def _score_full_head_mma_8nt(
        self, sQ_full: Int32, sK_addr: Int32, qr_smem: Int32, a_half: Int32, qr_xor: Int32,
        k_tok_base: Int32, k_r: Int32, k_m: Int32, sc_arr,
    ):
        """Full 128-dim head MMA across 8 N_mma=8 tiles (64 keys): 8x Q reuse, 1 barrier/head."""
        for idx_s in cutlass.range_constexpr(32):
            sc_arr[idx_s] = Float32(0.0)
        q_row_s = sQ_full + qr_smem * Int32(256)
        for kp in cutlass.range(4, unroll=1):
            kp4 = Int32(kp) * Int32(4)
            qa0_0, qa1_0, qa2_0, qa3_0 = ldmatrix_m8n8x4_b16(q_row_s + ((kp4 + a_half) ^ qr_xor) * Int32(16))
            qa0_1, qa1_1, qa2_1, qa3_1 = ldmatrix_m8n8x4_b16(q_row_s + ((kp4 + Int32(2) + a_half) ^ qr_xor) * Int32(16))
            for nt in cutlass.range_constexpr(8):
                k_tok = k_tok_base + Int32(nt * 8) + k_r
                kb0, kb1, kb2, kb3 = ldmatrix_m8n8x4_b16(
                    sK_addr + k_tok * Int32(256) + ((kp4 + k_m) ^ (k_tok & Int32(7))) * Int32(16)
                )
                bi: cutlass.Constexpr = nt * 4
                d0, d1, d2, d3 = sc_arr[bi + 0], sc_arr[bi + 1], sc_arr[bi + 2], sc_arr[bi + 3]
                d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, qa0_0, qa1_0, qa2_0, qa3_0, kb0, kb1)
                d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, qa0_1, qa1_1, qa2_1, qa3_1, kb2, kb3)
                sc_arr[bi + 0], sc_arr[bi + 1], sc_arr[bi + 2], sc_arr[bi + 3] = d0, d1, d2, d3

    @cute.kernel
    def score_prefill(
        self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
        positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
        logits: cute.Pointer, values: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
        selected: cute.Pointer, prefix: cute.Pointer,
        rows: Int32, offset: Int32, extent: Int32, table_stride: Int32,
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
        sQ1_addr = shared_ptr_to_u32(st.sQ1.data_ptr())
        sScales_addr = shared_ptr_to_u32(st.sScales.data_ptr())
        sLive_addr = shared_ptr_to_u32(st.sLive.data_ptr())
        sSeq_addr = shared_ptr_to_u32(st.sSeq.data_ptr())
        sActive_addr = shared_ptr_to_u32(st.sActive.data_ptr())
        mbar_ptr = st.mbar.data_ptr()
        mbar_addr = shared_ptr_to_u32(mbar_ptr)

        if tid == Int32(0):
            cute.arch.mbarrier_init(mbar_ptr, Int32(1))
            fence_mbarrier_init_release_cluster()
        if warp_id < Int32(2):
            r_loc = warp_id * Int32(32) + lane
            r_abs = r_base + r_loc
            valid_row = r_abs < rows
            r64 = Int64(r_abs)
            pos_r = Int32(positions[r64]) if valid_row else Int32(-1)
            n_r = cutlass.max(Int32(0), pos_r + Int32(1) - Int32(WINDOW))
            live_r = n_r if n_r > Int32(TOPK) else Int32(0)
            if offset == Int32(0) and Int32(k_tile) == Int32(0) and valid_row:
                prefix[r64] = live_r
            seq_r = Int32(sequence_ids[r64]) if valid_row else Int32(-1)
            st_shared_i32(sLive_addr + r_loc * Int32(4), live_r)
            st_shared_i32(sSeq_addr + r_loc * Int32(4), seq_r)
            active = Int32(1) if (valid_row and (token_k0 < live_r) and (local_k0 < extent)) else Int32(0)
            mask = ballot_sync(active)
            if lane == Int32(0):
                st_shared_u32(sActive_addr + warp_id * Int32(4), mask)
        cute.arch.sync_threads()

        rem_lo = ld_shared_u32(sActive_addr)
        rem_hi = ld_shared_u32(sActive_addr + Int32(4))
        if (rem_lo | rem_hi) == Uint32(0):
            _exit_thread()

        w_base_ptr = Int64(weights.toint())
        q_base_ptr = Int64(query.toint())
        cache_base_ptr = Int64(cache.toint())

        cp_row0 = tid >> Int32(4)
        cp_ch = tid & Int32(15)
        cp_pred0 = Int32(1) if (r_base + cp_row0) < rows else Int32(0)
        cp_pred1 = Int32(1) if (r_base + cp_row0 + Int32(32)) < rows else Int32(0)
        cp_q_g0 = q_base_ptr + Int64(r_base + cp_row0) * Int64(64 * 128 * 2) + Int64(cp_ch * 16)
        cp_q_s0 = cp_row0 * Int32(256) + (cp_ch ^ (cp_row0 & Int32(7))) * Int32(16)

        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_half = (lane >> Int32(4)) & Int32(1)
        qr_smem = warp_q * Int32(16) + a_row
        qr_xor = qr_smem & Int32(7)
        k_r = lane & Int32(7)
        k_m = lane >> Int32(3)

        row0_loc = warp_q * Int32(16) + gid
        row1_loc = row0_loc + Int32(8)
        row0_abs = r_base + row0_loc
        row1_abs = r_base + row1_loc
        k_tok_base = warp_k * Int32(64)

        mbar_phase = Int32(0)
        sc_arr = cute.make_rmem_tensor((32,), Float32)
        acc_arr = cute.make_rmem_tensor((32,), Float32)

        while (rem_lo | rem_hi) != Uint32(0):
            first_r = ctz_u32(rem_lo) if rem_lo != Uint32(0) else (Int32(32) + ctz_u32(rem_hi))
            cur_seq = ld_shared_i32(sSeq_addr + first_r * Int32(4))
            l_lo = ld_shared_i32(sLive_addr + lane * Int32(4))
            s_lo = ld_shared_i32(sSeq_addr + lane * Int32(4))
            in_lo = Int32(1) if ((((rem_lo >> Uint32(lane)) & Uint32(1)) != Uint32(0)) and s_lo == cur_seq) else Int32(0)
            seq_lo = ballot_sync(in_lo)
            mx_lo = l_lo if in_lo != Int32(0) else Int32(0)

            l_hi = ld_shared_i32(sLive_addr + (lane + Int32(32)) * Int32(4))
            s_hi = ld_shared_i32(sSeq_addr + (lane + Int32(32)) * Int32(4))
            in_hi = Int32(1) if ((((rem_hi >> Uint32(lane)) & Uint32(1)) != Uint32(0)) and s_hi == cur_seq) else Int32(0)
            seq_hi = ballot_sync(in_hi)
            mx_hi = l_hi if in_hi != Int32(0) else Int32(0)

            max_live_seq = cutlass.max(mx_lo, mx_hi)
            for sh in cutlass.range_constexpr(5):
                max_live_seq = cutlass.max(max_live_seq, Int32(cute.arch.shuffle_sync_bfly(max_live_seq, offset=1 << sh)))
            valid_k = cutlass.min(cutlass.min(max_live_seq - token_k0, extent - local_k0), Int32(self.PREFILL_BK))

            cp_async4_shared_global_pred(sQ0_addr + cp_q_s0, cp_q_g0, cp_pred0)
            cp_async4_shared_global_pred(sQ0_addr + cp_q_s0 + Int32(32 * 256), cp_q_g0 + Int64(32 * 64 * 128 * 2), cp_pred1)
            cute.arch.cp_async_commit_group()

            pg = Int64(pages[Int64(cur_seq) * Int64(table_stride) + Int64(token_k0 // Int32(PAGE))])
            src_base = cache_base_ptr + (pg * Int64(PAGE) + Int64(token_k0 & Int32(PAGE - 1))) * Int64(132)
            use_tma = ((src_base & Int64(15)) == Int64(0)) and ((valid_k & Int32(3)) == Int32(0))
            if use_tma:
                if tid == Int32(0):
                    tx = valid_k * Int32(132)
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, tx)
                    cp_async_bulk_g2s_mbar(sK_addr, src_base, tx, mbar_addr)
                cute.arch.mbarrier_wait(mbar_ptr, phase=mbar_phase)
                mbar_phase = mbar_phase ^ Int32(1)
            else:
                total_u32 = valid_k * Int32(33)
                idx_u = tid
                while idx_u < total_u32:
                    st_shared_u32(sK_addr + idx_u * Int32(4), ld_global_nc_u32(src_base + Int64(idx_u) * Int64(4)))
                    idx_u = idx_u + Int32(512)
                cute.arch.sync_threads()

            k_tok_u = tid >> Int32(1)
            k_half_u = tid & Int32(1)
            r_raw = cute.make_rmem_tensor((16,), Uint32)
            if k_tok_u < valid_k:
                raw_p = sK_addr + k_tok_u * Int32(132) + k_half_u * Int32(64)
                for qv in cutlass.range_constexpr(16):
                    r_raw[qv] = ld_shared_u32(raw_p + Int32(qv * 4))
                if k_half_u == Int32(0):
                    st_shared_f32(sScales_addr + k_tok_u * Int32(4), ld_shared_f32(sK_addr + k_tok_u * Int32(132) + Int32(128)))
            else:
                for qv in cutlass.range_constexpr(16):
                    r_raw[qv] = Uint32(0)
                if k_half_u == Int32(0):
                    st_shared_f32(sScales_addr + k_tok_u * Int32(4), Float32(0.0))
            cute.arch.sync_threads()

            k_dst_row = sK_addr + k_tok_u * Int32(256)
            k_xor_u = k_tok_u & Int32(7)
            for c_i in cutlass.range_constexpr(8):
                b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(r_raw[c_i * 2])
                b2, b3 = fp8x4_e4m3_to_bfloat2x2_native_sm120(r_raw[c_i * 2 + 1])
                ch_k = k_half_u * Int32(8) + Int32(c_i)
                st_shared_v4_u32(k_dst_row + (ch_k ^ k_xor_u) * Int32(16), b0, b1, b2, b3)

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            for idx_a in cutlass.range_constexpr(32):
                acc_arr[idx_a] = Float32(0.0)
            abs_b0 = Float32(0.0)
            abs_b1 = Float32(0.0)

            for h in cutlass.range(64, unroll=1):
                h_cur = Int32(h)
                h_nxt = h_cur + Int32(1)
                sQ_cur = sQ0_addr if (h_cur & Int32(1)) == Int32(0) else sQ1_addr
                sQ_nxt = sQ1_addr if (h_cur & Int32(1)) == Int32(0) else sQ0_addr
                if h_nxt < Int32(64):
                    hn_off = Int64(h_nxt) * Int64(256)
                    cp_async4_shared_global_pred(sQ_nxt + cp_q_s0, cp_q_g0 + hn_off, cp_pred0)
                    cp_async4_shared_global_pred(sQ_nxt + cp_q_s0 + Int32(32 * 256), cp_q_g0 + Int64(32 * 64 * 128 * 2) + hn_off, cp_pred1)
                    cute.arch.cp_async_commit_group()

                w0_v = ld_global_nc_f32(w_base_ptr + (Int64(row0_abs) * Int64(64) + Int64(h_cur)) * Int64(4)) if row0_abs < rows else Float32(0.0)
                w1_v = ld_global_nc_f32(w_base_ptr + (Int64(row1_abs) * Int64(64) + Int64(h_cur)) * Int64(4)) if row1_abs < rows else Float32(0.0)
                self._score_full_head_mma_8nt(sQ_cur, sK_addr, qr_smem, a_half, qr_xor, k_tok_base, k_r, k_m, sc_arr)
                m0_h = Float32(0.0)
                m1_h = Float32(0.0)
                for nt in cutlass.range_constexpr(8):
                    bi: cutlass.Constexpr = nt * 4
                    p00 = fmax_f32(sc_arr[bi + 0], Float32(0.0))
                    p01 = fmax_f32(sc_arr[bi + 1], Float32(0.0))
                    p10 = fmax_f32(sc_arr[bi + 2], Float32(0.0))
                    p11 = fmax_f32(sc_arr[bi + 3], Float32(0.0))
                    acc_arr[bi + 0] = acc_arr[bi + 0] + p00 * w0_v
                    acc_arr[bi + 1] = acc_arr[bi + 1] + p01 * w0_v
                    acc_arr[bi + 2] = acc_arr[bi + 2] + p10 * w1_v
                    acc_arr[bi + 3] = acc_arr[bi + 3] + p11 * w1_v
                    m0_h = fmax_f32(m0_h, fmax_f32(p00, p01))
                    m1_h = fmax_f32(m1_h, fmax_f32(p10, p11))
                abs_b0 = abs_b0 + m0_h * fabs_f32(w0_v)
                abs_b1 = abs_b1 + m1_h * fabs_f32(w1_v)

                if h_nxt < Int32(64):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

            bank = local_k0 >> Int32(11)
            in_bank_k0 = local_k0 & Int32(SELECT_CHUNK - 1)
            logits_base = Int64(logits.toint())
            va_base = Int64(values_alt.toint())
            ia_base = Int64(indices_alt.toint())
            sel_base = Int64(selected.toint())
            r0_in = (((seq_lo >> Uint32(row0_loc)) & Uint32(1)) != Uint32(0)) if row0_loc < Int32(32) else (((seq_hi >> Uint32(row0_loc - Int32(32))) & Uint32(1)) != Uint32(0))
            r1_in = (((seq_lo >> Uint32(row1_loc)) & Uint32(1)) != Uint32(0)) if row1_loc < Int32(32) else (((seq_hi >> Uint32(row1_loc - Int32(32))) & Uint32(1)) != Uint32(0))
            live0 = ld_shared_i32(sLive_addr + row0_loc * Int32(4)) if r0_in else Int32(0)
            live1 = ld_shared_i32(sLive_addr + row1_loc * Int32(4)) if r1_in else Int32(0)
            lim0 = cutlass.min(live0 - token_k0, extent - local_k0) if r0_in else Int32(0)
            lim1 = cutlass.min(live1 - token_k0, extent - local_k0) if r1_in else Int32(0)
            dst_r0 = _select_bank_row_ptr(logits_base, va_base, ia_base, sel_base, Int64(row0_abs), bank)
            dst_r1 = _select_bank_row_ptr(logits_base, va_base, ia_base, sel_base, Int64(row1_abs), bank)
            r0_8b = (dst_r0 & Int64(7)) == Int64(0)
            r1_8b = (dst_r1 & Int64(7)) == Int64(0)
            mx_sc0 = Float32(0.0)
            mx_sc1 = Float32(0.0)
            for nt in cutlass.range_constexpr(8):
                k0_loc = k_tok_base + Int32(nt * 8) + ltid * Int32(2)
                k1_loc = k0_loc + Int32(1)
                sc0 = ld_shared_f32(sScales_addr + k0_loc * Int32(4))
                sc1 = ld_shared_f32(sScales_addr + k1_loc * Int32(4))
                if k1_loc < lim0:
                    mx_sc0 = fmax_f32(mx_sc0, fmax_f32(fabs_f32(sc0), fabs_f32(sc1)))
                elif k0_loc < lim0:
                    mx_sc0 = fmax_f32(mx_sc0, fabs_f32(sc0))
                if k1_loc < lim1:
                    mx_sc1 = fmax_f32(mx_sc1, fmax_f32(fabs_f32(sc0), fabs_f32(sc1)))
                elif k0_loc < lim1:
                    mx_sc1 = fmax_f32(mx_sc1, fabs_f32(sc0))
                bi: cutlass.Constexpr = nt * 4
                _store_score_pair(dst_r0, in_bank_k0 + k0_loc, acc_arr[bi + 0] * sc0, acc_arr[bi + 1] * sc1, k0_loc, k1_loc, lim0, r0_8b)
                _store_score_pair(dst_r1, in_bank_k0 + k0_loc, acc_arr[bi + 2] * sc0, acc_arr[bi + 3] * sc1, k0_loc, k1_loc, lim1, r1_8b)

            c0_p = (abs_b0 * mx_sc0) if r0_in else Float32(0.0)
            c1_p = (abs_b1 * mx_sc1) if r1_in else Float32(0.0)
            c0_p = fmax_f32(c0_p, Float32(cute.arch.shuffle_sync_bfly(c0_p, offset=1)))
            c0_p = fmax_f32(c0_p, Float32(cute.arch.shuffle_sync_bfly(c0_p, offset=2)))
            c1_p = fmax_f32(c1_p, Float32(cute.arch.shuffle_sync_bfly(c1_p, offset=1)))
            c1_p = fmax_f32(c1_p, Float32(cute.arch.shuffle_sync_bfly(c1_p, offset=2)))
            cute.arch.sync_threads()
            if ltid == Int32(0):
                st_shared_f32(sK_addr + (row0_loc * Int32(4) + warp_k) * Int32(4), c0_p)
                st_shared_f32(sK_addr + (row1_loc * Int32(4) + warp_k) * Int32(4), c1_p)
            cute.arch.sync_threads()
            if tid < Int32(self.PREFILL_BQ):
                in_this = (((seq_lo >> Uint32(tid)) & Uint32(1)) != Uint32(0)) if tid < Int32(32) else (((seq_hi >> Uint32(tid - Int32(32))) & Uint32(1)) != Uint32(0))
                if in_this:
                    rmx = Float32(0.0)
                    for sj in cutlass.range_constexpr(4):
                        rmx = fmax_f32(rmx, ld_shared_f32(sK_addr + (tid * Int32(4) + Int32(sj)) * Int32(4)))
                    rmx = fmax_f32(rmx if rmx == rmx else Float32(0.0), Float32(0.0))
                    r_abs_w = Int64(r_base + tid)
                    if offset == Int32(0):
                        st_global_f32(Int64(values.toint()) + (r_abs_w * Int64(TOPK) + Int64(k_tile)) * Int64(4), rmx)
                    elif rows <= Int32(512):
                        red_max_global_u32(
                            Int64(selected.toint()) + (r_abs_w * Int64(UNION) + Int64(2051)) * Int64(4),
                            Uint32(0) if rmx == Float32(0.0) else f32_to_raw_bits(rmx),
                        )
                    else:
                        red_max_global_u32(
                            Int64(values_alt.toint()) + (r_abs_w * Int64(TOPK) + Int64(2)) * Int64(4),
                            Uint32(0) if rmx == Float32(0.0) else f32_to_raw_bits(rmx),
                        )

            rem_lo = rem_lo ^ seq_lo
            rem_hi = rem_hi ^ seq_hi
            if (rem_lo | rem_hi) != Uint32(0):
                cute.arch.sync_threads()

    @cute.jit
    def _radix_select_pivot_512t(
        self, sKey_addr: Int32, total_n: Int32, sHist_addr: Int32, sWsum_addr: Int32, sMeta_addr: Int32,
        tid: Int32, warp: Int32, lane: Int32,
    ) -> Uint32:
        """3-pass (11-11-10 bit) 512-thread radix select with early exit when ``cur_cnt == 1``."""
        pref = Uint32(0)
        rem_k = Int32(TOPK)
        cur_cnt = total_n
        pivot_found = Int32(0)
        pivot_key = Uint32(0)
        shifts = (21, 10, 0)
        nbins_list = (2048, 2048, 1024)
        bmasks = (0x7FF, 0x7FF, 0x3FF)
        pmasks = (0x0, 0xFFE00000, 0xFFFFFC00)
        for rd in cutlass.range_constexpr(3):
            if pivot_found == Int32(0):
                shift: cutlass.Constexpr = shifts[rd]
                nbins: cutlass.Constexpr = nbins_list[rd]
                bmask: cutlass.Constexpr = bmasks[rd]
                pmask: cutlass.Constexpr = pmasks[rd]
                st_shared_v4_u32(sHist_addr + tid * Int32(16), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                cute.arch.sync_threads()
                idx_c = tid
                while idx_c < total_n:
                    kv = ld_shared_u32(sKey_addr + idx_c * Int32(4))
                    if cutlass.const_expr(rd == 0) or ((kv & Uint32(pmask)) == pref):
                        b = Int32((kv >> Uint32(shift)) & Uint32(bmask))
                        red_add_shared_i32(sHist_addr + b * Int32(4), Int32(1))
                    idx_c = idx_c + Int32(512)
                cute.arch.sync_threads()
                _block_find_radix_bin_2048_512t(sHist_addr, rem_k, nbins, tid, warp, lane, sWsum_addr, sMeta_addr)
                win_b = ld_shared_i32(sMeta_addr + Int32(4))
                rem_k = ld_shared_i32(sMeta_addr + Int32(8))
                cur_cnt = ld_shared_i32(sMeta_addr + Int32(12))
                pref = pref | (Uint32(win_b) << Uint32(shift))
                if cutlass.const_expr(rd < 2) and cur_cnt == Int32(1):
                    full_mask: cutlass.Constexpr = (0xFFFFFFFF << shift) & 0xFFFFFFFF
                    idx_c = tid
                    while idx_c < total_n:
                        kv = ld_shared_u32(sKey_addr + idx_c * Int32(4))
                        if (kv & Uint32(full_mask)) == pref:
                            st_shared_u32(sMeta_addr + Int32(40), kv)
                        idx_c = idx_c + Int32(512)
                    cute.arch.sync_threads()
                    pivot_key = ld_shared_u32(sMeta_addr + Int32(40))
                    pivot_found = Int32(1)
        if pivot_found == Int32(0):
            pivot_key = pref
        return pivot_key

    @cute.jit
    def _exact_f64_score_512t(
        self, query_row_ptr: Int64, weights_row_ptr: Int64, cache_base: Int64, cache1_base: Int64,
        pages: cute.Pointer, seq: Int32, table_stride: Int32, logical_id: Int32,
        k64_ptr, red_ptr, tid: Int32,
    ) -> Float64:
        """Exact FP64 ``(relu(q @ k) * w).sum()`` across 512 threads (2 barriers/candidate)."""
        slot = _physical(pages, seq, table_stride, logical_id)
        if cutlass.const_expr(self.parity):
            cache_base = cache1_base if (slot & Int64(PAGE)) != Int64(0) else cache_base
            slot = (slot // Int64(2 * PAGE)) * Int64(PAGE) + slot % Int64(PAGE)
        rec_addr = cache_base + slot * Int64(132)
        if tid < Int32(32):
            k_sc = Float64(ld_global_nc_f32(rec_addr + Int64(128)))
            w4 = ld_global_nc_u32(rec_addr + Int64(tid * 4))
            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w4)
            k64_ptr[tid * Int32(4) + Int32(0)] = Float64(_bf16_lo(b0)) * k_sc
            k64_ptr[tid * Int32(4) + Int32(1)] = Float64(_bf16_hi(b0)) * k_sc
            k64_ptr[tid * Int32(4) + Int32(2)] = Float64(_bf16_lo(b1)) * k_sc
            k64_ptr[tid * Int32(4) + Int32(3)] = Float64(_bf16_hi(b1)) * k_sc
        cute.arch.sync_threads()

        h = tid >> Int32(3)
        sub8 = tid & Int32(7)
        q_h_ptr = query_row_ptr + Int64(h) * Int64(256) + Int64(sub8 * 32)
        acc = Float64(0.0)
        for v_i in cutlass.range_constexpr(2):
            q0, q1, q2, q3 = ld_global_nc_v4_u32(q_h_ptr + Int64(v_i * 16))
            d_base = sub8 * Int32(16) + Int32(v_i * 8)
            acc = acc + Float64(_bf16_lo(q0)) * k64_ptr[d_base + Int32(0)] + Float64(_bf16_hi(q0)) * k64_ptr[d_base + Int32(1)]
            acc = acc + Float64(_bf16_lo(q1)) * k64_ptr[d_base + Int32(2)] + Float64(_bf16_hi(q1)) * k64_ptr[d_base + Int32(3)]
            acc = acc + Float64(_bf16_lo(q2)) * k64_ptr[d_base + Int32(4)] + Float64(_bf16_hi(q2)) * k64_ptr[d_base + Int32(5)]
            acc = acc + Float64(_bf16_lo(q3)) * k64_ptr[d_base + Int32(6)] + Float64(_bf16_hi(q3)) * k64_ptr[d_base + Int32(7)]

        acc = acc + shfl_bfly_f64(acc, 1)
        acc = acc + shfl_bfly_f64(acc, 2)
        acc = acc + shfl_bfly_f64(acc, 4)
        if sub8 == Int32(0):
            rel = acc if acc > Float64(0.0) else Float64(0.0)
            w_h = Float64(ld_global_nc_f32(weights_row_ptr + Int64(h * 4)))
            red_ptr[h] = rel * w_h
        cute.arch.sync_threads()

        if tid == Int32(0):
            s_tot = Float64(0.0)
            for hh in cutlass.range(64, unroll=1):
                s_tot = s_tot + red_ptr[Int32(hh)]
            red_ptr[Int32(64)] = s_tot
        cute.arch.sync_threads()
        res64 = red_ptr[Int32(64)]
        return res64 if res64 == res64 else Float64(-1.0e300)

    @cute.jit
    def _resolve_wide_band(
        self,
        query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer, cache1: cute.Pointer,
        sequence_ids: cute.Pointer, pages: cute.Pointer, indices: cute.Pointer,
        row: Int64, total_n: Int32, n_hi: Int32, hi_key: Uint32, lo_key: Uint32,
        table_stride: Int32, sKey_addr: Int32, sNewId_addr: Int32,
        sHist_ptr, sHist_addr: Int32, sWinBits_addr: Int32, sBandBits_addr: Int32,
        sWsum_addr: Int32, sMeta_addr: Int32, k64_ptr, red64_ptr,
        tid: Int32, warp: Int32, lane: Int32,
        *,
        block_threads: cutlass.Constexpr,
        has_indirection: cutlass.Constexpr,
    ):
        """Exact FP64 16-bin radix + deterministic logical-ID tie-break for wide near-tie bands."""
        n_words = (total_n + Int32(31)) >> Int32(5)
        n_iters_w = (total_n + Int32(block_threads - 1)) // Int32(block_threads)
        for it_w in range(n_iters_w):
            idx_w = it_w * Int32(block_threads) + tid
            is_w = Int32(0)
            is_b = Int32(0)
            if idx_w < total_n:
                kv = ld_shared_u32(sKey_addr + idx_w * Int32(4))
                if kv < hi_key:
                    is_w = Int32(1)
                elif kv <= lo_key:
                    is_b = Int32(1)
            bm_w = ballot_sync(is_w)
            bm_b = ballot_sync(is_b)
            if lane == Int32(0) and idx_w < total_n:
                w_off = (idx_w >> Int32(5)) * Int32(4)
                st_shared_u32(sWinBits_addr + w_off, bm_w)
                st_shared_u32(sBandBits_addr + w_off, bm_b)
        cute.arch.sync_threads()

        rem_need = Int32(TOPK) - n_hi
        if rem_need > Int32(0):
            q_row_ptr = Int64(query.toint()) + row * Int64(64 * 128 * 2)
            w_row_ptr = Int64(weights.toint()) + row * Int64(64 * 4)
            if tid < Int32(64):
                wb = ld_global_nc_u32(w_row_ptr + Int64(tid * 4))
                st_shared_i32(sHist_addr + tid * Int32(4), Int32(1) if (wb & Uint32(0x7FFFFFFF)) != Uint32(0) else Int32(0))
            if tid == Int32(0):
                st_shared_i32(sMeta_addr + Int32(56), Int32(0))
            cute.arch.sync_threads()
            q_act = Int32(0)
            idx_q = tid
            while idx_q < Int32(4096):
                hq = idx_q >> Int32(6)
                if ld_shared_i32(sHist_addr + hq * Int32(4)) != Int32(0):
                    qu = ld_global_nc_u32(q_row_ptr + Int64(idx_q * 4))
                    if (qu & Uint32(0x7FFF7FFF)) != Uint32(0):
                        q_act = Int32(1)
                idx_q = idx_q + Int32(block_threads)
            if ballot_sync(q_act) != Uint32(0):
                if lane == Int32(0):
                    red_or_shared_u32(sMeta_addr + Int32(56), Uint32(1))
            cute.arch.sync_threads()
            has_active_score = ld_shared_i32(sMeta_addr + Int32(56)) != Int32(0)

            min_u64 = Uint64(0)
            max_u64 = Uint64(0xFFFFFFFFFFFFFFFF)
            bin_minmax_ptr = cute.recast_ptr(sHist_ptr, dtype=Uint64) + Int32(8)
            nib_addr = sHist_addr + Int32(512)
            if has_active_score:
                seq = Int32(sequence_ids[row])
                cache_base = Int64(cache.toint())
                while rem_need > Int32(0) and min_u64 < max_u64:
                    diff = min_u64 ^ max_u64
                    msb = Int32(63) - clz_u64(diff)
                    shift = (msb - Int32(3)) if msb >= Int32(3) else Int32(0)
                    if tid < Int32(16):
                        st_shared_i32(sHist_addr + tid * Int32(4), Int32(0))
                        bin_minmax_ptr[tid] = Uint64(0xFFFFFFFFFFFFFFFF)
                        bin_minmax_ptr[Int32(16) + tid] = Uint64(0)
                    cute.arch.sync_threads()

                    for w_i in range(n_words):
                        cur = ld_shared_u32(sBandBits_addr + w_i * Int32(4))
                        if cur != Uint32(0):
                            if tid == Int32(0):
                                st_shared_v4_u32(nib_addr + w_i * Int32(16), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                            while cur != Uint32(0):
                                bit = ctz_u32(cur)
                                cur = cur & (cur - Uint32(1))
                                pos_b = w_i * Int32(32) + bit
                                lid_b = pos_b if cutlass.const_expr(not has_indirection) else (
                                    Int32(indices[row * Int64(TOPK) + Int64(pos_b)])
                                    if pos_b < Int32(TOPK)
                                    else ld_shared_i32(sNewId_addr + (pos_b - Int32(TOPK)) * Int32(4))
                                )
                                if cutlass.const_expr(block_threads == 512):
                                    sc64 = self._exact_f64_score_512t(
                                        q_row_ptr, w_row_ptr, cache_base, Int64(cache1.toint()), pages, seq, table_stride, lid_b,
                                        k64_ptr, red64_ptr, tid,
                                    )
                                else:
                                    sc64 = self._exact_f64_score(
                                        q_row_ptr, w_row_ptr, cache_base, pages, seq, table_stride, lid_b,
                                        k64_ptr, red64_ptr, tid,
                                    )
                                uk = _f64_to_desc_sortable_u64(sc64)
                                nib = Int32((uk >> Uint64(shift)) & Uint64(15))
                                if tid == Int32(0):
                                    c_a = sHist_addr + nib * Int32(4)
                                    st_shared_i32(c_a, ld_shared_i32(c_a) + Int32(1))
                                    if uk < Uint64(bin_minmax_ptr[nib]):
                                        bin_minmax_ptr[nib] = uk
                                    if uk > Uint64(bin_minmax_ptr[Int32(16) + nib]):
                                        bin_minmax_ptr[Int32(16) + nib] = uk
                                    sh4 = Uint32((bit & Int32(7)) * Int32(4))
                                    q_w = bit >> Int32(3)
                                    n_a = nib_addr + w_i * Int32(16) + q_w * Int32(4)
                                    st_shared_u32(n_a, ld_shared_u32(n_a) | (Uint32(nib) << sh4))
                    cute.arch.sync_threads()

                    if warp == Int32(0):
                        cnt_b = ld_shared_i32(sHist_addr + lane * Int32(4)) if lane < Int32(16) else Int32(0)
                        c_hi = cnt_b
                        for sh in cutlass.range_constexpr(4):
                            off: cutlass.Constexpr = 1 << sh
                            up = Int32(cute.arch.shuffle_sync_up(c_hi, offset=off))
                            if lane >= Int32(off):
                                c_hi = c_hi + up
                        c_lo = c_hi - cnt_b
                        if lane < Int32(16) and c_lo < rem_need and c_hi >= rem_need:
                            st_shared_i32(sMeta_addr + Int32(4), lane)
                            st_shared_i32(sMeta_addr + Int32(8), rem_need - c_lo)
                            st_shared_i32(sMeta_addr + Int32(12), Int32(1) if c_hi == rem_need else Int32(0))
                    cute.arch.sync_threads()

                    win_b = ld_shared_i32(sMeta_addr + Int32(4))
                    rem_next = ld_shared_i32(sMeta_addr + Int32(8))
                    exact_full_bin = ld_shared_i32(sMeta_addr + Int32(12)) != Int32(0)

                    if tid < n_words:
                        old_band = ld_shared_u32(sBandBits_addr + tid * Int32(4))
                        if old_band != Uint32(0):
                            nw0, nw1, nw2, nw3 = ld_shared_v4_u32(nib_addr + tid * Int32(16))
                            add_w = Uint32(0)
                            new_b = Uint32(0)
                            cur = old_band
                            while cur != Uint32(0):
                                bit = ctz_u32(cur)
                                cur = cur & (cur - Uint32(1))
                                q_w = bit >> Int32(3)
                                sh4 = Uint32((bit & Int32(7)) * Int32(4))
                                w_val = nw0 if q_w == Int32(0) else (nw1 if q_w == Int32(1) else (nw2 if q_w == Int32(2) else nw3))
                                nib = Int32((w_val >> sh4) & Uint32(15))
                                bit_m = Uint32(1) << Uint32(bit)
                                if nib < win_b or (exact_full_bin and nib == win_b):
                                    add_w = add_w | bit_m
                                elif nib == win_b:
                                    new_b = new_b | bit_m
                            if add_w != Uint32(0):
                                w_off = tid * Int32(4)
                                st_shared_u32(sWinBits_addr + w_off, ld_shared_u32(sWinBits_addr + w_off) | add_w)
                            st_shared_u32(sBandBits_addr + tid * Int32(4), new_b)

                    if exact_full_bin:
                        rem_need = Int32(0)
                    else:
                        rem_need = rem_next
                        min_u64 = Uint64(bin_minmax_ptr[win_b])
                        max_u64 = Uint64(bin_minmax_ptr[Int32(16) + win_b])
                    cute.arch.sync_threads()

            if rem_need > Int32(0):
                id_pref = Uint32(0)
                id_rem = rem_need
                if cutlass.const_expr(block_threads == 512):
                    for rd in cutlass.range_constexpr(2):
                        shift_id: cutlass.Constexpr = 11 - rd * 11
                        mask_id: cutlass.Constexpr = (0xFFFFFFFF << (22 - rd * 11)) & 0xFFFFFFFF
                        st_shared_v4_u32(sHist_addr + tid * Int32(16), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                        cute.arch.sync_threads()
                        idx_c = tid
                        while idx_c < total_n:
                            act = (ld_shared_u32(sBandBits_addr + (idx_c >> Int32(5)) * Int32(4)) >> Uint32(idx_c & Int32(31))) & Uint32(1)
                            if act != Uint32(0):
                                lid = Uint32(idx_c) if cutlass.const_expr(not has_indirection) else (
                                    Uint32(Int32(indices[row * Int64(TOPK) + Int64(idx_c)]))
                                    if idx_c < Int32(TOPK)
                                    else Uint32(ld_shared_i32(sNewId_addr + (idx_c - Int32(TOPK)) * Int32(4)))
                                )
                                if cutlass.const_expr(rd == 0) or ((lid & Uint32(mask_id)) == id_pref):
                                    b = Int32((lid >> Uint32(shift_id)) & Uint32(0x7FF))
                                    red_add_shared_i32(sHist_addr + b * Int32(4), Int32(1))
                            idx_c = idx_c + Int32(512)
                        cute.arch.sync_threads()
                        _block_find_radix_bin_2048_512t(sHist_addr, id_rem, 2048, tid, warp, lane, sWsum_addr, sMeta_addr)
                        win_id = ld_shared_i32(sMeta_addr + Int32(4))
                        id_rem = ld_shared_i32(sMeta_addr + Int32(8))
                        id_pref = id_pref | (Uint32(win_id) << Uint32(shift_id))
                else:
                    for rd in cutlass.range_constexpr(3):
                        shift_id: cutlass.Constexpr = 16 - rd * 8
                        mask_id: cutlass.Constexpr = (0xFFFFFFFF << (24 - rd * 8)) & 0xFFFFFFFF
                        st_shared_i32(sHist_addr + tid * Int32(4), Int32(0))
                        cute.arch.sync_threads()
                        idx_c = tid
                        while idx_c < total_n:
                            act = (ld_shared_u32(sBandBits_addr + (idx_c >> Int32(5)) * Int32(4)) >> Uint32(idx_c & Int32(31))) & Uint32(1)
                            if act != Uint32(0):
                                lid = Uint32(Int32(indices[row * Int64(TOPK) + Int64(idx_c)])) if idx_c < Int32(TOPK) else Uint32(ld_shared_i32(sNewId_addr + (idx_c - Int32(TOPK)) * Int32(4)))
                                if cutlass.const_expr(rd == 0) or ((lid & Uint32(mask_id)) == id_pref):
                                    b = Int32((lid >> Uint32(shift_id)) & Uint32(0xFF))
                                    red_add_shared_i32(sHist_addr + b * Int32(4), Int32(1))
                            idx_c = idx_c + Int32(256)
                        cute.arch.sync_threads()
                        _block_prefix_sum_256(sHist_addr, tid, warp, lane, sWsum_addr)
                        c_lo = ld_shared_i32(sHist_addr + tid * Int32(4))
                        c_hi = ld_shared_i32(sHist_addr + (tid + Int32(1)) * Int32(4)) if tid < Int32(255) else Int32(1000000)
                        if c_lo < id_rem and c_hi >= id_rem:
                            st_shared_i32(sMeta_addr + Int32(4), tid)
                            st_shared_i32(sMeta_addr + Int32(8), id_rem - c_lo)
                        cute.arch.sync_threads()
                        win_id = ld_shared_i32(sMeta_addr + Int32(4))
                        id_rem = ld_shared_i32(sMeta_addr + Int32(8))
                        id_pref = id_pref | (Uint32(win_id) << Uint32(shift_id))
                cutoff_id = id_pref
                for it_w in range(n_iters_w):
                    idx_w = it_w * Int32(block_threads) + tid
                    is_tw = Int32(0)
                    if idx_w < total_n:
                        act = (ld_shared_u32(sBandBits_addr + (idx_w >> Int32(5)) * Int32(4)) >> Uint32(idx_w & Int32(31))) & Uint32(1)
                        if act != Uint32(0):
                            lid = Uint32(idx_w) if cutlass.const_expr(not has_indirection) else (
                                Uint32(Int32(indices[row * Int64(TOPK) + Int64(idx_w)]))
                                if idx_w < Int32(TOPK)
                                else Uint32(ld_shared_i32(sNewId_addr + (idx_w - Int32(TOPK)) * Int32(4)))
                            )
                            if lid <= cutoff_id:
                                is_tw = Int32(1)
                    bm = ballot_sync(is_tw)
                    if lane == Int32(0) and idx_w < total_n and bm != Uint32(0):
                        w_off = (idx_w >> Int32(5)) * Int32(4)
                        st_shared_u32(sWinBits_addr + w_off, ld_shared_u32(sWinBits_addr + w_off) | bm)
                cute.arch.sync_threads()

    @cute.kernel
    def seed_select_8k(
        self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
        sequence_ids: cute.Pointer, pages: cute.Pointer,
        logits: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
        selected: cute.Pointer, prefix: cute.Pointer,
        values: cute.Pointer, indices: cute.Pointer,
        extent: Int32, width: Int32, table_stride: Int32, scorer_bk: Int32,
        cache1: cute.Pointer, tile_bounds: cute.Pointer,
        rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Chunk 0 selector over ``<= 8192`` scores across 512 threads with exact FP64 tie-breaking."""
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        live = Int32(prefix[row])
        if live <= Int32(0):
            _exit_thread()
        valid_new = cutlass.min(live, extent)
        if valid_new <= Int32(0):
            _exit_thread()

        smem = utils.SmemAllocator()
        st = smem.allocate(self._seed8k_storage())
        sKey_addr = shared_ptr_to_u32(st.sKey.data_ptr())
        sHist_addr = shared_ptr_to_u32(st.sHist.data_ptr())
        sWinBits_addr = shared_ptr_to_u32(st.sWinBits.data_ptr())
        sBandBits_addr = shared_ptr_to_u32(st.sBandBits.data_ptr())
        sWsum_addr = shared_ptr_to_u32(st.sWsum.data_ptr())
        sBandPos_addr = shared_ptr_to_u32(st.sBandPos.data_ptr())
        sMeta_addr = shared_ptr_to_u32(st.sMeta.data_ptr())

        if tid == Int32(0):
            st_shared_i32(sMeta_addr + Int32(52), Int32(1) if ((valid_new >= live) or (extent >= width)) else Int32(0))

        if valid_new <= Int32(TOPK):
            l_row = Int64(logits.toint()) + row * Int64(SELECT_CHUNK * 4)
            v_base = Int64(values.toint()) + row * Int64(TOPK * 4)
            i_base = Int64(indices.toint()) + row * Int64(TOPK * 4)
            meta_row_base = Int64(selected.toint()) + row * Int64(UNION * 4)
            mn = Float32(3.4028235e38)
            mx_a = Float32(0.0)
            k0 = tid * Int32(4)
            if k0 + Int32(4) <= valid_new and (((l_row | v_base | i_base) & Int64(15)) == Int64(0)):
                u0, u1, u2, u3 = ld_global_nc_v4_u32(l_row + Int64(k0 * 4))
                st_global_v4_u32(v_base + Int64(k0 * 4), u0, u1, u2, u3)
                st_global_v4_u32(i_base + Int64(k0 * 4), Uint32(k0), Uint32(k0 + Int32(1)), Uint32(k0 + Int32(2)), Uint32(k0 + Int32(3)))
                f0, f1, f2, f3 = u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3)
                mn = fmin_f32(fmin_f32(f0, f1), fmin_f32(f2, f3))
                mx_a = fmax_f32(fmax_f32(fabs_f32(f0), fabs_f32(f1)), fmax_f32(fabs_f32(f2), fabs_f32(f3)))
            else:
                for s_i in cutlass.range_constexpr(4):
                    ki = k0 + Int32(s_i)
                    if ki < valid_new:
                        fv = ld_global_nc_f32(l_row + Int64(ki * 4))
                        st_global_f32(v_base + Int64(ki * 4), fv)
                        st_global_u32(i_base + Int64(ki * 4), Uint32(ki))
                        mn = fmin_f32(mn, fv)
                        mx_a = fmax_f32(mx_a, fabs_f32(fv))
            g_mn = _block_min_f32_512t(mn, warp, lane, sWsum_addr)
            g_mx = _block_max_f32_512t(mx_a, warp, lane, sWsum_addr)
            if tid == Int32(0):
                st_global_u32(meta_row_base + Int64(2048 * 4), f32_to_raw_bits(g_mn))
                st_global_u32(meta_row_base + Int64(2049 * 4), f32_to_raw_bits(g_mx))
                st_global_u32(meta_row_base + Int64(2050 * 4), Uint32(0))
                st_global_u32(meta_row_base + Int64(2051 * 4), Uint32(0))
                st_global_u32(meta_row_base + Int64(2175 * 4), Uint32(0))
            _exit_thread()

        # Reduce chunk 0 per-tile contribution bounds before overwriting values[row].
        bound_stride: cutlass.Constexpr = _SELECT_SUPER_CHUNK // self.DECODE_BK if self.parity else TOPK
        active_tiles = (valid_new + scorer_bk - Int32(1)) // scorer_bk
        bounds_base = Int64(tile_bounds.toint()) if cutlass.const_expr(self.parity) else Int64(values.toint())
        c_loc = ld_global_nc_f32(bounds_base + (row * Int64(bound_stride) + Int64(tid)) * Int64(4)) if tid < active_tiles else Float32(0.0)
        c_loc = fmax_f32(c_loc if c_loc == c_loc else Float32(0.0), Float32(0.0))
        max_c_init = _block_max_f32_512t(c_loc, warp, lane, sWsum_addr)
        has_mixed_w_init = _row_weight_has_mixed_signs(weights, row, tid, lane, sWsum_addr)
        if tid == Int32(0):
            st_shared_i32(sMeta_addr + Int32(60), has_mixed_w_init)
            st_shared_f32(sMeta_addr + Int32(64), max_c_init)

        # Load all valid_new <= 8192 scores from 4 banks into sKey[0..valid_new-1]
        n_banks = (valid_new + Int32(SELECT_CHUNK - 1)) >> Int32(11)
        mx_loc = Float32(0.0)
        for b_id in range(n_banks):
            b_off = b_id * Int32(SELECT_CHUNK)
            b_ptr = _select_bank_row_ptr(
                Int64(logits.toint()), Int64(values_alt.toint()),
                Int64(indices_alt.toint()), Int64(selected.toint()), row, b_id,
            )
            k0 = tid * Int32(4)
            g_k0 = b_off + k0
            if (g_k0 + Int32(4) <= valid_new) and ((b_ptr & Int64(15)) == Int64(0)):
                u0, u1, u2, u3 = ld_global_nc_v4_u32(b_ptr + Int64(k0 * 4))
                f0, f1, f2, f3 = u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3)
                mx_loc = fmax_f32(mx_loc, fmax_f32(fmax_f32(fabs_f32(f0), fabs_f32(f1)), fmax_f32(fabs_f32(f2), fabs_f32(f3))))
                st_shared_v4_u32(
                    sKey_addr + g_k0 * Int32(4),
                    _f32_to_desc_sortable_u32(f0), _f32_to_desc_sortable_u32(f1),
                    _f32_to_desc_sortable_u32(f2), _f32_to_desc_sortable_u32(f3),
                )
            else:
                for s_i in cutlass.range_constexpr(4):
                    ki = k0 + Int32(s_i)
                    g_ki = b_off + ki
                    if g_ki < valid_new:
                        fv = ld_global_nc_f32(b_ptr + Int64(ki * 4))
                        mx_loc = fmax_f32(mx_loc, fabs_f32(fv))
                        st_shared_u32(sKey_addr + g_ki * Int32(4), _f32_to_desc_sortable_u32(fv))
        max_abs_init = _block_max_f32_512t(mx_loc, warp, lane, sWsum_addr)
        if tid == Int32(0):
            st_shared_f32(sMeta_addr + Int32(44), max_abs_init)

        pivot_key = self._radix_select_pivot_512t(
            sKey_addr, valid_new, sHist_addr, sWsum_addr, sMeta_addr, tid, warp, lane,
        )
        pivot_f32 = _desc_u32_to_f32(pivot_key)
        band_eps = _band_eps_from_bounds(
            pivot_f32,
            ld_shared_f32(sMeta_addr + Int32(44)),
            ld_shared_f32(sMeta_addr + Int32(64)),
            ld_shared_i32(sMeta_addr + Int32(60)),
        )
        hi_key = _f32_to_desc_sortable_u32(pivot_f32 + band_eps)
        lo_key = _f32_to_desc_sortable_u32(pivot_f32 - band_eps)

        if tid < Int32(2):
            st_shared_i32(sMeta_addr + (Int32(4) + tid) * Int32(4), Int32(0))
        cute.arch.sync_threads()

        loc_hi = Int32(0)
        n_iters_b = (valid_new + Int32(511)) >> Int32(9)
        for it_b in range(n_iters_b):
            idx_c = it_b * Int32(512) + tid
            in_band = Int32(0)
            if idx_c < valid_new:
                kv = ld_shared_u32(sKey_addr + idx_c * Int32(4))
                if kv < hi_key:
                    loc_hi = loc_hi + Int32(1)
                elif kv <= lo_key:
                    in_band = Int32(1)
            bm_b = ballot_sync(in_band)
            cnt_b = popc_u32(bm_b)
            if cnt_b != Int32(0):
                b_base = Int32(0)
                if lane == Int32(0):
                    b_base = atomic_add_shared_i32(sMeta_addr + Int32(20), cnt_b)
                b_base = Int32(cute.arch.shuffle_sync(b_base, Int32(0)))
                if in_band != Int32(0):
                    b_slot = b_base + popc_u32(bm_b & lanemask_lt())
                    if b_slot < Int32(_SELECT_BAND_CAP):
                        st_shared_i32(sBandPos_addr + b_slot * Int32(4), idx_c)
        loc_hi = warp_sum_i32(loc_hi)
        if lane == Int32(0) and loc_hi != Int32(0):
            red_add_shared_i32(sMeta_addr + Int32(16), loc_hi)
        cute.arch.sync_threads()

        n_hi = ld_shared_i32(sMeta_addr + Int32(16))
        n_band = ld_shared_i32(sMeta_addr + Int32(20))
        is_row_final = ld_shared_i32(sMeta_addr + Int32(52)) != Int32(0)
        if tid == Int32(0):
            st_shared_i32(sMeta_addr + Int32(48), Int32(TOPK))

        if (n_hi + n_band) == Int32(TOPK) or ((not is_row_final) and ((n_hi + n_band) <= Int32(TOPK + _SELECT_EXTRA_CAP))):
            if tid == Int32(0):
                st_shared_i32(sMeta_addr + Int32(48), n_hi + n_band)
            if tid < Int32(256):
                st_shared_u32(sWinBits_addr + tid * Int32(4), Uint32(0))
            cute.arch.sync_threads()
            for it_w in range(n_iters_b):
                idx_w = it_w * Int32(512) + tid
                is_win = Int32(0)
                if idx_w < valid_new:
                    if ld_shared_u32(sKey_addr + idx_w * Int32(4)) <= lo_key:
                        is_win = Int32(1)
                bm = ballot_sync(is_win)
                if lane == Int32(0) and idx_w < valid_new:
                    st_shared_u32(sWinBits_addr + (idx_w >> Int32(5)) * Int32(4), bm)
            cute.arch.sync_threads()
        elif n_band <= Int32(_SELECT_BAND_CAP) and n_hi < Int32(TOPK):
            need = Int32(TOPK) - n_hi
            seq = Int32(sequence_ids[row])
            q_row_ptr = Int64(query.toint()) + row * Int64(64 * 128 * 2)
            w_row_ptr = Int64(weights.toint()) + row * Int64(64 * 4)
            cache_base = Int64(cache.toint())
            band_f64_ptr = st.sBandF64.data_ptr()
            k64_ptr = st.sK64.data_ptr()
            red_f64_ptr = st.sRed64.data_ptr()
            for b_i in cutlass.range(n_band, unroll=1):
                lid_b = ld_shared_i32(sBandPos_addr + b_i * Int32(4))
                sc64 = self._exact_f64_score_512t(
                    q_row_ptr, w_row_ptr, cache_base, Int64(cache1.toint()), pages, seq, table_stride, lid_b,
                    k64_ptr, red_f64_ptr, tid,
                )
                if tid == Int32(0):
                    band_f64_ptr[b_i] = sc64
            cute.arch.sync_threads()

            if tid < Int32(256):
                st_shared_u32(sWinBits_addr + tid * Int32(4), Uint32(0))
            cute.arch.sync_threads()
            for it_w in range(n_iters_b):
                idx_w = it_w * Int32(512) + tid
                is_win = Int32(0)
                if idx_w < valid_new:
                    if ld_shared_u32(sKey_addr + idx_w * Int32(4)) < hi_key:
                        is_win = Int32(1)
                bm = ballot_sync(is_win)
                if lane == Int32(0) and idx_w < valid_new:
                    st_shared_u32(sWinBits_addr + (idx_w >> Int32(5)) * Int32(4), bm)
            cute.arch.sync_threads()

            if tid < n_band:
                my_sc = band_f64_ptr[tid]
                my_id = ld_shared_i32(sBandPos_addr + tid * Int32(4))
                rk = Int32(0)
                for j_b in cutlass.range(n_band, unroll=1):
                    o_sc = band_f64_ptr[j_b]
                    o_id = ld_shared_i32(sBandPos_addr + j_b * Int32(4))
                    if (o_sc > my_sc) or ((o_sc == my_sc) and (o_id < my_id)):
                        rk = rk + Int32(1)
                if rk < need:
                    red_or_shared_u32(sWinBits_addr + (my_id >> Int32(5)) * Int32(4), Uint32(1) << Uint32(my_id & Int32(31)))
            cute.arch.sync_threads()
        else:
            self._resolve_wide_band(
                query, weights, cache, cache1, sequence_ids, pages, indices,
                row, valid_new, n_hi, hi_key, lo_key, table_stride,
                sKey_addr, Int32(0), st.sHist.data_ptr(), sHist_addr,
                sWinBits_addr, sBandBits_addr, sWsum_addr, sMeta_addr,
                st.sK64.data_ptr(), st.sRed64.data_ptr(),
                tid, warp, lane, block_threads=512, has_indirection=False,
            )

        # Compact n_keep winners (2048..2108) into values/indices + extra slots in selected[2052..2171]
        v_base = Int64(values.toint()) + row * Int64(TOPK * 4)
        i_base = Int64(indices.toint()) + row * Int64(TOPK * 4)
        meta_row_base = Int64(selected.toint()) + row * Int64(UNION * 4)
        if tid == Int32(0):
            st_shared_i32(sMeta_addr + Int32(32), Int32(0))
        cute.arch.sync_threads()
        mn = Float32(3.4028235e38)
        for it_w in range(n_iters_b):
            idx_w = it_w * Int32(512) + tid
            is_win = Int32(0)
            if idx_w < valid_new:
                w_bit = (ld_shared_u32(sWinBits_addr + (idx_w >> Int32(5)) * Int32(4)) >> Uint32(idx_w & Int32(31))) & Uint32(1)
                if w_bit != Uint32(0):
                    is_win = Int32(1)
            bm = ballot_sync(is_win)
            cnt = popc_u32(bm)
            if cnt != Int32(0):
                bo = Int32(0)
                if lane == Int32(0):
                    bo = atomic_add_shared_i32(sMeta_addr + Int32(32), cnt)
                bo = Int32(cute.arch.shuffle_sync(bo, Int32(0)))
                if is_win != Int32(0):
                    dst_i = bo + popc_u32(bm & lanemask_lt())
                    fv = _desc_u32_to_f32(ld_shared_u32(sKey_addr + idx_w * Int32(4)))
                    mn = fmin_f32(mn, fv)
                    if dst_i < Int32(TOPK):
                        st_global_f32(v_base + Int64(dst_i * 4), fv)
                        st_global_u32(i_base + Int64(dst_i * 4), Uint32(idx_w))
                    else:
                        ex = dst_i - Int32(TOPK)
                        if ex < Int32(_SELECT_EXTRA_CAP):
                            st_global_u32(meta_row_base + Int64((Int32(2052) + ex) * 4), f32_to_raw_bits(fv))
                            st_global_u32(meta_row_base + Int64((Int32(2112) + ex) * 4), Uint32(idx_w))
        g_mn = _block_min_f32_512t(mn, warp, lane, sWsum_addr)
        if tid == Int32(0):
            n_keep_f = ld_shared_i32(sMeta_addr + Int32(48))
            max_abs_f = ld_shared_f32(sMeta_addr + Int32(44))
            max_c_f = ld_shared_f32(sMeta_addr + Int32(64))
            st_global_u32(meta_row_base + Int64(2048 * 4), f32_to_raw_bits(g_mn))
            st_global_u32(meta_row_base + Int64(2049 * 4), f32_to_raw_bits(max_abs_f))
            st_global_u32(meta_row_base + Int64(2050 * 4), Uint32(cutlass.max(Int32(0), n_keep_f - Int32(TOPK))))
            st_global_u32(
                meta_row_base + Int64(2051 * 4),
                Uint32(0) if max_c_f == Float32(0.0) else f32_to_raw_bits(max_c_f),
            )
            st_global_u32(meta_row_base + Int64(2175 * 4), Uint32(ld_shared_i32(sMeta_addr + Int32(60))))

    @cute.jit
    def _compact_carry_512t(
        self,
        query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer, cache1: cute.Pointer,
        sequence_ids: cute.Pointer, pages: cute.Pointer,
        values: cute.Pointer, indices: cute.Pointer, selected: cute.Pointer,
        row: Int64,
        n_extra: Int32, n_buf: Int32, max_abs: Float32, is_final: cutlass.Boolean,
        table_stride: Int32,
        sKey_addr: Int32, sNewId_addr: Int32, sEvict_addr: Int32,
        sHist_ptr, sHist_addr: Int32, sWinBits_addr: Int32, sBandBits_addr: Int32, sWsum_addr: Int32,
        sBandPos_addr: Int32, sBandId_addr: Int32, band_f64_ptr, k64_ptr, red_f64_ptr,
        sMeta_addr: Int32, tid: Int32, warp: Int32, lane: Int32,
    ):
        """Compact ``2048 carry + n_extra + n_buf`` items in SMEM, updating carry + extra + metadata."""
        # Load 2048 carry scores into sKey[0..2047]
        v_base_in = Int64(values.toint()) + row * Int64(TOPK * 4)
        k0 = tid * Int32(4)
        if (v_base_in & Int64(15)) == Int64(0):
            u0, u1, u2, u3 = ld_global_nc_v4_u32(v_base_in + Int64(k0 * 4))
            st_shared_v4_u32(
                sKey_addr + k0 * Int32(4),
                _f32_to_desc_sortable_u32(u32_as_f32(u0)), _f32_to_desc_sortable_u32(u32_as_f32(u1)),
                _f32_to_desc_sortable_u32(u32_as_f32(u2)), _f32_to_desc_sortable_u32(u32_as_f32(u3)),
            )
        else:
            for s_i in cutlass.range_constexpr(4):
                ki = k0 + Int32(s_i)
                st_shared_u32(sKey_addr + ki * Int32(4), _f32_to_desc_sortable_u32(ld_global_nc_f32(v_base_in + Int64(ki * 4))))
        # Load n_extra saved boundary items into sKey[2048..2048+n_extra-1] and sNewId[0..n_extra-1]
        if tid < n_extra:
            meta_in = Int64(selected.toint()) + row * Int64(UNION * 4)
            ef = u32_as_f32(ld_global_nc_u32(meta_in + Int64((Int32(2052) + tid) * 4)))
            eid = Int32(ld_global_nc_u32(meta_in + Int64((Int32(2112) + tid) * 4)))
            st_shared_u32(sKey_addr + (Int32(TOPK) + tid) * Int32(4), _f32_to_desc_sortable_u32(ef))
            st_shared_i32(sNewId_addr + tid * Int32(4), eid)
        cute.arch.sync_threads()

        total_n = Int32(TOPK) + n_extra + n_buf
        pivot_key = self._radix_select_pivot_512t(
            sKey_addr, total_n, sHist_addr, sWsum_addr, sMeta_addr, tid, warp, lane,
        )
        pivot_f32 = _desc_u32_to_f32(pivot_key)
        max_contrib_c = u32_as_f32(ld_global_nc_u32(Int64(selected.toint()) + row * Int64(UNION * 4) + Int64(2051 * 4)))
        has_mixed_w_c = ld_shared_i32(sMeta_addr + Int32(60))
        band_eps = _band_eps_from_bounds(pivot_f32, max_abs, max_contrib_c, has_mixed_w_c)
        hi_key = _f32_to_desc_sortable_u32(pivot_f32 + band_eps)
        lo_key = _f32_to_desc_sortable_u32(pivot_f32 - band_eps)

        if tid < Int32(2):
            st_shared_i32(sMeta_addr + (Int32(4) + tid) * Int32(4), Int32(0))
        cute.arch.sync_threads()

        loc_hi = Int32(0)
        n_iters_b = (total_n + Int32(511)) >> Int32(9)
        for it_b in range(n_iters_b):
            idx_c = it_b * Int32(512) + tid
            in_band = Int32(0)
            if idx_c < total_n:
                kv = ld_shared_u32(sKey_addr + idx_c * Int32(4))
                if kv < hi_key:
                    loc_hi = loc_hi + Int32(1)
                elif kv <= lo_key:
                    in_band = Int32(1)
            bm_b = ballot_sync(in_band)
            cnt_b = popc_u32(bm_b)
            if cnt_b != Int32(0):
                b_base = Int32(0)
                if lane == Int32(0):
                    b_base = atomic_add_shared_i32(sMeta_addr + Int32(20), cnt_b)
                b_base = Int32(cute.arch.shuffle_sync(b_base, Int32(0)))
                if in_band != Int32(0):
                    b_slot = b_base + popc_u32(bm_b & lanemask_lt())
                    if b_slot < Int32(_SELECT_BAND_CAP):
                        st_shared_i32(sBandPos_addr + b_slot * Int32(4), idx_c)
        loc_hi = warp_sum_i32(loc_hi)
        if lane == Int32(0) and loc_hi != Int32(0):
            red_add_shared_i32(sMeta_addr + Int32(16), loc_hi)
        cute.arch.sync_threads()

        n_hi = ld_shared_i32(sMeta_addr + Int32(16))
        n_band = ld_shared_i32(sMeta_addr + Int32(20))
        n_keep = Int32(TOPK)

        if (n_hi + n_band) == Int32(TOPK) or ((not is_final) and ((n_hi + n_band) <= Int32(TOPK + _SELECT_EXTRA_CAP))):
            n_keep = n_hi + n_band
            if tid < Int32(132):
                st_shared_u32(sWinBits_addr + tid * Int32(4), Uint32(0))
            cute.arch.sync_threads()
            for it_w in range(n_iters_b):
                idx_w = it_w * Int32(512) + tid
                is_win = Int32(0)
                if idx_w < total_n:
                    if ld_shared_u32(sKey_addr + idx_w * Int32(4)) <= lo_key:
                        is_win = Int32(1)
                bm = ballot_sync(is_win)
                if lane == Int32(0) and idx_w < total_n:
                    st_shared_u32(sWinBits_addr + (idx_w >> Int32(5)) * Int32(4), bm)
            cute.arch.sync_threads()
        elif n_band <= Int32(_SELECT_BAND_CAP) and n_hi < Int32(TOPK):
            need = Int32(TOPK) - n_hi
            seq = Int32(sequence_ids[row])
            q_row_ptr = Int64(query.toint()) + row * Int64(64 * 128 * 2)
            w_row_ptr = Int64(weights.toint()) + row * Int64(64 * 4)
            cache_base = Int64(cache.toint())
            if tid < n_band:
                pos_b = ld_shared_i32(sBandPos_addr + tid * Int32(4))
                lid_b = Int32(indices[row * Int64(TOPK) + Int64(pos_b)]) if pos_b < Int32(TOPK) else ld_shared_i32(sNewId_addr + (pos_b - Int32(TOPK)) * Int32(4))
                st_shared_i32(sBandId_addr + tid * Int32(4), lid_b)
            cute.arch.sync_threads()

            for b_i in cutlass.range(n_band, unroll=1):
                lid_b = ld_shared_i32(sBandId_addr + b_i * Int32(4))
                sc64 = self._exact_f64_score_512t(
                    q_row_ptr, w_row_ptr, cache_base, Int64(cache1.toint()), pages, seq, table_stride, lid_b,
                    k64_ptr, red_f64_ptr, tid,
                )
                if tid == Int32(0):
                    band_f64_ptr[b_i] = sc64
            cute.arch.sync_threads()

            if tid < Int32(132):
                st_shared_u32(sWinBits_addr + tid * Int32(4), Uint32(0))
            cute.arch.sync_threads()
            for it_w in range(n_iters_b):
                idx_w = it_w * Int32(512) + tid
                is_win = Int32(0)
                if idx_w < total_n:
                    if ld_shared_u32(sKey_addr + idx_w * Int32(4)) < hi_key:
                        is_win = Int32(1)
                bm = ballot_sync(is_win)
                if lane == Int32(0) and idx_w < total_n:
                    st_shared_u32(sWinBits_addr + (idx_w >> Int32(5)) * Int32(4), bm)
            cute.arch.sync_threads()

            if tid < n_band:
                my_sc = band_f64_ptr[tid]
                my_id = ld_shared_i32(sBandId_addr + tid * Int32(4))
                rk = Int32(0)
                for j_b in cutlass.range(n_band, unroll=1):
                    o_sc = band_f64_ptr[j_b]
                    o_id = ld_shared_i32(sBandId_addr + j_b * Int32(4))
                    if (o_sc > my_sc) or ((o_sc == my_sc) and (o_id < my_id)):
                        rk = rk + Int32(1)
                if rk < need:
                    pos_b = ld_shared_i32(sBandPos_addr + tid * Int32(4))
                    red_or_shared_u32(sWinBits_addr + (pos_b >> Int32(5)) * Int32(4), Uint32(1) << Uint32(pos_b & Int32(31)))
            cute.arch.sync_threads()
        else:
            self._resolve_wide_band(
                query, weights, cache, cache1, sequence_ids, pages, indices,
                row, total_n, n_hi, hi_key, lo_key, table_stride,
                sKey_addr, sNewId_addr, sHist_ptr, sHist_addr,
                sWinBits_addr, sBandBits_addr, sWsum_addr, sMeta_addr,
                k64_ptr, red_f64_ptr,
                tid, warp, lane, block_threads=512, has_indirection=True,
            )

        # In-place eviction on carry 0..2047 + write winning extra/new items into evicted slots & extra overflow
        if tid < Int32(2):
            st_shared_i32(sMeta_addr + (Int32(8) + tid) * Int32(4), Int32(0))
        cute.arch.sync_threads()

        mn = Float32(3.4028235e38)
        for j in cutlass.range_constexpr(4):
            pos = tid + Int32(j * 512)
            w_bit = (ld_shared_u32(sWinBits_addr + (pos >> Int32(5)) * Int32(4)) >> Uint32(pos & Int32(31))) & Uint32(1)
            if w_bit != Uint32(0):
                mn = fmin_f32(mn, _desc_u32_to_f32(ld_shared_u32(sKey_addr + pos * Int32(4))))
            ev = Int32(1) if w_bit == Uint32(0) else Int32(0)
            bm = ballot_sync(ev)
            cnt = popc_u32(bm)
            if cnt != Int32(0):
                bo = Int32(0)
                if lane == Int32(0):
                    bo = atomic_add_shared_i32(sMeta_addr + Int32(32), cnt)
                bo = Int32(cute.arch.shuffle_sync(bo, Int32(0)))
                if ev != Int32(0):
                    st_shared_i32(sEvict_addr + (bo + popc_u32(bm & lanemask_lt())) * Int32(4), pos)

        cute.arch.sync_threads()
        n_evict = ld_shared_i32(sMeta_addr + Int32(32))
        n_tail = n_extra + n_buf
        n_iters_n = (n_tail + Int32(511)) >> Int32(9)
        for it_n in range(n_iters_n):
            idx_n = it_n * Int32(512) + tid
            ad = Int32(0)
            pos = Int32(TOPK) + idx_n
            if idx_n < n_tail:
                w_bit = (ld_shared_u32(sWinBits_addr + (pos >> Int32(5)) * Int32(4)) >> Uint32(pos & Int32(31))) & Uint32(1)
                if w_bit != Uint32(0):
                    ad = Int32(1)
            bm = ballot_sync(ad)
            cnt = popc_u32(bm)
            if cnt != Int32(0):
                bo = Int32(0)
                if lane == Int32(0):
                    bo = atomic_add_shared_i32(sMeta_addr + Int32(36), cnt)
                bo = Int32(cute.arch.shuffle_sync(bo, Int32(0)))
                if ad != Int32(0):
                    rk = bo + popc_u32(bm & lanemask_lt())
                    fv = _desc_u32_to_f32(ld_shared_u32(sKey_addr + pos * Int32(4)))
                    lid = ld_shared_i32(sNewId_addr + idx_n * Int32(4))
                    if rk < n_evict:
                        dst_slot = ld_shared_i32(sEvict_addr + rk * Int32(4))
                        v_base_out = Int64(values.toint()) + row * Int64(TOPK * 4)
                        i_base_out = Int64(indices.toint()) + row * Int64(TOPK * 4)
                        st_global_f32(v_base_out + Int64(dst_slot * 4), fv)
                        st_global_u32(i_base_out + Int64(dst_slot * 4), Uint32(lid))
                        mn = fmin_f32(mn, fv)
                    else:
                        ex = rk - n_evict
                        if ex < Int32(_SELECT_EXTRA_CAP):
                            meta_out_row = Int64(selected.toint()) + row * Int64(UNION * 4)
                            st_global_u32(meta_out_row + Int64((Int32(2052) + ex) * 4), f32_to_raw_bits(fv))
                            st_global_u32(meta_out_row + Int64((Int32(2112) + ex) * 4), Uint32(lid))
                            mn = fmin_f32(mn, fv)

        g_mn = _block_min_f32_512t(mn, warp, lane, sWsum_addr)
        new_n_extra = cutlass.max(Int32(0), n_keep - Int32(TOPK))
        if tid == Int32(0):
            meta_row_out = Int64(selected.toint()) + row * Int64(UNION * 4)
            st_global_u32(meta_row_out + Int64(2048 * 4), f32_to_raw_bits(g_mn))
            st_global_u32(meta_row_out + Int64(2049 * 4), f32_to_raw_bits(max_abs))
            st_global_u32(meta_row_out + Int64(2050 * 4), Uint32(new_n_extra))
        cute.arch.sync_threads()
        return g_mn, new_n_extra

    @cute.jit
    def _fold8k_thresh(self, min_c: Float32, max_abs: Float32, max_contrib: Float32, has_mixed_w: Int32) -> Float32:
        """Compute slack boundary threshold matching candidate band width."""
        eps_filter = _band_eps_from_bounds(min_c, max_abs, max_contrib, has_mixed_w)
        return min_c - Float32(2.0) * eps_filter

    @cute.jit
    def _load_fold8k_bank(
        self, logits: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer, selected: cute.Pointer,
        row: Int64, step: Int32, tid: Int32, valid_new: Int32,
    ):
        """Load up to 4 score floats for ``tid`` from bank ``step``."""
        b_off = step * Int32(SELECT_CHUNK)
        b_ptr = _select_bank_row_ptr(
            Int64(logits.toint()), Int64(values_alt.toint()),
            Int64(indices_alt.toint()), Int64(selected.toint()), row, step,
        )
        k0 = tid * Int32(4)
        g_k0 = b_off + k0
        el_ptr = b_ptr + Int64(k0) * Int64(4)
        f0 = Float32(-3.4028235e38)
        f1 = Float32(-3.4028235e38)
        f2 = Float32(-3.4028235e38)
        f3 = Float32(-3.4028235e38)
        if (g_k0 + Int32(4) <= valid_new) and ((el_ptr & Int64(15)) == Int64(0)):
            u0, u1, u2, u3 = ld_global_nc_v4_u32(el_ptr)
            f0, f1, f2, f3 = u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3)
        else:
            if g_k0 + Int32(0) < valid_new:
                f0 = ld_global_nc_f32(el_ptr)
            if g_k0 + Int32(1) < valid_new:
                f1 = ld_global_nc_f32(el_ptr + Int64(4))
            if g_k0 + Int32(2) < valid_new:
                f2 = ld_global_nc_f32(el_ptr + Int64(8))
            if g_k0 + Int32(3) < valid_new:
                f3 = ld_global_nc_f32(el_ptr + Int64(12))
        return f0, f1, f2, f3

    @cute.kernel
    def fold_chunk_8k(
        self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
        sequence_ids: cute.Pointer, pages: cute.Pointer,
        logits: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
        selected: cute.Pointer, prefix: cute.Pointer,
        values: cute.Pointer, indices: cute.Pointer,
        offset: Int32, extent: Int32, width: Int32, table_stride: Int32,
        cache1: cute.Pointer,
        rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None,
    ):
        """512-thread in-place SMEM fold over 8192-key super-chunk with deferred intermediate FP64."""
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        live = Int32(prefix[row])
        if live <= Int32(0) or offset >= live:
            _exit_thread()
        valid_new = cutlass.min(live - offset, extent)
        if valid_new <= Int32(0):
            _exit_thread()

        meta_init_row = Int64(selected.toint()) + row * Int64(UNION * 4)
        min_c = u32_as_f32(ld_global_nc_u32(meta_init_row + Int64(2048 * 4)))
        max_abs = u32_as_f32(ld_global_nc_u32(meta_init_row + Int64(2049 * 4)))
        n_extra = Int32(ld_global_nc_u32(meta_init_row + Int64(2050 * 4)))
        has_mixed_w_row = Int32(ld_global_nc_u32(meta_init_row + Int64(2175 * 4)))

        smem = utils.SmemAllocator()
        st = smem.allocate(self._fold8k_storage())
        sKey_addr = shared_ptr_to_u32(st.sKey.data_ptr())
        sNewId_addr = shared_ptr_to_u32(st.sNewId.data_ptr())
        sEvict_addr = shared_ptr_to_u32(st.sEvict.data_ptr())
        sHist_addr = shared_ptr_to_u32(st.sHist.data_ptr())
        sWinBits_addr = shared_ptr_to_u32(st.sWinBits.data_ptr())
        sBandBits_addr = shared_ptr_to_u32(st.sBandBits.data_ptr())
        sWsum_addr = shared_ptr_to_u32(st.sWsum.data_ptr())
        sBandPos_addr = shared_ptr_to_u32(st.sBandPos.data_ptr())
        sBandId_addr = shared_ptr_to_u32(st.sBandId.data_ptr())
        band_f64_ptr = st.sBandF64.data_ptr()
        k64_ptr = st.sK64.data_ptr()
        red_f64_ptr = st.sRed64.data_ptr()
        sMeta_addr = shared_ptr_to_u32(st.sMeta.data_ptr())

        if tid < Int32(16):
            init_v = Int32(0)
            if tid == Int32(13):
                init_v = Int32(1) if ((offset + valid_new >= live) or (offset + extent >= width)) else Int32(0)
            elif tid == Int32(15):
                init_v = has_mixed_w_row
            st_shared_i32(sMeta_addr + tid * Int32(4), init_v)
        cute.arch.sync_threads()

        n_banks = (valid_new + Int32(SELECT_CHUNK - 1)) >> Int32(11)
        n_buf = Int32(0)
        mx_loc = max_abs

        for step in range(n_banks + 1):
            is_final_step = step == n_banks
            is_row_final = ld_shared_i32(sMeta_addr + Int32(52)) != Int32(0)
            bank_pass = Int32(0)
            if not is_final_step:
                f0, f1, f2, f3 = self._load_fold8k_bank(
                    logits, values_alt, indices_alt, selected, row, step, tid, valid_new,
                )
                g_k0 = step * Int32(SELECT_CHUNK) + tid * Int32(4)
                fs = (f0, f1, f2, f3)
                thresh_c = self._fold8k_thresh(
                    min_c,
                    max_abs,
                    u32_as_f32(ld_global_nc_u32(meta_init_row + Int64(2051 * 4))),
                    has_mixed_w_row,
                )
                c_t = Int32(0)
                for s_i in cutlass.range_constexpr(4):
                    if (g_k0 + Int32(s_i)) < valid_new:
                        mx_loc = fmax_f32(mx_loc, fabs_f32(fs[s_i]))
                        if fs[s_i] >= thresh_c:
                            c_t = c_t + Int32(1)
                bank_pass = _block_sum_i32_512t(c_t, warp, lane, sWsum_addr)

            need_compact = (
                ((n_buf > Int32(0)) or (is_row_final and (n_extra > Int32(0))))
                if is_final_step
                else ((bank_pass > Int32(0)) and ((n_buf + bank_pass) > Int32(SELECT_CHUNK)))
            )
            if need_compact:
                max_abs = _block_max_f32_512t(mx_loc, warp, lane, sWsum_addr)
                mx_loc = max_abs
                min_c, n_extra = self._compact_carry_512t(
                    query, weights, cache, cache1, sequence_ids, pages, values, indices, selected,
                    row, n_extra, n_buf, max_abs, (is_final_step and is_row_final), table_stride,
                    sKey_addr, sNewId_addr, sEvict_addr,
                    st.sHist.data_ptr(), sHist_addr, sWinBits_addr, sBandBits_addr, sWsum_addr,
                    sBandPos_addr, sBandId_addr, band_f64_ptr, k64_ptr, red_f64_ptr,
                    sMeta_addr, tid, warp, lane,
                )
                if not is_final_step:
                    n_buf = Int32(0)
                    if tid == Int32(0):
                        st_shared_i32(sMeta_addr, Int32(0))
                    cute.arch.sync_threads()
            elif is_final_step:
                max_abs = _block_max_f32_512t(mx_loc, warp, lane, sWsum_addr)
                if tid == Int32(0):
                    st_global_u32(Int64(selected.toint()) + row * Int64(UNION * 4) + Int64(2049 * 4), f32_to_raw_bits(max_abs))

            if (not is_final_step) and (bank_pass > Int32(0)):
                f0, f1, f2, f3 = self._load_fold8k_bank(
                    logits, values_alt, indices_alt, selected, row, step, tid, valid_new,
                )
                g_k0 = step * Int32(SELECT_CHUNK) + tid * Int32(4)
                fs = (f0, f1, f2, f3)
                thresh_s = self._fold8k_thresh(
                    min_c,
                    max_abs,
                    u32_as_f32(ld_global_nc_u32(Int64(selected.toint()) + row * Int64(UNION * 4) + Int64(2051 * 4))),
                    ld_shared_i32(sMeta_addr + Int32(60)),
                )
                for s_i in cutlass.range_constexpr(4):
                    g_ki = g_k0 + Int32(s_i)
                    fv = fs[s_i]
                    keep = Int32(1) if (g_ki < valid_new and fv >= thresh_s) else Int32(0)
                    bm = ballot_sync(keep)
                    cnt = popc_u32(bm)
                    if cnt != Int32(0):
                        base_off = Int32(0)
                        if lane == Int32(0):
                            base_off = atomic_add_shared_i32(sMeta_addr, cnt)
                        base_off = Int32(cute.arch.shuffle_sync(base_off, Int32(0)))
                        if keep != Int32(0):
                            dst_i = base_off + popc_u32(bm & lanemask_lt())
                            st_shared_u32(sKey_addr + (Int32(TOPK) + n_extra + dst_i) * Int32(4), _f32_to_desc_sortable_u32(fv))
                            st_shared_i32(sNewId_addr + (n_extra + dst_i) * Int32(4), offset + g_ki)
                cute.arch.sync_threads()
                n_buf = ld_shared_i32(sMeta_addr)

    @cute.kernel
    def seed_chunk0(
        self, weights: cute.Pointer, logits: cute.Pointer, prefix: cute.Pointer, values: cute.Pointer,
        indices: cute.Pointer, values_alt: cute.Pointer, extent: Int32, scorer_bk: Int32,
    ):
        """256-thread guarded copy of chunk 0 (<=2048 keys) plus running min, max_abs, and contrib tracking."""
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        live = Int32(prefix[row])
        if live <= Int32(0):
            _exit_thread()

        smem = utils.SmemAllocator()
        wsum_ptr = smem.allocate_array(Float32, 16)
        wsum_addr = shared_ptr_to_u32(wsum_ptr)

        valid_c0 = cutlass.min(live, extent)
        active_tiles = (valid_c0 + scorer_bk - Int32(1)) // scorer_bk
        c_loc = ld_global_nc_f32(Int64(values.toint()) + (row * Int64(TOPK) + Int64(tid)) * Int64(4)) if tid < active_tiles else Float32(0.0)
        c_loc = fmax_f32(c_loc if c_loc == c_loc else Float32(0.0), Float32(0.0))
        for sh in cutlass.range_constexpr(5):
            c_loc = fmax_f32(c_loc, Float32(cute.arch.shuffle_sync_bfly(c_loc, offset=1 << sh)))
        if lane == Int32(0):
            st_shared_f32(wsum_addr + warp * Int32(4), c_loc)
        cute.arch.sync_threads()
        if tid == Int32(0):
            g_mxc = ld_shared_f32(wsum_addr)
            for w in cutlass.range_constexpr(7):
                g_mxc = fmax_f32(g_mxc, ld_shared_f32(wsum_addr + Int32((w + 1) * 4)))
            va_row_init = Int64(values_alt.toint()) + row * Int64(TOPK * 4)
            st_global_u32(va_row_init + Int64(8), Uint32(0) if g_mxc == Float32(0.0) else f32_to_raw_bits(g_mxc))
        has_mixed_w = _row_weight_has_mixed_signs(weights, row, tid, lane, wsum_addr)
        if tid == Int32(0):
            va_row_hw = Int64(values_alt.toint()) + row * Int64(TOPK * 4)
            st_global_u32(va_row_hw + Int64(12), Uint32(has_mixed_w))
        cute.arch.sync_threads()

        l_base = Int64(logits.toint()) + row * Int64(SELECT_CHUNK * 4)
        v_base = Int64(values.toint()) + row * Int64(TOPK * 4)
        i_base = Int64(indices.toint()) + row * Int64(TOPK * 4)
        all_16b = ((l_base | v_base | i_base) & Int64(15)) == Int64(0)
        mn = Float32(3.4028235e38)
        mxa = Float32(0.0)
        for j in cutlass.range_constexpr(2):
            v_idx = tid + Int32(j * 256)
            k0 = v_idx * Int32(4)
            if all_16b:
                u0, u1, u2, u3 = ld_global_nc_v4_u32(l_base + Int64(v_idx * 16))
                st_global_v4_u32(v_base + Int64(v_idx * 16), u0, u1, u2, u3)
                st_global_v4_u32(i_base + Int64(v_idx * 16), Uint32(k0), Uint32(k0 + Int32(1)), Uint32(k0 + Int32(2)), Uint32(k0 + Int32(3)))
                f0, f1, f2, f3 = u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3)
                mn = fmin_f32(mn, fmin_f32(fmin_f32(f0, f1), fmin_f32(f2, f3)))
                mxa = fmax_f32(mxa, fmax_f32(fmax_f32(fabs_f32(f0), fabs_f32(f1)), fmax_f32(fabs_f32(f2), fabs_f32(f3))))
            else:
                for s_i in cutlass.range_constexpr(4):
                    ki = k0 + Int32(s_i)
                    fv = ld_global_nc_f32(l_base + Int64(ki * 4))
                    st_global_f32(v_base + Int64(ki * 4), fv)
                    st_global_u32(i_base + Int64(ki * 4), Uint32(ki))
                    mn = fmin_f32(mn, fv)
                    mxa = fmax_f32(mxa, fabs_f32(fv))
        for sh in cutlass.range_constexpr(5):
            mn = fmin_f32(mn, Float32(cute.arch.shuffle_sync_bfly(mn, offset=1 << sh)))
            mxa = fmax_f32(mxa, Float32(cute.arch.shuffle_sync_bfly(mxa, offset=1 << sh)))
        if lane == Int32(0):
            st_shared_f32(wsum_addr + warp * Int32(4), mn)
            st_shared_f32(wsum_addr + (Int32(8) + warp) * Int32(4), mxa)
        cute.arch.sync_threads()
        if tid == Int32(0):
            g_mn = ld_shared_f32(wsum_addr)
            g_mxa = ld_shared_f32(wsum_addr + Int32(32))
            for w in cutlass.range_constexpr(7):
                g_mn = fmin_f32(g_mn, ld_shared_f32(wsum_addr + Int32((w + 1) * 4)))
                g_mxa = fmax_f32(g_mxa, ld_shared_f32(wsum_addr + Int32((8 + w + 1) * 4)))
            va_row = Int64(values_alt.toint()) + row * Int64(TOPK * 4)
            st_global_f32(va_row, g_mn)
            st_global_f32(va_row + Int64(4), g_mxa)

    @cute.jit
    def _exact_f64_score(
        self, query_row_ptr: Int64, weights_row_ptr: Int64, cache_base: Int64,
        pages: cute.Pointer, seq: Int32, table_stride: Int32, logical_id: Int32,
        k64_ptr, red_ptr, tid: Int32,
    ) -> Float64:
        """Exact FP64 ``(relu(q @ k) * w).sum()`` across 256 threads for one near-tie boundary candidate."""
        slot = _physical(pages, seq, table_stride, logical_id)
        rec_addr = cache_base + slot * Int64(132)
        if tid < Int32(32):
            k_sc = Float64(ld_global_nc_f32(rec_addr + Int64(128)))
            w4 = ld_global_nc_u32(rec_addr + Int64(tid * 4))
            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w4)
            k64_ptr[tid * Int32(4) + Int32(0)] = Float64(_bf16_lo(b0)) * k_sc
            k64_ptr[tid * Int32(4) + Int32(1)] = Float64(_bf16_hi(b0)) * k_sc
            k64_ptr[tid * Int32(4) + Int32(2)] = Float64(_bf16_lo(b1)) * k_sc
            k64_ptr[tid * Int32(4) + Int32(3)] = Float64(_bf16_hi(b1)) * k_sc
        cute.arch.sync_threads()

        h = tid >> Int32(2)
        sub4 = tid & Int32(3)
        q_h_ptr = query_row_ptr + Int64(h) * Int64(256) + Int64(sub4 * 64)
        acc = Float64(0.0)
        for v_i in cutlass.range_constexpr(4):
            q0, q1, q2, q3 = ld_global_nc_v4_u32(q_h_ptr + Int64(v_i * 16))
            d_base = sub4 * Int32(32) + Int32(v_i * 8)
            acc = acc + Float64(_bf16_lo(q0)) * k64_ptr[d_base + Int32(0)] + Float64(_bf16_hi(q0)) * k64_ptr[d_base + Int32(1)]
            acc = acc + Float64(_bf16_lo(q1)) * k64_ptr[d_base + Int32(2)] + Float64(_bf16_hi(q1)) * k64_ptr[d_base + Int32(3)]
            acc = acc + Float64(_bf16_lo(q2)) * k64_ptr[d_base + Int32(4)] + Float64(_bf16_hi(q2)) * k64_ptr[d_base + Int32(5)]
            acc = acc + Float64(_bf16_lo(q3)) * k64_ptr[d_base + Int32(6)] + Float64(_bf16_hi(q3)) * k64_ptr[d_base + Int32(7)]

        acc = acc + shfl_bfly_f64(acc, 1)
        acc = acc + shfl_bfly_f64(acc, 2)
        if sub4 == Int32(0):
            rel = acc if acc > Float64(0.0) else Float64(0.0)
            w_h = Float64(ld_global_nc_f32(weights_row_ptr + Int64(h * 4)))
            red_ptr[h] = rel * w_h
        cute.arch.sync_threads()

        if tid < Int32(32):
            v = red_ptr[tid] + red_ptr[tid + Int32(32)]
            v = v + shfl_bfly_f64(v, 16)
            v = v + shfl_bfly_f64(v, 8)
            v = v + shfl_bfly_f64(v, 4)
            v = v + shfl_bfly_f64(v, 2)
            v = v + shfl_bfly_f64(v, 1)
            if tid == Int32(0):
                red_ptr[Int32(0)] = v
        cute.arch.sync_threads()
        res64 = red_ptr[Int32(0)]
        return res64 if res64 == res64 else Float64(-1.0e300)

    @cute.kernel
    def fold_chunk(
        self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
        sequence_ids: cute.Pointer, pages: cute.Pointer, logits: cute.Pointer, prefix: cute.Pointer,
        values: cute.Pointer, indices: cute.Pointer, values_alt: cute.Pointer,
        offset: Int32, extent: Int32, table_stride: Int32,
    ):
        """256-thread in-place SMEM fold (2048 carry + <=2048 new -> 2048) with scale- and cancellation-aware exact FP64 tie-break."""
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        live = Int32(prefix[row])
        if live <= Int32(0) or offset >= live:
            _exit_thread()
        valid_new = cutlass.min(live - offset, extent)
        if valid_new <= Int32(0):
            _exit_thread()

        smem = utils.SmemAllocator()
        st = smem.allocate(self._fold_storage())
        sKey_addr = shared_ptr_to_u32(st.sKey.data_ptr())
        sNewId_addr = shared_ptr_to_u32(st.sNewId.data_ptr())
        sEvict_addr = shared_ptr_to_u32(st.sEvict.data_ptr())
        sHist_addr = shared_ptr_to_u32(st.sHist.data_ptr())
        sWsum_addr = shared_ptr_to_u32(st.sWsum.data_ptr())
        sBandPos_addr = shared_ptr_to_u32(st.sBandPos.data_ptr())
        sBandId_addr = shared_ptr_to_u32(st.sBandId.data_ptr())
        band_f64_ptr = st.sBandF64.data_ptr()
        red_f64_ptr = st.sRedF64.data_ptr()
        k64_ptr = st.sK64.data_ptr()
        sRedF64_addr = shared_ptr_to_u32(red_f64_ptr)
        sWinBits_addr = sRedF64_addr + Int32(528)
        sBandBits_addr = sRedF64_addr + Int32(1040)
        sMeta_addr = shared_ptr_to_u32(st.sMeta.data_ptr())

        if tid < Int32(32):
            st_shared_i32(sMeta_addr + tid * Int32(4), Int32(0))
        cute.arch.sync_threads()

        va_row = Int64(values_alt.toint()) + row * Int64(TOPK * 4)
        min_c = ld_global_nc_f32(va_row)
        max_abs = ld_global_nc_f32(va_row + Int64(4))
        max_contrib_in = u32_as_f32(ld_global_nc_u32(va_row + Int64(8)))
        has_mixed_w_row = Int32(ld_global_nc_u32(va_row + Int64(12)))
        eps_filter = _band_eps_from_bounds(min_c, max_abs, max_contrib_in, has_mixed_w_row)
        thresh_in = min_c - Float32(2.0) * eps_filter

        l_base = Int64(logits.toint()) + row * Int64(SELECT_CHUNK * 4)
        l_aligned = (l_base & Int64(15)) == Int64(0)
        loc_mxa = max_abs
        for j in cutlass.range_constexpr(2):
            v_idx = tid + Int32(j * 256)
            k0 = v_idx * Int32(4)
            f0 = Float32(-3.4028235e38)
            f1 = Float32(-3.4028235e38)
            f2 = Float32(-3.4028235e38)
            f3 = Float32(-3.4028235e38)
            if (k0 + Int32(4) <= valid_new) and l_aligned:
                u0, u1, u2, u3 = ld_global_nc_v4_u32(l_base + Int64(v_idx * 16))
                f0, f1, f2, f3 = u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3)
            else:
                if k0 + Int32(0) < valid_new:
                    f0 = ld_global_nc_f32(l_base + Int64((k0 + Int32(0)) * 4))
                if k0 + Int32(1) < valid_new:
                    f1 = ld_global_nc_f32(l_base + Int64((k0 + Int32(1)) * 4))
                if k0 + Int32(2) < valid_new:
                    f2 = ld_global_nc_f32(l_base + Int64((k0 + Int32(2)) * 4))
                if k0 + Int32(3) < valid_new:
                    f3 = ld_global_nc_f32(l_base + Int64((k0 + Int32(3)) * 4))
            fs = (f0, f1, f2, f3)
            for s_i in cutlass.range_constexpr(4):
                ki = k0 + Int32(s_i)
                fv = fs[s_i]
                if ki < valid_new:
                    loc_mxa = fmax_f32(loc_mxa, fabs_f32(fv))
                keep = Int32(1) if (ki < valid_new and fv >= thresh_in) else Int32(0)
                bm = ballot_sync(keep)
                cnt = popc_u32(bm)
                if cnt != Int32(0):
                    base_off = Int32(0)
                    if lane == Int32(0):
                        base_off = atomic_add_shared_i32(sMeta_addr, cnt)
                    base_off = Int32(cute.arch.shuffle_sync(base_off, Int32(0)))
                    if keep != Int32(0):
                        dst_i = base_off + popc_u32(bm & lanemask_lt())
                        st_shared_u32(sKey_addr + (Int32(TOPK) + dst_i) * Int32(4), _f32_to_desc_sortable_u32(fv))
                        st_shared_i32(sNewId_addr + dst_i * Int32(4), offset + ki)
        for sh in cutlass.range_constexpr(5):
            loc_mxa = fmax_f32(loc_mxa, Float32(cute.arch.shuffle_sync_bfly(loc_mxa, offset=1 << sh)))
        if lane == Int32(0):
            st_shared_f32(sWsum_addr + warp * Int32(4), loc_mxa)
        cute.arch.sync_threads()

        n_new = ld_shared_i32(sMeta_addr)
        if n_new == Int32(0):
            _exit_thread()

        if tid == Int32(0):
            g_mxa = ld_shared_f32(sWsum_addr)
            for w in cutlass.range_constexpr(7):
                g_mxa = fmax_f32(g_mxa, ld_shared_f32(sWsum_addr + Int32((w + 1) * 4)))
            st_shared_f32(sMeta_addr + Int32(44), g_mxa)
        v_base = Int64(values.toint()) + row * Int64(TOPK * 4)
        v_aligned = (v_base & Int64(15)) == Int64(0)
        for j in cutlass.range_constexpr(2):
            v_idx = tid + Int32(j * 256)
            if v_aligned:
                u0, u1, u2, u3 = ld_global_nc_v4_u32(v_base + Int64(v_idx * 16))
                st_shared_v4_u32(
                    sKey_addr + v_idx * Int32(16),
                    _f32_to_desc_sortable_u32(u32_as_f32(u0)),
                    _f32_to_desc_sortable_u32(u32_as_f32(u1)),
                    _f32_to_desc_sortable_u32(u32_as_f32(u2)),
                    _f32_to_desc_sortable_u32(u32_as_f32(u3)),
                )
            else:
                k0_v = v_idx * Int32(4)
                for s_i in cutlass.range_constexpr(4):
                    ki_v = k0_v + Int32(s_i)
                    fv_v = ld_global_nc_f32(v_base + Int64(ki_v * 4))
                    st_shared_u32(sKey_addr + ki_v * Int32(4), _f32_to_desc_sortable_u32(fv_v))
        cute.arch.sync_threads()
        max_abs = ld_shared_f32(sMeta_addr + Int32(44))

        total_n = Int32(TOPK) + n_new

        pref = Uint32(0)
        rem_k = Int32(TOPK)
        cur_cnt = total_n
        pivot_found = Int32(0)
        pivot_key = Uint32(0)
        for rd in cutlass.range_constexpr(4):
            if pivot_found == Int32(0):
                shift: cutlass.Constexpr = 24 - rd * 8
                mask_val: cutlass.Constexpr = (0xFFFFFFFF << (32 - rd * 8)) & 0xFFFFFFFF
                if cutlass.const_expr(rd == 0):
                    for z_i in cutlass.range_constexpr(8):
                        st_shared_i32(sHist_addr + (Int32(z_i * 256) + tid) * Int32(4), Int32(0))
                else:
                    st_shared_i32(sHist_addr + tid * Int32(4), Int32(0))
                cute.arch.sync_threads()
                idx_c = tid
                while idx_c < total_n:
                    kv = ld_shared_u32(sKey_addr + idx_c * Int32(4))
                    if cutlass.const_expr(rd == 0):
                        b = Int32((kv >> Uint32(shift)) & Uint32(0xFF))
                        red_add_shared_i32(sHist_addr + (warp * Int32(256) + b) * Int32(4), Int32(1))
                    elif (kv & Uint32(mask_val)) == pref:
                        b = Int32((kv >> Uint32(shift)) & Uint32(0xFF))
                        red_add_shared_i32(sHist_addr + b * Int32(4), Int32(1))
                    idx_c = idx_c + Int32(256)
                cute.arch.sync_threads()
                if cutlass.const_expr(rd == 0):
                    sum_b = Int32(0)
                    for w_i in cutlass.range_constexpr(8):
                        sum_b = sum_b + ld_shared_i32(sHist_addr + (Int32(w_i * 256) + tid) * Int32(4))
                    st_shared_i32(sHist_addr + tid * Int32(4), sum_b)
                    cute.arch.sync_threads()
                _block_prefix_sum_256(sHist_addr, tid, warp, lane, sWsum_addr)
                c_lo = ld_shared_i32(sHist_addr + tid * Int32(4))
                c_hi = ld_shared_i32(sHist_addr + (tid + Int32(1)) * Int32(4)) if tid < Int32(255) else cur_cnt
                if c_lo < rem_k and c_hi >= rem_k:
                    st_shared_i32(sMeta_addr + Int32(4), tid)
                    st_shared_i32(sMeta_addr + Int32(8), rem_k - c_lo)
                    st_shared_i32(sMeta_addr + Int32(12), c_hi - c_lo)
                cute.arch.sync_threads()
                win_b = ld_shared_i32(sMeta_addr + Int32(4))
                rem_k = ld_shared_i32(sMeta_addr + Int32(8))
                cur_cnt = ld_shared_i32(sMeta_addr + Int32(12))
                pref = pref | (Uint32(win_b) << Uint32(shift))
                if cutlass.const_expr(rd < 3) and cur_cnt == Int32(1):
                    full_mask: cutlass.Constexpr = (0xFFFFFFFF << shift) & 0xFFFFFFFF
                    idx_c = tid
                    while idx_c < total_n:
                        kv = ld_shared_u32(sKey_addr + idx_c * Int32(4))
                        if (kv & Uint32(full_mask)) == pref:
                            st_shared_u32(sMeta_addr + Int32(40), kv)
                        idx_c = idx_c + Int32(256)
                    cute.arch.sync_threads()
                    pivot_key = ld_shared_u32(sMeta_addr + Int32(40))
                    pivot_found = Int32(1)
        if pivot_found == Int32(0):
            pivot_key = pref
        pivot_f32 = _desc_u32_to_f32(pivot_key)
        band_eps = _band_eps_from_bounds(pivot_f32, max_abs, max_contrib_in, has_mixed_w_row)
        hi_key = _f32_to_desc_sortable_u32(pivot_f32 + band_eps)
        lo_key = _f32_to_desc_sortable_u32(pivot_f32 - band_eps)

        if tid < Int32(4):
            st_shared_i32(sMeta_addr + (Int32(4) + tid) * Int32(4), Int32(0))
        cute.arch.sync_threads()
        loc_hi = Int32(0)
        n_iters_b = (total_n + Int32(255)) >> Int32(8)
        for it_b in range(n_iters_b):
            idx_c = it_b * Int32(256) + tid
            in_band = Int32(0)
            if idx_c < total_n:
                kv = ld_shared_u32(sKey_addr + idx_c * Int32(4))
                if kv < hi_key:
                    loc_hi = loc_hi + Int32(1)
                elif kv <= lo_key:
                    in_band = Int32(1)
            bm_b = ballot_sync(in_band)
            cnt_b = popc_u32(bm_b)
            if cnt_b != Int32(0):
                b_base = Int32(0)
                if lane == Int32(0):
                    b_base = atomic_add_shared_i32(sMeta_addr + Int32(20), cnt_b)
                b_base = Int32(cute.arch.shuffle_sync(b_base, Int32(0)))
                if in_band != Int32(0):
                    b_slot = b_base + popc_u32(bm_b & lanemask_lt())
                    if b_slot < Int32(_SELECT_BAND_CAP):
                        st_shared_i32(sBandPos_addr + b_slot * Int32(4), idx_c)
        loc_hi = warp_sum_i32(loc_hi)
        if lane == Int32(0) and loc_hi != Int32(0):
            red_add_shared_i32(sMeta_addr + Int32(16), loc_hi)
        cute.arch.sync_threads()

        n_hi = ld_shared_i32(sMeta_addr + Int32(16))
        n_band = ld_shared_i32(sMeta_addr + Int32(20))

        if (n_hi + n_band) == Int32(TOPK):
            if tid < Int32(128):
                st_shared_u32(sWinBits_addr + tid * Int32(4), Uint32(0))
            cute.arch.sync_threads()
            n_iters_wf = (total_n + Int32(255)) >> Int32(8)
            for it_wf in range(n_iters_wf):
                idx_w = it_wf * Int32(256) + tid
                is_win = Int32(0)
                if idx_w < total_n:
                    kv = ld_shared_u32(sKey_addr + idx_w * Int32(4))
                    if kv <= lo_key:
                        is_win = Int32(1)
                bm = ballot_sync(is_win)
                if lane == Int32(0) and idx_w < total_n:
                    st_shared_u32(sWinBits_addr + (idx_w >> Int32(5)) * Int32(4), bm)
            cute.arch.sync_threads()
        elif n_band <= Int32(_SELECT_BAND_CAP) and n_hi < Int32(TOPK):
            need = Int32(TOPK) - n_hi
            seq = Int32(sequence_ids[row])
            q_row_ptr = Int64(query.toint()) + row * Int64(64 * 128 * 2)
            w_row_ptr = Int64(weights.toint()) + row * Int64(64 * 4)
            cache_base = Int64(cache.toint())

            if tid < n_band:
                pos_b = ld_shared_i32(sBandPos_addr + tid * Int32(4))
                lid_b = Int32(indices[row * Int64(TOPK) + Int64(pos_b)]) if pos_b < Int32(TOPK) else ld_shared_i32(sNewId_addr + (pos_b - Int32(TOPK)) * Int32(4))
                st_shared_i32(sBandId_addr + tid * Int32(4), lid_b)
            cute.arch.sync_threads()

            for b_i in cutlass.range(n_band, unroll=1):
                lid_b = ld_shared_i32(sBandId_addr + b_i * Int32(4))
                sc64 = self._exact_f64_score(
                    q_row_ptr, w_row_ptr, cache_base, pages, seq, table_stride, lid_b,
                    k64_ptr, red_f64_ptr, tid,
                )
                if tid == Int32(0):
                    band_f64_ptr[b_i] = sc64
            cute.arch.sync_threads()

            if tid < n_band:
                my_sc = band_f64_ptr[tid]
                my_id = ld_shared_i32(sBandId_addr + tid * Int32(4))
                rk = Int32(0)
                for j_b in cutlass.range(n_band, unroll=1):
                    o_sc = band_f64_ptr[j_b]
                    o_id = ld_shared_i32(sBandId_addr + j_b * Int32(4))
                    if (o_sc > my_sc) or ((o_sc == my_sc) and (o_id < my_id)):
                        rk = rk + Int32(1)
                pos_b = ld_shared_i32(sBandPos_addr + tid * Int32(4))
                st_shared_u32(sHist_addr + tid * Int32(4), ld_shared_u32(sKey_addr + pos_b * Int32(4)))
                st_shared_i32(sHist_addr + (Int32(64) + tid) * Int32(4), Int32(1) if rk < need else Int32(0))
            cute.arch.sync_threads()

            if tid < Int32(128):
                st_shared_u32(sWinBits_addr + tid * Int32(4), Uint32(0))
            cute.arch.sync_threads()
            n_iters_w = (total_n + Int32(255)) >> Int32(8)
            for it_w in range(n_iters_w):
                idx_w = it_w * Int32(256) + tid
                is_win = Int32(0)
                if idx_w < total_n:
                    kv = ld_shared_u32(sKey_addr + idx_w * Int32(4))
                    if kv < hi_key:
                        is_win = Int32(1)
                bm = ballot_sync(is_win)
                if lane == Int32(0) and idx_w < total_n:
                    st_shared_u32(sWinBits_addr + (idx_w >> Int32(5)) * Int32(4), bm)
            cute.arch.sync_threads()
            if tid == Int32(0):
                for b_i in cutlass.range(n_band, unroll=1):
                    if ld_shared_i32(sHist_addr + (Int32(64) + b_i) * Int32(4)) != Int32(0):
                        pos_b = ld_shared_i32(sBandPos_addr + b_i * Int32(4))
                        word_a = sWinBits_addr + (pos_b >> Int32(5)) * Int32(4)
                        st_shared_u32(word_a, ld_shared_u32(word_a) | (Uint32(1) << Uint32(pos_b & Int32(31))))
            cute.arch.sync_threads()
        else:
            self._resolve_wide_band(
                query, weights, cache, cache, sequence_ids, pages, indices,
                row, total_n, n_hi, hi_key, lo_key, table_stride,
                sKey_addr, sNewId_addr, st.sHist.data_ptr(), sHist_addr,
                sWinBits_addr, sBandBits_addr, sWsum_addr, sMeta_addr,
                k64_ptr, red_f64_ptr,
                tid, warp, lane, block_threads=256, has_indirection=True,
            )

        if tid < Int32(2):
            st_shared_i32(sMeta_addr + (Int32(8) + tid) * Int32(4), Int32(0))
        cute.arch.sync_threads()

        mn = Float32(3.4028235e38)
        for j in cutlass.range_constexpr(8):
            pos = tid + Int32(j * 256)
            w_bit = (ld_shared_u32(sWinBits_addr + (pos >> Int32(5)) * Int32(4)) >> Uint32(pos & Int32(31))) & Uint32(1)
            if w_bit != Uint32(0):
                mn = fmin_f32(mn, _desc_u32_to_f32(ld_shared_u32(sKey_addr + pos * Int32(4))))
            ev = Int32(1) if w_bit == Uint32(0) else Int32(0)
            bm = ballot_sync(ev)
            cnt = popc_u32(bm)
            if cnt != Int32(0):
                bo = Int32(0)
                if lane == Int32(0):
                    bo = atomic_add_shared_i32(sMeta_addr + Int32(32), cnt)
                bo = Int32(cute.arch.shuffle_sync(bo, Int32(0)))
                if ev != Int32(0):
                    st_shared_i32(sEvict_addr + (bo + popc_u32(bm & lanemask_lt())) * Int32(4), pos)

        cute.arch.sync_threads()
        n_evict = ld_shared_i32(sMeta_addr + Int32(32))
        n_iters_n = (n_new + Int32(255)) >> Int32(8)
        for it_n in range(n_iters_n):
            idx_n = it_n * Int32(256) + tid
            ad = Int32(0)
            pos = Int32(TOPK) + idx_n
            if idx_n < n_new:
                w_bit = (ld_shared_u32(sWinBits_addr + (pos >> Int32(5)) * Int32(4)) >> Uint32(pos & Int32(31))) & Uint32(1)
                if w_bit != Uint32(0):
                    ad = Int32(1)
            bm = ballot_sync(ad)
            cnt = popc_u32(bm)
            if cnt != Int32(0):
                bo = Int32(0)
                if lane == Int32(0):
                    bo = atomic_add_shared_i32(sMeta_addr + Int32(36), cnt)
                bo = Int32(cute.arch.shuffle_sync(bo, Int32(0)))
                if ad != Int32(0):
                    ev_i = bo + popc_u32(bm & lanemask_lt())
                    if ev_i < n_evict:
                        dst_slot = ld_shared_i32(sEvict_addr + ev_i * Int32(4))
                        fv = _desc_u32_to_f32(ld_shared_u32(sKey_addr + pos * Int32(4)))
                        lid = ld_shared_i32(sNewId_addr + idx_n * Int32(4))
                        st_global_f32(v_base + Int64(dst_slot * 4), fv)
                        indices[row * Int64(TOPK) + Int64(dst_slot)] = lid
                        mn = fmin_f32(mn, fv)

        for sh in cutlass.range_constexpr(5):
            mn = fmin_f32(mn, Float32(cute.arch.shuffle_sync_bfly(mn, offset=1 << sh)))
        if lane == Int32(0):
            st_shared_f32(sWsum_addr + warp * Int32(4), mn)
        cute.arch.sync_threads()
        if tid == Int32(0):
            g_mn = ld_shared_f32(sWsum_addr)
            for w in cutlass.range_constexpr(7):
                g_mn = fmin_f32(g_mn, ld_shared_f32(sWsum_addr + Int32((w + 1) * 4)))
            st_global_f32(va_row, g_mn)
            st_global_f32(va_row + Int64(4), max_abs)

    @cute.kernel
    def union_sorted(
        self, positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
        indices: cute.Pointer, selected: cute.Pointer, lengths: cute.Pointer, table_stride: Int32,
        rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None,
    ):
        """In-SMEM 2048-element bitonic sort + Int64 physical page lookup."""
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        length = Int32(positions[row]) + Int32(1)
        count = cutlass.min(length, Int32(UNION))
        seq = Int32(sequence_ids[row])
        if tid == Int32(0):
            lengths[row] = count

        if length <= Int32(UNION):
            for j in cutlass.range_constexpr(9):
                d = tid + Int32(256 * j)
                if d < Int32(UNION):
                    slot = Int32(_physical(pages, seq, table_stride, d)) if d < count else Int32(-1)
                    selected[row * Int64(UNION) + Int64(d)] = slot
            _exit_thread()

        smem = utils.SmemAllocator()
        st = smem.allocate(self._union_storage())
        b_addr = shared_ptr_to_u32(st.buf.data_ptr())

        i_base = Int64(indices.toint()) + row * Int64(TOPK * 4)
        if (i_base & Int64(15)) == Int64(0):
            for j in cutlass.range_constexpr(2):
                v_idx = tid + Int32(j * 256)
                u0, u1, u2, u3 = ld_global_nc_v4_u32(i_base + Int64(v_idx * 16))
                st_shared_v4_u32(b_addr + v_idx * Int32(16), u0, u1, u2, u3)
        else:
            for j in cutlass.range_constexpr(8):
                idx_i = tid + Int32(j * 256)
                st_shared_u32(b_addr + idx_i * Int32(4), ld_global_nc_u32(i_base + Int64(idx_i * 4)))
        cute.arch.sync_threads()

        k = Int32(2)
        while k <= Int32(TOPK):
            j_step = k >> Int32(1)
            while j_step > Int32(0):
                j_mask = j_step - Int32(1)
                for q_i in cutlass.range_constexpr(4):
                    p_idx = tid + Int32(q_i * 256)
                    lo = ((p_idx & ~j_mask) << Int32(1)) | (p_idx & j_mask)
                    hi = lo | j_step
                    va = ld_shared_i32(b_addr + lo * Int32(4))
                    vb = ld_shared_i32(b_addr + hi * Int32(4))
                    asc = (lo & k) == Int32(0)
                    if (asc and (va > vb)) or ((not asc) and (va < vb)):
                        st_shared_i32(b_addr + lo * Int32(4), vb)
                        st_shared_i32(b_addr + hi * Int32(4), va)
                cute.arch.sync_threads()
                j_step = j_step >> Int32(1)
            k = k << Int32(1)

        for j in cutlass.range_constexpr(8):
            d = tid + Int32(256 * j)
            tok = ld_shared_i32(b_addr + d * Int32(4))
            selected[row * Int64(UNION) + Int64(d)] = Int32(_physical(pages, seq, table_stride, tok))
        if tid < Int32(WINDOW):
            tok = length - Int32(WINDOW) + tid
            selected[row * Int64(UNION) + Int64(TOPK + tid)] = Int32(_physical(pages, seq, table_stride, tok))


class _SelectLive:
    def __init__(self, inner: _Select):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                 positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
                 logits: cute.Pointer, prefix: cute.Pointer, values: cute.Pointer,
                 indices: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
                 selected: cute.Pointer, lengths: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, width: Int32, table_stride: Int32, stream: cuda.CUstream):
        self.inner._launch(query, weights, cache, positions, sequence_ids, pages,
                           logits, prefix, values, indices, values_alt, indices_alt,
                           selected, lengths, rows, width, table_stride, stream,
                           live_rows_ptr=live_rows_ptr)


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
    bi: cutlass.Constexpr = 32,
    is_bms: cutlass.Constexpr = False,
    page_stride_bytes: cutlass.Constexpr = 0,
):
    """Gather one ``bi``-key sparse/window MLA union chunk into SMEM via TMA bulk async."""
    full_mbar_addr = shared_ptr_to_u32(full_mbar_ptr)
    in_bi = io_lane < Int32(bi)
    is_valid = Int32(1) if (in_bi and slot >= Int32(0)) else Int32(0)
    valid_mask = ballot_sync(is_valid)
    if io_lane == Int32(0):
        st_shared_u32(tok_mask_addr, valid_mask)

    zero_width: cutlass.Constexpr = (record_bytes + BMS_HEADER_BYTES) if is_bms else record_bytes
    row_kv_dst = kv_dst_addr + io_lane * Int32(kv_smem_stride)
    if in_bi and is_valid == Int32(0):
        zero_smem_bytes(row_kv_dst, num_bytes=zero_width)

    if (cache_base & Int64(15)) == Int64(0):
        per_tok_bytes: cutlass.Constexpr = (record_bytes + BMS_HEADER_BYTES) if is_bms else record_bytes
        tx_bytes = warp_sum_i32(Int32(per_tok_bytes) if is_valid != Int32(0) else Int32(0))
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, tx_bytes)
        cute.arch.sync_warp()
        if is_valid != Int32(0):
            if cutlass.const_expr(is_bms):
                slot64 = Int64(slot)
                page_id = slot64 >> Int64(6)
                in_page = slot64 & Int64(63)
                block_idx = in_page >> Int64(4)
                page_base = cache_base + page_id * Int64(page_stride_bytes)
                src = page_base + in_page * Int64(record_bytes)
                hdr_src = page_base + Int64(64 * record_bytes) + block_idx * Int64(BMS_HEADER_BYTES)
                cp_async_bulk_g2s_mbar(row_kv_dst, src, Int32(record_bytes), full_mbar_addr)
                cp_async_bulk_g2s_mbar(
                    row_kv_dst + Int32(record_bytes), hdr_src, Int32(BMS_HEADER_BYTES), full_mbar_addr
                )
            else:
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
            dst_e = kv_dst_addr + e * Int32(kv_smem_stride)
            if cutlass.const_expr(is_bms):
                page_id_e = slot_e >> Int64(6)
                in_page_e = slot_e & Int64(63)
                block_idx_e = in_page_e >> Int64(4)
                page_base_e = cache_base + page_id_e * Int64(page_stride_bytes)
                src_e = page_base_e + in_page_e * Int64(record_bytes)
                hdr_e = page_base_e + Int64(64 * record_bytes) + block_idx_e * Int64(BMS_HEADER_BYTES)
                idx_w = io_lane
                while idx_w < Int32(record_bytes // 4):
                    st_shared_u32(dst_e + idx_w * Int32(4), ld_global_nc_u32(src_e + Int64(idx_w) * Int64(4)))
                    idx_w = idx_w + Int32(32)
                idx_h = io_lane
                while idx_h < Int32(BMS_HEADER_BYTES // 4):
                    st_shared_u32(
                        dst_e + Int32(record_bytes) + idx_h * Int32(4),
                        ld_global_nc_u32(hdr_e + Int64(idx_h) * Int64(4)),
                    )
                    idx_h = idx_h + Int32(32)
            else:
                src_e = cache_base + slot_e * Int64(record_bytes)
                idx_w = io_lane
                while idx_w < Int32(record_bytes // 4):
                    st_shared_u32(dst_e + idx_w * Int32(4), ld_global_nc_u32(src_e + Int64(idx_w) * Int64(4)))
                    idx_w = idx_w + Int32(32)
    cute.arch.sync_warp()
    cute.arch.mbarrier_arrive(full_mbar_ptr)


class _Attention:
    """SM120/SM121 Tensor Core ERNIE 5.5 Flash MLA-DSA kernel with deterministic split-K.

    Warp-specialized 9-warp (`hpb=16, n_wg=1, bi=32`) TMA + Q-in-SMEM kernel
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
        sinkless: bool = False,
    ):
        self.sinkless = sinkless
        self.layout = layout
        self.content_fmt = layout.content_fmt
        self.rope_fmt = layout.rope_fmt
        self.record_bytes = int(layout.record_bytes)
        self.is_fp8 = (self.content_fmt == "fp8")
        self.is_i8 = (self.content_fmt == "i8")
        self.is_bms = (self.content_fmt == "i4m")
        self.is_i4 = (self.content_fmt in ("i4", "i4m"))
        self.is_int_kv = (self.content_fmt in ("i8", "i4", "i4m"))
        self.is_bf16 = (self.content_fmt == "bf16")
        self.page_stride_bytes = (
            mla_bms_page_layout(layout, page_rows=KV_BMS_SEAL_ROWS).page_stride_bytes
            if self.is_bms
            else 0
        )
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
        self.kv_smem_stride = (
            1168
            if self.is_bf16
            else (self.record_bytes + BMS_HEADER_BYTES if self.is_bms else self.record_bytes)
        )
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
            "tiny_mask": cute.struct.Align[cute.struct.MemRange[Uint32, self.stages * 9 if self.is_i8 else 1], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, 2 * self.stages], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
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
                query, cache, selected, lengths, sink, latent, lse, acc_part, lse_part, device_sm_count
            ).launch(
                grid=grid_dims,
                block=(self.num_threads, 1, 1),
                stream=stream,
            )
        else:
            self.kernel(
                query, cache, selected, lengths, sink, latent, lse, acc_part, lse_part,
                device_sm_count, rows, live_rows_ptr,
            ).launch(
                grid=grid_dims,
                block=(self.num_threads, 1, 1),
                stream=stream,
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
        grid_dims = (rows * Int32(self.head_tiles), grid_splits, 1)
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
                amax = bf16x16_reduce_amax(u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, width=32)
                inv_s = Float32(1.0)
                q_s = Float32(1.0)
                has_nz = amax > Float32(1.0e-35)
                if has_nz and ((amax > Float32(32768.0)) or (amax < Float32(0.25))):
                    q_exp_bits = (f32_to_raw_bits(amax) & Uint32(0x7F800000)) - Uint32(4 << 23)
                    inv_s = u32_as_f32(Uint32(254 << 23) - q_exp_bits)
                    q_s = u32_as_f32(q_exp_bits)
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
                        w0, w1, w2, w3 = u0_0, u0_1, u0_2, u0_3
                    else:
                        w0, w1, w2, w3 = u1_0, u1_1, u1_2, u1_3
                    st_shared_u32(row_base + ((ch0 + Int32(0)) ^ h_xor) * Int32(16) + l * Int32(4), pack_f32x2_to_half2(_bf16_lo(w0) * inv_s, _bf16_hi(w0) * inv_s))
                    st_shared_u32(row_base + ((ch0 + Int32(1)) ^ h_xor) * Int32(16) + l * Int32(4), pack_f32x2_to_half2(_bf16_lo(w1) * inv_s, _bf16_hi(w1) * inv_s))
                    st_shared_u32(row_base + ((ch0 + Int32(2)) ^ h_xor) * Int32(16) + l * Int32(4), pack_f32x2_to_half2(_bf16_lo(w2) * inv_s, _bf16_hi(w2) * inv_s))
                    st_shared_u32(row_base + ((ch0 + Int32(3)) ^ h_xor) * Int32(16) + l * Int32(4), pack_f32x2_to_half2(_bf16_lo(w3) * inv_s, _bf16_hi(w3) * inv_s))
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
        tiny_mask_base_addr: Int32,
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
                    b0, b1 = u8x4_to_half2x2_fast(ks_words[ks], neg_g, neg_g)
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
            if cutlass.const_expr(self.is_bms):
                mean_scale = cvt_f16_bits_to_f32(
                    ld_shared_u16_zext(cand_row_addr + Int32(self.record_bytes + BMS_HEADER_SCALE_OFFSET))
                )
                ms_bf16x2 = pack_f32x2_to_bfloat2(mean_scale, mean_scale)
                scale0 = cute.arch.shuffle_sync(mean_scale, ltid * Int32(8))
                scale1 = cute.arch.shuffle_sync(mean_scale, ltid * Int32(8) + Int32(4))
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
                if cutlass.const_expr(self.is_bms):
                    tok_scale = cvt_f16_bits_to_f32(
                        ld_shared_u16_zext(cand_row_addr + Int32(self.layout.latent_scales_offset) + grp * Int32(2))
                    )
                    if mean_scale == Float32(0.0):
                        tok_scale = Float32(1.0)
                    s_bf16x2 = pack_f32x2_to_bfloat2(tok_scale, tok_scale)
                    mu0, mu1 = ld_shared_v2_u32(
                        cand_row_addr + Int32(self.record_bytes) + grp * Int32(32) + ltid * Int32(8)
                    )
                    b00, b01, b10, b11, b20, b21, b30, b31 = u4x16_asym_bf16x2_fma_mu(
                        u0, u1, zp, s_bf16x2, mu0, mu1, ms_bf16x2
                    )
                else:
                    zp128 = Uint32(0x43004300) | zp | (zp << Uint32(16))
                    b00, b01, b10, b11 = u4x8_sub_zp128_to_bf16x2x4(u0, zp128)
                    b20, b21, b30, b31 = u4x8_sub_zp128_to_bf16x2x4(u1, zp128)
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
                if cutlass.const_expr(self.is_bms):
                    if scale0 != Float32(0.0):
                        ks0 = Float32(1.0)
                    if scale1 != Float32(0.0):
                        ks1 = Float32(1.0)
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
            has_tiny = f16x2_has_tiny_oct(u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3)
            if ballot_sync(has_tiny) == Uint32(0):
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
                tiny_slot_addr = tiny_mask_base_addr + slot * Int32(36)
                if qk_half == Int32(0) and lane == Int32(0):
                    red_or_shared_u32(tiny_slot_addr + Int32(32), Uint32(1))
                for p2g in cutlass.range_constexpr(4):
                    g_lo_off: cutlass.Constexpr = (p2g * 2) * self.sm_p_group_bytes
                    g_hi_off: cutlass.Constexpr = (p2g * 2 + 1) * self.sm_p_group_bytes
                    p_lo, f_lo = pack_two_f16_prescaled_to_half2(pab_h2, w0_tup[p2g], w1_tup[p2g], 0)
                    p_hi, f_hi = pack_two_f16_prescaled_to_half2(pab_h2, w0_tup[p2g], w1_tup[p2g], 1)
                    st_shared_u32(sm_p_wg_addr + Int32(g_lo_off) + p_write_off, p_lo)
                    st_shared_u32(sm_p_wg_addr + Int32(g_hi_off) + p_write_off, p_hi)
                    if qk_half == Int32(0) and gid == Int32(0):
                        if f_lo != Uint32(0):
                            red_or_shared_u32(tiny_slot_addr + Int32((p2g * 2) * 4), f_lo << Uint32(c0))
                        if f_hi != Uint32(0):
                            red_or_shared_u32(tiny_slot_addr + Int32((p2g * 2 + 1) * 4), f_hi << Uint32(c0))
        else:
            st_shared_u32(sm_p_wg_addr + p_write_off, pack_f32x2_to_bfloat2(paw, pbw))
        cute.arch.barrier(barrier_id=3, number_of_threads=256)

        l16 = lane & Int32(15)
        v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
        v_grp_bytes: cutlass.Constexpr = 32 if self.is_i4 else 64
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

            if cutlass.const_expr(self.is_i8):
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
                tiny_slot_addr = tiny_mask_base_addr + slot * Int32(36)
                if ld_shared_u32(tiny_slot_addr + Int32(32)) != Uint32(0):
                    tm = ld_shared_u32(tiny_slot_addr + warp_id * Int32(4))
                    n01_sub = (
                        (Uint32(0x3800) if ((tm >> Uint32(k0)) & Uint32(1)) != Uint32(0) else Uint32(0))
                        | (Uint32(0x38000000) if ((tm >> Uint32(k1)) & Uint32(1)) != Uint32(0) else Uint32(0))
                    )
                    n23_sub = (
                        (Uint32(0x3800) if ((tm >> Uint32(k2)) & Uint32(1)) != Uint32(0) else Uint32(0))
                        | (Uint32(0x38000000) if ((tm >> Uint32(k3)) & Uint32(1)) != Uint32(0) else Uint32(0))
                    )
                    neg01 = neg01 - n01_sub
                    neg23 = neg23 - n23_sub
                pos01 = neg01 & Uint32(0x7F007F00)
                pos23 = neg23 & Uint32(0x7F007F00)
                next_code = Uint32(0)
                for nt in cutlass.range_constexpr(8):
                    code = Uint32(0)
                    if cutlass.const_expr(nt % 2 == 0):
                        code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((nt // 2) * 16))
                    else:
                        code = next_code
                    vb0, vb1 = u8x4_to_half2x2_pos(code, pos01, pos23, neg01, neg23)
                    bi_i: cutlass.Constexpr = nt * 4
                    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                        acc_frag[bi_i + 0], acc_frag[bi_i + 1], acc_frag[bi_i + 2], acc_frag[bi_i + 3],
                        pa0, pa1, pa2, pa3, vb0, vb1,
                    )
                    acc_frag[bi_i + 0] = d0
                    acc_frag[bi_i + 1] = d1
                    acc_frag[bi_i + 2] = d2
                    acc_frag[bi_i + 3] = d3
            else:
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
                elif cutlass.const_expr(self.is_int_kv):
                    k0 = ks * Int32(16) + ltid * Int32(2)
                    k1 = k0 + Int32(1)
                    k2 = k0 + Int32(8)
                    k3 = k0 + Int32(9)
                    s_off = Int32(self.layout.latent_scales_offset) + warp_id * Int32(2)
                    s0 = ld_shared_u16_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + s_off)
                    s1 = ld_shared_u16_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + s_off)
                    s8 = ld_shared_u16_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + s_off)
                    s9 = ld_shared_u16_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + s_off)
                    z_off = Int32(self.layout.latent_zps_offset) + (warp_id >> Int32(1))
                    z_shift = Uint32((warp_id & Int32(1)) * Int32(4))
                    z0 = (ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF)
                    z1 = (ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF)
                    z2 = (ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF)
                    z3 = (ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF)
                    v_ks_base = vbase + ks * Int32(16 * self.kv_smem_stride)
                    if cutlass.const_expr(self.is_bms):
                        fs0 = cvt_f16_bits_to_f32(s0)
                        fs1 = cvt_f16_bits_to_f32(s1)
                        fs8 = cvt_f16_bits_to_f32(s8)
                        fs9 = cvt_f16_bits_to_f32(s9)
                        fc0 = -(Float32(Int32(128) + Int32(z0)) * fs0)
                        fc1 = -(Float32(Int32(128) + Int32(z1)) * fs1)
                        fc8 = -(Float32(Int32(128) + Int32(z2)) * fs8)
                        fc9 = -(Float32(Int32(128) + Int32(z3)) * fs9)
                        ms_off = Int32(self.record_bytes + BMS_HEADER_SCALE_OFFSET)
                        ms0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + ms_off))
                        ms1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + ms_off))
                        ms8 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + ms_off))
                        ms9 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + ms_off))
                        next_code = Uint32(0)
                        next_mu = Uint32(0)
                        for p_idx in cutlass.range_constexpr(4):
                            code = Uint32(0)
                            mu_word = Uint32(0)
                            if cutlass.const_expr(p_idx % 2 == 0):
                                code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((p_idx // 2) * 16))
                                mu_word, next_mu = ldmatrix_m16n16x1_trans_b8(
                                    v_ks_base + Int32(self.record_bytes + (p_idx // 2) * 16)
                                )
                                mu_word = mu_word ^ Uint32(0x88888888)
                                next_mu = next_mu ^ Uint32(0x88888888)
                            else:
                                code = next_code
                                mu_word = next_mu
                            vb_e0, vb_e1 = u4x4_cand_asym_f32_fma_mu(
                                code & Uint32(0x0F0F0F0F), fs0, fs1, fs8, fs9, fc0, fc1, fc8, fc9,
                                mu_word & Uint32(0x0F0F0F0F), ms0, ms1, ms8, ms9,
                            )
                            vb_o0, vb_o1 = u4x4_cand_asym_f32_fma_mu(
                                (code >> Uint32(4)) & Uint32(0x0F0F0F0F), fs0, fs1, fs8, fs9, fc0, fc1, fc8, fc9,
                                (mu_word >> Uint32(4)) & Uint32(0x0F0F0F0F), ms0, ms1, ms8, ms9,
                            )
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
                        sh01, sl01 = bf16x2_split_f16_scales(s0 | (s1 << Uint32(16)))
                        sh89, sl89 = bf16x2_split_f16_scales(s8 | (s9 << Uint32(16)))
                        zb01 = Uint32(0xC180C180) | (z0 << Uint32(3)) | (z1 << Uint32(19))
                        zb89 = Uint32(0xC180C180) | (z2 << Uint32(3)) | (z3 << Uint32(19))
                        next_code = Uint32(0)
                        for p_idx in cutlass.range_constexpr(4):
                            code = Uint32(0)
                            if cutlass.const_expr(p_idx % 2 == 0):
                                code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((p_idx // 2) * 16))
                            else:
                                code = next_code
                            vb_e0, vb_e1 = u4x4_cand_lo_to_bf16x2x2(code, zb01, zb89, sh01, sh89, sl01, sl89)
                            vb_o0, vb_o1 = u4x4_cand_hi_to_bf16x2x2(code, zb01, zb89, sh01, sh89, sl01, sl89)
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
        tiny_mask_base_addr: Int32,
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
                sm_p_wg_addr, qk_part_wg_addr, reduce_wg_addr, tok_mask_base_addr, tiny_mask_base_addr,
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
        head_base = head_tile * Int32(self.hpb)
        row64 = Int64(query_row)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())

        length = Int32(lengths[row64])
        if length <= Int32(0):
            if split_idx == Int32(0):
                write_empty_row_and_exit(
                    latent, lse, sink, query_row, head_base, Int32(HEADS), tid,
                    hpb=self.hpb, dim=512, num_threads=self.num_threads, sinkless=self.sinkless,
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
        tiny_mask_base_addr = shared_ptr_to_u32(st.tiny_mask.data_ptr())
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
                if cutlass.const_expr(self.is_i8):
                    if lane < Int32(9):
                        st_shared_u32(tiny_mask_base_addr + (prod_slot * Int32(9) + lane) * Int32(4), Uint32(0))
                _io_gather_mla_chunk(
                    cache_base, slot_cur,
                    kv_base_addr + prod_slot * kv_stage_bytes,
                    tok_mask_base_addr + prod_slot * Int32(4),
                    mbar_base + prod_slot,
                    lane,
                    record_bytes=self.record_bytes,
                    kv_smem_stride=self.kv_smem_stride,
                    is_bms=self.is_bms,
                    page_stride_bytes=self.page_stride_bytes,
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
                sm_p_addr, qk_part_addr, reduce_addr, tok_mask_base_addr, tiny_mask_base_addr,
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
            if cutlass.const_expr(self.sinkless):
                scale0 = div_full_f32(Float32(1.0), gsum0) if gsum0 > Float32(0.0) else Float32(0.0)
                scale1 = div_full_f32(Float32(1.0), gsum1) if gsum1 > Float32(0.0) else Float32(0.0)
                lse0 = gmax0 + log2_approx(gsum0) if gsum0 > Float32(0.0) else Float32(float("-inf"))
                lse1 = gmax1 + log2_approx(gsum1) if gsum1 > Float32(0.0) else Float32(float("-inf"))
            else:
                alpha_s0, inv0, lse0 = finalize_with_sink_log2(gmax0, gsum0, Float32(sink[head_base + gid]))
                alpha_s1, inv1, lse1 = finalize_with_sink_log2(gmax1, gsum1, Float32(sink[head_base + gid + Int32(8)]))
                scale0 = alpha_s0 * inv0
                scale1 = alpha_s1 * inv1

            if cutlass.const_expr(self.is_i4):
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
                if cutlass.const_expr(self.is_i4):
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
                if cutlass.const_expr(self.is_i4):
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
    """SM120/SM121 64-head-per-CTA prefill MLA-DSA kernel (``rows > 64``, ``hpb=64, 16 warps, stages=2``).

    All 64 heads share one double-buffered async TMA KV gather (halving KV/selected traffic vs
    ``hpb=32`` and 4x vs ``hpb=16``) across 4 independent 4-warp warpgroups (512 threads/CTA).
    Q is split 32 KB SMEM + 16 regs/thread (with 4-reg RoPE) so every KV format fits <= 94 KB
    SMEM with zero spills. ``i8``/``i8:i8`` use residual-2i8 ``IMMA.16832.S8.U8`` QK and either
    ``IMMA.16832.U8.U8`` or FP16-MMA PV; ``i4``/``i4:i8`` use packed-BF16 dequantization.
    """

    def __init__(self, layout, *, pv_f16: bool = False):
        self.layout = layout
        self.content_fmt = layout.content_fmt
        self.rope_fmt = layout.rope_fmt
        self.record_bytes = int(layout.record_bytes)
        self.is_fp8 = (self.content_fmt == "fp8")
        self.is_i8 = (self.content_fmt == "i8")
        self.is_i4 = (self.content_fmt == "i4")
        self.is_bf16 = (self.content_fmt == "bf16")
        self.pv_f16 = bool(pv_f16)
        self.hpb = 64
        self.wg_heads = 16
        self.n_wg = 4
        self.bi = 16 if self.is_bf16 else 32
        self.stages = 2
        self.kv_smem_stride = self.record_bytes + (16 if (self.record_bytes % 32 == 0) else 0)
        self.head_tiles = HEADS // self.hpb  # 1
        self.num_warps = 16
        self.num_threads = 512
        self.acc_elems = 64
        self.qk_part_wg_bytes = 4096 if self.is_bf16 else 3072
        self.sm_p_wg_bytes = 512 if self.is_bf16 else 1024
        self.reduce_wg_bytes = 256
        self.q_half_bytes = 32768

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, self.stages * self.bi * self.kv_smem_stride], 128],
            "q_half": cute.struct.Align[cute.struct.MemRange[Uint8, self.q_half_bytes], 128],
            "qk_part": cute.struct.Align[cute.struct.MemRange[Float32, (self.n_wg * self.qk_part_wg_bytes) // 4], 128],
            "sm_p": cute.struct.Align[cute.struct.MemRange[Uint8, self.n_wg * self.sm_p_wg_bytes], 128],
            "reduce": cute.struct.Align[cute.struct.MemRange[Float32, (self.n_wg * self.reduce_wg_bytes) // 4], 16],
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
            grid=(rows, self.head_tiles, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _stage_q_hybrid(
        self,
        q_gmem_base: Int64,
        q_half_addr: Int32,
        qk_part_addr: Int32,
        reduce_addr: Int32,
        tid: Int32,
        wg: Int32,
        w_in_wg: Int32,
        gid: Int32,
        a_row: Int32,
        a_half: Int32,
        q_reg,
        a_rope,
        sq_frag,
    ):
        """Stage Q across all 64 heads: 32 KB in ``q_half`` + 16 regs in ``q_reg`` + 4 regs in ``a_rope``."""
        hw = tid >> Int32(3)      # 0..63
        t8 = tid & Int32(7)       # 0..7
        wg_q = hw >> Int32(4)     # 0..3
        h_in_wg = hw & Int32(15)  # 0..15
        h_xor_q = h_in_wg & Int32(7)
        h_xor_a = a_row & Int32(7)
        r_xor_q = (h_in_wg >> Int32(1)) & Int32(3)
        r_xor_a = (a_row >> Int32(1)) & Int32(3)
        row_q_ptr = q_gmem_base + Int64(hw) * Int64(576 * 2)

        qs0 = Float32(1.0)
        qs1 = Float32(1.0)

        if cutlass.const_expr(self.is_i8):
            q_words = cute.make_rmem_tensor((32,), Uint32)
            for grp in cutlass.range_constexpr(8):
                u0, u1, u2, u3 = ld_global_nc_v4_u32(row_q_ptr + Int64(grp * 128) + Int64(t8 * 16))
                q_words[grp * 4 + 0] = u0
                q_words[grp * 4 + 1] = u1
                q_words[grp * 4 + 2] = u2
                q_words[grp * 4 + 3] = u3
            r0, r1, r2, r3 = ld_global_nc_v4_u32(row_q_ptr + Int64(1024) + Int64(t8 * 16))

            am0 = bf16x16_reduce_amax(
                q_words[0], q_words[1], q_words[2], q_words[3],
                q_words[4], q_words[5], q_words[6], q_words[7], width=8,
            )
            am1 = bf16x16_reduce_amax(
                q_words[8], q_words[9], q_words[10], q_words[11],
                q_words[12], q_words[13], q_words[14], q_words[15], width=8,
            )
            am2 = bf16x16_reduce_amax(
                q_words[16], q_words[17], q_words[18], q_words[19],
                q_words[20], q_words[21], q_words[22], q_words[23], width=8,
            )
            am3 = bf16x16_reduce_amax(
                q_words[24], q_words[25], q_words[26], q_words[27],
                q_words[28], q_words[29], q_words[30], q_words[31], width=8,
            )
            amax = fmax_f32(fmax_f32(am0, am1), fmax_f32(am2, am3))
            has_nz = amax > Float32(1.0e-35)
            inv_s = div_full_f32(Float32(16128.0), amax) if has_nz else Float32(0.0)
            q_s = (amax * Float32(1.0 / 16128.0)) if has_nz else Float32(0.0)
            if t8 == Int32(0):
                st_shared_f32(reduce_addr + hw * Int32(4), q_s)

            ch = t8 >> Int32(1)
            half_off = (t8 & Int32(1)) * Int32(8)
            swiz = (ch ^ r_xor_q) * Int32(16) + half_off

            for g_pair in cutlass.range_constexpr(4):
                for g_loc in cutlass.range_constexpr(2):
                    grp: cutlass.Constexpr = g_pair * 2 + g_loc
                    hi_a, lo_a = bf16x2_pair_to_2i8_s8x4(q_words[grp * 4 + 0], q_words[grp * 4 + 1], inv_s)
                    hi_b, lo_b = bf16x2_pair_to_2i8_s8x4(q_words[grp * 4 + 2], q_words[grp * 4 + 3], inv_s)
                    hi_row = q_half_addr + ((wg_q * Int32(8) + Int32(grp)) * Int32(16) + h_in_wg) * Int32(64)
                    lo_row = qk_part_addr + ((wg_q * Int32(2) + Int32(g_loc)) * Int32(16) + h_in_wg) * Int32(64)
                    st_shared_v2_u32(hi_row + swiz, hi_a, hi_b)
                    st_shared_v2_u32(lo_row + swiz, lo_a, lo_b)
                    sh = dp4a_s32(hi_b, Uint32(0x01010101), dp4a_s32(hi_a, Uint32(0x01010101), Int32(0)))
                    sl = dp4a_s32(lo_b, Uint32(0x01010101), dp4a_s32(lo_a, Uint32(0x01010101), Int32(0)))
                    sq = (sh << Int32(7)) + sl
                    for off in (1, 2, 4):
                        sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=off)
                    if t8 == Int32(0):
                        st_shared_i32(reduce_addr + Int32(256) + (hw * Int32(2) + Int32(g_loc)) * Int32(4), sq)
                cute.arch.barrier()
                if w_in_wg == Int32(g_pair):
                    for g_loc in cutlass.range_constexpr(2):
                        lo_row = qk_part_addr + ((wg * Int32(2) + Int32(g_loc)) * Int32(16) + a_row) * Int32(64)
                        for sub32 in cutlass.range_constexpr(2):
                            ch_rd = (Int32(sub32 * 2) + a_half) ^ r_xor_a
                            la0, la1, la2, la3 = ldmatrix_m8n8x4_b16(lo_row + ch_rd * Int32(16))
                            fb: cutlass.Constexpr = (g_loc * 2 + sub32) * 4
                            q_reg[fb + 0], q_reg[fb + 1], q_reg[fb + 2], q_reg[fb + 3] = la0, la1, la2, la3
                        sq_frag[g_loc * 2 + 0] = ld_shared_i32(
                            reduce_addr + Int32(256) + ((wg * Int32(16) + gid) * Int32(2) + Int32(g_loc)) * Int32(4)
                        )
                        sq_frag[g_loc * 2 + 1] = ld_shared_i32(
                            reduce_addr + Int32(256) + ((wg * Int32(16) + gid + Int32(8)) * Int32(2) + Int32(g_loc)) * Int32(4)
                        )
                cute.arch.barrier()

            qs0 = ld_shared_f32(reduce_addr + (wg * Int32(16) + gid) * Int32(4))
            qs1 = ld_shared_f32(reduce_addr + (wg * Int32(16) + gid + Int32(8)) * Int32(4))
        elif cutlass.const_expr(self.is_fp8):
            r0, r1, r2, r3 = ld_global_nc_v4_u32(row_q_ptr + Int64(1024) + Int64(t8 * 16))
            l_q = t8 >> Int32(1)
            seg_q = t8 & Int32(1)
            ch0_q = seg_q * Int32(4)
            in_blk_0 = l_q * Int32(4) + seg_q
            in_blk_1 = l_q * Int32(4) + Int32(2) + seg_q
            for blk in cutlass.range_constexpr(4):
                u0, u1, u2, u3 = ld_global_nc_v4_u32(row_q_ptr + Int64(blk * 256) + Int64(in_blk_0 * 16))
                sm_row = q_half_addr + ((wg_q * Int32(4) + Int32(blk)) * Int32(16) + h_in_wg) * Int32(128)
                st_shared_u32(sm_row + ((ch0_q + Int32(0)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), u0)
                st_shared_u32(sm_row + ((ch0_q + Int32(1)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), u1)
                st_shared_u32(sm_row + ((ch0_q + Int32(2)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), u2)
                st_shared_u32(sm_row + ((ch0_q + Int32(3)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), u3)

                v0, v1, v2, v3 = ld_global_nc_v4_u32(row_q_ptr + Int64(blk * 256) + Int64(in_blk_1 * 16))
                tmp_row = qk_part_addr + (wg_q * Int32(16) + h_in_wg) * Int32(128)
                st_shared_u32(tmp_row + ((ch0_q + Int32(0)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), v0)
                st_shared_u32(tmp_row + ((ch0_q + Int32(1)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), v1)
                st_shared_u32(tmp_row + ((ch0_q + Int32(2)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), v2)
                st_shared_u32(tmp_row + ((ch0_q + Int32(3)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), v3)
                cute.arch.barrier()
                if w_in_wg == Int32(blk):
                    rd_row = qk_part_addr + (wg * Int32(16) + a_row) * Int32(128)
                    for j in cutlass.range_constexpr(4):
                        qa0, qa1, qa2, qa3 = ldmatrix_m8n8x4_b16(rd_row + ((Int32(j * 2) + a_half) ^ h_xor_a) * Int32(16))
                        q_reg[j * 4 + 0], q_reg[j * 4 + 1], q_reg[j * 4 + 2], q_reg[j * 4 + 3] = qa0, qa1, qa2, qa3
                cute.arch.barrier()
        else:
            r0, r1, r2, r3 = ld_global_nc_v4_u32(row_q_ptr + Int64(1024) + Int64(t8 * 16))
            l_q = t8 >> Int32(1)
            seg_q = t8 & Int32(1)
            ch0_q = seg_q * Int32(4)
            for g_pair in cutlass.range_constexpr(4):
                grp0: cutlass.Constexpr = g_pair * 2
                grp1: cutlass.Constexpr = g_pair * 2 + 1
                u0, u1, u2, u3 = ld_global_nc_v4_u32(row_q_ptr + Int64(grp0 * 128) + Int64(t8 * 16))
                sm_row = q_half_addr + ((wg_q * Int32(4) + Int32(g_pair)) * Int32(16) + h_in_wg) * Int32(128)
                if cutlass.const_expr(self.is_i4):
                    st_shared_u32(sm_row + ((ch0_q + Int32(0)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), u0)
                    st_shared_u32(sm_row + ((ch0_q + Int32(1)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), u1)
                    st_shared_u32(sm_row + ((ch0_q + Int32(2)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), u2)
                    st_shared_u32(sm_row + ((ch0_q + Int32(3)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), u3)
                else:
                    st_shared_v4_u32(sm_row + (t8 ^ h_xor_q) * Int32(16), u0, u1, u2, u3)

                v0, v1, v2, v3 = ld_global_nc_v4_u32(row_q_ptr + Int64(grp1 * 128) + Int64(t8 * 16))
                tmp_row = qk_part_addr + (wg_q * Int32(16) + h_in_wg) * Int32(128)
                if cutlass.const_expr(self.is_i4):
                    st_shared_u32(tmp_row + ((ch0_q + Int32(0)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), v0)
                    st_shared_u32(tmp_row + ((ch0_q + Int32(1)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), v1)
                    st_shared_u32(tmp_row + ((ch0_q + Int32(2)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), v2)
                    st_shared_u32(tmp_row + ((ch0_q + Int32(3)) ^ h_xor_q) * Int32(16) + l_q * Int32(4), v3)
                else:
                    st_shared_v4_u32(tmp_row + (t8 ^ h_xor_q) * Int32(16), v0, v1, v2, v3)
                cute.arch.barrier()
                if w_in_wg == Int32(g_pair):
                    rd_row = qk_part_addr + (wg * Int32(16) + a_row) * Int32(128)
                    for ks in cutlass.range_constexpr(4):
                        qa0, qa1, qa2, qa3 = ldmatrix_m8n8x4_b16(rd_row + ((Int32(ks * 2) + a_half) ^ h_xor_a) * Int32(16))
                        q_reg[ks * 4 + 0], q_reg[ks * 4 + 1], q_reg[ks * 4 + 2], q_reg[ks * 4 + 3] = qa0, qa1, qa2, qa3
                cute.arch.barrier()

        # Stage 64-dim RoPE into qk_part (8 KB), load 16-dim slice into a_rope[0..3]
        rope_tmp = qk_part_addr + (wg_q * Int32(16) + h_in_wg) * Int32(128)
        if cutlass.const_expr(self.rope_fmt == "i8"):
            l_r = t8 >> Int32(1)
            seg_r = t8 & Int32(1)
            ch0_r = seg_r * Int32(4)
            st_shared_u32(rope_tmp + ((ch0_r + Int32(0)) ^ h_xor_q) * Int32(16) + l_r * Int32(4), r0)
            st_shared_u32(rope_tmp + ((ch0_r + Int32(1)) ^ h_xor_q) * Int32(16) + l_r * Int32(4), r1)
            st_shared_u32(rope_tmp + ((ch0_r + Int32(2)) ^ h_xor_q) * Int32(16) + l_r * Int32(4), r2)
            st_shared_u32(rope_tmp + ((ch0_r + Int32(3)) ^ h_xor_q) * Int32(16) + l_r * Int32(4), r3)
        else:
            st_shared_v4_u32(rope_tmp + (t8 ^ h_xor_q) * Int32(16), r0, r1, r2, r3)
        cute.arch.barrier()
        ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
            qk_part_addr + (wg * Int32(16) + a_row) * Int32(128) + ((w_in_wg * Int32(2) + a_half) ^ h_xor_a) * Int32(16)
        )
        a_rope[0], a_rope[1], a_rope[2], a_rope[3] = ar0, ar1, ar2, ar3
        cute.arch.barrier()
        return qs0, qs1

    @cute.jit
    def _qk_slab8(
        self,
        kv_buf: Int32,
        q_half_addr: Int32,
        c_base: Int32,
        wg: Int32,
        w_in_wg: Int32,
        lane: Int32,
        gid: Int32,
        ltid: Int32,
        a_row: Int32,
        a_half: Int32,
        q_reg,
        a_rope,
        sq_frag,
        qs0: Float32,
        qs1: Float32,
    ):
        """Compute this warp's 128-dim + 16-dim RoPE QK partial for an 8-key slab starting at ``c_base``."""
        h_xor_a = a_row & Int32(7)
        r_xor_a = (a_row >> Int32(1)) & Int32(3)
        cand_row_addr = kv_buf + (c_base + gid) * Int32(self.kv_smem_stride)
        c0 = c_base + ltid * Int32(2)
        rec0 = kv_buf + c0 * Int32(self.kv_smem_stride)
        rec1 = rec0 + Int32(self.kv_smem_stride)

        qk0 = Float32(0.0)
        qk1 = Float32(0.0)
        qk2 = Float32(0.0)
        qk3 = Float32(0.0)

        if cutlass.const_expr(self.is_i8):
            k_lane = kv_buf + (c_base + (lane & Int32(7))) * Int32(self.kv_smem_stride) + (lane >> Int32(3)) * Int32(16)
            sc_base = Int32(self.layout.latent_scales_offset)
            zp_base = Int32(self.layout.latent_zps_offset)
            for g_loc in cutlass.range_constexpr(2):
                grp = w_in_wg * Int32(2) + Int32(g_loc)
                k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + grp * Int32(64))
                hi_row = q_half_addr + ((wg * Int32(8) + grp) * Int32(16) + a_row) * Int32(64)
                d0, d1, d2, d3 = Int32(0), Int32(0), Int32(0), Int32(0)
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(hi_row + (a_half ^ r_xor_a) * Int32(16))
                d0, d1, d2, d3 = imma_m16n8k32_s8_u8(d0, d1, d2, d3, a0, a1, a2, a3, k0, k1)
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(hi_row + ((Int32(2) + a_half) ^ r_xor_a) * Int32(16))
                d0, d1, d2, d3 = imma_m16n8k32_s8_u8(d0, d1, d2, d3, a0, a1, a2, a3, k2, k3)

                sq0 = sq_frag[g_loc * 2 + 0]
                sq1 = sq_frag[g_loc * 2 + 1]
                z0 = ld_shared_u8_zext(rec0 + zp_base + grp).to(Int32)
                z1 = ld_shared_u8_zext(rec1 + zp_base + grp).to(Int32)
                d0 = (d0 << Int32(7)) - sq0 * z0
                d1 = (d1 << Int32(7)) - sq0 * z1
                d2 = (d2 << Int32(7)) - sq1 * z0
                d3 = (d3 << Int32(7)) - sq1 * z1

                fb0: cutlass.Constexpr = (g_loc * 2 + 0) * 4
                fb1: cutlass.Constexpr = (g_loc * 2 + 1) * 4
                d0, d1, d2, d3 = imma_m16n8k32_s8_u8(
                    d0, d1, d2, d3, q_reg[fb0 + 0], q_reg[fb0 + 1], q_reg[fb0 + 2], q_reg[fb0 + 3], k0, k1
                )
                d0, d1, d2, d3 = imma_m16n8k32_s8_u8(
                    d0, d1, d2, d3, q_reg[fb1 + 0], q_reg[fb1 + 1], q_reg[fb1 + 2], q_reg[fb1 + 3], k2, k3
                )
                ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec0 + sc_base + grp * Int32(2)))
                ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec1 + sc_base + grp * Int32(2)))
                qk0 = qk0 + d0.to(Float32) * ks0
                qk1 = qk1 + d1.to(Float32) * ks1
                qk2 = qk2 + d2.to(Float32) * ks0
                qk3 = qk3 + d3.to(Float32) * ks1
            qk0 = qk0 * qs0
            qk1 = qk1 * qs0
            qk2 = qk2 * qs1
            qk3 = qk3 * qs1
        elif cutlass.const_expr(self.is_fp8):
            blk = w_in_wg
            t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            sm_row = q_half_addr + ((wg * Int32(4) + blk) * Int32(16) + a_row) * Int32(128)
            kb0 = cand_row_addr + blk * Int32(128) + ltid * Int32(32)
            u0, u1, u2, u3 = ld_shared_v4_u32(kb0)
            hk0_w = (u0, u1, u2, u3)
            for j in cutlass.range_constexpr(4):
                b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(hk0_w[j])
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(sm_row + ((Int32(j * 2) + a_half) ^ h_xor_a) * Int32(16))
                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
            v0, v1, v2, v3 = ld_shared_v4_u32(kb0 + Int32(16))
            hk1_w = (v0, v1, v2, v3)
            for j in cutlass.range_constexpr(4):
                b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(hk1_w[j])
                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(
                    t0, t1, t2, t3, q_reg[j * 4 + 0], q_reg[j * 4 + 1], q_reg[j * 4 + 2], q_reg[j * 4 + 3], b0, b1
                )
            sc_off = Int32(512) + blk * Int32(4)
            ks0 = ld_shared_f32(rec0 + sc_off)
            ks1 = ld_shared_f32(rec1 + sc_off)
            qk0, qk1, qk2, qk3 = t0 * ks0, t1 * ks1, t2 * ks0, t3 * ks1
        elif cutlass.const_expr(self.is_i4):
            zp_byte = ld_shared_u8_zext(cand_row_addr + Int32(self.layout.latent_zps_offset) + w_in_wg)
            sm_row = q_half_addr + ((wg * Int32(4) + w_in_wg) * Int32(16) + a_row) * Int32(128)
            for g_loc in cutlass.range_constexpr(2):
                grp = w_in_wg * Int32(2) + Int32(g_loc)
                t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                zp = (zp_byte >> Uint32(g_loc * 4)) & Uint32(0xF)
                zp128 = Uint32(0x43004300) | zp | (zp << Uint32(16))
                u0, u1 = ld_shared_v2_u32(cand_row_addr + grp * Int32(32) + ltid * Int32(8))
                b00, b01, b10, b11 = u4x8_sub_zp128_to_bf16x2x4(u0, zp128)
                b20, b21, b30, b31 = u4x8_sub_zp128_to_bf16x2x4(u1, zp128)
                bs = (b00, b01, b10, b11, b20, b21, b30, b31)
                for ks in cutlass.range_constexpr(4):
                    if cutlass.const_expr(g_loc == 0):
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(sm_row + ((Int32(ks * 2) + a_half) ^ h_xor_a) * Int32(16))
                        t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, bs[ks * 2], bs[ks * 2 + 1])
                    else:
                        t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(
                            t0, t1, t2, t3,
                            q_reg[ks * 4 + 0], q_reg[ks * 4 + 1], q_reg[ks * 4 + 2], q_reg[ks * 4 + 3],
                            bs[ks * 2], bs[ks * 2 + 1],
                        )
                sc_off = Int32(self.layout.latent_scales_offset) + grp * Int32(2)
                ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec0 + sc_off))
                ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec1 + sc_off))
                qk0 = qk0 + t0 * ks0
                qk1 = qk1 + t1 * ks1
                qk2 = qk2 + t2 * ks0
                qk3 = qk3 + t3 * ks1
        else:
            sm_row = q_half_addr + ((wg * Int32(4) + w_in_wg) * Int32(16) + a_row) * Int32(128)
            k_grp0 = cand_row_addr + (w_in_wg * Int32(2)) * Int32(128)
            for ks in cutlass.range_constexpr(4):
                b0 = ld_shared_u32(k_grp0 + Int32(ks * 32) + ltid * Int32(4))
                b1 = ld_shared_u32(k_grp0 + Int32(ks * 32 + 16) + ltid * Int32(4))
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(sm_row + ((Int32(ks * 2) + a_half) ^ h_xor_a) * Int32(16))
                qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1)
            k_grp1 = k_grp0 + Int32(128)
            for ks in cutlass.range_constexpr(4):
                b0 = ld_shared_u32(k_grp1 + Int32(ks * 32) + ltid * Int32(4))
                b1 = ld_shared_u32(k_grp1 + Int32(ks * 32 + 16) + ltid * Int32(4))
                qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(
                    qk0, qk1, qk2, qk3,
                    q_reg[ks * 4 + 0], q_reg[ks * 4 + 1], q_reg[ks * 4 + 2], q_reg[ks * 4 + 3], b0, b1,
                )

        # Add 16-dim RoPE slice directly in registers via a_rope[0..3]
        rope_row_addr = cand_row_addr + Int32(self.layout.rope_payload_offset)
        if cutlass.const_expr(self.rope_fmt == "i8"):
            r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.layout.rope_meta_offset))
            rw = ld_shared_u32(rope_row_addr + ltid * Int32(16) + w_in_wg * Int32(4))
            rb0, rb1 = u8x4_rope_to_bf16x2x2(rw, r_scale, r_offset)
        else:
            r_off = w_in_wg * Int32(32)
            rb0 = ld_shared_u32(rope_row_addr + r_off + ltid * Int32(4))
            rb1 = ld_shared_u32(rope_row_addr + r_off + Int32(16) + ltid * Int32(4))
        qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(
            qk0, qk1, qk2, qk3, a_rope[0], a_rope[1], a_rope[2], a_rope[3], rb0, rb1
        )
        return qk0, qk1, qk2, qk3

    @cute.jit
    def _pv_i8_imma_2groups(
        self,
        kv_buf: Int32,
        sm_p_wg_addr: Int32,
        w_in_wg: Int32,
        lane: Int32,
        ltid: Int32,
        acc_frag,
    ):
        """32-key PV via ``IMMA.16832.U8.U8`` + ``dp4a`` ZP cancellation across 2 latent groups."""
        st_b: cutlass.Constexpr = self.kv_smem_stride
        row_a = kv_buf + (ltid * Int32(2)) * Int32(st_b)
        l16 = lane & Int32(15)
        v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
        vbase0 = kv_buf + v_perm_row * Int32(st_b) + w_in_wg * Int32(128)

        a0, a1, a2, a3 = ld_shared_v4_u32(sm_p_wg_addr + lane * Int32(16))
        b0, b1, b2, b3 = ld_shared_v4_u32(sm_p_wg_addr + Int32(512) + lane * Int32(16))

        for g_step in cutlass.range_constexpr(2):
            grp = w_in_wg * Int32(2) + Int32(g_step)
            z_base = row_a + Int32(self.layout.latent_zps_offset) + grp
            s_base = row_a + Int32(self.layout.latent_scales_offset) + grp * Int32(2)

            z0_a = ld_shared_u8_zext(z_base)
            z1_a = ld_shared_u8_zext(z_base + Int32(st_b))
            z2_a = ld_shared_u8_zext(z_base + Int32(8 * st_b))
            z3_a = ld_shared_u8_zext(z_base + Int32(9 * st_b))
            zps_a = z0_a | (z1_a << Uint32(8)) | (z2_a << Uint32(16)) | (z3_a << Uint32(24))
            z0_b = ld_shared_u8_zext(z_base + Int32(16 * st_b))
            z1_b = ld_shared_u8_zext(z_base + Int32(17 * st_b))
            z2_b = ld_shared_u8_zext(z_base + Int32(24 * st_b))
            z3_b = ld_shared_u8_zext(z_base + Int32(25 * st_b))
            zps_b = z0_b | (z1_b << Uint32(8)) | (z2_b << Uint32(16)) | (z3_b << Uint32(24))

            s0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base))
            s1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(st_b)))
            s8 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(8 * st_b)))
            s9 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(9 * st_b)))
            sb0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(16 * st_b)))
            sb1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(17 * st_b)))
            sb8 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(24 * st_b)))
            sb9 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(25 * st_b)))

            w0_0, w0_1 = _bf16_lo(a0) * s0, _bf16_hi(a0) * s1
            w0_2, w0_3 = _bf16_lo(a2) * s8, _bf16_hi(a2) * s9
            w2_0, w2_1 = _bf16_lo(b0) * sb0, _bf16_hi(b0) * sb1
            w2_2, w2_3 = _bf16_lo(b2) * sb8, _bf16_hi(b2) * sb9
            mx0 = fmax_f32(
                fmax_f32(fmax_f32(w0_0, w0_1), fmax_f32(w0_2, w0_3)),
                fmax_f32(fmax_f32(w2_0, w2_1), fmax_f32(w2_2, w2_3)),
            )
            for off in (1, 2):
                mx0 = fmax_f32(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=off))
            nz0 = mx0 > Float32(1.0e-35)
            inv0 = (rcp_approx_ftz(mx0) * Float32(254.5)) if nz0 else Float32(0.0)
            usc0 = (mx0 * Float32(1.0 / 254.5)) if nz0 else Float32(0.0)
            p0 = f32x4_to_u8x4(w0_0, w0_1, w0_2, w0_3, inv0)
            p2 = f32x4_to_u8x4(w2_0, w2_1, w2_2, w2_3, inv0)
            z0 = dp4a_u32(p2, zps_b, dp4a_u32(p0, zps_a, Int32(0)))
            for off in (1, 2):
                z0 = z0 + cute.arch.shuffle_sync_bfly(z0, offset=off)

            w1_0, w1_1 = _bf16_lo(a1) * s0, _bf16_hi(a1) * s1
            w1_2, w1_3 = _bf16_lo(a3) * s8, _bf16_hi(a3) * s9
            w3_0, w3_1 = _bf16_lo(b1) * sb0, _bf16_hi(b1) * sb1
            w3_2, w3_3 = _bf16_lo(b3) * sb8, _bf16_hi(b3) * sb9
            mx1 = fmax_f32(
                fmax_f32(fmax_f32(w1_0, w1_1), fmax_f32(w1_2, w1_3)),
                fmax_f32(fmax_f32(w3_0, w3_1), fmax_f32(w3_2, w3_3)),
            )
            for off in (1, 2):
                mx1 = fmax_f32(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=off))
            nz1 = mx1 > Float32(1.0e-35)
            inv1 = (rcp_approx_ftz(mx1) * Float32(254.5)) if nz1 else Float32(0.0)
            usc1 = (mx1 * Float32(1.0 / 254.5)) if nz1 else Float32(0.0)
            p1 = f32x4_to_u8x4(w1_0, w1_1, w1_2, w1_3, inv1)
            p3 = f32x4_to_u8x4(w3_0, w3_1, w3_2, w3_3, inv1)
            z1 = dp4a_u32(p3, zps_b, dp4a_u32(p1, zps_a, Int32(0)))
            for off in (1, 2):
                z1 = z1 + cute.arch.shuffle_sync_bfly(z1, offset=off)

            nz0_i = Int32(0) - z0
            nz1_i = Int32(0) - z1
            v_g_base = vbase0 + Int32(g_step * 64)
            v_s1_base = v_g_base + Int32(16 * st_b)
            acc_off: cutlass.Constexpr = g_step * 32
            nxt_a = Uint32(0)
            nxt_b = Uint32(0)
            for nt in cutlass.range_constexpr(8):
                ca = Uint32(0)
                cb = Uint32(0)
                if cutlass.const_expr(nt % 2 == 0):
                    ca, nxt_a = ldmatrix_m16n16x1_trans_b8(v_g_base + Int32((nt // 2) * 16))
                    cb, nxt_b = ldmatrix_m16n16x1_trans_b8(v_s1_base + Int32((nt // 2) * 16))
                else:
                    ca = nxt_a
                    cb = nxt_b
                d0, d1, d2, d3 = imma_m16n8k32_u8(nz0_i, nz0_i, nz1_i, nz1_i, p0, p1, p2, p3, ca, cb)
                bi_i: cutlass.Constexpr = acc_off + nt * 4
                acc_frag[bi_i + 0] = acc_frag[bi_i + 0] + d0.to(Float32) * usc0
                acc_frag[bi_i + 1] = acc_frag[bi_i + 1] + d1.to(Float32) * usc0
                acc_frag[bi_i + 2] = acc_frag[bi_i + 2] + d2.to(Float32) * usc1
                acc_frag[bi_i + 3] = acc_frag[bi_i + 3] + d3.to(Float32) * usc1

    @cute.jit
    def _sum_qk_part_3(
        self,
        rd_base: Int32,
        b0: Float32,
        b1: Float32,
        b2: Float32,
        b3: Float32,
    ):
        p0, p1, p2, p3 = ld_shared_v4_f32(rd_base)
        q0, q1, q2, q3 = ld_shared_v4_f32(rd_base + Int32(512))
        r0, r1, r2, r3 = ld_shared_v4_f32(rd_base + Int32(1024))
        return (b0 + p0) + (q0 + r0), (b1 + p1) + (q1 + r1), (b2 + p2) + (q2 + r2), (b3 + p3) + (q3 + r3)

    @cute.jit
    def _compute_chunk_mma(
        self,
        kv_buf: Int32,
        q_half_addr: Int32,
        qk_part_wg_addr: Int32,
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
        a_row: Int32,
        a_half: Int32,
        q_reg,
        a_rope,
        sq_frag,
        qs0: Float32,
        qs1: Float32,
        acc_frag,
        gmax0: Float32,
        gsum0: Float32,
        gmax1: Float32,
        gsum1: Float32,
    ):
        if cutlass.const_expr(self.is_bf16):
            # bi=16: 2 slabs of 8 keys reduced across 4 K-split warps in 1 barrier
            s0_0, s0_1, s0_2, s0_3 = self._qk_slab8(
                kv_buf, q_half_addr, Int32(0), wg, w_in_wg, lane, gid, ltid,
                a_row, a_half, q_reg, a_rope, sq_frag, qs0, qs1,
            )
            s1_0, s1_1, s1_2, s1_3 = self._qk_slab8(
                kv_buf, q_half_addr, Int32(8), wg, w_in_wg, lane, gid, ltid,
                a_row, a_half, q_reg, a_rope, sq_frag, qs0, qs1,
            )
            st_base = qk_part_wg_addr + w_in_wg * Int32(1024) + lane * Int32(32)
            st_shared_v4_f32(st_base, s0_0, s0_1, s0_2, s0_3)
            st_shared_v4_f32(st_base + Int32(16), s1_0, s1_1, s1_2, s1_3)
            wg_barrier_128(wg)

            h_half = w_in_wg >> Int32(1)
            cand_half = w_in_wg & Int32(1)
            rd_off = lane * Int32(32) + cand_half * Int32(16) + h_half * Int32(8)
            qa = Float32(0.0)
            qb = Float32(0.0)
            for w_src in cutlass.range_constexpr(4):
                p0, p1 = ld_shared_v2_f32(qk_part_wg_addr + Int32(w_src * 1024) + rd_off)
                qa = qa + p0
                qb = qb + p1

            valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
            c0 = cand_half * Int32(8) + ltid * Int32(2)
            lmax_r, lsum_r, pa, pb = qk_mask_and_local_softmax_1row(
                qa, qb, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            if ltid == Int32(0):
                st_shared_v2_f32(
                    reduce_wg_addr + (cand_half * Int32(8) + gid) * Int32(16) + h_half * Int32(8),
                    lmax_r, lsum_r,
                )
            wg_barrier_128(wg)

            m0a, s0a, m1a, s1a = ld_shared_v4_f32(reduce_wg_addr + gid * Int32(16))
            m0b, s0b, m1b, s1b = ld_shared_v4_f32(reduce_wg_addr + (Int32(8) + gid) * Int32(16))
            bmax0 = fmax_f32(m0a, m0b)
            bmax1 = fmax_f32(m1a, m1b)
            bsum0 = (
                (s0a * exp2_approx(m0a - bmax0) if m0a > Float32(-1.0e29) else Float32(0.0))
                + (s0b * exp2_approx(m0b - bmax0) if m0b > Float32(-1.0e29) else Float32(0.0))
            )
            bsum1 = (
                (s1a * exp2_approx(m1a - bmax1) if m1a > Float32(-1.0e29) else Float32(0.0))
                + (s1b * exp2_approx(m1b - bmax1) if m1b > Float32(-1.0e29) else Float32(0.0))
            )
            new_m0 = fmax_f32(gmax0, bmax0)
            new_m1 = fmax_f32(gmax1, bmax1)
            alpha0 = exp2_approx(gmax0 - new_m0) if gmax0 > Float32(-1.0e29) else Float32(0.0)
            alpha1 = exp2_approx(gmax1 - new_m1) if gmax1 > Float32(-1.0e29) else Float32(0.0)
            bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
            bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
            gsum0 = gsum0 * alpha0 + bsum0 * bscale0
            gsum1 = gsum1 * alpha1 + bsum1 * bscale1
            gmax0 = new_m0
            gmax1 = new_m1
            for nt in cutlass.range_constexpr(16):
                bi_i: cutlass.Constexpr = nt * 4
                acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
                acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
                acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
                acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1

            new_m_r = new_m0 if h_half == Int32(0) else new_m1
            wr_r = exp2_approx(lmax_r - new_m_r) if lmax_r > Float32(-1.0e29) else Float32(0.0)
            st_shared_u32(
                sm_p_wg_addr + lane * Int32(16) + cand_half * Int32(8) + h_half * Int32(4),
                pack_f32x2_to_bfloat2(pa * wr_r, pb * wr_r),
            )
            wg_barrier_128(wg)

            pa0, pa1, pa2, pa3 = ld_shared_v4_u32(sm_p_wg_addr + lane * Int32(16))
            matrix = lane >> Int32(3)
            matrix_row = lane & Int32(7)
            krow = (matrix & Int32(1)) * Int32(8) + matrix_row
            v_row_base = kv_buf + krow * Int32(self.kv_smem_stride) + w_in_wg * Int32(256)
            for g_step in cutlass.range_constexpr(2):
                acc_off: cutlass.Constexpr = g_step * 32
                v_g_row = v_row_base + Int32(g_step * 128)
                for pair in cutlass.range_constexpr(4):
                    col_off = Int32(pair * 32) + (matrix >> Int32(1)) * Int32(16)
                    b0, b1, b2, b3 = ldmatrix_m8n8x4_trans_b16(v_g_row + col_off)
                    i0: cutlass.Constexpr = acc_off + (pair * 2) * 4
                    i1: cutlass.Constexpr = acc_off + (pair * 2 + 1) * 4
                    d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                        acc_frag[i0 + 0], acc_frag[i0 + 1], acc_frag[i0 + 2], acc_frag[i0 + 3],
                        pa0, pa1, pa2, pa3, b0, b1,
                    )
                    acc_frag[i0 + 0], acc_frag[i0 + 1], acc_frag[i0 + 2], acc_frag[i0 + 3] = d0, d1, d2, d3
                    e0, e1, e2, e3 = mma_m16n8k16_f32_bf16(
                        acc_frag[i1 + 0], acc_frag[i1 + 1], acc_frag[i1 + 2], acc_frag[i1 + 3],
                        pa0, pa1, pa2, pa3, b2, b3,
                    )
                    acc_frag[i1 + 0], acc_frag[i1 + 1], acc_frag[i1 + 2], acc_frag[i1 + 3] = e0, e1, e2, e3
            return gmax0, gsum0, gmax1, gsum1

        # bi=32: Pass A (slabs 0, 1: keys 0..15) then Pass B (slabs 2, 3: keys 16..31)
        s0_0, s0_1, s0_2, s0_3 = self._qk_slab8(
            kv_buf, q_half_addr, Int32(0), wg, w_in_wg, lane, gid, ltid,
            a_row, a_half, q_reg, a_rope, sq_frag, qs0, qs1,
        )
        s1_0, s1_1, s1_2, s1_3 = self._qk_slab8(
            kv_buf, q_half_addr, Int32(8), wg, w_in_wg, lane, gid, ltid,
            a_row, a_half, q_reg, a_rope, sq_frag, qs0, qs1,
        )
        if w_in_wg != Int32(0):
            st_shared_v4_f32(qk_part_wg_addr + (w_in_wg - Int32(1)) * Int32(512) + lane * Int32(16), s0_0, s0_1, s0_2, s0_3)
        if w_in_wg != Int32(1):
            idx1 = Int32(0) if w_in_wg == Int32(0) else (w_in_wg - Int32(1))
            st_shared_v4_f32(qk_part_wg_addr + Int32(1536) + idx1 * Int32(512) + lane * Int32(16), s1_0, s1_1, s1_2, s1_3)
        wg_barrier_128(wg)

        my_qk0, my_qk1, my_qk2, my_qk3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if w_in_wg < Int32(2):
            my_qk0, my_qk1, my_qk2, my_qk3 = self._sum_qk_part_3(
                qk_part_wg_addr + w_in_wg * Int32(1536) + lane * Int32(16),
                s0_0 if w_in_wg == Int32(0) else s1_0,
                s0_1 if w_in_wg == Int32(0) else s1_1,
                s0_2 if w_in_wg == Int32(0) else s1_2,
                s0_3 if w_in_wg == Int32(0) else s1_3,
            )

        # Pass B (keys 16..31) runs while Pass A reads retire, then barrier before reusing qk_part_wg
        s2_0, s2_1, s2_2, s2_3 = self._qk_slab8(
            kv_buf, q_half_addr, Int32(16), wg, w_in_wg, lane, gid, ltid,
            a_row, a_half, q_reg, a_rope, sq_frag, qs0, qs1,
        )
        s3_0, s3_1, s3_2, s3_3 = self._qk_slab8(
            kv_buf, q_half_addr, Int32(24), wg, w_in_wg, lane, gid, ltid,
            a_row, a_half, q_reg, a_rope, sq_frag, qs0, qs1,
        )
        wg_barrier_128(wg)
        if w_in_wg != Int32(2):
            idx2 = w_in_wg if w_in_wg < Int32(2) else Int32(2)
            st_shared_v4_f32(qk_part_wg_addr + idx2 * Int32(512) + lane * Int32(16), s2_0, s2_1, s2_2, s2_3)
        if w_in_wg != Int32(3):
            st_shared_v4_f32(qk_part_wg_addr + Int32(1536) + w_in_wg * Int32(512) + lane * Int32(16), s3_0, s3_1, s3_2, s3_3)
        wg_barrier_128(wg)

        if w_in_wg >= Int32(2):
            my_qk0, my_qk1, my_qk2, my_qk3 = self._sum_qk_part_3(
                qk_part_wg_addr + (w_in_wg - Int32(2)) * Int32(1536) + lane * Int32(16),
                s2_0 if w_in_wg == Int32(2) else s3_0,
                s2_1 if w_in_wg == Int32(2) else s3_1,
                s2_2 if w_in_wg == Int32(2) else s3_2,
                s2_3 if w_in_wg == Int32(2) else s3_3,
            )

        # Single-barrier warpgroup softmax across the 4 slabs (8 keys per warp)
        valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
        c0 = w_in_wg * Int32(8) + ltid * Int32(2)
        v0 = (valid_mask >> Uint32(c0)) & Uint32(1)
        v1 = (valid_mask >> Uint32(c0 + Int32(1))) & Uint32(1)
        s0_0 = (my_qk0 * sm_scale_log2) if v0 != Uint32(0) else Float32(-1.0e30)
        s0_1 = (my_qk1 * sm_scale_log2) if v1 != Uint32(0) else Float32(-1.0e30)
        s1_0 = (my_qk2 * sm_scale_log2) if v0 != Uint32(0) else Float32(-1.0e30)
        s1_1 = (my_qk3 * sm_scale_log2) if v1 != Uint32(0) else Float32(-1.0e30)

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

        # Write 1-copy sm_p directly in MMA A-fragment layout (512 B per 16-key slab)
        slab_p = w_in_wg >> Int32(1)
        sub_p = w_in_wg & Int32(1)
        dst_p = sm_p_wg_addr + slab_p * Int32(512) + lane * Int32(16) + sub_p * Int32(8)
        if cutlass.const_expr(self.is_i8 and self.pv_f16):
            st_shared_v2_u32(dst_p, pack_f32x2_to_half2(p0_lo, p1_lo), pack_f32x2_to_half2(p0_hi, p1_hi))
        else:
            st_shared_v2_u32(dst_p, pack_f32x2_to_bfloat2(p0_lo, p1_lo), pack_f32x2_to_bfloat2(p0_hi, p1_hi))
        wg_barrier_128(wg)

        # Value MMA: each of the 4 warps in wg owns two 64-dim latent groups (128 dims)
        if cutlass.const_expr(self.is_i8 and not self.pv_f16):
            self._pv_i8_imma_2groups(kv_buf, sm_p_wg_addr, w_in_wg, lane, ltid, acc_frag)
            return gmax0, gsum0, gmax1, gsum1

        l16 = lane & Int32(15)
        v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
        v_grp_bytes: cutlass.Constexpr = 32 if self.is_i4 else 64
        vbase0 = kv_buf + v_perm_row * Int32(self.kv_smem_stride) + w_in_wg * Int32(2 * v_grp_bytes)

        for ks in cutlass.range_constexpr(2):
            r0, r1, r2, r3 = ld_shared_v4_u32(sm_p_wg_addr + Int32(ks * 512) + lane * Int32(16))
            k0 = Int32(ks * 16) + ltid * Int32(2)
            k1 = k0 + Int32(1)
            k2 = k0 + Int32(8)
            k3 = k0 + Int32(9)
            if cutlass.const_expr(self.is_fp8):
                sc_off = Int32(512) + w_in_wg * Int32(4)
                s0 = ld_shared_f32(kv_buf + k0 * Int32(self.kv_smem_stride) + sc_off)
                s1 = ld_shared_f32(kv_buf + k1 * Int32(self.kv_smem_stride) + sc_off)
                s8 = ld_shared_f32(kv_buf + k2 * Int32(self.kv_smem_stride) + sc_off)
                s9 = ld_shared_f32(kv_buf + k3 * Int32(self.kv_smem_stride) + sc_off)
                pa0 = pack_f32x2_to_bfloat2(_bf16_lo(r0) * s0, _bf16_hi(r0) * s1)
                pa1 = pack_f32x2_to_bfloat2(_bf16_lo(r1) * s0, _bf16_hi(r1) * s1)
                pa2 = pack_f32x2_to_bfloat2(_bf16_lo(r2) * s8, _bf16_hi(r2) * s9)
                pa3 = pack_f32x2_to_bfloat2(_bf16_lo(r3) * s8, _bf16_hi(r3) * s9)
                for g_step in cutlass.range_constexpr(2):
                    acc_off: cutlass.Constexpr = g_step * 32
                    v_ks_base = vbase0 + Int32(g_step * 64 + ks * 16 * self.kv_smem_stride)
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
                        acc_frag[bi_i + 0], acc_frag[bi_i + 1], acc_frag[bi_i + 2], acc_frag[bi_i + 3] = d0, d1, d2, d3
            elif cutlass.const_expr(self.is_i8):
                for g_step in cutlass.range_constexpr(2):
                    grp = w_in_wg * Int32(2) + Int32(g_step)
                    acc_off: cutlass.Constexpr = g_step * 32
                    s_off = Int32(self.layout.latent_scales_offset) + grp * Int32(2)
                    s0 = ld_shared_u16_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + s_off)
                    s1 = ld_shared_u16_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + s_off)
                    s8 = ld_shared_u16_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + s_off)
                    s9 = ld_shared_u16_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + s_off)
                    sc01 = s0 | (s1 << Uint32(16))
                    sc89 = s8 | (s9 << Uint32(16))
                    z_off = Int32(self.layout.latent_zps_offset) + grp
                    z0 = ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off)
                    z1 = ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off)
                    z2 = ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off)
                    z3 = ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off)
                    neg01, neg23 = u8_zps_to_neg_half2x2(z0, z1, z2, z3)
                    sc01, neg01 = prescale_f16_pair_and_neg(sc01, neg01)
                    sc89, neg23 = prescale_f16_pair_and_neg(sc89, neg23)
                    pa0 = half2_mul(r0, sc01)
                    pa1 = half2_mul(r1, sc01)
                    pa2 = half2_mul(r2, sc89)
                    pa3 = half2_mul(r3, sc89)
                    v_ks_base = vbase0 + Int32(g_step * 64 + ks * 16 * self.kv_smem_stride)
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
                        acc_frag[bi_i + 0], acc_frag[bi_i + 1], acc_frag[bi_i + 2], acc_frag[bi_i + 3] = d0, d1, d2, d3
            else:
                z_off = Int32(self.layout.latent_zps_offset) + w_in_wg
                zb0 = ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off)
                zb1 = ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off)
                zb2 = ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off)
                zb3 = ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off)
                for g_step in cutlass.range_constexpr(2):
                    grp = w_in_wg * Int32(2) + Int32(g_step)
                    acc_off: cutlass.Constexpr = g_step * 32
                    s_off = Int32(self.layout.latent_scales_offset) + grp * Int32(2)
                    s0 = ld_shared_u16_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + s_off)
                    s1 = ld_shared_u16_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + s_off)
                    s8 = ld_shared_u16_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + s_off)
                    s9 = ld_shared_u16_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + s_off)
                    sh01, sl01 = bf16x2_split_f16_scales(s0 | (s1 << Uint32(16)))
                    sh89, sl89 = bf16x2_split_f16_scales(s8 | (s9 << Uint32(16)))
                    z_shift: cutlass.Constexpr = g_step * 4
                    z0 = (zb0 >> Uint32(z_shift)) & Uint32(0xF)
                    z1 = (zb1 >> Uint32(z_shift)) & Uint32(0xF)
                    z2 = (zb2 >> Uint32(z_shift)) & Uint32(0xF)
                    z3 = (zb3 >> Uint32(z_shift)) & Uint32(0xF)
                    zb01 = Uint32(0xC180C180) | (z0 << Uint32(3)) | (z1 << Uint32(19))
                    zb89 = Uint32(0xC180C180) | (z2 << Uint32(3)) | (z3 << Uint32(19))
                    v_ks_base = vbase0 + Int32(g_step * 32 + ks * 16 * self.kv_smem_stride)
                    next_code = Uint32(0)
                    for p_idx in cutlass.range_constexpr(4):
                        code = Uint32(0)
                        if cutlass.const_expr(p_idx % 2 == 0):
                            code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((p_idx // 2) * 16))
                        else:
                            code = next_code
                        vb_e0, vb_e1 = u4x4_cand_lo_to_bf16x2x2(code, zb01, zb89, sh01, sh89, sl01, sl89)
                        vb_o0, vb_o1 = u4x4_cand_hi_to_bf16x2x2(code, zb01, zb89, sh01, sh89, sl01, sl89)
                        ev: cutlass.Constexpr = acc_off + (p_idx * 2) * 4
                        od: cutlass.Constexpr = acc_off + (p_idx * 2 + 1) * 4
                        d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                            acc_frag[ev + 0], acc_frag[ev + 1], acc_frag[ev + 2], acc_frag[ev + 3],
                            r0, r1, r2, r3, vb_e0, vb_e1,
                        )
                        acc_frag[ev + 0], acc_frag[ev + 1], acc_frag[ev + 2], acc_frag[ev + 3] = d0, d1, d2, d3
                        e0, e1, e2, e3 = mma_m16n8k16_f32_bf16(
                            acc_frag[od + 0], acc_frag[od + 1], acc_frag[od + 2], acc_frag[od + 3],
                            r0, r1, r2, r3, vb_o0, vb_o1,
                        )
                        acc_frag[od + 0], acc_frag[od + 1], acc_frag[od + 2], acc_frag[od + 3] = e0, e1, e2, e3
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
        query_row = Int32(cute.arch.block_idx()[0])
        head_tile = Int32(cute.arch.block_idx()[1])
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
        q_half_addr = shared_ptr_to_u32(st.q_half.data_ptr())
        qk_part_addr = shared_ptr_to_u32(st.qk_part.data_ptr())
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        tok_mask_base_addr = shared_ptr_to_u32(st.tok_mask.data_ptr())
        mbar_base = st.mbar.data_ptr()

        if tid == Int32(0):
            for mb_i in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_base + Int32(mb_i), Int32(33))
                cute.arch.mbarrier_init(mbar_base + Int32(self.stages + mb_i), Int32(self.num_threads))
            fence_mbarrier_init_release_cluster()
        cute.arch.barrier()

        kv_stage_bytes = Int32(self.bi * self.kv_smem_stride)
        cache_base = Int64(cache.toint())
        sel_row_base = row64 * Int64(UNION)

        # Prologue: warp 0 launches initial 2 TMA stages overlapped with Q staging!
        if warp_id == Int32(0):
            for st_i in cutlass.range_constexpr(self.stages):
                if Int32(st_i) < active_chunks:
                    tok_i = Int32(st_i * self.bi) + lane
                    slot_i = Int32(-1)
                    if lane < Int32(self.bi) and tok_i < length:
                        slot_i = Int32(selected[sel_row_base + Int64(tok_i)])
                    _io_gather_mla_chunk(
                        cache_base, slot_i,
                        kv_base_addr + Int32(st_i) * kv_stage_bytes,
                        tok_mask_base_addr + Int32(st_i * 4),
                        mbar_base + Int32(st_i),
                        lane,
                        record_bytes=self.record_bytes,
                        kv_smem_stride=self.kv_smem_stride,
                        bi=self.bi,
                    )

        wg = warp_id >> Int32(2)
        w_in_wg = warp_id & Int32(3)
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_half = (lane >> Int32(4)) & Int32(1)
        q_gmem_base = Int64(query.toint()) + (row64 * Int64(HEADS) + Int64(head_base)) * Int64(576 * 2)

        q_reg = cute.make_rmem_tensor((16,), Uint32)
        a_rope = cute.make_rmem_tensor((4,), Uint32)
        sq_frag = cute.make_rmem_tensor((4,), Int32)
        qs0, qs1 = self._stage_q_hybrid(
            q_gmem_base, q_half_addr, qk_part_addr, reduce_addr,
            tid, wg, w_in_wg, gid, a_row, a_half, q_reg, a_rope, sq_frag,
        )

        qk_part_wg_addr = qk_part_addr + wg * Int32(self.qk_part_wg_bytes)
        sm_p_wg_addr = sm_p_addr + wg * Int32(self.sm_p_wg_bytes)
        reduce_wg_addr = reduce_addr + wg * Int32(self.reduce_wg_bytes)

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
        emp_phase = Int32(0)
        for it in cutlass.range(active_chunks, unroll=1):
            cute.arch.mbarrier_wait(mbar_base + slot, phase=phase)
            kv_buf = kv_base_addr + slot * kv_stage_bytes
            gmax0, gsum0, gmax1, gsum1 = self._compute_chunk_mma(
                kv_buf, q_half_addr, qk_part_wg_addr, sm_p_wg_addr, reduce_wg_addr,
                tok_mask_base_addr, sm_scale_log2, wg, w_in_wg, lane, gid, ltid, slot,
                a_row, a_half, q_reg, a_rope, sq_frag, qs0, qs1, acc_frag,
                gmax0, gsum0, gmax1, gsum1,
            )
            cute.arch.mbarrier_arrive(mbar_base + Int32(self.stages) + slot)
            nxt_c = Int32(it) + Int32(self.stages)
            if warp_id == Int32(0) and nxt_c < active_chunks:
                cute.arch.mbarrier_wait(mbar_base + Int32(self.stages) + slot, phase=emp_phase)
                tok_n = nxt_c * Int32(self.bi) + lane
                slot_n = Int32(-1)
                if lane < Int32(self.bi) and tok_n < length:
                    slot_n = Int32(selected[sel_row_base + Int64(tok_n)])
                _io_gather_mla_chunk(
                    cache_base, slot_n,
                    kv_base_addr + slot * kv_stage_bytes,
                    tok_mask_base_addr + slot * Int32(4),
                    mbar_base + slot,
                    lane,
                    record_bytes=self.record_bytes,
                    kv_smem_stride=self.kv_smem_stride,
                    bi=self.bi,
                )
            slot = slot ^ Int32(1)
            if slot == Int32(0):
                phase = phase ^ Int32(1)
                emp_phase = emp_phase ^ Int32(1)

        if cutlass.const_expr(not self.is_bf16):
            if ltid == Int32(0):
                st_shared_v2_f32(reduce_wg_addr + (w_in_wg * Int32(8) + gid) * Int32(8), gsum0, gsum1)
            wg_barrier_128(wg)
            tot_gsum0 = Float32(0.0)
            tot_gsum1 = Float32(0.0)
            for w_i in cutlass.range_constexpr(4):
                s0v, s1v = ld_shared_v2_f32(reduce_wg_addr + (Int32(w_i * 8) + gid) * Int32(8))
                tot_gsum0 = tot_gsum0 + s0v
                tot_gsum1 = tot_gsum1 + s1v
        else:
            tot_gsum0 = gsum0
            tot_gsum1 = gsum1

        # All 512 threads done with q_half: reuse 32 KB q_half as 4 x 8 KB coalesced emit staging
        cute.arch.barrier()

        wg_head_base = head_base + wg * Int32(16)
        out_smem_wg = q_half_addr + wg * Int32(8 * 1024)
        out_row_base0 = Int64(latent.toint()) + (row64 * Int64(HEADS) + Int64(wg_head_base)) * Int64(512 * 2)
        out_row_base1 = out_row_base0 + Int64(8 * 512 * 2)
        alpha_s0, inv0, lse0 = finalize_with_sink_log2(gmax0, tot_gsum0, Float32(sink[wg_head_base + gid]))
        alpha_s1, inv1, lse1 = finalize_with_sink_log2(gmax1, tot_gsum1, Float32(sink[wg_head_base + gid + Int32(8)]))
        scale0 = alpha_s0 * inv0
        scale1 = alpha_s1 * inv1

        if w_in_wg == Int32(0) and ltid == Int32(0):
            lse_row_base = row64 * Int64(HEADS) + Int64(wg_head_base)
            lse[lse_row_base + Int64(gid)] = lse0
            lse[lse_row_base + Int64(gid + Int32(8))] = lse1

        h_xor0 = gid & Int32(7)
        sm_h = out_smem_wg + gid * Int32(1024)
        # Emit heads 0..7 of this warpgroup, then heads 8..15
        for h_pass in cutlass.range_constexpr(2):
            sc = scale0 if cutlass.const_expr(h_pass == 0) else scale1
            if cutlass.const_expr(h_pass == 1):
                wg_barrier_128(wg)
            if cutlass.const_expr(self.is_i4):
                for g_step in cutlass.range_constexpr(2):
                    acc_off: cutlass.Constexpr = g_step * 32
                    c_chunk = w_in_wg * Int32(2) + Int32(g_step)
                    for p_idx in cutlass.range_constexpr(4):
                        ev: cutlass.Constexpr = acc_off + (p_idx * 2) * 4 + h_pass * 2
                        od: cutlass.Constexpr = acc_off + (p_idx * 2 + 1) * 4 + h_pass * 2
                        swiz_c = (c_chunk * Int32(8) + Int32(p_idx * 2) + (ltid >> Int32(1))) ^ h_xor0
                        off_a = swiz_c * Int32(16) + (ltid & Int32(1)) * Int32(8)
                        st_shared_u32(sm_h + off_a, pack_f32x2_to_bfloat2(acc_frag[ev + 0] * sc, acc_frag[od + 0] * sc))
                        st_shared_u32(sm_h + off_a + Int32(4), pack_f32x2_to_bfloat2(acc_frag[ev + 1] * sc, acc_frag[od + 1] * sc))
            else:
                for g_step in cutlass.range_constexpr(2):
                    acc_off: cutlass.Constexpr = g_step * 32
                    c_chunk = w_in_wg * Int32(2) + Int32(g_step)
                    for nt in cutlass.range_constexpr(8):
                        bi_i: cutlass.Constexpr = acc_off + nt * 4 + h_pass * 2
                        swiz_c = (c_chunk * Int32(8) + Int32(nt)) ^ h_xor0
                        c_off = swiz_c * Int32(16) + ltid * Int32(4)
                        st_shared_u32(sm_h + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 0] * sc, acc_frag[bi_i + 1] * sc))
            coalesced_emit_8x512_u16_from_smem_4warp(
                out_smem_wg,
                out_row_base0 if cutlass.const_expr(h_pass == 0) else out_row_base1,
                Int64(512 * 2),
                wg,
                w_in_wg,
                lane,
            )


_QUAD_Q_ROW_BYTES = 576 * 2 + 16  # 1168 B (16 B pad holds mbar/scales/masks/stats)
_QUAD_Q_BYTES = 64 * _QUAD_Q_ROW_BYTES - 16  # 74,736 B
_QUAD_MBAR_OFF = 576 * 2  # 1152 B
# The finished heads are staged over the dead Q rows: 16 heads x 512 BF16 from the Q base.
_QUAD_STAGE_BYTES = 16 * 512 * 2
# The 16 B row pads hold per-head Float32 side data, four heads per row, for all 64 heads.
_QUAD_PAD_HEAD_ROWS = 64 // (16 // 4)  # 16 pad rows per per-head array
_QUAD_SCALE_ROW = 1  # Q scales (integer KV only)
_QUAD_MASK_ROW = _QUAD_SCALE_ROW + _QUAD_PAD_HEAD_ROWS  # token masks of the two key halves
_QUAD_GMAX_ROW = _QUAD_MASK_ROW + 1  # running row maxima
_QUAD_GSUM_ROW = _QUAD_GMAX_ROW + _QUAD_PAD_HEAD_ROWS  # running row sums
# Pad row of the two gather mbarriers. An mbarrier's memory must never be reused as plain data
# without ``mbarrier.inval``: when the context is switched out mid-kernel (a second process
# time-slicing the GPU), its restored state overwrites what was stored there. Row 0's pad lies
# inside the staged output (head 1 of each 16-head group, dims 72..79), so they live in the first
# pad row past every other pad-row user.
_QUAD_MBAR_ROW = _QUAD_GSUM_ROW + _QUAD_PAD_HEAD_ROWS
_QUAD_MBAR_BASE = _QUAD_MBAR_ROW * _QUAD_Q_ROW_BYTES + _QUAD_MBAR_OFF
assert _QUAD_STAGE_BYTES <= _QUAD_MBAR_BASE and _QUAD_MBAR_BASE + 16 <= _QUAD_Q_BYTES and _QUAD_MBAR_BASE % 16 == 0
_QUAD_MASK = -1.0e30


@cute.jit
def _quad_gmax_addr(q_addr: Int32, hg: Int32, h_in_hg: Int32) -> Int32:
    """Running row maxima (64 Float32) packed into unused Q pad rows 18..33."""
    pad_row = Int32(_QUAD_GMAX_ROW) + hg * Int32(4) + (h_in_hg >> Int32(2))
    return q_addr + pad_row * Int32(_QUAD_Q_ROW_BYTES) + Int32(_QUAD_MBAR_OFF) + (h_in_hg & Int32(3)) * Int32(4)


@cute.jit
def _quad_gsum_addr(q_addr: Int32, hg: Int32, h_in_hg: Int32) -> Int32:
    """Running row sums (64 Float32) packed into unused Q pad rows 34..49."""
    pad_row = Int32(_QUAD_GSUM_ROW) + hg * Int32(4) + (h_in_hg >> Int32(2))
    return q_addr + pad_row * Int32(_QUAD_Q_ROW_BYTES) + Int32(_QUAD_MBAR_OFF) + (h_in_hg & Int32(3)) * Int32(4)


class _PrefillQuadHG:
    """8-warp (256-thread, hpb=64, CHUNK=64) integer-KV MLA prefill kernel (i4, i4:i8, i4m, i4m:i8, i8, i8:i8).

    All 64 heads share every sparse KV fetch per CTA (halving KV HBM traffic vs hpb=32),
    with 2x QK and 4x PV dequantization reuse, overlapped 2x32-key TMA/register-snapshot
    pipelining, branchless conditional 2^14/2^-14 small-scale PV balancing (0 < |s| < 1.0) for i8/i8:i8, and
    zero register spills on both sm_120 and sm_121.
    """

    def __init__(self, layout):
        self.layout = layout
        self.content_fmt = layout.content_fmt
        self.rope_fmt = layout.rope_fmt
        self.record_bytes = int(layout.record_bytes)
        self.is_i8 = self.content_fmt == "i8"
        self.is_bms = self.content_fmt == "i4m"
        self.is_i4 = self.content_fmt in ("i4", "i4m")
        self.i8_rope = self.rope_fmt == "i8"
        self.page_stride_bytes = (
            mla_bms_page_layout(layout, page_rows=KV_BMS_SEAL_ROWS).page_stride_bytes
            if self.is_bms
            else 0
        )
        self.kv_smem_stride = (
            self.record_bytes + BMS_HEADER_BYTES if self.is_bms else self.record_bytes
        )
        self.group_bytes = 32 if self.is_i4 else 64
        self.rope_offset = int(layout.rope_payload_offset)
        self.rope_meta_offset = int(layout.rope_meta_offset)
        self.scales_offset = int(layout.latent_scales_offset)
        self.zps_offset = int(layout.latent_zps_offset)
        self.p_slab_bytes = 2048
        self.p_half_bytes = 4096
        self.sum_offset = 4096
        self.staging_bytes = 8192
        self.kv_bytes = max(32 * self.kv_smem_stride, self.staging_bytes)
        self.num_threads = 256

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "q": cute.struct.Align[cute.struct.MemRange[Uint8, _QUAD_Q_BYTES], 16],
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, self.kv_bytes], 16],
            "p": cute.struct.Align[cute.struct.MemRange[Uint8, self.p_half_bytes], 16],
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
        if cutlass.const_expr(self.is_bms):
            if rows > Int32(0):
                self.kernel(query, cache, selected, lengths, sink, latent, lse).launch(
                    grid=(rows, 1, 1),
                    block=(self.num_threads, 1, 1),
                    stream=stream,
                )
        else:
            self.kernel(query, cache, selected, lengths, sink, latent, lse).launch(
                grid=(rows, 1, 1),
                block=(self.num_threads, 1, 1),
                stream=stream,
            )

    @cute.jit
    def _q_scale_addr(self, q_addr: Int32, hg: Int32, h: Int32) -> Int32:
        pad_row = Int32(_QUAD_SCALE_ROW) + hg * Int32(4) + (h >> Int32(2))
        return q_addr + pad_row * Int32(_QUAD_Q_ROW_BYTES) + Int32(_QUAD_MBAR_OFF) + (h & Int32(3)) * Int32(4)

    @cute.jit
    def _tok_mask_addr(self, q_addr: Int32, half_idx: Int32) -> Int32:
        return q_addr + Int32(_QUAD_MASK_ROW * _QUAD_Q_ROW_BYTES + _QUAD_MBAR_OFF) + half_idx * Int32(4)

    @cute.jit
    def _stage_query(self, q_gmem_base: Int64, q_addr: Int32, tid: Int32):
        if cutlass.const_expr(self.is_i8):
            warp_id = tid >> Int32(5)
            lane = tid & Int32(31)
            for h_iter in cutlass.range(8, unroll=1):
                qh = warp_id * Int32(8) + Int32(h_iter)
                hg = qh >> Int32(4)
                head = qh & Int32(15)
                src_head = q_gmem_base + qh.to(Int64) * Int64(576 * 2)
                u0_0, u0_1, u0_2, u0_3 = ld_global_nc_v4_u32(src_head + Int64(lane * 16))
                u1_0, u1_1, u1_2, u1_3 = ld_global_nc_v4_u32(src_head + Int64((lane + Int32(32)) * 16))
                amax = bf16x16_reduce_amax(u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, width=32)
                has_nz = amax > Float32(1.0e-35)
                q_exp_bits = (f32_to_raw_bits(amax) & Uint32(0x7F800000)) - Uint32(4 << 23)
                inv_s = u32_as_f32(Uint32(254 << 23) - q_exp_bits) if has_nz else Float32(0.0)
                q_s = u32_as_f32(q_exp_bits) if has_nz else Float32(0.0)
                if lane == Int32(0):
                    st_shared_f32(self._q_scale_addr(q_addr, hg, head), q_s)
                q_row_smem = q_addr + qh * Int32(_QUAD_Q_ROW_BYTES)
                u_tup = ((u0_0, u0_1, u0_2, u0_3), (u1_0, u1_1, u1_2, u1_3))
                for seg_i in cutlass.range_constexpr(2):
                    v_loc = lane + Int32(seg_i * 32)
                    ub = v_loc >> Int32(2)
                    half_seg = (v_loc >> Int32(1)) & Int32(1)
                    in_half = v_loc & Int32(1)
                    dst_u = q_row_smem + ub * Int32(64) + half_seg * Int32(32) + in_half * Int32(8)
                    w_0, w_1, w_2, w_3 = u_tup[seg_i]
                    st_shared_u32(dst_u, pack_f32x2_to_half2(_bf16_lo(w_0) * inv_s, _bf16_hi(w_0) * inv_s))
                    st_shared_u32(dst_u + Int32(16), pack_f32x2_to_half2(_bf16_lo(w_1) * inv_s, _bf16_hi(w_1) * inv_s))
                    st_shared_u32(dst_u + Int32(4), pack_f32x2_to_half2(_bf16_lo(w_2) * inv_s, _bf16_hi(w_2) * inv_s))
                    st_shared_u32(dst_u + Int32(20), pack_f32x2_to_half2(_bf16_lo(w_3) * inv_s, _bf16_hi(w_3) * inv_s))
            for r_pass in cutlass.range_constexpr(2):
                idx_r = tid + Int32(r_pass * 256)
                qh = idx_r >> Int32(3)
                rc = idx_r & Int32(7)
                r0, r1, r2, r3 = ld_global_nc_v4_u32(q_gmem_base + qh.to(Int64) * Int64(576 * 2) + Int64(1024 + rc * 16))
                dst_rope = q_addr + qh * Int32(_QUAD_Q_ROW_BYTES) + Int32(1024)
                if cutlass.const_expr(self.i8_rope):
                    ub_loc = rc >> Int32(2)
                    half_seg = (rc >> Int32(1)) & Int32(1)
                    in_half = rc & Int32(1)
                    dst_u = dst_rope + ub_loc * Int32(64) + half_seg * Int32(32) + in_half * Int32(8)
                    st_shared_u32(dst_u, r0)
                    st_shared_u32(dst_u + Int32(16), r1)
                    st_shared_u32(dst_u + Int32(4), r2)
                    st_shared_u32(dst_u + Int32(20), r3)
                else:
                    st_shared_v4_u32(dst_rope + rc * Int32(16), r0, r1, r2, r3)
        else:
            hg = tid >> Int32(6)
            t = tid & Int32(63)
            unit = t
            while unit < Int32(16 * 18):
                head = unit // Int32(18)
                ub = unit - head * Int32(18)
                qh = hg * Int32(16) + head
                src = q_gmem_base + qh.to(Int64) * Int64(576 * 2) + (ub * Int32(64)).to(Int64)
                w0, w1, w2, w3 = ld_global_nc_v4_u32(src)
                w4, w5, w6, w7 = ld_global_nc_v4_u32(src + Int64(16))
                w8, w9, w10, w11 = ld_global_nc_v4_u32(src + Int64(32))
                w12, w13, w14, w15 = ld_global_nc_v4_u32(src + Int64(48))
                dst = q_addr + qh * Int32(_QUAD_Q_ROW_BYTES) + ub * Int32(64)
                if ub < Int32(16):
                    st_shared_v4_u32(dst, w0, w4, w8, w12)
                    st_shared_v4_u32(dst + Int32(16), w1, w5, w9, w13)
                    st_shared_v4_u32(dst + Int32(32), w2, w6, w10, w14)
                    st_shared_v4_u32(dst + Int32(48), w3, w7, w11, w15)
                else:
                    if cutlass.const_expr(self.i8_rope):
                        st_shared_v4_u32(dst, w0, w2, w4, w6)
                        st_shared_v4_u32(dst + Int32(16), w1, w3, w5, w7)
                        st_shared_v4_u32(dst + Int32(32), w8, w10, w12, w14)
                        st_shared_v4_u32(dst + Int32(48), w9, w11, w13, w15)
                    else:
                        st_shared_v4_u32(dst, w0, w1, w2, w3)
                        st_shared_v4_u32(dst + Int32(16), w4, w5, w6, w7)
                        st_shared_v4_u32(dst + Int32(32), w8, w9, w10, w11)
                        st_shared_v4_u32(dst + Int32(48), w12, w13, w14, w15)
                unit = unit + Int32(64)

    @cute.jit
    def _scores(self, q_base_addr: Int32, q_pair: Int32, s_kv: Int32, first_in_half: Int32, lane: Int32):
        rec: cutlass.Constexpr = self.kv_smem_stride
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_col_bytes = (lane >> Int32(4)) * Int32(16)
        q_addr = q_base_addr + q_pair * Int32(2 * 16 * _QUAD_Q_ROW_BYTES)
        q0_lane = q_addr + a_row * Int32(_QUAD_Q_ROW_BYTES) + a_col_bytes
        q1_lane = q0_lane + Int32(16 * _QUAD_Q_ROW_BYTES)
        k_lane = s_kv + (first_in_half + (lane & Int32(7))) * Int32(rec) + (lane >> Int32(3)) * Int32(16)
        rec_b = s_kv + (first_in_half + gid) * Int32(rec)
        rec_c = s_kv + (first_in_half + ltid * Int32(2)) * Int32(rec)

        qk0_0, qk0_1, qk0_2, qk0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        qk1_0, qk1_1, qk1_2, qk1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        if cutlass.const_expr(self.is_i8):
            for slab in cutlass.range(8, unroll=1):
                k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + Int32(slab) * Int32(64))
                k_slab = (k0, k1, k2, k3)
                neg_g = Uint32(0xE400E400) | (
                    ld_shared_u8_zext(rec_b + Int32(self.zps_offset) + Int32(slab)) * Uint32(0x00010001)
                )
                p0_0, p0_1, p0_2, p0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                p1_0, p1_1, p1_2, p1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                slab_q = Int32(slab) * Int32(128)
                for step in cutlass.range_constexpr(4):
                    b0, b1 = u8x4_to_half2x2_fast(k_slab[step], neg_g, neg_g)
                    off_q = slab_q + Int32(step * 32)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q0_lane + off_q)
                    p0_0, p0_1, p0_2, p0_3 = f16_mma_m16n8k16_f32(p0_0, p0_1, p0_2, p0_3, a0, a1, a2, a3, b0, b1)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q1_lane + off_q)
                    p1_0, p1_1, p1_2, p1_3 = f16_mma_m16n8k16_f32(p1_0, p1_1, p1_2, p1_3, a0, a1, a2, a3, b0, b1)
                sc_off = Int32(self.scales_offset) + Int32(slab) * Int32(2)
                s0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec_c + sc_off))
                s1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec_c + Int32(rec) + sc_off))
                qk0_0, qk0_1 = qk0_0 + p0_0 * s0, qk0_1 + p0_1 * s1
                qk0_2, qk0_3 = qk0_2 + p0_2 * s0, qk0_3 + p0_3 * s1
                qk1_0, qk1_1 = qk1_0 + p1_0 * s0, qk1_1 + p1_1 * s1
                qk1_2, qk1_3 = qk1_2 + p1_2 * s0, qk1_3 + p1_3 * s1
            hg_a = q_pair * Int32(2)
            qs0 = ld_shared_f32(self._q_scale_addr(q_base_addr, hg_a, gid))
            qs1 = ld_shared_f32(self._q_scale_addr(q_base_addr, hg_a, gid + Int32(8)))
            qk0_0, qk0_1, qk0_2, qk0_3 = qk0_0 * qs0, qk0_1 * qs0, qk0_2 * qs1, qk0_3 * qs1
            hg_b = hg_a + Int32(1)
            qs0 = ld_shared_f32(self._q_scale_addr(q_base_addr, hg_b, gid))
            qs1 = ld_shared_f32(self._q_scale_addr(q_base_addr, hg_b, gid + Int32(8)))
            qk1_0, qk1_1, qk1_2, qk1_3 = qk1_0 * qs0, qk1_1 * qs0, qk1_2 * qs1, qk1_3 * qs1
        else:
            if cutlass.const_expr(self.is_bms):
                mean_scale = cvt_f16_bits_to_f32(
                    ld_shared_u16_zext(rec_b + Int32(self.record_bytes + BMS_HEADER_SCALE_OFFSET))
                )
                ms_bf16x2 = pack_f32x2_to_bfloat2(mean_scale, mean_scale)
                scale0 = cute.arch.shuffle_sync(mean_scale, ltid * Int32(8))
                scale1 = cute.arch.shuffle_sync(mean_scale, ltid * Int32(8) + Int32(4))
            for slab in cutlass.range(4, unroll=1):
                sl32 = Int32(slab)
                ik0, ik1, ik2, ik3 = ldmatrix_m8n8x4_b16(k_lane + sl32 * Int32(64))
                ik_slab = (ik0, ik1, ik2, ik3)
                if cutlass.const_expr(self.is_bms):
                    im0, im1, im2, im3 = ldmatrix_m8n8x4_b16(
                        k_lane + Int32(self.record_bytes) + sl32 * Int32(64)
                    )
                    im_slab = (im0, im1, im2, im3)
                zp_byte = ld_shared_u8_zext(rec_b + Int32(self.zps_offset) + sl32)
                for sub in cutlass.range_constexpr(2):
                    g_i = sl32 * Int32(2) + Int32(sub)
                    p0_0, p0_1, p0_2, p0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    p1_0, p1_1, p1_2, p1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    zp_val = (zp_byte >> Uint32(4 * sub)) & Uint32(0xF)
                    if cutlass.const_expr(self.is_bms):
                        neg_mz = _neg_128_zp_bf16x2(zp_val)
                        tok_scale = cvt_f16_bits_to_f32(
                            ld_shared_u16_zext(rec_b + Int32(self.scales_offset) + g_i * Int32(2))
                        )
                        if mean_scale == Float32(0.0):
                            tok_scale = Float32(1.0)
                        s_bf16x2 = pack_f32x2_to_bfloat2(tok_scale, tok_scale)
                    else:
                        zp = Uint32(0x43004300) | zp_val * Uint32(0x00010001)
                    for step in cutlass.range_constexpr(2):
                        j: cutlass.Constexpr = sub * 2 + step
                        if cutlass.const_expr(self.is_bms):
                            o0, o1, o2, o3 = u4x8_asym_bf16x2_fma_mu(
                                ik_slab[j], neg_mz, s_bf16x2, im_slab[j], ms_bf16x2
                            )
                        else:
                            o0, o1, o2, o3 = u4x8_sub_zp128_to_bf16x2x4(ik_slab[j], zp)
                        q_off = (sl32 * Int32(4) + Int32(j)) * Int32(64)
                        ia0, ia1, ia2, ia3 = ldmatrix_m8n8x4_b16(q0_lane + q_off)
                        p0_0, p0_1, p0_2, p0_3 = mma_m16n8k16_f32_bf16(p0_0, p0_1, p0_2, p0_3, ia0, ia1, ia2, ia3, o0, o1)
                        ia0, ia1, ia2, ia3 = ldmatrix_m8n8x4_b16(q1_lane + q_off)
                        p1_0, p1_1, p1_2, p1_3 = mma_m16n8k16_f32_bf16(p1_0, p1_1, p1_2, p1_3, ia0, ia1, ia2, ia3, o0, o1)
                        ia0, ia1, ia2, ia3 = ldmatrix_m8n8x4_b16(q0_lane + q_off + Int32(32))
                        p0_0, p0_1, p0_2, p0_3 = mma_m16n8k16_f32_bf16(p0_0, p0_1, p0_2, p0_3, ia0, ia1, ia2, ia3, o2, o3)
                        ia0, ia1, ia2, ia3 = ldmatrix_m8n8x4_b16(q1_lane + q_off + Int32(32))
                        p1_0, p1_1, p1_2, p1_3 = mma_m16n8k16_f32_bf16(p1_0, p1_1, p1_2, p1_3, ia0, ia1, ia2, ia3, o2, o3)
                    s0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec_c + Int32(self.scales_offset) + g_i * Int32(2)))
                    s1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec_c + Int32(rec + self.scales_offset) + g_i * Int32(2)))
                    if cutlass.const_expr(self.is_bms):
                        if scale0 != Float32(0.0):
                            s0 = Float32(1.0)
                        if scale1 != Float32(0.0):
                            s1 = Float32(1.0)
                    qk0_0, qk0_1 = qk0_0 + p0_0 * s0, qk0_1 + p0_1 * s1
                    qk0_2, qk0_3 = qk0_2 + p0_2 * s0, qk0_3 + p0_3 * s1
                    qk1_0, qk1_1 = qk1_0 + p1_0 * s0, qk1_1 + p1_1 * s1
                    qk1_2, qk1_3 = qk1_2 + p1_2 * s0, qk1_3 + p1_3 * s1

        if cutlass.const_expr(self.i8_rope):
            r_scale = ld_shared_f32(rec_b + Int32(self.rope_meta_offset))
            r_offset = ld_shared_f32(rec_b + Int32(self.rope_meta_offset + 4))
            k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + Int32(self.rope_offset))
            k_slab = (k0, k1, k2, k3)
            for step in cutlass.range_constexpr(4):
                b0, b1 = u8x4_rope_to_bf16x2x2(k_slab[step], r_scale, r_offset)
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q0_lane + Int32(1024 + step * 32))
                qk0_0, qk0_1, qk0_2, qk0_3 = mma_m16n8k16_f32_bf16(qk0_0, qk0_1, qk0_2, qk0_3, a0, a1, a2, a3, b0, b1)
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q1_lane + Int32(1024 + step * 32))
                qk1_0, qk1_1, qk1_2, qk1_3 = mma_m16n8k16_f32_bf16(qk1_0, qk1_1, qk1_2, qk1_3, a0, a1, a2, a3, b0, b1)
        else:
            for r_slab in cutlass.range_constexpr(2):
                s64: cutlass.Constexpr = r_slab * 64
                rk0, rk1, rk2, rk3 = ldmatrix_m8n8x4_b16(k_lane + Int32(self.rope_offset + s64))
                rk_slab = (rk0, rk1, rk2, rk3)
                for step in cutlass.range_constexpr(2):
                    rb0, rb1 = rk_slab[step * 2], rk_slab[step * 2 + 1]
                    ra0, ra1, ra2, ra3 = ldmatrix_m8n8x4_b16(q0_lane + Int32(1024 + s64 + step * 32))
                    qk0_0, qk0_1, qk0_2, qk0_3 = mma_m16n8k16_f32_bf16(qk0_0, qk0_1, qk0_2, qk0_3, ra0, ra1, ra2, ra3, rb0, rb1)
                    ra0, ra1, ra2, ra3 = ldmatrix_m8n8x4_b16(q1_lane + Int32(1024 + s64 + step * 32))
                    qk1_0, qk1_1, qk1_2, qk1_3 = mma_m16n8k16_f32_bf16(qk1_0, qk1_1, qk1_2, qk1_3, ra0, ra1, ra2, ra3, rb0, rb1)
                cute.arch.sync_warp()
        return [qk0_0, qk0_1, qk0_2, qk0_3], [qk1_0, qk1_1, qk1_2, qk1_3]

    @cute.jit
    def _snapshot_values(self, slab_addr: Int32, warp_id: Int32, lane: Int32):
        rec: cutlass.Constexpr = self.kv_smem_stride
        l16 = lane & Int32(15)
        v_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
        v_lane = slab_addr + v_row * Int32(rec) + warp_id * Int32(self.group_bytes)
        codes = []
        for b in cutlass.range_constexpr(self.group_bytes // 16):
            f0, f1 = ldmatrix_m16n16x1_trans_b8(v_lane + Int32(b * 16))
            codes.append(f0)
            codes.append(f1)
        ltid = lane & Int32(3)
        row_lane = slab_addr + v_row * Int32(rec)
        m0, m1 = ldmatrix_m16n16x1_trans_b8(row_lane + Int32(self.scales_offset))
        if warp_id >= Int32(4):
            m0 = m1
        s_src = (warp_id & Int32(3)) * Int32(8) + ltid
        s_lo = cute.arch.shuffle_sync(m0, s_src)
        s_hi = cute.arch.shuffle_sync(m0, s_src + Int32(4))
        sc01 = byte_perm(s_lo, s_hi, Int32(0x5140))
        sc89 = byte_perm(s_lo, s_hi, Int32(0x7362))
        n0, n1 = ldmatrix_m16n16x1_trans_b8(row_lane + Int32(self.zps_offset & ~15))
        if cutlass.const_expr(self.zps_offset & 15):
            n0 = n1
        if cutlass.const_expr(self.is_i4):
            zps = cute.arch.shuffle_sync(n0, (warp_id >> Int32(1)) * Int32(4) + ltid)
            zps = (zps >> ((warp_id & Int32(1)) * Int32(4)).to(Uint32)) & Uint32(0x0F0F0F0F)
        else:
            zps = cute.arch.shuffle_sync(n0, warp_id * Int32(4) + ltid)
        if cutlass.const_expr(self.is_bms):
            mu_codes = []
            for b in cutlass.range_constexpr(self.group_bytes // 16):
                mu0, mu1 = ldmatrix_m16n16x1_trans_b8(v_lane + Int32(self.record_bytes + b * 16))
                mu_codes.append(mu0 ^ Uint32(0x88888888))
                mu_codes.append(mu1 ^ Uint32(0x88888888))
            k0 = ltid * Int32(2)
            ms_off = Int32(self.record_bytes + BMS_HEADER_SCALE_OFFSET)
            mh0 = ld_shared_u16_zext(slab_addr + k0 * Int32(rec) + ms_off)
            mh1 = ld_shared_u16_zext(slab_addr + (k0 + Int32(1)) * Int32(rec) + ms_off)
            mh8 = ld_shared_u16_zext(slab_addr + (k0 + Int32(8)) * Int32(rec) + ms_off)
            mh9 = ld_shared_u16_zext(slab_addr + (k0 + Int32(9)) * Int32(rec) + ms_off)
            ms01 = mh0 | (mh1 << Uint32(16))
            ms89 = mh8 | (mh9 << Uint32(16))
            return codes, sc01, sc89, zps, mu_codes, ms01, ms89
        return codes, sc01, sc89, zps, None, Uint32(0), Uint32(0)

    @cute.jit
    def _pv_slab(
        self,
        acc,
        src_p: Int32,
        slab_idx: cutlass.Constexpr,
        codes,
        sc01: Uint32,
        sc89: Uint32,
        zps: Uint32,
        mu_codes=None,
        ms01: Uint32 = Uint32(0),
        ms89: Uint32 = Uint32(0),
    ):
        if cutlass.const_expr(self.is_i8):
            neg01, neg23 = u8x4_zps_word_to_neg_half2x2(zps)
            sc01, neg01 = prescale_f16_pair_and_neg(sc01, neg01)
            sc89, neg23 = prescale_f16_pair_and_neg(sc89, neg23)
            p_regs = []
            for hg in cutlass.range_constexpr(4):
                p0, p1, p2, p3 = ld_shared_v4_u32(src_p + Int32(slab_idx * 2048 + hg * 512))
                p_regs.append((half2_mul(p0, sc01), half2_mul(p1, sc01), half2_mul(p2, sc89), half2_mul(p3, sc89)))
            for n in cutlass.range_constexpr(8):
                b0, b1 = u8x4_to_half2x2(codes[n], neg01, neg23)
                for hg in cutlass.range_constexpr(4):
                    p0, p1, p2, p3 = p_regs[hg]
                    acc[hg][n * 4], acc[hg][n * 4 + 1], acc[hg][n * 4 + 2], acc[hg][n * 4 + 3] = f16_mma_m16n8k16_f32(
                        acc[hg][n * 4], acc[hg][n * 4 + 1], acc[hg][n * 4 + 2], acc[hg][n * 4 + 3], p0, p1, p2, p3, b0, b1,
                    )
        elif cutlass.const_expr(self.is_bms):
            fs0 = cvt_f16_bits_to_f32(sc01 & Uint32(0xFFFF))
            fs1 = cvt_f16_bits_to_f32((sc01 >> Uint32(16)) & Uint32(0xFFFF))
            fs8 = cvt_f16_bits_to_f32(sc89 & Uint32(0xFFFF))
            fs9 = cvt_f16_bits_to_f32((sc89 >> Uint32(16)) & Uint32(0xFFFF))
            z0 = zps & Uint32(0xF)
            z1 = (zps >> Uint32(8)) & Uint32(0xF)
            z2 = (zps >> Uint32(16)) & Uint32(0xF)
            z3 = (zps >> Uint32(24)) & Uint32(0xF)
            fc0 = -(Float32(Int32(128) + Int32(z0)) * fs0)
            fc1 = -(Float32(Int32(128) + Int32(z1)) * fs1)
            fc8 = -(Float32(Int32(128) + Int32(z2)) * fs8)
            fc9 = -(Float32(Int32(128) + Int32(z3)) * fs9)
            ms0 = cvt_f16_bits_to_f32(ms01 & Uint32(0xFFFF))
            ms1 = cvt_f16_bits_to_f32((ms01 >> Uint32(16)) & Uint32(0xFFFF))
            ms8 = cvt_f16_bits_to_f32(ms89 & Uint32(0xFFFF))
            ms9 = cvt_f16_bits_to_f32((ms89 >> Uint32(16)) & Uint32(0xFFFF))
            for n in cutlass.range_constexpr(8):
                if cutlass.const_expr(n % 2 == 0):
                    b0, b1 = u4x4_cand_asym_f32_fma_mu(
                        codes[n // 2] & Uint32(0x0F0F0F0F), fs0, fs1, fs8, fs9, fc0, fc1, fc8, fc9,
                        mu_codes[n // 2] & Uint32(0x0F0F0F0F), ms0, ms1, ms8, ms9,
                    )
                else:
                    b0, b1 = u4x4_cand_asym_f32_fma_mu(
                        (codes[n // 2] >> Uint32(4)) & Uint32(0x0F0F0F0F), fs0, fs1, fs8, fs9, fc0, fc1, fc8, fc9,
                        (mu_codes[n // 2] >> Uint32(4)) & Uint32(0x0F0F0F0F), ms0, ms1, ms8, ms9,
                    )
                for hg in cutlass.range_constexpr(4):
                    p0, p1, p2, p3 = ld_shared_v4_u32(src_p + Int32(slab_idx * 2048 + hg * 512))
                    acc[hg][n * 4], acc[hg][n * 4 + 1], acc[hg][n * 4 + 2], acc[hg][n * 4 + 3] = mma_m16n8k16_f32_bf16(
                        acc[hg][n * 4], acc[hg][n * 4 + 1], acc[hg][n * 4 + 2], acc[hg][n * 4 + 3], p0, p1, p2, p3, b0, b1,
                    )
                cute.arch.sync_warp()
        else:
            sh01, sl01 = bf16x2_split_f16_scales(sc01)
            sh89, sl89 = bf16x2_split_f16_scales(sc89)
            zb01 = Uint32(0xC180C180) | ((zps & Uint32(0xF)) << Uint32(3)) | ((zps & Uint32(0xF00)) << Uint32(11))
            zb89 = Uint32(0xC180C180) | ((zps & Uint32(0xF0000)) >> Uint32(13)) | ((zps & Uint32(0xF000000)) >> Uint32(5))
            for n in cutlass.range_constexpr(8):
                if cutlass.const_expr(n % 2 == 0):
                    b0, b1 = u4x4_cand_lo_to_bf16x2x2(codes[n // 2], zb01, zb89, sh01, sh89, sl01, sl89)
                else:
                    b0, b1 = u4x4_cand_hi_to_bf16x2x2(codes[n // 2], zb01, zb89, sh01, sh89, sl01, sl89)
                for hg in cutlass.range_constexpr(4):
                    p0, p1, p2, p3 = ld_shared_v4_u32(src_p + Int32(slab_idx * 2048 + hg * 512))
                    acc[hg][n * 4], acc[hg][n * 4 + 1], acc[hg][n * 4 + 2], acc[hg][n * 4 + 3] = mma_m16n8k16_f32_bf16(
                        acc[hg][n * 4], acc[hg][n * 4 + 1], acc[hg][n * 4 + 2], acc[hg][n * 4 + 3], p0, p1, p2, p3, b0, b1,
                    )
                cute.arch.sync_warp()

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
        query_row = Int32(cute.arch.block_idx()[0])
        row64 = Int64(query_row)

        length = Int32(lengths[row64])
        if length <= Int32(0):
            write_empty_row_and_exit(
                latent, lse, sink, query_row, Int32(0), Int32(HEADS), tid,
                hpb=64, dim=512, num_threads=self.num_threads,
            )

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        q_addr = shared_ptr_to_u32(st.q.data_ptr())
        kv_base = shared_ptr_to_u32(st.kv.data_ptr())
        p_base = shared_ptr_to_u32(st.p.data_ptr())
        mbar_base = cute.recast_ptr(st.q.data_ptr() + Int32(_QUAD_MBAR_BASE), dtype=Uint64)
        mask0_addr = self._tok_mask_addr(q_addr, Int32(0))
        mask1_addr = self._tok_mask_addr(q_addr, Int32(1))

        if tid == Int32(0):
            cute.arch.mbarrier_init(mbar_base + Int32(0), Int32(33))
            cute.arch.mbarrier_init(mbar_base + Int32(1), Int32(33))
            fence_mbarrier_init_release_cluster()
        if tid < Int32(64):
            st_shared_f32(_quad_gmax_addr(q_addr, tid >> Int32(4), tid & Int32(15)), Float32(_QUAD_MASK))
            st_shared_f32(_quad_gsum_addr(q_addr, tid >> Int32(4), tid & Int32(15)), Float32(0.0))
        cute.arch.barrier()

        active_chunks = (length + Int32(31)) // Int32(32) if cutlass.const_expr(self.is_bms) else (length + Int32(63)) // Int32(64)
        cache_base = Int64(cache.toint())
        sel_base = row64 * Int64(UNION)

        if warp_id == Int32(0):
            slot0 = Int32(selected[sel_base + Int64(lane)]) if lane < length else Int32(-1)
            _io_gather_mla_chunk(
                cache_base, slot0, kv_base, mask0_addr, mbar_base + Int32(0), lane,
                record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride, bi=32,
                is_bms=self.is_bms, page_stride_bytes=self.page_stride_bytes,
            )

        q_gmem_base = Int64(query.toint()) + row64 * Int64(HEADS * 576 * 2)
        self._stage_query(q_gmem_base, q_addr, tid)
        cute.arch.barrier(barrier_id=1, number_of_threads=256)

        rec: cutlass.Constexpr = self.kv_smem_stride
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        sub = warp_id & Int32(1)
        q_pair = warp_id >> Int32(2)
        w_sub = warp_id & Int32(3)
        first_in_half_h0 = w_sub * Int32(8)
        first_in_half_h1 = (w_sub ^ Int32(1)) * Int32(8)
        s_my = w_sub >> Int32(1)
        scale_log2 = Float32(256.0 ** -0.5 * _LOG2E)

        acc_frag = cute.make_rmem_tensor((4 * 32,), Float32)
        for i in cutlass.range_constexpr(4 * 32):
            acc_frag[i] = Float32(0.0)

        slab1 = kv_base + Int32(16 * rec)
        red_slot = (q_pair * Int32(32) + gid) * Int32(16)
        phase = Int32(0)

        if cutlass.const_expr(self.is_bms):
            for local in cutlass.range(active_chunks, unroll=1):
                chunk_begin = Int32(local) * Int32(32)

                cute.arch.mbarrier_wait(mbar_base + Int32(0), phase=phase)
                phase = phase ^ Int32(1)
                vm0 = ld_shared_u32(mask0_addr)
                qk_h0_a, qk_h0_b = self._scores(q_addr, q_pair, kv_base, first_in_half_h0, lane)
                codes0, sc01_0, sc89_0, zps0, mu0, ms01_0, ms89_0 = self._snapshot_values(kv_base, warp_id, lane)
                codes1, sc01_1, sc89_1, zps1, mu1, ms01_1, ms89_1 = self._snapshot_values(slab1, warp_id, lane)

                c0_loc = first_in_half_h0 + ltid * Int32(2)
                v0 = ((vm0 >> Uint32(c0_loc)) & Uint32(1)) != Uint32(0)
                v1 = ((vm0 >> Uint32(c0_loc + Int32(1))) & Uint32(1)) != Uint32(0)
                qk_h0_a[0] = qk_h0_a[0] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h0_a[2] = qk_h0_a[2] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h0_a[1] = qk_h0_a[1] * scale_log2 if v1 else Float32(_QUAD_MASK)
                qk_h0_a[3] = qk_h0_a[3] * scale_log2 if v1 else Float32(_QUAD_MASK)
                qk_h0_b[0] = qk_h0_b[0] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h0_b[2] = qk_h0_b[2] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h0_b[1] = qk_h0_b[1] * scale_log2 if v1 else Float32(_QUAD_MASK)
                qk_h0_b[3] = qk_h0_b[3] * scale_log2 if v1 else Float32(_QUAD_MASK)

                mx0_a = fmax_f32(qk_h0_a[0], qk_h0_a[1])
                mx1_a = fmax_f32(qk_h0_a[2], qk_h0_a[3])
                mx0_b = fmax_f32(qk_h0_b[0], qk_h0_b[1])
                mx1_b = fmax_f32(qk_h0_b[2], qk_h0_b[3])
                for off in (1, 2):
                    mx0_a = fmax_f32(mx0_a, cute.arch.shuffle_sync_bfly(mx0_a, offset=off))
                    mx1_a = fmax_f32(mx1_a, cute.arch.shuffle_sync_bfly(mx1_a, offset=off))
                    mx0_b = fmax_f32(mx0_b, cute.arch.shuffle_sync_bfly(mx0_b, offset=off))
                    mx1_b = fmax_f32(mx1_b, cute.arch.shuffle_sync_bfly(mx1_b, offset=off))

                cute.arch.barrier(barrier_id=2, number_of_threads=256)
                if (Int32(local) + Int32(1)) < active_chunks and warp_id == Int32(0):
                    tok_n = chunk_begin + Int32(32) + lane
                    slot_n = Int32(selected[sel_base + Int64(tok_n)]) if tok_n < length else Int32(-1)
                    _io_gather_mla_chunk(
                        cache_base, slot_n, kv_base, mask0_addr, mbar_base + Int32(0), lane,
                        record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride, bi=32,
                        is_bms=self.is_bms, page_stride_bytes=self.page_stride_bytes,
                    )
                if ltid == Int32(0):
                    st_shared_v4_f32(p_base + red_slot + w_sub * Int32(128), mx0_a, mx1_a, mx0_b, mx1_b)
                cute.arch.barrier(barrier_id=2, number_of_threads=256)

                red_lane = p_base + gid * Int32(16)
                nm0_a = Float32(_QUAD_MASK)
                nm1_a = Float32(_QUAD_MASK)
                nm0_b = Float32(_QUAD_MASK)
                nm1_b = Float32(_QUAD_MASK)
                for pair_i in cutlass.range_constexpr(2):
                    hg0: cutlass.Constexpr = pair_i * 2
                    hg1: cutlass.Constexpr = pair_i * 2 + 1
                    gm0a = ld_shared_f32(_quad_gmax_addr(q_addr, Int32(hg0), gid))
                    gm1a = ld_shared_f32(_quad_gmax_addr(q_addr, Int32(hg0), gid + Int32(8)))
                    gm0b = ld_shared_f32(_quad_gmax_addr(q_addr, Int32(hg1), gid))
                    gm1b = ld_shared_f32(_quad_gmax_addr(q_addr, Int32(hg1), gid + Int32(8)))
                    m0a, m1a, m0b, m1b = gm0a, gm1a, gm0b, gm1b
                    for w in cutlass.range_constexpr(4):
                        r0, r1, r2, r3 = ld_shared_v4_f32(red_lane + Int32(pair_i * 512 + w * 128))
                        m0a, m1a, m0b, m1b = fmax_f32(m0a, r0), fmax_f32(m1a, r1), fmax_f32(m0b, r2), fmax_f32(m1b, r3)
                    e0a = m0a if m0a > Float32(-1.0e25) else Float32(0.0)
                    e1a = m1a if m1a > Float32(-1.0e25) else Float32(0.0)
                    e0b = m0b if m0b > Float32(-1.0e25) else Float32(0.0)
                    e1b = m1b if m1b > Float32(-1.0e25) else Float32(0.0)
                    a0a = exp2_approx(gm0a - e0a) if gm0a > Float32(-1.0e25) else Float32(0.0)
                    a1a = exp2_approx(gm1a - e1a) if gm1a > Float32(-1.0e25) else Float32(0.0)
                    a0b = exp2_approx(gm0b - e0b) if gm0b > Float32(-1.0e25) else Float32(0.0)
                    a1b = exp2_approx(gm1b - e1b) if gm1b > Float32(-1.0e25) else Float32(0.0)
                    for j in cutlass.range_constexpr(8):
                        acc_frag[hg0 * 32 + j * 4 + 0] = acc_frag[hg0 * 32 + j * 4 + 0] * a0a
                        acc_frag[hg0 * 32 + j * 4 + 1] = acc_frag[hg0 * 32 + j * 4 + 1] * a0a
                        acc_frag[hg0 * 32 + j * 4 + 2] = acc_frag[hg0 * 32 + j * 4 + 2] * a1a
                        acc_frag[hg0 * 32 + j * 4 + 3] = acc_frag[hg0 * 32 + j * 4 + 3] * a1a
                        acc_frag[hg1 * 32 + j * 4 + 0] = acc_frag[hg1 * 32 + j * 4 + 0] * a0b
                        acc_frag[hg1 * 32 + j * 4 + 1] = acc_frag[hg1 * 32 + j * 4 + 1] * a0b
                        acc_frag[hg1 * 32 + j * 4 + 2] = acc_frag[hg1 * 32 + j * 4 + 2] * a1b
                        acc_frag[hg1 * 32 + j * 4 + 3] = acc_frag[hg1 * 32 + j * 4 + 3] * a1b
                    if q_pair == Int32(pair_i):
                        nm0_a, nm1_a, nm0_b, nm1_b = m0a, m1a, m0b, m1b

                bm0_a = nm0_a if nm0_a > Float32(-1.0e25) else Float32(0.0)
                bm1_a = nm1_a if nm1_a > Float32(-1.0e25) else Float32(0.0)
                bm0_b = nm0_b if nm0_b > Float32(-1.0e25) else Float32(0.0)
                bm1_b = nm1_b if nm1_b > Float32(-1.0e25) else Float32(0.0)

                p00, p01 = exp2_approx(qk_h0_a[0] - bm0_a), exp2_approx(qk_h0_a[1] - bm0_a)
                p02, p03 = exp2_approx(qk_h0_a[2] - bm1_a), exp2_approx(qk_h0_a[3] - bm1_a)
                q00, q01 = exp2_approx(qk_h0_b[0] - bm0_b), exp2_approx(qk_h0_b[1] - bm0_b)
                q02, q03 = exp2_approx(qk_h0_b[2] - bm1_b), exp2_approx(qk_h0_b[3] - bm1_b)
                cs_a0, cs_a1 = p00 + p01, p02 + p03
                cs_b0, cs_b1 = q00 + q01, q02 + q03
                for off in (1, 2):
                    cs_a0 = cs_a0 + cute.arch.shuffle_sync_bfly(cs_a0, offset=off)
                    cs_a1 = cs_a1 + cute.arch.shuffle_sync_bfly(cs_a1, offset=off)
                    cs_b0 = cs_b0 + cute.arch.shuffle_sync_bfly(cs_b0, offset=off)
                    cs_b1 = cs_b1 + cute.arch.shuffle_sync_bfly(cs_b1, offset=off)
                if ltid == Int32(0):
                    st_shared_v4_f32(p_base + Int32(1024) + red_slot + w_sub * Int32(128), cs_a0, cs_a1, cs_b0, cs_b1)
                cute.arch.barrier(barrier_id=2, number_of_threads=256)

                if w_sub == Int32(0) and ltid == Int32(0):
                    tot_a0, tot_a1, tot_b0, tot_b1 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    for w in cutlass.range_constexpr(4):
                        s0_a, s1_a, s0_b, s1_b = ld_shared_v4_f32(p_base + Int32(1024) + red_slot + Int32(w * 128))
                        tot_a0, tot_a1 = tot_a0 + s0_a, tot_a1 + s1_a
                        tot_b0, tot_b1 = tot_b0 + s0_b, tot_b1 + s1_b
                    hg_a = q_pair * Int32(2)
                    hg_b = hg_a + Int32(1)
                    ogm0a = ld_shared_f32(_quad_gmax_addr(q_addr, hg_a, gid))
                    ogm1a = ld_shared_f32(_quad_gmax_addr(q_addr, hg_a, gid + Int32(8)))
                    ogm0b = ld_shared_f32(_quad_gmax_addr(q_addr, hg_b, gid))
                    ogm1b = ld_shared_f32(_quad_gmax_addr(q_addr, hg_b, gid + Int32(8)))
                    oa0a = exp2_approx(ogm0a - bm0_a) if ogm0a > Float32(-1.0e25) else Float32(0.0)
                    oa1a = exp2_approx(ogm1a - bm1_a) if ogm1a > Float32(-1.0e25) else Float32(0.0)
                    oa0b = exp2_approx(ogm0b - bm0_b) if ogm0b > Float32(-1.0e25) else Float32(0.0)
                    oa1b = exp2_approx(ogm1b - bm1_b) if ogm1b > Float32(-1.0e25) else Float32(0.0)
                    st_shared_f32(_quad_gmax_addr(q_addr, hg_a, gid), nm0_a)
                    st_shared_f32(_quad_gmax_addr(q_addr, hg_a, gid + Int32(8)), nm1_a)
                    st_shared_f32(_quad_gmax_addr(q_addr, hg_b, gid), nm0_b)
                    st_shared_f32(_quad_gmax_addr(q_addr, hg_b, gid + Int32(8)), nm1_b)
                    st_shared_f32(_quad_gsum_addr(q_addr, hg_a, gid), ld_shared_f32(_quad_gsum_addr(q_addr, hg_a, gid)) * oa0a + tot_a0)
                    st_shared_f32(_quad_gsum_addr(q_addr, hg_a, gid + Int32(8)), ld_shared_f32(_quad_gsum_addr(q_addr, hg_a, gid + Int32(8))) * oa1a + tot_a1)
                    st_shared_f32(_quad_gsum_addr(q_addr, hg_b, gid), ld_shared_f32(_quad_gsum_addr(q_addr, hg_b, gid)) * oa0b + tot_b0)
                    st_shared_f32(_quad_gsum_addr(q_addr, hg_b, gid + Int32(8)), ld_shared_f32(_quad_gsum_addr(q_addr, hg_b, gid + Int32(8))) * oa1b + tot_b1)
                cute.arch.barrier(barrier_id=2, number_of_threads=256)

                p_lane = q_pair * Int32(1024) + lane * Int32(16) + s_my * Int32(self.p_slab_bytes)
                dst_p = p_base + p_lane + sub * Int32(8)
                st_shared_v2_u32(dst_p, pack_f32x2_to_bfloat2(p00, p01), pack_f32x2_to_bfloat2(p02, p03))
                st_shared_v2_u32(dst_p + Int32(512), pack_f32x2_to_bfloat2(q00, q01), pack_f32x2_to_bfloat2(q02, q03))
                cute.arch.barrier(barrier_id=2, number_of_threads=256)

                acc = [[acc_frag[hg * 32 + i] for i in range(32)] for hg in range(4)]
                src_p = p_base + lane * Int32(16)
                self._pv_slab(acc, src_p, 0, codes0, sc01_0, sc89_0, zps0, mu0, ms01_0, ms89_0)
                self._pv_slab(acc, src_p, 1, codes1, sc01_1, sc89_1, zps1, mu1, ms01_1, ms89_1)
                for hg in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(32):
                        acc_frag[hg * 32 + i] = acc[hg][i]
        else:
            for local in cutlass.range(active_chunks, unroll=1):
                chunk_begin = Int32(local) * Int32(64)

                cute.arch.mbarrier_wait(mbar_base + Int32(0), phase=phase)
                vm0 = ld_shared_u32(mask0_addr)
                qk_h0_a, qk_h0_b = self._scores(q_addr, q_pair, kv_base, first_in_half_h0, lane)
                codes0, sc01_0, sc89_0, zps0, mu0, ms01_0, ms89_0 = self._snapshot_values(kv_base, warp_id, lane)
                codes1, sc01_1, sc89_1, zps1, mu1, ms01_1, ms89_1 = self._snapshot_values(slab1, warp_id, lane)

                cute.arch.barrier(barrier_id=2, number_of_threads=256)
                if warp_id == Int32(0):
                    tok1 = chunk_begin + Int32(32) + lane
                    slot1 = Int32(selected[sel_base + Int64(tok1)]) if tok1 < length else Int32(-1)
                    _io_gather_mla_chunk(
                        cache_base, slot1, kv_base, mask1_addr, mbar_base + Int32(1), lane,
                        record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride, bi=32,
                        is_bms=self.is_bms, page_stride_bytes=self.page_stride_bytes,
                    )

                c0_loc = first_in_half_h0 + ltid * Int32(2)
                v0 = ((vm0 >> Uint32(c0_loc)) & Uint32(1)) != Uint32(0)
                v1 = ((vm0 >> Uint32(c0_loc + Int32(1))) & Uint32(1)) != Uint32(0)
                qk_h0_a[0] = qk_h0_a[0] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h0_a[2] = qk_h0_a[2] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h0_a[1] = qk_h0_a[1] * scale_log2 if v1 else Float32(_QUAD_MASK)
                qk_h0_a[3] = qk_h0_a[3] * scale_log2 if v1 else Float32(_QUAD_MASK)
                qk_h0_b[0] = qk_h0_b[0] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h0_b[2] = qk_h0_b[2] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h0_b[1] = qk_h0_b[1] * scale_log2 if v1 else Float32(_QUAD_MASK)
                qk_h0_b[3] = qk_h0_b[3] * scale_log2 if v1 else Float32(_QUAD_MASK)

                cute.arch.mbarrier_wait(mbar_base + Int32(1), phase=phase)
                phase = phase ^ Int32(1)
                vm1 = ld_shared_u32(mask1_addr)
                qk_h1_a, qk_h1_b = self._scores(q_addr, q_pair, kv_base, first_in_half_h1, lane)
                codes2, sc01_2, sc89_2, zps2, mu2, ms01_2, ms89_2 = self._snapshot_values(kv_base, warp_id, lane)
                codes3, sc01_3, sc89_3, zps3, mu3, ms01_3, ms89_3 = self._snapshot_values(slab1, warp_id, lane)

                c1_loc = first_in_half_h1 + ltid * Int32(2)
                v0 = ((vm1 >> Uint32(c1_loc)) & Uint32(1)) != Uint32(0)
                v1 = ((vm1 >> Uint32(c1_loc + Int32(1))) & Uint32(1)) != Uint32(0)
                qk_h1_a[0] = qk_h1_a[0] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h1_a[2] = qk_h1_a[2] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h1_a[1] = qk_h1_a[1] * scale_log2 if v1 else Float32(_QUAD_MASK)
                qk_h1_a[3] = qk_h1_a[3] * scale_log2 if v1 else Float32(_QUAD_MASK)
                qk_h1_b[0] = qk_h1_b[0] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h1_b[2] = qk_h1_b[2] * scale_log2 if v0 else Float32(_QUAD_MASK)
                qk_h1_b[1] = qk_h1_b[1] * scale_log2 if v1 else Float32(_QUAD_MASK)
                qk_h1_b[3] = qk_h1_b[3] * scale_log2 if v1 else Float32(_QUAD_MASK)

                mx0_a = fmax_f32(fmax_f32(qk_h0_a[0], qk_h0_a[1]), fmax_f32(qk_h1_a[0], qk_h1_a[1]))
                mx1_a = fmax_f32(fmax_f32(qk_h0_a[2], qk_h0_a[3]), fmax_f32(qk_h1_a[2], qk_h1_a[3]))
                mx0_b = fmax_f32(fmax_f32(qk_h0_b[0], qk_h0_b[1]), fmax_f32(qk_h1_b[0], qk_h1_b[1]))
                mx1_b = fmax_f32(fmax_f32(qk_h0_b[2], qk_h0_b[3]), fmax_f32(qk_h1_b[2], qk_h1_b[3]))
                for off in (1, 2):
                    mx0_a = fmax_f32(mx0_a, cute.arch.shuffle_sync_bfly(mx0_a, offset=off))
                    mx1_a = fmax_f32(mx1_a, cute.arch.shuffle_sync_bfly(mx1_a, offset=off))
                    mx0_b = fmax_f32(mx0_b, cute.arch.shuffle_sync_bfly(mx0_b, offset=off))
                    mx1_b = fmax_f32(mx1_b, cute.arch.shuffle_sync_bfly(mx1_b, offset=off))
                if ltid == Int32(0):
                    st_shared_v4_f32(p_base + red_slot + w_sub * Int32(128), mx0_a, mx1_a, mx0_b, mx1_b)
                cute.arch.barrier(barrier_id=2, number_of_threads=256)

                red_lane = p_base + gid * Int32(16)
                nm0_a = Float32(_QUAD_MASK)
                nm1_a = Float32(_QUAD_MASK)
                nm0_b = Float32(_QUAD_MASK)
                nm1_b = Float32(_QUAD_MASK)
                for pair_i in cutlass.range_constexpr(2):
                    hg0: cutlass.Constexpr = pair_i * 2
                    hg1: cutlass.Constexpr = pair_i * 2 + 1
                    gm0a = ld_shared_f32(_quad_gmax_addr(q_addr, Int32(hg0), gid))
                    gm1a = ld_shared_f32(_quad_gmax_addr(q_addr, Int32(hg0), gid + Int32(8)))
                    gm0b = ld_shared_f32(_quad_gmax_addr(q_addr, Int32(hg1), gid))
                    gm1b = ld_shared_f32(_quad_gmax_addr(q_addr, Int32(hg1), gid + Int32(8)))
                    m0a, m1a, m0b, m1b = gm0a, gm1a, gm0b, gm1b
                    for w in cutlass.range_constexpr(4):
                        r0, r1, r2, r3 = ld_shared_v4_f32(red_lane + Int32(pair_i * 512 + w * 128))
                        m0a, m1a, m0b, m1b = fmax_f32(m0a, r0), fmax_f32(m1a, r1), fmax_f32(m0b, r2), fmax_f32(m1b, r3)
                    e0a = m0a if m0a > Float32(-1.0e25) else Float32(0.0)
                    e1a = m1a if m1a > Float32(-1.0e25) else Float32(0.0)
                    e0b = m0b if m0b > Float32(-1.0e25) else Float32(0.0)
                    e1b = m1b if m1b > Float32(-1.0e25) else Float32(0.0)
                    a0a = exp2_approx(gm0a - e0a) if gm0a > Float32(-1.0e25) else Float32(0.0)
                    a1a = exp2_approx(gm1a - e1a) if gm1a > Float32(-1.0e25) else Float32(0.0)
                    a0b = exp2_approx(gm0b - e0b) if gm0b > Float32(-1.0e25) else Float32(0.0)
                    a1b = exp2_approx(gm1b - e1b) if gm1b > Float32(-1.0e25) else Float32(0.0)
                    for j in cutlass.range_constexpr(8):
                        acc_frag[hg0 * 32 + j * 4 + 0] = acc_frag[hg0 * 32 + j * 4 + 0] * a0a
                        acc_frag[hg0 * 32 + j * 4 + 1] = acc_frag[hg0 * 32 + j * 4 + 1] * a0a
                        acc_frag[hg0 * 32 + j * 4 + 2] = acc_frag[hg0 * 32 + j * 4 + 2] * a1a
                        acc_frag[hg0 * 32 + j * 4 + 3] = acc_frag[hg0 * 32 + j * 4 + 3] * a1a
                        acc_frag[hg1 * 32 + j * 4 + 0] = acc_frag[hg1 * 32 + j * 4 + 0] * a0b
                        acc_frag[hg1 * 32 + j * 4 + 1] = acc_frag[hg1 * 32 + j * 4 + 1] * a0b
                        acc_frag[hg1 * 32 + j * 4 + 2] = acc_frag[hg1 * 32 + j * 4 + 2] * a1b
                        acc_frag[hg1 * 32 + j * 4 + 3] = acc_frag[hg1 * 32 + j * 4 + 3] * a1b
                    if q_pair == Int32(pair_i):
                        nm0_a, nm1_a, nm0_b, nm1_b = m0a, m1a, m0b, m1b

                bm0_a = nm0_a if nm0_a > Float32(-1.0e25) else Float32(0.0)
                bm1_a = nm1_a if nm1_a > Float32(-1.0e25) else Float32(0.0)
                bm0_b = nm0_b if nm0_b > Float32(-1.0e25) else Float32(0.0)
                bm1_b = nm1_b if nm1_b > Float32(-1.0e25) else Float32(0.0)

                p_lane = q_pair * Int32(1024) + lane * Int32(16) + s_my * Int32(self.p_slab_bytes)
                dst_p_h0 = kv_base + p_lane + sub * Int32(8)
                dst_p_h1 = p_base + p_lane + (sub ^ Int32(1)) * Int32(8)
                p00, p01 = exp2_approx(qk_h0_a[0] - bm0_a), exp2_approx(qk_h0_a[1] - bm0_a)
                p02, p03 = exp2_approx(qk_h0_a[2] - bm1_a), exp2_approx(qk_h0_a[3] - bm1_a)
                q00, q01 = exp2_approx(qk_h0_b[0] - bm0_b), exp2_approx(qk_h0_b[1] - bm0_b)
                q02, q03 = exp2_approx(qk_h0_b[2] - bm1_b), exp2_approx(qk_h0_b[3] - bm1_b)
                if cutlass.const_expr(self.is_i8):
                    st_shared_v2_u32(dst_p_h0, pack_f32x2_to_half2(p00, p01), pack_f32x2_to_half2(p02, p03))
                    st_shared_v2_u32(dst_p_h0 + Int32(512), pack_f32x2_to_half2(q00, q01), pack_f32x2_to_half2(q02, q03))
                else:
                    st_shared_v2_u32(dst_p_h0, pack_f32x2_to_bfloat2(p00, p01), pack_f32x2_to_bfloat2(p02, p03))
                    st_shared_v2_u32(dst_p_h0 + Int32(512), pack_f32x2_to_bfloat2(q00, q01), pack_f32x2_to_bfloat2(q02, q03))
                sh0_a0, sh0_a1, sh0_b0, sh0_b1 = p00 + p01, p02 + p03, q00 + q01, q02 + q03

                p10, p11 = exp2_approx(qk_h1_a[0] - bm0_a), exp2_approx(qk_h1_a[1] - bm0_a)
                p12, p13 = exp2_approx(qk_h1_a[2] - bm1_a), exp2_approx(qk_h1_a[3] - bm1_a)
                q10, q11 = exp2_approx(qk_h1_b[0] - bm0_b), exp2_approx(qk_h1_b[1] - bm0_b)
                q12, q13 = exp2_approx(qk_h1_b[2] - bm1_b), exp2_approx(qk_h1_b[3] - bm1_b)
                if cutlass.const_expr(self.is_i8):
                    pk0, pk1 = pack_f32x2_to_half2(p10, p11), pack_f32x2_to_half2(p12, p13)
                    pk2, pk3 = pack_f32x2_to_half2(q10, q11), pack_f32x2_to_half2(q12, q13)
                else:
                    pk0, pk1 = pack_f32x2_to_bfloat2(p10, p11), pack_f32x2_to_bfloat2(p12, p13)
                    pk2, pk3 = pack_f32x2_to_bfloat2(q10, q11), pack_f32x2_to_bfloat2(q12, q13)
                cs_a0, cs_a1 = sh0_a0 + (p10 + p11), sh0_a1 + (p12 + p13)
                cs_b0, cs_b1 = sh0_b0 + (q10 + q11), sh0_b1 + (q12 + q13)
                for off in (1, 2):
                    cs_a0 = cs_a0 + cute.arch.shuffle_sync_bfly(cs_a0, offset=off)
                    cs_a1 = cs_a1 + cute.arch.shuffle_sync_bfly(cs_a1, offset=off)
                    cs_b0 = cs_b0 + cute.arch.shuffle_sync_bfly(cs_b0, offset=off)
                    cs_b1 = cs_b1 + cute.arch.shuffle_sync_bfly(cs_b1, offset=off)
                if ltid == Int32(0):
                    st_shared_v4_f32(kv_base + Int32(self.sum_offset) + red_slot + w_sub * Int32(128), cs_a0, cs_a1, cs_b0, cs_b1)

                cute.arch.barrier(barrier_id=2, number_of_threads=256)

                if w_sub == Int32(0) and ltid == Int32(0):
                    tot_a0, tot_a1, tot_b0, tot_b1 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    for w in cutlass.range_constexpr(4):
                        s0_a, s1_a, s0_b, s1_b = ld_shared_v4_f32(kv_base + Int32(self.sum_offset) + red_slot + Int32(w * 128))
                        tot_a0, tot_a1 = tot_a0 + s0_a, tot_a1 + s1_a
                        tot_b0, tot_b1 = tot_b0 + s0_b, tot_b1 + s1_b
                    hg_a = q_pair * Int32(2)
                    hg_b = hg_a + Int32(1)
                    ogm0a = ld_shared_f32(_quad_gmax_addr(q_addr, hg_a, gid))
                    ogm1a = ld_shared_f32(_quad_gmax_addr(q_addr, hg_a, gid + Int32(8)))
                    ogm0b = ld_shared_f32(_quad_gmax_addr(q_addr, hg_b, gid))
                    ogm1b = ld_shared_f32(_quad_gmax_addr(q_addr, hg_b, gid + Int32(8)))
                    oa0a = exp2_approx(ogm0a - bm0_a) if ogm0a > Float32(-1.0e25) else Float32(0.0)
                    oa1a = exp2_approx(ogm1a - bm1_a) if ogm1a > Float32(-1.0e25) else Float32(0.0)
                    oa0b = exp2_approx(ogm0b - bm0_b) if ogm0b > Float32(-1.0e25) else Float32(0.0)
                    oa1b = exp2_approx(ogm1b - bm1_b) if ogm1b > Float32(-1.0e25) else Float32(0.0)
                    st_shared_f32(_quad_gmax_addr(q_addr, hg_a, gid), nm0_a)
                    st_shared_f32(_quad_gmax_addr(q_addr, hg_a, gid + Int32(8)), nm1_a)
                    st_shared_f32(_quad_gmax_addr(q_addr, hg_b, gid), nm0_b)
                    st_shared_f32(_quad_gmax_addr(q_addr, hg_b, gid + Int32(8)), nm1_b)
                    st_shared_f32(_quad_gsum_addr(q_addr, hg_a, gid), ld_shared_f32(_quad_gsum_addr(q_addr, hg_a, gid)) * oa0a + tot_a0)
                    st_shared_f32(_quad_gsum_addr(q_addr, hg_a, gid + Int32(8)), ld_shared_f32(_quad_gsum_addr(q_addr, hg_a, gid + Int32(8))) * oa1a + tot_a1)
                    st_shared_f32(_quad_gsum_addr(q_addr, hg_b, gid), ld_shared_f32(_quad_gsum_addr(q_addr, hg_b, gid)) * oa0b + tot_b0)
                    st_shared_f32(_quad_gsum_addr(q_addr, hg_b, gid + Int32(8)), ld_shared_f32(_quad_gsum_addr(q_addr, hg_b, gid + Int32(8))) * oa1b + tot_b1)

                st_shared_v2_u32(dst_p_h1, pk0, pk1)
                st_shared_v2_u32(dst_p_h1 + Int32(512), pk2, pk3)

                acc = [[acc_frag[hg * 32 + i] for i in range(32)] for hg in range(4)]
                src_p0 = kv_base + lane * Int32(16)
                self._pv_slab(acc, src_p0, 0, codes0, sc01_0, sc89_0, zps0, mu0, ms01_0, ms89_0)
                self._pv_slab(acc, src_p0, 1, codes1, sc01_1, sc89_1, zps1, mu1, ms01_1, ms89_1)

                cute.arch.barrier(barrier_id=2, number_of_threads=256)
                if (Int32(local) + Int32(1)) < active_chunks and warp_id == Int32(0):
                    tok_n = chunk_begin + Int32(64) + lane
                    slot_n = Int32(selected[sel_base + Int64(tok_n)]) if tok_n < length else Int32(-1)
                    _io_gather_mla_chunk(
                        cache_base, slot_n, kv_base, mask0_addr, mbar_base + Int32(0), lane,
                        record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride, bi=32,
                        is_bms=self.is_bms, page_stride_bytes=self.page_stride_bytes,
                    )

                src_p1 = p_base + lane * Int32(16)
                self._pv_slab(acc, src_p1, 0, codes2, sc01_2, sc89_2, zps2, mu2, ms01_2, ms89_2)
                self._pv_slab(acc, src_p1, 1, codes3, sc01_3, sc89_3, zps3, mu3, ms01_3, ms89_3)

                for hg in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(32):
                        acc_frag[hg * 32 + i] = acc[hg][i]

        totals = [Float32(0.0) for _ in range(8)]
        gm = [Float32(0.0) for _ in range(8)]
        for hg in cutlass.range_constexpr(4):
            gm[2 * hg] = ld_shared_f32(_quad_gmax_addr(q_addr, Int32(hg), gid))
            gm[2 * hg + 1] = ld_shared_f32(_quad_gmax_addr(q_addr, Int32(hg), gid + Int32(8)))
            totals[2 * hg] = ld_shared_f32(_quad_gsum_addr(q_addr, Int32(hg), gid))
            totals[2 * hg + 1] = ld_shared_f32(_quad_gsum_addr(q_addr, Int32(hg), gid + Int32(8)))
        cute.arch.barrier(barrier_id=2, number_of_threads=256)

        h_xor0 = gid & Int32(7)
        sm_h0 = q_addr + gid * Int32(1024)
        sm_h1 = q_addr + (gid + Int32(8)) * Int32(1024)
        for hg in cutlass.range_constexpr(4):
            h_base: cutlass.Constexpr = hg * 16
            a0, i0, lse0 = finalize_with_sink_log2(gm[2 * hg], totals[2 * hg], Float32(sink[Int32(h_base) + gid]))
            a1, i1, lse1 = finalize_with_sink_log2(gm[2 * hg + 1], totals[2 * hg + 1], Float32(sink[Int32(h_base + 8) + gid]))
            sc0, sc1 = a0 * i0, a1 * i1
            if cutlass.const_expr(self.is_i4):
                for p_idx in cutlass.range_constexpr(4):
                    ev: cutlass.Constexpr = hg * 32 + (p_idx * 2) * 4
                    od: cutlass.Constexpr = hg * 32 + (p_idx * 2 + 1) * 4
                    swiz_c = (warp_id * Int32(8) + Int32(p_idx * 2) + (ltid >> Int32(1))) ^ h_xor0
                    off_a = swiz_c * Int32(16) + (ltid & Int32(1)) * Int32(8)
                    st_shared_u32(sm_h0 + off_a, pack_f32x2_to_bfloat2(acc_frag[ev + 0] * sc0, acc_frag[od + 0] * sc0))
                    st_shared_u32(sm_h0 + off_a + Int32(4), pack_f32x2_to_bfloat2(acc_frag[ev + 1] * sc0, acc_frag[od + 1] * sc0))
                    st_shared_u32(sm_h1 + off_a, pack_f32x2_to_bfloat2(acc_frag[ev + 2] * sc1, acc_frag[od + 2] * sc1))
                    st_shared_u32(sm_h1 + off_a + Int32(4), pack_f32x2_to_bfloat2(acc_frag[ev + 3] * sc1, acc_frag[od + 3] * sc1))
            else:
                for j in cutlass.range_constexpr(8):
                    swiz_c = (warp_id * Int32(8) + Int32(j)) ^ h_xor0
                    c_off = swiz_c * Int32(16) + ltid * Int32(4)
                    st_shared_u32(sm_h0 + c_off, pack_f32x2_to_bfloat2(acc_frag[hg * 32 + j * 4 + 0] * sc0, acc_frag[hg * 32 + j * 4 + 1] * sc0))
                    st_shared_u32(sm_h1 + c_off, pack_f32x2_to_bfloat2(acc_frag[hg * 32 + j * 4 + 2] * sc1, acc_frag[hg * 32 + j * 4 + 3] * sc1))
            if warp_id == Int32(0) and ltid == Int32(0):
                lse[row64 * Int64(HEADS) + Int64(h_base) + Int64(gid)] = lse0
                lse[row64 * Int64(HEADS) + Int64(h_base + 8) + Int64(gid)] = lse1
            out_row_base = Int64(latent.toint()) + (row64 * Int64(HEADS) + Int64(h_base)) * Int64(512 * 2)
            coalesced_emit_16x512_u16_from_smem(q_addr, out_row_base, Int64(512 * 2), warp_id, lane)
            if cutlass.const_expr(hg < 3):
                cute.arch.barrier(barrier_id=2, number_of_threads=256)


class _PrefillQuadHGBf16:
    """8-warp (256-thread, hpb=64, HALF_CHUNK=16, CHUNK=32) BF16 MLA prefill kernel."""

    def __init__(self, layout):
        self.record_bytes = int(layout.record_bytes)
        self.kv_smem_stride = 1168
        self.num_threads = 256

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "q": cute.struct.Align[cute.struct.MemRange[Uint8, _QUAD_Q_BYTES], 16],
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, 16 * self.kv_smem_stride], 16],
            "p": cute.struct.Align[cute.struct.MemRange[Uint8, 2048], 16],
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
            grid=(rows, 1, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _scores_bf16(self, q_addr: Int32, hg: Int32, s_kv: Int32, first_in_half: Int32, lane: Int32):
        st_b: cutlass.Constexpr = self.kv_smem_stride
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_col_bytes = (lane >> Int32(4)) * Int32(16)
        q_lane = q_addr + (hg * Int32(16) + a_row) * Int32(_QUAD_Q_ROW_BYTES) + a_col_bytes
        b_row = lane & Int32(7)
        b_col = (lane >> Int32(3)) * Int32(16)
        k_lane = s_kv + (first_in_half + b_row) * Int32(st_b) + b_col
        d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        for slab in cutlass.range_constexpr(18):
            k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + Int32(slab * 64))
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_lane + Int32(slab * 64))
            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, a0, a1, a2, a3, k0, k1)
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_lane + Int32(slab * 64 + 32))
            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(d0, d1, d2, d3, a0, a1, a2, a3, k2, k3)
        return [d0, d1, d2, d3]

    @cute.jit
    def _snapshot_bf16(self, kv_base: Int32, warp_id: Int32, lane: Int32):
        st_b: cutlass.Constexpr = self.kv_smem_stride
        matrix = lane >> Int32(3)
        matrix_row = lane & Int32(7)
        krow = (matrix & Int32(1)) * Int32(8) + matrix_row
        row_base = kv_base + krow * Int32(st_b) + warp_id * Int32(128) + (matrix >> Int32(1)) * Int32(16)
        regs = []
        for pair in cutlass.range_constexpr(4):
            b0, b1, b2, b3 = ldmatrix_m8n8x4_trans_b16(row_base + Int32(pair * 32))
            regs.append((b0, b1))
            regs.append((b2, b3))
        return regs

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
        query_row = Int32(cute.arch.block_idx()[0])
        row64 = Int64(query_row)

        length = Int32(lengths[row64])
        if length <= Int32(0):
            write_empty_row_and_exit(
                latent, lse, sink, query_row, Int32(0), Int32(HEADS), tid,
                hpb=64, dim=512, num_threads=self.num_threads,
            )

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        q_addr = shared_ptr_to_u32(st.q.data_ptr())
        kv_base = shared_ptr_to_u32(st.kv.data_ptr())
        p_base = shared_ptr_to_u32(st.p.data_ptr())
        mbar_base = cute.recast_ptr(st.q.data_ptr() + Int32(_QUAD_MBAR_BASE), dtype=Uint64)
        mask0_addr = q_addr + Int32(_QUAD_MASK_ROW * _QUAD_Q_ROW_BYTES + _QUAD_MBAR_OFF)
        mask1_addr = mask0_addr + Int32(4)

        if tid == Int32(0):
            cute.arch.mbarrier_init(mbar_base + Int32(0), Int32(33))
            cute.arch.mbarrier_init(mbar_base + Int32(1), Int32(33))
            fence_mbarrier_init_release_cluster()
        cute.arch.barrier()

        active_chunks = (length + Int32(31)) // Int32(32)
        cache_base = Int64(cache.toint())
        sel_base = row64 * Int64(UNION)

        if warp_id == Int32(0):
            slot0 = Int32(selected[sel_base + Int64(lane)]) if (lane < Int32(16) and lane < length) else Int32(-1)
            _io_gather_mla_chunk(
                cache_base, slot0, kv_base, mask0_addr, mbar_base + Int32(0), lane,
                record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride, bi=16,
            )

        q_gmem_base = Int64(query.toint()) + row64 * Int64(HEADS * 576 * 2)
        idx_q = tid
        while idx_q < Int32(64 * 72):
            qh = idx_q // Int32(72)
            v = idx_q - qh * Int32(72)
            u0, u1, u2, u3 = ld_global_nc_v4_u32(q_gmem_base + qh.to(Int64) * Int64(1152) + Int64(v * 16))
            st_shared_v4_u32(q_addr + qh * Int32(_QUAD_Q_ROW_BYTES) + v * Int32(16), u0, u1, u2, u3)
            idx_q = idx_q + Int32(256)
        cute.arch.barrier(barrier_id=1, number_of_threads=256)

        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        my_hg = warp_id & Int32(3)
        sub = warp_id >> Int32(2)
        first_h0 = sub * Int32(8)
        first_h1 = (sub ^ Int32(1)) * Int32(8)
        scale_log2 = Float32(256.0 ** -0.5 * _LOG2E)

        acc_frag = cute.make_rmem_tensor((4 * 32,), Float32)
        for i in cutlass.range_constexpr(4 * 32):
            acc_frag[i] = Float32(0.0)
        stat = cute.make_rmem_tensor((10,), Float32)
        for i in cutlass.range_constexpr(8):
            stat[i] = Float32(_QUAD_MASK)
        stat[8], stat[9] = Float32(0.0), Float32(0.0)

        phase = Int32(0)
        for local in cutlass.range(active_chunks, unroll=1):
            chunk_begin = Int32(local) * Int32(32)
            cute.arch.mbarrier_wait(mbar_base + Int32(0), phase=phase)
            vm0 = ld_shared_u32(mask0_addr)
            qk0 = self._scores_bf16(q_addr, my_hg, kv_base, first_h0, lane)
            v_h0 = self._snapshot_bf16(kv_base, warp_id, lane)

            cute.arch.barrier(barrier_id=2, number_of_threads=256)
            if warp_id == Int32(0):
                tok1 = chunk_begin + Int32(16) + lane
                slot1 = Int32(selected[sel_base + Int64(tok1)]) if (lane < Int32(16) and tok1 < length) else Int32(-1)
                _io_gather_mla_chunk(
                    cache_base, slot1, kv_base, mask1_addr, mbar_base + Int32(1), lane,
                    record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride, bi=16,
                )

            c0_loc = first_h0 + ltid * Int32(2)
            v0 = ((vm0 >> Uint32(c0_loc)) & Uint32(1)) != Uint32(0)
            v1 = ((vm0 >> Uint32(c0_loc + Int32(1))) & Uint32(1)) != Uint32(0)
            qk0[0] = qk0[0] * scale_log2 if v0 else Float32(_QUAD_MASK)
            qk0[2] = qk0[2] * scale_log2 if v0 else Float32(_QUAD_MASK)
            qk0[1] = qk0[1] * scale_log2 if v1 else Float32(_QUAD_MASK)
            qk0[3] = qk0[3] * scale_log2 if v1 else Float32(_QUAD_MASK)

            cute.arch.mbarrier_wait(mbar_base + Int32(1), phase=phase)
            phase = phase ^ Int32(1)
            vm1 = ld_shared_u32(mask1_addr)
            qk1 = self._scores_bf16(q_addr, my_hg, kv_base, first_h1, lane)
            v_h1 = self._snapshot_bf16(kv_base, warp_id, lane)

            c1_loc = first_h1 + ltid * Int32(2)
            v0 = ((vm1 >> Uint32(c1_loc)) & Uint32(1)) != Uint32(0)
            v1 = ((vm1 >> Uint32(c1_loc + Int32(1))) & Uint32(1)) != Uint32(0)
            qk1[0] = qk1[0] * scale_log2 if v0 else Float32(_QUAD_MASK)
            qk1[2] = qk1[2] * scale_log2 if v0 else Float32(_QUAD_MASK)
            qk1[1] = qk1[1] * scale_log2 if v1 else Float32(_QUAD_MASK)
            qk1[3] = qk1[3] * scale_log2 if v1 else Float32(_QUAD_MASK)

            mx0 = fmax_f32(fmax_f32(qk0[0], qk0[1]), fmax_f32(qk1[0], qk1[1]))
            mx1 = fmax_f32(fmax_f32(qk0[2], qk0[3]), fmax_f32(qk1[2], qk1[3]))
            for off in (1, 2):
                mx0 = fmax_f32(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=off))
                mx1 = fmax_f32(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=off))
            if ltid == Int32(0):
                st_shared_f32(p_base + (my_hg * Int32(16) + sub * Int32(8) + gid) * Int32(8), mx0)
                st_shared_f32(p_base + (my_hg * Int32(16) + sub * Int32(8) + gid) * Int32(8) + Int32(4), mx1)

            cute.arch.barrier(barrier_id=2, number_of_threads=256)

            bm = [stat[i] for i in range(8)]
            for hg in cutlass.range_constexpr(4):
                r0 = p_base + (Int32(hg * 16) + gid) * Int32(8)
                r1 = r0 + Int32(64)
                bm[2 * hg] = fmax_f32(bm[2 * hg], fmax_f32(ld_shared_f32(r0), ld_shared_f32(r1)))
                bm[2 * hg + 1] = fmax_f32(bm[2 * hg + 1], fmax_f32(ld_shared_f32(r0 + Int32(4)), ld_shared_f32(r1 + Int32(4))))
            alpha = [Float32(1.0) for _ in range(8)]
            for hg in cutlass.range_constexpr(4):
                be0 = bm[2 * hg] if bm[2 * hg] > Float32(-1.0e25) else Float32(0.0)
                be1 = bm[2 * hg + 1] if bm[2 * hg + 1] > Float32(-1.0e25) else Float32(0.0)
                alpha[2 * hg] = exp2_approx(stat[2 * hg] - be0) if stat[2 * hg] > Float32(-1.0e25) else Float32(0.0)
                alpha[2 * hg + 1] = exp2_approx(stat[2 * hg + 1] - be1) if stat[2 * hg + 1] > Float32(-1.0e25) else Float32(0.0)
                stat[2 * hg], stat[2 * hg + 1] = bm[2 * hg], bm[2 * hg + 1]

            my_bm0, my_bm1 = bm[0], bm[1]
            my_al0, my_al1 = alpha[0], alpha[1]
            if my_hg == Int32(1):
                my_bm0, my_bm1, my_al0, my_al1 = bm[2], bm[3], alpha[2], alpha[3]
            elif my_hg == Int32(2):
                my_bm0, my_bm1, my_al0, my_al1 = bm[4], bm[5], alpha[4], alpha[5]
            elif my_hg == Int32(3):
                my_bm0, my_bm1, my_al0, my_al1 = bm[6], bm[7], alpha[6], alpha[7]
            be0 = my_bm0 if my_bm0 > Float32(-1.0e25) else Float32(0.0)
            be1 = my_bm1 if my_bm1 > Float32(-1.0e25) else Float32(0.0)

            p0_0, p0_1 = exp2_approx(qk0[0] - be0), exp2_approx(qk0[1] - be0)
            p0_2, p0_3 = exp2_approx(qk0[2] - be1), exp2_approx(qk0[3] - be1)
            p1_0, p1_1 = exp2_approx(qk1[0] - be0), exp2_approx(qk1[1] - be0)
            p1_2, p1_3 = exp2_approx(qk1[2] - be1), exp2_approx(qk1[3] - be1)

            stat[8] = stat[8] * my_al0 + ((p0_0 + p0_1) + (p1_0 + p1_1))
            stat[9] = stat[9] * my_al1 + ((p0_2 + p0_3) + (p1_2 + p1_3))

            acc = [[acc_frag[hg * 32 + i] for i in range(32)] for hg in range(4)]
            for hg in cutlass.range_constexpr(4):
                for j in cutlass.range_constexpr(8):
                    acc[hg][j * 4] = acc[hg][j * 4] * alpha[2 * hg]
                    acc[hg][j * 4 + 1] = acc[hg][j * 4 + 1] * alpha[2 * hg]
                    acc[hg][j * 4 + 2] = acc[hg][j * 4 + 2] * alpha[2 * hg + 1]
                    acc[hg][j * 4 + 3] = acc[hg][j * 4 + 3] * alpha[2 * hg + 1]

            dst_p0 = kv_base + my_hg * Int32(512) + lane * Int32(16) + sub * Int32(8)
            st_shared_u32(dst_p0, pack_f32x2_to_bfloat2(p0_0, p0_1))
            st_shared_u32(dst_p0 + Int32(4), pack_f32x2_to_bfloat2(p0_2, p0_3))
            cute.arch.barrier(barrier_id=2, number_of_threads=256)

            dst_p1 = p_base + my_hg * Int32(512) + lane * Int32(16) + (sub ^ Int32(1)) * Int32(8)
            st_shared_u32(dst_p1, pack_f32x2_to_bfloat2(p1_0, p1_1))
            st_shared_u32(dst_p1 + Int32(4), pack_f32x2_to_bfloat2(p1_2, p1_3))

            p_regs = [ld_shared_v4_u32(kv_base + Int32(hg * 512) + lane * Int32(16)) for hg in range(4)]
            for n in cutlass.range_constexpr(8):
                b0, b1 = v_h0[n]
                for hg in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = p_regs[hg]
                    acc[hg][n * 4], acc[hg][n * 4 + 1], acc[hg][n * 4 + 2], acc[hg][n * 4 + 3] = mma_m16n8k16_f32_bf16(
                        acc[hg][n * 4], acc[hg][n * 4 + 1], acc[hg][n * 4 + 2], acc[hg][n * 4 + 3],
                        a0, a1, a2, a3, b0, b1,
                    )

            cute.arch.barrier(barrier_id=2, number_of_threads=256)
            if (Int32(local) + Int32(1)) < active_chunks and warp_id == Int32(0):
                tok_n = chunk_begin + Int32(32) + lane
                slot_n = Int32(selected[sel_base + Int64(tok_n)]) if (lane < Int32(16) and tok_n < length) else Int32(-1)
                _io_gather_mla_chunk(
                    cache_base, slot_n, kv_base, mask0_addr, mbar_base + Int32(0), lane,
                    record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride, bi=16,
                )

            p_regs = [ld_shared_v4_u32(p_base + Int32(hg * 512) + lane * Int32(16)) for hg in range(4)]
            for n in cutlass.range_constexpr(8):
                b0, b1 = v_h1[n]
                for hg in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = p_regs[hg]
                    acc[hg][n * 4], acc[hg][n * 4 + 1], acc[hg][n * 4 + 2], acc[hg][n * 4 + 3] = mma_m16n8k16_f32_bf16(
                        acc[hg][n * 4], acc[hg][n * 4 + 1], acc[hg][n * 4 + 2], acc[hg][n * 4 + 3],
                        a0, a1, a2, a3, b0, b1,
                    )

            for hg in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(32):
                    acc_frag[hg * 32 + i] = acc[hg][i]

        s0, s1 = stat[8], stat[9]
        for off in (1, 2):
            s0 = s0 + cute.arch.shuffle_sync_bfly(s0, offset=off)
            s1 = s1 + cute.arch.shuffle_sync_bfly(s1, offset=off)
        if ltid == Int32(0):
            st_shared_f32(kv_base + (my_hg * Int32(16) + sub * Int32(8) + gid) * Int32(8), s0)
            st_shared_f32(kv_base + (my_hg * Int32(16) + sub * Int32(8) + gid) * Int32(8) + Int32(4), s1)
        cute.arch.barrier(barrier_id=2, number_of_threads=256)

        totals = [Float32(0.0) for _ in range(8)]
        for hg in cutlass.range_constexpr(4):
            r0 = kv_base + (Int32(hg * 16) + gid) * Int32(8)
            r1 = r0 + Int32(64)
            totals[2 * hg] = ld_shared_f32(r0) + ld_shared_f32(r1)
            totals[2 * hg + 1] = ld_shared_f32(r0 + Int32(4)) + ld_shared_f32(r1 + Int32(4))

        cute.arch.barrier(barrier_id=2, number_of_threads=256)
        h_xor0 = gid & Int32(7)
        sm_h0 = q_addr + gid * Int32(1024)
        sm_h1 = q_addr + (gid + Int32(8)) * Int32(1024)
        for hg in cutlass.range_constexpr(4):
            h_base: cutlass.Constexpr = hg * 16
            a0, i0, lse0 = finalize_with_sink_log2(stat[2 * hg], totals[2 * hg], Float32(sink[Int32(h_base) + gid]))
            a1, i1, lse1 = finalize_with_sink_log2(stat[2 * hg + 1], totals[2 * hg + 1], Float32(sink[Int32(h_base + 8) + gid]))
            sc0, sc1 = a0 * i0, a1 * i1
            for j in cutlass.range_constexpr(8):
                swiz_c = (warp_id * Int32(8) + Int32(j)) ^ h_xor0
                c_off = swiz_c * Int32(16) + ltid * Int32(4)
                st_shared_u32(sm_h0 + c_off, pack_f32x2_to_bfloat2(acc_frag[hg * 32 + j * 4 + 0] * sc0, acc_frag[hg * 32 + j * 4 + 1] * sc0))
                st_shared_u32(sm_h1 + c_off, pack_f32x2_to_bfloat2(acc_frag[hg * 32 + j * 4 + 2] * sc1, acc_frag[hg * 32 + j * 4 + 3] * sc1))
            if warp_id == Int32(0) and ltid == Int32(0):
                lse[row64 * Int64(HEADS) + Int64(h_base) + Int64(gid)] = lse0
                lse[row64 * Int64(HEADS) + Int64(h_base + 8) + Int64(gid)] = lse1
            out_row_base = Int64(latent.toint()) + (row64 * Int64(HEADS) + Int64(h_base)) * Int64(512 * 2)
            coalesced_emit_16x512_u16_from_smem(q_addr, out_row_base, Int64(512 * 2), warp_id, lane)
            if cutlass.const_expr(hg < 3):
                cute.arch.barrier(barrier_id=2, number_of_threads=256)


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
        if layout.content_fmt == "fp8":
            self.prefill = _AttentionPrefill(layout)
        elif layout.content_fmt == "bf16":
            self.prefill = _PrefillQuadHGBf16(layout)
        else:
            self.prefill = _PrefillQuadHG(layout)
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
    def _launch(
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(self.attn.is_bms):
            if rows > Int32(0):
                if cutlass.const_expr(live_rows_ptr is not None):
                    scratch_base = Int64(scratch.toint())
                    acc_part = cute.make_ptr(Float32, scratch_base, cute.AddressSpace.gmem, assumed_align=16)
                    lse_part = cute.make_ptr(
                        Float32,
                        scratch_base + Int64(rows) * Int64(self.acc_bytes_per_row),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    self.attn._launch(
                        query, cache, selected, lengths, sink, latent, lse, acc_part, lse_part,
                        rows, device_sm_count, stream,
                        live_rows_ptr=live_rows_ptr,
                    )
                    if cutlass.const_expr(self.merge is not None):
                        self.merge._launch(
                            acc_part, lse_part, lengths, sink, latent, lse, rows, device_sm_count, stream,
                            live_rows_ptr=live_rows_ptr,
                        )
                elif rows <= Int32(64):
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
                    self.prefill(
                        query, cache, selected, lengths, sink, latent, lse,
                        rows, stream,
                    )
        else:
            if cutlass.const_expr(live_rows_ptr is not None):
                # Live decode/verify buckets must stay on the deterministic split-K
                # decode + merge reduction path regardless of bucket capacity so
                # (bucket > 64, live <= 64) remains bitwise identical to exact-row decode.
                scratch_base = Int64(scratch.toint())
                acc_part = cute.make_ptr(Float32, scratch_base, cute.AddressSpace.gmem, assumed_align=16)
                lse_part = cute.make_ptr(
                    Float32,
                    scratch_base + Int64(rows) * Int64(self.acc_bytes_per_row),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                self.attn._launch(
                    query, cache, selected, lengths, sink, latent, lse, acc_part, lse_part,
                    rows, device_sm_count, stream,
                    live_rows_ptr=live_rows_ptr,
                )
                if cutlass.const_expr(self.merge is not None):
                    self.merge._launch(
                        acc_part, lse_part, lengths, sink, latent, lse, rows, device_sm_count, stream,
                        live_rows_ptr=live_rows_ptr,
                    )
            elif rows <= Int32(64):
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
                self.prefill(
                    query, cache, selected, lengths, sink, latent, lse,
                    rows, stream,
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
        if cutlass.const_expr(self.attn.is_bms):
            if rows > Int32(0):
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
                    self.prefill(
                        query, cache, selected, lengths, sink, latent, lse,
                        rows, stream,
                    )
        else:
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
                self.prefill(
                    query, cache, selected, lengths, sink, latent, lse,
                    rows, stream,
                )


class _AttentionLaunchLive:
    def __init__(self, inner: _AttentionLaunch):
        self.inner = inner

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
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            query, cache, selected, lengths, sink, latent, lse, scratch,
            rows, device_sm_count, stream, live_rows_ptr=live_rows_ptr,
        )


class _AttentionDirectLaunch:
    """Single-split zero-scratch MLA launcher (``max_splits == 1``)."""

    def __init__(self, layout):
        self.attn = _Attention(layout, max_splits=1, split_chunk=UNION, partial_fmt="fp32")

    @cute.jit
    def _launch(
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(self.attn.is_bms):
            if rows > Int32(0):
                self.attn._launch(
                    query, cache, selected, lengths, sink, latent, lse,
                    lse, lse, rows, Int32(0), stream, live_rows_ptr=live_rows_ptr,
                )
        else:
            self.attn._launch(
                query, cache, selected, lengths, sink, latent, lse,
                lse, lse, rows, Int32(0), stream, live_rows_ptr=live_rows_ptr,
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
        rows: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.attn.is_bms):
            if rows > Int32(0):
                self.attn(
                    query, cache, selected, lengths, sink, latent, lse,
                    lse, lse, rows, Int32(0), stream,
                )
        else:
            self.attn(
                query, cache, selected, lengths, sink, latent, lse,
                lse, lse, rows, Int32(0), stream,
            )


class _AttentionDirectLaunchLive:
    def __init__(self, inner: _AttentionDirectLaunch):
        self.inner = inner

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
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            query, cache, selected, lengths, sink, latent, lse,
            rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _UV:
    def __init__(self):
        self.gemm_decode = BatchedBf16Gemm(n=256, k=512, batch=64, a_row=64*512, a_batch=512,
                                           o_row=64*256, o_batch=256)
        self.gemm_prefill = BatchedBf16Gemm(n=256, k=512, batch=64, a_row=64*512, a_batch=512,
                                            o_row=64*256, o_batch=256, compute_warps=8, num_stages=2)
        self.gemm_wide = BatchedBf16Gemm(n=256, k=512, batch=64, a_row=64*512, a_batch=512,
                                         o_row=64*256, o_batch=256, num_stages=2)

    @cute.jit
    def _launch(self, latent: cute.Pointer, w_uv: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if rows <= Int32(64):
            self.gemm_decode(latent, w_uv, out, rows, stream, live_rows_ptr=live_rows_ptr)
        elif rows <= Int32(3072):
            self.gemm_prefill(latent, w_uv, out, rows, stream, live_rows_ptr=live_rows_ptr)
        else:
            self.gemm_wide(latent, w_uv, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, latent: cute.Pointer, w_uv: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        if rows <= Int32(64):
            self.gemm_decode(latent, w_uv, out, rows, stream)
        elif rows <= Int32(3072):
            self.gemm_prefill(latent, w_uv, out, rows, stream)
        else:
            self.gemm_wide(latent, w_uv, out, rows, stream)


class _UVLive:
    def __init__(self, inner: _UV):
        self.inner = inner

    @cute.jit
    def __call__(self, latent: cute.Pointer, w_uv: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(latent, w_uv, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _HcaQuery:
    def __init__(self, heads):
        self.heads = heads

    @cute.jit
    def _launch(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer,
                query: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            if rows <= Int32(64):
                self.kernel_1h(raw, positions, phase, query).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
            else:
                self.kernel_8h(raw, positions, phase, query).launch(grid=(rows, self.heads // 8, 1), block=(256, 1, 1), stream=stream)
        else:
            if rows <= Int32(64):
                self.kernel_1h(raw, positions, phase, query, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
            else:
                self.kernel_8h(raw, positions, phase, query, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads // 8, 1), block=(256, 1, 1), stream=stream)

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
    def kernel_1h(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                  rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        head = Int32(cute.arch.block_idx()[1])
        lane = Int32(cute.arch.thread_idx()[0])
        phase_ptr = Int64(phase.toint()) + Int64(positions[row]) * Int64(256)
        self._warp_body(Int64(raw.toint()), phase_ptr, Int64(query.toint()), row, head, lane)

    @cute.kernel
    def kernel_8h(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                  rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        h_tile = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        head = h_tile * Int32(8) + (tid >> Int32(5))
        phase_ptr = Int64(phase.toint()) + Int64(positions[row]) * Int64(256)
        self._warp_body(Int64(raw.toint()), phase_ptr, Int64(query.toint()), row, head, tid & Int32(31))


class _HcaQueryLive:
    def __init__(self, inner: _HcaQuery):
        self.inner = inner

    @cute.jit
    def __call__(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer,
                 query: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(raw, positions, phase, query, rows, stream, live_rows_ptr=live_rows_ptr)


def _op(name, dtype, shape, role="in"):
    return Operand(name,dtype,shape,role,align=4 if dtype in (FP,I,U) else 16)


def _compile(launch, name, operands, *, geometry=None, key=(), scalars=("rows",), scratch=None,
             live_rows: bool = False):
    _validate_live_rows(live_rows)
    geom = dict(geometry or {})
    if live_rows:
        geom["live_rows"] = True
    return compile_program(
        launch, name="ernie55_"+name, operands=with_live_rows(operands, live_rows),
        scalars=tuple(Scalar(s) for s in scalars), geometry=geom,
        key=tuple(key) + (("live_rows",) if live_rows else ()), scratch=scratch,
    )


def _cache_kind(kind):
    layout = parse_mla_kv_cache(kind)
    if layout.content_fmt == "i4mr":
        raise ValueError(f"rotated BMS format {kind!r} is unsupported for ERNIE-5.5 MLA")
    if layout.content_fmt == "bf16":
        return layout, BF, "[pool_tokens,576]"
    if layout.content_fmt == "i4m":
        page = mla_bms_page_layout(layout, page_rows=KV_BMS_SEAL_ROWS)
        return layout, U, f"[pages,{page.page_stride_bytes}]"
    return layout, U, f"[pool_tokens,{layout.record_bytes}]"


def _bms_geometry_fields(layout, *, mode: str) -> dict[str, object]:
    page = mla_bms_page_layout(layout, page_rows=KV_BMS_SEAL_ROWS)
    canonical = f"{layout.content_fmt}:{layout.rope_fmt}"
    return {
        "kv_cache": canonical,
        "kv_format": canonical,
        "bms_version": KV_BMS_PAGE_VERSION,
        "kv_bms_page_version": KV_BMS_PAGE_VERSION,
        "page_rows": KV_BMS_SEAL_ROWS,
        "record_bytes": layout.record_bytes,
        "header_bytes": page.header_bytes,
        "page_stride_bytes": page.page_stride_bytes,
        "rope_fmt": layout.rope_fmt,
        "mode": mode,
    }


def compile_ernie55_mla_rank_pack_aot(*, kind, kv_a_stride=576, live_rows: bool = False):
    _validate_live_rows(live_rows)
    if kv_a_stride not in (576, 640):
        raise ValueError("KV-A projection stride must be logical 576 or checkpoint-native 640")
    kind = canonical_mla_kv_cache(kind)
    layout, dtype, shape = _cache_kind(kind)
    if layout.content_fmt == "i4m":
        raise ValueError(
            f"ERNIE-5.5 BMS format {kind!r} uses compile_ernie55_mla_bms_latent_aot + "
            "compile_mla_bms_open_write_aot instead of fused rank_pack"
        )
    suffix = "_s640" if kv_a_stride == 640 else ""
    inner = _RankPack(layout, kv_a_stride)
    launch = _RankPackLive(inner) if live_rows else inner
    return _compile(launch, "mla_rank_pack_"+mla_kv_cache_tag(layout)+suffix, (
        _op("q_a",BF,"[rows,1024]"),_op("kv_a",BF,f"[rows,{kv_a_stride}]"),
        _op("q_weight",BF,"[1024]"),_op("kv_weight",BF,"[512]"),
        _op("positions",I,"[rows]"),_op("slots",I,"[rows]"),_op("phase",FP,"[positions,64]"),
        _op("q_c",BF,"[rows,1024]","out"),_op("cache",dtype,shape,"inout")),
        geometry={"q_rank":1024,"kv_rank":512,"eps":EPS,"record_bytes":layout.record_bytes,"kv_cache":kind,"kv_a_stride":kv_a_stride},
        key=(kind,kv_a_stride), live_rows=live_rows)


def compile_ernie55_mla_bms_latent_aot(*, kv_a_stride=576, live_rows: bool = False):
    """Compile ERNIE-5.5 BF16 latent+RoPE BMS pre-pass feeding ``ernie55_mla_bms_open_write_*``."""
    _validate_live_rows(live_rows)
    if kv_a_stride not in (576, 640):
        raise ValueError("KV-A projection stride must be logical 576 or checkpoint-native 640")
    suffix = "_s640" if kv_a_stride == 640 else ""
    inner = _BmsLatent(kv_a_stride)
    launch = _BmsLatentLive(inner) if live_rows else inner
    return _compile(
        launch,
        "mla_bms_latent" + suffix,
        (
            _op("q_a", BF, "[rows,1024]"),
            _op("kv_a", BF, f"[rows,{kv_a_stride}]"),
            _op("q_weight", BF, "[1024]"),
            _op("kv_weight", BF, "[512]"),
            _op("positions", I, "[rows]"),
            _op("phase", FP, "[positions,64]"),
            _op("q_c", BF, "[rows,1024]", "out"),
            _op("latent", BF, "[rows,512]", "out"),
            _op("rope", BF, "[rows,64]", "out"),
        ),
        geometry={
            "q_rank": 1024,
            "kv_rank": 512,
            "latent": 512,
            "rope": 64,
            "eps": EPS,
            "kv_a_stride": kv_a_stride,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "page_rows": KV_BMS_SEAL_ROWS,
            "mode": "latent_prepass",
        },
        key=("bms_latent", kv_a_stride),
        live_rows=live_rows,
    )


def compile_ernie55_mla_q_absorb_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _QAbsorb()
    launch = _QAbsorbLive(inner) if live_rows else inner
    return _compile(launch, "mla_q_absorb", (
        _op("q",BF,"[rows,64,256]"),_op("w_uk",BF,"[64,512,192]"),
        _op("positions",I,"[rows]"),_op("phase",FP,"[positions,64]"),
        _op("query",BF,"[rows,64,576]","out")),
        geometry={"heads":64,"nope":192,"rope":64,"latent":512}, live_rows=live_rows)


def compile_ernie55_index_post_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _IndexPost()
    launch = _IndexPostLive(inner) if live_rows else inner
    return _compile(launch, "index_post", (
        _op("iq",BF,"[rows,64,128]"),_op("ik",BF,"[rows,128]"),_op("iw",BF,"[rows,64]"),
        _op("k_weight",BF,"[128]"),_op("k_bias",BF,"[128]"),_op("positions",I,"[rows]"),
        _op("slots",I,"[rows]"),_op("phase",FP,"[positions,64]"),_op("query",BF,"[rows,64,128]","out"),
        _op("weights",FP,"[rows,64]","out"),_op("cache",U,"[pool_tokens,132]","inout")),
        geometry={"heads":64,"head_dim":128,"rope":64,"eps":EPS,"record_bytes":132,"page_rows":PAGE},
        live_rows=live_rows)


def compile_ernie55_index_select_aot(*, max_rows, max_context, live_rows: bool = False):
    """Compile ERNIE-5.5 bounded top-k index selector ordered by exact FP64 score desc, then logical ID asc."""
    _validate_live_rows(live_rows)
    if not 1 <= max_rows <= 4096 or not 1 <= max_context <= 1048576:
        raise ValueError("unsupported selector capacity")
    inner = _Select()
    launch = _SelectLive(inner) if live_rows else inner
    return _compile(launch, "index_select", (
        _op("query",BF,"[rows,64,128]"),_op("weights",FP,"[rows,64]"),_op("cache",U,"[pool_tokens,132]"),
        _op("positions",I,"[rows]"),_op("sequence_ids",I,"[rows]"),_op("pages",I,"[sequences,table_stride]"),
        _op("logits",FP,f"[rows,{SELECT_CHUNK}]","scratch"),_op("prefix",I,"[rows]","scratch"),
        _op("values",FP,"[rows,2048]","scratch"),_op("indices",I,"[rows,2048]","scratch"),
        _op("values_alt",FP,"[rows,2048]","scratch"),_op("indices_alt",I,"[rows,2048]","scratch"),
        _op("selected",I,"[rows,2176]","out"),_op("lengths",I,"[rows]","out")),
        geometry={"heads":64,"page_rows":PAGE,"topk":TOPK,"window":WINDOW,"union":UNION,
                  "max_rows":max_rows,"max_context":max_context,"smem_candidates":inner.candidates,
                  "score_chunk":SELECT_CHUNK,"deterministic":True,"carry_banks":2},
        key=("chunk_fold_v2",max_rows,max_context,SELECT_CHUNK,inner.candidates),
        scalars=("rows","width","table_stride"),
        scratch={"logits":lambda rows:max_rows*SELECT_CHUNK*4,"prefix":lambda rows:max_rows*4,
                 "values":lambda rows:max_rows*TOPK*4,"indices":lambda rows:max_rows*TOPK*4,
                 "values_alt":lambda rows:max_rows*TOPK*4,"indices_alt":lambda rows:max_rows*TOPK*4},
        live_rows=live_rows)


def compile_ernie55_mla_attention_aot(
    *,
    kind,
    _max_splits: int | None = None,
    _split_chunk: int | None = None,
    _partial_fmt: str | None = None,
    live_rows: bool = False,
):
    _validate_live_rows(live_rows)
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
    if layout.content_fmt == "i4m":
        geometry.update(_bms_geometry_fields(layout, mode="attention"))
    if max_splits > 1:
        per_row, _, _ = scratch_per_row_bytes(HEADS, 512, max_splits, partial_fmt)
        inner = _AttentionLaunch(
            layout,
            max_splits=max_splits,
            split_chunk=split_chunk,
            partial_fmt=partial_fmt,
        )
        launcher = _AttentionLaunchLive(inner) if live_rows else inner
        operands = base_operands + (Operand("scratch", U, "[scratch_bytes]", "scratch"),)
        scalars = ("rows", "device_sm_count")
        geometry["partial_fmt"] = partial_fmt
        geometry["runtime_sm_count"] = True
        scratch = {"scratch": lambda rows, pr=per_row: int(rows) * pr}
    else:
        inner = _AttentionDirectLaunch(layout)
        launcher = _AttentionDirectLaunchLive(inner) if live_rows else inner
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
        live_rows=live_rows,
    )


def compile_ernie55_mla_uv_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _UV()
    launch = _UVLive(inner) if live_rows else inner
    return _compile(launch, "mla_uv", (_op("latent",BF,"[rows,64,512]"),_op("w_uv",BF,"[64,256,512]"),
        _op("out",BF,"[rows,64,256]","out")),geometry={"heads":64,"latent":512,"value":256},
        live_rows=live_rows)


def compile_ernie55_hca_query_aot(*, heads, live_rows: bool = False):
    _validate_live_rows(live_rows)
    if heads not in (32,64):
        raise ValueError("HCA heads must be 32 or 64")
    inner = _HcaQuery(heads)
    launch = _HcaQueryLive(inner) if live_rows else inner
    return _compile(launch, f"hca_query_h{heads}", (
        _op("raw",BF,f"[rows,{heads},512]"),_op("positions",I,"[rows]"),
        _op("phase",FP,"[positions,64]"),_op("query",BF,f"[rows,{heads},512]","out")),
        geometry={"heads":heads,"dim":512,"eps":EPS,"rope":64},key=(heads,), live_rows=live_rows)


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
                                      o_row=8192, o_batch=8192, compute_warps=8, num_stages=3)
        self.ik_pre = BatchedBf16Gemm(n=128, k=4096, batch=1, a_row=4096, a_batch=4096,
                                      o_row=128, o_batch=128, compute_warps=4, tile_n=64, num_stages=4)
        self.iw_pre = BatchedBf16Gemm(n=64, k=4096, batch=1, a_row=4096, a_batch=4096,
                                      o_row=64, o_batch=64, compute_warps=4, tile_n=64, num_stages=4)

    @cute.jit
    def _launch(self, x: cute.Pointer, q_c: cute.Pointer, w_iq: cute.Pointer,
                w_ik: cute.Pointer, w_iw: cute.Pointer, iq: cute.Pointer,
                ik: cute.Pointer, iw: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if rows <= Int32(64):
            self.iq_dec(q_c, w_iq, iq, rows, stream, live_rows_ptr=live_rows_ptr)
            self.ik_dec(x, w_ik, ik, rows, stream, live_rows_ptr=live_rows_ptr)
            self.iw_dec(x, w_iw, iw, rows, stream, live_rows_ptr=live_rows_ptr)
        else:
            self.iq_pre(q_c, w_iq, iq, rows, stream, live_rows_ptr=live_rows_ptr)
            self.ik_pre(x, w_ik, ik, rows, stream, live_rows_ptr=live_rows_ptr)
            self.iw_pre(x, w_iw, iw, rows, stream, live_rows_ptr=live_rows_ptr)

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


class _IndexProjectLive:
    def __init__(self, inner: _IndexProject):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, q_c: cute.Pointer, w_iq: cute.Pointer,
                 w_ik: cute.Pointer, w_iw: cute.Pointer, iq: cute.Pointer,
                 ik: cute.Pointer, iw: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, q_c, w_iq, w_ik, w_iw, iq, ik, iw, rows, stream,
                           live_rows_ptr=live_rows_ptr)


def compile_ernie55_index_project_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _IndexProject()
    launch = _IndexProjectLive(inner) if live_rows else inner
    return _compile(launch, "index_project", (
        _op("x",BF,"[rows,4096]"),_op("q_c",BF,"[rows,1024]"),
        _op("w_iq",BF,"[8192,1024]"),_op("w_ik",BF,"[128,4096]"),_op("w_iw",BF,"[64,4096]"),
        _op("iq",BF,"[rows,64,128]","out"),_op("ik",BF,"[rows,128]","out"),
        _op("iw",BF,"[rows,64]","out")),geometry={"heads":64,"head_dim":128,"hidden":4096,"q_rank":1024},
        live_rows=live_rows)


def compile_ernie55_mla_phase_aot(*, live_rows: bool = False):
    """Plain target MLA/DSA 8e6 table (same frequencies, different pair layouts)."""
    _validate_live_rows(live_rows)
    if live_rows:
        raise ValueError("ernie55_mla_phase is load-time only and does not support live_rows")
    from .ernie55_output import _Phase
    return _compile(_Phase(True),"mla_phase",(_op("phase",FP,"[positions,64]","out"),),
        scalars=("positions",),geometry={"theta":8000000,"rope":64,"mode":"plain"})


def _with_bms_kv_format(program):
    """Ensure shared MLA BMS writer/sealer exports include ``kv_format`` alongside ``kv_cache``."""
    geom = dict(program.geometry)
    if "kv_cache" in geom and "kv_format" not in geom:
        geom["kv_format"] = geom["kv_cache"]
    return replace(program, geometry=geom)


def compile_ernie55_mla_bms_open_write_aot(*, kind):
    from .mla_bms import compile_mla_bms_open_write_aot

    kind = canonical_mla_kv_cache(kind)
    layout, _, _ = _cache_kind(kind)
    if layout.content_fmt != "i4m":
        raise ValueError(f"ERNIE-5.5 BMS open_write requires i4m/i4m:i8, got {kind!r}")
    name = "ernie55_mla_bms_open_write_" + mla_kv_cache_tag(layout)
    return _with_bms_kv_format(compile_mla_bms_open_write_aot(rope_fmt=layout.rope_fmt, name=name))


def compile_ernie55_mla_bms_seal_aot(*, kind):
    from .mla_bms import compile_mla_bms_seal_aot

    kind = canonical_mla_kv_cache(kind)
    layout, _, _ = _cache_kind(kind)
    if layout.content_fmt != "i4m":
        raise ValueError(f"ERNIE-5.5 BMS seal requires i4m/i4m:i8, got {kind!r}")
    name = "ernie55_mla_bms_seal_" + mla_kv_cache_tag(layout)
    return _with_bms_kv_format(compile_mla_bms_seal_aot(rope_fmt=layout.rope_fmt, name=name))


def compile_ernie55_mla_bms_seal_from_launch_rows_aot(*, kind):
    from .mla_bms import compile_mla_bms_seal_from_launch_rows_aot

    kind = canonical_mla_kv_cache(kind)
    layout, _, _ = _cache_kind(kind)
    if layout.content_fmt != "i4m":
        raise ValueError(f"ERNIE-5.5 BMS seal_from requires i4m/i4m:i8, got {kind!r}")
    name = "ernie55_mla_bms_seal_from_" + mla_kv_cache_tag(layout)
    return _with_bms_kv_format(compile_mla_bms_seal_from_launch_rows_aot(rope_fmt=layout.rope_fmt, name=name))


def ernie55_bms_program_inventory(
    *,
    include_bms: bool = False,
    max_rows: int = 4096,
    decode_rows: int = 64,
    include_live: bool = True,
):
    """Opt-in ERNIE-5.5-Flash BMS (#418) AOT program inventory.

    Returns an empty mapping when ``include_bms=False`` so default non-BMS inventories stay untouched.
    """
    if not include_bms:
        return {}
    from .ernie55_context import (
        compile_ernie55_context_gather_bms_aot,
        compile_ernie55_context_partial_aot,
    )

    items = {}
    for stride in (576, 640):
        suffix = "_s640" if stride == 640 else ""
        items[f"ernie55_mla_bms_latent{suffix}"] = (
            max_rows,
            partial(compile_ernie55_mla_bms_latent_aot, kv_a_stride=stride, live_rows=False),
        )
        if include_live:
            items[f"ernie55_mla_bms_latent{suffix}_live"] = (
                decode_rows,
                partial(compile_ernie55_mla_bms_latent_aot, kv_a_stride=stride, live_rows=True),
            )
    for kind in MLA_BMS_KV_CACHES:
        layout = parse_mla_kv_cache(kind)
        tag = mla_kv_cache_tag(layout)
        items[f"ernie55_mla_bms_open_write_{tag}"] = (
            max_rows,
            partial(compile_ernie55_mla_bms_open_write_aot, kind=kind),
        )
        items[f"ernie55_mla_bms_seal_{tag}"] = (
            decode_rows,
            partial(compile_ernie55_mla_bms_seal_aot, kind=kind),
        )
        items[f"ernie55_mla_bms_seal_from_{tag}"] = (
            max_rows,
            partial(compile_ernie55_mla_bms_seal_from_launch_rows_aot, kind=kind),
        )
        items[f"ernie55_mla_attention_{tag}"] = (
            max_rows,
            partial(compile_ernie55_mla_attention_aot, kind=kind, live_rows=False),
        )
        if include_live:
            items[f"ernie55_mla_attention_{tag}_live"] = (
                decode_rows,
                partial(compile_ernie55_mla_attention_aot, kind=kind, live_rows=True),
            )
        items[f"ernie55_context_partial_{tag}"] = (
            decode_rows,
            partial(compile_ernie55_context_partial_aot, kind=kind, live_rows=False),
        )
        if include_live:
            items[f"ernie55_context_partial_{tag}_live"] = (
                decode_rows,
                partial(compile_ernie55_context_partial_aot, kind=kind, live_rows=True),
            )
        items[f"ernie55_context_gather_{tag}"] = (
            max_rows,
            partial(compile_ernie55_context_gather_bms_aot, kind=kind),
        )
    return items
