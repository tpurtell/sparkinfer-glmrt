"""MiniMax residual norm, FP32 router and paged attention KV producers.

Arithmetic/layout reference: Hugh Madden, hughmadden/cuteafd@2cbf6873e,
with hughmadden/sparkinfer-glmrt@4390f106. The residual norm and FP32-weight
router use MiniMax-specific kernels; KV packing stores per-token/head
descales and skips negative token slots.
All live counts are launch scalars; callers own buffers and graph lifetimes.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    div_rn_f32, ld_global_v4_f32, pack_f32x2_to_bfloat2, st_global_v4_u32,
)
from b12x.attention._shared.gqa_bms_rht128 import rht_bms_head_strided32
from b12x.attention._shared.gqa_int_cache import (
    GQA_BMS_FORMATS, GQA_INT_FORMATS,
    store_bms_open_head_strided32, zero_record_pad,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS, gqa_bms_page_layout,
    gqa_record_layout, is_bms_fmt, zero_bms_page_headers,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo, _ld_cached
from ._common import Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .gqa_bms_seal import (
    compile_gqa_bms_seal_aot,
    compile_gqa_bms_seal_from_launch_rows_aot,
    validate_launch_rows_stride,
    validate_staging_slot_stride,
)
from .minimax_router import minimax_router_scores
from ._glm_kernels import _bf16, _block_sum, _reduction_storage, _rsqrt
from .pointwise import _add, _fma, _mul, _view


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


class _ResidualNorm:
    """FP32 residual -> BF16 ``(1 + w) * RMSNorm`` in one pass over the row.

    One CTA per row: thread ``t`` owns the eight-element groups ``j * threads
    + t``, so every warp access is a contiguous 1 KiB (FP32 residual) or
    512 B (BF16 weight) segment instead of a strided scalar. The residual
    stays in registers across the block reduction -- the row is read once,
    which is what the wide rows are limited by -- and the product is rounded
    to BF16 once, at the packed 16-byte store. The BF16 weight is a
    read-only broadcast load shared by every row; ``1 + w`` is the
    checkpoint's zero-centered gamma and there is no mean or bias term.
    """

    threads = 256

    def __init__(self, width: int, eps: float):
        self.width = int(width)
        if self.width <= 0 or self.width % (8 * self.threads):
            raise ValueError("RMSNorm width must be a positive multiple of 8 * CTA width")
        if eps <= 0:
            raise ValueError("epsilon must be positive")
        self.vectors = self.width // (8 * self.threads)
        self.eps = float(eps)
        self.warps = self.threads // 32

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, weight, out).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(x, weight, out, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        # bias/cos/sin/positions are ABI placeholders: this norm has no bias,
        # no rotary and no subtract-mean term.
        self.kernel(x, weight, out).launch(
            grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _load(self, x_row: Int64, weight_base: Int64, values: cute.Tensor, weights: cute.Tensor):
        tidx = Int64(cute.arch.thread_idx()[0])
        for j in cutlass.range_constexpr(self.vectors):
            at = Int64(j * self.threads) + tidx
            v0, v1, v2, v3 = ld_global_v4_f32(x_row + at * Int64(32))
            v4, v5, v6, v7 = ld_global_v4_f32(x_row + at * Int64(32) + Int64(16))
            values[8 * j + 0] = v0
            values[8 * j + 1] = v1
            values[8 * j + 2] = v2
            values[8 * j + 3] = v3
            values[8 * j + 4] = v4
            values[8 * j + 5] = v5
            values[8 * j + 6] = v6
            values[8 * j + 7] = v7
            w0, w1, w2, w3 = _ld_cached(weight_base + at * Int64(16))
            weights[8 * j + 0] = _bf16_lo(w0)
            weights[8 * j + 1] = _bf16_hi(w0)
            weights[8 * j + 2] = _bf16_lo(w1)
            weights[8 * j + 3] = _bf16_hi(w1)
            weights[8 * j + 4] = _bf16_lo(w2)
            weights[8 * j + 5] = _bf16_hi(w2)
            weights[8 * j + 6] = _bf16_lo(w3)
            weights[8 * j + 7] = _bf16_hi(w3)

    @cute.jit
    def _scaled(self, value: Float32, weight: Float32, inv: Float32) -> Float32:
        return _mul(_mul(value, inv), _add(weight, Float32(1.0)))

    @cute.jit
    def _store(self, out_row: Int64, values: cute.Tensor, weights: cute.Tensor, inv: Float32):
        tidx = Int64(cute.arch.thread_idx()[0])
        for j in cutlass.range_constexpr(self.vectors):
            at = Int64(j * self.threads) + tidx
            first = 8 * j
            st_global_v4_u32(
                out_row + at * Int64(16),
                pack_f32x2_to_bfloat2(self._scaled(values[first], weights[first], inv),
                                      self._scaled(values[first + 1], weights[first + 1], inv)),
                pack_f32x2_to_bfloat2(self._scaled(values[first + 2], weights[first + 2], inv),
                                      self._scaled(values[first + 3], weights[first + 3], inv)),
                pack_f32x2_to_bfloat2(self._scaled(values[first + 4], weights[first + 4], inv),
                                      self._scaled(values[first + 5], weights[first + 5], inv)),
                pack_f32x2_to_bfloat2(self._scaled(values[first + 6], weights[first + 6], inv),
                                      self._scaled(values[first + 7], weights[first + 7], inv)))

    @cute.kernel
    def kernel(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_reduction_storage(1, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((1, self.warps), stride=(self.warps, 1)))
        count = 8 * self.vectors
        values = cute.make_rmem_tensor(cute.make_layout((count,), stride=(1,)), Float32)
        weights = cute.make_rmem_tensor(cute.make_layout((count,), stride=(1,)), Float32)
        x_row = Int64(x.toint()) + row * Int64(self.width * 4)
        out_row = Int64(out.toint()) + row * Int64(self.width * 2)
        self._load(x_row, Int64(weight.toint()), values, weights)
        square = Float32(0.0)
        for k in cutlass.range_constexpr(count):
            square = _fma(values[k], values[k], square)
        total = _block_sum(square, sums, Int32(0), self.warps)
        inv = _rsqrt(_add(div_rn_f32(total, Float32(self.width)), Float32(self.eps)))
        self._store(out_row, values, weights, inv)


class _ResidualNormLive:
    def __init__(self, inner: _ResidualNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _RouterScores:
    def __init__(self):
        self.project = minimax_router_scores(128, 6144)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, logits: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self.project._launch(x, weight, logits, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, logits: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.project(x, weight, logits, rows, stream)


class _RouterScoresLive:
    def __init__(self, inner: _RouterScores):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, logits: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, weight, logits, rows, stream, live_rows_ptr=live_rows_ptr)


class _KvPack:
    """MiniMax planar KV writer (FP8, BF16, K1 int, or Design B BMS ``sealkv_i4``).

    BMS open-page writer (``kv_format in ("i4m", "i8:i4m")``, 64-row planar pages):
    addresses ``key_cache`` and ``value_cache`` in strict ``Int64`` via
    ``(slot // 64) * plane_page_stride_bytes + (slot % 64) * plane_record_bytes``,
    zeros the 4 ``sealkv_i4`` headers on each BMS plane when ``slot % 64 == 0`` (head 0
    CTA only, zero cross-CTA races), writes K1-identical open-page records via
    ``store_bms_open_head_strided32``, and mirrors BF16 BMS channels (``[K | V]`` of
    ``2 * heads * 128`` for ``i4m``; ``[V]`` of ``heads * 128`` for ``i8:i4m``) into
    persistent open-page ``staging`` (when ``staging_slots[row] >= 0``, zero deref when
    ``< 0``) and reusable per-launch ``launch_rows`` (when ``launch_rows_stride > 0``,
    zero deref on decode when ``launch_rows_stride == 0``).

    Precondition (I1): a single launch must never write tokens from two distinct 64-token
    pages to the same persistent ``staging_slot >= 0`` before sealing; callers must split
    page-crossing decode/replay/prefill chunks and seal between chunks, setting
    ``staging_slots[row] = -1`` for complete interior prefill pages sealed from ``launch_rows``.
    """

    def __init__(self, heads=4, kv_format="fp8"):
        from .pointwise import PackBf16KvPlane, PackFp8KvPlane, PackIntKvPlane
        if kv_format == "i8:i4mr":
            raise ValueError(
                f"rotated BMS KV format {kv_format!r} (+RHT_128) is not supported in MiniMax KV pack"
            )
        self.heads = heads
        self.kv_format = kv_format
        self.is_rht = kv_format == "i4mr"
        base_fmt = "i4m" if self.is_rht else kv_format
        self.is_bms = base_fmt in GQA_BMS_FORMATS
        self.k_layout = self.v_layout = None
        self.k_page_layout = self.v_page_layout = None
        self.k_is_bms = self.v_is_bms = False
        self.plane_channels = heads * 128
        self.bms_channels = 0
        self.k_stage_bytes = 0
        self.stage_row_bytes = 0
        if base_fmt == "fp8":
            self.k_plane = self.v_plane = PackFp8KvPlane(heads, 128, page_rows=64)
        elif base_fmt == "bf16":
            self.k_plane = self.v_plane = PackBf16KvPlane(heads, 128)
        elif base_fmt in GQA_INT_FORMATS:
            kfmt, _, vfmt = base_fmt.partition(":")
            self.k_plane = PackIntKvPlane(heads, 128, kfmt)
            self.v_plane = PackIntKvPlane(heads, 128, vfmt or kfmt)
        elif base_fmt in GQA_BMS_FORMATS:
            kfmt, _, vfmt = base_fmt.partition(":")
            self.k_layout = gqa_record_layout(heads, 128, 0, kfmt)
            self.v_layout = gqa_record_layout(heads, 128, 0, vfmt or kfmt)
            self.k_page_layout = gqa_bms_page_layout(self.k_layout, page_rows=KV_BMS_SEAL_ROWS)
            self.v_page_layout = gqa_bms_page_layout(self.v_layout, page_rows=KV_BMS_SEAL_ROWS)
            self.k_is_bms = is_bms_fmt(self.k_layout.k_fmt)
            self.v_is_bms = is_bms_fmt(self.v_layout.k_fmt)
            self.k_stage_bytes = (self.plane_channels * 2) if self.k_is_bms else 0
            self.bms_channels = (2 * self.plane_channels) if self.k_is_bms else self.plane_channels
            self.stage_row_bytes = self.bms_channels * 2
            self.k_plane = self.v_plane = None
        else:
            raise ValueError(f"unsupported MiniMax KV format {kv_format!r}")

    @cute.jit
    def _launch(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                key_cache: cute.Pointer, value_cache: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None,
                staging: cute.Pointer | None = None,
                staging_slots: cute.Pointer | None = None,
                launch_rows: cute.Pointer | None = None,
                staging_slot_stride: Int64 | None = None,
                launch_rows_stride: Int64 | None = None,
                rht_k_signs: cute.Pointer | None = None,
                rht_v_signs: cute.Pointer | None = None):
        if cutlass.const_expr(self.is_bms):
            if cutlass.const_expr(
                staging is None
                or staging_slots is None
                or launch_rows is None
                or staging_slot_stride is None
                or launch_rows_stride is None
            ):
                raise ValueError(
                    "minimax_kv_pack BMS requires staging, staging_slots, launch_rows, "
                    "staging_slot_stride, and launch_rows_stride"
                )
            if cutlass.const_expr(rht_k_signs is not None or rht_v_signs is not None):
                if cutlass.const_expr(
                    not self.is_rht or rht_k_signs is None or rht_v_signs is None
                ):
                    raise ValueError("minimax_kv_pack RHT i4mr requires both k_signs and v_signs")
                if cutlass.const_expr(live_rows_ptr is not None):
                    raise ValueError("minimax_kv_pack RHT i4mr requires live_rows=False")
                if rows > Int32(0):
                    self.bms_kernel(
                        k, v, slots, key_cache, value_cache,
                        staging, staging_slots, launch_rows,
                        staging_slot_stride, launch_rows_stride,
                        rht_k_signs=rht_k_signs, rht_v_signs=rht_v_signs,
                    ).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
            elif rows > Int32(0):
                if cutlass.const_expr(live_rows_ptr is None):
                    self.bms_kernel(
                        k, v, slots, key_cache, value_cache,
                        staging, staging_slots, launch_rows,
                        staging_slot_stride, launch_rows_stride,
                    ).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
                else:
                    self.bms_kernel(
                        k, v, slots, key_cache, value_cache,
                        staging, staging_slots, launch_rows,
                        staging_slot_stride, launch_rows_stride,
                        rows, live_rows_ptr,
                    ).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
        else:
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(k, v, slots, key_cache, value_cache).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
            else:
                self.kernel(k, v, slots, key_cache, value_cache, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                 key_cache: cute.Pointer, value_cache: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.kernel(k, v, slots, key_cache, value_cache).launch(
            grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
               key_cache: cute.Pointer, value_cache: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        lane = cute.arch.thread_idx()[0]
        slot = Int64(_view(slots)[Int64(row)])
        if slot >= Int64(0):
            self.k_plane.pack_row(k, key_cache, row, head, lane, slot)
            self.v_plane.pack_row(v, value_cache, row, head, lane, slot)

    @cute.kernel
    def bms_kernel(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                   key_cache: cute.Pointer, value_cache: cute.Pointer,
                   staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                   staging_slot_stride: Int64, launch_rows_stride: Int64,
                   rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None,
                   rht_k_signs: cute.Pointer | None = None, rht_v_signs: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        slot = Int64(_view(slots)[Int64(row)])
        if slot >= Int64(0):
            page_id = slot // Int64(KV_BMS_SEAL_ROWS)
            in_page = slot - page_id * Int64(KV_BMS_SEAL_ROWS)
            k_page_base = Int64(key_cache.toint()) + page_id * Int64(self.k_page_layout.page_stride_bytes)
            k_rec = k_page_base + in_page * Int64(self.k_layout.record_bytes)
            v_page_base = Int64(value_cache.toint()) + page_id * Int64(self.v_page_layout.page_stride_bytes)
            v_rec = v_page_base + in_page * Int64(self.v_layout.record_bytes)
            base = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(128)
            k_src = _view(k)
            v_src = _view(v)
            k_vals = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
            v_vals = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
            for item in cutlass.range_constexpr(4):
                idx = base + Int64(lane) + Int64(item * 32)
                k_vals[item] = Float32(k_src[idx])
                v_vals[item] = Float32(v_src[idx])
            if cutlass.const_expr(rht_k_signs is not None):
                rht_bms_head_strided32(k_vals, Int64(rht_k_signs.toint()), lane, 128, False)
                for item in cutlass.range_constexpr(4):
                    k_vals[item] = _bf16(k_vals[item])
            if cutlass.const_expr(rht_v_signs is not None):
                rht_bms_head_strided32(v_vals, Int64(rht_v_signs.toint()), lane, 128, False)
                for item in cutlass.range_constexpr(4):
                    v_vals[item] = _bf16(v_vals[item])
            store_bms_open_head_strided32(k_vals, k_rec, Int32(head), lane, self.k_layout, True)
            store_bms_open_head_strided32(v_vals, v_rec, Int32(head), lane, self.v_layout, True)
            if head == Int32(0):
                zero_record_pad(k_rec, lane, self.k_layout)
                zero_record_pad(v_rec, lane, self.v_layout)
                if in_page == Int64(0):
                    if cutlass.const_expr(self.k_is_bms):
                        zero_bms_page_headers(
                            k_page_base,
                            self.k_page_layout.headers_offset,
                            self.k_page_layout.headers_per_page * self.k_page_layout.header_bytes,
                            lane,
                            32,
                        )
                    if cutlass.const_expr(self.v_is_bms):
                        zero_bms_page_headers(
                            v_page_base,
                            self.v_page_layout.headers_offset,
                            self.v_page_layout.headers_per_page * self.v_page_layout.header_bytes,
                            lane,
                            32,
                        )
            stage_slot = Int64(_view(staging_slots)[Int64(row)])
            stage_valid = stage_slot >= Int64(0)
            stage_row = (
                Int64(staging.toint())
                + stage_slot * (staging_slot_stride * Int64(2))
                + in_page * Int64(self.stage_row_bytes)
            )
            launch_valid = launch_rows_stride > Int64(0)
            launch_row = Int64(launch_rows.toint()) + Int64(row) * (launch_rows_stride * Int64(2))
            if cutlass.const_expr(self.k_is_bms):
                if stage_valid:
                    dst_sk = cute.make_tensor(
                        cute.make_ptr(BFloat16, stage_row + Int64(head) * Int64(128 * 2),
                                      cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((128,)),
                    )
                    for item in cutlass.range_constexpr(4):
                        dst_sk[lane + Int32(item * 32)] = BFloat16(k_vals[item])
                if launch_valid:
                    dst_lk = cute.make_tensor(
                        cute.make_ptr(BFloat16, launch_row + Int64(head) * Int64(128 * 2),
                                      cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((128,)),
                    )
                    for item in cutlass.range_constexpr(4):
                        dst_lk[lane + Int32(item * 32)] = BFloat16(k_vals[item])
            if cutlass.const_expr(self.v_is_bms):
                if stage_valid:
                    dst_sv = cute.make_tensor(
                        cute.make_ptr(BFloat16,
                                      stage_row + Int64(self.k_stage_bytes) + Int64(head) * Int64(128 * 2),
                                      cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((128,)),
                    )
                    for item in cutlass.range_constexpr(4):
                        dst_sv[lane + Int32(item * 32)] = BFloat16(v_vals[item])
                if launch_valid:
                    dst_lv = cute.make_tensor(
                        cute.make_ptr(BFloat16,
                                      launch_row + Int64(self.k_stage_bytes) + Int64(head) * Int64(128 * 2),
                                      cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((128,)),
                    )
                    for item in cutlass.range_constexpr(4):
                        dst_lv[lane + Int32(item * 32)] = BFloat16(v_vals[item])


class _KvPackLive:
    def __init__(self, inner: _KvPack):
        self.inner = inner

    @cute.jit
    def __call__(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                 key_cache: cute.Pointer, value_cache: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(k, v, slots, key_cache, value_cache, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _KvPackBms:
    def __init__(self, inner: _KvPack):
        self.inner = inner

    @cute.jit
    def __call__(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                 key_cache: cute.Pointer, value_cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(
            k, v, slots, key_cache, value_cache, rows, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


class _KvPackBmsRht:
    def __init__(self, inner: _KvPack):
        self.inner = inner

    @cute.jit
    def __call__(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                 key_cache: cute.Pointer, value_cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 k_signs: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(
            k, v, slots, key_cache, value_cache, rows, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
            rht_k_signs=k_signs, rht_v_signs=v_signs,
        )


class _KvPackBmsLive:
    def __init__(self, inner: _KvPack):
        self.inner = inner

    @cute.jit
    def __call__(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                 key_cache: cute.Pointer, value_cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner._launch(
            k, v, slots, key_cache, value_cache, rows, stream,
            live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
            launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
            launch_rows_stride=launch_rows_stride,
        )


def compile_minimax_norm_aot(*, live_rows: bool = False):
    """FP32 residual to BF16 Gemma norm, with the shared seven-pointer ABI."""
    _validate_live_rows(live_rows)
    # Same program name, operand records and geometry dict the shared AffineNorm
    # exported: the engine validates the manifest's pointers and reads heads,
    # bias and rotary alongside width, epsilon, zero_centered and subtract_mean.
    # Version 2 keeps this block-per-row kernel off the old scalar kernel's
    # compile identity, which pairs the identical key tuple with version 1.
    inner = _ResidualNorm(width=6144, eps=1e-6)
    launch = _ResidualNormLive(inner) if live_rows else inner
    operands = (
        Operand("x", torch.float32, "[rows,1,6144]"),
        Operand("weight", torch.bfloat16, "[6144]"),
        Operand("bias", torch.bfloat16, "[6144] (ignored unless bias)"),
        Operand("cos", torch.bfloat16, "[positions,0] (ignored unless rotary)"),
        Operand("sin", torch.bfloat16, "[positions,0] (ignored unless rotary)"),
        Operand("positions", torch.int64, "[rows] (ignored unless rotary)"),
        Operand("out", torch.bfloat16, "[rows,1,6144]", "out"),
    )
    if live_rows:
        operands = with_live_rows(operands, True)
    return compile_program(launch, name="affine_norm",
        operands=operands,
        scalars=(Scalar("rows"),),
        key=(6144, 1, 1e-6, True, False, False, 0, torch.float32, torch.bfloat16)
            + (("live_rows",) if live_rows else ()),
        version=2,
        geometry=dict(width=6144, heads=1, eps=1e-6, zero_centered=True,
                      subtract_mean=False, bias=False, rotary=0,
                      **({"live_rows": True} if live_rows else {})))


def compile_minimax_router_scores_aot(*, live_rows: bool = False):
    """Retain the checkpoint's FP32 router weights and FP32 logits."""
    _validate_live_rows(live_rows)
    inner = _RouterScores()
    launch = _RouterScoresLive(inner) if live_rows else inner
    operands = (
        Operand("x", torch.bfloat16, "[rows,6144]"),
        Operand("weight", torch.float32, "[128,6144]"),
        Operand("logits", torch.float32, "[rows,128]", "out"),
    )
    if live_rows:
        operands = with_live_rows(operands, True)
    return compile_program(launch, name="minimax_router_scores", operands=operands,
        scalars=(Scalar("rows"),), key=("live_rows",) if live_rows else (),
        geometry=dict(hidden=6144, experts=128,
                      **({"live_rows": True} if live_rows else {})))


def _minimax_bms_scalar_validator(channels: int):
    min_slot_stride = KV_BMS_SEAL_ROWS * channels

    def _validate(vals) -> None:
        slot_stride, launch_stride = vals[-2], vals[-1]
        validate_staging_slot_stride(slot_stride, min_stride=min_slot_stride)
        validate_launch_rows_stride(launch_stride, min_channels=channels)

    return _validate


def compile_minimax_kv_pack_aot(*, heads=4, kv_format="fp8", live_rows: bool = False):
    """Write immutable per-token/head scaled, BF16, integer, or Design B BMS records, skipping negative slots.

    For BMS formats (``kv_format in ("i4m", "i8:i4m")``), appends Option (a) ``BmsLaunchRows``
    operands (``staging``, ``staging_slots``, ``launch_rows``) and scalars
    (``staging_slot_stride``, ``launch_rows_stride``). Precondition (I1): a single launch must
    never write two distinct 64-token pages to the same persistent ``staging_slot >= 0`` before
    sealing.
    """
    _validate_live_rows(live_rows)
    if type(heads) is not int or heads not in (2, 4):
        raise ValueError("MiniMax KV pack requires 2 or 4 heads")
    if kv_format == "i8:i4mr":
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not supported in MiniMax KV pack"
        )
    is_rht = kv_format == "i4mr"
    if is_rht and live_rows:
        raise ValueError("rotated BMS KV format 'i4mr' (+RHT_128) requires live_rows=False in MiniMax KV pack")
    # Local import kept for AST-isolated contract tests (test_cuteafd_minimax_attention_contract.py).
    from b12x.attention._shared.gqa_int_cache import GQA_BMS_FORMATS

    inner = _KvPack(heads, kv_format)
    base_fmt = "i4m" if is_rht else kv_format
    legacy = kv_format == "fp8"
    bf16 = kv_format == "bf16"
    is_bms = base_fmt in GQA_BMS_FORMATS
    if legacy:
        record_bytes = value_bytes = (heads * 132 + 15) // 16 * 16
    elif bf16:
        record_bytes = value_bytes = heads * 256
    elif is_bms:
        record_bytes, value_bytes = inner.k_layout.record_bytes, inner.v_layout.record_bytes
    else:
        record_bytes, value_bytes = inner.k_plane.row_bytes, inner.v_plane.row_bytes
    cache_dtype = torch.bfloat16 if bf16 else torch.uint8
    if is_bms:
        key_shape = f"[pages,{inner.k_page_layout.page_stride_bytes}] BMS pages"
        value_shape = f"[pages,{inner.v_page_layout.page_stride_bytes}] BMS pages"
        channels = inner.bms_channels
        if is_rht:
            from b12x.attention._shared.rht128 import RHT_BLOCK, RHT_LAYOUT_VERSION

            launch = _KvPackBmsRht(inner)
        else:
            launch = _KvPackBmsLive(inner) if live_rows else _KvPackBms(inner)
        operands = (
            Operand("k", torch.bfloat16, f"[rows,{heads},128]"),
            Operand("v", torch.bfloat16, f"[rows,{heads},128]"),
            Operand("slots", torch.int64, "[rows] (physical slots; negative skips writes)"),
            Operand("key_cache", cache_dtype, key_shape, "out"),
            Operand("value_cache", cache_dtype, value_shape, "out"),
            Operand("staging", torch.bfloat16, f"[slots,{KV_BMS_SEAL_ROWS},{channels}] (layer open pages)", "out"),
            Operand("staging_slots", torch.int32, "[rows] (staging slot; -1 skips staging)", align=4),
            Operand("launch_rows", torch.bfloat16, f"[rows,{channels}]", "out"),
        )
        if is_rht:
            operands += (
                Operand("k_signs", torch.int32, "[4]", align=4),
                Operand("v_signs", torch.int32, "[4]", align=4),
            )
        if live_rows:
            operands = with_live_rows(operands, True)
        scalars = (
            Scalar("rows"),
            Scalar(
                "staging_slot_stride",
                "int64",
                f"BF16 elements between staging slots (multiple of 8, >= {KV_BMS_SEAL_ROWS * channels} even when staging_slots are -1)",
            ),
            Scalar(
                "launch_rows_stride", "int64",
                f"BF16 elements between launch_rows rows (0 disables writes on decode; exactly {channels} on prefill)",
            ),
        )
        base_key = (
            (heads, kv_format, "bms_sealkv_i4_v2_launch_rows", RHT_LAYOUT_VERSION)
            if is_rht
            else (heads, kv_format, "bms_sealkv_i4_v2_launch_rows")
        )
        geometry = dict(
            heads=heads,
            head_dim=128,
            page_rows=KV_BMS_SEAL_ROWS,
            kv_format=kv_format,
            record_bytes=record_bytes,
            value_record_bytes=value_bytes,
            key_header_bytes=inner.k_page_layout.header_bytes,
            value_header_bytes=inner.v_page_layout.header_bytes,
            key_page_stride_bytes=inner.k_page_layout.page_stride_bytes,
            value_page_stride_bytes=inner.v_page_layout.page_stride_bytes,
            bms_version=KV_BMS_PAGE_VERSION,
            kv_bms_page_version=KV_BMS_PAGE_VERSION,
            staging_channels=channels,
            staging_row_bytes=channels * 2,
            **(
                dict(
                    base_layout=base_fmt,
                    rht_layout_version=RHT_LAYOUT_VERSION,
                    rht_block=RHT_BLOCK,
                )
                if is_rht
                else {}
            ),
            **({"live_rows": True} if live_rows else {}),
        )
        validate_scalars = _minimax_bms_scalar_validator(channels)
    else:
        key_shape = (f"[pages,64,{heads},128]" if bf16 else
                     f"[pages,64,{record_bytes}]" + (" scaled E4M3 records" if legacy else ""))
        value_shape = (f"[pages,64,{heads},128]" if bf16 else
                       f"[pages,64,{value_bytes}]" + (" scaled E4M3 records" if legacy else ""))
        operands = (
            Operand("k", torch.bfloat16, f"[rows,{heads},128]"),
            Operand("v", torch.bfloat16, f"[rows,{heads},128]"),
            Operand("slots", torch.int64, "[rows] (physical slots; negative skips writes)"),
            Operand("key_cache", cache_dtype, key_shape, "out"),
            Operand("value_cache", cache_dtype, value_shape, "out"),
        )
        launch = _KvPackLive(inner) if live_rows else inner
        if live_rows:
            operands = with_live_rows(operands, True)
        scalars = (Scalar("rows"),)
        base_key = ((heads,) if heads != 4 else ()) if legacy else (heads, kv_format)
        geometry = dict(heads=heads, head_dim=128, page_rows=64, record_bytes=record_bytes,
                        **(dict(scale_offset=64 * heads * 128, scale_stride=record_bytes - heads * 128)
                           if legacy else dict(kv_format=kv_format, value_record_bytes=value_bytes)),
                        **({"live_rows": True} if live_rows else {}))
        validate_scalars = None
    return compile_program(
        launch, name="minimax_kv_pack", operands=operands, scalars=scalars,
        key=base_key + (("live_rows",) if live_rows else ()), version=3, geometry=geometry,
        **({"validate_scalars": validate_scalars} if validate_scalars is not None else {}),
    )


def compile_minimax_bms_seal_aot(
    *,
    heads: int = 4,
    kv_format: str = "i4m",
    from_launch_rows: bool = False,
    name: str | None = None,
):
    """Compile a MiniMax-M3 single-plane (``v_dim=0``) BMS page sealer.

    Matches ``minimax[_h2]_bms_seal[_from]_kv_{i4m,i8_i4m}``: each launch seals one 128-dim
    ``i4m`` plane (``geometry["kv_format"] == "i4m"``, ``v_dim == 0``). For ``i4m``, staging
    and ``launch_rows`` hold ``[K | V]`` interleaved rows of ``2 * heads * 128`` BF16 elements
    (V operands offset by ``heads * 128`` BF16 elements); for ``i8:i4m``, rows hold ``[V]`` of
    ``heads * 128`` BF16 elements.
    """
    if type(heads) is not int or heads not in (2, 4):
        raise ValueError("MiniMax BMS sealer requires 2 or 4 KV heads")
    if kv_format in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported in MiniMax BMS sealers"
        )
    if kv_format not in GQA_BMS_FORMATS:
        raise ValueError(f"MiniMax BMS sealer requires one of {GQA_BMS_FORMATS}, got {kv_format!r}")
    plane_channels = heads * 128
    staging_channels = (2 * plane_channels) if kv_format == "i4m" else plane_channels
    prefix = "minimax_h2" if heads == 2 else "minimax"
    suffix = "_kv_" + kv_format.replace(":", "_")
    stem = f"{prefix}_bms_seal_from" if from_launch_rows else f"{prefix}_bms_seal"
    resolved_name = f"{stem}{suffix}" if name is None else name
    compiler = compile_gqa_bms_seal_from_launch_rows_aot if from_launch_rows else compile_gqa_bms_seal_aot
    return compiler(
        kv_heads=heads,
        k_dim=128,
        v_dim=0,
        kv_format="i4m",
        staging_channels=staging_channels,
        name=resolved_name,
    )


def compile_minimax_bms_seal_from_aot(
    *,
    heads: int = 4,
    kv_format: str = "i4m",
    name: str | None = None,
):
    """Compile the MiniMax-M3 ``BmsLaunchRows`` prefill sealer (``minimax[_h2]_bms_seal_from_kv_*``)."""
    return compile_minimax_bms_seal_aot(
        heads=heads, kv_format=kv_format, from_launch_rows=True, name=name
    )


def minimax_bms_seal_programs(*, heads: int = 4) -> dict:
    """Opt-in MiniMax-M3 BMS seal program builders keyed by canonical export name."""
    from functools import partial

    if type(heads) is not int or heads not in (2, 4):
        raise ValueError("MiniMax BMS sealer requires 2 or 4 KV heads")
    prefix = "minimax_h2" if heads == 2 else "minimax"
    out = {}
    for kv_format in ("i4m", "i8:i4m"):
        suffix = "_kv_" + kv_format.replace(":", "_")
        out[f"{prefix}_bms_seal{suffix}"] = partial(
            compile_minimax_bms_seal_aot, heads=heads, kv_format=kv_format, from_launch_rows=False
        )
        out[f"{prefix}_bms_seal_from{suffix}"] = partial(
            compile_minimax_bms_seal_aot, heads=heads, kv_format=kv_format, from_launch_rows=True
        )
    return out
