"""Kimi K3 NoPE MLA with caller-owned BF16 or compact GLM-format records.

Records hold 512 normalized latents (BF16 or grouped E4M3/FP32 scales) and
64 raw BF16 key values. The shared MLA drafter additionally rotates the tail.
The query is absorbed through UK; UV, sigmoid(g_proj(x)) and o_proj follow
full causal dense_mla. Compact storage widens only the current shared-memory
tile to BF16 arithmetic; native FP8 tensor-core attention is not implemented.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from b12x._lib.intrinsics import (
    bfloat2_to_float2_scaled,
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    get_ptr_as_int64,
    ld_global_v2_u32,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
)
import torch

from b12x.attention._shared.kv_int_quant import (
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    canonical_mla_kv_cache,
    finish_mla_int_i4_zps,
    mla_bms_page_layout,
    mla_kv_cache_tag,
    mla_record_layout,
    parse_mla_kv_cache,
    store_mla_int_latent_group64,
    store_mla_rope_and_pad,
)
from b12x.attention._shared.mla.bms import (
    MLA_BMS_CHANNELS,
    MLA_BMS_HEADER_BYTES,
    mla_bms_page_stride,
    zero_mla_bms_headers,
)
from b12x.attention.dense_mla._forward import DenseMlaForwardKernel
from b12x.attention.dense_mla._io import (
    issue_dense_page_gather,
    issue_ds_mla_page_gather_pipelined,
    issue_int_mla_page_gather_pipelined,
)
from b12x.attention.dense_mla._layout import choose_layout, get_shared_storage_cls, make_smem_layout
from b12x.attention.dense_mla._math import exp2_approx, log2_approx, stage_absorbed_query
from b12x.attention.dense_mla._merge import DenseMlaMergeKernel
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import (BatchedBf16Gemm, _bf16, _block_sum, _fp8_scale, _reduction_storage,
                           _rsqrt, _warp_max, glm_projection)
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._qwen4_attention_kernels import Qwen4GateMul
from .mla_bms import (
    mla_bms_seal_inventory,
    mla_bms_writer_geometry,
    mla_bms_writer_operands,
    mla_bms_writer_scalars,
    validate_mla_bms_writer_scalars,
    validate_num_pages,
)


def _wide(n: int, k: int, capacity: int) -> dict:
    """``glm_projection`` kwargs for a measured shape whose program reaches its floor."""
    from b12x.gemm.bf16_gemv._skinny import wide_prefill_min_rows

    floor = wide_prefill_min_rows(n, k, capacity)
    return {"wide": floor is not None, "wide_min_rows": floor}


def _kv_cache_layout(kv_cache: str):
    return parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)


def _k1_record_layout(kv_cache: str):
    lay = _kv_cache_layout(kv_cache)
    if lay.content_fmt == "i4m":
        return mla_record_layout("i4", lay.rope_fmt)
    return lay


def _resolve_bms(g, bms: bool | None) -> bool:
    if bms is not None and not isinstance(bms, bool):
        raise ValueError("bms must be boolean or None")
    is_geom_bms = _kv_cache_layout(g.kv_cache).content_fmt == "i4m"
    if bms is False and is_geom_bms:
        raise ValueError(f"BMS kv_cache {g.kv_cache!r} cannot be compiled with bms=False")
    use_bms = is_geom_bms if bms is None else bool(bms)
    if use_bms:
        if isinstance(g, MlaDraftGeometry):
            raise ValueError("BMS is not supported for MLA block-draft geometries")
        if _kv_cache_layout(g.kv_cache).content_fmt not in ("i4", "i4m"):
            raise ValueError("BMS requires an i4 or i4m target latent")
    return use_bms


def _kv_cache_operand(g, direction: str = "in", *, bms: bool = False):
    if bms or _kv_cache_layout(g.kv_cache).content_fmt == "i4m":
        stride = mla_bms_page_stride(g.page_rows, g.record_bytes)
        return Operand("kv_cache", torch.uint8, f"[pages,{stride}]", direction)
    if g.kv_cache == "bf16":
        return Operand("kv_cache", torch.bfloat16, "[pages,64,576]", direction)
    return Operand("kv_cache", torch.uint8, f"[pages,64,{g.record_bytes}]", direction)


@dataclass(frozen=True)
class KimiMlaGeometry:
    name: str = "kimi_k3_mla"
    hidden: int = 7168
    heads: int = 96
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_dim: int = 128
    qk_rope_dim: int = 64
    v_head_dim: int = 128
    norm_eps: float = 1e-6
    page_rows: int = 64
    kv_cache: str = "bf16"

    def __post_init__(self):
        if self.kv_cache not in ("bf16", "fp8"):
            if isinstance(self.kv_cache, str) and "i4mr" in self.kv_cache:
                raise ValueError(
                    f"rotated BMS KV format {self.kv_cache!r} (+RHT_128) is not supported for MLA"
                )
            from b12x.attention._shared.kv_int_quant import canonical_mla_kv_cache
            try:
                canon = canonical_mla_kv_cache(self.kv_cache, latent_dim=512, rope_dim=64)
            except ValueError as exc:
                raise ValueError(
                    f"Kimi MLA cache must be 'bf16', 'fp8', 'i8[:bf16|i8]', 'i4[:bf16|i8]', or 'i4m[:bf16|i8]'; {exc}"
                ) from exc
            object.__setattr__(self, "kv_cache", canon)
        if self.heads not in (48, 96):
            raise ValueError("Kimi MLA requires 48 or 96 heads")
        if (self.hidden, self.q_lora_rank, self.kv_lora_rank, self.qk_nope_dim,
            self.qk_rope_dim, self.v_head_dim, self.page_rows) != (
                7168, 1536, 512, 128, 64, 128, 64):
            raise ValueError("unsupported Kimi MLA geometry")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0:
            raise ValueError("Kimi rank-norm epsilon must be finite and positive")

    @property
    def qkv_a_width(self):
        return self.q_lora_rank + 576

    @property
    def record_bytes(self):
        return _kv_cache_layout(self.kv_cache).record_bytes

    @property
    def is_bms(self):
        return _kv_cache_layout(self.kv_cache).content_fmt == "i4m"

    @property
    def page_stride_bytes(self):
        if self.is_bms:
            return mla_bms_page_stride(self.page_rows, self.record_bytes)
        return self.page_rows * self.record_bytes

    @property
    def softmax_scale(self):
        return 192 ** -0.5


@dataclass(frozen=True)
class MlaDraftGeometry(KimiMlaGeometry):
    """Checkpoint-native block drafter, distinct from the NoPE target.

    The shared loader supplies the YaRN-adjusted score scale, frequencies and
    rotary magnitude factor as runtime inputs, never inferred here.
    """

    name: str = "mla_block_draft"
    heads: int = 64
    norm_eps: float = 1e-5
    window_size: int | None = None

    def __post_init__(self):
        if self.kv_cache not in ("bf16", "fp8"):
            if isinstance(self.kv_cache, str) and "i4mr" in self.kv_cache:
                raise ValueError(
                    f"rotated BMS KV format {self.kv_cache!r} (+RHT_128) is not supported for MLA"
                )
            from b12x.attention._shared.kv_int_quant import canonical_mla_kv_cache
            try:
                canon = canonical_mla_kv_cache(self.kv_cache, latent_dim=512, rope_dim=64)
            except ValueError as exc:
                raise ValueError(
                    f"MLA draft cache must be 'bf16', 'fp8', 'i8[:bf16|i8]', or 'i4[:bf16|i8]'; {exc}"
                ) from exc
            if _kv_cache_layout(canon).content_fmt == "i4m":
                raise ValueError("MLA block draft does not support BMS KV cache formats")
            object.__setattr__(self, "kv_cache", canon)
        if (self.hidden, self.heads, self.q_lora_rank, self.kv_lora_rank,
            self.qk_nope_dim, self.qk_rope_dim, self.v_head_dim,
            self.page_rows, self.norm_eps) != (
                7168, 64, 1536, 512, 128, 64, 128, 64, 1e-5):
            raise ValueError("unsupported MLA block-draft geometry")
        if self.window_size not in (None, 4096):
            raise ValueError("MLA block draft supports full context or window 4096")


@dataclass(frozen=True)
class CausalMlaDraftGeometry(MlaDraftGeometry):
    """The h96, 1024-window MLA drafter; kernels and interleaved RoPE are shared.

    Keep the noncausal geometry's fields and serialized identity unchanged:
    existing lightseek exports must retain their original ABI and cache keys.
    """

    heads: int = 96
    window_size: int | None = 1024

    @property
    def is_causal(self):
        return True

    def __post_init__(self):
        if self.kv_cache not in ("bf16", "fp8"):
            if isinstance(self.kv_cache, str) and "i4mr" in self.kv_cache:
                raise ValueError(
                    f"rotated BMS KV format {self.kv_cache!r} (+RHT_128) is not supported for MLA"
                )
            from b12x.attention._shared.kv_int_quant import canonical_mla_kv_cache
            try:
                canon = canonical_mla_kv_cache(self.kv_cache, latent_dim=512, rope_dim=64)
            except ValueError as exc:
                raise ValueError(
                    f"MLA draft cache must be 'bf16', 'fp8', 'i8[:bf16|i8]', or 'i4[:bf16|i8]'; {exc}"
                ) from exc
            if _kv_cache_layout(canon).content_fmt == "i4m":
                raise ValueError("MLA block draft does not support BMS KV cache formats")
            object.__setattr__(self, "kv_cache", canon)
        if (self.hidden, self.heads, self.q_lora_rank, self.kv_lora_rank,
            self.qk_nope_dim, self.qk_rope_dim, self.v_head_dim,
            self.page_rows, self.norm_eps, self.window_size) != (
                7168, 96, 1536, 512, 128, 64, 128, 64, 1e-5, 1024):
            raise ValueError("unsupported causal MLA block-draft geometry")


def _align(n):
    return (int(n) + 1023) // 1024 * 1024


@cute.jit
def _offset(n: Int64) -> Int64:
    return (n + Int64(1023)) // Int64(1024) * Int64(1024)


def producer_scratch_bytes(g, rows):
    return _align(rows * g.qkv_a_width * 2) + _align(rows * g.heads * 192 * 2)


def output_scratch_bytes(g, rows):
    return 2 * _align(rows * g.heads * 128 * 2)


def dense_mla_layout(g, rows, *, mode):
    """The one specialization this geometry serves in this mode."""
    return choose_layout(
        mode=mode,
        fp8=False,
        qk_dim=576,
        value_dim=512,
        single_request=True,
        windowed=isinstance(g, MlaDraftGeometry),
        query_rows=rows,
    )


def attention_layout(g, rows, *, max_context, mode):
    if mode not in ("decode", "extend", "verify"):
        raise ValueError("mode must be decode, extend or verify")
    if not 1 <= int(max_context) <= 1048576 or int(rows) <= 0:
        raise ValueError("invalid context or row capacity")
    chunk = dense_mla_layout(g, rows, mode=mode).candidates_per_chunk
    chunks_total = (max_context + chunk - 1) // chunk
    splits = min(16, chunks_total) if mode != "extend" else 1
    chunks = (chunks_total + splits - 1) // splits
    part = _align(rows * g.heads * splits * 512 * 2) if splits > 1 else 0
    lse = _align(rows * g.heads * splits * 4) if splits > 1 else 0
    return dict(num_splits=splits, chunks_per_split=chunks,
                partial_output_bytes=part, partial_lse_bytes=lse,
                scratch_bytes=part + lse)


class _RankNormPack:
    threads = 256

    def __init__(self, g):
        self.g = g
        self.kv_layout = _kv_cache_layout(g.kv_cache)
        self.is_bms = self.kv_layout.content_fmt == "i4m"
        self.page_rows = int(g.page_rows)
        self.record_bytes = self.kv_layout.record_bytes
        if self.is_bms:
            if self.page_rows != KV_BMS_SEAL_ROWS:
                raise ValueError(
                    f"MLA BMS kv_cache {g.kv_cache!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
                    f"got {self.page_rows}"
                )
            self.page_layout = mla_bms_page_layout(self.kv_layout, page_rows=self.page_rows)
            self.page_stride_bytes = self.page_layout.page_stride_bytes
        else:
            self.page_layout = None
            self.page_stride_bytes = self.page_rows * self.record_bytes

    @cute.jit
    def _launch(self, qkv: cute.Pointer, q_norm: cute.Pointer, kv_norm: cute.Pointer,
                slots: cute.Pointer, q_resid: cute.Pointer, cache: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None,
                staging: cute.Pointer | None = None,
                staging_slots: cute.Pointer | None = None,
                launch_rows: cute.Pointer | None = None,
                staging_slot_stride: Int64 | None = None,
                launch_rows_stride: Int64 | None = None):
        if cutlass.const_expr(self.is_bms):
            if rows > Int32(0):
                self.kernel(
                    qkv, q_norm, kv_norm, slots, q_resid, cache, rows, live_rows_ptr,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        elif cutlass.const_expr(live_rows_ptr is None):
            self.kernel(qkv, q_norm, kv_norm, slots, q_resid, cache).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(qkv, q_norm, kv_norm, slots, q_resid, cache, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_norm: cute.Pointer, kv_norm: cute.Pointer,
                 slots: cute.Pointer, q_resid: cute.Pointer, cache: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(qkv, q_norm, kv_norm, slots, q_resid, cache, rows, stream)

    @cute.kernel
    def kernel(self, qkv: cute.Pointer, q_norm: cute.Pointer, kv_norm: cute.Pointer,
               slots: cute.Pointer, q_resid: cute.Pointer, cache: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None,
               staging: cute.Pointer | None = None, staging_slots: cute.Pointer | None = None,
               launch_rows: cute.Pointer | None = None,
               staging_slot_stride: Int64 | None = None,
               launch_rows_stride: Int64 | None = None):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        storage = utils.SmemAllocator().allocate(_reduction_storage(2, 8))
        sums = storage.sums.get_tensor(cute.make_layout((2, 8), stride=(8, 1)))
        q = cute.make_rmem_tensor((6,), Float32)
        kv = cute.make_rmem_tensor((2,), Float32)
        qs, ks = Float32(0), Float32(0)
        for j in cutlass.range_constexpr(6):
            d = Int64(j * 256) + Int64(tid)
            q[j] = Float32(qkv[row * Int64(2112) + d])
            qs += q[j] * q[j]
        for j in cutlass.range_constexpr(2):
            d = Int64(j * 256) + Int64(tid)
            kv[j] = Float32(qkv[row * Int64(2112) + Int64(1536) + d])
            ks += kv[j] * kv[j]
        qi = _rsqrt(_block_sum(qs, sums, Int32(0), 8) / Float32(1536) + Float32(self.g.norm_eps))
        ki = _rsqrt(_block_sum(ks, sums, Int32(1), 8) / Float32(512) + Float32(self.g.norm_eps))
        for j in cutlass.range_constexpr(6):
            d = Int64(j * 256) + Int64(tid)
            q_resid[row * Int64(1536) + d] = (Float32(q_norm[d]) * _bf16(q[j] * qi)).to(BFloat16)
        slot = Int64(slots[row])
        if slot >= Int64(0):
            if cutlass.const_expr(self.kv_layout.content_fmt == "fp8"):
                record = Int64(cache.toint()) + slot * Int64(self.g.record_bytes)
                # Preserve Kimi's rank-norm sum order; only its rounded result
                # is regrouped into GLM's four independent 128-value blocks.
                if tid < Int32(128):
                    normalized = cute.make_rmem_tensor((4,), Float32)
                    local = Float32(0)
                    for j in cutlass.range_constexpr(4):
                        d = Int64(4) * Int64(tid) + Int64(j)
                        value = Float32(qkv[row * Int64(2112) + Int64(1536) + d])
                        normalized[j] = _bf16(Float32(kv_norm[d]) * _bf16(value * ki))
                        local = fmax_f32(local, fabs_f32(normalized[j]))
                    scale = _fp8_scale(_warp_max(local))
                    words = cute.make_ptr(Uint32, record, cute.AddressSpace.gmem, assumed_align=4)
                    words[tid] = cvt_f32x4_to_e4m3x4(
                        div_rn_f32(normalized[0], scale), div_rn_f32(normalized[1], scale),
                        div_rn_f32(normalized[2], scale), div_rn_f32(normalized[3], scale))
                    if tid % Int32(32) == Int32(0):
                        scales = cute.make_ptr(Float32, record + Int64(512), cute.AddressSpace.gmem, assumed_align=4)
                        scales[tid // Int32(32)] = scale
                if tid < Int32(64):
                    tail = cute.make_ptr(BFloat16, record + Int64(528), cute.AddressSpace.gmem, assumed_align=2)
                    tail[tid] = qkv[row * Int64(2112) + Int64(2048) + Int64(tid)]
            elif cutlass.const_expr(self.kv_layout.content_fmt == "bf16"):
                for j in cutlass.range_constexpr(2):
                    d = Int64(j * 256) + Int64(tid)
                    cache[slot * Int64(576) + d] = (Float32(kv_norm[d]) * _bf16(kv[j] * ki)).to(BFloat16)
                if tid < Int32(64):
                    cache[slot * Int64(576) + Int64(512) + Int64(tid)] = qkv[row * Int64(2112) + Int64(2048) + Int64(tid)]
            else:
                if cutlass.const_expr(self.is_bms):
                    page = slot // Int64(self.page_rows)
                    in_page = slot - page * Int64(self.page_rows)
                    page_base = Int64(cache.toint()) + page * Int64(self.page_stride_bytes)
                    record = page_base + in_page * Int64(self.record_bytes)
                else:
                    record = Int64(cache.toint()) + slot * Int64(self.g.record_bytes)
                warp_id = tid // Int32(32)
                lane = tid % Int32(32)
                d0 = warp_id * Int32(64) + lane * Int32(2)
                d1 = d0 + Int32(1)
                v0 = _bf16(Float32(kv_norm[d0]) * _bf16(Float32(qkv[row * Int64(2112) + Int64(1536) + Int64(d0)]) * ki))
                v1 = _bf16(Float32(kv_norm[d1]) * _bf16(Float32(qkv[row * Int64(2112) + Int64(1536) + Int64(d1)]) * ki))
                if cutlass.const_expr(self.is_bms):
                    stage_slot = Int64(staging_slots[row])
                    packed_latent = pack_f32x2_to_bfloat2(v0, v1)
                    if stage_slot >= Int64(0):
                        stage_addr = (
                            Int64(staging.toint())
                            + stage_slot * (staging_slot_stride * Int64(2))
                            + in_page * Int64(MLA_BMS_CHANNELS * 2)
                            + Int64(tid) * Int64(4)
                        )
                        st_global_u32(stage_addr, packed_latent)
                    if launch_rows_stride > Int64(0):
                        launch_addr = (
                            Int64(launch_rows.toint())
                            + row * (launch_rows_stride * Int64(2))
                            + Int64(tid) * Int64(4)
                        )
                        st_global_u32(launch_addr, packed_latent)
                zp_smem = shared_ptr_to_u32(storage.sums.data_ptr())
                if cutlass.const_expr(self.kv_layout.content_fmt in ("i4", "i4m")):
                    cute.arch.sync_threads()
                store_mla_int_latent_group64(
                    record, v0, v1, warp_id, lane, zp_smem, layout=self.kv_layout
                )
                if cutlass.const_expr(self.kv_layout.content_fmt in ("i4", "i4m")):
                    cute.arch.sync_threads()
                    finish_mla_int_i4_zps(record, tid, zp_smem, layout=self.kv_layout)
                if warp_id == Int32(0):
                    r0 = Float32(qkv[row * Int64(2112) + Int64(2048) + Int64(2) * Int64(lane)])
                    r1 = Float32(qkv[row * Int64(2112) + Int64(2048) + Int64(2) * Int64(lane) + Int64(1)])
                    store_mla_rope_and_pad(
                        record, r0, r1, lane, layout=self.kv_layout, strided32=False
                    )
                    if cutlass.const_expr(self.is_bms):
                        if in_page == Int64(0):
                            zero_mla_bms_headers(page_base, self.record_bytes, lane)


class _RankNormPackLive:
    def __init__(self, inner: _RankNormPack):
        self.inner = inner

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_norm: cute.Pointer, kv_norm: cute.Pointer,
                 slots: cute.Pointer, q_resid: cute.Pointer, cache: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(qkv, q_norm, kv_norm, slots, q_resid, cache, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _RankNormPackBms:
    def __init__(self, inner: _RankNormPack):
        self.inner = inner
        self.g = inner.g

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_norm: cute.Pointer, kv_norm: cute.Pointer,
                 slots: cute.Pointer, q_resid: cute.Pointer, cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(qkv, q_norm, kv_norm, slots, q_resid, cache, rows, stream,
                           staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                           staging_slot_stride=staging_slot_stride,
                           launch_rows_stride=launch_rows_stride)


class _RankNormPackBmsLive:
    def __init__(self, inner: _RankNormPack):
        self.inner = inner
        self.g = inner.g

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_norm: cute.Pointer, kv_norm: cute.Pointer,
                 slots: cute.Pointer, q_resid: cute.Pointer, cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner._launch(qkv, q_norm, kv_norm, slots, q_resid, cache, rows, stream,
                           live_rows_ptr=live_rows_ptr, staging=staging,
                           staging_slots=staging_slots, launch_rows=launch_rows,
                           staging_slot_stride=staging_slot_stride,
                           launch_rows_stride=launch_rows_stride)


class _KimiGateMulLive:
    """Live-row-bounded copy of ``Qwen4GateMul``: ``out = bf16(attn * bf16(sigmoid(gate)))``."""

    threads = 256

    def __init__(self, width: int):
        self.width = int(width)
        if self.width % (8 * self.threads):
            raise ValueError("width must be a multiple of 2048")
        self.vectors = self.width // (8 * self.threads)

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer):
        self.kernel(attn, gate, out, rows, live_rows_ptr).launch(
            grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, attn: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
               rows: Int32, live_rows_ptr: cute.Pointer):
        row_i32 = Int32(cute.arch.block_idx()[0])
        if row_i32 >= load_live_rows(rows, live_rows_ptr):
            exit_thread()
        row = Int64(row_i32)
        tidx = Int64(cute.arch.thread_idx()[0])
        a = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
        g = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
        for v in cutlass.range_constexpr(self.vectors):
            offset = row * Int64(self.width * 2) + (Int64(v * self.threads) + tidx) * Int64(16)
            wa = ld_global_v4_u32(Int64(attn.toint()) + offset)
            wg = ld_global_v4_u32(Int64(gate.toint()) + offset)
            for i in cutlass.range_constexpr(4):
                a[2 * i] = _bf16_lo(wa[i])
                a[2 * i + 1] = _bf16_hi(wa[i])
                g[2 * i] = _bf16_lo(wg[i])
                g[2 * i + 1] = _bf16_hi(wg[i])
            for i in cutlass.range_constexpr(8):
                sig = div_rn_f32(Float32(1.0), Float32(1.0) + cute.math.exp(-g[i], fastmath=False))
                a[i] = _bf16(a[i] * _bf16(sig))
            st_global_v4_u32(Int64(out.toint()) + offset, pack_f32x2_to_bfloat2(a[0], a[1]),
                             pack_f32x2_to_bfloat2(a[2], a[3]), pack_f32x2_to_bfloat2(a[4], a[5]),
                             pack_f32x2_to_bfloat2(a[6], a[7]))


class _QueryTail:
    def __init__(self, heads):
        self.heads = heads

    @cute.jit
    def _launch(self, q: cute.Pointer, query: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(q, query).launch(grid=(rows, self.heads, 1), block=(64, 1, 1), stream=stream)
        else:
            self.kernel(q, query, rows, live_rows_ptr).launch(
                grid=(rows, self.heads, 1), block=(64, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, q: cute.Pointer, query: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(q, query, rows, stream)

    @cute.kernel
    def kernel(self, q: cute.Pointer, query: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        d = Int64(cute.arch.thread_idx()[0])
        h = Int64(row) * Int64(self.heads) + Int64(head)
        query[h * Int64(576) + Int64(512) + d] = q[h * Int64(192) + Int64(128) + d]


class _ProducerQkv:
    def __init__(self, g, wide_capacity: int = 0):
        self.qkv = glm_projection(g.qkv_a_width, g.hidden,
                                  **_wide(g.qkv_a_width, g.hidden, wide_capacity))

    @cute.jit
    def _launch(self, x: cute.Pointer, w_qkv_a: cute.Pointer, qkv: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        self.qkv(x, w_qkv_a, qkv, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, w_qkv_a: cute.Pointer, qkv: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, w_qkv_a, qkv, rows, stream)


class _ProducerQkvLive:
    def __init__(self, inner: _ProducerQkv):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_qkv_a: cute.Pointer, qkv: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, w_qkv_a, qkv, rows, stream, live_rows_ptr=live_rows_ptr)


class _ProducerQuery:
    def __init__(self, g, wide_capacity: int = 0):
        self.g = g
        self.q_b = glm_projection(g.heads * 192, g.q_lora_rank,
                                  **_wide(g.heads * 192, g.q_lora_rank, wide_capacity))
        self.uk = BatchedBf16Gemm(n=512, k=128, batch=g.heads, a_row=g.heads * 192,
                                   a_batch=192, o_row=g.heads * 576, o_batch=576)
        self.tail = _QueryTail(g.heads)

    @cute.jit
    def _launch(self, q_resid: cute.Pointer, w_q_b: cute.Pointer, w_uk: cute.Pointer,
                query: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        q = cute.make_ptr(BFloat16, Int64(scratch.toint()) + _offset(Int64(rows) * Int64(self.g.qkv_a_width * 2)),
                          cute.AddressSpace.gmem, assumed_align=16)
        self.q_b(q_resid, w_q_b, q, rows, stream, live_rows_ptr=live_rows_ptr)
        self.uk(q, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
        self.tail._launch(q, query, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q_resid: cute.Pointer, w_q_b: cute.Pointer, w_uk: cute.Pointer,
                 query: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(q_resid, w_q_b, w_uk, query, scratch, rows, stream)


class _ProducerQueryLive:
    def __init__(self, inner: _ProducerQuery):
        self.inner = inner

    @cute.jit
    def __call__(self, q_resid: cute.Pointer, w_q_b: cute.Pointer, w_uk: cute.Pointer,
                 query: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(q_resid, w_q_b, w_uk, query, scratch, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _Producer:
    def __init__(self, g, wide_capacity: int = 0):
        self.g = g
        self.qkv = glm_projection(g.qkv_a_width, g.hidden, **_wide(g.qkv_a_width, g.hidden, wide_capacity))
        self.norm = _RankNormPack(g)
        self.q_b = glm_projection(g.heads * 192, g.q_lora_rank,
                                  **_wide(g.heads * 192, g.q_lora_rank, wide_capacity))
        self.uk = BatchedBf16Gemm(n=512, k=128, batch=g.heads, a_row=g.heads * 192,
                                   a_batch=192, o_row=g.heads * 576, o_batch=576)
        self.tail = _QueryTail(g.heads)

    @cute.jit
    def _launch(self, x: cute.Pointer, kv_slots: cute.Pointer, w_qkv_a: cute.Pointer,
                q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer, w_q_b: cute.Pointer,
                w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                q_resid: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None,
                staging: cute.Pointer | None = None,
                staging_slots: cute.Pointer | None = None,
                launch_rows: cute.Pointer | None = None,
                staging_slot_stride: Int64 | None = None,
                launch_rows_stride: Int64 | None = None):
        if cutlass.const_expr(self.norm.is_bms):
            if rows > Int32(0):
                qkv = cute.recast_ptr(scratch, dtype=BFloat16)
                q = cute.make_ptr(BFloat16, Int64(scratch.toint()) + _offset(Int64(rows) * Int64(self.g.qkv_a_width * 2)),
                                  cute.AddressSpace.gmem, assumed_align=16)
                self.qkv(x, w_qkv_a, qkv, rows, stream, live_rows_ptr=live_rows_ptr)
                self.norm._launch(qkv, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache, rows, stream,
                                  live_rows_ptr=live_rows_ptr, staging=staging,
                                  staging_slots=staging_slots, launch_rows=launch_rows,
                                  staging_slot_stride=staging_slot_stride,
                                  launch_rows_stride=launch_rows_stride)
                self.q_b(q_resid, w_q_b, q, rows, stream, live_rows_ptr=live_rows_ptr)
                self.uk(q, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
                self.tail._launch(q, query, rows, stream, live_rows_ptr=live_rows_ptr)
        else:
            qkv = cute.recast_ptr(scratch, dtype=BFloat16)
            q = cute.make_ptr(BFloat16, Int64(scratch.toint()) + _offset(Int64(rows) * Int64(self.g.qkv_a_width * 2)),
                              cute.AddressSpace.gmem, assumed_align=16)
            self.qkv(x, w_qkv_a, qkv, rows, stream, live_rows_ptr=live_rows_ptr)
            self.norm._launch(qkv, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache, rows, stream,
                              live_rows_ptr=live_rows_ptr)
            self.q_b(q_resid, w_q_b, q, rows, stream, live_rows_ptr=live_rows_ptr)
            self.uk(q, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
            self.tail._launch(q, query, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, kv_slots: cute.Pointer, w_qkv_a: cute.Pointer,
                 q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer, w_q_b: cute.Pointer,
                 w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 q_resid: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(x, kv_slots, w_qkv_a, q_a_norm, kv_a_norm, w_q_b, w_uk,
                     kv_cache, query, q_resid, scratch, rows, stream)


class _ProducerLive:
    def __init__(self, inner: _Producer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, kv_slots: cute.Pointer, w_qkv_a: cute.Pointer,
                 q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer, w_q_b: cute.Pointer,
                 w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 q_resid: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, kv_slots, w_qkv_a, q_a_norm, kv_a_norm, w_q_b, w_uk,
                           kv_cache, query, q_resid, scratch, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _ProducerBms:
    def __init__(self, inner: _Producer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, kv_slots: cute.Pointer, w_qkv_a: cute.Pointer,
                 q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer, w_q_b: cute.Pointer,
                 w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 q_resid: cute.Pointer, scratch: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(x, kv_slots, w_qkv_a, q_a_norm, kv_a_norm, w_q_b, w_uk,
                           kv_cache, query, q_resid, scratch, rows, stream,
                           staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                           staging_slot_stride=staging_slot_stride,
                           launch_rows_stride=launch_rows_stride)


class _ProducerBmsLive:
    def __init__(self, inner: _Producer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, kv_slots: cute.Pointer, w_qkv_a: cute.Pointer,
                 q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer, w_q_b: cute.Pointer,
                 w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 q_resid: cute.Pointer, scratch: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner._launch(x, kv_slots, w_qkv_a, q_a_norm, kv_a_norm, w_q_b, w_uk,
                           kv_cache, query, q_resid, scratch, rows, stream,
                           live_rows_ptr=live_rows_ptr, staging=staging,
                           staging_slots=staging_slots, launch_rows=launch_rows,
                           staging_slot_stride=staging_slot_stride,
                           launch_rows_stride=launch_rows_stride)


class _DraftRotary:
    """Interleaved (GPT-J) rotary-64, matching the MLA checkpoint layout."""

    def __init__(self, g):
        self.heads = g.heads
        self.record_bytes = g.record_bytes
        self.kv_layout = _kv_cache_layout(g.kv_cache)
        self.tail_offset = self.kv_layout.rope_payload_offset

    @cute.jit
    def _launch(self, query: cute.Pointer, cache: cute.Pointer, slots: cute.Pointer,
                positions: cute.Pointer, inv_freq: cute.Pointer, factor: Float32,
                rows: Int32, stream: cuda.CUstream, qkv: cute.Pointer = None,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(self.kv_layout.rope_fmt == "i8"):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel_i8(query, cache, slots, positions, inv_freq, factor, qkv).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
            else:
                self.kernel_i8(query, cache, slots, positions, inv_freq, factor, qkv,
                               rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
        else:
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(query, cache, slots, positions, inv_freq, factor).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
            else:
                self.kernel(query, cache, slots, positions, inv_freq, factor,
                            rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, query: cute.Pointer, cache: cute.Pointer, slots: cute.Pointer,
                 positions: cute.Pointer, inv_freq: cute.Pointer, factor: Float32,
                 rows: Int32, stream: cuda.CUstream, qkv: cute.Pointer = None):
        self._launch(query, cache, slots, positions, inv_freq, factor, rows, stream, qkv=qkv)

    @cute.kernel
    def kernel(self, query: cute.Pointer, cache: cute.Pointer, slots: cute.Pointer,
               positions: cute.Pointer, inv_freq: cute.Pointer, factor: Float32,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        pair = Int64(cute.arch.thread_idx()[0])
        angle = Float32(positions[Int64(row)]) * Float32(inv_freq[pair])
        c = _bf16(cute.math.cos(angle, fastmath=False) * factor)
        s = _bf16(cute.math.sin(angle, fastmath=False) * factor)
        base = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(576) + Int64(512) + pair * Int64(2)
        x, y = Float32(query[base]), Float32(query[base + Int64(1)])
        query[base] = (_bf16(x * c) - _bf16(y * s)).to(BFloat16)
        query[base + Int64(1)] = (_bf16(y * c) + _bf16(x * s)).to(BFloat16)
        slot = Int64(slots[Int64(row)])
        if head == Int32(0) and slot >= Int64(0):
            tail = cute.make_ptr(BFloat16, Int64(cache.toint()) + slot * Int64(self.record_bytes)
                + Int64(self.tail_offset), cute.AddressSpace.gmem, assumed_align=2)
            base = pair * Int64(2)
            x, y = Float32(tail[base]), Float32(tail[base + Int64(1)])
            tail[base] = (_bf16(x * c) - _bf16(y * s)).to(BFloat16)
            tail[base + Int64(1)] = (_bf16(y * c) + _bf16(x * s)).to(BFloat16)

    @cute.kernel
    def kernel_i8(self, query: cute.Pointer, cache: cute.Pointer, slots: cute.Pointer,
                  positions: cute.Pointer, inv_freq: cute.Pointer, factor: Float32, qkv: cute.Pointer,
                  rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        pair = Int64(lane)
        angle = Float32(positions[Int64(row)]) * Float32(inv_freq[pair])
        c = _bf16(cute.math.cos(angle, fastmath=False) * factor)
        s = _bf16(cute.math.sin(angle, fastmath=False) * factor)
        base = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(576) + Int64(512) + pair * Int64(2)
        x, y = Float32(query[base]), Float32(query[base + Int64(1)])
        query[base] = (_bf16(x * c) - _bf16(y * s)).to(BFloat16)
        query[base + Int64(1)] = (_bf16(y * c) + _bf16(x * s)).to(BFloat16)
        slot = Int64(slots[Int64(row)])
        if head == Int32(0) and slot >= Int64(0):
            qkv_base = Int64(row) * Int64(2112) + Int64(2048) + pair * Int64(2)
            kx, ky = Float32(qkv[qkv_base]), Float32(qkv[qkv_base + Int64(1)])
            r0 = _bf16(_bf16(kx * c) - _bf16(ky * s))
            r1 = _bf16(_bf16(ky * c) + _bf16(kx * s))
            record = Int64(cache.toint()) + slot * Int64(self.record_bytes)
            store_mla_rope_and_pad(record, r0, r1, lane, layout=self.kv_layout, strided32=False)


class _DraftProducer:
    def __init__(self, g):
        self.producer = _Producer(g)
        self.rotary = _DraftRotary(g)

    @cute.jit
    def _launch(self, x: cute.Pointer, kv_slots: cute.Pointer, positions: cute.Pointer,
                inv_freq: cute.Pointer, w_qkv_a: cute.Pointer, q_a_norm: cute.Pointer,
                kv_a_norm: cute.Pointer, w_q_b: cute.Pointer, w_uk: cute.Pointer,
                kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                scratch: cute.Pointer, rotary_factor: Float32, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self.producer._launch(x, kv_slots, w_qkv_a, q_a_norm, kv_a_norm, w_q_b, w_uk,
                              kv_cache, query, q_resid, scratch, rows, stream,
                              live_rows_ptr=live_rows_ptr)
        qkv = cute.recast_ptr(scratch, dtype=BFloat16)
        self.rotary._launch(query, kv_cache, kv_slots, positions, inv_freq, rotary_factor,
                            rows, stream, qkv=qkv, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, kv_slots: cute.Pointer, positions: cute.Pointer,
                 inv_freq: cute.Pointer, w_qkv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b: cute.Pointer, w_uk: cute.Pointer,
                 kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, rotary_factor: Float32, rows: Int32, stream: cuda.CUstream):
        self._launch(x, kv_slots, positions, inv_freq, w_qkv_a, q_a_norm, kv_a_norm,
                     w_q_b, w_uk, kv_cache, query, q_resid, scratch, rotary_factor, rows, stream)


class _DraftProducerLive:
    def __init__(self, inner: _DraftProducer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, kv_slots: cute.Pointer, positions: cute.Pointer,
                 inv_freq: cute.Pointer, w_qkv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b: cute.Pointer, w_uk: cute.Pointer,
                 kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rotary_factor: Float32,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, kv_slots, positions, inv_freq, w_qkv_a, q_a_norm, kv_a_norm,
                           w_q_b, w_uk, kv_cache, query, q_resid, scratch, rotary_factor,
                           rows, stream, live_rows_ptr=live_rows_ptr)


class _DraftOutput:
    def __init__(self, g):
        self.uv = BatchedBf16Gemm(n=128, k=512, batch=g.heads, a_row=g.heads * 512,
                                   a_batch=512, o_row=g.heads * 128, o_batch=128)
        self.o = glm_projection(g.hidden, g.heads * 128)

    @cute.jit
    def _launch(self, attn: cute.Pointer, w_uv: cute.Pointer, w_o: cute.Pointer,
                out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        values = cute.recast_ptr(scratch, dtype=BFloat16)
        self.uv(attn, w_uv, values, rows, stream, live_rows_ptr=live_rows_ptr)
        self.o(values, w_o, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, w_o: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(attn, w_uv, w_o, out, scratch, rows, stream)


class _DraftOutputLive:
    def __init__(self, inner: _DraftOutput):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, w_o: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(attn, w_uv, w_o, out, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


class _DraftProducerFp8:
    """Single-copy FP8 matrices; cache records and rank norms stay independent."""

    def __init__(self, g):
        from ._fp8_weights import Fp8Projection
        from ._glm_kernels import BatchedFp8Gemm

        self.g = g
        self.qkv = Fp8Projection(g.qkv_a_width, g.hidden, row_scales=True)
        self.norm = _RankNormPack(g)
        self.q_b = Fp8Projection(g.heads * 192, g.q_lora_rank, row_scales=True)
        self.uk = BatchedFp8Gemm(n=512, k=128, batch=g.heads, a_row=g.heads * 192,
                                a_batch=192, o_row=g.heads * 576, o_batch=576)
        self.tail = _QueryTail(g.heads)
        self.rotary = _DraftRotary(g)

    @cute.jit
    def _launch(self, x: cute.Pointer, kv_slots: cute.Pointer, positions: cute.Pointer,
                inv_freq: cute.Pointer, w_qkv_a: cute.Pointer, s_qkv_a: cute.Pointer,
                q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer, w_q_b: cute.Pointer,
                s_q_b: cute.Pointer, w_uk: cute.Pointer, s_uk: cute.Pointer,
                kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                scratch: cute.Pointer, rotary_factor: Float32, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        qkv = cute.recast_ptr(scratch, dtype=BFloat16)
        q = cute.make_ptr(BFloat16, Int64(scratch.toint()) + _offset(Int64(rows) * Int64(self.g.qkv_a_width * 2)),
                          cute.AddressSpace.gmem, assumed_align=16)
        self.qkv(x, w_qkv_a, s_qkv_a, qkv, rows, Int32(64), Int64(0), stream, live_rows_ptr=live_rows_ptr)
        self.norm._launch(qkv, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache, rows, stream,
                          live_rows_ptr=live_rows_ptr)
        self.q_b(q_resid, w_q_b, s_q_b, q, rows, Int32(64), Int64(0), stream, live_rows_ptr=live_rows_ptr)
        self.uk(q, w_uk, s_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
        self.tail._launch(q, query, rows, stream, live_rows_ptr=live_rows_ptr)
        self.rotary._launch(query, kv_cache, kv_slots, positions, inv_freq, rotary_factor,
                            rows, stream, qkv=qkv, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, kv_slots: cute.Pointer, positions: cute.Pointer,
                 inv_freq: cute.Pointer, w_qkv_a: cute.Pointer, s_qkv_a: cute.Pointer,
                 q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer, w_q_b: cute.Pointer,
                 s_q_b: cute.Pointer, w_uk: cute.Pointer, s_uk: cute.Pointer,
                 kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, rotary_factor: Float32, rows: Int32, stream: cuda.CUstream):
        self._launch(x, kv_slots, positions, inv_freq, w_qkv_a, s_qkv_a, q_a_norm, kv_a_norm,
                     w_q_b, s_q_b, w_uk, s_uk, kv_cache, query, q_resid, scratch, rotary_factor,
                     rows, stream)


class _DraftProducerFp8Live:
    def __init__(self, inner: _DraftProducerFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, kv_slots: cute.Pointer, positions: cute.Pointer,
                 inv_freq: cute.Pointer, w_qkv_a: cute.Pointer, s_qkv_a: cute.Pointer,
                 q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer, w_q_b: cute.Pointer,
                 s_q_b: cute.Pointer, w_uk: cute.Pointer, s_uk: cute.Pointer,
                 kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rotary_factor: Float32,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, kv_slots, positions, inv_freq, w_qkv_a, s_qkv_a, q_a_norm, kv_a_norm,
                           w_q_b, s_q_b, w_uk, s_uk, kv_cache, query, q_resid, scratch, rotary_factor,
                           rows, stream, live_rows_ptr=live_rows_ptr)


class _DraftOutputFp8:
    def __init__(self, g):
        from ._fp8_weights import Fp8Projection
        from ._glm_kernels import BatchedFp8Gemm

        self.g = g
        self.uv = BatchedFp8Gemm(n=128, k=512, batch=g.heads, a_row=g.heads * 512,
                                a_batch=512, o_row=g.heads * 128, o_batch=128)
        self.o = Fp8Projection(g.hidden, g.heads * 128, row_scales=True)

    @cute.jit
    def _launch(self, attn: cute.Pointer, w_uv: cute.Pointer, s_uv: cute.Pointer,
                w_o: cute.Pointer, s_o: cute.Pointer, out: cute.Pointer,
                scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        values = cute.recast_ptr(scratch, dtype=BFloat16)
        self.uv(attn, w_uv, s_uv, values, rows, stream, live_rows_ptr=live_rows_ptr)
        self.o(values, w_o, s_o, out, rows, Int32(64), Int64(0), stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, s_uv: cute.Pointer,
                 w_o: cute.Pointer, s_o: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(attn, w_uv, s_uv, w_o, s_o, out, scratch, rows, stream)


class _DraftOutputFp8Live:
    def __init__(self, inner: _DraftOutputFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, s_uv: cute.Pointer,
                 w_o: cute.Pointer, s_o: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(attn, w_uv, s_uv, w_o, s_o, out, scratch, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _Output:
    def __init__(self, g, wide_capacity: int = 0, *, live_rows: bool = False):
        self.g = g
        self.uv = BatchedBf16Gemm(n=128, k=512, batch=g.heads, a_row=g.heads * 512,
                                   a_batch=512, o_row=g.heads * 128, o_batch=128)
        self.gate_proj = glm_projection(g.heads * 128, g.hidden,
                                        **_wide(g.heads * 128, g.hidden, wide_capacity))
        self.gate_mul = _KimiGateMulLive(g.heads * 128) if live_rows else Qwen4GateMul(g.heads * 128)
        self.o = glm_projection(g.hidden, g.heads * 128, **_wide(g.hidden, g.heads * 128, wide_capacity))

    @cute.jit
    def _launch(self, attn: cute.Pointer, x: cute.Pointer, w_uv: cute.Pointer,
                w_g: cute.Pointer, w_o: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        values = cute.recast_ptr(scratch, dtype=BFloat16)
        gates = cute.make_ptr(BFloat16, Int64(scratch.toint()) + _offset(Int64(rows) * Int64(self.g.heads * 128 * 2)),
                              cute.AddressSpace.gmem, assumed_align=16)
        self.uv(attn, w_uv, values, rows, stream, live_rows_ptr=live_rows_ptr)
        self.gate_proj(x, w_g, gates, rows, stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(live_rows_ptr is None):
            self.gate_mul(values, gates, values, rows, stream)
        else:
            self.gate_mul(values, gates, values, rows, stream, live_rows_ptr)
        self.o(values, w_o, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, attn: cute.Pointer, x: cute.Pointer, w_uv: cute.Pointer,
                 w_g: cute.Pointer, w_o: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(attn, x, w_uv, w_g, w_o, out, scratch, rows, stream)


class _OutputLive:
    def __init__(self, inner: _Output):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, x: cute.Pointer, w_uv: cute.Pointer,
                 w_g: cute.Pointer, w_o: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(attn, x, w_uv, w_g, w_o, out, scratch, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _LiveDenseMlaForwardKernel(DenseMlaForwardKernel):
    """Query-tile-1 live-row-bounded specialization of ``DenseMlaForwardKernel``."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.query_tile != 1:
            raise ValueError("live_rows dense MLA forward requires query_tile == 1")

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
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        kv_scale: cute.Tensor,
        q_scale: cute.Tensor,
        sm_scale_log2: Float32,
        q_stride_row_bytes: Int64,
        q_stride_head_bytes: Int64,
        page_stride_bytes: Int64,
        cache_record_stride_bytes: Int64,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
        active_splits,
        total_rows: Int32,
        row_offset: Int32,
        live_rows_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.live_kernel(
            q_bytes,
            cache_bytes,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            output,
            final_lse,
            partial_output,
            partial_lse,
            kv_scale,
            q_scale,
            sm_scale_log2,
            q_stride_row_bytes,
            q_stride_head_bytes,
            page_stride_bytes,
            cache_record_stride_bytes,
            page_table_stride,
            total_q,
            batch,
            active_splits,
            total_rows,
            row_offset,
            live_rows_ptr,
        ).launch(
            grid=(total_q, self.head_tiles, self.num_splits if self.device_splits else active_splits),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def live_kernel(
        self,
        q_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        kv_scale: cute.Tensor,
        q_scale: cute.Tensor,
        sm_scale_log2: Float32,
        q_stride_row_bytes: Int64,
        q_stride_head_bytes: Int64,
        page_stride_bytes: Int64,
        cache_record_stride_bytes: Int64,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
        active_splits,
        total_rows: Int32,
        row_offset: Int32,
        live_rows_ptr: cute.Pointer,
    ):
        query_tile_index, head_tile, split = cute.arch.block_idx()
        query_tile_index = Int32(query_tile_index)
        head_tile = Int32(head_tile)
        split = Int32(split)
        if row_offset + query_tile_index >= load_live_rows(total_rows, live_rows_ptr):
            exit_thread()
        if cutlass.const_expr(self.device_splits):
            if cutlass.const_expr(self.per_row_splits):
                # The nonchunked Context target binds the vector to this local
                # row order; live masking above precedes any vector read.
                active_splits = Int32(active_splits[query_tile_index])
            else:
                active_splits = Int32(active_splits[0])
            if active_splits < Int32(2) or active_splits > Int32(self.num_splits) or split >= active_splits:
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp = tid >> Int32(5)
        head_base = head_tile * Int32(self.heads_per_tile)

        request = Int32(0)
        query_start = query_tile_index
        if cutlass.const_expr(self.singleton_requests):
            request = query_tile_index
        else:
            lower = Int32(0)
            upper = batch
            while lower + Int32(1) < upper:
                middle = (lower + upper) // Int32(2)
                if query_start >= Int32(cu_seqlens_q[middle]):
                    lower = middle
                else:
                    upper = middle
            request = lower
        if cutlass.const_expr(self.singleton_requests):
            query_begin = request
            query_end = request + Int32(1)
        else:
            query_begin = Int32(cu_seqlens_q[request])
            query_end = Int32(cu_seqlens_q[request + Int32(1)])
        query_length = query_end - query_begin
        if cutlass.const_expr(self.explicit_intervals):
            cache_length = Int32(cache_seqlens[request * Int32(2) + Int32(1)])
        else:
            cache_length = Int32(cache_seqlens[request])

        tile_local_query = query_start - query_begin
        causal_end = cache_length - query_length + tile_local_query + Int32(1)
        if causal_end < Int32(0):
            causal_end = Int32(0)
        if causal_end > cache_length:
            causal_end = cache_length

        first_valid_chunk = Int32(0)
        visible_chunks_end = causal_end
        if cutlass.const_expr(self.window_size is not None):
            visible_chunks_begin = causal_end - Int32(self.window_size)
            if cutlass.const_expr(self.block_window):
                visible_chunks_begin = cache_length - query_length - Int32(self.window_size)
            if visible_chunks_begin < Int32(0):
                visible_chunks_begin = Int32(0)
            first_valid_chunk = visible_chunks_begin // Int32(self.candidates_per_chunk)
        if cutlass.const_expr(self.noncausal_block):
            visible_chunks_end = cache_length
        if cutlass.const_expr(self.explicit_intervals):
            first_valid_chunk = Int32(cache_seqlens[request * Int32(2)]) // Int32(self.candidates_per_chunk)
            visible_chunks_end = cache_length
        valid_chunks = (visible_chunks_end + Int32(self.candidates_per_chunk - 1)) // Int32(self.candidates_per_chunk)
        if cutlass.const_expr(self.dynamic_split_chunks):
            chunks_per_split = (valid_chunks - first_valid_chunk + active_splits - Int32(1)) // active_splits
            split_first_chunk = first_valid_chunk + split * chunks_per_split
            split_last_chunk = split_first_chunk + chunks_per_split
        else:
            split_first_chunk = first_valid_chunk + split * Int32(self.chunks_per_split)
            split_last_chunk = split_first_chunk + Int32(self.chunks_per_split)
        if split_last_chunk > valid_chunks:
            split_last_chunk = valid_chunks
        active_chunks = split_last_chunk - split_first_chunk
        if active_chunks < Int32(0):
            active_chunks = Int32(0)

        if active_chunks == Int32(0):
            entry = tid
            while entry < Int32(self.heads_per_tile):
                if query_start < total_q and head_base + entry < Int32(self.num_heads):
                    if cutlass.const_expr(self.num_splits > 1):
                        if active_splits > Int32(1):
                            partial_lse[query_start, head_base + entry, split] = Float32(-Float32.inf)
                        else:
                            final_lse[query_start, head_base + entry] = Float32(-Float32.inf)
                    else:
                        final_lse[query_start, head_base + entry] = Float32(-Float32.inf)
                entry += Int32(self.block_threads)
            exit_thread()

        smem = utils.SmemAllocator()
        storage = smem.allocate(get_shared_storage_cls(self.layout))
        q_smem_addr = shared_ptr_to_u32(storage.q.data_ptr())
        kv_smem_addr = shared_ptr_to_u32(storage.kv.data_ptr())
        reduce_smem_addr = shared_ptr_to_u32(storage.reduce.data_ptr())
        weight_scale_smem_addr = shared_ptr_to_u32(storage.weight_scale.data_ptr())
        weight_smem_addr = shared_ptr_to_u32(storage.weight.data_ptr())
        mbar_base = storage.mbar.data_ptr()

        if tid == Int32(0):
            for stage in cutlass.range_constexpr(self.kv_stages):
                cute.arch.mbarrier_init(
                    mbar_base + stage,
                    Int32(self.io_threads if self.compact_mla_record else 1),
                )
                cute.arch.mbarrier_init(
                    mbar_base + Int32(self.kv_stages + stage),
                    Int32(1),
                )
        cute.arch.barrier()

        if warp >= Int32(self.math_warps):
            io_warp = warp - Int32(self.math_warps)
            io_lane = lane
            producer_phase = Int32(1)
            producer_index = Int32(0)
            kv_buffer_bytes = Int32(self.candidates_per_chunk * self.layout.record_stride_bytes)
            row_table_offset = Int64(0)
            zero_source = Int64(0)
            if cutlass.const_expr(self.compact_mla_record):
                row_table_offset = request.to(Int64) * page_table_stride
                zero_physical = Int32(page_table[row_table_offset])
                zero_source = get_ptr_as_int64(
                    cache_bytes, zero_physical.to(Int64) * page_stride_bytes
                )
            for local_chunk in cutlass.range(active_chunks, unroll=1):
                chunk = split_first_chunk + Int32(local_chunk)
                token_begin = chunk * Int32(self.candidates_per_chunk)
                buffer = Int32(0)
                if cutlass.const_expr(self.kv_stages > 1):
                    buffer = Int32(local_chunk) % Int32(self.kv_stages)
                if cutlass.const_expr(self.ds_mla_record):
                    issue_ds_mla_page_gather_pipelined(
                        cache_bytes,
                        page_table,
                        kv_smem_addr + buffer * kv_buffer_bytes,
                        mbar_base + Int32(self.kv_stages) + producer_index,
                        producer_phase,
                        mbar_base + buffer,
                        row_table_offset,
                        zero_source,
                        token_begin,
                        cache_length,
                        io_warp,
                        io_lane,
                        page_stride_bytes,
                        cache_record_stride_bytes,
                        page_size=self.page_size,
                        record_stride_bytes=self.layout.record_stride_bytes,
                        candidates_per_chunk=self.candidates_per_chunk,
                        io_warps=self.io_warps,
                    )
                elif cutlass.const_expr(self.int_mla_record):
                    issue_int_mla_page_gather_pipelined(
                        cache_bytes,
                        page_table,
                        kv_smem_addr + buffer * kv_buffer_bytes,
                        mbar_base + Int32(self.kv_stages) + producer_index,
                        producer_phase,
                        mbar_base + buffer,
                        row_table_offset,
                        zero_source,
                        token_begin,
                        cache_length,
                        io_warp,
                        io_lane,
                        page_stride_bytes,
                        cache_record_stride_bytes,
                        page_size=self.page_size,
                        record_stride_bytes=self.layout.record_stride_bytes,
                        candidates_per_chunk=self.candidates_per_chunk,
                        io_warps=self.io_warps,
                        kv_layout=self.kv_record_layout, bms=self.bms,
                    )
                else:
                    cute.arch.mbarrier_wait(
                        mbar_base + Int32(self.kv_stages) + producer_index,
                        phase=producer_phase,
                    )
                    issue_dense_page_gather(
                        cache_bytes,
                        page_table,
                        kv_smem_addr + buffer * kv_buffer_bytes,
                        mbar_base + buffer,
                        request,
                        token_begin,
                        cache_length,
                        io_lane,
                        page_stride_bytes,
                        cache_record_stride_bytes,
                        page_table_stride,
                        page_size=self.page_size,
                        record_bytes=self.layout.record_bytes,
                        record_stride_bytes=self.layout.record_stride_bytes,
                        candidates_per_chunk=self.candidates_per_chunk,
                        io_threads=32,
                    )
                producer_index += Int32(1)
                if producer_index == Int32(self.kv_stages):
                    producer_index = Int32(0)
                    producer_phase ^= Int32(1)
        else:
            stage_absorbed_query(
                q_bytes,
                q_smem_addr,
                query_start,
                head_base,
                total_q,
                tid,
                q_stride_row_bytes,
                q_stride_head_bytes,
                num_heads=self.num_heads,
                query_tile=1,
                heads_per_tile=self.heads_per_tile,
                record_bytes=self.layout.record_bytes,
                record_stride_bytes=self.layout.record_stride_bytes,
                math_threads=self.math_threads,
            )
            local_warp = warp
            local_tid = local_warp * Int32(32) + lane
            query_row = query_start
            query_valid = Int32(1)
            if query_row >= total_q or query_row < query_begin or query_row >= query_end:
                query_valid = Int32(0)
            local_query = query_row - query_begin
            visible_end = cache_length - query_length + local_query + Int32(1)
            if visible_end < Int32(0):
                visible_end = Int32(0)
            if visible_end > cache_length:
                visible_end = cache_length
            visible_begin = Int32(0)
            if cutlass.const_expr(self.window_size is not None):
                visible_begin = visible_end - Int32(self.window_size)
                if cutlass.const_expr(self.block_window):
                    visible_begin = cache_length - query_length - Int32(self.window_size)
                if visible_begin < Int32(0):
                    visible_begin = Int32(0)
            if cutlass.const_expr(self.noncausal_block):
                block_begin = cache_length - query_length
                if visible_begin > block_begin:
                    visible_begin = block_begin
                visible_end = cache_length
            if cutlass.const_expr(self.explicit_intervals):
                visible_begin = Int32(cache_seqlens[request * Int32(2)])
                visible_end = cache_length

            score_scale = sm_scale_log2
            value_scale = Float32(1.0)
            if cutlass.const_expr(self.fp8):
                value_scale = Float32(kv_scale[Int32(0)])
                score_scale = score_scale * value_scale * Float32(q_scale[Int32(0)])

            reduce_max_addr = reduce_smem_addr
            reduce_sum_addr = reduce_smem_addr + Int32(self.math_warps_per_query * self.heads_per_tile * 4)
            self._run_math_group(
                q_smem_addr,
                kv_smem_addr,
                reduce_max_addr,
                reduce_sum_addr,
                weight_scale_smem_addr,
                weight_smem_addr,
                mbar_base,
                active_chunks,
                split_first_chunk,
                visible_begin,
                visible_end,
                query_row,
                head_base,
                split,
                active_splits,
                local_warp,
                lane,
                local_tid,
                query_valid,
                score_scale,
                value_scale,
                output,
                final_lse,
                partial_output,
                partial_lse,
                barrier_id=2,
            )


class _LiveDenseMlaMergeKernel(DenseMlaMergeKernel):
    """Live-row-bounded specialization of ``DenseMlaMergeKernel``."""

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        active_splits: Int32,
        total_rows: Int32,
        row_offset: Int32,
        live_rows_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.live_kernel(
            partial_output,
            partial_lse,
            output,
            final_lse,
            active_splits,
            total_rows,
            row_offset,
            live_rows_ptr,
        ).launch(
            grid=(output.shape[0], output.shape[1], 1),
            block=[128, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def live_kernel(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        active_splits: Int32,
        total_rows: Int32,
        row_offset: Int32,
        live_rows_ptr: cute.Pointer,
    ):
        query, head, _ = cute.arch.block_idx()
        query = Int32(query)
        head = Int32(head)
        if row_offset + query >= load_live_rows(total_rows, live_rows_ptr):
            exit_thread()
        thread, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        thread = Int32(thread)
        warp = thread >> Int32(5)
        dimension = thread * Int32(4)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self._get_shared_storage_cls())
        split_weight = storage.weight.get_tensor(
            cute.make_layout((self.num_splits,), stride=(1,))
        )
        inverse_storage = storage.inverse.get_tensor(
            cute.make_layout((1,), stride=(1,))
        )

        if warp == Int32(0):
            merged_max = Float32(-Float32.inf)
            split = lane
            while split < active_splits:
                part_lse = Float32(partial_lse[query, head, split])
                if part_lse > merged_max:
                    merged_max = part_lse
                split += Int32(32)

            for offset in (16, 8, 4, 2, 1):
                other_max = cute.arch.shuffle_sync_bfly(merged_max, offset=offset)
                if other_max > merged_max:
                    merged_max = other_max

            merged_sum = Float32(0.0)
            split = lane
            while split < active_splits:
                part_lse = Float32(partial_lse[query, head, split])
                weight = Float32(0.0)
                if part_lse != Float32(-Float32.inf):
                    weight = exp2_approx(part_lse - merged_max)
                split_weight[split] = weight
                merged_sum += weight
                split += Int32(32)

            for offset in (16, 8, 4, 2, 1):
                merged_sum += cute.arch.shuffle_sync_bfly(merged_sum, offset=offset)

            if lane == Int32(0):
                inverse = Float32(0.0)
                lse = Float32(-Float32.inf)
                if merged_sum > Float32(0.0):
                    inverse = Float32(1.0) / merged_sum
                    lse = (merged_max + log2_approx(merged_sum)) * Float32(0.6931471805599453)
                inverse_storage[0] = inverse
                final_lse[query, head] = lse

        cute.arch.barrier()

        while dimension < Int32(self.value_dim):
            accumulator = cute.make_rmem_tensor(4, Float32)
            for idx in cutlass.range_constexpr(4):
                accumulator[idx] = Float32(0.0)

            split = Int32(0)
            while split < active_splits:
                weight = Float32(split_weight[split])
                if weight > Float32(0.0):
                    partial_offset = (
                        (Int64(query) * Int64(partial_output.shape[1]) + Int64(head))
                        * Int64(self.num_splits)
                        + Int64(split)
                    ) * Int64(self.value_dim) + Int64(dimension)
                    packed0, packed1 = ld_global_v2_u32(
                        get_ptr_as_int64(partial_output, partial_offset)
                    )
                    value0, value1 = bfloat2_to_float2_scaled(packed0, weight)
                    value2, value3 = bfloat2_to_float2_scaled(packed1, weight)
                    accumulator[0] += value0
                    accumulator[1] += value1
                    accumulator[2] += value2
                    accumulator[3] += value3
                split += Int32(1)

            inverse = Float32(inverse_storage[0])
            output_offset = cute.crd2idx((query, head, dimension), output.layout)
            st_global_v2_u32(
                get_ptr_as_int64(output, output_offset),
                pack_f32x2_to_bfloat2(accumulator[0] * inverse, accumulator[1] * inverse),
                pack_f32x2_to_bfloat2(accumulator[2] * inverse, accumulator[3] * inverse),
            )
            dimension += Int32(128 * 4)


class _Attention:
    def __init__(self, g, rows, max_context, mode, *, page_size=64, singleton_requests=False,
                 live_rows: bool = False, bms: bool = False):
        self.g = g
        self.page_size = int(page_size)
        self.page_stride = (mla_bms_page_stride(self.page_size, g.record_bytes) if bms
                            else self.page_size * g.record_bytes)
        self.layout = attention_layout(g, rows, max_context=max_context, mode=mode)
        self.splits = self.layout["num_splits"]
        # Decode and verify keep one query row per tile; a prefill tile shares
        # one gathered KV window across all of its query rows.
        self.smem = dense_mla_layout(g, rows, mode=mode)
        kv_lay = _k1_record_layout(g.kv_cache) if bms else _kv_cache_layout(g.kv_cache)
        forward_cls = _LiveDenseMlaForwardKernel if live_rows else DenseMlaForwardKernel
        merge_cls = _LiveDenseMlaMergeKernel if live_rows else DenseMlaMergeKernel
        self.forward = forward_cls(layout=self.smem,
            page_size=self.page_size, num_heads=g.heads, num_splits=self.splits,
            chunks_per_split=self.layout["chunks_per_split"],
            query_tile=self.smem.query_tile, fp8=False,
            qk_dim=576, value_dim=512,
            window_size=g.window_size if isinstance(g, MlaDraftGeometry) else None,
            noncausal_block=isinstance(g, MlaDraftGeometry) and not isinstance(g, CausalMlaDraftGeometry),
            ds_mla_record=(kv_lay.content_fmt == "fp8"),
            kv_record_layout=(kv_lay if kv_lay.content_fmt in ("i8", "i4") else None),
            singleton_requests=singleton_requests, bms=bms)
        self.merge = merge_cls(num_splits=self.splits, value_dim=512) if self.splits > 1 else None

    @cute.jit
    def _launch(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                lse: cute.Pointer, scratch: cute.Pointer, rows: Int32, batch: Int32,
                page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self.run_attention(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            attn, lse, scratch, rows, batch, page_table_width, active_splits,
            Float32(self.g.softmax_scale * math.log2(math.e)), stream,
            total_rows=rows, row_offset=Int32(0), live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, rows: Int32, batch: Int32,
                 page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream):
        self.run_attention(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            attn, lse, scratch, rows, batch, page_table_width, active_splits,
            Float32(self.g.softmax_scale * math.log2(math.e)), stream)

    @cute.jit
    def run_attention(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                      cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                      lse: cute.Pointer, scratch: cute.Pointer, rows: Int32, batch: Int32,
                      page_table_width: Int64, active_splits: Int32, score_scale_log2: Float32,
                      stream: cuda.CUstream, total_rows: Int32 | None = None,
                      row_offset: Int32 | None = None,
                      live_rows_ptr: cute.Pointer | None = None):
        g = self.g
        q = cute.make_tensor(cute.recast_ptr(query, dtype=cutlass.Uint8), cute.make_layout((1,)))
        kv = cute.make_tensor(cute.recast_ptr(kv_cache, dtype=cutlass.Uint8), cute.make_layout((1,)))
        table = cute.make_tensor(page_table, cute.make_layout((Int64(batch) * page_table_width,)))
        lengths = cute.make_tensor(cache_seqlens, cute.make_layout((batch,)))
        cu = cute.make_tensor(cu_seqlens_q, cute.make_layout((batch + Int32(1),)))
        out = cute.make_tensor(attn, cute.make_layout((rows, g.heads, 512), stride=(g.heads * 512, 512, 1)))
        lse_out = cute.make_tensor(lse, cute.make_layout((rows, g.heads), stride=(g.heads, 1)))
        if cutlass.const_expr(self.splits > 1):
            po = cute.make_tensor(cute.recast_ptr(scratch, dtype=BFloat16),
                cute.make_layout((rows, g.heads, self.splits, 512), stride=(g.heads * self.splits * 512, self.splits * 512, 512, 1)))
            pl_ptr = cute.make_ptr(Float32, Int64(scratch.toint()) + _offset(Int64(rows) * Int64(g.heads * self.splits * 512 * 2)),
                                   cute.AddressSpace.gmem, assumed_align=16)
            pl = cute.make_tensor(pl_ptr, cute.make_layout((rows, g.heads, self.splits), stride=(g.heads * self.splits, self.splits, 1)))
        else:
            po, pl = out, lse_out
        if cutlass.const_expr(live_rows_ptr is None):
            self.forward(q, kv, table, lengths, cu, out, lse_out, po, pl, lse_out, lse_out,
                score_scale_log2, Int64(g.heads * 576 * 2), Int64(576 * 2),
                Int64(self.page_stride), Int64(g.record_bytes), page_table_width, rows, batch, active_splits, stream)
            if cutlass.const_expr(self.splits > 1):
                if active_splits > Int32(1):
                    self.merge(po, pl, out, lse_out, active_splits, stream)
        else:
            self.forward(q, kv, table, lengths, cu, out, lse_out, po, pl, lse_out, lse_out,
                score_scale_log2, Int64(g.heads * 576 * 2), Int64(576 * 2),
                Int64(self.page_stride), Int64(g.record_bytes), page_table_width,
                rows, batch, active_splits, total_rows, row_offset, live_rows_ptr, stream)
            if cutlass.const_expr(self.splits > 1):
                if active_splits > Int32(1):
                    self.merge(po, pl, out, lse_out, active_splits, total_rows, row_offset,
                               live_rows_ptr, stream)


class _AttentionLive:
    def __init__(self, inner: _Attention):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, batch: Int32, page_table_width: Int64, active_splits: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                           attn, lse, scratch, rows, batch, page_table_width, active_splits,
                           stream, live_rows_ptr=live_rows_ptr)


class _DraftAttention(_Attention):
    @cute.jit
    def _launch(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                lse: cute.Pointer, scratch: cute.Pointer, rows: Int32, batch: Int32,
                page_table_width: Int64, active_splits: Int32, attention_scale: Float32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        self.run_attention(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            attn, lse, scratch, rows, batch, page_table_width, active_splits,
            attention_scale * Float32(math.log2(math.e)), stream,
            total_rows=rows, row_offset=Int32(0), live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, rows: Int32, batch: Int32,
                 page_table_width: Int64, active_splits: Int32, attention_scale: Float32,
                 stream: cuda.CUstream):
        self.run_attention(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            attn, lse, scratch, rows, batch, page_table_width, active_splits,
            attention_scale * Float32(math.log2(math.e)), stream)


class _DraftAttentionLive:
    def __init__(self, inner: _DraftAttention):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, batch: Int32, page_table_width: Int64, active_splits: Int32,
                 attention_scale: Float32, stream: cuda.CUstream):
        self.inner._launch(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                           attn, lse, scratch, rows, batch, page_table_width, active_splits,
                           attention_scale, stream, live_rows_ptr=live_rows_ptr)


def compile_mla_draft_producer_aot(g: MlaDraftGeometry, *, max_rows=64, live_rows: bool = False):
    if not isinstance(g, MlaDraftGeometry):
        raise TypeError("MLA draft requires MlaDraftGeometry")
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("inv_freq", torch.float32, "[32]", align=4),
        Operand("w_qkv_a", torch.bfloat16, f"[{g.qkv_a_width},{g.hidden}]"),
        Operand("q_a_norm", torch.bfloat16, "[1536]"),
        Operand("kv_a_norm", torch.bfloat16, "[512]"),
        Operand("w_q_b", torch.bfloat16, f"[{g.heads * 192},1536]"),
        Operand("w_uk", torch.bfloat16, f"[{g.heads},512,128]"),
        _kv_cache_operand(g, "inout"),
        Operand("query", torch.bfloat16, f"[rows,{g.heads},576]", "out"),
        Operand("q_resid", torch.bfloat16, "[rows,1536]", "out"),
        Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch")), live_rows)
    inner = _DraftProducer(g)
    launch = _DraftProducerLive(inner) if live_rows else inner
    return compile_program(launch, name="mla_draft_producer", operands=operands,
        scalars=(Scalar("rotary_factor", "float32"), Scalar("rows")),
        key=(g, max_rows) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: producer_scratch_bytes(g, rows)},
        geometry={**vars(g), "rotary_style": "interleaved", "rotary_dim": 64,
                  **({"live_rows": True} if live_rows else {})})


def compile_mla_draft_output_aot(g: MlaDraftGeometry, *, max_rows=64, live_rows: bool = False):
    if not isinstance(g, MlaDraftGeometry):
        raise TypeError("MLA draft requires MlaDraftGeometry")
    operands = with_live_rows((
        Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
        Operand("w_uv", torch.bfloat16, f"[{g.heads},128,512]"),
        Operand("w_o", torch.bfloat16, f"[{g.hidden},{g.heads * 128}]"),
        Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out"),
        Operand("scratch", torch.uint8, "[output_scratch_bytes]", "scratch")), live_rows)
    inner = _DraftOutput(g)
    launch = _DraftOutputLive(inner) if live_rows else inner
    return compile_program(launch, name="mla_draft_output", operands=operands,
        scalars=(Scalar("rows"),), key=(g, max_rows) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: _align(rows * g.heads * 128 * 2)},
        geometry={**vars(g), "output_gate": False, **({"live_rows": True} if live_rows else {})})


def compile_mla_draft_producer_fp8_weights_aot(g: MlaDraftGeometry, *, max_rows=64,
                                               live_rows: bool = False):
    """FP8 projection weights with row/K128 scales, batched UK row/K64 scales."""
    if not isinstance(g, MlaDraftGeometry):
        raise TypeError("MLA draft requires MlaDraftGeometry")
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("inv_freq", torch.float32, "[32]", align=4),
        Operand("w_qkv_a", torch.uint8, f"[{g.qkv_a_width},{g.hidden}]"),
        Operand("s_qkv_a", torch.float32, f"[{g.qkv_a_width},{g.hidden // 128}]"),
        Operand("q_a_norm", torch.bfloat16, "[1536]"),
        Operand("kv_a_norm", torch.bfloat16, "[512]"),
        Operand("w_q_b", torch.uint8, f"[{g.heads * 192},1536]"),
        Operand("s_q_b", torch.float32, f"[{g.heads * 192},12]"),
        Operand("w_uk", torch.uint8, f"[{g.heads},512,128]"),
        Operand("s_uk", torch.float32, f"[{g.heads},512,2]"),
        _kv_cache_operand(g, "inout"),
        Operand("query", torch.bfloat16, f"[rows,{g.heads},576]", "out"),
        Operand("q_resid", torch.bfloat16, "[rows,1536]", "out"),
        Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch")), live_rows)
    inner = _DraftProducerFp8(g)
    launch = _DraftProducerFp8Live(inner) if live_rows else inner
    return compile_program(launch, name="mla_draft_producer_fp8_weights", operands=operands,
        scalars=(Scalar("rotary_factor", "float32"), Scalar("rows")),
        key=(g, max_rows, "fp8_weights") + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: producer_scratch_bytes(g, rows)},
        geometry={**vars(g), "rotary_style": "interleaved", "rotary_dim": 64,
                  "weight_dtype": "fp8", "projection_scale_k": 128, "batched_scale_k": 64,
                  **({"live_rows": True} if live_rows else {})})


def compile_mla_draft_output_fp8_weights_aot(g: MlaDraftGeometry, *, max_rows=64,
                                             live_rows: bool = False):
    """FP8 UV/o projections; caller owns all values, scales and BF16 scratch."""
    if not isinstance(g, MlaDraftGeometry):
        raise TypeError("MLA draft requires MlaDraftGeometry")
    operands = with_live_rows((
        Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
        Operand("w_uv", torch.uint8, f"[{g.heads},128,512]"),
        Operand("s_uv", torch.float32, f"[{g.heads},128,8]"),
        Operand("w_o", torch.uint8, f"[{g.hidden},{g.heads * 128}]"),
        Operand("s_o", torch.float32, f"[{g.hidden},{g.heads}]"),
        Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out"),
        Operand("scratch", torch.uint8, "[output_scratch_bytes]", "scratch")), live_rows)
    inner = _DraftOutputFp8(g)
    launch = _DraftOutputFp8Live(inner) if live_rows else inner
    return compile_program(launch, name="mla_draft_output_fp8_weights", operands=operands,
        scalars=(Scalar("rows"),),
        key=(g, max_rows, "fp8_weights") + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: _align(rows * g.heads * 128 * 2)},
        geometry={**vars(g), "output_gate": False, "weight_dtype": "fp8",
                  "projection_scale_k": 128, "batched_scale_k": 64,
                  **({"live_rows": True} if live_rows else {})})


def compile_mla_draft_attention_aot(g: MlaDraftGeometry, *, max_rows=64, max_context=1048576,
                                    live_rows: bool = False):
    if not isinstance(g, MlaDraftGeometry):
        raise TypeError("MLA draft requires MlaDraftGeometry")
    layout = attention_layout(g, max_rows, max_context=max_context, mode="verify")
    operands = with_live_rows((
        Operand("query", torch.bfloat16, f"[rows,{g.heads},576]"),
        _kv_cache_operand(g),
        Operand("page_table", torch.int32, "[batch,page_table_width]", align=4),
        Operand("cache_seqlens", torch.int32, "[batch]", align=4),
        Operand("cu_seqlens_q", torch.int32, "[batch+1]", align=4),
        Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]", "out"),
        Operand("lse", torch.float32, f"[rows,{g.heads}]", "out"),
        Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch")), live_rows)
    inner = _DraftAttention(g, max_rows, max_context, "verify", live_rows=live_rows)
    launch = _DraftAttentionLive(inner) if live_rows else inner
    return compile_program(launch, name="mla_draft_attention",
        operands=operands,
        scalars=(Scalar("rows"), Scalar("batch"), Scalar("page_table_width", "int64"), Scalar("active_splits"),
                 Scalar("attention_scale", "float32")),
        key=(g, max_rows, max_context) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: attention_layout(g, rows, max_context=max_context, mode="verify")["scratch_bytes"]},
        geometry={**vars(g), **layout, "noncausal_block": not isinstance(g, CausalMlaDraftGeometry),
                  "max_context": max_context, **({"live_rows": True} if live_rows else {})})


def compile_kimi_mla_stock_qkv_aot(*, max_rows, live_rows: bool = False):
    """Joint BF16 Q/KV projection, independent of heads and KV record format."""
    g = KimiMlaGeometry()
    operands = with_live_rows((
        Operand("x", torch.bfloat16, "[rows,7168]"),
        Operand("w_qkv_a", torch.bfloat16, "[2112,7168]"),
        Operand("qkv", torch.bfloat16, "[rows,2112]", "out")), live_rows)
    inner = _ProducerQkv(g, max_rows)
    launch = _ProducerQkvLive(inner) if live_rows else inner
    return compile_program(launch, name="kimi_mla_stock_qkv", operands=operands,
        scalars=(Scalar("rows"),), key=(max_rows,) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": 7168, "qkv_width": 2112, "max_rows": max_rows,
                  **({"live_rows": True} if live_rows else {})})


def kimi_mla_packed_rank_norm_cache_operand(g: KimiMlaGeometry) -> Operand:
    """Static F4 packed-writer cache ABI, shared by catalog planning and compilation."""
    from dataclasses import replace
    if type(g) is not KimiMlaGeometry:
        raise ValueError("packed target rank norm requires KimiMlaGeometry (NoPE)")
    return replace(_kv_cache_operand(g, "inout"), name="cache")


def compile_kimi_mla_packed_rank_norm_aot(g=KimiMlaGeometry(), *, max_rows=4096,
                                          live_rows: bool = False):
    """Replicated rank writer over contiguous [q_a|kv_a] BF16 projection rows.

    The packed input is independent of the cache record format. Keep the F4
    operand name ``cache`` while using the canonical Kimi cache dtype/shape.
    For BMS ``kv_cache`` (``i4m:bf16`` / ``i4m:i8``), appends Option (a)
    ``staging`` / ``staging_slots`` / ``launch_rows`` operands and
    ``staging_slot_stride`` / ``launch_rows_stride`` scalars.
    """
    from dataclasses import replace
    g = replace(g, heads=96)
    if type(g) is not KimiMlaGeometry:
        raise ValueError("packed target rank norm requires KimiMlaGeometry (NoPE)")
    inner = _RankNormPack(g)
    is_bms = inner.is_bms
    base_operands = (
        Operand("qkv", torch.bfloat16, "[rows,2112]"),
        Operand("q_norm", torch.bfloat16, "[1536]"),
        Operand("kv_norm", torch.bfloat16, "[512]"),
        Operand("slots", torch.int64, "[rows]", align=8),
        Operand("q_resid", torch.bfloat16, "[rows,1536]", "out"),
        kimi_mla_packed_rank_norm_cache_operand(g),
    )
    if is_bms:
        operands = with_live_rows(base_operands + mla_bms_writer_operands(), live_rows)
        launch = _RankNormPackBmsLive(inner) if live_rows else _RankNormPackBms(inner)
        scalars = (Scalar("rows"),) + mla_bms_writer_scalars()
        validate_scalars = validate_mla_bms_writer_scalars
        bms_geometry = {
            **mla_bms_writer_geometry(inner.kv_layout, inner.page_layout),
            "record_bytes": g.record_bytes,
            "kv_cache_tag": mla_kv_cache_tag(inner.kv_layout),
        }
    else:
        operands = with_live_rows(base_operands, live_rows)
        launch = _RankNormPackLive(inner) if live_rows else inner
        scalars = (Scalar("rows"),)
        validate_scalars = None
        bms_geometry = {}
    return compile_program(launch, name="kimi_mla_packed_rank_norm", operands=operands,
        scalars=scalars,
        key=(g.norm_eps, g.kv_cache, max_rows) + (("live_rows",) if live_rows else ()),
        geometry={"q_lora_rank": 1536, "kv_lora_rank": 512, "page_rows": 64, "qkv_width": 2112,
                  "norm_eps": g.norm_eps, "kv_cache": g.kv_cache, "max_rows": max_rows,
                  **bms_geometry, **({"live_rows": True} if live_rows else {})},
        validate_scalars=validate_scalars)


def compile_kimi_mla_stock_query_aot(*, heads, max_rows, live_rows: bool = False):
    """Query projection/absorb/tail with the original live-row scratch offsets."""
    g = KimiMlaGeometry(heads=heads)
    operands = with_live_rows((
        Operand("q_resid", torch.bfloat16, "[rows,1536]"),
        Operand("w_q_b", torch.bfloat16, f"[{heads * 192},1536]"),
        Operand("w_uk", torch.bfloat16, f"[{heads},512,128]"),
        Operand("query", torch.bfloat16, f"[rows,{heads},576]", "out"),
        Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch")), live_rows)
    inner = _ProducerQuery(g, max_rows)
    launch = _ProducerQueryLive(inner) if live_rows else inner
    return compile_program(launch, name="kimi_mla_stock_query", operands=operands,
        scalars=(Scalar("rows"),), key=(heads, max_rows) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: producer_scratch_bytes(g, rows)},
        geometry={"heads": heads, "q_lora_rank": 1536, "qkv_width": 2112, "query_dim": 576,
                  "max_rows": max_rows, **({"live_rows": True} if live_rows else {})})


def compile_kimi_mla_producer_aot(g=KimiMlaGeometry(), *, max_rows=64, live_rows: bool = False):
    inner = _Producer(g, wide_capacity=max_rows)
    is_bms = inner.norm.is_bms
    base_operands = (
        Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("w_qkv_a", torch.bfloat16, f"[{g.qkv_a_width},{g.hidden}]"),
        Operand("q_a_norm", torch.bfloat16, "[1536]"),
        Operand("kv_a_norm", torch.bfloat16, "[512]"),
        Operand("w_q_b", torch.bfloat16, f"[{g.heads * 192},1536]"),
        Operand("w_uk", torch.bfloat16, f"[{g.heads},512,128]"),
        _kv_cache_operand(g, "inout"),
        Operand("query", torch.bfloat16, f"[rows,{g.heads},576]", "out"),
        Operand("q_resid", torch.bfloat16, "[rows,1536]", "out"),
        Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch"),
    )
    if is_bms:
        operands = with_live_rows(base_operands + mla_bms_writer_operands(), live_rows)
        launch = _ProducerBmsLive(inner) if live_rows else _ProducerBms(inner)
        scalars = (Scalar("rows"),) + mla_bms_writer_scalars()
        validate_scalars = validate_mla_bms_writer_scalars
        bms_geometry = {
            **mla_bms_writer_geometry(inner.norm.kv_layout, inner.norm.page_layout),
            "record_bytes": g.record_bytes,
            "kv_cache_tag": mla_kv_cache_tag(inner.norm.kv_layout),
        }
    else:
        operands = with_live_rows(base_operands, live_rows)
        launch = _ProducerLive(inner) if live_rows else inner
        scalars = (Scalar("rows"),)
        validate_scalars = None
        bms_geometry = {}
    return compile_program(launch, name="kimi_mla_producer", operands=operands,
        scalars=scalars, key=(g, max_rows) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: producer_scratch_bytes(g, rows)},
        geometry={**vars(g), **bms_geometry, **({"live_rows": True} if live_rows else {})},
        validate_scalars=validate_scalars)


def compile_kimi_mla_output_aot(g=KimiMlaGeometry(), *, max_rows=64, live_rows: bool = False):
    operands = with_live_rows((
        Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
        Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("w_uv", torch.bfloat16, f"[{g.heads},128,512]"),
        Operand("w_g", torch.bfloat16, f"[{g.heads * 128},{g.hidden}]"),
        Operand("w_o", torch.bfloat16, f"[{g.hidden},{g.heads * 128}]"),
        Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out"),
        Operand("scratch", torch.uint8, "[output_scratch_bytes]", "scratch")), live_rows)
    inner = _Output(g, wide_capacity=max_rows, live_rows=live_rows)
    launch = _OutputLive(inner) if live_rows else inner
    return compile_program(launch, name="kimi_mla_output", operands=operands,
        scalars=(Scalar("rows"),), key=(g, max_rows) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: output_scratch_bytes(g, rows)},
        geometry={**vars(g), **({"live_rows": True} if live_rows else {})})


def compile_kimi_dense_mla_aot(g=KimiMlaGeometry(), *, max_rows=64, max_context=1048576,
                               mode="decode", live_rows: bool = False, bms: bool | None = None):
    use_bms = _resolve_bms(g, bms)
    bms_key = ("sealkv_i4_v1",) if use_bms else ()
    bms_geometry = (
        {
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "header_bytes": MLA_BMS_HEADER_BYTES,
            "page_stride_bytes": mla_bms_page_stride(64, g.record_bytes),
            "record_bytes": g.record_bytes,
        }
        if use_bms
        else {}
    )
    if live_rows and mode == "extend":
        raise ValueError("live_rows is supported only for decode/verify dense MLA")
    layout = attention_layout(g, max_rows, max_context=max_context, mode=mode)
    smem = dense_mla_layout(g, max_rows, mode=mode)
    operands = with_live_rows((
        Operand("query", torch.bfloat16, f"[rows,{g.heads},576]"),
        _kv_cache_operand(g, bms=use_bms),
        Operand("page_table", torch.int32, "[batch,page_table_width]", align=4),
        Operand("cache_seqlens", torch.int32, "[batch]", align=4),
        Operand("cu_seqlens_q", torch.int32, "[batch+1]", align=4),
        Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]", "out"),
        Operand("lse", torch.float32, f"[rows,{g.heads}]", "out"),
        Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch")), live_rows)
    native_fp8_extend = (g.kv_cache == "fp8" and mode == "extend"
                         and not isinstance(g, MlaDraftGeometry))
    if native_fp8_extend:
        # Compact records on the causal extend route read FP8 natively (no
        # split, no scratch); decode/verify keep the shared widening reader.
        from .kimi_mla_prefill_fp8 import DEFAULT_FP8_PREFILL_TILE, _Fp8PrefillAsDenseMla
        layout = {**layout, "num_splits": 1, "chunks_per_split": layout["num_splits"] * layout["chunks_per_split"],
                  "partial_output_bytes": 0, "partial_lse_bytes": 0, "scratch_bytes": 0}
        return compile_program(_Fp8PrefillAsDenseMla(g, DEFAULT_FP8_PREFILL_TILE), name="kimi_dense_mla",
            operands=operands, scalars=(Scalar("rows"), Scalar("batch"), Scalar("page_table_width", "int64"), Scalar("active_splits")),
            key=(g, max_rows, max_context, mode, "native_fp8_prefill", DEFAULT_FP8_PREFILL_TILE),
            scratch={"scratch": lambda rows: 0},
            geometry={**vars(g), **layout, "mode": mode, "max_context": max_context,
                      "native_fp8_prefill": DEFAULT_FP8_PREFILL_TILE})
    native_int_extend = (_kv_cache_layout(g.kv_cache).content_fmt in ("i8", "i4", "i4m") and mode == "extend"
                         and not isinstance(g, MlaDraftGeometry))
    if native_int_extend:
        # K1 int records on the causal extend route are read natively by the
        # four-query tile (no split, no scratch); decode/verify keep the
        # shared widening reader.
        from .kimi_mla_prefill_int import DEFAULT_INT_PREFILL_TILE, _IntPrefillAsDenseMla
        layout = {**layout, "num_splits": 1, "chunks_per_split": layout["num_splits"] * layout["chunks_per_split"],
                  "partial_output_bytes": 0, "partial_lse_bytes": 0, "scratch_bytes": 0}
        kv_tag = mla_kv_cache_tag(_kv_cache_layout(g.kv_cache))
        return compile_program(_IntPrefillAsDenseMla(g, bms=use_bms), name="kimi_dense_mla",
            operands=operands, scalars=(Scalar("rows"), Scalar("batch"), Scalar("page_table_width", "int64"), Scalar("active_splits")),
            key=(g, max_rows, max_context, mode, "native_int_prefill", DEFAULT_INT_PREFILL_TILE, kv_tag) + bms_key,
            scratch={"scratch": lambda rows: 0},
            geometry={**vars(g), **layout, "mode": mode, "max_context": max_context,
                      "native_int_prefill": DEFAULT_INT_PREFILL_TILE, **bms_geometry})
    inner = _Attention(g, max_rows, max_context, mode, live_rows=live_rows, bms=use_bms)
    launch = _AttentionLive(inner) if live_rows else inner
    return compile_program(launch, name="kimi_dense_mla",
        operands=operands, scalars=(Scalar("rows"), Scalar("batch"), Scalar("page_table_width", "int64"), Scalar("active_splits")),
        # The tile is part of the compiled kernel, so it has to be part of the
        # program and disk cache key too: mode and context happen to determine
        # it today, and a future planner change must not silently reuse a
        # cubin built for a different tile.
        key=(g, max_rows, max_context, mode, smem.query_tile, smem.fp8,
             smem.kv_stages, smem.heads_per_tile, smem.candidates_per_chunk,
             smem.math_warps_per_query) + (("live_rows",) if live_rows else ()) + bms_key,
        scratch={"scratch": lambda rows: attention_layout(g, rows, max_context=max_context, mode=mode)["scratch_bytes"]},
        geometry={**vars(g), **layout, "mode": mode, "max_context": max_context,
                  **({"live_rows": True} if live_rows else {}), **bms_geometry})


def kimi_context_heads_per_tile(*, rows: int) -> int:
    """Use the scalar-decode head tile for every Context graph width.

    Both t8 and t16 are still compiled, but strict decode/verify parity must
    never select a different arithmetic route because of aggregate row count.
    """
    if rows <= 0:
        raise ValueError("invalid Kimi context row count")
    return 8


def kimi_context_split_plan(*, owned_pages: int, rows: int, sm_count: int) -> int:
    """Choose a launch scalar before capture, never a compilation/cache key."""
    if owned_pages < 0 or rows <= 0 or sm_count <= 0:
        raise ValueError("invalid Kimi context split work/device geometry")
    # Six h8 tiles per row. Fill a device wave, but avoid splitting a short
    # stream into less than eight pages per CTA just to fill idle SMs.
    wave = (sm_count + rows * 6 - 1) // (rows * 6)
    work = (owned_pages + 7) // 8
    traversal = (owned_pages + 63) // 64
    wanted = max(2, min(16, max(wave, traversal), work))
    return next(bucket for bucket in (2, 4, 8, 16) if bucket >= wanted)


DRAFT_CONTEXT_HEAD_TILES = 4
DRAFT_CONTEXT_SPLIT_CAPACITY = 16
DRAFT_CONTEXT_STARVED_SPLIT_CAPACITY = 32
DRAFT_CONTEXT_WIDE_ROW_PAGES = 32
DRAFT_CONTEXT_SHORT_PAGES = 8


def draft_context_split_capacity(*, rows: int, sm_count: int) -> int:
    """Compiled split capacity for a graph row bucket.

    A CTA opts into 96 KB of SMEM, so one CTA lands per SM and a starved row
    bucket cannot use more than one machine wave however it splits. The extra
    splits cost only query reloads plus partial traffic (each split still reads
    its own page slice), so a starved bucket wants as many as it can launch in
    one wave: it compiles the doubled capacity when one full 32-split wave of
    `rows*4` CTA tiles still fits the device's SM count (one and two rows do on
    both 188 and 170 SMs; from two rows on the unstarved waves are past it and
    a second wave of mostly idle CTAs measured 7-33% slower). The scratch for
    the doubled capacity stays small because it scales with rows.
    """
    if rows <= 0 or sm_count <= 0:
        raise ValueError("invalid draft Context row/device geometry")
    if rows * DRAFT_CONTEXT_HEAD_TILES * DRAFT_CONTEXT_STARVED_SPLIT_CAPACITY <= sm_count:
        return DRAFT_CONTEXT_STARVED_SPLIT_CAPACITY
    return DRAFT_CONTEXT_SPLIT_CAPACITY


def draft_context_split_plan(*, owned_pages: int, rows: int, sm_count: int) -> int:
    """Choose the draft partial's launch split scalar before capture.

    Fitted to the 2026-11-06 sweep (fp8 and bf16, 512/2048/4096 owned tokens,
    rows 1-64, private page streams). With one or two rows a split per owned
    page is the best use of the machine and the capacity bounds it; while eight
    splits still fill only one wave of CTA tiles the machine absorbs them and
    they win (three to five rows); beyond that the partial traffic is what
    limits a split, so a long history (more than 32 pages) takes 16 and a short
    one 4; at sixteen rows 16 splits already costs more than it earns except on
    long histories, which take 8 and short ones 2; from 32 rows the row tiles
    fill the device alone and 2 wins. Every threshold here is traffic (owned
    pages) or wave fill derived from the runtime SM count, never a fixed SM
    count.
    """
    if owned_pages < 0 or rows <= 0 or sm_count <= 0:
        raise ValueError("invalid draft context split work/device geometry")
    capacity = draft_context_split_capacity(rows=rows, sm_count=sm_count)
    if rows <= 2:
        wanted = owned_pages
    elif rows * DRAFT_CONTEXT_HEAD_TILES * 8 <= sm_count:
        wanted = 8
    elif rows <= 8:
        wanted = 16 if owned_pages > DRAFT_CONTEXT_WIDE_ROW_PAGES else 4
    elif rows <= 16:
        wanted = 8 if owned_pages > DRAFT_CONTEXT_SHORT_PAGES else 2
    else:
        wanted = 2
    return max(2, min(capacity, wanted))


class _ContextPartialMerge:
    def __init__(self, heads, splits, device_splits=False, per_row_splits=False):
        self.heads, self.splits = heads, splits
        self.device_splits = device_splits
        self.per_row_splits = per_row_splits
        if per_row_splits and (not device_splits or splits != 16):
            raise ValueError("per-row Context merge requires fixed16 device splits")

    @cute.jit
    def _launch(self, partial: cute.Tensor, partial_lse: cute.Tensor,
                out: cute.Pointer, lse: cute.Pointer, rows: Int32,
                active_splits, stream: cuda.CUstream,
                total_rows: Int32 | None = None, row_offset: Int32 | None = None,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(partial, partial_lse, out, lse, active_splits).launch(
                grid=(rows, self.heads, 1), block=(128, 1, 1), stream=stream)
        else:
            self.kernel(partial, partial_lse, out, lse, active_splits,
                        total_rows, row_offset, live_rows_ptr).launch(
                grid=(rows, self.heads, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, partial: cute.Tensor, partial_lse: cute.Tensor,
                 out: cute.Pointer, lse: cute.Pointer, rows: Int32,
                 active_splits, stream: cuda.CUstream):
        self._launch(partial, partial_lse, out, lse, rows, active_splits, stream)

    @cute.kernel
    def kernel(self, partial: cute.Tensor, partial_lse: cute.Tensor,
               out: cute.Pointer, lse: cute.Pointer, active_splits,
               total_rows: Int32 | None = None, row_offset: Int32 | None = None,
               live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if row_offset + Int32(row) >= load_live_rows(total_rows, live_rows_ptr):
                exit_thread()
        if cutlass.const_expr(self.device_splits):
            if cutlass.const_expr(self.per_row_splits):
                active_splits = Int32(active_splits[row])
                # Mirror the forward guard before reading partial LSE/value
                # scratch, which may be poisoned for rejected rows.
                if active_splits < Int32(2) or active_splits > Int32(self.splits):
                    exit_thread()
            else:
                active_splits = Int32(active_splits[0])
        tid = Int32(cute.arch.thread_idx()[0])
        weights = cute.make_rmem_tensor((self.splits,), Float32)
        m = Float32(float("-inf"))
        for s in cutlass.range_constexpr(self.splits):
            weights[s] = Float32(float("-inf"))
            if Int32(s) < active_splits:
                weights[s] = Float32(partial_lse[row, head, s])
            m = cute.math.max(m, weights[s])
        d = Float32(0)
        for s in cutlass.range_constexpr(self.splits):
            w = Float32(0)
            if weights[s] > Float32(float("-inf")):
                w = cute.math.exp2(weights[s] - m, fastmath=True)
            weights[s] = w
            d += w
        inv = Float32(0)
        if d > Float32(0):
            inv = cute.arch.rcp_approx(d)
        for s in cutlass.range_constexpr(self.splits):
            weights[s] *= inv
        for part in cutlass.range_constexpr(4):
            dim = tid + Int32(part * 128)
            value = Float32(0)
            for s in cutlass.range_constexpr(self.splits):
                if weights[s] > Float32(0):
                    value += weights[s] * Float32(partial[row, head, s, dim])
            out[(Int64(row) * Int64(self.heads) + Int64(head)) * Int64(512) + Int64(dim)] = value.to(BFloat16)
        if tid == Int32(0):
            if d > Float32(0):
                m += cute.math.log2(d, fastmath=True)
            lse[Int64(row) * Int64(self.heads) + Int64(head)] = m


class _ContextPartial:
    def __init__(self, g, max_rows, max_context, begin, heads, splits,
                 device_splits=False, heads_per_tile=16, explicit_intervals=False, page_size=64,
                 singleton_requests=False, live_rows: bool = False, bms: bool = False,
                 per_row_splits: bool = False):
        if per_row_splits and (not device_splits or bms or explicit_intervals
                               or page_size != 64 or singleton_requests or splits != 16):
            raise ValueError("per-row splits require the nonchunked non-BMS Context target")
        self.g, self.begin, self.heads, self.splits = g, begin, heads, splits
        self.page_size = int(page_size)
        self.bms = bool(bms)
        self.page_stride = (
            mla_bms_page_stride(self.page_size, g.record_bytes)
            if self.bms
            else self.page_size * g.record_bytes
        )
        self.device_splits = device_splits
        self.smem = make_smem_layout(query_tile=1, fp8=False, heads_per_tile=heads_per_tile)
        chunks = (max_context + self.smem.candidates_per_chunk - 1) // self.smem.candidates_per_chunk
        self.chunks_per_split = (chunks + splits - 1) // splits
        kv_lay = _k1_record_layout(g.kv_cache) if self.bms else _kv_cache_layout(g.kv_cache)
        forward_cls = _LiveDenseMlaForwardKernel if live_rows else DenseMlaForwardKernel
        self.forward = forward_cls(
            layout=self.smem, page_size=self.page_size, num_heads=heads,
            num_splits=splits, chunks_per_split=self.chunks_per_split,
            query_tile=1, fp8=False, qk_dim=576, value_dim=512, window_size=None,
            ds_mla_record=(kv_lay.content_fmt == "fp8"),
            kv_record_layout=(kv_lay if kv_lay.content_fmt in ("i8", "i4") else None),
            dynamic_split_chunks=True, device_splits=device_splits, per_row_splits=per_row_splits,
            explicit_intervals=explicit_intervals, singleton_requests=singleton_requests,
            bms=self.bms)
        self.merge = _ContextPartialMerge(heads, splits, device_splits, per_row_splits)

    def scratch_bytes(self, rows):
        n = int(rows) * self.heads * self.splits
        return _align(n * 512 * 2) + n * 4

    @cute.jit
    def _launch(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                lse: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                page_table_width: Int64, active_splits, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self.run_partial(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                         attn, lse, scratch, rows, page_table_width, active_splits, stream,
                         total_rows=rows, row_offset=Int32(0), live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream):
        self.run_partial(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                         attn, lse, scratch, rows, page_table_width, active_splits, stream)

    @cute.jit
    def run_partial(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                    cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                    lse: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                    page_table_width: Int64, active_splits, stream: cuda.CUstream,
                    total_rows: Int32 | None = None, row_offset: Int32 | None = None,
                    live_rows_ptr: cute.Pointer | None = None):
        g, h, s = self.g, self.heads, self.splits
        q = cute.make_tensor(cute.recast_ptr(query + Int64(self.begin * 576), dtype=cutlass.Uint8),
                             cute.make_layout((1,)))
        kv = cute.make_tensor(cute.recast_ptr(kv_cache, dtype=cutlass.Uint8), cute.make_layout((1,)))
        table = cute.make_tensor(page_table, cute.make_layout((Int64(rows) * page_table_width,)))
        lengths = cute.make_tensor(cache_seqlens, cute.make_layout((rows,)))
        cu = cute.make_tensor(cu_seqlens_q, cute.make_layout((rows + Int32(1),)))
        out = cute.make_tensor(attn, cute.make_layout((rows, h, 512), stride=(h * 512, 512, 1)))
        lo = cute.make_tensor(lse, cute.make_layout((rows, h), stride=(h, 1)))
        po = cute.make_tensor(cute.recast_ptr(scratch, dtype=BFloat16),
            cute.make_layout((rows, h, s, 512), stride=(h * s * 512, s * 512, 512, 1)))
        pl_ptr = cute.make_ptr(Float32,
            Int64(scratch.toint()) + _offset(Int64(rows) * Int64(h * s * 512 * 2)),
            cute.AddressSpace.gmem, assumed_align=16)
        pl = cute.make_tensor(pl_ptr, cute.make_layout((rows, h, s), stride=(h * s, s, 1)))
        page_stride = (
            Int64(self.page_stride)
            if cutlass.const_expr(self.bms)
            else Int64(self.page_size * g.record_bytes)
        )
        # Always take the split-output branch: its LSE is base2. The ordinary
        # dense final/merge ABI emits natural logs and cannot go on this wire.
        if cutlass.const_expr(live_rows_ptr is None):
            self.forward(q, kv, table, lengths, cu, out, lo, po, pl, lo, lo,
                Float32(g.softmax_scale * math.log2(math.e)), Int64(g.heads * 576 * 2), Int64(576 * 2),
                page_stride, Int64(g.record_bytes), page_table_width,
                rows, rows, active_splits, stream)
            self.merge(po, pl, attn, lse, rows, active_splits, stream)
        else:
            self.forward(q, kv, table, lengths, cu, out, lo, po, pl, lo, lo,
                Float32(g.softmax_scale * math.log2(math.e)), Int64(g.heads * 576 * 2), Int64(576 * 2),
                page_stride, Int64(g.record_bytes), page_table_width,
                rows, rows, active_splits, total_rows, row_offset, live_rows_ptr, stream)
            self.merge._launch(po, pl, attn, lse, rows, active_splits, stream,
                               total_rows=total_rows, row_offset=row_offset,
                               live_rows_ptr=live_rows_ptr)


class _ContextPartialLive:
    def __init__(self, inner: _ContextPartial):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, page_table_width: Int64, active_splits: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                           attn, lse, scratch, rows, page_table_width, active_splits,
                           stream, live_rows_ptr=live_rows_ptr)


class _SparseAttentionChunks(_Attention):
    def __init__(self, g, max_rows, row_chunk_size, *, live_rows: bool = False):
        self.row_chunk_size = min(max_rows, row_chunk_size)
        super().__init__(g, self.row_chunk_size, 2048, "decode", page_size=1,
                         singleton_requests=True, live_rows=live_rows)
        self.layout = {**self.layout, "row_chunk_size": self.row_chunk_size}

    @cute.jit
    def _launch(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                lse: cute.Pointer, scratch: cute.Pointer, rows: Int32, batch: Int32,
                page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        for first in cutlass.range(0, rows, self.row_chunk_size):
            count = min(Int32(self.row_chunk_size), rows - first)
            row = Int64(first)
            self.run_attention(query + row * Int64(self.g.heads * 576), kv_cache,
                page_table + row * page_table_width, cache_seqlens + row, cu_seqlens_q,
                attn + row * Int64(self.g.heads * 512), lse + row * Int64(self.g.heads),
                scratch, count, count, page_table_width, active_splits,
                Float32(self.g.softmax_scale * math.log2(math.e)), stream,
                total_rows=rows, row_offset=Int32(first), live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, rows: Int32, batch: Int32,
                 page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream):
        # Each selected-token table is already one independent query request.
        # The singleton variant synthesizes local cu offsets; no metadata copy
        # or different split/MMA/merge reduction is needed between chunks.
        for first in cutlass.range(0, rows, self.row_chunk_size):
            count = min(Int32(self.row_chunk_size), rows - first)
            row = Int64(first)
            self.run_attention(query + row * Int64(self.g.heads * 576), kv_cache,
                page_table + row * page_table_width, cache_seqlens + row, cu_seqlens_q,
                attn + row * Int64(self.g.heads * 512), lse + row * Int64(self.g.heads),
                scratch, count, count, page_table_width, active_splits,
                Float32(self.g.softmax_scale * math.log2(math.e)), stream)


class _SparsePartialChunks(_ContextPartial):
    def __init__(self, g, max_rows, row_chunk_size, head_begin, *, live_rows: bool = False):
        self.row_chunk_size = min(max_rows, row_chunk_size)
        super().__init__(g, self.row_chunk_size, 2048, head_begin, 48, 16,
                         page_size=1, singleton_requests=True, live_rows=live_rows)

    def scratch_bytes(self, rows):
        return super().scratch_bytes(min(int(rows), self.row_chunk_size))

    @cute.jit
    def _launch(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                lse: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        for first in cutlass.range(0, rows, self.row_chunk_size):
            count = min(Int32(self.row_chunk_size), rows - first)
            row = Int64(first)
            self.run_partial(query + row * Int64(self.g.heads * 576), kv_cache,
                page_table + row * page_table_width, cache_seqlens + row, cu_seqlens_q,
                attn + row * Int64(self.heads * 512), lse + row * Int64(self.heads),
                scratch, count, page_table_width, active_splits, stream,
                total_rows=rows, row_offset=Int32(first), live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream):
        for first in cutlass.range(0, rows, self.row_chunk_size):
            count = min(Int32(self.row_chunk_size), rows - first)
            row = Int64(first)
            self.run_partial(query + row * Int64(self.g.heads * 576), kv_cache,
                page_table + row * page_table_width, cache_seqlens + row, cu_seqlens_q,
                attn + row * Int64(self.heads * 512), lse + row * Int64(self.heads),
                scratch, count, page_table_width, active_splits, stream)


class _DraftContextPartial(_ContextPartial):
    def __init__(self, g, max_rows, max_context, begin, heads, splits,
                 device_splits=False, heads_per_tile=16, explicit_intervals=True,
                 live_rows: bool = False):
        self.g, self.begin, self.heads, self.splits = g, begin, heads, splits
        self.device_splits = device_splits
        self.smem = make_smem_layout(
            query_tile=1, fp8=False, heads_per_tile=heads_per_tile,
            candidates_per_chunk=32, kv_stages=2, math_warps_per_query=4)
        chunks = (max_context + self.smem.candidates_per_chunk - 1) // self.smem.candidates_per_chunk
        self.chunks_per_split = (chunks + splits - 1) // splits
        kv_lay = _kv_cache_layout(g.kv_cache)
        forward_cls = _LiveDenseMlaForwardKernel if live_rows else DenseMlaForwardKernel
        self.forward = forward_cls(
            layout=self.smem, page_size=g.page_rows, num_heads=heads,
            num_splits=splits, chunks_per_split=self.chunks_per_split,
            query_tile=1, fp8=False, qk_dim=576, value_dim=512, window_size=None,
            ds_mla_record=(kv_lay.content_fmt == "fp8"),
            kv_record_layout=(kv_lay if kv_lay.content_fmt in ("i8", "i4") else None),
            dynamic_split_chunks=True, device_splits=device_splits,
            explicit_intervals=explicit_intervals)
        self.merge = _ContextPartialMerge(heads, splits, device_splits)

    @cute.jit
    def _launch(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                visible_intervals: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                lse: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                page_table_width: Int64, active_splits: Int32, attention_scale: Float32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        g, h, s = self.g, self.heads, self.splits
        q = cute.make_tensor(cute.recast_ptr(query, dtype=cutlass.Uint8), cute.make_layout((1,)))
        kv = cute.make_tensor(cute.recast_ptr(kv_cache, dtype=cutlass.Uint8), cute.make_layout((1,)))
        table = cute.make_tensor(page_table, cute.make_layout((Int64(rows) * page_table_width,)))
        intervals = cute.make_tensor(visible_intervals, cute.make_layout((Int64(rows) * Int64(2),)))
        cu = cute.make_tensor(cu_seqlens_q, cute.make_layout((rows + Int32(1),)))
        out = cute.make_tensor(attn, cute.make_layout((rows, h, 512), stride=(h * 512, 512, 1)))
        lo = cute.make_tensor(lse, cute.make_layout((rows, h), stride=(h, 1)))
        po = cute.make_tensor(cute.recast_ptr(scratch, dtype=BFloat16),
            cute.make_layout((rows, h, s, 512), stride=(h * s * 512, s * 512, 512, 1)))
        pl_ptr = cute.make_ptr(Float32,
            Int64(scratch.toint()) + _offset(Int64(rows) * Int64(h * s * 512 * 2)),
            cute.AddressSpace.gmem, assumed_align=16)
        pl = cute.make_tensor(pl_ptr, cute.make_layout((rows, h, s), stride=(h * s, s, 1)))
        if cutlass.const_expr(live_rows_ptr is None):
            self.forward(q, kv, table, intervals, cu, out, lo, po, pl, lo, lo,
                attention_scale * Float32(math.log2(math.e)), Int64(g.heads * 576 * 2), Int64(576 * 2),
                Int64(g.page_rows * g.record_bytes), Int64(g.record_bytes), page_table_width,
                rows, rows, active_splits, stream)
            self.merge(po, pl, attn, lse, rows, active_splits, stream)
        else:
            self.forward(q, kv, table, intervals, cu, out, lo, po, pl, lo, lo,
                attention_scale * Float32(math.log2(math.e)), Int64(g.heads * 576 * 2), Int64(576 * 2),
                Int64(g.page_rows * g.record_bytes), Int64(g.record_bytes), page_table_width,
                rows, rows, active_splits, rows, Int32(0), live_rows_ptr, stream)
            self.merge._launch(po, pl, attn, lse, rows, active_splits, stream,
                               total_rows=rows, row_offset=Int32(0),
                               live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 visible_intervals: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 page_table_width: Int64, active_splits: Int32, attention_scale: Float32,
                 stream: cuda.CUstream):
        self._launch(query, kv_cache, page_table, visible_intervals, cu_seqlens_q, attn, lse,
                     scratch, rows, page_table_width, active_splits, attention_scale, stream)


class _DraftContextPartialLive:
    def __init__(self, inner: _DraftContextPartial):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 visible_intervals: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, page_table_width: Int64, active_splits: Int32,
                 attention_scale: Float32, stream: cuda.CUstream):
        self.inner._launch(query, kv_cache, page_table, visible_intervals, cu_seqlens_q,
                           attn, lse, scratch, rows, page_table_width, active_splits,
                           attention_scale, stream, live_rows_ptr=live_rows_ptr)


class _ContextPartialDevice:
    def __init__(self, core):
        self.core = core

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, active_splits: cute.Pointer,
                 rows: Int32, page_table_width: Int64, stream: cuda.CUstream):
        self.core(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse,
                  scratch, rows, page_table_width, active_splits, stream)


class _ContextPartialDeviceLive:
    def __init__(self, core: _ContextPartial):
        self.core = core

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, active_splits: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, page_table_width: Int64,
                 stream: cuda.CUstream):
        self.core._launch(query, kv_cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse,
                          scratch, rows, page_table_width, active_splits, stream,
                          live_rows_ptr=live_rows_ptr)


def compile_kimi_mla_partial_aot(g=KimiMlaGeometry(), *, max_rows=64, max_context=1048576,
                                 head_begin=0, head_count=48, num_splits=16,
                                 device_splits=False, heads_per_tile=16,
                                 live_rows: bool = False, bms: bool | None = None,
                                 per_row_splits: bool = False):
    """Owned-page Kimi decode/verify: normalized BF16 partial and base2 FP32 LSE.

    Query rows retain the full h96 stride; output is compact h48. Each row is
    one already-causal request: cu_seqlens_q must be [0,1,...,rows], lengths
    count only its owner's live tokens, and page_table contains compact local
    physical page IDs. All rows execute in one forward grid plus one merge.
    Empty shards emit zero and -inf without reading poisoned split vectors.
    num_splits is the fixed scratch capacity (16). active_splits is a runtime
    scalar in 2..16, or an i32 [rows] vector with per_row_splits=True.
    Vector entries are derived independently from each row's causal context
    and static device geometry, retained in row order through graph replay.
    This is not the gathered, multi-query-tiled prefill route.
    """
    if type(g) is not KimiMlaGeometry or g.heads != 96:
        raise ValueError("Kimi context partial requires the h96 target geometry")
    use_bms = _resolve_bms(g, bms)
    if per_row_splits and (not device_splits or use_bms):
        raise ValueError("per-row splits require non-BMS Context device splits")
    if not 1 <= max_rows <= 4096 or not 1 <= max_context <= 1048576:
        raise ValueError("invalid planned row or owned-context capacity")
    if head_begin not in (0, 48) or head_count != 48:
        raise ValueError("Kimi context partial requires an aligned h48 range")
    if num_splits != 16:
        raise ValueError("Kimi context partial requires capacity for 16 splits")
    if heads_per_tile not in (8, 16):
        raise ValueError("Kimi context partial requires an 8- or 16-head tile")
    bms_key = ("sealkv_i4_v1",) if use_bms else ()
    bms_geometry = (
        {
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "header_bytes": MLA_BMS_HEADER_BYTES,
            "page_stride_bytes": mla_bms_page_stride(64, g.record_bytes),
            "record_bytes": g.record_bytes,
        }
        if use_bms
        else {}
    )
    launch = _ContextPartial(g, max_rows, max_context, head_begin, head_count, num_splits,
                             device_splits, heads_per_tile, live_rows=live_rows, bms=use_bms,
                             per_row_splits=per_row_splits)
    operands = (
        Operand("query", torch.bfloat16, "[rows,96,576]"),
        _kv_cache_operand(g, bms=use_bms),
        Operand("page_table", torch.int32, "[rows,page_table_width]", align=4),
        Operand("cache_seqlens", torch.int32, "[rows]", align=4),
        Operand("cu_seqlens_q", torch.int32, "[rows+1]", align=4),
        Operand("attn", torch.bfloat16, "[rows,48,512]", "out"),
        Operand("lse", torch.float32, "[rows,48]", "out", align=4),
        Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch"))
    if device_splits:
        operands += (Operand("active_splits", torch.int32, "[rows]" if per_row_splits else "[1]", align=4),)
    operands = with_live_rows(operands, live_rows)
    if live_rows:
        program_launch = _ContextPartialDeviceLive(launch) if device_splits else _ContextPartialLive(launch)
    else:
        program_launch = _ContextPartialDevice(launch) if device_splits else launch
    return compile_program(program_launch,
        name="kimi_mla_partial", operands=operands,
        scalars=(Scalar("rows"), Scalar("page_table_width", "int64"))
            + (() if device_splits else (Scalar("active_splits"),)),
        key=(g, max_rows, max_context, head_begin, head_count, num_splits,
             launch.smem.query_tile, launch.smem.kv_stages, launch.smem.heads_per_tile,
             launch.smem.candidates_per_chunk, launch.smem.math_warps_per_query,
             "base2", device_splits) + (("per_row_splits_v1",) if per_row_splits else ())
             + (("live_rows",) if live_rows else ()) + bms_key,
        scratch={"scratch": launch.scratch_bytes},
        geometry={**vars(g), "head_begin": head_begin, "head_count": head_count,
                  "heads_per_tile": launch.smem.heads_per_tile,
                  "max_rows": max_rows, "max_context": max_context,
                  "num_splits": num_splits, "runtime_splits": True,
                  "device_splits": device_splits, "fixed_split_grid": num_splits if device_splits else 0,
                  "lse_base": 2, **({"per_row_splits": True} if per_row_splits else {}),
                  **({"live_rows": True} if live_rows else {}), **bms_geometry},
        doc=compile_kimi_mla_partial_aot.__doc__)


def compile_mla_draft_partial_aot(g: MlaDraftGeometry, *, max_rows=64, max_context=1048576,
                                  num_splits=16, live_rows: bool = False):
    """Context-owned draft partial with an explicit compact-owner interval per query.

    The caller applies the checkpoint's global full/noncausal/window mask before
    mapping both endpoints into its owned-page stream. Intervals are I32
    [rows,2], 0 <= begin <= end <= owned capacity; cu_seqlens_q is [0,1,...].
    Each row's page table names compact local physical pages. This preserves
    sub-page window boundaries without pretending local lengths are global
    positions. All h64 queries produce normalized BF16 partials and base2 LSE.
    Runtime attention_scale includes the checkpoint's YaRN correction.
    """
    if type(g) is not MlaDraftGeometry:
        raise ValueError("draft Context partial requires h64 MlaDraftGeometry")
    if not 1 <= max_rows <= 4096 or not 1 <= max_context <= 1048576:
        raise ValueError("invalid planned row or owned-context capacity")
    if num_splits not in (DRAFT_CONTEXT_SPLIT_CAPACITY, DRAFT_CONTEXT_STARVED_SPLIT_CAPACITY):
        raise ValueError("draft Context partial requires capacity for 16 or 32 splits")
    launch = _DraftContextPartial(g, max_rows, max_context, 0, g.heads, num_splits,
                                  explicit_intervals=True, live_rows=live_rows)
    operands = with_live_rows((
        Operand("query", torch.bfloat16, "[rows,64,576]"),
        _kv_cache_operand(g),
        Operand("page_table", torch.int32, "[rows,page_table_width]", align=4),
        Operand("visible_intervals", torch.int32, "[rows,2]", align=4),
        Operand("cu_seqlens_q", torch.int32, "[rows+1]", align=4),
        Operand("attn", torch.bfloat16, "[rows,64,512]", "out"),
        Operand("lse", torch.float32, "[rows,64]", "out", align=4),
        Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch")), live_rows)
    program_launch = _DraftContextPartialLive(launch) if live_rows else launch
    return compile_program(program_launch, name="mla_draft_partial", operands=operands,
        scalars=(Scalar("rows"), Scalar("page_table_width", "int64"),
                 Scalar("active_splits"), Scalar("attention_scale", "float32")),
        key=(g, max_rows, max_context, num_splits, launch.smem.kv_stages,
             launch.smem.candidates_per_chunk, "explicit_intervals", "base2")
            + (("live_rows",) if live_rows else ()),
        scratch={"scratch": launch.scratch_bytes},
        geometry={**vars(g), "max_rows": max_rows, "max_context": max_context,
                  "num_splits": num_splits, "runtime_splits": True,
                  "explicit_intervals": True, "runtime_attention_scale": True,
                  "lse_base": 2, **({"live_rows": True} if live_rows else {})},
        doc=compile_mla_draft_partial_aot.__doc__)


class _KimiBmsPageCommit:
    """Full-page BMS commit: copies complete 64-row BMS pages (records + 1088-byte
    headers) from contiguous logical staging back to physical pool pages in Int64.
    """

    def __init__(self, page_bytes: int):
        self.page_bytes = int(page_bytes)
        if self.page_bytes <= 0 or self.page_bytes % 16 != 0:
            raise ValueError("BMS page_bytes must be a positive multiple of 16")

    @cute.jit
    def __call__(self, staging: cute.Pointer, pool: cute.Pointer,
                 logical_pages: cute.Pointer, physical_pages: cute.Pointer,
                 num_pages: Int64, count: Int32, stream: cuda.CUstream):
        if count > Int32(0):
            self.kernel(staging, pool, logical_pages, physical_pages, num_pages).launch(
                grid=(count, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, staging: cute.Pointer, pool: cute.Pointer,
               logical_pages: cute.Pointer, physical_pages: cute.Pointer,
               num_pages: Int64):
        idx = Int64(cute.arch.block_idx()[0])
        src_page = Int64(logical_pages[idx])
        dst_page = Int64(physical_pages[idx])
        if src_page >= Int64(0) and dst_page >= Int64(0) and dst_page < num_pages:
            src = cute.make_ptr(
                cutlass.Uint128,
                Int64(staging.toint()) + src_page * Int64(self.page_bytes),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            dst = cute.make_ptr(
                cutlass.Uint128,
                Int64(pool.toint()) + dst_page * Int64(self.page_bytes),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            i = Int32(cute.arch.thread_idx()[0])
            while i < Int32(self.page_bytes // 16):
                cute.arch.store(dst + Int64(i), cute.arch.load(src + Int64(i), cutlass.Uint128))
                i += Int32(256)


def _validate_kimi_bms_page_commit_scalars(scalars) -> None:
    num_pages, count = scalars
    validate_num_pages(num_pages)
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError(f"count must be an int, got {count!r}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")


def _resolve_kimi_bms_layout(kv_cache: str):
    if isinstance(kv_cache, str) and "i4mr" in kv_cache:
        raise ValueError(
            f"rotated BMS KV format {kv_cache!r} (+RHT_128) is not supported for MLA"
        )
    canon = canonical_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    lay = parse_mla_kv_cache(canon, latent_dim=512, rope_dim=64)
    if lay.content_fmt != "i4m":
        raise ValueError(f"Kimi BMS page helper requires 'i4m[:bf16|i8]', got {kv_cache!r}")
    page_lay = mla_bms_page_layout(lay, page_rows=KV_BMS_SEAL_ROWS)
    return canon, lay, page_lay


def compile_kimi_bms_page_commit_aot(kv_cache: str = "i4m:bf16", *, name: str = "kimi_bms_page_commit"):
    """Commit complete BMS pages (records + 1088-byte headers) from logical staging to pool.

    ABI::

        staging         u8    [pages_logical,page_stride_bytes]   in
        pool            u8    [pages_physical,page_stride_bytes]  inout
        logical_pages   i32   [count]                             in  (<0 skips)
        physical_pages  i32   [count]                             in  (<0 or >=num_pages skips)
        num_pages       int64 pool page count (bounds check: 0 <= physical_page < num_pages)
        count           int32 runtime page count (0 is a safe no-op)
    """
    canon, lay, page_lay = _resolve_kimi_bms_layout(kv_cache)
    page_bytes = page_lay.page_stride_bytes
    operands = (
        Operand("staging", torch.uint8, f"[pages_logical,{page_bytes}]"),
        Operand("pool", torch.uint8, f"[pages_physical,{page_bytes}]", "inout"),
        Operand("logical_pages", torch.int32, "[count]", align=4),
        Operand("physical_pages", torch.int32, "[count]", align=4),
    )
    scalars = (
        Scalar("num_pages", "int64", "pool page count (bounds check: 0 <= physical_page < num_pages)"),
        Scalar("count"),
    )
    return compile_program(
        _KimiBmsPageCommit(page_bytes),
        name=name,
        operands=operands,
        scalars=scalars,
        key=("kimi_bms_page_commit", canon, page_bytes),
        geometry={
            "kv_cache": canon,
            "kv_cache_tag": mla_kv_cache_tag(lay),
            "row_bytes": lay.record_bytes,
            "record_bytes": lay.record_bytes,
            "page_rows": KV_BMS_SEAL_ROWS,
            "header_bytes": page_lay.header_bytes,
            "page_bytes": page_bytes,
            "page_stride_bytes": page_bytes,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
        },
        validate_scalars=_validate_kimi_bms_page_commit_scalars,
        doc=compile_kimi_bms_page_commit_aot.__doc__,
    )


def compile_kimi_bms_page_gather_aot(kv_cache: str = "i4m:bf16"):
    """Full-page BMS gather delegating to ``compile_mla_paged_staging_gather_aot``."""
    from .context_split import compile_mla_paged_staging_gather_aot

    canon, _, _ = _resolve_kimi_bms_layout(kv_cache)
    return compile_mla_paged_staging_gather_aot(
        kv_cache=canon, rope_dim=64, page_rows=KV_BMS_SEAL_ROWS
    )


def kimi_bms_program_inventory(
    *,
    prefix: str = "kimik3",
    include_bms: bool = False,
    decode_rows: int = 64,
    prefill_rows: int = 4096,
    norm_eps: float = 1e-6,
    include_sparse: bool = False,
) -> dict[str, tuple[int, partial]]:
    """Opt-in Kimi K3 / K3.1 BMS export inventory (returns ``{}`` when ``include_bms=False``)."""
    if not include_bms:
        return {}
    from .kimi_split import compile_kimi_mla_rank_norm_aot

    items = mla_bms_seal_inventory(prefix, rope_fmts=("bf16", "i8"), mixed_nope=False, include_bms=True)
    geom_name = "kimi_k31_mla" if include_sparse else "kimi_k3_mla"
    for kv_cache, tag in (("i4m:bf16", "_i4m"), ("i4m:i8", "_i4m_i8")):
        g96 = KimiMlaGeometry(name=geom_name, heads=96, norm_eps=norm_eps, kv_cache=kv_cache)
        g48 = KimiMlaGeometry(name=geom_name, heads=48, norm_eps=norm_eps, kv_cache=kv_cache)
        # Full-page BMS staging gather and commit helpers.
        items[f"{prefix}_paged_staging_gather{tag}"] = (
            prefill_rows,
            partial(compile_kimi_bms_page_gather_aot, kv_cache=kv_cache),
        )
        commit_name = f"{prefix}_bms_page_commit{tag}"
        items[commit_name] = (
            prefill_rows,
            partial(compile_kimi_bms_page_commit_aot, kv_cache=kv_cache, name=commit_name),
        )
        # Rank-norm & fused producer BMS open-page writers (Option (a)).
        items[f"{prefix}_mla_packed_rank_norm{tag}_m{prefill_rows}"] = (
            prefill_rows,
            partial(compile_kimi_mla_packed_rank_norm_aot, g96, max_rows=prefill_rows),
        )
        items[f"{prefix}_mla_packed_rank_norm{tag}_m{prefill_rows}_live"] = (
            prefill_rows,
            partial(compile_kimi_mla_packed_rank_norm_aot, g96, max_rows=prefill_rows, live_rows=True),
        )
        for kv_stride in (576, 640):
            items[f"{prefix}_mla_rank_norm{tag}_kv{kv_stride}_m{prefill_rows}"] = (
                prefill_rows,
                partial(compile_kimi_mla_rank_norm_aot, g96, max_rows=prefill_rows, kv_stride=kv_stride),
            )
            items[f"{prefix}_mla_rank_norm{tag}_kv{kv_stride}_m{prefill_rows}_live"] = (
                prefill_rows,
                partial(
                    compile_kimi_mla_rank_norm_aot,
                    g96,
                    max_rows=prefill_rows,
                    kv_stride=kv_stride,
                    live_rows=True,
                ),
            )
        for g, h_tag in ((g48, ""), (g96, "_h96")):
            items[f"{prefix}_mla_producer{h_tag}{tag}_m{decode_rows}"] = (
                decode_rows,
                partial(compile_kimi_mla_producer_aot, g, max_rows=decode_rows),
            )
            items[f"{prefix}_mla_producer{h_tag}{tag}_m{decode_rows}_live"] = (
                decode_rows,
                partial(compile_kimi_mla_producer_aot, g, max_rows=decode_rows, live_rows=True),
            )
            items[f"{prefix}_mla_producer{h_tag}{tag}_m{prefill_rows}"] = (
                prefill_rows,
                partial(compile_kimi_mla_producer_aot, g, max_rows=prefill_rows),
            )
            # Dense MLA BMS readers (decode, verify, extend).
            for mode in ("decode", "verify"):
                items[f"{prefix}_dense_mla_{mode}{h_tag}{tag}_m{decode_rows}"] = (
                    decode_rows,
                    partial(compile_kimi_dense_mla_aot, g, max_rows=decode_rows, mode=mode),
                )
                items[f"{prefix}_dense_mla_{mode}{h_tag}{tag}_m{decode_rows}_live"] = (
                    decode_rows,
                    partial(compile_kimi_dense_mla_aot, g, max_rows=decode_rows, mode=mode, live_rows=True),
                )
            items[f"{prefix}_dense_mla_extend{h_tag}{tag}_m{prefill_rows}"] = (
                prefill_rows,
                partial(compile_kimi_dense_mla_aot, g, max_rows=prefill_rows, mode="extend"),
            )
        # Dense ContextSplit partial BMS readers.
        for head_begin in (0, 48):
            for tile in (8, 16):
                items[f"{prefix}_mla_partial{tag}_h{head_begin}_t{tile}_m{decode_rows}"] = (
                    decode_rows,
                    partial(
                        compile_kimi_mla_partial_aot,
                        g96,
                        max_rows=decode_rows,
                        head_begin=head_begin,
                        heads_per_tile=tile,
                    ),
                )
                items[f"{prefix}_mla_partial{tag}_h{head_begin}_t{tile}_m{decode_rows}_live"] = (
                    decode_rows,
                    partial(
                        compile_kimi_mla_partial_aot,
                        g96,
                        max_rows=decode_rows,
                        head_begin=head_begin,
                        heads_per_tile=tile,
                        live_rows=True,
                    ),
                )
        if include_sparse:
            from .kimi_dsa import compile_kimi_sparse_mla_aot, compile_kimi_sparse_mla_partial_aot

            for g, h_tag in ((g48, ""), (g96, "_h96")):
                items[f"{prefix}_sparse_mla{h_tag}{tag}_m{decode_rows}"] = (
                    decode_rows,
                    partial(compile_kimi_sparse_mla_aot, g, max_rows=decode_rows),
                )
                items[f"{prefix}_sparse_mla{h_tag}{tag}_m{decode_rows}_live"] = (
                    decode_rows,
                    partial(compile_kimi_sparse_mla_aot, g, max_rows=decode_rows, live_rows=True),
                )
                items[f"{prefix}_sparse_mla{h_tag}{tag}_m{prefill_rows}"] = (
                    prefill_rows,
                    partial(compile_kimi_sparse_mla_aot, g, max_rows=prefill_rows, row_chunk_size=64),
                )
            for head_begin in (0, 48):
                items[f"{prefix}_sparse_mla_partial{tag}_h{head_begin}_m{decode_rows}"] = (
                    decode_rows,
                    partial(
                        compile_kimi_sparse_mla_partial_aot,
                        g96,
                        max_rows=decode_rows,
                        head_begin=head_begin,
                    ),
                )
                items[f"{prefix}_sparse_mla_partial{tag}_h{head_begin}_m{decode_rows}_live"] = (
                    decode_rows,
                    partial(
                        compile_kimi_sparse_mla_partial_aot,
                        g96,
                        max_rows=decode_rows,
                        head_begin=head_begin,
                        live_rows=True,
                    ),
                )
                items[f"{prefix}_sparse_mla_partial{tag}_h{head_begin}_m{prefill_rows}"] = (
                    prefill_rows,
                    partial(
                        compile_kimi_sparse_mla_partial_aot,
                        g96,
                        max_rows=prefill_rows,
                        head_begin=head_begin,
                        row_chunk_size=64,
                    ),
                )
    return items
