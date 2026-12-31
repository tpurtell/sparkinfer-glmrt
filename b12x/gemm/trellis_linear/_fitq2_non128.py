"""Native packed CuTe DSL kernels for non-128x128 FITQ 2.0 dense linears (#1405).

Stock ``fitq v2.0.1`` emits two non-128x128 packed linear classes in models such as
Ling-3.3-flash (and Qwen3-VL / Hy4-flash vision towers):

1. **``plain8`` with ``rot_in=128, rot_out=64``** (e.g. ``kv_a_proj_with_mqa``
   ``[N=576, K=4096]``; any ``K % 128 == 0``, ``N % 64 == 0``):
   - Packed weight storage: N64-major lane-order 16x16 tiles ``[N/64, K/16, 4, 256]``
     followed by trailing FP32 ``s_row[N]`` at byte offset ``K * N`` (exact
     ``K*N + 4*N`` bytes, zero padding).
   - Decode (``Fitq2Plain8Rot64DecodeA16``, ``Fitq2Plain8Rot64DecodeA8``):
     strict bitwise row-invariant across ``1..max_rows`` (exact and ``live_rows``),
     optional ``prerotated=True`` for shared ``q_a_proj``/``kv_a_proj_with_mqa`` input
     rotation, fused split-K + ``s_row`` + inline warp-level H64 + ``svh`` epilogue.
   - Prefill (``Fitq2Plain8Rot64Prefill``):
     - A8: warp-specialized ``BM=64, BN=64, BK=64`` (4 producer + 4 consumer warps,
       2 CTAs/SM, 4-stage mbarrier ring, 64 IMMAs per K128 rescale, consumer-only
       ``bar.sync`` fused SMEM H64 + ``svh`` epilogue when ``sk == 1``).
     - A16: ``BM=64, BN=64, BK=64`` ``1 M-warp x 4 N-warps`` BF16 MMA with fused
       SMEM H64 + ``svh`` epilogue when ``sk == 1``.

2. **``fq6`` with ``rot_in in (16, 128), rot_out=1``** (e.g. ``qwen3_moe_vit``
   ``qkv [3456, 1152]``, ``proj [1152, 1152]``, ``linear_fc1 [4304, 1152]``,
   ``linear_fc2 [1152, 4304]``, ``linear_proj.{0,2}``; any ``K % 16 == 0``,
   ``N % 16 == 0`` with ``K % rot_in == 0``):
   - Packed weight storage: stock ``input_major`` ``[K/16, N/16, 48]`` uint32 tiles
     with ``FITQ2_FQ6_STAGED_ORDER`` applied per 192 B tile, followed by trailing
     FP32 ``s_row[N]`` at byte offset ``(K/16)*(N/16)*192`` (zero padding, even for
     prime-tile widths like ``4304 = 269 * 16``).
   - Prefill (``Fitq2Fq6Vision``):
     - A8: warp-specialized ``BM=128, BN=128, BK=64`` (4 producer + 8 consumer warps,
       128 IMMAs per K128 rescale, zero duplicate ``fq6`` decode) and warp-specialized
       ``BM=64, BN=64, BK=64`` (4 producer + 4 consumer warps, 2 CTAs/SM, adaptive
       split-K at low M), with per-``(row, K128)`` dynamic INT8 quantization and
       zero-padded tail in transient scratch only.
     - A16: ``BM=64/128, BN=64, BK=64`` BF16 ``m16n8k16`` pipeline with optional fused
       bias and adaptive split-K.

Isolated in its own module so all existing production dense/routed kernels and
exported cubins remain 100% untouched.
"""
from __future__ import annotations

import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import numpy as np
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    f16x2_to_f32x2,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_f32,
    u32_as_f32,
    weight_stream_policy,
)
from b12x._lib.live_rows import load_live_rows
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.integration.cuteafd.pointwise import _mul
from b12x.moe._shared.kernels.w4a16.ws_a8 import (
    A8_MAGIC_BITS,
    a8_inv127,
    a8_rescale,
    f32x4_to_s8x4,
    imma_m16n8k32_s8,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad

from ._fitq import (
    FITQ_OUTPUT_UNIT_BITS,
    FITQ_Q4K6,
    fitq_plain8_to_bf16x2x4,
    fitq_plain8_to_s8x4x2,
)
from ._fitq2 import (
    FITQ2_FQ6_STAGED_ORDER,
    fitq2_lane_consts,
    fitq2_lane_word_offsets,
    fitq2_split_decode,
)
from ._fitq_a8 import _bf16x2_to_f32x2, _fmax_abs_f32, _fmax_f32
from ._fitq_srow import load_srow_pair, load_srow_quad
from ._fused_k8 import _pack_f32x2_to_bf16x2_rn
from ._native import (
    _cp_async4_x2_commit,
    _cp_async4_x4_commit,
    _cp_async_commit,
    _cp_async_wait_n,
    _fence_mbar_init,
    _ld_l2_v2_off_pf,
    _ld_ring_v4_u32_offset,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait_ticks,
    _st_shared_v4_u32_offset,
    _swizzle_m_nb,
    fma_rn_f32,
    ld_global_nc_u32_offset,
    ld_shared_v2_f32_offset,
    ldmatrix_m8n8x4_b16_offset,
    st_shared_v2_f32_offset,
)

PLAIN8_ROT64_DECODE_MAX_ROWS_A16 = 129
PLAIN8_ROT64_DECODE_MAX_ROWS_A8 = 64
_PREFILL_SK_MAX_ROWS = 512
_VISION_SK_MAX_ROWS = 256
_FQ6_UNIT_BITS = FITQ_OUTPUT_UNIT_BITS[FITQ_Q4K6]
_FQ6_UNIT_F32 = struct.unpack("<f", struct.pack("<I", _FQ6_UNIT_BITS))[0]

# Warp-specialized A8 SMEM layouts (mbarrier safety statically verified).
_WS128_STAGES = 4
_WS128_A_BYTES = 128 * 64   # 8192 B
_WS128_B_BYTES = 64 * 128   # 8192 B (2 K32 x 8 N16 x 512 B)
_WS128_STAGE_BYTES = _WS128_A_BYTES + _WS128_B_BYTES  # 16384 B
_WS128_BAR_OFF = _WS128_STAGES * _WS128_STAGE_BYTES   # 65536 B
_WS128_SMEM_BYTES = _WS128_BAR_OFF + 128              # 65664 B <= 101376 B
_WS128_PROD_REGS = 112
_WS128_CONS_REGS = 192

_WS64_STAGES = 4
_WS64_A_BYTES = 64 * 64     # 4096 B
_WS64_B_BYTES = 64 * 64     # 4096 B (2 K32 x 4 N16 x 512 B)
_WS64_STAGE_BYTES = _WS64_A_BYTES + _WS64_B_BYTES     # 8192 B
_WS64_BAR_OFF = _WS64_STAGES * _WS64_STAGE_BYTES      # 32768 B
_WS64_SMEM_BYTES = _WS64_BAR_OFF + 128                # 32896 B (2 CTAs/SM)
_WS64_EPI_OFF = 33280                                 # 128B aligned, clear of mbarriers
_WS64_EPI_SMEM_BYTES = _WS64_EPI_OFF + 64 * 64 * 4    # 49664 B (2 CTAs/SM = 99328 B <= 101376 B)
_WS64_PROD_REGS = 96
_WS64_CONS_REGS = 160

check_mbarriers_clear_of_data(
    "FITQ2 non128 WS128 A8",
    [("full+empty", _WS128_BAR_OFF, _WS128_BAR_OFF + 16 * _WS128_STAGES)],
    [("stage ring", 0, _WS128_STAGES * _WS128_STAGE_BYTES)],
    total=_WS128_SMEM_BYTES,
)
check_mbarriers_clear_of_data(
    "FITQ2 non128 WS64 A8",
    [("full+empty", _WS64_BAR_OFF, _WS64_BAR_OFF + 16 * _WS64_STAGES)],
    [("stage ring", 0, _WS64_STAGES * _WS64_STAGE_BYTES)],
    total=_WS64_SMEM_BYTES,
)
check_mbarriers_clear_of_data(
    "FITQ2 non128 WS64 A8 + H64 epilogue",
    [("full+empty", _WS64_BAR_OFF, _WS64_BAR_OFF + 16 * _WS64_STAGES)],
    [("stage ring", 0, _WS64_STAGES * _WS64_STAGE_BYTES), ("epilogue", _WS64_EPI_OFF, _WS64_EPI_SMEM_BYTES)],
    total=_WS64_EPI_SMEM_BYTES,
)


def _align256(n: int) -> int:
    return (n + 255) // 256 * 256


# ---------------------------------------------------------------------------
# Pure-Python payload staging helpers (match CuteAFD loader transform.rs)
# ---------------------------------------------------------------------------

def plain8_rot64_payload_bytes(k: int, n: int) -> int:
    if k <= 0 or n <= 0 or k % 128 != 0 or n % 64 != 0:
        raise ValueError(f"plain8 rot64 requires K%128==0 and N%64==0, got K={k}, N={n}")
    return k * n + 4 * n


def fq6_vision_payload_bytes(k: int, n: int) -> int:
    if k <= 0 or n <= 0 or k % 16 != 0 or n % 16 != 0:
        raise ValueError(f"fq6 vision requires K%16==0 and N%16==0, got K={k}, N={n}")
    return (k // 16) * (n // 16) * 192 + 4 * n


def stage_plain8_n64_payload(u8_nk: np.ndarray | torch.Tensor, s_row: np.ndarray | torch.Tensor) -> bytes:
    """Stage untiled ``u8 [N, K]`` + FP32 ``s_row [N]`` into N64-major lane-order payload bytes."""
    u = u8_nk.detach().cpu().numpy() if torch.is_tensor(u8_nk) else np.asarray(u8_nk)
    s = s_row.detach().cpu().numpy() if torch.is_tensor(s_row) else np.asarray(s_row)
    u = np.ascontiguousarray(u, dtype=np.uint8)
    s = np.ascontiguousarray(s, dtype="<f4").reshape(-1)
    n, k = u.shape
    if k % 128 != 0 or n % 64 != 0 or s.shape[0] != n:
        raise ValueError(f"invalid plain8 rot64 shape u={u.shape}, s_row={s.shape}")
    tiles = u.reshape(n // 64, 4, 16, k // 16, 16).transpose(0, 3, 1, 2, 4).reshape(n // 64, k // 16, 4, 64, 4)
    lane_steps = np.array([step for lane in range(32) for step in (lane, 32 + lane)], dtype=np.int64)
    staged = np.ascontiguousarray(tiles[:, :, :, lane_steps, :])
    return staged.tobytes() + s.tobytes()


def stage_fq6_input_major_payload(
    streams_k16_n16_48: np.ndarray | torch.Tensor, s_row: np.ndarray | torch.Tensor
) -> bytes:
    """Stage stock FITQ 2.0 ``input_major`` ``[K/16, N/16, 48]`` uint32 tiles + FP32 ``s_row[N]``."""
    w = streams_k16_n16_48.detach().cpu().numpy() if torch.is_tensor(streams_k16_n16_48) else np.asarray(streams_k16_n16_48)
    s = s_row.detach().cpu().numpy() if torch.is_tensor(s_row) else np.asarray(s_row)
    w = np.ascontiguousarray(w, dtype="<u4")
    s = np.ascontiguousarray(s, dtype="<f4").reshape(-1)
    if w.ndim != 3 or w.shape[2] != 48 or s.shape[0] != w.shape[1] * 16:
        raise ValueError(f"invalid fq6 streams={w.shape}, s_row={s.shape}")
    staged = np.ascontiguousarray(w[:, :, list(FITQ2_FQ6_STAGED_ORDER)], dtype="<u4")
    return staged.tobytes() + s.tobytes()


# ---------------------------------------------------------------------------
# Split-K & scratch sizing helpers
# ---------------------------------------------------------------------------

def plain8_rot64_decode_splits(k: int, n: int) -> tuple[int, int]:
    """Static ``(split_k_blocks, splits)`` for bitwise row-invariant decode."""
    if k % 512 == 0 and (n // 16) * (k // 512) <= 512:
        return 4, k // 512
    return 8, (k + 1023) // 1024


def plain8_rot64_decode_scratch_bytes(
    rows: int, k: int, n: int, *, precision: str = "a16", prerotated: bool = False
) -> int:
    _, splits = plain8_rot64_decode_splits(k, n)
    part_bytes = _align256(rows * splits * n * 4)
    if precision == "a16":
        rot_bytes = 0 if prerotated else _align256(rows * k * 2)
        return part_bytes + rot_bytes
    if precision == "a8":
        aq_bytes = _align256(rows * k)
        asc_bytes = _align256((k // 128) * rows * 4)
        return part_bytes + aq_bytes + asc_bytes
    raise ValueError(f"unsupported precision {precision!r}")


def plain8_rot64_prefill_scratch_bytes(
    rows: int, k: int, n: int, *, precision: str = "a8", prerotated: bool = False
) -> int:
    sk_rows = min(rows, _PREFILL_SK_MAX_ROWS)
    n_kb128 = k // 128
    max_sk = 4 if n_kb128 >= 4 else (2 if n_kb128 >= 2 else 1)
    part_bytes = _align256(sk_rows * max_sk * n * 4) if max_sk > 1 else 0
    if precision == "a16":
        rot_bytes = 0 if prerotated else _align256(rows * k * 2)
        return part_bytes + rot_bytes
    if precision == "a8":
        aq_bytes = _align256(rows * k)
        asc_bytes = _align256(n_kb128 * rows * 4)
        return part_bytes + aq_bytes + asc_bytes
    raise ValueError(f"unsupported precision {precision!r}")


def fq6_vision_scratch_bytes(rows: int, k: int, n: int, *, precision: str = "a8",
                             split_rows: int = _VISION_SK_MAX_ROWS) -> int:
    k_pad128 = ((k + 127) // 128) * 128
    num_kb128 = k_pad128 // 128
    sk_rows = min(rows, max(split_rows, _VISION_SK_MAX_ROWS))
    max_sk = 4 if num_kb128 >= 4 else (2 if num_kb128 >= 2 else 1)
    part_bytes = _align256(sk_rows * max_sk * n * 4) if max_sk > 1 else 0
    if precision == "a16":
        k_pad64 = ((k + 63) // 64) * 64
        rot_bytes = _align256(rows * k_pad64 * 2)
        return part_bytes + rot_bytes
    if precision == "a8":
        aq_bytes = _align256(rows * k_pad128)
        asc_bytes = _align256(num_kb128 * rows * 4)
        return part_bytes + aq_bytes + asc_bytes
    raise ValueError(f"unsupported precision {precision!r}")


# ---------------------------------------------------------------------------
# Low-level PTX helpers & Hadamard butterflies (H16, H64)
# ---------------------------------------------------------------------------

@dsl_user_op
def _cp_async4_zfill_pred(smem_addr: Int32, gmem_addr: Int64, pred: Int32, *, loc=None, ip=None):
    """16-byte ``cp.async.cg.L2::128B`` with hardware zero-fill when ``pred == 0``."""
    llvm.inline_asm(
        None,
        [
            Int32(pred).ir_value(loc=loc, ip=ip),
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; .reg .b32 sz; setp.ne.b32 p, $0, 0; selp.b32 sz, 16, 0, p; "
        "cp.async.cg.shared.global.L2::128B [$1], [$2], 16, sz; }",
        "r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync_named(bar_id: cutlass.Constexpr, n_threads: cutlass.Constexpr, *, loc=None, ip=None):
    """Named barrier synchronizing a subset of threads (e.g., consumers only)."""
    llvm.inline_asm(
        None,
        [],
        f"bar.sync {int(bar_id)}, {int(n_threads)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _had64_pair(v0: Float32, v1: Float32, lane: Int32):
    """Normalized Sylvester H64 over one warp; lane ``l`` holds columns ``2*l`` and ``2*l + 1``."""
    h0 = v0 + v1
    h1 = v0 - v1
    for i in cutlass.range_constexpr(5):
        st = 1 << i
        p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
        p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
        if (lane & Int32(st)) != Int32(0):
            h0 = p0 - h0
            h1 = p1 - h1
        else:
            h0 = h0 + p0
            h1 = h1 + p1
    scale = Float32(0.125)
    return h0 * scale, h1 * scale


@cute.jit
def _had16_quad(v0: Float32, v1: Float32, v2: Float32, v3: Float32, lane: Int32):
    """Normalized Sylvester H16 over each 4-lane quad ``(lane & ~3) .. (lane | 3)``."""
    s0 = v0 + v1
    d0 = v0 - v1
    s1 = v2 + v3
    d1 = v2 - v3
    h0 = s0 + s1
    h1 = d0 + d1
    h2 = s0 - s1
    h3 = d0 - d1
    for i in cutlass.range_constexpr(2):
        st = 1 << i
        p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
        p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
        p2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
        p3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
        if (lane & Int32(st)) != Int32(0):
            h0 = p0 - h0
            h1 = p1 - h1
            h2 = p2 - h2
            h3 = p3 - h3
        else:
            h0 = h0 + p0
            h1 = h1 + p1
            h2 = h2 + p2
            h3 = h3 + p3
    scale = Float32(0.25)
    return h0 * scale, h1 * scale, h2 * scale, h3 * scale


# ---------------------------------------------------------------------------
# Class A: plain8 (rot_in=128, rot_out=64) -- Decode A16 & A8 (bitwise row-invariant)
# ---------------------------------------------------------------------------

class Fitq2Plain8Rot64DecodeA16:
    """Bitwise row-invariant A16 decode for FITQ 2.0 ``plain8`` (``rot_in=128, rot_out=64``)."""

    def __init__(self, k: int, n: int, max_rows: int = 64, *, output_dtype: str = "bf16", prerotated: bool = False):
        if k % 128 != 0 or n % 64 != 0:
            raise ValueError(f"plain8 rot64 requires K%128==0 and N%64==0, got K={k}, N={n}")
        if not 0 < max_rows <= PLAIN8_ROT64_DECODE_MAX_ROWS_A16:
            raise ValueError(f"max_rows must be in 1..{PLAIN8_ROT64_DECODE_MAX_ROWS_A16}, got {max_rows}")
        if output_dtype not in ("bf16", "f32"):
            raise ValueError(f"output_dtype must be 'bf16' or 'f32', got {output_dtype!r}")
        self.k = k
        self.n = n
        self.max_rows = max_rows
        self.out_bf16 = output_dtype == "bf16"
        self.prerotated = prerotated
        self.split_k_blocks, self.splits = plain8_rot64_decode_splits(k, n)
        self.b_sub = 4
        self.row_scale_offset = k * n
        self.k16_total = k // 16

    @property
    def exact_row_cap(self) -> int:
        return self.max_rows

    def _smem_f32_storage(self, num_f32: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "smem": cute.struct.Align[cute.struct.MemRange[Float32, max(16, num_f32)], 16],
        }
        return cute.struct(Storage)

    @cute.kernel
    def ingress_h128_bf16(
        self,
        x: cute.Tensor,
        suh: cute.Tensor,
        scratch: cute.Tensor,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)

        k_blocks = Int32(self.k // 128)
        live_rows = load_live_rows(rows, live_rows_ptr)
        total_tasks = live_rows * k_blocks
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        part_bytes = ((rows.to(Int64) * Int64(self.splits * self.n * 4) + Int64(255)) // Int64(256)) * Int64(256)
        rot_ptr = scratch.iterator.toint() + part_bytes

        while task < total_tasks:
            row = task // k_blocks
            kb = task % k_blocks
            col = kb * Int32(128) + lane * Int32(4)
            row_off = (row.to(Int64) * Int64(self.k) + col.to(Int64)) * Int64(2)
            x01, x23 = ld_global_nc_v2_u32(x_ptr + row_off)
            sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col.to(Int64) * Int64(2))
            f0, f1 = _bf16x2_to_f32x2(x01)
            f2, f3 = _bf16x2_to_f32x2(x23)
            s0, s1 = f16x2_to_f32x2(sh01)
            s2, s3 = f16x2_to_f32x2(sh23)
            h0, h1, h2, h3 = _w4a8_had128_quad(_mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3), lane)
            lo = rot_ptr + row_off - ((lane & Int32(3)) * Int32(4)).to(Int64)
            st_global_u32(lo, _pack_f32x2_to_bf16x2_rn(h0, h1))
            st_global_u32(lo + Int64(16), _pack_f32x2_to_bf16x2_rn(h2, h3))
            task += step

    @cute.kernel
    def gemm_n16_m16(
        self,
        payload: cute.Tensor,
        rotated_or_scratch: cute.Tensor,
        scratch: cute.Tensor,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp

        blocks_per_sub = self.split_k_blocks // self.b_sub
        phase_a_slots = self.split_k_blocks - blocks_per_sub
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_f32_storage(phase_a_slots * 256))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        part_bytes = ((rows.to(Int64) * Int64(self.splits * self.n * 4) + Int64(255)) // Int64(256)) * Int64(256)
        rot_ptr = rotated_or_scratch.iterator.toint()
        if cutlass.const_expr(not self.prerotated):
            rot_ptr = rot_ptr + part_bytes
        p_base = scratch.iterator.toint()
        w_base = payload.iterator.toint() + lane.to(Int64) * Int64(8)

        live_rows = load_live_rows(rows, live_rows_ptr)
        n_tiles = self.n // 16
        base_tiles = Int32(n_tiles * self.splits)
        m_groups = (live_rows + Int32(15)) // Int32(16)
        total_tiles = m_groups * base_tiles
        lane_r = lane >> Int32(2)
        k_lane_off = ((lane & Int32(3)) * Int32(2)).to(Int64)
        k16_stride_bytes = 4 * 256

        while task < total_tiles:
            group = task // base_tiles
            tile = task % base_tiles
            policy = weight_stream_policy((group + Int32(1) == m_groups).to(Int32))

            row0 = group * Int32(16) + lane_r
            row1 = row0 + Int32(8)
            r0c = min(row0, live_rows - Int32(1))
            r1c = min(row1, live_rows - Int32(1))
            x0_row = rot_ptr + (r0c.to(Int64) * Int64(self.k) + k_lane_off) * Int64(2)
            x1_row = rot_ptr + (r1c.to(Int64) * Int64(self.k) + k_lane_off) * Int64(2)

            split = tile % Int32(self.splits)
            n16_global = tile // Int32(self.splits)
            nb64 = n16_global >> Int32(2)
            n16_sub = n16_global & Int32(3)

            total = cute.make_rmem_tensor((2, 4), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range_constexpr(blocks_per_sub):
                block = sub * Int32(blocks_per_sub) + Int32(b_local)
                kb = split * Int32(self.split_k_blocks) + block
                if kb < Int32(self.k // 128):
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    x1_kb = x1_row + kb.to(Int64) * Int64(256)
                    tile_kb = (nb64 * Int32(self.k16_total) + kb * Int32(8)) * Int32(4) + n16_sub
                    w_kb = w_base + tile_kb.to(Int64) * Int64(256)

                    u0_buf = cute.make_rmem_tensor((8,), Uint32)
                    u1_buf = cute.make_rmem_tensor((8,), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        u0, u1 = _ld_l2_v2_off_pf(w_kb, k16 * k16_stride_bytes, policy)
                        u0_buf[k16], u1_buf[k16] = u0, u1

                    acc = cute.make_rmem_tensor((2, 4), Float32)
                    acc.fill(Float32(0.0))
                    for k16 in cutlass.range_constexpr(8):
                        a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                        a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                        a1 = ld_global_nc_u32_offset(x1_kb, k16 * 32)
                        a3 = ld_global_nc_u32_offset(x1_kb, k16 * 32 + 16)
                        b0, b1, b2, b3 = fitq_plain8_to_bf16x2x4(u0_buf[k16], u1_buf[k16])
                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                            a0, a1, a2, a3, b0, b1,
                        )
                        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = d0, d1, d2, d3
                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                            acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                            a0, a1, a2, a3, b2, b3,
                        )
                        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = d0, d1, d2, d3

                    if sub == Int32(0):
                        for nh in cutlass.range_constexpr(2):
                            for v in cutlass.range_constexpr(4):
                                total[nh, v] = fma_rn_f32(acc[nh, v], Float32(1.0), total[nh, v])
                    else:
                        b_rem = (sub - Int32(1)) * Int32(blocks_per_sub) + Int32(b_local)
                        slot_addr = smem_lane + b_rem * Int32(1024)
                        st_shared_v2_f32_offset(slot_addr, 0, acc[0, 0], acc[0, 1])
                        st_shared_v2_f32_offset(slot_addr, 256, acc[0, 2], acc[0, 3])
                        st_shared_v2_f32_offset(slot_addr, 512, acc[1, 0], acc[1, 1])
                        st_shared_v2_f32_offset(slot_addr, 768, acc[1, 2], acc[1, 3])

            cute.arch.sync_threads()
            if sub == Int32(0):
                for s_idx in cutlass.range_constexpr(phase_a_slots):
                    kb_s = split * Int32(self.split_k_blocks) + Int32(blocks_per_sub + s_idx)
                    if kb_s < Int32(self.k // 128):
                        slot_addr = smem_lane + Int32(s_idx * 1024)
                        a0, a1 = ld_shared_v2_f32_offset(slot_addr, 0)
                        a2, a3 = ld_shared_v2_f32_offset(slot_addr, 256)
                        b0, b1 = ld_shared_v2_f32_offset(slot_addr, 512)
                        b2, b3 = ld_shared_v2_f32_offset(slot_addr, 768)
                        total[0, 0] = fma_rn_f32(a0, Float32(1.0), total[0, 0])
                        total[0, 1] = fma_rn_f32(a1, Float32(1.0), total[0, 1])
                        total[0, 2] = fma_rn_f32(a2, Float32(1.0), total[0, 2])
                        total[0, 3] = fma_rn_f32(a3, Float32(1.0), total[0, 3])
                        total[1, 0] = fma_rn_f32(b0, Float32(1.0), total[1, 0])
                        total[1, 1] = fma_rn_f32(b1, Float32(1.0), total[1, 1])
                        total[1, 2] = fma_rn_f32(b2, Float32(1.0), total[1, 2])
                        total[1, 3] = fma_rn_f32(b3, Float32(1.0), total[1, 3])

                col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
                if row0 < live_rows:
                    p0 = p_base + (
                        (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                        + col_base.to(Int64)
                    ) * Int64(4)
                    st_global_v2_f32(p0, total[0, 0], total[0, 1])
                    st_global_v2_f32(p0 + Int64(32), total[1, 0], total[1, 1])
                if row1 < live_rows:
                    p1 = p_base + (
                        (row1.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                        + col_base.to(Int64)
                    ) * Int64(4)
                    st_global_v2_f32(p1, total[0, 2], total[0, 3])
                    st_global_v2_f32(p1 + Int64(32), total[1, 2], total[1, 3])
            cute.arch.sync_threads()
            task += step

    @cute.kernel
    def reduce_h64_egress(
        self,
        scratch: cute.Tensor,
        payload: cute.Tensor,
        svh: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)

        n_blocks = Int32(self.n // 64)
        live_rows = load_live_rows(rows, live_rows_ptr)
        total_tasks = live_rows * n_blocks
        p_ptr = scratch.iterator.toint()
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        svh_ptr = svh.iterator.toint()
        o_ptr = output.iterator.toint()

        while task < total_tasks:
            row = task // n_blocks
            nb = task % n_blocks
            col = nb * Int32(64) + lane * Int32(2)
            t0, t1 = Float32(0.0), Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
            for sp in cutlass.range_constexpr(self.splits):
                v0, v1 = ld_global_nc_v2_u32(row_base + Int64(sp * self.n * 4))
                t0 = t0 + u32_as_f32(v0)
                t1 = t1 + u32_as_f32(v1)
            rs0, rs1 = load_srow_pair(srow_ptr, col)
            t0 = _mul(t0, rs0)
            t1 = _mul(t1, rs1)
            h0, h1 = _had64_pair(t0, t1, lane)
            sv01 = ld_global_nc_u32(svh_ptr + col.to(Int64) * Int64(2))
            s0, s1 = f16x2_to_f32x2(sv01)
            h0 = h0 * s0
            h1 = h1 * s1
            if cutlass.const_expr(self.out_bf16):
                st_global_u32(
                    o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2),
                    _pack_f32x2_to_bf16x2_rn(h0, h1),
                )
            else:
                st_global_v2_f32(
                    o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                    h0, h1,
                )
            task += step

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        payload: cute.Tensor,
        suh: cute.Tensor,
        svh: cute.Tensor,
        scratch: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            if cutlass.const_expr(not self.prerotated):
                ing_tasks = rows * Int32(self.k // 128)
                self.ingress_h128_bf16(x, suh, scratch, rows, live_rows_ptr).launch(
                    grid=(min((ing_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                    block=(128, 1, 1),
                    stream=stream,
                )
            src = x if cutlass.const_expr(self.prerotated) else scratch
            gemm_tiles = ((rows + Int32(15)) // Int32(16)) * Int32((self.n // 16) * self.splits)
            self.gemm_n16_m16(payload, src, scratch, rows, live_rows_ptr).launch(
                grid=(min(gemm_tiles, cta_limit), 1, 1),
                block=(128, 1, 1),
                min_blocks_per_mp=2,
                stream=stream,
            )
            red_tasks = rows * Int32(self.n // 64)
            self.reduce_h64_egress(scratch, payload, svh, output, rows, live_rows_ptr).launch(
                grid=(min((red_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )


class Fitq2Plain8Rot64DecodeA8:
    """Bitwise row-invariant A8 (INT8 IMMA) decode for FITQ 2.0 ``plain8`` (``rot_in=128, rot_out=64``)."""

    def __init__(self, k: int, n: int, max_rows: int = 64, *, output_dtype: str = "bf16"):
        if k % 128 != 0 or n % 64 != 0:
            raise ValueError(f"plain8 rot64 A8 requires K%128==0 and N%64==0, got K={k}, N={n}")
        if not 0 < max_rows <= PLAIN8_ROT64_DECODE_MAX_ROWS_A8:
            raise ValueError(f"max_rows must be in 1..{PLAIN8_ROT64_DECODE_MAX_ROWS_A8}, got {max_rows}")
        if output_dtype not in ("bf16", "f32"):
            raise ValueError(f"output_dtype must be 'bf16' or 'f32', got {output_dtype!r}")
        self.k = k
        self.n = n
        self.max_rows = max_rows
        self.out_bf16 = output_dtype == "bf16"
        self.split_k_blocks, self.splits = plain8_rot64_decode_splits(k, n)
        self.b_sub = 4
        self.row_scale_offset = k * n
        self.k16_total = k // 16

    @property
    def exact_row_cap(self) -> int:
        return self.max_rows

    def _smem_f32_storage(self, num_f32: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "smem": cute.struct.Align[cute.struct.MemRange[Float32, max(16, num_f32)], 16],
        }
        return cute.struct(Storage)

    @cute.kernel
    def ingress_h128_a8(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)

        k_blocks = Int32(self.k // 128)
        live_rows = load_live_rows(rows, live_rows_ptr)
        total_tasks = live_rows * k_blocks
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        part_bytes = ((rows.to(Int64) * Int64(self.splits * self.n * 4) + Int64(255)) // Int64(256)) * Int64(256)
        aq_bytes = ((rows.to(Int64) * Int64(self.k) + Int64(255)) // Int64(256)) * Int64(256)
        aq_ptr = scratch.iterator.toint() + part_bytes
        asc_ptr = aq_ptr + aq_bytes

        while task < total_tasks:
            row = task // k_blocks
            kb = task % k_blocks
            col = kb * Int32(128) + lane * Int32(4)
            col_b2 = col.to(Int64) * Int64(2)
            x01, x23 = ld_global_nc_v2_u32(x_ptr + row.to(Int64) * Int64(self.k * 2) + col_b2)
            sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
            f0, f1 = _bf16x2_to_f32x2(x01)
            f2, f3 = _bf16x2_to_f32x2(x23)
            s0, s1 = f16x2_to_f32x2(sh01)
            s2, s3 = f16x2_to_f32x2(sh23)
            h0, h1, h2, h3 = _w4a8_had128_quad(_mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3), lane)

            amax = _fmax_abs_f32(Float32(0.0), h0)
            amax = _fmax_abs_f32(amax, h1)
            amax = _fmax_abs_f32(amax, h2)
            amax = _fmax_abs_f32(amax, h3)
            for si in cutlass.range_constexpr(5):
                amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
            amax = _fmax_f32(amax, Float32(1e-8))
            inv = a8_inv127(amax)
            q4 = f32x4_to_s8x4(h0, h1, h2, h3, inv)
            st_global_u32(aq_ptr + row.to(Int64) * Int64(self.k) + col.to(Int64), q4)
            if lane == Int32(0):
                st_global_f32(
                    asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                    amax * Float32(1.0 / 127.0),
                )
            task += step

    @cute.kernel
    def gemm_a8_n16_m16(
        self, payload: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp

        blocks_per_sub = self.split_k_blocks // self.b_sub
        phase_a_slots = self.split_k_blocks - blocks_per_sub
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_f32_storage(phase_a_slots * 256))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        part_bytes = ((rows.to(Int64) * Int64(self.splits * self.n * 4) + Int64(255)) // Int64(256)) * Int64(256)
        aq_bytes = ((rows.to(Int64) * Int64(self.k) + Int64(255)) // Int64(256)) * Int64(256)
        p_base = scratch.iterator.toint()
        aq_ptr = p_base + part_bytes
        asc_ptr = aq_ptr + aq_bytes
        w_base = payload.iterator.toint() + lane.to(Int64) * Int64(8)

        live_rows = load_live_rows(rows, live_rows_ptr)
        n_tiles = self.n // 16
        base_tiles = Int32(n_tiles * self.splits)
        m_groups = (live_rows + Int32(15)) // Int32(16)
        total_tiles = m_groups * base_tiles
        lane_r = lane >> Int32(2)
        c4 = ((lane & Int32(3)) * Int32(4)).to(Int64)
        k16_stride_bytes = 4 * 256
        magic = Uint32(A8_MAGIC_BITS)

        while task < total_tiles:
            group = task // base_tiles
            tile = task % base_tiles
            policy = weight_stream_policy((group + Int32(1) == m_groups).to(Int32))

            row0 = group * Int32(16) + lane_r
            row1 = row0 + Int32(8)
            r0c = min(row0, live_rows - Int32(1))
            r1c = min(row1, live_rows - Int32(1))
            x0_row = aq_ptr + r0c.to(Int64) * Int64(self.k) + c4
            x1_row = aq_ptr + r1c.to(Int64) * Int64(self.k) + c4

            split = tile % Int32(self.splits)
            n16_global = tile // Int32(self.splits)
            nb64 = n16_global >> Int32(2)
            n16_sub = n16_global & Int32(3)

            total = cute.make_rmem_tensor((2, 4), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range_constexpr(blocks_per_sub):
                block = sub * Int32(blocks_per_sub) + Int32(b_local)
                kb = split * Int32(self.split_k_blocks) + block
                if kb < Int32(self.k // 128):
                    x0_kb = x0_row + kb.to(Int64) * Int64(128)
                    x1_kb = x1_row + kb.to(Int64) * Int64(128)
                    tile_kb = (nb64 * Int32(self.k16_total) + kb * Int32(8)) * Int32(4) + n16_sub
                    w_kb = w_base + tile_kb.to(Int64) * Int64(256)

                    u0_buf = cute.make_rmem_tensor((8,), Uint32)
                    u1_buf = cute.make_rmem_tensor((8,), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        u0, u1 = _ld_l2_v2_off_pf(w_kb, k16 * k16_stride_bytes, policy)
                        u0_buf[k16], u1_buf[k16] = u0, u1

                    c00, c01, c02, c03 = magic, magic, magic, magic
                    c10, c11, c12, c13 = magic, magic, magic, magic
                    for k32 in cutlass.range_constexpr(4):
                        a0 = ld_global_nc_u32_offset(x0_kb, k32 * 32)
                        a2 = ld_global_nc_u32_offset(x0_kb, k32 * 32 + 16)
                        a1 = ld_global_nc_u32_offset(x1_kb, k32 * 32)
                        a3 = ld_global_nc_u32_offset(x1_kb, k32 * 32 + 16)
                        b0_0, b1_0 = fitq_plain8_to_s8x4x2(u0_buf[2 * k32], u1_buf[2 * k32])
                        b0_1, b1_1 = fitq_plain8_to_s8x4x2(u0_buf[2 * k32 + 1], u1_buf[2 * k32 + 1])
                        c00, c01, c02, c03 = imma_m16n8k32_s8(c00, c01, c02, c03, a0, a1, a2, a3, b0_0, b0_1)
                        c10, c11, c12, c13 = imma_m16n8k32_s8(c10, c11, c12, c13, a0, a1, a2, a3, b1_0, b1_1)

                    sc0 = ld_global_nc_f32(asc_ptr + (kb.to(Int64) * rows.to(Int64) + r0c.to(Int64)) * Int64(4))
                    sc1 = ld_global_nc_f32(asc_ptr + (kb.to(Int64) * rows.to(Int64) + r1c.to(Int64)) * Int64(4))
                    f00 = a8_rescale(Float32(0.0), c00, sc0)
                    f01 = a8_rescale(Float32(0.0), c01, sc0)
                    f02 = a8_rescale(Float32(0.0), c02, sc1)
                    f03 = a8_rescale(Float32(0.0), c03, sc1)
                    f10 = a8_rescale(Float32(0.0), c10, sc0)
                    f11 = a8_rescale(Float32(0.0), c11, sc0)
                    f12 = a8_rescale(Float32(0.0), c12, sc1)
                    f13 = a8_rescale(Float32(0.0), c13, sc1)

                    if sub == Int32(0):
                        total[0, 0] = total[0, 0] + f00
                        total[0, 1] = total[0, 1] + f01
                        total[0, 2] = total[0, 2] + f02
                        total[0, 3] = total[0, 3] + f03
                        total[1, 0] = total[1, 0] + f10
                        total[1, 1] = total[1, 1] + f11
                        total[1, 2] = total[1, 2] + f12
                        total[1, 3] = total[1, 3] + f13
                    else:
                        b_rem = (sub - Int32(1)) * Int32(blocks_per_sub) + Int32(b_local)
                        slot_addr = smem_lane + b_rem * Int32(1024)
                        st_shared_v2_f32_offset(slot_addr, 0, f00, f01)
                        st_shared_v2_f32_offset(slot_addr, 256, f02, f03)
                        st_shared_v2_f32_offset(slot_addr, 512, f10, f11)
                        st_shared_v2_f32_offset(slot_addr, 768, f12, f13)

            cute.arch.sync_threads()
            if sub == Int32(0):
                for s_idx in cutlass.range_constexpr(phase_a_slots):
                    kb_s = split * Int32(self.split_k_blocks) + Int32(blocks_per_sub + s_idx)
                    if kb_s < Int32(self.k // 128):
                        slot_addr = smem_lane + Int32(s_idx * 1024)
                        a0, a1 = ld_shared_v2_f32_offset(slot_addr, 0)
                        a2, a3 = ld_shared_v2_f32_offset(slot_addr, 256)
                        b0, b1 = ld_shared_v2_f32_offset(slot_addr, 512)
                        b2, b3 = ld_shared_v2_f32_offset(slot_addr, 768)
                        total[0, 0] = total[0, 0] + a0
                        total[0, 1] = total[0, 1] + a1
                        total[0, 2] = total[0, 2] + a2
                        total[0, 3] = total[0, 3] + a3
                        total[1, 0] = total[1, 0] + b0
                        total[1, 1] = total[1, 1] + b1
                        total[1, 2] = total[1, 2] + b2
                        total[1, 3] = total[1, 3] + b3

                col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
                if row0 < live_rows:
                    p0 = p_base + (
                        (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                        + col_base.to(Int64)
                    ) * Int64(4)
                    st_global_v2_f32(p0, total[0, 0], total[0, 1])
                    st_global_v2_f32(p0 + Int64(32), total[1, 0], total[1, 1])
                if row1 < live_rows:
                    p1 = p_base + (
                        (row1.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                        + col_base.to(Int64)
                    ) * Int64(4)
                    st_global_v2_f32(p1, total[0, 2], total[0, 3])
                    st_global_v2_f32(p1 + Int64(32), total[1, 2], total[1, 3])
            cute.arch.sync_threads()
            task += step

    @cute.kernel
    def reduce_h64_egress(
        self, scratch: cute.Tensor, payload: cute.Tensor, svh: cute.Tensor,
        output: cute.Tensor, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)

        n_blocks = Int32(self.n // 64)
        live_rows = load_live_rows(rows, live_rows_ptr)
        total_tasks = live_rows * n_blocks
        p_ptr = scratch.iterator.toint()
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        svh_ptr = svh.iterator.toint()
        o_ptr = output.iterator.toint()

        while task < total_tasks:
            row = task // n_blocks
            nb = task % n_blocks
            col = nb * Int32(64) + lane * Int32(2)
            t0, t1 = Float32(0.0), Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
            for sp in cutlass.range_constexpr(self.splits):
                v0, v1 = ld_global_nc_v2_u32(row_base + Int64(sp * self.n * 4))
                t0 = t0 + u32_as_f32(v0)
                t1 = t1 + u32_as_f32(v1)
            rs0, rs1 = load_srow_pair(srow_ptr, col)
            t0 = _mul(t0, rs0)
            t1 = _mul(t1, rs1)
            h0, h1 = _had64_pair(t0, t1, lane)
            sv01 = ld_global_nc_u32(svh_ptr + col.to(Int64) * Int64(2))
            s0, s1 = f16x2_to_f32x2(sv01)
            h0 = h0 * s0
            h1 = h1 * s1
            if cutlass.const_expr(self.out_bf16):
                st_global_u32(
                    o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2),
                    _pack_f32x2_to_bf16x2_rn(h0, h1),
                )
            else:
                st_global_v2_f32(
                    o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                    h0, h1,
                )
            task += step

    @cute.jit
    def __call__(
        self, x: cute.Tensor, payload: cute.Tensor, suh: cute.Tensor,
        svh: cute.Tensor, scratch: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            ing_tasks = rows * Int32(self.k // 128)
            self.ingress_h128_a8(x, suh, scratch, rows, live_rows_ptr).launch(
                grid=(min((ing_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )
            gemm_tiles = ((rows + Int32(15)) // Int32(16)) * Int32((self.n // 16) * self.splits)
            self.gemm_a8_n16_m16(payload, scratch, rows, live_rows_ptr).launch(
                grid=(min(gemm_tiles, cta_limit), 1, 1),
                block=(128, 1, 1),
                min_blocks_per_mp=2,
                stream=stream,
            )
            red_tasks = rows * Int32(self.n // 64)
            self.reduce_h64_egress(scratch, payload, svh, output, rows, live_rows_ptr).launch(
                grid=(min((red_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )


# ---------------------------------------------------------------------------
# Class A: plain8 (rot_in=128, rot_out=64) -- Prefill (WS64 A8 + A16)
# ---------------------------------------------------------------------------

class Fitq2Plain8Rot64Prefill:
    """High-throughput ``BM=64, BN=64, BK=64`` prefill for FITQ 2.0 ``plain8`` (``rot_in=128, rot_out=64``).

    - ``precision='a8'``: warp-specialized 256-thread (4 producer + 4 consumer warps, 2 CTAs/SM,
      4-stage mbarrier ring, 64 IMMAs per K128 rescale, consumer-only ``bar.sync`` fused SMEM H64
      + ``svh`` epilogue when ``sk == 1``).
    - ``precision='a16'``: 128-thread ``1 M-warp x 4 N-warps`` BF16 MMA with fused SMEM H64 + ``svh``.
    """

    def __init__(
        self,
        k: int,
        n: int,
        max_rows: int = 4096,
        *,
        precision: str = "a8",
        output_dtype: str = "bf16",
        prerotated: bool = False,
    ):
        if k % 128 != 0 or n % 64 != 0:
            raise ValueError(f"plain8 rot64 prefill requires K%128==0 and N%64==0, got K={k}, N={n}")
        if precision not in ("a16", "a8"):
            raise ValueError(f"precision must be 'a16' or 'a8', got {precision!r}")
        if precision == "a8" and prerotated:
            raise ValueError("prerotated=True is only supported for precision='a16'")
        if output_dtype not in ("bf16", "f32"):
            raise ValueError(f"output_dtype must be 'bf16' or 'f32', got {output_dtype!r}")
        self.k = k
        self.n = n
        self.max_rows = max_rows
        self.a8 = precision == "a8"
        self.out_bf16 = output_dtype == "bf16"
        self.prerotated = prerotated
        self.row_scale_offset = k * n
        self.n_kb128 = k // 128
        self.k16_total = k // 16
        self.n64_total = n // 64
        self.max_sk = 4 if self.n_kb128 >= 4 else (2 if self.n_kb128 >= 2 else 1)
        # A16 SMEM layout
        self.a16_stages = 2
        self.a16_a_bytes = 64 * 128
        self.a16_b_bytes = 4 * 4 * 256
        self.a16_stage_bytes = self.a16_a_bytes + self.a16_b_bytes
        self.a16_smem_bytes = max(self.a16_stages * self.a16_stage_bytes, 64 * 64 * 4)

    @property
    def exact_row_cap(self) -> int:
        return self.max_rows

    def _storage(self, num_bytes: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, num_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def _part_bytes(self, rows: Int32) -> Int64:
        if cutlass.const_expr(self.max_sk == 1):
            return Int64(0)
        sk_rows = min(rows, Int32(_PREFILL_SK_MAX_ROWS))
        raw = sk_rows.to(Int64) * Int64(self.max_sk * self.n * 4)
        return ((raw + Int64(255)) // Int64(256)) * Int64(256)

    @cute.kernel
    def ingress_h128_bf16(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)

        k_blocks = Int32(self.n_kb128)
        live_rows = load_live_rows(rows, live_rows_ptr)
        total_tasks = live_rows * k_blocks
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        rot_ptr = scratch.iterator.toint() + self._part_bytes(rows)

        while task < total_tasks:
            row = task // k_blocks
            kb = task % k_blocks
            col = kb * Int32(128) + lane * Int32(4)
            row_off = (row.to(Int64) * Int64(self.k) + col.to(Int64)) * Int64(2)
            x01, x23 = ld_global_nc_v2_u32(x_ptr + row_off)
            sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col.to(Int64) * Int64(2))
            f0, f1 = _bf16x2_to_f32x2(x01)
            f2, f3 = _bf16x2_to_f32x2(x23)
            s0, s1 = f16x2_to_f32x2(sh01)
            s2, s3 = f16x2_to_f32x2(sh23)
            h0, h1, h2, h3 = _w4a8_had128_quad(_mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3), lane)
            lo = rot_ptr + row_off - ((lane & Int32(3)) * Int32(4)).to(Int64)
            st_global_u32(lo, _pack_f32x2_to_bf16x2_rn(h0, h1))
            st_global_u32(lo + Int64(16), _pack_f32x2_to_bf16x2_rn(h2, h3))
            task += step

    @cute.kernel
    def ingress_h128_a8(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)

        k_blocks = Int32(self.n_kb128)
        live_rows = load_live_rows(rows, live_rows_ptr)
        total_tasks = live_rows * k_blocks
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        part_bytes = self._part_bytes(rows)
        aq_bytes = ((rows.to(Int64) * Int64(self.k) + Int64(255)) // Int64(256)) * Int64(256)
        aq_ptr = scratch.iterator.toint() + part_bytes
        asc_ptr = aq_ptr + aq_bytes

        while task < total_tasks:
            row = task // k_blocks
            kb = task % k_blocks
            col = kb * Int32(128) + lane * Int32(4)
            col_b2 = col.to(Int64) * Int64(2)
            x01, x23 = ld_global_nc_v2_u32(x_ptr + row.to(Int64) * Int64(self.k * 2) + col_b2)
            sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
            f0, f1 = _bf16x2_to_f32x2(x01)
            f2, f3 = _bf16x2_to_f32x2(x23)
            s0, s1 = f16x2_to_f32x2(sh01)
            s2, s3 = f16x2_to_f32x2(sh23)
            h0, h1, h2, h3 = _w4a8_had128_quad(_mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3), lane)

            amax = _fmax_abs_f32(Float32(0.0), h0)
            amax = _fmax_abs_f32(amax, h1)
            amax = _fmax_abs_f32(amax, h2)
            amax = _fmax_abs_f32(amax, h3)
            for si in cutlass.range_constexpr(5):
                amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
            amax = _fmax_f32(amax, Float32(1e-8))
            inv = a8_inv127(amax)
            q4 = f32x4_to_s8x4(h0, h1, h2, h3, inv)
            st_global_u32(aq_ptr + row.to(Int64) * Int64(self.k) + col.to(Int64), q4)
            if lane == Int32(0):
                st_global_f32(
                    asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                    amax * Float32(1.0 / 127.0),
                )
            task += step

    @cute.kernel
    def gemm_64x64_ws_a8(
        self,
        payload: cute.Tensor,
        svh: cute.Tensor,
        scratch: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        sk: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Warp-specialized ``BM=64, BN=64, BK=64`` A8 GEMM (4 prod + 4 cons warps, 2 CTAs/SM)."""
        smem_bytes = _WS64_EPI_SMEM_BYTES if sk == 1 else _WS64_SMEM_BYTES
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(smem_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_WS64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _WS64_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])

        live_rows = load_live_rows(rows, live_rows_ptr)
        if live_rows > Int32(0):
            if tid == Int32(0):
                for s in cutlass.range_constexpr(_WS64_STAGES):
                    _mbar_init(bar_full + Int32(8 * s), Int32(128))
                    _mbar_init(bar_empty + Int32(8 * s), Int32(128))
                _fence_mbar_init()
            cute.arch.sync_threads()

            part_bytes = self._part_bytes(rows)
            p_base = scratch.iterator.toint()
            aq_ptr = p_base + part_bytes
            aq_bytes = ((rows.to(Int64) * Int64(self.k) + Int64(255)) // Int64(256)) * Int64(256)
            asc_ptr = aq_ptr + aq_bytes
            payload_ptr = payload.iterator.toint()
            srow_ptr = payload_ptr + Int64(self.row_scale_offset)
            svh_ptr = svh.iterator.toint()
            o_ptr = output.iterator.toint()

            m_tiles = (live_rows + Int32(63)) // Int32(64)
            n_tiles = Int32(self.n64_total)
            base_tiles = m_tiles * n_tiles
            total_tasks = base_tiles * Int32(sk)
            group_m = min(m_tiles, Int32(8))
            kb_per_sk = (Int32(self.n_kb128) + Int32(sk - 1)) // Int32(sk)

            task = Int32(cute.arch.block_idx()[0])
            step = Int32(cute.arch.grid_dim()[0])

            if tid >= Int32(128):
                cute.arch.warpgroup_reg_dealloc(_WS64_PROD_REGS)
                ptid = tid - Int32(128)
                pw = ptid >> Int32(5)
                lane = ptid & Int32(31)
                r_p = ptid >> Int32(2)
                c_p = ptid & Int32(3)
                smem_a_base = ring + r_p * Int32(64) + ((c_p ^ ((r_p >> Int32(1)) & Int32(3))) << Int32(4))
                prod_b_base = ring + Int32(_WS64_A_BYTES) + pw * Int32(512) + lane * Int32(16)
                w_lane_off = lane.to(Int64) * Int64(8)
                raw_w = cute.make_rmem_tensor((2, 2), Uint32)
                cur_w = cute.make_rmem_tensor((2, 2), Uint32)

                step_k128 = Int32(0)
                started = Int32(0)
                last_stage = Int32(0)

                while task < total_tasks:
                    if cutlass.const_expr(sk > 1):
                        split = task % Int32(sk)
                        tile = task // Int32(sk)
                    else:
                        split = Int32(0)
                        tile = task
                    m_blk, nb64 = _swizzle_m_nb(tile, m_tiles, n_tiles, group_m)
                    kb_start = split * kb_per_sk
                    kb_end = min(kb_start + kb_per_sk, Int32(self.n_kb128))
                    if kb_start < kb_end:
                        m_r0 = m_blk * Int32(64) + r_p
                        m_r1 = m_r0 + Int32(32)
                        r0s = min(m_r0, live_rows - Int32(1))
                        r1s = min(m_r1, live_rows - Int32(1))
                        sz0 = (m_r0 < live_rows).to(Int32) * Int32(16)
                        sz1 = (m_r1 < live_rows).to(Int32) * Int32(16)
                        x0 = aq_ptr + r0s.to(Int64) * Int64(self.k) + (kb_start.to(Int64) * Int64(128)) + (c_p * Int32(16)).to(Int64)
                        x1 = aq_ptr + r1s.to(Int64) * Int64(self.k) + (kb_start.to(Int64) * Int64(128)) + (c_p * Int32(16)).to(Int64)
                        # N64-major plain8: pw = n16_in_64 in 0..3, stride 1024 B per k16
                        b_base = payload_ptr + ((nb64 * Int32(self.k16_total) + kb_start * Int32(8)) * Int32(4) + pw).to(Int64) * Int64(256) + w_lane_off

                        # Prefetch first K32 (k16=0, 1)
                        raw_w[0, 0], raw_w[0, 1] = ld_global_nc_v2_u32(b_base)
                        raw_w[1, 0], raw_w[1, 1] = ld_global_nc_v2_u32(b_base + Int64(1024))

                        kb = kb_start
                        while kb < kb_end:
                            pair_idx = step_k128 & Int32(1)
                            prod_parity = ((step_k128 >> Int32(1)) & Int32(1)) ^ Int32(1)
                            for sub in cutlass.range_constexpr(2):
                                stage = pair_idx * Int32(2) + Int32(sub)
                                s_off = stage * Int32(_WS64_STAGE_BYTES)
                                # Copy k32=0 -> cur, prefetch k32=1
                                cur_w[0, 0], cur_w[0, 1] = raw_w[0, 0], raw_w[0, 1]
                                cur_w[1, 0], cur_w[1, 1] = raw_w[1, 0], raw_w[1, 1]
                                raw_w[0, 0], raw_w[0, 1] = ld_global_nc_v2_u32(b_base + Int64((sub * 4 + 2) * 1024))
                                raw_w[1, 0], raw_w[1, 1] = ld_global_nc_v2_u32(b_base + Int64((sub * 4 + 3) * 1024))
                                _mbar_wait_ticks(bar_empty + stage * Int32(8), prod_parity)
                                _cp_async4_x2_commit(
                                    smem_a_base + s_off, 0,
                                    x0, x1, sub * 64, sz0, sz1,
                                )
                                w0_h0, w0_h1 = fitq_plain8_to_s8x4x2(cur_w[0, 0], cur_w[0, 1])
                                w1_h0, w1_h1 = fitq_plain8_to_s8x4x2(cur_w[1, 0], cur_w[1, 1])
                                _st_shared_v4_u32_offset(prod_b_base + s_off, 0, w0_h0, w1_h0, w0_h1, w1_h1)
                                # Copy k32=1 -> cur, prefetch next stage's k32=0
                                cur_w[0, 0], cur_w[0, 1] = raw_w[0, 0], raw_w[0, 1]
                                cur_w[1, 0], cur_w[1, 1] = raw_w[1, 0], raw_w[1, 1]
                                if cutlass.const_expr(sub == 0):
                                    raw_w[0, 0], raw_w[0, 1] = ld_global_nc_v2_u32(b_base + Int64(4 * 1024))
                                    raw_w[1, 0], raw_w[1, 1] = ld_global_nc_v2_u32(b_base + Int64(5 * 1024))
                                else:
                                    b_base = b_base + Int64(8 * 1024)
                                    if kb + Int32(1) < kb_end:
                                        raw_w[0, 0], raw_w[0, 1] = ld_global_nc_v2_u32(b_base)
                                        raw_w[1, 0], raw_w[1, 1] = ld_global_nc_v2_u32(b_base + Int64(1024))
                                w0_h0, w0_h1 = fitq_plain8_to_s8x4x2(cur_w[0, 0], cur_w[0, 1])
                                w1_h0, w1_h1 = fitq_plain8_to_s8x4x2(cur_w[1, 0], cur_w[1, 1])
                                _st_shared_v4_u32_offset(prod_b_base + s_off, 2048, w0_h0, w1_h0, w0_h1, w1_h1)
                                prev_stage = (stage + Int32(3)) & Int32(3)
                                if started > Int32(0):
                                    _cp_async_wait_n(1)
                                    _mbar_arrive(bar_full + prev_stage * Int32(8))
                                started = Int32(1)
                                last_stage = stage
                            x0 = x0 + Int64(128)
                            x1 = x1 + Int64(128)
                            step_k128 += Int32(1)
                            kb += Int32(1)
                    task += step
                if started > Int32(0):
                    _cp_async_wait_n(0)
                    _mbar_arrive(bar_full + last_stage * Int32(8))
            else:
                cute.arch.warpgroup_reg_alloc(_WS64_CONS_REGS)
                cw = tid >> Int32(5)
                lane = tid & Int32(31)
                cw_m = cw >> Int32(1)
                cw_n = cw & Int32(1)
                l15 = lane & Int32(15)
                l_sh4 = lane >> Int32(4)
                sw_r = (l15 >> Int32(1)) & Int32(3)
                lane_r = lane >> Int32(2)
                c2 = (lane & Int32(3)) * Int32(2)

                cons_a_base0 = ring + (cw_m * Int32(32) + l15) * Int32(64) + ((l_sh4 ^ sw_r) << Int32(4))
                cons_a_base1 = ring + (cw_m * Int32(32) + l15) * Int32(64) + (((l_sh4 + Int32(2)) ^ sw_r) << Int32(4))
                cons_b_base = ring + Int32(_WS64_A_BYTES) + cw_n * Int32(1024) + lane * Int32(16)

                a_frag = cute.make_rmem_tensor((2, 4), Uint32)
                b0 = cute.make_rmem_tensor((2, 4), Uint32)
                b1 = cute.make_rmem_tensor((2, 4), Uint32)
                iacc = cute.make_rmem_tensor((2, 4, 4), Uint32)
                total = cute.make_rmem_tensor((2, 4, 4), Float32)
                magic = Uint32(A8_MAGIC_BITS)
                step_k128 = Int32(0)

                while task < total_tasks:
                    if cutlass.const_expr(sk > 1):
                        split = task % Int32(sk)
                        tile = task // Int32(sk)
                    else:
                        split = Int32(0)
                        tile = task
                    m_blk, nb64 = _swizzle_m_nb(tile, m_tiles, n_tiles, group_m)
                    m0 = m_blk * Int32(64)
                    kb_start = split * kb_per_sk
                    kb_end = min(kb_start + kb_per_sk, Int32(self.n_kb128))
                    total.fill(Float32(0.0))

                    if kb_start < kb_end:
                        r0_0 = min(m0 + cw_m * Int32(32) + lane_r, live_rows - Int32(1))
                        r1_0 = min(m0 + cw_m * Int32(32) + Int32(8) + lane_r, live_rows - Int32(1))
                        r0_1 = min(m0 + cw_m * Int32(32) + Int32(16) + lane_r, live_rows - Int32(1))
                        r1_1 = min(m0 + cw_m * Int32(32) + Int32(24) + lane_r, live_rows - Int32(1))

                        init_stage = (step_k128 & Int32(1)) * Int32(2)
                        init_s_off = init_stage * Int32(_WS64_STAGE_BYTES)
                        _mbar_wait_ticks(bar_full + init_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
                        for m_loc in cutlass.range_constexpr(2):
                            a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = (
                                ldmatrix_m8n8x4_b16_offset(cons_a_base0 + init_s_off, m_loc * 1024)
                            )
                        b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + init_s_off, 0)
                        b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + init_s_off, 512)

                        kb = kb_start
                        while kb < kb_end:
                            pair_idx = step_k128 & Int32(1)
                            cons_parity = (step_k128 >> Int32(1)) & Int32(1)
                            iacc.fill(magic)
                            for sub in cutlass.range_constexpr(2):
                                stage = pair_idx * Int32(2) + Int32(sub)
                                s_off = stage * Int32(_WS64_STAGE_BYTES)
                                b1[0, 0], b1[0, 1], b1[0, 2], b1[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + s_off, 2048)
                                b1[1, 0], b1[1, 1], b1[1, 2], b1[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + s_off, 2560)
                                for m_loc in cutlass.range_constexpr(2):
                                    a0, a1, a2, a3 = a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3]
                                    for j in cutlass.range_constexpr(2):
                                        n0, n1 = 2 * j, 2 * j + 1
                                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                                            iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3],
                                            a0, a1, a2, a3, b0[j, 0], b0[j, 1],
                                        )
                                        iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                                            iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3],
                                            a0, a1, a2, a3, b0[j, 2], b0[j, 3],
                                        )
                                        iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3] = d0, d1, d2, d3
                                    na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cons_a_base1 + s_off, m_loc * 1024)
                                    a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = na0, na1, na2, na3
                                if cutlass.const_expr(sub == 0):
                                    n_stage = stage + Int32(1)
                                    ns_off = n_stage * Int32(_WS64_STAGE_BYTES)
                                    _mbar_wait_ticks(bar_full + n_stage * Int32(8), cons_parity)
                                    b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)
                                    b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 512)
                                    for m_loc in cutlass.range_constexpr(2):
                                        a0, a1, a2, a3 = a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3]
                                        for j in cutlass.range_constexpr(2):
                                            n0, n1 = 2 * j, 2 * j + 1
                                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                                iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3],
                                                a0, a1, a2, a3, b1[j, 0], b1[j, 1],
                                            )
                                            iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3] = d0, d1, d2, d3
                                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                                iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3],
                                                a0, a1, a2, a3, b1[j, 2], b1[j, 3],
                                            )
                                            iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3] = d0, d1, d2, d3
                                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cons_a_base0 + ns_off, m_loc * 1024)
                                        a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = na0, na1, na2, na3
                                    _mbar_arrive(bar_empty + stage * Int32(8))
                                else:
                                    for m_loc in cutlass.range_constexpr(2):
                                        a0, a1, a2, a3 = a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3]
                                        for j in cutlass.range_constexpr(2):
                                            n0, n1 = 2 * j, 2 * j + 1
                                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                                iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3],
                                                a0, a1, a2, a3, b1[j, 0], b1[j, 1],
                                            )
                                            iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3] = d0, d1, d2, d3
                                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                                iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3],
                                                a0, a1, a2, a3, b1[j, 2], b1[j, 3],
                                            )
                                            iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3] = d0, d1, d2, d3
                                    _mbar_arrive(bar_empty + stage * Int32(8))
                                    step_k128 += Int32(1)
                                    if kb + Int32(1) < kb_end:
                                        n_stage = (step_k128 & Int32(1)) * Int32(2)
                                        ns_off = n_stage * Int32(_WS64_STAGE_BYTES)
                                        _mbar_wait_ticks(bar_full + n_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
                                        b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)
                                        b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 512)
                                        for m_loc in cutlass.range_constexpr(2):
                                            a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = (
                                                ldmatrix_m8n8x4_b16_offset(cons_a_base0 + ns_off, m_loc * 1024)
                                            )

                            asc_kb = asc_ptr + kb.to(Int64) * rows.to(Int64) * Int64(4)
                            sc0_0 = ld_global_nc_f32(asc_kb + r0_0.to(Int64) * Int64(4))
                            sc1_0 = ld_global_nc_f32(asc_kb + r1_0.to(Int64) * Int64(4))
                            sc0_1 = ld_global_nc_f32(asc_kb + r0_1.to(Int64) * Int64(4))
                            sc1_1 = ld_global_nc_f32(asc_kb + r1_1.to(Int64) * Int64(4))
                            for nh in cutlass.range_constexpr(4):
                                total[0, nh, 0] = a8_rescale(total[0, nh, 0], iacc[0, nh, 0], sc0_0)
                                total[0, nh, 1] = a8_rescale(total[0, nh, 1], iacc[0, nh, 1], sc0_0)
                                total[0, nh, 2] = a8_rescale(total[0, nh, 2], iacc[0, nh, 2], sc1_0)
                                total[0, nh, 3] = a8_rescale(total[0, nh, 3], iacc[0, nh, 3], sc1_0)
                                total[1, nh, 0] = a8_rescale(total[1, nh, 0], iacc[1, nh, 0], sc0_1)
                                total[1, nh, 1] = a8_rescale(total[1, nh, 1], iacc[1, nh, 1], sc0_1)
                                total[1, nh, 2] = a8_rescale(total[1, nh, 2], iacc[1, nh, 2], sc1_1)
                                total[1, nh, 3] = a8_rescale(total[1, nh, 3], iacc[1, nh, 3], sc1_1)
                            kb += Int32(1)

                    if cutlass.const_expr(sk > 1):
                        col_w = nb64 * Int32(64) + cw_n * Int32(32) + c2
                        for m_loc in cutlass.range_constexpr(2):
                            row0 = m0 + cw_m * Int32(32) + Int32(m_loc * 16) + lane_r
                            row1 = row0 + Int32(8)
                            if row0 < live_rows:
                                p0 = p_base + (
                                    (row0.to(Int64) * Int64(sk) + split.to(Int64)) * Int64(self.n) + col_w.to(Int64)
                                ) * Int64(4)
                                for j in cutlass.range_constexpr(2):
                                    st_global_v2_f32(p0 + Int64(j * 64), total[m_loc, 2 * j, 0], total[m_loc, 2 * j, 1])
                                    st_global_v2_f32(p0 + Int64(j * 64 + 32), total[m_loc, 2 * j + 1, 0], total[m_loc, 2 * j + 1, 1])
                            if row1 < live_rows:
                                p1 = p_base + (
                                    (row1.to(Int64) * Int64(sk) + split.to(Int64)) * Int64(self.n) + col_w.to(Int64)
                                ) * Int64(4)
                                for j in cutlass.range_constexpr(2):
                                    st_global_v2_f32(p1 + Int64(j * 64), total[m_loc, 2 * j, 2], total[m_loc, 2 * j, 3])
                                    st_global_v2_f32(p1 + Int64(j * 64 + 32), total[m_loc, 2 * j + 1, 2], total[m_loc, 2 * j + 1, 3])
                    else:
                        epi = ring + Int32(_WS64_EPI_OFF)
                        col_w = nb64 * Int32(64) + cw_n * Int32(32) + c2
                        loc_c = cw_n * Int32(32) + c2
                        for j in cutlass.range_constexpr(2):
                            rs0, rs1 = load_srow_pair(srow_ptr, col_w + Int32(j * 16))
                            rs8, rs9 = load_srow_pair(srow_ptr, col_w + Int32(j * 16 + 8))
                            for m_loc in cutlass.range_constexpr(2):
                                r0_l = cw_m * Int32(32) + Int32(m_loc * 16) + lane_r
                                r1_l = r0_l + Int32(8)
                                s0 = epi + (r0_l * Int32(64) + loc_c + Int32(j * 16)) * Int32(4)
                                s1 = epi + (r1_l * Int32(64) + loc_c + Int32(j * 16)) * Int32(4)
                                st_shared_v2_f32_offset(s0, 0, _mul(total[m_loc, 2 * j, 0], rs0), _mul(total[m_loc, 2 * j, 1], rs1))
                                st_shared_v2_f32_offset(s0, 32, _mul(total[m_loc, 2 * j + 1, 0], rs8), _mul(total[m_loc, 2 * j + 1, 1], rs9))
                                st_shared_v2_f32_offset(s1, 0, _mul(total[m_loc, 2 * j, 2], rs0), _mul(total[m_loc, 2 * j, 3], rs1))
                                st_shared_v2_f32_offset(s1, 32, _mul(total[m_loc, 2 * j + 1, 2], rs8), _mul(total[m_loc, 2 * j + 1, 3], rs9))
                        _bar_sync_named(1, 128)
                        col_h = nb64 * Int32(64) + lane * Int32(2)
                        sv01 = ld_global_nc_u32(svh_ptr + col_h.to(Int64) * Int64(2))
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        for i in cutlass.range_constexpr(16):
                            r_loc = cw * Int32(16) + Int32(i)
                            r_glob = m0 + r_loc
                            if r_glob < live_rows:
                                v0, v1 = ld_shared_v2_f32_offset(epi + r_loc * Int32(256) + lane * Int32(8), 0)
                                h0, h1 = _had64_pair(v0, v1, lane)
                                h0 = h0 * sv0
                                h1 = h1 * sv1
                                if cutlass.const_expr(self.out_bf16):
                                    st_global_u32(
                                        o_ptr + (r_glob.to(Int64) * Int64(self.n) + col_h.to(Int64)) * Int64(2),
                                        _pack_f32x2_to_bf16x2_rn(h0, h1),
                                    )
                                else:
                                    st_global_v2_f32(
                                        o_ptr + (r_glob.to(Int64) * Int64(self.n) + col_h.to(Int64)) * Int64(4),
                                        h0, h1,
                                    )
                        _bar_sync_named(1, 128)
                    task += step

    @cute.kernel
    def gemm_64x64_a16(
        self,
        payload: cute.Tensor,
        rotated_or_scratch: cute.Tensor,
        svh: cute.Tensor,
        scratch: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        sk: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """``BM=64, BN=64, BK=64`` ``1 M-warp x 4 N-warps`` BF16 MMA with fused H64 epilogue."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])

        live_rows = load_live_rows(rows, live_rows_ptr)
        if live_rows > Int32(0):
            smem = cutlass_utils.SmemAllocator()
            storage = smem.allocate(self._storage(self.a16_smem_bytes))
            base = shared_ptr_to_u32(storage.buf.data_ptr())

            part_bytes = self._part_bytes(rows)
            p_base = scratch.iterator.toint()
            rot_ptr = rotated_or_scratch.iterator.toint()
            if cutlass.const_expr(not self.prerotated):
                rot_ptr = rot_ptr + part_bytes

            payload_ptr = payload.iterator.toint()
            srow_ptr = payload_ptr + Int64(self.row_scale_offset)
            svh_ptr = svh.iterator.toint()
            o_ptr = output.iterator.toint()

            m_tiles = (live_rows + Int32(63)) // Int32(64)
            n_tiles = Int32(self.n64_total)
            base_tiles = m_tiles * n_tiles
            total_tasks = base_tiles * Int32(sk)
            group_m = min(m_tiles, Int32(8))

            l15 = lane & Int32(15)
            l_sh4 = lane >> Int32(4)
            lane_r = lane >> Int32(2)
            c2 = (lane & Int32(3)) * Int32(2)
            kb_per_sk = (Int32(self.n_kb128) + Int32(sk - 1)) // Int32(sk)
            a_lane_base = l15 * Int32(128)
            sw_r = l15 & Int32(7)

            while task < total_tasks:
                if cutlass.const_expr(sk > 1):
                    split = task % Int32(sk)
                    tile = task // Int32(sk)
                else:
                    split = Int32(0)
                    tile = task
                m_blk, nb64 = _swizzle_m_nb(tile, m_tiles, n_tiles, group_m)
                m0 = m_blk * Int32(64)
                k64_start = split * kb_per_sk * Int32(2)
                k64_end = min((split + Int32(1)) * kb_per_sk, Int32(self.n_kb128)) * Int32(2)
                k64_count = k64_end - k64_start

                total = cute.make_rmem_tensor((4, 2, 4), Float32)
                total.fill(Float32(0.0))

                if k64_count > Int32(0):
                    b_band_base = payload_ptr + (nb64.to(Int64) * Int64(self.k16_total * 4 * 256))
                    for st in cutlass.range_constexpr(self.a16_stages - 1):
                        k64 = k64_start + Int32(st)
                        if k64 < k64_end:
                            s_base = base + Int32(st * self.a16_stage_bytes)
                            for i in cutlass.range_constexpr(4):
                                idx = tid + Int32(i * 128)
                                r = idx >> Int32(3)
                                c16 = idx & Int32(7)
                                sa = s_base + r * Int32(128) + ((c16 ^ (r & Int32(7))) << Int32(4))
                                r_safe = min(m0 + r, live_rows - Int32(1))
                                ga = rot_ptr + (r_safe.to(Int64) * Int64(self.k) + k64.to(Int64) * Int64(64)) * Int64(2) + (c16 * Int32(16)).to(Int64)
                                _cp_async4_zfill_pred(sa, ga, (m0 + r < live_rows).to(Int32))
                            sb = s_base + Int32(self.a16_a_bytes)
                            gb_k64 = b_band_base + k64.to(Int64) * Int64(4096)
                            for i in cutlass.range_constexpr(2):
                                off = (tid + Int32(i * 128)) * Int32(16)
                                _cp_async4_zfill_pred(sb + off, gb_k64 + off.to(Int64), Int32(1))
                        _cp_async_commit()

                    for ki in cutlass.range(k64_count, unroll=1):
                        k64_next = k64_start + ki + Int32(self.a16_stages - 1)
                        s_wr = base + ((ki + Int32(self.a16_stages - 1)) % Int32(self.a16_stages)) * Int32(self.a16_stage_bytes)
                        if k64_next < k64_end:
                            for i in cutlass.range_constexpr(4):
                                idx = tid + Int32(i * 128)
                                r = idx >> Int32(3)
                                c16 = idx & Int32(7)
                                sa = s_wr + r * Int32(128) + ((c16 ^ (r & Int32(7))) << Int32(4))
                                r_safe = min(m0 + r, live_rows - Int32(1))
                                ga = rot_ptr + (r_safe.to(Int64) * Int64(self.k) + k64_next.to(Int64) * Int64(64)) * Int64(2) + (c16 * Int32(16)).to(Int64)
                                _cp_async4_zfill_pred(sa, ga, (m0 + r < live_rows).to(Int32))
                            sb = s_wr + Int32(self.a16_a_bytes)
                            gb_k64 = b_band_base + k64_next.to(Int64) * Int64(4096)
                            for i in cutlass.range_constexpr(2):
                                off = (tid + Int32(i * 128)) * Int32(16)
                                _cp_async4_zfill_pred(sb + off, gb_k64 + off.to(Int64), Int32(1))
                        _cp_async_commit()
                        _cp_async_wait_n(self.a16_stages - 1)
                        cute.arch.sync_threads()

                        s_rd = base + (ki % Int32(self.a16_stages)) * Int32(self.a16_stage_bytes)
                        sb_rd = s_rd + Int32(self.a16_a_bytes) + warp * Int32(256) + lane * Int32(8)
                        for k16 in cutlass.range_constexpr(4):
                            u0, u1 = ld_shared_v2_u32(sb_rd + Int32(k16 * 1024))
                            b0, b1, b2, b3 = fitq_plain8_to_bf16x2x4(u0, u1)
                            col_sw = ((Int32(2 * k16) + l_sh4) ^ sw_r) << Int32(4)
                            a_k16 = s_rd + a_lane_base + col_sw
                            for mb in cutlass.range_constexpr(4):
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_k16 + Int32(mb * 16 * 128))
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                    a0, a1, a2, a3, b0, b1,
                                )
                                total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                    a0, a1, a2, a3, b2, b3,
                                )
                                total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = d0, d1, d2, d3
                        cute.arch.sync_threads()
                    _cp_async_wait_n(0)
                    cute.arch.sync_threads()

                if cutlass.const_expr(sk > 1):
                    col_base = nb64 * Int32(64) + warp * Int32(16) + c2
                    for mb in cutlass.range_constexpr(4):
                        row0 = m0 + Int32(mb * 16) + lane_r
                        row1 = row0 + Int32(8)
                        if row0 < live_rows:
                            p0 = p_base + (
                                (row0.to(Int64) * Int64(sk) + split.to(Int64)) * Int64(self.n)
                                + col_base.to(Int64)
                            ) * Int64(4)
                            st_global_v2_f32(p0, total[mb, 0, 0], total[mb, 0, 1])
                            st_global_v2_f32(p0 + Int64(32), total[mb, 1, 0], total[mb, 1, 1])
                        if row1 < live_rows:
                            p1 = p_base + (
                                (row1.to(Int64) * Int64(sk) + split.to(Int64)) * Int64(self.n)
                                + col_base.to(Int64)
                            ) * Int64(4)
                            st_global_v2_f32(p1, total[mb, 0, 2], total[mb, 0, 3])
                            st_global_v2_f32(p1 + Int64(32), total[mb, 1, 2], total[mb, 1, 3])
                else:
                    col_base = nb64 * Int32(64) + warp * Int32(16) + c2
                    rs0, rs1 = load_srow_pair(srow_ptr, col_base)
                    rs8, rs9 = load_srow_pair(srow_ptr, col_base + Int32(8))
                    local_col = warp * Int32(16) + c2
                    for mb in cutlass.range_constexpr(4):
                        r0_loc = Int32(mb * 16) + lane_r
                        r1_loc = r0_loc + Int32(8)
                        s0 = base + (r0_loc * Int32(64) + local_col) * Int32(4)
                        s1 = base + (r1_loc * Int32(64) + local_col) * Int32(4)
                        st_shared_v2_f32_offset(s0, 0, _mul(total[mb, 0, 0], rs0), _mul(total[mb, 0, 1], rs1))
                        st_shared_v2_f32_offset(s0, 32, _mul(total[mb, 1, 0], rs8), _mul(total[mb, 1, 1], rs9))
                        st_shared_v2_f32_offset(s1, 0, _mul(total[mb, 0, 2], rs0), _mul(total[mb, 0, 3], rs1))
                        st_shared_v2_f32_offset(s1, 32, _mul(total[mb, 1, 2], rs8), _mul(total[mb, 1, 3], rs9))
                    cute.arch.sync_threads()

                    col_h = nb64 * Int32(64) + lane * Int32(2)
                    sv01 = ld_global_nc_u32(svh_ptr + col_h.to(Int64) * Int64(2))
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    for i in cutlass.range_constexpr(16):
                        r_loc = warp * Int32(16) + Int32(i)
                        r_glob = m0 + r_loc
                        if r_glob < live_rows:
                            v0, v1 = ld_shared_v2_f32_offset(base + r_loc * Int32(256) + lane * Int32(8), 0)
                            h0, h1 = _had64_pair(v0, v1, lane)
                            h0 = h0 * sv0
                            h1 = h1 * sv1
                            if cutlass.const_expr(self.out_bf16):
                                st_global_u32(
                                    o_ptr + (r_glob.to(Int64) * Int64(self.n) + col_h.to(Int64)) * Int64(2),
                                    _pack_f32x2_to_bf16x2_rn(h0, h1),
                                )
                            else:
                                st_global_v2_f32(
                                    o_ptr + (r_glob.to(Int64) * Int64(self.n) + col_h.to(Int64)) * Int64(4),
                                    h0, h1,
                                )
                    cute.arch.sync_threads()
                task += step

    @cute.kernel
    def reduce_h64_sk(
        self, scratch: cute.Tensor, payload: cute.Tensor, svh: cute.Tensor,
        output: cute.Tensor, rows: Int32, sk: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)

        n_blocks = Int32(self.n64_total)
        live_rows = load_live_rows(rows, live_rows_ptr)
        total_tasks = live_rows * n_blocks
        p_ptr = scratch.iterator.toint()
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        svh_ptr = svh.iterator.toint()
        o_ptr = output.iterator.toint()

        while task < total_tasks:
            row = task // n_blocks
            nb = task % n_blocks
            col = nb * Int32(64) + lane * Int32(2)
            t0, t1 = Float32(0.0), Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(sk * self.n) + col.to(Int64)) * Int64(4)
            for sp in cutlass.range_constexpr(sk):
                v0, v1 = ld_global_nc_v2_u32(row_base + Int64(sp * self.n * 4))
                t0 = t0 + u32_as_f32(v0)
                t1 = t1 + u32_as_f32(v1)
            rs0, rs1 = load_srow_pair(srow_ptr, col)
            t0 = _mul(t0, rs0)
            t1 = _mul(t1, rs1)
            h0, h1 = _had64_pair(t0, t1, lane)
            sv01 = ld_global_nc_u32(svh_ptr + col.to(Int64) * Int64(2))
            s0, s1 = f16x2_to_f32x2(sv01)
            h0 = h0 * s0
            h1 = h1 * s1
            if cutlass.const_expr(self.out_bf16):
                st_global_u32(
                    o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2),
                    _pack_f32x2_to_bf16x2_rn(h0, h1),
                )
            else:
                st_global_v2_f32(
                    o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                    h0, h1,
                )
            task += step

    @cute.jit
    def __call__(
        self, x: cute.Tensor, payload: cute.Tensor, suh: cute.Tensor,
        svh: cute.Tensor, scratch: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            if cutlass.const_expr(self.a8):
                ing_tasks = rows * Int32(self.n_kb128)
                self.ingress_h128_a8(x, suh, scratch, rows, live_rows_ptr).launch(
                    grid=(min((ing_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                    block=(128, 1, 1),
                    stream=stream,
                )
            elif cutlass.const_expr(not self.prerotated):
                ing_tasks = rows * Int32(self.n_kb128)
                self.ingress_h128_bf16(x, suh, scratch, rows, live_rows_ptr).launch(
                    grid=(min((ing_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                    block=(128, 1, 1),
                    stream=stream,
                )

            src = x if cutlass.const_expr(not self.a8 and self.prerotated) else scratch
            sms = max(Int32(1), cta_limit // Int32(4))
            m_tiles = (rows + Int32(63)) // Int32(64)
            tiles = m_tiles * Int32(self.n64_total)
            red_tasks = rows * Int32(self.n64_total)

            if cutlass.const_expr(self.a8):
                cap_2x = min(sms * Int32(2), cta_limit)
                if cutlass.const_expr(self.max_sk >= 4) and rows <= Int32(_PREFILL_SK_MAX_ROWS) and tiles * Int32(2) < sms:
                    self.gemm_64x64_ws_a8(payload, svh, scratch, output, rows, 4, live_rows_ptr).launch(
                        grid=(min(tiles * Int32(4), cap_2x), 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
                    self.reduce_h64_sk(scratch, payload, svh, output, rows, 4, live_rows_ptr).launch(
                        grid=(min((red_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1), block=(128, 1, 1), stream=stream,
                    )
                elif cutlass.const_expr(self.max_sk >= 2) and rows <= Int32(_PREFILL_SK_MAX_ROWS) and tiles < sms:
                    self.gemm_64x64_ws_a8(payload, svh, scratch, output, rows, 2, live_rows_ptr).launch(
                        grid=(min(tiles * Int32(2), cap_2x), 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
                    self.reduce_h64_sk(scratch, payload, svh, output, rows, 2, live_rows_ptr).launch(
                        grid=(min((red_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1), block=(128, 1, 1), stream=stream,
                    )
                else:
                    self.gemm_64x64_ws_a8(payload, svh, scratch, output, rows, 1, live_rows_ptr).launch(
                        grid=(min(tiles, cap_2x), 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
            else:
                if cutlass.const_expr(self.max_sk >= 4) and rows <= Int32(_PREFILL_SK_MAX_ROWS) and tiles * Int32(2) < sms:
                    self.gemm_64x64_a16(payload, src, svh, scratch, output, rows, 4, live_rows_ptr).launch(
                        grid=(min(tiles * Int32(4), cta_limit), 1, 1), block=(128, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
                    self.reduce_h64_sk(scratch, payload, svh, output, rows, 4, live_rows_ptr).launch(
                        grid=(min((red_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1), block=(128, 1, 1), stream=stream,
                    )
                elif cutlass.const_expr(self.max_sk >= 2) and rows <= Int32(_PREFILL_SK_MAX_ROWS) and tiles < sms:
                    self.gemm_64x64_a16(payload, src, svh, scratch, output, rows, 2, live_rows_ptr).launch(
                        grid=(min(tiles * Int32(2), cta_limit), 1, 1), block=(128, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
                    self.reduce_h64_sk(scratch, payload, svh, output, rows, 2, live_rows_ptr).launch(
                        grid=(min((red_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1), block=(128, 1, 1), stream=stream,
                    )
                else:
                    self.gemm_64x64_a16(payload, src, svh, scratch, output, rows, 1, live_rows_ptr).launch(
                        grid=(min(tiles, cta_limit), 1, 1), block=(128, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )


# ---------------------------------------------------------------------------
# Class B: fq6 vision (rot_in=16|128, rot_out=1, arbitrary K%16==0, N%16==0)
# ---------------------------------------------------------------------------

class Fitq2Fq6Vision:
    """Native packed ``fq6`` (``rot_in in (16, 128), rot_out=1``) CuTe DSL engine for vision towers.

    - ``precision='a8'``: warp-specialized ``BM=128, BN=128, BK=64`` (128 prod + 256 cons, 128 IMMAs
      per K128 rescale, zero duplicate ``fq6`` decode) and warp-specialized ``BM=64, BN=64, BK=64``
      (128 prod + 128 cons, 2 CTAs/SM, adaptive split-K at low M).
    - ``precision='a16'``: ``BM=64/128, BN=64, BK=64`` BF16 MMA pipeline with optional fused bias.
    """

    def __init__(
        self,
        k: int,
        n: int,
        rot_in: int = 128,
        max_rows: int = 4096,
        *,
        precision: str = "a8",
        output_dtype: str = "bf16",
        has_bias: bool = False,
        split_rows: int = _VISION_SK_MAX_ROWS,
    ):
        if k <= 0 or n <= 0 or k % 16 != 0 or n % 16 != 0:
            raise ValueError(f"fq6 vision requires positive K%16==0, N%16==0, got K={k}, N={n}")
        if rot_in not in (16, 128) or k % rot_in != 0:
            raise ValueError(f"fq6 vision requires rot_in in (16, 128) dividing K, got rot_in={rot_in}, K={k}")
        if precision not in ("a16", "a8"):
            raise ValueError(f"precision must be 'a16' or 'a8', got {precision!r}")
        if output_dtype not in ("bf16", "f32"):
            raise ValueError(f"output_dtype must be 'bf16' or 'f32', got {output_dtype!r}")
        self.k = k
        self.n = n
        self.rot_in = rot_in
        self.max_rows = max_rows
        self.a8 = precision == "a8"
        self.out_bf16 = output_dtype == "bf16"
        self.has_bias = has_bias
        self.split_rows = max(split_rows, _VISION_SK_MAX_ROWS)
        self.k16_total = k // 16
        self.n16_total = n // 16
        self.k_pad128 = ((k + 127) // 128) * 128
        self.n_kb128 = self.k_pad128 // 128
        self.k_pad64 = ((k + 63) // 64) * 64
        self.k64_total = self.k_pad64 // 64
        self.n64_total = (self.n16_total + 3) // 4
        self.n128_total = (self.n16_total + 7) // 8
        self.row_scale_offset = self.k16_total * self.n16_total * 192
        self.max_sk = 4 if self.n_kb128 >= 4 else (2 if self.n_kb128 >= 2 else 1)

        # A16 SMEM layouts
        self.b_stage_bytes = 4 * 4 * 192  # 3072 B
        self.stages_64 = 3
        self.a64_bytes = 64 * 128
        self.stage64_bytes = self.a64_bytes + self.b_stage_bytes
        self.smem64_bytes = self.stages_64 * self.stage64_bytes

        self.stages_128 = 2
        self.a128_bytes = 128 * 128
        self.stage128_bytes = self.a128_bytes + self.b_stage_bytes
        self.smem128_bytes = self.stages_128 * self.stage128_bytes

    @property
    def exact_row_cap(self) -> int:
        return self.max_rows

    def _storage(self, num_bytes: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, num_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def _part_bytes(self, rows: Int32) -> Int64:
        if cutlass.const_expr(self.max_sk == 1):
            return Int64(0)
        sk_rows = min(rows, Int32(self.split_rows))
        raw = sk_rows.to(Int64) * Int64(self.max_sk * self.n * 4)
        return ((raw + Int64(255)) // Int64(256)) * Int64(256)

    @cute.kernel
    def ingress_rot_a8(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Fused H_{rot_in}(F32(x) * F32(suh)) -> natural INT8 A_q[rows, K_pad128] + per-(row, K128) a_scale."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)

        live_rows = load_live_rows(rows, live_rows_ptr)
        part_bytes = self._part_bytes(rows)
        aq_bytes = ((rows.to(Int64) * Int64(self.k_pad128) + Int64(255)) // Int64(256)) * Int64(256)
        aq_ptr = scratch.iterator.toint() + part_bytes
        asc_ptr = aq_ptr + aq_bytes
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()

        k128_blocks = Int32(self.n_kb128)
        total_tasks = live_rows * k128_blocks

        while task < total_tasks:
            row = task // k128_blocks
            kb128 = task % k128_blocks
            col = kb128 * Int32(128) + lane * Int32(4)

            h0, h1, h2, h3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if cutlass.const_expr(self.rot_in == 128):
                col_b2 = col.to(Int64) * Int64(2)
                x01, x23 = ld_global_nc_v2_u32(x_ptr + row.to(Int64) * Int64(self.k * 2) + col_b2)
                sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                f0, f1 = _bf16x2_to_f32x2(x01)
                f2, f3 = _bf16x2_to_f32x2(x23)
                s0, s1 = f16x2_to_f32x2(sh01)
                s2, s3 = f16x2_to_f32x2(sh23)
                h0, h1, h2, h3 = _w4a8_had128_quad(_mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3), lane)
            else:
                v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if col < Int32(self.k):
                    col_b2 = col.to(Int64) * Int64(2)
                    x01, x23 = ld_global_nc_v2_u32(x_ptr + row.to(Int64) * Int64(self.k * 2) + col_b2)
                    sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                    f0, f1 = _bf16x2_to_f32x2(x01)
                    f2, f3 = _bf16x2_to_f32x2(x23)
                    s0, s1 = f16x2_to_f32x2(sh01)
                    s2, s3 = f16x2_to_f32x2(sh23)
                    v0, v1, v2, v3 = _mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3)
                h0, h1, h2, h3 = _had16_quad(v0, v1, v2, v3, lane)

            amax = _fmax_abs_f32(Float32(0.0), h0)
            amax = _fmax_abs_f32(amax, h1)
            amax = _fmax_abs_f32(amax, h2)
            amax = _fmax_abs_f32(amax, h3)
            for si in cutlass.range_constexpr(5):
                amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
            amax = _fmax_f32(amax, Float32(1e-8))
            inv = a8_inv127(amax)
            q4 = f32x4_to_s8x4(h0, h1, h2, h3, inv)
            st_global_u32(aq_ptr + row.to(Int64) * Int64(self.k_pad128) + col.to(Int64), q4)
            if lane == Int32(0):
                st_global_f32(
                    asc_ptr + (kb128.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                    amax * Float32(1.0 / 127.0),
                )
            task += step

    @cute.kernel
    def ingress_rot_a16(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Fused H_{rot_in}(F32(x) * F32(suh)) -> BF16 in FITQ 2.0 A16 producer order [rows, K_pad64]."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)

        live_rows = load_live_rows(rows, live_rows_ptr)
        rot_ptr = scratch.iterator.toint() + self._part_bytes(rows)
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()

        k128_blocks = Int32((self.k_pad64 + 127) // 128)
        total_tasks = live_rows * k128_blocks

        while task < total_tasks:
            row = task // k128_blocks
            kb128 = task % k128_blocks
            col = kb128 * Int32(128) + lane * Int32(4)

            h0, h1, h2, h3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if cutlass.const_expr(self.rot_in == 128):
                col_b2 = col.to(Int64) * Int64(2)
                x01, x23 = ld_global_nc_v2_u32(x_ptr + row.to(Int64) * Int64(self.k * 2) + col_b2)
                sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                f0, f1 = _bf16x2_to_f32x2(x01)
                f2, f3 = _bf16x2_to_f32x2(x23)
                s0, s1 = f16x2_to_f32x2(sh01)
                s2, s3 = f16x2_to_f32x2(sh23)
                h0, h1, h2, h3 = _w4a8_had128_quad(_mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3), lane)
            else:
                v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if col < Int32(self.k):
                    col_b2 = col.to(Int64) * Int64(2)
                    x01, x23 = ld_global_nc_v2_u32(x_ptr + row.to(Int64) * Int64(self.k * 2) + col_b2)
                    sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                    f0, f1 = _bf16x2_to_f32x2(x01)
                    f2, f3 = _bf16x2_to_f32x2(x23)
                    s0, s1 = f16x2_to_f32x2(sh01)
                    s2, s3 = f16x2_to_f32x2(sh23)
                    v0, v1, v2, v3 = _mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3)
                h0, h1, h2, h3 = _had16_quad(v0, v1, v2, v3, lane)

            if col < Int32(self.k_pad64):
                row_off = (row.to(Int64) * Int64(self.k_pad64) + col.to(Int64)) * Int64(2)
                lo = rot_ptr + row_off - ((lane & Int32(3)) * Int32(4)).to(Int64)
                st_global_u32(lo, _pack_f32x2_to_bf16x2_rn(h0, h1))
                st_global_u32(lo + Int64(16), _pack_f32x2_to_bf16x2_rn(h2, h3))
            task += step

    @cute.jit
    def _prefetch_fq6_ws128_k32(
        self, raw_w: cute.Tensor, p_n0: Int64, n1_off: Int64, fine_delta: Int64, k16_0: Int32,
    ):
        """Branchless 4-tile (8 x ld.global.nc.v2.u32) prefetch burst for WS128 K32."""
        k_stride = Int64(self.n16_total * 192)
        if cutlass.const_expr(self.k % 128 == 0):
            p0 = p_n0 + k16_0.to(Int64) * k_stride
            p1 = p0 + k_stride
        else:
            p0 = p_n0 + min(k16_0, Int32(self.k16_total - 1)).to(Int64) * k_stride
            p1 = p_n0 + min(k16_0 + Int32(1), Int32(self.k16_total - 1)).to(Int64) * k_stride
        raw_w[0, 0], raw_w[0, 1] = ld_global_nc_v2_u32(p0)
        raw_w[0, 2], raw_w[0, 3] = ld_global_nc_v2_u32(p0 + fine_delta)
        raw_w[1, 0], raw_w[1, 1] = ld_global_nc_v2_u32(p0 + n1_off)
        raw_w[1, 2], raw_w[1, 3] = ld_global_nc_v2_u32(p0 + n1_off + fine_delta)
        raw_w[2, 0], raw_w[2, 1] = ld_global_nc_v2_u32(p1)
        raw_w[2, 2], raw_w[2, 3] = ld_global_nc_v2_u32(p1 + fine_delta)
        raw_w[3, 0], raw_w[3, 1] = ld_global_nc_v2_u32(p1 + n1_off)
        raw_w[3, 2], raw_w[3, 3] = ld_global_nc_v2_u32(p1 + n1_off + fine_delta)

    @cute.jit
    def _decode_store_fq6_ws128_k32(
        self, cur_w: cute.Tensor, k16_0: Int32, n0_ok: Int32, n1_ok: Int32,
        consts, dst_base: Int32, dst_off: cutlass.Constexpr,
    ):
        for j in cutlass.range_constexpr(2):
            w0_h0, w0_h1 = fitq2_split_decode(
                cur_w[j, 0], cur_w[j, 1], cur_w[j, 2], cur_w[j, 3], consts, FITQ_Q4K6, "s8",
            )
            w1_h0, w1_h1 = fitq2_split_decode(
                cur_w[2 + j, 0], cur_w[2 + j, 1], cur_w[2 + j, 2], cur_w[2 + j, 3], consts, FITQ_Q4K6, "s8",
            )
            if cutlass.const_expr(self.k % 128 != 0 or self.n % 128 != 0):
                nj_ok = n0_ok if cutlass.const_expr(j == 0) else n1_ok
                if cutlass.const_expr(self.k % 128 != 0):
                    if not (k16_0 < Int32(self.k16_total) and nj_ok > Int32(0)):
                        w0_h0, w0_h1 = Uint32(0), Uint32(0)
                    if not (k16_0 + Int32(1) < Int32(self.k16_total) and nj_ok > Int32(0)):
                        w1_h0, w1_h1 = Uint32(0), Uint32(0)
                else:
                    if nj_ok == Int32(0):
                        w0_h0, w0_h1, w1_h0, w1_h1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            _st_shared_v4_u32_offset(dst_base, dst_off + j * 512, w0_h0, w1_h0, w0_h1, w1_h1)

    @cute.jit
    def _prefetch_fq6_ws64_k32(
        self, raw_w: cute.Tensor, p_n: Int64, fine_delta: Int64, k16_0: Int32,
    ):
        """Branchless 2-tile (4 x ld.global.nc.v2.u32) prefetch burst for WS64 K32."""
        k_stride = Int64(self.n16_total * 192)
        if cutlass.const_expr(self.k % 128 == 0):
            ko0 = k16_0.to(Int64) * k_stride
            ko1 = ko0 + k_stride
        else:
            ko0 = min(k16_0, Int32(self.k16_total - 1)).to(Int64) * k_stride
            ko1 = min(k16_0 + Int32(1), Int32(self.k16_total - 1)).to(Int64) * k_stride
        raw_w[0, 0], raw_w[0, 1] = ld_global_nc_v2_u32(p_n + ko0)
        raw_w[0, 2], raw_w[0, 3] = ld_global_nc_v2_u32(p_n + ko0 + fine_delta)
        raw_w[1, 0], raw_w[1, 1] = ld_global_nc_v2_u32(p_n + ko1)
        raw_w[1, 2], raw_w[1, 3] = ld_global_nc_v2_u32(p_n + ko1 + fine_delta)

    @cute.jit
    def _decode_store_fq6_ws64_k32(
        self, cur_w: cute.Tensor, k16_0: Int32, n_ok: Int32,
        consts, dst_base: Int32, dst_off: cutlass.Constexpr,
    ):
        w0_h0, w0_h1 = fitq2_split_decode(
            cur_w[0, 0], cur_w[0, 1], cur_w[0, 2], cur_w[0, 3], consts, FITQ_Q4K6, "s8",
        )
        w1_h0, w1_h1 = fitq2_split_decode(
            cur_w[1, 0], cur_w[1, 1], cur_w[1, 2], cur_w[1, 3], consts, FITQ_Q4K6, "s8",
        )
        if cutlass.const_expr(self.k % 128 != 0 or self.n % 64 != 0):
            if cutlass.const_expr(self.k % 128 != 0):
                if not (k16_0 < Int32(self.k16_total) and n_ok > Int32(0)):
                    w0_h0, w0_h1 = Uint32(0), Uint32(0)
                if not (k16_0 + Int32(1) < Int32(self.k16_total) and n_ok > Int32(0)):
                    w1_h0, w1_h1 = Uint32(0), Uint32(0)
            else:
                if n_ok == Int32(0):
                    w0_h0, w0_h1, w1_h0, w1_h1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        _st_shared_v4_u32_offset(dst_base, dst_off, w0_h0, w1_h0, w0_h1, w1_h1)

    @cute.jit
    def _imma_128_half_j(
        self, iacc: cute.Tensor, a_frag: cute.Tensor,
        b0: Uint32, b1: Uint32, b2: Uint32, b3: Uint32,
        j: cutlass.Constexpr,
        load_next_a: cutlass.Constexpr, a_next_base: Int32, a_next_off: Int32,
    ):
        n0, n1 = 2 * j, 2 * j + 1
        for m_loc in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3]
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3],
                a0, a1, a2, a3, b0, b1,
            )
            iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3],
                a0, a1, a2, a3, b2, b3,
            )
            iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3] = d0, d1, d2, d3
            if cutlass.const_expr(load_next_a):
                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_next_base + a_next_off, m_loc * 1024)
                a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = na0, na1, na2, na3

    @cute.kernel
    def gemm_vision_ws128_a8(
        self,
        payload: cute.Tensor,
        bias: cute.Tensor,
        scratch: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Warp-specialized ``BM=128, BN=128, BK=64`` fq6 A8 GEMM (4 prod + 8 cons warps, 128 IMMAs/K128)."""
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(_WS128_SMEM_BYTES))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_WS128_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _WS128_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])

        live_rows = load_live_rows(rows, live_rows_ptr)
        if live_rows > Int32(0):
            if tid == Int32(0):
                for s in cutlass.range_constexpr(_WS128_STAGES):
                    _mbar_init(bar_full + Int32(8 * s), Int32(128))
                    _mbar_init(bar_empty + Int32(8 * s), Int32(256))
                _fence_mbar_init()
            cute.arch.sync_threads()

            part_bytes = self._part_bytes(rows)
            aq_ptr = scratch.iterator.toint() + part_bytes
            payload_ptr = payload.iterator.toint()

            m_tiles = (live_rows + Int32(127)) // Int32(128)
            n_tiles = Int32(self.n128_total)
            total_tasks = m_tiles * n_tiles
            group_m = min(m_tiles, Int32(8))

            task = Int32(cute.arch.block_idx()[0])
            step = Int32(cute.arch.grid_dim()[0])

            if tid >= Int32(256):
                cute.arch.warpgroup_reg_dealloc(_WS128_PROD_REGS)
                ptid = tid - Int32(256)
                pw = ptid >> Int32(5)
                lane = ptid & Int32(31)
                r_p = ptid >> Int32(2)
                c_p = ptid & Int32(3)
                smem_a_base = ring + r_p * Int32(64) + ((c_p ^ ((r_p >> Int32(1)) & Int32(3))) << Int32(4))
                prod_b_base = ring + Int32(_WS128_A_BYTES) + pw * Int32(1024) + lane * Int32(16)
                consts = fitq2_lane_consts(lane, FITQ_Q4K6)
                b_off_c, b_off_f = fitq2_lane_word_offsets(lane, FITQ_Q4K6)
                fine_delta = (b_off_f - b_off_c).to(Int64)
                raw_w = cute.make_rmem_tensor((4, 4), Uint32)
                cur_w = cute.make_rmem_tensor((4, 4), Uint32)

                step_k128 = Int32(0)
                started = Int32(0)
                last_stage = Int32(0)

                while task < total_tasks:
                    m_blk, nb128 = _swizzle_m_nb(task, m_tiles, n_tiles, group_m)
                    m_r0 = m_blk * Int32(128) + r_p
                    sz0 = (m_r0 < live_rows).to(Int32) * Int32(16)
                    sz1 = ((m_r0 + Int32(32)) < live_rows).to(Int32) * Int32(16)
                    sz2 = ((m_r0 + Int32(64)) < live_rows).to(Int32) * Int32(16)
                    sz3 = ((m_r0 + Int32(96)) < live_rows).to(Int32) * Int32(16)
                    x0 = aq_ptr + m_r0.to(Int64) * Int64(self.k_pad128) + (c_p * Int32(16)).to(Int64)

                    n16_0 = nb128 * Int32(8) + pw * Int32(2)
                    n16_1 = n16_0 + Int32(1)
                    if cutlass.const_expr(self.n % 128 == 0):
                        n16_0s = n16_0
                        n1_off = Int64(192)
                        n0_ok, n1_ok = Int32(1), Int32(1)
                    else:
                        n16_0s = min(n16_0, Int32(self.n16_total - 1))
                        n16_1s = min(n16_1, Int32(self.n16_total - 1))
                        n1_off = (n16_1s - n16_0s).to(Int64) * Int64(192)
                        n0_ok = (n16_0 < Int32(self.n16_total)).to(Int32)
                        n1_ok = (n16_1 < Int32(self.n16_total)).to(Int32)
                    p_n0 = payload_ptr + n16_0s.to(Int64) * Int64(192) + b_off_c.to(Int64)

                    # Prefetch kb=0, sub=0, k32=0 (4 tiles in flight)
                    self._prefetch_fq6_ws128_k32(raw_w, p_n0, n1_off, fine_delta, Int32(0))

                    for kb in cutlass.range(self.n_kb128, unroll=1):
                        pair_idx = step_k128 & Int32(1)
                        prod_parity = ((step_k128 >> Int32(1)) & Int32(1)) ^ Int32(1)
                        for sub in cutlass.range_constexpr(2):
                            stage = pair_idx * Int32(2) + Int32(sub)
                            s_off = stage * Int32(_WS128_STAGE_BYTES)
                            k16_s0 = kb * Int32(8) + Int32(sub * 4)
                            # Copy k32=0 -> cur, prefetch k32=1 BEFORE bar_empty wait
                            for t in cutlass.range_constexpr(4):
                                for wi in cutlass.range_constexpr(4):
                                    cur_w[t, wi] = raw_w[t, wi]
                            self._prefetch_fq6_ws128_k32(raw_w, p_n0, n1_off, fine_delta, k16_s0 + Int32(2))
                            _mbar_wait_ticks(bar_empty + stage * Int32(8), prod_parity)
                            _cp_async4_x4_commit(
                                smem_a_base + s_off, 0,
                                x0, x0 + Int64(32 * self.k_pad128),
                                x0 + Int64(64 * self.k_pad128), x0 + Int64(96 * self.k_pad128),
                                sub * 64, sz0, sz1, sz2, sz3,
                            )
                            self._decode_store_fq6_ws128_k32(
                                cur_w, k16_s0, n0_ok, n1_ok, consts, prod_b_base + s_off, 0,
                            )
                            # Copy k32=1 -> cur, prefetch next stage's k32=0
                            for t in cutlass.range_constexpr(4):
                                for wi in cutlass.range_constexpr(4):
                                    cur_w[t, wi] = raw_w[t, wi]
                            if cutlass.const_expr(sub == 0):
                                self._prefetch_fq6_ws128_k32(raw_w, p_n0, n1_off, fine_delta, k16_s0 + Int32(4))
                            else:
                                if kb + Int32(1) < Int32(self.n_kb128):
                                    self._prefetch_fq6_ws128_k32(raw_w, p_n0, n1_off, fine_delta, (kb + Int32(1)) * Int32(8))
                            self._decode_store_fq6_ws128_k32(
                                cur_w, k16_s0 + Int32(2), n0_ok, n1_ok, consts, prod_b_base + s_off, 4096,
                            )
                            prev_stage = (stage + Int32(3)) & Int32(3)
                            if started > Int32(0):
                                _cp_async_wait_n(1)
                                _mbar_arrive(bar_full + prev_stage * Int32(8))
                            started = Int32(1)
                            last_stage = stage
                        x0 = x0 + Int64(128)
                        step_k128 += Int32(1)
                    task += step
                if started > Int32(0):
                    _cp_async_wait_n(0)
                    _mbar_arrive(bar_full + last_stage * Int32(8))
            else:
                cute.arch.warpgroup_reg_alloc(_WS128_CONS_REGS)
                aq_bytes = ((rows.to(Int64) * Int64(self.k_pad128) + Int64(255)) // Int64(256)) * Int64(256)
                asc_ptr = aq_ptr + aq_bytes
                srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                bias_ptr = bias.iterator.toint()
                o_ptr = output.iterator.toint()
                cw = tid >> Int32(5)
                lane = tid & Int32(31)
                cw_m = cw >> Int32(2)
                cw_n = cw & Int32(3)
                l15 = lane & Int32(15)
                l_sh4 = lane >> Int32(4)
                sw_r = (l15 >> Int32(1)) & Int32(3)
                lane_r = lane >> Int32(2)
                c4 = (lane & Int32(3)) * Int32(4)

                cons_a_base0 = ring + (cw_m * Int32(64) + l15) * Int32(64) + ((l_sh4 ^ sw_r) << Int32(4))
                cons_a_base1 = ring + (cw_m * Int32(64) + l15) * Int32(64) + (((l_sh4 + Int32(2)) ^ sw_r) << Int32(4))
                cons_b_base = ring + Int32(_WS128_A_BYTES) + cw_n * Int32(1024) + lane * Int32(16)

                a_frag = cute.make_rmem_tensor((4, 4), Uint32)
                iacc = cute.make_rmem_tensor((4, 4, 4), Uint32)
                total = cute.make_rmem_tensor((4, 4, 4), Float32)
                magic = Uint32(A8_MAGIC_BITS)
                step_k128 = Int32(0)
                unit = Float32(_FQ6_UNIT_F32)

                while task < total_tasks:
                    m_blk, nb128 = _swizzle_m_nb(task, m_tiles, n_tiles, group_m)
                    row_base = m_blk * Int32(128) + cw_m * Int32(64) + lane_r
                    r_max = live_rows - Int32(1)
                    total.fill(Float32(0.0))

                    init_stage = (step_k128 & Int32(1)) * Int32(2)
                    init_s_off = init_stage * Int32(_WS128_STAGE_BYTES)
                    _mbar_wait_ticks(bar_full + init_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
                    for m_loc in cutlass.range_constexpr(4):
                        a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = (
                            ldmatrix_m8n8x4_b16_offset(cons_a_base0 + init_s_off, m_loc * 1024)
                        )
                    bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base + init_s_off, 0)

                    for kb in cutlass.range(self.n_kb128, unroll=1):
                        pair_idx = step_k128 & Int32(1)
                        cons_parity = (step_k128 >> Int32(1)) & Int32(1)
                        iacc.fill(magic)
                        for sub in cutlass.range_constexpr(2):
                            stage = pair_idx * Int32(2) + Int32(sub)
                            s_off = stage * Int32(_WS128_STAGE_BYTES)
                            bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base + s_off, 512)
                            self._imma_128_half_j(iacc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base1, Int32(0))
                            bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base + s_off, 4096)
                            self._imma_128_half_j(iacc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, 1, True, cons_a_base1, s_off)
                            if cutlass.const_expr(sub == 0):
                                n_stage = stage + Int32(1)
                                ns_off = n_stage * Int32(_WS128_STAGE_BYTES)
                                _mbar_wait_ticks(bar_full + n_stage * Int32(8), cons_parity)
                                bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base + s_off, 4608)
                                self._imma_128_half_j(iacc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base0, Int32(0))
                                bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)
                                self._imma_128_half_j(iacc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, 1, True, cons_a_base0, ns_off)
                                _mbar_arrive(bar_empty + stage * Int32(8))
                            else:
                                bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base + s_off, 4608)
                                self._imma_128_half_j(iacc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base0, Int32(0))
                                self._imma_128_half_j(iacc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, 1, False, cons_a_base0, Int32(0))
                                _mbar_arrive(bar_empty + stage * Int32(8))
                                step_k128 += Int32(1)

                        asc_kb = asc_ptr + kb.to(Int64) * rows.to(Int64) * Int64(4)
                        for m_loc in cutlass.range_constexpr(4):
                            r0 = min(row_base + Int32(m_loc * 16), r_max)
                            r1 = min(row_base + Int32(m_loc * 16 + 8), r_max)
                            s0 = ld_global_nc_f32(asc_kb + r0.to(Int64) * Int64(4))
                            s1 = ld_global_nc_f32(asc_kb + r1.to(Int64) * Int64(4))
                            for nh in cutlass.range_constexpr(4):
                                total[m_loc, nh, 0] = a8_rescale(total[m_loc, nh, 0], iacc[m_loc, nh, 0], s0)
                                total[m_loc, nh, 1] = a8_rescale(total[m_loc, nh, 1], iacc[m_loc, nh, 1], s0)
                                total[m_loc, nh, 2] = a8_rescale(total[m_loc, nh, 2], iacc[m_loc, nh, 2], s1)
                                total[m_loc, nh, 3] = a8_rescale(total[m_loc, nh, 3], iacc[m_loc, nh, 3], s1)

                        if kb + Int32(1) < Int32(self.n_kb128):
                            n_stage = (step_k128 & Int32(1)) * Int32(2)
                            ns_off = n_stage * Int32(_WS128_STAGE_BYTES)
                            _mbar_wait_ticks(bar_full + n_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
                            for m_loc in cutlass.range_constexpr(4):
                                a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = (
                                    ldmatrix_m8n8x4_b16_offset(cons_a_base0 + ns_off, m_loc * 1024)
                                )
                            bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)

                    for j in cutlass.range_constexpr(2):
                        col = nb128 * Int32(128) + cw_n * Int32(32) + Int32(j * 16) + c4
                        if col < Int32(self.n):
                            rs0, rs1, rs2, rs3 = load_srow_quad(srow_ptr, col)
                            sf0, sf1, sf2, sf3 = rs0 * unit, rs1 * unit, rs2 * unit, rs3 * unit
                            bi0, bi1, bi2, bi3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                            if cutlass.const_expr(self.has_bias):
                                b01, b23 = ld_global_nc_v2_u32(bias_ptr + col.to(Int64) * Int64(2))
                                bi0, bi1 = _bf16x2_to_f32x2(b01)
                                bi2, bi3 = _bf16x2_to_f32x2(b23)
                            for m_loc in cutlass.range_constexpr(4):
                                r0 = row_base + Int32(m_loc * 16)
                                r1 = r0 + Int32(8)
                                if r0 < live_rows:
                                    y0 = total[m_loc, 2 * j, 0] * sf0 + bi0
                                    y1 = total[m_loc, 2 * j + 1, 0] * sf1 + bi1
                                    y2 = total[m_loc, 2 * j, 1] * sf2 + bi2
                                    y3 = total[m_loc, 2 * j + 1, 1] * sf3 + bi3
                                    if cutlass.const_expr(self.out_bf16):
                                        st_global_v2_u32(
                                            o_ptr + (r0.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2),
                                            _pack_f32x2_to_bf16x2_rn(y0, y1),
                                            _pack_f32x2_to_bf16x2_rn(y2, y3),
                                        )
                                    else:
                                        st_global_v4_f32(
                                            o_ptr + (r0.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                                            y0, y1, y2, y3,
                                        )
                                if r1 < live_rows:
                                    y0 = total[m_loc, 2 * j, 2] * sf0 + bi0
                                    y1 = total[m_loc, 2 * j + 1, 2] * sf1 + bi1
                                    y2 = total[m_loc, 2 * j, 3] * sf2 + bi2
                                    y3 = total[m_loc, 2 * j + 1, 3] * sf3 + bi3
                                    if cutlass.const_expr(self.out_bf16):
                                        st_global_v2_u32(
                                            o_ptr + (r1.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2),
                                            _pack_f32x2_to_bf16x2_rn(y0, y1),
                                            _pack_f32x2_to_bf16x2_rn(y2, y3),
                                        )
                                    else:
                                        st_global_v4_f32(
                                            o_ptr + (r1.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                                            y0, y1, y2, y3,
                                        )
                    task += step

    @cute.kernel
    def gemm_vision_ws64_a8(
        self,
        payload: cute.Tensor,
        bias: cute.Tensor,
        scratch: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        sk: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Warp-specialized ``BM=64, BN=64, BK=64`` fq6 A8 GEMM (4 prod + 4 cons warps, 2 CTAs/SM)."""
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(_WS64_SMEM_BYTES))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_WS64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _WS64_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])

        live_rows = load_live_rows(rows, live_rows_ptr)
        if live_rows > Int32(0):
            if tid == Int32(0):
                for s in cutlass.range_constexpr(_WS64_STAGES):
                    _mbar_init(bar_full + Int32(8 * s), Int32(128))
                    _mbar_init(bar_empty + Int32(8 * s), Int32(128))
                _fence_mbar_init()
            cute.arch.sync_threads()

            part_bytes = self._part_bytes(rows)
            p_base = scratch.iterator.toint()
            aq_ptr = p_base + part_bytes
            aq_bytes = ((rows.to(Int64) * Int64(self.k_pad128) + Int64(255)) // Int64(256)) * Int64(256)
            asc_ptr = aq_ptr + aq_bytes
            payload_ptr = payload.iterator.toint()
            srow_ptr = payload_ptr + Int64(self.row_scale_offset)
            bias_ptr = bias.iterator.toint()
            o_ptr = output.iterator.toint()

            m_tiles = (live_rows + Int32(63)) // Int32(64)
            n_tiles = Int32(self.n64_total)
            base_tiles = m_tiles * n_tiles
            total_tasks = base_tiles * Int32(sk)
            group_m = min(m_tiles, Int32(8))
            kb_per_sk = (Int32(self.n_kb128) + Int32(sk - 1)) // Int32(sk)

            task = Int32(cute.arch.block_idx()[0])
            step = Int32(cute.arch.grid_dim()[0])

            if tid >= Int32(128):
                cute.arch.warpgroup_reg_dealloc(_WS64_PROD_REGS)
                ptid = tid - Int32(128)
                pw = ptid >> Int32(5)
                lane = ptid & Int32(31)
                r_p = ptid >> Int32(2)
                c_p = ptid & Int32(3)
                smem_a_base = ring + r_p * Int32(64) + ((c_p ^ ((r_p >> Int32(1)) & Int32(3))) << Int32(4))
                prod_b_base = ring + Int32(_WS64_A_BYTES) + pw * Int32(512) + lane * Int32(16)
                consts = fitq2_lane_consts(lane, FITQ_Q4K6)
                b_off_c, b_off_f = fitq2_lane_word_offsets(lane, FITQ_Q4K6)
                fine_delta = (b_off_f - b_off_c).to(Int64)
                raw_w = cute.make_rmem_tensor((2, 4), Uint32)
                cur_w = cute.make_rmem_tensor((2, 4), Uint32)

                step_k128 = Int32(0)
                started = Int32(0)
                last_stage = Int32(0)

                while task < total_tasks:
                    if cutlass.const_expr(sk > 1):
                        split = task % Int32(sk)
                        tile = task // Int32(sk)
                    else:
                        split = Int32(0)
                        tile = task
                    m_blk, nb64 = _swizzle_m_nb(tile, m_tiles, n_tiles, group_m)
                    kb_start = split * kb_per_sk
                    kb_end = min(kb_start + kb_per_sk, Int32(self.n_kb128))
                    if kb_start < kb_end:
                        m_r0 = m_blk * Int32(64) + r_p
                        m_r1 = m_r0 + Int32(32)
                        r0s = min(m_r0, live_rows - Int32(1))
                        r1s = min(m_r1, live_rows - Int32(1))
                        sz0 = (m_r0 < live_rows).to(Int32) * Int32(16)
                        sz1 = (m_r1 < live_rows).to(Int32) * Int32(16)
                        x0 = aq_ptr + r0s.to(Int64) * Int64(self.k_pad128) + kb_start.to(Int64) * Int64(128) + (c_p * Int32(16)).to(Int64)
                        x1 = aq_ptr + r1s.to(Int64) * Int64(self.k_pad128) + kb_start.to(Int64) * Int64(128) + (c_p * Int32(16)).to(Int64)
                        n16 = nb64 * Int32(4) + pw
                        if cutlass.const_expr(self.n % 64 == 0):
                            n16_s = n16
                            n_ok = Int32(1)
                        else:
                            n16_s = min(n16, Int32(self.n16_total - 1))
                            n_ok = (n16 < Int32(self.n16_total)).to(Int32)
                        p_n = payload_ptr + n16_s.to(Int64) * Int64(192) + b_off_c.to(Int64)

                        # Prefetch first K32 (2 tiles in flight)
                        self._prefetch_fq6_ws64_k32(raw_w, p_n, fine_delta, kb_start * Int32(8))

                        kb = kb_start
                        while kb < kb_end:
                            pair_idx = step_k128 & Int32(1)
                            prod_parity = ((step_k128 >> Int32(1)) & Int32(1)) ^ Int32(1)
                            for sub in cutlass.range_constexpr(2):
                                stage = pair_idx * Int32(2) + Int32(sub)
                                s_off = stage * Int32(_WS64_STAGE_BYTES)
                                k16_s0 = kb * Int32(8) + Int32(sub * 4)
                                # Copy k32=0 -> cur, prefetch k32=1 BEFORE bar_empty wait
                                for t in cutlass.range_constexpr(2):
                                    for wi in cutlass.range_constexpr(4):
                                        cur_w[t, wi] = raw_w[t, wi]
                                self._prefetch_fq6_ws64_k32(raw_w, p_n, fine_delta, k16_s0 + Int32(2))
                                _mbar_wait_ticks(bar_empty + stage * Int32(8), prod_parity)
                                _cp_async4_x2_commit(
                                    smem_a_base + s_off, 0,
                                    x0, x1, sub * 64, sz0, sz1,
                                )
                                self._decode_store_fq6_ws64_k32(
                                    cur_w, k16_s0, n_ok, consts, prod_b_base + s_off, 0,
                                )
                                # Copy k32=1 -> cur, prefetch next stage's k32=0
                                for t in cutlass.range_constexpr(2):
                                    for wi in cutlass.range_constexpr(4):
                                        cur_w[t, wi] = raw_w[t, wi]
                                if cutlass.const_expr(sub == 0):
                                    self._prefetch_fq6_ws64_k32(raw_w, p_n, fine_delta, k16_s0 + Int32(4))
                                else:
                                    if kb + Int32(1) < kb_end:
                                        self._prefetch_fq6_ws64_k32(raw_w, p_n, fine_delta, (kb + Int32(1)) * Int32(8))
                                self._decode_store_fq6_ws64_k32(
                                    cur_w, k16_s0 + Int32(2), n_ok, consts, prod_b_base + s_off, 2048,
                                )
                                prev_stage = (stage + Int32(3)) & Int32(3)
                                if started > Int32(0):
                                    _cp_async_wait_n(1)
                                    _mbar_arrive(bar_full + prev_stage * Int32(8))
                                started = Int32(1)
                                last_stage = stage
                            x0 = x0 + Int64(128)
                            x1 = x1 + Int64(128)
                            step_k128 += Int32(1)
                            kb += Int32(1)
                    task += step
                if started > Int32(0):
                    _cp_async_wait_n(0)
                    _mbar_arrive(bar_full + last_stage * Int32(8))
            else:
                cute.arch.warpgroup_reg_alloc(_WS64_CONS_REGS)
                cw = tid >> Int32(5)
                lane = tid & Int32(31)
                cw_m = cw >> Int32(1)
                cw_n = cw & Int32(1)
                l15 = lane & Int32(15)
                l_sh4 = lane >> Int32(4)
                sw_r = (l15 >> Int32(1)) & Int32(3)
                lane_r = lane >> Int32(2)
                c4 = (lane & Int32(3)) * Int32(4)

                cons_a_base0 = ring + (cw_m * Int32(32) + l15) * Int32(64) + ((l_sh4 ^ sw_r) << Int32(4))
                cons_a_base1 = ring + (cw_m * Int32(32) + l15) * Int32(64) + (((l_sh4 + Int32(2)) ^ sw_r) << Int32(4))
                cons_b_base = ring + Int32(_WS64_A_BYTES) + cw_n * Int32(1024) + lane * Int32(16)

                a_frag = cute.make_rmem_tensor((2, 4), Uint32)
                b0 = cute.make_rmem_tensor((2, 4), Uint32)
                b1 = cute.make_rmem_tensor((2, 4), Uint32)
                iacc = cute.make_rmem_tensor((2, 4, 4), Uint32)
                total = cute.make_rmem_tensor((2, 4, 4), Float32)
                magic = Uint32(A8_MAGIC_BITS)
                step_k128 = Int32(0)
                unit = Float32(_FQ6_UNIT_F32)

                while task < total_tasks:
                    if cutlass.const_expr(sk > 1):
                        split = task % Int32(sk)
                        tile = task // Int32(sk)
                    else:
                        split = Int32(0)
                        tile = task
                    m_blk, nb64 = _swizzle_m_nb(tile, m_tiles, n_tiles, group_m)
                    m0 = m_blk * Int32(64)
                    kb_start = split * kb_per_sk
                    kb_end = min(kb_start + kb_per_sk, Int32(self.n_kb128))
                    total.fill(Float32(0.0))

                    if kb_start < kb_end:
                        r0_0 = min(m0 + cw_m * Int32(32) + lane_r, live_rows - Int32(1))
                        r1_0 = min(m0 + cw_m * Int32(32) + Int32(8) + lane_r, live_rows - Int32(1))
                        r0_1 = min(m0 + cw_m * Int32(32) + Int32(16) + lane_r, live_rows - Int32(1))
                        r1_1 = min(m0 + cw_m * Int32(32) + Int32(24) + lane_r, live_rows - Int32(1))

                        init_stage = (step_k128 & Int32(1)) * Int32(2)
                        init_s_off = init_stage * Int32(_WS64_STAGE_BYTES)
                        _mbar_wait_ticks(bar_full + init_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
                        for m_loc in cutlass.range_constexpr(2):
                            a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = (
                                ldmatrix_m8n8x4_b16_offset(cons_a_base0 + init_s_off, m_loc * 1024)
                            )
                        b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + init_s_off, 0)
                        b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + init_s_off, 512)

                        kb = kb_start
                        while kb < kb_end:
                            pair_idx = step_k128 & Int32(1)
                            cons_parity = (step_k128 >> Int32(1)) & Int32(1)
                            iacc.fill(magic)
                            for sub in cutlass.range_constexpr(2):
                                stage = pair_idx * Int32(2) + Int32(sub)
                                s_off = stage * Int32(_WS64_STAGE_BYTES)
                                b1[0, 0], b1[0, 1], b1[0, 2], b1[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + s_off, 2048)
                                b1[1, 0], b1[1, 1], b1[1, 2], b1[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + s_off, 2560)
                                for m_loc in cutlass.range_constexpr(2):
                                    a0, a1, a2, a3 = a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3]
                                    for j in cutlass.range_constexpr(2):
                                        n0, n1 = 2 * j, 2 * j + 1
                                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                                            iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3],
                                            a0, a1, a2, a3, b0[j, 0], b0[j, 1],
                                        )
                                        iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                                            iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3],
                                            a0, a1, a2, a3, b0[j, 2], b0[j, 3],
                                        )
                                        iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3] = d0, d1, d2, d3
                                    na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cons_a_base1 + s_off, m_loc * 1024)
                                    a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = na0, na1, na2, na3
                                if cutlass.const_expr(sub == 0):
                                    n_stage = stage + Int32(1)
                                    ns_off = n_stage * Int32(_WS64_STAGE_BYTES)
                                    _mbar_wait_ticks(bar_full + n_stage * Int32(8), cons_parity)
                                    b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)
                                    b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 512)
                                    for m_loc in cutlass.range_constexpr(2):
                                        a0, a1, a2, a3 = a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3]
                                        for j in cutlass.range_constexpr(2):
                                            n0, n1 = 2 * j, 2 * j + 1
                                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                                iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3],
                                                a0, a1, a2, a3, b1[j, 0], b1[j, 1],
                                            )
                                            iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3] = d0, d1, d2, d3
                                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                                iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3],
                                                a0, a1, a2, a3, b1[j, 2], b1[j, 3],
                                            )
                                            iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3] = d0, d1, d2, d3
                                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cons_a_base0 + ns_off, m_loc * 1024)
                                        a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = na0, na1, na2, na3
                                    _mbar_arrive(bar_empty + stage * Int32(8))
                                else:
                                    for m_loc in cutlass.range_constexpr(2):
                                        a0, a1, a2, a3 = a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3]
                                        for j in cutlass.range_constexpr(2):
                                            n0, n1 = 2 * j, 2 * j + 1
                                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                                iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3],
                                                a0, a1, a2, a3, b1[j, 0], b1[j, 1],
                                            )
                                            iacc[m_loc, n0, 0], iacc[m_loc, n0, 1], iacc[m_loc, n0, 2], iacc[m_loc, n0, 3] = d0, d1, d2, d3
                                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                                iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3],
                                                a0, a1, a2, a3, b1[j, 2], b1[j, 3],
                                            )
                                            iacc[m_loc, n1, 0], iacc[m_loc, n1, 1], iacc[m_loc, n1, 2], iacc[m_loc, n1, 3] = d0, d1, d2, d3
                                    _mbar_arrive(bar_empty + stage * Int32(8))
                                    step_k128 += Int32(1)
                                    if kb + Int32(1) < kb_end:
                                        n_stage = (step_k128 & Int32(1)) * Int32(2)
                                        ns_off = n_stage * Int32(_WS64_STAGE_BYTES)
                                        _mbar_wait_ticks(bar_full + n_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
                                        b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)
                                        b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 512)
                                        for m_loc in cutlass.range_constexpr(2):
                                            a_frag[m_loc, 0], a_frag[m_loc, 1], a_frag[m_loc, 2], a_frag[m_loc, 3] = (
                                                ldmatrix_m8n8x4_b16_offset(cons_a_base0 + ns_off, m_loc * 1024)
                                            )

                            asc_kb = asc_ptr + kb.to(Int64) * rows.to(Int64) * Int64(4)
                            sc0_0 = ld_global_nc_f32(asc_kb + r0_0.to(Int64) * Int64(4))
                            sc1_0 = ld_global_nc_f32(asc_kb + r1_0.to(Int64) * Int64(4))
                            sc0_1 = ld_global_nc_f32(asc_kb + r0_1.to(Int64) * Int64(4))
                            sc1_1 = ld_global_nc_f32(asc_kb + r1_1.to(Int64) * Int64(4))
                            for nh in cutlass.range_constexpr(4):
                                total[0, nh, 0] = a8_rescale(total[0, nh, 0], iacc[0, nh, 0], sc0_0)
                                total[0, nh, 1] = a8_rescale(total[0, nh, 1], iacc[0, nh, 1], sc0_0)
                                total[0, nh, 2] = a8_rescale(total[0, nh, 2], iacc[0, nh, 2], sc1_0)
                                total[0, nh, 3] = a8_rescale(total[0, nh, 3], iacc[0, nh, 3], sc1_0)
                                total[1, nh, 0] = a8_rescale(total[1, nh, 0], iacc[1, nh, 0], sc0_1)
                                total[1, nh, 1] = a8_rescale(total[1, nh, 1], iacc[1, nh, 1], sc0_1)
                                total[1, nh, 2] = a8_rescale(total[1, nh, 2], iacc[1, nh, 2], sc1_1)
                                total[1, nh, 3] = a8_rescale(total[1, nh, 3], iacc[1, nh, 3], sc1_1)
                            kb += Int32(1)

                    for j in cutlass.range_constexpr(2):
                        col = nb64 * Int32(64) + cw_n * Int32(32) + Int32(j * 16) + c4
                        if col < Int32(self.n):
                            if cutlass.const_expr(sk > 1):
                                for m_loc in cutlass.range_constexpr(2):
                                    r0 = m0 + cw_m * Int32(32) + Int32(m_loc * 16) + lane_r
                                    r1 = r0 + Int32(8)
                                    if r0 < live_rows:
                                        p0 = p_base + (
                                            (r0.to(Int64) * Int64(sk) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                                        ) * Int64(4)
                                        st_global_v4_f32(p0, total[m_loc, 2 * j, 0], total[m_loc, 2 * j + 1, 0],
                                                         total[m_loc, 2 * j, 1], total[m_loc, 2 * j + 1, 1])
                                    if r1 < live_rows:
                                        p1 = p_base + (
                                            (r1.to(Int64) * Int64(sk) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                                        ) * Int64(4)
                                        st_global_v4_f32(p1, total[m_loc, 2 * j, 2], total[m_loc, 2 * j + 1, 2],
                                                         total[m_loc, 2 * j, 3], total[m_loc, 2 * j + 1, 3])
                            else:
                                rs0, rs1, rs2, rs3 = load_srow_quad(srow_ptr, col)
                                sf0, sf1, sf2, sf3 = rs0 * unit, rs1 * unit, rs2 * unit, rs3 * unit
                                bi0, bi1, bi2, bi3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                                if cutlass.const_expr(self.has_bias):
                                    b01, b23 = ld_global_nc_v2_u32(bias_ptr + col.to(Int64) * Int64(2))
                                    bi0, bi1 = _bf16x2_to_f32x2(b01)
                                    bi2, bi3 = _bf16x2_to_f32x2(b23)
                                for m_loc in cutlass.range_constexpr(2):
                                    r0 = m0 + cw_m * Int32(32) + Int32(m_loc * 16) + lane_r
                                    r1 = r0 + Int32(8)
                                    if r0 < live_rows:
                                        y0 = total[m_loc, 2 * j, 0] * sf0 + bi0
                                        y1 = total[m_loc, 2 * j + 1, 0] * sf1 + bi1
                                        y2 = total[m_loc, 2 * j, 1] * sf2 + bi2
                                        y3 = total[m_loc, 2 * j + 1, 1] * sf3 + bi3
                                        if cutlass.const_expr(self.out_bf16):
                                            st_global_v2_u32(
                                                o_ptr + (r0.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2),
                                                _pack_f32x2_to_bf16x2_rn(y0, y1),
                                                _pack_f32x2_to_bf16x2_rn(y2, y3),
                                            )
                                        else:
                                            st_global_v4_f32(
                                                o_ptr + (r0.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                                                y0, y1, y2, y3,
                                            )
                                    if r1 < live_rows:
                                        y0 = total[m_loc, 2 * j, 2] * sf0 + bi0
                                        y1 = total[m_loc, 2 * j + 1, 2] * sf1 + bi1
                                        y2 = total[m_loc, 2 * j, 3] * sf2 + bi2
                                        y3 = total[m_loc, 2 * j + 1, 3] * sf3 + bi3
                                        if cutlass.const_expr(self.out_bf16):
                                            st_global_v2_u32(
                                                o_ptr + (r1.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2),
                                                _pack_f32x2_to_bf16x2_rn(y0, y1),
                                                _pack_f32x2_to_bf16x2_rn(y2, y3),
                                            )
                                        else:
                                            st_global_v4_f32(
                                                o_ptr + (r1.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                                                y0, y1, y2, y3,
                                            )
                    task += step

    @cute.jit
    def _copy_fq6_b_stage(
        self, sb: Int32, payload_ptr: Int64, k64: Int32, nb64: Int32,
        warp: Int32, lane: Int32, num_warps: cutlass.Constexpr,
    ):
        k16_base = k64 * Int32(4)
        if cutlass.const_expr(num_warps == 8):
            n_loc = warp & Int32(3)
            half = warp >> Int32(2)
            n16_glob = nb64 * Int32(4) + n_loc
            n_ok = (n16_glob < Int32(self.n16_total)).to(Int32)
            n16_safe = min(n16_glob, Int32(self.n16_total - 1))
            if lane < Int32(24):
                p = half * Int32(24) + lane
                k_loc = p // Int32(12)
                ch = p - k_loc * Int32(12)
                k_glob = k16_base + k_loc
                pred = n_ok & (k_glob < Int32(self.k16_total)).to(Int32)
                k_safe = min(k_glob, Int32(self.k16_total - 1))
                sa = sb + (k_loc * Int32(4) + n_loc) * Int32(192) + ch * Int32(16)
                tile = k_safe.to(Int64) * Int64(self.n16_total) + n16_safe.to(Int64)
                ga = payload_ptr + tile * Int64(192) + (ch * Int32(16)).to(Int64)
                _cp_async4_zfill_pred(sa, ga, pred)
        else:
            n16_glob = nb64 * Int32(4) + warp
            n_ok = (n16_glob < Int32(self.n16_total)).to(Int32)
            n16_safe = min(n16_glob, Int32(self.n16_total - 1))

            k_loc0 = lane // Int32(12)
            ch0 = lane - k_loc0 * Int32(12)
            k_glob0 = k16_base + k_loc0
            pred0 = n_ok & (k_glob0 < Int32(self.k16_total)).to(Int32)
            k_safe0 = min(k_glob0, Int32(self.k16_total - 1))
            sa0 = sb + (k_loc0 * Int32(4) + warp) * Int32(192) + ch0 * Int32(16)
            tile0 = k_safe0.to(Int64) * Int64(self.n16_total) + n16_safe.to(Int64)
            ga0 = payload_ptr + tile0 * Int64(192) + (ch0 * Int32(16)).to(Int64)
            _cp_async4_zfill_pred(sa0, ga0, pred0)

            if lane < Int32(16):
                p1 = lane + Int32(32)
                k_loc1 = p1 // Int32(12)
                ch1 = p1 - k_loc1 * Int32(12)
                k_glob1 = k16_base + k_loc1
                pred1 = n_ok & (k_glob1 < Int32(self.k16_total)).to(Int32)
                k_safe1 = min(k_glob1, Int32(self.k16_total - 1))
                sa1 = sb + (k_loc1 * Int32(4) + warp) * Int32(192) + ch1 * Int32(16)
                tile1 = k_safe1.to(Int64) * Int64(self.n16_total) + n16_safe.to(Int64)
                ga1 = payload_ptr + tile1 * Int64(192) + (ch1 * Int32(16)).to(Int64)
                _cp_async4_zfill_pred(sa1, ga1, pred1)

    @cute.kernel
    def gemm_vision_a16(
        self,
        payload: cute.Tensor,
        bias: cute.Tensor,
        scratch: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        bm: cutlass.Constexpr,
        sk: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """``BM=64`` (4 warps) or ``BM=128`` (8 warps), ``BN=64, BK=64`` fq6 BF16 MMA GEMM."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])

        live_rows = load_live_rows(rows, live_rows_ptr)
        if live_rows > Int32(0):
            m_warps = 2 if bm == 128 else 1
            num_warps = 4 * m_warps
            num_threads = 32 * num_warps
            m_blocks = 4
            m_warp = warp >> Int32(2)
            n_warp = warp & Int32(3)
            stages = self.stages_128 if bm == 128 else self.stages_64
            a_stage_bytes = self.a128_bytes if bm == 128 else self.a64_bytes
            stage_bytes = self.stage128_bytes if bm == 128 else self.stage64_bytes
            smem_bytes = self.smem128_bytes if bm == 128 else self.smem64_bytes
            a_chunks = (bm * 128) // (num_threads * 16)

            smem = cutlass_utils.SmemAllocator()
            storage = smem.allocate(self._storage(smem_bytes))
            base = shared_ptr_to_u32(storage.buf.data_ptr())

            part_bytes = self._part_bytes(rows)
            p_base = scratch.iterator.toint()
            rot_ptr = p_base + part_bytes
            payload_ptr = payload.iterator.toint()
            srow_ptr = payload_ptr + Int64(self.row_scale_offset)
            bias_ptr = bias.iterator.toint()
            o_ptr = output.iterator.toint()

            m_tiles = (live_rows + Int32(bm - 1)) // Int32(bm)
            n_tiles = Int32(self.n64_total)
            base_tiles = m_tiles * n_tiles
            total_tasks = base_tiles * Int32(sk)
            group_m = min(m_tiles, Int32(8))

            l15 = lane & Int32(15)
            l_sh4 = lane >> Int32(4)
            lane_r = lane >> Int32(2)
            c4 = (lane & Int32(3)) * Int32(4)
            consts = fitq2_lane_consts(lane, FITQ_Q4K6)
            b_off_c, b_off_f = fitq2_lane_word_offsets(lane, FITQ_Q4K6)
            k64_per_sk = (Int32(self.k64_total) + Int32(sk - 1)) // Int32(sk)
            a_lane_base = (m_warp * Int32(64) + l15) * Int32(128)
            sw_r = l15 & Int32(7)

            while task < total_tasks:
                if cutlass.const_expr(sk > 1):
                    split = task % Int32(sk)
                    tile = task // Int32(sk)
                else:
                    split = Int32(0)
                    tile = task
                m_blk, nb64 = _swizzle_m_nb(tile, m_tiles, n_tiles, group_m)
                m0 = m_blk * Int32(bm)
                m_w0 = m0 + m_warp * Int32(64)
                n16_glob = nb64 * Int32(4) + n_warp
                n_active = n16_glob < Int32(self.n16_total)

                k64_start = split * k64_per_sk
                k64_end = min(k64_start + k64_per_sk, Int32(self.k64_total))
                k64_count = k64_end - k64_start

                total = cute.make_rmem_tensor((m_blocks, 2, 4), Float32)
                total.fill(Float32(0.0))

                if k64_count > Int32(0):
                    for st in cutlass.range_constexpr(stages - 1):
                        k64 = k64_start + Int32(st)
                        if k64 < k64_end:
                            s_base = base + Int32(st * stage_bytes)
                            for i in cutlass.range_constexpr(a_chunks):
                                idx = tid + Int32(i * num_threads)
                                r = idx >> Int32(3)
                                c16 = idx & Int32(7)
                                sa = s_base + r * Int32(128) + ((c16 ^ (r & Int32(7))) << Int32(4))
                                r_safe = min(m0 + r, live_rows - Int32(1))
                                ga = rot_ptr + (r_safe.to(Int64) * Int64(self.k_pad64) + k64.to(Int64) * Int64(64)) * Int64(2) + (c16 * Int32(16)).to(Int64)
                                _cp_async4_zfill_pred(sa, ga, (m0 + r < live_rows).to(Int32))
                            self._copy_fq6_b_stage(s_base + Int32(a_stage_bytes), payload_ptr, k64, nb64, warp, lane, num_warps)
                        _cp_async_commit()

                    for ki in cutlass.range(k64_count, unroll=1):
                        k64_cur = k64_start + ki
                        k64_next = k64_cur + Int32(stages - 1)
                        s_wr = base + ((ki + Int32(stages - 1)) % Int32(stages)) * Int32(stage_bytes)
                        if k64_next < k64_end:
                            for i in cutlass.range_constexpr(a_chunks):
                                idx = tid + Int32(i * num_threads)
                                r = idx >> Int32(3)
                                c16 = idx & Int32(7)
                                sa = s_wr + r * Int32(128) + ((c16 ^ (r & Int32(7))) << Int32(4))
                                r_safe = min(m0 + r, live_rows - Int32(1))
                                ga = rot_ptr + (r_safe.to(Int64) * Int64(self.k_pad64) + k64_next.to(Int64) * Int64(64)) * Int64(2) + (c16 * Int32(16)).to(Int64)
                                _cp_async4_zfill_pred(sa, ga, (m0 + r < live_rows).to(Int32))
                            self._copy_fq6_b_stage(s_wr + Int32(a_stage_bytes), payload_ptr, k64_next, nb64, warp, lane, num_warps)
                        _cp_async_commit()
                        _cp_async_wait_n(stages - 1)
                        cute.arch.sync_threads()

                        if n_active:
                            s_rd = base + (ki % Int32(stages)) * Int32(stage_bytes)
                            sb_rd = s_rd + Int32(a_stage_bytes) + n_warp * Int32(192)
                            for k16 in cutlass.range_constexpr(4):
                                k16_glob = k64_cur * Int32(4) + Int32(k16)
                                if k16_glob < Int32(self.k16_total):
                                    tb = sb_rd + Int32(k16 * 768)
                                    c0, c1 = ld_shared_v2_u32(tb + b_off_c)
                                    f0, f1 = ld_shared_v2_u32(tb + b_off_f)
                                    b0, b1, b2, b3 = fitq2_split_decode(c0, c1, f0, f1, consts, FITQ_Q4K6, "bf16_i2f")
                                    col_sw = ((Int32(2 * k16) + l_sh4) ^ sw_r) << Int32(4)
                                    a_k16 = s_rd + a_lane_base + col_sw
                                    for mb in cutlass.range_constexpr(m_blocks):
                                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_k16 + Int32(mb * 16 * 128))
                                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                            total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1,
                                        )
                                        total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                            total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3,
                                        )
                                        total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = d0, d1, d2, d3
                        cute.arch.sync_threads()
                    _cp_async_wait_n(0)
                    cute.arch.sync_threads()

                if n_active:
                    col = n16_glob * Int32(16) + c4
                    if cutlass.const_expr(sk > 1):
                        for mb in cutlass.range_constexpr(m_blocks):
                            r0 = m_w0 + Int32(mb * 16) + lane_r
                            r1 = r0 + Int32(8)
                            if r0 < live_rows:
                                p0 = p_base + (
                                    (r0.to(Int64) * Int64(sk) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                                ) * Int64(4)
                                st_global_v4_f32(p0, total[mb, 0, 0], total[mb, 1, 0], total[mb, 0, 1], total[mb, 1, 1])
                            if r1 < live_rows:
                                p1 = p_base + (
                                    (r1.to(Int64) * Int64(sk) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                                ) * Int64(4)
                                st_global_v4_f32(p1, total[mb, 0, 2], total[mb, 1, 2], total[mb, 0, 3], total[mb, 1, 3])
                    else:
                        rs0, rs1, rs2, rs3 = load_srow_quad(srow_ptr, col)
                        unit = Float32(_FQ6_UNIT_F32)
                        sf0, sf1, sf2, sf3 = rs0 * unit, rs1 * unit, rs2 * unit, rs3 * unit
                        bi0, bi1, bi2, bi3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                        if cutlass.const_expr(self.has_bias):
                            b01, b23 = ld_global_nc_v2_u32(bias_ptr + col.to(Int64) * Int64(2))
                            bi0, bi1 = _bf16x2_to_f32x2(b01)
                            bi2, bi3 = _bf16x2_to_f32x2(b23)
                        for mb in cutlass.range_constexpr(m_blocks):
                            r0 = m_w0 + Int32(mb * 16) + lane_r
                            r1 = r0 + Int32(8)
                            if r0 < live_rows:
                                y0 = total[mb, 0, 0] * sf0 + bi0
                                y1 = total[mb, 1, 0] * sf1 + bi1
                                y2 = total[mb, 0, 1] * sf2 + bi2
                                y3 = total[mb, 1, 1] * sf3 + bi3
                                if cutlass.const_expr(self.out_bf16):
                                    st_global_v2_u32(
                                        o_ptr + (r0.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2),
                                        _pack_f32x2_to_bf16x2_rn(y0, y1),
                                        _pack_f32x2_to_bf16x2_rn(y2, y3),
                                    )
                                else:
                                    st_global_v4_f32(
                                        o_ptr + (r0.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                                        y0, y1, y2, y3,
                                    )
                            if r1 < live_rows:
                                y0 = total[mb, 0, 2] * sf0 + bi0
                                y1 = total[mb, 1, 2] * sf1 + bi1
                                y2 = total[mb, 0, 3] * sf2 + bi2
                                y3 = total[mb, 1, 3] * sf3 + bi3
                                if cutlass.const_expr(self.out_bf16):
                                    st_global_v2_u32(
                                        o_ptr + (r1.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2),
                                        _pack_f32x2_to_bf16x2_rn(y0, y1),
                                        _pack_f32x2_to_bf16x2_rn(y2, y3),
                                    )
                                else:
                                    st_global_v4_f32(
                                        o_ptr + (r1.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                                        y0, y1, y2, y3,
                                    )
                task += step

    @cute.kernel
    def reduce_rot1_sk(
        self, scratch: cute.Tensor, payload: cute.Tensor, bias: cute.Tensor,
        output: cute.Tensor, rows: Int32, sk: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        bid = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])

        live_rows = load_live_rows(rows, live_rows_ptr)
        n4 = Int32(self.n // 4)
        total_quads = live_rows.to(Int64) * Int64(n4)
        p_ptr = scratch.iterator.toint()
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        bias_ptr = bias.iterator.toint()
        o_ptr = output.iterator.toint()
        unit = Float32(_FQ6_UNIT_F32)

        idx = bid.to(Int64) * Int64(128) + tid.to(Int64)
        stride = step.to(Int64) * Int64(128)
        while idx < total_quads:
            row = (idx // Int64(n4)).to(Int32)
            col = ((idx % Int64(n4)).to(Int32)) * Int32(4)
            t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(sk * self.n) + col.to(Int64)) * Int64(4)
            for sp in cutlass.range_constexpr(sk):
                v0, v1 = ld_global_nc_v2_u32(row_base + Int64(sp * self.n * 4))
                v2, v3 = ld_global_nc_v2_u32(row_base + Int64(sp * self.n * 4 + 8))
                t0 = t0 + u32_as_f32(v0)
                t1 = t1 + u32_as_f32(v1)
                t2 = t2 + u32_as_f32(v2)
                t3 = t3 + u32_as_f32(v3)
            rs0, rs1, rs2, rs3 = load_srow_quad(srow_ptr, col)
            y0 = t0 * (rs0 * unit)
            y1 = t1 * (rs1 * unit)
            y2 = t2 * (rs2 * unit)
            y3 = t3 * (rs3 * unit)
            if cutlass.const_expr(self.has_bias):
                b01, b23 = ld_global_nc_v2_u32(bias_ptr + col.to(Int64) * Int64(2))
                bi0, bi1 = _bf16x2_to_f32x2(b01)
                bi2, bi3 = _bf16x2_to_f32x2(b23)
                y0, y1, y2, y3 = y0 + bi0, y1 + bi1, y2 + bi2, y3 + bi3
            if cutlass.const_expr(self.out_bf16):
                st_global_v2_u32(
                    o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2),
                    _pack_f32x2_to_bf16x2_rn(y0, y1),
                    _pack_f32x2_to_bf16x2_rn(y2, y3),
                )
            else:
                st_global_v4_f32(
                    o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                    y0, y1, y2, y3,
                )
            idx += stride

    @cute.jit
    def __call__(
        self, x: cute.Tensor, suh: cute.Tensor, payload: cute.Tensor,
        bias: cute.Tensor, scratch: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            if cutlass.const_expr(self.a8):
                ing_tasks = rows * Int32(self.n_kb128)
                self.ingress_rot_a8(x, suh, scratch, rows, live_rows_ptr).launch(
                    grid=(min((ing_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                    block=(128, 1, 1),
                    stream=stream,
                )
            else:
                k128_blocks = Int32((self.k_pad64 + 127) // 128)
                ing_tasks = rows * k128_blocks
                self.ingress_rot_a16(x, suh, scratch, rows, live_rows_ptr).launch(
                    grid=(min((ing_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                    block=(128, 1, 1),
                    stream=stream,
                )

            sms = max(Int32(1), cta_limit // Int32(4))
            m64 = (rows + Int32(63)) // Int32(64)
            m128 = (rows + Int32(127)) // Int32(128)
            tiles64 = m64 * Int32(self.n64_total)
            tiles128_64 = m128 * Int32(self.n64_total)
            tiles128_128 = m128 * Int32(self.n128_total)
            red_blocks = min(((rows * Int32(self.n // 4) + Int32(127)) // Int32(128)), cta_limit)

            if cutlass.const_expr(self.a8):
                cap_1x = min(sms, cta_limit)
                cap_2x = min(sms * Int32(2), cta_limit)
                if cutlass.const_expr(self.max_sk >= 4) and rows <= Int32(_VISION_SK_MAX_ROWS) and tiles64 * Int32(2) < sms:
                    self.gemm_vision_ws64_a8(payload, bias, scratch, output, rows, 4, live_rows_ptr).launch(
                        grid=(min(tiles64 * Int32(4), cap_2x), 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
                    self.reduce_rot1_sk(scratch, payload, bias, output, rows, 4, live_rows_ptr).launch(
                        grid=(red_blocks, 1, 1), block=(128, 1, 1), stream=stream,
                    )
                elif cutlass.const_expr(self.max_sk >= 2) and rows <= Int32(_VISION_SK_MAX_ROWS) and tiles64 < sms:
                    self.gemm_vision_ws64_a8(payload, bias, scratch, output, rows, 2, live_rows_ptr).launch(
                        grid=(min(tiles64 * Int32(2), cap_2x), 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
                    self.reduce_rot1_sk(scratch, payload, bias, output, rows, 2, live_rows_ptr).launch(
                        grid=(red_blocks, 1, 1), block=(128, 1, 1), stream=stream,
                    )
                elif rows >= Int32(256) and tiles128_128 >= sms:
                    self.gemm_vision_ws128_a8(payload, bias, scratch, output, rows, live_rows_ptr).launch(
                        grid=(min(tiles128_128, cap_1x), 1, 1), block=(384, 1, 1), min_blocks_per_mp=1, stream=stream,
                    )
                else:
                    self.gemm_vision_ws64_a8(payload, bias, scratch, output, rows, 1, live_rows_ptr).launch(
                        grid=(min(tiles64, cap_2x), 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
            else:
                if cutlass.const_expr(self.max_sk >= 4) and rows <= Int32(_VISION_SK_MAX_ROWS) and tiles64 * Int32(2) < sms:
                    self.gemm_vision_a16(payload, bias, scratch, output, rows, 64, 4, live_rows_ptr).launch(
                        grid=(min(tiles64 * Int32(4), cta_limit), 1, 1), block=(128, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
                    self.reduce_rot1_sk(scratch, payload, bias, output, rows, 4, live_rows_ptr).launch(
                        grid=(red_blocks, 1, 1), block=(128, 1, 1), stream=stream,
                    )
                elif cutlass.const_expr(self.max_sk >= 2) and rows <= Int32(_VISION_SK_MAX_ROWS) and tiles64 < sms:
                    self.gemm_vision_a16(payload, bias, scratch, output, rows, 64, 2, live_rows_ptr).launch(
                        grid=(min(tiles64 * Int32(2), cta_limit), 1, 1), block=(128, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
                    self.reduce_rot1_sk(scratch, payload, bias, output, rows, 2, live_rows_ptr).launch(
                        grid=(red_blocks, 1, 1), block=(128, 1, 1), stream=stream,
                    )
                elif rows >= Int32(256) and tiles128_64 >= sms:
                    self.gemm_vision_a16(payload, bias, scratch, output, rows, 128, 1, live_rows_ptr).launch(
                        grid=(min(tiles128_64, cta_limit), 1, 1), block=(256, 1, 1), min_blocks_per_mp=1, stream=stream,
                    )
                else:
                    self.gemm_vision_a16(payload, bias, scratch, output, rows, 64, 1, live_rows_ptr).launch(
                        grid=(min(tiles64, cta_limit), 1, 1), block=(128, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )


def fq6_rot64_scratch_bytes(rows: int, k: int, n: int, *, phase: str, precision: str) -> int:
    if (any(type(v) is not int or not 0 < v <= 2**31 - 1 for v in (rows, k, n))
            or k % 128 or n % 64 or precision not in ("a16", "a8")):
        raise ValueError("fq6 rot64 requires positive rows, K%128=0, N%64=0 and a16 or a8")
    if phase not in ("decode", "prefill"):
        raise ValueError("fq6 rot64 requires decode or prefill")
    if phase == "decode" and rows > 448:
        raise ValueError("fq6 rot64 decode requires at most 448 rows")
    # F32 before H64. Each row is already aligned to 256 bytes.
    return rows * n * 4 + fq6_vision_scratch_bytes(
        rows, k, n, precision=precision, split_rows=rows if phase == "decode" else _VISION_SK_MAX_ROWS,
    )


class Fitq2Fq6Rot64:
    """Input-major packed fq6, H128 ingress and H64 egress, BF16 I/O and A16 or A8 compute."""

    def __init__(self, k: int, n: int, max_rows: int, *, phase: str, precision: str):
        fq6_rot64_scratch_bytes(max_rows, k, n, phase=phase, precision=precision)
        self.decode = phase == "decode"
        self.k, self.n, self.max_rows = k, n, max_rows
        self.linear = Fitq2Fq6Vision(k, n, max_rows=max_rows, precision=precision, output_dtype="f32",
                                   split_rows=max_rows if self.decode else _VISION_SK_MAX_ROWS)

    @cute.kernel
    def egress(self, raw: cute.Tensor, svh: cute.Tensor, output: cute.Tensor,
               rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + (tid >> Int32(5))
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)
        tasks = load_live_rows(rows, live_rows_ptr) * Int32(self.n // 64)
        while task < tasks:
            offset = task.to(Int64) * Int64(64) + lane.to(Int64) * Int64(2)
            col = offset % Int64(self.n)
            a, b = ld_global_nc_v2_u32(raw.iterator.toint() + offset * Int64(4))
            h0, h1 = _had64_pair(u32_as_f32(a), u32_as_f32(b), lane)
            s0, s1 = f16x2_to_f32x2(ld_global_nc_u32(svh.iterator.toint() + col * Int64(2)))
            st_global_u32(output.iterator.toint() + offset * Int64(2),
                          _pack_f32x2_to_bf16x2_rn(h0 * s0, h1 * s1))
            task += step

    @cute.jit
    def __call__(self, x: cute.Tensor, payload: cute.Tensor, suh: cute.Tensor, svh: cute.Tensor,
                 scratch: cute.Tensor, output: cute.Tensor, rows: Int32, cta_limit: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            # All linear output accesses are byte-addressed F32 stores into the first plane.
            work = cute.make_tensor(scratch.iterator + rows.to(Int64) * Int64(self.n * 4),
                                    cute.make_layout(1, stride=1))
            if cutlass.const_expr(self.decode):
                # Fixed BM64 and split count for every bucket and live count, independent
                # of the adaptive prefill dispatch. No bias, so suh is an unused placeholder.
                ing = rows * Int32(self.k // 128)
                tiles = ((rows + Int32(63)) // Int32(64)) * Int32(self.n // 64 * self.linear.max_sk)
                if cutlass.const_expr(self.linear.a8):
                    self.linear.ingress_rot_a8(x, suh, work, rows, live_rows_ptr).launch(
                        grid=(min((ing + Int32(3)) // Int32(4), cta_limit), 1, 1), block=(128, 1, 1), stream=stream,
                    )
                    self.linear.gemm_vision_ws64_a8(
                        payload, suh, work, scratch, rows, self.linear.max_sk, live_rows_ptr,
                    ).launch(
                        grid=(min(tiles, cta_limit), 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
                else:
                    self.linear.ingress_rot_a16(x, suh, work, rows, live_rows_ptr).launch(
                        grid=(min((ing + Int32(3)) // Int32(4), cta_limit), 1, 1), block=(128, 1, 1), stream=stream,
                    )
                    self.linear.gemm_vision_a16(payload, suh, work, scratch, rows, 64, self.linear.max_sk,
                                                live_rows_ptr).launch(
                        grid=(min(tiles, cta_limit), 1, 1), block=(128, 1, 1), min_blocks_per_mp=2, stream=stream,
                    )
                if cutlass.const_expr(self.linear.max_sk > 1):
                    quads = rows * Int32(self.n // 4)
                    self.linear.reduce_rot1_sk(work, payload, suh, scratch, rows, self.linear.max_sk,
                                               live_rows_ptr).launch(
                        grid=(min((quads + Int32(127)) // Int32(128), cta_limit), 1, 1),
                        block=(128, 1, 1), stream=stream,
                    )
            else:
                self.linear(x, suh, payload, suh, work, scratch, rows, cta_limit, stream, live_rows_ptr)
            tasks = rows * Int32(self.n // 64)
            self.egress(scratch, svh, output, rows, live_rows_ptr).launch(
                grid=(min((tasks + Int32(3)) // Int32(4), cta_limit), 1, 1), block=(128, 1, 1), stream=stream,
            )
