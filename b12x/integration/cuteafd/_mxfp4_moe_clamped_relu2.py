"""Ungated MXFP4 W4A8 streaming MoE kernels with tanh-clamped ReLU^2 (NemoChonk / Mistral Large 5).

Arithmetic matches ``families.nemochonk.ops`` (``routed_act_quant="mxfp8"``) and Mistral's
official Blackwell vLLM W4A8 serving path:

    inputs = mxfp8_k32(x)                           (wire rows consumed directly; BF16 quantized
                                                     with amax_floor=0.0 so wire == local bit-exact)
    up     = bf16(inputs . dequant(w3_e)^T)         (m16n8k32 E4M3 x E2M1, ascending K32, FP32 acc)
    act    = f32(relu(bf16(L * tanh(up / L)))^2)    (clamped_relu2, L = 16.0, f32 square -> MXFP8)
    act_q  = mxfp8_k32(act)                         (UE8M0 pow2_ceil(amax / 448), E4M3 RN satfinite)
    y      = bf16(act_q . dequant(w2_e)^T)          (m16n8k32 E4M3 x E2M1, ascending K32, FP32 acc)
    out[r] = bf16(sum_k w[r, k] * y[pair_pos[r,k]]) (MoeCombine FP32 sum in slot order)

MXFP8 scale notes:
* ``pow2_ceil_ue8m0`` follows FlashInfer's ``fp8_quant.cuh`` (rounds any nonzero mantissa up),
  differing from ``ops.py:225``'s subnormal flush only for extreme subnormal blocks with
  ``amax <= 448 * 2^-127`` (~2.63e-36).
* For an all-zero block, ``_MXFP8RowsQuantLaunch`` writes UE8M0 scale byte ``127`` (``2^0 = 1.0``)
  with zero E4M3 payload whereas ``ops.quantize_activations_mxfp8`` writes byte ``0``; decoded
  values are identically ``0.0`` and wire vs local BF16 ingress remain bit-identical.

Design note vs RFC §4.1: ``b12x/moe/_shared/kernels/relu2.py`` extends the online
``b12x.moe.fused_moe`` NVFP4 micro/dynamic kernels, whereas CuteAFD AOT serving requires the
raw-pointer ``stream`` ABI (``wire=True/False``, ``row_addresses=True``, ``core_only=True``,
``live_rows=True``, null-safe ungated ``w3/s3/w2/s2``, non-128-aligned exact K32 TP slices
``672``/``1184``/``2400``, and strict ``m1 == m128`` bitwise decode invariance). Both paths
share the single scalar intrinsic ``b12x._lib.activation.clamped_relu2_value``.

Ungated ABI contract: ``w1`` and ``s1`` are never read (and may be NULL at runtime);
FC1 reads packed MXFP4 E2M1 ``w3 [E, I, H/2]`` and UE8M0 ``s3 [E, I, round_up(H/32, 4)]``,
and FC2 reads ``w2 [E, H, I/2]`` and ``s2 [E, H, round_up(I/32, 4)]``.

Both sparse (``tile_m=16``, ``live <= 16``, 3-stage ring) and wide (``tile_m=128``,
``live >= 17``, 2-stage ring) specializations accumulate the exact same ascending K32
``mxfp8_mma_m16n8k32_f32_e2m1`` sequence into a single FP32 accumulator, so every row
keeps identical BF16 bits across all capacities (``m1 .. m128`` and prefill, ``spec == decode``).
All global pool/expert/row/tile byte offsets use 64-bit ``Int64`` arithmetic.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32, const_expr

from b12x._lib.activation import clamped_relu_bf16_value
from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    cp_async_u32_shared_global,
    cp_async_u64_shared_global,
    e2m1x8_to_qmma_e2m1x8,
    ld_shared_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    max_abs_32,
    mxfp8_mma_m16n8k32_f32_e2m1,
    pack_f32x2_to_bfloat2,
    quantize_block_fp8_mx,
    shared_ptr_to_u32,
    st_global_u8,
    st_global_v4_u32,
    st_shared_u32,
    st_shared_v4_u32,
)
from b12x._lib.quant.mxfp8_rows import _MXFP8RowsQuantLaunch
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._decode_recipe import Stated, mxfp4_a8_sum
from ._fp8_moe_kernels import _ceil, _i32_at
from ._fp8_moe_stream import STREAM_TILE_M, _chunk
from ._mxfp4_down_a8_plan import mxfp4_scale_row_bytes, mxfp8_down_row_bytes

__all__ = [
    "StreamMxfp4DownA8Tiled",
    "StreamMxfp4UpClampedRelu2A8",
    "_WireRowsQuantLaunch",
]


def _align128(n: int) -> int:
    return (int(n) + 127) // 128 * 128


def _tile_geometry(tile_m: int, tile_n: int) -> tuple[int, int, int, int, int, int, int]:
    """Return (threads, warp_n_count, warp_rows, m_tiles, warp_cols, n_tiles, frags)."""
    if tile_m == 16:
        warp_rows, m_tiles = 16, 1
        if tile_n == 32:
            threads, warp_n_count, warp_cols = 64, 2, 16
        elif tile_n == 64:
            threads, warp_n_count, warp_cols = 128, 4, 16
        elif tile_n == 128:
            threads, warp_n_count, warp_cols = 128, 4, 32
        else:
            raise ValueError(f"unsupported sparse tile_n={tile_n}; expected 32, 64 or 128")
    elif tile_m == STREAM_TILE_M:
        warp_rows, m_tiles = 32, 2
        if tile_n not in (32, 64, 128):
            raise ValueError(f"unsupported wide tile_n={tile_n}; expected 32, 64 or 128")
        threads, warp_n_count, warp_cols = 256, 2, tile_n // 2
    else:
        raise ValueError(f"unsupported tile_m={tile_m}; expected 16 or {STREAM_TILE_M}")
    n_tiles = warp_cols // 8
    frags = 4 * m_tiles * n_tiles
    return threads, warp_n_count, warp_rows, m_tiles, warp_cols, n_tiles, frags


class _WireRowsQuantLaunch(_MXFP8RowsQuantLaunch):
    """``_MXFP8RowsQuantLaunch`` with AOT cache key and decode-recipe statement."""

    def key(self) -> tuple:
        return (
            "mxfp8_wire_rows_quant",
            1,
            self._k,
            self._subgroup_width,
            self._threads,
            self._scale_block_size,
            self._amax_floor,
            self._wire_rows,
        )

    def decode_recipe(self, stages) -> dict:
        a = Stated(self)
        return a.recipe(
            stages,
            {
                "input": {
                    "k": a._k,
                    "from": "bf16",
                    "format": "mxfp8",
                    "block": a._scale_block_size,
                    "amax_floor": a._amax_floor,
                    "wire_rows": a._wire_rows,
                }
            },
            schedule=(
                "_groups_k",
                "_source_type",
                "_subgroup_width",
                "_threads",
                "_warps_per_cta",
                "_trellis_native_mma_order",
                "_block128_floor",
            ),
        )


class StreamMxfp4UpClampedRelu2A8:
    """Ungated MXFP4 W4A8 FC1 + ``clamped_relu2`` + K32 MXFP8 quantization.

    Reads FP8 K32 wire rows ``x`` (or retained 64-bit ``row_addresses``) and single
    packed E2M1 weight ``w3 [E, I, H/2]`` with UE8M0 scales ``s3 [E, I, H/32]``;
    never touches ``w1``/``s1``. Writes chunk-padded MXFP8 rows ``act`` of stride
    ``mxfp8_down_row_bytes(I)`` (``I`` E4M3 bytes then ``I/32`` UE8M0 bytes).
    """

    k_block = 128

    def __init__(
        self,
        *,
        inter: int,
        hidden: int,
        experts: int,
        limit: float = 16.0,
        tile_m: int = STREAM_TILE_M,
        tile_n: int = 64,
        live_min: int = 1,
        live_max: int = STREAM_TILE_M,
        stages: int = 2,
        chunk_rows: int = STREAM_TILE_M,
        row_addresses: bool = False,
    ):
        self.inter = int(inter)
        self.hidden = int(hidden)
        self.experts = int(experts)
        self.limit = float(limit)
        self.tile_m = int(tile_m)
        self.tile_n = int(tile_n)
        self.live_min = int(live_min)
        self.live_max = int(live_max)
        self.stages = int(stages)
        self.chunk_rows = int(chunk_rows)
        self.row_addresses = bool(row_addresses)

        if self.hidden <= 0 or self.hidden % self.k_block:
            raise ValueError("MXFP4 clamped_relu2 FC1 needs positive 128-aligned H")
        if self.inter <= 0 or self.inter % 32 or self.inter % self.tile_n:
            raise ValueError("MXFP4 clamped_relu2 FC1 needs positive 32-aligned I divisible by tile_n")
        if self.experts <= 0:
            raise ValueError("experts must be positive")
        if not math.isfinite(self.limit) or self.limit <= 0.0:
            raise ValueError("clamped_relu2 limit must be finite and positive")
        if self.stages not in (2, 3):
            raise ValueError("stages must be 2 or 3")
        if self.chunk_rows not in (16, STREAM_TILE_M):
            raise ValueError("chunk_rows must be 16 or 128")
        if not (1 <= self.live_min <= self.live_max <= self.tile_m <= self.chunk_rows):
            raise ValueError("invalid live_min/live_max/tile_m/chunk_rows bounds")

        (
            self.threads,
            self.warp_n_count,
            self.warp_rows,
            self.m_tiles,
            self.warp_cols,
            self.n_tiles,
            self.frags,
        ) = _tile_geometry(self.tile_m, self.tile_n)

        self.blocks = self.hidden // self.k_block
        self.row_bytes = self.hidden + self.hidden // 32
        self.scale_row_bytes = mxfp4_scale_row_bytes(self.hidden)
        self.act_row_bytes = mxfp8_down_row_bytes(self.inter)
        self.a_rows_per_iter = self.threads // 8
        self.a_iters = self.tile_m // self.a_rows_per_iter
        self.w_vecs = self.tile_n * 4
        self.w_iters = _ceil(self.w_vecs, self.threads)
        if (
            self.threads % 8 != 0
            or self.tile_m % self.a_rows_per_iter != 0
            or self.a_iters < 1
            or self.w_iters < 1
            or self.w_iters * self.threads < self.w_vecs
            or self.tile_m > self.threads
            or self.tile_n > self.threads
        ):
            raise ValueError(
                f"invalid FC1 tile/thread geometry: tile_m={self.tile_m}, tile_n={self.tile_n}, threads={self.threads}"
            )
        self.a_bytes = self.tile_m * self.k_block
        self.w_bytes = self.tile_n * (self.k_block // 2)
        self.sa_bytes = (self.tile_m * 4 + 15) // 16 * 16
        self.sb_bytes = (self.tile_n * 4 + 15) // 16 * 16
        self.stage_bytes = _align128(self.a_bytes + self.w_bytes + self.sa_bytes + self.sb_bytes)
        self.act_stride = self.tile_n * 2 + 16
        self.ring_bytes = max(self.stages * self.stage_bytes, self.tile_m * self.act_stride)
        if self.ring_bytes > 99 * 1024:
            raise ValueError(f"FC1 shared memory {self.ring_bytes} exceeds 99 KiB")

    def key(self) -> tuple:
        return (
            "stream_up_mxfp4_clamped_relu2_a8",
            2,
            self.inter,
            self.hidden,
            self.experts,
            self.limit,
            self.tile_m,
            self.tile_n,
            self.live_min,
            self.live_max,
            self.stages,
            self.chunk_rows,
            self.row_addresses,
            self.row_bytes % 16,
        )

    def decode_recipe(self, stages) -> dict:
        a = Stated(self)
        return a.recipe(
            stages,
            {
                "gate_up": mxfp4_a8_sum(a.hidden),
                "activation": {"function": "clamped_relu2", "limit": a.limit, "round": "bf16_pre_relu_f32_square"},
                "down_input": {"format": "mxfp8", "block": 32},
            },
            schedule=(
                "inter",
                "experts",
                "tile_m",
                "tile_n",
                "live_min",
                "live_max",
                "stages",
                "chunk_rows",
                "row_addresses",
                "threads",
                "warp_n_count",
                "warp_rows",
                "m_tiles",
                "warp_cols",
                "n_tiles",
                "frags",
                "k_block",
                "blocks",
                "row_bytes",
                "scale_row_bytes",
                "act_row_bytes",
                "a_rows_per_iter",
                "a_iters",
                "w_vecs",
                "w_iters",
                "a_bytes",
                "w_bytes",
                "sa_bytes",
                "sb_bytes",
                "stage_bytes",
                "act_stride",
                "ring_bytes",
            ),
        )

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "ring": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.ring_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def row_address(self, x: cute.Pointer, source: Int32) -> Int64:
        if const_expr(self.row_addresses):
            return cute.make_ptr(Int64, Int64(x.toint()), cute.AddressSpace.gmem, assumed_align=8)[source]
        return Int64(x.toint()) + Int64(source) * Int64(self.row_bytes)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        pair_row: cute.Pointer,
        meta: cute.Pointer,
        w3: cute.Pointer,
        s3: cute.Pointer,
        act: cute.Pointer,
        max_tiles: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, pair_row, meta, w3, s3, act, self._storage()).launch(
            grid=(self.inter // self.tile_n, max_tiles, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _load_stage(
        self,
        block: Int32,
        ring: Int32,
        src: cute.Tensor,
        s_src: Int64,
        w_rows: Int64,
        s_rows: Int64,
        ch: Int32,
        r_base: Int32,
        tidx: Int32,
    ):
        stage = ring + (block % Int32(self.stages)) * Int32(self.stage_bytes)
        sa = stage
        sw = sa + Int32(self.a_bytes)
        ssa = sw + Int32(self.w_bytes)
        ssb = ssa + Int32(self.sa_bytes)

        k_off = Int64(block) * Int64(self.k_block)
        for q in cutlass.range_constexpr(self.a_iters):
            row = r_base + Int32(self.a_rows_per_iter * q)
            dst = sa + row * Int32(self.k_block) + ((ch ^ (row & Int32(7))) * Int32(16))
            if src[q] >= Int64(0):
                if const_expr(self.row_bytes % 16 == 0):
                    cp_async4_shared_global(dst, src[q] + k_off)
                elif const_expr(self.row_bytes % 8 == 0):
                    cp_async_u64_shared_global(dst, src[q] + k_off)
                    cp_async_u64_shared_global(dst + Int32(8), src[q] + k_off + Int64(8))
                else:
                    for wi in cutlass.range_constexpr(4):
                        cp_async_u32_shared_global(dst + Int32(4 * wi), src[q] + k_off + Int64(4 * wi))
            else:
                st_shared_v4_u32(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

        w_off = Int64(block) * Int64(self.k_block // 2)
        for q in cutlass.range_constexpr(self.w_iters):
            c = tidx + Int32(q * self.threads)
            if const_expr(self.w_vecs % self.threads == 0) or c < Int32(self.w_vecs):
                row = c // Int32(4)
                piece = c % Int32(4)
                dst = sw + row * Int32(64) + ((piece ^ ((row >> Int32(1)) & Int32(3))) * Int32(16))
                cp_async4_shared_global(
                    dst,
                    w_rows + Int64(row) * Int64(self.hidden // 2) + w_off + Int64(piece) * Int64(16),
                )

        if tidx < Int32(self.tile_m):
            if s_src >= Int64(0):
                cp_async_u32_shared_global(ssa + tidx * Int32(4), s_src + Int64(block) * Int64(4))
            else:
                st_shared_u32(ssa + tidx * Int32(4), Uint32(0x7F7F7F7F))
        if tidx < Int32(self.tile_n):
            cp_async_u32_shared_global(
                ssb + tidx * Int32(4),
                s_rows + Int64(tidx) * Int64(self.scale_row_bytes) + Int64(block) * Int64(4),
            )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _mma_stage(self, stage: Int32, acc: cute.Tensor, warp_m: Int32, warp_n: Int32, lane: Int32):
        sa = stage
        sw = sa + Int32(self.a_bytes)
        ssa = sw + Int32(self.w_bytes)
        ssb = ssa + Int32(self.sa_bytes)
        g = lane // Int32(4)
        j = lane % Int32(4)
        shift = (Uint32(j) % Uint32(2)) * Uint32(16)

        asc = cute.make_rmem_tensor(cute.make_layout((self.m_tiles,), stride=(1,)), Uint32)
        for mt in cutlass.range_constexpr(self.m_tiles):
            srow = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + g + (lane & Int32(1)) * Int32(8)
            asc[mt] = ld_shared_u32(ssa + srow * Int32(4))

        bsc = cute.make_rmem_tensor(cute.make_layout((self.n_tiles,), stride=(1,)), Uint32)
        for nt in cutlass.range_constexpr(self.n_tiles):
            col = warp_n * Int32(self.warp_cols) + Int32(8 * nt) + g
            bsc[nt] = ld_shared_u32(ssb + col * Int32(4))

        for ks in cutlass.range_constexpr(4):
            a = cute.make_rmem_tensor(cute.make_layout((4 * self.m_tiles,), stride=(1,)), Uint32)
            for mt in cutlass.range_constexpr(self.m_tiles):
                row = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + (lane % Int32(16))
                chunk = Int32(2 * ks) + (lane // Int32(16))
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                    sa + row * Int32(self.k_block) + ((chunk ^ (row & Int32(7))) * Int32(16))
                )
                a[4 * mt] = a0
                a[4 * mt + 1] = a1
                a[4 * mt + 2] = a2
                a[4 * mt + 3] = a3
            for nt in cutlass.range_constexpr(self.n_tiles):
                col = warp_n * Int32(self.warp_cols) + Int32(8 * nt) + g
                v0, v1, v2, v3 = ld_shared_v4_u32(
                    sw + col * Int32(64) + ((Int32(ks) ^ ((col >> Int32(1)) & Int32(3))) * Int32(16))
                )
                lo, hi = v0, v2
                if j >= Int32(2):
                    lo, hi = v1, v3
                packed = ((lo >> shift) & Uint32(0xFFFF)) | (((hi >> shift) & Uint32(0xFFFF)) << Uint32(16))
                b0, b1 = e2m1x8_to_qmma_e2m1x8(packed)
                for mt in cutlass.range_constexpr(self.m_tiles):
                    f = 4 * (self.n_tiles * mt + nt)
                    d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e2m1(
                        acc[f],
                        acc[f + 1],
                        acc[f + 2],
                        acc[f + 3],
                        a[4 * mt],
                        a[4 * mt + 1],
                        a[4 * mt + 2],
                        a[4 * mt + 3],
                        b0,
                        b1,
                        asc[mt],
                        bsc[nt],
                        bid_a=ks,
                        bid_b=ks,
                    )
                    acc[f] = d0
                    acc[f + 1] = d1
                    acc[f + 2] = d2
                    acc[f + 3] = d3

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        pair_row: cute.Pointer,
        meta: cute.Pointer,
        w3: cute.Pointer,
        s3: cute.Pointer,
        act: cute.Pointer,
        Storage: cutlass.Constexpr,
    ):
        n_blk = Int32(cute.arch.block_idx()[0])
        tile = Int32(cute.arch.block_idx()[1])
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(Storage)
        if tile < _i32_at(Int64(meta.toint()), 1):
            e, first, live = _chunk(meta, self.experts, tile, self.chunk_rows)
            if (live >= Int32(self.live_min)) & (live <= Int32(self.live_max)):
                tidx = Int32(cute.arch.thread_idx()[0])
                warp_id = tidx // Int32(32)
                lane = tidx % Int32(32)
                ring = shared_ptr_to_u32(storage.ring.data_ptr())
                n0 = n_blk * Int32(self.tile_n)

                ch = tidx % Int32(8)
                r_base = tidx // Int32(8)
                src = cute.make_rmem_tensor(cute.make_layout((self.a_iters,), stride=(1,)), Int64)
                for q in cutlass.range_constexpr(self.a_iters):
                    row = r_base + Int32(self.a_rows_per_iter * q)
                    src[q] = Int64(-1)
                    if row < live:
                        source = _i32_at(Int64(pair_row.toint()), first + row)
                        src[q] = self.row_address(x, source) + Int64(ch) * Int64(16)
                s_src = Int64(-1)
                if tidx < live:
                    source = _i32_at(Int64(pair_row.toint()), first + tidx)
                    s_src = self.row_address(x, source) + Int64(self.hidden)

                w_rows = Int64(w3.toint()) + (Int64(e) * Int64(self.inter) + Int64(n0)) * Int64(self.hidden // 2)
                s_rows = Int64(s3.toint()) + (Int64(e) * Int64(self.inter) + Int64(n0)) * Int64(self.scale_row_bytes)

                prefetch = min(self.stages - 1, self.blocks)
                for p in cutlass.range_constexpr(prefetch):
                    self._load_stage(Int32(p), ring, src, s_src, w_rows, s_rows, ch, r_base, tidx)

                warp_m = warp_id // Int32(self.warp_n_count)
                warp_n = warp_id % Int32(self.warp_n_count)
                active = warp_m * Int32(self.warp_rows) < live
                g = lane // Int32(4)
                j = lane % Int32(4)
                acc = cute.make_rmem_tensor(cute.make_layout((self.frags,), stride=(1,)), Float32)
                for v in cutlass.range_constexpr(self.frags):
                    acc[v] = Float32(0.0)

                for block in cutlass.range(self.blocks, unroll=1):
                    if const_expr(self.stages == 2):
                        cute.arch.cp_async_wait_group(0)
                    else:
                        if block + Int32(1) < Int32(self.blocks):
                            cute.arch.cp_async_wait_group(1)
                        else:
                            cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    if block + Int32(self.stages - 1) < Int32(self.blocks):
                        self._load_stage(
                            block + Int32(self.stages - 1), ring, src, s_src, w_rows, s_rows, ch, r_base, tidx
                        )
                    if active:
                        self._mma_stage(
                            ring + (block % Int32(self.stages)) * Int32(self.stage_bytes),
                            acc,
                            warp_m,
                            warp_n,
                            lane,
                        )
                    cute.arch.sync_threads()

                # Epilogue: stage BF16-exact relu(bf16(L*tanh(bf16(acc)/L))) losslessly in drained
                # ring, then square in FP32 directly into K32 MXFP8 quant (matching M0-GPU ops.py
                # out_dtype=torch.float32 and vLLM humming/activation.py:101-105 without double BF16 round).
                if active:
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        for half in cutlass.range_constexpr(2):
                            row = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + g
                            if row < live:
                                for nt in cutlass.range_constexpr(self.n_tiles):
                                    f = 4 * (self.n_tiles * mt + nt) + 2 * half
                                    col = warp_n * Int32(self.warp_cols) + Int32(8 * nt) + Int32(2) * j
                                    v0 = clamped_relu_bf16_value(acc[f], limit_value=self.limit)
                                    v1 = clamped_relu_bf16_value(acc[f + 1], limit_value=self.limit)
                                    st_shared_u32(
                                        ring + row * Int32(self.act_stride) + col * Int32(2),
                                        pack_f32x2_to_bfloat2(v0, v1),
                                    )
                cute.arch.sync_threads()

                k32_blocks = self.tile_n // 32
                tasks = self.tile_m * k32_blocks
                for t_iter in cutlass.range_constexpr(_ceil(tasks, self.threads)):
                    task = tidx + Int32(t_iter * self.threads)
                    if const_expr(tasks % self.threads == 0) or task < Int32(tasks):
                        row = task // Int32(k32_blocks)
                        kb = task % Int32(k32_blocks)
                        if row < live:
                            values = cute.make_rmem_tensor(cute.make_layout((32,), stride=(1,)), Float32)
                            for q in cutlass.range_constexpr(4):
                                words = ld_shared_v4_u32(
                                    ring + row * Int32(self.act_stride) + kb * Int32(64) + Int32(16 * q)
                                )
                                for word in cutlass.range_constexpr(4):
                                    lo = _bf16_lo(words[word])
                                    hi = _bf16_hi(words[word])
                                    values[8 * q + 2 * word] = lo * lo
                                    values[8 * q + 2 * word + 1] = hi * hi
                            payload, scale = quantize_block_fp8_mx(values, max_abs_32(values))
                            at = Int64(act.toint()) + (
                                Int64(tile) * Int64(self.chunk_rows) + Int64(row)
                            ) * Int64(self.act_row_bytes)
                            for half in cutlass.range_constexpr(2):
                                st_global_v4_u32(
                                    at + Int64(n0) + Int64(kb) * Int64(32) + Int64(16 * half),
                                    payload[4 * half],
                                    payload[4 * half + 1],
                                    payload[4 * half + 2],
                                    payload[4 * half + 3],
                                )
                            st_global_u8(
                                at + Int64(self.inter) + Int64(n0 // Int32(32)) + Int64(kb),
                                cutlass.Uint8(scale),
                            )


class StreamMxfp4DownA8Tiled:
    """Tiled MXFP4 W4A8 down projection (sparse ``tile_m=16`` and wide ``tile_m=128``).

    Reads chunk-padded MXFP8 rows ``act`` (stride ``mxfp8_down_row_bytes(I)``) and packed
    E2M1 ``w2 [E, H, I/2]`` with UE8M0 scales ``s2 [E, H, round_up(I/32, 4)]``, writing
    BF16 grouped outputs ``y [pairs, H]``. Handles any positive 32-aligned ``I`` (including
    non-128-aligned exact TP slices via predicated tail loads and ``live_k`` guards).
    """

    k_block = 128

    def __init__(
        self,
        *,
        hidden: int,
        inter: int,
        experts: int,
        tile_m: int = STREAM_TILE_M,
        tile_n: int = 128,
        live_min: int = 1,
        live_max: int = STREAM_TILE_M,
        stages: int = 2,
        chunk_rows: int = STREAM_TILE_M,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.experts = int(experts)
        self.tile_m = int(tile_m)
        self.tile_n = int(tile_n)
        self.live_min = int(live_min)
        self.live_max = int(live_max)
        self.stages = int(stages)
        self.chunk_rows = int(chunk_rows)

        if self.hidden <= 0 or self.hidden % 128 or self.hidden % self.tile_n:
            raise ValueError("MXFP4 A8 down needs positive 128-aligned H divisible by tile_n")
        if self.inter <= 0 or self.inter % 32:
            raise ValueError("MXFP4 A8 down needs positive 32-aligned I")
        if self.experts <= 0:
            raise ValueError("experts must be positive")
        if self.stages not in (2, 3):
            raise ValueError("stages must be 2 or 3")
        if self.chunk_rows not in (16, STREAM_TILE_M):
            raise ValueError("chunk_rows must be 16 or 128")
        if not (1 <= self.live_min <= self.live_max <= self.tile_m <= self.chunk_rows):
            raise ValueError("invalid live_min/live_max/tile_m/chunk_rows bounds")

        (
            self.threads,
            self.warp_n_count,
            self.warp_rows,
            self.m_tiles,
            self.warp_cols,
            self.n_tiles,
            self.frags,
        ) = _tile_geometry(self.tile_m, self.tile_n)

        self.blocks = (self.inter + self.k_block - 1) // self.k_block
        self.row_bytes = mxfp8_down_row_bytes(self.inter)
        self.scale_row_bytes = mxfp4_scale_row_bytes(self.inter)
        self.a_vecs = self.tile_m * 8
        self.a_iters = _ceil(self.a_vecs, self.threads)
        self.w_vecs = self.tile_n * 4
        self.w_iters = _ceil(self.w_vecs, self.threads)
        self.out_segs = self.tile_n // 8
        self.out_vecs = self.tile_m * self.out_segs
        self.out_iters = _ceil(self.out_vecs, self.threads)
        if (
            self.a_iters < 1
            or self.w_iters < 1
            or self.out_iters < 1
            or self.a_iters * self.threads < self.a_vecs
            or self.w_iters * self.threads < self.w_vecs
            or self.out_iters * self.threads < self.out_vecs
            or self.tile_m > self.threads
            or self.tile_n > self.threads
        ):
            raise ValueError(
                f"invalid FC2 tile/thread geometry: tile_m={self.tile_m}, tile_n={self.tile_n}, threads={self.threads}"
            )
        self.a_bytes = self.tile_m * self.k_block
        self.w_bytes = self.tile_n * (self.k_block // 2)
        self.sa_bytes = (self.tile_m * 4 + 15) // 16 * 16
        self.sb_bytes = (self.tile_n * 4 + 15) // 16 * 16
        self.stage_bytes = _align128(self.a_bytes + self.w_bytes + self.sa_bytes + self.sb_bytes)
        self.out_stride = self.tile_n * 2 + 16
        self.ring_bytes = max(self.stages * self.stage_bytes, self.tile_m * self.out_stride)
        if self.ring_bytes > 99 * 1024:
            raise ValueError(f"FC2 shared memory {self.ring_bytes} exceeds 99 KiB")

    def key(self) -> tuple:
        return (
            "stream_down_mxfp4_a8_tiled",
            2,
            self.hidden,
            self.inter,
            self.experts,
            self.tile_m,
            self.tile_n,
            self.live_min,
            self.live_max,
            self.stages,
            self.chunk_rows,
        )

    def decode_recipe(self, stages) -> dict:
        a = Stated(self)
        return a.recipe(
            stages,
            {"down": mxfp4_a8_sum(a.inter)},
            schedule=(
                "hidden",
                "experts",
                "tile_m",
                "tile_n",
                "live_min",
                "live_max",
                "stages",
                "chunk_rows",
                "threads",
                "warp_n_count",
                "warp_rows",
                "m_tiles",
                "warp_cols",
                "n_tiles",
                "frags",
                "k_block",
                "blocks",
                "row_bytes",
                "scale_row_bytes",
                "a_vecs",
                "a_iters",
                "w_vecs",
                "w_iters",
                "out_segs",
                "out_vecs",
                "out_iters",
                "a_bytes",
                "w_bytes",
                "sa_bytes",
                "sb_bytes",
                "stage_bytes",
                "out_stride",
                "ring_bytes",
            ),
        )

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "ring": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.ring_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        act: cute.Pointer,
        meta: cute.Pointer,
        w2: cute.Pointer,
        s2: cute.Pointer,
        y: cute.Pointer,
        max_tiles: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(act, meta, w2, s2, y, self._storage()).launch(
            grid=(self.hidden // self.tile_n, max_tiles, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _load_stage(
        self,
        block: Int32,
        ring: Int32,
        a_rows: Int64,
        w_rows: Int64,
        s_rows: Int64,
        live: Int32,
        tidx: Int32,
    ):
        stage = ring + (block % Int32(self.stages)) * Int32(self.stage_bytes)
        sa = stage
        sw = sa + Int32(self.a_bytes)
        ssa = sw + Int32(self.w_bytes)
        ssb = ssa + Int32(self.sa_bytes)

        k_off = Int64(block) * Int64(self.k_block)
        for q in cutlass.range_constexpr(self.a_iters):
            c = tidx + Int32(q * self.threads)
            if const_expr(self.a_vecs % self.threads == 0) or c < Int32(self.a_vecs):
                row = c // Int32(8)
                piece = c % Int32(8)
                dst = sa + row * Int32(self.k_block) + ((piece ^ (row & Int32(7))) * Int32(16))
                if row < live:
                    src = a_rows + Int64(row) * Int64(self.row_bytes) + k_off + Int64(piece) * Int64(16)
                    if const_expr(self.inter % self.k_block):
                        in_k = (block * Int32(self.k_block) + piece * Int32(16) < Int32(self.inter)).to(Int32)
                        cp_async4_shared_global_pred(dst, src, in_k)
                    else:
                        cp_async4_shared_global(dst, src)
                else:
                    st_shared_v4_u32(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

        w_off = Int64(block) * Int64(self.k_block // 2)
        for q in cutlass.range_constexpr(self.w_iters):
            c = tidx + Int32(q * self.threads)
            if const_expr(self.w_vecs % self.threads == 0) or c < Int32(self.w_vecs):
                row = c // Int32(4)
                piece = c % Int32(4)
                dst = sw + row * Int32(64) + ((piece ^ ((row >> Int32(1)) & Int32(3))) * Int32(16))
                src = w_rows + Int64(row) * Int64(self.inter // 2) + w_off + Int64(piece) * Int64(16)
                if const_expr(self.inter % self.k_block):
                    in_k = (block * Int32(self.k_block) + piece * Int32(32) < Int32(self.inter)).to(Int32)
                    cp_async4_shared_global_pred(dst, src, in_k)
                else:
                    cp_async4_shared_global(dst, src)

        if tidx < Int32(self.tile_m):
            if tidx < live:
                cp_async_u32_shared_global(
                    ssa + tidx * Int32(4),
                    a_rows + Int64(tidx) * Int64(self.row_bytes) + Int64(self.inter) + Int64(block) * Int64(4),
                )
            else:
                st_shared_u32(ssa + tidx * Int32(4), Uint32(0x7F7F7F7F))
        if tidx < Int32(self.tile_n):
            cp_async_u32_shared_global(
                ssb + tidx * Int32(4),
                s_rows + Int64(tidx) * Int64(self.scale_row_bytes) + Int64(block) * Int64(4),
            )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _mma_stage(
        self,
        block: Int32,
        stage: Int32,
        acc: cute.Tensor,
        warp_m: Int32,
        warp_n: Int32,
        lane: Int32,
    ):
        sa = stage
        sw = sa + Int32(self.a_bytes)
        ssa = sw + Int32(self.w_bytes)
        ssb = ssa + Int32(self.sa_bytes)
        g = lane // Int32(4)
        j = lane % Int32(4)
        shift = (Uint32(j) % Uint32(2)) * Uint32(16)

        asc = cute.make_rmem_tensor(cute.make_layout((self.m_tiles,), stride=(1,)), Uint32)
        for mt in cutlass.range_constexpr(self.m_tiles):
            srow = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + g + (lane & Int32(1)) * Int32(8)
            asc[mt] = ld_shared_u32(ssa + srow * Int32(4))

        bsc = cute.make_rmem_tensor(cute.make_layout((self.n_tiles,), stride=(1,)), Uint32)
        for nt in cutlass.range_constexpr(self.n_tiles):
            col = warp_n * Int32(self.warp_cols) + Int32(8 * nt) + g
            bsc[nt] = ld_shared_u32(ssb + col * Int32(4))

        for ks in cutlass.range_constexpr(4):
            live_k = Int32(1)
            if const_expr(self.inter % self.k_block):
                live_k = (block * Int32(4) + Int32(ks) < Int32(self.inter // 32)).to(Int32)
            if live_k != Int32(0):
                a = cute.make_rmem_tensor(cute.make_layout((4 * self.m_tiles,), stride=(1,)), Uint32)
                for mt in cutlass.range_constexpr(self.m_tiles):
                    row = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + (lane % Int32(16))
                    chunk = Int32(2 * ks) + (lane // Int32(16))
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                        sa + row * Int32(self.k_block) + ((chunk ^ (row & Int32(7))) * Int32(16))
                    )
                    a[4 * mt] = a0
                    a[4 * mt + 1] = a1
                    a[4 * mt + 2] = a2
                    a[4 * mt + 3] = a3
                for nt in cutlass.range_constexpr(self.n_tiles):
                    col = warp_n * Int32(self.warp_cols) + Int32(8 * nt) + g
                    v0, v1, v2, v3 = ld_shared_v4_u32(
                        sw + col * Int32(64) + ((Int32(ks) ^ ((col >> Int32(1)) & Int32(3))) * Int32(16))
                    )
                    lo, hi = v0, v2
                    if j >= Int32(2):
                        lo, hi = v1, v3
                    packed = ((lo >> shift) & Uint32(0xFFFF)) | (((hi >> shift) & Uint32(0xFFFF)) << Uint32(16))
                    b0, b1 = e2m1x8_to_qmma_e2m1x8(packed)
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        f = 4 * (self.n_tiles * mt + nt)
                        d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            acc[f],
                            acc[f + 1],
                            acc[f + 2],
                            acc[f + 3],
                            a[4 * mt],
                            a[4 * mt + 1],
                            a[4 * mt + 2],
                            a[4 * mt + 3],
                            b0,
                            b1,
                            asc[mt],
                            bsc[nt],
                            bid_a=ks,
                            bid_b=ks,
                        )
                        acc[f] = d0
                        acc[f + 1] = d1
                        acc[f + 2] = d2
                        acc[f + 3] = d3

    @cute.kernel
    def kernel(
        self,
        act: cute.Pointer,
        meta: cute.Pointer,
        w2: cute.Pointer,
        s2: cute.Pointer,
        y: cute.Pointer,
        Storage: cutlass.Constexpr,
    ):
        n_blk = Int32(cute.arch.block_idx()[0])
        tile = Int32(cute.arch.block_idx()[1])
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(Storage)
        if tile < _i32_at(Int64(meta.toint()), 1):
            e, first, live = _chunk(meta, self.experts, tile, self.chunk_rows)
            if (live >= Int32(self.live_min)) & (live <= Int32(self.live_max)):
                tidx = Int32(cute.arch.thread_idx()[0])
                warp_id = tidx // Int32(32)
                lane = tidx % Int32(32)
                ring = shared_ptr_to_u32(storage.ring.data_ptr())
                n0 = n_blk * Int32(self.tile_n)

                a_rows = Int64(act.toint()) + Int64(tile) * Int64(self.chunk_rows) * Int64(self.row_bytes)
                w_rows = Int64(w2.toint()) + (Int64(e) * Int64(self.hidden) + Int64(n0)) * Int64(self.inter // 2)
                s_rows = Int64(s2.toint()) + (Int64(e) * Int64(self.hidden) + Int64(n0)) * Int64(self.scale_row_bytes)

                prefetch = min(self.stages - 1, self.blocks)
                for p in cutlass.range_constexpr(prefetch):
                    self._load_stage(Int32(p), ring, a_rows, w_rows, s_rows, live, tidx)

                warp_m = warp_id // Int32(self.warp_n_count)
                warp_n = warp_id % Int32(self.warp_n_count)
                active = warp_m * Int32(self.warp_rows) < live
                g = lane // Int32(4)
                j = lane % Int32(4)
                acc = cute.make_rmem_tensor(cute.make_layout((self.frags,), stride=(1,)), Float32)
                for v in cutlass.range_constexpr(self.frags):
                    acc[v] = Float32(0.0)

                for block in cutlass.range(self.blocks, unroll=1):
                    if const_expr(self.stages == 2):
                        cute.arch.cp_async_wait_group(0)
                    else:
                        if block + Int32(1) < Int32(self.blocks):
                            cute.arch.cp_async_wait_group(1)
                        else:
                            cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    if block + Int32(self.stages - 1) < Int32(self.blocks):
                        self._load_stage(
                            block + Int32(self.stages - 1), ring, a_rows, w_rows, s_rows, live, tidx
                        )
                    if active:
                        self._mma_stage(
                            block,
                            ring + (block % Int32(self.stages)) * Int32(self.stage_bytes),
                            acc,
                            warp_m,
                            warp_n,
                            lane,
                        )
                    cute.arch.sync_threads()

                if active:
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        for half in cutlass.range_constexpr(2):
                            row = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + g
                            if row < live:
                                for nt in cutlass.range_constexpr(self.n_tiles):
                                    f = 4 * (self.n_tiles * mt + nt) + 2 * half
                                    col = warp_n * Int32(self.warp_cols) + Int32(8 * nt) + Int32(2) * j
                                    st_shared_u32(
                                        ring + row * Int32(self.out_stride) + col * Int32(2),
                                        pack_f32x2_to_bfloat2(acc[f], acc[f + 1]),
                                    )
                cute.arch.sync_threads()

                for q in cutlass.range_constexpr(self.out_iters):
                    c = tidx + Int32(self.threads * q)
                    if const_expr(self.out_vecs % self.threads == 0) or c < Int32(self.out_vecs):
                        row = c // Int32(self.out_segs)
                        seg = c % Int32(self.out_segs)
                        if row < live:
                            v0, v1, v2, v3 = ld_shared_v4_u32(
                                ring + row * Int32(self.out_stride) + seg * Int32(16)
                            )
                            st_global_v4_u32(
                                Int64(y.toint())
                                + ((Int64(first) + Int64(row)) * Int64(self.hidden) + Int64(n0)) * Int64(2)
                                + Int64(seg) * Int64(16),
                                v0,
                                v1,
                                v2,
                                v3,
                            )
