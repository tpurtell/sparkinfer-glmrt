"""Native two-projection Ergo TP expert partials on SM120/121.

Three-regime MXFP4 block-scaled MMA engine with 4-bucket contiguous tile
partitioning inside the exact shipping scratch contract:
- `_ErgoPrep` fuses `row_map`/`ids` compaction, masked-slot counting, and
  4-bucket (`1..16`, `17..96`, `97..128`, `129..192`) tile partitioning into
  a single CTA, letting `compact_ids` exit immediately when unmasked and
  letting each regime dispatch only its contiguous active bucket slice.
- `up_proj` preloads contiguous `up_scale` slabs via 16B `L2::evict_first`
  `cp.async`, uses `k_block=512` (256B/row) on sparse (`16x32`) and mid
  (`96x64`) regimes, and `192x64` `k_block=256` with `L2::evict_first` on
  streamed weights and `act` outputs so `packed` inputs remain pinned in L2.
- Compact `down_proj` (`K <= 1024`) uses pure-linear zero-swizzle/zero-div/
  zero-pad `cp.async` weight & resident-`A` slabs (`~240 GB/s` DRAM read) with
  persistent `16x128` sparse dispatch, double-buffered cross-N-tile `W`
  streaming (`128x64` mid), and grouped N-tile reuse (`192x64` wide),
  preserving exact sequential K64 accumulation and 100% bitwise
  `spec == decode` invariance across every M and every width.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred_l2hint,
    cp_async_u32_shared_global,
    cp_async_u64_shared_global,
    create_l2_evict_first_policy,
    cvt_e4m3_to_f32_via_f16,
    cvt_e4m3x4_to_f32x4,
    cvt_f32_to_e4m3,
    cvt_fp32x2_to_e2m1x2,
    div_rn_f32,
    ld_global_nc_u8,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_f32,
    ld_shared_i32,
    ld_shared_u8,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    mma_m16n8k64_mxfp4,
    pack_f32x2_to_bfloat2_rn,
    pow2_ceil_ue8m0,
    shared_ptr_to_u32,
    st_global_u8,
    st_global_u16,
    st_global_u32,
    st_global_u32_l2hint,
    st_global_v2_u32,
    st_global_v2_u32_l2hint,
    st_global_v4_u32,
    st_global_v4_u32_l2hint,
    st_shared_f32,
    st_shared_i32,
    st_shared_u8,
    st_shared_u16,
    st_shared_u32,
    st_shared_u64,
    st_shared_v4_u32,
    weight_stream_policy,
)
from b12x.attention._shared.kv_int_quant import (compute_asym_scale_zp, fmax_f32, fmin_f32,
                                                 quantize_value_u_asym, sanitize_f32_for_kv_quant)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from b12x.moe._shared.kernels.w4a16.expert_partial import PartialWriter, _fp4_pair, fp8_scale
from ._common import Operand, Scalar, compile_program
from ._fp8_moe_kernels import META_HEAD, _atomic_add_shared_i32, _i32_at, _set_i32, meta_words
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._tp_partials import _ue8m0_scale
from .pointwise import _view

HIDDEN, EXPERTS, TOPK = 8192, 256, 8
MAX_ROWS, SEGMENT_MAX_ROWS = 4096, 8192
# Partial records the down epilogue writes. Not "nvfp4r" (it stores each tile as it finishes,
# before the row maximum is known) and not "i8r" (no 128-column rotation in the epilogue).
PARTIAL_FORMATS = ("bf16", "nvfp4", "fp8", "i8")
# Scratch metadata sizing retains the FFI TILE_ROWS=16 upper bound; _ErgoPrep chunks at CHUNK_ROWS=192.
TILE_ROWS, TILE_COLS = 16, 32
CHUNK_ROWS = 192
MASKED_CNT_WORD = META_HEAD + 2 * EXPERTS  # Reuses the unused active[0] word inside meta.


def _ceil(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _tiles(pairs):
    # Largest possible sum_e ceil(count_e / TILE_ROWS) at this occupancy.
    groups = min(pairs, EXPERTS)
    return groups + (pairs - groups) // TILE_ROWS


def _size(bytes_):
    return (bytes_ + 15) // 16 * 16


def _regions(rows, width):
    pairs = rows * TOPK
    return (meta_words(EXPERTS, _tiles(pairs)) * 4, pairs * 4, pairs * 4,
            rows * (HIDDEN // 2), rows * (HIDDEN // 32),
            pairs * (width // 2), pairs * (width // 32))


@dsl_user_op
def _cvt_f32x2_to_e4m3x2(v0: Float32, v1: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert 2 float32 values to 2 packed E4M3 bytes (v0 in byte 0, v1 in byte 1)."""
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Float32(v0).ir_value(loc=loc, ip=ip), Float32(v1).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 fp8_pair;
            cvt.rn.satfinite.e4m3x2.f32 fp8_pair, $2, $1;
            cvt.u32.u16 $0, fp8_pair;
        }
        """,
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


@dsl_user_op
def _ld_shared_u16_as_u32(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    """Load an aligned 16-bit shared value zero-extended to u32."""
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 h; ld.shared.u16 h, [$1]; cvt.u32.u16 $0, h; }",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


@dsl_user_op
def _ld_global_nc_i64(address: Int64, *, loc=None, ip=None) -> Int64:
    """Load an aligned 64-bit integer through the read-only global cache."""
    return Int64(llvm.inline_asm(
        T.i64(),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.s64 $0, [$1];",
        "=l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


@dsl_user_op
def _ld_shared_i64(smem_addr: Int32, *, loc=None, ip=None) -> Int64:
    """Load an aligned 64-bit integer from shared memory."""
    return Int64(llvm.inline_asm(
        T.i64(),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.s64 $0, [$1];",
        "=l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


@dsl_user_op
def _st_global_u16_l2hint(base_ptr: Int64, value: Uint32, policy: Uint64, *, loc=None, ip=None) -> None:
    """16-bit global store with an L2 cache policy."""
    llvm.inline_asm(
        None,
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip),
         Uint64(policy).ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 h; cvt.u16.u32 h, $1; st.global.L2::cache_hint.b16 [$0], h, $2; }",
        "l,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _pack_quad(values, packed, scales, row, col, width: cutlass.Constexpr, mask=0xFFFFFFFF):
    # Eight adjacent lanes own a single output K32 group.
    amax = Float32(0)
    for j in cutlass.range_constexpr(4):
        amax = cutlass.max(amax, cute.math.abs(values[j]))
    for bit in cutlass.range_constexpr(3):
        amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << bit, mask=mask))
    # Keep zero/subnormal blocks in the representable E8M0 range.
    scale, code = pow2_ceil_ue8m0(div_rn_f32(cutlass.max(amax, Float32(6 * 2.0**-126)), Float32(6)))
    b0 = cvt_fp32x2_to_e2m1x2(div_rn_f32(values[0], scale), div_rn_f32(values[1], scale))
    b1 = cvt_fp32x2_to_e2m1x2(div_rn_f32(values[2], scale), div_rn_f32(values[3], scale))
    st_global_u16(Int64(packed.toint()) + row * Int64(width // 2) + col // Int64(2),
                  b0 | (b1 << Uint32(8)))
    if col % Int64(32) == Int64(0):
        st_global_u8(Int64(scales.toint()) + row * Int64(width // 32) + col // Int64(32), Uint8(code))


class _ErgoPrep:
    """Single-CTA fused route compaction, histogram, and 4-bucket tile partitioner.

    Partitions 192-row expert chunks into four contiguous tile-size buckets inside
    the existing `meta` tile table:
      - Bucket 0: live in 1..16   -> [0, meta[0])
      - Bucket 1: live in 17..96  -> [meta[0], meta[1])
      - Bucket 2: live in 97..128 -> [meta[1], meta[2])
      - Bucket 3: live in 129..192 -> [meta[2], meta[3])
    Stores masked-pair count in `meta[MASKED_CNT_WORD]` so `compact_ids` exits
    immediately when no masked slots are present.
    """

    threads = 1024

    def __init__(self, *, max_tiles: int):
        self.max_tiles = int(max_tiles)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "counts": cute.struct.Align[cute.struct.MemRange[Int32, EXPERTS], 16],
            "cursor": cute.struct.Align[cute.struct.MemRange[Int32, EXPERTS], 16],
            "s0": cute.struct.Align[cute.struct.MemRange[Int32, EXPERTS], 16],
            "s1": cute.struct.Align[cute.struct.MemRange[Int32, EXPERTS], 16],
            "s2": cute.struct.Align[cute.struct.MemRange[Int32, EXPERTS], 16],
            "s3": cute.struct.Align[cute.struct.MemRange[Int32, EXPERTS], 16],
            "masked": cute.struct.Align[cute.struct.MemRange[Int32, 4], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, ids: cute.Pointer, row_map: cute.Pointer, meta: cute.Pointer,
                 pair_indices: cute.Pointer, compact: cute.Pointer,
                 region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        self.kernel(
            _view(ids), _view(row_map), meta, pair_indices, compact, region_rows, rows, self._storage(),
        ).launch(grid=(1, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, ids, row_map, meta: cute.Pointer, pair_indices: cute.Pointer,
               compact: cute.Pointer, region_rows: Int32, rows: Int32, Storage: cutlass.Constexpr):
        tidx = Int32(cute.arch.thread_idx()[0])
        storage = cutlass_utils.SmemAllocator().allocate(Storage)
        counts = storage.counts.get_tensor(cute.make_layout((EXPERTS,)))
        cursor = storage.cursor.get_tensor(cute.make_layout((EXPERTS,)))
        s0 = storage.s0.get_tensor(cute.make_layout((EXPERTS,)))
        s1 = storage.s1.get_tensor(cute.make_layout((EXPERTS,)))
        s2 = storage.s2.get_tensor(cute.make_layout((EXPERTS,)))
        s3 = storage.s3.get_tensor(cute.make_layout((EXPERTS,)))
        masked = storage.masked.get_tensor(cute.make_layout((4,)))
        counts_smem = shared_ptr_to_u32(storage.counts.data_ptr())
        cursor_smem = shared_ptr_to_u32(storage.cursor.data_ptr())
        masked_smem = shared_ptr_to_u32(storage.masked.data_ptr())

        e_count = Int32(EXPERTS)
        m = Int64(meta.toint())
        counts_at = m + Int64(4 * META_HEAD)
        offsets_at = counts_at + Int64(4 * EXPERTS)
        tiles_at = m + Int64(4 * (META_HEAD + 3 * EXPERTS))
        compact_at = Int64(compact.toint())
        indices_at = Int64(pair_indices.toint())
        pairs = region_rows * Int32(TOPK)

        if tidx < e_count:
            counts[tidx] = Int32(0)
        if tidx == Int32(0):
            masked[0] = Int32(0)
        cute.arch.sync_threads()

        # Pass 1: resolve row_map -> expert ID, cache in compact[p], histogram valid & masked.
        p = tidx
        while p < pairs:
            region = p // Int32(TOPK)
            route = p % Int32(TOPK)
            row = Int64(row_map[region])
            e = Int32(-1)
            if row >= Int64(0) and row < Int64(rows):
                e = ids[row * Int64(TOPK) + Int64(route)]
            _set_i32(compact_at, p, e)
            if (e >= Int32(0)) & (e < e_count):
                _atomic_add_shared_i32(counts_smem + e * Int32(4), Int32(1))
            else:
                _atomic_add_shared_i32(masked_smem, Int32(1))
            p = p + Int32(self.threads)
        cute.arch.sync_threads()

        n = Int32(0)
        full_c = Int32(0)
        b0_e = Int32(0)
        b1_e = Int32(0)
        b2_e = Int32(0)
        b3_e = Int32(0)
        if tidx < e_count:
            n = Int32(counts[tidx])
            full_c = n // Int32(CHUNK_ROWS)
            tail = n - full_c * Int32(CHUNK_ROWS)
            b0_e = cutlass.select_((tail >= Int32(1)) & (tail <= Int32(16)), Int32(1), Int32(0))
            b1_e = cutlass.select_((tail >= Int32(17)) & (tail <= Int32(96)), Int32(1), Int32(0))
            b2_e = cutlass.select_((tail >= Int32(97)) & (tail <= Int32(128)), Int32(1), Int32(0))
            b3_e = full_c + cutlass.select_(tail >= Int32(129), Int32(1), Int32(0))
            cursor[tidx] = n
            s0[tidx] = b0_e
            s1[tidx] = b1_e
            s2[tidx] = b2_e
            s3[tidx] = b3_e
        cute.arch.sync_threads()

        step = 1
        while step < EXPERTS:
            ac = Int32(0)
            a0 = Int32(0)
            a1 = Int32(0)
            a2 = Int32(0)
            a3 = Int32(0)
            if (tidx < e_count) & (tidx >= Int32(step)):
                prev = tidx - Int32(step)
                ac = Int32(cursor[prev])
                a0 = Int32(s0[prev])
                a1 = Int32(s1[prev])
                a2 = Int32(s2[prev])
                a3 = Int32(s3[prev])
            cute.arch.sync_threads()
            if (tidx < e_count) & (tidx >= Int32(step)):
                cursor[tidx] = Int32(cursor[tidx]) + ac
                s0[tidx] = Int32(s0[tidx]) + a0
                s1[tidx] = Int32(s1[tidx]) + a1
                s2[tidx] = Int32(s2[tidx]) + a2
                s3[tidx] = Int32(s3[tidx]) + a3
            cute.arch.sync_threads()
            step = step * 2

        if tidx < e_count:
            tot0 = Int32(s0[EXPERTS - 1])
            tot1 = tot0 + Int32(s1[EXPERTS - 1])
            tot2 = tot1 + Int32(s2[EXPERTS - 1])
            tot3 = tot2 + Int32(s3[EXPERTS - 1])
            offset = Int32(cursor[tidx]) - n
            _set_i32(counts_at, tidx, n)
            _set_i32(offsets_at, tidx, offset)
            if b0_e > Int32(0):
                idx0 = Int32(s0[tidx]) - Int32(1)
                if idx0 < Int32(self.max_tiles):
                    _set_i32(tiles_at, idx0, tidx | (full_c << Int32(16)))
            if b1_e > Int32(0):
                idx1 = tot0 + Int32(s1[tidx]) - Int32(1)
                if idx1 < Int32(self.max_tiles):
                    _set_i32(tiles_at, idx1, tidx | (full_c << Int32(16)))
            if b2_e > Int32(0):
                idx2 = tot1 + Int32(s2[tidx]) - Int32(1)
                if idx2 < Int32(self.max_tiles):
                    _set_i32(tiles_at, idx2, tidx | (full_c << Int32(16)))
            base3 = tot2 + Int32(s3[tidx]) - b3_e
            for t in cutlass.range(b3_e, unroll=1):
                if base3 + Int32(t) < Int32(self.max_tiles):
                    _set_i32(tiles_at, base3 + Int32(t), tidx | (Int32(t) << Int32(16)))
            if tidx == e_count - Int32(1):
                _set_i32(m, 0, tot0)
                _set_i32(m, 1, tot1)
                _set_i32(m, 2, tot2)
                _set_i32(m, 3, tot3)
                _set_i32(m, MASKED_CNT_WORD, Int32(masked[0]))
        cute.arch.sync_threads()

        if tidx < e_count:
            cursor[tidx] = Int32(cursor[tidx]) - n
        cute.arch.sync_threads()

        # Pass 2: scatter valid pair indices into expert-grouped positions.
        p = tidx
        while p < pairs:
            e = _i32_at(compact_at, p)
            if (e >= Int32(0)) & (e < e_count):
                position = _atomic_add_shared_i32(cursor_smem + e * Int32(4), Int32(1))
                _set_i32(indices_at, position, p)
            p = p + Int32(self.threads)


class _EpilogueMixin:
    """Shared in-register 4-lane-quad epilogue + coalesced 16B global stores."""

    row_addresses: bool = False

    @cute.jit
    def _store_pair_target(self, pair_smem: Int32, tidx: Int32, pair: Int32, out: cute.Pointer):
        """Cache a tile row's output pair index (contiguous) or resolved 64-bit record pointer (row_addresses).

        When row_addresses is True, `out` is an int64[region_rows] device pointer table where every
        entry in [0, region_rows) points to a 16-byte-aligned region-row buffer of TOPK * row_bytes
        (including row_map holes, which compact_ids zeroes across all TOPK routes).
        """
        if const_expr(self.row_addresses):
            pair64 = Int64(pair)
            region = pair64 // Int64(TOPK)
            route = pair64 % Int64(TOPK)
            row_base = _ld_global_nc_i64(Int64(out.toint()) + region * Int64(8))
            stride_b = Int64(self.n * 2) if const_expr(self.writer.format == "bf16") else Int64(self.writer.stride)
            st_shared_u64(pair_smem + tidx * Int32(8), Uint64(row_base + route * stride_b))
        else:
            st_shared_i32(pair_smem + tidx * Int32(4), pair)

    @cute.jit
    def _epilogue(self, epi_smem: Int32, pair_smem: Int32, acc: cute.Tensor,
                  out: cute.Pointer, out_sf: cute.Pointer, first: Int64, n0: Int32,
                  live: Int32, warp_active, warp_m: Int32, warp_n: Int32,
                  q: Int32, c: Int32, lane: Int32, tidx: Int32, out_policy: Uint64):
        if const_expr(self.smem_fp32_epi):
            if warp_active:
                for mt in cutlass.range_constexpr(self.m_tiles):
                    for half in cutlass.range_constexpr(2):
                        r = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + q
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            f = 4 * (self.n_tiles * mt + nt) + 2 * half
                            col_l = warp_n * Int32(self.warp_cols) + Int32(8 * nt) + Int32(2) * c
                            at_s = epi_smem + (r * Int32(self.tile_n) + col_l) * Int32(4)
                            st_shared_f32(at_s, acc[f])
                            st_shared_f32(at_s + Int32(4), acc[f + 1])
            cute.arch.sync_threads()
            rows_per_pass = self.threads // 8
            for it in cutlass.range_constexpr(_ceil(self.tile_m, rows_per_pass)):
                r = Int32(it * rows_per_pass) + tidx // Int32(8)
                if r < live and r < Int32(self.tile_m):
                    j0 = (tidx % Int32(8)) * Int32(4)
                    grouped = first + Int64(r)
                    mask = Uint32(255) << Uint32((lane // Int32(8)) * Int32(8))
                    for g32 in cutlass.range_constexpr(self.tile_n // 32):
                        col_local = Int32(32 * g32) + j0
                        col = Int64(n0) + Int64(col_local)
                        # Uniform across each 8-lane (32-column) shuffle group since n, n0, and 32*g32 are multiples of 32.
                        if const_expr(self.n % self.tile_n == 0) or col < Int64(self.n):
                            values = cute.make_rmem_tensor((4,), Float32)
                            for j in cutlass.range_constexpr(4):
                                v = ld_shared_f32(
                                    epi_smem + (r * Int32(self.tile_n) + col_local + Int32(j)) * Int32(4))
                                if const_expr(self.up):
                                    v = cutlass.max(Float32(BFloat16(v)), Float32(0))
                                    v = Float32(BFloat16(v * v))
                                values[j] = v
                            if const_expr(self.up):
                                _pack_quad(values, out, out_sf, grouped, col, self.n, mask)
                            else:
                                pair = Int64(ld_shared_i32(pair_smem + r * Int32(4)))
                                self.writer.store(values, _view(out), pair, col, lane, mask)
        elif const_expr(self.up):
            ring_sf = epi_smem + Int32(self.tile_m * (self.tile_n // 2))
            if warp_active:
                for mt in cutlass.range_constexpr(self.m_tiles):
                    for half in cutlass.range_constexpr(2):
                        r = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + q
                        for g32 in cutlass.range_constexpr(self.n_tiles // 4):
                            vals = cute.make_rmem_tensor((8,), Float32)
                            amax = Float32(0.0)
                            for k in cutlass.range_constexpr(4):
                                f = 4 * (self.n_tiles * mt + 4 * g32 + k) + 2 * half
                                v0 = cutlass.max(Float32(BFloat16(acc[f])), Float32(0.0))
                                v0 = Float32(BFloat16(v0 * v0))
                                v1 = cutlass.max(Float32(BFloat16(acc[f + 1])), Float32(0.0))
                                v1 = Float32(BFloat16(v1 * v1))
                                vals[2 * k] = v0
                                vals[2 * k + 1] = v1
                                amax = cutlass.max(amax, cute.math.abs(v0))
                                amax = cutlass.max(amax, cute.math.abs(v1))
                            amax = cutlass.max(
                                amax, cute.arch.shuffle_sync_bfly(amax, offset=1, mask=0xFFFFFFFF))
                            amax = cutlass.max(
                                amax, cute.arch.shuffle_sync_bfly(amax, offset=2, mask=0xFFFFFFFF))
                            scale, sf_code = pow2_ceil_ue8m0(
                                div_rn_f32(cutlass.max(amax, Float32(6 * 2.0**-126)), Float32(6)))
                            col_g = warp_n * Int32(self.warp_cols) + Int32(32 * g32)
                            for k in cutlass.range_constexpr(4):
                                byte_k = cvt_fp32x2_to_e2m1x2(
                                    div_rn_f32(vals[2 * k], scale),
                                    div_rn_f32(vals[2 * k + 1], scale))
                                st_shared_u8(
                                    epi_smem + r * Int32(self.tile_n // 2) + (col_g // Int32(2))
                                    + Int32(4 * k) + c, Uint8(byte_k))
                            if c == Int32(0):
                                st_shared_u8(
                                    ring_sf + r * Int32(self.tile_n // 32) + (col_g // Int32(32)),
                                    Uint8(sf_code))
            cute.arch.sync_threads()
            g_per_row = self.tile_n // 32
            out_base = Int64(out.toint())
            outsf_base = Int64(out_sf.toint())
            for it in cutlass.range_constexpr(_ceil(self.tile_m * g_per_row, self.threads)):
                gi = tidx + Int32(it * self.threads)
                row = gi // Int32(g_per_row)
                g = gi % Int32(g_per_row)
                if row < live and row < Int32(self.tile_m) and (
                        const_expr(self.n % self.tile_n == 0) or n0 + g * Int32(32) < Int32(self.n)):
                    v0, v1, v2, v3 = ld_shared_v4_u32(
                        epi_smem + row * Int32(self.tile_n // 2) + g * Int32(16))
                    grouped = first + Int64(row)
                    dst_p = out_base + grouped * Int64(self.n // 2) + Int64(n0 // Int32(2)) + Int64(g) * Int64(16)
                    if const_expr(self.evict_out):
                        st_global_v4_u32_l2hint(dst_p, v0, v1, v2, v3, out_policy)
                    else:
                        st_global_v4_u32(dst_p, v0, v1, v2, v3)
                    sf_b = ld_shared_u8(ring_sf + row * Int32(g_per_row) + g)
                    st_global_u8(
                        outsf_base + grouped * Int64(self.n // 32) + Int64(n0 // Int32(32)) + Int64(g), sf_b)
        elif const_expr(self.writer.format == "bf16"):
            if warp_active:
                for mt in cutlass.range_constexpr(self.m_tiles):
                    for half in cutlass.range_constexpr(2):
                        r = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + q
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            f = 4 * (self.n_tiles * mt + nt) + 2 * half
                            col_l = warp_n * Int32(self.warp_cols) + Int32(8 * nt) + Int32(2) * c
                            st_shared_u32(epi_smem + (r * Int32(self.tile_n) + col_l) * Int32(2),
                                          pack_f32x2_to_bfloat2_rn(acc[f], acc[f + 1]))
            cute.arch.sync_threads()
            chunks_row = self.tile_n // 8
            out_base = Int64(out.toint())
            for it in cutlass.range_constexpr(_ceil(self.tile_m * chunks_row, self.threads)):
                ci = tidx + Int32(it * self.threads)
                row = ci // Int32(chunks_row)
                ch = ci % Int32(chunks_row)
                if row < live and row < Int32(self.tile_m):
                    if const_expr(self.row_addresses):
                        v0, v1, v2, v3 = ld_shared_v4_u32(
                            epi_smem + row * Int32(self.tile_n * 2) + ch * Int32(16))
                        dst_p = (_ld_shared_i64(pair_smem + row * Int32(8))
                                 + Int64(n0) * Int64(2) + Int64(ch) * Int64(16))
                    else:
                        pair = Int64(ld_shared_i32(pair_smem + row * Int32(4)))
                        v0, v1, v2, v3 = ld_shared_v4_u32(
                            epi_smem + row * Int32(self.tile_n * 2) + ch * Int32(16))
                        dst_p = out_base + pair * Int64(self.n * 2) + Int64(n0 * Int32(2) + ch * Int32(16))
                    if const_expr(self.evict_out):
                        st_global_v4_u32_l2hint(dst_p, v0, v1, v2, v3, out_policy)
                    else:
                        st_global_v4_u32(dst_p, v0, v1, v2, v3)
        elif const_expr(self.writer.format == "fp8"):
            sf_stride_epi = 4 if self.tile_n <= 128 else self.tile_n // 32
            ring_sf = epi_smem + Int32(self.tile_m * self.tile_n)
            if warp_active:
                for mt in cutlass.range_constexpr(self.m_tiles):
                    for half in cutlass.range_constexpr(2):
                        r = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + q
                        for g32 in cutlass.range_constexpr(self.n_tiles // 4):
                            amax = Float32(0.0)
                            for k in cutlass.range_constexpr(4):
                                f = 4 * (self.n_tiles * mt + 4 * g32 + k) + 2 * half
                                amax = cutlass.max(amax, cute.math.abs(acc[f]))
                                amax = cutlass.max(amax, cute.math.abs(acc[f + 1]))
                            amax = cutlass.max(
                                amax, cute.arch.shuffle_sync_bfly(amax, offset=1, mask=0xFFFFFFFF))
                            amax = cutlass.max(
                                amax, cute.arch.shuffle_sync_bfly(amax, offset=2, mask=0xFFFFFFFF))
                            scale, sf_code = Float32(1.0), Uint32(0)
                            if amax > Float32(0.0):
                                scale, sf_code = fp8_scale(amax)
                            col_g = warp_n * Int32(self.warp_cols) + Int32(32 * g32)
                            for k in cutlass.range_constexpr(4):
                                f = 4 * (self.n_tiles * mt + 4 * g32 + k) + 2 * half
                                pair16 = Uint32(0)
                                if amax > Float32(0.0):
                                    pair16 = _cvt_f32x2_to_e4m3x2(
                                        div_rn_f32(acc[f], scale), div_rn_f32(acc[f + 1], scale))
                                st_shared_u16(
                                    epi_smem + r * Int32(self.tile_n) + col_g + Int32(8 * k) + Int32(2) * c,
                                    pair16)
                            if c == Int32(0):
                                st_shared_u8(
                                    ring_sf + r * Int32(sf_stride_epi) + (col_g // Int32(32)),
                                    Uint8(sf_code))
            cute.arch.sync_threads()
            chunks_row = self.tile_n // 16
            out_base = Int64(out.toint())
            stride_b = Int64(self.writer.stride)
            for it in cutlass.range_constexpr(_ceil(self.tile_m * chunks_row, self.threads)):
                ci = tidx + Int32(it * self.threads)
                row = ci // Int32(chunks_row)
                ch = ci % Int32(chunks_row)
                if row < live and row < Int32(self.tile_m):
                    if const_expr(self.row_addresses):
                        v0, v1, v2, v3 = ld_shared_v4_u32(
                            epi_smem + row * Int32(self.tile_n) + ch * Int32(16))
                        dst_p = (_ld_shared_i64(pair_smem + row * Int32(8))
                                 + Int64(n0) + Int64(ch) * Int64(16))
                    else:
                        pair = Int64(ld_shared_i32(pair_smem + row * Int32(4)))
                        v0, v1, v2, v3 = ld_shared_v4_u32(
                            epi_smem + row * Int32(self.tile_n) + ch * Int32(16))
                        dst_p = out_base + pair * stride_b + Int64(n0 + ch * Int32(16))
                    if const_expr(self.evict_out):
                        st_global_v4_u32_l2hint(dst_p, v0, v1, v2, v3, out_policy)
                    else:
                        st_global_v4_u32(dst_p, v0, v1, v2, v3)
            if tidx < live and tidx < Int32(self.tile_m):
                if const_expr(self.row_addresses):
                    sf_word = ld_shared_u32(ring_sf + tidx * Int32(sf_stride_epi))
                    sf_at = (_ld_shared_i64(pair_smem + tidx * Int32(8))
                             + Int64(self.n) + Int64(n0 // Int32(32)))
                else:
                    pair = Int64(ld_shared_i32(pair_smem + tidx * Int32(4)))
                    sf_word = ld_shared_u32(ring_sf + tidx * Int32(sf_stride_epi))
                    sf_at = out_base + pair * stride_b + Int64(self.n) + Int64(n0 // Int32(32))
                if const_expr(self.tile_n == 128):
                    if const_expr(self.evict_out):
                        st_global_u32_l2hint(sf_at, sf_word, out_policy)
                    else:
                        st_global_u32(sf_at, sf_word)
                elif const_expr(self.tile_n == 64):
                    if const_expr(self.evict_out):
                        _st_global_u16_l2hint(sf_at, sf_word, out_policy)
                    else:
                        st_global_u16(sf_at, sf_word)
                else:
                    st_global_u8(sf_at, Uint8(sf_word & Uint32(0xFF)))
        elif const_expr(self.writer.format == "i8"):
            self._epilogue_i8(epi_smem, pair_smem, acc, out, n0, live, warp_active,
                              warp_m, warp_n, c, q, tidx, out_policy)
        else:
            ring_sf = epi_smem + Int32(self.tile_m * (self.tile_n // 2))
            if warp_active:
                for mt in cutlass.range_constexpr(self.m_tiles):
                    for half in cutlass.range_constexpr(2):
                        r = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + q
                        for g16 in cutlass.range_constexpr(self.n_tiles // 2):
                            amax = Float32(0.0)
                            for k in cutlass.range_constexpr(2):
                                f = 4 * (self.n_tiles * mt + 2 * g16 + k) + 2 * half
                                amax = cutlass.max(amax, cute.math.abs(acc[f]))
                                amax = cutlass.max(amax, cute.math.abs(acc[f + 1]))
                            amax = cutlass.max(
                                amax, cute.arch.shuffle_sync_bfly(amax, offset=1, mask=0xFFFFFFFF))
                            amax = cutlass.max(
                                amax, cute.arch.shuffle_sync_bfly(amax, offset=2, mask=0xFFFFFFFF))
                            scale, sf_code = Float32(1.0), Uint32(0)
                            if amax > Float32(0.0):
                                sf_code = cvt_f32_to_e4m3(div_rn_f32(amax, Float32(6.0)))
                                scale = cvt_e4m3_to_f32_via_f16(sf_code)
                                if scale < Float32(2.0 ** -9):
                                    scale, sf_code = Float32(2.0 ** -9), Uint32(1)
                            col_g = warp_n * Int32(self.warp_cols) + Int32(16 * g16)
                            for k in cutlass.range_constexpr(2):
                                f = 4 * (self.n_tiles * mt + 2 * g16 + k) + 2 * half
                                packed = Uint32(0)
                                if amax > Float32(0.0):
                                    packed = _fp4_pair(
                                        div_rn_f32(acc[f], scale), div_rn_f32(acc[f + 1], scale))
                                st_shared_u8(
                                    epi_smem + r * Int32(self.tile_n // 2) + (col_g // Int32(2))
                                    + Int32(4 * k) + c, Uint8(packed))
                            if c == Int32(0):
                                st_shared_u8(
                                    ring_sf + r * Int32(self.tile_n // 16) + (col_g // Int32(16)),
                                    Uint8(sf_code))
            cute.arch.sync_threads()
            chunks_row = self.tile_n // 32
            out_base = Int64(out.toint())
            stride_b = Int64(self.writer.stride)
            for it in cutlass.range_constexpr(_ceil(self.tile_m * chunks_row, self.threads)):
                ci = tidx + Int32(it * self.threads)
                row = ci // Int32(chunks_row)
                ch = ci % Int32(chunks_row)
                if row < live and row < Int32(self.tile_m):
                    if const_expr(self.row_addresses):
                        v0, v1, v2, v3 = ld_shared_v4_u32(
                            epi_smem + row * Int32(self.tile_n // 2) + ch * Int32(16))
                        dst_p = (_ld_shared_i64(pair_smem + row * Int32(8))
                                 + Int64(n0 // Int32(2)) + Int64(ch) * Int64(16))
                    else:
                        pair = Int64(ld_shared_i32(pair_smem + row * Int32(4)))
                        v0, v1, v2, v3 = ld_shared_v4_u32(
                            epi_smem + row * Int32(self.tile_n // 2) + ch * Int32(16))
                        dst_p = out_base + pair * stride_b + Int64(n0 // Int32(2) + ch * Int32(16))
                    if const_expr(self.evict_out):
                        st_global_v4_u32_l2hint(dst_p, v0, v1, v2, v3, out_policy)
                    else:
                        st_global_v4_u32(dst_p, v0, v1, v2, v3)
            if tidx < live and tidx < Int32(self.tile_m):
                if const_expr(self.row_addresses):
                    sf_at = (_ld_shared_i64(pair_smem + tidx * Int32(8))
                             + Int64(self.n // 2) + Int64(n0 // Int32(16)))
                else:
                    pair = Int64(ld_shared_i32(pair_smem + tidx * Int32(4)))
                    sf_at = out_base + pair * stride_b + Int64(self.n // 2) + Int64(n0 // Int32(16))
                if const_expr(self.tile_n == 128):
                    lo, hi = ld_shared_v2_u32(ring_sf + tidx * Int32(8))
                    if const_expr(self.evict_out):
                        st_global_v2_u32_l2hint(sf_at, lo, hi, out_policy)
                    else:
                        st_global_v2_u32(sf_at, lo, hi)
                elif const_expr(self.tile_n == 64):
                    if const_expr(self.evict_out):
                        st_global_u32_l2hint(sf_at, ld_shared_u32(ring_sf + tidx * Int32(4)), out_policy)
                    else:
                        st_global_u32(sf_at, ld_shared_u32(ring_sf + tidx * Int32(4)))
                else:
                    sf_w = _ld_shared_u16_as_u32(ring_sf + tidx * Int32(2))
                    if const_expr(self.evict_out):
                        _st_global_u16_l2hint(sf_at, sf_w, out_policy)
                    else:
                        st_global_u16(sf_at, sf_w)


    @cute.jit
    def _epilogue_i8(self, epi_smem: Int32, pair_smem: Int32, acc: cute.Tensor, out: cute.Pointer,
                     n0: Int32, live: Int32, warp_active, warp_m: Int32, warp_n: Int32,
                     c: Int32, q: Int32, tidx: Int32, out_policy: Uint64):
        """The "i8" record (expert_partial.py; K1 v1 asymmetric per-64 groups) from the F32 tile.

        A group of 64 columns spans two 32-column MMA warps, so each quad first publishes the
        zero-included (lo, hi) of its row's 32 columns, then every quad combines its group's two
        halves and runs the shared group codec (compute_asym_scale_zp + quantize_value_u_asym
        over sanitized values). Minimum and maximum are exact in any order, so the record is the
        one _quantize_quad_i8 writes for the same F32 row, byte for byte.
        """
        cr = self.tile_n // 32
        codes = epi_smem
        bounds = epi_smem + Int32(self.tile_m * self.tile_n)
        meta_s = bounds + Int32(self.tile_m * cr * 8)
        meta_z = meta_s + Int32(self.tile_m * 4)
        if warp_active:
            for mt in cutlass.range_constexpr(self.m_tiles):
                for half in cutlass.range_constexpr(2):
                    r = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + q
                    for g32 in cutlass.range_constexpr(self.n_tiles // 4):
                        lo, hi = Float32(0.0), Float32(0.0)
                        for k in cutlass.range_constexpr(4):
                            f = 4 * (self.n_tiles * mt + 4 * g32 + k) + 2 * half
                            acc[f] = sanitize_f32_for_kv_quant(acc[f])
                            acc[f + 1] = sanitize_f32_for_kv_quant(acc[f + 1])
                            lo = fmin_f32(lo, fmin_f32(acc[f], acc[f + 1]))
                            hi = fmax_f32(hi, fmax_f32(acc[f], acc[f + 1]))
                        for shift in cutlass.range_constexpr(2):
                            lo = fmin_f32(lo, Float32(cute.arch.shuffle_sync_bfly(lo, offset=1 << shift)))
                            hi = fmax_f32(hi, Float32(cute.arch.shuffle_sync_bfly(hi, offset=1 << shift)))
                        if c == Int32(0):
                            chunk = (warp_n * Int32(self.warp_cols) + Int32(32 * g32)) // Int32(32)
                            at = bounds + (r * Int32(cr) + chunk) * Int32(8)
                            st_shared_f32(at, lo)
                            st_shared_f32(at + Int32(4), hi)
        cute.arch.sync_threads()
        if warp_active:
            for mt in cutlass.range_constexpr(self.m_tiles):
                for half in cutlass.range_constexpr(2):
                    r = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + q
                    for g32 in cutlass.range_constexpr(self.n_tiles // 4):
                        col_g = warp_n * Int32(self.warp_cols) + Int32(32 * g32)
                        chunk = col_g // Int32(32)
                        at = bounds + r * Int32(cr * 8)
                        lo = fmin_f32(ld_shared_f32(at + chunk * Int32(8)),
                                      ld_shared_f32(at + (chunk ^ Int32(1)) * Int32(8)))
                        hi = fmax_f32(ld_shared_f32(at + chunk * Int32(8) + Int32(4)),
                                      ld_shared_f32(at + (chunk ^ Int32(1)) * Int32(8) + Int32(4)))
                        bits, scale, zero = compute_asym_scale_zp(lo, hi, 255)
                        for k in cutlass.range_constexpr(4):
                            f = 4 * (self.n_tiles * mt + 4 * g32 + k) + 2 * half
                            c0, c1 = Int32(0), Int32(0)
                            if scale > Float32(0.0):
                                c0 = quantize_value_u_asym(acc[f], scale, zero, 255)
                                c1 = quantize_value_u_asym(acc[f + 1], scale, zero, 255)
                            st_shared_u16(codes + r * Int32(self.tile_n) + col_g + Int32(8 * k) + Int32(2) * c,
                                          Uint32(c0) | (Uint32(c1) << Uint32(8)))
                        if c == Int32(0) and (chunk & Int32(1)) == Int32(0):
                            g = chunk >> Int32(1)
                            st_shared_u16(meta_s + r * Int32(4) + g * Int32(2), bits)
                            st_shared_u8(meta_z + r * Int32(4) + g, Uint8(zero & Int32(0xFF)))
        cute.arch.sync_threads()
        chunks_row = self.tile_n // 16
        out_base = Int64(out.toint())
        stride_b = Int64(self.writer.stride)
        width = self.writer.width
        for it in cutlass.range_constexpr(_ceil(self.tile_m * chunks_row, self.threads)):
            ci = tidx + Int32(it * self.threads)
            row = ci // Int32(chunks_row)
            ch = ci % Int32(chunks_row)
            if row < live and row < Int32(self.tile_m):
                if const_expr(self.row_addresses):
                    v0, v1, v2, v3 = ld_shared_v4_u32(codes + row * Int32(self.tile_n) + ch * Int32(16))
                    dst_p = (_ld_shared_i64(pair_smem + row * Int32(8))
                             + Int64(n0) + Int64(ch) * Int64(16))
                else:
                    pair = Int64(ld_shared_i32(pair_smem + row * Int32(4)))
                    v0, v1, v2, v3 = ld_shared_v4_u32(codes + row * Int32(self.tile_n) + ch * Int32(16))
                    dst_p = out_base + pair * stride_b + Int64(n0 + ch * Int32(16))
                if const_expr(self.evict_out):
                    st_global_v4_u32_l2hint(dst_p, v0, v1, v2, v3, out_policy)
                else:
                    st_global_v4_u32(dst_p, v0, v1, v2, v3)
        if tidx < live and tidx < Int32(self.tile_m):
            if const_expr(self.row_addresses):
                pair_base = _ld_shared_i64(pair_smem + tidx * Int32(8))
                group0 = Int64(n0 // Int32(64))
                scale_at = pair_base + Int64(width) + group0 * Int64(2)
                zp_at = pair_base + Int64(width + width // 32) + group0
            else:
                pair = Int64(ld_shared_i32(pair_smem + tidx * Int32(4)))
                group0 = Int64(n0 // Int32(64))
                scale_at = out_base + pair * stride_b + Int64(width) + group0 * Int64(2)
                zp_at = out_base + pair * stride_b + Int64(width + width // 32) + group0
            if const_expr(self.tile_n == 128):
                s_word = ld_shared_u32(meta_s + tidx * Int32(4))
                z_word = _ld_shared_u16_as_u32(meta_z + tidx * Int32(4))
                if const_expr(self.evict_out):
                    st_global_u32_l2hint(scale_at, s_word, out_policy)
                    _st_global_u16_l2hint(zp_at, z_word, out_policy)
                else:
                    st_global_u32(scale_at, s_word)
                    st_global_u16(zp_at, z_word)
            else:
                s_half = _ld_shared_u16_as_u32(meta_s + tidx * Int32(4))
                if const_expr(self.evict_out):
                    _st_global_u16_l2hint(scale_at, s_half, out_policy)
                else:
                    st_global_u16(scale_at, s_half)
                st_global_u8(zp_at, Uint8(ld_shared_u8(meta_z + tidx * Int32(4))))


def _check_i8_tile(proj) -> None:
    """The "i8" down epilogue: whole 64-column groups per tile, MMA warps of 32 columns or more,
    and one thread per tile row for the per-row metadata stores."""
    if proj.tile_n not in (64, 128) or proj.warp_cols < 32 or proj.warp_cols % 32 or proj.threads < proj.tile_m:
        raise ValueError(f"the i8 partial epilogue needs a 64/128-column tile of >= 32-column warps "
                         f"and a thread per row, not {proj.tile_m}x{proj.tile_n} over {proj.warp_cols}-column warps")


def _compute_epi_bytes(up: bool, tile_m: int, tile_n: int, warp_cols: int, fmt: str) -> int:
    if warp_cols < 32:
        return _size(tile_m * tile_n * 4)
    if up:
        return _size(tile_m * (tile_n // 2) + tile_m * (tile_n // 32))
    if fmt == "bf16":
        return _size(tile_m * tile_n * 2)
    if fmt == "i8":
        # u8 codes, then (lo, hi) F32 bounds per row and 32 columns, then one word of FP16 scales
        # and one word of zero points per row (a tile holds at most two groups of 64).
        return _size(tile_m * tile_n + tile_m * (tile_n // 32) * 8 + tile_m * 8)
    if fmt == "fp8":
        sf_row = 4 if tile_n <= 128 else tile_n // 32
        return _size(tile_m * tile_n + tile_m * sf_row)
    return _size(tile_m * (tile_n // 2) + tile_m * (tile_n // 16))


class _TiledMxfp4Projection(_EpilogueMixin):
    """Pipelined cp.async + swizzled ldmatrix + K64 MXFP4 MMA projection.

    Used for all `up_proj` regimes (with contiguous prologue `up_scale` preload and
    optional `k_block=512`), `w=1024` `down_proj` wide (`97..192`), and wide
    coordinator `down_proj` slices (`w=2048/4096`).
    """

    def __init__(self, *, k: int, n: int, up: bool, writer: PartialWriter,
                 tile_m: int, tile_n: int, k_block: int, stages: int,
                 bucket_lo: int, bucket_hi: int, warp_m_cnt: int, warp_n_cnt: int,
                 use_l2_evict: bool = True, evict_out: bool = True,
                 preload_scales: bool = False, preload_up_sfb: bool = False,
                 row_addresses: bool = False):
        self.k, self.n, self.up, self.writer = int(k), int(n), bool(up), writer
        self.tile_m, self.tile_n = int(tile_m), int(tile_n)
        self.k_block, self.stages = int(k_block), int(stages)
        self.bucket_lo, self.bucket_hi = int(bucket_lo), int(bucket_hi)
        self.warp_m_cnt, self.warp_n_cnt = int(warp_m_cnt), int(warp_n_cnt)
        self.use_l2_evict = bool(use_l2_evict)
        self.evict_out = bool(evict_out)
        self.preload_scales = bool(preload_scales)
        self.preload_up_sfb = bool(preload_up_sfb)
        self.row_addresses = bool(row_addresses)
        self.threads = 32 * self.warp_m_cnt * self.warp_n_cnt
        self.warp_rows = self.tile_m // self.warp_m_cnt
        self.warp_cols = self.tile_n // self.warp_n_cnt
        self.m_tiles = self.warp_rows // 16
        self.n_tiles = self.warp_cols // 8
        self.frags = 4 * self.m_tiles * self.n_tiles
        self.blocks = _ceil(self.k, self.k_block)
        self.row_bytes = self.k_block // 2
        self.chunks = self.row_bytes // 16
        self.k_groups = self.k // 32
        self.s_bytes = self.k_block // 32
        self.s_stride = 16 if self.s_bytes >= 16 else (8 if self.s_bytes >= 8 else 4)
        self.s_words = self.s_stride // 4
        self.n_groups = _ceil(self.n, self.tile_n)

        self.tile_bytes = self.tile_m * self.row_bytes
        self.weight_bytes = self.tile_n * self.row_bytes
        self.sfa_off = self.tile_bytes + self.weight_bytes
        self.sfa_bytes = 0 if self.preload_scales else self.tile_m * self.s_stride
        self.sfb_off = self.sfa_off + self.sfa_bytes
        self.sfb_bytes = 0 if (self.preload_scales or self.preload_up_sfb) else self.tile_n * self.s_stride
        self.stage_bytes = _size(self.sfb_off + self.sfb_bytes)
        self.sfa_slab_bytes = _size(self.tile_m * self.k_groups) if self.preload_scales else 0
        self.sfb_slab_bytes = _size(self.tile_n * self.k_groups) if (
            self.preload_scales or self.preload_up_sfb) else 0
        self.smem_fp32_epi = self.warp_cols < 32
        if not self.up and self.row_addresses and (self.smem_fp32_epi or self.threads < self.tile_m):
            raise ValueError("row-addressed down epilogue requires >= 32 warp columns and threads >= tile_m")
        if not self.up and self.writer.format == "i8":
            _check_i8_tile(self)
        epi_bytes = _compute_epi_bytes(self.up, self.tile_m, self.tile_n, self.warp_cols, self.writer.format)
        self.ring_bytes = max(self.stages * self.stage_bytes, epi_bytes)
        pair_bytes = 0 if self.up else (8 if self.row_addresses else 4) * self.tile_m
        smem = self.ring_bytes + self.sfa_slab_bytes + self.sfb_slab_bytes + pair_bytes
        if smem > 99 * 1024:
            raise ValueError(f"A4 tiled projection shared memory {smem} exceeds 99 KiB")

    def _storage(self):
        class Storage:
            pass

        ann = {
            "ring": cute.struct.Align[cute.struct.MemRange[Uint8, self.ring_bytes], 128],
        }
        if self.preload_scales:
            ann["sfa_slab"] = cute.struct.Align[cute.struct.MemRange[Uint8, self.sfa_slab_bytes], 16]
            ann["sfb_slab"] = cute.struct.Align[cute.struct.MemRange[Uint8, self.sfb_slab_bytes], 16]
        elif self.preload_up_sfb:
            ann["sfb_slab"] = cute.struct.Align[cute.struct.MemRange[Uint8, self.sfb_slab_bytes], 16]
        if not self.up:
            pair_type = Int64 if self.row_addresses else Int32
            ann["pairs"] = cute.struct.Align[cute.struct.MemRange[pair_type, self.tile_m], 16]
        Storage.__annotations__ = ann
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, act: cute.Pointer, act_sf: cute.Pointer, weight: cute.Pointer,
                 weight_sf: cute.Pointer, meta: cute.Pointer, pair_indices: cute.Pointer,
                 out: cute.Pointer, out_sf: cute.Pointer, tiles: Int32, stream: cuda.CUstream):
        if tiles > Int32(0):
            self.kernel(
                act, act_sf, weight, weight_sf, _view(meta), _view(pair_indices),
                out, out_sf, self._storage(),
            ).launch(
                grid=(self.n_groups, tiles, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

    @cute.jit
    def _swizzle(self, row: Int32) -> Int32:
        if const_expr(self.row_bytes >= 128):
            return row & Int32(7)
        elif const_expr(self.row_bytes == 64):
            return (row >> Int32(1)) & Int32(3)
        else:
            return (row >> Int32(2)) & Int32(1)

    @cute.jit
    def _load_sf_row(self, dst: Int32, row_addr: Int64, block: Int32,
                     aligned_known: cutlass.Constexpr, runtime_aligned: Int32):
        if const_expr(self.s_bytes == 16):
            cp_async4_shared_global(dst, row_addr + Int64(block) * Int64(16))
        elif const_expr(self.k_groups % self.s_bytes == 0 and self.s_bytes >= 4):
            use_async = Int32(1) if const_expr(aligned_known) else runtime_aligned
            if use_async != Int32(0):
                if const_expr(self.s_bytes == 8):
                    cp_async_u64_shared_global(dst, row_addr + Int64(block) * Int64(8))
                else:
                    cp_async_u32_shared_global(dst, row_addr + Int64(block) * Int64(4))
            else:
                for wi in cutlass.range_constexpr(self.s_words):
                    col0 = block * Int32(self.s_bytes) + Int32(wi * 4)
                    word = Uint32(0)
                    for b in cutlass.range_constexpr(4):
                        word = word | (ld_global_nc_u8(row_addr + Int64(col0 + b)) << Uint32(8 * b))
                    st_shared_u32(dst + Int32(wi * 4), word)
        else:
            nb = 4 if self.s_bytes >= 4 else self.s_bytes
            for wi in cutlass.range_constexpr(self.s_words):
                col0 = block * Int32(self.s_bytes) + Int32(wi * 4)
                word = Uint32(0)
                for b in cutlass.range_constexpr(nb):
                    if const_expr(self.k_groups % self.s_bytes == 0):
                        word = word | (ld_global_nc_u8(row_addr + Int64(col0 + b)) << Uint32(8 * b))
                    else:
                        if col0 + Int32(b) < Int32(self.k_groups):
                            word = word | (ld_global_nc_u8(row_addr + Int64(col0 + b)) << Uint32(8 * b))
                st_shared_u32(dst + Int32(wi * 4), word)

    @cute.jit
    def _load_stage(self, block: Int32, ring: Int32, a_src: cute.Tensor, as_src: Int64,
                    w_base: Int64, ws_base: Int64, live_cols: Int32, ws_aligned: Int32,
                    l2_policy: Uint64, tidx: Int32):
        stage = ring + (block % Int32(self.stages)) * Int32(self.stage_bytes)
        iters_a = _ceil(self.tile_m * self.chunks, self.threads)
        for q in cutlass.range_constexpr(iters_a):
            idx = tidx + Int32(q * self.threads)
            row = idx // Int32(self.chunks)
            piece = idx % Int32(self.chunks)
            if const_expr((self.tile_m * self.chunks) % self.threads == 0) or row < Int32(self.tile_m):
                dst = stage + row * Int32(self.row_bytes) + (piece ^ self._swizzle(row)) * Int32(16)
                if a_src[q] >= Int64(0):
                    if const_expr(self.k % self.k_block == 0):
                        cp_async4_shared_global(dst, a_src[q] + Int64(block) * Int64(self.row_bytes))
                    else:
                        if block * Int32(self.row_bytes) + piece * Int32(16) < Int32(self.k // 2):
                            cp_async4_shared_global(dst, a_src[q] + Int64(block) * Int64(self.row_bytes))
                        else:
                            st_shared_v4_u32(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        iters_w = _ceil(self.tile_n * self.chunks, self.threads)
        for q in cutlass.range_constexpr(iters_w):
            idx = tidx + Int32(q * self.threads)
            row = idx // Int32(self.chunks)
            piece = idx % Int32(self.chunks)
            if const_expr((self.tile_n * self.chunks) % self.threads == 0) or row < Int32(self.tile_n):
                dst = stage + Int32(self.tile_bytes) + row * Int32(self.row_bytes) + (
                    piece ^ self._swizzle(row)) * Int32(16)
                valid_n = Int32(1) if const_expr(self.n % self.tile_n == 0) else Int32(row < live_cols)
                valid_k = Int32(1) if const_expr(self.k % self.k_block == 0) else Int32(
                    block * Int32(self.row_bytes) + piece * Int32(16) < Int32(self.k // 2))
                if (valid_n != Int32(0)) & (valid_k != Int32(0)):
                    src = w_base + Int64(row) * Int64(self.k // 2) + Int64(block) * Int64(self.row_bytes) + Int64(
                        piece) * Int64(16)
                    if const_expr(self.use_l2_evict):
                        cp_async4_shared_global_pred_l2hint(dst, src, Int32(1), l2_policy)
                    else:
                        cp_async4_shared_global(dst, src)
                else:
                    st_shared_v4_u32(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        if const_expr(not self.preload_scales):
            if tidx < Int32(self.tile_m):
                dst = stage + Int32(self.sfa_off) + tidx * Int32(self.s_stride)
                if as_src >= Int64(0):
                    self._load_sf_row(dst, as_src, block, True, Int32(1))
            if const_expr(not self.preload_up_sfb):
                if const_expr(self.threads >= self.tile_m + self.tile_n):
                    if tidx >= Int32(self.tile_m) and tidx < Int32(self.tile_m + self.tile_n):
                        ws_row = tidx - Int32(self.tile_m)
                        dst = stage + Int32(self.sfb_off) + ws_row * Int32(self.s_stride)
                        if const_expr(self.n % self.tile_n == 0) or ws_row < live_cols:
                            self._load_sf_row(dst, ws_base + Int64(ws_row) * Int64(self.k_groups),
                                              block, self.up, ws_aligned)
                        else:
                            for wi in cutlass.range_constexpr(self.s_words):
                                st_shared_u32(dst + Int32(wi * 4), Uint32(0))
                else:
                    for q in cutlass.range_constexpr(_ceil(self.tile_n, self.threads)):
                        ws_row = tidx + Int32(q * self.threads)
                        if const_expr(self.tile_n % self.threads == 0) or ws_row < Int32(self.tile_n):
                            dst = stage + Int32(self.sfb_off) + ws_row * Int32(self.s_stride)
                            if const_expr(self.n % self.tile_n == 0) or ws_row < live_cols:
                                self._load_sf_row(dst, ws_base + Int64(ws_row) * Int64(self.k_groups),
                                                  block, self.up, ws_aligned)
                            else:
                                for wi in cutlass.range_constexpr(self.s_words):
                                    st_shared_u32(dst + Int32(wi * 4), Uint32(0))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _read_slab_sf(self, slab: Int32, row: Int32, k32: Int32) -> Uint32:
        base = slab + row * Int32(self.k_groups) + k32
        if const_expr(self.k % self.k_block == 0 and self.k_groups % 2 == 0):
            return _ld_shared_u16_as_u32(base)
        elif const_expr(self.k_groups % 2 == 0):
            res = Uint32(0)
            if k32 < Int32(self.k_groups):
                res = _ld_shared_u16_as_u32(base)
            return res
        else:
            b0 = Uint32(0)
            b1 = Uint32(0)
            if k32 < Int32(self.k_groups):
                b0 = Uint32(ld_shared_u8(base))
            if k32 + Int32(1) < Int32(self.k_groups):
                b1 = Uint32(ld_shared_u8(base + Int32(1)))
            return b0 | (b1 << Uint32(8))

    @cute.jit
    def _mma_stage(self, block: Int32, stage: Int32, sfa_slab: Int32, sfb_slab: Int32,
                   acc: cute.Tensor, warp_m: Int32, warp_n: Int32,
                   q: Int32, c: Int32, mat: Int32, mrow: Int32):
        sa = stage
        sw = stage + Int32(self.tile_bytes)
        ssa = stage + Int32(self.sfa_off)
        ssb = stage + Int32(self.sfb_off)
        swz = self._swizzle(mrow)
        if const_expr(self.preload_scales and self.k_block == 256 and self.k % self.k_block == 0):
            for step in cutlass.range(4, unroll=2):
                apiece = ((Int32(2) * step + (mat >> Int32(1))) ^ swz) * Int32(16)
                bpiece = ((Int32(2) * step + (mat & Int32(1))) ^ swz) * Int32(16)
                k32 = block * Int32(self.s_bytes) + Int32(2) * step
                sfa = cute.make_rmem_tensor((self.m_tiles,), Uint32)
                a = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
                for mt in cutlass.range_constexpr(self.m_tiles):
                    r0 = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + q + Int32(8) * (c & Int32(1))
                    sfa[mt] = self._read_slab_sf(sfa_slab, r0, k32)
                    arow = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + Int32(8) * (mat & Int32(1)) + mrow
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(sa + arow * Int32(self.row_bytes) + apiece)
                    a[4 * mt], a[4 * mt + 1], a[4 * mt + 2], a[4 * mt + 3] = a0, a1, a2, a3
                for pair in cutlass.range_constexpr(self.n_tiles // 2):
                    bcol = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + Int32(8) * (mat >> Int32(1)) + mrow
                    b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(sw + bcol * Int32(self.row_bytes) + bpiece)
                    c0 = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + q
                    sfb0 = self._read_slab_sf(sfb_slab, c0, k32)
                    sfb1 = self._read_slab_sf(sfb_slab, c0 + Int32(8), k32)
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        f0 = 4 * (self.n_tiles * mt + 2 * pair)
                        d0, d1, d2, d3 = mma_m16n8k64_mxfp4(
                            acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3],
                            a[4 * mt], a[4 * mt + 1], a[4 * mt + 2], a[4 * mt + 3],
                            b0, b1, sfa[mt], sfb0)
                        acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3] = d0, d1, d2, d3
                        f1 = f0 + 4
                        e0, e1, e2, e3 = mma_m16n8k64_mxfp4(
                            acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3],
                            a[4 * mt], a[4 * mt + 1], a[4 * mt + 2], a[4 * mt + 3],
                            b2, b3, sfa[mt], sfb1)
                        acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3] = e0, e1, e2, e3
        else:
            for step in cutlass.range_constexpr(self.k_block // 64):
                apiece = ((Int32(2 * step) + (mat >> Int32(1))) ^ swz) * Int32(16)
                bpiece = ((Int32(2 * step) + (mat & Int32(1))) ^ swz) * Int32(16)
                sf_word_off = Int32((step // 2) * 4)
                k32 = block * Int32(self.s_bytes) + Int32(2 * step)
                if const_expr(self.m_tiles > self.n_tiles // 2 and self.n_tiles <= 4 and not self.preload_scales):
                    bw = cute.make_rmem_tensor((2 * self.n_tiles,), Uint32)
                    sfb = cute.make_rmem_tensor((self.n_tiles,), Uint32)
                    for pair in cutlass.range_constexpr(self.n_tiles // 2):
                        bcol = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + Int32(8) * (mat >> Int32(1)) + mrow
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(sw + bcol * Int32(self.row_bytes) + bpiece)
                        bw[4 * pair], bw[4 * pair + 1], bw[4 * pair + 2], bw[4 * pair + 3] = b0, b1, b2, b3
                        c0 = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + q
                        if const_expr(self.preload_up_sfb):
                            r0 = ld_shared_u32(sfb_slab + c0 * Int32(self.k_groups) + (k32 & Int32(-4)))
                            r1 = ld_shared_u32(sfb_slab + (c0 + Int32(8)) * Int32(self.k_groups) + (k32 & Int32(-4)))
                        else:
                            r0 = ld_shared_u32(ssb + c0 * Int32(self.s_stride) + sf_word_off)
                            r1 = ld_shared_u32(ssb + (c0 + Int32(8)) * Int32(self.s_stride) + sf_word_off)
                        sfb[2 * pair] = r0 >> Uint32(16) if const_expr(step % 2 == 1) else r0
                        sfb[2 * pair + 1] = r1 >> Uint32(16) if const_expr(step % 2 == 1) else r1
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        r0 = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + q + Int32(8) * (c & Int32(1))
                        raw_sfa = ld_shared_u32(ssa + r0 * Int32(self.s_stride) + sf_word_off)
                        sfa_val = raw_sfa >> Uint32(16) if const_expr(step % 2 == 1) else raw_sfa
                        arow = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + Int32(8) * (mat & Int32(1)) + mrow
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(sa + arow * Int32(self.row_bytes) + apiece)
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            f = 4 * (self.n_tiles * mt + nt)
                            d0, d1, d2, d3 = mma_m16n8k64_mxfp4(
                                acc[f], acc[f + 1], acc[f + 2], acc[f + 3],
                                a0, a1, a2, a3, bw[2 * nt], bw[2 * nt + 1], sfa_val, sfb[nt])
                            acc[f], acc[f + 1], acc[f + 2], acc[f + 3] = d0, d1, d2, d3
                else:
                    sfa = cute.make_rmem_tensor((self.m_tiles,), Uint32)
                    a = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        r0 = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + q + Int32(8) * (c & Int32(1))
                        if const_expr(self.preload_scales):
                            sfa[mt] = self._read_slab_sf(sfa_slab, r0, k32)
                        else:
                            raw_sfa = ld_shared_u32(ssa + r0 * Int32(self.s_stride) + sf_word_off)
                            sfa[mt] = raw_sfa >> Uint32(16) if const_expr(step % 2 == 1) else raw_sfa
                        arow = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + Int32(8) * (mat & Int32(1)) + mrow
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(sa + arow * Int32(self.row_bytes) + apiece)
                        a[4 * mt], a[4 * mt + 1], a[4 * mt + 2], a[4 * mt + 3] = a0, a1, a2, a3
                    for pair in cutlass.range_constexpr(self.n_tiles // 2):
                        bcol = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + Int32(8) * (mat >> Int32(1)) + mrow
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(sw + bcol * Int32(self.row_bytes) + bpiece)
                        c0 = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + q
                        if const_expr(self.preload_scales):
                            sfb0 = self._read_slab_sf(sfb_slab, c0, k32)
                            sfb1 = self._read_slab_sf(sfb_slab, c0 + Int32(8), k32)
                        elif const_expr(self.preload_up_sfb):
                            raw_sfb0 = ld_shared_u32(sfb_slab + c0 * Int32(self.k_groups) + (k32 & Int32(-4)))
                            raw_sfb1 = ld_shared_u32(
                                sfb_slab + (c0 + Int32(8)) * Int32(self.k_groups) + (k32 & Int32(-4)))
                            sfb0 = raw_sfb0 >> Uint32(16) if const_expr(step % 2 == 1) else raw_sfb0
                            sfb1 = raw_sfb1 >> Uint32(16) if const_expr(step % 2 == 1) else raw_sfb1
                        else:
                            raw_sfb0 = ld_shared_u32(ssb + c0 * Int32(self.s_stride) + sf_word_off)
                            raw_sfb1 = ld_shared_u32(ssb + (c0 + Int32(8)) * Int32(self.s_stride) + sf_word_off)
                            sfb0 = raw_sfb0 >> Uint32(16) if const_expr(step % 2 == 1) else raw_sfb0
                            sfb1 = raw_sfb1 >> Uint32(16) if const_expr(step % 2 == 1) else raw_sfb1
                        for mt in cutlass.range_constexpr(self.m_tiles):
                            f0 = 4 * (self.n_tiles * mt + 2 * pair)
                            d0, d1, d2, d3 = mma_m16n8k64_mxfp4(
                                acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3],
                                a[4 * mt], a[4 * mt + 1], a[4 * mt + 2], a[4 * mt + 3],
                                b0, b1, sfa[mt], sfb0)
                            acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3] = d0, d1, d2, d3
                            f1 = f0 + 4
                            e0, e1, e2, e3 = mma_m16n8k64_mxfp4(
                                acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3],
                                a[4 * mt], a[4 * mt + 1], a[4 * mt + 2], a[4 * mt + 3],
                                b2, b3, sfa[mt], sfb1)
                            acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3] = e0, e1, e2, e3

    @cute.kernel
    def kernel(self, act: cute.Pointer, act_sf: cute.Pointer, weight: cute.Pointer,
               weight_sf: cute.Pointer, meta, pair_indices, out: cute.Pointer,
               out_sf: cute.Pointer, Storage: cutlass.Constexpr):
        block_col = Int32(cute.arch.block_idx()[0])
        rel_tile = Int32(cute.arch.block_idx()[1])
        storage = cutlass_utils.SmemAllocator().allocate(Storage)
        t_lo = Int32(0) if const_expr(self.bucket_lo == 0) else meta[self.bucket_lo - 1]
        t_hi = meta[self.bucket_hi - 1]
        if rel_tile < t_hi - t_lo:
            tile = t_lo + rel_tile
            code = meta[META_HEAD + 3 * EXPERTS + tile]
            expert, chunk = code & Int32(65535), code >> Int32(16)
            rem = meta[META_HEAD + expert] - chunk * Int32(CHUNK_ROWS)
            live = cutlass.min(rem, Int32(CHUNK_ROWS))
            tidx = Int32(cute.arch.thread_idx()[0])
            warp_id = tidx // Int32(32)
            lane = tidx % Int32(32)
            warp_m = warp_id // Int32(self.warp_n_cnt)
            warp_n = warp_id % Int32(self.warp_n_cnt)
            first = Int64(meta[META_HEAD + EXPERTS + expert]) + Int64(chunk) * Int64(CHUNK_ROWS)
            n0 = block_col * Int32(self.tile_n)
            live_cols = Int32(self.tile_n)
            if const_expr(self.n % self.tile_n != 0):
                live_cols = cutlass.min(Int32(self.tile_n), Int32(self.n) - n0)
            ring = shared_ptr_to_u32(storage.ring.data_ptr())
            sfa_slab = shared_ptr_to_u32(storage.sfa_slab.data_ptr()) if const_expr(self.preload_scales) else Int32(0)
            sfb_slab = shared_ptr_to_u32(storage.sfb_slab.data_ptr()) if const_expr(
                self.preload_scales or self.preload_up_sfb) else Int32(0)
            pair_smem = shared_ptr_to_u32(storage.pairs.data_ptr()) if const_expr(not self.up) else Int32(0)
            out_policy = create_l2_evict_first_policy()
            l2_policy = weight_stream_policy(Int32(rem <= Int32(CHUNK_ROWS)))

            iters_a = _ceil(self.tile_m * self.chunks, self.threads)
            a_src = cute.make_rmem_tensor((iters_a,), Int64)
            act_base = Int64(act.toint())
            for q_i in cutlass.range_constexpr(iters_a):
                idx = tidx + Int32(q_i * self.threads)
                row = idx // Int32(self.chunks)
                piece = idx % Int32(self.chunks)
                a_src[q_i] = Int64(-1)
                if row < live and row < Int32(self.tile_m):
                    at = first + Int64(row)
                    if const_expr(self.up):
                        at = Int64(pair_indices[at]) // Int64(TOPK)
                    a_src[q_i] = act_base + at * Int64(self.k // 2) + Int64(piece) * Int64(16)
            as_src = Int64(-1)
            if const_expr(not self.preload_scales):
                if tidx < live and tidx < Int32(self.tile_m):
                    at = first + Int64(tidx)
                    if const_expr(self.up):
                        at = Int64(pair_indices[at]) // Int64(TOPK)
                    as_src = Int64(act_sf.toint()) + at * Int64(self.k_groups)
            if const_expr(not self.up):
                if tidx < live and tidx < Int32(self.tile_m):
                    self._store_pair_target(pair_smem, tidx, Int32(pair_indices[first + Int64(tidx)]), out)

            w_row0 = Int64(expert) * Int64(self.n) + Int64(n0)
            w_base = Int64(weight.toint()) + w_row0 * Int64(self.k // 2)
            ws_base = Int64(weight_sf.toint()) + w_row0 * Int64(self.k_groups)
            ws_aligned = Int32(1)
            if const_expr((not self.preload_scales) and (not self.up)
                          and self.k_groups % self.s_bytes == 0 and self.s_bytes >= 4):
                ws_aligned = Int32((Int32(ws_base) & Int32(self.s_bytes - 1)) == Int32(0))

            if const_expr(self.preload_scales):
                total_sfb = self.tile_n * self.k_groups
                if (Int32(ws_base) & Int32(15)) == Int32(0):
                    n16 = total_sfb // 16
                    for sq in cutlass.range_constexpr(_ceil(n16, self.threads)):
                        s_idx = tidx + Int32(sq * self.threads)
                        if s_idx < Int32(n16):
                            if const_expr(self.use_l2_evict):
                                cp_async4_shared_global_pred_l2hint(
                                    sfb_slab + s_idx * Int32(16), ws_base + Int64(s_idx) * Int64(16),
                                    Int32(1), l2_policy)
                            else:
                                cp_async4_shared_global(
                                    sfb_slab + s_idx * Int32(16), ws_base + Int64(s_idx) * Int64(16))
                else:
                    for sq in cutlass.range_constexpr(_ceil(total_sfb, self.threads)):
                        s_idx = tidx + Int32(sq * self.threads)
                        if s_idx < Int32(total_sfb):
                            st_shared_u8(sfb_slab + s_idx, Uint8(ld_global_nc_u8(ws_base + Int64(s_idx))))
            elif const_expr(self.preload_up_sfb):
                n16 = (self.tile_n * self.k_groups) // 16
                live16 = (live_cols * Int32(self.k_groups)) // Int32(16)
                for sq in cutlass.range_constexpr(_ceil(n16, self.threads)):
                    s_idx = tidx + Int32(sq * self.threads)
                    if s_idx < live16:
                        cp_async4_shared_global_pred_l2hint(
                            sfb_slab + s_idx * Int32(16), ws_base + Int64(s_idx) * Int64(16),
                            Int32(1), l2_policy)

            for pre in cutlass.range_constexpr(self.stages - 1):
                if const_expr(pre < self.blocks):
                    self._load_stage(Int32(pre), ring, a_src, as_src, w_base, ws_base,
                                     live_cols, ws_aligned, l2_policy, tidx)
                else:
                    cute.arch.cp_async_commit_group()

            if const_expr(self.preload_scales):
                as_base = Int64(act_sf.toint()) + first * Int64(self.k_groups)
                total_sfa = self.tile_m * self.k_groups
                live_sfa = live * Int32(self.k_groups)
                for sq in cutlass.range_constexpr(_ceil(total_sfa, self.threads)):
                    s_idx = tidx + Int32(sq * self.threads)
                    if s_idx < live_sfa:
                        st_shared_u8(sfa_slab + s_idx, Uint8(ld_global_nc_u8(as_base + Int64(s_idx))))
                    elif s_idx < Int32(total_sfa):
                        st_shared_u8(sfa_slab + s_idx, Uint8(0x7F))

            warp_active = (warp_m * Int32(self.warp_rows) < live) & (
                warp_n * Int32(self.warp_cols) < live_cols)
            q = lane // Int32(4)
            c = lane % Int32(4)
            mat = lane // Int32(8)
            mrow = lane % Int32(8)
            acc = cute.make_rmem_tensor((self.frags,), Float32)
            for v in cutlass.range(self.frags, unroll_full=True):
                acc[v] = Float32(0.0)

            for block in cutlass.range(self.blocks, unroll=1):
                cute.arch.cp_async_wait_group(self.stages - 2)
                cute.arch.sync_threads()
                if block + Int32(self.stages - 1) < Int32(self.blocks):
                    self._load_stage(block + Int32(self.stages - 1), ring, a_src, as_src,
                                     w_base, ws_base, live_cols, ws_aligned, l2_policy, tidx)
                else:
                    cute.arch.cp_async_commit_group()
                if warp_active:
                    stage = ring + (block % Int32(self.stages)) * Int32(self.stage_bytes)
                    self._mma_stage(block, stage, sfa_slab, sfb_slab, acc, warp_m, warp_n, q, c, mat, mrow)

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            self._epilogue(ring, pair_smem, acc, out, out_sf, first, n0,
                           live, warp_active, warp_m, warp_n, q, c, lane, tidx, out_policy)


class _LinearDownProjection(_EpilogueMixin):
    """Pure-linear contiguous W & resident-A down projection for compact widths (K <= 1024).

    Copies entire `tile_n * (K/2)` weight slabs linearly into SMEM via 16B `cp.async`
    with zero division/modulo, zero SMEM bank conflicts, and zero padding loops.
    Supports both single-buffer grouped reuse (`dbl_w=False`, sharing `w_epi`) and
    double-buffered cross-N-tile streaming (`dbl_w=True`, reusing `w_slabs[cur_s]`
    as the epilogue buffer while `w_slabs[nxt_s]` streams from DRAM in parallel).
    """

    def __init__(self, *, k: int, n: int, writer: PartialWriter,
                 tile_m: int, tile_n: int, bucket_lo: int, bucket_hi: int,
                 warp_m_cnt: int, warp_n_cnt: int, group_n: int = 1,
                 dbl_w: bool = False, persistent_ctas: int = 384,
                 row_addresses: bool = False):
        self.k, self.n, self.up, self.writer = int(k), int(n), False, writer
        self.tile_m, self.tile_n = int(tile_m), int(tile_n)
        self.bucket_lo, self.bucket_hi = int(bucket_lo), int(bucket_hi)
        self.warp_m_cnt, self.warp_n_cnt = int(warp_m_cnt), int(warp_n_cnt)
        self.group_n = int(group_n)
        self.dbl_w = bool(dbl_w)
        self.persistent_ctas = int(persistent_ctas)
        self.row_addresses = bool(row_addresses)
        self.evict_out = True

        self.threads = 32 * self.warp_m_cnt * self.warp_n_cnt
        self.warp_rows = self.tile_m // self.warp_m_cnt
        self.warp_cols = self.tile_n // self.warp_n_cnt
        self.m_tiles = self.warp_rows // 16
        self.n_tiles = self.warp_cols // 8
        self.frags = 4 * self.m_tiles * self.n_tiles
        self.row_stride = self.k // 2
        self.cpr = self.row_stride // 16
        self.k_groups = self.k // 32
        self.full_steps = self.k // 64
        self.has_half_step = (self.k % 64) == 32
        # Bit-XOR swizzle is 1-cycle and bank-conflict-free whenever row_stride is a multiple of 128B (e.g. w=1024).
        self.swizzle_128 = (self.row_stride % 128) == 0
        self.n_blocks = _ceil(self.n, self.tile_n)
        self.n_groups = _ceil(self.n_blocks, self.group_n)

        self.smem_fp32_epi = self.warp_cols < 32
        if self.row_addresses and (self.smem_fp32_epi or self.threads < self.tile_m):
            raise ValueError("row-addressed linear down epilogue requires >= 32 warp columns and threads >= tile_m")
        if self.writer.format == "i8":
            _check_i8_tile(self)
        self.epi_bytes = _compute_epi_bytes(False, self.tile_m, self.tile_n, self.warp_cols, self.writer.format)
        self.w_slab_bytes = _size(self.tile_n * self.row_stride)
        self.w_total_chunks = self.tile_n * self.cpr
        self.a_slab_bytes = _size(self.tile_m * self.row_stride)
        self.a_total_chunks = self.tile_m * self.cpr
        self.sfa_slab_bytes = _size(self.tile_m * self.k_groups)
        self.sfb_slab_bytes = _size(self.tile_n * self.k_groups)
        self.slot_bytes = max(self.w_slab_bytes, self.epi_bytes)
        self.w_slots = 2 if self.dbl_w else 1
        pair_bytes = (8 if self.row_addresses else 4) * self.tile_m
        smem = (self.a_slab_bytes + self.w_slots * self.slot_bytes
                + self.sfa_slab_bytes + self.w_slots * self.sfb_slab_bytes + pair_bytes)
        if smem > 99 * 1024:
            raise ValueError(f"A4 linear down projection shared memory {smem} exceeds 99 KiB")

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "a_slab": cute.struct.Align[cute.struct.MemRange[Uint8, self.a_slab_bytes], 128],
            "w_slabs": cute.struct.Align[cute.struct.MemRange[Uint8, self.w_slots * self.slot_bytes], 128],
            "sfa_slab": cute.struct.Align[cute.struct.MemRange[Uint8, self.sfa_slab_bytes], 16],
            "sfb_slabs": cute.struct.Align[cute.struct.MemRange[Uint8, self.w_slots * self.sfb_slab_bytes], 16],
            "pairs": cute.struct.Align[cute.struct.MemRange[Int64 if self.row_addresses else Int32, self.tile_m], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, act: cute.Pointer, act_sf: cute.Pointer, weight: cute.Pointer,
                 weight_sf: cute.Pointer, meta: cute.Pointer, pair_indices: cute.Pointer,
                 out: cute.Pointer, out_sf: cute.Pointer, tiles: Int32, stream: cuda.CUstream):
        if const_expr(self.persistent_ctas > 0):
            ctas = cutlass.min(Int32(self.n_groups) * tiles, Int32(self.persistent_ctas))
            if ctas > Int32(0):
                self.kernel(
                    act, act_sf, weight, weight_sf, _view(meta), _view(pair_indices),
                    out, out_sf, self._storage(),
                ).launch(
                    grid=(ctas, 1, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                    min_blocks_per_mp=1,
                )
        else:
            if tiles > Int32(0):
                self.kernel(
                    act, act_sf, weight, weight_sf, _view(meta), _view(pair_indices),
                    out, out_sf, self._storage(),
                ).launch(
                    grid=(self.n_groups, tiles, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                    min_blocks_per_mp=1,
                )

    @cute.jit
    def _load_w_linear(self, dst_w: Int32, w_base: Int64, l2_policy: Uint64, tidx: Int32):
        iters = _ceil(self.w_total_chunks, self.threads)
        for q_i in cutlass.range_constexpr(iters):
            idx = tidx + Int32(q_i * self.threads)
            if const_expr(self.w_total_chunks % self.threads == 0) or idx < Int32(self.w_total_chunks):
                if const_expr(self.swizzle_128):
                    row_s = idx // Int32(self.cpr)
                    dst = dst_w + (idx ^ (row_s & Int32(7))) * Int32(16)
                else:
                    dst = dst_w + idx * Int32(16)
                cp_async4_shared_global_pred_l2hint(dst, w_base + Int64(idx) * Int64(16), Int32(1), l2_policy)

    @cute.jit
    def _load_a_linear(self, dst_a: Int32, a_base: Int64, live: Int32, tidx: Int32):
        live_chunks = live * Int32(self.cpr)
        iters = _ceil(self.a_total_chunks, self.threads)
        for q_i in cutlass.range_constexpr(iters):
            idx = tidx + Int32(q_i * self.threads)
            if idx < live_chunks:
                if const_expr(self.swizzle_128):
                    row_s = idx // Int32(self.cpr)
                    dst = dst_a + (idx ^ (row_s & Int32(7))) * Int32(16)
                else:
                    dst = dst_a + idx * Int32(16)
                cp_async4_shared_global(dst, a_base + Int64(idx) * Int64(16))

    @cute.jit
    def _load_sfb_slab(self, dst_sfb: Int32, ws_base: Int64, l2_policy: Uint64, tidx: Int32):
        total_sfb = self.tile_n * self.k_groups
        if const_expr(total_sfb % 16 == 0):
            if (Int32(ws_base) & Int32(15)) == Int32(0):
                n16 = total_sfb // 16
                for sq in cutlass.range_constexpr(_ceil(n16, self.threads)):
                    s_idx = tidx + Int32(sq * self.threads)
                    if s_idx < Int32(n16):
                        cp_async4_shared_global_pred_l2hint(
                            dst_sfb + s_idx * Int32(16), ws_base + Int64(s_idx) * Int64(16), Int32(1), l2_policy)
            else:
                for sq in cutlass.range_constexpr(_ceil(total_sfb, self.threads)):
                    s_idx = tidx + Int32(sq * self.threads)
                    if s_idx < Int32(total_sfb):
                        st_shared_u8(dst_sfb + s_idx, Uint8(ld_global_nc_u8(ws_base + Int64(s_idx))))
        else:
            for sq in cutlass.range_constexpr(_ceil(total_sfb, self.threads)):
                s_idx = tidx + Int32(sq * self.threads)
                if s_idx < Int32(total_sfb):
                    st_shared_u8(dst_sfb + s_idx, Uint8(ld_global_nc_u8(ws_base + Int64(s_idx))))

    @cute.jit
    def _read_slab_sf(self, slab: Int32, row: Int32, k32: Int32) -> Uint32:
        base = slab + row * Int32(self.k_groups) + k32
        if const_expr(self.k_groups % 2 == 0):
            return _ld_shared_u16_as_u32(base)
        else:
            b0 = Uint32(ld_shared_u8(base))
            b1 = Uint32(ld_shared_u8(base + Int32(1)))
            return b0 | (b1 << Uint32(8))

    @cute.jit
    def _mma_linear_step(self, step: Int32, sa: Int32, sw: Int32, sfa_slab: Int32, sfb_slab: Int32,
                         acc: cute.Tensor, warp_m: Int32, warp_n: Int32,
                         q: Int32, c: Int32, mat: Int32, mrow: Int32, is_half: cutlass.Constexpr):
        k32 = Int32(2) * step
        sfa = cute.make_rmem_tensor((self.m_tiles,), Uint32)
        a = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
        for mt in cutlass.range_constexpr(self.m_tiles):
            r0 = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + q + Int32(8) * (c & Int32(1))
            if const_expr(is_half):
                sfa[mt] = Uint32(ld_shared_u8(sfa_slab + r0 * Int32(self.k_groups) + k32))
            else:
                sfa[mt] = self._read_slab_sf(sfa_slab, r0, k32)
            arow = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + Int32(8) * (mat & Int32(1)) + mrow
            ac = Int32(2) * step if const_expr(is_half) else (Int32(2) * step + (mat >> Int32(1)))
            if const_expr(self.swizzle_128):
                ac = ac ^ (arow & Int32(7))
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(sa + arow * Int32(self.row_stride) + ac * Int32(16))
            a[4 * mt] = a0
            a[4 * mt + 1] = a1
            a[4 * mt + 2] = Uint32(0) if const_expr(is_half) else a2
            a[4 * mt + 3] = Uint32(0) if const_expr(is_half) else a3
        for pair in cutlass.range_constexpr(self.n_tiles // 2):
            bcol = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + Int32(8) * (mat >> Int32(1)) + mrow
            bc = Int32(2) * step if const_expr(is_half) else (Int32(2) * step + (mat & Int32(1)))
            if const_expr(self.swizzle_128):
                bc = bc ^ (bcol & Int32(7))
            b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(sw + bcol * Int32(self.row_stride) + bc * Int32(16))
            if const_expr(is_half):
                b1 = Uint32(0)
                b3 = Uint32(0)
            c0 = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + q
            if const_expr(is_half):
                sfb0 = Uint32(ld_shared_u8(sfb_slab + c0 * Int32(self.k_groups) + k32))
                sfb1 = Uint32(ld_shared_u8(sfb_slab + (c0 + Int32(8)) * Int32(self.k_groups) + k32))
            else:
                sfb0 = self._read_slab_sf(sfb_slab, c0, k32)
                sfb1 = self._read_slab_sf(sfb_slab, c0 + Int32(8), k32)
            for mt in cutlass.range_constexpr(self.m_tiles):
                f0 = 4 * (self.n_tiles * mt + 2 * pair)
                d0, d1, d2, d3 = mma_m16n8k64_mxfp4(
                    acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3],
                    a[4 * mt], a[4 * mt + 1], a[4 * mt + 2], a[4 * mt + 3],
                    b0, b1, sfa[mt], sfb0)
                acc[f0], acc[f0 + 1], acc[f0 + 2], acc[f0 + 3] = d0, d1, d2, d3
                f1 = f0 + 4
                e0, e1, e2, e3 = mma_m16n8k64_mxfp4(
                    acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3],
                    a[4 * mt], a[4 * mt + 1], a[4 * mt + 2], a[4 * mt + 3],
                    b2, b3, sfa[mt], sfb1)
                acc[f1], acc[f1 + 1], acc[f1 + 2], acc[f1 + 3] = e0, e1, e2, e3

    @cute.jit
    def _mma_full_linear(self, sa: Int32, sw: Int32, sfa_slab: Int32, sfb_slab: Int32,
                         acc: cute.Tensor, warp_m: Int32, warp_n: Int32,
                         q: Int32, c: Int32, mat: Int32, mrow: Int32):
        if const_expr(self.full_steps > 0):
            for step in cutlass.range(self.full_steps, unroll=2):
                self._mma_linear_step(step, sa, sw, sfa_slab, sfb_slab, acc, warp_m, warp_n, q, c, mat, mrow, False)
        if const_expr(self.has_half_step):
            self._mma_linear_step(
                Int32(self.full_steps), sa, sw, sfa_slab, sfb_slab, acc, warp_m, warp_n, q, c, mat, mrow, True)

    @cute.jit
    def _run_work_item(self, tile: Int32, block_grp: Int32, n_active: Int32,
                       act: cute.Pointer, act_sf: cute.Pointer, weight: cute.Pointer,
                       weight_sf: cute.Pointer, meta, pair_indices, out: cute.Pointer,
                       out_sf: cute.Pointer, a_slab: Int32, w_slabs: Int32,
                       sfa_slab: Int32, sfb_slabs: Int32, pair_smem: Int32,
                       tidx: Int32, warp_m: Int32, warp_n: Int32,
                       q: Int32, c: Int32, mat: Int32, mrow: Int32, lane: Int32):
        code = meta[META_HEAD + 3 * EXPERTS + tile]
        expert, chunk = code & Int32(65535), code >> Int32(16)
        rem = meta[META_HEAD + expert] - chunk * Int32(CHUNK_ROWS)
        live = cutlass.min(rem, Int32(CHUNK_ROWS))
        first = Int64(meta[META_HEAD + EXPERTS + expert]) + Int64(chunk) * Int64(CHUNK_ROWS)
        out_policy = create_l2_evict_first_policy()
        # Keep small decode (<=16 active experts) L2-resident; stream evict_first on larger batches.
        evict_w = Int32((rem <= Int32(CHUNK_ROWS)) & (n_active > Int32(16))) if const_expr(
            self.tile_m == 16) else Int32(rem <= Int32(CHUNK_ROWS))
        l2_policy = weight_stream_policy(evict_w)

        if tidx < live and tidx < Int32(self.tile_m):
            self._store_pair_target(pair_smem, tidx, Int32(pair_indices[first + Int64(tidx)]), out)

        a_base = Int64(act.toint()) + first * Int64(self.row_stride)
        g0_col = block_grp * Int32(self.group_n)
        w_row0 = Int64(expert) * Int64(self.n) + Int64(g0_col * Int32(self.tile_n))
        weight_base = Int64(weight.toint())
        wsf_base = Int64(weight_sf.toint())
        wb0 = weight_base + w_row0 * Int64(self.row_stride)
        wsb0 = wsf_base + w_row0 * Int64(self.k_groups)
        self._load_sfb_slab(sfb_slabs, wsb0, l2_policy, tidx)
        self._load_w_linear(w_slabs, wb0, l2_policy, tidx)
        self._load_a_linear(a_slab, a_base, live, tidx)
        cute.arch.cp_async_commit_group()

        as_base = Int64(act_sf.toint()) + first * Int64(self.k_groups)
        live_sfa = live * Int32(self.k_groups)
        for sq in cutlass.range_constexpr(_ceil(self.tile_m * self.k_groups, self.threads)):
            s_idx = tidx + Int32(sq * self.threads)
            if s_idx < live_sfa:
                st_shared_u8(sfa_slab + s_idx, Uint8(ld_global_nc_u8(as_base + Int64(s_idx))))

        warp_active = (warp_m * Int32(self.warp_rows) < live)
        acc = cute.make_rmem_tensor((self.frags,), Float32)

        if const_expr(self.dbl_w):
            for g in cutlass.range(self.group_n, unroll=1):
                n0 = (g0_col + g) * Int32(self.tile_n)
                cur_s = g & Int32(1)
                nxt_s = cur_s ^ Int32(1)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if g + Int32(1) < Int32(self.group_n):
                    w_row_n = Int64(expert) * Int64(self.n) + Int64(n0 + Int32(self.tile_n))
                    wb_n = weight_base + w_row_n * Int64(self.row_stride)
                    wsb_n = wsf_base + w_row_n * Int64(self.k_groups)
                    self._load_sfb_slab(
                        sfb_slabs + nxt_s * Int32(self.sfb_slab_bytes), wsb_n, l2_policy, tidx)
                    self._load_w_linear(
                        w_slabs + nxt_s * Int32(self.slot_bytes), wb_n, l2_policy, tidx)
                    cute.arch.cp_async_commit_group()
                for v in cutlass.range(self.frags, unroll_full=True):
                    acc[v] = Float32(0.0)
                w_cur = w_slabs + cur_s * Int32(self.slot_bytes)
                if warp_active:
                    self._mma_full_linear(
                        a_slab, w_cur, sfa_slab, sfb_slabs + cur_s * Int32(self.sfb_slab_bytes),
                        acc, warp_m, warp_n, q, c, mat, mrow)
                cute.arch.sync_threads()
                self._epilogue(w_cur, pair_smem, acc, out, out_sf, first, n0,
                               live, warp_active, warp_m, warp_n, q, c, lane, tidx, out_policy)
            cute.arch.cp_async_wait_group(0)
        else:
            for g in cutlass.range(self.group_n, unroll=1):
                n0 = (g0_col + g) * Int32(self.tile_n)
                if const_expr(self.group_n > 1):
                    if g > Int32(0):
                        cute.arch.sync_threads()
                        w_row_g = Int64(expert) * Int64(self.n) + Int64(n0)
                        wb_g = weight_base + w_row_g * Int64(self.row_stride)
                        wsb_g = wsf_base + w_row_g * Int64(self.k_groups)
                        self._load_sfb_slab(sfb_slabs, wsb_g, l2_policy, tidx)
                        self._load_w_linear(w_slabs, wb_g, l2_policy, tidx)
                        cute.arch.cp_async_commit_group()
                for v in cutlass.range(self.frags, unroll_full=True):
                    acc[v] = Float32(0.0)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if warp_active:
                    self._mma_full_linear(a_slab, w_slabs, sfa_slab, sfb_slabs,
                                          acc, warp_m, warp_n, q, c, mat, mrow)
                cute.arch.sync_threads()
                self._epilogue(w_slabs, pair_smem, acc, out, out_sf, first, n0,
                               live, warp_active, warp_m, warp_n, q, c, lane, tidx, out_policy)

    @cute.kernel
    def kernel(self, act: cute.Pointer, act_sf: cute.Pointer, weight: cute.Pointer,
               weight_sf: cute.Pointer, meta, pair_indices, out: cute.Pointer,
               out_sf: cute.Pointer, Storage: cutlass.Constexpr):
        storage = cutlass_utils.SmemAllocator().allocate(Storage)
        t_lo = Int32(0) if const_expr(self.bucket_lo == 0) else meta[self.bucket_lo - 1]
        t_hi = meta[self.bucket_hi - 1]
        n_active = t_hi - t_lo
        if const_expr(self.persistent_ctas > 0):
            total_work = n_active * Int32(self.n_groups)
            if total_work > Int32(0):
                tidx = Int32(cute.arch.thread_idx()[0])
                warp_id = tidx // Int32(32)
                lane = tidx % Int32(32)
                warp_m = warp_id // Int32(self.warp_n_cnt)
                warp_n = warp_id % Int32(self.warp_n_cnt)
                q, c, mat, mrow = lane // Int32(4), lane % Int32(4), lane // Int32(8), lane % Int32(8)
                a_slab = shared_ptr_to_u32(storage.a_slab.data_ptr())
                w_slabs = shared_ptr_to_u32(storage.w_slabs.data_ptr())
                sfa_slab = shared_ptr_to_u32(storage.sfa_slab.data_ptr())
                sfb_slabs = shared_ptr_to_u32(storage.sfb_slabs.data_ptr())
                pair_smem = shared_ptr_to_u32(storage.pairs.data_ptr())
                grid_x = Int32(cute.arch.grid_dim()[0])
                work = Int32(cute.arch.block_idx()[0])
                while work < total_work:
                    tile = t_lo + work // Int32(self.n_groups)
                    block_grp = work % Int32(self.n_groups)
                    self._run_work_item(
                        tile, block_grp, n_active, act, act_sf, weight, weight_sf, meta, pair_indices,
                        out, out_sf, a_slab, w_slabs, sfa_slab, sfb_slabs, pair_smem,
                        tidx, warp_m, warp_n, q, c, mat, mrow, lane)
                    work = work + grid_x
                    if work < total_work:
                        cute.arch.sync_threads()
        else:
            block_grp = Int32(cute.arch.block_idx()[0])
            rel_tile = Int32(cute.arch.block_idx()[1])
            if rel_tile < n_active:
                tidx = Int32(cute.arch.thread_idx()[0])
                warp_id = tidx // Int32(32)
                lane = tidx % Int32(32)
                warp_m = warp_id // Int32(self.warp_n_cnt)
                warp_n = warp_id % Int32(self.warp_n_cnt)
                q, c, mat, mrow = lane // Int32(4), lane % Int32(4), lane // Int32(8), lane % Int32(8)
                a_slab = shared_ptr_to_u32(storage.a_slab.data_ptr())
                w_slabs = shared_ptr_to_u32(storage.w_slabs.data_ptr())
                sfa_slab = shared_ptr_to_u32(storage.sfa_slab.data_ptr())
                sfb_slabs = shared_ptr_to_u32(storage.sfb_slabs.data_ptr())
                pair_smem = shared_ptr_to_u32(storage.pairs.data_ptr())
                self._run_work_item(
                    t_lo + rel_tile, block_grp, n_active, act, act_sf, weight, weight_sf, meta, pair_indices,
                    out, out_sf, a_slab, w_slabs, sfa_slab, sfb_slabs, pair_smem,
                    tidx, warp_m, warp_n, q, c, mat, mrow, lane)


class ExpertProjection:
    def __init__(self, k, n, up, writer, *, row_addresses: bool = False):
        self.k, self.n, self.up, self.writer = k, n, up, writer
        self.mid = None
        self.wide_min_pairs = 16
        if up:
            # Up projection: K=8192, N=slice_width (32..4096, multiple of 32).
            self.sparse = _TiledMxfp4Projection(
                k=k, n=n, up=True, writer=writer,
                tile_m=16, tile_n=32, k_block=512, stages=3,
                bucket_lo=0, bucket_hi=1, warp_m_cnt=1, warp_n_cnt=2,
                use_l2_evict=True, evict_out=False, preload_up_sfb=True,
            )
            if n >= 64:
                self.mid = _TiledMxfp4Projection(
                    k=k, n=n, up=True, writer=writer,
                    tile_m=96, tile_n=64, k_block=512, stages=2,
                    bucket_lo=1, bucket_hi=2, warp_m_cnt=3, warp_n_cnt=2,
                    use_l2_evict=True, evict_out=True, preload_up_sfb=True,
                )
                self.wide = _TiledMxfp4Projection(
                    k=k, n=n, up=True, writer=writer,
                    tile_m=192, tile_n=64, k_block=256, stages=2,
                    bucket_lo=2, bucket_hi=4, warp_m_cnt=6, warp_n_cnt=2,
                    use_l2_evict=True, evict_out=True, preload_up_sfb=True,
                )
                self.wide_min_pairs = 96
            else:
                self.wide = _TiledMxfp4Projection(
                    k=k, n=n, up=True, writer=writer,
                    tile_m=192, tile_n=32, k_block=256, stages=2,
                    bucket_lo=1, bucket_hi=4, warp_m_cnt=6, warp_n_cnt=1,
                    use_l2_evict=True, evict_out=True, preload_up_sfb=True,
                )
        else:
            # Down projection: K=slice_width (32..4096, multiple of 32), N=8192.
            if k <= 704:
                self.sparse = _LinearDownProjection(
                    k=k, n=n, writer=writer, tile_m=16, tile_n=128,
                    bucket_lo=0, bucket_hi=1, warp_m_cnt=1, warp_n_cnt=4,
                    group_n=1, dbl_w=False, persistent_ctas=576,
                    row_addresses=row_addresses,
                )
                self.mid = _LinearDownProjection(
                    k=k, n=n, writer=writer, tile_m=128, tile_n=64,
                    bucket_lo=1, bucket_hi=3, warp_m_cnt=4, warp_n_cnt=2,
                    group_n=8, dbl_w=True, persistent_ctas=0,
                    row_addresses=row_addresses,
                )
                self.wide = _LinearDownProjection(
                    k=k, n=n, writer=writer, tile_m=192, tile_n=64,
                    bucket_lo=3, bucket_hi=4, warp_m_cnt=6, warp_n_cnt=2,
                    group_n=16, dbl_w=False, persistent_ctas=0,
                    row_addresses=row_addresses,
                )
                self.wide_min_pairs = 128
            elif k <= 1024:
                self.sparse = _LinearDownProjection(
                    k=k, n=n, writer=writer, tile_m=16, tile_n=128,
                    bucket_lo=0, bucket_hi=1, warp_m_cnt=1, warp_n_cnt=4,
                    group_n=1, dbl_w=False, persistent_ctas=576,
                    row_addresses=row_addresses,
                )
                self.mid = _LinearDownProjection(
                    k=k, n=n, writer=writer, tile_m=96, tile_n=64,
                    bucket_lo=1, bucket_hi=2, warp_m_cnt=3, warp_n_cnt=2,
                    group_n=8, dbl_w=False, persistent_ctas=0,
                    row_addresses=row_addresses,
                )
                self.wide = _TiledMxfp4Projection(
                    k=k, n=n, up=False, writer=writer,
                    tile_m=192, tile_n=128, k_block=256, stages=2,
                    bucket_lo=2, bucket_hi=4, warp_m_cnt=6, warp_n_cnt=2,
                    use_l2_evict=(k % 256 == 0), evict_out=True,
                    preload_scales=True, row_addresses=row_addresses,
                )
                self.wide_min_pairs = 96
            else:
                self.sparse = _TiledMxfp4Projection(
                    k=k, n=n, up=False, writer=writer,
                    tile_m=16, tile_n=128, k_block=256, stages=3,
                    bucket_lo=0, bucket_hi=1, warp_m_cnt=1, warp_n_cnt=4,
                    use_l2_evict=False, evict_out=True, preload_scales=False,
                    row_addresses=row_addresses,
                )
                self.wide = _TiledMxfp4Projection(
                    k=k, n=n, up=False, writer=writer,
                    tile_m=192, tile_n=64, k_block=256, stages=2,
                    bucket_lo=1, bucket_hi=4, warp_m_cnt=6, warp_n_cnt=2,
                    use_l2_evict=(k % 256 == 0), evict_out=True,
                    preload_scales=False, row_addresses=row_addresses,
                )

    @cute.jit
    def __call__(self, act, act_sf, weight, weight_sf, meta, pair_indices,
                 out, out_sf, tiles, pairs, stream):
        self.sparse(act, act_sf, weight, weight_sf, meta, pair_indices, out, out_sf, tiles, stream)
        if const_expr(self.mid is not None):
            if pairs > Int32(16):
                self.mid(act, act_sf, weight, weight_sf, meta, pair_indices, out, out_sf, tiles, stream)
        if pairs > Int32(self.wide_min_pairs):
            self.wide(act, act_sf, weight, weight_sf, meta, pair_indices, out, out_sf, tiles, stream)


class ErgoMxfp4Partials:
    def __init__(self, width, input_format, format, max_rows, *, row_addresses: bool = False):
        self.width, self.input_format = width, input_format
        self.max_rows = max_rows
        self.row_addresses = bool(row_addresses)
        self.writer = PartialWriter(HIDDEN, format)
        self.prep = _ErgoPrep(max_tiles=_tiles(max_rows * TOPK))
        self.up = ExpertProjection(HIDDEN, width, True, self.writer)
        self.down = ExpertProjection(width, HIDDEN, False, self.writer, row_addresses=self.row_addresses)

    @cute.kernel
    def compact_ids(self, compact, meta, out: cute.Pointer, pairs: Int32):
        # Fast persistent masked-slot zeroer: exits immediately on unmasked batches.
        if meta[MASKED_CNT_WORD] != Int32(0):
            tidx = Int32(cute.arch.thread_idx()[0])
            grid_x = Int32(cute.arch.grid_dim()[0])
            row_bytes = HIDDEN * 2 if const_expr(self.writer.format == "bf16") else self.writer.stride
            chunks16 = row_bytes // 16
            out_base = Int64(out.toint())
            p = Int32(cute.arch.block_idx()[0])
            while p < pairs:
                e = compact[p]
                if e < Int32(0) or e >= Int32(EXPERTS):
                    if const_expr(self.row_addresses):
                        p64 = Int64(p)
                        region = p64 // Int64(TOPK)
                        route = p64 % Int64(TOPK)
                        row_ptr = _ld_global_nc_i64(out_base + region * Int64(8)) + route * Int64(row_bytes)
                    else:
                        row_ptr = out_base + Int64(p) * Int64(row_bytes)
                    for off in cutlass.range(tidx, chunks16, 128, unroll=1):
                        st_global_v4_u32(row_ptr + Int64(off) * Int64(16),
                                         Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                p = p + grid_x

    @cute.kernel
    def quantize_input(self, x: cute.Pointer, row_map, packed: cute.Pointer, scales: cute.Pointer, rows: Int32):
        group_tile, region, _ = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        col = Int64(group_tile) * Int64(512) + Int64(thread) * Int64(4)
        row = Int64(row_map[region])
        values = cute.make_rmem_tensor((4,), Float32)
        values.fill(0)
        if row >= Int64(0) and row < Int64(rows):
            x_base = Int64(x.toint())
            if const_expr(self.input_format == "fp8"):
                if const_expr(self.row_addresses):
                    at = _ld_global_nc_i64(x_base + row * Int64(8))
                else:
                    at = x_base + row * Int64(HIDDEN + HIDDEN // 32)
                scale = _ue8m0_scale(ld_global_nc_u8(at + Int64(HIDDEN) + col // Int64(32)))
                word = ld_global_nc_u32(at + col)
                f0, f1, f2, f3 = cvt_e4m3x4_to_f32x4(word)
                values[0] = Float32(BFloat16(f0 * scale))
                values[1] = Float32(BFloat16(f1 * scale))
                values[2] = Float32(BFloat16(f2 * scale))
                values[3] = Float32(BFloat16(f3 * scale))
            else:
                if const_expr(self.row_addresses):
                    at = _ld_global_nc_i64(x_base + row * Int64(8))
                    w0, w1 = ld_global_nc_v2_u32(at + col * Int64(2))
                else:
                    w0, w1 = ld_global_nc_v2_u32(x_base + (row * Int64(HIDDEN) + col) * Int64(2))
                values[0] = _bf16_lo(w0)
                values[1] = _bf16_hi(w0)
                values[2] = _bf16_lo(w1)
                values[3] = _bf16_hi(w1)
        _pack_quad(values, packed, scales, Int64(region), col, HIDDEN)

    @cute.jit
    def __call__(self, x: cute.Pointer, ids: cute.Pointer, up: cute.Pointer, up_scale: cute.Pointer,
                 down: cute.Pointer, down_scale: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_rows):
            pairs = region_rows * Int32(TOPK)
            groups = cutlass.min(pairs, Int32(EXPERTS))
            meta_tiles = groups + (pairs - groups) // Int32(TILE_ROWS)
            chunk_tiles = groups + (pairs - groups) // Int32(CHUNK_ROWS)
            at = Int64(scratch.toint())
            # The host uses the same seven exact 16-aligned regions.
            meta = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(META_HEAD + 3 * EXPERTS) * Int64(4) + Int64(meta_tiles) * Int64(4))
            compact = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(pairs) * Int64(4))
            indices = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(pairs) * Int64(4))
            packed = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(region_rows) * Int64(HIDDEN // 2))
            scales = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(region_rows) * Int64(HIDDEN // 32))
            act = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(pairs) * Int64(self.width // 2))
            act_sf = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            self.prep(ids, row_map, meta, indices, compact, region_rows, rows, stream)
            self.compact_ids(_view(compact), _view(meta), out, pairs).launch(
                grid=(cutlass.min(pairs, Int32(192)), 1, 1), block=(128, 1, 1), stream=stream)
            self.quantize_input(x, _view(row_map), packed, scales, rows).launch(
                grid=(HIDDEN // 512, region_rows, 1), block=(128, 1, 1), stream=stream)
            self.up(packed, scales, up, up_scale, meta, indices, act, act_sf, chunk_tiles, pairs, stream)
            self.down(act, act_sf, down, down_scale, meta, indices, out, act_sf, chunk_tiles, pairs, stream)


class _ErgoPrepLive(_ErgoPrep):
    @cute.jit
    def __call__(self, ids: cute.Pointer, row_map: cute.Pointer, meta: cute.Pointer,
                 pair_indices: cute.Pointer, compact: cute.Pointer, live_rows_ptr: cute.Pointer,
                 region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        self.kernel_live(
            _view(ids), _view(row_map), meta, pair_indices, compact, live_rows_ptr,
            region_rows, rows, self._storage(),
        ).launch(grid=(1, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel_live(self, ids, row_map, meta: cute.Pointer, pair_indices: cute.Pointer,
                    compact: cute.Pointer, live_rows_ptr: cute.Pointer,
                    region_rows: Int32, rows: Int32, Storage: cutlass.Constexpr):
        tidx = Int32(cute.arch.thread_idx()[0])
        storage = cutlass_utils.SmemAllocator().allocate(Storage)
        counts = storage.counts.get_tensor(cute.make_layout((EXPERTS,)))
        cursor = storage.cursor.get_tensor(cute.make_layout((EXPERTS,)))
        s0 = storage.s0.get_tensor(cute.make_layout((EXPERTS,)))
        s1 = storage.s1.get_tensor(cute.make_layout((EXPERTS,)))
        s2 = storage.s2.get_tensor(cute.make_layout((EXPERTS,)))
        s3 = storage.s3.get_tensor(cute.make_layout((EXPERTS,)))
        masked = storage.masked.get_tensor(cute.make_layout((4,)))
        counts_smem = shared_ptr_to_u32(storage.counts.data_ptr())
        cursor_smem = shared_ptr_to_u32(storage.cursor.data_ptr())
        masked_smem = shared_ptr_to_u32(storage.masked.data_ptr())

        e_count = Int32(EXPERTS)
        m = Int64(meta.toint())
        counts_at = m + Int64(4 * META_HEAD)
        offsets_at = counts_at + Int64(4 * EXPERTS)
        tiles_at = m + Int64(4 * (META_HEAD + 3 * EXPERTS))
        compact_at = Int64(compact.toint())
        indices_at = Int64(pair_indices.toint())
        eff_region = load_live_rows(region_rows, live_rows_ptr)
        eff_rows = load_live_rows(rows, live_rows_ptr)
        pairs = eff_region * Int32(TOPK)

        if tidx < e_count:
            counts[tidx] = Int32(0)
        if tidx == Int32(0):
            masked[0] = Int32(0)
        cute.arch.sync_threads()

        p = tidx
        while p < pairs:
            region = p // Int32(TOPK)
            route = p % Int32(TOPK)
            row = Int64(row_map[region])
            e = Int32(-1)
            if row >= Int64(0) and row < Int64(eff_rows):
                e = ids[row * Int64(TOPK) + Int64(route)]
            _set_i32(compact_at, p, e)
            if (e >= Int32(0)) & (e < e_count):
                _atomic_add_shared_i32(counts_smem + e * Int32(4), Int32(1))
            else:
                _atomic_add_shared_i32(masked_smem, Int32(1))
            p = p + Int32(self.threads)
        cute.arch.sync_threads()

        n = Int32(0)
        full_c = Int32(0)
        b0_e = Int32(0)
        b1_e = Int32(0)
        b2_e = Int32(0)
        b3_e = Int32(0)
        if tidx < e_count:
            n = Int32(counts[tidx])
            full_c = n // Int32(CHUNK_ROWS)
            tail = n - full_c * Int32(CHUNK_ROWS)
            b0_e = cutlass.select_((tail >= Int32(1)) & (tail <= Int32(16)), Int32(1), Int32(0))
            b1_e = cutlass.select_((tail >= Int32(17)) & (tail <= Int32(96)), Int32(1), Int32(0))
            b2_e = cutlass.select_((tail >= Int32(97)) & (tail <= Int32(128)), Int32(1), Int32(0))
            b3_e = full_c + cutlass.select_(tail >= Int32(129), Int32(1), Int32(0))
            cursor[tidx] = n
            s0[tidx] = b0_e
            s1[tidx] = b1_e
            s2[tidx] = b2_e
            s3[tidx] = b3_e
        cute.arch.sync_threads()

        step = 1
        while step < EXPERTS:
            ac = Int32(0)
            a0 = Int32(0)
            a1 = Int32(0)
            a2 = Int32(0)
            a3 = Int32(0)
            if (tidx < e_count) & (tidx >= Int32(step)):
                prev = tidx - Int32(step)
                ac = Int32(cursor[prev])
                a0 = Int32(s0[prev])
                a1 = Int32(s1[prev])
                a2 = Int32(s2[prev])
                a3 = Int32(s3[prev])
            cute.arch.sync_threads()
            if (tidx < e_count) & (tidx >= Int32(step)):
                cursor[tidx] = Int32(cursor[tidx]) + ac
                s0[tidx] = Int32(s0[tidx]) + a0
                s1[tidx] = Int32(s1[tidx]) + a1
                s2[tidx] = Int32(s2[tidx]) + a2
                s3[tidx] = Int32(s3[tidx]) + a3
            cute.arch.sync_threads()
            step = step * 2

        if tidx < e_count:
            tot0 = Int32(s0[EXPERTS - 1])
            tot1 = tot0 + Int32(s1[EXPERTS - 1])
            tot2 = tot1 + Int32(s2[EXPERTS - 1])
            tot3 = tot2 + Int32(s3[EXPERTS - 1])
            offset = Int32(cursor[tidx]) - n
            _set_i32(counts_at, tidx, n)
            _set_i32(offsets_at, tidx, offset)
            if b0_e > Int32(0):
                idx0 = Int32(s0[tidx]) - Int32(1)
                if idx0 < Int32(self.max_tiles):
                    _set_i32(tiles_at, idx0, tidx | (full_c << Int32(16)))
            if b1_e > Int32(0):
                idx1 = tot0 + Int32(s1[tidx]) - Int32(1)
                if idx1 < Int32(self.max_tiles):
                    _set_i32(tiles_at, idx1, tidx | (full_c << Int32(16)))
            if b2_e > Int32(0):
                idx2 = tot1 + Int32(s2[tidx]) - Int32(1)
                if idx2 < Int32(self.max_tiles):
                    _set_i32(tiles_at, idx2, tidx | (full_c << Int32(16)))
            base3 = tot2 + Int32(s3[tidx]) - b3_e
            for t in cutlass.range(b3_e, unroll=1):
                if base3 + Int32(t) < Int32(self.max_tiles):
                    _set_i32(tiles_at, base3 + Int32(t), tidx | (Int32(t) << Int32(16)))
            if tidx == e_count - Int32(1):
                _set_i32(m, 0, tot0)
                _set_i32(m, 1, tot1)
                _set_i32(m, 2, tot2)
                _set_i32(m, 3, tot3)
                _set_i32(m, MASKED_CNT_WORD, Int32(masked[0]))
        cute.arch.sync_threads()

        if tidx < e_count:
            cursor[tidx] = Int32(cursor[tidx]) - n
        cute.arch.sync_threads()

        p = tidx
        while p < pairs:
            e = _i32_at(compact_at, p)
            if (e >= Int32(0)) & (e < e_count):
                position = _atomic_add_shared_i32(cursor_smem + e * Int32(4), Int32(1))
                _set_i32(indices_at, position, p)
            p = p + Int32(self.threads)


class _ErgoMxfp4PartialsLive(ErgoMxfp4Partials):
    def __init__(self, width, input_format, format, max_rows):
        super().__init__(width, input_format, format, max_rows)
        self.prep_live = _ErgoPrepLive(max_tiles=_tiles(max_rows * TOPK))

    @cute.kernel
    def compact_ids_live(self, compact, meta, out: cute.Pointer, region_rows: Int32, live_rows_ptr: cute.Pointer):
        if meta[MASKED_CNT_WORD] != Int32(0):
            eff_pairs = load_live_rows(region_rows, live_rows_ptr) * Int32(TOPK)
            tidx = Int32(cute.arch.thread_idx()[0])
            grid_x = Int32(cute.arch.grid_dim()[0])
            row_bytes = HIDDEN * 2 if const_expr(self.writer.format == "bf16") else self.writer.stride
            chunks16 = row_bytes // 16
            out_base = Int64(out.toint())
            p = Int32(cute.arch.block_idx()[0])
            while p < eff_pairs:
                e = compact[p]
                if e < Int32(0) or e >= Int32(EXPERTS):
                    row_ptr = out_base + Int64(p) * Int64(row_bytes)
                    for off in cutlass.range(tidx, chunks16, 128, unroll=1):
                        st_global_v4_u32(row_ptr + Int64(off) * Int64(16),
                                         Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                p = p + grid_x

    @cute.kernel
    def quantize_input_live(self, x: cute.Pointer, row_map, packed: cute.Pointer, scales: cute.Pointer,
                            region_rows: Int32, rows: Int32, live_rows_ptr: cute.Pointer):
        group_tile, region, _ = cute.arch.block_idx()
        eff_region = load_live_rows(region_rows, live_rows_ptr)
        if Int32(region) >= eff_region:
            exit_thread()
        eff_rows = load_live_rows(rows, live_rows_ptr)
        thread = Int32(cute.arch.thread_idx()[0])
        col = Int64(group_tile) * Int64(512) + Int64(thread) * Int64(4)
        row = Int64(row_map[region])
        values = cute.make_rmem_tensor((4,), Float32)
        values.fill(0)
        if row >= Int64(0) and row < Int64(eff_rows):
            x_base = Int64(x.toint())
            if const_expr(self.input_format == "fp8"):
                at = x_base + row * Int64(HIDDEN + HIDDEN // 32)
                scale = _ue8m0_scale(ld_global_nc_u8(at + Int64(HIDDEN) + col // Int64(32)))
                word = ld_global_nc_u32(at + col)
                f0, f1, f2, f3 = cvt_e4m3x4_to_f32x4(word)
                values[0] = Float32(BFloat16(f0 * scale))
                values[1] = Float32(BFloat16(f1 * scale))
                values[2] = Float32(BFloat16(f2 * scale))
                values[3] = Float32(BFloat16(f3 * scale))
            else:
                w0, w1 = ld_global_nc_v2_u32(x_base + (row * Int64(HIDDEN) + col) * Int64(2))
                values[0] = _bf16_lo(w0)
                values[1] = _bf16_hi(w0)
                values[2] = _bf16_lo(w1)
                values[3] = _bf16_hi(w1)
        _pack_quad(values, packed, scales, Int64(region), col, HIDDEN)

    @cute.jit
    def __call__(self, x: cute.Pointer, ids: cute.Pointer, up: cute.Pointer, up_scale: cute.Pointer,
                 down: cute.Pointer, down_scale: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_rows):
            pairs = region_rows * Int32(TOPK)
            groups = cutlass.min(pairs, Int32(EXPERTS))
            meta_tiles = groups + (pairs - groups) // Int32(TILE_ROWS)
            chunk_tiles = groups + (pairs - groups) // Int32(CHUNK_ROWS)
            at = Int64(scratch.toint())
            meta = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(META_HEAD + 3 * EXPERTS) * Int64(4) + Int64(meta_tiles) * Int64(4))
            compact = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(pairs) * Int64(4))
            indices = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(pairs) * Int64(4))
            packed = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(region_rows) * Int64(HIDDEN // 2))
            scales = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(region_rows) * Int64(HIDDEN // 32))
            act = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(pairs) * Int64(self.width // 2))
            act_sf = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            self.prep_live(ids, row_map, meta, indices, compact, live_rows_ptr, region_rows, rows, stream)
            self.compact_ids_live(_view(compact), _view(meta), out, region_rows, live_rows_ptr).launch(
                grid=(cutlass.min(pairs, Int32(192)), 1, 1), block=(128, 1, 1), stream=stream)
            self.quantize_input_live(x, _view(row_map), packed, scales, region_rows, rows, live_rows_ptr).launch(
                grid=(HIDDEN // 512, region_rows, 1), block=(128, 1, 1), stream=stream)
            self.up(packed, scales, up, up_scale, meta, indices, act, act_sf, chunk_tiles, pairs, stream)
            self.down(act, act_sf, down, down_scale, meta, indices, out, act_sf, chunk_tiles, pairs, stream)


@cute.jit
def _aligned(n):
    return (n + Int64(15)) // Int64(16) * Int64(16)


def compile_ergo_mxfp4_partials_aot(*, slice_width, input_format, format, max_rows=4096,
                                    live_rows: bool = False, row_addresses: bool = False):
    """Compile the A4 Ergo MXFP4 routed-expert partials program.

    When row_addresses is True (max_rows up to 8192):
    - `x` is an 8-byte-aligned int64[rows] device table of per-row input pointers, aligned to
      8 B for bf16 (v2_u32 loads) or 4 B for fp8 (u32 loads).
    - `out` is an 8-byte-aligned int64[region_rows] device table of 16-byte-aligned output
      region-row pointers (each covering TOPK * row_bytes). Every entry in [0, region_rows)
      must be valid even for row_map holes, because compact_ids zeroes all TOPK routes there.
    """
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    if not isinstance(row_addresses, bool):
        raise ValueError("row_addresses must be a bool")
    if live_rows and row_addresses:
        raise ValueError("Ergo MXFP4 partials do not combine live_rows with row_addresses")
    if not 32 <= slice_width <= 4096 or slice_width % 32:
        raise ValueError("Ergo intermediate slice must contain whole K32 blocks within 4096")
    row_cap = SEGMENT_MAX_ROWS if row_addresses else MAX_ROWS
    if not 1 <= max_rows <= row_cap or input_format not in ("bf16", "fp8"):
        raise ValueError(f"Ergo partials require capacity 1..{row_cap} and BF16 or FP8 K32 input")
    if format not in PARTIAL_FORMATS:
        # The tiled epilogue stores each tile as it finishes, before the row maximum is known.
        raise ValueError(f"Ergo MXFP4 partials write bf16, nvfp4, fp8 or i8 records, not {format}")
    width = slice_width
    launch = (_ErgoMxfp4PartialsLive(width, input_format, format, max_rows) if live_rows
              else ErgoMxfp4Partials(width, input_format, format, max_rows, row_addresses=row_addresses))
    record = HIDDEN if format == "bf16" else launch.writer.stride
    x_operand = (Operand("x", torch.int64, "[rows]", align=8) if row_addresses
                 else Operand("x", torch.bfloat16 if input_format == "bf16" else torch.uint8,
                              "[rows,8192]" if input_format == "bf16" else "[rows,8448]"))
    out_operand = (Operand("out", torch.int64, "[region_rows]", "out", align=8) if row_addresses
                   else Operand("out", torch.bfloat16 if format == "bf16" else torch.uint8,
                                f"[region_rows,8,{record}]", "out"))
    return compile_program(launch,
        name=f"ergo_mxfp4_{input_format}_w{width}_partials_{format}" + ("_segments" if row_addresses else ""),
        operands=with_live_rows((x_operand,
                  Operand("ids", torch.int32, "[rows,8]", align=4),
                  Operand("up", torch.uint8, f"[256,{width},4096]"),
                  Operand("up_scale", torch.uint8, f"[256,{width},256]"),
                  Operand("down", torch.uint8, f"[256,8192,{width//2}]"),
                  Operand("down_scale", torch.uint8, f"[256,8192,{width//32}]", align=1),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  out_operand,
                  Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch")), live_rows),
        scalars=(Scalar("region_rows"), Scalar("rows")),
        key=(width, input_format, format, max_rows)
            + (("live_rows",) if live_rows else ())
            + (("row_addresses",) if row_addresses else ()),
        geometry=dict(hidden=HIDDEN, intermediate=4096, slice=width, experts=EXPERTS, top_k=TOPK,
                      max_rows=max_rows, weights="mxfp4", activations="a4", activation="relu2",
                      input_format=input_format, partial_format=format, row_bytes=launch.writer.stride,
                      **({"live_rows": True} if live_rows else {}),
                      **({"row_addresses": True} if row_addresses else {})),
        scratch={"scratch": lambda rows: sum(_size(n) for n in _regions(rows, width))})
