"""Native two-projection Ergo TP expert partials on SM120/121.

Two-regime pipelined cp.async + ldmatrix + K64 MXFP4 block-scaled MMA kernels.
Each expert's routed pairs are chunked into 192-row tiles and dispatched across
complementary sparse (1..16) and wide (17..192) kernels so every expert's
weights stream from DRAM once per chunk while preserving exact sequential K64
accumulation and bitwise spec == decode invariance across all M.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr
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
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_f32,
    st_shared_i32,
    st_shared_u8,
    st_shared_u16,
    st_shared_u32,
    st_shared_v4_u32,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from b12x.moe._shared.kernels.w4a16.expert_partial import PartialWriter, _fp4_pair, fp8_scale
from ._common import Operand, Scalar, compile_program
from ._fp8_moe_kernels import META_HEAD, MoePrep, meta_words
from ._tp_partials import _ue8m0_scale
from .pointwise import _view

HIDDEN, EXPERTS, TOPK = 8192, 256, 8
# Scratch metadata sizing retains the FFI TILE_ROWS=16 upper bound; MoePrep chunks at CHUNK_ROWS=192.
TILE_ROWS, TILE_COLS = 16, 32
CHUNK_ROWS = 192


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


class _TiledMxfp4Projection:
    """Pipelined cp.async + swizzled ldmatrix + K64 MXFP4 MMA grouped projection."""

    def __init__(self, *, k: int, n: int, up: bool, writer: PartialWriter,
                 tile_m: int, tile_n: int, k_block: int, stages: int,
                 live_min: int, live_max: int, warp_m_cnt: int, warp_n_cnt: int,
                 min_blocks_per_mp: int = 1, use_l2_evict: bool = True,
                 preload_scales: bool | None = None):
        self.k, self.n, self.up, self.writer = int(k), int(n), bool(up), writer
        self.tile_m, self.tile_n = int(tile_m), int(tile_n)
        self.k_block, self.stages = int(k_block), int(stages)
        self.live_min, self.live_max = int(live_min), int(live_max)
        self.warp_m_cnt, self.warp_n_cnt = int(warp_m_cnt), int(warp_n_cnt)
        self.min_blocks_per_mp = int(min_blocks_per_mp)
        self.use_l2_evict = bool(use_l2_evict)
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
        self.s_stride = 4 if self.s_bytes <= 4 else 8
        self.s_words = self.s_stride // 4
        if preload_scales is None:
            # Preload full K-scale slabs in prologue for compact down projections (e.g. w=672/704/1024),
            # eliminating synchronous byte-scale DRAM stalls inside the pipelined K-loop.
            preload_scales = (not self.up) and (self.k_groups <= 32)
        self.preload_scales = bool(preload_scales)
        self.tile_bytes = self.tile_m * self.row_bytes
        self.weight_bytes = self.tile_n * self.row_bytes
        self.sfa_off = self.tile_bytes + self.weight_bytes
        self.sfa_bytes = 0 if self.preload_scales else self.tile_m * self.s_stride
        self.sfb_off = self.sfa_off + self.sfa_bytes
        self.sfb_bytes = 0 if self.preload_scales else self.tile_n * self.s_stride
        self.stage_bytes = _size(self.sfb_off + self.sfb_bytes)
        self.sfa_slab_bytes = _size(self.tile_m * self.k_groups) if self.preload_scales else 0
        self.sfb_slab_bytes = _size(self.tile_n * self.k_groups) if self.preload_scales else 0
        self.smem_fp32_epi = self.warp_cols < 32
        if self.smem_fp32_epi:
            epi_bytes = self.tile_m * self.tile_n * 4
        elif self.up:
            epi_bytes = self.tile_m * (self.tile_n // 2) + self.tile_m * (self.tile_n // 32)
        elif self.writer.format == "bf16":
            epi_bytes = self.tile_m * self.tile_n * 2
        elif self.writer.format == "fp8":
            sf_row = 4 if self.tile_n <= 128 else self.tile_n // 32
            epi_bytes = self.tile_m * self.tile_n + self.tile_m * sf_row
        else:
            epi_bytes = self.tile_m * (self.tile_n // 2) + self.tile_m * (self.tile_n // 16)
        self.ring_bytes = max(self.stages * self.stage_bytes, _size(epi_bytes))

    def _storage(self):
        class Storage:
            pass

        ann = {
            "ring": cute.struct.Align[cute.struct.MemRange[Uint8, self.ring_bytes], 128],
        }
        if self.preload_scales:
            ann["sfa_slab"] = cute.struct.Align[cute.struct.MemRange[Uint8, self.sfa_slab_bytes], 16]
            ann["sfb_slab"] = cute.struct.Align[cute.struct.MemRange[Uint8, self.sfb_slab_bytes], 16]
        if not self.up:
            ann["pairs"] = cute.struct.Align[cute.struct.MemRange[Int32, self.tile_m], 16]
        Storage.__annotations__ = ann
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, act: cute.Pointer, act_sf: cute.Pointer, weight: cute.Pointer,
                 weight_sf: cute.Pointer, meta: cute.Pointer, pair_indices: cute.Pointer,
                 out: cute.Pointer, out_sf: cute.Pointer, tiles: Int32, stream: cuda.CUstream):
        self.kernel(
            act, act_sf, weight, weight_sf, _view(meta), _view(pair_indices),
            out, out_sf, self._storage(),
        ).launch(
            grid=(_ceil(self.n, self.tile_n), tiles, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.min_blocks_per_mp,
        )

    @cute.jit
    def _swizzle(self, row: Int32) -> Int32:
        if const_expr(self.row_bytes == 128):
            return row & Int32(7)
        elif const_expr(self.row_bytes == 64):
            return (row >> Int32(1)) & Int32(3)
        else:
            return (row >> Int32(2)) & Int32(1)

    @cute.jit
    def _load_sf_row(self, dst: Int32, row_addr: Int64, block: Int32,
                     aligned_known: cutlass.Constexpr, runtime_aligned: Int32):
        if const_expr(self.k_groups % self.s_bytes == 0 and self.s_bytes >= 4):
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
                    l2_policy, tidx: Int32):
        stage = ring + (block % Int32(self.stages)) * Int32(self.stage_bytes)
        # 1. Stage A packed E2M1 rows (16-byte aligned for every K % 32 == 0).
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
                else:
                    st_shared_v4_u32(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        # 2. Stage W packed E2M1 rows (streaming L2::evict_first preserves A in L2).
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
        # 3. Stage per-block SFA and SFB when not preloaded in prologue.
        if const_expr(not self.preload_scales):
            if const_expr(self.threads >= self.tile_m + self.tile_n):
                if tidx < Int32(self.tile_m):
                    dst = stage + Int32(self.sfa_off) + tidx * Int32(self.s_stride)
                    if as_src >= Int64(0):
                        self._load_sf_row(dst, as_src, block, True, Int32(1))
                    else:
                        for wi in cutlass.range_constexpr(self.s_words):
                            st_shared_u32(dst + Int32(wi * 4), Uint32(0x7F7F7F7F))
                elif tidx < Int32(self.tile_m + self.tile_n):
                    ws_row = tidx - Int32(self.tile_m)
                    dst = stage + Int32(self.sfb_off) + ws_row * Int32(self.s_stride)
                    if const_expr(self.n % self.tile_n == 0) or ws_row < live_cols:
                        self._load_sf_row(dst, ws_base + Int64(ws_row) * Int64(self.k_groups),
                                          block, self.up, ws_aligned)
                    else:
                        for wi in cutlass.range_constexpr(self.s_words):
                            st_shared_u32(dst + Int32(wi * 4), Uint32(0))
            else:
                if tidx < Int32(self.tile_m):
                    dst = stage + Int32(self.sfa_off) + tidx * Int32(self.s_stride)
                    if as_src >= Int64(0):
                        self._load_sf_row(dst, as_src, block, True, Int32(1))
                    else:
                        for wi in cutlass.range_constexpr(self.s_words):
                            st_shared_u32(dst + Int32(wi * 4), Uint32(0x7F7F7F7F))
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
        b0 = Uint32(0)
        b1 = Uint32(0)
        if const_expr(self.k % self.k_block == 0):
            base = slab + row * Int32(self.k_groups) + k32
            b0 = Uint32(ld_shared_u8(base))
            b1 = Uint32(ld_shared_u8(base + Int32(1)))
        else:
            base = slab + row * Int32(self.k_groups) + k32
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
            # Keep register live ranges compact for 384-thread wide down tiles (e.g. w=1024):
            # unroll=2 processes two K64 steps per iteration with zero stack spills.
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
                    a[4 * mt] = a0
                    a[4 * mt + 1] = a1
                    a[4 * mt + 2] = a2
                    a[4 * mt + 3] = a3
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
                if const_expr(self.m_tiles > self.n_tiles // 2 and self.n_tiles <= 4):
                    # Stream M-tiles against resident B (keeps fewer regs live for tall tiles).
                    bw = cute.make_rmem_tensor((2 * self.n_tiles,), Uint32)
                    sfb = cute.make_rmem_tensor((self.n_tiles,), Uint32)
                    for pair in cutlass.range_constexpr(self.n_tiles // 2):
                        bcol = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + Int32(8) * (mat >> Int32(1)) + mrow
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(sw + bcol * Int32(self.row_bytes) + bpiece)
                        bw[4 * pair] = b0
                        bw[4 * pair + 1] = b1
                        bw[4 * pair + 2] = b2
                        bw[4 * pair + 3] = b3
                        c0 = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + q
                        if const_expr(self.preload_scales):
                            sfb[2 * pair] = self._read_slab_sf(sfb_slab, c0, k32)
                            sfb[2 * pair + 1] = self._read_slab_sf(sfb_slab, c0 + Int32(8), k32)
                        else:
                            r0 = ld_shared_u32(ssb + c0 * Int32(self.s_stride) + sf_word_off)
                            r1 = ld_shared_u32(ssb + (c0 + Int32(8)) * Int32(self.s_stride) + sf_word_off)
                            sfb[2 * pair] = r0 >> Uint32(16) if const_expr(step % 2 == 1) else r0
                            sfb[2 * pair + 1] = r1 >> Uint32(16) if const_expr(step % 2 == 1) else r1
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        r0 = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + q + Int32(8) * (c & Int32(1))
                        if const_expr(self.preload_scales):
                            sfa_val = self._read_slab_sf(sfa_slab, r0, k32)
                        else:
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
                        a[4 * mt] = a0
                        a[4 * mt + 1] = a1
                        a[4 * mt + 2] = a2
                        a[4 * mt + 3] = a3
                    for pair in cutlass.range_constexpr(self.n_tiles // 2):
                        bcol = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + Int32(8) * (mat >> Int32(1)) + mrow
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(sw + bcol * Int32(self.row_bytes) + bpiece)
                        c0 = warp_n * Int32(self.warp_cols) + Int32(16 * pair) + q
                        if const_expr(self.preload_scales):
                            sfb0 = self._read_slab_sf(sfb_slab, c0, k32)
                            sfb1 = self._read_slab_sf(sfb_slab, c0 + Int32(8), k32)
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
        tile = Int32(cute.arch.block_idx()[1])
        storage = cutlass_utils.SmemAllocator().allocate(Storage)
        if tile < meta[1]:
            code = meta[META_HEAD + 3 * EXPERTS + tile]
            expert, chunk = code & Int32(65535), code >> Int32(16)
            rem = meta[META_HEAD + expert] - chunk * Int32(CHUNK_ROWS)
            live = cutlass.min(rem, Int32(CHUNK_ROWS))
            if (live >= Int32(self.live_min)) & (live <= Int32(self.live_max)):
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
                sfa_slab = Int32(0)
                sfb_slab = Int32(0)
                if const_expr(self.preload_scales):
                    sfa_slab = shared_ptr_to_u32(storage.sfa_slab.data_ptr())
                    sfb_slab = shared_ptr_to_u32(storage.sfb_slab.data_ptr())
                l2_policy = create_l2_evict_first_policy()

                # Precompute per-thread A pointers once before the K loop.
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
                    pair_smem = shared_ptr_to_u32(storage.pairs.data_ptr())
                    if tidx < live and tidx < Int32(self.tile_m):
                        st_shared_i32(pair_smem + tidx * Int32(4), Int32(pair_indices[first + Int64(tidx)]))

                w_row0 = Int64(expert) * Int64(self.n) + Int64(n0)
                w_base = Int64(weight.toint()) + w_row0 * Int64(self.k // 2)
                ws_base = Int64(weight_sf.toint()) + w_row0 * Int64(self.k_groups)
                ws_aligned = Int32(1)
                if const_expr((not self.preload_scales) and (not self.up)
                              and self.k_groups % self.s_bytes == 0 and self.s_bytes >= 4):
                    ws_aligned = Int32((Int32(ws_base) & Int32(self.s_bytes - 1)) == Int32(0))

                # If preloading scale slabs for down_proj, queue SFB cp.async into block 0's commit group.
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

                # Prime (stages - 1) pipeline slots.
                for pre in cutlass.range_constexpr(self.stages - 1):
                    if const_expr(pre < self.blocks):
                        self._load_stage(Int32(pre), ring, a_src, as_src, w_base, ws_base,
                                         live_cols, ws_aligned, l2_policy, tidx)
                    else:
                        cute.arch.cp_async_commit_group()

                # Overlap L2-hot SFA slab preload while block 0 weights stream from DRAM.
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

                # Epilogue: reuse ring SMEM for coalesced stores.
                if const_expr(self.smem_fp32_epi):
                    if warp_active:
                        for mt in cutlass.range_constexpr(self.m_tiles):
                            for half in cutlass.range_constexpr(2):
                                r = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + q
                                for nt in cutlass.range_constexpr(self.n_tiles):
                                    f = 4 * (self.n_tiles * mt + nt) + 2 * half
                                    col_l = warp_n * Int32(self.warp_cols) + Int32(8 * nt) + Int32(2) * c
                                    at_s = ring + (r * Int32(self.tile_n) + col_l) * Int32(4)
                                    st_shared_f32(at_s, acc[f])
                                    st_shared_f32(at_s + Int32(4), acc[f + 1])
                    cute.arch.sync_threads()
                    rows_per_pass = self.threads // 8
                    for it in cutlass.range_constexpr(_ceil(self.tile_m, rows_per_pass)):
                        r = Int32(it * rows_per_pass) + tidx // Int32(8)
                        if r < live and r < Int32(self.tile_m):
                            j0 = (tidx % Int32(8)) * Int32(4)
                            col = Int64(n0) + Int64(j0)
                            values = cute.make_rmem_tensor((4,), Float32)
                            for j in cutlass.range_constexpr(4):
                                v = ld_shared_f32(ring + (r * Int32(self.tile_n) + j0 + Int32(j)) * Int32(4))
                                if const_expr(self.up):
                                    v = cutlass.max(Float32(BFloat16(v)), Float32(0))
                                    v = Float32(BFloat16(v * v))
                                values[j] = v
                            grouped = first + Int64(r)
                            mask = Uint32(255) << Uint32((lane // Int32(8)) * Int32(8))
                            if const_expr(self.up):
                                _pack_quad(values, out, out_sf, grouped, col, self.n, mask)
                            else:
                                pair = Int64(ld_shared_i32(pair_smem + r * Int32(4)))
                                self.writer.store(values, _view(out), pair, col, lane, mask)
                elif const_expr(self.up):
                    ring_sf = ring + Int32(self.tile_m * (self.tile_n // 2))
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
                                            ring + r * Int32(self.tile_n // 2) + (col_g // Int32(2))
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
                                ring + row * Int32(self.tile_n // 2) + g * Int32(16))
                            grouped = first + Int64(row)
                            st_global_v4_u32(
                                out_base + grouped * Int64(self.n // 2) + Int64(n0 // Int32(2)) + Int64(g) * Int64(16),
                                v0, v1, v2, v3)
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
                                    st_shared_u32(ring + (r * Int32(self.tile_n) + col_l) * Int32(2),
                                                  pack_f32x2_to_bfloat2_rn(acc[f], acc[f + 1]))
                    cute.arch.sync_threads()
                    chunks_row = self.tile_n // 8
                    out_base = Int64(out.toint())
                    for it in cutlass.range_constexpr(_ceil(self.tile_m * chunks_row, self.threads)):
                        ci = tidx + Int32(it * self.threads)
                        row = ci // Int32(chunks_row)
                        ch = ci % Int32(chunks_row)
                        if row < live and row < Int32(self.tile_m):
                            pair = Int64(ld_shared_i32(pair_smem + row * Int32(4)))
                            v0, v1, v2, v3 = ld_shared_v4_u32(
                                ring + row * Int32(self.tile_n * 2) + ch * Int32(16))
                            st_global_v4_u32(
                                out_base + pair * Int64(self.n * 2) + Int64(n0 * Int32(2) + ch * Int32(16)),
                                v0, v1, v2, v3)
                elif const_expr(self.writer.format == "fp8"):
                    sf_stride_epi = 4 if self.tile_n <= 128 else self.tile_n // 32
                    ring_sf = ring + Int32(self.tile_m * self.tile_n)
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
                                            ring + r * Int32(self.tile_n) + col_g + Int32(8 * k) + Int32(2) * c,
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
                            pair = Int64(ld_shared_i32(pair_smem + row * Int32(4)))
                            v0, v1, v2, v3 = ld_shared_v4_u32(
                                ring + row * Int32(self.tile_n) + ch * Int32(16))
                            st_global_v4_u32(
                                out_base + pair * stride_b + Int64(n0 + ch * Int32(16)),
                                v0, v1, v2, v3)
                    if tidx < live and tidx < Int32(self.tile_m):
                        pair = Int64(ld_shared_i32(pair_smem + tidx * Int32(4)))
                        sf_word = ld_shared_u32(ring_sf + tidx * Int32(sf_stride_epi))
                        sf_at = out_base + pair * stride_b + Int64(self.n) + Int64(n0 // Int32(32))
                        if const_expr(self.tile_n == 128):
                            st_global_u32(sf_at, sf_word)
                        else:
                            st_global_u16(sf_at, sf_word)
                else:
                    ring_sf = ring + Int32(self.tile_m * (self.tile_n // 2))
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
                                            ring + r * Int32(self.tile_n // 2) + (col_g // Int32(2))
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
                            pair = Int64(ld_shared_i32(pair_smem + row * Int32(4)))
                            v0, v1, v2, v3 = ld_shared_v4_u32(
                                ring + row * Int32(self.tile_n // 2) + ch * Int32(16))
                            st_global_v4_u32(
                                out_base + pair * stride_b + Int64(n0 // Int32(2) + ch * Int32(16)),
                                v0, v1, v2, v3)
                    if tidx < live and tidx < Int32(self.tile_m):
                        pair = Int64(ld_shared_i32(pair_smem + tidx * Int32(4)))
                        sf_at = out_base + pair * stride_b + Int64(self.n // 2) + Int64(n0 // Int32(16))
                        if const_expr(self.tile_n == 128):
                            lo, hi = ld_shared_v2_u32(ring_sf + tidx * Int32(8))
                            st_global_v2_u32(sf_at, lo, hi)
                        else:
                            st_global_u32(sf_at, ld_shared_u32(ring_sf + tidx * Int32(4)))


class ExpertProjection:
    def __init__(self, k, n, up, writer):
        self.k, self.n, self.up, self.writer = k, n, up, writer
        k_blk = 256 if k >= 256 else (128 if k >= 128 else 64)
        if up:
            # Up projection: K=8192, N=slice_width (32..4096, multiple of 32).
            self.sparse = _TiledMxfp4Projection(
                k=k, n=n, up=True, writer=writer,
                tile_m=16, tile_n=32, k_block=256, stages=3,
                live_min=1, live_max=16, warp_m_cnt=1, warp_n_cnt=2,
                min_blocks_per_mp=1, use_l2_evict=True,
            )
            tn_wide = 64 if n >= 64 else 32
            wn_wide = 2 if tn_wide >= 64 else 1
            self.wide = _TiledMxfp4Projection(
                k=k, n=n, up=True, writer=writer,
                tile_m=192, tile_n=tn_wide, k_block=256, stages=2,
                live_min=17, live_max=192, warp_m_cnt=6, warp_n_cnt=wn_wide,
                min_blocks_per_mp=1, use_l2_evict=True,
            )
        else:
            # Down projection: K=slice_width (32..4096, multiple of 32), N=8192.
            self.sparse = _TiledMxfp4Projection(
                k=k, n=n, up=False, writer=writer,
                tile_m=16, tile_n=128, k_block=k_blk, stages=3,
                live_min=1, live_max=16, warp_m_cnt=1, warp_n_cnt=4,
                min_blocks_per_mp=1, use_l2_evict=False,
            )
            # Compact K<=1024 preloads scale slabs and fits 192x128 in <=168 regs with zero spills;
            # wider coordinator slices (2048/4096) use 192x64 so 384 threads stay spill-free.
            tn_down_wide = 128 if (k // 32) <= 32 else 64
            self.wide = _TiledMxfp4Projection(
                k=k, n=n, up=False, writer=writer,
                tile_m=192, tile_n=tn_down_wide, k_block=k_blk, stages=2,
                live_min=17, live_max=192, warp_m_cnt=6, warp_n_cnt=2,
                min_blocks_per_mp=1, use_l2_evict=False,
            )

    @cute.jit
    def __call__(self, act, act_sf, weight, weight_sf, meta, pair_indices,
                 out, out_sf, tiles, pairs, stream):
        self.sparse(act, act_sf, weight, weight_sf, meta, pair_indices, out, out_sf, tiles, stream)
        if pairs > Int32(16):
            self.wide(act, act_sf, weight, weight_sf, meta, pair_indices, out, out_sf, tiles, stream)


class ErgoMxfp4Partials:
    def __init__(self, width, input_format, format, max_rows):
        self.width, self.input_format = width, input_format
        self.max_rows = max_rows
        self.writer = PartialWriter(HIDDEN, format)
        self.prep = MoePrep(experts=EXPERTS, top_k=TOPK, pad=1, max_tiles=_tiles(max_rows * TOPK),
                            tile_rows=CHUNK_ROWS, chunked=True, pair_indices=True)
        self.up = ExpertProjection(HIDDEN, width, True, self.writer)
        self.down = ExpertProjection(width, HIDDEN, False, self.writer)

    @cute.kernel
    def compact_ids(self, ids, row_map, local_ids, out, rows: Int32):
        region, route, _ = cute.arch.block_idx()
        row = Int64(row_map[region])
        pair = Int64(region) * Int64(TOPK) + Int64(route)
        thread = Int32(cute.arch.thread_idx()[0])
        expert = Int32(-1)
        if row >= Int64(0) and row < Int64(rows):
            expert = ids[row * Int64(TOPK) + Int64(route)]
        if thread == Int32(0):
            local_ids[pair] = expert
        if expert < Int32(0) or expert >= Int32(EXPERTS):
            stride = HIDDEN if self.writer.format == "bf16" else self.writer.stride
            for off in cutlass.range(thread, stride, 128, unroll=1):
                out[pair * Int64(stride) + Int64(off)] = out.element_type(0)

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
                 scratch: cute.Pointer, region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_rows):
            pairs = region_rows * Int32(TOPK)
            groups = cutlass.min(pairs, Int32(EXPERTS))
            meta_tiles = groups + (pairs - groups) // Int32(TILE_ROWS)
            chunk_tiles = groups + (pairs - groups) // Int32(CHUNK_ROWS)
            at = Int64(scratch.toint())
            # The host uses the same seven exact 16-aligned regions. Compact IDs
            # double as prep's reverse permutation once that slot's ID is consumed.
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
            self.compact_ids(_view(ids), _view(row_map), _view(compact), _view(out), rows).launch(
                grid=(region_rows, TOPK, 1), block=(128, 1, 1), stream=stream)
            self.prep(compact, meta, indices, compact, region_rows, pairs, stream)
            self.quantize_input(x, _view(row_map), packed, scales, rows).launch(
                grid=(HIDDEN // 512, region_rows, 1), block=(128, 1, 1), stream=stream)
            self.up(packed, scales, up, up_scale, meta, indices, act, act_sf, chunk_tiles, pairs, stream)
            self.down(act, act_sf, down, down_scale, meta, indices, out, act_sf, chunk_tiles, pairs, stream)


@cute.jit
def _aligned(n):
    return (n + Int64(15)) // Int64(16) * Int64(16)


def compile_ergo_mxfp4_partials_aot(*, slice_width, input_format, format, max_rows=4096):
    if not 32 <= slice_width <= 4096 or slice_width % 32:
        raise ValueError("Ergo intermediate slice must contain whole K32 blocks within 4096")
    if not 1 <= max_rows <= 4096 or input_format not in ("bf16", "fp8"):
        raise ValueError("Ergo partials require capacity 1..4096 and BF16 or FP8 K32 input")
    width = slice_width
    launch = ErgoMxfp4Partials(width, input_format, format, max_rows)
    record = HIDDEN if format == "bf16" else launch.writer.stride
    return compile_program(launch, name=f"ergo_mxfp4_{input_format}_w{width}_partials_{format}",
        operands=(Operand("x", torch.bfloat16 if input_format == "bf16" else torch.uint8,
                          "[rows,8192]" if input_format == "bf16" else "[rows,8448]"),
                  Operand("ids", torch.int32, "[rows,8]", align=4),
                  Operand("up", torch.uint8, f"[256,{width},4096]"),
                  Operand("up_scale", torch.uint8, f"[256,{width},256]"),
                  Operand("down", torch.uint8, f"[256,8192,{width//2}]"),
                  Operand("down_scale", torch.uint8, f"[256,8192,{width//32}]", align=1),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  Operand("out", torch.bfloat16 if format == "bf16" else torch.uint8,
                          f"[region_rows,8,{record}]", "out"),
                  Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch")),
        scalars=(Scalar("region_rows"), Scalar("rows")),
        key=(width, input_format, format, max_rows),
        geometry=dict(hidden=HIDDEN, intermediate=4096, slice=width, experts=EXPERTS, top_k=TOPK,
                      max_rows=max_rows, weights="mxfp4", activations="a4", activation="relu2",
                      input_format=input_format, partial_format=format, row_bytes=launch.writer.stride),
        scratch={"scratch": lambda rows: sum(_size(n) for n in _regions(rows, width))})
