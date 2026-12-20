"""Routed A16 decode microkernel: the SM120 routed decode slab consumer with only the feed swapped (#1036).

Copies the hot loop of ``W4A16MixedTrellisSM120FitqDecode`` (``mixed_trellis_fitq_decode_sm120.py``):
``_consume_slab_centered`` (weights as the MMA A operand, ``f16_mma_rhs_fragments_as_mma_a``; the 8-row route block
as the B operand through ``ldmatrix.x2``), N64 per CTA with 4 warps (2 K chains x 2 N warps, two N16 fragments
each), K128 slabs streamed by ``cp.async`` through a ``stages``-deep ring (4 for fq3, 3 for fq4, as the kernel
sizes them), chains folded through shared memory. What is left out: the persistent work queue, the fused rotation
and activation, FC1/FC2 chaining; one CTA runs one (route block, N64) tile.

Variants (``variant``): ``mc`` today; ``c_i`` option C with the route block read by ``ld.shared.v2`` (inputs
``4c..4c+3`` of token ``g``; the staging swizzle is ``chunk ^ f(row)``, ``f = (row & 3) << 1 | row >> 2``, so the
8-byte reads are conflict-free); ``c_ii`` option C with ``ldmatrix`` of activations its producer stored k-permuted
(``FITQ2_A16_K_PERM``); ``a`` option A (shuffle into today's order).
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    ld_global_nc_f32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ldmatrix_m8n8x2_b16,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_v2_f32,
    st_shared_v4_f32,
)

from . import frag

ROUTED_VARIANTS = ("mc", "c_i", "c_ii", "a")


def frag_variant(variant: str) -> str:
    return "c" if variant.startswith("c") else variant


@cute.jit
def swizzle_ci(row: Int32) -> Int32:
    """Row XOR key of the ``c_i`` staging: a permutation of 0..7 that puts a half-warp's 8-byte reads on
    distinct banks."""
    return ((row & Int32(3)) << Int32(1)) | ((row >> Int32(2)) & Int32(1))


class RoutedDecode:
    THREADS = 128
    TILE_N = 64
    A_SLAB = 8 * 256

    def __init__(self, kind: str, variant: str):
        if kind not in ("fq3", "fq4"):
            raise ValueError("SM120 routed decode runs the Q codes and T4 (fq3, fq4)")
        self.kind, self.variant, self.fv = kind, variant, frag_variant(variant)
        self.tile_bytes = frag.tile_bytes(kind)
        self.slab_b = 32 * self.tile_bytes
        self.stages = 4 if kind == "fq3" else 3
        self.stage_bytes = self.slab_b + self.A_SLAB
        self.fold_off = self.stages * self.stage_bytes
        self.smem_words = (self.fold_off + 2 * 2 * 4 * 32 * 4) // 4
        self.cpr = 4 * self.tile_bytes // 16  # 16-byte chunks per k16 row of a slab

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {"s": cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 128]}
        return cute.struct(Storage)

    @cute.jit
    def _fetch(self, sbase: Int32, stage: Int32, wbase: Int64, abase: Int64, kb: Int32, nt: Int32, nt16: Int32,
               k: Int32, tid: Int32):
        st = sbase + stage * Int32(self.stage_bytes)
        for j in cutlass.range_constexpr((8 * self.cpr + self.THREADS - 1) // self.THREADS):
            i = tid + Int32(j * self.THREADS)
            if cutlass.const_expr((j + 1) * self.THREADS <= 8 * self.cpr):
                r = i // Int32(self.cpr)
                o = i - r * Int32(self.cpr)
                g = wbase + (((kb * Int32(8) + r) * nt16 + nt * Int32(4)).to(Int64) * Int64(self.tile_bytes)
                             + (o * Int32(16)).to(Int64))
                cp_async4_shared_global(st + r * Int32(4 * self.tile_bytes) + o * Int32(16), g)
            else:
                if i < Int32(8 * self.cpr):
                    r = i // Int32(self.cpr)
                    o = i - r * Int32(self.cpr)
                    g = wbase + (((kb * Int32(8) + r) * nt16 + nt * Int32(4)).to(Int64) * Int64(self.tile_bytes)
                                 + (o * Int32(16)).to(Int64))
                    cp_async4_shared_global(st + r * Int32(4 * self.tile_bytes) + o * Int32(16), g)
        row = tid >> Int32(4)
        ch = tid & Int32(15)
        key = swizzle_ci(row) if cutlass.const_expr(self.variant == "c_i") else row
        pos = (ch & Int32(8)) | ((ch & Int32(7)) ^ key)
        ga = abase + ((row * k).to(Int64) + (kb * Int32(128) + ch * Int32(8)).to(Int64)) * Int64(2)
        cp_async4_shared_global(st + Int32(self.slab_b) + row * Int32(256) + pos * Int32(16), ga)

    @cute.kernel
    def kernel(self, weights: cute.Tensor, srow: cute.Tensor, act: cute.Tensor, out: cute.Tensor,
               n: Int32, k: Int32, valid: Int32):
        tid, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        warp_row, w_n = warp & Int32(1), warp >> Int32(1)
        nt16 = n >> Int32(4)
        n_tiles = n >> Int32(6)
        blk = tile // n_tiles
        nt = tile - blk * n_tiles
        k_slabs = k >> Int32(7)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        sbase = shared_ptr_to_u32(storage.s.data_ptr())

        tiles_e = (k >> Int32(4)).to(Int64) * nt16.to(Int64)
        wbase = weights.iterator.toint() + blk.to(Int64) * tiles_e * Int64(self.tile_bytes)
        abase = act.iterator.toint() + blk.to(Int64) * Int64(8) * k.to(Int64) * Int64(2)

        offs = [o for o, _ in frag.lane_word_offsets(self.fv, self.kind, lane)]
        widths = frag.lane_word_widths(self.fv, self.kind)
        consts = frag.lane_consts(self.fv, self.kind, lane)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c_ldm = l16 >> Int32(3)
        g, c = lane >> Int32(2), lane & Int32(3)
        key_g = swizzle_ci(g)

        acc = cute.make_rmem_tensor((2, 4), Float32)
        acc.fill(Float32(0.0))

        pref = self.stages - 1
        for p in cutlass.range_constexpr(pref):
            if Int32(p) < k_slabs:
                self._fetch(sbase, Int32(p), wbase, abase, Int32(p), nt, nt16, k, tid)
            cute.arch.cp_async_commit_group()
        s = Int32(0)
        while s < k_slabs:
            cute.arch.cp_async_wait_group(pref - 1)
            cute.arch.sync_threads()
            stage = s % Int32(self.stages)
            st = sbase + stage * Int32(self.stage_bytes)
            a_slab = st + Int32(self.slab_b)
            for sub in cutlass.range_constexpr(2):
                for kk in cutlass.range_constexpr(2):
                    kap = warp_row * Int32(2) + Int32(kk + 4 * sub)
                    b_row = st + kap * Int32(4 * self.tile_bytes) + w_n * Int32(2 * self.tile_bytes)
                    if cutlass.const_expr(self.variant == "c_i"):
                        ch = kap * Int32(2) + (c >> Int32(1))
                        pos = (ch & Int32(8)) | ((ch & Int32(7)) ^ key_g)
                        a0, a1 = ld_shared_v2_u32(a_slab + g * Int32(256) + pos * Int32(16) + (c & Int32(1)) * Int32(8))
                    else:
                        ch = kap * Int32(2) + c_ldm
                        pos = (ch & Int32(8)) | ((ch & Int32(7)) ^ r_ldm)
                        a0, a1 = ldmatrix_m8n8x2_b16(a_slab + r_ldm * Int32(256) + pos * Int32(16))
                    for jj in cutlass.range_constexpr(2):
                        tb = b_row + Int32(jj * self.tile_bytes)
                        words = []
                        for (off, wd) in zip(offs, widths):
                            if cutlass.const_expr(wd == 2):
                                w0, w1 = ld_shared_v2_u32(tb + off)
                                words += [w0, w1]
                            else:
                                words.append(ld_shared_u32(tb + off))
                        p0, p1, p2, p3 = frag.lane_fragments(self.fv, self.kind, words, consts, "f16")
                        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                            acc[jj, 0], acc[jj, 1], acc[jj, 2], acc[jj, 3], p0, p2, p1, p3, a0, a1)
                        acc[jj, 0], acc[jj, 1], acc[jj, 2], acc[jj, 3] = d0, d1, d2, d3
            cute.arch.sync_threads()
            nxt = s + Int32(pref)
            if nxt < k_slabs:
                self._fetch(sbase, nxt % Int32(self.stages), wbase, abase, nxt, nt, nt16, k, tid)
            cute.arch.cp_async_commit_group()
            s += Int32(1)
        cute.arch.cp_async_wait_group(0)

        # Fold the two K chains, then the scaled store of the valid tokens.
        fold = sbase + Int32(self.fold_off) + (w_n * Int32(2 * 32) + lane) * Int32(16)
        if warp_row == Int32(1):
            for jj in cutlass.range_constexpr(2):
                st_shared_v4_f32(fold + Int32(jj * 32 * 16), acc[jj, 0], acc[jj, 1], acc[jj, 2], acc[jj, 3])
        cute.arch.sync_threads()
        if warp_row == Int32(0):
            o_base = out.iterator.toint() + blk.to(Int64) * Int64(8) * n.to(Int64) * Int64(4)
            s_base = srow.iterator.toint() + blk.to(Int64) * n.to(Int64) * Int64(4)
            for jj in cutlass.range_constexpr(2):
                f0, f1, f2, f3 = ld_shared_v4_f32(fold + Int32(jj * 32 * 16))
                v0, v1, v2, v3 = acc[jj, 0] + f0, acc[jj, 1] + f1, acc[jj, 2] + f2, acc[jj, 3] + f3
                n0 = nt * Int32(64) + (w_n * Int32(2) + Int32(jj)) * Int32(16)
                t0 = c * Int32(2)
                if cutlass.const_expr(self.fv == "c"):
                    col = n0 + g * Int32(2)
                    s0 = ld_global_nc_f32(s_base + col.to(Int64) * Int64(4))
                    s1 = ld_global_nc_f32(s_base + (col + Int32(1)).to(Int64) * Int64(4))
                    if t0 < valid:
                        st_global_v2_f32(o_base + (t0 * n + col).to(Int64) * Int64(4), v0 * s0, v2 * s1)
                    if t0 + Int32(1) < valid:
                        st_global_v2_f32(o_base + ((t0 + Int32(1)) * n + col).to(Int64) * Int64(4), v1 * s0, v3 * s1)
                else:
                    col0 = n0 + g
                    col1 = col0 + Int32(8)
                    s0 = ld_global_nc_f32(s_base + col0.to(Int64) * Int64(4))
                    s1 = ld_global_nc_f32(s_base + col1.to(Int64) * Int64(4))
                    if t0 < valid:
                        st_global_f32(o_base + (t0 * n + col0).to(Int64) * Int64(4), v0 * s0)
                        st_global_f32(o_base + (t0 * n + col1).to(Int64) * Int64(4), v2 * s1)
                    if t0 + Int32(1) < valid:
                        st_global_f32(o_base + ((t0 + Int32(1)) * n + col0).to(Int64) * Int64(4), v1 * s0)
                        st_global_f32(o_base + ((t0 + Int32(1)) * n + col1).to(Int64) * Int64(4), v3 * s1)

    @cute.jit
    def run(self, weights: cute.Tensor, srow: cute.Tensor, act: cute.Tensor, out: cute.Tensor,
            n: Int32, k: Int32, valid: Int32, blocks: Int32, stream: cuda.CUstream):
        self.kernel(weights, srow, act, out, n, k, valid).launch(
            grid=(blocks * (n >> Int32(6)), 1, 1), block=(self.THREADS, 1, 1), stream=stream)
