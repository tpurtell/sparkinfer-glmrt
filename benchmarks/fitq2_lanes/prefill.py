"""Routed warp-specialized prefill consumer loops (A16 and INT8) with only the feed swapped (#1036).

Copies the consumer K loops of ``W4A16MixedTrellisWSKernel`` (``mixed_trellis_ws.py``): ``_ws_kloop`` /
``_ws_kloop_step_fitq`` (A16: per K16 step one ``ldmatrix.x4`` per occupied M16 block, the warp's two N16 tiles
decoded and multiplied into the step's K chain, ``q % 4 // 2``) and ``_ws_kloop_a8`` (INT8: per K32 step one
``ldmatrix.x4`` per M16, two K16 tiles per N16 decoded to INT8, ``m16n8k32`` into magic-initialised block sums,
one rescale per K128 block). Tile: 64 route rows x 256 columns, 8 consumer warps of 32 columns; the activation slot
keeps the kernel's 256-byte rows and swizzle, the weight slot the kernel's [k16][N16 x 16] layout.

Not copied: the producer warpgroup, mbarrier rings and bulk copies. Here all 8 warps stage the next K128 block with
``cp.async`` while they compute the current one (two stages), so loads stay off the critical path as in the kernel
and every variant pays the same staging cost.

Variants: A16 ``mc``, ``c_i`` (``ld.shared.v2`` A fragments, staging swizzle keyed by ``f(row)``, see
:mod:`.routed`), ``c_ii`` (``ldmatrix`` of k-permuted activations), ``a``; INT8 ``mc`` (activations pre-permuted, as
today), ``c`` (natural activations, step words are the B registers), ``a``.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    f16_mma_m16n8k16_f32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_v2_f32,
    st_global_v4_f32,
    u32_as_f32,
)
from b12x.moe._shared.kernels.w4a16.ws_a8 import A8_MAGIC_BITS, a8_rescale, imma_m16n8k32_s8

from . import frag
from .routed import frag_variant, swizzle_ci

PREFILL_VARIANTS = ("mc", "c_i", "c_ii", "a")
A8_VARIANTS = ("mc", "c", "a")


class Prefill:
    THREADS = 256
    TILE_M = 64
    TILE_N = 256
    A_SLOT = 64 * 256

    def __init__(self, kind: str, variant: str, active: int, a8: bool):
        if kind not in ("fq3", "fq4", "fq6"):
            raise ValueError("routed prefill runs fq3, fq4 and fq6")
        self.kind, self.variant, self.active, self.a8 = kind, variant, active, a8
        self.fv = frag_variant(variant)
        self.tile_bytes = frag.tile_bytes(kind)
        self.b_slot = 8 * 16 * self.tile_bytes
        self.stage_bytes = self.A_SLOT + self.b_slot
        self.smem_words = 2 * self.stage_bytes // 4

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {"s": cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 128]}
        return cute.struct(Storage)

    def _fetch(self, st: Int32, wbase: Int64, abase: Int64, kb: Int32, nt: Int32, nt16: Int32, a_row_bytes: Int32,
               tid: Int32):
        cpr = self.tile_bytes  # 16-byte chunks per k16 row of 16 tiles
        for j in range(8 * cpr // self.THREADS):
            i = tid + Int32(j * self.THREADS)
            r = i // Int32(cpr)
            o = i - r * Int32(cpr)
            g = wbase + (((kb * Int32(8) + r) * nt16 + nt * Int32(16)).to(Int64) * Int64(self.tile_bytes)
                         + (o * Int32(16)).to(Int64))
            cp_async4_shared_global(st + Int32(self.A_SLOT) + r * Int32(16 * self.tile_bytes) + o * Int32(16), g)
        for j in range(self.active * 16 * 16 // self.THREADS):
            i = tid + Int32(j * self.THREADS)
            row = i >> Int32(4)
            ch = i & Int32(15)
            if (self.a8):
                # INT8 rows: 128 data bytes (swizzled chunks) + the row scale at byte 128, in a 256-byte slot.
                pos = cutlass.select_(ch < Int32(8), (ch ^ row) & Int32(7), ch)
                ga = abase + (row * a_row_bytes).to(Int64) + (kb * Int32(256) + ch * Int32(16)).to(Int64)
            else:
                key = swizzle_ci(row & Int32(7)) if (self.variant == "c_i") else row & Int32(7)
                pos = (ch & Int32(8)) | ((ch & Int32(7)) ^ key)
                ga = abase + (row * a_row_bytes).to(Int64) + (kb * Int32(256) + ch * Int32(16)).to(Int64)
            cp_async4_shared_global(st + row * Int32(256) + pos * Int32(16), ga)

    def _tile_words(self, tb: Int32, offs, widths):
        words = []
        for off, wd in zip(offs, widths):
            if (wd == 2):
                w0, w1 = ld_shared_v2_u32(tb + off)
                words += [w0, w1]
            else:
                words.append(ld_shared_u32(tb + off))
        return words

    @cute.kernel
    def kernel(self, weights: cute.Tensor, srow: cute.Tensor, act: cute.Tensor, out: cute.Tensor,
               n: Int32, k: Int32, rows_e: Int32, bpe: Int32):
        tid, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        tid = Int32(tid)
        lane, cw = tid & Int32(31), tid >> Int32(5)
        nt16 = n >> Int32(4)
        n_tiles = n >> Int32(8)
        blk = tile // n_tiles
        nt = tile - blk * n_tiles
        e = blk // bpe
        rb = blk - e * bpe
        rows_pad = bpe * Int32(64)
        k_blocks = k >> Int32(7)
        active = self.active

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        sbase = shared_ptr_to_u32(storage.s.data_ptr())

        tiles_e = (k >> Int32(4)).to(Int64) * nt16.to(Int64)
        wbase = weights.iterator.toint() + e.to(Int64) * tiles_e * Int64(self.tile_bytes)
        a_row_bytes = k * Int32(2)  # A16: K halves; INT8: K/128 slots of 256 bytes
        abase = act.iterator.toint() + ((e * rows_pad + rb * Int32(64)).to(Int64) * a_row_bytes.to(Int64))

        offs = [o for o, _ in frag.lane_word_offsets(self.fv, self.kind, lane)]
        widths = frag.lane_word_widths(self.fv, self.kind)
        consts = frag.lane_consts(self.fv, self.kind, lane)
        g, c = lane >> Int32(2), lane & Int32(3)
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        key_g = swizzle_ci(g)

        n_acc = (1 if self.a8 else 2) * active * 2 * 2 * 4
        acc = cute.make_rmem_tensor((n_acc,), Float32)
        acc.fill(Float32(0.0))
        iacc = cute.make_rmem_tensor((active * 2 * 2 * 4,), Uint32)

        self._fetch(sbase, wbase, abase, Int32(0), nt, nt16, a_row_bytes, tid)
        cute.arch.cp_async_commit_group()
        kb = Int32(0)
        while kb < k_blocks:
            if kb + Int32(1) < k_blocks:
                self._fetch(sbase + ((kb + Int32(1)) & Int32(1)) * Int32(self.stage_bytes), wbase, abase,
                            kb + Int32(1), nt, nt16, a_row_bytes, tid)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()
            st = sbase + (kb & Int32(1)) * Int32(self.stage_bytes)
            bst = st + Int32(self.A_SLOT)
            if cutlass.const_expr(self.a8):
                self._block_a8(st, bst, lane, cw, offs, widths, consts, acc, iacc)
            else:
                self._block_a16(st, bst, lane, cw, g, c, lrow, lchunk, key_g, offs, widths, consts, acc)
            cute.arch.sync_threads()
            kb += Int32(1)
        cute.arch.cp_async_wait_group(0)

        # Epilogue: chains summed, row factor per column, FP32 rows of the tile.
        o_base = out.iterator.toint() + (e * rows_pad + rb * Int32(64)).to(Int64) * n.to(Int64) * Int64(4)
        s_base = srow.iterator.toint() + e.to(Int64) * n.to(Int64) * Int64(4)
        for mb in cutlass.range_constexpr(active):
            r0 = Int32(16 * mb) + g
            for jj in cutlass.range_constexpr(2):
                n0 = nt * Int32(256) + cw * Int32(32) + Int32(jj * 16)
                v = []
                for h in cutlass.range_constexpr(2):
                    o = ((mb * 2 + jj) * 2 + h) * 4
                    if cutlass.const_expr(self.a8):
                        v.append([acc[o + i] for i in range(4)])
                    else:
                        o1 = (((active + mb) * 2 + jj) * 2 + h) * 4
                        v.append([acc[o + i] + acc[o1 + i] for i in range(4)])
                if cutlass.const_expr(self.fv == "c"):
                    col = n0 + c * Int32(4)
                    s0, s1, s2, s3 = ld_global_nc_v4_u32(s_base + col.to(Int64) * Int64(4))
                    f = [u32_as_f32(x) for x in (s0, s1, s2, s3)]
                    a0 = o_base + (r0 * n + col).to(Int64) * Int64(4)
                    st_global_v4_f32(a0, v[0][0] * f[0], v[1][0] * f[1], v[0][1] * f[2], v[1][1] * f[3])
                    st_global_v4_f32(a0 + (Int32(8) * n).to(Int64) * Int64(4), v[0][2] * f[0], v[1][2] * f[1],
                                     v[0][3] * f[2], v[1][3] * f[3])
                else:
                    for h in cutlass.range_constexpr(2):
                        col = n0 + Int32(8 * h) + c * Int32(2)
                        s0, s1 = ld_global_nc_v2_u32(s_base + col.to(Int64) * Int64(4))
                        sa, sb = u32_as_f32(s0), u32_as_f32(s1)
                        a0 = o_base + (r0 * n + col).to(Int64) * Int64(4)
                        st_global_v2_f32(a0, v[h][0] * sa, v[h][1] * sb)
                        st_global_v2_f32(a0 + (Int32(8) * n).to(Int64) * Int64(4), v[h][2] * sa, v[h][3] * sb)

    def _block_a16(self, st, bst, lane, cw, g, c, lrow, lchunk, key_g, offs, widths, consts, acc):
        active = self.active
        for q in range(8):
            chain = (q % 4) // 2
            a_regs = []
            for mb in range(active):
                if (self.variant == "c_i"):
                    ch = Int32(2 * q) + (c >> Int32(1))
                    pos = (ch & Int32(8)) | ((ch & Int32(7)) ^ key_g)
                    base = st + (Int32(16 * mb) + g) * Int32(256) + pos * Int32(16) + (c & Int32(1)) * Int32(8)
                    a0, a2 = ld_shared_v2_u32(base)
                    a1, a3 = ld_shared_v2_u32(base + Int32(8 * 256))
                    a_regs.append((a0, a1, a2, a3))
                else:
                    ch = Int32(2 * q) + lchunk
                    pos = (ch & Int32(8)) | ((ch & Int32(7)) ^ (lrow & Int32(7)))
                    a_regs.append(ldmatrix_m8n8x4_b16(st + (Int32(16 * mb) + lrow) * Int32(256) + pos * Int32(16)))
            for jj in range(2):
                tb = bst + Int32(q * 16 * self.tile_bytes) + (cw * Int32(2) + Int32(jj)) * Int32(self.tile_bytes)
                words = self._tile_words(tb, offs, widths)
                b = frag.lane_fragments(self.fv, self.kind, words, consts, "f16")
                for mb in range(active):
                    for h in range(2):
                        o = (((chain * active + mb) * 2 + jj) * 2 + h) * 4
                        d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                            acc[o], acc[o + 1], acc[o + 2], acc[o + 3],
                            a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3], b[2 * h], b[2 * h + 1])
                        acc[o], acc[o + 1], acc[o + 2], acc[o + 3] = d0, d1, d2, d3

    def _block_a8(self, st, bst, lane, cw, offs, widths, consts, acc, iacc):
        active = self.active
        lrow = (lane & Int32(7)) | (((lane >> Int32(3)) & Int32(1)) << Int32(3))
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)
        for ks in range(4):
            a_regs = []
            for mb in range(active):
                row = Int32(16 * mb) + lrow
                ch = Int32(2 * ks) + lchunk
                pos = (ch ^ row) & Int32(7)
                a_regs.append(ldmatrix_m8n8x4_b16(st + row * Int32(256) + pos * Int32(16)))
            for jj in range(2):
                t_off = (cw * Int32(2) + Int32(jj)) * Int32(self.tile_bytes)
                w0 = self._tile_words(bst + Int32(2 * ks * 16 * self.tile_bytes) + t_off, offs, widths)
                q0 = frag.lane_fragments(self.fv, self.kind, w0, consts, "s8")
                w1 = self._tile_words(bst + Int32((2 * ks + 1) * 16 * self.tile_bytes) + t_off, offs, widths)
                q1 = frag.lane_fragments(self.fv, self.kind, w1, consts, "s8")
                for mb in range(active):
                    for h in range(2):
                        o = ((mb * 2 + jj) * 2 + h) * 4
                        if (ks == 0):
                            c0 = c1 = c2 = c3 = magic
                        else:
                            c0, c1, c2, c3 = iacc[o], iacc[o + 1], iacc[o + 2], iacc[o + 3]
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            c0, c1, c2, c3, a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                            q0[h], q1[h])
                        iacc[o], iacc[o + 1], iacc[o + 2], iacc[o + 3] = d0, d1, d2, d3
        for mb in range(active):
            r0 = Int32(16 * mb) + (lane >> Int32(2))
            s0 = ld_shared_f32(st + r0 * Int32(256) + Int32(128))
            s1 = ld_shared_f32(st + (r0 + Int32(8)) * Int32(256) + Int32(128))
            for jj in range(2):
                for h in range(2):
                    o = ((mb * 2 + jj) * 2 + h) * 4
                    acc[o] = a8_rescale(acc[o], iacc[o], s0)
                    acc[o + 1] = a8_rescale(acc[o + 1], iacc[o + 1], s0)
                    acc[o + 2] = a8_rescale(acc[o + 2], iacc[o + 2], s1)
                    acc[o + 3] = a8_rescale(acc[o + 3], iacc[o + 3], s1)

    @cute.jit
    def run(self, weights: cute.Tensor, srow: cute.Tensor, act: cute.Tensor, out: cute.Tensor,
            n: Int32, k: Int32, rows_e: Int32, bpe: Int32, experts: Int32, stream: cuda.CUstream):
        self.kernel(weights, srow, act, out, n, k, rows_e, bpe).launch(
            grid=(experts * bpe * (n >> Int32(8)), 1, 1), block=(self.THREADS, 1, 1), stream=stream)
