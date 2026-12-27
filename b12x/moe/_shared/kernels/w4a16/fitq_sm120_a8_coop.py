"""SM120 3-CTA/SM (12-compute-warp/SM) cooperative-A8 FITQ Q FC2 kernel.

Breaks the 1-CTA/SM 2-consumer-warp/subcore latency wall on SM120 (RTX PRO 6000 /
RTX 5090, 128 MiB L2, 65536 regs/SM) for ``block_m == 64, tile_n == 128``:
- ``1M x 4N`` (4 warps = 128 threads/CTA, ``mb_per_warp == 4``, 1x Q weight decode)
  at **3 resident CTAs/SM** (12 compute warps/SM = 3 active warps/subcore, zero
  warp-specialization producer tax, ``reg <= 168, stack == 0, local == 0``).
- Overlaid half-block (32-row) FP32 epilogue on the ``(A + B)`` cp.async staging ring
  with ``has_hi`` half-block skipping (skips upper 32 rows on half-full blocks).
- ``mb``-pipelined IMMA-overlapped 4-wide ``_a8_rescale_x4`` at ``ks == 3``.
- Exact 64-bit (``Int64``) pool-scaled global addressing.
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ldmatrix_m8n8x4_b16,
    st_shared_i32,
    u32_as_f32,
)

from .fitq2_routed import (
    fitq2_is_k8,
    fitq2_k8_lane_consts,
    fitq2_k8_lane_offsets,
    fitq2_k8_to_s8x4x2,
    fitq2_n64_major_ws_smem_tile_offset,
)
from .fitq_ws_a8 import (
    _cp_async8_zfill,
    _cp_async16_zfill,
    _f32_as_u32,
    _fabs_f32,
    _tok_exp_to_int_scales,
)
from .mixed_trellis_k4 import _cp_async4_l2hint
from .mixed_trellis_ws import (
    _atom_add_relaxed_gpu,
)
from .ws_a8 import (
    A8_MAGIC_BITS,
    imma_m16n8k32_s8,
)


def compute_coop_fc2_a8_layout(
    *,
    block_m: int,
    tile_n: int,
    max_bits: int,
    max_shared_mem: int,
) -> dict[str, int] | None:
    """Compute static SMEM and thread geometry for 3-CTA/SM cooperative-A8 FC2."""
    if block_m != 64 or tile_n != 128:
        return None
    eff_m = 64
    m_warps = 1
    n_warps = 4
    warps = 4
    threads = 128
    mb_per_warp = 4
    ctas_per_sm = 3

    cta_budget = min(
        int(max_shared_mem),
        (int(max_shared_mem) + 1024) // ctas_per_sm - 1024,
    )
    a_slot = eff_m * 136  # 64 * 128B swizzled INT8 + 64 * 8B (a_sc, int32_rowsum)
    b_slot = 8 * (tile_n // 16) * 32 * max_bits  # 8 K16 rows (= K128)
    stage_bytes = a_slot + b_slot
    # Header (16 ints = 64B) + routes + wt + emax + zr (4 * eff_m ints).
    meta_bytes = 4 * (16 + 4 * eff_m)
    ep_row_bytes = tile_n * 4 + 32  # +32B -> 0 bank conflicts on STS.64 & LDS.128

    stages = 0
    for cand in (4, 3, 2):
        ring_b = cand * stage_bytes
        tot = ((ring_b + meta_bytes + 127) // 128) * 128
        if tot <= cta_budget:
            stages = cand
            break
    if stages < 2:
        return None
    ring_bytes = stages * stage_bytes
    ep_rows = eff_m if (eff_m * ep_row_bytes <= ring_bytes) else (eff_m // 2)
    if ep_rows * ep_row_bytes > ring_bytes:
        ring_bytes = ep_rows * ep_row_bytes
    meta_off = ((ring_bytes + 127) // 128) * 128
    total_bytes = ((meta_off + meta_bytes + 127) // 128) * 128
    if total_bytes > cta_budget:
        return None

    return {
        "eff_m": eff_m,
        "tile_n": tile_n,
        "n16": tile_n // 16,
        "m_warps": m_warps,
        "n_warps": n_warps,
        "warps": warps,
        "threads": threads,
        "mb_per_warp": mb_per_warp,
        "ctas_per_sm": ctas_per_sm,
        "stages": stages,
        "a_slot": a_slot,
        "b_slot": b_slot,
        "stage_bytes": stage_bytes,
        "ring_bytes": ring_bytes,
        "ep_row_bytes": ep_row_bytes,
        "ep_rows": ep_rows,
        "meta_off": meta_off,
        "smem_bytes": total_bytes,
        "shared_words": (total_bytes + 3) // 4,
    }


class CoopSM120A8Mixin:
    """Mixin adding the 3-CTA/SM (12-compute-warp/SM) cooperative-A8 FC2 kernel."""

    @cute.jit
    def _coop_fc2_issue_ab_stage(
        self,
        bits: cutlass.Constexpr,
        eff_m: cutlass.Constexpr,
        threads: cutlass.Constexpr,
        tile_n: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        a_slot_b: cutlass.Constexpr,
        stage_base: Int32,
        kb: Int32,
        tid: Int32,
        a_src: cute.Tensor,
        routes_smem: Int32,
        b_row0: Int64,
        b_k16_stride_c: cutlass.Constexpr,
        evict_b: Int32,
    ):
        """Issue one K128 slab of A (INT8 + meta) and B (Q K2/K3) via cp.async."""
        a_src_base = get_ptr_as_int64(a_src, Int64(0))
        a_row_stride_i32 = Int32((k_size + k_size // 16 + 15) & ~15)
        c = tid & Int32(7)
        kb_a_off_i32 = kb * Int32(128) + c * Int32(16)
        a_iters = (eff_m * 8) // threads
        r_step = threads // 8
        for ai in cutlass.range_constexpr(a_iters):
            r_a = (tid >> Int32(3)) + Int32(r_step * ai)
            rid_a = ld_shared_i32_relaxed(routes_smem + r_a * Int32(4))
            ok_a = (rid_a >= Int32(0)).to(Int32)
            safe_ra = cutlass.select_(ok_a != Int32(0), rid_a, Int32(0))
            a_off_i64 = Int64(safe_ra) * Int64(a_row_stride_i32) + Int64(kb_a_off_i32)
            _cp_async16_zfill(
                stage_base + r_a * Int32(128) + ((c ^ r_a) & Int32(7)) * Int32(16),
                a_src_base + a_off_i64,
                ok_a * Int32(16),
            )

        if tid < Int32(eff_m):
            a_meta_row = ld_shared_i32_relaxed(routes_smem + tid * Int32(4))
            ok_m = (a_meta_row >= Int32(0)).to(Int32)
            safe_rm = cutlass.select_(ok_m != Int32(0), a_meta_row, Int32(0))
            meta_off_i64 = (
                Int64(safe_rm) * Int64(a_row_stride_i32)
                + Int64(Int32(k_size) + kb * Int32(8))
            )
            _cp_async8_zfill(
                stage_base + Int32(eff_m * 128) + tid * Int32(8),
                a_src_base + meta_off_i64,
                ok_m * Int32(8),
            )

        b_row_chunks = ((tile_n // 16) * 32 * bits) // 16
        b_chunks_per_slab = 8 * b_row_chunks
        if cutlass.const_expr(self.fitq_n64_major):
            b_slab_base = b_row0 + Int64(kb) * Int64(8 * 4 * 32 * bits)
            chunks_per_grp_slab = 64 * bits
            ng_stride_bytes = (k_size // 16) * 4 * (32 * bits)
        else:
            b_slab_base = b_row0 + Int64(kb) * Int64(8 * b_k16_stride_c)
        b_passes = (b_chunks_per_slab + threads - 1) // threads
        for pi in cutlass.range_constexpr(b_passes):
            idx = tid + Int32(pi * threads)
            if cutlass.const_expr((pi + 1) * threads <= b_chunks_per_slab) or idx < Int32(b_chunks_per_slab):
                if cutlass.const_expr(self.fitq_n64_major):
                    if cutlass.const_expr((chunks_per_grp_slab & (chunks_per_grp_slab - 1)) == 0):
                        gsh = int(math.log2(chunks_per_grp_slab))
                        grp_i = idx >> Int32(gsh)
                        ig_i = idx & Int32(chunks_per_grp_slab - 1)
                    else:
                        grp_i = idx // Int32(chunks_per_grp_slab)
                        ig_i = idx - grp_i * Int32(chunks_per_grp_slab)
                    b_off_i = Int64(grp_i) * Int64(ng_stride_bytes) + Int64(ig_i * 16)
                else:
                    if cutlass.const_expr((b_row_chunks & (b_row_chunks - 1)) == 0):
                        sh = int(math.log2(b_row_chunks))
                        k16_i = idx >> Int32(sh)
                        c_i = idx & Int32(b_row_chunks - 1)
                    else:
                        k16_i = idx // Int32(b_row_chunks)
                        c_i = idx - k16_i * Int32(b_row_chunks)
                    b_off_i = Int64(k16_i * Int32(b_k16_stride_c) + c_i * Int32(16))
                b_dst_i = stage_base + Int32(a_slot_b) + idx * Int32(16)
                if evict_b != Int32(0):
                    b_policy = create_l2_evict_first_policy()
                    _cp_async4_l2hint(b_dst_i, b_slab_base + b_off_i, b_policy)
                else:
                    cp_async4_shared_global(b_dst_i, b_slab_base + b_off_i)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _coop_fc2_fold_metadata(
        self, wt_smem_p: Int32, emax_smem_p: Int32, tid: Int32,
        wt_bits: Uint32, em_bits: Uint32, accum_shift: Int32,
    ):
        wt_f = u32_as_f32(wt_bits)
        s0_p, _s1_p, q0_p, q1_p = _tok_exp_to_int_scales(em_bits, accum_shift)
        if (
            cutlass.const_expr(self.ws_accum_bits == 32)
            and em_bits != Uint32(0)
            and wt_f != Float32(0.0)
            and q1_p == Int32(0)
            and (q0_p <= Int32(0) or _fabs_f32(wt_f) <= Float32(1.0))
        ):
            st_shared_i32(wt_smem_p + tid * Int32(4), Int32(_f32_as_u32(wt_f * s0_p)))
            st_shared_i32(emax_smem_p + tid * Int32(4), Int32(-2147483648))
        else:
            st_shared_i32(wt_smem_p + tid * Int32(4), Int32(wt_bits))
            st_shared_i32(emax_smem_p + tid * Int32(4), Int32(em_bits))

    @cute.jit
    def _coop_fc2_kloop_q_a8(
        self,
        bits: cutlass.Constexpr,
        lay: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        facc,
        iacc,
        base: Int32,
        tid: Int32,
        w_n: Int32,
        lane: Int32,
        a_src: cute.Tensor,
        b_row0: Int64,
        warp_has_rows: Int32,
        accum_shift: Int32,
    ):
        """Pipelined 3-CTA/SM cooperative-A8 FC2 K-loop (zero mbarriers, reg=167, STACK=0)."""
        from .fitq_ws_a8_sm120 import _a8_rescale_x4

        eff_m = lay["eff_m"]
        tile_n = lay["tile_n"]
        n16 = lay["n16"]
        threads = lay["threads"]
        mb_per_warp = lay["mb_per_warp"]
        stages = lay["stages"]
        a_slot_b = lay["a_slot"]
        stage_bytes = lay["stage_bytes"]
        meta_off = lay["meta_off"]
        b_k16_stride_c = (n_total // 16) * (8 * bits) * 4

        kind = self.ws_q_kinds[self.ws_bits.index(bits)]
        if cutlass.const_expr(not isinstance(kind, str) or not fitq2_is_k8(kind)):
            raise ValueError(
                f"SM120 cooperative A8 FC2 requires a k8 FITQ 2.0 tier, got {kind!r} (bits={bits})"
            )
        tile_bytes = 32 * bits
        b_row_bytes = (4 if self.fitq_n64_major else n16) * tile_bytes
        n_kblocks = k_size // 128

        r_smem = base + Int32(meta_off + 64)
        pref = min(stages - 1, n_kblocks)
        for p in cutlass.range_constexpr(pref):
            ev_p = ld_shared_i32_relaxed(base + Int32(meta_off + 32))
            self._coop_fc2_issue_ab_stage(
                bits, eff_m, threads, tile_n, k_size, a_slot_b,
                base + Int32(p * stage_bytes), Int32(p), tid,
                a_src, r_smem, b_row0, b_k16_stride_c, ev_p,
            )

        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)
        c_off, f_off = fitq2_k8_lane_offsets(lane, kind)
        qc = fitq2_k8_lane_consts(lane, kind, lean=mb_per_warp >= 4)
        if cutlass.const_expr(self.fitq_n64_major):
            t_off0 = fitq2_n64_major_ws_smem_tile_offset(
                w_n * Int32(2), tile_bytes, slab_k16s=8
            )
        else:
            t_off0 = (w_n * Int32(2)) * Int32(tile_bytes)


        if cutlass.const_expr(pref >= 3):
            cute.arch.cp_async_wait_group(2)
        elif cutlass.const_expr(pref >= 2):
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)
        if cutlass.const_expr(self.ws_gather_routes):
            # Each lane owns its original two copies until the CTA barrier.
            if tid < Int32(eff_m):
                wt_smem_p = r_smem + Int32(eff_m * 4)
                emax_smem_p = wt_smem_p + Int32(eff_m * 4)
                self._coop_fc2_fold_metadata(
                    wt_smem_p, emax_smem_p, tid,
                    ld_shared_u32(wt_smem_p + tid * Int32(4)),
                    ld_shared_u32(emax_smem_p + tid * Int32(4)), accum_shift,
                )
        cute.arch.sync_threads()

        for kb in cutlass.range(n_kblocks, unroll=1):
            nxt_kb = kb + Int32(pref)
            if nxt_kb < Int32(n_kblocks):
                wr_st = nxt_kb % Int32(stages)
                ev_k = ld_shared_i32_relaxed(base + Int32(meta_off + 32))
                self._coop_fc2_issue_ab_stage(
                    bits, eff_m, threads, tile_n, k_size, a_slot_b,
                    base + wr_st * Int32(stage_bytes), nxt_kb, tid,
                    a_src, r_smem, b_row0, b_k16_stride_c, ev_k,
                )

            if warp_has_rows != Int32(0):
                rd_st = kb % Int32(stages)
                a_base = base + rd_st * Int32(stage_bytes)
                b_base = a_base + Int32(a_slot_b)

                c00, c01, f00, f01, c10, c11, f10, f11 = self._ws_load_fitq_pair(
                    kind, b_base, b_base + Int32(b_row_bytes), t_off0, c_off, f_off
                )
                has_hi = ld_shared_i32_relaxed(base + Int32(meta_off + 40))
                for ks in cutlass.range_constexpr(4):
                    ra0 = b_base + Int32((2 * ks) * b_row_bytes)
                    ra1 = ra0 + Int32(b_row_bytes)
                    b0_0, b1_0 = fitq2_k8_to_s8x4x2(c00, c01, f00, f01, qc, kind)
                    b0_1, b1_1 = fitq2_k8_to_s8x4x2(c10, c11, f10, f11, qc, kind)
                    t_off1 = t_off0 + Int32(tile_bytes)
                    c00, c01, f00, f01, c10, c11, f10, f11 = self._ws_load_fitq_pair(
                        kind, ra0, ra1, t_off1, c_off, f_off
                    )
                    c0_0, c1_0 = fitq2_k8_to_s8x4x2(c00, c01, f00, f01, qc, kind)
                    c0_1, c1_1 = fitq2_k8_to_s8x4x2(c10, c11, f10, f11, qc, kind)
                    if cutlass.const_expr(ks == 3):
                        meta_base = a_base + Int32(eff_m * 128)
                        prev_s0 = Float32(0.0)
                        prev_s1 = Float32(0.0)
                        for mb in cutlass.range_constexpr(mb_per_warp):
                            if cutlass.const_expr(mb < 2) or has_hi != Int32(0):
                                r0_s = Int32(16 * mb) + (lane >> Int32(2))
                                s0_cur = u32_as_f32(ld_shared_u32(meta_base + r0_s * Int32(8)))
                                s1_cur = u32_as_f32(ld_shared_u32(meta_base + (r0_s + Int32(8)) * Int32(8)))
                                row = Int32(16 * mb) + lrow
                                c_k = Int32(6) + lchunk
                                pos = (c_k ^ row) & Int32(7)
                                ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
                                    a_base + row * Int32(128) + pos * Int32(16)
                                )
                                for jj in cutlass.range_constexpr(2):
                                    for h in cutlass.range_constexpr(2):
                                        o = ((mb * 2 + jj) * 2 + h) * 4
                                        ic0, ic1, ic2, ic3 = (
                                            iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                                        )
                                        if cutlass.const_expr(jj == 0):
                                            bw0 = b0_0 if cutlass.const_expr(h == 0) else b1_0
                                            bw1 = b0_1 if cutlass.const_expr(h == 0) else b1_1
                                        else:
                                            bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                                            bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                                            ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, bw0, bw1,
                                        )
                                        iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = (
                                            d0, d1, d2, d3
                                        )
                                if cutlass.const_expr(mb > 0):
                                    mb_p = mb - 1
                                    for jj in cutlass.range_constexpr(2):
                                        for h in cutlass.range_constexpr(2):
                                            o_i = ((mb_p * 2 + jj) * 2 + h) * 4
                                            (
                                                facc[o_i][0],
                                                facc[o_i + 1][0],
                                                facc[o_i + 2][0],
                                                facc[o_i + 3][0],
                                            ) = _a8_rescale_x4(
                                                facc[o_i][0], facc[o_i + 1][0], facc[o_i + 2][0], facc[o_i + 3][0],
                                                iacc[o_i][0], iacc[o_i + 1][0], iacc[o_i + 2][0], iacc[o_i + 3][0],
                                                prev_s0, prev_s1,
                                            )
                                prev_s0 = s0_cur
                                prev_s1 = s1_cur
                        if has_hi != Int32(0):
                            for jj in cutlass.range_constexpr(2):
                                for h in cutlass.range_constexpr(2):
                                    o_i = ((3 * 2 + jj) * 2 + h) * 4
                                    (
                                        facc[o_i][0],
                                        facc[o_i + 1][0],
                                        facc[o_i + 2][0],
                                        facc[o_i + 3][0],
                                    ) = _a8_rescale_x4(
                                        facc[o_i][0], facc[o_i + 1][0], facc[o_i + 2][0], facc[o_i + 3][0],
                                        iacc[o_i][0], iacc[o_i + 1][0], iacc[o_i + 2][0], iacc[o_i + 3][0],
                                        prev_s0, prev_s1,
                                    )
                        else:
                            for jj in cutlass.range_constexpr(2):
                                for h in cutlass.range_constexpr(2):
                                    o_i = ((1 * 2 + jj) * 2 + h) * 4
                                    (
                                        facc[o_i][0],
                                        facc[o_i + 1][0],
                                        facc[o_i + 2][0],
                                        facc[o_i + 3][0],
                                    ) = _a8_rescale_x4(
                                        facc[o_i][0], facc[o_i + 1][0], facc[o_i + 2][0], facc[o_i + 3][0],
                                        iacc[o_i][0], iacc[o_i + 1][0], iacc[o_i + 2][0], iacc[o_i + 3][0],
                                        prev_s0, prev_s1,
                                    )
                    else:
                        for mb in cutlass.range_constexpr(mb_per_warp):
                            if cutlass.const_expr(mb < 2) or has_hi != Int32(0):
                                row = Int32(16 * mb) + lrow
                                c_k = Int32(2 * ks) + lchunk
                                pos = (c_k ^ row) & Int32(7)
                                ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
                                    a_base + row * Int32(128) + pos * Int32(16)
                                )
                                for jj in cutlass.range_constexpr(2):
                                    for h in cutlass.range_constexpr(2):
                                        o = ((mb * 2 + jj) * 2 + h) * 4
                                        if cutlass.const_expr(ks == 0):
                                            ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                                        else:
                                            ic0, ic1, ic2, ic3 = (
                                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                                            )
                                        if cutlass.const_expr(jj == 0):
                                            bw0 = b0_0 if cutlass.const_expr(h == 0) else b1_0
                                            bw1 = b0_1 if cutlass.const_expr(h == 0) else b1_1
                                        else:
                                            bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                                            bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                                            ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, bw0, bw1,
                                        )
                                        iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = (
                                            d0, d1, d2, d3
                                        )
                        nra0 = b_base + Int32((2 * (ks + 1)) * b_row_bytes)
                        c00, c01, f00, f01, c10, c11, f10, f11 = self._ws_load_fitq_pair(
                            kind, nra0, nra0 + Int32(b_row_bytes), t_off0, c_off, f_off
                        )

            rem_next = Int32(n_kblocks - 2) - kb
            if rem_next >= Int32(0):
                if rem_next >= Int32(pref):
                    cute.arch.cp_async_wait_group(pref - 1)
                elif cutlass.const_expr(pref >= 3) and rem_next >= Int32(2):
                    cute.arch.cp_async_wait_group(2)
                elif cutlass.const_expr(pref >= 2) and rem_next >= Int32(1):
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()


    @cute.jit
    def _coop_fc2_claim_tile(
        self,
        lay: cutlass.Constexpr,
        tid: Int32,
        cta: Int32,
        grid: Int32,
        route_blocks: Int32,
        n_tiles: Int32,
        base: Int32,
        counter_addr: Int64,
        claim_idx: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
    ):
        """Claim next valid FC2 (rb, nt) tile using bidirectional dynamic claiming."""
        total_tiles = route_blocks * n_tiles
        meta_off = lay["meta_off"]
        total_exp = tier0_num_experts + tier1_num_experts
        if tid == Int32(0):
            c_rb = Int32(-1)
            c_nt = Int32(0)
            c_comb = Int32(0)
            c_dt = Int32(-1)
            c_dl = Int32(0)
            found = Int32(0)
            if cutlass.const_expr(self.ws_dynamic):
                raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                while found == Int32(0):
                    if raw_k >= total_tiles:
                        found = Int32(1)
                    else:
                        raw_rb = raw_k // n_tiles
                        nt_try = raw_k - raw_rb * n_tiles
                        half_rb = raw_rb >> Int32(1)
                        rb_try = cutlass.select_(
                            (raw_rb & Int32(1)) == Int32(0),
                            half_rb,
                            route_blocks - Int32(1) - half_rb,
                        )
                        comb = block_expert_ids[rb_try].to(Int32)
                        dt, dl = self._ws_proj_tier(
                            comb, Int32(2), tier0_fc2_experts, tier1_fc2_experts,
                            descriptor_map, total_exp,
                        )
                        if dt >= Int32(0):
                            c_rb, c_nt, c_comb, c_dt, c_dl = rb_try, nt_try, comb, dt, dl
                            found = Int32(1)
                        else:
                            raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
            else:
                k_cur = claim_idx
                while found == Int32(0):
                    raw_k = cta + k_cur * grid
                    k_cur += Int32(1)
                    if raw_k >= total_tiles:
                        found = Int32(1)
                    else:
                        rb_try = raw_k // n_tiles
                        nt_try = raw_k - rb_try * n_tiles
                        comb = block_expert_ids[rb_try].to(Int32)
                        dt, dl = self._ws_proj_tier(
                            comb, Int32(2), tier0_fc2_experts, tier1_fc2_experts,
                            descriptor_map, total_exp,
                        )
                        if dt >= Int32(0):
                            c_rb, c_nt, c_comb, c_dt, c_dl = rb_try, nt_try, comb, dt, dl
                            found = Int32(1)
                st_shared_i32(base + Int32(meta_off + 28), k_cur)
            st_shared_i32(base + Int32(meta_off + 0), c_rb)
            st_shared_i32(base + Int32(meta_off + 4), c_nt)
            st_shared_i32(base + Int32(meta_off + 8), c_comb)
            st_shared_i32(base + Int32(meta_off + 12), c_dt)
            st_shared_i32(base + Int32(meta_off + 16), c_dl)
        cute.arch.sync_threads()
        rb = ld_shared_i32_relaxed(base + Int32(meta_off + 0))
        nt = ld_shared_i32_relaxed(base + Int32(meta_off + 4))
        dt = ld_shared_i32_relaxed(base + Int32(meta_off + 12))
        dl = ld_shared_i32_relaxed(base + Int32(meta_off + 16))
        nxt_idx = (
            claim_idx
            if cutlass.const_expr(self.ws_dynamic)
            else ld_shared_i32_relaxed(base + Int32(meta_off + 28))
        )
        return nxt_idx, rb, nt, dt, dl
