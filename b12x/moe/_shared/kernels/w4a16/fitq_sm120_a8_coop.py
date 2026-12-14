"""SM120 3-CTA/SM (12-compute-warp/SM) cooperative-A8 FITQ SyAv (t2/t3) FC2 kernel.

Breaks the 1-CTA/SM 2-consumer-warp/subcore latency wall on SM120 (RTX PRO 6000 /
RTX 5090, 128 MiB L2, 65536 regs/SM) for ``block_m == 64, tile_n == 128``:
- ``1M x 4N`` (4 warps = 128 threads/CTA, ``mb_per_warp == 4``, 1x SyAv weight decode)
  at **3 resident CTAs/SM** (12 compute warps/SM = 3 active warps/subcore, zero
  warp-specialization producer tax, ``reg <= 168, stack == 0, local == 0``).
- Overlaid half-block (32-row) FP32 epilogue on the ``(A + B)`` cp.async staging ring
  with ``has_hi`` half-block skipping (skips upper 32 rows on half-full blocks).
- ``mb``-pipelined IMMA-overlapped 4-wide ``_a8_rescale_x4`` at ``ks == 3``.
- Exact ``int32`` zero point (accumulated into SMEM ``zr_smem``) and exact 64-bit
  (``Int64``) pool-scaled global addressing.
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    create_l2_evict_first_policy,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_shared_i32,
    u32_as_f32,
)
from b12x.gemm.trellis_linear._fitq import (
    FITQ_T2,
    FITQ_T3,
    fitq_q_lane_consts,
    fitq_q_lane_words,
    fitq_q_a8_zero_point,
    fitq_q_to_codes,
    fitq_syav_lane_keys,
    fitq_syav_lane_layout,
    fitq_syav_windows,
    fitq_syav_windows_to_s8x4x2_pair,
)

from .fitq_ws_a8 import (
    _RS_H128,
    FITQ_WS_A8_SYAV_ZERO_POINT,
    _cp_async8_zfill,
    _cp_async16_zfill,
    _f32_as_u32,
    _fabs_f32,
    _had128_quad_unscaled_branchless,
    _s32_bits_to_f32_rn,
    _tok_exp_to_int_scales,
    _warp_all_i32,
)
from .kernel import _lane_bit_sign_f32
from .mixed_trellis_k4 import _cp_async4_l2hint
from .mixed_trellis_ws import (
    _cp_async_u32_pred,
    _atom_add_acq_rel_gpu,
    _atom_add_relaxed_gpu,
    _st_relaxed_gpu_u32,
)
from .ws_a8 import (
    A8_MAGIC_BITS,
    imma_m16n8k32_s8,
    st_shared_v2_u32_a8,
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


class CoopSM120SyAvA8Mixin:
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
        """Issue one K128 slab of A (INT8 + meta) and B (SyAv K2/K3) via cp.async."""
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
        b_slab_base = b_row0 + Int64(kb) * Int64(8 * b_k16_stride_c)
        b_passes = (b_chunks_per_slab + threads - 1) // threads
        for pi in cutlass.range_constexpr(b_passes):
            idx = tid + Int32(pi * threads)
            if cutlass.const_expr((pi + 1) * threads <= b_chunks_per_slab) or idx < Int32(b_chunks_per_slab):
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
    def _coop_fc2_kloop_syav_a8(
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
        from .fitq_ws_a8_syav_sm120 import _a8_rescale_x4, _q_iacc_start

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

        is_q = self.ws_q
        if cutlass.const_expr(is_q):
            kind = self.ws_q_kinds[self.ws_bits.index(bits)]
        else:
            kind = FITQ_T2 if cutlass.const_expr(bits == 2) else FITQ_T3
        tile_bytes = 32 * bits
        b_row_bytes = n16 * tile_bytes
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
        if cutlass.const_expr(is_q):
            # Q codes: the code bytes are the INT8 fragments; their exact integer zero point times the
            # activation block's row sum starts each K128 block's INT32 accumulators.
            # w0_b / w1_b / w2_b hold the lane's previous-coarse / coarse / fine word offsets.
            q_zero = fitq_q_a8_zero_point(kind)[0]
            wp, wc, wf = fitq_q_lane_words(lane, kind)
            w0_b = wp * Int32(4)
            w1_b = wc * Int32(4)
            w2_b = None if wf is None else wf * Int32(4)
            cross = None
            qc = fitq_q_lane_consts(lane, kind, lean=mb_per_warp >= 4)
        else:
            w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
            w0_b = w0 * Int32(4)
            w1_b = w1 * Int32(4)
            w2_b = w2 * Int32(4)
            k0, k1 = fitq_syav_lane_keys(lane)
        t_off0 = (w_n * Int32(2)) * Int32(tile_bytes)

        zr_smem = r_smem + Int32(3 * eff_m * 4)
        if cutlass.const_expr(not is_q):
            if tid < Int32(eff_m):
                st_shared_i32(zr_smem + tid * Int32(4), Int32(0))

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
                if cutlass.const_expr(not is_q):
                    if tid < Int32(eff_m):
                        su_z, ru_z = ld_shared_v2_u32(
                            a_base + Int32(eff_m * 128) + tid * Int32(8)
                        )
                        prev_z = u32_as_f32(Uint32(ld_shared_i32_relaxed(zr_smem + tid * Int32(4))))
                        st_shared_i32(
                            zr_smem + tid * Int32(4),
                            Int32(_f32_as_u32(prev_z + _s32_bits_to_f32_rn(ru_z) * u32_as_f32(su_z))),
                        )

                if cutlass.const_expr(is_q):
                    a0, b0, c0, a1, b1, c1 = self._ws_load_q_pair(
                        b_base + t_off0, b_base + t_off0 + Int32(b_row_bytes), w0_b, w1_b, w2_b
                    )
                else:
                    a0, b0, c0, a1, b1, c1 = self._ws_load_syav_pair(
                        cross, b_base, b_base + Int32(b_row_bytes), t_off0, w0_b, w1_b, w2_b
                    )
                has_hi = ld_shared_i32_relaxed(base + Int32(meta_off + 40))
                for ks in cutlass.range_constexpr(4):
                    ra0 = b_base + Int32((2 * ks) * b_row_bytes)
                    ra1 = ra0 + Int32(b_row_bytes)
                    if cutlass.const_expr(is_q):
                        b0_0, b1_0 = fitq_q_to_codes(a0, b0, c0, qc, kind)
                        b0_1, b1_1 = fitq_q_to_codes(a1, b1, c1, qc, kind)
                        t_off1 = t_off0 + Int32(tile_bytes)
                        a0, b0, c0, a1, b1, c1 = self._ws_load_q_pair(
                            ra0 + t_off1, ra1 + t_off1, w0_b, w1_b, w2_b
                        )
                        c0_0, c1_0 = fitq_q_to_codes(a0, b0, c0, qc, kind)
                        c0_1, c1_1 = fitq_q_to_codes(a1, b1, c1, qc, kind)
                    else:
                        x0_0, x1_0 = fitq_syav_windows(a0, b0, c0, o0, o1, cross, kind)
                        x0_1, x1_1 = fitq_syav_windows(a1, b1, c1, o0, o1, cross, kind)
                        b0_0, b1_0, b0_1, b1_1 = fitq_syav_windows_to_s8x4x2_pair(
                            x0_0, x1_0, x0_1, x1_1, k0, k1
                        )
                        a0, b0, c0, a1, b1, c1 = self._ws_load_syav_pair(
                            cross, ra0, ra1, t_off0 + Int32(tile_bytes), w0_b, w1_b, w2_b
                        )
                        x0_0, x1_0 = fitq_syav_windows(a0, b0, c0, o0, o1, cross, kind)
                        x0_1, x1_1 = fitq_syav_windows(a1, b1, c1, o0, o1, cross, kind)
                        c0_0, c1_0, c0_1, c1_1 = fitq_syav_windows_to_s8x4x2_pair(
                            x0_0, x1_0, x0_1, x1_1, k0, k1
                        )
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
                                if cutlass.const_expr(ks == 0 and is_q):
                                    zrow = a_base + Int32(eff_m * 128 + 16 * mb * 8 + 4) + (
                                        lane >> Int32(2)) * Int32(8)
                                    zi0 = _q_iacc_start(zrow, q_zero)
                                    zi1 = _q_iacc_start(zrow + Int32(64), q_zero)
                                for jj in cutlass.range_constexpr(2):
                                    for h in cutlass.range_constexpr(2):
                                        o = ((mb * 2 + jj) * 2 + h) * 4
                                        if cutlass.const_expr(ks == 0 and is_q):
                                            ic0, ic1, ic2, ic3 = zi0, zi0, zi1, zi1
                                        elif cutlass.const_expr(ks == 0):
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
                        if cutlass.const_expr(is_q):
                            a0, b0, c0, a1, b1, c1 = self._ws_load_q_pair(
                                nra0 + t_off0, nra0 + t_off0 + Int32(b_row_bytes), w0_b, w1_b, w2_b
                            )
                        else:
                            a0, b0, c0, a1, b1, c1 = self._ws_load_syav_pair(
                                cross, nra0, nra0 + Int32(b_row_bytes), t_off0, w0_b, w1_b, w2_b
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

        # Fold exact SyAv zero point once per tile from zr_smem (Q codes have none).
        if cutlass.const_expr(not is_q):
            if warp_has_rows != Int32(0):
                has_hi_z = ld_shared_i32_relaxed(base + Int32(meta_off + 40))
                zp = Float32(FITQ_WS_A8_SYAV_ZERO_POINT)
                for mb in cutlass.range_constexpr(mb_per_warp):
                    if cutlass.const_expr(mb < 2) or has_hi_z != Int32(0):
                        r0_z = Int32(16 * mb) + (lane >> Int32(2))
                        z0 = u32_as_f32(Uint32(ld_shared_i32_relaxed(zr_smem + r0_z * Int32(4)))) * zp
                        z1 = (
                            u32_as_f32(
                                Uint32(ld_shared_i32_relaxed(zr_smem + (r0_z + Int32(8)) * Int32(4)))
                            )
                            * zp
                        )
                        for jj in cutlass.range_constexpr(2):
                            for h in cutlass.range_constexpr(2):
                                o = ((mb * 2 + jj) * 2 + h) * 4
                                facc[o][0] = facc[o][0] + z0
                                facc[o + 1][0] = facc[o + 1][0] + z0
                                facc[o + 2][0] = facc[o + 2][0] + z1
                                facc[o + 3][0] = facc[o + 3][0] + z1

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

    @cute.kernel
    def coop_fc2_a8_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
        accum_shift: Int32,
    ):
        from .fitq_ws_a8_syav_sm120 import _had128_quad_pair_unscaled_branchless

        lay = self._coop_fc2_layout
        eff_m = lay["eff_m"]
        tile_n = lay["tile_n"]
        n16 = lay["n16"]
        warps = lay["warps"]
        mb_per_warp = lay["mb_per_warp"]
        ep_row_bytes = lay["ep_row_bytes"]
        ep_rows = lay["ep_rows"]
        meta_off = lay["meta_off"]
        k_size = self.intermediate_size
        n_total = self.hidden_size

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid = Int32(gdim)
        lane = tid & Int32(31)
        w_n = tid >> Int32(5)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, lay["shared_words"]], 128
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(eff_m)
        n_tiles = Int32(n_total // tile_n)
        live = active_m * Int32(self.top_k)

        n_acc = mb_per_warp * 2 * 2 * 4
        iacc = [cute.make_rmem_tensor((1,), Uint32) for _ in range(n_acc)]
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]

        n16_total_i64 = Int64(n_total // 16)
        k16_total_i64 = Int64(k_size // 16)
        h_i64 = Int64(n_total)
        routes_smem = base + Int32(meta_off + 64)

        claim_idx = Int32(0)
        rb = Int32(0)
        while rb >= Int32(0):
            ws_base_c = get_ptr_as_int64(workspace, Int64(0))
            claim_idx, rb, nt, dt, dl = self._coop_fc2_claim_tile(
                lay, tid, cta, grid, route_blocks, n_tiles, base, ws_base_c, claim_idx,
                block_expert_ids, descriptor_map,
                tier0_num_experts, tier1_num_experts,
                tier0_fc2_experts, tier1_fc2_experts,
            )
            if rb >= Int32(0):
                evict_b = self._ws_last_block(block_expert_ids, rb, route_blocks)
                if tid == Int32(0):
                    st_shared_i32(base + Int32(meta_off + 32), evict_b)
                if tid < Int32(eff_m):
                    wt_smem_p = routes_smem + Int32(eff_m * 4)
                    emax_smem_p = wt_smem_p + Int32(eff_m * 4)
                    r_val = packed_route_indices[Int64(rb) * Int64(eff_m) + Int64(tid)].to(Int32)
                    if r_val >= live:
                        r_val = Int32(-1)
                    st_shared_i32(routes_smem + tid * Int32(4), r_val)
                    if r_val >= Int32(0):
                        tok_p = (
                            r_val >> Int32(int(math.log2(self.top_k)))
                            if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                            else r_val // Int32(self.top_k)
                        )
                        if cutlass.const_expr(self.ws_gather_routes):
                            # Issue into the first A+B cp.async group. Its wait and
                            # CTA barrier precede the first MMA and all row reads.
                            _cp_async_u32_pred(
                                wt_smem_p + tid * Int32(4),
                                get_ptr_as_int64(topk_weights, Int64(r_val)),
                                Int32(1),
                            )
                            _cp_async_u32_pred(
                                emax_smem_p + tid * Int32(4),
                                ws_base_c + Int64(self.ws_tok_exp_off) + Int64(tok_p) * Int64(4),
                                Int32(1),
                            )
                        else:
                            wt_bits = ld_global_nc_u32(
                                get_ptr_as_int64(topk_weights, Int64(0)) + Int64(r_val) * Int64(4)
                            )
                            em_bits = ld_global_nc_u32(
                                ws_base_c + Int64(self.ws_tok_exp_off) + Int64(tok_p) * Int64(4)
                            )
                            self._coop_fc2_fold_metadata(
                                wt_smem_p, emax_smem_p, tid, wt_bits, em_bits, accum_shift
                            )
                    else:
                        st_shared_i32(wt_smem_p + tid * Int32(4), Int32(0))
                        st_shared_i32(emax_smem_p + tid * Int32(4), Int32(0))
                cute.arch.sync_threads()

                r_chk0 = ld_shared_i32_relaxed(routes_smem + lane * Int32(4))
                r_chk1 = ld_shared_i32_relaxed(routes_smem + (lane + Int32(32)) * Int32(4))
                has_lo = (_warp_all_i32((r_chk0 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                has_hi = (_warp_all_i32((r_chk1 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                if tid == Int32(0):
                    st_shared_i32(base + Int32(meta_off + 40), has_hi)
                warp_has_rows = (has_lo != Int32(0) or has_hi != Int32(0)).to(Int32)
                cute.arch.sync_threads()

                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = Float32(0.0)
                if dt == Int32(0):
                    bits_d = self.ws_bits[0]
                    tu_d = Int64(8 * bits_d)
                    b_row0_d = get_ptr_as_int64(t0_w, Int64(0)) + (
                        Int64(dl) * k16_total_i64 * n16_total_i64 * tu_d
                        + Int64(nt) * Int64(n16) * tu_d
                    ) * Int64(4)
                    self._coop_fc2_kloop_syav_a8(
                        bits_d, lay, k_size, n_total, acc, iacc, base,
                        tid, w_n, lane, a_src, b_row0_d, warp_has_rows, accum_shift,
                    )
                else:
                    bits_d1 = self.ws_bits[1]
                    tu_d1 = Int64(8 * bits_d1)
                    b_row0_d1 = get_ptr_as_int64(t1_w, Int64(0)) + (
                        Int64(dl) * k16_total_i64 * n16_total_i64 * tu_d1
                        + Int64(nt) * Int64(n16) * tu_d1
                    ) * Int64(4)
                    self._coop_fc2_kloop_syav_a8(
                        bits_d1, lay, k_size, n_total, acc, iacc, base,
                        tid, w_n, lane, a_src, b_row0_d1, warp_has_rows, accum_shift,
                    )

                # Overlaid half-block FC2 direct-reduce epilogue (reg <= 167, STACK=0).
                q = lane & Int32(3)
                row_in_8 = lane >> Int32(2)
                nt_e = ld_shared_i32_relaxed(base + Int32(meta_off + 4))
                dt_e = ld_shared_i32_relaxed(base + Int32(meta_off + 12))
                dl_e = ld_shared_i32_relaxed(base + Int32(meta_off + 16))
                ep_st_base = base + w_n * Int32(128) + q * Int32(8)
                if cutlass.const_expr(self.ws_q):
                    # Runtime unit / 2: the four bytes before the tier table's first row, times the scale
                    # of the tier's INT8 code bytes.
                    dscale = ld_global_nc_f32(
                        cutlass.select_(
                            dt_e == Int32(1),
                            get_ptr_as_int64(t1_global, Int64(0)),
                            get_ptr_as_int64(t0_global, Int64(0)),
                        ) - Int64(4)
                    ) * cutlass.select_(
                        dt_e == Int32(1),
                        Float32(fitq_q_a8_zero_point(self.ws_q_kinds[1])[1]),
                        Float32(fitq_q_a8_zero_point(self.ws_q_kinds[0])[1]),
                    )
                else:
                    dscale = cutlass.select_(
                        dt_e == Int32(1),
                        Float32(self.tier1.fc2.fitq_output_unit),
                        Float32(self.tier0.fc2.fitq_output_unit),
                    )
                drs_base = cutlass.select_(
                    dt_e == Int32(1),
                    get_ptr_as_int64(t1_global, Int64(0)) + (Int64(dl_e) * h_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(2),
                    get_ptr_as_int64(t0_global, Int64(0)) + (Int64(dl_e) * h_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(2),
                )
                sc_col = w_n * Int32(32) + Int32(2) * q
                d_sc_u32 = [
                    ld_global_nc_u32(drs_base + (sc_col + Int32(8 * wi)).to(Int64) * Int64(2))
                    for wi in range(4)
                ]

                n_ep_passes = eff_m // ep_rows
                rows_per_w = ep_rows // warps
                pairs_per_w = rows_per_w // 2
                mb_per_ep = ep_rows // 16
                has_hi_e = ld_shared_i32_relaxed(base + Int32(meta_off + 40))
                for epass in cutlass.range_constexpr(n_ep_passes):
                    if cutlass.const_expr(epass == 0) or has_hi_e != Int32(0):
                        if warp_has_rows != Int32(0):
                            mb_lo = epass * mb_per_ep
                            for mb_loc in cutlass.range_constexpr(mb_per_ep):
                                mb = mb_lo + mb_loc
                                for rh in cutlass.range_constexpr(2):
                                    row_loc = Int32(16 * mb_loc + 8 * rh) + row_in_8
                                    row_off = row_loc * Int32(ep_row_bytes)
                                    for jj in cutlass.range_constexpr(2):
                                        for h in cutlass.range_constexpr(2):
                                            w_idx = 2 * jj + h
                                            o = ((mb * 2 + jj) * 2 + h) * 4 + 2 * rh
                                            rs0_i, rs1_i = f16x2_to_f32x2(d_sc_u32[w_idx])
                                            st_shared_v2_u32_a8(
                                                ep_st_base + row_off + Int32(32 * w_idx),
                                                _f32_as_u32(acc[o][0] * (rs0_i * dscale)),
                                                _f32_as_u32(acc[o + 1][0] * (rs1_i * dscale)),
                                            )
                        cute.arch.sync_threads()

                        ws_base_e = get_ptr_as_int64(workspace, Int64(0))
                        nt_r = ld_shared_i32_relaxed(base + Int32(meta_off + 4))
                        comb_e = ld_shared_i32_relaxed(base + Int32(meta_off + 8))
                        w_in_half = tid >> Int32(5)
                        elem_b = 8 if self.ws_accum_bits == 64 else 4
                        half_stride_b = Int64(128 * elem_b)
                        tok_stride_b = Int64(self.ws_fc2_slice_halves) * half_stride_b
                        sub_step = Int64(32 * elem_b)
                        rs = Float32(_RS_H128)
                        ep_ld_base = base + lane * Int32(16)
                        wt_smem = routes_smem + Int32(eff_m * 4)
                        emax_smem = wt_smem + Int32(eff_m * 4)
                        expert_svh = Int32(0) if cutlass.const_expr(self.broadcast_svh) else comb_e
                        svh_col = nt_r * Int32(tile_n) + lane * Int32(4)
                        sv01, sv23 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(down_svh, Int64(expert_svh) * h_i64 + Int64(svh_col))
                        )
                        accum_slot_base = (
                            ws_base_e
                            + Int64(self.WS_ACCUM_BASE_OFF)
                            + Int64(nt_r) * half_stride_b
                            + Int64(lane) * Int64(elem_b)
                        )

                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0, sv1, sv2, sv3 = sv0 * rs, sv1 * rs, sv2 * rs, sv3 * rs
                        sg0 = _lane_bit_sign_f32(lane, Int32(1))
                        sg1 = _lane_bit_sign_f32(lane, Int32(2))
                        sg2 = _lane_bit_sign_f32(lane, Int32(4))
                        sg3 = _lane_bit_sign_f32(lane, Int32(8))
                        sg4 = _lane_bit_sign_f32(lane, Int32(16))

                        for pr in cutlass.range_constexpr(pairs_per_w):
                            r_loc_a = Int32(2 * pr * warps) + w_in_half
                            r_loc_b = r_loc_a + Int32(warps)
                            r_full_a = Int32(epass * ep_rows) + r_loc_a
                            r_full_b = Int32(epass * ep_rows) + r_loc_b
                            rt_a = ld_shared_i32_relaxed(routes_smem + r_full_a * Int32(4))
                            rt_b = ld_shared_i32_relaxed(routes_smem + r_full_b * Int32(4))
                            do_a = (rt_a >= Int32(0)).to(Int32)
                            do_b = (rt_b >= Int32(0)).to(Int32)
                            if do_a != Int32(0) and do_b != Int32(0):
                                ua0, ua1, ua2, ua3 = ld_shared_v4_u32(
                                    ep_ld_base + r_loc_a * Int32(ep_row_bytes)
                                )
                                ub0, ub1, ub2, ub3 = ld_shared_v4_u32(
                                    ep_ld_base + r_loc_b * Int32(ep_row_bytes)
                                )
                                tok_a = (
                                    rt_a >> Int32(int(math.log2(self.top_k)))
                                    if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                    else rt_a // Int32(self.top_k)
                                )
                                tok_b = (
                                    rt_b >> Int32(int(math.log2(self.top_k)))
                                    if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                    else rt_b // Int32(self.top_k)
                                )
                                wt_a = u32_as_f32(Uint32(ld_shared_i32_relaxed(wt_smem + r_full_a * Int32(4))))
                                wt_b = u32_as_f32(Uint32(ld_shared_i32_relaxed(wt_smem + r_full_b * Int32(4))))
                                emax_a = Uint32(ld_shared_i32_relaxed(emax_smem + r_full_a * Int32(4)))
                                emax_b = Uint32(ld_shared_i32_relaxed(emax_smem + r_full_b * Int32(4)))
                                ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3 = (
                                    _had128_quad_pair_unscaled_branchless(
                                        u32_as_f32(ua0), u32_as_f32(ua1), u32_as_f32(ua2), u32_as_f32(ua3),
                                        u32_as_f32(ub0), u32_as_f32(ub1), u32_as_f32(ub2), u32_as_f32(ub3),
                                        sg0, sg1, sg2, sg3, sg4,
                                    )
                                )
                                self._ws_fc2_emit_row_a8(
                                    ha0, ha1, ha2, ha3, sv0, sv1, sv2, sv3, wt_a, emax_a, tok_a,
                                    accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                )
                                self._ws_fc2_emit_row_a8(
                                    hb0, hb1, hb2, hb3, sv0, sv1, sv2, sv3, wt_b, emax_b, tok_b,
                                    accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                )
                            else:
                                if do_a != Int32(0):
                                    ua0, ua1, ua2, ua3 = ld_shared_v4_u32(
                                        ep_ld_base + r_loc_a * Int32(ep_row_bytes)
                                    )
                                    tok_a = (
                                        rt_a >> Int32(int(math.log2(self.top_k)))
                                        if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                        else rt_a // Int32(self.top_k)
                                    )
                                    wt_a = u32_as_f32(Uint32(ld_shared_i32_relaxed(wt_smem + r_full_a * Int32(4))))
                                    emax_a = Uint32(ld_shared_i32_relaxed(emax_smem + r_full_a * Int32(4)))
                                    ha0, ha1, ha2, ha3 = _had128_quad_unscaled_branchless(
                                        u32_as_f32(ua0), u32_as_f32(ua1), u32_as_f32(ua2), u32_as_f32(ua3),
                                        sg0, sg1, sg2, sg3, sg4,
                                    )
                                    self._ws_fc2_emit_row_a8(
                                        ha0, ha1, ha2, ha3, sv0, sv1, sv2, sv3, wt_a, emax_a, tok_a,
                                        accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                    )
                                if do_b != Int32(0):
                                    ub0, ub1, ub2, ub3 = ld_shared_v4_u32(
                                        ep_ld_base + r_loc_b * Int32(ep_row_bytes)
                                    )
                                    tok_b = (
                                        rt_b >> Int32(int(math.log2(self.top_k)))
                                        if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                        else rt_b // Int32(self.top_k)
                                    )
                                    wt_b = u32_as_f32(Uint32(ld_shared_i32_relaxed(wt_smem + r_full_b * Int32(4))))
                                    emax_b = Uint32(ld_shared_i32_relaxed(emax_smem + r_full_b * Int32(4)))
                                    hb0, hb1, hb2, hb3 = _had128_quad_unscaled_branchless(
                                        u32_as_f32(ub0), u32_as_f32(ub1), u32_as_f32(ub2), u32_as_f32(ub3),
                                        sg0, sg1, sg2, sg3, sg4,
                                    )
                                    self._ws_fc2_emit_row_a8(
                                        hb0, hb1, hb2, hb3, sv0, sv1, sv2, sv3, wt_b, emax_b, tok_b,
                                        accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                    )
                        if cutlass.const_expr(n_ep_passes > 1 and epass + 1 < n_ep_passes):
                            cute.arch.sync_threads()
                cute.arch.sync_threads()

        if cutlass.const_expr(self.ws_dynamic):
            if tid == Int32(0):
                ws_base_f = get_ptr_as_int64(workspace, Int64(0))
                done_addr = ws_base_f + Int64(4)
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                    _st_relaxed_gpu_u32(ws_base_f, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))
