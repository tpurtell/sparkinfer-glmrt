"""SM120 3-CTA/SM (12-compute-warp/SM) cooperative-A8 FITQ 2.0 FC2 kernel.

Breaks the 1-CTA/SM 2-consumer-warp/subcore latency wall on SM120 (RTX PRO 6000 /
RTX 5090, 128 MiB L2, 65536 regs/SM) for ``block_m == 64, tile_n == 128`` across
ALL FITQ 2.0 widths (2.0..5.0 bpw) and ALL mixed pairs:
- ``1M x 4N`` (4 warps = 128 threads/CTA, ``mb_per_warp == 4``, 1x weight decode)
  at **3 resident CTAs/SM** (12 compute warps/SM = 3 active warps/subcore, zero
  warp-specialization producer tax, ``reg <= 168, stack == 0, local == 0``).
- Automatic B-ring selection within the 33,109 B/CTA 3-CTA/SM budget:
  - ``max_tile_words <= 28`` (2.0..3.5 bpw): 2-stage coupled ``(A_K128 + B_K128)``.
  - ``max_tile_words in 32..40`` (4.0..5.0 bpw): decoupled ``2 x A_K128 + (3 or 2) x B_K64``.
- Hoisted, software-pipelined PTX decoders for Q (2, 3), T4 (4), and all table-driven
  ``FITQ_A16_LAYOUTS`` native codes (2.5, 3.5, 4.5, 5.0, and any future entry), with
  per-tier wide row-sum correction and per-tier runtime/static output-unit loading.
- Overlaid half-block (32-row) FP32 epilogue on the cp.async staging ring with
  ``has_hi`` half-block skipping.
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
    fitq_lane_words,
    fitq_native_lane_geom,
    fitq_native_load_pair,
    fitq_native_to_s8x4x2_ptx,
    fitq_q_lane_consts,
    fitq_q_lane_words,
    fitq_q_to_s8x4x2,
)
from b12x.moe._shared.trellis_codebooks import FITQ_A16_LAYOUTS

from .fitq_sm120_a8_m128 import _fitq_split_to_s8x4x2_compact
from .fitq_ws_a8 import (
    _RS_H128,
    _cp_async8_zfill,
    _cp_async16_zfill,
    _f32_as_u32,
    _fabs_f32,
    _had128_quad_unscaled_branchless,
    _opaque_i32,
    _tok_exp_to_int_scales,
    _warp_all_i32,
)
from .kernel import _lane_bit_sign_f32
from .mixed_trellis_k4 import _cp_async4_l2hint
from .mixed_trellis_ws import (
    _atom_add_acq_rel_gpu,
    _atom_add_relaxed_gpu,
    _cp_async_u32_pred,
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
    max_tile_words: int | None = None,
) -> dict[str, int] | None:
    """Compute static SMEM and thread geometry for 3-CTA/SM cooperative-A8 FC2."""
    if block_m != 64 or tile_n != 128:
        return None
    eff_tile_words = (8 * int(max_bits)) if max_tile_words is None else int(max_tile_words)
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
    a_slot = eff_m * 136  # 64 * 128B swizzled INT8 + 64 * 8B (a_sc, int32_rowsum) = 8704 B
    # Header (16 ints = 64B) + routes + wt + emax + zr (4 * eff_m ints).
    meta_bytes = 4 * (16 + 4 * eff_m)
    ep_row_bytes = tile_n * 4 + 32  # +32B -> 0 bank conflicts on STS.64 & LDS.128

    # Mode A: coupled K128 stages (A_K128 + B_K128), fits up to 3.5 bpw (28 words/tile).
    b_slot_k128 = 8 * (tile_n // 16) * 4 * eff_tile_words
    stage_bytes = a_slot + b_slot_k128
    stages = 0
    for cand in (4, 3, 2):
        ring_b = cand * stage_bytes
        tot = ((ring_b + meta_bytes + 127) // 128) * 128
        if tot <= cta_budget:
            stages = cand
            break
    if stages >= 2:
        ring_bytes = stages * stage_bytes
        ep_rows = eff_m if (eff_m * ep_row_bytes <= ring_bytes) else (eff_m // 2)
        if ep_rows * ep_row_bytes > ring_bytes:
            ring_bytes = ep_rows * ep_row_bytes
        meta_off = ((ring_bytes + 127) // 128) * 128
        total_bytes = ((meta_off + meta_bytes + 127) // 128) * 128
        if total_bytes <= cta_budget:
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
                "b_k64": 0,
                "stages": stages,
                "a_stages": stages,
                "b_stages": stages,
                "a_off": 0,
                "b_off": a_slot,
                "a_slot": a_slot,
                "b_slot": b_slot_k128,
                "stage_bytes": stage_bytes,
                "ring_bytes": ring_bytes,
                "ep_row_bytes": ep_row_bytes,
                "ep_rows": ep_rows,
                "meta_off": meta_off,
                "smem_bytes": total_bytes,
                "shared_words": (total_bytes + 3) // 4,
            }

    # Mode B: decoupled 2 x A_K128 + (3 or 2) x B_K64, fits 4.0..5.0 bpw at 3 CTAs/SM.
    b_slot_k64 = 4 * (tile_n // 16) * 4 * eff_tile_words
    a_stages = 2
    a_off = 0
    b_off = a_stages * a_slot  # 17408 B (128B aligned)
    b_stages = 0
    for cand_b in (3, 2):
        ring_b = max(b_off + cand_b * b_slot_k64, (eff_m // 2) * ep_row_bytes)
        m_off = ((ring_b + 127) // 128) * 128
        tot = ((m_off + meta_bytes + 127) // 128) * 128
        if tot <= cta_budget:
            b_stages = cand_b
            ring_bytes = ring_b
            meta_off = m_off
            total_bytes = tot
            break
    if b_stages < 2:
        return None
    ep_rows = eff_m // 2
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
        "b_k64": 1,
        "stages": a_stages,
        "a_stages": a_stages,
        "b_stages": b_stages,
        "a_off": a_off,
        "b_off": b_off,
        "a_slot": a_slot,
        "b_slot": b_slot_k64,
        "stage_bytes": a_slot,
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
    def _coop_fc2_issue_a_stage(
        self,
        eff_m: cutlass.Constexpr,
        threads: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        a_dst: Int32,
        kb: Int32,
        tid: Int32,
        a_src: cute.Tensor,
        routes_smem: Int32,
    ):
        """Issue one K128 slab of A (64 rows swizzled INT8 + meta) via cp.async."""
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
                a_dst + r_a * Int32(128) + ((c ^ r_a) & Int32(7)) * Int32(16),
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
                a_dst + Int32(eff_m * 128) + tid * Int32(8),
                a_src_base + meta_off_i64,
                ok_m * Int32(8),
            )

    @cute.jit
    def _coop_fc2_issue_b_slab(
        self,
        tile_words: cutlass.Constexpr,
        k16_rows: cutlass.Constexpr,
        threads: cutlass.Constexpr,
        tile_n: cutlass.Constexpr,
        b_dst: Int32,
        slab_idx: Int32,
        tid: Int32,
        b_row0: Int64,
        b_k16_stride_c: cutlass.Constexpr,
        evict_b: Int32,
    ):
        """Issue ``k16_rows`` (4 for K64 or 8 for K128) rows of B tiles via cp.async."""
        b_row_chunks = ((tile_n // 16) * 4 * tile_words) // 16
        b_chunks_per_slab = k16_rows * b_row_chunks
        b_slab_base = b_row0 + Int64(slab_idx) * Int64(k16_rows * b_k16_stride_c)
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
                b_dst_i = b_dst + idx * Int32(16)
                if evict_b != Int32(0):
                    b_policy = create_l2_evict_first_policy()
                    _cp_async4_l2hint(b_dst_i, b_slab_base + b_off_i, b_policy)
                else:
                    cp_async4_shared_global(b_dst_i, b_slab_base + b_off_i)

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
    def _coop_fc2_compute_half(
        self,
        tier_idx: cutlass.Constexpr,
        half_idx: cutlass.Constexpr,
        lay: cutlass.Constexpr,
        facc,
        iacc,
        a_base: Int32,
        b_half_base: Int32,
        has_hi: Int32,
        lane: Int32,
        t_off0: Int32,
        geom_or_words,
        qc_or_odd,
    ):
        """Compute one K64 half (``ks = 2*half_idx, 2*half_idx+1``) of a K128 slab."""
        from .fitq_ws_a8_sm120 import _a8_rescale_x4

        bits = self.ws_bits[tier_idx]
        kind = self.ws_codes[tier_idx]
        tile_words = self.ws_tile_words[tier_idx]
        tile_bytes = 4 * tile_words
        b_row_bytes = lay["n16"] * tile_bytes
        eff_m = lay["eff_m"]
        mb_per_warp = lay["mb_per_warp"]
        is_native = bits in FITQ_A16_LAYOUTS
        is_t4 = bits == 4
        wide = is_native and FITQ_A16_LAYOUTS[bits].centre2 > 127
        odd_centre = wide and bool(FITQ_A16_LAYOUTS[bits].centre2 & 1)

        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)
        t_off1 = t_off0 + Int32(tile_bytes)

        if cutlass.const_expr(is_native):
            a0, b0, c0, f0, a1, b1, c1, f1 = fitq_native_load_pair(
                b_half_base + t_off0, b_half_base + t_off0 + Int32(b_row_bytes), geom_or_words, kind
            )
        else:
            w0_b, w1_b, w2_b = geom_or_words
            a0, b0, c0, a1, b1, c1 = self._ws_load_q_pair(
                b_half_base + t_off0, b_half_base + t_off0 + Int32(b_row_bytes), w0_b, w1_b, w2_b
            )

        for ks_loc in cutlass.range_constexpr(2):
            ks = 2 * half_idx + ks_loc
            ra0 = b_half_base + Int32((2 * ks_loc) * b_row_bytes)
            ra1 = ra0 + Int32(b_row_bytes)

            for jj in cutlass.range_constexpr(2):
                if cutlass.const_expr(is_native):
                    bw0_0, bw1_0 = fitq_native_to_s8x4x2_ptx(a0, b0, c0, f0, geom_or_words, kind)
                    bw0_1, bw1_1 = fitq_native_to_s8x4x2_ptx(a1, b1, c1, f1, geom_or_words, kind)
                elif cutlass.const_expr(is_t4):
                    bw0_0, bw1_0 = _fitq_split_to_s8x4x2_compact(b0, a0, c0, qc_or_odd, kind)
                    bw0_1, bw1_1 = _fitq_split_to_s8x4x2_compact(b1, a1, c1, qc_or_odd, kind)
                else:
                    bw0_0, bw1_0 = fitq_q_to_s8x4x2(a0, b0, c0, qc_or_odd, kind)
                    bw0_1, bw1_1 = fitq_q_to_s8x4x2(a1, b1, c1, qc_or_odd, kind)

                if cutlass.const_expr(jj == 0):
                    if cutlass.const_expr(is_native):
                        a0, b0, c0, f0, a1, b1, c1, f1 = fitq_native_load_pair(
                            ra0 + t_off1, ra1 + t_off1, geom_or_words, kind
                        )
                    else:
                        a0, b0, c0, a1, b1, c1 = self._ws_load_q_pair(
                            ra0 + t_off1, ra1 + t_off1, w0_b, w1_b, w2_b
                        )
                elif cutlass.const_expr(ks_loc == 0):
                    nra0 = b_half_base + Int32(2 * b_row_bytes)
                    if cutlass.const_expr(is_native):
                        a0, b0, c0, f0, a1, b1, c1, f1 = fitq_native_load_pair(
                            nra0 + t_off0, nra0 + Int32(b_row_bytes) + t_off0, geom_or_words, kind
                        )
                    else:
                        a0, b0, c0, a1, b1, c1 = self._ws_load_q_pair(
                            nra0 + t_off0, nra0 + Int32(b_row_bytes) + t_off0, w0_b, w1_b, w2_b
                        )

                if cutlass.const_expr(ks == 3 and jj == 1):
                    meta_base = a_base + Int32(eff_m * 128)
                    prev_s0 = Float32(0.0)
                    prev_s1 = Float32(0.0)
                    for mb in cutlass.range_constexpr(mb_per_warp):
                        if cutlass.const_expr(mb < 2) or has_hi != Int32(0):
                            r0_s = Int32(16 * mb) + (lane >> Int32(2))
                            r1_s = r0_s + Int32(8)
                            if cutlass.const_expr(odd_centre):
                                su0, ru0 = ld_shared_v2_u32(meta_base + r0_s * Int32(8))
                                su1, ru1 = ld_shared_v2_u32(meta_base + r1_s * Int32(8))
                            else:
                                su0 = ld_shared_u32(meta_base + r0_s * Int32(8))
                                su1 = ld_shared_u32(meta_base + r1_s * Int32(8))
                            s0_cur = u32_as_f32(su0)
                            s1_cur = u32_as_f32(su1)
                            row = Int32(16 * mb) + lrow
                            c_k = Int32(6) + lchunk
                            pos = (c_k ^ row) & Int32(7)
                            ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
                                a_base + row * Int32(128) + pos * Int32(16)
                            )
                            if cutlass.const_expr(wide):
                                for c in cutlass.range_constexpr(8):
                                    o_w = mb * 16 + c
                                    val = iacc[o_w][0]
                                    if cutlass.const_expr(odd_centre):
                                        rsum = ru0 if cutlass.const_expr(c % 4 < 2) else ru1
                                        iacc[o_w][0] = val + val - magic - rsum
                                    else:
                                        iacc[o_w][0] = val + val - magic
                            for h in cutlass.range_constexpr(2):
                                o = ((mb * 2 + 1) * 2 + h) * 4
                                ic0, ic1, ic2, ic3 = (
                                    iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                                )
                                bw0 = bw0_0 if cutlass.const_expr(h == 0) else bw1_0
                                bw1 = bw0_1 if cutlass.const_expr(h == 0) else bw1_1
                                d0, d1, d2, d3 = imma_m16n8k32_s8(
                                    ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, bw0, bw1,
                                )
                                if cutlass.const_expr(wide):
                                    if cutlass.const_expr(odd_centre):
                                        d0, d1 = d0 + d0 - magic - ru0, d1 + d1 - magic - ru0
                                        d2, d3 = d2 + d2 - magic - ru1, d3 + d3 - magic - ru1
                                    else:
                                        d0, d1 = d0 + d0 - magic, d1 + d1 - magic
                                        d2, d3 = d2 + d2 - magic, d3 + d3 - magic
                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = (
                                    d0, d1, d2, d3
                                )
                            if cutlass.const_expr(mb > 0):
                                mb_p = mb - 1
                                for jp in cutlass.range_constexpr(2):
                                    for h in cutlass.range_constexpr(2):
                                        o_i = ((mb_p * 2 + jp) * 2 + h) * 4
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
                        for jp in cutlass.range_constexpr(2):
                            for h in cutlass.range_constexpr(2):
                                o_i = ((3 * 2 + jp) * 2 + h) * 4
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
                        for jp in cutlass.range_constexpr(2):
                            for h in cutlass.range_constexpr(2):
                                o_i = ((1 * 2 + jp) * 2 + h) * 4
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
                            for h in cutlass.range_constexpr(2):
                                o = ((mb * 2 + jj) * 2 + h) * 4
                                if cutlass.const_expr(ks == 0):
                                    ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                                else:
                                    ic0, ic1, ic2, ic3 = (
                                        iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                                    )
                                bw0 = bw0_0 if cutlass.const_expr(h == 0) else bw1_0
                                bw1 = bw0_1 if cutlass.const_expr(h == 0) else bw1_1
                                d0, d1, d2, d3 = imma_m16n8k32_s8(
                                    ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, bw0, bw1,
                                )
                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = (
                                    d0, d1, d2, d3
                                )

    @cute.jit
    def _coop_fc2_kloop_q_a8(
        self,
        tier_idx: cutlass.Constexpr,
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
        """Pipelined 3-CTA/SM cooperative-A8 FC2 K-loop (zero mbarriers, reg<=168, STACK=0)."""
        eff_m = lay["eff_m"]
        tile_n = lay["tile_n"]
        n16 = lay["n16"]
        threads = lay["threads"]
        mb_per_warp = lay["mb_per_warp"]
        b_k64 = lay["b_k64"]
        stages = lay["stages"]
        b_stages = lay["b_stages"]
        a_off = lay["a_off"]
        b_off = lay["b_off"]
        a_slot_b = lay["a_slot"]
        b_slot_b = lay["b_slot"]
        stage_bytes = lay["stage_bytes"]
        meta_off = lay["meta_off"]

        bits = self.ws_bits[tier_idx]
        kind = self.ws_codes[tier_idx]
        tile_words = self.ws_tile_words[tier_idx]
        tile_bytes = 4 * tile_words
        b_row_bytes = n16 * tile_bytes
        b_k16_stride_c = (n_total // 16) * tile_words * 4
        n_kblocks = k_size // 128
        n_kb_dyn = _opaque_i32(Int32(n_kblocks))

        is_native = bits in FITQ_A16_LAYOUTS
        is_t4 = bits == 4
        t_off0 = (w_n * Int32(2)) * Int32(tile_bytes)
        if cutlass.const_expr(is_native):
            geom_or_words = fitq_native_lane_geom(lane, kind, lean=True, for_s8=True)
            qc_or_odd = None
        elif cutlass.const_expr(is_t4):
            wc, wp, wf = fitq_lane_words(lane, kind)
            geom_or_words = (wp * Int32(4), wc * Int32(4), wf * Int32(4))
            qc_or_odd = lane & Int32(1)
        else:
            wp, wc, wf = fitq_q_lane_words(lane, kind)
            geom_or_words = (wp * Int32(4), wc * Int32(4), None if wf is None else wf * Int32(4))
            qc_or_odd = fitq_q_lane_consts(lane, kind, lean=True)

        r_smem = base + Int32(meta_off + 64)

        if cutlass.const_expr(b_k64 == 0):
            pref = min(stages - 1, n_kblocks)
            for p in cutlass.range_constexpr(pref):
                ev_p = ld_shared_i32_relaxed(base + Int32(meta_off + 32))
                st_base = base + Int32(p * stage_bytes)
                self._coop_fc2_issue_a_stage(eff_m, threads, k_size, st_base, Int32(p), tid, a_src, r_smem)
                self._coop_fc2_issue_b_slab(
                    tile_words, 8, threads, tile_n, st_base + Int32(a_slot_b), Int32(p), tid,
                    b_row0, b_k16_stride_c, ev_p,
                )
                cute.arch.cp_async_commit_group()

            if cutlass.const_expr(pref >= 3):
                cute.arch.cp_async_wait_group(2)
            elif cutlass.const_expr(pref >= 2):
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(self.ws_gather_routes):
                if tid < Int32(eff_m):
                    wt_smem_p = r_smem + Int32(eff_m * 4)
                    emax_smem_p = wt_smem_p + Int32(eff_m * 4)
                    self._coop_fc2_fold_metadata(
                        wt_smem_p, emax_smem_p, tid,
                        ld_shared_u32(wt_smem_p + tid * Int32(4)),
                        ld_shared_u32(emax_smem_p + tid * Int32(4)), accum_shift,
                    )
            cute.arch.sync_threads()

            for kb in cutlass.range(n_kb_dyn, unroll=1):
                nxt_kb = kb + Int32(pref)
                if nxt_kb < n_kb_dyn:
                    wr_st = nxt_kb % Int32(stages)
                    ev_k = ld_shared_i32_relaxed(base + Int32(meta_off + 32))
                    st_base = base + wr_st * Int32(stage_bytes)
                    self._coop_fc2_issue_a_stage(eff_m, threads, k_size, st_base, nxt_kb, tid, a_src, r_smem)
                    self._coop_fc2_issue_b_slab(
                        tile_words, 8, threads, tile_n, st_base + Int32(a_slot_b), nxt_kb, tid,
                        b_row0, b_k16_stride_c, ev_k,
                    )
                    cute.arch.cp_async_commit_group()

                if warp_has_rows != Int32(0):
                    rd_st = kb % Int32(stages)
                    a_base = base + rd_st * Int32(stage_bytes)
                    b_base = a_base + Int32(a_slot_b)
                    has_hi = ld_shared_i32_relaxed(base + Int32(meta_off + 40))
                    self._coop_fc2_compute_half(
                        tier_idx, 0, lay, facc, iacc, a_base, b_base, has_hi,
                        lane, t_off0, geom_or_words, qc_or_odd,
                    )
                    self._coop_fc2_compute_half(
                        tier_idx, 1, lay, facc, iacc, a_base, b_base + Int32(4 * b_row_bytes), has_hi,
                        lane, t_off0, geom_or_words, qc_or_odd,
                    )

                rem_next = n_kb_dyn - Int32(2) - kb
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
        else:
            # Decoupled 2 x A_K128 + (3 or 2) x B_K64 ring (4.0..5.0 bpw at 3 CTAs/SM).
            ev_p = ld_shared_i32_relaxed(base + Int32(meta_off + 32))
            self._coop_fc2_issue_a_stage(eff_m, threads, k_size, base + Int32(a_off), Int32(0), tid, a_src, r_smem)
            self._coop_fc2_issue_b_slab(
                tile_words, 4, threads, tile_n, base + Int32(b_off), Int32(0), tid,
                b_row0, b_k16_stride_c, ev_p,
            )
            cute.arch.cp_async_commit_group()
            self._coop_fc2_issue_b_slab(
                tile_words, 4, threads, tile_n, base + Int32(b_off + b_slot_b), Int32(1), tid,
                b_row0, b_k16_stride_c, ev_p,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            if cutlass.const_expr(self.ws_gather_routes):
                if tid < Int32(eff_m):
                    wt_smem_p = r_smem + Int32(eff_m * 4)
                    emax_smem_p = wt_smem_p + Int32(eff_m * 4)
                    self._coop_fc2_fold_metadata(
                        wt_smem_p, emax_smem_p, tid,
                        ld_shared_u32(wt_smem_p + tid * Int32(4)),
                        ld_shared_u32(emax_smem_p + tid * Int32(4)), accum_shift,
                    )
            cute.arch.sync_threads()

            if cutlass.const_expr(b_stages == 3):
                for kb in cutlass.range(n_kb_dyn, unroll=1):
                    has_nxt = (kb + Int32(1) < n_kb_dyn).to(Int32)
                    bh0 = kb * Int32(2)
                    bh1 = bh0 + Int32(1)
                    a_cur = base + Int32(a_off) + (kb & Int32(1)) * Int32(a_slot_b)
                    a_nxt = base + Int32(a_off) + ((kb + Int32(1)) & Int32(1)) * Int32(a_slot_b)
                    b_cur0 = base + Int32(b_off) + (bh0 % Int32(3)) * Int32(b_slot_b)
                    b_cur1 = base + Int32(b_off) + (bh1 % Int32(3)) * Int32(b_slot_b)
                    b_nxt0 = base + Int32(b_off) + ((bh0 + Int32(2)) % Int32(3)) * Int32(b_slot_b)

                    if has_nxt != Int32(0):
                        ev_k = ld_shared_i32_relaxed(base + Int32(meta_off + 32))
                        self._coop_fc2_issue_a_stage(
                            eff_m, threads, k_size, a_nxt, kb + Int32(1), tid, a_src, r_smem
                        )
                        self._coop_fc2_issue_b_slab(
                            tile_words, 4, threads, tile_n, b_nxt0, bh0 + Int32(2), tid,
                            b_row0, b_k16_stride_c, ev_k,
                        )
                        cute.arch.cp_async_commit_group()

                    if warp_has_rows != Int32(0):
                        has_hi = ld_shared_i32_relaxed(base + Int32(meta_off + 40))
                        self._coop_fc2_compute_half(
                            tier_idx, 0, lay, facc, iacc, a_cur, b_cur0, has_hi,
                            lane, t_off0, geom_or_words, qc_or_odd,
                        )

                    if has_nxt != Int32(0):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    if has_nxt != Int32(0):
                        ev_k2 = ld_shared_i32_relaxed(base + Int32(meta_off + 32))
                        self._coop_fc2_issue_b_slab(
                            tile_words, 4, threads, tile_n, b_cur0, bh1 + Int32(2), tid,
                            b_row0, b_k16_stride_c, ev_k2,
                        )
                        cute.arch.cp_async_commit_group()

                    if warp_has_rows != Int32(0):
                        has_hi2 = ld_shared_i32_relaxed(base + Int32(meta_off + 40))
                        self._coop_fc2_compute_half(
                            tier_idx, 1, lay, facc, iacc, a_cur, b_cur1, has_hi2,
                            lane, t_off0, geom_or_words, qc_or_odd,
                        )

                    if has_nxt != Int32(0):
                        cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()
            else:
                # b_stages == 2 (5.0 bpw at 3 CTAs/SM): B slot 0 holds even halves, B slot 1 holds odd halves.
                b_s0 = base + Int32(b_off)
                b_s1 = b_s0 + Int32(b_slot_b)
                for kb in cutlass.range(n_kb_dyn, unroll=1):
                    has_nxt = (kb + Int32(1) < n_kb_dyn).to(Int32)
                    a_cur = base + Int32(a_off) + (kb & Int32(1)) * Int32(a_slot_b)
                    a_nxt = base + Int32(a_off) + ((kb + Int32(1)) & Int32(1)) * Int32(a_slot_b)

                    if has_nxt != Int32(0):
                        self._coop_fc2_issue_a_stage(
                            eff_m, threads, k_size, a_nxt, kb + Int32(1), tid, a_src, r_smem
                        )
                        cute.arch.cp_async_commit_group()

                    if warp_has_rows != Int32(0):
                        has_hi = ld_shared_i32_relaxed(base + Int32(meta_off + 40))
                        self._coop_fc2_compute_half(
                            tier_idx, 0, lay, facc, iacc, a_cur, b_s0, has_hi,
                            lane, t_off0, geom_or_words, qc_or_odd,
                        )

                    if has_nxt != Int32(0):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    if has_nxt != Int32(0):
                        ev_k = ld_shared_i32_relaxed(base + Int32(meta_off + 32))
                        self._coop_fc2_issue_b_slab(
                            tile_words, 4, threads, tile_n, b_s0, (kb + Int32(1)) * Int32(2), tid,
                            b_row0, b_k16_stride_c, ev_k,
                        )
                        cute.arch.cp_async_commit_group()

                    if warp_has_rows != Int32(0):
                        has_hi2 = ld_shared_i32_relaxed(base + Int32(meta_off + 40))
                        self._coop_fc2_compute_half(
                            tier_idx, 1, lay, facc, iacc, a_cur, b_s1, has_hi2,
                            lane, t_off0, geom_or_words, qc_or_odd,
                        )

                    if has_nxt != Int32(0):
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                        ev_k2 = ld_shared_i32_relaxed(base + Int32(meta_off + 32))
                        self._coop_fc2_issue_b_slab(
                            tile_words, 4, threads, tile_n, b_s1, (kb + Int32(1)) * Int32(2) + Int32(1), tid,
                            b_row0, b_k16_stride_c, ev_k2,
                        )
                        cute.arch.cp_async_commit_group()
                    else:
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
        workspace,
        accum_shift: Int32,
    ):
        from .fitq_ws_a8_sm120 import _had128_quad_pair_unscaled_branchless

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
            ws_base_c = self._ws_base(workspace)
            claim_idx, rb, nt, dt, dl = self._coop_fc2_claim_tile(
                lay, tid, cta, grid, route_blocks, n_tiles, base, self._ws_claim_addr(workspace), claim_idx,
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
                            _cp_async_u32_pred(
                                wt_smem_p + tid * Int32(4),
                                get_ptr_as_int64(topk_weights, Int64(r_val)),
                                Int32(1),
                            )
                            _cp_async_u32_pred(
                                emax_smem_p + tid * Int32(4),
                                ws_base_c + self._ws_token_offset(workspace) + Int64(tok_p) * Int64(4),
                                Int32(1),
                            )
                        else:
                            wt_bits = ld_global_nc_u32(
                                get_ptr_as_int64(topk_weights, Int64(0)) + Int64(r_val) * Int64(4)
                            )
                            em_bits = ld_global_nc_u32(
                                ws_base_c + self._ws_token_offset(workspace) + Int64(tok_p) * Int64(4)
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
                if cutlass.const_expr(self.ws_bits[0] == self.ws_bits[1]):
                    tu_d = Int64(self.ws_tile_words[0])
                    w_base = cutlass.select_(
                        dt == Int32(1),
                        get_ptr_as_int64(t1_w, Int64(0)),
                        get_ptr_as_int64(t0_w, Int64(0)),
                    )
                    b_row0_d = w_base + (
                        Int64(dl) * k16_total_i64 * n16_total_i64 * tu_d
                        + Int64(nt) * Int64(n16) * tu_d
                    ) * Int64(4)
                    self._coop_fc2_kloop_q_a8(
                        0, lay, k_size, n_total, acc, iacc, base,
                        tid, w_n, lane, a_src, b_row0_d, warp_has_rows, accum_shift,
                    )
                else:
                    if dt == Int32(0):
                        tu_d = Int64(self.ws_tile_words[0])
                        b_row0_d = get_ptr_as_int64(t0_w, Int64(0)) + (
                            Int64(dl) * k16_total_i64 * n16_total_i64 * tu_d
                            + Int64(nt) * Int64(n16) * tu_d
                        ) * Int64(4)
                        self._coop_fc2_kloop_q_a8(
                            0, lay, k_size, n_total, acc, iacc, base,
                            tid, w_n, lane, a_src, b_row0_d, warp_has_rows, accum_shift,
                        )
                    else:
                        tu_d1 = Int64(self.ws_tile_words[1])
                        b_row0_d1 = get_ptr_as_int64(t1_w, Int64(0)) + (
                            Int64(dl) * k16_total_i64 * n16_total_i64 * tu_d1
                            + Int64(nt) * Int64(n16) * tu_d1
                        ) * Int64(4)
                        self._coop_fc2_kloop_q_a8(
                            1, lay, k_size, n_total, acc, iacc, base,
                            tid, w_n, lane, a_src, b_row0_d1, warp_has_rows, accum_shift,
                        )

                # Overlaid half-block FC2 direct-reduce epilogue (reg <= 168, STACK=0).
                q = lane & Int32(3)
                row_in_8 = lane >> Int32(2)
                nt_e = ld_shared_i32_relaxed(base + Int32(meta_off + 4))
                dt_e = ld_shared_i32_relaxed(base + Int32(meta_off + 12))
                dl_e = ld_shared_i32_relaxed(base + Int32(meta_off + 16))
                ep_st_base = base + w_n * Int32(128) + q * Int32(8)
                t0_is_q = self.tier0.fc2.fitq_q
                t1_is_q = self.tier1.fc2.fitq_q
                if cutlass.const_expr(t0_is_q and t1_is_q):
                    dscale = ld_global_nc_f32(
                        cutlass.select_(
                            dt_e == Int32(1),
                            get_ptr_as_int64(t1_global, Int64(0)),
                            get_ptr_as_int64(t0_global, Int64(0)),
                        ) - Int64(4)
                    )
                elif cutlass.const_expr((not t0_is_q) and (not t1_is_q)):
                    dscale = cutlass.select_(
                        dt_e == Int32(1),
                        Float32(self.tier1.fc2.fitq_output_unit),
                        Float32(self.tier0.fc2.fitq_output_unit),
                    )
                else:
                    dscale = Float32(0.0)
                    if dt_e == Int32(0):
                        dscale = (
                            ld_global_nc_f32(get_ptr_as_int64(t0_global, Int64(0)) - Int64(4))
                            if cutlass.const_expr(t0_is_q)
                            else Float32(self.tier0.fc2.fitq_output_unit)
                        )
                    else:
                        dscale = (
                            ld_global_nc_f32(get_ptr_as_int64(t1_global, Int64(0)) - Int64(4))
                            if cutlass.const_expr(t1_is_q)
                            else Float32(self.tier1.fc2.fitq_output_unit)
                        )
                drs_base = cutlass.select_(
                    dt_e == Int32(1),
                    get_ptr_as_int64(t1_global, Int64(0)) + (Int64(dl_e) * h_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(self.fitq_srow_bytes),
                    get_ptr_as_int64(t0_global, Int64(0)) + (Int64(dl_e) * h_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(self.fitq_srow_bytes),
                )
                sc_col = w_n * Int32(32) + Int32(2) * q
                down_pairs = [
                    self._fitq_load_pair(drs_base, (sc_col + Int32(8 * wi)).to(Int64))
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
                                            rs0_i, rs1_i = down_pairs[w_idx]
                                            st_shared_v2_u32_a8(
                                                ep_st_base + row_off + Int32(32 * w_idx),
                                                _f32_as_u32(acc[o][0] * (rs0_i * dscale)),
                                                _f32_as_u32(acc[o + 1][0] * (rs1_i * dscale)),
                                            )
                        cute.arch.sync_threads()

                        ws_base_e = self._ws_base(workspace)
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

                        for pr in cutlass.range(pairs_per_w, unroll=1):
                            r_loc_a = pr * Int32(2 * warps) + w_in_half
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
                ws_base_f = self._ws_claim_addr(workspace)
                done_addr = ws_base_f + Int64(4)
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                    _st_relaxed_gpu_u32(ws_base_f, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))
