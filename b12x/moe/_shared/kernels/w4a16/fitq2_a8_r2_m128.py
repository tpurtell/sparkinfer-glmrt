"""R2 SM120/SM121 M=128 shared-weight-decode FITQ 2.0 A8 prefill engine.

INT8-prefill-only module used exclusively when ``self._fitq2_r2_a8`` is enabled
(leaves ``fitq_sm120_a8_m128.py`` untouched for FITQ 1.0 ``(4, 1046)``, slots, and
``fitq_n64_major``).

Key R2 structural upgrades over R1:
1. **Exact 8-bit 16-row ``mb_mask``** across FC1 and WS-TMA FC2 producer/consumer/epilogue:
   skips inactive odd 16-row blocks in A ``cp.async`` (half the A traffic on singletons),
   skips ``b_reg[32]`` staging on ``mb_mask == 1`` singletons, skips inactive ``mb``s in
   K-loop and ``up_f16`` packing/epilogues.
2. **Warp-cooperative 32-lane ballot claimer** (``_r2_m128_claim_one_warp``) + direction-aware
   L2 eviction (``_r2_m128_last_block``) for bidirectional tile claims.
3. **B-decode-before-A-wait pipelining** + mid-loop TMA issue before ``as3`` (eliminates
   ``a_stages == 3`` TMA starvation when all 4 quarters are active) + double-buffered
   ``ldmatrix`` for wide (``fq5``) tiers.
4. **Non-lean consumer decoders** (``lean=False`` default on 232-reg M=128 consumer;
   fallback ``lean=True`` only when mixing low-bit ``<=1.75b`` with wide ``fq5``) +
   zero-extra-SMEM retired-gate ping-pong in FC1 FP16 epilogue (32 -> 18 barriers).
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    create_l2_evict_first_policy,
    f16x2_to_f32x2,
    fmax_f32,
    get_ptr_as_int64,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_shared_i32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.gemm.trellis_linear._fitq import _shfl_idx
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)

from .fitq2_routed import fitq2_a16_unpermute_quad_f16x2, fitq2_s10_transpose_hi
from .fitq_sm120_a8_m128 import (
    _M128_TILE_STAGES,
    _WS_M128_CONS_REGS,
    _WS_M128_PROD_REGS,
    _align128,
    _st_shared_u32_m128,
    _stmatrix_m8n8x4_b16,
    _tid_x_barrier,
)
from .fitq_ws_a8_decoders import (
    _a8_rescale_x4,
    _ctz_u32,
    _had128_quad_pair_unscaled_branchless,
    _warp_ballot_i32,
    fitq_a8_decode_pair_s8,
    fitq_a8_load_pair,
    fitq_a8_tier_consts,
)
from .kernel import _lane_bit_sign_f32
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _PRODUCER_THREADS,
    _atom_add_acq_rel_gpu,
    _atom_add_relaxed_gpu,
    _consumer_bar_sync,
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _fence_proxy_async_shared_cta,
    _grid_x_here,
    _mbar_arrive,
    _mbar_arrive_expect_tx,
    _mbar_init,
    _mbar_wait,
    _producer_bar_sync,
    _st_relaxed_gpu_u32,
)
from .ws_a8 import A8_MAGIC_BITS, imma_m16n8k32_s8, st_shared_v2_u32_a8

_INV_511 = 1.0 / 511.0


def _align256(n: int) -> int:
    return ((n + 255) // 256) * 256


def compute_r2_m128_fc1_layout(
    *,
    block_m: int,
    tile_n: int,
    max_tile_words: int,
    use_fp16_gate: bool,
    max_shared_mem: int,
) -> dict[str, int] | None:
    """Compute static SMEM & thread geometry for 1-CTA/SM WS M=128, N=256 FC1 (SM120/SM121).

    Preserves 256B-aligned mod-256 non-TMA barrier offsets matching Gate 4 ``unfenced.json``:
      - ``a=4``: ``a_empty=+0x20, t_full=+0x70, t_empty=+0x80`` (``bc_empty`` fenced at ``>=+0xb8``)
      - ``a=3``: ``a_empty=+0x18, t_full=+0x50, t_empty=+0x60`` (``bc_empty`` fenced at ``>=+0x98``)
    """
    if block_m != 64 or tile_n != 256:
        return None
    eff_m = 128
    consumer_warps = 8
    consumer_threads = 256
    threads = consumer_threads + _PRODUCER_THREADS
    ctas_per_sm = 1
    cta_budget = int(max_shared_mem) - 1024

    a32_slot = 32 * 136
    bc_slot = 4 * (tile_n // 16) * (int(max_tile_words) * 4)

    if use_fp16_gate:
        gate_bytes = eff_m * tile_n * 2  # 65536 B
        gate_hi_bytes = gate_bytes
        gate_lo_bytes = 0
        gate_sc_bytes = 0
    else:
        gate_hi_bytes = eff_m * tile_n  # 32768 B
        gate_lo_bytes = eff_m * (tile_n // 32) * 8  # 8192 B
        gate_sc_bytes = eff_m * (tile_n // 32) * 2  # 2048 B
        gate_bytes = gate_hi_bytes + gate_lo_bytes + gate_sc_bytes  # 43008 B

    tile_slot = _align128(64 + eff_m * 4)
    cons_meta_bytes = 2 * eff_m * 4

    cands = (
        tuple((4, bc) for bc in range(8, 3, -1))
        + tuple((3, bc) for bc in range(8, 3, -1))
        + ((4, 3), (3, 3), (3, 2))
    )

    best = None
    for cand_a, cand_bc in cands:
        a_off = 0
        bc_off = _align128(a_off + cand_a * a32_slot)
        gate_off = _align128(bc_off + cand_bc * bc_slot)
        tile_off = _align128(gate_off + gate_bytes)
        cons_off = _align128(tile_off + _M128_TILE_STAGES * tile_slot)
        bar_base = _align256(cons_off + cons_meta_bytes)
        bar_a_full = bar_base
        bar_a_empty = bar_a_full + cand_a * _BARRIER_BYTES
        if cand_a == 4 and cand_bc == 3:
            bar_bc_full = bar_a_empty + cand_a * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + cand_bc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + cand_bc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _M128_TILE_STAGES * _BARRIER_BYTES
            bar_end = bar_t_empty + _M128_TILE_STAGES * _BARRIER_BYTES
        elif cand_a == 3 and cand_bc == 2:
            bar_bc_full = bar_a_empty + cand_a * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + cand_bc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + cand_bc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _M128_TILE_STAGES * _BARRIER_BYTES
            bar_end = bar_t_empty + _M128_TILE_STAGES * _BARRIER_BYTES
        elif cand_a == 4:
            bar_t_full = bar_base + 0x70
            bar_t_empty = bar_base + 0x80
            bar_bc_full = bar_base + 0x90
            bar_bc_empty = bar_bc_full + max(cand_bc * _BARRIER_BYTES, 0x28)
            bar_end = bar_bc_empty + cand_bc * _BARRIER_BYTES
        else:
            bar_t_full = bar_base + 0x50
            bar_t_empty = bar_base + 0x60
            bar_bc_full = bar_base + 0x70
            bar_bc_empty = bar_bc_full + max(cand_bc * _BARRIER_BYTES, 0x28)
            bar_end = bar_bc_empty + cand_bc * _BARRIER_BYTES
        tot = _align128(bar_end)
        if tot <= cta_budget:
            best = (
                cand_a, cand_bc,
                a_off, bc_off, gate_off, tile_off, cons_off,
                bar_a_full, bar_a_empty, bar_bc_full, bar_bc_empty,
                bar_t_full, bar_t_empty, bar_end, tot,
            )
            break
    if best is None:
        return None

    (
        chosen_a, chosen_bc,
        a_off, bc_off, gate_off, tile_off, cons_off,
        bar_a_full, bar_a_empty, bar_bc_full, bar_bc_empty,
        bar_t_full, bar_t_empty, bar_end, total_bytes,
    ) = best

    check_mbarriers_clear_of_data(
        "R2 WS M128 FC1 A8",
        [("all", bar_a_full, bar_end)],
        [("rings + gate + tiles + cons", 0, bar_a_full)],
        total=total_bytes,
    )

    return {
        "eff_m": eff_m,
        "tile_n": tile_n,
        "n16": tile_n // 16,
        "warps": consumer_warps,
        "consumer_threads": consumer_threads,
        "threads": threads,
        "ctas_per_sm": ctas_per_sm,
        "a32_slot": a32_slot,
        "a_stages": chosen_a,
        "bc_slot": bc_slot,
        "bc_stages": chosen_bc,
        "a_off": a_off,
        "bc_off": bc_off,
        "gate_off": gate_off,
        "gate_hi_off": gate_off,
        "gate_lo_off": gate_off + gate_hi_bytes,
        "gate_sc_off": gate_off + gate_hi_bytes + gate_lo_bytes,
        "use_fp16_gate": 1 if use_fp16_gate else 0,
        "tile_off": tile_off,
        "tile_slot": tile_slot,
        "zr_off": cons_off,
        "wt_off": cons_off + eff_m * 4,
        "bar_a_full": bar_a_full,
        "bar_a_empty": bar_a_empty,
        "bar_bc_full": bar_bc_full,
        "bar_bc_empty": bar_bc_empty,
        "bar_t_full": bar_t_full,
        "bar_t_empty": bar_t_empty,
        "smem_bytes": total_bytes,
        "shared_words": (total_bytes + 3) // 4,
    }


def compute_r2_m128_ws_fc2_layout(
    *,
    block_m: int,
    tile_n: int,
    max_tile_words: int,
    max_shared_mem: int,
) -> dict[str, int] | None:
    """Compute static SMEM & thread geometry for 1-CTA/SM WS TMA M=128, N=256 FC2 (SM120/SM121)."""
    if block_m != 64 or tile_n != 256:
        return None
    eff_m = 128
    consumer_warps = 8
    consumer_threads = 256
    threads = consumer_threads + _PRODUCER_THREADS
    ctas_per_sm = 1
    cta_budget = int(max_shared_mem) - 1024

    a32_slot = 32 * 136
    bc_slot = 4 * (tile_n // 16) * (int(max_tile_words) * 4)
    ep_rows = 16
    ep_row_bytes = tile_n * 4 + 64
    ep_bytes = ep_rows * ep_row_bytes  # 17408 B
    tile_slot = _align128(64 + 3 * eff_m * 4)  # 1600 B
    cons_scratch_bytes = 128

    cands = (
        tuple((4, bc) for bc in range(8, 3, -1))
        + tuple((3, bc) for bc in range(8, 2, -1))
        + ((4, 3), (3, 2))
    )
    best = None
    for cand_a, cand_bc in cands:
        a_off = 0
        bc_off = _align128(a_off + cand_a * a32_slot)
        ep_off = _align128(bc_off + cand_bc * bc_slot)
        tile_off = _align128(ep_off + ep_bytes)
        cons_off = _align128(tile_off + _M128_TILE_STAGES * tile_slot)
        bar_base = _align256(cons_off + cons_scratch_bytes)
        bar_a_full = bar_base
        bar_a_empty = bar_a_full + cand_a * _BARRIER_BYTES
        bar_bc_full = bar_a_empty + cand_a * _BARRIER_BYTES
        bar_bc_empty = bar_bc_full + cand_bc * _BARRIER_BYTES
        bar_t_full = bar_bc_empty + cand_bc * _BARRIER_BYTES
        bar_t_empty = bar_t_full + _M128_TILE_STAGES * _BARRIER_BYTES
        bar_end = bar_t_empty + _M128_TILE_STAGES * _BARRIER_BYTES
        tot = _align128(bar_end)
        if tot <= cta_budget:
            best = (
                cand_a, cand_bc,
                a_off, bc_off, ep_off, tile_off, cons_off,
                bar_a_full, bar_a_empty, bar_bc_full, bar_bc_empty,
                bar_t_full, bar_t_empty, bar_end, tot,
            )
            break
    if best is None:
        return None

    (
        chosen_a, chosen_bc,
        a_off, bc_off, ep_off, tile_off, cons_off,
        bar_a_full, bar_a_empty, bar_bc_full, bar_bc_empty,
        bar_t_full, bar_t_empty, bar_end, total_bytes,
    ) = best

    check_mbarriers_clear_of_data(
        "R2 WS M128 FC2 A8",
        [("all", bar_a_full, bar_end)],
        [("rings + ep + tiles + cons", 0, bar_a_full)],
        total=total_bytes,
    )

    return {
        "eff_m": eff_m,
        "tile_n": tile_n,
        "n16": tile_n // 16,
        "warps": consumer_warps,
        "consumer_threads": consumer_threads,
        "threads": threads,
        "ctas_per_sm": ctas_per_sm,
        "a32_slot": a32_slot,
        "a_stages": chosen_a,
        "bc_slot": bc_slot,
        "bc_stages": chosen_bc,
        "a_off": a_off,
        "bc_off": bc_off,
        "ep_off": ep_off,
        "ep_rows": ep_rows,
        "ep_row_bytes": ep_row_bytes,
        "tile_off": tile_off,
        "tile_slot": tile_slot,
        "cons_off": cons_off,
        "bar_a_full": bar_a_full,
        "bar_a_empty": bar_a_empty,
        "bar_bc_full": bar_bc_full,
        "bar_bc_empty": bar_bc_empty,
        "bar_t_full": bar_t_full,
        "bar_t_empty": bar_t_empty,
        "smem_bytes": total_bytes,
        "shared_words": (total_bytes + 3) // 4,
    }


class Fitq2A8R2M128Mixin:
    """Mixin implementing R2 M=128 FC1 and WS-TMA FC2 kernels."""

    @cute.jit
    def _r2_m128_last_block(
        self,
        block_expert_ids: cute.Tensor,
        rb0: Int32,
        rb1: Int32,
        route_blocks: Int32,
    ) -> Int32:
        """Direction-aware last-block check for bidir claims (avoids evicting high experts early)."""
        mid_rb = (route_blocks + Int32(1)) >> Int32(1)
        is_last = Int32(1)
        if rb0 >= mid_rb:
            prv = rb0 - Int32(1)
            if prv >= mid_rb:
                if block_expert_ids[rb0].to(Int32) == block_expert_ids[prv].to(Int32):
                    is_last = Int32(0)
        else:
            rb_last = cutlass.select_(rb1 >= Int32(0), rb1, rb0)
            nxt = rb_last + Int32(1)
            if nxt < mid_rb:
                if block_expert_ids[rb_last].to(Int32) == block_expert_ids[nxt].to(Int32):
                    is_last = Int32(0)
        return is_last

    @cute.jit
    def _r2_m128_claim_one_warp(
        self,
        is_fc1: cutlass.Constexpr,
        slice_nt_c: cutlass.Constexpr,
        plane: Int32,
        grid: Int32,
        route_blocks: Int32,
        n_tiles: Int32,
        counter_addr: Int64,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_p0_experts: Int32,
        tier1_p0_experts: Int32,
        tier0_p1_experts: Int32,
        tier1_p1_experts: Int32,
    ):
        """Warp-0 cooperative paired-block claimer with 32-lane ballot backward scan (guard-page safe)."""
        total_tiles = route_blocks * n_tiles
        total_exp = tier0_num_experts + tier1_num_experts

        c_rb0 = Int32(-1)
        c_rb1 = Int32(-1)
        c_nt = Int32(0)
        c_comb = Int32(0)
        c_t0 = Int32(-1)
        c_l0 = Int32(0)
        c_t1 = Int32(-1)
        c_l1 = Int32(0)
        found = Int32(0)

        use_lpt = (
            (is_fc1 and bool(getattr(self, "ws_m128_fc1_lpt", False)))
            or ((not is_fc1) and bool(getattr(self, "ws_m128_fc2_lpt", False)))
        )
        if cutlass.const_expr(use_lpt):
            tail_rbs = cutlass.select_(n_tiles >= Int32(4), grid // n_tiles, Int32(0))
            tail_rbs = cutlass.select_(tail_rbs < route_blocks, tail_rbs, route_blocks)
            mid_lo = (route_blocks - tail_rbs) >> Int32(1)
            mid_hi = mid_lo + tail_rbs
            total_work = total_tiles + total_tiles
        else:
            mid_lo = route_blocks
            mid_hi = route_blocks
            total_work = total_tiles

        while found == Int32(0):
            raw_k = Int32(0)
            if plane == Int32(0):
                raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
            raw_k = Int32(_shfl_idx(Uint32(raw_k), Int32(0)))
            if raw_k >= total_work:
                found = Int32(1)
            else:
                if cutlass.const_expr(use_lpt):
                    want_single = (raw_k >= total_tiles).to(Int32)
                    k_in_pass = cutlass.select_(want_single != Int32(0), raw_k - total_tiles, raw_k)
                else:
                    want_single = Int32(-1)
                    k_in_pass = raw_k
                if cutlass.const_expr((not is_fc1) and slice_nt_c > 0):
                    s_nt = Int32(slice_nt_c)
                    slice_tiles = route_blocks * s_nt
                    s_id = k_in_pass // slice_tiles
                    rem = k_in_pass - s_id * slice_tiles
                    raw_rb = rem // s_nt
                    nt_in = rem - raw_rb * s_nt
                    nt_try = s_id * s_nt + nt_in
                else:
                    raw_rb = k_in_pass // n_tiles
                    nt_try = k_in_pass - raw_rb * n_tiles
                half_rb = raw_rb >> Int32(1)
                rb_try = cutlass.select_(
                    (raw_rb & Int32(1)) == Int32(0),
                    half_rb,
                    route_blocks - Int32(1) - half_rb,
                )
                comb = block_expert_ids[rb_try].to(Int32)

                zone_lo = Int32(0)
                zone_hi = route_blocks
                can_pair = Int32(1)
                if cutlass.const_expr(use_lpt):
                    if rb_try < mid_lo:
                        zone_lo = Int32(0)
                        zone_hi = mid_lo
                    elif rb_try >= mid_hi:
                        zone_lo = mid_hi
                        zone_hi = route_blocks
                    else:
                        zone_lo = rb_try
                        zone_hi = rb_try + Int32(1)
                        can_pair = Int32(0)

                is_head = Int32(1)
                rb1_try = Int32(-1)
                if can_pair != Int32(0):
                    pos_in_run = Int32(0)
                    base_rb = rb_try
                    scanning = Int32(1)
                    while scanning != Int32(0):
                        idx = base_rb - Int32(1) - plane
                        diff = Int32(1)
                        if idx >= zone_lo:
                            if block_expert_ids[idx].to(Int32) == comb:
                                diff = Int32(0)
                        m = _warp_ballot_i32(diff)
                        if m != Uint32(0):
                            pos_in_run = pos_in_run + _ctz_u32(m)
                            scanning = Int32(0)
                        else:
                            pos_in_run = pos_in_run + Int32(32)
                            base_rb = base_rb - Int32(32)
                    is_head = ((pos_in_run & Int32(1)) == Int32(0)).to(Int32)
                    if is_head != Int32(0):
                        if rb_try + Int32(1) < zone_hi:
                            if block_expert_ids[rb_try + Int32(1)].to(Int32) == comb:
                                rb1_try = rb_try + Int32(1)

                if is_head != Int32(0):
                    if cutlass.const_expr(use_lpt):
                        is_single = (rb1_try < Int32(0)).to(Int32)
                        pass_ok = (is_single == want_single).to(Int32)
                    else:
                        pass_ok = Int32(1)
                    if pass_ok != Int32(0):
                        if cutlass.const_expr(is_fc1):
                            gt, gl = self._ws_proj_tier(
                                comb, Int32(0), tier0_p0_experts, tier1_p0_experts,
                                descriptor_map, total_exp,
                            )
                            ut, ul = self._ws_proj_tier(
                                comb, Int32(1), tier0_p1_experts, tier1_p1_experts,
                                descriptor_map, total_exp,
                            )
                            valid_t = (gt >= Int32(0) and ut >= Int32(0)).to(Int32)
                        else:
                            gt, gl = self._ws_proj_tier(
                                comb, Int32(2), tier0_p0_experts, tier1_p0_experts,
                                descriptor_map, total_exp,
                            )
                            ut, ul = Int32(0), Int32(0)
                            valid_t = (gt >= Int32(0)).to(Int32)

                        if valid_t != Int32(0):
                            c_rb0 = rb_try
                            c_rb1 = rb1_try
                            c_nt = nt_try
                            c_comb = comb
                            c_t0 = gt
                            c_l0 = gl
                            c_t1 = ut
                            c_l1 = ul
                            found = Int32(1)
        return c_rb0, c_rb1, c_nt, c_comb, c_t0, c_l0, c_t1, c_l1

    @cute.jit
    def _r2_m128_tier_unit(
        self,
        is_fc1: cutlass.Constexpr,
        tier: Int32,
        t0_table: cute.Tensor,
        t1_table: cute.Tensor,
    ) -> Float32:
        """Per-tier output unit (guard-page safe: never touches inactive tier's table)."""
        u = Float32(0.0)
        if tier == Int32(0):
            u = (
                ld_global_nc_f32(get_ptr_as_int64(t0_table, Int64(0)) - Int64(4))
                if cutlass.const_expr(self.tier0.fc1.fitq_q)
                else Float32(self.tier0.fc1.fitq_output_unit if is_fc1 else self.tier0.fc2.fitq_output_unit)
            )
        else:
            u = (
                ld_global_nc_f32(get_ptr_as_int64(t1_table, Int64(0)) - Int64(4))
                if cutlass.const_expr(self.tier1.fc1.fitq_q)
                else Float32(self.tier1.fc1.fitq_output_unit if is_fc1 else self.tier1.fc2.fitq_output_unit)
            )
        return u

    # ------------------------------------------------------------------
    # Producer helpers: 16-row-gated a32 cp.async + B-lead 1D TMA
    # ------------------------------------------------------------------

    @cute.jit
    def _r2_m128_issue_a32_fc1(
        self,
        k_size: cutlass.Constexpr,
        a_dst: Int32,
        bar_a_full: Int32,
        r_base: Int32,
        has_u16: Int32,
        kb: Int32,
        proj: Int32,
        ptid: Int32,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        routes_smem: Int32,
    ):
        """Producer (128 threads): issue 16 or 32 rows x K128 INT8 + meta into a32 slot."""
        from .fitq_ws_a8 import _cp_async8_zfill, _cp_async16_zfill

        single_fc1_rot = self.ws_shared_rot or (not self.driver.activation_is_gated)
        fc1_projs = 1 if single_fc1_rot else 2
        a_src_base = get_ptr_as_int64(a_src, Int64(0))
        row_stride_b = Int64(fc1_projs * k_size)
        proj_off = Int64(0) if cutlass.const_expr(single_fc1_rot) else Int64(proj) * Int64(k_size)
        c = ptid & Int32(7)
        r0 = ptid >> Int32(3)
        kb_off = proj_off + Int64(kb) * Int64(128) + Int64(c) * Int64(16)

        for p_i in cutlass.range_constexpr(2):
            if cutlass.const_expr(p_i == 0) or has_u16 != Int32(0):
                r_loc = r0 + Int32(16 * p_i)
                r_full = r_base + r_loc
                rid = ld_shared_i32_relaxed(routes_smem + r_full * Int32(4))
                ok = (rid >= Int32(0)).to(Int32)
                safe_rid = cutlass.select_(ok != Int32(0), rid, Int32(0))
                if cutlass.const_expr(self.broadcast_suh):
                    if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0):
                        row_id = safe_rid >> Int32(int(math.log2(self.top_k)))
                    else:
                        row_id = safe_rid // Int32(self.top_k)
                else:
                    row_id = safe_rid
                _cp_async16_zfill(
                    a_dst + r_loc * Int32(128) + ((c ^ r_loc) & Int32(7)) * Int32(16),
                    a_src_base + Int64(row_id) * row_stride_b + kb_off,
                    ok * Int32(16),
                )

        if ptid < Int32(16) or (has_u16 != Int32(0) and ptid < Int32(32)):
            rid_m = ld_shared_i32_relaxed(routes_smem + (r_base + ptid) * Int32(4))
            ok_m = (rid_m >= Int32(0)).to(Int32)
            safe_rm = cutlass.select_(ok_m != Int32(0), rid_m, Int32(0))
            if cutlass.const_expr(self.broadcast_suh):
                if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0):
                    row_m = safe_rm >> Int32(int(math.log2(self.top_k)))
                else:
                    row_m = safe_rm // Int32(self.top_k)
            else:
                row_m = safe_rm
            meta_base = get_ptr_as_int64(a_meta_src, Int64(0))
            meta_row_b = Int64(fc1_projs * (k_size // 16))
            meta_proj_off = (
                Int64(0)
                if cutlass.const_expr(single_fc1_rot)
                else Int64(proj) * Int64(k_size // 16)
            )
            meta_src_addr = (
                meta_base
                + Int64(row_m) * meta_row_b
                + meta_proj_off
                + Int64(kb) * Int64(8)
            )
            _cp_async8_zfill(
                a_dst + Int32(32 * 128) + ptid * Int32(8),
                meta_src_addr,
                ok_m * Int32(8),
            )
        _cp_async_mbar_arrive_noinc(bar_a_full)

    @cute.jit
    def _r2_m128_issue_a32_fc2(
        self,
        k_size: cutlass.Constexpr,
        a_dst: Int32,
        bar_a_full: Int32,
        r_base: Int32,
        has_u16: Int32,
        kb: Int32,
        ptid: Int32,
        a_src: cute.Tensor,
        routes_smem: Int32,
    ):
        """Producer (128 threads): issue 16 or 32 rows x K128 INT8 FC2 activations + meta."""
        from .fitq_ws_a8 import _cp_async8_zfill, _cp_async16_zfill

        a_src_base = get_ptr_as_int64(a_src, Int64(0))
        row_stride_b = Int64((k_size + k_size // 16 + 15) & ~15)
        c = ptid & Int32(7)
        r0 = ptid >> Int32(3)
        kb_off = Int64(kb) * Int64(128) + Int64(c) * Int64(16)

        for p_i in cutlass.range_constexpr(2):
            if cutlass.const_expr(p_i == 0) or has_u16 != Int32(0):
                r_loc = r0 + Int32(16 * p_i)
                r_full = r_base + r_loc
                rid = ld_shared_i32_relaxed(routes_smem + r_full * Int32(4))
                ok = (rid >= Int32(0)).to(Int32)
                safe_rid = cutlass.select_(ok != Int32(0), rid, Int32(0))
                _cp_async16_zfill(
                    a_dst + r_loc * Int32(128) + ((c ^ r_loc) & Int32(7)) * Int32(16),
                    a_src_base + Int64(safe_rid) * row_stride_b + kb_off,
                    ok * Int32(16),
                )

        if ptid < Int32(16) or (has_u16 != Int32(0) and ptid < Int32(32)):
            rid_m = ld_shared_i32_relaxed(routes_smem + (r_base + ptid) * Int32(4))
            ok_m = (rid_m >= Int32(0)).to(Int32)
            safe_rm = cutlass.select_(ok_m != Int32(0), rid_m, Int32(0))
            meta_src_addr = (
                a_src_base
                + Int64(safe_rm) * row_stride_b
                + Int64(k_size)
                + Int64(kb) * Int64(8)
            )
            _cp_async8_zfill(
                a_dst + Int32(32 * 128) + ptid * Int32(8),
                meta_src_addr,
                ok_m * Int32(8),
            )
        _cp_async_mbar_arrive_noinc(bar_a_full)

    @cute.jit
    def _r2_m128_issue_bc_tma(
        self,
        lay: cutlass.Constexpr,
        base: Int32,
        slot: Int32,
        unit: Int32,
        wrow0: Int64,
        wstride: Int64,
        row_bytes: Int32,
        evict_b: Int32,
    ):
        """Producer (ptid==0): issue 4 K16 rows (= K64 x N256) via hardware 1D TMA."""
        bar = base + Int32(lay["bar_bc_full"]) + slot * Int32(_BARRIER_BYTES)
        dst = base + Int32(lay["bc_off"]) + slot * Int32(lay["bc_slot"])
        _mbar_arrive_expect_tx(bar, row_bytes * Int32(4))
        if evict_b != Int32(0):
            policy = create_l2_evict_first_policy()
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar_l2hint(
                    dst + Int32(q) * row_bytes, wrow0 + Int64(k16) * wstride, row_bytes, bar, policy
                )
        else:
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar(
                    dst + Int32(q) * row_bytes, wrow0 + Int64(k16) * wstride, row_bytes, bar
                )

    @cute.jit
    def _r2_m128_produce_fc1_proj(
        self,
        lay: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        inter_size: cutlass.Constexpr,
        base: Int32,
        ptid: Int32,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        routes_smem: Int32,
        proj: Int32,
        tier: Int32,
        local: Int32,
        nt: Int32,
        t0_w13: cute.Tensor,
        t1_w13: cute.Tensor,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        evict_b: Int32,
        mb_mask: Int32,
        a_step: Int32,
        bc_step: Int32,
    ):
        """Stream all K128 slabs of one FC1 projection into a32 + bc_k64 rings."""
        na = lay["a_stages"]
        nc = lay["bc_stages"]
        a32_slot = lay["a32_slot"]
        a_off = lay["a_off"]
        bar_a_full = lay["bar_a_full"]
        bar_a_empty = lay["bar_a_empty"]
        bar_bc_empty = lay["bar_bc_empty"]
        n_kblocks = k_size // 128

        wrow0 = Int64(0)
        wstride = Int64(0)
        row_bytes = Int32(0)
        if ptid == Int32(0):
            tw_p = Int32(self.ws_tile_words[0])
            wbase = get_ptr_as_int64(t0_w13, Int64(0))
            gcnt = tier0_gate_experts
            if cutlass.const_expr(self.ws_codes[0] != self.ws_codes[1]):
                if tier == Int32(1):
                    tw_p = Int32(self.ws_tile_words[1])
                    wbase = get_ptr_as_int64(t1_w13, Int64(0))
                    gcnt = tier1_gate_experts
            elif tier == Int32(1):
                wbase = get_ptr_as_int64(t1_w13, Int64(0))
                gcnt = tier1_gate_experts
            tu_p = tw_p.to(Int64)
            half_n16 = Int64(inter_size // 16)
            exp_u32 = Int64(k_size // 16) * half_n16 * tu_p
            first_u32 = (
                Int64(proj) * Int64(gcnt) * exp_u32
                + Int64(local) * exp_u32
                + Int64(nt) * Int64(lay["n16"]) * tu_p
            )
            wrow0 = wbase + first_u32 * Int64(4)
            wstride = half_n16 * tu_p * Int64(4)
            row_bytes = Int32(lay["n16"] * 4) * tw_p

        lead = min(nc, 2 * n_kblocks)
        if ptid == Int32(0):
            for u in cutlass.range_constexpr(lead):
                bslot = bc_step % Int32(nc)
                if bc_step >= Int32(nc):
                    _mbar_wait(
                        base + Int32(bar_bc_empty) + bslot * Int32(_BARRIER_BYTES),
                        ((bc_step // Int32(nc)) - Int32(1)) & Int32(1),
                    )
                self._r2_m128_issue_bc_tma(
                    lay, base, bslot, Int32(u), wrow0, wstride, row_bytes, evict_b,
                )
                bc_step += Int32(1)

        has_u0 = ((mb_mask & Int32(2)) != Int32(0)).to(Int32)
        has_q1 = ((mb_mask & Int32(0xC)) != Int32(0)).to(Int32)
        has_u1 = ((mb_mask & Int32(8)) != Int32(0)).to(Int32)
        has_q2 = ((mb_mask & Int32(0x30)) != Int32(0)).to(Int32)
        has_u2 = ((mb_mask & Int32(32)) != Int32(0)).to(Int32)
        has_q3 = ((mb_mask & Int32(0xC0)) != Int32(0)).to(Int32)
        has_u3 = ((mb_mask & Int32(128)) != Int32(0)).to(Int32)

        for kb in cutlass.range(n_kblocks, unroll=1):
            as0 = a_step % Int32(na)
            if a_step >= Int32(na):
                _mbar_wait(
                    base + Int32(bar_a_empty) + as0 * Int32(_BARRIER_BYTES),
                    ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                )
            self._r2_m128_issue_a32_fc1(
                k_size, base + Int32(a_off) + as0 * Int32(a32_slot),
                base + Int32(bar_a_full) + as0 * Int32(_BARRIER_BYTES),
                Int32(0), has_u0, kb, proj, ptid, a_src, a_meta_src, routes_smem,
            )
            a_step += Int32(1)

            if has_q1 != Int32(0):
                as1 = a_step % Int32(na)
                if a_step >= Int32(na):
                    _mbar_wait(
                        base + Int32(bar_a_empty) + as1 * Int32(_BARRIER_BYTES),
                        ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                    )
                self._r2_m128_issue_a32_fc1(
                    k_size, base + Int32(a_off) + as1 * Int32(a32_slot),
                    base + Int32(bar_a_full) + as1 * Int32(_BARRIER_BYTES),
                    Int32(32), has_u1, kb, proj, ptid, a_src, a_meta_src, routes_smem,
                )
                a_step += Int32(1)

            if has_q2 != Int32(0):
                as2 = a_step % Int32(na)
                if a_step >= Int32(na):
                    _mbar_wait(
                        base + Int32(bar_a_empty) + as2 * Int32(_BARRIER_BYTES),
                        ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                    )
                self._r2_m128_issue_a32_fc1(
                    k_size, base + Int32(a_off) + as2 * Int32(a32_slot),
                    base + Int32(bar_a_full) + as2 * Int32(_BARRIER_BYTES),
                    Int32(64), has_u2, kb, proj, ptid, a_src, a_meta_src, routes_smem,
                )
                a_step += Int32(1)

            if ptid == Int32(0):
                for bh in cutlass.range_constexpr(2):
                    u_b = kb * Int32(2) + Int32(lead + bh)
                    if u_b < Int32(2 * n_kblocks):
                        bslot = bc_step % Int32(nc)
                        if bc_step >= Int32(nc):
                            _mbar_wait(
                                base + Int32(bar_bc_empty) + bslot * Int32(_BARRIER_BYTES),
                                ((bc_step // Int32(nc)) - Int32(1)) & Int32(1),
                            )
                        self._r2_m128_issue_bc_tma(
                            lay, base, bslot, u_b, wrow0, wstride, row_bytes, evict_b,
                        )
                        bc_step += Int32(1)

            if has_q3 != Int32(0):
                as3 = a_step % Int32(na)
                if a_step >= Int32(na):
                    _mbar_wait(
                        base + Int32(bar_a_empty) + as3 * Int32(_BARRIER_BYTES),
                        ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                    )
                self._r2_m128_issue_a32_fc1(
                    k_size, base + Int32(a_off) + as3 * Int32(a32_slot),
                    base + Int32(bar_a_full) + as3 * Int32(_BARRIER_BYTES),
                    Int32(96), has_u3, kb, proj, ptid, a_src, a_meta_src, routes_smem,
                )
                a_step += Int32(1)

        return a_step, bc_step

    @cute.jit
    def _r2_m128_produce_fc2_proj(
        self,
        lay: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        base: Int32,
        ptid: Int32,
        a_src: cute.Tensor,
        routes_smem: Int32,
        tier: Int32,
        local: Int32,
        nt: Int32,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        evict_b: Int32,
        mb_mask: Int32,
        a_step: Int32,
        bc_step: Int32,
    ):
        """Stream all K128 slabs of FC2 into a32 + bc_k64 TMA rings with B-lead prefetch."""
        na = lay["a_stages"]
        nc = lay["bc_stages"]
        a32_slot = lay["a32_slot"]
        a_off = lay["a_off"]
        bar_a_full = lay["bar_a_full"]
        bar_a_empty = lay["bar_a_empty"]
        bar_bc_empty = lay["bar_bc_empty"]
        n_kblocks = k_size // 128

        wrow0 = Int64(0)
        wstride = Int64(0)
        row_bytes = Int32(0)
        if ptid == Int32(0):
            tw_p = Int32(self.ws_tile_words[0])
            wbase = get_ptr_as_int64(t0_w, Int64(0))
            if cutlass.const_expr(self.ws_codes[0] != self.ws_codes[1]):
                if tier == Int32(1):
                    tw_p = Int32(self.ws_tile_words[1])
                    wbase = get_ptr_as_int64(t1_w, Int64(0))
            elif tier == Int32(1):
                wbase = get_ptr_as_int64(t1_w, Int64(0))
            tu_p = tw_p.to(Int64)
            n16_total = Int64(n_total // 16)
            exp_u32 = Int64(k_size // 16) * n16_total * tu_p
            first_u32 = Int64(local) * exp_u32 + Int64(nt) * Int64(lay["n16"]) * tu_p
            wrow0 = wbase + first_u32 * Int64(4)
            wstride = n16_total * tu_p * Int64(4)
            row_bytes = Int32(lay["n16"] * 4) * tw_p

        lead = min(nc, 2 * n_kblocks)
        if ptid == Int32(0):
            for u in cutlass.range(lead, unroll=1):
                bslot = bc_step % Int32(nc)
                if bc_step >= Int32(nc):
                    _mbar_wait(
                        base + Int32(bar_bc_empty) + bslot * Int32(_BARRIER_BYTES),
                        ((bc_step // Int32(nc)) - Int32(1)) & Int32(1),
                    )
                self._r2_m128_issue_bc_tma(
                    lay, base, bslot, u, wrow0, wstride, row_bytes, evict_b,
                )
                bc_step += Int32(1)

        has_u0 = ((mb_mask & Int32(2)) != Int32(0)).to(Int32)
        has_q1 = ((mb_mask & Int32(0xC)) != Int32(0)).to(Int32)
        has_u1 = ((mb_mask & Int32(8)) != Int32(0)).to(Int32)
        has_q2 = ((mb_mask & Int32(0x30)) != Int32(0)).to(Int32)
        has_u2 = ((mb_mask & Int32(32)) != Int32(0)).to(Int32)
        has_q3 = ((mb_mask & Int32(0xC0)) != Int32(0)).to(Int32)
        has_u3 = ((mb_mask & Int32(128)) != Int32(0)).to(Int32)

        for kb in cutlass.range(n_kblocks, unroll=1):
            as0 = a_step % Int32(na)
            if a_step >= Int32(na):
                _mbar_wait(
                    base + Int32(bar_a_empty) + as0 * Int32(_BARRIER_BYTES),
                    ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                )
            self._r2_m128_issue_a32_fc2(
                k_size, base + Int32(a_off) + as0 * Int32(a32_slot),
                base + Int32(bar_a_full) + as0 * Int32(_BARRIER_BYTES),
                Int32(0), has_u0, kb, ptid, a_src, routes_smem,
            )
            a_step += Int32(1)

            if has_q1 != Int32(0):
                as1 = a_step % Int32(na)
                if a_step >= Int32(na):
                    _mbar_wait(
                        base + Int32(bar_a_empty) + as1 * Int32(_BARRIER_BYTES),
                        ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                    )
                self._r2_m128_issue_a32_fc2(
                    k_size, base + Int32(a_off) + as1 * Int32(a32_slot),
                    base + Int32(bar_a_full) + as1 * Int32(_BARRIER_BYTES),
                    Int32(32), has_u1, kb, ptid, a_src, routes_smem,
                )
                a_step += Int32(1)

            if has_q2 != Int32(0):
                as2 = a_step % Int32(na)
                if a_step >= Int32(na):
                    _mbar_wait(
                        base + Int32(bar_a_empty) + as2 * Int32(_BARRIER_BYTES),
                        ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                    )
                self._r2_m128_issue_a32_fc2(
                    k_size, base + Int32(a_off) + as2 * Int32(a32_slot),
                    base + Int32(bar_a_full) + as2 * Int32(_BARRIER_BYTES),
                    Int32(64), has_u2, kb, ptid, a_src, routes_smem,
                )
                a_step += Int32(1)

            if ptid == Int32(0):
                for bh in cutlass.range_constexpr(2):
                    u_b = kb * Int32(2) + Int32(lead + bh)
                    if u_b < Int32(2 * n_kblocks):
                        bslot = bc_step % Int32(nc)
                        if bc_step >= Int32(nc):
                            _mbar_wait(
                                base + Int32(bar_bc_empty) + bslot * Int32(_BARRIER_BYTES),
                                ((bc_step // Int32(nc)) - Int32(1)) & Int32(1),
                            )
                        self._r2_m128_issue_bc_tma(
                            lay, base, bslot, u_b, wrow0, wstride, row_bytes, evict_b,
                        )
                        bc_step += Int32(1)

            if has_q3 != Int32(0):
                as3 = a_step % Int32(na)
                if a_step >= Int32(na):
                    _mbar_wait(
                        base + Int32(bar_a_empty) + as3 * Int32(_BARRIER_BYTES),
                        ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                    )
                self._r2_m128_issue_a32_fc2(
                    k_size, base + Int32(a_off) + as3 * Int32(a32_slot),
                    base + Int32(bar_a_full) + as3 * Int32(_BARRIER_BYTES),
                    Int32(96), has_u3, kb, ptid, a_src, routes_smem,
                )
                a_step += Int32(1)

        return a_step, bc_step

    # ------------------------------------------------------------------
    # Consumer helpers: singleton fast path + multi-mb cached + B-before-A-wait
    # ------------------------------------------------------------------

    def _r2_m128_use_lean(self, tier_idx: int) -> bool:
        ovr_val = getattr(self, "_r2_m128_lean_ovr", None)
        if ovr_val is not None:
            return bool(ovr_val)
        # 232 consumer regs hold lean=False across all flat codes and all scored pairs (incl. 4+5 & 3.5+4.5);
        # only ultra-asymmetric info pairs mixing low-bit (<=1.75b) with wide fq5 need lean=True on fq5.
        return bool(
            self.ws_codes[0] != self.ws_codes[1]
            and self.ws_wide_tiers[tier_idx]
            and min(self.ws_tile_words) <= 14
        )

    @cute.jit
    def _r2_m128_consume_mb_cached(
        self,
        mb_c: cutlass.Constexpr,
        row_off_c: cutlass.Constexpr,
        tier_wide: cutlass.Constexpr,
        facc: cute.Tensor,
        b_reg: cute.Tensor,
        a_base: Int32,
        meta_q: Int32,
        lane: Int32,
    ):
        """Compute one 16-row M-block using local ``iacc[4,4]`` + pipelined LDSM."""
        iacc = cute.make_rmem_tensor((4, 4), Uint32)
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)
        row = Int32(row_off_c) + lrow

        ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
            a_base + row * Int32(128) + ((lchunk ^ row) & Int32(7)) * Int32(16)
        )
        c1 = Int32(2) + lchunk
        nr0, nr1, nr2, nr3 = ldmatrix_m8n8x4_b16(
            a_base + row * Int32(128) + ((c1 ^ row) & Int32(7)) * Int32(16)
        )

        for n in cutlass.range_constexpr(4):
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                magic, magic, magic, magic, ar0, ar1, ar2, ar3, b_reg[0, n, 0], b_reg[0, n, 1]
            )
            iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3
        c2 = Int32(4) + lchunk
        ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
            a_base + row * Int32(128) + ((c2 ^ row) & Int32(7)) * Int32(16)
        )

        for n in cutlass.range_constexpr(4):
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3],
                nr0, nr1, nr2, nr3, b_reg[1, n, 0], b_reg[1, n, 1],
            )
            iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3
        c3 = Int32(6) + lchunk
        nr0, nr1, nr2, nr3 = ldmatrix_m8n8x4_b16(
            a_base + row * Int32(128) + ((c3 ^ row) & Int32(7)) * Int32(16)
        )

        rs_r = Int32(row_off_c) + (lane >> Int32(2))
        if cutlass.const_expr(tier_wide):
            su0, ru0 = ld_shared_v2_u32(meta_q + rs_r * Int32(8))
            su1, ru1 = ld_shared_v2_u32(meta_q + (rs_r + Int32(8)) * Int32(8))
            s0, s1 = u32_as_f32(su0), u32_as_f32(su1)
        else:
            s0 = u32_as_f32(ld_shared_u32(meta_q + rs_r * Int32(8)))
            s1 = u32_as_f32(ld_shared_u32(meta_q + (rs_r + Int32(8)) * Int32(8)))

        for n in cutlass.range_constexpr(4):
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3],
                ar0, ar1, ar2, ar3, b_reg[2, n, 0], b_reg[2, n, 1],
            )
            iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3

        for n in cutlass.range_constexpr(4):
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3],
                nr0, nr1, nr2, nr3, b_reg[3, n, 0], b_reg[3, n, 1],
            )
            if cutlass.const_expr(tier_wide):
                d0, d1 = d0 + d0 - magic - ru0, d1 + d1 - magic - ru0
                d2, d3 = d2 + d2 - magic - ru1, d3 + d3 - magic - ru1
            iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3
        for n in cutlass.range_constexpr(4):
            facc[mb_c, n, 0], facc[mb_c, n, 1], facc[mb_c, n, 2], facc[mb_c, n, 3] = _a8_rescale_x4(
                facc[mb_c, n, 0], facc[mb_c, n, 1], facc[mb_c, n, 2], facc[mb_c, n, 3],
                iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3], s0, s1,
            )

    @cute.jit
    def _r2_m128_consume_mb0_step(
        self,
        tier_idx: cutlass.Constexpr,
        lay: cutlass.Constexpr,
        save_b_reg: cutlass.Constexpr,
        facc: cute.Tensor,
        b_reg,
        t_consts,
        base: Int32,
        a_base: Int32,
        bar_a_full_addr: Int32,
        a_phase: Int32,
        bc0: Int32,
        bc1: Int32,
        slot0: Int32,
        slot1: Int32,
        bc_step: Int32,
        t_off0: Int32,
        lane: Int32,
    ):
        """Compute mb=0 with B-decode-before-A-wait pipelining; optionally cache decoded B in ``b_reg``."""
        iacc = cute.make_rmem_tensor((4, 4), Uint32)
        nc = lay["bc_stages"]
        bar_bc_full = lay["bar_bc_full"]
        bar_bc_empty = lay["bar_bc_empty"]
        kind = self.ws_codes[tier_idx]
        tile_bytes = 4 * self.ws_tile_words[tier_idx]
        tier_wide = bool(self.ws_wide_tiers[tier_idx])
        b_row_bytes = lay["n16"] * tile_bytes
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)
        t_off1 = t_off0 + Int32(tile_bytes)
        meta_q = a_base + Int32(32 * 128)

        # Overlap (ks=0, jj=0) weight SMEM load + decode with A cp.async arrival!
        w_pair = fitq_a8_load_pair(
            bc0, bc0 + Int32(b_row_bytes), t_off0, t_consts, kind, prefer_lds4=True
        )
        b0_0, b1_0, b0_1, b1_1 = fitq_a8_decode_pair_s8(w_pair, t_consts, kind, prefer_lds4=True)
        _mbar_wait(bar_a_full_addr, a_phase)

        for ks in cutlass.range_constexpr(4):
            q0 = 2 * ks
            ra0 = (bc0 if cutlass.const_expr(q0 < 4) else bc1) + Int32((q0 % 4) * b_row_bytes)
            ra1 = ra0 + Int32(b_row_bytes)
            c_k = Int32(2 * ks) + lchunk
            ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
                a_base + lrow * Int32(128) + ((c_k ^ lrow) & Int32(7)) * Int32(16)
            )
            if cutlass.const_expr(ks > 0):
                b0_0, b1_0, b0_1, b1_1 = fitq_a8_decode_pair_s8(
                    w_pair, t_consts, kind, prefer_lds4=True
                )
            if cutlass.const_expr(save_b_reg):
                b_reg[ks, 0, 0], b_reg[ks, 0, 1] = b0_0, b0_1
                b_reg[ks, 1, 0], b_reg[ks, 1, 1] = b1_0, b1_1

            w_pair = fitq_a8_load_pair(ra0, ra1, t_off1, t_consts, kind, prefer_lds4=True)

            for h in cutlass.range_constexpr(2):
                if cutlass.const_expr(ks == 0):
                    ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                else:
                    ic0, ic1, ic2, ic3 = iacc[h, 0], iacc[h, 1], iacc[h, 2], iacc[h, 3]
                bw0 = b0_0 if cutlass.const_expr(h == 0) else b1_0
                bw1 = b0_1 if cutlass.const_expr(h == 0) else b1_1
                d0, d1, d2, d3 = imma_m16n8k32_s8(
                    ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, bw0, bw1
                )
                iacc[h, 0], iacc[h, 1], iacc[h, 2], iacc[h, 3] = d0, d1, d2, d3

            c0_0, c1_0, c0_1, c1_1 = fitq_a8_decode_pair_s8(w_pair, t_consts, kind, prefer_lds4=True)
            if cutlass.const_expr(save_b_reg):
                b_reg[ks, 2, 0], b_reg[ks, 2, 1] = c0_0, c0_1
                b_reg[ks, 3, 0], b_reg[ks, 3, 1] = c1_0, c1_1

            if cutlass.const_expr(ks == 1):
                _fence_proxy_async_shared_cta()
                _mbar_arrive(base + Int32(bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                _mbar_wait(
                    base + Int32(bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                    ((bc_step + Int32(1)) // Int32(nc)) & Int32(1),
                )
            if cutlass.const_expr(ks < 3):
                nq0 = 2 * (ks + 1)
                nra0 = (bc0 if cutlass.const_expr(nq0 < 4) else bc1) + Int32((nq0 % 4) * b_row_bytes)
                w_pair = fitq_a8_load_pair(
                    nra0, nra0 + Int32(b_row_bytes), t_off0, t_consts, kind, prefer_lds4=True
                )
            else:
                _fence_proxy_async_shared_cta()
                _mbar_arrive(base + Int32(bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))

            for h in cutlass.range_constexpr(2):
                n = 2 + h
                if cutlass.const_expr(ks == 0):
                    ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                else:
                    ic0, ic1, ic2, ic3 = iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3]
                bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                d0, d1, d2, d3 = imma_m16n8k32_s8(
                    ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, bw0, bw1
                )
                iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3

        rs_a = lane >> Int32(2)
        if cutlass.const_expr(tier_wide):
            su0, ru0 = ld_shared_v2_u32(meta_q + rs_a * Int32(8))
            su1, ru1 = ld_shared_v2_u32(meta_q + (rs_a + Int32(8)) * Int32(8))
            s0_a = u32_as_f32(su0)
            s1_a = u32_as_f32(su1)
            for n in cutlass.range_constexpr(4):
                d0, d1 = iacc[n, 0], iacc[n, 1]
                d2, d3 = iacc[n, 2], iacc[n, 3]
                d0, d1 = d0 + d0 - magic - ru0, d1 + d1 - magic - ru0
                d2, d3 = d2 + d2 - magic - ru1, d3 + d3 - magic - ru1
                facc[0, n, 0], facc[0, n, 1], facc[0, n, 2], facc[0, n, 3] = _a8_rescale_x4(
                    facc[0, n, 0], facc[0, n, 1], facc[0, n, 2], facc[0, n, 3],
                    d0, d1, d2, d3, s0_a, s1_a,
                )
        else:
            s0_a = u32_as_f32(ld_shared_u32(meta_q + rs_a * Int32(8)))
            s1_a = u32_as_f32(ld_shared_u32(meta_q + (rs_a + Int32(8)) * Int32(8)))
            for n in cutlass.range_constexpr(4):
                facc[0, n, 0], facc[0, n, 1], facc[0, n, 2], facc[0, n, 3] = _a8_rescale_x4(
                    facc[0, n, 0], facc[0, n, 1], facc[0, n, 2], facc[0, n, 3],
                    iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3], s0_a, s1_a,
                )

    @cute.jit
    def _r2_m128_consume_proj(
        self,
        tier_idx: cutlass.Constexpr,
        lay: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        facc: cute.Tensor,
        base: Int32,
        hdr: Int32,
        tid: Int32,
        w_n: Int32,
        lane: Int32,
        a_step: Int32,
        bc_step_start: Int32,
        fence_a: cutlass.Constexpr = False,
    ):
        """Consumer: run one M=128/M=64/M=16 projection from async a32 + bc_k64 rings."""
        na = lay["a_stages"]
        nc = lay["bc_stages"]
        a32_slot = lay["a32_slot"]
        bc_slot = lay["bc_slot"]
        a_off = lay["a_off"]
        bc_off = lay["bc_off"]
        bar_a_full = lay["bar_a_full"]
        bar_a_empty = lay["bar_a_empty"]
        bar_bc_full = lay["bar_bc_full"]
        tier_wide = bool(self.ws_wide_tiers[tier_idx])
        kind = self.ws_codes[tier_idx]
        tile_bytes = 4 * self.ws_tile_words[tier_idx]
        t_off0 = (w_n * Int32(2)) * Int32(tile_bytes)
        n_kblocks = k_size // 128

        mb_mask = ld_shared_i32_relaxed(hdr + Int32(32))
        for mb in cutlass.range_constexpr(8):
            for n in cutlass.range_constexpr(4):
                for e in cutlass.range_constexpr(4):
                    facc[mb, n, e] = Float32(0.0)

        t_consts = fitq_a8_tier_consts(
            lane, kind, lean=self._r2_m128_use_lean(tier_idx), prefer_lds4=True
        )
        bc_step = bc_step_start

        if mb_mask == Int32(1):
            # Singleton fast path (<=16 rows): zero b_reg[32] staging, 1 quarter, 1 mb!
            for _kb in cutlass.range(n_kblocks, unroll=1):
                slot0 = bc_step % Int32(nc)
                slot1 = (bc_step + Int32(1)) % Int32(nc)
                as0 = a_step % Int32(na)
                _mbar_wait(
                    base + Int32(bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                    (bc_step // Int32(nc)) & Int32(1),
                )
                a0_base = base + Int32(a_off) + as0 * Int32(a32_slot)
                bc0 = base + Int32(bc_off) + slot0 * Int32(bc_slot)
                bc1 = base + Int32(bc_off) + slot1 * Int32(bc_slot)
                self._r2_m128_consume_mb0_step(
                    tier_idx, lay, False, facc, None, t_consts, base, a0_base,
                    base + Int32(bar_a_full) + as0 * Int32(_BARRIER_BYTES),
                    (a_step // Int32(na)) & Int32(1),
                    bc0, bc1, slot0, slot1, bc_step, t_off0, lane,
                )
                if cutlass.const_expr(fence_a):
                    _fence_proxy_async_shared_cta()
                _mbar_arrive(base + Int32(bar_a_empty) + as0 * Int32(_BARRIER_BYTES))
                a_step += Int32(1)
                bc_step += Int32(2)
        else:
            b_reg = cute.make_rmem_tensor((4, 4, 2), Uint32)
            for _kb in cutlass.range(n_kblocks, unroll=1):
                slot0 = bc_step % Int32(nc)
                slot1 = (bc_step + Int32(1)) % Int32(nc)
                as0 = a_step % Int32(na)
                _mbar_wait(
                    base + Int32(bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                    (bc_step // Int32(nc)) & Int32(1),
                )
                a0_base = base + Int32(a_off) + as0 * Int32(a32_slot)
                bc0 = base + Int32(bc_off) + slot0 * Int32(bc_slot)
                bc1 = base + Int32(bc_off) + slot1 * Int32(bc_slot)
                self._r2_m128_consume_mb0_step(
                    tier_idx, lay, True, facc, b_reg, t_consts, base, a0_base,
                    base + Int32(bar_a_full) + as0 * Int32(_BARRIER_BYTES),
                    (a_step // Int32(na)) & Int32(1),
                    bc0, bc1, slot0, slot1, bc_step, t_off0, lane,
                )
                if (mb_mask & Int32(2)) != Int32(0):
                    self._r2_m128_consume_mb_cached(
                        1, 16, tier_wide, facc, b_reg, a0_base, a0_base + Int32(32 * 128), lane
                    )
                if cutlass.const_expr(fence_a):
                    _fence_proxy_async_shared_cta()
                _mbar_arrive(base + Int32(bar_a_empty) + as0 * Int32(_BARRIER_BYTES))
                a_step += Int32(1)
                bc_step += Int32(2)

                if (mb_mask & Int32(0xC)) != Int32(0):
                    as1 = a_step % Int32(na)
                    _mbar_wait(
                        base + Int32(bar_a_full) + as1 * Int32(_BARRIER_BYTES),
                        (a_step // Int32(na)) & Int32(1),
                    )
                    a1_base = base + Int32(a_off) + as1 * Int32(a32_slot)
                    if (mb_mask & Int32(4)) != Int32(0):
                        self._r2_m128_consume_mb_cached(
                            2, 0, tier_wide, facc, b_reg, a1_base, a1_base + Int32(32 * 128), lane
                        )
                    if (mb_mask & Int32(8)) != Int32(0):
                        self._r2_m128_consume_mb_cached(
                            3, 16, tier_wide, facc, b_reg, a1_base, a1_base + Int32(32 * 128), lane
                        )
                    if cutlass.const_expr(fence_a):
                        _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_a_empty) + as1 * Int32(_BARRIER_BYTES))
                    a_step += Int32(1)

                if (mb_mask & Int32(0x30)) != Int32(0):
                    as2 = a_step % Int32(na)
                    _mbar_wait(
                        base + Int32(bar_a_full) + as2 * Int32(_BARRIER_BYTES),
                        (a_step // Int32(na)) & Int32(1),
                    )
                    a2_base = base + Int32(a_off) + as2 * Int32(a32_slot)
                    if (mb_mask & Int32(16)) != Int32(0):
                        self._r2_m128_consume_mb_cached(
                            4, 0, tier_wide, facc, b_reg, a2_base, a2_base + Int32(32 * 128), lane
                        )
                    if (mb_mask & Int32(32)) != Int32(0):
                        self._r2_m128_consume_mb_cached(
                            5, 16, tier_wide, facc, b_reg, a2_base, a2_base + Int32(32 * 128), lane
                        )
                    if cutlass.const_expr(fence_a):
                        _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_a_empty) + as2 * Int32(_BARRIER_BYTES))
                    a_step += Int32(1)

                if (mb_mask & Int32(0xC0)) != Int32(0):
                    as3 = a_step % Int32(na)
                    _mbar_wait(
                        base + Int32(bar_a_full) + as3 * Int32(_BARRIER_BYTES),
                        (a_step // Int32(na)) & Int32(1),
                    )
                    a3_base = base + Int32(a_off) + as3 * Int32(a32_slot)
                    if (mb_mask & Int32(64)) != Int32(0):
                        self._r2_m128_consume_mb_cached(
                            6, 0, tier_wide, facc, b_reg, a3_base, a3_base + Int32(32 * 128), lane
                        )
                    if (mb_mask & Int32(128)) != Int32(0):
                        self._r2_m128_consume_mb_cached(
                            7, 16, tier_wide, facc, b_reg, a3_base, a3_base + Int32(32 * 128), lane
                        )
                    if cutlass.const_expr(fence_a):
                        _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_a_empty) + as3 * Int32(_BARRIER_BYTES))
                    a_step += Int32(1)

        return a_step

    # ------------------------------------------------------------------
    # M=128 FC1 epilogues (16-row mb_mask + optional 4 KiB up_tmp ping-pong)
    # ------------------------------------------------------------------

    @cute.jit
    def _r2_m128_store_gate_smem(
        self,
        lay: cutlass.Constexpr,
        facc: cute.Tensor,
        w_n: Int32,
        lane: Int32,
        base: Int32,
        mb_mask: Int32,
        gscale: Float32,
        gate_row_scales: Int64,
    ):
        from .fitq_ws_a8 import (
            _f32_to_bf16_ceil,
            _f32x4_to_s10x4,
            _fmax_abs_f32,
            _rcp_approx_div_f32,
            _st_shared_u16,
        )

        q = lane & Int32(3)
        if cutlass.const_expr(bool(lay["use_fp16_gate"])):
            sc_col = w_n * Int32(32) + Int32(4) * q
            g0s0, g0s1 = self._fitq_load_pair(gate_row_scales, Int64(sc_col))
            g0s2, g0s3 = self._fitq_load_pair(gate_row_scales, Int64(sc_col + Int32(2)))
            g1s0, g1s1 = self._fitq_load_pair(gate_row_scales, Int64(sc_col + Int32(16)))
            g1s2, g1s3 = self._fitq_load_pair(gate_row_scales, Int64(sc_col + Int32(18)))
            g0s0, g0s1 = g0s0 * gscale, g0s1 * gscale
            g0s2, g0s3 = g0s2 * gscale, g0s3 * gscale
            g1s0, g1s1 = g1s0 * gscale, g1s1 * gscale
            g1s2, g1s3 = g1s2 * gscale, g1s3 * gscale
            r_stm = lane & Int32(7)
            c16_swz = (w_n * Int32(4) + (lane >> Int32(3))) ^ r_stm
            gate_base = base + Int32(lay["gate_off"]) + c16_swz * Int32(16)
            for mb in cutlass.range_constexpr(8):
                if (mb_mask & Int32(1 << mb)) != Int32(0):
                    for rh in cutlass.range_constexpr(2):
                        w0 = pack_f32x2_to_f16x2(
                            facc[mb, 0, 2 * rh] * g0s0, facc[mb, 1, 2 * rh] * g0s1
                        )
                        w1 = pack_f32x2_to_f16x2(
                            facc[mb, 0, 2 * rh + 1] * g0s2, facc[mb, 1, 2 * rh + 1] * g0s3
                        )
                        w2 = pack_f32x2_to_f16x2(
                            facc[mb, 2, 2 * rh] * g1s0, facc[mb, 3, 2 * rh] * g1s1
                        )
                        w3 = pack_f32x2_to_f16x2(
                            facc[mb, 2, 2 * rh + 1] * g1s2, facc[mb, 3, 2 * rh + 1] * g1s3
                        )
                        r_row = Int32(16 * mb + 8 * rh) + r_stm
                        _stmatrix_m8n8x4_b16(gate_base + r_row * Int32(512), w0, w1, w2, w3)
        else:
            b0 = q & Int32(1)
            b1 = q >> Int32(1)
            row_in_8 = lane >> Int32(2)
            hi_base = base + Int32(lay["gate_hi_off"]) + w_n * Int32(32) + q * Int32(8)
            lo_base = base + Int32(lay["gate_lo_off"])
            sc_base = base + Int32(lay["gate_sc_off"])
            for mb in cutlass.range_constexpr(8):
                if (mb_mask & Int32(1 << mb)) != Int32(0):
                    for rh in cutlass.range_constexpr(2):
                        row = Int32(16 * mb + 8 * rh) + row_in_8
                        x0, x1 = facc[mb, 0, 2 * rh], facc[mb, 1, 2 * rh]
                        x2, x3 = facc[mb, 0, 2 * rh + 1], facc[mb, 1, 2 * rh + 1]
                        x4, x5 = facc[mb, 2, 2 * rh], facc[mb, 3, 2 * rh]
                        x6, x7 = facc[mb, 2, 2 * rh + 1], facc[mb, 3, 2 * rh + 1]
                        amax = _fmax_abs_f32(Float32(0.0), x0)
                        amax = _fmax_abs_f32(amax, x1)
                        amax = _fmax_abs_f32(amax, x2)
                        amax = _fmax_abs_f32(amax, x3)
                        amax = _fmax_abs_f32(amax, x4)
                        amax = _fmax_abs_f32(amax, x5)
                        amax = _fmax_abs_f32(amax, x6)
                        amax = _fmax_abs_f32(amax, x7)
                        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                        sc_u16, sc_f32 = _f32_to_bf16_ceil(amax * Float32(_INV_511))
                        inv = _rcp_approx_div_f32(Float32(0.999996), sc_f32)
                        p0, lo0 = _f32x4_to_s10x4(x0, x1, x2, x3, inv)
                        p1, lo1 = _f32x4_to_s10x4(x4, x5, x6, x7, inv)
                        hi0, hi1 = fitq2_s10_transpose_hi(p0, p1, b0, b1)
                        qsh = Uint32(q * Int32(8))
                        lo0_w = lo0 << qsh
                        lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=1)
                        lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=2)
                        lo1_w = lo1 << qsh
                        lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=1)
                        lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=2)
                        st_shared_v2_u32_a8(hi_base + row * Int32(256), hi0, hi1)
                        if q == Int32(0):
                            g_idx = row * Int32(8) + w_n
                            st_shared_v2_u32_a8(lo_base + g_idx * Int32(8), lo0_w, lo1_w)
                            _st_shared_u16(sc_base + g_idx * Int32(2), sc_u16)

    @cute.jit
    def _r2_m128_act_store_smem(
        self,
        lay: cutlass.Constexpr,
        facc: cute.Tensor,
        tid: Int32,
        w_n: Int32,
        lane: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        expert: Int32,
        gscale: Float32,
        gate_row_scales: Int64,
        uscale: Float32,
        up_row_scales: Int64,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace,
    ):
        from .fitq_ws_a8 import (
            _fast_sigmoid_f32,
            _had128_quad_unscaled_branchless,
            _ld_shared_bf16_as_f32,
            _s10x4_scaled_to_f32x4,
            _warp_all_i32,
        )

        q = lane & Int32(3)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        half_idx = w_n >> Int32(2)
        w_in_half = w_n & Int32(3)
        routes_smem = hdr + Int32(64)
        mb_mask = ld_shared_i32_relaxed(hdr + Int32(32))

        sc_col = w_n * Int32(32) + Int32(4) * q
        u0s0, u0s1 = self._fitq_load_pair(up_row_scales, Int64(sc_col))
        u0s2, u0s3 = self._fitq_load_pair(up_row_scales, Int64(sc_col + Int32(2)))
        u1s0, u1s1 = self._fitq_load_pair(up_row_scales, Int64(sc_col + Int32(16)))
        u1s2, u1s3 = self._fitq_load_pair(up_row_scales, Int64(sc_col + Int32(18)))
        u0s0, u0s1 = u0s0 * uscale, u0s1 * uscale
        u0s2, u0s3 = u0s2 * uscale, u0s3 * uscale
        u1s0, u1s1 = u1s0 * uscale, u1s1 * uscale
        u1s2, u1s3 = u1s2 * uscale, u1s3 * uscale
        up_f16 = cute.make_rmem_tensor((8, 2, 4), Uint32)
        for mb in cutlass.range_constexpr(8):
            for rh in cutlass.range_constexpr(2):
                up_f16[mb, rh, 0] = pack_f32x2_to_f16x2(
                    facc[mb, 0, 2 * rh] * u0s0, facc[mb, 1, 2 * rh] * u0s1
                )
                up_f16[mb, rh, 1] = pack_f32x2_to_f16x2(
                    facc[mb, 0, 2 * rh + 1] * u0s2, facc[mb, 1, 2 * rh + 1] * u0s3
                )
                up_f16[mb, rh, 2] = pack_f32x2_to_f16x2(
                    facc[mb, 2, 2 * rh] * u1s0, facc[mb, 3, 2 * rh] * u1s1
                )
                up_f16[mb, rh, 3] = pack_f32x2_to_f16x2(
                    facc[mb, 2, 2 * rh + 1] * u1s2, facc[mb, 3, 2 * rh + 1] * u1s3
                )

        if tid < Int32(128):
            mb_t = tid >> Int32(4)
            if (mb_mask & (Int32(1) << mb_t)) != Int32(0):
                topk_w_ptr = get_ptr_as_int64(topk_weights, Int64(0))
                rt_w = ld_shared_i32_relaxed(routes_smem + tid * Int32(4))
                if rt_w >= Int32(0):
                    _st_shared_u32_m128(
                        base + Int32(lay["wt_off"]) + tid * Int32(4),
                        ld_global_nc_u32(topk_w_ptr + Int64(rt_w) * Int64(4)),
                    )
                else:
                    _st_shared_u32_m128(base + Int32(lay["wt_off"]) + tid * Int32(4), Uint32(0))

        act_col0 = nt * Int32(256) + half_idx * Int32(128) + lane * Int32(4)
        act_kb = nt * Int32(2) + half_idx
        isz_i64 = Int64(self.intermediate_size)
        rot_row = Int64(3 * self.intermediate_size)
        s_base = Int64(expert) * rot_row + Int64(act_col0)
        svg_01, svg_23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_base))
        svu_01, svu_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, s_base + isz_i64)
        )
        sd_01, sd_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, s_base + isz_i64 + isz_i64)
        )
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        if cutlass.const_expr(self.driver.activation_is_situ):
            beta = Float32(SITU_DEFAULT_BETA)
            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
            inv_beta = Float32(1.0 / SITU_DEFAULT_BETA)

        act_row_stride_c = (self.intermediate_size + self.intermediate_size // 16 + 15) & ~15
        act_base_ptr = get_ptr_as_int64(c_out, Int64(0))
        act_col_ptr = act_base_ptr + Int64(act_col0)
        act_meta_ptr = act_base_ptr + isz_i64 + Int64(act_kb) * Int64(8)
        tok_exp_base = self._ws_base(workspace) + self._ws_token_offset(workspace)

        r_stm = lane & Int32(7)
        up_c16 = (w_n * Int32(4) + (lane >> Int32(3))) ^ r_stm
        lane_c16 = half_idx * Int32(16) + (lane >> Int32(1))
        lane_sub8 = (lane & Int32(1)) * Int32(8)

        use_fp16 = bool(lay["use_fp16_gate"])

        if cutlass.const_expr(not use_fp16):
            gate_hi_col = half_idx * Int32(128) + lane * Int32(4)
            gs0_s, gs1_s = self._fitq_load_pair(gate_row_scales, Int64(gate_hi_col))
            gs2_s, gs3_s = self._fitq_load_pair(gate_row_scales, Int64(gate_hi_col) + Int64(2))
            gs0_s, gs1_s = gs0_s * gscale, gs1_s * gscale
            gs2_s, gs3_s = gs2_s * gscale, gs3_s * gscale

        for mb in cutlass.range_constexpr(8):
            if (mb_mask & Int32(1 << mb)) != Int32(0):
                if cutlass.const_expr(not use_fp16):
                    mb_buf = base + Int32(lay["gate_hi_off"] + 16 * mb * 256)
                    ghi_00 = ld_shared_u32(mb_buf + gate_hi_col + w_in_half * Int32(256))
                    ghi_01 = ld_shared_u32(mb_buf + gate_hi_col + (w_in_half + Int32(4)) * Int32(256))
                    ghi_10 = ld_shared_u32(mb_buf + gate_hi_col + (w_in_half + Int32(8)) * Int32(256))
                    ghi_11 = ld_shared_u32(mb_buf + gate_hi_col + (w_in_half + Int32(12)) * Int32(256))
                    _consumer_bar_sync()
                for rh in cutlass.range_constexpr(2):
                    use_retired_pp = use_fp16 and (mb >= 1)
                    if cutlass.const_expr(use_retired_pp):
                        # Zero-extra-SMEM ping-pong into retired gate[0..7] (rh=0) / gate[8..15] (rh=1):
                        # halves mb>=1 epilogue barriers (32 -> 18) and drops gate preload registers.
                        up_buf = base + Int32(lay["gate_off"] + (8 * rh) * 512)
                        gate_slab = base + Int32(lay["gate_off"] + (16 * mb + 8 * rh) * 512)
                    elif cutlass.const_expr(use_fp16):
                        up_buf = base + Int32(lay["gate_off"] + (16 * mb + 8 * rh) * 512)
                        r0_8 = w_in_half
                        r1_8 = w_in_half + Int32(4)
                        g0_01, g0_23 = ld_shared_v2_u32(
                            up_buf + r0_8 * Int32(512) + (lane_c16 ^ r0_8) * Int32(16) + lane_sub8
                        )
                        g1_01, g1_23 = ld_shared_v2_u32(
                            up_buf + r1_8 * Int32(512) + (lane_c16 ^ r1_8) * Int32(16) + lane_sub8
                        )
                        _consumer_bar_sync()
                    else:
                        up_buf = mb_buf
                        if cutlass.const_expr(rh == 1):
                            _consumer_bar_sync()
                    _stmatrix_m8n8x4_b16(
                        up_buf + r_stm * Int32(512) + up_c16 * Int32(16),
                        up_f16[mb, rh, 0], up_f16[mb, rh, 1], up_f16[mb, rh, 2], up_f16[mb, rh, 3],
                    )
                    _consumer_bar_sync()
                    for rr in cutlass.range_constexpr(2):
                        r_in_8 = w_in_half + Int32(rr * 4)
                        r_full = Int32(16 * mb + 8 * rh) + r_in_8
                        route = ld_shared_i32_relaxed(routes_smem + r_full * Int32(4))
                        if _warp_all_i32((route >= Int32(0)).to(Int32)) != Int32(0):
                            swz_off = (lane_c16 ^ r_in_8) * Int32(16) + lane_sub8
                            if cutlass.const_expr(use_retired_pp):
                                gp01, gp23 = ld_shared_v2_u32(
                                    gate_slab + r_in_8 * Int32(512) + swz_off
                                )
                                gp01, gp23 = fitq2_a16_unpermute_quad_f16x2(gp01, gp23, lane)
                                g0, g1 = f16x2_to_f32x2(gp01)
                                g2, g3 = f16x2_to_f32x2(gp23)
                            elif cutlass.const_expr(use_fp16):
                                gp01 = g0_01 if cutlass.const_expr(rr == 0) else g1_01
                                gp23 = g0_23 if cutlass.const_expr(rr == 0) else g1_23
                                gp01, gp23 = fitq2_a16_unpermute_quad_f16x2(gp01, gp23, lane)
                                g0, g1 = f16x2_to_f32x2(gp01)
                                g2, g3 = f16x2_to_f32x2(gp23)
                            else:
                                g_hi = (
                                    (ghi_00 if cutlass.const_expr(rr == 0) else ghi_01)
                                    if cutlass.const_expr(rh == 0)
                                    else (ghi_10 if cutlass.const_expr(rr == 0) else ghi_11)
                                )
                                g_idx = r_full * Int32(8) + half_idx * Int32(4) + (lane >> Int32(3))
                                g_lo_w = ld_shared_u32(
                                    base + Int32(lay["gate_lo_off"]) + g_idx * Int32(8) + ((lane >> Int32(2)) & Int32(1)) * Int32(4)
                                )
                                g_sc = _ld_shared_bf16_as_f32(base + Int32(lay["gate_sc_off"]) + g_idx * Int32(2))
                                g_lo8 = (g_lo_w >> Uint32((lane & Int32(3)) * Int32(8))) & Uint32(0xFF)
                                g0, g1, g2, g3 = _s10x4_scaled_to_f32x4(g_hi, g_lo8, g_sc)
                                g0, g1 = g0 * gs0_s, g1 * gs1_s
                                g2, g3 = g2 * gs2_s, g3 * gs3_s
                            up01, up23 = ld_shared_v2_u32(
                                up_buf + r_in_8 * Int32(512) + swz_off
                            )
                            up01, up23 = fitq2_a16_unpermute_quad_f16x2(up01, up23, lane)
                            u0, u1 = f16x2_to_f32x2(up01)
                            u2, u3 = f16x2_to_f32x2(up23)
                            gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                self.driver._had128_quad_pair_branchless(
                                    g0, g1, g2, g3, u0, u1, u2, u3,
                                    sg0, sg1, sg2, sg3, sg4,
                                )
                            )
                            svg0, svg1 = f16x2_to_f32x2(svg_01)
                            svg2, svg3 = f16x2_to_f32x2(svg_23)
                            svu0, svu1 = f16x2_to_f32x2(svu_01)
                            svu2, svu3 = f16x2_to_f32x2(svu_23)
                            sd0, sd1 = f16x2_to_f32x2(sd_01)
                            sd2, sd3 = f16x2_to_f32x2(sd_23)
                            ig0, ig1, ig2, ig3 = gh0 * svg0, gh1 * svg1, gh2 * svg2, gh3 * svg3
                            iu0, iu1, iu2, iu3 = uh0 * svu0, uh1 * svu1, uh2 * svu2, uh3 * svu3
                            if cutlass.const_expr(self.driver.activation_is_situ):
                                a0 = beta * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math) * _fast_sigmoid_f32(ig0) * linear_beta * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math) * sd0
                                a1 = beta * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math) * _fast_sigmoid_f32(ig1) * linear_beta * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math) * sd1
                                a2 = beta * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math) * _fast_sigmoid_f32(ig2) * linear_beta * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math) * sd2
                                a3 = beta * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math) * _fast_sigmoid_f32(ig3) * linear_beta * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math) * sd3
                            else:
                                ig0, iu0 = self.driver._clamp_swiglu_inputs(ig0, iu0)
                                ig1, iu1 = self.driver._clamp_swiglu_inputs(ig1, iu1)
                                ig2, iu2 = self.driver._clamp_swiglu_inputs(ig2, iu2)
                                ig3, iu3 = self.driver._clamp_swiglu_inputs(ig3, iu3)
                                g0_act = ig0 * _fast_sigmoid_f32(ig0)
                                g1_act = ig1 * _fast_sigmoid_f32(ig1)
                                g2_act = ig2 * _fast_sigmoid_f32(ig2)
                                g3_act = ig3 * _fast_sigmoid_f32(ig3)
                                if cutlass.const_expr(self.driver.activation_is_post_clamp):
                                    lim = Float32(self.driver.swiglu_limit)
                                    g0_act = cutlass.select_(g0_act > lim, lim, g0_act)
                                    g1_act = cutlass.select_(g1_act > lim, lim, g1_act)
                                    g2_act = cutlass.select_(g2_act > lim, lim, g2_act)
                                    g3_act = cutlass.select_(g3_act > lim, lim, g3_act)
                                a0, a1, a2, a3 = g0_act * iu0 * sd0, g1_act * iu1 * sd1, g2_act * iu2 * sd2, g3_act * iu3 * sd3
                            ho0, ho1, ho2, ho3 = _had128_quad_unscaled_branchless(
                                a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                            )
                            row_off = Int64(route) * Int64(act_row_stride_c)
                            route_wt = ld_shared_u32(base + Int32(lay["wt_off"]) + r_full * Int32(4))
                            self._quantize_and_store_a8_warp(
                                ho0, ho1, ho2, ho3, lane, odd, src_lane,
                                act_col_ptr + row_off, act_meta_ptr + row_off,
                                route, Int64(0), tok_exp_base,
                                self.ws_stream_store, route_wt,
                            )

    # ------------------------------------------------------------------
    # M=128 FC1 body (dispatched from m128_fc1_act_a8_kernel)
    # ------------------------------------------------------------------

    @cute.jit
    def _r2_m128_fc1_act_a8_body(
        self,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        t0_w13: cute.Tensor,
        t1_w13: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t1_w13_global: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        active_m: Int32,
        workspace,
    ):
        lay = self._m128_fc1_layout
        tile_n = lay["tile_n"]
        na = lay["a_stages"]
        nc = lay["bc_stages"]
        tile_off = lay["tile_off"]
        tile_slot = lay["tile_slot"]
        bar_a_full = lay["bar_a_full"]
        bar_a_empty = lay["bar_a_empty"]
        bar_bc_full = lay["bar_bc_full"]
        bar_bc_empty = lay["bar_bc_empty"]
        bar_t_full = lay["bar_t_full"]
        bar_t_empty = lay["bar_t_empty"]
        k_size = self.hidden_size
        inter_size = self.intermediate_size

        tidx, _, _ = cute.arch.thread_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        grid = Int32(gdim)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, lay["shared_words"]], 128
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            for s in cutlass.range_constexpr(na):
                _mbar_init(base + Int32(bar_a_full + s * _BARRIER_BYTES), Int32(_PRODUCER_THREADS))
                _mbar_init(base + Int32(bar_a_empty + s * _BARRIER_BYTES), Int32(256))
            for s in cutlass.range_constexpr(nc):
                _mbar_init(base + Int32(bar_bc_full + s * _BARRIER_BYTES), Int32(1))
                _mbar_init(base + Int32(bar_bc_empty + s * _BARRIER_BYTES), Int32(256))
            for s in cutlass.range_constexpr(_M128_TILE_STAGES):
                _mbar_init(base + Int32(bar_t_full + s * _BARRIER_BYTES), Int32(_PRODUCER_THREADS))
                _mbar_init(base + Int32(bar_t_empty + s * _BARRIER_BYTES), Int32(256))
            _fence_mbar_init()
        cute.arch.sync_threads()

        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(64)
        n_tiles = Int32(inter_size // tile_n)
        live = active_m * Int32(self.top_k)

        if tid >= Int32(256):
            cute.arch.warpgroup_reg_dealloc(_WS_M128_PROD_REGS)
            ptid = tid - Int32(256)
            plane = ptid & Int32(31)
            pw = ptid >> Int32(5)
            ws_base_p = self._ws_claim_addr(workspace)
            zr_off = lay["zr_off"]
            if ptid == Int32(0):
                st_shared_i32(base + Int32(zr_off + 0), Int32(0))
                st_shared_i32(base + Int32(zr_off + 4), Int32(0))
            _producer_bar_sync()
            ti = Int32(0)
            done = Int32(0)

            while done == Int32(0):
                ts = ti & Int32(1)
                if ti >= Int32(_M128_TILE_STAGES):
                    _mbar_wait(
                        base + Int32(bar_t_empty) + ts * Int32(_BARRIER_BYTES),
                        ((ti >> Int32(1)) - Int32(1)) & Int32(1),
                    )
                hdr = base + Int32(tile_off) + ts * Int32(tile_slot)
                routes_smem = hdr + Int32(64)

                published = Int32(0)
                while published == Int32(0):
                    if ptid < Int32(32):
                        rb0, rb1, nt, comb, gt, gl, ut, ul = self._r2_m128_claim_one_warp(
                            True, 0, plane, grid, route_blocks, n_tiles, ws_base_p,
                            block_expert_ids, descriptor_map,
                            tier0_num_experts, tier1_num_experts,
                            tier0_gate_experts, tier1_gate_experts,
                            tier0_up_experts, tier1_up_experts,
                        )
                        if plane == Int32(0):
                            st_shared_i32(hdr + Int32(0), rb0)
                            st_shared_i32(hdr + Int32(4), rb1)
                            st_shared_i32(hdr + Int32(8), nt)
                            st_shared_i32(hdr + Int32(12), comb)
                            st_shared_i32(hdr + Int32(16), gt)
                            st_shared_i32(hdr + Int32(20), gl)
                            st_shared_i32(hdr + Int32(24), ut)
                            st_shared_i32(hdr + Int32(28), ul)
                    _producer_bar_sync()
                    rb0_p = ld_shared_i32_relaxed(hdr + Int32(0))
                    if rb0_p < Int32(0):
                        _mbar_arrive(base + Int32(bar_t_full) + ts * Int32(_BARRIER_BYTES))
                        published = Int32(1)
                        done = Int32(1)
                    else:
                        rb1_p = ld_shared_i32_relaxed(hdr + Int32(4))
                        rv = Int32(-1)
                        if ptid < Int32(64):
                            rv = packed_route_indices[Int64(rb0_p) * Int64(64) + Int64(ptid)].to(Int32)
                        elif rb1_p >= Int32(0):
                            rv = packed_route_indices[Int64(rb1_p) * Int64(64) + Int64(ptid - Int32(64))].to(Int32)
                        if rv >= live:
                            rv = Int32(-1)
                        st_shared_i32(routes_smem + ptid * Int32(4), rv)
                        # Exact 8-bit 16-row mb_mask via 4 parallel producer warp ballots.
                        wb = _warp_ballot_i32((rv >= Int32(0)).to(Int32))
                        w2b = (
                            ((wb & Uint32(0xFFFF)) != Uint32(0)).to(Int32)
                            | (((wb >> Uint32(16)) != Uint32(0)).to(Int32) << Int32(1))
                        )
                        if plane == Int32(0):
                            st_shared_i32(hdr + Int32(48) + pw * Int32(4), w2b)
                        _producer_bar_sync()
                        m0 = ld_shared_i32_relaxed(hdr + Int32(48))
                        m1 = ld_shared_i32_relaxed(hdr + Int32(52))
                        m2 = ld_shared_i32_relaxed(hdr + Int32(56))
                        m3 = ld_shared_i32_relaxed(hdr + Int32(60))
                        mb_mask = m0 | (m1 << Int32(2)) | (m2 << Int32(4)) | (m3 << Int32(6))
                        if mb_mask != Int32(0):
                            if ptid == Int32(0):
                                st_shared_i32(hdr + Int32(32), mb_mask)
                            _producer_bar_sync()
                            _mbar_arrive(base + Int32(bar_t_full) + ts * Int32(_BARRIER_BYTES))
                            nt_p = ld_shared_i32_relaxed(hdr + Int32(8))
                            gt_p = ld_shared_i32_relaxed(hdr + Int32(16))
                            gl_p = ld_shared_i32_relaxed(hdr + Int32(20))
                            ut_p = ld_shared_i32_relaxed(hdr + Int32(24))
                            ul_p = ld_shared_i32_relaxed(hdr + Int32(28))
                            evict_b = self._r2_m128_last_block(
                                block_expert_ids, rb0_p, rb1_p, route_blocks
                            )
                            a_step_in = ld_shared_i32_relaxed(base + Int32(zr_off + 0))
                            bc_step_in = ld_shared_i32_relaxed(base + Int32(zr_off + 4))
                            a_step_mid, bc_step_mid = self._r2_m128_produce_fc1_proj(
                                lay, k_size, inter_size, base, ptid, a_src, a_meta_src, routes_smem,
                                Int32(0), gt_p, gl_p, nt_p, t0_w13, t1_w13,
                                tier0_gate_experts, tier1_gate_experts,
                                evict_b, mb_mask, a_step_in, bc_step_in,
                            )
                            a_step_out, bc_step_out = self._r2_m128_produce_fc1_proj(
                                lay, k_size, inter_size, base, ptid, a_src, a_meta_src, routes_smem,
                                Int32(1), ut_p, ul_p, nt_p, t0_w13, t1_w13,
                                tier0_gate_experts, tier1_gate_experts,
                                evict_b, mb_mask, a_step_mid, bc_step_mid,
                            )
                            if ptid == Int32(0):
                                st_shared_i32(base + Int32(zr_off + 0), a_step_out)
                                st_shared_i32(base + Int32(zr_off + 4), bc_step_out)
                            _producer_bar_sync()
                            ti += Int32(1)
                            published = Int32(1)
                        else:
                            _producer_bar_sync()

            ts_end = ti & Int32(1)
            _mbar_wait(
                base + Int32(bar_t_empty) + ts_end * Int32(_BARRIER_BYTES),
                (ti >> Int32(1)) & Int32(1),
            )
            if ptid == Int32(0):
                done_addr = ws_base_p + Int64(4)
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == _grid_x_here() - Int32(1):
                    _st_relaxed_gpu_u32(ws_base_p, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))
        else:
            cute.arch.warpgroup_reg_alloc(_WS_M128_CONS_REGS)
            facc = cute.make_rmem_tensor((8, 4, 4), Float32)
            inter_i64 = Int64(inter_size)
            bc_per_proj = Int32(2 * (k_size // 128))
            zr_off = lay["zr_off"]
            if _tid_x_barrier() == Int32(0):
                st_shared_i32(base + Int32(zr_off + 8), Int32(0))
            _consumer_bar_sync()
            a_step = Int32(0)
            c_done = Int32(0)

            while c_done == Int32(0):
                c_ti = ld_shared_i32_relaxed(base + Int32(zr_off + 8))
                ts = c_ti & Int32(1)
                if ts == Int32(0):
                    _mbar_wait(base + Int32(bar_t_full), (c_ti >> Int32(1)) & Int32(1))
                else:
                    _mbar_wait(base + Int32(bar_t_full + _BARRIER_BYTES), (c_ti >> Int32(1)) & Int32(1))
                hdr = base + Int32(tile_off) + ts * Int32(tile_slot)
                if ld_shared_i32_relaxed(hdr + Int32(0)) >= Int32(0):
                    tid_c0 = _tid_x_barrier()
                    bc_base0 = ld_shared_i32_relaxed(base + Int32(zr_off + 8)) * (bc_per_proj + bc_per_proj)
                    if cutlass.const_expr(self.ws_codes[0] == self.ws_codes[1]):
                        a_step = self._r2_m128_consume_proj(
                            0, lay, k_size, facc, base, hdr, tid_c0,
                            tid_c0 >> Int32(5), tid_c0 & Int32(31), a_step, bc_base0, True,
                        )
                    else:
                        gt_c = ld_shared_i32_relaxed(hdr + Int32(16))
                        if gt_c == Int32(0):
                            a_step = self._r2_m128_consume_proj(
                                0, lay, k_size, facc, base, hdr, tid_c0,
                                tid_c0 >> Int32(5), tid_c0 & Int32(31), a_step, bc_base0, True,
                            )
                        else:
                            a_step = self._r2_m128_consume_proj(
                                1, lay, k_size, facc, base, hdr, tid_c0,
                                tid_c0 >> Int32(5), tid_c0 & Int32(31), a_step, bc_base0, True,
                            )

                    tid_cg = _tid_x_barrier()
                    hdr_g = base + Int32(tile_off) + (ld_shared_i32_relaxed(base + Int32(zr_off + 8)) & Int32(1)) * Int32(tile_slot)
                    nt_g = ld_shared_i32_relaxed(hdr_g + Int32(8))
                    gt_g = ld_shared_i32_relaxed(hdr_g + Int32(16))
                    gl_g = ld_shared_i32_relaxed(hdr_g + Int32(20))
                    gscale = self._r2_m128_tier_unit(True, gt_g, t0_w13_global, t1_w13_global)
                    gate_rs = cutlass.select_(
                        gt_g == Int32(1),
                        get_ptr_as_int64(t1_w13_global, Int64(0)) + (Int64(gl_g) * inter_i64 + Int64(nt_g) * Int64(tile_n)) * Int64(4),
                        get_ptr_as_int64(t0_w13_global, Int64(0)) + (Int64(gl_g) * inter_i64 + Int64(nt_g) * Int64(tile_n)) * Int64(4),
                    )
                    self._r2_m128_store_gate_smem(
                        lay, facc, tid_cg >> Int32(5), tid_cg & Int32(31), base,
                        ld_shared_i32_relaxed(hdr_g + Int32(32)), gscale, gate_rs,
                    )
                    _consumer_bar_sync()

                    tid_c1 = _tid_x_barrier()
                    c_ti1 = ld_shared_i32_relaxed(base + Int32(zr_off + 8))
                    hdr_u = base + Int32(tile_off) + (c_ti1 & Int32(1)) * Int32(tile_slot)
                    bc_base1 = c_ti1 * (bc_per_proj + bc_per_proj) + bc_per_proj
                    if cutlass.const_expr(self.ws_codes[0] == self.ws_codes[1]):
                        a_step = self._r2_m128_consume_proj(
                            0, lay, k_size, facc, base, hdr_u, tid_c1,
                            tid_c1 >> Int32(5), tid_c1 & Int32(31), a_step, bc_base1, True,
                        )
                    else:
                        ut_c = ld_shared_i32_relaxed(hdr_u + Int32(24))
                        if ut_c == Int32(0):
                            a_step = self._r2_m128_consume_proj(
                                0, lay, k_size, facc, base, hdr_u, tid_c1,
                                tid_c1 >> Int32(5), tid_c1 & Int32(31), a_step, bc_base1, True,
                            )
                        else:
                            a_step = self._r2_m128_consume_proj(
                                1, lay, k_size, facc, base, hdr_u, tid_c1,
                                tid_c1 >> Int32(5), tid_c1 & Int32(31), a_step, bc_base1, True,
                            )

                    tid_ce = _tid_x_barrier()
                    hdr_e = base + Int32(tile_off) + (ld_shared_i32_relaxed(base + Int32(zr_off + 8)) & Int32(1)) * Int32(tile_slot)
                    nt_e = ld_shared_i32_relaxed(hdr_e + Int32(8))
                    comb_e = ld_shared_i32_relaxed(hdr_e + Int32(12))
                    ut_e = ld_shared_i32_relaxed(hdr_e + Int32(24))
                    ul_e = ld_shared_i32_relaxed(hdr_e + Int32(28))
                    if cutlass.const_expr(bool(lay["use_fp16_gate"])):
                        gscale_e = Float32(1.0)
                        gate_rs_e = Int64(0)
                    else:
                        gt_e = ld_shared_i32_relaxed(hdr_e + Int32(16))
                        gl_e = ld_shared_i32_relaxed(hdr_e + Int32(20))
                        gscale_e = self._r2_m128_tier_unit(True, gt_e, t0_w13_global, t1_w13_global)
                        gate_rs_e = cutlass.select_(
                            gt_e == Int32(1),
                            get_ptr_as_int64(t1_w13_global, Int64(0)) + (Int64(gl_e) * inter_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(4),
                            get_ptr_as_int64(t0_w13_global, Int64(0)) + (Int64(gl_e) * inter_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(4),
                        )
                    uscale = self._r2_m128_tier_unit(True, ut_e, t0_w13_global, t1_w13_global)
                    t0_gplane = Int64(cute.size(t0_w13_global)) // Int64(2)
                    t1_gplane = Int64(cute.size(t1_w13_global)) // Int64(2)
                    up_rs = cutlass.select_(
                        ut_e == Int32(1),
                        get_ptr_as_int64(t1_w13_global, Int64(0)) + (t1_gplane + Int64(ul_e) * inter_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(4),
                        get_ptr_as_int64(t0_w13_global, Int64(0)) + (t0_gplane + Int64(ul_e) * inter_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(4),
                    )
                    self._r2_m128_act_store_smem(
                        lay, facc, tid_ce, tid_ce >> Int32(5), tid_ce & Int32(31), base, hdr_e, nt_e, comb_e,
                        gscale_e, gate_rs_e, uscale, up_rs,
                        c_out, intermediate_rotations, topk_weights, workspace,
                    )
                    _consumer_bar_sync()
                c_ti_end = ld_shared_i32_relaxed(base + Int32(zr_off + 8))
                ts_end_c = c_ti_end & Int32(1)
                hdr_end = base + Int32(tile_off) + ts_end_c * Int32(tile_slot)
                c_done = (ld_shared_i32_relaxed(hdr_end + Int32(0)) < Int32(0)).to(Int32)
                if ts_end_c == Int32(0):
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_t_empty))
                else:
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_t_empty + _BARRIER_BYTES))
                _consumer_bar_sync()
                if _tid_x_barrier() == Int32(0):
                    st_shared_i32(base + Int32(zr_off + 8), c_ti_end + Int32(1))
                _consumer_bar_sync()

    # ------------------------------------------------------------------
    # In-kernel finalize helpers (WS M128 FC2 on SM121)
    # ------------------------------------------------------------------

    @cute.jit
    def _r2_m128_help_finalize_slice(
        self,
        n_total: cutlass.Constexpr,
        lay: cutlass.Constexpr,
        slice_id: Int32,
        slot: Int32,
        target_ep: Int32,
        tid: Int32,
        base: Int32,
        active_m: Int32,
        c_out: cute.Tensor,
        workspace,
        accum_shift: Int32,
    ):
        from .fitq_ws_a8 import (
            _ld_global_s32,
            _ld_global_s64,
            _ld_relaxed_gpu_u32,
            _pack_f32x2_to_bf16x2_exact,
            _s32_to_f32_rn,
            _s64_to_f32_rn,
            _st_global_s32,
            _st_global_s64,
            _st_global_v4_f32_l2hint,
            _st_release_gpu_u32,
            _tok_exp_from_int_scales,
            st_global_v2_u32_l2hint,
        )

        flag_off = lay["cons_off"] + 4
        warps = lay["warps"]
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        slice_halves = self.ws_fc2_slice_halves
        elem_b = 8 if self.ws_accum_bits == 64 else 4
        half_stride_b = Int64(128 * elem_b)
        tok_stride_b = Int64(slice_halves) * half_stride_b
        sub_step = Int64(32 * elem_b)
        h_i64 = Int64(n_total)

        total_units = active_m * Int32(slice_halves)
        num_chunks = (total_units + Int32(31)) >> Int32(5)
        if num_chunks < Int32(1):
            num_chunks = Int32(1)

        done_help = Int32(0)
        while done_help == Int32(0):
            if tid == Int32(0):
                fin_cursor_addr = self._ws_base(workspace) + Int64(self.WS_FIN_CURSOR_OFF) + Int64(slice_id) * Int64(4)
                cur = Int32(_ld_relaxed_gpu_u32(fin_cursor_addr))
                c = num_chunks
                if cur < num_chunks:
                    c = _atom_add_relaxed_gpu(fin_cursor_addr, Int32(1))
                st_shared_i32(base + Int32(flag_off), c)
            _consumer_bar_sync()
            c = ld_shared_i32_relaxed(base + Int32(flag_off))
            _consumer_bar_sync()
            if c >= num_chunks:
                done_help = Int32(1)
            else:
                u_end = (c + Int32(1)) * Int32(32)
                if u_end > total_units:
                    u_end = total_units
                unit = c * Int32(32) + cw
                ws_base_h = self._ws_base(workspace)
                accum_slot_base = (
                    ws_base_h
                    + Int64(self.WS_ACCUM_BASE_OFF)
                    + Int64(slot) * (self._ws_capacity(workspace) * tok_stride_b)
                    + Int64(lane) * Int64(elem_b)
                )
                while unit < u_end:
                    tok = unit // Int32(slice_halves)
                    h_in = unit - tok * Int32(slice_halves)
                    blk = slice_id * Int32(slice_halves) + h_in
                    e_max = ld_global_nc_u32(
                        ws_base_h + self._ws_token_offset(workspace) + Int64(tok) * Int64(4)
                    )
                    r0, r1, q1_s = _tok_exp_from_int_scales(e_max, accum_shift)
                    a_ptr = accum_slot_base + Int64(tok) * tok_stride_b + Int64(h_in) * half_stride_b
                    if cutlass.const_expr(self.ws_accum_bits == 64):
                        q_tmp = _ld_global_s64(a_ptr)
                        _st_global_s64(a_ptr, Int64(0))
                        f0 = _s64_to_f32_rn(q_tmp) * r0
                        a_ptr = a_ptr + sub_step
                        q_tmp = _ld_global_s64(a_ptr)
                        _st_global_s64(a_ptr, Int64(0))
                        f1 = _s64_to_f32_rn(q_tmp) * r0
                        a_ptr = a_ptr + sub_step
                        q_tmp = _ld_global_s64(a_ptr)
                        _st_global_s64(a_ptr, Int64(0))
                        f2 = _s64_to_f32_rn(q_tmp) * r0
                        a_ptr = a_ptr + sub_step
                        q_tmp = _ld_global_s64(a_ptr)
                        _st_global_s64(a_ptr, Int64(0))
                        f3 = _s64_to_f32_rn(q_tmp) * r0
                    else:
                        q_tmp = _ld_global_s32(a_ptr)
                        _st_global_s32(a_ptr, Int32(0))
                        f0 = _s32_to_f32_rn(q_tmp) * r0
                        a_ptr = a_ptr + sub_step
                        q_tmp = _ld_global_s32(a_ptr)
                        _st_global_s32(a_ptr, Int32(0))
                        f1 = _s32_to_f32_rn(q_tmp) * r0
                        a_ptr = a_ptr + sub_step
                        q_tmp = _ld_global_s32(a_ptr)
                        _st_global_s32(a_ptr, Int32(0))
                        f2 = _s32_to_f32_rn(q_tmp) * r0
                        a_ptr = a_ptr + sub_step
                        q_tmp = _ld_global_s32(a_ptr)
                        _st_global_s32(a_ptr, Int32(0))
                        f3 = _s32_to_f32_rn(q_tmp) * r0
                    if q1_s != Int32(0):
                        f0, f1, f2, f3 = f0 * r1, f1 * r1, f2 * r1, f3 * r1
                    col0 = Int64(blk * Int32(128) + lane * Int32(4))
                    out_el = 2 if self.full_rotation_output_bf16 else 4
                    out_addr = get_ptr_as_int64(c_out, Int64(0)) + (Int64(tok) * h_i64 + col0) * Int64(out_el)
                    policy = create_l2_evict_first_policy()
                    if cutlass.const_expr(self.full_rotation_output_bf16):
                        st_global_v2_u32_l2hint(
                            out_addr,
                            _pack_f32x2_to_bf16x2_exact(f0, f1),
                            _pack_f32x2_to_bf16x2_exact(f2, f3),
                            policy,
                        )
                    else:
                        _st_global_v4_f32_l2hint(out_addr, f0, f1, f2, f3, policy)
                    unit += Int32(warps)
                _consumer_bar_sync()
                if tid == Int32(0):
                    ws_b0 = self._ws_base(workspace)
                    prev_d = _atom_add_acq_rel_gpu(
                        ws_b0 + Int64(self.WS_FIN_DONE_OFF) + Int64(slice_id) * Int64(4), Int32(1)
                    )
                    if prev_d == num_chunks - Int32(1):
                        _st_release_gpu_u32(
                            ws_b0 + Int64(self.WS_SLOT_EPOCH_OFF) + Int64(slot) * Int64(4),
                            Uint32(target_ep + Int32(1)),
                        )

    @cute.jit
    def _r2_m128_wait_and_help_slot(
        self,
        n_total: cutlass.Constexpr,
        lay: cutlass.Constexpr,
        ring_slot: Int32,
        target_ep: Int32,
        tid: Int32,
        base: Int32,
        active_m: Int32,
        c_out: cute.Tensor,
        workspace,
        accum_shift: Int32,
    ):
        from .fitq_ws_a8 import _ld_acquire_gpu_u32

        flag_off = lay["cons_off"] + 4
        waiting = Int32(1)
        while waiting != Int32(0):
            if tid == Int32(0):
                ws_bw = self._ws_base(workspace)
                ep_now = _ld_acquire_gpu_u32(
                    ws_bw + Int64(self.WS_SLOT_EPOCH_OFF) + Int64(ring_slot) * Int64(4)
                )
                act = Int32(0)
                if ep_now < Uint32(target_ep):
                    ready_now = _ld_acquire_gpu_u32(
                        ws_bw + Int64(self.WS_SLOT_READY_OFF) + Int64(ring_slot) * Int64(4)
                    )
                    act = Int32(1) if ready_now > ep_now else Int32(2)
                st_shared_i32(base + Int32(flag_off), act)
                st_shared_i32(base + Int32(flag_off + 4), Int32(ep_now))
            _consumer_bar_sync()
            act = ld_shared_i32_relaxed(base + Int32(flag_off))
            ep_help = ld_shared_i32_relaxed(base + Int32(flag_off + 4))
            _consumer_bar_sync()
            if act == Int32(0):
                waiting = Int32(0)
            elif act == Int32(1):
                s_help = ep_help * Int32(self.ws_fc2_ring_slots) + ring_slot
                self._r2_m128_help_finalize_slice(
                    n_total, lay, s_help, ring_slot, ep_help, tid, base, active_m,
                    c_out, workspace, accum_shift,
                )

    @cute.jit
    def _r2_m128_zero_output(
        self,
        n_total: cutlass.Constexpr,
        lay: cutlass.Constexpr,
        tid: Int32,
        cta: Int32,
        grid: Int32,
        active_m: Int32,
        c_out: cute.Tensor,
    ):
        from .fitq_ws_a8 import _st_global_v4_f32_l2hint, st_global_v2_u32_l2hint

        warps = lay["warps"]
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        nblk = Int32(n_total // 128)
        total = active_m * nblk
        unit = cta * Int32(warps) + cw
        stride = grid * Int32(warps)
        out_base = get_ptr_as_int64(c_out, Int64(0))
        h_i64 = Int64(n_total)
        policy = create_l2_evict_first_policy()
        z = Float32(0.0)
        while unit < total:
            tok = unit // nblk
            blk = unit - tok * nblk
            col0 = Int64(blk * Int32(128) + lane * Int32(4))
            out_el = 2 if self.full_rotation_output_bf16 else 4
            out_addr = out_base + (Int64(tok) * h_i64 + col0) * Int64(out_el)
            if cutlass.const_expr(self.full_rotation_output_bf16):
                st_global_v2_u32_l2hint(out_addr, Uint32(0), Uint32(0), policy)
            else:
                _st_global_v4_f32_l2hint(out_addr, z, z, z, z, policy)
            unit += stride

    # ------------------------------------------------------------------
    # Warp-Specialized Hardware-1D-TMA M=128, N=256 FC2 (1-CTA/SM, fence_a=True)
    # ------------------------------------------------------------------

    @cute.jit
    def _r2_m128_ws_fc2_a8_body(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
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
        from .fitq_ws_a8 import (
            _RS_H128,
            _f32_as_u32,
            _had128_quad_unscaled_branchless,
            _st_global_s32,
            _st_release_gpu_u32,
        )

        lay = self._m128_fc2_layout
        tile_n = lay["tile_n"]
        na = lay["a_stages"]
        nc = lay["bc_stages"]
        tile_off = lay["tile_off"]
        tile_slot = lay["tile_slot"]
        cons_off = lay["cons_off"]
        ep_off = lay["ep_off"]
        ep_row_bytes = lay["ep_row_bytes"]
        bar_a_full = lay["bar_a_full"]
        bar_a_empty = lay["bar_a_empty"]
        bar_bc_full = lay["bar_bc_full"]
        bar_bc_empty = lay["bar_bc_empty"]
        bar_t_full = lay["bar_t_full"]
        bar_t_empty = lay["bar_t_empty"]
        k_size = self.intermediate_size
        n_total = self.hidden_size
        m128_slice_nt = (
            self.ws_fc2_slice_halves // 2
            if self.ws_fc2_in_kernel_finalize
            else (n_total // tile_n)
        )

        tidx, _, _ = cute.arch.thread_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        grid = Int32(gdim)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, lay["shared_words"]], 128
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            for s in cutlass.range_constexpr(na):
                _mbar_init(base + Int32(bar_a_full + s * _BARRIER_BYTES), Int32(_PRODUCER_THREADS))
                _mbar_init(base + Int32(bar_a_empty + s * _BARRIER_BYTES), Int32(256))
            for s in cutlass.range_constexpr(nc):
                _mbar_init(base + Int32(bar_bc_full + s * _BARRIER_BYTES), Int32(1))
                _mbar_init(base + Int32(bar_bc_empty + s * _BARRIER_BYTES), Int32(256))
            for s in cutlass.range_constexpr(_M128_TILE_STAGES):
                _mbar_init(base + Int32(bar_t_full + s * _BARRIER_BYTES), Int32(_PRODUCER_THREADS))
                _mbar_init(base + Int32(bar_t_empty + s * _BARRIER_BYTES), Int32(256))
            _fence_mbar_init()
        cute.arch.sync_threads()

        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(64)
        n_tiles = Int32(n_total // tile_n)
        live = active_m * Int32(self.top_k)

        if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
            total_exp_v = tier0_num_experts + tier1_num_experts
            my_cnt = Int32(0)
            rb_i = tid
            while rb_i < route_blocks:
                cb = block_expert_ids[rb_i].to(Int32)
                dt_v, _dl_v = self._ws_proj_tier(
                    cb, Int32(2), tier0_fc2_experts, tier1_fc2_experts, descriptor_map, total_exp_v
                )
                if dt_v >= Int32(0):
                    my_cnt += Int32(1)
                rb_i += Int32(lay["threads"])
            w_cnt = cute.arch.warp_redux_sync(my_cnt, "add")
            if (tid & Int32(31)) == Int32(0):
                st_shared_i32(base + Int32(cons_off + 16) + (tid >> Int32(5)) * Int32(4), w_cnt)
            cute.arch.sync_threads()
            if tid == Int32(0):
                vr = Int32(0)
                for wi in cutlass.range_constexpr(lay["threads"] // 32):
                    vr += ld_shared_i32_relaxed(base + Int32(cons_off + 16 + wi * 4))
                st_shared_i32(base + Int32(cons_off), vr)
            cute.arch.sync_threads()

        if tid >= Int32(256):
            cute.arch.warpgroup_reg_dealloc(_WS_M128_PROD_REGS)
            ptid = tid - Int32(256)
            plane = ptid & Int32(31)
            pw = ptid >> Int32(5)
            slice_nt_c = m128_slice_nt if self.ws_fc2_in_kernel_finalize else 0
            ti = Int32(0)
            if ptid == Int32(0):
                st_shared_i32(base + Int32(cons_off + 20), Int32(0))
                st_shared_i32(base + Int32(cons_off + 64), Int32(0))
            _producer_bar_sync()
            done = Int32(0)

            while done == Int32(0):
                ts = ti & Int32(1)
                if ti >= Int32(_M128_TILE_STAGES):
                    _mbar_wait(
                        base + Int32(bar_t_empty) + ts * Int32(_BARRIER_BYTES),
                        ((ti >> Int32(1)) - Int32(1)) & Int32(1),
                    )
                hdr = base + Int32(tile_off) + ts * Int32(tile_slot)
                routes_smem = hdr + Int32(64)
                wt_smem = routes_smem + Int32(128 * 4)
                emax_smem = wt_smem + Int32(128 * 4)

                if ptid < Int32(32):
                    rb0, rb1, nt, comb, dt, dl, _u0, _u1 = self._r2_m128_claim_one_warp(
                        False, slice_nt_c, plane, grid, route_blocks, n_tiles,
                        self._ws_claim_addr(workspace),
                        block_expert_ids, descriptor_map,
                        tier0_num_experts, tier1_num_experts,
                        tier0_fc2_experts, tier1_fc2_experts,
                        tier0_fc2_experts, tier1_fc2_experts,
                    )
                    if plane == Int32(0):
                        st_shared_i32(hdr + Int32(0), rb0)
                        st_shared_i32(hdr + Int32(4), rb1)
                        st_shared_i32(hdr + Int32(8), nt)
                        st_shared_i32(hdr + Int32(12), comb)
                        st_shared_i32(hdr + Int32(16), dt)
                        st_shared_i32(hdr + Int32(20), dl)
                _producer_bar_sync()

                rb0_p = ld_shared_i32_relaxed(hdr + Int32(0))
                if rb0_p < Int32(0):
                    done = Int32(1)
                else:
                    rb1_p = ld_shared_i32_relaxed(hdr + Int32(4))
                    rv = Int32(-1)
                    if ptid < Int32(64):
                        rv = packed_route_indices[Int64(rb0_p) * Int64(64) + Int64(ptid)].to(Int32)
                    elif rb1_p >= Int32(0):
                        rv = packed_route_indices[Int64(rb1_p) * Int64(64) + Int64(ptid - Int32(64))].to(Int32)
                    if rv >= live:
                        rv = Int32(-1)
                    st_shared_i32(routes_smem + ptid * Int32(4), rv)
                    if rv >= Int32(0):
                        tok_p = (
                            rv >> Int32(int(math.log2(self.top_k)))
                            if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                            else rv // Int32(self.top_k)
                        )
                        wt_bits = ld_global_nc_u32(
                            get_ptr_as_int64(topk_weights, Int64(0)) + Int64(rv) * Int64(4)
                        )
                        em_bits = ld_global_nc_u32(
                            self._ws_base(workspace) + self._ws_token_offset(workspace) + Int64(tok_p) * Int64(4)
                        )
                        self._m128_fc2_fold_meta(wt_smem, emax_smem, ptid, wt_bits, em_bits, accum_shift)
                    else:
                        st_shared_i32(wt_smem + ptid * Int32(4), Int32(0))
                        st_shared_i32(emax_smem + ptid * Int32(4), Int32(0))
                    wb = _warp_ballot_i32((rv >= Int32(0)).to(Int32))
                    w2b = (
                        ((wb & Uint32(0xFFFF)) != Uint32(0)).to(Int32)
                        | (((wb >> Uint32(16)) != Uint32(0)).to(Int32) << Int32(1))
                    )
                    if plane == Int32(0):
                        st_shared_i32(hdr + Int32(48) + pw * Int32(4), w2b)
                    _producer_bar_sync()
                    m0 = ld_shared_i32_relaxed(hdr + Int32(48))
                    m1 = ld_shared_i32_relaxed(hdr + Int32(52))
                    m2 = ld_shared_i32_relaxed(hdr + Int32(56))
                    m3 = ld_shared_i32_relaxed(hdr + Int32(60))
                    mb_mask = m0 | (m1 << Int32(2)) | (m2 << Int32(4)) | (m3 << Int32(6))
                    if ptid == Int32(0):
                        st_shared_i32(hdr + Int32(32), mb_mask)
                _producer_bar_sync()
                _fence_proxy_async_shared_cta()
                _mbar_arrive(base + Int32(bar_t_full) + ts * Int32(_BARRIER_BYTES))

                if done == Int32(0):
                    mb_mask_p = ld_shared_i32_relaxed(hdr + Int32(32))
                    if mb_mask_p != Int32(0):
                        rb0_e = ld_shared_i32_relaxed(hdr + Int32(0))
                        rb1_e = ld_shared_i32_relaxed(hdr + Int32(4))
                        nt_p = ld_shared_i32_relaxed(hdr + Int32(8))
                        dt_p = ld_shared_i32_relaxed(hdr + Int32(16))
                        dl_p = ld_shared_i32_relaxed(hdr + Int32(20))
                        evict_b = self._r2_m128_last_block(
                            block_expert_ids, rb0_e, rb1_e, route_blocks
                        )
                        a_step_in = ld_shared_i32_relaxed(base + Int32(cons_off + 64))
                        bc_step_in = (
                            ld_shared_i32_relaxed(base + Int32(cons_off + 20))
                            if ptid == Int32(0)
                            else Int32(0)
                        )
                        a_step_out, bc_step_out = self._r2_m128_produce_fc2_proj(
                            lay, k_size, n_total, base, ptid, a_src, routes_smem,
                            dt_p, dl_p, nt_p, t0_w, t1_w, evict_b, mb_mask_p, a_step_in, bc_step_in,
                        )
                        if ptid == Int32(0):
                            st_shared_i32(base + Int32(cons_off + 20), bc_step_out)
                            st_shared_i32(base + Int32(cons_off + 64), a_step_out)
                        _producer_bar_sync()
                    ti += Int32(1)

            ts_end = ti & Int32(1)
            _mbar_wait(
                base + Int32(bar_t_empty) + ts_end * Int32(_BARRIER_BYTES),
                (ti >> Int32(1)) & Int32(1),
            )
            if ptid == Int32(0):
                ws_claim_f = self._ws_claim_addr(workspace)
                done_addr = ws_claim_f + Int64(4)
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == _grid_x_here() - Int32(1):
                    _st_relaxed_gpu_u32(ws_claim_f, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))
        else:
            cute.arch.warpgroup_reg_alloc(_WS_M128_CONS_REGS)
            if _tid_x_barrier() == Int32(0):
                st_shared_i32(base + Int32(cons_off + 12), Int32(0))
                st_shared_i32(base + Int32(cons_off + 16), Int32(0))
                st_shared_i32(base + Int32(cons_off + 24), Int32(0))
            _consumer_bar_sync()
            c_done = Int32(0)

            while c_done == Int32(0):
                c_ti_cur = ld_shared_i32_relaxed(base + Int32(cons_off + 24))
                ts = c_ti_cur & Int32(1)
                if ts == Int32(0):
                    _mbar_wait(base + Int32(bar_t_full), (c_ti_cur >> Int32(1)) & Int32(1))
                else:
                    _mbar_wait(base + Int32(bar_t_full + _BARRIER_BYTES), (c_ti_cur >> Int32(1)) & Int32(1))
                hdr = base + Int32(tile_off) + ts * Int32(tile_slot)
                if ld_shared_i32_relaxed(hdr + Int32(0)) >= Int32(0):
                    mb_mask_c = ld_shared_i32_relaxed(hdr + Int32(32))
                    if mb_mask_c != Int32(0):
                        facc = cute.make_rmem_tensor((8, 4, 4), Float32)
                        tid_c0 = _tid_x_barrier()
                        a_step_in = ld_shared_i32_relaxed(base + Int32(cons_off + 12))
                        c_bc_in = ld_shared_i32_relaxed(base + Int32(cons_off + 16))
                        a_step_out = a_step_in
                        if cutlass.const_expr(self.ws_codes[0] == self.ws_codes[1]):
                            a_step_out = self._r2_m128_consume_proj(
                                0, lay, k_size, facc, base, hdr, tid_c0,
                                tid_c0 >> Int32(5), tid_c0 & Int32(31), a_step_in, c_bc_in, True,
                            )
                        else:
                            dt_c = ld_shared_i32_relaxed(hdr + Int32(16))
                            if dt_c == Int32(0):
                                a_step_out = self._r2_m128_consume_proj(
                                    0, lay, k_size, facc, base, hdr, tid_c0,
                                    tid_c0 >> Int32(5), tid_c0 & Int32(31), a_step_in, c_bc_in, True,
                                )
                            else:
                                a_step_out = self._r2_m128_consume_proj(
                                    1, lay, k_size, facc, base, hdr, tid_c0,
                                    tid_c0 >> Int32(5), tid_c0 & Int32(31), a_step_in, c_bc_in, True,
                                )
                        if _tid_x_barrier() == Int32(0):
                            st_shared_i32(base + Int32(cons_off + 12), a_step_out)
                            st_shared_i32(
                                base + Int32(cons_off + 16),
                                ld_shared_i32_relaxed(base + Int32(cons_off + 16))
                                + Int32(2 * (k_size // 128)),
                            )

                        # Wait for previous slice's ring slot AFTER the GEMM K-loop so slice s+1
                        # overlaps completely with slice s tail + finalization!
                        if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
                            hdr_w = (
                                base
                                + Int32(tile_off)
                                + (ld_shared_i32_relaxed(base + Int32(cons_off + 24)) & Int32(1))
                                * Int32(tile_slot)
                            )
                            nt_w = ld_shared_i32_relaxed(hdr_w + Int32(8))
                            slice_id_w = nt_w // Int32(m128_slice_nt)
                            ring_slot_w = slice_id_w % Int32(self.ws_fc2_ring_slots)
                            need_epoch_w = slice_id_w // Int32(self.ws_fc2_ring_slots)
                            if need_epoch_w > Int32(0):
                                self._r2_m128_wait_and_help_slot(
                                    n_total, lay, ring_slot_w, need_epoch_w, _tid_x_barrier(), base,
                                    active_m, c_out, workspace, accum_shift,
                                )

                        hdr_e = (
                            base
                            + Int32(tile_off)
                            + (ld_shared_i32_relaxed(base + Int32(cons_off + 24)) & Int32(1))
                            * Int32(tile_slot)
                        )
                        h_i64 = Int64(n_total)
                        tid_ce = _tid_x_barrier()
                        w_n = tid_ce >> Int32(5)
                        lane = tid_ce & Int32(31)
                        nt_e = ld_shared_i32_relaxed(hdr_e + Int32(8))
                        comb_e = ld_shared_i32_relaxed(hdr_e + Int32(12))
                        dt_e = ld_shared_i32_relaxed(hdr_e + Int32(16))
                        dl_e = ld_shared_i32_relaxed(hdr_e + Int32(20))
                        mb_mask_e = ld_shared_i32_relaxed(hdr_e + Int32(32))
                        routes_smem = hdr_e + Int32(64)
                        wt_smem = routes_smem + Int32(128 * 4)
                        emax_smem = wt_smem + Int32(128 * 4)

                        q = lane & Int32(3)
                        row_in_8 = lane >> Int32(2)
                        half_idx = w_n >> Int32(2)
                        w_in_half = w_n & Int32(3)
                        ep_st_base = base + Int32(ep_off) + w_n * Int32(128) + q * Int32(16)
                        dscale = self._r2_m128_tier_unit(False, dt_e, t0_global, t1_global)
                        drs_base = cutlass.select_(
                            dt_e == Int32(1),
                            get_ptr_as_int64(t1_global, Int64(0)) + (Int64(dl_e) * h_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(4),
                            get_ptr_as_int64(t0_global, Int64(0)) + (Int64(dl_e) * h_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(4),
                        )
                        sc_col = w_n * Int32(32) + Int32(4) * q
                        dsc = cute.make_rmem_tensor((2, 4), Float32)
                        for jj in cutlass.range_constexpr(2):
                            rs0_i, rs1_i = self._fitq_load_pair(drs_base, (sc_col + Int32(16 * jj)).to(Int64))
                            rs2_i, rs3_i = self._fitq_load_pair(drs_base, (sc_col + Int32(16 * jj + 2)).to(Int64))
                            dsc[jj, 0], dsc[jj, 1] = rs0_i * dscale, rs1_i * dscale
                            dsc[jj, 2], dsc[jj, 3] = rs2_i * dscale, rs3_i * dscale

                        ws_base_e = self._ws_base(workspace)
                        elem_b = 8 if self.ws_accum_bits == 64 else 4
                        half_stride_b = Int64(128 * elem_b)
                        tok_stride_b = Int64(self.ws_fc2_slice_halves) * half_stride_b
                        sub_step = Int64(32 * elem_b)
                        rs = Float32(_RS_H128)
                        ep_ld_base = base + Int32(ep_off) + half_idx * Int32(512) + lane * Int32(16)
                        expert_svh = Int32(0) if cutlass.const_expr(self.broadcast_svh) else comb_e
                        nt_half = nt_e * Int32(2) + half_idx
                        svh_col = nt_half * Int32(128) + lane * Int32(4)
                        sv01, sv23 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(down_svh, Int64(expert_svh) * h_i64 + Int64(svh_col))
                        )
                        if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
                            slice_id_a = nt_e // Int32(m128_slice_nt)
                            nt_in_a = nt_e - slice_id_a * Int32(m128_slice_nt)
                            ring_slot_a = slice_id_a % Int32(self.ws_fc2_ring_slots)
                            half_in_a = nt_in_a * Int32(2) + half_idx
                            slot_stride_b = self._ws_capacity(workspace) * tok_stride_b
                            accum_slot_base = (
                                ws_base_e
                                + Int64(self.WS_ACCUM_BASE_OFF)
                                + Int64(ring_slot_a) * slot_stride_b
                                + Int64(half_in_a) * half_stride_b
                                + Int64(lane) * Int64(elem_b)
                            )
                        else:
                            accum_slot_base = (
                                ws_base_e
                                + Int64(self.WS_ACCUM_BASE_OFF)
                                + Int64(nt_half) * half_stride_b
                                + Int64(lane) * Int64(elem_b)
                            )
                        sg0 = _lane_bit_sign_f32(lane, Int32(1))
                        sg1 = _lane_bit_sign_f32(lane, Int32(2))
                        sg2 = _lane_bit_sign_f32(lane, Int32(4))
                        sg3 = _lane_bit_sign_f32(lane, Int32(8))
                        sg4 = _lane_bit_sign_f32(lane, Int32(16))

                        for mb in cutlass.range_constexpr(8):
                            if (mb_mask_e & Int32(1 << mb)) != Int32(0):
                                for rh in cutlass.range_constexpr(2):
                                    row_loc = Int32(8 * rh) + row_in_8
                                    row_off = row_loc * Int32(ep_row_bytes)
                                    for jj in cutlass.range_constexpr(2):
                                        st_shared_v4_u32(
                                            ep_st_base + row_off + Int32(64 * jj),
                                            _f32_as_u32(facc[mb, 2 * jj, 2 * rh] * dsc[jj, 0]),
                                            _f32_as_u32(facc[mb, 2 * jj + 1, 2 * rh] * dsc[jj, 1]),
                                            _f32_as_u32(facc[mb, 2 * jj, 2 * rh + 1] * dsc[jj, 2]),
                                            _f32_as_u32(facc[mb, 2 * jj + 1, 2 * rh + 1] * dsc[jj, 3]),
                                        )
                                _consumer_bar_sync()

                                for pr in cutlass.range_constexpr(2):
                                    r_loc_a = Int32(8 * pr) + w_in_half
                                    r_loc_b = r_loc_a + Int32(4)
                                    r_full_a = Int32(16 * mb) + r_loc_a
                                    r_full_b = Int32(16 * mb) + r_loc_b
                                    rt_a = ld_shared_i32_relaxed(routes_smem + r_full_a * Int32(4))
                                    rt_b = ld_shared_i32_relaxed(routes_smem + r_full_b * Int32(4))
                                    do_a = (rt_a >= Int32(0)).to(Int32)
                                    do_b = (rt_b >= Int32(0)).to(Int32)
                                    sv0_l, sv1_l = f16x2_to_f32x2(sv01)
                                    sv2_l, sv3_l = f16x2_to_f32x2(sv23)
                                    sv0, sv1, sv2, sv3 = sv0_l * rs, sv1_l * rs, sv2_l * rs, sv3_l * rs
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
                                        self._m128_fc2_emit_row(
                                            ha0, ha1, ha2, ha3, sv0, sv1, sv2, sv3, wt_a, emax_a, tok_a,
                                            accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                        )
                                        self._m128_fc2_emit_row(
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
                                            self._m128_fc2_emit_row(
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
                                            self._m128_fc2_emit_row(
                                                hb0, hb1, hb2, hb3, sv0, sv1, sv2, sv3, wt_b, emax_b, tok_b,
                                                accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                            )
                                _consumer_bar_sync()
                    else:
                        if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
                            nt_w = ld_shared_i32_relaxed(hdr + Int32(8))
                            slice_id_w = nt_w // Int32(m128_slice_nt)
                            ring_slot_w = slice_id_w % Int32(self.ws_fc2_ring_slots)
                            need_epoch_w = slice_id_w // Int32(self.ws_fc2_ring_slots)
                            if need_epoch_w > Int32(0):
                                self._r2_m128_wait_and_help_slot(
                                    n_total, lay, ring_slot_w, need_epoch_w, _tid_x_barrier(), base,
                                    active_m, c_out, workspace, accum_shift,
                                )

                    if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
                        tid_cf = _tid_x_barrier()
                        hdr_d = (
                            base
                            + Int32(tile_off)
                            + (ld_shared_i32_relaxed(base + Int32(cons_off + 24)) & Int32(1))
                            * Int32(tile_slot)
                        )
                        nt_d = ld_shared_i32_relaxed(hdr_d + Int32(8))
                        slice_id_d = nt_d // Int32(m128_slice_nt)
                        ring_slot_d = slice_id_d % Int32(self.ws_fc2_ring_slots)
                        need_epoch_d = slice_id_d // Int32(self.ws_fc2_ring_slots)
                        if tid_cf == Int32(0):
                            rb1_d = ld_shared_i32_relaxed(hdr_d + Int32(4))
                            rb_inc = cutlass.select_(rb1_d >= Int32(0), Int32(2), Int32(1))
                            expected_rbs = (
                                ld_shared_i32_relaxed(base + Int32(cons_off))
                                * Int32(m128_slice_nt)
                            )
                            ws_base_t = self._ws_base(workspace)
                            prev = _atom_add_acq_rel_gpu(
                                ws_base_t + Int64(self.WS_SLICE_DONE_OFF) + Int64(slice_id_d) * Int64(4),
                                rb_inc,
                            )
                            is_last = (prev + rb_inc == expected_rbs).to(Int32)
                            if is_last != Int32(0):
                                _st_release_gpu_u32(
                                    ws_base_t + Int64(self.WS_SLOT_READY_OFF) + Int64(ring_slot_d) * Int64(4),
                                    Uint32(need_epoch_d + Int32(1)),
                                )
                            st_shared_i32(base + Int32(cons_off + 4), is_last)
                        _consumer_bar_sync()
                        is_last_r = ld_shared_i32_relaxed(base + Int32(cons_off + 4))
                        _consumer_bar_sync()
                        if is_last_r != Int32(0):
                            self._r2_m128_help_finalize_slice(
                                n_total, lay, slice_id_d, ring_slot_d, need_epoch_d, tid_cf, base,
                                active_m, c_out, workspace, accum_shift,
                            )

                c_ti_end = ld_shared_i32_relaxed(base + Int32(cons_off + 24))
                ts_end_c = c_ti_end & Int32(1)
                hdr_end = base + Int32(tile_off) + ts_end_c * Int32(tile_slot)
                c_done = (ld_shared_i32_relaxed(hdr_end + Int32(0)) < Int32(0)).to(Int32)
                if ts_end_c == Int32(0):
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_t_empty))
                else:
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_t_empty + _BARRIER_BYTES))
                _consumer_bar_sync()
                if _tid_x_barrier() == Int32(0):
                    st_shared_i32(base + Int32(cons_off + 24), c_ti_end + Int32(1))
                _consumer_bar_sync()

            if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
                tid_end = _tid_x_barrier()
                bidx_end, _, _ = cute.arch.block_idx()
                valid_rbs = ld_shared_i32_relaxed(base + Int32(cons_off))
                grid_here = _grid_x_here()
                if valid_rbs == Int32(0):
                    self._r2_m128_zero_output(n_total, lay, tid_end, Int32(bidx_end), grid_here, active_m, c_out)
                else:
                    for rs_idx in cutlass.range_constexpr(self.ws_fc2_ring_slots):
                        n_for_slot = (
                            self.ws_fc2_n_slices - rs_idx + self.ws_fc2_ring_slots - 1
                        ) // self.ws_fc2_ring_slots
                        self._r2_m128_wait_and_help_slot(
                            n_total, lay, Int32(rs_idx), Int32(n_for_slot), tid_end, base, active_m,
                            c_out, workspace, accum_shift,
                        )
                ws_base_r = self._ws_base(workspace)
                cons_done_addr = ws_base_r + Int64(8)
                _consumer_bar_sync()
                if tid_end == Int32(0):
                    cd = _atom_add_acq_rel_gpu(cons_done_addr, Int32(1))
                    st_shared_i32(
                        base + Int32(cons_off + 4),
                        (cd == grid_here - Int32(1)).to(Int32),
                    )
                _consumer_bar_sync()
                if ld_shared_i32_relaxed(base + Int32(cons_off + 4)) != Int32(0):
                    tok_exp_base = ws_base_r + self._ws_token_offset(workspace)
                    i_tok = tid_end
                    while i_tok < active_m:
                        _st_global_s32(tok_exp_base + Int64(i_tok) * Int64(4), Int32(0))
                        i_tok += Int32(256)
                    if tid_end < Int32(self.ws_fc2_n_slices):
                        _st_global_s32(ws_base_r + Int64(self.WS_SLICE_DONE_OFF) + Int64(tid_end) * Int64(4), Int32(0))
                        _st_global_s32(ws_base_r + Int64(self.WS_FIN_CURSOR_OFF) + Int64(tid_end) * Int64(4), Int32(0))
                        _st_global_s32(ws_base_r + Int64(self.WS_FIN_DONE_OFF) + Int64(tid_end) * Int64(4), Int32(0))
                    if tid_end < Int32(self.ws_fc2_ring_slots):
                        _st_global_s32(ws_base_r + Int64(self.WS_SLOT_EPOCH_OFF) + Int64(tid_end) * Int64(4), Int32(0))
                        _st_global_s32(ws_base_r + Int64(self.WS_SLOT_READY_OFF) + Int64(tid_end) * Int64(4), Int32(0))
                    if tid_end == Int32(0):
                        _st_global_s32(cons_done_addr, Int32(0))

    @cute.jit
    def _r2_m128_fc2_dispatch(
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
        """Dispatch R2 M=128 WS-TMA FC2; ``c_out`` rides as ``workspace[4]``."""
        c_out = workspace[4]
        self._r2_m128_ws_fc2_a8_body(
            a_src, t0_w, t1_w, t0_global, t1_global, c_out, down_svh, topk_weights,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
            tier0_num_experts, tier1_num_experts, tier0_fc2_experts, tier1_fc2_experts,
            active_m, workspace, accum_shift,
        )
