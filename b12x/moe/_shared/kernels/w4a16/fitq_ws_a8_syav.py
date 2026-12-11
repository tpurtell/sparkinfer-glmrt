"""SM121 (GB10) / shared FITQ SyAv (t2/t3) warp-specialized INT8 (A8) routed-MoE kernel.

Extends ``FitqMixedTrellisWSA8Kernel`` strictly for FITQ SyAv (2-bit/3-bit) tiers so
all existing ``t4``/``t6``/MCG/MUL1 WS A8 cubins remain 100% byte-identical on both
SM120 and SM121.

Key SyAv specializations:
1. SM121 dynamic bidirectional tile claiming (``ws_dynamic=True, ws_bidir_claim=True``)
   and L2-working-set-aware FC2 reduction ring sizing:
   - Single L2-hot slice (``nt_group=fc2_n_tiles, ring_slots=1``) when the full
     accumulator fits ``<= 2 MiB`` (e.g. ``m=256``).
   - ``nt_group=2, ring_slots=2`` when two ring slots fit ``<= 8 MiB`` (``m=1024``).
   - ``nt_group=2, ring_slots=1`` above ``8 MiB`` (``m=4096``), avoiding 24 MiB L2
     thrashing.
2. SM121 single-pass ``32 x 512`` fused FC1+Act (``ws_fc1_wide512``) when ``block==32``
   or static ``avg_routes_per_expert >= 64``:
   - Rotates each route ONCE into SMEM across all 512 intermediate columns (2x less
     Mode B producer rotation work, 0 bytes DRAM prerotation round-trip).
   - Skips empty second 32-row sub-blocks in ``_ws_next_claim`` and preserves L2 weight
     reuse across non-empty sub-blocks via ``_ws_last_block_a8``.
   - Coalesces contiguous K64 weight slabs into a single ``cp.async.bulk`` for ``I==512``.
   - Preserves exact 64+64 accumulator registers (zero spills) and unlocks deep
     ``a_stages=4, bc_stages=4..6`` rings.
3. Predicated K3 third-word LDS (``if cross:``, 25% of lanes) and race-free pipelined
   ``_ws_kloop_syav_a8`` across ``jj_count in (2, 4)`` with exact ``int32`` row sums.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2,
    f16x2_to_f32x2,
    fmax_f32,
    get_ptr_as_int64,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_f16x2,
    st_shared_f32,
    st_shared_i32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.gemm.trellis_linear._fitq import (
    FITQ_T2,
    FITQ_T3,
    fitq_syav_lane_keys,
    fitq_syav_lane_layout,
    fitq_syav_windows,
    fitq_syav_windows_to_s8x4x2,
)
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)

from .fitq_ws_a8 import (
    _FITQ_TILE_HEADER_WORDS,
    _INV_511,
    _RAW_RING_BYTES,
    _RAW_SLAB_BYTES,
    FITQ_WS_A8_SYAV_ZERO_POINT,
    FitqMixedTrellisWSA8Kernel,
    _a8_rot16_h2,
    _f32_as_u32,
    _f32_to_bf16_ceil,
    _f32x4_to_s10x4,
    _fast_sigmoid_f32,
    _fmax_abs_f32,
    _had128_quad_unscaled_branchless,
    _ld_shared_bf16_as_f32,
    _rcp_approx_div_f32,
    _resolve_target_cc,
    _s10x4_scaled_to_f32x4,
    _s32_bits_to_f32_rn,
    _st_global_s32,
    _st_release_gpu_u32,
    _st_shared_u16,
    _warp_all_i32,
    normalize_fitq_ws_a8_tile_n,
)
from .kernel import _lane_bit_sign_f32
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _CLAIM_SLOTS,
    _MAX_BC_STAGES,
    _PRODUCER_THREADS,
    _TILE_STAGES,
    _atom_add_acq_rel_gpu,
    _atom_add_relaxed_gpu,
    _consumer_bar_sync,
    _consumer_bar_sync_128,
    _mbar_arrive,
    _mbar_arrive_expect_tx,
    _mbar_wait,
    _producer_bar_sync,
    _st_relaxed_gpu_u32,
)
from .ws_a8 import (
    A8_MAGIC_BITS,
    a8_rescale,
    imma_m16n8k32_s8,
    prmt_b32,
    st_shared_v2_u32_a8,
)


class FitqMixedTrellisSyAvWSA8Kernel(FitqMixedTrellisWSA8Kernel):
    """FITQ SyAv (t2/t3) warp-specialized INT8 (A8) routed-MoE prefill kernel."""

    SYAV_WS_A8_VERSION = 2

    def __init__(
        self,
        *,
        driver,
        tier0,
        tier1,
        max_shared_mem: int,
        descriptor_bits: int = 9,
        ws_tile_n: tuple[int, int] | None = None,
        dynamic_tiles: bool = False,
        prerotate: bool | None = None,
        full_rotation_output_dtype: str = "bf16",
        broadcast_svh: bool = False,
        accum_bits: int | None = None,
        fc2_nt_group: int | None = None,
        fc2_ring_slots: int | None = None,
        fc2_in_kernel_finalize: bool | None = None,
        fc2_ep_rows: int | None = None,
        fc1_wide512: bool | None = None,
    ):
        cc = _resolve_target_cc()
        is_sm121 = cc == (12, 1)
        hidden = int(driver.hidden_size)
        inter = int(driver.intermediate_size)
        raw_tile_fc1, raw_tile_fc2 = (
            (int(driver.fc1.tile_n), int(driver.fc2.tile_n))
            if ws_tile_n is None
            else (int(ws_tile_n[0]), int(ws_tile_n[1]))
        )
        tile_fc1, tile_fc2 = normalize_fitq_ws_a8_tile_n(
            hidden_size=hidden,
            intermediate_size=inter,
            fc1_tile_n=raw_tile_fc1,
            fc2_tile_n=raw_tile_fc2,
        )
        eff_dynamic = bool(dynamic_tiles) or is_sm121
        eff_in_kern = is_sm121 if fc2_in_kernel_finalize is None else bool(fc2_in_kernel_finalize)
        eff_nt_group = fc2_nt_group
        eff_ring_slots = fc2_ring_slots
        if is_sm121 and eff_in_kern and tile_fc2 in (128, 256) and hidden % tile_fc2 == 0:
            elem_b = 8 if (accum_bits == 64) else 4
            fc2_n_tiles = hidden // tile_fc2
            if eff_nt_group is None:
                if int(driver.size_m) * hidden * elem_b <= 2 * 1024 * 1024:
                    eff_nt_group = fc2_n_tiles
                else:
                    eff_nt_group = 1 if inter <= 256 else 2
            req_nt = max(1, min(int(eff_nt_group), fc2_n_tiles))
            while fc2_n_tiles % req_nt != 0:
                req_nt -= 1
            if eff_ring_slots is None:
                n_slices = fc2_n_tiles // req_nt
                slice_halves = req_nt * (tile_fc2 // 128)
                single_slot_bytes = int(driver.size_m) * slice_halves * 128 * elem_b
                eff_ring_slots = (
                    2
                    if (n_slices > 1 and 2 * single_slot_bytes <= 8 * 1024 * 1024)
                    else 1
                )

        self.ws_fc1_wide512 = False
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            max_shared_mem=max_shared_mem,
            descriptor_bits=descriptor_bits,
            ws_tile_n=ws_tile_n,
            dynamic_tiles=eff_dynamic,
            prerotate=prerotate,
            full_rotation_output_dtype=full_rotation_output_dtype,
            broadcast_svh=broadcast_svh,
            accum_bits=accum_bits,
            fc2_nt_group=eff_nt_group,
            fc2_ring_slots=eff_ring_slots,
            fc2_in_kernel_finalize=fc2_in_kernel_finalize,
            fc2_ep_rows=fc2_ep_rows,
        )
        if not self.ws_has_syav:
            raise ValueError("FitqMixedTrellisSyAvWSA8Kernel requires FITQ SyAv (t2/t3) tiers")

        block = int(self.ws_m)
        avg_routes = (int(driver.size_m) * int(self.top_k)) / max(1, int(driver.num_experts))
        wide512_eligible = bool(
            is_sm121
            and self.ws_dynamic
            and (not self.ws_prerotate_a8)
            and inter % 512 == 0
            and tile_fc1 == 256
            and block in (32, 64)
        )
        wide512_default = bool(wide512_eligible and (block == 32 or avg_routes >= 64.0))
        self.ws_fc1_wide512 = (
            wide512_default if fc1_wide512 is None else (wide512_eligible and bool(fc1_wide512))
        )

        self._layout_fc2["tile_slot"] = self.ws_tile_slot

        def _build_syav_fc1_layout(
            fc1_n: int,
            *,
            gate_hi_bytes: int,
            gate_lo_bytes: int,
            gate_sc_bytes: int,
            raw_ring_bytes: int,
            fc2_meta_bytes: int,
            want_a: tuple[int, ...],
            a_slot: int,
            t_slot: int,
        ):
            bc_slot = 4 * (fc1_n // 16) * 32 * self.ws_max_bits
            fixed = (
                gate_hi_bytes
                + gate_lo_bytes
                + gate_sc_bytes
                + raw_ring_bytes
                + fc2_meta_bytes
                + _TILE_STAGES * (t_slot + 2 * _BARRIER_BYTES)
                + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
                + 16
            )
            budget = int(max_shared_mem) - 1024 - fixed
            chosen_a, chosen_bc = 0, 0
            for cand_a in want_a:
                rest = budget - cand_a * (a_slot + 2 * _BARRIER_BYTES)
                cand_bc = (
                    min(_MAX_BC_STAGES, rest // (bc_slot + 2 * _BARRIER_BYTES))
                    if rest > 0
                    else 0
                )
                if cand_bc >= 4 or (cand_a == want_a[-1] and cand_bc >= 2):
                    chosen_a, chosen_bc = cand_a, cand_bc
                    break
            if chosen_bc < 2:
                raise ValueError(
                    f"FitqMixedTrellisSyAvWSA8Kernel SMEM overflow: fc1_n={fc1_n} "
                    f"max_shared_mem={max_shared_mem} fixed={fixed}"
                )
            a_off = 0
            bc_off = a_off + chosen_a * a_slot
            raw_off = bc_off + chosen_bc * bc_slot
            gate_hi_off = raw_off + raw_ring_bytes
            gate_lo_off = gate_hi_off + gate_hi_bytes
            gate_sc_off = gate_lo_off + gate_lo_bytes
            fc2_meta_off = gate_sc_off + gate_sc_bytes
            tile_off = fc2_meta_off + fc2_meta_bytes
            bar_a_full = tile_off + _TILE_STAGES * t_slot
            bar_a_empty = bar_a_full + chosen_a * _BARRIER_BYTES
            bar_bc_full = bar_a_empty + chosen_a * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + chosen_bc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + chosen_bc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _TILE_STAGES * _BARRIER_BYTES
            claim_off = bar_t_empty + _TILE_STAGES * _BARRIER_BYTES
            cons_flag_off = claim_off + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            smem_bytes = cons_flag_off + 16
            check_mbarriers_clear_of_data(
                "FITQ SyAv Trellis WS A8",
                [("all", bar_a_full, claim_off)],
                [("rings + staging + tiles", 0, bar_a_full), ("claim + flags", claim_off, smem_bytes)],
                total=smem_bytes,
            )
            return {
                "a_slot": a_slot,
                "tile_slot": t_slot,
                "a_stages": chosen_a,
                "bc_stages": chosen_bc,
                "bc_slot": bc_slot,
                "a_off": a_off,
                "bc_off": bc_off,
                "raw_off": raw_off,
                "gate_hi_off": gate_hi_off,
                "gate_lo_off": gate_lo_off,
                "gate_sc_off": gate_sc_off,
                "fc2_meta_off": fc2_meta_off,
                "tile_off": tile_off,
                "bar_a_full": bar_a_full,
                "bar_a_empty": bar_a_empty,
                "bar_bc_full": bar_bc_full,
                "bar_bc_empty": bar_bc_empty,
                "bar_t_full": bar_t_full,
                "bar_t_empty": bar_t_empty,
                "claim_off": claim_off,
                "cons_flag_off": cons_flag_off,
                "smem_bytes": smem_bytes,
                "shared_words": (smem_bytes + 3) // 4,
            }

        if self.ws_fc1_wide512:
            self._layout_fc1 = _build_syav_fc1_layout(
                512,
                gate_hi_bytes=32 * 512,
                gate_lo_bytes=32 * (512 // 4),
                gate_sc_bytes=32 * (512 // 32) * 2,
                raw_ring_bytes=_RAW_RING_BYTES,
                fc2_meta_bytes=2 * 512 * 2,
                want_a=(4, 3, 2),
                a_slot=32 * 136,
                t_slot=4 * (_FITQ_TILE_HEADER_WORDS + 32),
            )
        else:
            self._layout_fc1 = _build_syav_fc1_layout(
                tile_fc1,
                gate_hi_bytes=block * tile_fc1,
                gate_lo_bytes=block * (tile_fc1 // 4),
                gate_sc_bytes=block * (tile_fc1 // 32) * 2,
                raw_ring_bytes=0 if self.ws_prerotate_a8 else _RAW_RING_BYTES,
                fc2_meta_bytes=4 * tile_fc1 * 2,
                want_a=(3, 2),
                a_slot=self.ws_a_slot_bytes,
                t_slot=self.ws_tile_slot,
            )

        self._ws_set_phase(True)
        max_smem = max(self._layout_fc1["smem_bytes"], self._layout_fc2["smem_bytes"])
        if max_smem > int(max_shared_mem):
            raise ValueError("FitqMixedTrellisSyAvWSA8Kernel SMEM exceeds device limit")
        self._ws_max_smem_bytes = max_smem
        self._ws_max_shared_words = (max_smem + 3) // 4
        self.ws_smem_bytes = max_smem
        self.shared_words = self._ws_max_shared_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            ("fitq_syav_ws_a8", self.SYAV_WS_A8_VERSION, self.ws_fc1_wide512),
        )

    def _ws_set_phase(self, is_fc1: bool):
        wide = bool(is_fc1 and getattr(self, "ws_fc1_wide512", False))
        tile_n = 512 if wide else (self.ws_tiles[0] if is_fc1 else self.ws_tiles[1])
        self.ws_cur_m = 32 if wide else self.ws_m
        self.ws_cur_mb = self.ws_cur_m // 16
        self.ws_cur_sub_blocks = (self.ws_m // 32) if wide else 1
        self.ws_cur_jj = 4 if wide else 2
        self.ws_cur_a_payload_bytes = self.ws_cur_m * 128
        self.ws_n = tile_n
        self.ws_n16 = tile_n // 16
        self.ws_consumer_warps = 8 if wide else (tile_n // 32)
        self.ws_consumer_threads = self.ws_consumer_warps * 32
        self.ws_consumer_slots = self.ws_consumer_threads
        self.ws_threads = self.ws_consumer_slots + _PRODUCER_THREADS
        self.ws_setmaxnreg = self.ws_threads > 256
        lay = self._layout_fc1 if is_fc1 else self._layout_fc2
        self.ws_a_slot = lay["a_slot"]
        self.ws_cur_tile_slot = lay.get("tile_slot", self.ws_tile_slot)
        self.ws_a_stages = lay["a_stages"]
        self.ws_bc_stages = lay["bc_stages"]
        self.ws_bc_slot = lay["bc_slot"]
        self.ws_a_off = lay["a_off"]
        self.ws_bc_off = lay["bc_off"]
        self.ws_raw_off = lay["raw_off"]
        self.ws_gate_hi_off = lay["gate_hi_off"]
        self.ws_gate_lo_off = lay["gate_lo_off"]
        self.ws_gate_sc_off = lay["gate_sc_off"]
        self.ws_fc2_meta_off = lay["fc2_meta_off"]
        self.ws_tile_off = lay["tile_off"]
        self.ws_bar_a_full = lay["bar_a_full"]
        self.ws_bar_a_empty = lay["bar_a_empty"]
        self.ws_bar_bc_full = lay["bar_bc_full"]
        self.ws_bar_bc_empty = lay["bar_bc_empty"]
        self.ws_bar_t_full = lay["bar_t_full"]
        self.ws_bar_t_empty = lay["bar_t_empty"]
        self.ws_claim_off = lay["claim_off"]
        self.ws_cons_flag_off = lay["cons_flag_off"]
        self.ws_smem_bytes = lay["smem_bytes"]
        self.shared_words = lay["shared_words"]

    @cute.jit
    def _ws_tile_meta(
        self,
        is_fc1: cutlass.Constexpr,
        t: Int32,
        n_tiles: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
    ):
        rb_sub = t // n_tiles
        nt = t - rb_sub * n_tiles
        if cutlass.const_expr(is_fc1 and self.ws_fc1_wide512 and self.ws_cur_sub_blocks == 2):
            rb = rb_sub >> Int32(1)
        else:
            rb = rb_sub
        combined = block_expert_ids[rb].to(Int32)
        total = tier0_num_experts + tier1_num_experts
        if cutlass.const_expr(is_fc1):
            gt, gl = self._ws_proj_tier(
                combined, Int32(0), tier0_lo_experts, tier1_lo_experts, descriptor_map, total
            )
            ut, ul = self._ws_proj_tier(
                combined, Int32(1), tier0_hi_experts, tier1_hi_experts, descriptor_map, total
            )
            return rb_sub, nt, combined, gt, gl, ut, ul
        else:
            dt, dl = self._ws_proj_tier(
                combined, Int32(2), tier0_lo_experts, tier1_lo_experts, descriptor_map, total
            )
            return rb_sub, nt, combined, dt, dl, dt, dl

    @cute.jit
    def _ws_next_claim(
        self,
        is_fc1: cutlass.Constexpr,
        j: Int32,
        nclaimed: Int32,
        cta: Int32,
        grid: Int32,
        route_blocks: Int32,
        n_tiles: Int32,
        claim_base: Int32,
        counter_addr: Int64,
        ptid: Int32,
        packed_route_indices: cute.Tensor,
        live: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
    ):
        sub_blocks = self.ws_cur_sub_blocks
        total_tiles = (
            route_blocks * Int32(sub_blocks) * n_tiles
            if cutlass.const_expr(is_fc1 and self.ws_fc1_wide512)
            else route_blocks * n_tiles
        )
        meta = (
            n_tiles,
            block_expert_ids,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_lo_experts,
            tier1_lo_experts,
            tier0_hi_experts,
            tier1_hi_experts,
        )
        t = total_tiles
        rb = Int32(0)
        nt = Int32(0)
        combined = Int32(0)
        gt = Int32(-1)
        gl = Int32(0)
        ut = Int32(-1)
        ul = Int32(0)
        if cutlass.const_expr(self.ws_dynamic):
            slot = claim_base + (j % Int32(_CLAIM_SLOTS)) * Int32(4)
            if j >= nclaimed:
                if ptid == Int32(0):
                    c = total_tiles
                    found = Int32(0)
                    raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                    while found == Int32(0):
                        if raw_k >= total_tiles:
                            c = total_tiles
                            found = Int32(1)
                        else:
                            if cutlass.const_expr(is_fc1 and self.ws_fc1_wide512):
                                raw_rb_sub = raw_k // n_tiles
                                c_nt = raw_k - raw_rb_sub * n_tiles
                                if cutlass.const_expr(sub_blocks == 2):
                                    raw_rb = raw_rb_sub >> Int32(1)
                                    c_sub = raw_rb_sub & Int32(1)
                                else:
                                    raw_rb = raw_rb_sub
                                    c_sub = Int32(0)
                                half_rb = raw_rb >> Int32(1)
                                c_rb = cutlass.select_(
                                    (raw_rb & Int32(1)) == Int32(0),
                                    half_rb,
                                    route_blocks - Int32(1) - half_rb,
                                )
                                c_rb_sub = (
                                    (c_rb << Int32(1)) | c_sub
                                    if cutlass.const_expr(sub_blocks == 2)
                                    else c_rb
                                )
                                c_tile = c_rb_sub * n_tiles + c_nt
                                has_rows = Int32(1)
                                if cutlass.const_expr(sub_blocks == 2):
                                    if c_sub != Int32(0):
                                        first_r = packed_route_indices[
                                            Int64(c_rb_sub) * Int64(32)
                                        ].to(Int32)
                                        has_rows = (first_r < live).to(Int32)
                                ok = Int32(0)
                                if has_rows != Int32(0):
                                    _rb, _nt, _cb, cgt, _cgl, cut, _cul = self._ws_tile_meta(
                                        is_fc1, c_tile, *meta
                                    )
                                    ok = (cgt >= Int32(0) and cut >= Int32(0)).to(Int32)
                                if ok != Int32(0):
                                    c = c_tile
                                    found = Int32(1)
                                else:
                                    raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                            else:
                                if cutlass.const_expr(is_fc1):
                                    raw_rb = raw_k // n_tiles
                                    c_nt = raw_k - raw_rb * n_tiles
                                else:
                                    slice_nt = Int32(self.ws_fc2_slice_nt)
                                    slice_tiles = route_blocks * slice_nt
                                    slice_id = raw_k // slice_tiles
                                    rem = raw_k - slice_id * slice_tiles
                                    raw_rb = rem // slice_nt
                                    nt_in = rem - raw_rb * slice_nt
                                    c_nt = slice_id * slice_nt + nt_in
                                half_rb = raw_rb >> Int32(1)
                                c_rb = cutlass.select_(
                                    (raw_rb & Int32(1)) == Int32(0),
                                    half_rb,
                                    route_blocks - Int32(1) - half_rb,
                                )
                                c_tile = c_rb * n_tiles + c_nt
                                _rb, _nt, _cb, cgt, _cgl, cut, _cul = self._ws_tile_meta(
                                    is_fc1, c_tile, *meta
                                )
                                ok = (cgt >= Int32(0) and cut >= Int32(0)).to(Int32)
                                if ok != Int32(0):
                                    c = c_tile
                                    found = Int32(1)
                                else:
                                    raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                    st_shared_i32(slot, c)
                _producer_bar_sync()
                nclaimed = j + Int32(1)
            t = ld_shared_i32_relaxed(slot)
            j += Int32(1)
            if t < total_tiles:
                rb, nt, combined, gt, gl, ut, ul = self._ws_tile_meta(is_fc1, t, *meta)
        else:
            found = Int32(0)
            while found == Int32(0):
                raw_k = cta + j * grid
                j += Int32(1)
                if raw_k >= total_tiles:
                    t = total_tiles
                    found = Int32(1)
                else:
                    if cutlass.const_expr(is_fc1):
                        t = raw_k
                    else:
                        slice_nt = Int32(self.ws_fc2_slice_nt)
                        slice_tiles = route_blocks * slice_nt
                        slice_id = raw_k // slice_tiles
                        rem = raw_k - slice_id * slice_tiles
                        c_rb = rem // slice_nt
                        nt_in = rem - c_rb * slice_nt
                        c_nt = slice_id * slice_nt + nt_in
                        t = c_rb * n_tiles + c_nt
                    rb, nt, combined, gt, gl, ut, ul = self._ws_tile_meta(is_fc1, t, *meta)
                    if gt >= Int32(0) and ut >= Int32(0):
                        found = Int32(1)
        return j, nclaimed, t, rb, nt, combined, gt, gl, ut, ul

    @cute.jit
    def _ws_valid_rows(self, packed_route_indices: cute.Tensor, rb: Int32, live: Int32, lane: Int32):
        count = Int32(0)
        for i in cutlass.range_constexpr((self.ws_cur_m + 31) // 32):
            r = lane + Int32(32 * i)
            if r < Int32(self.ws_cur_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_cur_m) + Int64(r)].to(Int32)
                if idx < live:
                    count += Int32(1)
        return cute.arch.warp_redux_sync(count, "add")

    @cute.jit
    def _ws_last_block_a8(
        self,
        is_fc1: cutlass.Constexpr,
        block_expert_ids: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb_sub: Int32,
        route_blocks: Int32,
        live: Int32,
    ):
        if cutlass.const_expr(is_fc1 and self.ws_fc1_wide512 and self.ws_cur_sub_blocks == 2):
            rb = rb_sub >> Int32(1)
            sub = rb_sub & Int32(1)
            last = Int32(0)
            if (
                sub != Int32(0)
                or packed_route_indices[Int64(rb_sub + Int32(1)) * Int64(32)].to(Int32) >= live
            ):
                last = self._ws_last_block(block_expert_ids, rb, route_blocks)
            return last
        else:
            return self._ws_last_block(block_expert_ids, rb_sub, route_blocks)

    @cute.jit
    def _ws_issue_bc_syav(
        self,
        is_fc1: cutlass.Constexpr,
        base: Int32,
        slot: Int32,
        unit: Int32,
        wrow0: Int64,
        wstride: Int64,
        row_bytes: Int32,
        last_reader: Int32,
    ):
        bar = base + Int32(self.ws_bar_bc_full) + slot * Int32(_BARRIER_BYTES)
        dst = base + Int32(self.ws_bc_off) + slot * Int32(self.ws_bc_slot)
        total_bytes = row_bytes * Int32(4)
        _mbar_arrive_expect_tx(bar, total_bytes)
        if cutlass.const_expr(is_fc1 and self.ws_fc1_wide512 and self.intermediate_size == 512):
            src = wrow0 + Int64(unit * Int32(4)) * wstride
            if last_reader != Int32(0):
                policy = create_l2_evict_first_policy()
                cp_async_bulk_g2s_mbar_l2hint(dst, src, total_bytes, bar, policy)
            else:
                cp_async_bulk_g2s_mbar(dst, src, total_bytes, bar)
        else:
            if last_reader != Int32(0):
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
    def _ws_publish_tile(
        self,
        base: Int32,
        ti: Int32,
        valid: Int32,
        rb: Int32,
        nt: Int32,
        gtier: Int32,
        utier: Int32,
        gscale: Float32,
        uscale: Float32,
        grs: Int64,
        urs: Int64,
        packed_route_indices: cute.Tensor,
        live: Int32,
        ptid: Int32,
        combined: Int32,
        is_end: cutlass.Constexpr = False,
    ):
        slot = ti % Int32(_TILE_STAGES)
        _mbar_wait(
            base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES),
            ((ti // Int32(_TILE_STAGES)) & Int32(1)) ^ Int32(1),
        )
        hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_cur_tile_slot)
        if ptid == Int32(0):
            st_shared_i32(hdr, valid)
            st_shared_i32(hdr + Int32(4), rb)
            st_shared_i32(hdr + Int32(8), nt)
            st_shared_i32(hdr + Int32(12), gtier)
            st_shared_f32(hdr + Int32(16), gscale)
            st_shared_i32(hdr + Int32(20), (grs & Int64(0xFFFFFFFF)).to(Int32))
            st_shared_i32(hdr + Int32(24), (grs >> Int64(32)).to(Int32))
            st_shared_i32(hdr + Int32(28), combined)
            st_shared_i32(hdr + Int32(32), utier)
            st_shared_f32(hdr + Int32(36), uscale)
            st_shared_i32(hdr + Int32(40), (urs & Int64(0xFFFFFFFF)).to(Int32))
            st_shared_i32(hdr + Int32(44), (urs >> Int64(32)).to(Int32))
        if cutlass.const_expr(not is_end):
            if ptid < Int32(self.ws_cur_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_cur_m) + Int64(ptid)].to(Int32)
                if idx >= live:
                    idx = Int32(-1)
                st_shared_i32(hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + ptid * Int32(4), idx)
        _mbar_arrive(base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES))

    @cute.jit
    def _ws_load_toks_slab16(
        self,
        toks: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb: Int32,
        r_loc: Int32,
        live: Int32,
    ):
        for s in cutlass.range_constexpr(self.ws_cur_mb):
            row = Int32(16 * s) + r_loc
            tok = Int32(-1)
            if row < Int32(self.ws_cur_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_cur_m) + Int64(row)].to(Int32)
                if idx < live:
                    tok = idx // Int32(self.top_k)
            toks[s] = tok

    @cute.jit
    def _ws_rot_raw_slab16(
        self,
        raw_buf_addr: Int32,
        a_dst: Int32,
        row: Int32,
        r_loc: Int32,
        chunk: Int32,
        lane: Int32,
        sw_p,
        tier0_u: Int32,
    ):
        half = chunk >> Int32(2)
        c0 = (chunk & Int32(3)) << Int32(1)
        base_h = raw_buf_addr + r_loc * Int32(256) + half * Int32(128)
        swz_m = r_loc ^ half
        x0, x1, x2, x3 = ld_shared_v4_u32(base_h + ((c0 ^ swz_m) & Int32(7)) * Int32(16))
        x4, x5, x6, x7 = ld_shared_v4_u32(
            base_h + (((c0 + Int32(1)) ^ swz_m) & Int32(7)) * Int32(16)
        )
        xh = (
            cvt_bf16x2_to_f16x2(x0),
            cvt_bf16x2_to_f16x2(x1),
            cvt_bf16x2_to_f16x2(x2),
            cvt_bf16x2_to_f16x2(x3),
            cvt_bf16x2_to_f16x2(x4),
            cvt_bf16x2_to_f16x2(x5),
            cvt_bf16x2_to_f16x2(x6),
            cvt_bf16x2_to_f16x2(x7),
        )
        swz_off = row * Int32(128) + ((chunk ^ row) & Int32(7)) * Int32(16)
        meta_off = Int32(self.ws_cur_a_payload_bytes) + row * Int32(8)
        q, a_sc, bias = _a8_rot16_h2(xh, sw_p, lane, False, True)
        st_shared_v4_u32(a_dst + swz_off, q[0], q[1], q[2], q[3])
        if chunk == Int32(0):
            st_shared_v2_u32_a8(a_dst + meta_off, _f32_as_u32(a_sc), _f32_as_u32(bias))

    @cute.jit
    def _ws_producer_a8(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        base: Int32,
        ptid: Int32,
        cta: Int32,
        grid: Int32,
        active_m: Int32,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
        workspace: cute.Tensor,
    ):
        lane = ptid & Int32(31)
        n_tiles = Int32((n_total // 2) // self.ws_n if is_fc1 else n_total // self.ws_n)
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
        total_tiles = (
            route_blocks * Int32(self.ws_cur_sub_blocks) * n_tiles
            if cutlass.const_expr(is_fc1 and self.ws_fc1_wide512)
            else route_blocks * n_tiles
        )
        live = active_m * Int32(self.top_k)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks_per_tile = Int32(k_size // 128)
        c_units = Int32(k_size // 64)
        n_projs = 2 if is_fc1 else 1
        meta = (
            block_expert_ids,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_lo_experts,
            tier1_lo_experts,
            tier0_hi_experts,
            tier1_hi_experts,
        )
        claim_base = base + Int32(self.ws_claim_off)
        counter_addr = get_ptr_as_int64(workspace, Int64(0))
        claim = (
            cta, grid, route_blocks, n_tiles, claim_base, counter_addr, ptid,
            packed_route_indices, live,
        )
        nclaimed = Int32(0)

        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = self._ws_next_claim(
            is_fc1, Int32(0), nclaimed, *claim, *meta
        )
        cproj = Int32(0)
        cu = Int32(0)
        cwrow0 = Int64(0)
        cwstride = Int64(0)
        crow_bytes = Int32(0)
        clast = Int32(0)
        if ct < total_tiles and ptid == Int32(0):
            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt, t0_w, t1_w,
                tier0_lo_experts, tier1_lo_experts,
            )
            clast = self._ws_last_block_a8(
                is_fc1, block_expert_ids, packed_route_indices, crb, route_blocks, live
            )

        bc_issued = Int32(0)
        for i in cutlass.range_constexpr(nc):
            if ct < total_tiles:
                if ptid == Int32(0):
                    self._ws_issue_bc_syav(
                        is_fc1, base, Int32(i), cu, cwrow0, cwstride, crow_bytes, clast
                    )
                bc_issued += Int32(1)
                cu += Int32(1)
                if cu == c_units:
                    cu = Int32(0)
                    if cutlass.const_expr(is_fc1):
                        if cproj == Int32(0):
                            cproj = Int32(1)
                            if ptid == Int32(0):
                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut, t0_w, t1_w,
                                    tier0_lo_experts, tier1_lo_experts,
                                )
                        else:
                            cproj = Int32(0)
                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                            )
                            if ct < total_tiles and ptid == Int32(0):
                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt, t0_w, t1_w,
                                    tier0_lo_experts, tier1_lo_experts,
                                )
                                clast = self._ws_last_block_a8(
                                    is_fc1, block_expert_ids, packed_route_indices, crb,
                                    route_blocks, live,
                                )
                    else:
                        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                            self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                        )
                        if ct < total_tiles and ptid == Int32(0):
                            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt, t0_w, t1_w,
                                tier0_lo_experts, tier1_lo_experts,
                            )
                            clast = self._ws_last_block_a8(
                                is_fc1, block_expert_ids, packed_route_indices, crb,
                                route_blocks, live,
                            )

        use_direct_int8 = (not is_fc1) or self.ws_prerotate_a8
        t0_unit = self.tier0.fc1.fitq_output_unit if is_fc1 else self.tier0.fc2.fitq_output_unit
        t1_unit = self.tier1.fc1.fitq_output_unit if is_fc1 else self.tier1.fc2.fitq_output_unit

        if cutlass.const_expr(use_direct_int8):
            rows = cute.make_rmem_tensor((self.ws_m // 16 + 1,), Int32)
            ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            aproj = Int32(0)
            ab = Int32(0)
            prev_arb = Int32(-1)
            avalid = Int32(0)
            if at < total_tiles:
                self._ws_load_rows_int8(is_fc1, rows, packed_route_indices, arb, ptid, live)
                avalid = self._ws_valid_rows(packed_route_indices, arb, live, lane)
                prev_arb = arb
            a_issued = Int32(0)
            for i in cutlass.range_constexpr(na):
                if at < total_tiles:
                    self._ws_issue_a_int8(
                        is_fc1, k_size, a_src, a_meta_src, rows, avalid, base, Int32(i), ab, aproj, ptid,
                        base + Int32(self.ws_bar_a_full + i * _BARRIER_BYTES),
                    )
                    a_issued += Int32(1)
                    ab += Int32(1)
                    if ab == blocks_per_tile:
                        ab = Int32(0)
                        if cutlass.const_expr(is_fc1):
                            if aproj == Int32(0):
                                aproj = Int32(1)
                            else:
                                aproj = Int32(0)
                                ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                    self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                                )
                                if at < total_tiles and arb != prev_arb:
                                    self._ws_load_rows_int8(
                                        is_fc1, rows, packed_route_indices, arb, ptid, live
                                    )
                                    avalid = self._ws_valid_rows(packed_route_indices, arb, live, lane)
                                    prev_arb = arb
                        else:
                            ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                            )
                            if at < total_tiles and arb != prev_arb:
                                self._ws_load_rows_int8(
                                    is_fc1, rows, packed_route_indices, arb, ptid, live
                                )
                                avalid = self._ws_valid_rows(packed_route_indices, arb, live, lane)
                                prev_arb = arb

            jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            blk = Int32(0)
            ti = Int32(0)
            while dt < total_tiles:
                dvalid = Int32(0)
                if ptid < Int32(32):
                    dvalid = self._ws_valid_rows(packed_route_indices, drb, live, lane)
                gscale = cutlass.select_(dgt == Int32(1), Float32(t1_unit), Float32(t0_unit))
                uscale = cutlass.select_(dut == Int32(1), Float32(t1_unit), Float32(t0_unit))
                grs = Int64(0)
                urs = Int64(0)
                if ptid == Int32(0):
                    grs = cutlass.select_(
                        dgt == Int32(1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dgl, dnt, 0),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dgl, dnt, 0),
                    )
                    if cutlass.const_expr(is_fc1):
                        urs = cutlass.select_(
                            dut == Int32(1),
                            self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dul, dnt, 1),
                            self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dul, dnt, 1),
                        )
                self._ws_publish_tile(
                    base, ti, dvalid, drb, dnt, dgt, dut, gscale, uscale, grs, urs,
                    packed_route_indices, live, ptid, dcomb, False,
                )
                ti += Int32(1)
                for _p in cutlass.range_constexpr(n_projs):
                    b = Int32(0)
                    while b < blocks_per_tile:
                        if blk >= Int32(1):
                            if ct < total_tiles:
                                fill = bc_issued % Int32(nc)
                                if ptid == Int32(0):
                                    _mbar_wait(
                                        base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                        ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                    )
                                    self._ws_issue_bc_syav(
                                        is_fc1, base, fill, cu, cwrow0, cwstride, crow_bytes, clast
                                    )
                                bc_issued += Int32(1)
                                cu += Int32(1)
                                if cu == c_units:
                                    cu = Int32(0)
                                    if cutlass.const_expr(is_fc1):
                                        if cproj == Int32(0):
                                            cproj = Int32(1)
                                            if ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                        else:
                                            cproj = Int32(0)
                                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                            )
                                            if ct < total_tiles and ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                                clast = self._ws_last_block_a8(
                                                    is_fc1, block_expert_ids, packed_route_indices,
                                                    crb, route_blocks, live,
                                                )
                                    else:
                                        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                            self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                        )
                                        if ct < total_tiles and ptid == Int32(0):
                                            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                            )
                                            clast = self._ws_last_block_a8(
                                                is_fc1, block_expert_ids, packed_route_indices,
                                                crb, route_blocks, live,
                                            )
                            if at < total_tiles:
                                fill = a_issued % Int32(na)
                                _mbar_wait(
                                    base + Int32(self.ws_bar_a_empty) + fill * Int32(_BARRIER_BYTES),
                                    ((a_issued // Int32(na)) & Int32(1)) ^ Int32(1),
                                )
                                self._ws_issue_a_int8(
                                    is_fc1, k_size, a_src, a_meta_src, rows, avalid, base, fill, ab, aproj,
                                    ptid, base + Int32(self.ws_bar_a_full) + fill * Int32(_BARRIER_BYTES),
                                )
                                a_issued += Int32(1)
                                ab += Int32(1)
                                if ab == blocks_per_tile:
                                    ab = Int32(0)
                                    if cutlass.const_expr(is_fc1):
                                        if aproj == Int32(0):
                                            aproj = Int32(1)
                                        else:
                                            aproj = Int32(0)
                                            ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                                self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                                            )
                                            if at < total_tiles and arb != prev_arb:
                                                self._ws_load_rows_int8(
                                                    is_fc1, rows, packed_route_indices, arb, ptid, live
                                                )
                                                avalid = self._ws_valid_rows(packed_route_indices, arb, live, lane)
                                                prev_arb = arb
                                    else:
                                        ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                            self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                                        )
                                        if at < total_tiles and arb != prev_arb:
                                            self._ws_load_rows_int8(
                                                is_fc1, rows, packed_route_indices, arb, ptid, live
                                            )
                                            avalid = self._ws_valid_rows(packed_route_indices, arb, live, lane)
                                            prev_arb = arb
                            if ct < total_tiles:
                                fill = bc_issued % Int32(nc)
                                if ptid == Int32(0):
                                    _mbar_wait(
                                        base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                        ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                    )
                                    self._ws_issue_bc_syav(
                                        is_fc1, base, fill, cu, cwrow0, cwstride, crow_bytes, clast
                                    )
                                bc_issued += Int32(1)
                                cu += Int32(1)
                                if cu == c_units:
                                    cu = Int32(0)
                                    if cutlass.const_expr(is_fc1):
                                        if cproj == Int32(0):
                                            cproj = Int32(1)
                                            if ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                        else:
                                            cproj = Int32(0)
                                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                            )
                                            if ct < total_tiles and ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                                clast = self._ws_last_block_a8(
                                                    is_fc1, block_expert_ids, packed_route_indices,
                                                    crb, route_blocks, live,
                                                )
                                    else:
                                        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                            self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                        )
                                        if ct < total_tiles and ptid == Int32(0):
                                            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                            )
                                            clast = self._ws_last_block_a8(
                                                is_fc1, block_expert_ids, packed_route_indices,
                                                crb, route_blocks, live,
                                            )
                        blk += Int32(1)
                        b += Int32(1)
                jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                    is_fc1, jd, nclaimed, *claim, *meta
                )
        else:
            a_src_base = get_ptr_as_int64(a_src, Int64(0))
            raw_base0 = base + Int32(self.ws_raw_off)
            raw_base1 = raw_base0 + Int32(_RAW_SLAB_BYTES)
            r_loc = ptid >> Int32(3)
            chunk = ptid & Int32(7)
            toks = cute.make_rmem_tensor((self.ws_cur_mb,), Int32)
            jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            prev_drb = Int32(-1)
            prev_v = Int32(0)
            blk = Int32(0)
            ti = Int32(0)
            while _warp_all_i32((dt < total_tiles).to(Int32)) != Int32(0):
                if _warp_all_i32((drb != prev_drb).to(Int32)) != Int32(0):
                    prev_v = self._ws_valid_rows(packed_route_indices, drb, live, lane)
                    self._ws_load_toks_slab16(toks, packed_route_indices, drb, r_loc, live)
                    prev_drb = drb
                dvalid = prev_v
                gtier0_u = _warp_all_i32((dgt == Int32(0)).to(Int32))
                utier0_u = _warp_all_i32((dut == Int32(0)).to(Int32))
                gscale = cutlass.select_(dgt == Int32(1), Float32(t1_unit), Float32(t0_unit))
                uscale = cutlass.select_(dut == Int32(1), Float32(t1_unit), Float32(t0_unit))
                grs = Int64(0)
                urs = Int64(0)
                if ptid == Int32(0):
                    grs = cutlass.select_(
                        dgt == Int32(1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dgl, dnt, 0),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dgl, dnt, 0),
                    )
                    urs = cutlass.select_(
                        dut == Int32(1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dul, dnt, 1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dul, dnt, 1),
                    )
                self._ws_publish_tile(
                    base, ti, dvalid, drb, dnt, dgt, dut, gscale, uscale, grs, urs,
                    packed_route_indices, live, ptid, dcomb, False,
                )
                ti += Int32(1)
                suh_off = Int64(dcomb) * Int64(k_size) + Int64(chunk * Int32(16))
                gsuh_addr = get_ptr_as_int64(gate_suh, suh_off)
                usuh_addr = get_ptr_as_int64(up_suh, suh_off)
                self._ws_cp_async_raw_slab16(
                    raw_base0, a_src_base, toks[0], Int32(0), r_loc, chunk
                )
                cur_buf = Int32(0)
                s0, s1, s2, s3 = ld_global_nc_v4_u32(gsuh_addr)
                s4, s5, s6, s7 = ld_global_nc_v4_u32(gsuh_addr + Int64(16))

                for p_idx in cutlass.range_constexpr(2):
                    suh_base = gsuh_addr if cutlass.const_expr(p_idx == 0) else usuh_addr
                    ptier0_u = gtier0_u if cutlass.const_expr(p_idx == 0) else utier0_u
                    b = Int32(0)
                    while b < blocks_per_tile:
                        sw_p = (s0, s1, s2, s3, s4, s5, s6, s7)
                        ns0, ns1, ns2, ns3 = s0, s1, s2, s3
                        ns4, ns5, ns6, ns7 = s4, s5, s6, s7
                        if b + Int32(1) < blocks_per_tile:
                            nxt_addr = suh_base + Int64(b + Int32(1)) * Int64(256)
                            ns0, ns1, ns2, ns3 = ld_global_nc_v4_u32(nxt_addr)
                            ns4, ns5, ns6, ns7 = ld_global_nc_v4_u32(nxt_addr + Int64(16))
                        elif cutlass.const_expr(p_idx == 0):
                            ns0, ns1, ns2, ns3 = ld_global_nc_v4_u32(usuh_addr)
                            ns4, ns5, ns6, ns7 = ld_global_nc_v4_u32(usuh_addr + Int64(16))

                        a_slot = blk % Int32(na)
                        _mbar_wait(
                            base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES),
                            ((blk // Int32(na)) & Int32(1)) ^ Int32(1),
                        )
                        a_dst = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
                        for s in cutlass.range_constexpr(self.ws_cur_mb):
                            if cutlass.const_expr(s == 0) or _warp_all_i32(
                                (Int32(16 * s) < dvalid).to(Int32)
                            ) != Int32(0):
                                next_buf_addr = cutlass.select_(
                                    cur_buf == Int32(0), raw_base1, raw_base0
                                )
                                cur_buf_addr = cutlass.select_(
                                    cur_buf == Int32(0), raw_base0, raw_base1
                                )
                                issued_next = Int32(0)
                                if cutlass.const_expr(s + 1 < self.ws_cur_mb):
                                    if _warp_all_i32((Int32(16 * (s + 1)) < dvalid).to(Int32)) != Int32(0):
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[s + 1], b, r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                    elif b + Int32(1) < blocks_per_tile:
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], b + Int32(1), r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                    elif cutlass.const_expr(p_idx == 0):
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], Int32(0), r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                else:
                                    if b + Int32(1) < blocks_per_tile:
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], b + Int32(1), r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                    elif cutlass.const_expr(p_idx == 0):
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], Int32(0), r_loc, chunk
                                        )
                                        issued_next = Int32(1)

                                if issued_next != Int32(0):
                                    cute.arch.cp_async_wait_group(1)
                                else:
                                    cute.arch.cp_async_wait_group(0)
                                cute.arch.sync_warp()
                                self._ws_rot_raw_slab16(
                                    cur_buf_addr, a_dst, Int32(16 * s) + r_loc,
                                    r_loc, chunk, lane, sw_p, ptier0_u,
                                )
                                cute.arch.sync_warp()
                                cur_buf = cur_buf ^ Int32(1)

                        s0, s1, s2, s3 = ns0, ns1, ns2, ns3
                        s4, s5, s6, s7 = ns4, ns5, ns6, ns7
                        _mbar_arrive(base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES))
                        if blk >= Int32(1):
                            for _u in cutlass.range_constexpr(2):
                                if ct < total_tiles:
                                    fill = bc_issued % Int32(nc)
                                    if ptid == Int32(0):
                                        _mbar_wait(
                                            base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                            ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                        )
                                        self._ws_issue_bc_syav(
                                            is_fc1, base, fill, cu, cwrow0, cwstride, crow_bytes, clast
                                        )
                                    bc_issued += Int32(1)
                                    cu += Int32(1)
                                    if cu == c_units:
                                        cu = Int32(0)
                                        if cproj == Int32(0):
                                            cproj = Int32(1)
                                            if ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                        else:
                                            cproj = Int32(0)
                                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                            )
                                            if ct < total_tiles and ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                                clast = self._ws_last_block_a8(
                                                    is_fc1, block_expert_ids, packed_route_indices,
                                                    crb, route_blocks, live,
                                                )
                        blk += Int32(1)
                        b += Int32(1)
                jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                    is_fc1, jd, nclaimed, *claim, *meta
                )

        self._ws_publish_tile(
            base, ti, Int32(-1), Int32(0), Int32(0), Int32(0), Int32(0), Float32(0.0), Float32(0.0),
            Int64(0), Int64(0), packed_route_indices, live, ptid, Int32(0), True,
        )
        if cutlass.const_expr(self.ws_dynamic):
            if ptid == Int32(0):
                done_addr = get_ptr_as_int64(workspace, Int64(1))
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                    _st_relaxed_gpu_u32(counter_addr, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))

    @cute.jit
    def _ws_load_syav_pair(
        self,
        cross,
        row_addr0: Int32,
        row_addr1: Int32,
        t_off: Int32,
        w0_b: Int32,
        w1_b: Int32,
        w2_b: Int32,
    ):
        t0 = row_addr0 + t_off
        a0 = ld_shared_u32(t0 + w0_b)
        b0 = ld_shared_u32(t0 + w1_b)
        c0 = b0
        if cutlass.const_expr(cross is not None):
            if cross:
                c0 = ld_shared_u32(t0 + w2_b)
        t1 = row_addr1 + t_off
        a1 = ld_shared_u32(t1 + w0_b)
        b1 = ld_shared_u32(t1 + w1_b)
        c1 = b1
        if cutlass.const_expr(cross is not None):
            if cross:
                c1 = ld_shared_u32(t1 + w2_b)
        return a0, b0, c0, a1, b1, c1

    @cute.jit
    def _ws_kloop_syav_a8(
        self,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        facc,
        iacc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
    ):
        bits = self.ws_bits[tier_idx]
        kind = FITQ_T2 if cutlass.const_expr(bits == 2) else FITQ_T3
        jj_count = self.ws_cur_jj
        tile_bytes = 32 * bits
        row_bytes = self.ws_n16 * tile_bytes
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)

        w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
        w0_b = w0 * Int32(4)
        w1_b = w1 * Int32(4)
        w2_b = w2 * Int32(4)
        k0, k1 = fitq_syav_lane_keys(lane)
        t_off_base = (cw * Int32(jj_count)) * Int32(tile_bytes)

        zr = [cute.make_rmem_tensor((1,), Float32) for _ in range(2 * active)]
        for i in cutlass.range_constexpr(2 * active):
            zr[i][0] = Float32(0.0)
        s_rows = [cute.make_rmem_tensor((1,), Float32) for _ in range(2 * active)]
        for _b in cutlass.range(k_size // 128, unroll=1):
            a_slot = blk % Int32(na)
            unit0 = step >> Int32(2)
            slot0 = unit0 % Int32(nc)
            slot1 = (unit0 + Int32(1)) % Int32(nc)
            _mbar_wait(
                base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                (unit0 // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                (blk // Int32(na)) & Int32(1),
            )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)

            a0, b0, c0, a1, b1, c1 = self._ws_load_syav_pair(
                cross, bc0, bc0 + Int32(row_bytes), t_off_base, w0_b, w1_b, w2_b
            )
            for ks in cutlass.range_constexpr(4):
                q0 = 2 * ks
                q1 = 2 * ks + 1
                ra0 = (bc0 if cutlass.const_expr(q0 < 4) else bc1) + Int32((q0 % 4) * row_bytes)
                ra1 = (bc0 if cutlass.const_expr(q1 < 4) else bc1) + Int32((q1 % 4) * row_bytes)
                a_regs = []
                for mb in cutlass.range_constexpr(active):
                    row = Int32(16 * mb) + lrow
                    c = Int32(2 * ks) + lchunk
                    pos = (c ^ row) & Int32(7)
                    a_regs.append(
                        ldmatrix_m8n8x4_b16(a_base + row * Int32(128) + pos * Int32(16))
                    )
                for jj in cutlass.range_constexpr(jj_count):
                    x0, x1 = fitq_syav_windows(a0, b0, c0, o0, o1, cross, kind)
                    b0_q0, b1_q0 = fitq_syav_windows_to_s8x4x2(x0, x1, k0, k1)
                    x0, x1 = fitq_syav_windows(a1, b1, c1, o0, o1, cross, kind)
                    b0_q1, b1_q1 = fitq_syav_windows_to_s8x4x2(x0, x1, k0, k1)
                    if cutlass.const_expr(jj + 1 < jj_count):
                        a0, b0, c0, a1, b1, c1 = self._ws_load_syav_pair(
                            cross, ra0, ra1,
                            t_off_base + Int32((jj + 1) * tile_bytes), w0_b, w1_b, w2_b,
                        )
                    else:
                        if cutlass.const_expr(ks == 1):
                            _mbar_arrive(
                                base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES)
                            )
                            _mbar_wait(
                                base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                                ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                            )
                        if cutlass.const_expr(ks < 3):
                            nq0 = 2 * (ks + 1)
                            nq1 = nq0 + 1
                            nra0 = (bc0 if cutlass.const_expr(nq0 < 4) else bc1) + Int32(
                                (nq0 % 4) * row_bytes
                            )
                            nra1 = (bc0 if cutlass.const_expr(nq1 < 4) else bc1) + Int32(
                                (nq1 % 4) * row_bytes
                            )
                            a0, b0, c0, a1, b1, c1 = self._ws_load_syav_pair(
                                cross, nra0, nra1, t_off_base, w0_b, w1_b, w2_b
                            )
                    for mb in cutlass.range_constexpr(active):
                        for h in cutlass.range_constexpr(2):
                            o = ((mb * jj_count + jj) * 2 + h) * 4
                            if cutlass.const_expr(ks == 0):
                                ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                            else:
                                ic0, ic1, ic2, ic3 = (
                                    iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                                )
                            bw0 = b0_q0 if cutlass.const_expr(h == 0) else b1_q0
                            bw1 = b0_q1 if cutlass.const_expr(h == 0) else b1_q1
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                ic0, ic1, ic2, ic3,
                                a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                                bw0, bw1,
                            )
                            iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = d0, d1, d2, d3

            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            meta_base = a_base + Int32(self.ws_cur_a_payload_bytes)
            for mb in cutlass.range_constexpr(active):
                r0 = Int32(16 * mb) + (lane >> Int32(2))
                r1 = r0 + Int32(8)
                su0, ru0 = ld_shared_v2_u32(meta_base + r0 * Int32(8))
                su1, ru1 = ld_shared_v2_u32(meta_base + r1 * Int32(8))
                s_rows[2 * mb][0] = u32_as_f32(su0)
                s_rows[2 * mb + 1][0] = u32_as_f32(su1)
                zr[2 * mb][0] = zr[2 * mb][0] + _s32_bits_to_f32_rn(ru0) * u32_as_f32(su0)
                zr[2 * mb + 1][0] = zr[2 * mb + 1][0] + _s32_bits_to_f32_rn(ru1) * u32_as_f32(su1)
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))

            for mb in cutlass.range_constexpr(active):
                s0 = s_rows[2 * mb][0]
                s1 = s_rows[2 * mb + 1][0]
                for jj in cutlass.range_constexpr(jj_count):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * jj_count + jj) * 2 + h) * 4
                        facc[o][0] = a8_rescale(facc[o][0], iacc[o][0], s0)
                        facc[o + 1][0] = a8_rescale(facc[o + 1][0], iacc[o + 1][0], s0)
                        facc[o + 2][0] = a8_rescale(facc[o + 2][0], iacc[o + 2][0], s1)
                        facc[o + 3][0] = a8_rescale(facc[o + 3][0], iacc[o + 3][0], s1)
            step += Int32(8)
            blk += Int32(1)

        zp = Float32(FITQ_WS_A8_SYAV_ZERO_POINT)
        for mb in cutlass.range_constexpr(active):
            z0 = zr[2 * mb][0] * zp
            z1 = zr[2 * mb + 1][0] * zp
            for jj in cutlass.range_constexpr(jj_count):
                for h in cutlass.range_constexpr(2):
                    o = ((mb * jj_count + jj) * 2 + h) * 4
                    facc[o][0] = facc[o][0] + z0
                    facc[o + 1][0] = facc[o + 1][0] + z0
                    facc[o + 2][0] = facc[o + 2][0] + z1
                    facc[o + 3][0] = facc[o + 3][0] + z1
        return step, blk

    @cute.jit
    def _ws_quad_pack_f16_a8(
        self,
        acc,
        fitq_sc,
        mb: cutlass.Constexpr,
        rh: cutlass.Constexpr,
        b0: Int32,
        b1: Int32,
        jj_base: cutlass.Constexpr = 0,
    ):
        jj_count = self.ws_cur_jj
        w = []
        for jj_loc in cutlass.range_constexpr(2):
            jj = jj_base + jj_loc
            for h in cutlass.range_constexpr(2):
                o = ((mb * jj_count + jj) * 2 + h) * 4 + 2 * rh
                sc0, sc1 = fitq_sc[2 * jj + h]
                w.append(Int32(pack_f32x2_to_f16x2(acc[o][0] * sc0, acc[o + 1][0] * sc1)))
        t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[0], w[2]), offset=2)
        t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[1], w[3]), offset=2)
        w[2] = cutlass.select_(b1 != Int32(0), w[2], t0)
        w[3] = cutlass.select_(b1 != Int32(0), w[3], t1)
        w[0] = cutlass.select_(b1 != Int32(0), t0, w[0])
        w[1] = cutlass.select_(b1 != Int32(0), t1, w[1])
        t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[0], w[1]), offset=1)
        t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[2], w[3]), offset=1)
        w[1] = cutlass.select_(b0 != Int32(0), w[1], t0)
        w[3] = cutlass.select_(b0 != Int32(0), w[3], t1)
        w[0] = cutlass.select_(b0 != Int32(0), t0, w[0])
        w[2] = cutlass.select_(b0 != Int32(0), t1, w[2])
        return Uint32(w[0]), Uint32(w[1]), Uint32(w[2]), Uint32(w[3])

    @cute.jit
    def _ws_store_gate_s10_a8(self, acc, tid: Int32, base: Int32, valid: Int32):
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        jj_count = self.ws_cur_jj
        n_grps_warp = jj_count // 2
        grps_per_row = self.ws_n // 32
        lo_base = base + Int32(self.ws_gate_lo_off)
        sc_base_s = base + Int32(self.ws_gate_sc_off)

        for mb in cutlass.range_constexpr(self.ws_cur_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                    for g_sub in cutlass.range_constexpr(n_grps_warp):
                        grp_col = (
                            cw * Int32(n_grps_warp) + Int32(g_sub)
                            if cutlass.const_expr(n_grps_warp > 1)
                            else cw
                        )
                        hi_base = (
                            base + Int32(self.ws_gate_hi_off) + grp_col * Int32(32) + Int32(8) * q
                        )
                        x = []
                        for jj_loc in cutlass.range_constexpr(2):
                            jj = 2 * g_sub + jj_loc
                            for h in cutlass.range_constexpr(2):
                                o = ((mb * jj_count + jj) * 2 + h) * 4 + 2 * rh
                                x.append(acc[o][0])
                                x.append(acc[o + 1][0])
                        amax = Float32(0.0)
                        for e in cutlass.range_constexpr(8):
                            amax = _fmax_abs_f32(amax, x[e])
                        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                        sc_u16, sc_f32 = _f32_to_bf16_ceil(amax * Float32(_INV_511))
                        inv = _rcp_approx_div_f32(Float32(0.999996), sc_f32)
                        p0, lo0 = _f32x4_to_s10x4(x[0], x[1], x[2], x[3], inv)
                        p1, lo1 = _f32x4_to_s10x4(x[4], x[5], x[6], x[7], inv)
                        send1 = cutlass.select_(b1 != Int32(0), p0, p1)
                        recv1 = cute.arch.shuffle_sync_bfly(send1, offset=2)
                        u0 = cutlass.select_(b1 != Int32(0), recv1, p0)
                        u1 = cutlass.select_(b1 != Int32(0), p1, recv1)
                        even_half = prmt_b32(u0, u1, 0x5410)
                        odd_half = prmt_b32(u0, u1, 0x7632)
                        send2 = cutlass.select_(b0 != Int32(0), even_half, odd_half)
                        recv2 = cute.arch.shuffle_sync_bfly(send2, offset=1)
                        pa = cutlass.select_(b0 != Int32(0), recv2, even_half)
                        pb = cutlass.select_(b0 != Int32(0), odd_half, recv2)
                        hi0 = prmt_b32(pa, pb, 0x5410)
                        hi1 = prmt_b32(pa, pb, 0x7632)
                        qsh = Uint32(q * Int32(4))
                        lo0_w = lo0 << qsh
                        lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=1)
                        lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=2)
                        lo1_w = lo1 << qsh
                        lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=1)
                        lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=2)
                        if row < valid:
                            st_shared_v2_u32_a8(hi_base + row * Int32(self.ws_n), hi0, hi1)
                            if q == Int32(0):
                                g_idx = row * Int32(grps_per_row) + grp_col
                                st_shared_v2_u32_a8(lo_base + g_idx * Int32(8), lo0_w, lo1_w)
                                _st_shared_u16(sc_base_s + g_idx * Int32(2), sc_u16)

    @cute.jit
    def _ws_act_store_s10_a8(
        self,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        gscale: Float32,
        gate_row_scales: Int64,
        scale: Float32,
        row_scales: Int64,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace: cute.Tensor,
    ):
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        row_in_8 = lane >> Int32(2)

        if cutlass.const_expr(self.ws_n == 512):
            half_idx = cw >> Int32(1)
            w_in_half = cw & Int32(1)
            sub_rows = 2
            n_subs = 4
        elif cutlass.const_expr(self.ws_n == 256):
            half_idx = cw >> Int32(2)
            w_in_half = cw & Int32(3)
            sub_rows = 4
            n_subs = 2
        else:
            half_idx = Int32(0)
            w_in_half = cw & Int32(3)
            sub_rows = 4
            n_subs = 2
        grps_per_row = self.ws_n // 32
        gate_grp = half_idx * Int32(4) + (lane >> Int32(3))
        gate_lo_sub = (lane >> Int32(2)) & Int32(1)
        gate_lo_sh = Uint32((lane & Int32(3)) * Int32(8))

        act_col0 = nt * Int32(self.ws_n) + half_idx * Int32(128) + lane * Int32(4)
        act_kb = nt * Int32(self.ws_n // 128) + half_idx
        isz_i64 = Int64(self.intermediate_size)
        rot_row = Int64(3 * self.intermediate_size)
        expert = ld_shared_i32_relaxed(hdr + Int32(28))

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

        act_base_ptr = get_ptr_as_int64(c_out, Int64(0))
        act_col0_i64 = Int64(act_col0)
        act_meta_off = isz_i64 + Int64(act_kb) * Int64(8)
        topk_weights_base = get_ptr_as_int64(topk_weights, Int64(0))
        tok_exp_base = get_ptr_as_int64(workspace, Int64(0)) + Int64(self.ws_tok_exp_off)

        up_tmp = base + Int32(self.ws_fc2_meta_off)
        up_st_col = cw * Int32(16 * self.ws_cur_jj) + Int32(8) * q
        up_st_base = up_tmp + up_st_col * Int32(2)
        up_row_bytes = self.ws_n * 2
        up_ld_addr = up_tmp + w_in_half * Int32(up_row_bytes) + half_idx * Int32(256) + lane * Int32(8)

        gate_hi_col = half_idx * Int32(128) + lane * Int32(4)
        gate_hi_base = base + Int32(self.ws_gate_hi_off) + gate_hi_col
        gate_lo_base = base + Int32(self.ws_gate_lo_off)
        gate_sc_base = base + Int32(self.ws_gate_sc_off)

        grs01, grs23 = ld_global_nc_v2_u32(gate_row_scales + Int64(gate_hi_col) * Int64(2))
        gs0, gs1 = f16x2_to_f32x2(grs01)
        gs2, gs3 = f16x2_to_f32x2(grs23)
        gs0 = gs0 * gscale
        gs1 = gs1 * gscale
        gs2 = gs2 * gscale
        gs3 = gs3 * gscale

        fitq_sc = []
        sc_col = cw * Int32(16 * self.ws_cur_jj) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(2 * self.ws_cur_jj):
            rs0, rs1 = f16x2_to_f32x2(
                ld_global_nc_u32(row_scales + (sc_col + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )
            fitq_sc.append((rs0 * scale, rs1 * scale))

        for mb in cutlass.range_constexpr(self.ws_cur_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    w0, w1, w2, w3 = self._ws_quad_pack_f16_a8(acc, fitq_sc, mb, rh, b0, b1, 0)
                    w4 = Uint32(0)
                    w5 = Uint32(0)
                    w6 = Uint32(0)
                    w7 = Uint32(0)
                    if cutlass.const_expr(self.ws_n == 512):
                        w4, w5, w6, w7 = self._ws_quad_pack_f16_a8(acc, fitq_sc, mb, rh, b0, b1, 2)
                    sub = Int32(0)
                    while sub < Int32(n_subs):
                        slab_base = Int32(16 * mb + 8 * rh) + sub * Int32(sub_rows)
                        if _warp_all_i32((slab_base < valid).to(Int32)) != Int32(0):
                            sub_lo = sub * Int32(sub_rows)
                            if row_in_8 >= sub_lo and row_in_8 < sub_lo + Int32(sub_rows):
                                row_st = up_st_base + (row_in_8 - sub_lo) * Int32(up_row_bytes)
                                st_shared_v4_u32(row_st, w0, w1, w2, w3)
                                if cutlass.const_expr(self.ws_n == 512):
                                    st_shared_v4_u32(row_st + Int32(64), w4, w5, w6, w7)
                            if cutlass.const_expr(self.ws_consumer_threads == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                            r_full = slab_base + w_in_half
                            if _warp_all_i32((r_full < valid).to(Int32)) != Int32(0):
                                route = ld_shared_i32_relaxed(
                                    hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_full * Int32(4)
                                )
                                if _warp_all_i32((route >= Int32(0)).to(Int32)) != Int32(0):
                                    g_hi = ld_shared_u32(
                                        gate_hi_base + r_full * Int32(self.ws_n)
                                    )
                                    g_idx = r_full * Int32(grps_per_row) + gate_grp
                                    g_lo_w = ld_shared_u32(
                                        gate_lo_base + g_idx * Int32(8) + gate_lo_sub * Int32(4)
                                    )
                                    g_sc = _ld_shared_bf16_as_f32(gate_sc_base + g_idx * Int32(2))
                                    g_lo8 = (g_lo_w >> gate_lo_sh) & Uint32(0xFF)
                                    g0, g1, g2, g3 = _s10x4_scaled_to_f32x4(g_hi, g_lo8, g_sc)
                                    g0 = g0 * gs0
                                    g1 = g1 * gs1
                                    g2 = g2 * gs2
                                    g3 = g3 * gs3
                                    up01, up23 = ld_shared_v2_u32(up_ld_addr)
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
                                        a0 = (
                                            beta
                                            * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig0)
                                            * linear_beta
                                            * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd0
                                        )
                                        a1 = (
                                            beta
                                            * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig1)
                                            * linear_beta
                                            * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd1
                                        )
                                        a2 = (
                                            beta
                                            * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig2)
                                            * linear_beta
                                            * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd2
                                        )
                                        a3 = (
                                            beta
                                            * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig3)
                                            * linear_beta
                                            * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd3
                                        )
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
                                        a0 = g0_act * iu0 * sd0
                                        a1 = g1_act * iu1 * sd1
                                        a2 = g2_act * iu2 * sd2
                                        a3 = g3_act * iu3 * sd3
                                    ho0, ho1, ho2, ho3 = _had128_quad_unscaled_branchless(
                                        a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                                    )
                                    row_base = act_base_ptr + Int64(route) * Int64(
                                        (self.intermediate_size + self.intermediate_size // 16 + 15) & ~15
                                    )
                                    self._quantize_and_store_a8_warp(
                                        ho0, ho1, ho2, ho3, lane, odd, src_lane,
                                        row_base + act_col0_i64,
                                        row_base + act_meta_off,
                                        route,
                                        topk_weights_base,
                                        tok_exp_base,
                                        self.ws_stream_store,
                                    )
                            if cutlass.const_expr(self.ws_consumer_threads == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                        sub += Int32(1)

    @cute.jit
    def _ws_consumer_a8(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        base: Int32,
        tid: Int32,
        cta: Int32,
        grid: Int32,
        active_m: Int32,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace: cute.Tensor,
        accum_shift: Int32,
    ):
        n_acc = self.ws_cur_mb * self.ws_cur_jj * 2 * 4
        iacc = [cute.make_rmem_tensor((1,), Uint32) for _ in range(n_acc)]
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
        valid_rbs = Int32(0)
        if cutlass.const_expr((not is_fc1) and self.ws_fc2_in_kernel_finalize):
            valid_rbs = ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off + 8))
        ws_base = get_ptr_as_int64(workspace, Int64(0))
        slice_done_base = ws_base + Int64(self.WS_SLICE_DONE_OFF)
        fin_cursor_base = ws_base + Int64(self.WS_FIN_CURSOR_OFF)
        fin_done_base = ws_base + Int64(self.WS_FIN_DONE_OFF)
        slot_epoch_base = ws_base + Int64(self.WS_SLOT_EPOCH_OFF)
        slot_ready_base = ws_base + Int64(self.WS_SLOT_READY_OFF)
        tok_exp_base = ws_base + Int64(self.ws_tok_exp_off)
        cons_done_addr = ws_base + Int64(8)
        expected_slice_tiles = valid_rbs * Int32(self.ws_fc2_slice_nt)
        step = Int32(0)
        blk = Int32(0)
        ti = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            slot = ti % Int32(_TILE_STAGES)
            _mbar_wait(
                base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES),
                (ti // Int32(_TILE_STAGES)) & Int32(1),
            )
            hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_cur_tile_slot)
            valid = ld_shared_i32_relaxed(hdr)
            if valid < Int32(0):
                done = Int32(1)
            else:
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_cur_mb):
                    occupied = Int32(self.ws_cur_mb)

                if cutlass.const_expr(is_fc1):
                    gtier = ld_shared_i32_relaxed(hdr + Int32(12))
                    for i in cutlass.range_constexpr(n_acc):
                        acc[i][0] = Float32(0.0)
                    for active in cutlass.range_constexpr(1, self.ws_cur_mb + 1):
                        if occupied == Int32(active):
                            if gtier == Int32(0):
                                step, blk = self._ws_kloop_syav_a8(
                                    0, active, k_size, acc, iacc, base, tid, step, blk
                                )
                            else:
                                step, blk = self._ws_kloop_syav_a8(
                                    1, active, k_size, acc, iacc, base, tid, step, blk
                                )
                    valid = ld_shared_i32_relaxed(hdr)
                    self._ws_store_gate_s10_a8(acc, tid, base, valid)
                    if cutlass.const_expr(self.ws_consumer_threads == 256):
                        _consumer_bar_sync()
                    else:
                        _consumer_bar_sync_128()

                    utier = ld_shared_i32_relaxed(hdr + Int32(32))
                    for i in cutlass.range_constexpr(n_acc):
                        acc[i][0] = Float32(0.0)
                    for active in cutlass.range_constexpr(1, self.ws_cur_mb + 1):
                        if occupied == Int32(active):
                            if utier == Int32(0):
                                step, blk = self._ws_kloop_syav_a8(
                                    0, active, k_size, acc, iacc, base, tid, step, blk
                                )
                            else:
                                step, blk = self._ws_kloop_syav_a8(
                                    1, active, k_size, acc, iacc, base, tid, step, blk
                                )
                    valid = ld_shared_i32_relaxed(hdr)
                    nt = ld_shared_i32_relaxed(hdr + Int32(8))
                    gscale = ld_shared_f32(hdr + Int32(16))
                    lo_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                    hi_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                    grs = lo_grs | (hi_grs << Int64(32))
                    uscale = ld_shared_f32(hdr + Int32(36))
                    lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                    hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                    urs = lo_urs | (hi_urs << Int64(32))
                    self._ws_act_store_s10_a8(
                        acc, tid, base, hdr, nt, valid, gscale, grs, uscale, urs,
                        c_out, intermediate_rotations, topk_weights, workspace,
                    )
                else:
                    dtier = ld_shared_i32_relaxed(hdr + Int32(12))
                    for i in cutlass.range_constexpr(n_acc):
                        acc[i][0] = Float32(0.0)
                    for active in cutlass.range_constexpr(1, self.ws_cur_mb + 1):
                        if occupied == Int32(active):
                            if dtier == Int32(0):
                                step, blk = self._ws_kloop_syav_a8(
                                    0, active, k_size, acc, iacc, base, tid, step, blk
                                )
                            else:
                                step, blk = self._ws_kloop_syav_a8(
                                    1, active, k_size, acc, iacc, base, tid, step, blk
                                )
                    valid = ld_shared_i32_relaxed(hdr)
                    nt = ld_shared_i32_relaxed(hdr + Int32(8))
                    dscale = ld_shared_f32(hdr + Int32(16))
                    lo_drs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                    hi_drs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                    drs = lo_drs | (hi_drs << Int64(32))
                    if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
                        slice_id = nt // Int32(self.ws_fc2_slice_nt)
                        ring_slot = slice_id % Int32(self.ws_fc2_ring_slots)
                        need_epoch = slice_id // Int32(self.ws_fc2_ring_slots)
                        if need_epoch > Int32(0):
                            self._ws_wait_and_help_slot_a8(
                                n_total, ring_slot, need_epoch, tid, base, active_m, c_out, workspace,
                                accum_shift,
                            )
                    self._ws_store_fc2_direct_a8(
                        n_total, acc, tid, base, hdr, nt, valid, dscale, drs,
                        down_svh, topk_weights, workspace, accum_shift,
                    )
                    if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
                        if cutlass.const_expr(self.ws_consumer_threads == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()
                        if tid == Int32(0):
                            prev = _atom_add_acq_rel_gpu(
                                slice_done_base + Int64(slice_id) * Int64(4), Int32(1)
                            )
                            is_last = (prev == expected_slice_tiles - Int32(1)).to(Int32)
                            if is_last != Int32(0):
                                _st_release_gpu_u32(
                                    slot_ready_base + Int64(ring_slot) * Int64(4),
                                    Uint32(need_epoch + Int32(1)),
                                )
                            st_shared_i32(base + Int32(self.ws_cons_flag_off), is_last)
                        if cutlass.const_expr(self.ws_consumer_threads == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()
                        is_last_r = ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off))
                        if cutlass.const_expr(self.ws_consumer_threads == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()
                        if is_last_r != Int32(0):
                            self._ws_help_finalize_slice_a8(
                                n_total, slice_id, ring_slot, need_epoch, tid, base, active_m,
                                c_out, workspace, accum_shift,
                            )
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)

        if cutlass.const_expr((not is_fc1) and self.ws_fc2_in_kernel_finalize):
            if valid_rbs == Int32(0):
                self._ws_zero_output_a8(n_total, tid, cta, grid, active_m, c_out)
            else:
                for rs_idx in cutlass.range_constexpr(self.ws_fc2_ring_slots):
                    n_for_slot = (
                        self.ws_fc2_n_slices - rs_idx + self.ws_fc2_ring_slots - 1
                    ) // self.ws_fc2_ring_slots
                    self._ws_wait_and_help_slot_a8(
                        n_total, Int32(rs_idx), Int32(n_for_slot), tid, base, active_m, c_out,
                        workspace, accum_shift,
                    )
            if cutlass.const_expr(self.ws_consumer_threads == 256):
                _consumer_bar_sync()
            else:
                _consumer_bar_sync_128()
            if tid == Int32(0):
                cd = _atom_add_acq_rel_gpu(cons_done_addr, Int32(1))
                st_shared_i32(
                    base + Int32(self.ws_cons_flag_off),
                    (cd == grid - Int32(1)).to(Int32),
                )
            if cutlass.const_expr(self.ws_consumer_threads == 256):
                _consumer_bar_sync()
            else:
                _consumer_bar_sync_128()
            if ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off)) != Int32(0):
                i_tok = tid
                while i_tok < active_m:
                    _st_global_s32(tok_exp_base + Int64(i_tok) * Int64(4), Int32(0))
                    i_tok += Int32(self.ws_consumer_threads)
                if tid < Int32(self.ws_fc2_n_slices):
                    _st_global_s32(slice_done_base + Int64(tid) * Int64(4), Int32(0))
                    _st_global_s32(fin_cursor_base + Int64(tid) * Int64(4), Int32(0))
                    _st_global_s32(fin_done_base + Int64(tid) * Int64(4), Int32(0))
                if tid < Int32(self.ws_fc2_ring_slots):
                    _st_global_s32(slot_epoch_base + Int64(tid) * Int64(4), Int32(0))
                    _st_global_s32(slot_ready_base + Int64(tid) * Int64(4), Int32(0))
                if tid == Int32(0):
                    _st_global_s32(cons_done_addr, Int32(0))
