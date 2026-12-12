"""SM121 (GB10) FITQ SyAv (t2/t3) warp-specialized A16 routed-MoE prefill kernel.

Extends ``W4A16MixedTrellisWSKernel`` strictly for SM121 FITQ SyAv A16 so all
SM120 and all non-SyAv (``t4``/``t6``/MCG/MUL1) cubins stay 100% byte-identical.

Key SM121 SyAv A16 specializations (100% bitwise equal to ``#619`` oracle):
1. Single-pass ``32x512`` fused FC1+Act+H128 (``ws_fc1_wide512``) when
   ``intermediate_size % 512 == 0``: halves ``x`` loads, H128 input rotations,
   ``ldmatrix`` A traffic, and live ``a_regs`` (16 -> 8), skips empty second
   sub-blocks on ``block == 64`` tails, uses 2-reg warp-sharded ZP (only 1 ZP
   MMA per 32 HMMAs, zero producer stalls, 1 consumer sync/tile), and runs
   half-step interleaved ``_fitq_syav_win_to_half2x2`` with ``a_stages = 3``.
2. L2-resident sliced in-kernel exact bitwise ``ws_fc2 + topk_sum``: slices FC2
   into L2-fitting ``nt_group * tile_fc2`` column groups (``8.4 MB`` at
   ``m=256/1024``, ``16.8 MB`` at ``m=4096``), keeps FP16 ``fc2_slice`` hot in
   GB10's 24 MiB L2, and runs exact ``r = 0..top_k-1`` FP32 ``H128 * svh * wt``
   cooperative finalization directly to ``output`` with ``Int64`` pool-scaled
   offsets and zero extra DRAM allocations.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32, dsl_user_op

from b12x._lib.intrinsics import (
    cp_async4_shared_global_pred,
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2,
    f16_mma_m16n8k16_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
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
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v2_u32_l2hint,
    st_global_v4_u32,
    st_global_v4_u32_l2hint,
    st_shared_f32,
    st_shared_i32,
    st_shared_v4_u32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.gemm.trellis_linear._fitq import (
    FITQ_SYAV_ZERO_POINT,
    FITQ_T2,
    FITQ_T3,
    fitq_syav_lane_keys,
    fitq_syav_lane_layout,
    fitq_syav_windows,
)
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)

from .fitq_ws_a8 import _st_global_v4_f32_l2hint
from .kernel import (
    _SQG_XOR_CHEB_T12_LUT_ENTRIES,
    _lane_bit_sign_f32,
    _ld_global_nc_i32_pred,
    _ld_global_nc_v2_u32_evict_first_pred_barrier,
    _ld_global_nc_v2_u32_pred,
    _pack_f32x2_to_bf16x2_exact,
    _vote_ballot_u32,
)
from .mixed_trellis_k4 import (
    _cp_async4_pred_l2hint,
    _ld_global_acquire_gpu_i32,
    _nanosleep,
)
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _CLAIM_SLOTS,
    _CONSUMER_REGS,
    _MAX_BC_STAGES,
    _PRODUCER_REGS,
    _PRODUCER_THREADS,
    _PRODUCER_WARPS,
    _TILE_HEADER_WORDS,
    _TILE_STAGES,
    W4A16MixedTrellisWSKernel,
    _atom_add_acq_rel_gpu,
    _atom_add_relaxed_gpu,
    _consumer_bar_sync,
    _consumer_bar_sync_128,
    _consumer_bar_sync_192,
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _fitq_syav_win_to_half2x2,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait,
    _producer_bar_sync,
    _st_relaxed_gpu_u32,
)

# Workspace offsets for sliced FC2 (ws_fc1 uses words 0..1; slice counters use 8..55).
_WS_FC2_CLAIM_OFF = 8
_WS_FC2_GEMM_DONE_OFF = 24
_WS_FC2_FIN_DONE_OFF = 40
_WS_FC2_MAX_SLICES = 16


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class W4A16MixedTrellisSyAvWSKernel(W4A16MixedTrellisWSKernel):
    """SM121 FITQ SyAv (t2/t3) WS A16 kernel with wide512 FC1 & L2-sliced FC2+topk."""

    SYAV_WS_A16_VERSION = 3
    WS_SYAV_ZSMEM = True

    def __init__(
        self,
        *,
        driver,
        tier0,
        tier1,
        max_shared_mem: int,
        descriptor_bits: int = 9,
        input_format: str = "bf16",
        ws_tile_n: tuple[int, int] | None = None,
        input_stages: int | None = None,
        dynamic_tiles: bool = False,
        activations: str = "a16",
        compact_weights: bool = False,
        prerotate: bool | None = None,
        row_addresses: bool = False,
        fc2_dtype: str = "fp16",
        full_rotation_output_dtype: str = "bf16",
        broadcast_svh: bool = False,
    ):
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            max_shared_mem=max_shared_mem,
            descriptor_bits=descriptor_bits,
            input_format=input_format,
            ws_tile_n=ws_tile_n,
            input_stages=input_stages,
            dynamic_tiles=dynamic_tiles,
            activations=activations,
            compact_weights=compact_weights,
            prerotate=prerotate,
            row_addresses=row_addresses,
            fc2_dtype=fc2_dtype,
        )
        if not (self.ws_syav and not self.ws_a8):
            raise ValueError("W4A16MixedTrellisSyAvWSKernel requires FITQ SyAv A16")

        self.full_rotation_output_dtype = str(full_rotation_output_dtype)
        self.full_rotation_output_bf16 = self.full_rotation_output_dtype == "bf16"
        self.broadcast_svh = bool(broadcast_svh)
        self.ws_cur_m = self.ws_m
        self.ws_cur_mb = self.ws_mb
        self.ws_cur_sub_blocks = 1
        self.ws_cur_tile_slot = self.ws_tile_slot
        self.ws_cur_zsmem_bank = self.ws_zsmem_bank

        # --- Weapon 1: 32x512 single-pass fused FC1+Act+H128 (block == 64) ---
        # At block == 32 (m=256), 32x256 has 2x finer 48-SM tile balance & deeper bc_stages.
        self.ws_fc1_wide512 = False
        self._ws_layout_fc1_wide512 = None
        wide_eligible = bool(
            self.ws_fused_fc1_act
            and self.ws_bidir_claim
            and not self.ws_prerotate
            and not self.ws_wire
            and not self.compact_weights
            and not self.row_addresses
            and int(self.intermediate_size) % 512 == 0
            and int(self.ws_tiles[0]) == 256
            and int(self.ws_m) == 64
        )
        if wide_eligible:
            w_a_slot = 32 * 256
            w_bc_slot = 4 * 32 * 32 * self.ws_max_bits
            w_tile_slot = 4 * (_TILE_HEADER_WORDS + 32)
            w_zsmem_bank = 2 * 2 * 16 * 4  # 256 B
            w_zsmem_bytes = 2 * w_zsmem_bank
            w_gate_bytes = 32 * 512 * 2
            w_up_tmp_bytes = 4 * 512 * 2
            w_fixed = (
                w_gate_bytes
                + w_up_tmp_bytes
                + w_zsmem_bytes
                + _TILE_STAGES * (w_tile_slot + 2 * _BARRIER_BYTES)
                + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            )
            w_budget = int(max_shared_mem) - 1024 - w_fixed
            wa_stages, wbc_stages = 0, 0
            for cand_a in (3, 2):
                rest = w_budget - cand_a * (w_a_slot + 3 * _BARRIER_BYTES)
                cand_bc = (
                    min(_MAX_BC_STAGES, rest // (w_bc_slot + 2 * _BARRIER_BYTES))
                    if rest > 0
                    else 0
                )
                if cand_bc >= 3 or (cand_a == 2 and cand_bc >= 2):
                    wa_stages, wbc_stages = cand_a, cand_bc
                    break
            if wbc_stages >= 2:
                a_off = 0
                bc_off = a_off + wa_stages * w_a_slot
                gate_off = bc_off + wbc_stages * w_bc_slot
                up_tmp_off = gate_off + w_gate_bytes
                zsmem_off = up_tmp_off + w_up_tmp_bytes
                tile_off = zsmem_off + w_zsmem_bytes
                bar = tile_off + _TILE_STAGES * w_tile_slot
                bar_a_raw = bar
                bar_a_full = bar_a_raw + wa_stages * _BARRIER_BYTES
                bar_a_empty = bar_a_full + wa_stages * _BARRIER_BYTES
                bar_bc_full = bar_a_empty + wa_stages * _BARRIER_BYTES
                bar_bc_empty = bar_bc_full + wbc_stages * _BARRIER_BYTES
                bar_t_full = bar_bc_empty + wbc_stages * _BARRIER_BYTES
                bar_t_empty = bar_t_full + _TILE_STAGES * _BARRIER_BYTES
                claim_off = bar_t_empty + _TILE_STAGES * _BARRIER_BYTES
                smem_bytes = claim_off + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
                if smem_bytes + 1024 <= int(max_shared_mem):
                    check_mbarriers_clear_of_data(
                        "FITQ SyAv WS A16 wide512",
                        [("all", bar, claim_off)],
                        [("rings + staging + tiles", 0, bar), ("claim slots", claim_off, smem_bytes)],
                        total=smem_bytes,
                    )
                    self.ws_fc1_wide512 = True
                    self._ws_layout_fc1_wide512 = {
                        "a_slot": w_a_slot,
                        "bc_slot": w_bc_slot,
                        "tile_slot": w_tile_slot,
                        "zsmem_bank": w_zsmem_bank,
                        "a_stages": wa_stages,
                        "bc_stages": wbc_stages,
                        "a_off": a_off,
                        "bc_off": bc_off,
                        "s_off": bc_off + wbc_stages * w_bc_slot,
                        "gate_off": gate_off,
                        "up_tmp_off": up_tmp_off,
                        "zsmem_off": zsmem_off,
                        "tile_off": tile_off,
                        "bar_a_raw": bar_a_raw,
                        "bar_a_full": bar_a_full,
                        "bar_a_empty": bar_a_empty,
                        "bar_bc_full": bar_bc_full,
                        "bar_bc_empty": bar_bc_empty,
                        "bar_t_full": bar_t_full,
                        "bar_t_empty": bar_t_empty,
                        "claim_off": claim_off,
                        "smem_bytes": smem_bytes,
                        "shared_words": (smem_bytes + 3) // 4,
                    }

        # --- Weapon 2: L2-resident sliced in-kernel exact bitwise FC2 + topk_sum ---
        # Activate ONLY when full fc2 overflows L2 (> 10 MiB) AND activated + one
        # fc2 slice fit together inside 20 MiB L2 (e.g. m=1024: 8.4 + 8.4 = 16.8 MB).
        # At m=256 (8.4 MB), non-sliced ws_fc2 + 1-warp/4-warp PDL topk_sum is already
        # L2-hot; at m=4096 (33.5 MB activated), slicing re-reads activated 8x.
        tile_fc2 = int(self.ws_tiles[1])
        hidden = int(self.hidden_size)
        inter = int(self.intermediate_size)
        cap_routes = int(driver.size_m) * int(self.top_k)
        fc2_n_tiles = hidden // tile_fc2 if (tile_fc2 > 0 and hidden % tile_fc2 == 0) else 0
        slice_bytes_per_nt = cap_routes * tile_fc2 * 2
        total_fc2_bytes = cap_routes * hidden * 2
        act_bytes = cap_routes * inter * 2

        self.ws_fc2_in_kernel_finalize = False
        self.ws_fc2_nt_group = fc2_n_tiles
        self.ws_fc2_n_slices = 1
        self.ws_fc2_slice_cols = hidden
        self.ws_fc2_evict_act = False

        if (
            self.ws_dynamic
            and not self.row_addresses
            and not self.compact_weights
            and int(self.top_k) <= 16
            and tile_fc2 in (128, 256)
            and hidden % tile_fc2 == 0
            and 1 <= fc2_n_tiles <= _WS_FC2_MAX_SLICES
            and total_fc2_bytes > 10 * 1024 * 1024
            and act_bytes + slice_bytes_per_nt <= 20 * 1024 * 1024
        ):
            avail = max(slice_bytes_per_nt, 20 * 1024 * 1024 - act_bytes)
            max_nt = max(1, min(fc2_n_tiles, avail // max(1, slice_bytes_per_nt)))
            nt_group = max_nt
            while fc2_n_tiles % nt_group != 0:
                nt_group -= 1
            n_slices = fc2_n_tiles // nt_group
            if 1 <= n_slices <= _WS_FC2_MAX_SLICES and (act_bytes + nt_group * slice_bytes_per_nt <= 20 * 1024 * 1024):
                self.ws_fc2_in_kernel_finalize = True
                self.ws_fc2_nt_group = nt_group
                self.ws_fc2_n_slices = n_slices
                self.ws_fc2_slice_cols = nt_group * tile_fc2
                self.ws_fc2_evict_act = False

        # --- Weapon 3: 32x512 non-sliced FC2 for large M (e.g. m=4096) ---
        # Halves activated loads & ldmatrix (4 tiles of 512 instead of 8 tiles of 256),
        # with deep a=4, bc=7 (K2) / 5 (K3) rings and streaming evict_first stores.
        self.ws_fc2_wide512 = False
        self._ws_layout_fc2_wide512 = None
        if (
            not self.ws_fc2_in_kernel_finalize
            and self.ws_bidir_claim
            and not self.compact_weights
            and not self.row_addresses
            and int(self.ws_m) == 64
            and int(driver.size_m) >= 2048
            and hidden % 512 == 0
            and tile_fc2 == 256
        ):
            w_a_slot = 32 * 256
            w_bc_slot = 4 * 32 * 32 * self.ws_max_bits
            w_tile_slot = 4 * (_TILE_HEADER_WORDS + 32)
            w_zsmem_bank = 2 * 2 * 16 * 4
            w_zsmem_bytes = 2 * w_zsmem_bank
            w_fixed = (
                w_zsmem_bytes
                + _TILE_STAGES * (w_tile_slot + 2 * _BARRIER_BYTES)
                + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            )
            w_budget = int(max_shared_mem) - 1024 - w_fixed
            wa2, wbc2 = 0, 0
            for cand_a in (4, 3, 2):
                rest = w_budget - cand_a * (w_a_slot + 3 * _BARRIER_BYTES)
                cand_bc = (
                    min(_MAX_BC_STAGES, rest // (w_bc_slot + 2 * _BARRIER_BYTES))
                    if rest > 0
                    else 0
                )
                if cand_bc >= 4 or (cand_a == 2 and cand_bc >= 2):
                    wa2, wbc2 = cand_a, cand_bc
                    break
            if wbc2 >= 2:
                a_off = 0
                bc_off = a_off + wa2 * w_a_slot
                zsmem_off = bc_off + wbc2 * w_bc_slot
                tile_off = zsmem_off + w_zsmem_bytes
                bar = tile_off + _TILE_STAGES * w_tile_slot
                bar_a_raw = bar
                bar_a_full = bar_a_raw + wa2 * _BARRIER_BYTES
                bar_a_empty = bar_a_full + wa2 * _BARRIER_BYTES
                bar_bc_full = bar_a_empty + wa2 * _BARRIER_BYTES
                bar_bc_empty = bar_bc_full + wbc2 * _BARRIER_BYTES
                bar_t_full = bar_bc_empty + wbc2 * _BARRIER_BYTES
                bar_t_empty = bar_t_full + _TILE_STAGES * _BARRIER_BYTES
                claim_off = bar_t_empty + _TILE_STAGES * _BARRIER_BYTES
                smem_bytes = claim_off + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
                if smem_bytes + 1024 <= int(max_shared_mem):
                    check_mbarriers_clear_of_data(
                        "FITQ SyAv WS A16 fc2 wide512",
                        [("all", bar, claim_off)],
                        [("rings + tiles", 0, bar), ("claim slots", claim_off, smem_bytes)],
                        total=smem_bytes,
                    )
                    self.ws_fc2_wide512 = True
                    self._ws_layout_fc2_wide512 = {
                        "a_slot": w_a_slot,
                        "bc_slot": w_bc_slot,
                        "tile_slot": w_tile_slot,
                        "zsmem_bank": w_zsmem_bank,
                        "a_stages": wa2,
                        "bc_stages": wbc2,
                        "a_off": a_off,
                        "bc_off": bc_off,
                        "s_off": zsmem_off,
                        "gate_off": zsmem_off,
                        "up_tmp_off": zsmem_off,
                        "zsmem_off": zsmem_off,
                        "tile_off": tile_off,
                        "bar_a_raw": bar_a_raw,
                        "bar_a_full": bar_a_full,
                        "bar_a_empty": bar_a_empty,
                        "bar_bc_full": bar_bc_full,
                        "bar_bc_empty": bar_bc_empty,
                        "bar_t_full": bar_t_full,
                        "bar_t_empty": bar_t_empty,
                        "claim_off": claim_off,
                        "smem_bytes": smem_bytes,
                        "shared_words": (smem_bytes + 3) // 4,
                    }

        self._ws_set_phase(True)
        max_smem = self._ws_max_smem_bytes
        if self._ws_layout_fc1_wide512 is not None:
            max_smem = max(max_smem, self._ws_layout_fc1_wide512["smem_bytes"])
        if self._ws_layout_fc2_wide512 is not None:
            max_smem = max(max_smem, self._ws_layout_fc2_wide512["smem_bytes"])
        self._ws_max_smem_bytes = max_smem
        self._ws_max_shared_words = (max_smem + 3) // 4
        self.ws_smem_bytes = max_smem
        self.shared_words = self._ws_max_shared_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "fitq_syav_ws_a16_sm121",
                self.SYAV_WS_A16_VERSION,
                self.ws_fc1_wide512,
                self.ws_fc2_wide512,
                self.ws_fc2_in_kernel_finalize,
                self.ws_fc2_nt_group,
                self.ws_fc2_evict_act,
                self.full_rotation_output_dtype,
                self.broadcast_svh,
            ),
        )

    def _ws_set_phase(self, is_fc1: bool):
        use_wide = (
            (is_fc1 and getattr(self, "ws_fc1_wide512", False) and self._ws_layout_fc1_wide512 is not None)
            or (not is_fc1 and getattr(self, "ws_fc2_wide512", False) and self._ws_layout_fc2_wide512 is not None)
        )
        if use_wide:
            lay = self._ws_layout_fc1_wide512 if is_fc1 else self._ws_layout_fc2_wide512
            self.ws_cur_m = 32
            self.ws_cur_mb = 2
            self.ws_cur_sub_blocks = self.ws_m // 32
            self.ws_n = 512
            self.ws_n16 = 32
            self.ws_consumer_warps = 8
            self.ws_consumer_threads = 256
            self.ws_consumer_slots = 256
            self.ws_threads = 256 + _PRODUCER_THREADS
            self.ws_setmaxnreg = True
            self.ws_a_slot = lay["a_slot"]
            self.ws_bc_slot = lay["bc_slot"]
            self.ws_cur_tile_slot = lay["tile_slot"]
            self.ws_cur_zsmem_bank = lay["zsmem_bank"]
            self.ws_a_stages = lay["a_stages"]
            self.ws_bc_stages = lay["bc_stages"]
            self.ws_a_off = lay["a_off"]
            self.ws_bc_off = lay["bc_off"]
            self.ws_s_off = lay["s_off"]
            self.ws_gate_off = lay["gate_off"]
            self.ws_up_tmp_off = lay["up_tmp_off"]
            self.ws_zsmem_off = lay["zsmem_off"]
            self.ws_tile_off = lay["tile_off"]
            self.ws_bar_a_raw = lay["bar_a_raw"]
            self.ws_bar_a_full = lay["bar_a_full"]
            self.ws_bar_a_empty = lay["bar_a_empty"]
            self.ws_bar_bc_full = lay["bar_bc_full"]
            self.ws_bar_bc_empty = lay["bar_bc_empty"]
            self.ws_bar_t_full = lay["bar_t_full"]
            self.ws_bar_t_empty = lay["bar_t_empty"]
            self.ws_claim_off = lay["claim_off"]
            self.ws_smem_bytes = lay["smem_bytes"]
            self.shared_words = lay["shared_words"]
        else:
            self.ws_cur_m = self.ws_m
            self.ws_cur_mb = self.ws_mb
            self.ws_cur_sub_blocks = 1
            self.ws_a_slot = self.ws_m * 256
            self.ws_bc_slot = 4 * (max(self.ws_tiles) // 16) * 32 * self.ws_max_bits
            self.ws_cur_tile_slot = self.ws_tile_slot
            self.ws_cur_zsmem_bank = self.ws_zsmem_bank
            super()._ws_set_phase(is_fc1)

    # ------------------------------------------------------------------
    # Host entry: standard WS ABI + optional down_svh_ptr & output_ptr
    # ------------------------------------------------------------------

    @cute.jit
    def __call__(
        self,
        rotation_input_ptr: cute.Pointer,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        t0_w13_ptr: cute.Pointer,
        t0_w2_ptr: cute.Pointer,
        t0_w13_scales_ptr: cute.Pointer,
        t0_w2_scales_ptr: cute.Pointer,
        t0_w13_global_ptr: cute.Pointer,
        t0_w2_global_ptr: cute.Pointer,
        t1_w13_ptr: cute.Pointer,
        t1_w2_ptr: cute.Pointer,
        t1_w13_scales_ptr: cute.Pointer,
        t1_w2_scales_ptr: cute.Pointer,
        t1_w13_global_ptr: cute.Pointer,
        t1_w2_global_ptr: cute.Pointer,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        packed_route_indices: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map_ptr: cute.Pointer,
        global_to_combined_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        fc1_scratch: cute.Tensor,
        fc2_scratch: cute.Tensor,
        workspace: cute.Tensor,
        intermediate_rotations_ptr: cute.Pointer,
        gate_suh_ptr: cute.Pointer,
        up_suh_ptr: cute.Pointer,
        trellis_lut_ptr: cute.Pointer,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        down_svh_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
    ):
        tier0_experts = cutlass.Int64(tier0_num_experts)
        tier1_experts = cutlass.Int64(tier1_num_experts)
        tier0_fc2 = cutlass.Int64(tier0_fc2_experts)
        tier1_fc2 = cutlass.Int64(tier1_fc2_experts)
        tier0_gate = cutlass.Int64(tier0_gate_experts)
        tier1_gate = cutlass.Int64(tier1_gate_experts)
        total_experts = tier0_experts + tier1_experts
        h16 = cutlass.Int64(self.hidden_size // 16)
        fc1_n16 = cutlass.Int64(self.driver.fc1_cols // 16)
        i16 = cutlass.Int64(self.intermediate_size // 16)
        b0 = cutlass.Int64(8 * self.tier0.trellis_bits)
        b1 = cutlass.Int64(8 * self.tier1.trellis_bits)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        t0_w13 = flat(t0_w13_ptr, tier0_gate * h16 * fc1_n16 * b0)
        t1_w13 = flat(t1_w13_ptr, tier1_gate * h16 * fc1_n16 * b1)
        t0_w2 = flat(t0_w2_ptr, tier0_fc2 * i16 * h16 * b0)
        t1_w2 = flat(t1_w2_ptr, tier1_fc2 * i16 * h16 * b1)

        fc1_cols = cutlass.Int64(self.driver.fc1_cols)
        t0_w13_global = flat(t0_w13_global_ptr, tier0_gate * fc1_cols)
        t1_w13_global = flat(t1_w13_global_ptr, tier1_gate * fc1_cols)
        t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2 * cutlass.Int64(self.hidden_size))
        t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2 * cutlass.Int64(self.hidden_size))

        descriptor_map = flat(descriptor_map_ptr, cutlass.Int64(3) * total_experts)
        intermediate_rotations = flat(
            intermediate_rotations_ptr,
            total_experts * cutlass.Int64(3 * self.intermediate_size),
        )
        gate_suh = flat(gate_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        trellis_lut = flat(trellis_lut_ptr, cutlass.Int64(_SQG_XOR_CHEB_T12_LUT_ENTRIES))
        rotation_input = flat(
            rotation_input_ptr,
            active_m.to(cutlass.Int64) * cutlass.Int64(self.hidden_size),
        )
        global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(Int64) + Int64(1))
        topk_weights = flat(topk_weights_ptr, active_m.to(Int64) * Int64(self.top_k))
        svh_rows = Int64(1) if cutlass.const_expr(self.broadcast_svh) else total_experts
        down_svh = flat(down_svh_ptr, svh_rows * Int64(self.hidden_size))
        output_flat = flat(output_ptr, active_m.to(Int64) * Int64(self.hidden_size))

        if cutlass.const_expr(self.ws_prerotate):
            self.ws_rotation_kernel(
                rotation_input, rotation_gate, rotation_up, gate_suh, up_suh,
                raw_topk_ids, global_to_combined, route_num_experts,
                tier0_num_experts + tier1_num_experts, active_m,
            ).launch(
                grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                block=[self.cta_threads, 1, 1],
                stream=stream,
            )
            rotation_input = rotation_gate
            gate_suh = rotation_gate
            up_suh = rotation_up

        # --- FC1 ---
        self._ws_set_phase(True)
        if cutlass.const_expr(self.ws_fc1_wide512):
            self.ws_fc1_act_wide512_kernel(
                rotation_input,
                t0_w13,
                t1_w13,
                t0_w13_global,
                t1_w13_global,
                activated,
                intermediate_rotations,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                gate_suh,
                up_suh,
                tier0_num_experts,
                tier1_num_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
                active_m,
                workspace,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
        elif cutlass.const_expr(self.ws_fused_fc1_act):
            self.ws_fc1_act_syav_kernel(
                rotation_input,
                t0_w13,
                t1_w13,
                t0_w13_global,
                t1_w13_global,
                activated,
                intermediate_rotations,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                gate_suh,
                up_suh,
                trellis_lut,
                tier0_num_experts,
                tier1_num_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
                active_m,
                workspace,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
        else:
            self.ws_fc1_syav_kernel(
                rotation_input,
                t0_w13,
                t1_w13,
                t0_w13_global,
                t1_w13_global,
                fc1,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                gate_suh,
                up_suh,
                trellis_lut,
                tier0_num_experts,
                tier1_num_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
                active_m,
                workspace,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
            self.ws_act_kernel(
                fc1,
                activated,
                intermediate_rotations,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                tier0_num_experts,
                tier1_num_experts,
                active_m,
            ).launch(
                grid=(grid_x * Int32(self.ws_act_ctas_per_sm), 1, 1),
                block=[self.driver.cta_threads, 1, 1],
                stream=stream,
            )

        # --- FC2 (+ in-kernel exact bitwise topk_sum OR wide512 FC2) ---
        self._ws_set_phase(False)
        if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
            self.ws_fc2_sliced_kernel(
                activated,
                t0_w2,
                t1_w2,
                t0_w2_global,
                t1_w2_global,
                fc2,
                output_flat,
                topk_weights,
                raw_topk_ids,
                global_to_combined,
                down_svh,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                tier0_num_experts,
                tier1_num_experts,
                tier0_fc2_experts,
                tier1_fc2_experts,
                route_num_experts,
                active_m,
                workspace,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
        elif cutlass.const_expr(self.ws_fc2_wide512):
            self.ws_fc2_wide512_kernel(
                activated,
                t0_w2,
                t1_w2,
                t0_w2_global,
                t1_w2_global,
                fc2,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                tier0_num_experts,
                tier1_num_experts,
                tier0_fc2_experts,
                tier1_fc2_experts,
                active_m,
                workspace,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
        else:
            self.ws_fc2_kernel(
                activated,
                t0_w2,
                t1_w2,
                t0_w2_global,
                t1_w2_global,
                fc2,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                trellis_lut,
                tier0_num_experts,
                tier1_num_experts,
                tier0_fc2_experts,
                tier1_fc2_experts,
                active_m,
                workspace,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )

    @cute.jit
    def _clear_fc2_slice_workspace(self, workspace: cute.Tensor, bidx: Int32, tid: Int32):
        if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
            if bidx == Int32(0) and tid < Int32(3 * _WS_FC2_MAX_SLICES):
                _st_relaxed_gpu_u32(
                    get_ptr_as_int64(workspace, Int64(_WS_FC2_CLAIM_OFF) + Int64(tid)),
                    Int32(0),
                )

    @cute.kernel
    def ws_fc1_act_syav_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        trellis_lut: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        self._clear_fc2_slice_workspace(workspace, Int32(bidx), Int32(tidx))
        self._ws_gemm(
            True,
            a_src, t0_w, t1_w, t0_global, t1_global, c_out, intermediate_rotations,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
            gate_suh, up_suh, trellis_lut, tier0_num_experts, tier1_num_experts,
            tier0_gate_experts, tier1_gate_experts, tier0_up_experts, tier1_up_experts,
            active_m, workspace,
        )

    @cute.kernel
    def ws_fc1_syav_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        trellis_lut: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        self._clear_fc2_slice_workspace(workspace, Int32(bidx), Int32(tidx))
        self._ws_gemm(
            True,
            a_src, t0_w, t1_w, t0_global, t1_global, c_out, a_src,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
            gate_suh, up_suh, trellis_lut, tier0_num_experts, tier1_num_experts,
            tier0_gate_experts, tier1_gate_experts, tier0_up_experts, tier1_up_experts,
            active_m, workspace,
        )

    # ==================================================================
    # WEAPON 1: 32x512 single-pass fused FC1 + Act + H128
    # ==================================================================

    @cute.kernel
    def ws_fc1_act_wide512_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        self._clear_fc2_slice_workspace(workspace, Int32(bidx), tid)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.ws_a_stages):
                _mbar_init(base + Int32(self.ws_bar_a_raw + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(base + Int32(self.ws_bar_a_full + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(
                    base + Int32(self.ws_bar_a_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            for s in cutlass.range_constexpr(self.ws_bc_stages):
                _mbar_init(base + Int32(self.ws_bar_bc_full + 8 * s), Int32(1))
                _mbar_init(
                    base + Int32(self.ws_bar_bc_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            for s in cutlass.range_constexpr(_TILE_STAGES):
                _mbar_init(base + Int32(self.ws_bar_t_full + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(
                    base + Int32(self.ws_bar_t_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            _fence_mbar_init()
        cute.arch.sync_threads()

        if tid >= Int32(self.ws_consumer_slots):
            cute.arch.warpgroup_reg_dealloc(_PRODUCER_REGS)
            self._ws_producer_wide512(
                base,
                tid - Int32(self.ws_consumer_slots),
                Int32(bidx),
                Int32(gdim),
                active_m,
                a_src,
                t0_w,
                t1_w,
                t0_global,
                t1_global,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                gate_suh,
                up_suh,
                tier0_num_experts,
                tier1_num_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
                workspace,
            )
        else:
            cute.arch.warpgroup_reg_alloc(_CONSUMER_REGS)
            self._ws_consumer_wide512(
                base, tid, c_out, intermediate_rotations,
            )

    @cute.jit
    def _ws_tile_meta_wide512(
        self,
        t: Int32,
        n_tiles: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
    ):
        rb_sub = t // n_tiles
        nt = t - rb_sub * n_tiles
        rb = (rb_sub >> Int32(1)) if cutlass.const_expr(self.ws_cur_sub_blocks == 2) else rb_sub
        combined = block_expert_ids[rb].to(Int32)
        total = tier0_num_experts + tier1_num_experts
        tier = Int32(-1)
        local = Int32(0)
        row = Int32(0)
        bound0 = tier0_gate_experts
        bound1 = tier1_gate_experts
        if nt >= n_tiles // Int32(2):
            row = Int32(1)
            bound0 = tier0_up_experts
            bound1 = tier1_up_experts
        if combined >= Int32(0) and combined < total:
            descriptor = descriptor_map[row * total + combined].to(Int32)
            if descriptor >= Int32(0):
                d_tier = descriptor >> Int32(self.descriptor_bits)
                d_local = descriptor & Int32((1 << self.descriptor_bits) - 1)
                if d_tier == Int32(0) and d_local < bound0:
                    tier = Int32(0)
                    local = d_local
                if d_tier == Int32(1) and d_local < bound1:
                    tier = Int32(1)
                    local = d_local
        return rb_sub, nt, combined, tier, local

    @cute.jit
    def _ws_next_claim_wide512(
        self,
        j: Int32,
        nclaimed: Int32,
        total_tiles: Int32,
        claim_base: Int32,
        counter_addr: Int64,
        ptid: Int32,
        n_tiles: Int32,
        packed_route_indices: cute.Tensor,
        live: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
    ):
        meta = (
            n_tiles, block_expert_ids, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_gate_experts, tier1_gate_experts,
            tier0_up_experts, tier1_up_experts,
        )
        slot = claim_base + (j % Int32(_CLAIM_SLOTS)) * Int32(4)
        if j >= nclaimed:
            if ptid == Int32(0):
                c = total_tiles
                found = Int32(0)
                half_tiles = n_tiles // Int32(2)
                pending_up = ld_shared_i32_relaxed(claim_base + Int32(4 * _CLAIM_SLOTS))
                if pending_up >= Int32(0):
                    c = pending_up
                    st_shared_i32(claim_base + Int32(4 * _CLAIM_SLOTS), Int32(-1))
                    found = Int32(1)
                if found == Int32(0):
                    rb_sub_lim = total_tiles // n_tiles
                    total_pairs = rb_sub_lim * half_tiles
                    raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                    while found == Int32(0):
                        if raw_k >= total_pairs:
                            c = total_tiles
                            found = Int32(1)
                        else:
                            raw_rb = raw_k // half_tiles
                            c_nt_base = raw_k - raw_rb * half_tiles
                            half_rb = raw_rb >> Int32(1)
                            c_rb_map = cutlass.select_(
                                (raw_rb & Int32(1)) == Int32(0),
                                half_rb,
                                rb_sub_lim - Int32(1) - half_rb,
                            )
                            sb_ok = Int32(1)
                            if cutlass.const_expr(self.ws_cur_sub_blocks == 2):
                                if (c_rb_map & Int32(1)) != Int32(0):
                                    first_idx = packed_route_indices[c_rb_map * Int32(32)].to(Int32)
                                    sb_ok = (first_idx < live).to(Int32)
                            tile_ok = sb_ok
                            c_tile = c_rb_map * n_tiles + c_nt_base
                            if tile_ok != Int32(0):
                                _crb, _cnt, _ccomb, c_tier, _local = self._ws_tile_meta_wide512(
                                    c_tile, *meta
                                )
                                tile_ok = (c_tier >= Int32(0)).to(Int32)
                            if tile_ok != Int32(0):
                                _urb, _unt, _ucomb, u_tier, _ulocal = self._ws_tile_meta_wide512(
                                    c_tile + half_tiles, *meta
                                )
                                tile_ok = (u_tier >= Int32(0)).to(Int32)
                            if tile_ok != Int32(0):
                                st_shared_i32(
                                    claim_base + Int32(4 * _CLAIM_SLOTS),
                                    c_tile + half_tiles,
                                )
                                c = c_tile
                                found = Int32(1)
                            else:
                                raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                st_shared_i32(slot, c)
            _producer_bar_sync()
            nclaimed = j + Int32(1)
        t = ld_shared_i32_relaxed(slot)
        j += Int32(1)
        rb_sub = Int32(0)
        nt = Int32(0)
        combined = Int32(0)
        tier = Int32(-1)
        local = Int32(0)
        if t < total_tiles:
            rb_sub, nt, combined, tier, local = self._ws_tile_meta_wide512(t, *meta)
        return j, nclaimed, t, rb_sub, nt, combined, tier, local

    @cute.jit
    def _ws_last_block_wide512(
        self,
        block_expert_ids: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb_sub: Int32,
        route_blocks: Int32,
        live: Int32,
    ):
        last = Int32(1)
        rb = (rb_sub >> Int32(1)) if cutlass.const_expr(self.ws_cur_sub_blocks == 2) else rb_sub
        if cutlass.const_expr(self.ws_cur_sub_blocks == 2):
            if (rb_sub & Int32(1)) != Int32(0):
                last = Int32(0)
            else:
                if packed_route_indices[(rb_sub + Int32(1)) * Int32(32)].to(Int32) < live:
                    last = Int32(0)
        if last != Int32(0):
            if rb + Int32(1) < route_blocks:
                if block_expert_ids[rb + Int32(1)].to(Int32) == block_expert_ids[rb].to(Int32):
                    last = Int32(0)
            if last != Int32(0) and rb > Int32(0):
                if block_expert_ids[rb - Int32(1)].to(Int32) == block_expert_ids[rb].to(Int32):
                    last = Int32(0)
        return last

    @cute.jit
    def _ws_valid_rows_32(self, packed_route_indices: cute.Tensor, rb_sub: Int32, live: Int32, lane: Int32):
        idx = packed_route_indices[rb_sub * Int32(32) + lane].to(Int32)
        return cute.arch.warp_redux_sync((idx < live).to(Int32), "add")

    @cute.jit
    def _ws_load_rows_32(
        self,
        k_size: cutlass.Constexpr,
        rows: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb_sub: Int32,
        ptid: Int32,
        live: Int32,
    ):
        c_off = (ptid & Int32(15)) * Int32(8)
        for i in cutlass.range_constexpr(4):
            r = (ptid >> Int32(4)) + Int32(8 * i)
            idx = packed_route_indices[rb_sub * Int32(32) + r].to(Int32)
            row_off = Int32(-1)
            if idx < live:
                row_off = (idx // Int32(self.top_k)) * Int32(k_size) + c_off
            rows[i] = row_off

    @cute.jit
    def _ws_issue_a_32(
        self,
        a_src: cute.Tensor,
        rows: cute.Tensor,
        base: Int32,
        slot: Int32,
        kblock: Int32,
        ptid: Int32,
        bar: Int32,
    ):
        c = ptid & Int32(15)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        for i in cutlass.range_constexpr(4):
            r = (ptid >> Int32(4)) + Int32(8 * i)
            row_off = rows[i]
            src_idx = row_off + kblock * Int32(128)
            if row_off < Int32(0):
                src_idx = Int32(0)
            cp_async4_shared_global_pred(
                a_slot + r * Int32(256) + ((c & Int32(8)) | ((c & Int32(7)) ^ (r & Int32(7)))) * Int32(16),
                get_ptr_as_int64(a_src, src_idx),
                (row_off >= Int32(0)).to(Int32),
            )
        _cp_async_mbar_arrive_noinc(bar)

    @cute.jit
    def _ws_rotate_block_32(self, base: Int32, slot: Int32, valid: Int32, suh_w, ptid: Int32):
        lane = ptid & Int32(31)
        l16 = lane & Int32(15)
        half = lane >> Int32(4)
        warp = ptid >> Int32(5)
        pos_hi = l16 & Int32(8)
        pos_lo = l16 & Int32(7)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        for k in cutlass.range_constexpr(4):
            first_row = Int32(2) * (warp + Int32(_PRODUCER_WARPS * k))
            if first_row < valid:
                row = first_row + half
                addr = a_slot + row * Int32(256) + (pos_hi | (pos_lo ^ (row & Int32(7)))) * Int32(16)
                raw = ld_shared_v4_u32(addr)
                v = []
                for w in cutlass.range_constexpr(4):
                    x_f16x2 = raw[w]
                    if cutlass.const_expr(self.driver.rotation_input_dtype == "bf16"):
                        x_f16x2 = cvt_bf16x2_to_f16x2(x_f16x2)
                    lo, hi = f16x2_to_f32x2(half2_mul(x_f16x2, suh_w[w]))
                    v.append(lo)
                    v.append(hi)
                for bi in cutlass.range_constexpr(3):
                    b = 1 << bi
                    for e in cutlass.range_constexpr(8):
                        if cutlass.const_expr(e & b == 0):
                            lo = v[e]
                            hi = v[e | b]
                            v[e] = lo + hi
                            v[e | b] = lo - hi
                for si in cutlass.range_constexpr(4):
                    st = 1 << si
                    sign = Float32(1.0) - Float32(2.0) * ((l16 >> Int32(si)) & Int32(1)).to(Float32)
                    for e in cutlass.range_constexpr(8):
                        p = cute.arch.shuffle_sync_bfly(v[e], offset=st)
                        v[e] = p + sign * v[e]
                rs = Float32(0.088388347648)
                st_shared_v4_u32(
                    addr,
                    pack_f32x2_to_f16x2(v[0] * rs, v[1] * rs),
                    pack_f32x2_to_f16x2(v[2] * rs, v[3] * rs),
                    pack_f32x2_to_f16x2(v[4] * rs, v[5] * rs),
                    pack_f32x2_to_f16x2(v[6] * rs, v[7] * rs),
                )

    @cute.jit
    def _ws_publish_tile_32(
        self,
        base: Int32,
        ti: Int32,
        valid: Int32,
        rb_sub: Int32,
        nt: Int32,
        tier: Int32,
        scale: Float32,
        packed_route_indices: cute.Tensor,
        live: Int32,
        ptid: Int32,
        is_sentinel: cutlass.Constexpr,
        combined: Int32,
        row_scales: Int64,
    ):
        slot = ti % Int32(_TILE_STAGES)
        if ti >= Int32(_TILE_STAGES):
            _mbar_wait(
                base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES),
                ((ti // Int32(_TILE_STAGES)) & Int32(1)) ^ Int32(1),
            )
        hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_cur_tile_slot)
        if ptid == Int32(0):
            st_shared_i32(hdr, valid)
            if cutlass.const_expr(not is_sentinel):
                st_shared_i32(hdr + Int32(4), rb_sub)
                st_shared_i32(hdr + Int32(8), nt)
                st_shared_i32(hdr + Int32(12), tier)
                st_shared_f32(hdr + Int32(16), scale)
                st_shared_i32(hdr + Int32(20), (row_scales & Int64(0xFFFFFFFF)).to(Int32))
                st_shared_i32(hdr + Int32(24), ((row_scales >> Int64(32)) & Int64(0xFFFFFFFF)).to(Int32))
                st_shared_i32(hdr + Int32(28), combined)
        if cutlass.const_expr(not is_sentinel):
            if ptid < Int32(32):
                idx = packed_route_indices[rb_sub * Int32(32) + ptid].to(Int32)
                st_shared_i32(
                    hdr + Int32(4 * _TILE_HEADER_WORDS) + ptid * Int32(4),
                    cutlass.select_(idx < live, idx, Int32(-1)),
                )
        _mbar_arrive(base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES))

    @cute.jit
    def _ws_producer_wide512(
        self,
        base: Int32,
        ptid: Int32,
        cta: Int32,
        grid: Int32,
        active_m: Int32,
        a_src: cute.Tensor,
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
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        workspace: cute.Tensor,
    ):
        k_size = self.hidden_size
        n_total = self.driver.fc1_cols
        lane = ptid & Int32(31)
        l16 = lane & Int32(15)
        n_tiles = Int32(n_total // 512)
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
        total_tiles = route_blocks * Int32(self.ws_cur_sub_blocks) * n_tiles
        live = active_m * Int32(self.top_k)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks_per_tile = Int32(k_size // 128)
        c_units = Int32(k_size // 64)
        claim_base = base + Int32(self.ws_claim_off)
        counter_addr = get_ptr_as_int64(workspace, Int32(0))
        if ptid == Int32(0):
            st_shared_i32(claim_base + Int32(4 * _CLAIM_SLOTS), Int32(-1))
        _producer_bar_sync()

        claim_args = (
            total_tiles, claim_base, counter_addr, ptid, n_tiles,
            packed_route_indices, live, block_expert_ids, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_gate_experts, tier1_gate_experts,
            tier0_up_experts, tier1_up_experts,
        )
        nclaimed = Int32(0)

        # Weight cursor & prologue.
        jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim_wide512(
            Int32(0), nclaimed, *claim_args
        )
        cu = Int32(0)
        crow0 = Int64(0)
        cstride = Int64(0)
        crow_bytes = Int32(0)
        clast = Int32(0)
        if ct < total_tiles and ptid == Int32(0):
            crow0, cstride, crow_bytes = self._ws_weight_row(
                True, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                tier0_gate_experts, tier1_gate_experts, _ccomb, descriptor_map,
                tier0_num_experts + tier1_num_experts,
            )
            clast = self._ws_last_block_wide512(
                block_expert_ids, packed_route_indices, _crb, route_blocks, live
            )

        bc_issued = Int32(0)
        for i in cutlass.range_constexpr(nc):
            if ct < total_tiles:
                if ptid == Int32(0):
                    self._ws_issue_bc(base, Int32(i), cu, crow0, cstride, crow_bytes, clast, ctier)
                bc_issued += Int32(1)
                cu += Int32(1)
                if cu == c_units:
                    cu = Int32(0)
                    jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim_wide512(
                        jc, nclaimed, *claim_args
                    )
                    if ct < total_tiles and ptid == Int32(0):
                        crow0, cstride, crow_bytes = self._ws_weight_row(
                            True, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                            tier0_gate_experts, tier1_gate_experts, _ccomb, descriptor_map,
                            tier0_num_experts + tier1_num_experts,
                        )
                        clast = self._ws_last_block_wide512(
                            block_expert_ids, packed_route_indices, _crb, route_blocks, live
                        )

        # Input-row cursor & prologue.
        rows = cute.make_rmem_tensor((4,), Int32)
        ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim_wide512(
            Int32(0), nclaimed, *claim_args
        )
        ab = Int32(0)
        prev_arb = Int32(-1)
        if at < total_tiles:
            self._ws_load_rows_32(k_size, rows, packed_route_indices, arb, ptid, live)
            prev_arb = arb
        a_issued = Int32(0)
        a_bar_base = Int32(self.ws_bar_a_raw)
        for i in cutlass.range_constexpr(na):
            if at < total_tiles:
                self._ws_issue_a_32(
                    a_src, rows, base, Int32(i), ab, ptid,
                    base + a_bar_base + Int32(i * _BARRIER_BYTES),
                )
                a_issued += Int32(1)
                ab += Int32(1)
                if ab == blocks_per_tile:
                    ab = Int32(0)
                    ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim_wide512(
                        ja, nclaimed, *claim_args
                    )
                    if at < total_tiles and arb != prev_arb:
                        self._ws_load_rows_32(k_size, rows, packed_route_indices, arb, ptid, live)
                        prev_arb = arb

        # Block cursor.
        jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim_wide512(
            Int32(0), nclaimed, *claim_args
        )
        blk = Int32(0)
        ti = Int32(0)
        suh_next = cute.make_rmem_tensor((4,), Uint32)
        while dt < total_tiles:
            dvalid = self._ws_valid_rows_32(packed_route_indices, drb, live, lane)
            scale = cutlass.select_(
                dtier == Int32(1),
                Float32(self.tier1.fc1.fitq_output_unit),
                Float32(self.tier0.fc1.fitq_output_unit),
            )
            row_scales = Int64(0)
            if ptid == Int32(0):
                row_scales = cutlass.select_(
                    dtier == Int32(1),
                    self._ws_fitq_row_scales(True, n_total, t1_global, dlocal, dnt),
                    self._ws_fitq_row_scales(True, n_total, t0_global, dlocal, dnt),
                )
            self._ws_publish_tile_32(
                base, ti, dvalid, drb, dnt, dtier, scale,
                packed_route_indices, live, ptid, False, dcomb, row_scales,
            )
            ti += Int32(1)
            suh_off = dcomb * Int32(k_size) + l16 * Int32(8)
            suh_addr = get_ptr_as_int64(gate_suh, suh_off)
            if dnt >= n_tiles // Int32(2):
                suh_addr = get_ptr_as_int64(up_suh, suh_off)
            w0, w1, w2, w3 = ld_global_nc_v4_u32(suh_addr)
            suh_next[0], suh_next[1], suh_next[2], suh_next[3] = w0, w1, w2, w3
            b = Int32(0)
            while b < blocks_per_tile:
                suh_w = (suh_next[0], suh_next[1], suh_next[2], suh_next[3])
                if b + Int32(1) < blocks_per_tile:
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(
                        suh_addr + Int64(b + Int32(1)) * Int64(256)
                    )
                    suh_next[0], suh_next[1], suh_next[2], suh_next[3] = w0, w1, w2, w3
                a_slot = blk % Int32(na)
                _mbar_wait(
                    base + Int32(self.ws_bar_a_raw) + a_slot * Int32(_BARRIER_BYTES),
                    (blk // Int32(na)) & Int32(1),
                )
                self._ws_rotate_block_32(base, a_slot, dvalid, suh_w, ptid)
                _mbar_arrive(base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES))
                if blk >= Int32(1):
                    # Issue _u=0 bc refill first (released at q==3), then a refill, then _u=1 bc.
                    if ct < total_tiles:
                        fill = bc_issued % Int32(nc)
                        if ptid == Int32(0):
                            _mbar_wait(
                                base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                            )
                            self._ws_issue_bc(base, fill, cu, crow0, cstride, crow_bytes, clast, ctier)
                        bc_issued += Int32(1)
                        cu += Int32(1)
                        if cu == c_units:
                            cu = Int32(0)
                            jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim_wide512(
                                jc, nclaimed, *claim_args
                            )
                            if ct < total_tiles and ptid == Int32(0):
                                crow0, cstride, crow_bytes = self._ws_weight_row(
                                    True, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                                    tier0_gate_experts, tier1_gate_experts, _ccomb, descriptor_map,
                                    tier0_num_experts + tier1_num_experts,
                                )
                                clast = self._ws_last_block_wide512(
                                    block_expert_ids, packed_route_indices, _crb, route_blocks, live
                                )
                    if at < total_tiles:
                        fill = a_issued % Int32(na)
                        _mbar_wait(
                            base + Int32(self.ws_bar_a_empty) + fill * Int32(_BARRIER_BYTES),
                            ((a_issued // Int32(na)) & Int32(1)) ^ Int32(1),
                        )
                        self._ws_issue_a_32(
                            a_src, rows, base, fill, ab, ptid,
                            base + a_bar_base + fill * Int32(_BARRIER_BYTES),
                        )
                        a_issued += Int32(1)
                        ab += Int32(1)
                        if ab == blocks_per_tile:
                            ab = Int32(0)
                            ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim_wide512(
                                ja, nclaimed, *claim_args
                            )
                            if at < total_tiles and arb != prev_arb:
                                self._ws_load_rows_32(k_size, rows, packed_route_indices, arb, ptid, live)
                                prev_arb = arb
                    if ct < total_tiles:
                        fill = bc_issued % Int32(nc)
                        if ptid == Int32(0):
                            _mbar_wait(
                                base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                            )
                            self._ws_issue_bc(base, fill, cu, crow0, cstride, crow_bytes, clast, ctier)
                        bc_issued += Int32(1)
                        cu += Int32(1)
                        if cu == c_units:
                            cu = Int32(0)
                            jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim_wide512(
                                jc, nclaimed, *claim_args
                            )
                            if ct < total_tiles and ptid == Int32(0):
                                crow0, cstride, crow_bytes = self._ws_weight_row(
                                    True, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                                    tier0_gate_experts, tier1_gate_experts, _ccomb, descriptor_map,
                                    tier0_num_experts + tier1_num_experts,
                                )
                                clast = self._ws_last_block_wide512(
                                    block_expert_ids, packed_route_indices, _crb, route_blocks, live
                                )
                blk += Int32(1)
                b += Int32(1)
            jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim_wide512(
                jd, nclaimed, *claim_args
            )

        self._ws_publish_tile_32(
            base, ti, Int32(-1), Int32(0), Int32(0), Int32(0), Float32(0.0),
            packed_route_indices, live, ptid, True, Int32(0), Int64(0),
        )
        if ptid == Int32(0):
            done_addr = get_ptr_as_int64(workspace, Int32(1))
            if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                _st_relaxed_gpu_u32(counter_addr, Int32(0))
                _st_relaxed_gpu_u32(done_addr, Int32(0))

    @cute.jit
    def _ws_mma_half_wide512(
        self,
        active: cutlass.Constexpr,
        chain: cutlass.Constexpr,
        jj: cutlass.Constexpr,
        h: cutlass.Constexpr,
        acc,
        a_regs,
        b0: Uint32,
        b1: Uint32,
    ):
        for mb in cutlass.range_constexpr(active):
            o = (((chain * 2 + mb) * 4 + jj) * 2 + h) * 4
            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                acc[o][0], acc[o + 1][0], acc[o + 2][0], acc[o + 3][0],
                a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                b0, b1,
            )
            acc[o][0] = d0
            acc[o + 1][0] = d1
            acc[o + 2][0] = d2
            acc[o + 3][0] = d3

    @cute.jit
    def _ws_kloop_syav_wide512(
        self,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        acc,
        zacc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
        ti: Int32,
    ):
        bits = self.ws_bits[tier_idx]
        kind = FITQ_T2 if cutlass.const_expr(bits == 2) else FITQ_T3
        tile_bytes = 32 * bits
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks = Int32(k_size // 128)
        row_bytes = 32 * tile_bytes  # 32 N16-tiles = 512 cols
        lrow = lane & Int32(15)
        lrow7 = lane & Int32(7)
        lchunk = lane >> Int32(4)

        sw0, sw1, sw2, so0, so1, scross = fitq_syav_lane_layout(lane, kind)
        sw0_b = sw0 * Int32(4)
        sw1_b = sw1 * Int32(4)
        sw2_b = sw2 * Int32(4)
        sk0, sk1 = fitq_syav_lane_keys(lane)
        t_off_base = (cw * Int32(4)) * Int32(tile_bytes)

        zacc[0][0] = Float32(0.0)
        zacc[1][0] = Float32(0.0)
        my_chain = cw & Int32(1)
        my_mb = cw >> Int32(1)
        zp = Uint32(FITQ_SYAV_ZERO_POINT * 0x10001)

        b = Int32(0)
        while b < blocks:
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
            a_row_base = a_base + lrow * Int32(256)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)

            tile_p = bc0 + t_off_base
            t0_c = ld_shared_u32(tile_p + sw0_b)
            t1_c = ld_shared_u32(tile_p + sw1_b)
            t2_c = t1_c
            if cutlass.const_expr(scross is not None):
                if scross:
                    t2_c = ld_shared_u32(tile_p + sw2_b)

            for q in cutlass.range_constexpr(8):
                chain = (q % 4) // 2
                row_addr = (bc0 if cutlass.const_expr(q < 4) else bc1) + Int32((q % 4) * row_bytes)
                c = Int32(2 * q) + lchunk
                pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                a_addr_q = a_row_base + pos * Int32(16)
                a_regs = []
                for mb in cutlass.range_constexpr(active):
                    a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
                if cutlass.const_expr(q == 7):
                    _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))

                for jj in cutlass.range_constexpr(4):
                    x0, x1 = fitq_syav_windows(t0_c, t1_c, t2_c, so0, so1, scross, kind)
                    if cutlass.const_expr(jj < 3):
                        ntile = row_addr + t_off_base + Int32((jj + 1) * tile_bytes)
                        t0_c = ld_shared_u32(ntile + sw0_b)
                        t1_c = ld_shared_u32(ntile + sw1_b)
                        t2_c = t1_c
                        if cutlass.const_expr(scross is not None):
                            if scross:
                                t2_c = ld_shared_u32(ntile + sw2_b)
                    else:
                        if cutlass.const_expr(q == 3):
                            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                            _mbar_wait(
                                base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                                ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                            )
                        elif cutlass.const_expr(q == 7):
                            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
                        if cutlass.const_expr(q < 7):
                            nq = q + 1
                            n_row = (bc0 if cutlass.const_expr(nq < 4) else bc1) + Int32((nq % 4) * row_bytes)
                            ntile = n_row + t_off_base
                            t0_c = ld_shared_u32(ntile + sw0_b)
                            t1_c = ld_shared_u32(ntile + sw1_b)
                            t2_c = t1_c
                            if cutlass.const_expr(scross is not None):
                                if scross:
                                    t2_c = ld_shared_u32(ntile + sw2_b)
                    b0, b1 = _fitq_syav_win_to_half2x2(x0, sk0)
                    self._ws_mma_half_wide512(active, chain, jj, 0, acc, a_regs, b0, b1)
                    b2, b3 = _fitq_syav_win_to_half2x2(x1, sk1)
                    self._ws_mma_half_wide512(active, chain, jj, 1, acc, a_regs, b2, b3)

                # Warp-sharded exact ZP MMA: only warps 0..3 execute (1 ZP MMA per 32 HMMAs).
                if my_chain == Int32(chain):
                    for mb in cutlass.range_constexpr(active):
                        if my_mb == Int32(mb):
                            zd0, _zd1, zd2, _zd3 = f16_mma_m16n8k16_f32(
                                zacc[0][0], zacc[0][0], zacc[1][0], zacc[1][0],
                                a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                                zp, zp,
                            )
                            zacc[0][0] = zd0
                            zacc[1][0] = zd2

            step += Int32(8)
            blk += Int32(1)
            b += Int32(1)

        zsmem_base = base + Int32(self.ws_zsmem_off) + (ti & Int32(1)) * Int32(self.ws_cur_zsmem_bank)
        row_id = lane >> Int32(2)
        if (lane & Int32(3)) == Int32(0) and my_mb < Int32(active):
            z_idx = (my_chain * Int32(2) + my_mb) * Int32(16) + row_id
            st_shared_f32(zsmem_base + z_idx * Int32(4), zacc[0][0])
            st_shared_f32(zsmem_base + (z_idx + Int32(8)) * Int32(4), zacc[1][0])
        _consumer_bar_sync()
        for chain in cutlass.range_constexpr(2):
            for mb in cutlass.range_constexpr(active):
                z_off_b = (Int32((chain * 2 + mb) * 16) + row_id) * Int32(4)
                z0 = ld_shared_f32(zsmem_base + z_off_b)
                z1 = ld_shared_f32(zsmem_base + z_off_b + Int32(32))
                for jj in cutlass.range_constexpr(4):
                    for h in cutlass.range_constexpr(2):
                        o = (((chain * 2 + mb) * 4 + jj) * 2 + h) * 4
                        acc[o][0] = acc[o][0] + z0
                        acc[o + 1][0] = acc[o + 1][0] + z0
                        acc[o + 2][0] = acc[o + 2][0] + z1
                        acc[o + 3][0] = acc[o + 3][0] + z1
        return step, blk

    @cute.jit
    def _ws_transpose_4_f16x2(self, w, b0: Int32, b1: Int32):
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
        return w

    @cute.jit
    def _ws_store_gate_wide512(
        self,
        active: cutlass.Constexpr,
        acc,
        tid: Int32,
        base: Int32,
        valid: Int32,
        scale: Float32,
        row_scales: Int64,
    ):
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        row_bytes = 512 * 2
        for half_jj in cutlass.range_constexpr(2):
            local_col = cw * Int32(64) + Int32(32 * half_jj) + Int32(8) * q
            gate_base = base + Int32(self.ws_gate_off) + local_col * Int32(2)
            sc_base = cw * Int32(64) + Int32(32 * half_jj) + Int32(2) * q
            fitq_sc = []
            for w_idx in cutlass.range_constexpr(4):
                rs0, rs1 = f16x2_to_f32x2(
                    ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
                )
                fitq_sc.append((rs0 * scale, rs1 * scale))
            for mb in cutlass.range_constexpr(active):
                for rh in cutlass.range_constexpr(2):
                    if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                        row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                        w = []
                        for j_loc in cutlass.range_constexpr(2):
                            jj = 2 * half_jj + j_loc
                            for h in cutlass.range_constexpr(2):
                                o0 = (((0 * 2 + mb) * 4 + jj) * 2 + h) * 4 + 2 * rh
                                o1 = (((1 * 2 + mb) * 4 + jj) * 2 + h) * 4 + 2 * rh
                                v0 = acc[o0][0] + acc[o1][0]
                                v1 = acc[o0 + 1][0] + acc[o1 + 1][0]
                                sc0, sc1 = fitq_sc[2 * j_loc + h]
                                w.append(Int32(pack_f32x2_to_f16x2(v0 * sc0, v1 * sc1)))
                        w = self._ws_transpose_4_f16x2(w, b0, b1)
                        if row < valid:
                            st_shared_v4_u32(
                                gate_base + row * Int32(row_bytes),
                                Uint32(w[0]), Uint32(w[1]), Uint32(w[2]), Uint32(w[3]),
                            )

    @cute.jit
    def _ws_store_fused_up_wide512(
        self,
        active: cutlass.Constexpr,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt_half: Int32,
        valid: Int32,
        scale: Float32,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        row_scales: Int64,
    ):
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        row_bytes = 512 * 2
        row_in_8 = lane >> Int32(2)

        # 8 consumer warps = 4 H128 chunks (cw & 3) x 2 rows (cw >> 2).
        chunk = cw & Int32(3)
        warp_row = cw >> Int32(2)
        col_in_tile = chunk * Int32(128) + lane * Int32(4)
        act_col0 = nt_half * Int32(512) + col_in_tile
        isz = Int32(self.intermediate_size)
        isz_i64 = Int64(self.intermediate_size)
        rot_row = Int32(3 * self.intermediate_size)
        expert = ld_shared_i32_relaxed(hdr + Int32(28))

        s_base = expert * rot_row + act_col0
        svg_01, svg_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, Int64(s_base))
        )
        svu_01, svu_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, Int64(s_base + isz))
        )
        sd_01, sd_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, Int64(s_base + isz + isz))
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
        up_st_lo = base + Int32(self.ws_up_tmp_off) + (cw * Int32(64) + Int32(8) * q) * Int32(2)
        up_st_hi = up_st_lo + Int32(64)
        g_ld_base = base + Int32(self.ws_gate_off) + col_in_tile * Int32(2)
        u_ld_base = base + Int32(self.ws_up_tmp_off) + warp_row * Int32(row_bytes) + col_in_tile * Int32(2)
        store_policy = create_l2_evict_first_policy()

        # Keep all 8 row-scale half2 words packed in 8 u32 regs to minimize reg pressure.
        sc_u32 = []
        for half_jj in cutlass.range_constexpr(2):
            sc_base = cw * Int32(64) + Int32(32 * half_jj) + Int32(2) * q
            for w_idx in cutlass.range_constexpr(4):
                sc_u32.append(
                    ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
                )

        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                    w_lo = []
                    for j_loc in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o0 = (((0 * 2 + mb) * 4 + j_loc) * 2 + h) * 4 + 2 * rh
                            o1 = (((1 * 2 + mb) * 4 + j_loc) * 2 + h) * 4 + 2 * rh
                            v0 = acc[o0][0] + acc[o1][0]
                            v1 = acc[o0 + 1][0] + acc[o1 + 1][0]
                            rs0, rs1 = f16x2_to_f32x2(sc_u32[2 * j_loc + h])
                            w_lo.append(Int32(pack_f32x2_to_f16x2(v0 * (rs0 * scale), v1 * (rs1 * scale))))
                    w_lo = self._ws_transpose_4_f16x2(w_lo, b0, b1)

                    w_hi = []
                    for j_loc in cutlass.range_constexpr(2):
                        jj = 2 + j_loc
                        for h in cutlass.range_constexpr(2):
                            o0 = (((0 * 2 + mb) * 4 + jj) * 2 + h) * 4 + 2 * rh
                            o1 = (((1 * 2 + mb) * 4 + jj) * 2 + h) * 4 + 2 * rh
                            v0 = acc[o0][0] + acc[o1][0]
                            v1 = acc[o0 + 1][0] + acc[o1 + 1][0]
                            rs0, rs1 = f16x2_to_f32x2(sc_u32[4 + 2 * j_loc + h])
                            w_hi.append(Int32(pack_f32x2_to_f16x2(v0 * (rs0 * scale), v1 * (rs1 * scale))))
                    w_hi = self._ws_transpose_4_f16x2(w_hi, b0, b1)

                    for sub4 in cutlass.range_constexpr(2):
                        slab_base = Int32(16 * mb + 8 * rh + 4 * sub4)
                        if slab_base < valid:
                            sub_lo = Int32(4 * sub4)
                            if row_in_8 >= sub_lo and row_in_8 < sub_lo + Int32(4):
                                off_r = (row_in_8 - sub_lo) * Int32(row_bytes)
                                st_shared_v4_u32(
                                    up_st_lo + off_r,
                                    Uint32(w_lo[0]), Uint32(w_lo[1]), Uint32(w_lo[2]), Uint32(w_lo[3]),
                                )
                                st_shared_v4_u32(
                                    up_st_hi + off_r,
                                    Uint32(w_hi[0]), Uint32(w_hi[1]), Uint32(w_hi[2]), Uint32(w_hi[3]),
                                )
                            _consumer_bar_sync()
                            for sub2 in cutlass.range_constexpr(2):
                                r_full = slab_base + Int32(2 * sub2) + warp_row
                                if r_full < valid:
                                    route = ld_shared_i32_relaxed(
                                        hdr + Int32(4 * _TILE_HEADER_WORDS) + r_full * Int32(4)
                                    )
                                    if route >= Int32(0):
                                        gp01, gp23 = ld_shared_v2_u32(
                                            g_ld_base + r_full * Int32(row_bytes)
                                        )
                                        up01, up23 = ld_shared_v2_u32(
                                            u_ld_base + Int32(2 * sub2 * row_bytes)
                                        )
                                        g0, g1 = f16x2_to_f32x2(gp01)
                                        g2, g3 = f16x2_to_f32x2(gp23)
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
                                        ig0 = gh0 * svg0
                                        ig1 = gh1 * svg1
                                        ig2 = gh2 * svg2
                                        ig3 = gh3 * svg3
                                        iu0 = uh0 * svu0
                                        iu1 = uh1 * svu1
                                        iu2 = uh2 * svu2
                                        iu3 = uh3 * svu3
                                        if cutlass.const_expr(self.driver.activation_is_situ):
                                            a0 = (
                                                beta
                                                * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math)
                                                * self.driver._sigmoid_f32(ig0)
                                                * linear_beta
                                                * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math)
                                                * sd0
                                            )
                                            a1 = (
                                                beta
                                                * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math)
                                                * self.driver._sigmoid_f32(ig1)
                                                * linear_beta
                                                * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math)
                                                * sd1
                                            )
                                            a2 = (
                                                beta
                                                * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math)
                                                * self.driver._sigmoid_f32(ig2)
                                                * linear_beta
                                                * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math)
                                                * sd2
                                            )
                                            a3 = (
                                                beta
                                                * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math)
                                                * self.driver._sigmoid_f32(ig3)
                                                * linear_beta
                                                * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math)
                                                * sd3
                                            )
                                        else:
                                            ig0, iu0 = self.driver._clamp_swiglu_inputs(ig0, iu0)
                                            ig1, iu1 = self.driver._clamp_swiglu_inputs(ig1, iu1)
                                            ig2, iu2 = self.driver._clamp_swiglu_inputs(ig2, iu2)
                                            ig3, iu3 = self.driver._clamp_swiglu_inputs(ig3, iu3)
                                            a0 = self.driver._gated_silu(ig0) * iu0 * sd0
                                            a1 = self.driver._gated_silu(ig1) * iu1 * sd1
                                            a2 = self.driver._gated_silu(ig2) * iu2 * sd2
                                            a3 = self.driver._gated_silu(ig3) * iu3 * sd3
                                        ho0, ho1, ho2, ho3 = self.driver._had128_quad_branchless(
                                            a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                                        )
                                        out_ptr = (
                                            act_base_ptr
                                            + (Int64(route) * isz_i64 + act_col0_i64) * Int64(2)
                                        )
                                        if cutlass.const_expr(self.ws_stream_store):
                                            st_global_v2_u32_l2hint(
                                                out_ptr,
                                                pack_f32x2_to_f16x2(ho0, ho1),
                                                pack_f32x2_to_f16x2(ho2, ho3),
                                                store_policy,
                                            )
                                        else:
                                            st_global_v2_u32(
                                                out_ptr,
                                                pack_f32x2_to_f16x2(ho0, ho1),
                                                pack_f32x2_to_f16x2(ho2, ho3),
                                            )
                            if cutlass.const_expr(not (mb == active - 1 and rh == 1 and sub4 == 1)):
                                _consumer_bar_sync()

    @cute.jit
    def _ws_consumer_wide512(
        self,
        base: Int32,
        tid: Int32,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
    ):
        n_total = self.driver.fc1_cols
        half_tiles = Int32((n_total // 2) // 512)
        n_acc = 2 * 2 * 4 * 2 * 4  # 128 FP32 regs
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
        zacc = [cute.make_rmem_tensor((1,), Float32) for _ in range(2)]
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
                nt = ld_shared_i32_relaxed(hdr + Int32(8))
                tier = ld_shared_i32_relaxed(hdr + Int32(12))
                scale = ld_shared_f32(hdr + Int32(16))
                row_scales = self._ws_header_row_scales(hdr)
                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = Float32(0.0)
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(2):
                    occupied = Int32(2)
                for active in cutlass.range_constexpr(1, 3):
                    if occupied == Int32(active):
                        if tier == Int32(0):
                            step, blk = self._ws_kloop_syav_wide512(
                                0, active, self.hidden_size, acc, zacc, base, tid, step, blk, ti
                            )
                        else:
                            step, blk = self._ws_kloop_syav_wide512(
                                1, active, self.hidden_size, acc, zacc, base, tid, step, blk, ti
                            )
                        if nt < half_tiles:
                            self._ws_store_gate_wide512(
                                active, acc, tid, base, valid, scale, row_scales
                            )
                        else:
                            self._ws_store_fused_up_wide512(
                                active, acc, tid, base, hdr, nt - half_tiles, valid, scale,
                                c_out, intermediate_rotations, row_scales,
                            )
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)

    # ==================================================================
    # WEAPON 2: L2-resident sliced in-kernel exact bitwise FC2 + topk_sum
    # ==================================================================

    @cute.jit
    def _ws_issue_a_fc2_evict(
        self,
        a_src: cute.Tensor,
        rows: cute.Tensor,
        base: Int32,
        slot: Int32,
        kblock: Int32,
        ptid: Int32,
        bar: Int32,
    ):
        c = ptid & Int32(15)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        evict_pol = create_l2_evict_first_policy()
        for i in cutlass.range_constexpr(self.ws_m // 8):
            r = (ptid >> Int32(4)) + Int32(8 * i)
            row_off = rows[i]
            src_idx = row_off + kblock * Int32(128)
            if row_off < Int32(0):
                src_idx = Int32(0)
            dst = a_slot + r * Int32(256) + ((c & Int32(8)) | ((c & Int32(7)) ^ (r & Int32(7)))) * Int32(16)
            src = get_ptr_as_int64(a_src, src_idx)
            if cutlass.const_expr(self.ws_fc2_evict_act):
                _cp_async4_pred_l2hint(dst, src, (row_off >= Int32(0)).to(Int32), evict_pol)
            else:
                cp_async4_shared_global_pred(dst, src, (row_off >= Int32(0)).to(Int32))
        _cp_async_mbar_arrive_noinc(bar)

    @cute.jit
    def _ws_next_claim_fc2_slice(
        self,
        slice_idx: Int32,
        j: Int32,
        nclaimed: Int32,
        route_blocks: Int32,
        nt_group: cutlass.Constexpr[int],
        n_tiles_full: Int32,
        claim_base: Int32,
        counter_addr: Int64,
        ptid: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
    ):
        meta = (
            n_tiles_full, block_expert_ids, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_fc2_experts, tier1_fc2_experts,
            tier0_fc2_experts, tier1_fc2_experts,
        )
        nt_start = slice_idx * Int32(nt_group)
        slice_total = route_blocks * Int32(nt_group)
        slot = claim_base + (j % Int32(_CLAIM_SLOTS)) * Int32(4)
        if j >= nclaimed:
            if ptid == Int32(0):
                c = slice_total
                found = Int32(0)
                raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                while found == Int32(0):
                    if raw_k >= slice_total:
                        c = slice_total
                        found = Int32(1)
                    else:
                        if cutlass.const_expr(self.ws_bidir_claim):
                            raw_rb = raw_k // Int32(nt_group)
                            c_nt_loc = raw_k - raw_rb * Int32(nt_group)
                            half_rb = raw_rb >> Int32(1)
                            c_rb = cutlass.select_(
                                (raw_rb & Int32(1)) == Int32(0),
                                half_rb,
                                route_blocks - Int32(1) - half_rb,
                            )
                        else:
                            c_rb = raw_k // Int32(nt_group)
                            c_nt_loc = raw_k - c_rb * Int32(nt_group)
                        c_full = c_rb * n_tiles_full + nt_start + c_nt_loc
                        _rb, _nt, _comb, c_tier, _loc = self._ws_tile_meta(False, c_full, *meta)
                        if c_tier >= Int32(0):
                            c = c_rb * Int32(nt_group) + c_nt_loc
                            found = Int32(1)
                        else:
                            raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                st_shared_i32(slot, c)
            _producer_bar_sync()
            nclaimed = j + Int32(1)
        t_loc = ld_shared_i32_relaxed(slot)
        j += Int32(1)
        rb = Int32(0)
        nt = Int32(0)
        combined = Int32(0)
        tier = Int32(-1)
        local = Int32(0)
        if t_loc < slice_total:
            rb_loc = t_loc // Int32(nt_group)
            nt_loc = t_loc - rb_loc * Int32(nt_group)
            t_full = rb_loc * n_tiles_full + nt_start + nt_loc
            rb, nt, combined, tier, local = self._ws_tile_meta(False, t_full, *meta)
        return j, nclaimed, t_loc, rb, nt, combined, tier, local

    @cute.jit
    def _ws_producer_fc2_slice(
        self,
        slice_idx: Int32,
        base: Int32,
        ptid: Int32,
        active_m: Int32,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        workspace: cute.Tensor,
    ):
        k_size = self.intermediate_size
        n_total = self.hidden_size
        nt_group = self.ws_fc2_nt_group
        lane = ptid & Int32(31)
        n_tiles_full = Int32(n_total // self.ws_n)
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
        slice_total = route_blocks * Int32(nt_group)
        live = active_m * Int32(self.top_k)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks_per_tile = Int32(k_size // 128)
        c_units = Int32(k_size // 64)
        total_experts = tier0_num_experts + tier1_num_experts
        claim_base = base + Int32(self.ws_claim_off)
        counter_addr = get_ptr_as_int64(workspace, Int64(_WS_FC2_CLAIM_OFF) + Int64(slice_idx))

        claim_args = (
            route_blocks, nt_group, n_tiles_full, claim_base, counter_addr, ptid,
            block_expert_ids, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_fc2_experts, tier1_fc2_experts,
        )
        nclaimed = Int32(0)

        # Weight cursor & prologue.
        jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim_fc2_slice(
            slice_idx, Int32(0), nclaimed, *claim_args
        )
        cu = Int32(0)
        crow0 = Int64(0)
        cstride = Int64(0)
        crow_bytes = Int32(0)
        clast = Int32(0)
        if ct < slice_total and ptid == Int32(0):
            crow0, cstride, crow_bytes = self._ws_weight_row(
                False, n_total, k_size, cnt, n_tiles_full, clocal, ctier, t0_w, t1_w,
                tier0_fc2_experts, tier1_fc2_experts, _ccomb, descriptor_map, total_experts,
            )
            clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)

        bc_issued = Int32(0)
        for i in cutlass.range_constexpr(nc):
            if ct < slice_total:
                if ptid == Int32(0):
                    self._ws_issue_bc(base, Int32(i), cu, crow0, cstride, crow_bytes, clast, ctier)
                bc_issued += Int32(1)
                cu += Int32(1)
                if cu == c_units:
                    cu = Int32(0)
                    jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim_fc2_slice(
                        slice_idx, jc, nclaimed, *claim_args
                    )
                    if ct < slice_total and ptid == Int32(0):
                        crow0, cstride, crow_bytes = self._ws_weight_row(
                            False, n_total, k_size, cnt, n_tiles_full, clocal, ctier, t0_w, t1_w,
                            tier0_fc2_experts, tier1_fc2_experts, _ccomb, descriptor_map, total_experts,
                        )
                        clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)

        # Input-row cursor & prologue.
        rows = cute.make_rmem_tensor((self.ws_m // 8,), Int32)
        ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim_fc2_slice(
            slice_idx, Int32(0), nclaimed, *claim_args
        )
        ab = Int32(0)
        prev_arb = Int32(-1)
        if at < slice_total:
            self._ws_load_rows(False, k_size, rows, packed_route_indices, arb, ptid, live, a_src)
            prev_arb = arb
        a_issued = Int32(0)
        a_bar_base = Int32(self.ws_bar_a_full)
        for i in cutlass.range_constexpr(na):
            if at < slice_total:
                self._ws_issue_a_fc2_evict(
                    a_src, rows, base, Int32(i), ab, ptid,
                    base + a_bar_base + Int32(i * _BARRIER_BYTES),
                )
                a_issued += Int32(1)
                ab += Int32(1)
                if ab == blocks_per_tile:
                    ab = Int32(0)
                    ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim_fc2_slice(
                        slice_idx, ja, nclaimed, *claim_args
                    )
                    if at < slice_total and arb != prev_arb:
                        self._ws_load_rows(
                            False, k_size, rows, packed_route_indices, arb, ptid, live, a_src
                        )
                        prev_arb = arb

        # Block cursor.
        jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim_fc2_slice(
            slice_idx, Int32(0), nclaimed, *claim_args
        )
        blk = Int32(0)
        ti = Int32(0)
        while dt < slice_total:
            dvalid = Int32(0)
            if ptid < Int32(32):
                dvalid = self._ws_valid_rows(packed_route_indices, drb, live, lane)
            scale = cutlass.select_(
                dtier == Int32(1),
                Float32(self.tier1.fc2.fitq_output_unit),
                Float32(self.tier0.fc2.fitq_output_unit),
            )
            row_scales = Int64(0)
            if ptid == Int32(0):
                row_scales = cutlass.select_(
                    dtier == Int32(1),
                    self._ws_fitq_row_scales(False, n_total, t1_global, dlocal, dnt),
                    self._ws_fitq_row_scales(False, n_total, t0_global, dlocal, dnt),
                )
            self._ws_publish_tile(
                base, ti, dvalid, drb, dnt - slice_idx * Int32(nt_group), dtier, scale,
                packed_route_indices, live, ptid, Int32(k_size), Int32(n_total), False,
                dcomb, False, row_scales,
            )
            ti += Int32(1)
            b = Int32(0)
            while b < blocks_per_tile:
                if blk >= Int32(1):
                    if ct < slice_total:
                        fill = bc_issued % Int32(nc)
                        if ptid == Int32(0):
                            _mbar_wait(
                                base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                            )
                            self._ws_issue_bc(base, fill, cu, crow0, cstride, crow_bytes, clast, ctier)
                        bc_issued += Int32(1)
                        cu += Int32(1)
                        if cu == c_units:
                            cu = Int32(0)
                            jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = (
                                self._ws_next_claim_fc2_slice(slice_idx, jc, nclaimed, *claim_args)
                            )
                            if ct < slice_total and ptid == Int32(0):
                                crow0, cstride, crow_bytes = self._ws_weight_row(
                                    False, n_total, k_size, cnt, n_tiles_full, clocal, ctier,
                                    t0_w, t1_w, tier0_fc2_experts, tier1_fc2_experts,
                                    _ccomb, descriptor_map, total_experts,
                                )
                                clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)
                    if at < slice_total:
                        fill = a_issued % Int32(na)
                        _mbar_wait(
                            base + Int32(self.ws_bar_a_empty) + fill * Int32(_BARRIER_BYTES),
                            ((a_issued // Int32(na)) & Int32(1)) ^ Int32(1),
                        )
                        self._ws_issue_a_fc2_evict(
                            a_src, rows, base, fill, ab, ptid,
                            base + a_bar_base + fill * Int32(_BARRIER_BYTES),
                        )
                        a_issued += Int32(1)
                        ab += Int32(1)
                        if ab == blocks_per_tile:
                            ab = Int32(0)
                            ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = (
                                self._ws_next_claim_fc2_slice(slice_idx, ja, nclaimed, *claim_args)
                            )
                            if at < slice_total and arb != prev_arb:
                                self._ws_load_rows(
                                    False, k_size, rows, packed_route_indices, arb, ptid, live, a_src
                                )
                                prev_arb = arb
                    if ct < slice_total:
                        fill = bc_issued % Int32(nc)
                        if ptid == Int32(0):
                            _mbar_wait(
                                base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                            )
                            self._ws_issue_bc(base, fill, cu, crow0, cstride, crow_bytes, clast, ctier)
                        bc_issued += Int32(1)
                        cu += Int32(1)
                        if cu == c_units:
                            cu = Int32(0)
                            jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = (
                                self._ws_next_claim_fc2_slice(slice_idx, jc, nclaimed, *claim_args)
                            )
                            if ct < slice_total and ptid == Int32(0):
                                crow0, cstride, crow_bytes = self._ws_weight_row(
                                    False, n_total, k_size, cnt, n_tiles_full, clocal, ctier,
                                    t0_w, t1_w, tier0_fc2_experts, tier1_fc2_experts,
                                    _ccomb, descriptor_map, total_experts,
                                )
                                clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)
                blk += Int32(1)
                b += Int32(1)
            jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim_fc2_slice(
                slice_idx, jd, nclaimed, *claim_args
            )
        self._ws_publish_tile(
            base, ti, Int32(-1), Int32(0), Int32(0), Int32(0), Float32(0.0),
            packed_route_indices, live, ptid, Int32(0), Int32(0), True,
        )

    @cute.jit
    def _ws_store_fc2_slice_l2(
        self,
        active: cutlass.Constexpr,
        slice_cols: cutlass.Constexpr[int],
        acc,
        tid: Int32,
        hdr: Int32,
        nt_local: Int32,
        valid: Int32,
        scale: Float32,
        fc2_buf: cute.Tensor,
        row_scales: Int64,
    ):
        """Exact FP16 store to L2-pinned ``fc2_slice[route, col_local]`` (never evict_first)."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        mb_count = self.ws_mb
        col_local = nt_local * Int32(self.ws_n) + cw * Int32(32) + Int32(8) * q
        sc_base = cw * Int32(32) + Int32(2) * q
        fitq_sc = []
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = f16x2_to_f32x2(
                ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )
            fitq_sc.append((rs0 * scale, rs1 * scale))
        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                    row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                    w = []
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o0 = (((0 * mb_count + mb) * 2 + jj) * 2 + h) * 4 + 2 * rh
                            o1 = (((1 * mb_count + mb) * 2 + jj) * 2 + h) * 4 + 2 * rh
                            v0 = acc[o0][0] + acc[o1][0]
                            v1 = acc[o0 + 1][0] + acc[o1 + 1][0]
                            sc0, sc1 = fitq_sc[2 * jj + h]
                            w.append(Int32(pack_f32x2_to_f16x2(v0 * sc0, v1 * sc1)))
                    w = self._ws_transpose_4_f16x2(w, b0, b1)
                    if row < valid:
                        route = ld_shared_i32_relaxed(
                            hdr + Int32(4 * _TILE_HEADER_WORDS) + row * Int32(4)
                        )
                        out_ptr = get_ptr_as_int64(
                            fc2_buf, Int64(route) * Int64(slice_cols) + Int64(col_local)
                        )
                        st_global_v4_u32(
                            out_ptr, Uint32(w[0]), Uint32(w[1]), Uint32(w[2]), Uint32(w[3])
                        )

    @cute.jit
    def _ws_consumer_fc2_slice(
        self,
        base: Int32,
        tid: Int32,
        fc2_buf: cute.Tensor,
    ):
        k_size = self.intermediate_size
        slice_cols = self.ws_fc2_slice_cols
        n_acc = 2 * self.ws_mb * 2 * 2 * 4
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
        z_regs = 2 if self.ws_consumer_warps >= 2 * self.ws_mb else 4
        zacc = [cute.make_rmem_tensor((1,), Float32) for _ in range(z_regs)]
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
            hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_tile_slot)
            valid = ld_shared_i32_relaxed(hdr)
            if valid < Int32(0):
                done = Int32(1)
            else:
                nt_local = ld_shared_i32_relaxed(hdr + Int32(8))
                tier = ld_shared_i32_relaxed(hdr + Int32(12))
                scale = ld_shared_f32(hdr + Int32(16))
                row_scales = self._ws_header_row_scales(hdr)
                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = Float32(0.0)
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)
                for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                    if occupied == Int32(active):
                        if tier == Int32(0):
                            step, blk = self._ws_kloop_syav(
                                0, active, Int32(k_size), acc, zacc, base, tid, step, blk, ti
                            )
                        else:
                            step, blk = self._ws_kloop_syav(
                                1, active, Int32(k_size), acc, zacc, base, tid, step, blk, ti
                            )
                        self._ws_store_fc2_slice_l2(
                            active, slice_cols, acc, tid, hdr, nt_local, valid, scale,
                            fc2_buf, row_scales,
                        )
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)

    @cute.jit
    def _syav_finalize_fc2_slice(
        self,
        slice_idx: Int32,
        fc2_buf: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        down_svh: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        active_m: Int32,
        tid: Int32,
        bidx: Int32,
        gdim: Int32,
    ):
        """Cooperative exact bitwise top-k H128*svh*wt over L2-hot ``fc2_slice``."""
        slice_cols = self.ws_fc2_slice_cols
        slice_h128 = slice_cols // 128
        h128_base = slice_idx * Int32(slice_h128)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        warps_per_cta = self.ws_consumer_warps
        total_warps = gdim * Int32(warps_per_cta)
        total_units = active_m * Int32(slice_h128)
        evict_pol = create_l2_evict_first_policy()

        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        topk = self.top_k
        u = bidx * Int32(warps_per_cta) + warp
        while u < total_units:
            token = u // Int32(slice_h128)
            h_loc = u - token * Int32(slice_h128)
            col0_loc = h_loc * Int32(128) + lane * Int32(4)
            col0_glb = (h128_base + h_loc) * Int32(128) + lane * Int32(4)

            my_valid = Int32(0)
            my_expert = Int32(0)
            my_weight = Float32(0.0)
            if lane < Int32(topk):
                row_l = Int64(token) * Int64(topk) + Int64(lane)
                raw_ex = raw_topk_ids[row_l].to(Int32)
                in_map = (raw_ex >= Int32(0) and raw_ex < route_num_experts).to(Int32)
                safe_raw = cutlass.select_(in_map != Int32(0), raw_ex, Int32(0))
                ex = _ld_global_nc_i32_pred(
                    get_ptr_as_int64(global_to_combined, Int64(safe_raw)), in_map
                )
                if in_map == Int32(0):
                    ex = Int32(-1)
                if ex >= Int32(0) and ex < weight_num_experts:
                    my_valid = Int32(1)
                    my_expert = ex
                    my_weight = topk_weights[row_l].to(Float32)

            valid_mask = _vote_ballot_u32(my_valid)
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)
            base_row0 = Int64(token) * Int64(topk * slice_cols) + Int64(col0_loc)

            r = Int32(0)
            while r < Int32(topk):
                v_r = Int32((valid_mask >> Uint32(r)) & Uint32(1))
                row_r = base_row0 + Int64(r) * Int64(slice_cols)
                p01, p23 = _ld_global_nc_v2_u32_evict_first_pred_barrier(
                    get_ptr_as_int64(fc2_buf, row_r), v_r, evict_pol
                )
                if cutlass.const_expr(self.broadcast_svh):
                    s_r = Int64(col0_glb)
                else:
                    ex_r = cute.arch.shuffle_sync(my_expert, r)
                    s_r = Int64(ex_r) * Int64(self.hidden_size) + Int64(col0_glb)
                sp01, sp23 = _ld_global_nc_v2_u32_pred(
                    get_ptr_as_int64(down_svh, s_r), v_r
                )
                w_r = cute.arch.shuffle_sync(my_weight, r)
                v0, v1 = f16x2_to_f32x2(p01)
                v2, v3 = f16x2_to_f32x2(p23)
                h0, h1, h2, h3 = self.driver._had128_quad_branchless(
                    v0, v1, v2, v3, sg0, sg1, sg2, sg3, sg4
                )
                s0, s1 = f16x2_to_f32x2(sp01)
                s2, s3 = f16x2_to_f32x2(sp23)
                acc0 = acc0 + (h0 * s0) * w_r
                acc1 = acc1 + (h1 * s1) * w_r
                acc2 = acc2 + (h2 * s2) * w_r
                acc3 = acc3 + (h3 * s3) * w_r
                r += Int32(1)

            out_base = Int64(token) * Int64(self.hidden_size) + Int64(col0_glb)
            if cutlass.const_expr(self.full_rotation_output_bf16):
                st_global_v2_u32_l2hint(
                    get_ptr_as_int64(output_flat, out_base),
                    _pack_f32x2_to_bf16x2_exact(acc0, acc1),
                    _pack_f32x2_to_bf16x2_exact(acc2, acc3),
                    evict_pol,
                )
            else:
                _st_global_v4_f32_l2hint(
                    get_ptr_as_int64(output_flat, out_base),
                    acc0, acc1, acc2, acc3,
                    evict_pol,
                )
            u += total_warps

    @cute.kernel
    def ws_fc2_sliced_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        fc2_buf: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        down_svh: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        route_num_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())
        weight_num_experts = tier0_num_experts + tier1_num_experts

        # Keep producer (88 regs) and consumer (208 regs) CFG branches strictly
        # disjoint across all slices so setmaxnreg applies cleanly with STACK=0.
        if tid >= Int32(self.ws_consumer_slots):
            if cutlass.const_expr(self.ws_setmaxnreg):
                cute.arch.warpgroup_reg_dealloc(_PRODUCER_REGS)
            ptid = tid - Int32(self.ws_consumer_slots)
            s = Int32(0)
            while s < Int32(self.ws_fc2_n_slices):
                if ptid == Int32(0):
                    for st in cutlass.range_constexpr(self.ws_a_stages):
                        _mbar_init(base + Int32(self.ws_bar_a_raw + 8 * st), Int32(_PRODUCER_THREADS))
                        _mbar_init(base + Int32(self.ws_bar_a_full + 8 * st), Int32(_PRODUCER_THREADS))
                        _mbar_init(
                            base + Int32(self.ws_bar_a_empty + 8 * st), Int32(self.ws_consumer_threads)
                        )
                    for st in cutlass.range_constexpr(self.ws_bc_stages):
                        _mbar_init(base + Int32(self.ws_bar_bc_full + 8 * st), Int32(1))
                        _mbar_init(
                            base + Int32(self.ws_bar_bc_empty + 8 * st), Int32(self.ws_consumer_threads)
                        )
                    for st in cutlass.range_constexpr(_TILE_STAGES):
                        _mbar_init(base + Int32(self.ws_bar_t_full + 8 * st), Int32(_PRODUCER_THREADS))
                        _mbar_init(
                            base + Int32(self.ws_bar_t_empty + 8 * st), Int32(self.ws_consumer_threads)
                        )
                    _fence_mbar_init()
                cute.arch.sync_threads()

                self._ws_producer_fc2_slice(
                    s, base, ptid, active_m,
                    a_src, t0_w, t1_w, t0_global, t1_global,
                    packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
                    tier0_num_experts, tier1_num_experts, tier0_fc2_experts, tier1_fc2_experts,
                    workspace,
                )

                cute.arch.sync_threads()
                if ptid == Int32(0):
                    _fence_acq_rel_gpu()
                    gemm_done_addr = get_ptr_as_int64(workspace, Int64(_WS_FC2_GEMM_DONE_OFF) + Int64(s))
                    _atom_add_acq_rel_gpu(gemm_done_addr, Int32(1))
                    while _ld_global_acquire_gpu_i32(gemm_done_addr) < Int32(gdim):
                        _nanosleep(Int32(32))
                cute.arch.sync_threads()

                if cutlass.const_expr(self.ws_fc2_n_slices > 1):
                    if s + Int32(1) < Int32(self.ws_fc2_n_slices):
                        cute.arch.sync_threads()
                        if ptid == Int32(0):
                            fin_done_addr = get_ptr_as_int64(workspace, Int64(_WS_FC2_FIN_DONE_OFF) + Int64(s))
                            _atom_add_acq_rel_gpu(fin_done_addr, Int32(1))
                            while _ld_global_acquire_gpu_i32(fin_done_addr) < Int32(gdim):
                                _nanosleep(Int32(32))
                        cute.arch.sync_threads()
                s += Int32(1)
        else:
            if cutlass.const_expr(self.ws_setmaxnreg):
                cute.arch.warpgroup_reg_alloc(_CONSUMER_REGS)
            s = Int32(0)
            while s < Int32(self.ws_fc2_n_slices):
                cute.arch.sync_threads()
                if tid < Int32(self.ws_consumer_threads):
                    self._ws_consumer_fc2_slice(base, tid, fc2_buf)
                cute.arch.sync_threads()
                cute.arch.sync_threads()
                if tid < Int32(self.ws_consumer_threads):
                    self._syav_finalize_fc2_slice(
                        s, fc2_buf, output_flat, topk_weights, raw_topk_ids, global_to_combined,
                        down_svh, weight_num_experts, route_num_experts, active_m,
                        tid, Int32(bidx), Int32(gdim),
                    )
                if cutlass.const_expr(self.ws_fc2_n_slices > 1):
                    if s + Int32(1) < Int32(self.ws_fc2_n_slices):
                        cute.arch.sync_threads()
                        cute.arch.sync_threads()
                s += Int32(1)

    # ==================================================================
    # WEAPON 3: 32x512 non-sliced FC2 for large M (halves activated loads)
    # ==================================================================

    @cute.jit
    def _ws_tile_meta_fc2_wide512(
        self,
        t: Int32,
        n_tiles: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
    ):
        rb_sub = t // n_tiles
        nt = t - rb_sub * n_tiles
        rb = (rb_sub >> Int32(1)) if cutlass.const_expr(self.ws_cur_sub_blocks == 2) else rb_sub
        combined = block_expert_ids[rb].to(Int32)
        total = tier0_num_experts + tier1_num_experts
        tier = Int32(-1)
        local = Int32(0)
        if combined >= Int32(0) and combined < total:
            descriptor = descriptor_map[Int32(2) * total + combined].to(Int32)
            if descriptor >= Int32(0):
                d_tier = descriptor >> Int32(self.descriptor_bits)
                d_local = descriptor & Int32((1 << self.descriptor_bits) - 1)
                if d_tier == Int32(0) and d_local < tier0_fc2_experts:
                    tier = Int32(0)
                    local = d_local
                if d_tier == Int32(1) and d_local < tier1_fc2_experts:
                    tier = Int32(1)
                    local = d_local
        return rb_sub, nt, combined, tier, local

    @cute.jit
    def _ws_next_claim_fc2_wide512(
        self,
        j: Int32,
        nclaimed: Int32,
        total_tiles: Int32,
        claim_base: Int32,
        counter_addr: Int64,
        ptid: Int32,
        n_tiles: Int32,
        packed_route_indices: cute.Tensor,
        live: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
    ):
        meta = (
            n_tiles, block_expert_ids, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_fc2_experts, tier1_fc2_experts,
        )
        slot = claim_base + (j % Int32(_CLAIM_SLOTS)) * Int32(4)
        if j >= nclaimed:
            if ptid == Int32(0):
                c = total_tiles
                found = Int32(0)
                rb_sub_lim = total_tiles // n_tiles
                raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                while found == Int32(0):
                    if raw_k >= total_tiles:
                        c = total_tiles
                        found = Int32(1)
                    else:
                        raw_rb = raw_k // n_tiles
                        c_nt = raw_k - raw_rb * n_tiles
                        half_rb = raw_rb >> Int32(1)
                        c_rb_map = cutlass.select_(
                            (raw_rb & Int32(1)) == Int32(0),
                            half_rb,
                            rb_sub_lim - Int32(1) - half_rb,
                        )
                        sb_ok = Int32(1)
                        if cutlass.const_expr(self.ws_cur_sub_blocks == 2):
                            if (c_rb_map & Int32(1)) != Int32(0):
                                first_idx = packed_route_indices[c_rb_map * Int32(32)].to(Int32)
                                sb_ok = (first_idx < live).to(Int32)
                        c_tile = c_rb_map * n_tiles + c_nt
                        tile_ok = sb_ok
                        if tile_ok != Int32(0):
                            _crb, _cnt, _ccomb, c_tier, _cloc = self._ws_tile_meta_fc2_wide512(
                                c_tile, *meta
                            )
                            tile_ok = (c_tier >= Int32(0)).to(Int32)
                        if tile_ok != Int32(0):
                            c = c_tile
                            found = Int32(1)
                        else:
                            raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                st_shared_i32(slot, c)
            _producer_bar_sync()
            nclaimed = j + Int32(1)
        t = ld_shared_i32_relaxed(slot)
        j += Int32(1)
        rb_sub = Int32(0)
        nt = Int32(0)
        combined = Int32(0)
        tier = Int32(-1)
        local = Int32(0)
        if t < total_tiles:
            rb_sub, nt, combined, tier, local = self._ws_tile_meta_fc2_wide512(t, *meta)
        return j, nclaimed, t, rb_sub, nt, combined, tier, local

    @cute.jit
    def _ws_load_rows_fc2_32(
        self,
        k_size: cutlass.Constexpr,
        rows: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb_sub: Int32,
        ptid: Int32,
        live: Int32,
    ):
        c_off = Int64((ptid & Int32(15)) * Int32(8))
        for i in cutlass.range_constexpr(4):
            r = (ptid >> Int32(4)) + Int32(8 * i)
            idx = packed_route_indices[rb_sub * Int32(32) + r].to(Int32)
            row_off = Int64(-1)
            if idx < live:
                row_off = Int64(idx) * Int64(k_size) + c_off
            rows[i] = row_off

    @cute.jit
    def _ws_issue_a_fc2_32(
        self,
        a_src: cute.Tensor,
        rows: cute.Tensor,
        base: Int32,
        slot: Int32,
        kblock: Int32,
        ptid: Int32,
        bar: Int32,
    ):
        c = ptid & Int32(15)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        k_off = Int64(kblock) * Int64(128)
        for i in cutlass.range_constexpr(4):
            r = (ptid >> Int32(4)) + Int32(8 * i)
            row_off = rows[i]
            src_idx = row_off + k_off
            if row_off < Int64(0):
                src_idx = Int64(0)
            cp_async4_shared_global_pred(
                a_slot + r * Int32(256) + ((c & Int32(8)) | ((c & Int32(7)) ^ (r & Int32(7)))) * Int32(16),
                get_ptr_as_int64(a_src, src_idx),
                (row_off >= Int64(0)).to(Int32),
            )
        _cp_async_mbar_arrive_noinc(bar)

    @cute.jit
    def _ws_producer_fc2_wide512(
        self,
        base: Int32,
        ptid: Int32,
        grid: Int32,
        active_m: Int32,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        workspace: cute.Tensor,
    ):
        k_size = self.intermediate_size
        n_total = self.hidden_size
        lane = ptid & Int32(31)
        n_tiles = Int32(n_total // 512)
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
        total_tiles = route_blocks * Int32(self.ws_cur_sub_blocks) * n_tiles
        live = active_m * Int32(self.top_k)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks_per_tile = Int32(k_size // 128)
        c_units = Int32(k_size // 64)
        total_experts = tier0_num_experts + tier1_num_experts
        claim_base = base + Int32(self.ws_claim_off)
        counter_addr = get_ptr_as_int64(workspace, Int32(0))

        claim_args = (
            total_tiles, claim_base, counter_addr, ptid, n_tiles,
            packed_route_indices, live, block_expert_ids, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_fc2_experts, tier1_fc2_experts,
        )
        nclaimed = Int32(0)

        # Weight cursor & prologue.
        jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim_fc2_wide512(
            Int32(0), nclaimed, *claim_args
        )
        cu = Int32(0)
        crow0 = Int64(0)
        cstride = Int64(0)
        crow_bytes = Int32(0)
        clast = Int32(0)
        if ct < total_tiles and ptid == Int32(0):
            crow0, cstride, crow_bytes = self._ws_weight_row(
                False, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                tier0_fc2_experts, tier1_fc2_experts, _ccomb, descriptor_map, total_experts,
            )
            clast = self._ws_last_block_wide512(
                block_expert_ids, packed_route_indices, _crb, route_blocks, live
            )

        bc_issued = Int32(0)
        for i in cutlass.range_constexpr(nc):
            if ct < total_tiles:
                if ptid == Int32(0):
                    self._ws_issue_bc(base, Int32(i), cu, crow0, cstride, crow_bytes, clast, ctier)
                bc_issued += Int32(1)
                cu += Int32(1)
                if cu == c_units:
                    cu = Int32(0)
                    jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim_fc2_wide512(
                        jc, nclaimed, *claim_args
                    )
                    if ct < total_tiles and ptid == Int32(0):
                        crow0, cstride, crow_bytes = self._ws_weight_row(
                            False, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                            tier0_fc2_experts, tier1_fc2_experts, _ccomb, descriptor_map, total_experts,
                        )
                        clast = self._ws_last_block_wide512(
                            block_expert_ids, packed_route_indices, _crb, route_blocks, live
                        )

        # Input-row cursor & prologue (direct cp.async to ws_bar_a_full, no rotation).
        rows = cute.make_rmem_tensor((4,), Int64)
        ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim_fc2_wide512(
            Int32(0), nclaimed, *claim_args
        )
        ab = Int32(0)
        prev_arb = Int32(-1)
        if at < total_tiles:
            self._ws_load_rows_fc2_32(k_size, rows, packed_route_indices, arb, ptid, live)
            prev_arb = arb
        a_issued = Int32(0)
        a_bar_base = Int32(self.ws_bar_a_full)
        for i in cutlass.range_constexpr(na):
            if at < total_tiles:
                self._ws_issue_a_fc2_32(
                    a_src, rows, base, Int32(i), ab, ptid,
                    base + a_bar_base + Int32(i * _BARRIER_BYTES),
                )
                a_issued += Int32(1)
                ab += Int32(1)
                if ab == blocks_per_tile:
                    ab = Int32(0)
                    ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim_fc2_wide512(
                        ja, nclaimed, *claim_args
                    )
                    if at < total_tiles and arb != prev_arb:
                        self._ws_load_rows_fc2_32(k_size, rows, packed_route_indices, arb, ptid, live)
                        prev_arb = arb

        # Block cursor.
        jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim_fc2_wide512(
            Int32(0), nclaimed, *claim_args
        )
        blk = Int32(0)
        ti = Int32(0)
        while dt < total_tiles:
            dvalid = Int32(0)
            if ptid < Int32(32):
                dvalid = self._ws_valid_rows_32(packed_route_indices, drb, live, lane)
            scale = cutlass.select_(
                dtier == Int32(1),
                Float32(self.tier1.fc2.fitq_output_unit),
                Float32(self.tier0.fc2.fitq_output_unit),
            )
            row_scales = Int64(0)
            if ptid == Int32(0):
                row_scales = cutlass.select_(
                    dtier == Int32(1),
                    self._ws_fitq_row_scales(False, n_total, t1_global, dlocal, dnt),
                    self._ws_fitq_row_scales(False, n_total, t0_global, dlocal, dnt),
                )
            self._ws_publish_tile_32(
                base, ti, dvalid, drb, dnt, dtier, scale,
                packed_route_indices, live, ptid, False, dcomb, row_scales,
            )
            ti += Int32(1)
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
                            self._ws_issue_bc(base, fill, cu, crow0, cstride, crow_bytes, clast, ctier)
                        bc_issued += Int32(1)
                        cu += Int32(1)
                        if cu == c_units:
                            cu = Int32(0)
                            jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = (
                                self._ws_next_claim_fc2_wide512(jc, nclaimed, *claim_args)
                            )
                            if ct < total_tiles and ptid == Int32(0):
                                crow0, cstride, crow_bytes = self._ws_weight_row(
                                    False, n_total, k_size, cnt, n_tiles, clocal, ctier,
                                    t0_w, t1_w, tier0_fc2_experts, tier1_fc2_experts,
                                    _ccomb, descriptor_map, total_experts,
                                )
                                clast = self._ws_last_block_wide512(
                                    block_expert_ids, packed_route_indices, _crb, route_blocks, live
                                )
                    if at < total_tiles:
                        fill = a_issued % Int32(na)
                        _mbar_wait(
                            base + Int32(self.ws_bar_a_empty) + fill * Int32(_BARRIER_BYTES),
                            ((a_issued // Int32(na)) & Int32(1)) ^ Int32(1),
                        )
                        self._ws_issue_a_fc2_32(
                            a_src, rows, base, fill, ab, ptid,
                            base + a_bar_base + fill * Int32(_BARRIER_BYTES),
                        )
                        a_issued += Int32(1)
                        ab += Int32(1)
                        if ab == blocks_per_tile:
                            ab = Int32(0)
                            ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = (
                                self._ws_next_claim_fc2_wide512(ja, nclaimed, *claim_args)
                            )
                            if at < total_tiles and arb != prev_arb:
                                self._ws_load_rows_fc2_32(
                                    k_size, rows, packed_route_indices, arb, ptid, live
                                )
                                prev_arb = arb
                    if ct < total_tiles:
                        fill = bc_issued % Int32(nc)
                        if ptid == Int32(0):
                            _mbar_wait(
                                base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                            )
                            self._ws_issue_bc(base, fill, cu, crow0, cstride, crow_bytes, clast, ctier)
                        bc_issued += Int32(1)
                        cu += Int32(1)
                        if cu == c_units:
                            cu = Int32(0)
                            jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = (
                                self._ws_next_claim_fc2_wide512(jc, nclaimed, *claim_args)
                            )
                            if ct < total_tiles and ptid == Int32(0):
                                crow0, cstride, crow_bytes = self._ws_weight_row(
                                    False, n_total, k_size, cnt, n_tiles, clocal, ctier,
                                    t0_w, t1_w, tier0_fc2_experts, tier1_fc2_experts,
                                    _ccomb, descriptor_map, total_experts,
                                )
                                clast = self._ws_last_block_wide512(
                                    block_expert_ids, packed_route_indices, _crb, route_blocks, live
                                )
                blk += Int32(1)
                b += Int32(1)
            jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim_fc2_wide512(
                jd, nclaimed, *claim_args
            )

        self._ws_publish_tile_32(
            base, ti, Int32(-1), Int32(0), Int32(0), Int32(0), Float32(0.0),
            packed_route_indices, live, ptid, True, Int32(0), Int64(0),
        )
        if ptid == Int32(0):
            done_addr = get_ptr_as_int64(workspace, Int32(1))
            if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                _st_relaxed_gpu_u32(counter_addr, Int32(0))
                _st_relaxed_gpu_u32(done_addr, Int32(0))

    @cute.jit
    def _ws_store_fc2_wide512(
        self,
        active: cutlass.Constexpr,
        acc,
        tid: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: Float32,
        c_out: cute.Tensor,
        row_scales: Int64,
    ):
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        n_total = self.hidden_size
        store_policy = create_l2_evict_first_policy()
        for half_jj in cutlass.range_constexpr(2):
            col = nt * Int32(512) + cw * Int32(64) + Int32(32 * half_jj) + Int32(8) * q
            sc_base = cw * Int32(64) + Int32(32 * half_jj) + Int32(2) * q
            fitq_sc = []
            for w_idx in cutlass.range_constexpr(4):
                rs0, rs1 = f16x2_to_f32x2(
                    ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
                )
                fitq_sc.append((rs0 * scale, rs1 * scale))
            for mb in cutlass.range_constexpr(active):
                for rh in cutlass.range_constexpr(2):
                    if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                        row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                        w = []
                        for j_loc in cutlass.range_constexpr(2):
                            jj = 2 * half_jj + j_loc
                            for h in cutlass.range_constexpr(2):
                                o0 = (((0 * 2 + mb) * 4 + jj) * 2 + h) * 4 + 2 * rh
                                o1 = (((1 * 2 + mb) * 4 + jj) * 2 + h) * 4 + 2 * rh
                                v0 = acc[o0][0] + acc[o1][0]
                                v1 = acc[o0 + 1][0] + acc[o1 + 1][0]
                                sc0, sc1 = fitq_sc[2 * j_loc + h]
                                w.append(Int32(pack_f32x2_to_f16x2(v0 * sc0, v1 * sc1)))
                        w = self._ws_transpose_4_f16x2(w, b0, b1)
                        if row < valid:
                            route = ld_shared_i32_relaxed(
                                hdr + Int32(4 * _TILE_HEADER_WORDS) + row * Int32(4)
                            )
                            out_ptr = get_ptr_as_int64(
                                c_out, Int64(route) * Int64(n_total) + Int64(col)
                            )
                            if cutlass.const_expr(self.ws_stream_store):
                                st_global_v4_u32_l2hint(
                                    out_ptr, Uint32(w[0]), Uint32(w[1]), Uint32(w[2]), Uint32(w[3]),
                                    store_policy,
                                )
                            else:
                                st_global_v4_u32(
                                    out_ptr, Uint32(w[0]), Uint32(w[1]), Uint32(w[2]), Uint32(w[3])
                                )

    @cute.jit
    def _ws_consumer_fc2_wide512(
        self,
        base: Int32,
        tid: Int32,
        c_out: cute.Tensor,
    ):
        n_acc = 2 * 2 * 4 * 2 * 4  # 128 FP32 regs
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
        zacc = [cute.make_rmem_tensor((1,), Float32) for _ in range(2)]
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
                nt = ld_shared_i32_relaxed(hdr + Int32(8))
                tier = ld_shared_i32_relaxed(hdr + Int32(12))
                scale = ld_shared_f32(hdr + Int32(16))
                row_scales = self._ws_header_row_scales(hdr)
                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = Float32(0.0)
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(2):
                    occupied = Int32(2)
                for active in cutlass.range_constexpr(1, 3):
                    if occupied == Int32(active):
                        if tier == Int32(0):
                            step, blk = self._ws_kloop_syav_wide512(
                                0, active, self.intermediate_size, acc, zacc, base, tid, step, blk, ti
                            )
                        else:
                            step, blk = self._ws_kloop_syav_wide512(
                                1, active, self.intermediate_size, acc, zacc, base, tid, step, blk, ti
                            )
                        self._ws_store_fc2_wide512(
                            active, acc, tid, hdr, nt, valid, scale, c_out, row_scales
                        )
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)

    @cute.kernel
    def ws_fc2_wide512_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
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
    ):
        tidx, _, _ = cute.arch.thread_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.ws_a_stages):
                _mbar_init(base + Int32(self.ws_bar_a_raw + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(base + Int32(self.ws_bar_a_full + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(
                    base + Int32(self.ws_bar_a_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            for s in cutlass.range_constexpr(self.ws_bc_stages):
                _mbar_init(base + Int32(self.ws_bar_bc_full + 8 * s), Int32(1))
                _mbar_init(
                    base + Int32(self.ws_bar_bc_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            for s in cutlass.range_constexpr(_TILE_STAGES):
                _mbar_init(base + Int32(self.ws_bar_t_full + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(
                    base + Int32(self.ws_bar_t_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            _fence_mbar_init()
        cute.arch.sync_threads()

        if tid >= Int32(self.ws_consumer_slots):
            cute.arch.warpgroup_reg_dealloc(_PRODUCER_REGS)
            self._ws_producer_fc2_wide512(
                base,
                tid - Int32(self.ws_consumer_slots),
                Int32(gdim),
                active_m,
                a_src,
                t0_w,
                t1_w,
                t0_global,
                t1_global,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                tier0_num_experts,
                tier1_num_experts,
                tier0_fc2_experts,
                tier1_fc2_experts,
                workspace,
            )
        else:
            cute.arch.warpgroup_reg_alloc(_CONSUMER_REGS)
            self._ws_consumer_fc2_wide512(base, tid, c_out)
