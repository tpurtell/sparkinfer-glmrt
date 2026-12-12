"""SM121 (GB10) FITQ (t4/t6) warp-specialized A16 routed-MoE prefill with the
arrive-finalize FC2 (``fitq_ws_fc2_arrive``): the exact top-k sum runs inside
FC2, so no top-k sum kernel follows it.

Only selected for SM121 FITQ A16 launches the arrive-finalize FC2 fits (see
``FitqWSFc2ArriveMixin._ws_af_configure``); every other launch, SM120 and all
other codebooks keep ``W4A16MixedTrellisWSKernel`` and its cubins. FC1, the
activation kernel, the FC2 GEMM and its producer are the base kernel's; FC2
tiles are claimed column-slice-major and their FP16 rows stay in L2 (no
streaming stores) until the tile completing a token sums them.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64

from b12x._lib.intrinsics import get_ptr_as_int64, shared_ptr_to_u32, st_shared_i32

from .fitq_ws_fc2_arrive import FitqWSFc2ArriveMixin
from .kernel import _SQG_XOR_CHEB_T12_LUT_ENTRIES
from .mixed_trellis_ws import (
    _CONSUMER_REGS,
    _PRODUCER_REGS,
    _PRODUCER_THREADS,
    _TILE_STAGES,
    W4A16MixedTrellisWSKernel,
    _fence_mbar_init,
    _mbar_init,
)


class W4A16MixedTrellisFitqWSAFKernel(FitqWSFc2ArriveMixin, W4A16MixedTrellisWSKernel):
    """SM121 FITQ WS A16 kernel whose FC2 finalizes the exact top-k sum."""

    FITQ_WS_AF_VERSION = 1
    # Two routes per finalize batch: four keep more registers than the t4/t6
    # K loop leaves the consumer warps (spills at 64-row blocks).
    AF_LOAD_BATCH = 2

    def __init__(
        self,
        *,
        full_rotation_output_dtype: str = "bf16",
        broadcast_svh: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.full_rotation_output_dtype = str(full_rotation_output_dtype)
        self.full_rotation_output_bf16 = self.full_rotation_output_dtype == "bf16"
        self.broadcast_svh = bool(broadcast_svh)
        self._ws_af_stream_store = self.ws_stream_store
        self.ws_fc2_in_kernel_finalize = False
        if self.ws_fitq and not self.ws_a8 and not self.ws_fused_fc1_act and not self.ws_wire:
            self._ws_af_configure(
                self.driver.size_m, kwargs["max_shared_mem"], self._ws_layout_default["smem_bytes"]
            )
        if self.ws_fc2_in_kernel_finalize:
            max_smem = max(self._ws_max_smem_bytes, self._ws_af_smem_bytes)
            self._ws_max_smem_bytes = max_smem
            self._ws_max_shared_words = (max_smem + 3) // 4
            self.ws_smem_bytes = max_smem
            self.shared_words = self._ws_max_shared_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "fitq_ws_a16_af_sm121",
                self.FITQ_WS_AF_VERSION,
                *self._ws_af_cache_key(),
                self.full_rotation_output_dtype,
                self.broadcast_svh,
            ),
        )

    def _ws_set_phase(self, is_fc1: bool):
        super()._ws_set_phase(is_fc1)
        # FC2 rows must stay in L2 until their token's sum reads them.
        if hasattr(self, "_ws_af_stream_store"):
            self.ws_stream_store = self._ws_af_stream_store and (
                is_fc1 or not self.ws_fc2_in_kernel_finalize
            )
            self.ws_cur_stream_store = self.ws_stream_store_fc1 if is_fc1 else (
                self.ws_stream_store_fc2 and not self.ws_fc2_in_kernel_finalize
            )

    def _ws_next_claim(self, is_fc1, j, nclaimed, cta, grid, total_tiles, claim_base,
                       counter_addr, ptid, packed_route_indices, live, n_tiles,
                       block_expert_ids, descriptor_map, tier0_num_experts,
                       tier1_num_experts, tier0_lo_experts, tier1_lo_experts,
                       tier0_hi_experts, tier1_hi_experts):
        # Trace-time dispatch: the FC2 launch claims column-slice-major.
        if not is_fc1 and self.ws_fc2_in_kernel_finalize:
            return self._ws_next_claim_fc2_af(
                j, nclaimed, total_tiles // n_tiles, self.ws_fc2_nt_group, n_tiles,
                claim_base, counter_addr, ptid, block_expert_ids, descriptor_map,
                tier0_num_experts, tier1_num_experts, tier0_lo_experts, tier1_lo_experts,
            )
        return W4A16MixedTrellisWSKernel._ws_next_claim(
            self, is_fc1, j, nclaimed, cta, grid, total_tiles, claim_base, counter_addr,
            ptid, packed_route_indices, live, n_tiles, block_expert_ids, descriptor_map,
            tier0_num_experts, tier1_num_experts, tier0_lo_experts, tier1_lo_experts,
            tier0_hi_experts, tier1_hi_experts,
        )

    @cute.jit
    def _ws_af_kloop(
        self, tier: cutlass.Constexpr, active: cutlass.Constexpr, acc, zacc, base: Int32,
        lut_addr: Int64, tid: Int32, step: Int32, blk: Int32, ti: Int32,
    ):
        return self._ws_kloop(
            False, tier, active, Int32(self.intermediate_size), acc, base, lut_addr, tid,
            step, blk, zacc,
        )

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
            rotation_input_ptr, active_m.to(cutlass.Int64) * cutlass.Int64(self.hidden_size)
        )
        global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(Int64) + Int64(1))
        topk_weights = flat(topk_weights_ptr, active_m.to(Int64) * Int64(self.top_k))
        svh_rows = Int64(1) if cutlass.const_expr(self.broadcast_svh) else total_experts
        down_svh = flat(down_svh_ptr, svh_rows * Int64(self.hidden_size))
        output_flat = flat(output_ptr, active_m.to(Int64) * Int64(self.hidden_size))

        if cutlass.const_expr(self.ws_prerotate):
            self.ws_rotation_kernel(
                rotation_input, rotation_gate, rotation_up, gate_suh, up_suh,
                raw_topk_ids, flat(global_to_combined_ptr, route_num_experts.to(Int64)),
                route_num_experts, tier0_num_experts + tier1_num_experts, active_m,
            ).launch(
                grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                block=[self.cta_threads, 1, 1],
                stream=stream,
            )
            rotation_input = rotation_gate
            gate_suh = rotation_gate
            up_suh = rotation_up

        self._ws_set_phase(True)
        self.ws_fc1_kernel(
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
        self.ws_act_af_kernel(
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
            workspace,
            raw_topk_ids,
            global_to_combined,
            output_flat,
            route_num_experts,
        ).launch(
            grid=(grid_x * Int32(self.ws_act_ctas_per_sm), 1, 1),
            block=[self.driver.cta_threads, 1, 1],
            stream=stream,
        )
        self._ws_set_phase(False)
        self.ws_fc2_af_kernel(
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
            trellis_lut,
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
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words

    @cute.kernel
    def ws_act_af_kernel(
        self,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        output_flat: cute.Tensor,
        route_num_experts: Int32,
    ):
        """The base activation launch, followed by the FC2's arrival-counter setup."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        total = tier0_num_experts + tier1_num_experts
        self.driver._run_activation_ws_chunked(
            fc1,
            activated,
            intermediate_rotations,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            total,
            total,
            Int32(tidx),
            Int32(bidx),
            Int32(gdim),
            active_m,
        )
        self._fc2_arrive_init(
            workspace, raw_topk_ids, global_to_combined, output_flat, route_num_experts,
            total, active_m, Int32(bidx), Int32(tidx), Int32(gdim), self.driver.cta_threads,
        )

    @cute.kernel
    def ws_fc2_af_kernel(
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
        trellis_lut: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        route_num_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        """The base FC2 GEMM (producer unchanged but for its claim order) with
        the arrive-finalize consumer."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, (self._ws_af_smem_bytes + 3) // 4], 1024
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
            st_shared_i32(base + Int32(self._ws_af_list_off), Int32(0))
            st_shared_i32(base + Int32(self._ws_af_list_off + 4), Int32(0))
            _fence_mbar_init()
        cute.arch.sync_threads()

        lut_addr = get_ptr_as_int64(trellis_lut, Int32(0))
        if tid >= Int32(self.ws_consumer_slots):
            if cutlass.const_expr(self.ws_setmaxnreg):
                cute.arch.warpgroup_reg_dealloc(_PRODUCER_REGS)
            self._ws_producer(
                False,
                self.intermediate_size,
                self.hidden_size,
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
                a_src,
                a_src,
                tier0_num_experts,
                tier1_num_experts,
                tier0_fc2_experts,
                tier1_fc2_experts,
                tier0_fc2_experts,
                tier1_fc2_experts,
                workspace,
            )
        else:
            if cutlass.const_expr(self.ws_setmaxnreg):
                cute.arch.warpgroup_reg_alloc(_CONSUMER_REGS)
            if tid < Int32(self.ws_consumer_threads):
                self._ws_consumer_fc2_af(
                    base, tid, lut_addr, fc2_buf, output_flat, topk_weights, raw_topk_ids,
                    global_to_combined, down_svh, tier0_num_experts + tier1_num_experts,
                    route_num_experts, workspace,
                )
