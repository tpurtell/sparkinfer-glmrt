"""SM121 grouped MUL1 decode for ungated ReLU-squared experts.

The persistent scheduler and two-chain N64 accumulation order derive from
the R1 ungated kernel (c3fab15a). Each CTA prefetches its first compressed
slabs before waiting on the per-route rotation or activation. A single
acquire/release state word per packed block counts completed work. The last
FC1 CTA rotates that block and publishes it to the down projection.

K4, K6 and K8 stream native packed tiles with a constant per-lane stride.
K6 uses adjacent lane windows, K8 uses 64-bit lane loads. K5 handles the
half-iteration at the end of the slab with predication. No payload padding.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    pack_f32x2_to_f16x2,
    packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4,
    packed_dequant_trellis_mul1_to_half2x4,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_bf16_from_f32,
    st_shared_f16_from_f32,
    st_shared_i32,
    st_shared_v4_f32,
    st_shared_v4_u32,
)
from b12x.gemm.trellis_linear._native import _dequant_k8_words_to_half2x4, _k6_align_shfl
from b12x.moe._shared.kernels.trellis_ring import trellis256_lane_geom_bits

from .kernel import _lane_bit_sign_f32
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_k4 import (
    _A_SLAB_BYTES_FULL,
    _ACT_ACT_ONLY,
    _ACT_EXIT,
    _ACT_FC1,
    _ACT_FC2,
    _ACT_ROT,
    _CACHE_ACT_READY_BIT,
    _CACHE_LW_MASK,
    _CACHE_LW_SHIFT,
    _CACHE_ROT_READY_BIT,
    _CACHE_TAG_MASK,
    _CACHE_VALID_BIT,
    _CACHE_VALID_SHIFT,
    _atomic_add_acq_rel_gpu_i32,
    _atomic_add_relaxed_gpu_i32,
    _cp_async4_l2hint,
    _cp_async4_pred_l2hint,
    _k4_persistent_smem_layout,
    _ld_global_acquire_gpu_i32,
    _ld_global_cg_v2_u32,
    _ld_global_nc_v2_u32_l2hint,
    _nanosleep,
    _shf_r_wrap_u32,
    _st_global_relaxed_gpu_i32,
    _st_global_release_gpu_i32,
)

# Per-block state word layout (32-bit int32 in WS_STATE[rb]):
#   bits  0..15: FC1 completed task count (0..65535)
#   bit      16: _UNG_ACT_READY_BIT
#   bits 20..30: completed rot split count (step 0x00100000, supports 1..1024 splits)
_UNG_FC1_CNT_MASK = 0x0000FFFF
_UNG_ACT_READY_BIT = 0x00010000
_UNG_ROT_DONE_STEP = 0x00100000
_UNG_ROT_MASK = 0x7FF00000

# Header layout in zero-initialized workspace[0..5]
_UNG_WS_ROT_CURSOR = 0
_UNG_WS_FC1_CURSOR = 1
_UNG_WS_FC2_CURSOR = 2
_UNG_WS_EXIT_COUNT = 3
_UNG_WS_INIT_DONE = 4
_UNG_WS_INIT_CLAIM = 5
_UNG_WS_HEADER = 6


class ErgoDecode(W4A16MixedTrellisKernel):
    """Four warps, two K partitions, two N16 fragments per warp."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.max_bits = max(self.tier0.trellis_bits, self.tier1.trellis_bits)
        self.fc2_is_bf16 = self.driver.fc2_dtype == "bf16"
        self.wait_nanosleep = 16
        self.persistent_stages = 3
        self.persistent_a_slab_bytes = _A_SLAB_BYTES_FULL
        self.rot_splits = 8
        *_, self.shared_words = _k4_persistent_smem_layout(
            self.max_bits, self.persistent_stages, self.persistent_a_slab_bytes
        )
        # Include the driver's 1 KiB/CTA shared memory reservation.
        self.persistent_ctas_per_sm = min(4, 102400 // (self.shared_words * 4 + 1024))

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            "ergo_decode_sm121",
            1,
            self.persistent_stages,
            self.persistent_ctas_per_sm,
            self.rot_splits,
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
    ):
        tier0_experts = cutlass.Int64(tier0_num_experts)
        tier1_experts = cutlass.Int64(tier1_num_experts)
        tier0_fc2 = cutlass.Int64(tier0_fc2_experts)
        tier1_fc2 = cutlass.Int64(tier1_fc2_experts)
        tier0_up = cutlass.Int64(tier0_up_experts)
        tier1_up = cutlass.Int64(tier1_up_experts)
        total_experts = tier0_experts + tier1_experts

        h16 = cutlass.Int64(self.hidden_size // 16)
        i16 = cutlass.Int64(self.intermediate_size // 16)
        b0 = cutlass.Int64(8 * self.tier0.trellis_bits)
        b1 = cutlass.Int64(8 * self.tier1.trellis_bits)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        if cutlass.const_expr(self.compact_weights):
            t0_w13 = flat(t0_w13_ptr, cutlass.Int64(1))
            t1_w13 = flat(t1_w13_ptr, cutlass.Int64(1))
            t0_w2 = flat(t0_w2_ptr, cutlass.Int64(1))
            t1_w2 = flat(t1_w2_ptr, cutlass.Int64(1))
        else:
            t0_w13 = flat(t0_w13_ptr, tier0_up * h16 * i16 * b0)
            t1_w13 = flat(t1_w13_ptr, tier1_up * h16 * i16 * b1)
            t0_w2 = flat(t0_w2_ptr, tier0_fc2 * i16 * h16 * b0)
            t1_w2 = flat(t1_w2_ptr, tier1_fc2 * i16 * h16 * b1)

        t0_w13_global = flat(t0_w13_global_ptr, tier0_experts)
        t1_w13_global = flat(t1_w13_global_ptr, tier1_experts)
        t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2)
        t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2)
        descriptor_map = flat(
            descriptor_map_ptr,
            cutlass.Int64(self.COMPACT_DESCRIPTOR_ROWS if self.compact_weights else 3) * total_experts,
        )
        intermediate_rotations = flat(
            intermediate_rotations_ptr,
            total_experts * cutlass.Int64(2 * self.intermediate_size),
        )
        up_suh = flat(up_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        rotation_input = flat(
            rotation_input_ptr,
            active_m.to(cutlass.Int64) * cutlass.Int64(self.hidden_size),
        )

        live_routes = active_m * Int32(self.top_k)
        active_experts_bound = live_routes
        if active_experts_bound > route_num_experts:
            active_experts_bound = route_num_experts
        max_live_blocks = (live_routes + Int32(7) * active_experts_bound) // Int32(8)
        if max_live_blocks > Int32(self.driver.max_m_blocks):
            max_live_blocks = Int32(self.driver.max_m_blocks)
        if max_live_blocks < Int32(1):
            max_live_blocks = Int32(1)

        runtime_sms = grid_x // Int32(self.blocks_per_sm)
        if runtime_sms < Int32(1):
            runtime_sms = Int32(1)
        ws_cap = runtime_sms * Int32(4)
        persistent_ctas = runtime_sms * Int32(self.persistent_ctas_per_sm)

        # Static capacity/device choice (never depends on live active_m):
        # if workspace fits all compiled max_m_blocks state words, use workspace[6..]
        # directly (zero init overhead); otherwise use fc1_scratch with lock-free init.
        use_scratch_state = (Int32(_UNG_WS_HEADER) + Int32(self.driver.max_m_blocks) > ws_cap).to(Int32)

        self.persistent_ungated_kernel(
            rotation_input,
            rotation_up,
            up_suh,
            t0_w13,
            t0_w2,
            t0_w13_global,
            t0_w2_global,
            t1_w13,
            t1_w2,
            t1_w13_global,
            t1_w2_global,
            fc1,
            activated,
            fc2,
            intermediate_rotations,
            fc1_scratch,
            workspace,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_up_experts,
            tier1_up_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            max_live_blocks,
            persistent_ctas,
            use_scratch_state,
        ).launch(
            grid=(persistent_ctas, 1, 1),
            block=[128, 1, 1],
            min_blocks_per_mp=self.persistent_ctas_per_sm,
            stream=stream,
        )

    @cute.jit
    def _fetch_b_slab_k5_persistent(
        self,
        b_stage_base: Int32,
        b_tile_slab_base: Int64,
        b5_off0: Int32,
        b5_off1: Int32,
        b5_off2: Int32,
        b5_valid2: Int32,
        tid: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        b_dst_tid = cute.arch.shuffle_sync(b_stage_base + tid * Int32(16), lane)
        if use_evict_first != Int32(0):
            _cp_async4_l2hint(b_dst_tid, b_tile_slab_base + Int64(b5_off0), b_l2_policy)
            _cp_async4_l2hint(
                b_dst_tid + Int32(2048),
                b_tile_slab_base + Int64(b5_off1),
                b_l2_policy,
            )
            _cp_async4_pred_l2hint(
                b_dst_tid + Int32(4096),
                b_tile_slab_base + Int64(b5_off2),
                b5_valid2,
                b_l2_policy,
            )
        else:
            cp_async4_shared_global(b_dst_tid, b_tile_slab_base + Int64(b5_off0))
            cp_async4_shared_global(b_dst_tid + Int32(2048), b_tile_slab_base + Int64(b5_off1))
            cp_async4_shared_global_pred(
                b_dst_tid + Int32(4096),
                b_tile_slab_base + Int64(b5_off2),
                b5_valid2,
            )

    @cute.jit
    def _fetch_b_slab(
        self,
        bits: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_base_addr: Int64,
        b_iter_step_bytes: Int64,
        b_slab_step_bytes: Int64,
        b5_off0: Int32,
        b5_off1: Int32,
        b5_off2: Int32,
        b5_valid2: Int32,
        tile_idx: Int32,
        slab: Int32,
        b_tile_step_bytes: Int64,
        tid: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):

        src = b_base_addr + Int64(tile_idx) * b_tile_step_bytes + Int64(slab) * b_slab_step_bytes
        if cutlass.const_expr(bits == 5):
            self._fetch_b_slab_k5_persistent(
                b_stage_base,
                src,
                b5_off0,
                b5_off1,
                b5_off2,
                b5_valid2,
                tid,
                lane,
                use_evict_first,
                b_l2_policy,
            )
        else:
            # The eight K16 rows of a slab contain 32, 48 or 64 16-byte
            # vectors each. K6 maps each half warp to one row. Its three
            # iterations touch contiguous 256-byte stripes in that row.
            dst = b_stage_base + tid * Int32(16)
            if cutlass.const_expr(bits == 6):
                dst = b_stage_base + ((tid >> Int32(4)) * Int32(48) + (tid & Int32(15))) * Int32(16)
            for i in cutlass.range_constexpr(bits // 2):
                target = dst + Int32(i * (256 if bits == 6 else 2048))
                addr = src + Int64(i) * b_iter_step_bytes
                if use_evict_first != Int32(0):
                    _cp_async4_l2hint(target, addr, b_l2_policy)
                else:
                    cp_async4_shared_global(target, addr)

    @cute.jit
    def _fetch_a_prerot_slab(
        self,
        a_stage_base: Int32,
        a_row_base0: Int64,
        a_swz_off0: Int32,
        a_valid0: Int32,
        slab: Int32,
    ):
        slab_byte_off = Int64(slab) * Int64(256)
        cp_async4_shared_global_pred(a_stage_base + a_swz_off0, a_row_base0 + slab_byte_off, a_valid0)

    @cute.jit
    def _consume_slab(
        self,
        bits: cutlass.Constexpr[int],
        b_stage_base: Int32,
        a_rd_stage0: Int32,
        a_rd_stage1: Int32,
        a_sub_stride: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        acc,
    ):
        cta_n_blocks = 4
        n_frags = 2
        tile_bytes = 32 * bits
        k16_bytes = cta_n_blocks * tile_bytes
        prev_lane = (lane + Int32(31)) & Int32(31)

        if cutlass.const_expr(bits == 5):
            ib0, ib1, sb, _ = trellis256_lane_geom_bits(lane, 0, 4, 5)
            ia0, ia1, sa, _ = trellis256_lane_geom_bits(lane, 4, 4, 5)
        elif cutlass.const_expr(bits == 6):
            # Lane pair p reads (3p, 3p+1), (3p+1, 3p+2). The high word
            # of the preceding lane supplies the ten tail-biting bits.
            i0 = (lane * Int32(3)) >> Int32(1)
            shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)

        b_warp_base = b_stage_base + warp_row * Int32(2 * k16_bytes) + w_n * Int32(n_frags * tile_bytes)
        for sub in cutlass.range_constexpr(2):
            sub_off = Int32(0) if cutlass.const_expr(sub == 0) else a_sub_stride
            for kk in cutlass.range_constexpr(2):
                a_addr = (a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1) + sub_off
                a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
                b_sub_base = b_warp_base + Int32((sub * 4 + kk) * k16_bytes)

                for jj in cutlass.range_constexpr(2):
                    tbase = b_sub_base + Int32(jj * tile_bytes)
                    if cutlass.const_expr(bits == 8):
                        u0, u1 = ld_shared_v2_u32(tbase + lane * Int32(8))
                        prev = cute.arch.shuffle_sync(u1, prev_lane)
                        o0, o1, o2, o3 = _dequant_k8_words_to_half2x4(prev, u0, u1, True)
                    elif cutlass.const_expr(bits == 6):
                        w0 = ld_shared_u32(tbase + i0 * Int32(4))
                        w1 = ld_shared_u32(tbase + i0 * Int32(4) + Int32(4))
                        wa, wb = _k6_align_shfl(w0, w1, prev_lane, shift)
                        o0, o1, o2, o3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, 6)
                    elif cutlass.const_expr(bits == 5):
                        b0 = ld_shared_u32(tbase + ib0 * Int32(4))
                        b1 = ld_shared_u32(tbase + ib1 * Int32(4))
                        x0 = ld_shared_u32(tbase + ia0 * Int32(4))
                        x1 = ld_shared_u32(tbase + ia1 * Int32(4))
                        wb = _shf_r_wrap_u32(b0, b1, sb)
                        wa = _shf_r_wrap_u32(x0, x1, sa)
                        o0, o1, o2, o3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, 5)
                    else:
                        bw = ld_shared_u32(tbase + lane * Int32(4))
                        aw = cute.arch.shuffle_sync(bw, prev_lane)
                        o0, o1, o2, o3 = packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4(bw, aw)
                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj * 4][0],
                        acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0],
                        acc[jj * 4 + 3][0],
                        o0,
                        o2,
                        o1,
                        o3,
                        a0,
                        a1,
                    )
                    acc[jj * 4][0], acc[jj * 4 + 1][0] = d0, d1
                    acc[jj * 4 + 2][0], acc[jj * 4 + 3][0] = d2, d3

    @cute.jit
    def _epilogue_store_disjoint(
        self,
        fold_off: cutlass.Constexpr[int],
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        acc,
        global_scale_f32: cutlass.Float32,
        output_n_tile: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        out_is_bf16: Int32,
    ):
        """Disjoint-SMEM epilogue for ``tile_n=64, n_frags=2`` with IEEE RN BF16/FP16."""
        fold_base = smem_base + Int32(fold_off)

        if warp_row == Int32(1):
            for jj in cutlass.range_constexpr(2):
                f_addr = fold_base + ((w_n * Int32(2) + Int32(jj)) * Int32(32) + lane) * Int32(16)
                st_shared_v4_f32(
                    f_addr,
                    acc[jj * 4 + 0][0],
                    acc[jj * 4 + 1][0],
                    acc[jj * 4 + 2][0],
                    acc[jj * 4 + 3][0],
                )
        cute.arch.sync_threads()

        if warp_row == Int32(0):
            f_addr0 = fold_base + (w_n * Int32(64) + lane) * Int32(16)
            f_addr1 = f_addr0 + Int32(512)
            f0_0, f0_1, f0_2, f0_3 = ld_shared_v4_f32(f_addr0)
            f1_0, f1_1, f1_2, f1_3 = ld_shared_v4_f32(f_addr1)
            cute.arch.sync_warp()

            half_out_base = fold_base + w_n * Int32(1024)
            row0 = (lane & Int32(3)) << Int32(1)
            row1 = row0 + Int32(1)
            col_lo0 = lane >> Int32(2)
            col_hi0 = col_lo0 + Int32(8)
            col_lo1 = col_lo0 + Int32(16)
            col_hi1 = col_lo0 + Int32(24)

            v0 = (acc[0][0] + f0_0) * global_scale_f32
            v1 = (acc[1][0] + f0_1) * global_scale_f32
            v2 = (acc[2][0] + f0_2) * global_scale_f32
            v3 = (acc[3][0] + f0_3) * global_scale_f32
            v4 = (acc[4][0] + f1_0) * global_scale_f32
            v5 = (acc[5][0] + f1_1) * global_scale_f32
            v6 = (acc[6][0] + f1_2) * global_scale_f32
            v7 = (acc[7][0] + f1_3) * global_scale_f32

            a0 = half_out_base + (row0 * Int32(40) + col_lo0) * Int32(2)
            a1 = half_out_base + (row1 * Int32(40) + col_lo0) * Int32(2)
            a2 = half_out_base + (row0 * Int32(40) + col_hi0) * Int32(2)
            a3 = half_out_base + (row1 * Int32(40) + col_hi0) * Int32(2)
            a4 = half_out_base + (row0 * Int32(40) + col_lo1) * Int32(2)
            a5 = half_out_base + (row1 * Int32(40) + col_lo1) * Int32(2)
            a6 = half_out_base + (row0 * Int32(40) + col_hi1) * Int32(2)
            a7 = half_out_base + (row1 * Int32(40) + col_hi1) * Int32(2)

            if cutlass.const_expr(self.fc2_is_bf16):
                if out_is_bf16 != Int32(0):
                    st_shared_bf16_from_f32(a0, v0)
                    st_shared_bf16_from_f32(a1, v1)
                    st_shared_bf16_from_f32(a2, v2)
                    st_shared_bf16_from_f32(a3, v3)
                    st_shared_bf16_from_f32(a4, v4)
                    st_shared_bf16_from_f32(a5, v5)
                    st_shared_bf16_from_f32(a6, v6)
                    st_shared_bf16_from_f32(a7, v7)
                else:
                    st_shared_f16_from_f32(a0, v0)
                    st_shared_f16_from_f32(a1, v1)
                    st_shared_f16_from_f32(a2, v2)
                    st_shared_f16_from_f32(a3, v3)
                    st_shared_f16_from_f32(a4, v4)
                    st_shared_f16_from_f32(a5, v5)
                    st_shared_f16_from_f32(a6, v6)
                    st_shared_f16_from_f32(a7, v7)
            else:
                st_shared_f16_from_f32(a0, v0)
                st_shared_f16_from_f32(a1, v1)
                st_shared_f16_from_f32(a2, v2)
                st_shared_f16_from_f32(a3, v3)
                st_shared_f16_from_f32(a4, v4)
                st_shared_f16_from_f32(a5, v5)
                st_shared_f16_from_f32(a6, v6)
                st_shared_f16_from_f32(a7, v7)
        cute.arch.sync_warp()

        if tid < Int32(64):
            w_out = tid >> Int32(5)
            l_out = tid & Int32(31)
            row = l_out >> Int32(2)
            c8 = l_out & Int32(3)
            route_idx = cute.arch.shuffle_sync(route_lane, row)
            if row < valid_rows:
                q0, q1, q2, q3 = ld_shared_v4_u32(
                    fold_base + w_out * Int32(1024) + row * Int32(80) + c8 * Int32(16)
                )
                out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                    output_n_tile * Int32(64) + w_out * Int32(32) + c8 * Int32(8)
                )
                st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)

    @cute.jit
    def _run_fused_act_ungated_relu2(
        self,
        fc1_base: Int64,
        activated_base: Int64,
        inter_rot_base: Int64,
        combined_expert: Int32,
        live_width: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        warp_id: Int32,
        lane: Int32,
    ):
        """Fused 4-warp ungated rotated ReLU^2 matching trellis_transform.py BF16 boundary."""
        nblk = live_width >> Int32(7)
        total_units = valid_rows * nblk
        isz = Int64(self.intermediate_size)
        exp_rot_base = Int64(combined_expert) * Int64(2 * self.intermediate_size)
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        u = warp_id
        while u < total_units:
            r = u // nblk
            blk = u - r * nblk
            route = cute.arch.shuffle_sync(route_lane, r)
            col0 = blk * Int32(128) + lane * Int32(4)
            u_off = Int64(route) * isz + Int64(col0)
            s_off = exp_rot_base + Int64(col0)

            # L2-coherent load ensures visibility of sibling FC1 CTA stores.
            up01, up23 = _ld_global_cg_v2_u32(fc1_base + u_off * Int64(2))
            svu01, svu23 = ld_global_nc_v2_u32(inter_rot_base + s_off * Int64(2))
            sd01, sd23 = ld_global_nc_v2_u32(inter_rot_base + (s_off + isz) * Int64(2))

            u0, u1 = f16x2_to_f32x2(up01)
            u2, u3 = f16x2_to_f32x2(up23)
            uh0, uh1, uh2, uh3 = self.driver._had128_quad_branchless(u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4)

            svu0, svu1 = f16x2_to_f32x2(svu01)
            svu2, svu3 = f16x2_to_f32x2(svu23)
            sd0, sd1 = f16x2_to_f32x2(sd01)
            sd2, sd3 = f16x2_to_f32x2(sd23)

            a0, a1, a2, a3 = self.driver._rotated_relu2_quad(
                uh0, uh1, uh2, uh3, svu0, svu1, svu2, svu3, sd0, sd1, sd2, sd3
            )
            o0, o1, o2, o3 = self.driver._had128_quad_branchless(a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4)

            out_off = Int64(route) * isz + Int64(col0)
            st_global_v2_u32(
                activated_base + out_off * Int64(2),
                pack_f32x2_to_f16x2(o0, o1),
                pack_f32x2_to_f16x2(o2, o3),
            )
            u += Int32(4)

    @cute.jit
    def _run_gemm_chunk_persistent(
        self,
        bits: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_slab_bytes: cutlass.Constexpr[int],
        b_stage_bytes: cutlass.Constexpr[int],
        a_off: cutlass.Constexpr[int],
        fold_off: cutlass.Constexpr[int],
        zero16_off: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        global_scale_f32: cutlass.Float32,
        output_n_tile_start: Int32,
        n_chunk: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        out_is_bf16: Int32,
    ):
        """Continuously pipelined multi-tile N64 GEMM chunk across tile boundaries."""
        cta_n_blocks = 4
        n_frags = 2
        tile_u32 = 8 * bits
        pref = stages - 1
        b_tile_step_u32 = Int64(cta_n_blocks * tile_u32)
        b_tile_step_bytes = b_tile_step_u32 * Int64(4)

        a_base = smem_base + Int32(a_off)
        zero16_addr = smem_base + Int32(zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_stage_stride = Int32(0)
        a_sub_stride = Int32(0)
        if r_ldm < valid_rows:
            a_rd_base0 = a_base + (((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4))
            a_rd_base1 = a_base + (((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4))
            a_stage_stride = Int32(a_slab_bytes)
            a_sub_stride = Int32(128)

        b_base_addr = Int64(0)
        b_iter_step_bytes = Int64(0)
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)
        b5_off0 = Int32(0)
        b5_off1 = Int32(0)
        b5_off2 = Int32(0)
        b5_valid2 = Int32(0)
        if cutlass.const_expr(bits == 6):
            k16_0 = tid >> Int32(4)
            b_base_addr = b_tensor_base + (
                b_tile_base_u32 + Int64(k16_0) * b_k16_stride_u32 + Int64((tid & Int32(15)) * 4)
            ) * Int64(4)
            b_iter_step_bytes = Int64(256)
        elif cutlass.const_expr(bits == 8):
            k16_0 = tid >> Int32(6)
            b_base_addr = b_tensor_base + (
                b_tile_base_u32 + Int64(k16_0) * b_k16_stride_u32 + Int64((tid & Int32(63)) * 4)
            ) * Int64(4)
            b_iter_step_bytes = Int64(8) * b_k16_stride_u32
        elif cutlass.const_expr(bits == 4):
            k16_0 = tid >> Int32(5)
            in_k16_0 = tid & Int32(31)
            b_base_addr = b_tensor_base + (
                b_tile_base_u32 + Int64(k16_0) * b_k16_stride_u32 + Int64(in_k16_0 * 4)
            ) * Int64(4)
            b_iter_step_bytes = Int64(4) * b_k16_stride_u32 * Int64(4)
        elif cutlass.const_expr(bits == 5):
            b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
            k16_0 = tid // Int32(40)
            in_k16_0 = tid - k16_0 * Int32(40)
            b5_off0 = ((Int64(k16_0) * b_k16_stride_u32 + Int64(in_k16_0 * 4)) * Int64(4)).to(Int32)
            chunk_1 = tid + Int32(128)
            k16_1 = chunk_1 // Int32(40)
            in_k16_1 = chunk_1 - k16_1 * Int32(40)
            b5_off1 = ((Int64(k16_1) * b_k16_stride_u32 + Int64(in_k16_1 * 4)) * Int64(4)).to(Int32)
            chunk_2 = (tid & Int32(63)) + Int32(256)
            k16_2 = chunk_2 // Int32(40)
            in_k16_2 = chunk_2 - k16_2 * Int32(40)
            b5_off2 = ((Int64(k16_2) * b_k16_stride_u32 + Int64(in_k16_2 * 4)) * Int64(4)).to(Int32)
            b5_valid2 = (tid < Int32(64)).to(Int32)

        row0 = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row0)
        a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
        a_valid0 = (row0 < valid_rows).to(Int32)
        a_row_base0 = a_tensor_base + Int64(route0) * Int64(a_stride_bytes) + Int64(c0_a << Int32(4))

        total_steps = n_chunk * k_slabs
        pin_a = (k_slabs <= Int32(stages)).to(Int32)

        c1_p = Int32(0)
        s1_p = Int32(1)
        if k_slabs == Int32(1):
            c1_p = Int32(1)
            s1_p = Int32(0)

        if wait_dep != Int32(0):
            # Prefetch initial cold B slabs while waiting on Phase 0 (rot) or Phase 1 (act).
            self._fetch_b_slab(
                bits,
                smem_base,
                b_base_addr,
                b_iter_step_bytes,
                b_slab_step_bytes,
                b5_off0,
                b5_off1,
                b5_off2,
                b5_valid2,
                Int32(0),
                Int32(0),
                b_tile_step_bytes,
                tid,
                lane,
                use_evict_first,
                b_l2_policy,
            )
            if total_steps > Int32(1):
                self._fetch_b_slab(
                    bits,
                    smem_base + Int32(b_stage_bytes),
                    b_base_addr,
                    b_iter_step_bytes,
                    b_slab_step_bytes,
                    b5_off0,
                    b5_off1,
                    b5_off2,
                    b5_valid2,
                    c1_p,
                    s1_p,
                    b_tile_step_bytes,
                    tid,
                    lane,
                    use_evict_first,
                    b_l2_policy,
                )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            self._fetch_a_prerot_slab(a_base, a_row_base0, a_swz_off0, a_valid0, Int32(0))
            cute.arch.cp_async_commit_group()
            if total_steps > Int32(1):
                if pin_a == Int32(0) or c1_p == Int32(0):
                    self._fetch_a_prerot_slab(
                        a_base + Int32(a_slab_bytes),
                        a_row_base0,
                        a_swz_off0,
                        a_valid0,
                        s1_p,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        else:
            self._fetch_b_slab(
                bits,
                smem_base,
                b_base_addr,
                b_iter_step_bytes,
                b_slab_step_bytes,
                b5_off0,
                b5_off1,
                b5_off2,
                b5_valid2,
                Int32(0),
                Int32(0),
                b_tile_step_bytes,
                tid,
                lane,
                use_evict_first,
                b_l2_policy,
            )
            self._fetch_a_prerot_slab(a_base, a_row_base0, a_swz_off0, a_valid0, Int32(0))
            cute.arch.cp_async_commit_group()

            if total_steps > Int32(1):
                self._fetch_b_slab(
                    bits,
                    smem_base + Int32(b_stage_bytes),
                    b_base_addr,
                    b_iter_step_bytes,
                    b_slab_step_bytes,
                    b5_off0,
                    b5_off1,
                    b5_off2,
                    b5_valid2,
                    c1_p,
                    s1_p,
                    b_tile_step_bytes,
                    tid,
                    lane,
                    use_evict_first,
                    b_l2_policy,
                )
                if pin_a == Int32(0) or c1_p == Int32(0):
                    self._fetch_a_prerot_slab(
                        a_base + Int32(a_slab_bytes),
                        a_row_base0,
                        a_swz_off0,
                        a_valid0,
                        s1_p,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

        b_stage = Int32(0)
        next_g = Int32(pref)
        next_c = c1_p
        next_s = s1_p + Int32(1)
        if next_s == k_slabs:
            next_s = Int32(0)
            next_c += Int32(1)

        acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]

        c_idx = Int32(0)
        while c_idx < n_chunk:
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc[idx].fill(0.0)

            s = Int32(0)
            while s < k_slabs:
                wr_b_stage = b_stage + Int32(2)
                if wr_b_stage >= Int32(3):
                    wr_b_stage -= Int32(3)

                issued = (next_g < total_steps).to(Int32)
                if issued != Int32(0):
                    self._fetch_b_slab(
                        bits,
                        smem_base + wr_b_stage * Int32(b_stage_bytes),
                        b_base_addr,
                        b_iter_step_bytes,
                        b_slab_step_bytes,
                        b5_off0,
                        b5_off1,
                        b5_off2,
                        b5_valid2,
                        next_c,
                        next_s,
                        b_tile_step_bytes,
                        tid,
                        lane,
                        use_evict_first,
                        b_l2_policy,
                    )
                    if pin_a == Int32(0) or next_c == Int32(0):
                        self._fetch_a_prerot_slab(
                            a_base + wr_b_stage * Int32(a_slab_bytes),
                            a_row_base0,
                            a_swz_off0,
                            a_valid0,
                            next_s,
                        )
                    cute.arch.cp_async_commit_group()
                    next_g += Int32(1)
                    next_s += Int32(1)
                    if next_s == k_slabs:
                        next_s = Int32(0)
                        next_c += Int32(1)

                a_st = b_stage
                if pin_a != Int32(0):
                    a_st = s
                a_stage_off = a_st * a_stage_stride
                self._consume_slab(
                    bits,
                    smem_base + b_stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off,
                    a_rd_base1 + a_stage_off,
                    a_sub_stride,
                    warp_row,
                    w_n,
                    lane,
                    acc,
                )

                b_stage += Int32(1)
                if b_stage == Int32(3):
                    b_stage = Int32(0)

                if s + Int32(1) < k_slabs:
                    if issued != Int32(0):
                        cute.arch.cp_async_wait_group(pref - 1)
                        cute.arch.sync_threads()
                    else:
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                else:
                    self._epilogue_store_disjoint(
                        fold_off,
                        c_tensor_base,
                        c_stride_elem,
                        acc,
                        global_scale_f32,
                        output_n_tile_start + c_idx,
                        route_lane,
                        valid_rows,
                        smem_base,
                        tid,
                        warp_row,
                        w_n,
                        lane,
                        out_is_bf16,
                    )
                    if c_idx + Int32(1) < n_chunk:
                        if issued != Int32(0):
                            cute.arch.cp_async_wait_group(pref - 1)
                            cute.arch.sync_threads()
                        else:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()

                s += Int32(1)
            c_idx += Int32(1)

    # ------------------------------------------------------------------
    # Unified persistent ungated kernel (rot + FC1 + ReLU^2 + FC2)
    # ------------------------------------------------------------------

    @cute.kernel
    def persistent_ungated_kernel(
        self,
        rotation_input: cute.Tensor,
        rotation_up: cute.Tensor,
        up_suh: cute.Tensor,
        t0_w13: cute.Tensor,
        t0_w2: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t0_w2_global: cute.Tensor,
        t1_w13: cute.Tensor,
        t1_w2: cute.Tensor,
        t1_w13_global: cute.Tensor,
        t1_w2_global: cute.Tensor,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        fc1_scratch: cute.Tensor,
        workspace: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        max_live_blocks: cutlass.Int32,
        persistent_ctas: cutlass.Int32,
        use_scratch_state: cutlass.Int32,
    ):
        tile_n = 64
        cta_threads = 128
        stages = self.persistent_stages
        a_slab_bytes = self.persistent_a_slab_bytes
        rot_splits = self.rot_splits
        rot_ready_val = rot_splits * _UNG_ROT_DONE_STEP
        (
            b_stage_bytes,
            a_off,
            fold_off,
            zero16_off,
            ctrl_off,
            smem_words,
        ) = _k4_persistent_smem_layout(self.max_bits, stages, a_slab_bytes)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        w_n = warp_id & Int32(1)
        warp_row = warp_id >> Int32(1)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, smem_words], 128]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            st_shared_v4_u32(
                smem_base + Int32(zero16_off),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
            st_shared_i32(smem_base + Int32(ctrl_off + 16), Int32(0))

        actual_blocks = packed_route_count[Int32(0)].to(Int32) >> Int32(3)
        if actual_blocks > max_live_blocks:
            actual_blocks = max_live_blocks
        if actual_blocks < Int32(0):
            actual_blocks = Int32(0)

        ws_base = get_ptr_as_int64(workspace, Int64(0))
        ws_state_base = ws_base + Int64(_UNG_WS_HEADER * 4)
        if use_scratch_state != Int32(0):
            ws_state_base = get_ptr_as_int64(fc1_scratch, Int64(0))
            if actual_blocks > Int32(0):
                if tid == Int32(0):
                    claimed = _atomic_add_relaxed_gpu_i32(ws_base + Int64(_UNG_WS_INIT_CLAIM * 4), Int32(1))
                    st_shared_i32(
                        smem_base + Int32(ctrl_off + 0),
                        (claimed == Int32(0)).to(Int32),
                    )
                cute.arch.sync_threads()
                if ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 0)) != Int32(0):
                    z_idx = tid
                    while z_idx < actual_blocks:
                        _st_global_relaxed_gpu_i32(ws_state_base + Int64(z_idx) * Int64(4), Int32(0))
                        z_idx += Int32(cta_threads)
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        _st_global_release_gpu_i32(ws_base + Int64(_UNG_WS_INIT_DONE * 4), Int32(1))
                else:
                    if tid == Int32(0):
                        while _ld_global_acquire_gpu_i32(ws_base + Int64(_UNG_WS_INIT_DONE * 4)) == Int32(0):
                            _nanosleep(Int32(16))
                    cute.arch.sync_threads()

        pdl_signaled = Int32(0)

        def _cache_build(
            rb_t: Int32,
            total_experts: Int32,
            live_routes: Int32,
            block_expert_ids: cute.Tensor,
            packed_route_indices: cute.Tensor,
            descriptor_map: cute.Tensor,
            intermediate_size: int,
            compact_weights: bool,
        ) -> Int32:
            ce = block_expert_ids[rb_t].to(Int32)
            valid = (ce >= Int32(0) and ce < total_experts).to(Int32)
            lw = Int32(intermediate_size)
            if valid != Int32(0):
                r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                if r0 < Int32(0) or r0 >= live_routes:
                    valid = Int32(0)
                elif cutlass.const_expr(compact_weights):
                    lw = descriptor_map[Int64(3) * Int64(total_experts) + Int64(ce)].to(Int32)
                    if lw <= Int32(0):
                        valid = Int32(0)
            return (rb_t + Int32(1)) | (valid << Int32(_CACHE_VALID_SHIFT)) | (lw << Int32(_CACHE_LW_SHIFT))

        if actual_blocks > Int32(0):
            total_experts = tier0_num_experts + tier1_num_experts
            live_routes = active_m * Int32(self.top_k)

            fc1_n_tiles = self.intermediate_size // tile_n
            fc2_n_tiles = self.hidden_size // tile_n
            rot_nblk = self.hidden_size // 128
            blks_per_chunk = (rot_nblk + rot_splits - 1) // rot_splits

            # Fixed chunking by model geometry keeps the entire program
            # independent of both live rows and route counts.
            fc1_chunk = Int32(1)
            fc2_chunk = Int32(2 if self.intermediate_size <= 1024 else 1)
            fc1_tasks_per_block = Int32(fc1_n_tiles)
            fc2_tasks_per_block = Int32(fc2_n_tiles) // fc2_chunk

            total_rot_tasks = actual_blocks * Int32(rot_splits)
            total_fc1_tasks = actual_blocks * fc1_tasks_per_block
            total_fc2_tasks = actual_blocks * fc2_tasks_per_block

            rot_up_base = get_ptr_as_int64(rotation_up, Int64(0))
            fc1_base = get_ptr_as_int64(fc1, Int64(0))
            activated_base = get_ptr_as_int64(activated, Int64(0))
            fc2_base = get_ptr_as_int64(fc2, Int64(0))
            inter_rot_base = get_ptr_as_int64(intermediate_rotations, Int64(0))
            b_l2_policy = create_l2_evict_first_policy()

            sg0 = _lane_bit_sign_f32(lane, Int32(1))
            sg1 = _lane_bit_sign_f32(lane, Int32(2))
            sg2 = _lane_bit_sign_f32(lane, Int32(4))
            sg3 = _lane_bit_sign_f32(lane, Int32(8))
            sg4 = _lane_bit_sign_f32(lane, Int32(16))

            phase = Int32(0)
            running = Int32(1)
            while running != Int32(0):
                cute.arch.sync_threads()
                if tid == Int32(0):
                    action_d = Int32(_ACT_EXIT)
                    arg0_d = Int32(0)
                    arg1_d = Int32(0)
                    arg2_d = Int32(0)
                    got_work = Int32(0)
                    cache = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 16))
                    while got_work == Int32(0):
                        if phase == Int32(0):
                            t = _atomic_add_relaxed_gpu_i32(ws_base + Int64(_UNG_WS_ROT_CURSOR * 4), Int32(1))
                            if t < total_rot_tasks:
                                rb_t = t // Int32(rot_splits)
                                chk_t = t - rb_t * Int32(rot_splits)
                                cache_tag = cache & Int32(_CACHE_TAG_MASK)
                                if cache_tag != rb_t + Int32(1):
                                    cache = _cache_build(
                                        rb_t,
                                        total_experts,
                                        live_routes,
                                        block_expert_ids,
                                        packed_route_indices,
                                        descriptor_map,
                                        self.intermediate_size,
                                        self.compact_weights,
                                    )
                                valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                if valid_blk != Int32(0):
                                    action_d = Int32(_ACT_ROT)
                                    arg0_d = rb_t
                                    arg1_d = chk_t
                                    got_work = Int32(1)
                                else:
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb_t) * Int64(4),
                                        Int32(_UNG_ROT_DONE_STEP),
                                    )
                            else:
                                phase = Int32(1)
                        elif phase == Int32(1):
                            t = _atomic_add_relaxed_gpu_i32(ws_base + Int64(_UNG_WS_FC1_CURSOR * 4), Int32(1))
                            if t < total_fc1_tasks:
                                rb_t = t // fc1_tasks_per_block
                                c_t = t - rb_t * fc1_tasks_per_block
                                nt_t = c_t * fc1_chunk
                                cache_tag = cache & Int32(_CACHE_TAG_MASK)
                                if cache_tag != rb_t + Int32(1):
                                    cache = _cache_build(
                                        rb_t,
                                        total_experts,
                                        live_routes,
                                        block_expert_ids,
                                        packed_route_indices,
                                        descriptor_map,
                                        self.intermediate_size,
                                        self.compact_weights,
                                    )
                                valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                lw_t = (cache & Int32(_CACHE_LW_MASK)) >> Int32(_CACHE_LW_SHIFT)
                                active_tile = valid_blk
                                if cutlass.const_expr(self.compact_weights):
                                    if active_tile != Int32(0):
                                        if nt_t * Int32(tile_n) >= lw_t:
                                            active_tile = Int32(0)
                                if active_tile != Int32(0):
                                    rot_ready = ((cache & Int32(_CACHE_ROT_READY_BIT)) != Int32(0)).to(Int32)
                                    if rot_ready == Int32(0):
                                        st_val = _ld_global_acquire_gpu_i32(
                                            ws_state_base + Int64(rb_t) * Int64(4)
                                        )
                                        if (st_val & Int32(_UNG_ROT_MASK)) == Int32(rot_ready_val):
                                            rot_ready = Int32(1)
                                            cache = cache | Int32(_CACHE_ROT_READY_BIT)
                                    action_d = Int32(_ACT_FC1)
                                    arg0_d = rb_t
                                    arg1_d = nt_t
                                    arg2_d = rot_ready
                                    got_work = Int32(1)
                                else:
                                    old_st = _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb_t) * Int64(4),
                                        Int32(1),
                                    )
                                    if (old_st & Int32(_UNG_FC1_CNT_MASK)) + Int32(1) == fc1_tasks_per_block:
                                        if valid_blk != Int32(0):
                                            action_d = Int32(_ACT_ACT_ONLY)
                                            arg0_d = rb_t
                                            got_work = Int32(1)
                                        else:
                                            _atomic_add_acq_rel_gpu_i32(
                                                ws_state_base + Int64(rb_t) * Int64(4),
                                                Int32(_UNG_ACT_READY_BIT),
                                            )
                            else:
                                phase = Int32(2)
                        else:
                            t = _atomic_add_relaxed_gpu_i32(ws_base + Int64(_UNG_WS_FC2_CURSOR * 4), Int32(1))
                            if t < total_fc2_tasks:
                                rb_t = t // fc2_tasks_per_block
                                c_t = t - rb_t * fc2_tasks_per_block
                                nt_t = c_t * fc2_chunk
                                cache_tag = cache & Int32(_CACHE_TAG_MASK)
                                if cache_tag != rb_t + Int32(1):
                                    cache = _cache_build(
                                        rb_t,
                                        total_experts,
                                        live_routes,
                                        block_expert_ids,
                                        packed_route_indices,
                                        descriptor_map,
                                        self.intermediate_size,
                                        self.compact_weights,
                                    )
                                valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                if valid_blk != Int32(0):
                                    pdl_now = (t + persistent_ctas >= total_fc2_tasks).to(Int32)
                                    act_done = ((cache & Int32(_CACHE_ACT_READY_BIT)) != Int32(0)).to(Int32)
                                    if act_done == Int32(0):
                                        st_val = _ld_global_acquire_gpu_i32(
                                            ws_state_base + Int64(rb_t) * Int64(4)
                                        )
                                        if (st_val & Int32(_UNG_ACT_READY_BIT)) != Int32(0):
                                            act_done = Int32(1)
                                            cache = cache | Int32(_CACHE_ACT_READY_BIT)
                                    action_d = Int32(_ACT_FC2)
                                    arg0_d = rb_t
                                    arg1_d = nt_t
                                    arg2_d = act_done | (pdl_now << Int32(1))
                                    got_work = Int32(1)
                            else:
                                action_d = Int32(_ACT_EXIT)
                                got_work = Int32(1)
                    st_shared_i32(smem_base + Int32(ctrl_off + 16), cache)
                    st_shared_i32(smem_base + Int32(ctrl_off + 0), action_d)
                    st_shared_i32(smem_base + Int32(ctrl_off + 4), arg0_d)
                    st_shared_i32(smem_base + Int32(ctrl_off + 8), arg1_d)
                    st_shared_i32(smem_base + Int32(ctrl_off + 12), arg2_d)
                cute.arch.sync_threads()

                action = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 0))
                rb = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 4))
                arg1 = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 8))
                arg2 = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 12))

                if action == Int32(_ACT_EXIT):
                    running = Int32(0)
                elif action == Int32(_ACT_ROT):
                    combined_expert = block_expert_ids[rb].to(Int32)
                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                    is_valid = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
                    valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                    route_lane = Int32(0)
                    if is_valid != Int32(0):
                        route_lane = r_lane
                    tok_lane = route_lane // Int32(self.top_k)

                    use_ef_rot = Int32(1)
                    if rb + Int32(1) < actual_blocks:
                        if block_expert_ids[rb + Int32(1)].to(Int32) == combined_expert:
                            use_ef_rot = Int32(0)

                    blk_start = arg1 * Int32(blks_per_chunk)
                    blk_end = blk_start + Int32(blks_per_chunk)
                    if blk_end > Int32(rot_nblk):
                        blk_end = Int32(rot_nblk)

                    blk = blk_start + warp_id
                    while blk < blk_end:
                        col0 = blk * Int32(128) + lane * Int32(4)
                        s_off = Int64(combined_expert) * Int64(self.hidden_size) + Int64(col0)
                        uw0 = Uint32(0)
                        uw1 = Uint32(0)
                        if use_ef_rot != Int32(0):
                            uw0, uw1 = _ld_global_nc_v2_u32_l2hint(
                                get_ptr_as_int64(up_suh, s_off), b_l2_policy
                            )
                        else:
                            uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                        r_idx = Int32(0)
                        while r_idx < valid_rows:
                            route_r = cute.arch.shuffle_sync(route_lane, r_idx)
                            tok_r = cute.arch.shuffle_sync(tok_lane, r_idx)
                            x_off = Int64(tok_r) * Int64(self.hidden_size) + Int64(col0)
                            out_off = Int64(route_r) * Int64(self.hidden_size) + Int64(col0)
                            xw0, xw1 = ld_global_nc_v2_u32(get_ptr_as_int64(rotation_input, x_off))
                            xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                            xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                            uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                            uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                            uh0, uh1, uh2, uh3 = self.driver._had128_quad_branchless(
                                uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                            )
                            st_global_v2_u32(
                                rot_up_base + out_off * Int64(2),
                                pack_f32x2_to_f16x2(uh0, uh1),
                                pack_f32x2_to_f16x2(uh2, uh3),
                            )
                            r_idx += Int32(1)
                        blk += Int32(4)

                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        _atomic_add_acq_rel_gpu_i32(
                            ws_state_base + Int64(rb) * Int64(4),
                            Int32(_UNG_ROT_DONE_STEP),
                        )
                elif action == Int32(_ACT_ACT_ONLY):
                    combined_expert = block_expert_ids[rb].to(Int32)
                    live_width = Int32(self.intermediate_size)
                    if cutlass.const_expr(self.compact_weights):
                        live_width = descriptor_map[
                            Int64(3) * Int64(total_experts) + Int64(combined_expert)
                        ].to(Int32)
                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                    is_valid = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
                    valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                    route_lane = Int32(0)
                    if is_valid != Int32(0):
                        route_lane = r_lane
                    if valid_rows > Int32(0) and live_width > Int32(0):
                        self._run_fused_act_ungated_relu2(
                            fc1_base,
                            activated_base,
                            inter_rot_base,
                            combined_expert,
                            live_width,
                            route_lane,
                            valid_rows,
                            warp_id,
                            lane,
                        )
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        _atomic_add_acq_rel_gpu_i32(
                            ws_state_base + Int64(rb) * Int64(4),
                            Int32(_UNG_ACT_READY_BIT),
                        )
                else:
                    # Unified ungated FC1 (up) / FC2 (down) pipelined N64 chunk body.
                    is_fc1_rt = (action == Int32(_ACT_FC1)).to(Int32)
                    if is_fc1_rt == Int32(0):
                        if (arg2 & Int32(2)) != Int32(0) and pdl_signaled == Int32(0):
                            cute.arch.griddepcontrol_launch_dependents()
                            pdl_signaled = Int32(1)
                    output_n_tile = arg1
                    combined_expert = block_expert_ids[rb].to(Int32)
                    descriptor_row = Int32(2)
                    if is_fc1_rt != Int32(0):
                        descriptor_row = Int32(1)

                    live_width = Int32(self.intermediate_size)
                    weight_offset = Int64(0)
                    if cutlass.const_expr(self.compact_weights):
                        live_width = descriptor_map[
                            Int64(3) * Int64(total_experts) + Int64(combined_expert)
                        ].to(Int32)
                        weight_offset = descriptor_map[
                            (Int64(descriptor_row) + Int64(4)) * Int64(total_experts) + Int64(combined_expert)
                        ].to(Int64)

                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                    is_valid = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
                    valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                    route_lane = Int32(0)
                    if is_valid != Int32(0):
                        route_lane = r_lane

                    descriptor = descriptor_map[
                        Int64(descriptor_row) * Int64(total_experts) + Int64(combined_expert)
                    ].to(Int32)

                    if valid_rows > Int32(0) and descriptor >= Int32(0):
                        tier = descriptor >> Int32(self.descriptor_bits)
                        local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
                        t0_lim = tier0_fc2_experts
                        t1_lim = tier1_fc2_experts
                        if is_fc1_rt != Int32(0):
                            t0_lim = tier0_up_experts
                            t1_lim = tier1_up_experts
                        is_t0 = tier == Int32(0) and local_expert < t0_lim
                        is_t1 = tier == Int32(1) and local_expert < t1_lim

                        if is_t0 or is_t1:
                            use_evict_first = Int32(1)
                            if rb + Int32(1) < actual_blocks:
                                if block_expert_ids[rb + Int32(1)].to(Int32) == combined_expert:
                                    use_evict_first = Int32(0)

                            a_tensor_base = activated_base
                            a_stride_bytes = Int32(self.intermediate_size * 2)
                            c_tensor_base = fc2_base
                            c_stride_elem = Int32(self.hidden_size)
                            k_slabs = live_width >> Int32(7)
                            n_chunk = fc2_chunk
                            wait_dep = ((arg2 & Int32(1)) == Int32(0)).to(Int32)
                            dep_mask = Int32(_UNG_ACT_READY_BIT)
                            dep_val = Int32(_UNG_ACT_READY_BIT)
                            out_is_bf16 = Int32(1) if cutlass.const_expr(self.fc2_is_bf16) else Int32(0)
                            if is_fc1_rt != Int32(0):
                                a_tensor_base = rot_up_base
                                a_stride_bytes = Int32(self.hidden_size * 2)
                                c_tensor_base = fc1_base
                                c_stride_elem = Int32(self.intermediate_size)
                                k_slabs = Int32(self.hidden_size // 128)
                                n_chunk = fc1_chunk
                                wait_dep = (arg2 == Int32(0)).to(Int32)
                                dep_mask = Int32(_UNG_ROT_MASK)
                                dep_val = Int32(rot_ready_val)
                                out_is_bf16 = Int32(0)

                            ws_state_addr = ws_state_base + Int64(rb) * Int64(4)
                            # The two planes use the same extent even when
                            # up and down choose different bitrate tiers.
                            cols16 = Int64(self.hidden_size // 16)
                            if is_fc1_rt != Int32(0):
                                cols16 = live_width.to(Int64) >> Int64(4)
                            for t in cutlass.range_constexpr(2):
                                bits = (
                                    self.tier0.trellis_bits
                                    if cutlass.const_expr(t == 0)
                                    else self.tier1.trellis_bits
                                )
                                if tier == Int32(t):
                                    w13 = t0_w13 if cutlass.const_expr(t == 0) else t1_w13
                                    w2 = t0_w2 if cutlass.const_expr(t == 0) else t1_w2
                                    gs13 = t0_w13_global if cutlass.const_expr(t == 0) else t1_w13_global
                                    gs2 = t0_w2_global if cutlass.const_expr(t == 0) else t1_w2_global
                                    payload = get_ptr_as_int64(w2, Int64(0))
                                    scale = cutlass.Float32(1.0)
                                    if is_fc1_rt != Int32(0):
                                        payload = get_ptr_as_int64(w13, Int64(0))
                                        scale = gs13[local_expert].to(cutlass.Float32)
                                    else:
                                        scale = gs2[local_expert].to(cutlass.Float32)
                                    if cutlass.const_expr(self.compact_weights):
                                        offset = weight_offset
                                    else:
                                        offset = Int64(local_expert) * Int64(
                                            self.hidden_size * self.intermediate_size * bits // 32
                                        )
                                    tile_base = offset + Int64(output_n_tile) * Int64(32 * bits)
                                    self._run_gemm_chunk_persistent(
                                        bits,
                                        stages,
                                        a_slab_bytes,
                                        b_stage_bytes,
                                        a_off,
                                        fold_off,
                                        zero16_off,
                                        a_stride_bytes,
                                        c_tensor_base,
                                        c_stride_elem,
                                        scale,
                                        output_n_tile,
                                        n_chunk,
                                        a_tensor_base,
                                        payload,
                                        tile_base,
                                        cols16 * Int64(8 * bits),
                                        k_slabs,
                                        route_lane,
                                        valid_rows,
                                        smem_base,
                                        tid,
                                        warp_row,
                                        w_n,
                                        lane,
                                        use_evict_first,
                                        b_l2_policy,
                                        wait_dep,
                                        ws_state_addr,
                                        dep_mask,
                                        dep_val,
                                        out_is_bf16,
                                    )

                    if is_fc1_rt != Int32(0):
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            old = _atomic_add_acq_rel_gpu_i32(ws_state_base + Int64(rb) * Int64(4), Int32(1))
                            is_last = ((old & Int32(_UNG_FC1_CNT_MASK)) + Int32(1) == fc1_tasks_per_block).to(
                                Int32
                            )
                            st_shared_i32(
                                smem_base + Int32(ctrl_off + 12),
                                is_last << Int32(2),
                            )
                        cute.arch.sync_threads()
                        if (ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 12)) & Int32(4)) != Int32(0):
                            if valid_rows > Int32(0) and live_width > Int32(0):
                                self._run_fused_act_ungated_relu2(
                                    fc1_base,
                                    activated_base,
                                    inter_rot_base,
                                    combined_expert,
                                    live_width,
                                    route_lane,
                                    valid_rows,
                                    warp_id,
                                    lane,
                                )
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                _atomic_add_acq_rel_gpu_i32(
                                    ws_state_base + Int64(rb) * Int64(4),
                                    Int32(_UNG_ACT_READY_BIT),
                                )

        # Unique final exiting CTA resets workspace header (and inline state if used)
        # back to zeros for CUDA graph replay.
        cute.arch.sync_threads()
        if tid == Int32(0):
            exited = _atomic_add_acq_rel_gpu_i32(ws_base + Int64(_UNG_WS_EXIT_COUNT * 4), Int32(1))
            is_last_cta = (exited + Int32(1) == persistent_ctas).to(Int32)
            st_shared_i32(smem_base + Int32(ctrl_off + 16), is_last_cta)
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 16)) != Int32(0):
            ws_used = Int32(_UNG_WS_HEADER) + max_live_blocks
            if use_scratch_state != Int32(0):
                ws_used = Int32(_UNG_WS_HEADER)
            idx = tid
            while idx < ws_used:
                _st_global_relaxed_gpu_i32(ws_base + Int64(idx) * Int64(4), Int32(0))
                idx += Int32(cta_threads)
        if pdl_signaled == Int32(0):
            cute.arch.griddepcontrol_launch_dependents()
