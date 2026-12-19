"""SM121 (GB10) FITQ SyAv (t2/t3) small-M & med-M non-cooperative decode/verify kernel.

Extends ``W4A16MixedTrellisK4Decode`` strictly for FITQ SyAv (2-bit/3-bit) tiers
so all existing K4/K6/MCG/MUL1 cubins remain 100% byte-identical.

Key SM121 SyAv specializations (100% bit-identical to ``W4A16MixedTrellisKernel``
and the ``#619`` SyAv oracle):
1. ``max_bits <= 3`` shrinks B stages by 2x vs K6, fitting ``stages = 4`` at
   **4 resident CTAs/SM (192 CTAs = 16 warps/SM)** for BOTH ``m=1`` (15.4 KB)
   and ``m=2..16`` (22.6 KB <= 24.5 KB) in ``persistent_smallm_kernel``, and
   automatically pinning all 4 FC2 A slabs for ``I <= 512`` across ``fc2_chunk=4``
   multi-tile chunks.
2. Zero-atomic static first-task dispatch by ``bidx`` + deterministic phase
   cursors (no ``ws_ready_base`` queue!) in ``persistent_smallm_kernel``: idle
   CTAs immediately claim FC2 tasks at t=0 and prefetch cold ``W2`` slabs in
   parallel with ``rot + FC1 + act``; surplus CTAs exit early without touching
   global atomics.
3. Fused ``fc1_fused_pair_medm_kernel`` for ``m > 16`` (e.g. ``m=32``): computes
   Gate (``N=128``) -> exact FP16 in SMEM -> Up (``N=128``) -> exact FP16 in
   SMEM -> in-kernel ``_activate_h128_quad`` directly into ``activated``,
   completely eliminating ``act_kernel`` and all ``fc1`` DRAM traffic, paired
   with 3-stage double-buffered ``fc2_kernel``.
4. Hoisted zero-division 16-byte ``cp.async.cg`` B-slab loaders (with low-reg
   inline fallback for ``cta_threads == 64`` guaranteeing ``STACK == 0`` on all
   shapes including ``H=256, I=256, tile_n=128``), predicated K3 third-word LDS
   (25% of lanes), 2-reg exact zero-point MMA folded before cross-warp chain
   reduction, and chunk-hoisted zero-point reuse.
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
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ldmatrix_m8n8x2_b16,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_shared_f16_from_f32,
    st_shared_i32,
    st_shared_v4_f32,
    st_shared_v4_u32,
)
from b12x.gemm.trellis_linear._fitq import (
    FITQ_SYAV_ZERO_POINT,
    FITQ_T2,
    FITQ_T3,
    fitq_syav_lane_keys,
    fitq_syav_lane_layout,
    fitq_syav_windows,
    fitq_syav_windows_to_half2x4,
)
from b12x.moe._shared.trellis_codebooks import FITQ

from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_k4 import (
    _ACT_EXIT,
    _ACT_FC1,
    _ACT_FC2,
    _ACT_READY_BIT,
    _ACT_ROT,
    _A_SLAB_BYTES_FULL,
    _A_SLAB_BYTES_M1,
    _CACHE_ACT_READY_BIT,
    _CACHE_ROT_READY_BIT,
    _CACHE_TAG_MASK,
    _CACHE_VALID_BIT,
    _CACHE_VALID_SHIFT,
    _FC1_CNT_MASK,
    _FC1_SLAB_STAGES,
    _K4_SMALLM_MAX_ROWS,
    _PERSISTENT_CTAS_PER_SM,
    _ROT_DONE_STEP,
    _ROT_MASK,
    _WS_EXIT_COUNT,
    _WS_FC1_CURSOR,
    _WS_FC2_CURSOR,
    _WS_HEADER,
    _WS_ROT_CURSOR,
    W4A16MixedTrellisK4Decode,
    _atomic_add_acq_rel_gpu_i32,
    _atomic_add_relaxed_gpu_i32,
    _cp_async4_l2hint,
    _cp_async4_pred_l2hint,
    _k4_smem_layout,
    _ld_global_acquire_gpu_i32,
    _ld_global_nc_v2_u32_l2hint,
    _nanosleep,
    _st_global_relaxed_gpu_i32,
)


def _syav_sm121_persistent_smem_layout(
    max_bits: int,
    stages: int,
    a_slab_bytes: int,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(b_stage_bytes, a_off, fold_off, zero16_off, ctrl_off, total_words)``
    with 48 B control area for zero-atomic first-task persistent dispatch."""
    cta_n_blocks = 4  # tile_n = 64
    b_stage_bytes = 8 * cta_n_blocks * 32 * max_bits
    a_off = stages * b_stage_bytes
    fold_off = a_off + stages * a_slab_bytes
    fold_bytes = 2 * 32 * 2 * 16  # 2048 B
    out_bytes = 8 * (64 + 8) * 2
    zero16_off = ((max(fold_off + fold_bytes, out_bytes) + 15) // 16) * 16
    ctrl_off = zero16_off + 16
    total_bytes = ((ctrl_off + 48 + 15) // 16) * 16
    return b_stage_bytes, a_off, fold_off, zero16_off, ctrl_off, total_bytes // 4


def _syav_medm_pair_smem_layout(
    tile_n: int,
    max_bits: int,
    stages: int,
) -> tuple[int, int, int, int, int]:
    """Return ``(b_stage_bytes, a_off, fold_off, zero16_off, total_words)``
    for fused ``(gate + up + act)`` ``tile_n = 128, cta_threads = 128``.

    Gate output (8 x 136 FP16 = 2176 B) is folded at offset 0 (reusing B slabs
    after K-loop) and cached in 4 u32 registers/thread before Up runs, while
    ``fold_off = 2176`` (4096 B) stays disjoint inside B slabs (total 6272 B
    <= 12288 B at K2 stages=3). Omitting the trailing 16 B ``zero16_off``
    (``zero16_off = -1``; out-of-range lanes alias valid row 0 of the A slab
    whose rows >= valid_rows are never stored) keeps total SMEM at an exact
    1024 B multiple: 18,432 B (K2, 5 CTAs/SM) and 24,576 B (K3, 4 CTAs/SM) at
    full ``stages = 3``.
    """
    cta_n_blocks = tile_n // 16
    b_stage_bytes = 8 * cta_n_blocks * 32 * max_bits
    a_off = stages * b_stage_bytes
    fold_off = 8 * (tile_n + 8) * 2  # 2176 B (disjoint from [0..2176) out_base)
    total_bytes = a_off + stages * _A_SLAB_BYTES_FULL
    return b_stage_bytes, a_off, fold_off, -1, total_bytes // 4


@cute.jit
def _load_syav_words(
    tb: Int32,
    w0_b: Int32,
    w1_b: Int32,
    w2_b: Int32,
    cross,
):
    t0 = ld_shared_u32(tb + w0_b)
    t1 = ld_shared_u32(tb + w1_b)
    t2 = t1
    if cutlass.const_expr(cross is not None):
        if cross:
            t2 = ld_shared_u32(tb + w2_b)
    return t0, t1, t2


@cute.jit
def _consume_slab_syav(
    bits: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    double_buf: cutlass.Constexpr[bool],
    b_stage_base: Int32,
    a_rd_stage0: Int32,
    a_rd_stage1: Int32,
    a_sub_stride: Int32,
    warp_row: Int32,
    w_n: Int32,
    w0_b: Int32,
    w1_b: Int32,
    w2_b: Int32,
    o0: Int32,
    o1: Int32,
    cross,
    k0: Uint32,
    k1: Uint32,
    acc,
    zacc,
    compute_zp,
):
    """Consume one K128 SMEM slab of FITQ SyAv K2/K3 tiles with pipelined LDS + exact 2-reg ZP."""
    cta_n_blocks = tile_n // 16
    tile_bytes = 32 * bits
    k16_bytes = cta_n_blocks * tile_bytes
    kind = FITQ_T2 if bits == 2 else FITQ_T3
    zp = Uint32(FITQ_SYAV_ZERO_POINT * 0x10001)

    b_warp_base = (
        b_stage_base
        + warp_row * Int32(2 * k16_bytes)
        + w_n * Int32(n_frags * tile_bytes)
    )

    if cutlass.const_expr(double_buf):
        sub_steps = ((0, 0), (0, 1), (1, 0), (1, 1))
        a0_cur, a1_cur = ldmatrix_m8n8x2_b16(a_rd_stage0)
        t0_cur = []
        t1_cur = []
        t2_cur = []
        for jj in cutlass.range_constexpr(n_frags):
            u0, u1, u2 = _load_syav_words(
                b_warp_base + Int32(jj * tile_bytes), w0_b, w1_b, w2_b, cross
            )
            t0_cur.append(u0)
            t1_cur.append(u1)
            t2_cur.append(u2)
        for s_idx in cutlass.range_constexpr(4):
            x0_0, x1_0 = fitq_syav_windows(
                t0_cur[0], t1_cur[0], t2_cur[0], o0, o1, cross, kind
            )
            o0_0, o1_0, o2_0, o3_0 = fitq_syav_windows_to_half2x4(x0_0, x1_0, k0, k1)
            if cutlass.const_expr(s_idx + 1 < 4):
                nxt_sub, nxt_kk = sub_steps[s_idx + 1]
                nxt_sub_off = Int32(0) if cutlass.const_expr(nxt_sub == 0) else a_sub_stride
                nxt_a_addr = (
                    a_rd_stage0 if cutlass.const_expr(nxt_kk == 0) else a_rd_stage1
                ) + nxt_sub_off
                a0_nxt, a1_nxt = ldmatrix_m8n8x2_b16(nxt_a_addr)
                nxt_b_base = b_warp_base + Int32((nxt_sub * 4 + nxt_kk) * k16_bytes)
                t0_nxt = []
                t1_nxt = []
                t2_nxt = []
                for jj in cutlass.range_constexpr(n_frags):
                    u0, u1, u2 = _load_syav_words(
                        nxt_b_base + Int32(jj * tile_bytes), w0_b, w1_b, w2_b, cross
                    )
                    t0_nxt.append(u0)
                    t1_nxt.append(u1)
                    t2_nxt.append(u2)
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc[0][0], acc[1][0], acc[2][0], acc[3][0],
                o0_0, o2_0, o1_0, o3_0, a0_cur, a1_cur,
            )
            acc[0][0], acc[1][0], acc[2][0], acc[3][0] = d0, d1, d2, d3
            for jj in cutlass.range_constexpr(1, n_frags):
                x0, x1 = fitq_syav_windows(
                    t0_cur[jj], t1_cur[jj], t2_cur[jj], o0, o1, cross, kind
                )
                o0_j, o1_j, o2_j, o3_j = fitq_syav_windows_to_half2x4(x0, x1, k0, k1)
                d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc[jj * 4 + 0][0], acc[jj * 4 + 1][0], acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    o0_j, o2_j, o1_j, o3_j, a0_cur, a1_cur,
                )
                acc[jj * 4 + 0][0] = d0
                acc[jj * 4 + 1][0] = d1
                acc[jj * 4 + 2][0] = d2
                acc[jj * 4 + 3][0] = d3
            if compute_zp != Int32(0):
                zd0, zd1, _zd2, _zd3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    zacc[0][0], zacc[1][0], zacc[0][0], zacc[1][0],
                    zp, zp, zp, zp, a0_cur, a1_cur,
                )
                zacc[0][0] = zd0
                zacc[1][0] = zd1
            if cutlass.const_expr(s_idx + 1 < 4):
                a0_cur, a1_cur = a0_nxt, a1_nxt
                t0_cur, t1_cur, t2_cur = t0_nxt, t1_nxt, t2_nxt
    else:
        for sub in cutlass.range_constexpr(2):
            sub_off = Int32(0) if cutlass.const_expr(sub == 0) else a_sub_stride
            for kk in cutlass.range_constexpr(2):
                a_addr = (
                    a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1
                ) + sub_off
                a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
                b_sub_base = b_warp_base + Int32((sub * 4 + kk) * k16_bytes)
                for jj in cutlass.range_constexpr(n_frags):
                    u0_c, u1_c, u2_c = _load_syav_words(
                        b_sub_base + Int32(jj * tile_bytes),
                        w0_b, w1_b, w2_b, cross,
                    )
                    x0, x1 = fitq_syav_windows(u0_c, u1_c, u2_c, o0, o1, cross, kind)
                    o0_j, o1_j, o2_j, o3_j = fitq_syav_windows_to_half2x4(x0, x1, k0, k1)
                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj * 4 + 0][0],
                        acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0],
                        acc[jj * 4 + 3][0],
                        o0_j,
                        o2_j,
                        o1_j,
                        o3_j,
                        a0,
                        a1,
                    )
                    acc[jj * 4 + 0][0] = d0
                    acc[jj * 4 + 1][0] = d1
                    acc[jj * 4 + 2][0] = d2
                    acc[jj * 4 + 3][0] = d3
                if compute_zp != Int32(0):
                    zd0, zd1, _zd2, _zd3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        zacc[0][0], zacc[1][0], zacc[0][0], zacc[1][0],
                        zp, zp, zp, zp, a0, a1,
                    )
                    zacc[0][0] = zd0
                    zacc[1][0] = zd1


class W4A16MixedTrellisSyAvDecode(W4A16MixedTrellisK4Decode):
    """SM121 (GB10) non-cooperative FITQ SyAv (t2/t3) decode/verify kernel."""

    SYAV_DECODE_VERSION = 5

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        descriptor_bits: int = 9,
        compact_weights: bool = False,
        persistent_stages_m1: int | None = None,
        persistent_stages_smallm: int | None = None,
        medm_fc1_stages: int | None = None,
        fc2_stages: int | None = None,
        rot_splits_m1: int | None = None,
        rot_splits_other: int | None = None,
        m1_fc1_chunk: int = 1,
        medm_fused_pair: bool = True,
    ):
        W4A16MixedTrellisKernel.__init__(
            self,
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            descriptor_bits=descriptor_bits,
            paired_boundary=None,
            compact_weights=compact_weights,
            token_major_rotation=False,
        )
        if (
            self.tier0.trellis_codebook != FITQ
            or self.tier0.trellis_bits not in (2, 3)
            or self.tier1.trellis_bits not in (2, 3)
            or self.compact_weights
            or self.driver.moe_block_size != 8
            or self.driver.fc2.moe_block_size != 8
            or self.driver.fc2.schedule_route_block_factor != 1
            or self.driver.direct_topk_routes
            or self.driver.fused_input_rotation
            or self.driver.broadcast_suh
            or self.driver.coupled_hadamard
            or self.driver.rotation_input_dtype != "bf16"
            or self.driver.fc1.tile_k != 64
            or self.driver.fc2.tile_k != 64
            or self.hidden_size % 128 != 0
            or self.intermediate_size % 128 != 0
        ):
            raise ValueError(
                "W4A16MixedTrellisSyAvDecode requires SM121 FITQ SyAv (t2/t3) non-compact m8 geometry"
            )
        self.is_fitq = True
        self.t0_fitq_unit = float(self.tier0.fc1.fitq_output_unit)
        self.t1_fitq_unit = float(self.tier1.fc1.fitq_output_unit)
        self.max_bits = max(int(self.tier0.trellis_bits), int(self.tier1.trellis_bits))
        self.is_m1_bucket = int(self.size_m) == 1
        self.decode_policy_profile = "fitq_syav_sm121"
        self.ernie_sm121 = False
        self.use_bw_aw_decode = False
        self.use_branchless_rot = True
        self.use_act_l2_evict = True
        self.sync_before_poll_and_epilogue = True
        # Static capacity/device dispatch guarantees strict spec == decode invariance.
        self.static_persistent_dispatch = True
        self.keep_l2_small_m1 = False
        self.m1_fc1_chunk = int(m1_fc1_chunk)

        # At max_bits <= 3, stages=4 fits <= 24576 B (4 CTAs/SM = 192 CTAs) for
        # BOTH m=1 (15.4 KB) and m=2..16 (22.6 KB), and auto-pins FC2 A for I <= 512.
        self.persistent_stages = (
            int(persistent_stages_m1) if (self.is_m1_bucket and persistent_stages_m1 is not None)
            else int(persistent_stages_smallm) if ((not self.is_m1_bucket) and persistent_stages_smallm is not None)
            else 4
        )
        self.persistent_a_slab_bytes = (
            _A_SLAB_BYTES_M1 if self.is_m1_bucket else _A_SLAB_BYTES_FULL
        )
        self.smallm_fc1_tile_n = 64
        self.medm_fc1_tile_n = 128
        self.fc2_tile_n = 128
        self.has_medm_arm = int(self.size_m) > _K4_SMALLM_MAX_ROWS
        self.medm_fused_pair = bool(medm_fused_pair and self.has_medm_arm)
        self.wait_nanosleep = 16
        rot_nblk = self.hidden_size // 128
        if self.is_m1_bucket:
            if rot_splits_m1 is not None:
                self.rot_splits = int(rot_splits_m1)
            elif rot_nblk >= 8 and rot_nblk % 4 == 0:
                self.rot_splits = 4
            elif rot_nblk == 12:
                self.rot_splits = 3
            else:
                self.rot_splits = 1
        else:
            if rot_splits_other is not None:
                self.rot_splits = int(rot_splits_other)
            elif rot_nblk >= 4 and rot_nblk % 2 == 0:
                self.rot_splits = 2
            else:
                self.rot_splits = 1
        self.preserve_parent_shared_words = False
        self.medm_fc1_stages = _FC1_SLAB_STAGES if medm_fc1_stages is None else int(medm_fc1_stages)
        self.fc2_stages = 2 if fc2_stages is None else int(fc2_stages)

        _, _, _, _, _, persistent_words = _syav_sm121_persistent_smem_layout(
            self.max_bits,
            self.persistent_stages,
            self.persistent_a_slab_bytes,
        )
        self.persistent_ctas_per_sm = (
            4 if (persistent_words * 4 <= 24576) else _PERSISTENT_CTAS_PER_SM
        )
        max_words = persistent_words
        specs = [
            (self.smallm_fc1_tile_n, _FC1_SLAB_STAGES),
            (self.fc2_tile_n, self.fc2_stages),
        ]
        if self.has_medm_arm and not self.medm_fused_pair:
            specs.append((self.medm_fc1_tile_n, self.medm_fc1_stages))
        for tile_n, stages in specs:
            _, _, _, words = _k4_smem_layout(tile_n, self.max_bits, stages)
            if words > max_words:
                max_words = words
        if self.medm_fused_pair:
            _, _, _, _, pair_words = _syav_medm_pair_smem_layout(
                self.medm_fc1_tile_n, self.max_bits, self.medm_fc1_stages
            )
            if pair_words > max_words:
                max_words = pair_words
        self.shared_words = max_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "sm121_fitq_syav_decode",
                self.SYAV_DECODE_VERSION,
                self.fc2_stages,
                self.m1_fc1_chunk,
                self.medm_fused_pair,
            ),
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
        t0_w13_global = flat(t0_w13_global_ptr, tier0_gate * cutlass.Int64(self.driver.fc1_cols))
        t1_w13_global = flat(t1_w13_global_ptr, tier1_gate * cutlass.Int64(self.driver.fc1_cols))
        t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2 * cutlass.Int64(self.hidden_size))
        t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2 * cutlass.Int64(self.hidden_size))
        descriptor_map = flat(descriptor_map_ptr, cutlass.Int64(3) * total_experts)
        global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(cutlass.Int64))
        intermediate_rotations = flat(
            intermediate_rotations_ptr,
            total_experts * cutlass.Int64(3 * self.intermediate_size),
        )
        gate_suh = flat(gate_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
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

        if cutlass.const_expr(self.medm_fused_pair):
            rot_units = live_routes * Int32(self.hidden_size // 128)
            rot_ctas = (rot_units + Int32(7)) // Int32(8)
            if rot_ctas < Int32(1):
                rot_ctas = Int32(1)
            pair_fc1_n_tiles = self.intermediate_size // self.medm_fc1_tile_n
            fc2_n_tiles = self.hidden_size // self.fc2_tile_n

            self.rot_kernel(
                rotation_input,
                rotation_gate,
                rotation_up,
                gate_suh,
                up_suh,
                raw_topk_ids,
                global_to_combined,
                route_num_experts,
                tier0_num_experts + tier1_num_experts,
                active_m,
            ).launch(
                grid=(rot_ctas, 1, 1),
                block=[256, 1, 1],
                stream=stream,
            )
            self.fc1_fused_pair_medm_kernel(
                rotation_gate,
                rotation_up,
                t0_w13,
                t0_w13_global,
                t1_w13,
                t1_w13_global,
                activated,
                intermediate_rotations,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                tier0_num_experts,
                tier1_num_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
                active_m,
            ).launch(
                grid=(pair_fc1_n_tiles, max_live_blocks, 1),
                block=[128, 1, 1],
                # PDL contract: every live and early-exit CTA waits via
                # griddepcontrol_wait() (Pass 1 pdl_wait=True, Pass 2/3/tail
                # pdl_waited==0 guards) before reading rotation_gate/rotation_up.
                use_pdl=True,
                stream=stream,
            )
            self.fc2_kernel(
                activated,
                t0_w2,
                t0_w2_global,
                t1_w2,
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
            ).launch(
                grid=(fc2_n_tiles, max_live_blocks, 1),
                block=[128, 1, 1],
                use_pdl=True,
                stream=stream,
            )
        else:
            can_persistent = Int32(0)
            if (
                cutlass.const_expr(not self.has_medm_arm)
                and Int32(_WS_HEADER) + Int32(self.driver.max_m_blocks) <= ws_cap
            ):
                can_persistent = Int32(1)

            if can_persistent != Int32(0):
                persistent_ctas = runtime_sms * Int32(self.persistent_ctas_per_sm)
                self.persistent_smallm_kernel(
                    rotation_input,
                    rotation_gate,
                    rotation_up,
                    gate_suh,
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
                    workspace,
                    packed_route_indices,
                    block_expert_ids,
                    packed_route_count,
                    descriptor_map,
                    tier0_num_experts,
                    tier1_num_experts,
                    tier0_gate_experts,
                    tier1_gate_experts,
                    tier0_up_experts,
                    tier1_up_experts,
                    tier0_fc2_experts,
                    tier1_fc2_experts,
                    active_m,
                    max_live_blocks,
                    persistent_ctas,
                ).launch(
                    grid=(persistent_ctas, 1, 1),
                    block=[128, 1, 1],
                    min_blocks_per_mp=self.persistent_ctas_per_sm,
                    stream=stream,
                )
            else:
                do_fused_act = Int32(0)
                if (
                    cutlass.const_expr(not self.has_medm_arm)
                    and Int32(self.driver.max_m_blocks) <= ws_cap
                ):
                    do_fused_act = Int32(1)
                act_units = live_routes * Int32(self.intermediate_size // 128)
                act_ctas = (act_units + Int32(3)) // Int32(4)
                if act_ctas < Int32(1):
                    act_ctas = Int32(1)
                smallm_fc1_n_tiles = (2 * self.intermediate_size) // self.smallm_fc1_tile_n
                smallm_fc1_threads = 128 if self.smallm_fc1_tile_n == 128 else 64
                fc2_n_tiles = self.hidden_size // self.fc2_tile_n
                fc2_threads = 128 if self.fc2_tile_n == 128 else 64

                if cutlass.const_expr(not self.has_medm_arm):
                    self.fc1_fused_smallm_kernel(
                        rotation_input,
                        gate_suh,
                        up_suh,
                        t0_w13,
                        t0_w13_global,
                        t1_w13,
                        t1_w13_global,
                        fc1,
                        activated,
                        intermediate_rotations,
                        workspace,
                        packed_route_indices,
                        block_expert_ids,
                        packed_route_count,
                        descriptor_map,
                        tier0_num_experts,
                        tier1_num_experts,
                        tier0_gate_experts,
                        tier1_gate_experts,
                        tier0_up_experts,
                        tier1_up_experts,
                        active_m,
                        do_fused_act,
                    ).launch(
                        grid=(smallm_fc1_n_tiles, max_live_blocks, 1),
                        block=[smallm_fc1_threads, 1, 1],
                        stream=stream,
                    )
                else:
                    rot_units = live_routes * Int32(self.hidden_size // 128)
                    rot_ctas = (rot_units + Int32(7)) // Int32(8)
                    if rot_ctas < Int32(1):
                        rot_ctas = Int32(1)
                    medm_fc1_n_tiles = (2 * self.intermediate_size) // self.medm_fc1_tile_n
                    medm_fc1_threads = 128 if self.medm_fc1_tile_n == 128 else 64
                    self.rot_kernel(
                        rotation_input,
                        rotation_gate,
                        rotation_up,
                        gate_suh,
                        up_suh,
                        raw_topk_ids,
                        global_to_combined,
                        route_num_experts,
                        tier0_num_experts + tier1_num_experts,
                        active_m,
                    ).launch(
                        grid=(rot_ctas, 1, 1),
                        block=[256, 1, 1],
                        stream=stream,
                    )
                    self.fc1_prerot_medm_kernel(
                        rotation_gate,
                        rotation_up,
                        t0_w13,
                        t0_w13_global,
                        t1_w13,
                        t1_w13_global,
                        fc1,
                        activated,
                        intermediate_rotations,
                        workspace,
                        packed_route_indices,
                        block_expert_ids,
                        packed_route_count,
                        descriptor_map,
                        tier0_num_experts,
                        tier1_num_experts,
                        tier0_gate_experts,
                        tier1_gate_experts,
                        tier0_up_experts,
                        tier1_up_experts,
                        active_m,
                        do_fused_act,
                    ).launch(
                        grid=(medm_fc1_n_tiles, max_live_blocks, 1),
                        block=[medm_fc1_threads, 1, 1],
                        use_pdl=True,
                        stream=stream,
                    )
                if do_fused_act == Int32(0):
                    self.act_kernel(
                        fc1,
                        activated,
                        intermediate_rotations,
                        raw_topk_ids,
                        global_to_combined,
                        descriptor_map,
                        route_num_experts,
                        tier0_num_experts + tier1_num_experts,
                        active_m,
                    ).launch(
                        grid=(act_ctas, 1, 1),
                        block=[128, 1, 1],
                        use_pdl=True,
                        stream=stream,
                    )
                self.fc2_kernel(
                    activated,
                    t0_w2,
                    t0_w2_global,
                    t1_w2,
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
                ).launch(
                    grid=(fc2_n_tiles, max_live_blocks, 1),
                    block=[fc2_threads, 1, 1],
                    use_pdl=True,
                    stream=stream,
                )

    @cute.jit
    def _hoist_syav_b_offsets(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        b_k16_stride_u32: Int64,
        tid: Int32,
    ):
        """Precompute per-thread byte offsets inside one K128 B-slab (zero divisions in K-loop)."""
        cta_n_blocks = tile_n // 16
        chunks_per_k16 = cta_n_blocks * 2 * bits
        total_chunks = 8 * chunks_per_k16
        iters = (total_chunks + cta_threads - 1) // cta_threads
        offs = []
        valids = []
        for i in cutlass.range_constexpr(iters):
            if cutlass.const_expr((i + 1) * cta_threads <= total_chunks):
                chunk = Int32(i * cta_threads) + tid
                valid = Int32(1)
            else:
                rem = total_chunks - i * cta_threads
                chunk = Int32(i * cta_threads) + cutlass.select_(
                    tid < Int32(rem), tid, Int32(0)
                )
                valid = (tid < Int32(rem)).to(Int32)
            if cutlass.const_expr((chunks_per_k16 & (chunks_per_k16 - 1)) == 0):
                sh = chunks_per_k16.bit_length() - 1
                k16 = chunk >> Int32(sh)
                in_k16 = chunk & Int32(chunks_per_k16 - 1)
            else:
                k16 = chunk // Int32(chunks_per_k16)
                in_k16 = chunk - k16 * Int32(chunks_per_k16)
            off_b = (Int64(k16) * b_k16_stride_u32 + Int64(in_k16 * 4)) * Int64(4)
            offs.append(off_b)
            valids.append(valid)
        return offs, valids

    @cute.jit
    def _fetch_b_slab_syav_inline(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_base_addr: Int64,
        b_k16_stride_u32: Int64,
        tid: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        """Low-register inline B-slab loader for cta_threads == 64 (avoids STACK spills)."""
        cta_n_blocks = tile_n // 16
        chunks_per_k16 = cta_n_blocks * 2 * bits
        total_chunks = 8 * chunks_per_k16
        iters = (total_chunks + cta_threads - 1) // cta_threads
        b_dst_tid = cute.arch.shuffle_sync(b_stage_base + tid * Int32(16), lane)
        for i in cutlass.range_constexpr(iters):
            chunk = Int32(i * cta_threads) + tid
            dst = b_dst_tid + Int32(i * cta_threads * 16)
            if cutlass.const_expr((i + 1) * cta_threads <= total_chunks):
                if cutlass.const_expr((chunks_per_k16 & (chunks_per_k16 - 1)) == 0):
                    sh = chunks_per_k16.bit_length() - 1
                    k16 = chunk >> Int32(sh)
                    in_k16 = chunk & Int32(chunks_per_k16 - 1)
                else:
                    k16 = chunk // Int32(chunks_per_k16)
                    in_k16 = chunk - k16 * Int32(chunks_per_k16)
                src = b_slab_base_addr + (Int64(k16) * b_k16_stride_u32 + Int64(in_k16 * 4)) * Int64(4)
                if use_evict_first != Int32(0):
                    _cp_async4_l2hint(dst, src, b_l2_policy)
                else:
                    cp_async4_shared_global(dst, src)
            else:
                rem = total_chunks - i * cta_threads
                valid = (tid < Int32(rem)).to(Int32)
                c_safe = Int32(i * cta_threads) + cutlass.select_(tid < Int32(rem), tid, Int32(0))
                if cutlass.const_expr((chunks_per_k16 & (chunks_per_k16 - 1)) == 0):
                    sh = chunks_per_k16.bit_length() - 1
                    k16 = c_safe >> Int32(sh)
                    in_k16 = c_safe & Int32(chunks_per_k16 - 1)
                else:
                    k16 = c_safe // Int32(chunks_per_k16)
                    in_k16 = c_safe - k16 * Int32(chunks_per_k16)
                src = b_slab_base_addr + (Int64(k16) * b_k16_stride_u32 + Int64(in_k16 * 4)) * Int64(4)
                if use_evict_first != Int32(0):
                    _cp_async4_pred_l2hint(dst, src, valid, b_l2_policy)
                else:
                    cp_async4_shared_global_pred(dst, src, valid)

    @cute.jit
    def _fetch_b_slab_syav(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_base_addr: Int64,
        b_offs,
        b_valids,
        tid: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        b_k16_stride_u32: Int64 = Int64(0),
    ):
        if cutlass.const_expr(cta_threads == 64):
            self._fetch_b_slab_syav_inline(
                bits, tile_n, cta_threads, b_stage_base, b_slab_base_addr,
                b_k16_stride_u32, tid, lane, use_evict_first, b_l2_policy,
            )
            return
        cta_n_blocks = tile_n // 16
        total_chunks = 8 * cta_n_blocks * 2 * bits
        iters = (total_chunks + cta_threads - 1) // cta_threads
        b_dst_tid = cute.arch.shuffle_sync(b_stage_base + tid * Int32(16), lane)
        if use_evict_first != Int32(0):
            for i in cutlass.range_constexpr(iters):
                dst = b_dst_tid + Int32(i * cta_threads * 16)
                src = b_slab_base_addr + b_offs[i]
                if cutlass.const_expr((i + 1) * cta_threads <= total_chunks):
                    _cp_async4_l2hint(dst, src, b_l2_policy)
                else:
                    _cp_async4_pred_l2hint(dst, src, b_valids[i], b_l2_policy)
        else:
            for i in cutlass.range_constexpr(iters):
                dst = b_dst_tid + Int32(i * cta_threads * 16)
                src = b_slab_base_addr + b_offs[i]
                if cutlass.const_expr((i + 1) * cta_threads <= total_chunks):
                    cp_async4_shared_global(dst, src)
                else:
                    cp_async4_shared_global_pred(dst, src, b_valids[i])

    @cute.jit
    def _run_gemm_kloop(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        n_frags: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_slab_bytes: cutlass.Constexpr[int],
        fused_rot: cutlass.Constexpr[bool],
        pdl_wait: cutlass.Constexpr[bool],
        pdl_signal_after_wait: cutlass.Constexpr[bool],
        enable_rot_wait: cutlass.Constexpr[bool],
        b_stage_bytes: cutlass.Constexpr[int],
        a_off: cutlass.Constexpr[int],
        zero16_off: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        x_input: cute.Tensor,
        suh_ptr_base: Int64,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        tok_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_id: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        wait_rot: Int32,
        ws_state_addr: Int64,
        acc,
    ):
        a_base = smem_base + Int32(a_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        if cutlass.const_expr(zero16_off < 0):
            # valid_rows > 0 is guaranteed by caller; rows >= valid_rows alias row 0
            # (valid finite FP16) and are never read/stored in the epilogue.
            r_eff = cutlass.select_(r_ldm < valid_rows, r_ldm, Int32(0))
            a_rd_base0 = a_base + (((r_eff << Int32(4)) + (k_base ^ r_eff)) << Int32(4))
            a_rd_base1 = a_base + (
                ((r_eff << Int32(4)) + ((k_base + Int32(2)) ^ r_eff)) << Int32(4)
            )
            a_stage_stride = Int32(a_slab_bytes)
            a_sub_stride = Int32(128)
        else:
            zero16_addr = smem_base + Int32(zero16_off)
            a_rd_base0 = zero16_addr
            a_rd_base1 = zero16_addr
            a_stage_stride = Int32(0)
            a_sub_stride = Int32(0)
            if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
                if r_ldm == Int32(0) and valid_rows > Int32(0):
                    a_rd_base0 = a_base + (k_base << Int32(4))
                    a_rd_base1 = a_base + ((k_base + Int32(2)) << Int32(4))
                    a_stage_stride = Int32(a_slab_bytes)
                    a_sub_stride = Int32(128)
            else:
                if r_ldm < valid_rows:
                    a_rd_base0 = a_base + (
                        ((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4)
                    )
                    a_rd_base1 = a_base + (
                        ((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4)
                    )
                    a_stage_stride = Int32(a_slab_bytes)
                    a_sub_stride = Int32(128)

        kind = FITQ_T2 if bits == 2 else FITQ_T3
        w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
        w0_b = w0 * Int32(4)
        w1_b = w1 * Int32(4)
        w2_b = w2 * Int32(4)
        k0, k1 = fitq_syav_lane_keys(lane)
        use_double_buf = (n_frags <= 2) or (cta_threads == 128 and not fused_rot)

        b_tile_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)
        b_offs = []
        b_valids = []
        if cutlass.const_expr(cta_threads != 64):
            b_offs, b_valids = self._hoist_syav_b_offsets(
                bits, tile_n, cta_threads, b_k16_stride_u32, tid
            )

        a_row_base0 = Int64(0)
        a_swz_off0 = Int32(0)
        a_valid0 = Int32(0)
        a_row_base1 = Int64(0)
        a_swz_off1 = Int32(0)
        a_valid1 = Int32(0)
        if cutlass.const_expr(not fused_rot):
            row0 = tid >> Int32(4)
            c0 = tid & Int32(15)
            route0 = cute.arch.shuffle_sync(route_lane, row0)
            if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
                a_swz_off0 = c0 << Int32(4)
                a_valid0 = (row0 == Int32(0) and valid_rows > Int32(0)).to(Int32)
            else:
                a_swz_off0 = ((row0 << Int32(4)) + (c0 ^ row0)) << Int32(4)
                a_valid0 = (row0 < valid_rows).to(Int32)
            a_row_base0 = (
                a_tensor_base
                + Int64(route0) * Int64(a_stride_bytes)
                + Int64(c0 << Int32(4))
            )
            if cutlass.const_expr(cta_threads == 64):
                idx1 = tid + Int32(64)
                row1 = idx1 >> Int32(4)
                c1 = idx1 & Int32(15)
                route1 = cute.arch.shuffle_sync(route_lane, row1)
                a_swz_off1 = ((row1 << Int32(4)) + (c1 ^ row1)) << Int32(4)
                a_row_base1 = (
                    a_tensor_base
                    + Int64(route1) * Int64(a_stride_bytes)
                    + Int64(c1 << Int32(4))
                )
                a_valid1 = (row1 < valid_rows).to(Int32)

        zacc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(2)]
        zacc[0].fill(0.0)
        zacc[1].fill(0.0)

        # Prologue
        if cutlass.const_expr(pdl_wait):
            self._fetch_b_slab_syav(
                bits, tile_n, cta_threads, smem_base, b_tile_base_addr,
                b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy, b_k16_stride_u32,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(pdl_signal_after_wait):
                cute.arch.griddepcontrol_launch_dependents()
            self._fetch_a_prerot_slab(
                cta_threads, a_base, a_row_base0, a_swz_off0, a_valid0,
                a_row_base1, a_swz_off1, a_valid1, Int32(0),
            )
            cute.arch.cp_async_commit_group()
            if k_slabs > Int32(1):
                self._fetch_b_slab_syav(
                    bits, tile_n, cta_threads,
                    smem_base + Int32(b_stage_bytes),
                    b_tile_base_addr + b_slab_step_bytes,
                    b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy, b_k16_stride_u32,
                )
                self._fetch_a_prerot_slab(
                    cta_threads, a_base + Int32(a_slab_bytes),
                    a_row_base0, a_swz_off0, a_valid0,
                    a_row_base1, a_swz_off1, a_valid1, Int32(1),
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        else:
            self._fetch_b_slab_syav(
                bits, tile_n, cta_threads, smem_base, b_tile_base_addr,
                b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy, b_k16_stride_u32,
            )
            if cutlass.const_expr(not fused_rot):
                self._fetch_a_prerot_slab(
                    cta_threads, a_base, a_row_base0, a_swz_off0, a_valid0,
                    a_row_base1, a_swz_off1, a_valid1, Int32(0),
                )
            cute.arch.cp_async_commit_group()
            if k_slabs > Int32(1):
                self._fetch_b_slab_syav(
                    bits, tile_n, cta_threads,
                    smem_base + Int32(b_stage_bytes),
                    b_tile_base_addr + b_slab_step_bytes,
                    b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy, b_k16_stride_u32,
                )
                if cutlass.const_expr(not fused_rot):
                    self._fetch_a_prerot_slab(
                        cta_threads, a_base + Int32(a_slab_bytes),
                        a_row_base0, a_swz_off0, a_valid0,
                        a_row_base1, a_swz_off1, a_valid1, Int32(1),
                    )
                cute.arch.cp_async_commit_group()
            if cutlass.const_expr(fused_rot):
                self._rotate_a_fused_slab(
                    cta_threads, x_input, suh_ptr_base, a_base,
                    tok_lane, valid_rows, Int32(0), warp_id, lane,
                )
                if k_slabs > Int32(1):
                    self._rotate_a_fused_slab(
                        cta_threads, x_input, suh_ptr_base,
                        a_base + Int32(a_slab_bytes),
                        tok_lane, valid_rows, Int32(1), warp_id, lane,
                    )
            if k_slabs > Int32(1):
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

        # Main K-loop
        if cutlass.const_expr(stages == 2):
            stage = Int32(0)
            s = Int32(0)
            while s < k_slabs:
                a_stage_off = stage * a_stage_stride
                _consume_slab_syav(
                    bits, tile_n, n_frags, use_double_buf,
                    smem_base + stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                    a_sub_stride, warp_row, w_n,
                    w0_b, w1_b, w2_b, o0, o1, cross, k0, k1,
                    acc, zacc, Int32(1),
                )
                next2 = s + Int32(2)
                if next2 < k_slabs:
                    cute.arch.sync_threads()
                    self._fetch_b_slab_syav(
                        bits, tile_n, cta_threads,
                        smem_base + stage * Int32(b_stage_bytes),
                        b_tile_base_addr + Int64(next2) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy, b_k16_stride_u32,
                    )
                    if cutlass.const_expr(not fused_rot):
                        self._fetch_a_prerot_slab(
                            cta_threads, a_base + stage * Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0,
                            a_row_base1, a_swz_off1, a_valid1, next2,
                        )
                    cute.arch.cp_async_commit_group()
                    if cutlass.const_expr(fused_rot):
                        self._rotate_a_fused_slab(
                            cta_threads, x_input, suh_ptr_base,
                            a_base + stage * Int32(a_slab_bytes),
                            tok_lane, valid_rows, next2, warp_id, lane,
                        )
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()
                elif s + Int32(1) < k_slabs:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                stage = stage ^ Int32(1)
                s += Int32(1)
        elif cutlass.const_expr(stages == 4):
            stage = Int32(0)
            s = Int32(0)
            while s < k_slabs:
                wr_stage = (stage + Int32(3)) & Int32(3)
                next3 = s + Int32(3)
                if next3 < k_slabs:
                    self._fetch_b_slab_syav(
                        bits, tile_n, cta_threads,
                        smem_base + wr_stage * Int32(b_stage_bytes),
                        b_tile_base_addr + Int64(next3) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy, b_k16_stride_u32,
                    )
                    self._fetch_a_prerot_slab(
                        cta_threads, a_base + wr_stage * Int32(a_slab_bytes),
                        a_row_base0, a_swz_off0, a_valid0,
                        a_row_base1, a_swz_off1, a_valid1, next3,
                    )
                    cute.arch.cp_async_commit_group()
                a_stage_off = stage * a_stage_stride
                _consume_slab_syav(
                    bits, tile_n, n_frags, use_double_buf,
                    smem_base + stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                    a_sub_stride, warp_row, w_n,
                    w0_b, w1_b, w2_b, o0, o1, cross, k0, k1,
                    acc, zacc, Int32(1),
                )
                if next3 < k_slabs:
                    cute.arch.cp_async_wait_group(2)
                    cute.arch.sync_threads()
                elif s + Int32(2) < k_slabs:
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()
                elif s + Int32(1) < k_slabs:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                stage = (stage + Int32(1)) & Int32(3)
                s += Int32(1)
        else:
            stage = Int32(0)
            s = Int32(0)
            while s < k_slabs:
                wr_stage = stage + Int32(2)
                if wr_stage >= Int32(3):
                    wr_stage -= Int32(3)
                next2 = s + Int32(2)
                if next2 < k_slabs:
                    self._fetch_b_slab_syav(
                        bits, tile_n, cta_threads,
                        smem_base + wr_stage * Int32(b_stage_bytes),
                        b_tile_base_addr + Int64(next2) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy, b_k16_stride_u32,
                    )
                    if cutlass.const_expr(not fused_rot):
                        self._fetch_a_prerot_slab(
                            cta_threads, a_base + wr_stage * Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0,
                            a_row_base1, a_swz_off1, a_valid1, next2,
                        )
                    cute.arch.cp_async_commit_group()
                    if cutlass.const_expr(fused_rot):
                        self._rotate_a_fused_slab(
                            cta_threads, x_input, suh_ptr_base,
                            a_base + wr_stage * Int32(a_slab_bytes),
                            tok_lane, valid_rows, next2, warp_id, lane,
                        )
                a_stage_off = stage * a_stage_stride
                _consume_slab_syav(
                    bits, tile_n, n_frags, use_double_buf,
                    smem_base + stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                    a_sub_stride, warp_row, w_n,
                    w0_b, w1_b, w2_b, o0, o1, cross, k0, k1,
                    acc, zacc, Int32(1),
                )
                if next2 < k_slabs:
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()
                elif s + Int32(1) < k_slabs:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                stage += Int32(1)
                if stage == Int32(3):
                    stage = Int32(0)
                s += Int32(1)

        z0 = zacc[0][0]
        z1 = zacc[1][0]
        for jj in cutlass.range_constexpr(n_frags):
            acc[jj * 4 + 0][0] = acc[jj * 4 + 0][0] + z0
            acc[jj * 4 + 1][0] = acc[jj * 4 + 1][0] + z1
            acc[jj * 4 + 2][0] = acc[jj * 4 + 2][0] + z0
            acc[jj * 4 + 3][0] = acc[jj * 4 + 3][0] + z1

    @cute.jit
    def _fold_to_fp16_smem(
        self,
        tile_n: cutlass.Constexpr[int],
        n_frags: cutlass.Constexpr[int],
        fold_off: cutlass.Constexpr[int],
        out_base: Int32,
        acc,
        global_scale_f32: cutlass.Float32,
        smem_base: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        row_scales_addr: Int64,
    ):
        """Fold warp_row 1 -> 0 and store exact rounded FP16 ``8 x (tile_n+8)`` into ``out_base``."""
        # Barrier before writing fold_base: _syav_medm_pair_smem_layout overlays
        # fold_base [2176..6272) onto B slabs [0..stages*b_stage_bytes), and
        # _run_gemm_kloop exits its final K-slab without a trailing sync_threads().
        # Without this barrier, warp_row==1 overwrites stage-0 B weights while
        # warp_row==0 is still reading them in the final K-slab.
        cute.arch.sync_threads()
        fold_base = smem_base + Int32(fold_off)
        out_stride_elem = tile_n + 8
        if warp_row == Int32(1):
            for jj in cutlass.range_constexpr(n_frags):
                f_addr = (
                    fold_base
                    + ((w_n * Int32(n_frags) + Int32(jj)) * Int32(32) + lane) * Int32(16)
                )
                st_shared_v4_f32(
                    f_addr,
                    acc[jj * 4 + 0][0],
                    acc[jj * 4 + 1][0],
                    acc[jj * 4 + 2][0],
                    acc[jj * 4 + 3][0],
                )
        cute.arch.sync_threads()

        if warp_row == Int32(0):
            row0 = (lane & Int32(3)) << Int32(1)
            row1 = row0 + Int32(1)
            col_base = w_n * Int32(n_frags * 16) + (lane >> Int32(2))
            for jj in cutlass.range_constexpr(n_frags):
                f_addr = (
                    fold_base
                    + ((w_n * Int32(n_frags) + Int32(jj)) * Int32(32) + lane) * Int32(16)
                )
                f0, f1, f2, f3 = ld_shared_v4_f32(f_addr)
                col_lo = col_base + Int32(jj * 16)
                col_hi = col_lo + Int32(8)
                s0_lo, s1_lo = self._fitq_load_pair(row_scales_addr, (col_lo & Int32(-2)).to(Int64))
                sc_lo = cutlass.select_((lane & Int32(4)) != Int32(0), s1_lo, s0_lo) * global_scale_f32
                s0_hi, s1_hi = self._fitq_load_pair(row_scales_addr, (col_hi & Int32(-2)).to(Int64))
                sc_hi = cutlass.select_((lane & Int32(4)) != Int32(0), s1_hi, s0_hi) * global_scale_f32
                st_shared_f16_from_f32(
                    out_base + (row0 * Int32(out_stride_elem) + col_lo) * Int32(2),
                    (acc[jj * 4 + 0][0] + f0) * sc_lo,
                )
                st_shared_f16_from_f32(
                    out_base + (row1 * Int32(out_stride_elem) + col_lo) * Int32(2),
                    (acc[jj * 4 + 1][0] + f1) * sc_lo,
                )
                st_shared_f16_from_f32(
                    out_base + (row0 * Int32(out_stride_elem) + col_hi) * Int32(2),
                    (acc[jj * 4 + 2][0] + f2) * sc_hi,
                )
                st_shared_f16_from_f32(
                    out_base + (row1 * Int32(out_stride_elem) + col_hi) * Int32(2),
                    (acc[jj * 4 + 3][0] + f3) * sc_hi,
                )
        cute.arch.sync_threads()

    @cute.kernel
    def fc1_fused_pair_medm_kernel(
        self,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        t0_w13: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t1_w13: cute.Tensor,
        t1_w13_global: cute.Tensor,
        activated: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        """Fused Gate + Up + Activation + H128 for med-M decode (zero act_kernel, zero fc1 DRAM)."""
        tile_n = self.medm_fc1_tile_n  # 128
        stages = self.medm_fc1_stages  # 3
        cta_threads = 128
        n_frags = 4
        cta_n_blocks = 8
        out_stride_elem = tile_n + 8
        b_stage_bytes, a_off, fold_off, zero16_off, smem_words = _syav_medm_pair_smem_layout(
            tile_n, self.max_bits, stages
        )

        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        local_n_tile = Int32(bidx)
        rb = Int32(bidy)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        w_n = warp_id & Int32(1)
        warp_row = warp_id >> Int32(1)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, smem_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        actual_blocks = packed_route_count[Int32(0)].to(Int32) >> Int32(3)
        pdl_waited = Int32(0)

        if rb < actual_blocks:
            total_experts = tier0_num_experts + tier1_num_experts
            combined_expert = block_expert_ids[rb].to(Int32)
            if combined_expert >= Int32(0) and combined_expert < total_experts:
                g_desc = descriptor_map[combined_expert].to(Int32)
                u_desc = descriptor_map[total_experts + combined_expert].to(Int32)
                g_tier = g_desc >> Int32(self.descriptor_bits)
                g_local = g_desc & Int32((1 << self.descriptor_bits) - 1)
                g_is_t0 = g_desc >= Int32(0) and g_tier == Int32(0) and g_local < tier0_gate_experts
                g_is_t1 = g_desc >= Int32(0) and g_tier == Int32(1) and g_local < tier1_gate_experts
                u_tier = u_desc >> Int32(self.descriptor_bits)
                u_local = u_desc & Int32((1 << self.descriptor_bits) - 1)
                u_is_t0 = u_desc >= Int32(0) and u_tier == Int32(0) and u_local < tier0_up_experts
                u_is_t1 = u_desc >= Int32(0) and u_tier == Int32(1) and u_local < tier1_up_experts

                if g_is_t0 or g_is_t1 or u_is_t0 or u_is_t1:
                    live_routes = active_m * Int32(self.top_k)
                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                    is_valid = (
                        lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes
                    ).to(Int32)
                    valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                    if valid_rows > Int32(0):
                        route_lane = Int32(0)
                        if is_valid != Int32(0):
                            route_lane = r_lane

                        if cutlass.const_expr(zero16_off >= 0):
                            if tid == Int32(0):
                                st_shared_v4_u32(
                                    smem_base + Int32(zero16_off),
                                    Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                                )

                        use_evict_first = Int32(1)
                        if rb + Int32(1) < actual_blocks:
                            if block_expert_ids[rb + Int32(1)].to(Int32) == combined_expert:
                                use_evict_first = Int32(0)
                        b_l2_policy = create_l2_evict_first_policy()

                        a_stride_bytes = Int32(self.hidden_size * 2)
                        k_slabs = Int32(self.hidden_size // 128)
                        half_n16 = self.intermediate_size // 16
                        acc = [
                            cute.make_rmem_tensor((1,), cutlass.Float32)
                            for _ in range(4 * n_frags)
                        ]
                        lane_off = lane * Int32(4)
                        gp01_0 = Uint32(0)
                        gp23_0 = Uint32(0)
                        gp01_1 = Uint32(0)
                        gp23_1 = Uint32(0)

                        # --- PASS 1: GATE -> smem_base -> register-cached gp01/gp23 ---
                        if g_is_t0 or g_is_t1:
                            for idx in cutlass.range_constexpr(4 * n_frags):
                                acc[idx].fill(0.0)
                            a_gate_base = get_ptr_as_int64(rotation_gate, Int64(0))
                            if g_is_t0:
                                bits0 = self.tier0.trellis_bits
                                tile_u32_0 = 8 * bits0
                                g_scale = cutlass.Float32(self.t0_fitq_unit)
                                g_rs_idx = (
                                    Int64(g_local) * Int64(self.intermediate_size)
                                    + Int64(local_n_tile) * Int64(tile_n)
                                )
                                g_rs_addr = get_ptr_as_int64(t0_w13_global, Int64(0)) + g_rs_idx * Int64(self.fitq_srow_bytes)
                                proj_u32_0 = (self.hidden_size // 16) * half_n16 * tile_u32_0
                                b_k16_0 = Int64(half_n16 * tile_u32_0)
                                b_base_0 = (
                                    Int64(g_local) * Int64(proj_u32_0)
                                    + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32_0)
                                )
                                self._run_gemm_kloop(
                                    bits0, tile_n, cta_threads, n_frags, stages,
                                    _A_SLAB_BYTES_FULL, False, True, False, False,
                                    b_stage_bytes, a_off, zero16_off, a_stride_bytes,
                                    rotation_gate, Int64(0), a_gate_base,
                                    get_ptr_as_int64(t0_w13, Int64(0)), b_base_0, b_k16_0,
                                    k_slabs, route_lane, Int32(0), valid_rows,
                                    smem_base, tid, warp_id, warp_row, w_n, lane,
                                    use_evict_first, b_l2_policy, Int32(0), Int64(0), acc,
                                )
                                self._fold_to_fp16_smem(
                                    tile_n, n_frags, fold_off, smem_base, acc,
                                    g_scale, smem_base, warp_row, w_n, lane, g_rs_addr,
                                )
                            else:
                                bits1 = self.tier1.trellis_bits
                                tile_u32_1 = 8 * bits1
                                g_scale = cutlass.Float32(self.t1_fitq_unit)
                                g_rs_idx = (
                                    Int64(g_local) * Int64(self.intermediate_size)
                                    + Int64(local_n_tile) * Int64(tile_n)
                                )
                                g_rs_addr = get_ptr_as_int64(t1_w13_global, Int64(0)) + g_rs_idx * Int64(self.fitq_srow_bytes)
                                proj_u32_1 = (self.hidden_size // 16) * half_n16 * tile_u32_1
                                b_k16_1 = Int64(half_n16 * tile_u32_1)
                                b_base_1 = (
                                    Int64(g_local) * Int64(proj_u32_1)
                                    + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32_1)
                                )
                                self._run_gemm_kloop(
                                    bits1, tile_n, cta_threads, n_frags, stages,
                                    _A_SLAB_BYTES_FULL, False, True, False, False,
                                    b_stage_bytes, a_off, zero16_off, a_stride_bytes,
                                    rotation_gate, Int64(0), a_gate_base,
                                    get_ptr_as_int64(t1_w13, Int64(0)), b_base_1, b_k16_1,
                                    k_slabs, route_lane, Int32(0), valid_rows,
                                    smem_base, tid, warp_id, warp_row, w_n, lane,
                                    use_evict_first, b_l2_policy, Int32(0), Int64(0), acc,
                                )
                                self._fold_to_fp16_smem(
                                    tile_n, n_frags, fold_off, smem_base, acc,
                                    g_scale, smem_base, warp_row, w_n, lane, g_rs_addr,
                                )
                            # Cache each warp's 2 Gate rows in 4 u32 regs so Pass 2 reuses all SMEM.
                            off0 = (warp_id * Int32(out_stride_elem) + lane_off) * Int32(2)
                            off1 = ((warp_id + Int32(4)) * Int32(out_stride_elem) + lane_off) * Int32(2)
                            gp01_0, gp23_0 = ld_shared_v2_u32(smem_base + off0)
                            gp01_1, gp23_1 = ld_shared_v2_u32(smem_base + off1)
                            cute.arch.sync_threads()
                            pdl_waited = Int32(1)

                        # --- PASS 2: UP -> smem_base (8 x 136 FP16 in SMEM) ---
                        if u_is_t0 or u_is_t1:
                            if pdl_waited == Int32(0):
                                cute.arch.griddepcontrol_wait()
                                pdl_waited = Int32(1)
                            for idx in cutlass.range_constexpr(4 * n_frags):
                                acc[idx].fill(0.0)
                            a_up_base = get_ptr_as_int64(rotation_up, Int64(0))
                            if u_is_t0:
                                bits0 = self.tier0.trellis_bits
                                tile_u32_0 = 8 * bits0
                                u_scale = cutlass.Float32(self.t0_fitq_unit)
                                rs_plane_0 = Int64(cute.size(t0_w13_global)) // Int64(2)
                                u_rs_idx = (
                                    rs_plane_0
                                    + Int64(u_local) * Int64(self.intermediate_size)
                                    + Int64(local_n_tile) * Int64(tile_n)
                                )
                                u_rs_addr = get_ptr_as_int64(t0_w13_global, Int64(0)) + u_rs_idx * Int64(self.fitq_srow_bytes)
                                proj_u32_0 = (self.hidden_size // 16) * half_n16 * tile_u32_0
                                plane_u32_0 = Int64(cute.size(t0_w13)) // Int64(2)
                                b_k16_0 = Int64(half_n16 * tile_u32_0)
                                b_base_0 = (
                                    plane_u32_0
                                    + Int64(u_local) * Int64(proj_u32_0)
                                    + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32_0)
                                )
                                self._run_gemm_kloop(
                                    bits0, tile_n, cta_threads, n_frags, stages,
                                    _A_SLAB_BYTES_FULL, False, False, False, False,
                                    b_stage_bytes, a_off, zero16_off, a_stride_bytes,
                                    rotation_up, Int64(0), a_up_base,
                                    get_ptr_as_int64(t0_w13, Int64(0)), b_base_0, b_k16_0,
                                    k_slabs, route_lane, Int32(0), valid_rows,
                                    smem_base, tid, warp_id, warp_row, w_n, lane,
                                    use_evict_first, b_l2_policy, Int32(0), Int64(0), acc,
                                )
                                self._fold_to_fp16_smem(
                                    tile_n, n_frags, fold_off, smem_base, acc,
                                    u_scale, smem_base, warp_row, w_n, lane, u_rs_addr,
                                )
                            else:
                                bits1 = self.tier1.trellis_bits
                                tile_u32_1 = 8 * bits1
                                u_scale = cutlass.Float32(self.t1_fitq_unit)
                                rs_plane_1 = Int64(cute.size(t1_w13_global)) // Int64(2)
                                u_rs_idx = (
                                    rs_plane_1
                                    + Int64(u_local) * Int64(self.intermediate_size)
                                    + Int64(local_n_tile) * Int64(tile_n)
                                )
                                u_rs_addr = get_ptr_as_int64(t1_w13_global, Int64(0)) + u_rs_idx * Int64(self.fitq_srow_bytes)
                                proj_u32_1 = (self.hidden_size // 16) * half_n16 * tile_u32_1
                                plane_u32_1 = Int64(cute.size(t1_w13)) // Int64(2)
                                b_k16_1 = Int64(half_n16 * tile_u32_1)
                                b_base_1 = (
                                    plane_u32_1
                                    + Int64(u_local) * Int64(proj_u32_1)
                                    + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32_1)
                                )
                                self._run_gemm_kloop(
                                    bits1, tile_n, cta_threads, n_frags, stages,
                                    _A_SLAB_BYTES_FULL, False, False, False, False,
                                    b_stage_bytes, a_off, zero16_off, a_stride_bytes,
                                    rotation_up, Int64(0), a_up_base,
                                    get_ptr_as_int64(t1_w13, Int64(0)), b_base_1, b_k16_1,
                                    k_slabs, route_lane, Int32(0), valid_rows,
                                    smem_base, tid, warp_id, warp_row, w_n, lane,
                                    use_evict_first, b_l2_policy, Int32(0), Int64(0), acc,
                                )
                                self._fold_to_fp16_smem(
                                    tile_n, n_frags, fold_off, smem_base, acc,
                                    u_scale, smem_base, warp_row, w_n, lane, u_rs_addr,
                                )
                        else:
                            r_z = tid >> Int32(4)
                            c_z = tid & Int32(15)
                            st_shared_v4_u32(
                                smem_base + (r_z * Int32(out_stride_elem) + c_z * Int32(8)) * Int32(2),
                                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                            )
                            cute.arch.sync_threads()

                        # Overlap fc2_kernel W2 prefetch with Pass 3 activation/H128 epilogue.
                        if pdl_waited == Int32(0):
                            cute.arch.griddepcontrol_wait()
                            pdl_waited = Int32(1)
                        cute.arch.griddepcontrol_launch_dependents()

                        # --- PASS 3: IN-REGISTER FUSED ACT + H128 -> activated ---
                        isz = Int64(self.intermediate_size)
                        col0 = local_n_tile * Int32(128) + lane * Int32(4)
                        s_off = Int64(combined_expert) * Int64(3 * self.intermediate_size) + Int64(col0)
                        svg01, svg23 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(intermediate_rotations, s_off)
                        )
                        svu01, svu23 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(intermediate_rotations, s_off + isz)
                        )
                        sd01, sd23 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(intermediate_rotations, s_off + isz + isz)
                        )
                        act_base = get_ptr_as_int64(activated, Int64(0))
                        for r_step in cutlass.range_constexpr(2):
                            r = warp_id + Int32(4 * r_step)
                            if r < valid_rows:
                                route_r = cute.arch.shuffle_sync(route_lane, r)
                                smem_off_b = (r * Int32(out_stride_elem) + lane_off) * Int32(2)
                                gp01 = gp01_0 if cutlass.const_expr(r_step == 0) else gp01_1
                                gp23 = gp23_0 if cutlass.const_expr(r_step == 0) else gp23_1
                                up01, up23 = ld_shared_v2_u32(smem_base + smem_off_b)
                                p01, p23 = self._activate_h128_quad(
                                    gp01, gp23, up01, up23,
                                    svg01, svg23, svu01, svu23, sd01, sd23, lane,
                                )
                                out_elem = Int64(route_r) * isz + Int64(col0)
                                st_global_v2_u32(act_base + out_elem * Int64(2), p01, p23)

        if pdl_waited == Int32(0):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def fc2_kernel(
        self,
        activated: cute.Tensor,
        t0_w2: cute.Tensor,
        t0_w2_global: cute.Tensor,
        t1_w2: cute.Tensor,
        t1_w2_global: cute.Tensor,
        fc2: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        self._gemm_tile_body(
            False,
            self.fc2_tile_n,
            self.fc2_stages,
            False,
            True,
            False,
            False,
            activated,
            activated,
            activated,
            activated,
            t0_w2,
            t0_w2_global,
            t1_w2,
            t1_w2_global,
            fc2,
            activated,
            activated,
            packed_route_count,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            Int32(0),
        )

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
        row_scales_addr: Int64 = Int64(0),
    ):
        """Continuously pipelined multi-tile N64 SyAv GEMM chunk with A pinning and ZP reuse."""
        tile_n = 64
        cta_threads = 128
        n_frags = 2
        cta_n_blocks = 4
        tile_u32 = 8 * bits
        pref = stages - 1
        b_tile_step_u32 = Int64(cta_n_blocks * tile_u32)
        b_tile_step_bytes = b_tile_step_u32 * Int64(4)
        b_tile_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)

        a_base = smem_base + Int32(a_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        if cutlass.const_expr(zero16_off < 0):
            # valid_rows > 0 is guaranteed by caller; rows >= valid_rows alias row 0
            # (valid finite FP16) and are never read/stored in the epilogue.
            r_eff = cutlass.select_(r_ldm < valid_rows, r_ldm, Int32(0))
            a_rd_base0 = a_base + (((r_eff << Int32(4)) + (k_base ^ r_eff)) << Int32(4))
            a_rd_base1 = a_base + (
                ((r_eff << Int32(4)) + ((k_base + Int32(2)) ^ r_eff)) << Int32(4)
            )
            a_stage_stride = Int32(a_slab_bytes)
            a_sub_stride = Int32(128)
        else:
            zero16_addr = smem_base + Int32(zero16_off)
            a_rd_base0 = zero16_addr
            a_rd_base1 = zero16_addr
            a_stage_stride = Int32(0)
            a_sub_stride = Int32(0)
            if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
                if r_ldm == Int32(0) and valid_rows > Int32(0):
                    a_rd_base0 = a_base + (k_base << Int32(4))
                    a_rd_base1 = a_base + ((k_base + Int32(2)) << Int32(4))
                    a_stage_stride = Int32(a_slab_bytes)
                    a_sub_stride = Int32(128)
            else:
                if r_ldm < valid_rows:
                    a_rd_base0 = a_base + (
                        ((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4)
                    )
                    a_rd_base1 = a_base + (
                        ((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4)
                    )
                    a_stage_stride = Int32(a_slab_bytes)
                    a_sub_stride = Int32(128)

        kind = FITQ_T2 if bits == 2 else FITQ_T3
        w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
        w0_b = w0 * Int32(4)
        w1_b = w1 * Int32(4)
        w2_b = w2 * Int32(4)
        k0, k1 = fitq_syav_lane_keys(lane)
        b_offs, b_valids = self._hoist_syav_b_offsets(
            bits, tile_n, cta_threads, b_k16_stride_u32, tid
        )

        row0 = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row0)
        if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
            a_swz_off0 = c0_a << Int32(4)
            a_valid0 = (row0 == Int32(0) and valid_rows > Int32(0)).to(Int32)
        else:
            a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
            a_valid0 = (row0 < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        total_steps = n_chunk * k_slabs
        pin_a = (k_slabs <= Int32(stages)).to(Int32)

        c1_p = Int32(0)
        s1_p = Int32(1)
        if k_slabs == Int32(1):
            c1_p = Int32(1)
            s1_p = Int32(0)

        c2_p = c1_p
        s2_p = s1_p + Int32(1)
        if s2_p == k_slabs:
            s2_p = Int32(0)
            c2_p += Int32(1)

        if wait_dep != Int32(0):
            self._fetch_b_slab_syav(
                bits, tile_n, cta_threads, smem_base, b_tile_base_addr,
                b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
            )
            if total_steps > Int32(1):
                self._fetch_b_slab_syav(
                    bits, tile_n, cta_threads,
                    smem_base + Int32(b_stage_bytes),
                    b_tile_base_addr
                    + Int64(c1_p) * b_tile_step_bytes
                    + Int64(s1_p) * b_slab_step_bytes,
                    b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                )
            if cutlass.const_expr(stages == 4):
                if total_steps > Int32(2):
                    self._fetch_b_slab_syav(
                        bits, tile_n, cta_threads,
                        smem_base + Int32(2 * b_stage_bytes),
                        b_tile_base_addr
                        + Int64(c2_p) * b_tile_step_bytes
                        + Int64(s2_p) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            self._fetch_a_prerot_slab(
                cta_threads, a_base, a_row_base0, a_swz_off0, a_valid0,
                Int64(0), Int32(0), Int32(0), Int32(0),
            )
            cute.arch.cp_async_commit_group()
            if total_steps > Int32(1):
                if pin_a == Int32(0) or c1_p == Int32(0):
                    self._fetch_a_prerot_slab(
                        cta_threads, a_base + Int32(a_slab_bytes),
                        a_row_base0, a_swz_off0, a_valid0,
                        Int64(0), Int32(0), Int32(0), s1_p,
                    )
                cute.arch.cp_async_commit_group()
                if cutlass.const_expr(stages == 4):
                    if total_steps > Int32(2):
                        if pin_a == Int32(0) or c2_p == Int32(0):
                            self._fetch_a_prerot_slab(
                                cta_threads, a_base + Int32(2 * a_slab_bytes),
                                a_row_base0, a_swz_off0, a_valid0,
                                Int64(0), Int32(0), Int32(0), s2_p,
                            )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(2)
                    else:
                        cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        else:
            self._fetch_b_slab_syav(
                bits, tile_n, cta_threads, smem_base, b_tile_base_addr,
                b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
            )
            self._fetch_a_prerot_slab(
                cta_threads, a_base, a_row_base0, a_swz_off0, a_valid0,
                Int64(0), Int32(0), Int32(0), Int32(0),
            )
            cute.arch.cp_async_commit_group()
            if total_steps > Int32(1):
                self._fetch_b_slab_syav(
                    bits, tile_n, cta_threads,
                    smem_base + Int32(b_stage_bytes),
                    b_tile_base_addr
                    + Int64(c1_p) * b_tile_step_bytes
                    + Int64(s1_p) * b_slab_step_bytes,
                    b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                )
                if pin_a == Int32(0) or c1_p == Int32(0):
                    self._fetch_a_prerot_slab(
                        cta_threads, a_base + Int32(a_slab_bytes),
                        a_row_base0, a_swz_off0, a_valid0,
                        Int64(0), Int32(0), Int32(0), s1_p,
                    )
                cute.arch.cp_async_commit_group()
                if cutlass.const_expr(stages == 4):
                    if total_steps > Int32(2):
                        self._fetch_b_slab_syav(
                            bits, tile_n, cta_threads,
                            smem_base + Int32(2 * b_stage_bytes),
                            b_tile_base_addr
                            + Int64(c2_p) * b_tile_step_bytes
                            + Int64(s2_p) * b_slab_step_bytes,
                            b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                        )
                        if pin_a == Int32(0) or c2_p == Int32(0):
                            self._fetch_a_prerot_slab(
                                cta_threads, a_base + Int32(2 * a_slab_bytes),
                                a_row_base0, a_swz_off0, a_valid0,
                                Int64(0), Int32(0), Int32(0), s2_p,
                            )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(2)
                    else:
                        cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

        b_stage = Int32(0)
        g = Int32(0)
        next_g = Int32(pref)
        if cutlass.const_expr(stages == 4):
            next_c = c2_p
            next_s = s2_p + Int32(1)
            if next_s == k_slabs:
                next_s = Int32(0)
                next_c += Int32(1)
        else:
            next_c = c1_p
            next_s = s1_p + Int32(1)
            if next_s == k_slabs:
                next_s = Int32(0)
                next_c += Int32(1)

        acc = [
            cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)
        ]
        zacc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(2)]
        zacc[0].fill(0.0)
        zacc[1].fill(0.0)

        c_idx = Int32(0)
        while c_idx < n_chunk:
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc[idx].fill(0.0)
            compute_zp = (c_idx == Int32(0)).to(Int32)

            s = Int32(0)
            while s < k_slabs:
                if cutlass.const_expr(stages == 4):
                    wr_b_stage = (b_stage + Int32(3)) & Int32(3)
                else:
                    wr_b_stage = b_stage + Int32(2)
                    if wr_b_stage >= Int32(3):
                        wr_b_stage -= Int32(3)

                issued = (next_g < total_steps).to(Int32)
                if issued != Int32(0):
                    self._fetch_b_slab_syav(
                        bits, tile_n, cta_threads,
                        smem_base + wr_b_stage * Int32(b_stage_bytes),
                        b_tile_base_addr
                        + Int64(next_c) * b_tile_step_bytes
                        + Int64(next_s) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
                    if pin_a == Int32(0) or next_c == Int32(0):
                        self._fetch_a_prerot_slab(
                            cta_threads, a_base + wr_b_stage * Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0,
                            Int64(0), Int32(0), Int32(0), next_s,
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
                _consume_slab_syav(
                    bits, tile_n, n_frags, True,
                    smem_base + b_stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                    a_sub_stride, warp_row, w_n,
                    w0_b, w1_b, w2_b, o0, o1, cross, k0, k1,
                    acc, zacc, compute_zp,
                )

                if cutlass.const_expr(stages == 4):
                    b_stage = (b_stage + Int32(1)) & Int32(3)
                else:
                    b_stage += Int32(1)
                    if b_stage == Int32(3):
                        b_stage = Int32(0)

                if s + Int32(1) < k_slabs:
                    if issued != Int32(0):
                        cute.arch.cp_async_wait_group(pref - 1)
                        cute.arch.sync_threads()
                    elif cutlass.const_expr(stages == 4):
                        if g + Int32(2) < total_steps:
                            cute.arch.cp_async_wait_group(1)
                            cute.arch.sync_threads()
                        else:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()
                    else:
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                else:
                    z0 = zacc[0][0]
                    z1 = zacc[1][0]
                    for jj in cutlass.range_constexpr(n_frags):
                        acc[jj * 4 + 0][0] = acc[jj * 4 + 0][0] + z0
                        acc[jj * 4 + 1][0] = acc[jj * 4 + 1][0] + z1
                        acc[jj * 4 + 2][0] = acc[jj * 4 + 2][0] + z0
                        acc[jj * 4 + 3][0] = acc[jj * 4 + 3][0] + z1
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
                        row_scales_addr + Int64(c_idx) * Int64(64 * self.fitq_srow_bytes),
                    )
                    if c_idx + Int32(1) < n_chunk:
                        if issued != Int32(0):
                            cute.arch.cp_async_wait_group(pref - 1)
                            cute.arch.sync_threads()
                        elif cutlass.const_expr(stages == 4):
                            if g + Int32(2) < total_steps:
                                cute.arch.cp_async_wait_group(1)
                                cute.arch.sync_threads()
                            else:
                                cute.arch.cp_async_wait_group(0)
                                cute.arch.sync_threads()
                        else:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()

                g += Int32(1)
                s += Int32(1)
            c_idx += Int32(1)

    @cute.kernel
    def persistent_smallm_kernel(
        self,
        rotation_input: cute.Tensor,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        gate_suh: cute.Tensor,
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
        workspace: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        max_live_blocks: cutlass.Int32,
        persistent_ctas: cutlass.Int32,
    ):
        """Zero-atomic static first-task persistent decode with deterministic W2 prefetch + fc2_chunk=4."""
        tile_n = 64
        cta_n_blocks = 4
        stages = self.persistent_stages
        a_slab_bytes = self.persistent_a_slab_bytes
        rot_splits = self.rot_splits
        (
            b_stage_bytes,
            a_off,
            fold_off,
            zero16_off,
            ctrl_off,
            smem_words,
        ) = _syav_sm121_persistent_smem_layout(self.max_bits, stages, a_slab_bytes)

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        w_n = warp_id & Int32(1)
        warp_row = warp_id >> Int32(1)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, smem_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            st_shared_v4_u32(
                smem_base + Int32(zero16_off),
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
            )
            st_shared_i32(smem_base + Int32(ctrl_off + 16), Int32(0))

        actual_blocks = packed_route_count[Int32(0)].to(Int32) >> Int32(3)
        if actual_blocks > max_live_blocks:
            actual_blocks = max_live_blocks
        if actual_blocks < Int32(0):
            actual_blocks = Int32(0)

        ws_base = get_ptr_as_int64(workspace, Int64(0))
        ws_state_base = ws_base + Int64(_WS_HEADER * 4)
        participate = Int32(0)
        active_ctas = persistent_ctas

        if actual_blocks > Int32(0):
            total_experts = tier0_num_experts + tier1_num_experts
            live_routes = active_m * Int32(self.top_k)

            fc1_half_tiles = self.intermediate_size // tile_n
            fc1_n_tiles = 2 * fc1_half_tiles
            fc2_n_tiles = self.hidden_size // tile_n
            rot_nblk = self.hidden_size // 128
            blks_per_chunk = (rot_nblk + rot_splits - 1) // rot_splits

            fc1_chunk = Int32(1)
            if cutlass.const_expr(fc1_half_tiles % 2 == 0):
                if cutlass.const_expr(self.is_m1_bucket and self.m1_fc1_chunk == 2):
                    fc1_chunk = Int32(2)
                else:
                    fc1_t2 = actual_blocks * Int32(fc1_n_tiles // 2)
                    fc1_rem2 = fc1_t2 - (fc1_t2 // persistent_ctas) * persistent_ctas
                    if fc1_t2 >= persistent_ctas * Int32(2) and (
                        fc1_rem2 == Int32(0)
                        or fc1_rem2 * Int32(2) >= persistent_ctas
                        or fc1_t2 >= persistent_ctas * Int32(4)
                    ):
                        fc1_chunk = Int32(2)
            fc1_tasks_per_block = Int32(fc1_n_tiles) // fc1_chunk

            # stages == 4 pins all 4 activated A slabs in SMEM for intermediate_size <= 512!
            fc2_chunk = Int32(1)
            if cutlass.const_expr(
                fc2_n_tiles % 4 == 0 and self.intermediate_size <= stages * 128
            ):
                fc2_t4 = actual_blocks * Int32(fc2_n_tiles // 4)
                fc2_rem4 = fc2_t4 - (fc2_t4 // persistent_ctas) * persistent_ctas
                if fc2_t4 >= persistent_ctas and (
                    fc2_rem4 == Int32(0)
                    or fc2_rem4 * Int32(2) >= persistent_ctas
                    or fc2_t4 >= persistent_ctas * Int32(3)
                ):
                    fc2_chunk = Int32(4)
            if cutlass.const_expr(fc2_n_tiles % 2 == 0):
                if fc2_chunk == Int32(1):
                    fc2_t2 = actual_blocks * Int32(fc2_n_tiles // 2)
                    fc2_rem2 = fc2_t2 - (fc2_t2 // persistent_ctas) * persistent_ctas
                    if fc2_t2 >= persistent_ctas and (
                        fc2_rem2 == Int32(0)
                        or fc2_rem2 * Int32(2) >= persistent_ctas
                        or fc2_t2 >= persistent_ctas * Int32(2)
                    ):
                        fc2_chunk = Int32(2)
            fc2_tasks_per_block = Int32(fc2_n_tiles) // fc2_chunk

            total_rot_tasks = actual_blocks * Int32(rot_splits)
            total_fc1_tasks = actual_blocks * fc1_tasks_per_block
            total_fc2_tasks = actual_blocks * fc2_tasks_per_block
            total_all_tasks = total_rot_tasks + total_fc1_tasks + total_fc2_tasks
            if total_all_tasks < active_ctas:
                active_ctas = total_all_tasks

            if cta < active_ctas:
                participate = Int32(1)
                if tid == Int32(0):
                    rb_s = total_rot_tasks
                    if persistent_ctas < rb_s:
                        rb_s = persistent_ctas
                    rem1 = persistent_ctas - rb_s
                    fb1_s = total_fc1_tasks
                    if rem1 < fb1_s:
                        fb1_s = rem1
                    rem2 = rem1 - fb1_s
                    fb2_s = total_fc2_tasks
                    if rem2 < fb2_s:
                        fb2_s = rem2
                    st_shared_i32(smem_base + Int32(ctrl_off + 24), rb_s)
                    st_shared_i32(smem_base + Int32(ctrl_off + 28), fb1_s)
                    st_shared_i32(smem_base + Int32(ctrl_off + 32), fb2_s)
                    st_shared_i32(smem_base + Int32(ctrl_off + 36), Int32(1))
                    st_shared_i32(smem_base + Int32(ctrl_off + 40), active_ctas)

                rot_gate_base = get_ptr_as_int64(rotation_gate, Int64(0))
                rot_up_base = get_ptr_as_int64(rotation_up, Int64(0))
                fc1_base_ptr = get_ptr_as_int64(fc1, Int64(0))
                activated_base = get_ptr_as_int64(activated, Int64(0))
                fc2_base_ptr = get_ptr_as_int64(fc2, Int64(0))
                b_l2_policy = create_l2_evict_first_policy()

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
                        t = Int32(0)
                        rot_base = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 24))
                        fc1_base = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 28))
                        fc2_base = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 32))
                        first_iter = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 36))
                        if first_iter != Int32(0):
                            if cta >= rot_base:
                                phase = Int32(1)
                            if cta >= rot_base + fc1_base:
                                phase = Int32(2)
                        cache = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 16))
                        while got_work == Int32(0):
                            if phase == Int32(0):
                                if first_iter != Int32(0):
                                    t = cta
                                    first_iter = Int32(0)
                                elif rot_base < total_rot_tasks:
                                    t = rot_base + _atomic_add_relaxed_gpu_i32(
                                        ws_base + Int64(_WS_ROT_CURSOR * 4), Int32(1)
                                    )
                                else:
                                    t = total_rot_tasks
                                if t < total_rot_tasks:
                                    if cutlass.const_expr(rot_splits == 1):
                                        rb_t = t
                                        chk_t = Int32(0)
                                    elif cutlass.const_expr(rot_splits == 2):
                                        rb_t = t >> Int32(1)
                                        chk_t = t & Int32(1)
                                    elif cutlass.const_expr(rot_splits == 4):
                                        rb_t = t >> Int32(2)
                                        chk_t = t & Int32(3)
                                    else:
                                        rb_t = t // Int32(rot_splits)
                                        chk_t = t - rb_t * Int32(rot_splits)
                                    if (cache & Int32(_CACHE_TAG_MASK)) != rb_t + Int32(1):
                                        ce = block_expert_ids[rb_t].to(Int32)
                                        v = (ce >= Int32(0) and ce < total_experts).to(Int32)
                                        if v != Int32(0):
                                            r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                                            if r0 < Int32(0) or r0 >= live_routes:
                                                v = Int32(0)
                                        cache = (rb_t + Int32(1)) | (v << Int32(_CACHE_VALID_SHIFT))
                                    valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                    if valid_blk != Int32(0):
                                        action_d = Int32(_ACT_ROT)
                                        arg0_d = rb_t
                                        arg1_d = chk_t
                                        got_work = Int32(1)
                                    else:
                                        _atomic_add_acq_rel_gpu_i32(
                                            ws_state_base + Int64(rb_t) * Int64(4),
                                            Int32(_ROT_DONE_STEP),
                                        )
                                else:
                                    phase = Int32(1)
                            elif phase == Int32(1):
                                if first_iter != Int32(0):
                                    t = cta - rot_base
                                    first_iter = Int32(0)
                                elif fc1_base < total_fc1_tasks:
                                    t = fc1_base + _atomic_add_relaxed_gpu_i32(
                                        ws_base + Int64(_WS_FC1_CURSOR * 4), Int32(1)
                                    )
                                else:
                                    t = total_fc1_tasks
                                if t < total_fc1_tasks:
                                    rb_t = t // fc1_tasks_per_block
                                    c_t = t - rb_t * fc1_tasks_per_block
                                    nt_t = c_t * fc1_chunk
                                    if (cache & Int32(_CACHE_TAG_MASK)) != rb_t + Int32(1):
                                        ce = block_expert_ids[rb_t].to(Int32)
                                        v = (ce >= Int32(0) and ce < total_experts).to(Int32)
                                        if v != Int32(0):
                                            r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                                            if r0 < Int32(0) or r0 >= live_routes:
                                                v = Int32(0)
                                        cache = (rb_t + Int32(1)) | (v << Int32(_CACHE_VALID_SHIFT))
                                    valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                    if valid_blk != Int32(0):
                                        rot_done = ((cache & Int32(_CACHE_ROT_READY_BIT)) != Int32(0)).to(Int32)
                                        if rot_done == Int32(0):
                                            st_val = _ld_global_acquire_gpu_i32(
                                                ws_state_base + Int64(rb_t) * Int64(4)
                                            )
                                            if (st_val & Int32(_ROT_MASK)) == Int32(rot_splits * _ROT_DONE_STEP):
                                                rot_done = Int32(1)
                                                cache = cache | Int32(_CACHE_ROT_READY_BIT)
                                        action_d = Int32(_ACT_FC1)
                                        arg0_d = rb_t
                                        arg1_d = nt_t
                                        arg2_d = rot_done
                                        got_work = Int32(1)
                                    else:
                                        old_st = _atomic_add_acq_rel_gpu_i32(
                                            ws_state_base + Int64(rb_t) * Int64(4), Int32(1)
                                        )
                                        if (old_st & Int32(_FC1_CNT_MASK)) + Int32(1) == fc1_tasks_per_block:
                                            _atomic_add_acq_rel_gpu_i32(
                                                ws_state_base + Int64(rb_t) * Int64(4),
                                                Int32(_ACT_READY_BIT),
                                            )
                                else:
                                    phase = Int32(2)
                            else:
                                if first_iter != Int32(0):
                                    t = cta - rot_base - fc1_base
                                    first_iter = Int32(0)
                                elif fc2_base < total_fc2_tasks:
                                    t = fc2_base + _atomic_add_relaxed_gpu_i32(
                                        ws_base + Int64(_WS_FC2_CURSOR * 4), Int32(1)
                                    )
                                else:
                                    t = total_fc2_tasks
                                if t < total_fc2_tasks:
                                    rb_t = t // fc2_tasks_per_block
                                    c_t = t - rb_t * fc2_tasks_per_block
                                    nt_t = c_t * fc2_chunk
                                    if (cache & Int32(_CACHE_TAG_MASK)) != rb_t + Int32(1):
                                        ce = block_expert_ids[rb_t].to(Int32)
                                        v = (ce >= Int32(0) and ce < total_experts).to(Int32)
                                        if v != Int32(0):
                                            r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                                            if r0 < Int32(0) or r0 >= live_routes:
                                                v = Int32(0)
                                        cache = (rb_t + Int32(1)) | (v << Int32(_CACHE_VALID_SHIFT))
                                    valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                    if valid_blk != Int32(0):
                                        act_done = ((cache & Int32(_CACHE_ACT_READY_BIT)) != Int32(0)).to(Int32)
                                        if act_done == Int32(0):
                                            st_val = _ld_global_acquire_gpu_i32(
                                                ws_state_base + Int64(rb_t) * Int64(4)
                                            )
                                            if (st_val & Int32(_ACT_READY_BIT)) != Int32(0):
                                                act_done = Int32(1)
                                                cache = cache | Int32(_CACHE_ACT_READY_BIT)
                                        action_d = Int32(_ACT_FC2)
                                        arg0_d = rb_t
                                        arg1_d = nt_t
                                        arg2_d = act_done
                                        got_work = Int32(1)
                                else:
                                    action_d = Int32(_ACT_EXIT)
                                    got_work = Int32(1)
                        st_shared_i32(smem_base + Int32(ctrl_off + 36), first_iter)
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
                        is_valid = (
                            lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes
                        ).to(Int32)
                        valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                        route_lane = Int32(0)
                        if is_valid != Int32(0):
                            route_lane = r_lane
                        tok_lane = route_lane // Int32(self.top_k)

                        use_ef_rot = Int32(1)
                        if rb + Int32(1) < actual_blocks:
                            if block_expert_ids[rb + Int32(1)].to(Int32) == combined_expert:
                                use_ef_rot = Int32(0)

                        if cutlass.const_expr(rot_splits == 1):
                            blk_start = Int32(0)
                            blk_end = Int32(rot_nblk)
                        else:
                            blk_start = arg1 * Int32(blks_per_chunk)
                            blk_end = blk_start + Int32(blks_per_chunk)
                            if blk_end > Int32(rot_nblk):
                                blk_end = Int32(rot_nblk)

                        sg0 = _lane_bit_sign_f32(lane, Int32(1))
                        sg1 = _lane_bit_sign_f32(lane, Int32(2))
                        sg2 = _lane_bit_sign_f32(lane, Int32(4))
                        sg3 = _lane_bit_sign_f32(lane, Int32(8))
                        sg4 = _lane_bit_sign_f32(lane, Int32(16))

                        blk = blk_start + warp_id
                        while blk < blk_end:
                            col0 = blk * Int32(128) + lane * Int32(4)
                            s_off = Int64(combined_expert) * Int64(self.hidden_size) + Int64(col0)
                            gw0 = Uint32(0)
                            gw1 = Uint32(0)
                            uw0 = Uint32(0)
                            uw1 = Uint32(0)
                            if use_ef_rot != Int32(0):
                                gw0, gw1 = _ld_global_nc_v2_u32_l2hint(
                                    get_ptr_as_int64(gate_suh, s_off), b_l2_policy
                                )
                                uw0, uw1 = _ld_global_nc_v2_u32_l2hint(
                                    get_ptr_as_int64(up_suh, s_off), b_l2_policy
                                )
                            else:
                                gw0, gw1 = ld_global_nc_v2_u32(get_ptr_as_int64(gate_suh, s_off))
                                uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                            r_idx = Int32(0)
                            while r_idx < valid_rows:
                                route_r = cute.arch.shuffle_sync(route_lane, r_idx)
                                tok_r = cute.arch.shuffle_sync(tok_lane, r_idx)
                                x_off = Int64(tok_r) * Int64(self.hidden_size) + Int64(col0)
                                out_off = Int64(route_r) * Int64(self.hidden_size) + Int64(col0)
                                xw0, xw1 = ld_global_nc_v2_u32(
                                    get_ptr_as_int64(rotation_input, x_off)
                                )
                                xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                                xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                                gv0, gv1 = f16x2_to_f32x2(half2_mul(xh0, gw0))
                                gv2, gv3 = f16x2_to_f32x2(half2_mul(xh1, gw1))
                                uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                                uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                                gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                    self.driver._had128_quad_pair_branchless(
                                        gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3,
                                        sg0, sg1, sg2, sg3, sg4,
                                    )
                                )
                                st_global_v2_u32(
                                    rot_gate_base + out_off * Int64(2),
                                    pack_f32x2_to_f16x2(gh0, gh1),
                                    pack_f32x2_to_f16x2(gh2, gh3),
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
                                Int32(_ROT_DONE_STEP),
                            )
                    else:
                        is_fc1_rt = (action == Int32(_ACT_FC1)).to(Int32)
                        output_n_tile = arg1
                        dep_already_ready = arg2
                        combined_expert = block_expert_ids[rb].to(Int32)
                        r_lane = live_routes
                        if lane < Int32(8):
                            r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                        is_valid = (
                            lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes
                        ).to(Int32)
                        valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                        route_lane = Int32(0)
                        if is_valid != Int32(0):
                            route_lane = r_lane

                        descriptor_row = Int32(2)
                        proj = Int32(0)
                        local_n_tile = output_n_tile
                        t0_bound = tier0_fc2_experts
                        t1_bound = tier1_fc2_experts
                        n_chunk = fc2_chunk
                        if is_fc1_rt != Int32(0):
                            n_chunk = fc1_chunk
                            if output_n_tile >= Int32(fc1_half_tiles):
                                descriptor_row = Int32(1)
                                proj = Int32(1)
                                local_n_tile = output_n_tile - Int32(fc1_half_tiles)
                                t0_bound = tier0_up_experts
                                t1_bound = tier1_up_experts
                            else:
                                descriptor_row = Int32(0)
                                t0_bound = tier0_gate_experts
                                t1_bound = tier1_gate_experts

                        descriptor = descriptor_map[
                            descriptor_row * total_experts + combined_expert
                        ].to(Int32)
                        tier = descriptor >> Int32(self.descriptor_bits)
                        local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
                        is_t0 = (
                            descriptor >= Int32(0) and tier == Int32(0) and local_expert < t0_bound
                        )
                        is_t1 = (
                            descriptor >= Int32(0) and tier == Int32(1) and local_expert < t1_bound
                        )

                        if valid_rows > Int32(0) and (is_t0 or is_t1):
                            use_evict_first = Int32(1)
                            if rb + Int32(1) < actual_blocks:
                                if block_expert_ids[rb + Int32(1)].to(Int32) == combined_expert:
                                    use_evict_first = Int32(0)

                            a_tensor_base = activated_base
                            a_stride_bytes = Int32(self.intermediate_size * 2)
                            c_tensor_base = fc2_base_ptr
                            c_stride_elem = Int32(self.hidden_size)
                            k_slabs = Int32(self.intermediate_size // 128)
                            dep_mask = Int32(_ACT_READY_BIT)
                            dep_val = Int32(_ACT_READY_BIT)
                            if is_fc1_rt != Int32(0):
                                a_tensor_base = rot_gate_base if proj == Int32(0) else rot_up_base
                                a_stride_bytes = Int32(self.hidden_size * 2)
                                c_tensor_base = fc1_base_ptr
                                c_stride_elem = Int32(2 * self.intermediate_size)
                                k_slabs = Int32(self.hidden_size // 128)
                                dep_mask = Int32(_ROT_MASK)
                                dep_val = Int32(rot_splits * _ROT_DONE_STEP)

                            wait_dep = (dep_already_ready == Int32(0)).to(Int32)
                            ws_state_addr = ws_state_base + Int64(rb) * Int64(4)

                            if is_t0:
                                bits0 = self.tier0.trellis_bits
                                tile_u32_0 = 8 * bits0
                                unit_f32 = cutlass.Float32(self.t0_fitq_unit)
                                b_base_0 = Int64(0)
                                row_scales_addr = Int64(0)
                                b_k16_stride_0 = Int64(0)
                                b_tile_base_0 = Int64(0)
                                if is_fc1_rt != Int32(0):
                                    b_base_0 = get_ptr_as_int64(t0_w13, Int64(0))
                                    rs_plane = Int64(cute.size(t0_w13_global)) // Int64(2)
                                    rs_idx = (
                                        Int64(proj) * rs_plane
                                        + Int64(local_expert) * Int64(self.intermediate_size)
                                        + Int64(local_n_tile) * Int64(tile_n)
                                    )
                                    row_scales_addr = get_ptr_as_int64(t0_w13_global, Int64(0)) + rs_idx * Int64(self.fitq_srow_bytes)
                                    half_n16 = self.intermediate_size // 16
                                    proj_expert_u32 = (self.hidden_size // 16) * half_n16 * tile_u32_0
                                    b_k16_stride_0 = Int64(half_n16 * tile_u32_0)
                                    plane_u32 = Int64(cute.size(t0_w13)) // Int64(2)
                                    b_tile_base_0 = (
                                        Int64(proj) * plane_u32
                                        + Int64(local_expert) * Int64(proj_expert_u32)
                                        + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32_0)
                                    )
                                else:
                                    b_base_0 = get_ptr_as_int64(t0_w2, Int64(0))
                                    rs_idx = (
                                        Int64(local_expert) * Int64(self.hidden_size)
                                        + Int64(output_n_tile) * Int64(tile_n)
                                    )
                                    row_scales_addr = get_ptr_as_int64(t0_w2_global, Int64(0)) + rs_idx * Int64(self.fitq_srow_bytes)
                                    n16 = self.hidden_size // 16
                                    expert_u32 = (self.intermediate_size // 16) * n16 * tile_u32_0
                                    b_k16_stride_0 = Int64(n16 * tile_u32_0)
                                    b_tile_base_0 = (
                                        Int64(local_expert) * Int64(expert_u32)
                                        + Int64(output_n_tile) * Int64(cta_n_blocks * tile_u32_0)
                                    )
                                self._run_gemm_chunk_persistent(
                                    bits0, stages, a_slab_bytes, b_stage_bytes,
                                    a_off, fold_off, zero16_off,
                                    a_stride_bytes, c_tensor_base, c_stride_elem,
                                    unit_f32, output_n_tile, n_chunk,
                                    a_tensor_base, b_base_0, b_tile_base_0, b_k16_stride_0,
                                    k_slabs, route_lane, valid_rows, smem_base,
                                    tid, warp_row, w_n, lane,
                                    use_evict_first, b_l2_policy,
                                    wait_dep, ws_state_addr, dep_mask, dep_val,
                                    row_scales_addr,
                                )
                            else:
                                bits1 = self.tier1.trellis_bits
                                tile_u32_1 = 8 * bits1
                                unit_f32 = cutlass.Float32(self.t1_fitq_unit)
                                b_base_1 = Int64(0)
                                row_scales_addr = Int64(0)
                                b_k16_stride_1 = Int64(0)
                                b_tile_base_1 = Int64(0)
                                if is_fc1_rt != Int32(0):
                                    b_base_1 = get_ptr_as_int64(t1_w13, Int64(0))
                                    rs_plane = Int64(cute.size(t1_w13_global)) // Int64(2)
                                    rs_idx = (
                                        Int64(proj) * rs_plane
                                        + Int64(local_expert) * Int64(self.intermediate_size)
                                        + Int64(local_n_tile) * Int64(tile_n)
                                    )
                                    row_scales_addr = get_ptr_as_int64(t1_w13_global, Int64(0)) + rs_idx * Int64(self.fitq_srow_bytes)
                                    half_n16 = self.intermediate_size // 16
                                    proj_expert_u32 = (self.hidden_size // 16) * half_n16 * tile_u32_1
                                    b_k16_stride_1 = Int64(half_n16 * tile_u32_1)
                                    plane_u32 = Int64(cute.size(t1_w13)) // Int64(2)
                                    b_tile_base_1 = (
                                        Int64(proj) * plane_u32
                                        + Int64(local_expert) * Int64(proj_expert_u32)
                                        + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32_1)
                                    )
                                else:
                                    b_base_1 = get_ptr_as_int64(t1_w2, Int64(0))
                                    rs_idx = (
                                        Int64(local_expert) * Int64(self.hidden_size)
                                        + Int64(output_n_tile) * Int64(tile_n)
                                    )
                                    row_scales_addr = get_ptr_as_int64(t1_w2_global, Int64(0)) + rs_idx * Int64(self.fitq_srow_bytes)
                                    n16 = self.hidden_size // 16
                                    expert_u32 = (self.intermediate_size // 16) * n16 * tile_u32_1
                                    b_k16_stride_1 = Int64(n16 * tile_u32_1)
                                    b_tile_base_1 = (
                                        Int64(local_expert) * Int64(expert_u32)
                                        + Int64(output_n_tile) * Int64(cta_n_blocks * tile_u32_1)
                                    )
                                self._run_gemm_chunk_persistent(
                                    bits1, stages, a_slab_bytes, b_stage_bytes,
                                    a_off, fold_off, zero16_off,
                                    a_stride_bytes, c_tensor_base, c_stride_elem,
                                    unit_f32, output_n_tile, n_chunk,
                                    a_tensor_base, b_base_1, b_tile_base_1, b_k16_stride_1,
                                    k_slabs, route_lane, valid_rows, smem_base,
                                    tid, warp_row, w_n, lane,
                                    use_evict_first, b_l2_policy,
                                    wait_dep, ws_state_addr, dep_mask, dep_val,
                                    row_scales_addr,
                                )

                        if is_fc1_rt != Int32(0):
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                old_st = _atomic_add_acq_rel_gpu_i32(
                                    ws_state_base + Int64(rb) * Int64(4), Int32(1)
                                )
                                is_last = (
                                    (old_st & Int32(_FC1_CNT_MASK)) + Int32(1) == fc1_tasks_per_block
                                ).to(Int32)
                                st_shared_i32(smem_base + Int32(ctrl_off + 20), is_last)
                            cute.arch.sync_threads()
                            if ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 20)) != Int32(0):
                                if valid_rows > Int32(0):
                                    self._run_fused_act_block(
                                        128,
                                        fc1_base_ptr,
                                        activated_base,
                                        intermediate_rotations,
                                        combined_expert,
                                        Int32(self.intermediate_size),
                                        route_lane,
                                        valid_rows,
                                        warp_id,
                                        lane,
                                    )
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb) * Int64(4),
                                        Int32(_ACT_READY_BIT),
                                    )

        cute.arch.griddepcontrol_launch_dependents()

        # Unique last-exiting active CTA resets workspace for CUDA graph replay.
        if participate != Int32(0):
            cute.arch.sync_threads()
            if tid == Int32(0):
                old_exit = _atomic_add_acq_rel_gpu_i32(
                    ws_base + Int64(_WS_EXIT_COUNT * 4), Int32(1)
                )
                act_c = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 40))
                st_shared_i32(
                    smem_base + Int32(ctrl_off + 20),
                    (old_exit + Int32(1) == act_c).to(Int32),
                )
            cute.arch.sync_threads()
            if ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 20)) != Int32(0):
                total_reset = Int32(_WS_HEADER) + actual_blocks
                idx = tid
                while idx < total_reset:
                    _st_global_relaxed_gpu_i32(ws_base + Int64(idx) * Int64(4), Int32(0))
                    idx += Int32(128)
