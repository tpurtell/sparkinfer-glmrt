"""Dedicated SM121 (GB10 Spark) persistent routed-expert FITQ 2.0 decode kernel.

Covers all 7 FITQ 2.0 flat widths (2, 2.5, 3, 3.5, 4, 4.5, 5 bits) and all 11
pairs across Qwen4 MoE (1/2/4 Sparks), GLM Flash (2/4/8 Sparks, SwiGLU clamp 10),
and general H128/I128 gated routed MoE layouts at capacities ``m = 1..128``.

Architectural highlights:
1. Single non-cooperative persistent ``ROT -> FC1 (whole-K K64 2-chain) ->
   fused SwiGLU/SiTU ACT -> FC2`` kernel with inline zero-launch SMEM/register
   route packing (``BLOCK_M = 16`` g1/g2 register B-reuse; ``BLOCK_M = 8`` at
   ``size_m == 1, top_k <= 8``) + PDL-overlapped zero-SMEM ``routed_topk_sum``
   with dead-``fc2`` L2 discard.
2. Whole-K K64 2-chain accumulation matches ``reference_fitq_routed_moe(..., tile_k=64)``
   bit-for-bit and guarantees strict ``spec == decode`` prefix-row bitwise
   invariance across all live batch sizes ``M = 1..128`` and all capacities.
3. Continuous multi-N-tile FC2 pipelining (``fc2_n_group = 4`` for ``I <= 256, cap >= 16``,
   ``2`` for ``I <= 256, cap == 1``, ``1`` for ``I > 256``): pins activated A-slabs in
   SMEM once and overlaps epilogue stores with the next N-tile's DRAM B-fetch.
   Uses ``fc1_tile_n = 32`` only for ``size_m == 1, I <= 256`` and ``64`` otherwise.
4. Wave-interleaved ``ROT -> FC1 -> ACT`` (``rot_wave_blocks = 16`` at ``size_m >= 64``),
   capping live ``rot_gate + rot_up`` in GB10's 24 MiB L2 to ``<= 1.5 MiB``.
5. Unified hoisted-constant PTX decoders (``fitq2_sm121_decoders``) with
   single-tier specialization for flats and volatile-lane tier separation for
   mixed pairs (``volatile_pair_lane=True``) -> 0 spills and 2-3 CTAs/SM across
   all 342 SM121 decode programs.
6. Alignment-guarded ``discard.global.L2`` on dead ``fc1``, ``rotation_gate``,
   and ``rotation_up`` rows inside ``_run_fused_act_block``.
7. Full ``Int64`` pool-scaled weight/activation/scale addressing, zero live
   request dimensions in compile/cache keys, and CUDA-graph replay safety
   (only 4 workspace header words, reset by the unique last-exiting CTA).
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    create_l2_evict_first_policy,
    create_l2_evict_unchanged_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_f32,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_f16_from_f32,
    st_shared_i32,
    st_shared_v4_f32,
    st_shared_v4_u32,
)
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.trellis_codebooks import FITQ

from .fitq2_sm121_decoders import (
    FITQ2_ROUTED_CODES,
    FITQ2_TILE_BYTES,
    FITQ2_TILE_U32,
    fitq2_decode_words,
    fitq2_lane_plan,
    fitq2_load_words,
)
from .fitq_ws_fc2_arrive import _discard_l2_line_pred
from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32, _vote_ballot_u32
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_k4 import (
    _atomic_add_acq_rel_gpu_i32,
    _atomic_add_relaxed_gpu_i32,
    _cp_async4_l2hint,
    _cp_async4_pred_l2hint,
    _ld_global_acquire_gpu_i32,
    _ld_global_cg_v2_u32,
    _ld_global_nc_v2_u32_l2hint,
    _nanosleep,
    _st_global_relaxed_gpu_i32,
)
from .v41_mul1_decode import (
    _A_SLAB_BYTES,
    _ACT_EXIT,
    _ACT_FC1,
    _ACT_FC2,
    _ACT_ROT,
    _ROUTE_SMEM_BYTES,
    _SC_ACT_READY,
    _SC_ROT_READY,
    _SC_TAG_MASK,
    _ST_ACT_READY,
    _ST_FC1_MASK,
    _ST_ROT_MASK,
    _ST_ROT_STEP,
    _WS_CURSOR,
    _WS_EXIT_COUNT,
    _WS_HEADER,
    _WS_ROUTE_CLAIM,
    _WS_ROUTE_READY,
    _atomic_add_shared_i32,
    _compute_v41_fc2_scratch_layout,
    _cp_async_wait_rem,
    _ctz_u32,
    _had128_quad_branchless,
    _had128_quad_pair_branchless,
    _ld_global_i32,
    _match_any_sync_u32,
    _popc_u32,
    _st_global_i32,
    _st_global_release_gpu_i32,
)

# Optional ablation overrides for matched SM121 decode benchmarking (static per compile).
_SM121_FITQ_DECODE_OVERRIDE: ContextVar[dict[str, Any] | None] = ContextVar(
    "b12x_sm121_fitq_decode_override", default=None
)


@contextmanager
def sm121_fitq_decode_override(cfg: dict[str, Any] | None) -> Iterator[None]:
    tok = _SM121_FITQ_DECODE_OVERRIDE.set(dict(cfg) if cfg is not None else None)
    try:
        yield
    finally:
        _SM121_FITQ_DECODE_OVERRIDE.reset(tok)


def _b_stage_bytes_fitq2(tile_n: int, kind: str) -> int:
    return 8 * (int(tile_n) // 16) * FITQ2_TILE_BYTES[kind]


def _smem_layout_fitq2(
    *,
    fc1_tile_n: int,
    fc2_tile_n: int,
    kind0: str,
    kind1: str,
    stages_t0: int,
    stages_t1: int,
    has_g2: bool,
    g2_stages: int,
) -> tuple[int, int, int, int, int, int]:
    """Compute SMEM layout shared by g1, g2, and inline route packing."""
    max_n = max(fc1_tile_n, fc2_tile_n)
    b_max_0 = _b_stage_bytes_fitq2(max_n, kind0)
    b_max_1 = _b_stage_bytes_fitq2(max_n, kind1)
    b_ring_g1 = max(stages_t0 * b_max_0, stages_t1 * b_max_1)
    a_off_g1 = ((b_ring_g1 + 127) // 128) * 128
    a_stages_g1 = max(stages_t0, stages_t1)
    end_g1 = a_off_g1 + a_stages_g1 * _A_SLAB_BYTES

    a_off_g2 = a_off_g1
    end_g2 = end_g1
    if has_g2:
        b_ring_g2 = max(
            min(stages_t0, g2_stages) * b_max_0,
            min(stages_t1, g2_stages) * b_max_1,
        )
        a_off_g2 = ((b_ring_g2 + 127) // 128) * 128
        end_g2 = a_off_g2 + g2_stages * (2 * _A_SLAB_BYTES)

    fold_off = ((max(end_g1, end_g2, _ROUTE_SMEM_BYTES) + 127) // 128) * 128
    fold_bytes = 2048 if max_n == 64 else 1024
    zero16_off = ((fold_off + fold_bytes + 15) // 16) * 16
    ctrl_off = zero16_off + 16
    total_bytes = ((ctrl_off + 48 + 15) // 16) * 16
    return a_off_g1, a_off_g2, fold_off, zero16_off, ctrl_off, total_bytes // 4


@cute.jit
def _consume_slab_fitq2_g1(
    kind: cutlass.Constexpr[str],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    b_stage_base: Int32,
    a_rd_stage0: Int32,
    a_rd_stage1: Int32,
    a_sub_stride: Int32,
    warp_row: Int32,
    w_n: Int32,
    plan,
    acc,
):
    """Consume one K128 SMEM slab for 1..8 routes (g1) in exact 2-chain K64 order."""
    cta_n_blocks = tile_n // 16
    tile_bytes = FITQ2_TILE_BYTES[kind]
    k16_bytes = cta_n_blocks * tile_bytes
    b_warp_base = (
        b_stage_base
        + warp_row * Int32(2 * k16_bytes)
        + w_n * Int32(n_frags * tile_bytes)
    )
    for sub in cutlass.range_constexpr(2):
        sub_off = Int32(0) if cutlass.const_expr(sub == 0) else a_sub_stride
        for kk in cutlass.range_constexpr(2):
            a_addr = (a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1) + sub_off
            b_sub_base = b_warp_base + Int32((sub * 4 + kk) * k16_bytes)
            w_cur = fitq2_load_words(b_sub_base, plan, kind)
            a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
            for jj in cutlass.range_constexpr(n_frags):
                if cutlass.const_expr(jj + 1 < n_frags):
                    w_nxt = fitq2_load_words(
                        b_sub_base + Int32((jj + 1) * tile_bytes), plan, kind
                    )
                p0, p1, p2, p3 = fitq2_decode_words(w_cur, plan, kind)
                d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc[jj * 4 + 0][0],
                    acc[jj * 4 + 1][0],
                    acc[jj * 4 + 2][0],
                    acc[jj * 4 + 3][0],
                    p0,
                    p2,
                    p1,
                    p3,
                    a0,
                    a1,
                )
                acc[jj * 4 + 0][0] = d0
                acc[jj * 4 + 1][0] = d1
                acc[jj * 4 + 2][0] = d2
                acc[jj * 4 + 3][0] = d3
                if cutlass.const_expr(jj + 1 < n_frags):
                    w_cur = w_nxt


@cute.jit
def _consume_slab_fitq2_g2(
    kind: cutlass.Constexpr[str],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    b_stage_base: Int32,
    a0_rd_stage0: Int32,
    a0_rd_stage1: Int32,
    a1_rd_stage0: Int32,
    a1_rd_stage1: Int32,
    a0_sub_stride: Int32,
    a1_sub_stride: Int32,
    warp_row: Int32,
    w_n: Int32,
    plan,
    acc0,
    acc1,
):
    """Consume one K128 SMEM slab for 9..16 routes (g2) reusing decoded B across both row groups."""
    cta_n_blocks = tile_n // 16
    tile_bytes = FITQ2_TILE_BYTES[kind]
    k16_bytes = cta_n_blocks * tile_bytes
    b_warp_base = (
        b_stage_base
        + warp_row * Int32(2 * k16_bytes)
        + w_n * Int32(n_frags * tile_bytes)
    )
    for sub in cutlass.range_constexpr(2):
        sub0 = Int32(0) if cutlass.const_expr(sub == 0) else a0_sub_stride
        sub1 = Int32(0) if cutlass.const_expr(sub == 0) else a1_sub_stride
        for kk in cutlass.range_constexpr(2):
            a0_addr = (a0_rd_stage0 if cutlass.const_expr(kk == 0) else a0_rd_stage1) + sub0
            a1_addr = (a1_rd_stage0 if cutlass.const_expr(kk == 0) else a1_rd_stage1) + sub1
            b_sub_base = b_warp_base + Int32((sub * 4 + kk) * k16_bytes)
            w_cur = fitq2_load_words(b_sub_base, plan, kind)
            a0, a1 = ldmatrix_m8n8x2_b16(a0_addr)
            a2, a3 = ldmatrix_m8n8x2_b16(a1_addr)
            for jj in cutlass.range_constexpr(n_frags):
                if cutlass.const_expr(jj + 1 < n_frags):
                    w_nxt = fitq2_load_words(
                        b_sub_base + Int32((jj + 1) * tile_bytes), plan, kind
                    )
                p0, p1, p2, p3 = fitq2_decode_words(w_cur, plan, kind)
                d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc0[jj * 4 + 0][0],
                    acc0[jj * 4 + 1][0],
                    acc0[jj * 4 + 2][0],
                    acc0[jj * 4 + 3][0],
                    p0,
                    p2,
                    p1,
                    p3,
                    a0,
                    a1,
                )
                acc0[jj * 4 + 0][0] = d0
                acc0[jj * 4 + 1][0] = d1
                acc0[jj * 4 + 2][0] = d2
                acc0[jj * 4 + 3][0] = d3
                e0, e1, e2, e3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc1[jj * 4 + 0][0],
                    acc1[jj * 4 + 1][0],
                    acc1[jj * 4 + 2][0],
                    acc1[jj * 4 + 3][0],
                    p0,
                    p2,
                    p1,
                    p3,
                    a2,
                    a3,
                )
                acc1[jj * 4 + 0][0] = e0
                acc1[jj * 4 + 1][0] = e1
                acc1[jj * 4 + 2][0] = e2
                acc1[jj * 4 + 3][0] = e3
                if cutlass.const_expr(jj + 1 < n_frags):
                    w_cur = w_nxt


class W4A16MixedTrellisSM121FitqDecode(W4A16MixedTrellisKernel):
    """SM121 (GB10 Spark) persistent inline-route-pack FITQ 2.0 decode kernel."""

    KERNEL_VERSION = 3

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        descriptor_bits: int = 9,
    ):
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            descriptor_bits=descriptor_bits,
            paired_boundary=None,
            compact_weights=False,
            token_major_rotation=False,
        )
        t0_code = self.tier0.fc1.fitq_code
        t1_code = self.tier1.fc1.fitq_code
        if (
            self.tier0.trellis_codebook != FITQ
            or t0_code not in FITQ2_ROUTED_CODES
            or t1_code not in FITQ2_ROUTED_CODES
            or self.compact_weights
            or not self.driver.activation_is_gated
            or str(self.driver.activation).strip().lower()
            not in ("silu", "silu_post_clamp", "situ")
            or int(self.hidden_size) % 128 != 0
            or int(self.intermediate_size) % 128 != 0
            or not (1 <= int(self.top_k) <= 32)
            or not (1 <= int(self.size_m) <= 128)
            or int(self.driver.moe_block_size) != 8
            or int(self.driver.fc2.moe_block_size) != 8
            or int(self.driver.fc2.schedule_route_block_factor) != 1
            or self.driver.direct_topk_routes
            or self.driver.fused_input_rotation
            or self.driver.broadcast_suh
            or self.driver.coupled_hadamard
            or self.driver.rotation_input_dtype != "bf16"
            or int(self.driver.fc1.tile_k) != 64
            or int(self.driver.fc2.tile_k) != 64
        ):
            raise ValueError(
                "W4A16MixedTrellisSM121FitqDecode requires SM121 FITQ 2.0 gated K64 decode geometry"
            )

        ovr = _SM121_FITQ_DECODE_OVERRIDE.get() or {}
        self.tier0_code = str(t0_code)
        self.tier1_code = str(t1_code)
        self.is_flat = self.tier0_code == self.tier1_code
        self.t0_fitq_q = bool(self.tier0.fc1.fitq_q)
        self.t1_fitq_q = bool(self.tier1.fc1.fitq_q)
        self.t0_fitq_unit = (
            None if self.t0_fitq_q else float(self.tier0.fc1.fitq_output_unit)
        )
        self.t1_fitq_unit = (
            None if self.t1_fitq_q else float(self.tier1.fc1.fitq_output_unit)
        )
        self.max_tile_u32 = max(
            FITQ2_TILE_U32[self.tier0_code], FITQ2_TILE_U32[self.tier1_code]
        )

        # Static compile-time knobs (never depend on live active_m).
        self.fc1_split_k = 1
        default_fc1_n = 32 if (int(self.intermediate_size) <= 256 and int(self.size_m) == 1) else 64
        self.fc1_tile_n = int(ovr.get("fc1_tile_n", default_fc1_n))
        self.fc2_tile_n = int(ovr.get("fc2_tile_n", 64))
        if self.fc1_tile_n not in (32, 64) or self.fc2_tile_n not in (32, 64):
            raise ValueError("SM121 FITQ decode tile_n must be 32 or 64")
        if int(self.intermediate_size) % self.fc1_tile_n != 0 or int(self.hidden_size) % self.fc2_tile_n != 0:
            raise ValueError("tile_n must divide projection width")

        fc2_n_tiles = int(self.hidden_size) // self.fc2_tile_n
        default_fc2_grp = 1
        if int(self.intermediate_size) <= 256:
            default_fc2_grp = 2 if int(self.size_m) == 1 else 4
        req_fc2_grp = int(ovr.get("fc2_n_group", default_fc2_grp))
        if req_fc2_grp > 1 and (int(self.intermediate_size) > 256 or fc2_n_tiles % req_fc2_grp != 0):
            req_fc2_grp = 1
        self.fc2_n_group = max(1, req_fc2_grp)

        self.block_m = 8 if (int(self.size_m) == 1 and int(self.top_k) <= 8) else 16
        self.has_g2_compile = self.block_m == 16
        # Decode holds only 8-16 FP32 accumulators -> hoist all lane decode constants (lean=False)
        # on BOTH flats and pairs; volatile_lane inside each tier branch keeps reg <= 168 (3 CTAs/SM).
        self.lean_decode = bool(ovr.get("lean_decode", False))
        self.volatile_pair_lane = bool(ovr.get("volatile_pair_lane", not self.is_flat))
        self.discard_dead_l2 = bool(ovr.get("discard_dead_l2", True))
        self.wait_nanosleep = int(ovr.get("wait_nanosleep", 16))
        self.rot_splits = int(ovr.get("rot_splits", 8))
        # Wave-interleave ROT -> FC1 -> ACT for large decode capacities (M >= 64)
        # so live rotation_gate + rotation_up stays <= 1.5 MiB in GB10's 24 MiB L2
        # instead of spilling 8-17 MiB to LPDDR5X before FC1 starts.
        default_wave = 16 if int(self.size_m) >= 64 else 0
        self.rot_wave_blocks = int(ovr.get("rot_wave_blocks", default_wave))

        # Residency & pipeline ring depths within SM121's 100 KiB SMEM / 65536 regs.
        default_ctas = 3 if (self.is_flat or self.max_tile_u32 <= 36) else 2
        if self.block_m == 8 and self.fc1_tile_n == 32 and self.max_tile_u32 <= 32:
            default_ctas = 4
        req_ctas = int(ovr.get("ctas_per_sm", default_ctas))
        req_stages = int(ovr.get("stages", 5 if self.max_tile_u32 <= 28 else 4))
        req_g2_stages = int(ovr.get("g2_stages", 4 if self.max_tile_u32 <= 32 else 3))

        # Shrink ring depths if needed to hit req_ctas within 101376 B SMEM/SM.
        ctas = max(1, min(4, req_ctas))
        st_g1 = max(2, min(6, req_stages))
        st_g2 = max(2, min(4, req_g2_stages))
        while True:
            layout = _smem_layout_fitq2(
                fc1_tile_n=self.fc1_tile_n,
                fc2_tile_n=self.fc2_tile_n,
                kind0=self.tier0_code,
                kind1=self.tier1_code,
                stages_t0=st_g1,
                stages_t1=st_g1,
                has_g2=self.has_g2_compile,
                g2_stages=st_g2,
            )
            smem_bytes = layout[5] * 4 + 1024
            if smem_bytes * ctas <= 101376:
                break
            if st_g2 > 3 and self.has_g2_compile:
                st_g2 -= 1
            elif st_g1 > 3:
                st_g1 -= 1
            elif st_g2 > 2 and self.has_g2_compile:
                st_g2 -= 1
            elif ctas > 2:
                ctas -= 1
            else:
                st_g1 = max(2, st_g1 - 1)
                if smem_bytes * ctas > 101376 and ctas > 1:
                    ctas = 1

        self.stages_t0 = st_g1
        self.stages_t1 = st_g1
        self.g2_stages_cap = st_g2
        self.ctas_per_sm = ctas
        self.persistent_ctas_per_sm = ctas
        (
            self.a_off,
            self.a_off_g2,
            self.fold_off,
            self.zero16_off,
            self.ctrl_off,
            self.smem_words,
        ) = layout
        self.cta_threads = 128
        self.shared_words = self.smem_words

        (
            self.ws_state_off,
            self.bm16_meta_off,
            self.bm16_routes_off,
            self.blk_sums_off,
            self.row_sum_stride,
            self.fc2_scratch_min_bytes,
        ) = _compute_v41_fc2_scratch_layout(
            size_m=self.size_m,
            top_k=self.top_k,
            hidden_size=self.hidden_size,
            block_m=self.block_m,
            fc1_split_k=1,
            zero_hfma2=False,
        )

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "sm121_fitq2_decode",
                self.KERNEL_VERSION,
                self.tier0_code,
                self.tier1_code,
                self.fitq_srow_bytes,
                self.block_m,
                self.fc1_tile_n,
                self.fc2_tile_n,
                self.fc2_n_group,
                self.stages_t0,
                self.stages_t1,
                self.g2_stages_cap,
                self.persistent_ctas_per_sm,
                self.lean_decode,
                self.volatile_pair_lane,
                self.discard_dead_l2,
                self.rot_splits,
                self.rot_wave_blocks,
                self.wait_nanosleep,
                self.fc2_scratch_min_bytes,
            ),
        )

    # ------------------------------------------------------------------
    # B-slab and A-slab cp.async helpers (parameterized by tile_u32)
    # ------------------------------------------------------------------

    @cute.jit
    def _hoist_b_slab_offsets(
        self,
        kind: cutlass.Constexpr[str],
        tile_n: cutlass.Constexpr[int],
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        tid: Int32,
    ):
        cta_n_blocks = tile_n // 16
        chunks_per_tile = FITQ2_TILE_U32[kind] // 4
        chunks_per_k16 = cta_n_blocks * chunks_per_tile
        total_chunks = 8 * chunks_per_k16
        iters = (total_chunks + 127) // 128
        b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)

        offs = []
        valids = []
        for it in cutlass.range_constexpr(iters):
            rem_tail = total_chunks - it * 128
            if cutlass.const_expr(rem_tail >= 128):
                chunk = Int32(it * 128) + tid
                val = Int32(1)
            else:
                if cutlass.const_expr((rem_tail & (rem_tail - 1)) == 0):
                    chunk = Int32(it * 128) + (tid & Int32(rem_tail - 1))
                else:
                    chunk = Int32(it * 128) + cutlass.select_(
                        tid < Int32(rem_tail), tid, Int32(0)
                    )
                val = (tid < Int32(rem_tail)).to(Int32)
            k16 = chunk // Int32(chunks_per_k16)
            in_k16 = chunk - k16 * Int32(chunks_per_k16)
            off_b = (Int64(k16) * b_k16_stride_u32 + Int64(in_k16) * Int64(4)) * Int64(4)
            offs.append(off_b)
            valids.append(val)
        return b_base_addr, offs, valids

    @cute.jit
    def _fetch_b_slab(
        self,
        kind: cutlass.Constexpr[str],
        tile_n: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_addr: Int64,
        b_offs,
        b_valids,
        tid: Int32,
        b_l2_policy: Uint64,
    ):
        cta_n_blocks = tile_n // 16
        chunks_per_k16 = cta_n_blocks * (FITQ2_TILE_U32[kind] // 4)
        total_chunks = 8 * chunks_per_k16
        iters = (total_chunks + 127) // 128
        b_dst_tid = b_stage_base + tid * Int32(16)
        for it in cutlass.range_constexpr(iters):
            dst = b_dst_tid + Int32(it * 2048)
            src = b_slab_addr + b_offs[it]
            if cutlass.const_expr((it + 1) * 128 <= total_chunks):
                _cp_async4_l2hint(dst, src, b_l2_policy)
            else:
                _cp_async4_pred_l2hint(dst, src, b_valids[it], b_l2_policy)

    @cute.jit
    def _fetch_a_slab(
        self,
        a_stage_base: Int32,
        a_row_base0: Int64,
        a_swz_off0: Int32,
        a_valid0: Int32,
        slab: Int32,
    ):
        cp_async4_shared_global_pred(
            a_stage_base + a_swz_off0,
            a_row_base0 + Int64(slab) * Int64(256),
            a_valid0,
        )

    @cute.jit
    def _fetch_a_slab_g2(
        self,
        a_stage_base: Int32,
        a_row_base0: Int64,
        a_row_base1: Int64,
        a_swz_off0: Int32,
        a_valid1: Int32,
        slab: Int32,
    ):
        slab_b = Int64(slab) * Int64(256)
        cp_async4_shared_global(
            a_stage_base + a_swz_off0,
            a_row_base0 + slab_b,
        )
        cp_async4_shared_global_pred(
            a_stage_base + Int32(_A_SLAB_BYTES) + a_swz_off0,
            a_row_base1 + slab_b,
            a_valid1,
        )

    # ------------------------------------------------------------------
    # Fused activation + dead L2 line discard
    # ------------------------------------------------------------------

    @cute.jit
    def _activate_h128_quad(
        self,
        gp01: Uint32,
        gp23: Uint32,
        up01: Uint32,
        up23: Uint32,
        svg01: Uint32,
        svg23: Uint32,
        svu01: Uint32,
        svu23: Uint32,
        sd01: Uint32,
        sd23: Uint32,
        sg0: Float32,
        sg1: Float32,
        sg2: Float32,
        sg3: Float32,
        sg4: Float32,
    ):
        g0, g1 = f16x2_to_f32x2(gp01)
        g2, g3 = f16x2_to_f32x2(gp23)
        u0, u1 = f16x2_to_f32x2(up01)
        u2, u3 = f16x2_to_f32x2(up23)
        gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = _had128_quad_pair_branchless(
            g0, g1, g2, g3, u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4
        )
        svg0, svg1 = f16x2_to_f32x2(svg01)
        svg2, svg3 = f16x2_to_f32x2(svg23)
        svu0, svu1 = f16x2_to_f32x2(svu01)
        svu2, svu3 = f16x2_to_f32x2(svu23)
        sd0, sd1 = f16x2_to_f32x2(sd01)
        sd2, sd3 = f16x2_to_f32x2(sd23)

        ig0, iu0 = self.driver._clamp_swiglu_inputs(gh0 * svg0, uh0 * svu0)
        ig1, iu1 = self.driver._clamp_swiglu_inputs(gh1 * svg1, uh1 * svu1)
        ig2, iu2 = self.driver._clamp_swiglu_inputs(gh2 * svg2, uh2 * svu2)
        ig3, iu3 = self.driver._clamp_swiglu_inputs(gh3 * svg3, uh3 * svu3)

        if cutlass.const_expr(self.driver.activation_is_situ):
            beta = Float32(SITU_DEFAULT_BETA)
            inv_beta = Float32(1.0 / SITU_DEFAULT_BETA)
            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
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
            a0 = self.driver._gated_silu(ig0) * iu0 * sd0
            a1 = self.driver._gated_silu(ig1) * iu1 * sd1
            a2 = self.driver._gated_silu(ig2) * iu2 * sd2
            a3 = self.driver._gated_silu(ig3) * iu3 * sd3

        o0, o1, o2, o3 = _had128_quad_branchless(
            a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
        )
        return pack_f32x2_to_f16x2(o0, o1), pack_f32x2_to_f16x2(o2, o3)

    @cute.jit
    def _run_fused_act_block(
        self,
        fc1_base: Int64,
        rot_gate_base: Int64,
        rot_up_base: Int64,
        activated_base: Int64,
        intermediate_rotations: cute.Tensor,
        combined_expert: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        warp_id: Int32,
        lane: Int32,
    ):
        """Fused H128 + SwiGLU/SiTU + H128 + alignment-guarded L2 discard of dead buffers."""
        nblk = Int32(self.intermediate_size // 128)
        total_units = valid_rows * nblk
        isz = Int64(self.intermediate_size)
        exp_rot_base = Int64(combined_expert) * Int64(3 * self.intermediate_size)
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        fc1_aligned = ((fc1_base & Int64(127)) == Int64(0)).to(Int32)

        u = warp_id
        while u < total_units:
            r = u // nblk
            blk = u - r * nblk
            route = cute.arch.shuffle_sync(route_lane, r)
            col0 = blk * Int32(128) + lane * Int32(4)
            g_off = Int64(route) * Int64(2 * self.intermediate_size) + Int64(col0)
            u_off = g_off + isz
            s_off = exp_rot_base + Int64(col0)

            gp01, gp23 = _ld_global_cg_v2_u32(fc1_base + g_off * Int64(2))
            up01, up23 = _ld_global_cg_v2_u32(fc1_base + u_off * Int64(2))
            svg01, svg23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off)
            )
            svu01, svu23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off + isz)
            )
            sd01, sd23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off + isz + isz)
            )

            p01, p23 = self._activate_h128_quad(
                gp01, gp23, up01, up23,
                svg01, svg23, svu01, svu23, sd01, sd23,
                sg0, sg1, sg2, sg3, sg4,
            )
            out_off = Int64(route) * isz + Int64(col0)
            st_global_v2_u32(activated_base + out_off * Int64(2), p01, p23)

            if cutlass.const_expr(self.discard_dead_l2):
                # All 32 lanes consumed their fc1 H128 quad during the H128 shuffles above.
                # Drop the 2 gate + 2 up 128-byte L2 lines so dead fc1 never writes back to DRAM.
                if lane < Int32(4):
                    is_up = lane >> Int32(1)
                    half_l = lane & Int32(1)
                    base_d = (
                        fc1_base
                        + (
                            Int64(route) * Int64(2 * self.intermediate_size)
                            + Int64(is_up) * isz
                            + Int64(blk * Int32(128))
                        )
                        * Int64(2)
                        + Int64(half_l * Int32(128))
                    )
                    _discard_l2_line_pred(base_d, fc1_aligned)
            u += Int32(4)

        if cutlass.const_expr(self.discard_dead_l2):
            # All FC1 tiles for this route block finished before entering _run_fused_act_block,
            # and ACT_READY has not been released yet -> rotation_gate/up rows of this block are dead.
            rg_al = ((rot_gate_base & Int64(127)) == Int64(0)).to(Int32)
            ru_al = ((rot_up_base & Int64(127)) == Int64(0)).to(Int32)
            lines_per_row = self.hidden_size // 64
            tid_local = warp_id * Int32(32) + lane
            r_d = Int32(0)
            while r_d < valid_rows:
                route_d = cute.arch.shuffle_sync(route_lane, r_d)
                row_bytes = Int64(route_d) * Int64(self.hidden_size * 2)
                for it in cutlass.range_constexpr((lines_per_row + 127) // 128):
                    li = tid_local + Int32(128 * it)
                    if li < Int32(lines_per_row):
                        line_off = row_bytes + Int64(li) * Int64(128)
                        _discard_l2_line_pred(rot_gate_base + line_off, rg_al)
                        _discard_l2_line_pred(rot_up_base + line_off, ru_al)
                r_d += Int32(1)

    # ------------------------------------------------------------------
    # Exact FITQ 2-chain K64 disjoint-SMEM epilogue (g1 and g2)
    # ------------------------------------------------------------------

    @cute.jit
    def _epilogue_store_fitq_row8(
        self,
        tile_n: cutlass.Constexpr[int],
        row_base: cutlass.Constexpr[int],
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        acc,
        unit_f32: Float32,
        row_scales_addr: Int64,
        output_n_tile: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
    ):
        """Fold K64 chains, multiply by ``fp32(srow) * unit``, and store FP16 rows."""
        fold_base = smem_base + Int32(self.fold_off)
        row0 = (lane & Int32(3)) << Int32(1)
        row1 = row0 + Int32(1)
        col_lo0 = lane >> Int32(2)
        col_hi0 = col_lo0 + Int32(8)
        odd_col = (lane & Int32(4)) != Int32(0)

        if cutlass.const_expr(row_base != 0):
            cute.arch.sync_threads()

        if cutlass.const_expr(tile_n == 32):
            base = fold_base + w_n * Int32(512)
            if warp_row == Int32(1):
                st_shared_v4_f32(
                    base + lane * Int32(16),
                    acc[0][0], acc[1][0], acc[2][0], acc[3][0],
                )
            cute.arch.sync_threads()
            if warp_row == Int32(0):
                f0, f1, f2, f3 = ld_shared_v4_f32(base + lane * Int32(16))
                cute.arch.sync_warp()
                scale_col = Int64(w_n * Int32(16) + (col_lo0 & Int32(-2)))
                lo0, lo1 = self._fitq_load_pair(row_scales_addr, scale_col)
                hi0, hi1 = self._fitq_load_pair(row_scales_addr, scale_col + Int64(8))
                sc_lo = cutlass.select_(odd_col, lo1, lo0) * unit_f32
                sc_hi = cutlass.select_(odd_col, hi1, hi0) * unit_f32
                st_shared_f16_from_f32(
                    base + (row0 * Int32(24) + col_lo0) * Int32(2),
                    (acc[0][0] + f0) * sc_lo,
                )
                st_shared_f16_from_f32(
                    base + (row1 * Int32(24) + col_lo0) * Int32(2),
                    (acc[1][0] + f1) * sc_lo,
                )
                st_shared_f16_from_f32(
                    base + (row0 * Int32(24) + col_hi0) * Int32(2),
                    (acc[2][0] + f2) * sc_hi,
                )
                st_shared_f16_from_f32(
                    base + (row1 * Int32(24) + col_hi0) * Int32(2),
                    (acc[3][0] + f3) * sc_hi,
                )
                cute.arch.sync_warp()
                row = lane >> Int32(1)
                c8 = lane & Int32(1)
                route_idx = cute.arch.shuffle_sync(route_lane, row + Int32(row_base))
                if lane < Int32(16) and row + Int32(row_base) < valid_rows:
                    q0, q1, q2, q3 = ld_shared_v4_u32(
                        base + row * Int32(48) + c8 * Int32(16)
                    )
                    out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                        output_n_tile * Int32(32) + w_n * Int32(16) + c8 * Int32(8)
                    )
                    st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
        else:
            if warp_row == Int32(1):
                for jj in cutlass.range_constexpr(2):
                    f_addr = (
                        fold_base
                        + ((w_n * Int32(2) + Int32(jj)) * Int32(32) + lane) * Int32(16)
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
                f_addr0 = fold_base + (w_n * Int32(64) + lane) * Int32(16)
                f_addr1 = f_addr0 + Int32(512)
                f0_0, f0_1, f0_2, f0_3 = ld_shared_v4_f32(f_addr0)
                f1_0, f1_1, f1_2, f1_3 = ld_shared_v4_f32(f_addr1)
                cute.arch.sync_warp()

                half_out_base = fold_base + w_n * Int32(1024)
                col_lo1 = col_lo0 + Int32(16)
                col_hi1 = col_lo0 + Int32(24)

                tile_col0 = w_n * Int32(32) + (col_lo0 & Int32(-2))
                s0, s1 = self._fitq_load_pair(row_scales_addr, Int64(tile_col0))
                sc_lo0 = cutlass.select_(odd_col, s1, s0) * unit_f32
                s0, s1 = self._fitq_load_pair(row_scales_addr, Int64(tile_col0 + Int32(8)))
                sc_hi0 = cutlass.select_(odd_col, s1, s0) * unit_f32
                s0, s1 = self._fitq_load_pair(row_scales_addr, Int64(tile_col0 + Int32(16)))
                sc_lo1 = cutlass.select_(odd_col, s1, s0) * unit_f32
                s0, s1 = self._fitq_load_pair(row_scales_addr, Int64(tile_col0 + Int32(24)))
                sc_hi1 = cutlass.select_(odd_col, s1, s0) * unit_f32

                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_lo0) * Int32(2),
                    (acc[0][0] + f0_0) * sc_lo0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_lo0) * Int32(2),
                    (acc[1][0] + f0_1) * sc_lo0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_hi0) * Int32(2),
                    (acc[2][0] + f0_2) * sc_hi0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_hi0) * Int32(2),
                    (acc[3][0] + f0_3) * sc_hi0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_lo1) * Int32(2),
                    (acc[4][0] + f1_0) * sc_lo1,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_lo1) * Int32(2),
                    (acc[5][0] + f1_1) * sc_lo1,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_hi1) * Int32(2),
                    (acc[6][0] + f1_2) * sc_hi1,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_hi1) * Int32(2),
                    (acc[7][0] + f1_3) * sc_hi1,
                )
                cute.arch.sync_warp()
                row = lane >> Int32(2)
                c8 = lane & Int32(3)
                route_idx = cute.arch.shuffle_sync(route_lane, row + Int32(row_base))
                if row + Int32(row_base) < valid_rows:
                    q0, q1, q2, q3 = ld_shared_v4_u32(
                        half_out_base + row * Int32(80) + c8 * Int32(16)
                    )
                    out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                        output_n_tile * Int32(64) + w_n * Int32(32) + c8 * Int32(8)
                    )
                    st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)

    # ------------------------------------------------------------------
    # Pipelined whole-K GEMM loops (g1: 1..8 rows, g2: 9..16 rows)
    # ------------------------------------------------------------------

    @cute.jit
    def _run_gemm_g1(
        self,
        tile_n: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        stages: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        unit_f32: Float32,
        row_scales_addr: Int64,
        output_n_tile: Int32,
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
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        plan = fitq2_lane_plan(
            lane, kind, lean=self.lean_decode, volatile_lane=self.volatile_pair_lane
        )
        b_base_addr, b_offs, b_valids = self._hoist_b_slab_offsets(
            kind, tile_n, b_tensor_base, b_tile_base_u32, b_k16_stride_u32, tid
        )
        n_frags = (tile_n // 16) // 2
        b_stage_bytes = _b_stage_bytes_fitq2(tile_n, kind)
        pref = stages - 1
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)

        a_base = smem_base + Int32(self.a_off)
        zero16_addr = smem_base + Int32(self.zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_rd_mask = Int32(0)
        a_sub_stride = Int32(0)
        if r_ldm < valid_rows:
            a_rd_base0 = a_base + (((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4))
            a_rd_base1 = a_base + (((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4))
            a_rd_mask = Int32(-1)
            a_sub_stride = Int32(128)

        row0 = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row0)
        a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
        a_valid0 = (row0 < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        in_flight = k_slabs
        if in_flight > Int32(pref):
            in_flight = Int32(pref)

        if wait_dep != Int32(0):
            # Overlap cold weight DRAM fetches with ROT/ACT dependency polling.
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_b_slab(
                        kind, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_base_addr + Int64(p) * b_slab_step_bytes,
                        b_offs, b_valids, tid, b_l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()

            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_a_slab(
                        a_base + Int32(p * _A_SLAB_BYTES),
                        a_row_base0, a_swz_off0, a_valid0, Int32(p),
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_b_slab(
                        kind, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_base_addr + Int64(p) * b_slab_step_bytes,
                        b_offs, b_valids, tid, b_l2_policy,
                    )
                    self._fetch_a_slab(
                        a_base + Int32(p * _A_SLAB_BYTES),
                        a_row_base0, a_swz_off0, a_valid0, Int32(p),
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(4 * n_frags)]
        for idx in cutlass.range_constexpr(4 * n_frags):
            acc[idx].fill(0.0)

        b_ring_bytes = Int32(stages * b_stage_bytes)
        a_ring_bytes = Int32(stages * _A_SLAB_BYTES)
        rd_b_off = Int32(0)
        wr_b_off = Int32(pref * b_stage_bytes)
        rd_a_off = Int32(0)
        wr_a_off = Int32(pref * _A_SLAB_BYTES)
        b_next_addr = b_base_addr + Int64(pref) * b_slab_step_bytes
        a_next_addr = a_row_base0 + Int64(pref * 256)
        steady_end = k_slabs - Int32(pref)
        s = Int32(0)
        while s < steady_end:
            self._fetch_b_slab(
                kind, tile_n, smem_base + wr_b_off,
                b_next_addr, b_offs, b_valids, tid, b_l2_policy,
            )
            cp_async4_shared_global_pred(
                a_base + wr_a_off + a_swz_off0, a_next_addr, a_valid0,
            )
            cute.arch.cp_async_commit_group()
            b_next_addr += b_slab_step_bytes
            a_next_addr += Int64(256)
            wr_b_off += Int32(b_stage_bytes)
            if wr_b_off == b_ring_bytes:
                wr_b_off = Int32(0)
            wr_a_off += Int32(_A_SLAB_BYTES)
            if wr_a_off == a_ring_bytes:
                wr_a_off = Int32(0)

            a_stage_off = rd_a_off & a_rd_mask
            _consume_slab_fitq2_g1(
                kind, tile_n, n_frags,
                smem_base + rd_b_off,
                a_rd_base0 + a_stage_off,
                a_rd_base1 + a_stage_off,
                a_sub_stride,
                warp_row, w_n, plan, acc,
            )

            rd_b_off += Int32(b_stage_bytes)
            if rd_b_off == b_ring_bytes:
                rd_b_off = Int32(0)
            rd_a_off += Int32(_A_SLAB_BYTES)
            if rd_a_off == a_ring_bytes:
                rd_a_off = Int32(0)

            cute.arch.cp_async_wait_group(pref - 1)
            cute.arch.sync_threads()
            s += Int32(1)

        while s < k_slabs:
            a_stage_off = rd_a_off & a_rd_mask
            _consume_slab_fitq2_g1(
                kind, tile_n, n_frags,
                smem_base + rd_b_off,
                a_rd_base0 + a_stage_off,
                a_rd_base1 + a_stage_off,
                a_sub_stride,
                warp_row, w_n, plan, acc,
            )
            rd_b_off += Int32(b_stage_bytes)
            if rd_b_off == b_ring_bytes:
                rd_b_off = Int32(0)
            rd_a_off += Int32(_A_SLAB_BYTES)
            if rd_a_off == a_ring_bytes:
                rd_a_off = Int32(0)
            if s + Int32(1) < k_slabs:
                _cp_async_wait_rem(k_slabs - Int32(2) - s, pref - 1)
                cute.arch.sync_threads()
            s += Int32(1)

        self._epilogue_store_fitq_row8(
            tile_n, 0, c_tensor_base, c_stride_elem, acc,
            unit_f32, row_scales_addr, output_n_tile,
            route_lane, valid_rows, smem_base, warp_row, w_n, lane,
        )

    @cute.jit
    def _run_gemm_g2(
        self,
        tile_n: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        stages: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        unit_f32: Float32,
        row_scales_addr: Int64,
        output_n_tile: Int32,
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
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        plan = fitq2_lane_plan(
            lane, kind, lean=self.lean_decode, volatile_lane=self.volatile_pair_lane
        )
        b_base_addr, b_offs, b_valids = self._hoist_b_slab_offsets(
            kind, tile_n, b_tensor_base, b_tile_base_u32, b_k16_stride_u32, tid
        )
        n_frags = (tile_n // 16) // 2
        b_stage_bytes = _b_stage_bytes_fitq2(tile_n, kind)
        a_stage_bytes_g2 = 2 * _A_SLAB_BYTES
        pref = stages - 1
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)

        a_base = smem_base + Int32(self.a_off_g2)
        zero16_addr = smem_base + Int32(self.zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a0_swz = ((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4)
        a1_swz = ((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4)
        a0_rd_base0 = a_base + a0_swz
        a0_rd_base1 = a_base + a1_swz
        a0_sub_stride = Int32(128)

        a1_rd_base0 = zero16_addr
        a1_rd_base1 = zero16_addr
        a1_rd_mask = Int32(0)
        a1_sub_stride = Int32(0)
        if r_ldm + Int32(8) < valid_rows:
            a1_rd_base0 = a_base + Int32(_A_SLAB_BYTES) + a0_swz
            a1_rd_base1 = a_base + Int32(_A_SLAB_BYTES) + a1_swz
            a1_rd_mask = Int32(-1)
            a1_sub_stride = Int32(128)

        row0 = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row0)
        route1 = cute.arch.shuffle_sync(route_lane, row0 + Int32(8))
        a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
        a_valid1 = (row0 + Int32(8) < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )
        a_row_base1 = (
            a_tensor_base
            + Int64(route1) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        in_flight = k_slabs
        if in_flight > Int32(pref):
            in_flight = Int32(pref)

        if wait_dep != Int32(0):
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_b_slab(
                        kind, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_base_addr + Int64(p) * b_slab_step_bytes,
                        b_offs, b_valids, tid, b_l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()

            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_a_slab_g2(
                        a_base + Int32(p * a_stage_bytes_g2),
                        a_row_base0, a_row_base1, a_swz_off0, a_valid1, Int32(p),
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_b_slab(
                        kind, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_base_addr + Int64(p) * b_slab_step_bytes,
                        b_offs, b_valids, tid, b_l2_policy,
                    )
                    self._fetch_a_slab_g2(
                        a_base + Int32(p * a_stage_bytes_g2),
                        a_row_base0, a_row_base1, a_swz_off0, a_valid1, Int32(p),
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        acc0 = [cute.make_rmem_tensor((1,), Float32) for _ in range(4 * n_frags)]
        acc1 = [cute.make_rmem_tensor((1,), Float32) for _ in range(4 * n_frags)]
        for idx in cutlass.range_constexpr(4 * n_frags):
            acc0[idx].fill(0.0)
            acc1[idx].fill(0.0)

        b_ring_bytes = Int32(stages * b_stage_bytes)
        a_ring_bytes = Int32(stages * a_stage_bytes_g2)
        rd_b_off = Int32(0)
        wr_b_off = Int32(pref * b_stage_bytes)
        rd_a_off = Int32(0)
        wr_a_off = Int32(pref * a_stage_bytes_g2)
        b_next_addr = b_base_addr + Int64(pref) * b_slab_step_bytes
        a0_next = a_row_base0 + Int64(pref * 256)
        a1_next = a_row_base1 + Int64(pref * 256)
        steady_end = k_slabs - Int32(pref)
        s = Int32(0)
        while s < steady_end:
            self._fetch_b_slab(
                kind, tile_n, smem_base + wr_b_off,
                b_next_addr, b_offs, b_valids, tid, b_l2_policy,
            )
            cp_async4_shared_global(a_base + wr_a_off + a_swz_off0, a0_next)
            cp_async4_shared_global_pred(
                a_base + wr_a_off + Int32(_A_SLAB_BYTES) + a_swz_off0, a1_next, a_valid1,
            )
            cute.arch.cp_async_commit_group()
            b_next_addr += b_slab_step_bytes
            a0_next += Int64(256)
            a1_next += Int64(256)
            wr_b_off += Int32(b_stage_bytes)
            if wr_b_off == b_ring_bytes:
                wr_b_off = Int32(0)
            wr_a_off += Int32(a_stage_bytes_g2)
            if wr_a_off == a_ring_bytes:
                wr_a_off = Int32(0)

            a1_stage_off = rd_a_off & a1_rd_mask
            _consume_slab_fitq2_g2(
                kind, tile_n, n_frags,
                smem_base + rd_b_off,
                a0_rd_base0 + rd_a_off,
                a0_rd_base1 + rd_a_off,
                a1_rd_base0 + a1_stage_off,
                a1_rd_base1 + a1_stage_off,
                a0_sub_stride,
                a1_sub_stride,
                warp_row, w_n, plan, acc0, acc1,
            )

            rd_b_off += Int32(b_stage_bytes)
            if rd_b_off == b_ring_bytes:
                rd_b_off = Int32(0)
            rd_a_off += Int32(a_stage_bytes_g2)
            if rd_a_off == a_ring_bytes:
                rd_a_off = Int32(0)

            cute.arch.cp_async_wait_group(pref - 1)
            cute.arch.sync_threads()
            s += Int32(1)

        while s < k_slabs:
            a1_stage_off = rd_a_off & a1_rd_mask
            _consume_slab_fitq2_g2(
                kind, tile_n, n_frags,
                smem_base + rd_b_off,
                a0_rd_base0 + rd_a_off,
                a0_rd_base1 + rd_a_off,
                a1_rd_base0 + a1_stage_off,
                a1_rd_base1 + a1_stage_off,
                a0_sub_stride,
                a1_sub_stride,
                warp_row, w_n, plan, acc0, acc1,
            )
            rd_b_off += Int32(b_stage_bytes)
            if rd_b_off == b_ring_bytes:
                rd_b_off = Int32(0)
            rd_a_off += Int32(a_stage_bytes_g2)
            if rd_a_off == a_ring_bytes:
                rd_a_off = Int32(0)
            if s + Int32(1) < k_slabs:
                _cp_async_wait_rem(k_slabs - Int32(2) - s, pref - 1)
                cute.arch.sync_threads()
            s += Int32(1)

        self._epilogue_store_fitq_row8(
            tile_n, 0, c_tensor_base, c_stride_elem, acc0,
            unit_f32, row_scales_addr, output_n_tile,
            route_lane, valid_rows, smem_base, warp_row, w_n, lane,
        )
        self._epilogue_store_fitq_row8(
            tile_n, 8, c_tensor_base, c_stride_elem, acc1,
            unit_f32, row_scales_addr, output_n_tile,
            route_lane, valid_rows, smem_base, warp_row, w_n, lane,
        )

    @cute.jit
    def _run_gemm(
        self,
        tile_n: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        stages: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        unit_f32: Float32,
        row_scales_addr: Int64,
        output_n_tile: Int32,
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
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        if cutlass.const_expr(self.has_g2_compile):
            g2_stages = min(stages, self.g2_stages_cap)
            if valid_rows <= Int32(8):
                self._run_gemm_g1(
                    tile_n, kind, stages,
                    a_stride_bytes, c_tensor_base, c_stride_elem,
                    unit_f32, row_scales_addr, output_n_tile,
                    a_tensor_base, b_tensor_base, b_tile_base_u32, b_k16_stride_u32,
                    k_slabs, route_lane, valid_rows, smem_base,
                    tid, warp_row, w_n, lane, b_l2_policy,
                    wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
                )
            else:
                self._run_gemm_g2(
                    tile_n, kind, g2_stages,
                    a_stride_bytes, c_tensor_base, c_stride_elem,
                    unit_f32, row_scales_addr, output_n_tile,
                    a_tensor_base, b_tensor_base, b_tile_base_u32, b_k16_stride_u32,
                    k_slabs, route_lane, valid_rows, smem_base,
                    tid, warp_row, w_n, lane, b_l2_policy,
                    wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
                )
        else:
            self._run_gemm_g1(
                tile_n, kind, stages,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_f32, row_scales_addr, output_n_tile,
                a_tensor_base, b_tensor_base, b_tile_base_u32, b_k16_stride_u32,
                k_slabs, route_lane, valid_rows, smem_base,
                tid, warp_row, w_n, lane, b_l2_policy,
                wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
            )

    # ------------------------------------------------------------------
    # Continuous multi-N-tile FC2 pipeline for small I (k_slabs <= 2):
    # pins A (activated) in SMEM once and streams N_group consecutive
    # N-tiles of B back-to-back, overlapping epilogue with next DRAM fetch.
    # ------------------------------------------------------------------

    @cute.jit
    def _run_gemm_fc2_grouped_g1(
        self,
        tile_n: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        stages: cutlass.Constexpr[int],
        n_group: cutlass.Constexpr[int],
        k_slabs_c: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        unit_f32: Float32,
        row_scales_addr: Int64,
        nt_base: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        plan = fitq2_lane_plan(
            lane, kind, lean=self.lean_decode, volatile_lane=self.volatile_pair_lane
        )
        b_base_addr, b_offs, b_valids = self._hoist_b_slab_offsets(
            kind, tile_n, b_tensor_base, b_tile_base_u32, b_k16_stride_u32, tid
        )
        n_frags = (tile_n // 16) // 2
        cta_n_blocks = tile_n // 16
        b_stage_bytes = _b_stage_bytes_fitq2(tile_n, kind)
        total_steps = n_group * k_slabs_c
        init_cnt = min(stages - 1, total_steps)
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)
        b_ntile_step_bytes = Int64(cta_n_blocks * FITQ2_TILE_U32[kind] * 4)
        rs_ntile_step_bytes = Int64(tile_n * self.fitq_srow_bytes)

        a_base = smem_base + Int32(self.a_off)
        zero16_addr = smem_base + Int32(self.zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_rd_mask = Int32(0)
        a_sub_stride = Int32(0)
        if r_ldm < valid_rows:
            a_rd_base0 = a_base + (((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4))
            a_rd_base1 = a_base + (((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4))
            a_rd_mask = Int32(-1)
            a_sub_stride = Int32(128)

        row0 = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row0)
        a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
        a_valid0 = (row0 < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        if wait_dep != Int32(0):
            # Group 0: B[0] overlapped behind ACT_READY poll.
            self._fetch_b_slab(
                kind, tile_n, smem_base, b_base_addr, b_offs, b_valids, tid, b_l2_policy,
            )
            cute.arch.cp_async_commit_group()
            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
            # Group 1: all k_slabs_c of A pinned into a_base[0..k_slabs_c-1].
            for ks in cutlass.range_constexpr(k_slabs_c):
                self._fetch_a_slab(
                    a_base + Int32(ks * _A_SLAB_BYTES),
                    a_row_base0, a_swz_off0, a_valid0, Int32(ks),
                )
            cute.arch.cp_async_commit_group()
            # Groups 2..init_cnt: remaining initial B-slabs.
            for p in cutlass.range_constexpr(1, init_cnt):
                self._fetch_b_slab(
                    kind, tile_n, smem_base + Int32(p * b_stage_bytes),
                    b_base_addr
                    + Int64(p // k_slabs_c) * b_ntile_step_bytes
                    + Int64(p % k_slabs_c) * b_slab_step_bytes,
                    b_offs, b_valids, tid, b_l2_policy,
                )
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(init_cnt - 1)
            cute.arch.sync_threads()
        else:
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
            # Group 0: B[0] + all k_slabs_c of A.
            self._fetch_b_slab(
                kind, tile_n, smem_base, b_base_addr, b_offs, b_valids, tid, b_l2_policy,
            )
            for ks in cutlass.range_constexpr(k_slabs_c):
                self._fetch_a_slab(
                    a_base + Int32(ks * _A_SLAB_BYTES),
                    a_row_base0, a_swz_off0, a_valid0, Int32(ks),
                )
            cute.arch.cp_async_commit_group()
            for p in cutlass.range_constexpr(1, init_cnt):
                self._fetch_b_slab(
                    kind, tile_n, smem_base + Int32(p * b_stage_bytes),
                    b_base_addr
                    + Int64(p // k_slabs_c) * b_ntile_step_bytes
                    + Int64(p % k_slabs_c) * b_slab_step_bytes,
                    b_offs, b_valids, tid, b_l2_policy,
                )
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(init_cnt - 1)
            cute.arch.sync_threads()

        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(4 * n_frags)]
        b_ring_bytes = Int32(stages * b_stage_bytes)
        rd_b_off = Int32(0)
        wr_b_off = Int32(init_cnt * b_stage_bytes)
        iss_gn = Int32(init_cnt // k_slabs_c)
        iss_ks = Int32(init_cnt % k_slabs_c)
        s = Int32(0)
        gn = Int32(0)
        while gn < Int32(n_group):
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc[idx].fill(0.0)
            for ks in cutlass.range_constexpr(k_slabs_c):
                if s + Int32(init_cnt) < Int32(total_steps):
                    b_iss_addr = (
                        b_base_addr
                        + Int64(iss_gn) * b_ntile_step_bytes
                        + Int64(iss_ks) * b_slab_step_bytes
                    )
                    self._fetch_b_slab(
                        kind, tile_n, smem_base + wr_b_off,
                        b_iss_addr, b_offs, b_valids, tid, b_l2_policy,
                    )
                    cute.arch.cp_async_commit_group()
                    wr_b_off += Int32(b_stage_bytes)
                    if wr_b_off == b_ring_bytes:
                        wr_b_off = Int32(0)
                    if cutlass.const_expr(k_slabs_c == 1):
                        iss_gn += Int32(1)
                    else:
                        iss_ks = iss_ks ^ Int32(1)
                        if iss_ks == Int32(0):
                            iss_gn += Int32(1)

                a_stage_off = Int32(ks * _A_SLAB_BYTES) & a_rd_mask
                _consume_slab_fitq2_g1(
                    kind, tile_n, n_frags,
                    smem_base + rd_b_off,
                    a_rd_base0 + a_stage_off,
                    a_rd_base1 + a_stage_off,
                    a_sub_stride,
                    warp_row, w_n, plan, acc,
                )
                rd_b_off += Int32(b_stage_bytes)
                if rd_b_off == b_ring_bytes:
                    rd_b_off = Int32(0)
                if cutlass.const_expr(ks + 1 < k_slabs_c):
                    rem = Int32(total_steps - 2) - s
                    if rem > Int32(init_cnt - 1):
                        rem = Int32(init_cnt - 1)
                    _cp_async_wait_rem(rem, init_cnt - 1)
                    cute.arch.sync_threads()
                s += Int32(1)

            self._epilogue_store_fitq_row8(
                tile_n, 0, c_tensor_base, c_stride_elem, acc,
                unit_f32, row_scales_addr + Int64(gn) * rs_ntile_step_bytes, nt_base + gn,
                route_lane, valid_rows, smem_base, warp_row, w_n, lane,
            )
            if gn + Int32(1) < Int32(n_group):
                rem_g = Int32(total_steps - 1) - s
                if rem_g > Int32(init_cnt - 1):
                    rem_g = Int32(init_cnt - 1)
                _cp_async_wait_rem(rem_g, init_cnt - 1)
                cute.arch.sync_threads()
            gn += Int32(1)

    @cute.jit
    def _run_gemm_fc2_grouped_g2(
        self,
        tile_n: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        stages: cutlass.Constexpr[int],
        n_group: cutlass.Constexpr[int],
        k_slabs_c: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        unit_f32: Float32,
        row_scales_addr: Int64,
        nt_base: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        plan = fitq2_lane_plan(
            lane, kind, lean=self.lean_decode, volatile_lane=self.volatile_pair_lane
        )
        b_base_addr, b_offs, b_valids = self._hoist_b_slab_offsets(
            kind, tile_n, b_tensor_base, b_tile_base_u32, b_k16_stride_u32, tid
        )
        n_frags = (tile_n // 16) // 2
        cta_n_blocks = tile_n // 16
        b_stage_bytes = _b_stage_bytes_fitq2(tile_n, kind)
        a_stage_bytes_g2 = 2 * _A_SLAB_BYTES
        total_steps = n_group * k_slabs_c
        init_cnt = min(stages - 1, total_steps)
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)
        b_ntile_step_bytes = Int64(cta_n_blocks * FITQ2_TILE_U32[kind] * 4)
        rs_ntile_step_bytes = Int64(tile_n * self.fitq_srow_bytes)

        a_base = smem_base + Int32(self.a_off_g2)
        zero16_addr = smem_base + Int32(self.zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a0_swz = ((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4)
        a1_swz = ((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4)
        a0_rd_base0 = a_base + a0_swz
        a0_rd_base1 = a_base + a1_swz
        a0_sub_stride = Int32(128)

        a1_rd_base0 = zero16_addr
        a1_rd_base1 = zero16_addr
        a1_rd_mask = Int32(0)
        a1_sub_stride = Int32(0)
        if r_ldm + Int32(8) < valid_rows:
            a1_rd_base0 = a_base + Int32(_A_SLAB_BYTES) + a0_swz
            a1_rd_base1 = a_base + Int32(_A_SLAB_BYTES) + a1_swz
            a1_rd_mask = Int32(-1)
            a1_sub_stride = Int32(128)

        row0 = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row0)
        route1 = cute.arch.shuffle_sync(route_lane, row0 + Int32(8))
        a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
        a_valid1 = (row0 + Int32(8) < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )
        a_row_base1 = (
            a_tensor_base
            + Int64(route1) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        if wait_dep != Int32(0):
            self._fetch_b_slab(
                kind, tile_n, smem_base, b_base_addr, b_offs, b_valids, tid, b_l2_policy,
            )
            cute.arch.cp_async_commit_group()
            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
            for ks in cutlass.range_constexpr(k_slabs_c):
                self._fetch_a_slab_g2(
                    a_base + Int32(ks * a_stage_bytes_g2),
                    a_row_base0, a_row_base1, a_swz_off0, a_valid1, Int32(ks),
                )
            cute.arch.cp_async_commit_group()
            for p in cutlass.range_constexpr(1, init_cnt):
                self._fetch_b_slab(
                    kind, tile_n, smem_base + Int32(p * b_stage_bytes),
                    b_base_addr
                    + Int64(p // k_slabs_c) * b_ntile_step_bytes
                    + Int64(p % k_slabs_c) * b_slab_step_bytes,
                    b_offs, b_valids, tid, b_l2_policy,
                )
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(init_cnt - 1)
            cute.arch.sync_threads()
        else:
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
            self._fetch_b_slab(
                kind, tile_n, smem_base, b_base_addr, b_offs, b_valids, tid, b_l2_policy,
            )
            for ks in cutlass.range_constexpr(k_slabs_c):
                self._fetch_a_slab_g2(
                    a_base + Int32(ks * a_stage_bytes_g2),
                    a_row_base0, a_row_base1, a_swz_off0, a_valid1, Int32(ks),
                )
            cute.arch.cp_async_commit_group()
            for p in cutlass.range_constexpr(1, init_cnt):
                self._fetch_b_slab(
                    kind, tile_n, smem_base + Int32(p * b_stage_bytes),
                    b_base_addr
                    + Int64(p // k_slabs_c) * b_ntile_step_bytes
                    + Int64(p % k_slabs_c) * b_slab_step_bytes,
                    b_offs, b_valids, tid, b_l2_policy,
                )
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(init_cnt - 1)
            cute.arch.sync_threads()

        acc0 = [cute.make_rmem_tensor((1,), Float32) for _ in range(4 * n_frags)]
        acc1 = [cute.make_rmem_tensor((1,), Float32) for _ in range(4 * n_frags)]
        b_ring_bytes = Int32(stages * b_stage_bytes)
        rd_b_off = Int32(0)
        wr_b_off = Int32(init_cnt * b_stage_bytes)
        iss_gn = Int32(init_cnt // k_slabs_c)
        iss_ks = Int32(init_cnt % k_slabs_c)
        s = Int32(0)
        gn = Int32(0)
        while gn < Int32(n_group):
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc0[idx].fill(0.0)
                acc1[idx].fill(0.0)
            for ks in cutlass.range_constexpr(k_slabs_c):
                if s + Int32(init_cnt) < Int32(total_steps):
                    b_iss_addr = (
                        b_base_addr
                        + Int64(iss_gn) * b_ntile_step_bytes
                        + Int64(iss_ks) * b_slab_step_bytes
                    )
                    self._fetch_b_slab(
                        kind, tile_n, smem_base + wr_b_off,
                        b_iss_addr, b_offs, b_valids, tid, b_l2_policy,
                    )
                    cute.arch.cp_async_commit_group()
                    wr_b_off += Int32(b_stage_bytes)
                    if wr_b_off == b_ring_bytes:
                        wr_b_off = Int32(0)
                    if cutlass.const_expr(k_slabs_c == 1):
                        iss_gn += Int32(1)
                    else:
                        iss_ks = iss_ks ^ Int32(1)
                        if iss_ks == Int32(0):
                            iss_gn += Int32(1)

                a_off_ks = Int32(ks * a_stage_bytes_g2)
                a1_stage_off = a_off_ks & a1_rd_mask
                _consume_slab_fitq2_g2(
                    kind, tile_n, n_frags,
                    smem_base + rd_b_off,
                    a0_rd_base0 + a_off_ks,
                    a0_rd_base1 + a_off_ks,
                    a1_rd_base0 + a1_stage_off,
                    a1_rd_base1 + a1_stage_off,
                    a0_sub_stride,
                    a1_sub_stride,
                    warp_row, w_n, plan, acc0, acc1,
                )
                rd_b_off += Int32(b_stage_bytes)
                if rd_b_off == b_ring_bytes:
                    rd_b_off = Int32(0)
                if cutlass.const_expr(ks + 1 < k_slabs_c):
                    rem = Int32(total_steps - 2) - s
                    if rem > Int32(init_cnt - 1):
                        rem = Int32(init_cnt - 1)
                    _cp_async_wait_rem(rem, init_cnt - 1)
                    cute.arch.sync_threads()
                s += Int32(1)

            rs_gn = row_scales_addr + Int64(gn) * rs_ntile_step_bytes
            self._epilogue_store_fitq_row8(
                tile_n, 0, c_tensor_base, c_stride_elem, acc0,
                unit_f32, rs_gn, nt_base + gn,
                route_lane, valid_rows, smem_base, warp_row, w_n, lane,
            )
            self._epilogue_store_fitq_row8(
                tile_n, 8, c_tensor_base, c_stride_elem, acc1,
                unit_f32, rs_gn, nt_base + gn,
                route_lane, valid_rows, smem_base, warp_row, w_n, lane,
            )
            if gn + Int32(1) < Int32(n_group):
                rem_g = Int32(total_steps - 1) - s
                if rem_g > Int32(init_cnt - 1):
                    rem_g = Int32(init_cnt - 1)
                _cp_async_wait_rem(rem_g, init_cnt - 1)
                cute.arch.sync_threads()
            gn += Int32(1)

    @cute.jit
    def _run_gemm_fc2_grouped(
        self,
        tile_n: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        stages: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        unit_f32: Float32,
        row_scales_addr: Int64,
        nt_base: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        n_group = self.fc2_n_group
        k_slabs_c = self.intermediate_size // 128
        if cutlass.const_expr(self.has_g2_compile):
            g2_stages = min(stages, self.g2_stages_cap)
            if valid_rows <= Int32(8):
                self._run_gemm_fc2_grouped_g1(
                    tile_n, kind, stages, n_group, k_slabs_c,
                    a_stride_bytes, c_tensor_base, c_stride_elem,
                    unit_f32, row_scales_addr, nt_base,
                    a_tensor_base, b_tensor_base, b_tile_base_u32, b_k16_stride_u32,
                    route_lane, valid_rows, smem_base,
                    tid, warp_row, w_n, lane, b_l2_policy,
                    wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
                )
            else:
                self._run_gemm_fc2_grouped_g2(
                    tile_n, kind, g2_stages, n_group, k_slabs_c,
                    a_stride_bytes, c_tensor_base, c_stride_elem,
                    unit_f32, row_scales_addr, nt_base,
                    a_tensor_base, b_tensor_base, b_tile_base_u32, b_k16_stride_u32,
                    route_lane, valid_rows, smem_base,
                    tid, warp_row, w_n, lane, b_l2_policy,
                    wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
                )
        else:
            self._run_gemm_fc2_grouped_g1(
                tile_n, kind, stages, n_group, k_slabs_c,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_f32, row_scales_addr, nt_base,
                a_tensor_base, b_tensor_base, b_tile_base_u32, b_k16_stride_u32,
                route_lane, valid_rows, smem_base,
                tid, warp_row, w_n, lane, b_l2_policy,
                wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
            )

    # ------------------------------------------------------------------
    # Inline zero-launch route packer (block_m = 8 or 16)
    # ------------------------------------------------------------------

    @cute.jit
    def _inline_route_pack(
        self,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        bm_routes_base: Int64,
        bm_meta_base: Int64,
        ws_state_base: Int64,
        ws_base: Int64,
        smem_base: Int32,
        tid: Int32,
        warp_id: Int32,
        lane: Int32,
        live_routes: Int32,
        route_num_experts: Int32,
        total_experts: Int32,
    ):
        bm_shift = 4 if self.block_m == 16 else 3
        bm_mask = self.block_m - 1

        # Fast 1-warp register route-pack for live_routes <= 32 (zero SMEM scan).
        done_fast = Int32(0)
        if live_routes <= Int32(32):
            fast_ok = Int32(0)
            if warp_id == Int32(0):
                ex_w = Int32(-1)
                if lane < live_routes:
                    raw_w = raw_topk_ids[lane].to(Int32)
                    if raw_w >= Int32(0) and raw_w < route_num_experts:
                        e_w = global_to_combined[raw_w].to(Int32)
                        if e_w >= Int32(0) and e_w < total_experts:
                            ex_w = e_w
                val_mask = _vote_ballot_u32((ex_w >= Int32(0)).to(Int32))
                eq_mask = _match_any_sync_u32(ex_w) & val_mask
                cnt_w = _popc_u32(eq_mask) if ex_w >= Int32(0) else Int32(0)
                too_big = _vote_ballot_u32((cnt_w > Int32(self.block_m)).to(Int32))
                if too_big == Uint32(0):
                    fast_ok = Int32(1)
                    lower_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
                    rank_w = _popc_u32(eq_mask & lower_mask)
                    is_head = (ex_w >= Int32(0) and rank_w == Int32(0)).to(Int32)
                    head_mask = _vote_ballot_u32(is_head)
                    tot_blks = _popc_u32(head_mask)
                    my_blk_head = _popc_u32(head_mask & lower_mask)
                    head_lane = _ctz_u32(eq_mask) if ex_w >= Int32(0) else Int32(0)
                    my_blk = cute.arch.shuffle_sync(my_blk_head, head_lane)
                    if is_head != Int32(0):
                        _st_global_i32(
                            bm_meta_base + Int64(my_blk) * Int64(4),
                            ex_w | (cnt_w << Int32(16)),
                        )
                    if ex_w >= Int32(0):
                        _st_global_i32(
                            bm_routes_base
                            + Int64(my_blk * Int32(self.block_m) + rank_w) * Int64(4),
                            lane,
                        )
                    if lane == Int32(0):
                        st_shared_i32(
                            smem_base + Int32(self.ctrl_off + 28),
                            tot_blks + Int32(1),
                        )
                if lane == Int32(0):
                    st_shared_i32(smem_base + Int32(self.ctrl_off + 24), fast_ok)
            cute.arch.sync_threads()
            done_fast = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 24))
            if done_fast != Int32(0):
                rdy_fast = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 28))
                tot_fast = rdy_fast - Int32(1)
                if tid < tot_fast:
                    _st_global_relaxed_gpu_i32(
                        ws_state_base + Int64(tid) * Int64(4), Int32(0)
                    )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_global_release_gpu_i32(
                        ws_base + Int64(_WS_ROUTE_READY * 4),
                        rdy_fast,
                    )

        if done_fast == Int32(0):
            i = tid
            while i < total_experts:
                st_shared_i32(smem_base + i * Int32(4), Int32(0))
                i += Int32(128)
            cute.arch.sync_threads()

            r = tid
            while r < live_routes:
                raw_r = raw_topk_ids[r].to(Int32)
                if raw_r >= Int32(0) and raw_r < route_num_experts:
                    e_r = global_to_combined[raw_r].to(Int32)
                    if e_r >= Int32(0) and e_r < total_experts:
                        _atomic_add_shared_i32(smem_base + e_r * Int32(4), Int32(1))
                r += Int32(128)
            cute.arch.sync_threads()

            per_t = (total_experts + Int32(127)) >> Int32(7)
            e_start = tid * per_t
            e_end = e_start + per_t
            if e_end > total_experts:
                e_end = total_experts

            my_blks = Int32(0)
            e = e_start
            while e < e_end:
                c = ld_shared_i32_relaxed(smem_base + e * Int32(4))
                if c > Int32(0):
                    my_blks += (c + Int32(bm_mask)) >> Int32(bm_shift)
                e += Int32(1)

            val = my_blks
            for d in cutlass.range_constexpr(5):
                st = 1 << d
                up = cute.arch.shuffle_sync_up(val, offset=st)
                if lane >= Int32(st):
                    val += up
            scan_base = smem_base + Int32(2048 * 4)
            if lane == Int32(31):
                st_shared_i32(scan_base + warp_id * Int32(4), val)
            cute.arch.sync_threads()

            w0 = ld_shared_i32_relaxed(scan_base + Int32(0))
            w1 = ld_shared_i32_relaxed(scan_base + Int32(4))
            w2 = ld_shared_i32_relaxed(scan_base + Int32(8))
            w3 = ld_shared_i32_relaxed(scan_base + Int32(12))
            warp_base = Int32(0)
            if warp_id == Int32(1):
                warp_base = w0
            elif warp_id == Int32(2):
                warp_base = w0 + w1
            elif warp_id == Int32(3):
                warp_base = w0 + w1 + w2
            run_blk = warp_base + val - my_blks
            total_blocks = w0 + w1 + w2 + w3

            e = e_start
            while e < e_end:
                c = ld_shared_i32_relaxed(smem_base + e * Int32(4))
                if c > Int32(0):
                    nb = (c + Int32(bm_mask)) >> Int32(bm_shift)
                    st_shared_i32(smem_base + e * Int32(4), run_blk << Int32(16))
                    b = Int32(0)
                    while b < nb:
                        rem = c - (b << Int32(bm_shift))
                        vr = Int32(self.block_m)
                        if rem < vr:
                            vr = rem
                        same_next = (b + Int32(1) < nb).to(Int32)
                        packed_meta = e | (vr << Int32(16)) | (same_next << Int32(30))
                        _st_global_i32(
                            bm_meta_base + Int64(run_blk + b) * Int64(4),
                            packed_meta,
                        )
                        b += Int32(1)
                    run_blk += nb
                e += Int32(1)
            cute.arch.sync_threads()

            r = tid
            while r < live_routes:
                raw_r = raw_topk_ids[r].to(Int32)
                if raw_r >= Int32(0) and raw_r < route_num_experts:
                    e_r = global_to_combined[raw_r].to(Int32)
                    if e_r >= Int32(0) and e_r < total_experts:
                        old_r = _atomic_add_shared_i32(smem_base + e_r * Int32(4), Int32(1))
                        rb_r = (old_r >> Int32(16)) + ((old_r & Int32(0xFFFF)) >> Int32(bm_shift))
                        sl_r = old_r & Int32(bm_mask)
                        _st_global_i32(
                            bm_routes_base
                            + Int64(rb_r * Int32(self.block_m) + sl_r) * Int64(4),
                            r,
                        )
                r += Int32(128)

            zi = tid
            while zi < total_blocks:
                _st_global_relaxed_gpu_i32(ws_state_base + Int64(zi) * Int64(4), Int32(0))
                zi += Int32(128)
            cute.arch.sync_threads()

            if tid == Int32(0):
                _st_global_release_gpu_i32(
                    ws_base + Int64(_WS_ROUTE_READY * 4),
                    total_blocks + Int32(1),
                )

    # ------------------------------------------------------------------
    # Persistent decode kernel (inline pack + ROT + FC1 + ACT + FC2 + PDL)
    # ------------------------------------------------------------------

    @cute.jit
    def _dispatch_tile_gemm(
        self,
        tile_n: cutlass.Constexpr[int],
        is_fc1_rt: Int32,
        proj: Int32,
        is_t0: cutlass.Boolean,
        local_expert: Int32,
        local_n_tile: Int32,
        output_n_tile: Int32,
        a_tensor_base: Int64,
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        k_slabs: Int32,
        t0_w13: cute.Tensor,
        t0_w2: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t0_w2_global: cute.Tensor,
        t1_w13: cute.Tensor,
        t1_w2: cute.Tensor,
        t1_w13_global: cute.Tensor,
        t1_w2_global: cute.Tensor,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        cta_n_blocks = tile_n // 16
        half_n16 = self.intermediate_size // 16
        n16 = self.hidden_size // 16
        srow_b = Int64(self.fitq_srow_bytes)

        if cutlass.const_expr(self.is_flat):
            # Single-tier compile specialization for flat packages (still supports
            # active experts in either tier slot without duplicating GEMM code).
            t_u32 = FITQ2_TILE_U32[self.tier0_code]
            b_base = Int64(0)
            g_base = Int64(0)
            gate_cnt = tier0_gate_experts
            if is_t0:
                b_base = (
                    get_ptr_as_int64(t0_w13, Int64(0))
                    if is_fc1_rt != Int32(0)
                    else get_ptr_as_int64(t0_w2, Int64(0))
                )
                g_base = (
                    get_ptr_as_int64(t0_w13_global, Int64(0))
                    if is_fc1_rt != Int32(0)
                    else get_ptr_as_int64(t0_w2_global, Int64(0))
                )
            else:
                gate_cnt = tier1_gate_experts
                b_base = (
                    get_ptr_as_int64(t1_w13, Int64(0))
                    if is_fc1_rt != Int32(0)
                    else get_ptr_as_int64(t1_w2, Int64(0))
                )
                g_base = (
                    get_ptr_as_int64(t1_w13_global, Int64(0))
                    if is_fc1_rt != Int32(0)
                    else get_ptr_as_int64(t1_w2_global, Int64(0))
                )
            unit_f32 = (
                ld_global_nc_f32(g_base - Int64(4))
                if cutlass.const_expr(self.t0_fitq_q)
                else Float32(self.t0_fitq_unit)
            )
            b_k16 = Int64(n16 * t_u32)
            b_tile = Int64(0)
            rs_idx = Int64(0)
            if is_fc1_rt != Int32(0):
                proj_u32 = Int64((self.hidden_size // 16) * half_n16 * t_u32)
                b_k16 = Int64(half_n16 * t_u32)
                b_tile = (
                    Int64(proj) * Int64(gate_cnt) * proj_u32
                    + Int64(local_expert) * proj_u32
                    + Int64(local_n_tile) * Int64(cta_n_blocks * t_u32)
                )
                rs_idx = (
                    Int64(proj) * Int64(gate_cnt) * Int64(self.intermediate_size)
                    + Int64(local_expert) * Int64(self.intermediate_size)
                    + Int64(local_n_tile) * Int64(tile_n)
                )
            else:
                exp_u32 = Int64((self.intermediate_size // 16) * n16 * t_u32)
                b_tile = (
                    Int64(local_expert) * exp_u32
                    + Int64(output_n_tile) * Int64(cta_n_blocks * t_u32)
                )
                rs_idx = (
                    Int64(local_expert) * Int64(self.hidden_size)
                    + Int64(output_n_tile) * Int64(tile_n)
                )
            self._run_gemm(
                tile_n, self.tier0_code, self.stages_t0,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_f32, g_base + rs_idx * srow_b, output_n_tile,
                a_tensor_base, b_base, b_tile, b_k16,
                k_slabs, route_lane, valid_rows, smem_base,
                tid, warp_row, w_n, lane, b_l2_policy,
                wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
            )
            return

        if is_t0:
            t_u32_0 = FITQ2_TILE_U32[self.tier0_code]
            b_base_0 = get_ptr_as_int64(t0_w2, Int64(0))
            g_base_0 = get_ptr_as_int64(t0_w2_global, Int64(0))
            b_k16_0 = Int64(n16 * t_u32_0)
            b_tile_0 = Int64(0)
            rs_idx_0 = Int64(0)
            if is_fc1_rt != Int32(0):
                b_base_0 = get_ptr_as_int64(t0_w13, Int64(0))
                g_base_0 = get_ptr_as_int64(t0_w13_global, Int64(0))
                proj_u32_0 = Int64((self.hidden_size // 16) * half_n16 * t_u32_0)
                b_k16_0 = Int64(half_n16 * t_u32_0)
                b_tile_0 = (
                    Int64(proj) * Int64(tier0_gate_experts) * proj_u32_0
                    + Int64(local_expert) * proj_u32_0
                    + Int64(local_n_tile) * Int64(cta_n_blocks * t_u32_0)
                )
                rs_idx_0 = (
                    Int64(proj) * Int64(tier0_gate_experts) * Int64(self.intermediate_size)
                    + Int64(local_expert) * Int64(self.intermediate_size)
                    + Int64(local_n_tile) * Int64(tile_n)
                )
            else:
                exp_u32_0 = Int64((self.intermediate_size // 16) * n16 * t_u32_0)
                b_tile_0 = (
                    Int64(local_expert) * exp_u32_0
                    + Int64(output_n_tile) * Int64(cta_n_blocks * t_u32_0)
                )
                rs_idx_0 = (
                    Int64(local_expert) * Int64(self.hidden_size)
                    + Int64(output_n_tile) * Int64(tile_n)
                )
            unit_0 = (
                ld_global_nc_f32(g_base_0 - Int64(4))
                if cutlass.const_expr(self.t0_fitq_q)
                else Float32(self.t0_fitq_unit)
            )
            self._run_gemm(
                tile_n, self.tier0_code, self.stages_t0,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_0, g_base_0 + rs_idx_0 * srow_b, output_n_tile,
                a_tensor_base, b_base_0, b_tile_0, b_k16_0,
                k_slabs, route_lane, valid_rows, smem_base,
                tid, warp_row, w_n, lane, b_l2_policy,
                wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
            )
        else:
            t_u32_1 = FITQ2_TILE_U32[self.tier1_code]
            b_base_1 = get_ptr_as_int64(t1_w2, Int64(0))
            g_base_1 = get_ptr_as_int64(t1_w2_global, Int64(0))
            b_k16_1 = Int64(n16 * t_u32_1)
            b_tile_1 = Int64(0)
            rs_idx_1 = Int64(0)
            if is_fc1_rt != Int32(0):
                b_base_1 = get_ptr_as_int64(t1_w13, Int64(0))
                g_base_1 = get_ptr_as_int64(t1_w13_global, Int64(0))
                proj_u32_1 = Int64((self.hidden_size // 16) * half_n16 * t_u32_1)
                b_k16_1 = Int64(half_n16 * t_u32_1)
                b_tile_1 = (
                    Int64(proj) * Int64(tier1_gate_experts) * proj_u32_1
                    + Int64(local_expert) * proj_u32_1
                    + Int64(local_n_tile) * Int64(cta_n_blocks * t_u32_1)
                )
                rs_idx_1 = (
                    Int64(proj) * Int64(tier1_gate_experts) * Int64(self.intermediate_size)
                    + Int64(local_expert) * Int64(self.intermediate_size)
                    + Int64(local_n_tile) * Int64(tile_n)
                )
            else:
                exp_u32_1 = Int64((self.intermediate_size // 16) * n16 * t_u32_1)
                b_tile_1 = (
                    Int64(local_expert) * exp_u32_1
                    + Int64(output_n_tile) * Int64(cta_n_blocks * t_u32_1)
                )
                rs_idx_1 = (
                    Int64(local_expert) * Int64(self.hidden_size)
                    + Int64(output_n_tile) * Int64(tile_n)
                )
            unit_1 = (
                ld_global_nc_f32(g_base_1 - Int64(4))
                if cutlass.const_expr(self.t1_fitq_q)
                else Float32(self.t1_fitq_unit)
            )
            self._run_gemm(
                tile_n, self.tier1_code, self.stages_t1,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_1, g_base_1 + rs_idx_1 * srow_b, output_n_tile,
                a_tensor_base, b_base_1, b_tile_1, b_k16_1,
                k_slabs, route_lane, valid_rows, smem_base,
                tid, warp_row, w_n, lane, b_l2_policy,
                wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
            )

    @cute.jit
    def _dispatch_fc2_grouped_gemm(
        self,
        tile_n: cutlass.Constexpr[int],
        is_t0: cutlass.Boolean,
        local_expert: Int32,
        nt_base: Int32,
        a_tensor_base: Int64,
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        t0_w2: cute.Tensor,
        t0_w2_global: cute.Tensor,
        t1_w2: cute.Tensor,
        t1_w2_global: cute.Tensor,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        cta_n_blocks = tile_n // 16
        n16 = self.hidden_size // 16
        srow_b = Int64(self.fitq_srow_bytes)
        if cutlass.const_expr(self.is_flat):
            t_u32 = FITQ2_TILE_U32[self.tier0_code]
            b_base = get_ptr_as_int64(t0_w2, Int64(0)) if is_t0 else get_ptr_as_int64(t1_w2, Int64(0))
            g_base = get_ptr_as_int64(t0_w2_global, Int64(0)) if is_t0 else get_ptr_as_int64(t1_w2_global, Int64(0))
            unit_f32 = (
                ld_global_nc_f32(g_base - Int64(4))
                if cutlass.const_expr(self.t0_fitq_q)
                else Float32(self.t0_fitq_unit)
            )
            exp_u32 = Int64((self.intermediate_size // 16) * n16 * t_u32)
            b_tile = Int64(local_expert) * exp_u32 + Int64(nt_base) * Int64(cta_n_blocks * t_u32)
            rs_idx = Int64(local_expert) * Int64(self.hidden_size) + Int64(nt_base) * Int64(tile_n)
            self._run_gemm_fc2_grouped(
                tile_n, self.tier0_code, self.stages_t0,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_f32, g_base + rs_idx * srow_b, nt_base,
                a_tensor_base, b_base, b_tile, Int64(n16 * t_u32),
                route_lane, valid_rows, smem_base,
                tid, warp_row, w_n, lane, b_l2_policy,
                wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
            )
            return

        if is_t0:
            t_u32_0 = FITQ2_TILE_U32[self.tier0_code]
            b_base_0 = get_ptr_as_int64(t0_w2, Int64(0))
            g_base_0 = get_ptr_as_int64(t0_w2_global, Int64(0))
            exp_u32_0 = Int64((self.intermediate_size // 16) * n16 * t_u32_0)
            b_tile_0 = Int64(local_expert) * exp_u32_0 + Int64(nt_base) * Int64(cta_n_blocks * t_u32_0)
            rs_idx_0 = Int64(local_expert) * Int64(self.hidden_size) + Int64(nt_base) * Int64(tile_n)
            unit_0 = (
                ld_global_nc_f32(g_base_0 - Int64(4))
                if cutlass.const_expr(self.t0_fitq_q)
                else Float32(self.t0_fitq_unit)
            )
            self._run_gemm_fc2_grouped(
                tile_n, self.tier0_code, self.stages_t0,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_0, g_base_0 + rs_idx_0 * srow_b, nt_base,
                a_tensor_base, b_base_0, b_tile_0, Int64(n16 * t_u32_0),
                route_lane, valid_rows, smem_base,
                tid, warp_row, w_n, lane, b_l2_policy,
                wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
            )
        else:
            t_u32_1 = FITQ2_TILE_U32[self.tier1_code]
            b_base_1 = get_ptr_as_int64(t1_w2, Int64(0))
            g_base_1 = get_ptr_as_int64(t1_w2_global, Int64(0))
            exp_u32_1 = Int64((self.intermediate_size // 16) * n16 * t_u32_1)
            b_tile_1 = Int64(local_expert) * exp_u32_1 + Int64(nt_base) * Int64(cta_n_blocks * t_u32_1)
            rs_idx_1 = Int64(local_expert) * Int64(self.hidden_size) + Int64(nt_base) * Int64(tile_n)
            unit_1 = (
                ld_global_nc_f32(g_base_1 - Int64(4))
                if cutlass.const_expr(self.t1_fitq_q)
                else Float32(self.t1_fitq_unit)
            )
            self._run_gemm_fc2_grouped(
                tile_n, self.tier1_code, self.stages_t1,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_1, g_base_1 + rs_idx_1 * srow_b, nt_base,
                a_tensor_base, b_base_1, b_tile_1, Int64(n16 * t_u32_1),
                route_lane, valid_rows, smem_base,
                tid, warp_row, w_n, lane, b_l2_policy,
                wait_dep, ws_state_addr, dep_mask, dep_val, signal_pdl,
            )

    @cute.kernel
    def persistent_kernel(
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
        fc2_scratch: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        global_to_combined: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        persistent_ctas: cutlass.Int32,
    ):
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
                cute.struct.MemRange[cutlass.Uint32, self.smem_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        ws_base = get_ptr_as_int64(workspace, Int64(0))
        scratch_base = get_ptr_as_int64(fc2_scratch, Int64(0))
        ws_state_base = scratch_base + Int64(self.ws_state_off)
        bm_meta_base = scratch_base + Int64(self.bm16_meta_off)
        bm_routes_base = scratch_base + Int64(self.bm16_routes_off)
        total_experts = tier0_num_experts + tier1_num_experts
        live_routes = active_m * Int32(self.top_k)

        # Phase -1: Deadlock-free inline route pack by whoever arrives first.
        if tid == Int32(0):
            claim = _atomic_add_relaxed_gpu_i32(
                ws_base + Int64(_WS_ROUTE_CLAIM * 4), Int32(1)
            )
            st_shared_i32(smem_base + Int32(self.ctrl_off + 16), (claim == Int32(0)).to(Int32))
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
            self._inline_route_pack(
                raw_topk_ids, global_to_combined, bm_routes_base,
                bm_meta_base, ws_state_base, ws_base, smem_base, tid, warp_id, lane,
                live_routes, route_num_experts, total_experts,
            )
        if tid == Int32(0):
            rdy = _ld_global_acquire_gpu_i32(ws_base + Int64(_WS_ROUTE_READY * 4))
            while rdy == Int32(0):
                _nanosleep(Int32(8))
                rdy = _ld_global_acquire_gpu_i32(ws_base + Int64(_WS_ROUTE_READY * 4))
            st_shared_i32(smem_base + Int32(self.ctrl_off + 20), rdy)
            st_shared_v4_u32(
                smem_base + Int32(self.zero16_off),
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
            )
        cute.arch.sync_threads()
        actual_blocks = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 20)) - Int32(1)
        pdl_signaled = Int32(0)

        if actual_blocks > Int32(0):
            fc1_half_tiles = self.intermediate_size // self.fc1_tile_n
            fc1_n_tiles = 2 * fc1_half_tiles
            fc2_n_tiles = self.hidden_size // self.fc2_tile_n
            rot_nblk = self.hidden_size // 128

            eff_rot_splits = Int32(self.rot_splits)
            if eff_rot_splits > Int32(rot_nblk):
                eff_rot_splits = Int32(rot_nblk)
            if actual_blocks > Int32(48):
                eff_rot_splits = Int32(1)
            elif actual_blocks > Int32(24) and eff_rot_splits > Int32(2):
                eff_rot_splits = Int32(2)
            elif actual_blocks > Int32(12) and eff_rot_splits > Int32(4):
                eff_rot_splits = Int32(4)
            blks_per_chunk = (Int32(rot_nblk) + eff_rot_splits - Int32(1)) // eff_rot_splits
            rot_ready_val = eff_rot_splits * Int32(_ST_ROT_STEP)

            fc1_tasks_per_block = Int32(fc1_n_tiles)
            fc2_tasks_per_block = Int32(fc2_n_tiles // self.fc2_n_group)
            tasks_per_block = eff_rot_splits + fc1_tasks_per_block + fc2_tasks_per_block
            total_moe_tasks = actual_blocks * tasks_per_block

            active_ctas = persistent_ctas
            if total_moe_tasks < active_ctas:
                active_ctas = total_moe_tasks

            if cta < active_ctas:
                b_l2_evict = create_l2_evict_first_policy()
                b_l2_keep = create_l2_evict_unchanged_policy()
                rot_gate_base = get_ptr_as_int64(rotation_gate, Int64(0))
                rot_up_base = get_ptr_as_int64(rotation_up, Int64(0))
                fc1_base = get_ptr_as_int64(fc1, Int64(0))
                act_base = get_ptr_as_int64(activated, Int64(0))
                fc2_base = get_ptr_as_int64(fc2, Int64(0))

                cache = Int32(0)
                running = Int32(1)
                while running != Int32(0):
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        action_d = Int32(_ACT_EXIT)
                        arg0_d = Int32(0)
                        arg1_d = Int32(0)
                        arg2_d = Int32(0)
                        g = _atomic_add_relaxed_gpu_i32(
                            ws_base + Int64(_WS_CURSOR * 4), Int32(1)
                        )
                        if g < total_moe_tasks:
                            b_rot = actual_blocks * eff_rot_splits
                            b_fc1 = actual_blocks * fc1_tasks_per_block
                            if cutlass.const_expr(self.rot_wave_blocks > 0):
                                total_rf = b_rot + b_fc1
                                if g < total_rf:
                                    w_sz = Int32(self.rot_wave_blocks)
                                    rf_per_blk = eff_rot_splits + fc1_tasks_per_block
                                    w_tasks = w_sz * rf_per_blk
                                    w_idx = g // w_tasks
                                    g_in_w = g - w_idx * w_tasks
                                    w_start = w_idx * w_sz
                                    w_blks = actual_blocks - w_start
                                    if w_blks > w_sz:
                                        w_blks = w_sz
                                    w_rot = w_blks * eff_rot_splits
                                    if g_in_w < w_rot:
                                        rb_loc = g_in_w // eff_rot_splits
                                        sub_t = g_in_w - rb_loc * eff_rot_splits
                                        action_d = Int32(_ACT_ROT)
                                        arg0_d = w_start + rb_loc
                                        arg1_d = sub_t
                                    else:
                                        t = g_in_w - w_rot
                                        rb_loc = t // fc1_tasks_per_block
                                        nt_t = t - rb_loc * fc1_tasks_per_block
                                        rb_t = w_start + rb_loc
                                        if (cache & Int32(_SC_TAG_MASK)) != rb_t + Int32(1):
                                            cache = rb_t + Int32(1)
                                        rot_rdy = ((cache & Int32(_SC_ROT_READY)) != Int32(0)).to(Int32)
                                        if rot_rdy == Int32(0):
                                            st_val = _ld_global_acquire_gpu_i32(
                                                ws_state_base + Int64(rb_t) * Int64(4)
                                            )
                                            if (st_val & Int32(_ST_ROT_MASK)) == rot_ready_val:
                                                rot_rdy = Int32(1)
                                                cache = cache | Int32(_SC_ROT_READY)
                                        action_d = Int32(_ACT_FC1)
                                        arg0_d = rb_t
                                        arg1_d = nt_t
                                        arg2_d = rot_rdy
                                else:
                                    t = g - total_rf
                                    rb_t = t // fc2_tasks_per_block
                                    nt_t = t - rb_t * fc2_tasks_per_block
                                    if (cache & Int32(_SC_TAG_MASK)) != rb_t + Int32(1):
                                        cache = rb_t + Int32(1)
                                    act_rdy = ((cache & Int32(_SC_ACT_READY)) != Int32(0)).to(Int32)
                                    if act_rdy == Int32(0):
                                        st_val = _ld_global_acquire_gpu_i32(
                                            ws_state_base + Int64(rb_t) * Int64(4)
                                        )
                                        if (st_val & Int32(_ST_ACT_READY)) != Int32(0):
                                            act_rdy = Int32(1)
                                            cache = cache | Int32(_SC_ACT_READY)
                                    pdl_now = (g + active_ctas >= total_moe_tasks).to(Int32)
                                    action_d = Int32(_ACT_FC2)
                                    arg0_d = rb_t
                                    arg1_d = nt_t
                                    arg2_d = act_rdy | (pdl_now << Int32(1))
                            elif g < b_rot:
                                rb_t = g // eff_rot_splits
                                sub_t = g - rb_t * eff_rot_splits
                                action_d = Int32(_ACT_ROT)
                                arg0_d = rb_t
                                arg1_d = sub_t
                            elif g < b_rot + b_fc1:
                                t = g - b_rot
                                rb_t = t // fc1_tasks_per_block
                                nt_t = t - rb_t * fc1_tasks_per_block
                                if (cache & Int32(_SC_TAG_MASK)) != rb_t + Int32(1):
                                    cache = rb_t + Int32(1)
                                rot_rdy = ((cache & Int32(_SC_ROT_READY)) != Int32(0)).to(Int32)
                                if rot_rdy == Int32(0):
                                    st_val = _ld_global_acquire_gpu_i32(
                                        ws_state_base + Int64(rb_t) * Int64(4)
                                    )
                                    if (st_val & Int32(_ST_ROT_MASK)) == rot_ready_val:
                                        rot_rdy = Int32(1)
                                        cache = cache | Int32(_SC_ROT_READY)
                                action_d = Int32(_ACT_FC1)
                                arg0_d = rb_t
                                arg1_d = nt_t
                                arg2_d = rot_rdy
                            else:
                                t = g - b_rot - b_fc1
                                rb_t = t // fc2_tasks_per_block
                                nt_t = t - rb_t * fc2_tasks_per_block
                                if (cache & Int32(_SC_TAG_MASK)) != rb_t + Int32(1):
                                    cache = rb_t + Int32(1)
                                act_rdy = ((cache & Int32(_SC_ACT_READY)) != Int32(0)).to(Int32)
                                if act_rdy == Int32(0):
                                    st_val = _ld_global_acquire_gpu_i32(
                                        ws_state_base + Int64(rb_t) * Int64(4)
                                    )
                                    if (st_val & Int32(_ST_ACT_READY)) != Int32(0):
                                        act_rdy = Int32(1)
                                        cache = cache | Int32(_SC_ACT_READY)
                                pdl_now = (g + active_ctas >= total_moe_tasks).to(Int32)
                                action_d = Int32(_ACT_FC2)
                                arg0_d = rb_t
                                arg1_d = nt_t
                                arg2_d = act_rdy | (pdl_now << Int32(1))
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 0), action_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 4), arg0_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 8), arg1_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 12), arg2_d)
                    cute.arch.sync_threads()

                    action = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 0))
                    rb = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 4))
                    arg1 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 8))
                    arg2 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 12))

                    if action == Int32(_ACT_EXIT):
                        running = Int32(0)
                    elif action == Int32(_ACT_ROT):
                        meta = _ld_global_i32(bm_meta_base + Int64(rb) * Int64(4))
                        combined_expert = meta & Int32(0xFFFF)
                        valid_rows = (meta >> Int32(16)) & Int32(0xFF)
                        use_ef_rot = ((meta >> Int32(30)) & Int32(1)) ^ Int32(1)

                        route_lane = Int32(0)
                        if lane < valid_rows:
                            route_lane = _ld_global_i32(
                                bm_routes_base
                                + Int64(rb * Int32(self.block_m) + lane) * Int64(4)
                            )
                        tok_lane = route_lane // Int32(self.top_k)

                        blk_start = arg1 * blks_per_chunk
                        blk_end = blk_start + blks_per_chunk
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
                                    get_ptr_as_int64(gate_suh, s_off), b_l2_evict
                                )
                                uw0, uw1 = _ld_global_nc_v2_u32_l2hint(
                                    get_ptr_as_int64(up_suh, s_off), b_l2_evict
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
                                    _had128_quad_pair_branchless(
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
                                Int32(_ST_ROT_STEP),
                            )
                    else:
                        is_fc1_rt = (action == Int32(_ACT_FC1)).to(Int32)
                        meta = _ld_global_i32(bm_meta_base + Int64(rb) * Int64(4))
                        combined_expert = meta & Int32(0xFFFF)
                        valid_rows = (meta >> Int32(16)) & Int32(0xFF)
                        same_next = (meta >> Int32(30)) & Int32(1)
                        b_l2_cur = cutlass.select_(same_next != Int32(0), b_l2_keep, b_l2_evict)

                        route_lane = Int32(0)
                        if lane < valid_rows:
                            route_lane = _ld_global_i32(
                                bm_routes_base
                                + Int64(rb * Int32(self.block_m) + lane) * Int64(4)
                            )

                        output_n_tile = arg1
                        descriptor_row = Int32(2)
                        proj = Int32(0)
                        local_n_tile = output_n_tile
                        if is_fc1_rt != Int32(0):
                            if output_n_tile >= Int32(fc1_half_tiles):
                                descriptor_row = Int32(1)
                                proj = Int32(1)
                                local_n_tile = output_n_tile - Int32(fc1_half_tiles)
                            else:
                                descriptor_row = Int32(0)

                        descriptor = descriptor_map[
                            Int64(descriptor_row) * Int64(total_experts) + Int64(combined_expert)
                        ].to(Int32)

                        if descriptor >= Int32(0):
                            tier = descriptor >> Int32(self.descriptor_bits)
                            local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
                            t0_lim = tier0_fc2_experts
                            t1_lim = tier1_fc2_experts
                            if is_fc1_rt != Int32(0):
                                if proj != Int32(0):
                                    t0_lim = tier0_up_experts
                                    t1_lim = tier1_up_experts
                                else:
                                    t0_lim = tier0_gate_experts
                                    t1_lim = tier1_gate_experts
                            is_t0 = tier == Int32(0) and local_expert < t0_lim
                            is_t1 = tier == Int32(1) and local_expert < t1_lim

                            if is_t0 or is_t1:
                                ws_state_addr = ws_state_base + Int64(rb) * Int64(4)
                                signal_pdl = Int32(0)
                                if is_fc1_rt == Int32(0):
                                    signal_pdl = (
                                        ((arg2 >> Int32(1)) != Int32(0))
                                        and (pdl_signaled == Int32(0))
                                    ).to(Int32)

                                if cutlass.const_expr(self.fc2_n_group > 1):
                                    if is_fc1_rt != Int32(0):
                                        a_t_base = cutlass.select_(
                                            proj != Int32(0), rot_up_base, rot_gate_base
                                        )
                                        self._dispatch_tile_gemm(
                                            self.fc1_tile_n, Int32(1), proj, is_t0,
                                            local_expert, local_n_tile, output_n_tile,
                                            a_t_base, Int32(self.hidden_size * 2),
                                            fc1_base, Int32(2 * self.intermediate_size),
                                            Int32(self.hidden_size // 128),
                                            t0_w13, t0_w2, t0_w13_global, t0_w2_global,
                                            t1_w13, t1_w2, t1_w13_global, t1_w2_global,
                                            tier0_gate_experts, tier1_gate_experts,
                                            route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane, b_l2_cur,
                                            (arg2 == Int32(0)).to(Int32),
                                            ws_state_addr, Int32(_ST_ROT_MASK), rot_ready_val,
                                            Int32(0),
                                        )
                                    else:
                                        self._dispatch_fc2_grouped_gemm(
                                            self.fc2_tile_n, is_t0, local_expert,
                                            output_n_tile * Int32(self.fc2_n_group),
                                            act_base, Int32(self.intermediate_size * 2),
                                            fc2_base, Int32(self.hidden_size),
                                            t0_w2, t0_w2_global, t1_w2, t1_w2_global,
                                            route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane, b_l2_cur,
                                            ((arg2 & Int32(1)) == Int32(0)).to(Int32),
                                            ws_state_addr, Int32(_ST_ACT_READY), Int32(_ST_ACT_READY),
                                            signal_pdl,
                                        )
                                        if signal_pdl != Int32(0):
                                            pdl_signaled = Int32(1)
                                elif cutlass.const_expr(self.fc1_tile_n == self.fc2_tile_n):
                                    a_t_base = act_base
                                    a_str_b = Int32(self.intermediate_size * 2)
                                    c_t_base = fc2_base
                                    c_str_e = Int32(self.hidden_size)
                                    k_sl = Int32(self.intermediate_size // 128)
                                    wait_d = ((arg2 & Int32(1)) == Int32(0)).to(Int32)
                                    dep_m = Int32(_ST_ACT_READY)
                                    dep_v = Int32(_ST_ACT_READY)
                                    pdl_f = signal_pdl
                                    if is_fc1_rt != Int32(0):
                                        a_t_base = cutlass.select_(
                                            proj != Int32(0), rot_up_base, rot_gate_base
                                        )
                                        a_str_b = Int32(self.hidden_size * 2)
                                        c_t_base = fc1_base
                                        c_str_e = Int32(2 * self.intermediate_size)
                                        k_sl = Int32(self.hidden_size // 128)
                                        wait_d = (arg2 == Int32(0)).to(Int32)
                                        dep_m = Int32(_ST_ROT_MASK)
                                        dep_v = rot_ready_val
                                        pdl_f = Int32(0)
                                    self._dispatch_tile_gemm(
                                        self.fc1_tile_n, is_fc1_rt, proj, is_t0,
                                        local_expert, local_n_tile, output_n_tile,
                                        a_t_base, a_str_b, c_t_base, c_str_e, k_sl,
                                        t0_w13, t0_w2, t0_w13_global, t0_w2_global,
                                        t1_w13, t1_w2, t1_w13_global, t1_w2_global,
                                        tier0_gate_experts, tier1_gate_experts,
                                        route_lane, valid_rows, smem_base,
                                        tid, warp_row, w_n, lane, b_l2_cur,
                                        wait_d, ws_state_addr, dep_m, dep_v, pdl_f,
                                    )
                                    if pdl_f != Int32(0):
                                        pdl_signaled = Int32(1)
                                elif is_fc1_rt != Int32(0):
                                    a_t_base = cutlass.select_(
                                        proj != Int32(0), rot_up_base, rot_gate_base
                                    )
                                    self._dispatch_tile_gemm(
                                        self.fc1_tile_n, Int32(1), proj, is_t0,
                                        local_expert, local_n_tile, output_n_tile,
                                        a_t_base, Int32(self.hidden_size * 2),
                                        fc1_base, Int32(2 * self.intermediate_size),
                                        Int32(self.hidden_size // 128),
                                        t0_w13, t0_w2, t0_w13_global, t0_w2_global,
                                        t1_w13, t1_w2, t1_w13_global, t1_w2_global,
                                        tier0_gate_experts, tier1_gate_experts,
                                        route_lane, valid_rows, smem_base,
                                        tid, warp_row, w_n, lane, b_l2_cur,
                                        (arg2 == Int32(0)).to(Int32),
                                        ws_state_addr, Int32(_ST_ROT_MASK), rot_ready_val,
                                        Int32(0),
                                    )
                                else:
                                    self._dispatch_tile_gemm(
                                        self.fc2_tile_n, Int32(0), Int32(0), is_t0,
                                        local_expert, local_n_tile, output_n_tile,
                                        act_base, Int32(self.intermediate_size * 2),
                                        fc2_base, Int32(self.hidden_size),
                                        Int32(self.intermediate_size // 128),
                                        t0_w13, t0_w2, t0_w13_global, t0_w2_global,
                                        t1_w13, t1_w2, t1_w13_global, t1_w2_global,
                                        tier0_gate_experts, tier1_gate_experts,
                                        route_lane, valid_rows, smem_base,
                                        tid, warp_row, w_n, lane, b_l2_cur,
                                        ((arg2 & Int32(1)) == Int32(0)).to(Int32),
                                        ws_state_addr, Int32(_ST_ACT_READY), Int32(_ST_ACT_READY),
                                        signal_pdl,
                                    )
                                    if signal_pdl != Int32(0):
                                        pdl_signaled = Int32(1)

                        if is_fc1_rt != Int32(0):
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                old_st = _atomic_add_acq_rel_gpu_i32(
                                    ws_state_base + Int64(rb) * Int64(4), Int32(1)
                                )
                                is_last = (
                                    (old_st & Int32(_ST_FC1_MASK)) + Int32(1) == fc1_tasks_per_block
                                ).to(Int32)
                                st_shared_i32(smem_base + Int32(self.ctrl_off + 16), is_last)
                            cute.arch.sync_threads()
                            if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
                                self._run_fused_act_block(
                                    fc1_base, rot_gate_base, rot_up_base, act_base,
                                    intermediate_rotations, combined_expert,
                                    route_lane, valid_rows, warp_id, lane,
                                )
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb) * Int64(4),
                                        Int32(_ST_ACT_READY),
                                    )

        if pdl_signaled == Int32(0):
            cute.arch.griddepcontrol_launch_dependents()

        # All persistent CTAs join exit barrier; the unique last CTA resets workspace header.
        cute.arch.sync_threads()
        if tid == Int32(0):
            old_exit = _atomic_add_acq_rel_gpu_i32(
                ws_base + Int64(_WS_EXIT_COUNT * 4), Int32(1)
            )
            st_shared_i32(
                smem_base + Int32(self.ctrl_off + 16),
                (old_exit + Int32(1) == persistent_ctas).to(Int32),
            )
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
            if tid < Int32(_WS_HEADER):
                _st_global_relaxed_gpu_i32(ws_base + Int64(tid) * Int64(4), Int32(0))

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
        t0_e = Int64(tier0_num_experts)
        t1_e = Int64(tier1_num_experts)
        tot_e = t0_e + t1_e
        h16 = Int64(self.hidden_size // 16)
        i16 = Int64(self.intermediate_size // 16)
        u0 = Int64(FITQ2_TILE_U32[self.tier0_code])
        u1 = Int64(FITQ2_TILE_U32[self.tier1_code])

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        rotation_input = flat(rotation_input_ptr, Int64(active_m) * Int64(self.hidden_size))
        gate_suh = flat(gate_suh_ptr, tot_e * Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, tot_e * Int64(self.hidden_size))
        t0_w13 = flat(t0_w13_ptr, (Int64(tier0_gate_experts) + Int64(tier0_up_experts)) * h16 * i16 * u0)
        t0_w2 = flat(t0_w2_ptr, Int64(tier0_fc2_experts) * i16 * h16 * u0)
        t0_w13_global = flat(
            t0_w13_global_ptr,
            (Int64(tier0_gate_experts) + Int64(tier0_up_experts)) * Int64(self.intermediate_size),
        )
        t0_w2_global = flat(t0_w2_global_ptr, Int64(tier0_fc2_experts) * Int64(self.hidden_size))
        t1_w13 = flat(t1_w13_ptr, (Int64(tier1_gate_experts) + Int64(tier1_up_experts)) * h16 * i16 * u1)
        t1_w2 = flat(t1_w2_ptr, Int64(tier1_fc2_experts) * i16 * h16 * u1)
        t1_w13_global = flat(
            t1_w13_global_ptr,
            (Int64(tier1_gate_experts) + Int64(tier1_up_experts)) * Int64(self.intermediate_size),
        )
        t1_w2_global = flat(t1_w2_global_ptr, Int64(tier1_fc2_experts) * Int64(self.hidden_size))
        intermediate_rotations = flat(
            intermediate_rotations_ptr, tot_e * Int64(3 * self.intermediate_size)
        )
        descriptor_map = flat(descriptor_map_ptr, Int64(3) * tot_e)
        global_to_combined = flat(global_to_combined_ptr, Int64(route_num_experts))

        runtime_sms = grid_x // Int32(self.blocks_per_sm)
        if runtime_sms < Int32(1):
            runtime_sms = Int32(1)
        persistent_ctas = runtime_sms * Int32(self.persistent_ctas_per_sm)

        self.persistent_kernel(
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
            fc2_scratch,
            intermediate_rotations,
            workspace,
            raw_topk_ids,
            descriptor_map,
            global_to_combined,
            tier0_num_experts,
            tier1_num_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            route_num_experts,
            active_m,
            persistent_ctas,
        ).launch(
            grid=(persistent_ctas, 1, 1),
            block=[128, 1, 1],
            min_blocks_per_mp=self.persistent_ctas_per_sm,
            use_pdl=True,
            stream=stream,
        )
