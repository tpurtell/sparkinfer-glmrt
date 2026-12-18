"""SM120 (RTX PRO 6000 / RTX 5090) FITQ SyAv (t2/t3) warp-specialized / cooperative INT8 (A8) routed-MoE kernel.

Extends ``FitqMixedTrellisWSA8Kernel`` strictly for FITQ SyAv (2-bit/3-bit) tiers on SM120
so all existing ``t4``/``t6``/MCG/MUL1 and SM121 WS A8 cubins remain 100% byte-identical.

Key SM120 optimizations:
1. 4-way interleaved SyAv INT8 weight decode (``fitq_syav_windows_to_s8x4x2_pair``) with
   branchless K3 third-word LDS.
2. ``mb``-pipelined IMMA-overlapped 4-wide ``_a8_rescale_x4`` at ``ks == 3`` (zero
   Tensor Core bubble, ``reg <= 168, stack == 0, local == 0``).
3. Zero-bank-conflict FP16 gate SMEM (``+64 B`` row stride, replacing 10-bit ``s10``
   pack/unpack) with automatic 8-row ``up_tmp`` staging when pipeline stages are preserved.
4. 3-CTA/SM (12-compute-warp/SM) ``1M x 4N`` cooperative-A8 FC2 (``coop_fc2_a8_kernel``
   in ``fitq_sm120_a8_coop.py``) for ``size_m >= 1024, block == 64`` (with ping-pong 8-row
   direct-reduce WS fallback for ``size_m < 1024`` or narrow SMEM).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, dsl_user_op

from b12x._lib.intrinsics import (
    f16x2_to_f32x2,
    get_ptr_as_int64,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_f16x2,
    st_shared_i32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.gemm.trellis_linear._fitq import (
    fitq_lane_decode_consts,
    fitq_lane_words,
    fitq_native_s8,
    fitq_split_to_s8x4x2_hoisted,
    fitq_q_lane_consts,
    fitq_q_lane_words,
    fitq_q_to_s8x4x2,
    fitq_syav_lane_keys,
    fitq_syav_lane_layout,
    fitq_syav_windows,
    fitq_syav_windows_to_s8x4x2_pair,
)
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)

from .fitq_sm120_a8_coop import CoopSM120SyAvA8Mixin, compute_coop_fc2_a8_layout
from .fitq_ws_a8 import (
    _FITQ_TILE_HEADER_WORDS,
    _RAW_RING_BYTES,
    _RS_H128,
    FITQ_WS_A8_SYAV_ZERO_POINT,
    FitqMixedTrellisWSA8Kernel,
    _asm,
    _f32_as_u32,
    _f32_to_s32_rni,
    _f32_to_s64_rni,
    _fabs_f32,
    _fast_sigmoid_f32,
    _had128_quad_unscaled_branchless,
    _red_add_s32,
    _red_add_s64,
    _s32_bits_to_f32_rn,
    _st_global_s32,
    _st_release_gpu_u32,
    _tok_exp_to_int_scales,
    _warp_all_i32,
    normalize_fitq_ws_a8_tile_n,
)
from .kernel import _had_bfly_quad_fma, _lane_bit_sign_f32
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _CLAIM_SLOTS,
    _MAX_BC_STAGES,
    _TILE_STAGES,
    _atom_add_acq_rel_gpu,
    _consumer_bar_sync,
    _consumer_bar_sync_128,
    _fence_proxy_async_shared_cta,
    _mbar_arrive,
    _mbar_wait,
)
from .ws_a8 import (
    A8_MAGIC_BITS,
    imma_m16n8k32_s8,
    st_shared_v2_u32_a8,
)

# Optional ablation overrides for matched SM120 A/B benchmarking.
_SM120_SYAV_A8_OVERRIDE: ContextVar[dict[str, Any] | None] = ContextVar(
    "b12x_sm120_syav_a8_override", default=None
)


@contextmanager
def sm120_syav_a8_override(cfg: dict[str, Any] | None) -> Iterator[None]:
    tok = _SM120_SYAV_A8_OVERRIDE.set(dict(cfg) if cfg is not None else None)
    try:
        yield
    finally:
        _SM120_SYAV_A8_OVERRIDE.reset(tok)


@dsl_user_op
def _store_mma_rows(addr: Int32, w0, w1, w2, w3, *, loc=None, ip=None):
    """Store four packed MMA fragments to an 8x32 FP16 slab."""
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1,$2,$3,$4};",
        "r,r,r,r,r",
        side_effects=True, loc=loc, ip=ip,
    )


@dsl_user_op
def _a8_rescale_x4(
    f0: Float32,
    f1: Float32,
    f2: Float32,
    f3: Float32,
    i0: Uint32,
    i1: Uint32,
    i2: Uint32,
    i3: Uint32,
    s0: Float32,
    s1: Float32,
    *,
    loc=None,
    ip=None,
):
    """4-wide interleaved ``facc + (float(iacc) - 12582912) * s`` (zero RAW stall)."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            Float32(f0).ir_value(loc=loc, ip=ip),
            Float32(f1).ir_value(loc=loc, ip=ip),
            Float32(f2).ir_value(loc=loc, ip=ip),
            Float32(f3).ir_value(loc=loc, ip=ip),
            Uint32(i0).ir_value(loc=loc, ip=ip),
            Uint32(i1).ir_value(loc=loc, ip=ip),
            Uint32(i2).ir_value(loc=loc, ip=ip),
            Uint32(i3).ir_value(loc=loc, ip=ip),
            Float32(s0).ir_value(loc=loc, ip=ip),
            Float32(s1).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .f32 t0, t1, t2, t3;\n"
        "mov.b32 t0, $8; mov.b32 t1, $9; mov.b32 t2, $10; mov.b32 t3, $11;\n"
        "sub.rn.f32 t0, t0, 0f4B400000;\n"
        "sub.rn.f32 t1, t1, 0f4B400000;\n"
        "sub.rn.f32 t2, t2, 0f4B400000;\n"
        "sub.rn.f32 t3, t3, 0f4B400000;\n"
        "fma.rn.f32 $0, t0, $12, $4;\n"
        "fma.rn.f32 $1, t1, $12, $5;\n"
        "fma.rn.f32 $2, t2, $13, $6;\n"
        "fma.rn.f32 $3, t3, $13, $7; }",
        "=f,=f,=f,=f,f,f,f,f,r,r,r,r,f,f",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def _had128_quad_pair_unscaled_branchless(
    a0: Float32, a1: Float32, a2: Float32, a3: Float32,
    b0: Float32, b1: Float32, b2: Float32, b3: Float32,
    sg0: Float32, sg1: Float32, sg2: Float32, sg3: Float32, sg4: Float32,
):
    """Interleaved 2-row unnormalized H128 across one warp (exact match to single-row)."""
    as0 = a0 + a1
    ad0 = a0 - a1
    as1 = a2 + a3
    ad1 = a2 - a3
    bs0 = b0 + b1
    bd0 = b0 - b1
    bs1 = b2 + b3
    bd1 = b2 - b3
    ha0 = as0 + as1
    ha1 = ad0 + ad1
    ha2 = as0 - as1
    ha3 = ad0 - ad1
    hb0 = bs0 + bs1
    hb1 = bd0 + bd1
    hb2 = bs0 - bs1
    hb3 = bd0 - bd1
    sgs = (sg0, sg1, sg2, sg3, sg4)
    for i in cutlass.range_constexpr(5):
        st = 1 << i
        pa0 = cute.arch.shuffle_sync_bfly(ha0, offset=st)
        pa1 = cute.arch.shuffle_sync_bfly(ha1, offset=st)
        pa2 = cute.arch.shuffle_sync_bfly(ha2, offset=st)
        pa3 = cute.arch.shuffle_sync_bfly(ha3, offset=st)
        pb0 = cute.arch.shuffle_sync_bfly(hb0, offset=st)
        pb1 = cute.arch.shuffle_sync_bfly(hb1, offset=st)
        pb2 = cute.arch.shuffle_sync_bfly(hb2, offset=st)
        pb3 = cute.arch.shuffle_sync_bfly(hb3, offset=st)
        ha0, ha1, ha2, ha3 = _had_bfly_quad_fma(ha0, ha1, ha2, ha3, pa0, pa1, pa2, pa3, sgs[i])
        hb0, hb1, hb2, hb3 = _had_bfly_quad_fma(hb0, hb1, hb2, hb3, pb0, pb1, pb2, pb3, sgs[i])
    return ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3


class FitqMixedTrellisSM120SyAvWSA8Kernel(CoopSM120SyAvA8Mixin, FitqMixedTrellisWSA8Kernel):
    """SM120 FITQ SyAv (t2/t3) warp-specialized / 3-CTA-cooperative INT8 (A8) routed-MoE kernel."""

    SM120_SYAV_WS_A8_VERSION = 29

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
        route_num_experts: int | None = None,
    ):
        ovr = _SM120_SYAV_A8_OVERRIDE.get() or {}
        hidden = int(driver.hidden_size)
        inter = int(driver.intermediate_size)
        block = int(driver.moe_block_size)
        eff_ws_tile_n = ovr.get("ws_tile_n", ws_tile_n)
        raw_tile_fc1, raw_tile_fc2 = (
            (int(driver.fc1.tile_n), int(driver.fc2.tile_n))
            if eff_ws_tile_n is None
            else (int(eff_ws_tile_n[0]), int(eff_ws_tile_n[1]))
        )
        tile_fc1, tile_fc2 = normalize_fitq_ws_a8_tile_n(
            hidden_size=hidden,
            intermediate_size=inter,
            fc1_tile_n=raw_tile_fc1,
            fc2_tile_n=raw_tile_fc2,
        )

        # Static compile-time SM120 SyAv A8 recipe (no live request dimensions).
        eff_dynamic = bool(ovr.get("dynamic_tiles", bool(dynamic_tiles) or int(driver.size_m) >= 512))
        eff_prerotate = prerotate
        if "prerotate" in ovr and prerotate is None:
            eff_prerotate = ovr["prerotate"]
        eff_in_kern = ovr.get("fc2_in_kernel_finalize", fc2_in_kernel_finalize)
        eff_nt_group = ovr.get("fc2_nt_group", fc2_nt_group)
        eff_ring_slots = ovr.get("fc2_ring_slots", fc2_ring_slots)

        is_gated = bool(driver.activation_is_gated)
        self.ws_fp16_gate = bool(ovr.get("fp16_gate", True if not is_gated else (block >= 64)))
        self.ws_fc2_pingpong_ep8 = bool(ovr.get("fc2_pingpong_ep8", block >= 64))
        self.ws_coop_fc2 = bool(ovr.get("coop_fc2", int(driver.size_m) >= 1024))
        req_up_rows = int(ovr.get("fc1_up_rows", 0))

        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            max_shared_mem=max_shared_mem,
            descriptor_bits=descriptor_bits,
            ws_tile_n=eff_ws_tile_n,
            dynamic_tiles=eff_dynamic,
            prerotate=eff_prerotate,
            full_rotation_output_dtype=full_rotation_output_dtype,
            broadcast_svh=broadcast_svh,
            accum_bits=accum_bits,
            fc2_nt_group=eff_nt_group,
            fc2_ring_slots=eff_ring_slots,
            fc2_in_kernel_finalize=eff_in_kern,
            fc2_ep_rows=fc2_ep_rows,
            route_num_experts=route_num_experts,
        )
        if self.ws_native or self.ws_flat_t4:
            self.ws_coop_fc2 = False
        elif not self.ws_has_syav:
            raise ValueError("FitqMixedTrellisSM120SyAvWSA8Kernel requires FITQ SyAv (t2/t3) tiers")

        if req_up_rows <= 0:
            self.ws_fc1_up_rows = 4
            auto_up_rows = tile_fc1 == 256
        else:
            self.ws_fc1_up_rows = 8 if (req_up_rows >= 8 and tile_fc1 == 256) else 4
            auto_up_rows = False

        self.ws_gate_row_bytes = tile_fc1 * 2 + 64
        self.ws_fc2_ep_rows_eff = (
            8 if (self.ws_fc2_pingpong_ep8 and tile_fc2 in (128, 256)) else self.ws_fc2_ep_rows
        )
        self.ws_fc2_ep_bufs = 2 if (self.ws_fc2_pingpong_ep8 and tile_fc2 in (128, 256)) else 1

        def _build_sm120_layout(
            tile_n: int,
            *,
            gate_hi_bytes: int = 0,
            raw_ring_bytes: int = 0,
            fc2_meta_bytes: int = 0,
            want_a: tuple[int, ...] = (3, 2),
        ):
            bc_slot = 4 * (tile_n // 16) * 4 * max(self.ws_tile_words)
            fixed = (
                gate_hi_bytes
                + raw_ring_bytes
                + fc2_meta_bytes
                + _TILE_STAGES * (self.ws_tile_slot + 2 * _BARRIER_BYTES)
                + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
                + 16
            )
            budget = int(max_shared_mem) - 1024 - fixed
            chosen_a, chosen_bc = 0, 0
            for cand_a in want_a:
                rest = budget - cand_a * (self.ws_a_slot_bytes + 2 * _BARRIER_BYTES)
                cand_bc = (
                    min(_MAX_BC_STAGES, rest // (bc_slot + 2 * _BARRIER_BYTES))
                    if rest > 0
                    else 0
                )
                if cand_bc >= 4 or (cand_a == want_a[-1] and cand_bc >= 2):
                    chosen_a, chosen_bc = cand_a, cand_bc
                    break
            if chosen_bc < 2:
                return None
            a_off = 0
            bc_off = a_off + chosen_a * self.ws_a_slot_bytes
            raw_off = bc_off + chosen_bc * bc_slot
            gate_hi_off = raw_off + raw_ring_bytes
            gate_lo_off = gate_hi_off + gate_hi_bytes
            gate_sc_off = gate_lo_off
            fc2_meta_off = gate_sc_off
            tile_off = fc2_meta_off + fc2_meta_bytes
            bar_a_full = tile_off + _TILE_STAGES * self.ws_tile_slot
            bar_a_empty = bar_a_full + chosen_a * _BARRIER_BYTES
            bar_bc_full = bar_a_empty + chosen_a * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + chosen_bc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + chosen_bc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _TILE_STAGES * _BARRIER_BYTES
            claim_off = bar_t_empty + _TILE_STAGES * _BARRIER_BYTES
            cons_flag_off = claim_off + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            smem_bytes = cons_flag_off + 16
            check_mbarriers_clear_of_data(
                "SM120 FITQ SyAv WS A8",
                [("all", bar_a_full, claim_off)],
                [("rings + staging + tiles", 0, bar_a_full), ("claim + flags", claim_off, smem_bytes)],
                total=smem_bytes,
            )
            return {
                "a_slot": self.ws_a_slot_bytes,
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

        raw_ring_b = 0 if self.ws_prerotate_a8 else _RAW_RING_BYTES
        want_a_fc1 = (3, 2) if self.ws_prerotate_a8 else (2,)

        gate_bytes = (block * self.ws_gate_row_bytes) if is_gated else 0
        if self.ws_fp16_gate:
            lay_fc1 = _build_sm120_layout(
                tile_fc1,
                gate_hi_bytes=gate_bytes,
                raw_ring_bytes=raw_ring_b,
                fc2_meta_bytes=self.ws_fc1_up_rows * self.ws_gate_row_bytes,
                want_a=want_a_fc1,
            )
            if lay_fc1 is not None and auto_up_rows:
                lay_u8 = _build_sm120_layout(
                    tile_fc1,
                    gate_hi_bytes=gate_bytes,
                    raw_ring_bytes=raw_ring_b,
                    fc2_meta_bytes=8 * self.ws_gate_row_bytes,
                    want_a=want_a_fc1,
                )
                if (
                    lay_u8 is not None
                    and lay_u8["a_stages"] == lay_fc1["a_stages"]
                    and lay_u8["bc_stages"] == lay_fc1["bc_stages"]
                ):
                    self.ws_fc1_up_rows = 8
                    lay_fc1 = lay_u8
            if lay_fc1 is None:
                # Graceful fallback to parent compact s10 layout on narrow SMEM.
                self.ws_fp16_gate = False
                self.ws_fc1_up_rows = 4
            else:
                self._layout_fc1 = lay_fc1

        if self.ws_fc2_pingpong_ep8 and tile_fc2 in (128, 256):
            lay_fc2 = _build_sm120_layout(
                tile_fc2,
                fc2_meta_bytes=self.ws_fc2_ep_bufs * self.ws_fc2_ep_rows_eff * self.ws_fc2_ep_row_bytes,
                want_a=(3, 2),
            )
            if lay_fc2 is None:
                self.ws_fc2_pingpong_ep8 = False
                self.ws_fc2_ep_rows_eff = self.ws_fc2_ep_rows
                self.ws_fc2_ep_bufs = 1
            else:
                self._layout_fc2 = lay_fc2

        # 3-CTA/SM cooperative-A8 FC2 requires block=64, hidden%128==0, external finalize, single slice.
        if (
            self.ws_coop_fc2
            and not self.ws_fc2_in_kernel_finalize
            and self.ws_fc2_n_slices == 1
            and block == 64
            and hidden % 128 == 0
        ):
            self._coop_fc2_layout = compute_coop_fc2_a8_layout(
                block_m=block,
                tile_n=128,
                max_bits=self.ws_max_bits,
                max_shared_mem=int(max_shared_mem),
            )
            if self._coop_fc2_layout is None:
                self.ws_coop_fc2 = False
        else:
            self.ws_coop_fc2 = False
            self._coop_fc2_layout = None

        self.ws_store_matrix = self.ws_gather_routes and self.ws_fc1_up_rows == 8 and is_gated
        self._ws_set_phase(True)
        fc1_smem = (
            self._m128_fc1_layout["smem_bytes"]
            if self.ws_m128_fc1
            else self._layout_fc1["smem_bytes"]
        )
        fc2_smem = (
            self._m128_fc2_layout["smem_bytes"]
            if self.ws_m128_fc2
            else (
                self._coop_fc2_layout["smem_bytes"]
                if self.ws_coop_fc2
                else self._layout_fc2["smem_bytes"]
            )
        )
        max_smem = max(fc1_smem, fc2_smem)
        if max_smem > int(max_shared_mem):
            raise ValueError("FitqMixedTrellisSM120SyAvWSA8Kernel SMEM exceeds device limit")
        self._ws_max_smem_bytes = max_smem
        self._ws_max_shared_words = (max_smem + 3) // 4
        self.ws_smem_bytes = max_smem
        self.shared_words = self._ws_max_shared_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "fitq_sm120_syav_ws_a8",
                self.SM120_SYAV_WS_A8_VERSION,
                self.ws_fp16_gate,
                self.ws_fc2_pingpong_ep8,
                self.ws_coop_fc2,
                self.ws_fc1_up_rows,
            ),
        )

    # ------------------------------------------------------------------
    # Host entry: preserves exact FitqMixedTrellisWSA8Kernel AOT ABI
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
        accum_shift: cutlass.Int32,
    ):
        tier0_experts = Int64(tier0_num_experts)
        tier1_experts = Int64(tier1_num_experts)
        tier0_fc2 = Int64(tier0_fc2_experts)
        tier1_fc2 = Int64(tier1_fc2_experts)
        tier0_gate = Int64(tier0_gate_experts)
        tier1_gate = Int64(tier1_gate_experts)
        total_experts = tier0_experts + tier1_experts
        h16 = Int64(self.hidden_size // 16)
        fc1_n16 = Int64(self.driver.fc1_cols // 16)
        i16 = Int64(self.intermediate_size // 16)
        b0 = Int64(self.ws_tile_words[0])
        b1 = Int64(self.ws_tile_words[1])
        fc1_cols = Int64(self.driver.fc1_cols)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        tier0_fc1_e = (
            tier0_gate
            if cutlass.const_expr(self.driver.activation_is_gated)
            else Int64(tier0_up_experts)
        )
        tier1_fc1_e = (
            tier1_gate
            if cutlass.const_expr(self.driver.activation_is_gated)
            else Int64(tier1_up_experts)
        )
        t0_w13 = flat(t0_w13_ptr, tier0_fc1_e * h16 * fc1_n16 * b0)
        t1_w13 = flat(t1_w13_ptr, tier1_fc1_e * h16 * fc1_n16 * b1)
        t0_w2 = flat(t0_w2_ptr, tier0_fc2 * i16 * h16 * b0)
        t1_w2 = flat(t1_w2_ptr, tier1_fc2 * i16 * h16 * b1)
        t0_w13_global = flat(t0_w13_global_ptr, tier0_fc1_e * fc1_cols)
        t1_w13_global = flat(t1_w13_global_ptr, tier1_fc1_e * fc1_cols)
        t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2 * Int64(self.hidden_size))
        t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2 * Int64(self.hidden_size))
        descriptor_map = flat(descriptor_map_ptr, Int64(3) * total_experts)
        rot_mult = 3 if self.driver.activation_is_gated else 2
        intermediate_rotations = flat(
            intermediate_rotations_ptr, total_experts * Int64(rot_mult * self.intermediate_size)
        )
        suh_rows = Int64(1) if cutlass.const_expr(self.broadcast_suh) else total_experts
        gate_suh = flat(gate_suh_ptr, suh_rows * Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, suh_rows * Int64(self.hidden_size))
        svh_rows = Int64(1) if cutlass.const_expr(self.broadcast_svh) else total_experts
        down_svh = flat(down_svh_ptr, svh_rows * Int64(self.hidden_size))
        output_out = flat(output_ptr, active_m.to(Int64) * Int64(self.hidden_size))
        topk_weights = flat(topk_weights_ptr, active_m.to(Int64) * Int64(self.top_k))
        rotation_input = flat(rotation_input_ptr, active_m.to(Int64) * Int64(self.hidden_size))

        fc1_a_src = rotation_input
        fc1_meta_src = fc1
        if cutlass.const_expr(self.ws_prerotate_a8):
            global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(Int64))
            if cutlass.const_expr(self.broadcast_suh):
                self.ws_token_prerotate_a8_kernel(
                    rotation_input,
                    rotation_gate,
                    fc1,
                    gate_suh,
                    up_suh,
                    active_m,
                ).launch(
                    grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                    block=[256, 1, 1],
                    stream=stream,
                )
            else:
                self.ws_route_prerotate_a8_kernel(
                    rotation_input,
                    rotation_gate,
                    fc1,
                    gate_suh,
                    up_suh,
                    raw_topk_ids,
                    global_to_combined,
                    route_num_experts,
                    tier0_num_experts + tier1_num_experts,
                    active_m,
                ).launch(
                    grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                    block=[256, 1, 1],
                    stream=stream,
                )
            fc1_a_src = rotation_gate

        # Separate-finalize flat Q uses the otherwise unused FC2 scratch
        # pointer for the two counters. Scale and accumulator addresses
        # always use the unshifted workspace.
        claims = workspace
        if cutlass.const_expr(self.ws_side_claim != 0):
            claims = fc2_scratch
        workspace = self._ws_launch_args(workspace, claims)
        self._ws_set_phase(True)
        if cutlass.const_expr(self.ws_m128_fc1):
            fc1_lay = self._m128_fc1_layout
            self.m128_fc1_act_a8_kernel(
                fc1_a_src,
                fc1_meta_src,
                t0_w13,
                t1_w13,
                t0_w13_global,
                t1_w13_global,
                activated,
                intermediate_rotations,
                topk_weights,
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
                workspace,
            ).launch(
                grid=(grid_x * Int32(fc1_lay["ctas_per_sm"]), 1, 1),
                block=[fc1_lay["threads"], 1, 1],
                min_blocks_per_mp=fc1_lay["ctas_per_sm"],
                stream=stream,
            )
        else:
            self.ws_fc1_act_a8_kernel(
                fc1_a_src,
                fc1_meta_src,
                t0_w13,
                t1_w13,
                t0_w13_global,
                t1_w13_global,
                activated,
                intermediate_rotations,
                topk_weights,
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

        if cutlass.const_expr(self.ws_m128_fc2):
            self._ws_set_phase(False)
            fc2_lay = self._m128_fc2_layout
            self.m128_fc2_a8_kernel(
                activated,
                t0_w2,
                t1_w2,
                t0_w2_global,
                t1_w2_global,
                down_svh,
                topk_weights,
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
                accum_shift,
            ).launch(
                grid=(grid_x * Int32(fc2_lay["ctas_per_sm"]), 1, 1),
                block=[fc2_lay["threads"], 1, 1],
                min_blocks_per_mp=fc2_lay["ctas_per_sm"],
                stream=stream,
            )
        elif cutlass.const_expr(self.ws_coop_fc2):
            fc2_lay = self._coop_fc2_layout
            self.coop_fc2_a8_kernel(
                activated,
                t0_w2,
                t1_w2,
                t0_w2_global,
                t1_w2_global,
                down_svh,
                topk_weights,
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
                accum_shift,
            ).launch(
                grid=(grid_x * Int32(fc2_lay["ctas_per_sm"]), 1, 1),
                block=[fc2_lay["threads"], 1, 1],
                min_blocks_per_mp=fc2_lay["ctas_per_sm"],
                stream=stream,
            )
        else:
            self._ws_set_phase(False)
            self.ws_fc2_a8_kernel(
                activated,
                t0_w2,
                t1_w2,
                t0_w2_global,
                t1_w2_global,
                output_out,
                down_svh,
                topk_weights,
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
                accum_shift,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words

    # ------------------------------------------------------------------
    # Consumer: 4-way interleaved SyAv decode + mb-pipelined rescale
    # ------------------------------------------------------------------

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
            c0 = ld_shared_u32(t0 + w2_b)
        t1 = row_addr1 + t_off
        a1 = ld_shared_u32(t1 + w0_b)
        b1 = ld_shared_u32(t1 + w1_b)
        c1 = b1
        if cutlass.const_expr(cross is not None):
            c1 = ld_shared_u32(t1 + w2_b)
        return a0, b0, c0, a1, b1, c1

    @cute.jit
    def _ws_load_q_pair(self, row_addr0: Int32, row_addr1: Int32, off_p: Int32, off_c: Int32, off_f):
        """The lane's ``(previous coarse, coarse, fine)`` words of one Q tile in each of two K16 rows
        (``off_f`` is None at K = 2: no fine word)."""
        p0 = ld_shared_u32(row_addr0 + off_p)
        c0 = ld_shared_u32(row_addr0 + off_c)
        p1 = ld_shared_u32(row_addr1 + off_p)
        c1 = ld_shared_u32(row_addr1 + off_c)
        f0 = c0
        f1 = c1
        if cutlass.const_expr(off_f is not None):
            f0 = ld_shared_u32(row_addr0 + off_f)
            f1 = ld_shared_u32(row_addr1 + off_f)
        return p0, c0, f0, p1, c1, f1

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
        is_q = self.ws_q or self.ws_flat_t4
        kind = self.ws_codes[tier_idx]
        native = self.ws_native
        wide = self.ws_wide
        tile_bytes = 4 * self.ws_tile_words[tier_idx]
        row_bytes = self.ws_n16 * tile_bytes
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)

        if cutlass.const_expr(native):
            t_off_base = (cw * Int32(2)) * Int32(tile_bytes)
        elif cutlass.const_expr(self.ws_flat_t4):
            wc, wp, wf = fitq_lane_words(lane, kind)
            w0_b, w1_b, w2_b = wp * Int32(4), wc * Int32(4), wf * Int32(4)
            _, k0, k1, k2, k3, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
            t_off_base = (cw * Int32(2)) * Int32(tile_bytes)
        elif cutlass.const_expr(is_q):
            # Q codes: exact INT8 fragments 2q - 2*centre, no zero point (the metadata row sum is unused).
            # w0_b / w1_b / w2_b hold the lane's previous-coarse / coarse / fine word offsets.
            wp, wc, wf = fitq_q_lane_words(lane, kind)
            w0_b = wp * Int32(4)
            w1_b = wc * Int32(4)
            w2_b = None if wf is None else wf * Int32(4)
            cross = None
            mixed = self.ws_bits[0] != self.ws_bits[1]
            qc = fitq_q_lane_consts(lane, kind, lean=mixed and active >= 4)
            t_off_base = (cw * Int32(2)) * Int32(tile_bytes)
        else:
            w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
            w0_b = w0 * Int32(4)
            w1_b = w1 * Int32(4)
            w2_b = w2 * Int32(4)
            k0, k1 = fitq_syav_lane_keys(lane)
            t_off_base = (cw * Int32(2)) * Int32(tile_bytes)

            zr = [cute.make_rmem_tensor((1,), Float32) for _ in range(2 * active)]
            for i in cutlass.range_constexpr(2 * active):
                zr[i][0] = Float32(0.0)
        n_kblocks = k_size // 128

        for _kb_idx in cutlass.range(n_kblocks, unroll=1):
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

            if cutlass.const_expr(native):
                pass
            elif cutlass.const_expr(is_q):
                a0, b0, c0, a1, b1, c1 = self._ws_load_q_pair(
                    bc0 + t_off_base, bc0 + t_off_base + Int32(row_bytes), w0_b, w1_b, w2_b
                )
            else:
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

                for jj in cutlass.range_constexpr(2):
                    if cutlass.const_expr(native):
                        off = t_off_base + Int32(jj * tile_bytes)
                        b0_q0, b1_q0 = fitq_native_s8(ra0 + off, lane, kind)
                        b0_q1, b1_q1 = fitq_native_s8(ra1 + off, lane, kind)
                    elif cutlass.const_expr(self.ws_flat_t4):
                        b0_q0, b1_q0 = fitq_split_to_s8x4x2_hoisted(b0, a0, c0, k0, k1, k2, k3, sh0, sh1, fsh, kind)
                        b0_q1, b1_q1 = fitq_split_to_s8x4x2_hoisted(b1, a1, c1, k0, k1, k2, k3, sh0, sh1, fsh, kind)
                    elif cutlass.const_expr(is_q):
                        b0_q0, b1_q0 = fitq_q_to_s8x4x2(a0, b0, c0, qc, kind)
                        b0_q1, b1_q1 = fitq_q_to_s8x4x2(a1, b1, c1, qc, kind)
                    else:
                        x0_0, x1_0 = fitq_syav_windows(a0, b0, c0, o0, o1, cross, kind)
                        x0_1, x1_1 = fitq_syav_windows(a1, b1, c1, o0, o1, cross, kind)
                        b0_q0, b1_q0, b0_q1, b1_q1 = fitq_syav_windows_to_s8x4x2_pair(
                            x0_0, x1_0, x0_1, x1_1, k0, k1
                        )
                    if cutlass.const_expr(jj == 0 and is_q and not native):
                        t_off_1 = t_off_base + Int32(tile_bytes)
                        a0, b0, c0, a1, b1, c1 = self._ws_load_q_pair(
                            ra0 + t_off_1, ra1 + t_off_1, w0_b, w1_b, w2_b
                        )
                    elif cutlass.const_expr(jj == 0 and not native):
                        a0, b0, c0, a1, b1, c1 = self._ws_load_syav_pair(
                            cross, ra0, ra1, t_off_base + Int32(tile_bytes), w0_b, w1_b, w2_b
                        )
                    else:
                        if cutlass.const_expr(ks == 1 and jj == 1):
                            _fence_proxy_async_shared_cta()
                            _mbar_arrive(
                                base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES)
                            )
                            _mbar_wait(
                                base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                                ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                            )
                        if cutlass.const_expr(ks < 3 and not native):
                            nq0 = 2 * (ks + 1)
                            nq1 = nq0 + 1
                            nra0 = (bc0 if cutlass.const_expr(nq0 < 4) else bc1) + Int32(
                                (nq0 % 4) * row_bytes
                            )
                            nra1 = (bc0 if cutlass.const_expr(nq1 < 4) else bc1) + Int32(
                                (nq1 % 4) * row_bytes
                            )
                            if cutlass.const_expr(is_q):
                                a0, b0, c0, a1, b1, c1 = self._ws_load_q_pair(
                                    nra0 + t_off_base, nra1 + t_off_base, w0_b, w1_b, w2_b
                                )
                            else:
                                a0, b0, c0, a1, b1, c1 = self._ws_load_syav_pair(
                                    cross, nra0, nra1, t_off_base, w0_b, w1_b, w2_b
                                )
                    if cutlass.const_expr(ks == 3 and jj == 1):
                        # Pipelined mb-interleaved IMMA + _a8_rescale_x4 (zero s_rows array, STACK=0):
                        # overlaps mb-1 rescales directly with mb final IMMAs on the Tensor Core pipe.
                        meta_base = a_base + Int32(self.ws_a_payload_bytes)
                        prev_s0 = Float32(0.0)
                        prev_s1 = Float32(0.0)
                        for mb in cutlass.range_constexpr(active):
                            r0 = Int32(16 * mb) + (lane >> Int32(2))
                            r1 = r0 + Int32(8)
                            if cutlass.const_expr(is_q and not wide):
                                # Exact signed fragments never consume a row-sum correction.
                                su0 = ld_shared_u32(meta_base + r0 * Int32(8))
                                su1 = ld_shared_u32(meta_base + r1 * Int32(8))
                            else:
                                su0, ru0 = ld_shared_v2_u32(meta_base + r0 * Int32(8))
                                su1, ru1 = ld_shared_v2_u32(meta_base + r1 * Int32(8))
                            if cutlass.const_expr(wide):
                                # Convert biased dot(q - floor(centre)) to the exact
                                # doubled centered dot before the block's FP32 FMA.
                                for c in cutlass.range_constexpr(8):
                                    o = mb * 16 + c
                                    row_sum = ru0 if cutlass.const_expr(c % 4 < 2) else ru1
                                    val = iacc[o][0]
                                    iacc[o][0] = val + val - magic - row_sum
                            for h in cutlass.range_constexpr(2):
                                o = ((mb * 2 + 1) * 2 + h) * 4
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
                                if cutlass.const_expr(wide):
                                    d0, d1 = d0 + d0 - magic - ru0, d1 + d1 - magic - ru0
                                    d2, d3 = d2 + d2 - magic - ru1, d3 + d3 - magic - ru1
                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = (
                                    d0, d1, d2, d3
                                )
                            if cutlass.const_expr(mb > 0):
                                mb_p = mb - 1
                                for jp in cutlass.range_constexpr(2):
                                    for h in cutlass.range_constexpr(2):
                                        op = ((mb_p * 2 + jp) * 2 + h) * 4
                                        (
                                            facc[op][0],
                                            facc[op + 1][0],
                                            facc[op + 2][0],
                                            facc[op + 3][0],
                                        ) = _a8_rescale_x4(
                                            facc[op][0], facc[op + 1][0], facc[op + 2][0], facc[op + 3][0],
                                            iacc[op][0], iacc[op + 1][0], iacc[op + 2][0], iacc[op + 3][0],
                                            prev_s0, prev_s1,
                                        )
                            prev_s0 = u32_as_f32(su0)
                            prev_s1 = u32_as_f32(su1)
                            if cutlass.const_expr(not is_q):
                                zr[2 * mb][0] = zr[2 * mb][0] + _s32_bits_to_f32_rn(ru0) * prev_s0
                                zr[2 * mb + 1][0] = zr[2 * mb + 1][0] + _s32_bits_to_f32_rn(ru1) * prev_s1
                        _fence_proxy_async_shared_cta()
                        _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
                        _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
                        mb_last = active - 1
                        for jp in cutlass.range_constexpr(2):
                            for h in cutlass.range_constexpr(2):
                                op = ((mb_last * 2 + jp) * 2 + h) * 4
                                (
                                    facc[op][0],
                                    facc[op + 1][0],
                                    facc[op + 2][0],
                                    facc[op + 3][0],
                                ) = _a8_rescale_x4(
                                    facc[op][0], facc[op + 1][0], facc[op + 2][0], facc[op + 3][0],
                                    iacc[op][0], iacc[op + 1][0], iacc[op + 2][0], iacc[op + 3][0],
                                    prev_s0, prev_s1,
                                )
                    else:
                        for mb in cutlass.range_constexpr(active):
                            for h in cutlass.range_constexpr(2):
                                o = ((mb * 2 + jj) * 2 + h) * 4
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
                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = (
                                    d0, d1, d2, d3
                                )

            step += Int32(8)
            blk += Int32(1)

        # Fold exact SyAv zero point once per tile (Q codes have none).
        if cutlass.const_expr(not is_q):
            zp = Float32(FITQ_WS_A8_SYAV_ZERO_POINT)
            for mb in cutlass.range_constexpr(active):
                z0 = zr[2 * mb][0] * zp
                z1 = zr[2 * mb + 1][0] * zp
                for jj in cutlass.range_constexpr(2):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + jj) * 2 + h) * 4
                        facc[o][0] = facc[o][0] + z0
                        facc[o + 1][0] = facc[o + 1][0] + z0
                        facc[o + 2][0] = facc[o + 2][0] + z1
                        facc[o + 3][0] = facc[o + 3][0] + z1
        return step, blk

    # ------------------------------------------------------------------
    # Zero-bank-conflict FP16 Gate SMEM + Fused Act -> INT8 (FC1 epilogue)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_quad_pack_f16_sm120_a8(
        self,
        acc,
        fitq_sc_u32,
        scale: Float32,
        mb: cutlass.Constexpr,
        rh: cutlass.Constexpr,
        b0: Int32,
        b1: Int32,
    ):
        w = []
        for jj in cutlass.range_constexpr(2):
            for h in cutlass.range_constexpr(2):
                o = ((mb * 2 + jj) * 2 + h) * 4 + 2 * rh
                rs0, rs1 = f16x2_to_f32x2(fitq_sc_u32[2 * jj + h])
                w.append(
                    Int32(pack_f32x2_to_f16x2(acc[o][0] * (rs0 * scale), acc[o + 1][0] * (rs1 * scale)))
                )
        if cutlass.const_expr(self.ws_store_matrix):
            return Uint32(w[0]), Uint32(w[1]), Uint32(w[2]), Uint32(w[3])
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
    def _ws_store_gate_fp16_a8(
        self,
        acc,
        tid: Int32,
        base: Int32,
        valid: Int32,
        gscale: Float32,
        gate_row_scales: Int64,
    ):
        """Store scaled FP16 gate directly into bank-conflict-free SMEM (+64B row stride)."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        row_bytes = self.ws_gate_row_bytes

        fitq_sc_u32 = []
        sc_col = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            fitq_sc_u32.append(
                ld_global_nc_u32(gate_row_scales + (sc_col + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )

        st_col = cw * Int32(32) + Int32(8) * q
        gate_base = base + Int32(self.ws_gate_hi_off) + st_col * Int32(2)

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                    w0, w1, w2, w3 = self._ws_quad_pack_f16_sm120_a8(
                        acc, fitq_sc_u32, gscale, mb, rh, b0, b1
                    )
                    if cutlass.const_expr(self.ws_store_matrix):
                        # Each group of eight lanes supplies the eight row
                        # addresses for one of the four adjacent m8n8 tiles.
                        r = Int32(16 * mb + 8 * rh) + (lane & Int32(7))
                        addr = base + Int32(self.ws_gate_hi_off) + r * Int32(row_bytes)
                        addr += cw * Int32(64) + (lane >> Int32(3)) * Int32(16)
                        _store_mma_rows(addr, w0, w1, w2, w3)
                    elif row < valid:
                        st_shared_v4_u32(gate_base + row * Int32(row_bytes), w0, w1, w2, w3)

    @cute.jit
    def _ws_act_store_fp16_a8(
        self,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: Float32,
        row_scales: Int64,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace,
    ):
        """Fuse bank-conflict-free FP16 gate SMEM + register up -> SwiGLU/SiTU -> H128 -> INT8."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        row_in_8 = lane >> Int32(2)

        sub_rows = self.ws_fc1_up_rows
        n_subs = 8 // sub_rows
        half_idx = (cw >> Int32(2)) if cutlass.const_expr(self.ws_n == 256) else Int32(0)
        w_in_half = cw & Int32(3)
        warps_per_half = 4
        rows_per_warp_sub = sub_rows // warps_per_half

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
        if cutlass.const_expr(self.ws_gather_routes):
            w_lanes, _ = self._ws_route_gather(hdr, tid, topk_weights_base)
        tok_exp_base = self._ws_base(workspace) + self._ws_token_offset(workspace)

        row_bytes = self.ws_gate_row_bytes
        up_tmp = base + Int32(self.ws_fc2_meta_off)
        up_st_base = up_tmp + (cw * Int32(32) + Int32(8) * q) * Int32(2)
        half_col_b = half_idx * Int32(256) + lane * Int32(8)
        up_ld_base = up_tmp + half_col_b
        gate_ld_base = base + Int32(self.ws_gate_hi_off) + half_col_b

        fitq_sc_u32 = []
        sc_col = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            fitq_sc_u32.append(
                ld_global_nc_u32(row_scales + (sc_col + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    w0, w1, w2, w3 = self._ws_quad_pack_f16_sm120_a8(
                        acc, fitq_sc_u32, scale, mb, rh, b0, b1
                    )
                    for sub in cutlass.range_constexpr(n_subs):
                        slab_base = Int32(16 * mb + 8 * rh + sub * sub_rows)
                        if _warp_all_i32((slab_base < valid).to(Int32)) != Int32(0):
                            sub_lo = Int32(sub * sub_rows)
                            if cutlass.const_expr(self.ws_store_matrix):
                                # The second slab's publish barrier retires
                                # all reads of gate rows 0..7. Alternate that
                                # space with up_tmp thereafter. Publishing
                                # slab s also retires reads of slab s-1.
                                if cutlass.const_expr(mb > 0 and rh == 0):
                                    up_tmp = base + Int32(self.ws_gate_hi_off)
                                else:
                                    up_tmp = base + Int32(self.ws_fc2_meta_off)
                                up_ld_base = up_tmp + half_col_b
                                addr = up_tmp + (lane & Int32(7)) * Int32(row_bytes)
                                addr += cw * Int32(64) + (lane >> Int32(3)) * Int32(16)
                                _store_mma_rows(addr, w0, w1, w2, w3)
                            elif cutlass.const_expr(sub_rows == 8) or (
                                row_in_8 >= sub_lo and row_in_8 < sub_lo + Int32(sub_rows)
                            ):
                                st_shared_v4_u32(
                                    up_st_base + (row_in_8 - sub_lo) * Int32(row_bytes),
                                    w0, w1, w2, w3,
                                )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                            for rr in cutlass.range_constexpr(rows_per_warp_sub):
                                r_in_sub = w_in_half + Int32(rr * warps_per_half)
                                r_full = slab_base + r_in_sub
                                if _warp_all_i32((r_full < valid).to(Int32)) != Int32(0):
                                    route = ld_shared_i32_relaxed(
                                        hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_full * Int32(4)
                                    )
                                    if _warp_all_i32((route >= Int32(0)).to(Int32)) != Int32(0):
                                        gp01, gp23 = ld_shared_v2_u32(
                                            gate_ld_base + r_full * Int32(row_bytes)
                                        )
                                        up01, up23 = ld_shared_v2_u32(
                                            up_ld_base + r_in_sub * Int32(row_bytes)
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
                                        ig0, ig1, ig2, ig3 = (
                                            gh0 * svg0, gh1 * svg1, gh2 * svg2, gh3 * svg3
                                        )
                                        iu0, iu1, iu2, iu3 = (
                                            uh0 * svu0, uh1 * svu1, uh2 * svu2, uh3 * svu3
                                        )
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
                                        route_weight = None
                                        if cutlass.const_expr(self.ws_gather_routes):
                                            route_weight = cute.arch.shuffle_sync(w_lanes, r_full >> Int32(2))
                                        self._quantize_and_store_a8_warp(
                                            ho0, ho1, ho2, ho3, lane, odd, src_lane,
                                            row_base + act_col0_i64,
                                            row_base + act_meta_off,
                                            route,
                                            topk_weights_base,
                                            tok_exp_base,
                                            self.ws_stream_store,
                                            route_weight,
                                        )
                            if cutlass.const_expr(self.ws_store_matrix):
                                # Slabs 0 and 1 both use up_tmp.
                                if cutlass.const_expr(mb == 0 and rh == 0):
                                    _consumer_bar_sync()
                            elif cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
        if cutlass.const_expr(self.ws_store_matrix):
            # Even partial tiles must finish before gate storage is reused.
            _consumer_bar_sync()

    @cute.jit
    def _ws_act_store_ungated_fp16_a8(
        self,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: Float32,
        row_scales: Int64,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace,
    ):
        """Ungated SM120 FC1 epilogue: padded FP16 up slab -> H128 -> relu2/clamped_relu2 -> H128 -> INT8."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        row_in_8 = lane >> Int32(2)

        sub_rows = self.ws_fc1_up_rows
        n_subs = 8 // sub_rows
        half_idx = (cw >> Int32(2)) if cutlass.const_expr(self.ws_n == 256) else Int32(0)
        w_in_half = cw & Int32(3)
        warps_per_half = 4
        rows_per_warp_sub = sub_rows // warps_per_half

        act_col0 = nt * Int32(self.ws_n) + half_idx * Int32(128) + lane * Int32(4)
        act_kb = nt * Int32(self.ws_n // 128) + half_idx
        isz_i64 = Int64(self.intermediate_size)
        rot_row = Int64(2 * self.intermediate_size)
        expert = ld_shared_i32_relaxed(hdr + Int32(28))

        s_base = Int64(expert) * rot_row + Int64(act_col0)
        svu_01, svu_23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_base))
        sd_01, sd_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, s_base + isz_i64)
        )
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        act_base_ptr = get_ptr_as_int64(c_out, Int64(0))
        act_col0_i64 = Int64(act_col0)
        act_meta_off = isz_i64 + Int64(act_kb) * Int64(8)
        topk_weights_base = get_ptr_as_int64(topk_weights, Int64(0))
        if cutlass.const_expr(self.ws_gather_routes):
            w_lanes, _ = self._ws_route_gather(hdr, tid, topk_weights_base)
        tok_exp_base = self._ws_base(workspace) + self._ws_token_offset(workspace)

        row_bytes = self.ws_gate_row_bytes
        up_tmp = base + Int32(self.ws_fc2_meta_off)
        up_st_base = up_tmp + (cw * Int32(32) + Int32(8) * q) * Int32(2)
        half_col_b = half_idx * Int32(256) + lane * Int32(8)
        up_ld_base = up_tmp + half_col_b

        fitq_sc_u32 = []
        sc_col = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            fitq_sc_u32.append(
                ld_global_nc_u32(row_scales + (sc_col + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    w0, w1, w2, w3 = self._ws_quad_pack_f16_sm120_a8(
                        acc, fitq_sc_u32, scale, mb, rh, b0, b1
                    )
                    for sub in cutlass.range_constexpr(n_subs):
                        slab_base = Int32(16 * mb + 8 * rh + sub * sub_rows)
                        if _warp_all_i32((slab_base < valid).to(Int32)) != Int32(0):
                            sub_lo = Int32(sub * sub_rows)
                            if cutlass.const_expr(sub_rows == 8) or (
                                row_in_8 >= sub_lo and row_in_8 < sub_lo + Int32(sub_rows)
                            ):
                                st_shared_v4_u32(
                                    up_st_base + (row_in_8 - sub_lo) * Int32(row_bytes),
                                    w0, w1, w2, w3,
                                )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                            for rr in cutlass.range_constexpr(rows_per_warp_sub):
                                r_in_sub = w_in_half + Int32(rr * warps_per_half)
                                r_full = slab_base + r_in_sub
                                if _warp_all_i32((r_full < valid).to(Int32)) != Int32(0):
                                    route = ld_shared_i32_relaxed(
                                        hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_full * Int32(4)
                                    )
                                    if _warp_all_i32((route >= Int32(0)).to(Int32)) != Int32(0):
                                        up01, up23 = ld_shared_v2_u32(
                                            up_ld_base + r_in_sub * Int32(row_bytes)
                                        )
                                        u0, u1 = f16x2_to_f32x2(up01)
                                        u2, u3 = f16x2_to_f32x2(up23)
                                        uh0, uh1, uh2, uh3 = self.driver._had128_quad_branchless(
                                            u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4
                                        )
                                        svu0, svu1 = f16x2_to_f32x2(svu_01)
                                        svu2, svu3 = f16x2_to_f32x2(svu_23)
                                        sd0, sd1 = f16x2_to_f32x2(sd_01)
                                        sd2, sd3 = f16x2_to_f32x2(sd_23)
                                        if cutlass.const_expr(self.driver.activation_is_clamped_relu2):
                                            a0, a1, a2, a3 = self.driver._rotated_clamped_relu2_quad(
                                                uh0, uh1, uh2, uh3, svu0, svu1, svu2, svu3, sd0, sd1, sd2, sd3
                                            )
                                        else:
                                            a0, a1, a2, a3 = self.driver._rotated_relu2_quad(
                                                uh0, uh1, uh2, uh3, svu0, svu1, svu2, svu3, sd0, sd1, sd2, sd3
                                            )
                                        ho0, ho1, ho2, ho3 = _had128_quad_unscaled_branchless(
                                            a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                                        )
                                        row_base = act_base_ptr + Int64(route) * Int64(
                                            (self.intermediate_size + self.intermediate_size // 16 + 15) & ~15
                                        )
                                        route_weight = None
                                        if cutlass.const_expr(self.ws_gather_routes):
                                            route_weight = cute.arch.shuffle_sync(w_lanes, r_full >> Int32(2))
                                        self._quantize_and_store_a8_warp(
                                            ho0, ho1, ho2, ho3, lane, odd, src_lane,
                                            row_base + act_col0_i64,
                                            row_base + act_meta_off,
                                            route,
                                            topk_weights_base,
                                            tok_exp_base,
                                            self.ws_stream_store,
                                            route_weight,
                                        )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()

    # ------------------------------------------------------------------
    # FC2 Direct-Reduce Row Emit & Ping-Pong 8-Row Fallback Epilogue
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_fc2_emit_row_a8(
        self,
        h0: Float32, h1: Float32, h2: Float32, h3: Float32,
        sv0: Float32, sv1: Float32, sv2: Float32, sv3: Float32,
        wt: Float32,
        e_max: Uint32,
        tok: Int32,
        accum_slot_base: Int64,
        tok_stride_b: Int64,
        sub_step: Int64,
        accum_shift: Int32,
    ):
        if cutlass.const_expr(self.ws_accum_bits == 32):
            if (e_max & Uint32(0x80000000)) != Uint32(0):
                a_ptr = accum_slot_base + Int64(tok) * tok_stride_b
                _red_add_s32(a_ptr, _f32_to_s32_rni((h0 * wt) * sv0))
                _red_add_s32(a_ptr + sub_step, _f32_to_s32_rni((h1 * wt) * sv1))
                _red_add_s32(a_ptr + Int64(2) * sub_step, _f32_to_s32_rni((h2 * wt) * sv2))
                _red_add_s32(a_ptr + Int64(3) * sub_step, _f32_to_s32_rni((h3 * wt) * sv3))
            else:
                s0, s1, q0_s, q1_s = _tok_exp_to_int_scales(e_max, accum_shift)
                if e_max != Uint32(0) and wt != Float32(0.0):
                    y0 = Float32(0.0)
                    y1 = Float32(0.0)
                    y2 = Float32(0.0)
                    y3 = Float32(0.0)
                    if q1_s == Int32(0) and (q0_s <= Int32(0) or _fabs_f32(wt) <= Float32(1.0)):
                        eff_sc = wt * s0
                        y0 = (h0 * eff_sc) * sv0
                        y1 = (h1 * eff_sc) * sv1
                        y2 = (h2 * eff_sc) * sv2
                        y3 = (h3 * eff_sc) * sv3
                    elif q1_s == Int32(0):
                        y0 = ((h0 * s0) * sv0) * wt
                        y1 = ((h1 * s0) * sv1) * wt
                        y2 = ((h2 * s0) * sv2) * wt
                        y3 = ((h3 * s0) * sv3) * wt
                    else:
                        eff_wt = wt * s1
                        y0 = ((h0 * s0) * eff_wt) * sv0
                        y1 = ((h1 * s0) * eff_wt) * sv1
                        y2 = ((h2 * s0) * eff_wt) * sv2
                        y3 = ((h3 * s0) * eff_wt) * sv3
                    a_ptr = accum_slot_base + Int64(tok) * tok_stride_b
                    _red_add_s32(a_ptr, _f32_to_s32_rni(y0))
                    _red_add_s32(a_ptr + sub_step, _f32_to_s32_rni(y1))
                    _red_add_s32(a_ptr + Int64(2) * sub_step, _f32_to_s32_rni(y2))
                    _red_add_s32(a_ptr + Int64(3) * sub_step, _f32_to_s32_rni(y3))
        else:
            s0, s1, q0_s, q1_s = _tok_exp_to_int_scales(e_max, accum_shift)
            if e_max != Uint32(0) and wt != Float32(0.0):
                y0 = Float32(0.0)
                y1 = Float32(0.0)
                y2 = Float32(0.0)
                y3 = Float32(0.0)
                if q1_s == Int32(0) and (q0_s <= Int32(0) or _fabs_f32(wt) <= Float32(1.0)):
                    eff_sc = wt * s0
                    y0 = (h0 * eff_sc) * sv0
                    y1 = (h1 * eff_sc) * sv1
                    y2 = (h2 * eff_sc) * sv2
                    y3 = (h3 * eff_sc) * sv3
                elif q1_s == Int32(0):
                    y0 = ((h0 * s0) * sv0) * wt
                    y1 = ((h1 * s0) * sv1) * wt
                    y2 = ((h2 * s0) * sv2) * wt
                    y3 = ((h3 * s0) * sv3) * wt
                else:
                    eff_wt = wt * s1
                    y0 = ((h0 * s0) * eff_wt) * sv0
                    y1 = ((h1 * s0) * eff_wt) * sv1
                    y2 = ((h2 * s0) * eff_wt) * sv2
                    y3 = ((h3 * s0) * eff_wt) * sv3
                y0 = cutlass.select_(sv0 != Float32(0.0), y0, Float32(0.0))
                y1 = cutlass.select_(sv1 != Float32(0.0), y1, Float32(0.0))
                y2 = cutlass.select_(sv2 != Float32(0.0), y2, Float32(0.0))
                y3 = cutlass.select_(sv3 != Float32(0.0), y3, Float32(0.0))
                a_ptr = accum_slot_base + Int64(tok) * tok_stride_b
                _red_add_s64(a_ptr, _f32_to_s64_rni(y0))
                _red_add_s64(a_ptr + sub_step, _f32_to_s64_rni(y1))
                _red_add_s64(a_ptr + Int64(2) * sub_step, _f32_to_s64_rni(y2))
                _red_add_s64(a_ptr + Int64(3) * sub_step, _f32_to_s64_rni(y3))

    @cute.jit
    def _ws_store_fc2_direct_a8(
        self,
        n_total: cutlass.Constexpr,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: Float32,
        row_scales: Int64,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace,
        accum_shift: Int32,
    ):
        if cutlass.const_expr(not (self.ws_fc2_pingpong_ep8 and self.ws_n in (128, 256))):
            super()._ws_store_fc2_direct_a8(
                n_total, acc, tid, base, hdr, nt, valid, scale, row_scales,
                down_svh, topk_weights, workspace, accum_shift,
            )
            return

        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        row_in_8 = lane >> Int32(2)
        half_idx = (cw >> Int32(2)) if cutlass.const_expr(self.ws_n == 256) else Int32(0)
        w_in_half = cw & Int32(3)
        ep_row_bytes = self.ws_fc2_ep_row_bytes
        buf_bytes = 8 * ep_row_bytes
        ep_tmp = base + Int32(self.ws_fc2_meta_off)
        ep_st_off = cw * Int32(128) + q * Int32(8) + row_in_8 * Int32(ep_row_bytes)
        ep_ld_off_a = w_in_half * Int32(ep_row_bytes) + half_idx * Int32(512) + lane * Int32(16)
        ep_ld_off_b = ep_ld_off_a + Int32(4 * ep_row_bytes)

        expert = (
            Int32(0)
            if cutlass.const_expr(self.broadcast_svh)
            else ld_shared_i32_relaxed(hdr + Int32(28))
        )
        svh_col = nt * Int32(self.ws_n) + half_idx * Int32(128) + lane * Int32(4)
        svh_addr = get_ptr_as_int64(down_svh, Int64(expert) * Int64(n_total) + Int64(svh_col))
        sv01, sv23 = ld_global_nc_v2_u32(svh_addr)
        rs = Float32(_RS_H128)

        slice_id = nt // Int32(self.ws_fc2_slice_nt)
        nt_in = nt - slice_id * Int32(self.ws_fc2_slice_nt)
        slot = (
            slice_id % Int32(self.ws_fc2_ring_slots)
            if cutlass.const_expr(self.ws_fc2_in_kernel_finalize)
            else slice_id
        )
        half_in = nt_in * Int32(self.ws_n // 128) + half_idx
        elem_b = 8 if self.ws_accum_bits == 64 else 4
        half_stride_b = Int64(128 * elem_b)
        tok_stride_b = Int64(self.ws_fc2_slice_halves) * half_stride_b
        slot_stride_b = self._ws_capacity(workspace) * tok_stride_b
        ws_base = self._ws_base(workspace)
        accum_slot_base = (
            ws_base
            + Int64(self.WS_ACCUM_BASE_OFF)
            + Int64(slot) * slot_stride_b
            + Int64(half_in) * half_stride_b
            + Int64(lane) * Int64(elem_b)
        )
        sub_step = Int64(32 * elem_b)
        tok_exp_base = ws_base + self._ws_token_offset(workspace)
        wt_base = get_ptr_as_int64(topk_weights, Int64(0))

        fitq_sc_u32 = []
        sc_col = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            fitq_sc_u32.append(
                ld_global_nc_u32(row_scales + (sc_col + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                slab_base = Int32(16 * mb + 8 * rh)
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (slab_base < valid).to(Int32)
                ) != Int32(0):
                    buf_base = ep_tmp + Int32(rh * buf_bytes)
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            w_idx = 2 * jj + h
                            o = ((mb * 2 + jj) * 2 + h) * 4 + 2 * rh
                            rs0, rs1 = f16x2_to_f32x2(fitq_sc_u32[w_idx])
                            st_shared_v2_u32_a8(
                                buf_base + ep_st_off + Int32(32 * w_idx),
                                _f32_as_u32(acc[o][0] * (rs0 * scale)),
                                _f32_as_u32(acc[o + 1][0] * (rs1 * scale)),
                            )
                    if cutlass.const_expr(self.ws_n == 256):
                        _consumer_bar_sync()
                    else:
                        _consumer_bar_sync_128()

                    r_a = slab_base + w_in_half
                    r_b = r_a + Int32(4)
                    do_a = Int32(0)
                    do_b = Int32(0)
                    tok_a = Int32(0)
                    tok_b = Int32(0)
                    wt_a = Float32(0.0)
                    wt_b = Float32(0.0)
                    emax_a = Uint32(0)
                    emax_b = Uint32(0)
                    ua0 = Uint32(0)
                    ua1 = Uint32(0)
                    ua2 = Uint32(0)
                    ua3 = Uint32(0)
                    ub0 = Uint32(0)
                    ub1 = Uint32(0)
                    ub2 = Uint32(0)
                    ub3 = Uint32(0)

                    if _warp_all_i32((r_a < valid).to(Int32)) != Int32(0):
                        rt_a = ld_shared_i32_relaxed(
                            hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_a * Int32(4)
                        )
                        if _warp_all_i32((rt_a >= Int32(0)).to(Int32)) != Int32(0):
                            ua0, ua1, ua2, ua3 = ld_shared_v4_u32(buf_base + ep_ld_off_a)
                            tok_a = (
                                rt_a >> Int32(int(math.log2(self.top_k)))
                                if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                else rt_a // Int32(self.top_k)
                            )
                            wt_a = u32_as_f32(ld_global_nc_u32(wt_base + Int64(rt_a) * Int64(4)))
                            emax_a = ld_global_nc_u32(tok_exp_base + Int64(tok_a) * Int64(4))
                            do_a = Int32(1)
                    if _warp_all_i32((r_b < valid).to(Int32)) != Int32(0):
                        rt_b = ld_shared_i32_relaxed(
                            hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_b * Int32(4)
                        )
                        if _warp_all_i32((rt_b >= Int32(0)).to(Int32)) != Int32(0):
                            ub0, ub1, ub2, ub3 = ld_shared_v4_u32(buf_base + ep_ld_off_b)
                            tok_b = (
                                rt_b >> Int32(int(math.log2(self.top_k)))
                                if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                else rt_b // Int32(self.top_k)
                            )
                            wt_b = u32_as_f32(ld_global_nc_u32(wt_base + Int64(rt_b) * Int64(4)))
                            emax_b = ld_global_nc_u32(tok_exp_base + Int64(tok_b) * Int64(4))
                            do_b = Int32(1)

                    if do_a != Int32(0) or do_b != Int32(0):
                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0 = sv0 * rs
                        sv1 = sv1 * rs
                        sv2 = sv2 * rs
                        sv3 = sv3 * rs
                        sg0 = _lane_bit_sign_f32(lane, Int32(1))
                        sg1 = _lane_bit_sign_f32(lane, Int32(2))
                        sg2 = _lane_bit_sign_f32(lane, Int32(4))
                        sg3 = _lane_bit_sign_f32(lane, Int32(8))
                        sg4 = _lane_bit_sign_f32(lane, Int32(16))
                        if do_a != Int32(0) and do_b != Int32(0):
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
                                ha0, ha1, ha2, ha3 = _had128_quad_unscaled_branchless(
                                    u32_as_f32(ua0), u32_as_f32(ua1), u32_as_f32(ua2), u32_as_f32(ua3),
                                    sg0, sg1, sg2, sg3, sg4,
                                )
                                self._ws_fc2_emit_row_a8(
                                    ha0, ha1, ha2, ha3, sv0, sv1, sv2, sv3, wt_a, emax_a, tok_a,
                                    accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                )
                            if do_b != Int32(0):
                                hb0, hb1, hb2, hb3 = _had128_quad_unscaled_branchless(
                                    u32_as_f32(ub0), u32_as_f32(ub1), u32_as_f32(ub2), u32_as_f32(ub3),
                                    sg0, sg1, sg2, sg3, sg4,
                                )
                                self._ws_fc2_emit_row_a8(
                                    hb0, hb1, hb2, hb3, sv0, sv1, sv2, sv3, wt_b, emax_b, tok_b,
                                    accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                )
        if cutlass.const_expr(self.ws_n == 256):
            _consumer_bar_sync()
        else:
            _consumer_bar_sync_128()

    # ------------------------------------------------------------------
    # Consumer main loop (dispatches FP16 vs s10 gate SMEM)
    # ------------------------------------------------------------------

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
        workspace,
        accum_shift: Int32,
    ):
        n_acc = self.ws_mb * 2 * 2 * 4
        iacc = [cute.make_rmem_tensor((1,), Uint32) for _ in range(n_acc)]
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
        valid_rbs = Int32(0)
        if cutlass.const_expr((not is_fc1) and self.ws_fc2_in_kernel_finalize):
            valid_rbs = ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off + 8))
        ws_base = self._ws_base(workspace)
        slice_done_base = ws_base + Int64(self.WS_SLICE_DONE_OFF)
        fin_cursor_base = ws_base + Int64(self.WS_FIN_CURSOR_OFF)
        fin_done_base = ws_base + Int64(self.WS_FIN_DONE_OFF)
        slot_epoch_base = ws_base + Int64(self.WS_SLOT_EPOCH_OFF)
        slot_ready_base = ws_base + Int64(self.WS_SLOT_READY_OFF)
        tok_exp_base = ws_base + self._ws_token_offset(workspace)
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
            hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_tile_slot)
            valid = ld_shared_i32_relaxed(hdr)
            if valid < Int32(0):
                done = Int32(1)
            else:
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)

                if cutlass.const_expr(is_fc1):
                    if cutlass.const_expr(self.driver.activation_is_gated):
                        gtier = ld_shared_i32_relaxed(hdr + Int32(12))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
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
                        if cutlass.const_expr(self.ws_fp16_gate):
                            gscale = ld_shared_f32(hdr + Int32(16))
                            lo_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                            hi_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                            grs = lo_grs | (hi_grs << Int64(32))
                            self._ws_store_gate_fp16_a8(acc, tid, base, valid, gscale, grs)
                        else:
                            self._ws_store_gate_s10_a8(acc, tid, base, valid)
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()

                        utier = ld_shared_i32_relaxed(hdr + Int32(32))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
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
                        uscale = ld_shared_f32(hdr + Int32(36))
                        lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                        hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                        urs = lo_urs | (hi_urs << Int64(32))
                        if cutlass.const_expr(self.ws_fp16_gate):
                            self._ws_act_store_fp16_a8(
                                acc, tid, base, hdr, nt, valid, uscale, urs,
                                c_out, intermediate_rotations, topk_weights, workspace,
                            )
                        else:
                            gscale = ld_shared_f32(hdr + Int32(16))
                            lo_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                            hi_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                            grs = lo_grs | (hi_grs << Int64(32))
                            self._ws_act_store_s10_a8(
                                acc, tid, base, hdr, nt, valid, gscale, grs, uscale, urs,
                                c_out, intermediate_rotations, topk_weights, workspace,
                            )
                    else:
                        utier = ld_shared_i32_relaxed(hdr + Int32(32))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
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
                        uscale = ld_shared_f32(hdr + Int32(36))
                        lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                        hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                        urs = lo_urs | (hi_urs << Int64(32))
                        if cutlass.const_expr(self.ws_fp16_gate):
                            self._ws_act_store_ungated_fp16_a8(
                                acc, tid, base, hdr, nt, valid, uscale, urs,
                                c_out, intermediate_rotations, topk_weights, workspace,
                            )
                        else:
                            self._ws_act_store_ungated_a8(
                                acc, tid, base, hdr, nt, valid, uscale, urs,
                                c_out, intermediate_rotations, topk_weights, workspace,
                            )
                else:
                    dtier = ld_shared_i32_relaxed(hdr + Int32(12))
                    for i in cutlass.range_constexpr(n_acc):
                        acc[i][0] = Float32(0.0)
                    for active in cutlass.range_constexpr(1, self.ws_mb + 1):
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
                        if cutlass.const_expr(self.ws_n == 256):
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
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()
                        is_last_r = ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off))
                        if cutlass.const_expr(self.ws_n == 256):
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
            if cutlass.const_expr(self.ws_n == 256):
                _consumer_bar_sync()
            else:
                _consumer_bar_sync_128()
            if tid == Int32(0):
                cd = _atom_add_acq_rel_gpu(cons_done_addr, Int32(1))
                st_shared_i32(
                    base + Int32(self.ws_cons_flag_off),
                    (cd == grid - Int32(1)).to(Int32),
                )
            if cutlass.const_expr(self.ws_n == 256):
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
