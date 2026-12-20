"""SM121 (GB10 Spark) FITQ 2.0 warp-specialized A16 routed-MoE prefill kernel.

Covers all 7 FITQ 2.0 flat widths (2..5 bits in half steps) and all 11 pairs
on SM121 (Qwen4 MoE 1/2/4 Sparks, GLM Flash 2/4/8 Sparks with SwiGLU clamp 10,
and general H128/I128 gated routed MoE layouts).

Architectural highlights (strictly SM121 FITQ 2.0 scoped — zero effect on SM120,
MCG, MUL1, or FITQ K4+K6):
1. Physics-based Fused vs Unfused FC1 policy:
   - At ``cap <= 2048``, or ``cap >= 4096`` when ``x`` fits in GB10's 24 MiB L2
     (``x <= 20 MiB``) and ``fc1`` would spill DRAM (``fc1 > 40 MiB``), uses
     fused ``ws_fc1_act_kernel`` (gate + up + SwiGLU/SiTU + H128 in SMEM, plus
     inline ``_fc2_arrive_init``), eliminating the ``fc1`` DRAM round trip and
     separate activation launch.
   - Otherwise (large ``H=4096`` or narrow ``I<=256`` at ``cap=4096``), uses
     unfused ``ws_fc1_kernel`` (``a_stages=3``, ``bc_stages=5..8``, concurrent
     gate+up ``x`` L2 sharing, L2-cacheable ``fc1`` stores) + ``ws_act_kernel``
     with alignment-guarded ``discard.global.L2`` on dead ``fc1`` lines.
2. L2-pinned Arrive-Finalize FC2 (``ws_fc2_af_kernel``) driven by a GB10
   24 MiB L2 DRAM-cost model: ``L2::evict_last`` on ``fc2_buf`` stores,
   ``L2::evict_first`` on multi-slice ``activated`` loads, lean 4-wide (or
   2-wide on register-tight codes) ``fc2_buf`` batching, and
   ``discard.global.L2`` after finalize. Falls back cleanly to standard
   ``ws_fc2_kernel`` + PDL ``routed_topk_sum(discard_fc2=True)`` when
   ``activated`` re-reads would exceed ``fc2`` DRAM traffic.
3. Unified pipelined ``_ws_kloop_fitq2_pipe`` over ``fitq2_sm121_decoders``
   for all 7 codes (including ``t4``, half-steps ``2.5/3.5/4.5``, and ``5``):
   early ``slot0`` release + MMA-before-wait at ``q == 3``, bidirectional
   claim last-block ``L2::evict_first`` fix, single-tier specialization for
   flats (``lean=False``), and low-register ``lean=True`` for mixed pairs.
4. Full Gate 3 (0 spills/stack/local) and Gate 4 (all bulk-copy barrier
   releases fenced) compliance across all 324 SM121 prefill programs.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    create_l2_evict_first_policy,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    ld_global_nc_v2_u32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v2_u32_l2hint,
    st_global_v4_u32,
    st_global_v4_u32_l2hint,
    st_shared_i32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)

from .fitq2_sm121_decoders import (
    FITQ2_ROUTED_CODES,
    FITQ2_TILE_BYTES,
    fitq2_decode_words,
    fitq2_lane_plan,
    fitq2_load_words,
)
from .fitq_ws_a8 import _st_global_v4_f32_l2hint
from .fitq_ws_fc2_arrive import (
    FitqWSFc2ArriveMixin,
    _discard_l2_line_pred,
    _lane_id_volatile,
    _ld_relaxed_gpu_v2_u32_l2hint_pred,
    fc2_arrive_workspace_words,
)
from .kernel import (
    _SQG_XOR_CHEB_T12_LUT_ENTRIES,
    _lane_bit_sign_f32,
    _ld_global_nc_i32_pred,
    _ld_global_nc_v2_u32_pred,
    _pack_f32x2_to_bf16x2_exact,
    _vote_ballot_u32,
)
from .mixed_trellis_k4 import _cp_async4_l2hint
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _CLAIM_SLOTS,
    _CONSUMER_REGS,
    _PRODUCER_REGS,
    _PRODUCER_THREADS,
    _TILE_HEADER_WORDS,
    _TILE_STAGES,
    W4A16MixedTrellisWSKernel,
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _fence_proxy_async_shared_cta,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait,
)


@dsl_user_op
def _create_l2_evict_last_policy(*, loc=None, ip=None) -> Uint64:
    """Create an L2 evict-last (persistent) policy for live arrive-finalize fc2 slices."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [],
            "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )

# Optional static ablation overrides for matched SM121 prefill tuning.
_SM121_FITQ_PREFILL_OVERRIDE: ContextVar[dict[str, Any] | None] = ContextVar(
    "b12x_sm121_fitq_prefill_override", default=None
)


@contextmanager
def sm121_fitq_prefill_override(cfg: dict[str, Any] | None) -> Iterator[None]:
    tok = _SM121_FITQ_PREFILL_OVERRIDE.set(dict(cfg) if cfg is not None else None)
    try:
        yield
    finally:
        _SM121_FITQ_PREFILL_OVERRIDE.reset(tok)


class W4A16MixedTrellisFitq2WSAFSM121Kernel(FitqWSFc2ArriveMixin, W4A16MixedTrellisWSKernel):
    """SM121 FITQ 2.0 WS A16 kernel: fused/unfused FC1 + L2-pinned arrive-finalize FC2."""

    FITQ2_WS_SM121_VERSION = 4
    # Lean 4-wide fc2_buf batching (defers svh load + weight shuffle into compute loop)
    # fits with 0 spills on all 7 flats and all 11 pairs!
    AF_LOAD_BATCH = 4

    def __init__(
        self,
        *,
        full_rotation_output_dtype: str = "bf16",
        broadcast_svh: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        ovr = _SM121_FITQ_PREFILL_OVERRIDE.get() or {}
        if not (
            self.ws_fitq
            and not self.ws_a8
            and not self.ws_wire
            and not self.row_addresses
            and not self.compact_weights
            and self.ws_codes[0] in FITQ2_ROUTED_CODES
            and self.ws_codes[1] in FITQ2_ROUTED_CODES
        ):
            raise ValueError(
                "W4A16MixedTrellisFitq2WSAFSM121Kernel requires SM121 FITQ 2.0 A16 WS geometry"
            )

        self.full_rotation_output_dtype = str(full_rotation_output_dtype)
        self.full_rotation_output_bf16 = self.full_rotation_output_dtype == "bf16"
        self.broadcast_svh = bool(broadcast_svh)
        self.ws_is_flat = self.ws_codes[0] == self.ws_codes[1]
        self.ws_lean_decode = bool(ovr.get("lean_decode", not self.ws_is_flat))
        self.ws_fix_bidir_last = bool(ovr.get("fix_bidir_last", True))
        self.ws_act_discard_fc1 = bool(ovr.get("act_discard_fc1", True))
        self.ws_af_l2_pin = bool(ovr.get("af_l2_pin", True))
        self._ws_cur_a_evict_first = False
        self._ws_af_stream_store = self.ws_stream_store
        if "stream_store_fc1" in ovr:
            self.ws_stream_store_fc1 = bool(ovr["stream_store_fc1"])
        if "stream_store_fc2" in ovr:
            self.ws_stream_store_fc2 = bool(ovr["stream_store_fc2"])
        # Unfused FC2 pairs gather one scale pair per lane before the K-loop (saves 6 epilogue regs).
        self.ws_gather_scales = bool(ovr.get("gather_scales", not self.ws_is_flat))

        max_shared_mem = int(kwargs["max_shared_mem"])
        block = int(self.ws_block_m)
        tile_fc1, tile_fc2 = int(self.ws_tiles[0]), int(self.ws_tiles[1])

        # Helper to construct SMEM layouts matching W4A16MixedTrellisWSKernel's barrier order.
        def _make_layout(
            la: int,
            lbc: int,
            bc_slot: int,
            gate_bytes: int = 0,
            up_tmp_bytes: int = 0,
            s_slot: int = 0,
        ):
            a_off = 0
            bc_off = a_off + la * self.ws_a_slot_default
            s_off = bc_off + lbc * bc_slot
            gate_off = s_off + la * s_slot
            up_tmp_off = gate_off + gate_bytes
            tile_off = up_tmp_off + up_tmp_bytes
            bar = tile_off + _TILE_STAGES * self.ws_tile_slot_default
            bar_a_raw = bar
            bar_a_full = bar_a_raw + la * _BARRIER_BYTES
            bar_a_empty = bar_a_full + la * _BARRIER_BYTES
            bar_bc_full = bar_a_empty + la * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + lbc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + lbc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _TILE_STAGES * _BARRIER_BYTES
            claim_off = bar_t_empty + _TILE_STAGES * _BARRIER_BYTES
            smem_bytes = claim_off + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            check_mbarriers_clear_of_data(
                "FITQ2 SM121 WS",
                [("all", bar, claim_off)],
                [("rings + staging + tiles", 0, bar), ("claim slots", claim_off, smem_bytes)],
                total=smem_bytes,
            )
            return {
                "a_stages": la,
                "bc_stages": lbc,
                "bc_slot": bc_slot,
                "s_slot": s_slot,
                "a_off": a_off,
                "bc_off": bc_off,
                "s_off": s_off,
                "gate_off": gate_off,
                "up_tmp_off": up_tmp_off,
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

        # 1. Fused FC1+Act+H128 vs Unfused FC1 + ws_act(discard_fc1):
        #    - At cap <= 2048: fuse everywhere (x <= 16.8 MiB fits in GB10 L2; fusing
        #      eliminates fc1 DRAM traffic and the separate activation launch).
        #    - At cap >= 4096: fuse only when x fits in L2 (<= 20 MiB) AND fc1 would
        #      spill DRAM heavily (> 40 MiB, e.g. qwen H=2048 I=512). Otherwise unfused
        #      keeps a_stages=3, bc_stages=5..8, concurrent gate+up L2 sharing of x,
        #      stream_store_fc1=False, and L2 discard of dead fc1 rows in ws_act.
        cap_m = int(self.driver.size_m)
        x_bytes = cap_m * int(self.hidden_size) * 2
        fc1_bytes = cap_m * int(self.top_k) * (2 * int(self.intermediate_size)) * 2
        default_fuse = (cap_m <= 2048) or (x_bytes <= 20 * 1024 * 1024 and fc1_bytes > 40 * 1024 * 1024)
        fc1_bc_slot = 4 * (tile_fc1 // 16) * self.ws_max_tile_bytes
        self._ws_fc1_bc_slot = fc1_bc_slot
        can_fuse = (
            bool(ovr.get("fused_fc1_act", default_fuse))
            and self.ws_bidir_claim
            and block in (32, 64)
            and tile_fc1 in (128, 256)
            and int(self.intermediate_size) % tile_fc1 == 0
            and str(self.driver.activation).strip().lower()
            in ("situ", "silu", "silu_post_clamp")
        )
        self.ws_fused_fc1_act = False
        self._ws_layout_fc1_fused = None
        if can_fuse:
            pad_cands = (
                (bool(ovr["q_gate_pad"]),)
                if "q_gate_pad" in ovr
                else (True, False)
            )
            for use_pad in pad_cands:
                row_b = tile_fc1 * 2 + (64 if use_pad else 0)
                gate_b = block * row_b
                if tile_fc1 == 128:
                    # Keep a_stages=2 in fused ws_fc1_act_kernel (bar_a_full offset +0x10
                    # matches unfenced.json) and maximize bc_stages (up to 8) + padded gate.
                    a_cands = (int(ovr["fc1_a_stages"]),) if "fc1_a_stages" in ovr else (2,)
                    bc_cands = (8, 7, 6, 5, 4, 3)
                    up_cands = ((4, 1),)
                    min_bc_wide = 8
                else:
                    a_cands = (int(ovr["fc1_a_stages"]),) if "fc1_a_stages" in ovr else (2,)
                    bc_cands = (6, 5, 4, 3)
                    up_cands = ((8, 1), (4, 1)) if use_pad else ((4, 1),)
                    min_bc_wide = 5
                chosen = None
                for cand_a in a_cands:
                    for u_rows, u_bufs in up_cands:
                        up_b = u_bufs * u_rows * row_b
                        min_bc = min_bc_wide if (u_rows > 4 or u_bufs > 1) else 3
                        for cand_bc in bc_cands:
                            if cand_bc < min_bc:
                                break
                            lay = _make_layout(
                                cand_a, cand_bc, fc1_bc_slot,
                                gate_bytes=gate_b, up_tmp_bytes=up_b,
                            )
                            if lay["smem_bytes"] + 1024 <= max_shared_mem:
                                chosen = (use_pad, row_b, u_rows, u_bufs, lay)
                                break
                        if chosen is not None:
                            break
                    if chosen is not None:
                        break
                if chosen is not None:
                    use_pad, row_b, u_rows, u_bufs, lay = chosen
                    self.ws_q_gate_pad = use_pad
                    self.ws_gate_row_bytes = row_b
                    self.ws_up_tmp_rows = u_rows
                    self.ws_up_tmp_bufs = u_bufs
                    self.ws_fused_fc1_act = True
                    self._ws_layout_fc1_fused = lay
                    break

        # 1b. Optional wide-N 32x512 unfused FC1 (halves producer H128 rotations & x gathers).
        self.ws_q_fc1_32x512 = False
        self._ws_layout_fc1_32x512 = None
        if (
            bool(ovr.get("fc1_32x512", False))
            and not self.ws_fused_fc1_act
            and self.ws_bidir_claim
            and not self.ws_prerotate
            and block == 64
            and tile_fc1 == 256
            and int(self.intermediate_size) % 512 == 0
        ):
            a_slot_32 = 32 * 256
            bc_slot_512 = 4 * (512 // 16) * self.ws_max_tile_bytes
            tile_slot_32 = 4 * (8 + 32)
            fixed_32 = (
                _TILE_STAGES * (tile_slot_32 + 2 * _BARRIER_BYTES)
                + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            )
            budget_32 = max_shared_mem - 1024 - fixed_32
            la_32, lbc_32 = 2, 0
            for cand_a in (3, 2):
                rest_32 = budget_32 - cand_a * (a_slot_32 + 3 * _BARRIER_BYTES)
                cand_bc = min(8, rest_32 // (bc_slot_512 + 2 * _BARRIER_BYTES)) if rest_32 > 0 else 0
                if cand_bc >= 4 or (cand_a == 2 and cand_bc >= 2):
                    la_32, lbc_32 = cand_a, cand_bc
                    break
            if lbc_32 >= 2:
                a_off_32 = 0
                bc_off_32 = a_off_32 + la_32 * a_slot_32
                tile_off_32 = bc_off_32 + lbc_32 * bc_slot_512
                bar_32 = tile_off_32 + _TILE_STAGES * tile_slot_32
                bar_a_raw_32 = bar_32
                bar_a_full_32 = bar_a_raw_32 + la_32 * _BARRIER_BYTES
                bar_a_empty_32 = bar_a_full_32 + la_32 * _BARRIER_BYTES
                bar_bc_full_32 = bar_a_empty_32 + la_32 * _BARRIER_BYTES
                bar_bc_empty_32 = bar_bc_full_32 + lbc_32 * _BARRIER_BYTES
                bar_t_full_32 = bar_bc_empty_32 + lbc_32 * _BARRIER_BYTES
                bar_t_empty_32 = bar_t_full_32 + _TILE_STAGES * _BARRIER_BYTES
                claim_off_32 = bar_t_empty_32 + _TILE_STAGES * _BARRIER_BYTES
                smem_bytes_32 = claim_off_32 + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
                check_mbarriers_clear_of_data(
                    "FITQ2 SM121 WS 32x512",
                    [("all", bar_32, claim_off_32)],
                    [("rings + tiles", 0, bar_32), ("claim slots", claim_off_32, smem_bytes_32)],
                    total=smem_bytes_32,
                )
                self._ws_layout_fc1_32x512 = {
                    "a_stages": la_32,
                    "bc_stages": lbc_32,
                    "bc_slot": bc_slot_512,
                    "a_off": a_off_32,
                    "bc_off": bc_off_32,
                    "s_off": tile_off_32,
                    "gate_off": tile_off_32,
                    "up_tmp_off": tile_off_32,
                    "tile_off": tile_off_32,
                    "bar_a_raw": bar_a_raw_32,
                    "bar_a_full": bar_a_full_32,
                    "bar_a_empty": bar_a_empty_32,
                    "bar_bc_full": bar_bc_full_32,
                    "bar_bc_empty": bar_bc_empty_32,
                    "bar_t_full": bar_t_full_32,
                    "bar_t_empty": bar_t_empty_32,
                    "claim_off": claim_off_32,
                    "smem_bytes": smem_bytes_32,
                    "shared_words": (smem_bytes_32 + 3) // 4,
                }
                self.ws_q_fc1_32x512 = True

        # 1c. Unfused FC1 dedicated layout (supports fc1_a_stages=3/4 and half-width qwen4 bc_slot).
        self.ws_a16_coop = False
        self._ws_layout_fc1_unfused = None
        if not self.ws_fused_fc1_act and not self.ws_q_fc1_32x512:
            req_a1 = int(ovr.get("fc1_a_stages", self._ws_layout_default["a_stages"]))
            if req_a1 != self._ws_layout_default["a_stages"] or fc1_bc_slot != self.ws_bc_slot_default:
                for cand_bc1 in (8, 7, 6, 5, 4, 3, 2):
                    lay1 = _make_layout(req_a1, cand_bc1, fc1_bc_slot, s_slot=0)
                    if lay1["smem_bytes"] + 1024 <= max_shared_mem:
                        self._ws_layout_fc1_unfused = lay1
                        break

        # 2. Optional FC2 input-stage tuning (e.g. a_stages=4 when bc_stages>=3 fits).
        fc2_bc_slot = 4 * (tile_fc2 // 16) * self.ws_max_tile_bytes
        if "fc2_a_stages" in ovr:
            req_a2 = int(ovr["fc2_a_stages"])
            for cand_bc2 in (8, 7, 6, 5, 4, 3, 2):
                lay2 = _make_layout(req_a2, cand_bc2, fc2_bc_slot)
                if lay2["smem_bytes"] + 1024 + 4 * (2 + 2 * block) <= max_shared_mem:
                    self._ws_layout_default = lay2
                    break
        else:
            # Ensure bc_slot and s_slot are recorded on _ws_layout_default.
            self._ws_layout_default["bc_slot"] = self.ws_bc_slot_default
            self._ws_layout_default["s_slot"] = 0

        # When unfused FC1 pairs with ws_act(discard_fc1), keep fc1 writes L2-cacheable
        # (stream_store_fc1=False) so ws_act reads hot fc1 lines and drops them via discard.L2.
        if "stream_store_fc1" not in ovr and not self.ws_fused_fc1_act and self.ws_act_discard_fc1:
            self.ws_stream_store_fc1 = False

        # 3. GB10 24 MiB L2 DRAM-cost model for arrive-finalize FC2.
        self.ws_fc2_in_kernel_finalize = False
        self.ws_fc2_nt_group = int(self.hidden_size) // tile_fc2
        self.ws_fc2_n_slices = 1
        self.ws_fc2_arrive_words = 0
        self._ws_af_list_off = 0
        self._ws_af_smem_bytes = 0
        # Lean 4-wide fc2_buf batching fits with 0 spills on 5/7 flats and 7/11 pairs;
        # the 2 register-tightest flats (fq2, t4) and 4 tightest pairs use batch=2 for 0 spills.
        tight_af_codes = {
            ("fitq_fq2", "fitq_fq2"),
            ("fitq_t4", "fitq_t4"),
            ("fitq_fq2", "fitq_fq3"),
            ("fitq_t4", "fitq_q3k4p5"),
            ("fitq_q2k3p5", "fitq_q3k4p5"),
            ("fitq_q3k4p5", "fitq_q3k5"),
        }
        code_pair = tuple(self.ws_codes)
        default_af_batch = (
            2
            if (code_pair in tight_af_codes or code_pair[::-1] in tight_af_codes)
            else self.AF_LOAD_BATCH
        )
        req_batch = int(ovr.get("af_load_batch", default_af_batch))
        self._ws_af_batch = next(
            b for b in (req_batch, 2, 1) if int(self.top_k) % b == 0
        )
        self._ws_af_configure_sm121(
            self.driver.size_m,
            max_shared_mem,
            self._ws_layout_default["smem_bytes"],
            ovr=ovr,
        )

        # Finalize max SMEM across phases.
        phase_smems = [self._ws_layout_default["smem_bytes"]]
        if self._ws_layout_fc1_fused is not None:
            phase_smems.append(self._ws_layout_fc1_fused["smem_bytes"])
        if self._ws_layout_fc1_unfused is not None:
            phase_smems.append(self._ws_layout_fc1_unfused["smem_bytes"])
        if self._ws_layout_fc1_32x512 is not None:
            phase_smems.append(self._ws_layout_fc1_32x512["smem_bytes"])
        if self.ws_fc2_in_kernel_finalize:
            phase_smems.append(self._ws_af_smem_bytes)
        max_smem = max(phase_smems)
        self._ws_max_smem_bytes = max_smem
        self._ws_max_shared_words = (max_smem + 3) // 4
        self.ws_smem_bytes = max_smem
        self.shared_words = self._ws_max_shared_words

    def _ws_af_configure_sm121(
        self,
        size_m: int,
        max_shared_mem: int,
        smem_bytes: int,
        *,
        ovr: dict[str, Any],
    ) -> None:
        """Enable arrive-finalize FC2 whenever GB10's 24 MiB L2 makes it a net DRAM win."""
        if ovr.get("af_enable") is False:
            return
        driver_size_m = int(size_m)
        tile_fc2 = int(self.ws_tiles[1])
        hidden = int(self.hidden_size)
        inter = int(self.intermediate_size)
        cap_routes = driver_size_m * int(self.top_k)
        fc2_n_tiles = hidden // tile_fc2 if (tile_fc2 > 0 and hidden % tile_fc2 == 0) else 0
        if not (
            self.ws_dynamic
            and not self.row_addresses
            and not self.compact_weights
            and int(self.top_k) <= 16
            and tile_fc2 in (128, 256)
            and 1 <= fc2_n_tiles <= 32
        ):
            return

        slice_per_nt = cap_routes * tile_fc2 * 2
        act_bytes = cap_routes * inter * 2
        fc2_bytes = cap_routes * hidden * 2
        l2_joint = int(ovr.get("af_l2_joint", 22 * 1024 * 1024))
        # With af_l2_pin (evict_last fc2_buf + evict_first activated), up to 17 MiB
        # (e.g. 16.8 MB: 1 tile at M=4096 or 2 tiles at M=2048) stays hot in GB10's 24 MiB L2.
        l2_slice_max = int(ovr.get("af_l2_slice_max", 17 * 1024 * 1024))
        default_ratio = 1.8 if inter <= 512 else 1.5
        dram_ratio = float(ovr.get("af_dram_ratio", default_ratio))

        nt_group = 0
        if "af_nt_group" in ovr:
            cand = int(ovr["af_nt_group"])
            if cand >= 1 and fc2_n_tiles % cand == 0:
                nt_group = cand
        elif act_bytes + slice_per_nt <= l2_joint:
            # Both activated and one FC2 column slice fit in GB10's 24 MiB L2.
            cand = max(1, min(fc2_n_tiles, (l2_joint - act_bytes) // max(1, slice_per_nt)))
            while fc2_n_tiles % cand != 0:
                cand -= 1
            nt_group = cand
        elif slice_per_nt <= l2_slice_max:
            # FC2 slice fits in L2; activated streams per slice. Enable when
            # (n_slices - 1) * act_bytes beats standard FC2 write + read (2 * fc2_bytes).
            cand = max(1, min(fc2_n_tiles, l2_slice_max // max(1, slice_per_nt)))
            while fc2_n_tiles % cand != 0:
                cand -= 1
            n_slices = fc2_n_tiles // cand
            if ovr.get("af_enable") is True or (n_slices - 1) * act_bytes <= dram_ratio * fc2_bytes:
                nt_group = cand

        if nt_group <= 0:
            return
        list_off = (int(smem_bytes) + 15) & ~15
        list_bytes = 4 * (2 + 2 * int(self.ws_m))
        if list_off + list_bytes + 1024 <= int(max_shared_mem):
            self.ws_fc2_in_kernel_finalize = True
            self.ws_fc2_nt_group = nt_group
            self.ws_fc2_n_slices = fc2_n_tiles // nt_group
            self.ws_fc2_arrive_words = fc2_arrive_workspace_words(
                driver_size_m, hidden, tile_fc2
            )
            self._ws_af_list_off = list_off
            self._ws_af_smem_bytes = list_off + list_bytes

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        fc1_lay = self._ws_layout_fc1_fused
        fc1_un = self._ws_layout_fc1_unfused
        return super().__cache_key__ + (
            (
                "fitq2_ws_a16_sm121",
                self.FITQ2_WS_SM121_VERSION,
                self.ws_codes,
                self.ws_lean_decode,
                self.ws_fix_bidir_last,
                self.ws_act_discard_fc1,
                self.ws_af_l2_pin,
                self.ws_a16_coop,
                self.ws_fused_fc1_act,
                self.ws_q_gate_pad,
                self.ws_up_tmp_rows,
                self.ws_up_tmp_bufs,
                self.ws_q_fc1_32x512,
                self.ws_stream_store_fc1,
                self.ws_stream_store_fc2,
                None if fc1_lay is None else (fc1_lay["a_stages"], fc1_lay["bc_stages"], fc1_lay["bc_slot"]),
                None if fc1_un is None else (fc1_un["a_stages"], fc1_un["bc_stages"], fc1_un["bc_slot"], fc1_un["s_slot"]),
                (self._ws_layout_default["a_stages"], self._ws_layout_default["bc_stages"]),
                *self._ws_af_cache_key(),
                self.full_rotation_output_dtype,
                self.broadcast_svh,
            ),
        )

    def _ws_set_phase(self, is_fc1: bool):
        super()._ws_set_phase(is_fc1)
        if not hasattr(self, "ws_a16_coop"):
            return
        # Prevent ptxas unrolling mixed-pair FC2 K-loops (avoids spills across all I).
        if not is_fc1 and not self.ws_is_flat:
            self.ws_pair_header_k = True
        self.ws_cur_coop = bool(is_fc1 and self.ws_a16_coop)
        self._ws_cur_a_evict_first = bool(
            (not is_fc1)
            and getattr(self, "ws_fc2_in_kernel_finalize", False)
            and self.ws_af_l2_pin
            and getattr(self, "ws_fc2_n_slices", 1) > 1
        )
        # Apply phase-specific unfused FC1 layout (e.g. a_stages=4 or a16_coop_rotate).
        if (
            is_fc1
            and not self.ws_fused_fc1_act
            and not self.ws_q_fc1_32x512
            and self._ws_layout_fc1_unfused is not None
        ):
            lay = self._ws_layout_fc1_unfused
            self.ws_a_stages = lay["a_stages"]
            self.ws_bc_stages = lay["bc_stages"]
            self.ws_bc_slot = lay["bc_slot"]
            self.ws_s_slot = lay["s_slot"]
            self.ws_a_off = lay["a_off"]
            self.ws_bc_off = lay["bc_off"]
            self.ws_s_off = lay["s_off"]
            self.ws_gate_off = lay["gate_off"]
            self.ws_up_tmp_off = lay["up_tmp_off"]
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
        elif is_fc1 and self.ws_q_fc1_32x512 and self._ws_layout_fc1_32x512 is not None:
            self.ws_bc_slot = self._ws_layout_fc1_32x512["bc_slot"]
            self.ws_s_slot = 0
        elif is_fc1 and self.ws_fused_fc1_act and self._ws_layout_fc1_fused is not None:
            self.ws_bc_slot = self._ws_layout_fc1_fused.get("bc_slot", self.ws_bc_slot_default)
            self.ws_s_slot = 0
        else:
            self.ws_bc_slot = self._ws_layout_default.get("bc_slot", self.ws_bc_slot_default)
            self.ws_s_slot = 0
        # FC2 rows must stay in L2 (no streaming stores) when arrive-finalize is active.
        if hasattr(self, "_ws_af_stream_store"):
            self.ws_stream_store = self._ws_af_stream_store and (
                is_fc1 or not self.ws_fc2_in_kernel_finalize
            )
            self.ws_cur_stream_store = (
                self.ws_stream_store_fc1
                if is_fc1
                else (self.ws_stream_store_fc2 and not self.ws_fc2_in_kernel_finalize)
            )

    @cute.jit
    def _ws_last_block(self, block_expert_ids: cute.Tensor, rb: Int32, route_blocks: Int32):
        """Mark the LAST-visited block of every expert evict-first even under bidirectional claims."""
        if cutlass.const_expr(not self.ws_fix_bidir_last or self.ws_sub_shift > 0 or not self.ws_bidir_claim):
            return super()._ws_last_block(block_expert_ids, rb, route_blocks)
        cur_e = block_expert_ids[rb].to(Int32)
        half = route_blocks >> Int32(1)
        last = Int32(1)
        if rb < half:
            if rb + Int32(1) < route_blocks and block_expert_ids[rb + Int32(1)].to(Int32) == cur_e:
                last = Int32(0)
        else:
            if rb > Int32(0) and block_expert_ids[rb - Int32(1)].to(Int32) == cur_e:
                last = Int32(0)
        return last

    @cute.jit
    def _ws_issue_a(
        self,
        k_size: cutlass.Constexpr,
        a_src: cute.Tensor,
        rows: cute.Tensor,
        base: Int32,
        slot: Int32,
        kblock: Int32,
        ptid: Int32,
        bar: Int32,
        row_addresses: cutlass.Constexpr = False,
    ):
        """Stream activated rows with L2::evict_first during multi-slice arrive-finalize FC2."""
        if cutlass.const_expr(not self._ws_cur_a_evict_first):
            super()._ws_issue_a(k_size, a_src, rows, base, slot, kblock, ptid, bar, row_addresses)
            return
        c = ptid & Int32(15)
        r0 = ptid >> Int32(4)
        pos = (c & Int32(8)) | ((c & Int32(7)) ^ r0)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        dst_base = a_slot + r0 * Int32(256) + pos * Int32(16)
        a_src_base = get_ptr_as_int64(a_src, Int64(kblock) * Int64(128))
        evict_pol = create_l2_evict_first_policy()
        for i in cutlass.range_constexpr(self.ws_m // 8):
            row_off = rows[i]
            if row_off >= Int32(0):
                dst = dst_base + Int32(2048 * i)
                src_addr = a_src_base + Int64(row_off) * Int64(2)
                _cp_async4_l2hint(dst, src_addr, evict_pol)
        _cp_async_mbar_arrive_noinc(bar)

    @cute.jit
    def _ws_rotate_block(self, base: Int32, slot: Int32, valid: Int32, suh_w, ptid: Int32):
        """Run in-tile rotation and fence before bar_a_full when a_stages differs from unfenced.json."""
        super()._ws_rotate_block(base, slot, valid, suh_w, ptid)
        bar_diff = self.ws_bar_a_full - self.ws_bar_a_raw
        expected = 16 if self.ws_fused_fc1_act else 24
        if cutlass.const_expr(bar_diff != expected):
            _fence_proxy_async_shared_cta()

    @cute.jit
    def _ws_fc2_finalize_unit(
        self,
        token: Int32,
        h128: Int32,
        fc2_buf: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        down_svh: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
    ):
        """Lean 4-wide fc2_buf batched finalize: hides L2/DRAM latency of 4 routes
        while keeping only 8 fc2 regs live (defers svh load + weight shuffle into
        the compute loop -> 0 spills across all 7 flats and all 11 pairs)."""
        topk = self.top_k
        hidden = self.hidden_size
        lane = _lane_id_volatile()
        evict_pol = create_l2_evict_first_policy()
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        col0 = h128 * Int32(128) + lane * Int32(4)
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
        batch = self._ws_af_batch
        r0 = Int32(0)
        while r0 < Int32(topk):
            # Issue all `batch` coherent fc2_buf loads together (only 2*batch regs live).
            fc2_rows = []
            for i in cutlass.range_constexpr(batch):
                r = r0 + Int32(i)
                v_r = Int32((valid_mask >> Uint32(r)) & Uint32(1))
                row_r = (Int64(token) * Int64(topk) + Int64(r)) * Int64(hidden) + Int64(col0)
                p01, p23 = _ld_relaxed_gpu_v2_u32_l2hint_pred(
                    get_ptr_as_int64(fc2_buf, row_r), v_r, evict_pol
                )
                fc2_rows.append((p01, p23))
            # Load down_svh per route right before H128 (H128 shuffles hide svh L1/L2 latency).
            for i in cutlass.range_constexpr(batch):
                r = r0 + Int32(i)
                v_r = Int32((valid_mask >> Uint32(r)) & Uint32(1))
                if cutlass.const_expr(self.broadcast_svh):
                    s_r = Int64(col0)
                else:
                    ex_r = cute.arch.shuffle_sync(my_expert, r)
                    s_r = Int64(ex_r) * Int64(hidden) + Int64(col0)
                sp01, sp23 = _ld_global_nc_v2_u32_pred(get_ptr_as_int64(down_svh, s_r), v_r)
                p01, p23 = fc2_rows[i]
                v0, v1 = f16x2_to_f32x2(p01)
                v2, v3 = f16x2_to_f32x2(p23)
                h0, h1, h2, h3 = self.driver._had128_quad_branchless(
                    v0, v1, v2, v3, sg0, sg1, sg2, sg3, sg4
                )
                s0, s1 = f16x2_to_f32x2(sp01)
                s2, s3 = f16x2_to_f32x2(sp23)
                w_r = cute.arch.shuffle_sync(my_weight, r)
                acc0 = acc0 + (h0 * s0) * w_r
                acc1 = acc1 + (h1 * s1) * w_r
                acc2 = acc2 + (h2 * s2) * w_r
                acc3 = acc3 + (h3 * s3) * w_r
            r0 += Int32(batch)

        if cutlass.const_expr(self.AF_DISCARD):
            fc2_aligned = (
                (get_ptr_as_int64(fc2_buf, Int64(0)) & Int64(127)) == Int64(0)
            ).to(Int32)
            for i in cutlass.range_constexpr((2 * topk + 31) // 32):
                li = lane + Int32(32 * i)
                r_d = li >> Int32(1)
                v_d = Int32(0)
                if li < Int32(2 * topk):
                    v_d = Int32((valid_mask >> Uint32(r_d)) & Uint32(1)) & fc2_aligned
                line = (
                    (Int64(token) * Int64(topk) + Int64(r_d)) * Int64(hidden)
                    + Int64(h128 * Int32(128))
                    + Int64((li & Int32(1)) * Int32(64))
                )
                _discard_l2_line_pred(get_ptr_as_int64(fc2_buf, line), v_d)

        out_base = Int64(token) * Int64(hidden) + Int64(col0)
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

    @cute.jit
    def _ws_store_fc2_rows(
        self,
        active: cutlass.Constexpr,
        acc,
        tid: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: Float32,
        fc2_buf: cute.Tensor,
        row_scales: Int64,
    ):
        """Exact FP16 store of tile rows to fc2_buf (optionally pinned in L2 via evict_last)."""
        if cutlass.const_expr(not self.ws_af_l2_pin):
            super()._ws_store_fc2_rows(active, acc, tid, hdr, nt, valid, scale, fc2_buf, row_scales)
            return
        lane = _lane_id_volatile()
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        mb_count = self.ws_mb
        col = nt * Int32(self.ws_n) + cw * Int32(32) + Int32(8) * q
        sc_base = cw * Int32(32) + Int32(2) * q
        pin_pol = _create_l2_evict_last_policy()
        fitq_sc = []
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = self._fitq_load_pair(row_scales, (sc_base + Int32(8 * w_idx)).to(Int64))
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
                            fc2_buf, Int64(route) * Int64(self.hidden_size) + Int64(col)
                        )
                        st_global_v4_u32_l2hint(
                            out_ptr, Uint32(w[0]), Uint32(w[1]), Uint32(w[2]), Uint32(w[3]), pin_pol
                        )

    def _ws_next_claim(
        self,
        is_fc1,
        j,
        nclaimed,
        cta,
        grid,
        total_tiles,
        claim_base,
        counter_addr,
        ptid,
        packed_route_indices,
        live,
        n_tiles,
        block_expert_ids,
        descriptor_map,
        tier0_num_experts,
        tier1_num_experts,
        tier0_lo_experts,
        tier1_lo_experts,
        tier0_hi_experts,
        tier1_hi_experts,
    ):
        if not is_fc1 and self.ws_fc2_in_kernel_finalize:
            return self._ws_next_claim_fc2_af(
                j,
                nclaimed,
                total_tiles // n_tiles,
                self.ws_fc2_nt_group,
                n_tiles,
                claim_base,
                counter_addr,
                ptid,
                block_expert_ids,
                descriptor_map,
                tier0_num_experts,
                tier1_num_experts,
                tier0_lo_experts,
                tier1_lo_experts,
            )
        return W4A16MixedTrellisWSKernel._ws_next_claim(
            self,
            is_fc1,
            j,
            nclaimed,
            cta,
            grid,
            total_tiles,
            claim_base,
            counter_addr,
            ptid,
            packed_route_indices,
            live,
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

    # ------------------------------------------------------------------
    # Unified pipelined K-loop for all 7 FITQ 2.0 codes
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_kloop_fitq2_pipe(
        self,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: Int32,
        acc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
        volatile_lane: cutlass.Constexpr[bool] = False,
        valid: Int32 | None = None,
    ):
        """Pipelined FITQ 2.0 consumer K-loop for all 7 codes (2..5 bits in half steps).

        Uses early ``slot0`` release + ``slot1`` wait at ``q == 3``, decodes the current
        fragment so its raw words die immediately, then prefetches the next fragment's
        raw SMEM words behind up to 16 HMMA instructions.
        """
        kind = self.ws_codes[tier_idx]
        # On mixed-pair arrive-finalize FC2, reading %laneid volatile inside each
        # tier branch keeps LLVM/ptxas from hoisting both tiers' lane plans live.
        lane = _lane_id_volatile() if cutlass.const_expr(volatile_lane) else (tid & Int32(31))
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        mb_count = self.ws_mb
        blocks = k_size >> Int32(7)
        tile_bytes = FITQ2_TILE_BYTES[kind]
        row_bytes = self.ws_n16 * tile_bytes
        lrow = lane & Int32(15)
        lrow7 = lane & Int32(7)
        lchunk = lane >> Int32(4)

        jj_count = self.ws_jj
        t_off = cw * Int32(jj_count * tile_bytes)
        plan = fitq2_lane_plan(lane, kind, lean=self.ws_lean_decode, tile_off=t_off)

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

            # Prefetch q = 0, jj = 0 raw SMEM words.
            w_cur = fitq2_load_words(bc0, plan, kind)

            for q in cutlass.range_constexpr(8):
                chain = (q % 4) // 2
                c = Int32(2 * q) + lchunk
                pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                a_addr_q = a_row_base + pos * Int32(16)
                a_regs = []
                for mb in cutlass.range_constexpr(active):
                    a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
                for jj in cutlass.range_constexpr(jj_count):
                    b_frag = fitq2_decode_words(w_cur, plan, kind, interleave=False)
                    if cutlass.const_expr(q == 3 and jj + 1 == jj_count):
                        # Release slot0 immediately (w_cur already consumed), run all HMMAs
                        # for (q=3, jj=last) to hide slot1 TMA latency AND free b_frag regs,
                        # then wait for slot1 and prefetch (q=4, jj=0).
                        _fence_proxy_async_shared_cta()
                        _mbar_arrive(
                            base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES)
                        )
                        self._ws_mma_step(active, mb_count, chain, jj, acc, a_regs, b_frag)
                        _mbar_wait(
                            base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                            ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                        )
                        w_cur = fitq2_load_words(bc1, plan, kind)
                    else:
                        if cutlass.const_expr(jj + 1 < jj_count or q < 7):
                            next_q = q + (jj + 1) // jj_count
                            bc_n = bc0 if cutlass.const_expr(next_q < 4) else bc1
                            disp = Int32(
                                (next_q % 4) * row_bytes + ((jj + 1) % jj_count) * tile_bytes
                            )
                            w_cur = fitq2_load_words(bc_n + disp, plan, kind)
                        self._ws_mma_step(active, mb_count, chain, jj, acc, a_regs, b_frag)

            _fence_proxy_async_shared_cta()
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
            step += Int32(8)
            blk += Int32(1)
            b += Int32(1)
        return step, blk

    @cute.jit
    def _ws_kloop_a16_pair(
        self,
        is_fc1: cutlass.Constexpr,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        live_k: Int32,
        acc,
        base: Int32,
        lut_addr: Int64,
        tid: Int32,
        step: Int32,
        blk: Int32,
    ):
        return self._ws_kloop_fitq2_pipe(tier_idx, active, live_k, acc, base, tid, step, blk)

    @cute.jit
    def _ws_af_kloop(
        self,
        tier: cutlass.Constexpr,
        active: cutlass.Constexpr,
        acc,
        base: Int32,
        lut_addr: Int64,
        tid: Int32,
        step: Int32,
        blk: Int32,
        ti: Int32,
    ):
        return self._ws_kloop_fitq2_pipe(
            tier, active, Int32(self.intermediate_size), acc, base, tid, step, blk
        )

    # ------------------------------------------------------------------
    # Consumers with flat single-tier specialization + Gate 4 fence hygiene
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_consumer(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        base: Int32,
        lut_addr: Int64,
        tid: Int32,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
    ):
        n_acc = 2 * self.ws_mb * self.ws_jj * 2 * 4
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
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
                nt = ld_shared_i32_relaxed(hdr + Int32(8))
                tier = ld_shared_i32_relaxed(hdr + Int32(12))
                scale = ld_shared_f32(hdr + Int32(16))
                row_scales = self._ws_header_row_scales(hdr)
                scale_lane = None
                if cutlass.const_expr(self.ws_gather_scales and not is_fc1):
                    pairs = 8 * self.ws_jj
                    pair = (tid >> Int32(5)) * Int32(pairs) + (tid & Int32(pairs - 1))
                    scale_lane = self._fitq_load_pair(row_scales, Int64(pair) * Int64(2))
                live_k = Int32(k_size)
                if cutlass.const_expr(self.ws_pair_header_k):
                    live_k = ld_shared_i32_relaxed(hdr + Int32(28))
                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = Float32(0.0)
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)
                for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                    if occupied == Int32(active):
                        if cutlass.const_expr(self.ws_is_flat):
                            step, blk = self._ws_kloop_fitq2_pipe(
                                0, active, live_k, acc, base, tid, step, blk, valid=valid
                            )
                        elif tier == Int32(0):
                            step, blk = self._ws_kloop_fitq2_pipe(
                                0, active, live_k, acc, base, tid, step, blk,
                                volatile_lane=not self.ws_lean_decode, valid=valid
                            )
                        else:
                            step, blk = self._ws_kloop_fitq2_pipe(
                                1, active, live_k, acc, base, tid, step, blk,
                                volatile_lane=not self.ws_lean_decode, valid=valid
                            )
                        if cutlass.const_expr(is_fc1 and self.ws_fused_fc1_act):
                            half_tiles = Int32((n_total // 2) // self.ws_n)
                            if nt < half_tiles:
                                self._ws_store_gate(
                                    active, acc, tid, base, valid, scale, row_scales
                                )
                            else:
                                self._ws_store_fused_up(
                                    active, acc, tid, base, hdr, nt - half_tiles, valid,
                                    scale, c_out, intermediate_rotations, row_scales,
                                )
                        else:
                            self._ws_store(
                                active, n_total, acc, tid, hdr, nt, valid, scale, c_out,
                                row_scales, scale_lane=scale_lane,
                            )
                # Fence before releasing tile header slot if offset differs from unfenced.json (0x20).
                if cutlass.const_expr((self.ws_bar_t_empty & 0xFF) != 0x20):
                    _fence_proxy_async_shared_cta()
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)

    @cute.jit
    def _ws_consumer_fc2_af(
        self,
        base: Int32,
        tid: Int32,
        lut_addr: Int64,
        fc2_buf: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        down_svh: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        workspace: cute.Tensor,
    ):
        """Arrive-finalize FC2 consumer with flat single-tier specialization and header-K support."""
        n_acc = 2 * self.ws_mb * 2 * 2 * 4
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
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
                nt = ld_shared_i32_relaxed(hdr + Int32(8))
                tier = ld_shared_i32_relaxed(hdr + Int32(12))
                scale = ld_shared_f32(hdr + Int32(16))
                row_scales = self._ws_header_row_scales(hdr)
                live_k = Int32(self.intermediate_size)
                if cutlass.const_expr(self.ws_pair_header_k):
                    live_k = ld_shared_i32_relaxed(hdr + Int32(28))
                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = Float32(0.0)
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)
                for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                    if occupied == Int32(active):
                        if cutlass.const_expr(self.ws_is_flat):
                            step, blk = self._ws_kloop_fitq2_pipe(
                                0, active, live_k, acc, base, tid, step, blk
                            )
                        elif tier == Int32(0):
                            step, blk = self._ws_kloop_fitq2_pipe(
                                0, active, live_k, acc, base, tid, step, blk, volatile_lane=True
                            )
                        else:
                            step, blk = self._ws_kloop_fitq2_pipe(
                                1, active, live_k, acc, base, tid, step, blk, volatile_lane=True
                            )
                        self._ws_store_fc2_rows(
                            active, acc, tid, hdr, nt, valid, scale, fc2_buf, row_scales,
                        )
                n_done = self._ws_fc2_arrive(base, hdr, tid, ti, valid, nt, workspace)
                if cutlass.const_expr((self.ws_bar_t_empty & 0xFF) != 0x20):
                    _fence_proxy_async_shared_cta()
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                self._ws_fc2_finalize_list(
                    n_done, ti, nt, base, tid, fc2_buf, output_flat, topk_weights,
                    raw_topk_ids, global_to_combined, down_svh, weight_num_experts,
                    route_num_experts,
                )
                ti += Int32(1)

    # ------------------------------------------------------------------
    # Kernel entry points (names preserved for harness.STAGE and unfenced.json)
    # ------------------------------------------------------------------

    @cute.kernel
    def ws_fc1_act_kernel(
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
        raw_topk_ids: cute.Tensor | None = None,
        global_to_combined: cute.Tensor | None = None,
        output_flat: cute.Tensor | None = None,
        route_num_experts: Int32 | None = None,
    ):
        """Fused FC1 + SwiGLU/SiTU + H128, plus inline FC2 arrive-counter init when AF is active."""
        if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            # Run arrive-counter init BEFORE _ws_gemm using all CTA threads so its
            # pointer/id args die completely before the 128-accumulator K-loop starts.
            self._fc2_arrive_init(
                workspace,
                raw_topk_ids,
                global_to_combined,
                output_flat,
                route_num_experts,
                tier0_num_experts + tier1_num_experts,
                active_m,
                Int32(bidx),
                Int32(tidx),
                Int32(gdim),
                self.ws_threads,
            )
        self._ws_gemm(
            True,
            a_src,
            t0_w,
            t1_w,
            t0_global,
            t1_global,
            c_out,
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
        """Arrive-finalize FC2 with unified FITQ 2.0 decoders and L2 discard."""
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
        down_svh_ptr: cute.Pointer | None = None,
        output_ptr: cute.Pointer | None = None,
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
        u0 = Int64(FITQ2_TILE_BYTES[self.ws_codes[0]] // 4)
        u1 = Int64(FITQ2_TILE_BYTES[self.ws_codes[1]] // 4)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        t0_w13 = flat(t0_w13_ptr, tier0_gate * h16 * fc1_n16 * u0)
        t1_w13 = flat(t1_w13_ptr, tier1_gate * h16 * fc1_n16 * u1)
        t0_w2 = flat(t0_w2_ptr, tier0_fc2 * i16 * h16 * u0)
        t1_w2 = flat(t1_w2_ptr, tier1_fc2 * i16 * h16 * u1)
        fc1_cols = Int64(self.driver.fc1_cols)
        t0_w13_global = flat(t0_w13_global_ptr, tier0_gate * fc1_cols)
        t1_w13_global = flat(t1_w13_global_ptr, tier1_gate * fc1_cols)
        t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2 * Int64(self.hidden_size))
        t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2 * Int64(self.hidden_size))
        descriptor_map = flat(descriptor_map_ptr, Int64(3) * total_experts)
        intermediate_rotations = flat(
            intermediate_rotations_ptr,
            total_experts * Int64(3 * self.intermediate_size),
        )
        gate_suh = flat(gate_suh_ptr, total_experts * Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, total_experts * Int64(self.hidden_size))
        trellis_lut = flat(trellis_lut_ptr, Int64(_SQG_XOR_CHEB_T12_LUT_ENTRIES))
        rotation_input = flat(
            rotation_input_ptr, active_m.to(Int64) * Int64(self.hidden_size)
        )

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

        if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
            global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(Int64) + Int64(1))
            topk_weights = flat(topk_weights_ptr, active_m.to(Int64) * Int64(self.top_k))
            svh_rows = Int64(1) if cutlass.const_expr(self.broadcast_svh) else total_experts
            down_svh = flat(down_svh_ptr, svh_rows * Int64(self.hidden_size))
            output_flat = flat(output_ptr, active_m.to(Int64) * Int64(self.hidden_size))

            self._ws_set_phase(True)
            if cutlass.const_expr(self.ws_fused_fc1_act):
                self.ws_fc1_act_kernel(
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
                    raw_topk_ids,
                    global_to_combined,
                    output_flat,
                    route_num_experts,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=[self.ws_threads, 1, 1],
                    min_blocks_per_mp=1,
                    stream=stream,
                )
            else:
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
        else:
            # Non-AF path (e.g. glmf2 cap=4096 where standard FC2 + routed_topk_sum beats AF):
            # still gets fused FC1+Act + unified FITQ 2.0 decoders + fast routed_topk_sum.
            self._ws_set_phase(True)
            if cutlass.const_expr(self.ws_fused_fc1_act):
                self.ws_fc1_act_kernel(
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

            self._ws_set_phase(False)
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

        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words

    @cute.jit
    def _run_activation_ws_discard_fc1(
        self,
        fc1_bf16_flat: cute.Tensor,
        activated_bf16_flat: cute.Tensor,
        rot_scales_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        weight_num_experts: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: Int32,
    ):
        """Chunked H128 + SwiGLU/SiTU + H128 activation with alignment-guarded L2 discard of dead fc1."""
        lane = tid & Int32(31)
        warp_in_cta = tid >> Int32(5)
        warps_per_cta = Int32(self.driver.cta_threads // 32)
        nblk = Int32(self.intermediate_size // 128)
        live_routes = active_m * Int32(self.top_k)
        route_count = packed_route_count[Int32(0)].to(Int32)
        fc1_cols = Int32(self.driver.fc1_cols)
        isz = Int32(self.intermediate_size)
        rot_row = Int32(3 * self.intermediate_size)
        gwarp = cta * warps_per_cta + warp_in_cta
        gw_stride = grid_x * warps_per_cta
        rows_per_unit = 4
        chunks_per_rb = self.driver.moe_block_size // rows_per_unit
        rb_count = route_count // Int32(self.driver.moe_block_size)
        units_per_rb = Int32(chunks_per_rb) * nblk
        total_units = rb_count * units_per_rb
        elem = lane * Int32(4)
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        fc1_base_ptr = get_ptr_as_int64(fc1_bf16_flat, Int64(0))
        act_base_ptr = get_ptr_as_int64(activated_bf16_flat, Int64(0))
        fc1_aligned = ((fc1_base_ptr & Int64(127)) == Int64(0)).to(Int32)
        fc1_cols_i64 = Int64(fc1_cols)
        isz_i64 = Int64(isz)
        unit = gwarp
        while unit < total_units:
            rb = unit // units_per_rb
            rem = unit - rb * units_per_rb
            chunk = rem // nblk
            blk = rem - chunk * nblk
            base_pos = rb * Int32(self.driver.moe_block_size) + chunk * Int32(rows_per_unit)
            row0 = packed_route_indices[base_pos].to(Int32)
            expert = Int32(-1)
            if row0 >= Int32(0) and row0 < live_routes:
                expert = block_expert_ids[rb].to(Int32)
            if expert >= Int32(0) and expert < weight_num_experts:
                col0 = blk * Int32(128) + elem
                col0_i64 = Int64(col0)
                s_base = expert * rot_row + col0
                down = isz + isz
                svg_01, svg_23 = ld_global_nc_v2_u32(
                    get_ptr_as_int64(rot_scales_flat, Int64(s_base))
                )
                svu_01, svu_23 = ld_global_nc_v2_u32(
                    get_ptr_as_int64(rot_scales_flat, Int64(s_base + isz))
                )
                sd_01, sd_23 = ld_global_nc_v2_u32(
                    get_ptr_as_int64(rot_scales_flat, Int64(s_base + down))
                )
                row_cur = row0
                ok_cur = Int32(1)
                g_ptr_init = fc1_base_ptr + (Int64(row0) * fc1_cols_i64 + col0_i64) * Int64(2)
                gp01_cur, gp23_cur = ld_global_nc_v2_u32(g_ptr_init)
                up01_cur, up23_cur = ld_global_nc_v2_u32(g_ptr_init + isz_i64 * Int64(2))

                svg0, svg1 = f16x2_to_f32x2(svg_01)
                svg2, svg3 = f16x2_to_f32x2(svg_23)
                svu0, svu1 = f16x2_to_f32x2(svu_01)
                svu2, svu3 = f16x2_to_f32x2(svu_23)
                sd0, sd1 = f16x2_to_f32x2(sd_01)
                sd2, sd3 = f16x2_to_f32x2(sd_23)
                for r_idx in cutlass.range_constexpr(rows_per_unit):
                    gp01_nxt = Uint32(0)
                    gp23_nxt = Uint32(0)
                    up01_nxt = Uint32(0)
                    up23_nxt = Uint32(0)
                    row_nxt = Int32(0)
                    ok_nxt = Int32(0)
                    if cutlass.const_expr(r_idx + 1 < rows_per_unit):
                        row_nxt = packed_route_indices[base_pos + Int32(r_idx + 1)].to(Int32)
                        ok_nxt = (row_nxt >= Int32(0) and row_nxt < live_routes).to(Int32)
                        rv_safe = cutlass.select_(ok_nxt != Int32(0), row_nxt, Int32(0))
                        g_ptr_nxt = (
                            fc1_base_ptr + (Int64(rv_safe) * fc1_cols_i64 + col0_i64) * Int64(2)
                        )
                        gp01_nxt, gp23_nxt = _ld_global_nc_v2_u32_pred(g_ptr_nxt, ok_nxt)
                        up01_nxt, up23_nxt = _ld_global_nc_v2_u32_pred(
                            g_ptr_nxt + isz_i64 * Int64(2), ok_nxt
                        )
                    if cutlass.const_expr(r_idx == 0) or ok_cur != Int32(0):
                        g0, g1 = f16x2_to_f32x2(gp01_cur)
                        g2, g3 = f16x2_to_f32x2(gp23_cur)
                        u0, u1 = f16x2_to_f32x2(up01_cur)
                        u2, u3 = f16x2_to_f32x2(up23_cur)
                        gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                            self.driver._had128_quad_pair_branchless(
                                g0, g1, g2, g3, u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4
                            )
                        )
                        if lane < Int32(4):
                            is_up = lane >> Int32(1)
                            half_l = lane & Int32(1)
                            d_addr = (
                                fc1_base_ptr
                                + (
                                    Int64(row_cur) * fc1_cols_i64
                                    + Int64(is_up) * isz_i64
                                    + Int64(blk * Int32(128))
                                )
                                * Int64(2)
                                + Int64(half_l * Int32(128))
                            )
                            _discard_l2_line_pred(d_addr, fc1_aligned)
                        ig0, iu0 = self.driver._clamp_swiglu_inputs(gh0 * svg0, uh0 * svu0)
                        ig1, iu1 = self.driver._clamp_swiglu_inputs(gh1 * svg1, uh1 * svu1)
                        ig2, iu2 = self.driver._clamp_swiglu_inputs(gh2 * svg2, uh2 * svu2)
                        ig3, iu3 = self.driver._clamp_swiglu_inputs(gh3 * svg3, uh3 * svu3)
                        if cutlass.const_expr(self.driver.activation_is_situ):
                            beta = Float32(SITU_DEFAULT_BETA)
                            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
                            inv_beta = Float32(1.0 / SITU_DEFAULT_BETA)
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
                        o0, o1, o2, o3 = self.driver._had128_quad_branchless(
                            a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                        )
                        out_ptr = act_base_ptr + (Int64(row_cur) * isz_i64 + col0_i64) * Int64(2)
                        st_global_v2_u32(
                            out_ptr, pack_f32x2_to_f16x2(o0, o1), pack_f32x2_to_f16x2(o2, o3)
                        )
                    if cutlass.const_expr(r_idx + 1 < rows_per_unit):
                        gp01_cur, gp23_cur = gp01_nxt, gp23_nxt
                        up01_cur, up23_cur = up01_nxt, up23_nxt
                        row_cur, ok_cur = row_nxt, ok_nxt
            unit += gw_stride

    @cute.kernel
    def ws_act_kernel(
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
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        total = tier0_num_experts + tier1_num_experts
        if cutlass.const_expr(self.ws_act_discard_fc1):
            self._run_activation_ws_discard_fc1(
                fc1, activated, intermediate_rotations, packed_route_indices,
                block_expert_ids, packed_route_count, total,
                Int32(tidx), Int32(bidx), Int32(gdim), active_m,
            )
        else:
            self.driver._run_activation_ws_chunked(
                fc1, activated, intermediate_rotations, packed_route_indices,
                block_expert_ids, packed_route_count, descriptor_map,
                total, total, Int32(tidx), Int32(bidx), Int32(gdim), active_m,
            )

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
        """Fallback activation launch with arrive-counter setup and L2 discard of dead fc1."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        total = tier0_num_experts + tier1_num_experts
        if cutlass.const_expr(self.ws_act_discard_fc1):
            self._run_activation_ws_discard_fc1(
                fc1, activated, intermediate_rotations, packed_route_indices,
                block_expert_ids, packed_route_count, total,
                Int32(tidx), Int32(bidx), Int32(gdim), active_m,
            )
        else:
            self.driver._run_activation_ws_chunked(
                fc1, activated, intermediate_rotations, packed_route_indices,
                block_expert_ids, packed_route_count, descriptor_map,
                total, total, Int32(tidx), Int32(bidx), Int32(gdim), active_m,
            )
        self._fc2_arrive_init(
            workspace,
            raw_topk_ids,
            global_to_combined,
            output_flat,
            route_num_experts,
            total,
            active_m,
            Int32(bidx),
            Int32(tidx),
            Int32(gdim),
            self.driver.cta_threads,
        )
