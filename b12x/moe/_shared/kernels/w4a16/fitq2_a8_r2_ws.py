"""R2 FITQ 2.0 M=64 WS A8 consumer, epilogues, and unified SM120/SM121 planner.

INT8-prefill-only module used exclusively when ``self._fitq2_r2_a8`` is enabled
(leaves ``fitq_ws_a8.py`` and ``fitq_ws_a8_sm120.py`` base paths untouched for FITQ 1.0
``(4, 1046)``, slots, ``fitq_n64_major``, and ``row_addresses`` merged waves).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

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
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.trellis_codebooks import FITQ_A16_LAYOUTS

from .fitq2_a8_r2_m128 import (
    compute_r2_m128_fc1_layout,
    compute_r2_m128_ws_fc2_layout,
)
from .fitq2_routed import (
    fitq2_a16_unpermute_quad_f16x2,
    fitq2_ws_transpose_4_f16x2,
)
from .fitq_sm120_a8_m128 import _SM120_M128_A8_OVERRIDE
from .fitq_ws_a8_decoders import (
    _a8_rescale_x4,
    _had128_quad_pair_unscaled_branchless,
    _store_mma_rows,
    fitq_a8_decode_pair_s8,
    fitq_a8_decoder_config_tag,
    fitq_a8_load_pair,
    fitq_a8_tier_consts,
)
from .kernel import _lane_bit_sign_f32
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _CLAIM_SLOTS,
    _MAX_BC_STAGES,
    _TILE_STAGES,
    _atom_add_acq_rel_gpu,
    _consumer_bar_sync,
    _consumer_bar_sync_128,
    _fence_proxy_async_shared_cta,
    _grid_x_here,
    _mbar_arrive,
    _mbar_wait,
)
from .ws_a8 import A8_MAGIC_BITS, imma_m16n8k32_s8

_FITQ2_R2_OVERRIDE: ContextVar[dict[str, Any] | None] = ContextVar(
    "b12x_fitq2_r2_override", default=None
)

FITQ2_R2_A8_VERSION = 6


@contextmanager
def fitq2_r2_override(cfg: dict[str, Any] | None) -> Iterator[None]:
    tok = _FITQ2_R2_OVERRIDE.set(dict(cfg) if cfg is not None else None)
    try:
        yield
    finally:
        _FITQ2_R2_OVERRIDE.reset(tok)


def fitq2_r2_config_tag() -> tuple[tuple[str, Any], ...]:
    ovr = _FITQ2_R2_OVERRIDE.get()
    if not ovr:
        return ()
    return tuple(sorted(ovr.items()))


class Fitq2A8R2WSMixin:
    """Mixin implementing the R2 M=64 WS A8 consumer, epilogues, and unified planner."""

    def _r2_init_layouts_and_plan(
        self,
        *,
        driver,
        max_shared_mem: int,
        fc2_ep_rows: int | None,
        route_num_experts: int | None,
        fp16_gate: bool | None = None,
        fc2_pingpong_ep8: bool | None = None,
        coop_fc2: bool | None = None,
        fc1_up_rows: int = 0,
    ) -> None:
        """Compute R2 M=64, M=128, and Coop FC2 layouts & dispatch flags (SM120/SM121)."""
        from .fitq_ws_a8 import _RAW_RING_BYTES

        d = driver
        cc = self.ws_target_cc
        block = int(d.moe_block_size)
        hidden = int(self.hidden_size)
        inter = int(self.intermediate_size)
        tile_fc1, tile_fc2 = self.ws_tiles
        is_gated = bool(d.activation_is_gated)
        max_tw = max(self.ws_tile_words)

        ovr = dict(_FITQ2_R2_OVERRIDE.get() or {})
        m128_ovr = dict(_SM120_M128_A8_OVERRIDE.get() or {})
        self._r2_b_before_a = bool(ovr.get("b_before_a", True))
        self._r2_m64_lean_ovr = ovr.get("m64_lean", None)
        self._r2_m128_lean_ovr = ovr.get("m128_lean", None)
        self._r2_dec_tag = fitq_a8_decoder_config_tag()
        self._r2_ovr_tag = fitq2_r2_config_tag()
        self.ws_wide_tiers = tuple(
            b in FITQ_A16_LAYOUTS and FITQ_A16_LAYOUTS[b].centre2 > 127 for b in self.ws_bits
        )

        def _build_layout(
            tile_n: int,
            *,
            gate_hi_bytes: int = 0,
            gate_lo_bytes: int = 0,
            gate_sc_bytes: int = 0,
            raw_ring_bytes: int = 0,
            fc2_meta_bytes: int = 0,
            want_a: tuple[int, ...] = (4, 3, 2),
        ):
            a_slot = self.ws_a_slot_bytes
            bc_slot = 4 * (tile_n // 16) * 4 * max_tw
            fixed = (
                gate_hi_bytes
                + gate_lo_bytes
                + gate_sc_bytes
                + raw_ring_bytes
                + fc2_meta_bytes
                + _TILE_STAGES * (self.ws_tile_slot + 2 * _BARRIER_BYTES)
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
                return None
            a_off = 0
            bc_off = a_off + chosen_a * a_slot
            raw_off = bc_off + chosen_bc * bc_slot
            gate_hi_off = raw_off + raw_ring_bytes
            gate_lo_off = gate_hi_off + gate_hi_bytes
            gate_sc_off = gate_lo_off + gate_lo_bytes
            fc2_meta_off = gate_sc_off + gate_sc_bytes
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
                "R2 FITQ Trellis WS A8",
                [("all", bar_a_full, claim_off)],
                [("rings + staging + tiles", 0, bar_a_full), ("claim + flags", claim_off, smem_bytes)],
                total=smem_bytes,
            )
            return {
                "a_slot": a_slot,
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

        # 1. M=64 FC1 layout: XOR-swizzled FP16 gate (+ optional 4 KiB up_tmp when stages hold).
        eff_fp16 = ovr.get("fp16_gate", fp16_gate)
        want_fp16_gate = (True if not is_gated else (block >= 64)) if eff_fp16 is None else bool(eff_fp16)
        allow_m64_up_tmp = bool(ovr.get("m64_up_tmp", True))
        self.ws_fp16_gate = False
        self.ws_store_matrix = False
        self.ws_fc1_up_rows = 4
        self.ws_fc1_up_bufs = 0
        self.ws_gate_row_bytes = tile_fc1 * 2
        self._layout_fc1 = None
        if want_fp16_gate:
            if is_gated:
                lay_fp16 = _build_layout(
                    tile_fc1,
                    gate_hi_bytes=block * tile_fc1 * 2,
                    raw_ring_bytes=raw_ring_b,
                    fc2_meta_bytes=0,
                    want_a=want_a_fc1,
                )
                fp16_ok = lay_fp16 is not None
                if fp16_ok and cc == (12, 1) and eff_fp16 is None:
                    lay_s10 = _build_layout(
                        tile_fc1,
                        gate_hi_bytes=block * tile_fc1,
                        gate_lo_bytes=block * (tile_fc1 // 4),
                        gate_sc_bytes=block * (tile_fc1 // 32) * 2,
                        raw_ring_bytes=raw_ring_b,
                        fc2_meta_bytes=4 * tile_fc1 * 2,
                        want_a=want_a_fc1,
                    )
                    if lay_s10 is not None and lay_fp16["bc_stages"] < lay_s10["bc_stages"]:
                        fp16_ok = False
                if fp16_ok:
                    up_bufs = 0
                    if allow_m64_up_tmp:
                        lay_u1 = _build_layout(
                            tile_fc1,
                            gate_hi_bytes=block * tile_fc1 * 2,
                            raw_ring_bytes=raw_ring_b,
                            fc2_meta_bytes=8 * tile_fc1 * 2,
                            want_a=want_a_fc1,
                        )
                        if (
                            lay_u1 is not None
                            and lay_u1["a_stages"] == lay_fp16["a_stages"]
                            and lay_u1["bc_stages"] == lay_fp16["bc_stages"]
                        ):
                            lay_fp16 = lay_u1
                            up_bufs = 1
                    self._layout_fc1 = lay_fp16
                    self.ws_fp16_gate = True
                    self.ws_store_matrix = True
                    self.ws_fc1_up_rows = 8
                    self.ws_fc1_up_bufs = up_bufs
                    self.ws_gate_row_bytes = tile_fc1 * 2
            else:
                self.ws_gate_row_bytes = tile_fc1 * 2 + 64
                if int(fc1_up_rows) <= 0:
                    up_rows = 4
                    auto_up = tile_fc1 == 256
                else:
                    up_rows = 8 if (int(fc1_up_rows) >= 8 and tile_fc1 == 256) else 4
                    auto_up = False
                lay_fp16 = _build_layout(
                    tile_fc1,
                    gate_hi_bytes=0,
                    raw_ring_bytes=raw_ring_b,
                    fc2_meta_bytes=up_rows * self.ws_gate_row_bytes,
                    want_a=want_a_fc1,
                )
                if lay_fp16 is not None and auto_up:
                    lay_u8 = _build_layout(
                        tile_fc1,
                        gate_hi_bytes=0,
                        raw_ring_bytes=raw_ring_b,
                        fc2_meta_bytes=8 * self.ws_gate_row_bytes,
                        want_a=want_a_fc1,
                    )
                    if (
                        lay_u8 is not None
                        and lay_u8["a_stages"] == lay_fp16["a_stages"]
                        and lay_u8["bc_stages"] == lay_fp16["bc_stages"]
                    ):
                        up_rows = 8
                        lay_fp16 = lay_u8
                if lay_fp16 is not None:
                    self._layout_fc1 = lay_fp16
                    self.ws_fp16_gate = True
                    self.ws_store_matrix = False
                    self.ws_fc1_up_rows = up_rows
        if self._layout_fc1 is None:
            self.ws_gate_row_bytes = tile_fc1 * 2
            self._layout_fc1 = _build_layout(
                tile_fc1,
                gate_hi_bytes=(block * tile_fc1) if is_gated else 0,
                gate_lo_bytes=(block * (tile_fc1 // 4)) if is_gated else 0,
                gate_sc_bytes=(block * (tile_fc1 // 32) * 2) if is_gated else 0,
                raw_ring_bytes=raw_ring_b,
                fc2_meta_bytes=4 * tile_fc1 * 2,
                want_a=want_a_fc1,
            )
            if self._layout_fc1 is None:
                raise ValueError(
                    f"R2 FC1 SMEM overflow: tile_n={tile_fc1} max_shared_mem={max_shared_mem}"
                )

        # 2. M=64 FC2 layout: ping-pong 8-row paired-H128 epilogue.
        eff_pp8 = ovr.get("fc2_pingpong_ep8", fc2_pingpong_ep8)
        want_pp8 = (
            (block >= 64 and tile_fc2 in (128, 256) and fc2_ep_rows is None)
            if eff_pp8 is None
            else (bool(eff_pp8) and block >= 64 and tile_fc2 in (128, 256))
        )
        self.ws_fc2_pingpong_ep8 = False
        self.ws_fc2_ep_rows_eff = self.ws_fc2_ep_rows
        self.ws_fc2_ep_bufs = 1
        self._layout_fc2 = None
        if want_pp8:
            lay_pp8 = _build_layout(
                tile_fc2,
                fc2_meta_bytes=2 * 8 * self.ws_fc2_ep_row_bytes,
                want_a=(3, 2),
            )
            pp8_ok = lay_pp8 is not None and lay_pp8["bc_stages"] >= 4
            if pp8_ok and cc == (12, 1) and eff_pp8 is None:
                lay_ep_base = _build_layout(
                    tile_fc2,
                    fc2_meta_bytes=self.ws_fc2_ep_rows * self.ws_fc2_ep_row_bytes,
                    want_a=(4, 3, 2) if self.ws_fc2_ep_rows == 2 else (3, 2),
                )
                if lay_ep_base is not None and lay_pp8["bc_stages"] < lay_ep_base["bc_stages"]:
                    pp8_ok = False
            if pp8_ok:
                self._layout_fc2 = lay_pp8
                self.ws_fc2_pingpong_ep8 = True
                self.ws_fc2_ep_rows_eff = 8
                self.ws_fc2_ep_bufs = 2
        if self._layout_fc2 is None:
            fc2_ep_bytes = self.ws_fc2_ep_rows * self.ws_fc2_ep_row_bytes
            self._layout_fc2 = _build_layout(
                tile_fc2,
                fc2_meta_bytes=fc2_ep_bytes,
                want_a=(4, 3, 2) if self.ws_fc2_ep_rows == 2 else (3, 2),
            )
            if self._layout_fc2 is None:
                raise ValueError(
                    f"R2 FC2 SMEM overflow: tile_n={tile_fc2} max_shared_mem={max_shared_mem}"
                )

        self._ws_set_phase(True)
        self.blocks_per_sm = 1

        # 3. M=128 FC1 & FC2 planning (static planned capacity & geometry only).
        shared_suh_routes = (int(d.size_m) * int(d.top_k)) // max(
            1, int(d.num_experts if route_num_experts is None else route_num_experts)
        )
        m128_min_routes_default = (
            56 if ((cc == (12, 0) and max_tw >= 36) or (cc == (12, 1) and max_tw >= 20)) else 64
        )
        m128_min_routes = int(ovr.get("m128_min_routes", m128_min_routes_default))
        self.ws_m128_fc1_lpt = bool(
            ovr.get(
                "m128_fc1_lpt",
                m128_ovr.get("m128_fc1_lpt", cc == (12, 0) and (inter <= 1024 or max_tw <= 8)),
            )
        )
        self.ws_m128_fc2_lpt = bool(ovr.get("m128_fc2_lpt", False)) and not self.ws_fc2_in_kernel_finalize
        m128_eligible = (
            cc in ((12, 0), (12, 1))
            and is_gated
            and block == 64
            and inter >= 512
            and shared_suh_routes >= m128_min_routes
            and self.ws_prerotate_a8
            and not self.row_addresses
            and not self.ws_fc2_split
        )
        m128_fc1_req = bool(
            ovr.get("m128_fc1", m128_ovr.get("m128_fc1", m128_eligible))
            and self.ws_prerotate_a8
            and not self.row_addresses
            and inter % 256 == 0
        )
        m128_fc2_req = bool(
            ovr.get("m128_fc2", m128_ovr.get("m128_fc2", m128_eligible))
            and not self.ws_fc2_split
            and not self.row_addresses
            and hidden % 256 == 0
        )
        if not is_gated:
            m128_fc1_req = m128_fc2_req = False

        self.ws_m128_fc1 = False
        self._m128_fc1_layout = None
        if (
            cc in ((12, 0), (12, 1))
            and m128_fc1_req
            and self.ws_prerotate_a8
            and not self.row_addresses
            and block == 64
            and inter % 256 == 0
        ):
            m128_fp16_gate = bool(
                ovr.get(
                    "m128_fp16_gate",
                    m128_ovr.get(
                        "fp16_gate",
                        max_tw <= (24 if (cc == (12, 0) or shared_suh_routes >= 72) else 14),
                    ),
                )
            )
            lay_m128_fc1 = compute_r2_m128_fc1_layout(
                block_m=block,
                tile_n=256,
                max_tile_words=max_tw,
                use_fp16_gate=m128_fp16_gate,
                max_shared_mem=int(max_shared_mem),
            )
            if lay_m128_fc1 is not None:
                self.ws_m128_fc1 = True
                self._m128_fc1_layout = lay_m128_fc1
                self.ws_fp16_gate = bool(lay_m128_fc1["use_fp16_gate"])

        self.ws_m128_fc2 = False
        self.ws_m128_ws_fc2 = False
        self._m128_fc2_layout = None
        m128_fc2_slice_ok = (
            (not self.ws_fc2_in_kernel_finalize and self.ws_fc2_n_slices == 1)
            or (self.ws_fc2_in_kernel_finalize and self.ws_fc2_slice_halves % 2 == 0)
        )
        if (
            cc in ((12, 0), (12, 1))
            and m128_fc2_req
            and m128_fc2_slice_ok
            and not self.ws_fc2_split
            and not self.row_addresses
            and block == 64
            and hidden % 256 == 0
        ):
            lay_m128_fc2 = compute_r2_m128_ws_fc2_layout(
                block_m=block,
                tile_n=256,
                max_tile_words=max_tw,
                max_shared_mem=int(max_shared_mem),
            )
            if lay_m128_fc2 is not None:
                self.ws_m128_fc2 = True
                self.ws_m128_ws_fc2 = True
                self._m128_fc2_layout = lay_m128_fc2

        self.ws_coop_fc2 = False
        self._coop_fc2_layout = None

        fc2_smem = (
            self._m128_fc2_layout["smem_bytes"]
            if self.ws_m128_fc2
            else self._layout_fc2["smem_bytes"]
        )
        max_smem = max(
            self._m128_fc1_layout["smem_bytes"] if self.ws_m128_fc1 else self._layout_fc1["smem_bytes"],
            fc2_smem,
        )
        if max_smem > int(max_shared_mem):
            raise ValueError("R2 FitqMixedTrellisWSA8Kernel SMEM exceeds device limit")
        self._ws_max_smem_bytes = max_smem
        self._ws_max_shared_words = (max_smem + 3) // 4
        self.ws_smem_bytes = max_smem
        self.shared_words = self._ws_max_shared_words

    def _r2_cache_key_extra(self) -> tuple[object, ...]:
        extra: list[object] = [
            ("fitq2_r2_a8", FITQ2_R2_A8_VERSION),
            ("fitq2_r2_dec", getattr(self, "_r2_dec_tag", ())),
            ("fitq2_r2_ovr", getattr(self, "_r2_ovr_tag", ())),
        ]
        if self.ws_fp16_gate:
            extra.append(("fp16_xor_gate", self.ws_store_matrix, self.ws_fc1_up_rows, self.ws_fc1_up_bufs))
        if self.ws_fc2_pingpong_ep8:
            extra.append(("fc2_pp8", self.ws_fc2_ep_rows_eff, self.ws_fc2_ep_bufs))
        if self.ws_m128_fc1:
            extra.append((
                "r2_m128_fc1",
                self._m128_fc1_layout["a_stages"],
                self._m128_fc1_layout["bc_stages"],
                self._m128_fc1_layout["use_fp16_gate"],
                self.ws_m128_fc1_lpt,
            ))
        if self.ws_m128_fc2:
            extra.append((
                "r2_m128_fc2",
                self.ws_m128_ws_fc2,
                self._m128_fc2_layout["tile_n"],
                self._m128_fc2_layout["ctas_per_sm"],
                self._m128_fc2_layout["ep_rows"],
                self.ws_m128_fc2_lpt,
            ))
        return tuple(extra)

    # ------------------------------------------------------------------
    # M=64 Consumer K-loop with B-decode-before-A-wait pipelining
    # ------------------------------------------------------------------

    def _r2_m64_use_lean(self, tier_idx: int, active: int) -> bool:
        ovr_val = getattr(self, "_r2_m64_lean_ovr", None)
        if ovr_val is not None:
            return bool(ovr_val)
        return False

    @cute.jit
    def _r2_ws_kloop_q_a8(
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
        kind = self.ws_codes[tier_idx]
        tier_wide = bool(self.ws_wide_tiers[tier_idx])
        tile_bytes = 4 * self.ws_tile_words[tier_idx]
        row_bytes = self.ws_n16 * tile_bytes
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)

        t_off_base = (cw * Int32(2)) * Int32(tile_bytes)
        t_consts = fitq_a8_tier_consts(lane, kind, lean=self._r2_m64_use_lean(tier_idx, active))
        b_before_a = bool(getattr(self, "_r2_b_before_a", True))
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
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)
            if cutlass.const_expr(b_before_a):
                # Overlap (ks=0, jj=0) weight SMEM load + decode with A arrival!
                w_pair = fitq_a8_load_pair(
                    bc0, bc0 + Int32(row_bytes), t_off_base, t_consts, kind
                )
                b0_q0_p, b1_q0_p, b0_q1_p, b1_q1_p = fitq_a8_decode_pair_s8(w_pair, t_consts, kind)
                _mbar_wait(
                    base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                    (blk // Int32(na)) & Int32(1),
                )
            else:
                _mbar_wait(
                    base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                    (blk // Int32(na)) & Int32(1),
                )
                w_pair = fitq_a8_load_pair(
                    bc0, bc0 + Int32(row_bytes), t_off_base, t_consts, kind
                )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)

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
                    if cutlass.const_expr(b_before_a and ks == 0 and jj == 0):
                        b0_q0, b1_q0, b0_q1, b1_q1 = b0_q0_p, b1_q0_p, b0_q1_p, b1_q1_p
                    else:
                        b0_q0, b1_q0, b0_q1, b1_q1 = fitq_a8_decode_pair_s8(w_pair, t_consts, kind)
                    if cutlass.const_expr(jj == 0):
                        t_off_1 = t_off_base + Int32(tile_bytes)
                        w_pair = fitq_a8_load_pair(ra0, ra1, t_off_1, t_consts, kind)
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
                        if cutlass.const_expr(ks < 3):
                            nq0 = 2 * (ks + 1)
                            nq1 = nq0 + 1
                            nra0 = (bc0 if cutlass.const_expr(nq0 < 4) else bc1) + Int32(
                                (nq0 % 4) * row_bytes
                            )
                            nra1 = (bc0 if cutlass.const_expr(nq1 < 4) else bc1) + Int32(
                                (nq1 % 4) * row_bytes
                            )
                            w_pair = fitq_a8_load_pair(nra0, nra1, t_off_base, t_consts, kind)

                    if cutlass.const_expr(ks == 3 and jj == 1):
                        meta_base = a_base + Int32(self.ws_a_payload_bytes)
                        prev_s0 = Float32(0.0)
                        prev_s1 = Float32(0.0)
                        for mb in cutlass.range_constexpr(active):
                            r0 = Int32(16 * mb) + (lane >> Int32(2))
                            r1 = r0 + Int32(8)
                            if cutlass.const_expr(not tier_wide):
                                su0 = ld_shared_u32(meta_base + r0 * Int32(8))
                                su1 = ld_shared_u32(meta_base + r1 * Int32(8))
                            else:
                                su0, ru0 = ld_shared_v2_u32(meta_base + r0 * Int32(8))
                                su1, ru1 = ld_shared_v2_u32(meta_base + r1 * Int32(8))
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
                                if cutlass.const_expr(tier_wide):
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

        return step, blk

    # ------------------------------------------------------------------
    # M=64 XOR-Swizzled FP16 Gate + Optional 4 KiB up_tmp (10 barriers)
    # ------------------------------------------------------------------

    @cute.jit
    def _r2_ws_quad_pack_f16(
        self, acc, fitq_pairs, scale: Float32, mb: cutlass.Constexpr, rh: cutlass.Constexpr,
        b0: Int32, b1: Int32,
    ):
        w = []
        for jj in cutlass.range_constexpr(2):
            o0 = ((mb * 2 + jj) * 2 + 0) * 4 + 2 * rh
            o1 = ((mb * 2 + jj) * 2 + 1) * 4 + 2 * rh
            rs0, rs1, rs2, rs3 = fitq_pairs[jj]
            w.append(pack_f32x2_to_f16x2(acc[o0][0] * (rs0 * scale), acc[o1][0] * (rs1 * scale)))
            w.append(pack_f32x2_to_f16x2(acc[o0 + 1][0] * (rs2 * scale), acc[o1 + 1][0] * (rs3 * scale)))
        if cutlass.const_expr(self.ws_store_matrix):
            return w[0], w[1], w[2], w[3]
        return fitq2_ws_transpose_4_f16x2(w[0], w[1], w[2], w[3], b0, b1)

    @cute.jit
    def _r2_ws_store_gate_fp16_a8(
        self, acc, tid: Int32, base: Int32, valid: Int32, gscale: Float32, gate_row_scales: Int64,
    ):
        from .fitq_ws_a8 import _warp_all_i32

        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        row_bytes = self.ws_gate_row_bytes
        r_stm = lane & Int32(7)
        c16_swz = (cw * Int32(4) + (lane >> Int32(3))) ^ r_stm

        fitq_pairs = []
        sc_col = cw * Int32(32) + Int32(4) * q
        for jj in cutlass.range_constexpr(2):
            rs0, rs1 = self._fitq_load_pair(gate_row_scales, (sc_col + Int32(16 * jj)).to(Int64))
            rs2, rs3 = self._fitq_load_pair(gate_row_scales, (sc_col + Int32(16 * jj + 2)).to(Int64))
            fitq_pairs.append((rs0, rs1, rs2, rs3))

        gate_stm_base = base + Int32(self.ws_gate_hi_off) + c16_swz * Int32(16)
        gate_st_base = base + Int32(self.ws_gate_hi_off) + (cw * Int32(32) + Int32(8) * q) * Int32(2)

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    w0, w1, w2, w3 = self._r2_ws_quad_pack_f16(acc, fitq_pairs, gscale, mb, rh, b0, b1)
                    if cutlass.const_expr(self.ws_store_matrix):
                        r_row = Int32(16 * mb + 8 * rh) + r_stm
                        _store_mma_rows(gate_stm_base + r_row * Int32(row_bytes), w0, w1, w2, w3)
                    else:
                        row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                        if row < valid:
                            st_shared_v4_u32(gate_st_base + row * Int32(row_bytes), w0, w1, w2, w3)

    @cute.jit
    def _r2_ws_act_store_fp16_a8(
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
        from .fitq_ws_a8 import (
            _FITQ_TILE_HEADER_WORDS,
            _fast_sigmoid_f32,
            _had128_quad_unscaled_branchless,
            _warp_all_i32,
        )

        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))

        half_idx = (cw >> Int32(2)) if cutlass.const_expr(self.ws_n == 256) else Int32(0)
        w_in_half = cw & Int32(3)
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
        r_stm = lane & Int32(7)
        up_c16 = (cw * Int32(4) + (lane >> Int32(3))) ^ r_stm
        lane_c16 = half_idx * Int32(16) + (lane >> Int32(1))
        lane_sub8 = (lane & Int32(1)) * Int32(8)
        has_up_tmp = bool(self.ws_fc1_up_bufs == 1)

        fitq_pairs = []
        sc_col = cw * Int32(32) + Int32(4) * q
        for jj in cutlass.range_constexpr(2):
            rs0, rs1 = self._fitq_load_pair(row_scales, (sc_col + Int32(16 * jj)).to(Int64))
            rs2, rs3 = self._fitq_load_pair(row_scales, (sc_col + Int32(16 * jj + 2)).to(Int64))
            fitq_pairs.append((rs0, rs1, rs2, rs3))

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                slab_base = Int32(16 * mb + 8 * rh)
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (slab_base < valid).to(Int32)
                ) != Int32(0):
                    w0, w1, w2, w3 = self._r2_ws_quad_pack_f16(
                        acc, fitq_pairs, scale, mb, rh, b0, b1
                    )
                    if cutlass.const_expr(has_up_tmp):
                        # Dedicated 4 KiB up_tmp (rh=0) alternates with retired gate[0..7] (rh=1):
                        # 10 barriers/tile (vs 16) and zero gate preload registers!
                        up_buf = (
                            base + Int32(self.ws_fc2_meta_off)
                            if cutlass.const_expr(rh == 0)
                            else base + Int32(self.ws_gate_hi_off)
                        )
                        gate_slab = base + Int32(self.ws_gate_hi_off + (16 * mb + 8 * rh) * row_bytes)
                    else:
                        up_buf = base + Int32(self.ws_gate_hi_off + (16 * mb + 8 * rh) * row_bytes)
                        r0_8 = w_in_half
                        r1_8 = w_in_half + Int32(4)
                        g0_01, g0_23 = ld_shared_v2_u32(
                            up_buf + r0_8 * Int32(row_bytes) + (lane_c16 ^ r0_8) * Int32(16) + lane_sub8
                        )
                        g1_01, g1_23 = ld_shared_v2_u32(
                            up_buf + r1_8 * Int32(row_bytes) + (lane_c16 ^ r1_8) * Int32(16) + lane_sub8
                        )
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()

                    _store_mma_rows(
                        up_buf + r_stm * Int32(row_bytes) + up_c16 * Int32(16),
                        w0, w1, w2, w3,
                    )
                    if cutlass.const_expr(self.ws_n == 256):
                        _consumer_bar_sync()
                    else:
                        _consumer_bar_sync_128()

                    for rr in cutlass.range_constexpr(2):
                        r_in_8 = w_in_half + Int32(rr * 4)
                        r_full = slab_base + r_in_8
                        if _warp_all_i32((r_full < valid).to(Int32)) != Int32(0):
                            route = ld_shared_i32_relaxed(
                                hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_full * Int32(4)
                            )
                            if _warp_all_i32((route >= Int32(0)).to(Int32)) != Int32(0):
                                swz_off = (lane_c16 ^ r_in_8) * Int32(16) + lane_sub8
                                if cutlass.const_expr(has_up_tmp):
                                    gp01, gp23 = ld_shared_v2_u32(
                                        gate_slab + r_in_8 * Int32(row_bytes) + swz_off
                                    )
                                else:
                                    gp01 = g0_01 if cutlass.const_expr(rr == 0) else g1_01
                                    gp23 = g0_23 if cutlass.const_expr(rr == 0) else g1_23
                                up01, up23 = ld_shared_v2_u32(
                                    up_buf + r_in_8 * Int32(row_bytes) + swz_off
                                )
                                gp01, gp23 = fitq2_a16_unpermute_quad_f16x2(gp01, gp23, lane)
                                up01, up23 = fitq2_a16_unpermute_quad_f16x2(up01, up23, lane)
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
                    if cutlass.const_expr(has_up_tmp and mb == 0 and rh == 0):
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()
        if cutlass.const_expr(self.ws_n == 256):
            _consumer_bar_sync()
        else:
            _consumer_bar_sync_128()

    @cute.jit
    def _r2_ws_act_store_ungated_fp16_a8(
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
        from .fitq_ws_a8 import (
            _FITQ_TILE_HEADER_WORDS,
            _had128_quad_unscaled_branchless,
            _warp_all_i32,
        )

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
        up_ld_base = up_tmp + half_idx * Int32(256) + lane * Int32(8)

        fitq_pairs = []
        sc_col = cw * Int32(32) + Int32(4) * q
        for jj in cutlass.range_constexpr(2):
            rs0, rs1 = self._fitq_load_pair(row_scales, (sc_col + Int32(16 * jj)).to(Int64))
            rs2, rs3 = self._fitq_load_pair(row_scales, (sc_col + Int32(16 * jj + 2)).to(Int64))
            fitq_pairs.append((rs0, rs1, rs2, rs3))

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    w0, w1, w2, w3 = self._r2_ws_quad_pack_f16(
                        acc, fitq_pairs, scale, mb, rh, b0, b1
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
    # M=64 Ping-Pong 8-Row Paired-H128 FC2 Epilogue
    # ------------------------------------------------------------------

    @cute.jit
    def _r2_ws_store_fc2_pingpong_ep8_a8(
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
        from .fitq_ws_a8 import (
            _FITQ_TILE_HEADER_WORDS,
            _RS_H128,
            _f32_as_u32,
            _had128_quad_unscaled_branchless,
            _warp_all_i32,
        )

        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        row_in_8 = lane >> Int32(2)
        half_idx = (cw >> Int32(2)) if cutlass.const_expr(self.ws_n == 256) else Int32(0)
        w_in_half = cw & Int32(3)
        ep_row_bytes = self.ws_fc2_ep_row_bytes
        buf_bytes = 8 * ep_row_bytes
        ep_tmp = base + Int32(self.ws_fc2_meta_off)
        ep_st_off = cw * Int32(128) + q * Int32(16) + row_in_8 * Int32(ep_row_bytes)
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

        fitq_pairs = []
        sc_col = cw * Int32(32) + Int32(4) * q
        for jj in cutlass.range_constexpr(2):
            rs0, rs1 = self._fitq_load_pair(row_scales, (sc_col + Int32(16 * jj)).to(Int64))
            rs2, rs3 = self._fitq_load_pair(row_scales, (sc_col + Int32(16 * jj + 2)).to(Int64))
            fitq_pairs.append((rs0 * scale, rs1 * scale, rs2 * scale, rs3 * scale))

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                slab_base = Int32(16 * mb + 8 * rh)
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (slab_base < valid).to(Int32)
                ) != Int32(0):
                    buf_base = ep_tmp + Int32(rh * buf_bytes)
                    for jj in cutlass.range_constexpr(2):
                        o0 = ((mb * 2 + jj) * 2 + 0) * 4 + 2 * rh
                        o1 = ((mb * 2 + jj) * 2 + 1) * 4 + 2 * rh
                        sc0, sc1, sc2, sc3 = fitq_pairs[jj]
                        st_shared_v4_u32(
                            buf_base + ep_st_off + Int32(64 * jj),
                            _f32_as_u32(acc[o0][0] * sc0),
                            _f32_as_u32(acc[o1][0] * sc1),
                            _f32_as_u32(acc[o0 + 1][0] * sc2),
                            _f32_as_u32(acc[o1 + 1][0] * sc3),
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
                        sv0, sv1, sv2, sv3 = sv0 * rs, sv1 * rs, sv2 * rs, sv3 * rs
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
                                ha0, ha1, ha2, ha3 = _had128_quad_unscaled_branchless(
                                    u32_as_f32(ua0), u32_as_f32(ua1), u32_as_f32(ua2), u32_as_f32(ua3),
                                    sg0, sg1, sg2, sg3, sg4,
                                )
                                self._m128_fc2_emit_row(
                                    ha0, ha1, ha2, ha3, sv0, sv1, sv2, sv3, wt_a, emax_a, tok_a,
                                    accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                )
                            if do_b != Int32(0):
                                hb0, hb1, hb2, hb3 = _had128_quad_unscaled_branchless(
                                    u32_as_f32(ub0), u32_as_f32(ub1), u32_as_f32(ub2), u32_as_f32(ub3),
                                    sg0, sg1, sg2, sg3, sg4,
                                )
                                self._m128_fc2_emit_row(
                                    hb0, hb1, hb2, hb3, sv0, sv1, sv2, sv3, wt_b, emax_b, tok_b,
                                    accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                )
        if cutlass.const_expr(self.ws_n == 256):
            _consumer_bar_sync()
        else:
            _consumer_bar_sync_128()

    # ------------------------------------------------------------------
    # M=64 R2 Consumer Main Loop
    # ------------------------------------------------------------------

    @cute.jit
    def _r2_ws_consumer_a8(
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
        from .fitq_ws_a8 import _st_global_s32, _st_release_gpu_u32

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
                                if cutlass.const_expr(self.ws_codes[0] == self.ws_codes[1]):
                                    step, blk = self._r2_ws_kloop_q_a8(
                                        0, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                                elif gtier == Int32(0):
                                    step, blk = self._r2_ws_kloop_q_a8(
                                        0, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                                else:
                                    step, blk = self._r2_ws_kloop_q_a8(
                                        1, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                        valid = ld_shared_i32_relaxed(hdr)
                        if cutlass.const_expr(self.ws_fp16_gate):
                            gscale = ld_shared_f32(hdr + Int32(16))
                            lo_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                            hi_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                            grs = lo_grs | (hi_grs << Int64(32))
                            self._r2_ws_store_gate_fp16_a8(acc, tid, base, valid, gscale, grs)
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
                                if cutlass.const_expr(self.ws_codes[0] == self.ws_codes[1]):
                                    step, blk = self._r2_ws_kloop_q_a8(
                                        0, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                                elif utier == Int32(0):
                                    step, blk = self._r2_ws_kloop_q_a8(
                                        0, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                                else:
                                    step, blk = self._r2_ws_kloop_q_a8(
                                        1, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                        valid = ld_shared_i32_relaxed(hdr)
                        nt = ld_shared_i32_relaxed(hdr + Int32(8))
                        uscale = ld_shared_f32(hdr + Int32(36))
                        lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                        hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                        urs = lo_urs | (hi_urs << Int64(32))
                        if cutlass.const_expr(self.ws_fp16_gate):
                            self._r2_ws_act_store_fp16_a8(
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
                                if cutlass.const_expr(self.ws_codes[0] == self.ws_codes[1]):
                                    step, blk = self._r2_ws_kloop_q_a8(
                                        0, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                                elif utier == Int32(0):
                                    step, blk = self._r2_ws_kloop_q_a8(
                                        0, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                                else:
                                    step, blk = self._r2_ws_kloop_q_a8(
                                        1, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                        valid = ld_shared_i32_relaxed(hdr)
                        nt = ld_shared_i32_relaxed(hdr + Int32(8))
                        uscale = ld_shared_f32(hdr + Int32(36))
                        lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                        hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                        urs = lo_urs | (hi_urs << Int64(32))
                        if cutlass.const_expr(self.ws_fp16_gate):
                            self._r2_ws_act_store_ungated_fp16_a8(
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
                            if cutlass.const_expr(self.ws_codes[0] == self.ws_codes[1]):
                                step, blk = self._r2_ws_kloop_q_a8(
                                    0, active, k_size, acc, iacc, base, tid, step, blk
                                )
                            elif dtier == Int32(0):
                                step, blk = self._r2_ws_kloop_q_a8(
                                    0, active, k_size, acc, iacc, base, tid, step, blk
                                )
                            else:
                                step, blk = self._r2_ws_kloop_q_a8(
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
                    if cutlass.const_expr(self.ws_fc2_pingpong_ep8 and self.ws_n in (128, 256)):
                        self._r2_ws_store_fc2_pingpong_ep8_a8(
                            n_total, acc, tid, base, hdr, nt, valid, dscale, drs,
                            down_svh, topk_weights, workspace, accum_shift,
                        )
                    else:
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
                # Fence before releasing tile slot so arbitrary SMEM layouts stay 100% Gate 4 clean.
                _fence_proxy_async_shared_cta()
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)

        if cutlass.const_expr((not is_fc1) and self.ws_fc2_in_kernel_finalize):
            if valid_rbs == Int32(0):
                self._ws_zero_output_a8(n_total, tid, cta, _grid_x_here(), active_m, c_out)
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
                    (cd == _grid_x_here() - Int32(1)).to(Int32),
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

    @cute.jit
    def _r2_launch_fc2(
        self,
        activated,
        t0_w2,
        t1_w2,
        t0_w2_global,
        t1_w2_global,
        output_out,
        down_svh,
        topk_weights,
        fc2_routes,
        fc2_blocks,
        fc2_count,
        descriptor_map,
        tier0_num_experts,
        tier1_num_experts,
        tier0_fc2_experts,
        tier1_fc2_experts,
        fc2_m,
        workspace,
        accum_shift,
        grid_x,
        stream,
    ):
        """Launch R2 FC2 (M=128 WS-TMA vs M=64 WS)."""
        fc2_weights = (t0_w2, t1_w2, t0_w2_global, t1_w2_global)
        fc2_experts = (
            descriptor_map, tier0_num_experts, tier1_num_experts, tier0_fc2_experts, tier1_fc2_experts,
        )
        if cutlass.const_expr(self.ws_m128_fc2):
            fc2_lay = self._m128_fc2_layout
            ws_m128 = (workspace[0], workspace[1], workspace[2], workspace[3], output_out)
            self.m128_fc2_a8_kernel(
                activated, *fc2_weights, down_svh, topk_weights,
                fc2_routes, fc2_blocks, fc2_count, *fc2_experts, fc2_m, ws_m128, accum_shift,
            ).launch(
                grid=(grid_x * Int32(fc2_lay["ctas_per_sm"]), 1, 1),
                block=[fc2_lay["threads"], 1, 1],
                min_blocks_per_mp=fc2_lay["ctas_per_sm"],
                stream=stream,
            )
        else:
            self.ws_fc2_a8_kernel(
                activated, *fc2_weights, output_out, down_svh, topk_weights,
                fc2_routes, fc2_blocks, fc2_count, *fc2_experts, fc2_m, workspace, accum_shift,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
