"""WS INT8 prefill (FITQ WS A8) for any set of up to four FITQ 2.0 codes per MoE layer (#1053 ticket (c)).

One class binary per (arch, geometry, width class, tile order, planner options) serves every layer whose codes lie in
the class menu. The compiled entry has the slot ABI of ticket (b) (:mod:`.fitq2_slots`): per slot ``s`` the six tier
pointers ``t{s}_*``, the code ``tier{s}_code`` (the planner marker, e.g. 20125) and the counts
``tier{s}_{gate,up,fc2}_experts``; one ``total_experts = E`` (descriptor ``slot << bits | local``, ``3 x E``;
``E``-row rotations); then the fused-reduce tail ``down_svh_ptr, output_ptr, accum_shift`` of the paired WS A8 entry.
Absent slots (code 0, counts 0) bind the shared sentinel guard.

Per tile:

- producer: ``d = descriptor[row][combined]``, ``slot = d >> bits``, ``local = d & mask`` (the stock decode), then the
  slot's tile words, weight base, row-scale base, output unit and counts by uniform selects over the four slots'
  kernel parameters (:meth:`_WsA8SlotsMixin._slot_pick`); the tile header's tier words carry the slot's runtime code;
- consumer: at each unrolled site (projection pass x active row blocks) ONE K-loop call per menu code, chosen by a
  balanced uniform-branch tree over the class menu sorted by marker (K-loop factoring, ticket (p) RESULTS.md section
  4); the default leaf (a code outside the menu, including the absent code 0) executes ``trap``. Host validation makes
  it unreachable. Each body gets an opaque copy of ``tid`` / ``base`` (no lane constant is CSE'd across bodies).

Each body is the paired kernel's K loop keyed by a menu index instead of a tier, so an expert's bits equal the paired
program's wherever that program runs the same kernel family (the FP32 order depends only on K). The producer, the two
consumers and the SM120 cooperative FC2 kernel are the stock methods copied with small edits marked ``[slots]``; the
paired classes stay untouched (they remain the comparators and the default route until the switch-over, ticket (g)).

Width classes (ticket (p) RESULTS.md section 4, signed off by agy and codex): ``M`` = fq0p5 .. fq4,
``X`` = the whole ladder (#1477: the classes L and H are gone). A layer runs the smallest class holding all
its codes. Shared rings are sized by the class's widest tile. ``ws_wide`` (the ``2 * dot - row_sum`` recovery of
fq5 and fq5p5, with A-side row sums) exists only in class X and only in those codes' bodies.

Kernel families (as the paired planner picks them):

- SM120 (:class:`FitqWsA8SlotsSM120`): C6's SM120 base (FP16 gate staging, ping-pong FC2 epilogue) with the #1052
  low-code decode hooks. The cooperative 3-CTA/SM FC2 stays in classes whose menu holds fq2 / fq3, with bodies for
  those codes; the host launches it when every slot code is fq2, fq3 or absent (capacity >= 1024, as the paired
  program), else the WS FC2.
- SM121, and SM120 with the shared FC1 rotation (:class:`FitqWsA8SlotsGeneric`): the generic WS A8 kernel.

Ragged expert width (``ragged=True``, #1537): every expert has its own intermediate width ``128 * n_blocks`` (0 = no
neuron on this rank), read from the bound ``ragged_map`` (:func:`.fitq2_slots.ragged_map_words`). An expert computes
what the uniform program computes for a layer of that width (with the same fixed-point shift):

- a claimed tile is dead when its N tile lies beyond the expert's width (FC1) or the expert has no block (FC2); the
  claim skips it exactly as it skips a tile of an expert that is not routed, so the three cursors stay in step;
- an FC1 tile of 256 neurons in which the expert ends is fetched and stored for its first half only;
- FC2 runs the expert's own K128 blocks (tile header word 48) and fetches nothing beyond them. An expert without a
  block adds nothing to the token accumulators, which is +0.0 after the finalize;
- the SM120 cooperative FC2 is not used (the WS FC2 runs instead, same bits).
Launches do not depend on the widths. ``ragged=False`` programs are byte-identical to those before #1537.
"""
from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, Uint32, dsl_user_op

from b12x._lib.intrinsics import (
    f16x2_to_f32x2,
    get_ptr_as_int64,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_shared_i32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x.moe._shared.trellis_codebooks import FITQ_A16_LAYOUTS, fitq_stored_width

from .fitq2_lowbit_sm120 import FitqMixedTrellisSM120LowWSA8Kernel
from .fitq2_routed_a8_decode import A8R_RAGGED_MASK, A8R_RAGGED_SHIFT
from .fitq2_routed import fitq2_n64_major_tile_offset_u32
from .fitq_sm120_a8_coop import compute_coop_fc2_a8_layout
from .fitq_ws_a8 import (
    FitqMixedTrellisWSA8Kernel,
    _RAW_SLAB_BYTES,
    _RS_H128,
    _asm,
    _f32_as_u32,
    _had128_quad_unscaled_branchless,
    _st_global_s32,
    _st_release_gpu_u32,
    _warp_all_i32,
    fitq_ws_a8_code,
)
from .fitq_ws_a8_sm120 import FitqMixedTrellisSM120WSA8Kernel
from .kernel import _lane_bit_sign_f32
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _TILE_STAGES,
    _atom_add_acq_rel_gpu,
    _consumer_bar_sync,
    _consumer_bar_sync_128,
    _cp_async_u32_pred,
    _grid_x_here,
    _mbar_arrive,
    _mbar_wait,
    _st_relaxed_gpu_u32,
)

WS8S_VERSION = 1
WS8S_RAGGED_VERSION = 1   # in the cache key of ragged programs only: ragged=False programs keep their keys
WS8S_SLOTS = 4
WS8S_ABSENT_CODE = 0
# Planner markers (the slot ABI's runtime code ids) of every code the WS A8 K loops decode.
WS8S_MARKERS: dict[str, int] = {
    "fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175, "fq2": 2020,
    "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235, "fq4": 4, "fq4p5": 10345, "fq5": 1035,
    "fq5p5": 10355, "fq6": 1046,
}
# Width classes (ticket (p) RESULTS.md section 4): M up to fq4, X the whole ladder (#1477: L and H are gone).
WS8S_CLASSES: dict[str, tuple[str, ...]] = {
    "M": ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4"),
    "X": ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5",
          "fq5", "fq5p5", "fq6"),
}
WS8S_CLASS_ORDER = ("M", "X")
# Codes with a body in the SM120 cooperative FC2.
WS8S_COOP_CODES = ("fq2", "fq3")
# Stored-width aliases of the k8 markers (read as their code; refused where the canonical marker is required).
_STORED_ALIASES = {2: "fq2", 3: "fq3", 6: "fq6"}


def ws8s_marker_kind(marker: int) -> str:
    """FITQ 2.0 kind of a planner marker with a WS A8 body (stored widths 2 / 3 / 6 read as fq2 / fq3 / fq6)."""
    m = int(marker)
    for kind, key in WS8S_MARKERS.items():
        if key == m:
            return kind
    if m in _STORED_ALIASES:
        return _STORED_ALIASES[m]
    raise ValueError(f"WS INT8 prefill slots: {marker!r} is not the marker of a FITQ 2.0 code with a WS A8 body")


def ws8s_canonical_kind(code: int, where: str) -> str:
    """Kind of a slot code that must be its canonical marker: the stored-width aliases 2 / 3 / 6 are refused (the
    dispatch tree holds the markers 2020 / 2030 / 1046)."""
    kind = ws8s_marker_kind(code)
    if int(code) != WS8S_MARKERS[kind]:
        raise ValueError(f"{where}: code {int(code)} is the stored-width alias of {kind}; use its marker "
                         f"{WS8S_MARKERS[kind]}")
    return kind


def ws8s_class_menu(slot_class: str) -> tuple[int, ...]:
    """Markers of a class menu, in width order."""
    if slot_class not in WS8S_CLASSES:
        raise ValueError(f"WS INT8 prefill slots: unknown class {slot_class!r} (expected one of {WS8S_CLASS_ORDER})")
    return tuple(WS8S_MARKERS[k] for k in WS8S_CLASSES[slot_class])


def ws8s_class_for(markers) -> str:
    """The smallest class whose menu holds every given code."""
    kinds = {ws8s_marker_kind(m) for m in markers}
    if not kinds:
        raise ValueError("WS INT8 prefill slots: a layer needs at least one code")
    for name in WS8S_CLASS_ORDER:
        if kinds <= set(WS8S_CLASSES[name]):
            return name
    raise AssertionError("class X holds every WS A8 code")


@dsl_user_op
def _ws8s_trap(*, loc=None, ip=None):
    """The dispatch trees' default leaf: a slot code outside the menu (unreachable after bind validation)."""
    llvm.inline_asm(
        None, [], "trap;", "", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _opaque_i32(v, *, loc=None, ip=None):
    """A volatile copy of ``v``: values a code body derives from it are neither CSE'd with another body's nor hoisted
    above the dispatch (ticket (p): without it the bodies' lane constants share one live range and spill)."""
    return Int32(_asm(T.i32(), [Int32(v).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,r",
                      side_effects=True, loc=loc, ip=ip))


def _surrogate_pair(menu_tiers):
    """The class's narrowest and widest tier: the stock constructor sizes the shared rings by the widest tile and
    accepts this pair."""
    words = [int(t.trellis_tile_u32) for t in menu_tiers]
    return menu_tiers[words.index(min(words))], menu_tiers[words.index(max(words))]


class _WsA8SlotsMixin:
    """Slot table, code dispatch, slot-ABI GEMM kernels and the host entry, shared by both kernel families."""

    def _slots_setup(self, menu_tiers, slot_class: str, ragged: bool = False) -> None:
        # Ragged expert width (#1537): the ragged forms replace three methods on this instance only, so a program
        # with ragged=False traces exactly the code it traced before.
        self.ragged = bool(ragged)
        self._rag_dead = None
        if self.ragged:
            self._ws_tile_meta = self._ws_tile_meta_ragged
            self._ws_weight_row = self._ws_weight_row_ragged
            self._quantize_and_store_a8_warp = self._quantize_and_store_ragged
        if slot_class not in WS8S_CLASSES:
            raise ValueError(f"WS INT8 prefill slots: unknown class {slot_class!r}")
        menu = ws8s_class_menu(slot_class)
        if len(menu_tiers) != len(menu) or any(
                int(t.trellis_bits) != fitq_stored_width(m) for t, m in zip(menu_tiers, menu)):
            raise ValueError(f"WS INT8 prefill slots: class {slot_class} needs one tier per menu code {menu}")
        if self.row_addresses:
            raise ValueError("WS INT8 prefill slots build no row-address programs")
        self.slot_class = slot_class
        self.menu = menu
        self.kinds = WS8S_CLASSES[slot_class]
        self.menu_tiers = tuple(menu_tiers)
        # Per-menu-code tables (the paired kernel's per-tier tables, indexed by menu position).
        self.ws_bits = tuple(int(t.trellis_bits) for t in menu_tiers)
        self.ws_tile_words = tuple(int(t.trellis_tile_u32) for t in menu_tiers)
        self.ws_codes = tuple(fitq_ws_a8_code(t.fc1.fitq_code, int(t.trellis_bits)) for t in menu_tiers)
        self.ws_q_kinds = tuple(t.fc1.fitq_code for t in menu_tiers)
        self.menu_static_units = tuple(
            None if t.fc1.fitq_q else (float(t.fc1.fitq_output_unit), float(t.fc2.fitq_output_unit))
            for t in menu_tiers
        )
        self.menu_wide = tuple(
            bool(b in FITQ_A16_LAYOUTS and FITQ_A16_LAYOUTS[b].centre2 > 127) for b in self.ws_bits
        )
        # fq5 (H, X) and fq5p5 (X): the body recovers the odd centre from A-side row sums (FC1 prerotation and the FC1
        # epilogue's FC2 quantization store them; the other bodies read only the scale).
        self.ws_wide = any(self.menu_wide)
        self.ws_needs_row_sum = self.ws_wide
        self.ws_store_fc2_row_sum = self.ws_store_fc2_row_sum or self.ws_needs_row_sum
        # Balanced dispatch: menu indices ordered by marker (the runtime code id).
        self.dispatch_order = tuple(sorted((m, ci) for ci, m in enumerate(self.menu)))
        if max(self.ws_tile_words) * 4 * 4 * (self.ws_tiles[0] // 16) > self._layout_fc1["bc_slot"]:
            raise AssertionError("WS INT8 prefill slots: the FC1 ring slot is narrower than the class's widest tile")

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            ("fitq2_slots_ws_a8", WS8S_VERSION, WS8S_SLOTS, self.slot_class, self.menu,
             bool(getattr(self, "ws_coop_fc2", False))),
        ) + ((("ragged", WS8S_RAGGED_VERSION),) if self.ragged else ())

    # ------------------------------------------------------------------ slot table (kernel-parameter selects)
    def _slot_bind(self, ws, gs, codes, b0s, b1s, ragged_map=None, total_experts=None):
        """Bind the four slots' weight / row-scale bases, codes and counts (``b0``: gate or down, ``b1``: up) for the
        kernel being traced; tile words come from the code by uniform selects over the menu (0 for an absent slot,
        whose counts are 0, so no tile of it is ever claimed). Ragged: also the map and its row stride ``E``."""
        tw = []
        for s in range(WS8S_SLOTS):
            w = Int32(0)
            for ci in range(len(self.menu)):
                w = Int32(cutlass.select_(codes[s] == Int32(self.menu[ci]), Int32(self.ws_tile_words[ci]), w))
            tw.append(w)
        self._slot = dict(
            w=[get_ptr_as_int64(t, Int64(0)) for t in ws], g=[get_ptr_as_int64(t, Int64(0)) for t in gs],
            code=list(codes), b0=list(b0s), b1=list(b1s), tw=tw,
        )
        if self.ragged:
            self._slot["rag"] = (get_ptr_as_int64(ragged_map, Int64(0)), total_experts)

    # ------------------------------------------------------------------ ragged expert width (#1537)
    def _rag_word(self, row, combined):
        """The expert's ``offset << 12 | n_blocks`` word of one projection row (the descriptor's index)."""
        base, total = self._slot["rag"]
        return Int32(ld_global_nc_u32(base + (Int64(row) * Int64(total) + Int64(combined)) * Int64(4)))

    def _rag_units(self, is_fc1, c_units, word):
        """K64 weight units of the tile the weight cursor is on: the expert's own count in a ragged FC2."""
        if self.ragged and not is_fc1:
            return (word & Int32(A8R_RAGGED_MASK)) * Int32(2)
        return c_units

    def _rag_blocks(self, is_fc1, blocks_per_tile, word):
        """K128 blocks of a tile: the expert's own count in a ragged FC2."""
        if self.ragged and not is_fc1:
            return word & Int32(A8R_RAGGED_MASK)
        return blocks_per_tile

    def _rag_half(self, nt, word):
        """1 when the expert ends inside FC1 tile ``nt`` of 256 neurons (only its first 128 exist)."""
        return ((nt * Int32(2) + Int32(1)) == (word & Int32(A8R_RAGGED_MASK))).to(Int32)

    def _rag_extra(self, is_fc1, nt, word):
        """The tile header's ragged word (offset 48): FC2 the expert's K128 blocks, FC1 with 256-neuron tiles the
        half-tile flag; ``None`` (no word) otherwise."""
        if not self.ragged:
            return None
        if not is_fc1:
            return word & Int32(A8R_RAGGED_MASK)
        return self._rag_half(nt, word) if self.ws_n == 256 else None

    def _rag_local(self, is_fc1, gl, ul):
        """The slot-local expert of an FC2 tile (its row-scale index): a ragged tile carries it in ``ul``."""
        return ul if (self.ragged and not is_fc1) else gl

    def _rag_kb(self, hdr):
        """K128 blocks of the FC2 tile at ``hdr`` for the consumer's K loop (``None``: the constant of the layer)."""
        return ld_shared_i32_relaxed(hdr + Int32(48)) if self.ragged else None

    def _rag_mark_dead(self, tid, hdr):
        """Before an FC1 epilogue: note whether this warp holds the half of a 256-neuron tile that does not exist
        (warps 4..7 of a half tile). Such a warp reads its row scales from the live half and stores nothing."""
        self._rag_dead = None
        if self.ragged and self.ws_n == 256:
            half = ld_shared_i32_relaxed(hdr + Int32(48))
            self._rag_dead = ((tid >> Int32(5)) >= Int32(4)).to(Int32) & (half != Int32(0)).to(Int32)

    def _rag_rs(self, row_scales):
        """A row-scale address for the warp noted by :meth:`_rag_mark_dead`: a dead-half warp gets the live half's."""
        if self._rag_dead is None:
            return row_scales
        return row_scales - Int64(self._rag_dead) * Int64(128 * 4)

    def _c_issue(self, is_fc1, base, slot, cu, wrow0, wstride, row_bytes, last, nt, word):
        """Issue one K64 weight unit; a ragged FC1 tile of 256 neurons in which the expert ends fetches one half."""
        if self.ragged and is_fc1 and self.ws_n == 256:
            self._ws_issue_bc_half(base, slot, cu, wrow0, wstride, row_bytes, last, self._rag_half(nt, word))
        else:
            self._ws_issue_bc(base, slot, cu, wrow0, wstride, row_bytes, last)

    @cute.jit
    def _quantize_and_store_ragged(
        self, h0: Float32, h1: Float32, h2: Float32, h3: Float32, lane: Int32, odd: Int32, src_lane: Int32,
        q_dst: Int64, meta_addr: Int64, route: Int32, topk_weights_base: Int64, tok_exp_base: Int64,
        stream_store: cutlass.Constexpr, route_weight=None,
    ):
        """The stock INT8 quantise-and-store of one warp, skipped by a warp of the half that does not exist: no
        activation, no block scale and no token exponent is written for it."""
        if cutlass.const_expr(self._rag_dead is None):
            type(self)._quantize_and_store_a8_warp(
                self, h0, h1, h2, h3, lane, odd, src_lane, q_dst, meta_addr, route, topk_weights_base, tok_exp_base,
                stream_store, route_weight,
            )
        else:
            if self._rag_dead == Int32(0):
                type(self)._quantize_and_store_a8_warp(
                    self, h0, h1, h2, h3, lane, odd, src_lane, q_dst, meta_addr, route, topk_weights_base,
                    tok_exp_base, stream_store, route_weight,
                )

    @cute.jit
    def _ws_tile_meta_ragged(
        self, is_fc1: cutlass.Constexpr, t: Int32, n_tiles: Int32, block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor, tier0_num_experts: Int32, tier1_num_experts: Int32, tier0_lo_experts: Int32,
        tier1_lo_experts: Int32, tier0_hi_experts: Int32, tier1_hi_experts: Int32,
    ):
        """The stock tile decode for ragged widths. A tile is dead (slot -1, so every claim skips it) when its expert
        is not routed, has no block, or (FC1) ends before the tile. In place of the slot-local expert it returns the
        expert's ragged word: FC1 ``(gate word, up word)``, FC2 ``(down word, slot-local expert)``."""
        rb = t // n_tiles
        nt = t - rb * n_tiles
        combined = block_expert_ids[rb].to(Int32)
        total = tier0_num_experts + tier1_num_experts
        gt = Int32(-1)
        gl = Int32(0)
        ut = Int32(-1)
        ul = Int32(0)
        if cutlass.const_expr(is_fc1):
            t1, _l1 = self._ws_proj_tier(combined, Int32(1), tier0_hi_experts, tier1_hi_experts, descriptor_map, total)
            t0 = t1
            if cutlass.const_expr(self.driver.activation_is_gated):
                t0, _l0 = self._ws_proj_tier(
                    combined, Int32(0), tier0_lo_experts, tier1_lo_experts, descriptor_map, total
                )
            if t0 >= Int32(0) and t1 >= Int32(0):
                w1 = self._rag_word(Int32(1), combined)
                if nt * Int32(self.ws_n // 128) < (w1 & Int32(A8R_RAGGED_MASK)):
                    gt = t0
                    ut = t1
                    ul = w1
                    gl = w1
                    if cutlass.const_expr(self.driver.activation_is_gated):
                        gl = self._rag_word(Int32(0), combined)
        else:
            dt, dl = self._ws_proj_tier(combined, Int32(2), tier0_lo_experts, tier1_lo_experts, descriptor_map, total)
            if dt >= Int32(0):
                gt = dt
                ut = dt
                gl = self._rag_word(Int32(2), combined)
                ul = dl
        return rb, nt, combined, gt, gl, ut, ul

    @cute.jit
    def _ws_weight_row_ragged(
        self, is_fc1: cutlass.Constexpr, n_total: cutlass.Constexpr, k_size: cutlass.Constexpr, nt: Int32,
        proj: Int32, local: Int32, tier: Int32, t0_w: cute.Tensor, t1_w: cute.Tensor, tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
    ):
        """:meth:`_ws_weight_row` for ragged widths: ``local`` is the expert's ragged word. Its tiles are the uniform
        layout of a layer of width ``128 * n_blocks``, ``offset`` blocks into the slot's region (one block of a
        projection = ``8 * H/16`` tiles; an up plane's offset includes the gate planes, so ``proj`` is not used)."""
        words = self._slot_pick(tier, *self._slot["tw"])
        wbase = self._slot_w(tier)
        tile_u32 = words.to(Int64)
        row_bytes = Int32(self.ws_n16 * 4) * words
        h16 = self.hidden_size // 16
        e16 = Int64((local & Int32(A8R_RAGGED_MASK)) * Int32(8))            # the expert's own I_e / 16
        base_tiles = Int64(local >> Int32(A8R_RAGGED_SHIFT)) * Int64(8 * h16)
        local_n16 = Int64(nt) * Int64(self.ws_n16)
        if cutlass.const_expr(self.fitq_n64_major):
            # [N/64, K/16, 4]: FC1 groups are whole (K = hidden); FC2 groups hold the expert's own K16 rows.
            k_rows = Int64(h16) if cutlass.const_expr(is_fc1) else e16
            first = (local_n16 >> Int64(2)) * k_rows * Int64(4)
            stride_u32 = k_rows * Int64(4) * tile_u32
        elif cutlass.const_expr(is_fc1):
            first = local_n16                                               # [K/16, I_e/16]
            stride_u32 = e16 * tile_u32
        else:
            first = local_n16                                               # [I_e/16, H/16]
            stride_u32 = Int64(h16) * tile_u32
        return wbase + (base_tiles + first) * tile_u32 * Int64(4), stride_u32 * Int64(4), row_bytes

    def _slot_pick(self, s, v0, v1, v2, v3):
        """Uniform 4-way select of one slot's value."""
        t = type(v0)
        return t(cutlass.select_(
            s == Int32(3), v3, cutlass.select_(s == Int32(2), v2, cutlass.select_(s == Int32(1), v1, v0))))

    def _slot_code(self, s):
        return self._slot_pick(s, *self._slot["code"])

    def _slot_w(self, s):
        return self._slot_pick(s, *self._slot["w"])

    def _slot_g(self, s):
        return self._slot_pick(s, *self._slot["g"])

    @cute.jit
    def _slot_unit_of(self, code: Int32, g: Int64, is_fc1: cutlass.Constexpr):
        """Output unit of a slot: its code's static unit (fq4, fq6), else the Q half-unit header before its table."""
        u = Float32(0.0)
        static = Int32(0)
        for ci in cutlass.range_constexpr(len(self.menu)):
            if cutlass.const_expr(self.menu_static_units[ci] is not None):
                hit = code == Int32(self.menu[ci])
                u = Float32(cutlass.select_(hit, Float32(self.menu_static_units[ci][0 if is_fc1 else 1]), u))
                static = Int32(cutlass.select_(hit, Int32(1), static))
        if static == Int32(0):
            u = ld_global_nc_f32(g - Int64(4))
        return u

    def _slot_unit(self, s: int, is_fc1):
        return self._slot_unit_of(self._slot["code"][s], self._slot["g"][s], is_fc1)

    def _slot_unit_dyn(self, s, is_fc1):
        return self._slot_unit_of(self._slot_code(s), self._slot_g(s), is_fc1)

    def _slot_row_scales(self, is_fc1, n_total, s, local, nt, proj):
        """Row-scale address of (slot, local expert, N tile, projection): the slot's table holds its gate planes then
        its up planes (``b0`` = the slot's gate count), as ``_ws_fitq_row_scales_proj`` for one tier."""
        g = self._slot_g(s)
        if self.ragged and is_fc1:
            # ``local`` is the ragged word: one value per neuron, ``128 * offset`` into the slot's table.
            return g + (Int64(local >> Int32(A8R_RAGGED_SHIFT)) * Int64(128) + Int64(nt) * Int64(self.ws_n)) * Int64(4)
        if is_fc1 and self.driver.activation_is_gated:
            half = Int64(n_total // 2)
            plane = self._slot_pick(s, *self._slot["b0"]).to(Int64) * half
            index = Int64(proj) * plane + Int64(local) * half + Int64(nt) * Int64(self.ws_n)
        else:
            index = Int64(local) * Int64(n_total) + Int64(nt) * Int64(self.ws_n)
        return g + index * Int64(4)

    @cute.jit
    def _ws_proj_tier(
        self, combined: Int32, row: Int32, bound0: Int32, bound1: Int32, descriptor_map: cute.Tensor,
        total_experts: Int32,
    ):
        """The stock descriptor decode with slot ``0..3`` bounded by the slot's count for the row (gate / down:
        ``b0``, up: ``b1``); returns (-1, 0) for an unrouted expert. ``bound0`` / ``bound1`` are unused."""
        tier = Int32(-1)
        local = Int32(0)
        if combined >= Int32(0) and combined < total_experts:
            descriptor = descriptor_map[Int64(row) * Int64(total_experts) + Int64(combined)].to(Int32)
            if descriptor >= Int32(0):
                d_tier = descriptor >> Int32(self.descriptor_bits)
                d_local = descriptor & Int32((1 << self.descriptor_bits) - 1)
                lim = Int32(cutlass.select_(
                    row == Int32(1), self._slot_pick(d_tier, *self._slot["b1"]),
                    self._slot_pick(d_tier, *self._slot["b0"]),
                ))
                if d_tier < Int32(WS8S_SLOTS) and d_local < lim:
                    if cutlass.const_expr(self.ragged):
                        # An expert without a block on this rank has no tile: it reads and adds nothing.
                        if (self._rag_word(row, combined) & Int32(A8R_RAGGED_MASK)) != Int32(0):
                            tier = d_tier
                            local = d_local
                    else:
                        tier = d_tier
                        local = d_local
        return tier, local

    @cute.jit
    def _ws_weight_row(
        self,
        is_fc1: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        nt: Int32,
        proj: Int32,
        local: Int32,
        tier: Int32,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
    ):
        """The stock weight-row address (both tile orders) with the tile words, weight base and gate count read from
        the slot table (``tier`` is the slot; the tier arguments are unused)."""
        words = self._slot_pick(tier, *self._slot["tw"])
        wbase = self._slot_w(tier)
        gate_count = self._slot_pick(tier, *self._slot["b0"])
        tile_u32 = words.to(Int64)
        row_bytes = Int32(self.ws_n16 * 4) * words
        if cutlass.const_expr(self.fitq_n64_major):
            k16_total = Int64(k_size // 16)
            if cutlass.const_expr(is_fc1 and self.driver.activation_is_gated):
                half_n16 = Int64(n_total // 32)
                local_n16 = Int64(nt) * Int64(self.ws_n16)
                proj_expert_u32 = k16_total * half_n16 * tile_u32
                plane_u32 = gate_count.to(Int64) * proj_expert_u32
                first_u32 = (
                    Int64(proj) * plane_u32
                    + Int64(local) * proj_expert_u32
                    + fitq2_n64_major_tile_offset_u32(
                        Int64(0), local_n16, k_size // 16, n_total // 32, tile_u32
                    )
                )
            else:
                n16_total = Int64(n_total // 16)
                local_n16 = Int64(nt) * Int64(self.ws_n16)
                first_u32 = (
                    Int64(local) * k16_total * n16_total * tile_u32
                    + fitq2_n64_major_tile_offset_u32(
                        Int64(0), local_n16, k_size // 16, n_total // 16, tile_u32
                    )
                )
            stride_u32 = k16_total * Int64(4) * tile_u32
        elif cutlass.const_expr(is_fc1 and self.driver.activation_is_gated):
            half_n16 = Int64(n_total // 32)
            local_n16 = Int64(nt) * Int64(self.ws_n16)
            proj_expert_u32 = Int64(k_size // 16) * half_n16 * tile_u32
            plane_u32 = gate_count.to(Int64) * proj_expert_u32
            first_u32 = (
                Int64(proj) * plane_u32 + Int64(local) * proj_expert_u32 + local_n16 * tile_u32
            )
            stride_u32 = half_n16 * tile_u32
        else:
            n16_total = Int64(n_total // 16)
            first_u32 = (
                Int64(local) * Int64(k_size // 16) * n16_total * tile_u32
                + Int64(nt) * Int64(self.ws_n16) * tile_u32
            )
            stride_u32 = n16_total * tile_u32
        return wbase + first_u32 * Int64(4), stride_u32 * Int64(4), row_bytes

    # ------------------------------------------------------------------ producer
    # Copied from fitq_ws_a8.FitqMixedTrellisWSA8Kernel._ws_producer_a8 with the asserted edits of gen_fitq2_slots_ws_a8.py (marked [slots]).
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
        workspace,
    ):
        lane = ptid & Int32(31)
        fc1_gated = is_fc1 and self.driver.activation_is_gated
        n_tiles = Int32((n_total // 2) // self.ws_n if fc1_gated else n_total // self.ws_n)
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
        total_tiles = route_blocks * n_tiles
        live = active_m * Int32(self.top_k)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks_per_tile = Int32(k_size // 128)
        c_units = Int32(k_size // 64)
        n_projs = 2 if fc1_gated else 1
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
        counter_addr = self._ws_claim_addr(workspace)
        claim = (cta, grid, route_blocks, n_tiles, claim_base, counter_addr, ptid)
        nclaimed = Int32(0)

        # Weight cursor prologue (nc K64 units ahead across gate -> up -> next tile).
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
            clast = self._ws_last_block(block_expert_ids, crb, route_blocks)

        bc_issued = Int32(0)
        for i in cutlass.range_constexpr(nc):
            if ct < total_tiles:
                if ptid == Int32(0):
                    self._c_issue(is_fc1, base, Int32(i), cu, cwrow0, cwstride, crow_bytes, clast, cnt, cgl)
                bc_issued += Int32(1)
                cu += Int32(1)
                if cu == self._rag_units(is_fc1, c_units, cgl):
                    cu = Int32(0)
                    if cutlass.const_expr(fc1_gated):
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
                                clast = self._ws_last_block(block_expert_ids, crb, route_blocks)
                    else:
                        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                            self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                        )
                        if ct < total_tiles and ptid == Int32(0):
                            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt, t0_w, t1_w,
                                tier0_lo_experts, tier1_lo_experts,
                            )
                            clast = self._ws_last_block(block_expert_ids, crb, route_blocks)

        use_direct_int8 = (not is_fc1) or self.ws_prerotate_a8
        # [slots] Per-slot output units: the static unit of the slot's code (fq4, fq6), else the Q half-unit header
        # four bytes before the slot's row-scale table (the sentinel guard carries one for absent slots).
        su0 = self._slot_unit(0, is_fc1)
        su1 = self._slot_unit(1, is_fc1)
        su2 = self._slot_unit(2, is_fc1)
        su3 = self._slot_unit(3, is_fc1)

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
                    if ab == self._rag_blocks(is_fc1, blocks_per_tile, _agl):
                        ab = Int32(0)
                        if cutlass.const_expr(fc1_gated):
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
                gscale = self._slot_pick(dgt, su0, su1, su2, su3)
                uscale = self._slot_pick(dut, su0, su1, su2, su3)
                grs = Int64(0)
                urs = Int64(0)
                if ptid == Int32(0):
                    grs = self._slot_row_scales(  # [slots] the slot's row-scale table
                        is_fc1, n_total, dgt, self._rag_local(is_fc1, dgl, dul), dnt, 0
                    )
                    if cutlass.const_expr(is_fc1):
                        urs = self._slot_row_scales(is_fc1, n_total, dut, dul, dnt, 1)  # [slots] the slot's row-scale table
                # [slots] The header's tier words carry the slot's runtime code (the consumer's dispatch key).
                self._ws_publish_tile(
                    base, ti, dvalid, drb, dnt, self._slot_code(dgt), self._slot_code(dut), gscale, uscale, grs, urs,
                    packed_route_indices, live, ptid, dcomb, False, self._rag_extra(is_fc1, dnt, dgl),
                )
                ti += Int32(1)
                for _p in cutlass.range_constexpr(n_projs):
                    b = Int32(0)
                    while b < self._rag_blocks(is_fc1, blocks_per_tile, dgl):
                        if blk >= Int32(1):
                            if ct < total_tiles:
                                fill = bc_issued % Int32(nc)
                                if ptid == Int32(0):
                                    _mbar_wait(
                                        base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                        ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                    )
                                    self._c_issue(
                                        is_fc1, base, fill, cu, cwrow0, cwstride, crow_bytes, clast, cnt, cgl
                                    )
                                bc_issued += Int32(1)
                                cu += Int32(1)
                                if cu == self._rag_units(is_fc1, c_units, cgl):
                                    cu = Int32(0)
                                    if cutlass.const_expr(fc1_gated):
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
                                                clast = self._ws_last_block(
                                                    block_expert_ids, crb, route_blocks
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
                                            clast = self._ws_last_block(
                                                block_expert_ids, crb, route_blocks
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
                                if ab == self._rag_blocks(is_fc1, blocks_per_tile, _agl):
                                    ab = Int32(0)
                                    if cutlass.const_expr(fc1_gated):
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
                                    self._c_issue(
                                        is_fc1, base, fill, cu, cwrow0, cwstride, crow_bytes, clast, cnt, cgl
                                    )
                                bc_issued += Int32(1)
                                cu += Int32(1)
                                if cu == self._rag_units(is_fc1, c_units, cgl):
                                    cu = Int32(0)
                                    if cutlass.const_expr(fc1_gated):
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
                                                clast = self._ws_last_block(
                                                    block_expert_ids, crb, route_blocks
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
                                            clast = self._ws_last_block(
                                                block_expert_ids, crb, route_blocks
                                            )
                        blk += Int32(1)
                        b += Int32(1)
                jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                    is_fc1, jd, nclaimed, *claim, *meta
                )
        else:
            # Mode B (SM121): coalesced 128B+128B L2::128B double-buffered cp.async raw BF16
            # + _a8_rot16_h2 (prefetched prescaled suh, zero drain across gate->up)!
            a_src_base = get_ptr_as_int64(a_src, Int64(0))
            raw_base0 = base + Int32(self.ws_raw_off)
            raw_base1 = raw_base0 + Int32(_RAW_SLAB_BYTES)
            r_loc = ptid >> Int32(3)
            chunk = ptid & Int32(7)
            toks = cute.make_rmem_tensor((self.ws_mb,), Int32)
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
                gscale = self._slot_pick(dgt, su0, su1, su2, su3)
                uscale = self._slot_pick(dut, su0, su1, su2, su3)
                grs = Int64(0)
                urs = Int64(0)
                if ptid == Int32(0):
                    grs = self._slot_row_scales(is_fc1, n_total, dgt, dgl, dnt, 0)  # [slots] the slot's row-scale table
                    urs = self._slot_row_scales(is_fc1, n_total, dut, dul, dnt, 1)  # [slots] the slot's row-scale table
                # [slots] The header's tier words carry the slot's runtime code (the consumer's dispatch key).
                self._ws_publish_tile(
                    base, ti, dvalid, drb, dnt, self._slot_code(dgt), self._slot_code(dut), gscale, uscale, grs, urs,
                    packed_route_indices, live, ptid, dcomb, False, self._rag_extra(is_fc1, dnt, dgl),
                )
                ti += Int32(1)
                suh_off = Int64(dcomb) * Int64(k_size) + Int64(chunk * Int32(16))
                gsuh_addr = get_ptr_as_int64(gate_suh, suh_off)
                usuh_addr = get_ptr_as_int64(up_suh, suh_off)
                # Prologue: prefetch slab 0 of kblock 0 AND first suh before K-loop!
                self._ws_cp_async_raw_slab16(
                    raw_base0, a_src_base, toks[0], Int32(0), r_loc, chunk
                )
                cur_buf = Int32(0)
                init_suh_addr = gsuh_addr if cutlass.const_expr(fc1_gated) else usuh_addr
                s0, s1, s2, s3 = ld_global_nc_v4_u32(init_suh_addr)
                s4, s5, s6, s7 = ld_global_nc_v4_u32(init_suh_addr + Int64(16))

                for p_idx in cutlass.range_constexpr(n_projs):
                    suh_base = gsuh_addr if cutlass.const_expr(fc1_gated and p_idx == 0) else usuh_addr
                    ptier0_u = gtier0_u if cutlass.const_expr(fc1_gated and p_idx == 0) else utier0_u
                    b = Int32(0)
                    while b < blocks_per_tile:
                        sw_p = (s0, s1, s2, s3, s4, s5, s6, s7)
                        # Prefetch next kblock's suh (hidden behind mbar_wait + 4 slab rotations!).
                        ns0, ns1, ns2, ns3 = s0, s1, s2, s3
                        ns4, ns5, ns6, ns7 = s4, s5, s6, s7
                        if b + Int32(1) < blocks_per_tile:
                            nxt_addr = suh_base + Int64(b + Int32(1)) * Int64(256)
                            ns0, ns1, ns2, ns3 = ld_global_nc_v4_u32(nxt_addr)
                            ns4, ns5, ns6, ns7 = ld_global_nc_v4_u32(nxt_addr + Int64(16))
                        elif cutlass.const_expr(fc1_gated and p_idx == 0):
                            ns0, ns1, ns2, ns3 = ld_global_nc_v4_u32(usuh_addr)
                            ns4, ns5, ns6, ns7 = ld_global_nc_v4_u32(usuh_addr + Int64(16))

                        a_slot = blk % Int32(na)
                        _mbar_wait(
                            base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES),
                            ((blk // Int32(na)) & Int32(1)) ^ Int32(1),
                        )
                        a_dst = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
                        for s in cutlass.range_constexpr(self.ws_mb):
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
                                if cutlass.const_expr(s + 1 < self.ws_mb):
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
                                    elif cutlass.const_expr(fc1_gated and p_idx == 0):
                                        # Seamless gate->up prefetch (zero drain!)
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
                                    elif cutlass.const_expr(fc1_gated and p_idx == 0):
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], Int32(0), r_loc, chunk
                                        )
                                        issued_next = Int32(1)

                                if issued_next != Int32(0):
                                    cute.arch.cp_async_wait_group(1)
                                else:
                                    cute.arch.cp_async_wait_group(0)
                                # Ensure all 8 threads of each row finished cp.async before reading!
                                cute.arch.sync_warp()
                                self._ws_rot_raw_slab16(
                                    cur_buf_addr, a_dst, Int32(16 * s) + r_loc,
                                    r_loc, chunk, lane, sw_p, ptier0_u,
                                )
                                # Ensure all 8 threads of each row finished reading raw_buf before next cp.async!
                                cute.arch.sync_warp()
                                cur_buf = cur_buf ^ Int32(1)

                        s0, s1, s2, s3 = ns0, ns1, ns2, ns3
                        s4, s5, s6, s7 = ns4, ns5, ns6, ns7
                        # Publish A-slot FIRST so consumer NEVER stalls on ptid==0 bc waits!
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
                                        self._c_issue(
                                            is_fc1, base, fill, cu, cwrow0, cwstride, crow_bytes, clast, cnt, cgl
                                        )
                                    bc_issued += Int32(1)
                                    cu += Int32(1)
                                    if cu == self._rag_units(is_fc1, c_units, cgl):
                                        cu = Int32(0)
                                        if cutlass.const_expr(fc1_gated):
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
                                                    clast = self._ws_last_block(
                                                        block_expert_ids, crb, route_blocks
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
                                                clast = self._ws_last_block(
                                                    block_expert_ids, crb, route_blocks
                                                )
                        blk += Int32(1)
                        b += Int32(1)
                jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                    is_fc1, jd, nclaimed, *claim, *meta
                )

        # End sentinel
        self._ws_publish_tile(
            base, ti, Int32(-1), Int32(0), Int32(0), Int32(0), Int32(0), Float32(0.0), Float32(0.0),
            Int64(0), Int64(0), packed_route_indices, live, ptid, Int32(0), True,
        )
        if cutlass.const_expr(self.ws_dynamic):
            if ptid == Int32(0):
                done_addr = self._ws_claim_addr(workspace) + Int64(4)
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                    _st_relaxed_gpu_u32(counter_addr, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))

    # ------------------------------------------------------------------ code dispatch
    @cute.jit
    def _ws_code_dispatch(
        self,
        lo: cutlass.Constexpr[int],
        hi: cutlass.Constexpr[int],
        code: Int32,
        active: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        acc,
        iacc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
        k_blocks=None,
    ):
        """Balanced uniform-branch tree over ``dispatch_order[lo:hi]`` to one menu code's K loop; the default leaf
        traps. Each body gets an opaque copy of ``base`` and ``tid``. ``k_blocks``: the tile's K128 blocks (ragged FC2)."""
        if cutlass.const_expr(hi - lo == 1):
            if code == Int32(self.dispatch_order[lo][0]):
                step, blk = self._ws_kloop_menu(
                    self.dispatch_order[lo][1], active, k_size, acc, iacc, _opaque_i32(base), _opaque_i32(tid),
                    step, blk, k_blocks,
                )
            else:
                _ws8s_trap()
        else:
            mid = (lo + hi) // 2
            if code < Int32(self.dispatch_order[mid][0]):
                step, blk = self._ws_code_dispatch(
                    lo, mid, code, active, k_size, acc, iacc, base, tid, step, blk, k_blocks)
            else:
                step, blk = self._ws_code_dispatch(
                    mid, hi, code, active, k_size, acc, iacc, base, tid, step, blk, k_blocks)
        return step, blk

    # ------------------------------------------------------------------ slot-ABI GEMM kernels
    @cute.kernel
    def ws_fc1_act_a8_kernel(
        self,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        s0_w: cute.Tensor,
        s0_g: cute.Tensor,
        s1_w: cute.Tensor,
        s1_g: cute.Tensor,
        s2_w: cute.Tensor,
        s2_g: cute.Tensor,
        s3_w: cute.Tensor,
        s3_g: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        total_experts: Int32,
        code0: Int32,
        code1: Int32,
        code2: Int32,
        code3: Int32,
        s0_gate: Int32,
        s1_gate: Int32,
        s2_gate: Int32,
        s3_gate: Int32,
        s0_up: Int32,
        s1_up: Int32,
        s2_up: Int32,
        s3_up: Int32,
        active_m: Int32,
        workspace,
        ragged_map: cute.Tensor | None = None,
    ):
        self._slot_bind((s0_w, s1_w, s2_w, s3_w), (s0_g, s1_g, s2_g, s3_g), (code0, code1, code2, code3),
                        (s0_gate, s1_gate, s2_gate, s3_gate), (s0_up, s1_up, s2_up, s3_up), ragged_map, total_experts)
        # The stock GEMM body; its tier arguments feed only overridden methods (total = total_experts + 0).
        self._ws_gemm_a8(
            True, a_src, a_meta_src, s0_w, s1_w, s0_g, s1_g, c_out, intermediate_rotations, a_src, topk_weights,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map, gate_suh, up_suh,
            total_experts, Int32(0), s0_gate, s1_gate, s0_up, s1_up, active_m, workspace, Int32(0),
        )

    @cute.kernel
    def ws_fc2_a8_kernel(
        self,
        a_src: cute.Tensor,
        s0_w: cute.Tensor,
        s0_g: cute.Tensor,
        s1_w: cute.Tensor,
        s1_g: cute.Tensor,
        s2_w: cute.Tensor,
        s2_g: cute.Tensor,
        s3_w: cute.Tensor,
        s3_g: cute.Tensor,
        c_out: cute.Tensor,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
        code0: Int32,
        code1: Int32,
        code2: Int32,
        code3: Int32,
        s0_down: Int32,
        s1_down: Int32,
        s2_down: Int32,
        s3_down: Int32,
        active_m: Int32,
        workspace,
        accum_shift: Int32,
        ragged_map: cute.Tensor | None = None,
    ):
        self._slot_bind((s0_w, s1_w, s2_w, s3_w), (s0_g, s1_g, s2_g, s3_g), (code0, code1, code2, code3),
                        (s0_down, s1_down, s2_down, s3_down), (s0_down, s1_down, s2_down, s3_down), ragged_map,
                        total_experts)
        self._ws_gemm_a8(
            False, a_src, a_src, s0_w, s1_w, s0_g, s1_g, c_out, a_src, down_svh, topk_weights,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map, a_src, a_src,
            total_experts, Int32(0), s0_down, s1_down, s0_down, s1_down, active_m, workspace, accum_shift,
        )

    # ------------------------------------------------------------------ host entry (slot ABI)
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
        t2_w13_ptr: cute.Pointer,
        t2_w2_ptr: cute.Pointer,
        t2_w13_scales_ptr: cute.Pointer,
        t2_w2_scales_ptr: cute.Pointer,
        t2_w13_global_ptr: cute.Pointer,
        t2_w2_global_ptr: cute.Pointer,
        t3_w13_ptr: cute.Pointer,
        t3_w2_ptr: cute.Pointer,
        t3_w13_scales_ptr: cute.Pointer,
        t3_w2_scales_ptr: cute.Pointer,
        t3_w13_global_ptr: cute.Pointer,
        t3_w2_global_ptr: cute.Pointer,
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
        total_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
        tier0_code: cutlass.Int32,
        tier1_code: cutlass.Int32,
        tier2_code: cutlass.Int32,
        tier3_code: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier2_gate_experts: cutlass.Int32,
        tier3_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier2_up_experts: cutlass.Int32,
        tier3_up_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        tier2_fc2_experts: cutlass.Int32,
        tier3_fc2_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        down_svh_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        accum_shift: cutlass.Int32,
        ragged_map_ptr: cute.Pointer | None = None,
    ):
        """Slot ABI (the scale / LUT pointers, ``fc2`` and the split-K scratch are unused, as in the paired WS A8
        entry). The launches follow the paired ``_launch``: input prerotation, FC1 + act + INT8, FC2 direct reduce.
        Ragged programs (#1537) take ``ragged_map_ptr`` (``int32[3 * E]``, :func:`.fitq2_slots.ragged_map_words`)."""
        experts64 = Int64(total_experts)
        h16 = Int64(self.hidden_size // 16)
        i16 = Int64(self.intermediate_size // 16)
        wmax = Int64(max(self.ws_tile_words))
        is_gated = self.driver.activation_is_gated

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        slot_ptrs = (
            (t0_w13_ptr, t0_w2_ptr, t0_w13_global_ptr, t0_w2_global_ptr),
            (t1_w13_ptr, t1_w2_ptr, t1_w13_global_ptr, t1_w2_global_ptr),
            (t2_w13_ptr, t2_w2_ptr, t2_w13_global_ptr, t2_w2_global_ptr),
            (t3_w13_ptr, t3_w2_ptr, t3_w13_global_ptr, t3_w2_global_ptr),
        )
        codes = (tier0_code, tier1_code, tier2_code, tier3_code)
        gate_counts = (tier0_gate_experts, tier1_gate_experts, tier2_gate_experts, tier3_gate_experts)
        up_counts = (tier0_up_experts, tier1_up_experts, tier2_up_experts, tier3_up_experts)
        fc2_counts = (tier0_fc2_experts, tier1_fc2_experts, tier2_fc2_experts, tier3_fc2_experts)
        w13s = []
        w2s = []
        g13s = []
        g2s = []
        for s in cutlass.range_constexpr(WS8S_SLOTS):
            n13 = (
                Int64(gate_counts[s]) + Int64(up_counts[s])
                if cutlass.const_expr(is_gated)
                else Int64(up_counts[s])
            )
            p13 = cutlass.select_(n13 < Int64(1), Int64(1), n13)
            n2 = Int64(fc2_counts[s])
            p2 = cutlass.select_(n2 < Int64(1), Int64(1), n2)
            # Views sized by the widest menu tile: extents only, every access is bounded by the slot's counts.
            w13s.append(flat(slot_ptrs[s][0], p13 * h16 * i16 * wmax))
            w2s.append(flat(slot_ptrs[s][1], p2 * i16 * h16 * wmax))
            g13s.append(flat(slot_ptrs[s][2], p13 * Int64(self.intermediate_size)))
            g2s.append(flat(slot_ptrs[s][3], p2 * Int64(self.hidden_size)))
        descriptor_map = flat(descriptor_map_ptr, Int64(3) * experts64)
        rag_tail = ()
        if cutlass.const_expr(self.ragged):
            rag_tail = (flat(ragged_map_ptr, Int64(3) * experts64),)
        rot_mult = 3 if is_gated else 2
        intermediate_rotations = flat(intermediate_rotations_ptr, experts64 * Int64(rot_mult * self.intermediate_size))
        suh_rows = Int64(1) if cutlass.const_expr(self.broadcast_suh) else experts64
        gate_suh = flat(gate_suh_ptr, suh_rows * Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, suh_rows * Int64(self.hidden_size))
        svh_rows = Int64(1) if cutlass.const_expr(self.broadcast_svh) else experts64
        down_svh = flat(down_svh_ptr, svh_rows * Int64(self.hidden_size))
        output_out = flat(output_ptr, active_m.to(Int64) * Int64(self.hidden_size))
        topk_weights = flat(topk_weights_ptr, active_m.to(Int64) * Int64(self.top_k))
        rotation_input = flat(rotation_input_ptr, active_m.to(Int64) * Int64(self.hidden_size))

        fc1_a_src = rotation_input
        fc1_meta_src = fc1
        if cutlass.const_expr(self.ws_prerotate_a8):
            global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(Int64))
            if cutlass.const_expr(self.ws_shared_rot):
                self.ws_token_quant_rot16_a8_kernel(
                    rotation_input, rotation_gate, fc1, gate_suh, active_m,
                ).launch(grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1), block=[256, 1, 1], stream=stream)
            elif cutlass.const_expr(self.broadcast_suh):
                self.ws_token_prerotate_a8_kernel(
                    rotation_input, rotation_gate, fc1, gate_suh, up_suh, active_m,
                ).launch(grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1), block=[256, 1, 1], stream=stream)
            else:
                self.ws_route_prerotate_a8_kernel(
                    rotation_input, rotation_gate, fc1, gate_suh, up_suh, raw_topk_ids, global_to_combined,
                    route_num_experts, total_experts, active_m,
                ).launch(grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1), block=[256, 1, 1], stream=stream)
            fc1_a_src = rotation_gate

        workspace = self._ws_launch_args(workspace, workspace)
        self._ws_set_phase(True)
        self.ws_fc1_act_a8_kernel(
            fc1_a_src, fc1_meta_src, w13s[0], g13s[0], w13s[1], g13s[1], w13s[2], g13s[2], w13s[3], g13s[3],
            activated, intermediate_rotations, topk_weights, packed_route_indices, block_expert_ids,
            packed_route_count, descriptor_map, gate_suh, up_suh, total_experts, *codes, *gate_counts, *up_counts,
            active_m, workspace, *rag_tail,
        ).launch(grid=(grid_x, 1, 1), block=[self.ws_threads, 1, 1], min_blocks_per_mp=1, stream=stream)

        self._ws_set_phase(False)
        fc2_slots = (w2s[0], g2s[0], w2s[1], g2s[1], w2s[2], g2s[2], w2s[3], g2s[3])
        if cutlass.const_expr(self.ws_coop_fc2):
            # The cooperative FC2 decodes fq2 / fq3 only: taken when every slot code is one of them or absent.
            coop_ok = Int32(1)
            for s in cutlass.range_constexpr(WS8S_SLOTS):
                hit = (codes[s] == Int32(WS8S_ABSENT_CODE)).to(Int32)
                for ii in cutlass.range_constexpr(len(self.coop_dispatch_order)):
                    hit = hit | (codes[s] == Int32(self.coop_dispatch_order[ii][0])).to(Int32)
                coop_ok = coop_ok & hit
            if coop_ok != Int32(0):
                fc2_lay = self._coop_fc2_layout
                self.coop_fc2_a8_kernel(
                    activated, *fc2_slots, down_svh, topk_weights, packed_route_indices, block_expert_ids,
                    packed_route_count, descriptor_map, total_experts, *codes, *fc2_counts, active_m, workspace,
                    accum_shift,
                ).launch(
                    grid=(grid_x * Int32(fc2_lay["ctas_per_sm"]), 1, 1), block=[fc2_lay["threads"], 1, 1],
                    min_blocks_per_mp=fc2_lay["ctas_per_sm"], stream=stream,
                )
            else:
                self._ws_launch_fc2_slots(
                    activated, fc2_slots, output_out, down_svh, topk_weights, packed_route_indices,
                    block_expert_ids, packed_route_count, descriptor_map, total_experts, codes, fc2_counts, active_m,
                    workspace, accum_shift, grid_x, stream, rag_tail,
                )
        else:
            self._ws_launch_fc2_slots(
                activated, fc2_slots, output_out, down_svh, topk_weights, packed_route_indices, block_expert_ids,
                packed_route_count, descriptor_map, total_experts, codes, fc2_counts, active_m, workspace,
                accum_shift, grid_x, stream, rag_tail,
            )
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words

    @cute.jit
    def _ws_launch_fc2_slots(
        self, activated, fc2_slots, output_out, down_svh, topk_weights, packed_route_indices, block_expert_ids,
        packed_route_count, descriptor_map, total_experts, codes, fc2_counts, active_m, workspace, accum_shift,
        grid_x, stream, rag_tail=(),
    ):
        self._ws_set_phase(False)
        self.ws_fc2_a8_kernel(
            activated, *fc2_slots, output_out, down_svh, topk_weights, packed_route_indices, block_expert_ids,
            packed_route_count, descriptor_map, total_experts, *codes, *fc2_counts, active_m, workspace, accum_shift,
            *rag_tail,
        ).launch(grid=(grid_x, 1, 1), block=[self.ws_threads, 1, 1], min_blocks_per_mp=1, stream=stream)


class FitqWsA8SlotsGeneric(_WsA8SlotsMixin, FitqMixedTrellisWSA8Kernel):
    """WS INT8 prefill class binary on the generic WS A8 kernel (SM121; SM120 with the shared FC1 rotation)."""

    def __init__(
        self,
        *,
        driver,
        menu_tiers,
        slot_class: str,
        max_shared_mem: int,
        descriptor_bits: int = 9,
        ws_tile_n: tuple[int, int] | None = None,
        dynamic_tiles: bool = False,
        prerotate: bool | None = None,
        full_rotation_output_dtype: str = "bf16",
        broadcast_svh: bool = False,
        accum_bits: int | None = None,
        shared_fc1_rotation: bool = False,
        route_num_experts: int | None = None,
        ragged: bool = False,
    ):
        tier0, tier1 = _surrogate_pair(menu_tiers)
        super().__init__(
            driver=driver, tier0=tier0, tier1=tier1, max_shared_mem=max_shared_mem, descriptor_bits=descriptor_bits,
            ws_tile_n=ws_tile_n, dynamic_tiles=dynamic_tiles, prerotate=prerotate,
            full_rotation_output_dtype=full_rotation_output_dtype, broadcast_svh=broadcast_svh, accum_bits=accum_bits,
            shared_fc1_rotation=shared_fc1_rotation, row_addresses=False, route_num_experts=route_num_experts,
        )
        self._slots_setup(menu_tiers, slot_class, ragged)
        self.ws_coop_fc2 = False
        self.coop_dispatch_order = ()
        self._ws_set_phase(True)

    def _ws_kloop_menu(self, ci, active, k_size, acc, iacc, base, tid, step, blk, k_blocks=None):
        return self._ws_kloop_fitq_a8(ci, active, k_size, acc, iacc, base, tid, step, blk, k_blocks)

    # Copied from fitq_ws_a8.FitqMixedTrellisWSA8Kernel._ws_consumer_a8 with the asserted edits of gen_fitq2_slots_ws_a8.py (marked [slots]).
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
        if cutlass.const_expr(self._ws_fc2_tok_base is not None):
            tok_exp_base = tok_exp_base + Int64(self._ws_fc2_tok_base) * Int64(4)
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
                        # Pass 0: Gate -> pre-row-scale compact 10-bit SMEM
                        gcode = ld_shared_i32_relaxed(hdr + Int32(12))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                            if occupied == Int32(active):
                                # [slots] K-loop factoring: one K-loop call per menu code at this unrolled site, chosen by the
                                # slot's runtime code (tile header); a code outside the menu traps.
                                step, blk = self._ws_code_dispatch(
                                    0, len(self.dispatch_order), gcode, active, k_size, acc, iacc, base, tid, step, blk
                                )
                        valid = ld_shared_i32_relaxed(hdr)
                        self._ws_store_gate_s10_a8(acc, tid, base, valid)
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()

                        # Pass 1: Up -> fuse with 10-bit gate SMEM -> SwiGLU/SiTU -> H128 -> INT8 + tok_exp
                        ucode = ld_shared_i32_relaxed(hdr + Int32(32))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                            if occupied == Int32(active):
                                # [slots] K-loop factoring: one K-loop call per menu code at this unrolled site, chosen by the
                                # slot's runtime code (tile header); a code outside the menu traps.
                                step, blk = self._ws_code_dispatch(
                                    0, len(self.dispatch_order), ucode, active, k_size, acc, iacc, base, tid, step, blk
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
                        self._rag_mark_dead(tid, hdr)
                        self._ws_act_store_s10_a8(
                            acc, tid, base, hdr, nt, valid, gscale, self._rag_rs(grs), uscale, self._rag_rs(urs),
                            c_out, intermediate_rotations, topk_weights, workspace,
                        )
                    else:
                        ucode = ld_shared_i32_relaxed(hdr + Int32(32))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                            if occupied == Int32(active):
                                # [slots] K-loop factoring: one K-loop call per menu code at this unrolled site, chosen by the
                                # slot's runtime code (tile header); a code outside the menu traps.
                                step, blk = self._ws_code_dispatch(
                                    0, len(self.dispatch_order), ucode, active, k_size, acc, iacc, base, tid, step, blk
                                )
                        valid = ld_shared_i32_relaxed(hdr)
                        nt = ld_shared_i32_relaxed(hdr + Int32(8))
                        uscale = ld_shared_f32(hdr + Int32(36))
                        lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                        hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                        urs = lo_urs | (hi_urs << Int64(32))
                        self._rag_mark_dead(tid, hdr)
                        self._ws_act_store_ungated_a8(
                            acc, tid, base, hdr, nt, valid, uscale, self._rag_rs(urs),
                            c_out, intermediate_rotations, topk_weights, workspace,
                        )
                else:
                    dcode = ld_shared_i32_relaxed(hdr + Int32(12))
                    for i in cutlass.range_constexpr(n_acc):
                        acc[i][0] = Float32(0.0)
                    for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                        if occupied == Int32(active):
                            # [slots] K-loop factoring: one K-loop call per menu code at this unrolled site, chosen by the
                            # slot's runtime code (tile header); a code outside the menu traps.
                            step, blk = self._ws_code_dispatch(
                                0, len(self.dispatch_order), dcode, active, k_size, acc, iacc, base, tid, step, blk,
                                self._rag_kb(hdr),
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
            # The grid size is re-read here, after the tile loop, not carried
            # across it from kernel entry (#1067: spilled at the 168 cap).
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


class FitqWsA8SlotsSM120(_WsA8SlotsMixin, FitqMixedTrellisSM120LowWSA8Kernel):
    """WS INT8 prefill class binary on C6's SM120 kernel with the #1052 low-code decode hooks."""

    def __init__(
        self,
        *,
        driver,
        menu_tiers,
        slot_class: str,
        max_shared_mem: int,
        descriptor_bits: int = 9,
        ws_tile_n: tuple[int, int] | None = None,
        dynamic_tiles: bool = False,
        prerotate: bool | None = None,
        full_rotation_output_dtype: str = "bf16",
        broadcast_svh: bool = False,
        accum_bits: int | None = None,
        route_num_experts: int | None = None,
        ragged: bool = False,
    ):
        tier0, tier1 = _surrogate_pair(menu_tiers)
        # The low subclass checks for one low code and one partner; a class menu is checked by _slots_setup instead,
        # so run the C6 base constructor (the low subclass adds only per-code decode hooks).
        FitqMixedTrellisSM120WSA8Kernel.__init__(
            self, driver=driver, tier0=tier0, tier1=tier1, max_shared_mem=max_shared_mem,
            descriptor_bits=descriptor_bits, ws_tile_n=ws_tile_n, dynamic_tiles=dynamic_tiles, prerotate=prerotate,
            full_rotation_output_dtype=full_rotation_output_dtype, broadcast_svh=broadcast_svh, accum_bits=accum_bits,
            route_num_experts=route_num_experts,
        )
        self._slots_setup(menu_tiers, slot_class, ragged)
        # The C6 base drops the cooperative FC2 whenever a native code is present. In a class binary it is kept when
        # the menu holds fq2 / fq3 (bodies for those codes only, chosen at launch), on the paired program's terms.
        d = self.driver
        coop_idx = tuple(ci for ci, kind in enumerate(self.kinds) if kind in WS8S_COOP_CODES)
        self.coop_dispatch_order = tuple(sorted((self.menu[ci], ci) for ci in coop_idx))
        self._coop_fc2_layout = None
        # Ragged (#1537): the cooperative FC2 has no bounded K yet; the WS FC2 runs instead (same bits).
        if (coop_idx and not self.ragged and int(d.size_m) >= 1024 and not self.ws_fc2_in_kernel_finalize
                and self.ws_fc2_n_slices == 1
                and int(d.moe_block_size) == 64 and self.hidden_size % 128 == 0):
            self._coop_fc2_layout = compute_coop_fc2_a8_layout(
                block_m=64, tile_n=128, max_bits=max(self.ws_bits[ci] for ci in coop_idx),
                max_shared_mem=int(max_shared_mem),
            )
        self.ws_coop_fc2 = self._coop_fc2_layout is not None
        if not self.ws_coop_fc2:
            self.coop_dispatch_order = ()
        else:
            self._ws_max_smem_bytes = max(self._ws_max_smem_bytes, self._coop_fc2_layout["smem_bytes"])
            self._ws_max_shared_words = (self._ws_max_smem_bytes + 3) // 4
            if self._ws_max_smem_bytes > int(max_shared_mem):
                raise ValueError("FitqWsA8SlotsSM120 shared memory exceeds the device limit")
        self._ws_set_phase(True)
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words

    def _ws_kloop_menu(self, ci, active, k_size, acc, iacc, base, tid, step, blk, k_blocks=None):
        # The SM120 K loop reads ``wide`` from the kernel-wide flag; in a class binary it is the body's own code's.
        saved = self.ws_wide
        self.ws_wide = self.menu_wide[ci]
        try:
            return self._ws_kloop_q_a8(ci, active, k_size, acc, iacc, base, tid, step, blk, k_blocks)
        finally:
            self.ws_wide = saved

    @cute.jit
    def _coop_code_dispatch(
        self,
        lo: cutlass.Constexpr[int],
        hi: cutlass.Constexpr[int],
        code: Int32,
        wbase: Int64,
        dl: Int32,
        nt: Int32,
        lay: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        acc,
        iacc,
        base: Int32,
        tid: Int32,
        w_n: Int32,
        lane: Int32,
        a_src: cute.Tensor,
        warp_has_rows: Int32,
        accum_shift: Int32,
    ):
        """Balanced uniform-branch tree over the cooperative FC2's codes (fq2 / fq3 of the menu) to the stock
        cooperative K loop at that code's width, both tile orders; the default leaf traps."""
        if cutlass.const_expr(hi - lo == 1):
            if code == Int32(self.coop_dispatch_order[lo][0]):
                bits_d = self.ws_bits[self.coop_dispatch_order[lo][1]]
                n16 = lay["n16"]
                tu_d = Int64(8 * bits_d)
                k16_total_i64 = Int64(k_size // 16)
                n16_total_i64 = Int64(n_total // 16)
                if cutlass.const_expr(self.fitq_n64_major):
                    b_row0_d = wbase + (
                        Int64(dl) * k16_total_i64 * n16_total_i64 * tu_d
                        + fitq2_n64_major_tile_offset_u32(
                            Int64(0), Int64(nt) * Int64(n16), k_size // 16, n_total // 16, 8 * bits_d
                        )
                    ) * Int64(4)
                else:
                    b_row0_d = wbase + (
                        Int64(dl) * k16_total_i64 * n16_total_i64 * tu_d
                        + Int64(nt) * Int64(n16) * tu_d
                    ) * Int64(4)
                self._coop_fc2_kloop_q_a8(
                    bits_d, lay, k_size, n_total, acc, iacc, base,
                    tid, w_n, lane, a_src, b_row0_d, warp_has_rows, accum_shift,
                )
            else:
                _ws8s_trap()
        else:
            mid = (lo + hi) // 2
            if code < Int32(self.coop_dispatch_order[mid][0]):
                self._coop_code_dispatch(
                    lo, mid, code, wbase, dl, nt, lay, k_size, n_total, acc, iacc, base, tid, w_n, lane, a_src,
                    warp_has_rows, accum_shift,
                )
            else:
                self._coop_code_dispatch(
                    mid, hi, code, wbase, dl, nt, lay, k_size, n_total, acc, iacc, base, tid, w_n, lane, a_src,
                    warp_has_rows, accum_shift,
                )

    # Copied from fitq_ws_a8_sm120.FitqMixedTrellisSM120WSA8Kernel._ws_consumer_a8 with the asserted edits of gen_fitq2_slots_ws_a8.py (marked [slots]).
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
                        gcode = ld_shared_i32_relaxed(hdr + Int32(12))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                            if occupied == Int32(active):
                                # [slots] K-loop factoring: one K-loop call per menu code at this unrolled site, chosen by the
                                # slot's runtime code (tile header); a code outside the menu traps.
                                step, blk = self._ws_code_dispatch(
                                    0, len(self.dispatch_order), gcode, active, k_size, acc, iacc, base, tid, step, blk
                                )
                        valid = ld_shared_i32_relaxed(hdr)
                        if cutlass.const_expr(self.ws_fp16_gate):
                            gscale = ld_shared_f32(hdr + Int32(16))
                            lo_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                            hi_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                            grs = lo_grs | (hi_grs << Int64(32))
                            self._rag_mark_dead(tid, hdr)
                            self._ws_store_gate_fp16_a8(acc, tid, base, valid, gscale, self._rag_rs(grs))
                        else:
                            self._ws_store_gate_s10_a8(acc, tid, base, valid)
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()

                        ucode = ld_shared_i32_relaxed(hdr + Int32(32))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                            if occupied == Int32(active):
                                # [slots] K-loop factoring: one K-loop call per menu code at this unrolled site, chosen by the
                                # slot's runtime code (tile header); a code outside the menu traps.
                                step, blk = self._ws_code_dispatch(
                                    0, len(self.dispatch_order), ucode, active, k_size, acc, iacc, base, tid, step, blk
                                )
                        valid = ld_shared_i32_relaxed(hdr)
                        nt = ld_shared_i32_relaxed(hdr + Int32(8))
                        uscale = ld_shared_f32(hdr + Int32(36))
                        lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                        hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                        urs = lo_urs | (hi_urs << Int64(32))
                        if cutlass.const_expr(self.ws_fp16_gate):
                            self._rag_mark_dead(tid, hdr)
                            self._ws_act_store_fp16_a8(
                                acc, tid, base, hdr, nt, valid, uscale, self._rag_rs(urs),
                                c_out, intermediate_rotations, topk_weights, workspace,
                            )
                        else:
                            gscale = ld_shared_f32(hdr + Int32(16))
                            lo_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                            hi_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                            grs = lo_grs | (hi_grs << Int64(32))
                            self._rag_mark_dead(tid, hdr)
                            self._ws_act_store_s10_a8(
                                acc, tid, base, hdr, nt, valid, gscale, self._rag_rs(grs), uscale, self._rag_rs(urs),
                                c_out, intermediate_rotations, topk_weights, workspace,
                            )
                    else:
                        ucode = ld_shared_i32_relaxed(hdr + Int32(32))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                            if occupied == Int32(active):
                                # [slots] K-loop factoring: one K-loop call per menu code at this unrolled site, chosen by the
                                # slot's runtime code (tile header); a code outside the menu traps.
                                step, blk = self._ws_code_dispatch(
                                    0, len(self.dispatch_order), ucode, active, k_size, acc, iacc, base, tid, step, blk
                                )
                        valid = ld_shared_i32_relaxed(hdr)
                        nt = ld_shared_i32_relaxed(hdr + Int32(8))
                        uscale = ld_shared_f32(hdr + Int32(36))
                        lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                        hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                        urs = lo_urs | (hi_urs << Int64(32))
                        if cutlass.const_expr(self.ws_fp16_gate):
                            self._rag_mark_dead(tid, hdr)
                            self._ws_act_store_ungated_fp16_a8(
                                acc, tid, base, hdr, nt, valid, uscale, self._rag_rs(urs),
                                c_out, intermediate_rotations, topk_weights, workspace,
                            )
                        else:
                            self._rag_mark_dead(tid, hdr)
                            self._ws_act_store_ungated_a8(
                                acc, tid, base, hdr, nt, valid, uscale, self._rag_rs(urs),
                                c_out, intermediate_rotations, topk_weights, workspace,
                            )
                else:
                    dcode = ld_shared_i32_relaxed(hdr + Int32(12))
                    for i in cutlass.range_constexpr(n_acc):
                        acc[i][0] = Float32(0.0)
                    for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                        if occupied == Int32(active):
                            # [slots] K-loop factoring: one K-loop call per menu code at this unrolled site, chosen by the
                            # slot's runtime code (tile header); a code outside the menu traps.
                            step, blk = self._ws_code_dispatch(
                                0, len(self.dispatch_order), dcode, active, k_size, acc, iacc, base, tid, step, blk,
                                self._rag_kb(hdr),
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

    # Copied from fitq_sm120_a8_coop.CoopSM120A8Mixin.coop_fc2_a8_kernel with the asserted edits of gen_fitq2_slots_ws_a8.py (marked [slots]).
    @cute.kernel
    def coop_fc2_a8_kernel(
        self,
        a_src: cute.Tensor,
        s0_w: cute.Tensor,
        s0_g: cute.Tensor,
        s1_w: cute.Tensor,
        s1_g: cute.Tensor,
        s2_w: cute.Tensor,
        s2_g: cute.Tensor,
        s3_w: cute.Tensor,
        s3_g: cute.Tensor,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
        code0: Int32,
        code1: Int32,
        code2: Int32,
        code3: Int32,
        s0_b: Int32,
        s1_b: Int32,
        s2_b: Int32,
        s3_b: Int32,
        active_m: Int32,
        workspace,
        accum_shift: Int32,
    ):
        from .fitq_ws_a8_sm120 import _had128_quad_pair_unscaled_branchless

        # [slots] The slot table (kernel parameters) for the claim, the K loop and the epilogue.
        self._slot_bind((s0_w, s1_w, s2_w, s3_w), (s0_g, s1_g, s2_g, s3_g), (code0, code1, code2, code3),
                        (s0_b, s1_b, s2_b, s3_b), (s0_b, s1_b, s2_b, s3_b))
        lay = self._coop_fc2_layout
        eff_m = lay["eff_m"]
        tile_n = lay["tile_n"]
        n16 = lay["n16"]
        warps = lay["warps"]
        mb_per_warp = lay["mb_per_warp"]
        ep_row_bytes = lay["ep_row_bytes"]
        ep_rows = lay["ep_rows"]
        meta_off = lay["meta_off"]
        k_size = self.intermediate_size
        n_total = self.hidden_size

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid = Int32(gdim)
        lane = tid & Int32(31)
        w_n = tid >> Int32(5)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, lay["shared_words"]], 128
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(eff_m)
        n_tiles = Int32(n_total // tile_n)
        live = active_m * Int32(self.top_k)

        n_acc = mb_per_warp * 2 * 2 * 4
        iacc = [cute.make_rmem_tensor((1,), Uint32) for _ in range(n_acc)]
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]

        n16_total_i64 = Int64(n_total // 16)
        k16_total_i64 = Int64(k_size // 16)
        h_i64 = Int64(n_total)
        routes_smem = base + Int32(meta_off + 64)

        claim_idx = Int32(0)
        rb = Int32(0)
        while rb >= Int32(0):
            ws_base_c = self._ws_base(workspace)
            claim_idx, rb, nt, dt, dl = self._coop_fc2_claim_tile(
                lay, tid, cta, grid, route_blocks, n_tiles, base, self._ws_claim_addr(workspace), claim_idx,
                block_expert_ids, descriptor_map,
                total_experts, Int32(0),
                s0_b, s1_b,
            )
            if rb >= Int32(0):
                evict_b = self._ws_last_block(block_expert_ids, rb, route_blocks)
                if tid == Int32(0):
                    st_shared_i32(base + Int32(meta_off + 32), evict_b)
                if tid < Int32(eff_m):
                    wt_smem_p = routes_smem + Int32(eff_m * 4)
                    emax_smem_p = wt_smem_p + Int32(eff_m * 4)
                    r_val = packed_route_indices[Int64(rb) * Int64(eff_m) + Int64(tid)].to(Int32)
                    if r_val >= live:
                        r_val = Int32(-1)
                    st_shared_i32(routes_smem + tid * Int32(4), r_val)
                    if r_val >= Int32(0):
                        tok_p = (
                            r_val >> Int32(int(math.log2(self.top_k)))
                            if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                            else r_val // Int32(self.top_k)
                        )
                        if cutlass.const_expr(self.ws_gather_routes):
                            # Issue into the first A+B cp.async group. Its wait and
                            # CTA barrier precede the first MMA and all row reads.
                            _cp_async_u32_pred(
                                wt_smem_p + tid * Int32(4),
                                get_ptr_as_int64(topk_weights, Int64(r_val)),
                                Int32(1),
                            )
                            _cp_async_u32_pred(
                                emax_smem_p + tid * Int32(4),
                                ws_base_c + self._ws_token_offset(workspace) + Int64(tok_p) * Int64(4),
                                Int32(1),
                            )
                        else:
                            wt_bits = ld_global_nc_u32(
                                get_ptr_as_int64(topk_weights, Int64(0)) + Int64(r_val) * Int64(4)
                            )
                            em_bits = ld_global_nc_u32(
                                ws_base_c + self._ws_token_offset(workspace) + Int64(tok_p) * Int64(4)
                            )
                            self._coop_fc2_fold_metadata(
                                wt_smem_p, emax_smem_p, tid, wt_bits, em_bits, accum_shift
                            )
                    else:
                        st_shared_i32(wt_smem_p + tid * Int32(4), Int32(0))
                        st_shared_i32(emax_smem_p + tid * Int32(4), Int32(0))
                cute.arch.sync_threads()

                r_chk0 = ld_shared_i32_relaxed(routes_smem + lane * Int32(4))
                r_chk1 = ld_shared_i32_relaxed(routes_smem + (lane + Int32(32)) * Int32(4))
                has_lo = (_warp_all_i32((r_chk0 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                has_hi = (_warp_all_i32((r_chk1 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                if tid == Int32(0):
                    st_shared_i32(base + Int32(meta_off + 40), has_hi)
                warp_has_rows = (has_lo != Int32(0) or has_hi != Int32(0)).to(Int32)
                cute.arch.sync_threads()

                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = Float32(0.0)
                # [slots] Code dispatch over the menu codes the cooperative FC2 decodes (fq2, fq3); the host
                # launches this kernel only when every slot code is one of them (or absent), any other code traps.
                self._coop_code_dispatch(
                    0, len(self.coop_dispatch_order), self._slot_code(dt), self._slot_w(dt), dl, nt, lay, k_size,
                    n_total, acc, iacc, base, tid, w_n, lane, a_src, warp_has_rows, accum_shift,
                )

                # Overlaid half-block FC2 direct-reduce epilogue (reg <= 167, STACK=0).
                q = lane & Int32(3)
                row_in_8 = lane >> Int32(2)
                nt_e = ld_shared_i32_relaxed(base + Int32(meta_off + 4))
                dt_e = ld_shared_i32_relaxed(base + Int32(meta_off + 12))
                dl_e = ld_shared_i32_relaxed(base + Int32(meta_off + 16))
                ep_st_base = base + w_n * Int32(128) + q * Int32(16)
                # [slots] The slot's unit and row-scale table.
                dscale = self._slot_unit_dyn(dt_e, False)
                drs_base = self._slot_g(dt_e) + (
                    Int64(dl_e) * h_i64 + Int64(nt_e) * Int64(tile_n)
                ) * Int64(4)
                sc_col = w_n * Int32(32) + Int32(4) * q
                down_pairs = []
                for jj in cutlass.range_constexpr(2):
                    rs0, rs1 = self._fitq_load_pair(drs_base, (sc_col + Int32(16 * jj)).to(Int64))
                    rs2, rs3 = self._fitq_load_pair(drs_base, (sc_col + Int32(16 * jj + 2)).to(Int64))
                    down_pairs.append((rs0, rs1, rs2, rs3))

                n_ep_passes = eff_m // ep_rows
                rows_per_w = ep_rows // warps
                pairs_per_w = rows_per_w // 2
                mb_per_ep = ep_rows // 16
                has_hi_e = ld_shared_i32_relaxed(base + Int32(meta_off + 40))
                for epass in cutlass.range_constexpr(n_ep_passes):
                    if cutlass.const_expr(epass == 0) or has_hi_e != Int32(0):
                        if warp_has_rows != Int32(0):
                            mb_lo = epass * mb_per_ep
                            for mb_loc in cutlass.range_constexpr(mb_per_ep):
                                mb = mb_lo + mb_loc
                                for rh in cutlass.range_constexpr(2):
                                    row_loc = Int32(16 * mb_loc + 8 * rh) + row_in_8
                                    row_off = row_loc * Int32(ep_row_bytes)
                                    for jj in cutlass.range_constexpr(2):
                                        o0 = ((mb * 2 + jj) * 2 + 0) * 4 + 2 * rh
                                        o1 = ((mb * 2 + jj) * 2 + 1) * 4 + 2 * rh
                                        rs0_i, rs1_i, rs2_i, rs3_i = down_pairs[jj]
                                        st_shared_v4_u32(
                                            ep_st_base + row_off + Int32(64 * jj),
                                            _f32_as_u32(acc[o0][0] * (rs0_i * dscale)),
                                            _f32_as_u32(acc[o1][0] * (rs1_i * dscale)),
                                            _f32_as_u32(acc[o0 + 1][0] * (rs2_i * dscale)),
                                            _f32_as_u32(acc[o1 + 1][0] * (rs3_i * dscale)),
                                        )
                        cute.arch.sync_threads()

                        ws_base_e = self._ws_base(workspace)
                        nt_r = ld_shared_i32_relaxed(base + Int32(meta_off + 4))
                        comb_e = ld_shared_i32_relaxed(base + Int32(meta_off + 8))
                        w_in_half = tid >> Int32(5)
                        elem_b = 8 if self.ws_accum_bits == 64 else 4
                        half_stride_b = Int64(128 * elem_b)
                        tok_stride_b = Int64(self.ws_fc2_slice_halves) * half_stride_b
                        sub_step = Int64(32 * elem_b)
                        rs = Float32(_RS_H128)
                        ep_ld_base = base + lane * Int32(16)
                        wt_smem = routes_smem + Int32(eff_m * 4)
                        emax_smem = wt_smem + Int32(eff_m * 4)
                        expert_svh = Int32(0) if cutlass.const_expr(self.broadcast_svh) else comb_e
                        svh_col = nt_r * Int32(tile_n) + lane * Int32(4)
                        sv01, sv23 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(down_svh, Int64(expert_svh) * h_i64 + Int64(svh_col))
                        )
                        accum_slot_base = (
                            ws_base_e
                            + Int64(self.WS_ACCUM_BASE_OFF)
                            + Int64(nt_r) * half_stride_b
                            + Int64(lane) * Int64(elem_b)
                        )

                        sv0, sv1 = f16x2_to_f32x2(sv01)
                        sv2, sv3 = f16x2_to_f32x2(sv23)
                        sv0, sv1, sv2, sv3 = sv0 * rs, sv1 * rs, sv2 * rs, sv3 * rs
                        sg0 = _lane_bit_sign_f32(lane, Int32(1))
                        sg1 = _lane_bit_sign_f32(lane, Int32(2))
                        sg2 = _lane_bit_sign_f32(lane, Int32(4))
                        sg3 = _lane_bit_sign_f32(lane, Int32(8))
                        sg4 = _lane_bit_sign_f32(lane, Int32(16))

                        for pr in cutlass.range_constexpr(pairs_per_w):
                            r_loc_a = Int32(2 * pr * warps) + w_in_half
                            r_loc_b = r_loc_a + Int32(warps)
                            r_full_a = Int32(epass * ep_rows) + r_loc_a
                            r_full_b = Int32(epass * ep_rows) + r_loc_b
                            rt_a = ld_shared_i32_relaxed(routes_smem + r_full_a * Int32(4))
                            rt_b = ld_shared_i32_relaxed(routes_smem + r_full_b * Int32(4))
                            do_a = (rt_a >= Int32(0)).to(Int32)
                            do_b = (rt_b >= Int32(0)).to(Int32)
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
                                    self._ws_fc2_emit_row_a8(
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
                                    self._ws_fc2_emit_row_a8(
                                        hb0, hb1, hb2, hb3, sv0, sv1, sv2, sv3, wt_b, emax_b, tok_b,
                                        accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                    )
                        if cutlass.const_expr(n_ep_passes > 1 and epass + 1 < n_ep_passes):
                            cute.arch.sync_threads()
                cute.arch.sync_threads()

        if cutlass.const_expr(self.ws_dynamic):
            if tid == Int32(0):
                ws_base_f = self._ws_claim_addr(workspace)
                done_addr = ws_base_f + Int64(4)
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                    _st_relaxed_gpu_u32(ws_base_f, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))


__all__ = [
    "WS8S_ABSENT_CODE",
    "WS8S_CLASSES",
    "WS8S_CLASS_ORDER",
    "WS8S_COOP_CODES",
    "WS8S_MARKERS",
    "WS8S_RAGGED_VERSION",
    "WS8S_SLOTS",
    "WS8S_VERSION",
    "FitqWsA8SlotsGeneric",
    "FitqWsA8SlotsSM120",
    "ws8s_canonical_kind",
    "ws8s_class_for",
    "ws8s_class_menu",
    "ws8s_marker_kind",
]
