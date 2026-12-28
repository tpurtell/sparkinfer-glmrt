"""WS A16 prefill (BF16 activations, FP16 HMMA) for up to four FITQ 2.0 or EXL3 widths per layer (#1053, #1479).

One class binary per (arch, geometry, width class, tile order, planner options) serves every layer whose codes lie in
the class menu. The compiled entry has the slot ABI of ticket (b) (:mod:`.fitq2_slots`): per slot ``s`` the six tier
pointers ``t{s}_*``, the code ``tier{s}_code`` (the planner marker, e.g. 20125) and the counts
``tier{s}_{gate,up,fc2}_experts``; one ``total_experts = E`` (descriptor ``slot << bits | local``, ``3 x E``;
``E``-row rotations). Absent slots (code 0, counts 0) bind the shared sentinel guard. The top-k sum runs after FC2,
as in the paired WS A16 program.

Per tile:

- producer: ``d = descriptor[row][combined]``, ``slot = d >> bits``, ``local = d & mask`` (the stock decode), then the
  slot's tile words, weight base, row-scale base, output unit and counts by uniform selects over the four slots'
  kernel parameters (:meth:`_WsA16SlotsMixin._slot_pick`); the tile header's tier word carries the slot's runtime
  code;
- consumer: at each unrolled site (active row blocks) ONE K-loop call per menu code, chosen by a balanced
  uniform-branch tree over the class menu sorted by marker (K-loop factoring, ticket (p) RESULTS.md section 4); the
  default leaf (a code outside the menu, including the absent code 0) executes ``trap``. Host validation makes it
  unreachable. Each body gets an opaque copy of ``tid`` / ``base`` (no lane constant is CSE'd across bodies).

Each body is the paired kernel's K loop keyed by a menu index instead of a tier. Q codes use the pipelined FITQ
2.0 loop. FITQ t4 and EXL3 use the native fragment decoder of each tier's GEMM. The
producer, the consumer and the two K loops are the stock methods of :mod:`.mixed_trellis_ws` copied with small edits
marked ``[slots]``; the paired classes stay untouched (they remain the comparators and the default route until the
switch-over, ticket (g)).

EXL3 uses one full menu per codebook, with a scalar per slot-local expert and H128 rotations by combined expert.
FITQ width classes: ``M`` = fq0p5 .. fq4, ``X`` = the whole ladder. A layer runs the smallest class holding all its
codes. The weight ring slots are sized by the class's widest tile.

Kernel family: the stock FITQ Q WS A16 kernel (``W4A16MixedTrellisWSKernel`` with the ``fitq_q`` policy) on both
SM120 and SM121, with a separate activation launch, as every paired WS A16 program except ``(fq2, fq3)`` (fused
FC1 + activation) and ``(fq4, fq6)`` (the GLM Flash K46 profile; on SM121 the arrive-finalize FC2) runs it.

Ragged expert width (``ragged=True``, #1537, FITQ only): every expert has its own intermediate width
``128 * n_blocks`` (0 = no neuron on this rank), read from the bound ``ragged_map``
(:func:`.fitq2_slots.ragged_map_words`). An expert computes what this kernel computes for a layer of uniform width
``128 * n_blocks``:

- FC1: an N tile beyond the expert's width is dead (slot -1: every claim skips it, nothing is read or stored). The
  expert's tiles are the uniform layout of a layer of its own width, ``offset`` blocks into the slot's region; its
  row scales start at ``128 * offset``. With 256-neuron tiles an expert of odd count ends inside a tile: that tile
  fetches the live half of every weight row, and the warps of the other half read the live half's row scales and
  store nothing.
- activation: the stock launch over the full width. Columns beyond a width hold whatever the buffer held; no FC2
  tile reads them (the H128 rotation stays inside a 128-block). The intermediate rotations keep their ``E`` rows of
  full width; entries beyond a width are not used.
- FC2: the K loop runs the expert's own ``n_blocks`` (tile header word 7). An expert without a block has no tile;
  the rows of its routes are set to +0.0 by :meth:`_WsA16SlotsMixin.ws_ragged_zero_kernel`, so the top-k sum adds
  nothing for them.

Launches do not depend on the widths. ``ragged=False`` programs are those from before #1537.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, Uint32, dsl_user_op

from b12x._lib.intrinsics import (
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ldmatrix_m8n8x4_b16,
    st_shared_i32,
)
from b12x.moe._shared.trellis_codebooks import EXL3_WIDTHS, FITQ, FITQ_LOW_LAYOUTS, fitq_stored_width, trellis_tile_bytes

from .fitq2_routed_a8_decode import A8R_RAGGED_MASK, A8R_RAGGED_SHIFT
from .fitq2_routed import (
    fitq2_codes_to_half2x4,
    fitq2_is_k8,
    fitq2_k8_lane_consts,
    fitq2_k8_lane_offsets,
    fitq2_k8_load_shared,
    fitq2_k8_to_codes,
    fitq2_load_lane_codes_shared,
    fitq2_n64_major_tile_offset_u32,
    fitq2_n64_major_ws_smem_tile_offset,
)
from .kernel import _SQG_XOR_CHEB_T12_LUT_ENTRIES
from .mixed_trellis_ws import (
    W4A16MixedTrellisWSKernel,
    _BARRIER_BYTES,
    _CLAIM_SLOTS,
    _TILE_STAGES,
    _atom_add_acq_rel_gpu,
    _fence_proxy_async_shared_cta,
    _mbar_arrive,
    _mbar_arrive_expect_tx,
    _mbar_wait,
    _st_relaxed_gpu_u32,
)

WS16S_VERSION = 1
WS16S_RAGGED_VERSION = 1   # in the cache key of ragged programs only: ragged=False programs keep their keys
WS16S_SLOTS = 4
WS16S_ABSENT_CODE = 0
# Planner markers (the slot ABI's runtime code ids) of every code the WS A16 K loops decode.
WS16S_MARKERS: dict[str, int] = {
    "fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175, "fq2": 2020,
    "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235, "fq4": 4, "fq4p5": 10345, "fq5": 1035,
    "fq5p5": 10355, "fq6": 1046,
}
# Width classes (as the WS INT8 prefill): M up to fq4, X the whole ladder (#1477: L and H are gone).
WS16S_CLASSES: dict[str, tuple[str, ...]] = {
    "M": ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4"),
    "X": ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5",
          "fq5", "fq5p5", "fq6"),
}
WS16S_CLASS_ORDER = ("M", "X")
# Stored-width aliases of the k8 markers (read as their code; refused where the canonical marker is required).
_STORED_ALIASES = {2: "fq2", 3: "fq3", 6: "fq6"}


def ws16s_marker_kind(marker: int) -> str:
    """FITQ 2.0 kind of a planner marker with a WS A16 body (stored widths 2 / 3 / 6 read as fq2 / fq3 / fq6)."""
    m = int(marker)
    for kind, key in WS16S_MARKERS.items():
        if key == m:
            return kind
    if m in _STORED_ALIASES:
        return _STORED_ALIASES[m]
    raise ValueError(f"WS A16 prefill slots: {marker!r} is not the marker of a FITQ 2.0 code with a WS A16 body")


def ws16s_canonical_kind(code: int, where: str) -> str:
    """Kind of a slot code that must be its canonical marker: the stored-width aliases 2 / 3 / 6 are refused (the
    dispatch tree holds the markers 2020 / 2030 / 1046)."""
    kind = ws16s_marker_kind(code)
    if int(code) != WS16S_MARKERS[kind]:
        raise ValueError(f"{where}: code {int(code)} is the stored-width alias of {kind}; use its marker "
                         f"{WS16S_MARKERS[kind]}")
    return kind


def ws16s_class_menu(slot_class: str) -> tuple[int, ...]:
    """Markers of a class menu, in width order."""
    if slot_class in EXL3_WIDTHS:
        return EXL3_WIDTHS[slot_class]
    if slot_class not in WS16S_CLASSES:
        raise ValueError(f"WS A16 prefill slots: unknown class {slot_class!r} (expected one of {WS16S_CLASS_ORDER})")
    return tuple(WS16S_MARKERS[k] for k in WS16S_CLASSES[slot_class])


def ws16s_class_for(markers) -> str:
    """The smallest class whose menu holds every given code."""
    kinds = {ws16s_marker_kind(m) for m in markers}
    if not kinds:
        raise ValueError("WS A16 prefill slots: a layer needs at least one code")
    for name in WS16S_CLASS_ORDER:
        if kinds <= set(WS16S_CLASSES[name]):
            return name
    raise AssertionError("class X holds every WS A16 code")


@dsl_user_op
def _ws16s_trap(*, loc=None, ip=None):
    """The dispatch tree's default leaf: a slot code outside the menu (unreachable after bind validation)."""
    llvm.inline_asm(
        None, [], "trap;", "", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _opaque_i32(v, *, loc=None, ip=None):
    """A volatile copy of ``v``: values a code body derives from it are neither CSE'd with another body's nor hoisted
    above the dispatch (ticket (p): without it the bodies' lane constants share one live range and spill)."""
    return Int32(llvm.inline_asm(
        T.i32(), [Int32(v).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,r", has_side_effects=True,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    ))


def _surrogate_pair(menu_tiers):
    """Size the weight ring for the widest native tile. The paired constructor uses these fixed endpoints
    for launch policy, independent of the layer's resident widths."""
    words = [int(t.trellis_tile_u32) for t in menu_tiers]
    return menu_tiers[words.index(min(words))], menu_tiers[words.index(max(words))]


class _WsA16SlotsMixin:
    """Slot table, code dispatch, slot-ABI GEMM kernels and the host entry."""

    ragged = False
    ragged_zero_threads = 128

    def _slots_setup(self, menu_tiers, slot_class: str, ragged: bool = False) -> None:
        # Ragged expert width (#1537): the ragged forms replace methods on this instance only, so a program with
        # ragged=False traces exactly the code it traced before.
        self.ragged = bool(ragged)
        if self.ragged:
            if not self.ws_fitq:
                raise ValueError("WS A16 prefill slots: ragged expert width exists for FITQ 2.0 only")
            if self.ws_tiles[0] not in (128, 256) or self.intermediate_size % 128:
                raise ValueError("WS A16 prefill slots: ragged expert width needs FC1 tiles of 128 or 256 neurons "
                                 f"and a width in 128-blocks (tiles {self.ws_tiles}, I {self.intermediate_size})")
            self._ws_tile_meta = self._ws_tile_meta_ragged
            self._ws_weight_row = self._ws_weight_row_ragged
            self._ws_live_k = self._ws_live_k_ragged
            self._ws_issue_bc = self._ws_issue_bc_ragged
        menu = ws16s_class_menu(slot_class)
        codebook = slot_class if slot_class in EXL3_WIDTHS else FITQ
        if any(t.trellis_codebook != codebook for t in (self.driver, *menu_tiers)):
            raise ValueError(f"WS A16 prefill slots: class {slot_class} requires the {codebook} codebook")
        widths = tuple(map(fitq_stored_width, menu)) if self.ws_fitq else menu
        if len(menu_tiers) != len(menu) or any(
                int(t.trellis_bits) != width for t, width in zip(menu_tiers, widths, strict=True)):
            raise ValueError(f"WS A16 prefill slots: class {slot_class} needs one tier per menu code {menu}")
        # Both the FITQ Q and native EXL3 schedules launch the activation separately.
        if (self.ws_q != self.ws_fitq or self.ws_flat_t4 or self.ws_a8 or self.ws_wire or self.ernie_pipe
                or self.compact_weights or (not self.ws_fitq and self.ws_gather_scales)
                or self.row_addresses or self.ws_fused_fc1_act or self.ws_q_fc1_32x512 or self.ws_wide_a8
                or self.fc2_is_bf16):
            raise ValueError("WS A16 prefill slots require the FITQ Q or EXL3 schedule with a separate activation")
        self.slot_class = slot_class
        self.menu = menu
        self.kinds = WS16S_CLASSES[slot_class] if self.ws_fitq else menu
        self.menu_tiers = tuple(menu_tiers)
        # Per-menu-code tables (the paired kernel's per-tier tables, indexed by menu position).
        self.ws_bits = widths
        self.ws_codes = tuple(t.fc1.fitq_code for t in menu_tiers)
        self.ws_tile_words = tuple(int(t.trellis_tile_u32) for t in menu_tiers)
        self.menu_static_units = tuple(
            None if t.fc1.fitq_q else float(t.fc1.fitq_output_unit) for t in menu_tiers
        ) if self.ws_fitq else ()
        # The stock register rule over the whole menu: a code below 2 bits beside t4 leaves no register to hold the
        # gathered scale pair across the K loop (#1067), so its epilogue loads the scales.
        if "fitq_t4" in self.ws_codes and any(b in FITQ_LOW_LAYOUTS for b in self.ws_bits):
            self.ws_gather_scales = False
        # Balanced dispatch: menu indices ordered by marker (the runtime code id).
        self.dispatch_order = tuple(sorted((m, ci) for ci, m in enumerate(self.menu)))
        wmax = max(self.ws_tile_words)
        if 4 * (max(self.ws_tiles) // 16) * 4 * wmax > self.ws_bc_slot_default:
            raise AssertionError("WS A16 prefill slots: the weight ring slot is narrower than the class's widest tile")

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            ("fitq2_slots_ws_a16", WS16S_VERSION, WS16S_SLOTS, self.slot_class, self.menu,
             bool(self.ws_gather_scales)),
        ) + ((("ragged", WS16S_RAGGED_VERSION),) if self.ragged else ())

    def _ws_set_phase(self, is_fc1: bool):
        """The stock phase geometry. A ragged program also publishes tile header word 7 (the stock
        ``ws_pair_header_k`` word): FC2 the expert's own K, FC1 with 256-neuron tiles the half-tile flag."""
        super()._ws_set_phase(is_fc1)
        if getattr(self, "ragged", False):
            self.ws_pair_header_k = bool(not is_fc1 or self.ws_n == 256)

    # ------------------------------------------------------------------ slot table (kernel-parameter selects)
    def _slot_bind(self, ws, gs, codes, b0s, b1s, ragged_map=None, total_experts=None):
        """Bind the four slots' weight / row-scale bases, codes and counts (``b0``: gate or down, ``b1``: up) for the
        kernel being traced; tile words come from the code by uniform selects over the menu (0 for an absent slot,
        whose counts are 0, so no tile of it is ever claimed)."""
        tw = []
        for s in range(WS16S_SLOTS):
            w = Int32(0)
            for ci in range(len(self.menu)):
                w = Int32(cutlass.select_(codes[s] == Int32(self.menu[ci]), Int32(self.ws_tile_words[ci]), w))
            tw.append(w)
        self._slot = dict(
            w=[get_ptr_as_int64(t, Int32(0)) for t in ws], g=[get_ptr_as_int64(t, Int32(0)) for t in gs],
            code=list(codes), b0=list(b0s), b1=list(b1s), tw=tw,
        )
        if self.ragged:
            self._slot["rag"] = (get_ptr_as_int64(ragged_map, Int64(0)), total_experts)

    # ------------------------------------------------------------------ ragged expert width (#1537)
    def _rag_word(self, row, combined):
        """The expert's ``offset << 12 | n_blocks`` word of one projection row (the descriptor's index)."""
        base, total = self._slot["rag"]
        return Int32(ld_global_nc_u32(base + (Int64(row) * Int64(total) + Int64(combined)) * Int64(4)))

    def _rag_fc1_tile(self, n_total, nt):
        """(descriptor row, N tile inside its projection) of FC1 tile ``nt``: gated layers hold the gate tiles, then
        the up tiles."""
        if self.driver.activation_is_gated:
            half_tiles = Int32((n_total // 2) // self.ws_n)
            proj = (nt >= half_tiles).to(Int32)
            return proj, nt - proj * half_tiles
        return Int32(1), nt

    def _rag_half(self, n_total, nt, combined):
        """1 for the FC1 tile of 256 neurons in which the expert ends (odd count, its last tile), else 0."""
        row, ntp = self._rag_fc1_tile(n_total, nt)
        return ((ntp * Int32(2) + Int32(1)) == (self._rag_word(row, combined) & Int32(A8R_RAGGED_MASK))).to(Int32)

    def _rag_header_k(self, is_fc1, n_total, live_k, nt, combined):
        """Tile header word 7 of a ragged program: FC2 the expert's own K (``live_k``), FC1 the half-tile flag."""
        if self._rag_has_half(is_fc1):
            return self._rag_half(n_total, nt, combined)
        return live_k

    def _rag_has_half(self, is_fc1) -> bool:
        """Whether the phase being traced has half tiles: a ragged FC1 with 256-neuron tiles."""
        return bool(self.ragged and is_fc1 and self.ws_n == 256)

    def _rag_dead(self, is_fc1, tid, hdr):
        """1 for a consumer warp of the half that does not exist in a ragged FC1 half tile, else 0 (None: the
        phase has no half tiles)."""
        if not self._rag_has_half(is_fc1):
            return None
        upper = ((tid >> Int32(5)) >= Int32(self.ws_consumer_warps // 2)).to(Int32)
        return upper & (ld_shared_i32_relaxed(hdr + Int32(28)) != Int32(0)).to(Int32)

    def _rag_rs(self, row_scales, dead):
        """A row-scale address for a warp: a warp of the missing half gets the live half's (128 values back)."""
        if dead is None or row_scales is None:
            return row_scales
        return row_scales - Int64(dead) * Int64(128 * 4)

    @cute.jit
    def _ws_tile_meta_ragged(
        self, is_fc1: cutlass.Constexpr, t: Int32, n_tiles: Int32, block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor, tier0_num_experts: Int32, tier1_num_experts: Int32, tier0_lo_experts: Int32,
        tier1_lo_experts: Int32, tier0_hi_experts: Int32, tier1_hi_experts: Int32,
    ):
        """:meth:`_ws_tile_meta` for ragged widths: a tile is also dead (slot -1, so every claim skips it) when its
        expert has no block or (FC1) ends before the tile."""
        rb = t // n_tiles
        nt = t - rb * n_tiles
        rb_exp = rb >> Int32(self.ws_sub_shift) if cutlass.const_expr(self.ws_sub_shift > 0) else rb
        combined = block_expert_ids[rb_exp].to(Int32)
        total = tier0_num_experts + tier1_num_experts
        tier = Int32(-1)
        local = Int32(0)
        row = Int32(2)
        ntp = Int32(0)
        if cutlass.const_expr(is_fc1):
            row, ntp = self._rag_fc1_tile(
                (2 if self.driver.activation_is_gated else 1) * self.intermediate_size, nt)
        if combined >= Int32(0) and combined < total:
            descriptor = descriptor_map[row * total + combined].to(Int32)
            if descriptor >= Int32(0):
                d_tier = descriptor >> Int32(self.descriptor_bits)
                d_local = descriptor & Int32((1 << self.descriptor_bits) - 1)
                lim = Int32(cutlass.select_(
                    row == Int32(1), self._slot_pick(d_tier, *self._slot["b1"]),
                    self._slot_pick(d_tier, *self._slot["b0"]),
                ))
                if d_tier < Int32(WS16S_SLOTS) and d_local < lim:
                    blocks = self._rag_word(row, combined) & Int32(A8R_RAGGED_MASK)
                    # FC1: the tile starts inside the width; FC2: the expert has a block at all (ntp = 0).
                    if ntp * Int32(self.ws_n // 128 if is_fc1 else 1) < blocks:
                        tier = d_tier
                        local = d_local
        return rb, nt, combined, tier, local

    @cute.jit
    def _ws_live_k_ragged(self, is_fc1: cutlass.Constexpr, combined: Int32, descriptor_map: cute.Tensor,
                          total: Int32):
        """:meth:`_ws_live_k` for ragged widths: FC2 runs the expert's own ``128 * n_blocks``."""
        size = Int32(self.hidden_size if is_fc1 else self.intermediate_size)
        if cutlass.const_expr(not is_fc1):
            if combined >= Int32(0) and combined < total:
                size = (self._rag_word(Int32(2), combined) & Int32(A8R_RAGGED_MASK)) * Int32(128)
        return size

    @cute.jit
    def _ws_weight_row_ragged(
        self, is_fc1: cutlass.Constexpr, n_total: cutlass.Constexpr, k_size: cutlass.Constexpr, nt: Int32,
        n_tiles: Int32, local: Int32, tier: Int32, t0_w: cute.Tensor, t1_w: cute.Tensor, tier0_lo_experts: Int32,
        tier1_lo_experts: Int32, combined: Int32, descriptor_map: cute.Tensor, total_experts: Int32,
    ):
        """:meth:`_ws_weight_row` for ragged widths. The expert's tiles are the uniform layout of a layer of width
        ``128 * n_blocks``, ``offset`` blocks into the slot's region (one block of a projection = ``8 * H/16``
        tiles; an up plane's offset includes the gate planes). Bit 0 of the returned row bytes is the half-tile
        flag for :meth:`_ws_issue_bc_ragged` (row bytes are a multiple of 64)."""
        words = self._slot_pick(tier, *self._slot["tw"])
        wbase = self._slot_w(tier)
        tile_u32 = words.to(Int64)
        row_bytes = Int32(self.ws_n16 * 4) * words
        h16 = self.hidden_size // 16
        row = Int32(2)
        ntp = nt
        if cutlass.const_expr(is_fc1):
            row, ntp = self._rag_fc1_tile(n_total, nt)
        word = self._rag_word(row, combined)
        e16 = Int64((word & Int32(A8R_RAGGED_MASK)) * Int32(8))             # the expert's own I_e / 16
        base_tiles = Int64(word >> Int32(A8R_RAGGED_SHIFT)) * Int64(8 * h16)
        local_n16 = Int64(ntp) * Int64(self.ws_n16)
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
        if cutlass.const_expr(is_fc1 and self.ws_n == 256):
            row_bytes = row_bytes | self._rag_half(n_total, nt, combined)
        return wbase + (base_tiles + first) * tile_u32 * Int64(4), stride_u32 * Int64(4), row_bytes

    @cute.jit
    def _ws_issue_bc_ragged(
        self, base: Int32, slot: Int32, unit: Int32, wrow0: Int64, wstride: Int64, row_bytes: Int32,
        last_reader: Int32, ctier: Int32 = Int32(0),
    ):
        """:meth:`_ws_issue_bc` for ragged widths: a half tile (bit 0 of ``row_bytes``) fetches the first half of
        every K16 row (N64-major: the first half of the N64 groups), at the row's usual place in the ring slot."""
        bar = base + Int32(self.ws_bar_bc_full) + slot * Int32(_BARRIER_BYTES)
        dst = base + Int32(self.ws_bc_off) + slot * Int32(self.ws_bc_slot)
        half = row_bytes & Int32(1)
        full_bytes = row_bytes - half
        if cutlass.const_expr(self.fitq_n64_major):
            n_groups = self.ws_n16 // 4
            group_slab_bytes = Int32(64) * self._slot_pick(ctier, *self._slot["tw"])
            _mbar_arrive_expect_tx(bar, (Int32(n_groups) * group_slab_bytes) >> half)
            for g in cutlass.range_constexpr(n_groups):
                if cutlass.const_expr(2 * g < n_groups) or half == Int32(0):
                    if last_reader != Int32(0):
                        cp_async_bulk_g2s_mbar_l2hint(
                            dst + Int32(g) * group_slab_bytes,
                            wrow0 + Int64(g) * wstride + Int64(unit) * Int64(group_slab_bytes),
                            group_slab_bytes, bar, create_l2_evict_first_policy(),
                        )
                    else:
                        cp_async_bulk_g2s_mbar(
                            dst + Int32(g) * group_slab_bytes,
                            wrow0 + Int64(g) * wstride + Int64(unit) * Int64(group_slab_bytes),
                            group_slab_bytes, bar,
                        )
        else:
            copy_bytes = full_bytes >> half
            _mbar_arrive_expect_tx(bar, copy_bytes * Int32(4))
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                if last_reader != Int32(0):
                    cp_async_bulk_g2s_mbar_l2hint(
                        dst + Int32(q) * full_bytes, wrow0 + Int64(k16) * wstride, copy_bytes, bar,
                        create_l2_evict_first_policy(),
                    )
                else:
                    cp_async_bulk_g2s_mbar(dst + Int32(q) * full_bytes, wrow0 + Int64(k16) * wstride, copy_bytes, bar)

    @cute.kernel
    def ws_ragged_zero_kernel(
        self,
        c_out: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        ragged_map: cute.Tensor,
        total_experts: Int32,
        active_m: Int32,
    ):
        """+0.0 into the FC2 rows of every route whose expert has no block on this rank (no FC2 tile stores them;
        the top-k sum reads every live route). CTA ``b`` takes route blocks ``b, b + grid, ..``."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        block = self.ws_block_m
        hidden = self.hidden_size
        live = active_m * Int32(self.top_k)
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(block)
        rb = Int32(bidx)
        while rb < route_blocks:
            combined = block_expert_ids[rb].to(Int32)
            if combined >= Int32(0) and combined < total_experts:
                word = ragged_map[Int64(2) * Int64(total_experts) + Int64(combined)].to(Int32)
                if (word & Int32(A8R_RAGGED_MASK)) == Int32(0):
                    j = Int32(tidx)
                    while j < Int32(block * hidden):
                        r = j // Int32(hidden)
                        route = packed_route_indices[rb * Int32(block) + r].to(Int32)
                        if route >= Int32(0) and route < live:
                            c_out[Int64(route) * Int64(hidden) + Int64(j - r * Int32(hidden))] = cutlass.Float16(0.0)
                        j += Int32(self.ragged_zero_threads)
            rb += Int32(gdim)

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
    def _slot_unit_dyn(self, s: Int32):
        """Output unit of a slot: its code's static unit (fq4, fq6), else the Q half-unit header before its table
        (the paired header scale, ``_ws_a16_unit``)."""
        code = self._slot_code(s)
        u = Float32(0.0)
        static = Int32(0)
        for ci in cutlass.range_constexpr(len(self.menu)):
            if cutlass.const_expr(self.menu_static_units[ci] is not None):
                hit = code == Int32(self.menu[ci])
                u = Float32(cutlass.select_(hit, Float32(self.menu_static_units[ci]), u))
                static = Int32(cutlass.select_(hit, Int32(1), static))
        if static == Int32(0):
            u = ld_global_nc_f32(self._slot_g(s) - Int64(4))
        return u

    def _slot_row_scales(self, is_fc1, n_total, s, local, nt, combined=None):
        """Address of the tile's first ``fitq_srow`` in the slot's table (``_ws_fitq_row_scales`` for one tier: the
        gated W13 table holds the slot's gate planes, then its up planes; ``b0`` = the slot's gate count)."""
        if self.ragged and is_fc1:
            # One value per neuron, ``128 * offset`` into the slot's table (an up row's offset includes the gates).
            row, ntp = self._rag_fc1_tile(n_total, nt)
            offset = Int64(self._rag_word(row, combined) >> Int32(A8R_RAGGED_SHIFT))
            return self._slot_g(s) + (offset * Int64(128) + Int64(ntp) * Int64(self.ws_n)) * Int64(4)
        n0 = Int64(nt) * Int64(self.ws_n)
        index = Int64(local) * Int64(n_total) + n0
        if is_fc1 and self.driver.activation_is_gated:
            half = Int64(n_total // 2)
            proj = (n0 >= half).to(Int64)
            plane = self._slot_pick(s, *self._slot["b0"]).to(Int64) * half
            index = proj * plane + Int64(local) * half + (n0 - proj * half)
        return self._slot_g(s) + index * Int64(4)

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
        """The stock tile resolution (route block, N tile, combined expert, slot or -1, slot-local expert) with slot
        ``0..3`` bounded by the slot's count for the row (gate / down: ``b0``, up: ``b1``). The total is
        ``total_experts + 0``; the tier bounds are unused."""
        rb = t // n_tiles
        nt = t - rb * n_tiles
        rb_exp = rb >> Int32(self.ws_sub_shift) if cutlass.const_expr(self.ws_sub_shift > 0) else rb
        combined = block_expert_ids[rb_exp].to(Int32)
        total = tier0_num_experts + tier1_num_experts
        tier = Int32(-1)
        local = Int32(0)
        row = Int32(2)
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.driver.activation_is_gated):
                row = Int32(0)
                if nt >= n_tiles // Int32(2):
                    row = Int32(1)
            else:
                row = Int32(1)
        if combined >= Int32(0) and combined < total:
            descriptor = descriptor_map[row * total + combined].to(Int32)
            if descriptor >= Int32(0):
                d_tier = descriptor >> Int32(self.descriptor_bits)
                d_local = descriptor & Int32((1 << self.descriptor_bits) - 1)
                lim = Int32(cutlass.select_(
                    row == Int32(1), self._slot_pick(d_tier, *self._slot["b1"]),
                    self._slot_pick(d_tier, *self._slot["b0"]),
                ))
                if d_tier < Int32(WS16S_SLOTS) and d_local < lim:
                    tier = d_tier
                    local = d_local
        return rb, nt, combined, tier, local

    @cute.jit
    def _ws_weight_row(
        self,
        is_fc1: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        nt: Int32,
        n_tiles: Int32,
        local: Int32,
        tier: Int32,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        combined: Int32,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
    ):
        """The stock weight-row address (both tile orders) with the tile words, weight base and gate count read from
        the slot table (``tier`` is the slot; the tier arguments are unused)."""
        words = self._slot_pick(tier, *self._slot["tw"])
        wbase = self._slot_w(tier)
        gate_count = self._slot_pick(tier, *self._slot["b0"])
        tile_u32 = words.to(Int64)
        row_bytes = Int32(self.ws_n16 * 4) * words
        local_n16 = Int64(0)
        if cutlass.const_expr(self.fitq_n64_major):
            k16_total = Int64(k_size // 16)
            if cutlass.const_expr(is_fc1 and self.driver.activation_is_gated):
                half_n16 = Int64(n_total // 32)
                proj = Int64(0)
                if nt >= n_tiles // Int32(2):
                    proj = Int64(1)
                local_n16 = Int64(nt) * Int64(self.ws_n16) - proj * half_n16
                proj_expert_u32 = k16_total * half_n16 * tile_u32
                plane_u32 = gate_count.to(Int64) * proj_expert_u32
                first_u32 = (
                    proj * plane_u32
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
        elif cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.driver.activation_is_gated):
                half_n16 = Int64(n_total // 32)
                proj = Int64(0)
                if nt >= n_tiles // Int32(2):
                    proj = Int64(1)
                local_n16 = Int64(nt) * Int64(self.ws_n16) - proj * half_n16
                proj_expert_u32 = Int64(k_size // 16) * half_n16 * tile_u32
                plane_u32 = gate_count.to(Int64) * proj_expert_u32
                first_u32 = proj * plane_u32 + Int64(local) * proj_expert_u32 + local_n16 * tile_u32
                stride_u32 = half_n16 * tile_u32
            else:
                n16_total = Int64(n_total // 16)
                local_n16 = Int64(nt) * Int64(self.ws_n16)
                first_u32 = Int64(local) * Int64(k_size // 16) * n16_total * tile_u32 + local_n16 * tile_u32
                stride_u32 = n16_total * tile_u32
        else:
            n16_total = Int64(n_total // 16)
            first_u32 = (
                Int64(local) * Int64(k_size // 16) * n16_total * tile_u32
                + Int64(nt) * Int64(self.ws_n16) * tile_u32
            )
            stride_u32 = n16_total * tile_u32
        return wbase + first_u32 * Int64(4), stride_u32 * Int64(4), row_bytes

    @cute.jit
    def _ws_issue_bc(
        self,
        base: Int32,
        slot: Int32,
        unit: Int32,
        wrow0: Int64,
        wstride: Int64,
        row_bytes: Int32,
        last_reader: Int32,
        ctier: Int32 = Int32(0),
    ):
        """The stock weight-unit copy (four K16 rows of one tile; N64-major: one slab per N64 group) with the slab
        width read from the slot's tile words (``ctier`` is the slot)."""
        bar = base + Int32(self.ws_bar_bc_full) + slot * Int32(_BARRIER_BYTES)
        dst = base + Int32(self.ws_bc_off) + slot * Int32(self.ws_bc_slot)
        if cutlass.const_expr(self.fitq_n64_major):
            n_groups = self.ws_n16 // 4
            # 16 tiles (4 K16 x 4 N16) of the slot's code: 64 x its tile words bytes.
            group_slab_bytes = Int32(64) * self._slot_pick(ctier, *self._slot["tw"])
            _mbar_arrive_expect_tx(bar, Int32(n_groups) * group_slab_bytes)
            if last_reader != Int32(0):
                policy = create_l2_evict_first_policy()
                for g in cutlass.range_constexpr(n_groups):
                    cp_async_bulk_g2s_mbar_l2hint(
                        dst + Int32(g) * group_slab_bytes,
                        wrow0 + Int64(g) * wstride + Int64(unit) * Int64(group_slab_bytes),
                        group_slab_bytes,
                        bar,
                        policy,
                    )
            else:
                for g in cutlass.range_constexpr(n_groups):
                    cp_async_bulk_g2s_mbar(
                        dst + Int32(g) * group_slab_bytes,
                        wrow0 + Int64(g) * wstride + Int64(unit) * Int64(group_slab_bytes),
                        group_slab_bytes,
                        bar,
                    )
        else:
            _mbar_arrive_expect_tx(bar, row_bytes * Int32(4))
            if last_reader != Int32(0):
                policy = create_l2_evict_first_policy()
                for q in cutlass.range_constexpr(4):
                    k16 = unit * Int32(4) + Int32(q)
                    cp_async_bulk_g2s_mbar_l2hint(
                        dst + Int32(q) * row_bytes, wrow0 + Int64(k16) * wstride, row_bytes, bar, policy,
                    )
            else:
                for q in cutlass.range_constexpr(4):
                    k16 = unit * Int32(4) + Int32(q)
                    cp_async_bulk_g2s_mbar(dst + Int32(q) * row_bytes, wrow0 + Int64(k16) * wstride, row_bytes, bar)

    # ------------------------------------------------------------------ producer
    # Copied from mixed_trellis_ws.W4A16MixedTrellisWSKernel._ws_producer with the asserted edits of gen_fitq2_slots_ws_a16.py (marked [slots]).
    @cute.jit
    def _ws_producer(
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
        """Loads and FC1 rotation. Three cursors walk the CTA's tiles (tile
        cta + i * grid, whole K per tile, the cooperative whole-tile order):
        compressed weights (units of 64 K), input rows (blocks of 128 K) and
        the block cursor. Block-cursor iteration j publishes the tile header
        at a tile's first block, rotates block j, then refills the A slot and
        the two weight units the consumers released when they finished block
        j - 1, so loads run up to (A stages - 1) blocks and (weight stages)
        units ahead of the consumers."""
        lane = ptid & Int32(31)
        l16 = lane & Int32(15)
        if cutlass.const_expr(self.driver.activation_is_gated):
            half_tiles = (n_total // 2 + self.ws_n - 1) // self.ws_n
            n_tiles = Int32(2 * half_tiles if (self.compact_weights and is_fc1) else n_total // self.ws_n)
        else:
            n_tiles = Int32(
                (n_total + self.ws_n - 1) // self.ws_n
                if (self.compact_weights and is_fc1)
                else n_total // self.ws_n
            )
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
        total_tiles = route_blocks * n_tiles
        live = active_m * Int32(self.top_k)
        total_experts = tier0_num_experts + tier1_num_experts
        na = self.ws_a_stages
        nc = self.ws_bc_stages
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
        a_bar_base = Int32(self.ws_bar_a_full)
        if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
            a_bar_base = Int32(self.ws_bar_a_raw)
        claim_base = base + Int32(self.ws_claim_off)
        if cutlass.const_expr((is_fc1 and self.ws_fused_fc1_act) or self.ws_sub_shift == 1):
            if ptid == Int32(0):
                st_shared_i32(claim_base + Int32(4 * _CLAIM_SLOTS), Int32(-1))
        counter_addr = get_ptr_as_int64(workspace, Int32(0))
        claim = (cta, grid, total_tiles, claim_base, counter_addr, ptid, packed_route_indices, live)
        nclaimed = Int32(0)

        # Weight cursor and prologue.
        jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim(
            is_fc1, Int32(0), nclaimed, *claim, *meta
        )
        c_units = self._ws_live_k(is_fc1, _ccomb, descriptor_map, total_experts) // Int32(64)
        cu = Int32(0)
        crow0 = Int64(0)
        cstride = Int64(0)
        crow_bytes = Int32(0)
        clast = Int32(0)
        if ct < total_tiles and ptid == Int32(0):
            crow0, cstride, crow_bytes = self._ws_weight_row(
                is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                tier0_lo_experts, tier1_lo_experts, _ccomb, descriptor_map, total_experts,
            )
            clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)
        bc_issued = Int32(0)
        for i in cutlass.range_constexpr(nc):
            if ct < total_tiles:
                if ptid == Int32(0):
                    self._ws_issue_bc(base, Int32(i), cu, crow0, cstride, crow_bytes, clast, ctier)
                bc_issued += Int32(1)
                cu += Int32(1)
                if cu == c_units:
                    cu = Int32(0)
                    jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim(
                        is_fc1, jc, nclaimed, *claim, *meta
                    )
                    if ct < total_tiles:
                        c_units = self._ws_live_k(is_fc1, _ccomb, descriptor_map, total_experts) // Int32(64)
                        if ptid == Int32(0):
                            crow0, cstride, crow_bytes = self._ws_weight_row(
                                is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                                tier0_lo_experts, tier1_lo_experts, _ccomb, descriptor_map, total_experts,
                            )
                            clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)

        # Input-row cursor and prologue.
        rows = cute.make_rmem_tensor((self.ws_m // 8,),
            Int64 if self.row_addresses and is_fc1 and not self.ws_prerotate else Int32)
        ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim(
            is_fc1, Int32(0), nclaimed, *claim, *meta
        )
        a_blocks = self._ws_live_k(is_fc1, _acomb, descriptor_map, total_experts) // Int32(128)
        ab = Int32(0)
        prev_arb = Int32(-1)
        if at < total_tiles:
            self._ws_load_rows(is_fc1, k_size, rows, packed_route_indices, arb, ptid, live, a_src)
            prev_arb = arb
        a_issued = Int32(0)
        for i in cutlass.range_constexpr(na):
            if at < total_tiles:
                if cutlass.const_expr(self.ws_cur_coop):
                    self._ws_issue_suh(
                        k_size, gate_suh, up_suh, base, Int32(i), ab, ptid, _acomb, _ant, n_tiles
                    )
                self._ws_issue_a_any(
                    is_fc1, k_size, a_src, rows, base, Int32(i), ab, ptid,
                    base + a_bar_base + Int32(i * _BARRIER_BYTES),
                    up_suh, _ant, n_tiles,
                )
                a_issued += Int32(1)
                ab += Int32(1)
                if ab == a_blocks:
                    ab = Int32(0)
                    ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim(
                        is_fc1, ja, nclaimed, *claim, *meta
                    )
                    if at < total_tiles:
                        a_blocks = self._ws_live_k(is_fc1, _acomb, descriptor_map, total_experts) // Int32(128)
                        if arb != prev_arb:
                            self._ws_load_rows(is_fc1, k_size, rows, packed_route_indices, arb, ptid, live, a_src)
                            prev_arb = arb
        a_arrived = Int32(0)
        if cutlass.const_expr(self.ernie_pipe):
            if a_issued >= Int32(na):
                cute.arch.cp_async_wait_group(na - 1)
                _mbar_arrive(base + a_bar_base)
                a_arrived = Int32(1)
            elif a_issued > Int32(0):
                cute.arch.cp_async_wait_group(0)
                for k in cutlass.range_constexpr(na):
                    if Int32(k) < a_issued:
                        _mbar_arrive(base + a_bar_base + Int32(k * _BARRIER_BYTES))
                a_arrived = a_issued

        # Block cursor.
        jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim(
            is_fc1, Int32(0), nclaimed, *claim, *meta
        )
        blk = Int32(0)
        ti = Int32(0)
        suh_next = cute.make_rmem_tensor((4,), Uint32)
        while dt < total_tiles:
            live_k = self._ws_live_k(is_fc1, dcomb, descriptor_map, total_experts)
            blocks_per_tile = live_k // Int32(128)
            dvalid = Int32(0)
            if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
                dvalid = self._ws_valid_rows(packed_route_indices, drb, live, lane)
            elif ptid < Int32(32):
                dvalid = self._ws_valid_rows(packed_route_indices, drb, live, lane)
            scale = cutlass.Float32(0.0)
            row_scales = None
            # [slots] FITQ publishes a unit and row-scale address. EXL3 publishes one scalar by local
            # expert, shared by gate and up even when their counts differ. No unit header precedes it.
            if cutlass.const_expr(self.ws_fitq):
                row_scales = Int64(0)
                if ptid == Int32(0):
                    scale = self._slot_unit_dyn(dtier)
                    row_scales = self._slot_row_scales(is_fc1, n_total, dtier, dlocal, dnt, dcomb)
            elif ptid == Int32(0):
                scale = ld_global_nc_f32(self._slot_g(dtier) + Int64(dlocal) * Int64(4))
            live_n = Int32(n_total)
            if cutlass.const_expr(self.compact_weights and is_fc1 and self.ws_n == 192):
                if ptid == Int32(0) and dcomb >= Int32(0) and dcomb < total_experts:
                    live_n = descriptor_map[Int64(3) * Int64(total_experts) + Int64(dcomb)].to(Int32)
            # [slots] The header's tier word carries the slot's runtime code (the consumer's dispatch key).
            self._ws_publish_tile(
                base, ti, dvalid, drb, dnt, self._slot_code(dtier), scale,
                packed_route_indices, live, ptid, self._rag_header_k(is_fc1, n_total, live_k, dnt, dcomb), live_n,
                False, dcomb, bool(is_fc1 and self.ws_fused_fc1_act), row_scales,
            )
            ti += Int32(1)
            suh_addr = Int64(0)
            if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
                if cutlass.const_expr(self.driver.activation_is_gated):
                    suh_off = dcomb * Int32(k_size) + l16 * Int32(8)
                    suh_addr = get_ptr_as_int64(gate_suh, suh_off)
                    if dnt >= n_tiles // Int32(2):
                        suh_addr = get_ptr_as_int64(up_suh, suh_off)
                else:
                    suh_off = Int64(dcomb) * Int64(k_size) + Int64(l16 * Int32(8))
                    suh_addr = get_ptr_as_int64(up_suh, suh_off)
                w0, w1, w2, w3 = ld_global_nc_v4_u32(suh_addr)
                suh_next[0], suh_next[1], suh_next[2], suh_next[3] = w0, w1, w2, w3
            b = Int32(0)
            while b < blocks_per_tile:
                if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
                    suh_w = (suh_next[0], suh_next[1], suh_next[2], suh_next[3])
                    if b + Int32(1) < blocks_per_tile:
                        # The next block's SUH words load under this block's
                        # wait and rotation.
                        w0, w1, w2, w3 = ld_global_nc_v4_u32(
                            suh_addr + Int64(b + Int32(1)) * Int64(256)
                        )
                        suh_next[0], suh_next[1], suh_next[2], suh_next[3] = w0, w1, w2, w3
                    a_slot = blk % Int32(na)
                    _mbar_wait(
                        base + Int32(self.ws_bar_a_raw) + a_slot * Int32(_BARRIER_BYTES),
                        (blk // Int32(na)) & Int32(1),
                    )
                    if cutlass.const_expr(self.ws_wire):
                        self._ws_rotate_block_wire(base, a_slot, dvalid, suh_w, ptid)
                    elif cutlass.const_expr("norot" not in self.ws_exp):
                        self._ws_rotate_block(base, a_slot, dvalid, suh_w, ptid)
                    _mbar_arrive(base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES))
                if blk >= Int32(1):
                    # On ernie_pipe / pipelined Q, consumers release bc[slot0] at q==3
                    # before a_slot and bc[slot1] at block end, so issue _u=0 first.
                    bc_iters_before_a = (
                        1
                        if (
                            self.ernie_pipe
                            or self.ws_q
                        )
                        else 0
                    )
                    for _u in cutlass.range_constexpr(bc_iters_before_a):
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
                                    self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                )
                                if ct < total_tiles:
                                    c_units = self._ws_live_k(is_fc1, _ccomb, descriptor_map, total_experts) // Int32(64)
                                    if ptid == Int32(0):
                                        crow0, cstride, crow_bytes = self._ws_weight_row(
                                            is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier,
                                            t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                            _ccomb, descriptor_map, total_experts,
                                        )
                                        clast = self._ws_last_block(
                                            block_expert_ids, _crb, route_blocks
                                        )
                    if at < total_tiles:
                        fill = a_issued % Int32(na)
                        _mbar_wait(
                            base + Int32(self.ws_bar_a_empty) + fill * Int32(_BARRIER_BYTES),
                            ((a_issued // Int32(na)) & Int32(1)) ^ Int32(1),
                        )
                        if cutlass.const_expr(self.ws_cur_coop):
                            self._ws_issue_suh(
                                k_size, gate_suh, up_suh, base, fill, ab, ptid, _acomb, _ant, n_tiles
                            )
                        self._ws_issue_a_any(
                            is_fc1, k_size, a_src, rows, base, fill, ab, ptid,
                            base + a_bar_base + fill * Int32(_BARRIER_BYTES),
                            up_suh, _ant, n_tiles,
                        )
                        a_issued += Int32(1)
                        ab += Int32(1)
                        if ab == a_blocks:
                            ab = Int32(0)
                            ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = (
                                self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                            )
                            if at < total_tiles:
                                a_blocks = self._ws_live_k(is_fc1, _acomb, descriptor_map, total_experts) // Int32(128)
                                if arb != prev_arb:
                                    self._ws_load_rows(
                                        is_fc1, k_size, rows, packed_route_indices, arb, ptid, live, a_src
                                    )
                                    prev_arb = arb
                    for _u in cutlass.range_constexpr(2 - bc_iters_before_a):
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
                                    self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                )
                                if ct < total_tiles:
                                    c_units = self._ws_live_k(is_fc1, _ccomb, descriptor_map, total_experts) // Int32(64)
                                    if ptid == Int32(0):
                                        crow0, cstride, crow_bytes = self._ws_weight_row(
                                            is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier,
                                            t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                            _ccomb, descriptor_map, total_experts,
                                        )
                                        clast = self._ws_last_block(
                                            block_expert_ids, _crb, route_blocks
                                        )
                blk += Int32(1)
                b += Int32(1)
                if cutlass.const_expr(self.ernie_pipe):
                    if a_arrived < a_issued:
                        if at < total_tiles:
                            cute.arch.cp_async_wait_group(max(0, na - 2))
                            arr_slot = a_arrived % Int32(na)
                            _mbar_arrive(base + a_bar_base + arr_slot * Int32(_BARRIER_BYTES))
                            a_arrived += Int32(1)
                        else:
                            cute.arch.cp_async_wait_group(0)
                            while a_arrived < a_issued:
                                arr_slot = a_arrived % Int32(na)
                                _mbar_arrive(base + a_bar_base + arr_slot * Int32(_BARRIER_BYTES))
                                a_arrived += Int32(1)
            jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim(
                is_fc1, jd, nclaimed, *claim, *meta
            )
        # End of the CTA's tiles.
        self._ws_publish_tile(
            base, ti, Int32(-1), Int32(0), Int32(0), Int32(0), cutlass.Float32(0.0),
            packed_route_indices, live, ptid, Int32(0), Int32(0), True,
        )
        if cutlass.const_expr(self.ws_dynamic):
            # Every CTA's claims precede its arrival (acq_rel); the last CTA
            # to arrive rearms the counters for the next launch.
            if ptid == Int32(0):
                done_addr = get_ptr_as_int64(workspace, Int32(1))
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                    _st_relaxed_gpu_u32(counter_addr, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))

    # ------------------------------------------------------------------ code dispatch
    @cute.jit
    def _ws_code_dispatch(
        self,
        lo: cutlass.Constexpr[int],
        hi: cutlass.Constexpr[int],
        is_fc1: cutlass.Constexpr,
        code: Int32,
        active: cutlass.Constexpr,
        live_k: Int32,
        acc,
        base: Int32,
        lut_addr: Int64,
        tid: Int32,
        step: Int32,
        blk: Int32,
    ):
        """Balanced uniform-branch tree over ``dispatch_order[lo:hi]`` to one menu code's K loop; the default leaf
        traps. Each body gets an opaque copy of ``base`` and ``tid``."""
        if cutlass.const_expr(hi - lo == 1):
            if code == Int32(self.dispatch_order[lo][0]):
                ci = self.dispatch_order[lo][1]
                if cutlass.const_expr(self.ws_fitq):
                    step, blk = self._ws_kloop_a16_pair(
                        is_fc1, ci, active, live_k, acc, _opaque_i32(base), lut_addr, _opaque_i32(tid), step, blk,
                    )
                else:
                    step, blk = self._ws_kloop(
                        is_fc1, ci, active, live_k, acc, _opaque_i32(base), lut_addr, _opaque_i32(tid), step, blk,
                    )
            else:
                _ws16s_trap()
        else:
            mid = (lo + hi) // 2
            if code < Int32(self.dispatch_order[mid][0]):
                step, blk = self._ws_code_dispatch(
                    lo, mid, is_fc1, code, active, live_k, acc, base, lut_addr, tid, step, blk)
            else:
                step, blk = self._ws_code_dispatch(
                    mid, hi, is_fc1, code, active, live_k, acc, base, lut_addr, tid, step, blk)
        return step, blk

    # Copied from mixed_trellis_ws.W4A16MixedTrellisWSKernel._ws_kloop_q_pipe with the asserted edits of gen_fitq2_slots_ws_a16.py (marked [slots]).
    @cute.jit
    def _ws_kloop_q_pipe(
        self,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: Int32,
        acc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
    ):
        """Pipelined FITQ 2.0 Option-C WS A16 consumer K loop for all trellis codes."""
        bits = self.ws_bits[tier_idx]
        kind = self.ws_codes[tier_idx]  # [slots] the menu code's FITQ 2.0 kind
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        mb_count = self.ws_mb
        blocks = Int32(k_size // 128)
        tile_bytes = trellis_tile_bytes(bits)
        row_bytes = (4 if self.fitq_n64_major else self.ws_n16) * tile_bytes
        lrow = lane & Int32(15)
        lrow7 = lane & Int32(7)
        lchunk = lane >> Int32(4)

        fast_k8 = fitq2_is_k8(kind)
        jj_count = self.ws_jj
        if cutlass.const_expr(self.fitq_n64_major):
            t_off = fitq2_n64_major_ws_smem_tile_offset(
                cw * Int32(jj_count), tile_bytes, slab_k16s=4
            )
        else:
            t_off = cw * Int32(jj_count * tile_bytes)
        if cutlass.const_expr(fast_k8):
            c_off, f_off = fitq2_k8_lane_offsets(lane, kind)
            mixed = True  # [slots] a class binary always serves several codes (the paired mixed form)
            qc = fitq2_k8_lane_consts(lane, kind, lean=mixed and mb_count >= 4)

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

            # Prefetch q = 0, jj = 0 planar weight words.
            if cutlass.const_expr(fast_k8):
                w_cur = fitq2_k8_load_shared(bc0 + t_off, c_off, f_off, kind)

            for q in cutlass.range_constexpr(8):
                chain = (q % 4) // 2
                bc_q = bc0 if cutlass.const_expr(q < 4) else bc1
                c = Int32(2 * q) + lchunk
                pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                a_addr_q = a_row_base + pos * Int32(16)
                a_regs = []
                for mb in cutlass.range_constexpr(active):
                    a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
                for jj in cutlass.range_constexpr(jj_count):
                    # Decode to the two code words first, so the tile words die before the next
                    # fragment's words load (behind this fragment's FP16 conversion and HMMA).
                    if cutlass.const_expr(fast_k8):
                        r0, r1 = fitq2_k8_to_codes(
                            w_cur[0], w_cur[1], w_cur[2], w_cur[3], qc, kind
                        )
                    else:
                        addr = bc_q + t_off + Int32((q % 4) * row_bytes + jj * tile_bytes)
                        r0, r1 = fitq2_load_lane_codes_shared(addr, lane, kind)
                    if cutlass.const_expr(q == 3 and jj + 1 == jj_count):
                        _fence_proxy_async_shared_cta()
                        _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                        _mbar_wait(
                            base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                            ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                        )
                    if cutlass.const_expr(fast_k8 and (jj + 1 < jj_count or q < 7)):
                        next_q = q + (jj + 1) // jj_count
                        bc_n = bc0 if cutlass.const_expr(next_q < 4) else bc1
                        disp = Int32((next_q % 4) * row_bytes + ((jj + 1) % jj_count) * tile_bytes)
                        w_cur = fitq2_k8_load_shared(bc_n + t_off + disp, c_off, f_off, kind)
                    b_frag = fitq2_codes_to_half2x4(r0, r1, kind)
                    self._ws_mma_step(active, mb_count, chain, jj, acc, a_regs, b_frag)

            _fence_proxy_async_shared_cta()
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
            step += Int32(8)
            blk += Int32(1)
            b += Int32(1)
        return step, blk

    # Copied from mixed_trellis_ws.W4A16MixedTrellisWSKernel._ws_kloop with the asserted edits of gen_fitq2_slots_ws_a16.py (marked [slots]).
    @cute.jit
    def _ws_kloop(
        self,
        is_fc1: cutlass.Constexpr,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: Int32,
        acc,
        base: Int32,
        lut_addr: Int64,
        tid: Int32,
        step: Int32,
        blk: Int32,
    ):
        """One tile's K loop. Each 128-wide block waits once for its A slot
        and both compressed units, then runs eight K16 steps
        (window loads, t256 decode of this warp's two N16 records, ldmatrix of
        the ``active`` occupied M16 fragments, MMAs into the step's chain) and
        releases the slots."""
        bits = self.ws_bits[tier_idx]
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        mb_count = self.ws_mb
        blocks = Int32(k_size // 128)
        row_bytes = (4 if self.fitq_n64_major else self.ws_n16) * trellis_tile_bytes(bits)
        lrow = lane & Int32(15)
        lrow7 = lane & Int32(7)
        lchunk = lane >> Int32(4)
        gemm = self.menu_tiers[tier_idx].fc2  # [slots] the menu code's GEMM
        if cutlass.const_expr(is_fc1):
            gemm = self.menu_tiers[tier_idx].fc1
        fitq_fast = (
            gemm.fitq
            and fitq2_is_k8(self.ws_codes[tier_idx])
            and "nodecode" not in self.ws_exp
            and "nomma" not in self.ws_exp
        )
        if cutlass.const_expr(fitq_fast):
            kind = self.ws_codes[tier_idx]
            c_off, f_off = fitq2_k8_lane_offsets(lane, kind)
            consts = fitq2_k8_lane_consts(lane, kind)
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
                base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                (blk // Int32(na)) & Int32(1),
            )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
            a_row_base = a_base + lrow * Int32(256)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)
            for q in cutlass.range_constexpr(8):
                chain = (q % 4) // 2
                row_addr = (bc0 if cutlass.const_expr(q < 4) else bc1) + Int32((q % 4) * row_bytes)
                c = Int32(2 * q) + lchunk
                pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                a_addr_q = a_row_base + pos * Int32(16)
                if cutlass.const_expr(fitq_fast):
                    self._ws_kloop_step_fitq(
                        bits, kind, active, mb_count, chain, acc, a_addr_q, row_addr, cw,
                        c_off, f_off, consts,
                    )
                else:
                    self._ws_kloop_step(
                        gemm, bits, active, mb_count, chain, acc, a_addr_q, row_addr, lane,
                        cw, lut_addr,
                    )
            _fence_proxy_async_shared_cta()
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
            step += Int32(8)
            blk += Int32(1)
            b += Int32(1)
        return step, blk

    # Copied from mixed_trellis_ws.W4A16MixedTrellisWSKernel._ws_consumer with the asserted edits of gen_fitq2_slots_ws_a16.py (marked [slots]).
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
        acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(n_acc)]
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
                # [slots] The slot's runtime code (the producer writes it in the header word 3).
                code = ld_shared_i32_relaxed(hdr + Int32(12))
                scale = ld_shared_f32(hdr + Int32(16))
                # The epilogues re-read the row-scale address from the header
                # (_ws_epilogue_row_scales) rather than holding it across the K
                # loop, where it spilled at the 168-register cap (#1067).
                # A warp covers 32 or 64 columns. Hold one pair per lane
                # across the K loop and redistribute in the epilogue.
                scale_lane = None
                # The wider split-trellis FC1 K loop needs the register for its
                # own operands. Its unfused epilogue loads scales as before.
                if cutlass.const_expr(
                    self.ws_gather_scales and (not is_fc1 or (self.ws_q and not self.ws_fused_fc1_act))
                ):
                    pairs = 8 * self.ws_jj
                    pair = (tid >> Int32(5)) * Int32(pairs) + (tid & Int32(pairs - 1))
                    scale_lane = self._fitq_load_pair(
                        self._rag_rs(self._ws_header_row_scales(hdr), self._rag_dead(is_fc1, tid, hdr)),
                        Int64(pair) * Int64(2)
                    )
                live_k = Int32(k_size)
                if cutlass.const_expr(self.compact_weights):
                    live_k = ld_shared_i32_relaxed(hdr + Int32(20))
                elif cutlass.const_expr(self.ws_pair_header_k and not (self.ragged and is_fc1)):
                    # (a ragged FC1 keeps its constant K: its header word 7 is the half-tile flag)
                    live_k = ld_shared_i32_relaxed(hdr + Int32(28))
                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = cutlass.Float32(0.0)
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)
                for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                    if occupied == Int32(active):
                        # [slots] K-loop factoring: one K-loop call per menu code at this unrolled site, chosen by
                        # the slot's runtime code (tile header). A code outside the menu traps.
                        step, blk = self._ws_code_dispatch(
                            0, len(self.dispatch_order), is_fc1, code, active, live_k, acc, base, lut_addr, tid,
                            step, blk,
                        )
                        if cutlass.const_expr(is_fc1 and self.ws_fused_fc1_act):
                            half_tiles = Int32((n_total // 2) // self.ws_n)
                            if nt < half_tiles:
                                self._ws_store_gate(
                                    active, acc, tid, base, valid, scale,
                                    self._ws_epilogue_row_scales(hdr),
                                )
                            else:
                                self._ws_store_fused_up(
                                    active, acc, tid, base, hdr, nt - half_tiles, valid,
                                    scale, c_out, intermediate_rotations,
                                    self._ws_epilogue_row_scales(hdr),
                                )
                        elif cutlass.const_expr(self._rag_has_half(is_fc1)):
                            # [ragged] the warps of a half tile's missing half store nothing.
                            dead = self._rag_dead(is_fc1, tid, hdr)
                            if dead == Int32(0):
                                self._ws_store(
                                    active, n_total, acc, tid, hdr, nt, valid, scale, c_out,
                                    self._ws_epilogue_row_scales(hdr), scale_lane=scale_lane,
                                )
                        else:
                            self._ws_store(
                                active, n_total, acc, tid, hdr, nt, valid, scale, c_out,
                                self._ws_epilogue_row_scales(hdr), scale_lane=scale_lane,
                            )
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)

    # ------------------------------------------------------------------ slot-ABI kernels
    @cute.kernel
    def ws_fc1_kernel(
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
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        trellis_lut: cute.Tensor,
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
        workspace: cute.Tensor,
        ragged_map: cute.Tensor | None = None,
    ):
        self._slot_bind((s0_w, s1_w, s2_w, s3_w), (s0_g, s1_g, s2_g, s3_g), (code0, code1, code2, code3),
                        (s0_gate, s1_gate, s2_gate, s3_gate), (s0_up, s1_up, s2_up, s3_up), ragged_map, total_experts)
        # The stock GEMM body; its tier arguments feed only overridden methods (total = total_experts + 0).
        self._ws_gemm(
            True, a_src, s0_w, s1_w, s0_g, s1_g, c_out, a_src, packed_route_indices, block_expert_ids,
            packed_route_count, descriptor_map, gate_suh, up_suh, trellis_lut, total_experts, Int32(0),
            s0_gate, s1_gate, s0_up, s1_up, active_m, workspace,
        )

    @cute.kernel
    def ws_fc2_kernel(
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
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        trellis_lut: cute.Tensor,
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
        workspace: cute.Tensor,
        ragged_map: cute.Tensor | None = None,
    ):
        self._slot_bind((s0_w, s1_w, s2_w, s3_w), (s0_g, s1_g, s2_g, s3_g), (code0, code1, code2, code3),
                        (s0_down, s1_down, s2_down, s3_down), (s0_down, s1_down, s2_down, s3_down), ragged_map,
                        total_experts)
        self._ws_gemm(
            False, a_src, s0_w, s1_w, s0_g, s1_g, c_out, a_src, packed_route_indices, block_expert_ids,
            packed_route_count, descriptor_map, a_src, a_src, trellis_lut, total_experts, Int32(0),
            s0_down, s1_down, s0_down, s1_down, active_m, workspace,
        )

    @cute.kernel
    def ws_act_slots_kernel(
        self,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
        active_m: Int32,
    ):
        """The stock activation launch (``ws_act_kernel``) over ``E`` combined experts (its rotations are
        ``E``-row)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        self.driver._run_activation_ws_chunked(
            fc1, activated, intermediate_rotations, packed_route_indices, block_expert_ids, packed_route_count,
            descriptor_map, total_experts, total_experts, Int32(tidx), Int32(bidx), Int32(gdim), active_m,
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
        ragged_map_ptr: cute.Pointer | None = None,
    ):
        """Slot ABI (the per-tier scale pointers, ``topk_weights``, the split-K scratch and the FC2 top-k sum are the
        caller's, as in the paired WS A16 entry). The launches follow the paired ``__call__``: optional hoisted
        input rotation, FC1, activation, FC2. Ragged programs (#1537) take ``ragged_map_ptr`` (``int32[3 * E]``,
        :func:`.fitq2_slots.ragged_map_words`) and launch :meth:`ws_ragged_zero_kernel` before FC2."""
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
        for s in cutlass.range_constexpr(WS16S_SLOTS):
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
            if cutlass.const_expr(self.ws_fitq):
                g13s.append(flat(slot_ptrs[s][2], p13 * Int64(self.intermediate_size)))
                g2s.append(flat(slot_ptrs[s][3], p2 * Int64(self.hidden_size)))
            else:
                nscale = cutlass.select_(gate_counts[s] > up_counts[s], gate_counts[s], up_counts[s])
                g13s.append(flat(slot_ptrs[s][2], Int64(cutlass.select_(nscale < Int32(1), Int32(1), nscale))))
                g2s.append(flat(slot_ptrs[s][3], p2))
        descriptor_map = flat(descriptor_map_ptr, Int64(3) * experts64)
        rot_mult = 3 if is_gated else 2
        intermediate_rotations = flat(intermediate_rotations_ptr, experts64 * Int64(rot_mult * self.intermediate_size))
        gate_suh = flat(gate_suh_ptr, experts64 * Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, experts64 * Int64(self.hidden_size))
        trellis_lut = flat(trellis_lut_ptr, Int64(_SQG_XOR_CHEB_T12_LUT_ENTRIES))
        rotation_input = flat(rotation_input_ptr, active_m.to(Int64) * Int64(self.hidden_size))
        rag_tail = ()
        if cutlass.const_expr(self.ragged):
            rag_tail = (flat(ragged_map_ptr, Int64(3) * experts64),)

        if cutlass.const_expr(self.ws_prerotate):
            global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(Int64))
            self.ws_rotation_kernel(
                rotation_input, rotation_gate, rotation_up, gate_suh, up_suh,
                raw_topk_ids, global_to_combined, route_num_experts, total_experts, active_m,
            ).launch(grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1), block=[self.cta_threads, 1, 1],
                     stream=stream)
            rotation_input = rotation_gate
            gate_suh = rotation_gate
            up_suh = rotation_up
        self._ws_set_phase(True)
        self.ws_fc1_kernel(
            rotation_input, w13s[0], g13s[0], w13s[1], g13s[1], w13s[2], g13s[2], w13s[3], g13s[3], fc1,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map, gate_suh, up_suh,
            trellis_lut, total_experts, *codes, *gate_counts, *up_counts, active_m, workspace, *rag_tail,
        ).launch(grid=(grid_x, 1, 1), block=[self.ws_threads, 1, 1], min_blocks_per_mp=1, stream=stream)
        self.ws_act_slots_kernel(
            fc1, activated, intermediate_rotations, packed_route_indices, block_expert_ids, packed_route_count,
            descriptor_map, total_experts, active_m,
        ).launch(grid=(grid_x * Int32(self.ws_act_ctas_per_sm), 1, 1), block=[self.driver.cta_threads, 1, 1],
                 stream=stream)
        self._ws_set_phase(False)
        if cutlass.const_expr(self.ragged):
            self.ws_ragged_zero_kernel(
                fc2, packed_route_indices, block_expert_ids, packed_route_count, rag_tail[0], total_experts,
                active_m,
            ).launch(grid=(grid_x, 1, 1), block=[self.ragged_zero_threads, 1, 1], stream=stream)
        self.ws_fc2_kernel(
            activated, w2s[0], g2s[0], w2s[1], g2s[1], w2s[2], g2s[2], w2s[3], g2s[3], fc2,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map, trellis_lut,
            total_experts, *codes, *fc2_counts, active_m, workspace, *rag_tail,
        ).launch(grid=(grid_x, 1, 1), block=[self.ws_threads, 1, 1], min_blocks_per_mp=1, stream=stream)
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words


class FitqWsA16Slots(_WsA16SlotsMixin, W4A16MixedTrellisWSKernel):
    """WS A16 prefill class binary (SM120 and SM121)."""

    def __init__(
        self,
        *,
        driver,
        menu_tiers,
        slot_class: str,
        max_shared_mem: int,
        descriptor_bits: int = 9,
        ws_tile_n: tuple[int, int] | None = None,
        input_stages: int | None = None,
        dynamic_tiles: bool = False,
        prerotate: bool | None = None,
        ragged: bool = False,
    ):
        tier0, tier1 = _surrogate_pair(menu_tiers)
        super().__init__(
            driver=driver, tier0=tier0, tier1=tier1, max_shared_mem=max_shared_mem, descriptor_bits=descriptor_bits,
            input_format="bf16", ws_tile_n=ws_tile_n, input_stages=input_stages, dynamic_tiles=dynamic_tiles,
            activations="a16", compact_weights=False, prerotate=prerotate, row_addresses=False, fc2_dtype="fp16",
        )
        self._slots_setup(menu_tiers, slot_class, ragged)
        self._ws_set_phase(True)
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words


__all__ = [
    "WS16S_ABSENT_CODE",
    "WS16S_CLASSES",
    "WS16S_CLASS_ORDER",
    "WS16S_MARKERS",
    "WS16S_RAGGED_VERSION",
    "WS16S_SLOTS",
    "WS16S_VERSION",
    "FitqWsA16Slots",
    "ws16s_canonical_kind",
    "ws16s_class_for",
    "ws16s_class_menu",
    "ws16s_marker_kind",
]
