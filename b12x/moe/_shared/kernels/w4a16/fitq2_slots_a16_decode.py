"""Generic A16 routed decode for up to four FITQ 2.0 or EXL3 widths per MoE layer (#1053, #1479).

This is the cooperative W4A16 mixed-Trellis kernel (:class:`W4A16MixedTrellisKernel`, the "generic decode") on the
slot ABI of DESIGN-1053 section 1.4(i). It serves every layer the SM120 C6 dedicated decode does not (SM121, and SM120
layers holding fq2p5 / fq3p5 / fq4p5 / fq5 / fq5p5). One class binary per (arch, geometry, width class, tile order)
serves every layer whose codes lie in the class menu. Each layer binds :data:`A16G_SLOTS` = 4 slots; a slot carries a
runtime code id (the planner marker, e.g. 20125), its own weight / row-scale bases and its gate / up / down expert
counts. The descriptor ``slot << bits | local`` and the one ``total_experts = E`` stride are the slot ABI's (D2, D10).

Per whole tile (route block, N tile) the FC1 / FC2 emit hooks and the L2-prefetch hooks:

- load the descriptor exactly as the paired kernel does and take the slot and the slot-local expert;
- select the slot's code, weight base, row-scale base, plane count and the projection's local-expert limit with a
  uniform 4-way select of kernel parameters (:meth:`W4A16MixedTrellisSlotsKernel._slot_select`);
- skip the tile unless ``local < limit`` (an absent slot has all counts 0, so it is never dereferenced);
- dispatch on the code through a balanced uniform-branch tree over the class menu sorted by marker
  (:meth:`~W4A16MixedTrellisSlotsKernel._code_dispatch`, at most 3 levels for 7 codes); the default leaf (a code
  outside the menu, including the absent code 0) executes ``trap``. Host validation makes it unreachable;
- the leaf for menu code ``ci`` rebuilds that code's weight and row-scale tensors from the selected 64-bit bases with
  the extents the paired ``__call__`` gives a tier of that code (gated FC1 weights ``gate x plane``, so the GEMM's
  ``cute.size(b) // 2`` up plane lands where it does in the paired kernel) and calls the paired per-tier GEMM
  (``menu_tiers[ci].fc1`` / ``.fc2`` through :meth:`W4A16MixedTrellisKernel._dispatch_bound`) unchanged.

Every per-code instruction and the FP32 order are the paired tier's, so an expert's output is bit-identical to the
paired kernel's. The only differences are the shared-memory region (the class maximum, D3) and the launch bound (the
class minimum ``blocks_per_sm``). The e4m3 scale tensors are never read by ``trellis_t256`` GEMMs; slot 0's binds them.

EXL3 uses one full menu per codebook. The native GEMM decodes each tile in registers and reads a scalar per
local expert. The driver applies the combined expert's SUH/SVH rotations without the FITQ permutation.

FITQ classes (smallest class holding every code of a layer wins): ``M`` = fq0p5..fq3p5, ``X`` = the whole ladder.

The paired class :class:`W4A16MixedTrellisKernel` is untouched: it stays the comparator and the fallback until the
switch-over (DESIGN-1053 D7).

Ragged expert width (``ragged=True``, #1537; FITQ, input-major tiles, 128-neuron FC1 N tiles): every expert has its
own intermediate width ``128 * n_blocks`` (0 = no neuron on this rank) from the bound ``ragged_map``
(:func:`.fitq2_slots.ragged_map_words`) and computes what this kernel computes for a layer of that uniform width. No
shared file changes for it; the emit hook uses what the paired compact-weight programs use:

- FC1: an N tile beyond the width, or any tile of an expert without a block, is not emitted;
- weights: the tier GEMM's compact-weight argument ``(offset in words, 128 * n_blocks, is_fc1, False)``, which makes
  it address the uniform layout of the expert's own width at that offset (``kernel.py``, ``_compact_weight``);
- FC2: ``reduce_tile_count = 128 * n_blocks // tile_k`` (whole-tile scheduling gives a tile's whole K to one CTA), as
  the paired compact-weight emit does;
- FC1 row scales: one value per neuron at ``128 * offset`` in the slot's table. The menu tiers' FC1 GEMMs (objects
  this kernel owns) get :func:`_ragged_row_scales` in place of ``_fitq_row_scales`` on the instance;
- the L2 weight prefetch hooks are off (they use the uniform address);
- an expert without a block: :meth:`W4A16MixedTrellisSlotsKernel.ragged_zero_kernel` writes +0.0 into the FC2 rows of
  its routes after the cooperative launch (the top-k sum reads every live route's row). Not before it: the FC2 buffer
  is the rotated gate input's storage, which the cooperative kernel's input rotation writes for every route;
- the activation runs the full width; columns beyond a width are never read by FC2.

``ragged=False`` programs are those from before #1537.
"""
from __future__ import annotations

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64

from b12x._lib.intrinsics import get_ptr_as_int64, ld_global_nc_f32, ld_global_nc_u32, shared_ptr_to_u32
from b12x.moe._shared.trellis_codebooks import EXL3_WIDTHS, FITQ

from .fitq2_routed import fitq2_kind
from .fitq2_routed_a8_decode import A8R_RAGGED_MASK, A8R_RAGGED_SHIFT
from .fitq2_slots_a8_decode import _a8s_trap
from .kernel import (
    _SQG_XOR_CHEB_T12_LUT_ENTRIES,
    _SQG_XOR_CHEB_T12_SMEM_REGION_BYTES,
    W4A16FusedMoeKernel,
)
from .mixed_trellis import _TOKEN_MAJOR_ROTATION_MIN_ROWS, W4A16MixedTrellisKernel

A16G_VERSION = 1
A16G_RAGGED_VERSION = 2    # in the cache key of ragged programs only: ragged=False programs keep their keys
A16G_SLOTS = 4
A16G_ABSENT_CODE = 0
# Planner markers (the slot ABI's runtime code ids) of the codes the generic A16 decode runs, in ladder order.
A16G_MARKERS: dict[str, int] = {
    "fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175,
    "fq2": 2020, "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235, "fq4": 4, "fq4p5": 10345, "fq5": 1035,
    "fq5p5": 10355, "fq6": 1046,
}
A16G_CODES: tuple[str, ...] = tuple(A16G_MARKERS)
# Width classes of the generic A16 decode: nested menus in width order (ticket (d) compile census). Written as slices
# and sums: the CuteAFD exporter reads the class tables without importing the module.
A16G_CLASSES: dict[str, tuple[str, ...]] = {
    "M": A16G_CODES[:10],   # fq0p5 .. fq3p5 (<= 28 words)
    "X": A16G_CODES,        # the whole ladder (<= 48 words)
}
A16G_CLASS_ORDER = ("M", "X")
# Stored-width aliases of fq2 / fq3 / fq6 (accepted by the class lookup, never as a slot code).
_STORED_WIDTH_KINDS = {2: "fq2", 3: "fq3", 6: "fq6"}
_MARKER_KINDS = {marker: kind for kind, marker in A16G_MARKERS.items()}


def a16g_marker(kind: str) -> int:
    """Planner marker (the slot ABI's runtime code id) of a FITQ 2.0 kind the generic A16 decode runs."""
    try:
        return A16G_MARKERS[kind]
    except KeyError:
        raise ValueError(f"generic A16 decode slots: no code {kind!r} (expected one of {A16G_CODES})") from None


def a16g_marker_kind(marker: int) -> str:
    """FITQ 2.0 kind of a planner marker (stored widths 2/3/6 are accepted for fq2/fq3/fq6)."""
    marker = int(marker)
    kind = _MARKER_KINDS.get(marker) or _STORED_WIDTH_KINDS.get(marker)
    if kind is None:
        raise ValueError(f"generic A16 decode slots: code {marker} has no generic A16 body")
    return kind


def a16g_class_menu(slot_class: str) -> tuple[int, ...]:
    """Markers of a class menu, in width order."""
    if slot_class in EXL3_WIDTHS:
        return EXL3_WIDTHS[slot_class]
    if slot_class not in A16G_CLASSES:
        raise ValueError(f"generic A16 decode slots: unknown class {slot_class!r} (expected one of {A16G_CLASS_ORDER})")
    return tuple(A16G_MARKERS[k] for k in A16G_CLASSES[slot_class])


def a16g_class_for(markers) -> str:
    """The smallest class whose menu holds every given code (markers or stored widths)."""
    kinds = {a16g_marker_kind(m) for m in markers}
    if not kinds:
        raise ValueError("generic A16 decode slots: a layer needs at least one code")
    for name in A16G_CLASS_ORDER:
        if kinds <= set(A16G_CLASSES[name]):
            return name
    raise AssertionError("X holds every generic A16 code")


def a16g_tier_bits(marker: int) -> int:
    """``trellis_bits`` of a menu tier: the marker itself. This is what ``compile_mixed_trellis`` passes for a FITQ
    tier after its ``fitq_keys`` round trip (stored width -> marker); :class:`W4A16FusedMoeKernel` resolves it to the
    stored width and the decode code."""
    return a16g_marker(a16g_marker_kind(marker))


# Attributes and GEMM geometry every tier of one class binary must share (the paired constructor's checks, over the
# whole menu).
_SHARED_ATTRS = (
    "size_m", "hidden_size", "intermediate_size", "fc1_cols", "top_k", "moe_block_size", "activation",
    "rotation_input_dtype", "broadcast_suh", "trellis_codebook", "tile_order", "direct_topk_routes", "cta_threads",
    "sms",
)


def _gemm_geometry(g) -> tuple[int, ...]:
    return (g.n_tiles, g.k_tiles, g.tile_n, g.tile_k, g.cta_threads, g.moe_block_size, g.schedule_route_block_factor)


# --------------------------------------------------------------------------------------------- kernel
def _ragged_row_scales(gemm):
    """The FC1 GEMM's ``_fitq_row_scales`` for a ragged program: the address of the tile's first ``fitq_srow`` is the
    slot's table plus the index the emit hook left in ``gemm._rag_scale_index`` (the expert's ``128 * offset`` plus
    the tile's first neuron inside its projection); the unit header stays in front of the table."""

    def row_scales(global_scale, expert_idx, output_n_tile):
        # Trace-time Python (no device control flow): called where the GEMM calls its own method.
        table = get_ptr_as_int64(global_scale, Int32(0))
        if gemm.fitq_q:
            return table + gemm._rag_scale_index * Int64(4), ld_global_nc_f32(table - Int64(4))
        return table + gemm._rag_scale_index * Int64(4)

    return row_scales


class W4A16MixedTrellisSlotsKernel(W4A16MixedTrellisKernel):
    """Generic A16 routed decode with up to four slots of runtime codes from one class menu.

    The compiled entry has the slot ABI (``__call__``): per slot ``s`` the six tier pointers
    ``t{s}_{w13,w2,w13_scales,w2_scales,w13_global,w2_global}_ptr``, the counts ``tier{s}_{gate,up,fc2}_experts``
    and the code ``tier{s}_code``; one ``total_experts = E``.

    ``menu_tiers`` are built exactly as ``compile_mixed_trellis`` builds a generic-decode tier (``num_experts = E``,
    ``trellis_bits`` = FITQ marker or EXL3 width key), one per class-menu code in menu order; ``driver`` the same with
    ``num_experts = 2E`` and the first menu code."""

    live_rows = False
    ragged = False
    ragged_zero_threads = 128

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        menu_tiers: tuple[W4A16FusedMoeKernel, ...],
        slot_class: str,
        descriptor_bits: int = 9,
        token_major_rotation: bool = False,
        paired_boundary: str | None = None,
        compact_weights: bool = False,
        warp_specialized: bool = False,
        ragged: bool = False,
    ):
        menu = a16g_class_menu(slot_class)
        codebook = slot_class if slot_class in EXL3_WIDTHS else FITQ
        if paired_boundary is not None:
            raise ValueError("generic A16 decode slots: paired_boundary is not supported (resident experts only)")
        if compact_weights:
            raise ValueError("generic A16 decode slots: compact_weights is not supported (resident experts only)")
        if warp_specialized:
            raise ValueError("generic A16 decode slots: this is the cooperative decode; warp_specialized prefill "
                             "has its own slot kernel")
        menu_tiers = tuple(menu_tiers)
        if not menu_tiers:
            raise ValueError("generic A16 decode slots: empty menu")
        for name, moe in (("driver", driver), *((f"menu tier {i}", t) for i, t in enumerate(menu_tiers))):
            if moe.trellis_codebook != codebook:
                raise ValueError(f"generic A16 decode slots: {name} must use the {codebook} codebook")
            if moe.direct_topk_routes:
                raise ValueError("generic A16 decode slots: direct_topk_routes is not supported (packed routes only)")
            if moe.fused_input_rotation:
                raise ValueError("generic A16 decode slots: fused_input_rotation is not supported")
        if codebook == FITQ:
            kinds = tuple(fitq2_kind(t.fc1.fitq_code) for t in menu_tiers)
            markers = tuple(a16g_marker(k) for k in kinds)
        else:
            markers = tuple(t.trellis_bits for t in menu_tiers)
            kinds = markers
        if markers != menu:
            raise ValueError(f"generic A16 decode slots: class {slot_class} menu is {menu}, got tiers {markers}")
        for attr in _SHARED_ATTRS:
            values = tuple(getattr(m, attr) for m in (driver, *menu_tiers))
            if values[1:] != values[:-1]:
                raise ValueError(f"generic A16 decode slots: tiers disagree on {attr}: {values}")
        for phase in ("fc1", "fc2"):
            geometry = tuple(_gemm_geometry(getattr(m, phase)) for m in (driver, *menu_tiers))
            if geometry[1:] != geometry[:-1]:
                raise ValueError(f"generic A16 decode slots: tiers disagree on {phase} geometry: {geometry}")
        experts = tuple(int(t.num_experts) for t in menu_tiers)
        if experts[1:] != experts[:-1]:
            raise ValueError(f"generic A16 decode slots: menu tiers must all hold E experts, got {experts}")
        # The paired constructor validates the driver, the scratch layout and the descriptor width; tier0/tier1 =
        # the class's narrowest and widest code (driver.num_experts = 2E = their sum).
        super().__init__(
            driver=driver, tier0=menu_tiers[0], tier1=menu_tiers[-1], descriptor_bits=descriptor_bits,
            token_major_rotation=token_major_rotation,
        )
        self.slot_class = slot_class
        self.menu_tiers = menu_tiers
        self.kinds = kinds
        self.menu = menu
        self.tile_words = tuple(int(t.trellis_tile_u32) for t in menu_tiers)
        # Balanced dispatch: menu indices ordered by marker (the runtime code id).
        self.dispatch_order = tuple(sorted((m, ci) for ci, m in enumerate(self.menu)))
        everyone = (driver, *menu_tiers)
        # One static shared region for the whole class (D3): the widest body's, and the class's lowest residency.
        self.shared_words = max(m.shared_words for m in everyone)
        self.sqg_xor_cheb_t12_smem_off = max(m.sqg_xor_cheb_t12_smem_off for m in everyone)
        self.blocks_per_sm = min(m.blocks_per_sm for m in everyone)
        self.ragged = bool(ragged)
        self._rag = None
        if self.ragged:
            fc1, fc2 = driver.fc1, driver.fc2
            if codebook != FITQ or fc1.fitq_n64_major:
                raise ValueError("generic A16 decode slots: ragged expert width needs FITQ 2.0 with input_major tiles")
            if fc1.tile_n != 128 or self.intermediate_size % 128 or 128 % fc2.tile_k:
                raise ValueError("generic A16 decode slots: ragged expert width needs 128-neuron FC1 N tiles, a width "
                                 f"in 128-blocks and an FC2 K tile dividing 128 (FC1 N tile {fc1.tile_n}, I "
                                 f"{self.intermediate_size}, FC2 K tile {fc2.tile_k})")
            if not all(m.fc1.schedule_whole_tiles and m.fc2.schedule_whole_tiles for m in everyone):
                raise ValueError("generic A16 decode slots: ragged expert width needs whole-tile scheduling")
            if fc2.moe_block_size * fc2.schedule_route_block_factor != driver.moe_block_size:
                raise ValueError("generic A16 decode slots: ragged expert width needs FC2 on the FC1 route blocks")
            for tier in menu_tiers:
                tier.fc1._rag_scale_index = None
                tier.fc1._fitq_row_scales = _ragged_row_scales(tier.fc1)

    def fitq_code_of(self, bits: int) -> str | None:
        """The FITQ code of the menu tier storing ``bits`` per weight."""
        return next(t.fc1.fitq_code for t in self.menu_tiers if int(t.trellis_bits) == int(bits))

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "fitq2_slots_a16_generic",
                A16G_VERSION,
                A16G_SLOTS,
                self.slot_class,
                self.menu,
                tuple(t.__cache_key__ for t in self.menu_tiers),
            ),
        ) + ((("ragged", A16G_RAGGED_VERSION),) if self.ragged else ())

    def _rag_word(self, row, combined):
        """The expert's ``offset << 12 | n_blocks`` word of one projection row (the descriptor's index)."""
        base, total = self._rag
        return Int32(ld_global_nc_u32(base + (Int64(row) * Int64(total) + Int64(combined)) * Int64(4)))

    # ------------------------------------------------------------------ slot select + dispatch
    @cute.jit
    def _slot_select(
        self,
        slot: Int32,
        upper: Int32,
        is_fc1: cutlass.Constexpr,
        s0_w: cute.Tensor, s0_g: cute.Tensor, s1_w: cute.Tensor, s1_g: cute.Tensor,
        s2_w: cute.Tensor, s2_g: cute.Tensor, s3_w: cute.Tensor, s3_g: cute.Tensor,
        code0: Int32, code1: Int32, code2: Int32, code3: Int32,
        s0_b0: Int32, s1_b0: Int32, s2_b0: Int32, s3_b0: Int32,
        s0_b1: Int32, s1_b1: Int32, s2_b1: Int32, s3_b1: Int32,
    ):
        """Uniform 4-way select of one slot's code, weight base, row-scale base, plane count and the projection's
        local-expert limit. ``b0`` / ``b1`` are the gate / up counts for FC1 and the down count (twice) for FC2;
        ``upper`` is 1 on the up half of a gated FC1. Plane count = the extent the paired ``__call__`` sizes the
        tier's tensors by: gate (gated FC1), up (ungated FC1), down (FC2)."""
        w = get_ptr_as_int64(s0_w, Int64(0))
        g = get_ptr_as_int64(s0_g, Int64(0))
        code = code0
        b0 = s0_b0
        b1 = s0_b1
        if slot == Int32(1):
            w = get_ptr_as_int64(s1_w, Int64(0))
            g = get_ptr_as_int64(s1_g, Int64(0))
            code = code1
            b0 = s1_b0
            b1 = s1_b1
        if slot == Int32(2):
            w = get_ptr_as_int64(s2_w, Int64(0))
            g = get_ptr_as_int64(s2_g, Int64(0))
            code = code2
            b0 = s2_b0
            b1 = s2_b1
        if slot == Int32(3):
            w = get_ptr_as_int64(s3_w, Int64(0))
            g = get_ptr_as_int64(s3_g, Int64(0))
            code = code3
            b0 = s3_b0
            b1 = s3_b1
        plane = b0
        lim = b0
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.driver.activation_is_gated):
                if upper != Int32(0):
                    lim = b1
            else:
                plane = b1
                lim = b1
        return w, g, code, plane, lim

    @cute.jit
    def _code_dispatch(
        self,
        lo: cutlass.Constexpr[int],
        hi: cutlass.Constexpr[int],
        code: Int32,
        leaf: cutlass.Constexpr,
    ):
        """Balanced uniform-branch tree over ``dispatch_order[lo:hi]``: ``leaf(ci)`` runs menu code ``ci``'s body;
        the default leaf traps."""
        if cutlass.const_expr(hi - lo == 1):
            if code == Int32(self.dispatch_order[lo][0]):
                leaf(self.dispatch_order[lo][1])
            else:
                _a8s_trap()
        else:
            mid = (lo + hi) // 2
            if code < Int32(self.dispatch_order[mid][0]):
                self._code_dispatch(lo, mid, code, leaf)
            else:
                self._code_dispatch(mid, hi, code, leaf)

    def _code_tensors(self, ci: int, is_fc1: bool, w_base, g_base, plane, limit, w_dtype, g_dtype):
        """Trace-time views. FITQ's row scales mirror the tight weight planes. EXL3 indexes a shared scalar
        vector by local expert, so its extent is the current projection's count even when gate and up differ."""
        words = Int64(self.menu_tiers[ci].trellis_tile_u32)
        count = Int64(plane)
        if is_fc1:
            w_extent = count * Int64(self.hidden_size // 16) * Int64(self.driver.fc1_cols // 16) * words
            g_extent = count * Int64(self.driver.fc1_cols)
        else:
            w_extent = count * Int64(self.intermediate_size // 16) * Int64(self.hidden_size // 16) * words
            g_extent = count * Int64(self.hidden_size)
        if self.driver.trellis_codebook != FITQ:
            g_extent = Int64(limit)
        b_flat = cute.make_tensor(
            cute.make_ptr(w_dtype, w_base, cute.AddressSpace.gmem, assumed_align=16),
            layout=cute.make_layout((w_extent,), stride=(1,)),
        )
        g_flat = cute.make_tensor(
            cute.make_ptr(g_dtype, g_base, cute.AddressSpace.gmem, assumed_align=16),
            layout=cute.make_layout((g_extent,), stride=(1,)),
        )
        return b_flat, g_flat

    @cute.jit
    def _resolve_slot_tile(
        self,
        is_fc1: cutlass.Constexpr,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
        route_block_idx: Int32,
        output_n_tile: Int32,
    ):
        """The tile's combined expert, descriptor and (gated FC1) projection half, as the paired emit resolves them.
        Returns ``(combined, descriptor, upper)``; ``descriptor`` is -1 when the tile has no expert."""
        metadata_block_idx = route_block_idx
        if cutlass.const_expr(not is_fc1):
            metadata_block_idx = route_block_idx // Int32(
                self.driver.moe_block_size
                // (self.driver.fc2.moe_block_size * self.driver.fc2.schedule_route_block_factor)
            )
        combined_expert = block_expert_ids[metadata_block_idx].to(Int32)
        # Gate and up projections may assign one expert to different slots, so FC1 selects a descriptor row from
        # its output-N half. FC2 always uses the down-projection row.
        descriptor_row = Int32(2)
        upper = Int32(0)
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.driver.activation_is_gated):
                descriptor_row = Int32(0)
                if output_n_tile >= Int32(self.driver.fc1.n_tiles // 2):
                    descriptor_row = Int32(1)
                    upper = Int32(1)
            else:
                descriptor_row = Int32(1)
        descriptor = Int32(-1)
        if combined_expert >= Int32(0) and combined_expert < total_experts:
            descriptor = descriptor_map[descriptor_row * total_experts + combined_expert].to(Int32)
        return combined_expert, descriptor, upper

    # ------------------------------------------------------------------ FC1 / FC2 emit
    @cute.jit
    def _emit_code_tile(
        self,
        is_fc1: cutlass.Constexpr,
        a_flat: cute.Tensor,
        a_alt_flat: cute.Tensor,
        w_proto: cute.Tensor,
        g_proto: cute.Tensor,
        scales_flat: cute.Tensor,
        c_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        topk_weights: cute.Tensor,
        c_tmp: cute.Tensor,
        locks: cute.Tensor,
        trellis_lut_addr: Int64,
        smem_base: Int32,
        tid: Int32,
        active_size_m: Int32,
        combined_expert: Int32,
        w_base: Int64,
        g_base: Int64,
        plane: Int32,
        limit: Int32,
        local_expert: Int32,
        route_block_idx: Int32,
        output_n_tile: Int32,
        reduce_k_tile: Int32,
        reduce_tile_count: Int32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
        rag_word: Int32 | None,
        rag_scale_index: Int64 | None,
        ci: cutlass.Constexpr[int],
    ):
        """Menu code ``ci``'s body: the paired tier GEMM over this code's tensors at the slot's bases. Ragged: with
        the compact-weight argument of the expert's own width at its offset (one 128-block of a projection =
        ``8 * H/16`` tiles) and, for FC1, the row-scale index for :func:`_ragged_row_scales`."""
        b_flat, g_flat = self._code_tensors(
            ci, is_fc1, w_base, g_base, plane, limit, w_proto.element_type, g_proto.element_type
        )
        tier = self.menu_tiers[ci]
        gemm = tier.fc1 if is_fc1 else tier.fc2
        compact_weight = None
        if cutlass.const_expr(rag_word is not None):
            block_words = 8 * (self.hidden_size // 16) * self.tile_words[ci]
            compact_weight = (
                Int64(rag_word >> Int32(A8R_RAGGED_SHIFT)) * Int64(block_words),
                (rag_word & Int32(A8R_RAGGED_MASK)) * Int32(128), is_fc1, False,
            )
            if cutlass.const_expr(is_fc1):
                gemm._rag_scale_index = rag_scale_index
        self._dispatch_bound(
            is_fc1,
            combined_expert,
            gemm,
            compact_weight,
            a_flat,
            a_alt_flat,
            b_flat,
            c_flat,
            scales_flat,
            g_flat,
            packed_route_indices,
            topk_weights,
            c_tmp,
            locks,
            trellis_lut_addr,
            smem_base,
            tid,
            route_block_idx,
            local_expert,
            output_n_tile,
            reduce_k_tile,
            reduce_tile_count,
            reduce_slice_count,
            reduce_slice_idx,
            lock_slot,
            active_size_m,
        )
        if cutlass.const_expr(rag_word is not None and is_fc1):
            gemm._rag_scale_index = None

    @cute.jit
    def _emit_slot_tile(
        self,
        is_fc1: cutlass.Constexpr,
        a_flat: cute.Tensor,
        a_alt_flat: cute.Tensor,
        s0_w: cute.Tensor, s0_g: cute.Tensor, s1_w: cute.Tensor, s1_g: cute.Tensor,
        s2_w: cute.Tensor, s2_g: cute.Tensor, s3_w: cute.Tensor, s3_g: cute.Tensor,
        scales_flat: cute.Tensor,
        c_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        topk_weights: cute.Tensor,
        c_tmp: cute.Tensor,
        locks: cute.Tensor,
        trellis_lut_addr: Int64,
        smem_base: Int32,
        tid: Int32,
        active_size_m: Int32,
        total_experts: Int32,
        code0: Int32, code1: Int32, code2: Int32, code3: Int32,
        s0_b0: Int32, s1_b0: Int32, s2_b0: Int32, s3_b0: Int32,
        s0_b1: Int32, s1_b1: Int32, s2_b1: Int32, s3_b1: Int32,
        route_block_idx: Int32,
        output_n_tile: Int32,
        reduce_k_tile: Int32,
        reduce_tile_count: Int32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
    ):
        """The emit hook of one whole tile: descriptor -> (slot, local) -> slot select -> code dispatch."""
        combined_expert, descriptor, upper = self._resolve_slot_tile(
            is_fc1, block_expert_ids, descriptor_map, total_experts, route_block_idx, output_n_tile
        )
        if descriptor >= Int32(0):
            slot = descriptor >> Int32(self.descriptor_bits)
            local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
            w_base, g_base, code, plane, lim = self._slot_select(
                slot, upper, is_fc1, s0_w, s0_g, s1_w, s1_g, s2_w, s2_g, s3_w, s3_g,
                code0, code1, code2, code3, s0_b0, s1_b0, s2_b0, s3_b0, s0_b1, s1_b1, s2_b1, s3_b1,
            )
            # Real bounds, as in the paired kernel: FC1 by the slot's gate / up count, FC2 by its down count. An
            # absent slot (counts 0) and a slot field past the table never reach a body.
            if slot < Int32(A16G_SLOTS) and local_expert < lim:
                rag_word = None
                rag_scale_index = None
                live = Int32(1)
                k_tile_count = reduce_tile_count
                if cutlass.const_expr(self.ragged):
                    # [ragged] the expert's own width: FC1 stops at it, FC2 runs its K tiles only.
                    row = Int32(2)
                    if cutlass.const_expr(is_fc1):
                        row = upper if cutlass.const_expr(self.driver.activation_is_gated) else Int32(1)
                    rag_word = self._rag_word(row, combined_expert)
                    blocks = rag_word & Int32(A8R_RAGGED_MASK)
                    if cutlass.const_expr(is_fc1):
                        local_tile = output_n_tile
                        if cutlass.const_expr(self.driver.activation_is_gated):
                            local_tile = output_n_tile - upper * Int32(self.driver.fc1.n_tiles // 2)
                        live = (local_tile < blocks).to(Int32)
                        rag_scale_index = (
                            Int64(rag_word >> Int32(A8R_RAGGED_SHIFT)) + Int64(local_tile)
                        ) * Int64(128)
                    else:
                        live = (blocks > Int32(0)).to(Int32)
                        k_tile_count = blocks * Int32(128 // self.driver.fc2.tile_k)
                if live != Int32(0):
                    leaf = partial(
                        self._emit_code_tile,
                        is_fc1, a_flat, a_alt_flat, s0_w, s0_g, scales_flat, c_flat, packed_route_indices,
                        topk_weights, c_tmp, locks, trellis_lut_addr, smem_base, tid, active_size_m, combined_expert,
                        w_base, g_base, plane, lim, local_expert, route_block_idx, output_n_tile, reduce_k_tile,
                        k_tile_count, reduce_slice_count, reduce_slice_idx, lock_slot, rag_word,
                        rag_scale_index,
                    )
                    self._code_dispatch(0, len(self.dispatch_order), code, leaf)

    @cute.kernel
    def ragged_zero_kernel(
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
        block = self.driver.moe_block_size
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

    # ------------------------------------------------------------------ L2 weight schedule
    @cute.jit
    def _prefetch_code_tile(
        self,
        is_fc1: cutlass.Constexpr,
        w_proto: cute.Tensor,
        g_proto: cute.Tensor,
        packed_route_indices: cute.Tensor,
        tid: Int32,
        w_base: Int64,
        g_base: Int64,
        plane: Int32,
        limit: Int32,
        local_expert: Int32,
        route_block_idx: Int32,
        output_n_tile: Int32,
        ci: cutlass.Constexpr[int],
    ):
        """Menu code ``ci``'s L2 prefetch of the tile's first weight K tiles (its own GEMM geometry)."""
        b_flat, _ = self._code_tensors(
            ci, is_fc1, w_base, g_base, plane, limit, w_proto.element_type, g_proto.element_type
        )
        tier = self.menu_tiers[ci]
        gemm = tier.fc1 if is_fc1 else tier.fc2
        gemm._prefetch_tile_b_l2(b_flat, packed_route_indices, tid, route_block_idx, local_expert, output_n_tile)

    @cute.jit
    def _prefetch_slot_tile(
        self,
        is_fc1: cutlass.Constexpr,
        s0_w: cute.Tensor, s0_g: cute.Tensor, s1_w: cute.Tensor, s1_g: cute.Tensor,
        s2_w: cute.Tensor, s2_g: cute.Tensor, s3_w: cute.Tensor, s3_g: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tid: Int32,
        total_experts: Int32,
        code0: Int32, code1: Int32, code2: Int32, code3: Int32,
        s0_b0: Int32, s1_b0: Int32, s2_b0: Int32, s3_b0: Int32,
        s0_b1: Int32, s1_b1: Int32, s2_b1: Int32, s3_b1: Int32,
        route_block_idx: Int32,
        output_n_tile: Int32,
    ):
        """L2 weight schedule: resolve the tile's expert exactly as :meth:`_emit_slot_tile` does and prefetch its
        first weight K tiles with the owning code's GEMM geometry."""
        _, descriptor, upper = self._resolve_slot_tile(
            is_fc1, block_expert_ids, descriptor_map, total_experts, route_block_idx, output_n_tile
        )
        if descriptor >= Int32(0):
            slot = descriptor >> Int32(self.descriptor_bits)
            local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
            w_base, g_base, code, plane, lim = self._slot_select(
                slot, upper, is_fc1, s0_w, s0_g, s1_w, s1_g, s2_w, s2_g, s3_w, s3_g,
                code0, code1, code2, code3, s0_b0, s1_b0, s2_b0, s3_b0, s0_b1, s1_b1, s2_b1, s3_b1,
            )
            if slot < Int32(A16G_SLOTS) and local_expert < lim:
                leaf = partial(
                    self._prefetch_code_tile,
                    is_fc1, s0_w, s0_g, packed_route_indices, tid, w_base, g_base, plane, lim, local_expert,
                    route_block_idx, output_n_tile,
                )
                self._code_dispatch(0, len(self.dispatch_order), code, leaf)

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
        """Slot ABI (ragged programs, #1537, also take ``ragged_map_ptr``, ``int32[3 * E]``, and launch
        :meth:`ragged_zero_kernel` behind the cooperative kernel). ``total_experts = E`` is the descriptor (3 x E) and rotation-table (E rows)
        stride; ``grid_x``
        is the cooperative grid (``blocks_per_sm x SMs``). Absent slots (code 0, counts 0) bind the shared sentinel
        guard and are never dereferenced. The weight / row-scale views below carry the slot's base only (extents
        from the counts clamped to >= 1 and the widest menu tile); each code body rebuilds its tensors with the
        paired extents (:meth:`_code_tensors`)."""
        experts64 = cutlass.Int64(total_experts)
        h16 = cutlass.Int64(self.hidden_size // 16)
        i16 = cutlass.Int64(self.intermediate_size // 16)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        wmax = cutlass.Int64(max(self.tile_words))
        slot_ptrs = (
            (t0_w13_ptr, t0_w2_ptr, t0_w13_global_ptr, t0_w2_global_ptr),
            (t1_w13_ptr, t1_w2_ptr, t1_w13_global_ptr, t1_w2_global_ptr),
            (t2_w13_ptr, t2_w2_ptr, t2_w13_global_ptr, t2_w2_global_ptr),
            (t3_w13_ptr, t3_w2_ptr, t3_w13_global_ptr, t3_w2_global_ptr),
        )
        gate_counts = (tier0_gate_experts, tier1_gate_experts, tier2_gate_experts, tier3_gate_experts)
        up_counts = (tier0_up_experts, tier1_up_experts, tier2_up_experts, tier3_up_experts)
        fc2_counts = (tier0_fc2_experts, tier1_fc2_experts, tier2_fc2_experts, tier3_fc2_experts)
        w13s = []
        w2s = []
        g13s = []
        g2s = []
        p13s = []
        p2s = []
        for s in cutlass.range_constexpr(A16G_SLOTS):
            n13 = (
                cutlass.Int64(gate_counts[s]) + cutlass.Int64(up_counts[s])
                if self.driver.activation_is_gated
                else cutlass.Int64(up_counts[s])
            )
            p13 = cutlass.select_(n13 < cutlass.Int64(1), cutlass.Int64(1), n13)
            n2 = cutlass.Int64(fc2_counts[s])
            p2 = cutlass.select_(n2 < cutlass.Int64(1), cutlass.Int64(1), n2)
            p13s.append(p13)
            p2s.append(p2)
            w13s.append(flat(slot_ptrs[s][0], p13 * h16 * i16 * wmax))
            w2s.append(flat(slot_ptrs[s][1], p2 * i16 * h16 * wmax))
            g13s.append(flat(slot_ptrs[s][2], p13 * cutlass.Int64(self.intermediate_size)))
            g2s.append(flat(slot_ptrs[s][3], p2 * cutlass.Int64(self.hidden_size)))
        # e4m3 scales: never read by trellis_t256 GEMMs (const-expr elided); slot 0's views stand for every code.
        w13_scales = flat(
            t0_w13_scales_ptr,
            p13s[0] * cutlass.Int64(self.tier0.fc1.scale_k_groups) * cutlass.Int64(self.tier0.fc1.scale_size_n // 4),
        )
        w2_scales = flat(
            t0_w2_scales_ptr,
            p2s[0] * cutlass.Int64(self.tier0.fc2.scale_k_groups) * cutlass.Int64(self.tier0.fc2.scale_size_n // 4),
        )
        descriptor_map = flat(descriptor_map_ptr, cutlass.Int64(3) * experts64)
        global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(cutlass.Int64))
        inter_cols = cutlass.Int64((3 if self.driver.activation_is_gated else 2) * self.intermediate_size)
        intermediate_rotations = flat(intermediate_rotations_ptr, experts64 * inter_cols)
        suh_rows = experts64
        if cutlass.const_expr(self.driver.broadcast_suh):
            suh_rows = cutlass.Int64(1)
        gate_suh = flat(gate_suh_ptr, suh_rows * cutlass.Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, suh_rows * cutlass.Int64(self.hidden_size))
        rotation_input = flat(rotation_input_ptr, active_m.to(cutlass.Int64) * cutlass.Int64(self.hidden_size))
        topk_weights = flat(topk_weights_ptr, active_m.to(cutlass.Int64) * cutlass.Int64(self.top_k))
        trellis_lut = flat(trellis_lut_ptr, cutlass.Int64(_SQG_XOR_CHEB_T12_LUT_ENTRIES))
        rag_tail = ()
        if cutlass.const_expr(self.ragged):
            rag_tail = (flat(ragged_map_ptr, cutlass.Int64(3) * experts64),)
        self.kernel_slots(
            rotation_input,
            rotation_gate,
            rotation_up,
            w13s[0], g13s[0], w13s[1], g13s[1], w13s[2], g13s[2], w13s[3], g13s[3],
            w2s[0], g2s[0], w2s[1], g2s[1], w2s[2], g2s[2], w2s[3], g2s[3],
            w13_scales,
            w2_scales,
            fc1,
            activated,
            fc2,
            packed_route_indices,
            raw_topk_ids,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            global_to_combined,
            topk_weights,
            fc1_scratch,
            fc2_scratch,
            workspace,
            intermediate_rotations,
            gate_suh,
            up_suh,
            trellis_lut,
            total_experts,
            tier0_code, tier1_code, tier2_code, tier3_code,
            tier0_gate_experts, tier1_gate_experts, tier2_gate_experts, tier3_gate_experts,
            tier0_up_experts, tier1_up_experts, tier2_up_experts, tier3_up_experts,
            tier0_fc2_experts, tier1_fc2_experts, tier2_fc2_experts, tier3_fc2_experts,
            route_num_experts,
            active_m,
            *rag_tail,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.cta_threads, 1, 1],
            min_blocks_per_mp=self.blocks_per_sm,
            cooperative=True,
            stream=stream,
        )
        if cutlass.const_expr(self.ragged):
            # After the cooperative launch, not before it: the FC2 buffer is the storage of the rotated gate input
            # (``_make_mixed_trellis_buffers``: ``fc2 = rotation_gate``), which the cooperative kernel's input
            # rotation writes for every route. A launch on one stream starts after the one before it; a top-k sum
            # launched with PDL behind this one waits for it (``griddepcontrol.wait``: "until all primary kernels
            # the secondary kernel is dependent on have completed and flushed results to global memory", CUDA
            # Programming Guide, Programmatic Dependent Launch), and this kernel never triggers early.
            self.ragged_zero_kernel(
                fc2, packed_route_indices, block_expert_ids, packed_route_count, rag_tail[0], total_experts,
                active_m,
            ).launch(grid=(grid_x, 1, 1), block=[self.ragged_zero_threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel_slots(
        self,
        rotation_input: cute.Tensor,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        s0_w13: cute.Tensor, s0_g13: cute.Tensor, s1_w13: cute.Tensor, s1_g13: cute.Tensor,
        s2_w13: cute.Tensor, s2_g13: cute.Tensor, s3_w13: cute.Tensor, s3_g13: cute.Tensor,
        s0_w2: cute.Tensor, s0_g2: cute.Tensor, s1_w2: cute.Tensor, s1_g2: cute.Tensor,
        s2_w2: cute.Tensor, s2_g2: cute.Tensor, s3_w2: cute.Tensor, s3_g2: cute.Tensor,
        w13_scales: cute.Tensor,
        w2_scales: cute.Tensor,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        packed_route_indices: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        global_to_combined: cute.Tensor,
        topk_weights: cute.Tensor,
        fc1_scratch: cute.Tensor,
        fc2_scratch: cute.Tensor,
        workspace: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        trellis_lut: cute.Tensor,
        total_experts: cutlass.Int32,
        code0: cutlass.Int32, code1: cutlass.Int32, code2: cutlass.Int32, code3: cutlass.Int32,
        gate0: cutlass.Int32, gate1: cutlass.Int32, gate2: cutlass.Int32, gate3: cutlass.Int32,
        up0: cutlass.Int32, up1: cutlass.Int32, up2: cutlass.Int32, up3: cutlass.Int32,
        down0: cutlass.Int32, down1: cutlass.Int32, down2: cutlass.Int32, down3: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        ragged_map: cute.Tensor | None = None,
    ):
        """:meth:`W4A16MixedTrellisKernel.kernel` over the slot table: the same phase assembly (``_moe_body``),
        with the FC1 / FC2 emit and L2-prefetch hooks resolving each tile through the slot select and the code
        dispatch tree."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x_raw, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid_x = Int32(grid_x_raw)
        if cutlass.const_expr(self.ragged):
            self._rag = (get_ptr_as_int64(ragged_map, Int64(0)), total_experts)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        trellis_lut_addr = get_ptr_as_int64(trellis_lut, Int32(0))
        phase_lut_addr = trellis_lut_addr
        if cutlass.const_expr(self.driver.sqg_xor_cheb_t12_smem):
            self.driver._sqg_smem_copy(
                trellis_lut_addr,
                smem_base + Int32(self.driver.sqg_xor_cheb_t12_smem_off),
                _SQG_XOR_CHEB_T12_SMEM_REGION_BYTES,
                tid,
            )
            cute.arch.sync_threads()
            phase_lut_addr = Int64(smem_base + Int32(self.driver.sqg_xor_cheb_t12_smem_off))
        fc1_slots = (s0_w13, s0_g13, s1_w13, s1_g13, s2_w13, s2_g13, s3_w13, s3_g13)
        fc2_slots = (s0_w2, s0_g2, s1_w2, s1_g2, s2_w2, s2_g2, s3_w2, s3_g2)
        codes = (code0, code1, code2, code3)
        # (b0, b1) per slot: gate / up counts for FC1, the down count twice for FC2 (see _slot_select).
        fc1_counts = (gate0, gate1, gate2, gate3, up0, up1, up2, up3)
        fc2_counts = (down0, down1, down2, down3, down0, down1, down2, down3)
        fc1_emit = partial(
            self._emit_slot_tile,
            True,
            rotation_gate,
            rotation_up,
            *fc1_slots,
            w13_scales,
            fc1,
            packed_route_indices,
            block_expert_ids,
            descriptor_map,
            topk_weights,
            fc1_scratch,
            workspace,
            phase_lut_addr,
            smem_base,
            tid,
            active_m,
            total_experts,
            *codes,
            *fc1_counts,
        )
        fc2_emit = partial(
            self._emit_slot_tile,
            False,
            activated,
            activated,
            *fc2_slots,
            w2_scales,
            fc2,
            packed_route_indices,
            block_expert_ids,
            descriptor_map,
            topk_weights,
            fc2_scratch,
            workspace,
            phase_lut_addr,
            smem_base,
            tid,
            active_m * Int32(self.top_k),
            total_experts,
            *codes,
            *fc2_counts,
        )
        # L2 weight schedule hooks (None unless the decode schedule asks).
        fc1_prefetch = None
        fc2_prefetch = None
        if cutlass.const_expr(self.driver.fc1.l2_prefetch_k_tiles > 0 and not self.ragged):
            fc1_prefetch = partial(
                self._prefetch_slot_tile,
                True,
                *fc1_slots,
                packed_route_indices,
                block_expert_ids,
                descriptor_map,
                tid,
                total_experts,
                *codes,
                *fc1_counts,
            )
        if cutlass.const_expr(self.driver.fc2.l2_prefetch_k_tiles > 0 and not self.ragged):
            fc2_prefetch = partial(
                self._prefetch_slot_tile,
                False,
                *fc2_slots,
                packed_route_indices,
                block_expert_ids,
                descriptor_map,
                tid,
                total_experts,
                *codes,
                *fc2_counts,
            )
        if cutlass.const_expr(self.token_major_rotation):
            if active_m >= Int32(_TOKEN_MAJOR_ROTATION_MIN_ROWS):
                self._run_input_rotation_token_major(
                    rotation_input,
                    rotation_gate,
                    rotation_up,
                    gate_suh,
                    up_suh,
                    raw_topk_ids,
                    global_to_combined,
                    route_num_experts,
                    total_experts,
                    tid,
                    cta,
                    grid_x,
                    active_m,
                )
            else:
                # Few rows: spread (route, block) units over the whole grid.
                self.driver._run_input_rotation(
                    rotation_input,
                    rotation_gate,
                    rotation_up,
                    gate_suh,
                    up_suh,
                    packed_route_indices,
                    block_expert_ids,
                    packed_route_count,
                    descriptor_map,
                    total_experts,
                    total_experts,
                    tid,
                    cta,
                    grid_x,
                    active_m,
                )
            self.driver._grid_barrier(workspace, tid, grid_x)
        # Slot 0's views fill _moe_body's weight parameters: with emit hooks it never reads them.
        self.driver._moe_body(
            rotation_gate,
            rotation_up,
            rotation_input,
            s0_w13,
            s0_w2,
            fc1,
            activated,
            fc2,
            w13_scales,
            w2_scales,
            s0_g13,
            s0_g2,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            s0_g13,
            Int32(0),
            topk_weights,
            fc1_scratch,
            fc2_scratch,
            workspace,
            intermediate_rotations,
            gate_suh,
            up_suh,
            descriptor_map,
            trellis_lut_addr,
            trellis_lut_addr,
            total_experts,
            total_experts,
            smem_base,
            tid,
            cta,
            grid_x,
            active_m,
            fc1_emit,
            fc2_emit,
            input_rotated=self.token_major_rotation,
            fc1_prefetch_tile=fc1_prefetch,
            fc2_prefetch_tile=fc2_prefetch,
        )
