"""SM120 C6 dedicated A16 decode for any set of up to four FITQ 2.0 codes per MoE layer (#1053 ticket (d)).

The slot ABI of ticket (b) (:mod:`.fitq2_slots`) on C6's persistent decode kernel
(:class:`W4A16MixedTrellisSM120FitqDecode`, through the #1052 native-width subclass
:class:`W4A16MixedTrellisSM120FitqLowDecode`, so low codes and fq6 decode natively and fq2 / fq3 / fq4 keep C6's
k8 paths). One class binary per (geometry, capacity, width class, tile order) serves every gated layer whose codes
lie in the class menu. Per FC1 / FC2 work item the persistent kernel:

- loads the descriptor and takes the slot and the slot-local expert;
- selects the slot's code, weight base, row-scale base and counts with uniform selects of kernel parameters
  (``_slot_select``); a local expert at or past the slot's projection count skips the item, as the paired
  ``is_t0 / is_t1`` checks do;
- dispatches on the code through a balanced uniform-branch tree over the class menu (sorted by marker) to that
  code's body; the default leaf (a code outside the menu) executes ``trap`` (host validation makes it unreachable).

Each body is C6's per-tier body (tile address, row scales, unit, ``_run_gemm_chunk_persistent``) keyed by a menu
code, so an expert's bits equal the paired and flat programs' (the FP32 order depends only on K) and the per-code
instructions are the paired ones. What differs from the paired kernels is shared memory only:

- every code keeps the ring its own flat program has (``c6s_code_ring``: low codes about 8 KiB in flight, k8 codes
  4 stages, fq4 / fq6 3 on N64, trimmed under the 4-CTA budget exactly as #1052 trims), in its own layout
  (``a_off`` / ``fold_off`` per code, compile-time per body); the CTA's shared block is the class maximum, and
  the zero row and the control words sit past every code's region. A paired program shares one A region of the
  deepest ring and one B region of the largest, so its low ring is often shallower than here, never deeper.

Width classes (#1053 ticket (p), RESULTS.md section 3): ``L`` = the six low codes + fq2, ``M`` = L + fq3, fq6,
``H`` = M + fq4. fq4 switches the whole binary to C6's T4 sizing (tile N, narrow N32 at one row, the full A slab),
as the paired low + fq4 programs do; fq6 does not. A layer runs the smallest class holding all its codes. fq2p5,
fq3p5, fq4p5 and fq5 have no C6 body: such layers run the generic A16 decode on slots.

The paired classes are untouched: they stay the comparators and the fallback until the switch-over (DESIGN-1053 D7).
Only the single-kernel persistent schedule is built; C6's multi-kernel fallback (taken when
``_WS_HEADER + max_m_blocks > 4 x SMs``, never at decode capacities) is refused on the host.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics import (
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_f32,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_shared_i32,
    st_shared_v4_u32,
)
from b12x.gemm.trellis_linear._fitq import FITQ_Q4K6, FITQ_T4
from b12x.moe._shared.trellis_codebooks import FITQ_LOW_LAYOUTS, trellis_tile_u32

from .fitq2_lowbit_sm120 import _FQ6_BITS, _LOW_RING_DEPTH, _LOW_RING_TARGET_BYTES, W4A16MixedTrellisSM120FitqLowDecode
from .fitq2_routed import fitq2_a16_permute_quad_f16x2
from .fitq2_slots_a8_decode import _a8s_trap
from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32
from .mixed_trellis_fitq_decode_sm120 import (
    _ACT_READY_BIT,
    _FC1_CNT_MASK,
    _ROT_DONE_STEP,
    _ROT_MASK,
    _SM120_Q_DECODE_OVERRIDE,
)
from .mixed_trellis_k4 import (
    _ACT_EXIT,
    _ACT_FC1,
    _ACT_FC2,
    _ACT_ROT,
    _CACHE_ACT_READY_BIT,
    _CACHE_ROT_READY_BIT,
    _CACHE_TAG_MASK,
    _CACHE_VALID_BIT,
    _CACHE_VALID_SHIFT,
    _WS_EXIT_COUNT,
    _WS_FC1_CURSOR,
    _WS_FC2_CURSOR,
    _WS_HEADER,
    _WS_ROT_CURSOR,
    _atomic_add_acq_rel_gpu_i32,
    _atomic_add_relaxed_gpu_i32,
    _ld_global_acquire_gpu_i32,
    _ld_global_nc_v2_u32_l2hint,
    _nanosleep,
    _st_global_relaxed_gpu_i32,
)

C6S_VERSION = 1
C6S_SLOTS = 4
# FITQ 2.0 kinds of the C6 class menus (ticket (p) RESULTS.md section 3), nested; fq4 = the T4 sizing switch.
_LOW_KINDS = ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75")
C6S_CLASSES: dict[str, tuple[str, ...]] = {
    "L": _LOW_KINDS + ("fq2",),
    "M": _LOW_KINDS + ("fq2", "fq3", "fq6"),
    "H": _LOW_KINDS + ("fq2", "fq3", "fq6", "fq4"),
}
C6S_CLASS_ORDER = ("L", "M", "H")
# Planner markers (the runtime code ids) of the C6 codes, and their kernel stream widths (trellis_bits).
C6S_MARKERS = {"fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175,
               "fq2": 2020, "fq3": 2030, "fq4": 4, "fq6": 1046}
C6S_STREAM_BITS = {**{k: v for k, v in C6S_MARKERS.items() if k in _LOW_KINDS}, "fq2": 2, "fq3": 3, "fq4": 4,
                   "fq6": _FQ6_BITS}
_SM_SMEM = 102400
_CTA_RESERVE = 1024


def c6s_class_menu(slot_class: str) -> tuple[int, ...]:
    """Markers of a C6 class menu."""
    if slot_class not in C6S_CLASSES:
        raise ValueError(f"C6 A16 decode slots: unknown class {slot_class!r} (expected one of {C6S_CLASS_ORDER})")
    return tuple(C6S_MARKERS[k] for k in C6S_CLASSES[slot_class])


def c6s_class_for_kinds(kinds) -> str | None:
    """The smallest C6 class whose menu holds every kind, or None (a code without a C6 body)."""
    kinds = set(kinds)
    if not kinds:
        raise ValueError("C6 A16 decode slots: a layer needs at least one code")
    for name in C6S_CLASS_ORDER:
        if kinds <= set(C6S_CLASSES[name]):
            return name
    return None


def c6s_code_ring(stream_bits: int, tile_n: int, a_slab_bytes: int, ctas: int, ovr: dict) -> tuple[int, int]:
    """``(depth, slab bytes)`` of one code's B ring: the ring its flat program has (#1052 ``_native_rings`` with
    both tiers equal; C6's ``_b_ring`` for fq2 / fq3 / fq4): low codes ``clamp(ceil(8 KiB / slab), 4, 8)``,
    fq4 / fq6 3 on N64, others 4, then low rings cut down to 4 and fq6 down to 2 until its layout fits ``ctas``."""
    b = int(stream_bits)
    slab = 32 * (tile_n // 16) * trellis_tile_u32(b)
    if "stages" in ovr:
        return int(ovr["stages"]), slab
    if b in FITQ_LOW_LAYOUTS:
        lo, hi = _LOW_RING_DEPTH
        depth = min(hi, max(lo, -(-_LOW_RING_TARGET_BYTES // slab)))
        floor = lo
    else:
        depth = 3 if b in (4, _FQ6_BITS) and tile_n == 64 else 4
        floor = 2 if b == _FQ6_BITS else depth
    budget = _SM_SMEM // int(ctas)
    while depth > floor and c6s_layout(tile_n, {b: (depth, slab)}, a_slab_bytes)[-1] * 4 + _CTA_RESERVE > budget:
        depth -= 1
    return depth, slab


def c6s_layout(tile_n: int, rings: dict, a_slab_bytes: int):
    """``(per-code {bits: (a_off, fold_off)}, zero16_off, ctrl_off, total words)``: each code's B ring then its A
    ring from offset 0 (C6's ``_q_persistent_smem_layout`` for one ring), the zero row and the 11 control words past
    every code's fold region and the epilogue's output tile."""
    fold_bytes = 1024 if tile_n == 32 else 2048
    out_bytes = 8 * (tile_n + 8) * 2
    per = {}
    end = out_bytes
    for b, (depth, stride) in rings.items():
        a_off = depth * stride
        fold_off = a_off + depth * a_slab_bytes
        per[b] = (a_off, fold_off)
        end = max(end, fold_off + fold_bytes)
    zero16_off = ((end + 15) // 16) * 16
    ctrl_off = zero16_off + 16
    total_bytes = ((ctrl_off + 44 + 15) // 16) * 16
    return per, zero16_off, ctrl_off, total_bytes // 4


class W4A16MixedTrellisSM120FitqDecodeSlots(W4A16MixedTrellisSM120FitqLowDecode):
    """C6's SM120 persistent FITQ decode for a layer with up to four slots of runtime codes from one class menu.

    The compiled entry has the slot ABI (``__call__``): per slot ``s`` the six tier pointers
    ``t{s}_{w13,w2,w13_scales,w2_scales,w13_global,w2_global}_ptr``, the counts ``tier{s}_{gate,up,fc2}_experts``
    and the code ``tier{s}_code``; one ``total_experts = E``."""

    C6S_ABI_VERSION = C6S_VERSION

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        menu_tiers: tuple[W4A16FusedMoeKernel, ...],
        slot_class: str,
        descriptor_bits: int = 9,
    ):
        if slot_class not in C6S_CLASSES:
            raise ValueError(f"C6 A16 decode slots: unknown class {slot_class!r}")
        bits = tuple(int(t.trellis_bits) for t in menu_tiers)
        want = tuple(C6S_STREAM_BITS[k] for k in C6S_CLASSES[slot_class])
        if bits != want:
            raise ValueError(f"C6 A16 decode slots: class {slot_class} menu needs stream widths {want}, got {bits}")
        for t in menu_tiers:
            if not (t.fc1.fitq_q or t.fc1.fitq_code in (FITQ_T4, FITQ_Q4K6)):
                raise ValueError(f"C6 A16 decode slots: tier code {t.fc1.fitq_code} has no C6 body")
        # Read by the width hooks the base constructor calls.
        self.slot_class = slot_class
        self.menu_tiers = tuple(menu_tiers)
        self.menu_bits = bits
        self.menu = tuple(C6S_MARKERS[k] for k in C6S_CLASSES[slot_class])
        self.kinds = C6S_CLASSES[slot_class]
        self.menu_units = tuple(None if t.fc1.fitq_q else float(t.fc1.fitq_output_unit) for t in menu_tiers)
        self._ring_cache: dict = {}
        # tier0 / tier1 = the narrowest and the widest-sizing menu codes: the base checks geometry agreement on them.
        super().__init__(driver=driver, tier0=menu_tiers[0], tier1=menu_tiers[-1], descriptor_bits=descriptor_bits)
        if not self.driver.activation_is_gated:
            raise ValueError("C6 A16 decode slots require a gated activation")
        self.kind_by_bits = {int(t.trellis_bits): t.fc1.fitq_code for t in menu_tiers}
        ovr = _SM120_Q_DECODE_OVERRIDE.get() or {}
        self.persistent_ctas_per_sm = int(ovr.get("ctas_per_sm", 4))
        self.rings = {b: self._b_ring(b, self.persistent_tile_n, ovr) for b in self.menu_bits}
        self.code_layout, zero16_off, ctrl_off, words = c6s_layout(
            self.persistent_tile_n, self.rings, self.persistent_a_slab_bytes
        )
        first = self.code_layout[self.menu_bits[0]]
        # (a_off, fold_off) of the first code keep the base's 5-tuple shape; the bodies use code_layout.
        self.persistent_layout = (first[0], first[1], zero16_off, ctrl_off, words)
        max_fit = max(1, _SM_SMEM // (words * 4 + _CTA_RESERVE))
        if self.persistent_ctas_per_sm > max_fit:
            self.persistent_ctas_per_sm = max_fit
        self.dispatch_order = tuple(sorted((m, ci) for ci, m in enumerate(self.menu)))
        self.live_rows = False

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "fitq2_slots_c6_decode",
                C6S_VERSION,
                C6S_SLOTS,
                self.slot_class,
                self.menu,
                tuple(sorted(self.rings.items())),
                tuple(sorted(self.code_layout.items())),
                self.persistent_ctas_per_sm,
            ),
        )

    # -------------------------------------------------------------- class-wide width hooks
    def _sm120_tier_widths_supported(self) -> bool:
        return all(b in FITQ_LOW_LAYOUTS or b in (2, 3, 4, _FQ6_BITS) for b in self.menu_bits)

    def _sm120_sizing_bits(self) -> int:
        # fq4 in the menu switches the binary to C6's T4 sizing (the paired low + fq4 rule).
        return 4 if 4 in self.menu_bits else 3

    def _b_ring(self, bits: int, tile_n: int, ovr: dict) -> tuple[int, int]:
        key = (int(bits), int(tile_n))
        if key not in self._ring_cache:
            self._ring_cache[key] = c6s_code_ring(
                int(bits), int(tile_n), self.persistent_a_slab_bytes, int(ovr.get("ctas_per_sm", 4)), ovr
            )
        return self._ring_cache[key]

    def smem_bytes(self) -> int:
        return int(self.persistent_layout[-1]) * 4

    # -------------------------------------------------------------- device: slot select, dispatch, per-code body
    @cute.jit
    def _slot_select(
        self, slot: Int32, proj: Int32, is_fc1_rt: Int32,
        s0_w13: cute.Tensor, s0_w2: cute.Tensor, s0_w13g: cute.Tensor, s0_w2g: cute.Tensor,
        s1_w13: cute.Tensor, s1_w2: cute.Tensor, s1_w13g: cute.Tensor, s1_w2g: cute.Tensor,
        s2_w13: cute.Tensor, s2_w2: cute.Tensor, s2_w13g: cute.Tensor, s2_w2g: cute.Tensor,
        s3_w13: cute.Tensor, s3_w2: cute.Tensor, s3_w13g: cute.Tensor, s3_w2g: cute.Tensor,
        code0: Int32, code1: Int32, code2: Int32, code3: Int32,
        gate0: Int32, gate1: Int32, gate2: Int32, gate3: Int32,
        up0: Int32, up1: Int32, up2: Int32, up3: Int32,
        fc2_0: Int32, fc2_1: Int32, fc2_2: Int32, fc2_3: Int32,
    ):
        """Uniform 4-way select of one slot's (weight base, row-scale base, code, gate count, local-expert limit)
        for the work item's projection. A slot field past 3 yields limit 0 (the item is skipped)."""
        code = code0
        gate = gate0
        up = up0
        fc2 = fc2_0
        w13 = get_ptr_as_int64(s0_w13, Int64(0))
        w13g = get_ptr_as_int64(s0_w13g, Int64(0))
        w2 = get_ptr_as_int64(s0_w2, Int64(0))
        w2g = get_ptr_as_int64(s0_w2g, Int64(0))
        if slot == Int32(1):
            code = code1
            gate = gate1
            up = up1
            fc2 = fc2_1
            w13 = get_ptr_as_int64(s1_w13, Int64(0))
            w13g = get_ptr_as_int64(s1_w13g, Int64(0))
            w2 = get_ptr_as_int64(s1_w2, Int64(0))
            w2g = get_ptr_as_int64(s1_w2g, Int64(0))
        if slot == Int32(2):
            code = code2
            gate = gate2
            up = up2
            fc2 = fc2_2
            w13 = get_ptr_as_int64(s2_w13, Int64(0))
            w13g = get_ptr_as_int64(s2_w13g, Int64(0))
            w2 = get_ptr_as_int64(s2_w2, Int64(0))
            w2g = get_ptr_as_int64(s2_w2g, Int64(0))
        if slot == Int32(3):
            code = code3
            gate = gate3
            up = up3
            fc2 = fc2_3
            w13 = get_ptr_as_int64(s3_w13, Int64(0))
            w13g = get_ptr_as_int64(s3_w13g, Int64(0))
            w2 = get_ptr_as_int64(s3_w2, Int64(0))
            w2g = get_ptr_as_int64(s3_w2g, Int64(0))
        b_base = w2
        g_base = w2g
        lim = fc2
        if is_fc1_rt != Int32(0):
            b_base = w13
            g_base = w13g
            lim = gate
            if proj != Int32(0):
                lim = up
        if slot < Int32(0) or slot >= Int32(C6S_SLOTS):
            lim = Int32(0)
        return b_base, g_base, code, gate, lim

    @cute.jit
    def _code_dispatch(
        self,
        lo: cutlass.Constexpr[int],
        hi: cutlass.Constexpr[int],
        code: Int32,
        is_fc1_rt: Int32, proj: Int32, local_expert: Int32, local_n_tile: Int32, output_n_tile: Int32,
        gate_cnt: Int32, b_base: Int64, g_base: Int64,
        a_slab_bytes: cutlass.Constexpr[int], zero16_off: cutlass.Constexpr[int],
        a_stride_bytes: Int32, c_tensor_base: Int64, c_stride_elem: Int32, n_chunk: Int32, a_tensor_base: Int64,
        k_slabs: Int32, route_lane: Int32, valid_rows: Int32, smem_base: Int32, tid: Int32, warp_row: Int32,
        w_n: Int32, lane: Int32, use_evict_first: Int32, b_l2_policy: Uint64, wait_dep: Int32,
        ws_state_addr: Int64, dep_mask: Int32, dep_val: Int32,
    ):
        """Balanced uniform-branch tree over ``dispatch_order[lo:hi]``; the default leaf traps."""
        if cutlass.const_expr(hi - lo == 1):
            if code == Int32(self.dispatch_order[lo][0]):
                self._code_body(
                    self.dispatch_order[lo][1], is_fc1_rt, proj, local_expert, local_n_tile, output_n_tile,
                    gate_cnt, b_base, g_base, a_slab_bytes, zero16_off, a_stride_bytes, c_tensor_base,
                    c_stride_elem, n_chunk, a_tensor_base, k_slabs, route_lane, valid_rows, smem_base, tid,
                    warp_row, w_n, lane, use_evict_first, b_l2_policy, wait_dep, ws_state_addr, dep_mask, dep_val,
                )
            else:
                _a8s_trap()
        else:
            mid = (lo + hi) // 2
            if code < Int32(self.dispatch_order[mid][0]):
                self._code_dispatch(
                    lo, mid, code, is_fc1_rt, proj, local_expert, local_n_tile, output_n_tile, gate_cnt, b_base,
                    g_base, a_slab_bytes, zero16_off, a_stride_bytes, c_tensor_base, c_stride_elem, n_chunk,
                    a_tensor_base, k_slabs, route_lane, valid_rows, smem_base, tid, warp_row, w_n, lane,
                    use_evict_first, b_l2_policy, wait_dep, ws_state_addr, dep_mask, dep_val,
                )
            else:
                self._code_dispatch(
                    mid, hi, code, is_fc1_rt, proj, local_expert, local_n_tile, output_n_tile, gate_cnt, b_base,
                    g_base, a_slab_bytes, zero16_off, a_stride_bytes, c_tensor_base, c_stride_elem, n_chunk,
                    a_tensor_base, k_slabs, route_lane, valid_rows, smem_base, tid, warp_row, w_n, lane,
                    use_evict_first, b_l2_policy, wait_dep, ws_state_addr, dep_mask, dep_val,
                )

    @cute.jit
    def _code_body(
        self,
        ci: cutlass.Constexpr[int],
        is_fc1_rt: Int32, proj: Int32, local_expert: Int32, local_n_tile: Int32, output_n_tile: Int32,
        gate_cnt: Int32, b_base: Int64, g_base: Int64,
        a_slab_bytes: cutlass.Constexpr[int], zero16_off: cutlass.Constexpr[int],
        a_stride_bytes: Int32, c_tensor_base: Int64, c_stride_elem: Int32, n_chunk: Int32, a_tensor_base: Int64,
        k_slabs: Int32, route_lane: Int32, valid_rows: Int32, smem_base: Int32, tid: Int32, warp_row: Int32,
        w_n: Int32, lane: Int32, use_evict_first: Int32, b_l2_policy: Uint64, wait_dep: Int32,
        ws_state_addr: Int64, dep_mask: Int32, dep_val: Int32,
    ):
        """C6's per-tier body (tile address, row scales, unit, ``_run_gemm_chunk_persistent``) for menu code ``ci``,
        with that code's ring and layout."""
        tile_n = self.persistent_tile_n
        cta_n_blocks = tile_n // 16
        bits = self.menu_bits[ci]
        depth, stage_bytes = self.rings[bits]
        a_off, fold_off = self.code_layout[bits]
        tile_u32 = self._tier_tile_u32(bits)
        unit = self.menu_units[ci]
        unit_f32 = cutlass.Float32(0.0 if unit is None else unit)
        row_scales_addr = Int64(0)
        b_k16_stride = Int64(0)
        b_tile_base = Int64(0)
        if is_fc1_rt != Int32(0):
            rs_plane = Int64(gate_cnt) * Int64(self.intermediate_size)
            rs_idx = (
                Int64(proj) * rs_plane
                + Int64(local_expert) * Int64(self.intermediate_size)
                + Int64(local_n_tile) * Int64(tile_n)
            )
            row_scales_addr = g_base + rs_idx * Int64(self.fitq_srow_bytes)
            b_k16_stride, b_tile_base = self._b_tile_address(
                True, tile_u32, cta_n_blocks, proj, local_expert, local_n_tile, gate_cnt,
            )
        else:
            rs_idx = Int64(local_expert) * Int64(self.hidden_size) + Int64(output_n_tile) * Int64(tile_n)
            row_scales_addr = g_base + rs_idx * Int64(self.fitq_srow_bytes)
            b_k16_stride, b_tile_base = self._b_tile_address(
                False, tile_u32, cta_n_blocks, None, local_expert, output_n_tile, None,
            )
        if cutlass.const_expr(unit is None):
            # The table's runtime unit / 2 (four bytes before its first row).
            unit_f32 = ld_global_nc_f32(g_base - Int64(4))
        self._run_gemm_chunk_persistent(
            bits, depth, a_slab_bytes, stage_bytes,
            a_off, fold_off, zero16_off,
            a_stride_bytes, c_tensor_base, c_stride_elem,
            unit_f32, output_n_tile, n_chunk,
            a_tensor_base, b_base, b_tile_base, b_k16_stride,
            k_slabs, route_lane, valid_rows, smem_base,
            tid, warp_row, w_n, lane,
            use_evict_first, b_l2_policy,
            wait_dep, ws_state_addr, dep_mask, dep_val,
            row_scales_addr,
        )

    # -------------------------------------------------------------- host entry (slot ABI)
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
    ):
        """Slot ABI (scale / LUT pointers, raw top-k ids and the GEMM scratch unused, as in the paired C6 persistent
        schedule). Absent slots (code 0, counts 0) bind the shared sentinel guard; the descriptor stride and every
        rotation table are ``total_experts = E``. Only the persistent schedule launches (the host refuses a
        workspace that would need C6's multi-kernel fallback)."""
        experts64 = cutlass.Int64(total_experts)
        h16 = cutlass.Int64(self.hidden_size // 16)
        i16 = cutlass.Int64(self.intermediate_size // 16)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        wmax = cutlass.Int64(max(self._tier_tile_u32(b) for b in self.menu_bits))
        slot_ptrs = (
            (t0_w13_ptr, t0_w2_ptr, t0_w13_global_ptr, t0_w2_global_ptr),
            (t1_w13_ptr, t1_w2_ptr, t1_w13_global_ptr, t1_w2_global_ptr),
            (t2_w13_ptr, t2_w2_ptr, t2_w13_global_ptr, t2_w2_global_ptr),
            (t3_w13_ptr, t3_w2_ptr, t3_w13_global_ptr, t3_w2_global_ptr),
        )
        gate_counts = (tier0_gate_experts, tier1_gate_experts, tier2_gate_experts, tier3_gate_experts)
        up_counts = (tier0_up_experts, tier1_up_experts, tier2_up_experts, tier3_up_experts)
        fc2_counts = (tier0_fc2_experts, tier1_fc2_experts, tier2_fc2_experts, tier3_fc2_experts)
        views = []
        for s in cutlass.range_constexpr(C6S_SLOTS):
            n13 = cutlass.Int64(gate_counts[s]) + cutlass.Int64(up_counts[s])
            p13 = cutlass.select_(n13 < cutlass.Int64(1), cutlass.Int64(1), n13)
            n2 = cutlass.Int64(fc2_counts[s])
            p2 = cutlass.select_(n2 < cutlass.Int64(1), cutlass.Int64(1), n2)
            # Views sized by the widest menu tile: extents only, every access is bounded by the slot's counts.
            views.append((
                flat(slot_ptrs[s][0], p13 * h16 * i16 * wmax),
                flat(slot_ptrs[s][1], p2 * i16 * h16 * wmax),
                flat(slot_ptrs[s][2], p13 * cutlass.Int64(self.intermediate_size)),
                flat(slot_ptrs[s][3], p2 * cutlass.Int64(self.hidden_size)),
            ))
        descriptor_map = flat(descriptor_map_ptr, cutlass.Int64(3) * experts64)
        intermediate_rotations = flat(intermediate_rotations_ptr, experts64 * cutlass.Int64(3 * self.intermediate_size))
        gate_suh = flat(gate_suh_ptr, experts64 * cutlass.Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, experts64 * cutlass.Int64(self.hidden_size))
        rotation_input = flat(rotation_input_ptr, active_m.to(cutlass.Int64) * cutlass.Int64(self.hidden_size))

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
        if Int32(_WS_HEADER) + Int32(self.driver.max_m_blocks) <= runtime_sms * Int32(4):
            persistent_ctas = runtime_sms * Int32(self.persistent_ctas_per_sm)
            self.persistent_decode_slots_kernel(
                rotation_input,
                rotation_gate,
                rotation_up,
                gate_suh,
                up_suh,
                views[0][0], views[0][1], views[0][2], views[0][3],
                views[1][0], views[1][1], views[1][2], views[1][3],
                views[2][0], views[2][1], views[2][2], views[2][3],
                views[3][0], views[3][1], views[3][2], views[3][3],
                fc1,
                activated,
                fc2,
                intermediate_rotations,
                workspace,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                total_experts,
                tier0_code, tier1_code, tier2_code, tier3_code,
                tier0_gate_experts, tier1_gate_experts, tier2_gate_experts, tier3_gate_experts,
                tier0_up_experts, tier1_up_experts, tier2_up_experts, tier3_up_experts,
                tier0_fc2_experts, tier1_fc2_experts, tier2_fc2_experts, tier3_fc2_experts,
                active_m,
                max_live_blocks,
                persistent_ctas,
            ).launch(
                grid=(persistent_ctas, 1, 1),
                block=[self.persistent_threads, 1, 1],
                min_blocks_per_mp=self.persistent_ctas_per_sm,
                stream=stream,
            )

    # -------------------------------------------------------------- persistent kernel (C6's, slot ABI)
    # Generated from W4A16MixedTrellisSM120FitqDecode.persistent_decode_kernel: slot params, total_experts
    # scalar, and the is_t0 / is_t1 tier block replaced by _slot_select + _code_dispatch.

    @cute.kernel
    def persistent_decode_slots_kernel(
        self,
        rotation_input: cute.Tensor,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        s0_w13: cute.Tensor,
        s0_w2: cute.Tensor,
        s0_w13g: cute.Tensor,
        s0_w2g: cute.Tensor,
        s1_w13: cute.Tensor,
        s1_w2: cute.Tensor,
        s1_w13g: cute.Tensor,
        s1_w2g: cute.Tensor,
        s2_w13: cute.Tensor,
        s2_w2: cute.Tensor,
        s2_w13g: cute.Tensor,
        s2_w2g: cute.Tensor,
        s3_w13: cute.Tensor,
        s3_w2: cute.Tensor,
        s3_w13g: cute.Tensor,
        s3_w2g: cute.Tensor,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        total_experts: cutlass.Int32,
        code0: cutlass.Int32,
        code1: cutlass.Int32,
        code2: cutlass.Int32,
        code3: cutlass.Int32,
        gate0: cutlass.Int32,
        gate1: cutlass.Int32,
        gate2: cutlass.Int32,
        gate3: cutlass.Int32,
        up0: cutlass.Int32,
        up1: cutlass.Int32,
        up2: cutlass.Int32,
        up3: cutlass.Int32,
        fc2_0: cutlass.Int32,
        fc2_1: cutlass.Int32,
        fc2_2: cutlass.Int32,
        fc2_3: cutlass.Int32,
        active_m: cutlass.Int32,
        max_live_blocks: cutlass.Int32,
        persistent_ctas: cutlass.Int32,
    ):
        tile_n = self.persistent_tile_n
        a_slab_bytes = self.persistent_a_slab_bytes
        rot_splits = self.rot_splits
        rot_ready_val = rot_splits * _ROT_DONE_STEP
        (
            a_off,
            fold_off,
            zero16_off,
            ctrl_off,
            smem_words,
        ) = self.persistent_layout

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        if cutlass.const_expr(self.persistent_threads == 64):
            w_n = Int32(0)
            warp_row = warp_id
        elif cutlass.const_expr(self.chains == 2):
            w_n = warp_id & Int32(1)
            warp_row = warp_id >> Int32(1)
        else:
            w_n = Int32(0)
            warp_row = warp_id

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
        pdl_signaled = Int32(0)
        participate = Int32(0)
        active_ctas = persistent_ctas

        if actual_blocks > Int32(0):
            live_routes = active_m * Int32(self.top_k)

            fc1_half_tiles = self.intermediate_size // tile_n
            fc1_n_tiles = 2 * fc1_half_tiles
            fc2_n_tiles = self.hidden_size // tile_n
            rot_nblk = self.hidden_size // 128
            blks_per_chunk = (rot_nblk + rot_splits - 1) // rot_splits

            # Wave-aware adaptive multi-tile chunking (never crosses gate/up half).
            fc1_chunk = Int32(1)
            if cutlass.const_expr(fc1_half_tiles % 2 == 0):
                fc1_t2 = actual_blocks * Int32(fc1_n_tiles // 2)
                fc1_rem2 = fc1_t2 - (fc1_t2 // persistent_ctas) * persistent_ctas
                if fc1_t2 >= persistent_ctas * Int32(2) and (
                    fc1_rem2 == Int32(0)
                    or fc1_rem2 * Int32(2) >= persistent_ctas
                    or fc1_t2 >= persistent_ctas * Int32(4)
                ):
                    fc1_chunk = Int32(2)
            fc1_tasks_per_block = Int32(fc1_n_tiles) // fc1_chunk

            # With 4 pipeline stages, intermediate_size <= 512 pins A in SMEM across chunks!
            fc2_chunk = Int32(1)
            if cutlass.const_expr(
                fc2_n_tiles % 4 == 0 and self.intermediate_size <= 512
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
                                    elif cutlass.const_expr(rot_splits == 4):
                                        rb_t = t >> Int32(2)
                                        chk_t = t & Int32(3)
                                    elif cutlass.const_expr(rot_splits == 8):
                                        rb_t = t >> Int32(3)
                                        chk_t = t & Int32(7)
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
                                        rot_ready = ((cache & Int32(_CACHE_ROT_READY_BIT)) != Int32(0)).to(Int32)
                                        if rot_ready == Int32(0):
                                            st_val = _ld_global_acquire_gpu_i32(
                                                ws_state_base + Int64(rb_t) * Int64(4)
                                            )
                                            if (st_val & Int32(_ROT_MASK)) == Int32(rot_ready_val):
                                                rot_ready = Int32(1)
                                                cache = cache | Int32(_CACHE_ROT_READY_BIT)
                                        action_d = Int32(_ACT_FC1)
                                        arg0_d = rb_t
                                        arg1_d = nt_t
                                        arg2_d = rot_ready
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
                                        pdl_now = (t + persistent_ctas >= total_fc2_tasks).to(Int32)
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
                                        arg2_d = act_done | (pdl_now << Int32(1))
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
                            lane < Int32(8)
                            and r_lane >= Int32(0)
                            and r_lane < live_routes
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
                                gp0, gp1 = fitq2_a16_permute_quad_f16x2(
                                    pack_f32x2_to_f16x2(gh0, gh1),
                                    pack_f32x2_to_f16x2(gh2, gh3),
                                    lane,
                                )
                                up0, up1 = fitq2_a16_permute_quad_f16x2(
                                    pack_f32x2_to_f16x2(uh0, uh1),
                                    pack_f32x2_to_f16x2(uh2, uh3),
                                    lane,
                                )
                                st_global_v2_u32(rot_gate_base + out_off * Int64(2), gp0, gp1)
                                st_global_v2_u32(rot_up_base + out_off * Int64(2), up0, up1)
                                r_idx += Int32(1)
                            blk += Int32(self.persistent_warps)

                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            _atomic_add_acq_rel_gpu_i32(
                                ws_state_base + Int64(rb) * Int64(4),
                                Int32(_ROT_DONE_STEP),
                            )
                    else:
                        # Unified FC1 / FC2 pipelined chunk body.
                        is_fc1_rt = (action == Int32(_ACT_FC1)).to(Int32)
                        if is_fc1_rt == Int32(0):
                            if (arg2 & Int32(2)) != Int32(0) and pdl_signaled == Int32(0):
                                cute.arch.griddepcontrol_launch_dependents()
                                pdl_signaled = Int32(1)
                        output_n_tile = arg1
                        combined_expert = block_expert_ids[rb].to(Int32)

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

                        r_lane = live_routes
                        if lane < Int32(8):
                            r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                        is_valid = (
                            lane < Int32(8)
                            and r_lane >= Int32(0)
                            and r_lane < live_routes
                        ).to(Int32)
                        valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                        route_lane = Int32(0)
                        if is_valid != Int32(0):
                            route_lane = r_lane

                        descriptor = descriptor_map[
                            Int64(descriptor_row) * Int64(total_experts) + Int64(combined_expert)
                        ].to(Int32)

                        if valid_rows > Int32(0) and descriptor >= Int32(0):
                            slot = descriptor >> Int32(self.descriptor_bits)
                            local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
                            b_base, g_base, code, gate_cnt, lim = self._slot_select(
                                slot, proj, is_fc1_rt,
                                s0_w13, s0_w2, s0_w13g, s0_w2g, s1_w13, s1_w2, s1_w13g, s1_w2g,
                                s2_w13, s2_w2, s2_w13g, s2_w2g, s3_w13, s3_w2, s3_w13g, s3_w2g,
                                code0, code1, code2, code3, gate0, gate1, gate2, gate3,
                                up0, up1, up2, up3, fc2_0, fc2_1, fc2_2, fc2_3,
                            )
                            if local_expert < lim:
                                use_evict_first = Int32(1)
                                if rb + Int32(1) < actual_blocks:
                                    if block_expert_ids[rb + Int32(1)].to(Int32) == combined_expert:
                                        use_evict_first = Int32(0)

                                a_tensor_base = activated_base
                                a_stride_bytes = Int32(self.intermediate_size * 2)
                                c_tensor_base = fc2_base_ptr
                                c_stride_elem = Int32(self.hidden_size)
                                k_slabs = Int32(self.intermediate_size // 128)
                                n_chunk = fc2_chunk
                                wait_dep = ((arg2 & Int32(1)) == Int32(0)).to(Int32)
                                dep_mask = Int32(_ACT_READY_BIT)
                                dep_val = Int32(_ACT_READY_BIT)
                                if is_fc1_rt != Int32(0):
                                    a_tensor_base = rot_gate_base
                                    if proj != Int32(0):
                                        a_tensor_base = rot_up_base
                                    a_stride_bytes = Int32(self.hidden_size * 2)
                                    c_tensor_base = fc1_base_ptr
                                    c_stride_elem = Int32(2 * self.intermediate_size)
                                    k_slabs = Int32(self.hidden_size // 128)
                                    n_chunk = fc1_chunk
                                    wait_dep = (arg2 == Int32(0)).to(Int32)
                                    dep_mask = Int32(_ROT_MASK)
                                    dep_val = Int32(rot_ready_val)

                                cta_n_blocks = tile_n // 16
                                ws_state_addr = ws_state_base + Int64(rb) * Int64(4)
                                self._code_dispatch(
                                    0, len(self.dispatch_order), code, is_fc1_rt, proj, local_expert, local_n_tile,
                                    output_n_tile, gate_cnt, b_base, g_base, a_slab_bytes, zero16_off, a_stride_bytes,
                                    c_tensor_base, c_stride_elem, n_chunk, a_tensor_base, k_slabs, route_lane, valid_rows,
                                    smem_base, tid, warp_row, w_n, lane, use_evict_first, b_l2_policy, wait_dep,
                                    ws_state_addr, dep_mask, dep_val,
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
                                        fc1_base_ptr,
                                        activated_base,
                                        intermediate_rotations,
                                        combined_expert,
                                        route_lane,
                                        valid_rows,
                                        warp_id,
                                        lane,
                                        self.persistent_warps,
                                    )
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb) * Int64(4),
                                        Int32(_ACT_READY_BIT),
                                    )

        if pdl_signaled == Int32(0):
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
                    idx += Int32(self.persistent_threads)
