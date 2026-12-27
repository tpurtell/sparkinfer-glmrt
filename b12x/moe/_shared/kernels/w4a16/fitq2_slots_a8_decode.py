"""Routed INT8 decode for any set of up to four FITQ 2.0 codes per MoE layer (#1053 ticket (b): the slot ABI).

One class binary per (arch, geometry, width class, tile order) serves every layer whose codes lie in the class menu.
Each layer binds up to :data:`A8S_SLOTS` = 4 slots; a slot carries a runtime code id (the planner marker, e.g.
20125), its own weight / row-scale bases and its gate / up / down expert counts. The descriptor
``slot << bits | local`` and the one ``total_experts = E`` stride are unchanged from #1064 (DESIGN-1053 D2, D10).

Per work item (route block, N tile, projection) the GEMM kernels:

- load the descriptor and take the slot and the tier-local expert;
- select the slot's code, bases and counts with uniform selects of kernel parameters;
- dispatch on the code through a balanced uniform-branch tree over the class menu (sorted by marker, at most
  4 levels for 13 codes) to that code's K-loop body; the default leaf (a code outside the menu, including the
  absent-slot code 0) executes ``trap``. Host validation (:mod:`.fitq2_slots`) makes it unreachable.

The rotation, activation and GEMM bodies are those of the paired class :class:`W4A16MixedTrellisFitqA8Decode`
(#1054's winner, #1361), keyed by a menu index instead of a tier: a change to that file changes the slot programs too.
The bits of an expert equal the paired kernel's. Only the rings differ (:meth:`_coop_shape`, :meth:`_split_ring`):
each code's depth drops, never below 2, until its layout fits the budget ``(100 KiB // CTAs) - 1 KiB`` of the route's
pinned CTAs/SM, and split-K rings stride by the code's own tile (the pair's stride by its widest).

Width classes (#1053 ticket (p), RESULTS.md section 5, signed off by agy and codex): ``L`` = fq0p5..fq2p5,
``M`` = L + fq3, fq3p5, ``H`` = M + fq4, fq4p5, fq6, ``X`` = H + fq5, fq5p5 (#1193; the other paths have fq5 in class
H already). A layer runs the smallest class holding all its codes.
Routes come from the class's widest tile (:func:`a8r_routes`), and every route is checked for every code of the
menu, so a graph captured for one layer's slots stays valid for any layer the binary serves (DESIGN section 5.2).
Launch bounds are pinned per route: the best :func:`a8r_paired_launch_shape` among the class's own codes.

fq5 and fq5p5 (:data:`A8S_ROW_SUM_CODES`, class X only): ``2q - 2*centre`` reaches 229 and 195, too much for an INT8
weight. Like every code but fq6 they multiply the raw ``q`` and take the centre out per K128 block with the row sum of
the activations, here ``u8`` times ``s8``. The result is at most ``128 * 127 * 229 = 3722624``, below the ``2^22`` the
FP32 conversion holds, for every ``K``: the quantiser gives ``|a| <= 127`` (``|x| <= amax`` and
``inv = fl(127 / amax)``, so ``fl(x * inv)`` rounds to 127 at most), and 128 would fit too (3751936).
"""
from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_f32,
    ld_global_nc_v2_u32,
    ld_shared_i32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_i32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.live_rows import load_live_rows
from b12x.gemm.trellis_linear._fitq_a8_decode import A8D_SMEM_LIMIT, _f32_bits, _ld_dep_v4, _mul_rn_f32
from b12x.gemm.trellis_linear._fitq_srow import load_srow_pair
from b12x.gemm.trellis_linear._native import add_rn_f32

from .fitq2_routed_a8_decode import (
    A8R_CODES,
    A8R_COOP_BSUB,
    A8R_REFUSED,
    A8R_STAGE_STRIDE,
    A8R_STAGES,
    W4A16MixedTrellisFitqA8Decode,
    _a8r_centre2,
    _a8r_rescale_factored,
    _a8r_rescale_factored_2,
    _create_l2_normal_policy,
    _fp16_round4,
    _imma_of,
    _lane_block_word,
    _ld_dep_i32,
    _ld_dep_v2_u32,
    _quant_block_quad,
    _smem_allocator,
    _st_global_v2_u32,
    _st_shared_v2_u32,
    _use_factored_q,
    a8r_coop_config,
    a8r_coop_smem_layout,
    a8r_kind,
    a8r_paired_launch_shape,
    a8r_routes,
)
from .fitq2_slots_a8_decoders import a8s_decode_tile, a8s_lane_consts, a8s_load_tile
from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32
from .mixed_trellis_k4 import _cp_async4_l2hint, _ld_global_cg_v2_u32
from .ws_a8 import A8_MAGIC_BITS, a8_rescale

A8S_VERSION = 25
A8S_SLOTS = 4
A8S_ABSENT_CODE = 0
# Width classes of the routed INT8 decode (ticket (p) RESULTS.md section 5): nested menus in width order.
A8S_CLASSES: dict[str, tuple[str, ...]] = {
    "L": A8R_CODES[:8],    # fq0p5 .. fq2p5 (<= 20 words)
    "M": A8R_CODES[:10],   # + fq3, fq3p5
    "H": A8R_CODES,        # + fq4, fq4p5, fq6
    "X": A8R_CODES[:12] + ("fq5", "fq5p5") + A8R_CODES[12:],   # + fq5, fq5p5
}
A8S_CLASS_ORDER = ("L", "M", "H", "X")
# Codes whose centre is half a unit off an integer and whose raw ``q`` passes 127: ``u8 x s8``, class X only.
A8S_ROW_SUM_CODES = A8R_REFUSED
# (SM121, hidden size, expert width) at which a class X program spills registers, by the offline audit
# (scripts/fitq2_slot_programs.py): refused. GLM-5.4's experts on two RTX cards; they have no fq5 or fq5p5.
A8S_X_SPILLS = frozenset({(False, 6144, 1024)})
# SM120 / SM121 occupancy model (64K registers in 4 sub-partitions, 256-register warp unit, 100 KiB per SM with a
# 1 KiB reserve per CTA and 128 B granularity, 1536 threads per SM).
_SM_SMEM = 102400
_SM_THREADS = 1536
_CTA_RESERVE = 1024


def a8s_marker(kind: str) -> int:
    """Planner marker (the slot ABI's runtime code id) of a FITQ 2.0 kind."""
    from b12x.moe._shared.trellis_codebooks import FITQ_CODES

    from .fitq2_routed import fitq2_kind

    for key, code in FITQ_CODES.items():
        try:
            if fitq2_kind(code) == kind:
                return int(key)
        except ValueError:
            continue
    raise ValueError(f"routed INT8 decode slots: no planner marker for {kind!r}")


def a8s_marker_kind(marker: int) -> str:
    """FITQ 2.0 kind of a planner marker (stored widths 2/3/6 are accepted for fq2/fq3/fq6); refuses codes without an
    INT8 routed decoder."""
    from .fitq2_routed_a8_decode import a8r_tier_kinds

    return a8r_tier_kinds((int(marker),), half_unit=True)[0]


def a8s_class_menu(slot_class: str) -> tuple[int, ...]:
    """Markers of a class menu, in width order."""
    if slot_class not in A8S_CLASSES:
        raise ValueError(f"routed INT8 decode slots: unknown class {slot_class!r} (expected one of {A8S_CLASS_ORDER})")
    return tuple(a8s_marker(k) for k in A8S_CLASSES[slot_class])


def a8s_class_for(markers) -> str:
    """The smallest class whose menu holds every given code (markers or stored widths)."""
    kinds = {a8s_marker_kind(m) for m in markers}
    if not kinds:
        raise ValueError("routed INT8 decode slots: a layer needs at least one code")
    for name in A8S_CLASS_ORDER:
        if kinds <= set(A8S_CLASSES[name]):
            return name
    raise AssertionError("X holds every INT8 routed code")


def a8s_spills(slot_class: str, hidden: int, width: int, sm121: bool) -> bool:
    """Whether the class is refused at this shape because its program would spill registers."""
    return slot_class == "X" and (bool(sm121), int(hidden), int(width)) in A8S_X_SPILLS


def a8s_refuse_spills(slot_class: str, hidden: int, width: int, sm121: bool, where: str) -> None:
    """The one refusal of such a shape, for the compile entry and the dispatch."""
    if a8s_spills(slot_class, hidden, width, sm121):
        raise ValueError(f"{where}: slot class {slot_class} (fq5, fq5p5) has no INT8 decode for experts of hidden size "
                         f"{hidden} and width {width} on this chip: it would spill registers. The 16-bit decode "
                         "(path 'a16_decode') has a class X program for this shape")


def _tile_words(kind: str) -> int:
    from b12x.moe._shared.trellis_codebooks import trellis_tile_u32

    return int(trellis_tile_u32(a8s_marker(kind)))


def _class_own_codes(slot_class: str) -> tuple[str, ...]:
    """Codes that put a layer into this class and no smaller one (the widest code of the layers it serves). Class X also
    counts class H's: a package with fq5 or fq5p5 anywhere runs all its layers on X, and they keep H's residency."""
    i = A8S_CLASS_ORDER.index("H" if slot_class == "X" else slot_class)
    smaller = set(A8S_CLASSES[A8S_CLASS_ORDER[i - 1]]) if i else set()
    return tuple(k for k in A8S_CLASSES[slot_class] if k not in smaller)


# ------------------------------------------------------------------------------------- shared memory per route
def a8s_split_parts(k: int, nt: int, b_sub: int) -> tuple[int, int, int]:
    """``(splits, blocks per sub-warp, fixed bytes)``: the raw-partial and split-total regions of a split-K CTA."""
    splits = (int(k) + 1023) // 1024
    bps = 8 // int(b_sub)
    raw = int(nt) * splits * (8 - bps) * 512 if b_sub > 1 else 0
    tot = int(nt) * (splits - 1) * 512
    return splits, bps, raw + tot


def a8s_split_bytes(k: int, nt: int, b_sub: int, tile_words: int, stages: int) -> int:
    """Shared bytes of a split-K CTA whose ring strides by ``tile_words`` at ``stages`` blocks per warp."""
    splits, _, fixed = a8s_split_parts(k, nt, b_sub)
    return max(16, fixed + int(nt) * splits * int(b_sub) * int(stages) * 32 * int(tile_words))


def a8s_budget_bytes(ctas: int) -> int:
    """Largest CTA shared footprint (128 B multiples, reserve excluded) at which ``ctas`` CTAs fit one SM."""
    return (_SM_SMEM // int(ctas)) // 128 * 128 - _CTA_RESERVE


def a8s_ctas(threads: int, smem: int, regs: int) -> int:
    """CTAs/SM of a kernel with ``threads``, ``smem`` shared bytes and ``regs`` registers/thread."""
    warps = (int(threads) + 31) // 32
    regs_per_warp = ((max(int(regs), 1) * 32 + 255) // 256) * 256
    by_reg = ((16384 // regs_per_warp) * 4) // warps
    by_smem = _SM_SMEM // (((int(smem) + _CTA_RESERVE + 127) // 128) * 128)
    return min(by_reg, by_smem, _SM_THREADS // int(threads), 32)


def a8s_split_stages(k: int, nt: int, b_sub: int, tile_words: int, budget: int) -> int:
    """Split-K ring depth of one body: ``min(A8R_STAGES, blocks per sub-warp)``, trimmed (never below 2)."""
    _, bps, _ = a8s_split_parts(k, nt, b_sub)
    stages = min(A8R_STAGES, bps)
    while stages > 2 and a8s_split_bytes(k, nt, b_sub, tile_words, stages) > budget:
        stages -= 1
    return stages


@dataclass(frozen=True)
class A8sRoute:
    """One GEMM route of a class binary: pinned CTAs/SM, per-menu-code ring depths, CTA shared bytes."""

    is_fc1: bool
    nt: int
    b_sub: int
    threads: int
    ctas: int
    budget: int
    stages: tuple[int, ...]
    smem: int


def a8s_plan_route(
    slot_class: str, menu_kinds, *, k: int, n16: int, nt: int, b_sub: int, sm121: bool, gated: bool, is_fc1: bool,
) -> A8sRoute:
    """Budget one GEMM route over the whole class menu; refuses a route some menu code cannot run."""
    name = "FC1" if is_fc1 else "FC2"
    tws = tuple(_tile_words(kind) for kind in menu_kinds)
    nkb, max_tw = int(k) // 128, max(tws)
    own = [_tile_words(kind) for kind in _class_own_codes(slot_class)]
    if int(b_sub) == A8R_COOP_BSUB:
        if nt not in (2, 4, 8) or n16 % nt:
            raise ValueError(f"routed INT8 decode slots {name} route (nt={nt}, cooperative) does not tile its "
                             f"{n16} N16 tiles per projection")

        def fit(tw: int, budget: int) -> tuple[int, int]:
            """The code's ring depth, trimmed to the budget (never below 2), and the CTA's shared bytes."""
            stages = a8r_coop_config(nt, tw, nkb, sm121, max_tw)[3]
            while True:
                smem = a8r_coop_smem_layout(nt, tw, nkb, sm121, max_tw, stages)[4]
                if smem <= budget or stages == 2:
                    return stages, smem
                stages -= 1

        threads = 32 * a8r_coop_config(nt, max_tw, nkb, sm121, max_tw)[1]
    else:
        splits = (int(k) + 1023) // 1024
        if nt not in (1, 2, 4, 8) or b_sub not in (1, 2, 4, 8) or n16 % nt or nt * splits * b_sub > 32:
            raise ValueError(f"routed INT8 decode slots {name} K={k} route (nt={nt}, b_sub={b_sub}) is invalid")

        def fit(tw: int, budget: int) -> tuple[int, int]:
            stages = a8s_split_stages(k, nt, b_sub, tw, budget)
            return stages, a8s_split_bytes(k, nt, b_sub, tw, stages)

        threads = 32 * int(nt) * splits * int(b_sub)
    # The best residency among the layers the class serves (those whose widest code is one of the class's own), as far
    # as the menu's widest rings leave room for it.
    shapes = [a8r_paired_launch_shape(k, nt, b_sub, tw, sm121=sm121) for tw in (*own, max_tw)]
    ctas = max(bound for cta_threads, bound, _ in shapes if cta_threads == threads)
    if sm121 and nt == 8:
        ctas = min(ctas, 3)  # a fourth 8-warp CTA costs a class program 1 to 5% on GB10 (#1361)
    while True:
        budget = a8s_budget_bytes(ctas)
        stages, sizes = zip(*(fit(tw, budget) for tw in tws))
        smem = max(sizes)
        if smem <= budget or ctas == 1:
            break
        ctas -= 1
    if smem > A8D_SMEM_LIMIT:
        raise ValueError(f"routed INT8 decode slots {name} K={k}: route (nt={nt}, b_sub={b_sub}) needs {smem} B of "
                         f"shared memory (> {A8D_SMEM_LIMIT})")
    return A8sRoute(bool(is_fc1), int(nt), int(b_sub), threads, int(ctas), int(budget), stages, int(smem))


def a8s_routes(hidden: int, intermediate: int, slot_class: str, *, max_rows: int, sm121: bool):
    """Route buckets of a class binary.

    - SM121 (classes L/M/H/X): prefer cooperative ``nt=8`` (N128 = exact 1 H128 block, 64B-aligned for
      every code including ``fq0p75`` in class H!) whenever ``n16 % 8 == 0``.
    - SM120 (classes L/M/H/X): upgrade cooperative ``nt=4`` to ``nt=8`` (4w x 2 N16, K256 super-slabs:
      2x A-reuse, 2x fewer barriers, 2x wider B-slab coalescing) once the per-projection tile width and
      row count supply ample CTA parallelism (``n16 >= 64`` and ``rows * proj_mult * (n16 // 8) >= 128``:
      glmf FC1/FC2 from ``rows >= 4`` and q4 FC2 from ``rows >= 8``). Preserves ``routes["H"] == routes["X"]``.
    """
    tws = [_tile_words(kind) for kind in A8S_CLASSES[slot_class]]
    max_tw = max(tws)
    if sm121:
        base_routes = a8r_routes(hidden, intermediate, max_rows=max_rows, sm121=True, tile_words=max_tw)
        n16_fc1 = int(intermediate) // 16
        n16_fc2 = int(hidden) // 16
        out = []
        for rows, fc1_cfg, fc2_cfg in base_routes:
            if n16_fc1 % 8 == 0:
                fc1_cfg = (8, A8R_COOP_BSUB)
            if n16_fc2 % 8 == 0:
                fc2_cfg = (8, A8R_COOP_BSUB)
            cfg = (rows, fc1_cfg, fc2_cfg)
            if out and out[-1][1:] == cfg[1:]:
                out[-1] = cfg
            else:
                out.append(cfg)
        return tuple(out)
    from .fitq2_routed_a8_decode import A8R_BUCKETS, A8R_MAX_ROWS, _gemm_route
    if not 0 < max_rows <= A8R_MAX_ROWS:
        raise ValueError(f"routed INT8 decode supports capacity 1..{A8R_MAX_ROWS} rows, got {max_rows}")
    n16_fc1 = int(intermediate) // 16
    n16_fc2 = int(hidden) // 16
    out = []
    for rows in A8R_BUCKETS:
        fc1_cfg = _gemm_route(hidden, n16_fc1, rows, False, max_tw)
        fc2_cfg = _gemm_route(intermediate, n16_fc2, rows, False, max_tw)
        if int(rows) <= 1:
            if int(max_rows) <= 1 and n16_fc1 == 32 and int(hidden) == 2048:
                fc1_cfg = (8, A8R_COOP_BSUB)
        else:
            if (
                fc1_cfg == (4, A8R_COOP_BSUB)
                and n16_fc1 >= 128
                and n16_fc1 % 8 == 0
                and int(rows) * 2 * (n16_fc1 // 8) >= 128
            ):
                fc1_cfg = (8, A8R_COOP_BSUB)
            if (
                fc2_cfg == (4, A8R_COOP_BSUB)
                and n16_fc2 >= 128
                and n16_fc2 % 8 == 0
                and int(rows) * (n16_fc2 // 8) >= 128
            ):
                fc2_cfg = (8, A8R_COOP_BSUB)
        cfg = (rows, fc1_cfg, fc2_cfg)
        if out and out[-1][1:] == cfg[1:]:
            out[-1] = cfg
        else:
            out.append(cfg)
        if rows >= max_rows:
            break
    return tuple(out)


@dsl_user_op
def _a8s_trap(*, loc=None, ip=None):
    """The dispatch tree's default leaf: a slot code outside the class menu (unreachable after bind validation)."""
    llvm.inline_asm(
        None, [], "trap;", "", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _a8s_opaque_i32(v, *, loc=None, ip=None) -> Int32:
    """Volatile copy of ``v`` isolating per-code lane constants across the balanced dispatch tree."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(v).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bar_sync_dyn(bar_id, threads: cutlass.Constexpr[int], *, loc=None, ip=None):
    """Named sub-group barrier ``bar.sync bar_id, threads`` (``bar_id`` in 1..15, uniform across sub-group)."""
    llvm.inline_asm(
        None,
        [Int32(bar_id).ir_value(loc=loc, ip=ip)],
        f"bar.sync $0, {int(threads)};",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dataclass(frozen=True)
class A8sPar4Plan:
    """Shared-memory & per-code stage plan for 16-warp ``par4`` fused FC1 ((Gate || Up) x Split-K2)."""

    sub_threads: int
    cta_threads: int
    sub_stride: int
    smem: int
    stages: tuple[int, ...]
    asc_offs: tuple[int, ...]
    b_offs: tuple[int, ...]


def a8s_plan_par4(menu_kinds, *, nt: int = 8) -> A8sPar4Plan:
    """Plan 4 disjoint 4-warp (128-thread, ``npw=2, k_step=1``) sub-groups inside one 512-thread CTA."""
    tws = tuple(_tile_words(kind) for kind in menu_kinds)
    # 128 B CTA header + 4 disjoint sub-group slabs <= A8D_SMEM_LIMIT (101376 B) -> <= 25216 B / sub-group.
    sub_budget = ((A8D_SMEM_LIMIT - 128) // 4) // 128 * 128
    stages_list = []
    asc_list = []
    b_list = []
    sub_sizes = []
    for tw in tws:
        b_slab = 32 * int(nt) * tw
        st = 2
        a_off = 512  # 0..511: per-sub-group srow_sm (4w x 8g x 16B)
        asc_off = a_off + st * 8 * A8R_STAGE_STRIDE
        b_off = ((asc_off + st * 64 + 127) // 128) * 128
        sub_sz = ((b_off + st * b_slab + 127) // 128) * 128
        if sub_sz > sub_budget:
            st = 1
            asc_off = a_off + st * 8 * A8R_STAGE_STRIDE
            b_off = ((asc_off + st * 64 + 127) // 128) * 128
            sub_sz = ((b_off + st * b_slab + 127) // 128) * 128
        stages_list.append(st)
        asc_list.append(asc_off)
        b_list.append(b_off)
        sub_sizes.append(sub_sz)
    sub_stride = max(sub_sizes)
    smem = 128 + 4 * sub_stride
    if smem > A8D_SMEM_LIMIT:
        raise ValueError(f"routed INT8 decode slots par4 SMEM {smem} exceeds {A8D_SMEM_LIMIT}")
    return A8sPar4Plan(
        sub_threads=128,
        cta_threads=512,
        sub_stride=int(sub_stride),
        smem=int(smem),
        stages=tuple(stages_list),
        asc_offs=tuple(asc_list),
        b_offs=tuple(b_list),
    )


# --------------------------------------------------------------------------------------------- kernel
class W4A16MixedTrellisFitqA8DecodeSlots(W4A16MixedTrellisFitqA8Decode):
    """Routed INT8 decode of a FITQ 2.0 layer with up to four slots of runtime codes from one class menu.

    The compiled entry has the slot ABI (``__call__``): per slot ``s`` the six tier pointers
    ``t{s}_{w13,w2,w13_scales,w2_scales,w13_global,w2_global}_ptr``, the counts
    ``tier{s}_{gate,up,fc2}_experts`` and the code ``tier{s}_code``; one ``total_experts = E``."""

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        menu_tiers: tuple[W4A16FusedMoeKernel, ...],
        slot_class: str,
        descriptor_bits: int = 9,
        live_rows: bool = False,
        tile_order: str | None = None,
        sm121: bool | None = None,
    ):
        if slot_class not in A8S_CLASSES:
            raise ValueError(f"routed INT8 decode slots: unknown class {slot_class!r}")
        kinds = tuple(a8r_kind(t.fc1.fitq_code, half_unit=True) for t in menu_tiers)
        if kinds != A8S_CLASSES[slot_class]:
            raise ValueError(f"routed INT8 decode slots: class {slot_class} menu is {A8S_CLASSES[slot_class]}, "
                             f"got tiers {kinds}")
        if sm121 is None:
            from .fitq_ws_a8 import _resolve_target_cc

            sm121 = _resolve_target_cc() == (12, 1)
        routes = a8s_routes(driver.hidden_size, driver.intermediate_size, slot_class,
                            max_rows=int(driver.size_m), sm121=sm121)
        # The paired constructor validates the driver and the scratch layout; tier0/tier1 = the class's narrowest
        # and widest code, so its route check runs at the class's widest tile.
        super().__init__(
            driver=driver, tier0=menu_tiers[0], tier1=menu_tiers[-1], descriptor_bits=descriptor_bits,
            routes=routes, live_rows=live_rows, tile_order=tile_order,
        )
        self.slot_class = slot_class
        self.sm121 = bool(sm121)
        self.menu_tiers = tuple(menu_tiers)
        self.menu = tuple(a8s_marker(kind) for kind in kinds)
        self.kinds = kinds
        self.tile_words = tuple(int(t.trellis_tile_u32) for t in menu_tiers)
        for kind, words in zip(self.kinds, self.tile_words):
            if words % 2:
                raise ValueError(f"routed INT8 decode stages even-word tiles; {kind} tile has {words} words")
        self.static_units = tuple(None if t.fc1.fitq_q else float(t.fc1.fitq_output_unit) for t in menu_tiers)
        self.same_tier_code = False
        # Balanced dispatch: menu indices ordered by marker (the runtime code id).
        self.dispatch_order = tuple(sorted((m, ci) for ci, m in enumerate(self.menu)))
        plans = {}
        for is_fc1, gemm_routes in ((True, self.fc1_routes), (False, self.fc2_routes)):
            k, _, _, n16, _ = self._gemm_geom(is_fc1)
            for _, (nt, b_sub) in gemm_routes:
                coop_sm121 = (
                    False
                    if (
                        self.sm121
                        and int(nt) == 8
                        and int(b_sub) == A8R_COOP_BSUB
                        and int(k) >= 1024
                        and int(n16) >= 64
                        and (not is_fc1 or int(self.size_m) > 1)
                    )
                    else self.sm121
                )
                plans[(is_fc1, int(nt), int(b_sub))] = a8s_plan_route(
                    slot_class, kinds, k=k, n16=n16, nt=int(nt), b_sub=int(b_sub), sm121=coop_sm121,
                    gated=self.is_gated, is_fc1=is_fc1,
                )
        self.route_plans = plans
        # Non-overlapping asc_act region inside rotation_up for gated fused FC1+act_quant (PDL-safe!):
        # rotation_up holds 2 * R * H bytes; asc_gate + asc_up occupy only R * H / 8 bytes (6.25% of buffer!).
        if self.is_gated:
            rot_up_bytes = 2 * self.capacity_routes * self.hidden_size
            fused_off = ((2 * self.capacity_routes * self.nkb_h * 8) + 127) & ~127
            act_sc_bytes = self.capacity_routes * self.nkb_i * 8
            self.has_fused_asc_act = (fused_off + act_sc_bytes) <= rot_up_bytes
            self.asc_act_offset = fused_off if self.has_fused_asc_act else int(self.layout["asc_act"])
        else:
            self.has_fused_asc_act = False
            self.asc_act_offset = int(self.layout["asc_act"])
        fc1_splits = (self.hidden_size + 1023) // 1024
        self.par4_fc1_plan: A8sPar4Plan | None = (
            a8s_plan_par4(kinds, nt=8)
            if (
                int(self.size_m) <= 1
                and self.is_gated
                and self.has_fused_asc_act
                and (True, 8, A8R_COOP_BSUB) in plans
                and fc1_splits in (2, 4)
                and self.nkb_h % 8 == 0
            )
            else None
        )
        max_smem = max(p.smem for p in plans.values())
        if self.par4_fc1_plan is not None:
            max_smem = max(max_smem, self.par4_fc1_plan.smem)
        self.shared_words = (max_smem + 3) // 4
        self.fc1_splits = int(fc1_splits)
        self.par4_max_rows = int(self._par4_max_rows())
        self.rot_tail_warps = 192 if self.sm121 else 752
        self.k4_eligible = self.sm121 and (int(self.top_k) % 4 == 0)
        self.k4_groups = max(1, int(self.top_k) // 4)
        k4_warp_thresh = 384 if self.sm121 else 1504
        self.k4_min_m = (k4_warp_thresh + self.k4_groups * int(self.nkb_h) - 1) // max(
            1, self.k4_groups * int(self.nkb_h)
        )

    def _can_fuse_fc1_act(self, nt: int, b_sub: int, rows_max: int) -> bool:
        del rows_max
        return bool(
            int(self.size_m) <= 1
            and (self.sm121 or int(self.intermediate_size) <= 512)
            and self.is_gated
            and self.has_fused_asc_act
            and int(b_sub) == A8R_COOP_BSUB
            and int(nt) == 8
            and self.route_plans[(True, int(nt), int(b_sub))].smem >= 128 + 16 * 272
        )

    def _par4_max_rows(self) -> int:
        """Largest ``active_m`` at which 16-warp ``par4`` ((Gate || Up) x Split-K2) runs instead of serial fused FC1."""
        if self.par4_fc1_plan is None:
            return 0
        groups = (self.intermediate_size // 16) // 8
        cta_per_row = max(1, int(self.top_k) * groups)
        cta_thresh = 48 if self.sm121 else 64
        return cta_thresh // cta_per_row

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        par4_key = (
            (self.par4_fc1_plan.sub_stride, self.par4_fc1_plan.smem, self.par4_fc1_plan.stages)
            if self.par4_fc1_plan is not None
            else None
        )
        return super().__cache_key__ + (
            (
                "fitq_a8_decode_slots",
                A8S_VERSION,
                A8S_SLOTS,
                self.slot_class,
                self.menu,
                self.has_fused_asc_act,
                self.asc_act_offset,
                par4_key,
                tuple(sorted((key, p.ctas, p.stages, p.smem) for key, p in self.route_plans.items())),
            ),
        )

    def route_launches(self) -> tuple[A8sRoute, ...]:
        """GEMM launches in trace order (FC1 buckets, then FC2 buckets): what the compiled functions are."""
        return tuple(
            self.route_plans[(is_fc1, int(nt), int(b_sub))]
            for is_fc1, gemm_routes in ((True, self.fc1_routes), (False, self.fc2_routes))
            for _, (nt, b_sub) in gemm_routes
        )

    def _coop_shape(self, tier: int, is_fc1: bool, nt: int, par_k_splits: int = 1) -> tuple[int, ...]:
        """The paired kernel's cooperative body of menu code ``tier``, its ring depth from the route plan."""
        if par_k_splits == 2:
            assert self.par4_fc1_plan is not None
            p = self.par4_fc1_plan
            return (2, 4, 1, p.stages[tier], 512, p.asc_offs[tier], p.b_offs[tier])
        k, nkb_g, _, n16, _ = self._gemm_geom(is_fc1)
        coop_sm121 = (
            False
            if (
                self.sm121
                and int(nt) == 8
                and int(k) >= 1024
                and int(n16) >= 64
                and (not is_fc1 or int(self.size_m) > 1)
            )
            else self.sm121
        )
        shape = (nt, self.tile_words[tier], nkb_g, coop_sm121, max(self.tile_words))
        npw, n_warps, k_step, _ = a8r_coop_config(*shape)
        stages = self.route_plans[(bool(is_fc1), int(nt), A8R_COOP_BSUB)].stages[tier]
        return (npw, n_warps, k_step, stages, *a8r_coop_smem_layout(*shape, stages)[:3])

    def _split_ring(self, tier: int, is_fc1: bool, nt: int, b_sub: int) -> tuple[int, int]:
        """Split-K: the ring strides by the code's own tile, its depth comes from the route plan."""
        return self.route_plans[(bool(is_fc1), int(nt), int(b_sub))].stages[tier], 32 * self.tile_words[tier]

    # ------------------------------------------------------------------ slot-only pipelined K128 & persistent bodies
    @cute.jit
    def _slot_coop_compute_k128(
        self,
        a_rd: Int32,
        asc_rd: Int32,
        b_warp_base: Int32,
        in_a0: Float32,
        in_a1: Float32,
        in_a2: Float32,
        in_a3: Float32,
        in_b0: Float32,
        in_b1: Float32,
        in_b2: Float32,
        in_b3: Float32,
        npw: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        tile_words: cutlass.Constexpr[int],
        factored_q: cutlass.Constexpr[bool],
        centre2: cutlass.Constexpr[int],
        b_row_stride: cutlass.Constexpr[int],
        consts,
        lane: Int32,
    ):
        """Pipelined SMEM-load / decode / IMMA K128 step with ``b_a``/``b_b`` interleaving for ``npw == 2``."""
        split_a0, split_a1, split_a2, split_a3 = in_a0, in_a1, in_a2, in_a3
        split_b0, split_b1, split_b2, split_b3 = in_b0, in_b1, in_b2, in_b3
        imma = _imma_of(kind)
        init_acc = Uint32(0) if cutlass.const_expr(factored_q) else Uint32(A8_MAGIC_BITS)
        if cutlass.const_expr(npw == 2):
            b_a = b_warp_base
            b_b = b_warp_base + Int32(4 * tile_words)
            x0, x1, x2, x3 = ld_shared_v4_u32(a_rd)
            ra0 = a8s_load_tile(b_a, lane, consts, kind)
            ra1 = a8s_load_tile(b_a + Int32(b_row_stride), lane, consts, kind)
            w0_0, w0_1 = a8s_decode_tile(ra0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(ra1, lane, consts, kind)
            rb0 = a8s_load_tile(b_b, lane, consts, kind)
            rb1 = a8s_load_tile(b_b + Int32(b_row_stride), lane, consts, kind)
            aa0, aa1, aa2, aa3 = imma(
                init_acc, init_acc, init_acc, init_acc, w0_0, w0_1, w1_0, w1_1, x0, x1
            )
            w0_0, w0_1 = a8s_decode_tile(rb0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(rb1, lane, consts, kind)
            ra0 = a8s_load_tile(b_a + Int32(2 * b_row_stride), lane, consts, kind)
            ra1 = a8s_load_tile(b_a + Int32(3 * b_row_stride), lane, consts, kind)
            ab0, ab1, ab2, ab3 = imma(
                init_acc, init_acc, init_acc, init_acc, w0_0, w0_1, w1_0, w1_1, x0, x1
            )
            w0_0, w0_1 = a8s_decode_tile(ra0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(ra1, lane, consts, kind)
            rb0 = a8s_load_tile(b_b + Int32(2 * b_row_stride), lane, consts, kind)
            rb1 = a8s_load_tile(b_b + Int32(3 * b_row_stride), lane, consts, kind)
            aa0, aa1, aa2, aa3 = imma(aa0, aa1, aa2, aa3, w0_0, w0_1, w1_0, w1_1, x2, x3)
            w0_0, w0_1 = a8s_decode_tile(rb0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(rb1, lane, consts, kind)
            x4, x5, x6, x7 = ld_shared_v4_u32(a_rd + Int32(16))
            ra0 = a8s_load_tile(b_a + Int32(4 * b_row_stride), lane, consts, kind)
            ra1 = a8s_load_tile(b_a + Int32(5 * b_row_stride), lane, consts, kind)
            ab0, ab1, ab2, ab3 = imma(ab0, ab1, ab2, ab3, w0_0, w0_1, w1_0, w1_1, x2, x3)

            w0_0, w0_1 = a8s_decode_tile(ra0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(ra1, lane, consts, kind)
            rb0 = a8s_load_tile(b_b + Int32(4 * b_row_stride), lane, consts, kind)
            rb1 = a8s_load_tile(b_b + Int32(5 * b_row_stride), lane, consts, kind)
            aa0, aa1, aa2, aa3 = imma(aa0, aa1, aa2, aa3, w0_0, w0_1, w1_0, w1_1, x4, x5)
            w0_0, w0_1 = a8s_decode_tile(rb0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(rb1, lane, consts, kind)
            ra0 = a8s_load_tile(b_a + Int32(6 * b_row_stride), lane, consts, kind)
            ra1 = a8s_load_tile(b_a + Int32(7 * b_row_stride), lane, consts, kind)
            ab0, ab1, ab2, ab3 = imma(ab0, ab1, ab2, ab3, w0_0, w0_1, w1_0, w1_1, x4, x5)
            w0_0, w0_1 = a8s_decode_tile(ra0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(ra1, lane, consts, kind)
            rb0 = a8s_load_tile(b_b + Int32(6 * b_row_stride), lane, consts, kind)
            rb1 = a8s_load_tile(b_b + Int32(7 * b_row_stride), lane, consts, kind)
            s0_bits, sum_a0, s1_bits, sum_a1 = ld_shared_v4_u32(asc_rd)
            aa0, aa1, aa2, aa3 = imma(aa0, aa1, aa2, aa3, w0_0, w0_1, w1_0, w1_1, x6, x7)
            w0_0, w0_1 = a8s_decode_tile(rb0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(rb1, lane, consts, kind)
            ab0, ab1, ab2, ab3 = imma(ab0, ab1, ab2, ab3, w0_0, w0_1, w1_0, w1_1, x6, x7)

            if cutlass.const_expr(factored_q):
                split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = (
                    _a8r_rescale_factored_2(
                        split_a0, split_a1, split_a2, split_a3,
                        split_b0, split_b1, split_b2, split_b3,
                        aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3,
                        s0_bits, sum_a0, s1_bits, sum_a1, centre2,
                    )
                )
            else:
                s0, s1 = u32_as_f32(s0_bits), u32_as_f32(s1_bits)
                split_a0 = a8_rescale(split_a0, aa0, s0)
                split_a1 = a8_rescale(split_a1, aa1, s1)
                split_a2 = a8_rescale(split_a2, aa2, s0)
                split_a3 = a8_rescale(split_a3, aa3, s1)
                split_b0 = a8_rescale(split_b0, ab0, s0)
                split_b1 = a8_rescale(split_b1, ab1, s1)
                split_b2 = a8_rescale(split_b2, ab2, s0)
                split_b3 = a8_rescale(split_b3, ab3, s1)
            return split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3
        else:
            x0, x1, x2, x3 = ld_shared_v4_u32(a_rd)
            r0 = a8s_load_tile(b_warp_base, lane, consts, kind)
            r1 = a8s_load_tile(b_warp_base + Int32(b_row_stride), lane, consts, kind)
            w0_0, w0_1 = a8s_decode_tile(r0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(r1, lane, consts, kind)
            r0 = a8s_load_tile(b_warp_base + Int32(2 * b_row_stride), lane, consts, kind)
            r1 = a8s_load_tile(b_warp_base + Int32(3 * b_row_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma(
                init_acc, init_acc, init_acc, init_acc, w0_0, w0_1, w1_0, w1_1, x0, x1
            )
            w0_0, w0_1 = a8s_decode_tile(r0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(r1, lane, consts, kind)
            x4, x5, x6, x7 = ld_shared_v4_u32(a_rd + Int32(16))
            r0 = a8s_load_tile(b_warp_base + Int32(4 * b_row_stride), lane, consts, kind)
            r1 = a8s_load_tile(b_warp_base + Int32(5 * b_row_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma(acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x2, x3)
            w0_0, w0_1 = a8s_decode_tile(r0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(r1, lane, consts, kind)
            r0 = a8s_load_tile(b_warp_base + Int32(6 * b_row_stride), lane, consts, kind)
            r1 = a8s_load_tile(b_warp_base + Int32(7 * b_row_stride), lane, consts, kind)
            s0_bits, sum_a0, s1_bits, sum_a1 = ld_shared_v4_u32(asc_rd)
            acc0, acc1, acc2, acc3 = imma(acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x4, x5)
            w0_0, w0_1 = a8s_decode_tile(r0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(r1, lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma(acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x6, x7)
            if cutlass.const_expr(factored_q):
                split_a0, split_a1, split_a2, split_a3 = _a8r_rescale_factored(
                    split_a0, split_a1, split_a2, split_a3, acc0, acc1, acc2, acc3,
                    s0_bits, sum_a0, s1_bits, sum_a1, centre2,
                )
            else:
                s0, s1 = u32_as_f32(s0_bits), u32_as_f32(s1_bits)
                split_a0 = a8_rescale(split_a0, acc0, s0)
                split_a1 = a8_rescale(split_a1, acc1, s1)
                split_a2 = a8_rescale(split_a2, acc2, s0)
                split_a3 = a8_rescale(split_a3, acc3, s1)
            return split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3

    @cute.jit
    def _slot_issue_coop_b_slab_uniform(
        self,
        stage: Int32,
        tid: Int32,
        b_slab_addr: Int64,
        b_off0: Int32,
        b_pass_stride: cutlass.Constexpr[int],
        b_off: cutlass.Constexpr[int],
        b_slab_bytes: cutlass.Constexpr[int],
        b_total_chunks: cutlass.Constexpr[int],
        b_passes: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        b_l2_policy: Uint64,
        smem_base: Int32,
    ):
        """1-register stride B-slab copy when ``cta_threads`` is a multiple of ``k16_chunks``."""
        b_stage = smem_base + Int32(b_off) + stage * Int32(b_slab_bytes)
        src_base = b_slab_addr + b_off0.to(Int64)
        for p in cutlass.range_constexpr(b_passes):
            if cutlass.const_expr((p + 1) * cta_threads <= b_total_chunks):
                dst = b_stage + Int32(p * cta_threads * 16) + tid * Int32(16)
                src = src_base + Int64(p * b_pass_stride)
                _cp_async4_l2hint(dst, src, b_l2_policy)
            else:
                rem = b_total_chunks - p * cta_threads
                if tid < Int32(rem):
                    dst = b_stage + Int32(p * cta_threads * 16) + tid * Int32(16)
                    src = src_base + Int64(p * b_pass_stride)
                    _cp_async4_l2hint(dst, src, b_l2_policy)

    @cute.jit
    def _slot_coop_step_body(
        self,
        s_idx: Int32,
        cur_stage: Int32,
        next_stage: Int32,
        in_a0: Float32,
        in_a1: Float32,
        in_a2: Float32,
        in_a3: Float32,
        in_b0: Float32,
        in_b1: Float32,
        in_b2: Float32,
        in_b3: Float32,
        eff_stages: cutlass.Constexpr[int],
        n_steps: cutlass.Constexpr[int],
        k_step: cutlass.Constexpr[int],
        npw: cutlass.Constexpr[int],
        nkb: cutlass.Constexpr[int],
        k: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        tile_words: cutlass.Constexpr[int],
        factored_q: cutlass.Constexpr[bool],
        centre2: cutlass.Constexpr[int],
        a_off: cutlass.Constexpr[int],
        asc_off: cutlass.Constexpr[int],
        b_off: cutlass.Constexpr[int],
        b_slab_bytes: cutlass.Constexpr[int],
        b_row_stride: cutlass.Constexpr[int],
        use_n64_group_slab: cutlass.Constexpr[bool],
        use_uniform_b: cutlass.Constexpr[bool],
        b_pass_stride: cutlass.Constexpr[int],
        b_total_chunks: cutlass.Constexpr[int],
        b_passes: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        group_chunks: cutlass.Constexpr[int],
        group_passes: cutlass.Constexpr[int],
        grp_thr: cutlass.Constexpr[int],
        smem_base: Int32,
        b_tile_base: Int64,
        b_stage_stride_bytes: Int64,
        b_hoisted_offs,
        b_off0: Int32,
        g_tid: Int32,
        b_group_smem_off: Int32,
        b_warp_off: Int32,
        b_l2_policy: Uint64,
        a_base: Int64,
        s_base: Int64,
        a_route: Int32,
        a_valid: Int32,
        sc_route: Int32,
        sc_valid: Int32,
        a_lane_off: Int32,
        consts,
        tid: Int32,
        lane: Int32,
        c: Int32,
        k_step_offset: Int32 = Int32(0),
        use_named_bar: cutlass.Constexpr[bool] = False,
        bar_id: Int32 = Int32(0),
    ):
        if cutlass.const_expr(eff_stages == 1):
            if cutlass.const_expr(use_n64_group_slab):
                self._issue_coop_b_slab_n64(
                    Int32(0), g_tid, b_tile_base + s_idx.to(Int64) * b_stage_stride_bytes,
                    b_group_smem_off, b_off, b_slab_bytes, group_chunks, group_passes,
                    b_l2_policy, smem_base, grp_thr,
                )
            elif cutlass.const_expr(use_uniform_b):
                self._slot_issue_coop_b_slab_uniform(
                    Int32(0), tid, b_tile_base + s_idx.to(Int64) * b_stage_stride_bytes, b_off0,
                    b_pass_stride, b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                    b_l2_policy, smem_base,
                )
            else:
                self._issue_coop_b_slab(
                    Int32(0), tid, b_tile_base + s_idx.to(Int64) * b_stage_stride_bytes, b_hoisted_offs,
                    b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                    b_l2_policy, smem_base,
                )
            self._issue_coop_a_slab(
                s_idx * Int32(k_step) + k_step_offset, Int32(0), tid, a_base, s_base,
                a_route, a_valid, sc_route, sc_valid,
                k, nkb, smem_base, a_off, asc_off, 0, k_step,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(use_named_bar):
                _bar_sync_dyn(bar_id, cta_threads)
            else:
                cute.arch.sync_threads()

            a_stage = smem_base + Int32(a_off) + a_lane_off
            asc_stage = smem_base + Int32(asc_off) + c * Int32(16)
            b_stage = smem_base + Int32(b_off) + b_warp_off
            split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._slot_coop_compute_k128(
                a_stage, asc_stage, b_stage,
                in_a0, in_a1, in_a2, in_a3,
                in_b0, in_b1, in_b2, in_b3,
                npw, kind, tile_words, factored_q, centre2, b_row_stride, consts, lane,
            )
            if cutlass.const_expr(use_named_bar):
                _bar_sync_dyn(bar_id, cta_threads)
            else:
                cute.arch.sync_threads()
            return split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3

        cute.arch.cp_async_wait_group(eff_stages - 2)
        if cutlass.const_expr(use_named_bar):
            _bar_sync_dyn(bar_id, cta_threads)
        else:
            cute.arch.sync_threads()

        next_s = s_idx + Int32(eff_stages - 1)
        if next_s < Int32(n_steps):
            if cutlass.const_expr(use_n64_group_slab):
                self._issue_coop_b_slab_n64(
                    next_stage, g_tid, b_tile_base + next_s.to(Int64) * b_stage_stride_bytes,
                    b_group_smem_off, b_off, b_slab_bytes, group_chunks, group_passes,
                    b_l2_policy, smem_base, grp_thr,
                )
            elif cutlass.const_expr(use_uniform_b):
                self._slot_issue_coop_b_slab_uniform(
                    next_stage, tid, b_tile_base + next_s.to(Int64) * b_stage_stride_bytes, b_off0,
                    b_pass_stride, b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                    b_l2_policy, smem_base,
                )
            else:
                self._issue_coop_b_slab(
                    next_stage, tid, b_tile_base + next_s.to(Int64) * b_stage_stride_bytes, b_hoisted_offs,
                    b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                    b_l2_policy, smem_base,
                )
            self._issue_coop_a_slab(
                next_s * Int32(k_step) + k_step_offset, next_stage, tid, a_base, s_base,
                a_route, a_valid, sc_route, sc_valid,
                k, nkb, smem_base, a_off, asc_off, 0, k_step,
            )
        cute.arch.cp_async_commit_group()

        a_stage = smem_base + Int32(a_off) + cur_stage * Int32(k_step * 8 * A8R_STAGE_STRIDE) + a_lane_off
        asc_stage = smem_base + Int32(asc_off) + cur_stage * Int32(k_step * 64) + c * Int32(16)
        b_stage = smem_base + Int32(b_off) + cur_stage * Int32(b_slab_bytes) + b_warp_off
        split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._slot_coop_compute_k128(
            a_stage, asc_stage, b_stage,
            in_a0, in_a1, in_a2, in_a3,
            in_b0, in_b1, in_b2, in_b3,
            npw, kind, tile_words, factored_q, centre2, b_row_stride, consts, lane,
        )
        if cutlass.const_expr(k_step == 2):
            split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._slot_coop_compute_k128(
                a_stage + Int32(8 * A8R_STAGE_STRIDE),
                asc_stage + Int32(64),
                b_stage + Int32(8 * b_row_stride),
                split_a0, split_a1, split_a2, split_a3,
                split_b0, split_b1, split_b2, split_b3,
                npw, kind, tile_words, factored_q, centre2, b_row_stride, consts, lane,
            )
        return split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3

    @cute.jit
    def _slot_coop_tier_tile(
        self,
        tier: cutlass.Constexpr[int],
        is_fc1: cutlass.Constexpr[bool],
        nt: cutlass.Constexpr[int],
        smem_base: Int32,
        w_base: Int64,
        g_base: Int64,
        a_base: Int64,
        s_base: Int64,
        out_base: Int64,
        proj: Int32,
        local: Int32,
        gate_cnt: Int32,
        group: Int32,
        a_route: Int32,
        a_valid: Int32,
        sc_route: Int32,
        sc_valid: Int32,
        b_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        first_tile: Int32,
        out_f16=None,
        par_k_splits: cutlass.Constexpr[int] = 1,
        use_named_bar: cutlass.Constexpr[bool] = False,
        bar_id: Int32 = Int32(0),
        hdr_smem: Int32 | None = None,
        srow_off: cutlass.Constexpr[int] = 128,
        sp_id: Int32 = Int32(0),
        out_fp32=None,
        out_fp32_hi=None,
        out_srow=None,
    ):
        """Slot cooperative GEMM tile: pipelined low-IMAD decoders, 1-reg stride B-copy, optional par4 split-K2."""
        kind = self.kinds[tier]
        tile_words = self.tile_words[tier]
        factored_q = _use_factored_q(kind)
        centre2 = _a8r_centre2(kind)
        k, nkb, splits, n16_proj, cols = self._gemm_geom(is_fc1)
        npw, n_warps, k_step, stages, a_off, asc_off, b_off = self._coop_shape(tier, is_fc1, nt, par_k_splits)
        n_steps_full = nkb // k_step
        n_steps = n_steps_full // par_k_splits
        eff_stages = min(stages, n_steps + 1)
        half_splits = splits // 2
        cta_threads = 32 * n_warps
        tile_bytes = 4 * tile_words
        k16_slab_bytes = nt * tile_bytes
        k16_rows = 8 * k_step
        b_slab_bytes = k16_rows * k16_slab_bytes
        k16_chunks = k16_slab_bytes // 16
        b_total_chunks = k16_rows * k16_chunks
        b_passes = (b_total_chunks + cta_threads - 1) // cta_threads
        hdr_base = smem_base if cutlass.const_expr(hdr_smem is None) else hdr_smem

        g = lane >> Int32(2)
        c = lane & Int32(3)
        n16 = group * Int32(nt) + warp * Int32(npw)
        col = n16 * Int32(16) + g * Int32(2)
        out_col = col
        if cutlass.const_expr(is_fc1 and self.is_gated):
            out_col = proj * Int32(self.intermediate_size) + col

        use_n64_group_slab = self.fitq_n64_major and nt in (4, 8)
        group_slab_bytes = k16_rows * 4 * tile_bytes
        group_chunks = group_slab_bytes // 16
        grp_thr = 64 if (nt == 8 and npw == 2) else 128
        group_passes = (group_chunks + grp_thr - 1) // grp_thr
        b_row_stride = (4 * tile_bytes) if use_n64_group_slab else k16_slab_bytes
        use_uniform_b = (not use_n64_group_slab) and (cta_threads % k16_chunks == 0)
        b_k16_stride_val = (4 * tile_bytes) if self.fitq_n64_major else (n16_proj * tile_bytes)
        b_pass_stride = (cta_threads // k16_chunks) * b_k16_stride_val if use_uniform_b else 0

        b_off0 = Int32(0)
        if cutlass.const_expr(use_n64_group_slab):
            g0_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), group * Int32(nt), tile_words
            )
            b_stage_stride_bytes = Int64(group_slab_bytes)
            if cutlass.const_expr(nt == 8):
                ng_stride_bytes = Int64(k // 16) * Int64(4 * tile_bytes)
                if cutlass.const_expr(npw == 2):
                    g_idx = tid >> Int32(6)
                    g_tid = tid & Int32(63)
                    b_warp_off = (
                        (warp >> Int32(1)) * Int32(group_slab_bytes)
                        + (warp & Int32(1)) * Int32(2 * tile_bytes)
                    )
                else:
                    g_idx = tid >> Int32(7)
                    g_tid = tid & Int32(127)
                    b_warp_off = (
                        (warp >> Int32(2)) * Int32(group_slab_bytes)
                        + (warp & Int32(3)) * Int32(tile_bytes)
                    )
                b_tile_base = g0_base + g_idx.to(Int64) * ng_stride_bytes + (g_tid * Int32(16)).to(Int64)
                b_group_smem_off = g_idx * Int32(group_slab_bytes) + g_tid * Int32(16)
            else:
                g_tid = tid
                b_tile_base = g0_base + (tid * Int32(16)).to(Int64)
                b_group_smem_off = tid * Int32(16)
                b_warp_off = warp * Int32(tile_bytes)
            b_hoisted_offs = None
        else:
            b_tile_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), group * Int32(nt), tile_words
            )
            b_k16_stride_bytes = Int32(b_k16_stride_val)
            b_stage_stride_bytes = Int64(k16_rows) * b_k16_stride_bytes.to(Int64)
            g_tid = tid
            b_group_smem_off = Int32(0)
            b_warp_off = warp * Int32(npw * tile_bytes)
            if cutlass.const_expr(use_uniform_b):
                k16_0 = tid // Int32(k16_chunks)
                col_ch_0 = tid - k16_0 * Int32(k16_chunks)
                b_off0 = k16_0 * b_k16_stride_bytes + col_ch_0 * Int32(16)
                b_hoisted_offs = None
            else:
                b_hoisted_offs = cute.make_rmem_tensor((b_passes,), Int32)
                for p in cutlass.range_constexpr(b_passes):
                    ch = tid + Int32(p * cta_threads)
                    if cutlass.const_expr((p + 1) * cta_threads <= b_total_chunks):
                        k16 = ch // Int32(k16_chunks)
                        col_ch = ch - k16 * Int32(k16_chunks)
                        b_hoisted_offs[p] = k16 * b_k16_stride_bytes + col_ch * Int32(16)
                    else:
                        pass_rem = b_total_chunks - p * cta_threads
                        if tid < Int32(pass_rem):
                            k16 = ch // Int32(k16_chunks)
                            col_ch = ch - k16 * Int32(k16_chunks)
                            b_hoisted_offs[p] = k16 * b_k16_stride_bytes + col_ch * Int32(16)
                        else:
                            b_hoisted_offs[p] = Int32(0)

        k_step_offset = Int32(0)
        if cutlass.const_expr(par_k_splits == 2):
            s_step_offset = sp_id * Int32(n_steps)
            k_step_offset = s_step_offset * Int32(k_step)
            b_tile_base = b_tile_base + s_step_offset.to(Int64) * b_stage_stride_bytes

        consts = a8s_lane_consts(lane, kind)

        if cutlass.const_expr(eff_stages >= 2):
            if cutlass.const_expr(use_n64_group_slab):
                self._issue_coop_b_slab_n64(
                    Int32(0), g_tid, b_tile_base, b_group_smem_off,
                    b_off, b_slab_bytes, group_chunks, group_passes,
                    b_l2_policy, smem_base, grp_thr,
                )
            elif cutlass.const_expr(use_uniform_b):
                self._slot_issue_coop_b_slab_uniform(
                    Int32(0), tid, b_tile_base, b_off0, b_pass_stride,
                    b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                    b_l2_policy, smem_base,
                )
            else:
                self._issue_coop_b_slab(
                    Int32(0), tid, b_tile_base, b_hoisted_offs,
                    b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                    b_l2_policy, smem_base,
                )

        if cutlass.const_expr(self.static_units[tier] is None):
            unit = ld_global_nc_f32(g_base - Int64(4))
        else:
            unit = Float32(self.static_units[tier])
        if cutlass.const_expr(is_fc1):
            rs_idx = (
                (proj * gate_cnt + local) * Int32(self.intermediate_size) + col
                if cutlass.const_expr(self.is_gated)
                else local * Int32(self.intermediate_size) + col
            )
        else:
            rs_idx = local * Int32(self.hidden_size) + col
        fa = Float32(0.0)
        fb = Float32(0.0)
        fab = Float32(0.0)
        fbb = Float32(0.0)
        if cutlass.const_expr(par_k_splits == 2):
            if sp_id == Int32(0) and c == Int32(0):
                fa, fb = load_srow_pair(g_base, rs_idx)
                fab, fbb = load_srow_pair(g_base, rs_idx + Int32(16))
        elif cutlass.const_expr(npw == 2):
            if c == Int32(0):
                fa, fb = load_srow_pair(g_base, rs_idx)
                fab, fbb = load_srow_pair(g_base, rs_idx + Int32(16))
        else:
            fa, fb = load_srow_pair(g_base, rs_idx)

        asc_total_slots = eff_stages * k_step * 8
        if tid < Int32(asc_total_slots):
            if ld_shared_i32(hdr_base + Int32(32) + (tid & Int32(7)) * Int32(4)) == Int32(0):
                _st_shared_v2_u32(smem_base + Int32(asc_off) + tid * Int32(8), Uint32(0), Uint32(0))

        if first_tile != Int32(0):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(eff_stages >= 2):
            self._issue_coop_a_slab(
                k_step_offset, Int32(0), tid, a_base, s_base, a_route, a_valid, sc_route, sc_valid,
                k, nkb, smem_base, a_off, asc_off, 0, k_step,
            )
            cute.arch.cp_async_commit_group()

            pre = eff_stages - 1
            for s in cutlass.range_constexpr(1, pre):
                if cutlass.const_expr(use_n64_group_slab):
                    self._issue_coop_b_slab_n64(
                        Int32(s), g_tid, b_tile_base + Int64(s) * b_stage_stride_bytes, b_group_smem_off,
                        b_off, b_slab_bytes, group_chunks, group_passes,
                        b_l2_policy, smem_base, grp_thr,
                    )
                elif cutlass.const_expr(use_uniform_b):
                    self._slot_issue_coop_b_slab_uniform(
                        Int32(s), tid, b_tile_base + Int64(s) * b_stage_stride_bytes, b_off0, b_pass_stride,
                        b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                        b_l2_policy, smem_base,
                    )
                else:
                    self._issue_coop_b_slab(
                        Int32(s), tid, b_tile_base + Int64(s) * b_stage_stride_bytes, b_hoisted_offs,
                        b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                        b_l2_policy, smem_base,
                    )
                self._issue_coop_a_slab(
                    Int32(s * k_step) + k_step_offset, Int32(s), tid, a_base, s_base,
                    a_route, a_valid, sc_route, sc_valid,
                    k, nkb, smem_base, a_off, asc_off, 0, k_step,
                )
                cute.arch.cp_async_commit_group()

        if cutlass.const_expr(par_k_splits == 2):
            if sp_id == Int32(0) and c == Int32(0):
                st_shared_v4_u32(
                    smem_base + Int32(srow_off) + (warp * Int32(8) + g) * Int32(16),
                    _f32_bits(_mul_rn_f32(fa, unit)),
                    _f32_bits(_mul_rn_f32(fb, unit)),
                    _f32_bits(_mul_rn_f32(fab, unit)),
                    _f32_bits(_mul_rn_f32(fbb, unit)),
                )
        elif cutlass.const_expr(npw == 2):
            if c == Int32(0):
                st_shared_v4_u32(
                    smem_base + Int32(srow_off) + (warp * Int32(8) + g) * Int32(16),
                    _f32_bits(_mul_rn_f32(fa, unit)),
                    _f32_bits(_mul_rn_f32(fb, unit)),
                    _f32_bits(_mul_rn_f32(fab, unit)),
                    _f32_bits(_mul_rn_f32(fbb, unit)),
                )

        a_lane_off = g * Int32(A8R_STAGE_STRIDE) + c * Int32(32)
        grand_a0 = Float32(0.0)
        grand_a1 = Float32(0.0)
        grand_a2 = Float32(0.0)
        grand_a3 = Float32(0.0)
        grand_b0 = Float32(0.0)
        grand_b1 = Float32(0.0)
        grand_b2 = Float32(0.0)
        grand_b3 = Float32(0.0)

        steps_per_split = 8 // k_step
        if cutlass.const_expr(par_k_splits == 2):
            hi_a0 = Float32(0.0)
            hi_a1 = Float32(0.0)
            hi_a2 = Float32(0.0)
            hi_a3 = Float32(0.0)
            hi_b0 = Float32(0.0)
            hi_b1 = Float32(0.0)
            hi_b2 = Float32(0.0)
            hi_b3 = Float32(0.0)
            for sp_local in cutlass.range(half_splits, unroll=1):
                split_a0 = Float32(0.0)
                split_a1 = Float32(0.0)
                split_a2 = Float32(0.0)
                split_a3 = Float32(0.0)
                split_b0 = Float32(0.0)
                split_b1 = Float32(0.0)
                split_b2 = Float32(0.0)
                split_b3 = Float32(0.0)
                s_base_idx = sp_local * Int32(steps_per_split)
                for s_in in cutlass.range(steps_per_split, unroll=1):
                    s_idx = s_base_idx + s_in
                    cs = (s_idx & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages == 2) else Int32(0)
                    ns = ((s_idx + Int32(1)) & Int32(1)) if cutlass.const_expr(eff_stages == 2) else Int32(0)
                    split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._slot_coop_step_body(
                        s_idx, cs, ns,
                        split_a0, split_a1, split_a2, split_a3,
                        split_b0, split_b1, split_b2, split_b3,
                        eff_stages, n_steps, k_step, npw, nkb, k, kind, tile_words, factored_q, centre2,
                        a_off, asc_off, b_off, b_slab_bytes, b_row_stride, use_n64_group_slab,
                        use_uniform_b, b_pass_stride, b_total_chunks, b_passes, cta_threads,
                        group_chunks, group_passes, grp_thr,
                        smem_base, b_tile_base, b_stage_stride_bytes, b_hoisted_offs, b_off0,
                        g_tid, b_group_smem_off, b_warp_off, b_l2_policy,
                        a_base, s_base, a_route, a_valid, sc_route, sc_valid, a_lane_off, consts, tid, lane, c,
                        k_step_offset, use_named_bar, bar_id,
                    )
                if cutlass.const_expr(half_splits == 1):
                    if sp_id == Int32(0):
                        grand_a0 = add_rn_f32(Float32(0.0), split_a0)
                        grand_a1 = add_rn_f32(Float32(0.0), split_a1)
                        grand_a2 = add_rn_f32(Float32(0.0), split_a2)
                        grand_a3 = add_rn_f32(Float32(0.0), split_a3)
                        grand_b0 = add_rn_f32(Float32(0.0), split_b0)
                        grand_b1 = add_rn_f32(Float32(0.0), split_b1)
                        grand_b2 = add_rn_f32(Float32(0.0), split_b2)
                        grand_b3 = add_rn_f32(Float32(0.0), split_b3)
                    else:
                        grand_a0, grand_a1, grand_a2, grand_a3 = split_a0, split_a1, split_a2, split_a3
                        grand_b0, grand_b1, grand_b2, grand_b3 = split_b0, split_b1, split_b2, split_b3
                else:
                    if sp_id == Int32(0):
                        grand_a0 = add_rn_f32(grand_a0, split_a0)
                        grand_a1 = add_rn_f32(grand_a1, split_a1)
                        grand_a2 = add_rn_f32(grand_a2, split_a2)
                        grand_a3 = add_rn_f32(grand_a3, split_a3)
                        grand_b0 = add_rn_f32(grand_b0, split_b0)
                        grand_b1 = add_rn_f32(grand_b1, split_b1)
                        grand_b2 = add_rn_f32(grand_b2, split_b2)
                        grand_b3 = add_rn_f32(grand_b3, split_b3)
                    else:
                        if sp_local == Int32(0):
                            grand_a0, grand_a1, grand_a2, grand_a3 = split_a0, split_a1, split_a2, split_a3
                            grand_b0, grand_b1, grand_b2, grand_b3 = split_b0, split_b1, split_b2, split_b3
                        else:
                            hi_a0, hi_a1, hi_a2, hi_a3 = split_a0, split_a1, split_a2, split_a3
                            hi_b0, hi_b1, hi_b2, hi_b3 = split_b0, split_b1, split_b2, split_b3
            out_fp32[0], out_fp32[1], out_fp32[2], out_fp32[3] = grand_a0, grand_a1, grand_a2, grand_a3
            out_fp32[4], out_fp32[5], out_fp32[6], out_fp32[7] = grand_b0, grand_b1, grand_b2, grand_b3
            if cutlass.const_expr(splits == 4):
                out_fp32_hi[0], out_fp32_hi[1], out_fp32_hi[2], out_fp32_hi[3] = hi_a0, hi_a1, hi_a2, hi_a3
                out_fp32_hi[4], out_fp32_hi[5], out_fp32_hi[6], out_fp32_hi[7] = hi_b0, hi_b1, hi_b2, hi_b3
            if sp_id == Int32(0):
                sa0, sb0, sa1, sb1 = ld_shared_v4_u32(
                    smem_base + Int32(srow_off) + (warp * Int32(8) + g) * Int32(16)
                )
                out_srow[0], out_srow[1], out_srow[2], out_srow[3] = sa0, sb0, sa1, sb1
        elif cutlass.const_expr(splits == 1):
            split_a0 = Float32(0.0)
            split_a1 = Float32(0.0)
            split_a2 = Float32(0.0)
            split_a3 = Float32(0.0)
            split_b0 = Float32(0.0)
            split_b1 = Float32(0.0)
            split_b2 = Float32(0.0)
            split_b3 = Float32(0.0)
            cur_stage = Int32(0)
            next_stage = Int32(eff_stages - 1)
            for s_idx in cutlass.range(n_steps, unroll=1):
                cs = (s_idx & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else cur_stage
                ns = ((s_idx + Int32(eff_stages - 1)) & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else next_stage
                split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._slot_coop_step_body(
                    s_idx, cs, ns,
                    split_a0, split_a1, split_a2, split_a3,
                    split_b0, split_b1, split_b2, split_b3,
                    eff_stages, n_steps, k_step, npw, nkb, k, kind, tile_words, factored_q, centre2,
                    a_off, asc_off, b_off, b_slab_bytes, b_row_stride, use_n64_group_slab,
                    use_uniform_b, b_pass_stride, b_total_chunks, b_passes, cta_threads,
                    group_chunks, group_passes, grp_thr,
                    smem_base, b_tile_base, b_stage_stride_bytes, b_hoisted_offs, b_off0,
                    g_tid, b_group_smem_off, b_warp_off, b_l2_policy,
                    a_base, s_base, a_route, a_valid, sc_route, sc_valid, a_lane_off, consts, tid, lane, c,
                )
                if cutlass.const_expr(eff_stages not in (2, 4)):
                    cur_stage = cutlass.select_(cur_stage + Int32(1) < Int32(eff_stages), cur_stage + Int32(1), Int32(0))
                    next_stage = cutlass.select_(next_stage + Int32(1) < Int32(eff_stages), next_stage + Int32(1), Int32(0))
            grand_a0 = add_rn_f32(Float32(0.0), split_a0)
            grand_a1 = add_rn_f32(Float32(0.0), split_a1)
            grand_a2 = add_rn_f32(Float32(0.0), split_a2)
            grand_a3 = add_rn_f32(Float32(0.0), split_a3)
            if cutlass.const_expr(npw == 2):
                grand_b0 = add_rn_f32(Float32(0.0), split_b0)
                grand_b1 = add_rn_f32(Float32(0.0), split_b1)
                grand_b2 = add_rn_f32(Float32(0.0), split_b2)
                grand_b3 = add_rn_f32(Float32(0.0), split_b3)
        elif cutlass.const_expr(nkb % 8 == 0):
            cur_stage = Int32(0)
            next_stage = Int32(eff_stages - 1)
            for sp in cutlass.range(splits, unroll=1):
                split_a0 = Float32(0.0)
                split_a1 = Float32(0.0)
                split_a2 = Float32(0.0)
                split_a3 = Float32(0.0)
                split_b0 = Float32(0.0)
                split_b1 = Float32(0.0)
                split_b2 = Float32(0.0)
                split_b3 = Float32(0.0)
                s_base_idx = sp * Int32(steps_per_split)
                for s_in in cutlass.range(steps_per_split, unroll=1):
                    s_idx = s_base_idx + s_in
                    cs = (s_idx & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else cur_stage
                    ns = ((s_idx + Int32(eff_stages - 1)) & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else next_stage
                    split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._slot_coop_step_body(
                        s_idx, cs, ns,
                        split_a0, split_a1, split_a2, split_a3,
                        split_b0, split_b1, split_b2, split_b3,
                        eff_stages, n_steps, k_step, npw, nkb, k, kind, tile_words, factored_q, centre2,
                        a_off, asc_off, b_off, b_slab_bytes, b_row_stride, use_n64_group_slab,
                        use_uniform_b, b_pass_stride, b_total_chunks, b_passes, cta_threads,
                        group_chunks, group_passes, grp_thr,
                        smem_base, b_tile_base, b_stage_stride_bytes, b_hoisted_offs, b_off0,
                        g_tid, b_group_smem_off, b_warp_off, b_l2_policy,
                        a_base, s_base, a_route, a_valid, sc_route, sc_valid, a_lane_off, consts, tid, lane, c,
                    )
                    if cutlass.const_expr(eff_stages not in (2, 4)):
                        cur_stage = cutlass.select_(cur_stage + Int32(1) < Int32(eff_stages), cur_stage + Int32(1), Int32(0))
                        next_stage = cutlass.select_(next_stage + Int32(1) < Int32(eff_stages), next_stage + Int32(1), Int32(0))
                grand_a0 = add_rn_f32(grand_a0, split_a0)
                grand_a1 = add_rn_f32(grand_a1, split_a1)
                grand_a2 = add_rn_f32(grand_a2, split_a2)
                grand_a3 = add_rn_f32(grand_a3, split_a3)
                if cutlass.const_expr(npw == 2):
                    grand_b0 = add_rn_f32(grand_b0, split_b0)
                    grand_b1 = add_rn_f32(grand_b1, split_b1)
                    grand_b2 = add_rn_f32(grand_b2, split_b2)
                    grand_b3 = add_rn_f32(grand_b3, split_b3)
        else:
            split_a0 = Float32(0.0)
            split_a1 = Float32(0.0)
            split_a2 = Float32(0.0)
            split_a3 = Float32(0.0)
            split_b0 = Float32(0.0)
            split_b1 = Float32(0.0)
            split_b2 = Float32(0.0)
            split_b3 = Float32(0.0)
            cur_stage = Int32(0)
            next_stage = Int32(eff_stages - 1)
            for s_idx in cutlass.range(n_steps, unroll=1):
                cs = (s_idx & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else cur_stage
                ns = ((s_idx + Int32(eff_stages - 1)) & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else next_stage
                split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._slot_coop_step_body(
                    s_idx, cs, ns,
                    split_a0, split_a1, split_a2, split_a3,
                    split_b0, split_b1, split_b2, split_b3,
                    eff_stages, n_steps, k_step, npw, nkb, k, kind, tile_words, factored_q, centre2,
                    a_off, asc_off, b_off, b_slab_bytes, b_row_stride, use_n64_group_slab,
                    use_uniform_b, b_pass_stride, b_total_chunks, b_passes, cta_threads,
                    group_chunks, group_passes, grp_thr,
                    smem_base, b_tile_base, b_stage_stride_bytes, b_hoisted_offs, b_off0,
                    g_tid, b_group_smem_off, b_warp_off, b_l2_policy,
                    a_base, s_base, a_route, a_valid, sc_route, sc_valid, a_lane_off, consts, tid, lane, c,
                )
                if (s_idx & Int32(steps_per_split - 1)) == Int32(steps_per_split - 1) or s_idx == Int32(n_steps - 1):
                    grand_a0 = add_rn_f32(grand_a0, split_a0)
                    grand_a1 = add_rn_f32(grand_a1, split_a1)
                    grand_a2 = add_rn_f32(grand_a2, split_a2)
                    grand_a3 = add_rn_f32(grand_a3, split_a3)
                    split_a0 = Float32(0.0)
                    split_a1 = Float32(0.0)
                    split_a2 = Float32(0.0)
                    split_a3 = Float32(0.0)
                    if cutlass.const_expr(npw == 2):
                        grand_b0 = add_rn_f32(grand_b0, split_b0)
                        grand_b1 = add_rn_f32(grand_b1, split_b1)
                        grand_b2 = add_rn_f32(grand_b2, split_b2)
                        grand_b3 = add_rn_f32(grand_b3, split_b3)
                        split_b0 = Float32(0.0)
                        split_b1 = Float32(0.0)
                        split_b2 = Float32(0.0)
                        split_b3 = Float32(0.0)
                if cutlass.const_expr(eff_stages not in (2, 4)):
                    cur_stage = cutlass.select_(cur_stage + Int32(1) < Int32(eff_stages), cur_stage + Int32(1), Int32(0))
                    next_stage = cutlass.select_(next_stage + Int32(1) < Int32(eff_stages), next_stage + Int32(1), Int32(0))

        if cutlass.const_expr(par_k_splits == 1):
            if cutlass.const_expr(out_f16 is not None):
                if cutlass.const_expr(npw == 2):
                    sa0, sb0, sa1, sb1 = ld_shared_v4_u32(smem_base + Int32(srow_off) + (warp * Int32(8) + g) * Int32(16))
                    fa_ua, fb_ua = u32_as_f32(sa0), u32_as_f32(sb0)
                    fa_ub, fb_ub = u32_as_f32(sa1), u32_as_f32(sb1)
                    out_f16[0] = pack_f32x2_to_f16x2(_mul_rn_f32(grand_a0, fa_ua), _mul_rn_f32(grand_a2, fb_ua))
                    out_f16[1] = pack_f32x2_to_f16x2(_mul_rn_f32(grand_a1, fa_ua), _mul_rn_f32(grand_a3, fb_ua))
                    out_f16[2] = pack_f32x2_to_f16x2(_mul_rn_f32(grand_b0, fa_ub), _mul_rn_f32(grand_b2, fb_ub))
                    out_f16[3] = pack_f32x2_to_f16x2(_mul_rn_f32(grand_b1, fa_ub), _mul_rn_f32(grand_b3, fb_ub))
                else:
                    fa_u = _mul_rn_f32(fa, unit)
                    fb_u = _mul_rn_f32(fb, unit)
                    out_f16[0] = pack_f32x2_to_f16x2(_mul_rn_f32(grand_a0, fa_u), _mul_rn_f32(grand_a2, fb_u))
                    out_f16[1] = pack_f32x2_to_f16x2(_mul_rn_f32(grand_a1, fa_u), _mul_rn_f32(grand_a3, fb_u))
            else:
                v0 = ld_shared_i32(hdr_base + Int32(32) + (c * Int32(2)) * Int32(4))
                v1 = ld_shared_i32(hdr_base + Int32(32) + (c * Int32(2) + Int32(1)) * Int32(4))
                if cutlass.const_expr(npw == 2):
                    sa0, sb0, sa1, sb1 = ld_shared_v4_u32(smem_base + Int32(srow_off) + (warp * Int32(8) + g) * Int32(16))
                    fa_ua, fb_ua = u32_as_f32(sa0), u32_as_f32(sb0)
                    fa_ub, fb_ub = u32_as_f32(sa1), u32_as_f32(sb1)
                    if v0 != Int32(0):
                        r0 = ld_shared_i32(hdr_base + (c * Int32(2)) * Int32(4))
                        o0 = out_base + (Int64(r0) * Int64(cols) + Int64(out_col)) * Int64(2)
                        st_global_u32(o0, pack_f32x2_to_f16x2(_mul_rn_f32(grand_a0, fa_ua), _mul_rn_f32(grand_a2, fb_ua)))
                        st_global_u32(
                            o0 + Int64(32),
                            pack_f32x2_to_f16x2(_mul_rn_f32(grand_b0, fa_ub), _mul_rn_f32(grand_b2, fb_ub)),
                        )
                    if v1 != Int32(0):
                        r1 = ld_shared_i32(hdr_base + (c * Int32(2) + Int32(1)) * Int32(4))
                        o1 = out_base + (Int64(r1) * Int64(cols) + Int64(out_col)) * Int64(2)
                        st_global_u32(o1, pack_f32x2_to_f16x2(_mul_rn_f32(grand_a1, fa_ua), _mul_rn_f32(grand_a3, fb_ua)))
                        st_global_u32(
                            o1 + Int64(32),
                            pack_f32x2_to_f16x2(_mul_rn_f32(grand_b1, fa_ub), _mul_rn_f32(grand_b3, fb_ub)),
                        )
                else:
                    fa_u = _mul_rn_f32(fa, unit)
                    fb_u = _mul_rn_f32(fb, unit)
                    if v0 != Int32(0):
                        r0 = ld_shared_i32(hdr_base + (c * Int32(2)) * Int32(4))
                        st_global_u32(
                            out_base + (Int64(r0) * Int64(cols) + Int64(out_col)) * Int64(2),
                            pack_f32x2_to_f16x2(_mul_rn_f32(grand_a0, fa_u), _mul_rn_f32(grand_a2, fb_u)),
                        )
                    if v1 != Int32(0):
                        r1 = ld_shared_i32(hdr_base + (c * Int32(2) + Int32(1)) * Int32(4))
                        st_global_u32(
                            out_base + (Int64(r1) * Int64(cols) + Int64(out_col)) * Int64(2),
                            pack_f32x2_to_f16x2(_mul_rn_f32(grand_a1, fa_u), _mul_rn_f32(grand_a3, fb_u)),
                        )

    @cute.jit
    def _slot_split_k128_compute(
        self,
        slot: Int32,
        kb: Int32,
        b_idx: Int32,
        a_row: Int64,
        s_row0: Int64,
        s_row1: Int64,
        total: cute.Tensor,
        smem_lane: Int32,
        j: Int32,
        split: Int32,
        sub: Int32,
        splits: cutlass.Constexpr[int],
        b_sub: cutlass.Constexpr[int],
        bps: cutlass.Constexpr[int],
        rem: cutlass.Constexpr[int],
        nkb: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        tile_words: cutlass.Constexpr[int],
        factored_q: cutlass.Constexpr[bool],
        centre2: cutlass.Constexpr[int],
        consts,
        lane: Int32,
    ):
        """Pipelined low-IMAD split-K K128 step."""
        if kb < Int32(nkb):
            a_blk = a_row + Int64(kb) * Int64(128)
            imma = _imma_of(kind)
            init_acc = Uint32(0) if cutlass.const_expr(factored_q) else Uint32(A8_MAGIC_BITS)
            t_stride = 4 * tile_words
            x0, x1, x2, x3 = _ld_dep_v4(a_blk)
            x4, x5, x6, x7 = _ld_dep_v4(a_blk + Int64(16))
            s0_bits = Uint32(0)
            sum_a0 = Uint32(0)
            s1_bits = Uint32(0)
            sum_a1 = Uint32(0)
            if cutlass.const_expr(b_sub == 1):
                s0_bits, sum_a0 = _ld_dep_v2_u32(s_row0 + Int64(kb) * Int64(8))
                s1_bits, sum_a1 = _ld_dep_v2_u32(s_row1 + Int64(kb) * Int64(8))
            else:
                if sub == Int32(0):
                    s0_bits, sum_a0 = _ld_dep_v2_u32(s_row0 + Int64(kb) * Int64(8))
                    s1_bits, sum_a1 = _ld_dep_v2_u32(s_row1 + Int64(kb) * Int64(8))
            r0 = a8s_load_tile(slot, lane, consts, kind)
            r1 = a8s_load_tile(slot + Int32(t_stride), lane, consts, kind)
            w0_0, w0_1 = a8s_decode_tile(r0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(r1, lane, consts, kind)
            r0 = a8s_load_tile(slot + Int32(2 * t_stride), lane, consts, kind)
            r1 = a8s_load_tile(slot + Int32(3 * t_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma(
                init_acc, init_acc, init_acc, init_acc, w0_0, w0_1, w1_0, w1_1, x0, x1
            )
            w0_0, w0_1 = a8s_decode_tile(r0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(r1, lane, consts, kind)
            r0 = a8s_load_tile(slot + Int32(4 * t_stride), lane, consts, kind)
            r1 = a8s_load_tile(slot + Int32(5 * t_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma(
                acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x2, x3
            )
            w0_0, w0_1 = a8s_decode_tile(r0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(r1, lane, consts, kind)
            r0 = a8s_load_tile(slot + Int32(6 * t_stride), lane, consts, kind)
            r1 = a8s_load_tile(slot + Int32(7 * t_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma(
                acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x4, x5
            )
            w0_0, w0_1 = a8s_decode_tile(r0, lane, consts, kind)
            w1_0, w1_1 = a8s_decode_tile(r1, lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma(
                acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x6, x7
            )
            if cutlass.const_expr(b_sub == 1):
                self._rescale_loaded(
                    total, acc0, acc1, acc2, acc3, s0_bits, sum_a0, s1_bits, sum_a1, factored_q, centre2
                )
            else:
                if sub == Int32(0):
                    self._rescale_loaded(
                        total, acc0, acc1, acc2, acc3, s0_bits, sum_a0, s1_bits, sum_a1, factored_q, centre2
                    )
                else:
                    slot_idx = (j * Int32(splits) + split) * Int32(rem) + (sub - Int32(1)) * Int32(bps) + b_idx
                    st_shared_v4_u32(smem_lane + slot_idx * Int32(512), acc0, acc1, acc2, acc3)

    @cute.jit
    def _slot_split_tier_tile(
        self,
        tier: cutlass.Constexpr,
        is_fc1: cutlass.Constexpr,
        nt: cutlass.Constexpr,
        b_sub: cutlass.Constexpr,
        smem_base: Int32,
        w_base: Int64,
        g_base: Int64,
        a_base: Int64,
        s_base: Int64,
        out_base: Int64,
        proj: Int32,
        local: Int32,
        gate_cnt: Int32,
        group: Int32,
        route_lane: Int32,
        is_valid: Int32,
        b_l2_policy: Uint64,
        lane: Int32,
        warp: Int32,
    ):
        """Slot split-K tile using coalesced low-IMAD pipelined raw-q decoders."""
        kind = self.kinds[tier]
        tile_words = self.tile_words[tier]
        factored_q = _use_factored_q(kind)
        centre2 = _a8r_centre2(kind)
        k, nkb, splits, _, cols = self._gemm_geom(is_fc1)
        bps = 8 // b_sub
        stages, blk_bytes = self._split_ring(tier, is_fc1, nt, b_sub)
        rem = 8 - bps
        raw_bytes = nt * splits * rem * 512 if b_sub > 1 else 0
        tot_off = raw_bytes
        ring_off = tot_off + nt * (splits - 1) * 512
        g = lane >> Int32(2)
        c = lane & Int32(3)
        j = warp // Int32(splits * b_sub)
        wr = warp - j * Int32(splits * b_sub)
        split = wr // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else wr
        sub = wr - split * Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        n16 = group * Int32(nt) + j
        smem_lane = smem_base + lane * Int32(16)
        ring = smem_base + Int32(ring_off) + warp * Int32(stages * blk_bytes)
        consts = a8s_lane_consts(lane, kind)

        kb0 = split * Int32(8) + sub * Int32(bps)
        if cutlass.const_expr(self.fitq_n64_major):
            n16_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), n16, tile_words
            )
            for b in cutlass.range_constexpr(stages):
                self._stage_block_split_n64(
                    ring + Int32(b * blk_bytes), n16_base, kb0 + Int32(b), lane, nkb,
                    tile_words, b_l2_policy,
                )
        else:
            for b in cutlass.range_constexpr(stages):
                self._stage_block_split(
                    ring + Int32(b * blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                    kb0 + Int32(b), n16, lane, nkb, tile_words, b_l2_policy,
                )
        col = n16 * Int32(16) + g * Int32(2)
        fa = Float32(0.0)
        fb = Float32(0.0)
        unit = Float32(0.0) if cutlass.const_expr(self.static_units[tier] is None) else Float32(self.static_units[tier])
        if split == Int32(0) and sub == Int32(0):
            if cutlass.const_expr(is_fc1):
                rs_idx = (
                    (proj * gate_cnt + local) * Int32(self.intermediate_size) + col
                    if cutlass.const_expr(self.is_gated)
                    else local * Int32(self.intermediate_size) + col
                )
            else:
                rs_idx = local * Int32(self.hidden_size) + col
            fa, fb = load_srow_pair(g_base, rs_idx)
            if cutlass.const_expr(self.static_units[tier] is None):
                unit = ld_global_nc_f32(g_base - Int64(4))
        cute.arch.griddepcontrol_wait()
        row_b = cute.arch.shuffle_sync(route_lane, g)
        row_0 = cute.arch.shuffle_sync(route_lane, c * Int32(2))
        row_1 = cute.arch.shuffle_sync(route_lane, c * Int32(2) + Int32(1))
        a_row = a_base + Int64(row_b) * Int64(k) + Int64(c * Int32(32))
        s_row0 = s_base + Int64(row_0) * Int64(8 * nkb)
        s_row1 = s_base + Int64(row_1) * Int64(8 * nkb)
        total = cute.make_rmem_tensor((4,), Float32)
        total.fill(Float32(0.0))

        if cutlass.const_expr(bps <= A8R_STAGES):
            for b in cutlass.range_constexpr(bps):
                cute.arch.cp_async_wait_group(bps - 1 - b)
                cute.arch.sync_warp()
                self._slot_split_k128_compute(
                    ring + Int32(b * blk_bytes), kb0 + Int32(b), Int32(b),
                    a_row, s_row0, s_row1, total, smem_lane, j, split, sub,
                    splits, b_sub, bps, rem, nkb, kind, tile_words, factored_q, centre2, consts, lane,
                )
        elif cutlass.const_expr(bps <= 4):
            for b in cutlass.range_constexpr(bps):
                cute.arch.cp_async_wait_group(min(b + stages, bps) - b - 1)
                cute.arch.sync_warp()
                self._slot_split_k128_compute(
                    ring + Int32((b % stages) * blk_bytes), kb0 + Int32(b), Int32(b),
                    a_row, s_row0, s_row1, total, smem_lane, j, split, sub,
                    splits, b_sub, bps, rem, nkb, kind, tile_words, factored_q, centre2, consts, lane,
                )
                if cutlass.const_expr(b + stages < bps):
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.fitq_n64_major):
                        self._stage_block_split_n64(
                            ring + Int32((b % stages) * blk_bytes), n16_base, kb0 + Int32(b + stages),
                            lane, nkb, tile_words, b_l2_policy,
                        )
                    else:
                        self._stage_block_split(
                            ring + Int32((b % stages) * blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                            kb0 + Int32(b + stages), n16, lane, nkb, tile_words, b_l2_policy,
                        )
        else:
            cur_s = Int32(0)
            for b in cutlass.range(bps, unroll=1):
                cute.arch.cp_async_wait_group(stages - 1)
                cute.arch.sync_warp()
                self._slot_split_k128_compute(
                    ring + cur_s * Int32(blk_bytes), kb0 + b, b,
                    a_row, s_row0, s_row1, total, smem_lane, j, split, sub,
                    splits, b_sub, bps, rem, nkb, kind, tile_words, factored_q, centre2, consts, lane,
                )
                cute.arch.sync_warp()
                next_b = b + Int32(stages)
                if next_b < Int32(bps):
                    if cutlass.const_expr(self.fitq_n64_major):
                        self._stage_block_split_n64(
                            ring + cur_s * Int32(blk_bytes), n16_base, kb0 + next_b,
                            lane, nkb, tile_words, b_l2_policy,
                        )
                    else:
                        self._stage_block_split(
                            ring + cur_s * Int32(blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                            kb0 + next_b, n16, lane, nkb, tile_words, b_l2_policy,
                        )
                else:
                    cute.arch.cp_async_commit_group()
                cur_s = cutlass.select_(cur_s + Int32(1) < Int32(stages), cur_s + Int32(1), Int32(0))

        if cutlass.const_expr(b_sub > 1):
            sc_s0 = cute.make_rmem_tensor((rem,), Uint32)
            sc_a0 = cute.make_rmem_tensor((rem,), Uint32)
            sc_s1 = cute.make_rmem_tensor((rem,), Uint32)
            sc_a1 = cute.make_rmem_tensor((rem,), Uint32)
            if sub == Int32(0):
                for b_rem in cutlass.range_constexpr(rem):
                    kb_rem = split * Int32(8) + Int32(bps + b_rem)
                    if kb_rem < Int32(nkb):
                        s0_b, sa0 = _ld_dep_v2_u32(s_row0 + Int64(kb_rem) * Int64(8))
                        s1_b, sa1 = _ld_dep_v2_u32(s_row1 + Int64(kb_rem) * Int64(8))
                        sc_s0[b_rem] = s0_b
                        sc_a0[b_rem] = sa0
                        sc_s1[b_rem] = s1_b
                        sc_a1[b_rem] = sa1
            cute.arch.sync_threads()
            if sub == Int32(0):
                for b_rem in cutlass.range_constexpr(rem):
                    kb_rem = split * Int32(8) + Int32(bps + b_rem)
                    if kb_rem < Int32(nkb):
                        slot_idx = (j * Int32(splits) + split) * Int32(rem) + Int32(b_rem)
                        r0, r1, r2, r3 = ld_shared_v4_u32(smem_lane + slot_idx * Int32(512))
                        self._rescale_loaded(
                            total, r0, r1, r2, r3,
                            sc_s0[b_rem], sc_a0[b_rem], sc_s1[b_rem], sc_a1[b_rem],
                            factored_q, centre2,
                        )
        if cutlass.const_expr(splits > 1):
            if sub == Int32(0) and split > Int32(0):
                t_idx = j * Int32(splits - 1) + split - Int32(1)
                st_shared_v4_u32(
                    smem_lane + Int32(tot_off) + t_idx * Int32(512),
                    _f32_bits(total[0]), _f32_bits(total[1]), _f32_bits(total[2]), _f32_bits(total[3]),
                )
            cute.arch.sync_threads()
        if split == Int32(0) and sub == Int32(0):
            s0 = add_rn_f32(Float32(0.0), total[0])
            s1 = add_rn_f32(Float32(0.0), total[1])
            s2 = add_rn_f32(Float32(0.0), total[2])
            s3 = add_rn_f32(Float32(0.0), total[3])
            for sp in cutlass.range_constexpr(splits - 1):
                t_idx = j * Int32(splits - 1) + Int32(sp)
                p0, p1, p2, p3 = ld_shared_v4_u32(smem_lane + Int32(tot_off) + t_idx * Int32(512))
                s0 = add_rn_f32(s0, u32_as_f32(p0))
                s1 = add_rn_f32(s1, u32_as_f32(p1))
                s2 = add_rn_f32(s2, u32_as_f32(p2))
                s3 = add_rn_f32(s3, u32_as_f32(p3))
            fa_u = _mul_rn_f32(fa, unit)
            fb_u = _mul_rn_f32(fb, unit)
            out_col = col
            if cutlass.const_expr(is_fc1 and self.is_gated):
                out_col = proj * Int32(self.intermediate_size) + col
            v0 = cute.arch.shuffle_sync(is_valid, c * Int32(2))
            v1 = cute.arch.shuffle_sync(is_valid, c * Int32(2) + Int32(1))
            if v0 != Int32(0):
                st_global_u32(
                    out_base + (Int64(row_0) * Int64(cols) + Int64(out_col)) * Int64(2),
                    pack_f32x2_to_f16x2(_mul_rn_f32(s0, fa_u), _mul_rn_f32(s2, fb_u)),
                )
            if v1 != Int32(0):
                st_global_u32(
                    out_base + (Int64(row_1) * Int64(cols) + Int64(out_col)) * Int64(2),
                    pack_f32x2_to_f16x2(_mul_rn_f32(s1, fa_u), _mul_rn_f32(s3, fb_u)),
                )

    @cute.jit
    def _slot_rot_quant_k1_body(
        self,
        unit: Int32,
        eff_m: Int32,
        lane: Int32,
        x_input: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
    ):
        nblk = Int32(self.nkb_h)
        total_k1 = eff_m * Int32(self.top_k) * nblk
        if unit < total_k1:
            if cutlass.const_expr(self.sm121 and int(self.size_m) == 1 and self.par4_max_rows == 0):
                if unit + Int32(self.rot_tail_warps) >= total_k1:
                    cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0):
                tk_sh = self.top_k.bit_length() - 1
                tb = unit >> Int32(tk_sh)
                k = unit & Int32(self.top_k - 1)
            else:
                tb = unit // Int32(self.top_k)
                k = unit - tb * Int32(self.top_k)
            if cutlass.const_expr((self.nkb_h & (self.nkb_h - 1)) == 0):
                nb_sh = self.nkb_h.bit_length() - 1
                token = tb >> Int32(nb_sh)
                blk = tb & Int32(self.nkb_h - 1)
            else:
                token = tb // nblk
                blk = tb - token * nblk
            route = token * Int32(self.top_k) + k
            ex_lane0 = Int32(-1)
            if lane == Int32(0):
                ge = raw_topk_ids[route].to(Int32)
                if ge >= Int32(0) and ge < route_num_experts:
                    ce = global_to_combined[ge].to(Int32)
                    if ce >= Int32(0) and ce < total_experts:
                        ex_lane0 = ce
            expert = cute.arch.shuffle_sync(ex_lane0, Int32(0))
            if expert >= Int32(0):
                sg0 = _lane_bit_sign_f32(lane, Int32(1))
                sg1 = _lane_bit_sign_f32(lane, Int32(2))
                sg2 = _lane_bit_sign_f32(lane, Int32(4))
                sg3 = _lane_bit_sign_f32(lane, Int32(8))
                sg4 = _lane_bit_sign_f32(lane, Int32(16))
                col0 = blk * Int32(128) + lane * Int32(4)
                x_off = Int64(token) * Int64(self.hidden_size) + Int64(col0)
                s_off = Int64(expert) * Int64(self.hidden_size) + Int64(col0)
                xw0, xw1 = ld_global_nc_v2_u32(get_ptr_as_int64(x_input, x_off))
                xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                q_base = get_ptr_as_int64(rotation_gate, Int64(0))
                s_base = get_ptr_as_int64(rotation_up, Int64(0))
                row = Int64(route) * Int64(self.hidden_size) + Int64(blk * Int32(128) + _lane_block_word(lane))
                s_idx = (Int64(route) * Int64(self.nkb_h) + Int64(blk)) * Int64(8)
                if cutlass.const_expr(self.is_gated):
                    gw0, gw1 = ld_global_nc_v2_u32(get_ptr_as_int64(gate_suh, s_off))
                    uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                    gv0, gv1 = f16x2_to_f32x2(half2_mul(xh0, gw0))
                    gv2, gv3 = f16x2_to_f32x2(half2_mul(xh1, gw1))
                    uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                    uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                    gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = self.driver._had128_quad_pair_branchless(
                        gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                    )
                    g0, g1, g2, g3 = _fp16_round4(gh0, gh1, gh2, gh3)
                    u0, u1, u2, u3 = _fp16_round4(uh0, uh1, uh2, uh3)
                    wg, sgate, sum_g = _quant_block_quad(g0, g1, g2, g3)
                    wu, sup, sum_u = _quant_block_quad(u0, u1, u2, u3)
                    st_global_u32(q_base + Int64(self.layout["aq_gate"]) + row, wg)
                    st_global_u32(q_base + Int64(self.layout["aq_up"]) + row, wu)
                    if lane == Int32(0):
                        _st_global_v2_u32(s_base + Int64(self.layout["asc_gate"]) + s_idx, _f32_bits(sgate), sum_g)
                        _st_global_v2_u32(s_base + Int64(self.layout["asc_up"]) + s_idx, _f32_bits(sup), sum_u)
                else:
                    uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                    uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                    uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                    uh0, uh1, uh2, uh3 = self.driver._had128_quad_branchless(
                        uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                    )
                    u0, u1, u2, u3 = _fp16_round4(uh0, uh1, uh2, uh3)
                    wu, sup, sum_u = _quant_block_quad(u0, u1, u2, u3)
                    st_global_u32(q_base + Int64(self.layout["aq_up"]) + row, wu)
                    if lane == Int32(0):
                        _st_global_v2_u32(q_base + Int64(self.layout["asc_up"]) + s_idx, _f32_bits(sup), sum_u)

    @cute.kernel
    def slot_rot_quant_kernel(
        self,
        x_input: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
        active_m: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Hardware-scheduled 4-warp rot+quant with dynamic ``eff_m``-adaptive k4 ``x_input`` reuse (SM121)."""
        if cutlass.const_expr(not (self.sm121 and int(self.size_m) == 1 and self.par4_max_rows == 0)):
            cute.arch.griddepcontrol_launch_dependents()
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        tid = Int32(cute.arch.thread_idx()[0])
        cta = Int32(cute.arch.block_idx()[0])
        lane = tid & Int32(31)
        nblk = Int32(self.nkb_h)
        unit = cta * Int32(4) + (tid >> Int32(5))
        if cutlass.const_expr(self.k4_eligible):
            if eff_m >= Int32(self.k4_min_m):
                total_k4 = eff_m * Int32(self.k4_groups) * nblk
                if unit < total_k4:
                    if cutlass.const_expr((self.nkb_h & (self.nkb_h - 1)) == 0):
                        nb_sh = self.nkb_h.bit_length() - 1
                        tk_grp = unit >> Int32(nb_sh)
                        blk = unit & Int32(self.nkb_h - 1)
                    else:
                        tk_grp = unit // nblk
                        blk = unit - tk_grp * nblk
                    if cutlass.const_expr((self.k4_groups & (self.k4_groups - 1)) == 0):
                        kg_sh = self.k4_groups.bit_length() - 1
                        token = tk_grp >> Int32(kg_sh)
                        k0 = (tk_grp & Int32(self.k4_groups - 1)) * Int32(4)
                    else:
                        token = tk_grp // Int32(self.k4_groups)
                        k0 = (tk_grp - token * Int32(self.k4_groups)) * Int32(4)
                    route0 = token * Int32(self.top_k) + k0
                    ex_lane = Int32(-1)
                    if lane < Int32(4):
                        ge = raw_topk_ids[route0 + lane].to(Int32)
                        if ge >= Int32(0) and ge < route_num_experts:
                            ce = global_to_combined[ge].to(Int32)
                            if ce >= Int32(0) and ce < total_experts:
                                ex_lane = ce
                    col0 = blk * Int32(128) + lane * Int32(4)
                    x_off = Int64(token) * Int64(self.hidden_size) + Int64(col0)
                    xw0, xw1 = ld_global_nc_v2_u32(get_ptr_as_int64(x_input, x_off))
                    xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                    xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                    sg0 = _lane_bit_sign_f32(lane, Int32(1))
                    sg1 = _lane_bit_sign_f32(lane, Int32(2))
                    sg2 = _lane_bit_sign_f32(lane, Int32(4))
                    sg3 = _lane_bit_sign_f32(lane, Int32(8))
                    sg4 = _lane_bit_sign_f32(lane, Int32(16))
                    q_base = get_ptr_as_int64(rotation_gate, Int64(0))
                    s_base = get_ptr_as_int64(rotation_up, Int64(0))
                    blk_word_off = Int64(blk * Int32(128) + _lane_block_word(lane))
                    for kk in cutlass.range_constexpr(4):
                        expert = cute.arch.shuffle_sync(ex_lane, Int32(kk))
                        if expert >= Int32(0):
                            route = route0 + Int32(kk)
                            s_off = Int64(expert) * Int64(self.hidden_size) + Int64(col0)
                            row = Int64(route) * Int64(self.hidden_size) + blk_word_off
                            s_idx = (Int64(route) * Int64(self.nkb_h) + Int64(blk)) * Int64(8)
                            if cutlass.const_expr(self.is_gated):
                                gw0, gw1 = ld_global_nc_v2_u32(get_ptr_as_int64(gate_suh, s_off))
                                uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                                gv0, gv1 = f16x2_to_f32x2(half2_mul(xh0, gw0))
                                gv2, gv3 = f16x2_to_f32x2(half2_mul(xh1, gw1))
                                uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                                uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                                gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = self.driver._had128_quad_pair_branchless(
                                    gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                                )
                                g0, g1, g2, g3 = _fp16_round4(gh0, gh1, gh2, gh3)
                                u0, u1, u2, u3 = _fp16_round4(uh0, uh1, uh2, uh3)
                                wg, sgate, sum_g = _quant_block_quad(g0, g1, g2, g3)
                                wu, sup, sum_u = _quant_block_quad(u0, u1, u2, u3)
                                st_global_u32(q_base + Int64(self.layout["aq_gate"]) + row, wg)
                                st_global_u32(q_base + Int64(self.layout["aq_up"]) + row, wu)
                                if lane == Int32(0):
                                    _st_global_v2_u32(
                                        s_base + Int64(self.layout["asc_gate"]) + s_idx, _f32_bits(sgate), sum_g
                                    )
                                    _st_global_v2_u32(
                                        s_base + Int64(self.layout["asc_up"]) + s_idx, _f32_bits(sup), sum_u
                                    )
                            else:
                                uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                                uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                                uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                                uh0, uh1, uh2, uh3 = self.driver._had128_quad_branchless(
                                    uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                                )
                                u0, u1, u2, u3 = _fp16_round4(uh0, uh1, uh2, uh3)
                                wu, sup, sum_u = _quant_block_quad(u0, u1, u2, u3)
                                st_global_u32(q_base + Int64(self.layout["aq_up"]) + row, wu)
                                if lane == Int32(0):
                                    _st_global_v2_u32(
                                        q_base + Int64(self.layout["asc_up"]) + s_idx, _f32_bits(sup), sum_u
                                    )
            else:
                self._slot_rot_quant_k1_body(
                    unit, eff_m, lane, x_input, gate_suh, up_suh, raw_topk_ids,
                    global_to_combined, rotation_gate, rotation_up, route_num_experts, total_experts,
                )
        else:
            self._slot_rot_quant_k1_body(
                unit, eff_m, lane, x_input, gate_suh, up_suh, raw_topk_ids,
                global_to_combined, rotation_gate, rotation_up, route_num_experts, total_experts,
            )

    @cute.kernel
    def slot_act_quant_kernel(
        self,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        rotation_up: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
        active_m: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Hardware-scheduled act+quant fallback (2 or 4 warps/CTA; writes to ``self.asc_act_offset``)."""
        cute.arch.griddepcontrol_launch_dependents()
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        tid = Int32(cute.arch.thread_idx()[0])
        cta = Int32(cute.arch.block_idx()[0])
        lane = tid & Int32(31)
        act_w = 2
        unit = cta * Int32(act_w) + (tid >> Int32(5))
        nblk = Int32(self.nkb_i)
        if unit < eff_m * Int32(self.top_k) * nblk:
            if cutlass.const_expr((self.nkb_i & (self.nkb_i - 1)) == 0):
                nb_sh = self.nkb_i.bit_length() - 1
                route = unit >> Int32(nb_sh)
                blk = unit & Int32(self.nkb_i - 1)
            else:
                route = unit // nblk
                blk = unit - route * nblk
            ex_lane0 = Int32(-1)
            if lane == Int32(0):
                ge = raw_topk_ids[route].to(Int32)
                if ge >= Int32(0) and ge < route_num_experts:
                    ce = global_to_combined[ge].to(Int32)
                    if ce >= Int32(0) and ce < total_experts:
                        ex_lane0 = ce
            expert = cute.arch.shuffle_sync(ex_lane0, Int32(0))
            if expert >= Int32(0):
                isz = Int64(self.intermediate_size)
                col0 = blk * Int32(128) + lane * Int32(4)
                if cutlass.const_expr(self.is_gated):
                    s_off = Int64(expert) * Int64(3 * self.intermediate_size) + Int64(col0)
                    svg01, svg23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off))
                    svu01, svu23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz))
                    sd01, sd23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz + isz))
                    cute.arch.griddepcontrol_wait()
                    g_off = Int64(route) * Int64(2 * self.intermediate_size) + Int64(col0)
                    gp01, gp23 = _ld_global_cg_v2_u32(get_ptr_as_int64(fc1, g_off))
                    up01, up23 = _ld_global_cg_v2_u32(get_ptr_as_int64(fc1, g_off + isz))
                    o0, o1, o2, o3 = self._act_quad_gated(
                        gp01, gp23, up01, up23, svg01, svg23, svu01, svu23, sd01, sd23, lane
                    )
                else:
                    s_off = Int64(expert) * Int64(2 * self.intermediate_size) + Int64(col0)
                    svu01, svu23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off))
                    sd01, sd23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz))
                    cute.arch.griddepcontrol_wait()
                    u_off = Int64(route) * isz + Int64(col0)
                    up01, up23 = _ld_global_cg_v2_u32(get_ptr_as_int64(fc1, u_off))
                    o0, o1, o2, o3 = self._act_quad_ungated(up01, up23, svu01, svu23, sd01, sd23, lane)
                f0, f1, f2, f3 = _fp16_round4(o0, o1, o2, o3)
                word, s_blk, sum_a = _quant_block_quad(f0, f1, f2, f3)
                q_base = get_ptr_as_int64(activated, Int64(0)) + Int64(self.layout["aq_act"])
                st_global_u32(q_base + Int64(route) * isz + Int64(blk * Int32(128) + _lane_block_word(lane)), word)
                if lane == Int32(0):
                    s_buf = rotation_up if cutlass.const_expr(self.is_gated) else activated
                    s_base = get_ptr_as_int64(s_buf, Int64(0)) + Int64(self.asc_act_offset)
                    _st_global_v2_u32(
                        s_base + (Int64(route) * Int64(self.nkb_i) + Int64(blk)) * Int64(8),
                        _f32_bits(s_blk),
                        sum_a,
                    )

    # ------------------------------------------------------------------ slot select + dispatch
    @cute.jit
    def _slot_select(
        self,
        slot: Int32,
        proj: Int32,
        is_fc1: cutlass.Constexpr,
        s0_w: cute.Tensor, s0_g: cute.Tensor, s1_w: cute.Tensor, s1_g: cute.Tensor,
        s2_w: cute.Tensor, s2_g: cute.Tensor, s3_w: cute.Tensor, s3_g: cute.Tensor,
        code0: Int32, code1: Int32, code2: Int32, code3: Int32,
        s0_b0: Int32, s1_b0: Int32, s2_b0: Int32, s3_b0: Int32,
        s0_b1: Int32, s1_b1: Int32, s2_b1: Int32, s3_b1: Int32,
    ):
        """Uniform 4-way select of one slot's code, weight base, row-scale base, plane count (``b0``) and the
        projection's local-expert limit."""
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
        lim = b0
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.is_gated):
                if proj != Int32(0):
                    lim = b1
            else:
                lim = b1
        return w, g, code, b0, lim

    @cute.jit
    def _coop_dispatch(
        self,
        lo: cutlass.Constexpr[int],
        hi: cutlass.Constexpr[int],
        code: Int32,
        is_fc1: cutlass.Constexpr[bool],
        nt: cutlass.Constexpr[int],
        smem_base: Int32,
        w_base: Int64,
        g_base: Int64,
        a_base: Int64,
        s_base: Int64,
        out_base: Int64,
        proj: Int32,
        local: Int32,
        gate_cnt: Int32,
        group: Int32,
        a_route: Int32,
        a_valid: Int32,
        sc_route: Int32,
        sc_valid: Int32,
        b_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        first_tile: Int32,
        out_f16=None,
        par_k_splits: cutlass.Constexpr[int] = 1,
        use_named_bar: cutlass.Constexpr[bool] = False,
        bar_id: Int32 = Int32(0),
        hdr_smem: Int32 | None = None,
        srow_off: cutlass.Constexpr[int] = 128,
        sp_id: Int32 = Int32(0),
        out_fp32=None,
        out_fp32_hi=None,
        out_srow=None,
    ):
        """Balanced uniform-branch tree over ``dispatch_order[lo:hi]``; the default leaf traps."""
        if cutlass.const_expr(hi - lo == 1):
            if code == Int32(self.dispatch_order[lo][0]):
                self._slot_coop_tier_tile(
                    self.dispatch_order[lo][1], is_fc1, nt, _a8s_opaque_i32(smem_base), w_base, g_base, a_base,
                    s_base, out_base, proj, local, gate_cnt, group, a_route, a_valid, sc_route, sc_valid,
                    b_l2_policy, tid, warp, _a8s_opaque_i32(lane), first_tile, out_f16,
                    par_k_splits, use_named_bar, bar_id, hdr_smem, srow_off, sp_id,
                    out_fp32, out_fp32_hi, out_srow,
                )
            else:
                _a8s_trap()
        else:
            mid = (lo + hi) // 2
            if code < Int32(self.dispatch_order[mid][0]):
                self._coop_dispatch(
                    lo, mid, code, is_fc1, nt, smem_base, w_base, g_base, a_base, s_base, out_base, proj, local,
                    gate_cnt, group, a_route, a_valid, sc_route, sc_valid, b_l2_policy, tid, warp,
                    lane, first_tile, out_f16, par_k_splits, use_named_bar, bar_id, hdr_smem, srow_off, sp_id,
                    out_fp32, out_fp32_hi, out_srow,
                )
            else:
                self._coop_dispatch(
                    mid, hi, code, is_fc1, nt, smem_base, w_base, g_base, a_base, s_base, out_base, proj, local,
                    gate_cnt, group, a_route, a_valid, sc_route, sc_valid, b_l2_policy, tid, warp,
                    lane, first_tile, out_f16, par_k_splits, use_named_bar, bar_id, hdr_smem, srow_off, sp_id,
                    out_fp32, out_fp32_hi, out_srow,
                )

    @cute.jit
    def _split_dispatch(
        self,
        lo: cutlass.Constexpr[int],
        hi: cutlass.Constexpr[int],
        code: Int32,
        is_fc1: cutlass.Constexpr,
        nt: cutlass.Constexpr,
        b_sub: cutlass.Constexpr,
        smem_base: Int32,
        w_base: Int64,
        g_base: Int64,
        a_base: Int64,
        s_base: Int64,
        out_base: Int64,
        proj: Int32,
        local: Int32,
        gate_cnt: Int32,
        group: Int32,
        route_lane: Int32,
        is_valid: Int32,
        b_l2_policy: Uint64,
        lane: Int32,
        warp: Int32,
    ):
        """Balanced uniform-branch tree over ``dispatch_order[lo:hi]``; the default leaf traps."""
        if cutlass.const_expr(hi - lo == 1):
            if code == Int32(self.dispatch_order[lo][0]):
                self._slot_split_tier_tile(
                    self.dispatch_order[lo][1], is_fc1, nt, b_sub, _a8s_opaque_i32(smem_base), w_base, g_base,
                    a_base, s_base, out_base, proj, local, gate_cnt, group, route_lane, is_valid, b_l2_policy,
                    _a8s_opaque_i32(lane), warp,
                )
            else:
                _a8s_trap()
        else:
            mid = (lo + hi) // 2
            if code < Int32(self.dispatch_order[mid][0]):
                self._split_dispatch(
                    lo, mid, code, is_fc1, nt, b_sub, smem_base, w_base, g_base, a_base, s_base, out_base, proj,
                    local, gate_cnt, group, route_lane, is_valid, b_l2_policy, lane, warp,
                )
            else:
                self._split_dispatch(
                    mid, hi, code, is_fc1, nt, b_sub, smem_base, w_base, g_base, a_base, s_base, out_base, proj,
                    local, gate_cnt, group, route_lane, is_valid, b_l2_policy, lane, warp,
                )

    def _coop_grid_geom(self, is_fc1: bool, nt: int) -> tuple[int, int, bool, int]:
        n16_proj = self._gemm_geom(bool(is_fc1))[3]
        groups = n16_proj // int(nt)
        grid_x = (2 if (bool(is_fc1) and self.is_gated) else 1) * groups
        is_pow2 = (grid_x & (grid_x - 1)) == 0
        return groups, grid_x, is_pow2, grid_x.bit_length() - 1

    @cute.kernel
    def gemm_coop_fc1_fused_act_kernel(
        self,
        a_q: cute.Tensor,
        a_scale: cute.Tensor,
        s0_w: cute.Tensor, s0_g: cute.Tensor, s1_w: cute.Tensor, s1_g: cute.Tensor,
        s2_w: cute.Tensor, s2_g: cute.Tensor, s3_w: cute.Tensor, s3_g: cute.Tensor,
        activated: cute.Tensor,
        rotation_up: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
        code0: Int32, code1: Int32, code2: Int32, code3: Int32,
        s0_b0: Int32, s1_b0: Int32, s2_b0: Int32, s3_b0: Int32,
        s0_b1: Int32, s1_b1: Int32, s2_b1: Int32, s3_b1: Int32,
        active_m: Int32,
        nt: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Fused gated FC1 (Gate + Up) + H128 activation + INT8 quantisation for cooperative ``nt == 8``.

        One CTA computes one ``(group = H128 block, rb = 8-route block)`` across both Gate and Up via a
        single runtime projection loop sharing ONE balanced menu dispatch tree, overlays the 4.3 KiB
        bank-conflict-free ``gate + up`` staging onto dead ring SMEM (0 extra SMEM), and writes directly
        to ``activated[aq_act]`` and ``rotation_up[asc_act_offset]`` (non-overlapping, PDL-safe).
        Eliminates ``slot_act_quant_kernel``, FC1->act grid sync, and 100% of ``fc1`` DRAM traffic.
        """
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        tid = Int32(cute.arch.thread_idx()[0])
        group = Int32(cute.arch.block_idx()[0])
        rb = Int32(cute.arch.block_idx()[1])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        plan = self.route_plans[(True, int(nt), A8R_COOP_BSUB)]
        smem_bytes = plan.smem
        n_warps = plan.threads // 32
        npw = int(nt) // n_warps

        smem = _smem_allocator()
        storage = smem.allocate(self._smem_storage(smem_bytes // 4))
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())

        # Issue prologue loads in parallel (all 3 are in-bounds for rb < max_live_blocks <= max_m_blocks).
        blk_exp_base = get_ptr_as_int64(block_expert_ids, Int64(0))
        combined = _ld_dep_i32(blk_exp_base + Int64(rb) * Int64(4))
        r_pre = Int32(-1)
        if warp == Int32(0) and lane < Int32(8):
            r_pre = _ld_dep_i32(get_ptr_as_int64(packed_route_indices, Int64(rb) * Int64(8) + Int64(lane)))
        actual_blocks = _ld_dep_i32(get_ptr_as_int64(packed_route_count, Int64(0))) >> Int32(3)
        cute.arch.griddepcontrol_launch_dependents()
        if rb < actual_blocks:
            if combined >= Int32(0) and combined < total_experts:
                live_routes = eff_m * Int32(self.top_k)
                if warp == Int32(0):
                    desc_base = get_ptr_as_int64(descriptor_map, Int64(0))
                    dg = _ld_dep_i32(desc_base + Int64(combined) * Int64(4))
                    du = _ld_dep_i32(desc_base + (Int64(total_experts) + Int64(combined)) * Int64(4))
                    sg = dg >> Int32(self.descriptor_bits)
                    lg = dg & Int32((1 << self.descriptor_bits) - 1)
                    wg, gg, cg, gcg, limg = self._slot_select(
                        sg, Int32(0), True, s0_w, s0_g, s1_w, s1_g, s2_w, s2_g, s3_w, s3_g,
                        code0, code1, code2, code3, s0_b0, s1_b0, s2_b0, s3_b0, s0_b1, s1_b1, s2_b1, s3_b1,
                    )
                    su = du >> Int32(self.descriptor_bits)
                    lu = du & Int32((1 << self.descriptor_bits) - 1)
                    wu, gu, cu, gcu, limu = self._slot_select(
                        su, Int32(1), True, s0_w, s0_g, s1_w, s1_g, s2_w, s2_g, s3_w, s3_g,
                        code0, code1, code2, code3, s0_b0, s1_b0, s2_b0, s3_b0, s0_b1, s1_b1, s2_b1, s3_b1,
                    )
                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = r_pre
                    is_v = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
                    has_any = cute.arch.warp_redux_sync(is_v, "add")
                    first = cutlass.select_(is_v != Int32(0), lane, Int32(31))
                    for si in cutlass.range_constexpr(3):
                        other = cute.arch.shuffle_sync_bfly(first, offset=1 << si)
                        first = cutlass.select_(other < first, other, first)
                    first_route = cute.arch.shuffle_sync(r_lane, first)
                    safe_route = cutlass.select_(is_v != Int32(0), r_lane, first_route)
                    if lane < Int32(8):
                        st_shared_i32(smem_base + lane * Int32(4), safe_route)
                        st_shared_i32(smem_base + Int32(32) + lane * Int32(4), is_v)
                    if lane == Int32(0):
                        ok_g = (dg >= Int32(0)).to(Int32) & (sg < Int32(A8S_SLOTS)).to(Int32) & (lg < limg).to(Int32)
                        ok_u = (du >= Int32(0)).to(Int32) & (su < Int32(A8S_SLOTS)).to(Int32) & (lu < limu).to(Int32)
                        ok_both = ok_g & ok_u & (has_any != Int32(0)).to(Int32)
                        use_evict_first = Int32(1)
                        if ok_both != Int32(0):
                            if rb + Int32(1) < actual_blocks:
                                if _ld_dep_i32(blk_exp_base + Int64(rb + Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            if rb > Int32(0):
                                if _ld_dep_i32(blk_exp_base + Int64(rb - Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                        st_shared_v4_u32(
                            smem_base + Int32(64),
                            Uint32(ok_both | (use_evict_first << Int32(1))),
                            Uint32(cg), Uint32(gcg), Uint32(lg),
                        )
                        st_shared_v4_u32(
                            smem_base + Int32(80), Uint32(wg), Uint32(wg >> Int64(32)),
                            Uint32(gg), Uint32(gg >> Int64(32)),
                        )
                        st_shared_v4_u32(
                            smem_base + Int32(96), Uint32(combined), Uint32(cu), Uint32(gcu), Uint32(lu)
                        )
                        st_shared_v4_u32(
                            smem_base + Int32(112), Uint32(wu), Uint32(wu >> Int64(32)),
                            Uint32(gu), Uint32(gu >> Int64(32)),
                        )
                cute.arch.sync_threads()
                ok_ev = ld_shared_i32(smem_base + Int32(64))
                if (ok_ev & Int32(1)) != Int32(0):
                    n_out_regs = 4 if npw == 2 else 2
                    out_f16 = cute.make_rmem_tensor((n_out_regs,), Uint32)
                    gate_0 = Uint32(0)
                    gate_1 = Uint32(0)
                    gate_2 = Uint32(0)
                    gate_3 = Uint32(0)

                    proj = Int32(0)
                    while proj < Int32(2):
                        meta_off = cutlass.select_(proj == Int32(0), Int32(64), Int32(96))
                        _, code_u, gate_u, local_u = ld_shared_v4_u32(smem_base + meta_off)
                        w_lo, w_hi, g_lo, g_hi = ld_shared_v4_u32(smem_base + meta_off + Int32(16))
                        w_base = (w_hi.to(Int64) << Int64(32)) | w_lo.to(Int64)
                        g_base = (g_hi.to(Int64) << Int64(32)) | g_lo.to(Int64)
                        a_row = (tid >> Int32(3)) & Int32(7)
                        a_route = ld_shared_i32(smem_base + a_row * Int32(4))
                        a_valid = ld_shared_i32(smem_base + Int32(32) + a_row * Int32(4))
                        sc_route = Int32(0)
                        sc_valid = Int32(0)
                        if tid < Int32(16):
                            sc_row = tid & Int32(7)
                            sc_route = ld_shared_i32(smem_base + sc_row * Int32(4))
                            sc_valid = ld_shared_i32(smem_base + Int32(32) + sc_row * Int32(4))
                        ev_bit = ld_shared_i32(smem_base + Int32(64)) >> Int32(1)
                        b_l2_policy = cutlass.select_(
                            ev_bit != Int32(0), create_l2_evict_first_policy(), _create_l2_normal_policy()
                        )
                        a_base, s_base = self._a_bases(True, proj, a_q, a_scale)
                        self._coop_dispatch(
                            0, len(self.dispatch_order), Int32(code_u), True, nt, smem_base, w_base, g_base,
                            a_base, s_base, Int64(0), proj, Int32(local_u), Int32(gate_u), group,
                            a_route, a_valid, sc_route, sc_valid, b_l2_policy, tid, warp, lane,
                            (proj == Int32(0)).to(Int32), out_f16,
                        )
                        if proj == Int32(0):
                            gate_0 = out_f16[0]
                            gate_1 = out_f16[1]
                            if cutlass.const_expr(npw == 2):
                                gate_2 = out_f16[2]
                                gate_3 = out_f16[3]
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()
                        else:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()
                        proj += Int32(1)

                    comb_ep = ld_shared_i32(smem_base + Int32(96))
                    up_0 = out_f16[0]
                    up_1 = out_f16[1]
                    up_2 = out_f16[2] if cutlass.const_expr(npw == 2) else Uint32(0)
                    up_3 = out_f16[3] if cutlass.const_expr(npw == 2) else Uint32(0)
                    self._slot_coop_fused_act_epilogue(
                        npw, n_warps, smem_base, comb_ep, group, warp, lane,
                        gate_0, gate_1, gate_2, gate_3, up_0, up_1, up_2, up_3,
                        activated, rotation_up, intermediate_rotations,
                    )

    @cute.kernel
    def slot_par4_fc1_fused_act_kernel(
        self,
        a_q: cute.Tensor,
        a_scale: cute.Tensor,
        s0_w: cute.Tensor, s0_g: cute.Tensor, s1_w: cute.Tensor, s1_g: cute.Tensor,
        s2_w: cute.Tensor, s2_g: cute.Tensor, s3_w: cute.Tensor, s3_g: cute.Tensor,
        activated: cute.Tensor,
        rotation_up: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
        code0: Int32, code1: Int32, code2: Int32, code3: Int32,
        s0_b0: Int32, s1_b0: Int32, s2_b0: Int32, s3_b0: Int32,
        s0_b1: Int32, s1_b1: Int32, s2_b1: Int32, s3_b1: Int32,
        active_m: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """16-warp ``par4`` fused FC1 ((Gate || Up) x Split-K2) + 8-warp H128 act+quant for ``nt == 8``.

        4 disjoint 4-warp (128-thread, ``npw=2``) sub-groups execute Gate-K0, Gate-K1, Up-K0, Up-K1
        concurrently using named barriers ``bar.sync (sg+1), 128`` and sharing ONE balanced menu dispatch
        tree. Preserves bit-exact K1024 FP32 accumulation order ``((((0.0 + S0) + S1) + S2) + S3)`` for
        ``splits in (2, 4)``.
        """
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        tid = Int32(cute.arch.thread_idx()[0])
        group = Int32(cute.arch.block_idx()[0])
        rb = Int32(cute.arch.block_idx()[1])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        assert self.par4_fc1_plan is not None
        p4 = self.par4_fc1_plan

        smem = _smem_allocator()
        storage = smem.allocate(self._smem_storage(p4.smem // 4))
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())

        blk_exp_base = get_ptr_as_int64(block_expert_ids, Int64(0))
        combined = _ld_dep_i32(blk_exp_base + Int64(rb) * Int64(4))
        r_pre = Int32(-1)
        if warp == Int32(0) and lane < Int32(8):
            r_pre = _ld_dep_i32(get_ptr_as_int64(packed_route_indices, Int64(rb) * Int64(8) + Int64(lane)))
        actual_blocks = _ld_dep_i32(get_ptr_as_int64(packed_route_count, Int64(0))) >> Int32(3)
        cute.arch.griddepcontrol_launch_dependents()
        if rb < actual_blocks:
            if combined >= Int32(0) and combined < total_experts:
                live_routes = eff_m * Int32(self.top_k)
                if warp == Int32(0):
                    desc_base = get_ptr_as_int64(descriptor_map, Int64(0))
                    dg = _ld_dep_i32(desc_base + Int64(combined) * Int64(4))
                    du = _ld_dep_i32(desc_base + (Int64(total_experts) + Int64(combined)) * Int64(4))
                    sg_slot = dg >> Int32(self.descriptor_bits)
                    lg = dg & Int32((1 << self.descriptor_bits) - 1)
                    wg, gg, cg, gcg, limg = self._slot_select(
                        sg_slot, Int32(0), True, s0_w, s0_g, s1_w, s1_g, s2_w, s2_g, s3_w, s3_g,
                        code0, code1, code2, code3, s0_b0, s1_b0, s2_b0, s3_b0, s0_b1, s1_b1, s2_b1, s3_b1,
                    )
                    su_slot = du >> Int32(self.descriptor_bits)
                    lu = du & Int32((1 << self.descriptor_bits) - 1)
                    wu, gu, cu, gcu, limu = self._slot_select(
                        su_slot, Int32(1), True, s0_w, s0_g, s1_w, s1_g, s2_w, s2_g, s3_w, s3_g,
                        code0, code1, code2, code3, s0_b0, s1_b0, s2_b0, s3_b0, s0_b1, s1_b1, s2_b1, s3_b1,
                    )
                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = r_pre
                    is_v = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
                    has_any = cute.arch.warp_redux_sync(is_v, "add")
                    first = cutlass.select_(is_v != Int32(0), lane, Int32(31))
                    for si in cutlass.range_constexpr(3):
                        other = cute.arch.shuffle_sync_bfly(first, offset=1 << si)
                        first = cutlass.select_(other < first, other, first)
                    first_route = cute.arch.shuffle_sync(r_lane, first)
                    safe_route = cutlass.select_(is_v != Int32(0), r_lane, first_route)
                    if lane < Int32(8):
                        st_shared_i32(smem_base + lane * Int32(4), safe_route)
                        st_shared_i32(smem_base + Int32(32) + lane * Int32(4), is_v)
                    if lane == Int32(0):
                        ok_g = (dg >= Int32(0)).to(Int32) & (sg_slot < Int32(A8S_SLOTS)).to(Int32) & (lg < limg).to(Int32)
                        ok_u = (du >= Int32(0)).to(Int32) & (su_slot < Int32(A8S_SLOTS)).to(Int32) & (lu < limu).to(Int32)
                        ok_both = ok_g & ok_u & (has_any != Int32(0)).to(Int32)
                        use_evict_first = Int32(1)
                        if ok_both != Int32(0):
                            if rb + Int32(1) < actual_blocks:
                                if _ld_dep_i32(blk_exp_base + Int64(rb + Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            if rb > Int32(0):
                                if _ld_dep_i32(blk_exp_base + Int64(rb - Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                        st_shared_v4_u32(
                            smem_base + Int32(64),
                            Uint32(ok_both | (use_evict_first << Int32(1))),
                            Uint32(cg), Uint32(gcg), Uint32(lg),
                        )
                        st_shared_v4_u32(
                            smem_base + Int32(80), Uint32(wg), Uint32(wg >> Int64(32)),
                            Uint32(gg), Uint32(gg >> Int64(32)),
                        )
                        st_shared_v4_u32(
                            smem_base + Int32(96), Uint32(combined), Uint32(cu), Uint32(gcu), Uint32(lu)
                        )
                        st_shared_v4_u32(
                            smem_base + Int32(112), Uint32(wu), Uint32(wu >> Int64(32)),
                            Uint32(gu), Uint32(gu >> Int64(32)),
                        )
                cute.arch.sync_threads()
                ok_ev = ld_shared_i32(smem_base + Int32(64))
                if (ok_ev & Int32(1)) != Int32(0):
                    sg = warp >> Int32(2)
                    proj = sg >> Int32(1)
                    sp_id = sg & Int32(1)
                    sub_tid = tid & Int32(127)
                    sub_warp = warp & Int32(3)
                    bar_id = sg + Int32(1)
                    sub_smem = smem_base + Int32(128) + sg * Int32(p4.sub_stride)

                    meta_off = cutlass.select_(proj == Int32(0), Int32(64), Int32(96))
                    _, code_u, gate_u, local_u = ld_shared_v4_u32(smem_base + meta_off)
                    w_lo, w_hi, g_lo, g_hi = ld_shared_v4_u32(smem_base + meta_off + Int32(16))
                    w_base = (w_hi.to(Int64) << Int64(32)) | w_lo.to(Int64)
                    g_base = (g_hi.to(Int64) << Int64(32)) | g_lo.to(Int64)
                    a_row = (sub_tid >> Int32(3)) & Int32(7)
                    a_route = ld_shared_i32(smem_base + a_row * Int32(4))
                    a_valid = ld_shared_i32(smem_base + Int32(32) + a_row * Int32(4))
                    sc_route = Int32(0)
                    sc_valid = Int32(0)
                    if sub_tid < Int32(16):
                        sc_row = sub_tid & Int32(7)
                        sc_route = ld_shared_i32(smem_base + sc_row * Int32(4))
                        sc_valid = ld_shared_i32(smem_base + Int32(32) + sc_row * Int32(4))
                    b_l2_policy = cutlass.select_(
                        (ok_ev >> Int32(1)) != Int32(0), create_l2_evict_first_policy(), _create_l2_normal_policy()
                    )
                    a_base, s_base = self._a_bases(True, proj, a_q, a_scale)

                    out_fp32 = cute.make_rmem_tensor((8,), Float32)
                    out_fp32_hi = cute.make_rmem_tensor((8,), Float32) if cutlass.const_expr(self.fc1_splits == 4) else None
                    out_srow = cute.make_rmem_tensor((4,), Uint32)

                    self._coop_dispatch(
                        0, len(self.dispatch_order), Int32(code_u), True, 8, sub_smem, w_base, g_base,
                        a_base, s_base, Int64(0), proj, Int32(local_u), Int32(gate_u), group,
                        a_route, a_valid, sc_route, sc_valid, b_l2_policy, sub_tid, sub_warp, lane,
                        Int32(1), None, 2, True, bar_id, smem_base, 0, sp_id,
                        out_fp32, out_fp32_hi, out_srow,
                    )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    # 0-way bank-conflict-free merge buffer at smem_base + 4608 (disjoint from gate_sm/up_sm 128..4479).
                    merge_base = smem_base + Int32(4608)
                    m_lane = (proj * Int32(128) + sub_tid) * Int32(16)
                    if sp_id != Int32(0):
                        st_shared_v4_u32(
                            merge_base + m_lane,
                            _f32_bits(out_fp32[0]), _f32_bits(out_fp32[1]),
                            _f32_bits(out_fp32[2]), _f32_bits(out_fp32[3]),
                        )
                        st_shared_v4_u32(
                            merge_base + Int32(4096) + m_lane,
                            _f32_bits(out_fp32[4]), _f32_bits(out_fp32[5]),
                            _f32_bits(out_fp32[6]), _f32_bits(out_fp32[7]),
                        )
                        if cutlass.const_expr(self.fc1_splits == 4):
                            st_shared_v4_u32(
                                merge_base + Int32(8192) + m_lane,
                                _f32_bits(out_fp32_hi[0]), _f32_bits(out_fp32_hi[1]),
                                _f32_bits(out_fp32_hi[2]), _f32_bits(out_fp32_hi[3]),
                            )
                            st_shared_v4_u32(
                                merge_base + Int32(12288) + m_lane,
                                _f32_bits(out_fp32_hi[4]), _f32_bits(out_fp32_hi[5]),
                                _f32_bits(out_fp32_hi[6]), _f32_bits(out_fp32_hi[7]),
                            )
                    cute.arch.sync_threads()

                    if sp_id == Int32(0):
                        p0, p1, p2, p3 = ld_shared_v4_u32(merge_base + m_lane)
                        q0, q1, q2, q3 = ld_shared_v4_u32(merge_base + Int32(4096) + m_lane)
                        ga0 = add_rn_f32(out_fp32[0], u32_as_f32(p0))
                        ga1 = add_rn_f32(out_fp32[1], u32_as_f32(p1))
                        ga2 = add_rn_f32(out_fp32[2], u32_as_f32(p2))
                        ga3 = add_rn_f32(out_fp32[3], u32_as_f32(p3))
                        gb0 = add_rn_f32(out_fp32[4], u32_as_f32(q0))
                        gb1 = add_rn_f32(out_fp32[5], u32_as_f32(q1))
                        gb2 = add_rn_f32(out_fp32[6], u32_as_f32(q2))
                        gb3 = add_rn_f32(out_fp32[7], u32_as_f32(q3))
                        if cutlass.const_expr(self.fc1_splits == 4):
                            h0, h1, h2, h3 = ld_shared_v4_u32(merge_base + Int32(8192) + m_lane)
                            k0, k1, k2, k3 = ld_shared_v4_u32(merge_base + Int32(12288) + m_lane)
                            ga0 = add_rn_f32(ga0, u32_as_f32(h0))
                            ga1 = add_rn_f32(ga1, u32_as_f32(h1))
                            ga2 = add_rn_f32(ga2, u32_as_f32(h2))
                            ga3 = add_rn_f32(ga3, u32_as_f32(h3))
                            gb0 = add_rn_f32(gb0, u32_as_f32(k0))
                            gb1 = add_rn_f32(gb1, u32_as_f32(k1))
                            gb2 = add_rn_f32(gb2, u32_as_f32(k2))
                            gb3 = add_rn_f32(gb3, u32_as_f32(k3))
                        fa_ua, fb_ua = u32_as_f32(out_srow[0]), u32_as_f32(out_srow[1])
                        fa_ub, fb_ub = u32_as_f32(out_srow[2]), u32_as_f32(out_srow[3])
                        v0 = pack_f32x2_to_f16x2(_mul_rn_f32(ga0, fa_ua), _mul_rn_f32(ga2, fb_ua))
                        v1 = pack_f32x2_to_f16x2(_mul_rn_f32(ga1, fa_ua), _mul_rn_f32(ga3, fb_ua))
                        v2 = pack_f32x2_to_f16x2(_mul_rn_f32(gb0, fa_ub), _mul_rn_f32(gb2, fb_ub))
                        v3 = pack_f32x2_to_f16x2(_mul_rn_f32(gb1, fa_ub), _mul_rn_f32(gb3, fb_ub))
                        g_l = lane >> Int32(2)
                        c_l = lane & Int32(3)
                        dst_sm = smem_base + Int32(128) + proj * Int32(8 * 272)
                        col_b = sub_warp * Int32(64) + g_l * Int32(4)
                        r0_off = (c_l * Int32(2)) * Int32(272) + col_b
                        r1_off = (c_l * Int32(2) + Int32(1)) * Int32(272) + col_b
                        st_shared_i32(dst_sm + r0_off, Int32(v0))
                        st_shared_i32(dst_sm + r1_off, Int32(v1))
                        st_shared_i32(dst_sm + r0_off + Int32(32), Int32(v2))
                        st_shared_i32(dst_sm + r1_off + Int32(32), Int32(v3))
                    cute.arch.sync_threads()

                    # 8-warp parallel epilogue (1 row/warp); skip dead rows before loading intermediate_rotations.
                    if warp < Int32(8):
                        if ld_shared_i32(smem_base + Int32(32) + warp * Int32(4)) != Int32(0):
                            comb_ep = ld_shared_i32(smem_base + Int32(96))
                            route = ld_shared_i32(smem_base + warp * Int32(4))
                            isz = Int64(self.intermediate_size)
                            col0 = group * Int32(128) + lane * Int32(4)
                            s_off = Int64(comb_ep) * Int64(3 * self.intermediate_size) + Int64(col0)
                            svg01, svg23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off))
                            svu01, svu23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz))
                            sd01, sd23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz + isz))
                            gate_sm = smem_base + Int32(128)
                            up_sm = gate_sm + Int32(8 * 272)
                            gp01, gp23 = ld_shared_v2_u32(gate_sm + warp * Int32(272) + lane * Int32(8))
                            up01, up23 = ld_shared_v2_u32(up_sm + warp * Int32(272) + lane * Int32(8))
                            o0, o1, o2, o3 = self._act_quad_gated(
                                gp01, gp23, up01, up23, svg01, svg23, svu01, svu23, sd01, sd23, lane
                            )
                            f0, f1, f2, f3 = _fp16_round4(o0, o1, o2, o3)
                            word, s_blk, sum_a = _quant_block_quad(f0, f1, f2, f3)
                            q_base = get_ptr_as_int64(activated, Int64(0)) + Int64(self.layout["aq_act"])
                            asc_base = get_ptr_as_int64(rotation_up, Int64(0)) + Int64(self.asc_act_offset)
                            st_global_u32(
                                q_base + Int64(route) * isz + Int64(group * Int32(128) + _lane_block_word(lane)),
                                word,
                            )
                            if lane == Int32(0):
                                _st_global_v2_u32(
                                    asc_base + (Int64(route) * Int64(self.nkb_i) + Int64(group)) * Int64(8),
                                    _f32_bits(s_blk),
                                    sum_a,
                                )

    @cute.jit
    def _slot_coop_fused_act_epilogue(
        self,
        npw: cutlass.Constexpr[int],
        n_warps: cutlass.Constexpr[int],
        smem_base: Int32,
        combined: Int32,
        group: Int32,
        warp: Int32,
        lane: Int32,
        gate_0: Uint32, gate_1: Uint32, gate_2: Uint32, gate_3: Uint32,
        up_0: Uint32, up_1: Uint32, up_2: Uint32, up_3: Uint32,
        activated: cute.Tensor,
        rotation_up: cute.Tensor,
        intermediate_rotations: cute.Tensor,
    ):
        """Bank-conflict-free SMEM transpose + bit-exact gated activation + INT8 quantisation."""
        g = lane >> Int32(2)
        c = lane & Int32(3)
        gate_sm = smem_base + Int32(128)
        up_sm = gate_sm + Int32(8 * 272)
        col_b = warp * Int32(32 * npw) + g * Int32(4)
        r0_off = (c * Int32(2)) * Int32(272) + col_b
        r1_off = (c * Int32(2) + Int32(1)) * Int32(272) + col_b
        st_shared_i32(gate_sm + r0_off, Int32(gate_0))
        st_shared_i32(gate_sm + r1_off, Int32(gate_1))
        st_shared_i32(up_sm + r0_off, Int32(up_0))
        st_shared_i32(up_sm + r1_off, Int32(up_1))
        if cutlass.const_expr(npw == 2):
            st_shared_i32(gate_sm + r0_off + Int32(32), Int32(gate_2))
            st_shared_i32(gate_sm + r1_off + Int32(32), Int32(gate_3))
            st_shared_i32(up_sm + r0_off + Int32(32), Int32(up_2))
            st_shared_i32(up_sm + r1_off + Int32(32), Int32(up_3))
        cute.arch.sync_threads()

        rows_per_warp = 8 // n_warps
        warp_has_row = Int32(0)
        for rr in cutlass.range_constexpr(rows_per_warp):
            if ld_shared_i32(smem_base + Int32(32) + (warp * Int32(rows_per_warp) + Int32(rr)) * Int32(4)) != Int32(0):
                warp_has_row = Int32(1)
        if warp_has_row != Int32(0):
            isz = Int64(self.intermediate_size)
            col0 = group * Int32(128) + lane * Int32(4)
            s_off = Int64(combined) * Int64(3 * self.intermediate_size) + Int64(col0)
            svg01, svg23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off))
            svu01, svu23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz))
            sd01, sd23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz + isz))
            lane_word = _lane_block_word(lane)
            q_base = get_ptr_as_int64(activated, Int64(0)) + Int64(self.layout["aq_act"])
            asc_base = get_ptr_as_int64(rotation_up, Int64(0)) + Int64(self.asc_act_offset)
            for rr in cutlass.range_constexpr(rows_per_warp):
                row = warp * Int32(rows_per_warp) + Int32(rr)
                if ld_shared_i32(smem_base + Int32(32) + row * Int32(4)) != Int32(0):
                    route = ld_shared_i32(smem_base + row * Int32(4))
                    gp01, gp23 = ld_shared_v2_u32(gate_sm + row * Int32(272) + lane * Int32(8))
                    up01, up23 = ld_shared_v2_u32(up_sm + row * Int32(272) + lane * Int32(8))
                    o0, o1, o2, o3 = self._act_quad_gated(
                        gp01, gp23, up01, up23, svg01, svg23, svu01, svu23, sd01, sd23, lane
                    )
                    f0, f1, f2, f3 = _fp16_round4(o0, o1, o2, o3)
                    word, s_blk, sum_a = _quant_block_quad(f0, f1, f2, f3)
                    st_global_u32(
                        q_base + Int64(route) * isz + Int64(group * Int32(128) + lane_word),
                        word,
                    )
                    if lane == Int32(0):
                        _st_global_v2_u32(
                            asc_base + (Int64(route) * Int64(self.nkb_i) + Int64(group)) * Int64(8),
                            _f32_bits(s_blk),
                            sum_a,
                        )

    @cute.kernel
    def gemm_coop_kernel(
        self,
        is_fc1: cutlass.Constexpr,
        a_q: cute.Tensor,
        a_scale: cute.Tensor,
        s0_w: cute.Tensor, s0_g: cute.Tensor, s1_w: cute.Tensor, s1_g: cute.Tensor,
        s2_w: cute.Tensor, s2_g: cute.Tensor, s3_w: cute.Tensor, s3_g: cute.Tensor,
        out: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
        code0: Int32, code1: Int32, code2: Int32, code3: Int32,
        s0_b0: Int32, s1_b0: Int32, s2_b0: Int32, s3_b0: Int32,
        s0_b1: Int32, s1_b1: Int32, s2_b1: Int32, s3_b1: Int32,
        active_m: Int32,
        nt: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Hardware-scheduled cooperative ``nt``-warp contiguous-N serial-K GEMM over the slot table."""
        cute.arch.griddepcontrol_launch_dependents()
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        _, _, _, n16_proj, _ = self._gemm_geom(is_fc1)
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        gx = Int32(cute.arch.block_idx()[0])
        rb = Int32(cute.arch.block_idx()[1])

        smem_bytes = self.route_plans[(bool(is_fc1), int(nt), A8R_COOP_BSUB)].smem
        smem = _smem_allocator()
        storage = smem.allocate(self._smem_storage(smem_bytes // 4))
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())

        groups = n16_proj // int(nt)
        proj = Int32(0)
        group = gx
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.is_gated):
                if gx >= Int32(groups):
                    proj = Int32(1)
                    group = gx - Int32(groups)
        descriptor_row = (
            (proj if cutlass.const_expr(self.is_gated) else Int32(1))
            if cutlass.const_expr(is_fc1)
            else Int32(2)
        )
        # Issue prologue loads in parallel (all 3 are in-bounds for rb < max_live_blocks <= max_m_blocks).
        blk_exp_base = get_ptr_as_int64(block_expert_ids, Int64(0))
        combined = _ld_dep_i32(blk_exp_base + Int64(rb) * Int64(4))
        r_pre = Int32(-1)
        if warp == Int32(0) and lane < Int32(8):
            r_pre = _ld_dep_i32(get_ptr_as_int64(packed_route_indices, Int64(rb) * Int64(8) + Int64(lane)))
        actual_blocks = _ld_dep_i32(get_ptr_as_int64(packed_route_count, Int64(0))) >> Int32(3)
        if rb < actual_blocks:
            if combined >= Int32(0) and combined < total_experts:
                live_routes = eff_m * Int32(self.top_k)
                if warp == Int32(0):
                    desc_base = get_ptr_as_int64(descriptor_map, Int64(0))
                    d = _ld_dep_i32(
                        desc_base + (Int64(descriptor_row) * Int64(total_experts) + Int64(combined)) * Int64(4)
                    )
                    slot_w0 = d >> Int32(self.descriptor_bits)
                    local_w0 = d & Int32((1 << self.descriptor_bits) - 1)
                    w_w0, g_w0, code_w0, gate_w0, lim_w0 = self._slot_select(
                        slot_w0, proj, is_fc1, s0_w, s0_g, s1_w, s1_g, s2_w, s2_g, s3_w, s3_g,
                        code0, code1, code2, code3, s0_b0, s1_b0, s2_b0, s3_b0, s0_b1, s1_b1, s2_b1, s3_b1,
                    )
                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = r_pre
                    is_v = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
                    has_any = cute.arch.warp_redux_sync(is_v, "add")
                    first = cutlass.select_(is_v != Int32(0), lane, Int32(31))
                    for si in cutlass.range_constexpr(3):
                        other = cute.arch.shuffle_sync_bfly(first, offset=1 << si)
                        first = cutlass.select_(other < first, other, first)
                    first_route = cute.arch.shuffle_sync(r_lane, first)
                    safe_route = cutlass.select_(is_v != Int32(0), r_lane, first_route)
                    if lane < Int32(8):
                        st_shared_i32(smem_base + lane * Int32(4), safe_route)
                        st_shared_i32(smem_base + Int32(32) + lane * Int32(4), is_v)
                    if lane == Int32(0):
                        ok_w0 = (
                            d >= Int32(0) and slot_w0 < Int32(A8S_SLOTS) and local_w0 < lim_w0 and has_any != Int32(0)
                        ).to(Int32)
                        use_evict_first = Int32(1)
                        if ok_w0 != Int32(0):
                            if rb + Int32(1) < actual_blocks:
                                if _ld_dep_i32(blk_exp_base + Int64(rb + Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            if rb > Int32(0):
                                if _ld_dep_i32(blk_exp_base + Int64(rb - Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                        st_shared_v4_u32(
                            smem_base + Int32(64),
                            Uint32(ok_w0 | (use_evict_first << Int32(1))),
                            Uint32(code_w0), Uint32(gate_w0), Uint32(local_w0),
                        )
                        st_shared_v4_u32(
                            smem_base + Int32(80), Uint32(w_w0), Uint32(w_w0 >> Int64(32)), Uint32(g_w0),
                            Uint32(g_w0 >> Int64(32)),
                        )
                cute.arch.sync_threads()
                ok_u, code_u, gate_u, local_u = ld_shared_v4_u32(smem_base + Int32(64))
                if (Int32(ok_u) & Int32(1)) != Int32(0):
                    w_lo, w_hi, g_lo, g_hi = ld_shared_v4_u32(smem_base + Int32(80))
                    w_base = (w_hi.to(Int64) << Int64(32)) | w_lo.to(Int64)
                    g_base = (g_hi.to(Int64) << Int64(32)) | g_lo.to(Int64)
                    code = Int32(code_u)
                    gate_cnt = Int32(gate_u)
                    local = Int32(local_u)
                    a_row = (tid >> Int32(3)) & Int32(7)
                    a_route = ld_shared_i32(smem_base + a_row * Int32(4))
                    a_valid = ld_shared_i32(smem_base + Int32(32) + a_row * Int32(4))
                    sc_route = Int32(0)
                    sc_valid = Int32(0)
                    if tid < Int32(16):
                        sc_row = tid & Int32(7)
                        sc_route = ld_shared_i32(smem_base + sc_row * Int32(4))
                        sc_valid = ld_shared_i32(smem_base + Int32(32) + sc_row * Int32(4))

                    b_l2_policy = cutlass.select_(
                        (Int32(ok_u) >> Int32(1)) != Int32(0),
                        create_l2_evict_first_policy(),
                        _create_l2_normal_policy(),
                    )
                    a_base, s_base = self._a_bases(is_fc1, proj, a_q, a_scale)
                    out_base = get_ptr_as_int64(out, Int64(0))
                    self._coop_dispatch(
                        0, len(self.dispatch_order), code, is_fc1, nt, smem_base, w_base, g_base, a_base,
                        s_base, out_base, proj, local, gate_cnt, group, a_route, a_valid, sc_route, sc_valid,
                        b_l2_policy, tid, warp, lane, Int32(1),
                    )

    @cute.jit
    def _a_bases(self, is_fc1: cutlass.Constexpr, proj: Int32, a_q: cute.Tensor, a_scale: cute.Tensor):
        """INT8 activation and block-scale bases of the GEMM's input (gate / up / activated)."""
        a_base = get_ptr_as_int64(a_q, Int64(0))
        s_base = get_ptr_as_int64(a_scale, Int64(0))
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.is_gated):
                a_base = a_base + Int64(self.layout["aq_gate"])
                s_base = s_base + Int64(self.layout["asc_gate"])
                if proj != Int32(0):
                    a_base = a_base + Int64(self.layout["aq_up"] - self.layout["aq_gate"])
                    s_base = s_base + Int64(self.layout["asc_up"] - self.layout["asc_gate"])
            else:
                a_base = a_base + Int64(self.layout["aq_up"])
                s_base = s_base + Int64(self.layout["asc_up"])
        else:
            a_base = a_base + Int64(self.layout["aq_act"])
            s_base = s_base + Int64(self.asc_act_offset)
        return a_base, s_base

    @cute.kernel
    def gemm_split_kernel(
        self,
        is_fc1: cutlass.Constexpr,
        a_q: cute.Tensor,
        a_scale: cute.Tensor,
        s0_w: cute.Tensor, s0_g: cute.Tensor, s1_w: cute.Tensor, s1_g: cute.Tensor,
        s2_w: cute.Tensor, s2_g: cute.Tensor, s3_w: cute.Tensor, s3_g: cute.Tensor,
        out: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
        code0: Int32, code1: Int32, code2: Int32, code3: Int32,
        s0_b0: Int32, s1_b0: Int32, s2_b0: Int32, s3_b0: Int32,
        s0_b1: Int32, s1_b1: Int32, s2_b1: Int32, s3_b1: Int32,
        active_m: Int32,
        nt: cutlass.Constexpr,
        b_sub: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Split-K GEMM over the slot table (grid ``(N16 groups [x2 if gated FC1], live blocks)``,
        ``nt * splits * b_sub`` warps)."""
        cute.arch.griddepcontrol_launch_dependents()
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        k, _, _, n16_proj, _ = self._gemm_geom(is_fc1)
        tid = Int32(cute.arch.thread_idx()[0])
        gx = Int32(cute.arch.block_idx()[0])
        rb = Int32(cute.arch.block_idx()[1])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        smem = _smem_allocator()
        storage = smem.allocate(
            self._smem_storage(self.route_plans[(bool(is_fc1), int(nt), int(b_sub))].smem // 4)
        )
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())
        groups = n16_proj // nt
        proj = Int32(0)
        group = gx
        if cutlass.const_expr(is_fc1 and self.is_gated):
            if gx >= Int32(groups):
                proj = Int32(1)
                group = gx - Int32(groups)
        descriptor_row = (
            (proj if cutlass.const_expr(self.is_gated) else Int32(1))
            if cutlass.const_expr(is_fc1)
            else Int32(2)
        )
        # Prologue loads issued together, as the cooperative kernel: expert id and route indices by rb (in bounds,
        # see there), the route count, then the descriptor right after the expert id, ahead of the route shuffles.
        blk_exp_base = get_ptr_as_int64(block_expert_ids, Int64(0))
        combined = _ld_dep_i32(blk_exp_base + Int64(rb) * Int64(4))
        r_pre = Int32(-1)
        if lane < Int32(8):
            r_pre = _ld_dep_i32(get_ptr_as_int64(packed_route_indices, Int64(rb * Int32(8) + lane)))
        actual_blocks = _ld_dep_i32(get_ptr_as_int64(packed_route_count, Int64(0))) >> Int32(3)
        if rb < actual_blocks:
            if combined >= Int32(0) and combined < total_experts:
                d = _ld_dep_i32(
                    get_ptr_as_int64(descriptor_map, Int64(0))
                    + (Int64(descriptor_row) * Int64(total_experts) + Int64(combined)) * Int64(4)
                )
                live_routes = eff_m * Int32(self.top_k)
                r_lane = live_routes
                if lane < Int32(8):
                    r_lane = r_pre
                is_valid = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
                valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                first = cutlass.select_(is_valid != Int32(0), lane, Int32(31))
                for si in cutlass.range_constexpr(3):
                    other = cute.arch.shuffle_sync_bfly(first, offset=1 << si)
                    first = cutlass.select_(other < first, other, first)
                first_route = cute.arch.shuffle_sync(r_lane, first)
                route_lane = cutlass.select_(is_valid != Int32(0), r_lane, first_route)
                if valid_rows > Int32(0):
                    if d >= Int32(0):
                        slot = d >> Int32(self.descriptor_bits)
                        local = d & Int32((1 << self.descriptor_bits) - 1)
                        w_base, g_base, code, gate_cnt, lim = self._slot_select(
                            slot, proj, is_fc1, s0_w, s0_g, s1_w, s1_g, s2_w, s2_g, s3_w, s3_g,
                            code0, code1, code2, code3, s0_b0, s1_b0, s2_b0, s3_b0, s0_b1, s1_b1, s2_b1, s3_b1,
                        )
                        if slot < Int32(A8S_SLOTS) and local < lim:
                            use_evict_first = Int32(1)
                            if rb + Int32(1) < actual_blocks:
                                if _ld_dep_i32(blk_exp_base + Int64(rb + Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            if rb > Int32(0):
                                if _ld_dep_i32(blk_exp_base + Int64(rb - Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            b_l2_policy = cutlass.select_(
                                use_evict_first != Int32(0), create_l2_evict_first_policy(), _create_l2_normal_policy()
                            )
                            a_base, s_base = self._a_bases(is_fc1, proj, a_q, a_scale)
                            out_base = get_ptr_as_int64(out, Int64(0))
                            self._split_dispatch(
                                0, len(self.dispatch_order), code, is_fc1, nt, b_sub, smem_base, w_base, g_base,
                                a_base, s_base, out_base, proj, local, gate_cnt, group, route_lane, is_valid,
                                b_l2_policy, lane, warp,
                            )

    # ------------------------------------------------------------------ launch
    @cute.jit
    def _launch_one_gemm(
        self,
        is_fc1: cutlass.Constexpr,
        args,
        max_live_blocks: Int32,
        active_m: Int32,
        nt: cutlass.Constexpr,
        b_sub: cutlass.Constexpr,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        n16_proj = self._gemm_geom(is_fc1)[3]
        proj_mult = 2 if (is_fc1 and self.is_gated) else 1
        grid_x = proj_mult * (n16_proj // nt)
        plan = self.route_plans[(bool(is_fc1), int(nt), int(b_sub))]
        if cutlass.const_expr(b_sub == A8R_COOP_BSUB):
            self.gemm_coop_kernel(is_fc1, *args, active_m, nt, live_rows_ptr).launch(
                grid=(grid_x, max_live_blocks, 1),
                block=(plan.threads, 1, 1),
                stream=stream,
                min_blocks_per_mp=plan.ctas,
                use_pdl=True,
            )
        else:
            self.gemm_split_kernel(is_fc1, *args, active_m, nt, b_sub, live_rows_ptr).launch(
                grid=(grid_x, max_live_blocks, 1),
                block=(plan.threads, 1, 1),
                stream=stream,
                min_blocks_per_mp=plan.ctas,
                use_pdl=True,
            )

    @cute.jit
    def _launch_one_fc1_and_act(
        self,
        fc1_args,
        fused_fc1_args,
        act_args,
        live_routes: Int32,
        max_live_blocks: Int32,
        active_m: Int32,
        rows_max: cutlass.Constexpr,
        nt: cutlass.Constexpr,
        b_sub: cutlass.Constexpr,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(self._can_fuse_fc1_act(nt, b_sub, rows_max)):
            groups = self._gemm_geom(True)[3] // nt
            plan = self.route_plans[(True, int(nt), int(b_sub))]
            fused_ctas = min(plan.ctas, 2) if (self.sm121 and self.slot_class == "X") else plan.ctas
            if cutlass.const_expr(self.par4_max_rows >= int(self.size_m) and self.par4_max_rows > 0):
                self.slot_par4_fc1_fused_act_kernel(*fused_fc1_args, active_m, live_rows_ptr).launch(
                    grid=(groups, max_live_blocks, 1),
                    block=(512, 1, 1),
                    stream=stream,
                    min_blocks_per_mp=1,
                    use_pdl=True,
                )
            elif cutlass.const_expr(self.par4_max_rows > 0):
                if active_m <= Int32(self.par4_max_rows):
                    self.slot_par4_fc1_fused_act_kernel(*fused_fc1_args, active_m, live_rows_ptr).launch(
                        grid=(groups, max_live_blocks, 1),
                        block=(512, 1, 1),
                        stream=stream,
                        min_blocks_per_mp=1,
                        use_pdl=True,
                    )
                else:
                    self.gemm_coop_fc1_fused_act_kernel(*fused_fc1_args, active_m, nt, live_rows_ptr).launch(
                        grid=(groups, max_live_blocks, 1),
                        block=(plan.threads, 1, 1),
                        stream=stream,
                        min_blocks_per_mp=fused_ctas,
                        use_pdl=True,
                    )
            else:
                self.gemm_coop_fc1_fused_act_kernel(*fused_fc1_args, active_m, nt, live_rows_ptr).launch(
                    grid=(groups, max_live_blocks, 1),
                    block=(plan.threads, 1, 1),
                    stream=stream,
                    min_blocks_per_mp=fused_ctas,
                    use_pdl=True,
                )
        else:
            self._launch_one_gemm(True, fc1_args, max_live_blocks, active_m, nt, b_sub, stream, live_rows_ptr)
            act_w = 2
            act_grid = (live_routes * Int32(self.nkb_i) + Int32(act_w - 1)) // Int32(act_w)
            self.slot_act_quant_kernel(*act_args, active_m, live_rows_ptr).launch(
                grid=(act_grid, 1, 1), block=(32 * act_w, 1, 1), stream=stream, use_pdl=True,
            )

    @cute.jit
    def _launch_fc1_and_act(
        self,
        fc1_args,
        fused_fc1_args,
        act_args,
        live_routes: Int32,
        max_live_blocks: Int32,
        active_m: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        index: cutlass.Constexpr = 0,
    ):
        rows_max, (nt, b_sub) = self.fc1_routes[index]
        if cutlass.const_expr(index == len(self.fc1_routes) - 1):
            self._launch_one_fc1_and_act(
                fc1_args, fused_fc1_args, act_args, live_routes, max_live_blocks,
                active_m, rows_max, nt, b_sub, stream, live_rows_ptr,
            )
        else:
            if active_m <= Int32(rows_max):
                self._launch_one_fc1_and_act(
                    fc1_args, fused_fc1_args, act_args, live_routes, max_live_blocks,
                    active_m, rows_max, nt, b_sub, stream, live_rows_ptr,
                )
            else:
                self._launch_fc1_and_act(
                    fc1_args, fused_fc1_args, act_args, live_routes, max_live_blocks,
                    active_m, stream, live_rows_ptr, index + 1,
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Slot ABI (``grid_x``, scale/LUT pointers and the split-K scratch unused). Absent slots (code 0, counts 0)
        bind the shared sentinel guard; the descriptor stride and every rotation table are ``total_experts = E``."""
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
        for s in cutlass.range_constexpr(A8S_SLOTS):
            n13 = (
                cutlass.Int64(gate_counts[s]) + cutlass.Int64(up_counts[s])
                if self.is_gated
                else cutlass.Int64(up_counts[s])
            )
            p13 = cutlass.select_(n13 < cutlass.Int64(1), cutlass.Int64(1), n13)
            n2 = cutlass.Int64(fc2_counts[s])
            p2 = cutlass.select_(n2 < cutlass.Int64(1), cutlass.Int64(1), n2)
            # Views sized by the widest menu tile: extents only, every access is bounded by the slot's counts.
            w13s.append(flat(slot_ptrs[s][0], p13 * h16 * i16 * wmax))
            w2s.append(flat(slot_ptrs[s][1], p2 * i16 * h16 * wmax))
            g13s.append(flat(slot_ptrs[s][2], p13 * cutlass.Int64(self.intermediate_size)))
            g2s.append(flat(slot_ptrs[s][3], p2 * cutlass.Int64(self.hidden_size)))
        descriptor_map = flat(descriptor_map_ptr, cutlass.Int64(3) * experts64)
        global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(cutlass.Int64))
        inter_cols = cutlass.Int64((3 if self.is_gated else 2) * self.intermediate_size)
        intermediate_rotations = flat(intermediate_rotations_ptr, experts64 * inter_cols)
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

        if active_m > Int32(0) and active_m <= Int32(self.size_m):
            rot_grid = (live_routes * Int32(self.nkb_h) + Int32(3)) // Int32(4)
            self.slot_rot_quant_kernel(
                rotation_input, gate_suh, up_suh, raw_topk_ids, global_to_combined, rotation_gate,
                rotation_up, route_num_experts, total_experts, active_m, live_rows_ptr,
            ).launch(grid=(rot_grid, 1, 1), block=(128, 1, 1), stream=stream)

            fc1_scale_buf = rotation_up if cutlass.const_expr(self.is_gated) else rotation_gate
            fc1_args = (
                rotation_gate, fc1_scale_buf,
                w13s[0], g13s[0], w13s[1], g13s[1], w13s[2], g13s[2], w13s[3], g13s[3],
                fc1, packed_route_indices, block_expert_ids, packed_route_count, descriptor_map, total_experts,
                tier0_code, tier1_code, tier2_code, tier3_code,
                tier0_gate_experts, tier1_gate_experts, tier2_gate_experts, tier3_gate_experts,
                tier0_up_experts, tier1_up_experts, tier2_up_experts, tier3_up_experts,
            )
            fused_fc1_args = (
                rotation_gate, fc1_scale_buf,
                w13s[0], g13s[0], w13s[1], g13s[1], w13s[2], g13s[2], w13s[3], g13s[3],
                activated, rotation_up, intermediate_rotations,
                packed_route_indices, block_expert_ids, packed_route_count, descriptor_map, total_experts,
                tier0_code, tier1_code, tier2_code, tier3_code,
                tier0_gate_experts, tier1_gate_experts, tier2_gate_experts, tier3_gate_experts,
                tier0_up_experts, tier1_up_experts, tier2_up_experts, tier3_up_experts,
            )
            act_args = (
                fc1, activated, rotation_up, intermediate_rotations, raw_topk_ids,
                global_to_combined, route_num_experts, total_experts,
            )
            self._launch_fc1_and_act(
                fc1_args, fused_fc1_args, act_args, live_routes, max_live_blocks,
                active_m, stream, live_rows_ptr,
            )

            fc2_scale_buf = rotation_up if cutlass.const_expr(self.is_gated) else activated
            fc2_args = (
                activated, fc2_scale_buf,
                w2s[0], g2s[0], w2s[1], g2s[1], w2s[2], g2s[2], w2s[3], g2s[3],
                fc2, packed_route_indices, block_expert_ids, packed_route_count, descriptor_map, total_experts,
                tier0_code, tier1_code, tier2_code, tier3_code,
                tier0_fc2_experts, tier1_fc2_experts, tier2_fc2_experts, tier3_fc2_experts,
                tier0_fc2_experts, tier1_fc2_experts, tier2_fc2_experts, tier3_fc2_experts,
            )
            self._launch_gemm(False, fc2_args, max_live_blocks, active_m, stream, live_rows_ptr)
