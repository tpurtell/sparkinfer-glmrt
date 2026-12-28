"""Routed INT8 decode for up to four FITQ 2.0 codes or MUL1 widths per MoE layer (#1053 ticket (b): the slot ABI).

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

Width classes (#1053 ticket (p), RESULTS.md section 5, signed off by agy and codex): ``M`` = fq0p5..fq3p5,
``X`` = the whole ladder (#1477: the classes L and H are gone). A layer runs the smallest class holding all its codes.
Routes come from the class's widest tile (:func:`a8r_routes`), and every route is checked for every code of the
menu, so a graph captured for one layer's slots stays valid for any layer the binary serves (DESIGN section 5.2).
Launch bounds are pinned per route: the best :func:`a8r_paired_launch_shape` among the class's own codes.

Ragged expert width (``ragged=True``, #1537): every expert has its own intermediate width ``128 * n_blocks`` (0 = no
neuron on this rank), read per CTA from the bound ``ragged_map`` (``int32[3 * E]``, the descriptor's index, word =
``offset << 12 | n_blocks``; :func:`.fitq2_slots.ragged_map_words`). An expert computes what the uniform kernel computes
for a layer of that width: its tiles are that layer's layout, ``offset`` blocks into the slot's region. Launches do not
depend on the widths (grids of the full width; an FC1 CTA or an activation warp beyond the expert's width returns
early), so a captured graph replays for any routes. FC2 runs the expert's own K128 blocks, in K128 steps, and fetches
nothing beyond them; with no block it writes +0.0 and forms no weight or row-scale address. ``ragged=False`` programs
are byte-identical to those before #1537.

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
from cutlass import Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib.intrinsics import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_shared_i32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_i32,
    st_shared_v4_u32,
)
from b12x._lib.live_rows import load_live_rows
from b12x.gemm.trellis_linear._fitq_a8_decode import A8D_SMEM_LIMIT

from b12x.moe._shared.trellis_codebooks import MUL1

from .fitq2_routed_a8_decode import (
    A8R_CODES,
    A8R_MAX_ROWS,
    A8R_COOP_BSUB,
    A8R_RAGGED_MASK,
    A8R_REFUSED,
    A8R_STAGES,
    MUL1_KINDS,
    W4A16MixedTrellisFitqA8Decode,
    _create_l2_normal_policy,
    _gemm_route,
    _ld_dep_i32,
    _smem_allocator,
    a8r_coop_config,
    a8r_coop_smem_layout,
    a8r_kind,
    a8r_paired_launch_shape,
    a8r_routes,
)
from .kernel import W4A16FusedMoeKernel

A8S_VERSION = 2
A8S_RAGGED_VERSION = 1   # in the cache key of ragged programs only: ragged=False programs keep their keys
A8S_SLOTS = 4
A8S_ABSENT_CODE = 0
# Width classes of the routed INT8 decode (ticket (p) RESULTS.md section 5): nested menus in width order.
A8S_CLASSES: dict[str, tuple[str, ...]] = {
    "M": A8R_CODES[:10],   # fq0p5 .. fq3p5 (<= 28 words)
    "X": A8R_CODES[:12] + ("fq5", "fq5p5") + A8R_CODES[12:],   # the whole ladder
}
A8S_CLASS_ORDER = ("M", "X")
# Codes whose centre is half a unit off an integer and whose raw ``q`` passes 127: ``u8 x s8``, class X only.
A8S_ROW_SUM_CODES = A8R_REFUSED
# SM120 / SM121 occupancy model (64K registers in 4 sub-partitions, 256-register warp unit, 100 KiB per SM with a
# 1 KiB reserve per CTA and 128 B granularity, 1536 threads per SM).
_SM_SMEM = 102400
_SM_THREADS = 1536
_CTA_RESERVE = 1024


def a8s_marker(kind: str) -> int:
    """Planner marker (the slot ABI's runtime code id) of a FITQ 2.0 kind."""
    if kind in MUL1_KINDS:
        return MUL1_KINDS[kind]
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


def _menu_kinds(slot_class: str) -> tuple[str, ...]:
    if slot_class == MUL1:
        return tuple(MUL1_KINDS)
    if slot_class not in A8S_CLASSES:
        raise ValueError(f"routed INT8 decode slots: unknown class {slot_class!r} (expected one of {A8S_CLASS_ORDER})")
    return A8S_CLASSES[slot_class]


def a8s_class_menu(slot_class: str) -> tuple[int, ...]:
    """Markers of a class menu, in width order."""
    return tuple(a8s_marker(k) for k in _menu_kinds(slot_class))



def a8s_class_for(markers) -> str:
    """The smallest class whose menu holds every given code (markers or stored widths)."""
    kinds = {a8s_marker_kind(m) for m in markers}
    if not kinds:
        raise ValueError("routed INT8 decode slots: a layer needs at least one code")
    for name in A8S_CLASS_ORDER:
        if kinds <= set(A8S_CLASSES[name]):
            return name
    raise AssertionError("X holds every INT8 routed code")


def _tile_words(kind: str) -> int:
    from b12x.moe._shared.trellis_codebooks import trellis_tile_u32

    return int(trellis_tile_u32(a8s_marker(kind)))


def _class_own_codes(slot_class: str) -> tuple[str, ...]:
    """The widest codes of the layers a class is sized for: fq3 and fq3p5 on M (a layer of narrower codes takes the
    same residency), every code beyond M on X."""
    if slot_class == "M":
        return A8S_CLASSES["M"][8:]
    return tuple(k for k in _menu_kinds(slot_class) if k not in A8S_CLASSES["M"])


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
    k128_steps: bool = False,
) -> A8sRoute:
    """Budget one GEMM route over the whole class menu; refuses a route some menu code cannot run.
    ``k128_steps`` (ragged FC2, #1537): the cooperative body steps by K128 whatever the block count's parity."""
    name = "FC1" if is_fc1 else "FC2"
    tws = tuple(_tile_words(kind) for kind in menu_kinds)
    nkb, max_tw = int(k) // 128, max(tws)
    if k128_steps:
        nkb = 1          # an odd count: a8r_coop_config then never picks the K256 step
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
    """Route buckets of a class binary: :func:`a8r_routes` at the class's widest tile (DESIGN section 5.2). On SM121
    every class takes the routes of tiles below 32 words: N128 is no slower for wide codes, and faster where a layer
    mixes them with narrow ones. A class with tiles of 32 words or more had one route for every row count there and
    keeps that: the route of each GEMM is the 8-row one (N64 for a projection of 32 N16 tiles or fewer, else N128),
    so the kernel a layer runs depends on its geometry only."""
    widths = [_tile_words(kind) for kind in _menu_kinds(slot_class)]
    max_words = max(w for w in widths if w < 32) if sm121 else max(widths)
    routes = a8r_routes(hidden, intermediate, max_rows=max_rows, sm121=sm121, tile_words=max_words)
    if slot_class == MUL1:
        # Use the same launch geometry at every capacity and live row count.
        return ((A8R_MAX_ROWS, *routes[0][1:]),)
    if sm121 and max(widths) >= 32:
        fc1, fc2 = (_gemm_route(k, n16, 8, True, max_words)
                    for k, n16 in ((hidden, intermediate // 16), (intermediate, hidden // 16)))
        return ((routes[-1][0], fc1, fc2),)
    return routes


@dsl_user_op
def _a8s_trap(*, loc=None, ip=None):
    """The dispatch tree's default leaf: a slot code outside the class menu (unreachable after bind validation)."""
    llvm.inline_asm(
        None, [], "trap;", "", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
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
        ragged: bool = False,
    ):
        # Ragged expert width (#1537): see the module docstring. Set before the base constructor traces nothing.
        self.ragged = bool(ragged)
        expected = _menu_kinds(slot_class)
        self.mul1_slots = slot_class == MUL1
        if self.mul1_slots:
            if any(t.trellis_codebook != MUL1 for t in menu_tiers):
                raise ValueError("MUL1 slots require MUL1 weights")
            kinds = tuple(f"mul1_k{t.trellis_bits}" for t in menu_tiers)
        else:
            kinds = tuple(a8r_kind(t.fc1.fitq_code, half_unit=True) for t in menu_tiers)
        if kinds != expected:
            raise ValueError(f"routed INT8 decode slots: class {slot_class} menu is {expected}, got tiers {kinds}")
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
        self.static_units = tuple(self._static_unit(t) for t in menu_tiers)
        self.same_tier_code = False
        # Balanced dispatch: menu indices ordered by marker (the runtime code id).
        self.dispatch_order = tuple(sorted((m, ci) for ci, m in enumerate(self.menu)))
        plans = {}
        for is_fc1, gemm_routes in ((True, self.fc1_routes), (False, self.fc2_routes)):
            k, _, _, n16, _ = self._gemm_geom(is_fc1)
            for _, (nt, b_sub) in gemm_routes:
                plans[(is_fc1, int(nt), int(b_sub))] = a8s_plan_route(
                    slot_class, kinds, k=k, n16=n16, nt=int(nt), b_sub=int(b_sub), sm121=self.sm121,
                    gated=self.is_gated, is_fc1=is_fc1, k128_steps=self.ragged and not is_fc1,
                )
        self.route_plans = plans
        self.shared_words = (max(p.smem for p in plans.values()) + 3) // 4

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "fitq_a8_decode_slots",
                A8S_VERSION,
                A8S_SLOTS,
                self.slot_class,
                self.menu,
                tuple(sorted((key, p.ctas, p.stages, p.smem) for key, p in self.route_plans.items())),
            ) + (("ragged", A8S_RAGGED_VERSION),) * int(self.ragged),
        )

    def route_launches(self) -> tuple[A8sRoute, ...]:
        """GEMM launches in trace order (FC1 buckets, then FC2 buckets): what the compiled functions are."""
        return tuple(
            self.route_plans[(is_fc1, int(nt), int(b_sub))]
            for is_fc1, gemm_routes in ((True, self.fc1_routes), (False, self.fc2_routes))
            for _, (nt, b_sub) in gemm_routes
        )

    def _coop_shape(self, tier: int, is_fc1: bool, nt: int) -> tuple[int, ...]:
        """The paired kernel's cooperative body of menu code ``tier``, its ring depth from the route plan."""
        nkb = 1 if (self.ragged and not is_fc1) else self._gemm_geom(is_fc1)[1]   # ragged FC2: K128 steps
        shape = (nt, self.tile_words[tier], nkb, self.sm121, max(self.tile_words))
        npw, n_warps, k_step, _ = a8r_coop_config(*shape)
        stages = self.route_plans[(bool(is_fc1), int(nt), A8R_COOP_BSUB)].stages[tier]
        return (npw, n_warps, k_step, stages, *a8r_coop_smem_layout(*shape, stages)[:3])

    def _split_ring(self, tier: int, is_fc1: bool, nt: int, b_sub: int) -> tuple[int, int]:
        """Split-K: the ring strides by the code's own tile, its depth comes from the route plan."""
        return self.route_plans[(bool(is_fc1), int(nt), int(b_sub))].stages[tier], 32 * self.tile_words[tier]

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
    ):
        """Balanced uniform-branch tree over ``dispatch_order[lo:hi]``; the default leaf traps."""
        if cutlass.const_expr(hi - lo == 1):
            if code == Int32(self.dispatch_order[lo][0]):
                self._coop_tier_tile(
                    self.dispatch_order[lo][1], is_fc1, nt, smem_base, w_base, g_base, a_base, s_base, out_base,
                    proj, local, gate_cnt, group, a_route, a_valid, sc_route, sc_valid, b_l2_policy, tid, warp, lane,
                )
            else:
                _a8s_trap()
        else:
            mid = (lo + hi) // 2
            if code < Int32(self.dispatch_order[mid][0]):
                self._coop_dispatch(
                    lo, mid, code, is_fc1, nt, smem_base, w_base, g_base, a_base, s_base, out_base, proj, local,
                    gate_cnt, group, a_route, a_valid, sc_route, sc_valid, b_l2_policy, tid, warp,
                    lane,
                )
            else:
                self._coop_dispatch(
                    mid, hi, code, is_fc1, nt, smem_base, w_base, g_base, a_base, s_base, out_base, proj, local,
                    gate_cnt, group, a_route, a_valid, sc_route, sc_valid, b_l2_policy, tid, warp,
                    lane,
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
                self._split_tier_tile(
                    self.dispatch_order[lo][1], is_fc1, nt, b_sub, smem_base, w_base, g_base, a_base, s_base,
                    out_base, proj, local, gate_cnt, group, route_lane, is_valid, b_l2_policy,
                    lane, warp,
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

    @cute.jit
    def _ragged_word(self, ragged_map: cute.Tensor, descriptor_row: Int32, total_experts: Int32, combined: Int32):
        """The expert's ``offset << 12 | n_blocks`` word of one projection row (the descriptor's index)."""
        return _ld_dep_i32(
            get_ptr_as_int64(ragged_map, Int64(0))
            + (Int64(descriptor_row) * Int64(total_experts) + Int64(combined)) * Int64(4)
        )

    @cute.jit
    def _zero_block(self, out: cute.Tensor, tid: Int32, group: Int32, nt: cutlass.Constexpr,
                    threads: cutlass.Constexpr, r_route: Int32, r_valid: Int32, p: cutlass.Constexpr):
        """Pass ``p`` of the zero result of an expert with no local block (FC2): thread ``tid`` writes +0.0 to two
        FP16 outputs of row ``w & 7`` (``r_route`` / ``r_valid`` = that row's route and validity). No weight or
        row-scale address is formed."""
        w = tid + Int32(p * threads)
        if w < Int32(64 * nt):
            if r_valid != Int32(0):
                col = group * Int32(nt * 16) + (w >> Int32(3)) * Int32(2)
                st_global_u32(
                    get_ptr_as_int64(out, Int64(0))
                    + (Int64(r_route) * Int64(self.hidden_size) + Int64(col)) * Int64(2),
                    Uint32(0),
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
        ragged_map: cute.Tensor | None = None,
    ):
        """Cooperative ``nt``-warp contiguous-N serial-K GEMM over the slot table (grid ``(groups [x2 if gated FC1],
        live blocks)``)."""
        cute.arch.griddepcontrol_launch_dependents()
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        _, _, _, n16_proj, _ = self._gemm_geom(is_fc1)
        tid = Int32(cute.arch.thread_idx()[0])
        gx = Int32(cute.arch.block_idx()[0])
        rb = Int32(cute.arch.block_idx()[1])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem_bytes = self.route_plans[(bool(is_fc1), int(nt), A8R_COOP_BSUB)].smem
        smem = _smem_allocator()
        storage = smem.allocate(self._smem_storage(smem_bytes // 4))
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())

        groups = n16_proj // nt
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
        # Prologue loads issued together (one global latency, not three in a row): the block's expert id and route
        # indices depend only on rb, and rb < grid_y <= floor(route slots / 8) at capacity keeps both in bounds;
        # the route count decides below whether the block runs. The descriptor load follows the expert id at once.
        blk_exp_base = get_ptr_as_int64(block_expert_ids, Int64(0))
        combined = _ld_dep_i32(blk_exp_base + Int64(rb) * Int64(4))
        r_pre = Int32(-1)
        if warp == Int32(0) and lane < Int32(8):
            r_pre = _ld_dep_i32(get_ptr_as_int64(packed_route_indices, Int64(rb * Int32(8) + lane)))
        actual_blocks = _ld_dep_i32(get_ptr_as_int64(packed_route_count, Int64(0))) >> Int32(3)
        if rb < actual_blocks:
            if combined >= Int32(0) and combined < total_experts:
                live_routes = eff_m * Int32(self.top_k)
                # Warp 0 resolves the block once for the CTA: the descriptor, the slot's parameters (the 4-way
                # select) and the block routes (invalid rows padded with the first valid route). Lane 0 publishes
                # [ok, code, gate_cnt, local] at smem 64 and [w_lo, w_hi, g_lo, g_hi] at smem 80 (bytes 64..127 are
                # free below a_off = 128); the other warps read them after the existing barrier instead of each
                # repeating the select (about 30 instructions per warp on the latency-bound short-K routes).
                if warp == Int32(0):
                    d = _ld_dep_i32(
                        get_ptr_as_int64(descriptor_map, Int64(0))
                        + (Int64(descriptor_row) * Int64(total_experts) + Int64(combined)) * Int64(4)
                    )
                    slot_w0 = d >> Int32(self.descriptor_bits)
                    local_w0 = d & Int32((1 << self.descriptor_bits) - 1)
                    w_w0, g_w0, code_w0, gate_w0, lim_w0 = self._slot_select(
                        slot_w0, proj, is_fc1, s0_w, s0_g, s1_w, s1_g, s2_w, s2_g, s3_w, s3_g,
                        code0, code1, code2, code3, s0_b0, s1_b0, s2_b0, s3_b0, s0_b1, s1_b1, s2_b1, s3_b1,
                    )
                    ok_w0 = (d >= Int32(0) and slot_w0 < Int32(A8S_SLOTS) and local_w0 < lim_w0).to(Int32)
                    if cutlass.const_expr(self.ragged):
                        # The bodies take the ragged word where the paired ones take the gate plane count. An FC1
                        # CTA beyond the expert's own width has no work (FC2 with no block: zeros, below).
                        gate_w0 = self._ragged_word(ragged_map, descriptor_row, total_experts, combined)
                        if cutlass.const_expr(is_fc1):
                            if group * Int32(nt) >= (gate_w0 & Int32(A8R_RAGGED_MASK)) * Int32(8):
                                ok_w0 = Int32(0)
                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = r_pre
                    is_v = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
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
                        st_shared_v4_u32(
                            smem_base + Int32(64), Uint32(ok_w0), Uint32(code_w0), Uint32(gate_w0), Uint32(local_w0)
                        )
                        st_shared_v4_u32(
                            smem_base + Int32(80), Uint32(w_w0), Uint32(w_w0 >> Int64(32)), Uint32(g_w0),
                            Uint32(g_w0 >> Int64(32)),
                        )
                cute.arch.sync_threads()
                ok_u, code_u, gate_u, local_u = ld_shared_v4_u32(smem_base + Int32(64))
                if Int32(ok_u) != Int32(0):
                    w_lo, w_hi, g_lo, g_hi = ld_shared_v4_u32(smem_base + Int32(80))
                    w_base = (w_hi.to(Int64) << Int64(32)) | w_lo.to(Int64)
                    g_base = (g_hi.to(Int64) << Int64(32)) | g_lo.to(Int64)
                    code = Int32(code_u)
                    gate_cnt = Int32(gate_u)
                    local = Int32(local_u)
                    v_any = Int32(0)
                    for ri in cutlass.range_constexpr(8):
                        v_any = v_any | ld_shared_i32(smem_base + Int32(32 + 4 * ri))
                    if cutlass.const_expr(self.ragged and not is_fc1):
                        if (gate_cnt & Int32(A8R_RAGGED_MASK)) == Int32(0):
                            # No local block on this rank: +0.0 for the valid rows, after the activation kernel
                            # has released the buffer this GEMM's output aliases.
                            cute.arch.griddepcontrol_wait()
                            z_threads = self.route_plans[(False, int(nt), A8R_COOP_BSUB)].threads
                            z_row = tid & Int32(7)
                            z_route = ld_shared_i32(smem_base + z_row * Int32(4))
                            z_valid = ld_shared_i32(smem_base + Int32(32) + z_row * Int32(4))
                            for zp in cutlass.range_constexpr((64 * nt + z_threads - 1) // z_threads):
                                self._zero_block(out, tid, group, nt, z_threads, z_route, z_valid, zp)
                            v_any = Int32(0)
                    if v_any != Int32(0):
                        # One thread per 16 B of the A slab: a K256 step takes all 128 threads, a K128 step 64.
                        a_row = (tid >> Int32(3)) & Int32(7)
                        a_route = ld_shared_i32(smem_base + a_row * Int32(4))
                        a_valid = ld_shared_i32(smem_base + Int32(32) + a_row * Int32(4))
                        sc_route = Int32(0)
                        sc_valid = Int32(0)
                        if tid < Int32(16):
                            sc_row = tid & Int32(7)
                            sc_route = ld_shared_i32(smem_base + sc_row * Int32(4))
                            sc_valid = ld_shared_i32(smem_base + Int32(32) + sc_row * Int32(4))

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
                        self._coop_dispatch(
                            0, len(self.dispatch_order), code, is_fc1, nt, smem_base, w_base, g_base, a_base,
                            s_base, out_base, proj, local, gate_cnt, group, a_route, a_valid, sc_route, sc_valid,
                            b_l2_policy, tid, warp, lane,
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
            s_base = s_base + Int64(self.layout["asc_act"])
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
        ragged_map: cute.Tensor | None = None,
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
                            if cutlass.const_expr(self.ragged):
                                # The bodies take the ragged word where the paired ones take the gate plane count.
                                gate_cnt = self._ragged_word(ragged_map, descriptor_row, total_experts, combined)
                                rag_nb = gate_cnt & Int32(A8R_RAGGED_MASK)
                                if cutlass.const_expr(is_fc1):
                                    # A CTA beyond the expert's own width has no work.
                                    if group * Int32(nt) < rag_nb * Int32(8):
                                        self._split_run(
                                            is_fc1, nt, b_sub, smem_base, w_base, g_base, a_q, a_scale, out,
                                            blk_exp_base, rb, actual_blocks, combined, code, proj, local, gate_cnt,
                                            group, route_lane, is_valid, lane, warp,
                                        )
                                else:
                                    z_row = tid & Int32(7)
                                    z_route = cute.arch.shuffle_sync(route_lane, z_row)
                                    z_valid = cute.arch.shuffle_sync(is_valid, z_row)
                                    if rag_nb == Int32(0):
                                        # No local block on this rank: +0.0 for the valid rows, after the
                                        # activation kernel has released the buffer this output aliases.
                                        cute.arch.griddepcontrol_wait()
                                        z_threads = self.route_plans[(False, int(nt), int(b_sub))].threads
                                        for zp in cutlass.range_constexpr((64 * nt + z_threads - 1) // z_threads):
                                            self._zero_block(out, tid, group, nt, z_threads, z_route, z_valid, zp)
                                    else:
                                        self._split_run(
                                            is_fc1, nt, b_sub, smem_base, w_base, g_base, a_q, a_scale, out,
                                            blk_exp_base, rb, actual_blocks, combined, code, proj, local, gate_cnt,
                                            group, route_lane, is_valid, lane, warp,
                                        )
                            else:
                                self._split_run(
                                    is_fc1, nt, b_sub, smem_base, w_base, g_base, a_q, a_scale, out,
                                    blk_exp_base, rb, actual_blocks, combined, code, proj, local, gate_cnt,
                                    group, route_lane, is_valid, lane, warp,
                                )

    @cute.jit
    def _split_run(
        self, is_fc1: cutlass.Constexpr, nt: cutlass.Constexpr, b_sub: cutlass.Constexpr, smem_base: Int32,
        w_base: Int64, g_base: Int64, a_q: cute.Tensor, a_scale: cute.Tensor, out: cute.Tensor, blk_exp_base: Int64,
        rb: Int32, actual_blocks: Int32, combined: Int32, code: Int32, proj: Int32, local: Int32, gate_cnt: Int32,
        group: Int32, route_lane: Int32, is_valid: Int32, lane: Int32, warp: Int32,
    ):
        """One live split-K work item: the L2 policy of its weights, then the code dispatch."""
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
        # The grid is that of the full width also when ragged (#1537): a launch never depends on the widths, so
        # a captured graph replays for any routes. CTAs beyond an expert's width return early.
        grid_x = proj_mult * (n16_proj // nt)
        plan = self.route_plans[(bool(is_fc1), int(nt), int(b_sub))]
        # Ragged: ``args`` ends with the ragged map, which follows ``live_rows_ptr`` in the kernel signature.
        kargs = args
        tail = (live_rows_ptr,)
        if cutlass.const_expr(self.ragged):
            kargs = args[:-1]
            tail = (live_rows_ptr, args[-1])
        if cutlass.const_expr(b_sub == A8R_COOP_BSUB):
            self.gemm_coop_kernel(is_fc1, *kargs, active_m, nt, *tail).launch(
                grid=(grid_x, max_live_blocks, 1),
                block=(plan.threads, 1, 1),
                stream=stream,
                min_blocks_per_mp=plan.ctas,
                use_pdl=True,
            )
        else:
            self.gemm_split_kernel(is_fc1, *kargs, active_m, nt, b_sub, *tail).launch(
                grid=(grid_x, max_live_blocks, 1),
                block=(plan.threads, 1, 1),
                stream=stream,
                min_blocks_per_mp=plan.ctas,
                use_pdl=True,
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
        ragged_map_ptr: cute.Pointer | None = None,
    ):
        """Slot ABI (``grid_x``, scale/LUT pointers and the split-K scratch unused). Absent slots (code 0, counts 0)
        bind the shared sentinel guard; the descriptor stride and every rotation table are ``total_experts = E``.
        Ragged programs (#1537) take ``ragged_map_ptr`` (``int32[3 * E]``, see :func:`.fitq2_slots.ragged_map_words`)."""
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
            if cutlass.const_expr(self.mul1_slots):
                gate = cutlass.Int64(gate_counts[s])
                up = cutlass.Int64(up_counts[s])
                shared = cutlass.select_(gate > up, gate, up)
                g13s.append(flat(slot_ptrs[s][2], cutlass.select_(shared < cutlass.Int64(1), cutlass.Int64(1), shared)))
                g2s.append(flat(slot_ptrs[s][3], p2))
            else:
                g13s.append(flat(slot_ptrs[s][2], p13 * cutlass.Int64(self.intermediate_size)))
                g2s.append(flat(slot_ptrs[s][3], p2 * cutlass.Int64(self.hidden_size)))
        descriptor_map = flat(descriptor_map_ptr, cutlass.Int64(3) * experts64)
        rag_tail = ()
        if cutlass.const_expr(self.ragged):
            ragged_map = flat(ragged_map_ptr, cutlass.Int64(3) * experts64)
            rag_tail = (ragged_map,)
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
            rot_ctas = (live_routes * Int32(self.nkb_h) + Int32(3)) // Int32(4)
            self.rot_quant_kernel(
                rotation_input, gate_suh, up_suh, raw_topk_ids, global_to_combined, rotation_gate,
                rotation_up, route_num_experts, total_experts, active_m, live_rows_ptr,
            ).launch(grid=(rot_ctas, 1, 1), block=(128, 1, 1), stream=stream)

            fc1_scale_buf = rotation_up if cutlass.const_expr(self.is_gated) else rotation_gate
            fc1_args = (
                rotation_gate, fc1_scale_buf,
                w13s[0], g13s[0], w13s[1], g13s[1], w13s[2], g13s[2], w13s[3], g13s[3],
                fc1, packed_route_indices, block_expert_ids, packed_route_count, descriptor_map, total_experts,
                tier0_code, tier1_code, tier2_code, tier3_code,
                tier0_gate_experts, tier1_gate_experts, tier2_gate_experts, tier3_gate_experts,
                tier0_up_experts, tier1_up_experts, tier2_up_experts, tier3_up_experts,
                *rag_tail,
            )
            self._launch_gemm(True, fc1_args, max_live_blocks, active_m, stream, live_rows_ptr)

            act_ctas = (live_routes * Int32(self.nkb_i) + Int32(1)) // Int32(2)
            self.act_quant_kernel(
                fc1, activated, rotation_up, intermediate_rotations, raw_topk_ids,
                global_to_combined, route_num_experts, total_experts, active_m, live_rows_ptr, *rag_tail,
            ).launch(grid=(act_ctas, 1, 1), block=(64, 1, 1), stream=stream, use_pdl=True)

            fc2_scale_buf = rotation_up if cutlass.const_expr(self.is_gated) else activated
            fc2_args = (
                activated, fc2_scale_buf,
                w2s[0], g2s[0], w2s[1], g2s[1], w2s[2], g2s[2], w2s[3], g2s[3],
                fc2, packed_route_indices, block_expert_ids, packed_route_count, descriptor_map, total_experts,
                tier0_code, tier1_code, tier2_code, tier3_code,
                tier0_fc2_experts, tier1_fc2_experts, tier2_fc2_experts, tier3_fc2_experts,
                tier0_fc2_experts, tier1_fc2_experts, tier2_fc2_experts, tier3_fc2_experts,
                *rag_tail,
            )
            self._launch_gemm(False, fc2_args, max_live_blocks, active_m, stream, live_rows_ptr)
