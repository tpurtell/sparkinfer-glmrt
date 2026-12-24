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

Each body is the 1-warp-per-N16 4-byte-scale routed INT8 body (``_decode_s8`` + ``a8_rescale``) keyed by a menu
index instead of a tier, so the bits of an expert equal the paired kernel's (the FP32 K1024 order and quantiser
math are identical) while keeping the slot ABI's shared-memory layout independent of the paired class's 8-byte
factored-centre / ``4w x 2 N16`` specialization:

- cooperative routes: a body's ring depth drops (never below 2) until its 1-warp-per-N16 layout fits the class
  budget ``(100 KiB // CTAs) - 1 KiB`` of the route's pinned CTAs/SM (the widest bodies only; C6's
  ``_native_rings``);
- split-K routes: the ring stride is the body's own tile (the paired kernel strides by the pair's widest tile)
  and the ring depth is per code under the same budget.

Width classes (#1053 ticket (p), RESULTS.md section 5, signed off by agy and codex): ``L`` = fq0p5..fq2p5,
``M`` = L + fq3, fq3p5, ``H`` = M + fq4, fq4p5, fq6, ``X`` = H + fq5, fq5p5 (#1193; the other paths have fq5 in class
H already). A layer runs the smallest class holding all its codes.
Routes come from the class's widest tile (:func:`a8r_routes`), and every route is checked for every code of the
menu, so a graph captured for one layer's slots stays valid for any layer the binary serves (DESIGN section 5.2).
Launch bounds are pinned per route from the 1-warp-per-N16 occupancy model (:func:`a8r_route_min_blocks_per_mp`,
via :func:`a8s_route_ctas`), independent of the paired class's own :func:`a8r_paired_launch_shape`.

fq5 and fq5p5 (:data:`A8S_ROW_SUM_CODES`, class X only): ``2q - 2*centre`` reaches 229 and 195, too much for an INT8
weight. Their bodies multiply the raw code, ``u8`` times the INT8 activations, and add ``2 * dot - 2*centre * sum_a``
per K128 block, the exact integer the contract of :mod:`.fitq2_routed_a8_decode` asks for. It is at most
``128 * 127 * 229 = 3722624``, below the ``2^22`` the FP32 conversion holds, for every ``K``: the quantiser gives
``|a| <= 127`` (``|x| <= amax`` and ``inv = fl(127 / amax)``, so ``fl(x * inv)`` rounds to 127 at most), and 128 would
fit too (3751936). ``sum_a``, the block's
row sum, is computed once per route and block while the activations are quantised and stored beside the block scale, so
it depends on nothing but the row. Class X stores 8 B per block for that; classes L, M and H keep the 4 B scale.

The paired class :class:`W4A16MixedTrellisFitqA8Decode` carries the 1- and 2-code fast path (factored-centre 8B
scales, ``4w x 2 N16`` + K256 cooperative slabs, and :func:`a8r_paired_launch_shape`), while this subclass keeps
the 4-byte-scale slot bodies and 1-warp-per-N16 bounds intact (DESIGN-1053 D7).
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
    get_ptr_as_int64,
    ld_global_nc_f32,
    ld_shared_i32,
    ld_shared_u32,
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
from b12x.gemm.trellis_linear._fitq import FITQ_K0, FITQ_K1, _shfl_idx
from b12x.gemm.trellis_linear._fitq2 import FITQ2_CODES, _sel4, fitq2_lane_codes, fitq2_lane_states
from b12x.gemm.trellis_linear._fitq_a8_decode import A8D_SMEM_LIMIT, _f32_bits, _ld_dep_v4, _mul_rn_f32
from b12x.gemm.trellis_linear._fitq_srow import load_srow_pair
from b12x.gemm.trellis_linear._native import add_rn_f32, ld_shared_v2_f32_offset

from .fitq2_routed_a8_decode import (
    A8R_CODES,
    A8R_COOP_BSUB,
    A8R_REFUSED,
    A8R_STAGE_STRIDE,
    A8R_STAGES,
    A8_MAGIC_BITS,
    W4A16MixedTrellisFitqA8Decode,
    _a8r_rescale_factored,
    _cp_async_wait_rem,
    _decode_s8,
    _lane_consts,
    _ld_dep_i32,
    _ld_dep_v2_u32,
    _smem_allocator,
    a8_rescale,
    a8r_coop_stages,
    a8r_kind,
    a8r_route_min_blocks_per_mp,
    a8r_routes,
    imma_m16n8k32_s8,
)
from .kernel import W4A16FusedMoeKernel

A8S_VERSION = 1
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
# Codes whose centre is half a unit off an integer and whose doubled fragment does not fit a byte: their bodies
# multiply the raw ``q`` (``u8``) and take the centre out per K128 block with the row sum of the activations.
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


def a8s_row_sums(slot_class: str) -> bool:
    """Whether the class stores the activations' row sum beside each block scale (8 B instead of 4 B)."""
    return bool(set(A8S_CLASSES[slot_class]) & set(A8S_ROW_SUM_CODES))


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
def a8s_coop_layout(nt: int, tile_words: int, stages: int, row_sums: bool = False) -> tuple[int, int, int, int, int]:
    """``(a_off, asc_off, b_off, stages, total_bytes)`` of a 1-warp-per-N16 4B-scale cooperative slot CTA at a
    given ring depth (matches ``_a8r_legacy_coop_smem_bytes`` when ``stages == a8r_coop_stages(nt, tile_words)``);
    ``row_sums``: 8 B per row and stage (scale, row sum) instead of the 4 B scale."""
    a_off = 128
    asc_off = a_off + stages * (8 * A8R_STAGE_STRIDE)
    b_off = ((asc_off + stages * (64 if row_sums else 32) + 127) // 128) * 128
    b_slab_bytes = 32 * int(nt) * int(tile_words)
    total = ((b_off + stages * b_slab_bytes + 127) // 128) * 128
    return a_off, asc_off, b_off, stages, total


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


def a8s_coop_stages(nt: int, tile_words: int, budget: int, row_sums: bool = False) -> int:
    """Ring depth of one cooperative body under the class budget: its own depth, trimmed (never below 2)."""
    stages = a8r_coop_stages(nt, tile_words)
    while stages > 2 and a8s_coop_layout(nt, tile_words, stages, row_sums)[4] > budget:
        stages -= 1
    return stages


def a8s_split_stages(k: int, nt: int, b_sub: int, tile_words: int, budget: int) -> int:
    """Split-K ring depth of one body: ``min(A8R_STAGES, blocks per sub-warp)``, trimmed (never below 2)."""
    _, bps, _ = a8s_split_parts(k, nt, b_sub)
    stages = min(A8R_STAGES, bps)
    while stages > 2 and a8s_split_bytes(k, nt, b_sub, tile_words, stages) > budget:
        stages -= 1
    return stages


def _route_threads(k: int, nt: int, b_sub: int) -> int:
    if int(b_sub) == A8R_COOP_BSUB:
        return 32 * int(nt)
    return 32 * int(nt) * ((int(k) + 1023) // 1024) * int(b_sub)


def a8s_paired_route_ctas(
    k: int, nt: int, b_sub: int, kind: str, *, sm121: bool, gated: bool, is_fc1: bool,
) -> int:
    """CTAs/SM of ``kind`` on one 1-warp-per-N16 slot GEMM route via :func:`a8r_route_min_blocks_per_mp` (72-register
    cap on the cooperative N64 route, review #3874 I4; independent of paired's :func:`a8r_paired_launch_shape`)."""
    return a8r_route_min_blocks_per_mp(k, nt, b_sub, (_tile_words(kind),))


def a8s_route_ctas(
    slot_class: str, k: int, nt: int, b_sub: int, *, sm121: bool, gated: bool, is_fc1: bool,
) -> int:
    """Pinned CTAs/SM of one GEMM route of a class binary: the best 1-warp-per-N16 residency among the layers the
    class serves (layers whose widest code is one of the class's own codes; ticket (p) section 1, corrected gate)."""
    return max(
        a8s_paired_route_ctas(k, nt, b_sub, kind, sm121=sm121, gated=gated, is_fc1=is_fc1)
        for kind in _class_own_codes(slot_class)
    )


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
    splits = (int(k) + 1023) // 1024
    if int(b_sub) == A8R_COOP_BSUB:
        if nt not in (2, 4, 8) or n16 % nt:
            raise ValueError(f"routed INT8 decode slots {name} route (nt={nt}, cooperative) does not tile its "
                             f"{n16} N16 tiles per projection")
    elif nt not in (1, 2, 4, 8) or b_sub not in (1, 2, 4, 8) or n16 % nt or nt * splits * b_sub > 32:
        raise ValueError(f"routed INT8 decode slots {name} K={k} route (nt={nt}, b_sub={b_sub}) is invalid")
    threads = _route_threads(k, nt, b_sub)
    ctas = a8s_route_ctas(slot_class, k, nt, b_sub, sm121=sm121, gated=gated, is_fc1=is_fc1)
    budget = a8s_budget_bytes(ctas)
    if int(b_sub) == A8R_COOP_BSUB:
        sums = a8s_row_sums(slot_class)
        stages = tuple(a8s_coop_stages(nt, tw, budget, sums) for tw in tws)
        smem = max(a8s_coop_layout(nt, tw, s, sums)[4] for tw, s in zip(tws, stages))
    else:
        stages = tuple(a8s_split_stages(k, nt, b_sub, tw, budget) for tw in tws)
        smem = max(a8s_split_bytes(k, nt, b_sub, tw, s) for tw, s in zip(tws, stages))
    if smem > A8D_SMEM_LIMIT:
        raise ValueError(f"routed INT8 decode slots {name} K={k}: route (nt={nt}, b_sub={b_sub}) needs {smem} B of "
                         f"shared memory (> {A8D_SMEM_LIMIT})")
    return A8sRoute(bool(is_fc1), int(nt), int(b_sub), threads, int(ctas), int(budget), stages, int(smem))


def a8s_routes(hidden: int, intermediate: int, slot_class: str, *, max_rows: int, sm121: bool):
    """Route buckets of a class binary: :func:`a8r_routes` at the class's widest tile (DESIGN section 5.2)."""
    tws = [_tile_words(kind) for kind in A8S_CLASSES[slot_class]]
    return a8r_routes(hidden, intermediate, max_rows=max_rows, sm121=sm121, tile_words=max(tws))


@dsl_user_op
def _a8s_trap(*, loc=None, ip=None):
    """The dispatch tree's default leaf: a slot code outside the class menu (unreachable after bind validation)."""
    llvm.inline_asm(
        None, [], "trap;", "", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _imma_m16n8k32_u8s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, *, loc=None, ip=None):
    """``mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32``: raw codes ``q <= 255`` times INT8 activations.

    PTX ISA 9.5, section 9.7.16.5.14 (``mma``), integer type: for ``.m16n8k32``, ``.atype`` and ``.btype`` are each
    ``.u8`` or ``.s8``; only ``.m16n8k8`` asks for equal types. ``.s32`` accumulators, which wrap without
    ``.satfinite``. sm_80 or higher, so SM120 and SM121. The register fragments (section 9.7.16.5.10) are those of
    ``imma_m16n8k32_s8``."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


# fq5's fine fields. The fine words of lane group ``g`` are ``u0, u1, u2 = F[3g .. 3g+2]``: 3-bit field ``i < 6`` sits at
# bit ``3 * (i & 1)`` of each byte of ``u[i >> 1]``, fields 6 and 7 in the bytes' top bits. A lane of phase ``c`` needs the
# fields ``c`` and ``4 + c``, so two of the three words: ``wa = u[c >> 1]`` and ``wb = u0`` (c = 2) or ``u2``. By ``c``,
# the rotations to the right, one byte each: ``wb`` for field ``4 + c``, ``wa`` for it, ``wa`` for field ``c``.
_FQ5_ROT = (0x000000, 0x030003, 0x000406, 0x030705)
# Which bits of field ``4 + c`` come from ``wb``; the others come from ``wa``.
_FQ5_FROM_WB = (0x07070707, 0x07070707, 0x03030303, 0x06060606)


def _fq5_lane_consts(lane: Int32):
    """Lane constants of :func:`_fq5_u8`: byte offsets of ``C[2g]``, ``wa`` and ``wb`` in a tile, the lane holding
    ``C[2g-1]``, both multipliers, the coarse funnel shift, the packed rotations and the field mask."""
    g, c = lane >> Int32(2), lane & Int32(3)
    fine = Int32(64) + g * Int32(12)
    return (g * Int32(8), fine + (c >> Int32(1)) * Int32(4),
            fine + cutlass.select_(c == Int32(2), Int32(0), Int32(8)), (lane + Int32(28)) & Int32(31),
            _sel4(c, FITQ_K0), _sel4(c, FITQ_K1), Int32(24) - c * Int32(8), _sel4(c, _FQ5_ROT),
            _sel4(c, _FQ5_FROM_WB))


@dsl_user_op
def _fq5_u8(prev, c0, c1, wa, wb, k0, k1, sh, rot, from_wb, *, loc=None, ip=None):
    """Raw ``q = 4 * (hi(x * K0) + lo(x * K0) + lo(x * K1)) + 7 * f`` per byte of the lane's two steps (``hi`` / ``lo``:
    the bytes' nibbles; no carry between bytes, ``q <= 229``): :func:`fitq2_lane_codes` of fq5.

    PTX ISA 9.5: ``shf.r.wrap`` (9.7.9.7) shifts ``[b, a]`` by the low five bits of its count, so ``rot`` needs no masks;
    ``lop3`` table ``0xe4`` (9.7.9.6) is ``(a & c) | (b & ~c)``."""
    lines = ["{ .reg .b32 x, A, t, B, f0, f1, y, s;",
             "shr.u32 s, $10, 16;", "shf.r.wrap.b32 f0, $5, $5, s;", "and.b32 f0, f0, 0x07070707;",
             "shf.r.wrap.b32 f1, $6, $6, $10;", "shr.u32 s, $10, 8;", "shf.r.wrap.b32 y, $5, $5, s;",
             "lop3.b32 f1, f1, y, $11, 0xe4;", "and.b32 f1, f1, 0x07070707;"]
    for step, (coarse, before) in enumerate((("$3", "$2"), ("$4", "$3"))):
        lines += [f"shf.r.wrap.b32 x, {coarse}, {before}, $9;", "mul.lo.u32 A, x, $7;", "mul.lo.u32 B, x, $8;",
                  "shr.u32 t, A, 4;", "and.b32 t, t, 0x0f0f0f0f;", "mad.lo.u32 A, t, 0xfffffff1, A;",
                  "and.b32 B, B, 0x0f0f0f0f;", "add.u32 A, A, B;", "shl.b32 A, A, 2;",
                  f"mad.lo.u32 ${step}, f{step}, 7, A;"]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (prev, c0, c1, wa, wb, k0, k1, sh, rot, from_wb)],
        "\n".join(lines + ["}"]), "=&r,=&r" + ",r" * 10, has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


def _u8_lane_consts(lane: Int32, kind: str):
    return _fq5_lane_consts(lane) if kind == "fq5" else None


def _decode_u8(tile_base: Int32, lane: Int32, consts, kind: str):
    """Raw ``q`` registers (u8x4) of the lane's two steps of the shared tile at ``tile_base``."""
    if kind != "fq5":
        return fitq2_lane_codes(*fitq2_lane_states(tile_base, lane, kind, global_tile=False), lane, kind)
    off_c, off_a, off_b, prev_lane, k0, k1, sh, rot, from_wb = consts
    c0, c1 = ld_shared_v2_u32(tile_base + off_c)
    wa, wb = ld_shared_u32(tile_base + off_a), ld_shared_u32(tile_base + off_b)
    return _fq5_u8(_shfl_idx(c1, prev_lane), c0, c1, wa, wb, k0, k1, sh, rot, from_wb)


# --------------------------------------------------------------------------------------------- kernel
class W4A16MixedTrellisFitqA8DecodeSlots(W4A16MixedTrellisFitqA8Decode):
    """Routed INT8 decode of a FITQ 2.0 layer with up to four slots of runtime codes from one class menu.

    The compiled entry has the slot ABI (``__call__``): per slot ``s`` the six tier pointers
    ``t{s}_{w13,w2,w13_scales,w2_scales,w13_global,w2_global}_ptr``, the counts
    ``tier{s}_{gate,up,fc2}_experts`` and the code ``tier{s}_code``; one ``total_experts = E``."""

    scale_only_entries = True    # classes L, M and H: no body of theirs reads a row sum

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
            routes=routes, live_rows=live_rows, tile_order=tile_order, row_sums=a8s_row_sums(slot_class),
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
                plans[(is_fc1, int(nt), int(b_sub))] = a8s_plan_route(
                    slot_class, kinds, k=k, n16=n16, nt=int(nt), b_sub=int(b_sub), sm121=self.sm121,
                    gated=self.is_gated, is_fc1=is_fc1,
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
            ),
        )

    def route_launches(self) -> tuple[A8sRoute, ...]:
        """GEMM launches in trace order (FC1 buckets, then FC2 buckets): what the compiled functions are."""
        return tuple(
            self.route_plans[(is_fc1, int(nt), int(b_sub))]
            for is_fc1, gemm_routes in ((True, self.fc1_routes), (False, self.fc2_routes))
            for _, (nt, b_sub) in gemm_routes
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
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Balanced uniform-branch tree over ``dispatch_order[lo:hi]``; the default leaf traps."""
        if cutlass.const_expr(hi - lo == 1):
            if code == Int32(self.dispatch_order[lo][0]):
                self._coop_code_tile(
                    self.dispatch_order[lo][1], is_fc1, nt, smem_base, w_base, g_base, a_base, s_base, out_base,
                    proj, local, gate_cnt, group, a_route, a_valid, sc_route, sc_valid, use_evict_first,
                    b_l2_policy, tid, warp, lane,
                )
            else:
                _a8s_trap()
        else:
            mid = (lo + hi) // 2
            if code < Int32(self.dispatch_order[mid][0]):
                self._coop_dispatch(
                    lo, mid, code, is_fc1, nt, smem_base, w_base, g_base, a_base, s_base, out_base, proj, local,
                    gate_cnt, group, a_route, a_valid, sc_route, sc_valid, use_evict_first, b_l2_policy, tid, warp,
                    lane,
                )
            else:
                self._coop_dispatch(
                    mid, hi, code, is_fc1, nt, smem_base, w_base, g_base, a_base, s_base, out_base, proj, local,
                    gate_cnt, group, a_route, a_valid, sc_route, sc_valid, use_evict_first, b_l2_policy, tid, warp,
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
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        lane: Int32,
        warp: Int32,
    ):
        """Balanced uniform-branch tree over ``dispatch_order[lo:hi]``; the default leaf traps."""
        if cutlass.const_expr(hi - lo == 1):
            if code == Int32(self.dispatch_order[lo][0]):
                self._split_code_tile(
                    self.dispatch_order[lo][1], is_fc1, nt, b_sub, smem_base, w_base, g_base, a_base, s_base,
                    out_base, proj, local, gate_cnt, group, route_lane, is_valid, use_evict_first, b_l2_policy,
                    lane, warp,
                )
            else:
                _a8s_trap()
        else:
            mid = (lo + hi) // 2
            if code < Int32(self.dispatch_order[mid][0]):
                self._split_dispatch(
                    lo, mid, code, is_fc1, nt, b_sub, smem_base, w_base, g_base, a_base, s_base, out_base, proj,
                    local, gate_cnt, group, route_lane, is_valid, use_evict_first, b_l2_policy, lane, warp,
                )
            else:
                self._split_dispatch(
                    mid, hi, code, is_fc1, nt, b_sub, smem_base, w_base, g_base, a_base, s_base, out_base, proj,
                    local, gate_cnt, group, route_lane, is_valid, use_evict_first, b_l2_policy, lane, warp,
                )

    # ------------------------------------------------------------------ Mode A body (per menu code)
    @cute.jit
    def _coop_code_tile(
        self,
        ci: cutlass.Constexpr[int],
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
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """#1064's cooperative body for menu code ``ci`` (``_coop_tier_tile``), its ring depth from the route plan."""
        kind = self.kinds[ci]
        tile_words = self.tile_words[ci]
        k, nkb, _, n16_proj, cols = self._gemm_geom(is_fc1)
        stages_ci = self.route_plans[(bool(is_fc1), int(nt), A8R_COOP_BSUB)].stages[ci]
        a_off, asc_off, b_off, stages, _ = a8s_coop_layout(nt, tile_words, stages_ci, self._factored_asc)
        row_sum_code = kind in A8S_ROW_SUM_CODES
        cta_threads = 32 * nt
        tile_bytes = 4 * tile_words
        k16_slab_bytes = nt * tile_bytes
        b_slab_bytes = 8 * k16_slab_bytes
        k16_chunks = k16_slab_bytes // 16
        b_total_chunks = 8 * k16_chunks
        b_passes = (b_total_chunks + cta_threads - 1) // cta_threads

        # Static metadata & weight offsets before griddepcontrol_wait (PDL overlap).
        g = lane >> Int32(2)
        c = lane & Int32(3)
        n16 = group * Int32(nt) + warp
        col = n16 * Int32(16) + g * Int32(2)
        if cutlass.const_expr(is_fc1):
            rs_idx = (
                (proj * gate_cnt + local) * Int32(self.intermediate_size) + col
                if cutlass.const_expr(self.is_gated)
                else local * Int32(self.intermediate_size) + col
            )
        else:
            rs_idx = local * Int32(self.hidden_size) + col
        fa, fb = load_srow_pair(g_base, rs_idx)
        if cutlass.const_expr(self.static_units[ci] is None):
            unit = ld_global_nc_f32(g_base - Int64(4))
        else:
            unit = Float32(self.static_units[ci])

        use_n64_group_slab = self.fitq_n64_major and nt in (4, 8)
        if cutlass.const_expr(use_n64_group_slab):
            group_slab_bytes = 8 * 4 * tile_bytes
            group_chunks = group_slab_bytes // 16
            group_passes = (group_chunks + 127) // 128
            g0_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), group * Int32(nt), tile_words
            )
            b_k128_stride_bytes = Int64(group_slab_bytes)
            if cutlass.const_expr(nt == 8):
                # Routes tile n16_proj by nt (a8s_plan_route), so both N64 groups of an N128 CTA exist.
                ng_stride_bytes = Int64(k // 16) * Int64(4 * tile_bytes)
                g_idx = tid >> Int32(7)
                g_tid = tid & Int32(127)
                b_group_base = (
                    g0_base + g_idx.to(Int64) * ng_stride_bytes + (g_tid * Int32(16)).to(Int64)
                )
                b_group_smem_off = g_idx * Int32(group_slab_bytes) + g_tid * Int32(16)
                b_warp_off = (
                    (warp >> Int32(2)) * Int32(group_slab_bytes)
                    + (warp & Int32(3)) * Int32(tile_bytes)
                )
            else:
                g_tid = tid
                b_group_base = g0_base + (tid * Int32(16)).to(Int64)
                b_group_smem_off = tid * Int32(16)
                b_warp_off = warp * Int32(tile_bytes)
        else:
            b_tile_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), group * Int32(nt), tile_words
            )
            b_k16_stride_bytes = (
                Int64(4 * tile_bytes)
                if cutlass.const_expr(self.fitq_n64_major)
                else Int64(n16_proj) * Int64(tile_bytes)
            )
            b_k128_stride_bytes = Int64(8) * b_k16_stride_bytes

            # Hoist zero-division per-pass Int64 offsets for the K128 x (nt*16) B-slab.
            b_hoisted_offs = cute.make_rmem_tensor((b_passes,), Int64)
            for p in cutlass.range_constexpr(b_passes):
                ch = tid + Int32(p * cta_threads)
                if cutlass.const_expr((p + 1) * cta_threads <= b_total_chunks):
                    k16 = ch // Int32(k16_chunks)
                    col_ch = ch - k16 * Int32(k16_chunks)
                    b_hoisted_offs[p] = k16.to(Int64) * b_k16_stride_bytes + (col_ch * Int32(16)).to(Int64)
                else:
                    pass_rem = b_total_chunks - p * cta_threads
                    if tid < Int32(pass_rem):
                        k16 = ch // Int32(k16_chunks)
                        col_ch = ch - k16 * Int32(k16_chunks)
                        b_hoisted_offs[p] = k16.to(Int64) * b_k16_stride_bytes + (col_ch * Int32(16)).to(Int64)
                    else:
                        b_hoisted_offs[p] = Int64(0)

        consts = _u8_lane_consts(lane, kind) if row_sum_code else _lane_consts(lane, kind)

        # Stage-0 cold weight fetch starts BEFORE griddepcontrol_wait (overlaps with rot_quant / act_quant).
        if cutlass.const_expr(use_n64_group_slab):
            self._issue_coop_b_slab_n64(
                Int32(0), g_tid, b_group_base, b_group_smem_off,
                b_off, b_slab_bytes, group_chunks, group_passes,
                use_evict_first, b_l2_policy, smem_base,
            )
        else:
            self._issue_coop_b_slab(
                Int32(0), tid, b_tile_base, b_hoisted_offs,
                b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                use_evict_first, b_l2_policy, smem_base,
            )
        cute.arch.griddepcontrol_wait()
        self._issue_coop_a_slab(
            Int32(0), Int32(0), tid, a_base, s_base, a_route, a_valid, sc_route, sc_valid,
            k, nkb, smem_base, a_off, asc_off, nt,
        )
        cute.arch.cp_async_commit_group()

        pre = min(stages - 1, nkb)
        for s in cutlass.range_constexpr(1, pre):
            if cutlass.const_expr(use_n64_group_slab):
                self._issue_coop_b_slab_n64(
                    Int32(s), g_tid, b_group_base + Int64(s) * b_k128_stride_bytes, b_group_smem_off,
                    b_off, b_slab_bytes, group_chunks, group_passes,
                    use_evict_first, b_l2_policy, smem_base,
                )
            else:
                self._issue_coop_b_slab(
                    Int32(s), tid, b_tile_base + Int64(s) * b_k128_stride_bytes, b_hoisted_offs,
                    b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                    use_evict_first, b_l2_policy, smem_base,
                )
            self._issue_coop_a_slab(
                Int32(s), Int32(s), tid, a_base, s_base, a_route, a_valid, sc_route, sc_valid,
                k, nkb, smem_base, a_off, asc_off, nt,
            )
            cute.arch.cp_async_commit_group()

        a_lane_off = g * Int32(A8R_STAGE_STRIDE) + c * Int32(32)
        grand0 = Float32(0.0)
        grand1 = Float32(0.0)
        grand2 = Float32(0.0)
        grand3 = Float32(0.0)
        split0 = Float32(0.0)
        split1 = Float32(0.0)
        split2 = Float32(0.0)
        split3 = Float32(0.0)
        magic = Uint32(A8_MAGIC_BITS)
        cur_stage = Int32(0)
        next_stage = Int32(stages - 1)

        # Main K128 loop: 1 barrier per slab, race-free for every stages >= 2 and nkb >= 1.
        for kb in cutlass.range(nkb, unroll=1):
            rem_kb = Int32(nkb - 1) - kb
            if rem_kb > Int32(stages - 2):
                rem_kb = Int32(stages - 2)
            _cp_async_wait_rem(rem_kb, stages - 2)
            cute.arch.sync_threads()

            next_kb = kb + Int32(stages - 1)
            if next_kb < Int32(nkb):
                if cutlass.const_expr(use_n64_group_slab):
                    self._issue_coop_b_slab_n64(
                        next_stage, g_tid, b_group_base + next_kb.to(Int64) * b_k128_stride_bytes,
                        b_group_smem_off, b_off, b_slab_bytes, group_chunks, group_passes,
                        use_evict_first, b_l2_policy, smem_base,
                    )
                else:
                    self._issue_coop_b_slab(
                        next_stage, tid, b_tile_base + next_kb.to(Int64) * b_k128_stride_bytes, b_hoisted_offs,
                        b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                        use_evict_first, b_l2_policy, smem_base,
                    )
                self._issue_coop_a_slab(
                    next_kb, next_stage, tid, a_base, s_base, a_route, a_valid, sc_route, sc_valid,
                    k, nkb, smem_base, a_off, asc_off, nt,
                )
                cute.arch.cp_async_commit_group()

            a_rd = smem_base + Int32(a_off) + cur_stage * Int32(8 * A8R_STAGE_STRIDE) + a_lane_off
            x0, x1, x2, x3 = ld_shared_v4_u32(a_rd)
            x4, x5, x6, x7 = ld_shared_v4_u32(a_rd + Int32(16))
            xs = (x0, x1, x2, x3, x4, x5, x6, x7)
            if cutlass.const_expr(self._factored_asc):
                s0_bits, sum_a0, s1_bits, sum_a1 = ld_shared_v4_u32(
                    smem_base + Int32(asc_off) + cur_stage * Int32(64) + c * Int32(16)
                )
                s0, s1 = u32_as_f32(s0_bits), u32_as_f32(s1_bits)
            else:
                s0, s1 = ld_shared_v2_f32_offset(
                    smem_base + Int32(asc_off) + cur_stage * Int32(32) + c * Int32(8), 0
                )

            if cutlass.const_expr(self.fitq_n64_major and nt == 8):
                b_warp_base = (
                    smem_base
                    + Int32(b_off)
                    + cur_stage * Int32(b_slab_bytes)
                    + b_warp_off
                )
                b_row_stride = 4 * tile_bytes
            else:
                b_warp_base = (
                    smem_base
                    + Int32(b_off)
                    + cur_stage * Int32(b_slab_bytes)
                    + warp * Int32(tile_bytes)
                )
                b_row_stride = k16_slab_bytes
            if cutlass.const_expr(row_sum_code):
                acc0, acc1, acc2, acc3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                for jj in cutlass.range_constexpr(4):
                    w0_0, w0_1 = _decode_u8(b_warp_base + Int32((2 * jj) * b_row_stride), lane, consts, kind)
                    w1_0, w1_1 = _decode_u8(b_warp_base + Int32((2 * jj + 1) * b_row_stride), lane, consts, kind)
                    acc0, acc1, acc2, acc3 = _imma_m16n8k32_u8s8(
                        acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, xs[2 * jj], xs[2 * jj + 1],
                    )
                split0, split1, split2, split3 = _a8r_rescale_factored(
                    split0, split1, split2, split3, acc0, acc1, acc2, acc3, s0_bits, sum_a0, s1_bits, sum_a1,
                    FITQ2_CODES[kind].centre2,
                )
            else:
                acc0, acc1, acc2, acc3 = magic, magic, magic, magic
                for jj in cutlass.range_constexpr(4):
                    w0_0, w0_1 = _decode_s8(
                        b_warp_base + Int32((2 * jj) * b_row_stride), lane, consts, kind
                    )
                    w1_0, w1_1 = _decode_s8(
                        b_warp_base + Int32((2 * jj + 1) * b_row_stride), lane, consts, kind
                    )
                    acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(
                        acc0, acc1, acc2, acc3,
                        w0_0, w0_1, w1_0, w1_1,
                        xs[2 * jj], xs[2 * jj + 1],
                    )
                split0 = a8_rescale(split0, acc0, s0)
                split1 = a8_rescale(split1, acc1, s1)
                split2 = a8_rescale(split2, acc2, s0)
                split3 = a8_rescale(split3, acc3, s1)

            if (kb & Int32(7)) == Int32(7) or kb == Int32(nkb - 1):
                grand0 = add_rn_f32(grand0, split0)
                grand1 = add_rn_f32(grand1, split1)
                grand2 = add_rn_f32(grand2, split2)
                grand3 = add_rn_f32(grand3, split3)
                split0 = Float32(0.0)
                split1 = Float32(0.0)
                split2 = Float32(0.0)
                split3 = Float32(0.0)
            if cutlass.const_expr(stages in (2, 4)):
                cur_stage = (cur_stage + Int32(1)) & Int32(stages - 1)
                next_stage = (next_stage + Int32(1)) & Int32(stages - 1)
            else:
                cur_stage = cutlass.select_(cur_stage + Int32(1) < Int32(stages), cur_stage + Int32(1), Int32(0))
                next_stage = cutlass.select_(next_stage + Int32(1) < Int32(stages), next_stage + Int32(1), Int32(0))

        # Epilogue: identical FP32 -> FP16 store to tests/_reference/fitq2_routed_a8_decode.py.
        fa_u = _mul_rn_f32(fa, unit)
        fb_u = _mul_rn_f32(fb, unit)
        out_col = col
        if cutlass.const_expr(is_fc1 and self.is_gated):
            out_col = proj * Int32(self.intermediate_size) + col
        v0 = ld_shared_i32(smem_base + Int32(32) + (c * Int32(2)) * Int32(4))
        v1 = ld_shared_i32(smem_base + Int32(32) + (c * Int32(2) + Int32(1)) * Int32(4))
        if v0 != Int32(0):
            r0 = ld_shared_i32(smem_base + (c * Int32(2)) * Int32(4))
            st_global_u32(
                out_base + (Int64(r0) * Int64(cols) + Int64(out_col)) * Int64(2),
                pack_f32x2_to_f16x2(_mul_rn_f32(grand0, fa_u), _mul_rn_f32(grand2, fb_u)),
            )
        if v1 != Int32(0):
            r1 = ld_shared_i32(smem_base + (c * Int32(2) + Int32(1)) * Int32(4))
            st_global_u32(
                out_base + (Int64(r1) * Int64(cols) + Int64(out_col)) * Int64(2),
                pack_f32x2_to_f16x2(_mul_rn_f32(grand1, fa_u), _mul_rn_f32(grand3, fb_u)),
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
                    if v_any != Int32(0):
                        a_route = Int32(0)
                        a_valid = Int32(0)
                        sc_route = Int32(0)
                        sc_valid = Int32(0)
                        if tid < Int32(64):
                            rr = tid >> Int32(3)
                            a_route = ld_shared_i32(smem_base + rr * Int32(4))
                            a_valid = ld_shared_i32(smem_base + Int32(32) + rr * Int32(4))
                        if cutlass.const_expr(nt == 2 or self._factored_asc):
                            if tid < Int32(8):
                                sc_route = ld_shared_i32(smem_base + tid * Int32(4))
                                sc_valid = ld_shared_i32(smem_base + Int32(32) + tid * Int32(4))
                        else:
                            if tid >= Int32(64) and tid < Int32(72):
                                rr = tid - Int32(64)
                                sc_route = ld_shared_i32(smem_base + rr * Int32(4))
                                sc_valid = ld_shared_i32(smem_base + Int32(32) + rr * Int32(4))

                        use_evict_first = Int32(1)
                        if rb + Int32(1) < actual_blocks:
                            if _ld_dep_i32(blk_exp_base + Int64(rb + Int32(1)) * Int64(4)) == combined:
                                use_evict_first = Int32(0)
                        if rb > Int32(0):
                            if _ld_dep_i32(blk_exp_base + Int64(rb - Int32(1)) * Int64(4)) == combined:
                                use_evict_first = Int32(0)
                        b_l2_policy = create_l2_evict_first_policy()

                        a_base, s_base = self._a_bases(is_fc1, proj, a_q, a_scale)
                        out_base = get_ptr_as_int64(out, Int64(0))
                        self._coop_dispatch(
                            0, len(self.dispatch_order), code, is_fc1, nt, smem_base, w_base, g_base, a_base,
                            s_base, out_base, proj, local, gate_cnt, group, a_route, a_valid, sc_route, sc_valid,
                            use_evict_first, b_l2_policy, tid, warp, lane,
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

    # ------------------------------------------------------------------ Mode B body (per menu code)
    @cute.jit
    def _rescale_code(
        self, ci: cutlass.Constexpr, total: cute.Tensor, acc0: Uint32, acc1: Uint32, acc2: Uint32, acc3: Uint32,
        s_row0: Int64, s_row1: Int64, kb: Int32,
    ):
        """Add one K128 block of menu code ``ci`` to the split totals, its scales (and row sums) read by row."""
        if cutlass.const_expr(not self._factored_asc):
            self._rescale(total, acc0, acc1, acc2, acc3, s_row0, s_row1, kb)
        else:
            s0_bits, sum_a0 = _ld_dep_v2_u32(s_row0 + Int64(kb) * Int64(8))
            s1_bits, sum_a1 = _ld_dep_v2_u32(s_row1 + Int64(kb) * Int64(8))
            row_sum_code = self.kinds[ci] in A8S_ROW_SUM_CODES
            self._rescale_loaded(
                total, acc0, acc1, acc2, acc3, s0_bits, sum_a0, s1_bits, sum_a1, row_sum_code,
                FITQ2_CODES[self.kinds[ci]].centre2 if row_sum_code else 0,
            )

    @cute.jit
    def _split_code_tile(
        self,
        ci: cutlass.Constexpr,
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
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        lane: Int32,
        warp: Int32,
    ):
        """#1064's split-K body for menu code ``ci`` (``_split_tier_tile``): the ring strides by the code's own tile
        and its depth comes from the route plan."""
        kind = self.kinds[ci]
        row_sum_code = kind in A8S_ROW_SUM_CODES
        asc_bytes = 8 if self._factored_asc else 4
        tile_words = self.tile_words[ci]
        k, nkb, splits, _, cols = self._gemm_geom(is_fc1)
        bps = 8 // b_sub
        stages = self.route_plans[(bool(is_fc1), int(nt), int(b_sub))].stages[ci]
        rem = 8 - bps
        blk_bytes = 32 * tile_words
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
        consts = _u8_lane_consts(lane, kind) if row_sum_code else _lane_consts(lane, kind)

        col = n16 * Int32(16) + g * Int32(2)
        if cutlass.const_expr(is_fc1):
            rs_idx = (
                (proj * gate_cnt + local) * Int32(self.intermediate_size) + col
                if cutlass.const_expr(self.is_gated)
                else local * Int32(self.intermediate_size) + col
            )
        else:
            rs_idx = local * Int32(self.hidden_size) + col
        fa, fb = load_srow_pair(g_base, rs_idx)
        if cutlass.const_expr(self.static_units[ci] is None):
            unit = ld_global_nc_f32(g_base - Int64(4))
        else:
            unit = Float32(self.static_units[ci])

        kb0 = split * Int32(8) + sub * Int32(bps)
        if cutlass.const_expr(self.fitq_n64_major):
            n16_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), n16, tile_words
            )
            for b in cutlass.range_constexpr(stages):
                self._stage_block_split_n64(
                    ring + Int32(b * blk_bytes), n16_base, kb0 + Int32(b), lane, nkb,
                    tile_words, use_evict_first, b_l2_policy,
                )
        else:
            for b in cutlass.range_constexpr(stages):
                self._stage_block_split(
                    ring + Int32(b * blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                    kb0 + Int32(b), n16, lane, nkb, tile_words, use_evict_first, b_l2_policy,
                )
        cute.arch.griddepcontrol_wait()
        row_b = cute.arch.shuffle_sync(route_lane, g)
        row_0 = cute.arch.shuffle_sync(route_lane, c * Int32(2))
        row_1 = cute.arch.shuffle_sync(route_lane, c * Int32(2) + Int32(1))
        a_row = a_base + Int64(row_b) * Int64(k) + Int64(c * Int32(32))
        s_row0 = s_base + Int64(row_0) * Int64(asc_bytes * nkb)
        s_row1 = s_base + Int64(row_1) * Int64(asc_bytes * nkb)
        total = cute.make_rmem_tensor((4,), Float32)
        total.fill(Float32(0.0))
        magic = Uint32(A8_MAGIC_BITS)

        for b in cutlass.range_constexpr(bps):
            kb = kb0 + Int32(b)
            cute.arch.cp_async_wait_group(min(b + stages, bps) - b - 1)
            cute.arch.sync_warp()
            if kb < Int32(nkb):
                slot = ring + Int32((b % stages) * blk_bytes)
                a_blk = a_row + Int64(kb) * Int64(128)
                x0, x1, x2, x3 = _ld_dep_v4(a_blk)
                x4, x5, x6, x7 = _ld_dep_v4(a_blk + Int64(16))
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                if cutlass.const_expr(row_sum_code):
                    acc0, acc1, acc2, acc3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    for jj in cutlass.range_constexpr(4):
                        w0_0, w0_1 = _decode_u8(slot + Int32((2 * jj) * 4 * tile_words), lane, consts, kind)
                        w1_0, w1_1 = _decode_u8(slot + Int32((2 * jj + 1) * 4 * tile_words), lane, consts, kind)
                        acc0, acc1, acc2, acc3 = _imma_m16n8k32_u8s8(
                            acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, xs[2 * jj], xs[2 * jj + 1]
                        )
                else:
                    acc0, acc1, acc2, acc3 = magic, magic, magic, magic
                    for jj in cutlass.range_constexpr(4):
                        w0_0, w0_1 = _decode_s8(slot + Int32((2 * jj) * 4 * tile_words), lane, consts, kind)
                        w1_0, w1_1 = _decode_s8(slot + Int32((2 * jj + 1) * 4 * tile_words), lane, consts, kind)
                        acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(
                            acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, xs[2 * jj], xs[2 * jj + 1]
                        )
                if cutlass.const_expr(b_sub == 1):
                    self._rescale_code(ci, total, acc0, acc1, acc2, acc3, s_row0, s_row1, kb)
                else:
                    if sub == Int32(0):
                        self._rescale_code(ci, total, acc0, acc1, acc2, acc3, s_row0, s_row1, kb)
                    else:
                        slot_idx = (j * Int32(splits) + split) * Int32(rem) + (sub - Int32(1)) * Int32(bps) + Int32(b)
                        st_shared_v4_u32(smem_lane + slot_idx * Int32(512), acc0, acc1, acc2, acc3)
            cute.arch.sync_warp()
            if cutlass.const_expr(b + stages < bps):
                if cutlass.const_expr(self.fitq_n64_major):
                    self._stage_block_split_n64(
                        ring + Int32((b % stages) * blk_bytes), n16_base, kb0 + Int32(b + stages),
                        lane, nkb, tile_words, use_evict_first, b_l2_policy,
                    )
                else:
                    self._stage_block_split(
                        ring + Int32((b % stages) * blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                        kb0 + Int32(b + stages), n16, lane, nkb, tile_words, use_evict_first, b_l2_policy,
                    )

        if cutlass.const_expr(b_sub > 1):
            cute.arch.sync_threads()
            if sub == Int32(0):
                for b_rem in cutlass.range_constexpr(rem):
                    kb_rem = split * Int32(8) + Int32(bps + b_rem)
                    if kb_rem < Int32(nkb):
                        slot_idx = (j * Int32(splits) + split) * Int32(rem) + Int32(b_rem)
                        r0, r1, r2, r3 = ld_shared_v4_u32(smem_lane + slot_idx * Int32(512))
                        self._rescale_code(ci, total, r0, r1, r2, r3, s_row0, s_row1, kb_rem)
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
                            b_l2_policy = create_l2_evict_first_policy()
                            a_base, s_base = self._a_bases(is_fc1, proj, a_q, a_scale)
                            out_base = get_ptr_as_int64(out, Int64(0))
                            self._split_dispatch(
                                0, len(self.dispatch_order), code, is_fc1, nt, b_sub, smem_base, w_base, g_base,
                                a_base, s_base, out_base, proj, local, gate_cnt, group, route_lane, is_valid,
                                use_evict_first, b_l2_policy, lane, warp,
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
        _, _, splits, n16_proj, _ = self._gemm_geom(is_fc1)
        proj_mult = 2 if (is_fc1 and self.is_gated) else 1
        grid_x = proj_mult * (n16_proj // nt)
        plan = self.route_plans[(bool(is_fc1), int(nt), int(b_sub))]
        if cutlass.const_expr(b_sub == A8R_COOP_BSUB):
            self.gemm_coop_kernel(is_fc1, *args, active_m, nt, live_rows_ptr).launch(
                grid=(grid_x, max_live_blocks, 1),
                block=(32 * nt, 1, 1),
                stream=stream,
                min_blocks_per_mp=plan.ctas,
                use_pdl=True,
            )
        else:
            self.gemm_split_kernel(is_fc1, *args, active_m, nt, b_sub, live_rows_ptr).launch(
                grid=(grid_x, max_live_blocks, 1),
                block=(32 * nt * splits * b_sub, 1, 1),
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
            )
            self._launch_gemm(True, fc1_args, max_live_blocks, active_m, stream, live_rows_ptr)

            act_ctas = (live_routes * Int32(self.nkb_i) + Int32(1)) // Int32(2)
            self.act_quant_kernel(
                fc1, activated, rotation_up, intermediate_rotations, raw_topk_ids,
                global_to_combined, route_num_experts, total_experts, active_m, live_rows_ptr,
            ).launch(grid=(act_ctas, 1, 1), block=(64, 1, 1), stream=stream, use_pdl=True)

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
