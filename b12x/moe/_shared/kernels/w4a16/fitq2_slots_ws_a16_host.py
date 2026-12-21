"""Host side of the WS A16 prefill on the FITQ 2.0 slot ABI (#1053 ticket (e)): compile, bind, buffers, run, dispatch.

The kernel is :mod:`.fitq2_slots_ws_a16` (generated). The ABI is ticket (b)'s (:mod:`.fitq2_slots`, DESIGN-1053
section 1.4(i)): all four slots bound, absent slots on the shared sentinel guard with code 0 and zero counts, one
``total_experts = E`` for descriptors (``3 x E``) and rotations. :func:`.fitq2_slots.compile_fitq2_slots` delegates
here for ``activations="a16", warp_specialized=True``.

Entry points:

- :func:`compile_fitq2_slots_ws_a16`: one class binary per (arch, geometry, width class, tile order, planner options);
- :func:`bind_ws_a16_slots`: the section 1.4(i) binding of one layer (host validation, fails closed);
- :func:`make_ws_a16_slot_buffers`, :func:`run_bound_ws_a16_slots`: the paired WS A16 program's buffers and launch
  sequence (route pack, FC1, activation, FC2, top-k sum);
- :func:`fitq2_slots_ws_a16_dispatch`: the default kernel of a WS A16 prefill layer (general unless a measured cell
  is confirmed slower than the paired / flat program, TJ Ask #336);
- :func:`bench_backend`: the ``a16p`` backend of ``benchmarks/bench_fitq2_general.py`` (``--general
  b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16_host:bench_backend``).

The slot path stays opt-in (no default route changes) until the switch-over, ticket (g).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.compiler import OptLevel
from cutlass.cutlass_dsl import Int32

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.moe._shared.kernels.activations import (
    is_gated_moe_activation,
    normalize_moe_activation,
    normalize_swiglu_limit_for_activation,
)
from b12x.moe._shared.trellis_codebooks import (
    FITQ,
    FITQ_Q_WIDTHS,
    fitq2_routed_layout_tag,
    normalize_fitq2_tile_order,
    normalize_mixed_codebook,
)

from .fitq2_slots import (
    FITQ2_CODE_LADDER,
    SLOT_COUNT,
    FitqSlotsBinding,
    FitqSlotsCompileResult,
    check_slot_buffers,
    slot_buffer_spec,
    slot_sentinel,
    validate_abi_slots,
)
from .fitq2_slots_ws_a16 import (
    WS16S_ABSENT_CODE,
    WS16S_CLASSES,
    WS16S_VERSION,
    FitqWsA16Slots,
    ws16s_canonical_kind,
    ws16s_class_for,
    ws16s_class_menu,
    ws16s_marker_kind,
)
from .host import max_packed_route_slots
from .k4_mul1_policy import resolve_k4_mul1_ws_policy
from .kernel import W4A16FusedMoeKernel, _cutlass_element_dtype, _fake_m_for_specialization, pack_topk_routes_by_expert
from .mixed_trellis_ws import ws_prerotate_default

PATH = "a16_prefill"
_CACHE: dict[tuple[object, ...], FitqSlotsCompileResult] = {}
# Planner options the WS A16 slot class takes only at the value given (the paired WS A16 FITQ Q program's).
_FIXED_OPTIONS = {
    "direct_topk_routes": False, "broadcast_suh": False, "broadcast_svh": False, "paired_boundary": None,
    "compact_weights": False, "token_major_rotation": False, "fused_input_rotation": False, "input_format": "bf16",
    "fc2_dtype": "fp16", "decode_schedule": None, "a8_schedule": None, "ws_accum_bits": None,
    "ws_shared_fc1_rotation": False, "row_addresses": False, "ling_fixed64": False, "force_blocks_per_sm": None,
    "_kimi_tp6_override": None, "_k4_decode_override": None, "_mul1_routed_decode_override": None,
    "_sm121_mul1_routed_decode_override": None, "a8_decode": False, "live_rows": False,
}


def ws16s_prerotate_default(*, size_m: int, hidden_size: int, intermediate_size: int, top_k: int, activation: str,
                            has_swiglu_limit: bool, moe_block_size: int, capability=None) -> bool:
    """Whether a class binary hoists FC1's input rotation: the choice the stock WS policy measured for flat FITQ Q
    programs (``tier0_bits == tier1_bits``).

    On SM120 the stock policy moves the rotation into the FC1 tiles for flat Qwen4 programs from capacity 2048, and
    keeps the hoist for flat GLM Flash ones; the paired programs miss both and run about 7% slower there (#1053 (e),
    bench (f) #31588). The choice depends on the shape only, never on the codes, and the two forms are bit-identical.
    SM121 has no flat-only rule."""
    policy = resolve_k4_mul1_ws_policy(
        hidden_size=int(hidden_size), intermediate_size=int(intermediate_size), top_k=int(top_k), tier0_bits=2,
        tier1_bits=2, codebook=FITQ, activation=str(activation), has_swiglu_limit=bool(has_swiglu_limit),
        compact_weights=False, row_addresses=False, ws_wire=False, activations="a16", capacity=int(size_m),
        block=int(moe_block_size), fitq_q=True, capability=capability,
    )
    if policy.override_prerotate is not None:
        return bool(policy.override_prerotate)
    return ws_prerotate_default(False, "a16", capability)


def fitq2_code_menu_mask_ws_a16(markers: Sequence[int]) -> int:
    """Bitmask of a WS A16 menu over :data:`.fitq2_slots.FITQ2_CODE_LADDER` (the bridge info's ``fitq_code_menu``)."""
    mask = 0
    for m in markers:
        mask |= 1 << FITQ2_CODE_LADDER.index(ws16s_marker_kind(m))
    return mask


@dataclass(frozen=True)
class FitqWsA16SlotsCompileResult(FitqSlotsCompileResult):
    """A WS A16 prefill class binary's launch metadata (:class:`.fitq2_slots.FitqSlotsCompileResult` plus the WS
    schedule the binary was built with)."""

    ws_dynamic: bool = False
    ws_stages: tuple[int, int] = (0, 0)
    ws_gather_scales: bool = False


# ----------------------------------------------------------------------------------------------- compile
def compile_fitq2_slots_ws_a16(
    *,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    route_num_experts: int,
    max_m_blocks: int,
    sms: int,
    max_shared_mem: int,
    force_tile_config: tuple[int, int, int, int],
    tier_bits: Sequence[int] | None = None,
    slot_class: str | None = None,
    trellis_codebook: str | int = FITQ,
    fitq_srow_bytes: int = 2,
    tile_order: str | None = None,
    fitq_n64_major: bool | None = None,
    swiglu_limit: float | None = None,
    activation: str = "silu",
    moe_block_size: int = 64,
    rotation_input_dtype: str = "bf16",
    full_rotation_output_dtype: str = "fp32",
    route_ids_dtype: torch.dtype = torch.int32,
    workspace_sms: int | None = None,
    activations: str = "a16",
    warp_specialized: bool = True,
    ws_dynamic_tiles: bool = False,
    ws_input_stages: int | None = None,
    ws_prerotate: bool | None = None,
    **options,
) -> FitqWsA16SlotsCompileResult:
    """Compile the WS A16 prefill class binary serving layers with up to four codes of one class menu.

    ``tier_bits`` (1..4 FITQ 2.0 markers) picks the smallest class holding them; ``slot_class`` (``"L"``, ``"M"``,
    ``"H"``) names it directly; given both, the codes must lie in that class. ``route_num_experts`` is the layer's
    ``E`` (the descriptor and rotation stride, D10). The other planner options are the paired WS A16 program's."""
    if activations != "a16" or not warp_specialized:
        raise ValueError("the WS A16 prefill slot class needs activations='a16' and warp_specialized=True")
    options.pop("tier0_num_experts", None)
    options.pop("tier1_num_experts", None)
    for name, value in options.items():
        if name not in _FIXED_OPTIONS:
            raise TypeError(f"WS A16 prefill slots: unexpected option {name!r}")
        if value != _FIXED_OPTIONS[name]:
            raise ValueError(f"WS A16 prefill slots do not support {name}={value!r}")
    if normalize_mixed_codebook(trellis_codebook) != FITQ:
        raise ValueError("WS A16 prefill slots require the FITQ codebook")
    activation = normalize_moe_activation(activation)
    is_gated = is_gated_moe_activation(activation)
    if not is_gated:
        swiglu_limit = normalize_swiglu_limit_for_activation(activation, swiglu_limit)
    tile_order = normalize_fitq2_tile_order(tile_order, fitq_n64_major=fitq_n64_major)
    if int(moe_block_size) not in (16, 32, 64):
        raise ValueError("WS A16 prefill slots need 16, 32 or 64-row route blocks")
    if type(fitq_srow_bytes) is not int or fitq_srow_bytes not in (2, 4):
        raise ValueError("fitq_srow_bytes must be 2 or 4")
    if tile_order != "input_major" and (int(hidden_size) % 64 or int(intermediate_size) % 64):
        raise ValueError("FITQ 2.0 tile_order='n64_major' requires hidden and intermediate sizes divisible by 64")
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("mixed Trellis route IDs must be int32 or int64")
    if rotation_input_dtype != "bf16" or full_rotation_output_dtype not in ("fp32", "bf16"):
        raise ValueError("WS A16 prefill slots take bf16 input and an fp32 or bf16 output")
    if tier_bits is not None:
        tier_bits = tuple(int(b) for b in tier_bits)
        if not 1 <= len(tier_bits) <= SLOT_COUNT:
            raise ValueError(f"the slot ABI holds 1..{SLOT_COUNT} codes per layer, got {len(tier_bits)}")
        kinds = [ws16s_canonical_kind(b, "compile_fitq2_slots_ws_a16 tier_bits") for b in tier_bits]
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"slot codes must be distinct, got {tier_bits}")
        need = ws16s_class_for(tier_bits)
        if slot_class is None:
            slot_class = need
        elif slot_class not in WS16S_CLASSES or set(kinds) - set(WS16S_CLASSES[slot_class]):
            raise ValueError(f"codes {tier_bits} are not all in class {slot_class!r}")
    elif slot_class is None:
        raise ValueError("compile_fitq2_slots_ws_a16 needs tier_bits or slot_class")
    menu = ws16s_class_menu(slot_class)
    if ws_prerotate is None:
        ws_prerotate = ws16s_prerotate_default(
            size_m=size_m, hidden_size=hidden_size, intermediate_size=intermediate_size, top_k=top_k,
            activation=activation, has_swiglu_limit=swiglu_limit is not None, moe_block_size=moe_block_size)
    from .mixed_trellis import _descriptor_bits

    route_num_experts = int(route_num_experts)
    descriptor_bits = _descriptor_bits(route_num_experts)
    fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = (int(v) for v in force_tile_config)
    # compile_mixed_trellis: unequal or 192-wide N tiles ride ws_tile_n; the tier GEMMs keep 128.
    ws_tile_n = None
    if fc1_tile_n != fc2_tile_n or 192 in (fc1_tile_n, fc2_tile_n):
        ws_tile_n = (fc1_tile_n, fc2_tile_n)
        fc1_tile_n = fc2_tile_n = 128

    def make_kernel(num_experts: int, marker: int) -> W4A16FusedMoeKernel:
        # compile_mixed_trellis's make_kernel for the WS A16 tiers (FC2 shares the FC1 route block).
        return W4A16FusedMoeKernel(
            size_m=size_m, hidden_size=hidden_size, intermediate_size=intermediate_size, num_experts=num_experts,
            top_k=top_k, activation=activation, swiglu_limit=swiglu_limit, apply_router_weight_on_input=False,
            zero_fc2_output=False, fc1_tile_n=fc1_tile_n, fc1_tile_k=fc1_tile_k, fc2_tile_n=fc2_tile_n,
            fc2_tile_k=fc2_tile_k, moe_block_size=moe_block_size, max_m_blocks=max_m_blocks,
            fc2_moe_block_size=moe_block_size, fc2_schedule_route_block_factor=1, element_dtype="fp16",
            fc2_dtype="fp16", weight_layout="trellis_t256", scale_format="e4m3_k32", w13_layout="trellis_t256_proj",
            trellis_bits=int(marker), trellis_codebook=FITQ, mixed_fitq_row_scales=True,
            fitq_srow_bytes=fitq_srow_bytes, tile_order=tile_order, intermediate_rotation=True, full_rotation=True,
            workspace_sms=workspace_sms, rotation_input_dtype=rotation_input_dtype, broadcast_suh=False,
            direct_topk_routes=False, schedule_whole_tiles=True, fused_input_rotation=False,
            activation_output_a8=False,
        )

    # Expert counts are runtime data: the paired constructor's driver/tier count check sees E = E + 0 placeholders.
    menu_tiers = tuple(make_kernel(route_num_experts, m) for m in menu)
    driver = make_kernel(2 * route_num_experts, menu[0])
    kernel = FitqWsA16Slots(
        driver=driver, menu_tiers=menu_tiers, slot_class=slot_class, max_shared_mem=int(max_shared_mem),
        descriptor_bits=descriptor_bits, ws_tile_n=ws_tile_n, input_stages=ws_input_stages,
        dynamic_tiles=bool(ws_dynamic_tiles), prerotate=ws_prerotate,
    )
    if kernel.shared_words * 4 > int(max_shared_mem):
        raise ValueError(f"WS A16 slot class {slot_class} needs {kernel.shared_words * 4} B of shared memory "
                         f"(device limit {int(max_shared_mem)})")
    device = int(torch.cuda.current_device())
    from . import mixed_trellis as mt     # compile entry points looked up there: the planner's AOT fakes apply

    topk_sum = mt.compile_w4a16_topk_sum(
        m=size_m, topk=top_k, hidden_size=hidden_size, element_dtype="fp16", full_rotation=True,
        full_rotation_output_dtype=full_rotation_output_dtype, num_experts=route_num_experts,
        route_num_experts=route_num_experts, route_ids_dtype=route_ids_dtype, use_expert_map=True,
        broadcast_svh=False, row_addresses=False, live_rows=False,
    )
    cache_key = ("fitq2_slots_ws_a16", device, kernel.__cache_key__, str(route_ids_dtype), int(size_m),
                 int(max_m_blocks))
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return replace(cached, topk_sum=topk_sum, sms=int(sms), workspace_sms=workspace_sms,
                       route_num_experts=route_num_experts, total_experts=route_num_experts)

    compile_rows = _fake_m_for_specialization(size_m) * top_k
    fc1_cols = (2 if is_gated else 1) * intermediate_size
    f16 = cutlass.Float16

    def tensor(dtype, elements: int, *, align: int = 16):
        return cute.runtime.make_fake_compact_tensor(dtype, (max(int(elements), 1),), assumed_align=align)

    def gptr(dtype, align=16):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)

    def slot_args():
        return (gptr(cutlass.Int32), gptr(cutlass.Int32), gptr(cutlass.Int32), gptr(cutlass.Int32),
                gptr(cutlass.Float32), gptr(cutlass.Float32))

    scratch = max(fc1_cols * compile_rows, hidden_size * compile_rows, 4 * 256 * moe_block_size * 256)
    placeholder = Int32(max(route_num_experts, 1))
    compile_args = (
        gptr(_cutlass_element_dtype(rotation_input_dtype)),
        tensor(f16, compile_rows * hidden_size),
        tensor(f16, compile_rows * hidden_size),
        *(a for _ in range(SLOT_COUNT) for a in slot_args()),
        tensor(f16, compile_rows * fc1_cols),
        tensor(f16, compile_rows * intermediate_size),
        tensor(f16, compile_rows * hidden_size),
        tensor(cutlass.Int32, moe_block_size),
        tensor(cutlass.Int64 if route_ids_dtype == torch.int64 else cutlass.Int32, compile_rows),
        tensor(cutlass.Int32, 1),
        tensor(cutlass.Int32, 1, align=4),
        gptr(cutlass.Int32, 4),
        gptr(cutlass.Int32, 4),
        gptr(cutlass.Float32, 4),
        tensor(cutlass.Float32, scratch),
        tensor(cutlass.Float32, scratch),
        tensor(cutlass.Int32, 4 * 256 + 2),
        gptr(f16),
        gptr(f16),
        gptr(f16),
        gptr(cutlass.Uint8),
        placeholder,                                       # total_experts
        1,                                                 # active_m
        1,                                                 # grid_x
        mt.current_cuda_stream(),
        # Codes, then gate / up / down counts per slot: runtime scalars, never constants of the binary.
        *(Int32(menu[s % len(menu)]) for s in range(SLOT_COUNT)),
        *(placeholder for _ in range(3 * SLOT_COUNT)),
        Int32(route_num_experts),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=cache_key)
    compiled = mt.b12x_compile(
        kernel,
        *compile_args,
        compile_spec=KernelCompileSpec.from_key("moe.w4a16.fitq2_slots_ws_a16", WS16S_VERSION, cache_key),
        dsl_compile_options=OptLevel(2),
    )
    lay = kernel._ws_layout_default
    result = FitqWsA16SlotsCompileResult(
        compiled=compiled, topk_sum=topk_sum,
        trellis_lut=mt._trellis256_execution_lut(torch.device("cuda", device), FITQ), kernel=kernel,
        size_m=int(size_m), hidden_size=int(hidden_size), intermediate_size=int(intermediate_size),
        top_k=int(top_k), total_experts=route_num_experts, route_num_experts=route_num_experts,
        trellis_codebook=FITQ, moe_block_size=int(moe_block_size), max_m_blocks=int(max_m_blocks), sms=int(sms),
        shared_memory_bytes=int(kernel.shared_words * 4), rotation_input_dtype=str(rotation_input_dtype),
        route_ids_dtype=route_ids_dtype, fitq_srow_bytes=int(fitq_srow_bytes), tile_order=tile_order,
        fitq2_routed_layout=fitq2_routed_layout_tag(FITQ, tile_order), activation=activation, live_rows=False,
        slot_class=slot_class, code_menu=tuple(menu), fitq_code_menu=fitq2_code_menu_mask_ws_a16(menu),
        path=PATH, activations="a16", fitq_a8_decode=False, workspace_sms=workspace_sms,
        blocks_per_sm=int(kernel.blocks_per_sm), fc1_tile_k=fc1_tile_k, fc1_tile_n=int(kernel.ws_tiles[0]),
        fc2_tile_k=fc2_tile_k, fc2_tile_n=int(kernel.ws_tiles[1]), warp_specialized=True,
        ws_prerotate=bool(kernel.ws_prerotate), ws_dynamic=bool(kernel.ws_dynamic),
        ws_stages=(int(lay["a_stages"]), int(lay["bc_stages"])), ws_gather_scales=bool(kernel.ws_gather_scales),
    )
    _CACHE[cache_key] = result
    return result


# ----------------------------------------------------------------------------------------------- dispatch
# Default-dispatch table (TJ Ask #336: the general slot kernel replaces the paired kernels by default only where it is
# never slower), the routed INT8 decode's rule and key (:data:`.fitq2_slots.FITQ2_SLOTS_BASE_CELLS`): a measured cell
# where the general kernel was confirmed slower than its base in the main matched run AND the placement-swapped
# confirm keeps the flat (one code) or paired (two codes) program. Key: (arch, code kinds in ladder order,
# (hidden, intermediate), capacity).
FITQ2_SLOTS_A16P_BASE_CELLS: dict[tuple[str, tuple[str, ...], tuple[int, int], int], str] = {}


def fitq2_slots_ws_a16_dispatch(arch, markers: Sequence[int], hidden_size: int, intermediate_size: int,
                                capacity: int) -> str:
    """Default kernel of one WS A16 prefill layer: ``"general"`` (the slot class binary), or ``"flat"`` /
    ``"paired"`` where :data:`FITQ2_SLOTS_A16P_BASE_CELLS` holds a confirmed slower cell."""
    from .fitq2_slots import _dispatch_arch

    kinds = sorted({ws16s_canonical_kind(m, "fitq2_slots_ws_a16_dispatch") for m in markers},
                   key=FITQ2_CODE_LADDER.index)
    if not 1 <= len(kinds) <= SLOT_COUNT:
        raise ValueError(f"fitq2_slots_ws_a16_dispatch: a layer holds 1..{SLOT_COUNT} distinct codes, "
                         f"got {list(markers)}")
    key = (_dispatch_arch(arch), tuple(kinds), (int(hidden_size), int(intermediate_size)), int(capacity))
    if key in FITQ2_SLOTS_A16P_BASE_CELLS:
        return "flat" if len(kinds) == 1 else "paired"
    return "general"


# ----------------------------------------------------------------------------------------------- bind
def validate_ws_a16_slot_layer(
    codes: Sequence[int],
    counts: Sequence[Sequence[int]],
    descriptor_rows: Sequence[Sequence[int]],
    *,
    menu: Sequence[int],
    gated: bool,
    descriptor_bits: int,
    experts: int,
) -> None:
    """:func:`.fitq2_slots.validate_slot_layer` for the WS A16 code table (fq5 has an A16 body, no INT8 one):
    ``1 <= k <= 4`` distinct canonical codes of the binary's menu; per resident slot ``(gate, up, down)`` counts in
    ``[0, 2**descriptor_bits]``, one nonzero, gate 0 when ungated; the descriptor ``3 x E``'s used rows decode every
    column to ``slot < k``, ``local < count`` with each (row, slot)'s locals exactly ``0 .. count - 1``; an ungated
    gate row is all ``-1``. Raises ``ValueError`` naming the offending slot or entry."""
    k = len(codes)
    if not 1 <= k <= SLOT_COUNT:
        raise ValueError(f"slot ABI: a layer binds 1..{SLOT_COUNT} codes, got {k}")
    if len(counts) != k:
        raise ValueError(f"slot ABI: {k} codes but {len(counts)} count triples")
    menu_kinds = {ws16s_marker_kind(m) for m in menu}
    kinds = []
    for s, code in enumerate(codes):
        if int(code) == WS16S_ABSENT_CODE:
            raise ValueError(f"slot ABI: resident slot {s} has the absent code 0")
        kind = ws16s_canonical_kind(code, f"slot ABI: slot {s}")
        if kind not in menu_kinds:
            raise ValueError(f"slot ABI: slot {s} code {code} ({kind}) is not in the binary's menu")
        if kind in kinds:
            raise ValueError(f"slot ABI: duplicate code {code} ({kind}) in slot {s}")
        kinds.append(kind)
    limit = 1 << descriptor_bits
    for s, triple in enumerate(counts):
        if len(triple) != 3:
            raise ValueError(f"slot ABI: slot {s} counts must be (gate, up, down), got {tuple(triple)}")
        gate, up, down = (int(v) for v in triple)
        if min(gate, up, down) < 0 or max(gate, up, down) > limit:
            raise ValueError(f"slot ABI: slot {s} counts {tuple(triple)} outside [0, {limit}]")
        if not gated and gate:
            raise ValueError(f"slot ABI: ungated slot {s} has gate count {gate}")
        if gated and gate != up:
            # The WS A16 FC1 splits a slot's W13 / row-scale tables at its gate count (gate and up share a code).
            raise ValueError(f"slot ABI: gated slot {s} has gate count {gate} != up count {up}")
        if gate + up + down == 0:
            raise ValueError(f"slot ABI: resident slot {s} has no expert in any projection")
    if len(descriptor_rows) != 3 or any(len(r) != experts for r in descriptor_rows):
        raise ValueError(f"slot ABI: descriptor must be 3 rows x E={experts}")
    mask = limit - 1
    for row, name in enumerate(("gate", "up", "down")):
        entries = descriptor_rows[row]
        if row == 0 and not gated:
            bad = next((e for e, v in enumerate(entries) if int(v) != -1), None)
            if bad is not None:
                raise ValueError(f"slot ABI: ungated gate row must be -1, expert {bad} holds {entries[bad]}")
            continue
        seen: list[set[int]] = [set() for _ in range(k)]
        for e, value in enumerate(entries):
            value = int(value)
            if value < 0:
                raise ValueError(f"slot ABI: {name} descriptor of expert {e} is {value} (every expert is resident)")
            slot, local = value >> descriptor_bits, value & mask
            if slot >= k:
                raise ValueError(f"slot ABI: {name} descriptor of expert {e} names slot {slot} >= k={k}")
            if local >= int(counts[slot][row]):
                raise ValueError(f"slot ABI: {name} descriptor of expert {e}: local {local} >= slot {slot} count "
                                 f"{counts[slot][row]}")
            if local in seen[slot]:
                raise ValueError(f"slot ABI: {name} descriptor of expert {e}: slot {slot} local {local} repeats")
            seen[slot].add(local)
        for s in range(k):
            if len(seen[s]) != int(counts[s][row]):
                raise ValueError(f"slot ABI: slot {s} {name} count {counts[s][row]} but the descriptor names "
                                 f"{len(seen[s])} experts")


def bind_ws_a16_slots(
    tiers: Sequence[object],
    codes: Sequence[int],
    global_to_combined: torch.Tensor,
    descriptor_map: torch.Tensor,
    rotations,
    launch: FitqWsA16SlotsCompileResult,
    *,
    counts: Sequence[Sequence[int]],
    fitq_units: Sequence[float | None] | None = None,
) -> FitqSlotsBinding:
    """Validate one layer's resident slots and bind all four ABI slots (DESIGN-1053 section 1.4(i)); the storage
    contract is :func:`.fitq2_slots.bind_mixed_trellis_slots`'s (``tiers[s]`` projection-tight: ``w13`` = the slot's
    gate planes then its up planes, ``w2`` its down experts, ``w13_global_scale`` / ``w2_global_scale`` the matching
    ``fitq_srow`` rows; Q-code slots get their marker's unit header). Host only: bind before graph capture."""
    from .fitq2_slots import _tier_codebook
    from .mixed_trellis import (
        _descriptor_bits,
        _fitq_q_bind_tier,
        _mixed_trellis_tier_pointers,
        _validate_mixed_trellis_tier_storage,
    )

    if tiers and tiers[0].w13.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("slot ABI binding validates on the host; bind before graph capture")
    if not isinstance(launch, FitqWsA16SlotsCompileResult):
        raise TypeError("bind_ws_a16_slots needs a WS A16 slot launch (compile_fitq2_slots_ws_a16)")
    k = len(codes)
    if len(tiers) != k:
        raise ValueError(f"slot ABI: {k} codes but {len(tiers)} tiers")
    if fitq_units is not None and len(fitq_units) != k:
        raise ValueError(f"slot ABI: fitq_units must hold {k} entries")
    if not tiers:
        raise ValueError("slot ABI: a layer binds at least one code")
    gated = is_gated_moe_activation(launch.activation)
    E = int(launch.route_num_experts)
    descriptor_bits = _descriptor_bits(E)
    counts = tuple(tuple(int(v) for v in c) for c in counts)
    device = tiers[0].w13.device
    for name, mapping in (("global_to_combined", global_to_combined), ("descriptor_map", descriptor_map)):
        expected = E if name == "global_to_combined" else 3 * E
        if (mapping.dtype != torch.int32 or mapping.device != device or not mapping.is_contiguous()
                or int(mapping.numel()) != expected):
            raise ValueError(f"slot ABI: {name} must be contiguous int32 on {device} with {expected} elements")
    if sorted(global_to_combined.detach().cpu().tolist()) != list(range(E)):
        raise ValueError("slot ABI: global_to_combined must be a permutation of [0, E) (every expert resident)")
    rows = descriptor_map.detach().cpu().view(3, E).tolist()
    validate_ws_a16_slot_layer(codes, counts, rows, menu=launch.code_menu, gated=gated,
                               descriptor_bits=descriptor_bits, experts=E)

    bound = []
    for s, (tier, code, (gate, up, down)) in enumerate(zip(tiers, codes, counts, strict=True)):
        if _tier_codebook(tier) != FITQ:
            raise ValueError(f"slot ABI: slot {s} uses codebook {_tier_codebook(tier)!r}, expected 'fitq'")
        tier_order = normalize_fitq2_tile_order(getattr(tier, "tile_order", "input_major"))
        if tier_order != launch.tile_order:
            raise ValueError(f"slot ABI: slot {s} uses tile_order {tier_order!r}, the binary {launch.tile_order!r}")
        q_code = FITQ_Q_WIDTHS.get(int(code))
        unit = None if fitq_units is None else fitq_units[s]
        tier, _ = _fitq_q_bind_tier(tier, q_code, unit)
        fc2 = _validate_mixed_trellis_tier_storage(
            name=f"slot{s}", tier=tier, expected_experts=max(gate, up, 1), bits=int(code),
            hidden_size=launch.hidden_size, intermediate_size=launch.intermediate_size, device=device,
            gate_experts=gate, up_experts=up, fitq=True, fitq_srow_bytes=launch.fitq_srow_bytes,
        )
        if fc2 != down:
            raise ValueError(f"slot ABI: slot {s} W2 holds {fc2} down experts, counts say {down}")
        bound.append((tier, q_code))

    inter_cols = (3 if gated else 2) * launch.intermediate_size
    checks = [("intermediate rotations", rotations.intermediate, E * inter_cols),
              ("up SUH", rotations.up_suh, E * launch.hidden_size),
              ("down SVH", rotations.down_svh, E * launch.hidden_size)]
    if gated:
        if rotations.gate_suh is None:
            raise ValueError("slot ABI: gate SUH is required for gated activations")
        checks.append(("gate SUH", rotations.gate_suh, E * launch.hidden_size))
    elif rotations.gate_suh is not None:
        raise ValueError("slot ABI: gate SUH must be None for ungated activations")
    for name, table, n in checks:
        if (table.dtype != torch.float16 or table.device != device or not table.is_contiguous()
                or int(table.numel()) != n or int(table.data_ptr()) % 16):
            raise ValueError(f"slot ABI: {name} must be contiguous fp16 on {device}, {n} elements, 16-B aligned")

    guard = slot_sentinel(device)
    gaddr = int(guard.data_ptr())

    def absent_pointers():
        w = make_ptr(cutlass.Int32, gaddr, cute.AddressSpace.gmem, assumed_align=16)
        g = make_ptr(cutlass.Float32, gaddr + 16, cute.AddressSpace.gmem, assumed_align=16)
        return (w, w, w, w, g, g)

    pointers = tuple(_mixed_trellis_tier_pointers(t, q_headers=q is not None) for t, q in bound)
    pointers += tuple(absent_pointers() for _ in range(SLOT_COUNT - k))
    abi_codes = tuple(int(c) for c in codes) + (WS16S_ABSENT_CODE,) * (SLOT_COUNT - k)
    abi_counts = counts + ((0, 0, 0),) * (SLOT_COUNT - k)
    validate_abi_slots(abi_codes, abi_counts, k)

    def f16_ptr(t):
        return make_ptr(cutlass.Float16, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    return FitqSlotsBinding(
        launch=launch, k=k, codes=abi_codes, counts=abi_counts, tiers=tuple(t for t, _ in bound),
        global_to_combined=global_to_combined, descriptor_map=descriptor_map, rotations=rotations,
        total_experts=E, route_num_experts=E, device=device, sentinel=guard, tier_pointers=pointers,
        descriptor_map_ptr=make_ptr(cutlass.Int32, descriptor_map.data_ptr(), cute.AddressSpace.gmem,
                                    assumed_align=4),
        intermediate_rotations_ptr=f16_ptr(rotations.intermediate),
        gate_suh_ptr=f16_ptr(rotations.gate_suh if gated else rotations.up_suh),
        up_suh_ptr=f16_ptr(rotations.up_suh),
        global_to_combined_ptr=make_ptr(cutlass.Int32, global_to_combined.data_ptr(), cute.AddressSpace.gmem,
                                        assumed_align=4),
        down_svh_ptr=f16_ptr(rotations.down_svh),
    )


# ----------------------------------------------------------------------------------------------- run
def make_ws_a16_slot_buffers(launch: FitqWsA16SlotsCompileResult, *, device: torch.device, sms: int):
    """The paired WS A16 program's fixed buffers (``make_mixed_trellis_buffers``)."""
    from .mixed_trellis import _make_mixed_trellis_buffers

    return _make_mixed_trellis_buffers(launch, device=device, sms=sms, route_num_experts=launch.route_num_experts)


def run_bound_ws_a16_slots(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    binding: FitqSlotsBinding,
    buffers,
    *,
    live_rows_ptr: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a graph-safe WS A16 slot launch: route pack, (hoisted rotation), FC1, activation, FC2, top-k sum. The
    paired WS A16 programs run exact rows, so this one does too (``live_rows_ptr`` must be None)."""
    launch = binding.launch
    if not isinstance(launch, FitqWsA16SlotsCompileResult):
        raise TypeError("run_bound_ws_a16_slots needs a WS A16 slot binding")
    if live_rows_ptr is not None:
        raise ValueError("WS A16 slot launches run exact rows (no live_rows_ptr), as the paired WS A16 programs")
    if x.ndim != 2 or int(x.shape[1]) != launch.hidden_size:
        raise ValueError(f"slot ABI input must have shape [M, {launch.hidden_size}], got {tuple(x.shape)}")
    m = int(x.shape[0])
    if not 0 < m <= launch.size_m:
        raise ValueError(f"slot ABI: active rows {m} outside 1..{launch.size_m}")
    expected = (m, launch.top_k)
    for name, t, dtype in (("input", x, torch.bfloat16), ("topk_ids", topk_ids, launch.route_ids_dtype),
                           ("topk_weights", topk_weights, torch.float32)):
        if name != "input" and tuple(t.shape) != expected:
            raise ValueError(f"slot ABI {name} must have shape {expected}, got {tuple(t.shape)}")
        if t.dtype != dtype or t.device != binding.device or not t.is_contiguous():
            raise ValueError(f"slot ABI {name} must be contiguous {dtype} on {binding.device}")
    if int(x.data_ptr()) % 16:
        raise ValueError("slot ABI input must have at least 16-byte alignment")
    out_dtype = torch.bfloat16 if launch.topk_sum.full_rotation_output_dtype == "bf16" else torch.float32
    if (tuple(buffers.output.shape) not in {(m, launch.hidden_size), (launch.size_m, launch.hidden_size)}
            or buffers.output.dtype != out_dtype or buffers.output.device != binding.device
            or not buffers.output.is_contiguous() or int(buffers.output.data_ptr()) % 16):
        raise ValueError("slot ABI output buffer has the wrong shape, dtype, device or alignment")
    check_slot_buffers(slot_buffer_spec(launch, binding.route_num_experts, launch.sms), buffers, binding.device,
                       others=(("output", buffers.output), ("input", x), ("topk_ids", topk_ids),
                               ("topk_weights", topk_weights)))
    live_routes = m * launch.top_k
    slots = max_packed_route_slots(live_routes, launch.moe_block_size, binding.route_num_experts)
    blocks = (slots + launch.moe_block_size - 1) // launch.moe_block_size
    if blocks > launch.max_m_blocks or buffers.packed_route_indices.numel() < slots \
            or buffers.block_expert_ids.numel() < blocks:
        raise RuntimeError("slot ABI request exceeds the launch's route-block capacity")
    packed, block_experts, packed_count = pack_topk_routes_by_expert(
        topk_ids, launch.moe_block_size, binding.route_num_experts, expert_map=binding.global_to_combined,
        packed_route_indices=buffers.packed_route_indices, block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count, expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts, live_rows_ptr=None,
    )
    stream = current_cuda_stream()
    codes = binding.codes
    gate = tuple(c[0] for c in binding.counts)
    up = tuple(c[1] for c in binding.counts)
    down = tuple(c[2] for c in binding.counts)
    launch.compiled(
        make_ptr(_cutlass_element_dtype(launch.rotation_input_dtype), x.data_ptr(), cute.AddressSpace.gmem,
                 assumed_align=16),
        buffers.rotation_gate.view(-1),
        buffers.rotation_up.view(-1),
        *(p for ptrs in binding.tier_pointers for p in ptrs),
        buffers.fc1.view(-1),
        buffers.activated.view(-1),
        buffers.fc2.view(-1),
        packed,
        topk_ids.reshape(-1),
        block_experts,
        packed_count,
        binding.descriptor_map_ptr,
        binding.global_to_combined_ptr,
        make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        buffers.fc1_scratch,
        buffers.fc2_scratch,
        buffers.workspace,
        binding.intermediate_rotations_ptr,
        binding.gate_suh_ptr,
        binding.up_suh_ptr,
        make_ptr(cutlass.Uint8, launch.trellis_lut.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        Int32(binding.total_experts),
        m,
        max(int(launch.blocks_per_sm) * int(launch.sms), 1),
        stream,
        tier0_code=Int32(codes[0]), tier1_code=Int32(codes[1]), tier2_code=Int32(codes[2]),
        tier3_code=Int32(codes[3]),
        tier0_gate_experts=Int32(gate[0]), tier1_gate_experts=Int32(gate[1]),
        tier2_gate_experts=Int32(gate[2]), tier3_gate_experts=Int32(gate[3]),
        tier0_up_experts=Int32(up[0]), tier1_up_experts=Int32(up[1]),
        tier2_up_experts=Int32(up[2]), tier3_up_experts=Int32(up[3]),
        tier0_fc2_experts=Int32(down[0]), tier1_fc2_experts=Int32(down[1]),
        tier2_fc2_experts=Int32(down[2]), tier3_fc2_experts=Int32(down[3]),
        route_num_experts=Int32(binding.route_num_experts),
    )
    launch.topk_sum.compiled(
        make_ptr(cutlass.Float16, buffers.fc2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16 if out_dtype == torch.bfloat16 else cutlass.Float32, buffers.output.data_ptr(),
                 cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32 if topk_ids.dtype == torch.int32 else cutlass.Int64, topk_ids.data_ptr(),
                 cute.AddressSpace.gmem, assumed_align=4 if topk_ids.dtype == torch.int32 else 8),
        binding.global_to_combined_ptr,
        binding.down_svh_ptr,
        Int32(launch.topk_sum.num_experts),
        Int32(launch.topk_sum.route_num_experts),
        m,
        stream,
    )
    return buffers.output[:m]


# ----------------------------------------------------------------------------------------------- bench (f)
class _BenchBackend:
    """General backend of ``benchmarks/bench_fitq2_general.py`` for the WS A16 prefill (``a16p``)."""

    name = "fitq2-slots-ws-a16"

    def refuse(self, path, markers):
        if path != "a16p":
            return f"fitq2-slots-ws-a16: path {path} is not the WS A16 prefill (a16p)"
        if not 1 <= len(markers) <= SLOT_COUNT:
            return f"fitq2-slots-ws-a16: {len(markers)} codes (1..{SLOT_COUNT})"
        try:
            ws16s_class_for(markers)
        except ValueError as e:
            return f"fitq2-slots-ws-a16: {e}"
        return None

    def compile(self, options, markers):
        opts = dict(options, tier_bits=tuple(markers))
        opts.setdefault("activations", "a16")
        return compile_fitq2_slots_ws_a16(**opts)

    def bind(self, launch, layer):
        return bind_ws_a16_slots(layer.tiers, layer.markers, layer.global_to_combined, layer.descriptor,
                                 layer.rotations, launch, counts=layer.counts)

    def buffers(self, launch, device, sms):
        return make_ws_a16_slot_buffers(launch, device=device, sms=sms)

    def run(self, x, weights, ids, binding, buffers, live_rows_ptr=None):
        return run_bound_ws_a16_slots(x, weights, ids, binding, buffers, live_rows_ptr=live_rows_ptr)

    def route(self, launch, capacity):
        return {"slot_class": launch.slot_class, "menu": list(launch.code_menu), "stages": list(launch.ws_stages),
                "prerotate": launch.ws_prerotate, "dynamic": launch.ws_dynamic, "smem": launch.shared_memory_bytes,
                "gather_scales": launch.ws_gather_scales}


def bench_backend():
    return _BenchBackend()


__all__ = [
    "FITQ2_SLOTS_A16P_BASE_CELLS",
    "FitqWsA16SlotsCompileResult",
    "bench_backend",
    "bind_ws_a16_slots",
    "compile_fitq2_slots_ws_a16",
    "fitq2_code_menu_mask_ws_a16",
    "fitq2_slots_ws_a16_dispatch",
    "make_ws_a16_slot_buffers",
    "run_bound_ws_a16_slots",
    "validate_ws_a16_slot_layer",
]
