"""Planner, binder and runner of the WS INT8 prefill on the FITQ 2.0 slot ABI (#1053 ticket (c)).

The kernels are :mod:`.fitq2_slots_ws_a8`; the slot ABI and its binding contract are ticket (b)'s
(:mod:`.fitq2_slots`, DESIGN-1053 section 1.4(i)): up to four resident slots, absent slots bound to the shared sentinel
guard, descriptors ``int32[3 * E]`` (``slot << bits | local``), one ``total_experts = E`` stride and ``E``-row
rotations. The slot path is opt-in until the switch-over (ticket (g)): no default route changes.

Entry points:

- :func:`compile_fitq2_slots_ws_a8` (also ``compile_fitq2_slots(..., activations="a8", warp_specialized=True)`` and
  ``compile_mixed_trellis(tier_bits=[...], activations="a8", warp_specialized=True)``): the class binary of the
  smallest class holding ``tier_bits`` (or ``slot_class``), on the kernel family the paired planner would use (SM120:
  C6's SM120 WS A8 base with the #1052 low-code hooks; SM121, or the shared FC1 rotation: the generic WS A8 kernel);
- :func:`bind_fitq2_slots_ws_a8`: one layer's binding, including the fused-reduce weight-scale certification with
  per-slot code magnitudes (:func:`compute_fitq_w2_scale_bound_slots`; independent of slot order);
- :func:`make_fitq2_slots_ws_a8_buffers`, :func:`run_fitq2_slots_ws_a8`: the paired WS A8 buffers and a graph-safe run;
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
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
    CLAMPED_RELU2,
    is_gated_moe_activation,
    normalize_moe_activation,
    normalize_swiglu_limit_for_activation,
)
from b12x.moe._shared.trellis_codebooks import (
    FITQ,
    FITQ_Q_WIDTHS,
    fitq2_routed_layout_tag,
    normalize_codebook,
    normalize_fitq2_tile_order,
    normalize_mixed_codebook,
)

from .fitq2_routed_a8_decode import A8R_RAGGED_MASK
from .fitq2_slots_ws_a8 import (
    WS8S_ABSENT_CODE,
    WS8S_CLASSES,
    WS8S_SLOTS,
    WS8S_VERSION,
    FitqWsA8SlotsGeneric,
    FitqWsA8SlotsSM120,
    ws8s_canonical_kind,
    ws8s_class_for,
    ws8s_class_menu,
    ws8s_marker_kind,
)
from .host import max_packed_route_slots
from .kernel import W4A16FusedMoeKernel, _cutlass_element_dtype, _fake_m_for_specialization, pack_topk_routes_by_expert

WS8S_SLOT_ABI_VERSION = 1
WS8S_KERNELS = ("sm120", "generic")
# The route block of the WS INT8 prefill when the caller names none (the kernels take 16, 32 or 64).
WS8S_MOE_BLOCK_SIZE = 64
# One bit per FITQ 2.0 routed code (the slot ABI ladder, :data:`.fitq2_slots.FITQ2_CODE_LADDER`).
_LADDER = ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5",
           "fq5", "fq5p5", "fq6")
# Planner options the WS INT8 prefill slot kernels do not take: the value each must keep.
_OPTION_DEFAULTS = {
    "direct_topk_routes": False, "paired_boundary": None, "compact_weights": False, "token_major_rotation": False,
    "fused_input_rotation": False, "input_format": "bf16", "fc2_dtype": "fp16", "decode_schedule": None,
    "ws_input_stages": None, "row_addresses": False, "ling_fixed64": False, "force_blocks_per_sm": None,
    "_kimi_tp6_override": None, "_k4_decode_override": None, "_mul1_routed_decode_override": None,
    "_sm121_mul1_routed_decode_override": None, "a8_decode": False, "live_rows": False,
}
_CACHE: dict[tuple[object, ...], "FitqSlotsWsA8CompileResult"] = {}
# Static shared memory of every WS A8 slot cubin (cuobjdump -res-usage SHARED:1024 on every class and the coop FC2,
# both chips; the #1053 (c) census), and the per-CTA reserve of SM12x. The persistent grid (blocks_per_sm x SMs CTAs,
# cross-CTA dependencies through the workspace) deadlocks unless every CTA is resident (#1053 (d)'s C6 decode hang,
# 0abcdd86). The stock WS A8 ring layouts already budget 1 KiB for it (``max_shared_mem - 1024 - fixed``); compile
# checks the claimed CTAs/SM of the main kernel and of the 3-CTA/SM cooperative FC2 with it counted.
WS8S_STATIC_SMEM = 1024
WS8S_CTA_RESERVE = 1024


def ws8s_ctas_fit(dynamic_bytes: int, blocks_per_sm: int, max_shared_mem: int) -> bool:
    """Whether ``blocks_per_sm`` CTAs of ``dynamic_bytes`` dynamic shared memory (plus the static shared memory and the
    per-CTA reserve) are resident on one SM whose per-block opt-in limit is ``max_shared_mem`` (SM shared memory =
    that limit + one reserve)."""
    per_cta = int(dynamic_bytes) + WS8S_STATIC_SMEM + WS8S_CTA_RESERVE
    return int(blocks_per_sm) >= 1 and int(blocks_per_sm) * per_cta <= int(max_shared_mem) + WS8S_CTA_RESERVE


def ws8s_code_menu_mask(markers: Sequence[int]) -> int:
    """Bitmask of a menu over the slot ABI's code ladder."""
    mask = 0
    for m in markers:
        mask |= 1 << _LADDER.index(ws8s_marker_kind(m))
    return mask


# ----------------------------------------------------------------------------------------------- compile
@dataclass(frozen=True)
class FitqSlotsWsA8CompileResult:
    """Launch metadata of one WS INT8 prefill slot class binary: the slot ABI fields of
    :class:`.fitq2_slots.FitqSlotsCompileResult` plus the fused-reduce fields the paired WS A8 buffers, runtime contract
    and run read (``fitq_ws_a8_*``)."""

    compiled: object
    topk_sum: object
    trellis_lut: torch.Tensor
    kernel: object
    size_m: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    total_experts: int
    route_num_experts: int
    trellis_codebook: str
    moe_block_size: int
    max_m_blocks: int
    sms: int
    shared_memory_bytes: int
    rotation_input_dtype: str
    route_ids_dtype: torch.dtype
    tile_order: str
    fitq2_routed_layout: str
    activation: str
    slot_class: str
    code_menu: tuple[int, ...]
    fitq_code_menu: int
    slot_kernel: str
    broadcast_suh: bool
    broadcast_svh: bool
    workspace_sms: int | None
    blocks_per_sm: int
    fc1_tile_k: int
    fc1_tile_n: int
    fc2_tile_k: int
    fc2_tile_n: int
    fitq_ws_a8_abi_version: int
    fitq_ws_a8_accum_bits: int
    fitq_ws_a8_workspace_words: int
    fitq_ws_a8_tok_exp_off: int
    fitq_ws_a8_prerotate: bool
    fitq_ws_a8_in_kernel_finalize: bool
    fitq_ws_a8_shared_rotation: bool
    ws_coop_fc2: bool
    slot_count: int = WS8S_SLOTS
    slot_abi_version: int = WS8S_SLOT_ABI_VERSION
    path: str = "a8_prefill"
    activations: str = "a8"
    warp_specialized: bool = True
    fitq_a8_decode: bool = False
    fitq_ws_a8_fused_reduce: bool = True
    fitq_ws_a8_fc2_split_rows: int = 0
    live_rows: bool = False
    direct_topk_routes: bool = False
    row_addresses: bool = False
    fc2_dtype: str = "fp16"
    ws_prerotate: bool = False
    fused_input_rotation: bool = False
    # Ragged expert width (#1537): the program takes ``ragged_map_ptr`` and a binding made with ``n_blocks``.
    ragged: bool = False
    # Workspace specs by (route_num_experts, sms, workspace_sms) (:func:`ws8s_buffer_spec`), shared by the compile-cache
    # copies of one result.
    buffer_specs: dict = field(default_factory=dict, compare=False, repr=False)


def ws8s_plan(markers: Sequence[int] | None, *, slot_class: str | None = None) -> str:
    """The class of a layer: the smallest class holding ``markers``; with ``slot_class`` given, the codes must lie in
    it. Codes are canonical markers, distinct, 1..4."""
    if markers is not None:
        kinds = [ws8s_canonical_kind(m, "WS INT8 prefill slots") for m in markers]
        if not 1 <= len(kinds) <= WS8S_SLOTS:
            raise ValueError(f"the slot ABI holds 1..{WS8S_SLOTS} codes per layer, got {len(kinds)}")
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"slot codes must be distinct, got {tuple(markers)}")
        need = ws8s_class_for(markers)
        if slot_class is None:
            return need
        if slot_class not in WS8S_CLASSES:
            raise ValueError(f"WS INT8 prefill slots: unknown class {slot_class!r}")
        if set(kinds) - set(WS8S_CLASSES[slot_class]):
            raise ValueError(f"codes {tuple(markers)} are not all in class {slot_class} {WS8S_CLASSES[slot_class]}")
        return slot_class
    if slot_class is None:
        raise ValueError("WS INT8 prefill slots need tier_bits or slot_class")
    if slot_class not in WS8S_CLASSES:
        raise ValueError(f"WS INT8 prefill slots: unknown class {slot_class!r}")
    return slot_class


def ws8s_slot_kernel(arch, *, ws_shared_fc1_rotation: bool) -> str:
    """The kernel family the paired planner would use: C6's SM120 base (with the low-code hooks) on SM120 without the
    shared FC1 rotation, else the generic WS A8 kernel."""
    return "sm120" if tuple(arch) == (12, 0) and not ws_shared_fc1_rotation else "generic"


def compile_fitq2_slots_ws_a8(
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
    tile_order: str | None = None,
    fitq_n64_major: bool | None = None,
    swiglu_limit: float | None = None,
    activation: str = "silu",
    moe_block_size: int = WS8S_MOE_BLOCK_SIZE,
    rotation_input_dtype: str = "bf16",
    full_rotation_output_dtype: str = "fp32",
    route_ids_dtype: torch.dtype = torch.int32,
    workspace_sms: int | None = None,
    broadcast_suh: bool = False,
    broadcast_svh: bool = False,
    ws_dynamic_tiles: bool = False,
    ws_prerotate: bool | None = None,
    ws_accum_bits: int | None = None,
    ws_shared_fc1_rotation: bool = False,
    a8_schedule: str | None = None,
    activations: str = "a8",
    warp_specialized: bool = True,
    ragged: bool = False,
    **options,
) -> FitqSlotsWsA8CompileResult:
    """Compile the WS INT8 prefill class binary serving layers with up to four codes of one class menu.

    ``ragged`` (#1537): a program for layers whose experts have their own intermediate widths in 128-neuron blocks
    (:func:`.fitq2_slots.ragged_map_words`); ``intermediate_size`` is then the largest width. ``ragged=False``
    programs are unchanged; a layer whose experts all have the full width binds those.

    ``tier_bits`` (1..4 FITQ 2.0 markers) picks the smallest class holding them; ``slot_class`` (``"M"`` or
    ``"X"``) names it directly. ``route_num_experts`` is the layer's ``E``. The remaining options are the paired WS A8
    planner's (``compile_mixed_trellis(warp_specialized=True, activations="a8")``) with the same meaning; options the
    slot kernels do not take must keep their defaults."""
    from .fitq_ws_a8 import _resolve_target_cc
    from .mixed_trellis import _descriptor_bits

    if activations != "a8" or not warp_specialized:
        raise ValueError("the WS INT8 prefill slot kernels need activations='a8' and warp_specialized=True")
    if a8_schedule not in (None, "fused"):
        raise ValueError("the WS INT8 prefill slot kernels run the fused FITQ WS A8 schedule only")
    options.pop("tier0_num_experts", None)
    options.pop("tier1_num_experts", None)
    for name, value in options.items():
        if name not in _OPTION_DEFAULTS:
            raise TypeError(f"WS INT8 prefill slots: unexpected option {name!r}")
        if value != _OPTION_DEFAULTS[name]:
            raise ValueError(f"WS INT8 prefill slots do not support {name}={value!r}")
    if normalize_mixed_codebook(trellis_codebook) != FITQ:
        raise ValueError("WS INT8 prefill slots require the FITQ codebook")
    activation = normalize_moe_activation(activation)
    is_gated = is_gated_moe_activation(activation)
    if not is_gated:
        if activation not in ("relu2", CLAMPED_RELU2):
            raise ValueError(f"ungated WS INT8 prefill slots support relu2 / clamped_relu2, got {activation!r}")
        swiglu_limit = normalize_swiglu_limit_for_activation(activation, swiglu_limit)
    if ws_shared_fc1_rotation and not (is_gated and broadcast_suh):
        raise ValueError("ws_shared_fc1_rotation requires a gated layer with broadcast_suh=True")
    if ws_accum_bits is not None and int(ws_accum_bits) not in (32, 64):
        raise ValueError(f"unsupported ws_accum_bits {ws_accum_bits!r}")
    if rotation_input_dtype != "bf16" or full_rotation_output_dtype not in ("fp32", "bf16"):
        raise ValueError("WS INT8 prefill slots take bf16 input and an fp32 or bf16 output")
    tile_order = normalize_fitq2_tile_order(tile_order, fitq_n64_major=fitq_n64_major)
    if tile_order != "input_major" and (int(hidden_size) % 64 or int(intermediate_size) % 64):
        raise ValueError("FITQ 2.0 tile_order='n64_major' requires hidden and intermediate sizes divisible by 64")
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("mixed Trellis route IDs must be int32 or int64")
    if int(size_m) * int(top_k) > torch.iinfo(torch.int32).max:
        raise ValueError("mixed Trellis routed-row count must fit in int32")
    markers = None if tier_bits is None else tuple(int(b) for b in tier_bits)
    slot_class = ws8s_plan(markers, slot_class=slot_class)
    menu = ws8s_class_menu(slot_class)
    arch = _resolve_target_cc()
    slot_kernel = ws8s_slot_kernel(arch, ws_shared_fc1_rotation=ws_shared_fc1_rotation)
    route_num_experts = int(route_num_experts)
    descriptor_bits = _descriptor_bits(route_num_experts)
    fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = (int(v) for v in force_tile_config)
    # The paired planner's WS tile rule: unequal or 192-wide N tiles ride ws_tile_n, the tier kernels plan N128.
    ws_tile_n = None
    if fc1_tile_n != fc2_tile_n or 192 in (fc1_tile_n, fc2_tile_n):
        ws_tile_n = (fc1_tile_n, fc2_tile_n)
        fc1_tile_n = fc2_tile_n = 128

    def make_kernel(num_experts: int, marker: int) -> W4A16FusedMoeKernel:
        # compile_mixed_trellis's make_kernel for the fused WS A8 tiers.
        return W4A16FusedMoeKernel(
            size_m=size_m, hidden_size=hidden_size, intermediate_size=intermediate_size, num_experts=num_experts,
            top_k=top_k, activation=activation, swiglu_limit=swiglu_limit, apply_router_weight_on_input=False,
            zero_fc2_output=False, fc1_tile_n=fc1_tile_n, fc1_tile_k=fc1_tile_k, fc2_tile_n=fc2_tile_n,
            fc2_tile_k=fc2_tile_k, moe_block_size=moe_block_size, max_m_blocks=max_m_blocks,
            fc2_moe_block_size=moe_block_size, fc2_schedule_route_block_factor=1, element_dtype="fp16",
            fc2_dtype="fp16", weight_layout="trellis_t256", scale_format="e4m3_k32", w13_layout="trellis_t256_proj",
            trellis_bits=int(marker), trellis_codebook=FITQ, mixed_fitq_row_scales=True,
            tile_order=tile_order, intermediate_rotation=True, full_rotation=True,
            workspace_sms=workspace_sms, rotation_input_dtype=rotation_input_dtype, broadcast_suh=broadcast_suh,
            direct_topk_routes=False, schedule_whole_tiles=True, fused_input_rotation=False,
            activation_output_a8=True,
        )

    # Expert counts are runtime data; the stock constructors see E per tier and 2E in the driver (as (b)).
    menu_tiers = tuple(make_kernel(route_num_experts, m) for m in menu)
    driver = make_kernel(2 * route_num_experts, menu[0])
    common = dict(
        driver=driver, menu_tiers=menu_tiers, slot_class=slot_class, max_shared_mem=int(max_shared_mem),
        descriptor_bits=descriptor_bits, ws_tile_n=ws_tile_n, dynamic_tiles=ws_dynamic_tiles, prerotate=ws_prerotate,
        full_rotation_output_dtype=full_rotation_output_dtype, broadcast_svh=broadcast_svh, accum_bits=ws_accum_bits,
        route_num_experts=route_num_experts,
    )
    if ragged:
        if int(intermediate_size) % 128 or not 1 <= int(intermediate_size) // 128 <= A8R_RAGGED_MASK:
            raise ValueError(f"ragged WS INT8 prefill slots: intermediate_size {intermediate_size} must be 1.."
                             f"{A8R_RAGGED_MASK} blocks of 128")
        common["ragged"] = True
    if slot_kernel == "sm120":
        kernel = FitqWsA8SlotsSM120(**common)
    else:
        kernel = FitqWsA8SlotsGeneric(shared_fc1_rotation=ws_shared_fc1_rotation, **common)
    if not ws8s_ctas_fit(kernel.shared_words * 4, kernel.blocks_per_sm, max_shared_mem):
        raise ValueError(f"WS INT8 prefill slot class {slot_class}: {kernel.blocks_per_sm} CTA(s)/SM of "
                         f"{kernel.shared_words * 4} B dynamic + {WS8S_STATIC_SMEM} B static shared memory do not fit "
                         f"the SM (per-block limit {int(max_shared_mem)})")
    coop = getattr(kernel, "_coop_fc2_layout", None) if getattr(kernel, "ws_coop_fc2", False) else None
    if coop is not None and not ws8s_ctas_fit(coop["smem_bytes"], coop["ctas_per_sm"], max_shared_mem):
        raise ValueError(f"WS INT8 prefill slot class {slot_class}: the cooperative FC2's {coop['ctas_per_sm']} CTAs/SM "
                         f"of {coop['smem_bytes']} B + {WS8S_STATIC_SMEM} B static shared memory do not fit the SM")
    device = int(torch.cuda.current_device())
    from . import fitq_ws_a8 as ws
    from . import mixed_trellis as mt     # compile entry points looked up there: the planner's AOT fakes apply

    topk_sum = ws.compile_fitq_topk_sum_a8(
        topk=top_k, hidden_size=hidden_size, num_experts=route_num_experts, route_num_experts=route_num_experts,
        route_ids_dtype=route_ids_dtype, use_expert_map=True, full_rotation_output_dtype=full_rotation_output_dtype,
        broadcast_svh=broadcast_svh, in_kernel_finalize=bool(kernel.ws_fc2_in_kernel_finalize),
        accum_bits=int(kernel.ws_accum_bits), size_m=int(size_m), slice_halves=int(kernel.ws_fc2_slice_halves),
        launch_geometry=kernel.ws_launch_geometry,
        tok_exp_rel_off=int(kernel.ws_tok_exp_off - kernel.WS_ACCUM_BASE_OFF), row_addresses=False,
    )
    cache_key = ("fitq2_slots_ws_a8", device, kernel.__cache_key__, str(route_ids_dtype), int(size_m),
                 int(max_m_blocks))
    meta = dict(
        topk_sum=topk_sum, sms=int(sms), workspace_sms=workspace_sms, route_num_experts=route_num_experts,
        total_experts=route_num_experts, broadcast_suh=bool(broadcast_suh), broadcast_svh=bool(broadcast_svh),
    )
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return replace(cached, **meta)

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
    out_dtype = cutlass.BFloat16 if full_rotation_output_dtype == "bf16" else cutlass.Float32
    compile_args = (
        gptr(_cutlass_element_dtype(rotation_input_dtype)),
        tensor(f16, compile_rows * hidden_size),
        tensor(f16, compile_rows * hidden_size),
        *(a for _ in range(WS8S_SLOTS) for a in slot_args()),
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
        *(Int32(menu[s % len(menu)]) for s in range(WS8S_SLOTS)),
        *(placeholder for _ in range(3 * WS8S_SLOTS)),
        Int32(route_num_experts),
        gptr(f16),                                         # down_svh_ptr
        gptr(out_dtype),                                   # output_ptr
        Int32(0),                                          # accum_shift
    )
    compile_kwargs = {"ragged_map_ptr": gptr(cutlass.Int32, 4)} if ragged else {}
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=cache_key)
    compiled = mt.b12x_compile(
        kernel,
        *compile_args,
        compile_spec=KernelCompileSpec.from_key("moe.w4a16.fitq2_slots_ws_a8", WS8S_VERSION, cache_key),
        dsl_compile_options=OptLevel(2),
        **compile_kwargs,
    )
    result = FitqSlotsWsA8CompileResult(
        compiled=compiled, trellis_lut=mt._trellis256_execution_lut(torch.device("cuda", device), FITQ),
        kernel=kernel, size_m=int(size_m), hidden_size=int(hidden_size), intermediate_size=int(intermediate_size),
        top_k=int(top_k), trellis_codebook=FITQ, moe_block_size=int(moe_block_size), max_m_blocks=int(max_m_blocks),
        shared_memory_bytes=int(kernel.shared_words * 4), rotation_input_dtype=str(rotation_input_dtype),
        route_ids_dtype=route_ids_dtype, tile_order=tile_order,
        fitq2_routed_layout=fitq2_routed_layout_tag(FITQ, tile_order), activation=activation,
        slot_class=slot_class, code_menu=tuple(menu), fitq_code_menu=ws8s_code_menu_mask(menu),
        slot_kernel=slot_kernel, blocks_per_sm=int(kernel.blocks_per_sm),
        fc1_tile_k=fc1_tile_k, fc1_tile_n=int(kernel.ws_tiles[0]), fc2_tile_k=fc2_tile_k,
        fc2_tile_n=int(kernel.ws_tiles[1]), fitq_ws_a8_abi_version=int(kernel.WS_ABI_VERSION),
        fitq_ws_a8_accum_bits=int(kernel.ws_accum_bits), fitq_ws_a8_workspace_words=int(kernel.ws_workspace_words),
        fitq_ws_a8_tok_exp_off=int(kernel.ws_tok_exp_off), fitq_ws_a8_prerotate=bool(kernel.ws_prerotate_a8),
        fitq_ws_a8_in_kernel_finalize=bool(kernel.ws_fc2_in_kernel_finalize),
        fitq_ws_a8_shared_rotation=bool(kernel.ws_shared_rot), ws_coop_fc2=bool(kernel.ws_coop_fc2),
        ragged=bool(ragged),
        **meta,
    )
    _CACHE[cache_key] = result
    return result


# ----------------------------------------------------------------------------------------------- bind
@dataclass(frozen=True)
class FitqSlotsWsA8Binding:
    """Validated fixed artifacts of one layer on a WS INT8 prefill slot binary (all four slots bound), with the
    certified fused-reduce shift."""

    launch: FitqSlotsWsA8CompileResult
    k: int
    codes: tuple[int, ...]                        # WS8S_SLOTS markers; absent slots 0
    counts: tuple[tuple[int, int, int], ...]      # WS8S_SLOTS (gate, up, down); absent slots zeros
    tiers: tuple[object, ...]                     # the k resident tiers as bound (Q unit headers attached)
    global_to_combined: torch.Tensor
    descriptor_map: torch.Tensor
    rotations: object
    total_experts: int
    route_num_experts: int
    device: torch.device
    sentinel: torch.Tensor
    tier_pointers: tuple[tuple[object, ...], ...]
    descriptor_map_ptr: object
    intermediate_rotations_ptr: object
    gate_suh_ptr: object
    up_suh_ptr: object
    global_to_combined_ptr: object
    down_svh_ptr: object
    w2_fitq_scale_bound: float
    fitq_ws_a8_accum_shift: int
    fitq_ws_a8_certified: bool = True
    # Ragged (#1537): the layer's int32[3 * E] map (kept alive here) and its pointer; None for uniform layers.
    ragged_map: torch.Tensor | None = None
    ragged_map_ptr: object = None


def compute_fitq_w2_scale_bound_slots(
    *,
    w2_srows: Sequence[torch.Tensor],
    code_max_mag: Sequence[float],
    down_svh: torch.Tensor,
    hidden_size: int,
    broadcast_svh: bool,
    descriptor_map: torch.Tensor,
    descriptor_bits: int,
    total_experts: int,
) -> tuple[float, float]:
    """``compute_fitq_w2_scale_bound`` for ``k`` slots: per slot ``s`` its ``B_w2_s = max over the down experts the
    descriptor maps to slot s of (max_j |w2_srow[local, b, j]| * max_m |down_svh[svh_e, b, m]|)`` per H128 block ``b``,
    then ``B_w2 = max_s B_w2_s`` and ``B_eff = max_s C_s * u_s * B_w2_s``. A maximum over experts: independent of slot
    order, and equal to the paired bound for the same experts when ``k <= 2``. Fails closed on non-finite tables."""
    hidden = int(hidden_size)
    if hidden <= 0 or hidden % 128:
        raise ValueError(f"FITQ WS A8 scale bound requires hidden_size divisible by 128, got {hidden}")
    if len(w2_srows) != len(code_max_mag) or not 1 <= len(w2_srows) <= WS8S_SLOTS:
        raise ValueError("FITQ WS A8 slot scale bound needs one row-scale table and one code magnitude per slot")
    if not all(math.isfinite(float(v)) and float(v) > 0 for v in code_max_mag):
        raise ValueError("FITQ WS A8 requires finite positive code magnitudes")
    svh_f = down_svh.detach().float()
    srows = [s.detach().float() for s in w2_srows]
    if not (bool(torch.isfinite(svh_f).all().item()) and all(bool(torch.isfinite(s).all().item()) for s in srows)):
        raise ValueError("FITQ WS A8 requires finite w2_global_scale and down_svh tensors")
    n_h128 = hidden // 128
    if int(svh_f.numel()) == 0 or int(svh_f.numel()) % hidden:
        raise ValueError(f"FITQ WS A8 down_svh element count {int(svh_f.numel())} is not a positive multiple of "
                         f"{hidden}")
    svh_rows = int(svh_f.numel()) // hidden
    if broadcast_svh and svh_rows != 1:
        raise ValueError(f"FITQ WS A8 broadcast_svh=True expects 1 SVH row, got {svh_rows}")
    svh_blk = svh_f.abs().reshape(svh_rows, n_h128, 128).amax(dim=-1)
    tot_e = int(total_experts)
    d_row2 = descriptor_map.detach().reshape(-1)[2 * tot_e:3 * tot_e].to(device=svh_f.device, dtype=torch.int64)
    valid = d_row2 >= 0
    d_slot = d_row2 >> int(descriptor_bits)
    d_local = d_row2 & ((1 << int(descriptor_bits)) - 1)
    bounds = []
    for s, srow_f in enumerate(srows):
        if int(srow_f.numel()) % hidden:
            raise ValueError(f"FITQ WS A8 slot {s} w2_global_scale count {int(srow_f.numel())} is not divisible by "
                             f"hidden_size={hidden}")
        fc2_e = int(srow_f.numel()) // hidden
        sel = valid & (d_slot == s) & (d_local < fc2_e)
        comb_idx = torch.nonzero(sel, as_tuple=False).reshape(-1)
        if fc2_e <= 0 or int(comb_idx.numel()) == 0:
            bounds.append(0.0)
            continue
        srow_blk = srow_f.abs().reshape(fc2_e, n_h128, 128).amax(dim=-1)
        s_sel = srow_blk.index_select(0, d_local.index_select(0, comb_idx).to(srow_blk.device))
        if broadcast_svh:
            v_sel = svh_blk
        elif int(comb_idx.max().item()) < svh_rows:
            v_sel = svh_blk.index_select(0, comb_idx.to(svh_blk.device))
        else:
            v_sel = svh_blk.amax(dim=0, keepdim=True)
        bounds.append(float((s_sel * v_sel).amax().item()))
    b_w2 = max(bounds)
    b_eff = max(float(c) * b for c, b in zip(code_max_mag, bounds))
    if not (math.isfinite(b_w2) and math.isfinite(b_eff)) or b_w2 < 0.0 or b_eff < 0.0:
        raise ValueError(f"FITQ WS A8 invalid weight-scale bound: B_w2={b_w2}, B_eff={b_eff}")
    return float(b_w2), float(b_eff)


def _tier_codebook(tier) -> str:
    cb = tier.trellis_codebook
    return normalize_codebook(cb) if isinstance(cb, int) and not isinstance(cb, bool) else str(cb).strip().lower()


def bind_fitq2_slots_ws_a8(
    tiers: Sequence[object],
    codes: Sequence[int],
    global_to_combined: torch.Tensor,
    descriptor_map: torch.Tensor,
    rotations,
    launch: FitqSlotsWsA8CompileResult,
    *,
    counts: Sequence[Sequence[int]],
    fitq_units: Sequence[float | None] | None = None,
    n_blocks: Sequence[int] | None = None,
) -> FitqSlotsWsA8Binding:
    """Validate one layer's resident slots, bind all :data:`WS8S_SLOTS` ABI slots and certify the fused-reduce shift.

    Ragged launches (#1537) need ``n_blocks``: the local 128-neuron block count of every combined expert on this rank.
    Each slot's storage is then its experts back to back in slot-local order, every expert the uniform layout of a
    layer of its own width (:func:`.fitq2_slots.bind_mixed_trellis_slots`). The shift is certified for the launch's
    ``intermediate_size`` (the largest width, which bounds every expert's K sum) from the row scales of the experts
    that have a block; the row scales of an expert without one are never read and may hold anything.

    The storage contract is :func:`.fitq2_slots.bind_mixed_trellis_slots`'s (projection-tight slot storage, ``3 x E``
    descriptors, a permutation ``global_to_combined``, ``E``-row rotation tables). With ``broadcast_suh`` the kernels
    read one SUH row for every expert, so the up and gate SUH tables hold exactly one row (``H`` values), as SVH does
    with ``broadcast_svh``; with the shared FC1 rotation the two must be equal. Host only: bind before graph
    capture."""
    from .fitq_ws_a8 import FITQ_WS_A8_CODE_MAX_MAG, compute_fitq_ws_a8_accum_shift
    from .mixed_trellis import (
        _descriptor_bits,
        _fitq_q_bind_tier,
        _fitq_q_code_max_mag,
        _mixed_trellis_tier_pointers,
        _validate_mixed_trellis_tier_storage,
    )
    from .fitq2_slots import (
        _validate_ragged_tier_storage,
        ragged_map_words,
        slot_sentinel,
        validate_abi_slots,
        validate_slot_layer,
    )

    if tiers and tiers[0].w13.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("slot ABI binding validates on the host; bind before graph capture")
    if not isinstance(launch, FitqSlotsWsA8CompileResult):
        raise TypeError("bind_fitq2_slots_ws_a8 needs a WS INT8 prefill slot launch (compile_fitq2_slots_ws_a8)")
    k = len(codes)
    if len(tiers) != k:
        raise ValueError(f"slot ABI: {k} codes but {len(tiers)} tiers")
    if not tiers:
        raise ValueError("slot ABI: a layer binds at least one code")
    if fitq_units is not None and len(fitq_units) != k:
        raise ValueError(f"slot ABI: fitq_units must hold {k} entries")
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
    validate_slot_layer(codes, counts, rows, menu=launch.code_menu, gated=gated, descriptor_bits=descriptor_bits,
                        experts=E, path=launch.path)
    ragged = bool(getattr(launch, "ragged", False))
    if ragged != (n_blocks is not None):
        raise ValueError("slot ABI: a ragged launch binds with n_blocks, any other launch without"
                         f" (launch ragged={ragged})")
    region_blocks = ragged_map = None
    if ragged:
        if len(n_blocks) != E:
            raise ValueError(f"slot ABI (ragged): n_blocks must hold E={E} entries, got {len(n_blocks)}")
        words, region_blocks = ragged_map_words(rows, counts, n_blocks, gated=gated, descriptor_bits=descriptor_bits,
                                                max_blocks=launch.intermediate_size // 128)
        ragged_map = torch.tensor(words, dtype=torch.int32, device=device)

    bound = []
    for s, (tier, code, (gate, up, down)) in enumerate(zip(tiers, codes, counts)):
        if _tier_codebook(tier) != FITQ:
            raise ValueError(f"slot ABI: slot {s} uses codebook {_tier_codebook(tier)!r}, expected 'fitq'")
        tier_order = normalize_fitq2_tile_order(getattr(tier, "tile_order", "input_major"))
        if tier_order != launch.tile_order:
            raise ValueError(f"slot ABI: slot {s} uses tile_order {tier_order!r}, the binary {launch.tile_order!r}")
        q_code = FITQ_Q_WIDTHS.get(int(code))
        unit = None if fitq_units is None else fitq_units[s]
        tier, bound_unit = _fitq_q_bind_tier(tier, q_code, unit)
        if ragged:
            _validate_ragged_tier_storage(s, tier, int(code), *region_blocks[s], down,
                                          hidden_size=launch.hidden_size, device=device)
            mag = _fitq_q_code_max_mag(q_code, bound_unit) if q_code else float(FITQ_WS_A8_CODE_MAX_MAG[int(code)])
            bound.append((tier, q_code, mag))
            continue
        fc2 = _validate_mixed_trellis_tier_storage(
            name=f"slot{s}", tier=tier, expected_experts=max(gate, up, 1), bits=int(code),
            hidden_size=launch.hidden_size, intermediate_size=launch.intermediate_size, device=device,
            gate_experts=gate, up_experts=up, fitq=True,
        )
        if fc2 != down:
            raise ValueError(f"slot ABI: slot {s} W2 holds {fc2} down experts, counts say {down}")
        mag = _fitq_q_code_max_mag(q_code, bound_unit) if q_code else float(FITQ_WS_A8_CODE_MAX_MAG[int(code)])
        bound.append((tier, q_code, mag))

    H = launch.hidden_size
    inter_cols = (3 if gated else 2) * launch.intermediate_size
    suh_ok = (H,) if launch.broadcast_suh else (E * H,)
    svh_ok = (H,) if launch.broadcast_svh else (E * H,)
    checks = [("intermediate rotations", rotations.intermediate, (E * inter_cols,)),
              ("up SUH", rotations.up_suh, suh_ok), ("down SVH", rotations.down_svh, svh_ok)]
    if gated:
        if rotations.gate_suh is None:
            raise ValueError("slot ABI: gate SUH is required for gated activations")
        checks.append(("gate SUH", rotations.gate_suh, suh_ok))
    elif rotations.gate_suh is not None:
        raise ValueError("slot ABI: gate SUH must be None for ungated activations")
    for name, table, sizes in checks:
        if (table.dtype != torch.float16 or table.device != device or not table.is_contiguous()
                or int(table.numel()) not in sizes or int(table.data_ptr()) % 16):
            raise ValueError(f"slot ABI: {name} must be contiguous fp16 on {device}, {' or '.join(map(str, sizes))} "
                             f"elements, 16-B aligned")
    if launch.fitq_ws_a8_shared_rotation:
        # The shared row rotates with the gate SUH for both projections (the paired bind's check).
        if rotations.up_suh.data_ptr() != rotations.gate_suh.data_ptr() and not torch.equal(
                rotations.up_suh.reshape(-1)[:H], rotations.gate_suh.reshape(-1)[:H]):
            raise ValueError("FITQ WS A8 shared FC1 rotation requires identical gate and up SUH")

    bound_srows = [t.w2_global_scale for t, _, _ in bound]
    bound_descriptor = descriptor_map
    if ragged:
        # An expert without a block reads no row scale and adds nothing: it is left out of the bound (its down
        # descriptor is marked unrouted in a copy, and its rows of the copy of the table are zeroed, since they may
        # hold anything).
        bound_descriptor = descriptor_map.detach().clone().view(-1)   # a [3, E] map is accepted: index it flat
        bound_srows = [t.detach().clone() for t in bound_srows]
        mask = (1 << descriptor_bits) - 1
        for e, n in enumerate(n_blocks):
            if int(n) == 0:
                d = int(rows[2][e])
                bound_srows[d >> descriptor_bits].view(-1, H)[d & mask] = 0.0
                bound_descriptor[2 * E + e] = -1
    w2_bound, eff_bound = compute_fitq_w2_scale_bound_slots(
        w2_srows=bound_srows, code_max_mag=[m for _, _, m in bound],
        down_svh=rotations.down_svh, hidden_size=H, broadcast_svh=launch.broadcast_svh,
        descriptor_map=bound_descriptor, descriptor_bits=descriptor_bits, total_experts=E,
    )
    accum_shift = compute_fitq_ws_a8_accum_shift(
        intermediate_size=int(launch.intermediate_size), top_k=int(launch.top_k),
        accum_bits=int(launch.fitq_ws_a8_accum_bits), effective_weight_bound=eff_bound,
    )

    guard = slot_sentinel(device)
    gaddr = int(guard.data_ptr())

    def absent_pointers():
        w = make_ptr(cutlass.Int32, gaddr, cute.AddressSpace.gmem, assumed_align=16)
        g = make_ptr(cutlass.Float32, gaddr + 16, cute.AddressSpace.gmem, assumed_align=16)
        return (w, w, w, w, g, g)

    pointers = tuple(_mixed_trellis_tier_pointers(t, q_headers=q is not None) for t, q, _ in bound)
    pointers += tuple(absent_pointers() for _ in range(WS8S_SLOTS - k))
    abi_codes = tuple(int(c) for c in codes) + (WS8S_ABSENT_CODE,) * (WS8S_SLOTS - k)
    abi_counts = counts + ((0, 0, 0),) * (WS8S_SLOTS - k)
    validate_abi_slots(abi_codes, abi_counts, k)

    def f16_ptr(t):
        return make_ptr(cutlass.Float16, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    return FitqSlotsWsA8Binding(
        launch=launch, k=k, codes=abi_codes, counts=abi_counts, tiers=tuple(t for t, _, _ in bound),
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
        w2_fitq_scale_bound=float(w2_bound), fitq_ws_a8_accum_shift=int(accum_shift),
        ragged_map=ragged_map,
        ragged_map_ptr=None if ragged_map is None else make_ptr(
            cutlass.Int32, ragged_map.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
    )


# ----------------------------------------------------------------------------------------------- buffers + run
def make_fitq2_slots_ws_a8_buffers(launch: FitqSlotsWsA8CompileResult, *, device: torch.device, sms: int):
    """The paired fused WS A8 buffers (zeroed workspace, typed scratch contract) at the compiled capacity."""
    from .mixed_trellis import _make_mixed_trellis_buffers

    return _make_mixed_trellis_buffers(launch, device=device, sms=sms, route_num_experts=launch.route_num_experts)


def run_fitq2_slots_ws_a8(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    binding: FitqSlotsWsA8Binding,
    buffers,
) -> torch.Tensor:
    """Run a graph-safe WS INT8 prefill slot launch: route pack, prerotation, FC1 + act + INT8, FC2 direct reduce,
    top-k finalize. The buffers' typed contract, extents and non-aliasing are checked on the host (no GPU reads)."""
    from .mixed_trellis import _validate_fitq_ws_a8_runtime_contract

    launch = binding.launch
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
    out_bf16 = launch.topk_sum.full_rotation_output_dtype == "bf16"
    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    if (tuple(buffers.output.shape) not in {(m, launch.hidden_size), (launch.size_m, launch.hidden_size)}
            or buffers.output.dtype != out_dtype or buffers.output.device != binding.device
            or not buffers.output.is_contiguous() or int(buffers.output.data_ptr()) % 16):
        raise ValueError("slot ABI output buffer has the wrong shape, dtype, device or alignment")
    accum_shift = _validate_fitq_ws_a8_runtime_contract(x, topk_weights, topk_ids, binding, buffers)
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
        expert_counts=buffers.expert_counts,
    )
    stream = current_cuda_stream()
    extra = {}
    if getattr(launch, "ragged", False):
        if binding.ragged_map_ptr is None:
            raise ValueError("slot ABI: a ragged launch needs a binding made with n_blocks")
        extra["ragged_map_ptr"] = binding.ragged_map_ptr
    codes = binding.codes
    gate = tuple(c[0] for c in binding.counts)
    up = tuple(c[1] for c in binding.counts)
    down = tuple(c[2] for c in binding.counts)
    out_ptr = make_ptr(cutlass.BFloat16 if out_bf16 else cutlass.Float32, buffers.output.data_ptr(),
                       cute.AddressSpace.gmem, assumed_align=16)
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
        down_svh_ptr=binding.down_svh_ptr,
        output_ptr=out_ptr,
        accum_shift=Int32(accum_shift),
        **extra,
    )
    fc2_src = (buffers.fc2.data_ptr() if launch.fitq_ws_a8_in_kernel_finalize
               else buffers.workspace.data_ptr() + launch.kernel.WS_ACCUM_BASE_OFF)
    launch.topk_sum.compiled(
        make_ptr(cutlass.Float16, fc2_src, cute.AddressSpace.gmem, assumed_align=16),
        out_ptr,
        make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32 if topk_ids.dtype == torch.int32 else cutlass.Int64, topk_ids.data_ptr(),
                 cute.AddressSpace.gmem, assumed_align=4 if topk_ids.dtype == torch.int32 else 8),
        binding.global_to_combined_ptr,
        binding.down_svh_ptr,
        Int32(launch.topk_sum.num_experts),
        Int32(launch.topk_sum.route_num_experts),
        m,
        stream,
        Int32(accum_shift),
    )
    return buffers.output[:m]


__all__ = [
    "FitqSlotsWsA8Binding",
    "FitqSlotsWsA8CompileResult",
    "WS8S_MOE_BLOCK_SIZE",
    "bind_fitq2_slots_ws_a8",
    "compile_fitq2_slots_ws_a8",
    "compute_fitq_w2_scale_bound_slots",
    "make_fitq2_slots_ws_a8_buffers",
    "run_fitq2_slots_ws_a8",
    "ws8s_code_menu_mask",
    "ws8s_ctas_fit",
    "ws8s_plan",
    "ws8s_slot_kernel",
]
