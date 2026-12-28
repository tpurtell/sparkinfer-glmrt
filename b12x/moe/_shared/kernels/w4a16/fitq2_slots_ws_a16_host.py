"""WS A16 prefill for FITQ 2.0 and EXL3 on the four-slot ABI (#1053, #1479).

The kernel is :mod:`.fitq2_slots_ws_a16`. The ABI is ticket (b)'s (:mod:`.fitq2_slots`, DESIGN-1053
section 1.4(i)): all four slots bound, absent slots on the shared sentinel guard with code 0 and zero counts, one
``total_experts = E`` for descriptors (``3 x E``) and rotations. :func:`.fitq2_slots.compile_fitq2_slots` delegates
here for ``activations="a16", warp_specialized=True``.

Entry points:

- :func:`compile_fitq2_slots_ws_a16`: one class binary per (arch, geometry, width class, tile order, planner options);
- :func:`bind_ws_a16_slots`: the section 1.4(i) binding of one layer (host validation, fails closed);
- :func:`make_ws_a16_slot_buffers`, :func:`run_bound_ws_a16_slots`: the paired WS A16 program's buffers and launch
  sequence (route pack, FC1, activation, FC2, top-k sum);
- :func:`bench_backend`: the ``a16p`` backend of ``benchmarks/bench_fitq2_general.py`` (``--general
  b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16_host:bench_backend``).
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
from b12x._lib.utils import make_ptr
from b12x.moe._shared.kernels.activations import (
    is_gated_moe_activation,
    normalize_moe_activation,
    normalize_swiglu_limit_for_activation,
)
from b12x.moe._shared.trellis_codebooks import (
    FITQ,
    fitq2_routed_layout_tag,
    normalize_fitq2_tile_order,
    normalize_mixed_codebook,
)

from .fitq2_slots import (
    FITQ2_CODE_LADDER,
    SLOT_COUNT,
    FitqSlotsBinding,
    FitqSlotsCompileResult,
    _exl3_a16_class,
    bind_mixed_trellis_slots,
    make_slot_buffers,
    run_bound_mixed_trellis_slots,
)
from .fitq2_slots_ws_a16 import (
    WS16S_CLASSES,
    WS16S_VERSION,
    FitqWsA16Slots,
    ws16s_canonical_kind,
    ws16s_class_for,
    ws16s_class_menu,
    ws16s_marker_kind,
)
from .k4_mul1_policy import resolve_k4_mul1_ws_policy
from .kernel import W4A16FusedMoeKernel, _cutlass_element_dtype, _fake_m_for_specialization
from .mixed_trellis_ws import ws_prerotate_default

PATH = "a16_prefill"
# Route block of a plan that names none: the WS A16 programs take 16, 32 or 64 rows, never the decodes' 8.
WS16S_MOE_BLOCK_SIZE = 64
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
    tile_order: str | None = None,
    fitq_n64_major: bool | None = None,
    swiglu_limit: float | None = None,
    activation: str = "silu",
    moe_block_size: int = WS16S_MOE_BLOCK_SIZE,
    rotation_input_dtype: str = "bf16",
    full_rotation_output_dtype: str = "fp32",
    route_ids_dtype: torch.dtype = torch.int32,
    workspace_sms: int | None = None,
    activations: str = "a16",
    warp_specialized: bool = True,
    ws_dynamic_tiles: bool = False,
    ws_input_stages: int | None = None,
    ws_prerotate: bool | None = None,
    ragged: bool = False,
    **options,
) -> FitqWsA16SlotsCompileResult:
    """Compile the WS A16 prefill class binary serving layers with up to four codes of one class menu.

    ``ragged`` (#1537, FITQ only): a program for layers whose experts have their own intermediate widths in
    128-neuron blocks; it takes ``ragged_map_ptr`` and binds with ``n_blocks`` (:func:`bind_ws_a16_slots`).
    ``ragged=False`` programs are unchanged.

    EXL3 uses the full MUL1 or MCG menu for every subset of 1..4 native width keys (25 for MUL1 K2.5).
    ``tier_bits`` (1..4 FITQ 2.0 markers) picks the smallest class holding them; ``slot_class`` (``"M"`` or
    ``"X"``) names it directly; given both, the codes must lie in that class. ``route_num_experts`` is the layer's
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
    codebook = normalize_mixed_codebook(trellis_codebook)
    ragged = bool(ragged)
    if ragged and codebook != FITQ:
        raise ValueError("WS A16 prefill slots: ragged expert width (#1537) exists for FITQ 2.0 only")
    if ragged and int(intermediate_size) % 128:
        raise ValueError("WS A16 prefill slots: ragged expert width needs an intermediate size in 128-blocks")
    activation = normalize_moe_activation(activation)
    is_gated = is_gated_moe_activation(activation)
    if not is_gated:
        swiglu_limit = normalize_swiglu_limit_for_activation(activation, swiglu_limit)
    tile_order = normalize_fitq2_tile_order(tile_order, fitq_n64_major=fitq_n64_major)
    if int(moe_block_size) not in (16, 32, 64):
        raise ValueError("WS A16 prefill slots need 16, 32 or 64-row route blocks")
    if tile_order != "input_major" and (int(hidden_size) % 64 or int(intermediate_size) % 64):
        raise ValueError("FITQ 2.0 tile_order='n64_major' requires hidden and intermediate sizes divisible by 64")
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("mixed Trellis route IDs must be int32 or int64")
    if rotation_input_dtype != "bf16" or full_rotation_output_dtype not in ("fp32", "bf16"):
        raise ValueError("WS A16 prefill slots take bf16 input and an fp32 or bf16 output")
    if codebook != FITQ:
        if tile_order != "input_major":
            raise ValueError("EXL3 WS A16 prefill slots require input_major tiles")
        slot_class = _exl3_a16_class(tier_bits, slot_class, codebook, "WS A16 prefill slots")
    elif tier_bits is not None:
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
    elif slot_class not in WS16S_CLASSES:
        raise ValueError(f"WS A16 prefill slots: unknown FITQ class {slot_class!r}")
    menu = ws16s_class_menu(slot_class)
    if ws_prerotate is None and codebook == FITQ:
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
            trellis_bits=int(marker), trellis_codebook=codebook, mixed_fitq_row_scales=codebook == FITQ,
            tile_order=tile_order, intermediate_rotation=True, full_rotation=True,
            workspace_sms=workspace_sms, rotation_input_dtype=rotation_input_dtype, broadcast_suh=False,
            direct_topk_routes=False, schedule_whole_tiles=True, fused_input_rotation=False,
            activation_output_a8=False,
        )

    # The paired constructor sees 2E = E + E placeholders. Each launch passes E and the per-slot counts.
    menu_tiers = tuple(make_kernel(route_num_experts, m) for m in menu)
    driver = make_kernel(2 * route_num_experts, menu[0])
    kernel = FitqWsA16Slots(
        driver=driver, menu_tiers=menu_tiers, slot_class=slot_class, max_shared_mem=int(max_shared_mem),
        descriptor_bits=descriptor_bits, ws_tile_n=ws_tile_n, input_stages=ws_input_stages,
        dynamic_tiles=bool(ws_dynamic_tiles), prerotate=ws_prerotate, **({"ragged": True} if ragged else {}),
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
    compile_kwargs = {"ragged_map_ptr": gptr(cutlass.Int32, 4)} if ragged else {}
    compiled = mt.b12x_compile(
        kernel,
        *compile_args,
        **compile_kwargs,
        compile_spec=KernelCompileSpec.from_key("moe.w4a16.fitq2_slots_ws_a16", WS16S_VERSION, cache_key),
        dsl_compile_options=OptLevel(2),
    )
    lay = kernel._ws_layout_default
    result = FitqWsA16SlotsCompileResult(
        compiled=compiled, topk_sum=topk_sum,
        trellis_lut=mt._trellis256_execution_lut(torch.device("cuda", device), codebook), kernel=kernel,
        size_m=int(size_m), hidden_size=int(hidden_size), intermediate_size=int(intermediate_size),
        top_k=int(top_k), total_experts=route_num_experts, route_num_experts=route_num_experts,
        trellis_codebook=codebook, moe_block_size=int(moe_block_size), max_m_blocks=int(max_m_blocks), sms=int(sms),
        shared_memory_bytes=int(kernel.shared_words * 4), rotation_input_dtype=str(rotation_input_dtype),
        route_ids_dtype=route_ids_dtype, tile_order=tile_order,
        fitq2_routed_layout=fitq2_routed_layout_tag(codebook, tile_order), activation=activation, live_rows=False,
        slot_class=slot_class, code_menu=tuple(menu), fitq_code_menu=fitq2_code_menu_mask_ws_a16(menu) if codebook == FITQ else 0,
        path=PATH, activations="a16", slot_kernel="generic", fitq_a8_decode=False, workspace_sms=workspace_sms,
        blocks_per_sm=int(kernel.blocks_per_sm), fc1_tile_k=fc1_tile_k, fc1_tile_n=int(kernel.ws_tiles[0]),
        fc2_tile_k=fc2_tile_k, fc2_tile_n=int(kernel.ws_tiles[1]), warp_specialized=True,
        ws_prerotate=bool(kernel.ws_prerotate), ws_dynamic=bool(kernel.ws_dynamic),
        ws_stages=(int(lay["a_stages"]), int(lay["bc_stages"])), ws_gather_scales=bool(kernel.ws_gather_scales),
        ragged=ragged,
    )
    _CACHE[cache_key] = result
    return result


# ----------------------------------------------------------------------------------------------- bind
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
    n_blocks: Sequence[int] | None = None,
) -> FitqSlotsBinding:
    """Bind FITQ row tables or EXL3 local expert scales with the same storage checks as A16 decode.

    A ragged launch (#1537) needs ``n_blocks`` (the local 128-neuron block count of every combined expert; storage
    as :func:`.fitq2_slots.bind_mixed_trellis_slots` describes). The rotations keep ``E`` rows of the full width:
    an expert's intermediate signs sit at the start of each of its full-width vectors, the rest is not used."""
    if not isinstance(launch, FitqWsA16SlotsCompileResult):
        raise TypeError("bind_ws_a16_slots needs a WS A16 slot launch (compile_fitq2_slots_ws_a16)")
    return bind_mixed_trellis_slots(tiers, codes, global_to_combined, descriptor_map, rotations, launch,
                                    counts=counts, fitq_units=fitq_units, n_blocks=n_blocks)


# ----------------------------------------------------------------------------------------------- run
def make_ws_a16_slot_buffers(launch: FitqWsA16SlotsCompileResult, *, device: torch.device, sms: int):
    """The paired WS A16 program's fixed buffers (``make_mixed_trellis_buffers``)."""
    return make_slot_buffers(launch, device=device, sms=sms)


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
    return run_bound_mixed_trellis_slots(x, topk_weights, topk_ids, binding, buffers)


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
    "WS16S_MOE_BLOCK_SIZE",
    "FitqWsA16SlotsCompileResult",
    "bench_backend",
    "bind_ws_a16_slots",
    "compile_fitq2_slots_ws_a16",
    "fitq2_code_menu_mask_ws_a16",
    "make_ws_a16_slot_buffers",
    "run_bound_ws_a16_slots",
]
