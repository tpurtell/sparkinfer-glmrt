"""Trellis slot ABI (#1053, DESIGN-1053 section 1.4(i)): planner, binder and runner of the general routed kernel.

EXL3 (#1479) uses generic A16 decode and WS A16 prefill with a full native width menu per codebook and
per-expert scales.

A layer uses ``k`` distinct codes (``1 <= k <= 4``). The general kernel binds all :data:`SLOT_COUNT` = 4 ABI slots:

| slot state | when | pointers | counts (gate, up, down) | code |
|---|---|---|---|---|
| resident | ``s < k`` | the slot's weight and row-scale regions (Q codes: row-scale tables with their unit header) | the layer's | the slot's marker |
| absent | ``k <= s < 4`` | one shared per-device sentinel guard (64 B, 128-B aligned, zero but a valid Q unit header) | 0, 0, 0 | 0 |

The descriptor and rotation stride is one ``total_experts = E``: descriptors ``int32[3 * E]`` (rows gate, up, down;
column = the combined expert id, CuteAFD's identity ``global_to_combined``), one ``E``-row set of rotation tables
(D10). The binder validates on the host and fails closed (:func:`validate_slot_layer`); the device dispatch tree's
default leaf traps.

Entry points:

- :func:`compile_fitq2_slots` (also ``compile_mixed_trellis(..., tier_bits=[...])``): one class binary per
  (arch, geometry, width class, tile order). ``tier_bits`` picks the smallest class holding those codes (any layer
  whose codes lie in that class's menu then binds to the same binary); ``slot_class`` names a class directly.
- :func:`bind_mixed_trellis_slots`: the section 1.4(i) binding of one layer.
- :func:`run_bound_mixed_trellis_slots`: graph-safe launch from a binding.
- :func:`bench_backend`: the general backend of ``benchmarks/bench_fitq2_general.py`` (#1053 ticket (f)).

Slot kernels: the routed INT8 decode (``activations="a8", a8_decode=True``, ticket (b)); the A16 decode
(``activations="a16"``, ticket (d)): the SM120 C6 dedicated kernel (:mod:`.fitq2_slots_c6_decode`) where every code
of the layer has a C6 body and the geometry is C6's, else the generic A16 decode (:mod:`.fitq2_slots_a16_decode`);
the WS INT8 prefill (``activations="a8", warp_specialized=True``, ticket (c): :mod:`.fitq2_slots_ws_a8`, host side in
:mod:`.fitq2_slots_ws_a8_host`); and the WS A16 prefill (``activations="a16", warp_specialized=True``, ticket (e):
:mod:`.fitq2_slots_ws_a16`, host side in :mod:`.fitq2_slots_ws_a16_host`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from operator import index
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
    EXL3_WIDTHS,
    MUL1,
    FITQ,
    FITQ_Q_WIDTHS,
    fitq2_routed_layout_tag,
    normalize_codebook,
    normalize_fitq2_tile_order,
    normalize_mixed_codebook,
    trellis_tile_u32,
)

from .fitq2_routed_a8_decode import A8R_RAGGED_MASK, A8R_RAGGED_MAX_OFFSET, A8R_RAGGED_SHIFT
from .fitq2_slots_a8_decode import (
    A8S_ABSENT_CODE,
    A8S_CLASSES,
    A8S_SLOTS,
    A8S_VERSION,
    W4A16MixedTrellisFitqA8DecodeSlots,
    a8s_class_for,
    a8s_class_menu,
    a8s_marker,
    a8s_marker_kind,
)
from .fitq2_slots_ws_a16 import ws16s_canonical_kind
from .fitq2_slots_ws_a8 import ws8s_canonical_kind
from .host import max_packed_route_slots
from .kernel import (
    W4A16FusedMoeKernel,
    _cutlass_element_dtype,
    _fake_m_for_specialization,
    pack_topk_routes_by_expert,
)

SLOT_COUNT = A8S_SLOTS
SLOT_ABI_VERSION = 1
# One bit per FITQ 2.0 routed code, in ladder order (the bridge info's ``fitq_code_menu`` bitmask, section 3).
FITQ2_CODE_LADDER = ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4",
                     "fq4p5", "fq5", "fq5p5", "fq6")
SENTINEL_BYTES = 64
_SENTINEL_UNIT = 0.5          # any positive finite fp32: the Q header a body would read for an absent slot
_SENTINELS: dict[torch.device, torch.Tensor] = {}
_CACHE: dict[tuple[object, ...], "FitqSlotsCompileResult"] = {}


def fitq2_code_menu_mask(markers: Sequence[int]) -> int:
    """Bitmask of a menu over :data:`FITQ2_CODE_LADDER`."""
    mask = 0
    for m in markers:
        mask |= 1 << FITQ2_CODE_LADDER.index(a8s_marker_kind(m))
    return mask


def slot_sentinel(device: torch.device) -> torch.Tensor:
    """The shared per-device guard every absent slot binds (64 B, 128-B aligned): zero words except the fp32 Q unit
    header in bytes 12..15, so a row-scale pointer ``guard + 16`` has a valid header before it. Allocated once,
    before any capture, and never freed (a few bytes per device)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    guard = _SENTINELS.get(device)
    if guard is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the slot sentinel must be allocated before graph capture")
        raw = torch.zeros(64, dtype=torch.int32, device=device)     # 256 B: holds a 128-B-aligned 64-B window
        off = (-int(raw.data_ptr()) % 128) // 4
        guard = raw[off:off + SENTINEL_BYTES // 4]
        guard.view(torch.float32)[3] = _SENTINEL_UNIT
        guard._fitq2_slot_storage = raw  # keep the allocation alive with the view
        _SENTINELS[device] = guard
    return guard


# ----------------------------------------------------------------------------------------------- compile
@dataclass(frozen=True)
class FitqSlotsCompileResult:
    """Launch metadata of one slot-ABI class binary (the fields run/bind need; buffers via
    :func:`make_slot_buffers`)."""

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
    fitq2_routed_layout: str | None
    activation: str
    live_rows: bool
    slot_class: str
    code_menu: tuple[int, ...]
    fitq_code_menu: int
    slot_count: int = SLOT_COUNT
    slot_abi_version: int = SLOT_ABI_VERSION
    path: str = "a8_decode"          # "a8_decode" (ticket (b)) | "a16_decode" (ticket (d))
    activations: str = "a8"
    fitq_a8_decode: bool = True
    slot_kernel: str = "a8"          # "a8" | "c6" (SM120 dedicated A16 decode) | "generic" (A16)
    direct_topk_routes: bool = False
    broadcast_suh: bool = False
    broadcast_svh: bool = False
    workspace_sms: int | None = None
    fc2_dtype: str = "fp16"
    row_addresses: bool = False
    fitq_ws_a8_fused_reduce: bool = False
    blocks_per_sm: int = 1
    fc1_tile_k: int = 64
    fc1_tile_n: int = 256
    fc2_tile_k: int = 64
    fc2_tile_n: int = 256
    warp_specialized: bool = False
    ws_prerotate: bool = False
    fused_input_rotation: bool = False
    # Pinned launch bound and shared bytes per GEMM route, trace order: (is_fc1, nt, b_sub, threads, ctas, smem).
    route_launches: tuple[tuple[int, ...], ...] = field(default=())
    # Ragged expert width (#1537): the program takes ``ragged_map_ptr`` and a binding made with ``n_blocks``.
    ragged: bool = False
    # Workspace specs of this compiled program by (route_num_experts, sms, workspace_sms) (slot_buffer_spec). One dict
    # shared by the result and its compile-cache replace() copies, so it holds one entry per workspace geometry.
    buffer_specs: dict = field(default_factory=dict, compare=False, repr=False)


def _validate_slot_plan(**kw) -> None:
    """The routed INT8 decode's refusals (:func:`a8r_validate_plan`) for a slot plan."""
    from .fitq2_routed_a8_decode import a8r_validate_plan

    a8r_validate_plan(half_unit=True, **kw)


def canonical_slot_marker(code: int, where: str) -> str:
    """FITQ 2.0 kind of a slot code that must be its canonical planner marker. The stored-width aliases 2 / 3 / 6
    (fq2 / fq3 / fq6) are refused: the slot ABI packs, header-checks and dispatches markers as given, and the
    device dispatch tree holds only the canonical ones (2020 / 2030 / 1046)."""
    kind = a8s_marker_kind(code)
    canonical = a8s_marker(kind)
    if int(code) != canonical:
        raise ValueError(f"{where}: code {int(code)} is the stored-width alias of {kind}; use its marker {canonical}")
    return kind


def compile_fitq2_slots(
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
    moe_block_size: int | None = None,
    rotation_input_dtype: str = "bf16",
    full_rotation_output_dtype: str = "fp32",
    route_ids_dtype: torch.dtype = torch.int32,
    workspace_sms: int | None = None,
    activations: str = "a8",
    a8_decode: bool | None = None,
    live_rows: bool = False,
    warp_specialized: bool = False,
    ragged: bool = False,
    **options,
) -> FitqSlotsCompileResult:
    """Compile a class binary serving layers with up to four codes of one class menu.

    ``ragged`` (#1537, routed INT8 decode, WS INT8 prefill, WS A16 prefill and generic A16 decode): a program for layers
    whose experts have their own intermediate widths in 128-neuron blocks (:func:`ragged_map_words`). ``ragged=False``
    programs are unchanged; a layer whose experts all have the full width binds those.
    EXL3 takes native integer width keys (25 for MUL1 K2.5). MUL1 supports A16 and INT8 decode.

    ``tier_bits`` (1..4 FITQ 2.0 markers) picks the smallest class holding them; ``slot_class`` (``"M"`` or
    ``"X"``) names it directly; given both, the codes must lie in
    that class. ``route_num_experts`` is the layer's ``E`` (the descriptor and rotation stride, D10). Other planner
    options must keep the routed INT8 decode's defaults (:func:`a8r_validate_plan`). ``a8_decode`` defaults to
    ``not warp_specialized``: ``warp_specialized=True`` is the WS prefill, INT8
    (:func:`.fitq2_slots_ws_a8_host.compile_fitq2_slots_ws_a8`) or A16
    (:func:`.fitq2_slots_ws_a16_host.compile_fitq2_slots_ws_a16`) by ``activations``. ``moe_block_size`` defaults to
    the path's own: 8 for the decodes, ``WS8S_MOE_BLOCK_SIZE`` / ``WS16S_MOE_BLOCK_SIZE`` for the WS prefills."""
    if a8_decode is None:
        a8_decode = not warp_specialized
    ws_a8 = activations == "a8" and warp_specialized and not a8_decode
    ws_a16 = activations == "a16" and warp_specialized and not a8_decode
    if ragged and not ((activations == "a8" and (a8_decode or ws_a8)) or (activations == "a16" and not a8_decode)):
        raise ValueError("ragged expert width (#1537) exists for the routed INT8 decode, the WS prefills and the "
                         "generic A16 decode (activations='a8', or activations='a16' with a8_decode=False)")
    if ws_a8 or ws_a16 or (activations == "a16" and not a8_decode):
        if ragged:
            options = dict(options, ragged=True)
        if ws_a8:
            from .fitq2_slots_ws_a8_host import WS8S_MOE_BLOCK_SIZE as default_block
            from .fitq2_slots_ws_a8_host import compile_fitq2_slots_ws_a8 as compile_path
        elif ws_a16:
            from .fitq2_slots_ws_a16_host import WS16S_MOE_BLOCK_SIZE as default_block
            from .fitq2_slots_ws_a16_host import compile_fitq2_slots_ws_a16 as compile_path
        else:
            default_block, compile_path = 8, _compile_fitq2_slots_a16
        if moe_block_size is None:
            moe_block_size = default_block
        return compile_path(
            size_m=size_m, hidden_size=hidden_size, intermediate_size=intermediate_size, top_k=top_k,
            route_num_experts=route_num_experts, max_m_blocks=max_m_blocks, sms=sms, max_shared_mem=max_shared_mem,
            force_tile_config=force_tile_config, tier_bits=tier_bits, slot_class=slot_class,
            trellis_codebook=trellis_codebook, tile_order=tile_order,
            fitq_n64_major=fitq_n64_major, swiglu_limit=swiglu_limit, activation=activation,
            moe_block_size=moe_block_size, rotation_input_dtype=rotation_input_dtype,
            full_rotation_output_dtype=full_rotation_output_dtype, route_ids_dtype=route_ids_dtype,
            workspace_sms=workspace_sms, live_rows=live_rows, **options,
        )
    if not a8_decode or activations != "a8":
        raise ValueError("the FITQ 2.0 slot ABI has a routed INT8 decode (activations='a8', a8_decode=True), an A16 "
                         "decode (activations='a16', a8_decode=False, warp_specialized=False) and a WS prefill "
                         "(activations='a8' or 'a16', a8_decode=False, warp_specialized=True); got "
                         f"activations={activations!r}, a8_decode={a8_decode}, warp_specialized={warp_specialized}")
    if moe_block_size is None:
        moe_block_size = 8
    options.pop("slot_kernel", None)
    options.pop("tier0_num_experts", None)
    options.pop("tier1_num_experts", None)
    activation = normalize_moe_activation(activation)
    is_gated = is_gated_moe_activation(activation)
    if not is_gated:
        swiglu_limit = normalize_swiglu_limit_for_activation(activation, swiglu_limit)
    tile_order = normalize_fitq2_tile_order(tile_order, fitq_n64_major=fitq_n64_major)
    codebook = normalize_mixed_codebook(trellis_codebook)
    if codebook == MUL1:
        if ragged:
            raise ValueError("ragged INT8 slots require FITQ row scales, incompatible with MUL1 expert scalars")
        if tile_order != "input_major":
            raise ValueError("MUL1 INT8 decode slots require input_major tiles")
        slot_class = _exl3_class(tier_bits, slot_class, codebook, "INT8 decode slots")
    elif slot_class == MUL1 or codebook != FITQ:
        raise ValueError("a8_decode requires the FITQ codebook or MUL1 slots")
    elif tier_bits is not None:
        tier_bits = tuple(int(b) for b in tier_bits)
        if not 1 <= len(tier_bits) <= SLOT_COUNT:
            raise ValueError(f"the slot ABI holds 1..{SLOT_COUNT} codes per layer, got {len(tier_bits)}")
        kinds = [canonical_slot_marker(b, "compile_fitq2_slots tier_bits") for b in tier_bits]
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"slot codes must be distinct, got {tier_bits}")
        need = a8s_class_for(tier_bits)
        if slot_class is None:
            slot_class = need
        a8s_class_menu(slot_class)              # refuses an unknown class
        if set(kinds) - set(A8S_CLASSES[slot_class]):
            raise ValueError(f"codes {tier_bits} are not all in class {slot_class} {A8S_CLASSES[slot_class]}")
    elif slot_class is None:
        raise ValueError("compile_fitq2_slots needs tier_bits or slot_class")
    menu = a8s_class_menu(slot_class)
    _validate_slot_plan(
        size_m=size_m, hidden_size=hidden_size, intermediate_size=intermediate_size, moe_block_size=moe_block_size,
        activation=activation, activations=activations, warp_specialized=warp_specialized,
        trellis_codebook=codebook, tier_bits=menu, mul1_slots=codebook == MUL1,
        options=dict(options, rotation_input_dtype=rotation_input_dtype),
    )
    if tile_order != "input_major" and (int(hidden_size) % 64 or int(intermediate_size) % 64):
        raise ValueError("FITQ 2.0 tile_order='n64_major' requires hidden and intermediate sizes divisible by 64")
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("mixed Trellis route IDs must be int32 or int64")
    from .mixed_trellis import _descriptor_bits

    route_num_experts = int(route_num_experts)
    descriptor_bits = _descriptor_bits(route_num_experts)
    fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = (int(v) for v in force_tile_config)

    def make_kernel(num_experts: int, marker: int) -> W4A16FusedMoeKernel:
        # The routed INT8 decode's tier objects as compile_mixed_trellis(a8_decode=True) builds them.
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

    # Expert counts are runtime data: the paired constructor's driver/tier count check sees E = E + 0 placeholders.
    menu_tiers = tuple(make_kernel(route_num_experts, m) for m in menu)
    driver = make_kernel(2 * route_num_experts, menu[0])
    kernel = W4A16MixedTrellisFitqA8DecodeSlots(
        driver=driver, menu_tiers=menu_tiers, slot_class=slot_class, descriptor_bits=descriptor_bits,
        live_rows=live_rows, tile_order=tile_order, ragged=bool(ragged),
    )
    if kernel.shared_words * 4 > int(max_shared_mem):
        raise ValueError(f"slot class {slot_class} needs {kernel.shared_words * 4} B of shared memory "
                         f"(device limit {int(max_shared_mem)})")
    device = int(torch.cuda.current_device())
    from . import mixed_trellis as mt     # compile entry points looked up there: the planner's AOT fakes apply

    topk_sum = mt.compile_w4a16_topk_sum(
        m=size_m, topk=top_k, hidden_size=hidden_size, element_dtype="fp16", full_rotation=True,
        full_rotation_output_dtype=full_rotation_output_dtype, num_experts=route_num_experts,
        route_num_experts=route_num_experts, route_ids_dtype=route_ids_dtype, use_expert_map=True,
        broadcast_svh=False, row_addresses=False, live_rows=bool(live_rows),
    )
    cache_key = ("fitq2_slots_a8_decode", device, kernel.__cache_key__, str(route_ids_dtype), int(size_m),
                 int(max_m_blocks))
    launches = tuple(
        (int(p.is_fc1), p.nt, p.b_sub, p.threads, p.ctas, p.smem) for p in kernel.route_launches()
    )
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
    if live_rows:
        compile_args = (*compile_args, gptr(cutlass.Int32, 4))
    compile_kwargs = {"ragged_map_ptr": gptr(cutlass.Int32, 4)} if ragged else {}
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=cache_key)
    compiled = mt.b12x_compile(
        kernel,
        *compile_args,
        compile_spec=KernelCompileSpec.from_key("moe.w4a16.fitq2_slots_a8_decode", A8S_VERSION, cache_key),
        dsl_compile_options=OptLevel(2),
        **compile_kwargs,
    )
    result = FitqSlotsCompileResult(
        compiled=compiled,
        topk_sum=topk_sum,
        trellis_lut=mt._trellis256_execution_lut(torch.device("cuda", device), codebook),
        kernel=kernel,
        size_m=int(size_m),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        top_k=int(top_k),
        total_experts=route_num_experts,
        route_num_experts=route_num_experts,
        trellis_codebook=codebook,
        moe_block_size=int(moe_block_size),
        max_m_blocks=int(max_m_blocks),
        sms=int(sms),
        shared_memory_bytes=int(kernel.shared_words * 4),
        rotation_input_dtype=str(rotation_input_dtype),
        route_ids_dtype=route_ids_dtype,
        tile_order=tile_order,
        fitq2_routed_layout=fitq2_routed_layout_tag(codebook, tile_order),
        activation=activation,
        live_rows=bool(live_rows),
        slot_class=slot_class,
        code_menu=tuple(menu),
        fitq_code_menu=fitq2_code_menu_mask(menu) if codebook == FITQ else 0,
        workspace_sms=workspace_sms,
        blocks_per_sm=int(kernel.blocks_per_sm),
        fc1_tile_k=int(force_tile_config[0]), fc1_tile_n=int(force_tile_config[1]),
        fc2_tile_k=int(force_tile_config[2]), fc2_tile_n=int(force_tile_config[3]),
        route_launches=launches,
        ragged=bool(ragged),
    )
    _CACHE[cache_key] = result
    return result


# ----------------------------------------------------------------------------------------------- ragged (#1537)
def ragged_map_words(
    descriptor_rows: Sequence[Sequence[int]],
    counts: Sequence[Sequence[int]],
    n_blocks: Sequence[int],
    *,
    gated: bool,
    descriptor_bits: int,
    max_blocks: int,
) -> tuple[list[int], list[tuple[int, int]]]:
    """The ragged map of one layer on one rank, on plain lists (CPU-testable): ``(words, region blocks)``.

    ``n_blocks[e]`` is the local count of 128-neuron blocks of combined expert ``e`` (``0 .. max_blocks``; 0 = the
    expert has no neuron on this rank). ``words`` is ``int32[3 * E]``, index ``row * E + e`` with row 0 = gate,
    1 = up, 2 = down (the descriptor's index); word = ``offset << 12 | n_blocks``, never negative. ``offset`` is the
    sum of the counts of the experts before ``e`` in the row's slot, in slot-local order, in blocks from the start
    of that slot's region; an up row of a gated layer adds the slot's whole gate plane (gate planes come first in
    the W13 region). The gate row of an ungated layer is all 0. ``region blocks[s]`` = the (W13, W2) sizes of
    resident slot ``s`` in blocks. ``descriptor_rows`` must already have passed :func:`validate_slot_layer`."""
    E = len(n_blocks)
    max_blocks = int(max_blocks)
    if not 1 <= max_blocks <= A8R_RAGGED_MASK:
        raise ValueError(f"ragged map: a layer holds 1..{A8R_RAGGED_MASK} blocks per expert, got {max_blocks}")
    blocks = []
    for e, n in enumerate(n_blocks):
        if isinstance(n, bool) or int(n) != n or not 0 <= int(n) <= max_blocks:
            raise ValueError(f"ragged map: expert {e} has {n!r} blocks (0..{max_blocks})")
        blocks.append(int(n))
    if len(descriptor_rows) != 3 or any(len(r) != E for r in descriptor_rows):
        raise ValueError(f"ragged map: descriptor must be 3 rows x E={E}")
    mask = (1 << descriptor_bits) - 1
    words = [0] * (3 * E)
    totals = [[0, 0, 0] for _ in counts]
    for row in range(3):
        if row == 0 and not gated:
            continue
        members: list[list[tuple[int, int]]] = [[] for _ in counts]
        for e, value in enumerate(descriptor_rows[row]):
            members[int(value) >> descriptor_bits].append((int(value) & mask, e))
        for s, slot_members in enumerate(members):
            offset = 0
            for _, e in sorted(slot_members):
                words[row * E + e] = offset      # the gate plane is added to up rows below
                offset += blocks[e]
            totals[s][row] = offset
    for e in range(E):
        for row in range(3):
            if row == 0 and not gated:
                continue
            s = int(descriptor_rows[row][e]) >> descriptor_bits
            offset = words[row * E + e] + (totals[s][0] if row == 1 and gated else 0)
            if offset > A8R_RAGGED_MAX_OFFSET:
                raise ValueError(f"ragged map: expert {e} starts {offset} blocks into slot {s}'s region "
                                 f"(limit {A8R_RAGGED_MAX_OFFSET})")
            words[row * E + e] = (offset << A8R_RAGGED_SHIFT) | blocks[e]
    return words, [(t[0] + t[1], t[2]) for t in totals]


def _validate_ragged_tier_storage(s: int, tier, code: int, w13_blocks: int, w2_blocks: int, down: int, *,
                                  hidden_size: int, device: torch.device) -> None:
    """Sizes of one resident slot's ragged storage: the payloads hold exactly the slot's blocks (one 128-block of a
    projection = ``8 * H/16`` tiles), the FC1 row scales one value per neuron, the FC2 row scales ``H`` per down
    expert (also for an expert without a block). A region without a block is any 16-byte stub; it is never read."""
    block_u32 = 8 * (int(hidden_size) // 16) * trellis_tile_u32(int(code))
    for name, t, blocks in (("w13", tier.w13, w13_blocks), ("w2", tier.w2, w2_blocks)):
        want = blocks * block_u32
        if (t.dtype != torch.int32 or t.device != device or not t.is_contiguous() or int(t.data_ptr()) % 16
                or (int(t.numel()) != want if blocks else int(t.numel()) < 4)):
            raise ValueError(f"slot ABI (ragged): slot {s} {name} must be contiguous int32 on {device}, 16-B aligned, "
                             f"{want} elements for its {blocks} blocks, got {int(t.numel())}")
    for name, t, want in (("w13_global_scale", tier.w13_global_scale, w13_blocks * 128),
                          ("w2_global_scale", tier.w2_global_scale, down * int(hidden_size))):
        if (t.dtype != torch.float32 or t.device != device or not t.is_contiguous() or int(t.numel()) != want
                or (want and int(t.data_ptr()) % 16)):
            raise ValueError(f"slot ABI (ragged): slot {s} {name} must be contiguous float32 on {device}, 16-B "
                             f"aligned, with {want} elements, got {int(t.numel())}")


# ----------------------------------------------------------------------------------------------- A16 decode (d)
# Planner options the A16 decode slot kernels do not take: the value each must keep (ticket (d)).
_A16_SLOT_DEFAULTS = {
    "direct_topk_routes": False, "broadcast_suh": False, "broadcast_svh": False, "paired_boundary": None,
    "compact_weights": False, "token_major_rotation": False, "fused_input_rotation": False, "input_format": "bf16",
    "fc2_dtype": "fp16", "decode_schedule": None, "a8_schedule": None, "ws_accum_bits": None,
    "ws_shared_fc1_rotation": False, "ws_dynamic_tiles": False, "ws_input_stages": None, "ws_prerotate": None,
    "row_addresses": False, "ling_fixed64": False, "force_blocks_per_sm": None, "_kimi_tp6_override": None,
    "_k4_decode_override": None, "_mul1_routed_decode_override": None, "_sm121_mul1_routed_decode_override": None,
}
SLOT_KERNELS = ("c6", "generic")
# Planner markers (the slot ABI's runtime code ids) of every FITQ 2.0 code an A16 decode slot kernel decodes.
A16_MARKER_OF: dict[str, int] = {
    "fq0p5": 20050, "fq0p75": 20075, "fq1": 20100, "fq1p25": 20125, "fq1p5": 20150, "fq1p75": 20175, "fq2": 2020,
    "fq2p5": 10325, "fq3": 2030, "fq3p5": 10235, "fq4": 4, "fq4p5": 10345, "fq5": 1035,
    "fq5p5": 10355, "fq6": 1046,
}


def a16s_marker_kind(marker: int) -> str:
    """FITQ 2.0 kind of a planner marker for the A16 decode (any routed FITQ 2.0 code; stored widths 2 / 3 / 6 are
    read as fq2 / fq3 / fq6 and refused later by :func:`canonical_slot_marker`)."""
    from b12x.moe._shared.trellis_codebooks import FITQ_CODES, fitq_stored_width

    from .fitq2_routed import fitq2_kind

    by_width = {fitq_stored_width(k): code for k, code in FITQ_CODES.items()}
    code = by_width.get(fitq_stored_width(int(marker)))
    if code is None:
        raise ValueError(f"A16 decode slots: width key {marker!r} is not a FITQ 2.0 code")
    return fitq2_kind(code)


def a16s_canonical_kind(code: int, where: str) -> str:
    """The A16 twin of :func:`canonical_slot_marker` (fq5 and fq5p5 have an A16 body but no INT8 one)."""
    kind = a16s_marker_kind(code)
    canonical = A16_MARKER_OF.get(kind)
    if canonical is None:
        raise ValueError(f"{where}: {kind} has no A16 decode slot body")
    if int(code) != canonical:
        raise ValueError(f"{where}: code {int(code)} is the stored-width alias of {kind}; use its marker {canonical}")
    return kind


def a16s_c6_eligible(*, arch, activation: str, size_m: int, moe_block_size: int, hidden_size: int,
                     intermediate_size: int, force_tile_config, rotation_input_dtype: str,
                     full_rotation_output_dtype: str) -> bool:
    """The paired planner's SM120 C6 decode conditions (``compile_mixed_trellis``), codes aside."""
    fc1_k, fc1_n, fc2_k, fc2_n = (int(v) for v in force_tile_config)
    return (tuple(arch) == (12, 0) and normalize_moe_activation(activation) in ("silu", "silu_post_clamp", "situ")
            and 0 < int(size_m) <= 80 and int(moe_block_size) == 8 and fc1_k in (64, 128) and fc2_k == fc1_k
            and fc1_n in (128, 256) and fc2_n in (128, 256) and int(hidden_size) % 128 == 0
            and int(intermediate_size) % 128 == 0 and rotation_input_dtype == "bf16"
            and full_rotation_output_dtype in ("fp32", "bf16"))


def _slot_marker(code: int, where: str) -> int:
    # int(0.5) would look absent, and int(2.5) would silently select K2.
    try:
        return index(code)
    except TypeError:
        raise ValueError(f"{where}: expected an integer slot code, got {code!r}") from None


def _exl3_slot_code(code: int, where: str, codebook: str) -> int:
    marker = _slot_marker(code, where)
    if marker not in EXL3_WIDTHS[codebook]:
        raise ValueError(f"{where}: {codebook} width key {marker} outside {EXL3_WIDTHS[codebook]}")
    return marker


def _exl3_class(markers: Sequence[int] | None, slot_class: str | None, codebook: str, where: str) -> str:
    """One full menu per EXL3 codebook for supported paths. The resident codes are runtime parameters."""
    if codebook not in EXL3_WIDTHS:
        raise ValueError(f"{where} have no menu for {codebook!r}")
    if slot_class not in (None, codebook):
        raise ValueError(f"{where} for {codebook} require the generic class {codebook!r}")
    if markers is None and slot_class is None:
        raise ValueError(f"{where} need tier_bits or slot_class")
    if markers is not None:
        codes = tuple(_exl3_slot_code(m, where, codebook) for m in markers)
        if not 1 <= len(codes) <= SLOT_COUNT or len(set(codes)) != len(codes):
            raise ValueError(f"the slot ABI holds 1..{SLOT_COUNT} distinct codes per layer, got {codes}")
    return codebook


def a16s_plan(markers: Sequence[int] | None, *, slot_class: str | None = None, slot_kernel: str | None = None,
              c6_ok: bool = True, trellis_codebook: str | int = FITQ) -> tuple[str, str]:
    """``(slot_kernel, slot_class)`` of an A16 decode layer: the SM120 C6 class binary when every code has a C6 body,
    C6 has the requested class and the geometry is C6's (``c6_ok``), else the generic class binary; without
    ``slot_class`` the smallest class holding the codes. EXL3 always uses its codebook's full generic menu."""
    from .fitq2_slots_c6_decode import C6S_CLASSES, c6s_class_for_kinds

    if slot_kernel not in (None, *SLOT_KERNELS):
        raise ValueError(f"slot_kernel must be one of {SLOT_KERNELS}, got {slot_kernel!r}")
    codebook = normalize_mixed_codebook(trellis_codebook)
    if codebook != FITQ:
        if slot_kernel == "c6":
            raise ValueError(f"{codebook} A16 decode requires the generic kernel and class {codebook!r}")
        return "generic", _exl3_class(markers, slot_class, codebook, "A16 decode slots")
    kinds = None
    if markers is not None:
        kinds = [a16s_canonical_kind(m, "A16 decode slots") for m in markers]
        if not 1 <= len(kinds) <= SLOT_COUNT or len(set(kinds)) != len(kinds):
            raise ValueError(f"the slot ABI holds 1..{SLOT_COUNT} distinct codes per layer, got {tuple(markers)}")
    if slot_kernel is None:
        codes_ok = slot_class is not None if kinds is None else c6s_class_for_kinds(kinds) is not None
        class_ok = slot_class is None or slot_class in C6S_CLASSES
        slot_kernel = "c6" if c6_ok and codes_ok and class_ok else "generic"
    if slot_kernel == "c6":
        classes, a16g_class_for = C6S_CLASSES, None
    else:
        from .fitq2_slots_a16_decode import A16G_CLASSES as classes
        from .fitq2_slots_a16_decode import a16g_class_for
    if slot_kernel == "c6" and not c6_ok:
        raise ValueError("the C6 slot kernel needs SM120 and C6's decode geometry (gated, <= 80 rows, block 8)")
    need = None
    if kinds is not None:
        need = (c6s_class_for_kinds(kinds) if slot_kernel == "c6"
                else a16g_class_for([A16_MARKER_OF[k] for k in kinds]))
        if need is None:
            raise ValueError(f"codes {tuple(kinds)} have no {slot_kernel} A16 decode class")
    if slot_class is None:
        if need is None:
            raise ValueError("A16 decode slots need tier_bits or slot_class")
        slot_class = need
    if slot_class not in classes:
        raise ValueError(f"{slot_kernel} A16 decode slots: unknown class {slot_class!r}")
    if kinds is not None and set(kinds) - set(classes[slot_class]):
        raise ValueError(f"codes {tuple(kinds)} are not all in {slot_kernel} class {slot_class} {classes[slot_class]}")
    return slot_kernel, slot_class


def _compile_fitq2_slots_a16(
    *, size_m, hidden_size, intermediate_size, top_k, route_num_experts, max_m_blocks, sms, max_shared_mem,
    force_tile_config, tier_bits, slot_class, trellis_codebook, tile_order, fitq_n64_major,
    swiglu_limit, activation, moe_block_size, rotation_input_dtype, full_rotation_output_dtype, route_ids_dtype,
    workspace_sms, live_rows, slot_kernel=None, ragged=False, **options,
) -> FitqSlotsCompileResult:
    """The A16 decode class binary (ticket (d)): the SM120 C6 dedicated kernel on slots where every code has a C6
    body and the geometry is C6's, else the generic A16 decode on slots (SM121; fq2p5 / fq3p5 / fq4p5 / fq5 /
    fq5p5). ``ragged`` (#1537): the generic kernel only, FITQ with input_major tiles and 128-neuron FC1 N tiles."""
    from .fitq2_slots_c6_decode import C6S_VERSION, W4A16MixedTrellisSM120FitqDecodeSlots, c6s_class_menu
    from .fitq_ws_a8 import _resolve_target_cc
    from .mixed_trellis import _descriptor_bits
    from .mixed_trellis_k4 import _WS_HEADER

    options.pop("tier0_num_experts", None)
    options.pop("tier1_num_experts", None)
    for name, value in options.items():
        if name not in _A16_SLOT_DEFAULTS:
            raise TypeError(f"A16 decode slots: unexpected option {name!r}")
        if value != _A16_SLOT_DEFAULTS[name]:
            raise ValueError(f"A16 decode slots do not support {name}={value!r}")
    if live_rows:
        raise ValueError("A16 decode slots run exact rows (live_rows=False): the paired A16 decode programs do")
    codebook = normalize_mixed_codebook(trellis_codebook)
    activation = normalize_moe_activation(activation)
    is_gated = is_gated_moe_activation(activation)
    if not is_gated:
        swiglu_limit = normalize_swiglu_limit_for_activation(activation, swiglu_limit)
    tile_order = normalize_fitq2_tile_order(tile_order, fitq_n64_major=fitq_n64_major)
    if codebook != FITQ and tile_order != "input_major":
        raise ValueError("EXL3 A16 decode slots require input_major tiles")
    if int(moe_block_size) != 8:
        raise ValueError("A16 decode slots require moe_block_size=8 (the decode route block)")
    if tile_order != "input_major" and (int(hidden_size) % 64 or int(intermediate_size) % 64):
        raise ValueError("FITQ 2.0 tile_order='n64_major' requires hidden and intermediate sizes divisible by 64")
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("mixed Trellis route IDs must be int32 or int64")
    if rotation_input_dtype != "bf16" or full_rotation_output_dtype not in ("fp32", "bf16"):
        raise ValueError("A16 decode slots take bf16 input and an fp32 or bf16 output")
    ragged = bool(ragged)
    if ragged:
        if slot_kernel == "c6":
            raise ValueError("A16 decode slots: ragged expert width (#1537) runs the generic kernel, not C6")
        if codebook != FITQ or tile_order != "input_major":
            raise ValueError("A16 decode slots: ragged expert width (#1537) needs FITQ 2.0 with input_major tiles")
        if int(force_tile_config[1]) != 128 or int(intermediate_size) % 128:
            raise ValueError("A16 decode slots: ragged expert width (#1537) needs 128-neuron FC1 N tiles "
                             "(force_tile_config[1] == 128) and a width in 128-blocks")
        if slot_kernel is None:                           # (any other value is validated by a16s_plan)
            slot_kernel = "generic"
    arch = _resolve_target_cc()
    c6_ok = a16s_c6_eligible(arch=arch, activation=activation, size_m=size_m, moe_block_size=moe_block_size,
                             hidden_size=hidden_size, intermediate_size=intermediate_size,
                             force_tile_config=force_tile_config, rotation_input_dtype=rotation_input_dtype,
                             full_rotation_output_dtype=full_rotation_output_dtype)
    slot_kernel, slot_class = a16s_plan(tier_bits, slot_class=slot_class, slot_kernel=slot_kernel,
                                       c6_ok=c6_ok, trellis_codebook=codebook)
    if slot_kernel == "c6":
        menu = c6s_class_menu(slot_class)
    else:
        from .fitq2_slots_a16_decode import A16G_VERSION, W4A16MixedTrellisSlotsKernel, a16g_class_menu

        menu = a16g_class_menu(slot_class)
    if slot_kernel == "c6" and _WS_HEADER + int(max_m_blocks) > 4 * int(workspace_sms or sms):
        raise ValueError(f"C6 slot kernel: {max_m_blocks} route blocks need C6's multi-kernel fallback at "
                         f"{workspace_sms or sms} SMs (the slot kernel runs the persistent schedule only)")
    route_num_experts = int(route_num_experts)
    descriptor_bits = _descriptor_bits(route_num_experts)
    fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = (int(v) for v in force_tile_config)

    def make_kernel(num_experts: int, marker: int) -> W4A16FusedMoeKernel:
        # compile_mixed_trellis's make_kernel for the A16 decode tiers (no decode schedule, block-8 FC2).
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

    menu_tiers = tuple(make_kernel(route_num_experts, m) for m in menu)
    driver = make_kernel(2 * route_num_experts, menu[0])
    if slot_kernel == "c6":
        kernel = W4A16MixedTrellisSM120FitqDecodeSlots(driver=driver, menu_tiers=menu_tiers, slot_class=slot_class,
                                                       descriptor_bits=descriptor_bits)
        version, smem_bytes = C6S_VERSION, kernel.smem_bytes()
    else:
        kernel = W4A16MixedTrellisSlotsKernel(driver=driver, menu_tiers=menu_tiers, slot_class=slot_class,
                                              descriptor_bits=descriptor_bits, **({"ragged": True} if ragged else {}))
        version, smem_bytes = A16G_VERSION, int(kernel.shared_words) * 4
        if smem_bytes > int(max_shared_mem):
            raise ValueError(f"generic A16 slot class {slot_class} needs {smem_bytes} B of shared memory "
                             f"(device limit {int(max_shared_mem)})")
    device = int(torch.cuda.current_device())
    from . import mixed_trellis as mt     # compile entry points looked up there: the planner's AOT fakes apply

    topk_sum = mt.compile_w4a16_topk_sum(
        m=size_m, topk=top_k, hidden_size=hidden_size, element_dtype="fp16", full_rotation=True,
        full_rotation_output_dtype=full_rotation_output_dtype, num_experts=route_num_experts,
        route_num_experts=route_num_experts, route_ids_dtype=route_ids_dtype, use_expert_map=True,
        broadcast_svh=False, row_addresses=False, live_rows=False,
    )
    cache_key = (f"fitq2_slots_a16_{slot_kernel}", device, kernel.__cache_key__, str(route_ids_dtype), int(size_m),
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
        compile_spec=KernelCompileSpec.from_key(f"moe.w4a16.fitq2_slots_a16_{slot_kernel}", version, cache_key),
        dsl_compile_options=OptLevel(2),
        **({"ragged_map_ptr": gptr(cutlass.Int32, 4)} if ragged else {}),
    )
    result = FitqSlotsCompileResult(
        compiled=compiled, topk_sum=topk_sum,
        trellis_lut=mt._trellis256_execution_lut(torch.device("cuda", device), codebook), kernel=kernel,
        size_m=int(size_m), hidden_size=int(hidden_size), intermediate_size=int(intermediate_size),
        top_k=int(top_k), total_experts=route_num_experts, route_num_experts=route_num_experts,
        trellis_codebook=codebook, moe_block_size=int(moe_block_size), max_m_blocks=int(max_m_blocks), sms=int(sms),
        shared_memory_bytes=int(smem_bytes), rotation_input_dtype=str(rotation_input_dtype),
        route_ids_dtype=route_ids_dtype, tile_order=tile_order,
        fitq2_routed_layout=fitq2_routed_layout_tag(codebook, tile_order), activation=activation, live_rows=False,
        slot_class=slot_class, code_menu=tuple(menu), fitq_code_menu=fitq2_code_menu_mask_a16(menu) if codebook == FITQ else 0,
        path="a16_decode", activations="a16", fitq_a8_decode=False, slot_kernel=slot_kernel,
        workspace_sms=workspace_sms, blocks_per_sm=int(kernel.blocks_per_sm),
        fc1_tile_k=fc1_tile_k, fc1_tile_n=fc1_tile_n, fc2_tile_k=fc2_tile_k, fc2_tile_n=fc2_tile_n, ragged=ragged,
    )
    _CACHE[cache_key] = result
    return result


def fitq2_code_menu_mask_a16(markers: Sequence[int]) -> int:
    """Bitmask of an A16 menu over :data:`FITQ2_CODE_LADDER`."""
    mask = 0
    for m in markers:
        mask |= 1 << FITQ2_CODE_LADDER.index(a16s_marker_kind(m))
    return mask


# ----------------------------------------------------------------------------------------------- paths
SLOT_DISPATCH_PATHS = ("a8_decode", "a16_decode", "a8_prefill", "a16_prefill")
# The check of each path that maps a marker to its kind (and refuses codes the path has no body for).
_DISPATCH_KINDS = {"a8_decode": canonical_slot_marker, "a16_decode": a16s_canonical_kind,
                   "a8_prefill": ws8s_canonical_kind, "a16_prefill": ws16s_canonical_kind}


def make_slot_buffers(launch: FitqSlotsCompileResult, *, device: torch.device, sms: int):
    """Fixed buffers for slot decode or WS A16 prefill."""
    from .mixed_trellis import _make_mixed_trellis_buffers

    return _make_mixed_trellis_buffers(launch, device=device, sms=sms, route_num_experts=launch.route_num_experts)


# ----------------------------------------------------------------------------------------------- bind
@dataclass(frozen=True)
class FitqSlotsBinding:
    """Validated fixed artifacts of one layer in the slot ABI (all four slots bound)."""

    launch: FitqSlotsCompileResult
    k: int
    codes: tuple[int, ...]                        # SLOT_COUNT markers; absent slots 0
    counts: tuple[tuple[int, int, int], ...]      # SLOT_COUNT (gate, up, down); absent slots zeros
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
    # Ragged (#1537): the layer's int32[3 * E] map (kept alive here) and its pointer; None for uniform layers.
    ragged_map: torch.Tensor | None = None
    ragged_map_ptr: object = None


def validate_slot_layer(
    codes: Sequence[int],
    counts: Sequence[Sequence[int]],
    descriptor_rows: Sequence[Sequence[int]],
    *,
    menu: Sequence[int],
    gated: bool,
    descriptor_bits: int,
    experts: int,
    path: str = "a8_decode",
    trellis_codebook: str | int = FITQ,
) -> None:
    """Host checks of DESIGN-1053 section 1.4(i), on plain lists (CPU-testable). Raises ``ValueError`` naming the
    offending slot or descriptor entry. The one check of every slot path (:data:`SLOT_DISPATCH_PATHS`): ``path`` picks
    the code table (:data:`_DISPATCH_KINDS`).

    - ``1 <= k <= 4`` resident codes, distinct, every one in the binary's class ``menu``;
    - per resident slot ``(gate, up, down)`` counts in ``[0, 2**descriptor_bits]``, at least one nonzero, gate 0
      when ungated. FITQ A16 prefill requires equal gate and up counts when gated. EXL3 uses independent
      projection counts and one FC1 scale per local expert;
    - descriptor ``3 x E``: the used rows (gate when gated, up, down) decode every column to ``slot < k`` with
      ``local < count``, and each (row, slot)'s locals are exactly ``0 .. count - 1``; an ungated gate row is
      all ``-1``. (No column is padding at stride E, and every expert is resident.)
    """
    k = len(codes)
    if not 1 <= k <= SLOT_COUNT:
        raise ValueError(f"slot ABI: a layer binds 1..{SLOT_COUNT} codes, got {k}")
    if len(counts) != k:
        raise ValueError(f"slot ABI: {k} codes but {len(counts)} count triples")
    kinds = []
    if path not in _DISPATCH_KINDS:
        raise ValueError(f"slot ABI: unknown path {path!r}")
    codebook = normalize_mixed_codebook(trellis_codebook)
    if codebook == FITQ:
        canonical = _DISPATCH_KINDS[path]
    else:
        supported = path in ("a16_decode", "a16_prefill") or (path == "a8_decode" and codebook == MUL1)
        if not supported or codebook not in EXL3_WIDTHS:
            raise ValueError(f"slot ABI: {path} has no menu for {codebook!r}")

        def canonical(code, where):
            return _exl3_slot_code(code, where, codebook)

    menu_kinds = {canonical(m, "slot ABI: menu") for m in menu}
    for s, code in enumerate(codes):
        if _slot_marker(code, f"slot ABI: slot {s}") == A8S_ABSENT_CODE:
            raise ValueError(f"slot ABI: resident slot {s} has the absent code 0")
        kind = canonical(code, f"slot ABI: slot {s}")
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
        if codebook == FITQ and path == "a16_prefill" and gated and gate != up:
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


def validate_abi_slots(codes: Sequence[int], counts: Sequence[Sequence[int]], k: int) -> None:
    """The four ABI slots as bound: ``k`` resident slots first (nonzero codes), then absent ones with code 0 and
    zero counts."""
    if len(codes) != SLOT_COUNT or len(counts) != SLOT_COUNT:
        raise ValueError(f"slot ABI binds exactly {SLOT_COUNT} slots, got {len(codes)} codes / {len(counts)} counts")
    for s in range(SLOT_COUNT):
        if s < k and int(codes[s]) == A8S_ABSENT_CODE:
            raise ValueError(f"slot ABI: resident slot {s} has the absent code 0")
        if s >= k and (int(codes[s]) != A8S_ABSENT_CODE or any(int(v) for v in counts[s])):
            raise ValueError(f"slot ABI: absent slot {s} must have code 0 and zero counts, got code {codes[s]} "
                             f"counts {tuple(counts[s])}")


def _tier_codebook(tier) -> str:
    cb = tier.trellis_codebook
    return normalize_codebook(cb) if isinstance(cb, int) and not isinstance(cb, bool) else str(cb).strip().lower()


def bind_mixed_trellis_slots(
    tiers: Sequence[object],
    codes: Sequence[int],
    global_to_combined: torch.Tensor,
    descriptor_map: torch.Tensor,
    rotations,
    launch: FitqSlotsCompileResult,
    *,
    counts: Sequence[Sequence[int]],
    fitq_units: Sequence[float | None] | None = None,
    n_blocks: Sequence[int] | None = None,
) -> FitqSlotsBinding:
    """Validate one layer's resident slots and bind all :data:`SLOT_COUNT` ABI slots (DESIGN-1053 section 1.4(i)).

    Ragged launches (#1537) need ``n_blocks``: the local 128-neuron block count of every combined expert on this
    rank (:func:`ragged_map_words`). Each slot's storage is then its experts back to back in slot-local order, every
    expert the uniform layout of a layer of its own width; ``w13_global_scale`` holds one value per neuron.

    ``tiers[s]`` is resident slot ``s``'s prepared storage, projection-tight: ``w13`` = its gate planes then its up
    planes (one dummy plane when both are empty), ``w2`` = its down experts (one dummy expert when empty),
    ``w13_global_scale`` / ``w2_global_scale`` = the matching FITQ rows or EXL3 scalar per local expert (FC1
    shares its vector across gate and up). ``codes[s]`` is its marker and
    ``counts[s]`` its ``(gate, up, down)`` expert counts. ``descriptor_map`` is ``int32[3 * E]`` (``slot << bits |
    local``), ``global_to_combined`` a permutation of ``[0, E)`` (CuteAFD binds the identity), the rotations ``E``
    rows each. Q-code slots get their marker's unit header (``fitq_units`` may restate it). Host only: bind before
    graph capture."""
    from .mixed_trellis import (
        _descriptor_bits,
        _fitq_q_bind_tier,
        _mixed_trellis_tier_pointers,
        _validate_mixed_trellis_tier_storage,
    )

    if tiers and tiers[0].w13.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("slot ABI binding validates on the host; bind before graph capture")
    if not isinstance(launch, FitqSlotsCompileResult):
        raise TypeError("bind_mixed_trellis_slots needs a slot-ABI launch (compile_fitq2_slots)")
    k = len(codes)
    if len(tiers) != k:
        raise ValueError(f"slot ABI: {k} codes but {len(tiers)} tiers")
    if fitq_units is not None and len(fitq_units) != k:
        raise ValueError(f"slot ABI: fitq_units must hold {k} entries")
    gated = is_gated_moe_activation(launch.activation)
    E = int(launch.route_num_experts)
    descriptor_bits = _descriptor_bits(E)
    counts = tuple(tuple(int(v) for v in c) for c in counts)
    if not tiers:
        raise ValueError("slot ABI: a layer binds at least one code")
    device = tiers[0].w13.device
    for name, mapping in (("global_to_combined", global_to_combined), ("descriptor_map", descriptor_map)):
        expected = E if name == "global_to_combined" else 3 * E
        if (mapping.dtype != torch.int32 or mapping.device != device or not mapping.is_contiguous()
                or int(mapping.numel()) != expected):
            raise ValueError(f"slot ABI: {name} must be contiguous int32 on {device} with {expected} elements")
    g2c = global_to_combined.detach().cpu().tolist()
    if sorted(g2c) != list(range(E)):
        raise ValueError("slot ABI: global_to_combined must be a permutation of [0, E) (every expert resident)")
    rows = descriptor_map.detach().cpu().view(3, E).tolist()
    validate_slot_layer(codes, counts, rows, menu=launch.code_menu, gated=gated, descriptor_bits=descriptor_bits,
                        experts=E, path=launch.path, trellis_codebook=launch.trellis_codebook)
    ragged = bool(getattr(launch, "ragged", False))
    if ragged != (n_blocks is not None):
        raise ValueError("slot ABI: a ragged launch binds with n_blocks, any other launch without"
                         f" (launch ragged={ragged})")
    region_blocks = None
    ragged_map = None
    if ragged:
        if len(n_blocks) != E:
            raise ValueError(f"slot ABI (ragged): n_blocks must hold E={E} entries, got {len(n_blocks)}")
        words, region_blocks = ragged_map_words(rows, counts, n_blocks, gated=gated, descriptor_bits=descriptor_bits,
                                                max_blocks=launch.intermediate_size // 128)
        ragged_map = torch.tensor(words, dtype=torch.int32, device=device)

    fitq = launch.trellis_codebook == FITQ
    if not fitq and fitq_units is not None:
        raise ValueError("slot ABI: EXL3 does not use fitq_units")
    bound = []
    for s, (tier, code, (gate, up, down)) in enumerate(zip(tiers, codes, counts)):
        if _tier_codebook(tier) != launch.trellis_codebook:
            raise ValueError(f"slot ABI: slot {s} uses codebook {_tier_codebook(tier)!r}, "
                             f"expected {launch.trellis_codebook!r}")
        tier_order = normalize_fitq2_tile_order(getattr(tier, "tile_order", "input_major"))
        if tier_order != launch.tile_order:
            raise ValueError(f"slot ABI: slot {s} uses tile_order {tier_order!r}, the binary {launch.tile_order!r}")
        q_code = None
        if fitq:
            q_code = FITQ_Q_WIDTHS.get(int(code))
            unit = None if fitq_units is None else fitq_units[s]
            tier, _ = _fitq_q_bind_tier(tier, q_code, unit)
        elif getattr(tier, "trellis_bits", code) != code:
            raise ValueError(f"slot ABI: slot {s} width {tier.trellis_bits} disagrees with code {code}")
        if ragged:
            _validate_ragged_tier_storage(s, tier, int(code), *region_blocks[s], down,
                                          hidden_size=launch.hidden_size, device=device)
            bound.append((tier, q_code))
            continue
        fc2 = _validate_mixed_trellis_tier_storage(
            name=f"slot{s}", tier=tier, expected_experts=max(gate, up, 1), bits=int(code),
            hidden_size=launch.hidden_size, intermediate_size=launch.intermediate_size, device=device,
            gate_experts=gate, up_experts=up, fitq=fitq,
        )
        # A physical dummy down expert carries one EXL3 scalar. FITQ's empty row table marks an empty tier.
        if fc2 != (down if fitq else max(down, 1)):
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
    abi_codes = tuple(int(c) for c in codes) + (A8S_ABSENT_CODE,) * (SLOT_COUNT - k)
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
        ragged_map=ragged_map,
        ragged_map_ptr=None if ragged_map is None else make_ptr(
            cutlass.Int32, ragged_map.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
    )


# ----------------------------------------------------------------------------------------------- run
SLOT_BUFFER_FIELDS = ("rotation_gate", "rotation_up", "fc1", "activated", "fc2", "packed_route_indices",
                      "block_expert_ids", "packed_route_count", "expert_offsets", "expert_counts", "fc1_scratch",
                      "fc2_scratch", "workspace")


def slot_buffer_spec(launch, route_num_experts: int, sms: int) -> tuple[tuple[str, torch.dtype, int, str], ...]:
    """``(name, dtype, numel, alias group)`` of every workspace buffer the compiled launch reads or writes, at its
    compiled capacity: the buffers :func:`make_slot_buffers` allocates, built on the meta device. Buffers that are one
    tensor there share an alias group (they may overlap); all others must not. Cached on the launch (review #3998)."""
    cache = getattr(launch, "buffer_specs", None)
    key = (int(route_num_experts), int(sms), getattr(launch, "workspace_sms", None))
    if cache is not None and key in cache:
        return cache[key]
    from .mixed_trellis import _make_mixed_trellis_buffers

    ref = _make_mixed_trellis_buffers(launch, device=torch.device("meta"), sms=int(sms),
                                      route_num_experts=int(route_num_experts))
    groups: dict[int, str] = {}
    spec = tuple((name, getattr(ref, name).dtype, int(getattr(ref, name).numel()),
                  groups.setdefault(id(getattr(ref, name)), name)) for name in SLOT_BUFFER_FIELDS)
    if cache is not None:
        cache[key] = spec
    return spec


def check_slot_buffers(spec, buffers, device: torch.device, others=()) -> None:
    """Refuse a workspace the compiled launch could overrun or corrupt: every buffer of ``spec`` contiguous, of its
    dtype, on ``device``, 16-B aligned and at least its compiled-capacity element count; no two buffers of different
    alias groups, and none of the ``others`` (name, tensor) pairs (output and inputs), overlapping in memory."""
    spans = []
    for name, dtype, numel, group in spec:
        t = getattr(buffers, name, None)
        if (not isinstance(t, torch.Tensor) or t.dtype != dtype or t.device != device or not t.is_contiguous()
                or int(t.numel()) < numel or int(t.data_ptr()) % 16):
            raise ValueError(f"slot ABI buffer {name} must be contiguous {dtype} on {device}, 16-B aligned, with at "
                             f"least {numel} elements (the compiled capacity)")
        spans.append((name, group, int(t.data_ptr()), int(t.data_ptr()) + int(t.numel()) * t.element_size()))
    for name, t in others:
        if t is not None and t.numel():
            spans.append((name, name, int(t.data_ptr()), int(t.data_ptr()) + int(t.numel()) * t.element_size()))
    for i, a in enumerate(spans):
        for b in spans[i + 1:]:
            if a[1] != b[1] and a[2] < b[3] and b[2] < a[3]:
                raise ValueError(f"slot ABI buffers {a[0]} and {b[0]} overlap")


def run_bound_mixed_trellis_slots(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    binding: FitqSlotsBinding,
    buffers,
    *,
    live_rows_ptr: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run slot decode or WS A16 prefill with fixed buffers and the shared route pack and top-k sum."""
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
    out_dtype = torch.bfloat16 if launch.topk_sum.full_rotation_output_dtype == "bf16" else torch.float32
    if (tuple(buffers.output.shape) not in {(m, launch.hidden_size), (launch.size_m, launch.hidden_size)}
            or buffers.output.dtype != out_dtype or buffers.output.device != binding.device
            or not buffers.output.is_contiguous() or int(buffers.output.data_ptr()) % 16):
        raise ValueError("slot ABI output buffer has the wrong shape, dtype, device or alignment")
    if live_rows_ptr is not None:
        if not launch.live_rows:
            raise ValueError("live_rows_ptr passed to a slot launch compiled with live_rows=False")
        if (not isinstance(live_rows_ptr, torch.Tensor) or live_rows_ptr.dtype != torch.int32
                or live_rows_ptr.device != binding.device or not live_rows_ptr.is_contiguous()
                or int(live_rows_ptr.numel()) < 1 or int(live_rows_ptr.data_ptr()) % 4):
            raise ValueError("slot ABI live_rows_ptr must be a contiguous, 4-B aligned int32 tensor on the device")
    check_slot_buffers(slot_buffer_spec(launch, binding.route_num_experts, launch.sms), buffers, binding.device,
                       others=(("output", buffers.output), ("input", x), ("topk_ids", topk_ids),
                               ("topk_weights", topk_weights), ("live_rows_ptr", live_rows_ptr)))
    live_routes = m * launch.top_k
    slots = max_packed_route_slots(live_routes, launch.moe_block_size, binding.route_num_experts)
    blocks = (slots + launch.moe_block_size - 1) // launch.moe_block_size
    if blocks > launch.max_m_blocks or buffers.packed_route_indices.numel() < slots \
            or buffers.block_expert_ids.numel() < blocks:
        raise RuntimeError("slot ABI request exceeds the launch's route-block capacity")
    grid_x = 1                       # the routed INT8 decode sizes its own grids
    if launch.path in ("a16_decode", "a16_prefill"):
        grid_x = max(int(launch.blocks_per_sm) * int(launch.sms), 1)
        if launch.slot_kernel == "c6":
            from .mixed_trellis_k4 import _WS_HEADER

            if _WS_HEADER + int(launch.max_m_blocks) > 4 * int(launch.sms):
                raise RuntimeError("C6 slot kernel: the launch's route blocks need C6's multi-kernel fallback at "
                                   f"{launch.sms} SMs (the slot kernel runs the persistent schedule only)")
    live = live_rows_ptr if launch.live_rows else None
    packed, block_experts, packed_count = pack_topk_routes_by_expert(
        topk_ids, launch.moe_block_size, binding.route_num_experts, expert_map=binding.global_to_combined,
        packed_route_indices=buffers.packed_route_indices, block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count, expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts, live_rows_ptr=live,
    )
    raw_topk_ids = topk_ids.reshape(-1)
    stream = current_cuda_stream()
    extra = {}
    live_cute = None
    if launch.live_rows:
        live_cute = make_ptr(cutlass.Int32, 0 if live_rows_ptr is None else live_rows_ptr.data_ptr(),
                             cute.AddressSpace.gmem, assumed_align=4)
        extra["live_rows_ptr"] = live_cute
    if getattr(launch, "ragged", False):
        if binding.ragged_map_ptr is None:
            raise ValueError("slot ABI: a ragged launch needs a binding made with n_blocks")
        extra["ragged_map_ptr"] = binding.ragged_map_ptr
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
        raw_topk_ids,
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
        grid_x,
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
        **extra,
    )
    topk_extra = (live_cute,) if live_cute is not None and bool(getattr(launch.topk_sum, "live_rows", False)) else ()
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
        *topk_extra,
    )
    return buffers.output[:m]


# ----------------------------------------------------------------------------------------------- bench (f)
class _BenchBackend:
    """General backend of ``benchmarks/bench_fitq2_general.py`` (``--general auto``): the routed INT8 decode
    (``a8d``, ticket (b)), the A16 decode (``a16d``, ticket (d): C6 on SM120, the generic kernel elsewhere), the WS
    INT8 prefill (``a8p``, ticket (c)) and the WS A16 prefill (``a16p``, ticket (e): its host's own backend)."""

    name = "fitq2-slots"

    @staticmethod
    def _ws_a16():
        from .fitq2_slots_ws_a16_host import bench_backend

        return bench_backend()

    def refuse(self, path, markers):
        if path == "a16p":
            return self._ws_a16().refuse(path, markers)
        if path not in ("a8d", "a16d", "a8p"):
            return f"fitq2-slots: unknown path {path}"
        if not 1 <= len(markers) <= SLOT_COUNT:
            return f"fitq2-slots: {len(markers)} codes (1..{SLOT_COUNT})"
        try:
            if path == "a8d":
                a8s_class_for(markers)
            elif path == "a8p":
                from .fitq2_slots_ws_a8_host import ws8s_plan

                ws8s_plan(markers)
            else:
                a16s_plan(tuple(markers), c6_ok=False)
        except ValueError as e:
            return f"fitq2-slots: {e}"
        return None

    def compile(self, options, markers):
        opts = dict(options, tier_bits=tuple(markers))
        if not opts.get("a8_decode"):
            opts.setdefault("activations", "a16")
            opts["a8_decode"] = False
        return compile_fitq2_slots(**opts)

    def bind(self, launch, layer):
        if getattr(launch, "path", "") == "a16_prefill":
            return self._ws_a16().bind(launch, layer)
        if getattr(launch, "path", "") == "a8_prefill":
            from dataclasses import replace

            from .fitq2_slots_ws_a8_host import bind_fitq2_slots_ws_a8

            rot = layer.rotations
            if launch.broadcast_suh:
                # The bench's legacy_bind for the paired arm: one SUH row, gate's for both projections when gated.
                gate = None if rot.gate_suh is None else rot.gate_suh[:1].contiguous()
                rot = replace(rot, gate_suh=gate, up_suh=gate if gate is not None else rot.up_suh[:1].contiguous())
            return bind_fitq2_slots_ws_a8(layer.tiers, layer.markers, layer.global_to_combined, layer.descriptor,
                                          rot, launch, counts=layer.counts)
        return bind_mixed_trellis_slots(layer.tiers, layer.markers, layer.global_to_combined, layer.descriptor,
                                        layer.rotations, launch, counts=layer.counts)

    def buffers(self, launch, device, sms):
        if getattr(launch, "path", "") == "a16_prefill":
            return self._ws_a16().buffers(launch, device, sms)
        if getattr(launch, "path", "") == "a8_prefill":
            from .fitq2_slots_ws_a8_host import make_fitq2_slots_ws_a8_buffers

            return make_fitq2_slots_ws_a8_buffers(launch, device=device, sms=sms)
        return make_slot_buffers(launch, device=device, sms=sms)

    def run(self, x, weights, ids, binding, buffers, live_rows_ptr=None):
        if getattr(binding.launch, "path", "") == "a16_prefill":
            return self._ws_a16().run(x, weights, ids, binding, buffers, live_rows_ptr=live_rows_ptr)
        if getattr(binding.launch, "path", "") == "a8_prefill":
            if live_rows_ptr is not None:
                raise ValueError("the WS INT8 prefill runs exact rows (no live_rows_ptr), as the paired programs")
            from .fitq2_slots_ws_a8_host import run_fitq2_slots_ws_a8

            return run_fitq2_slots_ws_a8(x, weights, ids, binding, buffers)
        return run_bound_mixed_trellis_slots(x, weights, ids, binding, buffers, live_rows_ptr=live_rows_ptr)

    def route(self, launch, capacity):
        if getattr(launch, "path", "") == "a16_prefill":
            return self._ws_a16().route(launch, capacity)
        if getattr(launch, "path", "") == "a8_prefill":
            k = launch.kernel
            return {"slot_class": launch.slot_class, "menu": list(launch.code_menu), "kernel": launch.slot_kernel,
                    "class": type(k).__name__, "tiles": list(k.ws_tiles), "coop_fc2": bool(k.ws_coop_fc2),
                    "fp16_gate": bool(getattr(k, "ws_fp16_gate", False)), "dynamic": bool(k.ws_dynamic),
                    "fc1_stages": [k._layout_fc1["a_stages"], k._layout_fc1["bc_stages"]],
                    "fc2_stages": [k._layout_fc2["a_stages"], k._layout_fc2["bc_stages"]]}
        return {"slot_kernel": launch.slot_kernel, "slot_class": launch.slot_class, "menu": list(launch.code_menu),
                "launches": [list(r) for r in launch.route_launches], "blocks_per_sm": launch.blocks_per_sm,
                "smem": launch.shared_memory_bytes}


def bench_backend():
    return _BenchBackend()


__all__ = [
    "FITQ2_CODE_LADDER",
    "SLOT_COUNT",
    "SLOT_DISPATCH_PATHS",
    "FitqSlotsBinding",
    "FitqSlotsCompileResult",
    "bench_backend",
    "bind_mixed_trellis_slots",
    "a16s_plan",
    "compile_fitq2_slots",
    "fitq2_code_menu_mask",
    "make_slot_buffers",
    "ragged_map_words",
    "run_bound_mixed_trellis_slots",
    "slot_sentinel",
    "trellis_tile_u32",
    "validate_abi_slots",
    "validate_slot_layer",
]
