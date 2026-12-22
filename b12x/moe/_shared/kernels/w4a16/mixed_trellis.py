"""One-launch mixed-bitrate ``trellis_t256`` MoE execution.

The route packer assigns every global expert to one combined expert namespace.
Input/intermediate rotations therefore run once. Per-tile dispatch resolves the
combined expert to a bitrate-specialized K2 through K6 decoder while preserving
the single cooperative FC1/activation/FC2 grid used by homogeneous trellis
execution. The decoder codebook is a compile-time parameter shared with the
fused W4A16 kernel ABI.

The module stays internal because checkpoint interpretation and runtime planning
belong to the serving framework; B12X owns only the prepared kernel path.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field, fields, replace
from functools import partial
import math
import struct
from typing import Protocol, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.compiler import OptLevel
from cutlass.cutlass_dsl import Int32, Int64, Uint32

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics import (
    bfloat2_to_float2_scaled,
    cvt_bf16x2_to_f16x2_via_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    half2_to_float2_scaled,
    ld_global_nc_v2_u32,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_v2_u32,
)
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
    FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
    FITQ2_ROUTED_LAYOUT_N64_MAJOR,
    FITQ2_TILE_ORDER_INPUT_MAJOR,
    FITQ2_TILE_ORDER_N64_MAJOR,
    FITQ_CODES,
    FITQ_Q_WIDTHS,
    FITQ_A16_LAYOUTS,
    FITQ_LOW_LAYOUTS,
    FITQ_Q4K6_KEY,
    FITQ_Q_STREAM_BITS,
    fitq2_routed_layout_tag,
    fitq_stored_width,
    MCG,
    MUL1,
    MUL1_K2P5_BITS,
    normalize_codebook,
    normalize_fitq2_tile_order,
    normalize_mixed_codebook,
    trellis_tile_u32,
    validate_codebook_bits,
)

from .fitq2_routed import fitq2_a16_permute_quad_f16x2
from .host import (
    max_packed_route_slots,
    packed_gemm_scratch_elements,
    route_pack_capacity,
    route_pack_warmup_token_counts,
)
from .k4_mul1_policy import resolve_k4_mul1_decode_policy
from .kernel import (
    FitqRowScaleMixin,
    _SQG_XOR_CHEB_T12_LUT_ENTRIES,
    _SQG_XOR_CHEB_T12_SMEM_REGION_BYTES,
    W4A16FusedMoeKernel,
    _cutlass_element_dtype,
    _fake_m_for_specialization,
    _lane_bit_sign_f32,
    _ld_global_nc_v2_u32_pred,
    _trellis256_execution_lut,
    _w4a16_small_m_splitk_enabled,
    compile_w4a16_topk_sum,
    pack_topk_routes_by_expert,
)

# Exporters require the synchronized persistent policy for compact ML4 TP5.
ML4_COMPACT_SM121 = True

# Projection descriptors pack the tier in the high bits and the tier-local
# expert in the low bits. Preserve nine bits for existing E<=512 geometries;
# E896 uses ten. This is an in-process int32 artifact, not a checkpoint ABI.
_MAX_TIER_EXPERTS = 1024


def _fitq_sm120_low_pair(bits) -> bool:
    """Planner markers of a code below 2 bits paired with fq2/fq2p5/fq3/fq4 (#1052 SM120 dedicated kernels)."""
    from .fitq2_lowbit_sm120 import fitq_sm120_low_pair

    return fitq_sm120_low_pair(bits)


def _descriptor_bits(route_num_experts: int) -> int:
    """Static routed geometry, not the padded projection-bank slot count."""
    if not 1 <= int(route_num_experts) <= _MAX_TIER_EXPERTS:
        raise ValueError("mixed Trellis routed expert count must be in [1, 1024]")
    return 9 if int(route_num_experts) <= 512 else 10


# One SM120 AOT package serves the 188-SM PRO 6000 and the 170-SM 5090.
# Only workspace sizing uses these bounds; cooperative grids use the live card.
EXL3_AOT_MAX_SMS = {(12, 0): 188, (12, 1): 48}


# Below this many rows a (route, block) unit per warp keeps the grid busy;
# above it, each token's input block is read once for all of its routes.
_TOKEN_MAJOR_ROTATION_MIN_ROWS = 64
# H128 blocks one warp rotates per token-major unit (expert ids load once).
_ROTATION_BLOCKS_PER_UNIT = 8


@dataclass(frozen=True)
class MixedTrellisCompileResult:
    compiled: object
    topk_sum: object
    trellis_lut: torch.Tensor
    size_m: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    tier0_num_experts: int
    tier1_num_experts: int
    tier0_bits: int
    tier1_bits: int
    trellis_codebook: str
    fc1_tile_k: int
    fc1_tile_n: int
    fc2_tile_k: int
    fc2_tile_n: int
    moe_block_size: int
    fc2_moe_block_size: int
    fc2_schedule_route_block_factor: int
    max_m_blocks: int
    blocks_per_sm: int
    sms: int
    shared_memory_bytes: int
    rotation_input_dtype: str
    route_ids_dtype: torch.dtype
    direct_topk_routes: bool
    broadcast_suh: bool
    broadcast_svh: bool
    fitq_srow_bytes: int = field(default=2, kw_only=True)
    tile_order: str = field(default=FITQ2_TILE_ORDER_INPUT_MAJOR, kw_only=True)
    # Option-C routed manifest layout tag ("option_c_input_major" / "option_c_n64_major")
    # for FITQ 2.0 exports; None for EXL3 (MCG/MUL1/SQG).
    fitq2_routed_layout: str | None = field(default=None, kw_only=True)
    paired_boundary: str | None = field(default=None, kw_only=True)
    compact_weights: bool = field(default=False, kw_only=True)
    # FC1 rotates staged token rows itself; nothing writes rotation_up.
    fused_input_rotation: bool = field(default=False, kw_only=True)
    # Warp-specialized prefill (mixed_trellis_ws): FC1, SwiGLU and FC2 as three
    # launches of producer/consumer CTAs; FC1 rotates its input rows itself.
    warp_specialized: bool = field(default=False, kw_only=True)
    ws_prerotate: bool = field(default=False, kw_only=True)
    # Nonzero only for flat Q prefill with a separate sum. In bytes.
    ws_side_claim: int = field(default=0, kw_only=True)
    ws_claim_slot: str | None = field(default=None, kw_only=True)
    # FC1 input rows: "bf16" [M, H], or "e4m3_k32" wire rows [M, H + H/32]
    # bytes (E4M3 values, then one UE8M0 scale per 32) that the
    # warp-specialized producers widen in shared memory.
    input_format: str = field(default="bf16", kw_only=True)
    row_addresses: bool = field(default=False, kw_only=True)
    # Warp-specialized input-row ring depth (None: the kernel's default).
    ws_input_stages: int | None = field(default=None, kw_only=True)
    # Opt-in INT8 activations/decoded weights for warp-specialized prefill.
    activations: str = field(default="a16", kw_only=True)
    # The L2 decode schedule's canonical spec (None: the default schedule).
    decode_schedule: str | None = field(default=None, kw_only=True)
    # AOT workspace capacity; None preserves device-sized JIT allocations.
    workspace_sms: int | None = field(default=None, kw_only=True)
    # Dedicated FITQ WS A8 fused direct-to-output FC2 reduction metadata.
    fitq_ws_a8_fused_reduce: bool = field(default=False, kw_only=True)
    # Runtime-unit Q codes. K2/K3 use stored widths in tier0_bits / tier1_bits,
    # extended A16 tiers retain their native markers.
    fitq_q_codes: tuple[str | None, str | None] = field(default=(None, None), kw_only=True)
    # Each tier's width key as compiled: its stored bits, or the code id naming its FITQ decode.
    tier_keys: tuple[int, int] = field(default=(0, 0), kw_only=True)
    fitq_ws_a8_abi_version: int = field(default=0, kw_only=True)
    fitq_ws_a8_accum_bits: int = field(default=0, kw_only=True)
    fitq_ws_a8_workspace_words: int = field(default=0, kw_only=True)
    fitq_ws_a8_tok_exp_off: int = field(default=0, kw_only=True)
    fitq_ws_a8_prerotate: bool = field(default=False, kw_only=True)
    fitq_ws_a8_in_kernel_finalize: bool = field(default=False, kw_only=True)
    # One SUH shared by every expert and both FC1 projections: one INT8 row per token (#622).
    fitq_ws_a8_shared_rotation: bool = field(default=False, kw_only=True)
    fitq_ws_a16_fused_out: bool = field(default=False, kw_only=True)
    # Zeroed int32 workspace words the FITQ WS A16 arrive-finalize FC2 needs
    # (claim counter + one arrival counter per token and FC2 N tile).
    fitq_ws_a16_af_workspace_words: int = field(default=0, kw_only=True)
    activation: str = field(default="silu", kw_only=True)
    fc2_dtype: str = field(default="fp16", kw_only=True)
    # Row-address FITQ WS A8 (#623): waves above this many rows run FC2 as two token-range
    # passes with their own route tables in ``buffers.fc2`` (0: always one FC2 pass).
    fitq_ws_a8_fc2_split_rows: int = field(default=0, kw_only=True)
    live_rows: bool = field(default=False, kw_only=True)
    # Dedicated V4.1 MUL1 (25, 3) persistent decode split-K and scratch metadata.
    v41_mul1_fc1_split_k: int = field(default=1, kw_only=True)
    v41_mul1_fc2_scratch_bytes: int = field(default=0, kw_only=True)
    v41_mul1_inline_route_pack: bool = field(default=False, kw_only=True)
    # Opt-in routed INT8 decode (fitq2_routed_a8_decode, #1052 / #1057 part B): activations == "a8" on a decode plan.
    fitq_a8_decode: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        normalized_order = normalize_fitq2_tile_order(self.tile_order)
        if normalized_order != self.tile_order:
            object.__setattr__(self, "tile_order", normalized_order)
        expected_layout = fitq2_routed_layout_tag(self.trellis_codebook, normalized_order)
        if self.fitq2_routed_layout is None:
            if expected_layout is not None:
                object.__setattr__(self, "fitq2_routed_layout", expected_layout)
        elif self.fitq2_routed_layout != expected_layout:
            raise ValueError(
                f"inconsistent fitq2_routed_layout {self.fitq2_routed_layout!r} for "
                f"codebook={self.trellis_codebook!r}, tile_order={normalized_order!r}; "
                f"expected {expected_layout!r}"
            )

    def side_claim_binding(self, workspace: torch.Tensor) -> tuple[str, int]:
        """Pointer slot and byte offset from workspace for the second flat launch.

        A16 shifts its claims-only workspace. A8 keeps workspace at its base
        for the shared scales and sums and uses FC2 scratch as a selector.
        """
        slot, offset = self.ws_claim_slot, self.ws_side_claim
        if not slot or offset < 8 or offset % 16:
            raise ValueError("launch has no independent FITQ claim counters")
        if (workspace.dtype != torch.int32 or not workspace.is_contiguous()
                or workspace.numel() * workspace.element_size() < offset + 8):
            raise ValueError("invalid flat FITQ workspace for the side claim counters")
        return slot, offset


@dataclass(frozen=True)
class MixedTrellis3CompileResult(MixedTrellisCompileResult):
    """Launch metadata for a descriptor-selected three-tier specialization."""

    tier2_num_experts: int
    tier2_bits: int


def _normalize_mixed_trellis_format(
    codebook: str | int,
    bits: Sequence[int],
) -> tuple[str, tuple[int, ...]]:
    """Validate one compile-time codebook/tier-set selection.

    Expert membership and projection descriptors remain runtime artifact data;
    only the distinct decoder tiers and their common codebook specialize a
    kernel. This is deliberately independent of model identity.
    """

    normalized = normalize_mixed_codebook(codebook)
    tiers = tuple(int(value) for value in bits)
    if len(tiers) not in (2, 3):
        raise ValueError("mixed Trellis requires exactly two or three tiers")
    if normalized == FITQ and len(tiers) != 2 and any(key in FITQ_A16_LAYOUTS for key in tiers):
        raise ValueError("extended FITQ markers require two A16 tiers")
    # A uniform FITQ plan reserves the second slot for the empty projection.
    uniform_fitq = normalized == FITQ and len(tiers) == 2 and (tiers[0] in FITQ_Q_WIDTHS or tiers == (4, 4))
    if len(set(tiers)) != len(tiers) and not uniform_fitq:
        raise ValueError(
            "mixed Trellis tiers must be distinct; "
            f"got {tuple(f'K{value}' for value in tiers)}"
        )
    for value in tiers:
        validate_codebook_bits(normalized, value)
    return normalized, tiers


@dataclass(frozen=True)
class MixedTrellisRotations:
    intermediate: torch.Tensor
    gate_suh: torch.Tensor | None
    up_suh: torch.Tensor
    down_svh: torch.Tensor


@dataclass(frozen=True)
class MixedTrellisBinding:
    """Validated fixed artifacts for a two-tier launch."""

    launch: MixedTrellisCompileResult
    tiers: tuple[MixedTrellisTier, MixedTrellisTier]
    global_to_combined: torch.Tensor
    descriptor_map: torch.Tensor
    rotations: MixedTrellisRotations
    gate_counts: tuple[int, int]
    up_counts: tuple[int, int]
    fc2_counts: tuple[int, int]
    total_experts: int
    route_num_experts: int
    device: torch.device
    tier_pointers: tuple[tuple[object, ...], ...]
    descriptor_map_ptr: object
    intermediate_rotations_ptr: object
    gate_suh_ptr: object
    up_suh_ptr: object
    global_to_combined_ptr: object
    down_svh_ptr: object
    # Immutable FITQ WS A8 FC2 weight-scale certification computed once at bind time.
    w2_fitq_scale_bound: float | None = field(default=None, kw_only=True)
    fitq_ws_a8_accum_shift: int | None = field(default=None, kw_only=True)
    fitq_ws_a8_certified: bool = field(default=False, kw_only=True)


@dataclass(frozen=True)
class MixedTrellis3Binding:
    """Validated fixed artifacts for a three-tier launch."""

    launch: MixedTrellis3CompileResult
    tiers: tuple[MixedTrellisTier, MixedTrellisTier, MixedTrellisTier]
    global_to_combined: torch.Tensor
    descriptor_map: torch.Tensor
    rotations: MixedTrellisRotations
    gate_counts: tuple[int, int, int]
    up_counts: tuple[int, int, int]
    fc2_counts: tuple[int, int, int]
    total_experts: int
    route_num_experts: int
    device: torch.device
    tier_pointers: tuple[tuple[object, ...], ...]
    descriptor_map_ptr: object
    intermediate_rotations_ptr: object
    gate_suh_ptr: object
    up_suh_ptr: object
    global_to_combined_ptr: object
    down_svh_ptr: object
    # Immutable FITQ WS A8 FC2 weight-scale certification computed once at bind time.
    w2_fitq_scale_bound: float | None = field(default=None, kw_only=True)
    fitq_ws_a8_accum_shift: int | None = field(default=None, kw_only=True)
    fitq_ws_a8_certified: bool = field(default=False, kw_only=True)


@dataclass(frozen=True)
class FitqWsA8ScratchContract:
    """Typed scratch/accumulator ABI contract for FITQ WS A8 fused direct-reduce launches.

    ``zero_initialized`` and ``exclusive_owner`` are immutable producer-upheld ownership
    preconditions across calls and CUDA graph capture/replay (validated as pure host
    metadata before any route-packing or kernel scratch mutation, without per-launch GPU
    memory reads). External/AOT callers providing custom buffers must preserve zeroed
    persistent ``workspace`` state between launches and exclusive non-concurrent ownership.
    """

    abi_version: int
    schedule: str
    capacity_rows: int
    hidden_size: int
    intermediate_size: int
    accum_bits: int
    workspace_words: int
    tok_exp_off: int
    activated_stride_bytes: int
    fc1_rot_bytes: int
    fc1_meta_bytes: int
    fc2_alias_mode: str
    zero_initialized: bool = True
    exclusive_owner: bool = True


@dataclass
class MixedTrellisBuffers:
    rotation_gate: torch.Tensor
    rotation_up: torch.Tensor
    fc1: torch.Tensor
    activated: torch.Tensor
    fc2: torch.Tensor
    output: torch.Tensor
    packed_route_indices: torch.Tensor
    block_expert_ids: torch.Tensor
    packed_route_count: torch.Tensor
    expert_offsets: torch.Tensor
    expert_counts: torch.Tensor
    fc1_scratch: torch.Tensor
    fc2_scratch: torch.Tensor
    workspace: torch.Tensor
    ws_a8_contract: FitqWsA8ScratchContract | None = None

    @property
    def allocation_owners(self) -> dict[str, str] | None:
        """Explicit storage-owner map for dtype-aliased buffer views (e.g. BF16 fc2 -> rotation_gate).

        Exposed as a property rather than a dataclass field so callers iterating
        ``dataclasses.fields(buffers)`` (such as shipping CuteAFD AOT exporters)
        observe the exact unchanged device-buffer field inventory.
        """
        return getattr(self, "_allocation_owners", None)


class MixedTrellisTier(Protocol):
    """Prepared Trellis tier fields consumed by the mixed launch."""

    num_experts: int
    trellis_codebook: str | int
    intermediate_rotations: torch.Tensor
    gate_suh: torch.Tensor | None
    up_suh: torch.Tensor
    down_svh: torch.Tensor
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    w13_global_scale: torch.Tensor
    w2_global_scale: torch.Tensor


class W4A16MixedTrellisKernel(FitqRowScaleMixin):
    """One cooperative grid over two native Trellis bitrates."""

    # Persistent compile keys do not include launch source text. Change this
    # version whenever the compiled argument or tensor-layout contract changes.
    ABI_VERSION = 21
    _token_major_rotation = False
    compact_weights = False
    fitq_n64_major = False
    COMPACT_DESCRIPTOR_ROWS = 7

    descriptor_bits = 9

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        descriptor_bits: int = 9,
        paired_boundary: str | None = None,
        compact_weights: bool = False,
        token_major_rotation: bool = False,
        tile_order: str | None = None,
        fitq_n64_major: bool | None = None,
    ):
        for name, moe in (("driver", driver), ("tier0", tier0), ("tier1", tier1)):
            if not moe.full_rotation or not moe.intermediate_rotation:
                raise ValueError(f"mixed Trellis {name} requires full rotation")
            if moe.tc_decode_fused_sum:
                raise ValueError(f"mixed Trellis {name} cannot use TC decode")
            if moe.weight_layout != "trellis_t256":
                raise ValueError(f"mixed Trellis {name} requires native t256 weights")
            if moe.element_dtype != "fp16":
                raise ValueError(f"mixed Trellis {name} requires fp16 GEMM operands")
        for attr in (
            "size_m",
            "hidden_size",
            "intermediate_size",
            "fc1_cols",
            "top_k",
            "moe_block_size",
            "activation",
            "rotation_input_dtype",
            "broadcast_suh",
            "trellis_codebook",
            "tile_order",
            "direct_topk_routes",
            "cta_threads",
            "sms",
        ):
            values = tuple(getattr(moe, attr) for moe in (driver, tier0, tier1))
            if values[1:] != values[:-1]:
                raise ValueError(f"mixed Trellis kernels disagree on {attr}: {values}")
        for phase in ("fc1", "fc2"):
            gemms = tuple(getattr(moe, phase) for moe in (driver, tier0, tier1))
            geometry = tuple(
                (
                    g.n_tiles,
                    g.k_tiles,
                    g.tile_n,
                    g.tile_k,
                    g.cta_threads,
                    g.moe_block_size,
                    g.schedule_route_block_factor,
                )
                for g in gemms
            )
            if geometry[1:] != geometry[:-1]:
                raise ValueError(
                    f"mixed Trellis kernels disagree on {phase} geometry: {geometry}"
                )
        fc2_factor = int(driver.fc2.schedule_route_block_factor)
        expected_factor = int(driver.moe_block_size // driver.fc2.moe_block_size)
        if fc2_factor < 1 or expected_factor % fc2_factor != 0:
            raise ValueError(
                "mixed Trellis FC2 schedule factor must divide one packed "
                f"route block: factor={fc2_factor}, maximum={expected_factor}"
            )
        self.descriptor_bits = descriptor_bits
        if descriptor_bits not in (9, 10):
            raise ValueError("descriptor width must be 9 or 10 bits")
        if max(tier0.num_experts, tier1.num_experts) > (1 << descriptor_bits):
            raise ValueError("tier-local expert ids exceed descriptor width")
        if driver.num_experts != tier0.num_experts + tier1.num_experts:
            raise ValueError("driver expert count must equal the sum of both tiers")
        if paired_boundary not in (None, "first", "last"):
            raise ValueError("paired boundary must be first, last, or None")
        if paired_boundary is not None:
            if not is_gated_moe_activation(driver.activation):
                raise ValueError("paired boundary requires a gated activation")
            if driver.intermediate_size < 256 or driver.intermediate_size % 128:
                raise ValueError("paired boundary requires at least two whole resident H128 blocks")
            for moe in (driver, tier0, tier1):
                if not moe.fc1.schedule_whole_tiles or not moe.fc2.schedule_whole_tiles:
                    raise ValueError("paired boundary requires whole-tile scheduling")
                if 128 % moe.fc1.tile_n or 128 % moe.fc2.tile_k:
                    raise ValueError("paired boundary must align to FC1 N and FC2 K tiles")
        if compact_weights:
            if paired_boundary is not None:
                raise ValueError("compact weights use live widths, not paired boundary flags")
            if driver.intermediate_size < 128 or driver.intermediate_size % 128:
                raise ValueError("compact weights require whole resident H128 blocks")
            for moe in (driver, tier0, tier1):
                if not moe.fc1.schedule_whole_tiles or not moe.fc2.schedule_whole_tiles:
                    raise ValueError("compact weights require whole-tile scheduling")
                if driver.intermediate_size % moe.fc1.tile_n or 128 % moe.fc2.tile_k:
                    raise ValueError("compact widths must align to FC1 N and FC2 K tiles")
        self.compact_weights = bool(compact_weights)
        self.paired_boundary = paired_boundary
        self._token_major_rotation = bool(token_major_rotation)
        self.fitq_srow_bytes = driver.fitq_srow_bytes if driver.trellis_codebook == FITQ else 2
        if tile_order is not None or fitq_n64_major is not None:
            requested_order = normalize_fitq2_tile_order(
                tile_order, fitq_n64_major=fitq_n64_major
            )
            if requested_order != driver.tile_order:
                raise ValueError(
                    f"mixed Trellis tile_order {requested_order!r} disagrees with "
                    f"driver tile_order {driver.tile_order!r}"
                )
        self.tile_order = driver.tile_order
        self.fitq_n64_major = bool(driver.fc1.fitq_n64_major)
        self.fitq2_routed_layout = fitq2_routed_layout_tag(
            driver.trellis_codebook, self.tile_order
        )
        if self.fitq_n64_major and self.compact_weights:
            raise ValueError("FITQ 2.0 tile_order='n64_major' does not support compact_weights")
        if self.fitq_n64_major and self.paired_boundary is not None:
            raise ValueError("FITQ 2.0 tile_order='n64_major' does not support paired_boundary")
        self.driver = driver
        self.tier0 = tier0
        self.tier1 = tier1
        self.size_m = driver.size_m
        self.hidden_size = driver.hidden_size
        self.intermediate_size = driver.intermediate_size
        self.top_k = driver.top_k
        self.cta_threads = driver.cta_threads
        self.blocks_per_sm = min(
            driver.blocks_per_sm, tier0.blocks_per_sm, tier1.blocks_per_sm
        )
        self.shared_words = max(
            driver.shared_words, tier0.shared_words, tier1.shared_words
        )
        # Each bitrate has a different GEMM scratch footprint. The shared T12
        # table must follow the largest pre-LUT region, otherwise a wider tier
        # can overwrite a table placed at the driver's (K3) offset.
        self.sqg_xor_cheb_t12_smem_off = max(
            driver.sqg_xor_cheb_t12_smem_off,
            tier0.sqg_xor_cheb_t12_smem_off,
            tier1.sqg_xor_cheb_t12_smem_off,
        )

    def fitq_code_of(self, bits: int) -> str | None:
        """The FITQ code of the tier storing ``bits`` per weight (None for other codebooks)."""
        return next(t.fc1.fitq_code for t in (self.tier0, self.tier1) if int(t.trellis_bits) == int(bits))

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            "w4a16_mixed_trellis",
            self.ABI_VERSION,
            self.driver.__cache_key__,
            self.tier0.__cache_key__,
            self.tier1.__cache_key__,
            # Expert counts are runtime artifact data. All E-sized views and
            # dispatch bounds are reconstructed from the launch scalars.
            self.blocks_per_sm,
            self.shared_words,
            self.paired_boundary,
            self.token_major_rotation,
        ) + (() if self.descriptor_bits == 9 else ("descriptor_bits", self.descriptor_bits)) + (("compact_weights_v2",) if self.compact_weights else ())

    @cute.jit
    def _dispatch_tier_gemm(
        self,
        gemm,
        a_flat: cute.Tensor,
        a_alt_flat: cute.Tensor,
        b_flat: cute.Tensor,
        c_flat: cute.Tensor,
        scales_flat: cute.Tensor,
        global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        topk_weights: cute.Tensor,
        c_tmp: cute.Tensor,
        locks: cute.Tensor,
        trellis_lut_addr: Int64,
        smem_base: Int32,
        tid: Int32,
        route_block_idx: Int32,
        local_expert: Int32,
        output_n_tile: Int32,
        reduce_k_tile: Int32,
        reduce_tile_count: Int32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
        active_size_m: Int32,
    ):
        factor = gemm.schedule_route_block_factor
        first_route_block = route_block_idx * Int32(factor)
        first_lock_slot = lock_slot * Int32(factor)
        for subtile in cutlass.range_constexpr(factor):
            gemm._run_tile(
                a_flat,
                a_alt_flat,
                b_flat,
                c_flat,
                scales_flat,
                global_scale,
                packed_route_indices,
                topk_weights,
                c_tmp,
                locks,
                trellis_lut_addr,
                smem_base,
                tid,
                first_route_block + Int32(subtile),
                local_expert,
                output_n_tile,
                reduce_k_tile,
                reduce_tile_count,
                reduce_slice_count,
                reduce_slice_idx,
                first_lock_slot + Int32(subtile),
                active_size_m,
            )

    def _dispatch_bound(self, is_fc1, combined_expert, gemm, compact_weight, *args):
        """Trace-time Python: bind the fused FC1 input rotation (SUH tables and
        the tile's combined expert) around one tier GEMM dispatch."""
        if is_fc1 and self.driver.fused_input_rotation:
            gemm._rotation = (*self._fused_suh, combined_expert)
        gemm._compact_weight = compact_weight
        try:
            self._dispatch_tier_gemm(gemm, *args)
        finally:
            gemm._rotation = None
            gemm._compact_weight = None

    @cute.jit
    def _emit_tier_tile(
        self,
        is_fc1: cutlass.Constexpr,
        a_flat: cute.Tensor,
        a_alt_flat: cute.Tensor,
        t0_b_flat: cute.Tensor,
        t0_scales_flat: cute.Tensor,
        t0_global_scale: cute.Tensor,
        t1_b_flat: cute.Tensor,
        t1_scales_flat: cute.Tensor,
        t1_global_scale: cute.Tensor,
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
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        route_block_idx: Int32,
        output_n_tile: Int32,
        reduce_k_tile: Int32,
        reduce_tile_count: Int32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
    ):
        if cutlass.const_expr(self.driver.direct_topk_routes):
            combined_expert = packed_route_indices[route_block_idx].to(Int32)
        else:
            metadata_block_idx = route_block_idx
            if cutlass.const_expr(not is_fc1):
                metadata_block_idx = route_block_idx // Int32(
                    self.driver.moe_block_size
                    // (
                        self.driver.fc2.moe_block_size
                        * self.driver.fc2.schedule_route_block_factor
                    )
                )
            combined_expert = block_expert_ids[metadata_block_idx].to(Int32)
        total_experts = tier0_num_experts + tier1_num_experts
        # Gate and up projections may assign one expert to different tiers, so
        # FC1 selects a descriptor row from its output-N half. FC2 always uses
        # the down-projection row. The projection-aware tile policy keeps the
        # FC1 half boundary aligned to whole CTA N tiles.
        descriptor_row = Int32(2)
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.driver.activation_is_gated):
                fc1_half_tiles = Int32(self.driver.fc1.n_tiles // 2)
                descriptor_row = Int32(0)
                if output_n_tile >= fc1_half_tiles:
                    descriptor_row = Int32(1)
            else:
                descriptor_row = Int32(1)
        if combined_expert >= Int32(0) and combined_expert < total_experts:
            descriptor = descriptor_map[
                descriptor_row * total_experts + combined_expert
            ].to(Int32)
            compact_weight = None
            if cutlass.const_expr(self.compact_weights):
                # Rows 0..2 retain tier/local IDs. Row 3 is the true H128
                # width; rows 4..6 are projection offsets in uint32 words.
                # Binding requires positive tile-aligned widths. A single
                # FC1 tile per half therefore proves every live width is full.
                full_width = self.driver.intermediate_size == self.driver.fc1.tile_n
                if cutlass.const_expr(full_width):
                    live_width = Int32(self.driver.intermediate_size)
                else:
                    live_width = descriptor_map[
                        Int64(3) * total_experts.to(Int64) + combined_expert.to(Int64)
                    ].to(Int32)
                weight_offset = descriptor_map[
                    (descriptor_row.to(Int64) + Int64(4)) * total_experts.to(Int64)
                    + combined_expert.to(Int64)
                ].to(Int64)
                compact_weight = (weight_offset, live_width, is_fc1, full_width)
                if cutlass.const_expr(not full_width):
                    if cutlass.const_expr(is_fc1):
                        if cutlass.const_expr(self.driver.activation_is_gated):
                            if output_n_tile % fc1_half_tiles >= live_width // Int32(self.driver.fc1.tile_n):
                                descriptor = Int32(-1)
                        else:
                            if output_n_tile >= live_width // Int32(self.driver.fc1.tile_n):
                                descriptor = Int32(-1)
                    else:
                        reduce_tile_count = live_width // Int32(self.driver.fc2.tile_k)
            if cutlass.const_expr(self.paired_boundary is not None):
                # The fourth descriptor row is mutable batch metadata: one
                # means compute the boundary block, zero means omit it. The
                # first three rows and all physical tensor strides stay fixed.
                owns_boundary = descriptor_map[
                    Int64(3) * total_experts.to(Int64) + combined_expert.to(Int64)
                ].to(Int32)
                if owns_boundary == Int32(0):
                    if cutlass.const_expr(is_fc1):
                        local_n = output_n_tile % fc1_half_tiles
                        if cutlass.const_expr(self.paired_boundary == "first"):
                            if local_n < Int32(128 // self.driver.fc1.tile_n):
                                descriptor = Int32(-1)
                        else:
                            if local_n >= Int32((self.driver.intermediate_size - 128) // self.driver.fc1.tile_n):
                                descriptor = Int32(-1)
                    else:
                        # Whole-tile scheduling assigns the full reduction to
                        # this CTA. Trim actual K reads, retaining the resident
                        # physical A/B strides and the ordinary output store.
                        reduce_tile_count = Int32((self.driver.intermediate_size - 128) // self.driver.fc2.tile_k)
                        if cutlass.const_expr(self.paired_boundary == "first"):
                            reduce_k_tile = Int32(128 // self.driver.fc2.tile_k)
            if descriptor >= Int32(0):
                tier = descriptor >> Int32(self.descriptor_bits)
                local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
                # FC1 is bounded by the tier's FC1 slot count; FC2 by its own
                # independent count, since per-projection membership lets the
                # two differ. Both remain real bounds.
                if cutlass.const_expr(is_fc1):
                    if cutlass.const_expr(self.driver.activation_is_gated):
                        tier0_in_bounds = local_expert < tier0_gate_experts
                        if output_n_tile >= fc1_half_tiles:
                            tier0_in_bounds = local_expert < tier0_up_experts
                    else:
                        tier0_in_bounds = local_expert < tier0_up_experts
                else:
                    tier0_in_bounds = local_expert < tier0_fc2_experts
                if tier == Int32(0) and tier0_in_bounds:
                    if cutlass.const_expr(is_fc1):
                        gemm = self.tier0.fc1
                    else:
                        gemm = self.tier0.fc2
                    self._dispatch_bound(
                        is_fc1,
                        combined_expert,
                        gemm,
                        compact_weight,
                        a_flat,
                        a_alt_flat,
                        t0_b_flat,
                        c_flat,
                        t0_scales_flat,
                        t0_global_scale,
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
                if cutlass.const_expr(is_fc1):
                    if cutlass.const_expr(self.driver.activation_is_gated):
                        tier1_in_bounds = local_expert < tier1_gate_experts
                        if output_n_tile >= fc1_half_tiles:
                            tier1_in_bounds = local_expert < tier1_up_experts
                    else:
                        tier1_in_bounds = local_expert < tier1_up_experts
                else:
                    tier1_in_bounds = local_expert < tier1_fc2_experts
                if tier == Int32(1) and tier1_in_bounds:
                    if cutlass.const_expr(is_fc1):
                        gemm = self.tier1.fc1
                    else:
                        gemm = self.tier1.fc2
                    self._dispatch_bound(
                        is_fc1,
                        combined_expert,
                        gemm,
                        compact_weight,
                        a_flat,
                        a_alt_flat,
                        t1_b_flat,
                        c_flat,
                        t1_scales_flat,
                        t1_global_scale,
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

    @cute.jit
    def _prefetch_tier_tile(
        self,
        is_fc1: cutlass.Constexpr,
        t0_b_flat: cute.Tensor,
        t1_b_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tid: Int32,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        route_block_idx: Int32,
        output_n_tile: Int32,
    ):
        """L2 weight schedule: resolve a whole tile's expert exactly as
        _emit_tier_tile does (packed routes, disjoint ownership) and prefetch
        its first weight K tiles with the owning tier's GEMM geometry."""
        metadata_block_idx = route_block_idx
        if cutlass.const_expr(not is_fc1):
            metadata_block_idx = route_block_idx // Int32(
                self.driver.moe_block_size
                // (
                    self.driver.fc2.moe_block_size
                    * self.driver.fc2.schedule_route_block_factor
                )
            )
        combined_expert = block_expert_ids[metadata_block_idx].to(Int32)
        total_experts = tier0_num_experts + tier1_num_experts
        descriptor_row = Int32(2)
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.driver.activation_is_gated):
                fc1_half_tiles = Int32(self.driver.fc1.n_tiles // 2)
                descriptor_row = Int32(0)
                if output_n_tile >= fc1_half_tiles:
                    descriptor_row = Int32(1)
            else:
                descriptor_row = Int32(1)
        if combined_expert >= Int32(0) and combined_expert < total_experts:
            descriptor = descriptor_map[
                descriptor_row * total_experts + combined_expert
            ].to(Int32)
            if descriptor >= Int32(0):
                tier = descriptor >> Int32(self.descriptor_bits)
                local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
                if cutlass.const_expr(is_fc1):
                    if cutlass.const_expr(self.driver.activation_is_gated):
                        tier0_in_bounds = local_expert < tier0_gate_experts
                        tier1_in_bounds = local_expert < tier1_gate_experts
                        if output_n_tile >= fc1_half_tiles:
                            tier0_in_bounds = local_expert < tier0_up_experts
                            tier1_in_bounds = local_expert < tier1_up_experts
                    else:
                        tier0_in_bounds = local_expert < tier0_up_experts
                        tier1_in_bounds = local_expert < tier1_up_experts
                else:
                    tier0_in_bounds = local_expert < tier0_fc2_experts
                    tier1_in_bounds = local_expert < tier1_fc2_experts
                # GEMMs are named inline: CuTe DSL cannot carry a Python
                # object through a runtime branch.
                if tier == Int32(0) and tier0_in_bounds:
                    if cutlass.const_expr(is_fc1):
                        self.tier0.fc1._prefetch_tile_b_l2(
                            t0_b_flat, packed_route_indices, tid,
                            route_block_idx, local_expert, output_n_tile,
                        )
                    else:
                        self.tier0.fc2._prefetch_tile_b_l2(
                            t0_b_flat, packed_route_indices, tid,
                            route_block_idx, local_expert, output_n_tile,
                        )
                if tier == Int32(1) and tier1_in_bounds:
                    if cutlass.const_expr(is_fc1):
                        self.tier1.fc1._prefetch_tile_b_l2(
                            t1_b_flat, packed_route_indices, tid,
                            route_block_idx, local_expert, output_n_tile,
                        )
                    else:
                        self.tier1.fc2._prefetch_tile_b_l2(
                            t1_b_flat, packed_route_indices, tid,
                            route_block_idx, local_expert, output_n_tile,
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
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
        # Projection-count scalars form an ABI tail and callers pass them by
        # keyword, so the preceding positional slots remain stable. CuTe DSL
        # traces every parameter and cannot type a None default.
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
    ):
        tier0_experts = cutlass.Int64(tier0_num_experts)
        # FC2 extents are independent of the FC1 slot counts.
        tier0_fc2 = cutlass.Int64(tier0_fc2_experts)
        tier1_fc2 = cutlass.Int64(tier1_fc2_experts)
        # The w13 descriptor is sized by the gate count so the GEMM's
        # cute.size(w13)//2 up-block base lands at gate_count*proj_stride over
        # a tight [gate|up] buffer. When projection counts are omitted, the
        # binding contract requires one gate and one up plane per tier slot.
        tier0_gate = cutlass.Int64(tier0_gate_experts)
        tier1_gate = cutlass.Int64(tier1_gate_experts)
        tier1_experts = cutlass.Int64(tier1_num_experts)
        total_experts = tier0_experts + tier1_experts

        if cutlass.const_expr(self.driver.activation_is_gated):
            t0_w13 = cute.make_tensor(
                t0_w13_ptr,
                layout=cute.make_layout(
                    (
                        tier0_gate
                        * cutlass.Int64(self.hidden_size // 16)
                        * cutlass.Int64(self.driver.fc1_cols // 16)
                        * cutlass.Int64(self.tier0.trellis_tile_u32),
                    ),
                    stride=(1,),
                ),
            )
        else:
            t0_w13 = cute.make_tensor(
                t0_w13_ptr,
                layout=cute.make_layout(
                    (
                        cutlass.Int64(tier0_up_experts)
                        * cutlass.Int64(self.hidden_size // 16)
                        * cutlass.Int64(self.driver.fc1_cols // 16)
                        * cutlass.Int64(self.tier0.trellis_tile_u32),
                    ),
                    stride=(1,),
                ),
            )
        t0_w2 = cute.make_tensor(
            t0_w2_ptr,
            layout=cute.make_layout(
                (
                    tier0_fc2
                    * cutlass.Int64(self.intermediate_size // 16)
                    * cutlass.Int64(self.hidden_size // 16)
                    * cutlass.Int64(self.tier0.trellis_tile_u32),
                ),
                stride=(1,),
            ),
        )
        if cutlass.const_expr(self.driver.activation_is_gated):
            t1_w13 = cute.make_tensor(
                t1_w13_ptr,
                layout=cute.make_layout(
                    (
                        tier1_gate
                        * cutlass.Int64(self.hidden_size // 16)
                        * cutlass.Int64(self.driver.fc1_cols // 16)
                        * cutlass.Int64(self.tier1.trellis_tile_u32),
                    ),
                    stride=(1,),
                ),
            )
        else:
            t1_w13 = cute.make_tensor(
                t1_w13_ptr,
                layout=cute.make_layout(
                    (
                        cutlass.Int64(tier1_up_experts)
                        * cutlass.Int64(self.hidden_size // 16)
                        * cutlass.Int64(self.driver.fc1_cols // 16)
                        * cutlass.Int64(self.tier1.trellis_tile_u32),
                    ),
                    stride=(1,),
                ),
            )
        t1_w2 = cute.make_tensor(
            t1_w2_ptr,
            layout=cute.make_layout(
                (
                    tier1_fc2
                    * cutlass.Int64(self.intermediate_size // 16)
                    * cutlass.Int64(self.hidden_size // 16)
                    * cutlass.Int64(self.tier1.trellis_tile_u32),
                ),
                stride=(1,),
            ),
        )
        t0_w13_scales = cute.make_tensor(
            t0_w13_scales_ptr,
            layout=cute.make_layout(
                (
                    tier0_experts
                    * cutlass.Int64(self.tier0.fc1.scale_k_groups)
                    * cutlass.Int64(self.tier0.fc1.scale_size_n // 4),
                ),
                stride=(1,),
            ),
        )
        t0_w2_scales = cute.make_tensor(
            t0_w2_scales_ptr,
            layout=cute.make_layout(
                (
                    tier0_experts
                    * cutlass.Int64(self.tier0.fc2.scale_k_groups)
                    * cutlass.Int64(self.tier0.fc2.scale_size_n // 4),
                ),
                stride=(1,),
            ),
        )
        t1_w13_scales = cute.make_tensor(
            t1_w13_scales_ptr,
            layout=cute.make_layout(
                (
                    tier1_experts
                    * cutlass.Int64(self.tier1.fc1.scale_k_groups)
                    * cutlass.Int64(self.tier1.fc1.scale_size_n // 4),
                ),
                stride=(1,),
            ),
        )
        t1_w2_scales = cute.make_tensor(
            t1_w2_scales_ptr,
            layout=cute.make_layout(
                (
                    tier1_experts
                    * cutlass.Int64(self.tier1.fc2.scale_k_groups)
                    * cutlass.Int64(self.tier1.fc2.scale_size_n // 4),
                ),
                stride=(1,),
            ),
        )
        if cutlass.const_expr(self.driver.trellis_codebook == FITQ):
            # FITQ: fitq_srow per output column. Gated FC1 tables mirror the
            # tight [gate | up] payload planes, sized by the gate count so the
            # up plane starts at half the extent; ungated FC1 holds one
            # [up_experts, intermediate_size] plane.
            tier0_fc1_e = (
                tier0_gate
                if cutlass.const_expr(self.driver.activation_is_gated)
                else cutlass.Int64(tier0_up_experts)
            )
            tier1_fc1_e = (
                tier1_gate
                if cutlass.const_expr(self.driver.activation_is_gated)
                else cutlass.Int64(tier1_up_experts)
            )
            t0_w13_global = cute.make_tensor(
                t0_w13_global_ptr,
                layout=cute.make_layout(
                    (tier0_fc1_e * cutlass.Int64(self.driver.fc1_cols),), stride=(1,)),
            )
            t0_w2_global = cute.make_tensor(
                t0_w2_global_ptr,
                layout=cute.make_layout(
                    (tier0_fc2 * cutlass.Int64(self.hidden_size),), stride=(1,)),
            )
            t1_w13_global = cute.make_tensor(
                t1_w13_global_ptr,
                layout=cute.make_layout(
                    (tier1_fc1_e * cutlass.Int64(self.driver.fc1_cols),), stride=(1,)),
            )
            t1_w2_global = cute.make_tensor(
                t1_w2_global_ptr,
                layout=cute.make_layout(
                    (tier1_fc2 * cutlass.Int64(self.hidden_size),), stride=(1,)),
            )
        else:
            t0_w13_global = cute.make_tensor(
                t0_w13_global_ptr,
                layout=cute.make_layout((tier0_experts,), stride=(1,)),
            )
            t0_w2_global = cute.make_tensor(
                t0_w2_global_ptr,
                layout=cute.make_layout((tier0_fc2,), stride=(1,)),
            )
            t1_w13_global = cute.make_tensor(
                t1_w13_global_ptr,
                layout=cute.make_layout((tier1_experts,), stride=(1,)),
            )
            t1_w2_global = cute.make_tensor(
                t1_w2_global_ptr,
                layout=cute.make_layout((tier1_fc2,), stride=(1,)),
            )
        # Descriptor rows are gate, up, and down. A projection-independent
        # partition is represented by three identical rows.
        descriptor_map = cute.make_tensor(
            descriptor_map_ptr,
            layout=cute.make_layout((cutlass.Int64(self.COMPACT_DESCRIPTOR_ROWS if self.compact_weights else (4 if self.paired_boundary is not None else 3)) * total_experts,), stride=(1,)),
        )
        global_to_combined = cute.make_tensor(
            global_to_combined_ptr,
            layout=cute.make_layout(
                (route_num_experts.to(cutlass.Int64),), stride=(1,)
            ),
        )
        if cutlass.const_expr(self.driver.activation_is_gated):
            intermediate_rotations = cute.make_tensor(
                intermediate_rotations_ptr,
                layout=cute.make_layout(
                    (total_experts * cutlass.Int64(3 * self.intermediate_size),),
                    stride=(1,),
                ),
            )
        else:
            intermediate_rotations = cute.make_tensor(
                intermediate_rotations_ptr,
                layout=cute.make_layout(
                    (total_experts * cutlass.Int64(2 * self.intermediate_size),),
                    stride=(1,),
                ),
            )
        suh_rows = total_experts
        if cutlass.const_expr(self.driver.broadcast_suh):
            suh_rows = cutlass.Int64(1)
        gate_suh = cute.make_tensor(
            gate_suh_ptr,
            layout=cute.make_layout(
                (suh_rows * cutlass.Int64(self.hidden_size),), stride=(1,)
            ),
        )
        up_suh = cute.make_tensor(
            up_suh_ptr,
            layout=cute.make_layout(
                (suh_rows * cutlass.Int64(self.hidden_size),), stride=(1,)
            ),
        )
        trellis_lut = cute.make_tensor(
            trellis_lut_ptr,
            layout=cute.make_layout(
                (Int64(_SQG_XOR_CHEB_T12_LUT_ENTRIES),), stride=(1,)
            ),
        )
        rotation_input = cute.make_tensor(
            rotation_input_ptr,
            layout=cute.make_layout(
                (active_m.to(cutlass.Int64) * cutlass.Int64(self.hidden_size),),
                stride=(1,),
            ),
        )
        topk_weights = cute.make_tensor(
            topk_weights_ptr,
            layout=cute.make_layout(
                (active_m.to(cutlass.Int64) * cutlass.Int64(self.top_k),),
                stride=(1,),
            ),
        )
        trellis_lut = cute.make_tensor(
            trellis_lut_ptr,
            layout=cute.make_layout(
                (cutlass.Int64(_SQG_XOR_CHEB_T12_LUT_ENTRIES),), stride=(1,)
            ),
        )
        self.kernel(
            rotation_input,
            rotation_gate,
            rotation_up,
            t0_w13,
            t0_w2,
            t0_w13_scales,
            t0_w2_scales,
            t0_w13_global,
            t0_w2_global,
            t1_w13,
            t1_w2,
            t1_w13_scales,
            t1_w2_scales,
            t1_w13_global,
            t1_w2_global,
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
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            route_num_experts,
            active_m,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.cta_threads, 1, 1],
            min_blocks_per_mp=self.blocks_per_sm,
            cooperative=True,
            stream=stream,
        )

    @property
    def token_major_rotation(self) -> bool:
        """Packed-route layers rotate each token's input once for all of its
        routes instead of re-reading the token row per packed route."""
        return bool(
            self._token_major_rotation
            and not self.driver.fused_input_rotation
            and not self.driver.direct_topk_routes
            and self.paired_boundary is None
            and not self.driver.broadcast_suh
            and not self.driver.coupled_hadamard
            and self.driver.rotation_input_dtype == "bf16"
        )

    @cute.jit
    def _rotate_ungated_up_quad(
        self,
        x0: cutlass.Float32,
        x1: cutlass.Float32,
        x2: cutlass.Float32,
        x3: cutlass.Float32,
        up_suh: cute.Tensor,
        a_up: cute.Tensor,
        expert_j: Int32,
        token: Int32,
        j: Int32,
        col: Int32,
        lane: Int32,
    ):
        s_off = Int64(expert_j) * Int64(self.hidden_size) + Int64(col)
        out_off = (Int64(token) * Int64(self.top_k) + Int64(j)) * Int64(self.hidden_size) + Int64(col)
        sw0, sw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
        s0, s1 = half2_to_float2_scaled(sw0, cutlass.Float32(1.0))
        s2, s3 = half2_to_float2_scaled(sw1, cutlass.Float32(1.0))
        v0, v1 = half2_to_float2_scaled(
            pack_f32x2_to_f16x2(x0 * s0, x1 * s1), cutlass.Float32(1.0)
        )
        v2, v3 = half2_to_float2_scaled(
            pack_f32x2_to_f16x2(x2 * s2, x3 * s3), cutlass.Float32(1.0)
        )
        h0, h1, h2, h3 = self.driver._had128_quad(v0, v1, v2, v3, lane)
        p0 = pack_f32x2_to_f16x2(h0, h1)
        p1 = pack_f32x2_to_f16x2(h2, h3)
        if cutlass.const_expr(self.driver.trellis_codebook == FITQ):
            p0, p1 = fitq2_a16_permute_quad_f16x2(p0, p1, lane)
        st_global_v2_u32(get_ptr_as_int64(a_up, out_off), p0, p1)

    @cute.jit
    def _run_input_rotation_token_major(
        self,
        x_input: cute.Tensor,
        a_gate: cute.Tensor,
        a_up: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: Int32,
    ):
        # One warp owns eight H128 blocks of one token: each BF16 block is read
        # once and rotated for every route of the token. Lane t owns
        # elements 4t..4t+3 of a block; rounding matches the per-route path
        # (x and x*suh to fp16, fp32 butterfly, fp16 store).
        lane = tid & Int32(31)
        warps_per_cta = Int32(self.cta_threads // 32)
        hidden = Int32(self.hidden_size)
        nblk = Int32(self.hidden_size // 128)
        groups = (nblk + Int32(_ROTATION_BLOCKS_PER_UNIT - 1)) // Int32(_ROTATION_BLOCKS_PER_UNIT)
        unit = cta * warps_per_cta + (tid >> Int32(5))
        unit_stride = grid_x * warps_per_cta
        while unit < active_m * groups:
            token = unit // groups
            first_blk = (unit - token * groups) * Int32(_ROTATION_BLOCKS_PER_UNIT)
            last_blk = first_blk + Int32(_ROTATION_BLOCKS_PER_UNIT)
            if last_blk > nblk:
                last_blk = nblk
            experts = []
            for j in cutlass.range_constexpr(self.top_k):
                global_expert = raw_topk_ids[token * Int32(self.top_k) + Int32(j)].to(Int32)
                route_expert = Int32(-1)
                if global_expert >= Int32(0) and global_expert < route_num_experts:
                    route_expert = global_to_combined[global_expert].to(Int32)
                if route_expert >= total_experts:
                    route_expert = Int32(-1)
                experts.append(route_expert)
            blk = first_blk
            while blk < last_blk:
                col = blk * Int32(128) + lane * Int32(4)
                xw0, xw1 = ld_global_nc_v2_u32(get_ptr_as_int64(x_input, token * hidden + col))
                x0, x1 = bfloat2_to_float2_scaled(xw0, cutlass.Float32(1.0))
                x2, x3 = bfloat2_to_float2_scaled(xw1, cutlass.Float32(1.0))
                x0, x1 = half2_to_float2_scaled(pack_f32x2_to_f16x2(x0, x1), cutlass.Float32(1.0))
                x2, x3 = half2_to_float2_scaled(pack_f32x2_to_f16x2(x2, x3), cutlass.Float32(1.0))
                for j in cutlass.range_constexpr(self.top_k):
                    expert_j = experts[j]
                    if expert_j >= Int32(0):
                        if cutlass.const_expr(self.driver.activation_is_gated):
                            s_off = expert_j * hidden + col
                            out_off = (token * Int32(self.top_k) + Int32(j)) * hidden + col
                            for proj in cutlass.range_constexpr(2):
                                suh = gate_suh
                                out = a_gate
                                if cutlass.const_expr(proj == 1):
                                    suh = up_suh
                                    out = a_up
                                sw0, sw1 = ld_global_nc_v2_u32(get_ptr_as_int64(suh, s_off))
                                s0, s1 = half2_to_float2_scaled(sw0, cutlass.Float32(1.0))
                                s2, s3 = half2_to_float2_scaled(sw1, cutlass.Float32(1.0))
                                v0, v1 = half2_to_float2_scaled(
                                    pack_f32x2_to_f16x2(x0 * s0, x1 * s1), cutlass.Float32(1.0)
                                )
                                v2, v3 = half2_to_float2_scaled(
                                    pack_f32x2_to_f16x2(x2 * s2, x3 * s3), cutlass.Float32(1.0)
                                )
                                h0, h1, h2, h3 = self.driver._had128_quad(v0, v1, v2, v3, lane)
                                p0 = pack_f32x2_to_f16x2(h0, h1)
                                p1 = pack_f32x2_to_f16x2(h2, h3)
                                if cutlass.const_expr(self.driver.trellis_codebook == FITQ):
                                    p0, p1 = fitq2_a16_permute_quad_f16x2(p0, p1, lane)
                                st_global_v2_u32(get_ptr_as_int64(out, out_off), p0, p1)
                        else:
                            self._rotate_ungated_up_quad(
                                x0, x1, x2, x3, up_suh, a_up, expert_j, token, Int32(j), col, lane
                            )
                blk += Int32(1)
            unit += unit_stride

    @cute.jit
    def _run_input_rotation_token_major_ws(
        self,
        x_input: cute.Tensor,
        a_gate: cute.Tensor,
        a_up: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: Int32,
    ):
        lane = tid & Int32(31)
        warps_per_cta = Int32(self.cta_threads // 32)
        hidden = Int32(self.hidden_size)
        hidden_i64 = Int64(self.hidden_size)
        nblk = Int32(self.hidden_size // 128)
        blocks_per_unit = (
            1
            if self.top_k <= 32
            else (2 if (self.hidden_size // 128) % 2 == 0 else _ROTATION_BLOCKS_PER_UNIT)
        )
        groups = (nblk + Int32(blocks_per_unit - 1)) // Int32(blocks_per_unit)
        unit = cta * warps_per_cta + (tid >> Int32(5))
        unit_stride = grid_x * warps_per_cta
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        x_base = get_ptr_as_int64(x_input, Int64(0))
        gsuh_base = get_ptr_as_int64(gate_suh, Int64(0))
        usuh_base = get_ptr_as_int64(up_suh, Int64(0))
        ag_base = get_ptr_as_int64(a_gate, Int64(0))
        au_base = get_ptr_as_int64(a_up, Int64(0))
        topk_i32 = Int32(self.top_k)
        topk_i64 = Int64(self.top_k)
        while unit < active_m * groups:
            token = unit // groups
            first_blk = (unit - token * groups) * Int32(blocks_per_unit)
            last_blk = first_blk + Int32(blocks_per_unit)
            if last_blk > nblk:
                last_blk = nblk
            if cutlass.const_expr(self.top_k <= 32):
                my_expert = Int32(-1)
                if lane < topk_i32:
                    global_expert = raw_topk_ids[token * topk_i32 + lane].to(Int32)
                    if global_expert >= Int32(0) and global_expert < route_num_experts:
                        route_expert = global_to_combined[global_expert].to(Int32)
                        if route_expert >= Int32(0) and route_expert < total_experts:
                            my_expert = route_expert
                blk = first_blk
                tok_base_i64 = Int64(token) * topk_i64
                tok_x_base_i64 = Int64(token) * hidden_i64
                ex0 = cute.arch.shuffle_sync(my_expert, Int32(0))
                while blk < last_blk:
                    col = blk * Int32(128) + lane * Int32(4)
                    col_i64 = Int64(col)
                    xw0, xw1 = ld_global_nc_v2_u32(
                        x_base + (tok_x_base_i64 + col_i64) * Int64(2)
                    )
                    ok_cur = (ex0 >= Int32(0)).to(Int32)
                    safe_ex0 = cutlass.select_(ok_cur != Int32(0), ex0, Int32(0))
                    s0_off = (Int64(safe_ex0) * hidden_i64 + col_i64) * Int64(2)
                    if cutlass.const_expr(self.driver.activation_is_gated):
                        cur_gw0, cur_gw1 = _ld_global_nc_v2_u32_pred(gsuh_base + s0_off, ok_cur)
                        cur_uw0, cur_uw1 = _ld_global_nc_v2_u32_pred(usuh_base + s0_off, ok_cur)
                        xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                        xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                        j = Int32(0)
                        while j < topk_i32:
                            next_j = j + Int32(1)
                            ok_nxt = Int32(0)
                            nxt_gw0 = Uint32(0)
                            nxt_gw1 = Uint32(0)
                            nxt_uw0 = Uint32(0)
                            nxt_uw1 = Uint32(0)
                            if next_j < topk_i32:
                                ex_nxt = cute.arch.shuffle_sync(my_expert, next_j)
                                ok_nxt = (ex_nxt >= Int32(0)).to(Int32)
                                safe_nxt = cutlass.select_(ok_nxt != Int32(0), ex_nxt, Int32(0))
                                sn_off = (Int64(safe_nxt) * hidden_i64 + col_i64) * Int64(2)
                                nxt_gw0, nxt_gw1 = _ld_global_nc_v2_u32_pred(
                                    gsuh_base + sn_off, ok_nxt
                                )
                                nxt_uw0, nxt_uw1 = _ld_global_nc_v2_u32_pred(
                                    usuh_base + sn_off, ok_nxt
                                )
                            if ok_cur != Int32(0):
                                gv0, gv1 = f16x2_to_f32x2(half2_mul(xh0, cur_gw0))
                                gv2, gv3 = f16x2_to_f32x2(half2_mul(xh1, cur_gw1))
                                uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, cur_uw0))
                                uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, cur_uw1))
                                gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                    self.driver._had128_quad_pair_branchless(
                                        gv0,
                                        gv1,
                                        gv2,
                                        gv3,
                                        uv0,
                                        uv1,
                                        uv2,
                                        uv3,
                                        sg0,
                                        sg1,
                                        sg2,
                                        sg3,
                                        sg4,
                                    )
                                )
                                out_byte_off = (
                                    (tok_base_i64 + Int64(j)) * hidden_i64 + col_i64
                                ) * Int64(2)
                                gp0 = pack_f32x2_to_f16x2(gh0, gh1)
                                gp1 = pack_f32x2_to_f16x2(gh2, gh3)
                                up0 = pack_f32x2_to_f16x2(uh0, uh1)
                                up1 = pack_f32x2_to_f16x2(uh2, uh3)
                                if cutlass.const_expr(self.driver.trellis_codebook == FITQ):
                                    gp0, gp1 = fitq2_a16_permute_quad_f16x2(gp0, gp1, lane)
                                    up0, up1 = fitq2_a16_permute_quad_f16x2(up0, up1, lane)
                                st_global_v2_u32(ag_base + out_byte_off, gp0, gp1)
                                st_global_v2_u32(au_base + out_byte_off, up0, up1)
                            ok_cur = ok_nxt
                            cur_gw0 = nxt_gw0
                            cur_gw1 = nxt_gw1
                            cur_uw0 = nxt_uw0
                            cur_uw1 = nxt_uw1
                            j = next_j
                    else:
                        cur_uw0, cur_uw1 = _ld_global_nc_v2_u32_pred(usuh_base + s0_off, ok_cur)
                        xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                        xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                        j = Int32(0)
                        while j < topk_i32:
                            next_j = j + Int32(1)
                            ok_nxt = Int32(0)
                            nxt_uw0 = Uint32(0)
                            nxt_uw1 = Uint32(0)
                            if next_j < topk_i32:
                                ex_nxt = cute.arch.shuffle_sync(my_expert, next_j)
                                ok_nxt = (ex_nxt >= Int32(0)).to(Int32)
                                safe_nxt = cutlass.select_(ok_nxt != Int32(0), ex_nxt, Int32(0))
                                sn_off = (Int64(safe_nxt) * hidden_i64 + col_i64) * Int64(2)
                                nxt_uw0, nxt_uw1 = _ld_global_nc_v2_u32_pred(
                                    usuh_base + sn_off, ok_nxt
                                )
                            if ok_cur != Int32(0):
                                uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, cur_uw0))
                                uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, cur_uw1))
                                uh0, uh1, uh2, uh3 = self.driver._had128_quad_branchless(
                                    uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                                )
                                out_byte_off = (
                                    (tok_base_i64 + Int64(j)) * hidden_i64 + col_i64
                                ) * Int64(2)
                                up0 = pack_f32x2_to_f16x2(uh0, uh1)
                                up1 = pack_f32x2_to_f16x2(uh2, uh3)
                                if cutlass.const_expr(self.driver.trellis_codebook == FITQ):
                                    up0, up1 = fitq2_a16_permute_quad_f16x2(up0, up1, lane)
                                st_global_v2_u32(au_base + out_byte_off, up0, up1)
                            ok_cur = ok_nxt
                            cur_uw0 = nxt_uw0
                            cur_uw1 = nxt_uw1
                            j = next_j
                    blk += Int32(1)
            else:
                experts = []
                for j in cutlass.range_constexpr(self.top_k):
                    global_expert = raw_topk_ids[token * Int32(self.top_k) + Int32(j)].to(Int32)
                    route_expert = Int32(-1)
                    if global_expert >= Int32(0) and global_expert < route_num_experts:
                        route_expert = global_to_combined[global_expert].to(Int32)
                    if route_expert >= total_experts:
                        route_expert = Int32(-1)
                    experts.append(route_expert)
                blk = first_blk
                while blk < last_blk:
                    col = blk * Int32(128) + lane * Int32(4)
                    xw0, xw1 = ld_global_nc_v2_u32(get_ptr_as_int64(x_input, token * hidden + col))
                    x0, x1 = bfloat2_to_float2_scaled(xw0, cutlass.Float32(1.0))
                    x2, x3 = bfloat2_to_float2_scaled(xw1, cutlass.Float32(1.0))
                    x0, x1 = half2_to_float2_scaled(pack_f32x2_to_f16x2(x0, x1), cutlass.Float32(1.0))
                    x2, x3 = half2_to_float2_scaled(pack_f32x2_to_f16x2(x2, x3), cutlass.Float32(1.0))
                    for j in cutlass.range_constexpr(self.top_k):
                        expert_j = experts[j]
                        if expert_j >= Int32(0):
                            if cutlass.const_expr(self.driver.activation_is_gated):
                                s_off = expert_j * hidden + col
                                out_off = (token * Int32(self.top_k) + Int32(j)) * hidden + col
                                for proj in cutlass.range_constexpr(2):
                                    suh = gate_suh
                                    out = a_gate
                                    if cutlass.const_expr(proj == 1):
                                        suh = up_suh
                                        out = a_up
                                    sw0, sw1 = ld_global_nc_v2_u32(get_ptr_as_int64(suh, s_off))
                                    s0, s1 = half2_to_float2_scaled(sw0, cutlass.Float32(1.0))
                                    s2, s3 = half2_to_float2_scaled(sw1, cutlass.Float32(1.0))
                                    v0, v1 = half2_to_float2_scaled(
                                        pack_f32x2_to_f16x2(x0 * s0, x1 * s1), cutlass.Float32(1.0)
                                    )
                                    v2, v3 = half2_to_float2_scaled(
                                        pack_f32x2_to_f16x2(x2 * s2, x3 * s3), cutlass.Float32(1.0)
                                    )
                                    h0, h1, h2, h3 = self.driver._had128_quad(v0, v1, v2, v3, lane)
                                    p0 = pack_f32x2_to_f16x2(h0, h1)
                                    p1 = pack_f32x2_to_f16x2(h2, h3)
                                    if cutlass.const_expr(self.driver.trellis_codebook == FITQ):
                                        p0, p1 = fitq2_a16_permute_quad_f16x2(p0, p1, lane)
                                    st_global_v2_u32(get_ptr_as_int64(out, out_off), p0, p1)
                            else:
                                self._rotate_ungated_up_quad(
                                    x0, x1, x2, x3, up_suh, a_up, expert_j, token, Int32(j), col, lane
                                )
                    blk += Int32(1)
            unit += unit_stride

    @cute.kernel
    def kernel(
        self,
        rotation_input: cute.Tensor,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        t0_w13: cute.Tensor,
        t0_w2: cute.Tensor,
        t0_w13_scales: cute.Tensor,
        t0_w2_scales: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t0_w2_global: cute.Tensor,
        t1_w13: cute.Tensor,
        t1_w2: cute.Tensor,
        t1_w13_scales: cute.Tensor,
        t1_w2_scales: cute.Tensor,
        t1_w13_global: cute.Tensor,
        t1_w2_global: cute.Tensor,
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
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x_raw, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid_x = Int32(grid_x_raw)

        if cutlass.const_expr(self.driver.direct_topk_routes):
            map_index = cta * Int32(self.cta_threads) + tid
            map_stride = grid_x * Int32(self.cta_threads)
            live_routes = active_m * Int32(self.top_k)
            while map_index < live_routes:
                global_expert = raw_topk_ids[map_index].to(Int32)
                combined_expert = Int32(-1)
                if (
                    global_expert >= Int32(0)
                    and global_expert < route_num_experts
                ):
                    combined_expert = global_to_combined[global_expert].to(Int32)
                packed_route_indices[map_index] = combined_expert
                map_index += map_stride
            self.driver._grid_barrier(workspace, tid, grid_x)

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
            phase_lut_addr = Int64(
                smem_base + Int32(self.driver.sqg_xor_cheb_t12_smem_off)
            )
        fc1_a = rotation_gate
        fc1_a_alt = rotation_up
        if cutlass.const_expr(self.driver.fused_input_rotation):
            # FC1 stages the BF16 token rows and rotates them itself.
            fc1_a = rotation_input
            fc1_a_alt = rotation_input
            self._fused_suh = (gate_suh, up_suh)
        fc1_emit = partial(
            self._emit_tier_tile,
            True,
            fc1_a,
            fc1_a_alt,
            t0_w13,
            t0_w13_scales,
            t0_w13_global,
            t1_w13,
            t1_w13_scales,
            t1_w13_global,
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
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
        )
        fc2_emit = partial(
            self._emit_tier_tile,
            False,
            activated,
            activated,
            t0_w2,
            t0_w2_scales,
            t0_w2_global,
            t1_w2,
            t1_w2_scales,
            t1_w2_global,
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
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
        )
        # L2 weight schedule hooks (None unless the decode schedule asks).
        fc1_prefetch = None
        fc2_prefetch = None
        if cutlass.const_expr(self.driver.fc1.l2_prefetch_k_tiles > 0):
            fc1_prefetch = partial(
                self._prefetch_tier_tile,
                True,
                t0_w13,
                t1_w13,
                packed_route_indices,
                block_expert_ids,
                descriptor_map,
                tid,
                tier0_num_experts,
                tier1_num_experts,
                tier0_fc2_experts,
                tier1_fc2_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
            )
        if cutlass.const_expr(self.driver.fc2.l2_prefetch_k_tiles > 0):
            fc2_prefetch = partial(
                self._prefetch_tier_tile,
                False,
                t0_w2,
                t1_w2,
                packed_route_indices,
                block_expert_ids,
                descriptor_map,
                tid,
                tier0_num_experts,
                tier1_num_experts,
                tier0_fc2_experts,
                tier1_fc2_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
            )
        total_experts = tier0_num_experts + tier1_num_experts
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
        self.driver._moe_body(
            rotation_gate,
            rotation_up,
            rotation_input,
            t0_w13,
            t0_w2,
            fc1,
            activated,
            fc2,
            t0_w13_scales,
            t0_w2_scales,
            t0_w13_global,
            t0_w2_global,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            t0_w13_global,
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


class W4A16MixedTrellis3Kernel(W4A16MixedTrellisKernel):
    """One cooperative grid over three native Trellis bitrates.

    The fixed three-tier ABI keeps K3/K4 execution unchanged and adds K5 only
    for projection-mixed layers whose descriptor map names a third tier.
    """

    # The three-tier ABI has an independent persistent compile namespace.
    ABI_VERSION = 7

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        tier2: W4A16FusedMoeKernel,
        descriptor_bits: int = 9,
    ):
        kernels = (driver, tier0, tier1, tier2)
        for name, moe in zip(
            ("driver", "tier0", "tier1", "tier2"), kernels, strict=True
        ):
            if not moe.full_rotation or not moe.intermediate_rotation:
                raise ValueError(f"mixed Trellis {name} requires full rotation")
            if moe.direct_topk_routes or moe.tc_decode_fused_sum:
                raise ValueError(f"mixed Trellis {name} requires route packing")
            if moe.weight_layout != "trellis_t256":
                raise ValueError(f"mixed Trellis {name} requires native t256 weights")
            if moe.element_dtype != "fp16":
                raise ValueError(f"mixed Trellis {name} requires fp16 GEMM operands")
            if getattr(moe, "tile_order", FITQ2_TILE_ORDER_INPUT_MAJOR) != FITQ2_TILE_ORDER_INPUT_MAJOR:
                raise ValueError(
                    f"three-tier mixed Trellis does not support tile_order={moe.tile_order!r}"
                )
        for attr in (
            "size_m",
            "hidden_size",
            "intermediate_size",
            "fc1_cols",
            "top_k",
            "moe_block_size",
            "activation",
            "rotation_input_dtype",
            "broadcast_suh",
            "trellis_codebook",
            "cta_threads",
            "sms",
        ):
            values = tuple(getattr(moe, attr) for moe in kernels)
            if values[1:] != values[:-1]:
                raise ValueError(f"mixed Trellis kernels disagree on {attr}: {values}")
        for phase in ("fc1", "fc2"):
            gemms = tuple(getattr(moe, phase) for moe in kernels)
            geometry = tuple(
                (
                    gemm.n_tiles,
                    gemm.k_tiles,
                    gemm.tile_n,
                    gemm.tile_k,
                    gemm.cta_threads,
                    gemm.moe_block_size,
                    gemm.schedule_route_block_factor,
                )
                for gemm in gemms
            )
            if geometry[1:] != geometry[:-1]:
                raise ValueError(
                    f"mixed Trellis kernels disagree on {phase} geometry: {geometry}"
                )
        fc2_factor = int(driver.fc2.schedule_route_block_factor)
        expected_factor = int(driver.moe_block_size // driver.fc2.moe_block_size)
        if fc2_factor < 1 or expected_factor % fc2_factor != 0:
            raise ValueError(
                "mixed Trellis FC2 schedule factor must divide one packed "
                f"route block: factor={fc2_factor}, maximum={expected_factor}"
            )
        tiers = (tier0, tier1, tier2)
        self.descriptor_bits = descriptor_bits
        if descriptor_bits not in (9, 10):
            raise ValueError("descriptor width must be 9 or 10 bits")
        if any(tier.num_experts > (1 << descriptor_bits) for tier in tiers):
            raise ValueError("tier-local expert ids exceed descriptor width")
        if driver.num_experts != sum(tier.num_experts for tier in tiers):
            raise ValueError("driver expert count must equal the sum of all tiers")
        self.driver = driver
        self.tier0 = tier0
        self.tier1 = tier1
        self.tier2 = tier2
        self.size_m = driver.size_m
        self.hidden_size = driver.hidden_size
        self.intermediate_size = driver.intermediate_size
        self.top_k = driver.top_k
        self.cta_threads = driver.cta_threads
        self.blocks_per_sm = min(tier.blocks_per_sm for tier in kernels)
        self.shared_words = max(tier.shared_words for tier in kernels)
        self.sqg_xor_cheb_t12_smem_off = max(
            tier.sqg_xor_cheb_t12_smem_off for tier in kernels
        )

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            "w4a16_mixed_trellis3",
            self.ABI_VERSION,
            self.driver.__cache_key__,
            self.tier0.__cache_key__,
            self.tier1.__cache_key__,
            self.tier2.__cache_key__,
            self.blocks_per_sm,
            self.shared_words,
        ) + (() if self.descriptor_bits == 9 else ("descriptor_bits", self.descriptor_bits))

    @cute.jit
    def _emit_tier_tile3(
        self,
        is_fc1: cutlass.Constexpr,
        a_flat: cute.Tensor,
        a_alt_flat: cute.Tensor,
        t0_b_flat: cute.Tensor,
        t0_scales_flat: cute.Tensor,
        t0_global_scale: cute.Tensor,
        t1_b_flat: cute.Tensor,
        t1_scales_flat: cute.Tensor,
        t1_global_scale: cute.Tensor,
        t2_b_flat: cute.Tensor,
        t2_scales_flat: cute.Tensor,
        t2_global_scale: cute.Tensor,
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
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier2_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        tier2_fc2_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier2_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        tier2_up_experts: Int32,
        route_block_idx: Int32,
        output_n_tile: Int32,
        reduce_k_tile: Int32,
        reduce_tile_count: Int32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
    ):
        metadata_block_idx = route_block_idx
        if cutlass.const_expr(not is_fc1):
            metadata_block_idx = route_block_idx // Int32(
                self.driver.moe_block_size
                // (
                    self.driver.fc2.moe_block_size
                    * self.driver.fc2.schedule_route_block_factor
                )
            )
        combined_expert = block_expert_ids[metadata_block_idx].to(Int32)
        total_experts = tier0_num_experts + tier1_num_experts + tier2_num_experts
        descriptor_row = Int32(2)
        if cutlass.const_expr(is_fc1):
            fc1_half_tiles = Int32(self.driver.fc1.n_tiles // 2)
            descriptor_row = Int32(0)
            if output_n_tile >= fc1_half_tiles:
                descriptor_row = Int32(1)
        if combined_expert >= Int32(0) and combined_expert < total_experts:
            descriptor = descriptor_map[
                descriptor_row * total_experts + combined_expert
            ].to(Int32)
            if descriptor >= Int32(0):
                tier = descriptor >> Int32(self.descriptor_bits)
                local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)

                if cutlass.const_expr(is_fc1):
                    t0_in_bounds = local_expert < tier0_gate_experts
                    if output_n_tile >= fc1_half_tiles:
                        t0_in_bounds = local_expert < tier0_up_experts
                else:
                    t0_in_bounds = local_expert < tier0_fc2_experts
                if tier == Int32(0) and t0_in_bounds:
                    if cutlass.const_expr(is_fc1):
                        gemm = self.tier0.fc1
                    else:
                        gemm = self.tier0.fc2
                    self._dispatch_tier_gemm(
                        gemm,
                        a_flat,
                        a_alt_flat,
                        t0_b_flat,
                        c_flat,
                        t0_scales_flat,
                        t0_global_scale,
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

                if cutlass.const_expr(is_fc1):
                    t1_in_bounds = local_expert < tier1_gate_experts
                    if output_n_tile >= fc1_half_tiles:
                        t1_in_bounds = local_expert < tier1_up_experts
                else:
                    t1_in_bounds = local_expert < tier1_fc2_experts
                if tier == Int32(1) and t1_in_bounds:
                    if cutlass.const_expr(is_fc1):
                        gemm = self.tier1.fc1
                    else:
                        gemm = self.tier1.fc2
                    self._dispatch_tier_gemm(
                        gemm,
                        a_flat,
                        a_alt_flat,
                        t1_b_flat,
                        c_flat,
                        t1_scales_flat,
                        t1_global_scale,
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

                if cutlass.const_expr(is_fc1):
                    t2_in_bounds = local_expert < tier2_gate_experts
                    if output_n_tile >= fc1_half_tiles:
                        t2_in_bounds = local_expert < tier2_up_experts
                else:
                    t2_in_bounds = local_expert < tier2_fc2_experts
                if tier == Int32(2) and t2_in_bounds:
                    if cutlass.const_expr(is_fc1):
                        gemm = self.tier2.fc1
                    else:
                        gemm = self.tier2.fc2
                    self._dispatch_tier_gemm(
                        gemm,
                        a_flat,
                        a_alt_flat,
                        t2_b_flat,
                        c_flat,
                        t2_scales_flat,
                        t2_global_scale,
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
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        fc1_scratch: cute.Tensor,
        fc2_scratch: cute.Tensor,
        workspace: cute.Tensor,
        intermediate_rotations_ptr: cute.Pointer,
        gate_suh_ptr: cute.Pointer,
        up_suh_ptr: cute.Pointer,
        trellis_lut_ptr: cute.Pointer,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier2_num_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        tier2_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier2_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier2_up_experts: cutlass.Int32,
    ):
        tier0_experts = cutlass.Int64(tier0_num_experts)
        tier1_experts = cutlass.Int64(tier1_num_experts)
        tier2_experts = cutlass.Int64(tier2_num_experts)
        tier0_fc2 = cutlass.Int64(tier0_fc2_experts)
        tier1_fc2 = cutlass.Int64(tier1_fc2_experts)
        tier2_fc2 = cutlass.Int64(tier2_fc2_experts)
        tier0_gate = cutlass.Int64(tier0_gate_experts)
        tier1_gate = cutlass.Int64(tier1_gate_experts)
        tier2_gate = cutlass.Int64(tier2_gate_experts)
        total_experts = tier0_experts + tier1_experts + tier2_experts

        def weight_tensor(ptr, elements):
            return cute.make_tensor(
                ptr,
                layout=cute.make_layout((elements,), stride=(1,)),
            )

        t0_w13 = weight_tensor(
            t0_w13_ptr,
            tier0_gate
            * cutlass.Int64(self.hidden_size // 16)
            * cutlass.Int64(self.driver.fc1_cols // 16)
            * cutlass.Int64(self.tier0.trellis_tile_u32),
        )
        t0_w2 = weight_tensor(
            t0_w2_ptr,
            tier0_fc2
            * cutlass.Int64(self.intermediate_size // 16)
            * cutlass.Int64(self.hidden_size // 16)
            * cutlass.Int64(self.tier0.trellis_tile_u32),
        )
        t1_w13 = weight_tensor(
            t1_w13_ptr,
            tier1_gate
            * cutlass.Int64(self.hidden_size // 16)
            * cutlass.Int64(self.driver.fc1_cols // 16)
            * cutlass.Int64(self.tier1.trellis_tile_u32),
        )
        t1_w2 = weight_tensor(
            t1_w2_ptr,
            tier1_fc2
            * cutlass.Int64(self.intermediate_size // 16)
            * cutlass.Int64(self.hidden_size // 16)
            * cutlass.Int64(self.tier1.trellis_tile_u32),
        )
        t2_w13 = weight_tensor(
            t2_w13_ptr,
            tier2_gate
            * cutlass.Int64(self.hidden_size // 16)
            * cutlass.Int64(self.driver.fc1_cols // 16)
            * cutlass.Int64(self.tier2.trellis_tile_u32),
        )
        t2_w2 = weight_tensor(
            t2_w2_ptr,
            tier2_fc2
            * cutlass.Int64(self.intermediate_size // 16)
            * cutlass.Int64(self.hidden_size // 16)
            * cutlass.Int64(self.tier2.trellis_tile_u32),
        )

        t0_w13_scales = weight_tensor(
            t0_w13_scales_ptr,
            tier0_experts
            * cutlass.Int64(self.tier0.fc1.scale_k_groups)
            * cutlass.Int64(self.tier0.fc1.scale_size_n // 4),
        )
        t0_w2_scales = weight_tensor(
            t0_w2_scales_ptr,
            tier0_experts
            * cutlass.Int64(self.tier0.fc2.scale_k_groups)
            * cutlass.Int64(self.tier0.fc2.scale_size_n // 4),
        )
        t1_w13_scales = weight_tensor(
            t1_w13_scales_ptr,
            tier1_experts
            * cutlass.Int64(self.tier1.fc1.scale_k_groups)
            * cutlass.Int64(self.tier1.fc1.scale_size_n // 4),
        )
        t1_w2_scales = weight_tensor(
            t1_w2_scales_ptr,
            tier1_experts
            * cutlass.Int64(self.tier1.fc2.scale_k_groups)
            * cutlass.Int64(self.tier1.fc2.scale_size_n // 4),
        )
        t2_w13_scales = weight_tensor(
            t2_w13_scales_ptr,
            tier2_experts
            * cutlass.Int64(self.tier2.fc1.scale_k_groups)
            * cutlass.Int64(self.tier2.fc1.scale_size_n // 4),
        )
        t2_w2_scales = weight_tensor(
            t2_w2_scales_ptr,
            tier2_experts
            * cutlass.Int64(self.tier2.fc2.scale_k_groups)
            * cutlass.Int64(self.tier2.fc2.scale_size_n // 4),
        )
        t0_w13_global = weight_tensor(t0_w13_global_ptr, tier0_experts)
        t0_w2_global = weight_tensor(t0_w2_global_ptr, tier0_fc2)
        t1_w13_global = weight_tensor(t1_w13_global_ptr, tier1_experts)
        t1_w2_global = weight_tensor(t1_w2_global_ptr, tier1_fc2)
        t2_w13_global = weight_tensor(t2_w13_global_ptr, tier2_experts)
        t2_w2_global = weight_tensor(t2_w2_global_ptr, tier2_fc2)
        descriptor_map = weight_tensor(
            descriptor_map_ptr, cutlass.Int64(3) * total_experts
        )
        intermediate_rotations = weight_tensor(
            intermediate_rotations_ptr,
            total_experts * cutlass.Int64(3 * self.intermediate_size),
        )
        suh_rows = total_experts
        if cutlass.const_expr(self.driver.broadcast_suh):
            suh_rows = cutlass.Int64(1)
        gate_suh = weight_tensor(
            gate_suh_ptr, suh_rows * cutlass.Int64(self.hidden_size)
        )
        up_suh = weight_tensor(up_suh_ptr, suh_rows * cutlass.Int64(self.hidden_size))
        trellis_lut = weight_tensor(
            trellis_lut_ptr, Int64(_SQG_XOR_CHEB_T12_LUT_ENTRIES)
        )
        trellis_lut_addr = get_ptr_as_int64(trellis_lut, Int32(0))
        rotation_input = weight_tensor(
            rotation_input_ptr,
            active_m.to(cutlass.Int64) * cutlass.Int64(self.hidden_size),
        )
        topk_weights = weight_tensor(
            topk_weights_ptr,
            active_m.to(cutlass.Int64) * cutlass.Int64(self.top_k),
        )
        self.kernel3(
            rotation_input,
            rotation_gate,
            rotation_up,
            t0_w13,
            t0_w2,
            t0_w13_scales,
            t0_w2_scales,
            t0_w13_global,
            t0_w2_global,
            t1_w13,
            t1_w2,
            t1_w13_scales,
            t1_w2_scales,
            t1_w13_global,
            t1_w2_global,
            t2_w13,
            t2_w2,
            t2_w13_scales,
            t2_w2_scales,
            t2_w13_global,
            t2_w2_global,
            fc1,
            activated,
            fc2,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            topk_weights,
            fc1_scratch,
            fc2_scratch,
            workspace,
            intermediate_rotations,
            gate_suh,
            up_suh,
            trellis_lut_addr,
            tier0_num_experts,
            tier1_num_experts,
            tier2_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            tier2_fc2_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier2_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            tier2_up_experts,
            active_m,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.cta_threads, 1, 1],
            min_blocks_per_mp=self.blocks_per_sm,
            cooperative=True,
            stream=stream,
        )

    @cute.kernel
    def kernel3(
        self,
        rotation_input: cute.Tensor,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        t0_w13: cute.Tensor,
        t0_w2: cute.Tensor,
        t0_w13_scales: cute.Tensor,
        t0_w2_scales: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t0_w2_global: cute.Tensor,
        t1_w13: cute.Tensor,
        t1_w2: cute.Tensor,
        t1_w13_scales: cute.Tensor,
        t1_w2_scales: cute.Tensor,
        t1_w13_global: cute.Tensor,
        t1_w2_global: cute.Tensor,
        t2_w13: cute.Tensor,
        t2_w2: cute.Tensor,
        t2_w13_scales: cute.Tensor,
        t2_w2_scales: cute.Tensor,
        t2_w13_global: cute.Tensor,
        t2_w2_global: cute.Tensor,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        topk_weights: cute.Tensor,
        fc1_scratch: cute.Tensor,
        fc2_scratch: cute.Tensor,
        workspace: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        trellis_lut_addr: Int64,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier2_num_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        tier2_fc2_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier2_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier2_up_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x_raw, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid_x = Int32(grid_x_raw)
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        phase_lut_addr = trellis_lut_addr
        if cutlass.const_expr(self.driver.sqg_xor_cheb_t12_smem):
            self.driver._sqg_smem_copy(
                trellis_lut_addr,
                smem_base + Int32(self.sqg_xor_cheb_t12_smem_off),
                _SQG_XOR_CHEB_T12_SMEM_REGION_BYTES,
                tid,
            )
            cute.arch.sync_threads()
            phase_lut_addr = Int64(smem_base + Int32(self.sqg_xor_cheb_t12_smem_off))
        common = (
            packed_route_indices,
            block_expert_ids,
            descriptor_map,
            topk_weights,
        )
        counts = (
            tier0_num_experts,
            tier1_num_experts,
            tier2_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            tier2_fc2_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier2_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            tier2_up_experts,
        )
        fc1_emit = partial(
            self._emit_tier_tile3,
            True,
            rotation_gate,
            rotation_up,
            t0_w13,
            t0_w13_scales,
            t0_w13_global,
            t1_w13,
            t1_w13_scales,
            t1_w13_global,
            t2_w13,
            t2_w13_scales,
            t2_w13_global,
            fc1,
            *common,
            fc1_scratch,
            workspace,
            phase_lut_addr,
            smem_base,
            tid,
            active_m,
            *counts,
        )
        fc2_emit = partial(
            self._emit_tier_tile3,
            False,
            activated,
            activated,
            t0_w2,
            t0_w2_scales,
            t0_w2_global,
            t1_w2,
            t1_w2_scales,
            t1_w2_global,
            t2_w2,
            t2_w2_scales,
            t2_w2_global,
            fc2,
            *common,
            fc2_scratch,
            workspace,
            phase_lut_addr,
            smem_base,
            tid,
            active_m * Int32(self.top_k),
            *counts,
        )
        total_experts = tier0_num_experts + tier1_num_experts + tier2_num_experts
        self.driver._moe_body(
            rotation_gate,
            rotation_up,
            rotation_input,
            t0_w13,
            t0_w2,
            fc1,
            activated,
            fc2,
            t0_w13_scales,
            t0_w2_scales,
            t0_w13_global,
            t0_w2_global,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            t0_w13_global,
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
            input_rotated=False,
            fc1_prefetch_tile=None,
            fc2_prefetch_tile=None,
        )


_CACHE: dict[tuple[object, ...], MixedTrellisCompileResult] = {}
_CACHE3: dict[tuple[object, ...], MixedTrellis3CompileResult] = {}


def _mixed_route_num_experts(
    expert_map: torch.Tensor,
    expected_route_num_experts: int,
) -> int:
    route_num_experts = int(expert_map.numel())
    if route_num_experts != int(expected_route_num_experts):
        raise ValueError(
            "mixed Trellis route map must match the compiled route namespace: "
            f"map={route_num_experts}, compiled={int(expected_route_num_experts)}"
        )
    return route_num_experts


def warmup_mixed_trellis_route_pack(
    launch: MixedTrellisCompileResult,
    buffers: MixedTrellisBuffers,
    *,
    expert_map: torch.Tensor,
) -> int:
    """Materialize every route-pack specialization reachable by ``launch``.

    Route packing buckets token capacity to powers of two. A profile pass at
    the maximum batch therefore does not cover smaller decode, speculative,
    or final-prefill-chunk buckets. Load those CUDA modules eagerly while the
    serving framework is still profiling persistent memory, so KV sizing sees
    their real driver footprint instead of discovering it under live traffic.
    """
    device = buffers.packed_route_indices.device
    if device.type != "cuda":
        raise RuntimeError("mixed Trellis route-pack warmup requires CUDA buffers")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("mixed Trellis route-pack warmup cannot run during capture")

    route_num_experts = _mixed_route_num_experts(
        expert_map, int(launch.topk_sum.route_num_experts)
    )
    # Launch every bucket on every call; never memoize "already warmed" in the
    # process. A preparation session evicts the Triton programs its plans do
    # not retain, and the specialization also depends on these buffers'
    # capacities, so a process-wide memo can vouch for a program that is no
    # longer resident. Each launch is a cache hit when the program is loaded.
    warmed = 0
    with torch.cuda.device(device):
        for token_count in route_pack_warmup_token_counts(launch.size_m):
            dummy_topk_ids = torch.zeros(
                (token_count, launch.top_k),
                dtype=launch.route_ids_dtype,
                device=device,
            )
            pack_topk_routes_by_expert(
                dummy_topk_ids,
                launch.moe_block_size,
                route_num_experts,
                expert_map=expert_map,
                packed_route_indices=buffers.packed_route_indices,
                block_expert_ids=buffers.block_expert_ids,
                packed_route_count=buffers.packed_route_count,
                expert_offsets=buffers.expert_offsets,
                expert_counts=buffers.expert_counts,
            )
            warmed += 1
        torch.cuda.current_stream(device).synchronize()
    return warmed


def _select_mixed_fc2_kernel(
    build_kernel,
    *,
    moe_block_size: int,
    max_shared_mem: int,
):
    """Prefer native large-M FC2 and fall back only when resources require it."""

    moe_block_size = int(moe_block_size)
    if moe_block_size not in (32, 64):
        return build_kernel(False)
    try:
        native = build_kernel(False)
    except ValueError as exc:
        resource_errors = (
            "missing W4A16 register count",
            "shared-memory footprint exceeds device opt-in limit",
        )
        if not any(marker in str(exc) for marker in resource_errors):
            raise
    else:
        if native.shared_words * 4 <= int(max_shared_mem):
            return native
    return build_kernel(True)


def _apply_mixed_residency(kernel, requested: int | None, max_shared_mem: int) -> None:
    """Apply an offline plan override without changing automatic launch policy.

    The conservative register bound assumes the full 256-register allocation
    quantum per thread. Shared storage includes one driver KiB per block and
    uses the supplied per-block opt-in limit as a conservative SM budget.
    Residency already participates in the kernel's immutable compile key.
    """
    if requested is None:
        return
    if type(requested) is not int or requested not in (1, 2):
        raise ValueError("mixed Trellis residency override must be one or two blocks/SM")
    if requested * kernel.cta_threads > 256:
        raise ValueError("mixed Trellis residency exceeds the conservative register budget")
    if requested * (kernel.shared_words * 4 + 1024) > int(max_shared_mem):
        raise ValueError("mixed Trellis residency exceeds the conservative shared-memory budget")
    kernel.blocks_per_sm = requested


# Widest H128 intermediate the SM121 ungated decode kernel's 13-bit cache
# live-width field holds (mixed_trellis_ergo_k4.ERGO_DECODE_MAX_INTERMEDIATE).
_ERGO_DECODE_MAX_INTERMEDIATE = 8064


@dataclass(frozen=True)
class MixedTrellisDecodeSchedule:
    """When, and with which L2 policy, the cooperative kernel fetches weight
    words. Every option is a memory schedule of the same loads, products and
    sums, so a schedule never changes a bit of the output:

    - ``l2=2``: weight words are staged with an L2 evict-first policy, so the
      one-pass weight stream gives way to the activation rows, the phase
      buffers and the prefetched tile starts that are read again;
    - ``pf1=N`` / ``pf2=N``: before each FC1 / FC2 whole tile runs, the CTA
      prefetches the first N weight K tiles (and route indices) of its next
      tile into L2, so that tile's pipeline does not start with a DRAM round
      trip;
    - ``pdl=2``: each GEMM's first tile is prefetched before the grid barrier
      that precedes it (FC1's during the input rotation, FC2's while a CTA
      waits for the slowest FC1 tile and runs the activation), the memory
      analogue of starting the down kernel while gate/up ends.
    """

    l2_evict_first_b: bool = False
    fc1_prefetch_k_tiles: int = 0
    fc2_prefetch_k_tiles: int = 0
    phase_prefetch: bool = False

    def canonical(self) -> str:
        return (
            f"l2={2 if self.l2_evict_first_b else 1},pf1={self.fc1_prefetch_k_tiles},"
            f"pf2={self.fc2_prefetch_k_tiles},pdl={2 if self.phase_prefetch else 1}"
        )

    def kernel_options(self) -> dict[str, object]:
        return {
            "l2_evict_first_b": self.l2_evict_first_b,
            "fc1_l2_prefetch_k_tiles": self.fc1_prefetch_k_tiles,
            "fc2_l2_prefetch_k_tiles": self.fc2_prefetch_k_tiles,
            "phase_l2_prefetch": self.phase_prefetch,
        }


# Named decode schedules. "gb10" is the DGX Spark (SM121, LPDDR5X) schedule
# for the GLM 5.3 Flash Spark decode packages (FR-G.7(b)): evict-first weight
# words only. Measured on GB10 (one TP4 rank slice, uniform top-8 routes,
# benchmarks/benchmark_glmf_decode_schedule.py), evict-first alone shortened a
# call by 1.6-7.3% at 1-80 rows; the next-tile and phase prefetches lost 4% on
# their own and added nothing to evict-first from 4 rows up, so they stay
# options for other devices and are off here.
DECODE_SCHEDULE_PRESETS = {
    "gb10": "l2=2,pf1=0,pf2=0,pdl=1",
}


def parse_decode_schedule(spec: str | None) -> MixedTrellisDecodeSchedule | None:
    """Parse a preset name or ``key=value`` list (l2, pf1, pf2, pdl); None,
    "" and "default" are the default schedule (no option)."""
    if spec is None or spec in ("", "default"):
        return None
    text = DECODE_SCHEDULE_PRESETS.get(str(spec), str(spec))
    values = {"l2": 1, "pf1": 0, "pf2": 0, "pdl": 1}
    seen = set()
    for item in text.split(","):
        key, sep, value = item.strip().partition("=")
        if not sep or key not in values or key in seen:
            raise ValueError(f"unknown or repeated decode schedule option {item!r} in {spec!r}")
        seen.add(key)
        try:
            values[key] = int(value)
        except ValueError:
            raise ValueError(f"decode schedule option {key} needs an integer: {item!r}") from None
    if values["l2"] not in (1, 2) or values["pdl"] not in (1, 2):
        raise ValueError(f"decode schedule l2 and pdl are 1 or 2: {spec!r}")
    if not 0 <= values["pf1"] <= 64 or not 0 <= values["pf2"] <= 64:
        raise ValueError(f"decode schedule prefetch depths are 0..64 K tiles: {spec!r}")
    if values["pdl"] == 2 and not (values["pf1"] and values["pf2"]):
        raise ValueError(f"decode schedule pdl=2 needs pf1 and pf2: {spec!r}")
    schedule = MixedTrellisDecodeSchedule(
        l2_evict_first_b=values["l2"] == 2,
        fc1_prefetch_k_tiles=values["pf1"],
        fc2_prefetch_k_tiles=values["pf2"],
        phase_prefetch=values["pdl"] == 2,
    )
    return None if schedule == MixedTrellisDecodeSchedule() else schedule


def effective_decode_schedule(driver: W4A16FusedMoeKernel) -> str | None:
    """The canonical decode schedule a kernel built from ``driver`` runs: each
    GEMM bounds a prefetch depth by its own K tiles (``W4A16GemmKernel``), so
    requests that differ only past that bound build one program, share one
    cache entry and report one schedule (None: the default schedule)."""
    schedule = MixedTrellisDecodeSchedule(
        l2_evict_first_b=bool(driver.fc1.l2_evict_first_b),
        fc1_prefetch_k_tiles=int(driver.fc1.l2_prefetch_k_tiles),
        fc2_prefetch_k_tiles=int(driver.fc2.l2_prefetch_k_tiles),
        phase_prefetch=bool(driver.phase_l2_prefetch),
    )
    return None if schedule == MixedTrellisDecodeSchedule() else schedule.canonical()


def compile_mixed_trellis(
    *,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    tier0_num_experts: int | None = None,
    tier1_num_experts: int | None = None,
    top_k: int,
    max_m_blocks: int,
    sms: int,
    max_shared_mem: int,
    force_tile_config: tuple[int, int, int, int],
    tier0_bits: int = 3,
    tier1_bits: int = 4,
    trellis_codebook: str | int = MCG,
    fitq_srow_bytes: int = 2,
    tile_order: str | None = None,
    fitq_n64_major: bool | None = None,
    swiglu_limit: float | None = None,
    activation: str = "silu",
    moe_block_size: int | None = None,
    rotation_input_dtype: str = "bf16",
    full_rotation_output_dtype: str = "fp32",
    fc2_dtype: str = "fp16",
    route_ids_dtype: torch.dtype = torch.int32,
    direct_topk_routes: bool = False,
    broadcast_suh: bool = False,
    broadcast_svh: bool = False,
    route_num_experts: int | None = None,
    force_blocks_per_sm: int | None = None,
    paired_boundary: str | None = None,
    compact_weights: bool = False,
    token_major_rotation: bool = False,
    fused_input_rotation: bool = False,
    warp_specialized: bool = False,
    input_format: str = "bf16",
    ws_input_stages: int | None = None,
    ws_dynamic_tiles: bool = False,
    activations: str = "a16",
    decode_schedule: str | None = None,
    workspace_sms: int | None = None,
    ws_prerotate: bool | None = None,
    a8_schedule: str | None = None,
    ws_accum_bits: int | None = None,
    ws_shared_fc1_rotation: bool = False,
    row_addresses: bool = False,
    _kimi_tp6_override: bool | None = None,
    _k4_decode_override: bool | None = None,
    _mul1_routed_decode_override: bool | None = None,
    _sm121_mul1_routed_decode_override: bool | None = None,
    ling_fixed64: bool = False,
    live_rows: bool = False,
    a8_decode: bool = False,
    tier_bits: Sequence[int] | None = None,
) -> MixedTrellisCompileResult:
    if tier_bits is not None:
        # FITQ 2.0 slot ABI (#1053): one class binary for layers of 1..4 runtime codes (fitq2_slots). No tier
        # counts: the descriptor and rotation stride is route_num_experts = E.
        if (int(tier0_bits), int(tier1_bits)) != (3, 4) or tier0_num_experts is not None \
                or tier1_num_experts is not None:
            raise ValueError("tier_bits replaces tier0_bits/tier1_bits and the tier counts (slot ABI)")
        if route_num_experts is None:
            raise ValueError("the slot ABI needs route_num_experts (E)")
        from .fitq2_slots import compile_fitq2_slots

        return compile_fitq2_slots(
            size_m=size_m, hidden_size=hidden_size, intermediate_size=intermediate_size, top_k=top_k,
            route_num_experts=route_num_experts, max_m_blocks=max_m_blocks, sms=sms, max_shared_mem=max_shared_mem,
            force_tile_config=force_tile_config, tier_bits=tier_bits, trellis_codebook=trellis_codebook,
            fitq_srow_bytes=fitq_srow_bytes, tile_order=tile_order, fitq_n64_major=fitq_n64_major,
            swiglu_limit=swiglu_limit, activation=activation, moe_block_size=moe_block_size,
            rotation_input_dtype=rotation_input_dtype, full_rotation_output_dtype=full_rotation_output_dtype,
            route_ids_dtype=route_ids_dtype, workspace_sms=workspace_sms, activations=activations,
            a8_decode=a8_decode, live_rows=live_rows, warp_specialized=warp_specialized,
            direct_topk_routes=direct_topk_routes, broadcast_suh=broadcast_suh, broadcast_svh=broadcast_svh,
            paired_boundary=paired_boundary, compact_weights=compact_weights,
            token_major_rotation=token_major_rotation, fused_input_rotation=fused_input_rotation,
            input_format=input_format, fc2_dtype=fc2_dtype, decode_schedule=decode_schedule,
            a8_schedule=a8_schedule, ws_accum_bits=ws_accum_bits, ws_shared_fc1_rotation=ws_shared_fc1_rotation,
            ws_dynamic_tiles=ws_dynamic_tiles, ws_input_stages=ws_input_stages, ws_prerotate=ws_prerotate,
            row_addresses=row_addresses, ling_fixed64=ling_fixed64, force_blocks_per_sm=force_blocks_per_sm,
            _kimi_tp6_override=_kimi_tp6_override, _k4_decode_override=_k4_decode_override,
            _mul1_routed_decode_override=_mul1_routed_decode_override,
            _sm121_mul1_routed_decode_override=_sm121_mul1_routed_decode_override,
        )
    if moe_block_size is None:     # left to the slot planner above, whose paths have different defaults
        moe_block_size = 8
    if tier0_num_experts is None or tier1_num_experts is None:
        raise TypeError("compile_mixed_trellis needs tier0_num_experts and tier1_num_experts")
    activation = normalize_moe_activation(activation)
    is_gated = is_gated_moe_activation(activation)
    tile_order = normalize_fitq2_tile_order(tile_order, fitq_n64_major=fitq_n64_major)
    a8_decode = bool(a8_decode)
    if a8_decode:
        # Opt-in routed INT8 decode: refuse everything it does not run, then plan the A16 decode, whose two
        # GEMMs W4A16MixedTrellisFitqA8Decode replaces with INT8 IMMA (build_kernel below).
        from .fitq2_routed_a8_decode import a8r_validate_plan

        a8r_validate_plan(
            size_m=size_m, hidden_size=hidden_size, intermediate_size=intermediate_size,
            moe_block_size=moe_block_size, activation=activation, activations=activations,
            warp_specialized=warp_specialized, trellis_codebook=trellis_codebook, tier_bits=(tier0_bits, tier1_bits),
            options=dict(
                direct_topk_routes=direct_topk_routes, broadcast_suh=broadcast_suh, broadcast_svh=broadcast_svh,
                paired_boundary=paired_boundary, compact_weights=compact_weights,
                token_major_rotation=token_major_rotation, fused_input_rotation=fused_input_rotation,
                input_format=input_format, rotation_input_dtype=rotation_input_dtype, fc2_dtype=fc2_dtype,
                decode_schedule=decode_schedule, a8_schedule=a8_schedule, ws_accum_bits=ws_accum_bits,
                ws_shared_fc1_rotation=ws_shared_fc1_rotation, ws_dynamic_tiles=ws_dynamic_tiles,
                ws_input_stages=ws_input_stages, ws_prerotate=ws_prerotate, row_addresses=row_addresses,
                live_rows=live_rows, ling_fixed64=ling_fixed64, force_blocks_per_sm=force_blocks_per_sm,
                _kimi_tp6_override=_kimi_tp6_override, _k4_decode_override=_k4_decode_override,
                _mul1_routed_decode_override=_mul1_routed_decode_override,
                _sm121_mul1_routed_decode_override=_sm121_mul1_routed_decode_override,
            ))
        activations = "a16"
    fc2_dtype = str(fc2_dtype).strip().lower()
    if fc2_dtype not in ("fp16", "bf16"):
        raise ValueError(f"unsupported mixed Trellis fc2_dtype {fc2_dtype!r}")
    from .v41_mul1_decode import (
        SM121_MUL1_DECODE_SUPPORTED_ACTIVATIONS,
        SM121_MUL1_DECODE_SUPPORTED_BITS,
        _SM121_MUL1_ROUTED_DECODE_OVERRIDE,
    )
    from .v41_mul1_n128_k64 import (
        SM120_MUL1_DECODE_SUPPORTED_ACTIVATIONS,
        SM120_MUL1_DECODE_SUPPORTED_BITS,
        _SM120_MUL1_ROUTED_DECODE_OVERRIDE,
    )

    _sm120_mul1_ovr: bool | None = (
        bool(_mul1_routed_decode_override)
        if _mul1_routed_decode_override is not None
        else _SM120_MUL1_ROUTED_DECODE_OVERRIDE.get()
    )
    _sm121_mul1_ovr: bool | None = (
        bool(_sm121_mul1_routed_decode_override)
        if _sm121_mul1_routed_decode_override is not None
        else _SM121_MUL1_ROUTED_DECODE_OVERRIDE.get()
    )
    if _sm120_mul1_ovr is True and _sm121_mul1_ovr is True:
        raise ValueError(
            "sm120_mul1_routed_decode_override and sm121_mul1_routed_decode_override cannot both be set"
        )
    if not is_gated:
        if activation not in ("relu2", CLAMPED_RELU2):
            raise ValueError(
                f"ungated mixed Trellis supports only activation='relu2' or 'clamped_relu2', got {activation!r}"
            )
        swiglu_limit = normalize_swiglu_limit_for_activation(activation, swiglu_limit)
        if paired_boundary is not None:
            raise ValueError("ungated mixed Trellis does not support paired_boundary")
        if activations != "a16" and normalize_mixed_codebook(trellis_codebook) != FITQ:
            raise ValueError("ungated non-FITQ mixed Trellis requires activations='a16'")
        if activations == "a8" and a8_schedule == "retrofit":
            raise ValueError("ungated FITQ A8 runs on the fused FITQ WS A8 schedule only (no retrofit)")
        if row_addresses:
            raise ValueError("ungated mixed Trellis does not support row_addresses")
        if direct_topk_routes:
            raise ValueError("ungated mixed Trellis does not support direct_topk_routes")
        if broadcast_suh and normalize_mixed_codebook(trellis_codebook) != FITQ:
            raise ValueError("ungated non-FITQ mixed Trellis does not support broadcast_suh")
        if fused_input_rotation:
            raise ValueError("ungated mixed Trellis does not support fused_input_rotation")
        if rotation_input_dtype != "bf16":
            raise ValueError("ungated mixed Trellis requires rotation_input_dtype='bf16'")
        if input_format != "bf16":
            raise ValueError("ungated mixed Trellis requires input_format='bf16'")
        if _kimi_tp6_override:
            raise ValueError("ungated mixed Trellis does not support _kimi_tp6_override")
        if _k4_decode_override:
            raise ValueError("ungated mixed Trellis does not support _k4_decode_override")
        if _sm120_mul1_ovr is True:
            raise ValueError(
                "ungated mixed Trellis does not support _mul1_routed_decode_override"
            )
        if _sm121_mul1_ovr is True:
            raise ValueError(
                "ungated mixed Trellis does not support _sm121_mul1_routed_decode_override"
            )
    if row_addresses and not 0 < int(size_m) <= 8192:
        raise ValueError("row-address WS capacity must be in 1..8192")
    if row_addresses and (not warp_specialized or (
        activations != "a16" and (normalize_mixed_codebook(trellis_codebook) != FITQ or a8_schedule == "retrofit")
    )):
        raise ValueError("row addresses require WS A16 or fused FITQ WS A8")
    if _sm120_mul1_ovr is True and warp_specialized:
        raise ValueError(
            "_mul1_routed_decode_override=True is not supported with warp_specialized=True"
        )
    if _sm121_mul1_ovr is True and warp_specialized:
        raise ValueError(
            "_sm121_mul1_routed_decode_override=True is not supported with warp_specialized=True"
        )
    if activations not in ("a16", "a8"):
        raise ValueError(f"unsupported EXL3 activations {activations!r}")
    if activations == "a8" and not warp_specialized:
        raise ValueError("EXL3 A8 requires the warp-specialized prefill kernel")
    if a8_schedule is not None:
        if a8_schedule not in ("fused", "retrofit"):
            raise ValueError(f"unsupported FITQ A8 schedule {a8_schedule!r}")
        if not (warp_specialized and normalize_mixed_codebook(trellis_codebook) == FITQ and activations == "a8"):
            raise ValueError("a8_schedule requires warp-specialized FITQ A8")
    if ws_accum_bits is not None:
        if int(ws_accum_bits) not in (32, 64):
            raise ValueError(f"unsupported ws_accum_bits {ws_accum_bits!r}")
        if not (warp_specialized and normalize_mixed_codebook(trellis_codebook) == FITQ and activations == "a8"):
            raise ValueError("ws_accum_bits requires warp-specialized FITQ A8")
        if a8_schedule == "retrofit":
            raise ValueError("ws_accum_bits is unsupported with a8_schedule='retrofit'")
    if ws_shared_fc1_rotation and not (
        is_gated
        and warp_specialized
        and normalize_mixed_codebook(trellis_codebook) == FITQ
        and activations == "a8"
        and a8_schedule != "retrofit"
        and broadcast_suh
    ):
        raise ValueError(
            "ws_shared_fc1_rotation requires the gated fused FITQ WS A8 schedule with broadcast_suh=True"
        )
    schedule = parse_decode_schedule(decode_schedule)
    if schedule is not None and (
        warp_specialized or paired_boundary is not None
        or ((compact_weights or direct_topk_routes) and (
            schedule.fc1_prefetch_k_tiles or schedule.fc2_prefetch_k_tiles or schedule.phase_prefetch))
    ):
        raise ValueError(
            "the L2 decode schedule requires cooperative disjoint weights; "
            "compact and direct routes support evict-first only"
        )
    if input_format not in ("bf16", "e4m3_k32"):
        raise ValueError(f"unsupported mixed Trellis input format {input_format!r}")
    if input_format == "e4m3_k32" and (
        not warp_specialized or rotation_input_dtype != "bf16" or int(hidden_size) % 512
    ):
        raise ValueError(
            "E4M3 K32 wire input requires the warp-specialized kernel and "
            "16-byte wire rows (hidden % 512 == 0)"
        )
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("mixed Trellis route IDs must be int32 or int64")
    if int(size_m) * int(top_k) > torch.iinfo(torch.int32).max:
        raise ValueError("mixed Trellis routed-row count must fit in int32")
    fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = (
        int(value) for value in force_tile_config
    )
    _raw_bits = (int(tier0_bits), int(tier1_bits))
    if type(fitq_srow_bytes) is not int or fitq_srow_bytes not in (2, 4):
        raise ValueError("fitq_srow_bytes must be 2 or 4")
    _norm_cb = normalize_mixed_codebook(trellis_codebook)
    if tile_order != FITQ2_TILE_ORDER_INPUT_MAJOR:
        if _norm_cb != FITQ:
            raise ValueError(
                f"tile_order={tile_order!r} requires trellis_codebook='fitq', got {_norm_cb!r}"
            )
        if int(hidden_size) % 64 != 0 or int(intermediate_size) % 64 != 0:
            raise ValueError(
                "FITQ 2.0 tile_order='n64_major' requires hidden_size and intermediate_size "
                f"divisible by 64 (never pads), got H={hidden_size}, I={intermediate_size}"
            )
    if _norm_cb != FITQ and fitq_srow_bytes != 2:
        raise ValueError("fitq_srow_bytes=4 requires a FITQ codebook")
    _sm121_ungated_decode_eligible = (
        not is_gated
        and activation == "relu2"
        and not warp_specialized
        and _k4_decode_override is not False
        and _norm_cb in (MCG, MUL1)
        and all(b in (2, 3, 4, 5, 6, 8) for b in _raw_bits)
        and rotation_input_dtype == "bf16"
        and full_rotation_output_dtype in ("bf16", "fp32")
        and fc2_dtype in ("fp16", "bf16")
        and int(size_m) <= 128
        and int(moe_block_size) == 8
        and not direct_topk_routes
        and not broadcast_suh
        and paired_boundary is None
        and not token_major_rotation
        and not fused_input_rotation
        and activations == "a16"
        and input_format == "bf16"
        and not row_addresses
        and int(fc1_tile_k) == 64
        and int(fc2_tile_k) == 64
        and int(fc1_tile_n) in (128, 256)
        and int(fc2_tile_n) in (128, 256)
        and int(hidden_size) % 128 == 0
        and int(intermediate_size) % 128 == 0
        and int(intermediate_size) <= _ERGO_DECODE_MAX_INTERMEDIATE
        and schedule
        in (
            None,
            MixedTrellisDecodeSchedule(),
            MixedTrellisDecodeSchedule(l2_evict_first_b=True),
        )
        and not _w4a16_small_m_splitk_enabled()
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(torch.cuda.current_device()) == (12, 1)
    )
    if _sm121_ungated_decode_eligible and (
        _raw_bits[0] == _raw_bits[1] or 8 in _raw_bits
    ):
        trellis_codebook, bits = _norm_cb, _raw_bits
    else:
        trellis_codebook, bits = _normalize_mixed_trellis_format(
            trellis_codebook,
            (tier0_bits, tier1_bits),
        )
    tier0_bits, tier1_bits = bits
    # FQ2 and FQ3 use physical widths 2 and 3 for scheduling. Extended
    # layouts keep their markers so addressing uses the native tile size.
    fitq_keys: dict[int, int] = {}  # stored bits -> width key of the code id tiers
    flat_t4 = trellis_codebook == FITQ and bits == (4, 4)
    # Mixed native widths and Spark use the general A8 pipeline. The SM120
    # flat schedule remains available with its separately staged FC1/FC2.
    native_a8 = (
        trellis_codebook == FITQ and activations == "a8" and (
            flat_t4 or any(key in FITQ_A16_LAYOUTS for key in bits)
            or (4 in bits and any(key in FITQ_Q_STREAM_BITS for key in bits))
        )
    )
    flat_native_a8 = False
    if native_a8:
        from .fitq_ws_a8 import _resolve_target_cc
        if row_addresses or a8_schedule == "retrofit":
            raise ValueError("native FITQ A8 requires resident fused prefill")
        flat_native_a8 = bits[0] == bits[1] and _resolve_target_cc() == (12, 0) and not ws_shared_fc1_rotation
    fitq_q = False
    fitq_q_codes: tuple[str | None, str | None] = (None, None)
    if trellis_codebook == FITQ and any(value in FITQ_Q_WIDTHS for value in bits):
        if 4 in bits or any(value in FITQ_A16_LAYOUTS for value in bits):
            # Each half-bit increment adds four u32 words to a 256-weight tile.
            # Validate the markers before comparing their physical sizes.
            # A code below 2 bits pairs with any FITQ 2.0 routed code (#1052 paired layers).
            # Its partner may also be fq6 (marker 1046, the K6 tile with a static unit, as T4).
            low_pair = any(value in FITQ_LOW_LAYOUTS for value in bits)
            partners = {4, *FITQ_Q_WIDTHS, *((FITQ_Q4K6_KEY,) if low_pair else ())}
            if (not set(bits) <= partners
                    or (not low_pair and abs(trellis_tile_u32(bits[1]) - trellis_tile_u32(bits[0])) > 8)):
                raise ValueError("expected a FITQ pair at most one bit apart")
        elif not all(value in FITQ_Q_WIDTHS for value in bits):
            raise ValueError("fitq Q code tiers cannot be mixed with other fitq codes")
        # fq2/fq3 schedule at widths 2/3 and fq6 (1046) at 6; native markers keep their keys.
        q_stream = tuple(fitq_stored_width(value) for value in bits)
        if q_stream[0] == q_stream[1] and bits[0] != bits[1]:
            raise ValueError("distinct fitq Q code tiers must differ in bits per weight")
        if compact_weights or row_addresses:
            raise ValueError(
                "fitq Q codes run resident routed experts only "
                "(no compact or row-address variant)")
        fitq_keys, fitq_q = dict(zip(q_stream, bits)), True
        fitq_q_codes = tuple(FITQ_Q_WIDTHS.get(value) for value in bits)
        tier0_bits, tier1_bits = q_stream
    elif trellis_codebook == FITQ:
        # Normalize marker 1046 to the K6 storage width after dispatch.
        tier0_bits, tier1_bits = (fitq_stored_width(value) for value in bits)
        if flat_t4 and not native_a8 and (activations != "a16" or row_addresses):
            raise ValueError("flat FITQ t4 requires resident A16")
        if tier0_bits == tier1_bits and not flat_t4:
            raise ValueError("mixed Trellis tiers must differ in bits per weight")
        fitq_keys = dict(zip((tier0_bits, tier1_bits), bits))
    if trellis_codebook == FITQ and (
        compact_weights or paired_boundary is not None
        or (activations == "a8" and not warp_specialized)
        or input_format != "bf16"
    ):
        raise ValueError(
            "fitq routed experts run over resident per-expert weights "
            "(no compact, paired-boundary, non-WS A8 or wire-input variant)"
        )
    # Half-rate WS streams native resident projection planes for V4.1 only.
    if warp_specialized and trellis_codebook == MUL1 and MUL1_K2P5_BITS in bits:
        if not (
            bits == (MUL1_K2P5_BITS, 3) and is_gated and not compact_weights
            and not row_addresses and input_format == "bf16" and top_k == 6
            and hidden_size == 5120 and intermediate_size in (384, 768, 1152, 2304)
        ):
            raise ValueError("mul1 k2p5 WS requires resident gated V4.1 BF16 input and [25, 3]")
    if fitq_q and activations == "a8" and a8_schedule == "retrofit":
        raise ValueError(
            "fitq Q INT8 prefill runs on the fused FITQ WS A8 "
            "schedule only (no retrofit)"
        )
    if activations == "a8" and trellis_codebook not in (MCG, MUL1, FITQ):
        raise ValueError("EXL3 A8 INT8 weight conversion requires MCG, MUL1, or FITQ")
    if not is_gated and trellis_codebook not in (MCG, MUL1, FITQ):
        raise ValueError("ungated mixed Trellis requires MCG, MUL1, or FITQ codebook")
    if fc2_dtype == "bf16" and (
        is_gated
        or activation != "relu2"
        or activations != "a16"
        or row_addresses
        or trellis_codebook not in (MCG, MUL1)
    ):
        raise ValueError(
            "mixed Trellis fc2_dtype='bf16' is supported only for ungated relu2 A16 MCG/MUL1"
        )
    # 192-wide N tiles exist only in the warp-specialized kernel. It also runs
    # unequal FC1/FC2 N tiles itself; its cooperative sub-kernels (decode
    # helpers, activation) keep 128. The cooperative kernel has run unequal FC1
    # and FC2 N tiles natively since 08e15b4e, so those pass through unchanged.
    raw_fc1_tile_n, raw_fc2_tile_n = fc1_tile_n, fc2_tile_n
    ws_tile_n = None
    if 192 in (fc1_tile_n, fc2_tile_n) and not warp_specialized:
        raise ValueError("192-wide N tiles require the warp-specialized kernel")
    if warp_specialized and (fc1_tile_n != fc2_tile_n or 192 in (fc1_tile_n, fc2_tile_n)):
        ws_tile_n = (fc1_tile_n, fc2_tile_n)
        fc1_tile_n = fc2_tile_n = 128
    direct_topk_routes = bool(direct_topk_routes)
    # Mixed Trellis uses the whole-tile scheduler below: one CTA owns the
    # complete K reduction for an MN tile.  The retired split-K scheduler lost
    # cross-tier partials with K64, but keeping its K128 guard here also blocks
    # the production K64/N256 geometry after that hazard has been removed.
    counts = (int(tier0_num_experts), int(tier1_num_experts))
    if any(value <= 0 or value > _MAX_TIER_EXPERTS for value in counts):
        raise ValueError(
            "two-tier mixed Trellis requires each tier to contain 1..1024 slots"
        )
    total_experts = sum(counts)
    if route_num_experts is None:
        route_num_experts = total_experts
    route_num_experts = int(route_num_experts)
    ling_policy = None
    if ling_fixed64:
        from .k4_mul1_policy import ling3_fixed64_decode_policy

        if (size_m not in (1, 80) or (fc1_tile_k, fc2_tile_k) != (64, 64)
                or fc1_tile_n not in (128, 256) or fc2_tile_n not in (128, 256)
                or moe_block_size != 8 or warp_specialized or row_addresses
                or activations != "a16" or input_format != "bf16" or rotation_input_dtype != "bf16"
                or full_rotation_output_dtype not in ("fp32", "bf16")
                or direct_topk_routes or broadcast_suh or paired_boundary is not None
                or token_major_rotation or fused_input_rotation or _k4_decode_override is not None
                or _kimi_tp6_override is not None
                or _sm120_mul1_ovr is True or _sm121_mul1_ovr is True):
            raise ValueError("Ling fixed64 requires the canonical noncompact m1/m80 K64 decode program")
        ling_policy = ling3_fixed64_decode_policy(
            hidden_size=hidden_size, intermediate_size=intermediate_size, route_num_experts=route_num_experts,
            top_k=top_k, tier0_bits=tier0_bits, tier1_bits=tier1_bits, codebook=str(trellis_codebook),
            activation=activation, swiglu_limit=swiglu_limit, compact_weights=compact_weights,
        )
    descriptor_bits = _descriptor_bits(route_num_experts)
    def make_kernel(
        num_experts: int,
        bits: int,
        *,
        grouped_m8_fc2: bool,
    ) -> W4A16FusedMoeKernel:
        return W4A16FusedMoeKernel(
            size_m=size_m,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            activation=activation,
            swiglu_limit=swiglu_limit,
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            fc1_tile_n=fc1_tile_n,
            fc1_tile_k=fc1_tile_k,
            fc2_tile_n=fc2_tile_n,
            fc2_tile_k=fc2_tile_k,
            moe_block_size=moe_block_size,
            max_m_blocks=max_m_blocks,
            fc2_moe_block_size=(8 if grouped_m8_fc2 else moe_block_size),
            fc2_schedule_route_block_factor=(2 if grouped_m8_fc2 else 1),
            element_dtype="fp16",
            fc2_dtype=fc2_dtype,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=fitq_keys.get(int(bits), bits),
            trellis_codebook=trellis_codebook,
            mixed_fitq_row_scales=trellis_codebook == FITQ,
            fitq_srow_bytes=fitq_srow_bytes,
            tile_order=tile_order,
            intermediate_rotation=True,
            full_rotation=True,
            workspace_sms=workspace_sms,
            rotation_input_dtype=rotation_input_dtype,
            broadcast_suh=broadcast_suh,
            direct_topk_routes=direct_topk_routes,
            schedule_whole_tiles=True,
            fused_input_rotation=fused_input_rotation and not warp_specialized,
            activation_output_a8=activations == "a8",
            **({} if schedule is None else schedule.kernel_options()),
        )

    # Merged waves have many M blocks per expert. Claim adjacent tiles together
    # to keep each expert's weights in L2 across both segments.
    if row_addresses and trellis_codebook == FITQ:
        ws_dynamic_tiles = True
    use_fitq_ws_a8 = False
    if (
        warp_specialized
        and trellis_codebook == FITQ
        and activations == "a8"
        and a8_schedule != "retrofit"
    ):
        from .fitq_ws_a8 import fitq_ws_a8_fused_eligibility

        fused_ok, fused_reason = fitq_ws_a8_fused_eligibility(
            trellis_codebook=trellis_codebook,
            activations=activations,
            warp_specialized=warp_specialized,
            compact_weights=compact_weights,
            row_addresses=row_addresses,
            direct_topk_routes=direct_topk_routes,
            coupled_hadamard=False,
            paired_boundary=paired_boundary,
            token_major_rotation=token_major_rotation,
            input_format=input_format,
            rotation_input_dtype=rotation_input_dtype,
            full_rotation_output_dtype=full_rotation_output_dtype,
            activation=activation,
            moe_block_size=moe_block_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc1_tile_k=fc1_tile_k,
            fc2_tile_k=fc2_tile_k,
            fc1_tile_n=raw_fc1_tile_n,
            fc2_tile_n=raw_fc2_tile_n,
            tier0_bits=tier0_bits,
            tier1_bits=tier1_bits,
            native_pair=native_a8,
            ws_input_stages=ws_input_stages,
            decode_schedule=schedule,
            broadcast_suh=broadcast_suh,
            prerotate=ws_prerotate,
            accum_bits=ws_accum_bits,
            shared_fc1_rotation=ws_shared_fc1_rotation,
        )
        if fused_ok:
            use_fitq_ws_a8 = True
        elif not is_gated or native_a8 or row_addresses or a8_schedule == "fused" or ws_accum_bits is not None or fitq_q or ws_shared_fc1_rotation:
            raise ValueError(
                f"FITQ WS A8 fused schedule is unsupported for this configuration: {fused_reason}"
            )

    use_fitq_ws_a16_af = False
    if (
        warp_specialized
        and is_gated
        and fc2_dtype == "fp16"
        and not use_fitq_ws_a8
        and trellis_codebook == FITQ
        and not fitq_q and not flat_t4
        and activations == "a16"
        and not compact_weights
        and not row_addresses
        and int(top_k) <= 16
    ):
        from .fitq_ws_a8 import _resolve_target_cc as _fitq_ws_af_cc

        use_fitq_ws_a16_af = _fitq_ws_af_cc() == (12, 1)

    def build_kernel(grouped_m8_fc2: bool) -> W4A16MixedTrellisKernel:
        common = {"grouped_m8_fc2": grouped_m8_fc2}
        if a8_decode:
            from .fitq2_routed_a8_decode import W4A16MixedTrellisFitqA8Decode

            return W4A16MixedTrellisFitqA8Decode(
                driver=make_kernel(total_experts, tier0_bits, **common),
                tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                descriptor_bits=descriptor_bits,
                live_rows=live_rows,
                tile_order=tile_order,
            )
        if _sm120_mul1_ovr is True or _sm121_mul1_ovr is True:
            from .fitq_ws_a8 import _resolve_target_cc as _mul1_routed_target_cc

            _is_sm121_ovr = _sm121_mul1_ovr is True
            _expected_cc = (12, 1) if _is_sm121_ovr else (12, 0)
            _cc_tag = "SM121" if _is_sm121_ovr else "SM120"
            _mul1_cc = _mul1_routed_target_cc()
            _mul1_reasons: list[str] = []
            if _mul1_cc != _expected_cc:
                _mul1_reasons.append(f"target_cc={_mul1_cc} != {_expected_cc}")
            _supported_bits = (
                SM121_MUL1_DECODE_SUPPORTED_BITS
                if _is_sm121_ovr
                else SM120_MUL1_DECODE_SUPPORTED_BITS
            )
            _supported_acts = (
                SM121_MUL1_DECODE_SUPPORTED_ACTIVATIONS
                if _is_sm121_ovr
                else SM120_MUL1_DECODE_SUPPORTED_ACTIVATIONS
            )
            if warp_specialized:
                _mul1_reasons.append("warp_specialized=True")
            if _k4_decode_override is True:
                _mul1_reasons.append("_k4_decode_override=True conflicts")
            if _kimi_tp6_override is True:
                _mul1_reasons.append("_kimi_tp6_override=True conflicts")
            if trellis_codebook != MUL1:
                _mul1_reasons.append(f"codebook={trellis_codebook!r} != 'mul1'")
            if int(tier0_bits) not in _supported_bits:
                _mul1_reasons.append(f"tier0_bits={tier0_bits} unsupported")
            if int(tier1_bits) not in _supported_bits:
                _mul1_reasons.append(f"tier1_bits={tier1_bits} unsupported")
            if not is_gated or str(activation).strip().lower() not in _supported_acts:
                _mul1_reasons.append(f"activation={activation!r} unsupported")
            if compact_weights:
                _mul1_reasons.append("compact_weights=True")
            if grouped_m8_fc2:
                _mul1_reasons.append("grouped_m8_fc2=True")
            if not (1 <= int(size_m) <= 128):
                _mul1_reasons.append(f"size_m={size_m} not in 1..128")
            if int(hidden_size) < 128 or int(hidden_size) % 128 != 0:
                _mul1_reasons.append(f"hidden_size={hidden_size} not 128-aligned")
            if int(intermediate_size) < 128 or int(intermediate_size) % 128 != 0:
                _mul1_reasons.append(f"intermediate_size={intermediate_size} not 128-aligned")
            if not (1 <= int(top_k) <= 32):
                _mul1_reasons.append(f"top_k={top_k} not in 1..32")
            if int(total_experts) > 2048:
                _mul1_reasons.append(f"total_experts={total_experts} > 2048")
            if int(moe_block_size) != 8:
                _mul1_reasons.append(f"moe_block_size={moe_block_size} != 8")
            if rotation_input_dtype != "bf16":
                _mul1_reasons.append(f"rotation_input_dtype={rotation_input_dtype!r} != 'bf16'")
            if full_rotation_output_dtype not in ("fp32", "bf16"):
                _mul1_reasons.append(
                    f"full_rotation_output_dtype={full_rotation_output_dtype!r}"
                )
            if fc2_dtype != "fp16":
                _mul1_reasons.append(f"fc2_dtype={fc2_dtype!r} != 'fp16'")
            if direct_topk_routes or broadcast_suh or paired_boundary is not None:
                _mul1_reasons.append("direct_topk_routes/broadcast_suh/paired_boundary unsupported")
            if token_major_rotation or fused_input_rotation or row_addresses:
                _mul1_reasons.append("token_major/fused_input_rotation/row_addresses unsupported")
            if activations != "a16" or input_format != "bf16":
                _mul1_reasons.append(
                    f"activations={activations!r}/input_format={input_format!r} unsupported"
                )
            if int(fc1_tile_k) not in (64, 128) or int(fc2_tile_k) not in (64, 128):
                _mul1_reasons.append(
                    f"tile_k=({fc1_tile_k}, {fc2_tile_k}) not in (64, 128)"
                )
            if int(fc1_tile_n) not in (128, 256) or int(fc2_tile_n) not in (128, 256):
                _mul1_reasons.append(
                    f"tile_n=({fc1_tile_n}, {fc2_tile_n}) not in (128, 256)"
                )
            if schedule not in (
                None,
                MixedTrellisDecodeSchedule(),
                MixedTrellisDecodeSchedule(l2_evict_first_b=True),
            ) or _w4a16_small_m_splitk_enabled():
                _mul1_reasons.append("unsupported decode schedule or small_m_splitk")
            if _mul1_reasons:
                raise ValueError(
                    f"{_cc_tag} MUL1 routed decode override rejected: "
                    + "; ".join(_mul1_reasons)
                )
            if _is_sm121_ovr:
                from .v41_mul1_decode import W4A16MixedTrellisV41Mul1SM121Decode

                return W4A16MixedTrellisV41Mul1SM121Decode(
                    driver=make_kernel(total_experts, tier0_bits, **common),
                    tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                    tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                    descriptor_bits=descriptor_bits,
                    live_rows=live_rows,
                )
            from .v41_mul1_n128_k64 import W4A16MixedTrellisV41Mul1SM120Decode

            return W4A16MixedTrellisV41Mul1SM120Decode(
                driver=make_kernel(total_experts, tier0_bits, **common),
                tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                descriptor_bits=descriptor_bits,
                live_rows=live_rows,
            )
        if warp_specialized:
            if paired_boundary is not None or token_major_rotation:
                raise ValueError(
                    "warp-specialized mixed Trellis has its own input rotation "
                    "and no paired boundary"
                )
            if use_fitq_ws_a8:
                from .fitq_ws_a8 import FitqMixedTrellisWSA8Kernel, _resolve_target_cc

                if (
                    fitq_q
                    and not ws_shared_fc1_rotation
                    and _resolve_target_cc() == (12, 0)
                    and _fitq_sm120_low_pair(bits)
                ):
                    # A code below 2 bits with fq2/fq2p5/fq3/fq4/fq6, or a flat low layer (#1052): C6's SM120
                    # kernel at native widths (ahead of the flat native rule, which would take (X, X)).
                    from .fitq2_lowbit_sm120 import (
                        FitqMixedTrellisSM120LowWSA8Kernel as _FitqWSA8Cls,
                    )
                elif (
                    flat_native_a8 or fitq_q
                    and int(tier0_bits) in (2, 3)
                    and int(tier1_bits) in (2, 3)
                    and not ws_shared_fc1_rotation
                ):
                    target_cc = _resolve_target_cc()
                    if target_cc == (12, 0):
                        from .fitq_ws_a8_sm120 import (
                            FitqMixedTrellisSM120WSA8Kernel as _FitqWSA8Cls,
                        )
                    else:
                        _FitqWSA8Cls = FitqMixedTrellisWSA8Kernel
                elif row_addresses:
                    from .fitq_ws_a8 import FitqMixedTrellisWSA8SegmentsKernel as _FitqWSA8Cls
                else:
                    _FitqWSA8Cls = FitqMixedTrellisWSA8Kernel

                a8_kwargs = dict(
                    driver=make_kernel(total_experts, tier0_bits, **common),
                    tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                    tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                    descriptor_bits=descriptor_bits,
                    max_shared_mem=int(max_shared_mem),
                    ws_tile_n=ws_tile_n,
                    dynamic_tiles=ws_dynamic_tiles,
                    prerotate=ws_prerotate,
                    full_rotation_output_dtype=full_rotation_output_dtype,
                    broadcast_svh=broadcast_svh,
                    accum_bits=ws_accum_bits,
                )
                general_a8 = _FitqWSA8Cls is FitqMixedTrellisWSA8Kernel or row_addresses
                if general_a8:
                    a8_kwargs["shared_fc1_rotation"] = ws_shared_fc1_rotation
                    a8_kwargs["row_addresses"] = row_addresses
                if general_a8 or flat_t4:
                    a8_kwargs["route_num_experts"] = route_num_experts
                return _FitqWSA8Cls(**a8_kwargs)
            from .mixed_trellis_ws import W4A16MixedTrellisWSKernel

            ws_args = dict(
                descriptor_bits=descriptor_bits,
                max_shared_mem=int(max_shared_mem),
                input_format=input_format,
                ws_tile_n=ws_tile_n,
                input_stages=ws_input_stages,
                dynamic_tiles=ws_dynamic_tiles,
                activations=activations,
                compact_weights=compact_weights,
                prerotate=ws_prerotate,
                row_addresses=row_addresses,
                fc2_dtype=fc2_dtype,
            )
            if use_fitq_ws_a16_af:
                # SM121 FITQ A16: the FC2 finalizes the top-k sum where it fits
                # (dynamic claims: the same results, any claim order).
                from .fitq_ws_a16_af import W4A16MixedTrellisFitqWSAFKernel

                af_kernel = W4A16MixedTrellisFitqWSAFKernel(
                    driver=make_kernel(total_experts, tier0_bits, **common),
                    tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                    tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                    full_rotation_output_dtype=full_rotation_output_dtype,
                    broadcast_svh=broadcast_svh,
                    **{**ws_args, "dynamic_tiles": True},
                )
                if af_kernel.ws_fc2_in_kernel_finalize:
                    return af_kernel
            return W4A16MixedTrellisWSKernel(
                driver=make_kernel(total_experts, tier0_bits, **common),
                tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                **ws_args,
            )
        use_kimi_tp6 = is_gated and (
            _kimi_tp6_override
            if _kimi_tp6_override is not None
            else (
                (hidden_size, intermediate_size, top_k, route_num_experts)
                == (3584, 512, 16, 896)
                and str(activation).strip().lower() == "situ"
                and swiglu_limit is None
                and (tier0_bits, tier1_bits) == (2, 3)
                and trellis_codebook in (MCG, MUL1)
                and rotation_input_dtype == "bf16"
                and full_rotation_output_dtype == "bf16"
                and int(size_m) in (1, 80)
                and int(moe_block_size) == 8
                and not grouped_m8_fc2
                and force_blocks_per_sm in (None, 1)
                and not direct_topk_routes
                and not broadcast_suh
                and not compact_weights
                and paired_boundary is None
                and not token_major_rotation
                and not fused_input_rotation
                and activations == "a16"
                and input_format == "bf16"
                and not row_addresses
                and (fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n)
                == (64, 256, 64, 256)
                and schedule == MixedTrellisDecodeSchedule(l2_evict_first_b=True)
                and not _w4a16_small_m_splitk_enabled()
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability(torch.cuda.current_device())
                == (12, 1)
            )
        )
        if use_kimi_tp6:
            from .mixed_trellis_kimi import W4A16MixedTrellisKimiTP6

            return W4A16MixedTrellisKimiTP6(
                driver=make_kernel(total_experts, tier0_bits, **common),
                tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                descriptor_bits=descriptor_bits,
            )
        _stock_sm121_k4_geoms = (
            # Stock qualified Spark decode shard geometries (preserve stock K4
            # shared_memory_bytes manifest field).
            (4608, 384, 384, 8, True, 5),    # Inkling2
            (4096, 384, 352, 8, True, 6),    # Step5
            (6144, 256, 256, 8, False, 5),   # GLM TP8
            (6144, 384, 256, 8, True, 5),    # GLM TP6
            (6144, 512, 256, 8, False, 5),   # GLM TP4
            (6144, 1024, 128, 4, False, 5),  # ML4
            (4096, 768, 256, 8, True, 5),    # Muse
        )
        _extended_sm121_k4_geoms = (
            # Additional SM121 K4 decode shard geometries (preserve cooperative
            # parent shared_memory_bytes manifest field for paired AOT replay).
            (1536, 1536, 512, 16, False, 5),  # Hy4-flash TP1
            (1536, 768, 512, 16, False, 5),   # Hy4-flash TP2
            (1536, 384, 512, 16, False, 5),   # Hy4-flash TP4
            (1536, 256, 512, 16, False, 5),   # Hy4-flash TP6
            (2560, 256, 512, 10, True, 5),    # Qwen4 TP4 (compact)
            (2560, 256, 512, 10, False, 5),   # Qwen4 TP4 (contiguous)
        )
        _geom_key = (
            hidden_size, intermediate_size, route_num_experts,
            top_k, compact_weights, tier1_bits,
        )
        # ML4 TP5 uses the same compact pitch for nine and ten H128
        # blocks. Only the planned capacity selects a specialization.
        _ml4_compact_decode = (
            _geom_key == (6144, 1280, 128, 4, True, 5)
            and int(tier0_bits) == 4
            and trellis_codebook == MCG
            and activation == "silu"
            and swiglu_limit is None
            and int(size_m) in (1, 80)
        )
        _is_extended_sm121_k4 = _geom_key in _extended_sm121_k4_geoms or _ml4_compact_decode
        _decode_policy = ling_policy or resolve_k4_mul1_decode_policy(
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            top_k=int(top_k),
            tier0_bits=int(tier0_bits),
            tier1_bits=int(tier1_bits),
            codebook=str(trellis_codebook),
            activation=str(activation),
            has_swiglu_limit=(swiglu_limit is not None),
            compact_weights=bool(compact_weights),
            full_rotation_output_dtype=str(full_rotation_output_dtype),
        )
        use_sm121_k4_decode = is_gated and (
            _k4_decode_override
            if _k4_decode_override is not None
            else (
                (
                    (
                        int(tier0_bits) == 4
                        and (_geom_key in _stock_sm121_k4_geoms or _is_extended_sm121_k4)
                        and full_rotation_output_dtype == "bf16"
                    )
                    or _decode_policy.enable_k4_decode
                )
                and trellis_codebook in (MCG, MUL1, FITQ)
                and not fitq_q
                and rotation_input_dtype == "bf16"
                and int(size_m) <= 80
                and int(moe_block_size) == 8
                and not grouped_m8_fc2
                and not direct_topk_routes
                and not broadcast_suh
                and paired_boundary is None
                and not token_major_rotation
                and not fused_input_rotation
                and activations == "a16"
                and input_format == "bf16"
                and not row_addresses
                and str(activation).strip().lower()
                in ("silu", "silu_post_clamp", "situ")
                and int(fc1_tile_k) == 64
                and int(fc2_tile_k) == 64
                and int(fc1_tile_n) in (128, 256)
                and int(fc2_tile_n) in (128, 256)
                and int(hidden_size) % 128 == 0
                and int(intermediate_size) % 128 == 0
                and schedule
                in (
                    None,
                    MixedTrellisDecodeSchedule(),
                    MixedTrellisDecodeSchedule(l2_evict_first_b=True),
                )
                and not _w4a16_small_m_splitk_enabled()
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability(torch.cuda.current_device())
                == (12, 1)
            )
        )
        if use_sm121_k4_decode:
            from .mixed_trellis_k4 import W4A16MixedTrellisK4Decode

            # Fix both persistence and activation fusion at plan time. The
            # default small-M selector also consults the live route count.
            sm121_policy = ling_policy
            if _ml4_compact_decode:
                sm121_policy = replace(
                    _decode_policy,
                    profile_id="ml4_compact_sm121",
                    sync_before_poll_and_epilogue=True,
                    static_persistent_dispatch=True,
                )
            return W4A16MixedTrellisK4Decode(
                driver=make_kernel(total_experts, tier0_bits, **common),
                tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                descriptor_bits=descriptor_bits,
                compact_weights=compact_weights,
                preserve_parent_shared_words=(
                    (_is_extended_sm121_k4 or _decode_policy.preserve_parent_shared_words)
                    and _k4_decode_override is None
                ),
                decode_policy=sm121_policy,
            )

        use_sm120_k4_decode = (
            _k4_decode_override is not False
            and (
                (int(tier0_bits) == 4 and int(tier1_bits) in (5, 6))
                or _decode_policy.enable_k4_decode
            )
            and trellis_codebook in (MCG, MUL1, FITQ)
            and not fitq_q
            and rotation_input_dtype == "bf16"
            and full_rotation_output_dtype in ("fp32", "bf16")
            and int(size_m) <= 80
            and int(moe_block_size) == 8
            and not grouped_m8_fc2
            and not direct_topk_routes
            and not broadcast_suh
            and paired_boundary is None
            and not token_major_rotation
            and not fused_input_rotation
            and activations == "a16"
            and input_format == "bf16"
            and not row_addresses
            and str(activation).strip().lower()
            in ("silu", "silu_post_clamp", "situ")
            and int(fc1_tile_k) in (64, 128)
            and int(fc2_tile_k) == int(fc1_tile_k)
            and int(fc1_tile_n) in (128, 256)
            and int(fc2_tile_n) in (128, 256)
            and int(hidden_size) % 128 == 0
            and int(intermediate_size) % 128 == 0
            and schedule
            in (
                None,
                MixedTrellisDecodeSchedule(),
                MixedTrellisDecodeSchedule(l2_evict_first_b=True),
            )
            and not _w4a16_small_m_splitk_enabled()
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(torch.cuda.current_device())
            == (12, 0)
        )
        if use_sm120_k4_decode:
            from .mixed_trellis_k4_decode_sm120 import sm120_k4_decode_persistent_eligible

            if sm120_k4_decode_persistent_eligible(
                size_m=int(size_m),
                hidden_size=int(hidden_size),
                intermediate_size=int(intermediate_size),
                top_k=int(top_k),
                fc1_tile_k=int(fc1_tile_k),
                max_m_blocks=int(max_m_blocks),
            ):
                from .mixed_trellis_k4 import W4A16MixedTrellisSM120K4Decode

                return W4A16MixedTrellisSM120K4Decode(
                    driver=make_kernel(total_experts, tier0_bits, **common),
                    tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                    tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                    descriptor_bits=descriptor_bits,
                    compact_weights=compact_weights,
                    ling_policy=ling_policy,
                    live_rows=live_rows,
                )
        if (fitq_q or flat_t4) and is_gated and _k4_decode_override is not False:
            from .fitq_ws_a8 import _resolve_target_cc as _q_dec_target_cc

            _q_dec_cc = _q_dec_target_cc()
            # A code below 2 bits with fq2/fq2p5/fq3/fq4 (#1052) runs C6's SM120 decode at native widths.
            _q_dec_low = _q_dec_cc == (12, 0) and fitq_q and _fitq_sm120_low_pair(bits)
            _q_dec_common = (
                (
                    (int(tier0_bits) in (2, 3) and int(tier1_bits) in (2, 3))
                    or (_q_dec_cc == (12, 0) and bits in ((2030, 4), (4, 2030), (4, 4)))
                    or _q_dec_low
                )
                and not compact_weights
                and rotation_input_dtype == "bf16"
                and full_rotation_output_dtype in ("fp32", "bf16")
                and int(size_m) <= 80
                and int(moe_block_size) == 8
                and not grouped_m8_fc2
                and not direct_topk_routes
                and not broadcast_suh
                and paired_boundary is None
                and not token_major_rotation
                and not fused_input_rotation
                and activations == "a16"
                and input_format == "bf16"
                and not row_addresses
                and str(activation).strip().lower()
                in ("silu", "silu_post_clamp", "situ")
                and int(fc1_tile_n) in (128, 256)
                and int(fc2_tile_n) in (128, 256)
                and int(hidden_size) % 128 == 0
                and int(intermediate_size) % 128 == 0
                and schedule
                in (
                    None,
                    MixedTrellisDecodeSchedule(),
                    MixedTrellisDecodeSchedule(l2_evict_first_b=True),
                )
                and not _w4a16_small_m_splitk_enabled()
            )
            if (
                _q_dec_common
                and _q_dec_cc == (12, 0)
                and int(fc1_tile_k) in (64, 128)
                and int(fc2_tile_k) == int(fc1_tile_k)
            ):
                from .mixed_trellis_fitq_decode_sm120 import (
                    W4A16MixedTrellisSM120FitqDecode,
                )

                _q_dec_cls = W4A16MixedTrellisSM120FitqDecode
                if _q_dec_low:
                    from .fitq2_lowbit_sm120 import W4A16MixedTrellisSM120FitqLowDecode as _q_dec_cls
                return _q_dec_cls(
                    driver=make_kernel(total_experts, tier0_bits, **common),
                    tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                    tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                    descriptor_bits=descriptor_bits,
                )
        if (
            trellis_codebook == MUL1
            and (int(tier0_bits), int(tier1_bits)) == (MUL1_K2P5_BITS, 3)
            and is_gated
            and _k4_decode_override is not False
            and _sm120_mul1_ovr is not False
            and not compact_weights
            and not grouped_m8_fc2
            and str(activation).strip().lower() == "silu"
            and swiglu_limit is not None
            and int(hidden_size) == 5120
            and int(top_k) == 6
            and 1 <= int(size_m) <= 128
            and int(moe_block_size) == 8
            and rotation_input_dtype == "bf16"
            and full_rotation_output_dtype in ("fp32", "bf16")
            and fc2_dtype == "fp16"
            and not direct_topk_routes
            and not broadcast_suh
            and paired_boundary is None
            and not token_major_rotation
            and not fused_input_rotation
            and activations == "a16"
            and input_format == "bf16"
            and not row_addresses
            and int(fc1_tile_k) == 64
            and int(fc2_tile_k) == 64
            and int(fc1_tile_n) in (128, 256)
            and int(fc2_tile_n) in (128, 256)
            and schedule
            in (
                None,
                MixedTrellisDecodeSchedule(),
                MixedTrellisDecodeSchedule(l2_evict_first_b=True),
            )
            and not _w4a16_small_m_splitk_enabled()
        ):
            from .fitq_ws_a8 import _resolve_target_cc as _v41_mul1_target_cc

            _v41_cc = _v41_mul1_target_cc()
            if _v41_cc == (12, 0) and int(intermediate_size) in (1152, 2304):
                from .v41_mul1_n128_k64 import W4A16MixedTrellisV41Mul1SM120Decode

                return W4A16MixedTrellisV41Mul1SM120Decode(
                    driver=make_kernel(total_experts, tier0_bits, **common),
                    tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                    tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                    descriptor_bits=descriptor_bits,
                    live_rows=live_rows,
                )
            if (
                _v41_cc == (12, 1)
                and not live_rows
                and _sm121_mul1_ovr is not False
                and int(intermediate_size) in (384, 768, 1152)
            ):
                from .v41_mul1_decode import W4A16MixedTrellisV41Mul1SM121Decode

                return W4A16MixedTrellisV41Mul1SM121Decode(
                    driver=make_kernel(total_experts, tier0_bits, **common),
                    tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
                    tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
                    descriptor_bits=descriptor_bits,
                )
        use_sm121_ungated_k4_decode = (
            _sm121_ungated_decode_eligible
            and not grouped_m8_fc2
        )
        if use_sm121_ungated_k4_decode:
            from .mixed_trellis_ergo_k4 import W4A16MixedTrellisUngatedK4Decode

            p0_bits = 6 if int(tier0_bits) == 8 else int(tier0_bits)
            p1_bits = 6 if int(tier1_bits) == 8 else int(tier1_bits)
            return W4A16MixedTrellisUngatedK4Decode(
                driver=make_kernel(total_experts, p0_bits, **common),
                tier0=make_kernel(int(tier0_num_experts), p0_bits, **common),
                tier1=make_kernel(int(tier1_num_experts), p1_bits, **common),
                descriptor_bits=descriptor_bits,
                compact_weights=compact_weights,
                tier0_bits=int(tier0_bits),
                tier1_bits=int(tier1_bits),
                preserve_parent_shared_words=False,
            )
        if ling_policy is not None:
            raise ValueError("Ling fixed64 cannot fall back to generic mixed Trellis")
        return W4A16MixedTrellisKernel(
            driver=make_kernel(total_experts, tier0_bits, **common),
            tier0=make_kernel(int(tier0_num_experts), int(tier0_bits), **common),
            tier1=make_kernel(int(tier1_num_experts), int(tier1_bits), **common),
            descriptor_bits=descriptor_bits,
            paired_boundary=paired_boundary,
            compact_weights=compact_weights,
            token_major_rotation=token_major_rotation,
        )

    if warp_specialized:
        if force_blocks_per_sm not in (None, 1):
            raise ValueError("warp-specialized mixed Trellis runs one CTA per SM")
        kernel = build_kernel(False)
    else:
        kernel = _select_mixed_fc2_kernel(
            build_kernel,
            moe_block_size=moe_block_size,
            max_shared_mem=max_shared_mem,
        )
        _apply_mixed_residency(kernel, force_blocks_per_sm, max_shared_mem)
    # The FITQ WS A16 kernels whose FC2 writes the output (no top-k sum kernel).
    fitq_ws_a16_af = use_fitq_ws_a16_af and bool(
        getattr(kernel, "ws_fc2_in_kernel_finalize", False)
    )
    fitq_ws_a16_fused_out = fitq_ws_a16_af
    # shared_words is the complete dynamically allocated MemRange used by the
    # cooperative kernel. CUDA permits a launch exactly at the device's
    # opt-in shared-memory limit; rejecting an additional 512 bytes here
    # unnecessarily excludes the stock mixed-K tile geometry at block-64.
    if kernel.shared_words * 4 > int(max_shared_mem):
        raise ValueError(
            "mixed Trellis shared-memory requirement exceeds the device limit: "
            f"required={kernel.shared_words * 4} "
            f"limit={int(max_shared_mem)}"
        )
    if live_rows and not bool(getattr(kernel, "live_rows", False)):
        raise ValueError(
            f"live_rows=True is not supported by compiled mixed-Trellis kernel {type(kernel).__name__}"
        )
    device = int(torch.cuda.current_device())
    cache_key = (
        "mixed_trellis",
        device,
        kernel.__cache_key__,
        str(route_ids_dtype),
        int(size_m),
        int(max_m_blocks),
        direct_topk_routes,
    )
    ws_side_claim = 0
    if (warp_specialized and (fitq_q or flat_t4) and bits[0] == bits[1] and kernel.ws_dynamic
            and not ws_shared_fc1_rotation
            and not getattr(kernel, "ws_fc2_in_kernel_finalize", False)):
        from .fitq_ws_a8 import _resolve_target_cc
        if _resolve_target_cc() == (12, 0):
            # Keep A16 and A8 claim pairs on separate cache lines using
            # the same offset. A8 has 64 ready flags before that offset.
            ws_side_claim = 1344
            if use_fitq_ws_a8 and ws_side_claim < kernel.WS_SLOT_READY_OFF + 64 * 4:
                raise ValueError("side claim counters overlap FITQ ready flags")
            if use_fitq_ws_a8 and ws_side_claim + 8 > kernel.WS_ACCUM_BASE_OFF:
                raise ValueError("side claim counters overlap FITQ accumulators")
            if use_fitq_ws_a8:
                kernel.ws_side_claim = ws_side_claim
            cache_key += (("side_claim_ptr", ws_side_claim),)
    use_v41_mul1_decode = type(kernel).__name__ in (
        "W4A16MixedTrellisV41Mul1SM120Decode",
        "W4A16MixedTrellisV41Mul1SM121Decode",
    )
    if use_fitq_ws_a8:
        from .fitq_ws_a8 import compile_fitq_topk_sum_a8

        topk_sum = compile_fitq_topk_sum_a8(
            topk=top_k,
            hidden_size=hidden_size,
            num_experts=total_experts,
            route_num_experts=route_num_experts,
            route_ids_dtype=route_ids_dtype,
            use_expert_map=True,
            full_rotation_output_dtype=full_rotation_output_dtype,
            broadcast_svh=broadcast_svh,
            in_kernel_finalize=bool(kernel.ws_fc2_in_kernel_finalize),
            accum_bits=int(kernel.ws_accum_bits),
            size_m=int(size_m),
            slice_halves=int(kernel.ws_fc2_slice_halves),
            launch_geometry=kernel.ws_launch_geometry,
            tok_exp_rel_off=int(kernel.ws_tok_exp_off - kernel.WS_ACCUM_BASE_OFF),
            row_addresses=row_addresses,
        )
    else:
        if use_v41_mul1_decode or fitq_ws_a16_af:
            from .routed_topk_sum import compile_routed_topk_sum

            topk_sum = compile_routed_topk_sum(
                topk=top_k,
                hidden_size=hidden_size,
                num_experts=total_experts,
                route_num_experts=route_num_experts,
                route_ids_dtype=route_ids_dtype,
                use_expert_map=True,
                full_rotation_output_dtype=full_rotation_output_dtype,
                broadcast_svh=broadcast_svh,
                in_kernel_finalize=bool(getattr(kernel, "ws_fc2_in_kernel_finalize", False)),
                live_rows=bool(live_rows),
            )
        else:
            topk_sum = compile_w4a16_topk_sum(
                m=size_m,
                topk=top_k,
                hidden_size=hidden_size,
                element_dtype=fc2_dtype,
                full_rotation=True,
                full_rotation_output_dtype=full_rotation_output_dtype,
                num_experts=total_experts,
                route_num_experts=route_num_experts,
                route_ids_dtype=route_ids_dtype,
                use_expert_map=True,
                broadcast_svh=broadcast_svh,
                row_addresses=row_addresses,
                live_rows=bool(live_rows),
                vectorized_bf16_store=(type(kernel).__name__ == "W4A16MixedTrellisSM120K4Decode"),
            )
    # The schedule this program runs, as built: a prefetch depth past a GEMM's
    # K tiles builds the same program as that bound, and reports the bound.
    decode_schedule = None if schedule is None else effective_decode_schedule(kernel.driver)
    cached = _CACHE.get(cache_key)
    if cached is not None:
        # Compilation is independent of an artifact's tier partition. Replace
        # plan metadata and the top-k launch on every cache lookup so one
        # artifact cannot leak its partition into another artifact.
        return replace(
            cached,
            topk_sum=topk_sum,
            tier0_num_experts=int(tier0_num_experts),
            tier1_num_experts=int(tier1_num_experts),
            sms=int(sms),
            broadcast_suh=bool(broadcast_suh),
            broadcast_svh=bool(broadcast_svh),
            decode_schedule=decode_schedule,
            workspace_sms=workspace_sms,
        )

    compile_m = _fake_m_for_specialization(size_m)
    compile_rows = compile_m * top_k
    fc1_cols = (2 if is_gated else 1) * intermediate_size
    cutlass_dtype = cutlass.Float16
    fc2_cutlass_dtype = cutlass.BFloat16 if fc2_dtype == "bf16" else cutlass.Float16
    rotation_dtype = (
        cutlass.Uint8
        if input_format == "e4m3_k32"
        else _cutlass_element_dtype(rotation_input_dtype)
    )

    if row_addresses:
        rotation_dtype = cutlass.Int64

    def tensor(dtype, elements: int, *, align: int = 16):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (max(int(elements), 1),), assumed_align=align
        )

    def tier_args():
        return (
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        )

    scratch_elements = max(
        fc1_cols * compile_rows,
        hidden_size * compile_rows,
        4 * 256 * moe_block_size * 256,
    )
    compile_args = (
        make_ptr(rotation_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
        tensor(cutlass_dtype, compile_rows * hidden_size),
        tensor(cutlass_dtype, compile_rows * hidden_size),
        *tier_args(),
        *tier_args(),
        tensor(cutlass_dtype, compile_rows * fc1_cols),
        tensor(cutlass_dtype, compile_rows * intermediate_size),
        tensor(fc2_cutlass_dtype, compile_rows * hidden_size),
        tensor(cutlass.Int32, compile_rows if direct_topk_routes else moe_block_size),
        tensor(
            cutlass.Int64 if route_ids_dtype == torch.int64 else cutlass.Int32,
            compile_rows,
        ),
        tensor(cutlass.Int32, 1),
        tensor(cutlass.Int32, 1, align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
        tensor(cutlass.Float32, scratch_elements),
        tensor(cutlass.Float32, scratch_elements),
        tensor(cutlass.Int32, 4 * 256 + 2),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int32(tier0_num_experts),
        Int32(tier1_num_experts),
        # FC2 counts are independent artifact data; trace with the FC1 values.
        Int32(tier0_num_experts),
        Int32(tier1_num_experts),
        1,
        1,
        current_cuda_stream(),
        # Gate-count trace placeholders (keyword-only, last in the signature);
        # real counts ride each launch.
        Int32(tier0_num_experts),
        Int32(tier1_num_experts),
        # Up-count trace placeholders; real counts ride each launch too.
        Int32(tier0_num_experts),
        Int32(tier1_num_experts),
        Int32(route_num_experts),
    )
    if use_fitq_ws_a8:
        fitq_out_dtype = (
            cutlass.Int64 if row_addresses
            else cutlass.BFloat16 if full_rotation_output_dtype == "bf16" else cutlass.Float32
        )
        compile_args = (
            *compile_args,
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int64 if row_addresses else fitq_out_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
            Int32(0),
        )
        if row_addresses:
            # FC2 route tables and rows, then the optional second FC2 token range (#623).
            compile_args = (
                *compile_args,
                *(make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4) for _ in range(3)),
                Int32(0),
                *(make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4) for _ in range(3)),
                make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(cutlass.Int64, 16, cute.AddressSpace.gmem, assumed_align=16),
            )
    elif fitq_ws_a16_fused_out:
        q_out_dtype = (
            cutlass.BFloat16 if full_rotation_output_dtype == "bf16" else cutlass.Float32
        )
        compile_args = (
            *compile_args,
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(q_out_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
        )
    if live_rows:
        compile_args = (
            *compile_args,
            make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = b12x_compile(
        kernel,
        *compile_args,
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.mixed_trellis_ws" if warp_specialized else "moe.w4a16.mixed_trellis",
            (
                getattr(kernel, "WS_ABI_VERSION", 0) * 1000 + W4A16MixedTrellisKernel.ABI_VERSION
            ),
            cache_key,
        ),
        dsl_compile_options=OptLevel(2),
    )
    result = MixedTrellisCompileResult(
        compiled=compiled,
        topk_sum=topk_sum,
        trellis_lut=_trellis256_execution_lut(
            torch.device("cuda", device), trellis_codebook
        ),
        size_m=int(size_m),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        top_k=int(top_k),
        tier0_num_experts=int(tier0_num_experts),
        tier1_num_experts=int(tier1_num_experts),
        tier0_bits=int(tier0_bits),
        tier1_bits=int(tier1_bits),
        trellis_codebook=trellis_codebook,
        fitq_srow_bytes=kernel.fitq_srow_bytes,
        tile_order=tile_order,
        fitq2_routed_layout=fitq2_routed_layout_tag(trellis_codebook, tile_order),
        fc1_tile_k=fc1_tile_k,
        fc1_tile_n=kernel.ws_tiles[0] if warp_specialized else fc1_tile_n,
        fc2_tile_k=fc2_tile_k,
        fc2_tile_n=kernel.ws_tiles[1] if warp_specialized else fc2_tile_n,
        moe_block_size=int(moe_block_size),
        fc2_moe_block_size=int(kernel.driver.fc2.moe_block_size),
        fc2_schedule_route_block_factor=int(
            kernel.driver.fc2.schedule_route_block_factor
        ),
        max_m_blocks=int(max_m_blocks),
        blocks_per_sm=int(kernel.blocks_per_sm),
        sms=int(sms),
        shared_memory_bytes=int(kernel.shared_words * 4),
        rotation_input_dtype=str(rotation_input_dtype),
        route_ids_dtype=route_ids_dtype,
        direct_topk_routes=direct_topk_routes,
        broadcast_suh=bool(broadcast_suh),
        broadcast_svh=bool(broadcast_svh),
        paired_boundary=paired_boundary,
        compact_weights=bool(compact_weights),
        fused_input_rotation=bool(fused_input_rotation) and not warp_specialized,
        warp_specialized=bool(warp_specialized),
        ws_prerotate=bool(getattr(kernel, "ws_prerotate", False)),
        input_format=str(input_format),
        row_addresses=bool(row_addresses),
        ws_input_stages=ws_input_stages,
        activations="a8" if a8_decode else activations,
        decode_schedule=decode_schedule,
        workspace_sms=workspace_sms,
        ws_side_claim=ws_side_claim,
        ws_claim_slot=("fc2_scratch" if use_fitq_ws_a8 else "workspace") if ws_side_claim else None,
        fitq_ws_a8_fused_reduce=bool(use_fitq_ws_a8),
        fitq_q_codes=fitq_q_codes,
        tier_keys=tuple(int(value) for value in bits),
        fitq_ws_a8_abi_version=int(kernel.WS_ABI_VERSION) if use_fitq_ws_a8 else 0,
        fitq_ws_a8_accum_bits=int(kernel.ws_accum_bits) if use_fitq_ws_a8 else 0,
        fitq_ws_a8_workspace_words=int(kernel.ws_workspace_words) if use_fitq_ws_a8 else 0,
        fitq_ws_a8_tok_exp_off=int(kernel.ws_tok_exp_off) if use_fitq_ws_a8 else 0,
        fitq_ws_a8_prerotate=bool(kernel.ws_prerotate_a8) if use_fitq_ws_a8 else False,
        fitq_ws_a8_in_kernel_finalize=bool(kernel.ws_fc2_in_kernel_finalize) if use_fitq_ws_a8 else False,
        fitq_ws_a8_shared_rotation=bool(kernel.ws_shared_rot) if use_fitq_ws_a8 else False,
        fitq_ws_a16_fused_out=bool(fitq_ws_a16_fused_out),
        fitq_ws_a16_af_workspace_words=(
            int(kernel.ws_fc2_arrive_words) if fitq_ws_a16_fused_out else 0
        ),
        activation=activation,
        fc2_dtype=fc2_dtype,
        fitq_ws_a8_fc2_split_rows=int(kernel.ws_fc2_split_rows) if use_fitq_ws_a8 else 0,
        live_rows=bool(live_rows),
        v41_mul1_fc1_split_k=int(kernel.fc1_split_k) if use_v41_mul1_decode else 1,
        v41_mul1_fc2_scratch_bytes=(
            int(kernel.fc2_scratch_min_bytes) if use_v41_mul1_decode else 0
        ),
        v41_mul1_inline_route_pack=bool(use_v41_mul1_decode),
        fitq_a8_decode=a8_decode,
    )
    _CACHE[cache_key] = result
    return result


def compile_mixed_trellis3(
    *,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    tier0_num_experts: int,
    tier1_num_experts: int,
    tier2_num_experts: int,
    top_k: int,
    max_m_blocks: int,
    sms: int,
    max_shared_mem: int,
    force_tile_config: tuple[int, int, int, int],
    tier0_bits: int = 3,
    tier1_bits: int = 4,
    tier2_bits: int = 5,
    trellis_codebook: str | int = MCG,
    swiglu_limit: float | None = None,
    activation: str = "silu",
    moe_block_size: int = 8,
    rotation_input_dtype: str = "bf16",
    full_rotation_output_dtype: str = "fp32",
    route_ids_dtype: torch.dtype = torch.int32,
    broadcast_suh: bool = False,
    broadcast_svh: bool = False,
    route_num_experts: int | None = None,
    workspace_sms: int | None = None,
    decode_schedule: str | None = None,
    tile_order: str | None = None,
    fitq_n64_major: bool | None = None,
) -> MixedTrellis3CompileResult:
    """Compile the dedicated three-bitrate cooperative Trellis grid."""

    tile_order = normalize_fitq2_tile_order(tile_order, fitq_n64_major=fitq_n64_major)
    if tile_order != FITQ2_TILE_ORDER_INPUT_MAJOR:
        raise ValueError(
            f"three-tier mixed Trellis does not support tile_order={tile_order!r}"
        )

    if not is_gated_moe_activation(normalize_moe_activation(activation)):
        raise ValueError("three-tier mixed Trellis requires a gated activation")
    schedule = parse_decode_schedule(decode_schedule)
    if schedule is not None and (schedule.fc1_prefetch_k_tiles or schedule.fc2_prefetch_k_tiles or schedule.phase_prefetch):
        raise ValueError("multi-tier decode schedules support evict-first only")

    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("mixed Trellis route IDs must be int32 or int64")
    if int(size_m) * int(top_k) > torch.iinfo(torch.int32).max:
        raise ValueError("mixed Trellis routed-row count must fit in int32")
    trellis_codebook, bits = _normalize_mixed_trellis_format(
        trellis_codebook,
        (tier0_bits, tier1_bits, tier2_bits),
    )
    counts = tuple(
        int(value)
        for value in (
            tier0_num_experts,
            tier1_num_experts,
            tier2_num_experts,
        )
    )
    if any(value <= 0 or value > _MAX_TIER_EXPERTS for value in counts):
        raise ValueError(
            "three-tier mixed Trellis requires each tier to contain 1..1024 slots"
        )
    fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = (
        int(value) for value in force_tile_config
    )
    # The whole-tile scheduler gives one CTA the complete K reduction, so K64
    # does not use the retired cross-CTA partial-reduction path.
    total_experts = sum(counts)
    if route_num_experts is None:
        route_num_experts = total_experts
    route_num_experts = int(route_num_experts)
    descriptor_bits = _descriptor_bits(route_num_experts)
    def make_kernel(
        num_experts: int,
        trellis_bits: int,
        *,
        grouped_m8_fc2: bool,
    ) -> W4A16FusedMoeKernel:
        return W4A16FusedMoeKernel(
            size_m=size_m,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            activation=activation,
            swiglu_limit=swiglu_limit,
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            fc1_tile_n=fc1_tile_n,
            fc1_tile_k=fc1_tile_k,
            fc2_tile_n=fc2_tile_n,
            fc2_tile_k=fc2_tile_k,
            moe_block_size=moe_block_size,
            max_m_blocks=max_m_blocks,
            fc2_moe_block_size=(8 if grouped_m8_fc2 else moe_block_size),
            fc2_schedule_route_block_factor=(2 if grouped_m8_fc2 else 1),
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=trellis_bits,
            trellis_codebook=trellis_codebook,
            intermediate_rotation=True,
            full_rotation=True,
            workspace_sms=workspace_sms,
            rotation_input_dtype=rotation_input_dtype,
            broadcast_suh=broadcast_suh,
            schedule_whole_tiles=True,
            **({} if schedule is None else schedule.kernel_options()),
        )

    def build_kernel(grouped_m8_fc2: bool) -> W4A16MixedTrellis3Kernel:
        common = {"grouped_m8_fc2": grouped_m8_fc2}
        return W4A16MixedTrellis3Kernel(
            driver=make_kernel(total_experts, bits[0], **common),
            tier0=make_kernel(counts[0], bits[0], **common),
            tier1=make_kernel(counts[1], bits[1], **common),
            tier2=make_kernel(counts[2], bits[2], **common),
            descriptor_bits=descriptor_bits,
        )

    kernel = _select_mixed_fc2_kernel(
        build_kernel,
        moe_block_size=moe_block_size,
        max_shared_mem=max_shared_mem,
    )
    if kernel.shared_words * 4 > int(max_shared_mem):
        raise ValueError(
            "mixed Trellis shared-memory requirement exceeds the device limit: "
            f"required={kernel.shared_words * 4} limit={int(max_shared_mem)}"
        )
    device = int(torch.cuda.current_device())
    cache_key = (
        "mixed_trellis3",
        device,
        kernel.__cache_key__,
        str(route_ids_dtype),
        int(size_m),
        int(max_m_blocks),
    )
    topk_sum = compile_w4a16_topk_sum(
        m=size_m,
        topk=top_k,
        hidden_size=hidden_size,
        element_dtype="fp16",
        full_rotation=True,
        full_rotation_output_dtype=full_rotation_output_dtype,
        num_experts=total_experts,
        route_num_experts=route_num_experts,
        route_ids_dtype=route_ids_dtype,
        use_expert_map=True,
        broadcast_svh=broadcast_svh,
    )
    decode_schedule = None if schedule is None else schedule.canonical()
    cached = _CACHE3.get(cache_key)
    if cached is not None:
        return replace(
            cached,
            topk_sum=topk_sum,
            tier0_num_experts=counts[0],
            tier1_num_experts=counts[1],
            tier2_num_experts=counts[2],
            sms=int(sms),
            broadcast_suh=bool(broadcast_suh),
            broadcast_svh=bool(broadcast_svh),
            decode_schedule=decode_schedule,
        )

    compile_m = _fake_m_for_specialization(size_m)
    compile_rows = compile_m * top_k
    fc1_cols = 2 * intermediate_size
    cutlass_dtype = cutlass.Float16
    rotation_dtype = _cutlass_element_dtype(rotation_input_dtype)

    def tensor(dtype, elements: int, *, align: int = 16):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (max(int(elements), 1),), assumed_align=align
        )

    def tier_args():
        return (
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        )

    scratch_elements = max(
        fc1_cols * compile_rows,
        hidden_size * compile_rows,
        4 * 256 * moe_block_size * 256,
    )
    compile_args = (
        make_ptr(rotation_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
        tensor(cutlass_dtype, compile_rows * hidden_size),
        tensor(cutlass_dtype, compile_rows * hidden_size),
        *tier_args(),
        *tier_args(),
        *tier_args(),
        tensor(cutlass_dtype, compile_rows * fc1_cols),
        tensor(cutlass_dtype, compile_rows * intermediate_size),
        tensor(cutlass_dtype, compile_rows * hidden_size),
        tensor(cutlass.Int32, moe_block_size),
        tensor(cutlass.Int32, 1),
        tensor(cutlass.Int32, 1, align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
        tensor(cutlass.Float32, scratch_elements),
        tensor(cutlass.Float32, scratch_elements),
        tensor(cutlass.Int32, 4 * 256 + 2),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int32(counts[0]),
        Int32(counts[1]),
        Int32(counts[2]),
        Int32(counts[0]),
        Int32(counts[1]),
        Int32(counts[2]),
        1,
        1,
        current_cuda_stream(),
        Int32(counts[0]),
        Int32(counts[1]),
        Int32(counts[2]),
        Int32(counts[0]),
        Int32(counts[1]),
        Int32(counts[2]),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = b12x_compile(
        kernel,
        *compile_args,
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.mixed_trellis3",
            W4A16MixedTrellis3Kernel.ABI_VERSION,
            cache_key,
        ),
        dsl_compile_options=OptLevel(2),
    )
    result = MixedTrellis3CompileResult(
        compiled=compiled,
        topk_sum=topk_sum,
        trellis_lut=_trellis256_execution_lut(
            torch.device("cuda", device), trellis_codebook
        ),
        size_m=int(size_m),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        top_k=int(top_k),
        tier0_num_experts=counts[0],
        tier1_num_experts=counts[1],
        tier2_num_experts=counts[2],
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        tier2_bits=bits[2],
        trellis_codebook=trellis_codebook,
        fitq2_routed_layout=fitq2_routed_layout_tag(
            trellis_codebook, FITQ2_TILE_ORDER_INPUT_MAJOR
        ),
        fc1_tile_k=fc1_tile_k,
        fc1_tile_n=fc1_tile_n,
        fc2_tile_k=fc2_tile_k,
        fc2_tile_n=fc2_tile_n,
        moe_block_size=int(moe_block_size),
        fc2_moe_block_size=int(kernel.driver.fc2.moe_block_size),
        fc2_schedule_route_block_factor=int(
            kernel.driver.fc2.schedule_route_block_factor
        ),
        max_m_blocks=int(max_m_blocks),
        blocks_per_sm=int(kernel.blocks_per_sm),
        sms=int(sms),
        shared_memory_bytes=int(kernel.shared_words * 4),
        rotation_input_dtype=str(rotation_input_dtype),
        route_ids_dtype=route_ids_dtype,
        direct_topk_routes=False,
        broadcast_suh=bool(broadcast_suh),
        broadcast_svh=bool(broadcast_svh),
        workspace_sms=workspace_sms,
        decode_schedule=decode_schedule,
    )
    _CACHE3[cache_key] = result
    return result


def _fitq_ws_a8_fc2_split_tables(launch) -> tuple[int, int, int]:
    """Half-wave FC2 route tables: (packed slots, route blocks, int32 words for both halves)."""
    if not launch.fitq_ws_a8_fc2_split_rows:
        return 0, 0, 0
    _, slots, blocks = route_pack_capacity(
        _fitq_ws_a8_fc2_split_point(launch.size_m) * launch.top_k, launch.moe_block_size,
        int(launch.topk_sum.route_num_experts), topk=launch.top_k)
    return slots, blocks, 2 * (64 + ((blocks + 63) & ~63) + ((slots + 63) & ~63))


def _fitq_ws_a8_fc2_split_point(rows: int) -> int:
    """First row of the second FC2 token range (even: the reply table stays 16B aligned)."""
    return ((int(rows) + 1) // 2 + 1) & ~1


def _fitq_ws_a8_scratch_contract(launch, rows: int, sms: int) -> FitqWsA8ScratchContract:
    routes = rows * launch.top_k
    rot_rows = rows if launch.broadcast_suh else routes
    is_gated = is_gated_moe_activation(getattr(launch, "activation", "silu"))
    projections = 1 if (launch.fitq_ws_a8_shared_rotation or not is_gated) else 2
    rot_bytes = rot_rows * launch.hidden_size * projections if launch.fitq_ws_a8_prerotate else 0
    return FitqWsA8ScratchContract(
        abi_version=launch.fitq_ws_a8_abi_version,
        schedule="fused",
        capacity_rows=routes,
        hidden_size=launch.hidden_size,
        intermediate_size=launch.intermediate_size,
        accum_bits=launch.fitq_ws_a8_accum_bits,
        workspace_words=max(max(4, launch.blocks_per_sm) * sms + 256, launch.fitq_ws_a8_workspace_words),
        tok_exp_off=launch.fitq_ws_a8_tok_exp_off,
        activated_stride_bytes=(launch.intermediate_size + launch.intermediate_size // 16 + 15) & ~15,
        fc1_rot_bytes=rot_bytes,
        fc1_meta_bytes=rot_bytes // 16,
        fc2_alias_mode="none",
    )


def _make_mixed_trellis_buffers(
    launch: MixedTrellisCompileResult | MixedTrellis3CompileResult,
    *,
    device: torch.device,
    sms: int,
    route_num_experts: int,
) -> MixedTrellisBuffers:
    if launch.workspace_sms is not None:
        if int(sms) > int(launch.workspace_sms):
            raise ValueError("mixed Trellis workspace SM capacity is smaller than the device")
        sms = int(launch.workspace_sms)
    capacity_rows = launch.size_m * launch.top_k
    route_slots = (
        capacity_rows
        if launch.direct_topk_routes
        else max_packed_route_slots(
            capacity_rows, launch.moe_block_size, route_num_experts
        )
    )
    route_blocks = (
        capacity_rows
        if launch.direct_topk_routes
        else (route_slots + launch.moe_block_size - 1) // launch.moe_block_size
    )
    if route_blocks > launch.max_m_blocks:
        raise ValueError(
            "mixed Trellis route buffers require "
            f"{route_blocks} blocks, but the launch was compiled for "
            f"{launch.max_m_blocks}"
        )
    is_gated = is_gated_moe_activation(getattr(launch, "activation", "silu"))
    fc2_dtype = getattr(launch, "fc2_dtype", "fp16")
    fc1_cols = (2 if is_gated else 1) * launch.intermediate_size
    if getattr(launch, "fitq_ws_a8_fused_reduce", False):
        if launch.row_addresses:
            return make_mixed_trellis_segment_buffers(launch, rows=launch.size_m, device=device, sms=sms)
        contract = _fitq_ws_a8_scratch_contract(launch, launch.size_m, sms)
        workspace = torch.zeros(contract.workspace_words, dtype=torch.int32, device=device)
        rot_rows = launch.size_m if launch.broadcast_suh else capacity_rows
        rot_shape = (rot_rows, contract.fc1_rot_bytes // (2 * rot_rows)) if contract.fc1_rot_bytes else (8,)
        meta_shape = (rot_rows, contract.fc1_meta_bytes // (2 * rot_rows)) if contract.fc1_meta_bytes else (8,)
        rotation_gate = torch.empty(rot_shape, dtype=torch.float16, device=device)
        rotation_up = rotation_gate
        fc1_buf = torch.empty(meta_shape, dtype=torch.float16, device=device)
        fc2_buf = torch.empty((8,), dtype=torch.float16, device=device)
        act_row_u16 = contract.activated_stride_bytes // 2
        return MixedTrellisBuffers(
            rotation_gate=rotation_gate,
            rotation_up=rotation_up,
            fc1=fc1_buf,
            activated=torch.empty(
                (capacity_rows, act_row_u16),
                dtype=torch.float16,
                device=device,
            ),
            fc2=fc2_buf,
            output=torch.empty(
                (launch.size_m, launch.hidden_size),
                dtype=(
                    torch.bfloat16
                    if launch.topk_sum.full_rotation_output_dtype == "bf16"
                    else torch.float32
                ),
                device=device,
            ),
            packed_route_indices=torch.empty(route_slots, dtype=torch.int32, device=device),
            block_expert_ids=torch.empty(route_blocks, dtype=torch.int32, device=device),
            packed_route_count=torch.empty(1, dtype=torch.int32, device=device),
            expert_offsets=torch.empty(
                route_num_experts + 1, dtype=torch.int32, device=device
            ),
            expert_counts=torch.empty(route_num_experts, dtype=torch.int32, device=device),
            fc1_scratch=torch.empty((4,), dtype=torch.float32, device=device),
            fc2_scratch=torch.empty((4,), dtype=torch.float32, device=device),
            workspace=workspace,
            ws_a8_contract=contract,
        )
    # FC1 consumes rotation_gate before the grid-wide activation barrier. FC2
    # starts only after that barrier, so its output can safely reuse the same
    # storage without changing either phase's tensor layout.
    rotation_gate = torch.empty(
        (capacity_rows, launch.hidden_size), dtype=torch.float16, device=device
    )
    # A fused FC1 input rotation (and the warp-specialized kernels, which
    # rotate FC1 inputs in shared memory) never write or read the per-route
    # up copy; the gate buffer then only backs the FC2 output.
    rotation_up = rotation_gate
    if is_gated and not (
        getattr(launch, "fused_input_rotation", False)
        or (getattr(launch, "warp_specialized", False)
            and not getattr(launch, "ws_prerotate", False))
    ):
        rotation_up = torch.empty(
            (capacity_rows, launch.hidden_size), dtype=torch.float16, device=device
        )
    if fc2_dtype == "bf16":
        fc2 = rotation_gate.view(torch.bfloat16)
        allocation_owners: dict[str, str] | None = {"fc2": "rotation_gate"}
    else:
        fc2 = rotation_gate
        allocation_owners = None
    v41_fc1_split_k = int(getattr(launch, "v41_mul1_fc1_split_k", 1))
    v41_fc2_scratch_bytes = int(getattr(launch, "v41_mul1_fc2_scratch_bytes", 0))
    if v41_fc2_scratch_bytes > 0:
        fc1_buf = torch.empty(
            (v41_fc1_split_k * capacity_rows, fc1_cols), dtype=torch.float16, device=device
        )
        fc1_scratch_buf = torch.empty((4,), dtype=torch.float32, device=device)
        fc2_scratch_buf = torch.empty(
            (max(v41_fc2_scratch_bytes // 4, 4),), dtype=torch.float32, device=device
        )
    else:
        fc1_buf = torch.empty((capacity_rows, fc1_cols), dtype=torch.float16, device=device)
        fc1_scratch_buf = torch.empty(
            packed_gemm_scratch_elements(
                size_n=fc1_cols,
                route_slots=route_slots,
                moe_block_size=launch.moe_block_size,
                sms=sms,
            ),
            dtype=torch.float32,
            device=device,
        )
        fc2_scratch_buf = torch.empty(
            packed_gemm_scratch_elements(
                size_n=launch.hidden_size,
                route_slots=route_slots,
                moe_block_size=launch.moe_block_size,
                sms=sms,
            ),
            dtype=torch.float32,
            device=device,
        )
    buf = MixedTrellisBuffers(
        rotation_gate=rotation_gate,
        rotation_up=rotation_up,
        fc1=fc1_buf,
        activated=torch.empty(
            (capacity_rows, launch.intermediate_size),
            dtype=torch.float16,
            device=device,
        ),
        fc2=fc2,
        output=torch.empty(
            (launch.size_m,) if launch.row_addresses else (launch.size_m, launch.hidden_size),
            dtype=(
                torch.int64 if launch.row_addresses else (
                    torch.bfloat16 if launch.topk_sum.full_rotation_output_dtype == "bf16"
                    else torch.float32
                )
            ),
            device=device,
        ),
        packed_route_indices=torch.empty(route_slots, dtype=torch.int32, device=device),
        block_expert_ids=torch.empty(route_blocks, dtype=torch.int32, device=device),
        packed_route_count=torch.empty(1, dtype=torch.int32, device=device),
        expert_offsets=torch.empty(
            route_num_experts + 1, dtype=torch.int32, device=device
        ),
        expert_counts=torch.empty(route_num_experts, dtype=torch.int32, device=device),
        fc1_scratch=fc1_scratch_buf,
        fc2_scratch=fc2_scratch_buf,
        workspace=torch.zeros(
            max(
                sms * 4,
                launch.blocks_per_sm * sms,
                int(getattr(launch, "fitq_ws_a16_af_workspace_words", 0)),
                int(getattr(launch, "ws_side_claim", 0)) // 4,  # +2 counter words below
            )
            + 2,
            dtype=torch.int32,
            device=device,
        ),
    )
    if allocation_owners is not None:
        buf._allocation_owners = allocation_owners
    return buf


def mixed_trellis_segment_scratch_regions(
    launch: MixedTrellisCompileResult, *, rows: int, sms: int,
) -> dict[str, int]:
    """Ordered byte counts for a segment arena with 256-byte region alignment."""
    from .host import exl3_ws_segment_scratch_regions

    if not launch.row_addresses or not launch.warp_specialized or launch.ws_prerotate:
        raise ValueError("segment buffers require row-address WS without A16 prerotation")
    if launch.workspace_sms is not None and sms > launch.workspace_sms:
        raise ValueError("mixed Trellis workspace SM capacity is smaller than the device")
    sms = int(launch.workspace_sms or sms)
    regions = exl3_ws_segment_scratch_regions(
        rows=rows, maximum=launch.size_m, hidden=launch.hidden_size,
        intermediate=launch.intermediate_size, topk=launch.top_k,
        experts=int(launch.topk_sum.route_num_experts), block=launch.moe_block_size,
        max_m_blocks=launch.max_m_blocks, sms=sms)
    if launch.fitq_ws_a8_fused_reduce:
        spec = _fitq_ws_a8_scratch_contract(launch, rows, sms)
        # FC2 writes to its fixed-stride accumulator ring. Only the rotation,
        # metadata, activation and output address table shrink with live rows.
        regions.update(rotation_gate=max(16, spec.fc1_rot_bytes), fc1=max(16, spec.fc1_meta_bytes),
                       activated=spec.capacity_rows * spec.activated_stride_bytes,
                       workspace=4 * spec.workspace_words,
                       fc2=max(16, 4 * _fitq_ws_a8_fc2_split_tables(launch)[2]))
    return regions


def make_mixed_trellis_segment_buffers(
    launch: MixedTrellisCompileResult, *, rows: int, device: torch.device, sms: int,
    scratch: torch.Tensor | None = None,
) -> MixedTrellisBuffers:
    """Bind a live-sized WS row-address arena; the caller retains its backing.

    Graph replay must retain this arena and both external address tables until
    queued GPU work drains. No allocation happens when ``scratch`` is supplied.
    """
    regions = mixed_trellis_segment_scratch_regions(launch, rows=rows, sms=sms)
    total = sum((n + 255) & ~255 for n in regions.values())
    if scratch is None:
        scratch = torch.empty(total, dtype=torch.uint8, device=device)
    if (scratch.dtype != torch.uint8 or scratch.device != torch.device(device)
            or not scratch.is_contiguous() or scratch.numel() < total
            or scratch.data_ptr() % 256):
        raise ValueError("EXL3 segment scratch must be contiguous, 256B-aligned uint8 with sufficient bytes")
    tensors = {}
    offset = 0
    routes = rows * launch.top_k
    shapes = dict(rotation_gate=(routes, launch.hidden_size),
                  fc1=(routes, 2 * launch.intermediate_size),
                  activated=(routes, launch.intermediate_size))
    if launch.fitq_ws_a8_fused_reduce:
        spec = _fitq_ws_a8_scratch_contract(launch, rows, launch.workspace_sms or sms)
        tensors["ws_a8_contract"] = spec
        shapes = dict(rotation_gate=(-1,), fc1=(-1,), fc2=(-1,),
                      activated=(routes, spec.activated_stride_bytes // 2))
    for name, size in regions.items():
        dtype = (torch.float16 if name in shapes else torch.int64 if name == "output"
                 else torch.float32 if name.endswith("scratch") else torch.int32)
        view = scratch[offset:offset + size].view(dtype)
        tensors[name] = view.reshape(shapes[name]) if name in shapes else view
        offset += (size + 255) & ~255
    tensors["workspace"].zero_()
    tensors["rotation_up"] = tensors["rotation_gate"]
    if not launch.fitq_ws_a8_fused_reduce:
        tensors["fc2"] = tensors["rotation_gate"]
    return MixedTrellisBuffers(**tensors)


def make_mixed_trellis_buffers(
    launch: MixedTrellisCompileResult,
    *,
    device: torch.device,
    sms: int,
) -> MixedTrellisBuffers:
    return _make_mixed_trellis_buffers(
        launch,
        device=device,
        sms=sms,
        route_num_experts=int(launch.topk_sum.route_num_experts),
    )


def make_mixed_trellis3_buffers(
    launch: MixedTrellis3CompileResult,
    *,
    device: torch.device,
    sms: int,
) -> MixedTrellisBuffers:
    return _make_mixed_trellis_buffers(
        launch,
        device=device,
        sms=sms,
        route_num_experts=int(launch.topk_sum.route_num_experts),
    )


def build_ordered_maps(
    tier0_num_experts: int,
    tier1_num_experts: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    tier0_num_experts = int(tier0_num_experts)
    tier1_num_experts = int(tier1_num_experts)
    return build_tiered_maps(
        range(tier0_num_experts),
        range(tier0_num_experts, tier0_num_experts + tier1_num_experts),
        device=device,
    )


def build_tiered_maps(
    tier0_global_ids: Sequence[int],
    tier1_global_ids: Sequence[int],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build immutable route and descriptor maps for one mixed expert layer."""

    tier0_ids = tuple(int(expert_id) for expert_id in tier0_global_ids)
    tier1_ids = tuple(int(expert_id) for expert_id in tier1_global_ids)
    if any(len(ids) > _MAX_TIER_EXPERTS for ids in (tier0_ids, tier1_ids)):
        raise ValueError(
            f"each mixed Trellis tier supports at most {_MAX_TIER_EXPERTS} experts"
        )
    total = len(tier0_ids) + len(tier1_ids)
    descriptor_bits = _descriptor_bits(total)
    if sorted((*tier0_ids, *tier1_ids)) != list(range(total)):
        raise ValueError(
            f"mixed Trellis tier ids must be a disjoint partition of [0, {total})"
        )
    global_to_combined_host = [-1] * total
    for local_id, global_id in enumerate(tier0_ids):
        global_to_combined_host[global_id] = local_id
    for local_id, global_id in enumerate(tier1_ids):
        global_to_combined_host[global_id] = len(tier0_ids) + local_id
    global_to_combined = torch.tensor(
        global_to_combined_host, dtype=torch.int32, device=device
    )
    descriptor_row = torch.tensor(
        [
            *range(len(tier0_ids)),
            *((1 << descriptor_bits) | i for i in range(len(tier1_ids))),
        ],
        dtype=torch.int32,
        device=device,
    )
    # The descriptor table carries one row per projection (gate, up, down).
    # Per-expert tiering is the degenerate case where all three rows are
    # identical, reproducing single-row behaviour bit-for-bit.
    descriptor = descriptor_row.repeat(3).contiguous()
    # Preserve the per-tier gate/up counts and down-local limits encoded by the
    # descriptor so binding can reject a mismatched storage contract without a
    # device synchronization. Per-expert tiering has gate == up == down == the
    # tier partition.
    counts = (len(tier0_ids), len(tier1_ids))
    descriptor._mt_projection_counts = (counts, counts)
    descriptor._mt_fc2_limits = counts
    return global_to_combined, descriptor


def build_projection_tiered_maps(
    gate_tiers: Sequence[int] | None,
    up_tiers: Sequence[int],
    down_tiers: Sequence[int],
    *,
    tier_slots: Sequence[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build route and projection descriptors for a mixed-bitrate MoE layer.

    Each projection argument contains one tier ID per global expert. A global
    expert may use different tiers for gate, up, and down projections, so the
    route map remains an identity map and the descriptor rows carry all tier
    and tier-local slot information. Pass ``gate_tiers=None`` for ungated
    experts (filling the gate descriptor row with ``-1``).

    Returns ``(global_to_combined, descriptor_map)``. ``descriptor_map`` is a
    contiguous ``int32[3 * sum(tier_slots)]`` tensor laid out as gate, up, and
    down rows. A populated entry encodes
    ``(tier << bits) | tier_local_index`` (9 bits through E512, otherwise 10);
    unused padded slots contain ``-1``.
    """

    up_tuple = tuple(int(t) for t in up_tiers)
    down_tuple = tuple(int(t) for t in down_tiers)
    gate_tuple = None if gate_tiers is None else tuple(int(t) for t in gate_tiers)
    projections = (
        ("gate", gate_tuple),
        ("up", up_tuple),
        ("down", down_tuple),
    )
    slots = tuple(int(value) for value in tier_slots)
    if len(slots) not in (2, 3):
        raise ValueError(
            "mixed Trellis tier_slots must contain exactly two or three counts"
        )
    num_experts = len(up_tuple)
    descriptor_bits = _descriptor_bits(num_experts)
    max_tier_experts = 1 << descriptor_bits
    if any(value < 0 or value > max_tier_experts for value in slots):
        raise ValueError(
            "mixed Trellis tier slots must be in "
            f"[0, {max_tier_experts}]"
        )
    rows: list[int] = []
    projection_counts: list[tuple[int, ...]] = []
    for name, tiers in projections:
        if tiers is None:
            projection_counts.append(tuple(0 for _ in slots))
            rows.extend([-1] * num_experts)
            continue
        if len(tiers) != num_experts:
            raise ValueError(
                "mixed Trellis projection tier lists must agree on expert count: "
                f"{name} has {len(tiers)}, expected {num_experts}"
            )
        if any(t < 0 or t >= len(slots) for t in tiers):
            raise ValueError(
                f"mixed Trellis {name} tier ids must be in [0, {len(slots)})"
            )
        counters = [0] * len(slots)
        row = []
        for tier in tiers:
            local = counters[tier]
            counters[tier] += 1
            if local >= max_tier_experts:
                raise ValueError(
                    f"mixed Trellis {name} tier {tier} exceeds "
                    f"{_MAX_TIER_EXPERTS} experts"
                )
            row.append((tier << descriptor_bits) | local)
        projection_counts.append(tuple(counters))
        rows.extend(row)
    # The launch sizes the descriptor namespace as the sum of the tier slot
    # counts. A tier slot is max(gate_count, up_count), so with per-projection
    # tiering that sum can exceed the real expert count. Routing remains a
    # separate, exact-size namespace; only the descriptor rows are padded.
    required_fc1 = tuple(
        max(projection_counts[0][tier], projection_counts[1][tier])
        for tier in range(len(slots))
    )
    if any(slots[tier] < required_fc1[tier] for tier in range(len(slots))):
        raise ValueError(
            "mixed Trellis tier slots cannot address all gate/up locals: "
            f"slots={slots}, required={required_fc1}"
        )
    stride = sum(slots)
    if stride < num_experts:
        raise ValueError(
            f"mixed Trellis tier slots ({stride}) cannot address {num_experts} experts"
        )
    global_to_combined = torch.arange(num_experts, dtype=torch.int32, device=device)
    descriptor = torch.full((3 * stride,), -1, dtype=torch.int32, device=device)
    for row_index in range(3):
        base = row_index * num_experts
        descriptor[row_index * stride : row_index * stride + num_experts] = (
            torch.tensor(
                rows[base : base + num_experts], dtype=torch.int32, device=device
            )
        )
    # Preserve the gate/up counts and down-local limits encoded by the
    # descriptor so binding can reject a mismatched storage contract without a
    # device synchronization.
    descriptor._mt_projection_counts = (
        projection_counts[0],
        projection_counts[1],
    )
    descriptor._mt_fc2_limits = projection_counts[2]
    return global_to_combined, descriptor


def _check_descriptor_projection_counts(
    descriptor_map: torch.Tensor,
    total_experts: int,
    *,
    gate_counts: tuple[int, ...],
    up_counts: tuple[int, ...],
    fc2_counts: tuple[int, ...] | None = None,
    descriptor_bits: int = 9,
) -> None:
    """Fail closed when launch counts disagree with the descriptor map.

    The device dispatch bounds gate/up/down locals by the launch counts, so a
    descriptor entry at or beyond its projection's count is silently skipped
    and the corresponding projection output stays zero (or, if bounds were
    inflated, would address past physical storage). The in-tree builders
    publish the counts and down-local limits their descriptor encodes;
    descriptors from other producers pay one host copy here, memoized on the
    tensor, so steady-state launches never synchronize.
    """

    tier_count = len(gate_counts)
    encoded = getattr(descriptor_map, "_mt_projection_counts", None)
    down_limits = getattr(descriptor_map, "_mt_fc2_limits", None)
    need_gate_up = encoded is None
    need_down = fc2_counts is not None and down_limits is None
    if need_gate_up or need_down:
        rows = (
            descriptor_map.detach()
            .cpu()
            .reshape(-1)[: 3 * total_experts]
            .view(3, total_experts)
        )
        local_mask = (1 << descriptor_bits) - 1
        if need_gate_up:
            derived = []
            for row in rows[:2]:
                live = row[row >= 0]
                encoded_tiers = live >> descriptor_bits
                if bool((encoded_tiers >= tier_count).any()):
                    raise ValueError(
                        "mixed Trellis descriptor contains a tier outside the "
                        f"launch range [0, {tier_count})"
                    )
                derived.append(
                    tuple(
                        int((encoded_tiers == tier).sum())
                        for tier in range(tier_count)
                    )
                )
            encoded = (tuple(derived[0]), tuple(derived[1]))
            descriptor_map._mt_projection_counts = encoded
        if down_limits is None:
            live_down = rows[2][rows[2] >= 0]
            down_tiers = live_down >> descriptor_bits
            if bool((down_tiers >= tier_count).any()):
                raise ValueError(
                    "mixed Trellis descriptor contains a tier outside the "
                    f"launch range [0, {tier_count})"
                )
            down_locals = live_down & local_mask
            down_limits = tuple(
                int(down_locals[down_tiers == tier].max().item()) + 1
                if bool((down_tiers == tier).any())
                else 0
                for tier in range(tier_count)
            )
            descriptor_map._mt_fc2_limits = down_limits
    expected_gate = tuple(int(value) for value in encoded[0])
    expected_up = tuple(int(value) for value in encoded[1])
    got_gate = tuple(int(value) for value in gate_counts)
    got_up = tuple(int(value) for value in up_counts)
    if got_gate != expected_gate or got_up != expected_up:
        raise ValueError(
            "mixed Trellis projection counts disagree with the descriptor "
            f"map: gate {got_gate} vs encoded {expected_gate}, up {got_up} "
            f"vs encoded {expected_up}"
        )
    if fc2_counts is not None:
        got_fc2 = tuple(int(value) for value in fc2_counts)
        if len(got_fc2) != tier_count:
            raise ValueError(
                f"mixed Trellis fc2_counts must contain {tier_count} counts, got {got_fc2}"
            )
        expected_down_limits = tuple(int(value) for value in down_limits)
        if len(expected_down_limits) != tier_count or any(
            limit < 0 or limit > count
            for limit, count in zip(expected_down_limits, got_fc2, strict=True)
        ):
            raise ValueError(
                "mixed Trellis down-projection descriptor locals exceed "
                f"physical W2 expert counts: required {expected_down_limits} "
                f"vs physical {got_fc2}"
            )


def _require_capture_safe_descriptor_metadata(
    descriptor_map: torch.Tensor,
) -> None:
    if torch.cuda.is_current_stream_capturing() and (
        getattr(descriptor_map, "_mt_projection_counts", None) is None
        or getattr(descriptor_map, "_mt_fc2_limits", None) is None
    ):
        raise RuntimeError(
            "mixed Trellis capture-time binding requires descriptor projection "
            "counts prepared on the host"
        )


def combine_trellis_rotations(
    tier0: MixedTrellisTier,
    tier1: MixedTrellisTier,
    *additional_tiers: MixedTrellisTier,
) -> MixedTrellisRotations:
    """Materialize one tier-ordered table set once during model preparation."""
    tiers = (tier0, tier1, *additional_tiers)
    gate_suh = (
        None
        if any(tier.gate_suh is None for tier in tiers)
        else torch.cat(tuple(tier.gate_suh for tier in tiers), dim=0).contiguous()
    )
    return MixedTrellisRotations(
        intermediate=torch.cat(
            tuple(tier.intermediate_rotations for tier in tiers), dim=0
        ).contiguous(),
        gate_suh=gate_suh,
        up_suh=torch.cat(tuple(tier.up_suh for tier in tiers), dim=0).contiguous(),
        down_svh=torch.cat(tuple(tier.down_svh for tier in tiers), dim=0).contiguous(),
    )


def fitq_row_scale_table(
    row_scales: Sequence[torch.Tensor], *, device: torch.device, dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """One tier's FITQ row-scale table: its ``fitq_srow`` vectors, concatenated.

    Payload order: for FC1 every gate projection then every up projection of
    the tier (the tight ``[gate | up]`` W13 planes), for FC2 every down
    projection. It binds to the tier's global-scale slot; the kernels multiply
    each FP32 accumulator by ``fp32(fitq_srow) * unit / 2`` of its column before
    the FP16 store, ahead of the output Hadamard. An empty tier binds an empty
    table.
    """
    if dtype is None:
        dtype = row_scales[0].dtype if row_scales else torch.float16
    if dtype not in (torch.float16, torch.float32) or any(s.dtype != dtype for s in row_scales):
        raise ValueError("fitq_srow must be uniformly FP16 or FP32")
    if not row_scales:
        return torch.empty(0, dtype=dtype, device=device)
    return torch.cat([s.reshape(-1).to(device) for s in row_scales]).contiguous()


def fitq_q_unit_factor(unit: float) -> float:
    """The FP32 factor a Q code tier's kernels apply, ``fp32(unit) / 2`` rounded to FP32, as written into
    the bound row-scale table's header. It must be positive and finite: a unit whose halved FP32 value
    rounds to zero (or overflows) would silently zero (or poison) every output of the tier."""
    half_unit = float((torch.tensor(float(unit), dtype=torch.float32) * 0.5).item())
    if not (math.isfinite(half_unit) and half_unit > 0.0):
        raise ValueError(
            f"fitq Q code unit must have a positive finite fp32 factor unit / 2, got unit {unit!r} "
            f"(factor {half_unit!r})")
    return half_unit


def fitq_q_bound_row_scales(row_scales: torch.Tensor, unit: float) -> torch.Tensor:
    """A Q code tier's ``fitq_srow`` table as its kernels read it.

    The values are those of :func:`fitq_row_scale_table`; the four bytes before
    the first row hold ``fp32(unit) / 2``, the code's output unit factor
    (fragments are ``2q - 2*centre``). ``unit`` is runtime data of the bound
    artifact (``codes.json``): no kernel or cache key holds it. The returned
    tensor is a view 16 bytes into its own allocation.
    """
    if row_scales.dtype not in (torch.float16, torch.float32):
        raise ValueError("fitq_srow must be uniformly FP16 or FP32")
    half_unit = fitq_q_unit_factor(unit)
    count = row_scales.numel()
    # Preserve an addressable, aligned payload pointer even for a header-only tier.
    header = 16 // row_scales.element_size()
    table = row_scales.new_empty(header + (count or header))
    table[:header] = 0
    table[:header].view(torch.float32)[3] = half_unit
    rows = table[header:header + count]
    rows.copy_(row_scales.reshape(-1))
    return rows


def _row_scale_table_address(table: torch.Tensor) -> int:
    """Device address of a row-scale table's first row.

    A tier with no experts has an empty table, for which ``data_ptr()`` is 0;
    a Q code tier's empty table still sits 16 bytes into its own allocation
    (the unit header of :func:`fitq_q_bound_row_scales`), which its kernels
    read, so the address comes from the storage there."""
    if int(table.numel()) or int(table.untyped_storage().nbytes()) == 0:
        return int(table.data_ptr())
    return int(table.untyped_storage().data_ptr()) + int(table.storage_offset()) * int(table.element_size())


def fitq_q_default_unit(code: str) -> float:
    """Canonical MC unit of the checkpoint marker, before the FP32 half-unit header."""
    bits = {
        "fitq_fq2": 0x3E004030, "fitq_fq3": 0x3E18A01C,
        "fitq_q3k2p5": 0x3E05617A, "fitq_q2k3p5": 0x3E14F4B8,
        "fitq_q3k4p5": 0x3DFCE181, "fitq_q3k5": 0x3D073D59,
        # Codes below 2 bits (#1052), FORMAT_2_DEV section 2.
        "fitq_fq0p5": 0x3F40BFF2, "fitq_fq0p75": 0x3FA43882, "fitq_fq1": 0x3E56958A,
        "fitq_fq1p25": 0x3E18AD25, "fitq_fq1p5": 0x3E19EED5, "fitq_fq1p75": 0x3E24ED9B,
    }
    if code not in bits:
        raise ValueError(f"unsupported FITQ 2.0 Q code {code!r}")
    return struct.unpack("<f", struct.pack("<I", bits[code]))[0]


def _fitq_q_bind_tier(tier, code: str | None, unit: float | None):
    """One Q tier with its row-scale tables carrying the runtime unit (see fitq_q_bound_row_scales),
    and that unit."""
    if code is None:  # t4 in a Q + t4 pair keeps its static unit.
        if unit is not None:
            raise ValueError("fitq_t4 uses a static unit")
        return tier, None
    if unit is None:
        unit = getattr(tier, "fitq_unit", None)
    if unit is None:
        unit = fitq_q_default_unit(code)
    unit = struct.unpack("<f", struct.pack("<f", float(unit)))[0]
    if not (math.isfinite(unit) and unit > 0.0):
        raise ValueError(f"fitq Q code unit must be a positive finite fp32, got {unit!r}")
    fitq_q_unit_factor(unit)
    if unit != fitq_q_default_unit(code):
        raise ValueError(f"FITQ unit disagrees with marker for {code}")
    tables = {
        "w13_global_scale": fitq_q_bound_row_scales(tier.w13_global_scale, unit),
        "w2_global_scale": fitq_q_bound_row_scales(tier.w2_global_scale, unit),
    }
    if dataclasses.is_dataclass(tier):
        return replace(tier, **tables), unit
    bound = copy.copy(tier)
    for name, table in tables.items():
        setattr(bound, name, table)
    return bound, unit


def _fitq_q_code_max_mag(code: str, unit: float) -> float:
    """Largest ``|2q - 2*centre| * fp32(unit) / 2`` of a Q code (its INT8 fragment bound times the bound
    table's unit factor): ``q`` lies in ``[0, 2*centre]``."""
    from b12x.gemm.trellis_linear._fitq import FITQ_Q_SPECS

    return float(FITQ_Q_SPECS[code][4]) * fitq_q_unit_factor(unit)


def _compact_trellis_layout(rows, *, hidden_size, intermediate_size, bits, descriptor_bits=9):
    """Canonical compact ABI: three tier/local rows, live width, three U32 offsets."""
    if len(rows) != 4 or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("compact descriptor requires four equally sized source rows")
    if hidden_size <= 0 or hidden_size % 128 or intermediate_size <= 0 or intermediate_size % 128:
        raise ValueError("compact descriptor geometry must use whole H128 blocks")
    if len(bits) != 2 or any(
        bit not in (2, 3, 4, 5, 6, 8, MUL1_K2P5_BITS) for bit in bits
    ):
        raise ValueError("compact descriptor requires two supported trellis tiers")
    offsets = [[-1] * len(rows[0]) for _ in range(3)]
    sizes = [[0, 0, 0] for _ in bits]
    counts = [[0, 0, 0] for _ in bits]
    for projection in range(3):
        for expert, descriptor in enumerate(rows[projection]):
            width = rows[3][expert]
            if all(row[expert] == -1 for row in rows[:3]) and width == -1:
                continue
            if not isinstance(width, int) or isinstance(width, bool) or not 128 <= width <= intermediate_size or width % 128:
                raise ValueError("compact live width must be positive H128 and within resident width")
            if descriptor < 0:
                continue
            tier, local = descriptor >> descriptor_bits, descriptor & ((1 << descriptor_bits) - 1)
            if tier >= len(bits) or local != counts[tier][projection]:
                raise ValueError("compact descriptors require canonical dense projection-local IDs")
            offsets[projection][expert] = sizes[tier][projection]
            sizes[tier][projection] += (
                (hidden_size // 16) * (width // 16) * trellis_tile_u32(bits[tier])
            )
            counts[tier][projection] += 1
    for expert, descriptor in enumerate(rows[1]):
        if descriptor >= 0:
            offsets[1][expert] += sizes[descriptor >> descriptor_bits][0]
    if any(value > 0x7fffffff for row in offsets for value in row):
        raise ValueError("compact projection offsets exceed signed int32 ABI")
    payloads = tuple((size[0] + size[1], size[2]) for size in sizes)
    return [*rows, *offsets], payloads, tuple(tuple(row) for row in counts)


def build_compact_trellis_descriptor(descriptor_map, widths, *, hidden_size, intermediate_size,
                                      bits=(3, 4), descriptor_bits=9):
    """Prepare immutable true-width weight offsets before graph capture."""
    if descriptor_map.dtype != torch.int32 or descriptor_map.numel() % 3:
        raise ValueError("compact source descriptor must have three int32 rows")
    rows = descriptor_map.detach().cpu().reshape(3, -1).tolist()
    rows.append(list(widths))
    packed, _, counts = _compact_trellis_layout(rows, hidden_size=hidden_size,
        intermediate_size=intermediate_size, bits=bits, descriptor_bits=descriptor_bits)
    result = torch.tensor(packed, dtype=torch.int32, device=descriptor_map.device).flatten()
    if hasattr(descriptor_map, "_mt_projection_counts"):
        result._mt_projection_counts = descriptor_map._mt_projection_counts
    result._mt_fc2_limits = tuple(tier_counts[2] for tier_counts in counts)
    return result


def _validate_mixed_trellis_tier_storage(
    *,
    name: str,
    tier: MixedTrellisTier,
    expected_experts: int,
    bits: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    gate_experts: int | None = None,
    up_experts: int | None = None,
    compact_payload: tuple[int, int, int] | None = None,
    fitq: bool = False,
    fitq_srow_bytes: int = 2,
) -> int:
    """Fail closed before binding expert-sized storage as raw CuTe pointers.

    Returns the validated physical FC2 (W2) expert count for ``tier``.

    A ``fitq`` tier's global scales are ``fitq_srow`` tables: one value per
    FC1 output column of every gate then up plane, and one per FC2 output
    column of every down expert."""
    expected_experts = int(expected_experts)
    bits = int(bits)
    # Per-projection membership lets a tier hold a different number of FC2
    # (down) experts than FC1 (gate/up) slots, so the FC2 count cannot be
    # assumed equal to expected_experts. Derive it from the W2 payload itself,
    # which is the tensor that actually carries the data, then require the
    # global-scale vector to agree. Deriving it from the scale vector instead
    # would report a malformed scale as a confusing W2 extent error.
    tile_u32 = trellis_tile_u32(bits)
    w2_expert_stride = (
        (int(intermediate_size) // 16) * (int(hidden_size) // 16) * tile_u32
    )
    w2_elements = int(tier.w2.numel())
    # The FC2 expert count is independent of the FC1 gate/up slot counts.
    # The widest descriptor supports 1024 tier-local experts.
    if compact_payload is not None:
        fc2_experts = int(compact_payload[2])
        expected_w2_elements = max(compact_payload[1], 4)
    elif (
        fitq
        and int(tier.w2_global_scale.numel()) == 0
        and tier.w2.dtype == torch.int32
        and w2_expert_stride > 0
        and w2_elements in (4, w2_expert_stride)
    ):
        # Empty FITQ down tier: an empty (or Q-header-only) w2_global_scale
        # paired with either one dummy W2 expert or a 16-byte aligned stub.
        fc2_experts = 0
        expected_w2_elements = w2_elements
    else:
        if (
            tier.w2.dtype != torch.int32
            or w2_expert_stride <= 0
            or w2_elements % w2_expert_stride != 0
            or not 1 <= w2_elements // w2_expert_stride <= _MAX_TIER_EXPERTS
        ):
            raise ValueError(
                f"mixed Trellis {name}.w2 must be torch.int32 holding "
                f"1..{_MAX_TIER_EXPERTS} whole FC2 experts of "
                f"{w2_expert_stride} elements, got {w2_elements}"
            )
        fc2_experts = w2_elements // w2_expert_stride
        expected_w2_elements = fc2_experts * w2_expert_stride
    if gate_experts is None and up_experts is None:
        gate_experts = expected_experts
        up_experts = expected_experts
    elif gate_experts is None or up_experts is None:
        raise ValueError(
            f"mixed Trellis {name} requires paired gate_experts/up_experts"
        )
    gate_experts = int(gate_experts)
    up_experts = int(up_experts)
    if not (
        0 <= gate_experts <= expected_experts and 0 <= up_experts <= expected_experts
    ):
        raise ValueError(
            f"mixed Trellis {name} projection counts must both be in "
            f"[0, {expected_experts}], got gate={gate_experts}, up={up_experts}"
        )
    # Callers without projection counts use one gate and one up plane per tier
    # slot. Projection-aware callers couple the physical payload exactly to
    # gate_experts + up_experts. One dummy plane is permitted only when both
    # projection counts are zero.
    _proj_stride = (
        (int(hidden_size) // 16) * (int(intermediate_size) // 16) * tile_u32
    )
    _w13_planes = int(tier.w13.numel()) // _proj_stride if _proj_stride else 0
    _expected_w13_planes = max(gate_experts + up_experts, 1)
    if (
        tier.w13.dtype != torch.int32
        or tier.w13.device != device
        or not tier.w13.is_contiguous()
        or _proj_stride <= 0
        or (compact_payload is None and (
            int(tier.w13.numel()) % _proj_stride != 0
            or _w13_planes != _expected_w13_planes))
        or (compact_payload is not None and int(tier.w13.numel()) != max(compact_payload[0], 4))
        or int(tier.w13.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            f"mixed Trellis {name}.w13 must be contiguous int32 on {device} "
            f"with exactly {_expected_w13_planes} projection planes, got "
            f"{int(tier.w13.numel())} elements"
        )
    expected = (
        (
            "w2",
            tier.w2,
            torch.int32,
            expected_w2_elements,
        ),
        # Native Trellis decodes its codebook tiles directly. These scale
        # pointers retain the prepared four-byte dummy ABI and are not the
        # per-expert K/32 scale grids used by packed weights.
        ("w13_scale", tier.w13_scale, torch.uint8, 4),
        ("w2_scale", tier.w2_scale, torch.uint8, 4),
        (
            "w13_global_scale",
            tier.w13_global_scale,
            torch.float16 if fitq and fitq_srow_bytes == 2 else torch.float32,
            (gate_experts + up_experts) * int(intermediate_size) if fitq else expected_experts,
        ),
        (
            "w2_global_scale",
            tier.w2_global_scale,
            torch.float16 if fitq and fitq_srow_bytes == 2 else torch.float32,
            fc2_experts * int(hidden_size) if fitq else fc2_experts,
        ),
    )
    for field, tensor, expected_dtype, expected_elements in expected:
        if (
            tensor.dtype != expected_dtype
            or tensor.device != device
            or not tensor.is_contiguous()
            or int(tensor.numel()) != int(expected_elements)
            or int(tensor.data_ptr()) % 16 != 0
        ):
            raise ValueError(
                f"mixed Trellis {name}.{field} must be contiguous "
                f"{expected_dtype} on {device} with {int(expected_elements)} "
                "elements and at least 16-byte alignment"
            )
    return fc2_experts


def _mixed_trellis_projection_counts(
    name: str,
    values: tuple[int, int] | None,
    defaults: tuple[int, int],
) -> tuple[int, int]:
    if values is None:
        return defaults
    if (
        not isinstance(values, tuple)
        or len(values) != 2
        or any(
            not isinstance(value, int) or isinstance(value, bool) for value in values
        )
    ):
        raise TypeError(f"mixed Trellis {name} must contain two integer counts")
    return tuple(int(value) for value in values)


def _mixed_trellis_tier_pointers(tier: MixedTrellisTier, *, q_headers: bool = False) -> tuple[object, ...]:
    # Q code kernels read both tiers' unit headers before any tile, an empty tier's too.
    def scale_ptr(rows: torch.Tensor) -> int:
        return _row_scale_table_address(rows) if q_headers else rows.data_ptr()

    return (
        make_ptr(
            cutlass.Int32,
            tier.w13.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Int32,
            tier.w2.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Int32,
            tier.w13_scale.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Int32,
            tier.w2_scale.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32,
            scale_ptr(tier.w13_global_scale),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32,
            scale_ptr(tier.w2_global_scale),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
    )


def bind_mixed_trellis(
    tier0: MixedTrellisTier,
    tier1: MixedTrellisTier,
    global_to_combined: torch.Tensor,
    descriptor_map: torch.Tensor,
    rotations: MixedTrellisRotations,
    launch: MixedTrellisCompileResult,
    *,
    gate_experts: tuple[int, int] | None = None,
    up_experts: tuple[int, int] | None = None,
    fitq_units: tuple[float | None, float | None] | None = None,
) -> MixedTrellisBinding:
    """Validate immutable two-tier artifacts and bind their launch pointers.

    Each Q tier uses its marker's FP32 unit by default. Any explicit unit
    must round to the same FP32 value as the marker's unit."""

    fitq_q_codes = getattr(launch, "fitq_q_codes", (None, None))
    if any(fitq_q_codes):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("fitq Q code unit tables must be bound before graph capture")
        units = fitq_units or (None, None)
        tier0, unit0 = _fitq_q_bind_tier(tier0, fitq_q_codes[0], units[0])
        tier1, unit1 = _fitq_q_bind_tier(tier1, fitq_q_codes[1], units[1])
        fitq_q_bound_units = (unit0, unit1)
    elif fitq_units is not None:
        raise ValueError("fitq_units applies to fitq Q code tiers only")

    _require_capture_safe_descriptor_metadata(descriptor_map)
    is_gated = is_gated_moe_activation(getattr(launch, "activation", "silu"))
    if is_gated and (gate_experts is None) != (up_experts is None):
        raise ValueError(
            "mixed Trellis projection-tight storage requires paired "
            "gate_experts/up_experts"
        )
    counts = (
        int(launch.tier0_num_experts),
        int(launch.tier1_num_experts),
    )
    gate_counts = _mixed_trellis_projection_counts(
        "gate_experts", gate_experts, counts if is_gated else (0, 0)
    )
    up_counts = _mixed_trellis_projection_counts("up_experts", up_experts, counts)
    if not is_gated and gate_counts != (0, 0):
        raise ValueError(
            f"ungated mixed Trellis requires gate_experts==(0, 0), got {gate_counts}"
        )
    tiers = (tier0, tier1)
    bits = (launch.tier0_bits, launch.tier1_bits)
    device = tier0.w13.device
    compact_payloads = None
    compact_counts = None
    if launch.compact_weights:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compact descriptor validation must precede graph capture")
        if descriptor_map.dtype != torch.int32 or descriptor_map.numel() != 7 * sum(counts):
            raise ValueError("compact descriptor requires seven int32 rows")
        host_rows = descriptor_map.detach().cpu().reshape(7, -1).tolist()
        expected, compact_payloads, compact_counts = _compact_trellis_layout(host_rows[:4],
            hidden_size=launch.hidden_size, intermediate_size=launch.intermediate_size,
            bits=bits, descriptor_bits=_descriptor_bits(int(launch.topk_sum.route_num_experts)))
        if host_rows != expected:
            raise ValueError("compact descriptor projection offsets are not canonical")
        if not launch.warp_specialized and any(width > 0 and width % launch.fc1_tile_n for width in host_rows[3]):
            raise ValueError("compact live widths must align to the FC1 N tile")
    fc2_counts_list: list[int] = []
    for tier_id, (tier, expected_experts, tier_bits) in enumerate(
        zip(tiers, counts, bits, strict=True)
    ):
        actual_experts = int(tier.num_experts)
        if actual_experts != expected_experts:
            raise ValueError(
                f"mixed Trellis tier{tier_id} has {actual_experts} experts, "
                f"expected the launch-plan count {expected_experts}"
            )
        tier_codebook = (
            normalize_codebook(tier.trellis_codebook)
            if isinstance(tier.trellis_codebook, int)
            and not isinstance(tier.trellis_codebook, bool)
            else str(tier.trellis_codebook).strip().lower()
        )
        if tier_codebook != launch.trellis_codebook:
            raise ValueError(
                f"mixed Trellis tier{tier_id} uses codebook {tier_codebook!r}, "
                f"expected the launch-plan codebook {launch.trellis_codebook!r}"
            )
        launch_tile_order = normalize_fitq2_tile_order(
            getattr(launch, "tile_order", FITQ2_TILE_ORDER_INPUT_MAJOR)
        )
        launch_layout = getattr(launch, "fitq2_routed_layout", None)
        expected_layout = fitq2_routed_layout_tag(launch.trellis_codebook, launch_tile_order)
        if launch_layout is not None and launch_layout != expected_layout:
            raise ValueError(
                f"mixed Trellis launch fitq2_routed_layout {launch_layout!r} disagrees with "
                f"codebook {launch.trellis_codebook!r} / tile_order {launch_tile_order!r} "
                f"(expected {expected_layout!r})"
            )
        tier_tile_order = normalize_fitq2_tile_order(
            getattr(tier, "tile_order", FITQ2_TILE_ORDER_INPUT_MAJOR)
        )
        if tier_tile_order != launch_tile_order:
            raise ValueError(
                f"mixed Trellis tier{tier_id} uses tile_order {tier_tile_order!r}, "
                f"expected the launch-plan tile_order {launch_tile_order!r}"
            )
        fc2_counts_list.append(
            _validate_mixed_trellis_tier_storage(
                name=f"tier{tier_id}",
                tier=tier,
                expected_experts=expected_experts,
                bits=tier_bits,
                hidden_size=launch.hidden_size,
                intermediate_size=launch.intermediate_size,
                device=device,
                gate_experts=gate_counts[tier_id],
                up_experts=up_counts[tier_id],
                compact_payload=None if compact_payloads is None else (
                    *compact_payloads[tier_id], compact_counts[tier_id][2]),
                fitq=launch.trellis_codebook == FITQ,
                fitq_srow_bytes=launch.fitq_srow_bytes,
            )
        )
    fc2_counts = (fc2_counts_list[0], fc2_counts_list[1])

    total_experts = sum(counts)
    route_num_experts = _mixed_route_num_experts(
        global_to_combined, int(launch.topk_sum.route_num_experts)
    )
    for name, mapping, expected_entries in (
        ("global_to_combined", global_to_combined, route_num_experts),
        ("descriptor_map", descriptor_map, (7 if launch.compact_weights else (4 if launch.paired_boundary is not None else 3)) * total_experts),
    ):
        if (
            mapping.dtype != torch.int32
            or mapping.device != device
            or not mapping.is_contiguous()
            or int(mapping.numel()) != expected_entries
        ):
            raise ValueError(
                f"mixed Trellis {name} must be contiguous int32 on {device} "
                f"with {expected_entries} elements"
            )
    _check_descriptor_projection_counts(
        descriptor_map,
        total_experts,
        gate_counts=gate_counts,
        up_counts=up_counts,
        fc2_counts=fc2_counts,
        descriptor_bits=_descriptor_bits(route_num_experts),
    )
    rotation_checks: list[tuple[str, torch.Tensor, int]] = [
        (
            "intermediate rotations",
            rotations.intermediate,
            total_experts * (3 if is_gated else 2) * launch.intermediate_size,
        ),
        (
            "up SUH",
            rotations.up_suh,
            (1 if launch.broadcast_suh else total_experts) * launch.hidden_size,
        ),
        (
            "down SVH",
            rotations.down_svh,
            (1 if launch.broadcast_svh else total_experts) * launch.hidden_size,
        ),
    ]
    if is_gated:
        if rotations.gate_suh is None:
            raise ValueError("mixed Trellis gate SUH is required for gated activations")
        rotation_checks.insert(
            1,
            (
                "gate SUH",
                rotations.gate_suh,
                (1 if launch.broadcast_suh else total_experts) * launch.hidden_size,
            ),
        )
    elif rotations.gate_suh is not None:
        raise ValueError("mixed Trellis gate SUH must be None for ungated activations")
    for name, table, expected_elements in rotation_checks:
        if (
            table.dtype != torch.float16
            or table.device != device
            or not table.is_contiguous()
            or int(table.numel()) != expected_elements
            or int(table.data_ptr()) % 16 != 0
        ):
            raise ValueError(
                f"mixed Trellis {name} must be contiguous fp16 on {device} "
                f"with {expected_elements} elements and at least 16-byte alignment"
            )
    bound_gate_suh_ptr = (
        rotations.gate_suh.data_ptr() if is_gated else rotations.up_suh.data_ptr()
    )
    if getattr(launch, "fitq_ws_a8_shared_rotation", False):
        # The shared row rotates with the gate SUH for both projections. The kernel reads each
        # table as one flat row, so compare coefficients regardless of the [H] / [1, H] shape.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FITQ WS A8 shared-rotation SUH check must precede graph capture")
        if rotations.up_suh.data_ptr() != rotations.gate_suh.data_ptr() and not torch.equal(
            rotations.up_suh.reshape(-1), rotations.gate_suh.reshape(-1)
        ):
            raise ValueError("FITQ WS A8 shared FC1 rotation requires identical gate and up SUH")
    w2_fitq_scale_bound: float | None = None
    fitq_ws_a8_accum_shift: int | None = None
    fitq_ws_a8_certified = False
    if getattr(launch, "fitq_ws_a8_fused_reduce", False):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FITQ WS A8 weight-scale envelope certification must precede graph capture"
            )
        from .fitq_ws_a8 import (
            FITQ_WS_A8_CODE_MAX_MAG,
            compute_fitq_w2_scale_bound,
            compute_fitq_ws_a8_accum_shift,
        )

        w2_fitq_scale_bound, eff_w2_bound = compute_fitq_w2_scale_bound(
            tier0_w2_srow=tier0.w2_global_scale,
            tier1_w2_srow=tier1.w2_global_scale,
            # Scale bounds are keyed by code marker. The normalized widths
            # 2, 3 and 6 only describe the number of stored bits per weight.
            tier0_bits=launch.tier_keys[0],
            tier1_bits=launch.tier_keys[1],
            down_svh=rotations.down_svh,
            hidden_size=int(launch.hidden_size),
            broadcast_svh=bool(launch.broadcast_svh),
            descriptor_map=descriptor_map,
            descriptor_bits=_descriptor_bits(route_num_experts),
            total_experts=total_experts,
            code_max_mag=(
                tuple(_fitq_q_code_max_mag(code, unit) if code else FITQ_WS_A8_CODE_MAX_MAG[key]
                      for key, code, unit in zip(launch.tier_keys, fitq_q_codes, fitq_q_bound_units))
                if any(fitq_q_codes) else tuple(FITQ_WS_A8_CODE_MAX_MAG[key] for key in launch.tier_keys)
            ),
        )
        fitq_ws_a8_accum_shift = compute_fitq_ws_a8_accum_shift(
            intermediate_size=int(launch.intermediate_size),
            top_k=int(launch.top_k),
            accum_bits=int(getattr(launch, "fitq_ws_a8_accum_bits", 32)),
            effective_weight_bound=eff_w2_bound,
        )
        fitq_ws_a8_certified = True
    return MixedTrellisBinding(
        launch=launch,
        tiers=tiers,
        global_to_combined=global_to_combined,
        descriptor_map=descriptor_map,
        rotations=rotations,
        gate_counts=gate_counts,
        up_counts=up_counts,
        fc2_counts=fc2_counts,
        total_experts=total_experts,
        route_num_experts=route_num_experts,
        device=device,
        tier_pointers=tuple(
            _mixed_trellis_tier_pointers(tier, q_headers=code is not None)
            for tier, code in zip(tiers, fitq_q_codes, strict=True)
        ),
        descriptor_map_ptr=make_ptr(
            cutlass.Int32,
            descriptor_map.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        intermediate_rotations_ptr=make_ptr(
            cutlass.Float16,
            rotations.intermediate.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        gate_suh_ptr=make_ptr(
            cutlass.Float16,
            bound_gate_suh_ptr,
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        up_suh_ptr=make_ptr(
            cutlass.Float16,
            rotations.up_suh.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        global_to_combined_ptr=make_ptr(
            cutlass.Int32,
            global_to_combined.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        down_svh_ptr=make_ptr(
            cutlass.Float16,
            rotations.down_svh.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        w2_fitq_scale_bound=w2_fitq_scale_bound,
        fitq_ws_a8_accum_shift=fitq_ws_a8_accum_shift,
        fitq_ws_a8_certified=fitq_ws_a8_certified,
    )


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    ptr = int(tensor.data_ptr())
    return (ptr, ptr + int(tensor.numel()) * int(tensor.element_size()))


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _validate_fitq_ws_a8_runtime_contract(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    binding: MixedTrellisBinding,
    buffers: MixedTrellisBuffers,
) -> int:
    """Fail-closed pure host-metadata validation for FITQ WS A8 fused launches.

    Zero GPU inspection, zero stream sync, zero allocations. Validates immutable
    bound weight certification, typed ``FitqWsA8ScratchContract`` metadata,
    actual tensor dtype/device/contiguity/alignment/extents, and strict
    non-overlap of the persistent ``workspace`` accumulator bank.
    """
    launch = binding.launch
    if not getattr(binding, "fitq_ws_a8_certified", False):
        raise ValueError(
            "FITQ WS A8 fused launch requires certified bound weight scales "
            "(fitq_ws_a8_certified must be True)"
        )
    w2_bound = getattr(binding, "w2_fitq_scale_bound", None)
    if (
        w2_bound is None
        or isinstance(w2_bound, bool)
        or not isinstance(w2_bound, (int, float))
        or not math.isfinite(float(w2_bound))
        or float(w2_bound) < 0.0
    ):
        raise ValueError(
            f"FITQ WS A8 fused launch requires finite non-negative w2_fitq_scale_bound, got {w2_bound!r}"
        )
    accum_shift = getattr(binding, "fitq_ws_a8_accum_shift", None)
    if (
        accum_shift is None
        or isinstance(accum_shift, bool)
        or not isinstance(accum_shift, int)
        or not (-125 <= accum_shift <= 126)
    ):
        raise ValueError(
            f"FITQ WS A8 fused launch requires certified accum_shift in [-125, 126], got {accum_shift!r}"
        )

    contract = getattr(buffers, "ws_a8_contract", None)
    if not isinstance(contract, FitqWsA8ScratchContract):
        raise ValueError(
            "FITQ WS A8 fused launch requires MixedTrellisBuffers.ws_a8_contract "
            "(FitqWsA8ScratchContract); legacy or untyped buffer bundles are rejected"
        )
    expected_abi = int(getattr(launch, "fitq_ws_a8_abi_version", 0))
    if expected_abi <= 0 or int(contract.abi_version) != expected_abi:
        raise ValueError(
            f"FITQ WS A8 scratch contract abi_version mismatch: "
            f"buffer={contract.abi_version} vs launch={expected_abi}"
        )
    if contract.schedule != "fused":
        raise ValueError(
            f"FITQ WS A8 scratch contract requires schedule='fused', got {contract.schedule!r}"
        )
    if contract.zero_initialized is not True:
        raise ValueError("FITQ WS A8 scratch contract requires zero_initialized=True")
    if contract.exclusive_owner is not True:
        raise ValueError("FITQ WS A8 scratch contract requires exclusive_owner=True")
    if contract.fc2_alias_mode not in ("none", "hoisted_in_fc2"):
        raise ValueError(
            f"FITQ WS A8 scratch contract unsupported fc2_alias_mode {contract.fc2_alias_mode!r}"
        )

    capacity = int(launch.size_m)
    if getattr(launch, "row_addresses", False):
        capacity, remainder = divmod(contract.capacity_rows, launch.top_k)
        if remainder or not x.shape[0] <= capacity <= launch.size_m:
            raise ValueError("FITQ WS A8 segment scratch contract is outside the live/compiled row bounds")
    expected_capacity_rows = capacity * int(launch.top_k)
    expected_hidden = int(launch.hidden_size)
    expected_inter = int(launch.intermediate_size)
    expected_accum_bits = int(getattr(launch, "fitq_ws_a8_accum_bits", 0))
    expected_ws_words = int(getattr(launch, "fitq_ws_a8_workspace_words", 0))
    expected_tok_exp_off = int(getattr(launch, "fitq_ws_a8_tok_exp_off", 0))
    expected_act_stride = (expected_inter + expected_inter // 16 + 15) & ~15
    use_prerot = bool(getattr(launch, "fitq_ws_a8_prerotate", False))
    rot_rows = capacity if bool(launch.broadcast_suh) else expected_capacity_rows
    is_gated = is_gated_moe_activation(getattr(launch, "activation", "silu"))
    rot_projs = (
        1
        if (bool(getattr(launch, "fitq_ws_a8_shared_rotation", False)) or not is_gated)
        else 2
    )
    expected_rot_bytes = (rot_rows * expected_hidden * rot_projs) if use_prerot else 0
    expected_meta_bytes = (rot_rows * (expected_hidden * rot_projs // 16)) if use_prerot else 0

    if (
        int(contract.capacity_rows) != expected_capacity_rows
        or int(contract.hidden_size) != expected_hidden
        or int(contract.intermediate_size) != expected_inter
        or int(contract.accum_bits) != expected_accum_bits
        or expected_accum_bits not in (32, 64)
        or int(contract.tok_exp_off) != expected_tok_exp_off
        or expected_tok_exp_off < 1536
        or int(contract.workspace_words) < expected_ws_words
        or expected_ws_words <= 0
        or int(contract.activated_stride_bytes) != expected_act_stride
        or int(contract.fc1_rot_bytes) != expected_rot_bytes
        or int(contract.fc1_meta_bytes) != expected_meta_bytes
    ):
        raise ValueError(
            "FITQ WS A8 scratch contract does not match launch geometry/ABI: "
            f"contract={contract!r}"
        )

    device = binding.device

    def _check_tensor(name: str, t: torch.Tensor, dtype: torch.dtype, align: int, min_elems: int) -> None:
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != dtype
            or t.device != device
            or not t.is_contiguous()
            or int(t.numel()) < min_elems
            or int(t.data_ptr()) % align != 0
        ):
            raise ValueError(
                f"FITQ WS A8 buffer.{name} must be contiguous {dtype} on {device} "
                f"with >= {min_elems} elements and {align}-byte alignment"
            )

    _check_tensor("workspace", buffers.workspace, torch.int32, 16, int(contract.workspace_words))
    if int(buffers.workspace.numel()) * 4 < expected_tok_exp_off + int(launch.size_m) * 4:
        raise ValueError(
            "FITQ WS A8 buffer.workspace byte extent is below tok_exp_off + size_m * 4"
        )
    min_act_u16 = (expected_capacity_rows * expected_act_stride) // 2
    _check_tensor("activated", buffers.activated, torch.float16, 16, min_act_u16)
    if buffers.activated.ndim == 2:
        if (
            int(buffers.activated.shape[0]) < expected_capacity_rows
            or int(buffers.activated.shape[1]) * 2 != expected_act_stride
        ):
            raise ValueError(
                f"FITQ WS A8 buffer.activated 2D shape {tuple(buffers.activated.shape)} "
                f"disagrees with capacity_rows={expected_capacity_rows}, "
                f"stride_bytes={expected_act_stride}"
            )
    elif buffers.activated.ndim != 1:
        raise ValueError(f"FITQ WS A8 buffer.activated must be 1D or 2D, got ndim={buffers.activated.ndim}")

    _check_tensor(
        "rotation_gate",
        buffers.rotation_gate,
        torch.float16,
        16,
        max(expected_rot_bytes // 2, 1),
    )
    _check_tensor("rotation_up", buffers.rotation_up, torch.float16, 16, 1)
    _check_tensor(
        "fc1",
        buffers.fc1,
        torch.float16,
        16,
        max(expected_meta_bytes // 2, 1),
    )
    _check_tensor("fc2", buffers.fc2, torch.float16, 16, 1)
    if use_prerot:
        if buffers.rotation_gate.ndim == 2:
            if (
                int(buffers.rotation_gate.shape[0]) < rot_rows
                or int(buffers.rotation_gate.shape[1]) * 2 != expected_hidden * rot_projs
            ):
                raise ValueError(
                    f"FITQ WS A8 buffer.rotation_gate 2D shape {tuple(buffers.rotation_gate.shape)} "
                    f"disagrees with ({rot_rows}, {expected_hidden * rot_projs // 2})"
                )
        elif buffers.rotation_gate.ndim != 1:
            raise ValueError("FITQ WS A8 buffer.rotation_gate must be 1D or 2D")
        if buffers.fc1.ndim == 2:
            if (
                int(buffers.fc1.shape[0]) < rot_rows
                or int(buffers.fc1.shape[1]) * 2 != expected_hidden * rot_projs // 16
            ):
                raise ValueError(
                    f"FITQ WS A8 buffer.fc1 metadata 2D shape {tuple(buffers.fc1.shape)} "
                    f"disagrees with ({rot_rows}, {expected_hidden * rot_projs // 32})"
                )
        elif buffers.fc1.ndim != 1:
            raise ValueError("FITQ WS A8 buffer.fc1 metadata must be 1D or 2D")

    _check_tensor("packed_route_indices", buffers.packed_route_indices, torch.int32, 16, 1)
    _check_tensor("block_expert_ids", buffers.block_expert_ids, torch.int32, 16, 1)
    _check_tensor("packed_route_count", buffers.packed_route_count, torch.int32, 4, 1)
    _check_tensor("expert_offsets", buffers.expert_offsets, torch.int32, 4, 1)
    _check_tensor("expert_counts", buffers.expert_counts, torch.int32, 4, 1)
    _check_tensor("fc1_scratch", buffers.fc1_scratch, torch.float32, 16, 1)
    _check_tensor("fc2_scratch", buffers.fc2_scratch, torch.float32, 16, 1)

    # Strict non-overlap checks (pure host address-range comparisons).
    ws_span = _tensor_byte_span(buffers.workspace)
    out_span = _tensor_byte_span(buffers.output)
    act_span = _tensor_byte_span(buffers.activated)
    rot_span = _tensor_byte_span(buffers.rotation_gate)
    rot_up_span = _tensor_byte_span(buffers.rotation_up)
    fc1_span = _tensor_byte_span(buffers.fc1)
    fc2_span = _tensor_byte_span(buffers.fc2)
    input_and_route_spans = (
        ("x", _tensor_byte_span(x)),
        ("topk_weights", _tensor_byte_span(topk_weights)),
        ("topk_ids", _tensor_byte_span(topk_ids)),
        ("packed_route_indices", _tensor_byte_span(buffers.packed_route_indices)),
        ("block_expert_ids", _tensor_byte_span(buffers.block_expert_ids)),
        ("packed_route_count", _tensor_byte_span(buffers.packed_route_count)),
        ("expert_offsets", _tensor_byte_span(buffers.expert_offsets)),
        ("expert_counts", _tensor_byte_span(buffers.expert_counts)),
    )
    for other_name, other_span in (
        ("output", out_span),
        ("activated", act_span),
        ("rotation_gate", rot_span),
        ("rotation_up", rot_up_span),
        ("fc1", fc1_span),
        ("fc2", fc2_span),
        ("fc1_scratch", _tensor_byte_span(buffers.fc1_scratch)),
        ("fc2_scratch", _tensor_byte_span(buffers.fc2_scratch)),
        *input_and_route_spans,
    ):
        if _spans_overlap(ws_span, other_span):
            raise ValueError(
                f"FITQ WS A8 persistent workspace must not overlap {other_name}"
            )
    if _spans_overlap(act_span, out_span):
        raise ValueError("FITQ WS A8 activated buffer must not overlap output")
    for other_name, other_span in input_and_route_spans:
        if _spans_overlap(act_span, other_span):
            raise ValueError(f"FITQ WS A8 activated buffer must not overlap {other_name}")
        if _spans_overlap(out_span, other_span):
            raise ValueError(f"FITQ WS A8 output buffer must not overlap {other_name}")
    if use_prerot:
        if _spans_overlap(rot_span, fc1_span):
            raise ValueError("FITQ WS A8 hoisted rotation_gate must not overlap fc1 metadata")
        for buf_name, buf_span in (("rotation_gate", rot_span), ("fc1", fc1_span)):
            if _spans_overlap(buf_span, act_span) or _spans_overlap(buf_span, out_span):
                raise ValueError(f"FITQ WS A8 hoisted {buf_name} must not overlap activated/output")
            for other_name, other_span in input_and_route_spans:
                if _spans_overlap(buf_span, other_span):
                    raise ValueError(f"FITQ WS A8 hoisted {buf_name} must not overlap {other_name}")
            if contract.fc2_alias_mode == "none" and _spans_overlap(buf_span, fc2_span):
                raise ValueError(
                    f"FITQ WS A8 hoisted {buf_name} overlaps fc2 under fc2_alias_mode='none'"
                )
    return int(accum_shift)


def _check_fitq_ws_a8_fc2_split_tables(tables: torch.Tensor, buffers, live: dict) -> None:
    """The half-wave FC2 route tables reuse ``buffers.fc2`` (unused by the fused A8 program):
    they must be disjoint from every buffer the launch reads or writes, or packing them would
    overwrite FC1/FC2 inputs, scratch or the output address table."""
    span = _tensor_byte_span(tables)
    others = {f.name: getattr(buffers, f.name) for f in fields(MixedTrellisBuffers)
              if f.name != "fc2" and isinstance(getattr(buffers, f.name), torch.Tensor)}
    for name, tensor in {**others, **live}.items():
        if tensor is not None and tensor.numel() and _spans_overlap(span, _tensor_byte_span(tensor)):
            raise ValueError(f"FITQ WS A8 FC2 token-range route tables (fc2) must not overlap {name}")


def _fitq_ws_a8_fc2_passes(launch, binding, buffers, topk_ids, topk_weights, packed,
                           block_experts, packed_count, x=None) -> dict:
    """FC2 route tables for the fused FITQ WS A8 program.

    A row-address wave above ``fitq_ws_a8_fc2_split_rows`` runs FC2 as two token-range
    passes: each range keeps its INT32 accumulator bank (the same bytes, reused) inside L2,
    as two singleton launches would, while FC1 keeps its single merged weight pass. Each
    range is packed by expert on its own; integer sums make every row's bits independent
    of the packing.
    """
    def ptr(dtype, tensor, offset=0, align=4):
        return make_ptr(dtype, tensor.data_ptr() + offset, cute.AddressSpace.gmem, assumed_align=align)

    m = int(topk_ids.shape[0])
    split_rows = int(launch.fitq_ws_a8_fc2_split_rows)
    merged = dict(fc2_routes_ptr=ptr(cutlass.Int32, packed), fc2_blocks_ptr=ptr(cutlass.Int32, block_experts),
                  fc2_count_ptr=ptr(cutlass.Int32, packed_count))
    if not 0 < split_rows < m:
        return dict(**merged, fc2_rows=Int32(m),
                    tail_routes_ptr=merged["fc2_routes_ptr"], tail_blocks_ptr=merged["fc2_blocks_ptr"],
                    tail_count_ptr=merged["fc2_count_ptr"],
                    tail_activated_ptr=ptr(cutlass.Float16, buffers.activated, align=16),
                    tail_topk_weights_ptr=ptr(cutlass.Float32, topk_weights),
                    tail_output_ptr=ptr(cutlass.Int64, buffers.workspace, align=16))
    slots, blocks, words = _fitq_ws_a8_fc2_split_tables(launch)
    tables = buffers.fc2.view(-1).view(torch.int32)
    if tables.numel() < words:
        raise ValueError("FITQ WS A8 merged-wave buffers lack the FC2 token-range route tables")
    _check_fitq_ws_a8_fc2_split_tables(tables[:words], buffers, dict(
        x=x, topk_ids=topk_ids, topk_weights=topk_weights, packed_route_indices_live=packed,
        block_expert_ids_live=block_experts, packed_route_count_live=packed_count))
    first = _fitq_ws_a8_fc2_split_point(m)
    blocks_w, slots_w = (blocks + 63) & ~63, (slots + 63) & ~63
    passes = []
    for index, ids in enumerate((topk_ids[:first], topk_ids[first:])):
        base = index * (64 + blocks_w + slots_w)
        passes.append(pack_topk_routes_by_expert(
            ids, launch.moe_block_size, binding.route_num_experts,
            expert_map=binding.global_to_combined,
            packed_route_indices=tables[base + 64 + blocks_w:base + 64 + blocks_w + slots],
            block_expert_ids=tables[base + 64:base + 64 + blocks],
            packed_route_count=tables[base:base + 1],
            expert_offsets=buffers.expert_offsets, expert_counts=buffers.expert_counts))
    stride = int(buffers.ws_a8_contract.activated_stride_bytes)
    return dict(
        fc2_routes_ptr=ptr(cutlass.Int32, passes[0][0]), fc2_blocks_ptr=ptr(cutlass.Int32, passes[0][1]),
        fc2_count_ptr=ptr(cutlass.Int32, passes[0][2]), fc2_rows=Int32(first),
        tail_routes_ptr=ptr(cutlass.Int32, passes[1][0]), tail_blocks_ptr=ptr(cutlass.Int32, passes[1][1]),
        tail_count_ptr=ptr(cutlass.Int32, passes[1][2]),
        tail_activated_ptr=ptr(cutlass.Float16, buffers.activated, first * launch.top_k * stride, 16),
        tail_topk_weights_ptr=ptr(cutlass.Float32, topk_weights, first * launch.top_k * 4),
        tail_output_ptr=ptr(cutlass.Int64, buffers.output, first * 8, 16))


def run_bound_mixed_trellis(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    binding: MixedTrellisBinding,
    buffers: MixedTrellisBuffers,
    *,
    live_rows_ptr: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a graph-safe two-tier launch from a validated binding."""

    launch = binding.launch
    wire_input = getattr(launch, "input_format", "bf16") == "e4m3_k32"
    input_cols = int(launch.hidden_size) + (
        int(launch.hidden_size) // 32 if wire_input else 0
    )
    expected_shape = (int(x.shape[0]),) if launch.row_addresses and x.ndim else None
    valid_shape = tuple(x.shape) == expected_shape if launch.row_addresses else (x.ndim == 2 and int(x.shape[1]) == input_cols)
    if not valid_shape:
        raise ValueError(
            "mixed Trellis input must have shape "
            f"[M, {input_cols}], got {tuple(x.shape)}"
        )
    m = int(x.shape[0])
    if m <= 0:
        raise ValueError(f"mixed Trellis requires at least one active row, got {m}")
    if m > launch.size_m:
        raise ValueError(f"active rows {m} exceed launch capacity {launch.size_m}")
    if getattr(launch, "ws_side_claim", 0):
        launch.side_claim_binding(buffers.workspace)
    expected_route_shape = (m, int(launch.top_k))
    for name, tensor in (("topk_ids", topk_ids), ("topk_weights", topk_weights)):
        if tuple(tensor.shape) != expected_route_shape:
            raise ValueError(
                f"mixed Trellis {name} must have shape {expected_route_shape}, "
                f"got {tuple(tensor.shape)}"
            )
    expected_input_dtype = (
        torch.uint8
        if wire_input
        else torch.bfloat16 if launch.rotation_input_dtype == "bf16" else torch.float16
    )
    if launch.row_addresses:
        expected_input_dtype = torch.int64
    for name, tensor, expected_dtype in (
        ("input", x, expected_input_dtype),
        ("topk_ids", topk_ids, launch.route_ids_dtype),
        ("topk_weights", topk_weights, torch.float32),
    ):
        if tensor.dtype != expected_dtype:
            raise TypeError(
                f"mixed Trellis {name} must be {expected_dtype}, got {tensor.dtype}"
            )
        if tensor.device != binding.device:
            raise ValueError(
                f"mixed Trellis {name} must be on {binding.device}, got {tensor.device}"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"mixed Trellis {name} must be contiguous")
    expected_output_dtype = (
        torch.bfloat16
        if launch.topk_sum.full_rotation_output_dtype == "bf16"
        else torch.float32
    )
    expected_output_shapes = {
        (m, launch.hidden_size),
        (launch.size_m, launch.hidden_size),
    }
    if launch.row_addresses:
        expected_output_dtype = torch.int64
        expected_output_shapes = {(m,), (launch.size_m,)}
    if (
        tuple(buffers.output.shape) not in expected_output_shapes
        or buffers.output.dtype != expected_output_dtype
        or buffers.output.device != binding.device
        or not buffers.output.is_contiguous()
        or int(buffers.output.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            "mixed Trellis output buffer must be contiguous, 16-byte-aligned "
            f"{expected_output_dtype} with live [{m},{launch.hidden_size}] or "
            f"capacity [{launch.size_m},{launch.hidden_size}] shape on "
            f"{binding.device}"
        )
    if int(x.data_ptr()) % 16 != 0:
        raise ValueError("mixed Trellis input must have at least 16-byte alignment")
    af_words = int(getattr(launch, "fitq_ws_a16_af_workspace_words", 0))
    if af_words and int(buffers.workspace.numel()) < af_words:
        raise ValueError(
            f"FITQ WS A16 arrive-finalize workspace needs {af_words} int32 words, "
            f"got {int(buffers.workspace.numel())}"
        )

    if live_rows_ptr is not None:
        if not bool(getattr(launch, "live_rows", False)):
            raise ValueError(
                "live_rows_ptr passed to a mixed Trellis launch compiled with live_rows=False"
            )
        if not isinstance(live_rows_ptr, torch.Tensor):
            raise TypeError(
                f"mixed Trellis live_rows_ptr must be a torch.Tensor, got {type(live_rows_ptr).__name__}"
            )
        if live_rows_ptr.dtype != torch.int32:
            raise TypeError(
                f"mixed Trellis live_rows_ptr must be torch.int32, got {live_rows_ptr.dtype}"
            )
        if live_rows_ptr.device != binding.device:
            raise ValueError(
                f"mixed Trellis live_rows_ptr must be on {binding.device}, got {live_rows_ptr.device}"
            )
        if not live_rows_ptr.is_contiguous():
            raise ValueError("mixed Trellis live_rows_ptr must be contiguous")
        if int(live_rows_ptr.numel()) < 1:
            raise ValueError("mixed Trellis live_rows_ptr must be non-empty")
        if int(live_rows_ptr.data_ptr()) % 4 != 0:
            raise ValueError("mixed Trellis live_rows_ptr must be at least 4-byte aligned")

    live_routes = m * launch.top_k
    required_route_slots = (
        live_routes
        if launch.direct_topk_routes
        else max_packed_route_slots(
            live_routes, launch.moe_block_size, binding.route_num_experts
        )
    )
    required_route_blocks = (
        live_routes
        if launch.direct_topk_routes
        else (required_route_slots + launch.moe_block_size - 1)
        // launch.moe_block_size
    )
    if required_route_blocks > launch.max_m_blocks:
        raise RuntimeError(
            "mixed Trellis request requires "
            f"{required_route_blocks} route blocks, but the launch supports "
            f"{launch.max_m_blocks}"
        )
    if buffers.packed_route_indices.numel() < required_route_slots:
        raise RuntimeError(
            "mixed Trellis packed-route buffer is below request capacity"
        )
    if buffers.block_expert_ids.numel() < required_route_blocks:
        raise RuntimeError(
            "mixed Trellis block-expert buffer is below request capacity"
        )
    fitq_fused = bool(getattr(launch, "fitq_ws_a8_fused_reduce", False))
    fc2_is_bf16 = (not fitq_fused) and getattr(launch, "fc2_dtype", "fp16") == "bf16"
    if fc2_is_bf16:
        if (
            buffers.fc2.dtype != torch.bfloat16
            or buffers.fc2.device != binding.device
            or not buffers.fc2.is_contiguous()
            or int(buffers.fc2.data_ptr()) % 16 != 0
        ):
            raise ValueError(
                "mixed Trellis bf16 fc2 buffer must be contiguous, 16-byte-aligned "
                f"torch.bfloat16 on {binding.device}"
            )
    fitq_accum_shift = (
        _validate_fitq_ws_a8_runtime_contract(x, topk_weights, topk_ids, binding, buffers)
        if fitq_fused
        else 0
    )
    v41_inline = bool(getattr(launch, "v41_mul1_inline_route_pack", False))
    if v41_inline:
        v41_sk = int(getattr(launch, "v41_mul1_fc1_split_k", 1))
        v41_min_fc1 = v41_sk * live_routes * 2 * int(launch.intermediate_size)
        if int(buffers.fc1.numel()) < v41_min_fc1:
            raise ValueError(
                f"V4.1 MUL1 decode fc1 buffer needs {v41_min_fc1} fp16 elements "
                f"(split_k={v41_sk}), got {int(buffers.fc1.numel())}"
            )
        v41_min_sc = int(getattr(launch, "v41_mul1_fc2_scratch_bytes", 0))
        if int(buffers.fc2_scratch.numel()) * int(buffers.fc2_scratch.element_size()) < v41_min_sc:
            raise ValueError(
                f"V4.1 MUL1 decode fc2_scratch buffer needs >= {v41_min_sc} bytes, "
                f"got {int(buffers.fc2_scratch.numel()) * int(buffers.fc2_scratch.element_size())}"
            )
        if int(buffers.workspace.numel()) < 4:
            raise ValueError(
                f"V4.1 MUL1 decode workspace needs >= 4 int32 words, got {int(buffers.workspace.numel())}"
            )
        packed = buffers.packed_route_indices
        raw_topk_ids = topk_ids.reshape(-1)
        block_experts = buffers.block_expert_ids
        packed_count = buffers.packed_route_count
    elif launch.direct_topk_routes:
        # Map global expert ids inside the cooperative grid. Uniform Trellis
        # already follows this contract; saving one launch per MoE layer is
        # material for speculative decode's tiny direct-route batches.
        packed = buffers.packed_route_indices[:live_routes]
        raw_topk_ids = topk_ids.reshape(-1)
        block_experts = buffers.block_expert_ids
        packed_count = buffers.packed_route_count
    else:
        packed, block_experts, packed_count = pack_topk_routes_by_expert(
            topk_ids,
            launch.moe_block_size,
            binding.route_num_experts,
            expert_map=binding.global_to_combined,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
            live_rows_ptr=live_rows_ptr if bool(getattr(launch, "live_rows", False)) else None,
        )
        raw_topk_ids = topk_ids.reshape(-1)
    stream = current_cuda_stream()
    fitq_extra_kwargs = (
        {
            "down_svh_ptr": binding.down_svh_ptr,
            "output_ptr": make_ptr(
                cutlass.Int64 if launch.row_addresses
                else cutlass.BFloat16
                if launch.topk_sum.full_rotation_output_dtype == "bf16"
                else cutlass.Float32,
                buffers.output.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            "accum_shift": Int32(fitq_accum_shift),
            **(_fitq_ws_a8_fc2_passes(launch, binding, buffers, topk_ids, topk_weights, packed,
                                      block_experts, packed_count, x) if launch.row_addresses else {}),
        }
        if fitq_fused
        else (
            {
                "down_svh_ptr": binding.down_svh_ptr,
                "output_ptr": make_ptr(
                    cutlass.BFloat16
                    if launch.topk_sum.full_rotation_output_dtype == "bf16"
                    else cutlass.Float32,
                    buffers.output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
            }
            if getattr(launch, "fitq_ws_a16_fused_out", False)
            else {}
        )
    )
    live_rows_cute_ptr = (
        make_ptr(
            cutlass.Int32,
            0 if live_rows_ptr is None else live_rows_ptr.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        )
        if bool(getattr(launch, "live_rows", False))
        else None
    )
    if live_rows_cute_ptr is not None:
        fitq_extra_kwargs = {**fitq_extra_kwargs, "live_rows_ptr": live_rows_cute_ptr}
    launch.compiled(
        make_ptr(
            cutlass.Int64 if launch.row_addresses else cutlass.Uint8 if wire_input else _cutlass_element_dtype(launch.rotation_input_dtype),
            x.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        buffers.rotation_gate.view(-1),
        buffers.rotation_up.view(-1),
        *binding.tier_pointers[0],
        *binding.tier_pointers[1],
        buffers.fc1.view(-1),
        buffers.activated.view(-1),
        buffers.fc2.view(-1),
        packed,
        raw_topk_ids,
        block_experts,
        packed_count,
        binding.descriptor_map_ptr,
        binding.global_to_combined_ptr,
        make_ptr(
            cutlass.Float32,
            topk_weights.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        buffers.fc1_scratch,
        buffers.fc2_scratch,
        buffers.workspace,
        binding.intermediate_rotations_ptr,
        binding.gate_suh_ptr,
        binding.up_suh_ptr,
        make_ptr(
            cutlass.Uint8,
            launch.trellis_lut.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        Int32(launch.tier0_num_experts),
        Int32(launch.tier1_num_experts),
        Int32(binding.fc2_counts[0]),
        Int32(binding.fc2_counts[1]),
        m,
        max(int(launch.blocks_per_sm) * int(launch.sms), 1),
        stream,
        tier0_gate_experts=Int32(binding.gate_counts[0]),
        tier1_gate_experts=Int32(binding.gate_counts[1]),
        tier0_up_experts=Int32(binding.up_counts[0]),
        tier1_up_experts=Int32(binding.up_counts[1]),
        route_num_experts=Int32(binding.route_num_experts),
        **fitq_extra_kwargs,
    )
    topk_sum_extra_args = (Int32(fitq_accum_shift),) if fitq_fused else ()
    if live_rows_cute_ptr is not None and bool(getattr(launch.topk_sum, "live_rows", False)):
        topk_sum_extra_args = (*topk_sum_extra_args, live_rows_cute_ptr)
    launch.topk_sum.compiled(
        make_ptr(
            cutlass.BFloat16 if fc2_is_bf16 else cutlass.Float16,
            (
                buffers.workspace.data_ptr() + 1536
                if fitq_fused
                and not getattr(launch, "fitq_ws_a8_in_kernel_finalize", False)
                else buffers.fc2.data_ptr()
            ),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Int64 if launch.row_addresses else (
                cutlass.BFloat16
                if launch.topk_sum.full_rotation_output_dtype == "bf16"
                else cutlass.Float32
            ),
            buffers.output.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32,
            topk_weights.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Int32 if topk_ids.dtype == torch.int32 else cutlass.Int64,
            topk_ids.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4 if topk_ids.dtype == torch.int32 else 8,
        ),
        binding.global_to_combined_ptr,
        binding.down_svh_ptr,
        Int32(launch.topk_sum.num_experts),
        Int32(launch.topk_sum.route_num_experts),
        m,
        stream,
        *topk_sum_extra_args,
    )
    return buffers.output[:m]


def _mixed_trellis3_projection_counts(
    name: str,
    values: tuple[int, int, int] | None,
    defaults: tuple[int, int, int],
) -> tuple[int, int, int]:
    if values is None:
        return defaults
    if (
        not isinstance(values, tuple)
        or len(values) != 3
        or any(
            not isinstance(value, int) or isinstance(value, bool) for value in values
        )
    ):
        raise TypeError(
            f"three-tier mixed Trellis {name} must contain three integer counts"
        )
    return tuple(int(value) for value in values)


def bind_mixed_trellis3(
    tier0: MixedTrellisTier,
    tier1: MixedTrellisTier,
    tier2: MixedTrellisTier,
    global_to_combined: torch.Tensor,
    descriptor_map: torch.Tensor,
    rotations: MixedTrellisRotations,
    launch: MixedTrellis3CompileResult,
    *,
    gate_experts: tuple[int, int, int] | None = None,
    up_experts: tuple[int, int, int] | None = None,
) -> MixedTrellis3Binding:
    """Validate immutable K3/K4/K5 artifacts and bind their launch pointers."""

    _require_capture_safe_descriptor_metadata(descriptor_map)
    if (gate_experts is None) != (up_experts is None):
        raise ValueError(
            "mixed Trellis projection-tight storage requires paired "
            "gate_experts/up_experts"
        )
    counts = (
        int(launch.tier0_num_experts),
        int(launch.tier1_num_experts),
        int(launch.tier2_num_experts),
    )
    gate_counts = _mixed_trellis3_projection_counts(
        "gate_experts", gate_experts, counts
    )
    up_counts = _mixed_trellis3_projection_counts("up_experts", up_experts, counts)
    tiers = (tier0, tier1, tier2)
    bits = (launch.tier0_bits, launch.tier1_bits, launch.tier2_bits)
    device = tier0.w13.device
    fc2_counts_list: list[int] = []
    for tier_id, (tier, expected_experts, tier_bits) in enumerate(
        zip(tiers, counts, bits, strict=True)
    ):
        actual_experts = int(tier.num_experts)
        if actual_experts != expected_experts:
            raise ValueError(
                f"mixed Trellis tier{tier_id} has {actual_experts} experts, "
                f"expected the launch-plan count {expected_experts}"
            )
        tier_codebook = (
            normalize_codebook(tier.trellis_codebook)
            if isinstance(tier.trellis_codebook, int)
            and not isinstance(tier.trellis_codebook, bool)
            else str(tier.trellis_codebook).strip().lower()
        )
        if tier_codebook != launch.trellis_codebook:
            raise ValueError(
                f"mixed Trellis tier{tier_id} uses codebook {tier_codebook!r}, "
                f"expected the launch-plan codebook {launch.trellis_codebook!r}"
            )
        launch_tile_order = normalize_fitq2_tile_order(
            getattr(launch, "tile_order", FITQ2_TILE_ORDER_INPUT_MAJOR)
        )
        launch_layout = getattr(launch, "fitq2_routed_layout", None)
        expected_layout = fitq2_routed_layout_tag(launch.trellis_codebook, launch_tile_order)
        if launch_layout is not None and launch_layout != expected_layout:
            raise ValueError(
                f"mixed Trellis launch fitq2_routed_layout {launch_layout!r} disagrees with "
                f"codebook {launch.trellis_codebook!r} / tile_order {launch_tile_order!r} "
                f"(expected {expected_layout!r})"
            )
        tier_tile_order = normalize_fitq2_tile_order(
            getattr(tier, "tile_order", FITQ2_TILE_ORDER_INPUT_MAJOR)
        )
        if tier_tile_order != launch_tile_order:
            raise ValueError(
                f"mixed Trellis tier{tier_id} uses tile_order {tier_tile_order!r}, "
                f"expected the launch-plan tile_order {launch_tile_order!r}"
            )
        fc2_counts_list.append(
            _validate_mixed_trellis_tier_storage(
                name=f"tier{tier_id}",
                tier=tier,
                expected_experts=expected_experts,
                bits=tier_bits,
                hidden_size=launch.hidden_size,
                intermediate_size=launch.intermediate_size,
                device=device,
                gate_experts=gate_counts[tier_id],
                up_experts=up_counts[tier_id],
            )
        )
    fc2_counts = (fc2_counts_list[0], fc2_counts_list[1], fc2_counts_list[2])

    total_experts = sum(counts)
    route_num_experts = _mixed_route_num_experts(
        global_to_combined, int(launch.topk_sum.route_num_experts)
    )
    for name, mapping, expected_entries in (
        ("global_to_combined", global_to_combined, route_num_experts),
        ("descriptor_map", descriptor_map, 3 * total_experts),
    ):
        if (
            mapping.dtype != torch.int32
            or mapping.device != device
            or not mapping.is_contiguous()
            or int(mapping.numel()) != expected_entries
        ):
            raise ValueError(
                f"mixed Trellis {name} must be contiguous int32 on {device} "
                f"with {expected_entries} elements"
            )
    _check_descriptor_projection_counts(
        descriptor_map,
        total_experts,
        gate_counts=gate_counts,
        up_counts=up_counts,
        fc2_counts=fc2_counts,
        descriptor_bits=_descriptor_bits(route_num_experts),
    )
    if rotations.gate_suh is None:
        raise ValueError("mixed Trellis gate SUH is required for three-tier launches")
    for name, table, expected_elements in (
        (
            "intermediate rotations",
            rotations.intermediate,
            total_experts * 3 * launch.intermediate_size,
        ),
        (
            "gate SUH",
            rotations.gate_suh,
            (1 if launch.broadcast_suh else total_experts) * launch.hidden_size,
        ),
        (
            "up SUH",
            rotations.up_suh,
            (1 if launch.broadcast_suh else total_experts) * launch.hidden_size,
        ),
        (
            "down SVH",
            rotations.down_svh,
            (1 if launch.broadcast_svh else total_experts) * launch.hidden_size,
        ),
    ):
        if (
            table.dtype != torch.float16
            or table.device != device
            or not table.is_contiguous()
            or int(table.numel()) != expected_elements
            or int(table.data_ptr()) % 16 != 0
        ):
            raise ValueError(
                f"mixed Trellis {name} must be contiguous fp16 on {device} "
                f"with {expected_elements} elements and at least 16-byte alignment"
            )

    return MixedTrellis3Binding(
        launch=launch,
        tiers=tiers,
        global_to_combined=global_to_combined,
        descriptor_map=descriptor_map,
        rotations=rotations,
        gate_counts=gate_counts,
        up_counts=up_counts,
        fc2_counts=fc2_counts,
        total_experts=total_experts,
        route_num_experts=route_num_experts,
        device=device,
        tier_pointers=tuple(_mixed_trellis_tier_pointers(tier) for tier in tiers),
        descriptor_map_ptr=make_ptr(
            cutlass.Int32,
            descriptor_map.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        intermediate_rotations_ptr=make_ptr(
            cutlass.Float16,
            rotations.intermediate.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        gate_suh_ptr=make_ptr(
            cutlass.Float16,
            rotations.gate_suh.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        up_suh_ptr=make_ptr(
            cutlass.Float16,
            rotations.up_suh.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        global_to_combined_ptr=make_ptr(
            cutlass.Int32,
            global_to_combined.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        down_svh_ptr=make_ptr(
            cutlass.Float16,
            rotations.down_svh.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
    )


def run_bound_mixed_trellis3(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    binding: MixedTrellis3Binding,
    buffers: MixedTrellisBuffers,
) -> torch.Tensor:
    """Run a graph-safe K3/K4/K5 launch from a validated binding."""

    launch = binding.launch
    if x.ndim != 2 or int(x.shape[1]) != int(launch.hidden_size):
        raise ValueError(
            "mixed Trellis input must have shape "
            f"[M, {int(launch.hidden_size)}], got {tuple(x.shape)}"
        )
    m = int(x.shape[0])
    if m <= 0:
        raise ValueError(f"mixed Trellis requires at least one active row, got {m}")
    if m > launch.size_m:
        raise ValueError(f"active rows {m} exceed launch capacity {launch.size_m}")
    expected_route_shape = (m, int(launch.top_k))
    for name, tensor in (("topk_ids", topk_ids), ("topk_weights", topk_weights)):
        if tuple(tensor.shape) != expected_route_shape:
            raise ValueError(
                f"mixed Trellis {name} must have shape {expected_route_shape}, "
                f"got {tuple(tensor.shape)}"
            )
    expected_input_dtype = (
        torch.bfloat16 if launch.rotation_input_dtype == "bf16" else torch.float16
    )
    for name, tensor, expected_dtype in (
        ("input", x, expected_input_dtype),
        ("topk_ids", topk_ids, launch.route_ids_dtype),
        ("topk_weights", topk_weights, torch.float32),
    ):
        if tensor.dtype != expected_dtype:
            raise TypeError(
                f"mixed Trellis {name} must be {expected_dtype}, got {tensor.dtype}"
            )
        if tensor.device != binding.device:
            raise ValueError(
                f"mixed Trellis {name} must be on {binding.device}, got {tensor.device}"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"mixed Trellis {name} must be contiguous")
    expected_output_dtype = (
        torch.bfloat16
        if launch.topk_sum.full_rotation_output_dtype == "bf16"
        else torch.float32
    )
    expected_output_shapes = {
        (m, launch.hidden_size),
        (launch.size_m, launch.hidden_size),
    }
    if (
        tuple(buffers.output.shape) not in expected_output_shapes
        or buffers.output.dtype != expected_output_dtype
        or buffers.output.device != binding.device
        or not buffers.output.is_contiguous()
        or int(buffers.output.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            "mixed Trellis3 output buffer must be contiguous, 16-byte-aligned "
            f"{expected_output_dtype} with live [{m},{launch.hidden_size}] or "
            f"capacity [{launch.size_m},{launch.hidden_size}] shape on "
            f"{binding.device}"
        )
    if int(x.data_ptr()) % 16 != 0:
        raise ValueError("mixed Trellis input must have at least 16-byte alignment")

    required_route_slots = max_packed_route_slots(
        m * launch.top_k, launch.moe_block_size, binding.route_num_experts
    )
    required_route_blocks = (
        required_route_slots + launch.moe_block_size - 1
    ) // launch.moe_block_size
    if required_route_blocks > launch.max_m_blocks:
        raise RuntimeError(
            "mixed Trellis request requires "
            f"{required_route_blocks} route blocks, but the launch supports "
            f"{launch.max_m_blocks}"
        )
    if buffers.packed_route_indices.numel() < required_route_slots:
        raise RuntimeError(
            "mixed Trellis packed-route buffer is below request capacity"
        )
    if buffers.block_expert_ids.numel() < required_route_blocks:
        raise RuntimeError(
            "mixed Trellis block-expert buffer is below request capacity"
        )
    packed, block_experts, packed_count = pack_topk_routes_by_expert(
        topk_ids,
        launch.moe_block_size,
        binding.route_num_experts,
        expert_map=binding.global_to_combined,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
    )
    stream = current_cuda_stream()

    launch.compiled(
        make_ptr(
            _cutlass_element_dtype(launch.rotation_input_dtype),
            x.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        buffers.rotation_gate.view(-1),
        buffers.rotation_up.view(-1),
        *binding.tier_pointers[0],
        *binding.tier_pointers[1],
        *binding.tier_pointers[2],
        buffers.fc1.view(-1),
        buffers.activated.view(-1),
        buffers.fc2.view(-1),
        packed,
        block_experts,
        packed_count,
        binding.descriptor_map_ptr,
        make_ptr(
            cutlass.Float32,
            topk_weights.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        buffers.fc1_scratch,
        buffers.fc2_scratch,
        buffers.workspace,
        binding.intermediate_rotations_ptr,
        binding.gate_suh_ptr,
        binding.up_suh_ptr,
        make_ptr(
            cutlass.Uint8,
            launch.trellis_lut.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        Int32(int(launch.tier0_num_experts)),
        Int32(int(launch.tier1_num_experts)),
        Int32(int(launch.tier2_num_experts)),
        Int32(binding.fc2_counts[0]),
        Int32(binding.fc2_counts[1]),
        Int32(binding.fc2_counts[2]),
        m,
        max(int(launch.blocks_per_sm) * int(launch.sms), 1),
        stream,
        tier0_gate_experts=Int32(binding.gate_counts[0]),
        tier1_gate_experts=Int32(binding.gate_counts[1]),
        tier2_gate_experts=Int32(binding.gate_counts[2]),
        tier0_up_experts=Int32(binding.up_counts[0]),
        tier1_up_experts=Int32(binding.up_counts[1]),
        tier2_up_experts=Int32(binding.up_counts[2]),
    )
    launch.topk_sum.compiled(
        make_ptr(
            cutlass.Float16,
            buffers.fc2.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            (
                cutlass.BFloat16
                if launch.topk_sum.full_rotation_output_dtype == "bf16"
                else cutlass.Float32
            ),
            buffers.output.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32,
            topk_weights.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Int32 if topk_ids.dtype == torch.int32 else cutlass.Int64,
            topk_ids.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4 if topk_ids.dtype == torch.int32 else 8,
        ),
        binding.global_to_combined_ptr,
        binding.down_svh_ptr,
        Int32(launch.topk_sum.num_experts),
        Int32(launch.topk_sum.route_num_experts),
        m,
        stream,
    )
    return buffers.output[:m]


__all__ = [
    "MixedTrellisBuffers",
    "MixedTrellisBinding",
    "MixedTrellisCompileResult",
    "MixedTrellis3CompileResult",
    "MixedTrellis3Binding",
    "MixedTrellisRotations",
    "W4A16MixedTrellis3Kernel",
    "bind_mixed_trellis",
    "bind_mixed_trellis3",
    "build_ordered_maps",
    "build_projection_tiered_maps",
    "build_tiered_maps",
    "combine_trellis_rotations",
    "compile_mixed_trellis",
    "compile_mixed_trellis3",
    "make_mixed_trellis_buffers",
    "make_mixed_trellis3_buffers",
    "run_bound_mixed_trellis",
    "run_bound_mixed_trellis3",
    "warmup_mixed_trellis_route_pack",
]
