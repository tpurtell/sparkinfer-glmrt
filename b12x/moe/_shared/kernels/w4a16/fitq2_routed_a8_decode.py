"""Opt-in routed INT8 (``s8 x s8`` IMMA) decode for FITQ 2.0 mixed-tier MoE layers (#1052, shared with #1057 part B).

Code-generic: any FITQ 2.0 routed decoder that produces exact INT8 option-C registers feeds it, the codes below
2 bits (:mod:`.fitq2_lowbit`) and ``fq2 .. fq4p5`` / ``fq6`` (:mod:`.fitq2_routed`), one tier per code. Selected only
by ``compile_mixed_trellis(..., activations="a8", a8_decode=True)``; every default plan keeps today's A16 kernels.
Rows ``1..64`` (``moe_block_size == 8``), SM120 and SM121 from one source.

Numeric contract (FORMAT_2_DEV sections 2.2 and 4; the A16 route with only its two GEMMs replaced):

- Activations are the A16 decode's FP16 values: the rotated inputs ``fp16(H128(fp16(x * suh)))`` and the activated
  intermediate ``fp16(H128(act(H128(fc1) * sv) * sd))``, computed with the same driver primitives as the SM120 FITQ
  A16 decode (``rot_kernel`` / ``_activate_h128_quad``) but kept in natural ``k`` order. Each ``(route, K128)`` block
  is quantised in FP32 as dense part A does: ``amax = max(max |x|, 1e-8)``, ``a = rne(fl(x * fl(127 / amax)))``,
  block factor ``s = fl(amax / 127)`` (no input block scales here).
- Weights are the decoders' exact INT8 fragments ``f = mul * q - offset`` with the code's centre already removed:
  ``2q - 2*centre`` (``mul = 2``) for the low codes and ``fq2 .. fq4p5``, ``q - 120`` for ``fq6``. The row factor is
  the A16 one, ``fl(fl(s_row) * u)``, ``u`` = ``unit / 2`` (``unit`` for fq6): the bound table's runtime header for the
  Q codes, the static unit for ``fitq_t4`` / ``fitq_q4k6``. No centre term, so no ``S`` sums.
- ``fq5`` / ``fq5p5`` hold ``q - floor(centre)`` and would need a half-unit ``-0.5 * S`` correction: refused (fail
  closed) in this first version.
- FP32 order (the bitwise contract; it depends on the shape only, never on rows or routes): per output
  ``(route, n)`` and K1024 split ``p`` (K128 blocks ``8p .. 8p + 7``), ``T_p = fma(fl(acc_kb), s_kb, T_p)``
  ascending from 0; ``v = ((0 + T_0) + T_1) + ...``; ``y = fp16(v * fl(fl(s_row) * u))``. ``acc_kb`` is the exact
  INT32 block dot product (``|acc| < 2^22``, read through the ``2^23 + 2^22`` magic as ``ws_a8`` does).

Kernels (one stream, programmatic dependent launch between them):

1. ``rot_quant_kernel``: one warp per ``(route, K128 block)`` of the hidden input: suh, H128, FP16, quantise; gate
   and up rows. 2. ``gemm_kernel`` FC1: one CTA per ``(route block of 8 rows, nt N16 tiles)``; weights on the IMMA A
   side (``m16`` = one N16 tile), the block's 8 route rows on B (``n8``): one ``m16n8k32`` per K32. 3.
   ``act_quant_kernel``: intermediate rotation + activation + FP16 + quantise. 4. ``gemm_kernel`` FC2, writing
   ``fc2[route, H]`` FP16 for the existing top-k sum (output rotation and combine).

Paired dispatch: a route block's expert resolves through the projection descriptor (``tier << bits | local``) and the
CTA takes ONE uniform branch per tier around its whole K loop, each branch specialised for its code (decoder, tile
words, unit). Weight tiles reach the decoders through a per-warp shared-memory ring (8-byte ``cp.async`` chunks,
any even tile width); all tier/expert tile addressing lives in :meth:`W4A16MixedTrellisFitqA8Decode._tile_addr`
so an N64-major restaging (#1060) changes that one helper. fq4 / fq6 words are read only through C6's
``fitq2_k8_*`` helpers (their staging is the loader's and prepare's business, never this kernel's).

Workspaces are the fixed A16 decode buffers, reinterpreted (:func:`a8r_scratch_layout`): INT8 inputs in
``rotation_gate`` (later overwritten by the FC2 output, as in A16), block factors in ``rotation_up``, INT8
activations in ``activated``. Nothing allocates at run time; grids follow the live route-block count.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    cp_async_u64_shared_global,
    cvt_bf16x2_to_f16x2_via_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_f32,
    ld_global_nc_v2_u32,
    ld_shared_v4_u32,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x.gemm.trellis_linear._fitq2 import (
    FITQ2_CODES,
    fitq2_codes_to_s8x4x2,
    fitq2_lane_codes,
    fitq2_lane_states,
    fitq2_s8_fragment,
)
from b12x.gemm.trellis_linear._fitq_a8 import _fmax_abs_f32, _fmax_f32
from b12x.gemm.trellis_linear._fitq_a8_decode import (
    A8D_AMAX_FLOOR,
    A8D_SMEM_LIMIT,
    _div_rn_f32,
    _f32_bits,
    _ld_dep_v4,
    _mul_rn_f32,
    _quant4_s8,
)
from b12x.gemm.trellis_linear._fitq_srow import load_srow_pair
from b12x.gemm.trellis_linear._native import add_rn_f32
from b12x.moe._shared.kernels.activations import SITU_DEFAULT_BETA, SITU_DEFAULT_LINEAR_BETA

from .fitq2_lowbit import FITQ2_LOW_CODES, fitq2_low_decode, fitq2_low_kind, fitq2_low_lane_consts
from .fitq2_routed import (
    FITQ2_K8_KINDS,
    fitq2_k8_lane_consts,
    fitq2_k8_lane_offsets,
    fitq2_k8_load_shared,
    fitq2_k8_to_s8x4x2,
    fitq2_kind,
    fitq2_n64_major_tile_offset_u32,
)
from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_k4 import _ld_global_cg_v2_u32
from .ws_a8 import A8_MAGIC_BITS, a8_rescale, imma_m16n8k32_s8

A8R_VERSION = 1
A8R_MAX_ROWS = 64
A8R_BUCKETS = (8, 16, 32, 48, 64)
A8R_STAGES = 3
A8R_CODES = ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
             "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq6")
# q - floor(centre) fragments (half-unit centre): need a -0.5 * S correction this version does not carry.
A8R_REFUSED = ("fq5", "fq5p5")
A8R_ACTIVATIONS = ("silu", "silu_post_clamp", "situ")
_HEURISTIC_SMEM = 48 * 1024


# --------------------------------------------------------------------------------------------- host contract
def a8r_kind(code) -> str:
    """Canonical FITQ 2.0 name of a routed tier code (``fitq_fq1`` -> ``fq1``, ``fitq_t4`` -> ``fq4``); refuses the
    wide half-centre codes and anything without an exact INT8 routed decoder."""
    try:
        kind = fitq2_kind(code)
    except ValueError:
        raise ValueError(f"routed INT8 decode: unknown FITQ code {code!r}") from None
    if kind in A8R_REFUSED:
        raise ValueError(f"routed INT8 decode does not support {kind} (q - floor(centre) fragments need a half-unit "
                         "correction); use the A16 decode")
    if kind not in A8R_CODES:
        raise ValueError(f"routed INT8 decode: no INT8 decoder for FITQ code {code!r}")
    return kind


def a8r_fragment(kind: str) -> tuple[int, int]:
    """``(mul, offset)`` of the INT8 weight fragment ``mul * q - offset`` (centre removed)."""
    if kind in FITQ2_LOW_CODES:
        return 2, FITQ2_LOW_CODES[kind].centre2
    return fitq2_s8_fragment(kind)


def a8r_fragment_bound(kind: str) -> int:
    """Largest ``|mul * q - offset|`` over the code's ``q`` range ``[0, 2*centre]`` (fq6: ``q <= 240``)."""
    mul, off = a8r_fragment(kind)
    qmax = (FITQ2_LOW_CODES[kind] if kind in FITQ2_LOW_CODES else FITQ2_CODES[kind]).centre2
    return max(off, mul * qmax - off)


def a8r_tier_kinds(tier_keys) -> tuple[str, str]:
    """Kinds of two FITQ width keys (checkpoint markers, e.g. 20050, 2020, 4, 1046) for the planner's refusals."""
    from b12x.moe._shared.trellis_codebooks import FITQ_CODES

    out = []
    for key in tier_keys:
        code = FITQ_CODES.get(int(key))
        if code is None:
            raise ValueError(f"routed INT8 decode: width key {key!r} is not a FITQ 2.0 code")
        out.append(a8r_kind(code))
    return tuple(out)


def a8r_scratch_layout(capacity_routes: int, hidden: int, intermediate: int) -> dict[str, tuple[str, int, int]]:
    """Where the INT8 decode keeps its state inside the fixed A16 decode buffers: ``name -> (buffer, byte offset,
    bytes)``. Lifetimes: the FC1 inputs live from the rotation to FC1's end; ``fc2`` (the FC2 output, A16's alias of
    ``rotation_gate``) and ``asc_act`` start after FC1 completes (programmatic-dependent-launch chain)."""
    r, h, i = int(capacity_routes), int(hidden), int(intermediate)
    return {
        "aq_gate": ("rotation_gate", 0, r * h),
        "aq_up": ("rotation_gate", r * h, r * h),
        "asc_gate": ("rotation_up", 0, r * (h // 128) * 4),
        "asc_up": ("rotation_up", r * (h // 128) * 4, r * (h // 128) * 4),
        "fc1": ("fc1", 0, r * 2 * i * 2),
        "aq_act": ("activated", 0, r * i),
        "asc_act": ("rotation_up", 0, r * (i // 128) * 4),
        "fc2": ("rotation_gate", 0, r * h * 2),
    }


def a8r_buffer_bytes(capacity_routes: int, hidden: int, intermediate: int) -> dict[str, int]:
    """Byte sizes of the A16 decode buffers (``make_mixed_trellis_buffers``, gated, FP16)."""
    r = int(capacity_routes)
    return {"rotation_gate": 2 * r * hidden, "rotation_up": 2 * r * hidden, "fc1": 2 * r * 2 * intermediate,
            "activated": 2 * r * intermediate}


def a8r_gemm_smem_bytes(k: int, nt: int, b_sub: int, tile_words: int, stages: int = A8R_STAGES) -> int:
    """Shared memory of one GEMM CTA: raw INT32 block sums of sub-warps 1.. (``b_sub > 1``), FP32 totals of splits
    1.., 512 B per (tile, slot), then one ``stages``-deep ring of 8 K16 tiles per warp."""
    splits = (k + 1023) // 1024
    bps = 8 // b_sub
    raw = nt * splits * (8 - bps) * 512 if b_sub > 1 else 0
    tot = nt * (splits - 1) * 512
    ring = nt * splits * b_sub * min(stages, bps) * 32 * tile_words
    return max(16, raw + tot + ring)


def _gemm_route(k: int, n16: int, rows: int, sm121: bool, tile_words: int) -> tuple[int, int]:
    """Heuristic ``(nt, b_sub)`` of one GEMM for a rows bucket (#1057 part B measures and replaces it). More rows
    mean more route blocks and so fewer CTAs per block are needed; GB10 has a quarter of the SMs."""
    splits = (k + 1023) // 1024
    if splits > 32:
        raise ValueError(f"routed INT8 decode supports K <= 32768, got K={k}")
    nt = 1 if rows <= 8 else 2 if rows <= 32 else 4
    if sm121:
        nt *= 2
    while nt > 1 and (n16 % nt or nt * splits > 32):
        nt //= 2
    blocks = min(8, k // 128)
    while True:
        for b_sub in (8, 4, 2, 1):
            if b_sub <= blocks and nt * splits * b_sub <= max(8, nt * splits) \
                    and a8r_gemm_smem_bytes(k, nt, b_sub, tile_words) <= _HEURISTIC_SMEM:
                return nt, b_sub
        if nt == 1:
            return 1, 1  # over the heuristic budget; the kernel checks the hardware limit
        nt //= 2


def a8r_routes(hidden: int, intermediate: int, *, max_rows: int = A8R_MAX_ROWS, sm121: bool = False,
               tile_words: int = 32):
    """``((rows bucket, (fc1 nt, fc1 b_sub), (fc2 nt, fc2 b_sub)), ...)`` up to the bucket holding ``max_rows``,
    consecutive equal routes merged (the larger bucket bound kept). Routes never change the bits."""
    if not 0 < max_rows <= A8R_MAX_ROWS:
        raise ValueError(f"routed INT8 decode supports capacity 1..{A8R_MAX_ROWS} rows, got {max_rows}")
    routes = []
    for rows in A8R_BUCKETS:
        cfg = (rows, _gemm_route(hidden, intermediate // 16, rows, sm121, tile_words),
               _gemm_route(intermediate, hidden // 16, rows, sm121, tile_words))
        if routes and routes[-1][1:] == cfg[1:]:
            routes[-1] = cfg
        else:
            routes.append(cfg)
        if rows >= max_rows:
            break
    return tuple(routes)


def a8r_check_routes(hidden: int, intermediate: int, routes, tile_words: int) -> int:
    """Validate routes against both GEMMs, each with its own per-projection N16 count (FC1: ``I/16`` per gate/up
    projection, FC2: ``H/16``; never inferred from K, so ``H == I`` is fine). Returns the largest CTA shared
    memory in bytes."""
    smem = 0
    for _, fc1_cfg, fc2_cfg in routes:
        for name, k, n16, (nt, b_sub) in (("FC1", hidden, intermediate // 16, fc1_cfg),
                                          ("FC2", intermediate, hidden // 16, fc2_cfg)):
            splits = (k + 1023) // 1024
            if nt not in (1, 2, 4, 8) or b_sub not in (1, 2, 4, 8) or n16 % nt:
                raise ValueError(f"routed INT8 decode {name} route (nt={nt}, b_sub={b_sub}) does not tile its "
                                 f"{n16} N16 tiles per projection")
            if nt * splits * b_sub > 32:
                raise ValueError(f"routed INT8 decode {name} K={k}: route (nt={nt}, b_sub={b_sub}) needs "
                                 f"{nt * splits * b_sub} warps (> 32)")
            need = a8r_gemm_smem_bytes(k, nt, b_sub, tile_words)
            if need > A8D_SMEM_LIMIT:
                raise ValueError(f"routed INT8 decode {name} K={k}: route (nt={nt}, b_sub={b_sub}) needs {need} B "
                                 f"of shared memory (> {A8D_SMEM_LIMIT})")
            smem = max(smem, need)
    return smem


def a8r_validate_plan(*, size_m, hidden_size, intermediate_size, moe_block_size, activation, activations,
                      warp_specialized, trellis_codebook, tier_bits, options) -> tuple[str, str]:
    """The planner's opt-in refusals (``compile_mixed_trellis(a8_decode=True)``), before any device work. ``options``
    maps the remaining planner keywords to their values; each must hold its default. Returns the tier kinds."""
    from b12x.moe._shared.kernels.activations import is_gated_moe_activation, normalize_moe_activation
    from b12x.moe._shared.trellis_codebooks import FITQ, normalize_mixed_codebook

    if activations != "a8":
        raise ValueError("a8_decode requires activations='a8'")
    if warp_specialized:
        raise ValueError("a8_decode is the routed decode (warp_specialized=False); prefill INT8 runs on FITQ WS A8")
    if normalize_mixed_codebook(trellis_codebook) != FITQ:
        raise ValueError("a8_decode requires the FITQ codebook")
    act = normalize_moe_activation(activation)
    if not is_gated_moe_activation(act) or act not in A8R_ACTIVATIONS:
        raise ValueError(f"a8_decode supports gated {A8R_ACTIVATIONS}, got {activation!r}")
    if not 0 < int(size_m) <= A8R_MAX_ROWS:
        raise ValueError(f"a8_decode supports capacity 1..{A8R_MAX_ROWS} rows (the decode cap), got {size_m}")
    if int(moe_block_size) != 8:
        raise ValueError("a8_decode requires moe_block_size=8 (one IMMA n8 per route block)")
    if int(hidden_size) % 128 or int(intermediate_size) % 128 or int(hidden_size) > 32768 \
            or int(intermediate_size) > 32768:
        raise ValueError("a8_decode requires hidden and intermediate sizes that are multiples of 128, at most 32768")
    defaults = {
        "direct_topk_routes": False, "broadcast_suh": False, "broadcast_svh": False, "paired_boundary": None,
        "compact_weights": False, "token_major_rotation": False, "fused_input_rotation": False,
        "input_format": "bf16", "rotation_input_dtype": "bf16", "fc2_dtype": "fp16", "decode_schedule": None,
        "a8_schedule": None, "ws_accum_bits": None, "ws_shared_fc1_rotation": False, "ws_dynamic_tiles": False,
        "ws_input_stages": None, "ws_prerotate": None, "row_addresses": False, "live_rows": False,
        "ling_fixed64": False, "force_blocks_per_sm": None, "_kimi_tp6_override": None,
        "_k4_decode_override": None, "_mul1_routed_decode_override": None,
        "_sm121_mul1_routed_decode_override": None,
    }
    for name, value in options.items():
        if name in defaults and value != defaults[name]:
            raise ValueError(f"a8_decode does not support {name}={value!r}")
    return a8r_tier_kinds(tier_bits)


# --------------------------------------------------------------------------------------------- device helpers
@dsl_user_op
def _ld_dep_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Coherent scalar load of scratch written by the PDL primary grid, ordered after ``griddepcontrol.wait``."""
    return Float32(llvm.inline_asm(T.f32(), [Int64(addr).ir_value(loc=loc, ip=ip)], "ld.global.f32 $0, [$1];",
                                   "=f,l", has_side_effects=True, is_align_stack=False,
                                   asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@cute.jit
def _fp16_round4(v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    """The A16 path's FP16 activations, back in FP32 (exact)."""
    f0, f1 = f16x2_to_f32x2(pack_f32x2_to_f16x2(v0, v1))
    f2, f3 = f16x2_to_f32x2(pack_f32x2_to_f16x2(v2, v3))
    return f0, f1, f2, f3


@cute.jit
def _quant_block_quad(f0: Float32, f1: Float32, f2: Float32, f3: Float32):
    """One warp's K128 block (lane ``l`` holds naturals ``4l .. 4l+3``): dense part A's quantiser math (same PTX
    primitives and order). Returns the lane's INT8x4 word and the block factor ``fl(amax / 127)``."""
    amax = _fmax_abs_f32(Float32(0.0), f0)
    amax = _fmax_abs_f32(amax, f1)
    amax = _fmax_abs_f32(amax, f2)
    amax = _fmax_abs_f32(amax, f3)
    for si in cutlass.range_constexpr(5):
        amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
    amax = _fmax_f32(amax, Float32(A8D_AMAX_FLOOR))
    inv = _div_rn_f32(Float32(127.0), amax)
    return _quant4_s8(f0, f1, f2, f3, inv), _div_rn_f32(amax, Float32(127.0))


@cute.jit
def _lane_block_word(lane: Int32) -> Int32:
    """Byte offset of the lane's word in a block's lane-order store: naturals ``16i + 4c`` (``i = lane >> 2``,
    ``c = lane & 3``) at word ``8c + i``, so GEMM lane ``(g, c)`` reads its B registers with two 16-byte loads."""
    return ((lane & Int32(3)) * Int32(8) + (lane >> Int32(2))) * Int32(4)


def _lane_consts(lane: Int32, kind: str):
    """Lane-only decoder constants, hoisted out of the K loop."""
    if fitq2_low_kind(kind) is not None:
        return fitq2_low_lane_consts(lane, kind)
    if kind in FITQ2_K8_KINDS:
        return fitq2_k8_lane_offsets(lane, kind), fitq2_k8_lane_consts(lane, kind)
    return None


def _decode_s8(tile_base: Int32, lane: Int32, consts, kind: str):
    """Exact INT8x4 option-C registers ``(h0, h1)`` of the shared tile at ``tile_base`` (all 32 lanes call)."""
    if fitq2_low_kind(kind) is not None:
        return fitq2_low_decode(tile_base, lane, consts, kind, "s8")
    if kind in FITQ2_K8_KINDS:
        (c_off, f_off), kc = consts
        c0, c1, f0, f1 = fitq2_k8_load_shared(tile_base, c_off, f_off, kind)
        return fitq2_k8_to_s8x4x2(c0, c1, f0, f1, kc, kind)
    x0, x1, f0, f1 = fitq2_lane_states(tile_base, lane, kind, global_tile=False)
    r0, r1 = fitq2_lane_codes(x0, x1, f0, f1, lane, kind)
    return fitq2_codes_to_s8x4x2(r0, r1, kind)


# --------------------------------------------------------------------------------------------- kernel
class W4A16MixedTrellisFitqA8Decode(W4A16MixedTrellisKernel):
    """Routed INT8 decode of a two-tier FITQ 2.0 layer: rot+quant, FC1, act+quant, FC2 (see the module docstring).
    The compiled entry has the mixed Trellis ABI (``W4A16MixedTrellisKernel.__call__``)."""

    def __init__(self, *, driver: W4A16FusedMoeKernel, tier0: W4A16FusedMoeKernel, tier1: W4A16FusedMoeKernel,
                 descriptor_bits: int = 9, routes=None):
        super().__init__(driver=driver, tier0=tier0, tier1=tier1, descriptor_bits=descriptor_bits,
                         paired_boundary=None, compact_weights=False, token_major_rotation=False)
        if (
            self.driver.trellis_codebook != "fitq"
            or not self.driver.activation_is_gated
            or str(self.driver.activation) not in A8R_ACTIVATIONS
            or self.driver.moe_block_size != 8
            or self.driver.direct_topk_routes
            or self.driver.fused_input_rotation
            or self.driver.broadcast_suh
            or self.driver.coupled_hadamard
            or self.driver.rotation_input_dtype != "bf16"
            or not 0 < int(self.size_m) <= A8R_MAX_ROWS
            or self.hidden_size % 128
            or self.intermediate_size % 128
        ):
            raise ValueError("routed INT8 decode requires a gated FITQ m8 decode (rows 1..64, K % 128 == 0, "
                             "per-expert SUH, BF16 input)")
        self.kinds = tuple(a8r_kind(t.fc1.fitq_code) for t in (self.tier0, self.tier1))
        self.tile_words = tuple(int(t.trellis_tile_u32) for t in (self.tier0, self.tier1))
        for kind, words in zip(self.kinds, self.tile_words):
            if words % 2:
                raise ValueError(f"routed INT8 decode stages 8-byte chunks; {kind} tile has {words} words")
        # None: the Q code's runtime unit / 2 in the bound row-scale table's header; else the static factor.
        self.static_units = tuple(None if t.fc1.fitq_q else float(t.fc1.fitq_output_unit)
                                  for t in (self.tier0, self.tier1))
        self.capacity_routes = int(self.size_m) * int(self.top_k)
        self.nkb_h = self.hidden_size // 128
        self.nkb_i = self.intermediate_size // 128
        layout = a8r_scratch_layout(self.capacity_routes, self.hidden_size, self.intermediate_size)
        sizes = a8r_buffer_bytes(self.capacity_routes, self.hidden_size, self.intermediate_size)
        for name, (buf, off, nbytes) in layout.items():
            if off + nbytes > sizes[buf]:
                raise ValueError(f"routed INT8 decode scratch {name} does not fit {buf}")
        self.layout = {name: off for name, (_, off, _) in layout.items()}
        if routes is None:
            from .fitq_ws_a8 import _resolve_target_cc

            routes = a8r_routes(self.hidden_size, self.intermediate_size, max_rows=int(self.size_m),
                                sm121=_resolve_target_cc() == (12, 1), tile_words=max(self.tile_words))
        self.routes = tuple((int(r), tuple(f1), tuple(f2)) for r, f1, f2 in routes)
        if not self.routes or self.routes[-1][0] < int(self.size_m):
            raise ValueError("routed INT8 decode routes must cover the planned capacity")
        smem = a8r_check_routes(self.hidden_size, self.intermediate_size, self.routes, max(self.tile_words))
        # The planner's shared-memory check reads this (the INT8 GEMM CTAs are the largest consumers).
        self.shared_words = (smem + 3) // 4

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (("fitq_a8_decode", A8R_VERSION, self.kinds, self.tile_words,
                                         self.static_units, self.routes, A8R_STAGES),)

    # ------------------------------------------------------------------ addressing (the one helper)
    @cute.jit
    def _tile_addr(self, w_base: Int64, is_fc1: cutlass.Constexpr, proj: Int32, local: Int32, gate_cnt: Int32,
                   k16: Int32, n16: Int32, tile_words: cutlass.Constexpr) -> Int64:
        """Global byte address of K16 row ``k16``, N16 tile ``n16`` of tier-local expert ``local`` (FC1: projection
        ``proj`` of the projection-major ``[2, E_gate, H/16, I/16, W]`` W13; FC2: ``[E, I/16, H/16, W]`` W2)."""
        if cutlass.const_expr(self.fitq_n64_major):
            if cutlass.const_expr(is_fc1):
                k_tiles = self.hidden_size // 16
                n_tiles = self.intermediate_size // 16
                expert_u32 = (Int64(proj) * Int64(gate_cnt) + Int64(local)) * Int64(k_tiles * n_tiles * tile_words)
            else:
                k_tiles = self.intermediate_size // 16
                n_tiles = self.hidden_size // 16
                expert_u32 = Int64(local) * Int64(k_tiles * n_tiles * tile_words)
            return w_base + (
                expert_u32 + fitq2_n64_major_tile_offset_u32(k16, n16, k_tiles, n_tiles, tile_words)
            ) * Int64(4)
        if cutlass.const_expr(is_fc1):
            tile = ((Int64(proj) * Int64(gate_cnt) + Int64(local)) * Int64(self.hidden_size // 16)
                    + Int64(k16)) * Int64(self.intermediate_size // 16) + Int64(n16)
        else:
            tile = (Int64(local) * Int64(self.intermediate_size // 16) + Int64(k16)) \
                * Int64(self.hidden_size // 16) + Int64(n16)
        return w_base + tile * Int64(4 * tile_words)

    # ------------------------------------------------------------------ 1. rotation + quantisation
    @cute.kernel
    def rot_quant_kernel(self, x_input: cute.Tensor, gate_suh: cute.Tensor, up_suh: cute.Tensor,
                         raw_topk_ids: cute.Tensor, global_to_combined: cute.Tensor, rotation_gate: cute.Tensor,
                         rotation_up: cute.Tensor, route_num_experts: Int32, total_experts: Int32, active_m: Int32):
        """One warp per ``(route, K128 block)``: the SM120 FITQ A16 ``rot_kernel`` math (BF16 -> FP16 times SUH,
        H128 pair, FP16) in natural order, then both rows quantised."""
        cute.arch.griddepcontrol_launch_dependents()
        tid = Int32(cute.arch.thread_idx()[0])
        cta = Int32(cute.arch.block_idx()[0])
        lane = tid & Int32(31)
        unit = cta * Int32(8) + (tid >> Int32(5))
        nblk = Int32(self.nkb_h)
        if unit < active_m * Int32(self.top_k) * nblk:
            tb = unit // Int32(self.top_k)
            k = unit - tb * Int32(self.top_k)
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
                col0 = blk * Int32(128) + lane * Int32(4)
                x_off = Int64(token) * Int64(self.hidden_size) + Int64(col0)
                s_off = Int64(expert) * Int64(self.hidden_size) + Int64(col0)
                xw0, xw1 = ld_global_nc_v2_u32(get_ptr_as_int64(x_input, x_off))
                gw0, gw1 = ld_global_nc_v2_u32(get_ptr_as_int64(gate_suh, s_off))
                uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                gv0, gv1 = f16x2_to_f32x2(half2_mul(xh0, gw0))
                gv2, gv3 = f16x2_to_f32x2(half2_mul(xh1, gw1))
                uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                sg0 = _lane_bit_sign_f32(lane, Int32(1))
                sg1 = _lane_bit_sign_f32(lane, Int32(2))
                sg2 = _lane_bit_sign_f32(lane, Int32(4))
                sg3 = _lane_bit_sign_f32(lane, Int32(8))
                sg4 = _lane_bit_sign_f32(lane, Int32(16))
                gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = self.driver._had128_quad_pair_branchless(
                    gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4)
                g0, g1, g2, g3 = _fp16_round4(gh0, gh1, gh2, gh3)
                u0, u1, u2, u3 = _fp16_round4(uh0, uh1, uh2, uh3)
                wg, sgate = _quant_block_quad(g0, g1, g2, g3)
                wu, sup = _quant_block_quad(u0, u1, u2, u3)
                q_base = get_ptr_as_int64(rotation_gate, Int64(0))
                row = Int64(route) * Int64(self.hidden_size) + Int64(blk * Int32(128) + _lane_block_word(lane))
                st_global_u32(q_base + Int64(self.layout["aq_gate"]) + row, wg)
                st_global_u32(q_base + Int64(self.layout["aq_up"]) + row, wu)
                if lane == Int32(0):
                    s_base = get_ptr_as_int64(rotation_up, Int64(0))
                    s_idx = (Int64(route) * Int64(self.nkb_h) + Int64(blk)) * Int64(4)
                    st_global_f32(s_base + Int64(self.layout["asc_gate"]) + s_idx, sgate)
                    st_global_f32(s_base + Int64(self.layout["asc_up"]) + s_idx, sup)

    # ------------------------------------------------------------------ 3. activation + quantisation
    @cute.jit
    def _act_quad(self, gp01: Uint32, gp23: Uint32, up01: Uint32, up23: Uint32, svg01: Uint32, svg23: Uint32,
                  svu01: Uint32, svu23: Uint32, sd01: Uint32, sd23: Uint32, lane: Int32):
        """The SM120 FITQ A16 ``_activate_h128_quad`` math (pair H128, SV, clamp, SiLU/SiTU, SD, H128) without its
        final A16 permute: FP32 outputs of naturals ``4 lane .. 4 lane + 3``."""
        g0, g1 = f16x2_to_f32x2(gp01)
        g2, g3 = f16x2_to_f32x2(gp23)
        u0, u1 = f16x2_to_f32x2(up01)
        u2, u3 = f16x2_to_f32x2(up23)
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = self.driver._had128_quad_pair_branchless(
            g0, g1, g2, g3, u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4)
        svg0, svg1 = f16x2_to_f32x2(svg01)
        svg2, svg3 = f16x2_to_f32x2(svg23)
        svu0, svu1 = f16x2_to_f32x2(svu01)
        svu2, svu3 = f16x2_to_f32x2(svu23)
        sd0, sd1 = f16x2_to_f32x2(sd01)
        sd2, sd3 = f16x2_to_f32x2(sd23)
        ig0, iu0 = self.driver._clamp_swiglu_inputs(gh0 * svg0, uh0 * svu0)
        ig1, iu1 = self.driver._clamp_swiglu_inputs(gh1 * svg1, uh1 * svu1)
        ig2, iu2 = self.driver._clamp_swiglu_inputs(gh2 * svg2, uh2 * svu2)
        ig3, iu3 = self.driver._clamp_swiglu_inputs(gh3 * svg3, uh3 * svu3)
        if cutlass.const_expr(self.driver.activation_is_situ):
            beta = Float32(SITU_DEFAULT_BETA)
            inv_beta = Float32(1.0 / SITU_DEFAULT_BETA)
            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
            fm = self.driver.fast_math
            a0 = (beta * cute.math.tanh(ig0 * inv_beta, fastmath=fm) * self.driver._sigmoid_f32(ig0)
                  * linear_beta * cute.math.tanh(iu0 / linear_beta, fastmath=fm) * sd0)
            a1 = (beta * cute.math.tanh(ig1 * inv_beta, fastmath=fm) * self.driver._sigmoid_f32(ig1)
                  * linear_beta * cute.math.tanh(iu1 / linear_beta, fastmath=fm) * sd1)
            a2 = (beta * cute.math.tanh(ig2 * inv_beta, fastmath=fm) * self.driver._sigmoid_f32(ig2)
                  * linear_beta * cute.math.tanh(iu2 / linear_beta, fastmath=fm) * sd2)
            a3 = (beta * cute.math.tanh(ig3 * inv_beta, fastmath=fm) * self.driver._sigmoid_f32(ig3)
                  * linear_beta * cute.math.tanh(iu3 / linear_beta, fastmath=fm) * sd3)
        else:
            a0 = self.driver._gated_silu(ig0) * iu0 * sd0
            a1 = self.driver._gated_silu(ig1) * iu1 * sd1
            a2 = self.driver._gated_silu(ig2) * iu2 * sd2
            a3 = self.driver._gated_silu(ig3) * iu3 * sd3
        return self.driver._had128_quad_branchless(a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4)

    @cute.kernel
    def act_quant_kernel(self, fc1: cute.Tensor, activated: cute.Tensor, rotation_up: cute.Tensor,
                         intermediate_rotations: cute.Tensor, raw_topk_ids: cute.Tensor,
                         global_to_combined: cute.Tensor, route_num_experts: Int32, total_experts: Int32,
                         active_m: Int32):
        """One warp per ``(route, K128 block)`` of the intermediate: FC1's FP16 gate/up -> FP16 activation ->
        INT8 rows for FC2."""
        cute.arch.griddepcontrol_launch_dependents()
        tid = Int32(cute.arch.thread_idx()[0])
        cta = Int32(cute.arch.block_idx()[0])
        lane = tid & Int32(31)
        unit = cta * Int32(4) + (tid >> Int32(5))
        nblk = Int32(self.nkb_i)
        if unit < active_m * Int32(self.top_k) * nblk:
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
                s_off = Int64(expert) * Int64(3 * self.intermediate_size) + Int64(col0)
                svg01, svg23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off))
                svu01, svu23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz))
                sd01, sd23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz + isz))
                # FC1's output (and the end of its reads of the FC1 scratch reused below) from here.
                cute.arch.griddepcontrol_wait()
                g_off = Int64(route) * Int64(2 * self.intermediate_size) + Int64(col0)
                gp01, gp23 = _ld_global_cg_v2_u32(get_ptr_as_int64(fc1, g_off))
                up01, up23 = _ld_global_cg_v2_u32(get_ptr_as_int64(fc1, g_off + isz))
                o0, o1, o2, o3 = self._act_quad(gp01, gp23, up01, up23, svg01, svg23, svu01, svu23, sd01, sd23,
                                                lane)
                f0, f1, f2, f3 = _fp16_round4(o0, o1, o2, o3)
                word, s_blk = _quant_block_quad(f0, f1, f2, f3)
                q_base = get_ptr_as_int64(activated, Int64(0)) + Int64(self.layout["aq_act"])
                st_global_u32(q_base + Int64(route) * isz + Int64(blk * Int32(128) + _lane_block_word(lane)), word)
                if lane == Int32(0):
                    s_base = get_ptr_as_int64(rotation_up, Int64(0)) + Int64(self.layout["asc_act"])
                    st_global_f32(s_base + (Int64(route) * Int64(self.nkb_i) + Int64(blk)) * Int64(4), s_blk)

    # ------------------------------------------------------------------ 2/4. routed INT8 GEMM
    def _gemm_geom(self, is_fc1: bool):
        """``(K, K128 blocks, K1024 splits, N16 tiles per projection, output columns)``."""
        if is_fc1:
            k, n16, cols = self.hidden_size, self.intermediate_size // 16, 2 * self.intermediate_size
        else:
            k, n16, cols = self.intermediate_size, self.hidden_size // 16, self.hidden_size
        return k, k // 128, (k + 1023) // 1024, n16, cols

    def _smem_storage(self, words: int):
        class Storage:
            pass

        Storage.__annotations__ = {"smem": cute.struct.Align[cute.struct.MemRange[Uint32, max(16, words)], 128]}
        return cute.struct(Storage)

    @cute.jit
    def _stage_block(self, slot: Int32, w_base: Int64, is_fc1: cutlass.Constexpr, proj: Int32, local: Int32,
                     gate_cnt: Int32, kb: Int32, n16: Int32, lane: Int32, nkb: cutlass.Constexpr,
                     tile_words: cutlass.Constexpr):
        """``cp.async`` the warp's 8 K16 tiles of block ``kb`` (column ``n16``) into ``slot`` (tile ``t`` at
        ``t * 4W``), 8-byte chunks over each whole tile, then commit (an empty group past the last block)."""
        half = tile_words // 2
        n_ch = 8 * half
        if kb < Int32(nkb):
            for it in cutlass.range_constexpr((n_ch + 31) // 32):
                ch = lane + Int32(32 * it)
                if cutlass.const_expr((it + 1) * 32 <= n_ch):
                    t = ch // Int32(half)
                    w = ch - t * Int32(half)
                    src = self._tile_addr(w_base, is_fc1, proj, local, gate_cnt, kb * Int32(8) + t, n16, tile_words)
                    cp_async_u64_shared_global(slot + t * Int32(4 * tile_words) + w * Int32(8),
                                               src + Int64(w) * Int64(8))
                else:
                    if ch < Int32(n_ch):
                        t = ch // Int32(half)
                        w = ch - t * Int32(half)
                        src = self._tile_addr(w_base, is_fc1, proj, local, gate_cnt, kb * Int32(8) + t, n16,
                                              tile_words)
                        cp_async_u64_shared_global(slot + t * Int32(4 * tile_words) + w * Int32(8),
                                                   src + Int64(w) * Int64(8))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _stage_block_n64(self, slot: Int32, n16_base: Int64, kb: Int32, lane: Int32, nkb: cutlass.Constexpr,
                         tile_words: cutlass.Constexpr):
        """N64-major ``_stage_block`` using hoisted ``n16_base`` (strictly gated under ``fitq_n64_major``)."""
        half = tile_words // 2
        n_ch = 8 * half
        if kb < Int32(nkb):
            k16_stride_bytes = 16 * tile_words
            blk_base = n16_base + Int64(kb) * Int64(8 * k16_stride_bytes)
            for it in cutlass.range_constexpr((n_ch + 31) // 32):
                ch = lane + Int32(32 * it)
                if cutlass.const_expr((it + 1) * 32 <= n_ch):
                    t = ch // Int32(half)
                    w = ch - t * Int32(half)
                    cp_async_u64_shared_global(
                        slot + t * Int32(4 * tile_words) + w * Int32(8),
                        blk_base + Int64(t * Int32(k16_stride_bytes) + w * Int32(8)),
                    )
                else:
                    if ch < Int32(n_ch):
                        t = ch // Int32(half)
                        w = ch - t * Int32(half)
                        cp_async_u64_shared_global(
                            slot + t * Int32(4 * tile_words) + w * Int32(8),
                            blk_base + Int64(t * Int32(k16_stride_bytes) + w * Int32(8)),
                        )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _tier_tile(self, tier: cutlass.Constexpr, is_fc1: cutlass.Constexpr, nt: cutlass.Constexpr,
                   b_sub: cutlass.Constexpr, smem_base: Int32, w_base: Int64, g_base: Int64, a_base: Int64,
                   s_base: Int64, out_base: Int64, proj: Int32, local: Int32, gate_cnt: Int32, group: Int32,
                   route_lane: Int32, is_valid: Int32, lane: Int32, warp: Int32):
        """One CTA's ``nt`` N16 tiles of one route block for one tier: the whole code-specialised K loop."""
        kind = self.kinds[tier]
        tile_words = self.tile_words[tier]
        k, nkb, splits, _, cols = self._gemm_geom(is_fc1)
        bps = 8 // b_sub
        stages = min(A8R_STAGES, bps)
        rem = 8 - bps
        blk_bytes = 32 * max(self.tile_words)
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
        consts = _lane_consts(lane, kind)

        # Static data first: the epilogue's row factors and unit, the first weight blocks.
        col = n16 * Int32(16) + g * Int32(2)
        if cutlass.const_expr(is_fc1):
            rs_idx = (proj * gate_cnt + local) * Int32(self.intermediate_size) + col
        else:
            rs_idx = local * Int32(self.hidden_size) + col
        fa, fb = load_srow_pair(g_base, rs_idx, self.fitq_srow_bytes)
        if cutlass.const_expr(self.static_units[tier] is None):
            unit = ld_global_nc_f32(g_base - Int64(4))
        else:
            unit = Float32(self.static_units[tier])
        kb0 = split * Int32(8) + sub * Int32(bps)
        n16_base = None
        if cutlass.const_expr(self.fitq_n64_major):
            n16_base = self._tile_addr(w_base, is_fc1, proj, local, gate_cnt, Int32(0), n16, tile_words)
            for b in cutlass.range_constexpr(stages):
                self._stage_block_n64(ring + Int32(b * blk_bytes), n16_base, kb0 + Int32(b), lane, nkb, tile_words)
        else:
            for b in cutlass.range_constexpr(stages):
                self._stage_block(ring + Int32(b * blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                                  kb0 + Int32(b), n16, lane, nkb, tile_words)
        # The previous kernel's INT8 rows and factors are visible from here.
        cute.arch.griddepcontrol_wait()
        row_b = cute.arch.shuffle_sync(route_lane, g)
        row_0 = cute.arch.shuffle_sync(route_lane, c * Int32(2))
        row_1 = cute.arch.shuffle_sync(route_lane, c * Int32(2) + Int32(1))
        a_row = a_base + Int64(row_b) * Int64(k) + Int64(c * Int32(32))
        s_row0 = s_base + Int64(row_0) * Int64(4 * nkb)
        s_row1 = s_base + Int64(row_1) * Int64(4 * nkb)
        total = cute.make_rmem_tensor((4,), Float32)
        total.fill(Float32(0.0))
        magic = Uint32(A8_MAGIC_BITS)
        for b in cutlass.range_constexpr(bps):
            kb = kb0 + Int32(b)
            cute.arch.cp_async_wait_group(min(b + stages, bps) - b - 1)
            cute.arch.sync_warp()
            if kb < Int32(nkb):
                slot = ring + Int32((b % stages) * blk_bytes)
                dec = cute.make_rmem_tensor((8, 2), Uint32)
                for t in cutlass.range_constexpr(8):
                    h0, h1 = _decode_s8(slot + Int32(t * 4 * tile_words), lane, consts, kind)
                    dec[t, 0], dec[t, 1] = h0, h1
                xs = cute.make_rmem_tensor((8,), Uint32)
                a_blk = a_row + Int64(kb) * Int64(128)
                xs[0], xs[1], xs[2], xs[3] = _ld_dep_v4(a_blk)
                xs[4], xs[5], xs[6], xs[7] = _ld_dep_v4(a_blk + Int64(16))
                acc = cute.make_rmem_tensor((4,), Uint32)
                acc.fill(magic)
                for jj in cutlass.range_constexpr(4):
                    d0, d1, d2, d3 = imma_m16n8k32_s8(
                        acc[0], acc[1], acc[2], acc[3],
                        dec[2 * jj, 0], dec[2 * jj, 1], dec[2 * jj + 1, 0], dec[2 * jj + 1, 1],
                        xs[2 * jj], xs[2 * jj + 1])
                    acc[0], acc[1], acc[2], acc[3] = d0, d1, d2, d3
                if cutlass.const_expr(b_sub == 1):
                    self._rescale(total, acc, s_row0, s_row1, kb)
                else:
                    if sub == Int32(0):
                        self._rescale(total, acc, s_row0, s_row1, kb)
                    else:
                        slot_idx = (j * Int32(splits) + split) * Int32(rem) + (sub - Int32(1)) * Int32(bps) \
                            + Int32(b)
                        st_shared_v4_u32(smem_lane + slot_idx * Int32(512), acc[0], acc[1], acc[2], acc[3])
            cute.arch.sync_warp()
            if cutlass.const_expr(b + stages < bps):
                if cutlass.const_expr(self.fitq_n64_major):
                    self._stage_block_n64(ring + Int32((b % stages) * blk_bytes), n16_base,
                                          kb0 + Int32(b + stages), lane, nkb, tile_words)
                else:
                    self._stage_block(ring + Int32((b % stages) * blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                                      kb0 + Int32(b + stages), n16, lane, nkb, tile_words)

        # Sub-warps' raw sums, ascending after the leader's own blocks: one chain per split.
        if cutlass.const_expr(b_sub > 1):
            cute.arch.sync_threads()
            if sub == Int32(0):
                for b_rem in cutlass.range_constexpr(rem):
                    kb_rem = split * Int32(8) + Int32(bps + b_rem)
                    if kb_rem < Int32(nkb):
                        slot_idx = (j * Int32(splits) + split) * Int32(rem) + Int32(b_rem)
                        raw = cute.make_rmem_tensor((4,), Uint32)
                        raw[0], raw[1], raw[2], raw[3] = ld_shared_v4_u32(smem_lane + slot_idx * Int32(512))
                        self._rescale(total, raw, s_row0, s_row1, kb_rem)
        if cutlass.const_expr(splits > 1):
            if sub == Int32(0) and split > Int32(0):
                t_idx = j * Int32(splits - 1) + split - Int32(1)
                st_shared_v4_u32(smem_lane + Int32(tot_off) + t_idx * Int32(512), _f32_bits(total[0]),
                                 _f32_bits(total[1]), _f32_bits(total[2]), _f32_bits(total[3]))
            cute.arch.sync_threads()
        if split == Int32(0) and sub == Int32(0):
            sums = cute.make_rmem_tensor((4,), Float32)
            for e in cutlass.range_constexpr(4):
                sums[e] = add_rn_f32(Float32(0.0), total[e])
            for sp in cutlass.range_constexpr(splits - 1):
                t_idx = j * Int32(splits - 1) + Int32(sp)
                p0, p1, p2, p3 = ld_shared_v4_u32(smem_lane + Int32(tot_off) + t_idx * Int32(512))
                sums[0] = add_rn_f32(sums[0], u32_as_f32(p0))
                sums[1] = add_rn_f32(sums[1], u32_as_f32(p1))
                sums[2] = add_rn_f32(sums[2], u32_as_f32(p2))
                sums[3] = add_rn_f32(sums[3], u32_as_f32(p3))
            fa_u = _mul_rn_f32(fa, unit)
            fb_u = _mul_rn_f32(fb, unit)
            out_col = col
            if cutlass.const_expr(is_fc1):
                out_col = proj * Int32(self.intermediate_size) + col
            v0 = cute.arch.shuffle_sync(is_valid, c * Int32(2))
            v1 = cute.arch.shuffle_sync(is_valid, c * Int32(2) + Int32(1))
            # Accumulators: (out 2g, row 2c), (2g, 2c+1), (2g+1, 2c), (2g+1, 2c+1).
            if v0 != Int32(0):
                st_global_u32(out_base + (Int64(row_0) * Int64(cols) + Int64(out_col)) * Int64(2),
                              pack_f32x2_to_f16x2(_mul_rn_f32(sums[0], fa_u), _mul_rn_f32(sums[2], fb_u)))
            if v1 != Int32(0):
                st_global_u32(out_base + (Int64(row_1) * Int64(cols) + Int64(out_col)) * Int64(2),
                              pack_f32x2_to_f16x2(_mul_rn_f32(sums[1], fa_u), _mul_rn_f32(sums[3], fb_u)))

    @cute.jit
    def _rescale(self, total: cute.Tensor, acc: cute.Tensor, s_row0: Int64, s_row1: Int64, kb: Int32):
        """``total = fma(fl(acc), s[row, kb], total)`` for the lane's rows ``2c`` (acc 0, 2) and ``2c + 1``."""
        s0 = _ld_dep_f32(s_row0 + Int64(kb) * Int64(4))
        s1 = _ld_dep_f32(s_row1 + Int64(kb) * Int64(4))
        total[0] = a8_rescale(total[0], acc[0], s0)
        total[1] = a8_rescale(total[1], acc[1], s1)
        total[2] = a8_rescale(total[2], acc[2], s0)
        total[3] = a8_rescale(total[3], acc[3], s1)

    @cute.kernel
    def gemm_kernel(self, is_fc1: cutlass.Constexpr, a_q: cute.Tensor, a_scale: cute.Tensor, t0_w: cute.Tensor,
                    t0_g: cute.Tensor, t1_w: cute.Tensor, t1_g: cute.Tensor, out: cute.Tensor,
                    packed_route_indices: cute.Tensor, block_expert_ids: cute.Tensor,
                    packed_route_count: cute.Tensor, descriptor_map: cute.Tensor, tier0_num_experts: Int32,
                    tier1_num_experts: Int32, t0_bound0: Int32, t1_bound0: Int32, t0_bound1: Int32,
                    t1_bound1: Int32, active_m: Int32, nt: cutlass.Constexpr, b_sub: cutlass.Constexpr):
        """Grid ``(N16 groups of nt tiles [x2 projections for FC1], live route blocks)``; ``nt * splits * b_sub``
        warps. Bounds: FC1 gate/up slot counts per tier (``bound0`` / ``bound1``), FC2 down counts (``bound0``)."""
        cute.arch.griddepcontrol_launch_dependents()
        k, nkb, splits, n16_proj, _ = self._gemm_geom(is_fc1)
        tid = Int32(cute.arch.thread_idx()[0])
        gx = Int32(cute.arch.block_idx()[0])
        rb = Int32(cute.arch.block_idx()[1])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self._smem_storage(
            a8r_gemm_smem_bytes(k, nt, b_sub, max(self.tile_words)) // 4))
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())
        groups = n16_proj // nt
        proj = Int32(0)
        group = gx
        if cutlass.const_expr(is_fc1):
            if gx >= Int32(groups):
                proj = Int32(1)
                group = gx - Int32(groups)
        descriptor_row = proj if cutlass.const_expr(is_fc1) else Int32(2)
        actual_blocks = packed_route_count[Int32(0)].to(Int32) >> Int32(3)
        if rb < actual_blocks:
            total_experts = tier0_num_experts + tier1_num_experts
            combined = block_expert_ids[rb].to(Int32)
            if combined >= Int32(0) and combined < total_experts:
                live_routes = active_m * Int32(self.top_k)
                r_lane = live_routes
                if lane < Int32(8):
                    r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                is_valid = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
                valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                # Padding rows read the block's first valid route (written by this launch's quantiser; route 0
                # may be invalid or nonlocal); their outputs are never stored.
                first = cutlass.select_(is_valid != Int32(0), lane, Int32(31))
                for si in cutlass.range_constexpr(3):  # min over lanes 0..7 (the block's rows)
                    other = cute.arch.shuffle_sync_bfly(first, offset=1 << si)
                    first = cutlass.select_(other < first, other, first)
                first_route = cute.arch.shuffle_sync(r_lane, first)
                route_lane = first_route
                if is_valid != Int32(0):
                    route_lane = r_lane
                if valid_rows > Int32(0):
                    d = descriptor_map[Int64(descriptor_row) * Int64(total_experts) + Int64(combined)].to(Int32)
                    if d >= Int32(0):
                        tier = d >> Int32(self.descriptor_bits)
                        local = d & Int32((1 << self.descriptor_bits) - 1)
                        t0_lim = t0_bound0
                        t1_lim = t1_bound0
                        if cutlass.const_expr(is_fc1):
                            if proj != Int32(0):
                                t0_lim = t0_bound1
                                t1_lim = t1_bound1
                        a_base = get_ptr_as_int64(a_q, Int64(0))
                        s_base = get_ptr_as_int64(a_scale, Int64(0))
                        if cutlass.const_expr(is_fc1):
                            a_base = a_base + Int64(self.layout["aq_gate"])
                            s_base = s_base + Int64(self.layout["asc_gate"])
                            if proj != Int32(0):
                                a_base = a_base + Int64(self.layout["aq_up"] - self.layout["aq_gate"])
                                s_base = s_base + Int64(self.layout["asc_up"] - self.layout["asc_gate"])
                        else:
                            a_base = a_base + Int64(self.layout["aq_act"])
                            s_base = s_base + Int64(self.layout["asc_act"])
                        out_base = get_ptr_as_int64(out, Int64(0))
                        # One CTA-uniform branch per tier around the whole code-specialised K loop.
                        if tier == Int32(0) and local < t0_lim:
                            self._tier_tile(0, is_fc1, nt, b_sub, smem_base, get_ptr_as_int64(t0_w, Int64(0)),
                                            get_ptr_as_int64(t0_g, Int64(0)), a_base, s_base, out_base, proj,
                                            local, t0_bound0, group, route_lane, is_valid, lane, warp)
                        if tier == Int32(1) and local < t1_lim:
                            self._tier_tile(1, is_fc1, nt, b_sub, smem_base, get_ptr_as_int64(t1_w, Int64(0)),
                                            get_ptr_as_int64(t1_g, Int64(0)), a_base, s_base, out_base, proj,
                                            local, t1_bound0, group, route_lane, is_valid, lane, warp)

    # ------------------------------------------------------------------ launch
    @cute.jit
    def _launch_gemm(self, is_fc1: cutlass.Constexpr, args, max_live_blocks: Int32, active_m: Int32,
                     stream: cuda.CUstream, index: cutlass.Constexpr = 0):
        """The bucket of the live rows (constexpr routes, runtime choice; one compiled program)."""
        rows_max, fc1_cfg, fc2_cfg = self.routes[index]
        nt, b_sub = fc1_cfg if is_fc1 else fc2_cfg
        k, _, splits, n16_proj, _ = self._gemm_geom(is_fc1)
        grid_x = (2 if is_fc1 else 1) * (n16_proj // nt)
        if cutlass.const_expr(index == len(self.routes) - 1):
            self.gemm_kernel(is_fc1, *args, active_m, nt, b_sub).launch(
                grid=(grid_x, max_live_blocks, 1), block=(32 * nt * splits * b_sub, 1, 1), stream=stream,
                min_blocks_per_mp=1, use_pdl=True)
        else:
            if active_m <= Int32(rows_max):
                self.gemm_kernel(is_fc1, *args, active_m, nt, b_sub).launch(
                    grid=(grid_x, max_live_blocks, 1), block=(32 * nt * splits * b_sub, 1, 1), stream=stream,
                    min_blocks_per_mp=1, use_pdl=True)
            else:
                self._launch_gemm(is_fc1, args, max_live_blocks, active_m, stream, index + 1)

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
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
    ):
        """The mixed Trellis ABI (``grid_x``, the scale and LUT pointers and the split-K scratch are unused)."""
        total_experts = cutlass.Int64(tier0_num_experts) + cutlass.Int64(tier1_num_experts)
        h16 = cutlass.Int64(self.hidden_size // 16)
        i16 = cutlass.Int64(self.intermediate_size // 16)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        w0 = cutlass.Int64(self.tile_words[0])
        w1 = cutlass.Int64(self.tile_words[1])
        t0_w13 = flat(t0_w13_ptr, cutlass.Int64(tier0_gate_experts) * h16 * i16 * cutlass.Int64(2) * w0)
        t1_w13 = flat(t1_w13_ptr, cutlass.Int64(tier1_gate_experts) * h16 * i16 * cutlass.Int64(2) * w1)
        t0_w2 = flat(t0_w2_ptr, cutlass.Int64(tier0_fc2_experts) * i16 * h16 * w0)
        t1_w2 = flat(t1_w2_ptr, cutlass.Int64(tier1_fc2_experts) * i16 * h16 * w1)
        fc1_cols = cutlass.Int64(2 * self.intermediate_size)
        t0_w13_global = flat(t0_w13_global_ptr, cutlass.Int64(tier0_gate_experts) * fc1_cols)
        t1_w13_global = flat(t1_w13_global_ptr, cutlass.Int64(tier1_gate_experts) * fc1_cols)
        t0_w2_global = flat(t0_w2_global_ptr, cutlass.Int64(tier0_fc2_experts) * cutlass.Int64(self.hidden_size))
        t1_w2_global = flat(t1_w2_global_ptr, cutlass.Int64(tier1_fc2_experts) * cutlass.Int64(self.hidden_size))
        descriptor_map = flat(descriptor_map_ptr, cutlass.Int64(3) * total_experts)
        global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(cutlass.Int64))
        intermediate_rotations = flat(intermediate_rotations_ptr,
                                      total_experts * cutlass.Int64(3 * self.intermediate_size))
        gate_suh = flat(gate_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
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
        combined_experts = tier0_num_experts + tier1_num_experts

        if active_m > Int32(0) and active_m <= Int32(self.size_m):
            rot_ctas = (live_routes * Int32(self.nkb_h) + Int32(7)) // Int32(8)
            self.rot_quant_kernel(rotation_input, gate_suh, up_suh, raw_topk_ids, global_to_combined, rotation_gate,
                                  rotation_up, route_num_experts, combined_experts, active_m).launch(
                grid=(rot_ctas, 1, 1), block=(256, 1, 1), stream=stream)
            fc1_args = (rotation_gate, rotation_up, t0_w13, t0_w13_global, t1_w13, t1_w13_global, fc1,
                        packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
                        tier0_num_experts, tier1_num_experts, tier0_gate_experts, tier1_gate_experts,
                        tier0_up_experts, tier1_up_experts)
            self._launch_gemm(True, fc1_args, max_live_blocks, active_m, stream)
            act_ctas = (live_routes * Int32(self.nkb_i) + Int32(3)) // Int32(4)
            self.act_quant_kernel(fc1, activated, rotation_up, intermediate_rotations, raw_topk_ids,
                                  global_to_combined, route_num_experts, combined_experts, active_m).launch(
                grid=(act_ctas, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True)
            fc2_args = (activated, rotation_up, t0_w2, t0_w2_global, t1_w2, t1_w2_global, fc2,
                        packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
                        tier0_num_experts, tier1_num_experts, tier0_fc2_experts, tier1_fc2_experts,
                        tier0_fc2_experts, tier1_fc2_experts)
            self._launch_gemm(False, fc2_args, max_live_blocks, active_m, stream)

