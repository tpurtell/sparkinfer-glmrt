"""Opt-in INT8 (``s8 x s8`` IMMA) token decode for the dense FITQ 2.0 kernels (#1057 part A, TJ Ask #332).

Additive: a separate route next to the exact A16 decode (:mod:`._fitq_decode`, :mod:`._sm120_decode`), which it never
replaces. Rows ``1..64``, SM120 and SM121 from one source. Codes ``fq2 .. fq6`` (half steps included) and ``plain8``;
dense payloads are read as staged by the loader (fq4/fq6 word interleave, plain8 lane order, the rest planar as stored).

Math (FORMAT_2_DEV sections 2.2 and 4):

- Weights are the decoded codes as INT8, no transform: ``q`` for ``fq2 .. fq4p5`` (``q <= 57``) and ``q ^ 0x80``
  (``q - 128``) for ``fq5``, ``fq5p5``, ``fq6`` and ``plain8``, whose centre becomes ``centre - 128`` (plain8: 0).
- Activations are quantised per ``(token, K128 block)`` on every decode step, in FP32 with the spec's operation order:
  ``amax = max(max |x|, 1e-8)``, ``a = rne(fl(x * fl(127 / amax)))``, ``scale = fl(amax / 127)``. The block scale
  times the ABI's ``input_block_scales[kb]`` is the block factor ``s[t, kb]``.
- Factored-centre epilogue: ``y[t, n] = (sum_kb s[t, kb] * acc[t, kb, n] - centre * S[t]) * fl(srow[n] * unit)``
  with ``acc`` the exact INT32 block dot products and ``S[t] = sum_kb s[t, kb] * sum_k a[t, k]``.

FP32 operation order (the bitwise contract; it depends on the shape only, never on the row count):

- ``S[t]``: chain ``j`` is ``fma(s[t, kb], fl(sum_a[t, kb]), .)`` over ``kb = j, j + 32, ...`` ascending from 0
  (``j = 0..31``; chains past ``K/128`` are 0); then five butterfly rounds over the chains ``v = v + v[j ^ 2^i]``,
  ``i = 0..4`` (lane 0's value: a balanced tree, pairs at distance 1 first).
- ``T[t, n, split]`` (K1024 split = blocks ``8*split .. 8*split + 7``): ``fma(fl(acc), s[t, kb], .)`` ascending
  from 0 within the split; ``sum = ((0 + T_0) + T_1) + ...``; ``v = fma(-centre, S[t], sum)`` (skipped when the
  centre is 0); ``y = v * fl(fl(srow[n]) * unit)`` (plain8: ``v * srow[n]``).

Kernels and routes (one route per decode bucket; routes never change the bits, see ``a8d_routes``):

- ``quantize`` / ``ingress`` (the activation stage, spread over the GPU like ``trellis_input``: one warp per K128
  block, task = (token, chain ``j``), several tasks per CTA) write the scratch: INT8 activations, the block factors
  ``s`` and the 32 chain values of ``S`` per token. No pass waits for a whole token: the GEMM CTAs add the chains in
  the butterfly order (one thread per token, into shared memory) before their epilogue. The ingress applies
  ``trellis_input``'s rotation in registers, so its scratch is byte-identical to the quantizer's on the rotated rows.
  One ingress serves every matrix of the same K, input signs and row capacity (their activation regions coincide),
  except for the arrival counters: see ``counters`` of :class:`Fitq2A8Decode`.
- ``gemm`` (N16 routes) puts the weights on the IMMA A side (``m16`` = one output tile, 16 outputs) and the tokens on
  the B side (``n8``): rows <= 8 issue one ``m16n8k32`` per K32 (half the A16 MMA count) and every 8 more rows one
  more. A lane's FITQ 2.0 step words are its A registers with no shuffle: ``a0`` / ``a1`` = tile ``2j`` half 0 /
  half 1 (outputs ``2g`` / ``2g + 1``; plain8 ``g`` / ``g + 8``), ``a2`` / ``a3`` = tile ``2j + 1``. Its B registers are the token's natural
  input bytes ``4c .. 4c+3`` and ``16 + 4c ..`` of the K32 step; the quantizer stores each 128-byte block in lane
  order (word ``8c + i`` = natural bytes ``16i + 4c .. +3``), so a lane reads a token's block with two 16-byte
  loads. One CTA owns one N16 tile with ``ceil(splits / spw) * b_sub`` warps (``spw`` K1024 splits per warp for
  large K); sub-warps hand their raw INT32 block sums to the split's first warp through shared memory, which keeps
  the ascending chain. Fused routes (``"f"``, the small buckets) launch no quantizer: each warp quantizes its own
  B registers from the BF16 inputs (the four lanes ``c`` of token ``g`` hold the block, so amax and the activation
  sum are quad reductions) with the quantizer's FP32 math (the two divisions by exact tables, see
  ``_div127_tables``), and ``S`` comes from shared-memory tables in the quantizer's chain order. ``"q"`` routes
  read the quantizer's scratch.
- ``gemm_s`` (``"s"`` routes, the large buckets): CTA = 4 warps = one N64 tile x one K1024 split; the warps share
  the quantizer's activations through two cp.async shared-memory stages (one barrier per K128), write their split
  totals ``T`` to the scratch, and the CTA that arrives last on the tile's counter (zeroed by the quantizer) adds
  them in split order with the same epilogue.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    atomic_add_global_i32,
    cp_async4_shared_global,
    ld_global_cg_v4_u32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_f32,
    ld_shared_i32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v4_f32,
    st_shared_f32,
    st_shared_i32,
    st_shared_v4_u32,
    threadfence,
    u32_as_f32,
    weight_stream_policy,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from b12x.moe._shared.kernels.w4a16._helpers import _side_value
from b12x.moe._shared.kernels.w4a16.fitq2_lowbit import FITQ2_LOW_CODES
from b12x.moe._shared.kernels.w4a16.ws_a8 import A8_MAGIC_BITS, a8_rescale, imma_m16n8k32_s8

from ._fitq import _shfl_idx, fitq_plain8_to_s8x4x2
from ._fitq2 import (
    FITQ2_CODES,
    FITQ2_DENSE_CODE,
    FITQ2_PLAIN8,
    fitq2_lane_codes,
    fitq2_lane_consts,
    fitq2_lane_states,
    fitq2_lane_word_offsets,
    fitq2_low_lane_codes,
)
from ._fitq_a8 import _bf16x2_to_f32x2, _dp4a_s8_ones, _fmax_abs_f32, _fmax_f32  # noqa: F401
from ._fitq_srow import load_srow_one, load_srow_pair, load_srow_quad
from ._native import (
    _cp_async_commit,
    _ld_l2_v4_off_pf,
    _cp_async_wait_n,
    _kernel_rows,
    _ld_l2_v2_off_pf,
    _ld_ring_v4_u32_offset,
    _store_rows,
    add_rn_f32,
    fma_rn_f32,
    ld_global_nc_u32_offset,
    ld_shared_v2_f32_offset,
)

A8D_CODES = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", FITQ2_PLAIN8,
)
A8D_WIDE = ("fq5", "fq5p5", "fq6", FITQ2_PLAIN8)
A8D_MAX_ROWS = 64
A8D_BUCKETS = (8, 16, 32, 48, 64)
A8D_AMAX_FLOOR = 1e-8
# Fused routes divide without div.rn (its slow-path call spills the unrolled GEMM): amax is a bf16 value or the floor,
# so 127/amax = rn(127/m) * 2^-e and amax/127 = rn(m/127) * 2^e exactly (m = one of 128 bf16 mantissas; every result
# is a normal FP32), from per-CTA tables of div.rn values. Floor bits and its two correctly rounded quotients:
_FLOOR_BITS, _FLOOR_INV_BITS, _FLOOR_S_BITS = 0x322BCC77, 0x503D3EA8, 0x2EAD26C5
A8D_DIV_TABLE_BYTES = 1024
_DENSE_ID = {"fq4": "fitq_t4", "fq6": "fitq_q4k6", FITQ2_PLAIN8: "fitq_plain8"}
_SMEM_BUDGET = 40 * 1024
# Dynamic shared memory a GEMM CTA may use: the SM120/SM121 per-block opt-in limit (101,376 B) less the 1 KiB the
# kernel already reports as static.
A8D_SMEM_LIMIT = 101376 - 1024


def a8d_kind(codebook: str) -> str:
    """FITQ 2.0 code name of a dense codebook id (``fitq_t4`` -> ``fq4``) or of a code name itself."""
    if codebook == "fitq_plain8":
        return FITQ2_PLAIN8
    kind = FITQ2_DENSE_CODE.get(codebook, codebook)
    if kind not in A8D_CODES:
        raise ValueError(f"no INT8 decode for FITQ code {codebook!r}")
    return kind


def _a8d_spec(kind: str):
    return FITQ2_LOW_CODES[kind] if kind in FITQ2_LOW_CODES else FITQ2_CODES[kind]


def a8d_centre(kind: str) -> float:
    """Centre of the INT8 weights: the code's centre, minus 128 for the wide codes (plain8: 0)."""
    if kind == FITQ2_PLAIN8:
        return 0.0
    centre = _a8d_spec(kind).centre2 / 2
    return centre - 128.0 if kind in A8D_WIDE else centre


def a8d_unit_bits(kind: str):
    """FP32 bits of the full code unit (plain8: None, the factor is ``srow``)."""
    return None if kind == FITQ2_PLAIN8 else _a8d_spec(kind).unit_bits


def a8d_tile_bytes(kind: str) -> int:
    return 256 if kind == FITQ2_PLAIN8 else 4 * _a8d_spec(kind).words


def a8d_rows_pad(max_rows: int) -> int:
    """Token stride of the scratch tables: the largest decode bucket a program launches."""
    return next(b for b in A8D_BUCKETS if b >= max_rows)


def _align256(v: int) -> int:
    return (v + 255) // 256 * 256


def a8d_stage_geometry(k: int):
    """``(chains, blocks per chain, tasks per CTA)`` of the activation stage: ``S``'s 32 lane chains (chain ``j`` =
    blocks ``j, j + 32, ..``; ``min(32, K/128)`` of them hold blocks), one warp per block, and as many (token, chain)
    tasks per CTA as fill ``A8D_STAGE_WARPS`` warps."""
    nkb = k // 128
    per = (nkb + 31) // 32
    return min(32, nkb), per, max(1, A8D_STAGE_WARPS // per)


def a8d_scratch_layout(max_rows: int, k: int, n: int):
    """``(aq, asc, s, part, cnt, total)`` byte offsets: INT8 activations ``[rows_pad, K]`` (lane order per block), block
    factors F32 ``[K/128, rows_pad]``, ``S``'s chain values F32 ``[rows_pad, 32]`` (chains ``>= K/128`` unwritten),
    the shared-memory route's split totals F32
    ``[splits, rows_pad, N]`` and its per-N64-tile arrival counters (zeroed by the quantizer)."""
    r = a8d_rows_pad(max_rows)
    asc = _align256(r * k)
    s = asc + _align256((k // 128) * r * 4)
    part = s + _align256(r * 32 * 4)
    cnt = part + _align256(((k + 1023) // 1024) * r * n * 4)
    return 0, asc, s, part, cnt, cnt + _align256(n // 64 * 4)


def a8d_scratch_bytes(max_rows: int, k: int, n: int) -> int:
    return a8d_scratch_layout(max_rows, k, n)[5]


def a8d_input_bytes(max_rows: int, k: int) -> int:
    """The scratch's activation part, all that a GEMM without arrival counters reads. It doesn't depend on N."""
    return a8d_scratch_layout(max_rows, k, 0)[3]


def a8d_route_smem_bytes(splits: int, tb_n: int, b_sub: int, nkb: int = 0, *, mode: str = "q", spw: int = 1) -> int:
    """Shared memory of a GEMM CTA. N16 routes: raw INT32 block-sum slots of sub-warps 1.. (``b_sub > 1``) plus the
    FP32 split totals of splits 1.., ``tb_n * 512`` bytes each (16-byte minimum); fused routes add the block factor
    and activation-sum tables ``[nkb, 8 * tb_n]`` (F32 and INT32) for ``S``; ``spw > 1`` (several splits per warp)
    adds split 0's slot; quantizer routes add the epilogue's ``S`` table. Shared-memory route: two activation
    stages, the arrival flag and the ``S`` table."""
    if mode == "s":
        return 2 * 8 * tb_n * A8D_STAGE_STRIDE + 16 + A8D_SUMS_BYTES
    return _slot_bytes(splits, tb_n, b_sub, spw) + (nkb * tb_n * 64 + A8D_DIV_TABLE_BYTES if mode == "f"
                                                     else A8D_SUMS_BYTES)


def _slot_bytes(splits: int, tb_n: int, b_sub: int, spw: int) -> int:
    """N16 routes: shared memory of the raw block-sum and split-total slots."""
    raw = splits * (8 - 8 // b_sub) if b_sub > 1 else 0
    # Several splits per warp: split 0's total takes a slot too (no registers).
    slots = splits if spw > 1 else splits - 1
    return max(64, (raw + slots) * tb_n * 512)


def _pick_b_sub(splits: int, tb_n: int, target: int) -> int:
    """Sub-warps per K1024 split: up to ``target`` warps per CTA, within the shared-memory budget."""
    for b in (8, 4, 2):
        if splits * b <= max(target, splits) and a8d_route_smem_bytes(splits, tb_n, b) <= _SMEM_BUDGET:
            return b
    return 1


def _table_b_sub(splits: int, tb_n: int, n_tiles: int, sm121: bool, kind: str = "fq4"):
    """Measured sub-warp counts for rows <= 16 (#1057 route sweeps, RTX PRO 6000 at 425 W and GB10); None: the
    shared-memory rule with up to 8 warps. RTX, 3..4 splits at 8 rows: 2 sub-warps for fq4 and plain8 (#1057 A3
    end-to-end sweep: K4096 o_proj fq4 0.94 vs 1.06 of A16), 4 for the rest (fq6 1.05 vs 1.24)."""
    if tb_n == 1:
        if splits <= 2:
            return 8 if sm121 else 2
        if splits <= 4:
            return 2 if not sm121 and kind in ("fq4", FITQ2_PLAIN8) else 4
        return 1
    if tb_n == 2:
        if splits <= 2:
            return 8 if sm121 else 2
        if splits <= 4:
            return 4 if not sm121 and n_tiles * splits <= 1024 else 1
        return 1
    return None


# Warps per CTA above which one warp runs several K1024 splits back to back (``spw``): 8 warps keep the register cap
# at 255 per thread (K22528 had 22 warps and an 80-register cap with spills; K16384 at 16 warps spilled too).
A8D_MAX_WARPS = 8
# Overrides of the measured tables (``a8d_routes(fused_tb=, smem_tb=)``, sweeps and tests): the largest 8-token block
# count whose GEMM quantizes its own activations (no quantizer kernel) and the smallest one on the shared-memory route.
# The fused route loses on both arches (#1057 A2: GB10 3-8% at rows 1-4 and 37-51% at 16; RTX instruction-bound), so
# it runs only when asked for.
A8D_FUSED_TB = 0
A8D_SMEM_TB = 3
# Measured-table marker (never a route mode): the shared-memory route, serial variant.
A8D_SMEM_SERIAL = "S"
# Route modes: fused N16 GEMM, quantizer + N16 GEMM, quantizer + shared-memory N64 split GEMM.
A8D_FUSED, A8D_QUANT, A8D_SMEM = "f", "q", "s"
# Shared-memory stage: bytes per token (128 activation bytes, padded against bank conflicts of the B-fragment loads).
A8D_STAGE_STRIDE = 144
# Activation stage (quantizer / ingress): warps per CTA it fills with (token, chain) tasks, one warp per K128 block.
A8D_STAGE_WARPS = 4
# GEMM shared memory for the epilogue's S (F32 per token, up to 64 tokens).
A8D_SUMS_BYTES = 256


def _sm121_mode(tb_n: int, splits: int, n: int, kind: str) -> str:
    """GB10 route mode from the #1057 A2 Spark sweeps (5 engine shapes x fq4/fq6/plain8, rows 1..64). The
    quantizer-kernel N16 route for K >= 16K; from 32 rows for every code but fq4, and for fq4 once more than 256
    N64 x split tasks exist; up to 16 rows for K <= 2048 except fq4. The cross-CTA shared-memory route otherwise."""
    if splits >= 16:
        return A8D_QUANT
    if tb_n >= 4:
        return A8D_SMEM if kind == "fq4" and n // 64 * splits <= 256 else A8D_QUANT
    return A8D_QUANT if splits <= 2 and kind != "fq4" else A8D_SMEM


def _sm120_mode(tb_n: int, splits: int, n: int, kind: str) -> str:
    """RTX PRO 6000 route mode from the #1057 end-to-end sweeps (INT8 ingress + GEMM at 425 W, 5 engine shapes x
    fq4/fq6/plain8, rows 1..64; A3 with the spread ingress). The fused route is instruction-bound here (every N16 CTA
    re-quantizes the same activations: +88% instructions at K2048) and never the default. Cross-CTA shared-memory
    route for 4..8 splits with >= 2048 N16 x split tasks (16 rows: 8 splits, or fq4 from 4); at 64 rows the N16 route
    for 4 splits with >= 2048 tasks and the shared-memory route for plain8; from 32 rows the quantizer-kernel N16 route
    for few tiles (<= 512 tasks), plain8 below 64 rows and K >= 16K (fq4 up to 32 rows), else the shared-memory
    route."""
    tasks = n // 16 * splits
    if tb_n == 1:
        return A8D_SMEM if 4 <= splits <= 8 and tasks >= 2048 else A8D_QUANT
    if tb_n == 2:
        return A8D_SMEM if tasks >= 2048 and (splits == 8 or (kind == "fq4" and 4 <= splits < 8)) else A8D_QUANT
    if tb_n == 8 and splits == 4 and tasks >= 2048:
        return A8D_QUANT
    if tb_n == 8 and kind == FITQ2_PLAIN8:
        return A8D_SMEM
    if tasks <= 512 or (kind == FITQ2_PLAIN8 and tb_n < 8) or (splits >= 16 and (kind != "fq4" or tb_n <= 4)):
        return A8D_QUANT
    return A8D_SMEM


def a8d_routes(k: int, n: int = 0, *, sm121: bool = False, targets=None, fused_tb: int | None = None,
               smem_tb: int | None = None, smem_serial: bool | None = None, kind: str = "fq4"):
    """``(rows bucket, 8-token blocks, b_sub, splits per warp, mode)`` per decode bucket. ``targets``
    (warps-per-CTA caps per bucket) replaces the measured table, for sweeps; ``fused_tb`` the largest fused and
    ``smem_tb`` the smallest shared-memory 8-token block count, ``smem_serial`` the shared-memory variant (serial:
    splits per CTA = all, cross-CTA: 1). ``kind`` (FITQ 2.0 code name) selects the GB10 row of the measured table.
    Routes never change the bits."""
    splits = (k + 1023) // 1024
    table = fused_tb is None and smem_tb is None and targets is None
    fused_tb = A8D_FUSED_TB if fused_tb is None else fused_tb
    smem_tb = A8D_SMEM_TB if smem_tb is None else smem_tb
    routes = []
    for i, rows in enumerate(A8D_BUCKETS):
        tb_n = (rows + 7) // 8
        b = None if targets is not None else _table_b_sub(splits, tb_n, n // 16, sm121, kind)
        if b is None:
            b = _pick_b_sub(splits, tb_n, targets[i] if targets is not None else 8)
        spw = 1 if b > 1 else (splits + A8D_MAX_WARPS - 1) // A8D_MAX_WARPS
        mode = A8D_FUSED if tb_n <= fused_tb else (A8D_SMEM if tb_n >= smem_tb else A8D_QUANT)
        serial = bool(smem_serial)
        if table:
            mode = (_sm121_mode if sm121 else _sm120_mode)(tb_n, splits, n, kind)
            if mode == A8D_SMEM_SERIAL:
                mode, serial = A8D_SMEM, True
        if mode == A8D_SMEM:
            b, spw = 1, splits if serial or splits == 1 else 1
        routes.append((rows, tb_n, b, spw, mode))
    return tuple(routes)


def a8d_stack_routes(k: int, n: int, *, sm121: bool = False, kind: str = "fq4"):
    """:func:`a8d_routes` of several matrices in one launch (``n``: the sum of their outputs), with the RTX sub-warps
    measured for them up to 16 rows and 2 splits (#1119, fq6 K2048): 8 where the stack has fewer N16 tiles than the
    GPU has SMs (N1024: 1..8 rows 7.9 -> 4.4 us), 1 at 16 rows for a wide one (N9856: 16.7 -> 14.4 us)."""
    routes = list(a8d_routes(k, n, sm121=sm121, kind=kind))
    if not sm121 and (k + 1023) // 1024 == 2:
        few = n // 16 <= 128
        for i, (rows, tb_n, b_sub, spw, mode) in enumerate(routes[:2]):
            if mode == A8D_QUANT:
                routes[i] = (rows, tb_n, 8 if few else (1 if tb_n == 2 else b_sub), spw, mode)
    return tuple(routes)


# --------------------------------------------------------------------------------------------- PTX helpers
def _asm_f32(text: str, args, loc, ip):
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip) for a in args], text,
                                   ",".join(["=f"] + ["f"] * len(args)), has_side_effects=False,
                                   is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _div_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return _asm_f32("div.rn.f32 $0, $1, $2;", (a, b), loc, ip)


@dsl_user_op
def _mul_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return _asm_f32("mul.rn.f32 $0, $1, $2;", (a, b), loc, ip)


@dsl_user_op
def _cvt_f32_s32(v: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), [Int32(v).ir_value(loc=loc, ip=ip)], "cvt.rn.f32.s32 $0, $1;", "=f,r",
                                   has_side_effects=False, is_align_stack=False,
                                   asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _quant4_s8(v0: Float32, v1: Float32, v2: Float32, v3: Float32, inv: Float32, *, loc=None, ip=None) -> Uint32:
    """int8x4 of ``rne(fl(v * inv))``: ``mul.rn`` then the magic add (exact round to nearest even, |v * inv| <= 127)."""
    return Uint32(llvm.inline_asm(
        T.i32(), [Float32(x).ir_value(loc=loc, ip=ip) for x in (v0, v1, v2, v3, inv)],
        "{ .reg .f32 a, b, c, d; .reg .b32 p, q;\n"
        "mul.rn.f32 a, $1, $5;\nmul.rn.f32 b, $2, $5;\nmul.rn.f32 c, $3, $5;\nmul.rn.f32 d, $4, $5;\n"
        "add.rn.f32 a, a, 0f4B400000;\nadd.rn.f32 b, b, 0f4B400000;\n"
        "add.rn.f32 c, c, 0f4B400000;\nadd.rn.f32 d, d, 0f4B400000;\n"
        "prmt.b32 p, a, b, 0x0040;\nprmt.b32 q, c, d, 0x0040;\nprmt.b32 $0, p, q, 0x5410; }",
        "=r,f,f,f,f,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _amax_bf16x2(acc: Float32, u: Uint32, *, loc=None, ip=None) -> Float32:
    """``max(acc, |lo|, |hi|)`` of a bf16x2 word, unpacked inside the asm (so the FP32 values are never kept live)."""
    return Float32(llvm.inline_asm(
        T.f32(), [Float32(acc).ir_value(loc=loc, ip=ip), Uint32(u).ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 l, h; shl.b32 l, $2, 16; and.b32 h, $2, 0xffff0000; abs.f32 l, l; abs.f32 h, h;\n"
        "max.f32 $0, $1, l; max.f32 $0, $0, h; }",
        "=f,f,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _quant4_bf16(u0: Uint32, u1: Uint32, inv: Float32, *, loc=None, ip=None) -> Uint32:
    """:func:`_quant4_s8` of the bf16x2 words ``u0`` (values 0, 1) and ``u1`` (values 2, 3), unpacked in the asm."""
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(u0).ir_value(loc=loc, ip=ip), Uint32(u1).ir_value(loc=loc, ip=ip),
                  Float32(inv).ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 a, b, c, d; .reg .b32 p, q;\n"
        "shl.b32 a, $1, 16; and.b32 b, $1, 0xffff0000; shl.b32 c, $2, 16; and.b32 d, $2, 0xffff0000;\n"
        "mul.rn.f32 a, a, $3;\nmul.rn.f32 b, b, $3;\nmul.rn.f32 c, c, $3;\nmul.rn.f32 d, d, $3;\n"
        "add.rn.f32 a, a, 0f4B400000;\nadd.rn.f32 b, b, 0f4B400000;\n"
        "add.rn.f32 c, c, 0f4B400000;\nadd.rn.f32 d, d, 0f4B400000;\n"
        "prmt.b32 p, a, b, 0x0040;\nprmt.b32 q, c, d, 0x0040;\nprmt.b32 $0, p, q, 0x5410; }",
        "=r,r,r,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _div127_tables(amax: Float32, tab: Int32, *, loc=None, ip=None):
    """``(fl(127 / amax), fl(amax / 127))`` for ``amax`` = a positive bf16 value, the floor or +inf, from the
    shared-memory tables ``tab`` (``[128]`` of ``fl(127 / m)``, then ``[128]`` of ``fl(m / 127)``, ``m = 1 + i/128``):
    exponent arithmetic on the table entry; the floor and +inf take their constants (div.rn gives 0 and +inf)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Float32(amax).ir_value(loc=loc, ip=ip), Int32(tab).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 b, e, i, v, w, sh; .reg .pred pf, pi;\n"
        "mov.b32 b, $2; bfe.u32 e, b, 23, 8; bfe.u32 i, b, 16, 7; shl.b32 i, i, 2; add.u32 i, i, $3;\n"
        "ld.shared.b32 v, [i]; ld.shared.b32 w, [i + 512];\n"
        "sub.s32 sh, e, 127; shl.b32 sh, sh, 23; sub.s32 v, v, sh; add.s32 w, w, sh;\n"
        f"setp.eq.b32 pf, b, {_FLOOR_BITS}; selp.b32 v, {_FLOOR_INV_BITS}, v, pf; selp.b32 w, {_FLOOR_S_BITS}, w, pf;\n"
        "setp.eq.b32 pi, e, 255; selp.b32 v, 0, v, pi; selp.b32 w, 0x7f800000, w, pi;\n"
        "mov.b32 $0, v; mov.b32 $1, w; }",
        "=f,=f,f,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)))


@cute.jit
def a8d_fill_div_tables(tab: Int32, tid: Int32, threads: cutlass.Constexpr):
    """The fused routes' division tables (div.rn, once per CTA); the caller syncs before use."""
    i = tid
    while i < Int32(128):
        m = u32_as_f32(Uint32(0x3F800000) | (Uint32(i) << Uint32(16)))
        st_shared_f32(tab + i * Int32(4), _div_rn_f32(Float32(127.0), m))
        st_shared_f32(tab + Int32(512) + i * Int32(4), _div_rn_f32(m, Float32(127.0)))
        i += Int32(threads)


def _ld_dep(addr: Int64, n: int, loc, ip):
    regs = ", ".join(f"${i}" for i in range(n))
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32()] * n), [Int64(addr).ir_value(loc=loc, ip=ip)],
                          f"ld.global.v{n}.u32 {{{regs}}}, [${n}];", ",".join(["=r"] * n + ["l"]),
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                          loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ld_dep_v4(addr: Int64, *, loc=None, ip=None):
    """Coherent 16-byte load of the quantizer's scratch (written by the PDL primary grid while this grid runs, so
    never through the non-coherent ``.nc`` path), ordered after ``griddepcontrol.wait``."""
    return _ld_dep(addr, 4, loc, ip)


@dsl_user_op
def _ld_dep_v2(addr: Int64, *, loc=None, ip=None):
    return _ld_dep(addr, 2, loc, ip)


@dsl_user_op
def _ld_dep_v2_idx(base: Int64, byte_off: Int32, *, loc=None, ip=None):
    """Coherent 8-byte load at ``base + u64(byte_off)`` keeping one 64-bit base pointer live across loops."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(base).ir_value(loc=loc, ip=ip), Int32(byte_off).ir_value(loc=loc, ip=ip)],
        "{ .reg .u64 p; cvt.u64.u32 p, $3; add.u64 p, $2, p; ld.global.v2.u32 {$0, $1}, [p]; }",
        "=r,=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


def _a8d_split_lines(kind: str, op: dict[str, str]) -> list[str]:
    """PTX of a lane's two fq4 / fq6 steps to INT8 words: raw ``q`` (fq4) or ``q ^ 0x80`` (fq6). The value math is
    that of :func:`._fitq2._fitq2_split_lines`, without its fragment offset."""
    lines = ["{ .reg .b32 x, A, B, t, c, f, r;"]
    for s in range(2):
        coarse, prev = (op["c0"], op["prev"]) if s == 0 else (op["c1"], op["c0"])
        fw = op["f0"] if s == 0 else op["f1"]
        lines += [f"shf.r.wrap.b32 x, {coarse}, {prev}, {op['sh']};",
                  f"mul.lo.u32 A, x, {op['k0']};", f"mul.lo.u32 B, x, {op['k1']};",
                  f"shf.l.wrap.b32 f, {fw}, {fw}, {op['fsh']};"]
        if kind == "fq4":
            # q = nib(x*K0) + low(x*K1) + 4f.
            lines += ["shr.u32 t, A, 4;", "and.b32 t, t, 0x0f0f0f0f;", "mad.lo.u32 c, t, 0xfffffff1, A;",
                      "and.b32 B, B, 0x0f0f0f0f;", "add.u32 c, c, B;", "and.b32 f, f, 0x0c0c0c0c;",
                      f"add.u32 ${s}, c, f;"]
        else:
            # q = 3*(nib(A) + nib(B)) + 4f = sck*x - 45*(hi(A) + hi(B)) + 4f.
            lines += ["shr.u32 B, B, 4;", "and.b32 B, B, 0x0f0f0f0f;", "and.b32 A, A, 0xf0f0f0f0;", "shr.u32 A, A, 4;",
                      "add.u32 t, A, B;", "and.b32 f, f, 0x3c3c3c3c;", "mad.lo.u32 f, t, 0xffffffd3, f;",
                      f"mad.lo.u32 r, x, {op['sck']}, f;", f"xor.b32 ${s}, r, 0x80808080;"]
    return lines + ["}"]


@dsl_user_op
def _a8d_split_asm(prev, c0, c1, f0, f1, k0, k1, sck, sh, fsh, kind: str, *, loc=None, ip=None):
    named = [("prev", Uint32(prev)), ("c0", Uint32(c0)), ("c1", Uint32(c1)), ("f0", Uint32(f0)),
             ("f1", Uint32(f1)), ("k0", Uint32(k0)), ("k1", Uint32(k1))]
    if kind == "fq6":
        named.append(("sck", Uint32(sck)))
    named += [("sh", Int32(sh)), ("fsh", Int32(fsh))]
    op = {name: f"${2 + i}" for i, (name, _) in enumerate(named)}
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2), [v.ir_value(loc=loc, ip=ip) for _, v in named],
        "\n".join(_a8d_split_lines(kind, op)), ",".join(["=&r"] * 2 + ["r"] * len(named)),
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(2))


def a8d_split_decode(c0, c1, f0, f1, consts, kind: str):
    """INT8 words ``(half 0, half 1)`` of a lane's fq4 / fq6 tile from its staged words (one shuffle: all lanes)."""
    prev_lane, k0, k1, sck, sh, fsh = consts
    prev = _shfl_idx(c1, prev_lane)
    return _a8d_split_asm(prev, c0, c1, f0, f1, k0, k1, sck, sh, fsh, kind)


def a8d_planar_decode(tile_ptr: Int64, lane: Int32, kind: str):
    """INT8 words ``(half 0, half 1)`` of a lane's planar-code tile at global ``tile_ptr`` (all lanes call)."""
    if kind in FITQ2_LOW_CODES:
        return fitq2_low_lane_codes(tile_ptr, lane, kind, global_tile=True)
    r0, r1 = fitq2_lane_codes(*fitq2_lane_states(tile_ptr, lane, kind, global_tile=True), lane, kind)
    if kind in A8D_WIDE:
        sign = Uint32(0x80808080)
        return r0 ^ sign, r1 ^ sign
    return r0, r1


class Fitq2A8Decode:
    """INT8 IMMA decode (rows 1..64) of one dense FITQ 2.0 projection: ``quantize`` then ``gemm``."""

    def __init__(self, k: int, n: int, codebook: str, *, sharded_side: int = 1, max_rows: int = A8D_MAX_ROWS,
                 routes=None, pipeline: bool = True, min_blocks: int | None = None,
                 dyn_pipe: bool | None = None, s_ahead: int | None = None, counters: bool = True,
                 widths: tuple[int, ...] | None = None):
        """``counters`` False: no route uses the scratch's arrival counters, so the GEMM can follow an activation stage
        of another matrix (:meth:`route_counts`), any number of times. ``widths``: the ``n`` outputs are those of
        several matrices, one after another: ``payload`` is the first one's, ``stack`` the pointers of the others'."""
        self.kind = a8d_kind(codebook)
        # N16 routes: one block's loads ahead of its math (unrolled), or A16's per-block loop; launch bound.
        self.pipeline_ok = bool(pipeline)
        # N16 routes outside the unrolled pipeline (more than 8 blocks per warp or more than 16 rows): keep the next
        # block's weights and activations in flight across the loop (the lookahead clamps at the warp's last block, so
        # no extra DRAM traffic). Shared-memory route: weight blocks loaded ahead of the per-block barrier (ptxas
        # keeps global loads behind bar.sync, so the source depth is the issue depth). None: the measured RTX rule
        # per route (:meth:`_dyn_pipe`, :meth:`_s_ahead`; #1057 A3 sweep), off on GB10 (bandwidth-bound).
        self.dyn_pipe = dyn_pipe
        if s_ahead is not None and s_ahead < 1:
            raise ValueError(f"INT8 decode: s_ahead must be >= 1, got {s_ahead}")
        self.s_ahead = s_ahead
        from ._sm120_decode import resolve_target_cc
        self.sm121 = resolve_target_cc() == (12, 1)
        self.min_blocks = min_blocks
        if k % 128 or n % 16 or k <= 0 or n <= 0:
            raise ValueError(f"INT8 decode needs K % 128 == 0 and N % 16 == 0, got K={k}, N={n}")
        if sharded_side not in (1, 2) or n % 128:
            raise ValueError("INT8 decode needs sharded side 1 or 2 and N % 128 == 0")
        if not 0 < max_rows <= A8D_MAX_ROWS:
            raise ValueError(f"INT8 decode supports max_rows 1..{A8D_MAX_ROWS}")
        self.k, self.n = int(k), int(n)
        self.widths = None if widths is None else tuple(int(w) for w in widths)
        if self.widths is not None and (len(self.widths) < 2 or sum(self.widths) != self.n or sharded_side != 1
                                        or any(w <= 0 or w % 128 for w in self.widths)):
            raise ValueError(f"INT8 decode: stacked widths {self.widths} must be multiples of 128 that add up to N={n}, "
                             "sharded side 1")
        self.input_units = sharded_side == 2
        self.max_rows = int(max_rows)
        self.rows_pad = a8d_rows_pad(self.max_rows)
        self.nkb = self.k // 128
        self.splits = (self.k + 1023) // 1024
        if self.splits > 32:
            raise ValueError("INT8 decode supports K <= 32768")
        self.tile_bytes = a8d_tile_bytes(self.kind)
        self.k16_byte_stride = 8 * self.tile_bytes
        self.row_scale_offset = self.k * self.n // 256 * self.tile_bytes
        # From the kernels' row scale base: the payload itself, or a stacked matrix's own row scales (_matrix_ptrs).
        self.srow_off = self.row_scale_offset if self.widths is None else 0
        self.centre = a8d_centre(self.kind)
        self.unit_bits = a8d_unit_bits(self.kind)
        self.split_code = self.kind in ("fq4", "fq6")
        self.plain8 = self.kind == FITQ2_PLAIN8
        self.low_code = self.kind in FITQ2_LOW_CODES
        self.n_words = 4 if self.split_code else 2
        self.dense_id = _DENSE_ID.get(self.kind)
        (self.aq_off, self.asc_off, self.s_off, self.part_off, self.cnt_off,
         self.scratch_bytes) = a8d_scratch_layout(self.max_rows, self.k, self.n)
        self.st_chains, self.st_per, self.st_tpc = a8d_stage_geometry(self.k)
        self.stage_threads = 32 * self.st_per * self.st_tpc
        if routes is None:
            table = a8d_routes if self.widths is None else a8d_stack_routes
            routes = table(self.k, self.n, sm121=self.sm121, kind=self.kind)
        routes = tuple(routes)
        # Buckets up to the first that holds max_rows.
        if not (self.split_code or self.plain8):
            # Planar codes have no shared-memory route: its N16 bucket (one warp per split group, the usual spw).
            n16_spw = (self.splits + A8D_MAX_WARPS - 1) // A8D_MAX_WARPS
            routes = tuple((r[0], r[1], 1, n16_spw, A8D_QUANT) if r[4] == A8D_SMEM else r for r in routes)
        if not counters:
            # The cross-CTA route needs arrival counters at zero, and their offset follows N: an activation stage
            # resets those of its own matrix, for one GEMM. Any other GEMM on its scratch takes the N16 route.
            n16 = a8d_routes(self.k, self.n, sm121=self.sm121, kind=self.kind, smem_tb=A8D_BUCKETS[-1])
            routes = tuple(n16[A8D_BUCKETS.index(r[0])] if self.route_counts(r) else r for r in routes)
        self.routes = tuple(r for i, r in enumerate(routes) if i == 0 or routes[i - 1][0] < self.max_rows)
        self.has_smem = any(r[4] == A8D_SMEM for r in self.routes)
        for route in self.routes:
            rows, tb_n, b_sub, spw, mode = route
            smem = a8d_route_smem_bytes(self.splits, tb_n, b_sub, self.nkb, mode=mode, spw=spw)
            if smem > A8D_SMEM_LIMIT:
                raise ValueError(
                    f"INT8 decode K={self.k} max_rows={self.max_rows}: the {rows}-row route (b_sub={b_sub}) needs "
                    f"{smem} B of shared memory per CTA for its {self.splits} K1024 split totals, over the "
                    f"{A8D_SMEM_LIMIT} B limit; use a smaller max_rows or K")
            if mode == A8D_SMEM and spw not in (1, self.splits):
                raise ValueError(f"INT8 decode: shared-memory route splits per CTA must be 1 or {self.splits}, got {spw}")
            if spw < 1 or (spw > 1 and b_sub != 1):
                raise ValueError(f"INT8 decode: splits per warp {spw} needs b_sub 1, got {b_sub}")
            if mode == A8D_SMEM and not (self.split_code or self.plain8):
                raise ValueError(f"INT8 decode: the shared-memory route needs a dense code, got {self.kind}")
            if self.route_warps(route) > 32:
                raise ValueError(f"INT8 decode K={self.k}: the {rows}-row route has {self.route_warps(route)} warps (> 32)")

    def _dyn_pipe(self, nblk: int, tb_n: int) -> bool:
        """N16 dynamic loop one block ahead: RTX, more than 8 blocks per warp, up to 32 rows (NemoChonk down K22528:
        plain8 16 rows 1.09 -> 0.99 of A16, fq6 0.82-0.94; at 64 rows it spills, 1.7x)."""
        if self.dyn_pipe is not None:
            return self.dyn_pipe
        return not self.sm121 and nblk > 8 and tb_n <= 4

    def _s_ahead(self, tb_n: int) -> int:
        """Shared-memory route weight depth: RTX, 2 blocks up to 16 rows and at 32 rows unless 4 splits (GLM Flash
        o_proj fq6 1.00 -> 0.96 of A16; 4 splits at 32 rows and every 64-row bucket lose); 1 otherwise."""
        if self.s_ahead is not None:
            return self.s_ahead
        return 2 if not self.sm121 and (tb_n <= 2 or (tb_n == 4 and self.splits != 4)) else 1

    # ------------------------------------------------------------------ storage
    def _smem_storage(self, words: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "smem": cute.struct.Align[cute.struct.MemRange[Uint32, max(16, words)], 16],
        }
        return cute.struct(Storage)

    # ------------------------------------------------------------------ 1. activation quantizer
    @cute.jit
    def _quantize_load(self, x_row: Int64, kb: Int32, lane: Int32):
        """The lane's two input words of block ``kb``. Lane ``p`` = ``8c + i`` owns natural bytes ``16i + 4c .. +3``
        (``i = p & 7``, ``c = p >> 3``). Producer order: u32 j of a 16-wide chunk holds naturals FITQ2_A16_K_PERM[2j],
        [2j + 1], so naturals 4c, 4c+1 of chunk i are u32 8i + c and 4c+2, 4c+3 are u32 8i + 4 + c."""
        i = lane & Int32(7)
        c = lane >> Int32(3)
        blk = x_row + kb.to(Int64) * Int64(256)
        return (ld_global_nc_u32(blk + ((i * Int32(8) + c) * Int32(4)).to(Int64)),
                ld_global_nc_u32(blk + ((i * Int32(8) + Int32(4) + c) * Int32(4)).to(Int64)))

    @cute.jit
    def _stage_block(self, x_ptr: Int64, suh_ptr: Int64, scales_ptr: Int64, aq_ptr: Int64, asc_ptr: Int64, row: Int32,
                     kb: Int32, lane: Int32, rotate: cutlass.Constexpr):
        """One warp quantizes block ``kb`` of token ``row``; returns the block factor ``s`` and the INT8 sum.

        Quantizer (``rotate`` False): lane ``p = 8c + i`` loads the producer-order naturals ``16i + 4c .. +3`` and
        writes word ``p``. Ingress: ``trellis_input``'s rotation (F32 ``x * suh``, normalized H128, BF16 rounding:
        the exact values the A16 producer stores) in registers; lane ``L`` holds naturals ``4L .. 4L + 3``, the
        quantizer's lane ``8(L & 3) + (L >> 2)`` values, and writes that word (block scale 1, no load).
        ``amax`` = max of the lanes' NaN-free ``max |x|`` (one ``redux.sync`` on the non-negative FP32 bits), the
        divisions are ``div.rn`` (the spec's, equal to the GEMM's tables) and the INT8 sum is one ``redux.sync``."""
        if cutlass.const_expr(rotate):
            col = kb * Int32(128) + lane * Int32(4)
            u0, u1 = ld_global_nc_v2_u32(x_ptr + (row.to(Int64) * Int64(self.k) + col.to(Int64)) * Int64(2))
            g0, g1 = ld_global_nc_v2_u32(suh_ptr + col.to(Int64) * Int64(2))
            v0, v1 = _bf16x2_to_f32x2(u0)
            v2, v3 = _bf16x2_to_f32x2(u1)
            s0, s1 = _f16x2_to_f32x2(g0)
            s2, s3 = _f16x2_to_f32x2(g1)
            h0, h1, h2, h3 = _w4a8_had128_quad(_mul_rn_f32(v0, s0), _mul_rn_f32(v1, s1), _mul_rn_f32(v2, s2),
                                               _mul_rn_f32(v3, s3), lane)
            f0, f1 = h0.to(BFloat16).to(Float32), h1.to(BFloat16).to(Float32)
            f2, f3 = h2.to(BFloat16).to(Float32), h3.to(BFloat16).to(Float32)
            word_idx = (lane & Int32(3)) * Int32(8) + (lane >> Int32(2))
        else:
            r0, r1 = self._quantize_load(x_ptr + row.to(Int64) * Int64(self.k * 2), kb, lane)
            f0, f1 = _bf16x2_to_f32x2(r0)
            f2, f3 = _bf16x2_to_f32x2(r1)
            word_idx = lane
        amax = _fmax_abs_f32(Float32(0.0), f0)
        amax = _fmax_abs_f32(amax, f1)
        amax = _fmax_abs_f32(amax, f2)
        amax = _fmax_abs_f32(amax, f3)
        amax = _fmax_f32(u32_as_f32(_redux_max_u32(_f32_bits(amax))), Float32(A8D_AMAX_FLOOR))
        inv = _div_rn_f32(Float32(127.0), amax)
        s_blk = _div_rn_f32(amax, Float32(127.0))
        word = _quant4_s8(f0, f1, f2, f3, inv)
        st_global_u32(aq_ptr + row.to(Int64) * Int64(self.k) + (kb * Int32(128) + word_idx * Int32(4)).to(Int64),
                      word)
        sa = _redux_add_s32(_dp4a_s8_ones(word, Int32(0)))
        if cutlass.const_expr(not rotate):
            s_blk = _mul_rn_f32(s_blk, _side_value(scales_ptr, kb))
        if lane == Int32(0):
            st_global_f32(asc_ptr + (kb * Int32(self.rows_pad) + row).to(Int64) * Int64(4), s_blk)
        return s_blk, sa

    @cute.jit
    def _stage(self, x_ptr: Int64, suh_ptr: Int64, scales_ptr: Int64, scratch: cute.Tensor, rows: Int32,
               rotate: cutlass.Constexpr):
        """Activation stage, spread over the GPU: task = (token, chain ``j``) = blocks ``kb = j, j + 32, ..`` of the
        token, one warp per block, ``st_tpc`` tasks per CTA. A task's chain value is ``S``'s lane-``j`` chain
        (``fma(s, fl(sum), .)`` over its blocks ascending from 0); the GEMM adds the 32 chains in the butterfly
        order (:meth:`_row_sums`), so no pass waits for a whole token here."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        chains, per, tpc = self.st_chains, self.st_per, self.st_tpc
        tl = warp // Int32(per) if cutlass.const_expr(per > 1) else warp
        m = warp - tl * Int32(per) if cutlass.const_expr(per > 1) else Int32(0)
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        ch_ptr = sc_base + Int64(self.s_off)
        sm_s = Int32(0)
        if cutlass.const_expr(per > 1):
            smem = cutlass_utils.SmemAllocator()
            storage = smem.allocate(self._smem_storage(2 * tpc * per))
            sm_s = shared_ptr_to_u32(storage.smem.data_ptr())
        sm_sa = sm_s + Int32(4 * tpc * per)
        tasks = rows * Int32(chains)
        base = Int32(cute.arch.block_idx()[0]) * Int32(tpc)
        step = Int32(cute.arch.grid_dim()[0]) * Int32(tpc)
        while base < tasks:
            task = base + tl
            if task < tasks:
                row = task // Int32(chains)
                j = task - row * Int32(chains)
                kb = j + m * Int32(32)
                if kb < Int32(self.nkb):
                    s_blk, sa = self._stage_block(x_ptr, suh_ptr, scales_ptr, aq_ptr, asc_ptr, row, kb, lane, rotate)
                    if lane == Int32(0):
                        if cutlass.const_expr(per == 1):
                            st_global_f32(ch_ptr + (row * Int32(32) + j).to(Int64) * Int64(4),
                                          fma_rn_f32(s_blk, _cvt_f32_s32(sa), Float32(0.0)))
                        else:
                            st_shared_f32(sm_s + warp * Int32(4), s_blk)
                            st_shared_i32(sm_sa + warp * Int32(4), sa)
            if cutlass.const_expr(per > 1):
                cute.arch.sync_threads()
                if tid < Int32(tpc):
                    task = base + tid
                    if task < tasks:
                        row = task // Int32(chains)
                        j = task - row * Int32(chains)
                        acc = Float32(0.0)
                        for mm in cutlass.range_constexpr(per):
                            slot = (tid * Int32(per) + Int32(mm)) * Int32(4)
                            if cutlass.const_expr((mm + 1) * 32 <= self.nkb):
                                acc = fma_rn_f32(ld_shared_f32(sm_s + slot), _cvt_f32_s32(ld_shared_i32(sm_sa + slot)),
                                                 acc)
                            else:
                                if j + Int32(32 * mm) < Int32(self.nkb):
                                    acc = fma_rn_f32(ld_shared_f32(sm_s + slot),
                                                     _cvt_f32_s32(ld_shared_i32(sm_sa + slot)), acc)
                        st_global_f32(ch_ptr + (row * Int32(32) + j).to(Int64) * Int64(4), acc)
                if base + step < tasks:
                    cute.arch.sync_threads()
            base += step

    @cute.jit
    def _zero_counters(self, scratch: cute.Tensor):
        """The shared-memory route's per-tile arrival counters start every launch at zero."""
        if cutlass.const_expr(self.has_smem):
            i = Int32(cute.arch.block_idx()[0]) * Int32(self.stage_threads) + Int32(cute.arch.thread_idx()[0])
            cnt = scratch.iterator.toint() + Int64(self.cnt_off)
            while i < Int32(self.n // 64):
                st_global_u32(cnt + i.to(Int64) * Int64(4), Uint32(0))
                i += Int32(cute.arch.grid_dim()[0]) * Int32(self.stage_threads)

    @cute.kernel
    def ingress(self, inputs: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor, rows: Int32,
                live_rows_ptr: cute.Pointer | None = None):
        """INT8 decode ingress (replaces ``trellis_input`` + the quantizer): normalized BF16 ``X[rows, K]`` to the INT8
        scratch, block scales 1 (``trellis_input``'s). The GEMM then launches with ``quantize=False``.

        When ``live_rows_ptr`` is set, ``*live_rows_ptr`` is clamped to ``[0, rows]`` (``< 0`` -> ``0``; ``> rows`` or
        ``NULL`` -> full bucket ``rows``). Arrival counters are zeroed before the live-row exit, only active rows
        ``0..live-1`` are read and quantised, and ``*live_rows_ptr`` must not change between ``ingress`` and the
        consuming prequant/stacked/output GEMMs."""
        cute.arch.griddepcontrol_launch_dependents()
        self._zero_counters(scratch)
        rows = _kernel_rows(rows, live_rows_ptr)
        self._stage(inputs.iterator.toint(), suh.iterator.toint(), Int64(0), scratch, rows, True)

    @cute.kernel
    def quantize(self, inputs: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor, rows: Int32,
                 rotation_id: Int32, live_rows_ptr: cute.Pointer | None = None):
        """Rotated BF16 ``X[rows, K]`` in the A16 producer order (the A16 decode ABI) to the INT8 scratch.

        ``live_rows_ptr`` follows the ``[0, rows]`` clamp rules (``< 0`` -> ``0``; ``> rows`` or ``NULL`` -> full
        bucket ``rows``), zeroes arrival counters before exiting on ``live == 0``, and must not change before the
        consuming GEMM completes."""
        # The GEMM may launch now: it streams weights until its griddepcontrol.wait (full completion of this grid).
        cute.arch.griddepcontrol_launch_dependents()
        self._zero_counters(scratch)
        rows = _kernel_rows(rows, live_rows_ptr)
        self._stage(inputs[rotation_id], Int64(0), scales.iterator.toint(), scratch, rows, False)

    @cute.jit
    def _row_sums(self, ch_ptr: Int64, sums: Int32, rows: Int32, tid: Int32, threads: cutlass.Constexpr,
                  tokens: cutlass.Constexpr):
        """``S`` of tokens ``0 .. min(rows, tokens) - 1`` into shared memory ``sums`` (F32 per token): thread ``t``
        adds token ``t``'s 32 chain values as the quantizer's butterfly does (pairs ``j``, ``j ^ 1``, then ``^ 2``,
        ..; chains ``j >= K/128`` are 0). Behind ``griddepcontrol.wait``; the caller syncs before reading."""
        lim = min(rows, Int32(tokens))
        for it in cutlass.range_constexpr((tokens + threads - 1) // threads):
            t = tid + Int32(it * threads)
            if t < lim:
                vals = []
                base = ch_ptr + t.to(Int64) * Int64(128)
                for q in cutlass.range_constexpr((self.st_chains + 3) // 4):
                    w = _ld_dep_v4(base + Int64(16 * q))
                    for e in cutlass.range_constexpr(4):
                        vals.append(u32_as_f32(w[e]) if 4 * q + e < self.st_chains else Float32(0.0))
                st_shared_f32(sums + t * Int32(4), _butterfly_sum(vals + [Float32(0.0)] * (32 - len(vals))))


    @cute.jit
    def _epilogue_sums(self, ch_ptr: Int64, sums: Int32, rows: Int32, tid: Int32, task: Int32, first_task: Int32,
                       threads: cutlass.Constexpr, tokens: cutlass.Constexpr):
        """:meth:`_row_sums` for the GEMMs' epilogue. GB10 (192 CTAs, several tiles each): once per CTA, on its first
        tile (8 KB of chain reads per tile at 64 rows otherwise). RTX: every tile (a CTA covers one tile at these
        shapes, and the first-tile branch cost 0.4-2 us at rows 1-16 in the #1057 A3 r9 A/B)."""
        if cutlass.const_expr(self.sm121):
            if task == first_task:
                self._row_sums(ch_ptr, sums, rows, tid, threads, tokens)
        else:
            self._row_sums(ch_ptr, sums, rows, tid, threads, tokens)


    # ------------------------------------------------------------------ 2. INT8 GEMM
    @cute.jit
    def _srow_pair(self, srow_ptr: Int64, col0: Int32, g: Int32):
        """Row factors of the lane's MMA rows ``g`` / ``g + 8``: outputs ``2g``, ``2g + 1`` (fq codes), ``g``,
        ``g + 8`` (plain8: the loader re-tile keeps contiguous n-halves)."""
        if cutlass.const_expr(self.plain8):
            return (load_srow_one(srow_ptr, col0 + g),
                    load_srow_one(srow_ptr, col0 + g + Int32(8)))
        return load_srow_pair(srow_ptr, col0 + g * Int32(2))

    @cute.jit
    def _st_out(self, addr: Int64, v0: Float32, v1: Float32):
        """One token's two outputs of the lane (:meth:`_srow_pair` columns)."""
        if cutlass.const_expr(self.plain8):
            st_global_f32(addr, v0)
            st_global_f32(addr + Int64(32), v1)
        else:
            st_global_v2_f32(addr, v0, v1)

    @cute.jit
    def _matrix_ptrs(self, payload: cute.Tensor, stack, nb: Int32):
        """Stacked matrices: ``(tiles, row scales)`` of the matrix that holds N128 block ``nb``, rebased so that the
        stack's own tile offsets and output columns address them. A tile lies in one matrix (widths are N128 blocks)."""
        block_bytes = self.k // 2 * self.tile_bytes
        tiles, srow = Int64(0), Int64(0)
        start = 0
        for i in cutlass.range_constexpr(len(self.widths)):
            base = payload.iterator.toint() if cutlass.const_expr(i == 0) else stack[i - 1].toint()
            blocks = self.widths[i] // 128
            t = base - Int64(start * block_bytes)
            r = base + Int64(blocks * block_bytes - start * 128 * 4)
            if cutlass.const_expr(i == 0):
                tiles, srow = t, r
            else:
                here = nb >= Int32(start)
                tiles, srow = Int64(cutlass.select_(here, t, tiles)), Int64(cutlass.select_(here, r, srow))
            start += blocks
        return tiles, srow

    @cute.jit
    def _lane_bases(self, payload_ptr: Int64, lane: Int32):
        if cutlass.const_expr(self.split_code):
            first, second = fitq2_lane_word_offsets(lane, self.dense_id)
            return payload_ptr + first.to(Int64), payload_ptr + second.to(Int64)
        if cutlass.const_expr(self.plain8):
            first, _ = fitq2_lane_word_offsets(lane, self.dense_id)
            return payload_ptr + first.to(Int64), payload_ptr
        return payload_ptr, payload_ptr

    @cute.jit
    def _load_weights(self, u_buf: cute.Tensor, w_kb: Int64, w_kb_f: Int64, policy):
        """Raw staged words of the block's eight K16 tiles (fq4 / fq6 / plain8)."""
        for t in cutlass.range_constexpr(8):
            if cutlass.const_expr(self.kind == "fq4"):
                # Staged fq4 [C2g, C2g+1, F2g, F2g+1]: the lane's coarse and fine pairs are one 16-byte chunk.
                u_buf[t, 0], u_buf[t, 1], u_buf[t, 2], u_buf[t, 3] = _ld_l2_v4_off_pf(
                    w_kb, t * self.k16_byte_stride, policy)
            else:
                c0, c1 = _ld_l2_v2_off_pf(w_kb, t * self.k16_byte_stride, policy)
                u_buf[t, 0], u_buf[t, 1] = c0, c1
                if cutlass.const_expr(self.split_code):
                    f0, f1 = _ld_l2_v2_off_pf(w_kb_f, t * self.k16_byte_stride, policy)
                    u_buf[t, 2], u_buf[t, 3] = f0, f1

    @cute.jit
    def _decode_weights(self, dec: cute.Tensor, u_buf: cute.Tensor, tile_ptr: Int64, lane: Int32, consts):
        """``dec[t, h]``: the lane's INT8 words of the block's eight K16 tiles (half ``h``). Planar codes load here."""
        for t in cutlass.range_constexpr(8):
            if cutlass.const_expr(self.split_code):
                h0, h1 = a8d_split_decode(u_buf[t, 0], u_buf[t, 1], u_buf[t, 2], u_buf[t, 3], consts, self.kind)
            elif cutlass.const_expr(self.plain8):
                h0, h1 = fitq_plain8_to_s8x4x2(u_buf[t, 0], u_buf[t, 1])
            else:
                h0, h1 = a8d_planar_decode(tile_ptr + Int64(t * self.k16_byte_stride), lane, self.kind)
            dec[t, 0], dec[t, 1] = h0, h1

    @cute.jit
    def _block_weights(self, dec: cute.Tensor, w_kb: Int64, w_kb_f: Int64, tile_ptr: Int64, lane: Int32, consts,
                       policy):
        """Load and decode one block's eight K16 tiles (the decode-word probe's entry)."""
        u_buf = cute.make_rmem_tensor((8, self.n_words), Uint32)
        if cutlass.const_expr(self.split_code or self.plain8):
            self._load_weights(u_buf, w_kb, w_kb_f, policy)
        self._decode_weights(dec, u_buf, tile_ptr, lane, consts)

    @cute.jit
    def _tile_off(self, kb: Int32, nb: Int32, n16_sub: Int32) -> Int64:
        """Byte offset of tile ``(K16 0 of block kb, n16 tile 8nb + n16_sub)`` (the outer tile order)."""
        if cutlass.const_expr(self.input_units):
            tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + n16_sub
        else:
            tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + n16_sub
        return tile_kb.to(Int64) * Int64(self.tile_bytes)

    @cute.jit
    def _prefetch(self, kb0: Int32, b_local: Int32, nb: Int32, n16_sub: Int32, w_base: Int64, w_base_f: Int64,
                  policy):
        """Raw words of the warp's block ``kb0 + b_local`` (kb clamped in range; planar codes load in the decode)."""
        u_buf = cute.make_rmem_tensor((8, self.n_words), Uint32)
        if cutlass.const_expr(self.split_code or self.plain8):
            kb = min(kb0 + b_local, Int32(self.nkb - 1))
            off = self._tile_off(kb, nb, n16_sub)
            self._load_weights(u_buf, w_base + off, w_base_f + off, policy)
        return u_buf

    @cute.jit
    def _prefetch_act(self, kb0: Int32, b_local: Int32, g: Int32, last: Int32, lane: Int32, aq_ptr: Int64,
                      asc_ptr: Int64, tb_n: cutlass.Constexpr):
        """The quantizer's INT8 activations (B registers) and block factors of the warp's block ``kb0 + b_local``
        (kb clamped in range). Behind ``griddepcontrol.wait``."""
        xs = cute.make_rmem_tensor((tb_n, 8), Uint32)
        sc = cute.make_rmem_tensor((tb_n, 2), Float32)
        self._load_act(xs, sc, kb0, b_local, g, last, lane, aq_ptr, asc_ptr, tb_n)
        return xs, sc

    @cute.jit
    def _load_act(self, xs: cute.Tensor, sc: cute.Tensor, kb0: Int32, b_local: Int32, g: Int32, last: Int32,
                  lane: Int32, aq_ptr: Int64, asc_ptr: Int64, tb_n: cutlass.Constexpr):
        """:meth:`_prefetch_act` into the given registers."""
        kb = min(kb0 + b_local, Int32(self.nkb - 1))
        for tb in cutlass.range_constexpr(tb_n):
            tok = min(Int32(tb * 8) + g, last)
            a_ptr = aq_ptr + tok.to(Int64) * Int64(self.k) + kb.to(Int64) * Int64(128)
            xs[tb, 0], xs[tb, 1], xs[tb, 2], xs[tb, 3] = _ld_dep_v4(a_ptr)
            xs[tb, 4], xs[tb, 5], xs[tb, 6], xs[tb, 7] = _ld_dep_v4(a_ptr + Int64(16))
            sc[tb, 0], sc[tb, 1] = self._block_scales(asc_ptr, kb, tb, lane)

    @cute.jit
    def _act_raw(self, x_ptr: Int64, kb0: Int32, b_local: Int32, g: Int32, c: Int32, last: Int32,
                 tb_n: cutlass.Constexpr):
        """Fused routes: the BF16 inputs of the lane's B registers for block ``kb0 + b_local`` (kb clamped), token
        ``8tb + g``. Producer order: naturals ``16q + 4c``, ``+1`` are u32 ``8q + c`` and ``16q + 4c + 2``, ``+3``
        are u32 ``8q + 4 + c`` of the block (chunk ``q``). Behind ``griddepcontrol.wait``."""
        kb = min(kb0 + b_local, Int32(self.nkb - 1))
        raw = cute.make_rmem_tensor((tb_n, 16), Uint32)
        for tb in cutlass.range_constexpr(tb_n):
            tok = min(Int32(tb * 8) + g, last)
            base = x_ptr + tok.to(Int64) * Int64(self.k * 2) + (kb * Int32(256) + c * Int32(4)).to(Int64)
            for q in cutlass.range_constexpr(8):
                raw[tb, 2 * q] = ld_global_nc_u32_offset(base, 32 * q)
                raw[tb, 2 * q + 1] = ld_global_nc_u32_offset(base, 32 * q + 16)
        return raw

    @cute.jit
    def _act_quant(self, raw: cute.Tensor, kb: Int32, g: Int32, c: Int32, scales_ptr: Int64, tab: Int32,
                   tb_n: cutlass.Constexpr):
        """Fused routes: quantize the lane's B registers of block ``kb`` (in range) with the quantizer's FP32 math.
        The four lanes ``c`` of token ``g`` hold its 128 inputs, so amax and the activation sum are quad
        reductions (max and integer sums: order free). Lane ``c == 0`` records ``s`` and the sum in the ``S`` tables;
        returns the B words and the block factors of tokens ``2c`` and ``2c + 1``."""
        xs = cute.make_rmem_tensor((tb_n, 8), Uint32)
        sc = cute.make_rmem_tensor((tb_n, 2), Float32)
        side = _side_value(scales_ptr, kb)
        for tb in cutlass.range_constexpr(tb_n):
            m = cute.make_rmem_tensor((4,), Float32)
            for e in cutlass.range_constexpr(4):
                m[e] = _amax_bf16x2(Float32(0.0), raw[tb, e])
            for w in cutlass.range_constexpr(4, 16):
                m[w % 4] = _amax_bf16x2(m[w % 4], raw[tb, w])
            amax = _fmax_f32(_fmax_f32(m[0], m[1]), _fmax_f32(m[2], m[3]))
            amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
            amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
            amax = _fmax_f32(amax, Float32(A8D_AMAX_FLOOR))
            inv, s_div = _div127_tables(amax, tab + Int32(self.nkb * tb_n * 64))
            for q in cutlass.range_constexpr(8):
                xs[tb, q] = _quant4_bf16(raw[tb, 2 * q], raw[tb, 2 * q + 1], inv)
            sa0 = _dp4a_s8_ones(xs[tb, 1], _dp4a_s8_ones(xs[tb, 0], Int32(0)))
            sa1 = _dp4a_s8_ones(xs[tb, 3], _dp4a_s8_ones(xs[tb, 2], Int32(0)))
            sa2 = _dp4a_s8_ones(xs[tb, 5], _dp4a_s8_ones(xs[tb, 4], Int32(0)))
            sa3 = _dp4a_s8_ones(xs[tb, 7], _dp4a_s8_ones(xs[tb, 6], Int32(0)))
            sa = (sa0 + sa1) + (sa2 + sa3)
            sa = sa + cute.arch.shuffle_sync_bfly(sa, offset=1)
            sa = sa + cute.arch.shuffle_sync_bfly(sa, offset=2)
            s_blk = _mul_rn_f32(s_div, side)
            if c == Int32(0):
                idx = kb * Int32(8 * tb_n) + Int32(tb * 8) + g
                st_shared_f32(tab + idx * Int32(4), s_blk)
                st_shared_i32(tab + Int32(self.nkb * tb_n * 32) + idx * Int32(4), sa)
            sc[tb, 0] = Float32(cute.arch.shuffle_sync(s_blk, c * Int32(8)))
            sc[tb, 1] = Float32(cute.arch.shuffle_sync(s_blk, c * Int32(8) + Int32(4)))
        return xs, sc

    @cute.jit
    def _fused_s(self, sv: cute.Tensor, tab: Int32, lane: Int32, c: Int32, tb_n: cutlass.Constexpr):
        """Fused routes, one warp: ``S`` of the lane's epilogue tokens ``8tb + 2c``, ``+1`` from the tables, in the
        quantizer's order. Lane ``(t, q)`` (``t = lane >> 2``) runs chains ``8q .. 8q + 7`` of token ``8tb + t`` (chain
        ``j``: ``fma(s, fl(sum), .)`` over ``kb = j, j + 32, ..`` from 0), adds them as butterfly rounds 0..2 would
        (``((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7))``), then rounds 3 and 4 are ``q ^ 1`` and ``q ^ 2``."""
        t_loc = lane >> Int32(2)
        q = lane & Int32(3)
        sa_tab = tab + Int32(self.nkb * tb_n * 32)
        for tb in cutlass.range_constexpr(tb_n):
            tok = Int32(tb * 8) + t_loc
            ch = cute.make_rmem_tensor((8,), Float32)
            for jj in cutlass.range_constexpr(8):
                ch[jj] = Float32(0.0)
                j = q * Int32(8) + Int32(jj)
                for it in cutlass.range_constexpr((self.nkb + 31) // 32):
                    kb = j + Int32(32 * it)
                    off = (kb * Int32(8 * tb_n) + tok) * Int32(4)
                    if cutlass.const_expr((it + 1) * 32 <= self.nkb):
                        ch[jj] = fma_rn_f32(ld_shared_f32(tab + off), _cvt_f32_s32(ld_shared_i32(sa_tab + off)), ch[jj])
                    else:
                        if kb < Int32(self.nkb):
                            ch[jj] = fma_rn_f32(ld_shared_f32(tab + off), _cvt_f32_s32(ld_shared_i32(sa_tab + off)),
                                                ch[jj])
            v = add_rn_f32(add_rn_f32(add_rn_f32(ch[0], ch[1]), add_rn_f32(ch[2], ch[3])),
                           add_rn_f32(add_rn_f32(ch[4], ch[5]), add_rn_f32(ch[6], ch[7])))
            v = add_rn_f32(v, cute.arch.shuffle_sync_bfly(v, offset=1))
            v = add_rn_f32(v, cute.arch.shuffle_sync_bfly(v, offset=2))
            sv[tb, 0] = Float32(cute.arch.shuffle_sync(v, c * Int32(8)))
            sv[tb, 1] = Float32(cute.arch.shuffle_sync(v, c * Int32(8) + Int32(4)))

    @cute.jit
    def _block_scales(self, asc_ptr: Int64, kb: Int32, tb: int, lane: Int32):
        """Block factors of the lane's tokens ``8tb + 2c`` and ``8tb + 2c + 1``."""
        tok = Int32(tb * 8) + (lane & Int32(3)) * Int32(2)
        s0, s1 = _ld_dep_v2(asc_ptr + (kb * Int32(self.rows_pad) + tok).to(Int64) * Int64(4))
        return u32_as_f32(s0), u32_as_f32(s1)

    @cute.jit
    def _table_scales(self, tab: Int32, kb: Int32, tb: int, c: Int32, tb_n: cutlass.Constexpr):
        """Fused routes: block factors of tokens ``8tb + 2c``, ``+1`` from the ``S`` table (after the barrier)."""
        return ld_shared_v2_f32_offset(tab + (kb * Int32(8 * tb_n) + c * Int32(2)) * Int32(4), tb * 32)

    @cute.jit
    def _rescale(self, total: cute.Tensor, raw0: Uint32, raw1: Uint32, raw2: Uint32, raw3: Uint32, s0: Float32,
                 s1: Float32, tb: int):
        """``total[tb, :] = fma(fl(acc), s[token, kb], total)``: accumulators ``(out 2g, tok 2c)``,
        ``(2g, 2c+1)``, ``(2g+1, 2c)``, ``(2g+1, 2c+1)``."""
        total[tb, 0] = a8_rescale(total[tb, 0], raw0, s0)
        total[tb, 1] = a8_rescale(total[tb, 1], raw1, s1)
        total[tb, 2] = a8_rescale(total[tb, 2], raw2, s0)
        total[tb, 3] = a8_rescale(total[tb, 3], raw3, s1)

    @cute.jit
    def _block(self, total: cute.Tensor, u_cur: cute.Tensor, act, b_local: Int32, kb0: Int32, split0: Int32,
               sub: Int32, nb: Int32, n16_sub: Int32, lane: Int32, consts, payload_ptr: Int64, smem_lane: Int32,
               tab: Int32, scales_ptr: Int64, tb_n: cutlass.Constexpr, b_sub: cutlass.Constexpr,
               fused: cutlass.Constexpr):
        """One K128 block of the warp: IMMA over its tokens, then the block factor (sub 0) or a shared slot. ``act``
        is the raw BF16 inputs (fused) or the quantizer's ``(B words, factors)``."""
        bps = 8 // b_sub
        magic = Uint32(A8_MAGIC_BITS)
        kb = kb0 + b_local
        if kb < Int32(self.nkb):
            if cutlass.const_expr(fused):
                xs, sc = self._act_quant(act, kb, lane >> Int32(2), lane & Int32(3), scales_ptr, tab, tb_n)
            else:
                xs, sc = act
            dec = cute.make_rmem_tensor((8, 2), Uint32)
            self._decode_weights(dec, u_cur, payload_ptr + self._tile_off(kb, nb, n16_sub), lane, consts)
            acc = cute.make_rmem_tensor((tb_n, 4), Uint32)
            acc.fill(magic)
            for tb in cutlass.range_constexpr(tb_n):
                for j in cutlass.range_constexpr(4):
                    d0, d1, d2, d3 = imma_m16n8k32_s8(
                        acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3],
                        dec[2 * j, 0], dec[2 * j, 1], dec[2 * j + 1, 0], dec[2 * j + 1, 1],
                        xs[tb, 2 * j], xs[tb, 2 * j + 1],
                    )
                    acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3] = d0, d1, d2, d3
            if cutlass.const_expr(b_sub == 1):
                for tb in cutlass.range_constexpr(tb_n):
                    self._rescale(total, acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3], sc[tb, 0],
                                  sc[tb, 1], tb)
            else:
                if sub == Int32(0):
                    for tb in cutlass.range_constexpr(tb_n):
                        self._rescale(total, acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3], sc[tb, 0],
                                      sc[tb, 1], tb)
                else:
                    slot = split0 * Int32(8 - bps) + (sub - Int32(1)) * Int32(bps) + b_local
                    for tb in cutlass.range_constexpr(tb_n):
                        st_shared_v4_u32(smem_lane + (slot * Int32(tb_n) + Int32(tb)) * Int32(512),
                                         acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3])

    @cute.jit
    def _block_low(self, total: cute.Tensor, b_local: Int32, kb0: Int32, split0: Int32, sub: Int32, nb: Int32,
                   n16_sub: Int32, g: Int32, last: Int32, lane: Int32, payload_ptr: Int64, sc_base: Int64,
                   smem_lane: Int32, tb_n: cutlass.Constexpr, b_sub: cutlass.Constexpr):
        """Sub-2-bit planar block (non-fused): stream K32 pairs ``j = 0..3`` (rolled) so only two tiles' decoded
        weights and one K32 activation pair per token block are live at once, keeping every SM120/SM121 bucket
        (including 16-warp stacked and 64-row routes) strictly zero-spill with identical IMMA/FMA math."""
        bps = 8 // b_sub
        magic = Uint32(A8_MAGIC_BITS)
        kb = kb0 + b_local
        if kb < Int32(self.nkb):
            tile_ptr = payload_ptr + self._tile_off(kb, nb, n16_sub)
            kb_aq = sc_base + Int64(self.aq_off) + ((lane & Int32(3)) * Int32(32)).to(Int64) + kb.to(Int64) * Int64(128)
            acc = cute.make_rmem_tensor((tb_n, 4), Uint32)
            acc.fill(magic)
            for j in cutlass.range(4, unroll=1):
                t_ptr = tile_ptr + (j * Int32(2 * self.k16_byte_stride)).to(Int64)
                a0, a1 = fitq2_low_lane_codes(t_ptr, lane, self.kind, global_tile=True)
                a2, a3 = fitq2_low_lane_codes(t_ptr + Int64(self.k16_byte_stride), lane, self.kind, global_tile=True)
                j_off = j * Int32(8)
                for tb in cutlass.range_constexpr(tb_n):
                    tok = min(Int32(tb * 8) + g, last)
                    x0, x1 = _ld_dep_v2_idx(kb_aq, tok * Int32(self.k) + j_off)
                    d0, d1, d2, d3 = imma_m16n8k32_s8(
                        acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3],
                        a0, a1, a2, a3, x0, x1,
                    )
                    acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3] = d0, d1, d2, d3
            asc_ptr = sc_base + Int64(self.asc_off)
            if cutlass.const_expr(b_sub == 1):
                for tb in cutlass.range_constexpr(tb_n):
                    s0, s1 = self._block_scales(asc_ptr, kb, tb, lane)
                    self._rescale(total, acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3], s0, s1, tb)
            else:
                if sub == Int32(0):
                    for tb in cutlass.range_constexpr(tb_n):
                        s0, s1 = self._block_scales(asc_ptr, kb, tb, lane)
                        self._rescale(total, acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3], s0, s1, tb)
                else:
                    slot = split0 * Int32(8 - bps) + (sub - Int32(1)) * Int32(bps) + b_local
                    for tb in cutlass.range_constexpr(tb_n):
                        st_shared_v4_u32(smem_lane + (slot * Int32(tb_n) + Int32(tb)) * Int32(512),
                                         acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3])

    @cute.jit
    def _split_done(self, total: cute.Tensor, b_local: Int32, split0: Int32, t_base: Int32,
                    tb_n: cutlass.Constexpr):
        """``spw > 1``: after the last block of one of the warp's splits, hand the split's total to shared memory
        (split 0 in the last slot, so no warp holds a second accumulator) and restart the chain from 0."""
        split = split0 + (b_local >> Int32(3))
        if split < Int32(self.splits):
            slot = split - Int32(1) if split > Int32(0) else Int32(self.splits - 1)
            for tb in cutlass.range_constexpr(tb_n):
                st_shared_v4_u32(t_base + (slot * Int32(tb_n) + Int32(tb)) * Int32(512),
                                 _f32_bits(total[tb, 0]), _f32_bits(total[tb, 1]),
                                 _f32_bits(total[tb, 2]), _f32_bits(total[tb, 3]))
        total.fill(Float32(0.0))

    @cute.kernel
    def gemm(self, inputs: cute.Tensor | None, scales: cute.Tensor | None, scratch: cute.Tensor, payload: cute.Tensor,
             output: cute.Tensor, rows: Int32, rotation_id: Int32, tb_n: cutlass.Constexpr, b_sub: cutlass.Constexpr,
             spw: cutlass.Constexpr, fused: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None, stack=None):
        """N16 INT8 decode GEMM (fused ``"f"`` or quantizer-scratch ``"q"`` routes).

        ``live_rows_ptr`` clamps ``*live_rows_ptr`` to ``[0, rows]`` (``< 0`` -> ``0``; ``> rows`` or ``NULL`` -> full
        bucket ``rows``) and must not change between ``ingress``/``quantize`` and this kernel. On SM120's non-fused
        N16 route all bucket rows are computed from scratch (keeping register-capped K loops on constant-bank
        ``bucket_rows``) and only epilogue sums and output stores are limited to ``live_rows`` via ``_store_rows``;
        fused routes and SM121 bound both compute and stores to ``live_rows``."""
        bucket_rows = rows
        live_rows = _kernel_rows(rows, live_rows_ptr)
        # Non-fused SM120 live programs read quantized scratch (`aq`), which covers all `rows_pad` bucket rows:
        # keep the K loop on constant-bank `bucket_rows` and reload the live bound at the epilogue via
        # `_store_rows` so `live_rows=True` adds zero register pressure across register-capped K loops.
        # On SM121, multi-tile persistent CTAs keep `live_rows_ptr` dead after entry instead.
        reload_live = live_rows_ptr is not None and not fused and not self.sm121
        rows = bucket_rows if cutlass.const_expr(reload_live) else live_rows
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        first_task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        grp = warp // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else warp
        split0 = grp * Int32(spw)
        bps = 8 // b_sub
        nblk = bps * spw
        kb0 = split0 * Int32(8) + sub * Int32(bps)
        raw_slots = self.splits * (8 - bps) if b_sub > 1 else 0
        slot_bytes = tb_n * 512
        warps = (self.splits + spw - 1) // spw * b_sub
        route_bytes = _slot_bytes(self.splits, tb_n, b_sub, spw)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_storage(
            a8d_route_smem_bytes(self.splits, tb_n, b_sub, self.nkb, mode=A8D_FUSED if fused else A8D_QUANT,
                                 spw=spw) // 4))
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())
        smem_lane = smem_base + lane * Int32(16)
        t_base = smem_lane + Int32(raw_slots * slot_bytes)
        tab = smem_base + Int32(route_bytes)
        sm_sums = tab  # quantizer routes: the epilogue's S table (fused routes keep their own tables there)

        g = lane >> Int32(2)
        c = lane & Int32(3)
        if cutlass.const_expr(self.widths is None):
            payload_ptr = payload.iterator.toint()
            srow_ptr = payload_ptr
        else:
            payload_ptr, srow_ptr = self._matrix_ptrs(payload, stack, Int32(0))
        w_base, w_base_f = self._lane_bases(payload_ptr, lane)
        consts = fitq2_lane_consts(lane, self.dense_id) if cutlass.const_expr(self.split_code) else None
        policy = weight_stream_policy(Int32(1))
        sc_base = scratch.iterator.toint()
        aq_ptr = Int64(0) if cutlass.const_expr(self.low_code and not fused) else (
            sc_base + Int64(self.aq_off) + (c * Int32(32)).to(Int64))
        asc_ptr = Int64(0) if cutlass.const_expr(self.low_code and not fused) else sc_base + Int64(self.asc_off)
        ch_ptr = Int64(0) if cutlass.const_expr(self.low_code and not fused) else sc_base + Int64(self.s_off)
        scales_ptr = scales.iterator.toint() if cutlass.const_expr(fused) else Int64(0)
        x_ptr = inputs[rotation_id] if cutlass.const_expr(fused) else Int64(0)
        if cutlass.const_expr(fused):
            a8d_fill_div_tables(tab + Int32(self.nkb * tb_n * 64), tid, 32 * warps)
            cute.arch.sync_threads()
        n_tiles = self.n // 16
        pipeline = self.pipeline_ok and (self.split_code or self.plain8) and 1 < nblk <= 8 and tb_n <= 2

        if rows > Int32(0):
            last = rows - Int32(1)
            while task < Int32(n_tiles):
                nb = task >> Int32(3)
                n16_sub = task & Int32(7)
                if cutlass.const_expr(self.widths is not None):
                    payload_ptr, srow_ptr = self._matrix_ptrs(payload, stack, nb)
                    w_base, w_base_f = self._lane_bases(payload_ptr, lane)
                total = cute.make_rmem_tensor((tb_n, 4), Float32)
                total.fill(Float32(0.0))
                # The epilogue's row factors are static payload: load them first (except sub-2-bit codes,
                # which defer the load to warp 0's epilogue to avoid 2 live regs across 16-warp K loops).
                fa, fb = (Float32(0.0), Float32(0.0)) if cutlass.const_expr(self.low_code) else self._srow_pair(
                    srow_ptr + Int64(self.srow_off), task * Int32(16), g)
                if cutlass.const_expr(pipeline):
                    # Unrolled; the next block's weights and activations load before this block's math.
                    depth = 1 if nblk > 1 else 0
                    us = []
                    for b in cutlass.range_constexpr(depth + 1):
                        us.append(self._prefetch(kb0, Int32(b), nb, n16_sub, w_base, w_base_f, policy))
                    # The inputs (fused) or the quantizer's scratch are visible from here (programmatic dependent
                    # launch).
                    cute.arch.griddepcontrol_wait()
                    acts = []
                    for b in cutlass.range_constexpr(depth + 1):
                        if cutlass.const_expr(fused):
                            acts.append(self._act_raw(x_ptr, kb0, Int32(b), g, c, last, tb_n))
                        else:
                            acts.append(self._prefetch_act(kb0, Int32(b), g, last, lane, aq_ptr, asc_ptr, tb_n))
                    for b_local in cutlass.range_constexpr(nblk):
                        if cutlass.const_expr(b_local + depth + 1 < nblk):
                            b_next = b_local + depth + 1
                            us.append(self._prefetch(kb0, Int32(b_next), nb, n16_sub, w_base, w_base_f, policy))
                            if cutlass.const_expr(fused):
                                acts.append(self._act_raw(x_ptr, kb0, Int32(b_next), g, c, last, tb_n))
                            else:
                                acts.append(self._prefetch_act(kb0, Int32(b_next), g, last, lane, aq_ptr, asc_ptr,
                                                               tb_n))
                        self._block(total, us[b_local], acts[b_local], Int32(b_local), kb0, split0, sub, nb, n16_sub,
                                    lane, consts, payload_ptr, smem_lane, tab, scales_ptr, tb_n, b_sub, fused)
                        if cutlass.const_expr(spw > 1 and b_local % 8 == 7):
                            self._split_done(total, Int32(b_local), split0, t_base, tb_n)
                elif cutlass.const_expr(self._dyn_pipe(nblk, tb_n) and not fused and (self.split_code or self.plain8)
                                        and nblk > 1):
                    u_cur = self._prefetch(kb0, Int32(0), nb, n16_sub, w_base, w_base_f, policy)
                    cute.arch.griddepcontrol_wait()
                    xs_cur, sc_cur = self._prefetch_act(kb0, Int32(0), g, last, lane, aq_ptr, asc_ptr, tb_n)
                    u_next = cute.make_rmem_tensor((8, self.n_words), Uint32)
                    xs_next = cute.make_rmem_tensor((tb_n, 8), Uint32)
                    sc_next = cute.make_rmem_tensor((tb_n, 2), Float32)
                    # No lookahead past the warp's last block (review #3859). Split codes peel that block out of
                    # the loop; plain8 keeps it in behind a warp-uniform branch (fewer registers; #1057 A3 r8 RTX A/B:
                    # t4 nemo r1 0.895 peel / 0.935 branch, plain8 r1 1.016 peel / 0.992 branch).
                    peel = not self.plain8
                    for b_local in cutlass.range(nblk - 1 if peel else nblk, unroll=1):
                        if cutlass.const_expr(peel):
                            off = self._tile_off(min(kb0 + b_local + Int32(1), Int32(self.nkb - 1)), nb, n16_sub)
                            self._load_weights(u_next, w_base + off, w_base_f + off, policy)
                            self._load_act(xs_next, sc_next, kb0, b_local + Int32(1), g, last, lane, aq_ptr, asc_ptr,
                                           tb_n)
                        else:
                            if b_local + Int32(1) < Int32(nblk):
                                off = self._tile_off(min(kb0 + b_local + Int32(1), Int32(self.nkb - 1)), nb, n16_sub)
                                self._load_weights(u_next, w_base + off, w_base_f + off, policy)
                                self._load_act(xs_next, sc_next, kb0, b_local + Int32(1), g, last, lane, aq_ptr,
                                               asc_ptr, tb_n)
                        self._block(total, u_cur, (xs_cur, sc_cur), b_local, kb0, split0, sub, nb, n16_sub, lane,
                                    consts, payload_ptr, smem_lane, tab, scales_ptr, tb_n, b_sub, fused)
                        if cutlass.const_expr(spw > 1):
                            if (b_local & Int32(7)) == Int32(7):
                                self._split_done(total, b_local, split0, t_base, tb_n)
                        for i in cutlass.range_constexpr(8):
                            for w in cutlass.range_constexpr(self.n_words):
                                u_cur[i, w] = u_next[i, w]
                        for tb in cutlass.range_constexpr(tb_n):
                            for i in cutlass.range_constexpr(8):
                                xs_cur[tb, i] = xs_next[tb, i]
                            sc_cur[tb, 0], sc_cur[tb, 1] = sc_next[tb, 0], sc_next[tb, 1]
                    if cutlass.const_expr(peel):
                        b_last = Int32(nblk - 1)
                        self._block(total, u_cur, (xs_cur, sc_cur), b_last, kb0, split0, sub, nb, n16_sub, lane,
                                    consts, payload_ptr, smem_lane, tab, scales_ptr, tb_n, b_sub, fused)
                        if cutlass.const_expr(spw > 1 and (nblk - 1) % 8 == 7):
                            self._split_done(total, b_last, split0, t_base, tb_n)
                elif cutlass.const_expr(self.low_code and not fused):
                    cute.arch.griddepcontrol_wait()
                    for b_local in cutlass.range(nblk, unroll=1):
                        self._block_low(total, b_local, kb0, split0, sub, nb, n16_sub, g, last, lane,
                                        payload_ptr, sc_base, smem_lane, tb_n, b_sub)
                        if cutlass.const_expr(spw > 1):
                            if (b_local & Int32(7)) == Int32(7):
                                self._split_done(total, b_local, split0, t_base, tb_n)
                else:
                    for b_local in cutlass.range(nblk, unroll=1):
                        u_cur = self._prefetch(kb0, b_local, nb, n16_sub, w_base, w_base_f, policy)
                        cute.arch.griddepcontrol_wait()
                        if cutlass.const_expr(fused):
                            act = self._act_raw(x_ptr, kb0, b_local, g, c, last, tb_n)
                        else:
                            act = self._prefetch_act(kb0, b_local, g, last, lane, aq_ptr, asc_ptr, tb_n)
                        self._block(total, u_cur, act, b_local, kb0, split0, sub, nb, n16_sub, lane, consts,
                                    payload_ptr, smem_lane, tab, scales_ptr, tb_n, b_sub, fused)
                        if cutlass.const_expr(spw > 1):
                            if (b_local & Int32(7)) == Int32(7):
                                self._split_done(total, b_local, split0, t_base, tb_n)

                # Loads behind the CTA barriers, issued before them: the split's remaining block factors (sub 0)
                # and the epilogue's S (every thread one token's chains, after its griddepcontrol.wait above).
                rem = 8 - bps
                early = (not fused) and (not self.low_code) and b_sub > 1 and rem * tb_n <= 16
                rsc = cute.make_rmem_tensor((max(1, rem) if early else 1, tb_n, 2), Float32)
                if cutlass.const_expr(early):
                    if sub == Int32(0):
                        for b_rem in cutlass.range_constexpr(rem):
                            kb_rem = min(split0 * Int32(8) + Int32(bps + b_rem), Int32(self.nkb - 1))
                            for tb in cutlass.range_constexpr(tb_n):
                                rsc[b_rem, tb, 0], rsc[b_rem, tb, 1] = self._block_scales(asc_ptr, kb_rem, tb, lane)
                sv = cute.make_rmem_tensor((tb_n, 2), Float32)
                ep_rows = _store_rows(bucket_rows, live_rows_ptr) if cutlass.const_expr(reload_live) else rows
                if cutlass.const_expr(self.centre != 0.0 and not fused):
                    # Ordered before the epilogue's reads (also later tiles' on GB10) by the barriers below.
                    self._epilogue_sums(
                        sc_base + Int64(self.s_off) if cutlass.const_expr(self.low_code) else ch_ptr,
                        sm_sums, ep_rows, tid, task, first_task, 32 * warps, 8 * tb_n,
                    )

                if cutlass.const_expr(b_sub > 1):
                    cute.arch.sync_threads()
                    if sub == Int32(0):
                        if cutlass.const_expr(self.low_code and not fused):
                            low_asc_ptr = sc_base + Int64(self.asc_off)
                            for b_rem in cutlass.range(rem, unroll=1):
                                kb_rem = split0 * Int32(8) + Int32(bps) + b_rem
                                slot_addr = smem_lane + ((split0 * Int32(rem) + b_rem) * Int32(tb_n)) * Int32(512)
                                if cutlass.const_expr(self.k % 1024 == 0):
                                    for tb in cutlass.range_constexpr(tb_n):
                                        r0, r1, r2, r3 = _ld_ring_v4_u32_offset(slot_addr, tb * 512)
                                        s0, s1 = self._block_scales(low_asc_ptr, kb_rem, tb, lane)
                                        self._rescale(total, r0, r1, r2, r3, s0, s1, tb)
                                else:
                                    if kb_rem < Int32(self.nkb):
                                        for tb in cutlass.range_constexpr(tb_n):
                                            r0, r1, r2, r3 = _ld_ring_v4_u32_offset(slot_addr, tb * 512)
                                            s0, s1 = self._block_scales(low_asc_ptr, kb_rem, tb, lane)
                                            self._rescale(total, r0, r1, r2, r3, s0, s1, tb)
                        else:
                            for b_rem in cutlass.range_constexpr(rem):
                                kb_rem = split0 * Int32(8) + Int32(bps + b_rem)
                                slot_addr = smem_lane + ((split0 * Int32(rem) + Int32(b_rem)) * Int32(tb_n)) * Int32(512)
                                if cutlass.const_expr(self.k % 1024 == 0):
                                    for tb in cutlass.range_constexpr(tb_n):
                                        r0, r1, r2, r3 = _ld_ring_v4_u32_offset(slot_addr, tb * 512)
                                        if cutlass.const_expr(early):
                                            s0, s1 = rsc[b_rem, tb, 0], rsc[b_rem, tb, 1]
                                        elif cutlass.const_expr(fused):
                                            s0, s1 = self._table_scales(tab, kb_rem, tb, c, tb_n)
                                        else:
                                            s0, s1 = self._block_scales(asc_ptr, kb_rem, tb, lane)
                                        self._rescale(total, r0, r1, r2, r3, s0, s1, tb)
                                else:
                                    if kb_rem < Int32(self.nkb):
                                        for tb in cutlass.range_constexpr(tb_n):
                                            r0, r1, r2, r3 = _ld_ring_v4_u32_offset(slot_addr, tb * 512)
                                            if cutlass.const_expr(early):
                                                s0, s1 = rsc[b_rem, tb, 0], rsc[b_rem, tb, 1]
                                            elif cutlass.const_expr(fused):
                                                s0, s1 = self._table_scales(tab, kb_rem, tb, c, tb_n)
                                            else:
                                                s0, s1 = self._block_scales(asc_ptr, kb_rem, tb, lane)
                                            self._rescale(total, r0, r1, r2, r3, s0, s1, tb)

                if cutlass.const_expr(self.splits > 1):
                    if cutlass.const_expr(spw == 1):
                        if sub == Int32(0) and split0 > Int32(0):
                            for tb in cutlass.range_constexpr(tb_n):
                                st_shared_v4_u32(t_base + ((split0 - Int32(1)) * Int32(tb_n) + Int32(tb)) * Int32(512),
                                                 _f32_bits(total[tb, 0]), _f32_bits(total[tb, 1]),
                                                 _f32_bits(total[tb, 2]), _f32_bits(total[tb, 3]))
                    cute.arch.sync_threads()
                elif cutlass.const_expr(b_sub == 1 and (fused or self.centre != 0.0)):
                    # One warp: its S tables must be visible to all its lanes.
                    cute.arch.sync_threads()

                if warp == Int32(0):
                    if cutlass.const_expr(self.low_code):
                        fa, fb = self._srow_pair(srow_ptr + Int64(self.srow_off), task * Int32(16), g)
                    if cutlass.const_expr(self.centre != 0.0 and fused):
                        self._fused_s(sv, tab, lane, c, tb_n)
                    if cutlass.const_expr(self.centre != 0.0 and not fused):
                        for tb in cutlass.range_constexpr(tb_n):
                            sv[tb, 0], sv[tb, 1] = ld_shared_v2_f32_offset(sm_sums + (Int32(tb * 8) + c * Int32(2))
                                                                           * Int32(4), 0)
                    out0 = task * Int32(16) + (g if cutlass.const_expr(self.plain8) else g * Int32(2))
                    if cutlass.const_expr(self.unit_bits is not None):
                        unit = u32_as_f32(Uint32(self.unit_bits))
                        fa = _mul_rn_f32(fa, unit)
                        fb = _mul_rn_f32(fb, unit)
                    o_col = output.iterator.toint() + out0.to(Int64) * Int64(4)
                    for tb in cutlass.range_constexpr(tb_n):
                        sums = cute.make_rmem_tensor((4,), Float32)
                        if cutlass.const_expr(spw > 1):
                            q0, q1, q2, q3 = _ld_ring_v4_u32_offset(t_base, ((self.splits - 1) * tb_n + tb) * 512)
                            sums[0] = add_rn_f32(Float32(0.0), u32_as_f32(q0))
                            sums[1] = add_rn_f32(Float32(0.0), u32_as_f32(q1))
                            sums[2] = add_rn_f32(Float32(0.0), u32_as_f32(q2))
                            sums[3] = add_rn_f32(Float32(0.0), u32_as_f32(q3))
                        else:
                            for e in cutlass.range_constexpr(4):
                                sums[e] = add_rn_f32(Float32(0.0), total[tb, e])
                        for sp in cutlass.range_constexpr(self.splits - 1):
                            p0, p1, p2, p3 = _ld_ring_v4_u32_offset(t_base, (sp * tb_n + tb) * 512)
                            sums[0] = add_rn_f32(sums[0], u32_as_f32(p0))
                            sums[1] = add_rn_f32(sums[1], u32_as_f32(p1))
                            sums[2] = add_rn_f32(sums[2], u32_as_f32(p2))
                            sums[3] = add_rn_f32(sums[3], u32_as_f32(p3))
                        t0 = Int32(tb * 8) + c * Int32(2)
                        if cutlass.const_expr(self.centre != 0.0):
                            negc = Float32(-self.centre)
                            sums[0] = fma_rn_f32(negc, sv[tb, 0], sums[0])
                            sums[1] = fma_rn_f32(negc, sv[tb, 1], sums[1])
                            sums[2] = fma_rn_f32(negc, sv[tb, 0], sums[2])
                            sums[3] = fma_rn_f32(negc, sv[tb, 1], sums[3])
                        if t0 < ep_rows:
                            self._st_out(o_col + t0.to(Int64) * Int64(self.n * 4),
                                         _mul_rn_f32(sums[0], fa), _mul_rn_f32(sums[2], fb))
                        if t0 + Int32(1) < ep_rows:
                            self._st_out(o_col + (t0 + Int32(1)).to(Int64) * Int64(self.n * 4),
                                         _mul_rn_f32(sums[1], fa), _mul_rn_f32(sums[3], fb))

                if task + step < Int32(n_tiles):
                    cute.arch.sync_threads()
                task += step

    # ------------------------------------------------------------------ 3. shared-memory N64 split GEMM
    @cute.jit
    def _stage_copy(self, aq_base: Int64, kb: Int32, stage: Int32, tid: Int32, tokens: cutlass.Constexpr):
        """cp.async of block ``kb``'s INT8 activations (tokens ``0 .. tokens-1``, lane order) into a stage."""
        for i in cutlass.range_constexpr((tokens * 8 + 127) // 128):
            ch = tid + Int32(i * 128)
            if cutlass.const_expr((i + 1) * 128 <= tokens * 8):
                cp_async4_shared_global(stage + (ch >> Int32(3)) * Int32(A8D_STAGE_STRIDE) + (ch & Int32(7)) * Int32(16),
                                        aq_base + ((ch >> Int32(3)).to(Int64) * Int64(self.k) + kb.to(Int64) * Int64(128)
                                                   + ((ch & Int32(7)) * Int32(16)).to(Int64)))
            else:
                if ch < Int32(tokens * 8):
                    cp_async4_shared_global(
                        stage + (ch >> Int32(3)) * Int32(A8D_STAGE_STRIDE) + (ch & Int32(7)) * Int32(16),
                        aq_base + ((ch >> Int32(3)).to(Int64) * Int64(self.k) + kb.to(Int64) * Int64(128)
                                   + ((ch & Int32(7)) * Int32(16)).to(Int64)))

    @cute.jit
    def _block_s(self, total: cute.Tensor, u_cur: cute.Tensor, kb: Int32, nb: Int32, n16_sub: Int32, lane: Int32,
                 consts, payload_ptr: Int64, x_rd: Int32, asc_ptr: Int64, tb_n: cutlass.Constexpr):
        """One K128 block of a shared-memory-route warp: B fragments from the stage (token ``8tb + g``: words
        ``8c .. 8c+7``, two 16-byte loads), IMMA, the block factor."""
        if kb < Int32(self.nkb):
            sc = cute.make_rmem_tensor((tb_n, 2), Float32)
            for tb in cutlass.range_constexpr(tb_n):
                sc[tb, 0], sc[tb, 1] = self._block_scales(asc_ptr, kb, tb, lane)
            dec = cute.make_rmem_tensor((8, 2), Uint32)
            self._decode_weights(dec, u_cur, payload_ptr + self._tile_off(kb, nb, n16_sub), lane, consts)
            magic = Uint32(A8_MAGIC_BITS)
            for tb in cutlass.range_constexpr(tb_n):
                x0, x1, x2, x3 = _ld_ring_v4_u32_offset(x_rd, tb * 8 * A8D_STAGE_STRIDE)
                x4, x5, x6, x7 = _ld_ring_v4_u32_offset(x_rd, tb * 8 * A8D_STAGE_STRIDE + 16)
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                a0, a1, a2, a3 = magic, magic, magic, magic
                for j in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = imma_m16n8k32_s8(a0, a1, a2, a3, dec[2 * j, 0], dec[2 * j, 1], dec[2 * j + 1, 0],
                                                      dec[2 * j + 1, 1], xs[2 * j], xs[2 * j + 1])
                self._rescale(total, a0, a1, a2, a3, sc[tb, 0], sc[tb, 1], tb)

    @cute.jit
    def _reduce_tile(self, tile_n: Int32, rows: Int32, tid: Int32, part_ptr: Int64, sm_sums: Int32, srow_ptr: Int64,
                     out_ptr: Int64):
        """The last split CTA of an N64 tile: ``((0 + T_0) + T_1) + ..`` in split order, the centre term and the row
        factor, as the N16 epilogue; one item = 4 outputs of one token."""
        item = tid
        while item < rows * Int32(16):
            t = item >> Int32(4)
            n0 = tile_n * Int32(64) + (item & Int32(15)) * Int32(4)
            sums = cute.make_rmem_tensor((4,), Float32)
            for sp in cutlass.range_constexpr(self.splits):
                v = ld_global_cg_v4_u32(part_ptr + ((Int32(sp * self.rows_pad) + t).to(Int64) * Int64(self.n)
                                                    + n0.to(Int64)) * Int64(4))
                for e in cutlass.range_constexpr(4):
                    sums[e] = add_rn_f32(Float32(0.0) if cutlass.const_expr(sp == 0) else sums[e], u32_as_f32(v[e]))
            if cutlass.const_expr(self.centre != 0.0):
                sv = ld_shared_f32(sm_sums + t * Int32(4))
                negc = Float32(-self.centre)
                for e in cutlass.range_constexpr(4):
                    sums[e] = fma_rn_f32(negc, sv, sums[e])
            f = load_srow_quad(srow_ptr + Int64(self.srow_off), n0)
            o = cute.make_rmem_tensor((4,), Float32)
            for e in cutlass.range_constexpr(4):
                fe = f[e]
                if cutlass.const_expr(self.unit_bits is not None):
                    fe = _mul_rn_f32(fe, u32_as_f32(Uint32(self.unit_bits)))
                o[e] = _mul_rn_f32(sums[e], fe)
            st_global_v4_f32(out_ptr + (t.to(Int64) * Int64(self.n) + n0.to(Int64)) * Int64(4), o[0], o[1], o[2], o[3])
            item += Int32(128)

    @cute.kernel
    def gemm_s(self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor, rows: Int32,
               tb_n: cutlass.Constexpr, serial: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None, stack=None):
        """Shared-memory route: CTA = 4 warps = one N64 tile; the warps share the quantizer's INT8 activations through
        two cp.async stages (one barrier per K128) and each keeps its N16 tile's split totals ``T`` (the N16 kernel's
        chain). Cross-CTA (task = tile * splits + split): ``T`` goes to the scratch and the CTA that arrives last on
        the tile's counter reduces in split order. Serial: one CTA runs every split of its tile in order and adds
        ``((0 + T_0) + T_1) + ..`` in registers (no scratch round trip).

        ``live_rows_ptr`` clamps ``*live_rows_ptr`` to ``[0, rows]`` (``< 0`` -> ``0``; ``> rows`` or ``NULL`` -> full
        bucket ``rows``), exits immediately on ``live == 0``, bounds partials and output stores to ``live_rows``, and
        must not change between ``ingress``/``quantize`` and this kernel."""
        rows = _kernel_rows(rows, live_rows_ptr)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        first_task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        tokens = 8 * tb_n
        stage_bytes = tokens * A8D_STAGE_STRIDE
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_storage(a8d_route_smem_bytes(self.splits, tb_n, 1, mode=A8D_SMEM) // 4))
        sm = shared_ptr_to_u32(storage.smem.data_ptr())
        flag = sm + Int32(2 * stage_bytes)
        sm_sums = flag + Int32(16)
        g = lane >> Int32(2)
        c = lane & Int32(3)
        x_lane = sm + g * Int32(A8D_STAGE_STRIDE) + c * Int32(32)
        if cutlass.const_expr(self.widths is None):
            payload_ptr = payload.iterator.toint()
            srow_ptr = payload_ptr
        else:
            payload_ptr, srow_ptr = self._matrix_ptrs(payload, stack, Int32(0))
        w_base, w_base_f = self._lane_bases(payload_ptr, lane)
        consts = fitq2_lane_consts(lane, self.dense_id) if cutlass.const_expr(self.split_code) else None
        policy = weight_stream_policy(Int32(1))
        sc_base = scratch.iterator.toint()
        aq_base = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        ch_ptr = sc_base + Int64(self.s_off)
        part_ptr = sc_base + Int64(self.part_off)
        cnt_ptr = sc_base + Int64(self.cnt_off)
        out_ptr = output.iterator.toint()
        if cutlass.const_expr(serial):
            if rows > Int32(0):
                while task < Int32(self.n // 64):
                    n16 = task * Int32(4) + warp
                    nb = n16 >> Int32(3)
                    n16_sub = n16 & Int32(7)
                    if cutlass.const_expr(self.widths is not None):
                        payload_ptr, srow_ptr = self._matrix_ptrs(payload, stack, nb)
                        w_base, w_base_f = self._lane_bases(payload_ptr, lane)
                    grand = cute.make_rmem_tensor((tb_n, 4), Float32)
                    grand.fill(Float32(0.0))
                    total = cute.make_rmem_tensor((tb_n, 4), Float32)
                    u_cur = self._prefetch(Int32(0), Int32(0), nb, n16_sub, w_base, w_base_f, policy)
                    cute.arch.griddepcontrol_wait()
                    self._stage_copy(aq_base, Int32(0), sm, tid, tokens)
                    _cp_async_commit()
                    if cutlass.const_expr(self.centre != 0.0):
                        # Visible to the epilogue after the block loop's barriers.
                        self._epilogue_sums(ch_ptr, sm_sums, rows, tid, task, first_task, 128, tokens)
                    for split in cutlass.range(self.splits, unroll=1):
                        total.fill(Float32(0.0))
                        kb0 = split * Int32(8)
                        for b in cutlass.range_constexpr(8):
                            _cp_async_wait_n(0)
                            cute.arch.sync_threads()
                            # The next block (the next split's first at b = 7), clamped at the end.
                            self._stage_copy(aq_base, min(kb0 + Int32(b + 1), Int32(self.nkb - 1)),
                                             sm + Int32(((b + 1) & 1) * stage_bytes), tid, tokens)
                            _cp_async_commit()
                            u_next = self._prefetch(kb0, Int32(b + 1), nb, n16_sub, w_base, w_base_f, policy)
                            self._block_s(total, u_cur, kb0 + Int32(b), nb, n16_sub, lane, consts, payload_ptr,
                                          x_lane + Int32((b & 1) * stage_bytes), asc_ptr, tb_n)
                            for i in cutlass.range_constexpr(8):
                                for w in cutlass.range_constexpr(self.n_words):
                                    u_cur[i, w] = u_next[i, w]
                        for tb in cutlass.range_constexpr(tb_n):
                            for e in cutlass.range_constexpr(4):
                                grand[tb, e] = add_rn_f32(grand[tb, e], total[tb, e])
                    _cp_async_wait_n(0)
                    # The N16 epilogue, per warp.
                    fa, fb = self._srow_pair(srow_ptr + Int64(self.srow_off), n16 * Int32(16), g)
                    if cutlass.const_expr(self.unit_bits is not None):
                        unit = u32_as_f32(Uint32(self.unit_bits))
                        fa = _mul_rn_f32(fa, unit)
                        fb = _mul_rn_f32(fb, unit)
                    out0 = n16 * Int32(16) + (g if cutlass.const_expr(self.plain8) else g * Int32(2))
                    o_col = out_ptr + out0.to(Int64) * Int64(4)
                    for tb in cutlass.range_constexpr(tb_n):
                        t0 = Int32(tb * 8) + c * Int32(2)
                        if cutlass.const_expr(self.centre != 0.0):
                            v0, v1 = ld_shared_v2_f32_offset(sm_sums + t0 * Int32(4), 0)
                            negc = Float32(-self.centre)
                            grand[tb, 0] = fma_rn_f32(negc, v0, grand[tb, 0])
                            grand[tb, 1] = fma_rn_f32(negc, v1, grand[tb, 1])
                            grand[tb, 2] = fma_rn_f32(negc, v0, grand[tb, 2])
                            grand[tb, 3] = fma_rn_f32(negc, v1, grand[tb, 3])
                        if t0 < rows:
                            self._st_out(o_col + t0.to(Int64) * Int64(self.n * 4),
                                         _mul_rn_f32(grand[tb, 0], fa), _mul_rn_f32(grand[tb, 2], fb))
                        if t0 + Int32(1) < rows:
                            self._st_out(o_col + (t0 + Int32(1)).to(Int64) * Int64(self.n * 4),
                                         _mul_rn_f32(grand[tb, 1], fa), _mul_rn_f32(grand[tb, 3], fb))
                    if task + step < Int32(self.n // 64):
                        cute.arch.sync_threads()
                    task += step
        else:
            tasks = Int32(self.n // 64 * self.splits)

            if rows > Int32(0):
                while task < tasks:
                    tile_n = task // Int32(self.splits)
                    split = task - tile_n * Int32(self.splits)
                    n16 = tile_n * Int32(4) + warp
                    nb = n16 >> Int32(3)
                    n16_sub = n16 & Int32(7)
                    if cutlass.const_expr(self.widths is not None):
                        payload_ptr, srow_ptr = self._matrix_ptrs(payload, stack, nb)
                        w_base, w_base_f = self._lane_bases(payload_ptr, lane)
                    kb0 = split * Int32(8)
                    total = cute.make_rmem_tensor((tb_n, 4), Float32)
                    total.fill(Float32(0.0))
                    s_ahead = self._s_ahead(tb_n)
                    us = []
                    for b in cutlass.range_constexpr(min(s_ahead, 8)):
                        us.append(self._prefetch(kb0, Int32(b), nb, n16_sub, w_base, w_base_f, policy))
                    # The quantizer's scratch is visible from here (programmatic dependent launch).
                    cute.arch.griddepcontrol_wait()
                    self._stage_copy(aq_base, kb0, sm, tid, tokens)
                    _cp_async_commit()
                    if cutlass.const_expr(self.centre != 0.0):
                        # Read by the tile's reduction (behind the block loop's barriers).
                        self._epilogue_sums(ch_ptr, sm_sums, rows, tid, task, first_task, 128, tokens)
                    for b in cutlass.range_constexpr(8):
                        _cp_async_wait_n(0)
                        cute.arch.sync_threads()
                        if cutlass.const_expr(b + 1 < 8):
                            self._stage_copy(aq_base, min(kb0 + Int32(b + 1), Int32(self.nkb - 1)),
                                             sm + Int32(((b + 1) & 1) * stage_bytes), tid, tokens)
                            _cp_async_commit()
                        if cutlass.const_expr(b + s_ahead < 8):
                            us.append(self._prefetch(kb0, Int32(b + s_ahead), nb, n16_sub, w_base, w_base_f, policy))
                        self._block_s(total, us[b], kb0 + Int32(b), nb, n16_sub, lane, consts, payload_ptr,
                                      x_lane + Int32((b & 1) * stage_bytes), asc_ptr, tb_n)

                    # Split total to the scratch [split, token, n] at the outputs' columns (plain8: g, g + 8); the
                    # last arrival on the tile reduces per column.
                    n_out = n16 * Int32(16) + (g if cutlass.const_expr(self.plain8) else g * Int32(2))
                    for tb in cutlass.range_constexpr(tb_n):
                        t0 = Int32(tb * 8) + c * Int32(2)
                        p0 = part_ptr + ((split * Int32(self.rows_pad) + t0).to(Int64) * Int64(self.n)
                                         + n_out.to(Int64)) * Int64(4)
                        if t0 < rows:
                            self._st_out(p0, total[tb, 0], total[tb, 2])
                        if t0 + Int32(1) < rows:
                            self._st_out(p0 + Int64(self.n * 4), total[tb, 1], total[tb, 3])
                    threadfence()
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        old = atomic_add_global_i32(cnt_ptr + tile_n.to(Int64) * Int64(4), Int32(1))
                        st_shared_i32(flag, (old == Int32(self.splits - 1)).to(Int32))
                    cute.arch.sync_threads()
                    if ld_shared_i32(flag) != Int32(0):
                        threadfence()
                        self._reduce_tile(tile_n, rows, tid, part_ptr, sm_sums, srow_ptr, out_ptr)
                    if task + step < tasks:
                        cute.arch.sync_threads()
                    task += step

    # ------------------------------------------------------------------ launch
    def route_counts(self, route) -> bool:
        """Whether a route uses the scratch's arrival counters (cross-CTA shared memory)."""
        return route[4] == A8D_SMEM and route[3] != self.splits

    def route_quantizes(self, route, quantize: bool) -> bool:
        """Whether a route's GEMM quantizes its own activations; such a GEMM can't start from a filled scratch."""
        if route[4] == A8D_FUSED and not quantize:
            raise ValueError(f"INT8 decode: the fused {route[0]}-row route quantizes its own input and can't read an "
                             "input step's scratch")
        return route[4] == A8D_FUSED

    def route_warps(self, route) -> int:
        _, _, b_sub, spw, mode = route
        return 4 if mode == A8D_SMEM else (self.splits + spw - 1) // spw * b_sub

    @cute.jit
    def _launch_route(self, inputs: cute.Tensor | None, scales: cute.Tensor | None, scratch: cute.Tensor, payload: cute.Tensor,
                      output: cute.Tensor, rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                      route: cutlass.Constexpr, quantize: cutlass.Constexpr,
                      live_rows_ptr: cute.Pointer | None = None, stack=None):
        _, tb_n, b_sub, spw, mode = route
        fused = self.route_quantizes(route, quantize)
        if cutlass.const_expr(quantize and not fused):
            self.launch_quantize(inputs, scales, scratch, rows, rotation_id, cta_limit, stream, live_rows_ptr)
        if cutlass.const_expr(mode == A8D_SMEM):
            serial = not self.route_counts(route)
            self.gemm_s(scratch, payload, output, rows, tb_n, serial, live_rows_ptr, stack).launch(
                grid=(min(Int32(self.n // 64 * (1 if serial else self.splits)), cta_limit), 1, 1), block=(128, 1, 1),
                stream=stream, use_pdl=True)
        else:
            min_bmp = self.min_blocks if self.min_blocks is not None else (1 if self.low_code else None)
            self.gemm(inputs, scales, scratch, payload, output, rows, rotation_id, tb_n, b_sub, spw,
                      fused, live_rows_ptr, stack).launch(
                grid=(min(Int32(self.n // 16), cta_limit), 1, 1), block=(32 * self.route_warps(route), 1, 1),
                stream=stream, use_pdl=True, **({"min_blocks_per_mp": min_bmp} if min_bmp else {}))

    @cute.jit
    def launch_gemm(self, inputs: cute.Tensor | None, scales: cute.Tensor | None, scratch: cute.Tensor, payload: cute.Tensor,
                    output: cute.Tensor, rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                    live_rows_ptr: cute.Pointer | None = None, index: cutlass.Constexpr = 0,
                    quantize: cutlass.Constexpr = True, stack=None):
        """The bucket of ``rows`` (exact rows, or the live program's bucket rows): its quantizer (unfused routes) and
        its GEMM. ``quantize`` False: the GEMM alone, which reads neither ``inputs`` nor ``scales`` (both None)."""
        if cutlass.const_expr(index == len(self.routes) - 1):
            self._launch_route(inputs, scales, scratch, payload, output, rows, rotation_id, cta_limit, stream,
                               self.routes[index], quantize, live_rows_ptr, stack)
        else:
            if rows <= Int32(self.routes[index][0]):
                self._launch_route(inputs, scales, scratch, payload, output, rows, rotation_id, cta_limit, stream,
                                   self.routes[index], quantize, live_rows_ptr, stack)
            else:
                self.launch_gemm(inputs, scales, scratch, payload, output, rows, rotation_id, cta_limit, stream,
                                 live_rows_ptr, index + 1, quantize, stack)

    @cute.jit
    def launch_ingress(self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor, rows: Int32, cta_limit: Int32,
                       stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        """The INT8 ingress (``st_tpc`` (token, chain) tasks per CTA, grid-stride); its GEMM follows with
        ``quantize=False`` (unfused routes) and overlaps it through programmatic dependent launch."""
        self.ingress(x, suh, scratch, rows, live_rows_ptr).launch(
            grid=(self._stage_ctas(rows, cta_limit), 1, 1), block=(self.stage_threads, 1, 1), stream=stream)

    @cute.jit
    def launch_quantize(self, inputs: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor, rows: Int32,
                        rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                        live_rows_ptr: cute.Pointer | None = None):
        """The quantizer alone (rotated producer-order rows), on the ingress's grid."""
        self.quantize(inputs, scales, scratch, rows, rotation_id, live_rows_ptr).launch(
            grid=(self._stage_ctas(rows, cta_limit), 1, 1), block=(self.stage_threads, 1, 1), stream=stream)

    @cute.jit
    def _stage_ctas(self, rows: Int32, cta_limit: Int32) -> Int32:
        return min((rows * Int32(self.st_chains) + Int32(self.st_tpc - 1)) // Int32(self.st_tpc), cta_limit)

    @cute.jit
    def call_ingress(self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor, rows: Int32, cta_limit: Int32,
                     stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        """Launch ``ingress`` for bucket ``rows``; ``live_rows_ptr`` (clamped ``< 0`` -> ``0``, ``> rows`` or ``NULL``
        -> full ``rows``) must not change between this call and the consuming prequant/stacked/output GEMMs."""
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            self.launch_ingress(x, suh, scratch, rows, cta_limit, stream, live_rows_ptr)

    @cute.jit
    def call_prequant(self, payload: cute.Tensor, scratch: cute.Tensor, output: cute.Tensor, rows: Int32,
                      cta_limit: Int32, stream: cuda.CUstream, stack=None,
                      live_rows_ptr: cute.Pointer | None = None):
        """The GEMM on the scratch an ingress of the same K, row capacity and ``rows`` wrote.

        ``live_rows_ptr`` clamps ``*live_rows_ptr`` to ``[0, rows]`` (``< 0`` -> ``0``; ``> rows`` or ``NULL`` -> full
        bucket ``rows``) and must not change between ``ingress`` and the consuming prequant/stacked/output GEMMs. On
        SM120's N16 route all bucket rows are computed from scratch and only stores are limited to ``live_rows``."""
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            self.launch_gemm(None, None, scratch, payload, output, rows, Int32(0), cta_limit, stream, live_rows_ptr, 0,
                             False, stack)

    @cute.jit
    def __call__(self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor,
                 output: cute.Tensor, rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                 rotations: cutlass.Constexpr = 1, live_rows_ptr: cute.Pointer | None = None):
        """A16 decode ABI with ``scratch`` in place of ``partial``: rotated producer-order BF16 inputs.

        ``live_rows_ptr`` clamps ``*live_rows_ptr`` to ``[0, rows]`` (``< 0`` -> ``0``; ``> rows`` or ``NULL`` -> full
        bucket ``rows``) and must not change between ``quantize`` and the consuming GEMM. On SM120's non-fused N16
        route all bucket rows are computed from scratch and only stores are limited to ``live_rows``."""
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id >= Int32(0) \
                and rotation_id < Int32(rotations) and cta_limit > Int32(0):
            self.launch_gemm(inputs, scales, scratch, payload, output, rows, rotation_id, cta_limit, stream,
                             live_rows_ptr)


def _butterfly_sum(vals):
    """Lane 0's value after the butterfly ``v = v + v[lane ^ 2^i]``, ``i = 0..4``, over the 32 lane values ``vals``:
    pairs at distance 1, then 2, .. (each round adds two equal-size subtrees; FP32 addition is commutative)."""
    while len(vals) > 1:
        vals = [add_rn_f32(vals[2 * i], vals[2 * i + 1]) for i in range(len(vals) // 2)]
    return vals[0]


@dsl_user_op
def _redux_max_u32(v: Uint32, *, loc=None, ip=None) -> Uint32:
    """Warp max (all 32 lanes) of ``v``; of FP32 bits, the max of non-negative non-NaN values."""
    return Uint32(llvm.inline_asm(T.i32(), [Uint32(v).ir_value(loc=loc, ip=ip)],
                                  "redux.sync.max.u32 $0, $1, 0xffffffff;", "=r,r", has_side_effects=True,
                                  is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _redux_add_s32(v: Int32, *, loc=None, ip=None) -> Int32:
    """Warp sum (all 32 lanes) of ``v`` (exact)."""
    return Int32(llvm.inline_asm(T.i32(), [Int32(v).ir_value(loc=loc, ip=ip)],
                                 "redux.sync.add.s32 $0, $1, 0xffffffff;", "=r,r", has_side_effects=True,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _f16x2_to_f32x2(u: Uint32, *, loc=None, ip=None):
    """Exact FP32 values of the f16x2 word ``u`` (low, high)."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.f32()]), [Uint32(u).ir_value(loc=loc, ip=ip)],
                          "{ .reg .b16 l, h; mov.b32 {l, h}, $2; cvt.f32.f16 $0, l; cvt.f32.f16 $1, h; }",
                          "=f,=f,r", has_side_effects=False, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def _f32_bits(v: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(T.i32(), [Float32(v).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,f",
                                  has_side_effects=False, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))
